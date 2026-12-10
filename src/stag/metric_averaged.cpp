// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/metric_averaged.hpp"

#include <petscksp.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "stag/measure_reader.hpp"
#include "stag/small_matrix.hpp"
#include "stag/stencil.hpp"

namespace declib::detail {

namespace {

using stag::AxisGrid;
using stag::complement_sign;

// Positions along an axis in half-index units: 2 i is primal vertex i (and
// the dual cell around it), 2 i + 1 primal cell i (and its dual vertex). A
// cell of either complex at primal stratum T and index idx sits at
// P_a = 2 idx_a + bit a of T.
int index_of(int P) { return (P - (P & 1)) / 2; }

bool exists(const AxisGrid& g, int P) { return g.periodic || (P >= 0 && P <= 2 * g.N); }

// The reference interval of position P: the primal cell (odd P) or the dual
// cell around the vertex, cut at the walls (even P).
std::pair<Real, Real> interval(const AxisGrid& g, int P)
{
    const int i = index_of(P);
    if (P & 1) return {g.vertex(i), g.vertex(i + 1)};
    const Real lo = (!g.periodic && i == 0) ? g.vertex(0) : g.centre(i - 1);
    const Real hi = (!g.periodic && i == g.N) ? g.vertex(g.N) : g.centre(i);
    return {lo, hi};
}

Real wrap(const AxisGrid& g, Real x)
{
    if (!g.periodic) return x;
    Real t = std::fmod(x - g.origin, g.length);
    if (t < 0) t += g.length;
    return g.origin + t;
}

// A reference box: the cell of a pair (a source cell times its partner) or
// of a source (k+1)-cell times its complementary cell, around position P.
struct Box {
    std::array<Real, 3> xi{};    // centre (wrapped)
    Real volume = 1;             // reference volume
    int cells[8][3] = {};        // primal n-cells it overlaps (for piecewise-constant materials)
    Real cw[8] = {};             // their reference volume shares
    int ncells = 0;
};

// One matrix entry before evaluation: row and column (local indices), the
// box whose metric and material it reads, the axes of the two source
// cells, and the factor in front of kappa (the measure ratio and Gram
// factor are applied for diagonal entries).
struct Entry {
    PetscInt row = 0, col = 0;
    int box = 0;
    unsigned A = 0, B = 0;
    Real coef = 0;
    bool diag = false;
};

// kappa_AB: sqrt(g) det(g^{-1}[A, B]) with the material inside (a scalar
// multiplies it; a diagonal tensor acts on the physical proxy of the
// source forms, as in galerkin_star()).
Real kappa(const Real* J, int n, const Real* w, bool tensor, GalerkinProxy proxy, unsigned A, unsigned B)
{
    const unsigned all = (1u << n) - 1u;
    const Real adet = std::abs(stag::detail::minor_det(J, n, all, all));
    Real Ji[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, gi[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = 0; b < n; ++b) {
        Real col[3] = {0, 0, 0};
        col[b] = 1;
        if (!stag::detail::solve_small(J, n, col))
            throw Error("HodgeStar: the map of the geometry is singular at a metric point");
        for (int a = 0; a < n; ++a) Ji[a * n + b] = col[a];
    }
    if (tensor) {
        Real s = 0;
        if (proxy == GalerkinProxy::OneForm) {
            const int a = std::countr_zero(A), b = std::countr_zero(B);
            for (int m = 0; m < n; ++m)
                for (int l = 0; l < n; ++l) s += Ji[a * n + m] * w[m * n + l] * Ji[b * n + l];
            return s * adet;
        }
        const int a = std::countr_zero(all & ~A), b = std::countr_zero(all & ~B);
        for (int m = 0; m < n; ++m)
            for (int l = 0; l < n; ++l) s += J[m * n + a] * w[m * n + l] * J[l * n + b];
        return ((a + b) % 2 ? -s : s) / adet;
    }
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) {
            Real s = 0;
            for (int m = 0; m < n; ++m) s += Ji[a * n + m] * Ji[b * n + m];
            gi[a * n + b] = s;
        }
    const Real k = stag::detail::minor_det(gi, n, A, B) * adet;
    return w ? k * w[0] : k;
}

// The positivity check of the symmetric matrix M (rows and columns in the
// same numbering) after symmetric diagonal scaling S = D^{-1/2} M D^{-1/2},
// D = |diag(M)|: the largest off-diagonal row sum of |S| (strict diagonal
// dominance, below 1, proves positive definiteness), and when that bound
// fails an estimate of the smallest eigenvalue of S from the Lanczos process
// of a CG solve (0 when CG meets a direction of non-positive curvature).
struct Positivity {
    Real row_sum = 0;
    Real lambda_min = 1;
    bool estimated = false;
};

// The smallest scaled eigenvalue accepted when diagonal dominance fails.
constexpr Real positivity_floor = 1e-3;

Positivity check_positivity(Mat M)
{
    Positivity out;
    Mat S;
    DECLIB_PETSC(MatDuplicate(M, MAT_COPY_VALUES, &S));
    Vec l, r;
    DECLIB_PETSC(MatCreateVecs(S, &r, &l));
    DECLIB_PETSC(MatGetDiagonal(S, l));
    DECLIB_PETSC(VecAbs(l));
    DECLIB_PETSC(VecSqrtAbs(l));
    DECLIB_PETSC(VecReciprocal(l));
    DECLIB_PETSC(VecCopy(l, r));
    DECLIB_PETSC(MatDiagonalScale(S, l, r));
    PetscInt r0 = 0, r1 = 0;
    DECLIB_PETSC(MatGetOwnershipRange(S, &r0, &r1));
    Real worst = 0;
    for (PetscInt row = r0; row < r1; ++row) {
        PetscInt nc = 0;
        const PetscInt* cols = nullptr;
        const PetscScalar* v = nullptr;
        DECLIB_PETSC(MatGetRow(S, row, &nc, &cols, &v));
        Real sum = 0;
        for (PetscInt j = 0; j < nc; ++j)
            if (cols[j] != row) sum += std::abs(PetscRealPart(v[j]));
        worst = std::max(worst, sum);
        DECLIB_PETSC(MatRestoreRow(S, row, &nc, &cols, &v));
    }
    MPI_Comm comm;
    DECLIB_PETSC(PetscObjectGetComm(reinterpret_cast<PetscObject>(S), &comm));
    DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPIU_REAL, MPI_MAX, comm));
    out.row_sum = worst;
    if (!(worst < 1)) {
        out.estimated = true;
        KSP ksp;
        PC pc;
        DECLIB_PETSC(KSPCreate(comm, &ksp));
        DECLIB_PETSC(KSPSetOperators(ksp, S, S));
        DECLIB_PETSC(KSPSetType(ksp, KSPCG));
        DECLIB_PETSC(KSPGetPC(ksp, &pc));
        DECLIB_PETSC(PCSetType(pc, PCNONE));
        DECLIB_PETSC(KSPSetComputeEigenvalues(ksp, PETSC_TRUE));
        DECLIB_PETSC(KSPSetTolerances(ksp, 1e-10, PETSC_DEFAULT, PETSC_DEFAULT, 300));
        // A deterministic right-hand side with components of every frequency.
        Vec b, x;
        DECLIB_PETSC(VecDuplicate(l, &b));
        DECLIB_PETSC(VecDuplicate(l, &x));
        PetscInt b0 = 0, b1 = 0;
        DECLIB_PETSC(VecGetOwnershipRange(b, &b0, &b1));
        PetscScalar* bv;
        DECLIB_PETSC(VecGetArray(b, &bv));
        for (PetscInt i = b0; i < b1; ++i) {
            const double t = std::sin(12.9898 * static_cast<double>(i) + 1.0) * 43758.5453;
            bv[i - b0] = static_cast<PetscScalar>(t - std::floor(t) - 0.5);
        }
        DECLIB_PETSC(VecRestoreArray(b, &bv));
        DECLIB_PETSC(KSPSolve(ksp, b, x));
        KSPConvergedReason reason;
        DECLIB_PETSC(KSPGetConvergedReason(ksp, &reason));
        if (reason == KSP_DIVERGED_INDEFINITE_MAT) {
            out.lambda_min = 0;
        } else {
            PetscReal emax = 0, emin = 0;
            DECLIB_PETSC(KSPComputeExtremeSingularValues(ksp, &emax, &emin));
            out.lambda_min = emin;
        }
        VecDestroy(&b);
        VecDestroy(&x);
        KSPDestroy(&ksp);
    }
    VecDestroy(&l);
    VecDestroy(&r);
    MatDestroy(&S);
    return out;
}

} // namespace

Mat metric_averaged_star(DM xdm, DM ydm, const Geometry& geometry, Complex source, int k, int ncomp,
                         const Material* material, GalerkinProxy proxy, MatType type, bool row_signs)
{
    const int n = geometry.topology().dimension();
    std::optional<std::array<AxisGrid, 3>> grids = stag::axis_grids(geometry);
    const MappedGeometry* mapped = nullptr;
    if (!grids) {
        grids = stag::reference_axis_grids(geometry);
        mapped = dynamic_cast<const MappedGeometry*>(&geometry);
        if (!grids || !mapped)
            throw TypeError("HodgeStar: the metric-averaged scheme needs a rectilinear or structured mapped geometry");
    }
    PetscInt sw = 0;
    DECLIB_PETSC(DMStagGetStencilWidth(xdm, &sw));
    if (sw < 1) throw TypeError("HodgeStar: the metric-averaged scheme needs a topology stencil width of at least 1");
    const auto& G = *grids;
    const unsigned all = (1u << n) - 1u;
    const bool primal = source == Complex::Primal;
    const bool tensor = material && material->is_tensor();
    if (tensor && proxy == GalerkinProxy::None) throw Error("metric_averaged_star: a tensor material needs a proxy");
    const bool pwc = material && material->is_piecewise_constant();
    // The material is stored as its n x n matrix per box (Material::matrix()).
    const int nmat = material ? n * n : 0;

    const auto xl = stag::detail::local_layout(xdm);
    const auto yl = stag::detail::local_layout(ydm);
    const auto xs = stag::detail::slots_of(xdm, n);
    const auto ys = stag::detail::slots_of(ydm, n);
    const CellSet from{source, k}, to{opposite(source), n - k};
    MeasureReader num(geometry.measure(to), n), den(geometry.measure(from), n);

    std::vector<Box> boxes;
    std::vector<Entry> entries;
    // The box around position P (all n axes).
    auto add_box = [&](const int* P) {
        Box b;
        int per[3][2] = {}; // cells per axis
        Real pw[3][2] = {};
        int np[3] = {1, 1, 1};
        for (int a = 0; a < n; ++a) {
            const auto [lo, hi] = interval(G[a], P[a]);
            b.xi[a] = wrap(G[a], Real(0.5) * (lo + hi));
            b.volume *= hi - lo;
            const int i = index_of(P[a]);
            if (P[a] & 1) {
                per[a][0] = i;
                pw[a][0] = 1;
                np[a] = 1;
            } else {
                np[a] = 0;
                const Real v = G[a].vertex(i);
                if (v > lo) {
                    per[a][np[a]] = i - 1;
                    pw[a][np[a]++] = v - lo;
                }
                if (hi > v) {
                    per[a][np[a]] = i;
                    pw[a][np[a]++] = hi - v;
                }
            }
        }
        if (pwc) {
            const int total = np[0] * np[1] * np[2];
            for (int c = 0; c < total; ++c) {
                int r = c;
                Real w = 1;
                for (int a = 0; a < 3; ++a) {
                    const int j = r % np[a];
                    r /= np[a];
                    b.cells[b.ncells][a] = a < n ? per[a][j] : 0;
                    if (a < n) w *= pw[a][j];
                }
                b.cw[b.ncells++] = w;
            }
        }
        boxes.push_back(b);
        return static_cast<int>(boxes.size()) - 1;
    };
    auto local_index = [&](const stag::detail::LocalLayout& L, const stag::detail::Slots& S, const int* P, int c) {
        unsigned T = 0;
        int i[3] = {0, 0, 0};
        for (int a = 0; a < n; ++a) {
            i[a] = index_of(P[a]);
            if (P[a] & 1) T |= 1u << a;
        }
        return L.index(i[0], i[1], i[2], S.s[stag::detail::stratum_index(T, n)][c]);
    };
    // Reference length of the source cell at P along its axes A.
    auto ref_measure = [&](const int* P, unsigned A) {
        Real m = 1;
        for (int a = 0; a < n; ++a)
            if ((A >> a) & 1u) {
                const auto [lo, hi] = interval(G[a], P[a]);
                m *= hi - lo;
            }
        return m;
    };

    for (unsigned T = 0; T <= all; ++T) {
        const unsigned A = primal ? T : (all & ~T);
        if (std::popcount(A) != k) continue;
        const int st = stag::detail::stratum_index(T, n);
        const Real sg = row_signs ? complement_sign(A, n) : 1;
        const auto own = stag::detail::owned_cells(ydm, T);
        int idx[3] = {0, 0, 0};
        for (idx[2] = own.lo[2]; idx[2] < own.hi[2]; ++idx[2])
            for (idx[1] = own.lo[1]; idx[1] < own.hi[1]; ++idx[1])
                for (idx[0] = own.lo[0]; idx[0] < own.hi[0]; ++idx[0]) {
                    int Pa[3] = {0, 0, 0};
                    for (int a = 0; a < n; ++a) Pa[a] = 2 * idx[a] + static_cast<int>((T >> a) & 1u);
                    // Diagonal: measure ratio times the non-orthogonality factor.
                    {
                        const int bx = add_box(Pa);
                        const Real ratio = num(T, idx) / den(T, idx);
                        for (int c = 0; c < ncomp; ++c) {
                            Entry e;
                            e.row = yl.index(idx[0], idx[1], idx[2], ys.s[st][c]);
                            e.col = xl.index(idx[0], idx[1], idx[2], xs.s[st][c]);
                            e.box = bx;
                            e.A = e.B = A;
                            e.coef = sg * ratio;
                            e.diag = true;
                            entries.push_back(e);
                        }
                    }
                    const Real ma = ref_measure(Pa, A);
                    // Cross terms: b spans A - p + q, sharing the (k+1)-cell U spanning A + q.
                    for (int p = 0; p < n; ++p) {
                        if (!((A >> p) & 1u)) continue;
                        for (int q = 0; q < n; ++q) {
                            if ((A >> q) & 1u) continue;
                            const unsigned B = (A & ~(1u << p)) | (1u << q);
                            for (int sq = -1; sq <= 1; sq += 2) {
                                int PU[3] = {Pa[0], Pa[1], Pa[2]};
                                PU[q] += sq;
                                if (!exists(G[q], PU[q])) continue;
                                // The other face of U along q: a dof, or an extended boundary cell.
                                const Real wa = exists(G[q], PU[q] + sq) ? Real(0.5) : Real(1);
                                int bx = -1;
                                for (int sp = -1; sp <= 1; sp += 2) {
                                    int Pb[3] = {PU[0], PU[1], PU[2]};
                                    Pb[p] += sp;
                                    if (!exists(G[p], Pb[p])) continue;
                                    const Real wb = exists(G[p], PU[p] - sp) ? Real(0.5) : Real(1);
                                    if (bx < 0) bx = add_box(PU);
                                    const Real mb = ref_measure(Pb, B);
                                    for (int c = 0; c < ncomp; ++c) {
                                        Entry e;
                                        e.row = yl.index(idx[0], idx[1], idx[2], ys.s[st][c]);
                                        e.col = local_index(xl, xs, Pb, c);
                                        e.box = bx;
                                        e.A = A;
                                        e.B = B;
                                        e.coef = sg * wa * wb * boxes[static_cast<std::size_t>(bx)].volume / (ma * mb);
                                        entries.push_back(e);
                                    }
                                }
                            }
                        }
                    }
                }
    }

    // Metric (and material points) at the box centres, in one batch.
    const std::size_t nb = boxes.size();
    std::vector<Real> xi(nb * static_cast<std::size_t>(n)), J(nb * static_cast<std::size_t>(n * n), 0);
    for (std::size_t b = 0; b < nb; ++b)
        for (int a = 0; a < n; ++a) xi[b * n + a] = boxes[b].xi[a];
    if (mapped) {
        if (nb) mapped->jacobian(xi, J);
    } else {
        for (std::size_t b = 0; b < nb; ++b)
            for (int a = 0; a < n; ++a) J[b * n * n + a * n + a] = 1;
    }
    std::vector<Real> mat;
    if (material) {
        const std::size_t nm = static_cast<std::size_t>(nmat);
        mat.assign(nb * nm, 0);
        // Points to evaluate: the box centres, or the centres of the cells each box overlaps.
        std::vector<Real> pts, x;
        std::vector<std::size_t> first(nb + 1, 0);
        for (std::size_t b = 0; b < nb; ++b) {
            if (pwc) {
                for (int c = 0; c < boxes[b].ncells; ++c)
                    for (int a = 0; a < n; ++a) {
                        int cc = boxes[b].cells[c][a];
                        if (G[a].periodic) cc = ((cc % G[a].N) + G[a].N) % G[a].N;
                        pts.push_back(G[a].centre(cc));
                    }
                first[b + 1] = first[b] + static_cast<std::size_t>(boxes[b].ncells);
            } else {
                for (int a = 0; a < n; ++a) pts.push_back(boxes[b].xi[a]);
                first[b + 1] = first[b] + 1;
            }
        }
        x.assign(pts.size(), 0);
        if (mapped) {
            if (!pts.empty()) mapped->map(pts, x);
        } else {
            x = pts;
        }
        std::vector<Real> w(nm);
        for (std::size_t b = 0; b < nb; ++b) {
            Real tw = 0;
            for (std::size_t p = first[b]; p < first[b + 1]; ++p) {
                material->matrix_at(std::span<const Real>(&x[p * n], static_cast<std::size_t>(n)), w);
                const Real cw = pwc ? boxes[b].cw[p - first[b]] : 1;
                tw += cw;
                for (std::size_t m = 0; m < nm; ++m) mat[b * nm + m] += cw * w[m];
            }
            for (std::size_t m = 0; m < nm; ++m) mat[b * nm + m] /= tw;
            // On an orthogonal map the components of a diagonal tensor act along the grid lines.
            if (mapped && geometry.is_orthogonal() && n > 1 && material->is_tensor() && !material->is_full_tensor())
                stag::detail::rotate_to_grid_frame(&J[b * n * n], n, &mat[b * nm]);
        }
    }

    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    ri.reserve(entries.size());
    ci.reserve(entries.size());
    vals.reserve(entries.size());
    for (const Entry& e : entries) {
        const std::size_t b = static_cast<std::size_t>(e.box);
        const Real* Jb = &J[b * n * n];
        const Real* wb = material ? &mat[b * static_cast<std::size_t>(nmat)] : nullptr;
        Real v = e.coef * kappa(Jb, n, wb, tensor, proxy, e.A, e.B);
        if (e.diag)
            v *= stag::detail::volume_element(Jb, n, e.A) / stag::detail::volume_element(Jb, n, all & ~e.A);
        if (v == 0) continue;
        ri.push_back(e.row);
        ci.push_back(e.col);
        vals.push_back(v);
    }
    Mat M = assemble_coo_local(ydm, xdm, ri, ci, vals, type);
    if (k > 0 && k < n) {
        // The check reads the symmetric matrix: undo the row signs.
        Vec sg = nullptr;
        if (row_signs) {
            DECLIB_PETSC(MatCreateVecs(M, nullptr, &sg));
            galerkin_row_signs(ydm, source, k, ncomp, sg);
            DECLIB_PETSC(MatDiagonalScale(M, sg, nullptr));
        }
        const Positivity pos = check_positivity(M);
        if (sg) {
            DECLIB_PETSC(MatDiagonalScale(M, sg, nullptr));
            VecDestroy(&sg);
        }
        if (pos.estimated && !(pos.lambda_min > positivity_floor)) {
            MatDestroy(&M);
            throw TypeError("HodgeStar: the metric-averaged star of " + std::to_string(k) +
                            "-forms is not positive definite on this grid (scaled off-diagonal row sum " +
                            std::to_string(pos.row_sum) + ", estimated smallest scaled eigenvalue " +
                            std::to_string(pos.lambda_min) +
                            "): the grid is too skewed; use the Galerkin or discrete geometric scheme");
        }
    }
    return M;
}

} // namespace declib::detail
