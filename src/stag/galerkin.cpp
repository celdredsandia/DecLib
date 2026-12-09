// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/galerkin.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/polynomial_geometry.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "stag/reference_grid.hpp"
#include "stag/small_matrix.hpp"
#include "stag/stencil.hpp"

namespace declib::detail {

namespace {

using stag::AxisGrid;
using stag::complement_sign;

// A piece of one axis of a source cell: the part between two primal planes,
// inside primal cell `cell` (for piecewise-constant materials).
struct Piece {
    Real lo = 0, hi = 1;
    int cell = 0;
};

// One axis of a source cell: its extent (the support of the Whitney
// functions) and its pieces.
struct CellAxis {
    Real lo = 0, hi = 1;
    Piece pieces[2];
    int npieces = 1;
};

// A face of the source cell: the axes it spans and, on the other axes, the
// side it sits on (bit a set: the high side).
struct LocalFace {
    unsigned axes = 0;
    unsigned side = 0;
};

Real wrap(const AxisGrid& g, Real x)
{
    if (!g.periodic) return x;
    Real t = std::fmod(x - g.origin, g.length);
    if (t < 0) t += g.length;
    return g.origin + t;
}

} // namespace

int galerkin_default_points(const Geometry& geometry)
{
    if (stag::axis_grids(geometry)) return 2;
    if (const auto* p = dynamic_cast<const stag::PolynomialGeometry<1>*>(&geometry)) return p->degree() + 2;
    if (const auto* p = dynamic_cast<const stag::PolynomialGeometry<2>*>(&geometry)) return p->degree() + 2;
    if (const auto* p = dynamic_cast<const stag::PolynomialGeometry<3>*>(&geometry)) return p->degree() + 2;
    return 5;
}

void galerkin_row_signs(DM ydm, Complex source, int k, int ncomp, Vec y)
{
    PetscInt dim = 0;
    DECLIB_PETSC(DMGetDimension(ydm, &dim));
    const int n = static_cast<int>(dim);
    const unsigned all = (1u << n) - 1u;
    const auto yl = stag::detail::local_layout(ydm);
    const auto ys = stag::detail::slots_of(ydm, n);
    Vec loc;
    DECLIB_PETSC(DMGetLocalVector(ydm, &loc));
    DECLIB_PETSC(VecSet(loc, 0));
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(loc, &a));
    for (unsigned T = 0; T <= all; ++T) {
        // Rows on stratum T pair with source cells spanning A.
        const unsigned A = source == Complex::Primal ? T : (all & ~T);
        if (std::popcount(A) != k) continue;
        const int st = stag::detail::stratum_index(T, n);
        const Real sg = complement_sign(A, n);
        const auto b = stag::detail::owned_cells(ydm, T);
        for (int kk = b.lo[2]; kk < b.hi[2]; ++kk)
            for (int j = b.lo[1]; j < b.hi[1]; ++j)
                for (int i = b.lo[0]; i < b.hi[0]; ++i)
                    for (int c = 0; c < ncomp; ++c) a[yl.index(i, j, kk, ys.s[st][c])] = sg;
    }
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    DECLIB_PETSC(DMLocalToGlobal(ydm, loc, INSERT_VALUES, y));
    DECLIB_PETSC(DMRestoreLocalVector(ydm, &loc));
}

Mat galerkin_star(DM xdm, DM ydm, const Geometry& geometry, Complex source, int k, int ncomp, int q,
                  const Material* material, GalerkinProxy proxy, MatType type, bool row_signs)
{
    const int n = geometry.topology().dimension();
    std::optional<std::array<AxisGrid, 3>> grids = stag::axis_grids(geometry);
    const MappedGeometry* mapped = nullptr;
    if (!grids) {
        grids = stag::reference_axis_grids(geometry);
        mapped = dynamic_cast<const MappedGeometry*>(&geometry);
        if (!grids || !mapped)
            throw TypeError("HodgeStar: the Galerkin scheme needs a rectilinear or structured mapped geometry");
    }
    if (q < 1) throw TypeError("HodgeStar: the Galerkin scheme needs at least one quadrature point per axis");
    PetscInt sw = 0;
    DECLIB_PETSC(DMStagGetStencilWidth(xdm, &sw));
    if (sw < 1) throw TypeError("HodgeStar: the Galerkin scheme needs a topology stencil width of at least 1");
    const auto& G = *grids;
    const unsigned all = (1u << n) - 1u;
    const bool primal = source == Complex::Primal;

    // Local faces of degree k of a source cell.
    std::vector<LocalFace> faces;
    for (unsigned A = 0; A <= all; ++A) {
        if (std::popcount(A) != k) continue;
        const unsigned others = all & ~A;
        for (unsigned s = 0; s <= others; ++s)
            if ((s & ~others) == 0) faces.push_back({A, s});
    }
    const int nf = static_cast<int>(faces.size());

    // Material setup.
    const bool tensor = material && material->is_tensor();
    if (tensor && proxy == GalerkinProxy::None)
        throw Error("galerkin_star: a tensor material needs a proxy");
    const bool pwc = material && material->is_piecewise_constant();
    // The material is stored as its n x n matrix per point (Material::matrix()).
    const int nmat = material ? n * n : 0;
    // On an orthogonal map the components of a diagonal tensor act along the grid lines.
    const bool frame = mapped && geometry.is_orthogonal() && n > 1 && tensor && !material->is_full_tensor();

    std::vector<double> gx, gw;
    stag::detail::gauss_legendre(q, gx, gw);

    const auto xl = stag::detail::local_layout(xdm);
    const auto yl = stag::detail::local_layout(ydm);
    const auto xs = stag::detail::slots_of(xdm, n);
    const auto ys = stag::detail::slots_of(ydm, n);
    std::array<stag::detail::Box, stag::detail::max_strata> owned;
    for (unsigned T = 0; T <= all; ++T) owned[stag::detail::stratum_index(T, n)] = stag::detail::owned_cells(ydm, T);

    PetscInt c0[3] = {0, 0, 0}, cm[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetCorners(ydm, &c0[0], &c0[1], &c0[2], &cm[0], &cm[1], &cm[2], nullptr, nullptr, nullptr));

    // Range of source cells per axis.
    int lo[3] = {0, 0, 0}, hi[3] = {1, 1, 1};
    for (int a = 0; a < n; ++a) {
        const int s = static_cast<int>(c0[a]), m = static_cast<int>(cm[a]), N = G[a].N;
        if (primal) {
            lo[a] = s - 1;
            hi[a] = s + m;
            if (!G[a].periodic) {
                lo[a] = std::max(lo[a], 0);
                hi[a] = std::min(hi[a], N);
            }
        } else {
            lo[a] = s;
            hi[a] = s + m + 1;
            if (!G[a].periodic) hi[a] = std::min(hi[a], N + 1);
        }
    }

    // One axis of the source cell with index i along axis a.
    auto cell_axis = [&](int a, int i) {
        CellAxis c;
        const AxisGrid& g = G[a];
        if (primal) {
            c.lo = g.vertex(i);
            c.hi = g.vertex(i + 1);
            c.pieces[0] = {c.lo, c.hi, i};
            c.npieces = 1;
            return c;
        }
        // The dual cell around primal vertex i, cut at the walls, in two
        // pieces split at the vertex.
        const bool low_wall = !g.periodic && i == 0;
        const bool high_wall = !g.periodic && i == g.N;
        const Real v = g.vertex(i);
        c.lo = low_wall ? v : g.centre(i - 1);
        c.hi = high_wall ? v : g.centre(i);
        c.npieces = 0;
        if (!low_wall) c.pieces[c.npieces++] = {c.lo, v, i - 1};
        if (!high_wall) c.pieces[c.npieces++] = {v, c.hi, i};
        return c;
    };

    // Index of the dof of face f of the source cell `idx`. In a dual cell
    // cut at a wall, a face on the wall side along a non-periodic axis it
    // does not span is an extended boundary cell, not a dof: it is merged
    // into the face on the other side, so the Whitney function of that dof
    // is constant across the cut cell (the star is the congruence
    // P^T M P of the full mass matrix with P copying the inner values to
    // the wall). It stays symmetric positive definite and exact for
    // constants, and never reads boundary data.
    auto stratum_of = [&](const LocalFace& f) { return primal ? f.axes : (all & ~f.axes); };
    auto dof_index = [&](const LocalFace& f, const int* idx, int* out) {
        const unsigned T = stratum_of(f);
        for (int a = 0; a < 3; ++a) out[a] = 0;
        for (int a = 0; a < n; ++a) {
            const bool spans = (f.axes >> a) & 1u;
            const int sd = static_cast<int>((f.side >> a) & 1u);
            out[a] = primal ? idx[a] + (spans ? 0 : sd) : (spans ? idx[a] : idx[a] - 1 + sd);
            if (!G[a].periodic) {
                const int top = ((T >> a) & 1u) ? G[a].N - 1 : G[a].N;
                out[a] = std::clamp(out[a], 0, top);
            }
        }
    };

    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    std::vector<Real> xi, x, J, wq, coef, mat, xc, matc;
    std::vector<int> pcell;
    std::vector<Real> M(static_cast<std::size_t>(nf * nf));
    std::vector<int> fidx(static_cast<std::size_t>(nf * 3));
    std::vector<char> fowned(static_cast<std::size_t>(nf));
    std::vector<int> fsign(static_cast<std::size_t>(nf));
    for (int f = 0; f < nf; ++f) fsign[f] = row_signs ? complement_sign(faces[f].axes, n) : 1;

    int idx[3];
    for (idx[2] = lo[2]; idx[2] < hi[2]; ++idx[2])
        for (idx[1] = lo[1]; idx[1] < hi[1]; ++idx[1])
            for (idx[0] = lo[0]; idx[0] < hi[0]; ++idx[0]) {
                bool any = false;
                for (int f = 0; f < nf; ++f) {
                    int* o = &fidx[static_cast<std::size_t>(3 * f)];
                    dof_index(faces[f], idx, o);
                    const auto& b = owned[stag::detail::stratum_index(stratum_of(faces[f]), n)];
                    bool in = true;
                    for (int a = 0; a < n && in; ++a) in = o[a] >= b.lo[a] && o[a] < b.hi[a];
                    fowned[f] = in;
                    any = any || in;
                }
                if (!any) continue;

                // Quadrature points of the source cell.
                CellAxis ax[3];
                for (int a = 0; a < n; ++a) ax[a] = cell_axis(a, idx[a]);
                std::size_t npts = 1, ppa[3] = {1, 1, 1};
                for (int a = 0; a < n; ++a) {
                    ppa[a] = static_cast<std::size_t>(ax[a].npieces * q);
                    npts *= ppa[a];
                }
                xi.assign(npts * n, 0);
                wq.assign(npts, 1);
                coef.assign(npts * static_cast<std::size_t>(nf), 1);
                pcell.assign(npts * n, 0);
                for (std::size_t p = 0; p < npts; ++p) {
                    std::size_t r = p;
                    Real t[3] = {0, 0, 0};
                    for (int a = 0; a < n; ++a) {
                        const std::size_t ia = r % ppa[a];
                        r /= ppa[a];
                        const Piece& pc = ax[a].pieces[ia / static_cast<std::size_t>(q)];
                        const int g = static_cast<int>(ia % static_cast<std::size_t>(q));
                        const Real len = pc.hi - pc.lo;
                        const Real z = pc.lo + gx[g] * len;
                        xi[p * n + a] = wrap(G[a], z);
                        wq[p] *= gw[g] * len;
                        t[a] = (z - ax[a].lo) / (ax[a].hi - ax[a].lo);
                        pcell[p * n + a] = pc.cell;
                    }
                    for (int f = 0; f < nf; ++f) {
                        Real c = 1;
                        for (int a = 0; a < n; ++a) {
                            if ((faces[f].axes >> a) & 1u)
                                c /= ax[a].hi - ax[a].lo;
                            else
                                c *= ((faces[f].side >> a) & 1u) ? t[a] : 1 - t[a];
                        }
                        coef[p * static_cast<std::size_t>(nf) + f] = c;
                    }
                }

                // Metric at the points.
                J.assign(npts * n * n, 0);
                if (mapped) {
                    mapped->jacobian(xi, J);
                } else {
                    for (std::size_t p = 0; p < npts; ++p)
                        for (int a = 0; a < n; ++a) J[p * n * n + a * n + a] = 1;
                }

                // Material at the points.
                if (material) {
                    mat.assign(npts * static_cast<std::size_t>(nmat), 0);
                    x.assign(npts * n, 0);
                    if (pwc) {
                        for (std::size_t p = 0; p < npts; ++p)
                            for (int a = 0; a < n; ++a) {
                                int c = pcell[p * n + a];
                                if (G[a].periodic) c = ((c % G[a].N) + G[a].N) % G[a].N;
                                x[p * n + a] = G[a].centre(c);
                            }
                        if (mapped) {
                            xc = x;
                            mapped->map(xc, x);
                        }
                    } else if (mapped) {
                        mapped->map(xi, x);
                    } else {
                        x = xi;
                    }
                    for (std::size_t p = 0; p < npts; ++p) {
                        Real* Kp = &mat[p * static_cast<std::size_t>(nmat)];
                        material->matrix_at(std::span<const Real>(&x[p * n], static_cast<std::size_t>(n)),
                                            std::span<Real>(Kp, static_cast<std::size_t>(nmat)));
                        if (frame) stag::detail::rotate_to_grid_frame(&J[p * n * n], n, Kp);
                    }
                }

                // Local mass matrix.
                std::fill(M.begin(), M.end(), Real(0));
                for (std::size_t p = 0; p < npts; ++p) {
                    const Real* Jp = &J[p * n * n];
                    const Real det = stag::detail::minor_det(Jp, n, all, all);
                    const Real adet = std::abs(det);
                    // Inverse metric g^{-1} = J^{-1} J^{-T} and the inverse Jacobian.
                    Real Ji[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, gi[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                    for (int b = 0; b < n; ++b) {
                        Real col[3] = {0, 0, 0};
                        col[b] = 1;
                        if (!stag::detail::solve_small(Jp, n, col))
                            throw Error("HodgeStar: the map of the geometry is singular at a quadrature point");
                        for (int a = 0; a < n; ++a) Ji[a * n + b] = col[a];
                    }
                    for (int a = 0; a < n; ++a)
                        for (int b = 0; b < n; ++b) {
                            Real s = 0;
                            for (int m = 0; m < n; ++m) s += Ji[a * n + m] * Ji[b * n + m];
                            gi[a * n + b] = s;
                        }
                    const Real* w = material ? &mat[p * static_cast<std::size_t>(nmat)] : nullptr;
                    const Real* cp = &coef[p * static_cast<std::size_t>(nf)];
                    for (int f = 0; f < nf; ++f)
                        for (int g = f; g < nf; ++g) {
                            const unsigned A = faces[f].axes, B = faces[g].axes;
                            Real kab;
                            if (tensor) {
                                Real s = 0;
                                if (proxy == GalerkinProxy::OneForm) {
                                    const int a = std::countr_zero(A), b = std::countr_zero(B);
                                    for (int m = 0; m < n; ++m)
                                        for (int l = 0; l < n; ++l) s += Ji[a * n + m] * w[m * n + l] * Ji[b * n + l];
                                    kab = s * adet;
                                } else {
                                    const int a = std::countr_zero(all & ~A), b = std::countr_zero(all & ~B);
                                    for (int m = 0; m < n; ++m)
                                        for (int l = 0; l < n; ++l) s += Jp[m * n + a] * w[m * n + l] * Jp[l * n + b];
                                    kab = ((a + b) % 2 ? -s : s) / adet;
                                }
                            } else {
                                kab = stag::detail::minor_det(gi, n, A, B) * adet;
                                if (w) kab *= w[0];
                            }
                            const Real v = wq[p] * cp[f] * cp[g] * kab;
                            M[f * nf + g] += v;
                            if (g != f) M[g * nf + f] += v;
                        }
                }

                // Rows of the owned dofs.
                for (int f = 0; f < nf; ++f) {
                    if (!fowned[f]) continue;
                    const int* rf = &fidx[static_cast<std::size_t>(3 * f)];
                    const int rs = stag::detail::stratum_index(stratum_of(faces[f]), n);
                    for (int g = 0; g < nf; ++g) {
                        const Real v = fsign[f] * M[f * nf + g];
                        if (v == 0) continue;
                        const int* cg = &fidx[static_cast<std::size_t>(3 * g)];
                        const int cs = stag::detail::stratum_index(stratum_of(faces[g]), n);
                        for (int c = 0; c < ncomp; ++c) {
                            ri.push_back(yl.index(rf[0], rf[1], rf[2], ys.s[rs][c]));
                            ci.push_back(xl.index(cg[0], cg[1], cg[2], xs.s[cs][c]));
                            vals.push_back(v);
                        }
                    }
                }
            }
    return assemble_coo_local(ydm, xdm, ri, ci, vals, type);
}

} // namespace declib::detail
