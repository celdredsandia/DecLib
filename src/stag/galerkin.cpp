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
#include "stag/global_index.hpp"
#include "stag/mgd_basis.hpp"
#include "stag/reference_grid.hpp"
#include "stag/small_matrix.hpp"
#include "stag/stencil.hpp"

namespace declib::detail {

namespace {

using stag::AxisGrid;
using stag::complement_sign;
using stag::detail::AxisBasis;

// A piece of one axis of a source cell: the part between two primal planes,
// inside primal cell `cell` (for piecewise-constant materials).
struct Piece {
    Real lo = 0, hi = 1;
    int cell = 0;
};

// One axis of a source cell: its interval in the source complex and its
// pieces.
struct CellAxis {
    Real lo = 0, hi = 1;
    Piece pieces[2];
    int npieces = 1;
};

// A basis function active on a source cell: the axes of its source cell
// and, per axis, its position in the stencil of the cell (an edge function
// along the axes it spans, a nodal function across).
struct LocalFunction {
    unsigned axes = 0;
    int loc[3] = {0, 0, 0};
};

// A column a basis function writes into: a dof, or (boundary) an extended
// boundary cell of the domain, with a weight (1 except for extrapolated
// edge and corner nodes).
struct Target {
    int idx[3] = {0, 0, 0};
    Real w = 1;
    bool boundary = false;
};

Real wrap(const AxisGrid& g, Real x)
{
    if (!g.periodic) return x;
    Real t = std::fmod(x - g.origin, g.length);
    if (t < 0) t += g.length;
    return g.origin + t;
}

} // namespace

int galerkin_default_points(const Geometry& geometry, int p)
{
    if (stag::axis_grids(geometry)) return p + 1;
    if (const auto* g = dynamic_cast<const stag::PolynomialGeometry<1>*>(&geometry)) return g->degree() + p + 1;
    if (const auto* g = dynamic_cast<const stag::PolynomialGeometry<2>*>(&geometry)) return g->degree() + p + 1;
    if (const auto* g = dynamic_cast<const stag::PolynomialGeometry<3>*>(&geometry)) return g->degree() + p + 1;
    return p + 4;
}

void apply_galerkin_boundary(const GalerkinBoundary& b, Vec xlocal, Vec y)
{
    if (!b.any) return;
    const PetscScalar* x;
    DECLIB_PETSC(VecGetArrayRead(xlocal, &x));
    std::vector<PetscScalar> v(b.vals.size());
    for (std::size_t e = 0; e < v.size(); ++e) v[e] = b.vals[e] * x[b.cols[e]];
    DECLIB_PETSC(VecRestoreArrayRead(xlocal, &x));
    DECLIB_PETSC(VecSetValues(y, static_cast<PetscInt>(v.size()), b.rows.data(), v.data(), ADD_VALUES));
    DECLIB_PETSC(VecAssemblyBegin(y));
    DECLIB_PETSC(VecAssemblyEnd(y));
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

Mat galerkin_star(DM xdm, DM ydm, const Geometry& geometry, Complex source, int k, int ncomp, int q, int p,
                  const Material* material, GalerkinProxy proxy, MatType type, bool row_signs,
                  GalerkinBoundary* boundary, bool natural_walls)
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

    std::array<AxisBasis, 3> B;
    for (int a = 0; a < n; ++a) B[a] = AxisBasis::make(G[a], !primal, p);
    // The wall nodes of the dual basis read natural data at orders 4 and 6;
    // the Whitney basis (p = 1) merges them into the next node in, unless
    // natural_walls asks for natural data there too.
    const bool natural = p > 1 || natural_walls;

    // Source strata of degree k and the basis functions active on a cell.
    std::vector<unsigned> strata;
    for (unsigned A = 0; A <= all; ++A)
        if (std::popcount(A) == k) strata.push_back(A);
    const int ns = static_cast<int>(strata.size());
    std::vector<LocalFunction> funcs;
    std::vector<int> fstratum;
    for (int si = 0; si < ns; ++si) {
        const unsigned A = strata[si];
        int ext[3] = {1, 1, 1};
        for (int a = 0; a < n; ++a) ext[a] = ((A >> a) & 1u) ? p : p + 1;
        for (int l2 = 0; l2 < ext[2]; ++l2)
            for (int l1 = 0; l1 < ext[1]; ++l1)
                for (int l0 = 0; l0 < ext[0]; ++l0) {
                    funcs.push_back({A, {l0, l1, l2}});
                    fstratum.push_back(si);
                }
    }
    const int nf = static_cast<int>(funcs.size());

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
    const auto xs = stag::detail::slots_of(xdm, n);
    const stag::detail::GlobalIndex xg(xdm), yg(ydm);
    std::array<stag::detail::Box, stag::detail::max_strata> yowned, xowned;
    for (unsigned T = 0; T <= all; ++T) {
        yowned[stag::detail::stratum_index(T, n)] = stag::detail::owned_cells(ydm, T);
        xowned[stag::detail::stratum_index(T, n)] = stag::detail::owned_cells(xdm, T);
    }

    PetscInt c0[3] = {0, 0, 0}, cm[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetCorners(ydm, &c0[0], &c0[1], &c0[2], &cm[0], &cm[1], &cm[2], nullptr, nullptr, nullptr));

    // Source cells (intervals of the source complex) per axis that can touch
    // an owned row or a boundary cell in this rank's ghost layers.
    std::vector<int> cells[3];
    for (int a = 0; a < 3; ++a) {
        if (a >= n) {
            cells[a] = {0};
            continue;
        }
        const AxisBasis& b = B[a];
        const int lo = static_cast<int>(c0[a]) - p - 2, hi = static_cast<int>(c0[a] + cm[a]) + p + 2;
        if (b.periodic) {
            if (hi - lo >= b.M)
                for (int s = 0; s < b.M; ++s) cells[a].push_back(s);
            else
                for (int s = lo; s < hi; ++s) cells[a].push_back(b.wrap(s));
        } else {
            for (int s = std::max(lo, 0); s < std::min(hi, b.M); ++s) cells[a].push_back(s);
        }
    }

    // One axis of the source cell with interval s along axis a.
    auto cell_axis = [&](int a, int s) {
        CellAxis c;
        const AxisBasis& b = B[a];
        c.lo = b.node(s);
        c.hi = b.node(s + 1);
        if (primal) {
            c.pieces[0] = {c.lo, c.hi, s};
            c.npieces = 1;
            return c;
        }
        // The dual cell around primal vertex s, cut at the walls, in two
        // pieces split at the vertex.
        const bool low_wall = !b.periodic && s == 0;
        const bool high_wall = !b.periodic && s == b.N;
        const Real v = G[a].vertex(s);
        c.npieces = 0;
        if (!low_wall) c.pieces[c.npieces++] = {c.lo, v, s - 1};
        if (!high_wall) c.pieces[c.npieces++] = {v, c.hi, s};
        return c;
    };
    auto stratum_of = [&](unsigned A) { return primal ? A : (all & ~A); };
    auto in_box = [&](const stag::detail::Box& b, const int* o) {
        for (int a = 0; a < n; ++a)
            if (o[a] < b.lo[a] || o[a] >= b.hi[a]) return false;
        return true;
    };

    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    std::vector<Real> xi, x, J, wq, coef, mat, xc, K;
    std::vector<int> pcell;
    std::vector<Real> M(static_cast<std::size_t>(nf) * static_cast<std::size_t>(nf));
    std::vector<Target> targets;
    std::vector<int> toff(static_cast<std::size_t>(nf + 1));
    std::vector<char> frow(static_cast<std::size_t>(nf)), fdof(static_cast<std::size_t>(nf));
    std::vector<int> fsign(static_cast<std::size_t>(nf));
    for (int f = 0; f < nf; ++f) fsign[f] = row_signs ? complement_sign(funcs[f].axes, n) : 1;
    std::vector<Real> phi(static_cast<std::size_t>(3 * (p + 1))), edge(static_cast<std::size_t>(3 * (p + 1)));
    std::vector<Real> wex(static_cast<std::size_t>(p + 1));
    GalerkinBoundary bnd;

    int s[3];
    for (int c2 : cells[2])
        for (int c1 : cells[1])
            for (int c0i : cells[0]) {
                s[0] = c0i;
                s[1] = c1;
                s[2] = c2;
                int st[3] = {0, 0, 0};
                for (int a = 0; a < n; ++a) st[a] = B[a].stencil_start(s[a]);

                // Rows and columns of the active functions.
                targets.clear();
                bool any = false;
                for (int f = 0; f < nf; ++f) {
                    toff[f] = static_cast<int>(targets.size());
                    const LocalFunction& lf = funcs[f];
                    int idx[3] = {0, 0, 0};
                    unsigned ext = 0;
                    for (int a = 0; a < n; ++a) {
                        const int t = st[a] + lf.loc[a];
                        if ((lf.axes >> a) & 1u) {
                            idx[a] = B[a].edge_storage(t);
                        } else {
                            idx[a] = B[a].node_storage(t);
                            if (B[a].extended(t)) ext |= 1u << a;
                        }
                    }
                    const int si = stag::detail::stratum_index(stratum_of(lf.axes), n);
                    if (ext != 0 && !natural) {
                        // Merge: the wall node's function joins that of the
                        // next node in (constant extension to the wall), as
                        // a row and as a column.
                        for (int a = 0; a < n; ++a)
                            if ((ext >> a) & 1u) idx[a] = std::clamp(idx[a], 0, B[a].N - 1);
                        ext = 0;
                    }
                    fdof[f] = ext == 0;
                    frow[f] = 0;
                    if (ext == 0) {
                        frow[f] = in_box(yowned[si], idx);
                        any = any || frow[f];
                        targets.push_back({{idx[0], idx[1], idx[2]}, 1, false});
                        continue;
                    }
                    // A wall node: the first wall axis keeps its extended
                    // cell, the others extrapolate along the face.
                    const int a0 = std::countr_zero(ext);
                    std::vector<Target> list{{{idx[0], idx[1], idx[2]}, 1, true}};
                    for (int a = a0 + 1; a < n; ++a) {
                        if (!((ext >> a) & 1u)) continue;
                        const int first = B[a].wall_extrapolation(st[a] + lf.loc[a], wex.data());
                        std::vector<Target> next;
                        for (const Target& tg : list)
                            for (int l = 0; l <= p; ++l) {
                                Target t2 = tg;
                                t2.idx[a] = B[a].node_storage(first + l);
                                t2.w *= wex[l];
                                next.push_back(t2);
                            }
                        list.swap(next);
                    }
                    const auto& xb = xowned[si];
                    for (const Target& tg : list) {
                        // Is the boundary cell in this rank's ghost layer?
                        bool mine = tg.idx[a0] < 0 ? xb.lo[a0] == 0 : xb.hi[a0] == B[a0].N;
                        for (int a = 0; a < n && mine; ++a)
                            if (a != a0) mine = tg.idx[a] >= xb.lo[a] && tg.idx[a] < xb.hi[a];
                        if (!mine) continue;
                        targets.push_back(tg);
                        any = true;
                    }
                }
                toff[nf] = static_cast<int>(targets.size());
                if (!any) continue;

                // Quadrature points of the source cell.
                CellAxis ax[3];
                for (int a = 0; a < n; ++a) ax[a] = cell_axis(a, s[a]);
                std::size_t npts = 1, ppa[3] = {1, 1, 1};
                for (int a = 0; a < n; ++a) {
                    ppa[a] = static_cast<std::size_t>(ax[a].npieces * q);
                    npts *= ppa[a];
                }
                xi.assign(npts * n, 0);
                wq.assign(npts, 1);
                coef.assign(npts * static_cast<std::size_t>(nf), 1);
                pcell.assign(npts * n, 0);
                for (std::size_t pt = 0; pt < npts; ++pt) {
                    std::size_t r = pt;
                    for (int a = 0; a < n; ++a) {
                        const std::size_t ia = r % ppa[a];
                        r /= ppa[a];
                        const Piece& pc = ax[a].pieces[ia / static_cast<std::size_t>(q)];
                        const int g = static_cast<int>(ia % static_cast<std::size_t>(q));
                        const Real len = pc.hi - pc.lo;
                        const Real z = pc.lo + gx[g] * len;
                        xi[pt * n + a] = wrap(G[a], z);
                        wq[pt] *= gw[g] * len;
                        pcell[pt * n + a] = pc.cell;
                        B[a].eval(s[a], z, &phi[static_cast<std::size_t>(a * (p + 1))],
                                  &edge[static_cast<std::size_t>(a * (p + 1))]);
                    }
                    for (int f = 0; f < nf; ++f) {
                        Real c = 1;
                        for (int a = 0; a < n; ++a) {
                            const std::size_t o = static_cast<std::size_t>(a * (p + 1) + funcs[f].loc[a]);
                            c *= ((funcs[f].axes >> a) & 1u) ? edge[o] : phi[o];
                        }
                        coef[pt * static_cast<std::size_t>(nf) + f] = c;
                    }
                }

                // Metric at the points.
                J.assign(npts * n * n, 0);
                if (mapped) {
                    mapped->jacobian(xi, J);
                } else {
                    for (std::size_t pt = 0; pt < npts; ++pt)
                        for (int a = 0; a < n; ++a) J[pt * n * n + a * n + a] = 1;
                }

                // Material at the points.
                if (material) {
                    mat.assign(npts * static_cast<std::size_t>(nmat), 0);
                    x.assign(npts * n, 0);
                    if (pwc) {
                        for (std::size_t pt = 0; pt < npts; ++pt)
                            for (int a = 0; a < n; ++a) {
                                int c = pcell[pt * n + a];
                                if (G[a].periodic) c = ((c % G[a].N) + G[a].N) % G[a].N;
                                x[pt * n + a] = G[a].centre(c);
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
                    for (std::size_t pt = 0; pt < npts; ++pt) {
                        Real* Kp = &mat[pt * static_cast<std::size_t>(nmat)];
                        material->matrix_at(std::span<const Real>(&x[pt * n], static_cast<std::size_t>(n)),
                                            std::span<Real>(Kp, static_cast<std::size_t>(nmat)));
                        if (frame) stag::detail::rotate_to_grid_frame(&J[pt * n * n], n, Kp);
                    }
                }

                // Local mass matrix: K[A][B] per point (metric and material
                // between the strata), then the basis functions.
                std::fill(M.begin(), M.end(), Real(0));
                K.assign(static_cast<std::size_t>(ns * ns), 0);
                for (std::size_t pt = 0; pt < npts; ++pt) {
                    const Real* Jp = &J[pt * n * n];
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
                            Real sum = 0;
                            for (int m = 0; m < n; ++m) sum += Ji[a * n + m] * Ji[b * n + m];
                            gi[a * n + b] = sum;
                        }
                    const Real* w = material ? &mat[pt * static_cast<std::size_t>(nmat)] : nullptr;
                    for (int ia = 0; ia < ns; ++ia)
                        for (int ib = ia; ib < ns; ++ib) {
                            const unsigned A = strata[ia], Bm = strata[ib];
                            Real kab;
                            if (tensor) {
                                Real sum = 0;
                                if (proxy == GalerkinProxy::OneForm) {
                                    const int a = std::countr_zero(A), b = std::countr_zero(Bm);
                                    for (int m = 0; m < n; ++m)
                                        for (int l = 0; l < n; ++l) sum += Ji[a * n + m] * w[m * n + l] * Ji[b * n + l];
                                    kab = sum * adet;
                                } else {
                                    const int a = std::countr_zero(all & ~A), b = std::countr_zero(all & ~Bm);
                                    for (int m = 0; m < n; ++m)
                                        for (int l = 0; l < n; ++l) sum += Jp[m * n + a] * w[m * n + l] * Jp[l * n + b];
                                    kab = ((a + b) % 2 ? -sum : sum) / adet;
                                }
                            } else {
                                kab = stag::detail::minor_det(gi, n, A, Bm) * adet;
                                if (w) kab *= w[0];
                            }
                            K[static_cast<std::size_t>(ia * ns + ib)] = kab;
                            K[static_cast<std::size_t>(ib * ns + ia)] = kab;
                        }
                    const Real* cp = &coef[pt * static_cast<std::size_t>(nf)];
                    for (int f = 0; f < nf; ++f) {
                        const Real wf = wq[pt] * cp[f];
                        if (wf == 0) continue;
                        const Real* Kf = &K[static_cast<std::size_t>(fstratum[f] * ns)];
                        Real* Mf = &M[static_cast<std::size_t>(f) * static_cast<std::size_t>(nf)];
                        for (int g = f; g < nf; ++g) Mf[g] += wf * cp[g] * Kf[fstratum[g]];
                    }
                }
                for (int f = 0; f < nf; ++f)
                    for (int g = 0; g < f; ++g)
                        M[static_cast<std::size_t>(f) * nf + g] = M[static_cast<std::size_t>(g) * nf + f];

                // Rows of the dofs: owned rows with dof columns, and every
                // row with the boundary cells in this rank's ghost layers.
                for (int f = 0; f < nf; ++f) {
                    if (!fdof[f]) continue;
                    const Target& rt = targets[static_cast<std::size_t>(toff[f])];
                    const unsigned rT = stratum_of(funcs[f].axes);
                    for (int g = 0; g < nf; ++g) {
                        const Real v = fsign[f] * M[static_cast<std::size_t>(f) * nf + g];
                        if (v == 0) continue;
                        const unsigned cT = stratum_of(funcs[g].axes);
                        const int cs = stag::detail::stratum_index(cT, n);
                        for (int e = toff[g]; e < toff[g + 1]; ++e) {
                            const Target& tg = targets[static_cast<std::size_t>(e)];
                            if (!tg.boundary && !frow[f]) continue;
                            for (int c = 0; c < ncomp; ++c) {
                                const PetscInt row = yg(rT, rt.idx[0], rt.idx[1], rt.idx[2], c);
                                if (tg.boundary) {
                                    bnd.rows.push_back(row);
                                    bnd.cols.push_back(xl.index(tg.idx[0], tg.idx[1], tg.idx[2], xs.s[cs][c]));
                                    bnd.vals.push_back(v * tg.w);
                                } else {
                                    ri.push_back(row);
                                    ci.push_back(xg(cT, tg.idx[0], tg.idx[1], tg.idx[2], c));
                                    vals.push_back(v);
                                }
                            }
                        }
                    }
                }
            }
    if (boundary) {
        int mine = bnd.vals.empty() ? 0 : 1, some = 0;
        MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(ydm));
        if (MPI_Allreduce(&mine, &some, 1, MPI_INT, MPI_MAX, comm) != MPI_SUCCESS)
            throw Error("galerkin_star: MPI_Allreduce failed");
        bnd.any = some != 0;
        *boundary = std::move(bnd);
    }
    return assemble_coo_global(ydm, xdm, ri, ci, vals, type);
}

} // namespace declib::detail
