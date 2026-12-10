// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/cross_pairing.hpp"

#include <algorithm>
#include <bit>
#include <optional>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "stag/global_index.hpp"
#include "stag/mgd_basis.hpp"
#include "stag/reference_grid.hpp"
#include "stag/stencil.hpp"

namespace declib::detail {

namespace {

using stag::AxisGrid;
using stag::detail::AxisBasis;

// Sparse rows of a 1D cross matrix: for each row storage index (offset by
// one, so the extended boundary cell -1 is row 0), the (column storage, value)
// pairs.
struct Table {
    int offset = 1;
    std::vector<std::vector<std::pair<int, Real>>> rows;

    void add(int r, int c, Real v)
    {
        auto& row = rows[static_cast<std::size_t>(r + offset)];
        for (auto& e : row)
            if (e.first == c) {
                e.second += v;
                return;
            }
        row.emplace_back(c, v);
    }
    [[nodiscard]] const std::vector<std::pair<int, Real>>& row(int r) const
    {
        return rows[static_cast<std::size_t>(r + offset)];
    }
};

// The two 1D cross matrices of one axis, by storage indices, in both
// orientations: node[t][j] = int phi~_t e_j (dual node rows, primal edge
// columns; dual node storage -1 and N are the wall nodes of a bounded axis)
// and edge[s][j] = int e~_s phi_j (dual interval rows, primal node columns),
// plus their transposes (primal rows).
struct AxisCross {
    Table node, edge, node_t, edge_t;
};

AxisCross axis_cross(const AxisGrid& g, int p)
{
    const AxisBasis P = AxisBasis::make(g, false, p);
    const AxisBasis D = AxisBasis::make(g, true, p);
    const int N = g.N;
    AxisCross out;
    const std::size_t nr = static_cast<std::size_t>(N + 3);
    out.node.rows.resize(nr);
    out.edge.rows.resize(nr);
    out.node_t.rows.resize(nr);
    out.edge_t.rows.resize(nr);
    std::vector<double> gx, gw;
    stag::detail::gauss_legendre(p + 1, gx, gw);
    std::vector<Real> pphi(static_cast<std::size_t>(p + 1)), pe(static_cast<std::size_t>(p + 1));
    std::vector<Real> dphi(static_cast<std::size_t>(p + 1)), de(static_cast<std::size_t>(p + 1));
    for (int c = 0; c < N; ++c)
        for (int half = 0; half < 2; ++half) {
            // The half of primal cell c on one side of its centre lies in dual
            // interval c (low half) or c + 1 (high half).
            const Real lo = half == 0 ? g.vertex(c) : g.centre(c);
            const Real hi = half == 0 ? g.centre(c) : g.vertex(c + 1);
            const int sd = c + half;
            const int pst = P.stencil_start(c), dst = D.stencil_start(sd);
            for (std::size_t q = 0; q < gx.size(); ++q) {
                const Real x = lo + gx[q] * (hi - lo), w = gw[q] * (hi - lo);
                P.eval(c, x, pphi.data(), pe.data());
                D.eval(sd, x, dphi.data(), de.data());
                // int phi~_t e_j: dual nodes against primal edges.
                for (int l = 0; l <= p; ++l)
                    for (int m = 0; m < p; ++m) {
                        const Real v = w * dphi[static_cast<std::size_t>(l)] * pe[static_cast<std::size_t>(m)];
                        if (v == 0) continue;
                        const int t = D.node_storage(dst + l), j = P.edge_storage(pst + m);
                        out.node.add(t, j, v);
                        out.node_t.add(j, t, v);
                    }
                // int e~_s phi_j: dual intervals against primal nodes.
                for (int l = 0; l < p; ++l)
                    for (int m = 0; m <= p; ++m) {
                        const Real v = w * de[static_cast<std::size_t>(l)] * pphi[static_cast<std::size_t>(m)];
                        if (v == 0) continue;
                        const int s = D.edge_storage(dst + l), j = P.node_storage(pst + m);
                        out.edge.add(s, j, v);
                        out.edge_t.add(j, s, v);
                    }
            }
        }
    return out;
}

} // namespace

AxisCrossDense axis_cross_dense(const stag::AxisGrid& g, int p)
{
    const AxisCross X = axis_cross(g, p);
    AxisCrossDense d;
    const int N = g.N;
    d.nn = N;                          // dual node dofs (storage 0..N-1) x primal edges
    d.ne = g.periodic ? N : N + 1;     // dual intervals x primal nodes
    d.node.assign(static_cast<std::size_t>(d.nn) * d.nn, 0);
    d.edge.assign(static_cast<std::size_t>(d.ne) * d.ne, 0);
    for (int r = 0; r < d.nn; ++r)
        for (const auto& e : X.node.row(r))
            if (e.first >= 0 && e.first < d.nn) d.node[static_cast<std::size_t>(r) * d.nn + e.first] += e.second;
    for (int r = 0; r < d.ne; ++r)
        for (const auto& e : X.edge.row(r)) d.edge[static_cast<std::size_t>(r) * d.ne + e.first] += e.second;
    return d;
}

Mat cross_pairing(DM rdm, DM cdm, const Geometry& geometry, int k, int ncomp, int p, bool transpose, MatType type,
                  GalerkinBoundary* boundary)
{
    const int n = geometry.topology().dimension();
    std::optional<std::array<AxisGrid, 3>> grids = stag::axis_grids(geometry);
    if (!grids) grids = stag::reference_axis_grids(geometry);
    if (!grids) throw TypeError("HodgeStar: the cross pairing needs a rectilinear or structured mapped geometry");
    const auto& G = *grids;
    const unsigned all = (1u << n) - 1u;

    std::array<AxisCross, 3> X;
    std::array<AxisBasis, 3> D;
    for (int a = 0; a < n; ++a) {
        X[a] = axis_cross(G[a], p);
        D[a] = AxisBasis::make(G[a], true, p);
    }

    const stag::detail::GlobalIndex rg(rdm), cg(cdm);
    const auto cl = stag::detail::local_layout(cdm);
    const auto cs = stag::detail::slots_of(cdm, n);
    PetscInt c0[3] = {0, 0, 0}, cm[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetCorners(rdm, &c0[0], &c0[1], &c0[2], &cm[0], &cm[1], &cm[2], nullptr, nullptr, nullptr));

    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    GalerkinBoundary bnd;
    std::vector<Real> wex(static_cast<std::size_t>(p + 1));
    // The wall nodes of the dual basis read natural data at every order,
    // also for the Whitney basis (p = 1), whose Mass star merges them into
    // the next node in: merged wall functions do not commute with the dual d
    // (the half dual cells at the walls), and the cross pairing must. Without
    // transpose the wall nodes are rows this rank does not own (dropped).

    for (unsigned A = 0; A <= all; ++A) {
        if (std::popcount(A) != k) continue;
        const auto rowned = stag::detail::owned_cells(rdm, A);
        const auto cowned = stag::detail::owned_cells(cdm, A);
        // The 1D table of each axis for this stratum and orientation.
        const Table* T[3] = {nullptr, nullptr, nullptr};
        for (int a = 0; a < n; ++a) {
            const bool in = (A >> a) & 1u;
            T[a] = transpose ? (in ? &X[a].node_t : &X[a].edge_t) : (in ? &X[a].node : &X[a].edge);
        }
        // Rows: the owned ones, and with transpose those whose wall columns
        // read boundary cells in this rank's ghost layers (any row owner).
        int lo[3] = {0, 0, 0}, hi[3] = {1, 1, 1};
        for (int a = 0; a < n; ++a) {
            lo[a] = rowned.lo[a];
            hi[a] = rowned.hi[a];
            if (transpose && !G[a].periodic) {
                const int ext = static_cast<int>(G[a].N) + (((A >> a) & 1u) ? 0 : 1);
                lo[a] = std::max(0, static_cast<int>(c0[a]) - p - 2);
                hi[a] = std::min(ext, static_cast<int>(c0[a] + cm[a]) + p + 2);
            }
        }
        for (int r2 = lo[2]; r2 < hi[2]; ++r2)
            for (int r1 = lo[1]; r1 < hi[1]; ++r1)
                for (int r0 = lo[0]; r0 < hi[0]; ++r0) {
                    const int r[3] = {r0, r1, r2};
                    bool owned = true;
                    for (int a = 0; a < n; ++a) owned = owned && r[a] >= rowned.lo[a] && r[a] < rowned.hi[a];
                    const std::vector<std::pair<int, Real>>* L[3] = {nullptr, nullptr, nullptr};
                    std::size_t len[3] = {1, 1, 1};
                    for (int a = 0; a < n; ++a) {
                        L[a] = &T[a]->row(r[a]);
                        len[a] = L[a]->size();
                    }
                    for (std::size_t i2 = 0; i2 < len[2]; ++i2)
                        for (std::size_t i1 = 0; i1 < len[1]; ++i1)
                            for (std::size_t i0 = 0; i0 < len[0]; ++i0) {
                                const std::size_t ii[3] = {i0, i1, i2};
                                int col[3] = {0, 0, 0};
                                Real v = 1;
                                unsigned ext = 0;
                                for (int a = 0; a < n; ++a) {
                                    const auto& e = (*L[a])[ii[a]];
                                    col[a] = e.first;
                                    v *= e.second;
                                    // Wall nodes of the dual basis (transpose: columns).
                                    if (transpose && ((A >> a) & 1u) && !G[a].periodic &&
                                        (e.first < 0 || e.first >= G[a].N))
                                        ext |= 1u << a;
                                }
                                if (v == 0) continue;
                                if (ext == 0) {
                                    if (!owned) continue;
                                    for (int c = 0; c < ncomp; ++c) {
                                        ri.push_back(rg(A, r[0], r[1], r[2], c));
                                        ci.push_back(cg(A, col[0], col[1], col[2], c));
                                        vals.push_back(v);
                                    }
                                    continue;
                                }
                                // A wall function: the first wall axis keeps its
                                // extended cell, the others extrapolate along the face.
                                const int a0 = std::countr_zero(ext);
                                struct Tg {
                                    int idx[3];
                                    Real w;
                                };
                                std::vector<Tg> list{{{col[0], col[1], col[2]}, 1}};
                                for (int a = a0 + 1; a < n; ++a) {
                                    if (!((ext >> a) & 1u)) continue;
                                    const int t = col[a] < 0 ? 0 : D[a].M;
                                    const int first = D[a].wall_extrapolation(t, wex.data());
                                    std::vector<Tg> next;
                                    for (const Tg& tg : list)
                                        for (int l = 0; l <= p; ++l) {
                                            Tg t2 = tg;
                                            t2.idx[a] = D[a].node_storage(first + l);
                                            t2.w *= wex[static_cast<std::size_t>(l)];
                                            next.push_back(t2);
                                        }
                                    list.swap(next);
                                }
                                const int si = stag::detail::stratum_index(A, n);
                                for (const Tg& tg : list) {
                                    bool mine = tg.idx[a0] < 0 ? cowned.lo[a0] == 0 : cowned.hi[a0] == G[a0].N;
                                    for (int a = 0; a < n && mine; ++a)
                                        if (a != a0) mine = tg.idx[a] >= cowned.lo[a] && tg.idx[a] < cowned.hi[a];
                                    if (!mine) continue;
                                    for (int c = 0; c < ncomp; ++c) {
                                        bnd.rows.push_back(rg(A, r[0], r[1], r[2], c));
                                        bnd.cols.push_back(cl.index(tg.idx[0], tg.idx[1], tg.idx[2], cs.s[si][c]));
                                        bnd.vals.push_back(v * tg.w);
                                    }
                                }
                            }
                }
    }
    if (boundary) {
        int mine = bnd.vals.empty() ? 0 : 1, some = 0;
        MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(rdm));
        if (MPI_Allreduce(&mine, &some, 1, MPI_INT, MPI_MAX, comm) != MPI_SUCCESS)
            throw Error("cross_pairing: MPI_Allreduce failed");
        bnd.any = some != 0;
        *boundary = std::move(bnd);
    }
    return assemble_coo_global(rdm, cdm, ri, ci, vals, type);
}

} // namespace declib::detail
