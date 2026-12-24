// Internal: the cell geometry of the TRiSK operators on 2D structured grids
// (cells, incidences, kites, the twisted cells with their spokes and corners).
#pragma once

#include <array>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/forms/boundary_condition.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "stag/global_index.hpp"
#include "stag/reference_grid.hpp"

namespace declib::detail::trisk {

using stag::AxisGrid;

// A cell of the 2D complex: stratum (axis mask of the primal cell it is
// stored on) and element index, unwrapped.
struct Cell {
    unsigned axes = 0;
    int i = 0, j = 0;
};

// The grid seen by the TRiSK builders: sizes, periodicity, the grid mapping
// and the kite areas |primal cell (ci, cj) ∩ dual cell of vertex (wi, wj)|.
class TriskGrid {
public:
    TriskGrid(const FormSpace& V, bool metric, const char* who) : metric_(metric)
    {
        const DiscreteManifold& M = V.manifold();
        if (M.dimension() != 2) throw TypeError(std::string(who) + ": TRiSK operators need a two-dimensional grid");
        if (M.topology().backend() != Backend::Stag)
            throw TypeError(std::string(who) + ": TRiSK operators need a structured grid");
        mapping2_ = M.mapping().host(Orientation::Straight) == Complex::Primal;
        const Geometry& g = M.geometry();
        std::optional<std::array<AxisGrid, 3>> grids = stag::axis_grids(g);
        if (grids) {
            rect_ = true;
        } else {
            grids = stag::reference_axis_grids(g);
            if (!grids) throw TypeError(std::string(who) + ": needs a rectilinear or structured mapped geometry");
            mapped_ = dynamic_cast<const MappedGeometry*>(&g);
            if (metric && g.dual_placement() == DualPlacement::Barycentric)
                throw TypeError(std::string(who) +
                                ": metric weights need dual vertices at the reference centres (barycentric "
                                "dual placement is not supported); use TriskWeights::Combinatorial");
            if (metric && !mapped_) throw TypeError(std::string(who) + ": metric weights need a mapped geometry");
        }
        G_ = *grids;
        for (int a = 0; a < 2; ++a) {
            N_[a] = G_[a].N;
            periodic_[a] = G_[a].periodic;
        }
    }

    // True if straight forms live on the primal complex (S = primal, T = dual).
    [[nodiscard]] bool mapping2() const noexcept { return mapping2_; }
    // Cells along axis a, and whether it is periodic.
    [[nodiscard]] int N(int a) const noexcept { return N_[a]; }
    [[nodiscard]] bool periodic(int a) const noexcept { return periodic_[a]; }
    // Length of the primal edge i along axis a (reference lengths on mapped grids).
    [[nodiscard]] Real edge_length(int a, int i) const { return G_[a].vertex(i + 1) - G_[a].vertex(i); }

    // The wall loop of a primal wall edge: 0 when both axes are bounded (one
    // loop around the box), else 0 / 1 for the low / high wall of the bounded axis.
    [[nodiscard]] int wall_loop(const Cell& e) const
    {
        if (!periodic_[0] && !periodic_[1]) return 0;
        if (e.axes == 1u) return e.j == 0 ? 0 : 1;
        return e.i == 0 ? 0 : 1;
    }
    // Number of wall loops (0 on a periodic grid).
    [[nodiscard]] int wall_loops() const
    {
        const int bounded = (periodic_[0] ? 0 : 1) + (periodic_[1] ? 0 : 1);
        return bounded == 0 ? 0 : (bounded == 2 ? 1 : 2);
    }

    // Wraps index `i` along axis `a`; false if it is outside a bounded axis.
    // `cell_like`: the cell spans the axis (indices 0..N-1), else 0..N.
    [[nodiscard]] bool wrap(int a, int i, bool cell_like, int& out) const
    {
        if (periodic_[a]) {
            out = ((i % N_[a]) + N_[a]) % N_[a];
            return true;
        }
        out = i;
        return i >= 0 && i < N_[a] + (cell_like ? 0 : 1);
    }

    [[nodiscard]] bool wrap(const Cell& c, Cell& out) const
    {
        out.axes = c.axes;
        return wrap(0, c.i, (c.axes & 1u) != 0, out.i) && wrap(1, c.j, (c.axes & 2u) != 0, out.j);
    }

    [[nodiscard]] bool present(const Cell& c) const
    {
        Cell w;
        return wrap(c, w);
    }

    [[nodiscard]] bool same(const Cell& a, const Cell& b) const
    {
        Cell wa, wb;
        if (!wrap(a, wa) || !wrap(b, wb)) return false;
        return wa.axes == wb.axes && wa.i == wb.i && wa.j == wb.j;
    }

    // A primal edge on a wall (mapping I: zero flux through it).
    [[nodiscard]] bool wall_edge(const Cell& e) const
    {
        if (e.axes == 1u) return !periodic_[1] && (e.j == 0 || e.j == N_[1]);
        return !periodic_[0] && (e.i == 0 || e.i == N_[0]);
    }

    // Area of primal cell (ci, cj) inside the dual cell of its corner vertex
    // (ci + di, cj + dj), di, dj in {0, 1}; 1 for combinatorial weights. The
    // cell must be in the domain.
    [[nodiscard]] Real kite(int ci, int cj, int di, int dj) const
    {
        if (!metric_) return 1;
        int wi = 0, wj = 0;
        if (!wrap(0, ci, true, wi) || !wrap(1, cj, true, wj))
            throw Error("TRiSK: kite of a cell outside the domain (internal error)");
        const auto key = std::make_tuple(wi, wj, di, dj);
        if (auto it = cache_.find(key); it != cache_.end()) return it->second;
        Real lo[2], hi[2];
        const int c[2] = {wi, wj}, d[2] = {di, dj};
        for (int a = 0; a < 2; ++a) {
            lo[a] = d[a] == 0 ? G_[a].vertex(c[a]) : G_[a].centre(c[a]);
            hi[a] = d[a] == 0 ? G_[a].centre(c[a]) : G_[a].vertex(c[a] + 1);
        }
        Real area = 0;
        if (rect_) {
            area = (hi[0] - lo[0]) * (hi[1] - lo[1]);
        } else {
            // Integral of det J over the reference sub-box.
            constexpr int q = 6;
            std::vector<double> gx, gw;
            stag::detail::gauss_legendre(q, gx, gw);
            std::vector<Real> xi(2 * q * q), J(4 * q * q);
            for (int b = 0; b < q; ++b)
                for (int a = 0; a < q; ++a) {
                    xi[2 * (b * q + a)] = lo[0] + gx[a] * (hi[0] - lo[0]);
                    xi[2 * (b * q + a) + 1] = lo[1] + gx[b] * (hi[1] - lo[1]);
                }
            mapped_->jacobian(xi, J);
            for (int b = 0; b < q; ++b)
                for (int a = 0; a < q; ++a) {
                    const Real* m = &J[4 * (b * q + a)];
                    area += gw[a] * gw[b] * std::abs(m[0] * m[3] - m[1] * m[2]);
                }
            area *= (hi[0] - lo[0]) * (hi[1] - lo[1]);
        }
        cache_[key] = area;
        return area;
    }

    // Kite of primal cell c at vertex w (w a corner of c).
    [[nodiscard]] Real kite(const Cell& c, const Cell& w) const { return kite(c.i, c.j, w.i - c.i, w.j - c.j); }

private:
    bool metric_;
    bool mapping2_ = false;
    bool rect_ = false;
    const MappedGeometry* mapped_ = nullptr;
    std::array<AxisGrid, 3> G_;
    int N_[2] = {1, 1};
    bool periodic_[2] = {true, true};
    mutable std::map<std::tuple<int, int, int, int>, Real> cache_;
};

// Incidence of edge e in the boundary of primal 2-cell c (signs from
// orientation.hpp, as in the primal exterior derivative).
inline int primal_incidence(const Cell& c, const Cell& e)
{
    for (int b = 0; b < 2; ++b) {
        const unsigned face = 3u & ~(1u << b);
        if (e.axes != face) continue;
        const int s = stag::boundary_sign(3u, b);
        const int hi[2] = {c.i + (b == 0), c.j + (b == 1)};
        if (e.i == hi[0] && e.j == hi[1]) return s;
        if (e.i == c.i && e.j == c.j) return -s;
    }
    return 0;
}

// Incidence of the dual edge stored on primal edge e in the boundary of the
// dual 2-cell of vertex w (as in the dual exterior derivative).
inline int dual_incidence(const Cell& w, const Cell& e)
{
    for (int b = 0; b < 2; ++b) {
        if (e.axes != (1u << b)) continue;
        const int s = stag::boundary_sign(3u, b);
        const int lo[2] = {w.i - (b == 0), w.j - (b == 1)};
        if (e.i == w.i && e.j == w.j) return s;
        if (e.i == lo[0] && e.j == lo[1]) return -s;
    }
    return 0;
}

// Two primal vertices of primal edge e.
inline std::array<Cell, 2> edge_vertices(const Cell& e)
{
    return {Cell{0u, e.i, e.j}, Cell{0u, e.i + (e.axes == 1u), e.j + (e.axes == 2u)}};
}

// The two primal 2-cells next to primal edge e.
inline std::array<Cell, 2> edge_cells(const Cell& e)
{
    return {Cell{3u, e.i - (e.axes == 2u), e.j - (e.axes == 1u)}, Cell{3u, e.i, e.j}};
}

// The four corner vertices of primal 2-cell c.
inline std::array<Cell, 4> cell_vertices(const Cell& c)
{
    return {Cell{0u, c.i, c.j}, Cell{0u, c.i + 1, c.j}, Cell{0u, c.i, c.j + 1}, Cell{0u, c.i + 1, c.j + 1}};
}

// The four primal 2-cells around vertex w.
inline std::array<Cell, 4> vertex_cells(const Cell& w)
{
    return {Cell{3u, w.i - 1, w.j - 1}, Cell{3u, w.i, w.j - 1}, Cell{3u, w.i - 1, w.j}, Cell{3u, w.i, w.j}};
}

// A twisted 2-cell with its four edges ("spokes", stored on primal edges)
// counter-clockwise, and the straight 2-cell ("corner") between spokes k and
// k + 1. Spokes and corners outside the domain are kept: corners outside
// have zero R weight and spokes outside carry no dofs.
struct TwistedCell {
    Cell cell;
    std::array<Cell, 4> spokes;
    std::array<Cell, 4> corners;
    std::array<int, 4> dt{};               // incidence of each spoke in the twisted cell
    std::array<std::array<int, 2>, 4> ds{}; // incidence of spokes k, k + 1 in corner k
};

inline TwistedCell twisted_cell(const TriskGrid& g, const Cell& c)
{
    TwistedCell t;
    t.cell = c;
    const int i = c.i, j = c.j;
    if (g.mapping2()) {
        // Dual cell of vertex (i, j); corners are primal cells.
        t.spokes = {Cell{1u, i, j}, Cell{2u, i, j}, Cell{1u, i - 1, j}, Cell{2u, i, j - 1}};
        t.corners = {Cell{3u, i, j}, Cell{3u, i - 1, j}, Cell{3u, i - 1, j - 1}, Cell{3u, i, j - 1}};
        for (int k = 0; k < 4; ++k) t.dt[k] = dual_incidence(c, t.spokes[k]);
        for (int k = 0; k < 4; ++k) {
            t.ds[k][0] = primal_incidence(t.corners[k], t.spokes[k]);
            t.ds[k][1] = primal_incidence(t.corners[k], t.spokes[(k + 1) % 4]);
        }
    } else {
        // Primal cell (i, j); corners are dual cells of its vertices.
        t.spokes = {Cell{1u, i, j}, Cell{2u, i + 1, j}, Cell{1u, i, j + 1}, Cell{2u, i, j}};
        t.corners = {Cell{0u, i + 1, j}, Cell{0u, i + 1, j + 1}, Cell{0u, i, j + 1}, Cell{0u, i, j}};
        for (int k = 0; k < 4; ++k) t.dt[k] = primal_incidence(c, t.spokes[k]);
        for (int k = 0; k < 4; ++k) {
            t.ds[k][0] = dual_incidence(t.corners[k], t.spokes[k]);
            t.ds[k][1] = dual_incidence(t.corners[k], t.spokes[(k + 1) % 4]);
        }
    }
    for (int k = 0; k < 4; ++k)
        if (t.dt[k] == 0 || t.ds[k][0] == 0 || t.ds[k][1] == 0)
            throw Error("TRiSK: inconsistent cell incidences (internal error)");
    return t;
}

// R weight of twisted cell t at its corner k (zero for corners outside).
inline Real r_weight(const TriskGrid& g, const TwistedCell& t, int k)
{
    const Cell& v = t.corners[k];
    if (!g.present(v)) return 0;
    if (g.mapping2()) {
        // Primal cell v gets the part of the dual cell t.cell inside it.
        Real total = 0;
        for (const Cell& c : vertex_cells(t.cell))
            if (g.present(c)) total += g.kite(c, t.cell);
        return g.kite(v, t.cell) / total;
    }
    // Dual cell of vertex v gets the part of primal cell t.cell inside it.
    Real total = 0;
    for (const Cell& w : cell_vertices(t.cell)) total += g.kite(t.cell, w);
    return g.kite(t.cell, v) / total;
}

// Column b of the cell's contribution to W: y[k] = W_{spoke k, spoke b}.
// d_S of it at corner k must equal (R_k + gamma_k) D_T[t, b], with
// gamma = -1/2 at the two corners next to spoke b (the share of the flux
// through b that the neighbouring twisted cell takes back); the corner
// before b closes the loop because the weights sum to 1.
inline std::array<Real, 4> w_column(const TwistedCell& t, const std::array<Real, 4>& R, int b)
{
    std::array<Real, 4> y{};
    y[b] = 0;
    for (int step = 0; step < 3; ++step) {
        const int k = (b + step) % 4;
        const Real gamma = step == 0 ? Real(-0.5) : Real(0);
        y[(k + 1) % 4] = ((R[k] + gamma) * t.dt[b] - t.ds[k][0] * y[k]) / t.ds[k][1];
    }
    const int k = (b + 3) % 4;
    const Real lhs = t.ds[k][0] * y[k] + t.ds[k][1] * y[b];
    if (std::abs(lhs - (R[k] - 0.5) * t.dt[b]) > 1e-10)
        throw Error("TRiSK: R weights of a twisted cell do not sum to 1 (internal error)");
    return y;
}

// The open faces of the box (BoundaryRegion::face() or all()): the primal
// wall edges in them carry flux under twisted_on_primal.
class OpenFaces {
public:
    OpenFaces() = default;
    OpenFaces(const TriskGrid& g, const std::vector<BoundaryRegion>& regions, const char* who)
    {
        for (const BoundaryRegion& r : regions) {
            if (!r.label_name().empty())
                throw TypeError(std::string(who) + ": open boundaries are faces of a structured grid, not labels");
            if (r.is_all()) {
                for (int a = 0; a < 2; ++a)
                    if (!g.periodic(a)) open_[a][0] = open_[a][1] = true;
                continue;
            }
            const int a = *r.axis();
            if (a < 0 || a > 1) throw TypeError(std::string(who) + ": open face on an axis the grid does not have");
            if (g.periodic(a)) throw TypeError(std::string(who) + ": open face on a periodic axis");
            open_[a][r.side() == Side::High ? 1 : 0] = true;
        }
    }
    [[nodiscard]] bool any() const noexcept
    {
        return open_[0][0] || open_[0][1] || open_[1][0] || open_[1][1];
    }
    [[nodiscard]] bool face(int axis, int side) const noexcept { return open_[axis][side]; }
    // A primal wall edge in an open face (x-edges lie in the faces of axis 1).
    [[nodiscard]] bool edge(const TriskGrid& g, const Cell& e) const
    {
        if (!g.wall_edge(e)) return false;
        if (e.axes == 1u) return open_[1][e.j == 0 ? 0 : 1];
        return open_[0][e.i == 0 ? 0 : 1];
    }

private:
    bool open_[2][2] = {{false, false}, {false, false}};
};

inline PetscInt global(const stag::detail::GlobalIndex& gi, const TriskGrid& g, const Cell& c)
{
    Cell w;
    if (!g.wrap(c, w)) throw Error("TRiSK: index outside the domain (internal error)");
    return gi(w.axes, w.i, w.j, 0, 0);
}

inline void require_scalar(const FormSpace& V, const char* who)
{
    if (V.type().bundle.rank() != 1) throw TypeError(std::string(who) + ": TRiSK operators act on scalar forms");
}

} // namespace declib::detail::trisk
