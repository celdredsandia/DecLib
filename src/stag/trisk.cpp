#include "stag/trisk.hpp"

#include <array>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <tuple>

#include "declib/core/error.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "stag/global_index.hpp"
#include "stag/measure_reader.hpp"
#include "stag/reference_grid.hpp"
#include "stag/stencil.hpp"

namespace declib::detail {

namespace {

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
int primal_incidence(const Cell& c, const Cell& e)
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
int dual_incidence(const Cell& w, const Cell& e)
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
std::array<Cell, 2> edge_vertices(const Cell& e)
{
    return {Cell{0u, e.i, e.j}, Cell{0u, e.i + (e.axes == 1u), e.j + (e.axes == 2u)}};
}

// The two primal 2-cells next to primal edge e.
std::array<Cell, 2> edge_cells(const Cell& e)
{
    return {Cell{3u, e.i - (e.axes == 2u), e.j - (e.axes == 1u)}, Cell{3u, e.i, e.j}};
}

// The four corner vertices of primal 2-cell c.
std::array<Cell, 4> cell_vertices(const Cell& c)
{
    return {Cell{0u, c.i, c.j}, Cell{0u, c.i + 1, c.j}, Cell{0u, c.i, c.j + 1}, Cell{0u, c.i + 1, c.j + 1}};
}

// The four primal 2-cells around vertex w.
std::array<Cell, 4> vertex_cells(const Cell& w)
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

TwistedCell twisted_cell(const TriskGrid& g, const Cell& c)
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
Real r_weight(const TriskGrid& g, const TwistedCell& t, int k)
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
std::array<Real, 4> w_column(const TwistedCell& t, const std::array<Real, 4>& R, int b)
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

PetscInt global(const stag::detail::GlobalIndex& gi, const TriskGrid& g, const Cell& c)
{
    Cell w;
    if (!g.wrap(c, w)) throw Error("TRiSK: index outside the domain (internal error)");
    return gi(w.axes, w.i, w.j, 0, 0);
}

void require_scalar(const FormSpace& V, const char* who)
{
    if (V.type().bundle.rank() != 1) throw TypeError(std::string(who) + ": TRiSK operators act on scalar forms");
}

} // namespace

TriskCoo trisk_r_coo(const FormSpace& t2, const FormSpace& s2, bool metric)
{
    require_scalar(t2, "TriskR");
    const TriskGrid g(t2, metric, "TriskR");
    const stag::detail::GlobalIndex rg(s2.dm()), cg(t2.dm());
    TriskCoo out;
    const unsigned rows = g.mapping2() ? 3u : 0u;
    const auto box = stag::detail::owned_cells(s2.dm(), rows);
    for (int j = box.lo[1]; j < box.hi[1]; ++j)
        for (int i = box.lo[0]; i < box.hi[0]; ++i) {
            const Cell r{rows, i, j};
            const PetscInt ri = global(rg, g, r);
            if (g.mapping2()) {
                // Primal cell r takes from the dual cells of its vertices.
                for (const Cell& w : cell_vertices(r)) {
                    Real total = 0;
                    for (const Cell& c : vertex_cells(w))
                        if (g.present(c)) total += g.kite(c, w);
                    out.ri.push_back(ri);
                    out.ci.push_back(global(cg, g, w));
                    out.v.push_back(g.kite(r, w) / total);
                }
            } else {
                // The dual cell of vertex r takes from the primal cells around it.
                for (const Cell& c : vertex_cells(r)) {
                    if (!g.present(c)) continue;
                    Real total = 0;
                    for (const Cell& w : cell_vertices(c)) total += g.kite(c, w);
                    out.ri.push_back(ri);
                    out.ci.push_back(global(cg, g, c));
                    out.v.push_back(g.kite(c, r) / total);
                }
            }
        }
    return out;
}

TriskCoo trisk_w_coo(const FormSpace& t1, const FormSpace& s1, bool metric)
{
    require_scalar(t1, "TriskW");
    const TriskGrid g(t1, metric, "TriskW");
    const stag::detail::GlobalIndex rg(s1.dm()), cg(t1.dm());
    TriskCoo out;
    for (unsigned A = 1; A <= 2; ++A) {
        const auto box = stag::detail::owned_cells(s1.dm(), A);
        for (int j = box.lo[1]; j < box.hi[1]; ++j)
            for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                const Cell a{A, i, j};
                const PetscInt ri = global(rg, g, a);
                // The twisted 2-cells with a among their spokes.
                const std::array<Cell, 2> cells =
                    g.mapping2() ? edge_vertices(a) : edge_cells(a);
                for (const Cell& c : cells) {
                    if (!g.present(c)) continue;
                    const TwistedCell t = twisted_cell(g, c);
                    int ka = -1;
                    for (int k = 0; k < 4; ++k)
                        if (g.same(t.spokes[k], a)) ka = k;
                    if (ka < 0) throw Error("TriskW: spoke not found (internal error)");
                    std::array<Real, 4> R{};
                    for (int k = 0; k < 4; ++k) R[k] = r_weight(g, t, k);
                    for (int b = 0; b < 4; ++b) {
                        if (b == ka) continue;
                        const Cell& e = t.spokes[b];
                        // Fluxes: dofs in the domain; under mapping I none through walls.
                        if (!g.present(e)) continue;
                        if (!g.mapping2() && g.wall_edge(e)) continue;
                        const Real v = w_column(t, R, b)[ka];
                        if (v == 0) continue;
                        out.ri.push_back(ri);
                        out.ci.push_back(global(cg, g, e));
                        out.v.push_back(v);
                    }
                }
            }
    }
    return out;
}

TriskCoo trisk_phi_coo(const FormSpace& t2, const FormSpace& edges, bool metric)
{
    require_scalar(t2, "Phi");
    const TriskGrid g(t2, metric, "Phi");
    const stag::detail::GlobalIndex rg(t2.dm()), cg(edges.dm());
    TriskCoo out;
    const unsigned rows = g.mapping2() ? 0u : 3u;
    const auto box = stag::detail::owned_cells(t2.dm(), rows);
    for (int j = box.lo[1]; j < box.hi[1]; ++j)
        for (int i = box.lo[0]; i < box.hi[0]; ++i) {
            const Cell c{rows, i, j};
            const PetscInt ri = global(rg, g, c);
            const TwistedCell t = twisted_cell(g, c);
            for (const Cell& e : t.spokes) {
                if (!g.present(e)) continue;
                const auto ends = edge_vertices(e);
                const auto sides = edge_cells(e);
                Real mine = 0, total = 0;
                if (g.mapping2()) {
                    // Diamond of e split between the dual cells of its two ends.
                    for (const Cell& w : ends) {
                        Real piece = 0;
                        for (const Cell& s : sides)
                            if (g.present(s)) piece += g.kite(s, w);
                        total += piece;
                        if (g.same(w, c)) mine = piece;
                    }
                } else {
                    // Diamond of e split between the primal cells on its two sides.
                    for (const Cell& s : sides) {
                        if (!g.present(s)) continue;
                        const Real piece = g.kite(s, ends[0]) + g.kite(s, ends[1]);
                        total += piece;
                        if (g.same(s, c)) mine = piece;
                    }
                }
                out.ri.push_back(ri);
                out.ci.push_back(global(cg, g, e));
                out.v.push_back(mine / total);
            }
        }
    return out;
}

Vec trisk_cell_measures(const FormSpace& v2)
{
    const int n = v2.manifold().dimension();
    const CellSet cells = v2.cells();
    const MeasureReader m(v2.manifold().geometry().measure(cells), n);
    DM dm = v2.dm();
    const unsigned axes = cells.complex == Complex::Primal ? 3u : 0u;
    const auto layout = stag::detail::local_layout(dm);
    const auto slots = stag::detail::slots_of(dm, n);
    const int si = stag::detail::stratum_index(axes, n);
    Vec loc, out;
    DECLIB_PETSC(DMCreateLocalVector(dm, &loc));
    DECLIB_PETSC(VecSet(loc, 1));
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(loc, &a));
    const auto box = stag::detail::owned_cells(dm, axes);
    for (int j = box.lo[1]; j < box.hi[1]; ++j)
        for (int i = box.lo[0]; i < box.hi[0]; ++i) {
            const int idx[3] = {i, j, 0};
            a[layout.index(i, j, 0, slots.s[si][0])] = m(axes, idx);
        }
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    DECLIB_PETSC(DMCreateGlobalVector(dm, &out));
    DECLIB_PETSC(DMLocalToGlobal(dm, loc, INSERT_VALUES, out));
    DECLIB_PETSC(VecDestroy(&loc));
    return out;
}

Mat assemble_trisk(DM ydm, DM xdm, const TriskCoo& coo, MatType type)
{
    std::vector<PetscInt> ri = coo.ri, ci = coo.ci;
    std::vector<PetscScalar> v = coo.v;
    return assemble_coo_global(ydm, xdm, ri, ci, v, type);
}

} // namespace declib::detail
