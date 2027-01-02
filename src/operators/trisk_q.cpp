// The TRiSK PV flux Q: a graph of two nodes, the edge values of the potential
// vorticity (centred, APVM, WENO) and the flux on the stencil of W with those
// edge values as coefficients and the wall rules of straight_on_primal(). With
// TriskQOptions::depth_ratio two more nodes give the numbers of an edge that
// the cap of the coefficients compares.
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/trisk.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include "detail/spaces.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "ir/matrix.hpp"
#include "ir/num.hpp"
#include "operators/edge_bounds.hpp"
#include "operators/node_helpers.hpp"
#include "operators/statement_node.hpp"
#include "stag/boundary.hpp"
#include "stag/local_copy.hpp"
#include "stag/measure_reader.hpp"
#include "stag/stencil.hpp"
#include "stag/trisk.hpp"
#include "stag/trisk_weno.hpp"

namespace declib {

namespace detail {

using namespace trisk;

namespace {

void require_form(const Form& f, const SpacePtr& V, const std::string& who, const char* what)
{
    if (!f.space().same_type_as(*V))
        throw TypeError(who + ": " + what + " is a " + to_string(f.type()) + ", expected a " + to_string(V->type()));
}

} // namespace

// The weights that the statements of Q read, by row (a straight edge e).
struct TriskQTables {
    using Table = std::shared_ptr<const ir::MatrixStencil>;
    // Over the potential vorticity q: its centred edge values, the APVM
    // differences across and along e, the six places of the WENO line
    // (weight 1 where it has one). The widths of the line's cells, over the
    // straight 1-forms (the row itself): relative, and 1 where there is none.
    Table cen, g1, gw;
    std::array<Table, 6> pen, width;
    // The velocities across and along e, over W star u's columns and over u;
    // the first is over the columns of W, so of the flux F it gives the one
    // of the straight 2-cells' mass along the line.
    Table vel_v, vel_w;
    // The cells that the bound of the edge values reads: the line and the
    // neighbours off it of the two ends (weight 1 where there is one).
    std::array<Table, 6> bound;
    std::array<std::vector<Table>, 2> near;
    // The flux: the weights of the columns t that go with the edge value of
    // the row (mr), of the column (mc), and with the wall rule (m3).
    Table mr, mc, m3;
    // By wall loop (QWallRule::LoopMean): the weights of the pairs on it,
    // and those of the mean of the edge values along it (one per wall edge).
    std::vector<Table> m3_loop, mean;
    // The boundary datum of q at a wall edge, and the flux slots (natural
    // data of F) that it multiplies (straight_on_primal with open faces).
    Table bq, slot;
    // A corner of the box with an open face, at the low and the high end of
    // the wall edge of the other face there: the datum of q at the wall edge
    // of the open face, and the slots that it multiplies.
    std::array<Table, 2> corner_bq, corner_slot;
    // The cap of the coefficients (TriskQOptions::depth_ratio): the two ends of the edge value, over q (weight 1)
    // and over R h (weight 1 / measure); the depth at a wall edge that has a boundary datum, over the mass; and
    // the twisted 2-cells beside the edge, over the mass (weights 1 / measure).
    std::array<Table, 2> end, end_depth, beside;
    Table wall_depth;
};

// The grid data of Q: checks the options and builds the tables.
class TriskQCore {
public:
    TriskQCore(SpacePtr t1, TriskQOptions o)
        : t1_(std::move(t1)), opt_(std::move(o)), bound_(opt_.bound, "TriskQ")
    {
        const char* who = "TriskQ";
        require_domain_space(*t1_, who);
        const FormType want{1, Orientation::Twisted, Bundle::scalar()};
        if (!(t1_->type() == want))
            throw TypeError(std::string(who) + ": expected a space of " + to_string(want) + "s, got " +
                            to_string(t1_->type()) + "s");
        const TriskGrid g(*t1_, opt_.weights == TriskWeights::Metric, who);
        require_open_supported(*t1_, opt_.open, who);
        const DiscreteManifold& M = t1_->manifold();
        s1_ = M.space(1, Orientation::Straight);
        t0_ = M.space(0, Orientation::Twisted);
        mapping2_ = g.mapping2();
        if (opt_.weno_order != 3 && opt_.weno_order != 5)
            throw TypeError(std::string(who) + ": the WENO order must be 3 or 5");
        require_weno_weights(opt_.weno_weights, who);
        if (opt_.centered_order != 2 && opt_.centered_order != 4 && opt_.centered_order != 6)
            throw TypeError(std::string(who) + ": the centered order must be 2, 4 or 6");
        if (opt_.apvm_c < 0) throw TypeError(std::string(who) + ": the APVM constant must not be negative");
        if (!opt_.star && needs_velocity()) opt_.star = HodgeStar::create(s1_);
        if (needs_velocity() &&
            (!opt_.star->domain()->same_type_as(*s1_) || !opt_.star->range()->same_type_as(*t1_)))
            throw TypeError(std::string(who) + ": the Hodge star must map " + to_string(s1_->type()) + "s to " +
                            to_string(t1_->type()) + "s");
        const bool weno = opt_.edge == QEdgeReconstruction::Weno;
        if (weno || long_centered()) {
            PetscInt sw = 0;
            DECLIB_PETSC(DMStagGetStencilWidth(t0_->dm(), &sw));
            const int order = weno ? opt_.weno_order : opt_.centered_order;
            const PetscInt need = weno ? (order + 1) / 2 : order / 2;
            if (sw < need)
                throw TypeError(std::string(who) + (weno ? ": WENO" : ": centered") + " edge values of order " +
                                std::to_string(order) + " need a topology stencil width of at least " +
                                std::to_string(need) + ", got " + std::to_string(sw));
        }
        bound_.require_width(t0_->dm(), who);
        if (opt_.depth_ratio != 0) {
            if (!(opt_.depth_ratio >= 1))
                throw TypeError(std::string(who) + ": the depth ratio of the cap must be at least 1 (0 for none)");
            if (opt_.scheme != QScheme::EnergyConserving)
                throw TypeError(std::string(who) + ": the cap by the depth needs QScheme::EnergyConserving");
            r_ = TriskR::create(M.space(2, Orientation::Twisted), opt_.weights);
        }
        rule_ = (mapping2_ && g.wall_loops() > 0) ? opt_.wall_rule : QWallRule::Plain;
        nloops_ = g.wall_loops();
        slots_ = trisk_has_slots(*t1_, opt_.open);

        s1lay_ = stag::detail::local_layout(s1_->dm());
        t1lay_ = stag::detail::local_layout(t1_->dm());
        t0lay_ = stag::detail::local_layout(t0_->dm());
        const auto s1slots = stag::detail::slots_of(s1_->dm(), 2);
        const auto t1slots = stag::detail::slots_of(t1_->dm(), 2);
        const auto t0slots = stag::detail::slots_of(t0_->dm(), 2);
        for (unsigned A = 1; A <= 2; ++A) {
            s1slot_[A] = s1slots.s[stag::detail::stratum_index(A, 2)][0];
            t1slot_[A] = t1slots.s[stag::detail::stratum_index(A, 2)][0];
        }
        q_axes_ = mapping2_ ? 3u : 0u;
        // u_e / |e| is the velocity along +e (edges point along the positive
        // axis, dual edges along the complementary one). (W star u)_e / |e| is
        // the velocity rotated onto e: star carries the sign of
        // dx^A ^ dx^(A^c), and the rotation of W runs the other way round
        // when the twisted cells are the dual ones (straight_on_primal).
        for (unsigned A = 1; A <= 2; ++A)
            sign_v_[A] = (mapping2_ ? -1 : 1) * stag::complement_sign(A, 2);
        t0slot_ = t0slots.s[stag::detail::stratum_index(q_axes_, 2)][0];

        build_edges(g);
        build_tables(g);
        if (capped()) build_cap_tables(g);
        edges_ = {};
    }

    const SpacePtr& t0() const noexcept { return t0_; }
    const SpacePtr& t1() const noexcept { return t1_; }
    const SpacePtr& s1() const noexcept { return s1_; }
    const TriskQOptions& options() const noexcept { return opt_; }
    const TriskQTables& tables() const noexcept { return tables_; }
    bool needs_velocity() const noexcept { return opt_.edge != QEdgeReconstruction::Centered; }
    // Centered edge values on lines of four or six points.
    bool long_centered() const noexcept { return opt_.edge == QEdgeReconstruction::Centered && opt_.centered_order > 2; }
    const EdgeBoundRule& bound() const noexcept { return bound_; }
    bool bounded() const noexcept { return bound_.active(); }
    // Whether the coefficients are capped by the depth, and R of the mass then.
    bool capped() const noexcept { return r_ != nullptr; }
    const std::shared_ptr<const TriskR>& ratio() const noexcept { return r_; }
    bool linear_in_q() const noexcept { return opt_.edge != QEdgeReconstruction::Weno && !bounded() && !capped(); }
    // Whether the derivatives in q are those of a branch.
    bool by_branch_in_q() const noexcept { return bounded() || capped(); }
    // Whether the edge values have a derivative in the velocity other than
    // zero: not the centred ones, which do not read it, nor WENO by its sign.
    bool smooth_in_velocity() const noexcept
    {
        return opt_.edge == QEdgeReconstruction::Apvm ||
               (opt_.edge == QEdgeReconstruction::Weno && opt_.weno_upwind == QWenoUpwind::Smooth);
    }
    // Whether the edge values, and the flux by itself, read natural boundary
    // data of q, and the flux those of F (the same on every rank).
    bool edges_read_data() const noexcept { return edges_data_; }
    bool flux_reads_q() const noexcept { return rule_ == QWallRule::BoundaryData || slots_; }
    bool flux_reads_flux_data() const noexcept { return slots_; }
    bool loop_mean() const noexcept { return rule_ == QWallRule::LoopMean; }

private:
    struct Edge {
        Cell cell;
        int sloc = 0;          // local index, straight 1-form layout
        bool wall = false;     // a wall edge of the Kelvin rule
        int loop = 0;          // its wall loop
        Real le = 1, lb = 1;   // lengths of e and of the twisted edge across it
        std::array<int, 6> pencil{-1, -1, -1, -1, -1, -1}; // q local indices; 2, 3 the ends
        std::array<Real, 6> width{1, 1, 1, 1, 1, 1};       // of their cells, relative; 0 for a boundary datum
        std::array<std::vector<int>, 2> endavg;           // q averaged at the two ends of e
        std::array<int, 2> cen{-1, -1};
        int ncen = 0;
        std::vector<std::pair<int, Real>> centre;          // the weights of the centered edge value
        std::array<int, 6> bound{-1, -1, -1, -1, -1, -1}; // cells of the bound: the line, off it
        std::array<std::vector<int>, 2> near;
        int bq = -1; // q local index of its boundary datum (straight_on_primal wall edges)
    };

    MPI_Comm comm() const { return PetscObjectComm(reinterpret_cast<PetscObject>(t1_->dm())); }

    int q_local(const Cell& c) const { return t0lay_.index(c.i, c.j, 0, t0slot_); }

    // The q point at cell c of the q stratum, or -1: points in the domain,
    // and (straight_on_primal) the boundary data of a wall-edge midpoint
    // just outside a bounded axis.
    int q_point(const TriskGrid& g, const Cell& c, bool boundary_ok) const
    {
        if (g.present(c)) return q_local(c);
        if (!boundary_ok || !mapping2_) return -1;
        // Exactly one index just outside a bounded axis.
        int outside = 0;
        for (int a = 0; a < 2; ++a) {
            const int i = a == 0 ? c.i : c.j;
            if (g.periodic(a)) continue;
            if (i == -1 || i == g.N(a)) ++outside;
            else if (i < -1 || i > g.N(a)) return -1;
        }
        return outside == 1 ? q_local(c) : -1;
    }

    // The boundary datum cell of wall edge e (straight_on_primal).
    static Cell boundary_cell(const TriskGrid& g, const Cell& e)
    {
        if (e.axes == 1u) return Cell{3u, e.i, e.j == 0 ? -1 : g.N(1)};
        return Cell{3u, e.i == 0 ? -1 : g.N(0), e.j};
    }

    // The centered weights of edge e: the point value at e of the polynomial
    // with the means of the longest line of up to centered_order points in
    // the domain. The mean of the ends for order 2, and where another edge
    // value falls back to it.
    void set_centre(Edge& e, const TriskGrid& g, const std::array<Cell, 2>& ends, int axis) const
    {
        const auto inside = [&](int m) {
            Cell c = m < 3 ? ends[0] : ends[1];
            (axis == 0 ? c.i : c.j) += m < 3 ? m - 2 : m - 3;
            return g.present(c);
        };
        int half = long_centered() ? opt_.centered_order / 2 : 1;
        while (half > 1 && !(inside(3 - half) && inside(2 + half))) --half;
        if (half == 1) {
            for (int m = 0; m < e.ncen; ++m) e.centre.emplace_back(e.cen[static_cast<std::size_t>(m)], Real(1) / e.ncen);
            return;
        }
        if (half == 3) {
            const std::array<Real, 6> c = centered_weights<3>(e.width);
            for (std::size_t m = 0; m < 6; ++m) e.centre.emplace_back(e.pencil[m], c[m]);
        } else {
            const std::array<Real, 4> c = centered_weights<2>({e.width[1], e.width[2], e.width[3], e.width[4]});
            for (std::size_t m = 0; m < 4; ++m) e.centre.emplace_back(e.pencil[m + 1], c[m]);
        }
    }

    void build_edges(const TriskGrid& g)
    {
        const int n = 2;
        const Geometry& geo = t1_->manifold().geometry();
        const MeasureReader ms(geo.measure(s1_->cells()), n), mt(geo.measure(t1_->cells()), n);
        const bool weno = opt_.edge == QEdgeReconstruction::Weno;
        const bool apvm = opt_.edge == QEdgeReconstruction::Apvm;
        // The measures of the straight 2-cells, one around each q point: the widths of the cells of a line.
        const SpacePtr s2 = t1_->manifold().space(2, Orientation::Straight);
        const auto s2lay = stag::detail::local_layout(s2->dm());
        const int s2slot = stag::detail::slots_of(s2->dm(), n).s[stag::detail::stratum_index(q_axes_, n)][0];
        Vec areas = trisk_cell_measures(*s2);
        const LocalCopy area(s2->dm(), areas);
        DECLIB_PETSC(VecDestroy(&areas));
        // The half cell around a q point on a wall counts as a whole one: q there is the value at the wall.
        const auto width = [&](const Cell& c, int along) {
            const int i = along == 0 ? c.i : c.j;
            const bool half = !mapping2_ && !g.periodic(along) && (i == 0 || i == g.N(along));
            return (half ? 2 : 1) * area[s2lay.index(c.i, c.j, 0, s2slot)];
        };
        for (unsigned A = 1; A <= 2; ++A) {
            const auto box = stag::detail::owned_cells(s1_->dm(), A);
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    Edge e;
                    e.cell = Cell{A, i, j};
                    e.sloc = s1lay_.index(i, j, 0, s1slot_[A]);
                    const int idx[3] = {i, j, 0};
                    e.le = ms(A, idx);
                    e.lb = mt(A, idx);
                    e.wall = mapping2_ && g.wall_edge(e.cell) && g.wall_loops() > 0;
                    if (mapping2_ && g.wall_edge(e.cell)) e.bq = q_local(boundary_cell(g, e.cell));
                    if (e.wall) e.loop = g.wall_loop(e.cell);
                    // The ends of the twisted edge across e and the axis it runs along.
                    std::array<Cell, 2> ends = mapping2_ ? edge_cells(e.cell) : edge_vertices(e.cell);
                    int axis = 0;
                    if (mapping2_)
                        axis = A == 1u ? 1 : 0;
                    else
                        axis = A == 1u ? 0 : 1;
                    // The line of q points through the ends, with the widths of their cells relative to that of an end.
                    const Cell& beside = g.present(ends[0]) ? ends[0] : ends[1];
                    for (int m = 0; m < 6; ++m) {
                        if (!weno && !long_centered() && m != 2 && m != 3) continue;
                        if (weno && opt_.weno_order == 3 && (m == 0 || m == 5)) continue; // WENO3 reads four of them
                        const Cell& base = m < 3 ? ends[0] : ends[1];
                        const int off = m < 3 ? m - 2 : m - 3;
                        Cell c = base;
                        (axis == 0 ? c.i : c.j) += off;
                        // Beyond a boundary datum there is nothing.
                        bool beyond = false;
                        if (mapping2_ && !g.periodic(axis)) {
                            const int ci = axis == 0 ? c.i : c.j;
                            beyond = ci < -1 || ci > g.N(axis);
                        }
                        const int at = beyond ? -1 : q_point(g, c, true);
                        e.pencil[static_cast<std::size_t>(m)] = at;
                        // A boundary datum is the value at a point of the wall: a cell of no width.
                        if (at >= 0)
                            e.width[static_cast<std::size_t>(m)] =
                                g.present(c) ? relative_width(width(c, axis), width(beside, axis)) : 0;
                    }
                    if (bounded()) {
                        const auto at = [&](const Cell& c) { return g.present(c) ? q_local(c) : -1; };
                        for (int m = bound_.first(); m <= 5 - bound_.first(); ++m) {
                            Cell c = m < 3 ? ends[0] : ends[1];
                            (axis == 0 ? c.i : c.j) += m < 3 ? m - 2 : m - 3;
                            e.bound[static_cast<std::size_t>(m)] = at(c);
                        }
                        for (std::size_t s = 0; s < 2; ++s)
                            for (const auto& off : bound_.near()) {
                                Cell c = ends[s];
                                (axis == 0 ? c.i : c.j) += off[0];
                                (axis == 0 ? c.j : c.i) += off[1];
                                e.near[s].push_back(at(c));
                            }
                    }
                    // Centred: the ends in the domain.
                    for (const Cell& c : ends)
                        if (g.present(c)) e.cen[static_cast<std::size_t>(e.ncen++)] = q_local(c);
                    if (e.ncen == 0) throw Error("TriskQ: edge without ends (internal error)");
                    set_centre(e, g, ends, axis);
                    // APVM: q averaged at the two ends of e.
                    if (apvm) {
                        if (mapping2_) {
                            // A vertex inside: the cells around it. A vertex on a
                            // wall: the boundary data of the wall edges at it.
                            const auto verts = edge_vertices(e.cell);
                            for (int s = 0; s < 2; ++s) {
                                const Cell& w = verts[static_cast<std::size_t>(s)];
                                auto& list = e.endavg[static_cast<std::size_t>(s)];
                                const Cell around[4] = {Cell{1u, w.i - 1, w.j}, Cell{1u, w.i, w.j},
                                                        Cell{2u, w.i, w.j - 1}, Cell{2u, w.i, w.j}};
                                for (const Cell& a : around)
                                    if (g.present(a) && g.wall_edge(a)) list.push_back(q_local(boundary_cell(g, a)));
                                if (!list.empty()) continue;
                                for (const Cell& c : vertex_cells(w))
                                    if (g.present(c)) list.push_back(q_local(c));
                            }
                        } else {
                            const auto cells = edge_cells(e.cell);
                            if (g.present(cells[0]) && g.present(cells[1]))
                                for (int s = 0; s < 2; ++s)
                                    for (const Cell& v : cell_vertices(cells[static_cast<std::size_t>(s)]))
                                        e.endavg[static_cast<std::size_t>(s)].push_back(q_local(v));
                        }
                    }
                    edges_.push_back(std::move(e));
                }
        }
        // Wall loop sizes.
        loop_size_.assign(static_cast<std::size_t>(std::max(nloops_, 1)), 0);
        std::vector<long> mine(loop_size_.size(), 0);
        for (const Edge& e : edges_)
            if (e.wall) ++mine[static_cast<std::size_t>(e.loop)];
        DECLIB_PETSC(MPI_Allreduce(mine.data(), loop_size_.data(), static_cast<int>(mine.size()), MPI_LONG, MPI_SUM,
                                 comm()));
    }

    void build_tables(const TriskGrid& g)
    {
        using MS = ir::MatrixStencil;
        using Rows = std::vector<MS::LocalRow>;
        const bool ec = opt_.scheme == QScheme::EnergyConserving;
        const bool apvm = opt_.edge == QEdgeReconstruction::Apvm, weno = opt_.edge == QEdgeReconstruction::Weno;
        const bool vel = needs_velocity() || bounded(), loops = rule_ == QWallRule::LoopMean;
        Rows none;
        std::map<int, std::size_t> row_at; // by local index in the straight 1-form layout
        for (const Edge& e : edges_) {
            MS::LocalRow r;
            r.element[0] = e.cell.i;
            r.element[1] = e.cell.j;
            r.stratum = e.cell.axes;
            row_at[e.sloc] = none.size();
            none.push_back(std::move(r));
        }
        const auto nl = static_cast<std::size_t>(loops ? nloops_ : 0);
        Rows cen = none, g1 = none, gw = none, vv = none, vw = none, mr = none, mc = none, m3 = none, bq = none,
             slot = none;
        std::array<Rows, 2> corner_bq{none, none}, corner_slot{none, none};
        std::array<Rows, 6> pen, width;
        pen.fill(none);
        width.fill(none);
        std::vector<Rows> m3_loop(nl, none), mean(nl, none);
        std::array<Rows, 6> bound;
        bound.fill(none);
        std::array<std::vector<Rows>, 2> near;
        near.fill(std::vector<Rows>(bound_.near().size(), none));
        for (std::size_t n = 0; n < edges_.size(); ++n) {
            const Edge& e = edges_[n];
            for (const auto& [i, c] : e.centre) cen[n].entries.push_back({i, c});
            if (e.pencil[2] >= 0 && e.pencil[3] >= 0) {
                g1[n].entries.push_back({e.pencil[3], e.le / e.lb});
                g1[n].entries.push_back({e.pencil[2], -e.le / e.lb});
            }
            if (!e.endavg[0].empty() && !e.endavg[1].empty())
                for (int side = 0; side < 2; ++side) {
                    const auto& list = e.endavg[static_cast<std::size_t>(side)];
                    const Real per = (side == 1 ? 1 : -1) / static_cast<Real>(list.size());
                    for (int i : list) gw[n].entries.push_back({i, per});
                }
            for (std::size_t m = 0; m < 6; ++m)
                if (!e.wall && e.pencil[m] >= 0) pen[m][n].entries.push_back({e.pencil[m], 1});
            for (std::size_t m = 0; m < 6; ++m) width[m][n].entries.push_back({e.sloc, e.wall ? 1 : e.width[m]});
            for (std::size_t m = 0; m < 6; ++m)
                if (e.bound[m] >= 0) bound[m][n].entries.push_back({e.bound[m], 1});
            for (std::size_t s = 0; s < 2; ++s)
                for (std::size_t k = 0; k < e.near[s].size(); ++k)
                    if (e.near[s][k] >= 0) near[s][k][n].entries.push_back({e.near[s][k], 1});
            // u_e / |e| is the velocity along +e.
            vw[n].entries.push_back({e.sloc, 1 / e.le});
            if (e.bq >= 0) bq[n].entries.push_back({e.bq, 1});
            if (loops && e.wall) {
                const auto L = static_cast<std::size_t>(e.loop);
                mean[L][n].entries.push_back({e.sloc, 1 / static_cast<Real>(loop_size_[L])});
            }
        }
        const bool metric = opt_.weights == TriskWeights::Metric;
        for (const TriskWEntry& we : trisk_w_entries(*t1_, *s1_, metric, opt_.open)) {
            const int s = s1lay_.index(we.row.i, we.row.j, 0, s1slot_[we.row.axes]);
            const int t = t1lay_.index(we.col.i, we.col.j, 0, t1slot_[we.col.axes]);
            const std::size_t n = row_at.at(s);
            const Edge& e = edges_[n];
            vv[n].entries.push_back({t, we.v * sign_v_[e.cell.axes] / e.le});
            const bool walls = rule_ != QWallRule::Plain;
            const bool rw = walls && e.wall, cw = walls && g.wall_edge(we.col);
            if (rw && cw) {
                if (loops)
                    m3_loop[static_cast<std::size_t>(e.loop)][n].entries.push_back({t, we.v});
                else
                    m3[n].entries.push_back({t, Real(0.5) * we.v});
            } else if (rw) {
                mc[n].entries.push_back({t, we.v});
            } else if (cw || !ec) {
                mr[n].entries.push_back({t, we.v});
            } else {
                mr[n].entries.push_back({t, Real(0.5) * we.v});
                mc[n].entries.push_back({t, Real(0.5) * we.v});
            }
        }
        const auto entries = trisk_w_slot_entries(*t1_, *s1_, metric, opt_.open);
        const auto slots = trisk_slot_lift(*t1_, *s1_, entries);
        for (std::size_t k = 0; k < slots.w.size(); ++k) {
            const TriskSlotEntry& e = entries[k];
            const std::size_t n = row_at.at(slots.row[k]);
            if (g.same(e.row, e.face_edge)) {
                slot[n].entries.push_back({slots.col[k], slots.w[k]});
                continue;
            }
            const std::size_t end = e.vertex.i == e.row.i && e.vertex.j == e.row.j ? 0 : 1;
            corner_bq[end][n].entries.push_back({q_local(boundary_cell(g, e.face_edge)), 1});
            corner_slot[end][n].entries.push_back({slots.col[k], slots.w[k]});
        }

        DM s1 = s1_->dm(), t1 = t1_->dm(), t0 = t0_->dm();
        const auto make = [&](const Rows& rows, DM col, const char* what) {
            auto S = MS::create_local(rows, s1, col, 2, std::string("trisk-q ") + what);
            if (!S) throw Error(std::string("TriskQ: the ") + what + " reach beyond the ghost layers (internal error)");
            return S;
        };
        TriskQTables& T = tables_;
        T.cen = make(cen, t0, "centered edge weights");
        if (apvm) {
            T.g1 = make(g1, t0, "APVM gradients across");
            T.gw = make(gw, t0, "APVM gradients along");
        }
        if (weno)
            for (std::size_t m = 0; m < 6; ++m) {
                T.pen[m] = make(pen[m], t0, "WENO lines");
                T.width[m] = make(width[m], s1, "WENO widths");
            }
        if (vel) {
            T.vel_v = make(vv, t1, "velocities across");
            T.vel_w = make(vw, s1, "velocities along");
        }
        if (bounded()) {
            const auto f = static_cast<std::size_t>(bound_.first());
            for (std::size_t m = f; m < 6 - f; ++m) T.bound[m] = make(bound[m], t0, "cells of the bound");
            for (std::size_t s = 0; s < 2; ++s)
                for (const Rows& r : near[s]) T.near[s].push_back(make(r, t0, "cells of the bound"));
        }
        T.mr = make(mr, t1, "row coefficients");
        T.mc = make(mc, t1, "column coefficients");
        T.m3 = make(m3, t1, "wall coefficients");
        for (std::size_t L = 0; L < nl; ++L) {
            T.m3_loop.push_back(make(m3_loop[L], t1, "wall loop coefficients"));
            T.mean.push_back(make(mean[L], s1, "wall loop means"));
        }
        T.bq = make(bq, t0, "boundary data");
        if (slots_) {
            T.slot = make(slot, t1, "slot coefficients");
            for (std::size_t end = 0; end < 2; ++end) {
                T.corner_bq[end] = make(corner_bq[end], t0, "boundary data at corners");
                T.corner_slot[end] = make(corner_slot[end], t1, "slot coefficients at corners");
            }
        }
        // The terms are the same on every rank.
        const auto reads = [](const TriskQTables::Table& S) {
            if (S)
                for (const auto& r : S->rows())
                    for (const auto& t : r.terms)
                        if (t.data) return true;
            return false;
        };
        edges_data_ = reads(T.cen) || reads(T.g1) || reads(T.gw);
        for (const auto& P : T.pen) edges_data_ = edges_data_ || reads(P);
    }

    void build_cap_tables(const TriskGrid& g)
    {
        using MS = ir::MatrixStencil;
        const SpacePtr t2 = r_->domain(), s2 = r_->range();
        const auto slot = [](const FormSpace& V, unsigned axes) {
            return stag::detail::slots_of(V.dm(), 2).s[stag::detail::stratum_index(axes, 2)][0];
        };
        const auto s2lay = stag::detail::local_layout(s2->dm()), t2lay = stag::detail::local_layout(t2->dm());
        const int s2slot = slot(*s2, q_axes_), t2slot = slot(*t2, 3u - q_axes_);
        Vec sv = trisk_cell_measures(*s2), tv = trisk_cell_measures(*t2);
        const LocalCopy around(s2->dm(), sv), cell(t2->dm(), tv);
        DECLIB_PETSC(VecDestroy(&sv));
        DECLIB_PETSC(VecDestroy(&tv));
        std::vector<MS::LocalRow> none;
        for (const Edge& e : edges_) {
            MS::LocalRow r;
            r.element[0] = e.cell.i;
            r.element[1] = e.cell.j;
            r.stratum = e.cell.axes;
            none.push_back(std::move(r));
        }
        std::array<std::vector<MS::LocalRow>, 2> end{none, none}, depth{none, none}, beside{none, none};
        std::vector<MS::LocalRow> wall = none;
        for (std::size_t n = 0; n < edges_.size(); ++n) {
            const Edge& e = edges_[n];
            const auto ends = mapping2_ ? edge_cells(e.cell) : edge_vertices(e.cell);
            const auto cells = mapping2_ ? edge_vertices(e.cell) : edge_cells(e.cell);
            for (std::size_t s = 0; s < 2; ++s) {
                if (const Cell& c = ends[s]; g.present(c)) {
                    const int i = s2lay.index(c.i, c.j, 0, s2slot);
                    end[s][n].entries.push_back({q_local(c), 1});
                    depth[s][n].entries.push_back({i, 1 / PetscRealPart(around[i])});
                }
                if (const Cell& c = cells[s]; g.present(c)) {
                    const int i = t2lay.index(c.i, c.j, 0, t2slot);
                    const Real w = 1 / PetscRealPart(cell[i]);
                    beside[s][n].entries.push_back({i, w});
                    if (e.bq >= 0) wall[n].entries.push_back({i, w / 2}); // both vertices of a wall edge are there
                }
            }
        }
        const auto make = [&](const std::vector<MS::LocalRow>& rows, const FormSpace& V, const char* what) {
            auto S = MS::create_local(rows, s1_->dm(), V.dm(), 2, std::string("trisk-q ") + what);
            if (!S) throw Error(std::string("TriskQ: the ") + what + " reach beyond the ghost layers (internal error)");
            return S;
        };
        for (std::size_t s = 0; s < 2; ++s) {
            tables_.end[s] = make(end[s], *t0_, "ends");
            tables_.end_depth[s] = make(depth[s], *s2, "depths at the ends");
            tables_.beside[s] = make(beside[s], *t2, "depths beside the edges");
        }
        tables_.wall_depth = make(wall, *t2, "depths at wall edges");
    }

    SpacePtr t1_, s1_, t0_;
    TriskQOptions opt_;
    std::shared_ptr<const TriskR> r_; // with a cap
    EdgeBoundRule bound_;
    bool mapping2_ = false;
    QWallRule rule_ = QWallRule::Plain;
    int nloops_ = 0;
    std::vector<long> loop_size_;
    stag::detail::LocalLayout s1lay_, t1lay_, t0lay_;
    int s1slot_[3] = {0, 0, 0}, t1slot_[3] = {0, 0, 0};
    int t0slot_ = 0;
    unsigned q_axes_ = 0;
    // Turns W star u into the velocity across, along +b.
    Real sign_v_[3] = {1, 1, 1};
    std::vector<Edge> edges_; // while the tables are built
    bool edges_data_ = false, slots_ = false;
    TriskQTables tables_;
};

namespace {

using QCorePtr = std::shared_ptr<const TriskQCore>;
using MS = ir::MatrixStencil;

// sum_t w_t value(t) over the terms of S's row of stratum A, whose columns
// are values of field f: a term is zero where its column lies outside the
// domain, except where it reads natural boundary data.
ir::Ref row_sum(ir::Program& p, const MS& S, unsigned A, int f, const std::function<ir::Ref(const MS::Term&)>& value)
{
    ir::Ref acc = p.constant(0);
    if (const MS::Row* r = S.row(A, 0))
        for (const auto& t : r->terms) {
            ir::Ref x = p.multiply(S.weight(p, *r, t), value(t));
            if (!t.data && !ir::always_inside(2, t.stratum, A, t.offset)) x = p.guard(x, f, t.stratum, t.offset);
            acc = p.add(acc, x);
        }
    return acc;
}
// The same of the values of field f.
ir::Ref row_sum(ir::Program& p, const MS& S, unsigned A, int f)
{
    return row_sum(p, S, A, f, [&](const MS::Term& t) { return p.read(f, t.stratum, t.component, t.offset); });
}

// The edge values of q: (q[, u, star u][, F]) -> qhat, one per straight edge; or,
// with `frozen`, (p, q[, u, star u][, F]) -> the edge values of p with the WENO
// weights and the blends of the bound that q gives, linear in p. F, whose
// signs tell the upwind sides of the bound, is there with a bound only.
class QEdgeValues final : public StatementNode {
public:
    QEdgeValues(QCorePtr core, bool frozen)
        : StatementNode(inputs(*core, frozen), core->s1(), frozen ? "trisk-q frozen edge values" : "trisk-q edge values"),
          core_(std::move(core)), frozen_(frozen)
    {
    }
    bool lower(ir::NodeBuilder& b) const override
    {
        const TriskQOptions& o = core_->options();
        const TriskQTables& T = core_->tables();
        ir::Program& p = b.program();
        const int x = b.input(0), q = b.input(frozen_ ? 1 : 0);
        const int u = frozen_ ? 2 : 1;
        ir::NumScope scope(p);
        using N = ir::Num;
        for (const auto& r : T.cen->rows()) {
            const unsigned A = r.stratum;
            ir::Ref v = -1, w = -1;
            if (core_->needs_velocity()) {
                v = row_sum(p, *T.vel_v, A, b.input(u + 1));
                w = row_sum(p, *T.vel_w, A, b.input(u));
            }
            // The edge value of the field f with the WENO weights of the field g.
            const auto edge = [&](int f, int g) {
                const ir::Ref cen = row_sum(p, *T.cen, A, f);
                if (o.edge == QEdgeReconstruction::Weno) return weno(p, A, f, g, cen, v, w);
                if (o.edge == QEdgeReconstruction::Centered || o.apvm_c == 0) return cen;
                const ir::Ref s2 = p.add(p.multiply(v, v), p.multiply(w, w));
                const ir::Ref k = p.divide(p.constant(o.apvm_c), p.function(PointwiseFunction::Sqrt, s2));
                const ir::Ref d = p.add(p.multiply(v, row_sum(p, *T.g1, A, f)), p.multiply(w, row_sum(p, *T.gw, A, f)));
                return p.select(p.negate(s2), cen, p.subtract(cen, p.multiply(k, d))); // centered at rest
            };
            if (!core_->bounded()) {
                b.assign(A, r.component, edge(x, q));
                continue;
            }
            const EdgeBoundRule& rule = core_->bound();
            const N flux = N::of(row_sum(p, *T.vel_v, A, b.input(b.inputs() - 1)));
            const auto cells = [&](int f) {
                const auto value = [&](const MS& S) {
                    ir::Ref have = p.constant(0); // one cell per place
                    if (const MS::Row* sr = S.row(A, 0))
                        for (const auto& t : sr->terms) have = p.add(have, S.weight(p, *sr, t));
                    return EdgeBoundRule::Value{N::of(row_sum(p, S, A, f)), N::of(have)};
                };
                EdgeBoundRule::Cells c;
                for (std::size_t m = 0; m < 6; ++m)
                    if (T.bound[m]) c.line[m] = value(*T.bound[m]);
                for (std::size_t s = 0; s < 2; ++s)
                    for (const auto& S : T.near[s]) c.near[s].push_back(value(*S));
                return c;
            };
            const N hat = frozen_ ? rule.frozen(cells(q), flux, N::of(edge(q, q)), cells(x), N::of(edge(x, q)))
                                  : rule.value(cells(q), flux, N::of(edge(q, q)));
            b.assign(A, r.component, hat.r);
        }
        return true;
    }

private:
    // Rational in q (by branch with a bound); by branch in the velocity.
    bool twice_differentiable() const noexcept override { return true; }
    static std::vector<Input> inputs(const TriskQCore& C, bool frozen)
    {
        std::vector<Input> in{{C.t0(), frozen || C.linear_in_q(), !C.bounded(), C.edges_read_data(), true}};
        if (frozen) in.push_back({C.t0(), false, !C.bounded(), C.edges_read_data(), true});
        if (C.needs_velocity()) {
            const bool flat = !C.smooth_in_velocity(); // WENO by the sign of the velocity
            in.push_back({C.s1(), false, false, false, true, flat});
            in.push_back({C.t1(), false, false, false, true, flat});
        }
        if (C.bounded()) in.push_back({C.t1(), false, false, false, true, true});
        return in;
    }

    ir::Ref weno(ir::Program& p, unsigned A, int x, int q, ir::Ref cen, ir::Ref v, ir::Ref w) const
    {
        using N = ir::Num;
        const TriskQOptions& o = core_->options();
        std::array<ir::Ref, 6> val{}, by{}, wid{}, ok{};
        for (std::size_t m = 0; m < 6; ++m) {
            const MS& P = *core_->tables().pen[m];
            val[m] = row_sum(p, P, A, x);
            by[m] = q == x ? val[m] : row_sum(p, P, A, q);
            const MS& W = *core_->tables().width[m];
            const MS::Row* wr = W.row(A, 0);
            wid[m] = wr ? W.weight_at(p, *wr, A, 0, ir::Offset{0, 0, 0}) : p.constant(1);
            const MS::Row* pr = P.row(A, 0);
            // At most one term per edge; over the rows of a stratum there may be several.
            ok[m] = p.constant(0);
            if (pr)
                for (const auto& t : pr->terms) ok[m] = p.add(ok[m], P.weight(p, *pr, t));
        }
        // Left-biased along the line when v > 0, mirrored when v < 0;
        // centered where the line is too short.
        const auto side = [&](bool up) {
            std::array<N, 6> xs, qs, ws;
            std::array<ir::Ref, 6> have{};
            for (std::size_t m = 0; m < 6; ++m) {
                const std::size_t mm = up ? m : 5 - m;
                xs[m] = N::of(val[mm]);
                qs[m] = N::of(by[mm]);
                ws[m] = N::of(wid[mm]);
                have[m] = ok[mm];
            }
            const auto all = [&](std::size_t lo, std::size_t hi) {
                ir::Ref a = p.constant(1);
                for (std::size_t m = lo; m <= hi; ++m) a = p.multiply(a, have[m]);
                return p.subtract(a, p.constant(0.5));
            };
            const bool equal = std::all_of(ws.begin(), ws.end(), [](const N& w) { return w.is(1); });
            const auto weno_of = [&](int order) {
                return equal ? weno_value(order, qs, xs, o.weno_epsilon, o.weno_weights)
                             : weno_value(order, qs, xs, ws, o.weno_epsilon, o.weno_weights);
            };
            ir::Ref out = p.select(all(1, 3), weno_of(3).r, cen);
            if (o.weno_order == 5) out = p.select(all(0, 4), weno_of(5).r, out);
            return out;
        };
        if (o.weno_upwind == QWenoUpwind::Sign)
            return p.select(v, p.select(p.negate(v), cen, side(true)), side(false)); // v = 0: centered
        // The mean of both sides plus c = v / |(v, w)| times half their difference; c = 0 at rest. On wall
        // edges, which have no line, both sides are the centered value.
        const ir::Ref s2 = p.add(p.multiply(v, v), p.multiply(w, w));
        const ir::Ref c = p.select(p.negate(s2), p.constant(0), p.divide(v, p.function(PointwiseFunction::Sqrt, s2)));
        const ir::Ref left = side(true), right = side(false), half = p.constant(0.5);
        return p.add(p.multiply(half, p.add(left, right)), p.multiply(p.multiply(half, c), p.subtract(left, right)));
    }

    QCorePtr core_;
    bool frozen_;
};

// The larger of two numbers.
ir::Num larger(const ir::Num& a, const ir::Num& b) { return a.r == b.r ? a : select(a - b, a, b); }

// The numbers of an edge that the cap of the coefficients compares, one per straight edge:
//   (q, R h, h) -> the absolute vorticity, the largest |q| R h / measure of the two ends of the edge value, and at
//                  a wall edge whose boundary datum Q reads that datum times the depth there;
//   (h)         -> the depth, the larger one of the twisted 2-cells beside it.
class QCapNumbers final : public StatementNode {
public:
    QCapNumbers(QCorePtr core, bool vorticity)
        : StatementNode(inputs(*core, vorticity), core->s1(),
                        vorticity ? "trisk-q vorticities of the cap" : "trisk-q depths of the cap"),
          core_(std::move(core)), vorticity_(vorticity)
    {
    }
    bool lower(ir::NodeBuilder& b) const override
    {
        using N = ir::Num;
        const TriskQTables& T = core_->tables();
        ir::Program& p = b.program();
        ir::NumScope scope(p);
        for (const auto& r : T.cen->rows()) {
            const unsigned A = r.stratum;
            const auto at = [&](const TriskQTables::Table& S, int input) {
                return abs(N::of(row_sum(p, *S, A, b.input(input))));
            };
            if (!vorticity_) {
                b.assign(A, r.component, larger(at(T.beside[0], 0), at(T.beside[1], 0)).r);
                continue;
            }
            N eta = larger(at(T.end[0], 0) * at(T.end_depth[0], 1), at(T.end[1], 0) * at(T.end_depth[1], 1));
            if (reads_wall_data(*core_)) eta = larger(eta, at(T.bq, 0) * at(T.wall_depth, 2));
            b.assign(A, r.component, eta.r);
        }
        return true;
    }

private:
    bool twice_differentiable() const noexcept override { return true; } // by branch
    static bool reads_wall_data(const TriskQCore& C) { return C.edges_read_data() || C.flux_reads_q(); }
    static std::vector<Input> inputs(const TriskQCore& C, bool vorticity)
    {
        const SpacePtr h = C.ratio()->domain();
        if (!vorticity) return {{h, false, false, false, true}};
        const bool wall = reads_wall_data(C);
        return {{C.t0(), false, false, wall, true}, {C.ratio()->range(), false, false, false, true},
                {h, false, !wall, false, wall}};
    }
    QCorePtr core_;
    bool vorticity_;
};

// (qhat, q, F) -> the PV flux with the edge values qhat:
//   y_e = qhat_e (M_r F)_e + sum_t (M_c)_t F_t qhat_t
//       + qb_e (M_3 F)_e + sum_t (M_3)_t F_t qb_t     (QWallRule::BoundaryData)
//       + sum_L mean_L(qhat) (M_L F)_e                (QWallRule::LoopMean)
//       + qb_e (M_s F)_e                              (open faces: F's natural data;
//                                                      at a corner also with qb of the other wall edge)
// with the column terms t at their offsets, qb the boundary data of q at the
// wall edges and mean_L the mean over wall loop L, a reduction.
//
// With a cap also (.., a, d), the numbers of QCapNumbers: every term of a pair
// (e, t) of edges takes the factor
//   min(1, kappa max(a_e, a_t) / (max(d_e, d_t) c)),
// c the larger one of |qhat_e| and |qhat_t|, or of |qb_e| and |qb_t|, or
// |mean_L|, whichever the term has. It is symmetric in e and t, so Q stays
// antisymmetric. With `frozen` c comes from two more inputs, (.., qhat0, q0),
// and the node is linear in (qhat, q). The prescribed fluxes of M_s have none.
class QFlux final : public StatementNode {
public:
    explicit QFlux(QCorePtr core, bool frozen = false)
        : StatementNode(inputs(*core, frozen), core->s1(), frozen ? "trisk-q flux with a frozen cap" : "trisk-q flux"),
          core_(std::move(core)), frozen_(frozen)
    {
    }
    bool lower(ir::NodeBuilder& b) const override
    {
        using N = ir::Num;
        const TriskQTables& T = core_->tables();
        ir::Program& p = b.program();
        ir::NumScope scope(p);
        const int h = b.input(0), q = b.input(1), F = b.input(2);
        const bool cap = core_->capped();
        const int a = cap ? b.input(3) : -1, d = cap ? b.input(4) : -1;
        const int h0 = frozen_ ? b.input(5) : h, q0 = frozen_ ? b.input(6) : q;
        const auto means = [&](int f) {
            std::vector<ir::Ref> mean;
            for (const auto& S : T.mean) {
                const ir::Ref m = p.reduced_scalar();
                ir::Reduction r;
                r.scalar = p.node(m).index;
                for (const auto& row : S->rows())
                    if (!row.terms.empty())
                        r.terms.push_back(ir::Statement{f, row.stratum, row.component, {}, row_sum(p, *S, row.stratum, f)});
                b.reduce(std::move(r));
                mean.push_back(m);
            }
            return mean;
        };
        const std::vector<ir::Ref> mean = means(h), mean0 = frozen_ ? means(h0) : mean;
        const auto wall_data = [&](int f) {
            std::map<unsigned, ir::Ref> qb;
            for (const auto& s : T.bq->rows()) qb[s.stratum] = row_sum(p, *T.bq, s.stratum, f);
            return qb;
        };
        for (const auto& r : T.cen->rows()) {
            const unsigned A = r.stratum;
            const auto flux = [&](const MS::Term& t) { return p.read(F, t.stratum, t.component, t.offset); };
            // The flux through edge t times the factor of the cap of the pair, for a coefficient of size c.
            const auto capped = [&](const MS::Term& t, const std::function<N()>& c) {
                const ir::Ref f = flux(t);
                if (!cap) return f;
                const auto both = [&](int x) {
                    return larger(N::of(p.read(x, A, 0)), N::of(p.read(x, t.stratum, 0, t.offset)));
                };
                const N most = N(core_->options().depth_ratio) * both(a), is = both(d) * c();
                return p.multiply(f, select(most - is, N(1), most / is).r);
            };
            const auto edge_size = [&](const MS::Term& t) {
                return larger(abs(N::of(p.read(h0, A, 0))), abs(N::of(p.read(h0, t.stratum, 0, t.offset))));
            };
            const auto inner = [&](const MS::Term& t) { return capped(t, [&] { return edge_size(t); }); };
            ir::Ref y = p.multiply(p.read(h, A, 0), row_sum(p, *T.mr, A, F, inner));
            y = p.add(y, row_sum(p, *T.mc, A, F, [&](const MS::Term& t) {
                return p.multiply(inner(t), p.read(h, t.stratum, 0, t.offset));
            }));
            if (core_->flux_reads_q()) {
                const std::map<unsigned, ir::Ref> qb = wall_data(q), qb0 = frozen_ ? wall_data(q0) : qb;
                const auto wall = [&](const MS::Term& t) {
                    return capped(t, [&] {
                        return larger(abs(N::of(qb0.at(A))), abs(N::of(ir::shifted(p, qb0.at(t.stratum), t.offset))));
                    });
                };
                y = p.add(y, p.multiply(qb.at(A), row_sum(p, *T.m3, A, F, wall)));
                y = p.add(y, row_sum(p, *T.m3, A, F, [&](const MS::Term& t) {
                    return p.multiply(wall(t), ir::shifted(p, qb.at(t.stratum), t.offset));
                }));
                if (T.slot) {
                    y = p.add(y, p.multiply(qb.at(A), row_sum(p, *T.slot, A, F)));
                    for (std::size_t end = 0; end < 2; ++end)
                        y = p.add(y, p.multiply(row_sum(p, *T.corner_bq[end], A, q), row_sum(p, *T.corner_slot[end], A, F)));
                }
            }
            for (std::size_t L = 0; L < mean.size(); ++L)
                y = p.add(y, p.multiply(mean[L], row_sum(p, *T.m3_loop[L], A, F, [&](const MS::Term& t) {
                    return capped(t, [&] { return abs(N::of(mean0[L])); });
                })));
            b.assign(A, r.component, y);
        }
        return true;
    }

private:
    bool twice_differentiable() const noexcept override { return true; } // by branch with a cap
    static std::vector<Input> inputs(const TriskQCore& C, bool frozen)
    {
        // Linear in F; in the edge values and the boundary data of q together, so in the edge values alone where
        // no term reads those data.
        const bool smooth = !C.capped() || frozen;
        std::vector<Input> in{{C.s1(), smooth && !C.flux_reads_q(), smooth, false, true},
                              {C.t0(), false, smooth, C.flux_reads_q(), C.flux_reads_q()},
                              {C.t1(), true, true, C.flux_reads_flux_data(), true}};
        if (C.capped()) in.insert(in.end(), 2, {C.s1(), false, false, false, true});
        if (frozen) {
            in.push_back({C.s1(), false, false, false, true});
            in.push_back({C.t0(), false, false, C.flux_reads_q(), C.flux_reads_q()});
        }
        return in;
    }
    QCorePtr core_;
    bool frozen_;
};

} // namespace

// The forms besides q and F that the graphs of Q read: the velocity, the mass of the cap of the coefficients and the
// flux whose signs tell the upwind sides of the bound (each where Q has what reads it).
struct QState {
    const Form* u = nullptr;
    const Form* h = nullptr;
    const Form* S = nullptr;
};

// Q as graphs of its nodes. The arguments of `value` are (q, F[, u][, h][, S]), those of QState where they are read;
// u is there as well with a bound or a cap, whether the edge values read it or not.
struct TriskQGraphs {
    explicit TriskQGraphs(QCorePtr c) : core(std::move(c))
    {
        const bool vel = core->needs_velocity(), bound = core->bounded(), cap = core->capped();
        const Expr q = Expr::argument(core->t0(), "q"), F = Expr::argument(core->t1(), "F"),
                   u = Expr::argument(core->s1(), "u"), qh = Expr::argument(core->s1(), "qhat"),
                   x = Expr::argument(core->t0(), "p"), S = Expr::argument(core->t1(), "S");
        const auto edges = std::make_shared<const QEdgeValues>(core, false);
        const auto Q = std::make_shared<const QFlux>(core);
        std::vector<Expr> of_q{q}, fa{q, F}, ea{q};
        if (vel) {
            const Expr su = (*core->options().star)(u);
            of_q.push_back(u);
            of_q.push_back(su);
        }
        if (bound) of_q.push_back(S);
        if (vel || bound || cap) fa.push_back(u);
        std::vector<Expr> numbers, flux_args{qh, q, F};
        if (cap) {
            const Expr h = Expr::argument(core->ratio()->domain(), "h");
            numbers = {(*std::make_shared<const QCapNumbers>(core, true))({q, (*core->ratio())(h), h}),
                       (*std::make_shared<const QCapNumbers>(core, false))({h})};
            fa.push_back(h);
            flux_args.push_back(h);
        }
        if (bound) fa.push_back(S);
        if (vel) ea.push_back(u);
        if (bound) ea.push_back(S);
        const auto with = [&](std::vector<Expr> in) {
            in.insert(in.end(), numbers.begin(), numbers.end());
            return in;
        };
        const Expr e = (*edges)(of_q);
        value = ComposedOperator::create((*Q)(with({e, q, F})), fa, "trisk-q");
        edge = ComposedOperator::create(e, ea, "trisk-q edge values");
        flux = ComposedOperator::create((*Q)(with({qh, q, F})), flux_args, "trisk-q flux");
        if (!core->linear_in_q()) {
            std::vector<Expr> of_x = of_q, za = fa;
            of_x.insert(of_x.begin(), x);
            za.insert(za.begin(), x);
            // The edge values are linear in q already with a cap alone.
            const bool linear = core->options().edge != QEdgeReconstruction::Weno && !bound;
            std::vector<Expr> same = of_q;
            same.front() = x;
            const Expr ex = linear ? (*edges)(same) : (*std::make_shared<const QEdgeValues>(core, true))(of_x);
            std::vector<Expr> in = with({ex, x, F});
            if (cap) in.insert(in.end(), {e, q});
            frozen = ComposedOperator::create(cap ? (*std::make_shared<const QFlux>(core, true))(in) : (*Q)(in), za,
                                              "trisk-q with frozen limiters");
        }
        if ((bound || cap) && !vel) rest.emplace(core->s1()->zeros());
    }
    // The arguments of `value`, of `edge` and of `flux`.
    std::vector<const Form*> at(const Form* q, const Form* F, const QState& s) const
    {
        std::vector<const Form*> x{q, F};
        if (core->needs_velocity()) x.push_back(s.u);
        else if (core->bounded() || core->capped()) x.push_back(&*rest);
        if (core->capped()) x.push_back(s.h);
        if (core->bounded()) x.push_back(s.S);
        return x;
    }
    std::vector<const Form*> edge_at(const Form* q, const QState& s) const
    {
        std::vector<const Form*> x{q};
        if (core->needs_velocity()) x.push_back(s.u);
        if (core->bounded()) x.push_back(s.S);
        return x;
    }
    std::vector<const Form*> flux_at(const Form* edges, const Form* q, const QState& s) const
    {
        std::vector<const Form*> x{edges, q, nullptr};
        if (core->capped()) x.push_back(s.h);
        return x;
    }
    // The second derivative of Q(q; u) F in arguments s and t at x (of `value`), along v and u; the transpose
    // takes w, a form of the range, in the place of u.
    void second(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u, Form& y,
                bool transpose) const
    {
        std::vector<Form> zeros;
        zeros.reserve(x.size());
        std::vector<const Form*> dx, dy;
        for (const Form* f : x) {
            zeros.push_back(f->space_ptr()->zeros());
            dx.push_back(&zeros.back());
        }
        dy = dx;
        dx.at(static_cast<std::size_t>(s)) = &v;
        if (transpose) {
            std::vector<Form*> z(x.size(), nullptr);
            z.at(static_cast<std::size_t>(t)) = &y;
            value->apply_second_derivative_transpose(x, dx, {&u}, z, Linearization::Piecewise);
        } else {
            dy.at(static_cast<std::size_t>(t)) = &u;
            value->apply_second_derivative(x, dx, dy, {&y}, Linearization::Piecewise);
        }
    }

    QCorePtr core;
    ComposedPtr value; // (q, F[, u][, h][, S]) -> Q(q; u) F
    ComposedPtr edge;  // (q[, u][, S]) -> qhat
    ComposedPtr flux;  // (qhat, q, F[, h]) -> the flux with those edge values
    ComposedPtr frozen; // not linear in q: (p, q, F[, u][, h][, S]) -> Q(p; u) F with the WENO weights, blends and cap at q
    std::optional<Form> rest;  // the velocity that a bound or a cap without one passes
};

namespace {

using GraphsPtr = std::shared_ptr<const TriskQGraphs>;

// F -> Q(q; u) F, the edge values kept until q or what else they read changes.
class FixedQ final : public LinearOperator {
public:
    FixedQ(GraphsPtr G, const Form& q, const QState& s)
        : G_(std::move(G)), q_(&q), s_(s), edges_(G_->core->s1()->zeros()),
          map_(graph_argument(G_->flux, 2, G_->flux_at(&edges_, q_, s_), false, "trisk-q(fixed, .)",
                              Linearization::Piecewise))
    {
    }
    const SpacePtr& domain() const noexcept override { return map_->domain(); }
    const SpacePtr& range() const noexcept override { return map_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        refresh();
        map_->apply(x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        refresh();
        map_->apply_transpose(y, x);
    }
    Mat assemble(MatType type) const override
    {
        refresh();
        return map_->assemble(type);
    }
    bool reads_boundary_data() const noexcept override { return G_->core->flux_reads_flux_data(); }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return "trisk-q(fixed, .)"; }
    // In a graph the edge values are computed from q and u.
    bool lower(ir::NodeBuilder& b) const override
    {
        if (!whole_) whole_ = graph_argument(G_->value, 1, G_->at(q_, nullptr, s_), false, name(),
                                              Linearization::Piecewise);
        return whole_->lower(b);
    }

protected:
    PetscObjectState cache_key() const override
    {
        return edges_key() + (G_->core->capped() ? s_.h->state() : 0);
    }

private:
    PetscObjectState edges_key() const
    {
        return q_->state() + (s_.u ? s_.u->state() : 0) + (G_->core->bounded() ? s_.S->state() : 0);
    }
    void refresh() const
    {
        const PetscObjectState key = edges_key();
        if (have_ && key == key_) return;
        G_->edge->apply(G_->edge_at(q_, s_), edges_);
        have_ = true;
        key_ = key;
    }
    GraphsPtr G_;
    const Form* q_;
    QState s_;
    mutable Form edges_;
    OpPtr map_;
    mutable OpPtr whole_; // the same with the edge values computed from q and u, for lower()
    mutable bool have_ = false;
    mutable PetscObjectState key_ = 0;
};

// The derivatives of Q(q; u) F. Those in q are exact (by branch with a bound or a cap), under the rule by branch: the
// graphs also take the velocity, in which the edge values are smooth by branch only.
OpPtr in_flux(const GraphsPtr& G, const Form& q, const QState& s) { return std::make_shared<const FixedQ>(G, q, s); }
OpPtr in_vorticity(const GraphsPtr& G, const Form& q, const Form& F, const QState& s, bool exact)
{
    const TriskQCore& C = *G->core;
    if (C.linear_in_q())
        return graph_argument(G->value, 0, G->at(nullptr, &F, s), false, "trisk-q(., fixed)", Linearization::Piecewise);
    if (exact)
        return graph_argument(G->value, 0, G->at(&q, &F, s), true, "trisk-q jacobian in q", Linearization::Piecewise);
    std::vector<const Form*> x = G->at(&q, &F, s);
    x.insert(x.begin(), nullptr);
    return graph_argument(G->frozen, 0, std::move(x), false, "trisk-q(., fixed)", Linearization::Piecewise);
}
OpPtr in_velocity(const GraphsPtr& G, const Form& q, const Form& F, const QState& s)
{
    return graph_argument(G->value, 2, G->at(&q, &F, s), true, "trisk-q velocity derivative", Linearization::Piecewise);
}
OpPtr in_mass(const GraphsPtr& G, const Form& q, const Form& F, const QState& s)
{
    return graph_argument(G->value, 3, G->at(&q, &F, s), true, "trisk-q mass derivative", Linearization::Piecewise);
}

// Q(q; u) F with the velocity, and with a cap the mass, as inputs.
class TriskQNode final : public NaryOperator {
public:
    explicit TriskQNode(QCorePtr core) : C_(*core), G_(std::make_shared<const TriskQGraphs>(core)) {}
    int num_inputs() const noexcept override { return C_.capped() ? 4 : 3; }
    const SpacePtr& input(int s) const override 
    {
        return s == 0 ? C_.t0() : s == 1 ? C_.t1() : s == 2 ? C_.s1() : C_.ratio()->domain();
    }
    const SpacePtr& range() const noexcept override { return C_.s1(); }
    // The velocity through its Hodge star.
    bool reads_data(int s) const noexcept override
    {
        if (s == 0) return C_.edges_read_data() || C_.flux_reads_q();
        if (s == 1) return C_.flux_reads_flux_data();
        if (s == 3) return false;
        const auto& star = C_.options().star;
        return depends_on(2) && star && (star->reads_boundary_data() || star->reads_exterior_values());
    }
    bool has_data_derivative(int s) const noexcept override
    {
        return s != 2 || !reads_data(2) || C_.options().star->has_data_transpose();
    }
    std::string name() const override { return "trisk-q node"; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        G_->value->apply(at(x), y);
    }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != num_inputs()) return false;
        if (C_.bounded()) b.add_input(b.input(1));
        return ir::lower_subgraph(b, *G_->value);
    }
    bool depends_on(int s) const noexcept override { return s != 2 || C_.needs_velocity(); }
    bool is_linear_in(int s) const noexcept override
    {
        if (s == 0) return C_.linear_in_q();
        return s == 1 ? !C_.bounded() : !depends_on(s); // the bound reads the signs of the flux
    }
    // In q exact for every edge reconstruction (WENO: the weights differentiated, at a fixed velocity), by branch
    // with a bound or a cap.
    bool has_exact_derivative(int s) const noexcept override { return (s == 0 && !C_.by_branch_in_q()) || is_linear_in(s); }
    bool has_piecewise_derivative(int) const noexcept override { return true; }
    bool has_approximate_derivative(int s) const noexcept override { return s < 2 || !depends_on(s); }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override
    {
        switch (s) {
        case 0: return in_vorticity(G_, *x[0], *x[1], state(x), true);
        case 1: return in_flux(G_, *x[0], state(x));
        case 2:
            if (C_.smooth_in_velocity()) return in_velocity(G_, *x[0], *x[1], state(x));
            return std::make_shared<const ZeroMap>(C_.s1(), C_.s1());
        case 3: return in_mass(G_, *x[0], *x[1], state(x));
        default: break;
        }
        throw Error(name() + ": no input " + std::to_string(s));
    }
    // Those of the graph of its nodes: by branch in the velocity, as the first derivatives.
    bool has_second_derivative(int, int) const noexcept override { return true; }
    void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        if (!depends_on(s) || !depends_on(t)) y.fill(0);
        else G_->second(s, t, at(x), v, u, y, false);
    }
    void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& w, Form& z) const override
    {
        if (!depends_on(s) || !depends_on(t)) z.fill(0);
        else G_->second(s, t, at(x), v, w, z, true);
    }
    OpPtr piecewise_derivative(int s, const std::vector<const Form*>& x) const override { return derivative(s, x); }
    OpPtr approximate_derivative(int s, const std::vector<const Form*>& x) const override
    {
        if (s == 0) return in_vorticity(G_, *x[0], *x[1], state(x), false);
        if (s >= 2 && depends_on(s)) throw TypeError(name() + ": the approximation freezes the velocity and the mass");
        return derivative(s, x);
    }

private:
    QState state(const std::vector<const Form*>& x) const { return {x[2], C_.capped() ? x[3] : nullptr, x[1]}; }
    std::vector<const Form*> at(const std::vector<const Form*>& x) const { return G_->at(x[0], x[1], state(x)); }
    const TriskQCore& C_; // held by G_
    GraphsPtr G_;
};

} // namespace

} // namespace detail

namespace {
detail::QState held(const TriskQOptions& o) { return {o.velocity, o.mass, o.flux}; }
} // namespace

TriskQ::TriskQ(std::shared_ptr<const detail::TriskQGraphs> graphs) : graphs_(std::move(graphs)) {}
TriskQ::~TriskQ() = default;

std::shared_ptr<const TriskQ> TriskQ::create(SpacePtr fluxes, const TriskQOptions& options)
{
    if (!fluxes) throw Error("TriskQ: null space");
    const auto core = std::make_shared<const detail::TriskQCore>(std::move(fluxes), options);
    if (core->needs_velocity()) {
        if (!options.velocity) throw TypeError("TriskQ: the APVM and WENO edge values need a velocity");
        detail::require_form(*options.velocity, core->s1(), "TriskQ", "velocity");
    }
    if (core->bounded()) {
        if (!options.flux) throw TypeError("TriskQ: the bound of the edge values needs a flux for its upwind sides");
        detail::require_form(*options.flux, core->t1(), "TriskQ", "flux of the upwind sides");
    }
    if (core->capped()) {
        if (!options.mass) throw TypeError("TriskQ: the cap by the depth needs a mass");
        detail::require_form(*options.mass, core->ratio()->domain(), "TriskQ", "mass");
    }
    return std::shared_ptr<const TriskQ>(new TriskQ(std::make_shared<const detail::TriskQGraphs>(core)));
}

const SpacePtr& TriskQ::left() const noexcept { return graphs_->core->t0(); }
const SpacePtr& TriskQ::right() const noexcept { return graphs_->core->t1(); }
const SpacePtr& TriskQ::range() const noexcept { return graphs_->core->s1(); }
const TriskQOptions& TriskQ::options() const noexcept { return graphs_->core->options(); }
bool TriskQ::is_linear_in_left() const noexcept { return graphs_->core->linear_in_q(); }

bool TriskQ::reads_data(int s) const noexcept
{
    const detail::TriskQCore& C = *graphs_->core;
    return s == 0 ? C.edges_read_data() || C.flux_reads_q() : C.flux_reads_flux_data();
}

void TriskQ::apply(const Form& a, const Form& b, Form& c) const
{
    detail::require_form(a, left(), name(), "first argument");
    detail::require_form(b, right(), name(), "second argument");
    detail::require_form(c, range(), name(), "output");
    graphs_->value->apply(graphs_->at(&a, &b, held(options())), c);
}

OpPtr TriskQ::fix_left(const Form& a) const
{
    detail::require_form(a, left(), name(), "fixed argument");
    return detail::in_flux(graphs_, a, held(options()));
}

OpPtr TriskQ::fix_right(const Form& b) const
{
    if (!is_linear_in_left())
        throw TypeError(name() + ": WENO edge values, bounded ones and capped coefficients are not linear in the potential vorticity; use linearization(q, F)");
    detail::require_form(b, right(), name(), "fixed argument");
    return detail::in_vorticity(graphs_, b, b, held(options()), true);
}

OpPtr TriskQ::linearization(const Form& q, const Form& F) const
{
    detail::require_form(q, left(), name(), "potential vorticity");
    detail::require_form(F, right(), name(), "flux");
    return detail::in_vorticity(graphs_, q, F, held(options()), false);
}

OpPtr TriskQ::approximate_jacobian_left(const Form& a, const Form& b) const { return linearization(a, b); }

bool TriskQ::has_exact_jacobian_left() const noexcept { return !graphs_->core->by_branch_in_q(); }

OpPtr TriskQ::exact_jacobian_left(const Form& a, const Form& b) const
{
    if (!has_exact_jacobian_left())
        throw TypeError(name() + ": with a bound or a cap the derivative in the potential vorticity is piecewise; use "
                                 "piecewise_jacobian_left()");
    return piecewise_jacobian_left(a, b);
}

OpPtr TriskQ::piecewise_jacobian_left(const Form& a, const Form& b) const
{
    detail::require_form(a, left(), name(), "potential vorticity");
    detail::require_form(b, right(), name(), "flux");
    return detail::in_vorticity(graphs_, a, b, held(options()), true);
}

void TriskQ::apply_second_derivative(int s, int t, const Form& a, const Form& b, const Form& v, const Form& u,
                                     Form& y) const
{
    graphs_->second(s, t, graphs_->at(&a, &b, held(options())), v, u, y, false);
}

void TriskQ::apply_second_derivative_transpose(int s, int t, const Form& a, const Form& b, const Form& v,
                                               const Form& w, Form& z) const
{
    graphs_->second(s, t, graphs_->at(&a, &b, held(options())), v, w, z, true);
}

OpPtr TriskQ::velocity_derivative(const Form& q, const Form& F) const
{
    detail::require_form(q, left(), name(), "potential vorticity");
    detail::require_form(F, right(), name(), "flux");
    if (!graphs_->core->smooth_in_velocity()) return nullptr;
    return detail::in_velocity(graphs_, q, F, held(options()));
}

OpPtr TriskQ::mass_derivative(const Form& q, const Form& F) const
{
    detail::require_form(q, left(), name(), "potential vorticity");
    detail::require_form(F, right(), name(), "flux");
    if (!graphs_->core->capped()) return nullptr;
    return detail::in_mass(graphs_, q, F, held(options()));
}

bool TriskQ::lower(ir::NodeBuilder& b) const
{
    if (b.inputs() != 2) return false;
    // The velocity, the mass and the flux of the upwind sides are held by reference, as the operator holds them.
    const auto held = [&](const Form* f, const char* what) {
        b.add_input(b.program().add_held_form(std::shared_ptr<const Form>(std::shared_ptr<const Form>(), f), what));
    };
    const bool bound = graphs_->core->bounded(), cap = graphs_->core->capped();
    if (graphs_->core->needs_velocity()) held(options().velocity, "trisk-q velocity");
    else if (bound || cap) held(&*graphs_->rest, "trisk-q velocity (not read)");
    if (cap) held(options().mass, "trisk-q mass");
    if (bound) held(options().flux, "trisk-q upwind sides");
    return ir::lower_subgraph(b, *graphs_->value);
}

NaryPtr TriskQ::node(SpacePtr fluxes, TriskQOptions options)
{
    if (!fluxes) throw Error("TriskQ::node: null space");
    options.velocity = nullptr;
    options.flux = nullptr;
    options.mass = nullptr;
    return std::make_shared<const detail::TriskQNode>(
        std::make_shared<const detail::TriskQCore>(std::move(fluxes), std::move(options)));
}

void TriskQ::edge_values(const Form& q, Form& qe) const
{
    detail::require_form(q, left(), name(), "potential vorticity");
    detail::require_form(qe, range(), name(), "edge values");
    graphs_->edge->apply(graphs_->edge_at(&q, held(options())), qe);
}

} // namespace declib
