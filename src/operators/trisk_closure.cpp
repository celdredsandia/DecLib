// The depth upwinding of the TRiSK mass flux (MassFluxRatio) and the wall
// closure of twisted_on_primal (TriskWallClosure).
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/trisk.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "operators/data_sites.hpp"
#include "operators/edge_bounds.hpp"
#include "operators/node_helpers.hpp"
#include "operators/statement_node.hpp"
#include "detail/spaces.hpp"
#include "forms/boundary_writer.hpp"
#include "stag/boundary.hpp"
#include "stag/local_copy.hpp"
#include "stag/measure_reader.hpp"
#include "stag/stencil.hpp"
#include "stag/trisk.hpp"
#include "stag/trisk_weno.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "ir/matrix.hpp"
#include "ir/num.hpp"

namespace declib {

namespace detail {

using namespace trisk;

namespace {

// The local indices of the cells outside the domain that this rank owns
// (one copy of each), in a ghosted local vector of dm.
std::vector<int> owned_outside(DM dm)
{
    Vec ones, mark;
    DECLIB_PETSC(DMGetLocalVector(dm, &ones));
    DECLIB_PETSC(DMGetLocalVector(dm, &mark));
    DECLIB_PETSC(VecSet(ones, 1));
    DECLIB_PETSC(VecSet(mark, 0));
    stag::detail::outside_canonical(dm, mark, ones);
    std::vector<int> out;
    PetscInt n = 0;
    const PetscScalar* a;
    DECLIB_PETSC(VecGetLocalSize(mark, &n));
    DECLIB_PETSC(VecGetArrayRead(mark, &a));
    for (PetscInt i = 0; i < n; ++i)
        if (PetscRealPart(a[i]) > 0.5) out.push_back(static_cast<int>(i));
    DECLIB_PETSC(VecRestoreArrayRead(mark, &a));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &mark));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &ones));
    return out;
}

// The global number (plus one) of every point of a ghosted local vector of
// dm, zero outside the domain.
std::vector<Real> local_ids(DM dm)
{
    Vec g, loc;
    DECLIB_PETSC(DMGetGlobalVector(dm, &g));
    DECLIB_PETSC(DMGetLocalVector(dm, &loc));
    PetscInt lo = 0, hi = 0;
    DECLIB_PETSC(VecGetOwnershipRange(g, &lo, &hi));
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(g, &a));
    for (PetscInt i = lo; i < hi; ++i) a[i - lo] = static_cast<Real>(i + 1);
    DECLIB_PETSC(VecRestoreArray(g, &a));
    DECLIB_PETSC(VecSet(loc, 0));
    DECLIB_PETSC(DMGlobalToLocal(dm, g, INSERT_VALUES, loc));
    PetscInt n = 0;
    const PetscScalar* r;
    DECLIB_PETSC(VecGetLocalSize(loc, &n));
    DECLIB_PETSC(VecGetArrayRead(loc, &r));
    std::vector<Real> out(static_cast<std::size_t>(n));
    for (PetscInt i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = PetscRealPart(r[i]);
    DECLIB_PETSC(VecRestoreArrayRead(loc, &r));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &loc));
    DECLIB_PETSC(DMRestoreGlobalVector(dm, &g));
    return out;
}

// Whether a probe pair (a = coefficient times a point's number, b = the
// coefficient) names one point: b nonzero and a / b a whole number.
bool decoded(Real a, Real b)
{
    if (b == 0) {
        if (a != 0) throw Error("TriskWallClosure: probe of the closure data failed (internal error)");
        return false;
    }
    const Real id = a / b;
    if (std::abs(id - std::round(id)) > 1e-6 * std::max(Real(1), std::abs(id)) || std::round(id) < 1)
        throw Error("TriskWallClosure: probe of the closure data failed (internal error)");
    return true;
}

void require_form(const Form& f, const FormType& want, const std::string& who, const char* what)
{
    if (!(f.type() == want))
        throw TypeError(who + ": " + what + " is a " + to_string(f.type()) + ", expected a " + to_string(want));
    require_domain_space(f.space(), who.c_str());
    if (f.space().manifold().dimension() != 2)
        throw TypeError(who + ": TRiSK operators need a two-dimensional grid");
}

// A zeroed local vector written into (or added to) a global vector at the end.
class LocalSum {
public:
    explicit LocalSum(DM dm) : dm_(dm)
    {
        DECLIB_PETSC(DMGetLocalVector(dm_, &loc_));
        DECLIB_PETSC(VecSet(loc_, 0));
        DECLIB_PETSC(VecGetArray(loc_, &a_));
    }
    ~LocalSum()
    {
        if (a_) VecRestoreArray(loc_, &a_);
        DMRestoreLocalVector(dm_, &loc_);
    }
    LocalSum(const LocalSum&) = delete;
    LocalSum& operator=(const LocalSum&) = delete;
    PetscScalar& operator[](int i) { return a_[i]; }
    void add_to(Vec global, bool insert = false)
    {
        DECLIB_PETSC(VecRestoreArray(loc_, &a_));
        a_ = nullptr;
        if (!insert) DECLIB_PETSC(VecSet(global, 0));
        DECLIB_PETSC(DMLocalToGlobal(dm_, loc_, insert ? INSERT_VALUES : ADD_VALUES, global));
    }

private:
    DM dm_;
    Vec loc_ = nullptr;
    PetscScalar* a_ = nullptr;
};

} // namespace

// ------------------------------------------------------------------ ratio

// The geometry of the depth reconstruction: per owned twisted edge, the two
// twisted 2-cells next to it with their incidences and the line of cells
// across it; the Phi weights and the cell measures.
class MassFluxRatioCore {
public:
    MassFluxRatioCore(const FormSpace& t2, MassFluxRatioOptions o) : opt_(std::move(o)), rule_(depth_bound(opt_.bound))
    {
        const char* who = "MassFluxRatio";
        const DiscreteManifold& M = t2.manifold();
        t2_ = M.space(2, Orientation::Twisted);
        t1_ = M.space(1, Orientation::Twisted);
        s1_ = M.space(1, Orientation::Straight);
        const TriskGrid g(*t1_, opt_.phi.scheme == PhiScheme::Metric || opt_.phi.scheme == PhiScheme::Blended, who);
        mapping2_ = g.mapping2();
        detail::require_phi_blend(opt_.phi, who);
        if (opt_.weno_order != 3 && opt_.weno_order != 5)
            throw TypeError(std::string(who) + ": the WENO order must be 3 or 5");
        require_weno_weights(opt_.weno_weights, who);
        if (opt_.reconstruction == DepthReconstruction::Weno) {
            PetscInt sw = 0;
            DECLIB_PETSC(DMStagGetStencilWidth(t2_->dm(), &sw));
            const PetscInt need = opt_.weno_order == 5 ? 3 : 2;
            if (sw < need)
                throw TypeError(std::string(who) + ": WENO depths of order " + std::to_string(opt_.weno_order) +
                                " need a topology stencil width of at least " + std::to_string(need) + ", got " +
                                std::to_string(sw));
        }
        rule_.require_width(t2_->dm(), who);

        const auto t1lay = stag::detail::local_layout(t1_->dm());
        const auto t2lay = stag::detail::local_layout(t2_->dm());
        const auto t1slots = stag::detail::slots_of(t1_->dm(), 2);
        const auto t2slots = stag::detail::slots_of(t2_->dm(), 2);
        const unsigned cell_axes = mapping2_ ? 0u : 3u;
        const int t2slot = t2slots.s[stag::detail::stratum_index(cell_axes, 2)][0];
        const auto cell_local = [&](const Cell& c) { return t2lay.index(c.i, c.j, 0, t2slot); };
        // A twisted 2-cell cut by a wall (straight_on_primal: the dual cell of a wall vertex).
        const auto cut = [&](const Cell& c) {
            if (!mapping2_) return false;
            return (!g.periodic(0) && (c.i == 0 || c.i == g.N(0))) || (!g.periodic(1) && (c.j == 0 || c.j == g.N(1)));
        };
        const bool weno = opt_.reconstruction == DepthReconstruction::Weno;
        for (unsigned A = 1; A <= 2; ++A) {
            const auto box = stag::detail::owned_cells(t1_->dm(), A);
            const int tslot = t1slots.s[stag::detail::stratum_index(A, 2)][0];
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    Edge e;
                    e.cell = Cell{A, i, j};
                    e.tloc = t1lay.index(i, j, 0, tslot);
                    const std::array<Cell, 2> ends = mapping2_ ? edge_vertices(e.cell) : edge_cells(e.cell);
                    const int axis = mapping2_ ? (A == 1u ? 0 : 1) : (A == 1u ? 1 : 0);
                    for (int s = 0; s < 2; ++s) {
                        const Cell& c = ends[static_cast<std::size_t>(s)];
                        if (!g.present(c)) continue;
                        const int inc = mapping2_ ? dual_incidence(c, e.cell) : primal_incidence(c, e.cell);
                        if (e.out == 0) e.out = s == 0 ? inc : -inc;
                        if (!cut(c)) e.inc[static_cast<std::size_t>(s)] = inc;
                    }
                    for (int m = 0; m < 6; ++m) {
                        if (!weno && m != 2 && m != 3) continue;
                        // WENO3 reads no outer cell, so its lines fit two ghost layers.
                        if (weno && opt_.weno_order == 3 && (m == 0 || m == 5)) continue;
                        const Cell& base = m < 3 ? ends[0] : ends[1];
                        Cell c = base;
                        (axis == 0 ? c.i : c.j) += m < 3 ? m - 2 : m - 3;
                        if (g.present(c) && !cut(c)) e.line[static_cast<std::size_t>(m)] = cell_local(c);
                    }
                    // The cells of the bound: cut ones too.
                    if (rule_.active()) {
                        const auto at = [&](const Cell& c) { return g.present(c) ? cell_local(c) : -1; };
                        for (int m = rule_.first(); m <= 5 - rule_.first(); ++m) {
                            Cell c = m < 3 ? ends[0] : ends[1];
                            (axis == 0 ? c.i : c.j) += m < 3 ? m - 2 : m - 3;
                            e.bound[static_cast<std::size_t>(m)] = at(c);
                        }
                        for (std::size_t s = 0; s < 2; ++s)
                            for (const auto& off : rule_.near()) {
                                Cell c = ends[s];
                                (axis == 0 ? c.i : c.j) += off[0];
                                (axis == 0 ? c.j : c.i) += off[1];
                                e.near[s].push_back(at(c));
                            }
                    }
                    edges_.push_back(e);
                }
        }
        build_tables(who);
        edges_ = {};
    }
    const SpacePtr& t2() const noexcept { return t2_; }
    const SpacePtr& t1() const noexcept { return t1_; }
    const SpacePtr& s1() const noexcept { return s1_; }
    const MassFluxRatioOptions& options() const noexcept { return opt_; }

    // Whether r = 1 everywhere.
    bool trivial() const noexcept { return opt_.reconstruction == DepthReconstruction::Centered && !rule_.active(); }
    // Whether r freezes something of the mass in its approximate derivative.
    bool freezes() const noexcept { return opt_.reconstruction == DepthReconstruction::Weno || rule_.active(); }
    bool bounded() const noexcept { return rule_.active(); }

    // output = r G for the ratio r = hat / h_e of the mass in field h, with
    //   h_e = Phi^T (h / |c|), hat the density h / |c| reconstructed on the
    // upwind side of F (incidence +1 for F >= 0) along the line of cells
    // across the edge: upwind, or WENO5 / WENO3 with the weights that the
    // mass in field `weights` gives; r = 1 where h_e = 0, a cell is missing
    // or cut, or the line runs out (the line's weights, 1 / |c| or 0, give
    // the cells that are present). With a bound, hat (h_e where r = 1 without one) is brought into the interval of
    // the densities of the two cells, cut ones too.
    void lower(ir::NodeBuilder& b, int h, int weights, int F, int G) const
    {
        ir::Program& p = b.program();
        if (trivial()) {
            for (const unsigned A : {1u, 2u}) b.assign(A, 0, p.read(G, A, 0));
            return;
        }
        using MS = ir::MatrixStencil;
        const auto lin = [&](const MS& S, unsigned A, int f) {
            ir::Ref acc = p.constant(0);
            if (const MS::Row* r = S.row(A, 0))
                for (const auto& t : r->terms)
                    acc = p.add(acc, p.multiply(S.weight(p, *r, t), p.read(f, t.stratum, t.component, t.offset)));
            return acc;
        };
        const auto coef = [&](const MS& S, unsigned A) {
            const MS::Row* r = S.row(A, 0);
            return r ? S.weight_at(p, *r, A, 0, ir::Offset{0, 0, 0}) : p.constant(0);
        };
        ir::NumScope scope(p);
        using N = ir::Num;
        const ir::Ref one = p.constant(1);
        // The values at place m of a line in field f, and whether the cell is there.
        const auto there = [&](const MS& P, unsigned A) {
            ir::Ref w = p.constant(0); // one cell per place, with a positive weight
            if (const MS::Row* pr = P.row(A, 0))
                for (const auto& t : pr->terms) w = p.add(w, P.weight(p, *pr, t));
            return p.select(p.negate(w), p.constant(0), one);
        };
        for (const auto& row : depth_->rows()) {
            const unsigned A = row.stratum;
            const ir::Ref he = lin(*depth_, A, h);
            // The face density of the masses `of` with the weights of `by`: without a bound over their h_e.
            const auto face = [&](int of, int by, ir::Ref depth, bool ratio) {
                const ir::Ref plain = ratio ? one : depth;
                if (opt_.reconstruction == DepthReconstruction::Centered) return plain;
                const auto over = [&](ir::Ref x) { return ratio ? p.divide(x, depth) : x; };
                const ir::Ref i0 = coef(*inc_[0], A), i1 = coef(*inc_[1], A);
                std::array<ir::Ref, 6> val{}, wgt{}, wid{}, have{};
                for (std::size_t m = 0; m < 6; ++m) {
                    val[m] = lin(*line_[m], A, of);
                    wgt[m] = by == of ? val[m] : lin(*line_[m], A, by);
                    wid[m] = coef(*width_[m], A);
                    have[m] = there(*line_[m], A);
                }
                // The value from one side (up0: cell 0 of the edge is upwind).
                const auto side = [&](bool up0) {
                    std::array<N, 6> x, q, w;
                    std::array<ir::Ref, 6> ok{};
                    for (std::size_t m = 0; m < 6; ++m) {
                        const std::size_t mm = up0 ? m : 5 - m;
                        x[m] = N::of(val[mm]);
                        q[m] = N::of(wgt[mm]);
                        w[m] = N::of(wid[mm]);
                        ok[m] = have[mm];
                    }
                    const auto all = [&](std::size_t lo, std::size_t hi) {
                        ir::Ref a = one;
                        for (std::size_t m = lo; m <= hi; ++m) a = p.multiply(a, ok[m]);
                        return p.subtract(a, p.constant(0.5));
                    };
                    if (opt_.reconstruction == DepthReconstruction::Upwind)
                        return p.select(all(2, 2), over(x[2].r), plain);
                    const bool equal = std::all_of(w.begin(), w.end(), [](const N& v) { return v.is(1); });
                    const auto weno_of = [&](int order) {
                        return equal ? weno_value(order, q, x, opt_.weno_epsilon, opt_.weno_weights)
                                     : weno_value(order, q, x, w, opt_.weno_epsilon, opt_.weno_weights);
                    };
                    ir::Ref r = p.select(all(1, 3), over(weno_of(3).r), plain);
                    if (opt_.weno_order == 5)
                        r = p.select(all(0, 4), over(weno_of(5).r), r);
                    return r;
                };
                // Incidence +1 for outflow (F >= 0), -1 otherwise: cell 0 upwind when its incidence is the wanted one.
                const ir::Ref want = p.select(p.read(F, A, 0), one, p.constant(-1));
                const ir::Ref up = p.select(p.subtract(p.multiply(i0, want), p.constant(0.5)), side(true), side(false));
                const ir::Ref both = p.multiply(i0, i1);
                return p.select(p.subtract(p.multiply(both, both), p.constant(0.5)), up, plain);
            };
            ir::Ref r = -1;
            if (!rule_.active()) {
                r = face(h, weights, he, true);
            } else {
                // The flux out of the cell at place 2 of the line, by its sign.
                const N flux = N::of(p.multiply(coef(*out_, A), p.read(F, A, 0)));
                const auto cells = [&](int f) {
                    EdgeBoundRule::Cells c;
                    for (std::size_t m = 0; m < 6; ++m)
                        if (bound_[m]) c.line[m] = {N::of(lin(*bound_[m], A, f)), N::of(there(*bound_[m], A))};
                    for (std::size_t s = 0; s < 2; ++s)
                        for (const auto& P : near_[s]) c.near[s].push_back({N::of(lin(*P, A, f)), N::of(there(*P, A))});
                    return c;
                };
                N hat(0);
                if (weights == h) {
                    hat = rule_.value(cells(h), flux, N::of(face(h, h, he, false)));
                } else {
                    const ir::Ref hw = lin(*depth_, A, weights);
                    hat = rule_.frozen(cells(weights), flux, N::of(face(weights, weights, hw, false)), cells(h),
                                       N::of(face(h, weights, he, false)));
                }
                r = p.divide(hat.r, he);
            }
            r = p.select(p.negate(p.multiply(he, he)), one, r);
            b.assign(A, 0, p.multiply(r, p.read(G, A, 0)));
        }
    }

private:
    // The weights that the statements read, by row (a twisted edge): the
    // edge depth, the incidences of the two cells, the line of densities.
    void build_tables(const char* who)
    {
        if (trivial()) return;
        using LR = ir::MatrixStencil::LocalRow;
        using MS = ir::MatrixStencil;
        const auto need = [&](std::shared_ptr<const MS> S) {
            if (!S) throw Error(std::string(who) + ": the weights reach beyond the ghost layers (internal error)");
            return S;
        };
        Vec measures = trisk_cell_measures(*t2_);
        {
            Mat phi = assemble_trisk(t2_->dm(), t1_->dm(), trisk_scheme_phi_coo(*t2_, *t1_, opt_.phi, who), MATAIJ);
            Mat PT = nullptr;
            DECLIB_PETSC(MatTranspose(phi, MAT_INITIAL_MATRIX, &PT));
            Vec inv = nullptr;
            DECLIB_PETSC(MatCreateVecs(PT, &inv, nullptr));
            DECLIB_PETSC(VecCopy(measures, inv));
            DECLIB_PETSC(VecReciprocal(inv));
            DECLIB_PETSC(MatDiagonalScale(PT, nullptr, inv));
            depth_ = need(MS::create(PT, t1_->dm(), t2_->dm(), 2, "mass-flux-ratio edge depth"));
            DECLIB_PETSC(VecDestroy(&inv));
            DECLIB_PETSC(MatDestroy(&PT));
            DECLIB_PETSC(MatDestroy(&phi));
        }
        {
            const LocalCopy ml(t2_->dm(), measures);
            std::array<std::vector<LR>, 2> inc;
            std::array<std::vector<LR>, 6> line, width, bound;
            std::vector<LR> out;
            const std::size_t nn = rule_.near().size();
            std::array<std::vector<std::vector<LR>>, 2> near{std::vector<std::vector<LR>>(nn),
                                                             std::vector<std::vector<LR>>(nn)};
            // A row with the density of one cell, or none.
            const auto density = [&](std::vector<LR>& rows, const LR& r, int cell) {
                rows.push_back(r);
                if (cell >= 0) rows.back().entries.push_back({cell, Scalar(1) / ml[cell]});
            };
            for (const Edge& e : edges_) {
                LR r;
                r.element[0] = e.cell.i;
                r.element[1] = e.cell.j;
                r.stratum = e.cell.axes;
                for (std::size_t s = 0; s < 2; ++s) {
                    inc[s].push_back(r);
                    inc[s].back().entries.push_back({e.tloc, static_cast<Scalar>(e.inc[s])});
                }
                for (std::size_t m = 0; m < 6; ++m) density(line[m], r, e.line[m]);
                // The widths of the line's cells: their measures, relative to that of a cell beside the edge.
                const int beside = e.line[2] >= 0 ? e.line[2] : e.line[3];
                for (std::size_t m = 0; m < 6; ++m) {
                    const bool have = e.line[m] >= 0 && beside >= 0;
                    width[m].push_back(r);
                    width[m].back().entries.push_back({e.tloc, have ? relative_width(ml[e.line[m]], ml[beside]) : 1});
                }
                if (!rule_.active()) continue;
                for (std::size_t m = 0; m < 6; ++m) density(bound[m], r, e.bound[m]);
                for (std::size_t s = 0; s < 2; ++s)
                    for (std::size_t k = 0; k < nn; ++k) density(near[s][k], r, e.near[s][k]);
                out.push_back(r);
                out.back().entries.push_back({e.tloc, static_cast<Scalar>(e.out)});
            }
            for (std::size_t s = 0; s < 2; ++s)
                inc_[s] = need(MS::create_local(inc[s], t1_->dm(), t1_->dm(), 2, "mass-flux-ratio incidences"));
            for (std::size_t m = 0; m < 6; ++m) {
                line_[m] = need(MS::create_local(line[m], t1_->dm(), t2_->dm(), 2, "mass-flux-ratio line"));
                width_[m] = need(MS::create_local(width[m], t1_->dm(), t1_->dm(), 2, "mass-flux-ratio widths"));
            }
            if (rule_.active()) {
                out_ = need(MS::create_local(out, t1_->dm(), t1_->dm(), 2, "mass-flux-ratio outflow signs"));
                const auto f = static_cast<std::size_t>(rule_.first());
                for (std::size_t m = f; m < 6 - f; ++m)
                    bound_[m] = need(MS::create_local(bound[m], t1_->dm(), t2_->dm(), 2, "mass-flux-ratio bound"));
                for (std::size_t s = 0; s < 2; ++s)
                    for (const auto& rows : near[s])
                        near_[s].push_back(need(MS::create_local(rows, t1_->dm(), t2_->dm(), 2, "mass-flux-ratio bound")));
            }
        }
        DECLIB_PETSC(VecDestroy(&measures));
    }

    std::shared_ptr<const ir::MatrixStencil> depth_;
    std::array<std::shared_ptr<const ir::MatrixStencil>, 2> inc_;
    std::array<std::shared_ptr<const ir::MatrixStencil>, 6> line_, width_;
    // Of the bound: the sign of the flux out of the cell at place 2, the line and the neighbours off it.
    std::shared_ptr<const ir::MatrixStencil> out_;
    std::array<std::shared_ptr<const ir::MatrixStencil>, 6> bound_;
    std::array<std::vector<std::shared_ptr<const ir::MatrixStencil>>, 2> near_;

    // The bound of a depth: never below 0.
    static EdgeBoundRule depth_bound(EdgeBoundOptions o)
    {
        const EdgeBoundRule given(o, "MassFluxRatio"); // the options as they are
        o.lower = std::max(given.options().lower, Real(0));
        return EdgeBoundRule(o, "MassFluxRatio");
    }

    struct Edge {
        Cell cell;
        int tloc = 0;
        std::array<int, 2> inc{0, 0};                  // incidences of the two cells (0: absent or cut)
        std::array<int, 6> line{-1, -1, -1, -1, -1, -1}; // cells across the edge; 2, 3 next to it
        int out = 0;                                   // the sign of a flux out of the cell at place 2
        std::array<int, 6> bound{-1, -1, -1, -1, -1, -1}; // that line with the cut cells
        std::array<std::vector<int>, 2> near;             // the neighbours off the line of its cells 2 and 3
    };
    MassFluxRatioOptions opt_;
    EdgeBoundRule rule_;
    SpacePtr t2_, t1_, s1_;
    bool mapping2_ = false;
    std::vector<Edge> edges_; // while the tables are built
};

using RatioCorePtr = std::shared_ptr<const MassFluxRatioCore>;

// (h, F, G) -> r(h, F) G for G a twisted 1-form or (straight) a straight
// one; or, with `frozen`, (p, h, F, G) -> the ratio of the mass p with the
// WENO weights that h gives, times G.
class RatioNode : public StatementNode {
public:
    RatioNode(RatioCorePtr core, bool straight, bool frozen, std::string name)
        : StatementNode(inputs(*core, straight, frozen), straight ? core->s1() : core->t1(), std::move(name)),
          core_(std::move(core)), frozen_(frozen)
    {
    }
    bool lower(ir::NodeBuilder& b) const override
    {
        const int k = frozen_ ? 1 : 0;
        core_->lower(b, b.input(0), b.input(k), b.input(k + 1), b.input(k + 2));
        return true;
    }

private:
    // Rational in h (by branch with a bound), linear in G, by branch in F.
    bool twice_differentiable() const noexcept override { return true; }
    static std::vector<Input> inputs(const MassFluxRatioCore& C, bool straight, bool frozen)
    {
        const bool read = !C.trivial();
        Input h, F, G;
        h.space = C.t2();
        F.space = C.t1();
        G.space = straight ? C.s1() : C.t1();
        h.read = F.read = read;
        h.exact = !C.bounded();
        F.flat = true;
        G.linear = true;
        return frozen ? std::vector<Input>{h, h, F, G} : std::vector<Input>{h, F, G};
    }
    RatioCorePtr core_;
    bool frozen_;
};

// The nodes of a ratio, for G twisted (0) and straight (1).
struct MassFluxRatioNodes {
    explicit MassFluxRatioNodes(RatioCorePtr c) : core(std::move(c))
    {
        for (int k = 0; k < 2; ++k) {
            const std::string of = k ? " (straight)" : "";
            ratio[k] = std::make_shared<const RatioNode>(core, k == 1, false, "mass-flux-ratio" + of);
            frozen[k] = std::make_shared<const RatioNode>(core, k == 1, true, "mass-flux-ratio, limiters frozen" + of);
        }
    }
    // dh -> (dr/dh dh) G at (h, F), the WENO weights and the bound differentiated (`exact`) or frozen.
    OpPtr mass_derivative(const Form& h, const Form& F, const Form& G, bool straight, bool exact) const
    {
        if (exact || !core->freezes())
            return ratio[straight]->derivative(0, {&h, &F, &G});
        return frozen[straight]->derivative(0, {&h, &h, &F, &G});
    }
    RatioCorePtr core;
    std::shared_ptr<const RatioNode> ratio[2], frozen[2];
};

// The values of a ratio on twisted and on straight 1-forms, recomputed when h or F change.
class MassFluxRatioCache {
public:
    MassFluxRatioCache(std::shared_ptr<const MassFluxRatioNodes> nodes, const Form& h, const Form& F)
        : nodes_(std::move(nodes)), h_(&h), F_(&F)
    {
    }
    PetscObjectState key() const { return h_->state() + F_->state(); }
    const Form& get(bool straight) const
    {
        Values& v = values_[straight];
        const PetscObjectState k = key();
        if (!v.r || k != v.key) {
            const auto& node = *nodes_->ratio[straight];
            if (!v.r) {
                v.r.emplace(node.range()->zeros());
                v.one.emplace(node.range()->zeros());
                v.one->fill(1);
            }
            node.apply({h_, F_, &*v.one}, *v.r);
            v.key = k;
        }
        return *v.r;
    }
    // G -> r G with the statements of r at the current h and F.
    const OpPtr& map(bool straight) const
    {
        OpPtr& m = maps_[straight];
        if (!m) {
            ones_[straight].emplace(nodes_->ratio[straight]->range()->zeros());
            m = nodes_->ratio[straight]->derivative(2, {h_, F_, &*ones_[straight]});
        }
        return m;
    }

private:
    struct Values {
        std::optional<Form> r, one;
        PetscObjectState key = 0;
    };
    std::shared_ptr<const MassFluxRatioNodes> nodes_;
    const Form* h_;
    const Form* F_;
    mutable Values values_[2];
    mutable std::optional<Form> ones_[2]; // where map() takes its derivative (r G is linear in G)
    mutable OpPtr maps_[2];
};

namespace {

// r on straight 1-forms (the pairing adjoint of the ratio).
class StraightRatio final : public LinearOperator {
public:
    StraightRatio(SpacePtr s1, std::shared_ptr<const MassFluxRatioCache> cache)
        : s1_(std::move(s1)), cache_(std::move(cache))
    {
    }
    const SpacePtr& domain() const noexcept override { return s1_; }
    const SpacePtr& range() const noexcept override { return s1_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(VecPointwiseMult(y.global_vec(), x.global_vec(), cache_->get(true).global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override { apply(y, x); }
    bool is_diagonal() const noexcept override { return true; }
    std::string name() const override { return "mass-flux-ratio (straight)"; }
    bool lower(ir::NodeBuilder& b) const override { return cache_->map(true)->lower(b); }
    bool lower_transpose(ir::NodeBuilder& b) const override { return lower(b); }

protected:
    PetscObjectState cache_key() const override { return cache_->key(); }

private:
    SpacePtr s1_;
    std::shared_ptr<const MassFluxRatioCache> cache_;
};

// (h, F, G) -> r(h, F) G as a node of graphs.
class MassFluxRatioNode final : public RatioNode {
public:
    MassFluxRatioNode(std::shared_ptr<const MassFluxRatioNodes> nodes, bool straight)
        : RatioNode(nodes->core, straight, false, straight ? "mass-flux-ratio node (gradient)" : "mass-flux-ratio node"),
          nodes_(std::move(nodes)), straight_(straight)
    {
    }
    // The mass derivative with the WENO weights and the bound frozen; the approximation drops F.
    bool has_approximate_derivative(int s) const noexcept override { return s != 1 || !depends_on(1); }
    OpPtr approximate_derivative(int s, const std::vector<const Form*>& x) const override
    {
        if (s == 0 && depends_on(0)) return nodes_->mass_derivative(*x[0], *x[1], *x[2], straight_, false);
        if (s == 1 && depends_on(1)) throw TypeError(name() + ": the approximation freezes the flux");
        return derivative(s, x);
    }

    // Pairs with F are zero (signs only); (h, G) is the mass derivative with the direction in G; (h, h) by the
    // statements of the mass derivative.
    bool has_second_derivative(int, int) const noexcept override { return true; }
    void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        check_second(s, t, "apply_second_derivative");
        if (s == 0 && t == 0 && depends_on(0)) return RatioNode::apply_second_derivative(s, t, x, v, u, y);
        if (s + t != 2 || s == t || !depends_on(0)) {
            y.fill(0);
            return;
        }
        // (dr/dh dh) G with dh the direction in h and G the one in G.
        const Form& dh = s == 0 ? v : u;
        const Form& G = s == 0 ? u : v;
        derivative(0, {x[0], x[1], &G})->apply(dh, y);
    }
    void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& w, Form& z) const override
    {
        check_second(s, t, "apply_second_derivative_transpose");
        if (s == 0 && t == 0 && depends_on(0)) return RatioNode::apply_second_derivative_transpose(s, t, x, v, w, z);
        if (s + t != 2 || s == t || !depends_on(0)) {
            z.fill(0);
            return;
        }
        // <w, (dr v) G> = <(dr v) w, G> for v in h; = <(dr)^T (v w), dh> for v in G (a diagonal product).
        if (s == 0) derivative(0, {x[0], x[1], &w})->apply(v, z);
        else derivative(0, {x[0], x[1], &v})->apply_transpose(w, z);
    }

private:
    void check_second(int s, int t, const char* what) const
    {
        if (s < 0 || t < 0 || s > 2 || t > 2 || !has_second_derivative(s, t))
            throw TypeError(name() + "::" + what + ": no second derivative in inputs " + std::to_string(s) + " and " +
                            std::to_string(t));
    }
    std::shared_ptr<const MassFluxRatioNodes> nodes_;
    bool straight_;
};

} // namespace

// ------------------------------------------------------------------ wall closure

class TriskWallClosureCore {
public:
    TriskWallClosureCore(SpacePtr s1, std::vector<BoundaryRegion> open) : s1_(std::move(s1)), open_(std::move(open))
    {
        const char* who = "TriskWallClosure";
        require_domain_space(*s1_, who);
        const FormType want{1, Orientation::Straight, Bundle::scalar()};
        if (!(s1_->type() == want))
            throw TypeError(std::string(who) + ": expected a space of " + to_string(want) + "s, got " +
                            to_string(s1_->type()) + "s");
        const TriskGrid g(*s1_, false, who);
        if (g.mapping2())
            throw TypeError(std::string(who) + ": the wall closure is for GridMapping::twisted_on_primal() "
                                               "(with straight_on_primal the walls take QWallRule)");
        if (g.wall_loops() == 0) throw TypeError(std::string(who) + ": the grid has no walls");
        const OpenFaces faces(g, open_, who);
        const DiscreteManifold& M = s1_->manifold();
        s0_ = M.space(0, Orientation::Straight);
        t0_ = M.space(0, Orientation::Twisted);
        t1_ = M.space(1, Orientation::Twisted);
        d0_ = ExteriorDerivative::create(s0_);
        dbd_ = BoundaryExteriorDerivative::create(s0_->boundary_space());
        bs1_ = s1_->boundary_space();
        if (!dbd_->range()->same_type_as(*bs1_))
            throw Error("TriskWallClosure: boundary spaces do not match (internal error)");
        const auto s1lay = stag::detail::local_layout(s1_->dm());
        const auto s0lay = stag::detail::local_layout(s0_->dm());
        const auto t1lay = stag::detail::local_layout(t1_->dm());
        const auto t0lay = stag::detail::local_layout(t0_->dm());
        const auto s1slots = stag::detail::slots_of(s1_->dm(), 2);
        const auto s0slots = stag::detail::slots_of(s0_->dm(), 2);
        const auto t1slots = stag::detail::slots_of(t1_->dm(), 2);
        const auto t0slots = stag::detail::slots_of(t0_->dm(), 2);
        const int bslot = s0slots.s[stag::detail::stratum_index(3u, 2)][0];
        const int vslot = t0slots.s[stag::detail::stratum_index(0u, 2)][0];
        const Geometry& geo = M.geometry();
        const MeasureReader lengths(geo.measure(t1_->cells()), 2);
        for (unsigned A = 1; A <= 2; ++A) {
            const auto box = stag::detail::owned_cells(s1_->dm(), A);
            const int slot = s1slots.s[stag::detail::stratum_index(A, 2)][0];
            const int tslot = t1slots.s[stag::detail::stratum_index(A, 2)][0];
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const Cell e{A, i, j};
                    if (!g.wall_edge(e)) continue;
                    // The wall-edge midpoint: the dual vertex just outside the wall.
                    const Cell b = A == 1u ? Cell{3u, i, j == 0 ? -1 : g.N(1)} : Cell{3u, i == 0 ? -1 : g.N(0), j};
                    Wall w{s1lay.index(i, j, 0, slot), s0lay.index(b.i, b.j, 0, bslot), 0};
                    // The cell inside, the other end of the wall-crossing edge.
                    const Cell c = A == 1u ? Cell{3u, i, j == 0 ? 0 : g.N(1) - 1} : Cell{3u, i == 0 ? 0 : g.N(0) - 1, j};
                    w.inner = s0lay.index(c.i, c.j, 0, bslot);
                    w.bi = b.i;
                    w.bj = b.j;
                    if (faces.edge(g, e)) {
                        w.open = true;
                        w.flux = t1lay.index(i, j, 0, tslot);
                        const auto cells = edge_cells(e);
                        const Cell& c = g.present(cells[0]) ? cells[0] : cells[1];
                        w.outward = primal_incidence(c, e);
                        const auto ends = edge_vertices(e);
                        for (int k = 0; k < 2; ++k)
                            w.ends[static_cast<std::size_t>(k)] =
                                t0lay.index(ends[static_cast<std::size_t>(k)].i, ends[static_cast<std::size_t>(k)].j, 0,
                                            vslot);
                        const int idx[3] = {i, j, 0};
                        w.length = lengths(A, idx);
                    }
                    walls_.push_back(w);
                }
        }
        any_open_ = faces.any();
        for (int a = 0; a < 2; ++a) {
            N_[a] = g.N(a);
            periodic_[a] = g.periodic(a);
        }
        // The coefficient of each wall value in dB on its wall-crossing edge.
        Form one = s0_->zeros();
        write_walls(one, std::vector<Real>(walls_.size(), 1), false);
        Form d1 = s1_->zeros();
        d0_->apply(one, d1);
        const LocalCopy dl(s1_->dm(), d1.global_vec());
        for (Wall& w : walls_) {
            w.sign = PetscRealPart(dl[w.edge]);
            if (std::abs(w.sign) < 0.5) throw Error("TriskWallClosure: wall value not read (internal error)");
        }
        if (any_open_) {
            // The coefficient of each boundary value of u_b in the vorticity of
            // the dual cell of its boundary vertex: d of a velocity with all
            // boundary values 1 and zero owned values, in the layout of the
            // twisted 0-forms (paired with the straight 2-forms).
            Form u = s1_->zeros();
            Form ones = bs1_->zeros();
            DECLIB_PETSC(VecSet(ones.global_vec(), 1));
            u.set_boundary_values(ones);
            const OpPtr d1op = ExteriorDerivative::create(s1_);
            Form du = d1op->range()->zeros();
            d1op->apply(u, du);
            inc_.emplace(t0_->zeros());
            DECLIB_PETSC(VecCopy(du.global_vec(), inc_->global_vec()));
            const Form trace = inc_->boundary_values();
            PetscInt nb = 0, nt = 0;
            DECLIB_PETSC(VecGetLocalSize(trace.global_vec(), &nt));
            DECLIB_PETSC(VecGetLocalSize(ones.global_vec(), &nb));
            if (nb != nt) throw Error("TriskWallClosure: boundary layouts do not match (internal error)");
        }
    }

    const SpacePtr& s1() const noexcept { return s1_; }
    const SpacePtr& s0() const noexcept { return s0_; }
    const SpacePtr& t0() const noexcept { return t0_; }
    const SpacePtr& t1() const noexcept { return t1_; }
    const SpacePtr& bs1() const noexcept { return bs1_; }
    const std::vector<BoundaryRegion>& open() const noexcept { return open_; }

    void set_wall_bernoulli(const Form& QF, Form& B) const
    {
        // The open values are data: keep them.
        std::vector<Real> bw(walls_.size(), 0);
        {
            Vec loc = B.local_vec();
            const PetscScalar* a;
            DECLIB_PETSC(VecGetArrayRead(loc, &a));
            for (std::size_t k = 0; k < walls_.size(); ++k)
                if (walls_[k].open) bw[k] = PetscRealPart(a[walls_[k].point]);
            DECLIB_PETSC(VecRestoreArrayRead(loc, &a));
        }
        // r = QF + dB with zero wall values; B_w = -r / sign on each closed wall-crossing edge.
        Form b0 = s0_->zeros();
        DECLIB_PETSC(VecCopy(B.global_vec(), b0.global_vec()));
        Form r = s1_->zeros();
        d0_->apply(b0, r);
        DECLIB_PETSC(VecAXPY(r.global_vec(), 1, QF.global_vec()));
        const LocalCopy rl(s1_->dm(), r.global_vec());
        for (std::size_t k = 0; k < walls_.size(); ++k)
            if (!walls_[k].open) bw[k] = -PetscRealPart(rl[walls_[k].edge]) / walls_[k].sign;
        B.clear_boundary_values();
        write_walls(B, bw, false);
    }

    void set_radiation_bernoulli(const Form& F, Real gravity, Real depth, Form& B) const
    {
        const Real c = std::sqrt(gravity * depth);
        const LocalCopy Fl(t1_->dm(), F.global_vec());
        std::vector<Real> bw(walls_.size(), 0);
        for (std::size_t k = 0; k < walls_.size(); ++k) {
            const Wall& w = walls_[k];
            if (!w.open) continue;
            const Real lam = w.length * c / gravity;
            bw[k] = gravity * depth + w.outward * PetscRealPart(Fl[w.flux]) / lam;
        }
        write_walls(B, bw, true);
    }

    void wall_circulation_tendency(const Form& B, Form& ub_t) const
    {
        const Form bb = B.boundary_values();
        dbd_->apply(bb, ub_t);
        ub_t.scale(-1);
    }

    Form core_tendency(const Form& B) const
    {
        Form out = bs1_->zeros();
        wall_circulation_tendency(B, out);
        return out;
    }

    // ub_t -= the PV flux of the open edges: each sends - q_w F_out / 2 into
    // the vorticity of the dual cells of its two end vertices.
    void add_open_circulation(const Form& q, const Form& F, const Form& q_in, Form& ub_t) const
    {
        if (!any_open_) return;
        const LocalCopy Fl(t1_->dm(), F.global_vec()), ql(t0_->dm(), q.global_vec()),
            qil(t0_->dm(), q_in.global_vec());
        LocalSum P(t0_->dm());
        for (const Wall& w : walls_) {
            if (!w.open) continue;
            const PetscScalar Fout = static_cast<Real>(w.outward) * Fl[w.flux];
            const LocalCopy& src = PetscRealPart(Fout) < 0 ? qil : ql;
            const PetscScalar qw = Real(0.5) * (src[w.ends[0]] + src[w.ends[1]]);
            for (int e : w.ends) P[e] += -Real(0.5) * qw * Fout;
        }
        Form p = t0_->zeros();
        P.add_to(p.global_vec());
        add_vertex_values(p, ub_t);
    }

    // ub_t += the trace of p divided by the coefficient of u_b in the
    // vorticity of each boundary vertex (zero off the boundary).
    void add_vertex_values(Form& p, Form& ub_t) const
    {
        {
            PetscScalar* pa;
            const PetscScalar* ia;
            PetscInt n = 0;
            DECLIB_PETSC(VecGetLocalSize(p.global_vec(), &n));
            DECLIB_PETSC(VecGetArray(p.global_vec(), &pa));
            DECLIB_PETSC(VecGetArrayRead(inc_->global_vec(), &ia));
            for (PetscInt i = 0; i < n; ++i) pa[i] = std::abs(ia[i]) > 0.5 ? pa[i] / ia[i] : PetscScalar(0);
            DECLIB_PETSC(VecRestoreArrayRead(inc_->global_vec(), &ia));
            DECLIB_PETSC(VecRestoreArray(p.global_vec(), &pa));
        }
        const Form trace = p.boundary_values();
        DECLIB_PETSC(VecAXPY(ub_t.global_vec(), 1, trace.global_vec()));
    }

    // ---- graph nodes (data_sites.hpp): the closure's natural data as sites.

    // (QF, B) -> B with B_w on every wall: B_c - QF_e / sign on the closed
    // wall-crossing edges, the data of B on the open ones.
    std::shared_ptr<const DataSiteSpec> bernoulli_spec() const
    {
        auto spec = std::make_shared<DataSiteSpec>();
        spec->name = "TriskWallClosure wall Bernoulli";
        spec->inputs = {s1_, s0_};
        spec->range = s0_;
        spec->base = 1;
        spec->keep_data = false;
        spec->reads_data = {false, any_open_};
        for (const Wall& w : walls_) {
            DataSite site;
            site.index = w.point;
            SitePart part;
            if (w.open)
                part.terms.push_back(SiteTerm{1, SiteRead{1, w.point}, {}});
            else {
                part.terms.push_back(SiteTerm{1, SiteRead{1, w.inner}, {}});
                part.terms.push_back(SiteTerm{-1 / w.sign, SiteRead{0, w.edge}, {}});
            }
            site.parts.push_back(std::move(part));
            spec->sites.push_back(std::move(site));
        }
        return spec;
    }

    // (F, B) -> B with the radiation values g H + F_out / lambda on the open walls.
    std::shared_ptr<const DataSiteSpec> radiation_spec(Real gravity, Real depth) const
    {
        auto spec = std::make_shared<DataSiteSpec>();
        spec->name = "TriskWallClosure radiation Bernoulli";
        spec->inputs = {t1_, s0_};
        spec->range = s0_;
        spec->base = 1;
        spec->keep_data = true;
        spec->reads_data = {false, false};
        const Real c = std::sqrt(gravity * depth);
        for (const Wall& w : walls_) {
            if (!w.open) continue;
            DataSite site;
            site.index = w.point;
            site.constant = gravity * depth;
            const Real lam = w.length * c / gravity;
            SitePart part;
            part.terms.push_back(SiteTerm{w.outward / lam, SiteRead{0, w.flux}, {}});
            site.parts.push_back(std::move(part));
            spec->sites.push_back(std::move(site));
        }
        return spec;
    }

    // B (and q, F, q_in with open faces) -> the straight 1-form with zero
    // owned values and the wall circulation tendency as its natural data.
    // Each datum's dependence on the wall values (and the open edges' PV
    // flux on the boundary vertices) is read off wall_circulation_tendency()
    // by probing: the values of one colour of midpoints at a time, once as
    // their numbers and once as ones.
    std::shared_ptr<const DataSiteSpec> tendency_spec() const
    {
        auto spec = std::make_shared<DataSiteSpec>();
        spec->name = any_open_ ? "TriskWallClosure circulation tendency (open faces)"
                               : "TriskWallClosure circulation tendency";
        // Input 0 is the velocity tendency, whose owned values the result keeps.
        spec->range = s1_;
        spec->base = 0;
        spec->keep_data = false;
        if (any_open_) {
            spec->inputs = {s1_, s0_, t0_, t1_, t0_};
            spec->reads_data = {false, true, false, false, false};
        } else {
            spec->inputs = {s1_, s0_};
            spec->reads_data = {false, true};
        }
        DM dm1 = s1_->dm(), dm0 = s0_->dm();
        const std::vector<int> sites = owned_outside(dm1);
        std::vector<std::vector<SitePart>> parts(sites.size());
        std::vector<SitePart> closed(sites.size());
        // The midpoints' numbers and where this rank holds them.
        PetscInt n = static_cast<PetscInt>(walls_.size()), first = 0;
        DECLIB_PETSC(MPI_Exscan(&n, &first, 1, MPIU_INT, MPI_SUM, PetscObjectComm(reinterpret_cast<PetscObject>(dm0))));
        int rank = 0;
        DECLIB_PETSC(MPI_Comm_rank(PetscObjectComm(reinterpret_cast<PetscObject>(dm0)), &rank));
        if (rank == 0) first = 0;
        std::map<long, int> point_of;
        {
            Vec loc;
            DECLIB_PETSC(DMGetLocalVector(dm0, &loc));
            DECLIB_PETSC(VecSet(loc, 0));
            PetscScalar* a;
            DECLIB_PETSC(VecGetArray(loc, &a));
            for (std::size_t k = 0; k < walls_.size(); ++k) a[walls_[k].point] = static_cast<Real>(first + k + 1);
            DECLIB_PETSC(VecRestoreArray(loc, &a));
            stag::detail::exchange_boundary_ghosts(dm0, loc);
            const PetscScalar* r;
            PetscInt m = 0;
            DECLIB_PETSC(VecGetLocalSize(loc, &m));
            DECLIB_PETSC(VecGetArrayRead(loc, &r));
            for (PetscInt i = 0; i < m; ++i) {
                const long id = std::lround(PetscRealPart(r[i]));
                if (id > 0 && PetscRealPart(r[i]) == static_cast<Real>(id)) point_of.emplace(id, static_cast<int>(i));
            }
            DECLIB_PETSC(VecRestoreArrayRead(loc, &r));
            DECLIB_PETSC(DMRestoreLocalVector(dm0, &loc));
        }
        // The response of the data of a straight 1-form to wall values v of the midpoints of colour c.
        const auto respond = [&](const std::vector<Real>& v) {
            Form B = s0_->zeros();
            write_walls(B, v, false);
            Form y = s1_->zeros();
            y.set_boundary_values(core_tendency(B));
            std::vector<Real> out(sites.size());
            const PetscScalar* r;
            Vec loc = y.local_vec();
            DECLIB_PETSC(VecGetArrayRead(loc, &r));
            for (std::size_t k = 0; k < sites.size(); ++k) out[k] = PetscRealPart(r[sites[k]]);
            DECLIB_PETSC(VecRestoreArrayRead(loc, &r));
            return out;
        };
        int colours = 0;
        for (const Wall& w : walls_) colours = std::max(colours, colour(w) + 1);
        int all = 0;
        DECLIB_PETSC(MPI_Allreduce(&colours, &all, 1, MPI_INT, MPI_MAX, PetscObjectComm(reinterpret_cast<PetscObject>(dm0))));
        for (int c = 0; c < all; ++c) {
            std::vector<Real> ids(walls_.size(), 0), ones(walls_.size(), 0);
            for (std::size_t k = 0; k < walls_.size(); ++k)
                if (colour(walls_[k]) == c) {
                    ids[k] = static_cast<Real>(first + k + 1);
                    ones[k] = 1;
                }
            const std::vector<Real> a = respond(ids), b = respond(ones);
            for (std::size_t k = 0; k < sites.size(); ++k)
                if (decoded(a[k], b[k])) {
                    const auto it = point_of.find(std::lround(a[k] / b[k]));
                    if (it == point_of.end())
                        throw Error("TriskWallClosure: wall value beyond the ghost layers (internal error)");
                    closed[k].terms.push_back(SiteTerm{b[k], SiteRead{1, it->second}, {}});
                }
        }
        for (std::size_t k = 0; k < sites.size(); ++k)
            if (!closed[k].terms.empty()) parts[k].push_back(std::move(closed[k]));
        if (any_open_) add_open_parts(sites, parts);
        for (std::size_t k = 0; k < sites.size(); ++k) {
            if (parts[k].empty()) continue;
            DataSite site;
            site.index = sites[k];
            site.parts = std::move(parts[k]);
            spec->sites.push_back(std::move(site));
        }
        return spec;
    }

    // The PV flux of the open edges: each sends -q_w F_out / 2 into the
    // vorticity of its two end vertices (q_w the mean of the ends, of q_in
    // where the flux enters), which the tendency reads through the boundary
    // vertex of each datum (probed: the vertices' numbers, then ones).
    void add_open_parts(const std::vector<int>& sites, std::vector<std::vector<SitePart>>& parts) const
    {
        DM dt0 = t0_->dm(), dt1 = t1_->dm();
        const std::vector<Real> vid = local_ids(dt0), fid = local_ids(dt1);
        const auto respond = [&](bool ids) {
            Form p = t0_->zeros();
            PetscInt lo = 0, hi = 0;
            DECLIB_PETSC(VecGetOwnershipRange(p.global_vec(), &lo, &hi));
            PetscScalar* a;
            DECLIB_PETSC(VecGetArray(p.global_vec(), &a));
            for (PetscInt i = lo; i < hi; ++i) a[i - lo] = ids ? static_cast<Real>(i + 1) : Real(1);
            DECLIB_PETSC(VecRestoreArray(p.global_vec(), &a));
            Form ub = bs1_->zeros();
            add_vertex_values(p, ub);
            Form y = s1_->zeros();
            y.set_boundary_values(ub);
            std::vector<Real> out(sites.size());
            const PetscScalar* r;
            Vec loc = y.local_vec();
            DECLIB_PETSC(VecGetArrayRead(loc, &r));
            for (std::size_t k = 0; k < sites.size(); ++k) out[k] = PetscRealPart(r[sites[k]]);
            DECLIB_PETSC(VecRestoreArrayRead(loc, &r));
            return out;
        };
        const std::vector<Real> a = respond(true), b = respond(false);
        // The open edges this rank sees (owned and one layer of ghosts), once each.
        const TriskGrid g(*s1_, false, "TriskWallClosure");
        const OpenFaces faces(g, open_, "TriskWallClosure");
        const auto t1lay = stag::detail::local_layout(dt1);
        const auto t0lay = stag::detail::local_layout(dt0);
        const auto t1slots = stag::detail::slots_of(dt1, 2);
        const auto t0slots = stag::detail::slots_of(dt0, 2);
        const int vslot = t0slots.s[stag::detail::stratum_index(0u, 2)][0];
        PetscInt gx = 0, gy = 0, gz = 0, gm = 0, gn = 0, gp = 0;
        DECLIB_PETSC(DMStagGetGhostCorners(dt0, &gx, &gy, &gz, &gm, &gn, &gp));
        PetscBool last[3] = {PETSC_FALSE, PETSC_FALSE, PETSC_FALSE};
        DECLIB_PETSC(DMStagGetIsLastRank(dt0, &last[0], &last[1], &last[2]));
        const PetscInt top[2] = {gx + gm + (last[0] && !periodic_[0] ? 1 : 0), gy + gn + (last[1] && !periodic_[1] ? 1 : 0)};
        const auto local = [&](int i, int j) { return i >= gx && i < top[0] && j >= gy && j < top[1]; };
        struct Open {
            int flux, outward;
            std::array<int, 2> ends;
            std::array<long, 2> end_ids;
        };
        std::map<long, Open> edges;
        for (unsigned A = 1; A <= 2; ++A) {
            const int tslot = t1slots.s[stag::detail::stratum_index(A, 2)][0];
            for (int j = static_cast<int>(gy); j < top[1]; ++j)
                for (int i = static_cast<int>(gx); i < top[0]; ++i) {
                    // Domain edges only along the bounded axes.
                    if (!periodic_[0] && (i < 0 || i > N_[0] - (A == 1u ? 1 : 0))) continue;
                    if (!periodic_[1] && (j < 0 || j > N_[1] - (A == 2u ? 1 : 0))) continue;
                    const Cell e{A, i, j};
                    if (!g.wall_edge(e) || !faces.edge(g, e)) continue;
                    const auto ends = edge_vertices(e);
                    if (!local(ends[0].i, ends[0].j) || !local(ends[1].i, ends[1].j)) continue;
                    Open o{};
                    o.flux = t1lay.index(i, j, 0, tslot);
                    const auto cells = edge_cells(e);
                    const Cell& c = g.present(cells[0]) ? cells[0] : cells[1];
                    o.outward = primal_incidence(c, e);
                    for (int k = 0; k < 2; ++k) {
                        const auto ku = static_cast<std::size_t>(k);
                        o.ends[ku] = t0lay.index(ends[ku].i, ends[ku].j, 0, vslot);
                        o.end_ids[ku] = std::lround(vid[static_cast<std::size_t>(o.ends[ku])]);
                    }
                    edges.emplace(std::lround(fid[static_cast<std::size_t>(o.flux)]), o);
                }
        }
        for (std::size_t k = 0; k < sites.size(); ++k) {
            if (!decoded(a[k], b[k])) continue;
            const long v = std::lround(a[k] / b[k]);
            for (const auto& [id, o] : edges) {
                if (o.end_ids[0] != v && o.end_ids[1] != v) continue;
                SitePart part;
                part.cond.push_back(SiteTerm{static_cast<Real>(o.outward), SiteRead{3, o.flux}, {}});
                for (int end : o.ends) {
                    const Real coef = b[k] * Real(-0.25) * o.outward;
                    part.terms.push_back(SiteTerm{coef, SiteRead{3, o.flux}, SiteRead{2, end}});
                    part.alt.push_back(SiteTerm{coef, SiteRead{3, o.flux}, SiteRead{4, end}});
                }
                parts[k].push_back(std::move(part));
            }
        }
    }

private:
    struct Wall {
        int edge = 0;  // wall-crossing edge, straight 1-form local index
        int point = 0; // wall-edge midpoint, straight 0-form local index
        Real sign = 0;
        int inner = 0;      // the cell inside (straight 0-form local index)
        int bi = 0, bj = 0; // the midpoint's cell
        bool open = false;
        int flux = 0;                // open: the flux, twisted 1-form local index
        int outward = 0;             // open: the sign of the outward flux
        std::array<int, 2> ends{};   // open: the end vertices, twisted 0-form local indices
        Real length = 0;             // open: the length of the primal edge
    };

    // Writes the values of a straight 0-form at wall-edge midpoints into its
    // natural data: every wall, or (`open_only`) the open ones.
    void write_walls(Form& f, const std::vector<Real>& v, bool open_only) const
    {
        Vec loc = f.local_vec();
        PetscScalar* a;
        DECLIB_PETSC(VecGetArray(loc, &a));
        for (std::size_t k = 0; k < walls_.size(); ++k)
            if (!open_only || walls_[k].open) a[walls_[k].point] = v[k];
        DECLIB_PETSC(VecRestoreArray(loc, &a));
        FormBoundaryWriter::mark(f);
    }

    // A colour per midpoint such that two midpoints at most one cell apart differ.
    [[nodiscard]] int colour(const Wall& w) const
    {
        const auto c = [&](int i, int a) {
            if (periodic_[a] && i == N_[a] - 1 && N_[a] % 3 == 1) return 3;
            return ((i % 3) + 3) % 3;
        };
        return c(w.bi, 0) + 4 * c(w.bj, 1);
    }

    SpacePtr s1_, s0_, t0_, t1_, bs1_;
    std::array<int, 2> N_{};
    std::array<bool, 2> periodic_{};
    std::vector<BoundaryRegion> open_;
    OpPtr d0_;
    std::shared_ptr<const BoundaryExteriorDerivative> dbd_;
    std::vector<Wall> walls_;
    bool any_open_ = false;
    std::optional<Form> inc_;
};

} // namespace detail

// ------------------------------------------------------------------ MassFluxRatio

MassFluxRatio::MassFluxRatio(std::shared_ptr<const detail::MassFluxRatioNodes> nodes, const Form& h, const Form& F)
    : nodes_(std::move(nodes)), cache_(std::make_shared<const detail::MassFluxRatioCache>(nodes_, h, F)), h_(&h), F_(&F)
{
}

MassFluxRatio::~MassFluxRatio() = default;

std::shared_ptr<const MassFluxRatio> MassFluxRatio::create(const Form& h, const Form& F,
                                                           const MassFluxRatioOptions& options)
{
    const std::string who = "MassFluxRatio";
    detail::require_form(h, FormType{2, Orientation::Twisted, Bundle::scalar()}, who, "mass");
    detail::require_form(F, FormType{1, Orientation::Twisted, Bundle::scalar()}, who, "flux");
    if (&h.space().manifold() != &F.space().manifold())
        throw TypeError(who + ": the mass and the flux live on different grids");
    auto nodes = std::make_shared<const detail::MassFluxRatioNodes>(
        std::make_shared<const detail::MassFluxRatioCore>(h.space(), options));
    return std::shared_ptr<const MassFluxRatio>(new MassFluxRatio(std::move(nodes), h, F));
}

const SpacePtr& MassFluxRatio::domain() const noexcept { return nodes_->core->t1(); }
const SpacePtr& MassFluxRatio::range() const noexcept { return nodes_->core->t1(); }
const MassFluxRatioOptions& MassFluxRatio::options() const noexcept { return nodes_->core->options(); }
PetscObjectState MassFluxRatio::cache_key() const { return h_->state() + F_->state(); }

void MassFluxRatio::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    DECLIB_PETSC(VecPointwiseMult(y.global_vec(), x.global_vec(), cache_->get(false).global_vec()));
}

void MassFluxRatio::apply_transpose(const Form& y, Form& x) const { apply(y, x); }

void MassFluxRatio::ratio(Form& r) const
{
    if (!r.space().same_type_as(*nodes_->core->t1()))
        throw TypeError(name() + ": the ratio is a " + to_string(nodes_->core->t1()->type()) + ", got a " +
                        to_string(r.type()));
    DECLIB_PETSC(VecCopy(cache_->get(false).global_vec(), r.global_vec()));
}

Mat MassFluxRatio::assemble(MatType type) const
{
    Vec rt = cache_->get(false).global_vec();
    PetscInt lo, hi;
    DECLIB_PETSC(VecGetOwnershipRange(rt, &lo, &hi));
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    const PetscScalar* a;
    DECLIB_PETSC(VecGetArrayRead(rt, &a));
    for (PetscInt i = lo; i < hi; ++i) {
        ri.push_back(i);
        ci.push_back(i);
        v.push_back(a[i - lo]);
    }
    DECLIB_PETSC(VecRestoreArrayRead(rt, &a));
    return detail::assemble_coo_global(nodes_->core->t1()->dm(), nodes_->core->t1()->dm(), ri, ci, v, type);
}

OpPtr MassFluxRatio::pairing_adjoint() const
{
    return std::make_shared<const detail::StraightRatio>(nodes_->core->s1(), cache_);
}

namespace {

// Whether the fixed form G of a mass derivative is a straight 1-form.
bool straight_form(const MassFluxRatio& R, const detail::MassFluxRatioCore& C, const Form& G)
{
    const bool straight = G.space().same_type_as(*C.s1());
    if (!straight && !G.space().same_type_as(*C.t1()))
        throw TypeError(R.name() + ": the fixed form is a " + to_string(G.type()) + ", expected a " +
                        to_string(C.t1()->type()) + " or a " + to_string(C.s1()->type()));
    return straight;
}

} // namespace

OpPtr MassFluxRatio::mass_derivative(const Form& G) const
{
    return nodes_->mass_derivative(*h_, *F_, G, straight_form(*this, *nodes_->core, G), false);
}

OpPtr MassFluxRatio::exact_mass_derivative(const Form& G) const
{
    return nodes_->mass_derivative(*h_, *F_, G, straight_form(*this, *nodes_->core, G), true);
}

bool MassFluxRatio::lower(ir::NodeBuilder& b) const
{
    if (b.inputs() != 1) return false;
    int h = -1, F = -1;
    if (!nodes_->core->trivial()) {
        // Held by reference, as the operator holds them.
        const auto held = [&](const Form* f, const char* what) {
            return b.program().add_held_form(std::shared_ptr<const Form>(std::shared_ptr<const Form>(), f), what);
        };
        h = held(h_, "mass-flux-ratio mass");
        F = held(F_, "mass-flux-ratio flux");
    }
    nodes_->core->lower(b, h, h, F, b.input(0));
    return true;
}

NaryPtr MassFluxRatio::node(const SpacePtr& fluxes, const MassFluxRatioOptions& options, MassFluxRatioPart part)
{
    if (!fluxes) throw Error("MassFluxRatio::node: null space");
    auto nodes = std::make_shared<const detail::MassFluxRatioNodes>(std::make_shared<const detail::MassFluxRatioCore>(
        *fluxes->manifold().space(2, Orientation::Twisted), options));
    return std::make_shared<const detail::MassFluxRatioNode>(std::move(nodes), part == MassFluxRatioPart::Gradient);
}

// ------------------------------------------------------------------ wall closure

TriskWallClosure::TriskWallClosure(std::shared_ptr<const detail::TriskWallClosureCore> core) : core_(std::move(core)) {}
TriskWallClosure::~TriskWallClosure() = default;

std::shared_ptr<const TriskWallClosure> TriskWallClosure::create(SpacePtr velocity, const OpPtr& star,
                                                                 std::vector<BoundaryRegion> open)
{
    if (!velocity) throw Error("TriskWallClosure: null space");
    if (star && !star->is_diagonal())
        throw TypeError("TriskWallClosure: the no-flux condition needs a diagonal Hodge star (a non-diagonal "
                        "star couples the wall flux to interior velocities)");
    auto core = std::make_shared<const detail::TriskWallClosureCore>(std::move(velocity), std::move(open));
    return std::shared_ptr<const TriskWallClosure>(new TriskWallClosure(std::move(core)));
}

const SpacePtr& TriskWallClosure::velocity_space() const noexcept { return core_->s1(); }
const SpacePtr& TriskWallClosure::bernoulli_space() const noexcept { return core_->s0(); }
const SpacePtr& TriskWallClosure::wall_circulation_space() const noexcept { return core_->bs1(); }
const std::vector<BoundaryRegion>& TriskWallClosure::open() const noexcept { return core_->open(); }

namespace {

void require_closure_form(const Form& f, const SpacePtr& V, const char* what)
{
    if (!f.space().same_type_as(*V))
        throw TypeError(std::string("TriskWallClosure: ") + what + " is a " + to_string(f.type()) + ", expected a " +
                        to_string(V->type()));
}

} // namespace

void TriskWallClosure::set_wall_bernoulli(const Form& QF, Form& B) const
{
    require_closure_form(QF, core_->s1(), "Q F");
    require_closure_form(B, core_->s0(), "B");
    core_->set_wall_bernoulli(QF, B);
}

void TriskWallClosure::set_radiation_bernoulli(const Form& F, Real gravity, Real depth, Form& B) const
{
    require_closure_form(F, core_->t1(), "the flux");
    require_closure_form(B, core_->s0(), "B");
    if (!(gravity > 0) || !(depth > 0))
        throw TypeError("TriskWallClosure: the radiation condition needs a positive gravity and external depth");
    core_->set_radiation_bernoulli(F, gravity, depth, B);
}

void TriskWallClosure::wall_circulation_tendency(const Form& B, Form& ub_t) const
{
    require_closure_form(B, core_->s0(), "B");
    if (!ub_t.space().same_type_as(*core_->bs1()))
        throw TypeError("TriskWallClosure: the tendency is a " + to_string(ub_t.type()) +
                        ", expected a form of the velocity's boundary space");
    core_->wall_circulation_tendency(B, ub_t);
}

Form TriskWallClosure::wall_circulation_tendency(const Form& B) const
{
    Form out = core_->bs1()->zeros();
    wall_circulation_tendency(B, out);
    return out;
}

void TriskWallClosure::wall_circulation_tendency(const Form& B, const Form& q, const Form& F, const Form& q_in,
                                                 Form& ub_t) const
{
    require_closure_form(q, core_->t0(), "q");
    require_closure_form(q_in, core_->t0(), "the inflow q");
    require_closure_form(F, core_->t1(), "the flux");
    wall_circulation_tendency(B, ub_t);
    core_->add_open_circulation(q, F, q_in, ub_t);
}

NaryPtr TriskWallClosure::wall_bernoulli_node() const { return detail::data_site_node(core_->bernoulli_spec()); }

NaryPtr TriskWallClosure::radiation_bernoulli_node(Real gravity, Real depth) const
{
    if (!(gravity > 0) || !(depth > 0))
        throw TypeError("TriskWallClosure::radiation_bernoulli_node: needs a positive gravity and external depth");
    return detail::data_site_node(core_->radiation_spec(gravity, depth));
}

NaryPtr TriskWallClosure::circulation_tendency_node() const
{
    return detail::data_site_node(core_->tendency_spec());
}

Form TriskWallClosure::wall_circulation_tendency(const Form& B, const Form& q, const Form& F, const Form& q_in) const
{
    Form out = core_->bs1()->zeros();
    wall_circulation_tendency(B, q, F, q_in, out);
    return out;
}

} // namespace declib
