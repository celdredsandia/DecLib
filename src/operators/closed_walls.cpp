// Walls that nothing passes: the continuation of forms beyond them, as stencil statements on the exterior values.
#include "declib/operators/closed_walls.hpp"

#include <algorithm>
#include <optional>
#include <utility>

#include <petscdmstag.h>

#include "declib/core/error.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "declib/topology/topology.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "operators/exterior_channel.hpp"
#include "operators/own_statements.hpp"
#include "stag/moments.hpp"

namespace declib {

namespace {

using stag::AxisGrid;
using Table = std::vector<Scalar>;

std::array<AxisGrid, 3> grids_of(const DiscreteManifold& M)
{
    auto grids = stag::axis_grids(M.geometry());
    if (!grids) grids = stag::reference_axis_grids(M.geometry());
    if (!grids) throw TypeError("ClosedWalls: needs a rectilinear or structured mapped geometry");
    return *grids;
}

// The cells that continue a form.
constexpr int points = 3;

// The cells of a stratum along one axis.
enum class Kind {
    Cut,   // dual cells that extend along it: one is cut by each wall
    Plane, // primal cells that do not: one lies in each wall
    Whole  // primal cells that extend along it, dual ones that do not: all inside or outside
};

Kind kind_of(const FormSpace& V, unsigned stratum, int axis)
{
    const bool bit = (stratum >> axis) & 1u;
    if (V.cells().complex == Complex::Dual) return bit ? Kind::Whole : Kind::Cut;
    return bit ? Kind::Whole : Kind::Plane;
}

// The values of the input, with exterior values, continued beyond the closed walls across one axis.
class ContinuedAcross final : public LinearOperator, public detail::InjectsData {
public:
    bool injects_data() const override { return true; }
    ContinuedAcross(SpacePtr space, std::array<AxisGrid, 3> grids, int axis, std::shared_ptr<const Form> closed,
                    std::shared_ptr<const Form> volumes)
        : space_(std::move(space)), grids_(std::move(grids)), nu_(axis), closed_(std::move(closed)),
          volumes_(std::move(volumes))
    {
    }
    const SpacePtr& domain() const noexcept override { return space_; }
    const SpacePtr& range() const noexcept override { return space_; }
    void apply(const Form& x, Form& y) const override { apply_statements(x, y); }
    void apply_transpose(const Form& y, Form& x) const override { apply_statements_transpose(y, x); }
    bool reads_boundary_data() const noexcept override { return true; }
    bool writes_boundary_data() const noexcept override { return true; }
    bool reads_exterior_values() const noexcept override { return true; }
    bool writes_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return "continued across axis " + std::to_string(nu_); }

    bool lower(ir::NodeBuilder& b) const override
    {
        ir::pass_data(b, b.input(0), true, false);
        for (unsigned m = 0; m < (1u << space_->manifold().dimension()); ++m)
            if (b.field(b.output()).strata & (1u << m))
                for (int c = 0; c < space_->type().bundle.rank(); ++c) {
                    b.assign(m, c, b.program().read(b.input(0), m, c));
                    b.assign_exterior(m, c, beyond(b, m, c));
                }
        return true;
    }

private:
    [[nodiscard]] static ir::Offset along(int b, int k)
    {
        ir::Offset o{0, 0, 0};
        o[static_cast<std::size_t>(b)] = k;
        return o;
    }

    // The exterior value at a cell of stratum m.
    ir::Ref beyond(ir::NodeBuilder& b, unsigned m, int c) const
    {
        ir::Program& p = b.program();
        const int x = b.input(0), n = space_->manifold().dimension();
        const int mark = p.add_held_form(closed_, "closed walls");
        const int vol = volumes_ ? p.add_held_form(volumes_, "volumes inside and outside") : -1;
        const AxisGrid& G = grids_[static_cast<std::size_t>(nu_)];
        const int N = G.N, width = space_->manifold().topology().stencil_width();
        const bool dual = space_->cells().complex == Complex::Dual;
        const Kind kind = kind_of(*space_, m, nu_);
        const ir::Ref zero = p.constant(0), half = p.constant(0.5);
        const auto select = [&](ir::Ref condition, ir::Ref a, ir::Ref e) { return p.select(p.subtract(condition, half), a, e); };

        // Whether a wall across another axis cuts the cells here, or the point is beyond one.
        ir::Ref cut = zero, others = zero;
        unsigned bounded = 0;
        for (int d = 0; d < n; ++d) {
            const AxisGrid& D = grids_[static_cast<std::size_t>(d)];
            if (d == nu_ || D.periodic) continue;
            bounded |= 1u << d;
            if (kind_of(*space_, m, d) != Kind::Cut) continue;
            Table t(static_cast<std::size_t>(D.N) + 1, 0);
            t.front() = t.back() = 1;
            cut = p.add(cut, p.table(p.add_table(d, 1, false, t, "cells cut by a wall"), 0, 0));
        }
        if (bounded) others = p.add(cut, p.subtract(p.constant(1), p.guard(p.constant(1), x, m, {0, 0, 0}, bounded)));
        // What a field holds in the cell at an offset along nu: inside, and outside where other walls cut it or it lies
        // beyond them.
        const auto content = [&](int field, int component, const ir::Offset& o) {
            ir::Ref v = p.guard(p.read(field, m, component, o), x, m, o);
            if (bounded) v = p.add(v, select(others, p.read_exterior(field, m, component, o), zero));
            return p.guard(v, x, m, o, ir::guard_ghosted);
        };
        const auto inside = [&](int field, int component, const ir::Offset& o) {
            return p.guard(p.guard(p.read(field, m, component, o), x, m, o), x, m, o, ir::guard_ghosted);
        };
        const auto extent = [&](int j, bool whole, Real& lo, Real& hi) {
            stag::detail::cell_extent(G, j, dual ? kind == Kind::Cut : kind == Kind::Whole, dual, whole, lo, hi);
        };

        ir::Ref v = p.read_exterior(x, m, c);
        for (int side : {0, 1}) {
            const int in = side == 0 ? 1 : -1;
            // The cell at the wall: cut by it, in it or the first inside.
            const int first = side == 0 ? 0 : kind == Kind::Whole ? N - 1 : N;
            Table at(static_cast<std::size_t>(N) + 1, 0);
            (side == 0 ? at.front() : at.back()) = 1;
            const int here = p.add_table(nu_, 1, false, at, side == 0 ? "low wall" : "high wall");
            for (int layer = width; layer >= (kind == Kind::Whole ? 1 : 0); --layer) {
                const int cell = first - in * layer;
                // From cells inward: with `near` the part of the cut cell inside is the first.
                const auto from = [&](bool near) {
                    const int skip = kind == Kind::Cut && !near ? 1 : 0;
                    Real lo[points], hi[points], tlo = 0, thi = 0, w[points];
                    for (int q = 0; q < points; ++q) extent(first + in * (q + skip), !near || q > 0, lo[q], hi[q]);
                    extent(cell, true, tlo, thi);
                    if (near && layer == 0) (side == 0 ? thi : tlo) = side == 0 ? G.origin : G.origin + G.length;
                    if (!stag::detail::moment_weights(points, lo, hi, tlo, thi, 0, w))
                        throw Error("ClosedWalls: no continuation from the cells beside a wall");
                    ir::Ref s = zero;
                    for (int q = 0; q < points; ++q) {
                        const ir::Offset o = along(nu_, in * (layer + q + skip));
                        const bool part = near && q == 0;
                        ir::Ref r = part && kind == Kind::Cut ? inside(x, c, o) : content(x, c, o);
                        if (volumes_) {
                            const ir::Ref size = part ? inside(vol, 0, o) : content(vol, 0, o);
                            r = select(p.multiply(p.constant(1e300), size), p.divide(r, size), zero);
                        } else if (hi[q] > lo[q]) {
                            r = p.divide(r, p.constant(hi[q] - lo[q]));
                        }
                        s = p.add(s, p.multiply(p.constant(w[q]), r));
                    }
                    if (volumes_) {
                        const ir::Ref outer = p.read_exterior(vol, m, 0);
                        s = p.multiply(s, near || layer > 0 ? outer : p.add(outer, p.guard(p.read(vol, m, 0), x, m, {0, 0, 0})));
                    } else if (thi > tlo) {
                        s = p.multiply(s, p.constant(thi - tlo));
                    }
                    // The part inside is a value of the form.
                    if (!near && layer == 0) s = p.subtract(s, p.guard(p.read(x, m, c), x, m, {0, 0, 0}));
                    return s;
                };
                // The exterior values of the cells in the wall are the form's own values, as Form::set_exterior_values() has them.
                ir::Ref value = kind == Kind::Plane && layer == 0 ? content(x, c, {0, 0, 0}) : from(true);
                if (kind == Kind::Cut && bounded) value = select(others, from(false), value);
                value = select(p.read_exterior(mark, m, 0), value, p.read_exterior(x, m, c));
                const int shift = side == 0 ? layer : kind == Kind::Whole ? 1 - layer : -layer;
                v = select(p.table(here, 0, shift), value, v);
            }
        }
        return v;
    }

    SpacePtr space_;
    std::array<AxisGrid, 3> grids_;
    int nu_;
    std::shared_ptr<const Form> closed_, volumes_;
};

// The values of the input and its natural data, without exterior values.
class WithoutExterior final : public LinearOperator {
public:
    explicit WithoutExterior(SpacePtr space) : space_(std::move(space)) {}
    const SpacePtr& domain() const noexcept override { return space_; }
    const SpacePtr& range() const noexcept override { return space_; }
    void apply(const Form& x, Form& y) const override { apply_statements(x, y); }
    void apply_transpose(const Form& y, Form& x) const override { apply_statements_transpose(y, x); }
    Mat assemble(MatType type) const override { return assemble_statements(type); }
    bool reads_boundary_data() const noexcept override { return true; }
    bool writes_boundary_data() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return "without exterior values"; }
    bool lower(ir::NodeBuilder& b) const override
    {
        for (unsigned m = 0; m < (1u << space_->manifold().dimension()); ++m)
            if (b.field(b.output()).strata & (1u << m))
                for (int c = 0; c < space_->type().bundle.rank(); ++c) b.assign(m, c, b.program().read(b.input(0), m, c));
        ir::pass_data(b, b.input(0), true, false);
        return true;
    }

private:
    SpacePtr space_;
};

// ContinuedAcross in a graph. The matrices of approximate Jacobians are products of those of the nodes, which hold no exterior
// values: the approximate derivative holds the values beyond the walls fixed, in the action as in the matrix.
class Continued final : public NaryOperator {
public:
    explicit Continued(OpPtr across)
        : across_(std::move(across)), held_(std::make_shared<const WithoutExterior>(across_->domain()))
    {
    }
    int num_inputs() const noexcept override { return 1; }
    const SpacePtr& input(int) const override { return across_->domain(); }
    const SpacePtr& range() const noexcept override { return across_->range(); }
    void apply(const std::vector<const Form*>& x, Form& y) const override { across_->apply(*x[0], y); }
    bool is_linear_in(int) const noexcept override { return true; }
    bool is_linear() const noexcept override { return true; }
    OpPtr derivative(int, const std::vector<const Form*>&) const override { return across_; }
    OpPtr approximate_derivative(int, const std::vector<const Form*>&) const override { return held_; }
    bool reads_data(int) const noexcept override { return true; }
    bool writes_data() const noexcept override { return true; }
    bool has_data_derivative(int) const noexcept override { return true; }
    bool injects_data(int) const noexcept override { return true; }
    std::string name() const override { return across_->name(); }
    bool lower(ir::NodeBuilder& b) const override { return across_->lower(b); }

private:
    OpPtr across_, held_;
};

} // namespace

ClosedWalls::ClosedWalls(std::shared_ptr<const DiscreteManifold> manifold, Predicate closed)
    : manifold_(std::move(manifold)), closed_(std::move(closed))
{
    if (!manifold_) throw TypeError("ClosedWalls: needs a manifold");
    const auto grids = grids_of(*manifold_);
    for (int a = 0; a < manifold_->dimension(); ++a) {
        if (grids[static_cast<std::size_t>(a)].periodic) continue;
        if (grids[static_cast<std::size_t>(a)].N < points + 1)
            throw TypeError("ClosedWalls: needs " + std::to_string(points + 1) + " cells along each axis with walls");
        axes_.push_back(a);
    }
    if (axes_.empty()) throw TypeError("ClosedWalls: the grid has no walls");
}

std::shared_ptr<const ClosedWalls> ClosedWalls::create(std::shared_ptr<const DiscreteManifold> manifold, Predicate closed)
{
    return std::shared_ptr<const ClosedWalls>(new ClosedWalls(std::move(manifold), std::move(closed)));
}

std::shared_ptr<const Form> ClosedWalls::marks(const SpacePtr& space, int axis) const
{
    if (!space || &space->manifold() != manifold_.get()) throw TypeError("ClosedWalls: needs a space on its own grid");
    if (!std::count(axes_.begin(), axes_.end(), axis)) throw TypeError("ClosedWalls: no walls across axis " + std::to_string(axis));
    const FormType& t = space->type();
    const SpacePtr V = manifold_->space(t.degree, t.orientation);
    auto& kept = marks_[{to_string(V->type()), axis}];
    if (kept) return kept;
    const int n = manifold_->dimension();
    const auto grids = grids_of(*manifold_);
    auto f = std::make_shared<Form>(V->zeros());
    const auto layout = stag::detail::local_layout(V->dm());
    const auto slots = stag::detail::slots_of(V->dm(), n);
    Vec e = f->exterior_vec_mut();
    PetscScalar* a = nullptr;
    DECLIB_PETSC(VecGetArray(e, &a));
    for (unsigned m = 0; m < (1u << n); ++m) {
        const int slot = slots.s[stag::detail::stratum_index(m, n)][0];
        if (slot < 0) continue;
        for (int k = 0; k < layout.gn[2]; ++k)
            for (int j = 0; j < layout.gn[1]; ++j)
                for (int i = 0; i < layout.gn[0]; ++i) {
                    const int at[3] = {layout.g0[0] + i, layout.g0[1] + j, layout.g0[2] + k};
                    std::array<Real, 3> x{0, 0, 0};
                    int side = 0;
                    for (int d = 0; d < n; ++d) {
                        const AxisGrid& G = grids[static_cast<std::size_t>(d)];
                        const bool dual = V->cells().complex == Complex::Dual;
                        const int cell = G.periodic ? ((at[d] % G.N) + G.N) % G.N : at[d];
                        Real lo = 0, hi = 0;
                        stag::detail::cell_extent(G, cell, kind_of(*V, m, d) == (dual ? Kind::Cut : Kind::Whole), dual, true, lo, hi);
                        x[static_cast<std::size_t>(d)] = (lo + hi) / 2;
                        if (G.periodic) continue;
                        x[static_cast<std::size_t>(d)] = std::clamp(x[static_cast<std::size_t>(d)], G.origin, G.origin + G.length);
                        if (d == axis) {
                            side = 2 * at[d] < G.N ? 0 : 1;
                            x[static_cast<std::size_t>(d)] = side == 0 ? G.origin : G.origin + G.length;
                        }
                    }
                    const bool closed = !closed_ || closed_(axis, side, std::span<const Real>(x.data(), static_cast<std::size_t>(n)));
                    a[layout.index(at[0], at[1], at[2], slot)] = closed ? 1 : 0;
                }
    }
    DECLIB_PETSC(VecRestoreArray(e, &a));
    kept = f;
    return kept;
}

ComposedPtr ClosedWalls::continuation(const SpacePtr& space, bool physical) const
{
    const Expr alpha = Expr::argument(space, "alpha");
    return ComposedOperator::create(continued(alpha, physical), {alpha}, "continued beyond closed walls");
}

Expr ClosedWalls::continued(const Expr& alpha, bool physical, Linearization rule) const
{
    const SpacePtr& V = alpha.space();
    if (&V->manifold() != manifold_.get()) throw TypeError("ClosedWalls: needs a form on its own grid");
    const auto grids = grids_of(*manifold_);
    std::shared_ptr<Form> volumes;
    if (physical && V->type().degree == manifold_->dimension() && V->type().orientation == Orientation::Twisted &&
        stag::reference_geometry(manifold_->geometry())) {
        volumes = std::make_shared<Form>(manifold_->space(V->type().degree, Orientation::Twisted)->zeros());
        const FormFunction one = [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; };
        manifold_->geometry().de_rham(one, *volumes);
        volumes->set_exterior_values(one, FieldKind::Components);
    }
    Expr e = alpha;
    for (int a : axes_) {
        e = (*std::make_shared<const Continued>(
            std::make_shared<const ContinuedAcross>(V, grids, a, marks(V, a), volumes)))({e});
        if (rule == Linearization::Approximate) e = e.linearized(rule);
    }
    return e;
}

} // namespace declib
