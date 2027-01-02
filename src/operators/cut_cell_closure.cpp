#include "operators/cut_cell_closure.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <petscdmstag.h>

#include "declib/core/error.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/stencil.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "operators/cut_cell_limits.hpp"
#include "operators/limiter_cells.hpp"
#include "operators/node_helpers.hpp"
#include "operators/own_statements.hpp"
#include "declib/stag/detail/layout.hpp"
#include "stag/moments.hpp"
#include "stag/stencil.hpp"

namespace declib::detail {

namespace {

namespace sm = stencil_math;
using stag::AxisGrid;
using Table = std::vector<Scalar>;
using Offsets = std::array<int, 3>;

std::optional<std::vector<AxisGrid>> grids_of(const Geometry& geometry)
{
    auto axes = stag::axis_grids(geometry);
    if (!axes) axes = stag::reference_axis_grids(geometry);
    if (!axes) return std::nullopt;
    return std::vector<AxisGrid>(axes->begin(), axes->end());
}

// Weights of the value at the wall xw of the averages over [lo, hi], or the point values where these are equal.
std::array<Scalar, 3> at_wall(int count, const Real* lo, const Real* hi, Real xw)
{
    Real w[3] = {0, 0, 0};
    if (!stag::detail::moment_weights(count, lo, hi, xw, xw, 0, w))
        throw Error("no extrapolation to the wall from the cells beside it");
    return {Scalar(w[0]), Scalar(w[1]), Scalar(w[2])};
}

// What the statements read off an axis.
struct Axis {
    bool walls = false;
    // By dual cell (vertex plane), of the density in the part inside of a cell from the contents of whole ones: from the
    // cell, and in a cell cut by a wall across this axis also the next one up or down. And the length of that part.
    Table own, up, down, inside;
    Table cut;                          // 1 at the cells cut by a wall across this axis
    // By primal cell: the density at its centre from the contents of the dual cells before and behind it.
    Table before, behind;
    // At the low and the high wall:
    std::array<Table, 2> here;                    // 1 at the wall
    std::array<std::array<Scalar, 3>, 2> velocity; // of the velocity at the two nearest dual vertices
    std::array<std::array<Scalar, 3>, 2> linear, quadratic; // of the values there inside, from two or three
    std::array<std::array<Scalar, 3>, 2> normal;  // of the exterior values at the dual vertices beyond
    std::array<std::array<Scalar, 3>, 2> half;    // of those extending across: the outer part of the cut cell, two cells
    std::array<std::array<Scalar, 3>, 2> whole;   // of the three cells beyond the cut cell

    Axis(const AxisGrid& G, int width_of_ghosts) : walls(!G.periodic)
    {
        const int N = G.N, cells = walls ? N + 1 : N;
        const auto extent = [&](int j, bool all, Real& lo, Real& hi) { stag::detail::cell_extent(G, j, true, true, all, lo, hi); };
        const auto width = [&](int j) {
            Real lo = 0, hi = 0;
            extent(j, true, lo, hi);
            return hi - lo;
        };
        const auto size = static_cast<std::size_t>(cells);
        up.assign(size, 0);
        down.assign(size, 0);
        cut.assign(size, 0);
        for (int j = 0; j < cells; ++j) {
            Real lo = 0, hi = 0;
            extent(j, false, lo, hi);
            own.push_back(1 / width(j));
            inside.push_back(hi - lo);
        }
        for (int j = 0; j < N; ++j) {
            Real lo[2], hi[2], w[2] = {0.5, 0.5};
            for (int q = 0; q < 2; ++q) extent(j + q, true, lo[q], hi[q]);
            const Real x = G.centre(j);
            if (G.irregular() && !stag::detail::moment_weights(2, lo, hi, x, x, 0, w)) w[0] = w[1] = 0.5;
            before.push_back(w[0] / width(j));
            behind.push_back(w[1] / width(j + 1));
        }
        if (!walls) return;
        for (int side : {0, 1}) {
            const auto s = static_cast<std::size_t>(side);
            const int in = side == 0 ? 1 : -1, wall = side == 0 ? 0 : N, first = side == 0 ? 0 : N - 1;
            const Real xw = side == 0 ? G.origin : G.origin + G.length;
            here[s].assign(size, 0);
            here[s][static_cast<std::size_t>(wall)] = 1;
            cut[static_cast<std::size_t>(wall)] = 1;
            Real x[3], lo[3], hi[3];
            for (int q = 0; q < 3; ++q) x[q] = G.centre(first + in * q);
            velocity[s] = N < 2 ? std::array<Scalar, 3>{1, 0, 0} : at_wall(2, x, x, xw);
            linear[s] = at_wall(2, x, x, xw);
            quadratic[s] = at_wall(3, x, x, xw);
            for (int q = 0; q < 3; ++q) x[q] = G.centre(first - in * (q + 1));
            normal[s] = at_wall(3, x, x, xw);
            // Contents over lengths. The ghost layers of a rank hold one cell less beyond the high wall, whose vertex
            // plane is one of theirs.
            for (int q = 0; q < 3; ++q) extent(wall - in * (q + 1), true, lo[q], hi[q]);
            whole[s] = at_wall(side == 1 && width_of_ghosts < 4 ? 2 : 3, lo, hi, xw);
            for (std::size_t q = 0; q < 3; ++q) whole[s][q] /= hi[q] - lo[q];
            for (int q = 0; q < 3; ++q) extent(wall - in * q, true, lo[q], hi[q]);
            (side == 0 ? hi : lo)[0] = xw;
            half[s] = at_wall(3, lo, hi, xw);
            for (std::size_t q = 0; q < 3; ++q) half[s][q] /= hi[q] - lo[q];
            // The part of a cut cell inside sits about a quarter cell from the centre of the whole cell.
            Real wl = 0, wh = 0, il = 0, ih = 0, nl = 0, nh = 0;
            extent(wall, true, wl, wh);
            extent(wall, false, il, ih);
            extent(wall + in, true, nl, nh);
            const Real centre = (wl + wh) / 2, next = ((il + ih) / 2 - centre) / ((nl + nh) / 2 - centre);
            own[static_cast<std::size_t>(wall)] = (1 - next) / (wh - wl);
            (side == 0 ? up : down)[static_cast<std::size_t>(wall)] = next / (nh - nl);
        }
    }
};

using Axes = std::shared_ptr<const std::vector<Axis>>;

Axes axes_of(const FormSpace& space)
{
    const auto grids = grids_of(space.manifold().geometry());
    if (!grids) throw TypeError("the walls of dual cells need a rectilinear or structured mapped geometry");
    auto axes = std::make_shared<std::vector<Axis>>();
    for (int a = 0; a < space.manifold().dimension(); ++a)
        axes->emplace_back((*grids)[static_cast<std::size_t>(a)], space.manifold().topology().stencil_width());
    return axes;
}

Offsets along(int b, int k)
{
    Offsets o{0, 0, 0};
    o[static_cast<std::size_t>(b)] = k;
    return o;
}

// Statements at the cells of stratum `row` (dual cells extending along the axes that are not in it) in the wall `side`
// across `nu`.
struct Piece {
    Stencil& s;
    const std::vector<Axis>& axes;
    int n;
    unsigned row;
    int nu;
    std::size_t side;

    [[nodiscard]] const Axis& wall() const { return axes[static_cast<std::size_t>(nu)]; }
    [[nodiscard]] unsigned full() const { return (1u << n) - 1u; }
    // The targets parallel to the piece, the qth inside from the wall or beyond it.
    [[nodiscard]] unsigned target() const { return row | (1u << nu); }
    [[nodiscard]] Offsets inside(int q) const { return along(nu, side == 0 ? q : -1 - q); }
    [[nodiscard]] Offsets beyond(int q) const { return along(nu, side == 0 ? -1 - q : q); }
    // The position of nu among the axes of the cell, as a sign, and the incidence of the piece.
    [[nodiscard]] Scalar sign() const
    {
        return std::popcount((full() ^ row) & ((1u << nu) - 1u)) % 2 == 0 ? Scalar(1) : Scalar(-1);
    }
    [[nodiscard]] Scalar incidence() const { return side == 0 ? -sign() : sign(); }

    // The value of `at` summed over the cells that give the density in the part inside of a cell at `o`: along each axis
    // of `extents` the cell itself and, where that axis' wall cuts it, the next one inward.
    [[nodiscard]] StencilValue density(const std::function<StencilValue(const Offsets&)>& at, const Offsets& o,
                                       unsigned extents) const
    {
        std::vector<int> cut;
        StencilValue w0 = s.constant(1);
        for (int a = 0; a < n; ++a) {
            if (!((extents >> a) & 1u)) continue;
            if (axes[static_cast<std::size_t>(a)].walls) cut.push_back(a);
            else w0 *= s.table(a, axes[static_cast<std::size_t>(a)].own);
        }
        int terms = 1;
        for (std::size_t j = 0; j < cut.size(); ++j) terms *= 3;
        StencilValue v = s.constant(0);
        for (int t = 0; t < terms; ++t) {
            Offsets p = o;
            StencilValue w = w0;
            int code = t;
            for (int a : cut) {
                const Axis& A = axes[static_cast<std::size_t>(a)];
                const int step = code % 3; // 0 the cell itself, 1 the next one up, 2 the next one down
                code /= 3;
                p[static_cast<std::size_t>(a)] += step == 0 ? 0 : step == 1 ? 1 : -1;
                w *= s.table(a, step == 0 ? A.own : step == 1 ? A.up : A.down);
            }
            v += t == 0 ? w * at(p) : sm::select(w - 1e-300, w * at(p), s.constant(0));
        }
        return v;
    }
};

// base(stratum, component), or zero, plus where input 0 has exterior values the sum over the walls that cut the cells of
// piece(p, component), for each stratum of the range. Without `flagged` always the sum: of pieces that are linear in the exterior
// values, and zero without them. A graph takes the derivative of a linear node at the zero form, where the flag is off.
void at_pieces(Stencil& s, const std::vector<Axis>& axes, const std::function<StencilValue(const Piece&, int)>& piece,
               const std::function<StencilValue(unsigned, int)>& base = {}, bool flagged = true)
{
    const int n = s.dimension();
    const StencilValue zero = s.constant(0);
    for (const unsigned row : s.range_strata())
        for (int c = 0; c < s.range_components(); ++c) {
            StencilValue sum = zero;
            for (int nu = 0; nu < n; ++nu) {
                const Axis& W = axes[static_cast<std::size_t>(nu)];
                if (((row >> nu) & 1u) || !W.walls) continue;
                const auto at = [&](std::size_t side) { return piece(Piece{s, axes, n, row, nu, side}, c); };
                sum += sm::select(s.table(nu, W.here[0]) - 0.5, at(0),
                                  sm::select(s.table(nu, W.here[1]) - 0.5, at(1), zero));
            }
            const StencilValue closure = flagged ? sm::select(s.has_exterior(0) - 0.5, sum, zero) : sum;
            s.assign(row, base ? base(row, c) + closure : closure, c);
        }
}

// The trace of input 0 on a piece from its exterior values.
StencilValue trace_from_outside(const Piece& p, int c)
{
    const unsigned cell = p.target(), extents = p.full() ^ cell;
    StencilValue v = p.s.constant(0);
    for (int q = 0; q < 3; ++q)
        v += p.wall().normal[p.side][static_cast<std::size_t>(q)] *
             p.density([&](const Offsets& o) { return p.s.exterior(0, cell, o, c); }, p.beyond(q), extents);
    for (int a = 0; a < p.n; ++a)
        if ((extents >> a) & 1u) v *= p.s.table(a, p.axes[static_cast<std::size_t>(a)].inside);
    return v;
}

// A linear map of the vector field whose value is computed once for each state of the field: a velocity that stays the
// same over many applications costs a copy.
class KeptVelocity final : public NonlinearOperator {
public:
    explicit KeptVelocity(std::shared_ptr<const ComposedOperator> map) : map_(std::move(map)) {}
    const SpacePtr& domain() const override { return map_->domain(); }
    const SpacePtr& range() const override { return map_->range(); }
    void apply(const Form& X, Form& u) const override
    {
        if (!kept_) kept_.emplace(range()->zeros());
        if (X.state() != seen_) {
            map_->apply(X, *kept_);
            seen_ = X.state();
        }
        DECLIB_PETSC(VecCopy(kept_->global_vec(), u.global_vec()));
    }
    OpPtr jacobian(const Form& X) const override { return map_->jacobian(X); }
    bool has_second_derivative() const noexcept override { return true; }
    void apply_second_derivative(const Form&, const Form&, const Form&, Form& y) const override
    {
        y.fill(0);
        y.clear_data();
    }
    void apply_second_derivative_transpose(const Form&, const Form&, const Form&, Form& z) const override
    {
        z.fill(0);
        z.clear_data();
    }
    using NonlinearOperator::apply;
    using NonlinearOperator::apply_second_derivative;
    using NonlinearOperator::apply_second_derivative_transpose;
    using NonlinearOperator::jacobian;
    bool reads_data() const noexcept override { return map_->reads_data(); }
    bool has_data_derivative() const noexcept override { return map_->has_data_derivative(); }
    std::string name() const override { return map_->name(); }

private:
    std::shared_ptr<const ComposedOperator> map_;
    mutable std::optional<Form> kept_;
    mutable PetscObjectState seen_ = -1;
};

// i_X, by the velocities of `scheme`, on the form of the type of `space` with density 1 on the cells of one stratum: the
// velocities through them. By stratum of `space`.
struct Velocities {
    std::vector<Expr> values;
    std::vector<int> index = std::vector<int>(8, -1);

    Velocities(const Expr& X, const FormSpace& space, const InteriorScheme& scheme)
    {
        const DiscreteManifold& M = space.manifold();
        ExtrusionOptions o; // centered: linear in X
        if (const auto* e = dynamic_cast<const ExtrusionScheme*>(&scheme)) {
            o.velocity_order = e->options().velocity_order;
            o.geometric_carrier = e->options().geometric_carrier && space.type().degree == M.dimension();
        }
        const SpacePtr V = M.space(space.type().degree, space.type().orientation);
        const auto ik = InteriorProduct::create(X.space(), V, ExtrusionScheme::create(o));
        // The cells, inside the domain. Physical ones where the fluxes are those of physical densities.
        const Geometry* reference = stag::reference_geometry(M.geometry());
        const Geometry& flat = reference && !o.geometric_carrier ? *reference : M.geometry();
        Form cells = V->zeros();
        flat.de_rham([](std::span<const Real>, std::span<Scalar> v) { std::fill(v.begin(), v.end(), Scalar(1)); }, cells);
        DECLIB_PETSC(VecAbs(cells.global_vec()));
        for (unsigned m = 0; m < (1u << M.dimension()); ++m) {
            if (std::popcount(m) != M.dimension() - space.type().degree) continue;
            auto unit = std::make_shared<Form>(V->zeros());
            StencilOperator::create({V}, V, [m](Stencil& s) { s.assign(m, s.read(0, m)); }, "cells of one stratum", {},
                                    ComposedOptions{Evaluation::PerNode})
                ->apply({&cells}, *unit);
            index[m] = static_cast<int>(values.size());
            const Expr x = Expr::argument(X.space(), "X");
            const Expr cells_of = Expr::parameter(std::shared_ptr<const Form>(std::move(unit)),
                                                  "cells of stratum " + std::to_string(m));
            values.push_back((*std::make_shared<const KeptVelocity>(ComposedOperator::create(
                (*ik)(x, cells_of), {x}, "velocity through the cells of stratum " + std::to_string(m))))(X));
        }
    }
};

// out where the velocity along the normal, of the input `u` on the parallel targets, leaves the domain, else `in`.
StencilValue by_direction(const Piece& p, int u, const StencilValue& out, const StencilValue& in)
{
    const auto& w = p.wall().velocity[p.side];
    StencilValue leaving = p.s.constant(0);
    for (int q = 0; q < 2; ++q)
        if (w[static_cast<std::size_t>(q)] != Scalar(0))
            leaving += (p.incidence() * w[static_cast<std::size_t>(q)]) * p.s.read(u, p.target(), p.inside(q));
    return sm::select(-leaving, in, out);
}

// (alpha, its traces from outside by axis with walls, the velocities through the cells of d alpha) -> d alpha with the
// traces.
class TracedDerivative final : public NaryOperator {
public:
    TracedDerivative(SpacePtr alpha, SpacePtr range, Axes axes, const Velocities& u)
        : in_{std::move(alpha)}, range_(std::move(range)), axes_(std::move(axes)), index_(u.index),
          rows_(exterior_derivative_stencil(range_->manifold().dimension(), in_[0]->cells().complex, in_[0]->type().degree,
                                            in_[0]->type().bundle.rank()))
    {
        for (const Axis& a : *axes_) {
            outside_.push_back(a.walls ? static_cast<int>(in_.size()) : -1);
            if (a.walls) in_.push_back(range_);
        }
        velocity_ = static_cast<int>(in_.size());
        for (const Expr& v : u.values) in_.push_back(v.space());
    }
    int num_inputs() const noexcept override { return static_cast<int>(in_.size()); }
    const SpacePtr& input(int s) const override { return in_[static_cast<std::size_t>(s)]; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        run(OwnStatements::Part::Value, 0, x, y);
    }
    // Linear in alpha and the traces together, so in neither for a fixed other one, and constant in the velocities on
    // each branch.
    bool has_second_derivative(int, int) const noexcept override { return true; }
    void apply_second_derivative(int, int, const std::vector<const Form*>&, const Form&, const Form&, Form& y) const override
    {
        y.fill(0);
        y.clear_data();
    }
    void apply_second_derivative_transpose(int, int, const std::vector<const Form*>&, const Form&, const Form&,
                                           Form& z) const override
    {
        z.fill(0);
        z.clear_data();
    }
    bool has_exact_derivative(int s) const noexcept override { return s < velocity_; }
    bool has_piecewise_derivative(int) const noexcept override { return true; }
    bool has_approximate_derivative(int) const noexcept override { return true; }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override;
    OpPtr piecewise_derivative(int s, const std::vector<const Form*>& x) const override { return derivative(s, x); }
    bool reads_data(int s) const noexcept override { return s == 0; }
    bool writes_data() const noexcept override { return true; }
    bool has_data_derivative(int) const noexcept override { return true; }
    std::string name() const override { return "d with traces in the walls"; }
    bool lower(ir::NodeBuilder& b) const override
    {
        const int n = range_->manifold().dimension();
        std::array<unsigned, 8> stratum{};
        for (unsigned m = 0; m < (1u << n); ++m) stratum[static_cast<std::size_t>(stag::detail::stratum_index(m, n))] = m;
        const auto offset = [](const StencilTerm& t) { return Offsets{t.off[0], t.off[1], t.off[2]}; };
        const auto row_of = [&](unsigned m) -> const StencilRow& {
            return *std::find_if(rows_.rows.begin(), rows_.rows.end(), [m](const StencilRow& r) { return r.dst_axes == m; });
        };
        const std::vector<std::shared_ptr<const Form>> none;
        Stencil s(b, none);
        at_pieces(s, *axes_, [&](const Piece& p, int c) {
            StencilValue leaving = s.constant(0);
            for (int q = 0; q < 3; ++q)
                leaving += p.wall().quadratic[p.side][static_cast<std::size_t>(q)] * s.read(0, p.target(), p.inside(q), c);
            return p.incidence() * by_direction(p, velocity_ + index_[p.row], leaving, s.constant(0)) +
                   by_direction(p, velocity_ + index_[p.row], s.constant(0),
                                s.read(outside_[static_cast<std::size_t>(p.nu)], p.row, {0, 0, 0}, c));
        }, [&](unsigned m, int c) {
            StencilValue v = s.constant(0);
            for (const auto& t : row_of(m).terms) v += t.coef * s.read(0, stratum[static_cast<std::size_t>(t.src)], offset(t), c, Beyond::NaturalData);
            return v;
        });
        // Outside, d of the exterior values (of the cut cells too) less the traces; zero where the ghosted box does not hold a cell it reads.
        ir::Program& p = b.program();
        const int x = b.input(0);
        b.keep_exterior_with(x);
        for (const auto& row : rows_.rows)
            for (int c = 0; c < rows_.ncomp; ++c) {
                ir::Ref v = p.constant(0);
                const auto at = [&](const StencilTerm& t) { return ir::Offset{t.off[0], t.off[1], t.off[2]}; };
                for (const auto& t : row.terms)
                    v = p.add(v, p.multiply(p.constant(t.coef),
                                            p.read_exterior(x, stratum[static_cast<std::size_t>(t.src)], c, at(t))));
                for (const auto& t : row.terms)
                    v = p.guard(v, x, stratum[static_cast<std::size_t>(t.src)], at(t), ir::guard_ghosted);
                for (int s : outside_)
                    if (s >= 0) {
                        const int out = b.input(s);
                        v = p.subtract(v, p.guard(p.read(out, row.dst_axes, c), out, row.dst_axes, {0, 0, 0}));
                    }
                b.assign_exterior(row.dst_axes, c, p.multiply(p.exterior_flag(x), v));
            }
        return true;
    }

private:
    friend class TracedDerivativeAt;
    void run(OwnStatements::Part part, int s, const std::vector<const Form*>& x, Form& y) const
    {
        own_.run([this] { return own_node(*this); }, part, s, s < velocity_ ? Linearization::Exact : Linearization::Piecewise, x, y);
    }
    std::vector<SpacePtr> in_;
    SpacePtr range_;
    Axes axes_;
    std::vector<int> index_, outside_; // the inputs: of the velocities (from velocity_ on), of the traces by axis
    int velocity_ = 0;
    StencilOp rows_;
    mutable OwnStatements own_;
};

// Its derivative in alpha or in the traces.
class TracedDerivativeAt final : public LinearOperator {
public:
    TracedDerivativeAt(std::shared_ptr<const TracedDerivative> op, int s, std::vector<const Form*> x)
        : op_(std::move(op)), s_(s), x_(std::move(x))
    {
    }
    const SpacePtr& domain() const noexcept override { return op_->input(s_); }
    const SpacePtr& range() const noexcept override { return op_->range(); }
    void apply(const Form& v, Form& y) const override { run(OwnStatements::Part::Tangent, v, y); }
    void apply_transpose(const Form& w, Form& z) const override
    {
        if (s_ != 0) z.clear_data();
        run(OwnStatements::Part::Adjoint, w, z);
    }
    Mat assemble(MatType type) const override
    {
        if (s_ != 0) return ZeroMap(domain(), range()).assemble(type);
        return op_->own_.assemble([this] { return own_node(*op_); }, s_, Linearization::Exact, x_, type);
    }
    bool reads_exterior_values() const noexcept override { return s_ == 0; }
    bool writes_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return "derivative of " + op_->name(); }

private:
    void run(OwnStatements::Part part, const Form& v, Form& y) const
    {
        std::vector<const Form*> x = x_;
        x.push_back(&v);
        op_->run(part, s_, x, y);
    }
    std::shared_ptr<const TracedDerivative> op_;
    int s_;
    std::vector<const Form*> x_;
};

OpPtr TracedDerivative::derivative(int s, const std::vector<const Form*>& x) const
{
    // The velocities pick a side by their sign.
    if (s >= velocity_) return std::make_shared<const ZeroMap>(input(s), range_);
    return std::make_shared<const TracedDerivativeAt>(std::static_pointer_cast<const TracedDerivative>(shared_from_this()), s,
                                                      x);
}

} // namespace

bool has_cut_cell_closure(const FormSpace& space)
{
    const DiscreteManifold& M = space.manifold();
    return has_cut_cells(space) && M.topology().stencil_width() >= 3 && grids_of(M.geometry());
}

Expr cut_cell_fluxes(const Expr& X, const Expr& alpha, const Expr& t, const InteriorScheme& scheme, const ClosedWalls* closed)
{
    const FormSpace& V = *alpha.space();
    const int n = V.manifold().dimension();
    const Axes axes = axes_of(V);
    const Velocities u(X, V, scheme);
    const auto* e = dynamic_cast<const ExtrusionScheme*>(&scheme);
    // At least linear across the half cell, or the divergence there is inconsistent.
    const bool linear = e && e->options().reconstruction == Reconstruction::Upwind;
    // Densities per physical volume of the values outside, on a mapped geometry.
    const bool physical = e && e->options().geometric_carrier && V.type().degree == n && stag::reference_geometry(V.manifold().geometry());
    std::vector<std::shared_ptr<const Form>> coefficients;
    if (physical) coefficients.push_back(exterior_reference_volumes(V.manifold().space(n, Orientation::Twisted)));
    // By axis, the coefficient that marks its closed walls.
    std::array<int, 3> marks{-1, -1, -1};
    const bool densities = V.type().degree == n;
    if (closed)
        for (int a : closed->axes()) {
            marks[static_cast<std::size_t>(a)] = static_cast<int>(coefficients.size());
            coefficients.push_back(closed->marks(alpha.space(), a));
        }
    const auto statements = [axes, index = u.index, linear, physical, marks, densities](Stencil& s) {
        at_pieces(s, *axes, [&](const Piece& p, int c) {
            const Axis& W = p.wall();
            const unsigned tau = p.target();
            const auto velocity = [&](unsigned stratum) { return 2 + index[stratum]; };
            StencilValue leaving = s.constant(0), entering = s.constant(0);
            const auto& out = (linear ? W.linear : W.quadratic)[p.side];
            for (int q = 0; q < 3; ++q)
                if (out[static_cast<std::size_t>(q)] != Scalar(0))
                    leaving += out[static_cast<std::size_t>(q)] * s.read(1, tau, p.inside(q), c);
            // Over the directions b that tau does not extend along: the velocity through the cells T + b times their
            // density at the wall.
            for (int b = 0; b < p.n; ++b) {
                if (!((tau >> b) & 1u)) continue;
                const unsigned cell = tau ^ (1u << b);
                const auto content = [&](const Offsets& o) {
                    const StencilValue v = s.exterior(0, cell, o, c);
                    return physical ? v * s.coefficient_exterior(0, cell, o) : v;
                };
                const unsigned across = (p.full() ^ tau); // the axes of tau
                StencilValue a = s.constant(0);
                if (b == p.nu) {
                    const int away = p.side == 0 ? -1 : 1;
                    StencilValue straight = s.constant(0), corner = s.constant(0), cut = s.constant(0);
                    bool corners = false;
                    for (int q = 0; q < 3; ++q) {
                        StencilValue w = s.constant(W.half[p.side][static_cast<std::size_t>(q)]);
                        for (int d = 0; d < p.n; ++d)
                            if ((across >> d) & 1u) w *= s.table(d, p.axes[static_cast<std::size_t>(d)].own);
                        straight += w * content(along(b, away * q));
                        if (W.whole[p.side][static_cast<std::size_t>(q)] != Scalar(0))
                            corner += W.whole[p.side][static_cast<std::size_t>(q)] *
                                      p.density(content, along(b, away * (q + 1)), across);
                    }
                    for (int d = 0; d < p.n; ++d)
                        if (((across >> d) & 1u) && p.axes[static_cast<std::size_t>(d)].walls) {
                            cut += s.table(d, p.axes[static_cast<std::size_t>(d)].cut);
                            corners = true;
                        }
                    // Cut along another axis too, the outer part is no half cell.
                    a = corners ? sm::select(cut - 0.5, corner, straight) : straight;
                } else {
                    const Axis& B = p.axes[static_cast<std::size_t>(b)];
                    for (int q = 0; q < 3; ++q)
                        for (int j = 0; j < 2; ++j) {
                            Offsets o = p.beyond(q);
                            o[static_cast<std::size_t>(b)] += j;
                            a += W.normal[p.side][static_cast<std::size_t>(q)] * s.table(b, j == 0 ? B.before : B.behind) *
                                 p.density(content, o, across);
                        }
                }
                StencilValue through = s.constant(0);
                for (int q = 0; q < 2; ++q)
                    if (W.velocity[p.side][static_cast<std::size_t>(q)] != Scalar(0))
                        through += W.velocity[p.side][static_cast<std::size_t>(q)] * s.read(velocity(cell), tau, p.inside(q));
                entering += through * a;
            }
            const StencilValue through = p.incidence() * by_direction(p, velocity(p.row), leaving, entering);
            const int mark = marks[static_cast<std::size_t>(p.nu)];
            return mark < 0 ? through : sm::select(s.coefficient_exterior(mark, p.row) - 0.5, densities ? s.constant(0) : p.incidence() * leaving, through);
        });
    };
    std::vector<Expr> inputs{alpha, t};
    inputs.insert(inputs.end(), u.values.begin(), u.values.end());
    std::vector<SpacePtr> spaces;
    for (const Expr& x : inputs) spaces.push_back(x.space());
    return (*StencilOperator::create(spaces, alpha.space(), statements, "fluxes through the walls", coefficients))(inputs);
}

Expr derivative_with_traces(const Expr& X, const Expr& alpha, const InteriorScheme& scheme)
{
    const SpacePtr V = alpha.space(), D = V->manifold().space(V->type().degree + 1, V->type().orientation, V->type().bundle);
    const Axes axes = axes_of(*V);
    const Velocities u(X, *D, scheme);
    // Forms of their own: the copies of a cut cell on other ranks hold them too.
    std::vector<Expr> inputs{alpha};
    for (int nu = 0; nu < static_cast<int>(axes->size()); ++nu)
        if ((*axes)[static_cast<std::size_t>(nu)].walls)
            inputs.push_back((*StencilOperator::create({V}, D, [axes, nu](Stencil& s) {
                at_pieces(s, *axes, [&](const Piece& p, int c) {
                    return p.nu == nu ? p.incidence() * trace_from_outside(p, c) : s.constant(0);
                }, {}, false);
            }, "traces from outside"))({alpha}));
    inputs.insert(inputs.end(), u.values.begin(), u.values.end());
    return (*std::make_shared<const TracedDerivative>(V, D, axes, u))(inputs);
}

} // namespace declib::detail
