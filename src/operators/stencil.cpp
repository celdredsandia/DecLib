#include "declib/operators/stencil.hpp"

#include <petscdmstag.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/linear_operator.hpp"
#include "detail/petsc.hpp"
#include "ir/assemble.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "ir/evaluate.hpp"
#include "ir/lower.hpp"
#include "ir/program.hpp"
#include "operators/composed_impl.hpp"
#include "operators/exterior_channel.hpp"
#include "operators/statement_node.hpp"

namespace declib {

// ---------------------------------------------------------------- values

namespace {

ir::Program& program_of(const StencilValue& v)
{
    if (!v.stencil()) throw TypeError("StencilValue: an empty value (made outside a Stencil)");
    return v.stencil()->builder().program();
}

Stencil* owner(const StencilValue& v)
{
    if (!v.stencil()) throw TypeError("StencilValue: an empty value (made outside a Stencil)");
    return v.stencil();
}

Stencil* common(const StencilValue& a, const StencilValue& b)
{
    if (!a.stencil() || !b.stencil()) throw TypeError("StencilValue: an empty value (made outside a Stencil)");
    if (a.stencil() != b.stencil()) throw TypeError("StencilValue: values of two different stencils");
    return a.stencil();
}

template <class F>
StencilValue binary_value(const StencilValue& a, const StencilValue& b, F f)
{
    Stencil* st = common(a, b);
    return st->wrap(f(st->builder().program(), a.ref(), b.ref()));
}

} // namespace

StencilValue StencilValue::operator-() const
{
    return owner(*this)->wrap(program_of(*this).negate(ref_));
}

StencilValue operator+(const StencilValue& a, const StencilValue& b)
{
    return binary_value(a, b, [](ir::Program& p, ir::Ref x, ir::Ref y) { return p.add(x, y); });
}
StencilValue operator-(const StencilValue& a, const StencilValue& b)
{
    return binary_value(a, b, [](ir::Program& p, ir::Ref x, ir::Ref y) { return p.subtract(x, y); });
}
StencilValue operator*(const StencilValue& a, const StencilValue& b)
{
    return binary_value(a, b, [](ir::Program& p, ir::Ref x, ir::Ref y) { return p.multiply(x, y); });
}
StencilValue operator/(const StencilValue& a, const StencilValue& b)
{
    return binary_value(a, b, [](ir::Program& p, ir::Ref x, ir::Ref y) { return p.divide(x, y); });
}
StencilValue operator+(const StencilValue& a, Scalar c) { return a + owner(a)->constant(c); }
StencilValue operator+(Scalar c, const StencilValue& a) { return owner(a)->constant(c) + a; }
StencilValue operator-(const StencilValue& a, Scalar c) { return a - owner(a)->constant(c); }
StencilValue operator-(Scalar c, const StencilValue& a) { return owner(a)->constant(c) - a; }
StencilValue operator*(const StencilValue& a, Scalar c) { return a * owner(a)->constant(c); }
StencilValue operator*(Scalar c, const StencilValue& a) { return owner(a)->constant(c) * a; }
StencilValue operator/(const StencilValue& a, Scalar c) { return a / owner(a)->constant(c); }
StencilValue operator/(Scalar c, const StencilValue& a) { return owner(a)->constant(c) / a; }

namespace stencil_math {

StencilValue function_of(PointwiseFunction f, const StencilValue& a)
{
    return owner(a)->wrap(program_of(a).function(f, a.ref()));
}
StencilValue exp(const StencilValue& a) { return function_of(PointwiseFunction::Exp, a); }
StencilValue log(const StencilValue& a) { return function_of(PointwiseFunction::Log, a); }
StencilValue sqrt(const StencilValue& a) { return function_of(PointwiseFunction::Sqrt, a); }
StencilValue sin(const StencilValue& a) { return function_of(PointwiseFunction::Sin, a); }
StencilValue cos(const StencilValue& a) { return function_of(PointwiseFunction::Cos, a); }
StencilValue tanh(const StencilValue& a) { return function_of(PointwiseFunction::Tanh, a); }
StencilValue abs(const StencilValue& a) { return function_of(PointwiseFunction::Abs, a); }
StencilValue pow(const StencilValue& a, Scalar p) { return owner(a)->wrap(program_of(a).power(a.ref(), p)); }
StencilValue pow(const StencilValue& a, const StencilValue& b)
{
    return binary_value(a, b, [](ir::Program& p, ir::Ref x, ir::Ref y) {
        return p.binary(PointwiseBinary::Power, x, y);
    });
}
StencilValue min(const StencilValue& a, const StencilValue& b)
{
    return binary_value(a, b, [](ir::Program& p, ir::Ref x, ir::Ref y) {
        return p.binary(PointwiseBinary::Min, x, y);
    });
}
StencilValue max(const StencilValue& a, const StencilValue& b)
{
    return binary_value(a, b, [](ir::Program& p, ir::Ref x, ir::Ref y) {
        return p.binary(PointwiseBinary::Max, x, y);
    });
}
StencilValue select(const StencilValue& condition, const StencilValue& a, const StencilValue& b)
{
    Stencil* st = common(a, b);
    (void)common(condition, a);
    return st->wrap(st->builder().program().select(condition.ref(), a.ref(), b.ref()));
}
StencilValue where_defined(const StencilValue& condition, const StencilValue& a)
{
    Stencil* st = common(condition, a);
    return select(condition, a, st->constant(std::numeric_limits<Real>::quiet_NaN()));
}

} // namespace stencil_math

// ---------------------------------------------------------------- the stencil

namespace {

std::vector<unsigned> strata_of(const ir::Field& f)
{
    std::vector<unsigned> v;
    for (unsigned m = 0; m < 8; ++m)
        if (f.strata & (1u << m)) v.push_back(m);
    return v;
}

PetscInt stencil_width(DM dm)
{
    PetscInt w = 0;
    DECLIB_PETSC(DMStagGetStencilWidth(dm, &w));
    return w;
}

} // namespace

namespace {

bool periodic_axis(DM dm, int axis)
{
    DMBoundaryType bt[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
    return bt[axis] == DM_BOUNDARY_PERIODIC;
}

} // namespace

Stencil::Stencil(ir::NodeBuilder& b, const std::vector<std::shared_ptr<const Form>>& coefficients)
    : b_(b), coefficients_(coefficients), coefficient_fields_(coefficients.size(), -1)
{
}

int Stencil::dimension() const { return b_.dimension(); }
int Stencil::num_inputs() const { return b_.inputs(); }

std::vector<unsigned> Stencil::strata(int s) const
{
    if (s < 0 || s >= num_inputs()) throw TypeError("Stencil: no input " + std::to_string(s));
    return strata_of(b_.field(b_.input(s)));
}

std::vector<unsigned> Stencil::range_strata() const { return strata_of(b_.field(b_.output())); }

std::vector<unsigned> Stencil::coefficient_strata(int k) const
{
    return strata_of(b_.field(const_cast<Stencil*>(this)->coefficient_field(k)));
}

int Stencil::components(int s) const
{
    if (s < 0 || s >= num_inputs()) throw TypeError("Stencil: no input " + std::to_string(s));
    return b_.field(b_.input(s)).ncomp;
}

int Stencil::range_components() const { return b_.field(b_.output()).ncomp; }

int Stencil::coefficient_field(int k)
{
    if (k < 0 || k >= num_coefficients()) throw TypeError("Stencil: no coefficient " + std::to_string(k));
    auto& f = coefficient_fields_[static_cast<std::size_t>(k)];
    if (f < 0) f = b_.program().add_held_form(coefficients_[static_cast<std::size_t>(k)], "stencil coefficient " + std::to_string(k));
    return f;
}

namespace {

// field[stratum, component](p + offset), beyond a wall what `beyond` says; or its exterior value there.
ir::Ref checked_read(ir::NodeBuilder& b, int field, unsigned stratum, std::array<int, 3> offset, int component,
                     Beyond beyond, bool exterior, const std::string& what)
{
    const ir::Field& f = b.field(field);
    if (stratum > 7 || !(f.strata & (1u << stratum)))
        throw TypeError("Stencil: " + what + " has no values on stratum " + std::to_string(stratum));
    if (component < 0 || component >= f.ncomp)
        throw TypeError("Stencil: " + what + " has no component " + std::to_string(component));
    const PetscInt w = stencil_width(f.dm);
    for (int a = 0; a < 3; ++a) {
        if (a >= b.dimension() && offset[a] != 0)
            throw TypeError("Stencil: " + what + ": an offset along axis " + std::to_string(a) + " of a " +
                            std::to_string(b.dimension()) + "D grid");
        if (offset[a] > w || offset[a] < -w)
            throw TypeError("Stencil: " + what + ": offset " + std::to_string(offset[a]) + " along axis " +
                            std::to_string(a) + " is beyond the grid's " + std::to_string(w) +
                            " ghost layers (raise the stencil width of the manifold)");
    }
    ir::Program& p = b.program();
    if (exterior) return p.read_exterior(field, stratum, component, offset);
    const ir::Ref r = p.read(field, stratum, component, offset);
    if (beyond == Beyond::NaturalData) return r;
    // At offset zero a vertex is always in the domain; a stratum that extends along an axis has one plane
    // fewer than the vertices there, so the statement of another stratum may read beyond its last plane.
    if (offset == std::array<int, 3>{0, 0, 0} && stratum == 0) return r;
    return p.guard(r, field, stratum, offset);
}

} // namespace

StencilValue Stencil::read(int s, unsigned stratum, std::array<int, 3> offset, int component, Beyond beyond)
{
    if (s < 0 || s >= num_inputs()) throw TypeError("Stencil: no input " + std::to_string(s));
    return wrap(checked_read(b_, b_.input(s), stratum, offset, component, beyond, false, "input " + std::to_string(s)));
}

StencilValue Stencil::coefficient(int k, unsigned stratum, std::array<int, 3> offset, int component, Beyond beyond)
{
    const int f = coefficient_field(k);
    return wrap(checked_read(b_, f, stratum, offset, component, beyond, false, "coefficient " + std::to_string(k)));
}

StencilValue Stencil::exterior(int s, unsigned stratum, std::array<int, 3> offset, int component)
{
    if (s < 0 || s >= num_inputs()) throw TypeError("Stencil: no input " + std::to_string(s));
    return wrap(checked_read(b_, b_.input(s), stratum, offset, component, Beyond::Zero, true,
                             "the exterior values of input " + std::to_string(s)));
}

StencilValue Stencil::coefficient_exterior(int k, unsigned stratum, std::array<int, 3> offset, int component)
{
    const int f = coefficient_field(k);
    return wrap(checked_read(b_, f, stratum, offset, component, Beyond::Zero, true,
                             "the exterior values of coefficient " + std::to_string(k)));
}

StencilValue Stencil::has_exterior(int s)
{
    if (s < 0 || s >= num_inputs()) throw TypeError("Stencil: no input " + std::to_string(s));
    return wrap(b_.program().exterior_flag(b_.input(s)));
}

StencilValue Stencil::constant(Scalar c) { return wrap(b_.program().constant(c)); }

StencilValue Stencil::table(int axis, const std::vector<Scalar>& values, int shift)
{
    if (axis < 0 || axis >= dimension()) throw TypeError("Stencil: table: no axis " + std::to_string(axis));
    const DM dm = b_.field(b_.output()).dm;
    PetscInt N[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
    const bool periodic = periodic_axis(dm, axis);
    const auto n = static_cast<std::size_t>(N[axis]);
    if (values.size() != n && (periodic || values.size() != n + 1))
        throw TypeError("Stencil: table: " + std::to_string(values.size()) + " entries for the " + std::to_string(n) +
                        " elements along axis " + std::to_string(axis) + (periodic ? "" : " (or one more)"));
    ir::Program& p = b_.program();
    return wrap(p.table(p.add_table(axis, 1, periodic, values, "stencil table"), 0, shift));
}

std::vector<StencilValue> Stencil::combine(const std::vector<std::vector<Scalar>>& M,
                                           const std::vector<StencilValue>& v)
{
    std::vector<ir::Ref> x;
    for (const auto& a : v) {
        check(a, "combine");
        x.push_back(a.ref());
    }
    std::vector<Scalar> entries;
    for (const auto& row : M) {
        if (row.size() != v.size())
            throw TypeError("Stencil: combine: a row of " + std::to_string(row.size()) + " coefficients for " +
                            std::to_string(v.size()) + " values");
        entries.insert(entries.end(), row.begin(), row.end());
    }
    std::vector<StencilValue> y;
    if (M.empty()) return y;
    if (v.empty()) {
        for (std::size_t r = 0; r < M.size(); ++r) y.push_back(constant(0));
        return y;
    }
    ir::Program& p = b_.program();
    const int m = p.add_matrix(static_cast<int>(M.size()), static_cast<int>(v.size()), std::move(entries),
                               "stencil combinations");
    const ir::Ref pack = p.pack(x);
    for (std::size_t r = 0; r < M.size(); ++r) y.push_back(wrap(p.dot(m, static_cast<int>(r), pack)));
    return y;
}

namespace {

// Whether the value of r reads natural boundary data (a read outside a guard that may lie beyond a wall) of
// a field that `of` marks, or (exterior) its exterior values.
bool reads_data_of(const ir::Program& p, const std::vector<ir::Ref>& roots, const std::function<bool(int)>& of,
                   bool exterior)
{
    std::vector<char> seen(p.nodes().size(), 0);
    std::vector<ir::Ref> stack(roots.begin(), roots.end());
    while (!stack.empty()) {
        const ir::Ref r = stack.back();
        stack.pop_back();
        if (r < 0 || seen[static_cast<std::size_t>(r)]) continue;
        seen[static_cast<std::size_t>(r)] = 1;
        const ir::Node& n = p.node(r);
        if (n.op == ir::Op::Read) {
            const ir::Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
            const bool inside = a.stratum == 0 && a.offset == ir::Offset{0, 0, 0};
            if (of(a.field) && a.exterior == exterior && (exterior || !inside)) return true;
        }
        if (n.op == ir::Op::Guard && !exterior) {
            // The guard of a read cuts off what lies beyond a wall; the one of a value (write_data()) does not.
            const ir::GuardSpec& g = p.guards()[static_cast<std::size_t>(n.index)];
            const ir::Node& of_it = p.node(n.a);
            if (of_it.op == ir::Op::Read) {
                const ir::Access& a = p.accesses()[static_cast<std::size_t>(of_it.index)];
                if (a.field == g.field && a.stratum == g.stratum && a.offset == g.offset) continue;
            }
        }
        for (ir::Ref x : ir::operands(n))
            if (x >= 0) stack.push_back(x);
    }
    return false;
}

} // namespace

StencilValue Stencil::reduce(int op, const std::vector<Term>& terms)
{
    ir::Program& p = b_.program();
    std::vector<ir::Statement> st;
    std::vector<ir::Ref> roots;
    for (const auto& [stratum, value] : terms) {
        check(value, "a term of a reduction");
        // A field on that stratum, for the box of its elements.
        int box = -1;
        const auto carries = [&](int f) { return stratum <= 7 && ((b_.field(f).strata >> stratum) & 1u); };
        if (carries(b_.output())) box = b_.output();
        for (int s = 0; s < num_inputs() && box < 0; ++s)
            if (carries(b_.input(s))) box = b_.input(s);
        for (int k = 0; k < num_coefficients() && box < 0; ++k)
            if (carries(coefficient_field(k))) box = coefficient_field(k);
        if (box < 0)
            throw TypeError("Stencil: a reduction over stratum " + std::to_string(stratum) +
                            ", on which no input, coefficient or range has values");
        st.push_back(ir::Statement{box, stratum, 0, ir::Region{}, value.ref()});
        roots.push_back(value.ref());
    }
    const auto any = [](int) { return true; };
    if (reads_data_of(p, roots, any, false) || reads_data_of(p, roots, any, true))
        throw TypeError("Stencil: a reduction of natural boundary data or exterior values");
    if (st.empty()) return constant(0);
    const ir::Ref r = p.reduced_scalar();
    ir::Reduction red;
    red.op = static_cast<ir::Reduce>(op);
    red.scalar = p.node(r).index;
    red.terms = std::move(st);
    b_.reduce(std::move(red));
    return wrap(r);
}

StencilValue Stencil::grid_sum(const std::vector<Term>& terms) { return reduce(static_cast<int>(ir::Reduce::Sum), terms); }
StencilValue Stencil::grid_max(const std::vector<Term>& terms)
{
    return reduce(static_cast<int>(ir::Reduce::Max), terms);
}
StencilValue Stencil::grid_min(const std::vector<Term>& terms)
{
    return reduce(static_cast<int>(ir::Reduce::Min), terms);
}

std::vector<StencilValue> Stencil::call(const std::shared_ptr<const PointFunction>& f,
                                        const std::vector<StencilValue>& args)
{
    if (!f) throw TypeError("Stencil: a call of no function");
    if (static_cast<int>(args.size()) != f->num_inputs())
        throw TypeError("Stencil: " + f->name() + " takes " + std::to_string(f->num_inputs()) + " values, not " +
                        std::to_string(args.size()));
    std::vector<ir::Ref> x;
    for (const auto& a : args) {
        check(a, "an argument of a function");
        x.push_back(a.ref());
    }
    std::vector<StencilValue> y;
    for (ir::Ref r : b_.program().call(f, ir::CallMode::Value, x)) y.push_back(wrap(r));
    return y;
}

void Stencil::check(const StencilValue& v, const char* what) const
{
    if (v.stencil() != this)
        throw TypeError(std::string("Stencil: ") + what + ": a value of another stencil (or an empty one)");
}

void Stencil::assign(unsigned stratum, const StencilValue& value, int component)
{
    check(value, "assign");
    const ir::Field& out = b_.field(b_.output());
    if (stratum > 7 || !(out.strata & (1u << stratum)))
        throw TypeError("Stencil: assign: the range has no values on stratum " + std::to_string(stratum));
    if (component < 0 || component >= out.ncomp)
        throw TypeError("Stencil: assign: the range has no component " + std::to_string(component));
    const std::pair<unsigned, int> key{stratum, component};
    if (std::find(assigned_.begin(), assigned_.end(), key) != assigned_.end())
        throw TypeError("Stencil: assign: stratum " + std::to_string(stratum) + ", component " +
                        std::to_string(component) + " is assigned twice");
    assigned_.push_back(key);
    b_.assign(stratum, component, value.ref());
}

void Stencil::write_data(int axis, Side side, unsigned stratum, const StencilValue& value, int component)
{
    check(value, "write_data");
    const ir::Field& out = b_.field(b_.output());
    if (out.space->is_boundary() || out.space->cells().complex != Complex::Dual)
        throw TypeError("Stencil: write_data: only forms hosted on the dual complex carry natural boundary data");
    if (axis < 0 || axis >= dimension()) throw TypeError("Stencil: write_data: no axis " + std::to_string(axis));
    if (stratum > 7 || !(out.strata & (1u << stratum)))
        throw TypeError("Stencil: write_data: the range has no values on stratum " + std::to_string(stratum));
    if (!((stratum >> axis) & 1u))
        throw TypeError("Stencil: write_data: stratum " + std::to_string(stratum) + " does not extend along axis " +
                        std::to_string(axis) + ": it has no elements across that wall");
    if (component < 0 || component >= out.ncomp)
        throw TypeError("Stencil: write_data: the range has no component " + std::to_string(component));
    if (reads_data_of(b_.program(), {value.ref()}, [](int) { return true; }, true))
        throw TypeError("Stencil: write_data: a value that reads exterior values");
    const int s = side == Side::High ? 1 : 0;
    for (const Data& d : data_)
        if (d.axis == axis && d.side == s && d.stratum == stratum && d.component == component)
            throw TypeError("Stencil: write_data: stratum " + std::to_string(stratum) + ", component " +
                            std::to_string(component) + " has a value at that wall already");
    if (periodic_axis(out.dm, axis)) return;
    data_.push_back({axis, s, stratum, component, value.ref()});
}

void Stencil::finish()
{
    const ir::Field out = b_.field(b_.output());
    if (!data_.empty()) {
        ir::Program& p = b_.program();
        std::map<std::pair<unsigned, int>, ir::Ref> sum;
        for (const Data& d : data_) {
            // read() leaves the vertex at offset 0 as it is: in the domain, but not from beyond a wall.
            const ir::Ref v = ir::substituted(p, d.value, [&](const ir::Access& a) {
                return a.stratum == 0 && a.offset == ir::Offset{0, 0, 0} && !a.exterior
                           ? p.guard(p.read_like(a, a.field), a.field, a.stratum, a.offset)
                           : ir::Ref(-1);
            });
            // Beyond this wall: one step back along the axis is in the domain (and the element itself is not).
            ir::Offset back{0, 0, 0};
            back[static_cast<std::size_t>(d.axis)] = d.side == 0 ? 1 : -1;
            const ir::Ref here = p.guard(v, b_.output(), d.stratum, back);
            ir::Ref& s = sum.try_emplace({d.stratum, d.component}, p.constant(0)).first->second;
            s = p.add(s, here);
        }
        for (unsigned m : strata_of(out))
            for (int c = 0; c < out.ncomp; ++c) {
                const auto it = sum.find({m, c});
                b_.assign_outside(m, c, it == sum.end() ? p.constant(0) : it->second);
            }
        ir::DataWrite w;
        w.faces = true;
        w.always = true;
        b_.set_data_write(std::move(w));
    }
    for (unsigned m : strata_of(out))
        for (int c = 0; c < out.ncomp; ++c)
            if (std::find(assigned_.begin(), assigned_.end(), std::pair<unsigned, int>{m, c}) == assigned_.end())
                b_.assign(m, c, b_.program().constant(0));
}

// ---------------------------------------------------------------- graphs

namespace {

// The node of the operator's own graphs: forwards to the operator, which
// holds the graphs (a reference to it from them would be a cycle).
class StencilNode final : public NaryOperator {
public:
    explicit StencilNode(const StencilOperator* op) : op_(op) {}
    int num_inputs() const noexcept override { return op_->num_inputs(); }
    const SpacePtr& input(int s) const override { return op_->input(s); }
    const SpacePtr& range() const noexcept override { return op_->range(); }
    void apply(const std::vector<const Form*>& x, Form& y) const override { op_->apply(x, y); }
    bool is_linear_in(int s) const noexcept override { return op_->is_linear_in(s); }
    bool is_linear() const noexcept override { return op_->is_linear(); }
    bool is_affine() const noexcept override { return op_->is_affine(); }
    bool depends_on(int s) const noexcept override { return op_->depends_on(s); }
    bool has_exact_derivative(int s) const noexcept override { return op_->has_exact_derivative(s); }
    bool has_piecewise_derivative(int s) const noexcept override { return op_->has_piecewise_derivative(s); }
    bool has_approximate_derivative(int s) const noexcept override { return op_->has_approximate_derivative(s); }
    bool has_dense_derivative(int s) const noexcept override { return op_->has_dense_derivative(s); }
    bool reads_data(int s) const noexcept override { return op_->reads_data(s); }
    bool writes_data() const noexcept override { return op_->writes_data(); }
    bool injects_data(int s) const noexcept override { return op_->injects_data(s); }
    bool has_data_derivative(int s) const noexcept override { return op_->has_data_derivative(s); }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override { return op_->derivative(s, x); }
    OpPtr piecewise_derivative(int s, const std::vector<const Form*>& x) const override
    {
        return op_->piecewise_derivative(s, x);
    }
    bool has_second_derivative(int s, int t) const noexcept override { return op_->has_second_derivative(s, t); }
    void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        op_->apply_second_derivative(s, t, x, v, u, y);
    }
    void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& w, Form& z) const override
    {
        op_->apply_second_derivative_transpose(s, t, x, v, w, z);
    }
    std::string name() const override { return op_->name(); }
    bool lower(ir::NodeBuilder& b) const override { return op_->lower(b); }

private:
    const StencilOperator* op_;
};

// The graphs being evaluated on this thread: a graph that comes back to
// itself has a step that did not lower.
thread_local std::vector<const ComposedOperator*> running;

struct Running {
    explicit Running(const ComposedOperator* c) { running.push_back(c); }
    ~Running() { running.pop_back(); }
    Running(const Running&) = delete;
    Running& operator=(const Running&) = delete;
};

enum Kind { Value = 0, Tangent = 1, Adjoint = 2, SecondTangent = 3, SecondAdjoint = 4 };

} // namespace

struct StencilOperator::Graphs {
    std::shared_ptr<const NaryOperator> node;
    std::vector<Expr> args;
    ComposedPtr G;
    bool compiled = false;

    struct Run {
        ComposedPtr C;
        bool checked = false, kernels = false;
        std::shared_ptr<ir::Program> host;
    };
    mutable std::map<std::tuple<int, int, int>, Run> runs;
    mutable std::map<int, std::shared_ptr<const ir::GeneratedJacobian>> jacobians;
    mutable std::map<int, bool> jacobian_tried;

    Run& run_of(int kind, int s, int t) const
    {
        auto [it, fresh] = runs.try_emplace(std::make_tuple(kind, s, t));
        Run& r = it->second;
        if (!fresh) return r;
        const auto rule = Linearization::Piecewise;
        switch (kind) {
        case Value: r.C = G; break;
        case Tangent: r.C = G->tangent_operator({args[static_cast<std::size_t>(s)]}, rule); break;
        case Adjoint: r.C = G->adjoint_operator({args[static_cast<std::size_t>(s)]}, rule); break;
        case SecondTangent:
        case SecondAdjoint: {
            const ComposedPtr& T = run_of(Tangent, s, -1).C;
            const Expr& xt = T->argument_expressions()[static_cast<std::size_t>(t)];
            r.C = kind == SecondTangent ? T->tangent_operator({xt}, rule) : T->adjoint_operator({xt}, rule);
            break;
        }
        default: break;
        }
        return r;
    }

    void run(int kind, int s, int t, const std::string& name, const std::vector<const Form*>& x, Form& y) const
    {
        Run& r = run_of(kind, s, t);
        if (std::find(running.begin(), running.end(), r.C.get()) != running.end()) {
            std::string why = "the stencil representation has no statements for it";
            const ir::Program p = ir::lower(*r.C, false);
            for (const auto& step : p.steps())
                if (!step.lowered && !step.why.empty()) why = step.why;
            throw Error(name + ": a derivative of its statements did not lower (" + why + ")");
        }
        Running guard(r.C.get());
        if (compiled) {
            if (!r.checked) {
                r.kernels = detail::runs_compiled(*r.C);
                r.checked = true;
            }
            if (r.kernels) {
                r.C->apply(x, y);
                return;
            }
        }
        if (!r.host) r.host = std::make_shared<ir::Program>(ir::lower(*r.C, false));
        ir::evaluate(*r.host, x, {&y});
    }
};

namespace {

// Of a value, in the inputs that `var` marks: whether it has a part that
// depends on none of the inputs (k), one that depends on the other inputs
// only (o), one linear in the marked inputs (l, its coefficients may depend
// on the others), a nonlinear part (n); zero has none.
struct Degree {
    bool k = false, o = false, l = false, n = false;
    [[nodiscard]] bool depends() const { return l || n; }
    [[nodiscard]] bool zero() const { return !(k || o || l || n); }
};

Degree join(Degree a, Degree b) { return {a.k || b.k, a.o || b.o, a.l || b.l, a.n || b.n}; }

Degree product(Degree a, Degree b)
{
    if (a.zero() || b.zero()) return {};
    const bool ia = a.k || a.o, ib = b.k || b.o;
    return {a.k && b.k, (a.o && ib) || (a.k && b.o), (a.l && ib) || (ia && b.l), a.n || b.n || (a.l && b.l)};
}

// A function of values: nonlinear where one depends on the marked inputs.
Degree function_of(std::initializer_list<Degree> ds)
{
    Degree d;
    for (const auto& x : ds) {
        if (x.depends()) return {false, false, false, true};
        d.o = d.o || x.o;
    }
    d.k = !d.o;
    return d;
}

// The degrees of values in the fields `var` marks, with `other` marking the
// fields of the other inputs.
class DegreeOf {
public:
    DegreeOf(const ir::Program& p, const std::vector<ir::Reduction>& reductions, std::function<bool(int)> var,
             std::function<bool(int)> other)
        : p_(p), reductions_(reductions), var_(std::move(var)), other_(std::move(other))
    {
    }

    Degree operator()(ir::Ref r)
    {
        if (auto it = memo_.find(r); it != memo_.end()) return it->second;
        const ir::Node& n = p_.node(r);
        Degree d;
        switch (n.op) {
        case ir::Op::Constant: d.k = n.value != Scalar(0); break;
        case ir::Op::Scalar: {
            d.k = true;
            for (const auto& red : reductions_) {
                if (red.scalar != n.index) continue;
                d = {};
                for (const auto& t : red.terms) {
                    const Degree e = (*this)(t.value);
                    d = join(d, red.op == ir::Reduce::Sum ? e : function_of({e}));
                }
            }
            break;
        }
        case ir::Op::Table: d.k = true; break;
        case ir::Op::Read: {
            const ir::Access& a = p_.accesses()[static_cast<std::size_t>(n.index)];
            if (var_(a.field))
                d.l = true;
            else if (other_(a.field))
                d.o = true;
            else
                d.k = true;
            break;
        }
        case ir::Op::Negate:
        case ir::Op::Guard:
        case ir::Op::StopGradient: d = (*this)(n.a); break;
        case ir::Op::Add:
        case ir::Op::Subtract: d = join((*this)(n.a), (*this)(n.b)); break;
        case ir::Op::Multiply: d = product((*this)(n.a), (*this)(n.b)); break;
        case ir::Op::Divide: d = quotient((*this)(n.a), (*this)(n.b)); break;
        case ir::Op::Power: {
            const Degree a = (*this)(n.a);
            d = n.value == Scalar(1) ? a : function_of({a});
            break;
        }
        case ir::Op::Function: d = function_of({(*this)(n.a)}); break;
        case ir::Op::Binary: {
            const Degree a = (*this)(n.a), b = (*this)(n.b);
            switch (static_cast<PointwiseBinary>(n.index)) {
            case PointwiseBinary::Add:
            case PointwiseBinary::Subtract: d = join(a, b); break;
            case PointwiseBinary::Multiply: d = product(a, b); break;
            case PointwiseBinary::Divide: d = quotient(a, b); break;
            default: d = function_of({a, b}); break;
            }
            break;
        }
        case ir::Op::Select: {
            const Degree c = (*this)(static_cast<ir::Ref>(n.index));
            d = c.depends() ? Degree{false, false, false, true} : join((*this)(n.a), (*this)(n.b));
            break;
        }
        case ir::Op::Pack:
        case ir::Op::Dot: {
            for (ir::Ref x : ir::operands(n))
                if (x >= 0) d = join(d, (*this)(x));
            break;
        }
        case ir::Op::Call:
        case ir::Op::Entry: d = function_of({(*this)(n.a)}); break;
        }
        memo_[r] = d;
        return d;
    }

private:
    static Degree quotient(Degree a, Degree b)
    {
        if (a.zero()) return {};
        if (b.depends()) return {false, false, false, true};
        return product(a, {b.k, b.o, false, false});
    }

    const ir::Program& p_;
    const std::vector<ir::Reduction>& reductions_;
    std::function<bool(int)> var_, other_;
    std::unordered_map<ir::Ref, Degree> memo_;
};

// The roots, then the terms of the reductions whose values they use, directly or through other reductions.
std::vector<ir::Ref> with_reduction_terms(const ir::Program& p, const std::vector<ir::Reduction>& reductions,
                                          std::vector<ir::Ref> roots)
{
    std::vector<char> seen(p.nodes().size(), 0);
    std::vector<ir::Ref> stack = roots;
    while (!stack.empty()) {
        const ir::Ref r = stack.back();
        stack.pop_back();
        if (r < 0 || seen[static_cast<std::size_t>(r)]) continue;
        seen[static_cast<std::size_t>(r)] = 1;
        const ir::Node& n = p.node(r);
        if (n.op == ir::Op::Scalar)
            for (const auto& red : reductions)
                if (red.scalar == n.index)
                    for (const auto& t : red.terms) {
                        roots.push_back(t.value);
                        stack.push_back(t.value);
                    }
        for (ir::Ref x : ir::operands(n))
            if (x >= 0) stack.push_back(x);
    }
    return roots;
}

// Whether the value of r is piecewise (a select condition, abs, sign, step,
// min or max) in the fields whose reads dep(x) marks.
bool piecewise_in(const ir::Program& p, const std::vector<ir::Ref>& roots, const std::function<bool(ir::Ref)>& dep)
{
    std::vector<char> seen(p.nodes().size(), 0);
    std::vector<ir::Ref> stack(roots.begin(), roots.end());
    while (!stack.empty()) {
        const ir::Ref r = stack.back();
        stack.pop_back();
        if (r < 0 || seen[static_cast<std::size_t>(r)]) continue;
        seen[static_cast<std::size_t>(r)] = 1;
        const ir::Node& n = p.node(r);
        // A select with an undefined (NaN) branch is a domain of definition (stencil_math::where_defined()), not a branch.
        const auto undefined = [&](ir::Ref x) {
            return p.node(x).op == ir::Op::Constant && std::isnan(PetscRealPart(p.node(x).value));
        };
        if (n.op == ir::Op::Select && !undefined(n.a) && !undefined(n.b) && dep(static_cast<ir::Ref>(n.index)))
            return true;
        if (n.op == ir::Op::Call && dep(n.a) &&
            p.functions()[static_cast<std::size_t>(p.calls()[static_cast<std::size_t>(n.index)].function)]->piecewise())
            return true;
        if (n.op == ir::Op::Function) {
            const auto f = static_cast<PointwiseFunction>(n.index);
            if ((f == PointwiseFunction::Abs || f == PointwiseFunction::Sign || f == PointwiseFunction::Step) &&
                dep(n.a))
                return true;
        }
        if (n.op == ir::Op::Binary) {
            const auto o = static_cast<PointwiseBinary>(n.index);
            if ((o == PointwiseBinary::Min || o == PointwiseBinary::Max) && (dep(n.a) || dep(n.b))) return true;
        }
        for (ir::Ref x : ir::operands(n))
            if (x >= 0) stack.push_back(x);
    }
    return false;
}

} // namespace

// The derivative of the operator in input s at x, with its transpose: the
// tangent and adjoint graphs of the operator's statements.
class StencilDerivative final : public LinearOperator, public detail::InjectsData {
public:
    StencilDerivative(std::shared_ptr<const StencilOperator> op, int s, std::vector<const Form*> x)
        : op_(std::move(op)), s_(s), x_(std::move(x)), domain_(op_->input(s)), range_(op_->range())
    {
    }
    const SpacePtr& domain() const override { return domain_; }
    const SpacePtr& range() const override { return range_; }
    void apply(const Form& v, Form& y) const override
    {
        check_args(v, y);
        std::vector<const Form*> a = x_;
        a.push_back(&v);
        op_->graphs().run(Tangent, s_, -1, name(), a, y);
    }
    void apply_transpose(const Form& w, Form& z) const override
    {
        if (!op_->reads_data(s_)) z.clear_data();
        std::vector<const Form*> a = x_;
        a.push_back(&w);
        op_->graphs().run(Adjoint, s_, -1, name(), a, z);
    }
    bool reads_boundary_data() const noexcept override { return op_->natural_[static_cast<std::size_t>(s_)]; }
    bool reads_exterior_values() const noexcept override { return op_->exterior_[static_cast<std::size_t>(s_)]; }
    bool writes_boundary_data() const noexcept override { return op_->writes_data(); }
    bool injects_data() const override { return op_->injects_data(s_); }
    bool has_data_transpose() const noexcept override { return true; }
    Mat assemble(MatType type) const override { return assembled(type, false); }
    Mat assemble_transpose(MatType type) const override { return assembled(type, true); }
    PetscObjectState cache_key() const override
    {
        PetscObjectState k = 0;
        for (const Form* f : x_)
            if (f) k += f->state();
        for (const auto& c : op_->coefficients()) k += c->state();
        return k;
    }
    std::string name() const override { return "derivative[" + std::to_string(s_) + "](" + op_->name() + ")"; }
    // In a graph: the tangent statements with the forms of the point as parameters.
    bool lower(ir::NodeBuilder& b) const override
    {
        if (!at_) at_ = detail::argument_graph(*op_->graphs().G, 0, s_, x_, true, Linearization::Piecewise, name());
        std::string why;
        return b.inputs() == 1 && (ir::lower_subgraph(b, *at_, &why) || b.refuse(why));
    }

private:
    // The Jacobian block from the statements: by a generated kernel where the graphs are compiled, else by the
    // host evaluator. Where the statements reach beyond the ghost layers, the probe of the matrix-free action.
    Mat assembled(MatType type, bool transpose) const
    {
        const auto& g = op_->graphs();
        if (!g.jacobian_tried[s_]) {
            g.jacobian_tried[s_] = true;
            std::string why;
            if (g.compiled) g.jacobians[s_] = ir::GeneratedJacobian::build(*g.G, 0, s_, why);
            if (!g.jacobians[s_]) g.jacobians[s_] = ir::GeneratedJacobian::build(*g.G, 0, s_, why, false);
        }
        if (const auto& J = g.jacobians[s_]) return J->assemble(x_, type, transpose);
        return transpose ? LinearOperator::assemble_transpose(type) : LinearOperator::assemble(type);
    }

    std::shared_ptr<const StencilOperator> op_;
    int s_;
    std::vector<const Form*> x_;
    SpacePtr domain_, range_;
    mutable ComposedPtr at_; // the derivative as a graph, for lower()
};

// ---------------------------------------------------------------- the operator

StencilOperator::StencilOperator(std::vector<SpacePtr> inputs, SpacePtr range, Definition definition,
                                 std::string name, std::vector<std::shared_ptr<const Form>> coefficients)
    : inputs_(std::move(inputs)), range_(std::move(range)), definition_(std::move(definition)),
      name_(std::move(name)), coefficients_(std::move(coefficients))
{
}

StencilOperator::~StencilOperator() = default;

std::shared_ptr<const StencilOperator> StencilOperator::create(std::vector<SpacePtr> inputs, SpacePtr range,
                                                               Definition definition, std::string name,
                                                               std::vector<std::shared_ptr<const Form>> coefficients,
                                                               ComposedOptions options)
{
    if (!range) throw TypeError(name + ": no range space");
    if (!definition) throw TypeError(name + ": no definition");
    if (inputs.size() > 64) throw TypeError(name + ": at most 64 inputs");
    for (std::size_t s = 0; s < inputs.size(); ++s) {
        if (!inputs[s]) throw TypeError(name + ": input " + std::to_string(s) + " has no space");
        if (&inputs[s]->manifold() != &range->manifold())
            throw TypeError(name + ": input " + std::to_string(s) + " is on another mesh than the range");
    }
    for (std::size_t k = 0; k < coefficients.size(); ++k) {
        if (!coefficients[k]) throw TypeError(name + ": coefficient " + std::to_string(k) + " is null");
        if (&coefficients[k]->space().manifold() != &range->manifold())
            throw TypeError(name + ": coefficient " + std::to_string(k) + " is on another mesh than the range");
    }
    std::shared_ptr<StencilOperator> op(new StencilOperator(std::move(inputs), std::move(range), std::move(definition),
                                                            std::move(name), std::move(coefficients)));
    op->analyze(std::move(options));
    return op;
}

bool StencilOperator::lower(ir::NodeBuilder& b) const
{
    Stencil st(b, coefficients_);
    definition_(st);
    st.finish();
    return true;
}

void StencilOperator::analyze(ComposedOptions options)
{
    auto g = std::make_unique<Graphs>();
    g->node = std::make_shared<const StencilNode>(this);
    for (std::size_t s = 0; s < inputs_.size(); ++s)
        g->args.push_back(Expr::argument(inputs_[s], "x" + std::to_string(s)));
    // Until the analysis below, the operator counts as nonlinear with exact derivatives in every input.
    const int k = num_inputs();
    depends_.assign(static_cast<std::size_t>(k), 1);
    linear_.assign(static_cast<std::size_t>(k), 0);
    exact_.assign(static_cast<std::size_t>(k), 1);
    extremum_.assign(static_cast<std::size_t>(k), 0);
    dense_.assign(static_cast<std::size_t>(k), 0);
    natural_.assign(static_cast<std::size_t>(k), 0);
    exterior_.assign(static_cast<std::size_t>(k), 0);
    injects_.assign(static_cast<std::size_t>(k), 0);
    // The statements, once, on a graph of the operator built for the analysis (the graphs read its structure
    // when they are built).
    const ComposedPtr G0 = ComposedOperator::create((*g->node)(g->args), g->args, name_, options);
    const ir::Program p = ir::lower(*G0, false);
    const ir::Step* step = nullptr;
    for (const auto& st : p.steps())
        if (st.source && st.source->nary == g->node) step = &st;
    if (!step || !step->lowered)
        throw TypeError(name_ + ": the inputs and the range must be forms on a structured grid (DMStag)");
    std::vector<int> field_of(static_cast<std::size_t>(k), -1);
    for (int f = 0; f < static_cast<int>(p.fields().size()); ++f) {
        const ir::Field& fd = p.field(f);
        if (fd.role == ir::Role::Argument && fd.argument >= 0 && fd.argument < k)
            field_of[static_cast<std::size_t>(fd.argument)] = f;
    }
    std::vector<ir::Ref> roots;
    std::vector<ir::Ref> data; // of the result, beyond the walls
    for (const auto& st : step->statements) {
        roots.push_back(st.value);
        if (st.region.kind == ir::Region::Kind::Outside) data.push_back(st.value);
    }
    writes_data_ = !data.empty();
    const std::vector<ir::Reduction>& reductions = step->reductions;
    const std::vector<ir::Ref> values = with_reduction_terms(p, reductions, roots);
    const std::vector<ir::Ref> terms(values.begin() + static_cast<std::ptrdiff_t>(roots.size()), values.end());
    // Linear in the marked inputs: no nonlinear part and no part that does not depend on them.
    auto linear_statements = [&](DegreeOf& deg, bool affine) {
        for (ir::Ref r : roots) {
            const Degree d = deg(r);
            if (d.n || (!affine && (d.k || d.o))) return false;
        }
        return true;
    };
    auto is_input = [&](int f) { return std::find(field_of.begin(), field_of.end(), f) != field_of.end(); };
    for (int s = 0; s < k; ++s) {
        const int fs = field_of[static_cast<std::size_t>(s)];
        DegreeOf deg(p, reductions, [fs](int f) { return f == fs; }, [&, fs](int f) { return f != fs && is_input(f); });
        bool dep = false;
        for (ir::Ref r : roots) dep = dep || deg(r).depends();
        depends_[static_cast<std::size_t>(s)] = dep;
        linear_[static_cast<std::size_t>(s)] = !dep || linear_statements(deg, false);
        for (ir::Ref r : terms) dense_[static_cast<std::size_t>(s)] = dense_[static_cast<std::size_t>(s)] || deg(r).depends();
        for (const auto& red : reductions)
            if (red.op != ir::Reduce::Sum)
                for (const auto& t : red.terms)
                    if (std::find(terms.begin(), terms.end(), t.value) != terms.end() && deg(t.value).depends())
                        extremum_[static_cast<std::size_t>(s)] = 1;
        exact_[static_cast<std::size_t>(s)] =
            !extremum_[static_cast<std::size_t>(s)] &&
            !piecewise_in(p, values, [&](ir::Ref r) { return deg(r).depends(); });
        const auto of = [fs](int f) { return f == fs; };
        natural_[static_cast<std::size_t>(s)] = reads_data_of(p, roots, of, false);
        exterior_[static_cast<std::size_t>(s)] = reads_data_of(p, roots, of, true);
        for (ir::Ref r : data) injects_[static_cast<std::size_t>(s)] = injects_[static_cast<std::size_t>(s)] || deg(r).depends();
    }
    DegreeOf joint(p, reductions, is_input, [](int) { return false; });
    linear_all_ = linear_statements(joint, false);
    if (linear_all_) linear_.assign(static_cast<std::size_t>(k), 1); // a sum over the inputs
    affine_all_ = linear_statements(joint, true);
    g->G = ComposedOperator::create((*g->node)(g->args), g->args, name_, std::move(options));
    g->compiled = g->G->evaluation() == Evaluation::Compiled;
    graphs_ = std::move(g);
}

const SpacePtr& StencilOperator::input(int s) const
{
    if (s < 0 || s >= num_inputs()) throw TypeError(name_ + ": no input " + std::to_string(s));
    return inputs_[static_cast<std::size_t>(s)];
}

Evaluation StencilOperator::evaluation() const noexcept
{
    return graphs_->compiled ? Evaluation::Compiled : Evaluation::PerNode;
}

void StencilOperator::apply(const std::vector<const Form*>& x, Form& y) const
{
    if (static_cast<int>(x.size()) != num_inputs())
        throw TypeError(name_ + ": expected " + std::to_string(num_inputs()) + " inputs, got " +
                        std::to_string(x.size()));
    graphs_->run(Value, -1, -1, name_, x, y);
}

bool StencilOperator::is_linear_in(int s) const noexcept
{
    return s >= 0 && s < num_inputs() && linear_[static_cast<std::size_t>(s)];
}
bool StencilOperator::is_linear() const noexcept { return linear_all_; }
bool StencilOperator::is_affine() const noexcept { return affine_all_; }
bool StencilOperator::depends_on(int s) const noexcept
{
    return s >= 0 && s < num_inputs() && depends_[static_cast<std::size_t>(s)];
}
bool StencilOperator::has_exact_derivative(int s) const noexcept
{
    return s < 0 || s >= num_inputs() || exact_[static_cast<std::size_t>(s)];
}
bool StencilOperator::has_piecewise_derivative(int s) const noexcept
{
    return s < 0 || s >= num_inputs() || !extremum_[static_cast<std::size_t>(s)];
}
bool StencilOperator::has_approximate_derivative(int s) const noexcept { return has_piecewise_derivative(s); }
bool StencilOperator::has_dense_derivative(int s) const noexcept
{
    return s >= 0 && s < num_inputs() && dense_[static_cast<std::size_t>(s)];
}
bool StencilOperator::reads_data(int s) const noexcept
{
    return s >= 0 && s < num_inputs() &&
           (natural_[static_cast<std::size_t>(s)] || exterior_[static_cast<std::size_t>(s)]);
}
bool StencilOperator::injects_data(int s) const noexcept
{
    return s >= 0 && s < num_inputs() && injects_[static_cast<std::size_t>(s)];
}
bool StencilOperator::has_data_derivative(int s) const noexcept
{
    (void)s;
    return true;
}

OpPtr StencilOperator::derivative(int s, const std::vector<const Form*>& x) const
{
    (void)input(s);
    if (static_cast<int>(x.size()) != num_inputs())
        throw TypeError(name_ + ": derivative: expected " + std::to_string(num_inputs()) + " inputs, got " +
                        std::to_string(x.size()));
    if (!has_piecewise_derivative(s))
        throw TypeError(name_ + ": no derivative in input " + std::to_string(s) +
                        ", which a maximum or minimum over the grid depends on");
    return std::make_shared<const StencilDerivative>(
        std::static_pointer_cast<const StencilOperator>(shared_from_this()), s, x);
}

OpPtr StencilOperator::piecewise_derivative(int s, const std::vector<const Form*>& x) const
{
    return derivative(s, x);
}

bool StencilOperator::has_second_derivative(int s, int t) const noexcept
{
    return s >= 0 && t >= 0 && s < num_inputs() && t < num_inputs() && has_piecewise_derivative(s) &&
           has_piecewise_derivative(t);
}

namespace {

bool second_is_zero(const StencilOperator& G, int s, int t)
{
    return G.is_affine() || !G.depends_on(s) || !G.depends_on(t) || (s == t && G.is_linear_in(s));
}

} // namespace

void StencilOperator::apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                              const Form& u, Form& y) const
{
    (void)input(s);
    (void)input(t);
    if (second_is_zero(*this, s, t)) {
        y.fill(0);
        y.clear_data();
        return;
    }
    std::vector<const Form*> a = x;
    a.push_back(&v);
    a.push_back(&u);
    graphs_->run(SecondTangent, s, t, name_, a, y);
}

void StencilOperator::apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x,
                                                        const Form& v, const Form& w, Form& z) const
{
    (void)input(s);
    (void)input(t);
    if (second_is_zero(*this, s, t)) {
        z.fill(0);
        z.clear_data();
        return;
    }
    std::vector<const Form*> a = x;
    a.push_back(&v);
    a.push_back(&w);
    graphs_->run(SecondAdjoint, s, t, name_, a, z);
}

} // namespace declib
