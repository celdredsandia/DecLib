#include "declib/operators/composed.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <memory>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "declib/core/error.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/pointwise.hpp"
#include "detail/coloring.hpp"
#include "detail/diagonal.hpp"
#include <petscdmstag.h>

#include "detail/petsc.hpp"
#include "detail/spaces.hpp"
#include "forms/boundary_space_data.hpp"
#include "ir/assemble.hpp"
#include "ir/builder.hpp"
#include "ir/compile.hpp"
#include "ir/derivative.hpp"
#include "ir/lower.hpp"
#include "operators/exterior_channel.hpp"
#include "operators/composed_impl.hpp"
#include "operators/data_sites.hpp"
#include "operators/frozen_extrusion.hpp"
#include "operators/statement_node.hpp"

namespace declib {


namespace detail {

void apply_node(const ExprNode& n, const std::vector<const Form*>& x, Form& y)
{
    switch (n.kind) {
    case NodeKind::Argument:
    case NodeKind::Parameter: throw Error("apply_node: arguments and parameters have no evaluation");
    case NodeKind::Linear: n.linear->apply(*x[0], y); break;
    case NodeKind::Bilinear: n.bilinear->apply(*x[0], *x[1], y); break;
    case NodeKind::Nonlinear: n.nonlinear->apply(*x[0], y); break;
    case NodeKind::Pointwise: n.binary->apply(*x[0], *x[1], y); break;
    case NodeKind::Fused: {
        std::vector<Vec> v;
        for (const Form* f : x) v.push_back(f->global_vec());
        n.fused->run(v, y.global_vec(), -1);
        break;
    }
    case NodeKind::Nary: n.nary->apply(x, y); break;
    case NodeKind::Combination:
        y.fill(0);
        for (std::size_t s = 0; s < x.size(); ++s) y.axpy(n.coeffs[s], *x[s]);
        break;
    }
}

} // namespace detail

namespace {

using detail::ExprNode;
using detail::NodeKind;
using NodePtr = std::shared_ptr<const ExprNode>;

const NodePtr& require(const Expr& e, const char* what)
{
    if (!e) throw Error(std::string(what) + ": empty expression");
    return e.node();
}

void require_type(const SpacePtr& want, const Expr& got, const std::string& who, const char* what)
{
    if (!got.space()->same_type_as(*want))
        throw TypeError(who + ": " + what + " is a " + to_string(got.space()->type()) + ", expected a " +
                        to_string(want->type()));
}

Expr make(ExprNode n) { return Expr(std::make_shared<const ExprNode>(std::move(n))); }

Expr combination(std::vector<Scalar> coeffs, std::vector<Expr> inputs, std::string name)
{
    if (inputs.empty() || coeffs.size() != inputs.size())
        throw Error("linear combination: one coefficient per expression expected");
    ExprNode n;
    n.kind = NodeKind::Combination;
    n.space = require(inputs.front(), "linear combination")->space;
    for (const auto& e : inputs) {
        require(e, "linear combination");
        if (!e.space()->same_type_as(*n.space))
            throw TypeError("linear combination of a " + to_string(n.space->type()) + " and a " +
                            to_string(e.space()->type()));
        n.inputs.push_back(e.node());
    }
    n.coeffs = std::move(coeffs);
    n.name = std::move(name);
    return make(std::move(n));
}

Expr binary(PointwiseBinary op, const Expr& a, const Expr& b, const char* name, bool on_values = false)
{
    require(a, name);
    require(b, name);
    if (!a.space()->same_type_as(*b.space()))
        throw TypeError(std::string(on_values ? "value-wise " : "pointwise ") + name + " of a " +
                        to_string(a.space()->type()) + " and a " + to_string(b.space()->type()));
    ExprNode n;
    n.kind = NodeKind::Pointwise;
    n.space = a.space();
    n.binary = on_values ? PointwiseBinaryMap::on_values(a.space(), op) : PointwiseBinaryMap::create(a.space(), op);
    n.binop = op;
    n.on_values = on_values;
    n.inputs = {a.node(), b.node()};
    n.name = on_values ? std::string("valuewise::") + name : std::string(name);
    return make(std::move(n));
}

Expr unary(const Expr& x, PointwiseFunction f) { return (*PointwiseMap::create(require(x, "pointwise")->space, f))(x); }

Expr unary_values(const Expr& x, PointwiseFunction f)
{
    return (*PointwiseMap::on_values(require(x, "values")->space, f))(x);
}

Expr constant_of(const SpacePtr& space, Scalar c)
{
    return Expr::constant(pointwise::constant(space, c), std::to_string(c));
}

Expr values_constant_of(const SpacePtr& space, Scalar c)
{
    return Expr::constant(valuewise::constant(space, c), std::to_string(c));
}

// The arithmetic of derivative expressions: density-wise (pointwise::,
// operators) for pointwise nodes, value-wise (valuewise::) for value-wise ones.
struct Arith {
    bool on_values = false;
    [[nodiscard]] Expr mul(const Expr& a, const Expr& b) const
    {
        return on_values ? binary(PointwiseBinary::Multiply, a, b, "multiply", true) : a * b;
    }
    [[nodiscard]] Expr div(const Expr& a, const Expr& b) const
    {
        return on_values ? binary(PointwiseBinary::Divide, a, b, "divide", true) : a / b;
    }
    [[nodiscard]] Expr cst(const SpacePtr& V, Scalar c) const
    {
        return on_values ? values_constant_of(V, c) : constant_of(V, c);
    }
    [[nodiscard]] Expr fn(const Expr& x, PointwiseFunction f) const
    {
        return on_values ? unary_values(x, f) : unary(x, f);
    }
    [[nodiscard]] Expr pow(const Expr& x, Real p) const
    {
        const SpacePtr& V = require(x, "pow")->space;
        return on_values ? (*PointwiseMap::power_on_values(V, p))(x) : (*PointwiseMap::power(V, p))(x);
    }
    [[nodiscard]] Expr pow(const Expr& x, const Expr& y) const
    {
        return binary(PointwiseBinary::Power, x, y, "pow", on_values);
    }
};

} // namespace

// ---------------------------------------------------------------- Expr

Expr Expr::argument(SpacePtr space, std::string name)
{
    if (!space) throw Error("Expr::argument: null space");
    ExprNode n;
    n.kind = NodeKind::Argument;
    n.space = std::move(space);
    n.name = name.empty() ? "x" : std::move(name);
    return make(std::move(n));
}

Expr Expr::parameter(const Form& form, std::string name)
{
    ExprNode n;
    n.kind = NodeKind::Parameter;
    n.space = form.space_ptr();
    n.form = &form;
    n.name = name.empty() ? "p" : std::move(name);
    return make(std::move(n));
}

Expr Expr::parameter(std::shared_ptr<const Form> form, std::string name)
{
    if (!form) throw Error("Expr::parameter: null form");
    ExprNode n;
    n.kind = NodeKind::Parameter;
    n.space = form->space_ptr();
    n.form = form.get();
    n.owned = std::move(form);
    n.name = name.empty() ? "p" : std::move(name);
    return make(std::move(n));
}

Expr Expr::constant(Form value, std::string name)
{
    return parameter(std::make_shared<const Form>(std::move(value)), name.empty() ? "c" : std::move(name));
}

const SpacePtr& Expr::space() const { return require(*this, "Expr::space")->space; }

std::string Expr::name() const { return require(*this, "Expr::name")->name; }

bool Expr::is_argument() const noexcept { return node_ && node_->kind == NodeKind::Argument; }

Expr Expr::linearized(Linearization rule) const
{
    const NodePtr& n = require(*this, "Expr::linearized");
    if (n->kind == NodeKind::Argument || n->kind == NodeKind::Parameter)
        throw TypeError("Expr::linearized: arguments and parameters have no linearization rule");
    ExprNode copy = *n;
    copy.rule = rule;
    return make(std::move(copy));
}

Expr LinearOperator::operator()(const Expr& x) const
{
    require(x, "LinearOperator node");
    require_type(domain(), x, name(), "input");
    ExprNode n;
    n.kind = NodeKind::Linear;
    n.linear = shared_from_this();
    n.space = range();
    n.inputs = {x.node()};
    n.name = name();
    return make(std::move(n));
}

Expr BilinearOperator::operator()(const Expr& a, const Expr& b) const
{
    require(a, "BilinearOperator node");
    require(b, "BilinearOperator node");
    require_type(left(), a, name(), "first input");
    require_type(right(), b, name(), "second input");
    ExprNode n;
    n.kind = NodeKind::Bilinear;
    n.bilinear = shared_from_this();
    n.space = range();
    n.inputs = {a.node(), b.node()};
    n.name = name();
    return make(std::move(n));
}

Expr NonlinearOperator::operator()(const Expr& x) const
{
    require(x, "NonlinearOperator node");
    require_type(domain(), x, name(), "input");
    ExprNode n;
    n.kind = NodeKind::Nonlinear;
    n.nonlinear = shared_from_this();
    n.space = range();
    n.inputs = {x.node()};
    n.name = name();
    return make(std::move(n));
}

OpPtr NaryOperator::piecewise_derivative(int s, const std::vector<const Form*>& x) const
{
    if (has_exact_derivative(s)) return derivative(s, x);
    throw TypeError(name() + ": no exact derivative and no derivative of the active branch for input " +
                    std::to_string(s));
}

DerivativeQuality NaryOperator::differentiability(int s, int order) const noexcept
{
    if (order <= 0 || s < 0 || s >= num_inputs() || !depends_on(s)) return DerivativeQuality::Exact;
    const DerivativeQuality q1 =
        quality_of(has_exact_derivative(s), has_piecewise_derivative(s), has_approximate_derivative(s));
    // The approximation drops an input it has no derivative for.
    if (order == 1) return q1 == DerivativeQuality::None ? DerivativeQuality::Approximate : q1;
    bool multilinear = true, pairs = true;
    for (int t = 0; t < num_inputs(); ++t) {
        if (!depends_on(t)) continue;
        multilinear = multilinear && is_linear_in(t);
        pairs = pairs && has_second_derivative(s, t);
    }
    if (is_affine() || multilinear) return DerivativeQuality::Exact;
    if (order == 2 && pairs)
        return q1 == DerivativeQuality::Exact ? DerivativeQuality::Exact : weakest(q1, DerivativeQuality::Piecewise);
    return DerivativeQuality::None;
}

namespace {

// How the default second derivative of an n-ary node in inputs s and t is
// formed: zero, or the node itself with the directions in inputs s and t.
enum class NarySecond { None, Zero, Bilinear };

NarySecond nary_second(const NaryOperator& G, int s, int t) noexcept
{
    const int m = G.num_inputs();
    if (s < 0 || t < 0 || s >= m || t >= m) return NarySecond::None;
    if (!G.depends_on(s) || !G.depends_on(t) || G.is_affine()) return NarySecond::Zero;
    if (s == t) return G.is_linear_in(s) ? NarySecond::Zero : NarySecond::None;
    return G.is_linear_in(s) && G.is_linear_in(t) ? NarySecond::Bilinear : NarySecond::None;
}

void require_nary_second(const NaryOperator& G, int s, int t, const char* what)
{
    if (!G.has_second_derivative(s, t))
        throw TypeError(G.name() + ": " + what + ": no second derivative in inputs " + std::to_string(s) + " and " +
                        std::to_string(t));
}

} // namespace

bool NaryOperator::has_second_derivative(int s, int t) const noexcept
{
    return nary_second(*this, s, t) != NarySecond::None;
}

void NaryOperator::apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& u, Form& y) const
{
    require_nary_second(*this, s, t, "apply_second_derivative");
    if (nary_second(*this, s, t) != NarySecond::Bilinear) {
        y.fill(0);
        return;
    }
    std::vector<const Form*> xs = x;
    xs.at(static_cast<std::size_t>(s)) = &v;
    xs.at(static_cast<std::size_t>(t)) = &u;
    apply(xs, y);
}

void NaryOperator::apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                                     const Form& w, Form& z) const
{
    require_nary_second(*this, s, t, "apply_second_derivative_transpose");
    if (nary_second(*this, s, t) != NarySecond::Bilinear) {
        z.fill(0);
        return;
    }
    std::vector<const Form*> xs = x;
    xs.at(static_cast<std::size_t>(s)) = &v;
    derivative(t, xs)->apply_transpose(w, z);
}

Expr NaryOperator::operator()(const std::vector<Expr>& inputs) const
{
    if (static_cast<int>(inputs.size()) != num_inputs())
        throw TypeError(name() + ": expected " + std::to_string(num_inputs()) + " inputs, got " +
                        std::to_string(inputs.size()));
    ExprNode n;
    n.kind = NodeKind::Nary;
    n.nary = shared_from_this();
    n.space = range();
    for (std::size_t s = 0; s < inputs.size(); ++s) {
        require(inputs[s], "NaryOperator node");
        require_type(input(static_cast<int>(s)), inputs[s], name(), ("input " + std::to_string(s)).c_str());
        n.inputs.push_back(inputs[s].node());
    }
    n.name = name();
    return make(std::move(n));
}

Expr operator+(const Expr& x, const Expr& y) { return combination({1, 1}, {x, y}, "+"); }
Expr operator-(const Expr& x, const Expr& y) { return combination({1, -1}, {x, y}, "-"); }
Expr operator-(const Expr& x) { return combination({-1}, {x}, "-"); }
Expr operator*(Scalar a, const Expr& x) { return combination({a}, {x}, "scale"); }
Expr operator*(const Expr& x, Scalar a) { return a * x; }
Expr operator/(const Expr& x, Scalar a) { return (Scalar(1) / a) * x; }
Expr operator*(const Expr& x, const Expr& y) { return binary(PointwiseBinary::Multiply, x, y, "multiply"); }
Expr operator/(const Expr& x, const Expr& y) { return binary(PointwiseBinary::Divide, x, y, "divide"); }
Expr operator+(const Expr& x, Scalar c) { return x + constant_of(x.space(), c); }
Expr operator+(Scalar c, const Expr& x) { return x + c; }
Expr operator-(const Expr& x, Scalar c) { return x + (-c); }
Expr operator-(Scalar c, const Expr& x) { return constant_of(x.space(), c) - x; }
Expr operator/(Scalar c, const Expr& x) { return constant_of(x.space(), c) / x; }

namespace pointwise {
Expr exp(const Expr& x) { return unary(x, PointwiseFunction::Exp); }
Expr log(const Expr& x) { return unary(x, PointwiseFunction::Log); }
Expr sqrt(const Expr& x) { return unary(x, PointwiseFunction::Sqrt); }
Expr sin(const Expr& x) { return unary(x, PointwiseFunction::Sin); }
Expr cos(const Expr& x) { return unary(x, PointwiseFunction::Cos); }
Expr tan(const Expr& x) { return unary(x, PointwiseFunction::Tan); }
Expr asin(const Expr& x) { return unary(x, PointwiseFunction::Asin); }
Expr acos(const Expr& x) { return unary(x, PointwiseFunction::Acos); }
Expr atan(const Expr& x) { return unary(x, PointwiseFunction::Atan); }
Expr sinh(const Expr& x) { return unary(x, PointwiseFunction::Sinh); }
Expr cosh(const Expr& x) { return unary(x, PointwiseFunction::Cosh); }
Expr tanh(const Expr& x) { return unary(x, PointwiseFunction::Tanh); }
Expr abs(const Expr& x) { return unary(x, PointwiseFunction::Abs); }
Expr sign(const Expr& x) { return unary(x, PointwiseFunction::Sign); }
Expr step(const Expr& x) { return unary(x, PointwiseFunction::Step); }
Expr pow(const Expr& x, Real p) { return (*PointwiseMap::power(require(x, "pow")->space, p))(x); }
Expr pow(const Expr& x, const Expr& y) { return binary(PointwiseBinary::Power, x, y, "pow"); }
Expr atan2(const Expr& y, const Expr& x) { return binary(PointwiseBinary::Atan2, y, x, "atan2"); }
Expr min(const Expr& x, const Expr& y) { return binary(PointwiseBinary::Min, x, y, "min"); }
Expr max(const Expr& x, const Expr& y) { return binary(PointwiseBinary::Max, x, y, "max"); }
} // namespace pointwise

namespace valuewise {
Expr exp(const Expr& x) { return unary_values(x, PointwiseFunction::Exp); }
Expr log(const Expr& x) { return unary_values(x, PointwiseFunction::Log); }
Expr sqrt(const Expr& x) { return unary_values(x, PointwiseFunction::Sqrt); }
Expr sin(const Expr& x) { return unary_values(x, PointwiseFunction::Sin); }
Expr cos(const Expr& x) { return unary_values(x, PointwiseFunction::Cos); }
Expr tan(const Expr& x) { return unary_values(x, PointwiseFunction::Tan); }
Expr asin(const Expr& x) { return unary_values(x, PointwiseFunction::Asin); }
Expr acos(const Expr& x) { return unary_values(x, PointwiseFunction::Acos); }
Expr atan(const Expr& x) { return unary_values(x, PointwiseFunction::Atan); }
Expr sinh(const Expr& x) { return unary_values(x, PointwiseFunction::Sinh); }
Expr cosh(const Expr& x) { return unary_values(x, PointwiseFunction::Cosh); }
Expr tanh(const Expr& x) { return unary_values(x, PointwiseFunction::Tanh); }
Expr abs(const Expr& x) { return unary_values(x, PointwiseFunction::Abs); }
Expr sign(const Expr& x) { return unary_values(x, PointwiseFunction::Sign); }
Expr step(const Expr& x) { return unary_values(x, PointwiseFunction::Step); }
Expr pow(const Expr& x, Real p) { return Arith{true}.pow(x, p); }
Expr pow(const Expr& x, const Expr& y) { return binary(PointwiseBinary::Power, x, y, "pow", true); }
Expr multiply(const Expr& x, const Expr& y) { return binary(PointwiseBinary::Multiply, x, y, "multiply", true); }
Expr divide(const Expr& x, const Expr& y) { return binary(PointwiseBinary::Divide, x, y, "divide", true); }
Expr divide(Scalar c, const Expr& x) { return divide(values_constant_of(x.space(), c), x); }
Expr atan2(const Expr& y, const Expr& x) { return binary(PointwiseBinary::Atan2, y, x, "atan2", true); }
Expr min(const Expr& x, const Expr& y) { return binary(PointwiseBinary::Min, x, y, "min", true); }
Expr min(const Expr& x, Scalar c) { return min(x, values_constant_of(x.space(), c)); }
Expr max(const Expr& x, const Expr& y) { return binary(PointwiseBinary::Max, x, y, "max", true); }
Expr max(const Expr& x, Scalar c) { return max(x, values_constant_of(x.space(), c)); }
Expr plus(const Expr& x, Scalar c) { return x + values_constant_of(x.space(), c); }
} // namespace valuewise

// ---------------------------------------------------------------- graph

namespace {

// Polynomial degrees of a node in the arguments: a set of monomials (one
// degree per argument), or "nonlinear".
struct Poly {
    bool nonlinear = false;
    std::set<std::vector<int>> monos;
};

Poly product(const Poly& a, const Poly& b)
{
    Poly r;
    if (a.nonlinear || b.nonlinear) {
        r.nonlinear = true;
        return r;
    }
    for (const auto& x : a.monos)
        for (const auto& y : b.monos) {
            std::vector<int> m(x.size());
            for (std::size_t i = 0; i < m.size(); ++i) {
                m[i] = x[i] + y[i];
                if (m[i] > 2) r.nonlinear = true;
            }
            r.monos.insert(m);
        }
    return r;
}

Poly sum(const Poly& a, const Poly& b)
{
    Poly r = a;
    r.nonlinear = a.nonlinear || b.nonlinear;
    r.monos.insert(b.monos.begin(), b.monos.end());
    return r;
}

bool constant_poly(const Poly& p)
{
    if (p.nonlinear) return false;
    for (const auto& m : p.monos)
        for (int d : m)
            if (d) return false;
    return true;
}

int total(const std::vector<int>& m)
{
    int t = 0;
    for (int d : m) t += d;
    return t;
}

// ---------------------------------------------------------------- fusion

// Whether pointwise values make sense on V (0-forms and n-forms of the domain).
bool pointwise_space(const SpacePtr& V)
{
    if (!V || V->is_boundary()) return false;
    const int k = V->type().degree;
    return k == 0 || k == V->manifold().dimension();
}

// How a node joins a fused chain: a linear combination (any domain space;
// of other degrees than 0 and n only inside a value-wise chain) fits every
// chain; a built-in pointwise operation acts on
// densities (0-forms and n-forms), a value-wise one on values (any degree),
// and a chain holds one of the two kinds. Nodes with a linearization rule
// of their own stay out.
enum class FuseMode { None, Linear, Density, Values };

FuseMode fuse_mode(const ExprNode& n)
{
    if (n.rule || !n.space || n.space->is_boundary()) return FuseMode::None;
    switch (n.kind) {
    case NodeKind::Combination: return FuseMode::Linear;
    case NodeKind::Pointwise:
        if (n.on_values) return FuseMode::Values;
        return pointwise_space(n.space) ? FuseMode::Density : FuseMode::None;
    case NodeKind::Nonlinear: {
        const auto* p = dynamic_cast<const PointwiseMap*>(n.nonlinear.get());
        if (!p || p->builtin() == -1) return FuseMode::None;
        if (p->is_on_values()) return FuseMode::Values;
        return pointwise_space(n.space) ? FuseMode::Density : FuseMode::None;
    }
    default: return FuseMode::None;
    }
}

bool fusable(const ExprNode& n) { return fuse_mode(n) != FuseMode::None; }

// Replaces every chain of fusable nodes, whose inner nodes have one
// consumer and are not outputs, by one Fused node: one kernel instead of a
// kernel and a temporary form per operation. Other nodes keep their
// identity unless an input changed.
class Fuser {
public:
    explicit Fuser(const std::vector<NodePtr>& outputs)
    {
        std::unordered_set<const ExprNode*> seen;
        std::function<void(const NodePtr&)> walk = [&](const NodePtr& n) {
            if (!seen.insert(n.get()).second) return;
            std::unordered_set<const ExprNode*> distinct;
            for (const auto& c : n->inputs) distinct.insert(c.get());
            for (const auto* c : distinct) ++uses_[c];
            for (const auto& c : n->inputs) walk(c);
        };
        for (const auto& o : outputs) {
            walk(o);
            outputs_.insert(o.get());
        }
    }

    // Keeps node n a node of its own (as an output), not fused into the chain of its reader.
    void keep(const ExprNode* n) { outputs_.insert(n); }

    // What node n became (null if it was not rewritten).
    NodePtr rewritten(const ExprNode* n) const
    {
        auto it = done_.find(n);
        return it == done_.end() ? nullptr : it->second;
    }

    NodePtr rewrite(const NodePtr& n)
    {
        if (auto it = done_.find(n.get()); it != done_.end()) return it->second;
        NodePtr r;
        if (fusable(*n)) r = fuse(n);
        if (!r) r = plain(n);
        done_.emplace(n.get(), r);
        return r;
    }

private:
    // The node with rewritten inputs (itself when none changed).
    NodePtr plain(const NodePtr& n)
    {
        std::vector<NodePtr> in;
        bool changed = false;
        for (const auto& c : n->inputs) {
            in.push_back(rewrite(c));
            changed = changed || in.back() != c;
        }
        if (!changed) return n;
        ExprNode copy = *n;
        copy.inputs = std::move(in);
        return std::make_shared<const ExprNode>(std::move(copy));
    }

    struct Tape;

    // Whether c joins the chain of root; a density or value-wise node fixes
    // the kind of the chain.
    bool absorbed(const NodePtr& root, const NodePtr& c, Tape& t) const
    {
        const FuseMode m = fuse_mode(*c);
        if (m == FuseMode::None || outputs_.count(c.get()) || !c->space->same_type_as(*root->space)) return false;
        if (m != FuseMode::Linear && t.mode != FuseMode::Linear && m != t.mode) return false;
        auto it = uses_.find(c.get());
        if (it == uses_.end() || it->second != 1) return false;
        if (m != FuseMode::Linear) t.mode = m;
        return true;
    }

    struct Tape {
        FuseMode mode = FuseMode::Linear;
        std::vector<detail::FusedInstruction> code;
        std::vector<const ExprNode*> leaves;
        std::vector<NodePtr> leaf_nodes;
        std::vector<bool> busy;
        int peak = 0;
        bool overflow = false;
        int alloc()
        {
            for (std::size_t r = 0; r < busy.size(); ++r)
                if (!busy[r]) {
                    busy[r] = true;
                    return static_cast<int>(r);
                }
            busy.push_back(true);
            peak = std::max(peak, static_cast<int>(busy.size()));
            return static_cast<int>(busy.size()) - 1;
        }
        void release(int r) { busy[static_cast<std::size_t>(r)] = false; }
        void push(detail::FusedInstruction t)
        {
            code.push_back(t);
            if (static_cast<int>(code.size()) > detail::fused_max_instructions) overflow = true;
        }
    };

    int emit(const NodePtr& root, const NodePtr& n, bool is_root, Tape& t)
    {
        using I = detail::FusedInstruction;
        if (!is_root && !absorbed(root, n, t)) {
            int k = 0;
            while (k < static_cast<int>(t.leaves.size()) && t.leaves[static_cast<std::size_t>(k)] != n.get()) ++k;
            if (k == static_cast<int>(t.leaves.size())) {
                t.leaves.push_back(n.get());
                t.leaf_nodes.push_back(n);
            }
            const int r = t.alloc();
            t.push(I{I::Leaf, k, r, 0, 0, 0});
            return r;
        }
        ++inner_;
        switch (n->kind) {
        case NodeKind::Combination: {
            const int r = emit(root, n->inputs[0], false, t);
            if (n->coeffs[0] != Scalar(1)) t.push(I{I::Scale, 0, r, r, 0, n->coeffs[0]});
            for (std::size_t s = 1; s < n->inputs.size(); ++s) {
                const int q = emit(root, n->inputs[s], false, t);
                t.push(I{I::AddScaled, 0, r, q, 0, n->coeffs[s]});
                t.release(q);
            }
            return r;
        }
        case NodeKind::Pointwise: {
            const int a = emit(root, n->inputs[0], false, t);
            const int b = emit(root, n->inputs[1], false, t);
            t.push(I{I::Binary, static_cast<int>(n->binop), a, a, b, 0});
            t.release(b);
            return a;
        }
        default: { // a built-in PointwiseMap
            const auto* p = dynamic_cast<const PointwiseMap*>(n->nonlinear.get());
            if (!p) throw Error("fusion: node " + n->name + " of kind " + std::to_string(static_cast<int>(n->kind)) + " is not pointwise");
            const int a = emit(root, n->inputs[0], false, t);
            if (p->builtin() == -2)
                t.push(I{I::Power, 0, a, a, 0, p->exponent()});
            else
                t.push(I{I::Unary, p->builtin(), a, a, 0, 0});
            return a;
        }
        }
    }

    NodePtr fuse(const NodePtr& root)
    {
        Tape t;
        t.mode = fuse_mode(*root);
        inner_ = 0;
        const int result = emit(root, root, true, t);
        if (inner_ < 2 || t.overflow || t.peak > detail::fused_max_registers ||
            static_cast<int>(t.leaves.size()) > detail::fused_max_leaves)
            return nullptr;
        // Linear combinations of other degrees fuse only into value-wise chains.
        if (t.mode == FuseMode::Linear && !pointwise_space(root->space)) return nullptr;
        ExprNode n;
        n.kind = NodeKind::Fused;
        n.space = root->space;
        n.name = "fused " + root->name;
        for (const auto& leaf : t.leaf_nodes) n.inputs.push_back(rewrite(leaf));
        n.fused = std::make_shared<const detail::FusedKernel>(root->space, std::move(t.code),
                                                              static_cast<int>(t.leaves.size()), t.peak, result,
                                                              n.name, t.mode == FuseMode::Values);
        return std::make_shared<const ExprNode>(std::move(n));
    }

    std::unordered_map<const ExprNode*, int> uses_;
    std::unordered_set<const ExprNode*> outputs_;
    std::unordered_map<const ExprNode*, NodePtr> done_;
    int inner_ = 0;
};


} // namespace


namespace {

using Impl = ComposedOperator::Impl;

// The evaluation of operators built without ComposedOptions::evaluation:
// the PETSc option -declib_kernels pernode|compiled, Compiled without it.
Evaluation default_evaluation()
{
    char buf[32] = {0};
    PetscBool set = PETSC_FALSE;
    DECLIB_PETSC(PetscOptionsGetString(nullptr, nullptr, "-declib_kernels", buf, sizeof buf, &set));
    if (!set) return Evaluation::Compiled;
    const std::string v(buf);
    if (v == "compiled") return Evaluation::Compiled;
    if (v == "pernode") return Evaluation::PerNode;
    throw Error("-declib_kernels: expected pernode or compiled, got " + v);
}

// Whether a compiled graph runs the chain of kernels of an operator into V
// (LinearOperator::kernel_chain()) or its matrices: the PETSc option
// -declib_chains auto|always|never. Auto runs the chains except on host
// backends in 3D with walls: the closure rows of a wall are a large part of
// a 3D grid, and the matrices are faster there than the kernels
// (tools/studies/stencil-dsl/results-step7c.txt).
bool chain_pays(const FormSpace& V)
{
    char buf[32] = {0};
    PetscBool set = PETSC_FALSE;
    DECLIB_PETSC(PetscOptionsGetString(nullptr, nullptr, "-declib_chains", buf, sizeof buf, &set));
    const std::string v = set ? std::string(buf) : std::string("auto");
    if (v == "always") return true;
    if (v == "never") return false;
    if (v != "auto") throw Error("-declib_chains: expected auto, always or never, got " + v);
    if (!std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>) return true;
    PetscInt dim = 0;
    DMBoundaryType b[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
    DECLIB_PETSC(DMGetDimension(V.dm(), &dim));
    DECLIB_PETSC(DMStagGetBoundaryTypes(V.dm(), &b[0], &b[1], &b[2]));
    bool walls = false;
    for (PetscInt a = 0; a < dim; ++a) walls = walls || b[a] != DM_BOUNDARY_PERIODIC;
    return dim < 3 || !walls;
}

// Whether p has no kernel for a derivative that stores its partials, whose direct form may have one.
bool refuses_stored(const ir::CompiledProgram& p)
{
    const auto& steps = p.program.steps();
    for (std::size_t s = 0; s < steps.size(); ++s)
        if (steps[s].stored && (p.too_long || !p.lowered[s])) return true;
    return false;
}

// Evaluation::Compiled: lowers the graph and builds its kernels, once.
// Collective on the communicator of the output space.
void ensure_compiled(const Impl& g)
{
    if (g.evaluation != Evaluation::Compiled || g.compile_tried) return;
    g.compile_tried = true;
    const auto self = g.self.lock();
    if (!self) return;
    DM dm = g.nodes[static_cast<std::size_t>(g.out)]->space->dm();
    const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(dm));
    const auto kernels = [&](bool keep_partials) {
        ir::Program prog = ir::lower(*self, false, keep_partials);
        for (const auto& [node, sc] : g.schedule)
            prog.set_schedule(node, sc == Schedule::Inline        ? ir::Schedule::Inline
                                    : sc == Schedule::Materialize ? ir::Schedule::Materialize
                                    : sc == Schedule::Buffer      ? ir::Schedule::Buffer
                                                                  : ir::Schedule::Auto);
        return ir::compile(std::move(prog), comm);
    };
    // The derivatives store their partials, for the next application at the same state.
    const bool keep = ir::keeps_partials();
    g.compiled = kernels(keep);
    if (keep && refuses_stored(*g.compiled)) g.compiled = kernels(false);
    g.compiled->tile = g.row_tile;
    if (g.compiled->origin == ir::Origin::Fallback && g.compiled->kernel.size() > 0 &&
        g.compiled->message != "no step has a kernel")
        DECLIB_PETSC(PetscPrintf(comm, "DecLib++: %s: no generated kernels (%s); evaluating node by node\n",
                                 g.name.c_str(), g.compiled->message.c_str()));
    // Linear operators that are chains of kernels.
    g.chains.assign(g.nodes.size(), nullptr);
    const auto& steps = g.compiled->program.steps();
    for (std::size_t s = 0; s < steps.size(); ++s) {
        const auto i = static_cast<std::size_t>(steps[s].node);
        if (g.nodes[i]->kind != NodeKind::Linear || steps[s].lowered) continue;
        const ComposedPtr chain = g.nodes[i]->linear->kernel_chain(false);
        if (!chain) continue;
        if (!chain_pays(*g.nodes[i]->space)) {
            g.compiled->reason[s] = "its matrices, chosen over its chain of kernels: -declib_chains";
            continue;
        }
        ensure_compiled(chain->impl());
        const auto& c = chain->impl().compiled;
        // Its nodes have no other evaluation: only a chain with every kernel is used.
        if (c && c->origin != ir::Origin::Fallback && c->grouped() &&
            c->kernels() == static_cast<int>(c->program.steps().size()))
            g.chains[i] = chain;
    }
}

// Forms handed out by space and returned when dead, so that nodes whose
// values do not overlap in time share storage.
class Pool {
public:
    Form* take(const SpacePtr& V)
    {
        auto& f = free_[V.get()];
        if (!f.empty()) {
            Form* p = f.back();
            f.pop_back();
            return p;
        }
        own_.push_back(std::make_unique<Form>(V->zeros()));
        space_.push_back(V.get());
        return own_.back().get();
    }
    void give(Form* p)
    {
        if (!p) return;
        for (std::size_t i = 0; i < own_.size(); ++i)
            if (own_[i].get() == p) {
                free_[space_[i]].push_back(p);
                return;
            }
    }
    [[nodiscard]] std::size_t size() const noexcept { return own_.size(); }

private:
    std::vector<std::unique_ptr<Form>> own_;
    std::vector<const FormSpace*> space_;
    std::unordered_map<const FormSpace*, std::vector<Form*>> free_;
};

// The last node reading each node's value (N for outputs, -1 for none).
std::vector<int> last_use(const Impl& g)
{
    std::vector<int> last(g.nodes.size(), -1);
    for (std::size_t i = 0; i < g.nodes.size(); ++i)
        for (int c : g.inputs[i]) last[static_cast<std::size_t>(c)] = std::max(last[static_cast<std::size_t>(c)], static_cast<int>(i));
    for (int o : g.outs) last[static_cast<std::size_t>(o)] = static_cast<int>(g.nodes.size());
    return last;
}

// The nodes 0 to N - 1 in the order in which they are evaluated: those not in `order` (all of them if it is
// empty) in their own, then `order`.
std::vector<int> visits(std::size_t N, const std::vector<int>& order)
{
    std::vector<bool> listed(N, false);
    for (int i : order) listed[static_cast<std::size_t>(i)] = true;
    std::vector<int> v;
    for (std::size_t i = 0; i < N; ++i)
        if (!listed[i]) v.push_back(static_cast<int>(i));
    v.insert(v.end(), order.begin(), order.end());
    return v;
}

// Whether node kind k reads its inputs' values beyond its own evaluation
// (its local derivatives hold them by reference).
bool keeps_inputs(NodeKind k)
{
    return k == NodeKind::Bilinear || k == NodeKind::Nonlinear || k == NodeKind::Pointwise || k == NodeKind::Fused ||
           k == NodeKind::Nary;
}

// The values of every node at one point. Nodes share storage when their
// values do not overlap in time, except outputs and the nodes in `pinned`;
// the boundary data and exterior values of the earlier value are cleared
// before a node is evaluated (evaluate()).
struct Workspace {
    Pool pool;
    std::vector<Form*> own;
    std::vector<const Form*> val;
    std::vector<bool> pins;
    bool any_pinned = false;
    std::vector<int> visit;    // the nodes in the order in which they are evaluated
    bool group_layout = false; // storage laid out for the group kernels of g.compiled

    // `at_least` (by node, optional): keep the node's storage until that node
    // has been evaluated (a group kernel reads and writes all the values of
    // its group at its last node). `order` (optional): the order in which the
    // nodes are evaluated, that of the graph by default.
    Workspace(const Impl& g, const std::vector<bool>& pinned, const std::vector<int>* at_least = nullptr,
              const std::vector<int>& order = {})
        : pins(pinned), visit(visits(g.nodes.size(), order))
    {
        const std::size_t N = g.nodes.size();
        own.assign(N, nullptr);
        val.assign(N, nullptr);
        for (bool p : pinned) any_pinned = any_pinned || p;
        std::vector<int> turn(N + 1); // when each node is evaluated; the outputs live to the end
        for (std::size_t k = 0; k < N; ++k) turn[static_cast<std::size_t>(visit[k])] = static_cast<int>(k);
        turn[N] = static_cast<int>(N);
        std::vector<int> last(N, -1); // the turn of the last node that reads each value
        for (std::size_t i = 0; i < N; ++i)
            for (int c : g.inputs[i]) last[static_cast<std::size_t>(c)] = std::max(last[static_cast<std::size_t>(c)], turn[i]);
        for (int o : g.outs) last[static_cast<std::size_t>(o)] = turn[N];
        if (at_least)
            for (std::size_t i = 0; i < N; ++i)
                if ((*at_least)[i] >= 0) last[i] = std::max(last[i], turn[static_cast<std::size_t>((*at_least)[i])]);
        std::vector<std::vector<int>> dies(N);
        for (std::size_t i = 0; i < N; ++i)
            if (!pinned[i] && last[i] < static_cast<int>(N)) dies[static_cast<std::size_t>(std::max(last[i], turn[i]))].push_back(static_cast<int>(i));
        for (std::size_t k = 0; k < N; ++k) {
            const auto i = static_cast<std::size_t>(visit[k]);
            const ExprNode& n = *g.nodes[i];
            if (n.kind == NodeKind::Parameter)
                val[i] = n.form;
            else if (n.kind != NodeKind::Argument)
                val[i] = own[i] = pool.take(n.space);
            // Storage freed after node i is evaluated, never while it reads it.
            for (int d : dies[k]) pool.give(own[static_cast<std::size_t>(d)]);
        }
    }

    // Lays out the storage for the group kernels: every value a group reads
    // or writes lives until the group's last node, where its kernel runs.
    void lay_out_groups(const Impl& g)
    {
        const ir::CompiledProgram& c = *g.compiled;
        std::vector<int> at_least(g.nodes.size(), -1);
        const std::vector<int> order = visits(g.nodes.size(), c.node_order);
        std::vector<int> turn(order.size());
        for (std::size_t k = 0; k < order.size(); ++k) turn[static_cast<std::size_t>(order[k])] = static_cast<int>(k);
        const auto keep = [&](int node, int until) {
            int& a = at_least[static_cast<std::size_t>(node)];
            if (a < 0 || turn[static_cast<std::size_t>(until)] > turn[static_cast<std::size_t>(a)]) a = until;
        };
        const auto& fields = c.program.fields();
        for (std::size_t k = 0; k < c.plan.groups.size(); ++k) {
            const int T = c.last_node[k];
            const ir::Group& G = c.plan.groups[k];
            for (int s : G.steps) {
                const ir::Step& st = c.program.steps()[static_cast<std::size_t>(s)];
                keep(st.node, T);
                // Its reductions run with the group's kernel and read their step's inputs then.
                if (!st.reductions.empty())
                    for (int f : st.inputs) {
                        const int node = fields[static_cast<std::size_t>(f)].node;
                        if (node >= 0) keep(node, T);
                    }
            }
            for (const auto& [f, r] : G.reads) {
                const int node = fields[static_cast<std::size_t>(f)].node;
                if (node >= 0) keep(node, T);
            }
        }
        *this = Workspace(g, pins, &at_least, c.node_order);
        group_layout = true;
    }

    void evaluate(const Impl& g, const std::vector<const Form*>& args)
    {
        ensure_compiled(g);
        // Evaluations that keep every node's value (pins) run node kernels,
        // compiled the first time one needs them.
        const bool groups = !any_pinned && g.compiled && g.compiled->grouped();
        if (any_pinned && g.compiled) g.compiled->ensure_step_kernels();
        if (groups && !group_layout) lay_out_groups(g);
        for (int node : visit) {
            const auto i = static_cast<std::size_t>(node);
            const ExprNode& n = *g.nodes[i];
            const auto& in = g.inputs[i];
            // Shared storage: no data of an earlier node (a node that writes data writes them;
            // a group kernel that does starts from none, CompiledProgram::launch()).
            const auto starts_clear = [&] {
                if (!groups || i >= g.compiled->group_of_node.size() || g.compiled->group_of_node[i] < 0) return false;
                const ir::Program& p = g.compiled->program;
                const auto& st = p.steps()[static_cast<std::size_t>(g.compiled->step_of_node[i])];
                return p.field(st.output).written_outside;
            };
            if (own[i] && own[i]->has_data() && !starts_clear()) own[i]->clear_data();
            if (n.kind == NodeKind::Argument) {
                val[i] = args[static_cast<std::size_t>(g.arg_of[i])];
                continue;
            }
            if (n.kind == NodeKind::Parameter) continue;
            if (groups && i < g.compiled->group_of_node.size() && g.compiled->group_of_node[i] >= 0) {
                const int k = g.compiled->group_of_node[i];
                if (static_cast<int>(i) == g.compiled->last_node[static_cast<std::size_t>(k)])
                    g.compiled->run_group(k, val, own);
                continue;
            }
            std::vector<const Form*> x;
            for (int c : in) x.push_back(val[static_cast<std::size_t>(c)]);
            if (g.compiled && g.compiled->run(static_cast<int>(i), x, *own[i])) continue;
            if (g.compiled && g.chains[i]) {
                g.chains[i]->apply(*x[0], *own[i]);
                continue;
            }
            detail::apply_node(n, x, *own[i]);
        }
    }
};

// The nodes whose values the local derivatives read.
std::vector<bool> linearization_pins(const Impl& g)
{
    std::vector<bool> pinned(g.nodes.size(), false);
    for (std::size_t i = 0; i < g.nodes.size(); ++i)
        if (keeps_inputs(g.nodes[i]->kind))
            for (int c : g.inputs[i]) pinned[static_cast<std::size_t>(c)] = true;
    return pinned;
}

// Data of the nodes (natural boundary data and exterior values, see
// LinearOperator): whether node n reads those of input s, writes those of
// its result, and has derivatives (adjoint: transposes) that carry them.
bool node_reads_data(const ExprNode& n, int s)
{
    switch (n.kind) {
    case NodeKind::Linear: return n.linear->reads_boundary_data() || n.linear->reads_exterior_values();
    case NodeKind::Bilinear: return n.bilinear->reads_data(s);
    case NodeKind::Nonlinear: return n.nonlinear->reads_data();
    case NodeKind::Nary: return n.nary->reads_data(s);
    default: return false;
    }
}

bool node_writes_data(const ExprNode& n)
{
    switch (n.kind) {
    case NodeKind::Linear: return n.linear->writes_boundary_data() || n.linear->writes_exterior_values();
    case NodeKind::Bilinear: return n.bilinear->writes_data();
    case NodeKind::Nonlinear: return n.nonlinear->writes_data();
    case NodeKind::Nary: return n.nary->writes_data();
    default: return false;
    }
}

bool node_data_derivative(const ExprNode& n, int s, bool adjoint)
{
    switch (n.kind) {
    case NodeKind::Linear: return !adjoint || n.linear->has_data_transpose();
    case NodeKind::Bilinear: return n.bilinear->has_data_derivative(s);
    case NodeKind::Nonlinear: return n.nonlinear->has_data_derivative();
    case NodeKind::Nary: return n.nary->has_data_derivative(s);
    default: return true;
    }
}

// The first node of g that reads data depending on the arguments (they
// enter where a node injects an argument-dependent input as data, and flow
// on through nodes that read and write data) and has no derivative or no
// transpose in them; null if none (see check_data_paths()).
const ExprNode* data_offender(const ComposedOperator::Impl& g)
{
    const std::size_t N = g.nodes.size();
    std::vector<char> dep(N, 0), dact(N, 0);
    for (std::size_t i = 0; i < N; ++i) {
        const ExprNode& n = *g.nodes[i];
        if (n.kind == NodeKind::Argument) {
            dep[i] = 1;
            continue;
        }
        const auto& in = g.inputs[i];
        for (std::size_t s = 0; s < in.size(); ++s) {
            const auto c = static_cast<std::size_t>(in[s]);
            const int si = static_cast<int>(s);
            dep[i] = dep[i] || dep[c];
            if (n.kind == NodeKind::Nary && dep[c] && n.nary->injects_data(si)) dact[i] = 1;
            if (!dact[c] || !node_reads_data(n, si)) continue;
            if (!node_data_derivative(n, si, false) || !node_data_derivative(n, si, true)) return &n;
            if (node_writes_data(n)) dact[i] = 1;
        }
    }
    return nullptr;
}

// Whether output node `out` depends on argument j also through boundary data or exterior values that a node derives
// from the values of its inputs and another one reads (a product of the nodes' matrices, which hold owned values only,
// leaves that part out), and whether its own data depend on the values of argument j.
struct DataPaths {
    bool through = false, own = false;
};

DataPaths data_paths(const ComposedOperator::Impl& g, std::size_t out, int j)
{
    std::vector<char> dep(out + 1, 0), dact(out + 1, 0), through(out + 1, 0);
    for (std::size_t i = 0; i <= out; ++i) {
        const ExprNode& n = *g.nodes[i];
        if (n.kind == NodeKind::Argument) {
            dep[i] = g.arg_of[i] == j;
            continue;
        }
        for (std::size_t s = 0; s < g.inputs[i].size(); ++s) {
            const auto c = static_cast<std::size_t>(g.inputs[i][s]);
            const int si = static_cast<int>(s);
            if (!dep[c] || (n.kind == NodeKind::Nary && !n.nary->depends_on(si))) continue;
            dep[i] = 1;
            through[i] = through[i] || through[c];
            if (n.kind == NodeKind::Combination) dact[i] = dact[i] || dact[c];
            if (n.kind == NodeKind::Nary && n.nary->injects_data(si)) dact[i] = 1;
            if (!dact[c] || !node_reads_data(n, si)) continue;
            through[i] = 1;
            if (node_writes_data(n)) dact[i] = 1;
        }
    }
    return {through[out] != 0, dact[out] != 0};
}

// An output of the graph: the values and the data of the node.
void copy_output(const Form& src, Form& dst)
{
    DECLIB_PETSC(VecCopy(src.global_vec(), dst.global_vec()));
    dst.clear_data();
    if (src.has_data()) dst.add_data(1, src);
}

// What the nodes of a graph do with data: whether one reads or writes
// them, and whether every node that does has derivatives (transposes) that
// carry them.
struct GraphData {
    bool reads = false, writes = false, derivative = true;
};

GraphData graph_data(const ComposedOperator::Impl& g)
{
    GraphData d;
    for (const auto& np : g.nodes) {
        const ExprNode& n = *np;
        if (n.kind == NodeKind::Argument || n.kind == NodeKind::Parameter) continue;
        bool touches = node_writes_data(n);
        for (std::size_t s = 0; s < n.inputs.size(); ++s)
            if (node_reads_data(n, static_cast<int>(s))) {
                d.reads = true;
                touches = true;
                if (!node_data_derivative(n, static_cast<int>(s), true)) d.derivative = false;
            }
        if (node_writes_data(n)) {
            d.writes = true;
            for (std::size_t s = 0; s < n.inputs.size(); ++s)
                if (!node_data_derivative(n, static_cast<int>(s), true)) d.derivative = false;
        }
        (void)touches;
    }
    return d;
}

using detail::has_data_cells;

// The derivative of node n with respect to input s at x (one form per input
// of n) with rule r (Exact, Piecewise or Approximate), as Linearizer::build
// forms it.
OpPtr local_derivative(const ExprNode& n, int s, const std::vector<const Form*>& x, Linearization r)
{
    switch (n.kind) {
    case NodeKind::Linear: return n.linear;
    case NodeKind::Bilinear:
        if (s == 0)
            return r == Linearization::Exact       ? n.bilinear->exact_jacobian_left(*x[0], *x[1])
                   : r == Linearization::Piecewise ? n.bilinear->piecewise_jacobian_left(*x[0], *x[1])
                                                   : n.bilinear->approximate_jacobian_left(*x[0], *x[1]);
        return r == Linearization::Exact       ? n.bilinear->exact_jacobian_right(*x[0], *x[1])
               : r == Linearization::Piecewise ? n.bilinear->piecewise_jacobian_right(*x[0], *x[1])
                                               : n.bilinear->approximate_jacobian_right(*x[0], *x[1]);
    case NodeKind::Nonlinear:
        return r == Linearization::Exact       ? n.nonlinear->jacobian(*x[0])
               : r == Linearization::Piecewise ? n.nonlinear->piecewise_jacobian(*x[0])
                                               : n.nonlinear->approximate_jacobian(*x[0]);
    case NodeKind::Pointwise: return n.binary->jacobian(s, *x[0], *x[1]);
    case NodeKind::Nary:
        return r == Linearization::Exact       ? n.nary->derivative(s, x)
               : r == Linearization::Piecewise ? n.nary->piecewise_derivative(s, x)
                                               : n.nary->approximate_derivative(s, x);
    default: break;
    }
    throw Error("local_derivative: node " + n.name + " has no local derivative operator");
}

// A local derivative of a node with respect to one input: an operator, a
// scalar (linear combinations), or nothing.
struct Local {
    OpPtr op;
    Scalar c = 0;
    bool scalar = false;
    [[nodiscard]] bool none() const { return !op && !scalar; }
};

// The zero operator between two spaces.
class Zero final : public LinearOperator {
public:
    Zero(SpacePtr d, SpacePtr r) : d_(std::move(d)), r_(std::move(r)) {}
    const SpacePtr& domain() const noexcept override { return d_; }
    const SpacePtr& range() const noexcept override { return r_; }
    void apply(const Form&, Form& y) const override { y.fill(0); }
    void apply_transpose(const Form&, Form& x) const override { x.fill(0); }
    Mat assemble(MatType type) const override
    {
        const Form x = d_->zeros(), y = r_->zeros();
        PetscInt m, n;
        DECLIB_PETSC(VecGetLocalSize(y.global_vec(), &m));
        DECLIB_PETSC(VecGetLocalSize(x.global_vec(), &n));
        Mat A;
        DECLIB_PETSC(MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(x.global_vec())), &A));
        DECLIB_PETSC(MatSetSizes(A, m, n, PETSC_DETERMINE, PETSC_DETERMINE));
        DECLIB_PETSC(MatSetType(A, type));
        DECLIB_PETSC(MatSetPreallocationCOO(A, 0, nullptr, nullptr));
        DECLIB_PETSC(MatSetValuesCOO(A, nullptr, INSERT_VALUES));
        return A;
    }
    Mat assemble_transpose(MatType type) const override { return Zero(r_, d_).assemble(type); }
    std::string name() const override { return "0"; }
    bool lower(ir::NodeBuilder& b) const override { return ir::lower_zero(b); }

private:
    SpacePtr d_, r_;
};

// d fused / d leaf `which` = diag(t_which(x / m)), recomputed when a leaf changes.
class FusedJacobian final : public LinearOperator {
public:
    FusedJacobian(std::shared_ptr<const detail::FusedKernel> K, std::vector<const Form*> x, int which)
        : K_(std::move(K)), x_(std::move(x)), which_(which), d_(K_->space()->zeros())
    {
    }
    const SpacePtr& domain() const noexcept override { return K_->space(); }
    const SpacePtr& range() const noexcept override { return K_->space(); }
    void apply(const Form& x, Form& y) const override
    {
        refresh();
        DECLIB_PETSC(VecPointwiseMult(y.global_vec(), d_.global_vec(), x.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override { apply(y, x); }
    Mat assemble(MatType type) const override
    {
        refresh();
        return detail::assemble_diagonal(d_.global_vec(), type);
    }
    Mat assemble_transpose(MatType type) const override { return assemble(type); }
    bool is_diagonal() const noexcept override { return true; }
    std::string name() const override { return "D" + std::to_string(which_) + " " + K_->name(); }

protected:
    PetscObjectState cache_key() const override
    {
        PetscObjectState k = 0;
        for (const Form* f : x_) k += f->state();
        return k;
    }

private:
    void refresh() const
    {
        std::vector<PetscObjectState> s;
        for (const Form* f : x_) s.push_back(f->state());
        if (fresh_ && s == seen_) return;
        std::vector<Vec> v;
        for (const Form* f : x_) v.push_back(f->global_vec());
        K_->run(v, d_.global_vec(), which_);
        seen_ = std::move(s);
        fresh_ = true;
    }
    std::shared_ptr<const detail::FusedKernel> K_;
    std::vector<const Form*> x_;
    int which_;
    mutable Form d_;
    mutable std::vector<PetscObjectState> seen_;
    mutable bool fresh_ = false;
};

// A local derivative that the Linearizer replaces at every rebuild: the
// symbolic Jacobian is built once from these, so assembled products keep
// their symbolic phase across Newton steps.
struct SlotData {
    OpPtr op;
    std::uint64_t revision = 0;
};

class Slot final : public LinearOperator, public detail::ReadsExterior, public detail::DerivesExterior {
public:
    Slot(std::shared_ptr<SlotData> s, SpacePtr d, SpacePtr r) : s_(std::move(s)), d_(std::move(d)), r_(std::move(r)) {}
    const SpacePtr& domain() const noexcept override { return d_; }
    const SpacePtr& range() const noexcept override { return r_; }
    void apply(const Form& x, Form& y) const override { op().apply(x, y); }
    void apply_transpose(const Form& y, Form& x) const override { op().apply_transpose(y, x); }
    OpPtr pairing_adjoint() const override { return op().pairing_adjoint(); }
    Mat assemble(MatType type) const override { return op().assemble(type); }
    void assemble_into(Mat A) const override { op().assemble_into(A); }
    Mat assemble_transpose(MatType type) const override { return op().assemble_transpose(type); }
    Mat exterior_matrix(const detail::StencilOp& S, const FormSpace& from, MatType type) const override
    {
        const auto* a = dynamic_cast<const detail::ReadsExterior*>(&op());
        return a ? a->exterior_matrix(S, from, type) : nullptr;
    }
    Mat through_exterior(const detail::ReadsExterior& A, MatType type) const override
    {
        const auto* b = dynamic_cast<const detail::DerivesExterior*>(&op());
        return b ? b->through_exterior(A, type) : nullptr;
    }
    bool is_diagonal() const noexcept override { return s_->op && s_->op->is_diagonal(); }
    std::size_t symbolic_products() const noexcept override { return s_->op ? s_->op->symbolic_products() : 0; }
    std::string name() const override { return s_->op ? s_->op->name() : "slot"; }

protected:
    PetscObjectState cache_key() const override
    {
        return s_->revision + (s_->op ? s_->op->cache_key() : 0);
    }

private:
    const LinearOperator& op() const
    {
        if (!s_->op) throw Error("composed Jacobian: used before its point was evaluated");
        return *s_->op;
    }
    std::shared_ptr<SlotData> s_;
    SpacePtr d_, r_;
};

// Values, local derivatives and sweeps at one point, for one kind of
// linearization.
class Linearizer {
public:
    Linearizer(const Impl& g, Linearization kind) : g_(g), kind_(kind), ws_(g, linearization_pins(g))
    {
        if (kind == Linearization::Frozen) throw Error(g.name + ": Linearization::Frozen is not a Jacobian kind");
        const std::size_t N = g.nodes.size();
        act_.assign(N, 0);
        edge_.resize(N);
        local_.resize(N);
        slot_.resize(N);
        last_ = last_use(g);
        // Data that depend on the arguments and reach a node without a derivative in them: the exact and
        // active-branch Jacobians do not exist, the approximate one freezes the data.
        bool& freeze_data = freezes_data_;
        if (const ExprNode* bad = data_offender(g)) {
            if (kind != Linearization::Approximate)
                throw TypeError(g.name + ": node " + bad->name +
                                " reads boundary data or exterior values that depend on the arguments and has no "
                                "derivative in them; use Linearization::Approximate (which freezes the data)");
            freeze_data = true;
        }
        for (std::size_t i = 0; i < N; ++i) {
            const ExprNode& n = *g.nodes[i];
            const auto& in = g.inputs[i];
            edge_[i].assign(in.size(), false);
            local_[i].resize(in.size());
            slot_[i].resize(in.size());
            if (n.kind == NodeKind::Argument) {
                act_[i] = std::uint64_t(1) << g.arg_of[i];
                continue;
            }
            const Linearization r = rule(i);
            if (r == Linearization::Frozen) continue;
            const bool approx = r == Linearization::Approximate;
            for (std::size_t s = 0; s < in.size(); ++s) {
                const auto c = static_cast<std::size_t>(in[s]);
                if (!act_[c]) continue;
                // The approximation of a bilinear node may drop an argument.
                if (n.kind == NodeKind::Bilinear && approx &&
                    !(s == 0 ? n.bilinear->has_approximate_jacobian_left()
                             : n.bilinear->has_approximate_jacobian_right()))
                    continue;
                if (n.kind == NodeKind::Nary &&
                    (!n.nary->depends_on(static_cast<int>(s)) ||
                     (approx && !n.nary->has_approximate_derivative(static_cast<int>(s))) ||
                     (freeze_data && n.nary->injects_data(static_cast<int>(s)))))
                    continue;
                edge_[i][s] = true;
                act_[i] |= act_[c];
                if (n.kind != NodeKind::Combination && n.kind != NodeKind::Linear)
                    slot_[i][s] = std::make_shared<SlotData>();
            }
            if (act_[i] && r == Linearization::Exact && !g.exact[i])
                throw TypeError(g.name + ": node " + n.name +
                                " has no exact derivative; use Linearization::Piecewise or Linearization::Approximate");
            if (act_[i] && r == Linearization::Piecewise && !g.piecewise[i])
                throw TypeError(g.name + ": node " + n.name +
                                " has no exact derivative and no derivative of the active branch; use "
                                "Linearization::Approximate");
        }
    }

    // Evaluates the graph at args and rebuilds the local derivatives.
    void build(const std::vector<const Form*>& args)
    {
        ws_.evaluate(g_, args);
        for (std::size_t i = 0; i < g_.nodes.size(); ++i) {
            if (!act_[i] || g_.nodes[i]->kind == NodeKind::Argument) continue;
            const ExprNode& n = *g_.nodes[i];
            const auto& in = g_.inputs[i];
            const Linearization r = rule(i);
            for (std::size_t s = 0; s < in.size(); ++s) {
                Local& L = local_[i][s];
                if (!edge_[i][s]) continue;
                const auto& v = ws_.val;
                switch (n.kind) {
                case NodeKind::Linear: L.op = n.linear; break;
                case NodeKind::Combination:
                    L.scalar = true;
                    L.c = n.coeffs[s];
                    break;
                case NodeKind::Bilinear: {
                    std::vector<const Form*> x{v[in[0]], v[in[1]]};
                    L.op = local_derivative(n, static_cast<int>(s), x, r);
                    break;
                }
                case NodeKind::Nonlinear:
                    L.op = local_derivative(n, 0, {v[in[0]]}, r);
                    break;
                case NodeKind::Pointwise:
                    L.op = n.binary->jacobian(static_cast<int>(s), *v[in[0]], *v[in[1]]);
                    break;
                case NodeKind::Fused: {
                    std::vector<const Form*> x;
                    for (int c : in) x.push_back(v[static_cast<std::size_t>(c)]);
                    L.op = std::make_shared<const FusedJacobian>(n.fused, std::move(x), static_cast<int>(s));
                    break;
                }
                case NodeKind::Nary: {
                    std::vector<const Form*> x;
                    for (int c : in) x.push_back(v[static_cast<std::size_t>(c)]);
                    L.op = local_derivative(n, static_cast<int>(s), x, r);
                    break;
                }
                default: break;
                }
                if (L.none())
                    throw Error(g_.name + ": node " + n.name + " returned no derivative for input " + std::to_string(s));
                if (const auto& slot = slot_[i][s]) {
                    slot->op = L.op;
                    ++slot->revision;
                }
            }
        }
    }

    // Whether output i depends on argument j (for this kind of linearization).
    [[nodiscard]] bool depends(std::size_t i, int j) const
    {
        return (act_[static_cast<std::size_t>(g_.outs[i])] >> j) & 1u;
    }

    // y_i = sum_j (d out_i / d x_j) v_j by one forward sweep; null entries
    // of v are zero directions, null entries of y are skipped.
    void jvp(const std::vector<const Form*>& v, const std::vector<Form*>& y)
    {
        std::uint64_t seeds = 0;
        for (std::size_t j = 0; j < v.size(); ++j)
            if (v[j]) seeds |= std::uint64_t(1) << j;
        const std::size_t N = g_.nodes.size();
        std::vector<const Form*> t(N, nullptr);
        std::vector<Form*> held(N, nullptr);
        for (std::size_t i = 0; i < N; ++i) {
            if (!(act_[i] & seeds)) continue;
            if (g_.nodes[i]->kind == NodeKind::Argument) {
                t[i] = v[static_cast<std::size_t>(g_.arg_of[i])];
                continue;
            }
            Form& ti = *(held[i] = pool_.take(g_.nodes[i]->space));
            ti.clear_data();
            bool first = true;
            const auto& in = g_.inputs[i];
            for (std::size_t s = 0; s < in.size(); ++s) {
                const Form* tc = t[static_cast<std::size_t>(in[s])];
                const Local& L = local_[i][s];
                if (!tc || !edge_[i][s]) continue;
                if (L.scalar) {
                    if (first)
                        DECLIB_PETSC(VecAXPBY(ti.global_vec(), L.c, 0, tc->global_vec()));
                    else
                        ti.axpy(L.c, *tc);
                } else if (first) {
                    L.op->apply(*tc, ti);
                } else {
                    Form* sc = pool_.take(g_.nodes[i]->space);
                    sc->clear_data();
                    L.op->apply(*tc, *sc);
                    ti.axpy(1, *sc).add_data(1, *sc);
                    pool_.give(sc);
                }
                first = false;
            }
            if (first) ti.fill(0);
            t[i] = &ti;
            // Tangents no later node reads.
            for (int c : in) {
                const auto cc = static_cast<std::size_t>(c);
                if (held[cc] && last_[cc] == static_cast<int>(i)) {
                    pool_.give(held[cc]);
                    held[cc] = nullptr;
                }
            }
        }
        for (std::size_t k = 0; k < y.size(); ++k) {
            if (!y[k]) continue;
            const Form* to = t[static_cast<std::size_t>(g_.outs[k])];
            y[k]->clear_data();
            if (to) {
                DECLIB_PETSC(VecCopy(to->global_vec(), y[k]->global_vec()));
                y[k]->add_data(1, *to);
            } else {
                y[k]->fill(0);
            }
        }
        for (Form* h : held) pool_.give(h);
    }

    // y = (d out_0 / d x_j) v.
    void jvp(int j, const Form& v, Form& y)
    {
        std::vector<const Form*> vv(g_.domains.size(), nullptr);
        vv[static_cast<std::size_t>(j)] = &v;
        std::vector<Form*> yy(g_.outs.size(), nullptr);
        yy[0] = &y;
        jvp(vv, yy);
    }

    // z_j = sum_i (d out_i / d x_j)^T w_i for every j with z[j], by one
    // reverse sweep; null entries of w are zero.
    void vjp(const std::vector<const Form*>& w, const std::vector<Form*>& z)
    {
        const std::size_t N = g_.nodes.size();
        std::vector<Form*> adj(N, nullptr);
        auto space = [&](std::size_t i) -> const SpacePtr& { return g_.nodes[i]->space; };
        for (std::size_t k = 0; k < w.size(); ++k) {
            const auto o = static_cast<std::size_t>(g_.outs[k]);
            if (!w[k] || !act_[o]) continue;
            if (!adj[o]) {
                adj[o] = pool_.take(space(o));
                adj[o]->clear_data();
                DECLIB_PETSC(VecCopy(w[k]->global_vec(), adj[o]->global_vec()));
            } else {
                adj[o]->axpy(1, *w[k]);
            }
            adj[o]->add_data(1, *w[k]);
        }
        for (std::size_t ii = N; ii-- > 0;) {
            if (!adj[ii] || g_.nodes[ii]->kind == NodeKind::Argument) continue;
            const Form& ai = *adj[ii];
            const auto& in = g_.inputs[ii];
            for (std::size_t s = 0; s < in.size(); ++s) {
                const auto c = static_cast<std::size_t>(in[s]);
                const Local& L = local_[ii][s];
                if (!edge_[ii][s]) continue;
                // A linear combination drops data: its covector has no data part.
                if (L.scalar) {
                    if (!adj[c]) {
                        adj[c] = pool_.take(space(c));
                        adj[c]->clear_data();
                        DECLIB_PETSC(VecAXPBY(adj[c]->global_vec(), L.c, 0, ai.global_vec()));
                    } else {
                        adj[c]->axpy(L.c, ai);
                    }
                } else if (!adj[c]) {
                    adj[c] = pool_.take(space(c));
                    adj[c]->clear_data();
                    L.op->apply_transpose(ai, *adj[c]);
                } else {
                    Form* sc = pool_.take(space(c));
                    sc->clear_data();
                    L.op->apply_transpose(ai, *sc);
                    adj[c]->axpy(1, *sc).add_data(1, *sc);
                    pool_.give(sc);
                }
            }
            // Every consumer of node ii came before in this sweep.
            pool_.give(adj[ii]);
            adj[ii] = nullptr;
        }
        for (std::size_t j = 0; j < z.size(); ++j) {
            if (!z[j]) continue;
            const auto a = static_cast<std::size_t>(g_.arg_node[j]);
            z[j]->clear_data();
            if (adj[a]) {
                DECLIB_PETSC(VecCopy(adj[a]->global_vec(), z[j]->global_vec()));
                z[j]->add_data(1, *adj[a]);
            } else {
                z[j]->fill(0);
            }
        }
        for (Form* a : adj) pool_.give(a);
    }

    // The value of output k after build().
    [[nodiscard]] const Form* output(std::size_t k) const { return ws_.val[static_cast<std::size_t>(g_.outs[k])]; }

    // z = (d out_0 / d x)^T w for every argument with z[j].
    void vjp(const Form& w, const std::vector<Form*>& z)
    {
        std::vector<const Form*> ww(g_.outs.size(), nullptr);
        ww[0] = &w;
        vjp(ww, z);
    }

    // d out_i / d x_j as an operator built from the algebra, once: its
    // local derivatives are slots that every rebuild refills.
    [[nodiscard]] OpPtr symbolic(std::size_t oi, int j) const
    {
        const std::uint64_t bit = std::uint64_t(1) << j;
        std::vector<OpPtr> D(g_.nodes.size());
        std::vector<bool> ident(g_.nodes.size(), false);
        for (std::size_t i = 0; i < g_.nodes.size(); ++i) {
            if (!(act_[i] & bit)) continue;
            const ExprNode& n = *g_.nodes[i];
            if (n.kind == NodeKind::Argument) {
                D[i] = identity(n.space);
                ident[i] = true;
                continue;
            }
            OpPtr acc;
            const auto& in = g_.inputs[i];
            for (std::size_t s = 0; s < in.size(); ++s) {
                const auto c = static_cast<std::size_t>(in[s]);
                if (!D[c] || !edge_[i][s]) continue;
                OpPtr term;
                if (n.kind == NodeKind::Combination) {
                    term = n.coeffs[s] == Scalar(1) ? D[c] : n.coeffs[s] * D[c];
                } else {
                    const OpPtr L = n.kind == NodeKind::Linear
                                        ? n.linear
                                        : std::make_shared<const Slot>(slot_[i][s], g_.nodes[c]->space, n.space);
                    term = ident[c] ? L : L * D[c];
                }
                acc = acc ? acc + term : term;
            }
            D[i] = acc;
        }
        const auto o = static_cast<std::size_t>(g_.outs[oi]);
        const OpPtr& d = D[o];
        return d ? d : std::make_shared<const Zero>(g_.domains[static_cast<std::size_t>(j)], g_.nodes[o]->space);
    }

    // Whether data that depend on the arguments are held fixed.
    [[nodiscard]] bool freezes_data() const noexcept { return freezes_data_; }

    // How many times the products of assemble() the matrix of symbolic(oi, j) takes: the derivative of a value that
    // several nodes read is built once per path there. 1 when no part is shared.
    [[nodiscard]] double repeated_products(std::size_t oi, int j) const
    {
        const std::uint64_t bit = std::uint64_t(1) << j;
        std::vector<double> paths(g_.nodes.size(), 0);
        const auto o = static_cast<std::size_t>(g_.outs[oi]);
        const auto needed = needed_for(o, bit);
        double edges = 0;
        for (std::size_t i = 0; i <= o; ++i) {
            if (!needed[i]) continue;
            const auto& in = g_.inputs[i];
            for (std::size_t s = 0; s < in.size(); ++s) {
                const auto c = static_cast<std::size_t>(in[s]);
                if (!needed[c] || !edge_[i][s]) continue;
                paths[i] += 1 + paths[c];
                edges += 1;
            }
        }
        return edges > 0 ? paths[o] / edges : 1;
    }

    // The matrix of d out_i / d x_j by forward accumulation at the current point: the matrix of the derivative of
    // every value on the way is built once, however many nodes read the value.
    [[nodiscard]] Mat assemble(std::size_t oi, int j, MatType type) const
    {
        const std::uint64_t bit = std::uint64_t(1) << j;
        const auto o = static_cast<std::size_t>(g_.outs[oi]);
        const auto needed = needed_for(o, bit);
        if (!needed[o]) return Zero(g_.domains[static_cast<std::size_t>(j)], g_.nodes[o]->space).assemble(type);
        // Uses left of every matrix, so that it is dropped (or changed in place) at the last one.
        std::vector<int> uses(g_.nodes.size(), 0);
        uses[o] = 1;
        for (std::size_t i = 0; i <= o; ++i)
            for (std::size_t s = 0; needed[i] && s < g_.inputs[i].size(); ++s)
                if (needed[static_cast<std::size_t>(g_.inputs[i][s])] && edge_[i][s]) ++uses[static_cast<std::size_t>(g_.inputs[i][s])];
        // The node that input s of node i reads derives exterior values from the owned values of its own input, whose
        // derivative then enters twice.
        const auto derives = [&](std::size_t i, std::size_t s) -> const LinearOperator* {
            const auto c = static_cast<std::size_t>(g_.inputs[i][s]);
            if (g_.nodes[i]->kind == NodeKind::Combination || g_.inputs[c].size() != 1 || !edge_[c][0]) return nullptr;
            const LinearOperator* L = g_.nodes[c]->kind == NodeKind::Linear     ? g_.nodes[c]->linear.get()
                                      : g_.nodes[c]->kind == NodeKind::Nonlinear ? slot_[c][0]->op.get()
                                                                                 : nullptr;
            return dynamic_cast<const detail::DerivesExterior*>(L) ? L : nullptr;
        };
        for (std::size_t i = 0; i <= o; ++i)
            for (std::size_t s = 0; needed[i] && s < g_.inputs[i].size(); ++s) {
                const auto c = static_cast<std::size_t>(g_.inputs[i][s]);
                if (needed[c] && edge_[i][s] && derives(i, s)) ++uses[static_cast<std::size_t>(g_.inputs[c][0])];
            }
        struct Part {
            Mat m = nullptr; // null: the identity
            bool diagonal = false;
        };
        struct Parts {
            std::vector<Part> p;
            ~Parts()
            {
                for (auto& q : p) MatDestroy(&q.m);
            }
        } D{std::vector<Part>(g_.nodes.size())};
        const auto take = [&](std::size_t c) {
            Mat m = nullptr;
            if (--uses[c] == 0)
                m = std::exchange(D.p[c].m, nullptr);
            else
                DECLIB_PETSC(MatDuplicate(D.p[c].m, MAT_COPY_VALUES, &m));
            return m;
        };
        const auto scale_by = [](Mat m, Mat diagonal, bool left) {
            Vec d;
            DECLIB_PETSC(MatCreateVecs(diagonal, nullptr, &d));
            DECLIB_PETSC(MatGetDiagonal(diagonal, d));
            DECLIB_PETSC(MatDiagonalScale(m, left ? d : nullptr, left ? nullptr : d));
            DECLIB_PETSC(VecDestroy(&d));
        };
        for (std::size_t i = 0; i <= o; ++i) {
            if (!needed[i]) continue;
            const ExprNode& n = *g_.nodes[i];
            if (n.kind == NodeKind::Argument) {
                D.p[i].diagonal = true;
                continue;
            }
            Part& sum = D.p[i];
            sum.diagonal = true;
            for (std::size_t s = 0; s < g_.inputs[i].size(); ++s) {
                const auto c = static_cast<std::size_t>(g_.inputs[i][s]);
                if (!needed[c] || !edge_[i][s]) continue;
                const bool ident = g_.nodes[c]->kind == NodeKind::Argument;
                Mat term = nullptr;
                bool diagonal = D.p[c].diagonal;
                if (n.kind == NodeKind::Combination) {
                    term = ident ? identity(n.space)->assemble(type) : take(c);
                    if (n.coeffs[s] != Scalar(1)) DECLIB_PETSC(MatScale(term, n.coeffs[s]));
                } else {
                    const LinearOperator& L = n.kind == NodeKind::Linear ? *n.linear : *slot_[i][s]->op;
                    Mat l = L.assemble(type), e = nullptr;
                    if (const LinearOperator* D_c = derives(i, s)) {
                        const auto a = static_cast<std::size_t>(g_.inputs[c][0]);
                        e = detail::exterior_product(L, *D_c, type);
                        if (e && D.p[a].m) {
                            Mat f;
                            DECLIB_PETSC(MatMatMult(e, D.p[a].m, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &f));
                            DECLIB_PETSC(MatDestroy(&e));
                            e = f;
                        }
                        if (--uses[a] == 0) DECLIB_PETSC(MatDestroy(&D.p[a].m));
                    }
                    if (ident) {
                        term = l;
                    } else if (L.is_diagonal()) {
                        term = take(c);
                        scale_by(term, l, true);
                        DECLIB_PETSC(MatDestroy(&l));
                    } else if (D.p[c].diagonal) {
                        scale_by(l, D.p[c].m, false);
                        term = l;
                        if (--uses[c] == 0) DECLIB_PETSC(MatDestroy(&D.p[c].m));
                    } else {
                        DECLIB_PETSC(MatMatMult(l, D.p[c].m, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &term));
                        DECLIB_PETSC(MatDestroy(&l));
                        if (--uses[c] == 0) DECLIB_PETSC(MatDestroy(&D.p[c].m));
                        PetscBool same;
                        DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(term), type, &same));
                        if (!same) {
                            Mat t;
                            DECLIB_PETSC(MatConvert(term, type, MAT_INITIAL_MATRIX, &t));
                            DECLIB_PETSC(MatDestroy(&term));
                            term = t;
                        }
                    }
                    if (e) {
                        DECLIB_PETSC(MatAXPY(term, 1, e, DIFFERENT_NONZERO_PATTERN));
                        DECLIB_PETSC(MatDestroy(&e));
                    }
                    diagonal = diagonal && L.is_diagonal();
                }
                sum.diagonal = sum.diagonal && diagonal;
                if (!sum.m) {
                    sum.m = term;
                } else {
                    DECLIB_PETSC(MatAXPY(sum.m, 1, term, DIFFERENT_NONZERO_PATTERN));
                    DECLIB_PETSC(MatDestroy(&term));
                }
            }
        }
        return D.p[o].m ? std::exchange(D.p[o].m, nullptr) : identity(g_.nodes[o]->space)->assemble(type);
    }

private:
    // The nodes on a path from the argument (its bit in act_) to node o.
    [[nodiscard]] std::vector<bool> needed_for(std::size_t o, std::uint64_t bit) const
    {
        std::vector<bool> needed(g_.nodes.size(), false);
        needed[o] = (act_[o] & bit) != 0;
        for (std::size_t i = o + 1; i-- > 0;) {
            if (!needed[i]) continue;
            for (std::size_t s = 0; s < g_.inputs[i].size(); ++s) {
                const auto c = static_cast<std::size_t>(g_.inputs[i][s]);
                if (edge_[i][s] && (act_[c] & bit)) needed[c] = true;
            }
        }
        return needed;
    }

    Linearization rule(std::size_t i) const
    {
        if (kind_ == Linearization::Exact) return Linearization::Exact;
        if (kind_ == Linearization::Piecewise) return g_.exact[i] ? Linearization::Exact : Linearization::Piecewise;
        const ExprNode& n = *g_.nodes[i];
        if (n.rule) return *n.rule;
        // A dense exact derivative (a domain-wide dependence) would make the
        // assembled matrix dense: keep the node's approximate derivative.
        return g_.exact[i] && !g_.dense[i] ? Linearization::Exact : Linearization::Approximate;
    }

    const Impl& g_;
    Linearization kind_;
    Workspace ws_;
    bool freezes_data_ = false;
    std::vector<std::uint64_t> act_;
    std::vector<std::vector<bool>> edge_;
    std::vector<std::vector<Local>> local_;
    std::vector<std::vector<std::shared_ptr<SlotData>>> slot_;
    std::vector<int> last_;
    Pool pool_;
};

// The kept linearizer of g for kind (built on first use).
Linearizer& sweep(const Impl& g, Linearization kind)
{
    auto& p = g.sweeps[kind];
    if (!p) {
        auto lin = std::make_shared<Linearizer>(g, kind);
        p = lin;
    }
    return *static_cast<Linearizer*>(p.get());
}

void check_arguments(const Impl& g, const std::vector<const Form*>& x)
{
    if (x.size() != g.domains.size())
        throw TypeError(g.name + ": expected " + std::to_string(g.domains.size()) + " arguments, got " +
                        std::to_string(x.size()));
    for (std::size_t j = 0; j < x.size(); ++j) {
        if (!x[j]) throw Error(g.name + ": null argument");
        if (!x[j]->space().same_type_as(*g.domains[j]))
            throw TypeError(g.name + ": argument " + std::to_string(j) + " is a " + to_string(x[j]->type()) +
                            ", expected a " + to_string(g.domains[j]->type()));
    }
}

// The states of the arguments and parameters, which the values depend on.
std::vector<PetscObjectState> states(const Impl& g, const std::vector<const Form*>& x)
{
    std::vector<PetscObjectState> s;
    s.reserve(x.size() + g.params.size());
    for (const Form* f : x) s.push_back(f->state());
    for (int p : g.params) s.push_back(g.nodes[static_cast<std::size_t>(p)]->form->state());
    return s;
}

// A linearization point held by reference (plus forms it owns), shared by
// the blocks of a Jacobian and refreshed when an argument or parameter
// changes.
struct LinPoint {
    LinPoint(ComposedPtr g, std::vector<const Form*> x_, Linearization kind_, std::vector<std::shared_ptr<void>> own)
        : G(std::move(g)), x(std::move(x_)), owned(std::move(own)), kind(kind_), lin(G->impl(), kind_)
    {
        check_arguments(G->impl(), x);
    }
    void refresh()
    {
        auto s = states(G->impl(), x);
        if (built && s == seen) return;
        lin.build(x);
        seen = std::move(s);
        built = true;
        ++revision;
    }
    [[nodiscard]] PetscObjectState key() const
    {
        PetscObjectState k = 0;
        for (auto s : states(G->impl(), x)) k += s;
        return k;
    }

    ComposedPtr G;
    std::vector<const Form*> x;
    std::vector<std::shared_ptr<void>> owned;
    Linearization kind;
    Linearizer lin;
    std::vector<PetscObjectState> seen;
    bool built = false;
    std::uint64_t revision = 0;
};

// Block (i, j) of a Jacobian: d output_i / d argument_j at a LinPoint.
class ComposedJacobian final : public LinearOperator, public detail::InjectsData {
public:
    bool injects_data() const override { return paths().own; }
    ComposedJacobian(std::shared_ptr<LinPoint> P, std::size_t i, int j) : P_(std::move(P)), i_(i), j_(j) {}
    const SpacePtr& domain() const noexcept override
    {
        return P_->G->impl().domains[static_cast<std::size_t>(j_)];
    }
    const SpacePtr& range() const noexcept override
    {
        const auto& g = P_->G->impl();
        return g.nodes[static_cast<std::size_t>(g.outs[i_])]->space;
    }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        P_->refresh();
        std::vector<const Form*> v(P_->x.size(), nullptr);
        v[static_cast<std::size_t>(j_)] = &x;
        std::vector<Form*> yy(P_->G->impl().outs.size(), nullptr);
        yy[i_] = &y;
        P_->lin.jvp(v, yy);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        P_->refresh();
        std::vector<const Form*> w(P_->G->impl().outs.size(), nullptr);
        w[i_] = &y;
        std::vector<Form*> z(P_->x.size(), nullptr);
        z[static_cast<std::size_t>(j_)] = &x;
        P_->lin.vjp(w, z);
    }
    Mat assemble(MatType type) const override
    {
        if (const auto* J = generated()) return J->assemble(P_->x, type, false);
        if (through_data()) return LinearOperator::assemble(type);
        if (repeated() <= 1) return op()->assemble(type);
        P_->refresh();
        return P_->lin.assemble(i_, j_, type);
    }
    void assemble_into(Mat A) const override
    {
        if (const auto* J = generated(); J && J->refill(P_->x, A)) return;
        // (The operator keeps the symbolic phases of its products, which outweighs a few repeated ones.)
        if (through_data() || repeated() > 4) return LinearOperator::assemble_into(A);
        op()->assemble_into(A);
    }
    Mat assemble_transpose(MatType type) const override
    {
        if (const auto* J = generated()) return J->assemble(P_->x, type, true);
        if (through_data() || repeated() > 1) return LinearOperator::assemble_transpose(type);
        return op()->assemble_transpose(type);
    }
    std::size_t symbolic_products() const noexcept override { return sym_ ? sym_->symbolic_products() : 0; }
    bool reads_boundary_data() const noexcept override { return data().reads; }
    bool reads_exterior_values() const noexcept override { return data().reads; }
    bool writes_boundary_data() const noexcept override { return data().writes; }
    bool writes_exterior_values() const noexcept override { return data().writes; }
    bool has_data_transpose() const noexcept override { return data().derivative; }
    // Diagonal when every path of the block is (a star, a pointwise
    // derivative): the Schur and inverse helpers rely on it.
    bool is_diagonal() const noexcept override
    {
        try {
            return op()->is_diagonal();
        } catch (...) {
            return false;
        }
    }
    std::string name() const override
    {
        return "D" + std::to_string(j_) + " " + P_->G->name() +
               (P_->G->num_outputs() > 1 ? "[" + std::to_string(i_) + "]" : std::string());
    }
    // In a graph: the tangent of the graph with the forms of the point as parameters.
    bool lower(ir::NodeBuilder& b) const override
    {
        if (!of_statements()) return b.refuse(name() + ": an approximate derivative");
        const auto rule = P_->kind == Linearization::Approximate ? Linearization::Exact : P_->kind;
        if (!at_) at_ = detail::argument_graph(*P_->G, i_, j_, P_->x, true, rule, name());
        std::string why;
        return b.inputs() == 1 && (ir::lower_subgraph(b, *at_, &why) || b.refuse(why));
    }

protected:
    PetscObjectState cache_key() const override { return P_->key(); }

private:
    // The symbolic Jacobian is built once: its local derivatives are slots
    // that every refresh refills.
    OpPtr op() const
    {
        P_->refresh();
        if (!sym_) sym_ = P_->lin.symbolic(i_, j_);
        return sym_;
    }

    double repeated() const
    {
        if (!repeated_) repeated_ = P_->lin.repeated_products(i_, j_);
        return *repeated_;
    }

    const GraphData& data() const
    {
        if (!data_) data_ = graph_data(P_->G->impl());
        return *data_;
    }

    // Whether the block is the derivative of the statements, also by the approximate rule: where no node has an
    // approximate derivative of its own.
    bool of_statements() const
    {
        if (P_->kind != Linearization::Approximate) return true;
        const auto& g = P_->G->impl();
        bool same = g.all_exact && !g.any_dense;
        for (const auto& n : g.nodes) same = same && !n->rule;
        return same;
    }

    // Evaluation::Compiled: the block assembled by a generated kernel
    // (ir::GeneratedJacobian), built once; null when every node on its
    // paths does not lower, or the rule is approximate somewhere (a
    // Picard linearization is not the derivative of the statements).
    const ir::GeneratedJacobian* generated() const
    {
        if (gen_tried_) return gen_.get();
        gen_tried_ = true;
        const bool compiled = P_->G->impl().evaluation == Evaluation::Compiled;
        if (!(compiled || through_data()) || !of_statements()) return nullptr;
        if (compiled) gen_ = ir::GeneratedJacobian::build(*P_->G, i_, j_, gen_why_);
        if (!gen_ && through_data()) gen_ = ir::GeneratedJacobian::build(*P_->G, i_, j_, gen_why_, false);
        return gen_.get();
    }

    // Whether the block has a part that the products of the nodes' matrices leave out. Its matrix then comes from the
    // statements, by the host evaluator without a kernel, and without either from the action, column by column. (An
    // approximate Jacobian that is not the derivative of the statements keeps the products.)
    bool through_data() const { return paths().through && of_statements(); }

    const DataPaths& paths() const
    {
        if (!paths_) {
            const auto& g = P_->G->impl();
            paths_ = P_->lin.freezes_data() ? DataPaths{} : data_paths(g, static_cast<std::size_t>(g.outs[i_]), j_);
        }
        return *paths_;
    }

    std::shared_ptr<LinPoint> P_;
    std::size_t i_;
    int j_;
    mutable bool gen_tried_ = false;
    mutable std::shared_ptr<const ir::GeneratedJacobian> gen_;
    mutable std::string gen_why_;
    mutable OpPtr sym_;
    mutable std::optional<GraphData> data_;
    mutable std::optional<double> repeated_;
    mutable std::optional<DataPaths> paths_;
    mutable ComposedPtr at_; // the block as a graph, for lower()
};

OpPtr jacobian_block(ComposedPtr G, std::vector<const Form*> x, std::size_t i, int j, Linearization kind,
                     std::vector<std::shared_ptr<void>> owned = {})
{
    auto P = std::make_shared<LinPoint>(std::move(G), std::move(x), kind, std::move(owned));
    return std::make_shared<const ComposedJacobian>(std::move(P), i, j);
}

// The whole Jacobian as a block operator; its actions are one forward or
// reverse sweep over all blocks. With `evaluate`, apply() evaluates the
// graph instead (as_multi_linear()).
class MultiJacobian final : public MultiOperator {
public:
    static MultiOpPtr make(std::shared_ptr<LinPoint> P, bool evaluate = false)
    {
        const auto& g = P->G->impl();
        std::vector<std::vector<OpPtr>> blocks(g.outs.size(), std::vector<OpPtr>(g.domains.size()));
        for (std::size_t i = 0; i < g.outs.size(); ++i)
            for (std::size_t j = 0; j < g.domains.size(); ++j)
                if (P->lin.depends(i, static_cast<int>(j)))
                    blocks[i][j] = std::make_shared<const ComposedJacobian>(P, i, static_cast<int>(j));
        return MultiOpPtr(new MultiJacobian(std::move(blocks), std::move(P), evaluate));
    }
    void apply(const MultiForm& x, MultiForm& y) const override
    {
        if (!x.space().same_type_as(*domains()) || !y.space().same_type_as(*ranges()))
            throw TypeError(name() + ": multi-forms do not match the domain and range");
        if (evaluate_) {
            P_->G->apply(x, y);
            return;
        }
        P_->refresh();
        P_->lin.jvp(x.pointers(), y.pointers());
    }
    void apply_transpose(const MultiForm& y, MultiForm& x) const override
    {
        if (!x.space().same_type_as(*domains()) || !y.space().same_type_as(*ranges()))
            throw TypeError(name() + ": multi-forms do not match the domain and range");
        P_->refresh();
        P_->lin.vjp(y.pointers(), x.pointers());
    }
    std::string name() const override { return (evaluate_ ? "" : "D ") + P_->G->name(); }

private:
    MultiJacobian(std::vector<std::vector<OpPtr>> blocks, std::shared_ptr<LinPoint> P, bool evaluate)
        : MultiOperator(std::move(blocks), P->G->impl().dom_multi, P->G->impl().ran_multi), P_(std::move(P)),
          evaluate_(evaluate)
    {
    }
    std::shared_ptr<LinPoint> P_;
    bool evaluate_;
};

// as_linear(): applies by evaluating the graph; everything else from the Jacobian.
class LinearView final : public LinearOperator, public detail::InjectsData {
public:
    bool injects_data() const override { return detail::injects_data(*J_); }
    explicit LinearView(ComposedPtr G) : G_(std::move(G))
    {
        zero_ = std::make_shared<Form>(G_->domain(0)->zeros());
        J_ = jacobian_block(G_, std::vector<const Form*>{zero_.get()}, 0, 0, Linearization::Exact,
                            std::vector<std::shared_ptr<void>>{zero_});
    }
    const SpacePtr& domain() const noexcept override { return G_->domain(0); }
    const SpacePtr& range() const noexcept override { return G_->range(); }
    void apply(const Form& x, Form& y) const override { G_->apply(x, y); }
    void apply_transpose(const Form& y, Form& x) const override { J_->apply_transpose(y, x); }
    bool reads_boundary_data() const noexcept override { return J_->reads_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return J_->reads_exterior_values(); }
    bool writes_boundary_data() const noexcept override { return J_->writes_boundary_data(); }
    bool writes_exterior_values() const noexcept override { return J_->writes_exterior_values(); }
    // The evaluation reads exterior values in the layout they set (an interior product reads cut dual cells
    // as whole cells when its form has them), which the transpose at zero cannot know: the data parts of
    // such graphs come from jacobian() at a point that has them.
    bool has_data_transpose() const noexcept override
    {
        return J_->has_data_transpose() && !J_->reads_exterior_values();
    }
    Mat assemble(MatType type) const override { return J_->assemble(type); }
    Mat assemble_transpose(MatType type) const override { return J_->assemble_transpose(type); }
    std::string name() const override { return G_->name(); }
    bool lower(ir::NodeBuilder& b) const override
    {
        std::string why;
        return ir::lower_subgraph(b, *G_, &why) || b.refuse(why);
    }

protected:
    PetscObjectState cache_key() const override
    {
        PetscObjectState k = 0;
        for (auto s : states(G_->impl(), {})) k += s;
        return k;
    }

private:
    ComposedPtr G_;
    std::shared_ptr<Form> zero_;
    OpPtr J_;
};

class BilinearView final : public BilinearOperator {
public:
    explicit BilinearView(ComposedPtr G) : G_(std::move(G)) {}
    const SpacePtr& left() const noexcept override { return G_->domain(0); }
    const SpacePtr& right() const noexcept override { return G_->domain(1); }
    const SpacePtr& range() const noexcept override { return G_->range(); }
    void apply(const Form& a, const Form& b, Form& c) const override { G_->apply({&a, &b}, c); }
    bool reads_data(int) const noexcept override { return G_->reads_data(); }
    bool writes_data() const noexcept override { return G_->writes_data(); }
    bool has_data_derivative(int) const noexcept override { return G_->has_data_derivative(); }
    OpPtr fix_left(const Form& a) const override
    {
        auto z = std::make_shared<Form>(right()->zeros());
        return jacobian_block(G_, std::vector<const Form*>{&a, z.get()}, 0, 1, Linearization::Exact,
                              std::vector<std::shared_ptr<void>>{z});
    }
    OpPtr fix_right(const Form& b) const override
    {
        auto z = std::make_shared<Form>(left()->zeros());
        return jacobian_block(G_, std::vector<const Form*>{z.get(), &b}, 0, 0, Linearization::Exact,
                              std::vector<std::shared_ptr<void>>{z});
    }
    std::string name() const override { return G_->name(); }

private:
    ComposedPtr G_;
};

class NonlinearView final : public NonlinearOperator {
public:
    explicit NonlinearView(ComposedPtr G) : G_(std::move(G)) {}
    const SpacePtr& domain() const noexcept override { return G_->domain(0); }
    const SpacePtr& range() const noexcept override { return G_->range(); }
    void apply(const Form& x, Form& y) const override { G_->apply(x, y); }
    OpPtr jacobian(const Form& x) const override { return G_->jacobian(x, kind()); }
    bool has_exact_jacobian() const noexcept override { return G_->has_exact_jacobian(); }
    bool has_dense_jacobian() const noexcept override { return G_->has_dense_jacobian(); }
    OpPtr approximate_jacobian(const Form& x) const override { return G_->jacobian(x, Linearization::Approximate); }
    bool has_piecewise_jacobian() const noexcept override
    {
        const auto q = G_->derivative_quality(1);
        return q == DerivativeQuality::Exact || q == DerivativeQuality::Piecewise;
    }
    OpPtr piecewise_jacobian(const Form& x) const override
    {
        return G_->has_exact_jacobian() ? G_->jacobian(x, Linearization::Exact)
                                         : G_->jacobian(x, Linearization::Piecewise);
    }
    bool reads_data() const noexcept override { return G_->reads_data(); }
    bool writes_data() const noexcept override { return G_->writes_data(); }
    bool has_data_derivative() const noexcept override { return G_->has_data_derivative(); }
    DerivativeQuality differentiability(int order) const noexcept override { return G_->derivative_quality(order); }
    bool has_second_derivative() const noexcept override
    {
        const auto q = G_->derivative_quality(2);
        return q == DerivativeQuality::Exact || q == DerivativeQuality::Piecewise;
    }
    void apply_second_derivative(const Form& x, const Form& v1, const Form& v2, Form& y) const override
    {
        G_->apply_second_derivative(x, v1, v2, y, second_kind());
    }
    void apply_second_derivative_transpose(const Form& x, const Form& v, const Form& w, Form& z) const override
    {
        G_->apply_second_derivative_transpose(x, v, w, z, second_kind());
    }
    using NonlinearOperator::apply_second_derivative;
    using NonlinearOperator::apply_second_derivative_transpose;
    void apply_jacobian(const Form& x, const Form& v, Form& y) const override
    {
        G_->apply_jacobian(x, v, y, kind());
    }
    void apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const override
    {
        G_->apply_jacobian_transpose(x, w, z, kind());
    }
    std::string name() const override { return G_->name(); }

private:
    Linearization kind() const
    {
        return G_->has_exact_jacobian() ? Linearization::Exact : Linearization::Approximate;
    }
    Linearization second_kind() const
    {
        return G_->derivative_quality(2) == DerivativeQuality::Exact ? Linearization::Exact : Linearization::Piecewise;
    }
    ComposedPtr G_;
};

} // namespace

// ---------------------------------------------------------------- ComposedOperator

ComposedOperator::ComposedOperator(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

ComposedOperator::~ComposedOperator() = default;

ComposedPtr ComposedOperator::create(Expr output, std::vector<Expr> arguments, std::string name,
                                     ComposedOptions options)
{
    return create(std::vector<Expr>{std::move(output)}, std::move(arguments), std::move(name), options);
}

ComposedPtr ComposedOperator::create(std::vector<Expr> outputs, std::vector<Expr> arguments, std::string name,
                                     ComposedOptions options)
{
    if (outputs.empty()) throw TypeError("ComposedOperator::create: no output expression");
    for (const auto& o : outputs)
        if (!o) throw Error("ComposedOperator::create: empty output expression");
    auto g = std::make_unique<Impl>();
    g->name = std::move(name);
    if (arguments.size() > 64) throw TypeError(g->name + ": at most 64 arguments");
    std::unordered_map<const ExprNode*, int> argno;
    for (std::size_t j = 0; j < arguments.size(); ++j) {
        if (!arguments[j].is_argument())
            throw TypeError(g->name + ": argument " + std::to_string(j) + " is not an Expr::argument()");
        if (!argno.emplace(arguments[j].node().get(), static_cast<int>(j)).second)
            throw TypeError(g->name + ": argument " + arguments[j].name() + " is listed twice");
        g->domains.push_back(arguments[j].space());
    }
    g->out_exprs = outputs;
    g->arg_exprs = arguments;
    // Chains of pointwise operations become single nodes (except the nodes
    // with a schedule of their own).
    std::vector<NodePtr> roots;
    std::vector<NodePtr> original;
    for (const auto& o : outputs) original.push_back(o.node());
    Fuser fuser(original);
    for (const auto& [e, sc] : options.schedule) {
        if (!e) throw Error(g->name + ": ComposedOptions::schedule holds an empty expression");
        fuser.keep(e.node().get());
    }
    for (const auto& o : original) roots.push_back(fuser.rewrite(o));
    // Topological order by depth-first search (iterative, inputs first).
    std::unordered_map<const ExprNode*, int> index;
    std::function<int(const NodePtr&)> visit = [&](const NodePtr& n) -> int {
        if (auto it = index.find(n.get()); it != index.end()) return it->second;
        std::vector<int> in;
        for (const auto& c : n->inputs) in.push_back(visit(c));
        const int i = static_cast<int>(g->nodes.size());
        g->nodes.push_back(n);
        g->inputs.push_back(std::move(in));
        index.emplace(n.get(), i);
        return i;
    };
    for (const auto& o : roots) g->outs.push_back(visit(o));
    g->out = g->outs.front();
    for (const auto& [e, sc] : options.schedule) {
        const NodePtr r = fuser.rewritten(e.node().get());
        auto it = r ? index.find(r.get()) : index.end();
        if (it == index.end())
            throw TypeError(g->name + ": ComposedOptions::schedule names " +
                            (e.name().empty() ? std::string("an expression") : e.name()) +
                            ", which is not in the graph of the outputs");
        g->schedule.emplace_back(it->second, sc);
    }
    const std::size_t N = g->nodes.size();
    g->arg_of.assign(N, -1);
    g->arg_node.assign(arguments.size(), -1);
    for (std::size_t i = 0; i < N; ++i) {
        const ExprNode& n = *g->nodes[i];
        if (n.kind == NodeKind::Argument) {
            auto it = argno.find(&n);
            if (it == argno.end())
                throw TypeError(g->name + ": the output depends on argument " + n.name +
                                ", which is not in the list of arguments");
            g->arg_of[i] = it->second;
            g->arg_node[static_cast<std::size_t>(it->second)] = static_cast<int>(i);
        }
        if (n.kind == NodeKind::Parameter) g->params.push_back(static_cast<int>(i));
    }
    // Arguments the output does not depend on get their own (unused) nodes.
    for (std::size_t j = 0; j < arguments.size(); ++j)
        if (g->arg_node[j] < 0) {
            g->arg_node[j] = static_cast<int>(g->nodes.size());
            g->nodes.push_back(arguments[j].node());
            g->inputs.emplace_back();
            g->arg_of.push_back(static_cast<int>(j));
        }

    // Dependencies, exactness and structure.
    const std::size_t M = g->nodes.size();
    const std::size_t nargs = arguments.size();
    g->depends.assign(M, 0);
    g->exact.assign(M, true);
    g->piecewise.assign(M, true);
    g->dense.assign(M, false);
    std::vector<Poly> poly(M);
    for (std::size_t i = 0; i < M; ++i) {
        const ExprNode& n = *g->nodes[i];
        const auto& in = g->inputs[i];
        for (int c : in) g->depends[i] |= g->depends[static_cast<std::size_t>(c)];
        auto dep = [&](std::size_t s) { return g->depends[static_cast<std::size_t>(in[s])] != 0; };
        auto P = [&](std::size_t s) -> const Poly& { return poly[static_cast<std::size_t>(in[s])]; };
        Poly zero;
        zero.monos.insert(std::vector<int>(nargs, 0));
        switch (n.kind) {
        case NodeKind::Argument: {
            g->depends[i] = std::uint64_t(1) << g->arg_of[i];
            std::vector<int> m(nargs, 0);
            m[static_cast<std::size_t>(g->arg_of[i])] = 1;
            poly[i].monos.insert(m);
            break;
        }
        case NodeKind::Parameter: poly[i] = zero; break;
        case NodeKind::Linear: poly[i] = P(0); break;
        case NodeKind::Combination:
            poly[i] = P(0);
            for (std::size_t s = 1; s < in.size(); ++s) poly[i] = sum(poly[i], P(s));
            break;
        case NodeKind::Bilinear: {
            const bool la = n.bilinear->is_linear_in_left(), lb = n.bilinear->is_linear_in_right();
            g->exact[i] = (!dep(0) || n.bilinear->has_exact_jacobian_left()) &&
                          (!dep(1) || n.bilinear->has_exact_jacobian_right());
            g->piecewise[i] = (!dep(0) || n.bilinear->has_piecewise_jacobian_left()) &&
                              (!dep(1) || n.bilinear->has_piecewise_jacobian_right());
            g->dense[i] = (dep(0) && n.bilinear->has_dense_jacobian_left()) ||
                          (dep(1) && n.bilinear->has_dense_jacobian_right());
            if ((dep(0) && !la) || (dep(1) && !lb))
                poly[i].nonlinear = true;
            else
                poly[i] = product(P(0), P(1));
            break;
        }
        case NodeKind::Nonlinear:
            g->exact[i] = !dep(0) || n.nonlinear->has_exact_jacobian();
            g->piecewise[i] = !dep(0) || n.nonlinear->has_piecewise_jacobian();
            g->dense[i] = dep(0) && n.nonlinear->has_dense_jacobian();
            if (dep(0))
                poly[i].nonlinear = true;
            else
                poly[i] = zero;
            break;
        case NodeKind::Fused: {
            // The polynomial of the chain, instruction by instruction.
            using I = detail::FusedInstruction;
            std::vector<Poly> r(static_cast<std::size_t>(detail::fused_max_registers));
            auto nonlinear_of = [&](const Poly& a) {
                if (constant_poly(a)) return zero;
                Poly q;
                q.nonlinear = true;
                return q;
            };
            for (const I& t : n.fused->tape()) {
                auto& d = r[static_cast<std::size_t>(t.dst)];
                const auto& a = r[static_cast<std::size_t>(t.a)];
                const auto& b = r[static_cast<std::size_t>(t.b)];
                switch (t.op) {
                case I::Leaf: d = P(static_cast<std::size_t>(t.code)); break;
                case I::Unary:
                case I::Power: d = nonlinear_of(a); break;
                case I::Binary:
                    if (t.code == static_cast<int>(PointwiseBinary::Multiply))
                        d = product(a, b);
                    else if (t.code == static_cast<int>(PointwiseBinary::Add) ||
                             t.code == static_cast<int>(PointwiseBinary::Subtract))
                        d = sum(a, b);
                    else
                        d = nonlinear_of(sum(a, b));
                    break;
                case I::Scale: d = a; break;
                case I::AddScaled: d = sum(d, a); break;
                default: break;
                }
            }
            poly[i] = r[static_cast<std::size_t>(n.fused->result())];
            break;
        }
        case NodeKind::Nary: {
            // Linear in its inputs together (a sum), multilinear in the inputs it reads, or nonlinear.
            Poly p = zero;
            const bool affine = n.nary->is_affine();
            if (affine) {
                bool first = true;
                for (std::size_t s = 0; s < in.size(); ++s) {
                    if (!n.nary->depends_on(static_cast<int>(s))) continue;
                    p = first ? P(s) : sum(p, P(s));
                    first = false;
                }
                if (!n.nary->is_linear()) p = sum(p, zero);
            }
            for (std::size_t s = 0; s < in.size() && !p.nonlinear && !affine; ++s) {
                const int si = static_cast<int>(s);
                if (!dep(s) || !n.nary->depends_on(si)) continue;
                if (n.nary->is_linear_in(si))
                    p = product(p, P(s));
                else
                    p.nonlinear = true;
            }
            for (std::size_t s = 0; s < in.size(); ++s) {
                if (!dep(s) || !n.nary->depends_on(static_cast<int>(s))) continue;
                if (!n.nary->has_exact_derivative(static_cast<int>(s))) g->exact[i] = false;
                if (!n.nary->has_piecewise_derivative(static_cast<int>(s))) g->piecewise[i] = false;
                if (n.nary->has_dense_derivative(static_cast<int>(s))) g->dense[i] = true;
            }
            if (p.nonlinear) p.monos.clear();
            poly[i] = p;
            break;
        }
        case NodeKind::Pointwise:
            if (n.binop == PointwiseBinary::Multiply)
                poly[i] = product(P(0), P(1));
            else if (n.binop == PointwiseBinary::Add || n.binop == PointwiseBinary::Subtract)
                poly[i] = sum(P(0), P(1));
            else if (dep(0) || dep(1))
                poly[i].nonlinear = true;
            else
                poly[i] = zero;
            break;
        }
        if (g->depends[i] && !g->exact[i]) g->all_exact = false;
        if (g->depends[i] && !g->piecewise[i] && !g->exact[i]) g->all_piecewise = false;
        if (g->depends[i] && g->dense[i]) g->any_dense = true;
    }
    Poly p = poly[static_cast<std::size_t>(g->outs.front())];
    for (int o : g->outs) p = sum(p, poly[static_cast<std::size_t>(o)]);
    if (p.nonlinear) {
        g->structure = Structure::Nonlinear;
    } else if (constant_poly(p)) {
        g->structure = Structure::Constant;
    } else {
        bool has_zero = false, all_one = true, all_bi = nargs == 2;
        for (const auto& m : p.monos) {
            const int t = total(m);
            if (t == 0) has_zero = true;
            if (t != 1 && t != 0) all_one = false;
            if (!(nargs == 2 && m[0] == 1 && m[1] == 1)) all_bi = false;
        }
        if (all_one)
            g->structure = has_zero ? Structure::Affine : Structure::Linear;
        else if (all_bi)
            g->structure = Structure::Bilinear;
        else
            g->structure = Structure::Nonlinear;
    }
    // The products of the argument and output spaces, for the multi-form
    // interfaces (unset when the spaces are on different manifolds).
    try {
        if (!g->domains.empty()) g->dom_multi = MultiFormSpace::create(g->domains);
        std::vector<SpacePtr> ranges;
        for (int o : g->outs) ranges.push_back(g->nodes[static_cast<std::size_t>(o)]->space);
        g->ran_multi = MultiFormSpace::create(ranges);
    } catch (const TypeError&) {
        g->dom_multi.reset();
        g->ran_multi.reset();
    }
    g->ws = std::make_shared<Workspace>(*g, std::vector<bool>(g->nodes.size(), false));
    g->evaluation = options.evaluation ? *options.evaluation : default_evaluation();
    if (options.row_tile[0] < 1 || options.row_tile[1] < 1)
        throw Error(g->name + ": ComposedOptions::row_tile needs positive tile sizes");
    g->row_tile = options.row_tile;
    Impl* raw = g.get();
    ComposedPtr op(new ComposedOperator(std::move(g)));
    raw->self = op;
    return op;
}

int ComposedOperator::num_arguments() const noexcept { return static_cast<int>(impl_->domains.size()); }

const SpacePtr& ComposedOperator::domain(int j) const
{
    if (j < 0 || j >= num_arguments()) throw Error(impl_->name + ": no argument " + std::to_string(j));
    return impl_->domains[static_cast<std::size_t>(j)];
}

const SpacePtr& ComposedOperator::range() const noexcept { return impl_->nodes[impl_->out]->space; }

const SpacePtr& ComposedOperator::range(int i) const
{
    if (i < 0 || i >= num_outputs()) throw Error(impl_->name + ": no output " + std::to_string(i));
    return impl_->nodes[static_cast<std::size_t>(impl_->outs[static_cast<std::size_t>(i)])]->space;
}

int ComposedOperator::num_outputs() const noexcept { return static_cast<int>(impl_->outs.size()); }

const MultiSpacePtr& ComposedOperator::domains() const
{
    if (!impl_->dom_multi)
        throw TypeError(name() + ": the arguments do not form a multi-form space (none, or on different manifolds)");
    return impl_->dom_multi;
}

const MultiSpacePtr& ComposedOperator::ranges() const
{
    if (!impl_->ran_multi) throw TypeError(name() + ": the outputs do not form a multi-form space (different manifolds)");
    return impl_->ran_multi;
}

void ComposedOperator::require_single_output(const char* what) const
{
    if (num_outputs() != 1)
        throw TypeError(name() + ": " + what + " needs a single output; use the MultiForm interfaces");
}

const std::string& ComposedOperator::name() const noexcept { return impl_->name; }

Evaluation ComposedOperator::evaluation() const noexcept { return impl_->evaluation; }

std::string ComposedOperator::explain() const
{
    std::ostringstream o;
    o << "composed operator " << impl_->name << ", evaluation: "
      << (impl_->evaluation == Evaluation::Compiled ? "compiled" : "node by node") << "\n";
    if (impl_->evaluation != Evaluation::Compiled) {
        o << ir::lower(*this, false).print();
        return o.str();
    }
    ensure_compiled(*impl_);
    const ir::CompiledProgram& c = *impl_->compiled;
    o << c.program.print();
    const auto chained = std::count_if(impl_->chains.begin(), impl_->chains.end(), [](const auto& ch) { return ch != nullptr; });
    o << "kernels: " << c.kernels() << " of " << c.program.steps().size() << " steps";
    if (c.kernels() > 0 || chained == 0) {
        o << ", " << ir::to_string(c.origin);
        if (c.origin == ir::Origin::Compiled) o << " in " << c.seconds << " s";
        if (!c.message.empty()) o << " (" << c.message << ")";
    }
    if (chained > 0) o << ", " << chained << " as chains of kernels";
    o << "\n";
    if (!c.collected.empty()) o << "collected: " << c.collected << "\n";
    if (c.kernels() > 0) {
        // The per-node kernels serve the evaluations that keep every value (linearizations).
        o << "node kernels: ";
        if (!c.steps_tried)
            o << "compiled when an evaluation that keeps every node's value needs them";
        else
            o << ir::to_string(c.step_origin)
              << (c.step_origin == ir::Origin::Compiled ? " in " + std::to_string(c.step_seconds) + " s" : std::string())
              << (c.step_origin == ir::Origin::Fallback ? " (" + c.step_message + ")" : std::string());
        o << "\n";
    }
    for (std::size_t s = 0; s < c.program.steps().size(); ++s) {
        const auto& st = c.program.steps()[s];
        o << "  node " << st.node << " (" << st.name << "): ";
        if (c.origin != ir::Origin::Fallback && c.lowered[s])
            o << "kernel declib_step_" << s;
        else if (const auto& chain = impl_->chains[static_cast<std::size_t>(st.node)])
            o << "a chain of " << chain->impl().compiled->kernels() << " steps with kernels ("
              << ir::to_string(chain->impl().compiled->origin) << ")";
        else
            o << "node by node" << (c.reason[s].empty() ? "" : " (" + c.reason[s] + ")");
        o << "\n";
    }
    if (c.grouped()) {
        // The fused kernels that evaluation runs (the node kernels above serve
        // the evaluations of the linearizations, which keep every value).
        const auto& fields = c.program.fields();
        auto names = [&](const std::vector<int>& fs) {
            std::string r;
            for (int f : fs) r += " " + fields[static_cast<std::size_t>(f)].name;
            return r.empty() ? std::string(" none") : r;
        };
        o << "groups: " << c.plan.groups.size() << "\n";
        for (std::size_t k = 0; k < c.plan.groups.size(); ++k) {
            const auto& G = c.plan.groups[k];
            o << "  group " << k << ", kernel declib_group_" << k << ": nodes";
            for (int s : G.steps) o << " " << c.program.steps()[static_cast<std::size_t>(s)].node;
            o << "\n    writes" << names(G.writes) << "\n    inlines" << names(G.inlined);
            if (!G.buffered.empty()) o << "\n    buffers" << names(G.buffered);
            // Temporaries computed into storage by kernels of their own first (ir::Step::stored).
            for (int s : G.steps) {
                if (!c.program.steps()[static_cast<std::size_t>(s)].stored) continue;
                const auto& passes = c.program.passes_of(s);
                for (std::size_t q = 0; q < passes.size(); ++q) {
                    std::vector<int> stored;
                    for (const auto& t : passes[q].statements)
                        if (std::find(stored.begin(), stored.end(), t.field) == stored.end()) stored.push_back(t.field);
                    const unsigned serves = passes[q].serves;
                    o << "\n    stores" << names(stored) << " first (kernel declib_partials_" << s;
                    if (q > 0) o << "_" << q;
                    o << (passes[q].varies ? "" : ", kept while the state stays the same");
                    if (serves != ir::StoredPass::Owned)
                        o << (serves == ir::StoredPass::Exterior  ? ", only for exterior values"
                              : serves == ir::StoredPass::Outside ? ", only for boundary data"
                                                                  : ", only for boundary data and exterior values");
                    o << ")";
                }
            }
            o << "\n    reads";
            for (const auto& [f, r] : G.reads) {
                o << " " << fields[static_cast<std::size_t>(f)].name;
                int w = 0;
                for (int a = 0; a < c.program.dimension(); ++a)
                    w = std::max({w, -r.lo[static_cast<std::size_t>(a)], r.hi[static_cast<std::size_t>(a)]});
                if (w > 0) o << " (halo " << w << ")";
            }
            o << "\n";
            for (const auto& [f, note] : G.notes) {
                const bool b = std::find(G.buffered.begin(), G.buffered.end(), f) != G.buffered.end();
                o << "    " << (b ? "buffered " : "inlined ") << fields[static_cast<std::size_t>(f)].name << ": " << note
                  << "\n";
            }
            if (!G.skipped.empty()) {
                o << "    after nodes";
                for (int s : G.skipped) o << " " << c.program.steps()[static_cast<std::size_t>(s)].node;
                o << " (between its nodes, without kernels, reading none of its values)\n";
            }
            if (!G.split.empty()) o << "    " << G.split << "\n";
        }
    }
    return o.str();
}

Structure ComposedOperator::structure() const noexcept { return impl_->structure; }

std::size_t ComposedOperator::num_nodes() const noexcept { return impl_->nodes.size(); }

bool ComposedOperator::has_exact_jacobian() const noexcept { return impl_->all_exact; }

bool ComposedOperator::has_dense_jacobian() const noexcept
{
    // Only where the exact or the active-branch Jacobian exists: the approximate one is never dense.
    return impl_->any_dense && (impl_->all_exact || impl_->all_piecewise);
}

DerivativeQuality ComposedOperator::derivative_quality(int order) const
{
    if (order <= 0) return DerivativeQuality::Exact;
    if (auto it = impl_->quality.find(order); it != impl_->quality.end()) return it->second;
    DerivativeQuality q = DerivativeQuality::None;
    try {
        q = declib::derivative_quality(impl_->out_exprs, impl_->arg_exprs, order);
    } catch (const std::exception&) {
        q = DerivativeQuality::None;
    }
    impl_->quality.emplace(order, q);
    return q;
}

const std::vector<Expr>& ComposedOperator::output_expressions() const noexcept { return impl_->out_exprs; }

const std::vector<Expr>& ComposedOperator::argument_expressions() const noexcept { return impl_->arg_exprs; }

namespace {

std::vector<const void*> leaf_keys(const std::vector<Expr>& leaves)
{
    std::vector<const void*> k;
    for (const auto& l : leaves) k.push_back(l ? static_cast<const void*>(l.node().get()) : nullptr);
    return k;
}

// The derived operators (tangents, adjoints) evaluate as the operator does.
ComposedOptions derived_options(const ComposedOperator::Impl& g)
{
    ComposedOptions o;
    o.evaluation = g.evaluation;
    o.row_tile = g.row_tile;
    return o;
}

std::string leaf_name(const Expr& l, const char* prefix)
{
    return std::string(prefix) + (l.name().empty() ? std::string("z") : l.name());
}

} // namespace

ComposedPtr ComposedOperator::tangent_operator(const std::vector<Expr>& leaves, Linearization kind) const
{
    const std::vector<Expr>& L = leaves.empty() ? impl_->arg_exprs : leaves;
    const Impl::DerivedKey key{0, kind, leaf_keys(L)};
    if (auto it = impl_->derived.find(key); it != impl_->derived.end()) return it->second.second;
    std::vector<Expr> args = impl_->arg_exprs;
    std::vector<std::pair<Expr, Expr>> dirs;
    for (const auto& l : L) {
        if (!l) throw Error(impl_->name + ": tangent_operator: empty leaf");
        Expr d = Expr::argument(l.space(), leaf_name(l, "d"));
        dirs.emplace_back(l, d);
        args.push_back(d);
    }
    auto op = create(tangent(impl_->out_exprs, dirs, kind), args, impl_->name + " tangent", derived_options(*impl_));
    impl_->derived.emplace(key, std::make_pair(L, op));
    return op;
}

ComposedPtr ComposedOperator::adjoint_operator(const std::vector<Expr>& leaves, Linearization kind) const
{
    const std::vector<Expr>& L = leaves.empty() ? impl_->arg_exprs : leaves;
    const Impl::DerivedKey key{1, kind, leaf_keys(L)};
    if (auto it = impl_->derived.find(key); it != impl_->derived.end()) return it->second.second;
    std::vector<Expr> args = impl_->arg_exprs, weights;
    for (std::size_t i = 0; i < impl_->out_exprs.size(); ++i) {
        weights.push_back(Expr::argument(impl_->out_exprs[i].space(), "w" + std::to_string(i)));
        args.push_back(weights.back());
    }
    auto op =
        create(adjoint(impl_->out_exprs, weights, L, kind), args, impl_->name + " adjoint", derived_options(*impl_));
    impl_->derived.emplace(key, std::make_pair(L, op));
    return op;
}

ComposedPtr ComposedOperator::second_order_adjoint_operator(const std::vector<Expr>& leaves,
                                                            Linearization kind) const
{
    const std::vector<Expr>& L = leaves.empty() ? impl_->arg_exprs : leaves;
    const Impl::DerivedKey key{2, kind, leaf_keys(L)};
    if (auto it = impl_->derived.find(key); it != impl_->derived.end()) return it->second.second;
    std::vector<Expr> args = impl_->arg_exprs, weights;
    std::vector<std::pair<Expr, Expr>> dirs;
    for (const auto& l : L) {
        if (!l) throw Error(impl_->name + ": second_order_adjoint_operator: empty leaf");
        Expr d = Expr::argument(l.space(), leaf_name(l, "d"));
        dirs.emplace_back(l, d);
        args.push_back(d);
    }
    for (std::size_t i = 0; i < impl_->out_exprs.size(); ++i) {
        weights.push_back(Expr::argument(impl_->out_exprs[i].space(), "w" + std::to_string(i)));
        args.push_back(weights.back());
    }
    for (std::size_t i = 0; i < weights.size(); ++i) {
        Expr dw = Expr::argument(weights[i].space(), "dw" + std::to_string(i));
        dirs.emplace_back(weights[i], dw);
        args.push_back(dw);
    }
    const std::vector<Expr> A = adjoint(impl_->out_exprs, weights, L, kind);
    auto op = create(tangent(A, dirs, kind), args, impl_->name + " second-order adjoint", derived_options(*impl_));
    impl_->derived.emplace(key, std::make_pair(L, op));
    return op;
}

namespace {

void require_count(const ComposedOperator& G, std::size_t got, std::size_t want, const char* who, const char* what)
{
    if (got != want)
        throw TypeError(G.name() + ": " + who + ": " + std::to_string(want) + " " + what + " expected, got " +
                        std::to_string(got));
}

std::vector<const Form*> joined(std::vector<const Form*> a, const std::vector<const Form*>& b,
                                const std::vector<const Form*>& c)
{
    a.insert(a.end(), b.begin(), b.end());
    a.insert(a.end(), c.begin(), c.end());
    return a;
}

// Evaluation::Compiled with an exact or active-branch rule: the tangent
// operator (which = 0) or adjoint operator (which = 1) of G, whose lowered
// nodes run as generated kernels, for apply_jacobian() and
// apply_jacobian_transpose(); null when it cannot be built (the sweeps of
// the linearizer run, and report the errors).
ComposedPtr routed_derivative(const ComposedOperator& G, int which, Linearization kind)
{
    const auto& g = G.impl();
    if (g.evaluation != Evaluation::Compiled || (kind != Linearization::Exact && kind != Linearization::Piecewise))
        return nullptr;
    const auto key = std::make_pair(which, kind);
    if (auto it = g.routed.find(key); it != g.routed.end()) return it->second;
    ComposedPtr op;
    try {
        op = which == 0 ? G.tangent_operator({}, kind) : G.adjoint_operator({}, kind);
    } catch (const TypeError&) {
        op = nullptr;
    }
    g.routed.emplace(key, op);
    return op;
}

// z = J(x)^T w through the compiled adjoint operator (null weights are
// zero); false when the sweeps run instead.
bool routed_adjoint(const ComposedOperator& G, const std::vector<const Form*>& x, const std::vector<const Form*>& w,
                    const std::vector<Form*>& z, Linearization kind)
{
    const ComposedPtr A = routed_derivative(G, 1, kind);
    if (!A) return false;
    std::vector<std::unique_ptr<Form>> zeros;
    std::vector<const Form*> args = x;
    for (std::size_t i = 0; i < w.size(); ++i) {
        if (!w[i]) {
            zeros.push_back(std::make_unique<Form>(G.range(static_cast<int>(i))->zeros()));
            args.push_back(zeros.back().get());
        } else {
            args.push_back(w[i]);
        }
    }
    A->apply(args, z);
    return true;
}

} // namespace

void ComposedOperator::apply_second_derivative(const std::vector<const Form*>& x, const std::vector<const Form*>& v1,
                                               const std::vector<const Form*>& v2, const std::vector<Form*>& y,
                                               Linearization kind) const
{
    const auto na = static_cast<std::size_t>(num_arguments());
    require_count(*this, x.size(), na, "apply_second_derivative", "points");
    require_count(*this, v1.size(), na, "apply_second_derivative", "first directions");
    require_count(*this, v2.size(), na, "apply_second_derivative", "second directions");
    require_count(*this, y.size(), static_cast<std::size_t>(num_outputs()), "apply_second_derivative", "outputs");
    const ComposedPtr T = tangent_operator({}, kind)->tangent_operator(impl_->arg_exprs, kind);
    T->apply(joined(x, v1, v2), y);
}

void ComposedOperator::apply_second_derivative(const MultiForm& x, const MultiForm& v1, const MultiForm& v2,
                                               MultiForm& y, Linearization kind) const
{
    if (!x.space().same_type_as(*domains()) || !v1.space().same_type_as(*domains()) ||
        !v2.space().same_type_as(*domains()) || !y.space().same_type_as(*ranges()))
        throw TypeError(name() + ": apply_second_derivative: multi-forms do not match the spaces of the operator");
    apply_second_derivative(x.pointers(), v1.pointers(), v2.pointers(), y.pointers(), kind);
}

void ComposedOperator::apply_second_derivative(const Form& x, const Form& v1, const Form& v2, Form& y,
                                               Linearization kind) const
{
    require_single_output("apply_second_derivative");
    apply_second_derivative(std::vector<const Form*>{&x}, std::vector<const Form*>{&v1},
                            std::vector<const Form*>{&v2}, std::vector<Form*>{&y}, kind);
}

void ComposedOperator::apply_second_derivative_transpose(const std::vector<const Form*>& x,
                                                         const std::vector<const Form*>& v,
                                                         const std::vector<const Form*>& w,
                                                         const std::vector<Form*>& z, Linearization kind) const
{
    const auto na = static_cast<std::size_t>(num_arguments());
    require_count(*this, x.size(), na, "apply_second_derivative_transpose", "points");
    require_count(*this, v.size(), na, "apply_second_derivative_transpose", "directions");
    require_count(*this, w.size(), static_cast<std::size_t>(num_outputs()), "apply_second_derivative_transpose",
                  "weights");
    require_count(*this, z.size(), na, "apply_second_derivative_transpose", "results");
    // Null weights are zero.
    std::vector<std::unique_ptr<Form>> zeros;
    std::vector<const Form*> ws = w;
    for (std::size_t i = 0; i < ws.size(); ++i)
        if (!ws[i]) {
            zeros.push_back(std::make_unique<Form>(range(static_cast<int>(i))->zeros()));
            ws[i] = zeros.back().get();
        }
    const ComposedPtr S = adjoint_operator({}, kind)->tangent_operator(impl_->arg_exprs, kind);
    S->apply(joined(x, ws, v), z);
}

void ComposedOperator::apply_second_derivative_transpose(const MultiForm& x, const MultiForm& v, const MultiForm& w,
                                                         MultiForm& z, Linearization kind) const
{
    if (!x.space().same_type_as(*domains()) || !v.space().same_type_as(*domains()) ||
        !w.space().same_type_as(*ranges()) || !z.space().same_type_as(*domains()))
        throw TypeError(name() +
                        ": apply_second_derivative_transpose: multi-forms do not match the spaces of the operator");
    apply_second_derivative_transpose(x.pointers(), v.pointers(), w.pointers(), z.pointers(), kind);
}

void ComposedOperator::apply_second_derivative_transpose(const Form& x, const Form& v, const Form& w, Form& z,
                                                         Linearization kind) const
{
    require_single_output("apply_second_derivative_transpose");
    apply_second_derivative_transpose(std::vector<const Form*>{&x}, std::vector<const Form*>{&v},
                                      std::vector<const Form*>{&w}, std::vector<Form*>{&z}, kind);
}

void ComposedOperator::apply(const std::vector<const Form*>& x, Form& y) const
{
    require_single_output("apply(x, y)");
    check_arguments(*impl_, x);
    if (!y.space().same_type_as(*range()))
        throw TypeError(name() + ": output is a " + to_string(y.type()) + ", expected a " + to_string(range()->type()));
    auto& ws = *static_cast<Workspace*>(impl_->ws.get());
    ws.evaluate(*impl_, x);
    copy_output(*ws.val[static_cast<std::size_t>(impl_->out)], y);
}

void ComposedOperator::apply(const Form& x, Form& y) const { apply(std::vector<const Form*>{&x}, y); }

Form ComposedOperator::operator()(const Form& x) const
{
    Form y = range()->zeros();
    apply(x, y);
    return y;
}

OpPtr ComposedOperator::jacobian(const std::vector<const Form*>& x, int j, Linearization kind) const
{
    require_single_output("jacobian(x, j)");
    (void)domain(j);
    return jacobian_block(shared_from_this(), x, 0, j, kind);
}

OpPtr ComposedOperator::jacobian(const Form& x, Linearization kind) const
{
    if (num_arguments() != 1) throw TypeError(name() + ": jacobian(x) needs a one-argument operator");
    return jacobian(std::vector<const Form*>{&x}, 0, kind);
}

void ComposedOperator::apply_jacobian(const Form& x, const Form& v, Form& y, Linearization kind) const
{
    if (num_arguments() != 1) throw TypeError(name() + ": apply_jacobian needs a one-argument operator");
    require_single_output("apply_jacobian(x, v, y)");
    const std::vector<const Form*> args{&x};
    check_arguments(*impl_, args);
    if (const ComposedPtr T = routed_derivative(*this, 0, kind)) {
        T->apply(std::vector<const Form*>{&x, &v}, y);
        return;
    }
    Linearizer& lin = sweep(*impl_, kind);
    lin.build(args);
    lin.jvp(0, v, y);
}

void ComposedOperator::apply_jacobian_transpose(const std::vector<const Form*>& x, const Form& w,
                                                const std::vector<Form*>& z, Linearization kind) const
{
    require_single_output("apply_jacobian_transpose(x, w, z)");
    check_arguments(*impl_, x);
    if (z.size() != x.size()) throw TypeError(name() + ": one output form per argument expected");
    if (routed_adjoint(*this, x, {&w}, z, kind)) return;
    Linearizer& lin = sweep(*impl_, kind);
    lin.build(x);
    lin.vjp(w, z);
}

void ComposedOperator::apply(const std::vector<const Form*>& x, const std::vector<Form*>& y) const
{
    check_arguments(*impl_, x);
    if (y.size() != impl_->outs.size()) throw TypeError(name() + ": one form per output expected");
    for (std::size_t i = 0; i < y.size(); ++i)
        if (y[i] && !y[i]->space().same_type_as(*range(static_cast<int>(i))))
            throw TypeError(name() + ": output " + std::to_string(i) + " is a " + to_string(y[i]->type()) +
                            ", expected a " + to_string(range(static_cast<int>(i))->type()));
    auto& ws = *static_cast<Workspace*>(impl_->ws.get());
    ws.evaluate(*impl_, x);
    for (std::size_t i = 0; i < y.size(); ++i)
        if (y[i]) copy_output(*ws.val[static_cast<std::size_t>(impl_->outs[i])], *y[i]);
}

namespace {
void check_transpose_forms(const ComposedOperator& G, const std::vector<const Form*>& w, const std::vector<Form*>& z)
{
    if (z.size() != static_cast<std::size_t>(G.num_arguments()))
        throw TypeError(G.name() + ": one output form per argument expected");
    for (std::size_t j = 0; j < z.size(); ++j)
        if (z[j] && !z[j]->space().same_type_as(*G.domain(static_cast<int>(j))))
            throw TypeError(G.name() + ": form " + std::to_string(j) + " does not match argument " + std::to_string(j));
    for (std::size_t i = 0; i < w.size(); ++i)
        if (w[i] && !w[i]->space().same_type_as(*G.range(static_cast<int>(i))))
            throw TypeError(G.name() + ": weight " + std::to_string(i) + " does not match output " + std::to_string(i));
}
} // namespace

void ComposedOperator::apply_jacobian_transpose(const std::vector<const Form*>& x, const std::vector<const Form*>& w,
                                                const std::vector<Form*>& z, Linearization kind) const
{
    check_arguments(*impl_, x);
    if (w.size() != impl_->outs.size()) throw TypeError(name() + ": one weight per output expected");
    check_transpose_forms(*this, w, z);
    if (routed_adjoint(*this, x, w, z, kind)) return;
    Linearizer& lin = sweep(*impl_, kind);
    lin.build(x);
    lin.vjp(w, z);
}

void ComposedOperator::apply_and_pullback(
    const std::vector<const Form*>& x,
    const std::function<void(const std::vector<const Form*>& y, const std::vector<Form*>& w)>& seed,
    const std::vector<Form*>& z, Linearization kind) const
{
    check_arguments(*impl_, x);
    check_transpose_forms(*this, {}, z);
    const std::size_t m = impl_->outs.size();
    // Compiled: evaluate, seed, and pull back with the compiled adjoint operator.
    if (routed_derivative(*this, 1, kind)) {
        std::vector<Form> yf, wf;
        yf.reserve(m);
        wf.reserve(m);
        std::vector<Form*> yp(m), w(m);
        std::vector<const Form*> y(m), wc(m);
        for (std::size_t i = 0; i < m; ++i) {
            yf.push_back(range(static_cast<int>(i))->zeros());
            wf.push_back(range(static_cast<int>(i))->zeros());
            yp[i] = &yf[i];
            y[i] = &yf[i];
            wc[i] = w[i] = &wf[i];
        }
        apply(x, yp);
        seed(y, w);
        routed_adjoint(*this, x, wc, z, kind);
        return;
    }
    Linearizer& lin = sweep(*impl_, kind);
    lin.build(x);
    std::vector<const Form*> y(m);
    std::vector<Form> wf;
    wf.reserve(m);
    std::vector<Form*> w(m);
    std::vector<const Form*> wc(m);
    for (std::size_t i = 0; i < m; ++i) {
        y[i] = lin.output(i);
        wf.push_back(range(static_cast<int>(i))->zeros());
    }
    for (std::size_t i = 0; i < m; ++i) wc[i] = w[i] = &wf[i];
    seed(y, w);
    lin.vjp(wc, z);
}

void ComposedOperator::apply_jacobian_transpose(const Form& x, const Form& w, Form& z, Linearization kind) const
{
    apply_jacobian_transpose(std::vector<const Form*>{&x}, w, std::vector<Form*>{&z}, kind);
}

OpPtr ComposedOperator::as_linear() const
{
    if (num_arguments() != 1 || num_outputs() != 1 || structure() != Structure::Linear)
        throw TypeError(name() + ": as_linear() needs a linear operator of one argument and one output");
    return std::make_shared<const LinearView>(shared_from_this());
}

BilinearPtr ComposedOperator::as_bilinear() const
{
    if (structure() != Structure::Bilinear || num_outputs() != 1)
        throw TypeError(name() + ": as_bilinear() needs a bilinear operator with one output");
    return std::make_shared<const BilinearView>(shared_from_this());
}

NonlinearPtr ComposedOperator::as_nonlinear() const
{
    if (num_arguments() != 1 || num_outputs() != 1)
        throw TypeError(name() + ": as_nonlinear() needs an operator of one argument and one output");
    return std::make_shared<const NonlinearView>(shared_from_this());
}

std::vector<Real> ComposedOperator::check_jacobian(const Form& x, const Form& v, Real h0, int n,
                                                   Linearization kind) const
{
    require_single_output("check_jacobian");
    const Form f0 = (*this)(x);
    Form jv = range()->zeros();
    apply_jacobian(x, v, jv, kind);
    std::vector<Real> r;
    Real h = h0;
    for (int i = 0; i < n; ++i, h /= 2) {
        Form xp = x.copy();
        xp.axpy(h, v);
        Form fp = (*this)(xp);
        fp.axpy(-1, f0).axpy(-h, jv);
        r.push_back(fp.norm_max());
    }
    return r;
}

bool ComposedOperator::reads_data() const noexcept { return graph_data(*impl_).reads; }

bool ComposedOperator::writes_data() const noexcept { return graph_data(*impl_).writes; }

bool ComposedOperator::has_data_derivative() const noexcept { return graph_data(*impl_).derivative; }

// ---------------------------------------------------------------- multi-form interfaces

void ComposedOperator::apply(const MultiForm& x, MultiForm& y) const
{
    if (!x.space().same_type_as(*domains()) || !y.space().same_type_as(*ranges()))
        throw TypeError(name() + ": multi-forms do not match the arguments and outputs");
    const auto args = x.pointers();
    check_arguments(*impl_, args);
    auto& ws = *static_cast<Workspace*>(impl_->ws.get());
    ws.evaluate(*impl_, args);
    for (std::size_t i = 0; i < impl_->outs.size(); ++i)
        copy_output(*ws.val[static_cast<std::size_t>(impl_->outs[i])], y[i]);
}

MultiOpPtr ComposedOperator::jacobian(const MultiForm& x, Linearization kind) const
{
    if (!x.space().same_type_as(*domains())) throw TypeError(name() + ": the point does not match the arguments");
    return MultiJacobian::make(std::make_shared<LinPoint>(shared_from_this(), x.pointers(), kind,
                                                          std::vector<std::shared_ptr<void>>{}));
}

void ComposedOperator::apply_jacobian(const MultiForm& x, const MultiForm& v, MultiForm& y, Linearization kind) const
{
    if (!x.space().same_type_as(*domains()) || !v.space().same_type_as(*domains()) ||
        !y.space().same_type_as(*ranges()))
        throw TypeError(name() + ": multi-forms do not match the arguments and outputs");
    const auto args = x.pointers();
    check_arguments(*impl_, args);
    if (const ComposedPtr T = routed_derivative(*this, 0, kind)) {
        std::vector<const Form*> xv = args;
        for (const Form* f : v.pointers()) xv.push_back(f);
        T->apply(xv, y.pointers());
        return;
    }
    Linearizer& lin = sweep(*impl_, kind);
    lin.build(args);
    lin.jvp(v.pointers(), y.pointers());
}

void ComposedOperator::apply_jacobian_transpose(const MultiForm& x, const MultiForm& w, MultiForm& z,
                                                Linearization kind) const
{
    if (!x.space().same_type_as(*domains()) || !z.space().same_type_as(*domains()) ||
        !w.space().same_type_as(*ranges()))
        throw TypeError(name() + ": multi-forms do not match the arguments and outputs");
    const auto args = x.pointers();
    check_arguments(*impl_, args);
    std::vector<const Form*> wc;
    for (const Form* f : w.pointers()) wc.push_back(f);
    if (routed_adjoint(*this, args, wc, z.pointers(), kind)) return;
    Linearizer& lin = sweep(*impl_, kind);
    lin.build(args);
    lin.vjp(w.pointers(), z.pointers());
}

MultiOpPtr ComposedOperator::as_multi_linear() const
{
    if (structure() != Structure::Linear) throw TypeError(name() + ": as_multi_linear() needs a linear operator");
    auto zero = std::make_shared<MultiForm>(domains());
    auto P = std::make_shared<LinPoint>(shared_from_this(), static_cast<const MultiForm&>(*zero).pointers(),
                                        Linearization::Exact, std::vector<std::shared_ptr<void>>{zero});
    return MultiJacobian::make(std::move(P), true);
}

// ---------------------------------------------------------------- derivative graphs

namespace {

// v -> B(v, b)^T w (which = 0) or v -> B(a, v)^T w (which = 1) as functions of
// the fixed argument: the derivatives of the partial transposes of an exactly
// bilinear B, matrix-free.
class PartialTransposeDerivative final : public LinearOperator {
public:
    PartialTransposeDerivative(BilinearPtr B, int which, const Form* w)
        : B_(std::move(B)), which_(which), w_(w)
    {
    }
    // which = 0: d/db of fix_right(b)^T w, from right() to left();
    // which = 1: d/da of fix_left(a)^T w, from left() to right().
    const SpacePtr& domain() const noexcept override { return which_ == 0 ? B_->right() : B_->left(); }
    const SpacePtr& range() const noexcept override { return which_ == 0 ? B_->left() : B_->right(); }
    void apply(const Form& v, Form& y) const override
    {
        if (which_ == 0)
            B_->fix_right(v)->apply_transpose(*w_, y);
        else
            B_->fix_left(v)->apply_transpose(*w_, y);
    }
    // <fix_right(v)^T w, z> = <w, B(z, v)> = <fix_left(z)^T w, v>, and the mirror.
    void apply_transpose(const Form& z, Form& x) const override
    {
        if (which_ == 0)
            B_->fix_left(z)->apply_transpose(*w_, x);
        else
            B_->fix_right(z)->apply_transpose(*w_, x);
    }
    std::string name() const override { return "d(" + B_->name() + " partial transpose)"; }
    // By coloring, as the partial transpose with a fixed weight (transpose_left()->fix_right(w)).
    Mat assemble(MatType type) const override { return colored().assemble(type); }

protected:
    PetscObjectState cache_key() const override { return w_->state(); }

private:
    const LinearOperator& colored() const
    {
        if (!colored_) colored_ = (which_ == 0 ? transpose_left(B_) : transpose_right(B_))->fix_right(*w_);
        return *colored_;
    }

    BilinearPtr B_;
    int which_;
    const Form* w_;
    mutable OpPtr colored_;
};

bool exactly_bilinear(const ExprNode& n)
{
    return n.kind == NodeKind::Bilinear && n.bilinear->is_linear_in_left() && n.bilinear->is_linear_in_right();
}

// Whether node n is linear in its input s for fixed other inputs, so that its
// derivative in s does not read input s.
bool linear_in(const ExprNode& n, int s)
{
    switch (n.kind) {
    case NodeKind::Linear:
    case NodeKind::Combination: return true;
    case NodeKind::Bilinear: return s == 0 ? n.bilinear->is_linear_in_left() : n.bilinear->is_linear_in_right();
    case NodeKind::Nonlinear: {
        const Structure st = n.nonlinear->structure();
        return st == Structure::Linear || st == Structure::Affine || st == Structure::Constant;
    }
    case NodeKind::Nary: return n.nary->is_affine() || n.nary->is_linear_in(s);
    default: return false;
    }
}

// The derivative in input r of a derivative node of n (y = D_s n(x)[v] or
// y = D_s n(x)^T w), from second derivatives: holds x and v (or w) by reference.
class SecondDerivative final : public LinearOperator {
public:
    SecondDerivative(NodePtr node, int s, int r, bool transpose, std::vector<const Form*> x, SpacePtr domain,
                     SpacePtr range)
        : node_(std::move(node)), s_(s), r_(r), transpose_(transpose), x_(std::move(x)), d_(std::move(domain)),
          r_space_(std::move(range))
    {
        k_ = node_->inputs.size();
    }
    const SpacePtr& domain() const noexcept override { return d_; }
    const SpacePtr& range() const noexcept override { return r_space_; }
    // Tangent node: u -> D_r D_s n[v, u]. Adjoint node: u -> (D_r D_s n[u, .])^T w in input s.
    void apply(const Form& u, Form& y) const override
    {
        if (transpose_)
            second_transpose(r_, s_, u, *x_[k_], y);
        else
            second(s_, r_, *x_[k_], u, y);
    }
    void apply_transpose(const Form& w, Form& z) const override
    {
        if (transpose_)
            second_transpose(s_, r_, w, *x_[k_], z);
        else
            second_transpose(s_, r_, *x_[k_], w, z);
    }
    std::string name() const override
    {
        return "d" + std::to_string(r_) + (transpose_ ? " adjoint[" : " tangent[") + std::to_string(s_) + "](" +
               node_->name + ")";
    }
    // By coloring in the pattern of the node's dependencies: entries (k, j) where output k of the node reads
    // input r at j (tangent), or (i, j) where some output reads input s at i and input r at j (adjoint, the
    // pattern of A_s^T A_r). The patterns of the node's derivatives at the point and at a positive probe are
    // merged, so a branch or a value that is zero at the point keeps its entries.
    // A branch that switched since (an upwind side) can need entries outside the pattern: then the pattern takes
    // those of the current point too, and the operator's own assembly is the last resort.
    Mat assemble(MatType type) const override
    {
        if (!pattern_) pattern_ = make_pattern(false);
        Mat M = detail::assemble_in_pattern(*this, pattern_.get(), type);
        if (detail::acts_as(*this, M)) return M;
        MatDestroy(&M);
        pattern_ = make_pattern(true);
        M = detail::assemble_in_pattern(*this, pattern_.get(), type);
        if (detail::acts_as(*this, M)) return M;
        MatDestroy(&M);
        return LinearOperator::assemble(type);
    }

private:
    std::vector<const Form*> point() const { return {x_.begin(), x_.begin() + static_cast<std::ptrdiff_t>(k_)}; }

    // The pattern at the point and at a positive probe; with `grow`, also the current pattern.
    std::shared_ptr<std::remove_pointer_t<Mat>> make_pattern(bool grow) const
    {
        std::vector<Form> probes;
        probes.reserve(k_);
        std::vector<const Form*> at_probe;
        for (std::size_t i = 0; i < k_; ++i) {
            probes.push_back(detail::positive_probe(node_->inputs[i]->space, 41 + i));
            at_probe.push_back(&probes.back());
        }
        auto matrix = [&](int q, const std::vector<const Form*>& at) {
            return local_derivative(*node_, q, at, Linearization::Piecewise)->assemble(MATAIJ);
        };
        auto pattern_at = [&](const std::vector<const Form*>& at) {
            Mat Ar = matrix(r_, at);
            if (!transpose_) return Ar;
            Mat As = matrix(s_, at), P = nullptr;
            const PetscErrorCode ierr = MatTransposeMatMult(As, Ar, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &P);
            MatDestroy(&As);
            MatDestroy(&Ar);
            DECLIB_PETSC(ierr);
            return P;
        };
        Mat P = pattern_at(point()), Q = pattern_at(at_probe);
        PetscErrorCode ierr = MatAXPY(P, 1, Q, DIFFERENT_NONZERO_PATTERN);
        MatDestroy(&Q);
        if (!ierr && grow && pattern_) ierr = MatAXPY(P, 1, pattern_.get(), DIFFERENT_NONZERO_PATTERN);
        if (ierr) MatDestroy(&P);
        DECLIB_PETSC(ierr);
        return {P, [](Mat m) { MatDestroy(&m); }};
    }
    // D_a D_b n(x)[p in a, q in b] = out (the pair is symmetric).
    void second(int a, int b, const Form& p, const Form& q, Form& out) const
    {
        if (node_->kind == NodeKind::Nonlinear)
            node_->nonlinear->apply_second_derivative(*x_[0], p, q, out);
        else if (node_->kind == NodeKind::Bilinear)
            node_->bilinear->apply_second_derivative(a, b, *x_[0], *x_[1], p, q, out);
        else
            node_->nary->apply_second_derivative(a, b, point(), p, q, out);
    }
    // (D_b D_a n(x)[p in a])^T w = out, in input b.
    void second_transpose(int a, int b, const Form& p, const Form& w, Form& out) const
    {
        if (node_->kind == NodeKind::Nonlinear)
            node_->nonlinear->apply_second_derivative_transpose(*x_[0], p, w, out);
        else if (node_->kind == NodeKind::Bilinear)
            node_->bilinear->apply_second_derivative_transpose(a, b, *x_[0], *x_[1], p, w, out);
        else
            node_->nary->apply_second_derivative_transpose(a, b, point(), p, w, out);
    }

    NodePtr node_;
    int s_, r_;
    bool transpose_;
    std::vector<const Form*> x_;
    std::size_t k_ = 0;
    SpacePtr d_, r_space_;
    mutable std::shared_ptr<std::remove_pointer_t<Mat>> pattern_; // AIJ, values overwritten by each assembly
};

// The node (inputs of n..., v) -> D_s n(inputs) v, or D_s n(inputs)^T v.
// Its derivatives in the inputs of n are second derivatives of n: those of
// an exactly bilinear node, none where n is linear in the input, and
// otherwise NonlinearOperator::apply_second_derivative(),
// BilinearOperator::apply_second_derivative() or
// NaryOperator::apply_second_derivative() where n has them (not with the
// approximate rule, whose derivative is not the derivative of D_s n). The
// local derivative is built once per point (the forms of the inputs) and
// kept while they are the same objects: it follows their values.
class LocalDerivative final : public NaryOperator {
public:
    LocalDerivative(NodePtr node, int s, Linearization rule, bool transpose, bool data_covector = false,
                    bool approximate_holds_point = false)
        : node_(std::move(node)), s_(s), rule_(rule), transpose_(transpose), data_covector_(data_covector),
          approximate_holds_point_(approximate_holds_point),
          k_(static_cast<int>(node_->inputs.size())),
          bil_(rule != Linearization::Approximate && exactly_bilinear(*node_)),
          lin_(node_->kind == NodeKind::Nary && node_->nary->is_linear()), multi_(bil_)
    {
        // A multilinear n-ary node: D_s n is linear in every other input as well.
        if (node_->kind == NodeKind::Nary && rule != Linearization::Approximate) {
            multi_ = true;
            for (int r = 0; r < k_; ++r)
                if (node_->nary->depends_on(r) && !node_->nary->is_linear_in(r)) multi_ = false;
        }
        for (const auto& c : node_->inputs) in_.push_back(c->space);
        const SpacePtr& xs = node_->inputs[static_cast<std::size_t>(s_)]->space;
        in_.push_back(transpose_ ? node_->space : xs);
        range_ = transpose_ ? xs : node_->space;
        const bool lin_s = linear_in(*node_, s_);
        dep_.assign(static_cast<std::size_t>(k_), true);
        q_.assign(static_cast<std::size_t>(k_), DerivativeQuality::None);
        for (int r = 0; r < k_; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            if (lin_ || (r == s_ && lin_s) || (node_->kind == NodeKind::Nary && !node_->nary->depends_on(r))) {
                dep_[ru] = false;
                continue;
            }
            if (bil_ || rule_ == Linearization::Approximate) continue;
            if (node_->kind == NodeKind::Nonlinear && node_->nonlinear->has_second_derivative())
                q_[ru] = node_->nonlinear->differentiability(2) == DerivativeQuality::Exact
                             ? DerivativeQuality::Exact
                             : DerivativeQuality::Piecewise;
            else if (node_->kind == NodeKind::Nary && node_->nary->has_second_derivative(s_, r))
                q_[ru] = node_->nary->has_exact_derivative(s_) && node_->nary->has_exact_derivative(r)
                             ? DerivativeQuality::Exact
                             : DerivativeQuality::Piecewise;
            else if (node_->kind == NodeKind::Bilinear && node_->bilinear->has_second_derivative(s_, r))
                q_[ru] = node_->bilinear->differentiability(s_, 1) == DerivativeQuality::Exact &&
                                 node_->bilinear->differentiability(r, 1) == DerivativeQuality::Exact
                             ? DerivativeQuality::Exact
                             : DerivativeQuality::Piecewise;
        }
    }
    int num_inputs() const noexcept override { return k_ + 1; }
    const SpacePtr& input(int s) const override { return in_.at(static_cast<std::size_t>(s)); }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        const OpPtr& L = local(x);
        y.clear_data();
        if (transpose_)
            L->apply_transpose(*x[static_cast<std::size_t>(k_)], y);
        else
            L->apply(*x[static_cast<std::size_t>(k_)], y);
    }
    // A node linear in its inputs together has derivatives that do not depend on the point.
    bool is_linear_in(int r) const noexcept override { return r == k_ || (multi_ && r != s_); }
    bool is_linear() const noexcept override { return lin_; }
    bool depends_on(int r) const noexcept override { return r == k_ || (dep_[static_cast<std::size_t>(r)] && !(bil_ && r == s_)); }
    bool has_exact_derivative(int r) const noexcept override
    {
        return r == k_ || bil_ || lin_ || !dep_[static_cast<std::size_t>(r)] ||
               q_[static_cast<std::size_t>(r)] == DerivativeQuality::Exact;
    }
    bool has_piecewise_derivative(int r) const noexcept override
    {
        return has_exact_derivative(r) || q_[static_cast<std::size_t>(r)] == DerivativeQuality::Piecewise;
    }
    bool has_approximate_derivative(int r) const noexcept override
    {
        return r == k_ || (!approximate_holds_point_ && has_piecewise_derivative(r));
    }
    OpPtr derivative(int r, const std::vector<const Form*>& x) const override
    {
        if (r == k_) {
            const OpPtr L = local(x);
            return transpose_ ? transpose(L) : L;
        }
        if (bil_ && r != s_) {
            const Form* v = x[static_cast<std::size_t>(k_)];
            if (transpose_) return std::make_shared<const PartialTransposeDerivative>(node_->bilinear, s_, v);
            // B(v, b) in b is fix_left(v); B(a, v) in a is fix_right(v).
            return s_ == 0 ? node_->bilinear->fix_left(*v) : node_->bilinear->fix_right(*v);
        }
        if (q_[static_cast<std::size_t>(r)] != DerivativeQuality::None) {
            // Tangent node: input r -> range of n; adjoint node: input r -> input s.
            return std::make_shared<const SecondDerivative>(node_, s_, r, transpose_, x, in_.at(static_cast<std::size_t>(r)),
                                                            range_);
        }
        throw TypeError(name() + ": the second derivative of " + node_->name + " is not available");
    }
    OpPtr piecewise_derivative(int r, const std::vector<const Form*>& x) const override
    {
        if (!has_piecewise_derivative(r))
            throw TypeError(name() + ": the second derivative of " + node_->name + " is not available");
        return derivative(r, x);
    }
    // The direction (or covector) carries data where the node reads (or writes) them, and the data of the point
    // enter where the node reads them and its derivative depends on the input.
    bool reads_data(int r) const noexcept override
    {
        if (r == k_) return transpose_ ? node_writes_data(*node_) : node_reads_data(*node_, s_);
        return depends_on(r) && node_reads_data(*node_, r);
    }
    bool writes_data() const noexcept override
    {
        return transpose_ ? node_reads_data(*node_, s_) : node_writes_data(*node_);
    }
    // In the point: the second derivatives carry the data where the node's derivatives in both inputs do (for an
    // exactly bilinear node the derivative is the node with one input fixed).
    bool has_data_derivative(int r) const noexcept override
    {
        if (r == k_ || !reads_data(r)) return true;
        const bool in_r = node_data_derivative(*node_, r, false) && node_data_derivative(*node_, r, true);
        if (bil_) return in_r;
        return in_r && node_data_derivative(*node_, s_, false) && node_data_derivative(*node_, s_, true);
    }
    std::string name() const override
    {
        return std::string(transpose_ ? "adjoint" : "tangent") + "[" + std::to_string(s_) + "](" + node_->name + ")";
    }
    // The tangent or adjoint statements of the node's own statements (exact
    // and active-branch rules only): forward mode on its expressions, or
    // their transposes in gather form. Not for nodes that read or write
    // data unless their derivatives carry it. When input s shares its field
    // with another input (MassFluxRatio(h, F, F)), the node is lowered with
    // a stand-in field for input s, differentiated in that one, and the
    // stand-in renamed back.
    bool lower(ir::NodeBuilder& b) const override
    {
        if (!b.keeps_partials() || varies_with_a_direction()) return lower_as(b, false);
        std::vector<int> inputs;
        for (int r = 0; r < b.inputs(); ++r) inputs.push_back(b.input(r));
        ir::NodeBuilder storing(b.program(), inputs, b.output());
        storing.set_for_adjoint(b.for_adjoint());
        if (!lower_as(storing, true)) return lower_as(b, false);
        b.take(storing);
        return true;
    }

private:
    // Whether the partials depend on the direction of a first derivative, which seldom stays from one application to
    // the next: those of D n(x)[v] in x. (Those of D n(x)^T w stay in the products of a Hessian at one state.)
    bool varies_with_a_direction() const
    {
        const auto* first = dynamic_cast<const LocalDerivative*>(node_->nary.get());
        return first && !first->transpose_ && s_ < first->k_;
    }
    // lower(), or with keep_partials with the partials stored where that makes a second application at a state faster.
    bool lower_as(ir::NodeBuilder& b, bool keep_partials) const
    {
        if (!transpose_) return lower_in(b, keep_partials, nullptr);
        // An adjoint through many temporaries is first gathered by their covectors alone once its other forms grow large,
        // and again with those where that does not work out.
        std::vector<int> inputs;
        for (int r = 0; r < b.inputs(); ++r) inputs.push_back(b.input(r));
        ir::NodeBuilder first(b.program(), inputs, b.output());
        first.set_for_adjoint(b.for_adjoint());
        bool again = false;
        if (lower_in(first, keep_partials, &again)) {
            b.take(first);
            return true;
        }
        if (again) return lower_in(b, keep_partials, nullptr);
        return first.why().empty() ? false : b.refuse(first.why());
    }
    // `again` (null: never): set where only the covectors of the temporaries were gathered and that did not do.
    bool lower_in(ir::NodeBuilder& b, bool keep_partials, bool* again) const
    {
        if (rule_ == Linearization::Approximate || b.inputs() != k_ + 1) return false;
        // With data, the derivative carries those of the direction (or the covector).
        const bool data = node_reads_data(*node_, s_) || node_writes_data(*node_);
        if (data && !node_data_derivative(*node_, s_, transpose_))
            return b.refuse(name() + ": no derivative in the boundary data");
        if (node_->kind == NodeKind::Nary && !node_->nary->lowers_derivative(s_)) return false;
        if (transpose_ && node_->kind == NodeKind::Nary && !node_->nary->lowers_adjoint(s_)) return false;
        if (transpose_ && node_->kind == NodeKind::Bilinear && !node_->bilinear->lowers_adjoint(s_)) return false;
        bool must_store =
            transpose_ && ((node_->kind == NodeKind::Bilinear && node_->bilinear->stores_adjoint_partials(s_)) ||
                           (node_->kind == NodeKind::Nary && node_->nary->stores_adjoint_partials(s_)));
        const int field_s = b.input(s_), v = b.input(k_);
        ir::Program& p = b.program();
        bool shared = false;
        for (int r = 0; r < k_; ++r) shared = shared || (r != s_ && b.input(r) == field_s);
        // A constant input (the point of a derivative graph, often a zero form) would fold in the node's
        // lowering (its exterior values and natural data read as zero), and with it the reads to differentiate.
        const ir::Field fs = p.field(field_s); // a copy: add_temporary() may grow the field list
        const bool constant = fs.role == ir::Role::Parameter && fs.fixed;
        int xs = field_s;
        if (shared || constant) {
            // Only where the stand-in reads as the field would: no data read, an argument or a node's value; a
            // constant's stand-in reads as a form with data.
            if (shared && !constant &&
                (data || (fs.role != ir::Role::Argument && fs.role != ir::Role::Value) || fs.node <= -2))
                return b.refuse(name() + ": the input is read as another input too, with boundary data");
            xs = p.add_temporary(fs.space, "input " + std::to_string(s_) + " of " + node_->name + ", read as " + fs.name);
            if (constant) p.set_exterior(xs, ir::Exterior::Data);
            shared = true;
        }
        // Reads of the stand-in become reads of the field again.
        ir::RefMemo fixed;
        const auto fix = [&](ir::Ref r) { return shared ? ir::renamed(p, r, xs, field_s, &fixed) : r; };
        const auto fix_all = [&](std::vector<ir::Statement> sts) {
            for (auto& t : sts) t.value = fix(t.value);
            return sts;
        };
        std::vector<int> inputs;
        for (int r = 0; r < k_; ++r) inputs.push_back(r == s_ ? xs : b.input(r));
        // The node's statements, written as if into the field of its value
        // (the tangent's output, or the covector, which have its space).
        ir::NodeBuilder fb(p, inputs, transpose_ ? v : b.output());
        fb.set_for_adjoint(transpose_ || b.for_adjoint());
        if (!ir::lower_node(fb, *node_)) return b.refuse(fb.why());
        if (fb.clamps_at_walls()) b.set_clamps_at_walls();
        // An adjoint too large to write out in terms of its inputs (below) has no derivatives here.
        const auto of_the_node = [&](const ir::Access& a) {
            return ir::is_temporary(p, a.field) && std::find(inputs.begin(), inputs.end(), a.field) == inputs.end();
        };
        if (fb.stored())
            for (const auto& t : fb.statements())
                if (!ir::ReadSets(p, t.value, of_the_node).reads().empty())
                    return b.refuse(node_->name + " has values only through stored temporaries");
        // Natural data written on the faces have corners derived from them: the covector takes in what those pass back.
        bool outside = false;
        for (const auto& t : fb.statements())
            if (t.region.kind == ir::Region::Kind::Outside) outside = true;
        const bool corners = outside && transpose_ && fb.data_write().faces && !data_covector_ &&
                             detail::has_derived_corners(*node_->space);
        const ir::DataWrite& dw = fb.data_write();
        if (transpose_ && !ir::adjoint_fits(p, fb.statements(), xs, !dw.fold && !dw.owned && dw.layers == 0))
            return b.refuse(name() + ": the gather form reads beyond the ghost layers");
        const auto dot = [&](const ir::Access& a) {
            return a.field == xs ? p.read_like(a, v) : ir::Ref(-1);
        };
        // The node's reductions (scaling by a scalar of the forms): computed
        // again here, with their tangents or the adjoints of their scalars.
        const auto& red = fb.reductions();
        for (const auto& r : red) {
            ir::Reduction fr = r;
            fr.terms = fix_all(fr.terms);
            fr.stored_terms.clear(); // of the temporaries that the node stores itself, which this one does not have
            if (shared && fr.field == xs) fr.field = field_s;
            b.reduce(std::move(fr));
        }
        std::vector<ir::Statement> st;
        // The adjoint's partials times the cotangent as a temporary, which host kernels may buffer.
        ir::GatherLocals gl;
        // A lowering with temporaries (Step::locals: TriskQ's edge values, the inner values of a Lie derivative,
        // the face values of an extrusion): the adjoint through them, one gather per temporary. The adjoint of
        // temporary u at q gathers the statements' values in terms of the temporaries (Step::local_values) from
        // the covector, and the values of the temporaries that read u from their own adjoints; the covector of
        // input s gathers the temporaries' statements from those adjoints, and the statements' direct reads of
        // input s from the covector. The partials of a temporary's expression are then taken once per point of
        // the temporary, where those of the expanded statements recompute it at every read (the edge values of
        // TriskQ about ten times per point).
        std::set<int> forward_fields; // the node's temporaries, and r with their values in place, once chained
        std::function<ir::Ref(ir::Ref)> expand_temporaries;
        // The operations of statements with the temporaries' values in place, counted without writing them out:
        // expressions far beyond what a kernel can hold (tens of millions of operations for the second derivative
        // of a mixing ratio with block bounds in 3D) would take gigabytes to build and be dropped.
        std::function<std::size_t(const std::vector<ir::Statement>&)> expanded_size;
        // An adjoint through temporaries has a form to store, and is written out only where one kernel might hold it.
        const std::size_t too_large =
            transpose_ && !fb.locals().empty() ? 2 * ir::max_derivative_nodes : ir::max_expanded_nodes;
        bool written_out = true; // the statements' values in terms of the inputs are in st
        std::optional<ir::StoredTangent> from_partials; // a tangent whose partials are stored
        bool in_passes = false; // stored partials read the node's temporaries, which are stored before them
        // The adjoint with the covectors of the node's temporaries stored too, each gathered once from the partials in
        // the reads of that temporary (null: not chained()). Those of the temporaries' own reads otherwise take in the
        // covector at every point, which gathers the partials of all statements that read the temporary again.
        std::set<int> covector_fields; // those that hold them
        std::function<std::optional<ir::GatherLocals>()> covectors;
        bool only_covectors = false; // gl is that form, the others were not built
        std::vector<std::pair<std::size_t, ir::Ref>> from_reductions; // by statement of the adjoint: added to its value
        // The reads beyond the ghost layers at walls that a select never picks, where the node's lowering has such.
        std::map<unsigned, ir::RefMemo> clamped;
        const auto clamp = [&](std::vector<ir::Statement>& sts) {
            if (!fb.clamps_at_walls()) return;
            for (auto& t : sts) t.value = ir::clamped_at_walls(p, t.value, t.stratum, &clamped[t.stratum]);
        };
        const auto chained = [&]() {
            const auto& locals = fb.locals();
            const std::vector<ir::Ref> lv = fb.local_values();
            if (locals.empty() || lv.empty() || outside) return false;
            const bool data = node_reads_data(*node_, s_);
            using Key = std::pair<unsigned, int>;
            std::map<int, std::vector<ir::Statement>> of; // the statements of each temporary
            std::vector<int> temps;
            for (const auto& t : locals) {
                if (t.region.kind != ir::Region::Kind::Owned) return false;
                if (!of.count(t.field)) temps.push_back(t.field);
                of[t.field].push_back(t);
            }
            // The temporaries that r reads.
            const auto temps_read = [&](ir::Ref root) {
                std::set<int> found;
                ir::RefSet seen;
                std::function<void(ir::Ref)> walk = [&](ir::Ref r) {
                    if (r < 0 || !seen.insert(r)) return;
                    const ir::Node& n = p.node(r);
                    if (n.op == ir::Op::Read) {
                        const int f = p.accesses()[static_cast<std::size_t>(n.index)].field;
                        if (of.count(f)) found.insert(f);
                    }
                    for (ir::Ref c : ir::operands(n)) walk(c);
                };
                walk(root);
                return found;
            };
            std::map<int, std::set<int>> read_by; // the temporaries that read each one
            for (const auto& t : locals)
                for (int f : temps_read(t.value)) read_by[f].insert(t.field);
            // Each after all that read it.
            std::vector<int> order;
            std::set<int> done;
            std::function<void(int)> visit = [&](int u) {
                if (!done.insert(u).second) return;
                for (int w : read_by[u]) visit(w);
                order.push_back(u);
            };
            for (int u : temps) visit(u);
            // r with the temporaries' values in place of their reads (as the emitter inlines them).
            bool missing = false;
            using Key3 = std::tuple<int, unsigned, int>;
            std::map<Key3, ir::Ref> full; // their values in terms of the inputs
            const auto shifts = std::make_shared<ir::ShiftMemo>();
            const auto expanded = [&](ir::Ref r) {
                return ir::substituted(p, r, [&](const ir::Access& a) -> ir::Ref {
                    if (!of.count(a.field)) return -1;
                    const auto it = full.find({a.field, a.stratum, a.component});
                    if (a.exterior || it == full.end()) {
                        missing = true;
                        return p.constant(0);
                    }
                    return ir::shifted(p, it->second, a.offset, shifts.get());
                });
            };
            for (std::size_t k = order.size(); k-- > 0;)
                for (const auto& t : of[order[k]])
                    full[{t.field, t.stratum, t.component}] = expanded(t.value);
            // Those that do not depend on input s (the weights of a frozen reconstruction) have no part in its adjoint.
            std::set<int> depend;
            for (std::size_t k = order.size(); k-- > 0;)
                for (const auto& t : of[order[k]]) {
                    const ir::ReadSets reads(
                        p, t.value, [&](const ir::Access& a) { return a.field == xs || depend.count(a.field) > 0; });
                    if (!reads.reads().empty()) depend.insert(order[k]);
                }
            std::erase_if(order, [&](int u) { return !depend.count(u); });
            // Every read of a temporary at another offset is another copy of its value.
            struct Copies {
                std::map<Key3, std::pair<std::size_t, std::set<std::pair<Key3, ir::Offset>>>> of; // size, reads
            };
            const auto copies = std::make_shared<Copies>();
            const auto temporaries_in = [&p](const std::vector<ir::Statement>& sts, const std::map<Key3, ir::Ref>& of) {
                std::set<std::pair<Key3, ir::Offset>> found;
                ir::RefSet seen;
                std::vector<ir::Ref> stack;
                for (const auto& t : sts) stack.push_back(t.value);
                while (!stack.empty()) {
                    const ir::Ref r = stack.back();
                    stack.pop_back();
                    if (r < 0 || !seen.insert(r)) continue;
                    const ir::Node& n = p.node(r);
                    if (n.op == ir::Op::Read) {
                        const ir::Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
                        const Key3 k{a.field, a.stratum, a.component};
                        if (of.count(k)) found.insert({k, a.offset});
                    }
                    for (ir::Ref c : ir::operands(n)) stack.push_back(c);
                }
                return found;
            };
            for (const auto& t : locals)
                copies->of[{t.field, t.stratum, t.component}] = {ir::size(p, {t}), temporaries_in({t}, full)};
            expanded_size = [&p, copies, full, temporaries_in](const std::vector<ir::Statement>& sts) {
                std::size_t n = ir::size(p, sts);
                auto next = temporaries_in(sts, full);
                std::set<std::pair<Key3, ir::Offset>> all;
                while (!next.empty()) {
                    std::set<std::pair<Key3, ir::Offset>> found;
                    for (const auto& [k, at] : next) {
                        if (!all.insert({k, at}).second) continue;
                        const auto& [size, reads] = copies->of.at(k);
                        n += size;
                        for (const auto& [k2, m] : reads)
                            found.insert({k2, ir::Offset{at[0] + m[0], at[1] + m[1], at[2] + m[2]}});
                    }
                    next = std::move(found);
                }
                return n;
            };
            std::vector<ir::Statement> values = fb.statements();
            for (std::size_t k = 0; k < values.size(); ++k) {
                if (values[k].region.kind != ir::Region::Kind::Owned) return false;
                if (k < lv.size() && lv[k] >= 0) values[k].value = lv[k];
            }
            // The covector from the direct reads (in terms of the temporaries, which become the derivative's
            // too), then from each temporary's statements. The data parts of all are gathered alike
            // (DataWrite::fold): again when only some of them need it.
            struct Part {
                std::vector<ir::Statement> statements;
                ir::GatherLocals locals;
                bool folded = false;
            };
            // The statements of the covector, by where they write.
            struct Targets {
                std::vector<ir::Statement> statements; // their values are not set
                std::map<std::tuple<ir::Region::Kind, unsigned, int>, std::size_t> place;
                std::size_t at(const ir::Statement& t)
                {
                    const auto [it, added] = place.try_emplace({t.region.kind, t.stratum, t.component}, statements.size());
                    if (added) {
                        statements.push_back(t);
                        statements.back().value = -1;
                    }
                    return it->second;
                }
            };
            // The form with a covector stored for each temporary (GatherLocals::values by target): from the direct reads,
            // and then from each temporary's statements and its covector. None where a statement writes elsewhere than the
            // targets, unless `add` makes new ones. `folded`: how the data parts are gathered (Part::folded).
            const auto through_covectors = [&, this, of, order, read_by, values, data](
                                               const Part& direct, Targets& to, bool add_targets, bool sum_exterior,
                                               bool& folded) -> std::optional<ir::GatherLocals> {
                ir::GatherLocals out = direct.locals;
                std::vector<ir::Ref> total(to.statements.size(), -1);
                const auto collect = [&](const std::vector<ir::Statement>& sts, const ir::GatherLocals* g) {
                    const bool has = g && (!g->fields.empty() || !g->stored_fields.empty());
                    for (std::size_t k = 0; k < sts.size(); ++k) {
                        ir::Ref v = sts[k].value;
                        if (has && g->values[k] >= 0) v = g->values[k];
                        else if (has && g->stored_values[k] >= 0) v = g->stored_values[k];
                        if (!add_targets && !to.place.count({sts[k].region.kind, sts[k].stratum, sts[k].component}))
                            return false;
                        const std::size_t at = to.at(sts[k]);
                        if (at == total.size()) total.push_back(-1);
                        total[at] = total[at] < 0 ? v : p.add(total[at], v);
                    }
                    return true;
                };
                if (!collect(direct.statements, &direct.locals)) return std::nullopt;
                std::map<int, int> covector; // by temporary: the one that holds its covector
                const int group = p.new_local_group();
                const auto cotangent = [&](int u) {
                    return [&p, c = covector.at(u)](const ir::Statement& t, const ir::Offset& m) {
                        return p.read(c, t.stratum, t.component, m);
                    };
                };
                const bool fold = folded;
                for (int u : order) {
                    std::map<Key, ir::Ref> at;
                    const auto add = [&](const ir::Statement& t, ir::Ref v) {
                        ir::Ref& acc = at.try_emplace({t.stratum, t.component}, -1).first->second;
                        acc = acc < 0 ? v : p.add(acc, v);
                    };
                    ir::GatherLocals g;
                    g.at_point = true;
                    g.max_expanded = 0;
                    const auto from_values = ir::adjoint_statements(p, values, u, v, u, false, &g);
                    for (std::size_t k = 0; k < from_values.size(); ++k)
                        add(from_values[k], k < g.values.size() && g.values[k] >= 0 ? g.values[k] : from_values[k].value);
                    out.fields.insert(out.fields.end(), g.fields.begin(), g.fields.end());
                    out.locals.insert(out.locals.end(), g.locals.begin(), g.locals.end());
                    if (const auto readers = read_by.find(u); readers != read_by.end())
                        for (int w : readers->second)
                            for (const auto& t : ir::adjoint_statements(p, of.at(w), u, u, cotangent(w), w, nullptr))
                                add(t, t.value);
                    const SpacePtr space = p.field(u).space;
                    covector[u] = p.add_temporary(space, "the covector of " + p.field(u).what, group);
                    covector_fields.insert(covector[u]);
                    out.fields.push_back(covector[u]);
                    for (const auto& [key, v] : at)
                        out.locals.push_back(ir::Statement{covector[u], key.first, key.second, ir::Region{}, v});
                    // Each point takes the partials in input s at every offset: blocks in 3D with a tanh switch have
                    // millions of operations there, more than a kernel takes. (Without the others, all that is left.)
                    if (!add_targets && ir::too_large_to_expand(p, of.at(u), xs, ir::max_stored_nodes)) return std::nullopt;
                    bool this_folded = fold;
                    const auto from_u = ir::adjoint_statements(p, of.at(u), xs, b.output(), cotangent(u), u, nullptr, data,
                                                               &this_folded, sum_exterior);
                    folded = folded || this_folded;
                    if (!collect(from_u, nullptr)) return std::nullopt;
                }
                for (ir::Ref& r : total)
                    if (r < 0) r = p.constant(0);
                out.values = std::move(total);
                out.stored_values.clear();
                return out;
            };
            // What adds to the exterior values is written to all of them at the point, or gathered at the boundary and
            // summed over the ranks (sum_exterior): one kind for all parts, since one would write over the other.
            const auto mixes_exterior = [](const auto& statements) {
                const auto writes = [&](ir::Region::Kind kind) {
                    return std::any_of(statements.begin(), statements.end(),
                                       [&](const ir::Statement& t) { return t.region.kind == kind; });
                };
                return writes(ir::Region::Kind::Exterior) && writes(ir::Region::Kind::ExteriorBoundary);
            };
            const auto cot_v = [&](const ir::Statement& t, const ir::Offset& m) {
                return p.read(v, t.stratum, t.component, m);
            };
            // The adjoint of each temporary at a point, by its stratum and component (in terms of the
            // temporaries).
            const std::size_t before_bars = p.nodes().size();
            std::map<int, std::map<Key, ir::Ref>> bar;
            const auto cotangent = [&](int u) {
                return [&p, at = bar[u], shifts](const ir::Statement& t, const ir::Offset& m) {
                    const auto it = at.find({t.stratum, t.component});
                    return it == at.end() ? p.constant(0) : ir::shifted(p, it->second, m, shifts.get());
                };
            };
            for (int u : order) {
                std::map<Key, ir::Ref> at;
                const auto add = [&](const std::vector<ir::Statement>& part) {
                    for (const auto& t : part) {
                        if (t.region.kind != ir::Region::Kind::Owned) return false;
                        ir::Ref& acc = at.try_emplace({t.stratum, t.component}, -1).first->second;
                        acc = acc < 0 ? t.value : p.add(acc, t.value);
                    }
                    return true;
                };
                if (!add(ir::adjoint_statements(p, values, u, v, u, false))) return false;
                for (int w : read_by[u])
                    if (!add(ir::adjoint_statements(p, of[w], u, u, cotangent(w), w, nullptr))) return false;
                bar[u] = std::move(at);
                // Each takes in those of the temporaries that read it, at every offset: the sums that blocks in 3D take axis
                // by axis make tens of millions of operations, gigabytes, for a form that no kernel can hold.
                if (again && !corners && p.nodes().size() - before_bars > ir::max_stored_nodes) {
                    only_covectors = true;
                    break;
                }
            }
            if (only_covectors) {
                bar.clear();
                const auto undefined = [&](const ir::Access& a) {
                    return of.count(a.field) && (a.exterior || !full.count({a.field, a.stratum, a.component}));
                };
                for (const auto& t : values) missing = missing || !ir::ReadSets(p, t.value, undefined).reads().empty();
                for (bool fold = false, sum_exterior = false; !missing;) {
                    Part direct;
                    direct.locals.max_expanded = 0;
                    direct.locals.at_point = keep_partials;
                    direct.folded = fold;
                    direct.statements = ir::adjoint_statements(p, values, xs, b.output(), cot_v, v, &direct.locals, data,
                                                               &direct.folded, sum_exterior);
                    Targets to;
                    bool folded = direct.folded;
                    auto c = through_covectors(direct, to, true, sum_exterior, folded);
                    if (folded && !fold) {
                        fold = true;
                        continue;
                    }
                    if (!sum_exterior && mixes_exterior(to.statements)) {
                        sum_exterior = true;
                        continue;
                    }
                    if (fold) {
                        ir::DataWrite w;
                        w.fold = true;
                        b.set_data_write(std::move(w));
                    }
                    st = std::move(to.statements);
                    gl = std::move(*c);
                    for (std::size_t k = 0; k < st.size(); ++k) st[k].value = gl.values[k];
                    written_out = false;
                    forward_fields.insert(temps.begin(), temps.end());
                    return true;
                }
                *again = true;
                return false;
            }
            std::vector<Part> parts;
            bool expand = true;
            for (bool fold = false, sum_exterior = false;;) {
                parts.clear();
                bool any = false;
                // Each part may be small enough and their sum far too large: then the others are not written out.
                const std::size_t before = p.nodes().size();
                std::vector<ir::Statement> so_far;
                for (std::size_t k = 0; k <= order.size(); ++k) {
                    Part q;
                    q.folded = fold;
                    expand = expand && (p.nodes().size() - before <= too_large || ir::size(p, so_far) <= too_large);
                    q.locals.max_expanded = expand ? too_large : 0;
                    q.locals.at_point = keep_partials;
                    if (k == 0)
                        q.statements = ir::adjoint_statements(p, values, xs, b.output(), cot_v, v, &q.locals, data,
                                                              &q.folded, sum_exterior);
                    else
                        q.statements = ir::adjoint_statements(p, of[order[k - 1]], xs, b.output(), cotangent(order[k - 1]),
                                                              order[k - 1], &q.locals, data, &q.folded, sum_exterior);
                    any = any || q.folded;
                    expand = expand && q.locals.expanded;
                    so_far.insert(so_far.end(), q.statements.begin(), q.statements.end());
                    parts.push_back(std::move(q));
                }
                if (!sum_exterior && mixes_exterior(so_far)) {
                    sum_exterior = true;
                    continue;
                }
                if (!any || fold) {
                    if (fold) {
                        ir::DataWrite w;
                        w.fold = true;
                        b.set_data_write(std::move(w));
                    }
                    break;
                }
                fold = true;
            }
            std::vector<ir::Statement> sum;
            std::vector<ir::Ref> kept, stored; // in terms of the partials: always, and where these are stored
            Targets targets;
            bool any_locals = false, forward_temps = false;
            {
                std::vector<ir::Statement> all;
                for (const auto& q : parts) all.insert(all.end(), q.statements.begin(), q.statements.end());
                written_out = std::all_of(parts.begin(), parts.end(), [](const Part& q) { return q.locals.expanded; }) &&
                              expanded_size(all) <= too_large;
                // What expanded() checks.
                const auto undefined = [&](const ir::Access& a) {
                    return of.count(a.field) && (a.exterior || !full.count({a.field, a.stratum, a.component}));
                };
                if (!written_out)
                    for (const auto& t : all) missing = missing || !ir::ReadSets(p, t.value, undefined).reads().empty();
            }
            for (const auto& q : parts) {
                const ir::GatherLocals& g = q.locals;
                const bool has = !g.fields.empty() || !g.stored_fields.empty();
                for (std::size_t k = 0; k < q.statements.size(); ++k) {
                    const ir::Statement& t = q.statements[k];
                    const std::size_t at = targets.at(t);
                    if (at == sum.size()) {
                        sum.push_back(targets.statements.back());
                        kept.push_back(-1);
                        stored.push_back(-1);
                    }
                    const auto accumulate = [&](ir::Ref& acc, ir::Ref r) { acc = acc < 0 ? r : p.add(acc, r); };
                    const ir::Ref l = has && g.values[k] >= 0 ? g.values[k] : t.value;
                    forward_temps = forward_temps || !temps_read(l).empty();
                    accumulate(sum[at].value, written_out ? expanded(t.value) : t.value);
                    accumulate(kept[at], l);
                    accumulate(stored[at], has && g.stored_values[k] >= 0 ? g.stored_values[k] : l);
                }
                if (has) {
                    any_locals = true;
                    gl.fields.insert(gl.fields.end(), g.fields.begin(), g.fields.end());
                    gl.locals.insert(gl.locals.end(), g.locals.begin(), g.locals.end());
                    gl.stored_fields.insert(gl.stored_fields.end(), g.stored_fields.begin(), g.stored_fields.end());
                    gl.stored_locals.insert(gl.stored_locals.end(), g.stored_locals.begin(), g.stored_locals.end());
                    for (const auto& t : g.locals) forward_temps = forward_temps || !temps_read(t.value).empty();
                }
            }
            if (missing) return false;
            covectors = [=, direct = parts.front(), at = targets]() mutable {
                const bool sum_exterior = std::any_of(at.place.begin(), at.place.end(), [](const auto& kv) {
                    return std::get<0>(kv.first) == ir::Region::Kind::ExteriorBoundary;
                });
                bool folded = direct.folded;
                auto c = through_covectors(direct, at, false, sum_exterior, folded);
                return folded == direct.folded ? std::move(c) : std::nullopt;
            };
            if (forward_temps) {
                // The derivative's statements read the node's temporaries: computed by the derivative too.
                any_locals = true;
                gl.fields.insert(gl.fields.end(), temps.begin(), temps.end());
                gl.locals.insert(gl.locals.end(), locals.begin(), locals.end());
            }
            st = std::move(sum);
            if (any_locals) {
                gl.values = std::move(kept);
                gl.stored_values = std::move(stored);
                // Only the statements in the domain are computed from the partials unless these are stored.
                for (std::size_t k = 0; k < st.size(); ++k)
                    if (st[k].region.kind != ir::Region::Kind::Owned) gl.values[k] = -1;
            }
            forward_fields.insert(temps.begin(), temps.end());
            expand_temporaries = [&p, full, shifts, done = std::make_shared<ir::RefMemo>()](ir::Ref r) {
                return ir::substituted(
                    p, r,
                    [&](const ir::Access& a) -> ir::Ref {
                        const auto it = full.find({a.field, a.stratum, a.component});
                        return it == full.end() ? ir::Ref(-1) : ir::shifted(p, it->second, a.offset, shifts.get());
                    },
                    done.get());
            };
            // Partials that go to storage are computed from the inputs, and those of a temporary take in the
            // adjoint of the temporary: where that reads beyond the ghost layers (velocities of order 4 averaged
            // at the faces beside a cell), from the node's temporaries, stored before them (ir::stored_passes()), or
            // else the partials of the expanded statements, which read what the node reads.
            std::string why;
            if (!written_out || !ir::reads_fit(p, st, why)) {
                std::vector<ir::Statement> stored_partials;
                for (const auto* part : {&gl.locals, &gl.stored_locals})
                    for (const auto& t : *part)
                        if (!forward_fields.count(t.field)) stored_partials.push_back(t);
                const std::size_t expanded_partials = expanded_size(stored_partials);
                const auto in_inputs = [&] {
                    if (expanded_partials > ir::max_expanded_nodes) return false;
                    for (auto& t : stored_partials) t.value = expand_temporaries(t.value);
                    return ir::reads_fit(p, stored_partials, why);
                };
                // From the temporaries first where the expanded partials are large.
                const bool large = expanded_partials > too_large;
                if (large || !in_inputs()) {
                    std::vector<ir::Statement> passes = locals;
                    for (const auto* part : {&gl.locals, &gl.stored_locals})
                        passes.insert(passes.end(), part->begin(), part->end());
                    clamp(passes);
                    in_passes = ir::reads_fit(p, passes, why);
                    if (!in_passes && !(large && in_inputs())) {
                        forward_fields.clear();
                        expand_temporaries = nullptr;
                        covectors = nullptr;
                        b.set_data_write({});
                        return false;
                    }
                }
            }
            return true;
        };
        if (transpose_) {
            if (!chained()) {
                if (only_covectors) return false;
                gl = {};
                // (Larger ones store their partials, below.)
                gl.max_expanded = corners ? ir::max_expanded_nodes : 2 * ir::max_derivative_nodes;
                gl.at_point = keep_partials;
                in_passes = false;
                bool folded = false;
                st = ir::adjoint_statements(p, fb.statements(), xs, v, b.output(),
                                            outside || node_reads_data(*node_, s_), &gl, &folded);
                written_out = gl.expanded;
                if (folded) {
                    // The data part gathered over the owned forward points: the copies summed after the step.
                    ir::DataWrite w;
                    w.fold = true;
                    b.set_data_write(std::move(w));
                }
            }
            if (corners) {
                // In every read of the covector, which the statements then compute from without temporaries.
                if (!written_out) return b.refuse(name() + ": the transpose of corner data in a derivative this large");
                gl = {};
                bool fits = true;
                const auto shares = detail::corner_covector(p, node_->space, v, fits);
                ir::RefMemo done;
                for (auto& t : st)
                    t.value = ir::substituted(
                        p, t.value,
                        [&](const ir::Access& a) { return a.field == v ? shares(a) : ir::Ref(-1); }, &done);
                if (!fits) return b.refuse(name() + ": the corner data reach beyond the ranks at the walls");
            }
            // Which reductions depend on input s, themselves or through an earlier one that their terms read.
            std::vector<char> active(red.size(), 0);
            std::set<int> active_scalars;
            for (std::size_t k = 0; k < red.size(); ++k) {
                const auto& r = red[k];
                if (r.op == ir::Reduce::Component) {
                    if (r.field == xs) return b.refuse(name() + ": the covector of a number is not on the grid");
                    continue;
                }
                for (const auto& t : r.terms)
                    active[k] = active[k] || ir::tangent(
                                                 p, t.value,
                                                 [&](const ir::Access& a) {
                                                     return a.field == xs ? p.constant(1) : ir::Ref(-1);
                                                 },
                                                 [&](int q) {
                                                     return active_scalars.count(q) ? p.constant(1) : ir::Ref(-1);
                                                 }) >= 0;
                if (!active[k]) continue;
                if (r.op != ir::Reduce::Sum) return b.refuse(name() + ": the derivative of a maximum is a point covector");
                active_scalars.insert(r.scalar);
            }
            // From the last to the first: the adjoint of a reduction gathers those of the later ones.
            std::vector<ir::Ref> bars(red.size(), -1);
            for (std::size_t k = red.size(); k-- > 0;) {
                const auto& r = red[k];
                if (!active[k]) continue;
                // rbar = sum over the values of the cotangent times de/dr ...
                std::vector<ir::Statement> terms;
                for (std::size_t j = k + 1; j < red.size(); ++j) {
                    if (bars[j] < 0) continue;
                    for (const auto& t : red[j].terms) {
                        const ir::Ref d = ir::tangent(
                            p, t.value, [](const ir::Access&) { return ir::Ref(-1); },
                            [&](int q) { return q == r.scalar ? p.constant(1) : ir::Ref(-1); });
                        if (d >= 0)
                            terms.push_back(ir::Statement{t.field, t.stratum, t.component, ir::Region{},
                                                          p.multiply(bars[j], d)});
                    }
                }
                for (const auto& f : fb.statements()) {
                    const ir::Ref d = ir::tangent(
                        p, f.value, [](const ir::Access&) { return ir::Ref(-1); },
                        [&](int k) { return k == r.scalar ? p.constant(1) : ir::Ref(-1); });
                    if (d >= 0 && f.region.kind != ir::Region::Kind::Owned)
                        return b.refuse(name() + ": data outside the domain that depend on a sum over it");
                    if (d >= 0)
                        terms.push_back(ir::Statement{f.field, f.stratum, f.component, ir::Region{},
                                                      p.multiply(p.read(v, f.stratum, f.component), d)});
                }
                if (terms.empty()) continue;
                const ir::Ref rbar = p.reduced_scalar();
                bars[k] = rbar;
                b.reduce(ir::Reduction{ir::Reduce::Sum, p.node(rbar).index, fix_all(std::move(terms))});
                // ... times the gather form of the terms' derivatives.
                const auto g = ir::adjoint_statements(p, r.terms, xs, b.output(),
                                                      [&](const ir::Statement&, const ir::Offset&) { return rbar; });
                // Added to the statement of the same cells (the covector's exterior and outside parts, which
                // the reduction does not reach, stay as they are).
                for (const auto& t : g) {
                    auto it = std::find_if(st.begin(), st.end(), [&](const ir::Statement& u) {
                        return u.stratum == t.stratum && u.component == t.component && u.region.kind == t.region.kind;
                    });
                    if (it == st.end()) return b.refuse(name() + ": a reduction over cells without a statement");
                    it->value = p.add(it->value, t.value);
                    from_reductions.emplace_back(static_cast<std::size_t>(it - st.begin()), t.value);
                    if (!gl.fields.empty()) {
                        ir::Ref& lv = gl.values[static_cast<std::size_t>(it - st.begin())];
                        lv = lv < 0 ? ir::Ref(-1) : p.add(lv, t.value);
                    }
                }
            }
        } else {
            std::map<int, ir::Ref> dr;
            const auto scalar_dot = [&](int k) {
                const auto it = dr.find(k);
                return it == dr.end() ? ir::Ref(-1) : it->second;
            };
            for (const auto& r : red) {
                if (r.op == ir::Reduce::Component) {
                    if (r.field != xs) continue;
                    const ir::Ref d = p.reduced_scalar();
                    b.reduce(ir::Reduction{ir::Reduce::Component, p.node(d).index, {}, v, r.index});
                    dr[r.scalar] = d;
                    continue;
                }
                std::vector<ir::Statement> terms;
                for (const auto& t : r.terms) {
                    const ir::Ref d = ir::tangent(p, t.value, dot, scalar_dot);
                    if (d >= 0) terms.push_back(ir::Statement{t.field, t.stratum, t.component, ir::Region{}, d});
                }
                if (terms.empty()) continue;
                if (r.op != ir::Reduce::Sum) return b.refuse(name() + ": the derivative of a maximum");
                const ir::Ref d = p.reduced_scalar();
                b.reduce(ir::Reduction{ir::Reduce::Sum, p.node(d).index, fix_all(std::move(terms))});
                dr[r.scalar] = d;
            }
            st = ir::tangent_statements(p, fb.statements(), b.output(), dot, scalar_dot);
            if (keep_partials) {
                std::vector<int> active;
                for (const auto& [q, d] : dr) active.push_back(q);
                from_partials = ir::stored_tangent(p, fb.statements(), st, xs, v, node_->space, active, scalar_dot);
            }
            // A lowering with temporaries (Step::locals): their tangents as temporaries too, computed once per
            // point of the temporary, and the statements' tangents in terms of both (forward mode through the
            // temporaries, where the expanded statements recompute them at every read).
            const auto& locals = fb.locals();
            const std::vector<ir::Ref> lv = fb.local_values();
            bool chain = !outside && !locals.empty() && !lv.empty();
            for (const auto& t : locals) chain = chain && t.region.kind == ir::Region::Kind::Owned;
            if (chain) {
                std::map<int, int> tdot; // a temporary's tangent
                std::set<int> zero;      // temporaries whose tangent is zero
                for (const auto& t : locals) zero.insert(t.field);
                const std::set<int> forward_temps = zero;
                // Temporaries read by temporaries (the inner values of a Lie derivative) read their tangents.
                const auto dot_local = [&](const ir::Access& a) -> ir::Ref {
                    if (a.field == xs) return p.read_like(a, v);
                    if (zero.count(a.field)) return -1;
                    const auto it = tdot.find(a.field);
                    return it == tdot.end() ? ir::Ref(-1) : p.read_like(a, it->second);
                };
                // Which tangents are zero: those of temporaries that read neither input s nor a temporary with
                // a nonzero tangent (in a few passes: a temporary may read temporaries defined after it).
                for (bool changed = true; changed;) {
                    changed = false;
                    for (std::size_t q = 0; q < locals.size(); ++q) {
                        if (!zero.count(locals[q].field)) continue;
                        // Unit stand-ins for the nonzero tangents (the tangent fields come after).
                        if (ir::tangent(p, locals[q].value, [&](const ir::Access& a) -> ir::Ref {
                                if (a.field == xs || (forward_temps.count(a.field) && !zero.count(a.field)))
                                    return p.constant(1);
                                return -1;
                            }) >= 0) {
                            zero.erase(locals[q].field);
                            changed = true;
                        }
                    }
                }
                for (const auto& t : locals) {
                    if (zero.count(t.field) || tdot.count(t.field)) continue;
                    const ir::Field fd = p.field(t.field);
                    tdot[t.field] = p.add_temporary(fd.space, "tangent of the " + fd.what);
                }
                std::vector<ir::Statement> tl;
                for (const auto& t : locals) {
                    const auto it = tdot.find(t.field);
                    if (it == tdot.end()) continue;
                    const ir::Ref dt = ir::tangent(p, t.value, dot_local, scalar_dot);
                    tl.push_back(ir::Statement{it->second, t.stratum, t.component, t.region,
                                               dt < 0 ? p.constant(0) : dt});
                }
                std::vector<ir::Statement> values = fb.statements();
                for (std::size_t k = 0; k < values.size() && k < lv.size(); ++k)
                    if (lv[k] >= 0) values[k].value = lv[k];
                const auto lt = ir::tangent_statements(p, values, b.output(), dot_local, scalar_dot);
                // Only the temporaries the tangents read (directly or through other temporaries).
                std::vector<ir::Statement> all = locals;
                all.insert(all.end(), tl.begin(), tl.end());
                std::set<int> used;
                std::vector<ir::Ref> stack;
                for (std::size_t k = 0; k < st.size() && k < lv.size(); ++k)
                    if (lv[k] >= 0) stack.push_back(lt[k].value);
                ir::RefSet seen;
                while (!stack.empty()) {
                    const ir::Ref r = stack.back();
                    stack.pop_back();
                    if (r < 0 || !seen.insert(r)) continue;
                    const ir::Node& n = p.node(r);
                    if (n.op == ir::Op::Read) {
                        const int f = p.accesses()[static_cast<std::size_t>(n.index)].field;
                        if (ir::is_temporary(p, f) && used.insert(f).second)
                            for (const auto& t : all)
                                if (t.field == f) stack.push_back(t.value);
                    }
                    for (ir::Ref c : ir::operands(n)) stack.push_back(c);
                }
                for (const auto& t : all)
                    if (used.count(t.field)) {
                        if (std::find(gl.fields.begin(), gl.fields.end(), t.field) == gl.fields.end())
                            gl.fields.push_back(t.field);
                        gl.locals.push_back(t);
                    }
                gl.values.assign(st.size(), -1);
                for (std::size_t k = 0; k < st.size() && k < lv.size(); ++k)
                    if (lv[k] >= 0) gl.values[k] = lt[k].value;
            }
            if (outside) {
                // The natural data of the tangent: those of the direction where the node's come from input s.
                ir::DataWrite w = fb.data_write();
                std::vector<int> triggers;
                for (int f : w.triggers)
                    if (f == xs) triggers.push_back(v);
                if (!w.triggers.empty() && triggers.empty() && !w.always) {
                    // None from input s: no natural data.
                    std::vector<ir::Statement> owned;
                    for (const auto& t : st)
                        if (t.region.kind != ir::Region::Kind::Outside) owned.push_back(t);
                    st = std::move(owned);
                } else {
                    w.triggers = std::move(triggers);
                    b.set_data_write(std::move(w));
                }
            }
            if (from_partials && from_partials->values.size() == st.size()) {
                gl = {};
                gl.fields = std::move(from_partials->fields);
                gl.locals = std::move(from_partials->locals);
                gl.values = std::move(from_partials->values);
            } else {
                from_partials.reset();
            }
        }
        if (shared) {
            st = fix_all(std::move(st));
            gl.locals = fix_all(std::move(gl.locals));
            gl.stored_locals = fix_all(std::move(gl.stored_locals));
            for (ir::Ref& lv : gl.values)
                if (lv >= 0) lv = fix(lv);
            for (ir::Ref& lv : gl.stored_values)
                if (lv >= 0) lv = fix(lv);
        }
        std::string why;
        for (const auto& r : b.reductions())
            if (!ir::reads_fit(p, r.terms, why)) return b.refuse(name() + ": " + why);
        if (from_partials) {
            std::vector<ir::Statement> gathered = st;
            for (std::size_t k = 0; k < st.size(); ++k)
                if (gl.values[k] >= 0) gathered[k].value = gl.values[k];
            if (ir::reads_fit(p, st, why) && ir::reads_fit(p, gl.locals, why) && ir::reads_fit(p, gathered, why) &&
                ir::size(p, gl.locals) + ir::size(p, gathered) <= ir::max_stored_nodes) {
                b.set_stored(true);
                b.set_direction(v);
                for (const auto& t : gl.locals) b.define_local(t);
                for (std::size_t k = 0; k < st.size(); ++k) {
                    if (gl.values[k] >= 0) b.add(st[k], gl.values[k]);
                    else b.add(st[k]);
                }
                return true;
            }
        }
        if (keep_partials && !transpose_) return false;
        must_store = must_store || (keep_partials && written_out && ir::worth_storing(p, st));
        bool stored = false;
        const bool reach = written_out && ir::reads_fit(p, st, why);
        if (!written_out) why = "more than " + std::to_string(too_large) + " operations";
        const std::size_t nodes = reach ? ir::size(p, st) : 0;
        const bool no_partials = std::all_of(gl.fields.begin(), gl.fields.end(),
                                             [&](int f) { return forward_fields.count(f) > 0; });
        // Without partials to store, one large kernel.
        const bool fits = reach && nodes <= (no_partials ? ir::max_stored_nodes : ir::max_derivative_nodes);
        std::vector<ir::Statement> beyond; // the data part, where it could gather from stored partials
        for (std::size_t k = 0; transpose_ && k < st.size() && k < gl.stored_values.size(); ++k)
            if (st[k].region.kind == ir::Region::Kind::Outside && gl.stored_values[k] >= 0) beyond.push_back(st[k]);
        const bool heavy_outside = !gl.fields.empty() && !beyond.empty() && ir::size(p, beyond) > ir::max_outside_nodes;
        if (!fits || heavy_outside || (must_store && !gl.fields.empty())) {
            // A gather-form adjoint reads further than the node, and
            // recomputes the node's expression at every point that reads a
            // value: its partials computed into storage first, their ghost
            // layers exchanged, and gathered from there (Step::stored).
            // One that has none (an input that the node multiplies its values by) stores the node's temporaries.
            if (gl.fields.empty())
                return b.refuse(name() + ": " + (why.empty() ? std::to_string(nodes) + " operations" : why) +
                                ", and no partials to store");
            gl.fields.insert(gl.fields.end(), gl.stored_fields.begin(), gl.stored_fields.end());
            gl.locals.insert(gl.locals.end(), gl.stored_locals.begin(), gl.stored_locals.end());
            if (expand_temporaries && !no_partials) {
                std::vector<ir::Statement> passes;
                if (!in_passes) {
                    // The temporaries first, then the partials from them.
                    passes = fix_all(fb.locals());
                    for (const auto& t : gl.locals)
                        if (!forward_fields.count(t.field)) passes.push_back(t);
                    clamp(passes);
                    std::vector<ir::Statement> partials;
                    for (const auto& t : gl.locals)
                        if (!forward_fields.count(t.field)) partials.push_back(t);
                    in_passes = expanded_size(partials) > too_large && ir::reads_fit(p, passes, why);
                }
                if (!in_passes) {
                    // In terms of the inputs, without the node's own temporaries (whose values read the stand-in).
                    ir::GatherLocals ex = gl;
                    std::erase_if(ex.fields, [&](int f) { return forward_fields.count(f) > 0; });
                    std::erase_if(ex.locals, [&](const ir::Statement& t) { return forward_fields.count(t.field) > 0; });
                    for (auto& t : ex.locals) t.value = fix(expand_temporaries(t.value));
                    clamp(ex.locals);
                    for (auto* values : {&ex.values, &ex.stored_values})
                        for (ir::Ref& r : *values)
                            if (r >= 0) r = fix(expand_temporaries(r));
                    // Where the partials read the temporaries within the ghost layers, storing these first saves
                    // computing them again for every partial: worth another pass where it leaves out a quarter of
                    // the operations (limited face values, next to walls half of them).
                    in_passes = 4 * ir::size(p, passes) < 3 * ir::size(p, ex.locals) && ir::reads_fit(p, passes, why);
                    if (!in_passes) gl = std::move(ex);
                }
                if (in_passes) {
                    std::erase_if(gl.locals, [&](const ir::Statement& t) { return forward_fields.count(t.field) > 0; });
                    for (const auto& t : fix_all(fb.locals())) {
                        gl.locals.push_back(t);
                        if (std::find(gl.fields.begin(), gl.fields.end(), t.field) == gl.fields.end())
                            gl.fields.push_back(t.field);
                    }
                    clamp(gl.locals);
                }
            }
            if (only_covectors || (covectors && !no_partials)) {
                std::optional<ir::GatherLocals> c;
                if (only_covectors) {
                    c = std::move(gl);
                    c->stored_fields.clear(); // in its fields and locals already
                    c->stored_locals.clear();
                } else {
                    c = covectors();
                }
                if (c) {
                    c->fields.insert(c->fields.end(), c->stored_fields.begin(), c->stored_fields.end());
                    c->locals.insert(c->locals.end(), c->stored_locals.begin(), c->stored_locals.end());
                    c->locals = fix_all(std::move(c->locals));
                    if (!only_covectors)
                        for (const auto& [k, r] : from_reductions)
                            if (c->values[k] >= 0) c->values[k] = p.add(c->values[k], r);
                    for (ir::Ref& r : c->values)
                        if (r >= 0) r = fix(r);
                    for (const auto& t : fix_all(fb.locals())) {
                        c->locals.push_back(t);
                        if (std::find(c->fields.begin(), c->fields.end(), t.field) == c->fields.end())
                            c->fields.push_back(t.field);
                    }
                    inline_at_point(p, *c);
                    // The covectors gather, so what they read beyond the ghost layers is brought near (a cell in front
                    // of a wall takes back what a face of that wall reads five cells away). The others only read there
                    // in the branches of other wall classes.
                    std::vector<ir::Statement> gathers;
                    for (const auto& t : c->locals)
                        if (covector_fields.count(t.field)) gathers.push_back(t);
                    ir::relay_wide_reads(p, v, c->fields, c->locals, gathers);
                    std::erase_if(c->locals, [&](const ir::Statement& t) { return covector_fields.count(t.field) > 0; });
                    clamp(c->locals);
                    c->locals.insert(c->locals.end(), gathers.begin(), gathers.end());
                    // By the operations away from the walls (each wall class has loops of its own). What the statements
                    // compute from the partials counts too: with the derivative of a temporary that
                    // is not linear (a limited or weighted face value) they take it at every read.
                    const auto from = [&](const ir::GatherLocals& g) {
                        std::vector<ir::Statement> out = st;
                        for (std::size_t k = 0; k < st.size(); ++k) {
                            if (k < g.values.size() && g.values[k] >= 0) out[k].value = g.values[k];
                            else if (k < g.stored_values.size() && g.stored_values[k] >= 0) out[k].value = g.stored_values[k];
                        }
                        return out;
                    };
                    const auto theirs = from(*c), ours = from(gl);
                    // Without the reads of temporaries and of the covector, which relay_wide_reads() brings near.
                    const auto inputs_of = [&](std::vector<ir::Statement> gathered) {
                        ir::RefMemo memo;
                        for (auto& t : gathered)
                            t.value = ir::substituted(
                                p, t.value,
                                [&](const ir::Access& a) {
                                    return a.field == v || ir::is_temporary(p, a.field) ? p.constant(1) : ir::Ref(-1);
                                },
                                &memo);
                        return gathered;
                    };
                    const auto cost = [&](const ir::GatherLocals& g, const std::vector<ir::Statement>& gathered) {
                        std::vector<ir::Ref> roots;
                        for (const auto* part : {&g.locals, &gathered})
                            for (const auto& t : *part)
                                if (t.region.kind == ir::Region::Kind::Owned) roots.push_back(t.value);
                        return ir::expression_cost(p, roots, {});
                    };
                    if ((only_covectors || 4 * cost(*c, theirs) < 3 * cost(gl, ours)) &&
                        ir::reads_fit(p, c->locals, why) && ir::reads_fit(p, inputs_of(theirs), why)) {
                        gl = std::move(*c);
                        in_passes = true;
                    } else if (only_covectors) {
                        *again = true;
                        return false;
                    }
                }
            }
            // The partials kernel computes each temporary from the inputs alone, or they are stored in passes.
            const std::set<int> tf(gl.fields.begin(), gl.fields.end());
            for (const auto& t : gl.locals) {
                if (in_passes) break;
                ir::RefSet seen;
                bool found = false;
                std::function<void(ir::Ref)> walk = [&](ir::Ref r) {
                    if (found || r < 0 || !seen.insert(r)) return;
                    const ir::Node& n = p.node(r);
                    if (n.op == ir::Op::Read && tf.count(p.accesses()[static_cast<std::size_t>(n.index)].field))
                        found = true;
                    for (ir::Ref c : ir::operands(n)) walk(c);
                };
                walk(t.value);
                if (found) {
                    // Temporaries of temporaries (the sums that blocks in 3D take axis by axis, and their tangents).
                    if (!ir::reads_fit(p, gl.locals, why))
                        return b.refuse(name() + ": partials computed from other temporaries: " + why);
                    in_passes = true;
                }
            }
            for (std::size_t k = 0; k < gl.stored_values.size() && k < gl.values.size(); ++k)
                if (gl.values[k] < 0) gl.values[k] = gl.stored_values[k];
            std::vector<ir::Statement> gathered = st;
            for (std::size_t k = 0; k < st.size(); ++k)
                if (k < gl.values.size() && gl.values[k] >= 0) gathered[k].value = gl.values[k];
            if (!gl.fields.empty()) {
                if (transpose_) {
                    ir::take_out_cotangent(p, v, gl.locals, gathered);
                    std::vector<int> more;
                    for (std::size_t k = 0; k < b.reductions().size(); ++k)
                        for (std::size_t t = 0; t < b.reductions()[k].terms.size(); ++t)
                            if (const ir::Ref r = ir::store_reduced_term(p, v, b.reductions()[k].terms[t], more,
                                                                         gl.fields, gl.locals);
                                r >= 0)
                                b.store_term(k, t, r);
                }
                ir::relay_wide_reads(p, v, gl.fields, gl.locals, gathered);
                b.set_direction(v);
                for (std::size_t k = 0; k < st.size(); ++k)
                    if (k < gl.values.size() && gl.values[k] >= 0) gl.values[k] = gathered[k].value;
            }
            if (!written_out) st = gathered; // in terms of what is stored
            if (!ir::reads_fit(p, gl.locals, why) || !ir::reads_fit(p, gathered, why))
                return b.refuse(name() + ": " + why);
            const std::size_t size = ir::size(p, gl.locals) + ir::size(p, gathered);
            if (size > ir::max_stored_nodes)
                return b.refuse(name() + ": " + std::to_string(size) + " operations, too many for one kernel");
            stored = true;
        }
        b.set_stored(stored);
        if (!gl.fields.empty()) {
            for (const auto& t : gl.locals) b.define_local(t);
            for (std::size_t k = 0; k < st.size(); ++k) {
                if (k < gl.values.size() && gl.values[k] >= 0)
                    b.add(st[k], gl.values[k]);
                else
                    b.add(st[k]);
            }
            return true;
        }
        for (const auto& t : st) b.add(t);
        return true;
    }

    // Replaces the reads of the temporaries that all statements of `g` read at their own point only by what these hold:
    // the statements of a pass share it there, while a temporary of a pass of its own takes storage.
    static void inline_at_point(ir::Program& p, ir::GatherLocals& g)
    {
        using Key = std::tuple<int, unsigned, int>;
        const std::set<int> fields(g.fields.begin(), g.fields.end());
        for (bool more = true; more;) {
            std::map<Key, ir::Ref> of;
            for (const auto& t : g.locals)
                if (t.region.kind == ir::Region::Kind::Owned) of.emplace(Key{t.field, t.stratum, t.component}, t.value);
            std::set<int> beside, read;
            const auto look = [&](ir::Ref r, unsigned stratum) {
                if (r < 0) return;
                const ir::ReadSets sets(p, r, [&](const ir::Access& a) { return fields.count(a.field) > 0; });
                for (const auto& a : sets.reads()) {
                    read.insert(a.field);
                    if (a.offset != ir::Offset{0, 0, 0} || a.stratum != stratum || a.exterior ||
                        !of.count({a.field, a.stratum, a.component}))
                        beside.insert(a.field);
                }
            };
            for (const auto& t : g.locals) look(t.value, t.stratum);
            for (ir::Ref r : g.values) {
                if (r < 0) continue;
                const ir::ReadSets sets(p, r, [&](const ir::Access& a) { return fields.count(a.field) > 0; });
                for (const auto& a : sets.reads()) beside.insert(a.field);
            }
            std::set<int> gone;
            for (int f : read)
                if (!beside.count(f)) gone.insert(f);
            more = !gone.empty();
            if (!more) break;
            // One layer after the other: those that no other one of them reads.
            std::set<int> inner;
            for (const auto& t : g.locals) {
                if (!gone.count(t.field)) continue;
                const ir::ReadSets sets(p, t.value, [&](const ir::Access& a) { return gone.count(a.field) > 0; });
                for (const auto& a : sets.reads()) inner.insert(a.field);
            }
            for (int f : inner) gone.erase(f);
            if (gone.empty()) break;
            std::erase_if(g.locals, [&](const ir::Statement& t) { return gone.count(t.field) > 0; });
            std::erase_if(g.fields, [&](int f) { return gone.count(f) > 0; });
            ir::RefMemo memo;
            for (auto& t : g.locals)
                t.value = ir::substituted(
                    p, t.value,
                    [&](const ir::Access& a) {
                        return gone.count(a.field) ? of.at({a.field, a.stratum, a.component}) : ir::Ref(-1);
                    },
                    &memo);
        }
    }

    const OpPtr& local(const std::vector<const Form*>& x) const
    {
        const std::vector<const Form*> xs(x.begin(), x.begin() + k_);
        std::vector<std::pair<PetscObjectId, PetscObjectState>> ids(xs.size());
        for (std::size_t i = 0; i < xs.size(); ++i) {
            DECLIB_PETSC(PetscObjectGetId(reinterpret_cast<PetscObject>(xs[i]->global_vec()), &ids[i].first));
            ids[i].second = xs[i]->state();
        }
        if (!local_ || xs != at_ || ids != ids_) {
            local_ = local_derivative(*node_, s_, xs, rule_);
            at_ = xs;
            ids_ = std::move(ids);
        }
        return local_;
    }

    NodePtr node_;
    int s_;
    Linearization rule_;
    bool transpose_;
    bool data_covector_; // the covector is that of written_data_covector()
    bool approximate_holds_point_; // Linearization::Approximate: the derivative in v only
    int k_;
    bool bil_, lin_, multi_;
    std::vector<bool> dep_;
    std::vector<DerivativeQuality> q_;
    std::vector<SpacePtr> in_;
    SpacePtr range_;
    // The local derivative at the forms at_, with the PETSc ids and states of their vectors: it is
    // rebuilt when a value changes, so a Jacobian that copies its point (a Python one) stays right.
    mutable OpPtr local_;
    mutable std::vector<const Form*> at_;
    mutable std::vector<std::pair<PetscObjectId, PetscObjectState>> ids_;
};

// f'(x) of a built-in pointwise function as an expression (y = f(x) is the
// node itself), or an empty Expr when it is not expressible.
Expr pointwise_derivative(const PointwiseMap& f, const Expr& x, const Expr& y)
{
    using F = PointwiseFunction;
    const Arith a{f.is_on_values()};
    const SpacePtr& V = x.space();
    if (f.builtin() == -2) {
        const Real p = f.exponent();
        if (p == Real(1)) return a.cst(V, 1);
        if (p == Real(2)) return 2.0 * x;
        return p * a.pow(x, p - 1);
    }
    if (f.builtin() < 0) return f.derivative_map() ? (*f.derivative_map())(x) : Expr{};
    auto one_minus_square = [&](const Expr& u) { return a.cst(V, 1) - a.mul(u, u); };
    switch (static_cast<F>(f.builtin())) {
    case F::Exp: return y;
    case F::Log: return a.div(a.cst(V, 1), x);
    case F::Sqrt: return a.div(a.cst(V, 0.5), y);
    case F::Sin: return a.fn(x, F::Cos);
    case F::Cos: return -a.fn(x, F::Sin);
    case F::Tan: return a.cst(V, 1) + a.mul(y, y);
    case F::Asin: return a.pow(one_minus_square(x), -0.5);
    case F::Acos: return -a.pow(one_minus_square(x), -0.5);
    case F::Atan: return a.div(a.cst(V, 1), a.cst(V, 1) + a.mul(x, x));
    case F::Sinh: return a.fn(x, F::Cosh);
    case F::Cosh: return a.fn(x, F::Sinh);
    case F::Tanh: return one_minus_square(y);
    case F::Abs: return a.fn(x, F::Sign);
    case F::Sign:
    case F::Step: return {};
    }
    return {};
}

// Whether f is a built-in map whose derivative is zero (away from its jump).
bool zero_derivative(const PointwiseMap& f)
{
    return f.builtin() == static_cast<int>(PointwiseFunction::Sign) ||
           f.builtin() == static_cast<int>(PointwiseFunction::Step);
}

// D_s n [v] (transpose = false) or D_s n^T v (transpose = true) as an
// expression, with rule `rule` (Exact, Piecewise or Approximate).
Expr local_term(const NodePtr& n, int s, Linearization rule, const Expr& v, bool transpose)
{
    const bool exact = rule != Linearization::Approximate;
    const auto su = static_cast<std::size_t>(s);
    const Expr y(n);
    auto in = [&](std::size_t r) { return Expr(n->inputs[r]); };
    switch (n->kind) {
    case NodeKind::Linear: return transpose ? (*declib::transpose(n->linear))(v) : (*n->linear)(v);
    case NodeKind::Combination: return n->coeffs[su] * v;
    case NodeKind::Pointwise: {
        const Arith a{n->on_values};
        switch (n->binop) {
        case PointwiseBinary::Add: return v;
        case PointwiseBinary::Subtract: return s == 0 ? v : -v;
        case PointwiseBinary::Multiply: return a.mul(v, in(s == 0 ? 1 : 0));
        case PointwiseBinary::Divide: return s == 0 ? a.div(v, in(1)) : -a.mul(a.div(y, in(1)), v);
        case PointwiseBinary::Power:
            // d/da a^b = b a^(b - 1), d/db a^b = a^b log a.
            if (s == 0) return a.mul(a.mul(in(1), a.pow(in(0), in(1) - a.cst(n->space, 1))), v);
            return a.mul(a.mul(y, a.fn(in(0), PointwiseFunction::Log)), v);
        case PointwiseBinary::Atan2: {
            // atan2(a, b): d/da = b / (a^2 + b^2), d/db = -a / (a^2 + b^2).
            const Expr r2 = a.mul(in(0), in(0)) + a.mul(in(1), in(1));
            return s == 0 ? a.mul(a.div(in(1), r2), v) : -a.mul(a.div(in(0), r2), v);
        }
        case PointwiseBinary::Min:
        case PointwiseBinary::Max: {
            // The branch taken, as the kernels choose it: the first argument on a tie.
            const Expr first = a.fn(n->binop == PointwiseBinary::Min ? in(1) - in(0) : in(0) - in(1),
                                    PointwiseFunction::Step);
            return a.mul(s == 0 ? first : a.cst(n->space, 1) - first, v);
        }
        default: break;
        }
        break;
    }
    case NodeKind::Nonlinear:
        if (exact)
            if (const auto* f = dynamic_cast<const PointwiseMap*>(n->nonlinear.get())) {
                if (zero_derivative(*f)) return Expr::constant(n->space->zeros(), "0");
                if (Expr d = pointwise_derivative(*f, in(0), y)) return Arith{f->is_on_values()}.mul(d, v);
            }
        break;
    case NodeKind::Bilinear:
        // Itself with v in slot s, unless it reads the data of that slot: an interior product reads exterior
        // values in the layout they set (whole cut cells, velocity stencils beside walls), which must follow
        // the point rather than v.
        if (!transpose && exact && exactly_bilinear(*n) && !n->bilinear->reads_data(s))
            return s == 0 ? (*n->bilinear)(v, in(1)) : (*n->bilinear)(in(0), v);
        break;
    case NodeKind::Nary:
        // A node linear in its inputs together: itself, with v in input s and zeros elsewhere.
        if (!transpose && n->nary->is_linear()) {
            std::vector<Expr> inputs;
            for (std::size_t r = 0; r < n->inputs.size(); ++r)
                inputs.push_back(r == su ? v : Expr::constant(n->inputs[r]->space->zeros(), "0"));
            return (*n->nary)(inputs);
        }
        break;
    default: break;
    }
    std::vector<Expr> inputs;
    for (std::size_t r = 0; r < n->inputs.size(); ++r) inputs.push_back(in(r));
    inputs.push_back(v);
    return (*std::make_shared<const LocalDerivative>(n, s, rule, transpose))(inputs);
}

Expr zero_of(const SpacePtr& V) { return Expr::constant(V->zeros(), "0"); }

// The identity with the data: x -> x with its natural boundary data and exterior values.
class DataCopy final : public LinearOperator {
public:
    explicit DataCopy(SpacePtr V) : V_(std::move(V)) {}
    const SpacePtr& domain() const noexcept override { return V_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const Form& x, Form& y) const override
    {
        DECLIB_PETSC(VecCopy(x.global_vec(), y.global_vec()));
        y.clear_data();
        y.add_data(1, x);
    }
    void apply_transpose(const Form& y, Form& x) const override { apply(y, x); }
    bool reads_boundary_data() const noexcept override { return true; }
    bool reads_exterior_values() const noexcept override { return true; }
    bool writes_boundary_data() const noexcept override { return true; }
    bool writes_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    Mat assemble(MatType type) const override { return identity(V_)->assemble(type); }
    Mat assemble_transpose(MatType type) const override { return assemble(type); }
    bool is_diagonal() const noexcept override { return true; }
    std::string name() const override { return "I (with data)"; }
    bool lower(ir::NodeBuilder& b) const override { return ir::lower_data_sum(b, {Scalar(1)}); }
    bool lower_transpose(ir::NodeBuilder& b) const override { return ir::lower_data_sum(b, {Scalar(1)}); }

private:
    SpacePtr V_;
};

// The sum of forms with their data, sum_s a_s x_s: the sums of derivative graphs, where a term may carry the data
// of a tangent or the data part of a covector, and the lowered composites of frozen_apply().
class DataSum final : public NaryOperator {
public:
    DataSum(SpacePtr V, std::vector<Scalar> a) : V_(std::move(V)), a_(std::move(a)) {}
    int num_inputs() const noexcept override { return static_cast<int>(a_.size()); }
    const SpacePtr& input(int) const override { return V_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        DECLIB_PETSC(VecCopy(x[0]->global_vec(), y.global_vec()));
        y.clear_data();
        y.add_data(1, *x[0]);
        if (a_[0] != Scalar(1)) y.scale(a_[0]).scale_data(a_[0]);
        for (std::size_t s = 1; s < x.size(); ++s) y.axpy(a_[s], *x[s]).add_data(a_[s], *x[s]);
    }
    bool is_linear_in(int) const noexcept override { return true; }
    bool is_linear() const noexcept override { return true; }
    OpPtr derivative(int s, const std::vector<const Form*>&) const override
    {
        const Scalar a = a_.at(static_cast<std::size_t>(s));
        const OpPtr copy = std::make_shared<const DataCopy>(V_);
        return a == Scalar(1) ? copy : a * copy;
    }
    bool reads_data(int) const noexcept override { return true; }
    bool writes_data() const noexcept override { return true; }
    bool has_data_derivative(int) const noexcept override { return true; }
    std::string name() const override { return "sum (with data)"; }
    // The sums, with the sums of the natural boundary data and of the
    // exterior values (ir::lower_data_sum()).
    bool lower(ir::NodeBuilder& b) const override { return ir::lower_data_sum(b, a_); }

private:
    SpacePtr V_;
    std::vector<Scalar> a_;
};

// Whether the value of e may carry data (a leaf in a space with cells
// outside the domain, or a node that writes data).
bool may_carry_data(const Expr& e)
{
    const ExprNode& n = *e.node();
    if (n.kind == NodeKind::Argument || n.kind == NodeKind::Parameter) return n.space && has_data_cells(*n.space);
    return node_writes_data(n);
}

Expr sum_of_terms(std::vector<Expr> terms, const char* name)
{
    if (terms.size() == 1) return terms.front();
    bool data = false;
    for (const Expr& t : terms) data = data || may_carry_data(t);
    if (data) {
        const SpacePtr V = terms.front().space();
        return (*std::make_shared<const DataSum>(V, std::vector<Scalar>(terms.size(), Scalar(1))))(terms);
    }
    std::vector<Scalar> ones(terms.size(), 1);
    return combination(std::move(ones), std::move(terms), name);
}

// The nodes of the graphs of roots, inputs first.
std::vector<NodePtr> topological(const std::vector<NodePtr>& roots)
{
    std::vector<NodePtr> order;
    std::unordered_set<const ExprNode*> seen;
    std::function<void(const NodePtr&)> visit = [&](const NodePtr& n) {
        if (!seen.insert(n.get()).second) return;
        for (const auto& c : n->inputs) visit(c);
        order.push_back(n);
    };
    for (const auto& r : roots) visit(r);
    return order;
}

// Whether node n has an exact derivative with respect to input s, and
// whether it has one at all with the approximate rule.
bool input_exact(const ExprNode& n, int s)
{
    switch (n.kind) {
    case NodeKind::Bilinear: return s == 0 ? n.bilinear->has_exact_jacobian_left() : n.bilinear->has_exact_jacobian_right();
    case NodeKind::Nonlinear: return n.nonlinear->has_exact_jacobian();
    case NodeKind::Nary: return n.nary->has_exact_derivative(s);
    default: return true;
    }
}

bool input_piecewise(const ExprNode& n, int s)
{
    switch (n.kind) {
    case NodeKind::Bilinear:
        return s == 0 ? n.bilinear->has_piecewise_jacobian_left() : n.bilinear->has_piecewise_jacobian_right();
    case NodeKind::Nonlinear: return n.nonlinear->has_piecewise_jacobian();
    case NodeKind::Nary: return n.nary->has_piecewise_derivative(s);
    default: return true;
    }
}

bool input_dense(const ExprNode& n, int s)
{
    switch (n.kind) {
    case NodeKind::Bilinear: return s == 0 ? n.bilinear->has_dense_jacobian_left() : n.bilinear->has_dense_jacobian_right();
    case NodeKind::Nonlinear: return n.nonlinear->has_dense_jacobian();
    case NodeKind::Nary: return n.nary->has_dense_derivative(s);
    default: return false;
    }
}

bool input_approximable(const ExprNode& n, int s)
{
    switch (n.kind) {
    case NodeKind::Bilinear:
        return s == 0 ? n.bilinear->has_approximate_jacobian_left() : n.bilinear->has_approximate_jacobian_right();
    case NodeKind::Nary: return n.nary->has_approximate_derivative(s);
    default: return true;
    }
}

bool reads(const ExprNode& n, int s) { return n.kind != NodeKind::Nary || n.nary->depends_on(s); }

// The rule of node n with respect to its active inputs (Exact, Piecewise or
// Approximate): nullopt for a frozen node. Throws for a node without an
// exact derivative under Linearization::Exact, and without an exact or
// active-branch one under Linearization::Piecewise.
std::optional<Linearization> node_rule(const ExprNode& n, const std::vector<bool>& active_in, Linearization kind,
                                       const char* who)
{
    bool exact = true, piecewise = true, dense = false;
    for (std::size_t s = 0; s < active_in.size(); ++s) {
        if (!active_in[s] || !reads(n, static_cast<int>(s))) continue;
        if (input_dense(n, static_cast<int>(s))) dense = true;
        if (!input_exact(n, static_cast<int>(s))) exact = false;
        if (!input_piecewise(n, static_cast<int>(s))) piecewise = false;
    }
    if (kind == Linearization::Frozen) throw Error(std::string(who) + ": Linearization::Frozen is not a kind");
    auto no_piecewise = [&] {
        return TypeError(std::string(who) + ": node " + n.name +
                         " has no exact derivative and no derivative of the active branch; use "
                         "Linearization::Approximate");
    };
    if (kind == Linearization::Exact) {
        if (!exact)
            throw TypeError(std::string(who) + ": node " + n.name +
                            " has no exact derivative; use Linearization::Piecewise or Linearization::Approximate");
        return Linearization::Exact;
    }
    if (kind == Linearization::Piecewise) {
        if (exact) return Linearization::Exact;
        if (!piecewise) throw no_piecewise();
        return Linearization::Piecewise;
    }
    // A dense exact derivative is approximated, as in ComposedOperator::jacobian().
    const Linearization r = n.rule ? *n.rule : (exact && !dense ? Linearization::Exact : Linearization::Approximate);
    if (r == Linearization::Frozen) return std::nullopt;
    if (r == Linearization::Piecewise && !piecewise) throw no_piecewise();
    return r;
}

bool is_leaf(const ExprNode& n) { return n.kind == NodeKind::Argument || n.kind == NodeKind::Parameter; }

} // namespace

namespace detail {

std::shared_ptr<const ExprNode> derivative_node(std::shared_ptr<const ExprNode> n, int s, Linearization rule,
                                                bool transpose, bool data_covector, bool approximate_holds_point)
{
    ExprNode d;
    d.kind = NodeKind::Nary;
    d.nary = std::make_shared<const LocalDerivative>(n, s, rule, transpose, data_covector, approximate_holds_point);
    d.space = d.nary->range();
    d.name = d.nary->name();
    d.inputs = n->inputs;
    ExprNode v;
    v.kind = NodeKind::Argument;
    v.space = d.nary->input(d.nary->num_inputs() - 1);
    v.name = transpose ? "w" : "v";
    d.inputs.push_back(std::make_shared<const ExprNode>(std::move(v)));
    return std::make_shared<const ExprNode>(std::move(d));
}

Expr combination_with_data(std::vector<Scalar> a, std::vector<Expr> terms)
{
    if (terms.empty() || a.size() != terms.size()) throw Error("combination_with_data: one coefficient per term expected");
    bool data = false;
    for (const Expr& t : terms) data = data || may_carry_data(t);
    if (!data) return combination(std::move(a), std::move(terms), "+");
    const SpacePtr V = terms.front().space();
    return (*std::make_shared<const DataSum>(V, std::move(a)))(terms);
}

bool runs_compiled(const ComposedOperator& op)
{
    const auto& g = op.impl();
    ensure_compiled(g);
    return g.compiled && g.compiled->origin != ir::Origin::Fallback;
}

} // namespace detail

// Data that depend on the leaves: they enter where a node injects the
// value of an active input as data (with_boundary_values(),
// with_exterior_values()) and flow on through nodes that read and write
// data. Throws TypeError at the first node that reads such data and has no
// derivative in them (adjoint: no transpose with the data parts), unless
// kind is Approximate: then returns true, and the derivative freezes the
// data (no derivative through the nodes that inject them).
bool check_data_paths(const std::vector<NodePtr>& order, const std::unordered_set<const ExprNode*>& active,
                      bool adjoint, Linearization kind, const char* who)
{
    std::unordered_set<const ExprNode*> dact;
    for (const NodePtr& n : order) {
        if (n->kind == NodeKind::Argument || n->kind == NodeKind::Parameter) continue;
        bool carries = false;
        for (std::size_t s = 0; s < n->inputs.size(); ++s) {
            const ExprNode* c = n->inputs[s].get();
            const int si = static_cast<int>(s);
            if (n->kind == NodeKind::Nary && active.count(c) && n->nary->injects_data(si)) carries = true;
            if (!dact.count(c) || !node_reads_data(*n, si)) continue;
            if (!node_data_derivative(*n, si, adjoint)) {
                if (kind == Linearization::Approximate) return true;
                throw TypeError(std::string(who) + ": " + n->name +
                                " reads boundary data or exterior values that depend on the leaves and has no "
                                "derivative in them; use Linearization::Approximate (which freezes the data)");
            }
            if (node_writes_data(*n)) carries = true;
        }
        if (carries) dact.insert(n.get());
    }
    return false;
}

namespace {

// Whether input s of n is an injection of data that the derivative freezes.
bool frozen_data_input(bool freeze, const ExprNode& n, int s)
{
    return freeze && n.kind == NodeKind::Nary && n.nary->injects_data(s);
}

} // namespace

std::vector<Expr> tangent(const std::vector<Expr>& outputs, const std::vector<std::pair<Expr, Expr>>& directions,
                          Linearization kind)
{
    std::unordered_map<const ExprNode*, Expr> tan;
    for (const auto& [leaf, dir] : directions) {
        const NodePtr& l = require(leaf, "tangent");
        require(dir, "tangent");
        if (!is_leaf(*l)) throw TypeError("tangent: " + l->name + " is not an argument or a parameter");
        require_type(l->space, dir, "tangent", ("the direction of " + l->name).c_str());
        if (!tan.emplace(l.get(), dir).second) throw TypeError("tangent: " + l->name + " has two directions");
    }
    std::vector<NodePtr> roots;
    for (const auto& o : outputs) roots.push_back(require(o, "tangent"));
    const std::vector<NodePtr> order = topological(roots);
    bool freeze = false;
    {
        std::unordered_set<const ExprNode*> active;
        for (const NodePtr& n : order) {
            bool a = tan.count(n.get()) > 0;
            for (const auto& c : n->inputs) a = a || active.count(c.get());
            if (a) active.insert(n.get());
        }
        freeze = check_data_paths(order, active, false, kind, "tangent");
    }
    for (const NodePtr& n : order) {
        if (is_leaf(*n)) continue;
        std::vector<bool> act(n->inputs.size());
        bool any = false;
        for (std::size_t s = 0; s < n->inputs.size(); ++s)
            any |= (act[s] = tan.count(n->inputs[s].get()) > 0 && reads(*n, static_cast<int>(s)) &&
                             !frozen_data_input(freeze, *n, static_cast<int>(s)));
        if (!any) continue;
        const auto r = node_rule(*n, act, kind, "tangent");
        if (!r) continue;
        std::vector<Expr> terms;
        for (std::size_t s = 0; s < n->inputs.size(); ++s) {
            if (!act[s] || (*r == Linearization::Approximate && !input_approximable(*n, static_cast<int>(s))))
                continue;
            terms.push_back(local_term(n, static_cast<int>(s), *r, tan.at(n->inputs[s].get()), false));
        }
        if (!terms.empty()) tan.emplace(n.get(), sum_of_terms(std::move(terms), "tangent"));
    }
    std::vector<Expr> r;
    for (const auto& o : outputs) {
        auto it = tan.find(o.node().get());
        r.push_back(it != tan.end() ? it->second : zero_of(o.space()));
    }
    return r;
}

Expr tangent(const Expr& output, const std::vector<std::pair<Expr, Expr>>& directions, Linearization kind)
{
    return tangent(std::vector<Expr>{output}, directions, kind).front();
}

std::vector<Expr> adjoint(const std::vector<Expr>& outputs, const std::vector<Expr>& weights,
                          const std::vector<Expr>& leaves, Linearization kind)
{
    if (weights.size() != outputs.size()) throw TypeError("adjoint: one weight per output expected");
    std::unordered_set<const ExprNode*> leafset;
    for (const auto& l : leaves) {
        const NodePtr& n = require(l, "adjoint");
        if (!is_leaf(*n)) throw TypeError("adjoint: " + n->name + " is not an argument or a parameter");
        if (!leafset.insert(n.get()).second) throw TypeError("adjoint: " + n->name + " is listed twice");
    }
    std::vector<NodePtr> roots;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        roots.push_back(require(outputs[i], "adjoint"));
        if (weights[i]) require_type(outputs[i].space(), weights[i], "adjoint", "a weight");
    }
    const std::vector<NodePtr> order = topological(roots);
    // Nodes that depend on a leaf.
    std::unordered_set<const ExprNode*> active;
    for (const NodePtr& n : order) {
        if (leafset.count(n.get())) {
            active.insert(n.get());
            continue;
        }
        for (const auto& c : n->inputs)
            if (active.count(c.get())) {
                active.insert(n.get());
                break;
            }
    }
    const bool freeze = check_data_paths(order, active, true, kind, "adjoint");
    std::unordered_map<const ExprNode*, std::vector<Expr>> contrib;
    for (std::size_t i = 0; i < outputs.size(); ++i)
        if (weights[i] && active.count(roots[i].get())) contrib[roots[i].get()].push_back(weights[i]);
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const NodePtr& n = *it;
        if (is_leaf(*n)) continue;
        auto ci = contrib.find(n.get());
        if (ci == contrib.end()) continue;
        const Expr w = sum_of_terms(std::move(ci->second), "adjoint");
        contrib.erase(ci);
        std::vector<bool> act(n->inputs.size());
        for (std::size_t s = 0; s < n->inputs.size(); ++s)
            act[s] = active.count(n->inputs[s].get()) > 0 && reads(*n, static_cast<int>(s)) &&
                     !frozen_data_input(freeze, *n, static_cast<int>(s));
        const auto r = node_rule(*n, act, kind, "adjoint");
        if (!r) continue;
        for (std::size_t s = 0; s < n->inputs.size(); ++s) {
            if (!act[s] || (*r == Linearization::Approximate && !input_approximable(*n, static_cast<int>(s))))
                continue;
            contrib[n->inputs[s].get()].push_back(local_term(n, static_cast<int>(s), *r, w, true));
        }
    }
    std::vector<Expr> r;
    for (const auto& l : leaves) {
        auto it = contrib.find(l.node().get());
        r.push_back(it != contrib.end() ? sum_of_terms(std::move(it->second), "adjoint") : zero_of(l.space()));
    }
    return r;
}

std::vector<Expr> adjoint(const Expr& output, const Expr& weight, const std::vector<Expr>& leaves,
                          Linearization kind)
{
    return adjoint(std::vector<Expr>{output}, std::vector<Expr>{weight}, leaves, kind);
}

namespace {

// The quality of the first derivative of node n in input s.
DerivativeQuality input_quality(const ExprNode& n, int s)
{
    auto dropped = [](DerivativeQuality q) {
        // The approximation drops an input it has no derivative for.
        return q == DerivativeQuality::None ? DerivativeQuality::Approximate : q;
    };
    using I = detail::FusedInstruction;
    switch (n.kind) {
    case NodeKind::Bilinear: return dropped(n.bilinear->differentiability(s, 1));
    case NodeKind::Nonlinear: return n.nonlinear->differentiability(1);
    case NodeKind::Nary: return dropped(n.nary->differentiability(s, 1));
    case NodeKind::Pointwise:
        return n.binop == PointwiseBinary::Min || n.binop == PointwiseBinary::Max ? DerivativeQuality::Piecewise
                                                                                  : DerivativeQuality::Exact;
    case NodeKind::Fused:
        for (const I& t : n.fused->tape())
            if ((t.op == I::Unary && (t.code == static_cast<int>(PointwiseFunction::Abs) ||
                                      t.code == static_cast<int>(PointwiseFunction::Sign) ||
                                      t.code == static_cast<int>(PointwiseFunction::Step))) ||
                (t.op == I::Binary && (t.code == static_cast<int>(PointwiseBinary::Min) ||
                                       t.code == static_cast<int>(PointwiseBinary::Max))))
                return DerivativeQuality::Piecewise;
        return DerivativeQuality::Exact;
    default: return DerivativeQuality::Exact;
    }
}

} // namespace

DerivativeQuality derivative_quality(const std::vector<Expr>& outputs, const std::vector<Expr>& leaves, int order)
{
    if (order <= 0) return DerivativeQuality::Exact;
    std::unordered_set<const ExprNode*> leafset;
    for (const auto& l : leaves) {
        const NodePtr& n = require(l, "derivative_quality");
        if (!is_leaf(*n)) throw TypeError("derivative_quality: " + n->name + " is not an argument or a parameter");
        leafset.insert(n.get());
    }
    std::vector<NodePtr> roots;
    for (const auto& o : outputs) roots.push_back(require(o, "derivative_quality"));
    std::unordered_set<const ExprNode*> active;
    DerivativeQuality q = DerivativeQuality::Exact;
    for (const NodePtr& n : topological(roots)) {
        if (leafset.count(n.get())) {
            active.insert(n.get());
            continue;
        }
        bool any = false;
        for (std::size_t s = 0; s < n->inputs.size(); ++s) {
            if (!active.count(n->inputs[s].get())) continue;
            any = true;
            if (reads(*n, static_cast<int>(s))) q = weakest(q, input_quality(*n, static_cast<int>(s)));
        }
        if (any) active.insert(n.get());
    }
    if (order == 1 || q == DerivativeQuality::None) return q;
    // Higher orders: the derivatives of the adjoint graph, built with the best kind order 1 allows.
    const Linearization kind = q == DerivativeQuality::Exact       ? Linearization::Exact
                               : q == DerivativeQuality::Piecewise ? Linearization::Piecewise
                                                                   : Linearization::Approximate;
    std::vector<Expr> weights;
    for (std::size_t i = 0; i < outputs.size(); ++i)
        weights.push_back(Expr::argument(outputs[i].space(), "w" + std::to_string(i)));
    try {
        return weakest(q, derivative_quality(adjoint(outputs, weights, leaves, kind), leaves, order - 1));
    } catch (const TypeError&) {
        return DerivativeQuality::None;
    }
}

} // namespace declib
