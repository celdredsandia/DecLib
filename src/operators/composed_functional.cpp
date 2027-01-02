#include "declib/operators/composed_functional.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/operators/trace.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/forms/global_space.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/pairing.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"

namespace declib {

namespace detail {

enum class ScalarKind { Constant, Pair, Inner, Sum, Max, Min, Combination, Multiply, Divide, Unary, Larger, Smaller };
enum class ScalarFn { Exp, Log, Sqrt, Abs, Pow, Tanh, Sign, Step };

struct ScalarNode {
    ScalarKind kind = ScalarKind::Constant;
    Scalar c = 0;                // constant; offset of a combination; exponent of a power
    std::vector<Scalar> coeffs;  // combination
    std::vector<std::shared_ptr<const ScalarNode>> in;
    std::vector<Expr> forms;     // the forms a leaf reads
    OpPtr mass;                  // inner products: the mass matrix (the Hodge star)
    bool quadratic = false;      // pairs: the second form is a self-adjoint linear function of the first
    ScalarFn fn = ScalarFn::Exp;
    std::string name;
};

} // namespace detail

using detail::ScalarFn;
using detail::ScalarKind;
using detail::ScalarNode;
using NodePtr = std::shared_ptr<const ScalarNode>;

namespace {

ScalarExpr make(ScalarNode n) { return ScalarExpr(std::make_shared<const ScalarNode>(std::move(n))); }

const NodePtr& node_of(const ScalarExpr& x)
{
    if (!x.node()) throw Error("ScalarExpr: empty expression");
    return x.node();
}

void require(const Expr& a, const char* what)
{
    if (!a) throw Error(std::string(what) + ": empty expression");
}

ScalarExpr leaf(ScalarKind kind, std::vector<Expr> forms, std::string name)
{
    ScalarNode n;
    n.kind = kind;
    n.forms = std::move(forms);
    n.name = std::move(name);
    return make(std::move(n));
}

ScalarExpr combination(std::vector<Scalar> coeffs, std::vector<NodePtr> in, Scalar offset)
{
    std::string name;
    for (std::size_t i = 0; i < in.size(); ++i)
        name += (i ? " + " : "") + std::to_string(coeffs[i]) + " " + in[i]->name;
    if (offset != Scalar(0)) name += " + " + std::to_string(offset);
    ScalarNode n;
    n.kind = ScalarKind::Combination;
    n.coeffs = std::move(coeffs);
    n.in = std::move(in);
    n.c = offset;
    n.name = "(" + name + ")";
    return make(std::move(n));
}

ScalarExpr binary(ScalarKind kind, const ScalarExpr& x, const ScalarExpr& y, const char* op)
{
    ScalarNode n;
    n.kind = kind;
    n.in = {node_of(x), node_of(y)};
    n.name = "(" + x.name() + " " + op + " " + y.name() + ")";
    return make(std::move(n));
}

ScalarExpr unary(ScalarFn fn, const ScalarExpr& x, const char* f, Real p = 0)
{
    ScalarNode n;
    n.kind = ScalarKind::Unary;
    n.fn = fn;
    n.c = p;
    n.in = {node_of(x)};
    n.name = std::string(f) + "(" + x.name() + ")";
    return make(std::move(n));
}

} // namespace

// ---------------------------------------------------------------- scalar expressions

ScalarExpr::ScalarExpr() : ScalarExpr(Scalar(0)) {}

ScalarExpr::ScalarExpr(Scalar c)
{
    ScalarNode n;
    n.kind = ScalarKind::Constant;
    n.c = c;
    n.name = std::to_string(c);
    node_ = std::make_shared<const ScalarNode>(std::move(n));
}

std::string ScalarExpr::name() const { return node_ ? node_->name : std::string("<empty>"); }

bool ScalarExpr::is_constant() const noexcept
{
    if (!node_) return true;
    if (!node_->forms.empty()) return false;
    for (const auto& c : node_->in)
        if (!ScalarExpr(c).is_constant()) return false;
    return true;
}

ScalarExpr pair(const Expr& a, const Expr& b)
{
    require(a, "pair");
    require(b, "pair");
    if (!b.space()->same_type_as(*a.space()->dual_space()))
        throw TypeError("pair: " + b.name() + " is a " + to_string(b.space()->type()) + ", not in the dual space of " +
                        a.name() + " (a " + to_string(a.space()->type()) + ")");
    return leaf(ScalarKind::Pair, {a, b}, "<" + a.name() + ", " + b.name() + ">");
}

ScalarExpr quadratic(const Expr& a, const Expr& Aa)
{
    auto n = std::make_shared<ScalarNode>(*pair(a, Aa).node());
    n->quadratic = true;
    return ScalarExpr(std::shared_ptr<const ScalarNode>(std::move(n)));
}

ScalarExpr inner(const Expr& a, const Expr& b, const HodgeOptions& scheme)
{
    require(a, "inner");
    require(b, "inner");
    if (!a.space()->same_type_as(*b.space()))
        throw TypeError("inner: " + a.name() + " and " + b.name() + " are not in the same space");
    ScalarExpr s = leaf(ScalarKind::Inner, {a, b}, "(" + a.name() + ", " + b.name() + ")");
    auto n = std::make_shared<ScalarNode>(*s.node());
    n->mass = InnerProduct::create(a.space(), scheme)->mass();
    return ScalarExpr(std::shared_ptr<const ScalarNode>(std::move(n)));
}

namespace {

// A form on the boundary: a boundary-space expression, or the trace of a
// primal-hosted one.
Expr on_boundary(const Expr& a, const char* who)
{
    require(a, who);
    const SpacePtr& V = a.space();
    if (V->is_boundary()) return a;
    if (V->cells().complex != Complex::Primal)
        throw TypeError(std::string(who) + ": " + a.name() + " (a " + to_string(V->type()) +
                        ") is hosted on the dual complex; its boundary values are natural data, not values of the "
                        "graph: pass a form of its boundary space");
    return (*Trace::create(V))(a);
}

} // namespace

ScalarExpr boundary_pair(const Expr& a, const Expr& b)
{
    const Expr ab = on_boundary(a, "boundary_pair");
    const Expr bb = on_boundary(b, "boundary_pair");
    if (!bb.space()->same_type_as(*ab.space()->dual_space()))
        throw TypeError("boundary_pair: " + b.name() + " is not in the dual boundary space of " + a.name());
    return leaf(ScalarKind::Pair, {ab, bb}, "<" + a.name() + ", " + b.name() + ">_boundary");
}

ScalarExpr boundary_inner(const Expr& a, const Expr& b, const HodgeOptions& scheme)
{
    const Expr ab = on_boundary(a, "boundary_inner");
    const Expr bb = on_boundary(b, "boundary_inner");
    if (!ab.space()->same_type_as(*bb.space()))
        throw TypeError("boundary_inner: " + a.name() + " and " + b.name() + " are not in the same boundary space");
    ScalarExpr s = leaf(ScalarKind::Inner, {ab, bb}, "(" + a.name() + ", " + b.name() + ")_boundary");
    auto n = std::make_shared<ScalarNode>(*s.node());
    n->mass = BoundaryInnerProduct::create(ab.space(), scheme)->mass();
    return ScalarExpr(std::shared_ptr<const ScalarNode>(std::move(n)));
}

ScalarExpr integral(const Expr& a, const HodgeOptions& scheme)
{
    require(a, "integral");
    const SpacePtr& V = a.space();
    const FormType& t = V->type();
    const int n = V->manifold().dimension();
    if (t.bundle.rank() != 1 || t.bundle.kind() != BundleKind::Scalar)
        throw TypeError("integral: " + a.name() + " is bundle-valued (" + to_string(t) + "); integrate its components");
    if (t.degree != n && t.degree != 0)
        throw TypeError("integral: " + a.name() + " is a " + to_string(t) + "; only 0-forms and " + std::to_string(n) +
                        "-forms have integrals");
    Form w = V->dual_space()->zeros();
    if (t.degree == n) {
        w.fill(1);
    } else {
        Form one = V->zeros();
        one.fill(1);
        InnerProduct::create(V, scheme)->mass()->apply(one, w);
    }
    ScalarExpr s = pair(a, Expr::constant(std::move(w), t.degree == n ? "1" : "*1"));
    auto node = std::make_shared<ScalarNode>(*s.node());
    node->name = "integral(" + a.name() + ")";
    return ScalarExpr(std::shared_ptr<const ScalarNode>(std::move(node)));
}

ScalarExpr component(const Expr& c, int j)
{
    require(c, "component");
    const auto* G = dynamic_cast<const GlobalSpace*>(c.space().get());
    if (!G) throw TypeError("component: " + c.name() + " is not in a GlobalSpace");
    if (j < 0 || j >= G->size())
        throw TypeError("component: index " + std::to_string(j) + " out of range for " + c.name() + " (" +
                        std::to_string(G->size()) + " numbers)");
    std::vector<Scalar> e(static_cast<std::size_t>(G->size()), 0);
    e[static_cast<std::size_t>(j)] = 1;
    ScalarExpr s = pair(c, Expr::constant(G->form(e), "e" + std::to_string(j)));
    auto node = std::make_shared<ScalarNode>(*s.node());
    node->name = c.name() + "[" + std::to_string(j) + "]";
    return ScalarExpr(std::shared_ptr<const ScalarNode>(std::move(node)));
}

ScalarExpr sum_of(const Expr& a)
{
    require(a, "sum_of");
    return leaf(ScalarKind::Sum, {a}, "sum(" + a.name() + ")");
}

ScalarExpr max_of(const Expr& a)
{
    require(a, "max_of");
    return leaf(ScalarKind::Max, {a}, "max(" + a.name() + ")");
}

ScalarExpr min_of(const Expr& a)
{
    require(a, "min_of");
    return leaf(ScalarKind::Min, {a}, "min(" + a.name() + ")");
}

ScalarExpr operator+(const ScalarExpr& x, const ScalarExpr& y) { return combination({1, 1}, {node_of(x), node_of(y)}, 0); }
ScalarExpr operator-(const ScalarExpr& x, const ScalarExpr& y) { return combination({1, -1}, {node_of(x), node_of(y)}, 0); }
ScalarExpr operator-(const ScalarExpr& x) { return combination({-1}, {node_of(x)}, 0); }
ScalarExpr operator*(const ScalarExpr& x, const ScalarExpr& y) { return binary(ScalarKind::Multiply, x, y, "*"); }
ScalarExpr operator/(const ScalarExpr& x, const ScalarExpr& y) { return binary(ScalarKind::Divide, x, y, "/"); }
ScalarExpr operator+(const ScalarExpr& x, Scalar c) { return combination({1}, {node_of(x)}, c); }
ScalarExpr operator+(Scalar c, const ScalarExpr& x) { return combination({1}, {node_of(x)}, c); }
ScalarExpr operator-(const ScalarExpr& x, Scalar c) { return combination({1}, {node_of(x)}, -c); }
ScalarExpr operator-(Scalar c, const ScalarExpr& x) { return combination({-1}, {node_of(x)}, c); }
ScalarExpr operator*(Scalar c, const ScalarExpr& x) { return combination({c}, {node_of(x)}, 0); }
ScalarExpr operator*(const ScalarExpr& x, Scalar c) { return combination({c}, {node_of(x)}, 0); }
ScalarExpr operator/(const ScalarExpr& x, Scalar c) { return combination({Scalar(1) / c}, {node_of(x)}, 0); }
ScalarExpr operator/(Scalar c, const ScalarExpr& x) { return binary(ScalarKind::Divide, ScalarExpr(c), x, "/"); }

namespace scalar {
ScalarExpr exp(const ScalarExpr& x) { return unary(ScalarFn::Exp, x, "exp"); }
ScalarExpr log(const ScalarExpr& x) { return unary(ScalarFn::Log, x, "log"); }
ScalarExpr sqrt(const ScalarExpr& x) { return unary(ScalarFn::Sqrt, x, "sqrt"); }
ScalarExpr abs(const ScalarExpr& x) { return unary(ScalarFn::Abs, x, "abs"); }
ScalarExpr tanh(const ScalarExpr& x) { return unary(ScalarFn::Tanh, x, "tanh"); }
ScalarExpr pow(const ScalarExpr& x, Real p) { return unary(ScalarFn::Pow, x, ("pow[" + std::to_string(p) + "]").c_str(), p); }
ScalarExpr max(const ScalarExpr& x, const ScalarExpr& y) { return binary(ScalarKind::Larger, x, y, "max"); }
ScalarExpr min(const ScalarExpr& x, const ScalarExpr& y) { return binary(ScalarKind::Smaller, x, y, "min"); }
} // namespace scalar

// ---------------------------------------------------------------- composed functional

namespace {

// A Vec destroyed with its owner.
struct OwnedVec {
    Vec v = nullptr;
    OwnedVec() = default;
    explicit OwnedVec(Vec x) : v(x) {}
    OwnedVec(const OwnedVec&) = delete;
    OwnedVec& operator=(const OwnedVec&) = delete;
    OwnedVec(OwnedVec&& o) noexcept : v(std::exchange(o.v, nullptr)) {}
    OwnedVec& operator=(OwnedVec&& o) noexcept
    {
        std::swap(v, o.v);
        return *this;
    }
    ~OwnedVec() { VecDestroy(&v); }
};

// The signs of the pairing of a space, |signs| (which coefficients belong to
// the domain's cells) and the penalties that keep the others out of a
// maximum and a minimum.
struct SpaceData {
    OwnedVec signs, mask, below, above;
};


// x -> s x, with the signs s of a pairing, between two spaces with the same
// layout (a space and its dual).
class SignOp final : public LinearOperator {
public:
    SignOp(SpacePtr domain, SpacePtr range, Vec signs) : d_(std::move(domain)), r_(std::move(range))
    {
        DECLIB_PETSC(VecDuplicate(signs, &s_.v));
        DECLIB_PETSC(VecCopy(signs, s_.v));
    }
    const SpacePtr& domain() const noexcept override { return d_; }
    const SpacePtr& range() const noexcept override { return r_; }
    void apply(const Form& x, Form& y) const override
    {
        DECLIB_PETSC(VecPointwiseMult(y.global_vec(), s_.v, x.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        DECLIB_PETSC(VecPointwiseMult(x.global_vec(), s_.v, y.global_vec()));
    }
    // Entry (i, i) = s_i: the two spaces share their layout, so the matrix
    // is diagonal even between a space and its dual.
    Mat assemble(MatType type) const override
    {
        PetscInt lo, hi;
        DECLIB_PETSC(VecGetOwnershipRange(s_.v, &lo, &hi));
        std::vector<PetscInt> idx(static_cast<std::size_t>(hi - lo));
        for (PetscInt i = lo; i < hi; ++i) idx[static_cast<std::size_t>(i - lo)] = i;
        std::vector<PetscScalar> vals(idx.size());
        const PetscScalar* s;
        DECLIB_PETSC(VecGetArrayRead(s_.v, &s));
        std::copy(s, s + vals.size(), vals.begin());
        DECLIB_PETSC(VecRestoreArrayRead(s_.v, &s));
        Mat A;
        DECLIB_PETSC(MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(s_.v)), &A));
        DECLIB_PETSC(MatSetSizes(A, hi - lo, hi - lo, PETSC_DETERMINE, PETSC_DETERMINE));
        DECLIB_PETSC(MatSetType(A, type));
        DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(idx.size()), idx.data(), idx.data()));
        DECLIB_PETSC(MatSetValuesCOO(A, vals.data(), INSERT_VALUES));
        return A;
    }
    Mat assemble_transpose(MatType type) const override { return assemble(type); }
    bool is_diagonal() const noexcept override { return d_->same_type_as(*r_); }
    std::string name() const override { return "pairing signs"; }
    bool lower(ir::NodeBuilder& b) const override { return ir::lower_diagonal(b, s_.v, name()); }
    bool lower_transpose(ir::NodeBuilder& b) const override { return ir::lower_diagonal(b, s_.v, name()); }

private:
    SpacePtr d_, r_;
    OwnedVec s_;
};

// The zero operator.
class ZeroOp final : public LinearOperator {
public:
    ZeroOp(SpacePtr d, SpacePtr r) : d_(std::move(d)), r_(std::move(r)) {}
    const SpacePtr& domain() const noexcept override { return d_; }
    const SpacePtr& range() const noexcept override { return r_; }
    void apply(const Form&, Form& y) const override { y.fill(0); }
    void apply_transpose(const Form&, Form& x) const override { x.fill(0); }
    std::string name() const override { return "zero"; }
    bool lower(ir::NodeBuilder& b) const override { return ir::lower_zero(b); }
    bool lower_transpose(ir::NodeBuilder& b) const override { return ir::lower_zero(b); }

private:
    SpacePtr d_, r_;
};

// delta -> (c . delta) x: the derivative of s x with respect to a form that s reads.
class RankOne final : public LinearOperator {
public:
    RankOne(Form c, const Form* x) : c_(std::move(c)), x_(x) {}
    const SpacePtr& domain() const noexcept override { return c_.space_ptr(); }
    const SpacePtr& range() const noexcept override { return x_->space_ptr(); }
    void apply(const Form& d, Form& y) const override
    {
        Scalar a;
        DECLIB_PETSC(VecDot(c_.global_vec(), d.global_vec(), &a));
        DECLIB_PETSC(VecAXPBY(y.global_vec(), a, 0, x_->global_vec()));
    }
    void apply_transpose(const Form& z, Form& out) const override
    {
        Scalar a;
        DECLIB_PETSC(VecDot(x_->global_vec(), z.global_vec(), &a));
        DECLIB_PETSC(VecAXPBY(out.global_vec(), a, 0, c_.global_vec()));
    }
    std::string name() const override { return "rank one"; }

private:
    Form c_;
    const Form* x_;
};

// The unit covector at the first coefficient of a (on the domain's cells)
// that attains its maximum or minimum: piecewise constant in a.
class Extremum final : public NaryOperator {
public:
    Extremum(SpacePtr V, bool max) : V_(std::move(V)), max_(max)
    {
        Vec sg = TopologicalPairing::signs(*V_);
        mask_.v = sg;
        DECLIB_PETSC(VecAbs(mask_.v));
        const Real big = std::numeric_limits<Real>::max() / 4;
        DECLIB_PETSC(VecDuplicate(mask_.v, &pen_.v));
        DECLIB_PETSC(VecCopy(mask_.v, pen_.v));
        DECLIB_PETSC(VecShift(pen_.v, -1));
        DECLIB_PETSC(VecScale(pen_.v, max_ ? big : -big));
    }
    int num_inputs() const noexcept override { return 1; }
    const SpacePtr& input(int) const override { return V_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        Vec t = y.global_vec();
        DECLIB_PETSC(VecPointwiseMult(t, mask_.v, x[0]->global_vec()));
        DECLIB_PETSC(VecAXPY(t, 1, pen_.v));
        PetscInt at;
        PetscReal m;
        if (max_)
            DECLIB_PETSC(VecMax(t, &at, &m));
        else
            DECLIB_PETSC(VecMin(t, &at, &m));
        DECLIB_PETSC(VecSet(t, 0));
        PetscInt lo, hi;
        DECLIB_PETSC(VecGetOwnershipRange(t, &lo, &hi));
        if (at >= lo && at < hi) DECLIB_PETSC(VecSetValue(t, at, 1, INSERT_VALUES));
        DECLIB_PETSC(VecAssemblyBegin(t));
        DECLIB_PETSC(VecAssemblyEnd(t));
    }
    bool depends_on(int) const noexcept override { return false; }
    OpPtr derivative(int, const std::vector<const Form*>&) const override
    {
        return std::make_shared<const ZeroOp>(V_, V_);
    }
    std::string name() const override { return max_ ? "argmax" : "argmin"; }

private:
    SpacePtr V_;
    bool max_;
    OwnedVec mask_, pen_;
};

} // namespace

struct ComposedFunctional::Impl {
    std::string name;
    ComposedOptions options;
    std::vector<Expr> arguments;
    std::vector<SpacePtr> arg_spaces;
    MultiSpacePtr domains;
    ComposedPtr op;            // outputs: the distinct forms the leaves read
    std::vector<Expr> outs;
    std::vector<NodePtr> order; // scalar nodes, inputs first
    std::vector<std::vector<int>> in; // scalar inputs of each node
    std::vector<std::vector<int>> leaf_out; // outputs each leaf reads
    std::vector<const SpaceData*> leaf_space;
    std::unordered_map<const FormSpace*, std::unique_ptr<SpaceData>> spaces;
    std::vector<const SpaceData*> arg_data;
    bool exact = true;

    // Work storage, reused between calls.
    mutable std::vector<Form> vals;          // the leaves' forms (value-only path)
    mutable std::vector<Scalar> v, adj;      // node values and adjoints
    mutable std::vector<PetscInt> where;     // location of a maximum or minimum
    mutable std::vector<std::unique_ptr<Form>> mb;   // M b of inner nodes
    mutable std::vector<std::unique_ptr<Form>> work; // scratch in a leaf's first space
    mutable std::vector<std::unique_ptr<Form>> dual; // scratch in its dual space (inner nodes)
    mutable std::vector<Form> cov;           // coefficient covectors (gradient path)
    // The Hessian actions (tangents of the covector (0) and gradient (1) expressions) by kind.
    mutable std::map<std::pair<int, Linearization>, ComposedPtr> hessians;

    const SpaceData& data(const SpacePtr& V)
    {
        auto& d = spaces[V.get()];
        if (!d) {
            d = std::make_unique<SpaceData>();
            d->signs.v = TopologicalPairing::signs(*V);
            DECLIB_PETSC(VecDuplicate(d->signs.v, &d->mask.v));
            DECLIB_PETSC(VecCopy(d->signs.v, d->mask.v));
            DECLIB_PETSC(VecAbs(d->mask.v));
            // below = -big off the domain's cells, 0 on them; above = -below.
            const Real big = std::numeric_limits<Real>::max() / 4;
            DECLIB_PETSC(VecDuplicate(d->mask.v, &d->below.v));
            DECLIB_PETSC(VecCopy(d->mask.v, d->below.v));
            DECLIB_PETSC(VecShift(d->below.v, -1));
            DECLIB_PETSC(VecScale(d->below.v, big));
            DECLIB_PETSC(VecDuplicate(d->below.v, &d->above.v));
            DECLIB_PETSC(VecCopy(d->below.v, d->above.v));
            DECLIB_PETSC(VecScale(d->above.v, -1));
        }
        return *d;
    }

    [[nodiscard]] int num_arguments() const { return static_cast<int>(arguments.size()); }

    void check(const std::vector<const Form*>& x) const
    {
        if (x.size() != arguments.size())
            throw TypeError(name + ": expected " + std::to_string(arguments.size()) + " arguments, got " +
                            std::to_string(x.size()));
        for (std::size_t j = 0; j < x.size(); ++j) {
            if (!x[j]) throw Error(name + ": null argument");
            if (!x[j]->space().same_type_as(*arg_spaces[j]))
                throw TypeError(name + ": argument " + std::to_string(j) + " is a " + to_string(x[j]->type()) +
                                ", expected a " + to_string(arg_spaces[j]->type()));
        }
    }

    // Node values from the leaves' forms y.
    Scalar forward(const std::vector<const Form*>& y) const
    {
        for (std::size_t i = 0; i < order.size(); ++i) {
            const ScalarNode& n = *order[i];
            const auto& c = in[i];
            const auto& lo = leaf_out[i];
            Scalar& r = v[i];
            switch (n.kind) {
            case ScalarKind::Constant: r = n.c; break;
            case ScalarKind::Pair:
                DECLIB_PETSC(VecPointwiseMult(work[i]->global_vec(), leaf_space[i]->signs.v, y[lo[0]]->global_vec()));
                DECLIB_PETSC(VecDot(work[i]->global_vec(), y[lo[1]]->global_vec(), &r));
                break;
            case ScalarKind::Inner:
                n.mass->apply(*y[lo[1]], *mb[i]);
                DECLIB_PETSC(VecPointwiseMult(work[i]->global_vec(), leaf_space[i]->signs.v, y[lo[0]]->global_vec()));
                DECLIB_PETSC(VecDot(work[i]->global_vec(), mb[i]->global_vec(), &r));
                break;
            case ScalarKind::Sum: DECLIB_PETSC(VecDot(leaf_space[i]->mask.v, y[lo[0]]->global_vec(), &r)); break;
            case ScalarKind::Max:
            case ScalarKind::Min: {
                const bool mx = n.kind == ScalarKind::Max;
                Vec t = work[i]->global_vec();
                DECLIB_PETSC(VecPointwiseMult(t, leaf_space[i]->mask.v, y[lo[0]]->global_vec()));
                DECLIB_PETSC(VecAXPY(t, 1, mx ? leaf_space[i]->below.v : leaf_space[i]->above.v));
                PetscReal m;
                if (mx)
                    DECLIB_PETSC(VecMax(t, &where[i], &m));
                else
                    DECLIB_PETSC(VecMin(t, &where[i], &m));
                r = m;
                break;
            }
            case ScalarKind::Combination:
                r = n.c;
                for (std::size_t s = 0; s < c.size(); ++s) r += n.coeffs[s] * v[c[s]];
                break;
            case ScalarKind::Multiply: r = v[c[0]] * v[c[1]]; break;
            case ScalarKind::Divide: r = v[c[0]] / v[c[1]]; break;
            case ScalarKind::Larger: r = v[c[0]] >= v[c[1]] ? v[c[0]] : v[c[1]]; break;
            case ScalarKind::Smaller: r = v[c[0]] <= v[c[1]] ? v[c[0]] : v[c[1]]; break;
            case ScalarKind::Unary: {
                const Scalar a = v[c[0]];
                switch (n.fn) {
                case ScalarFn::Exp: r = std::exp(a); break;
                case ScalarFn::Log: r = std::log(a); break;
                case ScalarFn::Sqrt: r = std::sqrt(a); break;
                case ScalarFn::Abs: r = std::abs(a); break;
                case ScalarFn::Pow: r = std::pow(a, n.c); break;
                case ScalarFn::Tanh: r = std::tanh(a); break;
                case ScalarFn::Sign: r = a > 0 ? 1 : (a < 0 ? -1 : 0); break;
                case ScalarFn::Step: r = a >= 0 ? 1 : 0; break;
                }
                break;
            }
            }
        }
        return v.back();
    }

    // Reverse sweep after forward(): adds dF/dy to w, one form per output.
    void reverse(const std::vector<const Form*>& y, const std::vector<Form*>& w) const
    {
        std::fill(adj.begin(), adj.end(), Scalar(0));
        adj.back() = 1;
        for (std::size_t i = order.size(); i-- > 0;) {
            const Scalar a = adj[i];
            if (a == Scalar(0)) continue;
            const ScalarNode& n = *order[i];
            const auto& c = in[i];
            const auto& lo = leaf_out[i];
            switch (n.kind) {
            case ScalarKind::Constant: break;
            case ScalarKind::Pair: {
                // <y0, y1> = sum s y0 y1: d/dy0 = s y1, d/dy1 = s y0.
                Vec t = work[i]->global_vec();
                DECLIB_PETSC(VecPointwiseMult(t, leaf_space[i]->signs.v, y[lo[1]]->global_vec()));
                DECLIB_PETSC(VecAXPY(w[lo[0]]->global_vec(), n.quadratic ? Scalar(2) * a : a, t));
                if (n.quadratic) break; // y1 = A y0 with s A symmetric: both parts are s y1
                DECLIB_PETSC(VecPointwiseMult(t, leaf_space[i]->signs.v, y[lo[0]]->global_vec()));
                DECLIB_PETSC(VecAXPY(w[lo[1]]->global_vec(), a, t));
                break;
            }
            case ScalarKind::Inner: {
                // <y0, M y1> = sum s y0 (M y1): d/dy0 = s M y1, d/dy1 = M^T (s y0).
                Vec t = work[i]->global_vec();
                DECLIB_PETSC(VecPointwiseMult(t, leaf_space[i]->signs.v, mb[i]->global_vec()));
                DECLIB_PETSC(VecAXPY(w[lo[0]]->global_vec(), a, t));
                DECLIB_PETSC(VecPointwiseMult(dual[i]->global_vec(), leaf_space[i]->signs.v, y[lo[0]]->global_vec()));
                n.mass->apply_transpose(*dual[i], *work[i]);
                DECLIB_PETSC(VecAXPY(w[lo[1]]->global_vec(), a, work[i]->global_vec()));
                break;
            }
            case ScalarKind::Sum: DECLIB_PETSC(VecAXPY(w[lo[0]]->global_vec(), a, leaf_space[i]->mask.v)); break;
            case ScalarKind::Max:
            case ScalarKind::Min: {
                Vec wv = w[lo[0]]->global_vec();
                PetscInt lo_, hi_;
                DECLIB_PETSC(VecGetOwnershipRange(wv, &lo_, &hi_));
                // VecMax/VecMin report the location on every rank.
                if (where[i] >= lo_ && where[i] < hi_) DECLIB_PETSC(VecSetValue(wv, where[i], a, ADD_VALUES));
                DECLIB_PETSC(VecAssemblyBegin(wv));
                DECLIB_PETSC(VecAssemblyEnd(wv));
                break;
            }
            case ScalarKind::Combination:
                for (std::size_t s = 0; s < c.size(); ++s) adj[c[s]] += n.coeffs[s] * a;
                break;
            case ScalarKind::Multiply:
                adj[c[0]] += a * v[c[1]];
                adj[c[1]] += a * v[c[0]];
                break;
            case ScalarKind::Divide:
                adj[c[0]] += a / v[c[1]];
                adj[c[1]] -= a * v[c[0]] / (v[c[1]] * v[c[1]]);
                break;
            case ScalarKind::Larger: adj[v[c[0]] >= v[c[1]] ? c[0] : c[1]] += a; break;
            case ScalarKind::Smaller: adj[v[c[0]] <= v[c[1]] ? c[0] : c[1]] += a; break;
            case ScalarKind::Unary: {
                const Scalar x = v[c[0]];
                Scalar d = 0;
                switch (n.fn) {
                case ScalarFn::Exp: d = v[i]; break;
                case ScalarFn::Log: d = 1 / x; break;
                case ScalarFn::Sqrt: d = Scalar(0.5) / v[i]; break;
                case ScalarFn::Abs: d = x > 0 ? 1 : (x < 0 ? -1 : 0); break;
                case ScalarFn::Pow: d = n.c * std::pow(x, n.c - 1); break;
                case ScalarFn::Tanh: d = 1 - v[i] * v[i]; break;
                case ScalarFn::Sign:
                case ScalarFn::Step: d = 0; break;
                }
                adj[c[0]] += a * d;
                break;
            }
            }
        }
    }

    // The value and, when c has entries, the coefficient covectors.
    Scalar evaluate(const std::vector<const Form*>& x, const std::vector<Form*>* c, Linearization kind) const
    {
        check(x);
        if (!op) {
            if (c)
                for (Form* f : *c)
                    if (f) f->fill(0);
            return forward({});
        }
        if (!c) {
            std::vector<Form*> y;
            std::vector<const Form*> yc;
            for (auto& f : vals) {
                y.push_back(&f);
                yc.push_back(&f);
            }
            op->apply(x, y);
            return forward(yc);
        }
        Scalar value = 0;
        op->apply_and_pullback(
            x,
            [&](const std::vector<const Form*>& y, const std::vector<Form*>& w) {
                value = forward(y);
                reverse(y, w);
            },
            *c, kind);
        return value;
    }

    // g_j = s_j c_j, the dual forms of the coefficient covectors.
    Scalar gradient(const std::vector<const Form*>& x, const std::vector<Form*>& g, Linearization kind) const
    {
        if (g.size() != arguments.size()) throw TypeError(name + ": one gradient form per argument expected");
        for (std::size_t j = 0; j < g.size(); ++j)
            if (g[j] && !g[j]->space().same_type_as(*arg_spaces[j]->dual_space()))
                throw TypeError(name + ": gradient " + std::to_string(j) + " is a " + to_string(g[j]->type()) +
                                ", expected a " + to_string(arg_spaces[j]->dual_space()->type()));
        std::vector<Form*> c(g.size(), nullptr);
        for (std::size_t j = 0; j < g.size(); ++j)
            if (g[j]) c[j] = &cov[j];
        const Scalar value = evaluate(x, &c, kind);
        for (std::size_t j = 0; j < g.size(); ++j)
            if (g[j])
                DECLIB_PETSC(VecPointwiseMult(g[j]->global_vec(), arg_data[j]->signs.v, cov[j].global_vec()));
        return value;
    }
};

ComposedFunctional::ComposedFunctional(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ComposedFunctional::~ComposedFunctional() = default;

ComposedFunctionalPtr ComposedFunctional::create(const ScalarExpr& expression, std::vector<Expr> arguments,
                                                 std::string name, ComposedOptions options)
{
    auto g = std::make_unique<Impl>();
    g->name = std::move(name);
    g->options = options;
    if (arguments.empty()) throw TypeError(g->name + ": a functional needs at least one argument");
    std::unordered_set<const void*> seen_args;
    for (const auto& a : arguments) {
        if (!a || !a.is_argument()) throw TypeError(g->name + ": " + (a ? a.name() : "<empty>") + " is not an argument");
        if (!seen_args.insert(a.node().get()).second) throw TypeError(g->name + ": argument " + a.name() + " is listed twice");
        g->arg_spaces.push_back(a.space());
    }
    g->arguments = arguments;
    g->domains = MultiFormSpace::create(g->arg_spaces);

    // Scalar nodes in topological order, the distinct forms the leaves read.
    std::unordered_map<const ScalarNode*, int> index;
    std::unordered_map<const void*, int> out_index;
    const auto visit = [&](const auto& self, const NodePtr& n) -> int {
        if (auto it = index.find(n.get()); it != index.end()) return it->second;
        std::vector<int> ins;
        for (const auto& c : n->in) ins.push_back(self(self, c));
        std::vector<int> outs;
        for (const auto& f : n->forms) {
            auto [it, fresh] = out_index.emplace(f.node().get(), static_cast<int>(g->outs.size()));
            if (fresh) g->outs.push_back(f);
            outs.push_back(it->second);
        }
        const int i = static_cast<int>(g->order.size());
        g->order.push_back(n);
        g->in.push_back(std::move(ins));
        g->leaf_out.push_back(std::move(outs));
        index.emplace(n.get(), i);
        return i;
    };
    visit(visit, node_of(expression));

    if (!g->outs.empty()) {
        // ComposedOperator::create checks that every argument the forms depend on is listed.
        g->op = ComposedOperator::create(g->outs, arguments, g->name, g->options);
        g->exact = g->op->has_exact_jacobian();
        for (const auto& f : g->outs) g->vals.push_back(f.space()->zeros());
    }
    const std::size_t N = g->order.size();
    g->v.assign(N, 0);
    g->adj.assign(N, 0);
    g->where.assign(N, -1);
    g->mb.resize(N);
    g->work.resize(N);
    g->dual.resize(N);
    g->leaf_space.assign(N, nullptr);
    for (std::size_t i = 0; i < N; ++i) {
        const ScalarNode& n = *g->order[i];
        if (n.forms.empty()) continue;
        const SpacePtr& V = n.forms[0].space();
        g->leaf_space[i] = &g->data(V);
        g->work[i] = std::make_unique<Form>(V->zeros());
        if (n.kind == ScalarKind::Inner) {
            g->mb[i] = std::make_unique<Form>(V->dual_space()->zeros());
            g->dual[i] = std::make_unique<Form>(V->dual_space()->zeros());
        }
    }
    for (const auto& V : g->arg_spaces) {
        g->arg_data.push_back(&g->data(V));
        g->cov.push_back(V->zeros());
    }
    return ComposedFunctionalPtr(new ComposedFunctional(std::move(g)));
}

int ComposedFunctional::num_arguments() const noexcept { return impl_->num_arguments(); }

const SpacePtr& ComposedFunctional::domain() const noexcept
{
    static const SpacePtr none;
    return impl_->arg_spaces.size() == 1 ? impl_->arg_spaces[0] : none;
}

const SpacePtr& ComposedFunctional::domain(int j) const
{
    if (j < 0 || j >= num_arguments())
        throw Error(impl_->name + ": argument " + std::to_string(j) + " out of range");
    return impl_->arg_spaces[static_cast<std::size_t>(j)];
}

const MultiSpacePtr& ComposedFunctional::domains() const noexcept { return impl_->domains; }

Scalar ComposedFunctional::value(const std::vector<const Form*>& x) const
{
    return impl_->evaluate(x, nullptr, Linearization::Exact);
}

Scalar ComposedFunctional::value(const Form& x) const
{
    if (num_arguments() != 1) throw TypeError(impl_->name + ": value(x) needs a one-argument functional");
    return value(std::vector<const Form*>{&x});
}

Scalar ComposedFunctional::value(const MultiForm& x) const
{
    if (!x.space().same_type_as(*impl_->domains)) throw TypeError(impl_->name + ": the point does not match the arguments");
    return value(x.pointers());
}

void ComposedFunctional::gradient(const std::vector<const Form*>& x, const std::vector<Form*>& g,
                                  Linearization kind) const
{
    (void)impl_->gradient(x, g, kind);
}

void ComposedFunctional::gradient(const Form& x, Form& g) const
{
    if (num_arguments() != 1) throw TypeError(impl_->name + ": gradient(x, g) needs a one-argument functional");
    gradient(std::vector<const Form*>{&x}, std::vector<Form*>{&g});
}

void ComposedFunctional::gradient(const MultiForm& x, MultiForm& g, Linearization kind) const
{
    (void)value_and_gradient(x, g, kind);
}

Scalar ComposedFunctional::value_and_gradient(const std::vector<const Form*>& x, const std::vector<Form*>& g,
                                              Linearization kind) const
{
    return impl_->gradient(x, g, kind);
}

Scalar ComposedFunctional::value_and_gradient(const MultiForm& x, MultiForm& g, Linearization kind) const
{
    if (!x.space().same_type_as(*impl_->domains) || !g.space().same_type_as(*impl_->domains->dual_space()))
        throw TypeError(impl_->name + ": multi-forms do not match the arguments and their dual spaces");
    return impl_->gradient(x.pointers(), g.pointers(), kind);
}

Scalar ComposedFunctional::covector(const std::vector<const Form*>& x, const std::vector<Form*>& c,
                                    Linearization kind) const
{
    if (c.size() != impl_->arguments.size()) throw TypeError(impl_->name + ": one covector form per argument expected");
    for (std::size_t j = 0; j < c.size(); ++j)
        if (c[j] && !c[j]->space().same_type_as(*impl_->arg_spaces[j]))
            throw TypeError(impl_->name + ": covector " + std::to_string(j) + " is not in the space of argument " +
                            std::to_string(j));
    return impl_->evaluate(x, &c, kind);
}

bool ComposedFunctional::has_exact_gradient() const noexcept { return impl_->exact; }

DerivativeQuality ComposedFunctional::derivative_quality(int order) const
{
    const Impl& g = *impl_;
    if (order <= 0) return DerivativeQuality::Exact;
    DerivativeQuality q = g.op ? g.op->derivative_quality(1) : DerivativeQuality::Exact;
    for (const NodePtr& n : g.order) {
        const bool kink = n->kind == ScalarKind::Max || n->kind == ScalarKind::Min ||
                          n->kind == ScalarKind::Larger || n->kind == ScalarKind::Smaller ||
                          (n->kind == ScalarKind::Unary &&
                           (n->fn == ScalarFn::Abs || n->fn == ScalarFn::Sign || n->fn == ScalarFn::Step));
        if (kink) q = weakest(q, DerivativeQuality::Piecewise);
    }
    if (order == 1 || q == DerivativeQuality::None || !g.op) return q;
    const Linearization kind = q == DerivativeQuality::Exact       ? Linearization::Exact
                               : q == DerivativeQuality::Piecewise ? Linearization::Piecewise
                                                                   : Linearization::Approximate;
    try {
        std::vector<Expr> c;
        for (int j = 0; j < num_arguments(); ++j) c.push_back(covector_expression(j, kind));
        return weakest(q, declib::derivative_quality(c, g.arguments, order - 1));
    } catch (const TypeError&) {
        return DerivativeQuality::None;
    }
}

const ComposedPtr& ComposedFunctional::forms() const noexcept { return impl_->op; }

namespace {
std::vector<Real> taylor(const ComposedFunctional& F, const std::vector<const Form*>& x,
                         const std::vector<const Form*>& v, Real h0, int n)
{
    const std::size_t m = x.size();
    if (v.size() != m) throw TypeError(F.name() + ": one direction per argument expected");
    std::vector<Form> g;
    std::vector<Form*> gp;
    for (std::size_t j = 0; j < m; ++j) {
        if (!v[j] || !v[j]->space().same_type_as(*F.domain(static_cast<int>(j))))
            throw TypeError(F.name() + ": direction " + std::to_string(j) + " does not match argument " + std::to_string(j));
        g.push_back(F.domain(static_cast<int>(j))->dual_space()->zeros());
    }
    for (auto& f : g) gp.push_back(&f);
    const Scalar f0 = F.value_and_gradient(x, gp);
    Scalar dv = 0;
    for (std::size_t j = 0; j < m; ++j) {
        const SpacePtr& V = F.domain(static_cast<int>(j));
        dv += V->is_boundary() ? (*BoundaryTopologicalPairing::create(V))(*v[j], g[j])
                               : (*TopologicalPairing::create(V))(*v[j], g[j]);
    }
    std::vector<Real> r;
    Real h = h0;
    for (int i = 0; i < n; ++i, h /= 2) {
        std::vector<Form> xp;
        std::vector<const Form*> xpp;
        for (std::size_t j = 0; j < m; ++j) {
            xp.push_back(x[j]->copy());
            xp.back().axpy(h, *v[j]);
        }
        for (const auto& f : xp) xpp.push_back(&f);
        r.push_back(std::abs(F.value(xpp) - f0 - h * dv));
    }
    return r;
}
} // namespace

std::vector<Real> ComposedFunctional::check_gradient(const MultiForm& x, const MultiForm& v, Real h0, int n) const
{
    if (!x.space().same_type_as(*impl_->domains) || !v.space().same_type_as(*impl_->domains))
        throw TypeError(impl_->name + ": the point or the direction does not match the arguments");
    return taylor(*this, x.pointers(), v.pointers(), h0, n);
}

std::vector<Real> ComposedFunctional::check_gradient(const Form& x, const Form& v, Real h0, int n) const
{
    if (num_arguments() != 1) throw TypeError(impl_->name + ": check_gradient(x, v) needs a one-argument functional");
    return taylor(*this, {&x}, {&v}, h0, n);
}

std::string ComposedFunctional::name() const { return impl_->name; }

// ---------------------------------------------------------------- scalars in form graphs

namespace {

// The value of a scalar expression that reads no form.
Scalar constant_value(const ScalarNode& n)
{
    std::vector<Scalar> a;
    for (const auto& c : n.in) a.push_back(constant_value(*c));
    switch (n.kind) {
    case ScalarKind::Constant: return n.c;
    case ScalarKind::Combination: {
        Scalar r = n.c;
        for (std::size_t s = 0; s < a.size(); ++s) r += n.coeffs[s] * a[s];
        return r;
    }
    case ScalarKind::Multiply: return a[0] * a[1];
    case ScalarKind::Divide: return a[0] / a[1];
    case ScalarKind::Larger: return a[0] >= a[1] ? a[0] : a[1];
    case ScalarKind::Smaller: return a[0] <= a[1] ? a[0] : a[1];
    case ScalarKind::Unary:
        switch (n.fn) {
        case ScalarFn::Exp: return std::exp(a[0]);
        case ScalarFn::Log: return std::log(a[0]);
        case ScalarFn::Sqrt: return std::sqrt(a[0]);
        case ScalarFn::Abs: return std::abs(a[0]);
        case ScalarFn::Pow: return std::pow(a[0], n.c);
        case ScalarFn::Tanh: return std::tanh(a[0]);
        case ScalarFn::Sign: return a[0] > 0 ? 1 : (a[0] < 0 ? -1 : 0);
        case ScalarFn::Step: return a[0] >= 0 ? 1 : 0;
        }
        break;
    default: break;
    }
    throw Error("ScalarExpr: " + n.name + " reads a form");
}

// The distinct forms the leaves of a scalar expression read, in first-use order.
void leaf_forms(const NodePtr& n, std::unordered_set<const ScalarNode*>& seen, std::vector<Expr>& out,
                std::unordered_set<const void*>& have)
{
    if (!seen.insert(n.get()).second) return;
    for (const auto& c : n->in) leaf_forms(c, seen, out, have);
    for (const auto& f : n->forms)
        if (have.insert(f.node().get()).second) out.push_back(f);
}

// The expression with every form replaced by its entry in `to`.
NodePtr substitute(const NodePtr& n, const std::unordered_map<const void*, Expr>& to,
                   std::unordered_map<const ScalarNode*, NodePtr>& memo)
{
    if (auto it = memo.find(n.get()); it != memo.end()) return it->second;
    auto copy = std::make_shared<ScalarNode>(*n);
    for (auto& c : copy->in) c = substitute(c, to, memo);
    for (auto& f : copy->forms) f = to.at(f.node().get());
    NodePtr r = copy;
    memo.emplace(n.get(), r);
    return r;
}

// s x as a node of the form graph: inputs are the forms s reads, then x.
class ScalarScale final : public NaryOperator {
public:
    ScalarScale(const ScalarExpr& s, SpacePtr X) : X_(std::move(X)), node_(s.node())
    {
        std::unordered_set<const ScalarNode*> seen;
        std::unordered_set<const void*> have;
        leaf_forms(s.node(), seen, leaves_, have);
        std::unordered_map<const void*, Expr> to;
        std::vector<Expr> args;
        for (const auto& f : leaves_) {
            args.push_back(Expr::argument(f.space(), f.name()));
            to.emplace(f.node().get(), args.back());
            in_.push_back(f.space());
        }
        in_.push_back(X_);
        std::unordered_map<const ScalarNode*, NodePtr> memo;
        F_ = ComposedFunctional::create(ScalarExpr(substitute(s.node(), to, memo)), args, s.name());
        name_ = "(" + s.name() + ") *";
    }
    [[nodiscard]] const std::vector<Expr>& leaves() const { return leaves_; }
    int num_inputs() const noexcept override { return static_cast<int>(in_.size()); }
    const SpacePtr& input(int s) const override { return in_.at(static_cast<std::size_t>(s)); }
    const SpacePtr& range() const noexcept override { return X_; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        const Scalar a = F_->value(std::vector<const Form*>(x.begin(), x.end() - 1));
        DECLIB_PETSC(VecAXPBY(y.global_vec(), a, 0, x.back()->global_vec()));
    }
    bool is_linear_in(int s) const noexcept override { return s == num_inputs() - 1; }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override
    {
        const std::vector<const Form*> lx(x.begin(), x.end() - 1);
        if (s == num_inputs() - 1) return F_->value(lx) * identity(X_);
        std::vector<Form*> c(lx.size(), nullptr);
        Form cs = in_[static_cast<std::size_t>(s)]->zeros();
        c[static_cast<std::size_t>(s)] = &cs;
        (void)F_->covector(lx, c);
        return std::make_shared<const RankOne>(std::move(cs), x.back());
    }
    // Second derivatives of s(l) x: d2s[v, u] x in two leaves, ds[v] u with a leaf and x, 0 in x twice.
    bool has_second_derivative(int s, int t) const noexcept override
    {
        const int X = num_inputs() - 1;
        if (s == X && t == X) return true;
        return second();
    }
    void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        const int X = num_inputs() - 1;
        if (s == X && t == X) {
            y.fill(0);
            return;
        }
        require_second(s, t);
        const std::vector<const Form*> lx(x.begin(), x.end() - 1);
        if (s != X && t != X) {
            const Scalar a = hessian(lx, s, v, t, u);
            DECLIB_PETSC(VecAXPBY(y.global_vec(), a, 0, x.back()->global_vec()));
        } else if (t == X) {
            DECLIB_PETSC(VecAXPBY(y.global_vec(), directional(lx, s, v), 0, u.global_vec()));
        } else {
            DECLIB_PETSC(VecAXPBY(y.global_vec(), directional(lx, t, u), 0, v.global_vec()));
        }
    }
    void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& w, Form& z) const override
    {
        const int X = num_inputs() - 1;
        if (s == X && t == X) {
            z.fill(0);
            return;
        }
        require_second(s, t);
        const std::vector<const Form*> lx(x.begin(), x.end() - 1);
        if (s != X && t != X) {
            // <w, x> (d/dl_t ds[v])
            Scalar wx;
            DECLIB_PETSC(VecDot(x.back()->global_vec(), w.global_vec(), &wx));
            hessian_covector(lx, s, v, t, z);
            DECLIB_PETSC(VecScale(z.global_vec(), wx));
        } else if (t == X) {
            // ds[v] w
            DECLIB_PETSC(VecAXPBY(z.global_vec(), directional(lx, s, v), 0, w.global_vec()));
        } else {
            // <w, v> grad_t s
            Scalar wv;
            DECLIB_PETSC(VecDot(v.global_vec(), w.global_vec(), &wv));
            std::vector<Form*> c(lx.size(), nullptr);
            c[static_cast<std::size_t>(t)] = &z;
            (void)F_->covector(lx, c);
            DECLIB_PETSC(VecScale(z.global_vec(), wv));
        }
    }
    std::string name() const override { return name_; }

    // s x with the leaves of s as reductions over the owned values (sums
    // with the pairing's signs for pairs and inner products, the inner
    // product's mass lowered inline; plain sums, maxima and minima) or, for
    // numbers of a GlobalSpace, as its entries; the arithmetic of s as
    // operations on those run-time scalars.
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != num_inputs()) return false;
        ir::Program& p = b.program();
        const int dim = p.dimension();
        std::unordered_map<const void*, int> leaf;
        for (std::size_t i = 0; i < leaves_.size(); ++i)
            leaf.emplace(leaves_[i].node().get(), static_cast<int>(i));
        auto global = [&](const Expr& e) -> const GlobalSpace* {
            return dynamic_cast<const GlobalSpace*>(e.space().get());
        };
        constexpr int max_entries = 64; // the numbers of a GlobalSpace read one run-time scalar each
        // A run-time scalar computed by a reduction.
        auto reduce = [&](ir::Reduce op, std::vector<ir::Statement> terms, int field = -1, int index = 0) {
            const ir::Ref r = p.reduced_scalar();
            std::string why;
            if (!ir::reads_fit(p, terms, why)) return ir::Ref(-1);
            b.reduce(ir::Reduction{op, p.node(r).index, std::move(terms), field, index});
            return r;
        };
        // The entries of a number leaf.
        auto entries = [&](int f, const GlobalSpace& G, std::vector<ir::Ref>& e) {
            if (G.size() > max_entries) return false;
            for (int j = 0; j < G.size(); ++j) e.push_back(reduce(ir::Reduce::Component, {}, f, j));
            return true;
        };
        // The sign of the topological pairing on the cells of a stratum.
        auto sign = [&](const SpacePtr& V, unsigned axes) {
            const bool primal = V->cells().complex == Complex::Primal;
            return Scalar(stag::complement_sign(primal ? axes : stag::complement(axes, dim), dim));
        };
        // Every value of field f on its owned cells: term(axes, c).
        auto over_values = [&](int f, const std::function<ir::Ref(unsigned, int)>& term) {
            std::vector<ir::Statement> t;
            const ir::Field& fd = p.field(f);
            for (unsigned axes = 0; axes < 8; ++axes)
                if ((fd.strata >> axes) & 1u)
                    for (int c = 0; c < fd.ncomp; ++c) {
                        const ir::Ref v = term(axes, c);
                        if (v < 0) return std::vector<ir::Statement>{};
                        t.push_back(ir::Statement{f, axes, c, ir::Region{}, v});
                    }
            return t;
        };
        std::unordered_map<const ScalarNode*, ir::Ref> memo;
        std::function<ir::Ref(const NodePtr&)> walk = [&](const NodePtr& n) -> ir::Ref {
            if (auto it = memo.find(n.get()); it != memo.end()) return it->second;
            std::vector<ir::Ref> in;
            for (const auto& c : n->in) {
                in.push_back(walk(c));
                if (in.back() < 0) return -1;
            }
            std::vector<int> f;
            for (const auto& e : n->forms) f.push_back(b.input(leaf.at(e.node().get())));
            ir::Ref r = -1;
            switch (n->kind) {
            case ScalarKind::Constant: r = p.constant(n->c); break;
            case ScalarKind::Pair:
            case ScalarKind::Inner: {
                const Expr& a = n->forms[0];
                if (global(a) || global(n->forms[1])) {
                    // Numbers pair by the dot product.
                    if (n->kind != ScalarKind::Pair || !global(a) || !global(n->forms[1])) return -1;
                    std::vector<ir::Ref> x, y;
                    if (!entries(f[0], *global(a), x) || !entries(f[1], *global(n->forms[1]), y)) return -1;
                    for (std::size_t j = 0; j < x.size(); ++j) {
                        if (x[j] < 0 || y[j] < 0) return -1;
                        const ir::Ref t = p.multiply(x[j], y[j]);
                        r = r < 0 ? t : p.add(r, t);
                    }
                    if (r < 0) r = p.constant(0);
                    break;
                }
                if (p.field(f[0]).strata != p.field(f[1]).strata || p.field(f[0]).ncomp != p.field(f[1]).ncomp)
                    return -1;
                // The right factor: b, or M b (the mass lowered, read where it is written).
                std::map<std::pair<unsigned, int>, ir::Ref> right;
                if (n->kind == ScalarKind::Inner) {
                    const auto* M = dynamic_cast<const LinearOperator*>(n->mass.get());
                    if (!M) return -1;
                    ir::NodeBuilder sb(p, {f[1]}, f[0]);
                    if (!M->lower(sb) || !sb.reductions().empty()) return -1;
                    for (const auto& st : sb.statements()) {
                        if (st.region.kind != ir::Region::Kind::Owned) return -1;
                        right[{st.stratum, st.component}] = st.value;
                    }
                }
                auto t = over_values(f[0], [&](unsigned axes, int c) -> ir::Ref {
                    ir::Ref y = p.read(f[1], axes, c);
                    if (n->kind == ScalarKind::Inner) {
                        const auto it = right.find({axes, c});
                        if (it == right.end()) return -1;
                        y = it->second;
                    }
                    return p.multiply(p.constant(sign(a.space(), axes)), p.multiply(p.read(f[0], axes, c), y));
                });
                if (t.empty()) return -1;
                r = reduce(ir::Reduce::Sum, std::move(t));
                break;
            }
            case ScalarKind::Sum:
            case ScalarKind::Max:
            case ScalarKind::Min: {
                const ir::Reduce op = n->kind == ScalarKind::Sum   ? ir::Reduce::Sum
                                      : n->kind == ScalarKind::Max ? ir::Reduce::Max
                                                                   : ir::Reduce::Min;
                if (const auto* G = global(n->forms[0])) {
                    std::vector<ir::Ref> x;
                    if (!entries(f[0], *G, x)) return -1;
                    for (ir::Ref e : x) {
                        if (e < 0) return -1;
                        r = r < 0                     ? e
                            : op == ir::Reduce::Sum   ? p.add(r, e)
                            : op == ir::Reduce::Max   ? p.binary(PointwiseBinary::Max, r, e)
                                                      : p.binary(PointwiseBinary::Min, r, e);
                    }
                    if (r < 0) return -1;
                    break;
                }
                // The node-by-node evaluation masks the values off the
                // domain's cells (|signs| = 0); the owned values of a form on
                // the grid are all on them.
                if (op != ir::Reduce::Sum && !all_on_cells(n->forms[0].space())) return -1;
                auto t = over_values(f[0], [&](unsigned axes, int c) { return p.read(f[0], axes, c); });
                if (t.empty()) return -1;
                r = reduce(op, std::move(t));
                break;
            }
            case ScalarKind::Combination:
                for (std::size_t k = 0; k < in.size(); ++k) {
                    const ir::Ref t = p.multiply(p.constant(n->coeffs[k]), in[k]);
                    r = r < 0 ? t : p.add(r, t);
                }
                if (r < 0 || n->c != Scalar(0)) r = r < 0 ? p.constant(n->c) : p.add(r, p.constant(n->c));
                break;
            case ScalarKind::Multiply: r = p.multiply(in[0], in[1]); break;
            case ScalarKind::Divide: r = p.divide(in[0], in[1]); break;
            case ScalarKind::Larger: r = p.binary(PointwiseBinary::Max, in[0], in[1]); break;
            case ScalarKind::Smaller: r = p.binary(PointwiseBinary::Min, in[0], in[1]); break;
            case ScalarKind::Unary:
                switch (n->fn) {
                case ScalarFn::Exp: r = p.function(PointwiseFunction::Exp, in[0]); break;
                case ScalarFn::Log: r = p.function(PointwiseFunction::Log, in[0]); break;
                case ScalarFn::Sqrt: r = p.function(PointwiseFunction::Sqrt, in[0]); break;
                case ScalarFn::Abs: r = p.function(PointwiseFunction::Abs, in[0]); break;
                case ScalarFn::Tanh: r = p.function(PointwiseFunction::Tanh, in[0]); break;
                case ScalarFn::Pow: r = p.power(in[0], n->c); break;
                case ScalarFn::Step: r = p.function(PointwiseFunction::Step, in[0]); break;
                case ScalarFn::Sign:
                    // 0 at 0: step(a) - step(-a).
                    r = p.subtract(p.function(PointwiseFunction::Step, in[0]),
                                   p.function(PointwiseFunction::Step, p.negate(in[0])));
                    break;
                }
                break;
            }
            memo.emplace(n.get(), r);
            return r;
        };
        const ir::Ref sv = walk(node_);
        if (sv < 0) return false;
        const int x = b.input(num_inputs() - 1);
        const ir::Field& out = b.field(b.output());
        for (unsigned axes = 0; axes < 8; ++axes)
            if ((out.strata >> axes) & 1u)
                for (int c = 0; c < out.ncomp; ++c) b.assign(axes, c, p.multiply(sv, p.read(x, axes, c)));
        return true;
    }

private:
    // Whether every owned value of the space is on one of the domain's
    // cells (|pairing signs| = 1 everywhere). Collective.
    static bool all_on_cells(const SpacePtr& V)
    {
        Vec s = TopologicalPairing::signs(*V);
        DECLIB_PETSC(VecAbs(s));
        PetscReal m = 0;
        DECLIB_PETSC(VecMin(s, nullptr, &m));
        DECLIB_PETSC(VecDestroy(&s));
        return m >= Real(1);
    }

    void require_second(int s, int t) const
    {
        if (!second())
            throw TypeError(name_ + ": the scalar " + F_->name() + " has no second derivative (s=" +
                            std::to_string(s) + ", t=" + std::to_string(t) + ")");
    }
    // Whether the scalar has exact second derivatives (computed on first use: building the derivative
    // graphs of the scalar creates scaling nodes again).
    bool second() const noexcept
    {
        if (second_ < 0) {
            try {
                second_ = F_->derivative_quality(2) == DerivativeQuality::Exact ? 1 : 0;
            } catch (...) {
                second_ = 0;
            }
        }
        return second_ == 1;
    }
    // ds[v] with v in leaf s.
    Scalar directional(const std::vector<const Form*>& lx, int s, const Form& v) const
    {
        std::vector<Form*> c(lx.size(), nullptr);
        Form cs = in_[static_cast<std::size_t>(s)]->zeros();
        c[static_cast<std::size_t>(s)] = &cs;
        (void)F_->covector(lx, c);
        Scalar r;
        DECLIB_PETSC(VecDot(cs.global_vec(), v.global_vec(), &r));
        return r;
    }
    // The covector in leaf t of the Hessian of s along v in leaf s, into z.
    void hessian_covector(const std::vector<const Form*>& lx, int s, const Form& v, int t, Form& z) const
    {
        std::vector<Form> zero;
        zero.reserve(lx.size());
        std::vector<const Form*> dirs(lx.size());
        for (std::size_t j = 0; j < lx.size(); ++j) {
            if (static_cast<int>(j) == s) {
                dirs[j] = &v;
            } else {
                zero.push_back(in_[j]->zeros());
                dirs[j] = &zero.back();
            }
        }
        std::vector<Form*> c(lx.size(), nullptr);
        c[static_cast<std::size_t>(t)] = &z;
        F_->hessian_covector(lx, dirs, c);
    }
    // d2s[v, u] with v in leaf s and u in leaf t.
    Scalar hessian(const std::vector<const Form*>& lx, int s, const Form& v, int t, const Form& u) const
    {
        Form z = in_[static_cast<std::size_t>(t)]->zeros();
        hessian_covector(lx, s, v, t, z);
        Scalar r;
        DECLIB_PETSC(VecDot(z.global_vec(), u.global_vec(), &r));
        return r;
    }

    SpacePtr X_;
    NodePtr node_; // the scalar, its leaves reading leaves_
    std::vector<Expr> leaves_;
    std::vector<SpacePtr> in_;
    ComposedFunctionalPtr F_;
    std::string name_;
    mutable int second_ = -1;
};

} // namespace

Expr operator*(const ScalarExpr& s, const Expr& x)
{
    if (!x) throw Error("ScalarExpr * Expr: empty expression");
    const NodePtr& n = node_of(s);
    if (s.is_constant()) return constant_value(*n) * x;
    auto op = std::make_shared<const ScalarScale>(s, x.space());
    std::vector<Expr> in = op->leaves();
    in.push_back(x);
    return (*op)(in);
}

Expr operator*(const Expr& x, const ScalarExpr& s) { return s * x; }

const std::vector<Expr>& ComposedFunctional::arguments() const noexcept { return impl_->arguments; }

Expr ComposedFunctional::covector_expression(int j, Linearization kind) const
{
    const Impl& g = *impl_;
    const SpacePtr& Vj = domain(j);
    if (!g.op) return Expr::constant(Vj->zeros(), "0");
    const std::size_t N = g.order.size();
    std::vector<std::optional<ScalarExpr>> adj(N);
    adj[N - 1] = ScalarExpr(Scalar(1));
    auto add = [&](int i, const ScalarExpr& e) {
        auto& a = adj[static_cast<std::size_t>(i)];
        a = a ? *a + e : e;
    };
    // a e, as a plain scaling when a is a number.
    auto scaled = [](const ScalarExpr& a, const Expr& e) -> Expr {
        if (a.is_constant()) {
            const Scalar c = constant_value(*a.node());
            return c == Scalar(1) ? e : c * e;
        }
        return a * e;
    };
    auto sign_op = [&](const SpacePtr& from, const SpacePtr& to, const SpaceData* d) {
        return std::make_shared<const SignOp>(from, to, d->signs.v);
    };
    std::vector<std::vector<Expr>> seed(g.outs.size());
    for (std::size_t i = N; i-- > 0;) {
        if (!adj[i]) continue;
        const ScalarExpr a = *adj[i];
        const ScalarNode& n = *g.order[i];
        const auto& c = g.in[i];
        const auto& lo = g.leaf_out[i];
        auto node = [&](int k) { return ScalarExpr(g.order[static_cast<std::size_t>(k)]); };
        const ScalarExpr self(g.order[i]);
        switch (n.kind) {
        case ScalarKind::Constant: break;
        case ScalarKind::Pair: {
            const Expr& p = g.outs[static_cast<std::size_t>(lo[0])];
            const Expr& q = g.outs[static_cast<std::size_t>(lo[1])];
            seed[static_cast<std::size_t>(lo[0])].push_back(
                scaled(n.quadratic ? Scalar(2) * a : a, (*sign_op(q.space(), p.space(), g.leaf_space[i]))(q)));
            if (n.quadratic) break;
            seed[static_cast<std::size_t>(lo[1])].push_back(scaled(a, (*sign_op(p.space(), q.space(), g.leaf_space[i]))(p)));
            break;
        }
        case ScalarKind::Inner: {
            const Expr& p = g.outs[static_cast<std::size_t>(lo[0])];
            const Expr& q = g.outs[static_cast<std::size_t>(lo[1])];
            const OpPtr& M = n.mass;
            const SpacePtr& Vs = M->range();
            seed[static_cast<std::size_t>(lo[0])].push_back(scaled(a, (*sign_op(Vs, p.space(), g.leaf_space[i]))((*M)(q))));
            seed[static_cast<std::size_t>(lo[1])].push_back(
                scaled(a, (*transpose(M))((*sign_op(p.space(), Vs, g.leaf_space[i]))(p))));
            break;
        }
        case ScalarKind::Sum: {
            const Expr& p = g.outs[static_cast<std::size_t>(lo[0])];
            Form mask = p.space()->zeros();
            DECLIB_PETSC(VecCopy(g.leaf_space[i]->mask.v, mask.global_vec()));
            seed[static_cast<std::size_t>(lo[0])].push_back(scaled(a, Expr::constant(std::move(mask), "mask")));
            break;
        }
        case ScalarKind::Max:
        case ScalarKind::Min: {
            const Expr& p = g.outs[static_cast<std::size_t>(lo[0])];
            const auto e = std::make_shared<const Extremum>(p.space(), n.kind == ScalarKind::Max);
            seed[static_cast<std::size_t>(lo[0])].push_back(scaled(a, (*e)({p})));
            break;
        }
        case ScalarKind::Combination:
            for (std::size_t s = 0; s < c.size(); ++s) add(c[s], n.coeffs[s] * a);
            break;
        case ScalarKind::Multiply:
            add(c[0], a * node(c[1]));
            add(c[1], a * node(c[0]));
            break;
        case ScalarKind::Divide:
            add(c[0], a / node(c[1]));
            add(c[1], -(a * self / node(c[1])));
            break;
        case ScalarKind::Larger:
        case ScalarKind::Smaller: {
            // The larger (smaller) input, the first on a tie.
            const ScalarExpr d = n.kind == ScalarKind::Larger ? node(c[0]) - node(c[1]) : node(c[1]) - node(c[0]);
            const ScalarExpr pick = unary(ScalarFn::Step, d, "step");
            add(c[0], a * pick);
            add(c[1], a * (1.0 - pick));
            break;
        }
        case ScalarKind::Unary: {
            const ScalarExpr x = node(c[0]);
            switch (n.fn) {
            case ScalarFn::Exp: add(c[0], a * self); break;
            case ScalarFn::Log: add(c[0], a / x); break;
            case ScalarFn::Sqrt: add(c[0], 0.5 * a / self); break;
            case ScalarFn::Abs: add(c[0], a * unary(ScalarFn::Sign, x, "sign")); break;
            case ScalarFn::Pow: add(c[0], (n.c * a) * scalar::pow(x, n.c - 1)); break;
            case ScalarFn::Tanh: add(c[0], a * (1.0 - self * self)); break;
            case ScalarFn::Sign:
            case ScalarFn::Step: break;
            }
            break;
        }
        }
    }
    std::vector<Expr> w(g.outs.size());
    for (std::size_t k = 0; k < seed.size(); ++k) {
        if (seed[k].empty()) continue;
        Expr t = seed[k][0];
        for (std::size_t r = 1; r < seed[k].size(); ++r) t = t + seed[k][r];
        w[k] = t;
    }
    return adjoint(g.outs, w, {g.arguments[static_cast<std::size_t>(j)]}, kind).front();
}

namespace {

void require_entries(const std::string& who, std::size_t got, std::size_t want, const char* what)
{
    if (got != want)
        throw TypeError(who + ": " + std::to_string(want) + " " + what + " expected, got " + std::to_string(got));
}

} // namespace

void ComposedFunctional::hessian_action(const std::vector<const Form*>& x, const std::vector<const Form*>& v,
                                        const std::vector<Form*>& h, Linearization kind) const
{
    const auto m = static_cast<std::size_t>(num_arguments());
    require_entries(impl_->name + ": hessian_action", x.size(), m, "points");
    require_entries(impl_->name + ": hessian_action", v.size(), m, "directions");
    require_entries(impl_->name + ": hessian_action", h.size(), m, "results");
    auto& H = impl_->hessians[{1, kind}];
    if (!H) {
        std::vector<Expr> g, args = impl_->arguments;
        std::vector<std::pair<Expr, Expr>> dirs;
        for (int j = 0; j < num_arguments(); ++j) {
            g.push_back(gradient_expression(j, kind));
            Expr d = Expr::argument(domain(j), "d" + std::to_string(j));
            dirs.emplace_back(impl_->arguments[static_cast<std::size_t>(j)], d);
            args.push_back(d);
        }
        H = ComposedOperator::create(tangent(g, dirs, kind), args, impl_->name + " Hessian", impl_->options);
    }
    std::vector<const Form*> in = x;
    in.insert(in.end(), v.begin(), v.end());
    H->apply(in, h);
}

void ComposedFunctional::hessian_action(const MultiForm& x, const MultiForm& v, MultiForm& h,
                                        Linearization kind) const
{
    if (!x.space().same_type_as(*impl_->domains) || !v.space().same_type_as(*impl_->domains) ||
        !h.space().same_type_as(*impl_->domains->dual_space()))
        throw TypeError(impl_->name + ": hessian_action: multi-forms do not match the arguments");
    hessian_action(x.pointers(), v.pointers(), h.pointers(), kind);
}

void ComposedFunctional::hessian_action(const Form& x, const Form& v, Form& h) const
{
    if (num_arguments() != 1)
        throw TypeError(impl_->name + ": hessian_action(x, v, h) needs a one-argument functional");
    hessian_action(std::vector<const Form*>{&x}, std::vector<const Form*>{&v}, std::vector<Form*>{&h});
}

void ComposedFunctional::hessian_covector(const std::vector<const Form*>& x, const std::vector<const Form*>& v,
                                          const std::vector<Form*>& c, Linearization kind) const
{
    const auto m = static_cast<std::size_t>(num_arguments());
    require_entries(impl_->name + ": hessian_covector", x.size(), m, "points");
    require_entries(impl_->name + ": hessian_covector", v.size(), m, "directions");
    require_entries(impl_->name + ": hessian_covector", c.size(), m, "results");
    auto& H = impl_->hessians[{0, kind}];
    if (!H) {
        std::vector<Expr> g, args = impl_->arguments;
        std::vector<std::pair<Expr, Expr>> dirs;
        for (int j = 0; j < num_arguments(); ++j) {
            g.push_back(covector_expression(j, kind));
            Expr d = Expr::argument(domain(j), "d" + std::to_string(j));
            dirs.emplace_back(impl_->arguments[static_cast<std::size_t>(j)], d);
            args.push_back(d);
        }
        H = ComposedOperator::create(tangent(g, dirs, kind), args, impl_->name + " Hessian covector", impl_->options);
    }
    std::vector<const Form*> in = x;
    in.insert(in.end(), v.begin(), v.end());
    H->apply(in, c);
}

Expr ComposedFunctional::gradient_expression(int j, Linearization kind) const
{
    const SpacePtr& Vj = domain(j);
    const auto S = std::make_shared<const SignOp>(Vj, Vj->dual_space(), impl_->arg_data[static_cast<std::size_t>(j)]->signs.v);
    return (*S)(covector_expression(j, kind));
}

} // namespace declib
