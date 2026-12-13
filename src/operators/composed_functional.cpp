#include "declib/operators/composed_functional.hpp"

#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "declib/core/error.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/pairing.hpp"
#include "detail/petsc.hpp"

namespace declib {

namespace detail {

enum class ScalarKind { Constant, Pair, Inner, Sum, Max, Min, Combination, Multiply, Divide, Unary, Larger, Smaller };
enum class ScalarFn { Exp, Log, Sqrt, Abs, Pow, Tanh };

struct ScalarNode {
    ScalarKind kind = ScalarKind::Constant;
    Scalar c = 0;                // constant; offset of a combination; exponent of a power
    std::vector<Scalar> coeffs;  // combination
    std::vector<std::shared_ptr<const ScalarNode>> in;
    std::vector<Expr> forms;     // the forms a leaf reads
    std::shared_ptr<const InnerProduct> ip;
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

ScalarExpr inner(const Expr& a, const Expr& b, const HodgeOptions& scheme)
{
    require(a, "inner");
    require(b, "inner");
    if (!a.space()->same_type_as(*b.space()))
        throw TypeError("inner: " + a.name() + " and " + b.name() + " are not in the same space");
    ScalarExpr s = leaf(ScalarKind::Inner, {a, b}, "(" + a.name() + ", " + b.name() + ")");
    auto n = std::make_shared<ScalarNode>(*s.node());
    n->ip = InnerProduct::create(a.space(), scheme);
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

} // namespace

struct ComposedFunctional::Impl {
    std::string name;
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
                n.ip->mass()->apply(*y[lo[1]], *mb[i]);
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
                DECLIB_PETSC(VecAXPY(w[lo[0]]->global_vec(), a, t));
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
                n.ip->mass()->apply_transpose(*dual[i], *work[i]);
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
                                                 std::string name)
{
    auto g = std::make_unique<Impl>();
    g->name = std::move(name);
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
        g->op = ComposedOperator::create(g->outs, arguments, g->name);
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
    for (std::size_t j = 0; j < m; ++j) dv += (*TopologicalPairing::create(F.domain(static_cast<int>(j))))(*v[j], g[j]);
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

} // namespace declib
