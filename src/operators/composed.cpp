#include "declib/operators/composed.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>

#include "declib/core/error.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/operators/pointwise.hpp"
#include "detail/petsc.hpp"

namespace declib {

// ---------------------------------------------------------------- nodes

namespace detail {

enum class NodeKind { Argument, Parameter, Linear, Bilinear, Nonlinear, Combination, Pointwise };

struct ExprNode {
    NodeKind kind = NodeKind::Parameter;
    SpacePtr space;
    std::string name;
    std::vector<std::shared_ptr<const ExprNode>> inputs;
    std::optional<Linearization> rule;
    // Parameter
    const Form* form = nullptr;
    std::shared_ptr<const Form> owned;
    // Operators
    OpPtr linear;
    BilinearPtr bilinear;
    NonlinearPtr nonlinear;
    std::shared_ptr<const PointwiseBinaryMap> binary;
    PointwiseBinary binop = PointwiseBinary::Add;
    // Combination: sum of coeffs[i] * inputs[i]
    std::vector<Scalar> coeffs;
};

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

Expr binary(PointwiseBinary op, const Expr& a, const Expr& b, const char* name)
{
    require(a, name);
    require(b, name);
    if (!a.space()->same_type_as(*b.space()))
        throw TypeError(std::string("pointwise ") + name + " of a " + to_string(a.space()->type()) + " and a " +
                        to_string(b.space()->type()));
    ExprNode n;
    n.kind = NodeKind::Pointwise;
    n.space = a.space();
    n.binary = PointwiseBinaryMap::create(a.space(), op);
    n.binop = op;
    n.inputs = {a.node(), b.node()};
    n.name = name;
    return make(std::move(n));
}

Expr unary(const Expr& x, PointwiseFunction f) { return (*PointwiseMap::create(require(x, "pointwise")->space, f))(x); }

Expr constant_of(const SpacePtr& space, Scalar c)
{
    return Expr::constant(pointwise::constant(space, c), std::to_string(c));
}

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
Expr pow(const Expr& x, Real p) { return (*PointwiseMap::power(require(x, "pow")->space, p))(x); }
Expr pow(const Expr& x, const Expr& y) { return binary(PointwiseBinary::Power, x, y, "pow"); }
Expr atan2(const Expr& y, const Expr& x) { return binary(PointwiseBinary::Atan2, y, x, "atan2"); }
Expr min(const Expr& x, const Expr& y) { return binary(PointwiseBinary::Min, x, y, "min"); }
Expr max(const Expr& x, const Expr& y) { return binary(PointwiseBinary::Max, x, y, "max"); }
} // namespace pointwise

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

} // namespace

struct ComposedOperator::Impl {
    std::string name;
    std::vector<NodePtr> nodes; // topological order: inputs first
    std::vector<std::vector<int>> inputs;
    std::vector<int> arg_of;  // argument number of a node, or -1
    std::vector<int> arg_node; // node of an argument
    std::vector<SpacePtr> domains;
    std::vector<std::uint64_t> depends;
    std::vector<bool> exact;
    std::vector<int> params; // parameter nodes
    std::vector<int> outs; // output nodes
    int out = 0;           // outs[0]
    MultiSpacePtr dom_multi, ran_multi;
    Structure structure = Structure::Nonlinear;
    bool all_exact = true;
    std::shared_ptr<void> ws; // workspace of apply()
};

namespace {

using Impl = ComposedOperator::Impl;

// The values of every node at one point.
struct Workspace {
    std::vector<std::unique_ptr<Form>> own;
    std::vector<const Form*> val;

    explicit Workspace(const Impl& g)
    {
        own.resize(g.nodes.size());
        val.assign(g.nodes.size(), nullptr);
        for (std::size_t i = 0; i < g.nodes.size(); ++i) {
            const ExprNode& n = *g.nodes[i];
            if (n.kind == NodeKind::Parameter)
                val[i] = n.form;
            else if (n.kind != NodeKind::Argument) {
                own[i] = std::make_unique<Form>(n.space->zeros());
                val[i] = own[i].get();
            }
        }
    }

    void evaluate(const Impl& g, const std::vector<const Form*>& args)
    {
        for (std::size_t i = 0; i < g.nodes.size(); ++i) {
            const ExprNode& n = *g.nodes[i];
            const auto& in = g.inputs[i];
            switch (n.kind) {
            case NodeKind::Argument: val[i] = args[static_cast<std::size_t>(g.arg_of[i])]; break;
            case NodeKind::Parameter: break;
            case NodeKind::Linear: n.linear->apply(*val[in[0]], *own[i]); break;
            case NodeKind::Bilinear: n.bilinear->apply(*val[in[0]], *val[in[1]], *own[i]); break;
            case NodeKind::Nonlinear: n.nonlinear->apply(*val[in[0]], *own[i]); break;
            case NodeKind::Pointwise: n.binary->apply(*val[in[0]], *val[in[1]], *own[i]); break;
            case NodeKind::Combination:
                own[i]->fill(0);
                for (std::size_t s = 0; s < in.size(); ++s) own[i]->axpy(n.coeffs[s], *val[in[s]]);
                break;
            }
        }
    }
};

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

private:
    SpacePtr d_, r_;
};

// Values, local derivatives and sweeps at one point, for one kind of
// linearization.
class Linearizer {
public:
    Linearizer(const Impl& g, Linearization kind) : g_(g), kind_(kind), ws_(g)
    {
        if (kind == Linearization::Frozen) throw Error(g.name + ": Linearization::Frozen is not a Jacobian kind");
        const std::size_t N = g.nodes.size();
        act_.assign(N, 0);
        local_.resize(N);
        tan_.resize(N);
        adj_.resize(N);
        scratch_.resize(N);
        for (std::size_t i = 0; i < N; ++i) {
            const ExprNode& n = *g.nodes[i];
            if (n.kind == NodeKind::Argument) {
                act_[i] = std::uint64_t(1) << g.arg_of[i];
                continue;
            }
            if (rule(i) == Linearization::Frozen) continue;
            for (int c : g.inputs[i]) act_[i] |= act_[static_cast<std::size_t>(c)];
            if (act_[i] && rule(i) == Linearization::Exact && !g.exact[i])
                throw TypeError(g.name + ": node " + n.name +
                                " has no exact derivative; use Linearization::Approximate");
        }
    }

    // Evaluates the graph at args and rebuilds the local derivatives.
    void build(const std::vector<const Form*>& args)
    {
        ws_.evaluate(g_, args);
        for (std::size_t i = 0; i < g_.nodes.size(); ++i) {
            local_[i].clear();
            if (!act_[i] || g_.nodes[i]->kind == NodeKind::Argument) continue;
            const ExprNode& n = *g_.nodes[i];
            const auto& in = g_.inputs[i];
            const bool exact = rule(i) == Linearization::Exact;
            local_[i].resize(in.size());
            for (std::size_t s = 0; s < in.size(); ++s) {
                if (!act_[static_cast<std::size_t>(in[s])]) continue;
                Local& L = local_[i][s];
                const auto& v = ws_.val;
                switch (n.kind) {
                case NodeKind::Linear: L.op = n.linear; break;
                case NodeKind::Combination:
                    L.scalar = true;
                    L.c = n.coeffs[s];
                    break;
                case NodeKind::Bilinear: {
                    const Form& a = *v[in[0]];
                    const Form& b = *v[in[1]];
                    if (s == 0)
                        L.op = exact ? n.bilinear->fix_right(b) : n.bilinear->approximate_jacobian_left(a, b);
                    else
                        L.op = exact ? n.bilinear->fix_left(a) : n.bilinear->approximate_jacobian_right(a, b);
                    break;
                }
                case NodeKind::Nonlinear:
                    L.op = exact ? n.nonlinear->jacobian(*v[in[0]]) : n.nonlinear->approximate_jacobian(*v[in[0]]);
                    break;
                case NodeKind::Pointwise:
                    L.op = n.binary->jacobian(static_cast<int>(s), *v[in[0]], *v[in[1]]);
                    break;
                default: break;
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
        std::vector<const Form*> t(g_.nodes.size(), nullptr);
        for (std::size_t i = 0; i < g_.nodes.size(); ++i) {
            if (!(act_[i] & seeds)) continue;
            if (g_.nodes[i]->kind == NodeKind::Argument) {
                t[i] = v[static_cast<std::size_t>(g_.arg_of[i])];
                continue;
            }
            Form& ti = form(tan_, i);
            bool first = true;
            const auto& in = g_.inputs[i];
            for (std::size_t s = 0; s < in.size(); ++s) {
                const Form* tc = t[static_cast<std::size_t>(in[s])];
                const Local& L = local_[i][s];
                if (!tc || L.none()) continue;
                if (L.scalar) {
                    if (first)
                        DECLIB_PETSC(VecAXPBY(ti.global_vec(), L.c, 0, tc->global_vec()));
                    else
                        ti.axpy(L.c, *tc);
                } else if (first) {
                    L.op->apply(*tc, ti);
                } else {
                    Form& sc = form(scratch_, i);
                    L.op->apply(*tc, sc);
                    ti.axpy(1, sc);
                }
                first = false;
            }
            if (first) ti.fill(0);
            t[i] = &ti;
        }
        for (std::size_t k = 0; k < y.size(); ++k) {
            if (!y[k]) continue;
            const Form* to = t[static_cast<std::size_t>(g_.outs[k])];
            if (to)
                DECLIB_PETSC(VecCopy(to->global_vec(), y[k]->global_vec()));
            else
                y[k]->fill(0);
        }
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
        std::vector<bool> set(N, false);
        for (std::size_t k = 0; k < w.size(); ++k) {
            const auto o = static_cast<std::size_t>(g_.outs[k]);
            if (!w[k] || !act_[o]) continue;
            Form& ao = form(adj_, o);
            if (!set[o])
                DECLIB_PETSC(VecCopy(w[k]->global_vec(), ao.global_vec()));
            else
                ao.axpy(1, *w[k]);
            set[o] = true;
        }
        for (std::size_t ii = N; ii-- > 0;) {
            if (!set[ii] || g_.nodes[ii]->kind == NodeKind::Argument) continue;
            const Form& ai = *adj_[ii];
            const auto& in = g_.inputs[ii];
            for (std::size_t s = 0; s < in.size(); ++s) {
                const auto c = static_cast<std::size_t>(in[s]);
                const Local& L = local_[ii][s];
                if (!act_[c] || L.none()) continue;
                Form& ac = form(adj_, c);
                if (L.scalar) {
                    if (!set[c])
                        DECLIB_PETSC(VecAXPBY(ac.global_vec(), L.c, 0, ai.global_vec()));
                    else
                        ac.axpy(L.c, ai);
                } else if (!set[c]) {
                    L.op->apply_transpose(ai, ac);
                } else {
                    Form& sc = form(scratch_, c);
                    L.op->apply_transpose(ai, sc);
                    ac.axpy(1, sc);
                }
                set[c] = true;
            }
        }
        for (std::size_t j = 0; j < z.size(); ++j) {
            if (!z[j]) continue;
            const auto a = static_cast<std::size_t>(g_.arg_node[j]);
            if (set[a])
                DECLIB_PETSC(VecCopy(adj_[a]->global_vec(), z[j]->global_vec()));
            else
                z[j]->fill(0);
        }
    }

    // z = (d out_0 / d x)^T w for every argument with z[j].
    void vjp(const Form& w, const std::vector<Form*>& z)
    {
        std::vector<const Form*> ww(g_.outs.size(), nullptr);
        ww[0] = &w;
        vjp(ww, z);
    }

    // d out_i / d x_j as an operator built from the algebra.
    [[nodiscard]] OpPtr symbolic(std::size_t oi, int j) const
    {
        const std::uint64_t bit = std::uint64_t(1) << j;
        std::vector<OpPtr> D(g_.nodes.size());
        std::vector<bool> ident(g_.nodes.size(), false);
        for (std::size_t i = 0; i < g_.nodes.size(); ++i) {
            if (!(act_[i] & bit)) continue;
            if (g_.nodes[i]->kind == NodeKind::Argument) {
                D[i] = identity(g_.nodes[i]->space);
                ident[i] = true;
                continue;
            }
            OpPtr acc;
            const auto& in = g_.inputs[i];
            for (std::size_t s = 0; s < in.size(); ++s) {
                const auto c = static_cast<std::size_t>(in[s]);
                const Local& L = local_[i][s];
                if (!D[c] || L.none()) continue;
                OpPtr term;
                if (L.scalar)
                    term = L.c == Scalar(1) ? D[c] : L.c * D[c];
                else
                    term = ident[c] ? L.op : L.op * D[c];
                acc = acc ? acc + term : term;
            }
            D[i] = acc;
        }
        const auto o = static_cast<std::size_t>(g_.outs[oi]);
        const OpPtr& d = D[o];
        return d ? d : std::make_shared<const Zero>(g_.domains[static_cast<std::size_t>(j)], g_.nodes[o]->space);
    }

private:
    Linearization rule(std::size_t i) const
    {
        if (kind_ == Linearization::Exact) return Linearization::Exact;
        const ExprNode& n = *g_.nodes[i];
        if (n.rule) return *n.rule;
        return g_.exact[i] ? Linearization::Exact : Linearization::Approximate;
    }

    Form& form(std::vector<std::unique_ptr<Form>>& pool, std::size_t i)
    {
        if (!pool[i]) pool[i] = std::make_unique<Form>(g_.nodes[i]->space->zeros());
        return *pool[i];
    }

    const Impl& g_;
    Linearization kind_;
    Workspace ws_;
    std::vector<std::uint64_t> act_;
    std::vector<std::vector<Local>> local_;
    std::vector<std::unique_ptr<Form>> tan_, adj_, scratch_;
};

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
    LinPoint(ComposedPtr g, std::vector<const Form*> x_, Linearization kind, std::vector<std::shared_ptr<void>> own)
        : G(std::move(g)), x(std::move(x_)), owned(std::move(own)), lin(G->impl(), kind)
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
    Linearizer lin;
    std::vector<PetscObjectState> seen;
    bool built = false;
    std::uint64_t revision = 0;
};

// Block (i, j) of a Jacobian: d output_i / d argument_j at a LinPoint.
class ComposedJacobian final : public LinearOperator {
public:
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
    Mat assemble(MatType type) const override { return op()->assemble(type); }
    Mat assemble_transpose(MatType type) const override { return op()->assemble_transpose(type); }
    std::string name() const override
    {
        return "D" + std::to_string(j_) + " " + P_->G->name() +
               (P_->G->num_outputs() > 1 ? "[" + std::to_string(i_) + "]" : std::string());
    }

protected:
    PetscObjectState cache_key() const override { return P_->key(); }

private:
    OpPtr op() const
    {
        P_->refresh();
        if (!sym_ || sym_revision_ != P_->revision) {
            sym_ = P_->lin.symbolic(i_, j_);
            sym_revision_ = P_->revision;
        }
        return sym_;
    }

    std::shared_ptr<LinPoint> P_;
    std::size_t i_;
    int j_;
    mutable OpPtr sym_;
    mutable std::uint64_t sym_revision_ = 0;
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
        if (!x.space().same_type_as(*domain()) || !y.space().same_type_as(*range()))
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
        if (!x.space().same_type_as(*domain()) || !y.space().same_type_as(*range()))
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
class LinearView final : public LinearOperator {
public:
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
    Mat assemble(MatType type) const override { return J_->assemble(type); }
    Mat assemble_transpose(MatType type) const override { return J_->assemble_transpose(type); }
    std::string name() const override { return G_->name(); }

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
    OpPtr approximate_jacobian(const Form& x) const override { return G_->jacobian(x, Linearization::Approximate); }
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
    ComposedPtr G_;
};

} // namespace

// ---------------------------------------------------------------- ComposedOperator

ComposedOperator::ComposedOperator(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

ComposedOperator::~ComposedOperator() = default;

ComposedPtr ComposedOperator::create(Expr output, std::vector<Expr> arguments, std::string name)
{
    return create(std::vector<Expr>{std::move(output)}, std::move(arguments), std::move(name));
}

ComposedPtr ComposedOperator::create(std::vector<Expr> outputs, std::vector<Expr> arguments, std::string name)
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
    for (const auto& o : outputs) g->outs.push_back(visit(o.node()));
    g->out = g->outs.front();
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
            g->exact[i] = (!dep(0) || la) && (!dep(1) || lb);
            if ((dep(0) && !la) || (dep(1) && !lb))
                poly[i].nonlinear = true;
            else
                poly[i] = product(P(0), P(1));
            break;
        }
        case NodeKind::Nonlinear:
            g->exact[i] = !dep(0) || n.nonlinear->has_exact_jacobian();
            if (dep(0))
                poly[i].nonlinear = true;
            else
                poly[i] = zero;
            break;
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
    g->ws = std::make_shared<Workspace>(*g);
    return ComposedPtr(new ComposedOperator(std::move(g)));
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

Structure ComposedOperator::structure() const noexcept { return impl_->structure; }

bool ComposedOperator::has_exact_jacobian() const noexcept { return impl_->all_exact; }

void ComposedOperator::apply(const std::vector<const Form*>& x, Form& y) const
{
    require_single_output("apply(x, y)");
    check_arguments(*impl_, x);
    if (!y.space().same_type_as(*range()))
        throw TypeError(name() + ": output is a " + to_string(y.type()) + ", expected a " + to_string(range()->type()));
    auto& ws = *static_cast<Workspace*>(impl_->ws.get());
    ws.evaluate(*impl_, x);
    DECLIB_PETSC(VecCopy(ws.val[static_cast<std::size_t>(impl_->out)]->global_vec(), y.global_vec()));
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
    Linearizer lin(*impl_, kind);
    lin.build(args);
    lin.jvp(0, v, y);
}

void ComposedOperator::apply_jacobian_transpose(const std::vector<const Form*>& x, const Form& w,
                                                const std::vector<Form*>& z, Linearization kind) const
{
    require_single_output("apply_jacobian_transpose(x, w, z)");
    check_arguments(*impl_, x);
    if (z.size() != x.size()) throw TypeError(name() + ": one output form per argument expected");
    Linearizer lin(*impl_, kind);
    lin.build(x);
    lin.vjp(w, z);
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
        DECLIB_PETSC(VecCopy(ws.val[static_cast<std::size_t>(impl_->outs[i])]->global_vec(), y[i].global_vec()));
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
    Linearizer lin(*impl_, kind);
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
    Linearizer lin(*impl_, kind);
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

} // namespace declib
