#include "operators/statement_node.hpp"

#include <functional>
#include <map>
#include <optional>
#include <utility>

#include "declib/core/error.hpp"
#include "forms/boundary_space_data.hpp"
#include "ir/builder.hpp"
#include "operators/composed_impl.hpp"
#include "operators/exterior_channel.hpp"
#include "operators/node_helpers.hpp"

namespace declib::detail {

namespace {

// e with the arguments `from` (their nodes) replaced by the expressions `to`.
Expr with_arguments(const Expr& e, const std::vector<Expr>& from, const std::vector<Expr>& to)
{
    std::map<const ExprNode*, std::shared_ptr<const ExprNode>> done;
    for (std::size_t q = 0; q < from.size(); ++q) done[from[q].node().get()] = to[q].node();
    const std::function<std::shared_ptr<const ExprNode>(const std::shared_ptr<const ExprNode>&)> copy =
        [&](const std::shared_ptr<const ExprNode>& n) {
            if (const auto it = done.find(n.get()); it != done.end()) return it->second;
            std::shared_ptr<const ExprNode> r = n;
            std::vector<std::shared_ptr<const ExprNode>> in;
            for (const auto& i : n->inputs) in.push_back(copy(i));
            if (in != n->inputs) {
                auto m = std::make_shared<ExprNode>(*n);
                m->inputs = std::move(in);
                r = std::move(m);
            }
            return done[n.get()] = r;
        };
    return Expr(copy(e.node()));
}

} // namespace

// x -> D_s G(point) x, or with `derivative` false x -> G(point with x in argument s): it reads the forms of the
// point as they change.
ComposedPtr argument_graph(const ComposedOperator& G, std::size_t i, int s, const std::vector<const Form*>& point,
                           bool derivative, Linearization rule, const std::string& name)
{
    std::vector<Expr> to;
    const Expr x = Expr::argument(G.domain(s), "x");
    for (int q = 0; q < static_cast<int>(point.size()); ++q)
        to.push_back(q == s && !derivative ? x : Expr::parameter(*point[static_cast<std::size_t>(q)]));
    const auto& impl = G.impl();
    Expr e = impl.out_exprs.at(i);
    if (derivative) e = tangent(e, {{impl.arg_exprs[static_cast<std::size_t>(s)], x}}, rule);
    return ComposedOperator::create(with_arguments(e, impl.arg_exprs, to), {x}, name);
}

// The derivative of a StatementNode in input s at the forms x (by reference).
class StatementDerivative final : public LinearOperator, public InjectsData {
public:
    StatementDerivative(std::shared_ptr<const StatementNode> node, int s, std::vector<const Form*> x)
        : node_(std::move(node)), s_(s), x_(std::move(x)),
          rule_(node_->has_exact_derivative(s) ? Linearization::Exact : Linearization::Piecewise)
    {
    }
    const SpacePtr& domain() const noexcept override { return node_->input(s_); }
    const SpacePtr& range() const noexcept override { return node_->range(); }
    void apply(const Form& v, Form& y) const override
    {
        check_args(v, y);
        run(OwnStatements::Part::Tangent, v, y);
    }
    void apply_transpose(const Form& w, Form& z) const override
    {
        check_args(z, w);
        if (!node_->reads_data(s_)) z.clear_data();
        if (node_->writes_data()) run(OwnStatements::Part::Adjoint, written_data_form(w), z);
        else run(OwnStatements::Part::Adjoint, w, z);
    }
    Mat assemble(MatType type) const override
    {
        const auto node = [this] { return own_node(*node_); };
        std::string why;
        // Without one (a derivative through a reduction is dense), the generic probe of the action.
        if (!node_->own_.has_matrix(node, s_, rule_, why)) return LinearOperator::assemble(type);
        return node_->own_.assemble(node, s_, rule_, x_, type);
    }
    bool reads_boundary_data() const noexcept override { return node_->reads_data(s_); }
    bool writes_boundary_data() const noexcept override { return node_->writes_data(); }
    bool injects_data() const override { return node_->injects_data(s_); }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return "d(" + node_->name() + ")"; }
    // In a graph: the derivative of the node with the forms of the point as parameters.
    bool lower(ir::NodeBuilder& b) const override
    {
        if (!at_) {
            std::vector<Expr> args;
            for (int q = 0; q < node_->num_inputs(); ++q)
                args.push_back(Expr::argument(node_->input(q), "x" + std::to_string(q)));
            std::vector<const Form*> x = x_;
            for (std::size_t q = 0; q < x.size(); ++q)
                if (!x[q]) {
                    zeros_.push_back(std::make_unique<Form>(node_->input(static_cast<int>(q))->zeros()));
                    x[q] = zeros_.back().get();
                }
            at_ = argument_graph(*ComposedOperator::create((*node_)(args), args), 0, s_, x, true, rule_, name());
        }
        std::string why;
        return b.inputs() == 1 && (ir::lower_subgraph(b, *at_, &why) || b.refuse(why));
    }

protected:
    PetscObjectState cache_key() const override
    {
        PetscObjectState k = 0;
        for (const Form* f : x_)
            if (f) k += f->state();
        return k;
    }

private:
    void run(OwnStatements::Part part, const Form& v, Form& y) const
    {
        std::vector<const Form*> x = x_;
        x.push_back(&v);
        node_->own_.run([this] { return own_node(*node_); }, part, s_, rule_, x, y);
    }

    std::shared_ptr<const StatementNode> node_;
    int s_;
    std::vector<const Form*> x_;
    Linearization rule_;
    mutable ComposedPtr at_; // the derivative as a graph, for lower()
    mutable std::vector<std::unique_ptr<Form>> zeros_;
};

StatementNode::StatementNode(std::vector<Input> inputs, SpacePtr range, std::string name)
    : inputs_(std::move(inputs)), range_(std::move(range)), name_(std::move(name))
{
}

void StatementNode::apply(const std::vector<const Form*>& x, Form& y) const
{
    own_.run([this] { return own_node(*this); }, OwnStatements::Part::Value, 0, Linearization::Exact, x, y);
}

OpPtr StatementNode::derivative(int s, const std::vector<const Form*>& x) const
{
    const Input& v = in(s);
    if (!v.read || v.flat) return std::make_shared<const ZeroMap>(v.space, range_);
    return std::make_shared<const StatementDerivative>(
        std::static_pointer_cast<const StatementNode>(shared_from_this()), s, x);
}

bool StatementNode::has_second_derivative(int s, int t) const noexcept
{
    return twice_differentiable() || NaryOperator::has_second_derivative(s, t);
}

void StatementNode::second(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u, Form& y,
                           bool transpose) const
{
    const auto zero = [this](int q) { return !in(q).read || in(q).flat; };
    if (zero(s) || zero(t)) {
        y.fill(0);
        y.clear_data();
        return;
    }
    using Part = OwnStatements::Part;
    const auto rule = has_exact_derivative(s) && has_exact_derivative(t) ? Linearization::Exact : Linearization::Piecewise;
    auto& own = tangents_[s];
    if (!own) own = std::make_unique<OwnStatements>();
    std::vector<const Form*> at = x;
    at.push_back(&v);
    std::optional<Form> written;
    if (transpose && writes_data()) written.emplace(written_data_form(u));
    at.push_back(written ? &*written : &u);
    if (transpose && !reads_data(t)) y.clear_data();
    own->run([this, s, rule] { return derivative_node(own_node(*this), s, rule, false); },
             transpose ? Part::Adjoint : Part::Tangent, t, rule, at, y);
}

void StatementNode::apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                            const Form& u, Form& y) const
{
    if (NaryOperator::has_second_derivative(s, t) || !twice_differentiable()) {
        NaryOperator::apply_second_derivative(s, t, x, v, u, y);
        if (is_affine()) y.clear_data();
    } else
        second(s, t, x, v, u, y, false);
}

void StatementNode::apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x,
                                                      const Form& v, const Form& w, Form& z) const
{
    if (NaryOperator::has_second_derivative(s, t) || !twice_differentiable()) {
        NaryOperator::apply_second_derivative_transpose(s, t, x, v, w, z);
        if (is_affine()) z.clear_data();
    } else
        second(s, t, x, v, w, z, true);
}

namespace {

class GraphArgument final : public LinearOperator {
public:
    GraphArgument(ComposedPtr G, int s, std::vector<const Form*> point, bool derivative, std::string name,
                  Linearization rule)
        : G_(std::move(G)), s_(s), point_(std::move(point)), derivative_(derivative), rule_(rule),
          name_(std::move(name)), given_(point_)
    {
        for (std::size_t q = 0; q < point_.size(); ++q)
            if (!point_[q]) {
                zeros_.push_back(std::make_unique<Form>(G_->domain(static_cast<int>(q))->zeros()));
                point_[q] = zeros_.back().get();
            }
        J_ = G_->jacobian(point_, s_, rule_);
    }
    const SpacePtr& domain() const noexcept override { return G_->domain(s_); }
    const SpacePtr& range() const noexcept override { return G_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        if (derivative_) {
            J_->apply(x, y);
            return;
        }
        std::vector<const Form*> at = point_;
        at[static_cast<std::size_t>(s_)] = &x;
        G_->apply(at, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        J_->apply_transpose(y, x);
    }
    Mat assemble(MatType type) const override
    {
        try {
            return J_->assemble(type);
        } catch (const TypeError&) {
            // A node that is a solve (a star that inverts a sparse one) has no matrix: the generic probe of the
            // action.
            return LinearOperator::assemble(type);
        }
    }
    bool reads_boundary_data() const noexcept override { return J_->reads_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return J_->reads_exterior_values(); }
    bool has_data_transpose() const noexcept override { return J_->has_data_transpose(); }
    std::string name() const override { return name_; }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (!at_) at_ = argument_graph(*G_, 0, s_, point_, derivative_, rule_, name_);
        std::string why;
        return b.inputs() == 1 && (ir::lower_subgraph(b, *at_, &why) || b.refuse(why));
    }

protected:
    PetscObjectState cache_key() const override
    {
        PetscObjectState k = 0;
        for (const Form* f : given_)
            if (f) k += f->state();
        return k;
    }

private:
    ComposedPtr G_;
    int s_;
    std::vector<const Form*> point_;
    bool derivative_;
    Linearization rule_;
    std::string name_;
    std::vector<const Form*> given_;
    std::vector<std::unique_ptr<Form>> zeros_;
    OpPtr J_;
    mutable ComposedPtr at_; // the map as a graph, for lower()
};

} // namespace

OpPtr graph_argument(ComposedPtr G, int s, std::vector<const Form*> point, bool derivative, std::string name,
                     Linearization rule)
{
    return std::make_shared<const GraphArgument>(std::move(G), s, std::move(point), derivative, std::move(name), rule);
}

} // namespace declib::detail
