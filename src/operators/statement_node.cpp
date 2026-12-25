#include "operators/statement_node.hpp"

#include <utility>

#include "declib/core/error.hpp"
#include "operators/composed_impl.hpp"
#include "operators/node_helpers.hpp"

namespace declib::detail {

// The derivative of a StatementNode in input s at the forms x (by reference).
class StatementDerivative final : public LinearOperator {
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
        run(OwnStatements::Part::Adjoint, w, z);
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
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return "d(" + node_->name() + ")"; }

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
    using Part = OwnStatements::Part;
    auto& own = tangents_[s];
    if (!own) own = std::make_unique<OwnStatements>();
    std::vector<const Form*> at = x;
    at.push_back(&v);
    at.push_back(&u);
    if (transpose && !reads_data(t)) y.clear_data();
    own->run([this, s] { return derivative_node(own_node(*this), s, Linearization::Exact, false); },
             transpose ? Part::Adjoint : Part::Tangent, t, Linearization::Exact, at, y);
}

void StatementNode::apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                            const Form& u, Form& y) const
{
    if (NaryOperator::has_second_derivative(s, t) || !twice_differentiable())
        NaryOperator::apply_second_derivative(s, t, x, v, u, y);
    else second(s, t, x, v, u, y, false);
}

void StatementNode::apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x,
                                                      const Form& v, const Form& w, Form& z) const
{
    if (NaryOperator::has_second_derivative(s, t) || !twice_differentiable())
        NaryOperator::apply_second_derivative_transpose(s, t, x, v, w, z);
    else second(s, t, x, v, w, z, true);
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
};

} // namespace

OpPtr graph_argument(ComposedPtr G, int s, std::vector<const Form*> point, bool derivative, std::string name,
                     Linearization rule)
{
    return std::make_shared<const GraphArgument>(std::move(G), s, std::move(point), derivative, std::move(name), rule);
}

} // namespace declib::detail
