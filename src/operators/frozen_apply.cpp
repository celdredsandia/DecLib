// frozen_apply(): a linear operator with coefficients it holds by reference, as a node of an expression graph.

#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/velocity_gradient.hpp"
#include "operators/frozen_extrusion.hpp"
#include "operators/node_helpers.hpp"
#include "ir/builder.hpp"

namespace declib {

namespace {

class FrozenApply final : public NaryOperator {
public:
    FrozenApply(OpPtr T, std::shared_ptr<detail::HeldForms> c, std::vector<SpacePtr> inputs, std::string name)
        : T_(std::move(T)), c_(std::move(c)), inputs_(std::move(inputs)), name_(std::move(name))
    {
    }
    int num_inputs() const noexcept override { return static_cast<int>(inputs_.size()); }
    const SpacePtr& input(int s) const override { return inputs_.at(static_cast<std::size_t>(s)); }
    const SpacePtr& range() const noexcept override { return T_->range(); }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        c_->refresh(x);
        T_->apply(*x.back(), y);
    }
    bool is_linear_in(int s) const noexcept override { return s == num_inputs() - 1; }
    bool has_exact_derivative(int s) const noexcept override { return s == num_inputs() - 1; }
    bool has_approximate_derivative(int s) const noexcept override { return s == num_inputs() - 1; }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override
    {
        if (s != num_inputs() - 1)
            throw TypeError(name_ + ": the coefficients of a frozen_apply node have no derivative");
        // T at the coefficients of the point x; its cache key follows them.
        const std::vector<const Form*> coefficients(x.begin(), x.end() - 1);
        return std::make_shared<const detail::HeldAtPoint>(T_, c_, coefficients, coefficients);
    }
    std::string name() const override { return name_; }

private:
    OpPtr T_;
    std::shared_ptr<detail::HeldForms> c_;
    std::vector<SpacePtr> inputs_;
    std::string name_;
};

} // namespace

namespace detail {

bool reads_no_forms(const LinearOperator& A)
{
    return dynamic_cast<const FixedLinear*>(&A) || dynamic_cast<const ExteriorDerivative*>(&A) ||
           dynamic_cast<const CovariantExteriorDerivative*>(&A) || dynamic_cast<const VelocityGradient*>(&A);
}

namespace {

struct LeafState {
    int depth = 0;
    std::deque<std::pair<const Form*, Expr>> parameters;
};

LeafState& leaf_state()
{
    thread_local LeafState s;
    return s;
}

} // namespace

LeafScope::LeafScope() { ++leaf_state().depth; }

LeafScope::~LeafScope()
{
    LeafState& s = leaf_state();
    if (--s.depth == 0) s.parameters.clear();
}

bool leaf_mode() noexcept { return leaf_state().depth > 0; }

const Expr* leaf_parameter(const Form* f)
{
    LeafState& s = leaf_state();
    if (!f || s.depth == 0) return nullptr;
    for (const auto& [form, e] : s.parameters)
        if (form == f) return &e;
    s.parameters.emplace_back(f, Expr::parameter(*f));
    return &s.parameters.back().second;
}

std::optional<Expr> lower_operator(const OpPtr& A, const Lowerable::Coefficients& c, const Expr& x)
{
    if (!A || !x) return std::nullopt;
    if (OpPtr f = A->forwarded()) return lower_operator(f, c, x);
    if (const auto* L = dynamic_cast<const Lowerable*>(A.get())) {
        auto r = L->lower(c, x);
        if (r || !leaf_mode()) return r;
        return (*A)(x);
    }
    if (reads_no_forms(*A) || leaf_mode()) return (*A)(x);
    return std::nullopt;
}

std::optional<Expr> lower_operator_transpose(const OpPtr& A, const Lowerable::Coefficients& c, const Expr& y)
{
    if (!A || !y) return std::nullopt;
    if (OpPtr f = A->forwarded()) return lower_operator_transpose(f, c, y);
    if (const auto* L = dynamic_cast<const Lowerable*>(A.get())) {
        auto r = L->lower_transpose(c, y);
        if (r || !leaf_mode()) return r;
        return (*transpose(A))(y);
    }
    if (reads_no_forms(*A) || leaf_mode()) return (*transpose(A))(y);
    return std::nullopt;
}

bool lower_lowerable(const LinearOperator& A, const Lowerable& L, ir::NodeBuilder& b, bool transpose)
{
    const Expr x = Expr::argument(transpose ? A.range() : A.domain(), "x");
    std::optional<Expr> e;
    {
        const LeafScope leaves;
        try {
            e = transpose ? L.lower_transpose({}, x) : L.lower({}, x);
        } catch (const TypeError&) {
            return false;
        }
    }
    if (!e) return false;
    const ComposedPtr G = ComposedOperator::create(*e, {x}, A.name());
    std::string why;
    return ir::lower_subgraph(b, *G, &why) || b.refuse(why);
}

} // namespace detail

Expr frozen_apply(OpPtr T, const std::vector<std::pair<Form*, Expr>>& coefficients, const Expr& w, std::string name)
{
    if (!T) throw Error("frozen_apply: null operator");
    // Operators that are partial evaluations of a differentiable node become that node of the coefficients
    // (the checks below then come from the node).
    {
        bool fits = w && w.space()->same_type_as(*T->domain());
        for (const auto& [form, e] : coefficients) fits = fits && form && e && e.space()->same_type_as(form->space());
        // Operators that read no forms stay frozen nodes of themselves at the top (named, as before).
        OpPtr inner = T;
        while (OpPtr f = inner->forwarded()) inner = f;
        if (fits && dynamic_cast<const detail::Lowerable*>(inner.get()))
            if (auto lowered = detail::lower_operator(inner, coefficients, w)) return *lowered;
    }
    if (name.empty()) name = "frozen " + T->name();
    auto c = std::make_shared<detail::HeldForms>();
    std::vector<SpacePtr> spaces;
    std::vector<Expr> inputs;
    for (const auto& [form, e] : coefficients) {
        if (!form) throw Error("frozen_apply: null coefficient form");
        c->forms.push_back(form);
        spaces.push_back(form->space_ptr());
        inputs.push_back(e);
    }
    spaces.push_back(T->domain());
    inputs.push_back(w);
    const auto node = std::make_shared<const FrozenApply>(std::move(T), std::move(c), std::move(spaces), std::move(name));
    return (*node)(inputs);
}

} // namespace declib
