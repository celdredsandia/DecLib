// frozen_apply(): a linear operator with coefficients it holds by reference, as a node of an expression graph.

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <petscvec.h>

#include "declib/core/error.hpp"
#include "declib/operators/composed.hpp"
#include "detail/petsc.hpp"

namespace declib {

namespace {

// What was last copied into a held form: the input's Vec and state, and the form's state after the copy (so a
// form written by anyone else is copied again). Shared by every node on that form, so an operator and its
// pairing adjoint on the same forms copy once per evaluation, and operators that cache work on the state of
// their forms (reconstruction weights) keep it.
struct Copied {
    Vec from = nullptr;
    PetscObjectState from_state = 0, to_state = 0;
};

std::unordered_map<const Form*, Copied>& copies()
{
    static std::unordered_map<const Form*, Copied> map;
    return map;
}

// The coefficient forms of T, shared by the node and its derivatives.
struct Coefficients {
    std::vector<Form*> forms;

    // Copy the inputs into the forms, skipping those that already hold them.
    void refresh(const std::vector<const Form*>& x) const
    {
        for (std::size_t i = 0; i < forms.size(); ++i) {
            Vec v = x[i]->global_vec();
            if (v == forms[i]->global_vec()) continue;
            const PetscObjectState s = x[i]->state();
            Copied& c = copies()[forms[i]];
            if (c.from == v && c.from_state == s && c.to_state == forms[i]->state()) continue;
            DECLIB_PETSC(VecCopy(v, forms[i]->global_vec()));
            c = {v, s, forms[i]->state()};
        }
    }
};

// T at the coefficients of the point x (held by reference): the derivative of the node in w.
class AtPoint final : public LinearOperator {
public:
    AtPoint(OpPtr T, std::shared_ptr<Coefficients> c, const std::vector<const Form*>& x)
        : T_(std::move(T)), c_(std::move(c)), x_(x)
    {
    }
    const SpacePtr& domain() const noexcept override { return T_->domain(); }
    const SpacePtr& range() const noexcept override { return T_->range(); }
    void apply(const Form& w, Form& y) const override
    {
        c_->refresh(x_);
        T_->apply(w, y);
    }
    void apply_transpose(const Form& y, Form& w) const override
    {
        c_->refresh(x_);
        T_->apply_transpose(y, w);
    }
    Mat assemble(MatType type) const override
    {
        c_->refresh(x_);
        return T_->assemble(type);
    }
    Mat assemble_transpose(MatType type) const override
    {
        c_->refresh(x_);
        return T_->assemble_transpose(type);
    }
    PetscObjectState cache_key() const override
    {
        // Changes with the point's coefficients and with T's own.
        PetscObjectState k = T_->cache_key();
        for (std::size_t i = 0; i + 1 < x_.size(); ++i) k += x_[i]->state();
        return k;
    }
    std::string name() const override { return T_->name() + " (frozen coefficients)"; }

private:
    OpPtr T_;
    std::shared_ptr<Coefficients> c_;
    std::vector<const Form*> x_;
};

class FrozenApply final : public NaryOperator {
public:
    FrozenApply(OpPtr T, std::shared_ptr<Coefficients> c, std::vector<SpacePtr> inputs, std::string name)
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
        return std::make_shared<const AtPoint>(T_, c_, x);
    }
    std::string name() const override { return name_; }

private:
    OpPtr T_;
    std::shared_ptr<Coefficients> c_;
    std::vector<SpacePtr> inputs_;
    std::string name_;
};

} // namespace

Expr frozen_apply(OpPtr T, const std::vector<std::pair<Form*, Expr>>& coefficients, const Expr& w, std::string name)
{
    if (!T) throw Error("frozen_apply: null operator");
    if (name.empty()) name = "frozen " + T->name();
    auto c = std::make_shared<Coefficients>();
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
