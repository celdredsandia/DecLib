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
#include "operators/frozen_extrusion.hpp"

namespace declib {

namespace {

// What was last copied into a held form: the input Vec's PETSc id and state, and the form's state after the
// copy (so a form written by anyone else is copied again). Shared by every node on that form, so an operator
// and its pairing adjoint on the same forms copy once per evaluation, and operators that cache work on the
// state of their forms (reconstruction weights) keep it. The id and not the Vec's address: a solver hands
// the graph fresh views of its work vectors, and a new view can sit at a freed one's address with the same
// state.
struct Copied {
    PetscObjectId from = 0;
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

    // Copy the inputs into the forms, skipping those that already hold them. The ranks decide together:
    // states are rank-local, and a form copied on one rank only would exchange its ghosts on that rank
    // alone at its next read.
    void refresh(const std::vector<const Form*>& x) const
    {
        if (forms.empty()) return;
        std::vector<int> stale(forms.size(), 0);
        std::vector<PetscObjectId> ids(forms.size(), 0);
        for (std::size_t i = 0; i < forms.size(); ++i) {
            Vec v = x[i]->global_vec();
            if (v == forms[i]->global_vec()) continue;
            DECLIB_PETSC(PetscObjectGetId(reinterpret_cast<PetscObject>(v), &ids[i]));
            const Copied& c = copies()[forms[i]];
            stale[i] = !(c.from == ids[i] && c.from_state == x[i]->state() && c.to_state == forms[i]->state());
        }
        DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, stale.data(), static_cast<int>(stale.size()), MPI_INT, MPI_LOR,
                                 PetscObjectComm(reinterpret_cast<PetscObject>(forms[0]->global_vec()))));
        for (std::size_t i = 0; i < forms.size(); ++i) {
            if (!stale[i]) continue;
            DECLIB_PETSC(VecCopy(x[i]->global_vec(), forms[i]->global_vec()));
            copies()[forms[i]] = {ids[i], x[i]->state(), forms[i]->state()};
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
    // Operators that are partial evaluations of a differentiable node become that node of the coefficients
    // (the checks below then come from the node).
    if (const auto* L = dynamic_cast<const detail::Lowerable*>(T.get())) {
        bool fits = w && w.space()->same_type_as(*T->domain());
        for (const auto& [form, e] : coefficients) fits = fits && form && e && e.space()->same_type_as(form->space());
        if (fits)
            if (auto lowered = L->lower(coefficients, w)) return *lowered;
    }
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
