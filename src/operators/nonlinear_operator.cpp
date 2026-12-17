#include "declib/operators/nonlinear_operator.hpp"

#include <utility>

#include "declib/core/error.hpp"
#include "declib/operators/composed.hpp"
#include "detail/petsc.hpp"

namespace declib {

namespace {

// The defaults of the form and multi-form methods call each other; an
// operator that overrides neither would recurse. Each default marks the
// operator while it runs and fails when it is entered again.
thread_local const void* active_space = nullptr;
thread_local const void* active_apply = nullptr;
thread_local const void* active_jacobian = nullptr;
thread_local const void* active_piecewise = nullptr;
thread_local const void* active_second = nullptr;
thread_local const void* active_second_transpose = nullptr;

bool linear_structure(Structure s)
{
    return s == Structure::Linear || s == Structure::Affine || s == Structure::Constant;
}

class Reentry {
public:
    Reentry(const void*& slot, const NonlinearOperator* op, const char* what) : slot_(slot), prev_(slot)
    {
        if (slot == op)
            throw Error("NonlinearOperator " + op->name() + ": override " + what +
                        " for forms or for multi-forms");
        slot_ = op;
    }
    ~Reentry() { slot_ = prev_; }
    Reentry(const Reentry&) = delete;
    Reentry& operator=(const Reentry&) = delete;

private:
    const void*& slot_;
    const void* prev_;
};

const SpacePtr& no_space()
{
    static const SpacePtr none;
    return none;
}

void require_one(const NonlinearOperator& op, const MultiSpacePtr& W, const char* what)
{
    if (W->size() != 1)
        throw TypeError(std::string("NonlinearOperator::") + what + ": " + op.name() + " acts on " +
                        std::to_string(W->size()) + " forms; pass multi-forms");
}

MultiForm view(const MultiSpacePtr& W, const Form& x) { return MultiForm::view_of(W, x.global_vec()); }

// An operator given by functions on multi-forms.
class MultiFunctionOperator final : public NonlinearOperator {
public:
    MultiFunctionOperator(MultiSpacePtr domains, MultiSpacePtr ranges, MultiFormFunction apply,
                          MultiFormJacobian jacobian, MultiFormJacobian approximate, Structure structure,
                          std::string name)
        : D_(std::move(domains)), R_(std::move(ranges)), apply_(std::move(apply)), jac_(std::move(jacobian)),
          approx_(std::move(approximate)), structure_(structure), name_(std::move(name))
    {
    }
    const MultiSpacePtr& domains() const override { return D_; }
    const MultiSpacePtr& ranges() const override { return R_; }
    void apply(const MultiForm& x, MultiForm& y) const override { apply_(x, y); }
    void apply(const Form& x, Form& y) const override
    {
        require_one(*this, D_, "apply");
        MultiForm yv = view(R_, y);
        apply_(view(D_, x), yv);
    }
    MultiOpPtr jacobian(const MultiForm& x) const override
    {
        if (jac_) return checked(jac_(x));
        if (approx_) return checked(approx_(x));
        throw TypeError("NonlinearOperator::jacobian: " + name_ + " has no linearization");
    }
    MultiOpPtr approximate_jacobian(const MultiForm& x) const override
    {
        if (approx_) return checked(approx_(x));
        return jacobian(x);
    }
    OpPtr jacobian(const Form& x) const override
    {
        require_one(*this, D_, "jacobian");
        auto v = std::make_shared<MultiForm>(view(D_, x));
        return single_block(v, jacobian(*v));
    }
    OpPtr approximate_jacobian(const Form& x) const override
    {
        require_one(*this, D_, "approximate_jacobian");
        auto v = std::make_shared<MultiForm>(view(D_, x));
        return single_block(v, approximate_jacobian(*v));
    }
    bool has_exact_jacobian() const noexcept override { return static_cast<bool>(jac_); }
    bool has_approximate_jacobian() const noexcept override { return jac_ || approx_; }
    Structure structure() const noexcept override { return structure_; }
    std::string name() const override { return name_; }

private:
    MultiOpPtr checked(MultiOpPtr J) const
    {
        if (!J || !J->domains()->same_type_as(*D_) || !J->ranges()->same_type_as(*R_))
            throw TypeError("NonlinearOperator: a linearization of " + name_ + " does not map its domain to its range");
        return J;
    }
    MultiSpacePtr D_, R_;
    MultiFormFunction apply_;
    MultiFormJacobian jac_, approx_;
    Structure structure_;
    std::string name_;
};

// An operator given by functions on forms.
class FormFunctionOperator final : public NonlinearOperator {
public:
    FormFunctionOperator(SpacePtr domain, SpacePtr range, FormFunction apply, FormJacobian jacobian,
                         FormJacobian approximate, Structure structure, std::string name)
        : D_(std::move(domain)), R_(std::move(range)), apply_(std::move(apply)), jac_(std::move(jacobian)),
          approx_(std::move(approximate)), structure_(structure), name_(std::move(name))
    {
    }
    const SpacePtr& domain() const override { return D_; }
    const SpacePtr& range() const override { return R_; }
    void apply(const Form& x, Form& y) const override { apply_(x, y); }
    using NonlinearOperator::apply;
    OpPtr jacobian(const Form& x) const override
    {
        if (jac_) return checked(jac_(x));
        if (approx_) return checked(approx_(x));
        throw TypeError("NonlinearOperator::jacobian: " + name_ + " has no linearization");
    }
    using NonlinearOperator::jacobian;
    OpPtr approximate_jacobian(const Form& x) const override
    {
        if (approx_) return checked(approx_(x));
        return jacobian(x);
    }
    using NonlinearOperator::approximate_jacobian;
    bool has_exact_jacobian() const noexcept override { return static_cast<bool>(jac_); }
    bool has_approximate_jacobian() const noexcept override { return jac_ || approx_; }
    Structure structure() const noexcept override { return structure_; }
    std::string name() const override { return name_; }

private:
    OpPtr checked(OpPtr J) const
    {
        if (!J || !J->domain()->same_type_as(*D_) || !J->range()->same_type_as(*R_))
            throw TypeError("NonlinearOperator: a linearization of " + name_ + " does not map its domain to its range");
        return J;
    }
    SpacePtr D_, R_;
    FormFunction apply_;
    FormJacobian jac_, approx_;
    Structure structure_;
    std::string name_;
};

// A composed operator on the multi-forms of its arguments and outputs.
class ComposedAdapter final : public NonlinearOperator {
public:
    explicit ComposedAdapter(ComposedPtr G) : G_(std::move(G)) {}
    const MultiSpacePtr& domains() const override { return G_->domains(); }
    const MultiSpacePtr& ranges() const override { return G_->ranges(); }
    void apply(const MultiForm& x, MultiForm& y) const override { G_->apply(x, y); }
    void apply(const Form& x, Form& y) const override
    {
        require_one(*this, domains(), "apply");
        G_->apply(x, y);
    }
    MultiOpPtr jacobian(const MultiForm& x) const override { return G_->jacobian(x, Linearization::Exact); }
    MultiOpPtr approximate_jacobian(const MultiForm& x) const override
    {
        return G_->jacobian(x, Linearization::Approximate);
    }
    OpPtr jacobian(const Form& x) const override
    {
        require_one(*this, domains(), "jacobian");
        return G_->jacobian(x, Linearization::Exact);
    }
    OpPtr approximate_jacobian(const Form& x) const override
    {
        require_one(*this, domains(), "approximate_jacobian");
        return G_->jacobian(x, Linearization::Approximate);
    }
    MultiOpPtr piecewise_jacobian(const MultiForm& x) const override
    {
        return G_->jacobian(x, Linearization::Piecewise);
    }
    OpPtr piecewise_jacobian(const Form& x) const override
    {
        require_one(*this, domains(), "piecewise_jacobian");
        return G_->jacobian(x, Linearization::Piecewise);
    }
    bool has_exact_jacobian() const noexcept override { return G_->has_exact_jacobian(); }
    bool has_dense_jacobian() const noexcept override { return G_->has_dense_jacobian(); }
    bool has_piecewise_jacobian() const noexcept override
    {
        const DerivativeQuality q = G_->derivative_quality(1);
        return q == DerivativeQuality::Exact || q == DerivativeQuality::Piecewise;
    }
    DerivativeQuality differentiability(int order) const noexcept override
    {
        return order <= 0 ? DerivativeQuality::Exact : G_->derivative_quality(order);
    }
    Structure structure() const noexcept override { return G_->structure(); }
    bool has_second_derivative() const noexcept override
    {
        const DerivativeQuality q = G_->derivative_quality(2);
        return q == DerivativeQuality::Exact || q == DerivativeQuality::Piecewise;
    }
    void apply_second_derivative(const MultiForm& x, const MultiForm& v1, const MultiForm& v2,
                                 MultiForm& y) const override
    {
        G_->apply_second_derivative(x, v1, v2, y, second_kind());
    }
    void apply_second_derivative_transpose(const MultiForm& x, const MultiForm& v, const MultiForm& w,
                                           MultiForm& z) const override
    {
        G_->apply_second_derivative_transpose(x, v, w, z, second_kind());
    }
    using NonlinearOperator::apply_second_derivative;
    using NonlinearOperator::apply_second_derivative_transpose;
    void apply_jacobian(const MultiForm& x, const MultiForm& v, MultiForm& y) const override
    {
        G_->apply_jacobian(x, v, y);
    }
    void apply_jacobian_transpose(const MultiForm& x, const MultiForm& w, MultiForm& z) const override
    {
        G_->apply_jacobian_transpose(x, w, z);
    }
    using NonlinearOperator::apply_jacobian;
    using NonlinearOperator::apply_jacobian_transpose;
    std::string name() const override { return G_->name(); }

private:
    Linearization second_kind() const
    {
        return G_->derivative_quality(2) == DerivativeQuality::Exact ? Linearization::Exact : Linearization::Piecewise;
    }
    ComposedPtr G_;
};

} // namespace

// ---------------------------------------------------------------- spaces

const SpacePtr& NonlinearOperator::domain() const
{
    Reentry guard(active_space, this, "domain()");
    const auto& D = domains();
    return D->size() == 1 ? D->component(0) : no_space();
}

const SpacePtr& NonlinearOperator::range() const
{
    Reentry guard(active_space, this, "range()");
    const auto& R = ranges();
    return R->size() == 1 ? R->component(0) : no_space();
}

const MultiSpacePtr& NonlinearOperator::domains() const
{
    if (!domains_) {
        Reentry guard(active_space, this, "domains()");
        domains_ = MultiFormSpace::create({domain()});
    }
    return domains_;
}

const MultiSpacePtr& NonlinearOperator::ranges() const
{
    if (!ranges_) {
        Reentry guard(active_space, this, "ranges()");
        ranges_ = MultiFormSpace::create({range()});
    }
    return ranges_;
}

// ---------------------------------------------------------------- action

void NonlinearOperator::apply(const Form& x, Form& y) const
{
    Reentry guard(active_apply, this, "apply()");
    const auto& D = domains();
    require_one(*this, D, "apply");
    MultiForm yv = view(ranges(), y);
    apply(view(D, x), yv);
}

void NonlinearOperator::apply(const MultiForm& x, MultiForm& y) const
{
    Reentry guard(active_apply, this, "apply()");
    require_one(*this, domains(), "apply");
    apply(x[0], y[0]);
}

Form NonlinearOperator::operator()(const Form& x) const
{
    Form y = range()->zeros();
    apply(x, y);
    return y;
}

MultiForm NonlinearOperator::operator()(const MultiForm& x) const
{
    MultiForm y(ranges());
    apply(x, y);
    return y;
}

// ---------------------------------------------------------------- linearizations

OpPtr NonlinearOperator::single_block(std::shared_ptr<MultiForm> view, MultiOpPtr J)
{
    if (!J || J->rows() != 1 || J->cols() != 1 || !J->block(0, 0))
        throw TypeError("NonlinearOperator: the linearization of a one-component operator is not one block");
    struct Holder {
        std::shared_ptr<MultiForm> view;
        MultiOpPtr J;
    };
    auto h = std::make_shared<Holder>(Holder{std::move(view), std::move(J)});
    const LinearOperator* block = h->J->block(0, 0).get();
    // The block, owning the point it holds by reference.
    return OpPtr(std::shared_ptr<const Holder>(h), block);
}

OpPtr NonlinearOperator::jacobian(const Form& x) const
{
    Reentry guard(active_jacobian, this, "jacobian()");
    const auto& D = domains();
    require_one(*this, D, "jacobian");
    auto v = std::make_shared<MultiForm>(view(D, x));
    return single_block(v, jacobian(*v));
}

MultiOpPtr NonlinearOperator::jacobian(const MultiForm& x) const
{
    Reentry guard(active_jacobian, this, "jacobian()");
    require_one(*this, domains(), "jacobian");
    return MultiOperator::create({{jacobian(x[0])}}, domains(), ranges());
}

OpPtr NonlinearOperator::approximate_jacobian(const Form& x) const { return jacobian(x); }

MultiOpPtr NonlinearOperator::approximate_jacobian(const MultiForm& x) const
{
    require_one(*this, domains(), "approximate_jacobian");
    return MultiOperator::create({{approximate_jacobian(x[0])}}, domains(), ranges());
}

OpPtr NonlinearOperator::piecewise_jacobian(const Form& x) const
{
    if (has_exact_jacobian()) return jacobian(x);
    if (!has_piecewise_jacobian())
        throw TypeError(name() + ": no exact Jacobian and no derivative of the active branch "
                                 "(Linearization::Piecewise); use approximate_jacobian()");
    Reentry guard(active_piecewise, this, "piecewise_jacobian()");
    const auto& D = domains();
    require_one(*this, D, "piecewise_jacobian");
    auto v = std::make_shared<MultiForm>(view(D, x));
    return single_block(v, piecewise_jacobian(*v));
}

MultiOpPtr NonlinearOperator::piecewise_jacobian(const MultiForm& x) const
{
    if (has_exact_jacobian()) return jacobian(x);
    if (!has_piecewise_jacobian())
        throw TypeError(name() + ": no exact Jacobian and no derivative of the active branch "
                                 "(Linearization::Piecewise); use approximate_jacobian()");
    Reentry guard(active_piecewise, this, "piecewise_jacobian()");
    require_one(*this, domains(), "piecewise_jacobian");
    return MultiOperator::create({{piecewise_jacobian(x[0])}}, domains(), ranges());
}

DerivativeQuality NonlinearOperator::differentiability(int order) const noexcept
{
    if (order <= 0) return DerivativeQuality::Exact;
    const DerivativeQuality q1 = quality_of(has_exact_jacobian(), has_piecewise_jacobian(), has_approximate_jacobian());
    if (order == 1) return q1;
    if (linear_structure(structure())) return DerivativeQuality::Exact;
    if (order == 2 && has_second_derivative())
        return q1 == DerivativeQuality::Exact ? DerivativeQuality::Exact : weakest(q1, DerivativeQuality::Piecewise);
    return DerivativeQuality::None;
}

bool NonlinearOperator::has_second_derivative() const noexcept { return linear_structure(structure()); }

namespace {

void require_second(const NonlinearOperator& op, const char* what)
{
    if (!op.has_second_derivative())
        throw TypeError(op.name() + ": " + what + ": no second derivative (has_second_derivative() is false)");
}

} // namespace

void NonlinearOperator::apply_second_derivative(const Form& x, const Form& v1, const Form& v2, Form& y) const
{
    require_second(*this, "apply_second_derivative");
    if (linear_structure(structure())) {
        y.fill(0);
        return;
    }
    Reentry guard(active_second, this, "apply_second_derivative()");
    const auto& D = domains();
    require_one(*this, D, "apply_second_derivative");
    MultiForm yv = view(ranges(), y);
    apply_second_derivative(view(D, x), view(D, v1), view(D, v2), yv);
}

void NonlinearOperator::apply_second_derivative(const MultiForm& x, const MultiForm& v1, const MultiForm& v2,
                                                MultiForm& y) const
{
    require_second(*this, "apply_second_derivative");
    if (linear_structure(structure())) {
        DECLIB_PETSC(VecSet(y.global_vec(), 0));
        return;
    }
    Reentry guard(active_second, this, "apply_second_derivative()");
    require_one(*this, domains(), "apply_second_derivative");
    apply_second_derivative(x[0], v1[0], v2[0], y[0]);
}

void NonlinearOperator::apply_second_derivative_transpose(const Form& x, const Form& v, const Form& w, Form& z) const
{
    require_second(*this, "apply_second_derivative_transpose");
    if (linear_structure(structure())) {
        z.fill(0);
        return;
    }
    Reentry guard(active_second_transpose, this, "apply_second_derivative_transpose()");
    const auto& D = domains();
    require_one(*this, D, "apply_second_derivative_transpose");
    MultiForm zv = view(D, z);
    apply_second_derivative_transpose(view(D, x), view(D, v), view(ranges(), w), zv);
}

void NonlinearOperator::apply_second_derivative_transpose(const MultiForm& x, const MultiForm& v,
                                                          const MultiForm& w, MultiForm& z) const
{
    require_second(*this, "apply_second_derivative_transpose");
    if (linear_structure(structure())) {
        DECLIB_PETSC(VecSet(z.global_vec(), 0));
        return;
    }
    Reentry guard(active_second_transpose, this, "apply_second_derivative_transpose()");
    require_one(*this, domains(), "apply_second_derivative_transpose");
    apply_second_derivative_transpose(x[0], v[0], w[0], z[0]);
}

void NonlinearOperator::apply_jacobian(const Form& x, const Form& v, Form& y) const { jacobian(x)->apply(v, y); }

void NonlinearOperator::apply_jacobian(const MultiForm& x, const MultiForm& v, MultiForm& y) const
{
    if (!has_exact_jacobian())
        throw TypeError("NonlinearOperator::apply_jacobian: " + name() + " has no exact Jacobian");
    jacobian(x)->apply(v, y);
}

void NonlinearOperator::apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const
{
    jacobian(x)->apply_transpose(w, z);
}

void NonlinearOperator::apply_jacobian_transpose(const MultiForm& x, const MultiForm& w, MultiForm& z) const
{
    if (!has_exact_jacobian())
        throw TypeError("NonlinearOperator::apply_jacobian_transpose: " + name() + " has no exact Jacobian");
    jacobian(x)->apply_transpose(w, z);
}

std::vector<Real> NonlinearOperator::check_jacobian(const Form& x, const Form& v, Real h0, int n) const
{
    Form f0 = range()->zeros();
    apply(x, f0);
    Form jv = range()->zeros();
    apply_jacobian(x, v, jv);
    std::vector<Real> r;
    Real h = h0;
    for (int i = 0; i < n; ++i, h /= 2) {
        Form xp = x.copy();
        xp.axpy(h, v);
        Form fp = range()->zeros();
        apply(xp, fp);
        fp.axpy(-1, f0).axpy(-h, jv);
        r.push_back(fp.norm_max());
    }
    return r;
}

std::vector<Real> NonlinearOperator::check_jacobian(const MultiForm& x, const MultiForm& v, Real h0, int n,
                                                    Linearization kind) const
{
    if (!x.space().same_type_as(*domains()) || !v.space().same_type_as(*domains()))
        throw TypeError("NonlinearOperator::check_jacobian: the point and direction must be in the domain of " +
                        name());
    const MultiForm fx = (*this)(x);
    MultiForm Jv(ranges());
    (kind == Linearization::Exact       ? jacobian(x)
     : kind == Linearization::Piecewise ? piecewise_jacobian(x)
                                        : approximate_jacobian(x))
        ->apply(v, Jv);
    std::vector<Real> out;
    MultiForm xh(domains()), fh(ranges());
    Real h = h0;
    for (int i = 0; i < n; ++i, h /= 2) {
        DECLIB_PETSC(VecWAXPY(xh.global_vec(), h, v.global_vec(), x.global_vec()));
        apply(xh, fh);
        fh.axpy(-1, fx);
        fh.axpy(-h, Jv);
        out.push_back(fh.norm_max());
    }
    return out;
}

std::string NonlinearOperator::name() const { return "NonlinearOperator"; }

// ---------------------------------------------------------------- factories

std::shared_ptr<const NonlinearOperator> NonlinearOperator::from_functions(SpacePtr domain, SpacePtr range,
                                                                           FormFunction apply, FormJacobian jacobian,
                                                                           FormJacobian approximate,
                                                                           Structure structure, std::string name)
{
    if (!domain || !range) throw Error("NonlinearOperator::from_functions: null space");
    if (!apply) throw Error("NonlinearOperator::from_functions: no action");
    return std::make_shared<const FormFunctionOperator>(std::move(domain), std::move(range), std::move(apply),
                                                        std::move(jacobian), std::move(approximate), structure,
                                                        std::move(name));
}

std::shared_ptr<const NonlinearOperator>
NonlinearOperator::from_functions(MultiSpacePtr domains, MultiSpacePtr ranges, MultiFormFunction apply,
                                  MultiFormJacobian jacobian, MultiFormJacobian approximate, Structure structure,
                                  std::string name)
{
    if (!domains || !ranges) throw Error("NonlinearOperator::from_functions: null space");
    if (!apply) throw Error("NonlinearOperator::from_functions: no action");
    return std::make_shared<const MultiFunctionOperator>(std::move(domains), std::move(ranges), std::move(apply),
                                                         std::move(jacobian), std::move(approximate), structure,
                                                         std::move(name));
}

std::shared_ptr<const NonlinearOperator> NonlinearOperator::from_composed(std::shared_ptr<const ComposedOperator> G)
{
    if (!G) throw Error("NonlinearOperator::from_composed: null operator");
    return std::make_shared<const ComposedAdapter>(std::move(G));
}

std::string Functional::name() const { return "Functional"; }

void Functional::hessian_action(const Form&, const Form&, Form&) const
{
    throw TypeError(name() + ": no Hessian action (Functional::hessian_action() is not implemented)");
}

const char* to_string(Linearization kind) noexcept
{
    switch (kind) {
    case Linearization::Exact: return "exact";
    case Linearization::Approximate: return "approximate";
    case Linearization::Frozen: return "frozen";
    case Linearization::Piecewise: return "piecewise";
    }
    return "unknown";
}

const char* to_string(DerivativeQuality q) noexcept
{
    switch (q) {
    case DerivativeQuality::Exact: return "exact";
    case DerivativeQuality::Piecewise: return "piecewise";
    case DerivativeQuality::Approximate: return "approximate";
    case DerivativeQuality::None: return "none";
    }
    return "unknown";
}

} // namespace declib
