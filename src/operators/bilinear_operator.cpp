#include "declib/operators/bilinear_operator.hpp"

#include "declib/core/error.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/operators/multi_operator.hpp"

namespace declib {

namespace {

// b -> B(a, b) or a -> B(a, b), with the other argument held by reference.
class FixedArgument final : public LinearOperator {
public:
    FixedArgument(BilinearPtr B, const Form& fixed, bool left) : B_(std::move(B)), fixed_(&fixed), left_(left)
    {
        const SpacePtr& want = left_ ? B_->left() : B_->right();
        if (!fixed.space().same_type_as(*want))
            throw TypeError(B_->name() + ": fixed argument is a " + to_string(fixed.type()) + ", expected a " +
                            to_string(want->type()));
    }
    const SpacePtr& domain() const noexcept override { return left_ ? B_->right() : B_->left(); }
    const SpacePtr& range() const noexcept override { return B_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        if (left_)
            B_->apply(*fixed_, x, y);
        else
            B_->apply(x, *fixed_, y);
    }
    std::string name() const override
    {
        return left_ ? B_->name() + "(fixed, .)" : B_->name() + "(., fixed)";
    }

protected:
    PetscObjectState cache_key() const override { return fixed_->state(); }

private:
    BilinearPtr B_;
    const Form* fixed_;
    bool left_;
};

} // namespace

void BilinearOperator::apply_add(const Form& a, const Form& b, Form& c, Scalar s) const
{
    Form t = range()->zeros();
    apply(a, b, t);
    c.axpy(s, t);
}

Form BilinearOperator::operator()(const Form& a, const Form& b) const
{
    if (!a.space().same_type_as(*left()))
        throw TypeError(name() + ": first argument is a " + to_string(a.type()) + ", expected a " +
                        to_string(left()->type()));
    if (!b.space().same_type_as(*right()))
        throw TypeError(name() + ": second argument is a " + to_string(b.type()) + ", expected a " +
                        to_string(right()->type()));
    Form c = range()->zeros();
    apply(a, b, c);
    return c;
}

OpPtr BilinearOperator::fix_left(const Form& a) const
{
    return std::make_shared<const FixedArgument>(shared_from_this(), a, true);
}

OpPtr BilinearOperator::fix_right(const Form& b) const
{
    return std::make_shared<const FixedArgument>(shared_from_this(), b, false);
}

OpPtr BilinearOperator::exact_jacobian_left(const Form& /*a*/, const Form& b) const
{
    if (!is_linear_in_left())
        throw TypeError(name() + "::exact_jacobian_left: not linear in the first argument, and no exact derivative "
                                 "is available");
    return fix_right(b);
}

OpPtr BilinearOperator::exact_jacobian_right(const Form& a, const Form& /*b*/) const
{
    if (!is_linear_in_right())
        throw TypeError(name() + "::exact_jacobian_right: not linear in the second argument, and no exact "
                                 "derivative is available");
    return fix_left(a);
}

OpPtr BilinearOperator::approximate_jacobian_left(const Form& /*a*/, const Form& b) const
{
    return is_linear_in_left() ? fix_right(b) : nullptr;
}

OpPtr BilinearOperator::approximate_jacobian_right(const Form& a, const Form& /*b*/) const
{
    return is_linear_in_right() ? fix_left(a) : nullptr;
}

namespace {

void check_point(const BilinearOperator& B, const Form& a, const Form& b, const char* what)
{
    if (!a.space().same_type_as(*B.left()))
        throw TypeError(B.name() + "::" + what + ": first argument is a " + to_string(a.type()) + ", expected a " +
                        to_string(B.left()->type()));
    if (!b.space().same_type_as(*B.right()))
        throw TypeError(B.name() + "::" + what + ": second argument is a " + to_string(b.type()) + ", expected a " +
                        to_string(B.right()->type()));
}

MultiOpPtr jacobian_blocks(const BilinearOperator& B, OpPtr da, OpPtr db)
{
    auto domain = MultiFormSpace::create({B.left(), B.right()}, {"left", "right"});
    auto range = MultiFormSpace::create({B.range()});
    return MultiOperator::create({{std::move(da), std::move(db)}}, std::move(domain), std::move(range));
}

} // namespace

MultiOpPtr BilinearOperator::jacobian(const Form& a, const Form& b) const
{
    check_point(*this, a, b, "jacobian");
    if (!has_exact_jacobian_left())
        throw TypeError(name() + "::jacobian: the exact derivative in the first argument is not available; use "
                                 "approximate_jacobian()");
    if (!has_exact_jacobian_right())
        throw TypeError(name() + "::jacobian: the exact derivative in the second argument is not available; use "
                                 "approximate_jacobian()");
    return jacobian_blocks(*this, exact_jacobian_left(a, b), exact_jacobian_right(a, b));
}

MultiOpPtr BilinearOperator::approximate_jacobian(const Form& a, const Form& b) const
{
    check_point(*this, a, b, "approximate_jacobian");
    return jacobian_blocks(*this, approximate_jacobian_left(a, b), approximate_jacobian_right(a, b));
}

std::string BilinearOperator::name() const { return "BilinearOperator"; }

} // namespace declib
