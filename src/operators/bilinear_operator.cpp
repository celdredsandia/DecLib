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

namespace {

// T(p, w) = B(., p)^T w (first) or B(p, .)^T w (second).
class TransposedBilinear final : public BilinearOperator {
public:
    TransposedBilinear(BilinearPtr B, bool first) : B_(std::move(B)), first_(first) {}
    const SpacePtr& left() const noexcept override { return first_ ? B_->right() : B_->left(); }
    const SpacePtr& right() const noexcept override { return B_->range(); }
    const SpacePtr& range() const noexcept override { return first_ ? B_->left() : B_->right(); }
    void apply(const Form& p, const Form& w, Form& out) const override { fixed(p)->apply_transpose(w, out); }
    OpPtr fix_left(const Form& p) const override { return transpose(fixed(p)); }
    OpPtr fix_right(const Form& w) const override;
    bool is_linear_in_left() const noexcept override
    {
        return first_ ? B_->is_linear_in_right() : B_->is_linear_in_left();
    }
    bool is_linear_in_right() const noexcept override { return true; }
    std::string name() const override { return B_->name() + (first_ ? "^T(left)" : "^T(right)"); }

    // The operator whose transpose T(p, .) is.
    OpPtr fixed(const Form& p) const { return first_ ? B_->fix_right(p) : B_->fix_left(p); }
    // The operator z -> B(z, .) (first) or B(., z) (second), whose transpose
    // applied to w is the transpose of p -> T(p, w) at z.
    OpPtr other(const Form& z) const { return first_ ? B_->fix_left(z) : B_->fix_right(z); }
    const BilinearPtr& base() const noexcept { return B_; }
    bool first() const noexcept { return first_; }

private:
    BilinearPtr B_;
    bool first_;
};

// p -> T(p, w), w held by reference.
class TransposedFixedWeight final : public LinearOperator {
public:
    TransposedFixedWeight(std::shared_ptr<const TransposedBilinear> T, const Form& w) : T_(std::move(T)), w_(&w)
    {
        if (!w.space().same_type_as(*T_->right()))
            throw TypeError(T_->name() + ": fixed argument is a " + to_string(w.type()) + ", expected a " +
                            to_string(T_->right()->type()));
    }
    const SpacePtr& domain() const noexcept override { return T_->left(); }
    const SpacePtr& range() const noexcept override { return T_->range(); }
    void apply(const Form& p, Form& y) const override { T_->apply(p, *w_, y); }
    void apply_transpose(const Form& z, Form& x) const override
    {
        if (!T_->is_linear_in_left())
            throw TypeError(T_->name() + "::fix_right: not linear in the first argument, no transpose");
        T_->other(z)->apply_transpose(*w_, x);
    }
    std::string name() const override { return T_->name() + "(., fixed)"; }

protected:
    PetscObjectState cache_key() const override { return w_->state(); }

private:
    std::shared_ptr<const TransposedBilinear> T_;
    const Form* w_;
};

OpPtr TransposedBilinear::fix_right(const Form& w) const
{
    return std::make_shared<const TransposedFixedWeight>(
        std::static_pointer_cast<const TransposedBilinear>(shared_from_this()), w);
}

} // namespace

BilinearPtr transpose_left(BilinearPtr B)
{
    if (!B) throw Error("transpose_left: null operator");
    if (!B->is_linear_in_left())
        throw TypeError("transpose_left: " + B->name() + " is not linear in its first argument");
    return std::make_shared<const TransposedBilinear>(std::move(B), true);
}

BilinearPtr transpose_right(BilinearPtr B)
{
    if (!B) throw Error("transpose_right: null operator");
    if (!B->is_linear_in_right())
        throw TypeError("transpose_right: " + B->name() + " is not linear in its second argument");
    return std::make_shared<const TransposedBilinear>(std::move(B), false);
}

} // namespace declib
