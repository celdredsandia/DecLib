#include "declib/operators/bilinear_operator.hpp"

#include <petscmat.h>
#include <algorithm>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/operators/multi_operator.hpp"
#include "detail/coloring.hpp"
#include "forms/boundary_space_data.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "operators/composed_impl.hpp"
#include "operators/own_statements.hpp"
#include "detail/petsc.hpp"

namespace declib {

namespace {

// b -> B(a, b) or a -> B(a, b), with the other argument held by reference.
class FixedArgument final : public LinearOperator, public detail::Lowerable {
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
    bool reads_boundary_data() const noexcept override { return B_->reads_data(left_ ? 1 : 0); }
    bool reads_exterior_values() const noexcept override { return B_->reads_data(left_ ? 1 : 0); }
    bool writes_boundary_data() const noexcept override { return B_->writes_data(); }
    bool writes_exterior_values() const noexcept override { return B_->writes_data(); }
    std::string name() const override
    {
        return left_ ? B_->name() + "(fixed, .)" : B_->name() + "(., fixed)";
    }
    using LinearOperator::lower_transpose;
    bool lower(ir::NodeBuilder& b) const override
    {
        return detail::lower_fixed(*B_, left_ ? 0 : 1, *fixed_, b);
    }
    std::optional<Expr> lower(const Coefficients& c, const Expr& x) const override
    {
        return detail::lower_fixed(B_, left_ ? 0 : 1, *fixed_, c, x);
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        return detail::lower_fixed_transpose(B_, left_ ? 0 : 1, *fixed_, c, y);
    }

protected:
    PetscObjectState cache_key() const override { return fixed_->state(); }

private:
    BilinearPtr B_;
    const Form* fixed_;
    bool left_;
};

} // namespace

detail::OwnStatements& BilinearOperator::own_statements() const
{
    if (!own_statements_) own_statements_ = std::make_shared<detail::OwnStatements>();
    return *own_statements_;
}

void BilinearOperator::apply_statements(const Form& a, const Form& b, Form& c) const
{
    using Part = detail::OwnStatements::Part;
    own_statements().run([this] { return detail::own_node(*this); }, Part::Value, 0, Linearization::Exact, {&a, &b}, c);
}

void BilinearOperator::apply_statements_transpose(int s, const Form* a, const Form* b, const Form& w, Form& x,
                                                  bool data, Linearization rule) const
{
    using Part = detail::OwnStatements::Part;
    if (!reads_data(s)) x.clear_data();
    const auto run = [&](const Form& v) {
        own_statements().run([this] { return detail::own_node(*this); }, Part::Adjoint, s, rule, {a, b, &v}, x);
    };
    if (writes_data() && w.has_boundary_values())
        run(data ? detail::written_data_form(w) : detail::without_data(w));
    else
        run(w);
}

Mat BilinearOperator::assemble_statements(int s, const Form* a, const Form* b, MatType type, Linearization rule) const
{
    return own_statements().assemble([this] { return detail::own_node(*this); }, s, rule, {a, b}, type);
}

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

OpPtr BilinearOperator::piecewise_jacobian_left(const Form& a, const Form& b) const
{
    if (!has_exact_jacobian_left())
        throw TypeError(name() + "::piecewise_jacobian_left: no exact derivative and no derivative of the active "
                                 "branch in the first argument");
    return exact_jacobian_left(a, b);
}

OpPtr BilinearOperator::piecewise_jacobian_right(const Form& a, const Form& b) const
{
    if (!has_exact_jacobian_right())
        throw TypeError(name() + "::piecewise_jacobian_right: no exact derivative and no derivative of the active "
                                 "branch in the second argument");
    return exact_jacobian_right(a, b);
}

DerivativeQuality BilinearOperator::differentiability(int argument, int order) const noexcept
{
    if (argument != 0 && argument != 1) return DerivativeQuality::None;
    if (order <= 0) return DerivativeQuality::Exact;
    if (order == 1)
        return argument == 0 ? quality_of(has_exact_jacobian_left(), has_piecewise_jacobian_left(),
                                          has_approximate_jacobian_left())
                             : quality_of(has_exact_jacobian_right(), has_piecewise_jacobian_right(),
                                          has_approximate_jacobian_right());
    if (is_linear_in_left() && is_linear_in_right()) return DerivativeQuality::Exact;
    if (order > 2 || !has_second_derivative(argument, argument) || !has_second_derivative(0, 1))
        return DerivativeQuality::None;
    const DerivativeQuality q = weakest(differentiability(0, 1), differentiability(1, 1));
    return q == DerivativeQuality::Exact || q == DerivativeQuality::Piecewise ? q : DerivativeQuality::None;
}

bool BilinearOperator::has_second_derivative(int s, int t) const noexcept
{
    return (s == 0 || s == 1) && (t == 0 || t == 1) && is_linear_in_left() && is_linear_in_right();
}

void BilinearOperator::apply_second_derivative(int s, int t, const Form& a, const Form& b, const Form& v,
                                               const Form& u, Form& y) const
{
    if (!has_second_derivative(s, t))
        throw TypeError(name() + "::apply_second_derivative: no second derivative in arguments " + std::to_string(s) +
                        " and " + std::to_string(t));
    (void)a;
    (void)b;
    if (s == t) y.fill(0);
    else if (s == 0) apply(v, u, y);
    else apply(u, v, y);
}

void BilinearOperator::apply_second_derivative_transpose(int s, int t, const Form& a, const Form& b, const Form& v,
                                                         const Form& w, Form& z) const
{
    if (!has_second_derivative(s, t))
        throw TypeError(name() + "::apply_second_derivative_transpose: no second derivative in arguments " +
                        std::to_string(s) + " and " + std::to_string(t));
    (void)a;
    (void)b;
    if (s == t) z.fill(0);
    else if (s == 0) fix_left(v)->apply_transpose(w, z); // u -> B(v, u)
    else fix_right(v)->apply_transpose(w, z);            // u -> B(u, v)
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

MultiOpPtr BilinearOperator::piecewise_jacobian(const Form& a, const Form& b) const
{
    check_point(*this, a, b, "piecewise_jacobian");
    return jacobian_blocks(*this, piecewise_jacobian_left(a, b), piecewise_jacobian_right(a, b));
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
    // The transpose of a product that reads or writes data reads and writes data.
    bool reads_data(int) const noexcept override { return touches(); }
    bool writes_data() const noexcept override { return touches(); }
    OpPtr fix_left(const Form& p) const override { return transpose(fixed(p)); }
    OpPtr fix_right(const Form& w) const override;
    bool is_linear_in_left() const noexcept override
    {
        return first_ ? B_->is_linear_in_right() : B_->is_linear_in_left();
    }
    bool is_linear_in_right() const noexcept override { return true; }
    std::string name() const override { return B_->name() + (first_ ? "^T(left)" : "^T(right)"); }
    // The statements of B transposed in gather form in the argument that this operator returns
    // (ir::adjoint_statements()): B lowered with this operator's output in the place of that argument and w
    // as its output. A product that touches data at walls has a transpose that does too
    // (detail::lower_data_transpose()).
    bool lower(ir::NodeBuilder& b) const override
    {
        const int s = first_ ? 0 : 1;
        if (b.inputs() != 2 || !B_->lowers_adjoint(s) || B_->stores_adjoint_partials(s)) return false;
        DM dm = ir::grid_of(*range());
        if (!ir::is_stag(dm)) return false;
        if (touches() && !ir::is_periodic(dm)) return detail::lower_data_transpose(*detail::own_node(*B_), s, b);
        ir::Program& p = b.program();
        const int z = b.output(), other = b.input(0), w = b.input(1);
        ir::NodeBuilder fb(p, first_ ? std::vector<int>{z, other} : std::vector<int>{other, z}, w);
        if (!B_->lower(fb)) return b.refuse(fb.why());
        if (!fb.reductions().empty()) return b.refuse("reductions over the grid");
        for (const auto& t : fb.statements())
            if (t.region.kind != ir::Region::Kind::Owned) return b.refuse("writes boundary data");
        const auto st = ir::adjoint_statements(p, fb.statements(), z, w, z);
        std::string why;
        if (!ir::reads_fit(p, st, why)) return b.refuse(why);
        for (const auto& t : st) b.add(t);
        return true;
    }

    // The operator whose transpose T(p, .) is.
    OpPtr fixed(const Form& p) const { return first_ ? B_->fix_right(p) : B_->fix_left(p); }
    // The operator z -> B(z, .) (first) or B(., z) (second), whose transpose
    // applied to w is the transpose of p -> T(p, w) at z.
    OpPtr other(const Form& z) const { return first_ ? B_->fix_left(z) : B_->fix_right(z); }
    const BilinearPtr& base() const noexcept { return B_; }
    bool first() const noexcept { return first_; }

private:
    bool touches() const noexcept { return B_->reads_data(0) || B_->reads_data(1) || B_->writes_data(); }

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
    bool reads_boundary_data() const noexcept override { return T_->reads_data(0); }
    bool reads_exterior_values() const noexcept override { return T_->reads_data(0); }
    bool writes_boundary_data() const noexcept override { return T_->writes_data(); }
    bool writes_exterior_values() const noexcept override { return T_->writes_data(); }
    void apply_transpose(const Form& z, Form& x) const override
    {
        if (!T_->is_linear_in_left())
            throw TypeError(T_->name() + "::fix_right: not linear in the first argument, no transpose");
        T_->other(z)->apply_transpose(*w_, x);
    }
    std::string name() const override { return T_->name() + "(., fixed)"; }

    // Entries (i, p) where i and p share a cell of B's range: the pattern of
    // A_i^T A_p, with A_i and A_p the operators of B in the arguments of i
    // and p at positive probes (no cancellation); values by coloring.
    Mat assemble(MatType type) const override
    {
        if (!pattern_) {
            const BilinearPtr& B = T_->base();
            const Form ru = detail::positive_probe(B->left(), 17), rv = detail::positive_probe(B->right(), 29);
            const OpPtr Ai = T_->first() ? B->fix_right(rv) : B->fix_left(ru);
            const OpPtr Ap = T_->first() ? B->fix_left(ru) : B->fix_right(rv);
            Mat mi = Ai->assemble(MATAIJ), mp = Ap->assemble(MATAIJ);
            Mat P;
            const PetscErrorCode ierr = MatTransposeMatMult(mi, mp, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &P);
            MatDestroy(&mi);
            MatDestroy(&mp);
            DECLIB_PETSC(ierr);
            pattern_ = std::shared_ptr<std::remove_pointer_t<Mat>>(P, [](Mat m) { MatDestroy(&m); });
        }
        return detail::assemble_in_pattern(*this, pattern_.get(), type);
    }

protected:
    PetscObjectState cache_key() const override { return w_->state(); }

private:
    std::shared_ptr<const TransposedBilinear> T_;
    const Form* w_;
    mutable std::shared_ptr<std::remove_pointer_t<Mat>> pattern_; // AIJ, values overwritten by each assembly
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
