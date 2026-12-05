#include "declib/operators/nonlinear_operator.hpp"

#include "declib/core/error.hpp"

namespace declib {

OpPtr NonlinearOperator::approximate_jacobian(const Form& x) const { return jacobian(x); }

void NonlinearOperator::apply_jacobian(const Form& x, const Form& v, Form& y) const { jacobian(x)->apply(v, y); }

void NonlinearOperator::apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const
{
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

Form NonlinearOperator::operator()(const Form& x) const
{
    Form y = range()->zeros();
    apply(x, y);
    return y;
}

std::string NonlinearOperator::name() const { return "NonlinearOperator"; }

std::string Functional::name() const { return "Functional"; }

} // namespace declib
