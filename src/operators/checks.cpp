#include "declib/operators/checks.hpp"

#include <cmath>
#include <string>

#include "declib/core/error.hpp"
#include "declib/operators/multi_operator.hpp"
#include "detail/petsc.hpp"

namespace declib {

namespace {

// The relative dot-product test |a - b| / scale (zero when both sides vanish).
Real relative(Scalar a, Scalar b, Real scale)
{
    const Real d = std::abs(static_cast<Real>(a - b));
    if (scale == 0) return d;
    return d / scale;
}

void require_spaces(const MultiFormSpace& want, const MultiForm& got, const std::string& who, const char* what)
{
    if (!got.space().same_type_as(want)) throw TypeError(who + ": " + what + " is not in the spaces of the operator");
}

// A one-component multi-form holding a copy of f.
MultiForm as_multi(const Form& f)
{
    MultiForm m{MultiSpacePtr(f.space_ptr())};
    DECLIB_PETSC(VecCopy(f.global_vec(), m[0].global_vec()));
    return m;
}

// Copies of the components of x, as pointers for the composed operators.
std::vector<const Form*> pointers_of(const MultiForm& x) { return x.pointers(); }

} // namespace

Real check_adjoint(const LinearOperator& A, const MultiForm& v, const MultiForm& w)
{
    const std::string who = "check_adjoint(" + A.name() + ")";
    require_spaces(*A.domains(), v, who, "v");
    require_spaces(*A.ranges(), w, who, "w");
    MultiForm Av = A.ranges()->zeros();
    MultiForm Atw = A.domains()->zeros();
    A.apply(v, Av);
    A.apply_transpose(w, Atw);
    return relative(Av.dot(w), v.dot(Atw), Av.norm2() * w.norm2() + v.norm2() * Atw.norm2());
}

Real check_adjoint(const LinearOperator& A, const Form& v, const Form& w)
{
    return check_adjoint(A, as_multi(v), as_multi(w));
}

Real check_adjoint(const NonlinearOperator& F, const MultiForm& x, const MultiForm& v, const MultiForm& w,
                   Linearization kind)
{
    MultiOpPtr J;
    switch (kind) {
    case Linearization::Exact: J = F.jacobian(x); break;
    case Linearization::Piecewise: J = F.piecewise_jacobian(x); break;
    case Linearization::Approximate: J = F.approximate_jacobian(x); break;
    case Linearization::Frozen: throw TypeError("check_adjoint: Linearization::Frozen has no Jacobian");
    }
    Real r = check_adjoint(*J, v, w);
    if (kind == Linearization::Exact) {
        MultiForm Jv = J->ranges()->zeros();
        MultiForm Jtw = J->domains()->zeros();
        F.apply_jacobian(x, v, Jv);
        F.apply_jacobian_transpose(x, w, Jtw);
        r = std::max(r, relative(Jv.dot(w), v.dot(Jtw), Jv.norm2() * w.norm2() + v.norm2() * Jtw.norm2()));
    }
    return r;
}

Real check_adjoint(const ComposedOperator& G, const MultiForm& x, const MultiForm& v, const MultiForm& w,
                   Linearization kind)
{
    const std::string who = "check_adjoint(" + G.name() + ")";
    require_spaces(*G.domains(), x, who, "x");
    require_spaces(*G.domains(), v, who, "v");
    require_spaces(*G.ranges(), w, who, "w");
    const ComposedPtr T = G.tangent_operator({}, kind);
    const ComposedPtr A = G.adjoint_operator({}, kind);
    MultiForm Tv = G.ranges()->zeros();
    MultiForm Atw = G.domains()->zeros();
    std::vector<const Form*> in = pointers_of(x);
    for (const Form* f : pointers_of(v)) in.push_back(f);
    T->apply(in, Tv.pointers());
    in = pointers_of(x);
    for (const Form* f : pointers_of(w)) in.push_back(f);
    A->apply(in, Atw.pointers());
    return relative(Tv.dot(w), v.dot(Atw), Tv.norm2() * w.norm2() + v.norm2() * Atw.norm2());
}

Real check_adjoint(const ComposedOperator& G, const Form& x, const Form& v, const Form& w, Linearization kind)
{
    return check_adjoint(G, as_multi(x), as_multi(v), as_multi(w), kind);
}

SecondDerivativeCheck check_second_derivative(const ComposedOperator& G, const MultiForm& x, const MultiForm& v,
                                              const MultiForm& u, const MultiForm& w, Real h0, int n,
                                              Linearization kind)
{
    const std::string who = "check_second_derivative(" + G.name() + ")";
    require_spaces(*G.domains(), x, who, "x");
    require_spaces(*G.domains(), v, who, "v");
    require_spaces(*G.domains(), u, who, "u");
    require_spaces(*G.ranges(), w, who, "w");
    const ComposedPtr A = G.adjoint_operator({}, kind);
    const ComposedPtr S = G.second_order_adjoint_operator({}, kind);
    const MultiForm dw = G.ranges()->zeros();
    // A(y) = DG(y)^T w.
    auto adjoint_at = [&](const MultiForm& y, MultiForm& out) {
        std::vector<const Form*> in = pointers_of(y);
        for (const Form* f : pointers_of(w)) in.push_back(f);
        A->apply(in, out.pointers());
    };
    // S(x; d) = (D^2 G(x)[d])^T w.
    auto second_at = [&](const MultiForm& d, MultiForm& out) {
        std::vector<const Form*> in = pointers_of(x);
        for (const Form* f : pointers_of(d)) in.push_back(f);
        for (const Form* f : pointers_of(w)) in.push_back(f);
        for (const Form* f : pointers_of(dw)) in.push_back(f);
        S->apply(in, out.pointers());
    };
    MultiForm Ax = G.domains()->zeros();
    MultiForm Sv = G.domains()->zeros();
    MultiForm Su = G.domains()->zeros();
    adjoint_at(x, Ax);
    second_at(v, Sv);
    second_at(u, Su);
    SecondDerivativeCheck r;
    MultiForm xh = G.domains()->zeros();
    MultiForm Ah = G.domains()->zeros();
    Real h = h0;
    for (int i = 0; i < n; ++i, h /= 2) {
        DECLIB_PETSC(VecCopy(x.global_vec(), xh.global_vec()));
        xh.axpy(h, v);
        adjoint_at(xh, Ah);
        Ah.axpy(-1, Ax).axpy(-h, Sv);
        r.remainders.push_back(Ah.norm_max());
    }
    r.symmetry = relative(Sv.dot(u), Su.dot(v), Sv.norm2() * u.norm2() + Su.norm2() * v.norm2());
    return r;
}

SecondDerivativeCheck check_second_derivative(const ComposedOperator& G, const Form& x, const Form& v, const Form& u,
                                              const Form& w, Real h0, int n, Linearization kind)
{
    return check_second_derivative(G, as_multi(x), as_multi(v), as_multi(u), as_multi(w), h0, n, kind);
}

} // namespace declib
