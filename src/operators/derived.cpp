#include "declib/operators/derived.hpp"

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/exterior_derivative.hpp"

namespace declib {

namespace {

// d on scalar and trivial bundles, d^nabla on the others.
OpPtr derivative(const SpacePtr& space)
{
    if (space->type().bundle.is_trivial()) return ExteriorDerivative::create(space);
    return CovariantExteriorDerivative::create(space);
}

} // namespace

OpPtr codifferential(SpacePtr space, HodgeScheme scheme)
{
    if (!space) throw Error("codifferential: null space");
    const int n = space->manifold().dimension();
    const int k = space->type().degree;
    if (k < 1) throw TypeError("codifferential: needs a k-form with k >= 1");
    // delta = (-1)^(n(k+1)+1) star d star
    const OpPtr s1 = HodgeStar::create(space, scheme);
    const OpPtr d = derivative(s1->range());
    const OpPtr s2 = HodgeStar::create(d->range(), scheme);
    const Scalar sign = ((n * (k + 1) + 1) % 2 == 0) ? Scalar(1) : Scalar(-1);
    return sign * (s2 * (d * s1));
}

OpPtr hodge_laplacian(SpacePtr space, HodgeScheme scheme)
{
    if (!space) throw Error("hodge_laplacian: null space");
    const int n = space->manifold().dimension();
    const int k = space->type().degree;
    OpPtr dd, dd2;
    if (k < n) {
        const OpPtr d = derivative(space);
        dd = codifferential(d->range(), scheme) * d;
    }
    if (k > 0) {
        const OpPtr delta = codifferential(space, scheme);
        dd2 = derivative(delta->range()) * delta;
    }
    if (dd && dd2) return dd2 + dd;
    return dd ? dd : dd2;
}

OpPtr mass(SpacePtr space, HodgeScheme scheme) { return HodgeStar::create(std::move(space), scheme); }

OpPtr lie_derivative(const Form& X, SpacePtr space, std::shared_ptr<const InteriorScheme> scheme)
{
    if (!space || !scheme) throw Error("lie_derivative: null argument");
    if (!scheme->is_bilinear())
        throw TypeError("lie_derivative: scheme " + scheme->name() +
                        " is not bilinear; build d i_X + i_X d from InteriorProduct::linearization()");
    const int n = space->manifold().dimension();
    const int k = space->type().degree;
    OpPtr di, id;
    if (k >= 1) {
        // d i_X
        const OpPtr ix = InteriorProduct::create(X.space_ptr(), space, scheme)->fix_left(X);
        di = OpPtr(ExteriorDerivative::create(ix->range())) * ix;
    }
    if (k < n) {
        // i_X d
        const OpPtr d = ExteriorDerivative::create(space);
        id = InteriorProduct::create(X.space_ptr(), d->range(), scheme)->fix_left(X) * d;
    }
    if (di && id) return di + id;
    return di ? di : id;
}

} // namespace declib
