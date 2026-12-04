#include "declib/operators/derived.hpp"

#include <optional>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/essential.hpp"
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

OpPtr codifferential(SpacePtr space, const MaterialSet& materials, HodgeScheme scheme)
{
    if (!space) throw Error("codifferential: null space");
    const int n = space->manifold().dimension();
    const int k = space->type().degree;
    if (k < 1) throw TypeError("codifferential: needs a k-form with k >= 1");
    // delta_w = (-1)^(n(k+1)+1) star_{1/w_{k-1}} d star_{w_k}
    const MaterialPtr lower = materials[k - 1];
    const OpPtr s1 = HodgeStar::create(space, scheme, materials[k]);
    const OpPtr d = derivative(s1->range());
    const OpPtr s2 = HodgeStar::create(d->range(), scheme, lower ? lower->reciprocal() : nullptr);
    const Scalar sign = ((n * (k + 1) + 1) % 2 == 0) ? Scalar(1) : Scalar(-1);
    return sign * (s2 * (d * s1));
}

OpPtr codifferential(SpacePtr space, HodgeScheme scheme) { return codifferential(std::move(space), MaterialSet{}, scheme); }

OpPtr hodge_laplacian(SpacePtr space, const MaterialSet& materials, HodgeScheme scheme)
{
    if (!space) throw Error("hodge_laplacian: null space");
    const int n = space->manifold().dimension();
    const int k = space->type().degree;
    OpPtr dd, dd2;
    if (k < n) {
        const OpPtr d = derivative(space);
        dd = codifferential(d->range(), materials, scheme) * d;
    }
    if (k > 0) {
        OpPtr delta = codifferential(space, materials, scheme);
        // Relative complex: delta u is a (k-1)-form that vanishes on the
        // essential faces, so its boundary dofs there are zeroed. Otherwise
        // the zero dual boundary data would impose tr *u = 0 through delta u.
        const auto conditions = space->essential_conditions();
        if (!conditions.empty()) {
            std::vector<BoundaryRegion> regions;
            for (const auto& c : conditions) regions.push_back(c.region);
            delta = boundary_projection(delta->range(), regions) * delta;
        }
        dd2 = derivative(delta->range()) * delta;
    }
    if (dd && dd2) return dd2 + dd;
    return dd ? dd : dd2;
}

OpPtr hodge_laplacian(SpacePtr space, HodgeScheme scheme)
{
    return hodge_laplacian(std::move(space), MaterialSet{}, scheme);
}

OpPtr mass(SpacePtr space, HodgeScheme scheme) { return HodgeStar::create(std::move(space), scheme); }

OpPtr mass(SpacePtr space, const MaterialSet& materials, HodgeScheme scheme)
{
    if (!space) throw Error("mass: null space");
    const int k = space->type().degree;
    return HodgeStar::create(std::move(space), scheme, materials[k]);
}

OpPtr lie_derivative(const Form& X, SpacePtr space, std::shared_ptr<const InteriorScheme> scheme)
{
    if (!space || !scheme) throw Error("lie_derivative: null argument");
    if (!scheme->is_linear_in_form())
        throw TypeError("lie_derivative: with scheme " + scheme->name() +
                        " the Lie derivative is not linear in the form; use LieDerivative");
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

// ----------------------------------------------------------------- LieDerivative

namespace {

// beta -> d i_X^(alpha) beta + i_X^(d alpha) d beta, the reconstruction
// frozen at alpha and at d alpha. Holds X and alpha by reference; d alpha is
// recomputed when alpha changes.
class LieLinearization final : public LinearOperator {
public:
    LieLinearization(std::shared_ptr<const LieDerivative> L, const Form& X, const Form& alpha,
                     const std::shared_ptr<const InteriorProduct>& ik, const std::shared_ptr<const InteriorProduct>& ik1,
                     OpPtr d, OpPtr dm)
        : L_(std::move(L)), alpha_(&alpha), d_(std::move(d))
    {
        OpPtr di, id;
        if (ik) di = dm * ik->linearization(X, alpha);
        if (ik1) {
            da_.emplace(d_->range());
            id = ik1->linearization(X, *da_) * d_;
        }
        op_ = di && id ? di + id : (di ? di : id);
    }
    const SpacePtr& domain() const noexcept override { return L_->domain(); }
    const SpacePtr& range() const noexcept override { return L_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        refresh();
        op_->apply(x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        refresh();
        op_->apply_transpose(y, x);
    }
    Mat assemble(MatType type) const override
    {
        refresh();
        return op_->assemble(type);
    }
    std::string name() const override { return "D" + L_->name(); }

protected:
    PetscObjectState cache_key() const override { return L_->vector_field().state() + alpha_->state(); }

private:
    void refresh() const
    {
        if (!da_) return;
        const PetscObjectState s = alpha_->state();
        if (s == seen_) return;
        d_->apply(*alpha_, *da_);
        seen_ = s;
    }

    std::shared_ptr<const LieDerivative> L_;
    const Form* alpha_;
    OpPtr d_;
    mutable std::optional<Form> da_;
    mutable PetscObjectState seen_ = -1;
    OpPtr op_;
};

} // namespace

LieDerivative::LieDerivative(const Form& X, SpacePtr space, std::shared_ptr<const InteriorScheme> scheme)
    : X_(&X), space_(std::move(space)), scheme_(std::move(scheme))
{
    const int n = space_->manifold().dimension();
    const int k = space_->type().degree;
    if (k >= 1) {
        ik_ = InteriorProduct::create(X.space_ptr(), space_, scheme_);
        dm_ = ExteriorDerivative::create(ik_->range());
    }
    if (k < n) {
        d_ = ExteriorDerivative::create(space_);
        ik1_ = InteriorProduct::create(X.space_ptr(), d_->range(), scheme_);
    }
}

std::shared_ptr<const LieDerivative> LieDerivative::create(const Form& X, SpacePtr space,
                                                           std::shared_ptr<const InteriorScheme> scheme)
{
    if (!space || !scheme) throw Error("LieDerivative: null argument");
    return std::shared_ptr<const LieDerivative>(new LieDerivative(X, std::move(space), std::move(scheme)));
}

const InteriorScheme& LieDerivative::scheme() const noexcept { return *scheme_; }

const Form& LieDerivative::vector_field() const noexcept { return *X_; }

const SpacePtr& LieDerivative::domain() const noexcept { return space_; }

const SpacePtr& LieDerivative::range() const noexcept { return space_; }

void LieDerivative::apply(const Form& alpha, Form& y) const
{
    if (!alpha.space().same_type_as(*space_) || !y.space().same_type_as(*space_))
        throw TypeError(name() + ": forms do not match the space " + to_string(space_->type()));
    y.fill(0);
    if (ik_) {
        // d i_X alpha
        Form t = ik_->range()->zeros();
        ik_->apply(*X_, alpha, t);
        dm_->apply(t, y);
    }
    if (ik1_) {
        // i_X d alpha
        Form da = d_->range()->zeros();
        d_->apply(alpha, da);
        Form t = space_->zeros();
        ik1_->apply(*X_, da, t);
        y.axpy(1, t);
    }
}

OpPtr LieDerivative::jacobian(const Form& alpha) const
{
    if (!alpha.space().same_type_as(*space_))
        throw TypeError(name() + ": the form does not match the space " + to_string(space_->type()));
    return std::make_shared<const LieLinearization>(std::static_pointer_cast<const LieDerivative>(shared_from_this()),
                                                    *X_, alpha, ik_, ik1_, d_, dm_);
}

std::string LieDerivative::name() const { return "L_X(" + scheme_->name() + ")"; }

} // namespace declib
