#include "declib/operators/interior_product.hpp"

#include <algorithm>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "detail/petsc.hpp"
#include "stag/interior.hpp"

namespace declib {

namespace {

int recon_kind(const InteriorScheme& s)
{
    const auto* e = dynamic_cast<const ExtrusionScheme*>(&s);
    if (!e) throw TypeError("interior product: unknown scheme " + s.name());
    switch (e->options().reconstruction) {
    case Reconstruction::Centered: return detail::ReconCentered;
    case Reconstruction::Upwind: return detail::ReconUpwind;
    case Reconstruction::WENO3: return detail::ReconWeno3;
    case Reconstruction::WENO5: return detail::ReconWeno5;
    }
    return detail::ReconCentered;
}

// alpha -> i_X alpha with X fixed (bilinear schemes), or with the
// reconstruction frozen at (X, alpha_ref) (any scheme).
class InFormOp final : public LinearOperator {
public:
    InFormOp(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const detail::InteriorKernel> kernel,
             const Form& X, const Form* alpha_ref)
        : ip_(std::move(ip)), kernel_(std::move(kernel)), X_(&X), ref_(alpha_ref)
    {
    }
    const SpacePtr& domain() const noexcept override { return ip_->right(); }
    const SpacePtr& range() const noexcept override { return ip_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        if (ip_->scheme().is_bilinear())
            kernel_->apply(*X_, x, y);
        else
            DECLIB_PETSC(MatMult(cached_matrix(), x.global_vec(), y.global_vec()));
    }
    Mat assemble(MatType type) const override { return kernel_->assemble_in_form(*X_, ref_, type); }
    std::string name() const override { return ref_ ? "linearized i_X" : "i_X"; }

protected:
    PetscObjectState cache_key() const override { return X_->state() + (ref_ ? ref_->state() : 0); }

private:
    std::shared_ptr<const InteriorProduct> ip_;
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    const Form* X_;
    const Form* ref_;
};

// X -> i_X alpha with alpha fixed (bilinear schemes).
class InVectorOp final : public LinearOperator {
public:
    InVectorOp(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const detail::InteriorKernel> kernel,
               const Form& alpha)
        : ip_(std::move(ip)), kernel_(std::move(kernel)), alpha_(&alpha)
    {
    }
    const SpacePtr& domain() const noexcept override { return ip_->left(); }
    const SpacePtr& range() const noexcept override { return ip_->range(); }
    void apply(const Form& x, Form& y) const override { kernel_->apply(x, *alpha_, y); }
    Mat assemble(MatType type) const override { return kernel_->assemble_in_vector(*alpha_, type); }
    std::string name() const override { return "i_(.) alpha"; }

protected:
    PetscObjectState cache_key() const override { return alpha_->state(); }

private:
    std::shared_ptr<const InteriorProduct> ip_;
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    const Form* alpha_;
};

void require(const Form& f, const SpacePtr& s, const std::string& who, const char* what)
{
    if (!f.space().same_type_as(*s))
        throw TypeError(who + ": " + what + " is a " + to_string(f.type()) + ", expected a " + to_string(s->type()));
}

} // namespace

// ---------------------------------------------------------------- representation

bool can_represent(const FormType& type, int n, VectorRepresentation rep)
{
    switch (rep) {
    case VectorRepresentation::Flux: return type.bundle.rank() == 1 && type.degree == n - 1;
    case VectorRepresentation::Circulation: return type.bundle.rank() == 1 && type.degree == 1;
    case VectorRepresentation::Vector: {
        const BundleKind kind = type.bundle.kind();
        return type.degree == 0 && type.bundle.rank() == n && (kind == BundleKind::Tangent || kind == BundleKind::Trivial);
    }
    }
    return false;
}

VectorRepresentation representation_of(const FormType& type, int n)
{
    const bool flux = can_represent(type, n, VectorRepresentation::Flux);
    const bool circ = can_represent(type, n, VectorRepresentation::Circulation);
    if (flux && circ) return type.orientation == Orientation::Twisted ? VectorRepresentation::Flux
                                                                      : VectorRepresentation::Circulation;
    if (flux) return VectorRepresentation::Flux;
    if (circ) return VectorRepresentation::Circulation;
    if (can_represent(type, n, VectorRepresentation::Vector)) return VectorRepresentation::Vector;
    throw TypeError("a vector field is a scalar (n-1)-form (flux), a scalar 1-form (circulation) or a "
                    "vector-valued 0-form, got a " +
                    to_string(type));
}

// ---------------------------------------------------------------- scheme

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::create(Options options)
{
    if (options.weno_epsilon <= 0) throw Error("ExtrusionScheme: weno_epsilon must be positive");
    if (options.velocity_order != 2 && options.velocity_order != 4 && options.velocity_order != 6)
        throw Error("ExtrusionScheme: velocity_order must be 2, 4 or 6");
    return std::shared_ptr<const ExtrusionScheme>(new ExtrusionScheme(options));
}

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::centered(int velocity_order)
{
    return create({.reconstruction = Reconstruction::Centered, .velocity_order = velocity_order});
}

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::upwind(int velocity_order)
{
    return create({.reconstruction = Reconstruction::Upwind, .velocity_order = velocity_order});
}

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::weno(int order, Real epsilon, int velocity_order)
{
    if (order != 3 && order != 5) throw Error("ExtrusionScheme::weno: order must be 3 or 5");
    return create({order == 3 ? Reconstruction::WENO3 : Reconstruction::WENO5, epsilon, velocity_order});
}

std::string ExtrusionScheme::name() const
{
    std::string s = "extrusion";
    switch (options_.reconstruction) {
    case Reconstruction::Centered: s += "-centered"; break;
    case Reconstruction::Upwind: s += "-upwind"; break;
    case Reconstruction::WENO3: s += "-weno3"; break;
    case Reconstruction::WENO5: s += "-weno5"; break;
    }
    if (options_.velocity_order != 2) s += "-u" + std::to_string(options_.velocity_order);
    return s;
}

bool ExtrusionScheme::supports(VectorRepresentation, const FormType& form, const GridMapping&) const
{
    return form.degree >= 1;
}

bool ExtrusionScheme::is_bilinear() const noexcept { return options_.reconstruction == Reconstruction::Centered; }

int ExtrusionScheme::stencil_width() const noexcept
{
    int recon = 1;
    if (options_.reconstruction == Reconstruction::WENO3) recon = 2;
    if (options_.reconstruction == Reconstruction::WENO5) recon = 3;
    // The velocity stencils reach order / 2 cells; above order 2 the product
    // correction also reads them at the neighbouring targets.
    const int velocity = options_.velocity_order / 2 + (options_.velocity_order > 2 ? 1 : 0);
    return std::max(recon, velocity);
}

// ---------------------------------------------------------------- interior product

InteriorProduct::InteriorProduct(SpacePtr vector_space, SpacePtr form_space, std::shared_ptr<const InteriorScheme> scheme,
                                 VectorRepresentation representation)
    : vector_space_(std::move(vector_space)), form_space_(std::move(form_space)), scheme_(std::move(scheme)),
      representation_(representation)
{
    const DiscreteManifold& M = form_space_->manifold();
    if (&vector_space_->manifold() != &M) throw TypeError("InteriorProduct: spaces on different manifolds");
    const int n = M.dimension();
    const VectorRepresentation rep = representation_;
    if (!can_represent(vector_space_->type(), n, rep))
        throw TypeError("InteriorProduct: a " + to_string(vector_space_->type()) +
                        " cannot hold a vector field in the requested representation");
    const FormType& t = form_space_->type();
    if (t.degree < 1) throw TypeError("InteriorProduct: needs a k-form with k >= 1, got a " + to_string(t));
    if (!scheme_->supports(rep, t, M.mapping()))
        throw TypeError("InteriorProduct: scheme " + scheme_->name() + " does not support " + to_string(t));
    if (M.topology().stencil_width() < scheme_->stencil_width())
        throw TypeError("InteriorProduct: scheme " + scheme_->name() + " needs a stencil width of at least " +
                        std::to_string(scheme_->stencil_width()) + "; create the topology with a wider stencil_width");
    range_ = M.space(FormType{t.degree - 1, t.orientation, t.bundle});
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    const int velocity = rep == VectorRepresentation::Flux          ? detail::VelocityFlux
                         : rep == VectorRepresentation::Circulation ? detail::VelocityCirculation
                                                                    : detail::VelocityVector;
    kernel_ = std::make_shared<const detail::InteriorKernel>(detail::make_interior_kernel(
        *vector_space_, *form_space_, *range_, velocity, recon_kind(*scheme_), e ? e->options().weno_epsilon : Real(1),
        e ? e->options().velocity_order : 2));
}

std::shared_ptr<const InteriorProduct> InteriorProduct::create(SpacePtr vector_space, SpacePtr form_space,
                                                               std::shared_ptr<const InteriorScheme> scheme)
{
    if (!vector_space || !form_space || !scheme) throw Error("InteriorProduct: null argument");
    const VectorRepresentation rep = representation_of(vector_space->type(), form_space->manifold().dimension());
    return create(std::move(vector_space), std::move(form_space), std::move(scheme), rep);
}

std::shared_ptr<const InteriorProduct> InteriorProduct::create(SpacePtr vector_space, SpacePtr form_space,
                                                               std::shared_ptr<const InteriorScheme> scheme,
                                                               VectorRepresentation representation)
{
    if (!vector_space || !form_space || !scheme) throw Error("InteriorProduct: null argument");
    return std::shared_ptr<const InteriorProduct>(
        new InteriorProduct(std::move(vector_space), std::move(form_space), std::move(scheme), representation));
}

VectorRepresentation InteriorProduct::representation() const noexcept { return representation_; }

const InteriorScheme& InteriorProduct::scheme() const noexcept { return *scheme_; }
const SpacePtr& InteriorProduct::left() const noexcept { return vector_space_; }
const SpacePtr& InteriorProduct::right() const noexcept { return form_space_; }
const SpacePtr& InteriorProduct::range() const noexcept { return range_; }

void InteriorProduct::apply(const Form& X, const Form& alpha, Form& out) const
{
    require(X, vector_space_, name(), "vector field");
    require(alpha, form_space_, name(), "form");
    require(out, range_, name(), "output");
    kernel_->apply(X, alpha, out);
}

std::string InteriorProduct::name() const { return "InteriorProduct(" + scheme_->name() + ")"; }

OpPtr InteriorProduct::fix_left(const Form& X) const
{
    if (!scheme_->is_bilinear())
        throw TypeError(name() + ": the scheme is not linear in the form; use linearization(X, alpha)");
    require(X, vector_space_, name(), "vector field");
    return std::make_shared<const InFormOp>(std::static_pointer_cast<const InteriorProduct>(shared_from_this()),
                                            kernel_, X, nullptr);
}

OpPtr InteriorProduct::fix_right(const Form& alpha) const
{
    if (!scheme_->is_bilinear()) throw TypeError(name() + ": the scheme is not linear in the vector field");
    require(alpha, form_space_, name(), "form");
    return std::make_shared<const InVectorOp>(std::static_pointer_cast<const InteriorProduct>(shared_from_this()),
                                              kernel_, alpha);
}

OpPtr InteriorProduct::linearization(const Form& X, const Form& alpha) const
{
    require(X, vector_space_, name(), "vector field");
    require(alpha, form_space_, name(), "form");
    auto self = std::static_pointer_cast<const InteriorProduct>(shared_from_this());
    if (scheme_->is_bilinear()) return std::make_shared<const InFormOp>(self, kernel_, X, nullptr);
    return std::make_shared<const InFormOp>(self, kernel_, X, &alpha);
}

std::shared_ptr<const InteriorProductAdjoint> InteriorProduct::adjoint() const
{
    if (!scheme_->is_bilinear())
        throw TypeError(name() + ": the scheme is not bilinear; use linearization(X, alpha)->pairing_adjoint()");
    return std::shared_ptr<const InteriorProductAdjoint>(
        new InteriorProductAdjoint(std::static_pointer_cast<const InteriorProduct>(shared_from_this())));
}

// ---------------------------------------------------------------- adjoint

InteriorProductAdjoint::InteriorProductAdjoint(std::shared_ptr<const InteriorProduct> primal)
    : primal_(std::move(primal)), right_(primal_->range()->dual_space()), range_(primal_->right()->dual_space())
{
}

const InteriorProduct& InteriorProductAdjoint::primal() const noexcept { return *primal_; }
const SpacePtr& InteriorProductAdjoint::left() const noexcept { return primal_->left(); }

const SpacePtr& InteriorProductAdjoint::right() const noexcept { return right_; }

const SpacePtr& InteriorProductAdjoint::range() const noexcept { return range_; }

void InteriorProductAdjoint::apply(const Form& X, const Form& beta, Form& out) const
{
    fix_left(X)->apply(beta, out);
}

OpPtr InteriorProductAdjoint::fix_left(const Form& X) const { return primal_->fix_left(X)->pairing_adjoint(); }

std::string InteriorProductAdjoint::name() const { return primal_->name() + "^dagger"; }

} // namespace declib
