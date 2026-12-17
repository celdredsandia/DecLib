#include "declib/operators/exterior_derivative.hpp"

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "ir/builder.hpp"
#include "stag/stencil.hpp"
#include "detail/spaces.hpp"

#include "detail/petsc.hpp"
#include "forms/boundary_writer.hpp"
#include "stag/boundary.hpp"

namespace declib {

bool detail::has_data_cells(const FormSpace& V)
{
    if (V.is_boundary()) return false;
    PetscBool stag = PETSC_FALSE;
    DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(V.dm()), DMSTAG, &stag));
    if (!stag) return false;
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetBoundaryTypes(V.dm(), &bt[0], &bt[1], &bt[2]));
    for (int a = 0; a < V.manifold().dimension(); ++a)
        if (bt[a] != DM_BOUNDARY_PERIODIC) return true;
    return false;
}

namespace {

// x = S^T y with the data part of a dual-hosted x on the extended dual cells.
void stencil_transpose(const detail::StencilOp& S, bool data, const Form& y, Form& x,
                       Mat cached)
{
    DECLIB_PETSC(MatMultTranspose(cached, y.global_vec(), x.global_vec()));
    if (!data) {
        x.clear_data();
        return;
    }

    x.clear_exterior_values();
    Vec xl = x.local_vec();
    stag::detail::outside_scale(x.space().dm(), xl, 0);
    S.transpose_outside(x.space().dm(), xl, y.space().dm(), y.local_vec());
    detail::FormBoundaryWriter::mark_covector(x);
}

} // namespace

ExteriorDerivative::ExteriorDerivative(SpacePtr domain) : domain_(std::move(domain))
{
    detail::require_domain_space(*domain_, "ExteriorDerivative", "BoundaryExteriorDerivative");
    const FormType& t = domain_->type();
    const DiscreteManifold& M = domain_->manifold();
    const int n = M.dimension();
    if (t.degree >= n) throw TypeError("ExteriorDerivative: d of an n-form is zero; no (n+1)-forms exist");
    if (!t.bundle.is_trivial())
        throw TypeError("ExteriorDerivative: a " + to_string(t) +
                        " has a non-trivial bundle; use CovariantExteriorDerivative");
    if (M.topology().backend() != Backend::Stag) throw Error("ExteriorDerivative: only structured grids are supported");
    range_ = M.space(t.degree + 1, t.orientation, t.bundle);
    stencil_ = std::make_shared<const detail::StencilOp>(
        detail::exterior_derivative_stencil(n, domain_->cells().complex, t.degree, t.bundle.rank()));
    reads_data_ = detail::reads_natural_data(*domain_);
}

std::shared_ptr<const ExteriorDerivative> ExteriorDerivative::create(SpacePtr domain)
{
    if (!domain) throw Error("ExteriorDerivative::create: null space");
    return std::shared_ptr<const ExteriorDerivative>(new ExteriorDerivative(std::move(domain)));
}

const SpacePtr& ExteriorDerivative::domain() const noexcept { return domain_; }

const SpacePtr& ExteriorDerivative::range() const noexcept { return range_; }

void ExteriorDerivative::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    stencil_->apply(x, y);
}

void ExteriorDerivative::apply_transpose(const Form& y, Form& x) const
{
    stencil_transpose(*stencil_, reads_data_, y, x, cached_matrix());
}

OpPtr ExteriorDerivative::pairing_adjoint() const
{
    // Summation by parts: <d a, b> = (-1)^(k+1) <a, d b> for a k-form a,
    // exactly, since the extended dual cells carry zero boundary data.
    const int k = domain_->type().degree;
    const Scalar sign = (k % 2 == 0) ? Scalar(-1) : Scalar(1);
    return sign * OpPtr(create(range_->dual_space()));
}

Mat ExteriorDerivative::assemble(MatType type) const
{
    return stencil_->assemble(domain_->dm(), range_->dm(), type);
}

bool ExteriorDerivative::lower(ir::NodeBuilder& b) const { return ir::lower_stencil(b, *stencil_); }

std::string ExteriorDerivative::name() const { return "d" + std::to_string(domain_->type().degree); }

CovariantExteriorDerivative::CovariantExteriorDerivative(SpacePtr domain) : domain_(std::move(domain))
{
    detail::require_domain_space(*domain_, "CovariantExteriorDerivative");
    const FormType& t = domain_->type();
    const DiscreteManifold& M = domain_->manifold();
    const int n = M.dimension();
    if (t.degree >= n) throw TypeError("CovariantExteriorDerivative: no (n+1)-forms exist");
    connection_ = M.connection(t.bundle);
    if (!connection_) throw TypeError("CovariantExteriorDerivative: the manifold has no connection for the bundle of a " +
                        to_string(t));
    if (!connection_->is_trivial())
        throw Error("CovariantExteriorDerivative: connections with non-identity transport are not implemented yet");
    if (M.topology().backend() != Backend::Stag)
        throw Error("CovariantExteriorDerivative: only structured grids are supported");
    range_ = M.space(t.degree + 1, t.orientation, t.bundle);
    // Identity transport: the exterior derivative of each fiber component.
    stencil_ = std::make_shared<const detail::StencilOp>(
        detail::exterior_derivative_stencil(n, domain_->cells().complex, t.degree, t.bundle.rank()));
    reads_data_ = detail::reads_natural_data(*domain_);
}

std::shared_ptr<const CovariantExteriorDerivative> CovariantExteriorDerivative::create(SpacePtr domain)
{
    if (!domain) throw Error("CovariantExteriorDerivative::create: null space");
    return std::shared_ptr<const CovariantExteriorDerivative>(new CovariantExteriorDerivative(std::move(domain)));
}

const Connection& CovariantExteriorDerivative::connection() const noexcept { return *connection_; }

const SpacePtr& CovariantExteriorDerivative::domain() const noexcept { return domain_; }

const SpacePtr& CovariantExteriorDerivative::range() const noexcept { return range_; }

void CovariantExteriorDerivative::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    stencil_->apply(x, y);
}

void CovariantExteriorDerivative::apply_transpose(const Form& y, Form& x) const
{
    stencil_transpose(*stencil_, reads_data_, y, x, cached_matrix());
}

OpPtr CovariantExteriorDerivative::pairing_adjoint() const
{
    // <d a, b> = (-1)^(k+1) <a, d b> with b valued in the dual bundle, whose
    // trivial connection is the dual of this one.
    const int k = domain_->type().degree;
    const Scalar sign = (k % 2 == 0) ? Scalar(-1) : Scalar(1);
    return sign * OpPtr(create(range_->dual_space()));
}

bool CovariantExteriorDerivative::lower(ir::NodeBuilder& b) const { return ir::lower_stencil(b, *stencil_); }

Mat CovariantExteriorDerivative::assemble(MatType type) const
{
    return stencil_->assemble(domain_->dm(), range_->dm(), type);
}

std::string CovariantExteriorDerivative::name() const
{
    return "d_nabla" + std::to_string(domain_->type().degree);
}

} // namespace declib
