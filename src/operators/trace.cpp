#include "declib/operators/trace.hpp"

#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_space_data.hpp"
#include "ir/builder.hpp"

namespace declib {

Trace::Trace(SpacePtr domain) : domain_(std::move(domain))
{
    if (domain_->is_boundary()) throw TypeError("Trace: the domain is already a boundary space");
    if (domain_->cells().complex != Complex::Primal)
        throw TypeError("Trace: forms hosted on the dual complex have no values on primal boundary cells; read their "
                        "natural boundary data with Form::boundary_values()");
    range_ = domain_->boundary_space();
}

std::shared_ptr<const Trace> Trace::create(SpacePtr domain)
{
    if (!domain) throw Error("Trace::create: null space");
    return std::shared_ptr<const Trace>(new Trace(std::move(domain)));
}

const SpacePtr& Trace::domain() const noexcept { return domain_; }

const SpacePtr& Trace::range() const noexcept { return range_; }

void Trace::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    detail::trace_into(x, y);
}

void Trace::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    detail::extend_into(y, x);
}

Mat Trace::assemble(MatType type) const
{
    const auto& d = detail::boundary_data(*range_);
    std::vector<PetscInt> cols = detail::trace_columns(d);
    std::vector<PetscInt> rows(cols.size());
    for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = d.offset + static_cast<PetscInt>(i);
    std::vector<PetscScalar> ones(cols.size(), 1);
    Mat A;
    DECLIB_PETSC(MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(domain_->dm())), &A));
    DECLIB_PETSC(MatSetSizes(A, static_cast<PetscInt>(range_->local_size()), static_cast<PetscInt>(domain_->local_size()),
                             PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(rows.size()), rows.data(), cols.data()));
    DECLIB_PETSC(MatSetValuesCOO(A, ones.data(), INSERT_VALUES));
    return A;
}

bool Trace::lower(ir::NodeBuilder& b) const { return ir::lower_layout_identity(b); }

std::string Trace::name() const { return "tr" + std::to_string(domain_->type().degree); }

} // namespace declib
