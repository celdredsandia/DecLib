#include "declib/operators/essential.hpp"

#include <vector>

#include "declib/core/error.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_space_data.hpp"

namespace declib {

namespace {

// diag(mask), with mask 0 on the constrained dofs and 1 elsewhere.
class BoundaryProjection final : public LinearOperator {
public:
    BoundaryProjection(SpacePtr space, const std::vector<BoundaryRegion>& regions) : space_(std::move(space))
    {
        if (!space_) throw Error("boundary_projection: null space");
        Form ones = space_->zeros();
        ones.fill(1);
        DECLIB_PETSC(VecDuplicate(ones.global_vec(), &mask_));
        DECLIB_PETSC(VecCopy(ones.global_vec(), mask_));
        for (const auto& r : regions) {
            IS is = space_->boundary_indices(r); // throws TypeError on dual-hosted spaces
            const PetscErrorCode ierr = VecISSet(mask_, is, 0);
            ISDestroy(&is);
            if (ierr) detail::throw_petsc(ierr, "VecISSet", __FILE__, __LINE__);
        }
    }
    ~BoundaryProjection() override { VecDestroy(&mask_); }

    const SpacePtr& domain() const noexcept override { return space_; }
    const SpacePtr& range() const noexcept override { return space_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(VecPointwiseMult(y.global_vec(), x.global_vec(), mask_));
    }
    void apply_transpose(const Form& y, Form& x) const override { apply(y, x); }
    Mat assemble(MatType type) const override
    {
        PetscInt lo, hi;
        DECLIB_PETSC(VecGetOwnershipRange(mask_, &lo, &hi));
        std::vector<PetscInt> idx(static_cast<std::size_t>(hi - lo));
        for (PetscInt i = lo; i < hi; ++i) idx[static_cast<std::size_t>(i - lo)] = i;
        std::vector<PetscScalar> values(idx.size());
        const PetscScalar* m;
        DECLIB_PETSC(VecGetArrayRead(mask_, &m));
        for (std::size_t i = 0; i < values.size(); ++i) values[i] = m[i];
        DECLIB_PETSC(VecRestoreArrayRead(mask_, &m));
        Mat A;
        DECLIB_PETSC(MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(mask_)), &A));
        DECLIB_PETSC(MatSetSizes(A, hi - lo, hi - lo, PETSC_DETERMINE, PETSC_DETERMINE));
        DECLIB_PETSC(MatSetType(A, type));
        DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(idx.size()), idx.data(), idx.data()));
        DECLIB_PETSC(MatSetValuesCOO(A, values.data(), INSERT_VALUES));
        return A;
    }
    bool is_diagonal() const noexcept override { return true; }
    std::string name() const override { return "P_boundary"; }

private:
    SpacePtr space_;
    Vec mask_ = nullptr;
};

} // namespace

OpPtr boundary_projection(SpacePtr space, const std::vector<BoundaryRegion>& regions)
{
    return std::make_shared<const BoundaryProjection>(std::move(space), regions);
}

void apply_essential(const FormSpace& space, Mat A, Form& x, Form& b)
{
    if (!x.space().same_type_as(space) || !b.space().same_type_as(space))
        throw TypeError("apply_essential: x and b must belong to the constrained space");
    for (const auto& cond : space.essential_conditions()) {
        IS is = space.boundary_indices(cond.region);
        if (cond.value || cond.boundary_value) {
            // Prescribed values: the de Rham map of the condition's function,
            // or the boundary form extended by zero into the domain.
            Form g = x.space_ptr()->zeros();
            if (cond.value)
                g = space.from_function(*cond.value, cond.kind);
            else
                detail::extend_into(*cond.boundary_value, g);
            Vec sub;
            DECLIB_PETSC(VecGetSubVector(g.global_vec(), is, &sub));
            DECLIB_PETSC(VecISCopy(x.global_vec(), is, SCATTER_FORWARD, sub));
            DECLIB_PETSC(VecRestoreSubVector(g.global_vec(), is, &sub));
        } else {
            DECLIB_PETSC(VecISSet(x.global_vec(), is, 0));
        }
        // Keeps A symmetric: zero rows and columns, unit diagonal, and move
        // the known values to the right-hand side.
        DECLIB_PETSC(MatZeroRowsColumnsIS(A, is, 1, x.global_vec(), b.global_vec()));
        DECLIB_PETSC(ISDestroy(&is));
    }
}

} // namespace declib
