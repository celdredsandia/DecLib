#include "declib/operators/essential.hpp"

#include <algorithm>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_space_data.hpp"
#include "ir/builder.hpp"
#include "operators/frozen_extrusion.hpp"

namespace declib {

namespace {

// diag(mask), with mask 0 on the constrained dofs and 1 elsewhere.
class BoundaryProjection final : public LinearOperator, public detail::FixedLinear {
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
    // y = mask x on every value (the mask a coefficient field).
    bool lower(ir::NodeBuilder& b) const override { return ir::lower_diagonal(b, mask_, "essential boundary mask"); }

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

namespace {

// Write the prescribed values of the conditions of `space` into x.
void write_essential_values(const FormSpace& space, Form& x)
{
    for (const auto& cond : space.essential_conditions()) {
        IS is = space.boundary_indices(cond.region);
        if (cond.value || cond.boundary_value) {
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
        DECLIB_PETSC(ISDestroy(&is));
    }
}

} // namespace

void set_essential_values(const FormSpace& space, Form& x)
{
    if (!x.space().same_type_as(space)) throw TypeError("set_essential_values: x must belong to the constrained space");
    write_essential_values(space, x);
}

void set_essential_values(const MultiFormSpace& space, MultiForm& x)
{
    if (!x.space().same_type_as(space))
        throw TypeError("set_essential_values: x must belong to the constrained multi-form space");
    for (std::size_t i = 0; i < space.size(); ++i) write_essential_values(*space.component(i), x[i]);
}

bool has_natural_values(const FormSpace& space) noexcept
{
    return !space.is_boundary() && space.cells().complex == Complex::Dual && !space.natural_conditions().empty();
}

bool has_natural_values(const MultiFormSpace& space) noexcept
{
    for (std::size_t i = 0; i < space.size(); ++i)
        if (has_natural_values(*space.component(i))) return true;
    return false;
}

void set_natural_values(const FormSpace& space, Form& x)
{
    if (!x.space().same_type_as(space)) throw TypeError("set_natural_values: x must belong to the space");
    if (!has_natural_values(space)) return;
    for (const auto& c : space.natural_conditions()) {
        if (c.value)
            x.set_boundary_values(c.region, *c.value, c.kind);
        else // zero data; any kind that fits the type reads the zero function as zero
            x.set_boundary_values(
                c.region, [](std::span<const Real>, std::span<Scalar> v) { std::fill(v.begin(), v.end(), Scalar(0)); },
                space.type().degree == 1 && space.manifold().dimension() == 2 ? FieldKind::OneForm
                                                                               : FieldKind::Components);
    }
}

void set_natural_values(const MultiFormSpace& space, MultiForm& x)
{
    if (!x.space().same_type_as(space))
        throw TypeError("set_natural_values: x must belong to the multi-form space");
    for (std::size_t i = 0; i < space.size(); ++i) set_natural_values(*space.component(i), x[i]);
}

namespace {

// The union of the indices constrained by the conditions of `space`, in its
// own global numbering (owned by this rank).
IS constrained_indices(const FormSpace& space)
{
    std::vector<PetscInt> idx;
    for (const auto& cond : space.essential_conditions()) {
        IS is = space.boundary_indices(cond.region);
        PetscInt n;
        const PetscInt* p;
        DECLIB_PETSC(ISGetLocalSize(is, &n));
        DECLIB_PETSC(ISGetIndices(is, &p));
        idx.insert(idx.end(), p, p + n);
        DECLIB_PETSC(ISRestoreIndices(is, &p));
        DECLIB_PETSC(ISDestroy(&is));
    }
    std::sort(idx.begin(), idx.end());
    idx.erase(std::unique(idx.begin(), idx.end()), idx.end());
    IS out;
    DECLIB_PETSC(ISCreateGeneral(PetscObjectComm(reinterpret_cast<PetscObject>(space.dm())),
                                 static_cast<PetscInt>(idx.size()), idx.data(), PETSC_COPY_VALUES, &out));
    return out;
}

// MATNEST has no MatZeroRowsColumns: eliminate block by block. With C the
// constrained dofs of component i and x_C their values, every block column
// i moves A_ki x_C to b_k, then rows C of the blocks of row i and columns C
// of the blocks of column i are zeroed, with a unit diagonal in block (i, i).
void apply_essential_nest(const MultiFormSpace& space, Mat A, MultiForm& x, MultiForm& b)
{
    const std::size_t m = space.size();
    std::vector<IS> C(m, nullptr);
    std::vector<bool> any(m, false);
    for (std::size_t i = 0; i < m; ++i) {
        C[i] = constrained_indices(*space.component(i));
        PetscInt n;
        DECLIB_PETSC(ISGetSize(C[i], &n));
        any[i] = n > 0;
    }
    auto sub = [&](std::size_t r, std::size_t c) {
        Mat s;
        DECLIB_PETSC(MatNestGetSubMat(A, static_cast<PetscInt>(r), static_cast<PetscInt>(c), &s));
        return s;
    };
    // Known values to the right-hand side, with the original blocks.
    for (std::size_t i = 0; i < m; ++i) {
        if (!any[i]) continue;
        Form xc = space.component(i)->zeros();
        Vec v;
        DECLIB_PETSC(VecGetSubVector(x[i].global_vec(), C[i], &v));
        DECLIB_PETSC(VecISCopy(xc.global_vec(), C[i], SCATTER_FORWARD, v));
        DECLIB_PETSC(VecRestoreSubVector(x[i].global_vec(), C[i], &v));
        for (std::size_t k = 0; k < m; ++k) {
            Mat Aki = sub(k, i);
            if (!Aki) continue;
            Form t = space.component(k)->zeros();
            DECLIB_PETSC(MatMult(Aki, xc.global_vec(), t.global_vec()));
            b[k].axpy(-1, t);
        }
    }
    // Zero rows and columns.
    for (std::size_t i = 0; i < m; ++i) {
        if (!any[i]) continue;
        Form keep = space.component(i)->zeros();
        keep.fill(1);
        DECLIB_PETSC(VecISSet(keep.global_vec(), C[i], 0));
        for (std::size_t k = 0; k < m; ++k) {
            Mat Aki = sub(k, i);
            if (Aki && k != i) DECLIB_PETSC(MatDiagonalScale(Aki, nullptr, keep.global_vec()));
            Mat Aik = sub(i, k);
            if (Aik && k != i) DECLIB_PETSC(MatZeroRowsIS(Aik, C[i], 0, nullptr, nullptr));
        }
        Mat Aii = sub(i, i);
        if (Aii) {
            DECLIB_PETSC(MatZeroRowsColumnsIS(Aii, C[i], 1, nullptr, nullptr));
        } else {
            // A zero diagonal block becomes the unit diagonal on C.
            Form d = space.component(i)->zeros();
            DECLIB_PETSC(VecISSet(d.global_vec(), C[i], 1));
            Mat D = diagonal(std::move(d))->assemble(MATAIJKOKKOS);
            DECLIB_PETSC(MatNestSetSubMat(A, static_cast<PetscInt>(i), static_cast<PetscInt>(i), D));
            DECLIB_PETSC(MatDestroy(&D));
        }
        // b_C = x_C.
        Vec v;
        DECLIB_PETSC(VecGetSubVector(x[i].global_vec(), C[i], &v));
        DECLIB_PETSC(VecISCopy(b[i].global_vec(), C[i], SCATTER_FORWARD, v));
        DECLIB_PETSC(VecRestoreSubVector(x[i].global_vec(), C[i], &v));
    }
    for (IS& is : C) ISDestroy(&is);
    DECLIB_PETSC(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
    DECLIB_PETSC(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
}

} // namespace

void apply_essential(const MultiFormSpace& space, Mat A, MultiForm& x, MultiForm& b)
{
    if (!x.space().same_type_as(space) || !b.space().same_type_as(space))
        throw TypeError("apply_essential: x and b must belong to the constrained multi-form space");
    for (std::size_t i = 0; i < space.size(); ++i) write_essential_values(*space.component(i), x[i]);
    PetscBool nest;
    DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(A), MATNEST, &nest));
    if (nest) {
        apply_essential_nest(space, A, x, b);
        return;
    }
    IS is = space.essential_is();
    const PetscErrorCode ierr = MatZeroRowsColumnsIS(A, is, 1, x.global_vec(), b.global_vec());
    ISDestroy(&is);
    if (ierr) detail::throw_petsc(ierr, "MatZeroRowsColumnsIS", __FILE__, __LINE__);
}

} // namespace declib
