#include "declib/forms/global_space.hpp"

#include <string>

#include <petscdmshell.h>

#include "declib/core/error.hpp"
#include "declib/forms/form.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "detail/petsc.hpp"

namespace declib {

namespace {

FormType global_type(int k) { return FormType{0, Orientation::Straight, k == 1 ? Bundle::scalar() : Bundle::trivial(k)}; }

MPI_Comm comm_of(const DiscreteManifold& M) { return M.topology().comm(); }

} // namespace

GlobalSpace::GlobalSpace(std::shared_ptr<const DiscreteManifold> manifold, int k)
    : FormSpace(std::move(manifold), global_type(k)), k_(k)
{
    const MPI_Comm comm = comm_of(this->manifold());
    PetscMPIInt rank;
    DECLIB_PETSC(MPI_Comm_rank(comm, &rank));
    const PetscInt nl = rank == 0 ? k : 0;
    Vec g, l;
    DECLIB_PETSC(VecCreate(comm, &g));
    DECLIB_PETSC(VecSetSizes(g, nl, k));
    DECLIB_PETSC(VecSetType(g, VECKOKKOS));
    DECLIB_PETSC(VecCreate(PETSC_COMM_SELF, &l));
    DECLIB_PETSC(VecSetSizes(l, k, k));
    DECLIB_PETSC(VecSetType(l, VECKOKKOS));
    // Global to local: every rank reads all k values. Local to global: every rank sends all k values to
    // rank 0 (ADD_VALUES sums them; INSERT_VALUES keeps one of the equal copies).
    IS all, local;
    DECLIB_PETSC(ISCreateStride(PETSC_COMM_SELF, k, 0, 1, &all));
    DECLIB_PETSC(ISCreateStride(PETSC_COMM_SELF, k, 0, 1, &local));
    VecScatter gtol, ltog;
    DECLIB_PETSC(VecScatterCreate(g, all, l, local, &gtol));
    DECLIB_PETSC(VecScatterCreate(l, local, g, all, &ltog));
    DECLIB_PETSC(DMShellCreate(comm, &dm_));
    DECLIB_PETSC(DMShellSetGlobalVector(dm_, g));
    DECLIB_PETSC(DMShellSetLocalVector(dm_, l));
    DECLIB_PETSC(DMShellSetGlobalToLocalVecScatter(dm_, gtol));
    DECLIB_PETSC(DMShellSetLocalToGlobalVecScatter(dm_, ltog));
    DECLIB_PETSC(VecScatterDestroy(&gtol));
    DECLIB_PETSC(VecScatterDestroy(&ltog));
    DECLIB_PETSC(ISDestroy(&all));
    DECLIB_PETSC(ISDestroy(&local));
    DECLIB_PETSC(VecDestroy(&l));
    DECLIB_PETSC(VecDestroy(&g));
}

std::shared_ptr<const GlobalSpace> GlobalSpace::create(std::shared_ptr<const DiscreteManifold> manifold, int k)
{
    if (!manifold) throw Error("GlobalSpace::create: null manifold");
    if (k < 1) throw TypeError("GlobalSpace::create: needs at least one number, got " + std::to_string(k));
    return std::shared_ptr<const GlobalSpace>(new GlobalSpace(std::move(manifold), k));
}

GlobalSpace::~GlobalSpace() { DMDestroy(&dm_); }

DM GlobalSpace::dm() const noexcept { return dm_; }

std::size_t GlobalSpace::local_size() const
{
    PetscMPIInt rank;
    DECLIB_PETSC(MPI_Comm_rank(PetscObjectComm(reinterpret_cast<PetscObject>(dm_)), &rank));
    return rank == 0 ? static_cast<std::size_t>(k_) : 0;
}

PetscInt GlobalSpace::global_size() const { return k_; }

IS GlobalSpace::boundary_indices(const BoundaryRegion&) const
{
    throw TypeError("GlobalSpace::boundary_indices: a global space holds numbers and has no boundary");
}

SpacePtr GlobalSpace::clone_with(std::vector<EssentialCondition>, std::vector<NaturalCondition>) const
{
    throw TypeError("GlobalSpace: a global space holds numbers and takes no boundary conditions");
}

void GlobalSpace::validate_region(const BoundaryRegion&) const
{
    throw TypeError("GlobalSpace: a global space holds numbers and has no boundary");
}

void GlobalSpace::de_rham(const FormFunction&, Form&, Quadrature) const
{
    throw TypeError("GlobalSpace::from_function: a global space holds numbers, not fields; use GlobalSpace::form()");
}

Form GlobalSpace::form(std::span<const Scalar> values) const
{
    if (static_cast<int>(values.size()) != k_)
        throw TypeError("GlobalSpace::form: expected " + std::to_string(k_) + " values, got " +
                        std::to_string(values.size()));
    Form f = zeros();
    // Every rank takes the array (empty off rank 0), so the vector's state changes on every rank and
    // the next refresh of the local vector is collective.
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(f.global_vec(), &a));
    if (local_size() > 0)
        for (int j = 0; j < k_; ++j) a[j] = values[static_cast<std::size_t>(j)];
    DECLIB_PETSC(VecRestoreArray(f.global_vec(), &a));
    return f;
}

std::vector<Scalar> GlobalSpace::values(const Form& f) const
{
    if (!f.space().same_type_as(*this)) throw TypeError("GlobalSpace::values: the form is in another space");
    std::vector<Scalar> out(static_cast<std::size_t>(k_));
    Vec l;
    DECLIB_PETSC(DMGetLocalVector(dm_, &l));
    DECLIB_PETSC(DMGlobalToLocal(dm_, f.global_vec(), INSERT_VALUES, l));
    const PetscScalar* a;
    DECLIB_PETSC(VecGetArrayRead(l, &a));
    for (int j = 0; j < k_; ++j) out[static_cast<std::size_t>(j)] = a[j];
    DECLIB_PETSC(VecRestoreArrayRead(l, &a));
    DECLIB_PETSC(DMRestoreLocalVector(dm_, &l));
    return out;
}

} // namespace declib
