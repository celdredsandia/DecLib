// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "forms/boundary_grid.hpp"

#include <memory>
#include <vector>

#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_space_data.hpp"

namespace declib::detail {

namespace {

using MemSpace = Kokkos::DefaultExecutionSpace::memory_space;
using Entries = Kokkos::View<PetscInt*, MemSpace>;

// The entries of the owned part of the grid space's global vector that hold the values of B, in their order.
const Entries& entries_of(const BoundaryFormSpace::Data& d)
{
    if (!d.grid_entries) {
        const std::vector<PetscInt> at = value_columns(d, d.grid->dm());
        Vec g;
        PetscInt first;
        DECLIB_PETSC(DMGetGlobalVector(d.grid->dm(), &g));
        DECLIB_PETSC(VecGetOwnershipRange(g, &first, nullptr));
        DECLIB_PETSC(DMRestoreGlobalVector(d.grid->dm(), &g));
        auto e = std::make_shared<Entries>("declib boundary entries", at.size());
        const auto h = Kokkos::create_mirror_view(*e);
        for (std::size_t i = 0; i < at.size(); ++i) h(i) = at[i] - first;
        Kokkos::deep_copy(*e, h);
        d.grid_entries = std::move(e);
    }
    return *std::static_pointer_cast<const Entries>(d.grid_entries);
}

} // namespace

const SpacePtr& boundary_grid_space(const FormSpace& B) { return boundary_data(B).grid; }

void spread_boundary(const FormSpace& B, Vec packed, Vec local)
{
    const auto& d = boundary_data(B);
    const Entries at = entries_of(d);
    DM dm = d.grid->dm();
    Vec g;
    DECLIB_PETSC(DMGetGlobalVector(dm, &g));
    DECLIB_PETSC(VecSet(g, 0));
    {
        Kokkos::View<const PetscScalar*, MemSpace> x;
        Kokkos::View<PetscScalar*, MemSpace> y;
        DECLIB_PETSC(VecGetKokkosView(packed, &x));
        DECLIB_PETSC(VecGetKokkosView(g, &y));
        Kokkos::parallel_for(
            "declib spread boundary", at.extent(0), KOKKOS_LAMBDA(const std::size_t i) { y(at(i)) = x(i); });
        Kokkos::fence();
        DECLIB_PETSC(VecRestoreKokkosView(g, &y));
        DECLIB_PETSC(VecRestoreKokkosView(packed, &x));
    }
    DECLIB_PETSC(DMGlobalToLocal(dm, g, INSERT_VALUES, local));
    DECLIB_PETSC(DMRestoreGlobalVector(dm, &g));
}

void gather_boundary(const FormSpace& B, Vec global, Vec packed)
{
    const Entries at = entries_of(boundary_data(B));
    Kokkos::View<const PetscScalar*, MemSpace> x;
    Kokkos::View<PetscScalar*, MemSpace> y;
    DECLIB_PETSC(VecGetKokkosView(global, &x));
    DECLIB_PETSC(VecGetKokkosViewWrite(packed, &y));
    Kokkos::parallel_for(
        "declib gather boundary", at.extent(0), KOKKOS_LAMBDA(const std::size_t i) { y(i) = x(at(i)); });
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosViewWrite(packed, &y));
    DECLIB_PETSC(VecRestoreKokkosView(global, &x));
}

} // namespace declib::detail
