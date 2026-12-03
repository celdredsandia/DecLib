// Internal: natural-ordered DMDA views of one stratum of a DMStag vector, the
// layout CheckpointFile writes with PETSc's DMDA HDF5 VecView/VecLoad.
//
// The DMDA has the layout of DMStagVecSplitToDMDA: the DMStag's
// decomposition, with one extra point on the last rank along every axis the
// stratum does not extend along (N + 1 points there). On a non-periodic axis
// that last plane holds real cells; on a periodic axis it repeats plane 0.
// Unlike DMStagVecSplitToDMDA, which leaves that repeated plane zero, the
// copy here fills it with the periodic image, so a dataset of vertex values
// is closed in every direction. PETSc's version is not used because its copy
// reads one value per call and allocates on every one.
#pragma once

#include <petscdmda.h>
#include <petscdmstag.h>

namespace declib::io::detail {

// A DMDA matching the stratum with axis mask `axes` (in dimension `dim`) of
// the DMStag `stag`, with `dof` components and stencil width 0. Owned by the caller.
[[nodiscard]] DM create_stratum_dmda(DM stag, unsigned axes, int dim, PetscInt dof);

// Copy components [0, dof) of the stratum `axes` from the ghosted local
// DMStag vector `stag_local` into the DMDA global vector `da_global`.
void stag_to_dmda(DM stag, Vec stag_local, unsigned axes, int dim, DM da, Vec da_global);

// Copy the owned values of the DMDA global vector back into the stratum of
// the local DMStag vector `stag_local` (the repeated periodic plane is skipped).
void dmda_to_stag(DM da, Vec da_global, DM stag, unsigned axes, int dim, Vec stag_local);

} // namespace declib::io::detail
