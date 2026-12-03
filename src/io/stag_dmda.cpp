#include "io/stag_dmda.hpp"

#include <algorithm>
#include <vector>

#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"

namespace declib::io::detail {

namespace {

struct Grid {
    int dim = 0;
    PetscInt N[3] = {1, 1, 1};
    DMBoundaryType bt[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
};

Grid grid_of(DM stag)
{
    Grid g;
    PetscInt d;
    DECLIB_PETSC(DMGetDimension(stag, &d));
    g.dim = static_cast<int>(d);
    DECLIB_PETSC(DMStagGetGlobalSizes(stag, &g.N[0], &g.N[1], &g.N[2]));
    DECLIB_PETSC(DMStagGetBoundaryTypes(stag, &g.bt[0], &g.bt[1], &g.bt[2]));
    return g;
}

// Slots of components [0, dof) of the stratum in the DMStag.
std::vector<PetscInt> slots(DM stag, unsigned axes, int dim, PetscInt dof)
{
    const DMStagStencilLocation loc = stag::detail::location_of(axes, dim);
    std::vector<PetscInt> s(static_cast<std::size_t>(dof));
    for (PetscInt c = 0; c < dof; ++c) DECLIB_PETSC(DMStagGetLocationSlot(stag, loc, c, &s[static_cast<std::size_t>(c)]));
    return s;
}

PetscInt dmda_dof(DM da)
{
    PetscInt dof;
    DECLIB_PETSC(DMDAGetDof(da, &dof));
    return dof;
}

} // namespace

DM create_stratum_dmda(DM stag, unsigned axes, int dim, PetscInt dof)
{
    const Grid g = grid_of(stag);
    PetscInt nr[3] = {1, 1, 1};
    const PetscInt* lr[3] = {nullptr, nullptr, nullptr};
    DECLIB_PETSC(DMStagGetNumRanks(stag, &nr[0], &nr[1], &nr[2]));
    DECLIB_PETSC(DMStagGetOwnershipRanges(stag, &lr[0], &lr[1], &lr[2]));
    std::vector<PetscInt> l[3];
    PetscInt N[3];
    for (int a = 0; a < dim; ++a) {
        l[a].assign(lr[a], lr[a] + nr[a]);
        N[a] = g.N[a];
        if (!((axes >> a) & 1u)) {
            l[a].back() += 1;
            N[a] += 1;
        }
    }
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(stag));
    DM da = nullptr;
    if (dim == 1) {
        DECLIB_PETSC(DMDACreate1d(comm, g.bt[0], N[0], dof, 0, l[0].data(), &da));
    } else if (dim == 2) {
        DECLIB_PETSC(DMDACreate2d(comm, g.bt[0], g.bt[1], DMDA_STENCIL_BOX, N[0], N[1], nr[0], nr[1], dof, 0,
                                  l[0].data(), l[1].data(), &da));
    } else {
        DECLIB_PETSC(DMDACreate3d(comm, g.bt[0], g.bt[1], g.bt[2], DMDA_STENCIL_BOX, N[0], N[1], N[2], nr[0], nr[1],
                                  nr[2], dof, 0, l[0].data(), l[1].data(), l[2].data(), &da));
    }
    DECLIB_PETSC(DMSetUp(da));
    return da;
}

void stag_to_dmda(DM stag, Vec stag_local, unsigned axes, int dim, DM da, Vec da_global)
{
    const PetscInt dof = dmda_dof(da);
    const auto s = slots(stag, axes, dim, dof);
    PetscInt xs[3] = {0, 0, 0}, xm[3] = {1, 1, 1};
    DECLIB_PETSC(DMDAGetCorners(da, &xs[0], &xs[1], &xs[2], &xm[0], &xm[1], &xm[2]));
    if (dim == 1) {
        PetscScalar **src, **dst;
        DECLIB_PETSC(DMStagVecGetArrayRead(stag, stag_local, &src));
        DECLIB_PETSC(DMDAVecGetArrayDOF(da, da_global, &dst));
        for (PetscInt i = xs[0]; i < xs[0] + xm[0]; ++i)
            for (PetscInt c = 0; c < dof; ++c) dst[i][c] = src[i][s[static_cast<std::size_t>(c)]];
        DECLIB_PETSC(DMDAVecRestoreArrayDOF(da, da_global, &dst));
        DECLIB_PETSC(DMStagVecRestoreArrayRead(stag, stag_local, &src));
    } else if (dim == 2) {
        PetscScalar ***src, ***dst;
        DECLIB_PETSC(DMStagVecGetArrayRead(stag, stag_local, &src));
        DECLIB_PETSC(DMDAVecGetArrayDOF(da, da_global, &dst));
        for (PetscInt j = xs[1]; j < xs[1] + xm[1]; ++j)
            for (PetscInt i = xs[0]; i < xs[0] + xm[0]; ++i)
                for (PetscInt c = 0; c < dof; ++c) dst[j][i][c] = src[j][i][s[static_cast<std::size_t>(c)]];
        DECLIB_PETSC(DMDAVecRestoreArrayDOF(da, da_global, &dst));
        DECLIB_PETSC(DMStagVecRestoreArrayRead(stag, stag_local, &src));
    } else {
        PetscScalar ****src, ****dst;
        DECLIB_PETSC(DMStagVecGetArrayRead(stag, stag_local, &src));
        DECLIB_PETSC(DMDAVecGetArrayDOF(da, da_global, &dst));
        for (PetscInt k = xs[2]; k < xs[2] + xm[2]; ++k)
            for (PetscInt j = xs[1]; j < xs[1] + xm[1]; ++j)
                for (PetscInt i = xs[0]; i < xs[0] + xm[0]; ++i)
                    for (PetscInt c = 0; c < dof; ++c) dst[k][j][i][c] = src[k][j][i][s[static_cast<std::size_t>(c)]];
        DECLIB_PETSC(DMDAVecRestoreArrayDOF(da, da_global, &dst));
        DECLIB_PETSC(DMStagVecRestoreArrayRead(stag, stag_local, &src));
    }
}

void dmda_to_stag(DM da, Vec da_global, DM stag, unsigned axes, int dim, Vec stag_local)
{
    const Grid g = grid_of(stag);
    const PetscInt dof = dmda_dof(da);
    const auto s = slots(stag, axes, dim, dof);
    PetscInt xs[3] = {0, 0, 0}, xm[3] = {1, 1, 1};
    DECLIB_PETSC(DMDAGetCorners(da, &xs[0], &xs[1], &xs[2], &xm[0], &xm[1], &xm[2]));
    // Skip the plane that repeats plane 0 on periodic axes.
    PetscInt hi[3];
    for (int a = 0; a < 3; ++a) {
        hi[a] = xs[a] + xm[a];
        if (a < dim && g.bt[a] == DM_BOUNDARY_PERIODIC && !((axes >> a) & 1u)) hi[a] = std::min(hi[a], g.N[a]);
    }
    if (dim == 1) {
        PetscScalar **dst, **src;
        DECLIB_PETSC(DMStagVecGetArray(stag, stag_local, &dst));
        DECLIB_PETSC(DMDAVecGetArrayDOFRead(da, da_global, &src));
        for (PetscInt i = xs[0]; i < hi[0]; ++i)
            for (PetscInt c = 0; c < dof; ++c) dst[i][s[static_cast<std::size_t>(c)]] = src[i][c];
        DECLIB_PETSC(DMDAVecRestoreArrayDOFRead(da, da_global, &src));
        DECLIB_PETSC(DMStagVecRestoreArray(stag, stag_local, &dst));
    } else if (dim == 2) {
        PetscScalar ***dst, ***src;
        DECLIB_PETSC(DMStagVecGetArray(stag, stag_local, &dst));
        DECLIB_PETSC(DMDAVecGetArrayDOFRead(da, da_global, &src));
        for (PetscInt j = xs[1]; j < hi[1]; ++j)
            for (PetscInt i = xs[0]; i < hi[0]; ++i)
                for (PetscInt c = 0; c < dof; ++c) dst[j][i][s[static_cast<std::size_t>(c)]] = src[j][i][c];
        DECLIB_PETSC(DMDAVecRestoreArrayDOFRead(da, da_global, &src));
        DECLIB_PETSC(DMStagVecRestoreArray(stag, stag_local, &dst));
    } else {
        PetscScalar ****dst, ****src;
        DECLIB_PETSC(DMStagVecGetArray(stag, stag_local, &dst));
        DECLIB_PETSC(DMDAVecGetArrayDOFRead(da, da_global, &src));
        for (PetscInt k = xs[2]; k < hi[2]; ++k)
            for (PetscInt j = xs[1]; j < hi[1]; ++j)
                for (PetscInt i = xs[0]; i < hi[0]; ++i)
                    for (PetscInt c = 0; c < dof; ++c) dst[k][j][i][s[static_cast<std::size_t>(c)]] = src[k][j][i][c];
        DECLIB_PETSC(DMDAVecRestoreArrayDOFRead(da, da_global, &src));
        DECLIB_PETSC(DMStagVecRestoreArray(stag, stag_local, &dst));
    }
}

} // namespace declib::io::detail
