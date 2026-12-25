/* Check: a DM type can be registered from outside PETSc with the installed
   private header, the way DecLib would carry the extruded DMStag until a
   PETSc release has it. */
#include <petsc/private/dmimpl.h>
#include <petscdmstag.h>

typedef struct {
  DM       base;
  PetscInt layers;
} DM_Demo;

static PetscErrorCode DMCreateGlobalVector_Demo(DM dm, Vec *v)
{
  DM_Demo *d = (DM_Demo *)dm->data;
  PetscInt n;

  PetscFunctionBegin;
  PetscCall(DMStagGetEntries(d->base, &n));
  PetscCall(VecCreateMPI(PetscObjectComm((PetscObject)dm), n * d->layers, PETSC_DETERMINE, v));
  PetscCall(VecSetDM(*v, dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMDestroy_Demo(DM dm)
{
  DM_Demo *d = (DM_Demo *)dm->data;

  PetscFunctionBegin;
  PetscCall(DMDestroy(&d->base));
  PetscCall(PetscFree(dm->data));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMCreate_Demo(DM dm)
{
  DM_Demo *d;

  PetscFunctionBegin;
  PetscCall(PetscNew(&d));
  dm->data                    = d;
  dm->ops->createglobalvector = DMCreateGlobalVector_Demo;
  dm->ops->destroy            = DMDestroy_Demo;
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM       base, dm;
  Vec      v;
  PetscInt N;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  PetscCall(DMRegister("demoextruded", DMCreate_Demo));
  PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, 4, 4, PETSC_DECIDE, PETSC_DECIDE, 1, 1, 1, DMSTAG_STENCIL_BOX, 1, NULL, NULL, &base));
  PetscCall(DMSetUp(base));
  PetscCall(DMCreate(PETSC_COMM_WORLD, &dm));
  PetscCall(DMSetType(dm, "demoextruded"));
  ((DM_Demo *)dm->data)->base   = base;
  ((DM_Demo *)dm->data)->layers = 3;
  PetscCall(DMSetDimension(dm, 3));
  PetscCall(DMCreateGlobalVector(dm, &v));
  PetscCall(VecGetSize(v, &N));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "registered type, global vector of %" PetscInt_FMT " values: %s\n", N, N == 4 * 4 * 4 * 3 ? "ok" : "FAILED"));
  PetscCall(VecDestroy(&v));
  PetscCall(DMDestroy(&dm));
  PetscCall(PetscFinalize());
  return 0;
}
