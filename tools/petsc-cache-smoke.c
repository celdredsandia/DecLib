/*
 * Smoke test for the extra packages in the PETSc cache (see
 * .github/workflows/petsc-cache.yml): SLEPc, MUMPS, hypre and HDF5.
 *
 * Builds the 1D Dirichlet Laplacian tridiag(-1, 2, -1) of size n, computes
 * its smallest eigenvalues with SLEPc by shift-invert around 0 using a MUMPS
 * LU factorization, compares them with 2 - 2 cos(k pi / (n + 1)), then solves
 * A x = b with CG preconditioned by hypre BoomerAMG, and writes the solution
 * to an HDF5 file and reads it back. Exits nonzero on failure.
 *
 *   mpicc -o smoke tools/petsc-cache-smoke.c $(pkg-config --cflags --libs slepc) -lm
 *   mpiexec -n 2 ./smoke
 */
#include <petscviewerhdf5.h>
#include <slepceps.h>

int main(int argc, char** argv)
{
    Mat         A;
    EPS         eps;
    ST          st;
    KSP         ksp;
    PC          pc;
    Vec         x, b;
    PetscInt    n = 200, nev = 4, nconv, Istart, Iend, its;
    PetscReal   err_max = 0;
    PetscBool   ok      = PETSC_TRUE;
    KSPConvergedReason reason;

    PetscCall(SlepcInitialize(&argc, &argv, NULL, NULL));

    PetscCall(MatCreate(PETSC_COMM_WORLD, &A));
    PetscCall(MatSetSizes(A, PETSC_DECIDE, PETSC_DECIDE, n, n));
    PetscCall(MatSetType(A, MATAIJ));
    PetscCall(MatSetUp(A));
    PetscCall(MatGetOwnershipRange(A, &Istart, &Iend));
    for (PetscInt i = Istart; i < Iend; ++i) {
        if (i > 0) PetscCall(MatSetValue(A, i, i - 1, -1.0, INSERT_VALUES));
        if (i < n - 1) PetscCall(MatSetValue(A, i, i + 1, -1.0, INSERT_VALUES));
        PetscCall(MatSetValue(A, i, i, 2.0, INSERT_VALUES));
    }
    PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));

    /* SLEPc + MUMPS: shift-invert around 0. */
    PetscCall(EPSCreate(PETSC_COMM_WORLD, &eps));
    PetscCall(EPSSetOperators(eps, A, NULL));
    PetscCall(EPSSetProblemType(eps, EPS_HEP));
    PetscCall(EPSSetDimensions(eps, nev, PETSC_DETERMINE, PETSC_DETERMINE));
    PetscCall(EPSSetTarget(eps, 0.0));
    PetscCall(EPSSetWhichEigenpairs(eps, EPS_TARGET_MAGNITUDE));
    PetscCall(EPSSetTolerances(eps, 1e-12, PETSC_DETERMINE));
    PetscCall(EPSGetST(eps, &st));
    PetscCall(STSetType(st, STSINVERT));
    PetscCall(STGetKSP(st, &ksp));
    PetscCall(KSPSetType(ksp, KSPPREONLY));
    PetscCall(KSPGetPC(ksp, &pc));
    PetscCall(PCSetType(pc, PCLU));
    PetscCall(PCFactorSetMatSolverType(pc, MATSOLVERMUMPS));
    PetscCall(EPSSetFromOptions(eps));
    PetscCall(EPSSolve(eps));
    PetscCall(EPSGetConverged(eps, &nconv));
    if (nconv < nev) ok = PETSC_FALSE;
    for (PetscInt k = 0; k < PetscMin(nconv, nev); ++k) {
        PetscScalar lr, li;
        PetscCall(EPSGetEigenvalue(eps, k, &lr, &li));
        const PetscReal exact = 2.0 - 2.0 * PetscCosReal((k + 1) * PETSC_PI / (n + 1));
        err_max = PetscMax(err_max, PetscAbsReal(PetscRealPart(lr) - exact) / exact);
    }
    if (err_max > 1e-8) ok = PETSC_FALSE;
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "SLEPc+MUMPS: %" PetscInt_FMT " eigenpairs, max relative error %g\n",
                          nconv, (double)err_max));
    PetscCall(EPSDestroy(&eps));

    /* hypre: CG + BoomerAMG. */
    PetscCall(MatCreateVecs(A, &x, &b));
    PetscCall(VecSet(b, 1.0));
    PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
    PetscCall(KSPSetOperators(ksp, A, A));
    PetscCall(KSPSetType(ksp, KSPCG));
    PetscCall(KSPGetPC(ksp, &pc));
    PetscCall(PCSetType(pc, PCHYPRE));
    PetscCall(PCHYPRESetType(pc, "boomeramg"));
    PetscCall(KSPSetTolerances(ksp, 1e-10, PETSC_DEFAULT, PETSC_DEFAULT, 500));
    PetscCall(KSPSetFromOptions(ksp));
    PetscCall(KSPSolve(ksp, b, x));
    PetscCall(KSPGetConvergedReason(ksp, &reason));
    PetscCall(KSPGetIterationNumber(ksp, &its));
    if (reason <= 0) ok = PETSC_FALSE;
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "hypre: CG converged reason %d in %" PetscInt_FMT " iterations\n",
                          (int)reason, its));
    PetscCall(KSPDestroy(&ksp));

    /* HDF5: write x, read it back into y, compare. */
    {
        PetscViewer viewer;
        Vec         y;
        PetscReal   diff;
        PetscCall(PetscObjectSetName((PetscObject)x, "x"));
        PetscCall(PetscViewerHDF5Open(PETSC_COMM_WORLD, "petsc-cache-smoke.h5", FILE_MODE_WRITE, &viewer));
        PetscCall(VecView(x, viewer));
        PetscCall(PetscViewerDestroy(&viewer));
        PetscCall(VecDuplicate(x, &y));
        PetscCall(PetscObjectSetName((PetscObject)y, "x"));
        PetscCall(PetscViewerHDF5Open(PETSC_COMM_WORLD, "petsc-cache-smoke.h5", FILE_MODE_READ, &viewer));
        PetscCall(VecLoad(y, viewer));
        PetscCall(PetscViewerDestroy(&viewer));
        PetscCall(VecAXPY(y, -1.0, x));
        PetscCall(VecNorm(y, NORM_INFINITY, &diff));
        if (diff != 0) ok = PETSC_FALSE;
        PetscCall(PetscPrintf(PETSC_COMM_WORLD, "HDF5: round-trip difference %g\n", (double)diff));
        PetscCall(VecDestroy(&y));
    }
    PetscCall(VecDestroy(&x));
    PetscCall(VecDestroy(&b));
    PetscCall(MatDestroy(&A));

    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s\n", ok ? "PASS" : "FAIL"));
    PetscCall(SlepcFinalize());
    return ok ? 0 : 1;
}
