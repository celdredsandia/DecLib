#include "detail/coloring.hpp"

#include <petscmat.h>
#include <algorithm>
#include <vector>

#include "declib/forms/form.hpp"
#include "detail/petsc.hpp"

namespace declib::detail {

std::uint64_t pattern_signature(Mat A)
{
    std::uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](std::uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    PetscBool nest = PETSC_FALSE, shell = PETSC_FALSE;
    DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(A), MATNEST, &nest));
    DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(A), MATSHELL, &shell));
    if (shell) return 0;
    if (nest) {
        PetscInt m, n;
        Mat** blocks;
        DECLIB_PETSC(MatNestGetSubMats(A, &m, &n, &blocks));
        for (PetscInt i = 0; i < m; ++i)
            for (PetscInt j = 0; j < n; ++j) mix(blocks[i][j] ? pattern_signature(blocks[i][j]) : 0);
        return h;
    }
    PetscBool rows = PETSC_FALSE;
    DECLIB_PETSC(MatHasOperation(A, MATOP_GET_ROW, &rows));
    if (!rows) {
        PetscObjectState state;
        DECLIB_PETSC(MatGetNonzeroState(A, &state));
        return static_cast<std::uint64_t>(state);
    }
    PetscInt lo, hi;
    DECLIB_PETSC(MatGetOwnershipRange(A, &lo, &hi));
    for (PetscInt r = lo; r < hi; ++r) {
        PetscInt nc;
        const PetscInt* c;
        DECLIB_PETSC(MatGetRow(A, r, &nc, &c, nullptr));
        mix(static_cast<std::uint64_t>(nc));
        for (PetscInt k = 0; k < nc; ++k) mix(static_cast<std::uint64_t>(c[k]));
        DECLIB_PETSC(MatRestoreRow(A, r, &nc, &c, nullptr));
    }
    DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &h, 1, MPI_UINT64_T, MPI_SUM, PetscObjectComm(reinterpret_cast<PetscObject>(A))));
    return h;
}

// A form of `space` with values in [1, 2]: probes whose products do not cancel.
Form positive_probe(const SpacePtr& space, unsigned long seed)
{
    Form f = space->zeros();
    PetscRandom r;
    DECLIB_PETSC(PetscRandomCreate(PetscObjectComm(reinterpret_cast<PetscObject>(f.global_vec())), &r));
    DECLIB_PETSC(PetscRandomSetInterval(r, 1, 2));
    DECLIB_PETSC(PetscRandomSetSeed(r, seed));
    DECLIB_PETSC(PetscRandomSeed(r));
    DECLIB_PETSC(VecSetRandom(f.global_vec(), r));
    DECLIB_PETSC(PetscRandomDestroy(&r));
    return f;
}

// The matrix of the linear operator `op` whose nonzeros lie in the pattern
// of `pattern` (an AIJ matrix, range x domain): columns that share no row
// get one color (a coloring of P^T P), and each color costs one
// application of op to the sum of its unit vectors, whose result holds the
// entries of those columns exactly.
Mat assemble_in_pattern(const LinearOperator& op, Mat pattern, MatType type)
{
    const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(pattern));
    Form in = op.domain()->zeros(), out = op.range()->zeros();
    PetscInt clo, chi;
    DECLIB_PETSC(VecGetOwnershipRange(in.global_vec(), &clo, &chi));
    // Colors of the owned columns.
    std::vector<int> own_color(static_cast<std::size_t>(chi - clo), 0);
    {
        Mat C;
        DECLIB_PETSC(MatTransposeMatMult(pattern, pattern, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &C));
        MatColoring mc;
        ISColoring iscoloring;
        DECLIB_PETSC(MatColoringCreate(C, &mc));
        DECLIB_PETSC(MatColoringSetDistance(mc, 1));
        DECLIB_PETSC(MatColoringSetType(mc, MATCOLORINGGREEDY));
        DECLIB_PETSC(MatColoringApply(mc, &iscoloring));
        DECLIB_PETSC(MatColoringDestroy(&mc));
        PetscInt nlocal = 0, ncolors = 0;
        const ISColoringValue* colors = nullptr;
        DECLIB_PETSC(ISColoringGetColors(iscoloring, &nlocal, &ncolors, &colors));
        for (PetscInt j = 0; j < std::min<PetscInt>(nlocal, chi - clo); ++j)
            own_color[static_cast<std::size_t>(j)] = static_cast<int>(colors[j]);
        DECLIB_PETSC(ISColoringDestroy(&iscoloring));
        DECLIB_PETSC(MatDestroy(&C));
    }
    int maxc = 0;
    for (int c : own_color) maxc = std::max(maxc, c + 1);
    DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &maxc, 1, MPI_INT, MPI_MAX, comm));

    // The pattern's owned rows, and the colors of every column they reference.
    PetscInt lo, hi, m, n;
    DECLIB_PETSC(MatGetOwnershipRange(pattern, &lo, &hi));
    DECLIB_PETSC(MatGetLocalSize(pattern, &m, &n));
    std::vector<PetscInt> rows, cols;
    for (PetscInt r = lo; r < hi; ++r) {
        PetscInt nc;
        const PetscInt* c;
        DECLIB_PETSC(MatGetRow(pattern, r, &nc, &c, nullptr));
        for (PetscInt k = 0; k < nc; ++k) {
            rows.push_back(r);
            cols.push_back(c[k]);
        }
        DECLIB_PETSC(MatRestoreRow(pattern, r, &nc, &c, nullptr));
    }
    std::vector<int> col_color(cols.size());
    {
        Vec cv, gathered;
        DECLIB_PETSC(VecCreateMPI(comm, chi - clo, PETSC_DETERMINE, &cv));
        PetscScalar* a;
        DECLIB_PETSC(VecGetArray(cv, &a));
        for (std::size_t j = 0; j < own_color.size(); ++j) a[j] = own_color[j];
        DECLIB_PETSC(VecRestoreArray(cv, &a));
        IS is;
        DECLIB_PETSC(ISCreateGeneral(PETSC_COMM_SELF, static_cast<PetscInt>(cols.size()), cols.data(),
                                     PETSC_USE_POINTER, &is));
        DECLIB_PETSC(VecCreateSeq(PETSC_COMM_SELF, static_cast<PetscInt>(cols.size()), &gathered));
        VecScatter sc;
        DECLIB_PETSC(VecScatterCreate(cv, is, gathered, nullptr, &sc));
        DECLIB_PETSC(VecScatterBegin(sc, cv, gathered, INSERT_VALUES, SCATTER_FORWARD));
        DECLIB_PETSC(VecScatterEnd(sc, cv, gathered, INSERT_VALUES, SCATTER_FORWARD));
        const PetscScalar* g;
        DECLIB_PETSC(VecGetArrayRead(gathered, &g));
        for (std::size_t k = 0; k < cols.size(); ++k) col_color[k] = static_cast<int>(PetscRealPart(g[k]));
        DECLIB_PETSC(VecRestoreArrayRead(gathered, &g));
        DECLIB_PETSC(VecScatterDestroy(&sc));
        DECLIB_PETSC(VecDestroy(&gathered));
        DECLIB_PETSC(ISDestroy(&is));
        DECLIB_PETSC(VecDestroy(&cv));
    }

    // One probe per color.
    std::vector<PetscScalar> vals(cols.size(), 0);
    for (int c = 0; c < maxc; ++c) {
        {
            PetscScalar* a;
            DECLIB_PETSC(VecGetArray(in.global_vec(), &a));
            for (std::size_t j = 0; j < own_color.size(); ++j) a[j] = own_color[j] == c ? 1 : 0;
            DECLIB_PETSC(VecRestoreArray(in.global_vec(), &a));
        }
        op.apply(in, out);
        const PetscScalar* y;
        DECLIB_PETSC(VecGetArrayRead(out.global_vec(), &y));
        for (std::size_t k = 0; k < cols.size(); ++k)
            if (col_color[k] == c) vals[k] = y[rows[k] - lo];
        DECLIB_PETSC(VecRestoreArrayRead(out.global_vec(), &y));
    }

    Mat A;
    DECLIB_PETSC(MatCreate(comm, &A));
    DECLIB_PETSC(MatSetSizes(A, m, n, PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(rows.size()), rows.data(), cols.data()));
    DECLIB_PETSC(MatSetValuesCOO(A, vals.data(), INSERT_VALUES));
    return A;
}

bool acts_as(const LinearOperator& op, Mat M)
{
    const Form x = positive_probe(op.domain(), 97);
    Form y = op.range()->zeros(), z = op.range()->zeros();
    op.apply(x, y);
    DECLIB_PETSC(MatMult(M, x.global_vec(), z.global_vec()));
    PetscReal ny = 0, dz = 0;
    DECLIB_PETSC(VecNorm(y.global_vec(), NORM_INFINITY, &ny));
    DECLIB_PETSC(VecAXPY(z.global_vec(), -1, y.global_vec()));
    DECLIB_PETSC(VecNorm(z.global_vec(), NORM_INFINITY, &dz));
    return dz <= 1e-10 * std::max<PetscReal>(ny, 1e-300);
}

} // namespace declib::detail
