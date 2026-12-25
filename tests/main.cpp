// Test driver: PETSc (and with it Kokkos and MPI) wraps the whole run, and
// only rank 0 prints GoogleTest output.
#include <gtest/gtest.h>
#include <petscsys.h>

#include "ir/compile.hpp"

namespace {

// Fails a test whose generated kernels do not compile: the operators fall back to the host evaluator, so nothing
// else would show it.
class KernelsCompile final : public ::testing::EmptyTestEventListener {
    void OnTestStart(const ::testing::TestInfo&) override { before_ = declib::ir::rejected_kernels(); }
    void OnTestEnd(const ::testing::TestInfo&) override
    {
        EXPECT_EQ(declib::ir::rejected_kernels(), before_) << "generated kernels that the compiler refuses";
    }
    long before_ = 0;
};

} // namespace

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    if (PetscInitialize(&argc, &argv, nullptr, nullptr)) return 1;
    PetscMPIInt rank;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    if (rank != 0) {
        auto& listeners = ::testing::UnitTest::GetInstance()->listeners();
        delete listeners.Release(listeners.default_result_printer());
    }
    ::testing::UnitTest::GetInstance()->listeners().Append(new KernelsCompile);
    int result = RUN_ALL_TESTS();
    // A failure on any rank fails the run.
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, PETSC_COMM_WORLD);
    PetscFinalize();
    return result;
}
