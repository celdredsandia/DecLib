// Test driver: PETSc (and with it Kokkos and MPI) wraps the whole run, and
// only rank 0 prints GoogleTest output, the other ranks their failures.
#include <gtest/gtest.h>
#include <petscsys.h>

#include <cstdio>
#include <string>

#include "ir/compile.hpp"
#include "sweep.hpp"

namespace {

// Fails a test whose generated kernels do not compile: the operators fall back to the host evaluator, so nothing
// else would show it.
class KernelsCompile final : public ::testing::EmptyTestEventListener {
    void OnTestStart(const ::testing::TestInfo&) override
    {
        before_ = declib::ir::rejected_kernels();
        declib::test::restart_sweep(); // a reduced sweep counts the combinations of each test from its first
    }
    void OnTestEnd(const ::testing::TestInfo&) override
    {
        EXPECT_EQ(declib::ir::rejected_kernels(), before_) << "generated kernels that the compiler refuses";
    }
    long before_ = 0;
};

// Prints the failures of a rank other than 0 when they happen: an exception on one rank ends the test there, and the
// other ranks may then wait for it forever.
class PrintFailures final : public ::testing::EmptyTestEventListener {
public:
    explicit PrintFailures(PetscMPIInt rank) : rank_(rank) {}

private:
    // OnTestPartResult() must not ask UnitTest for the current test: GoogleTest holds that lock when it calls it.
    void OnTestStart(const ::testing::TestInfo& t) override { test_ = std::string(t.test_suite_name()) + "." + t.name(); }
    void OnTestPartResult(const ::testing::TestPartResult& r) override
    {
        if (!r.failed()) return;
        std::fprintf(stderr, "[rank %d] %s: %s:%d: Failure\n%s\n", static_cast<int>(rank_), test_.c_str(),
                     r.file_name() ? r.file_name() : "", r.line_number(), r.message());
    }
    PetscMPIInt rank_;
    std::string test_;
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
        listeners.Append(new PrintFailures(rank));
    }
    ::testing::UnitTest::GetInstance()->listeners().Append(new KernelsCompile);
    int result = RUN_ALL_TESTS();
    // A failure on any rank fails the run.
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, PETSC_COMM_WORLD);
    PetscFinalize();
    return result;
}
