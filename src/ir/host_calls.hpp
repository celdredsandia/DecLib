// Internal: the functions of a program (PointFunction) as generated kernels
// call them, and the errors they throw.
#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <mpi.h>

#include "ir/kernel_abi.hpp"
#include "ir/program.hpp"

namespace declib::ir {

// An exception must not leave a parallel loop: a call that throws returns
// NaN and keeps the first message, which check() throws on every rank. A
// kernel on a device leaves the arguments of the call, which check() repeats
// on the host for its message.
class HostCalls {
public:
    explicit HostCalls(const Program& p);
    HostCalls(const HostCalls&) = delete;
    HostCalls& operator=(const HostCalls&) = delete;

    [[nodiscard]] bool empty() const noexcept { return table_.empty(); }
    // By function of the program (DeclibArgs::functions).
    [[nodiscard]] const DeclibFunction* table() const noexcept { return table_.data(); }
    // One call, as a kernel makes it.
    void call(int function, CallMode mode, const Scalar* x, Scalar* y) const;
    // Collective: throws when a call threw on some rank since the last check.
    void check(MPI_Comm comm) const;

private:
    struct Context {
        std::shared_ptr<const PointFunction> f;
        const HostCalls* owner = nullptr;
        // On device backends, for functions with code: where kernels write the arguments of the first point that failed.
        Kokkos::View<int, MemSpace> failed;
        Kokkos::View<Scalar*, MemSpace> at;
    };
    static void run(const void* context, int mode, const Scalar* x, Scalar* y) noexcept;

    std::vector<Context> contexts_;
    std::vector<DeclibFunction> table_;
    mutable std::atomic<bool> failed_{false};
    mutable std::mutex mutex_;
    mutable std::string message_;
};

} // namespace declib::ir
