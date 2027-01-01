#include "ir/host_calls.hpp"

#include <exception>
#include <limits>

#include "declib/core/error.hpp"
#include "ir/kernel_target.hpp"

namespace declib::ir {

HostCalls::HostCalls(const Program& p)
{
    for (const auto& f : p.functions()) {
        Context c{f, this, {}, {}};
        if (!host_kernels && f->code()) {
            c.failed = Kokkos::View<int, MemSpace>("declib::failed");
            c.at = Kokkos::View<Scalar*, MemSpace>("declib::failed at", static_cast<std::size_t>(3 * f->num_inputs()));
        }
        contexts_.push_back(std::move(c));
    }
    for (const auto& c : contexts_)
        table_.push_back(DeclibFunction{&HostCalls::run, &c, c.f->code() ? c.f->code()->object.data() : nullptr, c.failed.data(),
                                        c.at.data()});
}

void HostCalls::run(const void* context, int mode, const Scalar* x, Scalar* y) noexcept
{
    const auto& c = *static_cast<const Context*>(context);
    const auto m = static_cast<CallMode>(mode);
    std::string what;
    try {
        evaluate_call(*c.f, m, x, y);
        return;
    } catch (const std::exception& e) {
        what = e.what();
    } catch (...) {
        what = "an exception that is not a std::exception";
    }
    for (int i = 0; i < call_shape(*c.f, m).values; ++i) y[i] = std::numeric_limits<Real>::quiet_NaN();
    const std::lock_guard<std::mutex> lock(c.owner->mutex_);
    if (!c.owner->failed_) c.owner->message_ = c.f->name() + ": " + what;
    c.owner->failed_ = true;
}

void HostCalls::call(int function, CallMode mode, const Scalar* x, Scalar* y) const
{
    run(&contexts_[static_cast<std::size_t>(function)], static_cast<int>(mode), x, y);
}

void HostCalls::check(MPI_Comm comm) const
{
    if (empty()) return;
    for (const Context& c : contexts_) {
        if (!c.failed.data()) continue;
        int mode = 0;
        Kokkos::deep_copy(mode, c.failed);
        if (mode == 0) continue;
        Kokkos::deep_copy(c.failed, 0);
        const auto x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), c.at);
        std::vector<Scalar> y(static_cast<std::size_t>(call_shape(*c.f, static_cast<CallMode>(mode - 1)).values));
        run(&c, mode - 1, x.data(), y.data());
        if (failed_) continue;
        failed_ = true; // it does not fail here: the numbers of the device differ in the last digits
        message_ = c.f->name() + ": failed at a point";
    }
    int bad = failed_ ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, comm);
    if (!bad) return;
    const std::string what = failed_ ? message_ : "a function called at a point failed on another rank";
    failed_ = false;
    message_.clear();
    throw Error(what);
}

} // namespace declib::ir
