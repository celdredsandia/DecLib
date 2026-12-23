#include "ir/host_calls.hpp"

#include <exception>
#include <limits>

#include "declib/core/error.hpp"

namespace declib::ir {

HostCalls::HostCalls(const Program& p)
{
    for (const auto& f : p.functions()) contexts_.push_back({f, this});
    for (const auto& c : contexts_) table_.push_back(DeclibFunction{&HostCalls::run, &c});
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
    int bad = failed_ ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, comm);
    if (!bad) return;
    const std::string what = failed_ ? message_ : "a function called at a point failed on another rank";
    failed_ = false;
    message_.clear();
    throw Error(what);
}

} // namespace declib::ir
