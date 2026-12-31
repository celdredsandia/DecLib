// Reduced sweeps: a deterministic sample of the combinations a test sweeps.
//
// The contract suites check every combination of dimension, grid kind,
// mapping, form degree, orientation and scheme; with compiled evaluation each
// combination builds its own kernels, which makes a full run of the suites
// tens of runner-hours. DECLIB_TEST_SWEEP selects how much of a sweep runs:
//
// - unset, empty or `full`: every combination (the default; CI's full runs);
// - `reduced`: every 7th combination of a test, counted from its first one
//   (CI's runs on pushes to a pull request);
// - a whole number m >= 1: every m-th combination.
//
// The count restarts at every test, the first combination always runs, and
// m = 7 shares no factor with the lengths of the loops the sweeps nest
// (2 to 6), so every value of every loop variable still comes up. The count
// is the same on every rank. A check nested in another one (a Jacobian's
// linear contract inside a nonlinear one) runs whenever its caller does.
#pragma once

#include <cstdlib>
#include <string>

namespace declib::test {

namespace detail {

inline int parse_sweep_stride(const char* s)
{
    if (s == nullptr || *s == '\0') return 1;
    const std::string v(s);
    if (v == "full") return 1;
    if (v == "reduced") return 7;
    char* end = nullptr;
    const long m = std::strtol(s, &end, 10);
    return (end != s && *end == '\0' && m >= 1) ? static_cast<int>(m) : 1;
}

struct SweepState {
    long count = 0; ///< Combinations seen by the current test.
    int depth = 0;  ///< Checks running: a nested one is not counted.
};

inline SweepState& sweep_state()
{
    static SweepState s;
    return s;
}

} // namespace detail

/// Every how many combinations of a sweep run (1: all of them), from DECLIB_TEST_SWEEP.
inline int sweep_stride()
{
    static const int m = detail::parse_sweep_stride(std::getenv("DECLIB_TEST_SWEEP"));
    return m;
}

/// Restarts the count; the test driver calls it at the start of every test.
inline void restart_sweep() { detail::sweep_state() = {}; }

/// Whether the next combination of the current test runs. Call it once per
/// combination, in the same order on every rank.
inline bool sweep_sample()
{
    auto& s = detail::sweep_state();
    if (s.depth > 0) return true;
    return s.count++ % sweep_stride() == 0;
}

/// Marks a check as running while it lives, so that the checks it calls are not counted.
class SweepCheck {
public:
    SweepCheck() { ++detail::sweep_state().depth; }
    ~SweepCheck() { --detail::sweep_state().depth; }
    SweepCheck(const SweepCheck&) = delete;
    SweepCheck& operator=(const SweepCheck&) = delete;
};

} // namespace declib::test

/// First statement of a contract check: returns when a reduced sweep skips
/// this combination, else counts the check as running.
#define DECLIB_SWEEP_CHECK()                                                                                           \
    if (!::declib::test::sweep_sample()) return;                                                                       \
    const ::declib::test::SweepCheck declib_sweep_check_

/// First statement of the body of the innermost loop of a sweep (after the
/// loop's own `continue`s): moves to the next combination when a reduced sweep
/// skips this one, else counts the body as one running check.
#define DECLIB_SWEEP_COMBINATION()                                                                                     \
    if (!::declib::test::sweep_sample()) continue;                                                                     \
    const ::declib::test::SweepCheck declib_sweep_check_
