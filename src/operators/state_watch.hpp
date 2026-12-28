// Whether a derivative is applied again and again at one state.
//
// A derivative that stores its partials (ir::Step::stored) computes them at the first application at a state and only
// multiplies them by the direction at the others. The first one costs up to 1.6 times a direct application, so an
// operator runs its direct kernels until an application at the same state has been repeated, and stored partials from
// then on; and at a new state at once if they were used at the last one.
#pragma once

#include <cstdint>
#include <vector>

namespace declib {
class Form;
}

namespace declib::detail {

class StateWatch {
public:
    // Counts an application at `state` (the forms that the derivative is taken at; null: left out). Whether to use
    // stored partials for it: the PETSc option -declib_keep_partials always or never decides, or auto (the default) as
    // above. The same on every rank.
    bool repeated(const std::vector<const Form*>& state);
    // What it returned last.
    [[nodiscard]] bool repeating() const noexcept { return repeating_; }

private:
    static constexpr int often = 3; // from this application at one state on

    enum class Policy { Unread, Auto, Always, Never };
    Policy policy_ = Policy::Unread;
    std::vector<std::uint64_t> last_;
    int count_ = 0;
    bool before_ = false; // the last state was applied at often
    bool repeating_ = false;
};

} // namespace declib::detail
