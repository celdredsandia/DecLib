// Whether a derivative is applied again and again at one state.
//
// A derivative that stores its partials (ir::Step::stored) computes them at the first application at a state and only
// multiplies them by the direction at the others. The first one costs up to 1.7 times a direct application, so an
// operator stores them from the third application at a state on, and at the first one if the last state had three. Its
// kernels take seconds to compile the first time, so it starts to do so only once eight applications would have gained
// from it: at one state, the tenth.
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
    static constexpr int enough = 8; // applications that would have gained before the first that stores

    enum class Policy { Unread, Auto, Always, Never };
    Policy policy_ = Policy::Unread;
    std::vector<std::uint64_t> last_;
    int count_ = 0;       // applications at the last state, up to often
    int gained_ = 0;      // applications from the one numbered often on, at any state, up to enough
    bool before_ = false; // the last state was applied at often
    bool repeating_ = false;
};

} // namespace declib::detail
