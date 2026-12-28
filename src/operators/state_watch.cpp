#include "operators/state_watch.hpp"

#include <algorithm>
#include <string>

#include <petsc/private/petscimpl.h>

#include "declib/core/error.hpp"
#include "declib/forms/form.hpp"
#include "detail/petsc.hpp"

namespace declib::detail {

bool StateWatch::repeated(const std::vector<const Form*>& state)
{
    if (policy_ == Policy::Unread) {
        char buf[32] = {0};
        PetscBool set = PETSC_FALSE;
        DECLIB_PETSC(PetscOptionsGetString(nullptr, nullptr, "-declib_keep_partials", buf, sizeof buf, &set));
        const std::string v = set ? std::string(buf) : std::string("auto");
        if (v != "auto" && v != "always" && v != "never")
            throw Error("-declib_keep_partials: expected auto, always or never, got " + v);
        policy_ = v == "always" ? Policy::Always : v == "never" ? Policy::Never : Policy::Auto;
    }
    if (policy_ != Policy::Auto) return repeating_ = policy_ == Policy::Always;
    std::vector<std::uint64_t> now;
    for (const Form* x : state) {
        if (!x) continue;
        PetscObjectId id = 0;
        DECLIB_PETSC(PetscObjectGetId(reinterpret_cast<PetscObject>(x->global_vec()), &id));
        PetscObjectState state = 0;
        DECLIB_PETSC(PetscObjectStateGet(reinterpret_cast<PetscObject>(x->global_vec()), &state));
        now.push_back(static_cast<std::uint64_t>(id));
        now.push_back(static_cast<std::uint64_t>(state));
        now.push_back(static_cast<std::uint64_t>(x->state())); // with its boundary data and exterior values
    }
    if (count_ == 0 || now != last_) {
        before_ = count_ >= often;
        count_ = 0;
        last_ = std::move(now);
    }
    count_ = std::min(count_ + 1, often);
    if (count_ >= often) gained_ = std::min(gained_ + 1, enough);
    return repeating_ = gained_ >= enough && (before_ || count_ >= often);
}

} // namespace declib::detail
