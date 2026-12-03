// Internal: checks on the kind of a form space.
#pragma once

#include <string>

#include "declib/core/error.hpp"
#include "declib/forms/form_space.hpp"

namespace declib::detail {

// Domain operators (d, the Hodge star, products, pairings of the domain) do
// not act on boundary spaces.
inline void require_domain_space(const FormSpace& V, const char* who, const char* instead = nullptr)
{
    if (!V.is_boundary()) return;
    std::string msg = std::string(who) + ": acts on forms of the domain, got a space on the boundary";
    if (instead) msg += std::string("; use ") + instead;
    throw TypeError(msg);
}

} // namespace declib::detail
