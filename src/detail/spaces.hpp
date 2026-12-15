// Internal: checks on the kind of a form space.
#pragma once

#include <string>

#include "declib/core/error.hpp"
#include "declib/forms/form_space.hpp"

namespace declib::detail {

// Domain operators (d, the Hodge star, products, pairings of the domain) do
// not act on boundary spaces.
inline void require_domain_space(const FormSpace& V, const char* who, const char* instead = nullptr,
                                 bool numbers = false)
{
    if (V.is_global() && !numbers)
        throw TypeError(std::string(who) + ": acts on forms of the grid, got a global space of numbers");
    if (!V.is_boundary()) return;
    std::string msg = std::string(who) + ": acts on forms of the domain, got a space on the boundary";
    if (instead) msg += std::string("; use ") + instead;
    throw TypeError(msg);
}

// Whether forms of V have cells outside the domain that hold data (natural
// boundary data, exterior values): a domain space of a grid with a wall.
bool has_data_cells(const FormSpace& V);

// Whether forms of V carry natural boundary data that operators read: dual-hosted, with a wall.
inline bool reads_natural_data(const FormSpace& V)
{
    return V.cells().complex == Complex::Dual && has_data_cells(V);
}

} // namespace declib::detail
