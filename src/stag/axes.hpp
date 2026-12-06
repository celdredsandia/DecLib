// Internal: checks on the axis grids of a rectilinear geometry.
#pragma once

#include <string>

#include "declib/core/error.hpp"
#include "declib/stag/rectilinear_geometry.hpp"

namespace declib::stag::detail {

// Throws TypeError naming `who` if any axis of `g` has uniform dual cells:
// the kernels that read cell positions near the boundary assume uniform
// primal cells there (irregular boundary cells are not implemented yet).
inline void require_primal_uniform(const declib::Geometry& g, const std::string& who)
{
    if (const auto axes = axis_grids(g))
        for (const AxisGrid& a : *axes)
            if (a.dual_uniform())
                throw TypeError(who + ": uniform dual cells on a non-periodic axis (irregular primal cells at the "
                                      "boundary) are not implemented yet");
}

} // namespace declib::stag::detail
