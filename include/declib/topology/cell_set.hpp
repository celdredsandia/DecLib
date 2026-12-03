/**
 * @file cell_set.hpp
 * @brief Identifiers for families of cells and for the dual boundary policy.
 */
#pragma once

#include "declib/core/types.hpp"

namespace declib {

/**
 * @brief All \f$k\f$-cells of one complex.
 *
 * Structured backends refine a CellSet into per-axis strata (for example
 * x-edges and y-edges); see declib::stag::Topology::strata().
 */
struct CellSet {
    Complex complex; ///< Primal or dual complex.
    int k;           ///< Cell dimension, \f$0 \le k \le n\f$.

    /// @brief Equality of complex and dimension.
    friend constexpr bool operator==(const CellSet&, const CellSet&) = default;
};

} // namespace declib
