/**
 * @file axis_grid.hpp
 * @brief The one-dimensional grid along one axis of a rectilinear geometry.
 */
#pragma once

#include <cmath>

#include "declib/core/types.hpp"

namespace declib::stag {

/**
 * @brief Positions and widths of the cells along one axis.
 *
 * A RectilinearGeometry is the tensor product of one AxisGrid per axis.
 * Along an axis with \f$N\f$ primal cells of width \f$h = L / N\f$ the
 * primal vertices are \f$x_i = x_0 + i h\f$ and the dual vertices (the
 * centres of the primal cells) are \f$c_i = x_i + h/2\f$, for every integer
 * \f$i\f$, including the ghost layers beyond a non-periodic boundary, where
 * the grid continues as the mirror image of the interior.
 *
 * The dual cell crossing primal vertex \f$i\f$ spans \f$[c_{i-1}, c_i]\f$.
 * On a non-periodic axis the dual cells crossing the boundary vertices
 * \f$x_0\f$ and \f$x_N\f$ are cut by the boundary, and their part inside
 * the domain is a half cell.
 *
 * Plain data, copyable to the device; every member function can be
 * called in a Kokkos kernel.
 */
struct AxisGrid {
    int N = 1;           ///< Number of primal cells.
    bool periodic = true; ///< True on a periodic axis.
    Real origin = 0;     ///< Low end \f$x_0\f$ of the domain.
    Real length = 1;     ///< Domain extent \f$L\f$.
    Real h = 1;          ///< Width of the uniform cells.

    /// @brief Primal vertex \f$x_i\f$.
    KOKKOS_INLINE_FUNCTION Real vertex(int i) const { return origin + i * h; }

    /// @brief Dual vertex \f$c_i\f$, the centre of primal cell \f$i\f$.
    KOKKOS_INLINE_FUNCTION Real centre(int i) const { return vertex(i) + Real(0.5) * h; }

    /// @brief True if primal vertex @p i lies on a non-periodic boundary.
    KOKKOS_INLINE_FUNCTION bool on_boundary(int i) const { return !periodic && (i == 0 || i == N); }

    /// @brief Width of primal cell \f$[x_i, x_{i+1}]\f$.
    KOKKOS_INLINE_FUNCTION Real primal_width(int /*i*/) const { return h; }

    /**
     * @brief Width of the dual cell \f$[c_{i-1}, c_i]\f$ crossing primal vertex @p i.
     *
     * Its part inside the domain for the dual cells cut by a non-periodic
     * boundary (half cells), the whole width for every other cell,
     * including those in the ghost layers.
     */
    KOKKOS_INLINE_FUNCTION Real dual_width(int i) const { return on_boundary(i) ? Real(0.5) * h : h; }

    /// @brief Low end of the domain, or \f$-\infty\f$ on a periodic axis.
    KOKKOS_INLINE_FUNCTION Real low() const { return periodic ? -INFINITY : origin; }

    /// @brief High end of the domain, or \f$+\infty\f$ on a periodic axis.
    KOKKOS_INLINE_FUNCTION Real high() const { return periodic ? INFINITY : origin + length; }
};

} // namespace declib::stag
