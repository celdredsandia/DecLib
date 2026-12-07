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
 * A RectilinearGeometry is the tensor product of one AxisGrid per axis, with
 * \f$N\f$ primal cells on \f$[x_0, x_0 + L]\f$. Primal vertex \f$x_i\f$
 * bounds primal cell \f$i = [x_i, x_{i+1}]\f$, which holds the dual vertex
 * \f$c_i\f$, and the dual cell crossing primal vertex \f$i\f$ spans
 * \f$[c_{i-1}, c_i]\f$. Two layouts:
 *
 * - **Uniform primal cells** (@ref uniform is Complex::Primal; always on a
 *   periodic axis): \f$h = L / N\f$, \f$x_i = x_0 + i h\f$,
 *   \f$c_i = x_i + h/2\f$. On a non-periodic axis the dual cells crossing
 *   \f$x_0\f$ and \f$x_N\f$ are cut by the boundary into halves; the part
 *   inside the domain has width \f$h/2\f$.
 * - **Uniform dual cells** (Complex::Dual, non-periodic axes only):
 *   \f$h = L / (N + 1)\f$, \f$c_i = x_0 + (i + 1) h\f$, interior primal
 *   vertices midway between dual vertices, \f$x_i = x_0 + (i + 1/2) h\f$ for
 *   \f$0 < i < N\f$, and \f$x_N = x_0 + L\f$. Every part of a dual cell
 *   inside the domain has width \f$h\f$; the primal cells next to the
 *   boundary have width \f$3h/2\f$, and their dual vertex lies \f$h\f$ from
 *   the boundary, not at their centre.
 *
 * Beyond a non-periodic boundary (the ghost layers) the grid continues as
 * the mirror image of the interior across the boundary.
 *
 * Plain data, copyable to the device; every member function can be
 * called in a Kokkos kernel.
 */
struct AxisGrid {
    int N = 1;                        ///< Number of primal cells.
    bool periodic = true;             ///< True on a periodic axis.
    Complex uniform = Complex::Primal; ///< The complex with uniform cells.
    Real origin = 0;                  ///< Low end \f$x_0\f$ of the domain.
    Real length = 1;                  ///< Domain extent \f$L\f$.
    Real h = 1;                       ///< Width of the uniform cells.

    /// @brief True for uniform dual cells (and so irregular primal cells at the boundary).
    KOKKOS_INLINE_FUNCTION bool dual_uniform() const { return !periodic && uniform == Complex::Dual; }

    /// @brief Primal vertex \f$x_i\f$, for any integer @p i.
    KOKKOS_INLINE_FUNCTION Real vertex(int i) const
    {
        if (!dual_uniform()) return origin + i * h;
        if (i <= 0) return i == 0 ? origin : origin + (i - Real(0.5)) * h;
        if (i >= N) return i == N ? origin + length : origin + (i + Real(1.5)) * h;
        return origin + (i + Real(0.5)) * h;
    }

    /// @brief Dual vertex \f$c_i\f$, inside primal cell @p i, for any integer @p i.
    KOKKOS_INLINE_FUNCTION Real centre(int i) const
    {
        if (!dual_uniform()) return origin + (i + Real(0.5)) * h;
        if (i < 0) return origin + i * h;
        if (i >= N) return origin + (i + 2) * h;
        return origin + (i + 1) * h;
    }

    /// @brief True if primal vertex @p i lies on a non-periodic boundary.
    KOKKOS_INLINE_FUNCTION bool on_boundary(int i) const { return !periodic && (i == 0 || i == N); }

    /// @brief Width of primal cell \f$[x_i, x_{i+1}]\f$.
    KOKKOS_INLINE_FUNCTION Real primal_width(int i) const
    {
        return dual_uniform() ? vertex(i + 1) - vertex(i) : h;
    }

    /**
     * @brief Width of the dual cell \f$[c_{i-1}, c_i]\f$ crossing primal vertex @p i.
     *
     * Its part inside the domain for the dual cells cut by a non-periodic
     * boundary, the whole width for every other cell, including those in
     * the ghost layers.
     */
    KOKKOS_INLINE_FUNCTION Real dual_width(int i) const
    {
        if (dual_uniform()) return h;
        return on_boundary(i) ? Real(0.5) * h : h;
    }

    /// @brief Low end of the domain, or \f$-\infty\f$ on a periodic axis.
    KOKKOS_INLINE_FUNCTION Real low() const { return periodic ? -INFINITY : origin; }

    /// @brief High end of the domain, or \f$+\infty\f$ on a periodic axis.
    KOKKOS_INLINE_FUNCTION Real high() const { return periodic ? INFINITY : origin + length; }

    /**
     * @brief Index of the primal cell that holds coordinate @p x.
     *
     * Not wrapped or clamped: a point outside the domain gives an index
     * outside \f$[0, N)\f$ (on the dual-uniform layout only cells inside are
     * located exactly).
     */
    KOKKOS_INLINE_FUNCTION int cell_of(Real x) const
    {
        const Real t = (x - origin) / h;
        if (!dual_uniform()) return static_cast<int>(Kokkos::floor(t));
        if (t < Real(1.5)) return 0;
        return static_cast<int>(Kokkos::floor(t - Real(0.5)));
    }
};

} // namespace declib::stag
