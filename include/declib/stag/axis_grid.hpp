/**
 * @file axis_grid.hpp
 * @brief The one-dimensional grid along one axis of a rectilinear geometry.
 */
#pragma once

#include <cmath>

#include <string>

#include "declib/core/error.hpp"
#include "declib/core/types.hpp"

namespace declib::stag {

/**
 * @brief How the cells along a non-periodic axis are laid out.
 *
 * Ignored on periodic axes, where primal and dual cells are both uniform.
 * See AxisGrid for the positions.
 */
enum class AxisLayout {
    UniformPrimal, ///< Uniform primal cells; the dual cells crossing the walls are half cells.
    UniformDual,   ///< Uniform dual cells; the primal cells at the walls are \f$3h/2\f$ wide.
    /// Uniform primal cells; the first two dual vertices next to each wall moved, for
    /// high-order Hodge star closures.
    ShiftedDual,
    /// The first dual vertex and the first interior primal vertex next to each wall moved,
    /// for high-order Hodge star closures.
    ShiftedBoth
};

/// @brief Fewest cells on a non-periodic axis with a shifted layout.
inline constexpr int shifted_layout_min_cells = 6;

/**
 * @brief Positions and widths of the cells along one axis.
 *
 * A RectilinearGeometry is the tensor product of one AxisGrid per axis, with
 * \f$N\f$ primal cells on \f$[x_0, x_0 + L]\f$. Primal vertex \f$x_i\f$
 * bounds primal cell \f$i = [x_i, x_{i+1}]\f$, which holds the dual vertex
 * \f$c_i\f$, and the dual cell crossing primal vertex \f$i\f$ spans
 * \f$[c_{i-1}, c_i]\f$. Layouts (@ref layout; always
 * AxisLayout::UniformPrimal on a periodic axis):
 *
 * - **UniformPrimal:** \f$h = L / N\f$, \f$x_i = x_0 + i h\f$,
 *   \f$c_i = x_i + h/2\f$. On a non-periodic axis the dual cells crossing
 *   \f$x_0\f$ and \f$x_N\f$ are cut by the boundary into halves; the part
 *   inside the domain has width \f$h/2\f$.
 * - **UniformDual:** \f$h = L / (N + 1)\f$, \f$c_i = x_0 + (i + 1) h\f$,
 *   interior primal vertices midway between dual vertices,
 *   \f$x_i = x_0 + (i + 1/2) h\f$ for \f$0 < i < N\f$, and
 *   \f$x_N = x_0 + L\f$. Every part of a dual cell inside the domain has
 *   width \f$h\f$; the primal cells next to the boundary have width
 *   \f$3h/2\f$, and their dual vertex lies \f$h\f$ from the boundary, not at
 *   their centre.
 * - **ShiftedDual:** as UniformPrimal, except that the first two dual
 *   vertices next to each wall sit at \f$\sqrt3/6\,h\f$ and
 *   \f$(47/24 - \sqrt3/6)\,h\f$ from it. With these positions the dual cell
 *   lengths integrate linear functions exactly on the primal vertices next
 *   to the wall, and the primal cell lengths on the dual vertices, which is
 *   what symmetric high-order Hodge star closures need.
 * - **ShiftedBoth:** as UniformPrimal, except that the first dual vertex
 *   next to each wall sits at \f$\sqrt3/6\,h\f$ from it and the first
 *   interior primal vertex at \f$25(9 + \sqrt3)/312\,h\f$, for the same
 *   purpose.
 *
 * The shifted layouts need at least @ref shifted_layout_min_cells cells.
 * Beyond a non-periodic boundary (the ghost layers) the grid continues as
 * the mirror image of the interior across the boundary.
 *
 * Plain data, copyable to the device; every member function can be
 * called in a Kokkos kernel.
 */
struct AxisGrid {
    int N = 1;                                     ///< Number of primal cells.
    bool periodic = true;                          ///< True on a periodic axis.
    AxisLayout layout = AxisLayout::UniformPrimal; ///< Layout of the cells.
    Real origin = 0;                               ///< Low end \f$x_0\f$ of the domain.
    Real length = 1;                               ///< Domain extent \f$L\f$.
    Real h = 1;                                    ///< Width of the uniform cells.

    /// @brief Distance of the first dual vertex from the wall on the shifted layouts, over h.
    static constexpr Real shifted_c0 = Real(0.28867513459481288225457439025097872782380087563506); // sqrt(3)/6
    /// @brief Distance of the second dual vertex from the wall on AxisLayout::ShiftedDual, over h.
    static constexpr Real shifted_dual_c1 = Real(47) / 24 - shifted_c0;
    /// @brief Distance of the first interior primal vertex from the wall on AxisLayout::ShiftedBoth, over h.
    static constexpr Real shifted_both_x1 =
        Real(25) * (Real(9) + Real(1.7320508075688772935274463415058723669428052538104)) / Real(312);

    /**
     * @brief The grid of @p N cells on \f$[x_0, x_0 + L]\f$ with @p layout (UniformPrimal if periodic).
     * @throws Error for fewer than shifted_layout_min_cells cells with a shifted layout.
     */
    static AxisGrid make(int N, bool periodic, AxisLayout layout, Real origin, Real length);

    /// @brief True for uniform dual cells (and so irregular primal cells at the boundary).
    KOKKOS_INLINE_FUNCTION bool dual_uniform() const { return !periodic && layout == AxisLayout::UniformDual; }

    /// @brief True for a shifted layout on a non-periodic axis.
    KOKKOS_INLINE_FUNCTION bool shifted() const
    {
        return !periodic && (layout == AxisLayout::ShiftedDual || layout == AxisLayout::ShiftedBoth);
    }

    /**
     * @brief True if some cells next to a wall differ from the uniform primal layout.
     *
     * Kernels then read positions and widths from the grid there instead of
     * using the uniform weights.
     */
    KOKKOS_INLINE_FUNCTION bool irregular() const { return dual_uniform() || shifted(); }

    /// @brief Primal vertex \f$x_i\f$, for any integer @p i.
    KOKKOS_INLINE_FUNCTION Real vertex(int i) const
    {
        if (dual_uniform()) {
            if (i <= 0) return i == 0 ? origin : origin + (i - Real(0.5)) * h;
            if (i >= N) return i == N ? origin + length : origin + (i + Real(1.5)) * h;
            return origin + (i + Real(0.5)) * h;
        }
        if (layout == AxisLayout::ShiftedBoth && !periodic) {
            // Mirror image across the walls; x_1 and x_{N-1} moved.
            if (i < 0) return 2 * origin - shifted_vertex(-i);
            if (i > N) return 2 * (origin + length) - shifted_vertex(2 * N - i);
            return shifted_vertex(i);
        }
        return origin + i * h;
    }

    /// @brief Dual vertex \f$c_i\f$, inside primal cell @p i, for any integer @p i.
    KOKKOS_INLINE_FUNCTION Real centre(int i) const
    {
        if (dual_uniform()) {
            if (i < 0) return origin + i * h;
            if (i >= N) return origin + (i + 2) * h;
            return origin + (i + 1) * h;
        }
        if (shifted()) {
            // Mirror image across the walls.
            if (i < 0) return 2 * origin - shifted_centre(-1 - i);
            if (i >= N) return 2 * (origin + length) - shifted_centre(2 * N - 1 - i);
            return shifted_centre(i);
        }
        return origin + (i + Real(0.5)) * h;
    }

    /// @brief True if primal vertex @p i lies on a non-periodic boundary.
    KOKKOS_INLINE_FUNCTION bool on_boundary(int i) const { return !periodic && (i == 0 || i == N); }

    /// @brief Width of primal cell \f$[x_i, x_{i+1}]\f$.
    KOKKOS_INLINE_FUNCTION Real primal_width(int i) const
    {
        return dual_uniform() || (layout == AxisLayout::ShiftedBoth && !periodic) ? vertex(i + 1) - vertex(i) : h;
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
        if (shifted()) {
            if (i == 0) return centre(0) - origin;
            if (i == N) return origin + length - centre(N - 1);
            return centre(i) - centre(i - 1);
        }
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
     * outside \f$[0, N)\f$ (on the dual-uniform and shifted-both layouts
     * only cells inside are located exactly).
     */
    KOKKOS_INLINE_FUNCTION int cell_of(Real x) const
    {
        const Real t = (x - origin) / h;
        if (dual_uniform()) {
            if (t < Real(1.5)) return 0;
            return static_cast<int>(Kokkos::floor(t - Real(0.5)));
        }
        int i = static_cast<int>(Kokkos::floor(t));
        if (layout == AxisLayout::ShiftedBoth && !periodic && N > 1) {
            if (i <= 1 && i >= 0)
                i = x < vertex(1) ? 0 : 1;
            else if (i >= N - 2 && i < N)
                i = x < vertex(N - 1) ? N - 2 : N - 1;
        }
        return i;
    }

private:
    // Positions inside the domain (index 0..N) on the shifted layouts.
    KOKKOS_INLINE_FUNCTION Real shifted_vertex(int i) const
    {
        if (i == 1) return origin + shifted_both_x1 * h;
        if (i == N - 1) return origin + length - shifted_both_x1 * h;
        return origin + i * h;
    }

    KOKKOS_INLINE_FUNCTION Real shifted_centre(int i) const
    {
        const int k = i < N - 1 - i ? i : N - 1 - i; // index from the nearer wall
        Real d = -1;
        if (k == 0)
            d = shifted_c0;
        else if (k == 1 && layout == AxisLayout::ShiftedDual)
            d = shifted_dual_c1;
        if (d >= 0) return k == i ? origin + d * h : origin + length - d * h;
        return origin + (i + Real(0.5)) * h;
    }
};

inline AxisGrid AxisGrid::make(int N, bool periodic, AxisLayout layout, Real origin, Real length)
{
    AxisGrid g;
    g.N = N;
    g.periodic = periodic;
    g.layout = periodic ? AxisLayout::UniformPrimal : layout;
    g.origin = origin;
    g.length = length;
    g.h = length / static_cast<Real>(g.dual_uniform() ? N + 1 : N);
    if (g.shifted() && N < shifted_layout_min_cells)
        throw Error("AxisGrid: a shifted layout needs at least " + std::to_string(shifted_layout_min_cells) +
                    " cells along the axis");
    return g;
}

} // namespace declib::stag
