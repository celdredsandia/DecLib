// Internal: one-dimensional interpolation weights from cell averages or point
// values at arbitrary positions, for the kernels that read cells next to an
// irregular boundary cell (uniform dual cells on a non-periodic axis).
#pragma once

#include <Kokkos_Core.hpp>

#include "declib/core/types.hpp"
#include "declib/stag/axis_grid.hpp"

namespace declib::stag::detail {

inline constexpr int max_moment_points = 8;

// Average of s^m over [a, b], or a^m where a == b.
KOKKOS_INLINE_FUNCTION Real monomial_average(Real a, Real b, int m)
{
    if (a == b) {
        Real p = 1;
        for (int e = 0; e < m; ++e) p *= a;
        return p;
    }
    Real pa = a, pb = b; // a^(m+1), b^(m+1)
    for (int e = 0; e < m; ++e) {
        pa *= a;
        pb *= b;
    }
    return (pb - pa) / ((m + 1) * (b - a));
}

// Weights w[0..cnt) with sum_q w[q] f_q = the target, exact for polynomials
// of degree below cnt (cnt <= max_moment_points). f_q is the average of f
// over [lo[q], hi[q]], its point value where lo[q] == hi[q]. The target is
// the average over [tlo, thi] (a point value if they are equal) for
// deriv == 0, and the derivative of order deriv at tlo otherwise. Returns
// false (and zero weights) if the sources do not determine the target.
// With c2, for deriv == 0, the target is shifted by c2 times the second
// derivative at the centre of the target.
KOKKOS_INLINE_FUNCTION bool moment_weights(int cnt, const Real* lo, const Real* hi, Real tlo, Real thi, int deriv,
                                           Real* w, Real c2 = 0)
{
    // Local coordinate s = (x - x0) / L keeps the system well conditioned.
    const Real x0 = Real(0.5) * (tlo + thi);
    Real L = Real(0.5) * (thi - tlo);
    for (int q = 0; q < cnt; ++q) {
        L = Kokkos::fmax(L, Kokkos::fabs(lo[q] - x0));
        L = Kokkos::fmax(L, Kokkos::fabs(hi[q] - x0));
    }
    if (!(L > 0)) L = 1;
    Real A[max_moment_points][max_moment_points + 1];
    for (int m = 0; m < cnt; ++m) {
        for (int q = 0; q < cnt; ++q) A[m][q] = monomial_average((lo[q] - x0) / L, (hi[q] - x0) / L, m);
        if (deriv == 0) {
            A[m][cnt] = monomial_average((tlo - x0) / L, (thi - x0) / L, m);
            if (c2 != Real(0) && m == 2) A[m][cnt] += c2 * 2 / (L * L);
        } else if (m < deriv) {
            A[m][cnt] = 0;
        } else {
            // d^deriv/dx^deriv of ((x - x0) / L)^m at tlo.
            const Real s = (tlo - x0) / L;
            Real v = 1;
            for (int e = 0; e < deriv; ++e) v *= Real(m - e) / L;
            for (int e = 0; e < m - deriv; ++e) v *= s;
            A[m][cnt] = v;
        }
    }
    for (int col = 0; col < cnt; ++col) {
        int piv = col;
        for (int r = col + 1; r < cnt; ++r)
            if (Kokkos::fabs(A[r][col]) > Kokkos::fabs(A[piv][col])) piv = r;
        if (A[piv][col] == Real(0)) {
            for (int q = 0; q < cnt; ++q) w[q] = 0;
            return false;
        }
        if (piv != col)
            for (int q = 0; q <= cnt; ++q) {
                const Real t = A[col][q];
                A[col][q] = A[piv][q];
                A[piv][q] = t;
            }
        for (int r = 0; r < cnt; ++r) {
            if (r == col) continue;
            const Real f = A[r][col] / A[col][col];
            for (int q = col; q <= cnt; ++q) A[r][q] -= f * A[col][q];
        }
    }
    for (int q = 0; q < cnt; ++q) w[q] = A[q][cnt] / A[q][q];
    return true;
}

// Extent [lo, hi] along an axis of the cell at index j of a family of
// cells: primal (dual false) or dual, extending along the axis or not (a
// point). A dual cell extending along the axis crosses primal vertex j and
// spans [c_{j-1}, c_j]; unless `whole`, the part inside the domain.
KOKKOS_INLINE_FUNCTION void cell_extent(const AxisGrid& g, int j, bool extends, bool dual, bool whole, Real& lo,
                                        Real& hi)
{
    if (!dual) {
        lo = g.vertex(j);
        hi = extends ? g.vertex(j + 1) : lo;
        return;
    }
    if (!extends) {
        lo = hi = g.centre(j);
        return;
    }
    lo = g.centre(j - 1);
    hi = g.centre(j);
    if (!whole && !g.periodic) {
        lo = Kokkos::fmax(lo, g.origin);
        hi = Kokkos::fmin(hi, g.origin + g.length);
    }
}

} // namespace declib::stag::detail
