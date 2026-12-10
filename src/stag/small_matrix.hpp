// Internal: small dense matrix helpers (n <= 3) for the mapped geometries.
#pragma once

#include <algorithm>
#include <cmath>

#include "declib/core/types.hpp"

namespace declib::stag::detail {

// Determinant of the k x k submatrix of the row-major m x n matrix J with
// the rows in `rows` and the columns in `cols` (bit masks, k <= 3).
inline Real minor_det(const Real* J, int n, unsigned rows, unsigned cols)
{
    int r[3], c[3], k = 0, kc = 0;
    for (int i = 0; i < 3; ++i)
        if ((rows >> i) & 1u) r[k++] = i;
    for (int i = 0; i < 3; ++i)
        if ((cols >> i) & 1u) c[kc++] = i;
    auto e = [&](int i, int j) { return J[r[i] * n + c[j]]; };
    switch (k) {
    case 0: return 1;
    case 1: return e(0, 0);
    case 2: return e(0, 0) * e(1, 1) - e(0, 1) * e(1, 0);
    default:
        return e(0, 0) * (e(1, 1) * e(2, 2) - e(1, 2) * e(2, 1)) - e(0, 1) * (e(1, 0) * e(2, 2) - e(1, 2) * e(2, 0)) +
               e(0, 2) * (e(1, 0) * e(2, 1) - e(1, 1) * e(2, 0));
    }
}

// k-dimensional volume element sqrt(det(J_A^T J_A)) of the columns A of J (m = n).
inline Real volume_element(const Real* J, int n, unsigned cols)
{
    int c[3], k = 0;
    for (int i = 0; i < 3; ++i)
        if ((cols >> i) & 1u) c[k++] = i;
    if (k == 0) return 1;
    if (k == n) return std::abs(minor_det(J, n, (1u << n) - 1u, cols));
    Real G[3][3];
    for (int a = 0; a < k; ++a)
        for (int b = 0; b < k; ++b) {
            Real s = 0;
            for (int i = 0; i < n; ++i) s += J[i * n + c[a]] * J[i * n + c[b]];
            G[a][b] = s;
        }
    if (k == 1) return std::sqrt(G[0][0]);
    return std::sqrt(std::max<Real>(0, G[0][0] * G[1][1] - G[0][1] * G[1][0]));
}

// Solve the n x n system J d = rhs in place (n <= 3), by Cramer's rule.
inline bool solve_small(const Real* J, int n, Real* rhs)
{
    const unsigned all = (1u << n) - 1u;
    const Real det = minor_det(J, n, all, all);
    if (!(std::abs(det) > 0) || !std::isfinite(det)) return false;
    Real out[3] = {0, 0, 0};
    for (int a = 0; a < n; ++a) {
        Real M[9];
        for (int i = 0; i < n; ++i)
            for (int b = 0; b < n; ++b) M[i * n + b] = b == a ? rhs[i] : J[i * n + b];
        out[a] = minor_det(M, n, all, all) / det;
    }
    for (int a = 0; a < n; ++a) rhs[a] = out[a];
    return true;
}

// The inverse of the row-major n x n matrix J into inv (row-major). With
// `orthogonal` the columns of J are orthogonal (an orthogonal map,
// J = R diag(h)), so J^{-1} = diag(h)^{-2} J^T and no system is solved;
// otherwise Cramer's rule. False on a singular J.
inline bool inverse_jacobian(const Real* J, int n, Real* inv, bool orthogonal)
{
    if (orthogonal) {
        for (int b = 0; b < n; ++b) {
            Real h2 = 0;
            for (int i = 0; i < n; ++i) h2 += J[i * n + b] * J[i * n + b];
            if (!(h2 > 0) || !std::isfinite(h2)) return false;
            for (int c = 0; c < n; ++c) inv[b * n + c] = J[c * n + b] / h2;
        }
        return true;
    }
    for (int c = 0; c < n; ++c) {
        Real col[3] = {0, 0, 0};
        col[c] = 1;
        if (!solve_small(J, n, col)) return false;
        for (int b = 0; b < n; ++b) inv[b * n + c] = col[b];
    }
    return true;
}

// Unit tangents of the coordinate lines: the columns of J normalized, as
// the columns of the row-major n x n matrix R (the grid frame of an
// orthogonal map).
inline void grid_frame(const Real* J, int n, Real* R)
{
    for (int a = 0; a < n; ++a) {
        Real s = 0;
        for (int i = 0; i < n; ++i) s += J[i * n + a] * J[i * n + a];
        s = std::sqrt(s);
        for (int i = 0; i < n; ++i) R[i * n + a] = J[i * n + a] / s;
    }
}

// K <- R K R^T with R the grid frame of J: a diagonal tensor given by its
// components along the coordinate lines, in Cartesian components.
inline void rotate_to_grid_frame(const Real* J, int n, Real* K)
{
    Real R[9], T[9];
    grid_frame(J, n, R);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            Real s = 0;
            for (int a = 0; a < n; ++a) s += R[i * n + a] * K[a * n + a] * R[j * n + a];
            T[i * n + j] = s;
        }
    for (int i = 0; i < n * n; ++i) K[i] = T[i];
}

} // namespace declib::stag::detail
