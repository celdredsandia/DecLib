#include "stag/block_tables.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "declib/core/error.hpp"

namespace declib::detail {

namespace {

using LD = long double;

// int_{-1/2}^{1/2} x^p dx.
LD unit_moment(int p) { return (p % 2 != 0) ? LD(0) : std::pow(LD(0.5), p) / LD(p + 1); }

// Average of x^p over [o - 1/2, o + 1/2], or its value at o.
LD cell_moment(int p, int o, bool averaged)
{
    if (!averaged) return p == 0 ? LD(1) : std::pow(LD(o), p);
    const LD hi = LD(o) + LD(0.5), lo = LD(o) - LD(0.5);
    return (std::pow(hi, p + 1) - std::pow(lo, p + 1)) / LD(p + 1);
}

// p (p-1) ... (p-a+1).
LD falling(int p, int a)
{
    LD f = 1;
    for (int i = 0; i < a; ++i) f *= LD(p - i);
    return f;
}

// Solves A X = B in place (A: m x m, B: m x r, row-major), partial pivoting.
void solve(std::vector<LD>& A, std::vector<LD>& B, int m, int r)
{
    for (int c = 0; c < m; ++c) {
        int piv = c;
        for (int i = c + 1; i < m; ++i)
            if (std::fabs(A[i * m + c]) > std::fabs(A[piv * m + c])) piv = i;
        if (std::fabs(A[piv * m + c]) < LD(1e-14)) throw Error("block reconstruction: singular least-squares system");
        if (piv != c) {
            for (int j = 0; j < m; ++j) std::swap(A[c * m + j], A[piv * m + j]);
            for (int j = 0; j < r; ++j) std::swap(B[c * r + j], B[piv * r + j]);
        }
        for (int i = 0; i < m; ++i) {
            if (i == c) continue;
            const LD f = A[i * m + c] / A[c * m + c];
            if (f == LD(0)) continue;
            for (int j = c; j < m; ++j) A[i * m + j] -= f * A[c * m + j];
            for (int j = 0; j < r; ++j) B[i * r + j] -= f * B[c * r + j];
        }
    }
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < r; ++j) B[i * r + j] /= A[i * m + i];
}

} // namespace

BlockTables make_block_tables(int n, int L, unsigned masks, const int* periodic)
{
    if (n < 1 || n > 3 || L < 1 || L > 2) throw Error("block reconstruction: bad dimension or level");
    BlockTables t;
    t.n = n;
    t.L = L;
    // Monomials of total degree <= 2L, by degree.
    int nc = 0;
    for (int deg = 0; deg <= 2 * L; ++deg)
        for (int e2 = 0; e2 <= (n > 2 ? deg : 0); ++e2)
            for (int e1 = 0; e1 <= (n > 1 ? deg - e2 : 0); ++e1) {
                const int e0 = deg - e1 - e2;
                t.exps[nc][0] = static_cast<signed char>(e0);
                t.exps[nc][1] = static_cast<signed char>(e1);
                t.exps[nc][2] = static_cast<signed char>(e2);
                ++nc;
            }
    for (int l = 1; l <= L; ++l) {
        int c = 0;
        for (int i = 0; i < nc; ++i)
            if (t.exps[i][0] + t.exps[i][1] + t.exps[i][2] <= 2 * l) ++c;
        t.ncoef[l] = c;
        int cells = 1;
        for (int a = 0; a < n; ++a) cells *= 2 * l + 1;
        t.ncell[l] = cells;
    }
    // Smoothness indicator matrices.
    for (int l = 1; l <= L; ++l) {
        const int m = t.ncoef[l];
        t.h_off[l] = static_cast<int>(t.data.size());
        t.data.resize(t.data.size() + std::size_t(m) * m, Scalar(0));
        Scalar* H = t.data.data() + t.h_off[l];
        const int kappa = 2 * l;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) {
                LD s = 0;
                for (int a2 = 0; a2 <= (n > 2 ? kappa : 0); ++a2)
                    for (int a1 = 0; a1 <= (n > 1 ? kappa - a2 : 0); ++a1)
                        for (int a0 = 0; a0 <= kappa - a1 - a2; ++a0) {
                            if (a0 + a1 + a2 == 0) continue;
                            const int al[3] = {a0, a1, a2};
                            LD term = 1;
                            for (int a = 0; a < 3 && term != LD(0); ++a) {
                                const int p = t.exps[i][a], q = t.exps[j][a];
                                if (p < al[a] || q < al[a]) {
                                    term = 0;
                                    break;
                                }
                                term *= falling(p, al[a]) * falling(q, al[a]) * unit_moment(p + q - 2 * al[a]);
                            }
                            s += term;
                        }
                H[i * m + j] = Scalar(s);
            }
    }
    // Least-squares maps.
    t.offsets.assign(std::size_t(8) * 3 * ix_block_codes, -1);
    for (unsigned mask = 0; mask < (1u << n); ++mask) {
        if (!((masks >> mask) & 1u)) continue;
        for (int l = 1; l <= L; ++l) {
            const int m = t.ncoef[l], cells = t.ncell[l], w = 2 * l + 1;
            int smin[3] = {0, 0, 0}, smax[3] = {0, 0, 0};
            for (int a = 0; a < n; ++a)
                if (!periodic[a]) {
                    smin[a] = -l;
                    smax[a] = l;
                }
            for (int s2 = smin[2]; s2 <= smax[2]; ++s2)
                for (int s1 = smin[1]; s1 <= smax[1]; ++s1)
                    for (int s0 = smin[0]; s0 <= smax[0]; ++s0) {
                        const int s[3] = {s0, s1, s2};
                        // Moments of every monomial on every cell.
                        std::vector<LD> A(std::size_t(cells) * m);
                        int centre = -1;
                        for (int q = 0; q < cells; ++q) {
                            int o[3] = {0, 0, 0}, rest = q;
                            for (int a = 0; a < n; ++a) {
                                o[a] = s[a] - l + rest % w;
                                rest /= w;
                            }
                            if (o[0] == 0 && o[1] == 0 && o[2] == 0) centre = q;
                            for (int i = 0; i < m; ++i) {
                                LD v = 1;
                                for (int a = 0; a < n; ++a) v *= cell_moment(t.exps[i][a], o[a], (mask >> a) & 1u);
                                A[std::size_t(q) * m + i] = v;
                            }
                        }
                        // KKT system: min sum_{q != centre} (A_q c - u_q)^2
                        // subject to A_centre c = u_centre.
                        const int K = m + 1;
                        std::vector<LD> S(std::size_t(K) * K, 0), R(std::size_t(K) * cells, 0);
                        for (int q = 0; q < cells; ++q) {
                            if (q == centre) continue;
                            for (int i = 0; i < m; ++i) {
                                for (int j = 0; j < m; ++j) S[i * K + j] += A[q * m + i] * A[q * m + j];
                                R[i * cells + q] += A[q * m + i];
                            }
                        }
                        for (int i = 0; i < m; ++i) {
                            S[i * K + m] = A[centre * m + i];
                            S[m * K + i] = A[centre * m + i];
                        }
                        R[m * cells + centre] = 1;
                        solve(S, R, K, cells);
                        const int code = block_code(s, n);
                        t.offsets[(std::size_t(mask) * 3 + l) * ix_block_codes + code] =
                            static_cast<int>(t.data.size());
                        for (int i = 0; i < m; ++i)
                            for (int q = 0; q < cells; ++q) t.data.push_back(Scalar(R[i * cells + q]));
                    }
        }
    }
    return t;
}

} // namespace declib::detail
