#include "stag/block_tables.hpp"

#include <cmath>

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

} // namespace

AxisFit make_axis_fit(int L, int s, bool averaged)
{
    const int w = 2 * L + 1;
    const auto at = [w](int i, int q) { return static_cast<std::size_t>(i * w + q); };
    // Gram-Schmidt from the monomials, twice (the first pass leaves the round-off of large shifts).
    std::vector<LD> value(at(w, 0)), mono(at(w, 0), 0);
    for (int i = 0; i < w; ++i) {
        for (int q = 0; q < w; ++q) value[at(i, q)] = cell_moment(i, s - L + q, averaged);
        mono[at(i, i)] = 1; // (transposed: [i][m])
        for (int pass = 0; pass < 2; ++pass)
            for (int j = 0; j < i; ++j) {
                LD dot = 0;
                for (int q = 0; q < w; ++q) dot += value[at(i, q)] * value[at(j, q)];
                for (int q = 0; q < w; ++q) value[at(i, q)] -= dot * value[at(j, q)];
                for (int m = 0; m <= j; ++m) mono[at(i, m)] -= dot * mono[at(j, m)];
            }
        LD norm = 0;
        for (int q = 0; q < w; ++q) norm += value[at(i, q)] * value[at(i, q)];
        norm = std::sqrt(norm);
        for (int q = 0; q < w; ++q) value[at(i, q)] /= norm;
        for (int m = 0; m <= i; ++m) mono[at(i, m)] /= norm;
    }
    // (The zeros of even and odd polynomials exact: the generated code leaves their terms out.)
    const auto clean = [](LD x) { return std::fabs(x) < LD(1e-15) ? Scalar(0) : Scalar(x); };
    AxisFit f;
    f.L = L;
    f.at.resize(value.size());
    f.monomial.resize(mono.size());
    for (int i = 0; i < w; ++i) {
        LD c = 0;
        for (int q = 0; q < w; ++q) f.at[at(i, q)] = clean(value[at(i, q)]);
        for (int m = 0; m <= i; ++m) {
            f.monomial[at(m, i)] = clean(mono[at(i, m)]);
            c += mono[at(i, m)] * cell_moment(m, 0, averaged);
        }
        f.centre.push_back(clean(c));
    }
    return f;
}

BlockTables make_block_tables(int n, int L)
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
    }
    // Smoothness indicator matrices.
    for (int l = 1; l <= L; ++l) {
        const int m = t.ncoef[l];
        auto& H = t.indicator[l];
        H.resize(static_cast<std::size_t>(m) * m);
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
                H[static_cast<std::size_t>(i * m + j)] = Scalar(s);
            }
    }
    return t;
}

} // namespace declib::detail
