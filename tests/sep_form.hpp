// A smooth k-form of separable terms with closed-form d, Euclidean star and
// codifferential, for convergence tests with boundary data.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <span>
#include <vector>

#include "common.hpp"

namespace declib::test {

// A k-form whose coefficients are sums of separable terms
// c prod_a sin(w_a x_a + p_a), with the same frequencies w_a in every term,
// so the set is closed under d and the Euclidean star, and
// -lap = lambda = sum_a w_a^2 on every term.
struct SepForm {
    struct Term {
        Real c;
        std::array<Real, 3> p;
    };
    int n = 1;
    int k = 0;
    std::array<Real, 3> w{0.9 * test::pi, 1.3 * test::pi, 0.7 * test::pi};
    std::vector<std::vector<Term>> comp; // one list of terms per basis element

    static SepForm make(int n, int k)
    {
        SepForm f{n, k};
        const auto B = test::basis(n, k);
        f.comp.resize(B.size());
        for (std::size_t I = 0; I < B.size(); ++I) {
            Term t{1 + 0.5 * static_cast<Real>(I), {}};
            for (int a = 0; a < 3; ++a) t.p[static_cast<std::size_t>(a)] = 0.3 + 0.7 * static_cast<Real>(I) + 1.1 * a;
            f.comp[I].push_back(t);
        }
        return f;
    }

    [[nodiscard]] Real lambda() const
    {
        Real s = 0;
        for (int a = 0; a < n; ++a) s += w[static_cast<std::size_t>(a)] * w[static_cast<std::size_t>(a)];
        return s;
    }

    [[nodiscard]] SepForm empty(int degree) const
    {
        SepForm f{n, degree, w, {}};
        f.comp.resize(test::basis(n, degree).size());
        return f;
    }

    [[nodiscard]] SepForm scaled(Real s) const
    {
        SepForm f = *this;
        for (auto& terms : f.comp)
            for (auto& t : terms) t.c *= s;
        return f;
    }

    // d(f dx^I) = sum_b df/dx_b dx^b ^ dx^I.
    [[nodiscard]] SepForm d() const
    {
        SepForm out = empty(k + 1);
        const auto src = test::basis(n, k), dst = test::basis(n, k + 1);
        for (std::size_t I = 0; I < src.size(); ++I)
            for (int b = 0; b < n; ++b) {
                if ((src[I] >> b) & 1u) continue;
                const unsigned mask = src[I] | (1u << b);
                const Real sign = (std::popcount(src[I] & ((1u << b) - 1u)) % 2) ? -1 : 1;
                const auto J = static_cast<std::size_t>(std::find(dst.begin(), dst.end(), mask) - dst.begin());
                for (Term t : comp[I]) {
                    t.c *= sign * w[static_cast<std::size_t>(b)];
                    t.p[static_cast<std::size_t>(b)] += test::pi / 2;
                    out.comp[J].push_back(t);
                }
            }
        return out;
    }

    // *dx^I = eps(I, I^c) dx^{I^c}.
    [[nodiscard]] SepForm star() const
    {
        SepForm out = empty(n - k);
        const auto src = test::basis(n, k), dst = test::basis(n, n - k);
        const unsigned all = (1u << n) - 1u;
        for (std::size_t I = 0; I < src.size(); ++I) {
            const unsigned c = all & ~src[I];
            int inversions = 0; // pairs (i in I, j in I^c) with i > j
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < i; ++j)
                    if (((src[I] >> i) & 1u) && ((c >> j) & 1u)) ++inversions;
            const auto J = static_cast<std::size_t>(std::find(dst.begin(), dst.end(), c) - dst.begin());
            for (Term t : comp[I]) {
                if (inversions % 2) t.c = -t.c;
                out.comp[J].push_back(t);
            }
        }
        return out;
    }

    // delta = (-1)^(n(k+1)+1) * d *.
    [[nodiscard]] SepForm codifferential() const
    {
        const Real sign = ((n * (k + 1) + 1) % 2 == 0) ? 1 : -1;
        return star().d().star().scaled(sign);
    }

    [[nodiscard]] FormFunction function() const
    {
        return [f = *this](std::span<const Real> x, std::span<Scalar> out) {
            for (std::size_t I = 0; I < f.comp.size(); ++I) {
                Real v = 0;
                for (const auto& t : f.comp[I]) {
                    Real p = t.c;
                    for (int a = 0; a < f.n; ++a)
                        p *= std::sin(f.w[static_cast<std::size_t>(a)] * x[static_cast<std::size_t>(a)] +
                                      t.p[static_cast<std::size_t>(a)]);
                    v += p;
                }
                out[I] = v;
            }
        };
    }

    [[nodiscard]] FieldKind kind() const { return n == 2 && k == 1 ? FieldKind::OneForm : FieldKind::Components; }
};

} // namespace declib::test
