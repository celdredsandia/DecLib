// Shared helpers for the C++ tests.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <memory>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "declib/declib.hpp"

namespace declib::test {

inline constexpr Real pi = std::numbers::pi_v<Real>;

using stag::AxisLayout;

// Grid kinds for operator identities: periodic, and bounded with each axis
// layout along every axis (make_manifold raises the cell count to
// stag::shifted_layout_min_cells for the shifted layouts).
struct GridKind {
    bool periodic;
    AxisLayout layout;
};
inline constexpr GridKind grid_kinds[] = {{true, AxisLayout::UniformPrimal},
                                          {false, AxisLayout::UniformPrimal},
                                          {false, AxisLayout::UniformDual},
                                          {false, AxisLayout::ShiftedDual},
                                          {false, AxisLayout::ShiftedBoth}};

// The layouts of a bounded axis.
inline constexpr AxisLayout bounded_layouts[] = {AxisLayout::UniformPrimal, AxisLayout::UniformDual,
                                                 AxisLayout::ShiftedDual, AxisLayout::ShiftedBoth};

// A short label for test messages.
inline std::string layout_label(AxisLayout l)
{
    switch (l) {
    case AxisLayout::UniformPrimal:
        return "uniform primal";
    case AxisLayout::UniformDual:
        return "uniform dual";
    case AxisLayout::ShiftedDual:
        return "shifted dual";
    default:
        return "shifted both";
    }
}

// A label for a grid kind: "periodic" or "bounded, <layout>".
inline std::string grid_label(bool periodic, AxisLayout l)
{
    return periodic ? "periodic" : "bounded, " + layout_label(l);
}

// True for a shifted layout.
inline bool is_shifted(AxisLayout l) { return l == AxisLayout::ShiftedDual || l == AxisLayout::ShiftedBoth; }

// A structured manifold on [0, L]^n with N cells per axis (at least
// stag::shifted_layout_min_cells on a bounded axis with a shifted layout).
inline std::shared_ptr<const DiscreteManifold>
make_manifold(int n, PetscInt N, bool periodic, GridMapping mapping = GridMapping::straight_on_primal(), Real L = 1,
              MPI_Comm comm = PETSC_COMM_WORLD, int stencil_width = 1, AxisLayout layout = AxisLayout::UniformPrimal)
{
    if (!periodic && is_shifted(layout)) N = std::max<PetscInt>(N, stag::shifted_layout_min_cells);
    const auto b = periodic ? stag::Boundary::Periodic : stag::Boundary::Ghosted;
    auto build = [&]<int Dim>() {
        typename stag::Topology<Dim>::Options o;
        o.cells.fill(N);
        o.boundary.fill(b);
        o.stencil_width = stencil_width;
        auto topo = stag::Topology<Dim>::create(comm, o);
        typename stag::RectilinearGeometry<Dim>::Options g;
        g.lengths.fill(L);
        g.layout.fill(layout);
        auto geom = stag::RectilinearGeometry<Dim>::create(topo, g);
        return DiscreteManifold::create(topo, geom, mapping);
    };
    switch (n) {
    case 1: return build.template operator()<1>();
    case 2: return build.template operator()<2>();
    default: return build.template operator()<3>();
    }
}

// A structured manifold on [0, L_0] x ... with its own cell count, length,
// boundary and layout per axis (spacing h_a = L_a / N_a, or L_a / (N_a + 1)
// with uniform dual cells on a bounded axis).
inline std::shared_ptr<const DiscreteManifold>
make_box_manifold(int n, std::array<PetscInt, 3> cells, std::array<Real, 3> lengths, std::array<bool, 3> periodic,
                  GridMapping mapping = GridMapping::straight_on_primal(), int stencil_width = 1,
                  std::array<AxisLayout, 3> layout = {AxisLayout::UniformPrimal, AxisLayout::UniformPrimal,
                                                      AxisLayout::UniformPrimal})
{
    auto build = [&]<int Dim>() {
        typename stag::Topology<Dim>::Options o;
        typename stag::RectilinearGeometry<Dim>::Options g;
        for (int a = 0; a < Dim; ++a) {
            o.cells[a] = cells[a];
            o.boundary[a] = periodic[a] ? stag::Boundary::Periodic : stag::Boundary::Ghosted;
            g.lengths[a] = lengths[a];
            g.layout[a] = layout[a];
        }
        o.stencil_width = stencil_width;
        auto topo = stag::Topology<Dim>::create(PETSC_COMM_WORLD, o);
        return DiscreteManifold::create(topo, stag::RectilinearGeometry<Dim>::create(topo, g), mapping);
    };
    switch (n) {
    case 1: return build.template operator()<1>();
    case 2: return build.template operator()<2>();
    default: return build.template operator()<3>();
    }
}

// A form with random values in [-1, 1]. Every call draws from a new seed
// (and every rank from its own), so two forms made on one space differ and
// checks such as <a, A b> = <b, A a> compare two different numbers. The
// seeds restart in every test, so a test draws the same values alone, in a
// filtered run or in the whole suite, whatever the other tests draw.
inline Form random_form(const SpacePtr& space)
{
    Form f = space->zeros();
    PetscRandom rnd;
    PetscRandomCreate(PETSC_COMM_WORLD, &rnd);
    PetscRandomSetInterval(rnd, -1, 1);
    static unsigned long calls = 0;
    static const ::testing::TestInfo* test = nullptr;
    const ::testing::TestInfo* now = ::testing::UnitTest::GetInstance()->current_test_info();
    if (now != test) {
        test = now;
        calls = 0;
    }
    int rank = 0;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    PetscRandomSetSeed(rnd, 0x9e3779b9UL + 7919UL * (++calls) + 104729UL * static_cast<unsigned long>(rank));
    PetscRandomSeed(rnd);
    VecSetRandom(f.global_vec(), rnd);
    PetscRandomDestroy(&rnd);
    return f;
}

inline Real dot(const Form& a, const Form& b)
{
    Scalar r;
    VecDot(a.global_vec(), b.global_vec(), &r);
    return r;
}

// Max-norm of a - b.
inline Real diff_max(const Form& a, const Form& b)
{
    Form t = a.copy();
    t.axpy(-1, b);
    return t.norm_max();
}

inline Real mat_diff_norm(Mat A, Mat B)
{
    Mat C;
    MatDuplicate(A, MAT_COPY_VALUES, &C);
    MatAXPY(C, -1, B, DIFFERENT_NONZERO_PATTERN);
    Real r;
    MatNorm(C, NORM_FROBENIUS, &r);
    MatDestroy(&C);
    return r;
}

inline int binomial(int n, int k)
{
    int r = 1;
    for (int i = 0; i < k; ++i) r = r * (n - i) / (i + 1);
    return r;
}

// Bit masks of the basis k-forms dx^I in basis order (lexicographic, which
// for n <= 3 is the order of the masks).
inline std::vector<unsigned> basis(int n, int k)
{
    std::vector<unsigned> b;
    for (unsigned m = 0; m < (1u << n); ++m)
        if (std::popcount(m) == k) b.push_back(m);
    return b;
}

// How the tests read a coefficient function: dx-coefficients, except for a
// 1-form in 2D, which must name its reading and is read as a 1-form (the
// OneForm reading is numerically the same as Components).
inline FieldKind components_kind(const FormSpace& space)
{
    return space.type().degree == 1 && space.manifold().dimension() == 2 ? FieldKind::OneForm : FieldKind::Components;
}

// The de Rham map of a function given by its dx-coefficients.
inline Form from_components(const SpacePtr& space, const FormFunction& omega, Quadrature quad = {})
{
    return space->from_function(omega, components_kind(*space), quad);
}

// A smooth periodic k-form w = sum_I f_I dx^I on the unit cube with
// f_I = prod_a sin(2 pi m_a x_a + phase_{I,a}), so -lap f_I = lambda f_I.
struct TrigForm {
    int n;
    int k;
    std::array<int, 3> m{1, 2, 1};

    Real phase(int I, int a) const { return 0.3 + 0.7 * I + 1.1 * a; }

    Real lambda() const
    {
        Real s = 0;
        for (int a = 0; a < n; ++a) s += m[a] * m[a];
        return 4 * pi * pi * s;
    }

    Real f(int I, std::span<const Real> x) const
    {
        Real v = 1;
        for (int a = 0; a < n; ++a) v *= std::sin(2 * pi * m[a] * x[a] + phase(I, a));
        return v;
    }

    Real df(int I, int b, std::span<const Real> x) const
    {
        Real v = 1;
        for (int a = 0; a < n; ++a) {
            const Real t = 2 * pi * m[a] * x[a] + phase(I, a);
            v *= a == b ? 2 * pi * m[a] * std::cos(t) : std::sin(t);
        }
        return v;
    }

    FormFunction value() const
    {
        return [*this](std::span<const Real> x, std::span<Scalar> out) {
            for (int I = 0; I < binomial(n, k); ++I) out[I] = f(I, x);
        };
    }

    FormFunction laplacian() const
    {
        return [*this](std::span<const Real> x, std::span<Scalar> out) {
            for (int I = 0; I < binomial(n, k); ++I) out[I] = lambda() * f(I, x);
        };
    }

    // dw = sum_I sum_b df_I/dx_b dx^b ^ dx^I.
    FormFunction derivative() const
    {
        return [*this](std::span<const Real> x, std::span<Scalar> out) {
            const auto src = basis(n, k);
            const auto dst = basis(n, k + 1);
            for (std::size_t J = 0; J < dst.size(); ++J) out[J] = 0;
            for (std::size_t I = 0; I < src.size(); ++I)
                for (int b = 0; b < n; ++b) {
                    if ((src[I] >> b) & 1u) continue;
                    const unsigned mask = src[I] | (1u << b);
                    const int sign = (std::popcount(src[I] & ((1u << b) - 1u)) % 2) ? -1 : 1;
                    for (std::size_t J = 0; J < dst.size(); ++J)
                        if (dst[J] == mask) out[J] += sign * df(static_cast<int>(I), b, x);
                }
        };
    }
};

// A smooth vector field u(x) on R^n.
using VectorField = std::function<void(std::span<const Real>, Real*)>;

// i_u vol = sum_b (-1)^b u^b dx^{b^c}, a twisted (n-1)-form.
inline FormFunction flux_of(const VectorField& u, int n)
{
    return [u, n](std::span<const Real> x, std::span<Scalar> out) {
        Real v[3] = {0, 0, 0};
        u(x, v);
        const auto B = basis(n, n - 1);
        for (std::size_t I = 0; I < B.size(); ++I)
            for (int b = 0; b < n; ++b)
                if (B[I] == (~(1u << b) & ((1u << n) - 1u))) out[I] = ((b % 2) ? -1 : 1) * v[b];
    };
}

// u^flat = sum_b u^b dx^b, a straight 1-form.
inline FormFunction circulation_of(const VectorField& u, int /*n*/)
{
    return [u](std::span<const Real> x, std::span<Scalar> out) {
        Real v[3] = {0, 0, 0};
        u(x, v);
        for (std::size_t b = 0; b < out.size(); ++b) out[b] = v[b];
    };
}

// The components u^b as a vector-valued 0-form.
inline FormFunction vector_of(const VectorField& u, int /*n*/)
{
    return [u](std::span<const Real> x, std::span<Scalar> out) {
        Real v[3] = {0, 0, 0};
        u(x, v);
        for (std::size_t b = 0; b < out.size(); ++b) out[b] = v[b];
    };
}

// i_u w for a k-form w given by `omega`: sum_I sum_{b in I} (-1)^{pos(b, I)} u^b w_I dx^{I - b}.
inline FormFunction interior_of(const VectorField& u, const FormFunction& omega, int n, int k)
{
    return [u, omega, n, k](std::span<const Real> x, std::span<Scalar> out) {
        Real v[3] = {0, 0, 0};
        u(x, v);
        const auto src = basis(n, k);
        const auto dst = basis(n, k - 1);
        std::vector<Scalar> w(src.size());
        omega(x, std::span<Scalar>(w));
        for (std::size_t J = 0; J < dst.size(); ++J) out[J] = 0;
        for (std::size_t I = 0; I < src.size(); ++I)
            for (int b = 0; b < n; ++b) {
                if (!((src[I] >> b) & 1u)) continue;
                const int sign = (std::popcount(src[I] & ((1u << b) - 1u)) % 2) ? -1 : 1;
                for (std::size_t J = 0; J < dst.size(); ++J)
                    if (dst[J] == (src[I] & ~(1u << b))) out[J] += sign * v[b] * w[I];
            }
    };
}

// A smooth periodic velocity field.
inline VectorField smooth_velocity()
{
    return [](std::span<const Real> x, Real* v) {
        for (std::size_t a = 0; a < x.size(); ++a)
            v[a] = 0.5 + 0.4 * std::sin(2 * pi * x[(a + 1) % x.size()] + 0.3 * a) * std::cos(2 * pi * x[a]);
    };
}

inline const char* mapping_name(const GridMapping& m)
{
    return m == GridMapping::straight_on_primal() ? "straight_on_primal" : "twisted_on_primal";
}

} // namespace declib::test
