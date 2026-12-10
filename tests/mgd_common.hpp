// Shared helpers of the MGD Hodge star tests (test_mgd_star.cpp,
// test_mgd_cross.cpp): the geometries of the identity and Poisson tests.
#pragma once

#include <algorithm>
#include <cmath>
#include <span>
#include <array>
#include <functional>
#include <memory>
#include <vector>

#include "common.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "mapped_common.hpp"

namespace declib::test::mgd {

using namespace declib::test::mapped;

constexpr std::array<bool, 3> all_periodic{true, true, true};
constexpr std::array<bool, 3> all_bounded{false, false, false};

// The geometries of the identity tests, with at least `order` cells per axis.
struct Case {
    const char* name;
    std::function<std::shared_ptr<const DiscreteManifold>(int, const GridMapping&, PetscInt)> make;
};

inline std::vector<Case> cases()
{
    auto box = [](test::AxisLayout l, bool periodic) {
        return [l, periodic](int n, const GridMapping& m, PetscInt N) {
            if (!periodic && test::is_shifted(l)) N = std::max<PetscInt>(N, stag::shifted_layout_min_cells);
            return test::make_box_manifold(n, {N, N + 1, N}, {1.3, 0.8, 1.1},
                                           periodic ? all_periodic : all_bounded, m, 1, {l, l, l});
        };
    };
    return {
        {"periodic", box(test::AxisLayout::UniformPrimal, true)},
        {"bounded uniform primal", box(test::AxisLayout::UniformPrimal, false)},
        {"bounded uniform dual", box(test::AxisLayout::UniformDual, false)},
        {"bounded shifted both", box(test::AxisLayout::ShiftedBoth, false)},
        {"analytic perturbed periodic",
         [](int n, const GridMapping& m, PetscInt N) {
             const Perturbed pm{n, 0.06};
             return analytic_manifold(n, all_periodic, [&](auto& o) {
                 o.map = pm.map();
                 o.jacobian = pm.jacobian();
             }, {N, N, N}, m);
         }},
        {"analytic annulus",
         [](int n, const GridMapping& m, PetscInt N) {
             if (n == 1)
                 return analytic_manifold(
                     1, all_bounded,
                     [&](auto& o) {
                         o.map = per_point(1, [](const Real* xi, Real* x) { x[0] = xi[0] + 0.1 * xi[0] * xi[0]; }, 1);
                     },
                     {N, N, N}, m);
             return analytic_manifold(n, all_bounded, [&](auto& o) {
                 annulus(n, o);
                 o.map = polar(n);
             }, {N, N, N}, m);
         }},
    };
}

// The bounded geometries of the Poisson tests on [0, 1]^n (or the annulus).
inline std::shared_ptr<const DiscreteManifold> poisson_manifold(int which, int n, PetscInt N, const GridMapping& m)
{
    const std::array<PetscInt, 3> nn{N, N, N};
    const Perturbed pm{n, 0.06};
    switch (which) {
    case 0: return test::make_manifold(n, N, false, m);
    case 1: return test::make_manifold(n, N, false, m, 1, PETSC_COMM_WORLD, 1, test::AxisLayout::UniformDual);
    case 2: return test::make_manifold(n, N, false, m, 1, PETSC_COMM_WORLD, 1, test::AxisLayout::ShiftedBoth);
    case 3:
        return analytic_manifold(n, all_bounded, [&](auto& o) {
            o.map = pm.map();
            o.jacobian = pm.jacobian();
        }, nn, m);
    case 4: return polynomial_manifold(n, all_bounded, pm.map(), [&](auto& o) { o.degree = 3; }, nn, m);
    case 6: return polynomial_manifold(n, all_bounded, pm.map(), [&](auto& o) { o.degree = 5; }, nn, m);
    default:
        return analytic_manifold(n, all_bounded, [&](auto& o) {
            annulus(n, o);
            o.map = polar(n);
        }, nn, m);
    }
}

inline const char* poisson_name(int which)
{
    static const char* names[] = {"uniform primal", "uniform dual", "shifted both", "analytic perturbed box",
                                  "CG3 perturbed box", "analytic annulus", "CG5 perturbed box"};
    return names[which];
}

// u = factor prod sin(pi x_a + c), the manufactured solution of the Poisson tests.
inline FormFunction product_sine(int n, Real c, Real factor)
{
    return [=](std::span<const Real> x, std::span<Scalar> v) {
        Real u = factor;
        for (int a = 0; a < n; ++a) u *= std::sin(test::pi * x[a] + c);
        v[0] = u;
    };
}

} // namespace declib::test::mgd
