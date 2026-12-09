// Internal: the reference components of the pull-back of a form field
// through a mapped geometry.
#pragma once

#include <bit>
#include <span>
#include <vector>

#include "declib/geometry/geometry.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "stag/reference_grid.hpp"
#include "stag/small_matrix.hpp"

namespace declib::stag::detail {

// f gives the Cartesian components of a k-form (basis dx^D, r per basis
// element) at physical points; the result gives the components of its
// pull-back Phi^* f in the basis dxi^C at reference points:
// (Phi^* f)_C(xi) = sum_D f_D(Phi(xi)) det J[D, C].
inline FormFunction pull_back(const FormFunction& f, const MappedGeometry& g, int n, int k, int r)
{
    return [&g, f, n, k, r](std::span<const Real> xi, std::span<Scalar> out) {
        const std::size_t P = xi.size() / static_cast<std::size_t>(n);
        const int nb = num_basis(n, k);
        std::vector<Real> x(xi.size()), J(P * static_cast<std::size_t>(n * n));
        g.map(xi, x);
        g.jacobian(xi, J);
        std::vector<Scalar> phys(P * static_cast<std::size_t>(nb * r));
        f(std::span<const Real>(x), std::span<Scalar>(phys));
        std::vector<unsigned> sets;
        for (unsigned m = 0; m < (1u << n); ++m)
            if (std::popcount(m) == k) sets.push_back(m);
        for (std::size_t p = 0; p < P; ++p)
            for (unsigned C : sets) {
                const int ci = basis_index(C, n);
                for (int c = 0; c < r; ++c) {
                    Scalar s = 0;
                    for (unsigned D : sets)
                        s += phys[p * static_cast<std::size_t>(nb * r) + static_cast<std::size_t>(basis_index(D, n) * r + c)] *
                             minor_det(&J[p * static_cast<std::size_t>(n * n)], n, D, C);
                    out[p * static_cast<std::size_t>(nb * r) + static_cast<std::size_t>(ci * r + c)] = s;
                }
            }
    };
}

// The space of V's type on the reference grid of V's structured mapped
// geometry (same topology and mapping, so the same dof layout): where a
// rectilinear computation needs signs or supports that physical fields do
// not give on a curved grid (the de Rham map of a constant field).
inline SpacePtr reference_space(const declib::FormSpace& V)
{
    const auto& M = V.manifold_ptr();
    const declib::Geometry* ref = stag::reference_geometry(M->geometry());
    if (!ref) throw Error("reference_space: needs a structured mapped geometry");
    const auto R = declib::DiscreteManifold::create(std::shared_ptr<const declib::Topology>(M, &M->topology()),
                                            std::shared_ptr<const declib::Geometry>(M, ref), M->mapping());
    return R->space(V.type());
}

} // namespace declib::stag::detail
