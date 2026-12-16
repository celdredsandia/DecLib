// Internal: the options of the mass matrix of an inner product.
#pragma once

#include <string>

#include "declib/core/error.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/hodge_star.hpp"

namespace declib::detail {

// The star options of the mass matrix of the inner product on V: the
// options themselves, except for a cross-paired star (Galerkin or
// collocation), whose inner product is the mass matrix of the side with the
// metric (the Mass variant). On the other side <a, star b> is not
// symmetric: TypeError.
inline HodgeOptions mass_options(const FormSpace& V, HodgeOptions o, const char* who)
{
    if (!o.is_cross_paired()) return o;
    const int n = V.manifold().dimension();
    const Complex c = V.cells().complex;
    const int ks = c == Complex::Primal ? V.type().degree : n - V.type().degree;
    if (o.sparse_source(ks, n) != c)
        throw TypeError(std::string(who) +
                        ": the cross-paired star carries the metric on the other complex for these forms "
                        "(HodgeOptions::sparse_from); use that complex or the Mass variant");
    o.galerkin_variant = GalerkinVariant::Mass;
    o.collocation_variant = CollocationVariant::Mass;
    return o;
}

// The star options of the codifferential of forms on V. The cross-paired
// collocation star of primal-hosted forms uses its Mass variant: with
// P_{k-1}^T d~ = +- d^T P_k^T the nested star^{-1} d star is
// M_{k-1}^{-1} d^T M_k, which the Mass stars give with one solve (none for
// 1-forms) and without applying the pairing and its inverse.
//
// The same holds on the dual complex when both pairs carry the metric on the
// dual side (HodgeOptions::sparse_from): the codifferential of dual-hosted
// forms is then M~^{-1} d~^T M~. With the two pairs on different sides, or
// the metric on the other complex, the nested cross-paired stars are kept.
inline HodgeOptions codifferential_options(const FormSpace& V, HodgeOptions o)
{
    if (o.scheme != HodgeScheme::Collocation || o.collocation_variant != CollocationVariant::CrossPaired) return o;
    const int n = V.manifold().dimension();
    const Complex c = V.cells().complex;
    const int k = V.type().degree;
    // Primal k_s-cells of the pair of V and of the pair of d star V.
    const int ks = c == Complex::Primal ? k : n - k;
    const int ks2 = c == Complex::Primal ? k - 1 : n - k + 1;
    if (ks2 < 0 || ks2 > n) return o;
    if (o.sparse_source(ks, n) == c && o.sparse_source(ks2, n) == c) o.collocation_variant = CollocationVariant::Mass;
    return o;
}

} // namespace declib::detail
