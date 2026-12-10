// Internal: the options of the mass matrix of an inner product.
#pragma once

#include <string>

#include "declib/core/error.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/hodge_star.hpp"

namespace declib::detail {

// The star options of the mass matrix of the inner product on V: the
// options themselves, except for the cross-paired Galerkin star, whose
// inner product is the Galerkin mass matrix of the side with the metric
// (GalerkinVariant::Mass). On the other side <a, star b> is not symmetric:
// TypeError.
inline HodgeOptions mass_options(const FormSpace& V, HodgeOptions o, const char* who)
{
    if (o.scheme != HodgeScheme::Galerkin || o.galerkin_variant != GalerkinVariant::CrossPaired) return o;
    const int n = V.manifold().dimension();
    const Complex c = V.cells().complex;
    const int ks = c == Complex::Primal ? V.type().degree : n - V.type().degree;
    if (o.sparse_source(ks, n) != c)
        throw TypeError(std::string(who) +
                        ": the cross-paired star carries the metric on the other complex for these forms "
                        "(HodgeOptions::sparse_from); use that complex or GalerkinVariant::Mass");
    o.galerkin_variant = GalerkinVariant::Mass;
    return o;
}

} // namespace declib::detail
