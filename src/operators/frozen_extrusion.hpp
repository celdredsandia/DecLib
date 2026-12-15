// Internal: the frozen extrusion node of an interior product, and the hook through which frozen_apply()
// lowers a linear operator with held coefficients to a differentiable node.
#pragma once

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "declib/operators/composed.hpp"
#include "declib/operators/interior_product.hpp"

namespace declib::detail {

class InteriorKernel;

// What the frozen extrusion node of an interior product can be differentiated in (see
// InteriorProduct::frozen_extrusion()).
struct FrozenExtrusionTraits {
    bool reads_side = true;     // E depends on s (not the centered reconstruction)
    bool reads_weights = true;  // E depends on omega (a nonlinear reconstruction)
    bool side_piecewise = false; // zero is the active-branch derivative in s (the sign switch)
    bool side_exact = false;     // the derivative in s of a smooth switch on pencils (InteriorKernel::apply_side_derivative)
    // With the sign switch: the clip of a face bound's product correction reads the side velocities of s, a
    // piecewise-smooth derivative (InteriorKernel::apply_side_derivative), not zero.
    bool side_clip = false;
    bool weights_exact = false;  // the derivative of the weights is exact
    bool weights_piecewise = false; // ... or of the active branch
    // Bit i: Linearization::Approximate keeps the derivative in linear input 2 + i (the side and the weights
    // are always frozen there). frozen_apply() keeps only the operand of the operator it lowers.
    unsigned approximate_linear = 3u;
};

NaryPtr make_frozen_extrusion(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const InteriorKernel> kernel,
                              FrozenExtrusionPart part, FrozenExtrusionTraits traits);

// The frozen extrusion E(s, omega; w, beta; rho) of an interior product with a limiter whose derivatives come from
// InteriorKernel::apply_limited_derivative() (InteriorProduct::frozen_extrusion()): a mixing ratio, the carrier rho
// as input 4 (`carrier` true), or a face bound on block stencils (four inputs). FrozenExtrusionTraits::side_piecewise
// (the sign switch) gives the derivative in s, weights_piecewise those in omega and rho, approximate_linear as for
// make_frozen_extrusion().
NaryPtr make_limited_extrusion(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const InteriorKernel> kernel,
                               FrozenExtrusionPart part, FrozenExtrusionTraits traits, bool carrier);

// The node E of make_frozen_extrusion() or make_limited_extrusion() with FrozenExtrusionTraits::approximate_linear set to `mask`.
NaryPtr with_approximate_linear(const NaryPtr& E, unsigned mask);

// A linear operator T with coefficients it holds by reference that frozen_apply() can replace by a
// differentiable node of its coefficient expressions.
class Lowerable {
public:
    virtual ~Lowerable() = default;
    using Coefficients = std::vector<std::pair<Form*, Expr>>;
    // T w as a node of the expressions of the coefficients, or nothing when T reads a form that is not one of
    // them (or a coefficient with exterior values, which the nodes do not read).
    [[nodiscard]] virtual std::optional<Expr> lower(const Coefficients& c, const Expr& w) const = 0;
    // T^T y likewise.
    [[nodiscard]] virtual std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const = 0;
};

// The expression of the coefficient form f, or null.
inline const Expr* coefficient_expr(const Lowerable::Coefficients& c, const Form* f)
{
    if (!f || f->has_exterior_values()) return nullptr;
    for (const auto& [form, e] : c)
        if (form == f) return &e;
    return nullptr;
}

} // namespace declib::detail
