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
    // The epsilon is scaled by the domain mean of omega (EpsilonScale::DomainMean) and the node carries its chain
    // rule (EpsilonChain): weights_exact and weights_piecewise then say what the weights are with the epsilon
    // held fixed.
    bool epsilon_chain = false;
};

// The chain rule through the epsilon of EpsilonScale::DomainMean on pencils, where every output reads one
// epsilon (InteriorKernel::epsilon_chain()). Per key k = (axis, fiber component): eps_k(omega) = eps s_k(omega) +
// floor, s_k the mean squared difference of the densities of neighbouring cells along the axis; M_k the mask of
// the outputs (in the range) that read eps_k. The weights are homogeneous of degree 0 in (omega, eps_k) with
// degrees 1 and 2, so the derivatives of the node in eps_k are those in omega along omega (Euler's relation):
//   dE/deps_k = -M_k E_omega[omega] / (2 eps_k).
class EpsilonChain {
public:
    EpsilonChain(std::shared_ptr<const InteriorKernel> kernel, const SpacePtr& range);
    [[nodiscard]] std::size_t size() const noexcept { return keys_.size(); }
    // The space of the masks: the range of the interior product.
    [[nodiscard]] const SpacePtr& space() const noexcept { return space_; }
    [[nodiscard]] const Form& mask(std::size_t k) const { return masks_[k]; }
    // eps_k(omega).
    [[nodiscard]] std::vector<Real> values(const Form& omega) const;
    // The derivative of eps_k at a along v; with (a, v) = (v, u), its second derivative along (v, u).
    [[nodiscard]] std::vector<Real> pairs(const Form& a, const Form& v) const;
    // The gradient of v -> pairs(a, v)[k].
    void gradient(const Form& a, std::size_t k, Form& out) const;
    // out = sum_k c_k M_k.
    void combine(const std::vector<Real>& c, Form& out) const;

private:
    std::shared_ptr<const InteriorKernel> kernel_;
    SpacePtr space_;
    std::vector<std::pair<int, int>> keys_;
    std::vector<Form> masks_;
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

// A linear operator that reads no form by reference (the exterior derivatives, boundary projections,
// identities): inside a composite that frozen_apply() lowers, it stays a linear node of itself.
class FixedLinear {
public:
    virtual ~FixedLinear() = default;
};

// Whether frozen_apply() may keep A as a linear node of itself inside a lowered composite: A reads no form
// by reference (FixedLinear, ExteriorDerivative, CovariantExteriorDerivative, VelocityGradient).
[[nodiscard]] bool reads_no_forms(const LinearOperator& A);

// A x as a node of the coefficient expressions: Lowerable::lower() of A, (*A)(x) for an operator that reads no
// forms, or nothing.
[[nodiscard]] std::optional<Expr> lower_operator(const OpPtr& A, const Lowerable::Coefficients& c, const Expr& x);
// A^T y likewise.
[[nodiscard]] std::optional<Expr> lower_operator_transpose(const OpPtr& A, const Lowerable::Coefficients& c,
                                                           const Expr& y);

// sum_s a_s terms_s, with the data of the terms (natural boundary data, exterior values) where a term may carry
// them: a lowered composite gives the data its operator writes.
[[nodiscard]] Expr combination_with_data(std::vector<Scalar> a, std::vector<Expr> terms);

// Leaf mode, for the stencil representation (lower_lowerable()): while a LeafScope lives on this thread,
// lower_operator() keeps every operator it cannot expand as a linear node of itself (not only those that read
// no forms), and coefficient_expr() gives a form that is not among the coefficients as a parameter of itself.
// The expansion then computes the operator's values; it is not differentiable in the held forms.
class LeafScope {
public:
    LeafScope();
    ~LeafScope();
    LeafScope(const LeafScope&) = delete;
    LeafScope& operator=(const LeafScope&) = delete;
};
[[nodiscard]] bool leaf_mode() noexcept;
// In leaf mode, a parameter expression of f (the same one for every call in the scope); null otherwise.
[[nodiscard]] const Expr* leaf_parameter(const Form* f);

// The expression of the coefficient form f, or null.
inline const Expr* coefficient_expr(const Lowerable::Coefficients& c, const Form* f)
{
    if (!f || f->has_exterior_values()) return nullptr;
    for (const auto& [form, e] : c)
        if (form == f) return &e;
    return leaf_parameter(f);
}

// The statements of a Lowerable linear operator A (LinearOperator::lower()'s default): its expansion in leaf
// mode, as a graph in its argument, inlined into one step (ir::lower_subgraph()). False when it has none.
[[nodiscard]] bool lower_lowerable(const LinearOperator& A, const Lowerable& L, ir::NodeBuilder& b);

} // namespace declib::detail
