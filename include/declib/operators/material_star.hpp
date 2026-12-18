/**
 * @file material_star.hpp
 * @brief The diagonal Hodge star with its material coefficient as an input: \f$(c, x) \mapsto \star_{w(c)} x\f$.
 */
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "declib/geometry/material.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/hodge_star.hpp"

namespace declib {

namespace detail {
struct MaterialPairRules;
} // namespace detail

/**
 * @brief The diagonal Hodge star (or mass) with a material coefficient as its first input, so that
 *        materials (permittivity, permeability, conductivity, diffusivity) are differentiable inputs.
 *
 * The coefficient \f$c\f$ is a 0-form on the mesh of the star, read as Material::from_form() reads it:
 * hosted on the dual complex it is piecewise constant per primal \f$n\f$-cell, hosted on the primal
 * complex its vertex values are interpolated multilinearly. It is scalar, or valued in a trivial bundle of
 * rank \f$n\f$ for a diagonal tensor (components along the grid lines). The node is
 * \f[ y = \star_{w(c)} x, \qquad y_\sigma = \bar w_\sigma(c)\, (\star x)_\sigma, \f]
 * with \f$\star\f$ the diagonal star without a material and \f$\bar w_\sigma(c)\f$ the diamond average of
 * the coefficient over each primal–dual pair (MaterialOptions::average; Material::pair_weights() gives
 * the same values for Material::from_form() of \f$c\f$). With `reciprocal` the weights are
 * \f$1 / \bar w_\sigma\f$, the star of Material::reciprocal().
 *
 * Linear in \f$x\f$; in \f$c\f$ linear for the point and arithmetic averages without `reciprocal` (the
 * node is then bilinear), and a rational function of the sampled values otherwise (harmonic and layered
 * averages, reciprocals). The derivatives in both inputs are exact, with matrix-free transposes and
 * assembled matrices, and so are the second derivatives of every pair. The node reads no data.
 *
 * Rectilinear geometries and orthogonal grid-mapped geometries (as the diagonal material star);
 * HodgeScheme::Diagonal only. Full tensors are not inputs (use Material::from_form() for a fixed one).
 */
class MaterialHodgeStar final : public NaryOperator {
public:
    /**
     * @brief The star of @p domain with a coefficient in @p coefficient.
     * @param domain The space of \f$x\f$.
     * @param coefficient The space of \f$c\f$: a 0-form on the same mesh, scalar or of rank \f$n\f$.
     * @param options How the coefficient is averaged (MaterialOptions::average, series, reading, quadrature).
     * @param scheme The star's options: HodgeScheme::Diagonal.
     * @param reciprocal The weights \f$1 / \bar w\f$ (Material::reciprocal()).
     * @throws TypeError for another scheme, a coefficient on another mesh or of another type, a tensor
     *         coefficient on cells it does not apply to, or a geometry without diagonal material stars.
     */
    [[nodiscard]] static std::shared_ptr<const MaterialHodgeStar> create(SpacePtr domain, SpacePtr coefficient,
                                                                         MaterialOptions options = {},
                                                                         HodgeOptions scheme = {},
                                                                         bool reciprocal = false);

    ~MaterialHodgeStar() override;

    [[nodiscard]] int num_inputs() const noexcept override { return 2; }
    /// @brief Input 0 is the coefficient, input 1 the form.
    [[nodiscard]] const SpacePtr& input(int s) const override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const std::vector<const Form*>& x, Form& y) const override;
    /// @brief True for input 1; for input 0 with the point and arithmetic averages without `reciprocal`.
    [[nodiscard]] bool is_linear_in(int s) const noexcept override;
    /// @brief The derivative in the coefficient (input 0) or in the form (input 1) at @p x, following @p x.
    [[nodiscard]] OpPtr derivative(int s, const std::vector<const Form*>& x) const override;
    /// @brief True for every pair.
    [[nodiscard]] bool has_second_derivative(int s, int t) const noexcept override;
    void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u,
                                 Form& y) const override;
    void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& w, Form& z) const override;
    [[nodiscard]] std::string name() const override;

    /// @cond INTERNAL
    // The rows of the diagonal star times the averaged weight, written from
    // the coefficient's values (rectilinear geometries; on mapped ones the
    // node stays an opaque call).
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    // The transpose of the derivative in the coefficient stays the node's
    // own (it scatters each pair's weight gradient once; the gather form
    // recomputes it for every sample that reads a value, measured 2.5x
    // slower for the harmonic average).
    [[nodiscard]] bool lowers_adjoint(int s) const override { return s != 0; }
    /// @endcond

    /// @brief The star without a material, \f$\star\f$.
    [[nodiscard]] const std::shared_ptr<const HodgeStar>& base() const noexcept { return base_; }
    /// @brief The averaging options.
    [[nodiscard]] const MaterialOptions& options() const noexcept { return options_; }
    /// @brief True for the weights \f$1 / \bar w\f$.
    [[nodiscard]] bool reciprocal() const noexcept { return reciprocal_; }

    /**
     * @brief The weights \f$\bar w_\sigma(c)\f$: a form of range() with the weight of each pair in every
     *        component of its cell.
     */
    [[nodiscard]] Form weights(const Form& c) const;

private:
    friend std::shared_ptr<const MaterialHodgeStar> material_mass(SpacePtr, SpacePtr, MaterialOptions, HodgeOptions,
                                                                  bool);
    MaterialHodgeStar(SpacePtr domain, SpacePtr coefficient, MaterialOptions options,
                      std::shared_ptr<const HodgeStar> base, bool reciprocal);
    SpacePtr domain_, coefficient_;
    MaterialOptions options_;
    std::shared_ptr<const HodgeStar> base_;
    bool reciprocal_;
    std::shared_ptr<const detail::MaterialPairRules> rules_;
};

/**
 * @brief The mass of @p space (the Mass star, HodgeStar::mass()) with a coefficient in @p coefficient:
 *        for the diagonal scheme the star itself, as MaterialHodgeStar::create().
 */
[[nodiscard]] std::shared_ptr<const MaterialHodgeStar> material_mass(SpacePtr space, SpacePtr coefficient,
                                                                     MaterialOptions options = {},
                                                                     HodgeOptions scheme = {},
                                                                     bool reciprocal = false);

} // namespace declib
