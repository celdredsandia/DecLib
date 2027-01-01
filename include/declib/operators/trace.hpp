/**
 * @file trace.hpp
 * @brief The trace of forms on the boundary.
 */
#pragma once

#include <memory>

#include "declib/forms/form_space.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib {

/**
 * @brief The trace \f$\operatorname{tr} : \Lambda^k(M) \to \Lambda^k(\partial M)\f$.
 *
 * Restricts a \f$k\f$-form hosted on the primal complex to the primal
 * \f$k\f$-cells that lie in the boundary: the discrete pullback by the
 * inclusion \f$\partial M \hookrightarrow M\f$. It is metric-free and
 * commutes with the de Rham map, \f$\operatorname{tr} R(\omega) = R_\partial(\operatorname{tr} \omega)\f$.
 * Its range is `domain->boundary_space()` (see BoundaryFormSpace); its
 * coefficient matrix selects entries, so its transpose is the extension by
 * zero.
 *
 * Forms hosted on the dual complex are read on the boundary through their
 * natural boundary data instead, which are not degrees of freedom of the
 * domain space: see Form::boundary_values().
 */
class Trace final : public LinearOperator {
public:
    /**
     * @brief Build the trace on @p domain.
     * @param domain Space of \f$k\f$-forms, \f$k \le n-1\f$, hosted on the primal complex.
     * @throws TypeError for \f$n\f$-forms, forms hosted on the dual complex,
     *         or a boundary space.
     */
    [[nodiscard]] static std::shared_ptr<const Trace> create(SpacePtr domain);

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& x, Form& y) const override;
    void apply_transpose(const Form& y, Form& x) const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] std::string name() const override;
    /// @cond INTERNAL
    // Its statements; forms on the boundary are fields on the primal cells of the grid there.
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    explicit Trace(SpacePtr domain);

    SpacePtr domain_;
    SpacePtr range_;
};

} // namespace declib
