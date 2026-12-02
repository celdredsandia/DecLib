/**
 * @file wedge.hpp
 * @brief The discrete wedge product.
 */
#pragma once

#include <memory>
#include <string>

#include "declib/core/types.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/mapping/grid_mapping.hpp"
#include "declib/operators/bilinear_operator.hpp"

namespace declib {

namespace detail {
class CupKernel;
} // namespace detail

/**
 * @brief A discretization of the wedge product.
 *
 * A scheme declares its properties so that Wedge can reject unsupported
 * argument types and the test suite can check exactly the identities it
 * claims. CupProduct is the only scheme so far; products between straight
 * and twisted forms (across the primal and dual complexes) are not designed
 * yet.
 */
class WedgeScheme {
public:
    virtual ~WedgeScheme() = default;

    /// @brief Scheme name, also its PETSc options value (`-declib_wedge_type <name>`).
    [[nodiscard]] virtual std::string name() const = 0;

    /// @brief True if the scheme reads no geometry (possible only when all forms share a complex).
    [[nodiscard]] virtual bool is_metric_free() const noexcept = 0;

    /// @brief True if \f$d(a \wedge b) = da \wedge b + (-1)^k a \wedge db\f$ holds to round-off.
    [[nodiscard]] virtual bool exact_leibniz() const noexcept = 0;

    /// @brief True if \f$a \wedge b = (-1)^{kl}\, b \wedge a\f$ holds to round-off.
    [[nodiscard]] virtual bool exact_graded_commutativity() const noexcept = 0;

    /// @brief True if the scheme accepts arguments of these types on @p mapping.
    [[nodiscard]] virtual bool supports(const FormType& left, const FormType& right,
                                        const GridMapping& mapping) const = 0;
};

/**
 * @brief The cubical cup product of straight forms.
 *
 * Both arguments are straight forms, so both live on the same complex
 * (the primal one with GridMapping::straight_on_primal(), the dual one
 * with GridMapping::twisted_on_primal()). On a cell \f$\sigma\f$ spanning
 * the axes \f$S\f$,
 * \f[
 *   (a \cup b)(\sigma) = \sum_{A \sqcup B = S} \epsilon(A, B)\;
 *       a(\sigma_A^{\mathrm{front}})\, b(\sigma_B^{\mathrm{back}}),
 * \f]
 * where \f$\sigma_A^{\mathrm{front}}\f$ is the face of \f$\sigma\f$ spanning
 * \f$A\f$ at the low end of the axes in \f$B\f$, \f$\sigma_B^{\mathrm{back}}\f$
 * is the face spanning \f$B\f$ at the high end of the axes in \f$A\f$, and
 * \f$\epsilon(A, B)\f$ is the sign of \f$dx^A \wedge dx^B = \epsilon\, dx^S\f$.
 *
 * The product reads no geometry and satisfies the Leibniz rule
 * \f$d(a \cup b) = da \cup b + (-1)^k a \cup db\f$ exactly (on the dual
 * complex, away from cells whose boundary includes extended boundary
 * cells, whose values the result does not carry). It is associative but
 * not graded commutative. Variant::Symmetrized averages it with the
 * opposite-corner product,
 * \f$\tfrac12 (a \cup b + (-1)^{kl}\, b \cup a)\f$, which keeps the Leibniz
 * rule, becomes graded commutative and loses associativity.
 */
class CupProduct final : public WedgeScheme {
public:
    /// @brief Which corner convention.
    enum class Variant {
        Plain,      ///< Front face of a, back face of b.
        Symmetrized ///< Average of both corner conventions.
    };

    /// @brief A cup product scheme.
    [[nodiscard]] static std::shared_ptr<const CupProduct> create(Variant variant = Variant::Plain);

    /// @brief The variant in use.
    [[nodiscard]] Variant variant() const noexcept { return variant_; }

    /// @brief `cup` or `cup-symmetrized`.
    [[nodiscard]] std::string name() const override;
    [[nodiscard]] bool is_metric_free() const noexcept override { return true; }
    [[nodiscard]] bool exact_leibniz() const noexcept override { return true; }
    [[nodiscard]] bool exact_graded_commutativity() const noexcept override
    {
        return variant_ == Variant::Symmetrized;
    }
    /// @brief True for two straight forms.
    [[nodiscard]] bool supports(const FormType& left, const FormType& right,
                                const GridMapping& mapping) const override;

private:
    explicit CupProduct(Variant variant) : variant_(variant) {}
    Variant variant_;
};

/**
 * @brief Pointwise bilinear map of fibers \f$E_1 \times E_2 \to E_3\f$.
 *
 * Used by Wedge for bundle-valued forms: scalar multiplication, dot
 * product, cross product or matrix product.
 */
class FiberProduct {
public:
    /// @brief \f$\mathbb{R} \times \mathbb{R} \to \mathbb{R}\f$, ordinary multiplication.
    [[nodiscard]] static FiberProduct scalar() noexcept;
    /// @brief \f$\mathbb{R}^r \times \mathbb{R}^r \to \mathbb{R}\f$.
    [[nodiscard]] static FiberProduct dot() noexcept;
    /// @brief \f$\mathbb{R}^3 \times \mathbb{R}^3 \to \mathbb{R}^3\f$.
    [[nodiscard]] static FiberProduct cross() noexcept;
    /// @brief \f$\mathbb{R} \times \mathbb{R}^r \to \mathbb{R}^r\f$.
    [[nodiscard]] static FiberProduct scale() noexcept;

    /// @brief Bundle of the result for fibers @p left and @p right. @throws TypeError if incompatible.
    [[nodiscard]] Bundle result(const Bundle& left, const Bundle& right) const;

    /// @brief The kinds of fiber product.
    enum class Kind { Scalar, Dot, Cross, Scale };

    /// @brief Which product this is.
    [[nodiscard]] Kind kind() const noexcept { return kind_; }

private:
    explicit FiberProduct(Kind kind) noexcept;
    Kind kind_;
};

/**
 * @brief The wedge product \f$\wedge : \Lambda^k \times \Lambda^l \to \Lambda^{k+l}\f$.
 *
 * The result orientation follows product_orientation(): straight
 * \f$\wedge\f$ straight and twisted \f$\wedge\f$ twisted are straight, mixed
 * products are twisted. The result degree is \f$k + l \le n\f$.
 *
 * The scheme is a required argument with no default.
 */
class Wedge final : public BilinearOperator {
public:
    /**
     * @brief Build \f$\wedge\f$ on @p left \f$\times\f$ @p right.
     * @throws TypeError if \f$k + l > n\f$, the scheme does not support the
     *         types, or the fibers are incompatible with @p fiber.
     */
    [[nodiscard]] static std::shared_ptr<const Wedge>
    create(SpacePtr left, SpacePtr right, std::shared_ptr<const WedgeScheme> scheme,
           FiberProduct fiber = FiberProduct::scalar());

    /// @brief The discretization in use.
    [[nodiscard]] const WedgeScheme& scheme() const noexcept;

    [[nodiscard]] const SpacePtr& left() const noexcept override;
    [[nodiscard]] const SpacePtr& right() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& a, const Form& b, Form& c) const override;

    /// @brief \f$b \mapsto a \wedge b\f$, assembled from the stencil; holds @p a by reference.
    [[nodiscard]] OpPtr fix_left(const Form& a) const override;

    /// @brief \f$a \mapsto a \wedge b\f$, assembled from the stencil; holds @p b by reference.
    [[nodiscard]] OpPtr fix_right(const Form& b) const override;

    [[nodiscard]] std::string name() const override;

private:
    Wedge(SpacePtr left, SpacePtr right, std::shared_ptr<const WedgeScheme> scheme, FiberProduct fiber);

    SpacePtr left_;
    SpacePtr right_;
    SpacePtr range_;
    std::shared_ptr<const WedgeScheme> scheme_;
    FiberProduct fiber_;
    std::shared_ptr<const detail::CupKernel> kernel_;
};

} // namespace declib
