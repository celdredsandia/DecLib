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
class CupStencil;
} // namespace detail

/**
 * @brief Values that a product gives its result on extended dual boundary cells.
 *
 * A result hosted on the dual complex has natural boundary data on the
 * extended dual boundary cells (Form::set_boundary_values()), which the dual
 * exterior derivative reads next to the walls.
 */
enum class BoundaryValues {
    Trace, ///< The product of the arguments' values on the boundary (default).
    None   ///< No boundary data: the result's boundary data are left as they are.
};

/**
 * @brief A discretization of the wedge product.
 *
 * A scheme declares its properties so that Wedge can reject unsupported
 * argument types and the test suite can check exactly the identities it
 * claims. CupProduct multiplies straight forms; AdjointCup multiplies a
 * straight form and a twisted one; WhitneyCup multiplies twisted forms.
 */
class WedgeScheme {
public:
    virtual ~WedgeScheme() = default;

    /// @brief Scheme name, also its PETSc options value (`-declib_wedge_type <name>`).
    [[nodiscard]] virtual std::string name() const = 0;

    /// @brief True if the scheme reads no geometry.
    [[nodiscard]] virtual bool is_metric_free() const noexcept = 0;

    /// @brief True if \f$d(a \wedge b) = da \wedge b + (-1)^k a \wedge db\f$ holds to round-off.
    [[nodiscard]] virtual bool exact_leibniz() const noexcept = 0;

    /// @brief True if \f$a \wedge b = (-1)^{kl}\, b \wedge a\f$ holds to round-off.
    [[nodiscard]] virtual bool exact_graded_commutativity() const noexcept = 0;

    /**
     * @brief True if the products with a twisted argument are pairing
     *        adjoints of the products of straight forms,
     *        \f$\langle a \wedge b, \tilde c\rangle = \langle a, b \wedge \tilde c\rangle\f$,
     *        to round-off on periodic grids (TopologicalPairing).
     */
    [[nodiscard]] virtual bool exact_frobenius() const noexcept = 0;

    /// @brief What the scheme gives a dual-hosted result on extended dual boundary cells.
    [[nodiscard]] virtual BoundaryValues boundary_values() const noexcept = 0;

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
 * \f$d(a \cup b) = da \cup b + (-1)^k a \cup db\f$ exactly. It is
 * associative but not graded commutative. Variant::Symmetrized averages it
 * with the opposite-corner product,
 * \f$\tfrac12 (a \cup b + (-1)^{kl}\, b \cup a)\f$, which keeps the Leibniz
 * rule, becomes graded commutative and loses associativity.
 *
 * **Walls.** On the dual complex (GridMapping::twisted_on_primal()) the
 * stencil next to a wall reads the arguments' natural boundary data, and
 * with BoundaryValues::Trace the result gets natural boundary data of its
 * own: the same formula evaluated on each extended dual boundary cell,
 * which reads only the arguments' boundary data. The dual exterior
 * derivative of the result then sees a product all the way to the wall, so
 * the Leibniz rule holds on every dual cell whenever the boundary data of
 * \f$da\f$ and \f$db\f$ are the boundary derivatives of those of \f$a\f$ and
 * \f$b\f$ (BoundaryExteriorDerivative), in particular when they are all zero.
 * Where two walls meet, the formula also reads extended cells of
 * codimension two and three, whose values Form::set_boundary_values() fills
 * so that the boundary derivative stays consistent there, and the rule is
 * exact next to box edges and vertices too. On the primal complex every
 * cell is in the domain and nothing changes.
 */
class CupProduct final : public WedgeScheme {
public:
    /// @brief Which corner convention.
    enum class Variant {
        Plain,      ///< Front face of a, back face of b.
        Symmetrized ///< Average of both corner conventions.
    };

    /// @brief A cup product scheme.
    [[nodiscard]] static std::shared_ptr<const CupProduct> create(Variant variant = Variant::Plain,
                                                                  BoundaryValues boundary = BoundaryValues::Trace);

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
    /// @brief False: the scheme has no products with twisted forms (see AdjointCup).
    [[nodiscard]] bool exact_frobenius() const noexcept override { return false; }
    [[nodiscard]] BoundaryValues boundary_values() const noexcept override { return boundary_; }
    /// @brief True for two straight forms.
    [[nodiscard]] bool supports(const FormType& left, const FormType& right,
                                const GridMapping& mapping) const override;

private:
    CupProduct(Variant variant, BoundaryValues boundary) : variant_(variant), boundary_(boundary) {}
    Variant variant_;
    BoundaryValues boundary_;
};

/**
 * @brief The product of a straight form and a twisted form, defined as the
 *        pairing adjoint of the cup product.
 *
 * For a straight \f$k\f$-form \f$b\f$ and a twisted \f$l\f$-form
 * \f$\tilde c\f$, \f$k + l \le n\f$, the twisted \f$(k+l)\f$-form
 * \f$b \wedge \tilde c\f$ is fixed by
 * \f[
 *   \langle a, b \wedge \tilde c\rangle = \langle a \cup b, \tilde c\rangle
 *   \quad\text{for every straight } (n-k-l)\text{-form } a,
 * \f]
 * with \f$\cup\f$ the CupProduct of the chosen variant and
 * \f$\langle\cdot,\cdot\rangle\f$ the TopologicalPairing (straight form
 * first). The result lives on the complex that hosts twisted forms. The
 * twisted-first product is \f$\tilde c \wedge b = (-1)^{kl}\, b \wedge \tilde c\f$.
 * In 1D with the symmetrized cup, for example,
 * \f$(b^0 \wedge \tilde c^0)_{i+1/2} = \tfrac12 (b_i + b_{i+1})\, \tilde c_{i+1/2}\f$;
 * in 2D, \f$b^1 \wedge \tilde c^1\f$ on the twisted cell around a vertex
 * \f$v\f$ is \f$\tfrac12 \sum_{e \ni v} \pm b_e \tilde c_e\f$, the
 * kinetic energy product of TRiSK schemes.
 *
 * The product reads no geometry. The Frobenius identity above holds by
 * construction, and the Leibniz rule
 * \f$d(b \wedge \tilde c) = db \wedge \tilde c + (-1)^k b \wedge d\tilde c\f$
 * holds exactly on periodic grids. With CupProduct::Variant::Symmetrized
 * (the default) the map \f$\tilde x \mapsto b \wedge \tilde x\f$ is the
 * graded pairing adjoint of \f$a \mapsto b \wedge a\f$, both second order;
 * with Variant::Plain it is associative with the cup and first order in
 * mixed degrees. Its rows next to walls are not consistent, so the plain
 * variant throws TypeError on grids with a non-periodic axis.
 *
 * **Walls.**
 * - With GridMapping::straight_on_primal() the result lives on the dual
 *   complex. The pairing above fixes it on every dual cell of the domain.
 *   With BoundaryValues::Trace the result also gets natural boundary data:
 *   the same construction one dimension down, with the
 *   BoundaryTopologicalPairing of the traces,
 *   \f$\langle \operatorname{tr} a, b \wedge \tilde c\rangle_\partial
 *   = \langle \operatorname{tr} a \cup \operatorname{tr} b, \tilde c\rangle_\partial\f$,
 *   which reads the natural boundary data of \f$\tilde c\f$. The Leibniz rule
 *   then holds on every dual cell, whatever the boundary data of
 *   \f$\tilde c\f$.
 * - With GridMapping::twisted_on_primal() the result lives on the primal
 *   complex and the cup reads the natural boundary data of the straight
 *   (dual) forms, so the Frobenius identity gains the terms of those data;
 *   it is exact when they vanish. The rows on primal cells in a wall leave
 *   out the cup terms that read the test form on extended cells, so they
 *   are consistent only where the straight argument vanishes on the dual
 *   cells cut by the wall (as in the TRiSK wall closure of this mapping).
 *   Consistent rows there would cost the exact Frobenius identity, which
 *   fixes the result on every primal cell.
 */
class AdjointCup final : public WedgeScheme {
public:
    /// @brief The scheme, adjoint to the cup product of @p variant.
    [[nodiscard]] static std::shared_ptr<const AdjointCup>
    create(CupProduct::Variant variant = CupProduct::Variant::Symmetrized,
           BoundaryValues boundary = BoundaryValues::Trace);

    /// @brief The variant of the cup product it is adjoint to.
    [[nodiscard]] CupProduct::Variant variant() const noexcept { return variant_; }

    /// @brief `adjoint-cup` (symmetrized) or `adjoint-cup-plain`.
    [[nodiscard]] std::string name() const override;
    [[nodiscard]] bool is_metric_free() const noexcept override { return true; }
    [[nodiscard]] bool exact_leibniz() const noexcept override { return true; }
    /// @brief True: the twisted-first product is defined by graded commutativity.
    [[nodiscard]] bool exact_graded_commutativity() const noexcept override { return true; }
    [[nodiscard]] bool exact_frobenius() const noexcept override { return true; }
    [[nodiscard]] BoundaryValues boundary_values() const noexcept override { return boundary_; }
    /// @brief True for one straight and one twisted form, in either order.
    [[nodiscard]] bool supports(const FormType& left, const FormType& right,
                                const GridMapping& mapping) const override;

private:
    AdjointCup(CupProduct::Variant variant, BoundaryValues boundary) : variant_(variant), boundary_(boundary) {}
    CupProduct::Variant variant_;
    BoundaryValues boundary_;
};

/**
 * @brief The product of two twisted forms from Whitney triple forms.
 *
 * For twisted forms \f$\tilde a\f$ (degree \f$k\f$) and \f$\tilde b\f$
 * (degree \f$l\f$), \f$\tilde a \wedge \tilde b\f$ is the straight
 * \f$(k+l)\f$-form defined by
 * \f[
 *   \langle \tilde a \wedge \tilde b, \tilde c\rangle
 *     = \sum_Q \int_Q W(\tilde a) \wedge W(\tilde b) \wedge W(\tilde c)
 * \f]
 * for every twisted \f$(n-k-l)\f$-form \f$\tilde c\f$ (TopologicalPairing),
 * where \f$W\f$ is the cubical Whitney (tensor-product) interpolation on
 * the complex that hosts twisted forms and \f$Q\f$ runs over its top
 * cells, each taken as a unit cube. Each axis is spanned by exactly one of
 * the three forms; that form gives its cochain value, the other two give
 * 1D hats, and \f$\int_0^1 \phi_p \phi_q\f$ is \f$1/3\f$ for
 * \f$p = q\f$ and \f$1/6\f$ otherwise. The result lives on the complex
 * that hosts straight forms.
 *
 * In 2D, \f$\tilde 1 \wedge \tilde x\f$ for a twisted 2-form gives each
 * vertex a quarter of each surrounding cell (the TRiSK R with weights
 * 1/4), and for a twisted 1-form \f$\pm 1/4\f$ of each perpendicular edge
 * pair of a cell (the four-point C-grid average), so
 * \f$\tilde x \mapsto \tilde 1 \wedge \tilde x\f$ is a cochain map from
 * twisted to straight forms.
 *
 * The product reads no geometry (not even the positions of dual vertices),
 * is second order, and satisfies exactly the Leibniz rule, graded
 * commutativity and the Frobenius identity
 * \f$\langle \tilde a \wedge \tilde b, \tilde c\rangle
 *    = \langle \tilde a, \tilde b \wedge \tilde c\rangle\f$. It is not
 * associative.
 *
 * **Walls.**
 * - With GridMapping::straight_on_primal() the twisted forms live on the
 *   dual complex, whose extended boundary cells are ordinary cells of the
 *   Whitney complex: the arguments' natural boundary data enter through the
 *   cells cut by the walls. The result lives on the primal complex, so the
 *   Leibniz rule holds with no extra values; the Frobenius identity holds
 *   when \f$\tilde c\f$ has no boundary data.
 * - With GridMapping::twisted_on_primal() the result lives on the dual
 *   complex. With BoundaryValues::Trace it also gets natural boundary data:
 *   the same construction in each face, from the arguments' values on the
 *   primal cells of the face. The Leibniz rule then holds on every dual
 *   cell, and Frobenius holds with the domain pairing.
 */
class WhitneyCup final : public WedgeScheme {
public:
    /// @brief The scheme.
    [[nodiscard]] static std::shared_ptr<const WhitneyCup> create(BoundaryValues boundary = BoundaryValues::Trace);

    /// @brief `whitney-cup`.
    [[nodiscard]] std::string name() const override;
    [[nodiscard]] bool is_metric_free() const noexcept override { return true; }
    [[nodiscard]] bool exact_leibniz() const noexcept override { return true; }
    [[nodiscard]] bool exact_graded_commutativity() const noexcept override { return true; }
    [[nodiscard]] bool exact_frobenius() const noexcept override { return true; }
    [[nodiscard]] BoundaryValues boundary_values() const noexcept override { return boundary_; }
    /// @brief True for two twisted forms.
    [[nodiscard]] bool supports(const FormType& left, const FormType& right,
                                const GridMapping& mapping) const override;

private:
    explicit WhitneyCup(BoundaryValues boundary) : boundary_(boundary) {}
    BoundaryValues boundary_;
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
 * With BoundaryValues::Trace, apply() also writes the result's natural
 * boundary data (see the scheme). The fixed-argument operators of
 * fix_left() and fix_right() act on the owned values: their matrices and
 * transposes leave boundary data out, like every assembled operator.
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

    /// @brief True where the product reads natural boundary data of argument @p s (cells outside the domain, on the dual complex of a grid with a wall).
    [[nodiscard]] bool reads_data(int s) const noexcept override;
    /// @brief True where the product writes natural boundary data of its result (BoundaryValues::Trace on the dual complex of a grid with a wall).
    [[nodiscard]] bool writes_data() const noexcept override;
    /// @brief True: the partial applications (fix_left(), fix_right()) transpose with the data parts.
    [[nodiscard]] bool has_data_derivative(int) const noexcept override { return true; }
    [[nodiscard]] std::string name() const override;

    /// @cond INTERNAL
    // The rows of the cup product as statements (src/stag/cup.hpp, CupStencil::lower()).
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    Wedge(SpacePtr left, SpacePtr right, std::shared_ptr<const WedgeScheme> scheme, FiberProduct fiber);

    SpacePtr left_;
    SpacePtr right_;
    SpacePtr range_;
    std::shared_ptr<const WedgeScheme> scheme_;
    FiberProduct fiber_;
    std::shared_ptr<const detail::CupStencil> stencil_;
};

} // namespace declib
