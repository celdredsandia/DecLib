/**
 * @file proxy.hpp
 * @brief Point values and vector proxies of cochains, for plotting.
 */
#pragma once

#include <memory>

#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib {

namespace ir {
class MatrixStencil;
} // namespace ir

/// @brief Where ProxyReconstruction evaluates a form.
enum class ProxyLocation {
    Cells,   ///< Centers of the primal \f$n\f$-cells (the dual vertices). The default.
    Vertices ///< Primal vertices.
};

/**
 * @brief Point values of a \f$k\f$-cochain: its components, or its vector
 *        proxy, at cell centers or vertices.
 *
 * A \f$k\f$-cochain holds integrals over \f$k\f$-cells, which cannot be
 * plotted as they are. This operator evaluates the cubical Whitney form of
 * the cochain at the target points and returns the result as an ordinary
 * 0-form, so it can be saved with CheckpointFile, written to XDMF and
 * plotted like any field:
 *
 * - ProxyLocation::Cells: the range is the space of 0-forms hosted on the
 *   dual complex, whose values sit at the primal cell centers.
 * - ProxyLocation::Vertices: the range is the space of 0-forms hosted on
 *   the primal complex, whose values sit at the primal vertices.
 *
 * The range takes values in Bundle::trivial(\f$m r\f$), where \f$r\f$ is the
 * fiber rank of the domain and \f$m\f$ the number of components the
 * reading gives (component \f$b\f$ of fiber value \f$c\f$ at index
 * \f$b r + c\f$, as in FormFunction); a scalar range when \f$m r = 1\f$.
 * The reading has the meaning it has in FormSpace::from_vector_field:
 * - FieldKind::Components: the \f$\binom{n}{k}\f$ coefficients in the
 *   basis \f$dx^I\f$ (lexicographic order). Any degree, except 1-forms in 2D.
 * - FieldKind::OneForm: for 1-forms, the vector \f$u\f$ with
 *   \f$\omega = u^\flat\f$ (circulation per unit length along each edge).
 * - FieldKind::NMinusOneForm: for \f$(n-1)\f$-forms, the vector \f$F\f$ with
 *   \f$\omega = i_F \mathrm{vol}\f$ (flux per unit area through each face).
 *   For a twisted \f$(n-1)\f$-form this is a true vector (a flux); for a
 *   straight one, an axial vector, whose sign depends on the orientation of
 *   the axes. The same holds for straight 2-forms and twisted 1-forms in 3D.
 *
 * **Scheme.** Each component is the cochain divided by the cell measure,
 * averaged over the cells nearest the target point: at a cell center, over
 * the \f$2^{n-k}\f$ cells of the stratum on the faces of that cell (the
 * Whitney form is continuous there); at a vertex, over the \f$2^k\f$ cells
 * of the stratum that meet at the vertex (where the Whitney form jumps).
 * Forms hosted on the dual complex use the same rule on the dual grid, so
 * their cell-center values average over the dual cells meeting at the dual
 * vertex. Both are second order accurate on uniform grids away from
 * non-periodic boundaries. There, a vertex value uses the one cell on the
 * inside, so its error is first order in the boundary layer; a cell-center
 * value weights a dual half cell (centered a quarter cell from the
 * boundary) 2/3 against 1/3 for its neighbour, which keeps it exact for
 * affine fields and second order.
 *
 * **Mapped geometries.** On a stag::GridMappedGeometry the same scheme runs
 * on the reference grid (the pulled-back cochain divided by reference
 * measures), and the reference proxy is mapped at each target point with
 * the Piola map of the reading: \f$u = J^{-T}\hat u\f$ (OneForm),
 * \f$F = J\hat F/\det J\f$ (NMinusOneForm), and the inverse transpose of
 * the \f$k\f$-th compound matrix of \f$J\f$ on the coefficients
 * (Components; \f$1/\det J\f$ for an \f$n\f$-form). \f$J\f$ is the
 * Jacobian at the reference centre (Cells) or its mean over the elements
 * around the vertex inside the domain (Vertices). Constant fields on affine
 * maps are reproduced exactly; with barycentric dual vertices the targets
 * of ProxyLocation::Cells stay at the reference-centre images.
 *
 * **Order 4 and 6** (`order` 4 or 6). Each component is instead the
 * mimetic Galerkin difference reconstruction of the cochain (the basis of
 * the Galerkin Hodge star of that order, HodgeOptions::mgd()) evaluated
 * at the target point: per axis, the
 * nodal functions of degree \f$p = \text{order} - 1\f$ along axes the cells
 * do not extend along and the edge functions (degree \f$p - 1\f$) along
 * the others, on the complex that hosts the form, with stencils shifted
 * inward next to walls. Where the target sits on a breakpoint of the
 * functions, the two adjacent pieces are averaged. The extended boundary
 * cells of a dual basis (its wall nodes) are not read: their values are
 * extrapolated from the inner nodes at degree \f$p\f$, so no natural data
 * are needed. The Piola maps of mapped geometries are the same. The
 * values converge at order \f$p + 1\f$ along axes read by nodal functions
 * and \f$p\f$ along axes read by edge functions (which reproduce
 * polynomials of degree \f$p - 1\f$), up to the walls. Needs at least
 * \f$p + 1\f$ cells along every axis; a dual-hosted form needs
 * reference-centre dual vertices (DualPlacement::ReferenceCentre), as the
 * star does.
 *
 * Its matrix is assembled once at creation; apply() is a matrix-vector
 * product. Rectilinear and structured mapped geometries are supported.
 */
class ProxyReconstruction final : public LinearOperator {
public:
    /**
     * @brief Reconstruct forms of @p domain read as @p kind at @p at, with
     *        the averaging scheme (@p order 2) or the MGD basis (4 or 6).
     * @throws TypeError if @p kind does not fit the degree (see above), for
     *         a boundary space, for a geometry other than a rectilinear or
     *         structured mapped one, for an @p order other than 2, 4 or 6,
     *         and at order 4 or 6 for fewer than order cells along an axis
     *         or a dual-hosted form on barycentric dual vertices.
     */
    [[nodiscard]] static std::shared_ptr<const ProxyReconstruction>
    create(SpacePtr domain, FieldKind kind, ProxyLocation at = ProxyLocation::Cells, int order = 2);

    ~ProxyReconstruction() override;
    ProxyReconstruction(const ProxyReconstruction&) = delete;
    ProxyReconstruction& operator=(const ProxyReconstruction&) = delete;

    /// @brief The reading of the cochain.
    [[nodiscard]] FieldKind kind() const noexcept { return kind_; }

    /// @brief Where the values are reconstructed.
    [[nodiscard]] ProxyLocation location() const noexcept { return at_; }

    /// @brief Number of components per fiber value, \f$m\f$.
    [[nodiscard]] int components() const noexcept { return m_; }

    /// @brief Order of the reconstruction: 2 (averaging) or 4 and 6 (MGD basis).
    [[nodiscard]] int order() const noexcept { return order_; }

    [[nodiscard]] const SpacePtr& domain() const noexcept override { return domain_; }
    [[nodiscard]] const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override;
    void apply_transpose(const Form& y, Form& x) const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] std::string name() const override;
    /// @brief The rows of the matrix as statements of a compiled graph.
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;

private:
    ProxyReconstruction(SpacePtr domain, FieldKind kind, ProxyLocation at, int order);

    SpacePtr domain_, range_;
    FieldKind kind_;
    ProxyLocation at_;
    int order_ = 2;
    int m_ = 1;
    Mat A_ = nullptr;
    mutable std::shared_ptr<const ir::MatrixStencil> rows_; // of lower(), built at its first call
    mutable bool rows_tried_ = false;
};

/**
 * @brief The proxy of @p f read as @p kind at @p at, as a new form.
 *
 * Shorthand for `ProxyReconstruction::create(f.space_ptr(), kind, at, order)` applied to @p f.
 */
[[nodiscard]] Form reconstruct_proxy(const Form& f, FieldKind kind, ProxyLocation at = ProxyLocation::Cells,
                                     int order = 2);

} // namespace declib
