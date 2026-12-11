/**
 * @file trisk.hpp
 * @brief TRiSK operators on two-dimensional structured grids: R, W, Phi,
 *        the kinetic energy and the mass flux.
 *
 * The operators of the TRiSK scheme (Thuburn et al. 2009, Ringler et al.
 * 2010) in the notation of Eldred and Bauer (arXiv:2210.07476): the mass
 * \f$\tilde h\f$ is a twisted 2-form, the velocity \f$u\f$ a straight 1-form
 * (circulations), the mass flux \f$\tilde F\f$ a twisted 1-form and the
 * absolute vorticity \f$\eta = du + f\f$ a straight 2-form. Write \f$S_k\f$
 * for the cells that host straight \f$k\f$-forms and \f$T_k\f$ for those
 * that host twisted ones (GridMapping): with GridMapping::straight_on_primal()
 * \f$S\f$ is the primal complex and \f$T\f$ the dual one, with
 * GridMapping::twisted_on_primal() the other way round. Both are supported,
 * on periodic and bounded axes (walls), rectilinear and mapped geometries.
 */
#pragma once

#include <memory>
#include <string>

#include <petscmat.h>
#include <petscvec.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/bilinear_operator.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/nonlinear_operator.hpp"

namespace declib {

namespace detail {
class TriskPhiCore;
} // namespace detail

/**
 * @brief Weights of the TRiSK maps R and W.
 *
 * Both read the *kites*, the intersections \f$|c \cap \tilde c|\f$ of a
 * primal 2-cell and a dual 2-cell (a quarter of a primal cell on a
 * rectilinear grid with dual vertices at the cell centres).
 */
enum class TriskWeights {
    /// Every kite counts as 1: \f$R = 1/[\text{corners}]\f$ (1/4 on interior
    /// cells), the operators \f$\tilde 1 \wedge\f$ of WhitneyCup.
    Combinatorial,
    /// Kite areas: \f$R_{c, \tilde c} = |c \cap \tilde c| / |\tilde c|\f$
    /// (the default). Equal to Combinatorial with
    /// GridMapping::twisted_on_primal() where the dual vertices sit at the
    /// cell centres; they differ on stretched, dual-uniform and shifted
    /// layouts and on mapped geometries.
    Metric
};

/**
 * @brief Weights \f$\phi_{\tilde c, e}\f$ of the kinetic energy product Phi.
 *
 * The Hollingsworth-stable variants are not implemented yet.
 */
enum class PhiScheme {
    /// \f$\phi = 1/2\f$ (1 on a wall edge with GridMapping::twisted_on_primal(),
    /// which lies in one twisted cell): the AdjointCup product of a straight
    /// and a twisted 1-form, the default.
    Combinatorial,
    /// The share of the diamond of edge \f$e\f$ (the quadrilateral through
    /// its two vertices and the two cell centres next to it) inside each
    /// twisted cell, from the kite areas: each half kite next to \f$e\f$
    /// counts.
    Metric
};

/**
 * @brief TRiSK R: twisted 2-forms to straight 2-forms,
 *        \f$(R \tilde h)_c = \sum_{\tilde c} R_{c, \tilde c} \tilde h_{\tilde c}\f$.
 *
 * Each twisted 2-cell \f$\tilde c\f$ spreads its value over the straight
 * 2-cells \f$c\f$ it overlaps with weights
 * \f$|c \cap \tilde c| / |\tilde c|\f$ (TriskWeights::Metric) or one over
 * their number (TriskWeights::Combinatorial). With walls, half and quarter
 * dual cells take part with their own kites. The columns sum to 1, so mass
 * is kept: \f$\sum_c (R \tilde h)_c = \sum_{\tilde c} \tilde h_{\tilde c}\f$.
 * Assembled on the host (global COO indices) and applied as a matrix.
 */
class TriskR final : public LinearOperator {
public:
    /**
     * @brief R from the twisted 2-forms of @p domain.
     * @throws TypeError unless @p domain holds scalar twisted 2-forms on a
     *         two-dimensional structured grid, and for TriskWeights::Metric on
     *         a mapped geometry with DualPlacement::Barycentric.
     */
    [[nodiscard]] static std::shared_ptr<const TriskR> create(SpacePtr domain,
                                                              TriskWeights weights = TriskWeights::Metric);
    ~TriskR() override;

    /// @brief Twisted 2-forms.
    [[nodiscard]] const SpacePtr& domain() const noexcept override { return domain_; }
    /// @brief Straight 2-forms.
    [[nodiscard]] const SpacePtr& range() const noexcept override { return range_; }
    /// @brief The weights it was built with.
    [[nodiscard]] TriskWeights weights() const noexcept { return weights_; }
    void apply(const Form& x, Form& y) const override;
    /// @brief The transpose, matrix-free like the action.
    void apply_transpose(const Form& y, Form& x) const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    /// @brief `trisk-r`.
    [[nodiscard]] std::string name() const override { return "trisk-r"; }

private:
    TriskR(SpacePtr domain, TriskWeights weights);
    SpacePtr domain_, range_;
    TriskWeights weights_;
    Mat mat_ = nullptr;
};

/**
 * @brief TRiSK W: twisted 1-forms (fluxes) to straight 1-forms, derived from R.
 *
 * The unique operator on the TRiSK stencil (the edges of the two twisted
 * cells next to an edge) with
 * - PV compatibility, \f$d_S W \tilde F = R\, d_T \tilde F\f$ on every
 *   straight 2-cell, half and quarter cells at walls included, so that the
 *   vorticity tendency of \f$-W\tilde F\f$ is \f$R\f$ of the mass
 *   tendency \f$-d_T \tilde F\f$;
 * - antisymmetry in the duality pairing,
 *   \f$\langle W \tilde F, \tilde G\rangle = -\langle W \tilde G, \tilde F\rangle\f$,
 *   so that it does no work.
 *
 * Built cell by cell with the rule of Thuburn et al. (2009): for edges
 * \f$e, e'\f$ of a twisted cell \f$\tilde c\f$,
 * \f$|W_{e, e'}| = |1/2 - \sum R_{v, \tilde c}|\f$ over the straight
 * 2-cells \f$v\f$ passed going counter-clockwise from \f$e\f$ to \f$e'\f$,
 * with the signs of the incidences and of the pairing. At walls the
 * straight cells outside the domain count as corners of zero weight.
 * With TriskWeights::Combinatorial it equals \f$\tilde 1 \wedge\f$ of
 * WhitneyCup on twisted 1-forms.
 *
 * Walls. With GridMapping::straight_on_primal() every edge is dynamic:
 * the flux through the extended dual boundary edges is zero (natural data,
 * not read) and W is antisymmetric on all edges. With
 * GridMapping::twisted_on_primal() the primal wall edges carry no flux: W
 * ignores those columns, and its rows on the dual edges that cross the
 * walls (where \f$u = 0\f$ is an essential condition) are what PV
 * compatibility needs at the half dual cells; antisymmetry holds on the
 * interior edges. W writes nothing on the extended boundary dual edges
 * (the wall tangential circulation).
 */
class TriskW final : public LinearOperator {
public:
    /**
     * @brief W from the twisted 1-forms of @p domain, with the R of @p weights.
     * @throws TypeError as TriskR::create().
     */
    [[nodiscard]] static std::shared_ptr<const TriskW> create(SpacePtr domain,
                                                              TriskWeights weights = TriskWeights::Metric);
    ~TriskW() override;

    /// @brief Twisted 1-forms.
    [[nodiscard]] const SpacePtr& domain() const noexcept override { return domain_; }
    /// @brief Straight 1-forms.
    [[nodiscard]] const SpacePtr& range() const noexcept override { return range_; }
    /// @brief The weights of the R it is derived from.
    [[nodiscard]] TriskWeights weights() const noexcept { return weights_; }
    void apply(const Form& x, Form& y) const override;
    /// @brief The transpose, matrix-free like the action.
    void apply_transpose(const Form& y, Form& x) const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    /// @brief `trisk-w`.
    [[nodiscard]] std::string name() const override { return "trisk-w"; }

private:
    TriskW(SpacePtr domain, TriskWeights weights);
    SpacePtr domain_, range_;
    TriskWeights weights_;
    Mat mat_ = nullptr;
};

/**
 * @brief The TRiSK kinetic energy product Phi of a straight and a twisted
 *        1-form, a twisted 2-form:
 *        \f$\mathrm{Phi}(u, \tilde y)_{\tilde c} = \sum_e \phi_{\tilde c, e}\, s_e\, u_e \tilde y_e\f$.
 *
 * \f$s_e\f$ are the signs of the TopologicalPairing, so that
 * \f$s_e u_e \tilde y_e\f$ is the pairing on edge \f$e\f$. The weights of
 * each edge sum to 1 over the twisted cells, hence
 * \f$\sum_{\tilde c} \mathrm{Phi}(u, \tilde y)_{\tilde c} = \langle u, \tilde y\rangle\f$
 * exactly. With PhiScheme::Combinatorial it equals the AdjointCup product
 * (symmetrized variant) on periodic grids. Bilinear; the fixed-argument
 * operators have matrix-free transposes.
 */
class TriskPhi final : public BilinearOperator {
public:
    /**
     * @brief Phi for the straight 1-forms of @p left.
     * @throws TypeError unless @p left holds scalar straight 1-forms on a
     *         two-dimensional structured grid, and as TriskR::create() for
     *         PhiScheme::Metric.
     */
    [[nodiscard]] static std::shared_ptr<const TriskPhi> create(SpacePtr left,
                                                                PhiScheme scheme = PhiScheme::Combinatorial);
    ~TriskPhi() override;

    /// @brief Straight 1-forms.
    [[nodiscard]] const SpacePtr& left() const noexcept override;
    /// @brief Twisted 1-forms.
    [[nodiscard]] const SpacePtr& right() const noexcept override;
    /// @brief Twisted 2-forms.
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    /// @brief The weights.
    [[nodiscard]] PhiScheme scheme() const noexcept;
    void apply(const Form& a, const Form& b, Form& c) const override;
    [[nodiscard]] OpPtr fix_left(const Form& a) const override;
    [[nodiscard]] OpPtr fix_right(const Form& b) const override;
    /// @brief `trisk-phi`.
    [[nodiscard]] std::string name() const override { return "trisk-phi"; }

private:
    explicit TriskPhi(std::shared_ptr<const detail::TriskPhiCore> core);
    std::shared_ptr<const detail::TriskPhiCore> core_;
};

/**
 * @brief The TRiSK kinetic energy \f$\tilde K = \tfrac12 \mathrm{Phi}(u, \star u)\f$,
 *        a twisted 2-form, of a straight 1-form \f$u\f$.
 *
 * With the diagonal Hodge star \f$\tilde K \ge 0\f$ cell by cell, and
 * \f$\sum_{\tilde c} \tilde K_{\tilde c} = \tfrac12 \langle u, \star u\rangle\f$
 * exactly. The Jacobian is exact,
 * \f$J v = \tfrac12 \mathrm{Phi}(v, \star u) + \tfrac12 \mathrm{Phi}(u, \star v)\f$,
 * with a matrix-free transpose. The energy of the shallow water equations
 * is \f$\sum_{\tilde c} (\tilde h_{\tilde c} / |\tilde c|)\, \tilde K_{\tilde c}\f$
 * plus the potential energy; its derivative in \f$u\f$ is MassFlux.
 */
class KineticEnergy final : public NonlinearOperator {
public:
    /**
     * @brief The kinetic energy of the straight 1-forms of @p domain.
     * @param star A Hodge star from @p domain to the twisted 1-forms; null
     *        means `HodgeStar::create(domain)`.
     * @throws TypeError as TriskPhi::create(), and for a @p star with other spaces.
     */
    [[nodiscard]] static std::shared_ptr<const KineticEnergy>
    create(SpacePtr domain, PhiScheme scheme = PhiScheme::Combinatorial, OpPtr star = nullptr);

    /// @brief Straight 1-forms.
    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    /// @brief Twisted 2-forms.
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    /// @brief The Hodge star it uses.
    [[nodiscard]] const OpPtr& star() const noexcept { return star_; }
    void apply(const Form& x, Form& y) const override;
    [[nodiscard]] OpPtr jacobian(const Form& x) const override;
    void apply_jacobian(const Form& x, const Form& v, Form& y) const override;
    void apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const override;
    /// @brief `kinetic-energy`.
    [[nodiscard]] std::string name() const override { return "kinetic-energy"; }

private:
    KineticEnergy(std::shared_ptr<const detail::TriskPhiCore> core, OpPtr star);
    std::shared_ptr<const detail::TriskPhiCore> core_;
    OpPtr star_;
};

/**
 * @brief The TRiSK mass flux
 *        \f$\tilde F = \tfrac12 \left(h_e \odot \star u + \star^\sharp (h_e \odot u)\right)\f$,
 *        a twisted 1-form, of the mass \f$\tilde h\f$ (twisted 2-form) and
 *        the velocity \f$u\f$ (straight 1-form).
 *
 * \f$h_e = \sum_{\tilde c} \phi_{\tilde c, e}\, \tilde h_{\tilde c} / |\tilde c|\f$
 * is the edge depth of Phi (edge_depth()) and
 * \f$\star^\sharp = S \star^T S\f$ with \f$S\f$ the pairing signs, so that
 * \f$\tilde F\f$ is the derivative of the kinetic energy in \f$u\f$:
 * \f$\tfrac{d}{d\epsilon} \sum_{\tilde c} (\tilde h_{\tilde c}/|\tilde c|)\,
 * \tilde K(u + \epsilon v)_{\tilde c} = \langle v, \tilde F\rangle\f$
 * exactly, for every Hodge star. For the diagonal star
 * \f$\tilde F = h_e \odot \star u\f$, and a constant depth \f$h_0\f$ gives
 * \f$h_0 \star u\f$. Bilinear (linear in each argument); the
 * fixed-argument operators have matrix-free transposes.
 */
class MassFlux final : public BilinearOperator {
public:
    /**
     * @brief The mass flux for the straight 1-forms (velocities) of @p velocity.
     * @param star As in KineticEnergy::create().
     * @throws TypeError as KineticEnergy::create().
     */
    [[nodiscard]] static std::shared_ptr<const MassFlux>
    create(SpacePtr velocity, PhiScheme scheme = PhiScheme::Combinatorial, OpPtr star = nullptr);

    /// @brief Twisted 2-forms (the mass).
    [[nodiscard]] const SpacePtr& left() const noexcept override;
    /// @brief Straight 1-forms (the velocity).
    [[nodiscard]] const SpacePtr& right() const noexcept override;
    /// @brief Twisted 1-forms (the flux).
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    /// @brief The Hodge star it uses.
    [[nodiscard]] const OpPtr& star() const noexcept { return star_; }
    void apply(const Form& a, const Form& b, Form& c) const override;
    [[nodiscard]] OpPtr fix_left(const Form& a) const override;
    [[nodiscard]] OpPtr fix_right(const Form& b) const override;
    /**
     * @brief The edge depth \f$h_e\f$ of @p h, one value per edge, written
     *        in the layout of the twisted 1-forms (range()).
     */
    void edge_depth(const Form& h, Form& he) const;
    /// @brief `mass-flux`.
    [[nodiscard]] std::string name() const override { return "mass-flux"; }

private:
    MassFlux(std::shared_ptr<const detail::TriskPhiCore> core, OpPtr star);
    std::shared_ptr<const detail::TriskPhiCore> core_;
    OpPtr star_;
};

/**
 * @brief The potential vorticity \f$\tilde q = \eta / (R \tilde h)\f$, a
 *        twisted 0-form, value by value on the straight 2-cells.
 *
 * @p eta is the absolute vorticity (straight 2-form), @p h the mass
 * (twisted 2-form, the domain of @p R) and @p q a twisted 0-form, which
 * lives on the cells paired with the straight 2-cells. Then
 * \f$\sum_c \tilde q_c (R \tilde h)_c = \sum_c \eta_c\f$ (mass-weighted PV
 * is total absolute vorticity).
 * @throws TypeError on forms of other types.
 */
void trisk_potential_vorticity(const Form& eta, const Form& h, const TriskR& R, Form& q);

/// @brief As above, returning a new twisted 0-form.
[[nodiscard]] Form trisk_potential_vorticity(const Form& eta, const Form& h, const TriskR& R);

} // namespace declib
