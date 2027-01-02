/**
 * @file trisk.hpp
 * @brief TRiSK operators on two-dimensional structured grids: R, W, Q,
 *        Phi, the kinetic energy, the mass flux with its depth upwinding,
 *        and the wall closure of GridMapping::twisted_on_primal().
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

#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <petscmat.h>
#include <petscvec.h>

#include "declib/core/types.hpp"
#include "declib/forms/boundary_condition.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/bilinear_operator.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/interior_product.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/nonlinear_operator.hpp"

namespace declib {

namespace detail {
class TriskPhiCore;
struct KineticTerm;
struct TriskQGraphs;
struct MassFluxRatioNodes;
class MassFluxRatioCache;
class TriskWallClosureCore;
class TriskOpenBoundaryCore;
} // namespace detail

/// @cond INTERNAL
namespace ir {
class MatrixStencil;
class NodeBuilder;
} // namespace ir
/// @endcond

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
 * @brief The kinetic energy of the TRiSK scheme: the weights
 *        \f$\phi_{\tilde c, e}\f$ of the product Phi, and the variants
 *        that control the Hollingsworth instability.
 *
 * Combinatorial, Metric and Blended are weights of Phi, so that
 * \f$\tilde K = \tfrac12 \mathrm{Phi}(u, \star u)\f$. Hollingsworth and
 * Custom are sums of such energies of linear maps of the velocity,
 * \f$\tilde K = \sum_k w_k\, \tfrac12 \mathrm{Phi}(A_k u, \star A_k u)\f$
 * with the combinatorial Phi (PhiOptions); KineticEnergy and MassFlux
 * accept every scheme, TriskPhi the first three.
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
    Metric,
    /// Gassmann's blended kinetic energy (Mon. Wea. Rev. 2013; also MPAS):
    /// \f$\tilde K = \alpha \tilde K_{\mathrm{cell}} + (1 - \alpha) \hat R K_{\mathrm{vertex}}\f$,
    /// \f$\alpha\f$ = PhiOptions::blend. \f$K_{\mathrm{vertex}}\f$ is the
    /// kinetic energy of the straight 2-cells (combinatorial weights 1/2
    /// over the straight 2-cells of each edge) and \f$\hat R\f$ spreads it
    /// over the twisted 2-cells by area, \f$\hat R_{\tilde c, v} = |v \cap \tilde c| / |v|\f$
    /// (the kites). Still a Phi: its weights sum to 1 over each edge, so
    /// \f$\sum \tilde K = \tfrac12 \langle u, \star u\rangle\f$.
    Blended,
    /// The modified kinetic energy of Hollingsworth, Kållberg, Renner and
    /// Burridge (Q. J. R. Meteorol. Soc. 109, 1983) with the combinatorial
    /// Phi: \f$\tilde K = (1 - \beta) \tilde K(u) + \beta \tilde K(\bar u)\f$,
    /// \f$\beta\f$ = PhiOptions::cross_weight, where \f$\bar u_e\f$
    /// averages the two edges parallel to \f$e\f$ one row away on either
    /// side across the flow
    /// (\f$\bar u_e = (\sqrt{\sigma_+} u_+ + \sqrt{\sigma_-} u_-) / (2\sqrt{\sigma_e})\f$
    /// with \f$\sigma\f$ the diagonal star; a missing neighbour at a wall
    /// is replaced by \f$e\f$ itself). HKRB (and NEMO's `dynkeg`) use
    /// \f$\beta = 1/3\f$, matched to the vorticity averaging of the
    /// energy-enstrophy (EEN) scheme; \f$\beta = 1/4\f$, the default,
    /// matches the energy-conserving TriskQ (whose vorticity averaging
    /// across the flow has the symbol \f$\tfrac34 + \tfrac14 \cos k\Delta\f$)
    /// and makes the height-coordinate equations linearized about a
    /// uniform flow neutrally stable. Needs the diagonal Hodge star. Its
    /// energy norm is not \f$\tfrac12 \langle u, \star u\rangle\f$: on a
    /// uniform grid the sum carries the cross terms \f$u_{j-1} u_{j+1}\f$
    /// (symbol \f$1 - \beta + \beta \cos^2 k\Delta\f$).
    Hollingsworth,
    /// User terms \f$\sum_k w_k \tilde K(A_k u)\f$ (PhiOptions::terms), with
    /// the combinatorial Phi.
    Custom
};

/**
 * @brief One term \f$w\, \tilde K(A u)\f$ of a PhiScheme::Custom kinetic energy.
 */
struct KineticEnergyTerm {
    /// The weight \f$w \ge 0\f$.
    Real weight = 1;
    /// The linear map \f$A\f$ from straight 1-forms to straight 1-forms;
    /// null is the identity.
    OpPtr map;
};

/**
 * @brief The kinetic energy scheme with its parameters.
 *
 * Converts implicitly from a PhiScheme (with the default parameters).
 */
struct PhiOptions {
    /// The scheme.
    PhiScheme scheme = PhiScheme::Combinatorial;
    /// \f$\alpha\f$ of PhiScheme::Blended, in [0, 1] (Gassmann's 3/4 by
    /// default; MPAS uses 0.625; 1 gives Combinatorial).
    Real blend = 0.75;
    /// \f$\beta\f$ of PhiScheme::Hollingsworth, in [0, 1]: 1/4 (stable with
    /// the energy-conserving TriskQ) by default, 1/3 for HKRB's weights.
    Real cross_weight = 0.25;
    /// The terms of PhiScheme::Custom (at least one).
    std::vector<KineticEnergyTerm> terms;

    PhiOptions() = default;
    /// @brief The scheme @p s with the default parameters.
    PhiOptions(PhiScheme s) : scheme(s) {} // NOLINT(google-explicit-constructor)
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
 * Its rows are built once on the host and applied by a generated kernel.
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
    /// @cond INTERNAL
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    TriskR(SpacePtr domain, TriskWeights weights);
    SpacePtr domain_, range_;
    TriskWeights weights_;
    mutable std::shared_ptr<const ir::MatrixStencil> stencil_; // its rows, which the statements read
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
 * the flux through the extended dual boundary edges of closed walls is
 * zero (natural data, not read) and W is antisymmetric on all edges. With
 * GridMapping::twisted_on_primal() the primal wall edges carry no flux: W
 * ignores those columns, and its rows on the dual edges that cross the
 * walls (where \f$u = 0\f$ is an essential condition) are what PV
 * compatibility needs at the half dual cells; antisymmetry holds on the
 * interior edges. W writes nothing on the extended boundary dual edges
 * (the wall tangential circulation).
 *
 * Open boundaries (GridMapping::twisted_on_primal()). The primal wall edges
 * of the open faces carry flux, and W reads them like interior edges: the
 * same cell-by-cell rule gives their columns, so W is antisymmetric on the
 * interior and open edges together, and its rows on the closed wall edges
 * of a corner cell read the open edges of that cell. The interior weights
 * do not change. The rows that PV compatibility needs on the extended
 * boundary dual edges (\f$\pm 1/2\f$ for each open edge at a boundary
 * vertex) belong to the tangential circulation and are applied by
 * TriskWallClosure::wall_circulation_tendency(). With these, PV
 * compatibility holds on every dual cell, and mass, energy and total
 * circulation change only by boundary fluxes (see TriskWallClosure).
 *
 * Open boundaries (GridMapping::straight_on_primal()). The extended
 * boundary dual edges of the open faces carry the boundary fluxes as the
 * natural data of \f$\tilde F\f$ (one slot per boundary vertex and open
 * face), and W reads them on the wall edges of each face at the vertex
 * with the weights of TriskOpenBoundary. The action includes them (an
 * affine lift); assemble() holds the interior weights, which do not
 * change. PV compatibility then holds with the slot fluxes.
 */
class TriskW final : public LinearOperator {
public:
    /**
     * @brief W from the twisted 1-forms of @p domain, with the R of @p weights.
     * @param open The open faces (BoundaryRegion::face() or
     *        BoundaryRegion::all()), whose wall edges carry flux.
     * @throws TypeError as TriskR::create(); for open faces on a periodic
     *         axis or given by a label.
     */
    [[nodiscard]] static std::shared_ptr<const TriskW> create(SpacePtr domain,
                                                              TriskWeights weights = TriskWeights::Metric,
                                                              std::vector<BoundaryRegion> open = {});

    /// @brief Twisted 1-forms.
    [[nodiscard]] const SpacePtr& domain() const noexcept override { return domain_; }
    /// @brief Straight 1-forms.
    [[nodiscard]] const SpacePtr& range() const noexcept override { return range_; }
    /// @brief The weights of the R it is derived from.
    [[nodiscard]] TriskWeights weights() const noexcept { return weights_; }
    /// @brief The open faces.
    [[nodiscard]] const std::vector<BoundaryRegion>& open() const noexcept { return open_; }
    void apply(const Form& x, Form& y) const override;
    /// @brief The transpose, matrix-free like the action, with the data part of the slot columns.
    void apply_transpose(const Form& y, Form& x) const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    /// @brief True with slot columns (open faces, GridMapping::straight_on_primal()): they read the natural boundary data.
    [[nodiscard]] bool reads_boundary_data() const noexcept override { return slots_; }
    /// @brief True: apply_transpose() gives the data part of the slot columns.
    [[nodiscard]] bool has_data_transpose() const noexcept override { return true; }
    /// @brief `trisk-w`.
    [[nodiscard]] std::string name() const override { return "trisk-w"; }
    /// @cond INTERNAL
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    TriskW(SpacePtr domain, TriskWeights weights, std::vector<BoundaryRegion> open);
    SpacePtr domain_, range_;
    TriskWeights weights_;
    std::vector<BoundaryRegion> open_;
    bool slots_ = false; // straight_on_primal with open faces: columns in natural data
    mutable std::shared_ptr<const ir::MatrixStencil> stencil_; // its rows, which the statements read
};

/**
 * @brief The outflow of the half twisted cells at a boundary, passed on
 *        through the edges on the lines that leave them inward
 *        (GridMapping::straight_on_primal()).
 *
 * With that mapping the boundary runs through the centres of the outer
 * twisted cells and cuts them in half (in quarters at corners). W and Q give
 * the edge that leaves such a cell inward half of what a uniform flow along
 * the boundary needs, because their other half would come from outside the
 * domain. No change of the weights on a local stencil cures that and keeps W
 * antisymmetric, PV compatible and exact for the steady flows. This operator
 * \f$N\f$ (twisted 2-forms to twisted 1-forms) gives the cure, a map of the
 * fluxes that W and Q read:
 * \f[ P = 1 + N d, \qquad (P \tilde F)_{e_n} = \tilde F_{e_n}
 *      + \sum_v c_n\, D_T[v, e_1]\, (d \tilde F)_v, \quad c = (-1, 2, -1) \f]
 * with \f$e_1, e_2, e_3\f$ the first three edges on the line that leaves the
 * boundary cell \f$v\f$ inward across the boundary (correction()). At a
 * corner of the box \f$v\f$ has a line along each axis. On cells of
 * different lengths \f$l_n\f$ (reference lengths on a mapped grid)
 * \f$c = (-1, (1 + r)\, l_1 / l_2, -r\, l_1 / l_3)\f$ with
 * \f$r = (l_1 + l_2) / (l_2 + l_3)\f$. Use \f$P^\dagger Q P\f$ in place of Q:
 * - it does no work, \f$\langle P^\dagger Q P \tilde F, \tilde F\rangle = 0\f$
 *   for every \f$\tilde q\f$ (QScheme::EnergyConserving);
 * - \f$P^\dagger = 1 + d^\dagger N^\dagger\f$ replaces the value on
 *   \f$e_1\f$ by the linear extrapolation from \f$e_2\f$ and \f$e_3\f$,
 *   where W and Q miss nothing: second order for flows along the boundary,
 *   and exact for uniform ones where W is;
 * - \f$d^\dagger = \pm d\f$ on straight 0-forms, so \f$P^\dagger\f$ adds the
 *   gradient of a function that lives on the boundary vertices. The vorticity
 *   tendency \f$d_S P^\dagger Q P \tilde F = d_S Q P \tilde F\f$, and with it
 *   the circulation of every wall, has the balance of Q;
 * - \f$P \tilde F = \tilde F\f$ for a flux without divergence in the
 *   boundary cells, so steady flows of Q in balance with a gradient stay
 *   steady with another boundary value of the Bernoulli function;
 * - the price: \f$d_S W P \tilde F = R\, d_T P \tilde F\f$ is
 *   \f$R\, d_T \tilde F\f$ only where the boundary cells have no
 *   divergence. A uniform \f$\tilde q\f$ stays uniform but for the four
 *   straight cells next to the boundary, in a flow that converges there.
 *
 * All of this holds for values of the mass \f$\tilde h / |\tilde c|\f$ in
 * the boundary cells that act on the boundary (nodal data), as the values of
 * the Bernoulli function do, not for means over the half cells.
 */
class TriskHalfCellFlux final : public LinearOperator {
public:
    /**
     * @brief \f$N\f$ on the twisted 2-forms of @p domain.
     * @throws TypeError unless @p domain holds scalar twisted 2-forms of a
     *         two-dimensional structured grid with
     *         GridMapping::straight_on_primal() and at least three cells
     *         along every axis with boundaries.
     */
    [[nodiscard]] static std::shared_ptr<const TriskHalfCellFlux> create(SpacePtr domain);
    /**
     * @brief \f$P = 1 + N d\f$ on the twisted 1-forms @p fluxes; its
     *        pairing adjoint \f$P^\dagger\f$ is on straight 1-forms.
     *
     * With open faces \f$d\f$ reads the slot fluxes (natural data, see
     * TriskOpenBoundary), so the outflow counts them. The result has no
     * natural data: give it those of the flux before Q reads it.
     * @throws TypeError as create().
     */
    [[nodiscard]] static OpPtr correction(SpacePtr fluxes);

    ~TriskHalfCellFlux() override;

    /// @brief Twisted 2-forms.
    [[nodiscard]] const SpacePtr& domain() const noexcept override { return domain_; }
    /// @brief Twisted 1-forms.
    [[nodiscard]] const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override;
    void apply_transpose(const Form& y, Form& x) const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    /// @brief `trisk-half-cell-flux`.
    [[nodiscard]] std::string name() const override { return "trisk-half-cell-flux"; }
    /// @cond INTERNAL
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    explicit TriskHalfCellFlux(SpacePtr domain);
    SpacePtr domain_, range_;
    std::shared_ptr<const ir::MatrixStencil> stencil_; // its rows, which the statements read
    Mat mat_ = nullptr; // where they reach beyond the ghost layers (three cells) in place of statements
};

/// @brief The bound that the edge values of TriskQ and MassFluxRatio keep (EdgeBoundOptions).
enum class EdgeBound {
    None,     ///< No limiter.
    Positive, ///< Between 0 and \f$\kappa\f$ times the upwind value: nonnegative values stay nonnegative.
    Local     ///< In the local bounds of the two cells: a local minimum and maximum principle.
};

/**
 * @brief The bound of the edge values of a TRiSK operator, the interval limiter of FaceBound and MixingRatio.
 *
 * An edge value \f$\hat\sigma_e\f$ transports the values \f$\sigma\f$ of the cells: the thickness in
 * MassFluxRatio, the potential vorticity in TriskQ. With \f$i\f$ the cell upwind of the edge and \f$j\f$ the
 * other one it is moved to the nearest end of an interval that contains \f$\sigma_i\f$, where it lies outside:
 * - EdgeBound::Positive: \f$0 \le \hat\sigma_e \le \kappa \sigma_i\f$ (\f$\sigma_i\f$ itself where it is not
 *   positive);
 * - EdgeBound::Local: \f$[m_j, M_j] \cap [\sigma_i - c\,(M_i - \sigma_i), \sigma_i + c\,(\sigma_i - m_i)]\f$ with
 *   \f$c\f$ = band and the bounds \f$[m, M]\f$ of the two cells from #ratio_bounds and #neighbourhood, as for a
 *   MixingRatio.
 *
 * Let the cells carry \f$\mu > 0\f$ and lose \f$V_e \ge 0\f$ through an outflow edge per unit of time. A forward
 * Euler step of \f$\Delta t\f$, and each strong-stability-preserving Runge-Kutta method made of such steps, then
 * keeps \f$\sigma \ge 0\f$ (Positive) under \f$\kappa\, \Delta t \sum_{e\ \text{out}} V_e \le \mu_i\f$, and
 * \f$\sigma_i' = (\mu\sigma)_i' / \mu_i'\f$ in \f$[m_i, M_i]\f$ (Local) under
 * \f$(1 + c)\, \Delta t \sum_{e\ \text{out}} V_e \le \mu_i\f$. What \f$\mu\f$ and \f$V\f$ are is said with each
 * operator.
 *
 * The bounds read the values of cells, not natural boundary data; a cell outside the domain is left out. An edge
 * through which nothing flows is not limited. The derivatives are those of the active branch
 * (DerivativeQuality::Piecewise); Linearization::Approximate freezes the blend of the edge value with the upwind
 * value.
 */
struct EdgeBoundOptions {
    /// The bound.
    EdgeBound bound = EdgeBound::None;
    /// \f$\kappa \ge 1\f$ of EdgeBound::Positive.
    Real kappa = 2;
    /// Which bounds a cell has (EdgeBound::Local). RatioBounds::Local needs a topology stencil width of 2,
    /// RatioBounds::Relaxed and RatioBounds::SmoothExtrema one of 3.
    RatioBounds ratio_bounds = RatioBounds::Local;
    /// The neighbours whose values bound that of a cell (EdgeBound::Local, but for RatioBounds::Global).
    RatioNeighbourhood neighbourhood = RatioNeighbourhood::Star;
    /// \f$c > 0\f$ of EdgeBound::Local.
    Real band = 1;
    /// The factor of the second differences in RatioBounds::Relaxed and RatioBounds::SmoothExtrema.
    Real relaxation = 0.5;
    /// Global lower bound of EdgeBound::Local, on top of the local ones. MassFluxRatio takes at least 0.
    Real lower = -std::numeric_limits<Real>::infinity();
    /// Global upper bound of EdgeBound::Local.
    Real upper = std::numeric_limits<Real>::infinity();

    EdgeBoundOptions() = default;
    /// The bound @p b with the default parameters.
    EdgeBoundOptions(EdgeBound b) noexcept : bound(b) {} // NOLINT: implicit
};

/**
 * @brief The coefficients of the TRiSK PV flux Q on the stencil of W.
 *
 * Potential-enstrophy and doubly conserving variants are listed in TODO.md.
 */
enum class QScheme {
    /// \f$Q_{e, e'} = W_{e, e'} (\hat q_e + \hat q_{e'}) / 2\f$: antisymmetric
    /// in the pairing for every \f$\tilde q\f$, so the Coriolis and vorticity
    /// term does no work (the default).
    EnergyConserving,
    /// \f$Q_{e, e'} = \hat q_e W_{e, e'}\f$: not antisymmetric.
    Accurate
};

/**
 * @brief The pairs of wall edges of Q with GridMapping::straight_on_primal().
 *
 * With that mapping the primal edges along a wall carry dynamic velocities,
 * and the total circulation (the sum of the absolute vorticity) changes by
 * the Q flux along the walls. Pairs of one wall edge and one interior edge
 * use the edge value of the interior edge under each rule but Plain;
 * pairs of two wall edges use the rule below. The edges of one wall loop
 * are those around the box (both axes bounded) or along one wall of a
 * channel. Ignored with GridMapping::twisted_on_primal() and on periodic
 * grids.
 */
enum class QWallRule {
    /// The mean of the boundary data of \f$\tilde q\f$ at the wall-edge
    /// midpoints (its natural data) on the two edges (the default). The
    /// total circulation is exact when the boundary data are one constant
    /// per wall loop; varying data are allowed and make it drift.
    BoundaryData,
    /// The mean of the edge values \f$\hat q\f$ over the wall loop: total
    /// circulation exact for any data, not local along a wall (one
    /// reduction per evaluation).
    LoopMean,
    /// The plain coefficients everywhere: no wall rule, total circulation
    /// not conserved.
    Plain
};

/**
 * @brief How the edge values \f$\hat q_e\f$ of Q come from \f$\tilde q\f$.
 *
 * \f$\tilde q\f$ lives on the cells \f$T_0\f$ paired with the straight
 * 2-cells. The twisted edge \f$\tilde e\f$ that crosses edge \f$e\f$ joins
 * two of them (its ends); its direction is called \f$b\f$ below.
 */
enum class QEdgeReconstruction {
    /// The mean of \f$\tilde q\f$ at the two ends of \f$\tilde e\f$
    /// (the default). With GridMapping::straight_on_primal() a wall edge
    /// takes the value of its interior cell. TriskQOptions::centered_order 4
    /// and 6 take four and six points on the line through the ends: the
    /// value at the edge of the polynomial whose means over the straight
    /// 2-cells are \f$\tilde q\f$ (the widths of Weno),
    /// \f$(-1, 7, 7, -1)/12\f$ and \f$(1, -8, 37, 37, -8, 1)/60\f$ on cells of
    /// one size. The order drops by two
    /// where the line leaves the domain. Linear in \f$\tilde q\f$, keeps
    /// constants, and reads neither the velocity nor boundary data.
    Centered,
    /// The anticipated potential vorticity method (Sadourny and Basdevant
    /// 1985, as in Ringler et al. 2010): \f$\hat q_e = \bar q_e - \tau\,
    /// (v_e \partial_b \tilde q + w_e \partial_e \tilde q)\f$ with
    /// \f$\tau = c |e| / \sqrt{v_e^2 + w_e^2}\f$ (Chen, Gunzburger and Ringler
    /// 2011). \f$w_e = u_e / |e|\f$ is the velocity along \f$e\f$ and
    /// \f$v_e = \pm (W \star u)_e / |e|\f$ the TRiSK velocity along
    /// \f$b\f$; \f$\partial_b \tilde q\f$ is the difference across
    /// \f$\tilde e\f$ over its length (the boundary data at a wall-edge
    /// midpoint close a half edge), \f$\partial_e \tilde q\f$ the difference
    /// of \f$\tilde q\f$ averaged to the two ends of \f$e\f$ over \f$|e|\f$
    /// (from the cells around an interior vertex, and from the boundary data
    /// of the wall edges at a wall vertex with GridMapping::straight_on_primal();
    /// left out where an end of \f$e\f$ lies outside the domain). The sign
    /// of \f$v_e\f$ follows from the orientations of the edges and of the
    /// star. Exact for linear \f$\tilde q\f$ and a uniform flow. Linear in
    /// \f$\tilde q\f$ for a given velocity; constants are kept. On
    /// non-orthogonal maps \f$b\f$ and \f$e\f$ are not perpendicular and
    /// the two terms are the along-direction parts only.
    Apvm,
    /// One-dimensional WENO face reconstruction (order 3 or
    /// 5) of \f$\tilde q\f$ to the edge along the line of cells through
    /// the ends of \f$\tilde e\f$, upwinded by \f$v_e\f$ (QWenoUpwind). The
    /// points of \f$\tilde q\f$ are means over the straight 2-cells around
    /// them, whose measures are the widths of the cells: the order holds on
    /// stretched and smoothly mapped grids. With
    /// GridMapping::twisted_on_primal() the points on a wall hold the value
    /// there: their half cells count twice. With
    /// GridMapping::straight_on_primal() the boundary data at a wall-edge
    /// midpoint are the last point of a line (a value at the wall, a cell of
    /// no width), and wall edges take the value
    /// of their interior cell. Where a line is too short the order drops to
    /// 3, then to Centered. Keeps constants; not linear in \f$\tilde q\f$.
    Weno
};

/// @brief How QEdgeReconstruction::Weno weighs its two one-sided values
/// \f$q^-_e\f$ (upwind for \f$v_e > 0\f$) and \f$q^+_e\f$ (for \f$v_e < 0\f$).
enum class QWenoUpwind {
    /// The value of the upwind side, by the sign of \f$v_e\f$; Centered where
    /// \f$v_e = 0\f$. The edge value jumps where \f$v_e\f$ changes sign.
    Sign,
    /// \f$\hat q_e = \frac{1 + c_e}{2} q^-_e + \frac{1 - c_e}{2} q^+_e\f$ with
    /// \f$c_e = v_e / \sqrt{v_e^2 + w_e^2}\f$, the cosine of the angle
    /// between the velocity and \f$b\f$ (0 at rest; \f$w_e\f$ and \f$b\f$
    /// as in QEdgeReconstruction::Apvm). Fully upwind for a flow across the
    /// edge, the mean of both sides for a flow along it, and continuous in
    /// between, so round-off in a vanishing \f$v_e\f$ does not switch the
    /// value. Of the same order as Sign, and independent of the units of the
    /// velocity.
    Smooth
};

/// @brief Options of TriskQ.
struct TriskQOptions {
    /// The coefficients.
    QScheme scheme = QScheme::EnergyConserving;
    /// The rule for pairs of wall edges.
    QWallRule wall_rule = QWallRule::BoundaryData;
    /// The edge values of \f$\tilde q\f$.
    QEdgeReconstruction edge = QEdgeReconstruction::Centered;
    /// The weights of the W that Q is built on.
    TriskWeights weights = TriskWeights::Metric;
    /// The velocity \f$u\f$ (straight 1-form) that QEdgeReconstruction::Apvm
    /// and QEdgeReconstruction::Weno read, held by reference: it must
    /// outlive the operator, and updating it updates Q.
    const Form* velocity = nullptr;
    /// The Hodge star from straight to twisted 1-forms in \f$v_e\f$; null
    /// means `HodgeStar::create()` of the straight 1-forms.
    OpPtr star;
    /// The constant \f$c\f$ of the APVM time scale.
    Real apvm_c = 0.5;
    /// The order of the edge values of QEdgeReconstruction::Centered: 2, 4 or 6.
    int centered_order = 2;
    /// The WENO order, 3 or 5.
    int weno_order = 5;
    /// The \f$\epsilon\f$ of the WENO smoothness weights.
    Real weno_epsilon = 1e-6;
    /// The WENO weights, WenoWeights::JiangShu or WenoWeights::Z (with the power 2).
    WenoWeights weno_weights = WenoWeights::JiangShu;
    /// The weights of the two one-sided WENO values.
    QWenoUpwind weno_upwind = QWenoUpwind::Sign;
    /// The open faces: Q is built on the W of TriskW::create() with these
    /// faces. With GridMapping::twisted_on_primal() the fluxes through their
    /// wall edges enter like interior fluxes, with the same coefficients.
    /// With GridMapping::straight_on_primal() the action reads the slot
    /// fluxes (the natural data of \f$\tilde F\f$) with the boundary data
    /// of \f$\tilde q\f$ at the midpoint of the row's wall edge as the
    /// coefficient (see TriskOpenBoundary); matrices hold the rest.
    std::vector<BoundaryRegion> open;
    /**
     * @brief The bound of the edge values.
     *
     * With QScheme::Accurate the PV flux is \f$\hat q_e (W \tilde F)_e\f$, and the straight 2-cells carry the mass
     * \f$\mu = R \tilde h\f$ with the flux \f$V_e = |(W \tilde F)_e|\f$. With EdgeBound::Local and a mass that moves by
     * the same \f$\tilde F\f$ (that of the limited mass flux \f$r \odot \tilde F\f$, if there is a MassFluxRatio), the
     * potential vorticity \f$(\eta - \Delta t\, d\, Q \tilde F) / (R \tilde h')\f$ stays in its local bounds. At the
     * walls of GridMapping::straight_on_primal() that takes QWallRule::Plain: under the other rules the
     * coefficients of the wall edges, which conserve the total circulation, are no edge values, and the cells at
     * walls have no bound. With QScheme::EnergyConserving the coefficients are means over pairs of edges and no
     * bound of \f$\tilde q\f$ follows; the product stays antisymmetric, and the limiter only damps.
     */
    EdgeBoundOptions bound;
    /**
     * @brief The flux \f$\tilde F\f$ (twisted 1-form) whose signs \f$(W \tilde F)_e\f$ tell the upwind side of the
     *        #bound, held by reference: it must outlive the operator, and updating it updates Q.
     *
     * Usually the form Q is applied to. Q stays linear in its argument; TriskQ::node() takes the signs from its
     * input instead.
     */
    const Form* flux = nullptr;
    /**
     * @brief The cap of the coefficients by the depth: the largest ratio \f$\kappa\f$ of depths across which Q takes
     *        its coefficients as they are; 0 for no cap.
     *
     * Between a thin and a deep edge \f$\tilde q \sim f / h\f$ of the thin one multiplies the flux of the deep one, so the
     * fluid in the thin layer feels the Coriolis acceleration times the ratio of the depths. With a cap every
     * coefficient of a pair of edges takes the factor
     * \f[
     *   \min\Bigl(1, \frac{\kappa \max(|\eta_e|, |\eta_{e'}|)}{\max(h_e, h_{e'})\, c_{e, e'}}\Bigr)
     * \f]
     * with \f$c_{e, e'}\f$ the larger size of the edge values \f$\hat q\f$ of the two (at walls of what the #wall_rule
     * puts in their place), \f$\eta_e\f$ the larger \f$\tilde q\, R\tilde h\f$ per area at the ends of the edge value and
     * \f$h_e\f$ the larger \f$\tilde h\f$ per area beside the edge. No pair then accelerates the fluid by more than
     * \f$\kappa\f$ times the absolute vorticity times the velocity at the other edge. The factor is symmetric, so the
     * product stays antisymmetric. It is 1 where \f$\kappa\f$ bounds the ratio of the depths around the two edges and the
     * edge values lie between those of \f$\tilde q\f$ at the ends; where it is less, a uniform \f$\tilde q\f$ does not
     * give the multiple of W, and along walls of GridMapping::straight_on_primal() the total circulation is not exact.
     * Prescribed fluxes through open faces of that mapping have no cap. Needs QScheme::EnergyConserving and a value of
     * at least 1; 2 to 4 is a good choice.
     */
    Real depth_ratio = 0;
    /**
     * @brief The mass \f$\tilde h\f$ (twisted 2-form) of the cap by the depth, held by reference: it must outlive the
     *        operator, and updating it updates Q. The one in the denominator of \f$\tilde q = (du + f) / R\tilde h\f$;
     *        TriskQ::node() takes it as its fourth input instead.
     */
    const Form* mass = nullptr;
};

/**
 * @brief The TRiSK PV flux \f$Q(\tilde q) \tilde F\f$, a straight 1-form,
 *        of the potential vorticity \f$\tilde q\f$ (twisted 0-form) and a
 *        flux \f$\tilde F\f$ (twisted 1-form).
 *
 * \f$(Q(\tilde q) \tilde F)_e = \sum_{e'} W_{e, e'}\, c_{e, e'}\, \tilde F_{e'}\f$
 * on the stencil of TriskW, with the coefficients \f$c\f$ of QScheme from
 * the edge values \f$\hat q\f$ of QEdgeReconstruction and the wall rule
 * of QWallRule. A uniform \f$\tilde q = 1\f$ (with boundary data 1) gives
 * \f$Q = W\f$, so PV compatibility carries over. In the shallow water
 * equations \f$u_t = -Q(\tilde q) \tilde F - d(\ldots)\f$.
 *
 * - QScheme::EnergyConserving is antisymmetric in the pairing for every
 *   \f$\tilde q\f$ and every edge reconstruction, wall rules included.
 * - With GridMapping::straight_on_primal() and walls, the total
 *   circulation \f$\sum_c (d_S Q \tilde F)_c\f$ is zero under
 *   QWallRule::BoundaryData (boundary data constant on each wall loop) and
 *   QWallRule::LoopMean.
 *
 * Evaluated as a graph of two nodes, the edge values and the flux with them
 * as coefficients. Linear in \f$\tilde F\f$ (fix_left() keeps the edge
 * values until \f$\tilde q\f$ or the velocity change). Linear in \f$\tilde q\f$
 * for Centered and Apvm, where fix_right() is exact and reads the boundary
 * data of its argument; with Weno, linearization() freezes the WENO weights.
 * The derivative in the velocity is not part of the bilinear structure:
 * velocity_derivative() gives it for Apvm and for Weno with
 * QWenoUpwind::Smooth.
 */
class TriskQ final : public BilinearOperator {
public:
    /**
     * @brief Q for the twisted 1-forms (fluxes) of @p fluxes.
     * @throws TypeError unless @p fluxes holds scalar twisted 1-forms on a
     *         two-dimensional structured grid; as TriskR::create() for
     *         TriskWeights::Metric; without a velocity for Apvm and Weno, for
     *         a velocity or star of other spaces, for a WENO order other than
     *         3 and 5 or a centered order other than 2, 4 and 6, and when the
     *         grid's stencil width is below 2 (Weno of order 3, Centered of
     *         order 4) or 3 (orders 5 and 6); with a bound, without a flux,
     *         for one of another space, for invalid parameters and a stencil
     *         width below that of the bound (EdgeBoundOptions); with a cap,
     *         without a mass, for one of another space, for a
     *         TriskQOptions::depth_ratio below 1 and for QScheme::Accurate.
     */
    [[nodiscard]] static std::shared_ptr<const TriskQ> create(SpacePtr fluxes, const TriskQOptions& options = {});
    ~TriskQ() override;

    /**
     * @brief \f$(\tilde q, \tilde F, u) \mapsto Q(\tilde q; u) \tilde F\f$ as
     *        a node of expression graphs, with the velocity \f$u\f$ (a
     *        straight 1-form) as its third input instead of
     *        TriskQOptions::velocity (ignored).
     *
     * Inputs 0, 1 and 2 are left(), right() and range() of create(@p fluxes,
     * @p options); the range is range(). The node reads the
     * boundary data of the velocity where the Hodge star does, and those
     * of \f$\tilde q\f$ and \f$\tilde F\f$ as apply() does. Derivatives:
     * - in \f$\tilde F\f$: fix_left(), exact;
     * - in \f$\tilde q\f$: fix_right() for QEdgeReconstruction::Centered and
     *   QEdgeReconstruction::Apvm, exact_jacobian_left() for
     *   QEdgeReconstruction::Weno (the WENO weights differentiated), exact;
     *   Linearization::Approximate freezes the WENO weights (linearization());
     * - in \f$u\f$: none for Centered (not read); velocity_derivative() for
     *   Apvm and for Weno with QWenoUpwind::Smooth, the derivative away
     *   from edges where \f$v_e = w_e = 0\f$ (DerivativeQuality::Piecewise);
     *   zero for Weno with QWenoUpwind::Sign, which reads only the signs of
     *   the velocity (DerivativeQuality::Piecewise).
     *   Linearization::Approximate freezes the velocity.
     *
     * With TriskQOptions::bound the upwind sides of the bound come from
     * \f$\tilde F\f$, not from TriskQOptions::flux (ignored), and the
     * derivatives in \f$\tilde q\f$ and \f$\tilde F\f$ are those of the
     * active branch (DerivativeQuality::Piecewise). The product is
     * continuous in \f$\tilde F\f$ with QScheme::Accurate.
     *
     * With TriskQOptions::depth_ratio the mass is the fourth input, instead
     * of TriskQOptions::mass (ignored). The derivatives in it and in
     * \f$\tilde q\f$ are those of the active branch
     * (DerivativeQuality::Piecewise); Linearization::Approximate freezes the
     * factors of the cap.
     *
     * Second derivatives in every pair of inputs: exact in \f$\tilde q\f$ and
     * \f$\tilde F\f$, of the active branch in \f$u\f$.
     * @throws TypeError as create().
     */
    [[nodiscard]] static NaryPtr node(SpacePtr fluxes, TriskQOptions options = {});

    /// @brief Twisted 0-forms (the potential vorticity).
    [[nodiscard]] const SpacePtr& left() const noexcept override;
    /// @brief Twisted 1-forms (the flux).
    [[nodiscard]] const SpacePtr& right() const noexcept override;
    /// @brief Straight 1-forms.
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    /// @brief The options it was built with.
    [[nodiscard]] const TriskQOptions& options() const noexcept;
    void apply(const Form& a, const Form& b, Form& c) const override;
    /// @brief \f$\tilde F \mapsto Q(\tilde q) \tilde F\f$, with the edge values of \f$\tilde q\f$ kept until it or the velocity change.
    [[nodiscard]] OpPtr fix_left(const Form& a) const override;
    /// @brief \f$\tilde q \mapsto Q(\tilde q) \tilde F\f$. @throws TypeError for Weno and with a bound or a cap (use linearization()).
    [[nodiscard]] OpPtr fix_right(const Form& b) const override;
    /// @brief False for Weno and with a bound or a cap.
    [[nodiscard]] bool is_linear_in_left() const noexcept override;
    /**
     * @brief \f$\tilde p \mapsto Q(\tilde p) \tilde F\f$ with the WENO
     *        weights, upwind sides and blends of the bound and factors of the
     *        cap frozen at @p q: fix_right() for Centered and Apvm without
     *        a bound and a cap.
     *
     * Applied to @p q itself it gives `apply(q, F)`. Holds both forms by
     * reference.
     */
    [[nodiscard]] OpPtr linearization(const Form& q, const Form& F) const;
    /// @brief linearization(a, b).
    [[nodiscard]] OpPtr approximate_jacobian_left(const Form& a, const Form& b) const override;
    /// @brief True without a bound and a cap: Weno's edge values are smooth in \f$\tilde q\f$ at a fixed velocity.
    [[nodiscard]] bool has_exact_jacobian_left() const noexcept override;
    /// @brief True: with a bound or a cap the derivative of the active branch.
    [[nodiscard]] bool has_piecewise_jacobian_left() const noexcept override { return true; }
    /// @brief exact_jacobian_left(), or with a bound or a cap the same of the active branch.
    [[nodiscard]] OpPtr piecewise_jacobian_left(const Form& a, const Form& b) const override;
    /**
     * @brief \f$\delta\tilde q \mapsto \partial_{\tilde q} (Q(\tilde q) \tilde F)\, \delta\tilde q\f$ at
     *        @p a, with @p b as \f$\tilde F\f$: fix_right() for Centered and
     *        Apvm; for Weno the edge stencil of the derivatives of the WENO
     *        values (their nonlinear weights differentiated) at the
     *        current velocity, with the boundary data of the direction
     *        read as apply() reads those of \f$\tilde q\f$.
     *
     * Holds both forms by reference.
     * @throws TypeError with a bound or a cap (use piecewise_jacobian_left()).
     */
    [[nodiscard]] OpPtr exact_jacobian_left(const Form& a, const Form& b) const override;
    /// @brief True: every edge reconstruction has linearization().
    [[nodiscard]] bool has_approximate_jacobian_left() const noexcept override { return true; }
    /**
     * @brief The derivative of \f$Q(\tilde q) \tilde F\f$ in the velocity,
     *        \f$\delta u \mapsto \partial_u (Q(\tilde q) \tilde F)\, \delta u\f$,
     *        at the current velocity, or null where it is zero: Centered does
     *        not read the velocity, and Weno with QWenoUpwind::Sign reads
     *        only its sign.
     *
     * For Apvm and for Weno with QWenoUpwind::Smooth it is exact away from edges where \f$v_e = w_e = 0\f$ (taken
     * as zero there). Holds both forms and the velocity by reference.
     */
    [[nodiscard]] OpPtr velocity_derivative(const Form& q, const Form& F) const;
    /**
     * @brief The derivative of \f$Q(\tilde q) \tilde F\f$ in the mass of the cap (TriskQOptions::mass) at a fixed
     *        \f$\tilde q\f$, of the active branch, or null without a cap. Holds the forms by reference.
     */
    [[nodiscard]] OpPtr mass_derivative(const Form& q, const Form& F) const;
    /**
     * @brief The edge values \f$\hat q\f$ of @p q, one per edge, written in
     *        the layout of the straight 1-forms (range()).
     */
    void edge_values(const Form& q, Form& qe) const;
    /**
     * @brief Whether the product reads natural boundary data of argument
     *        @p s: of \f$\tilde q\f$ where the edge values or the wall rule
     *        reach the boundary data at walls (QWallRule::BoundaryData), and
     *        both with slot columns (open faces).
     */
    [[nodiscard]] bool reads_data(int s) const noexcept override;
    /// @brief True: the partial applications and linearization() transpose with the data parts.
    [[nodiscard]] bool has_data_derivative(int) const noexcept override { return true; }
    /// @brief True: the second derivatives come from those of the edge values (the WENO weights differentiated).
    [[nodiscard]] bool has_second_derivative(int s, int t) const noexcept override
    {
        return (s == 0 || s == 1) && (t == 0 || t == 1);
    }
    void apply_second_derivative(int s, int t, const Form& a, const Form& b, const Form& v, const Form& u,
                                 Form& y) const override;
    void apply_second_derivative_transpose(int s, int t, const Form& a, const Form& b, const Form& v, const Form& w,
                                           Form& z) const override;
    /// @brief `trisk-q`.
    [[nodiscard]] std::string name() const override { return "trisk-q"; }
    /// @cond INTERNAL
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    explicit TriskQ(std::shared_ptr<const detail::TriskQGraphs> graphs);
    std::shared_ptr<const detail::TriskQGraphs> graphs_;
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
     *         two-dimensional structured grid; as TriskR::create() for
     *         PhiScheme::Metric and PhiScheme::Blended; for
     *         PhiScheme::Hollingsworth and PhiScheme::Custom (sums of energies
     *         of mapped velocities, not one product: use KineticEnergy and
     *         MassFlux), and for a blend outside [0, 1].
     */
    [[nodiscard]] static std::shared_ptr<const TriskPhi> create(SpacePtr left,
                                                                const PhiOptions& scheme = PhiScheme::Combinatorial);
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
    /// @cond INTERNAL
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    friend class KineticEnergy;
    explicit TriskPhi(std::shared_ptr<const detail::TriskPhiCore> core);
    std::shared_ptr<const detail::TriskPhiCore> core_;
};

/**
 * @brief The TRiSK kinetic energy \f$\tilde K = \tfrac12 \mathrm{Phi}(u, \star u)\f$,
 *        a twisted 2-form, of a straight 1-form \f$u\f$.
 *
 * With the diagonal Hodge star \f$\tilde K \ge 0\f$ cell by cell, and
 * \f$\sum_{\tilde c} \tilde K_{\tilde c} = \tfrac12 \langle u, \star u\rangle\f$
 * exactly (not for PhiScheme::Hollingsworth, whose energy norm smooths
 * across the flow). The Jacobian is exact,
 * \f$J v = \tfrac12 \mathrm{Phi}(v, \star u) + \tfrac12 \mathrm{Phi}(u, \star v)\f$,
 * with a matrix-free transpose; for PhiScheme::Hollingsworth and
 * PhiScheme::Custom, \f$\tilde K = \sum_k w_k \tilde K_0(A_k u)\f$ and
 * \f$J = \sum_k w_k J_0(A_k u) A_k\f$. The energy of the shallow water equations
 * is \f$\sum_{\tilde c} (\tilde h_{\tilde c} / |\tilde c|)\, \tilde K_{\tilde c}\f$
 * plus the potential energy; its derivative in \f$u\f$ is MassFlux.
 */
class KineticEnergy final : public NonlinearOperator {
public:
    /**
     * @brief The kinetic energy of the straight 1-forms of @p domain.
     * @param star A Hodge star from @p domain to the twisted 1-forms; null
     *        means `HodgeStar::create(domain)`.
     * @throws TypeError unless @p domain holds scalar straight 1-forms on a
     *         two-dimensional structured grid; as TriskR::create() for
     *         PhiScheme::Metric and PhiScheme::Blended; for a @p star with
     *         other spaces; for PhiScheme::Hollingsworth with a star that is
     *         not diagonal; for PhiScheme::Custom without terms, with a
     *         negative weight or a map that is not from and to the straight
     *         1-forms, and for a blend or cross weight outside [0, 1].
     */
    [[nodiscard]] static std::shared_ptr<const KineticEnergy>
    create(SpacePtr domain, const PhiOptions& scheme = PhiScheme::Combinatorial, OpPtr star = nullptr);

    /// @brief Straight 1-forms.
    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    /// @brief Twisted 2-forms.
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    /// @brief The Hodge star it uses.
    [[nodiscard]] const OpPtr& star() const noexcept { return star_; }
    /// @brief The scheme.
    [[nodiscard]] PhiScheme scheme() const noexcept;
    void apply(const Form& x, Form& y) const override;
    [[nodiscard]] OpPtr jacobian(const Form& x) const override;
    void apply_jacobian(const Form& x, const Form& v, Form& y) const override;
    void apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const override;
    /// @brief True: \f$\tilde K\f$ is quadratic, with \f$D^2 \tilde K(x)[v_1, v_2] = J(v_2)\, v_1\f$ at every \f$x\f$.
    [[nodiscard]] bool has_second_derivative() const noexcept override { return true; }
    /// @brief DerivativeQuality::Exact at every order (the third derivative is zero).
    [[nodiscard]] DerivativeQuality differentiability(int order = 1) const noexcept override;
    /// @brief \f$D^2 \tilde K[v_1, v_2] = J(v_2)\, v_1\f$, the Jacobian at @p v2 applied to @p v1.
    void apply_second_derivative(const Form& x, const Form& v1, const Form& v2, Form& y) const override;
    /// @brief \f$(D^2 \tilde K[v])^T w = J(v)^T w\f$.
    void apply_second_derivative_transpose(const Form& x, const Form& v, const Form& w, Form& z) const override;
    /// @brief `kinetic-energy`.
    [[nodiscard]] std::string name() const override { return "kinetic-energy"; }
    /// @cond INTERNAL
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    KineticEnergy(std::shared_ptr<const detail::TriskPhiCore> core, OpPtr star, PhiScheme scheme,
                  const std::vector<detail::KineticTerm>& terms);
    SpacePtr domain_, range_;
    PhiScheme scheme_;
    OpPtr star_;
    std::shared_ptr<const ComposedOperator> graph_; // its definition: a sum of Phi nodes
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
 * \f$h_0 \star u\f$. For PhiScheme::Hollingsworth and PhiScheme::Custom
 * \f$\tilde F = \sum_k w_k A_k^\dagger \tilde F_0(\tilde h, A_k u)\f$
 * (\f$A_k^\dagger\f$ the pairing adjoint), still exactly the derivative of
 * the kinetic energy. Bilinear (linear in each argument); the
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
    create(SpacePtr velocity, const PhiOptions& scheme = PhiScheme::Combinatorial, OpPtr star = nullptr);

    /// @brief Twisted 2-forms (the mass).
    [[nodiscard]] const SpacePtr& left() const noexcept override;
    /// @brief Straight 1-forms (the velocity).
    [[nodiscard]] const SpacePtr& right() const noexcept override;
    /// @brief Twisted 1-forms (the flux).
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    /// @brief The Hodge star it uses.
    [[nodiscard]] const OpPtr& star() const noexcept { return star_; }
    /// @brief The scheme.
    [[nodiscard]] PhiScheme scheme() const noexcept;
    void apply(const Form& a, const Form& b, Form& c) const override;
    [[nodiscard]] OpPtr fix_left(const Form& a) const override;
    [[nodiscard]] OpPtr fix_right(const Form& b) const override;
    /**
     * @brief The edge depth \f$h_e\f$ of @p h, one value per edge, written
     *        in the layout of the twisted 1-forms (range()): that of the
     *        Phi weights (the combinatorial ones for PhiScheme::Hollingsworth
     *        and PhiScheme::Custom).
     */
    void edge_depth(const Form& h, Form& he) const;
    /// @brief `mass-flux`.
    [[nodiscard]] std::string name() const override { return "mass-flux"; }
    /// @cond INTERNAL
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    MassFlux(std::shared_ptr<const detail::TriskPhiCore> core, OpPtr star, PhiScheme scheme,
             const std::vector<detail::KineticTerm>& terms);
    SpacePtr left_, right_, range_;
    PhiScheme scheme_;
    OpPtr star_;
    OpPtr depth_;                                   // edge_depth()
    std::shared_ptr<const ComposedOperator> graph_; // its definition
};

/**
 * @brief How MassFluxRatio reconstructs the depth \f$\hat h_e\f$ at a twisted edge.
 */
enum class DepthReconstruction {
    /// \f$r = 1\f$: the unmodified mass flux (the default).
    Centered,
    /// The density of the twisted 2-cell upwind of the edge (first order).
    Upwind,
    /// WENO (order 3 or 5) of the densities along the line of twisted
    /// 2-cells across the edge, upwinded by the sign of the flux, with the
    /// measures of the cells as their widths (as QEdgeReconstruction::Weno).
    Weno
};

/// @brief Options of MassFluxRatio.
struct MassFluxRatioOptions {
    /// The reconstruction of \f$\hat h_e\f$.
    DepthReconstruction reconstruction = DepthReconstruction::Centered;
    /// The Phi whose edge depth \f$h_e\f$ is the denominator (that of the MassFlux in use).
    PhiOptions phi = PhiScheme::Combinatorial;
    /// The WENO order, 3 or 5.
    int weno_order = 5;
    /// The \f$\epsilon\f$ of the WENO smoothness weights.
    Real weno_epsilon = 1e-6;
    /// The WENO weights, WenoWeights::JiangShu or WenoWeights::Z (with the power 2).
    WenoWeights weno_weights = WenoWeights::JiangShu;
    /// The open faces (GridMapping::twisted_on_primal()): Q is built on
    /// the W of TriskW::create() with these faces, so the fluxes through
    /// their wall edges enter like interior fluxes, with the same
    /// coefficients.
    std::vector<BoundaryRegion> open;
    /**
     * @brief The bound of \f$\hat h_e\f$.
     *
     * The cells carry \f$\mu = |\tilde c|\f$ and the volume flux \f$V_e = |\tilde F_e| / h_e\f$, so the
     * density \f$\sigma = \tilde h_{\tilde c} / |\tilde c|\f$ stays nonnegative (EdgeBound::Positive), or keeps local bounds
     * up to compression and expansion (EdgeBound::Local, as MixingRatio::volume()). Unlike the reconstruction, the bound
     * covers every edge, those next to cells cut by walls and #reconstruction Centered included, so \f$r \ne 1\f$
     * is possible there: the total circulation of GridMapping::straight_on_primal() is then exact only while
     * the limiter leaves the wall edges alone. Energy and mass stay exact.
     *
     * The gradient takes the same \f$r\f$, so an edge whose upwind cell is empty feels no pressure gradient:
     * keep a thin layer rather than none. At \f$\tilde F_e = 0\f$ nothing is limited, so a layer at rest starts to
     * flow over a dry cell with DepthReconstruction::Centered.
     */
    EdgeBoundOptions bound;
};

/**
 * @brief The depth upwinding of the TRiSK mass flux: the diagonal map
 *        \f$\tilde G \mapsto r \odot \tilde G\f$ on twisted 1-forms, with
 *        \f$r_e = \hat h_e / h_e\f$ frozen at a mass \f$\tilde h\f$ and a
 *        flux \f$\tilde F\f$.
 *
 * The DEC form of the depth part of the energy-conserving upwinding of
 * Wimmer, Cotter and Bauer (J. Comput. Phys. 401, 2020):
 * \f[
 *   \partial_t \tilde h = -\tilde d (r \odot \tilde F), \qquad
 *   \partial_t u = -Q(\tilde q) \tilde F - r \odot d B .
 * \f]
 * \f$\hat h_e\f$ is the density \f$\tilde h_{\tilde c} / |\tilde c|\f$
 * reconstructed at the twisted edge \f$e\f$ (DepthReconstruction) on the
 * side the flux comes from (the twisted 2-cell with incidence \f$+1\f$ when
 * \f$\tilde F_e \ge 0\f$), and \f$h_e\f$ the edge depth of Phi (MassFlux::edge_depth()).
 * pairing_adjoint() is the same diagonal map on straight 1-forms, the
 * factor of the gradient term, so the two use the same \f$r\f$ and the
 * energy stays exact for every reconstruction:
 * \f$\langle r \odot \tilde F, dB\rangle\f$ appears in both tendencies with
 * opposite signs. Mass stays exact; PV compatibility holds only for
 * \f$r = 1\f$.
 *
 * Walls: \f$r = 1\f$ on edges whose stencil reaches a twisted 2-cell cut by
 * a wall (the half and quarter dual cells of GridMapping::straight_on_primal(),
 * whose densities sit off their centres) or runs out of cells; WENO5 first
 * falls back to WENO3. In particular \f$r = 1\f$ on the edges next to the
 * walls, so the Kelvin rules (QWallRule, TriskWallClosure) keep the total
 * circulation exact for every reconstruction. MassFluxRatioOptions::bound
 * acts on these edges too.
 *
 * Holds \f$\tilde h\f$ and \f$\tilde F\f$ by reference; \f$r\f$ is
 * recomputed when either changes. \f$r\f$ depends on \f$\tilde F\f$ only
 * through its signs (zero derivative away from \f$\tilde F_e = 0\f$);
 * mass_derivative() is its derivative in \f$\tilde h\f$.
 */
/// @brief The form a MassFluxRatio::node() scales: the flux (twisted 1-forms) or the gradient (straight 1-forms).
enum class MassFluxRatioPart {
    Flux,     ///< \f$r \odot \tilde G\f$, \f$\tilde G\f$ a twisted 1-form (the mass flux).
    Gradient, ///< \f$r \odot G\f$, \f$G\f$ a straight 1-form (the factor of the gradient term, pairing_adjoint()).
};

class MassFluxRatio final : public LinearOperator {
public:
    /**
     * @brief The ratio at the mass @p h (twisted 2-form) and the flux @p F (twisted 1-form).
     * @throws TypeError unless @p h and @p F are scalar twisted 2- and 1-forms
     *         of one two-dimensional structured grid; as TriskR::create() for
     *         PhiScheme::Metric; for a WENO order other than 3 and 5, and for
     *         Weno when the grid's stencil width is below 2 (order 3) or 3 (order 5); for invalid
     *         parameters of the bound and a stencil width below its own (EdgeBoundOptions).
     */
    [[nodiscard]] static std::shared_ptr<const MassFluxRatio> create(const Form& h, const Form& F,
                                                                     const MassFluxRatioOptions& options = {});

    /**
     * @brief \f$(\tilde h, \tilde F, G) \mapsto r(\tilde h, \tilde F) \odot G\f$ as a
     *        node of expression graphs, with the mass and the flux as inputs.
     *
     * Inputs 0, 1 and 2: twisted 2-forms (the mass), the twisted 1-forms
     * @p fluxes and the forms of @p part (twisted 1-forms for
     * MassFluxRatioPart::Flux, straight 1-forms for MassFluxRatioPart::Gradient),
     * which are also the range. Derivatives:
     * - in \f$G\f$: the ratio itself (or pairing_adjoint()), exact;
     * - in \f$\tilde h\f$: exact_mass_derivative(), exact (for
     *   DepthReconstruction::Weno the WENO weights differentiated);
     *   Linearization::Approximate freezes the WENO weights
     *   (mass_derivative()); none for DepthReconstruction::Centered without
     *   a bound, whose ratio is 1; with MassFluxRatioOptions::bound that of the
     *   active branch (DerivativeQuality::Piecewise);
     * - in \f$\tilde F\f$: zero, the derivative of the active branch
     *   (the ratio reads only the signs of \f$\tilde F\f$), dropped by
     *   Linearization::Approximate.
     *
     * Second derivatives in every pair of inputs: exact in \f$\tilde h\f$ and
     * \f$G\f$, zero in the pairs with \f$\tilde F\f$.
     * @throws TypeError as create().
     */
    [[nodiscard]] static NaryPtr node(const SpacePtr& fluxes, const MassFluxRatioOptions& options = {},
                                      MassFluxRatioPart part = MassFluxRatioPart::Flux);
    ~MassFluxRatio() override;

    /// @brief Twisted 1-forms.
    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    /// @brief Twisted 1-forms.
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    /// @brief The options it was built with.
    [[nodiscard]] const MassFluxRatioOptions& options() const noexcept;
    void apply(const Form& x, Form& y) const override;
    /// @brief The same diagonal map.
    void apply_transpose(const Form& y, Form& x) const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    /// @brief \f$\tilde G \mapsto r \odot \tilde G\f$ on straight 1-forms (the gradient factor).
    [[nodiscard]] OpPtr pairing_adjoint() const override;
    [[nodiscard]] bool is_diagonal() const noexcept override { return true; }
    /// @brief \f$r\f$ at the current \f$\tilde h, \tilde F\f$, written into @p r (twisted 1-form layout).
    void ratio(Form& r) const;
    /**
     * @brief \f$\delta \tilde h \mapsto (\partial_{\tilde h} r\, \delta \tilde h) \odot \tilde G\f$,
     *        twisted 2-forms to twisted 1-forms, with the upwind sides,
     *        WENO weights and blends of the bound frozen: exact for Centered
     *        (zero) and Upwind without a bound.
     *
     * With @p G a straight 1-form it is the derivative of the gradient
     * factor pairing_adjoint() applied to @p G, a map to straight 1-forms.
     * Holds @p G by reference.
     * @throws TypeError unless @p G is a twisted or a straight 1-form of the grid.
     */
    [[nodiscard]] OpPtr mass_derivative(const Form& G) const;
    /**
     * @brief \f$\delta \tilde h \mapsto (\partial_{\tilde h} r\, \delta \tilde h) \odot \tilde G\f$
     *        with the WENO weights differentiated (their nonlinear weights
     *        are smooth in \f$\tilde h\f$): the derivative of the ratio in the mass
     *        at fixed upwind sides, exact for every DepthReconstruction
     *        (mass_derivative() for Centered and Upwind). With a bound, of the
     *        active branch.
     *
     * @p G as for mass_derivative(). Holds @p G by reference.
     * @throws TypeError as mass_derivative().
     */
    [[nodiscard]] OpPtr exact_mass_derivative(const Form& G) const;
    /// @brief `mass-flux-ratio`.
    [[nodiscard]] std::string name() const override { return "mass-flux-ratio"; }
    /// @cond INTERNAL
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

protected:
    [[nodiscard]] PetscObjectState cache_key() const override;

private:
    MassFluxRatio(std::shared_ptr<const detail::MassFluxRatioNodes> nodes, const Form& h, const Form& F);
    std::shared_ptr<const detail::MassFluxRatioNodes> nodes_;
    std::shared_ptr<const detail::MassFluxRatioCache> cache_;
    const Form* h_;
    const Form* F_;
};

/**
 * @brief The TRiSK wall closure of GridMapping::twisted_on_primal():
 *        wall Bernoulli values and the wall circulation.
 *
 * With that mapping the primal wall edges carry no flux: \f$u = 0\f$ on
 * the half dual edges that cross the walls is an essential condition.
 * The tangential circulation \f$u_b\f$ along the walls lives on the
 * extended boundary dual edges, as the velocity's natural data
 * (Form::set_boundary_values()), and enters the vorticity \f$du\f$ of the
 * half and quarter dual cells. The closure (Eldred and Bauer's TRiSK with
 * walls through the mass points) is
 * - the wall Bernoulli values \f$B_w\f$ at the wall-edge midpoints (the
 *   natural data of \f$B\f$), the multipliers of the no-flux condition:
 *   \f$(Q \tilde F + dB)_e = 0\f$ on every wall-crossing edge;
 * - \f$\partial_t u_b = -d_\partial B_w\f$ (BoundaryExteriorDerivative of
 *   \f$B\f$'s boundary values), so \f$\sum u_b\f$ around each wall is constant.
 *
 * With \f$u_t = -Q \tilde F - dB\f$ (\f$B\f$ carrying \f$B_w\f$) and this
 * \f$u_b\f$ tendency, energy, total circulation and PV compatibility
 * (\f$d u_t = R\, \partial_t \tilde h\f$ on the half and quarter cells)
 * are exact.
 *
 * **Open boundaries.** On the open faces (create()) the half dual edges
 * that cross the walls carry a prognostic velocity and the primal wall
 * edges a flux \f$\tilde F_w\f$ (TriskW and TriskQ with the same faces).
 * There \f$B_w\f$ is boundary data, the port variable: prescribe it with
 * Form::set_boundary_values() or set_radiation_bernoulli() before
 * set_wall_bernoulli(), which keeps it. The tangential circulation gains the
 * PV flux of the open edges: each open edge sends
 * \f$-q_w F^{out}_w / 2\f$ into the vorticity of the dual cells of its two
 * ends (the \f$\pm 1/2\f$ rows of W on the extended boundary dual
 * edges), with \f$F^{out}_w\f$ the outward flux and \f$q_w\f$ the mean of
 * the inflow data at the two ends where the flux enters, of \f$\tilde q\f$
 * where it leaves. Then, exactly,
 * - mass: \f$\partial_t \sum \tilde h = -\sum_w F^{out}_w\f$;
 * - energy: \f$\partial_t E = -\sum_w B_w F^{out}_w\f$;
 * - total circulation: \f$\partial_t \sum du = -\sum_w q_w F^{out}_w\f$;
 * - PV compatibility on every dual cell (with \f$\tilde q \equiv 1\f$ and
 *   inflow data 1).
 *
 * The radiation condition (Flather type) of set_radiation_bernoulli(),
 * \f$B_w = g H + F^{out}_w / \lambda_w\f$ with
 * \f$\lambda_w = |w| \sqrt{g H} / g\f$, makes the available energy
 * \f$E - g H \sum \tilde h\f$ non-increasing:
 * \f$\partial_t (E - g H M) = -\sum_w (F^{out}_w)^2 / \lambda_w\f$.
 */
class TriskWallClosure final {
public:
    /**
     * @brief The closure for the straight 1-forms (velocities) of @p velocity.
     * @param star The Hodge star of the mass flux (MassFlux::star()), checked
     *        when given: zero wall-crossing velocities give zero wall flux
     *        only with a diagonal star.
     * @param open The open faces (BoundaryRegion::face() or
     *        BoundaryRegion::all()); the other walls are closed.
     * @throws TypeError unless @p velocity holds scalar straight 1-forms of a
     *         two-dimensional structured grid with GridMapping::twisted_on_primal()
     *         and at least one bounded axis, for a @p star that is not
     *         diagonal (its rows on the wall edges read interior velocities),
     *         and for open faces on a periodic axis or given by a label.
     */
    [[nodiscard]] static std::shared_ptr<const TriskWallClosure>
    create(SpacePtr velocity, const OpPtr& star = nullptr, std::vector<BoundaryRegion> open = {});
    ~TriskWallClosure();

    /// @brief Straight 1-forms (velocities).
    [[nodiscard]] const SpacePtr& velocity_space() const noexcept;
    /// @brief Straight 0-forms (the Bernoulli function \f$B\f$).
    [[nodiscard]] const SpacePtr& bernoulli_space() const noexcept;
    /// @brief The boundary space of the velocities, where \f$u_b\f$ and its tendency live.
    [[nodiscard]] const SpacePtr& wall_circulation_space() const noexcept;
    /// @brief The open faces.
    [[nodiscard]] const std::vector<BoundaryRegion>& open() const noexcept;
    /**
     * @brief Writes \f$B_w\f$ into the natural data of @p B so that
     *        \f$(Q\tilde F + dB)_e = 0\f$ on the closed wall-crossing edges;
     *        @p QF is \f$Q(\tilde q)\tilde F\f$ (straight 1-form). Replaces
     *        the boundary data of @p B on the closed walls and keeps it on
     *        the open edges (the data there).
     */
    void set_wall_bernoulli(const Form& QF, Form& B) const;
    /**
     * @brief Writes the radiation (Flather-type) Bernoulli values
     *        \f$B_w = g H + F^{out}_w / \lambda_w\f$, \f$\lambda_w = |w| \sqrt{g H} / g\f$,
     *        into the natural data of @p B on the open edges.
     *
     * @p F is the flux (twisted 1-form); @p gravity and @p depth are
     * \f$g\f$ and the external depth \f$H\f$ of the state at rest outside.
     * An outgoing long wave (\f$F^{out} = \sqrt{g H}\, \eta |w|\f$,
     * \f$B = g (H + \eta)\f$) leaves without reflection at normal
     * incidence, and the available energy cannot grow.
     * @throws TypeError for forms of other types and unless both are positive.
     */
    void set_radiation_bernoulli(const Form& F, Real gravity, Real depth, Form& B) const;
    /// @brief \f$\partial_t u_b = -d_\partial B_w\f$ from the natural data of @p B, written into @p ub_t.
    void wall_circulation_tendency(const Form& B, Form& ub_t) const;
    /// @brief As above, returning a new form of wall_circulation_space().
    [[nodiscard]] Form wall_circulation_tendency(const Form& B) const;
    /**
     * @brief \f$\partial_t u_b\f$ with open edges: \f$-d_\partial B_w\f$
     *        plus the PV flux of the open edges, written into @p ub_t.
     *
     * @p q is the potential vorticity (twisted 0-form), @p F the flux and
     * @p q_in a twisted 0-form whose values at the boundary vertices are the
     * inflow potential vorticity (the other values are not read). Without
     * open faces this is wall_circulation_tendency(B, ub_t).
     */
    void wall_circulation_tendency(const Form& B, const Form& q, const Form& F, const Form& q_in, Form& ub_t) const;
    /// @brief As above, returning a new form of wall_circulation_space().
    [[nodiscard]] Form wall_circulation_tendency(const Form& B, const Form& q, const Form& F, const Form& q_in) const;

    /**
     * @brief set_wall_bernoulli() as a graph node:
     *        \f$(Q\tilde F, B) \mapsto B\f$ with the wall values
     *        \f$B_w\f$ as its natural data.
     *
     * Inputs: \f$Q\tilde F\f$ (straight 1-form) and \f$B\f$ (straight
     * 0-form); the result is \f$B\f$ with \f$B_w = B_c - (Q\tilde F)_e / s_e\f$
     * on each closed wall (\f$c\f$ the cell inside, \f$e\f$ the
     * wall-crossing edge, \f$s_e\f$ the coefficient of \f$B_w\f$ in
     * \f$(dB)_e\f$), so \f$(Q\tilde F + dB)_e = 0\f$ there, and the data
     * of \f$B\f$ on the open walls. Linear in both inputs together, with
     * exact derivatives whose transposes carry the data parts.
     */
    [[nodiscard]] NaryPtr wall_bernoulli_node() const;
    /**
     * @brief set_radiation_bernoulli() as a graph node:
     *        \f$(\tilde F, B) \mapsto B\f$ with
     *        \f$B_w = g H + F^{out}_w / \lambda_w\f$ on the open walls.
     *
     * Inputs: the flux (twisted 1-form) and \f$B\f$ (straight 0-form),
     * whose other data are kept. Affine, with exact derivatives.
     * @throws TypeError unless @p gravity and @p depth are positive.
     */
    [[nodiscard]] NaryPtr radiation_bernoulli_node(Real gravity, Real depth) const;
    /**
     * @brief wall_circulation_tendency() as a graph node: the velocity
     *        tendency with \f$\partial_t u_b\f$ as its natural data.
     *
     * Inputs: the velocity tendency \f$u_t\f$ (straight 1-form, usually
     * \f$-(Q\tilde F + dB)\f$, whose owned values the result keeps and
     * whose natural data it replaces) and \f$B\f$ (straight 0-form, whose
     * wall values it reads); with open faces also \f$\tilde q\f$,
     * \f$\tilde F\f$ and \f$\tilde q_{in}\f$ (twisted 0-form, twisted
     * 1-form, twisted 0-form), for the PV flux of the open edges. Exact
     * derivatives in \f$u_t\f$, \f$B\f$, \f$\tilde q\f$ and
     * \f$\tilde q_{in}\f$; in \f$\tilde F\f$ the derivative of the
     * active branch (the upwind side is picked by the sign of the flux).
     */
    [[nodiscard]] NaryPtr circulation_tendency_node() const;

private:
    explicit TriskWallClosure(std::shared_ptr<const detail::TriskWallClosureCore> core);
    std::shared_ptr<const detail::TriskWallClosureCore> core_;
};

/**
 * @brief Open boundaries of the TRiSK shallow water equations with
 *        GridMapping::straight_on_primal(): the boundary flux slots, the
 *        boundary Bernoulli value, the inflow potential vorticity and the
 *        radiation condition.
 *
 * With this mapping the depth \f$\tilde h\f$ lives on the dual cells of
 * the primal vertices and the flux \f$\tilde F\f$ on the dual edges; the
 * velocities on the primal wall edges are dynamic. A half (or quarter) dual
 * cell of a boundary vertex \f$v\f$ on an open face \f$f\f$ exchanges mass
 * through its extended boundary dual edge in \f$f\f$, the *slot*
 * \f$(v, f)\f$: the natural data of \f$\tilde F\f$
 * (Form::set_boundary_values() or set_radiation_flux()), one value per
 * slot, two at a vertex on two open faces. The twisted exterior derivative
 * reads them, so \f$\tilde h_t = -d \tilde F\f$ needs nothing more, and
 * TriskW and TriskQ with the same open faces (TriskW::create(),
 * TriskQOptions::open) read them through the slot columns
 * \f[ W_{e, (v, f)} = D_T[v, (v, f)]\; R_{c(e), v} / D_S[c(e), e] \f]
 * on the wall edges \f$e\f$ of \f$f\f$ at \f$v\f$ (\f$c(e)\f$ the cell next
 * to \f$e\f$): the unique local weights that keep PV compatibility,
 * \f$d_S W \tilde F = R\, d_T \tilde F\f$ with the slot fluxes. At a
 * corner of the box the cell \f$c(e)\f$ has two wall edges at \f$v\f$, one
 * of them in the other face, and each takes half of that weight:
 * compatibility fixes only their sum, and with equal shares W of a uniform
 * flow through \f$f\f$ is exact on both. The interior weights do not
 * change. These columns act on natural data, so
 * they are part of the action (an affine lift) and not of assembled
 * matrices. In Q the slot column of row \f$e\f$ takes the boundary data of
 * \f$\tilde q\f$ at the midpoint of \f$e\f$ as its coefficient
 * \f$q_e\f$ (at a corner both rows that of the edge in \f$f\f$), which set_open_pv() writes (inflow data where the flux enters,
 * the potential vorticity of the cell next to \f$e\f$ where it leaves).
 *
 * With the outward slot fluxes \f$F_b\f$ and
 * \f$B^*_b = B_v + \sum_e s_e (R_{c(e), v} / D_S[c(e), e])\, q_e \tilde F_e\f$
 * (\f$s_e\f$ the sign of the topological pairing on \f$e\f$, the weights
 * \f$R\f$ here and below shared at corners as in W), exactly,
 * - mass: \f$\partial_t \sum \tilde h = -\sum_b F_b\f$ (outward_flux());
 * - energy: \f$\partial_t E = -\sum_b B^*_b F_b\f$ (energy_flux());
 * - total circulation (QWallRule::LoopMean):
 *   \f$\partial_t \sum d u = -\sum_b \bar q_b F_b\f$ with
 *   \f$\bar q_b = \sum_e R_{c(e), v}\, q_e\f$ (pv_flux());
 * - PV compatibility on every primal cell (with \f$\tilde q \equiv 1\f$ and
 *   boundary data 1).
 *
 * The radiation condition (Flather type) of set_radiation_flux(),
 * \f$F_b = \lambda_b (B^*_b - g H)\f$ with
 * \f$\lambda_b = |b| \sqrt{g H} / g\f$ (\f$|b|\f$ the length of the slot,
 * half the wall edges at \f$v\f$ in \f$f\f$), makes the available energy
 * \f$E - g H \sum \tilde h\f$ non-increasing:
 * \f$\partial_t (E - g H M) = -\sum_b F_b^2 / \lambda_b\f$.
 * \f$B^*\f$ reads the boundary data of \f$\tilde q\f$ and set_open_pv()
 * reads the sign of the slot fluxes, so a time step sets the data of
 * \f$\tilde q\f$ from a predicted flux (for example the flux of the
 * previous stage, or set_radiation_flux() with outflow data first); any
 * data keep the balance laws exact. With GridMapping::twisted_on_primal()
 * use TriskWallClosure instead.
 */
class TriskOpenBoundary final {
public:
    /**
     * @brief The open faces of the fluxes (twisted 1-forms) of @p fluxes.
     * @param open The open faces (BoundaryRegion::face() or
     *        BoundaryRegion::all()).
     * @param weights The weights of the R that W and Q use.
     * @throws TypeError unless @p fluxes holds scalar twisted 1-forms of a
     *         two-dimensional structured grid with
     *         GridMapping::straight_on_primal(), and for open faces on a
     *         periodic axis or given by a label.
     */
    [[nodiscard]] static std::shared_ptr<const TriskOpenBoundary>
    create(SpacePtr fluxes, std::vector<BoundaryRegion> open, TriskWeights weights = TriskWeights::Metric);
    ~TriskOpenBoundary();

    /// @brief Twisted 1-forms (fluxes).
    [[nodiscard]] const SpacePtr& flux_space() const noexcept;
    /// @brief Twisted 0-forms (potential vorticity).
    [[nodiscard]] const SpacePtr& pv_space() const noexcept;
    /// @brief Straight 0-forms (the Bernoulli function).
    [[nodiscard]] const SpacePtr& bernoulli_space() const noexcept;
    /// @brief The open faces.
    [[nodiscard]] const std::vector<BoundaryRegion>& open() const noexcept;
    /**
     * @brief Writes the boundary data of @p q on the open wall edges: the
     *        boundary data of @p q_in where the flux enters, the value of
     *        the cell next to the edge where it leaves.
     *
     * The direction is the sign of the sum of the outward slot fluxes of
     * @p F (its natural data) at the two ends of the edge. The data on the
     * closed walls are kept.
     * @throws TypeError for forms of other types.
     */
    void set_open_pv(const Form& F, const Form& q_in, Form& q) const;
    /**
     * @brief Writes the radiation (Flather-type) slot fluxes
     *        \f$F_b = \lambda_b (B^*_b - g H)\f$ into the natural data of
     *        @p F, from its owned values, the Bernoulli function @p B and
     *        the boundary data of @p q.
     *
     * An outgoing long wave (\f$F_b = |b| \sqrt{g H}\, \eta\f$,
     * \f$B = g (H + \eta)\f$) leaves without reflection at normal
     * incidence, and the available energy cannot grow.
     * @throws TypeError for forms of other types and unless @p gravity and
     *         @p depth are positive.
     */
    void set_radiation_flux(const Form& B, const Form& q, Real gravity, Real depth, Form& F) const;
    /**
     * @brief set_open_pv() as a graph node: \f$(\tilde F, \tilde q_{in},
     *        \tilde q) \mapsto \tilde q\f$ with the boundary data of the
     *        open wall edges.
     *
     * Inputs: the flux (twisted 1-form, whose slot data pick the side),
     * the inflow potential vorticity and \f$\tilde q\f$ (twisted
     * 0-forms). Exact derivatives in \f$\tilde q_{in}\f$ and
     * \f$\tilde q\f$; in \f$\tilde F\f$ the derivative of the active
     * branch (zero).
     */
    [[nodiscard]] NaryPtr open_pv_node() const;
    /**
     * @brief set_radiation_flux() as a graph node: \f$(B, \tilde q,
     *        \tilde F) \mapsto \tilde F\f$ with the slot fluxes
     *        \f$F_b = \lambda_b (B^*_b - g H)\f$ as its natural data.
     *
     * Inputs: \f$B\f$ (straight 0-form), \f$\tilde q\f$ (twisted
     * 0-form, whose boundary data \f$B^*\f$ reads) and \f$\tilde F\f$
     * (twisted 1-form). Exact first and second derivatives.
     * @throws TypeError unless @p gravity and @p depth are positive.
     */
    [[nodiscard]] NaryPtr radiation_flux_node(Real gravity, Real depth) const;
    /**
     * @brief A flux with the slot fluxes of the open faces, a graph node:
     *        \f$(\tilde F, \tilde F_1, \tilde F_2, \ldots) \mapsto \tilde F\f$
     *        with one flux \f$\tilde F_k\f$ per open face, in the order of
     *        their axes and on each axis low before high.
     *
     * The slot of a boundary vertex in the k-th open face takes all of what
     * the natural data of \f$\tilde F_k\f$ carry out of the cell of that
     * vertex. Boundary forms need this at the corners of the box
     * (FormSpace::boundary_space()): there one boundary cell bends around
     * the corner, so with_boundary_values() spreads its value over the
     * slots of both faces, a closed wall included. The mass balance does
     * not see that, but W and Q do. The result has the owned values of
     * \f$\tilde F\f$ and no other natural data. Linear.
     */
    [[nodiscard]] NaryPtr slot_flux_node() const;
    /// @brief \f$\sum_b F_b\f$, the outward slot fluxes of @p F (collective).
    [[nodiscard]] Real outward_flux(const Form& F) const;
    /// @brief \f$\sum_b B^*_b F_b\f$ (collective).
    [[nodiscard]] Real energy_flux(const Form& B, const Form& q, const Form& F) const;
    /// @brief \f$\sum_b \bar q_b F_b\f$ (collective).
    [[nodiscard]] Real pv_flux(const Form& q, const Form& F) const;

private:
    explicit TriskOpenBoundary(std::shared_ptr<const detail::TriskOpenBoundaryCore> core);
    std::shared_ptr<const detail::TriskOpenBoundaryCore> core_;
};

/**
 * @brief The measures \f$|\tilde c|\f$ of the twisted 2-cells, one value
 *        per cell in the layout of the twisted 2-forms of @p space.
 *
 * The measures that MassFlux, MassFluxRatio and the kinetic energy divide
 * by (\f$h_e = \mathrm{Phi}^T(\tilde h / |\tilde c|)\f$), read from the
 * geometry (also on non-orthogonal maps, and with the half and quarter
 * cells at walls). Use them for the depth \f$\tilde h / |\tilde c|\f$ in
 * the energy and the Bernoulli function of the shallow water equations, so
 * that MassFlux is exactly the derivative of the energy.
 * @throws TypeError unless @p space holds scalar twisted 2-forms on a
 *         two-dimensional structured grid.
 */
[[nodiscard]] Form trisk_cell_measures(const SpacePtr& space);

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
