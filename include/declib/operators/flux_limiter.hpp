#pragma once
/**
 * @file
 * @brief Bounds for densities that move by face fluxes inside a time step:
 *        face values of cell values, their extrema over the neighbours,
 *        FluxLimiter, which also takes sources in the cells into the same
 *        budget, DonorCellFlux, the low-order flux of long steps, and
 *        LimitedFlux, which blends two fluxes with the limiter.
 *
 * A density \f$a\f$ carried with the mass \f$h\f$ by one mass flux \f$F\f$
 * (integrated over the step),
 * \f$h_1 = h_0 - \tilde d F\f$, \f$a_1 = a_0 - \tilde d (\sigma F)\f$, keeps
 * \f$c_{\min} h_1 \le a_1 \le c_{\max} h_1\f$ with the face ratio
 * \f$\sigma = c_{up} + \theta (\sigma^H - c_{up})\f$ when
 * - \f$c_{up}\f$ is the ratio \f$c_0 = a_0 / h_0\f$ of the donor cell (FaceValue,
 *   FaceReconstruction::Upwind),
 * - FluxLimiter::outflow() of \f$F\f$ is at most \f$h_0\f$, and
 * - \f$\theta\f$ is FluxLimiter::factors() of the flux
 *   \f$(\sigma^H - c_{up}) F\f$, for the state \f$a_0 - \tilde d (c_{up} F)\f$
 *   and the bounds \f$c_{\min} h_1, c_{\max} h_1\f$, any numbers or fields
 *   that enclose \f$c_0\f$ of the cell and its face neighbours
 *   (NeighbourExtremum).
 *
 * In a bracket where \f$\sigma\f$ also multiplies the gradient of the
 * density's potential the limited step conserves energy as the unlimited one does.
 */

#include <array>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "declib/forms/global_space.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/composed_functional.hpp"
#include "declib/operators/interior_product.hpp"
#include "declib/operators/stencil.hpp"

namespace declib {

/// @brief How FaceValue reconstructs the value of a face from the cells beside it.
enum class FaceReconstruction {
    /// The mean of the two cells.
    Centered,
    /// The cell the flux comes from (first order).
    Upwind,
    /// WENO (order 3 or 5) of the values along the line of cells across the
    /// face, biased to the side the flux comes from, with the cells'
    /// volumes as their widths (as QEdgeReconstruction::Weno).
    Weno,
    /// TENO of order 5 along that line (Fu, Hu and Adams, J. Comput. Phys. 305, 2016): the candidates of WENO5, each
    /// with its linear weight or left out.
    Teno,
    /// The upwind cell with a limited slope (FaceValueOptions::slope_limiter) along that line: second order, and no face
    /// value beyond those of the cells beside the face.
    Limited
};

/// @brief Options of FaceValue.
struct FaceValueOptions {
    /// The reconstruction.
    FaceReconstruction reconstruction = FaceReconstruction::Upwind;
    /// The WENO order, 3 or 5.
    int weno_order = 5;
    /// The \f$\epsilon\f$ of the WENO smoothness weights, against squared differences of the cell values.
    Real weno_epsilon = 1e-6;
    /// The WENO weights, WenoWeights::JiangShu or WenoWeights::Z.
    WenoWeights weno_weights = WenoWeights::JiangShu;
    /// The \f$\epsilon\f$ of TENO, which only keeps its quotients finite.
    Real teno_epsilon = 1e-40;
    /// The cutoff \f$C_T\f$ of TENO, in \f$(0, 1)\f$.
    Real teno_cutoff = 1e-5;
    /// Its kind: TenoCutoff::Smooth has a derivative of the weights, with a larger teno_epsilon where cells are constant.
    TenoCutoff teno_cutoff_kind = TenoCutoff::Sharp;
    /// The steepness of TenoCutoff::Smooth.
    Real teno_steepness = 4;
    /// The limiter of FaceReconstruction::Limited.
    SlopeLimiter slope_limiter = SlopeLimiter::MonotonizedCentral;
    /// Takes what flows in through a wall from the exterior values of a density and its carrier, two more inputs of the operator.
    bool inflow = false;
};

/**
 * @brief \f$(c, F) \mapsto \hat c\f$: the values of cells reconstructed at
 *        the faces between them, on the side the flux \f$F\f$ comes from.
 *
 * Input 0 holds one value per cell in the layout of the densities (scalar
 * twisted \f$n\f$-forms), taken as they are: pass the ratio
 * \f$a / h\f$ of two densities or a density over the cell volumes. Input 1 and the
 * range are twisted \f$(n-1)\f$-forms, one value per face; only the signs of
 * \f$F\f$ are read. The flux comes from the cell whose incidence with the
 * face is \f$+1\f$ when \f$F \ge 0\f$, the one that loses in
 * \f$a_t = -\tilde d F\f$ (as for MassFluxRatio). In one, two or three
 * dimensions on structured grids, with either grid mapping.
 *
 * Walls: a WENO or TENO stencil that runs out of cells falls back to WENO
 * of order 3 and then to the mean of the two cells, a limited slope to the
 * upwind cell. The half and quarter cells that a wall cuts from a dual grid
 * count with their own widths. A face in a wall has one cell and takes its
 * value, unless FaceValueOptions::inflow is set: inputs 2 and 3 are then the
 * density \f$a\f$ and its carrier \f$h\f$ (the volumes of the cells for a
 * concentration), and where \f$F\f$ enters the domain the face takes
 * the ratio of their exterior values (Form::set_exterior_values()). Where
 * \f$a\f$ has none or that of \f$h\f$ is not positive the value is that of the cell. The
 * walls of a dual grid cut its cells and are no faces: what
 * enters there is in WallFlux.
 *
 * A StencilOperator, so it is a node of expression graphs and compiles with
 * them. Derivatives are zero in \f$F\f$ (the active branch) and exact in \f$c\f$, those of the active branch for TENO
 * and limited slopes (Linearization::Piecewise).
 */
class FaceValue final {
public:
    FaceValue() = delete;
    /**
     * @brief The operator for the cells of @p density.
     * @throws TypeError unless @p density holds scalar twisted \f$n\f$-forms
     *         of a structured grid; for a WENO order other than 3 and 5, an
     *         epsilon that is not positive, a cutoff of TENO outside \f$(0, 1)\f$, or a grid whose stencil
     *         width is below 2 (order 3, limited slopes) or 3 (order 5).
     */
    [[nodiscard]] static std::shared_ptr<const StencilOperator> create(const SpacePtr& density, const FaceValueOptions& options = {});
};

/// @brief Which extremum NeighbourExtremum takes.
enum class Extremum {
    Minimum, ///< The smallest value.
    Maximum  ///< The largest value.
};

/**
 * @brief \f$c \mapsto \min\f$ or \f$\max\f$ of \f$c\f$ over a cell and the
 *        cells that share a face with it.
 *
 * Input and range are cell values in the layout of the densities, as for
 * FaceValue. With `inflow` three more inputs, a flux \f$F\f$ and the density and the carrier of FaceValueOptions::inflow:
 * the ratio of their exterior values counts for a cell where \f$F\f$ brings it in through a wall.
 * A StencilOperator with the derivative of the active branch.
 */
class NeighbourExtremum final {
public:
    NeighbourExtremum() = delete;
    /// @brief The operator for the cells of @p density. @throws TypeError as FaceValue::create().
    [[nodiscard]] static std::shared_ptr<const StencilOperator> create(const SpacePtr& density, Extremum which, bool inflow = false);
};

/// @brief What the cells give away and take in during a step besides the fluxes through their faces, for FluxLimiter::limit().
struct CellExchange {
    /// What each cell loses, a density that is not negative: the cloud that evaporates. Empty for nothing.
    Expr losses;
    /// What each cell gains, a density that is not negative. Empty for nothing.
    Expr gains;
};

/// @brief The result of FluxLimiter::limit(): what may move, and the factors that make it so.
struct LimitedExchange {
    Expr flux;         ///< The limited fluxes \f$\theta \odot A\f$.
    Expr losses;       ///< The limited losses \f$R^- \odot L\f$; empty without CellExchange::losses.
    Expr gains;        ///< The limited gains \f$R^+ \odot G\f$; empty without CellExchange::gains.
    Expr theta;        ///< \f$\theta\f$: one number per face, without a sign, in the layout of the fluxes.
    Expr loss_factors; ///< \f$R^-\f$: one number per cell, 1 without a lower bound.
    Expr gain_factors; ///< \f$R^+\f$: one number per cell, 1 without an upper bound.
};

/// @brief A limited flux and what is left of the fluxes through the walls of cut cells.
struct LimitedFluxes {
    /// The flux through the faces.
    Expr flux;
    /// The sum of the fluxes out of each cell through its walls, a density; empty without WallFluxes.
    Expr walls;
};

/**
 * @brief The multidimensional flux limiter of Zalesak (J. Comput. Phys. 31,
 *        1979): factors for face fluxes that keep a density between two
 *        bounds.
 *
 * For a density \f$a\f$ within \f$[l, u]\f$ and face fluxes \f$A\f$ (twisted
 * \f$(n-1)\f$-forms), factors() gives one \f$\theta \in [0, 1]\f$ per face with
 * \f[ l \le a - \tilde d (\theta \odot A) \le u . \f]
 * What a cell can lose at most, \f$P^- = \sum\f$ of the fluxes of \f$A\f$ that leave it,
 * is scaled by \f$R^- = \min(1, (a - l) / P^-)\f$, what it can gain,
 * \f$P^+\f$, by \f$R^+ = \min(1, (u - a) / P^+)\f$, and a face takes the
 * smaller of \f$R^-\f$ of the cell that loses its flux and \f$R^+\f$ of the
 * one that gains it. Any smaller factors keep the bounds as well.
 */
class FluxLimiter final {
public:
    /// @brief The limiter for the densities of @p density. @throws TypeError as FaceValue::create().
    [[nodiscard]] static std::shared_ptr<const FluxLimiter> create(const SpacePtr& density);
    ~FluxLimiter();

    /// @brief The densities, scalar twisted \f$n\f$-forms.
    [[nodiscard]] const SpacePtr& densities() const noexcept { return density_; }
    /// @brief The fluxes, scalar twisted \f$(n-1)\f$-forms.
    [[nodiscard]] const SpacePtr& fluxes() const noexcept { return flux_; }

    /**
     * @brief The factors of the fluxes @p A.
     *
     * @param state The density without the fluxes, within the bounds; a cell outside a bound
     *        gets no flux that would move it further out.
     * @param lower The lower bound (a density), or null for none.
     * @param upper The upper bound, or null for none.
     * @param A The fluxes.
     * @param theta On input the largest factors allowed (fill it with 1 for none), on output the
     *        factors (a twisted \f$(n-1)\f$-form that holds one number per face, without a sign).
     * @throws TypeError for forms of other spaces.
     */
    void factors(const Form& state, const Form* lower, const Form* upper, const Form& A, Form& theta) const;

    /**
     * @brief The factors as a node of an expression graph, differentiable in every input.
     *
     * The arguments as for the form version; @p lower, @p upper and @p largest may be empty
     * handles (no bound, and 1). The derivatives are those of the active branch
     * (Linearization::Piecewise).
     * @throws TypeError for forms of other spaces.
     */
    [[nodiscard]] Expr factors(const Expr& state, const Expr& lower, const Expr& upper, const Expr& A,
                               const Expr& largest = {}) const;

    /**
     * @brief Fluxes and cell sources that share what each cell can lose and gain, as nodes of an expression graph.
     *
     * With the losses \f$L \ge 0\f$ and the gains \f$G \ge 0\f$ of @p exchange, all for the whole step,
     * \f[ l \le a - \tilde d (\theta \odot A) - R^- \odot L + R^+ \odot G \le u , \f]
     * where \f$R^- = \min(1, (a - l) / (P^- + L))\f$ and \f$R^+ = \min(1, (u - a) / (P^+ + G))\f$ count the source of
     * a cell with the fluxes through its faces, and \f$\theta\f$ follows from them as in factors(). So a loss and
     * the fluxes out of a cell are cut by the same share where they ask for more than there is, whatever
     * the step size. A source that turns one density into another is limited once, by the loss of the density it
     * takes from: add the limited loss to the other density.
     *
     * Without a lower bound nothing limits a loss, without an upper one nothing limits a gain.
     * The derivatives, of first and second order, are those of the active branch (Linearization::Piecewise); those of the
     * limited amounts stay of the size of the number of faces in cells that are all but empty, because no share of them is
     * above 1; those of the factors grow like one over the content. Linearization::Approximate holds
     * \f$\theta\f$, \f$R^-\f$ and \f$R^+\f$ fixed.
     * The arguments are those of factors(); the time step enters as a ScalarExpr that multiplies @p A and the sources.
     * @throws TypeError for forms of other spaces.
     */
    [[nodiscard]] LimitedExchange limit(const Expr& state, const Expr& lower, const Expr& upper, const Expr& A,
                                        const CellExchange& exchange, const Expr& largest = {}) const;

    /**
     * @brief The factors of the fluxes @p A and of fluxes through walls that are no faces.
     * @param walls What the walls of each cell let out (WallFlux), a density; negative for what enters.
     * @return The factors of @p A, and one factor per cell for @p walls.
     * @throws TypeError for forms of other spaces.
     */
    [[nodiscard]] LimitedFluxes factors(const Expr& state, const Expr& lower, const Expr& upper, const Expr& A,
                                        const Expr& walls, const Expr& largest) const;

    /**
     * @brief The sum of the fluxes of @p F that leave each cell, a density.
     *
     * With \f$F\f$ the mass flux integrated over a step and \f$h_0\f$ the mass, the step
     * moves no more than a cell holds where the outflow is at most \f$h_0\f$.
     * @throws TypeError for forms of other spaces.
     */
    void outflow(const Form& F, Form& out) const;

private:
    explicit FluxLimiter(SpacePtr density);
    SpacePtr density_, flux_;
    std::shared_ptr<const StencilOperator> loss_, gain_, theta_, outflow_;
    std::shared_ptr<const StencilOperator> open_loss_, open_gain_, wall_theta_; // with fluxes through walls, or sources
    std::shared_ptr<Form> unit_;             // the ratio of a bound that is not there
    std::shared_ptr<Form> whole_;            // the largest factors where none are given
    std::unique_ptr<Form> minus_, plus_, cap_; // scratch: R^-, R^+ and the largest factors
};

/// @brief Options of LimitedFlux: the bounds of the values \f$\alpha_c / |c|\f$.
struct LimitedFluxOptions {
    /**
     * @brief How the bounds of a cell follow from the values before the step.
     *
     * The rules of RatioBounds, over the cells of @ref neighbourhood. RatioBounds::Relaxed and
     * RatioBounds::SmoothExtrema widen the bounds by second differences along the axes; a cell
     * takes the largest widening of its axes.
     */
    RatioBounds bounds = RatioBounds::Local;
    /// The cells that bound a cell: RatioNeighbourhood::Star or RatioNeighbourhood::Block.
    RatioNeighbourhood neighbourhood = RatioNeighbourhood::Star;
    /// The factor \f$r\f$ of the widening of RatioBounds::Relaxed and RatioBounds::SmoothExtrema.
    Real relaxation = 0.5;
    /// The lower bound of all values, which also cuts the local bounds; infinite for none.
    Real lower = -std::numeric_limits<Real>::infinity();
    /// The upper bound of all values.
    Real upper = std::numeric_limits<Real>::infinity();
    /**
     * @brief Whether the range of a cell also covers the values of the low-order update there and in
     *        its neighbours, as in Zalesak's paper.
     *
     * The bounds then hold whatever the flow does, and are wider: a value may leave the range
     * before the step as far as the low-order update does. Not for RatioBounds::Global.
     */
    bool low_order_range = false;
    /**
     * @brief How often the limiter runs: each further pass limits what the ones before took away, from
     *        the state that they reached (Schär and Smolarkiewicz, 1996).
     *
     * The bounds hold after every pass. The first keeps enough room for the worst case that a cell's
     * incoming fluxes pass whole and its outgoing ones not at all; the second hands out what is left.
     */
    int passes = 1;
    /**
     * @brief Whether to drop the corrections \f$F^H - F^L\f$ that flatten the low-order update, Zalesak's
     *        equation (14): those down its gradient between two cells where one of the next cells on the
     *        line has a gradient the other way round to the correction too.
     */
    bool prelimit = false;
};

/**
 * @brief What LimitedFlux measures a density by, in an expression graph: a carrier \f$\mu\f$ that
 *        its flux \f$G\f$ moves in the same step, \f$\mu_1 = \mu - \Delta t\, d G\f$.
 *
 * Without a flux the volumes of the cells, which do not change.
 */
struct FluxCarrier {
    /// The flux of the carrier: the mass flux, or the volume flux of the velocity.
    Expr flux;
    /// The carrier before the step, a density such as the mass; empty for the volume \f$|c|\f$.
    Expr density;
};

/**
 * @brief What passes through the walls of the cells that they cut, in an expression graph: the fluxes of WallFlux.
 *
 * On dual cells a wall is no face of the fluxes. Each form is a density that holds, in the cells beside a wall across one
 * axis, what leaves them there; what enters counts negative. With no axes the walls let nothing pass.
 */
struct WallFluxes {
    /// The bounded axes (WallFlux::axes()), one entry of @ref high and @ref carrier each.
    std::vector<int> axes;
    /// The high-order fluxes of the density.
    std::vector<Expr> high;
    /// The fluxes of the carrier: WallFlux::volume() for the volume.
    std::vector<Expr> carrier;
    /// The density beside the walls that the carrier enters through, WallFlux::entering(): one for each axis and, with
    /// more than one, a last one for all.
    std::vector<Expr> entering;
    /// The carrier there, WallFlux::entering() of its density or WallFlux::entering_volume().
    std::vector<Expr> entering_carrier;
};

/**
 * @brief A state that LimitedFlux takes away from the density before it looks for bounds, in an expression graph: a
 *        density \f$\bar\alpha\f$ and the flux \f$\bar F\f$ that moves it in the same step.
 *
 * Such as a stratified or balanced state and its flux with an extrusion that has it as ReferenceState::form. The limited
 * flux keeps the deviation \f$\alpha - \bar\alpha\f$ in its local range and passes \f$\bar F\f$ whole.
 */
struct FluxReference {
    /// The reference state, with its exterior values where the density has any.
    Expr density;
    /// Its flux.
    Expr flux;
    /// What it passes through the walls of the cells that they cut, WallFlux::reference(); none where the density
    /// goes without WallFluxes.
    WallFluxes walls{};
};

/// @brief Options of RatioLimitedFlux: the bounds of the ratios \f$\alpha_c / \mu_c\f$.
struct RatioLimitedFluxOptions {
    /// How the bounds of a cell follow from the ratios around it.
    RatioBounds bounds = RatioBounds::Local;
    /// The cells that bound a cell; RatioNeighbourhood::Axis takes those along the axis that the face crosses.
    RatioNeighbourhood neighbourhood = RatioNeighbourhood::Star;
    /// The width \f$c\f$ of the interval that a cell's own range allows to what leaves it (ExtrusionOptions::ratio_band).
    Real band = 1;
    /// The factor of the widening of RatioBounds::Relaxed and RatioBounds::SmoothExtrema.
    Real relaxation = 0.5;
    /// The lower bound of all ratios, which also cuts the local bounds; infinite for none.
    Real lower = -std::numeric_limits<Real>::infinity();
    /// The upper bound of all ratios.
    Real upper = std::numeric_limits<Real>::infinity();
};

/**
 * @brief \f$(\alpha, F, G, \mu) \mapsto \hat F\f$: a flux whose ratio to the flux of a carrier is clipped into the
 *        range of the ratios around the face, with no time step.
 *
 * For a density \f$\alpha\f$ and its carrier \f$\mu\f$ (scalar twisted \f$n\f$-forms) and their fluxes \f$F\f$ and
 * \f$G\f$ (twisted \f$(n-1)\f$-forms), with \f$\sigma = \alpha / \mu\f$, \f$u\f$ the cell that \f$G\f$ leaves and
 * \f$d\f$ the one that it enters,
 * \f[ \hat F = G\, \mathrm{clip}(F / G; l, h), \qquad
 *    l = \max(m_d, \sigma_u - c (M_u - \sigma_u)), \quad h = \min(M_d, \sigma_u + c (\sigma_u - m_u)), \f]
 * where \f$[m, M]\f$ is the range of \f$\sigma\f$ over a cell and its neighbours, the exterior value beyond a wall among them
 * where \f$G\f$ enters through it. These are the bounds of the
 * extrusion with a MixingRatio, for any two fluxes: a step that moves both densities keeps
 * \f$\sigma\f$ of a cell within the ranges of its axes while \f$(1 + c)\f$ times what leaves the cell of the carrier is no more
 * than it holds. Without a positive carrier upwind nothing passes. LimitedFlux allows twice that step, but has to
 * know it. With the extrusion's own fluxes at velocity order 2 the result is the extrusion with the MixingRatio; at higher
 * orders that one limits the face value and the product's correction one after the other, and this class their sum.
 *
 * **Cells cut by walls.** With WallFluxes the fluxes through the walls are clipped in the same way: what leaves by the
 * range of the cell, what enters by that range too, which then covers the ratio of the exterior
 * values. The ratio of a cut cell is its content over the carrier it holds, so the bounds hold there as elsewhere.
 *
 * A graph of stencil statements, differentiable in every input (Linearization::Piecewise).
 */
class RatioLimitedFlux final {
public:
    /**
     * @brief The operator for the densities of @p density.
     * @throws TypeError as FaceValue::create(); for a lower bound that is not below the upper one,
     *         RatioBounds::Global without a finite bound, a negative band or relaxation, and
     *         RatioBounds::Relaxed or RatioBounds::SmoothExtrema on a grid whose stencil width is below 2.
     */
    [[nodiscard]] static std::shared_ptr<const RatioLimitedFlux> create(const SpacePtr& density,
                                                                        const RatioLimitedFluxOptions& options = {});

    /// @brief The densities, scalar twisted \f$n\f$-forms.
    [[nodiscard]] const SpacePtr& densities() const noexcept { return density_; }
    /// @brief The fluxes, scalar twisted \f$(n-1)\f$-forms.
    [[nodiscard]] const SpacePtr& fluxes() const noexcept { return flux_; }
    /// @brief The options.
    [[nodiscard]] const RatioLimitedFluxOptions& options() const noexcept { return options_; }

    /**
     * @brief The limited flux as a node of an expression graph.
     * @param alpha   The density.
     * @param high    Its flux.
     * @param carrier The flux of the carrier, and the carrier (empty for the volume \f$|c|\f$).
     * @throws TypeError for forms of other spaces, and for a carrier without a flux.
     */
    [[nodiscard]] Expr operator()(const Expr& alpha, const Expr& high, const FluxCarrier& carrier) const;
    /// @brief The limited fluxes through the faces and through @p walls.
    [[nodiscard]] LimitedFluxes operator()(const Expr& alpha, const Expr& high, const FluxCarrier& carrier,
                                           const WallFluxes& walls) const;

private:
    RatioLimitedFlux(SpacePtr density, const RatioLimitedFluxOptions& options);

    SpacePtr density_, flux_;
    RatioLimitedFluxOptions options_;
    std::shared_ptr<const Form> volume_, one_;
    bool outside_ = false; // whole cells beside walls, whose exterior values the ranges cover where they enter
    // By axis (RatioNeighbourhood::Axis) or one for all, empty with RatioBounds::Global: the bounds as ratios, without
    // and with what enters through walls.
    std::array<std::vector<std::shared_ptr<const StencilOperator>>, 2> lower_, upper_;
    std::shared_ptr<const StencilOperator> clip_;
};

/// @brief The carriers of LimitedFlux::flux_operator().
enum class FluxCarrierKind {
    None,   ///< The volumes of the cells at rest: no FluxCarrier.
    Volume, ///< The volume moved by its flux: FluxCarrier::flux.
    Density ///< A density moved by its flux: FluxCarrier::flux and FluxCarrier::density.
};

/**
 * @brief The donor-cell flux of a density \f$\alpha\f$ that a carrier \f$\mu\f$ moves, over a step of a fixed number
 *        \f$m\f$ of substeps.
 *
 * With the carrier's flux \f$G\f$ and \f$\sigma = \alpha / \mu\f$ the substeps are
 * \f[ \alpha_{k+1} = \alpha_k - \tfrac{\Delta t}{m}\, d (\hat\sigma_k \odot G), \qquad
 *      \mu_{k+1} = \mu_k - \tfrac{\Delta t}{m}\, d G , \f]
 * \f$\hat\sigma_k\f$ the ratio of the cell that \f$G\f$ leaves (FaceValue), or of the exterior values of \f$\alpha\f$ and
 * \f$\mu\f$ where \f$G\f$ enters through a wall and \f$\alpha\f$ has any. The operator returns
 * \f$F^L = \hat\sigma \odot G\f$ with the mean \f$\hat\sigma\f$ of the \f$\hat\sigma_k\f$, so one step
 * \f$\alpha - \Delta t\, d F^L\f$ is all of them. It keeps \f$\alpha_1 / \mu_1\f$ between the smallest and the
 * largest ratio of the cells within \f$m\f$ faces when no substep takes more of the carrier out of a cell than it
 * holds, for which substeps_needed() counts the substeps. A step with one substep needs the whole step to do so.
 *
 * The number of substeps is part of the graph and fixed: the flux is differentiable in the density, the
 * carrier, its flux and the step for every number, with the active branch at the signs of \f$G\f$. A cell without a
 * positive carrier has the ratio 0. As the low-order flux of LimitedFlux take
 * LimitedFluxOptions::low_order_range with more than one substep: values then travel further than one cell.
 */
class DonorCellFlux final {
public:
    /**
     * @brief The operator for the densities of @p density.
     * @throws TypeError as FaceValue::create(), and for less than one substep.
     */
    [[nodiscard]] static std::shared_ptr<const DonorCellFlux> create(const SpacePtr& density, int substeps = 1);

    /// @brief The densities, scalar twisted \f$n\f$-forms.
    [[nodiscard]] const SpacePtr& densities() const noexcept { return density_; }
    /// @brief The fluxes, scalar twisted \f$(n-1)\f$-forms.
    [[nodiscard]] const SpacePtr& fluxes() const noexcept { return flux_; }
    /// @brief The number of substeps.
    [[nodiscard]] int substeps() const noexcept { return substeps_; }

    /**
     * @brief The flux \f$F^L\f$ as a node of an expression graph.
     * @param alpha   The density before the step.
     * @param dt      The whole step.
     * @param carrier The carrier; without a FluxCarrier::density the volumes of the cells.
     * @throws TypeError for forms of other spaces and for a carrier without a flux.
     */
    [[nodiscard]] Expr operator()(const Expr& alpha, const ScalarExpr& dt, const FluxCarrier& carrier) const;
    /// @brief The mean ratio \f$\hat\sigma\f$ on the faces: one number per face, without a sign, as FaceValue returns.
    [[nodiscard]] Expr face_value(const Expr& alpha, const ScalarExpr& dt, const FluxCarrier& carrier) const;

    /**
     * @brief The smallest number of substeps in each of which no cell gives away more of the carrier than it holds.
     *
     * The carrier moves in a straight line from \f$\mu\f$ to \f$\mu - \Delta t\, d G\f$, so a cell never holds less
     * than the smaller of the two. Collective.
     * @param carrier_flux The flux \f$G\f$.
     * @param dt           The whole step.
     * @param carrier      The carrier before the step, null for the volume.
     * @throws TypeError for forms of other spaces.
     * @throws Error if the step takes all of the carrier out of a cell, which no number of substeps helps.
     */
    [[nodiscard]] int substeps_needed(const Form& carrier_flux, Real dt, const Form* carrier = nullptr) const;

private:
    DonorCellFlux(const SpacePtr& density, int substeps);
    SpacePtr density_, flux_;
    int substeps_;
    std::shared_ptr<const Form> volume_;
    std::shared_ptr<const StencilOperator> upwind_, ratio_, number_;
    std::shared_ptr<const FluxLimiter> limiter_;
    OpPtr d_;
};

/**
 * @brief \f$(\alpha, F^L, F^H, \Delta t) \mapsto F^L + \theta \odot (F^H - F^L)\f$: a high-order flux
 *        limited so that a step of size \f$\Delta t\f$ keeps a density within local bounds.
 *
 * For a density \f$\alpha\f$ (scalar twisted \f$n\f$-form) and two face fluxes of it (twisted
 * \f$(n-1)\f$-forms), a low-order one that keeps the bounds and an accurate one, the factors
 * \f$\theta \in [0, 1]\f$ are those of FluxLimiter for
 * \f[ \alpha^L = \alpha - \Delta t\, d F^L, \qquad A = \Delta t\, (F^H - F^L), \qquad
 *      m_c |c| \le \alpha^L_c - (d (\theta \odot A))_c \le M_c |c| , \f]
 * with \f$[m_c, M_c]\f$ the range of \f$\alpha / |c|\f$ before the step over the cell and its
 * neighbours (LimitedFluxOptions). So \f$\alpha - \Delta t\, d F\f$ with the limited flux \f$F\f$
 * stays in that range wherever \f$\alpha^L\f$ does. With the upwind flux \f$F^L\f$ of a velocity
 * without divergence that is so up to the full Courant number, where the volume that leaves a cell
 * during the step is at most \f$|c|\f$; the bounds of ExtrusionOptions::mixing_ratio need a smaller
 * step. A cell whose low-order update lies outside a bound, as in a flow that compresses it, gets
 * no flux that moves it further out. On a mapped grid take \f$F^L\f$ from FaceValue of
 * \f$\alpha / |c|\f$, times the volume flux: an upwind extrusion reads the densities of the reference
 * grid there.
 *
 * The bounds hold for a forward Euler step of the given size and for convex combinations of such
 * steps: in each stage of a strong stability preserving Runge-Kutta method, pass the step of the
 * stage's Euler step. With any other step the result is still a conservative blend of the two
 * fluxes.
 *
 * **Carriers.** With a FluxCarrier \f$(\mu, G)\f$ the bounds are those of the ratio
 * \f$\sigma = \alpha / \mu\f$ to a density that moves in the same step,
 * \f[ m_c \le \frac{(\alpha - \Delta t\, d F)_c}{\mu_{1,c}} \le M_c, \qquad
 *      \mu_1 = \mu - \Delta t\, d G , \f]
 * with \f$[m_c, M_c]\f$ the range of \f$\sigma\f$ before the step:
 * - a tracer with the mass \f$\mu\f$ and the mass flux \f$G\f$ that the model uses, limited or not. A
 *   uniform mixing ratio stays uniform whatever \f$F^H\f$ is;
 * - a plain density with the volume, \f$\mu = |c|\f$ and \f$G\f$ the volume flux of the velocity, in a flow
 *   that compresses it: the density may grow as the volume shrinks, and no more.
 *
 * The low-order flux \f$F^L = \sigma_{up} \odot G\f$ of the donor cells (FaceValue of \f$\sigma\f$ and
 * \f$G\f$) keeps the bounds while no cell loses more of the carrier than it holds,
 * FluxLimiter::outflow() of \f$\Delta t\, G\f$ at most \f$\mu\f$; no condition on the divergence of
 * \f$G\f$ is needed. Cells without a positive carrier have no ratio and bound nothing. The operator
 * is differentiable in the carrier and its flux too.
 *
 * **Graphs and derivatives.** The operator is a graph of stencil statements, so inside a composed
 * operator it compiles with the rest. It is differentiable in the density, both fluxes and the step
 * (a number of a GlobalSpace(), or any ScalarExpr): Linearization::Piecewise gives the derivative
 * of the active branch, of first and second order. Linearization::Approximate holds \f$\theta\f$
 * fixed: the linearization is then the blend of the two fluxes' linearizations, and its adjoint the
 * blend of their adjoints, which keeps a Lie-Poisson bracket antisymmetric. blend() returns
 * \f$\theta\f$ for use elsewhere in such a model.
 *
 * **Reference states.** With a FluxReference \f$(\bar\alpha, \bar F)\f$ the local bounds are those of the deviation
 * \f$\alpha' = \alpha - \bar\alpha\f$ from a state that the step moves with its own flux:
 * \f[ m'_c\, \mu_{1,c} \le (\alpha - \Delta t\, d F)_c - (\bar\alpha - \Delta t\, d \bar F)_c \le M'_c\, \mu_{1,c} , \f]
 * with \f$[m'_c, M'_c]\f$ the range of \f$\alpha'\f$ over the volumes, or over the carrier. A profile such as a stratified
 * density has no local range that its own transport would keep; its deviation has one. LimitedFluxOptions::lower and
 * LimitedFluxOptions::upper still bound the whole density. Take \f$F^L\f$ as \f$\bar F\f$ plus the upwind flux of
 * \f$\alpha'\f$: at \f$\alpha = \bar\alpha\f$ the limited flux is then \f$\bar F\f$ to the last digit. With
 * WallFluxes the reference has fluxes through the walls too, FluxReference::walls.
 *
 * **Walls.** The flux through a wall is a value of the fluxes where the densities are on primal cells. Where the
 * density has exterior values (Form::set_exterior_values()) that enter there, the range of the cell at the wall covers their
 * ratio to the volumes beyond, or to the exterior values of the carrier. The flux of the carrier tells what enters, or without
 * one the sign of \f$F^L\f$, which must then be the upwind flux of the same data. On dual
 * cells, which the walls cut, \f$d F\f$ closes the walls. The overloads with WallFluxes limit what passes through them
 * too, and the range of a cell then covers the density that enters. The operators on forms take no such fluxes:
 * apply() refuses forms with exterior values there, and natural boundary data everywhere.
 *
 * @code
 * auto lim = LimitedFlux::create(density, options);
 * Expr F = (*lim)(a, (*upwind)(X, a), (*weno)(X, a), dt);   // in a graph
 * lim->apply(a0, low, high, 0.01, flux);                     // on forms
 * @endcode
 */
class LimitedFlux final {
public:
    /**
     * @brief The operator for the densities of @p density.
     * @param density    Scalar twisted \f$n\f$-forms of a structured grid.
     * @param options    The bounds.
     * @param evaluation How flux_operator() and blend_operator() evaluate their graphs.
     * @throws TypeError as FaceValue::create(); for RatioNeighbourhood::Axis (a cell has one pair of
     *         bounds, for all its axes), a lower bound that is not below the upper one, RatioBounds::Global without a
     *         finite bound or with @ref LimitedFluxOptions::low_order_range, a negative relaxation, and
     *         RatioBounds::Relaxed or RatioBounds::SmoothExtrema on a grid whose stencil width is below 2.
     */
    [[nodiscard]] static std::shared_ptr<const LimitedFlux>
    create(const SpacePtr& density, const LimitedFluxOptions& options = {}, ComposedOptions evaluation = {});
    ~LimitedFlux();

    /// @brief The densities, scalar twisted \f$n\f$-forms.
    [[nodiscard]] const SpacePtr& densities() const noexcept { return limiter_->densities(); }
    /// @brief The fluxes, scalar twisted \f$(n-1)\f$-forms.
    [[nodiscard]] const SpacePtr& fluxes() const noexcept { return limiter_->fluxes(); }
    /// @brief The space of the time step: one number.
    [[nodiscard]] const std::shared_ptr<const GlobalSpace>& steps() const noexcept { return steps_; }
    /// @brief The options.
    [[nodiscard]] const LimitedFluxOptions& options() const noexcept { return options_; }

    /**
     * @brief The limited flux as a node of an expression graph.
     * @throws TypeError for forms of other spaces, and for a carrier with a density but no flux.
     */
    [[nodiscard]] Expr operator()(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                                  const FluxCarrier& carrier = {}) const;
    /// @brief The limited flux, with the time step a form of a GlobalSpace of one number.
    [[nodiscard]] Expr operator()(const Expr& alpha, const Expr& low, const Expr& high, const Expr& dt,
                                  const FluxCarrier& carrier = {}) const;
    /**
     * @brief The factors \f$\theta\f$ as a node of an expression graph: one number per face, without a
     *        sign, in the layout of the fluxes.
     *
     * A graph that needs the factors and the flux calls blend() once and takes
     * `low + valuewise::multiply(theta, high - low)`.
     */
    [[nodiscard]] Expr blend(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                             const FluxCarrier& carrier = {}) const;
    /// @brief The factors, with the time step a form of a GlobalSpace of one number.
    [[nodiscard]] Expr blend(const Expr& alpha, const Expr& low, const Expr& high, const Expr& dt,
                             const FluxCarrier& carrier = {}) const;

    /**
     * @brief The limited flux with the local bounds of the deviation from a reference state, see FluxReference.
     * @throws TypeError for forms of other spaces, and for a reference with a density or a flux alone.
     */
    [[nodiscard]] Expr operator()(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                                  const FluxCarrier& carrier, const FluxReference& reference) const;
    /// @brief The factors that go with it.
    [[nodiscard]] Expr blend(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                             const FluxCarrier& carrier, const FluxReference& reference) const;

    /**
     * @brief The limited fluxes through the faces and through the walls that cut the cells.
     *
     * In the cells beside open walls the low-order flux through a wall is the flux of the carrier times the ratio of the
     * cell where it leaves and that of the exterior values where it enters, and the range of the cell covers the latter.
     * The step \f$\alpha - \Delta t\,(d F + W)\f$ with both results keeps the ratios to
     * \f$\mu - \Delta t\,(d G + \sum_b G_b)\f$, or to the volumes at rest without a carrier, in their ranges while no
     * cell loses more of the carrier than it holds, through its walls included.
     * @throws TypeError for forms of other spaces.
     */
    [[nodiscard]] LimitedFluxes operator()(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                                           const FluxCarrier& carrier, const WallFluxes& walls) const;
    /// @brief The factors that go with it, one per face and one per cell for its walls.
    [[nodiscard]] LimitedFluxes blend(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                                      const FluxCarrier& carrier, const WallFluxes& walls) const;
    /**
     * @brief The same with the local bounds of the deviation from a reference state.
     *
     * The reference needs its own fluxes through the walls, FluxReference::walls. The low-order flux through a wall is
     * theirs plus the upwind flux of the deviation there, and the range of a cell covers the deviation that enters.
     * @throws TypeError as both overloads, and for a reference without its fluxes through the walls.
     */
    [[nodiscard]] LimitedFluxes operator()(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                                           const FluxCarrier& carrier, const WallFluxes& walls,
                                           const FluxReference& reference) const;
    /// @brief The factors that go with it.
    [[nodiscard]] LimitedFluxes blend(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                                      const FluxCarrier& carrier, const WallFluxes& walls, const FluxReference& reference) const;

    /**
     * @brief The limited flux as an operator of the arguments `alpha`, `low`, `high` and `dt` (in
     *        steps()), then `carrier_flux` (FluxCarrierKind::Volume and FluxCarrierKind::Density) and
     *        `carrier` (FluxCarrierKind::Density).
     */
    [[nodiscard]] const ComposedPtr& flux_operator(FluxCarrierKind kind = FluxCarrierKind::None) const noexcept
    {
        return flux_[static_cast<std::size_t>(kind)];
    }
    /// @brief The factors as an operator of the same arguments.
    [[nodiscard]] const ComposedPtr& blend_operator(FluxCarrierKind kind = FluxCarrierKind::None) const noexcept
    {
        return blend_[static_cast<std::size_t>(kind)];
    }

    /**
     * @brief The limited flux of a step @p dt.
     * @throws TypeError for forms of other spaces, fluxes that hold boundary data, natural boundary data, exterior values on
     *         cells that walls cut, and exterior values of the density without any of its carrier.
     */
    void apply(const Form& alpha, const Form& low, const Form& high, Real dt, Form& flux) const;
    /**
     * @brief The limited flux of a step @p dt with a carrier, see FluxCarrier.
     * @param carrier_flux The flux of the carrier.
     * @param carrier      The carrier before the step, null for the volume.
     * @throws TypeError as the overload without a carrier.
     */
    void apply(const Form& alpha, const Form& low, const Form& high, Real dt, const Form& carrier_flux, const Form* carrier,
               Form& flux) const;
    /// @brief The factors of a step @p dt. @throws TypeError as apply().
    void blend(const Form& alpha, const Form& low, const Form& high, Real dt, Form& theta) const;
    /// @brief The factors of a step @p dt with a carrier. @throws TypeError as apply().
    void blend(const Form& alpha, const Form& low, const Form& high, Real dt, const Form& carrier_flux, const Form* carrier,
               Form& theta) const;

private:
    LimitedFlux(const SpacePtr& density, const LimitedFluxOptions& options, ComposedOptions evaluation);
    // The factors, and the low-order flux through the walls (empty without them).
    std::pair<LimitedFluxes, Expr> limit(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                                         const FluxCarrier& carrier, const WallFluxes& walls,
                                         const FluxReference& reference) const;
    void run(const std::array<ComposedPtr, 3>& ops, const Form& alpha, const Form& low, const Form& high, Real dt,
             const Form* carrier_flux, const Form* carrier, Form& y) const;

    LimitedFluxOptions options_;
    std::shared_ptr<const FluxLimiter> limiter_;
    std::shared_ptr<const GlobalSpace> steps_;
    std::shared_ptr<const Form> volume_; // the cells' volumes, the density 1
    bool outside_ = false; // whole cells beside walls, whose exterior values the bounds cover where they enter
    // The local bounds as densities, null with RatioBounds::Global: without a carrier and with one.
    std::array<std::shared_ptr<const StencilOperator>, 2> lower_, upper_;
    std::array<std::shared_ptr<const StencilOperator>, 2> open_lower_, open_upper_; // with what enters through walls
    std::array<std::shared_ptr<const StencilOperator>, 2> deviation_lower_, deviation_upper_; // from a reference state
    std::array<std::shared_ptr<const StencilOperator>, 2> open_deviation_lower_, open_deviation_upper_;
    std::shared_ptr<const StencilOperator> steepening_; // 1 where a correction passes the prelimiter, else 0
    OpPtr d_;
    std::array<ComposedPtr, 3> flux_, blend_; // by FluxCarrierKind
};

} // namespace declib
