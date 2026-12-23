#pragma once
/**
 * @file
 * @brief Bounds for densities that move by face fluxes inside a time step:
 *        face values of cell values, their extrema over the neighbours, and
 *        FluxLimiter.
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

#include <memory>
#include <string>

#include "declib/operators/stencil.hpp"

namespace declib {

/// @brief How FaceValue reconstructs the value of a face from the cells beside it.
enum class FaceReconstruction {
    /// The mean of the two cells.
    Centered,
    /// The cell the flux comes from (first order).
    Upwind,
    /// Jiang-Shu WENO (order 3 or 5) of the values along the line of cells
    /// across the face, biased to the side the flux comes from.
    Weno
};

/// @brief Options of FaceValue.
struct FaceValueOptions {
    /// The reconstruction.
    FaceReconstruction reconstruction = FaceReconstruction::Upwind;
    /// The WENO order, 3 or 5.
    int weno_order = 5;
    /// The \f$\epsilon\f$ of the WENO smoothness weights, against squared differences of the cell values.
    Real weno_epsilon = 1e-6;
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
 * Walls: a face in a wall has one cell and takes its value. A WENO stencil
 * that runs out of cells, or reaches the half and quarter cells that a wall
 * cuts from a dual grid, falls back from order 5 to order 3 and then to the
 * mean of the two cells.
 *
 * A StencilOperator, so it is a node of expression graphs and compiles with
 * them. Derivatives are exact in \f$c\f$ and zero in \f$F\f$ (the active branch).
 */
class FaceValue final {
public:
    FaceValue() = delete;
    /**
     * @brief The operator for the cells of @p density.
     * @throws TypeError unless @p density holds scalar twisted \f$n\f$-forms
     *         of a structured grid; for a WENO order other than 3 and 5, an
     *         epsilon that is not positive, or a grid whose stencil width is below 2
     *         (order 3) or 3 (order 5).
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
 * FaceValue. A StencilOperator with the derivative of the active branch.
 */
class NeighbourExtremum final {
public:
    NeighbourExtremum() = delete;
    /// @brief The operator for the cells of @p density. @throws TypeError as FaceValue::create().
    [[nodiscard]] static std::shared_ptr<const StencilOperator> create(const SpacePtr& density, Extremum which);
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
    std::shared_ptr<Form> unit_;             // the ratio of a bound that is not there
    std::unique_ptr<Form> minus_, plus_, cap_; // scratch: R^-, R^+ and the largest factors
};

} // namespace declib
