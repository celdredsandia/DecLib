/**
 * @file interior_product.hpp
 * @brief The discrete interior product and its pairing adjoint.
 */
#pragma once

#include <limits>
#include <array>
#include <memory>
#include <string>

#include "declib/core/types.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/mapping/grid_mapping.hpp"
#include "declib/operators/bilinear_operator.hpp"

namespace declib {

class ComposedOperator;

class NaryOperator;
/// @brief Shared pointer to an immutable NaryOperator.
using NaryPtr = std::shared_ptr<const NaryOperator>;

/**
 * @brief Which node InteriorProduct::frozen_extrusion() gives.
 *
 * With \f$\Phi(s, \omega, w, \beta, y) = \langle y, E(s, \omega; w, \beta) \rangle\f$:
 */
enum class FrozenExtrusionPart {
    Value,               ///< \f$E(s, \omega; w, \beta)\f$ in the range, inputs \f$(s, \omega, w, \beta)\f$.
    TransposeInVelocity, ///< \f$\partial_w \Phi\f$ in the vector space, inputs \f$(s, \omega, \beta, y)\f$.
    TransposeInForm      ///< \f$\partial_\beta \Phi\f$ in the form space, inputs \f$(s, \omega, w, y)\f$.
};

namespace detail {
class ExtrusionStatements;
class ExteriorMatrix;
class InteriorKernel;
struct StencilOp;
class OwnStatements;
class ReferenceFaces;
struct IxLowerFaces;
} // namespace detail

/// @brief How the advecting vector field \f$X\f$ of an interior product is held.
enum class VectorRepresentation {
    /// A scalar twisted \f$(n-1)\f$-form, the flux \f$i_X \mathrm{vol}\f$:
    /// on each \f$(n-1)\f$-cell the flux of \f$X\f$ along the cell's
    /// normal (FieldKind::NMinusOneForm).
    Flux,
    /// A straight 0-form with values in the tangent bundle (or a trivial
    /// bundle of rank \f$n\f$): the components \f$X^b\f$ at the vertices.
    Vector
};

/**
 * @brief The representation of a vector field held in forms of @p type.
 *
 * A twisted scalar \f$(n-1)\f$-form is a Flux and a straight vector-valued
 * 0-form is a Vector. Under either GridMapping; the mapping only decides
 * which complex holds the values.
 * @throws TypeError for any other type.
 */
[[nodiscard]] VectorRepresentation representation_of(const FormType& type, int n);

/**
 * @brief A discretization of the interior product.
 *
 * A scheme states which vector representations and form types it accepts,
 * whether it is bilinear, and how wide a halo it needs.
 */
class InteriorScheme {
public:
    virtual ~InteriorScheme() = default;

    /// @brief Scheme name, also its PETSc options value (`-declib_interior_type <name>`).
    [[nodiscard]] virtual std::string name() const = 0;

    /// @brief True if the scheme accepts these argument types on @p mapping.
    [[nodiscard]] virtual bool supports(VectorRepresentation x, const FormType& form,
                                        const GridMapping& mapping) const = 0;

    /**
     * @brief True if \f$i_X \alpha\f$ is linear in both \f$X\f$ and \f$\alpha\f$.
     *
     * Upwind and WENO reconstructions depend on the sign of \f$X\f$ and on
     * \f$\alpha\f$ itself, so they are not. For those schemes
     * InteriorProduct::fix_right() and adjoint() throw, and
     * InteriorProduct::linearization() gives the linear operator with the
     * reconstruction frozen.
     */
    [[nodiscard]] virtual bool is_bilinear() const noexcept { return true; }

    /**
     * @brief True if \f$\alpha \mapsto i_X \alpha\f$ is linear for every fixed \f$X\f$.
     *
     * Bilinear schemes are, and so is the upwind reconstruction, which
     * depends on the sign of \f$X\f$ only; with a FaceBound above velocity order 2 it is not, because the
     * limit of the product correction reads \f$\alpha\f$ (the bounds of a MixingRatio do the same, which
     * the scheme does not know: see InteriorProduct::is_linear_in_right()). WENO reconstructions are not:
     * their weights depend on \f$\alpha\f$. InteriorProduct::fix_left()
     * and lie_derivative() need this; LieDerivative works with any scheme.
     */
    [[nodiscard]] virtual bool is_linear_in_form() const noexcept { return is_bilinear(); }

    /**
     * @brief True if \f$\alpha \mapsto i_X \alpha\f$ is continuously differentiable (almost everywhere) for
     *        every fixed \f$X\f$, with its derivative available: InteriorProduct::derivative_in_form() is then
     *        the exact Jacobian in the form.
     *
     * Schemes linear in the form are. The default is is_linear_in_form().
     */
    [[nodiscard]] virtual bool is_differentiable_in_form() const noexcept { return is_linear_in_form(); }

    /// @brief Halo width in cells that the scheme reads, see stag::Topology::Options::stencil_width.
    [[nodiscard]] virtual int stencil_width() const noexcept { return 1; }
};

/// @brief How the extrusion interior product reconstructs a form at the faces it sweeps.
enum class Reconstruction {
    /**
     * @brief Centered interpolation of the cell densities: bilinear and non-dissipative, of order
     *        ExtrusionOptions::centered_order.
     *
     * Order 2 is the average of the two neighbouring cells. Orders 4 and 6
     * are the point value at the face of the polynomial matching the
     * averages of the 4 or 6 cells around it, \f$(-a_{-1} + 7a_0 + 7a_1 -
     * a_2)/12\f$ and \f$(a_{-2} - 8a_{-1} + 37a_0 + 37a_1 - 8a_2 +
     * a_3)/60\f$ on uniform cells (offsets from the left neighbour of the
     * face), from the cell extents next to irregular cells
     * (stag::AxisLayout). Where those cells are not all inside the domain
     * (faces within 1 or 2 cells of a wall) the order drops to 4, then to the
     * average of the two cells, which reads exterior data at a boundary face.
     * Pencil stencils only above order 2.
     */
    Centered,
    Upwind,   ///< The upwind cell: first order, the basic scheme of Mullen et al.
    WENO3,    ///< Third-order WENO from the upwind side (Jiang and Shu weights, \f$\epsilon \propto h^2\f$).
    WENO5,    ///< Fifth-order WENO from the upwind side (Jiang and Shu weights, \f$\epsilon \propto h^2\f$).
    /**
     * @brief The WENO family, configured by ExtrusionOptions::recon (order and weight rule).
     *
     * Upwind-biased WENO on pencil stencils: at a face, the candidates are
     * the \f$r = (\text{order} + 1)/2\f$ polynomials matching the averages
     * of \f$r\f$ consecutive cells that include the upwind cell, the linear
     * weights combine them into the polynomial of all \f$2r - 1\f$ cells, and
     * the weight rule (WenoWeights) turns the linear weights and the
     * smoothness indicators
     * \f$\beta_k = \sum_{l=1}^{r-1} D^{2l-1} \int_U (p_k^{(l)})^2\,dx\f$
     * (over the upwind cell \f$U\f$ of width \f$D\f$) into the nonlinear
     * weights. Candidates, linear weights and indicator matrices come from
     * the cell extents, so irregular cells next to walls (stag::AxisLayout)
     * are handled like uniform ones. Near a wall the candidates that would
     * read cells beyond it on the downwind side are dropped (the others'
     * linear weights renormalized), and without the fully upwind candidate
     * the family of the next lower order is used, down to the upwind cell.
     * With WenoWeights::JiangShu, orders 3 and 5 give the numbers of WENO3
     * and WENO5 to round-off. Order 7 is WENO7 (Balsara and Shu, J. Comput.
     * Phys. 160, 2000), four candidates of four cells, with every weight
     * rule but WenoWeights::CentralUpwind. Order 6 is WENO-CU6
     * (WenoWeights::CentralUpwind), whose candidates include a downwind
     * one. Pencil stencils only.
     */
    WENO,
    /**
     * @brief Targeted ENO (Fu, Hu and Adams, J. Comput. Phys. 305, 2016), configured by ExtrusionOptions::recon.
     *
     * Orders 5, 6 and 8 on pencil stencils (TENO5 also on the block
     * stencils). With offsets counted downwind
     * from the upwind cell, the candidates are the three-cell polynomials on
     * -2..0, -1..1 and 0..2 (TENO5); TENO6 adds 0..3, TENO8 also -3..0 and
     * 0..4, so TENO6 and TENO8 read downwind cells (central-biased). (TENO7,
     * the TENO weights on the four candidates of WENO7, was removed: less
     * accurate than TENO6 and not bounded, `FINDINGS.md` section 9.2.) The
     * smoothness measures \f$\gamma_k = (C + \tau / (\beta_k + \epsilon))^q\f$,
     * normalized to \f$\chi_k = \gamma_k / \sum_j \gamma_j\f$, decide which
     * candidates survive: \f$\delta_k = 0\f$ if \f$\chi_k < C_T\f$ and 1
     * otherwise (TenoCutoff::Sharp), and the weights are the linear weights
     * of the survivors, renormalized: in smooth regions the scheme is the
     * linear scheme of the big stencil (order 5, 6 or 8), at a
     * discontinuity whole candidates are dropped. \f$\tau_5 = |\beta_{-2..0} -
     * \beta_{0..2}|\f$; \f$\tau_6\f$ and \f$\tau_8\f$ =
     * \f$|\beta_{\text{big}} - (\beta_{-2..0} + \beta_{0..2} + 4\beta_{-1..1}) / 6|\f$
     * with \f$\beta_{\text{big}}\f$ the indicator of the whole stencil.
     * \f$C\f$, \f$q\f$ and \f$C_T\f$ come from ReconstructionOptions
     * (published values by default); ReconstructionOptions::teno_cutoff_kind
     * and ReconstructionOptions::adaptive_cutoff choose a smooth or an
     * adaptive cutoff. Where the big stencil would read cells beyond a wall on
     * the downwind side, or its linear weights are not all positive
     * (irregular cells), the face falls back to the WENO family with Jiang
     * and Shu weights (order 5, order 7 for TENO8, then lower).
     */
    TENO,
    /**
     * @brief Adaptive-order WENO, configured by ExtrusionOptions::recon (AdaptiveOrder).
     *
     * Order 5 on pencil stencils. A polynomial \f$P_0\f$ of the five cells
     * -2..2 around the upwind cell (offsets counted downwind) and smaller
     * candidates \f$P_k\f$ with positive linear weights \f$\gamma_k\f$
     * chosen freely (summing to 1) are recombined as
     * \f[ \frac{\omega_0}{\gamma_0}\Bigl(P_0 - \sum_{k \ge 1} \gamma_k P_k\Bigr)
     *     + \sum_{k \ge 1} \omega_k P_k, \f]
     * which is \f$P_0\f$ (fifth order) when the nonlinear weights
     * \f$\omega\f$ equal the linear ones, and a combination of the small
     * candidates (order 3) at a discontinuity.
     * The linear weights do not depend on the cells, so no negative linear
     * weights arise on irregular cells (stag::AxisLayout): the polynomials
     * and indicators come from the cell extents. Where the five cells would
     * reach beyond a wall on the downwind side, the face falls back to the
     * WENO family with Jiang and Shu weights (order 5, then lower).
     */
    AdaptiveOrder,
    /**
     * @brief TVD (MUSCL) limited linear reconstruction with the slope limiter ReconstructionOptions::limiter.
     *
     * \f$\hat a_f = a_0 + (x_f - x_0)\, s\f$ with \f$x_j\f$ the centres of
     * the upwind cell (offset 0) and its neighbours (offsets -1 and 1,
     * counted downwind), \f$x_f\f$ the face, and \f$s\f$ the limited slope
     * from \f$s_- = (a_0 - a_{-1}) / (x_0 - x_{-1})\f$ and
     * \f$s_+ = (a_1 - a_0) / (x_1 - x_0)\f$ (SlopeLimiter). Second order and
     * exact for linear data, also on irregular cells (stag::AxisLayout),
     * where the centres come from the cell extents. Where one neighbour lies
     * beyond a wall the slope is the one-sided slope towards the other (the
     * linear extrapolation, as the WENO3 candidate that remains there).
     *
     * On ExtrusionStencil::Block the reconstruction is multi-dimensional:
     * the linear polynomial \f$a_C + \nabla a \cdot x\f$ in the index
     * coordinates of the upwind cell \f$C\f$, exact on \f$C\f$ and fitted in
     * the least-squares sense to the other cells of the \f$3^n\f$ block,
     * with its gradient limited by the factor of ReconstructionOptions::block_limiter
     * (BlockLimiter). Not on Directional or Sector (TypeError).
     */
    Limited,
    /**
     * @brief MP5 of Suresh and Huynh (J. Comput. Phys. 136, 1997): the fifth-order linear face value
     *        clipped into the monotonicity-preserving interval.
     *
     * With offsets counted downwind from the upwind cell, the linear value
     * \f$f = (2a_{-2} - 13a_{-1} + 47a_0 + 27a_1 - 3a_2)/60\f$ is kept when it
     * lies between \f$a_0\f$ and
     * \f$a_0 + \operatorname{minmod}(a_1 - a_0, \alpha (a_0 - a_{-1}))\f$
     * (\f$\alpha\f$ = ReconstructionOptions::mp_alpha), else clipped into
     * \f$[f^{min}, f^{max}]\f$, built from the curvatures
     * \f$d_j = a_{j-1} - 2a_j + a_{j+1}\f$ so that smooth extrema keep their
     * accuracy. Where -2..2 is not available (walls) and on irregular cells
     * the face falls back to Reconstruction::WENO5 over the usable
     * substencils. Pencil stencils only.
     */
    MP5,
    /**
     * @brief The edge value of the piecewise parabolic method (Colella and Woodward, J. Comput. Phys. 54, 1984)
     *        with the extremum-preserving limiter of Colella and Sekora (J. Comput. Phys. 227, 2008).
     *
     * The interface values
     * \f$a_{j+1/2} = \tfrac{7}{12}(a_j + a_{j+1}) - \tfrac{1}{12}(a_{j-1} + a_{j+2})\f$
     * are limited where they leave the range of their neighbours, then the
     * parabola of the upwind cell is limited: at a local extremum its
     * deviation from \f$a_0\f$ is scaled by \f$D^2_{lim} / D^2\f$ (the smallest
     * of its own and 1.25 times the neighbouring second differences, if all
     * share a sign, else zero), elsewhere it is kept monotone in the cell. The
     * face value is the parabola's edge at the face (the form of McCorquodale
     * and Colella, Commun. Appl. Math. Comput. Sci. 6, 2011). Fourth order at
     * the faces on smooth data, extrema included. Where -2..2 is not available
     * (walls) and on irregular cells the face falls back to
     * Reconstruction::WENO5 over the usable substencils. Pencil stencils only.
     */
    PPM
};

/**
 * @brief The slope limiter of Reconstruction::Limited.
 *
 * In terms of the one-sided slopes \f$s_-\f$ and \f$s_+\f$ (see
 * Reconstruction::Limited), with \f$\operatorname{minmod}\f$ the argument of
 * smallest magnitude if all share a sign and 0 otherwise. Every limiter
 * gives \f$s = s_- = s_+\f$ on linear data. (Minmod and van Leer were
 * removed: MC, Koren and superbee were more accurate on every benchmark of
 * the reconstruction study, `FINDINGS.md` section 9.2.)
 */
enum class SlopeLimiter {
    MonotonizedCentral, ///< \f$\operatorname{minmod}(2 s_-, (s_- + s_+)/2, 2 s_+)\f$ (van Leer's MC).
    /// \f$\operatorname{minmod}(2 s_+, (s_- + 2 s_+)/3, 2 s_-)\f$ (Koren): the third-order
    /// \f$\kappa = 1/3\f$ scheme where it is not limited, on uniform cells.
    Koren,
    /// The larger in magnitude of \f$\operatorname{minmod}(2 s_-, s_+)\f$ and \f$\operatorname{minmod}(s_-, 2 s_+)\f$
    /// (Roe): the most compressive.
    Superbee
};

/**
 * @brief The gradient limiter of Reconstruction::Limited on ExtrusionStencil::Block.
 *
 * The gradient \f$\nabla a\f$ of the linear least-squares polynomial of the
 * \f$3^n\f$ block around the upwind cell \f$C\f$ is scaled by
 * \f$\phi = \min_v \phi_v \in [0, 1]\f$ over the \f$2^n\f$ vertices
 * \f$x_v\f$ of \f$C\f$, with the increments
 * \f$\Delta_v = \nabla a \cdot (x_v - x_C)\f$ and the bound
 * \f$\Delta^+_v = M_v - a_C\f$ for \f$\Delta_v > 0\f$, \f$m_v - a_C\f$
 * for \f$\Delta_v < 0\f$. The densities read are the reference ones.
 * The limiter keeps \f$\phi = 1\f$ on linear data away from extrema.
 * (Venkatakrishnan's limiter and the multi-dimensional limiting process
 * MLP-u1 were removed: Venkatakrishnan's was more diffusive and left the
 * bounds, MLP gave Barth and Jespersen's results at a higher cost,
 * `FINDINGS.md` section 9.2.)
 */
enum class BlockLimiter {
    /// Barth and Jespersen (AIAA paper 89-0366, 1989): \f$\phi_v = \min(1, \Delta^+_v / \Delta_v)\f$ with
    /// \f$M_v, m_v\f$ the largest and smallest densities of the \f$3^n\f$ block. Face values stay in the
    /// range of the block.
    BarthJespersen
};

/**
 * @brief The scheme of Reconstruction::AdaptiveOrder.
 *
 * \f$\beta_k\f$ are Jiang and Shu's smoothness indicators of the
 * candidates over the upwind cell, \f$\epsilon\f$ as in
 * ExtrusionOptions::weno_epsilon (or ReconstructionOptions::fixed_epsilon),
 * and \f$\omega_k = \alpha_k / \sum_j \alpha_j\f$. (WENO-ZQ and the
 * one-dimensional multi-resolution WENO were removed: their weights are not
 * scale invariant and overshot with either epsilon, `FINDINGS.md` section
 * 9.2; the multi-resolution weights of ExtrusionStencil::Block stay.)
 */
enum class AdaptiveOrderScheme {
    /// WENO-AO(5,3) (Balsara, Garain and Shu, J. Comput. Phys. 326, 2016): the parabolas on -2..0, -1..1, 0..2,
    /// \f$\gamma_0 = \gamma_{Hi}\f$, \f$\gamma_{-1..1} = (1 - \gamma_{Hi}) \gamma_{Lo}\f$, the outer ones
    /// \f$(1 - \gamma_{Hi})(1 - \gamma_{Lo}) / 2\f$ (\f$\gamma_{Hi} = \gamma_{Lo} = 0.85\f$ by default);
    /// \f$\alpha_k = \gamma_k (1 + (\tau / (\beta_k + \epsilon))^2)\f$ with \f$\tau\f$ the mean of
    /// \f$|\beta_0 - \beta_k|\f$ over the parabolas and \f$\beta_0\f$ the indicator of \f$P_0\f$.
    WenoAO,
    /// CWENO-Z (Cravero, Puppo, Semplice and Visconti, Comput. Fluids 156, 2017): the same candidates,
    /// \f$\gamma_{Hi} = 0.75\f$ and \f$\gamma_{Lo} = 0.5\f$ by default (parabola weights 1:2:1),
    /// \f$\alpha_k = \gamma_k (1 + (\tau / (\beta_k + \epsilon))^p)\f$ with \f$\tau = |\beta_{-2..0} -
    /// \beta_{0..2}|\f$, \f$p\f$ = ReconstructionOptions::z_power and \f$\beta_0\f$ the indicator of
    /// \f$P_0\f$.
    CentralWenoZ
};

/**
 * @brief The nonlinear weight rule of the WENO family (Reconstruction::WENO).
 *
 * With linear weights \f$d_k\f$, smoothness indicators \f$\beta_k\f$
 * (candidate 0 fully upwind) and \f$\epsilon\f$ as in
 * ExtrusionOptions::weno_epsilon (or ReconstructionOptions::fixed_epsilon),
 * the weights are \f$\omega_k = \alpha_k / \sum_j \alpha_j\f$. The Z rules
 * use the global indicator \f$\tau_3 = |\beta_0 - \beta_1|\f$ (order 3),
 * \f$\tau_5 = |\beta_0 - \beta_2|\f$ (order 5). Z and ZPlus need
 * every candidate: at a face next to a wall where some are dropped, the
 * weights are Jiang and Shu's. (The mapped weights of Henrick, Aslam and
 * Powers were removed: Z had the same accuracy with less overshoot,
 * `FINDINGS.md` section 9.2.)
 */
enum class WenoWeights {
    /// \f$\alpha_k = d_k / (\epsilon + \beta_k)^2\f$ (Jiang and Shu, J. Comput. Phys. 126, 1996).
    JiangShu,
    /// \f$\alpha_k = d_k (1 + (\tau / (\beta_k + \epsilon))^p)\f$ with \f$p\f$ =
    /// ReconstructionOptions::z_power (Borges, Carmona, Costa and Don, J. Comput. Phys. 227, 2008; order 3:
    /// Don and Borges, J. Comput. Phys. 250, 2013).
    Z,
    /// \f$\alpha_k = d_k (1 + ((\tau + \epsilon) / (\beta_k + \epsilon))^2 +
    /// \lambda (\beta_k + \epsilon) / (\tau + \epsilon))\f$ with \f$\lambda\f$ =
    /// ReconstructionOptions::zplus_lambda (Acker, Borges and Costa, J. Comput. Phys. 313, 2016): raises the
    /// weights of the less smooth candidates in smooth regions.
    ZPlus,
    /// WENO-CU6 (Hu, Wang and Adams, J. Comput. Phys. 229, 2010), order 6 only: the candidates on -2..0, -1..1,
    /// 0..2 and the downwind 1..3 (linear weights 1/20, 9/20, 9/20, 1/20, the sixth-order central scheme),
    /// \f$\alpha_k = d_k (C + \tau_6 / (\beta_k + \epsilon))^q\f$ with the downwind candidate's indicator replaced
    /// by that of the whole six-cell stencil, \f$\tau_6\f$ as for Reconstruction::TENO, and \f$C\f$, \f$q\f$ =
    /// ReconstructionOptions::gamma_constant, ReconstructionOptions::gamma_power (20 and 1 by default). Near a wall
    /// it falls back to the order-5 family with Jiang and Shu weights.
    CentralUpwind
};

/// @brief The cutoff of Reconstruction::TENO.
enum class TenoCutoff {
    /// \f$\delta_k = 0\f$ if \f$\chi_k < C_T\f$, else 1 (the papers' choice): piecewise constant weights.
    Sharp,
    /// \f$\delta_k = \chi_k^s / (\chi_k^s + C_T^s)\f$, a sigmoid of \f$\log(\chi_k / C_T)\f$ with steepness
    /// \f$s\f$ = ReconstructionOptions::teno_steepness: differentiable weights (an exact Jacobian exists).
    Smooth
};

/// @brief How the reconstruction families scale their \f$\epsilon\f$ (Reconstruction::WENO, TENO and
///        AdaptiveOrder).
enum class EpsilonScale {
    /// ExtrusionOptions::weno_epsilon times the domain mean of the squared differences of neighbouring densities
    /// along the axis: scale and shift invariant, of order \f$h^2\f$ on smooth data (the presets' choice).
    DomainMean,
    /// The constant ReconstructionOptions::fixed_epsilon, as in the papers of the Z weights; with the tiny
    /// default \f$10^{-40}\f$ the Z, TENO and adaptive-order weights stay invariant under scaling down to that
    /// size.
    Fixed,
    /**
     * The default: the scale the reconstruction study measured best for the rule (resolved_epsilon_scale()).
     * Fixed for the rules that keep their order at critical points with it (WenoWeights::Z of order 5 and 7,
     * WenoWeights::CentralUpwind, Reconstruction::TENO and Reconstruction::AdaptiveOrder, also on the
     * ExtrusionStencil::Directional and Sector candidates); DomainMean for WenoWeights::JiangShu and ZPlus,
     * for every rule of order 3 (WENO3-Z drops to second order at critical points with a fixed epsilon) and
     * on ExtrusionStencil::Block (a fixed epsilon makes the multi-resolution blocks clip smooth extrema).
     */
    Auto
};

/// @brief Options of the reconstruction families (Reconstruction::WENO, Reconstruction::TENO and
///        Reconstruction::AdaptiveOrder) and of the limited reconstructions (Reconstruction::Limited,
///        Reconstruction::MP5, Reconstruction::PPM).
struct ReconstructionOptions {
    /// Design order: 3, 5, 7 or 6 (WenoWeights::CentralUpwind) for Reconstruction::WENO; 5, 6 or 8 for
    /// Reconstruction::TENO; 5 for Reconstruction::AdaptiveOrder.
    int order = 5;
    /// The nonlinear weight rule of Reconstruction::WENO. Reconstruction::TENO and AdaptiveOrder have their
    /// own weights and accept only the default here (or JiangShu).
    WenoWeights weights = WenoWeights::Z;
    /// Exponent \f$p > 0\f$ of WenoWeights::Z and AdaptiveOrderScheme::CentralWenoZ.
    Real z_power = 2;
    /// \f$\lambda \ge 0\f$ of WenoWeights::ZPlus; 0 (default) gives \f$N_b^{-2/3}\f$ with \f$N_b\f$ the
    /// number of cells along the reconstruction axis (Acker et al.'s \f$\Delta x^{2/3}\f$ on a unit length).
    Real zplus_lambda = 0;
    EpsilonScale epsilon_scale = EpsilonScale::Auto;  ///< How \f$\epsilon\f$ is scaled.
    Real fixed_epsilon = 1e-40;  ///< \f$\epsilon > 0\f$ of EpsilonScale::Fixed.
    /// \f$C \ge 0\f$ of the smoothness measure \f$(C + \tau / (\beta_k + \epsilon))^q\f$ of Reconstruction::TENO
    /// and WenoWeights::CentralUpwind; 0 (default) gives the published value (1 for TENO, 20 for WENO-CU6).
    Real gamma_constant = 0;
    /// Its exponent \f$q \ge 0\f$; 0 (default) gives the published value (6 for TENO, 1 for WENO-CU6).
    Real gamma_power = 0;
    /// The cutoff \f$C_T\f$ of Reconstruction::TENO, in \f$[0, 1)\f$; 0 (default) gives \f$10^{-5}\f$, \f$10^{-7}\f$
    /// and \f$10^{-8}\f$ for orders 5, 6 and 8.
    Real teno_cutoff = 0;
    TenoCutoff teno_cutoff_kind = TenoCutoff::Sharp;  ///< Sharp or smooth cutoff (Reconstruction::TENO).
    Real teno_steepness = 4;  ///< Steepness \f$s > 0\f$ of TenoCutoff::Smooth.
    /// TENO-A (Fu, Hu and Adams): \f$C_T = 10^{-\lfloor 10.5 - 3.5 (1 - g(m)) \rfloor}\f$ from a local scale-separation
    /// sensor (\f$g(m) = (1 - m)^4 (1 + 4m)\f$, \f$m = 1 - \min(1, \eta / C_r)\f$, \f$C_r\f$ = 0.25 for order 5
    /// and 0.23 above, \f$\eta\f$ the smallest of the sensors
    /// \f$(|2 \Delta_+ \Delta_-| + e) / (\Delta_+^2 + \Delta_-^2 + e)\f$ over the cells -1 .. 1 (order 5) or -1 .. 2
    /// (orders 6 and 8),
    /// with \f$e = 0.9 C_r / (1 - 0.9 C_r)\, 10^{-6}\f$ times the scale of EpsilonScale::DomainMean, so that it
    /// stays scale invariant). \f$C_T\f$ then ranges from \f$10^{-7}\f$ near discontinuities to \f$10^{-10}\f$ in
    /// smooth regions; excludes ReconstructionOptions::teno_cutoff. Piecewise constant in the data, so not
    /// differentiable even with TenoCutoff::Smooth.
    bool adaptive_cutoff = false;
    /// The scheme of Reconstruction::AdaptiveOrder.
    AdaptiveOrderScheme adaptive = AdaptiveOrderScheme::WenoAO;
    /// The linear weight \f$\gamma_{Hi}\f$ of the big stencil of Reconstruction::AdaptiveOrder, in \f$(0, 1)\f$;
    /// 0 (default) gives the published value (0.85 WenoAO, 0.75 CentralWenoZ).
    Real linear_weight_high = 0;
    /// The share \f$\gamma_{Lo}\f$ of the central parabola in the weight of the parabolas (WenoAO and
    /// CentralWenoZ), in \f$(0, 1)\f$; 0 (default) gives 0.85 (WenoAO) and 0.5 (CentralWenoZ).
    Real linear_weight_low = 0;
    /// The slope limiter of Reconstruction::Limited on pencil stencils.
    SlopeLimiter limiter = SlopeLimiter::MonotonizedCentral;
    /// The gradient limiter of Reconstruction::Limited on ExtrusionStencil::Block.
    BlockLimiter block_limiter = BlockLimiter::BarthJespersen;
    /// MP-WENO (Balsara and Shu, J. Comput. Phys. 160, 2000): after the rule of Reconstruction::WENO, TENO or
    /// AdaptiveOrder, clip the face value into the monotonicity-preserving interval of Reconstruction::MP5 (on
    /// uniform cells where -2..2 is available; elsewhere the rule's value stands).
    bool monotonicity_preserving = false;
    /// \f$\alpha > 0\f$ of the monotonicity-preserving interval (Reconstruction::MP5 and
    /// ReconstructionOptions::monotonicity_preserving); 4 is Suresh and Huynh's value.
    Real mp_alpha = 4;
    /**
     * @brief THINC-BVD (Sun, Inaba and Xiao, J. Comput. Phys. 322, 2016; Deng, Shimizu and Xiao,
     *        J. Comput. Phys. 371, 2018) after the rule of Reconstruction::WENO (orders 3, 5 and 6),
     *        TENO (orders 5 and 6), AdaptiveOrder, Limited, MP5 or PPM.
     *
     * At each face the upwind cell takes its face value either from the rule
     * or from the THINC (hyperbolic tangent) reconstruction of steepness
     * ReconstructionOptions::thinc_beta, whichever gives the cell the smaller
     * total boundary variation \f$|q^L - q^R|\f$ summed over its two faces
     * (the values of the neighbours from the same scheme). THINC reproduces a
     * jump within a cell of a monotone region and is the upwind value
     * elsewhere. The selection reads the cells -3..3 of the upwind side
     * (stencil width 4) and runs on uniform cells away from walls; next to
     * walls and on irregular cells the rule's value stands. Pencil stencils
     * only. The weights of the selected value are frozen in the
     * linearizations. After the domain-mean epsilon the THINC values
     * amplify the small oscillations a rule of order 5 or 6 leaves next to
     * discontinuities (WENO5 overshoots by 52 % after ten periods of the
     * Jiang-Shu test), so such a rule needs EpsilonScale::Fixed (the default
     * EpsilonScale::Auto resolves to it for Z, WENO-CU6, TENO and the
     * adaptive-order family) or the MP clip; order 3 and the limited
     * reconstructions take it as they are. Throws Error with other
     * reconstructions, with rules that read three cells upwind (WENO7, TENO8)
     * and with a rule of order 5 or 6 on the domain-mean epsilon without the
     * MP clip; TypeError on block stencils.
     */
    bool bvd = false;
    /// The THINC steepness \f$\beta > 0\f$ of ReconstructionOptions::bvd (1.6, Sun, Inaba and Xiao's value).
    Real thinc_beta = Real(1.6);
};

/**
 * @brief The cells an extrusion reconstruction reads.
 *
 * Both run in the index space of the grid (the reference grid of a mapped
 * geometry, see InteriorProduct) and give the same orders on smooth data.
 */
enum class ExtrusionStencil {
    /// One-dimensional rows of cells along each swept direction (dimension splitting): the reconstructions
    /// of Reconstruction, with Jiang and Shu WENO weights.
    Pencil,
    /**
     * @brief Multi-dimensional blocks of cells around the upwind cell.
     *
     * For a target \f$\sigma\f$ and direction \f$b\f$, the cells
     * \f$\sigma + b\f$ form an \f$n\f$-dimensional array. Around a cell
     * \f$C\f$ of it, the candidate \f$q_l\f$ of level \f$l\f$ is the
     * polynomial of total degree \f$2l\f$ in the index coordinates that
     * matches the average of \f$C\f$ exactly and the other cells of the
     * \f$(2l+1)^n\f$ block around \f$C\f$ in the least-squares sense
     * (\f$q_1\f$ is the constant); averages along the axes of the cells,
     * point values along the others. The face density is the polynomial at
     * the face of \f$C\f$, averaged over \f$\sigma\f$. Centered averages
     * \f$q_2\f$ of the two cells beside the face, Upwind takes \f$q_1\f$
     * of the upwind cell, and WENO3 and WENO5 the multi-resolution WENO
     * combination of \f$\{q_1, q_2\}\f$ and \f$\{q_1, q_2, q_3\}\f$
     * on the upwind cell (Zhu and Shu, J. Comput. Phys. 375, 2018), whose
     * smoothness indicators take every mixed derivative of \f$q_2\f$ and
     * \f$q_3\f$.
     * Reconstruction::WENO of order 3 or 5 with WenoWeights::Z replaces
     * their rule by the scale-invariant
     * \f$\gamma_k (1 + (\tau / (\beta_k + \epsilon))^p)\f$ with
     * \f$\tau\f$ the mean of \f$|\beta_K - \beta_k|\f$, unsquared (also in
     * \f$\beta_1\f$), and Reconstruction::TENO of order 5 applies the TENO
     * cutoff (ReconstructionOptions::teno_cutoff, sharp or smooth) to the
     * three nested candidates, keeping \f$q_1\f$; WenoWeights::JiangShu
     * with order 3 or 5 is WENO3 or WENO5. On Directional and Sector the
     * same options turn the weights into
     * \f$\lambda_s (1 + (\tau / (\sigma_s + \epsilon))^p)\f$ (Z) or the
     * TENO cutoff over the candidates (the smoothest kept), \f$\tau\f$ the
     * mean of \f$|\sigma_s - \sigma_0|\f$ over the one-sided blocks.
     * Blocks that would cross a wall are shifted inward. Above velocity
     * order 2 the fourth-order product correction takes the derivatives of
     * the density along \f$\sigma\f$ from the same polynomial.
     *
     * FaceBound and MixingRatio act on the face value and the upwind cell
     * of the block as on pencils (the face weights blended toward the upwind
     * cell, the product correction scaled; the ratio interval from the
     * cells along b). A smooth UpwindSwitch blends the blocks of both sides.
     *
     * Not supported (TypeError): forms hosted on the dual complex of a grid with walls,
     * irregular layouts (stag::AxisLayout other than UniformPrimal on a
     * bounded axis), and bounded axes with fewer than 5 cells (WENO5) or 3.
     */
    Block,
    /**
     * @brief Blocks with the directional WENO candidates of Dumbser and Käser.
     *
     * As Block, except for WENO3 and WENO5 (\f$L = 1, 2\f$): the candidates
     * are the polynomials of degree \f$2L\f$ on the central block and on
     * the \f$2n\f$ one-sided blocks shifted by \f$\pm L\f$ along each axis
     * (clamped at walls), all matching the upwind cell exactly, with weights
     * \f$\omega_s \propto \lambda_s / (\sigma_s + \epsilon)^4\f$,
     * \f$\lambda = 10^5\f$ for the central block and 1 for the others,
     * \f$\sigma_s\f$ the smoothness indicator of Block (J. Comput. Phys.
     * 221, 2007). Centered and Upwind are those of Block. The one-sided
     * blocks reach \f$2L\f$ cells past the upwind cell, so the stencil width
     * is 3 for WENO3 and 5 for WENO5. Same restrictions as Block.
     */
    Directional,
    /**
     * @brief Directional blocks with sector (corner-block) candidates.
     *
     * As Directional, with the \f$2^n\f$ sector blocks shifted by
     * \f$\pm L\f$ along every axis (clamped at walls) in place of the
     * \f$2n\f$ axis-shifted ones, as in the finite-volume TENO of Ji, Fu
     * et al. (arXiv:2105.02127, J. Comput. Phys. 2021): near a corner of a discontinuity one
     * sector lies inside the smooth region. The cells read form the
     * \f$(4L + 1)^n\f$ cube around the upwind cell; same stencil widths and
     * restrictions as Directional.
     */
    Sector
};

/**
 * @brief The epsilon scale a reconstruction family uses: ReconstructionOptions::epsilon_scale, or for
 *        EpsilonScale::Auto the scale it stands for (see there).
 *
 * EpsilonScale::Fixed for Reconstruction::WENO with WenoWeights::Z of order 5 or 7 or WenoWeights::CentralUpwind,
 * for Reconstruction::TENO and Reconstruction::AdaptiveOrder, except on ExtrusionStencil::Block and at order 3;
 * EpsilonScale::DomainMean otherwise (also for the presets and the reconstructions without an epsilon).
 */
[[nodiscard]] EpsilonScale resolved_epsilon_scale(Reconstruction reconstruction, const ReconstructionOptions& options,
                                                  ExtrusionStencil stencil = ExtrusionStencil::Pencil) noexcept;

/**
 * @brief The densities the nonlinear parts of a reconstruction read on a mapped geometry.
 *
 * Every reconstruction runs on the reference grid, on reference densities
 * \f$\alpha_C / |C|_{\text{ref}}\f$ (see InteriorProduct). The reference
 * density of a smooth physical field carries the factor \f$\det J\f$ of
 * the map: smooth on analytic and smooth polynomial maps, but on vertex
 * grids (degree-1 polynomial coordinates) it jumps from cell to cell, which
 * can make smoothness indicators see a rough field where the physical one
 * is smooth. With Physical, the smoothness indicators, the WENO epsilon
 * scale, the TENO cutoff and the indicators of the adaptive-order rules
 * and of the block and directional stencils read the physical densities
 * \f$\alpha_C / |C|_{\text{phys}}\f$, while the face values are still
 * reconstructed from (and the face bounds and mixing ratios still act on)
 * the reference densities. The epsilon gets the floor
 * \f$(10^{-10} \max |\alpha_C / |C|_{\text{phys}}|)^2\f$ over the stencil,
 * so a uniform physical state (whose indicators are rounding noise) gets
 * the linear weights. The weights
 * are those of the physical densities applied to the reference ones, so
 * the frozen linearizations, transposes and conservation are unchanged;
 * exterior data beyond a wall take the ratio
 * \f$|C|_{\text{ref}} / |C|_{\text{phys}}\f$ of the nearest cell inside.
 * With ExtrusionOptions::geometric_carrier (or a volume-form carrier) the
 * reconstruction reads the physical densities itself, so the choice has no
 * effect there.
 * Limiter decisions (Reconstruction::Limited, MP5, PPM and the
 * monotonicity-preserving clip) always read the reference densities: with
 * physical ones, a uniform state makes every slope ratio 0/0 and the limiters
 * fall to first order on the reference densities. No effect on rectilinear
 * geometries or on the centered, upwind, limited, MP5 and PPM reconstructions.
 */
enum class IndicatorSpace {
    /// Physical on vertex grids (stag::PolynomialGeometry of degree 1), Reference on every other geometry.
    Auto,
    Reference,  ///< The reference densities the reconstruction reads.
    Physical    ///< The physical densities (reference density times \f$|C|_{\text{ref}} / |C|_{\text{phys}}\f$).
};

/**
 * @brief How upwind-biased reconstructions choose the upwind side of a face.
 *
 * The upwind, WENO3 and WENO5 reconstructions at a face are
 * \f$\theta(u)\, \hat\alpha^- + (1 - \theta(u))\, \hat\alpha^+\f$, with
 * \f$\hat\alpha^\mp\f$ the reconstructions from the left and from the
 * right and \f$u\f$ the velocity component across the face. The centered
 * reconstruction does not use it.
 */
enum class UpwindSwitch {
    Sign,     ///< \f$\theta = 1\f$ for \f$u \ge 0\f$, 0 otherwise: the classical, discontinuous switch.
    Tanh,     ///< \f$\theta = \tfrac12 (1 + \tanh(u/\delta))\f$: smooth in \f$u\f$.
    Algebraic ///< \f$\theta = \tfrac12 (1 + u/\sqrt{u^2 + \delta^2})\f$: smooth, with algebraic tails.
};

/**
 * @brief A bound that the limited face values of upwind-biased reconstructions keep.
 *
 * With FaceBound::Positive the face value \f$\hat a_f\f$ that a WENO
 * reconstruction gives is blended with the upwind cell's density \f$a_u\f$ (the
 * cell on the side the sign of \f$u\f$ picks, whatever the upwind switch),
 * \f$\hat a_f \leftarrow a_u + \theta_f(\hat a_f - a_u)\f$, with the largest
 * \f$\theta_f \in [0, 1]\f$ such that \f$0 \le \hat a_f \le \kappa\, a_u\f$
 * (ExtrusionOptions::bound_kappa). Then a forward Euler step of
 * \f$\partial_t \alpha + d\, i_X \alpha = 0\f$ keeps nonnegative densities
 * nonnegative whenever \f$\kappa\, \Delta t \sum_{f\ \text{out}} u_f^+ |f| \le |c|\f$
 * in every cell \f$c\f$: the face values a cell exports never exceed
 * \f$\kappa\f$ times its content, and those it imports are not negative.
 * \f$\theta_f\f$ is computed from the form the reconstruction reads, like the
 * WENO weights, and frozen with them in the linearizations, so the transport
 * \f$w \mapsto d\, i_w \alpha\f$ with frozen weights stays linear, with an
 * exact adjoint. This is algebraic flux correction with a per-face,
 * time-step-free limiter (the low-order flux is the upwind one). The
 * face values of the upwind reconstruction keep the bound already, so only the product correction of its velocity
 * orders above 2 is limited; the centered one is not
 * upwind-biased and cannot take it.
 */
enum class FaceBound {
    None,     ///< No limiter.
    Positive, ///< \f$0 \le \hat a_f \le \kappa\, a_u\f$ for every component.
    /**
     * The interval of either sign, \f$\hat a_f\f$ between 0 and \f$\kappa\, a_u\f$: the local bounds of a 0-form.
     *
     * In \f$L_X f = i_X\, df\f$ the densities are the slopes of the 0-form \f$f\f$ along the edges, \f$a_u\f$ that
     * of the upwind edge at a vertex. With a face value between 0 and \f$\kappa\f$ times it a forward Euler step of
     * \f$\partial_t f + L_X f = 0\f$ gives a convex combination of the values of \f$f\f$ at the vertex and at its
     * upwind neighbours, so each new value lies in the range of the vertex and those neighbours, when
     * \f[ \kappa\, \Delta t \sum_b \frac{|u^b|}{h_b} \le 1 \f]
     * at every vertex, \f$h_b\f$ the length of its upwind edge along axis \f$b\f$ (a local extremum diminishing
     * scheme, on either complex, for \f$X\f$ a flux or a vector field, on mapped grids too). The transport does not
     * depend on the sign or the mean of \f$f\f$: \f$L_X(c f + s) = c\, L_X f\f$. Smooth extrema are clipped, where
     * the slope changes sign.
     *
     * On other forms, too, the bounds are those of the upwind density: on nonnegative densities that of Positive, on
     * densities of both signs \f$L_X(-\alpha) = -L_X \alpha\f$. With a MixingRatio the bound is that of the
     * carrier, as with Positive.
     */
    Monotone,
    /**
     * Monotone, widened at extrema that the grid resolves: full order on smooth 0-forms, the strict bounds at
     * fronts. For 1-forms in an InteriorProduct (0-forms in a LieDerivative) without a mixing ratio, else TypeError.
     *
     * With \f$a_{-2}, \dots, a_1\f$ the slopes of the four edges around the vertex along the axis,
     * \f$d_k = a_{k+1} - a_k\f$ their three differences (the second differences of \f$f\f$ over the edge length),
     * \f$d_{\min}\f$ and \f$d_{\max}\f$ the smallest and largest of them, and \f$s\f$ the smaller of the largest
     * rise and the largest fall along the four edges (zero where \f$f\f$ is monotone), the interval is extended on
     * both sides by \f$\kappa w\f$,
     * \f[ w = r \min\bigl(s, (2 d_{\min} - d_{\max})^+ + (d_{\min} - 2 d_{\max})^+\bigr), \f]
     * \f$r\f$ = ExtrusionOptions::ratio_relaxation. The two parts are the second difference at a smooth minimum and
     * at a smooth maximum, zero where one of the three is twice another (data that the grid does not resolve). Under
     * the time step of Monotone a new value then leaves the range of its neighbours by at most the largest
     * \f$w\, h_b\f$ over the axes, \f$r\f$ times the second difference of \f$f\f$. The bound is strict where one of
     * the four edges has no value (next to a wall without exterior values), continuous in the data, and commutes with
     * scaling and shifts as Monotone. The scheme's stencil width is at least 2.
     */
    SmoothExtrema
};

/**
 * @brief Which bounds of the ratio \f$\sigma = \alpha / \rho\f$ a mixing-ratio
 *        reconstruction keeps (see MixingRatio).
 *
 * For a face \f$f\f$ with upwind cell \f$i\f$ and downwind cell \f$j\f$ the
 * limited ratio \f$\hat\sigma_f\f$ stays in
 * \f[
 *   [m_j, M_j] \cap [\sigma_i - c\,(M_i - \sigma_i),\ \sigma_i + c\,(\sigma_i - m_i)],
 * \f]
 * an interval that always contains \f$\sigma_i\f$, with \f$c\f$ =
 * ExtrusionOptions::ratio_band. The first part keeps what cell \f$j\f$ imports
 * within its bounds, the second keeps what cell \f$i\f$ exports from pushing
 * its remaining ratio out of them. With densities kept positive
 * (FaceBound::Positive) a forward Euler step then keeps
 * \f$m_i \le \sigma_i' \le M_i\f$ under
 * \f$(1 + c)\,\kappa\, \Delta t \sum_{f\ \text{out}} u_f^+ |f| \le |c_i|\f$.
 * The bounds \f$[m_i, M_i]\f$ are:
 */
enum class RatioBounds {
    /// The smallest and largest \f$\sigma\f$ of the cell and its neighbours (RatioNeighbourhood),
    /// intersected with the global bounds: a local minimum and maximum principle,
    /// at the cost of clipping smooth extrema.
    Local,
    /// MixingRatio::lower and MixingRatio::upper: the invariant domain only, without clipping smooth
    /// extrema if the bounds lie a little outside the range of the data.
    Global,
    /// The local bounds widened by ExtrusionOptions::ratio_relaxation times the largest
    /// \f$|\sigma_{k-1} - 2\sigma_k + \sigma_{k+1}|\f$ over the cell and its two neighbours along the axis
    /// (of order \f$h^2\f$ on smooth data), then intersected with the global bounds: full order on
    /// smooth data, the global bounds everywhere.
    Relaxed,
    /**
     * The local bounds, widened only at extrema that the grid resolves, then intersected with the global
     * bounds: full order on smooth data, the strict local bounds at fronts.
     *
     * With \f$d_k = \sigma_{k-1} - 2\sigma_k + \sigma_{k+1}\f$ over the cell and its two neighbours along the
     * axis, \f$d_{\min}\f$ and \f$d_{\max}\f$ the smallest and largest of the three, and \f$s\f$ the smaller of the
     * largest rise and the largest fall between neighbours among the five cells they read,
     * \f[
     *   m_i \to m_i - r \min\bigl(s, (2 d_{\min} - d_{\max})^+\bigr), \qquad
     *   M_i \to M_i + r \min\bigl(s, (d_{\min} - 2 d_{\max})^+\bigr),
     * \f]
     * with \f$r\f$ = ExtrusionOptions::ratio_relaxation. At a smooth minimum (maximum) this is \f$r\f$ times the
     * second difference; it is zero where the five values are monotone, and where one second difference is
     * twice another (fewer than about 6 to 9 cells per wavelength). The bounds are strict in cells where one of
     * the five has no value: next to a wall without exterior values, next to a cell without carrier. They are
     * continuous in the data and follow it when it is scaled or shifted. The scheme's stencil width is
     * at least 3.
     */
    SmoothExtrema
};

/**
 * @brief The cells whose ratios bound that of a cell in every RatioBounds but RatioBounds::Global.
 *
 * The bounds hold for any choice, under the same time step: after a forward
 * Euler step the ratio of a cell lies in the range of its neighbourhood (for
 * Axis, in that of Star, since every axis has its own). A larger one clips
 * less and allows more: Axis is the strictest and the most dissipative, Star
 * (the default) the largest one whose range is that of the cells a step takes
 * from, and Block the natural choice with ExtrusionStencil::Block, Directional and
 * Sector, whose reconstructions read those cells. Cells without a positive
 * carrier and cells beyond an outflow boundary are left out; the exterior
 * values of inflow data count, on every side of the cell.
 *
 * On one-dimensional grids the three are the same. RatioBounds::Global reads
 * no neighbours.
 */
enum class RatioNeighbourhood {
    Axis,  ///< The cell and its two neighbours along the reconstruction axis.
    Star,  ///< The \f$2n + 1\f$ cells: the cell and those that share a face with it.
    Block  ///< The \f$3^n\f$ cells: the cell and those that share a vertex with it.
};

/// @brief Construction options of an ExtrusionScheme.
struct ExtrusionOptions {
    Reconstruction reconstruction = Reconstruction::Centered; ///< Face reconstruction.
    /**
     * @brief Coefficient \f$c\f$ of \f$\epsilon_b = c\, \overline{(\Delta_b \rho)^2}\f$ in the
     *        WENO weights \f$d_r / (\epsilon + \beta_r)^2\f$.
     *
     * \f$\overline{(\Delta_b \rho)^2}\f$ is the mean over the domain of the
     * squared difference of neighbouring densities along the reconstruction
     * axis \f$b\f$, computed from the form at every application. For smooth
     * data it is of order \f$h^2\f$, which keeps the design order near
     * critical points (a fixed small \f$\epsilon\f$ drops WENO3 to second
     * order there); at a discontinuity it stays far below the jump squared,
     * so the weights still switch off the stencils that cross it. It does
     * not change when the form is scaled or shifted. Larger \f$c\f$ reaches
     * the design order on coarser grids and lets more oscillation through.
     * Used by the WENO3 and WENO5 presets and by the families where
     * ReconstructionOptions::epsilon_scale is (or EpsilonScale::Auto resolves
     * to) EpsilonScale::DomainMean; ignored with EpsilonScale::Fixed.
     */
    Real weno_epsilon = 1;
    /**
     * @brief Order of the centered interpolation of the velocity to the swept cells: 2, 4 or 6.
     *
     * Above 2, the average over each swept cell of the product of velocity
     * and density is also computed to fourth order, and with order 6 on
     * pencil stencils to sixth order (from the targets two away along the
     * cell's axes and, for cells spanning two axes, the diagonal ones;
     * fourth order near walls and next to irregular cells, on block
     * stencils, with a face bound, and with MixingRatio::volume()). Near a non-periodic boundary the interpolation falls back
     * to lower orders.
     */
    int velocity_order = 2;
    /**
     * @brief Order of Reconstruction::Centered: 2, 4 or 6 (2 for every other reconstruction).
     *
     * For a centered scheme of one order throughout, set velocity_order to
     * the same value.
     */
    int centered_order = 2;
    /**
     * @brief The upwind switch of the upwind and WENO reconstructions.
     *
     * A smooth switch makes \f$i_X \alpha\f$ a smooth function of \f$X\f$
     * (useful when \f$X\f$ depends on the solution, or for Newton's method
     * on it) and blends the two one-sided reconstructions where
     * \f$|u| \lesssim \delta\f$, which is less dissipative there; both are
     * consistent, so the order is kept. The inflow and outflow sides of
     * non-periodic boundaries are still told apart by the sign of \f$u\f$.
     */
    UpwindSwitch upwind_switch = UpwindSwitch::Sign;
    /// @brief The width \f$\delta > 0\f$ of a smooth upwind switch, in units of velocity.
    Real switch_width = 0;
    /// @brief The bound the face values keep (upwind-biased reconstructions; a no-op for the upwind one at velocity order 2).
    FaceBound bound = FaceBound::None;
    /// @brief \f$\kappa \ge 1\f$ of a FaceBound: the largest ratio of a face value to its upwind density.
    Real bound_kappa = 2;
    /// @brief The bounds of a mixing-ratio reconstruction (used with a MixingRatio only).
    RatioBounds ratio_bounds = RatioBounds::Local;
    /// @brief The neighbours that every RatioBounds but RatioBounds::Global reads (used with a MixingRatio only).
    RatioNeighbourhood ratio_neighbourhood = RatioNeighbourhood::Star;
    /// @brief \f$c > 0\f$ of RatioBounds: how far an exported ratio may lie from its upwind cell's, relative to
    ///        that cell's distance to its bounds.
    Real ratio_band = 1;
    /**
     * @brief The factor of the second differences that widens the local bounds in RatioBounds::Relaxed,
     *        RatioBounds::SmoothExtrema and FaceBound::SmoothExtrema.
     *
     * With RatioBounds::SmoothExtrema at least \f$1 / (3 c)\f$, \f$c\f$ = ratio_band: the band of an exported
     * ratio then admits the face values of a parabola at its peak. With FaceBound::SmoothExtrema at least
     * \f$1 / (2 \kappa)\f$, \f$\kappa\f$ = bound_kappa, for the same reason. Below that smooth extrema are clipped.
     */
    Real ratio_relaxation = 0.5;
    /// @brief The cells the reconstruction reads: one-dimensional rows or multi-dimensional blocks.
    ExtrusionStencil stencil = ExtrusionStencil::Pencil;
    /// @brief The densities the indicators read on mapped geometries (see IndicatorSpace).
    IndicatorSpace indicators = IndicatorSpace::Auto;
    /// @brief Order and parameters of the reconstruction families (Reconstruction::WENO and Reconstruction::TENO).
    ReconstructionOptions recon = {};
    /**
     * @brief The geometric carrier: on a mapped geometry, reconstruct physical densities and move them with the
     *        physical flux (scalar \f$n\f$-forms).
     *
     * By default the extrusion runs on the reference grid: it reconstructs the reference densities
     * \f$\alpha_c / |\hat c|\f$ and moves them with the reference velocity \f$J^{-1} X\f$ (a flux \f$F\f$ divided
     * by \f$\det J\f$ at the face centre). A uniform physical density \f$c\f$ then has reference densities
     * \f$c\,|c| / |\hat c|\f$ that vary with \f$\det J\f$, and its face values differ from \f$c \det J_f\f$ by
     * the reconstruction error of \f$\det J\f$: on a jittered grid every upwind-biased rule loses the uniform
     * state by \f$O(1)\f$. With the geometric carrier the scheme reconstructs the ratio of \f$\alpha\f$ to the
     * volume form, the physical density \f$\sigma_c = \alpha_c / |c|\f$ (\f$|c|\f$ the cell integral of 1, the
     * de Rham map of the unit density, exterior cells beyond walls too), and the carrier's face value is the
     * \f$\det J\f$ the flux conversion divides by: the face value is \f$\hat\sigma_f\f$ times the physical flux
     * through the face, the flux itself for a flux velocity and \f$\operatorname{adj} J\, X = \det J\,
     * J^{-1} X\f$ integrated over the face for a vector velocity. Every reconstruction keeps a uniform
     * \f$\sigma\f$ exactly, so \f$\alpha = c\, |c|\f$ under a discretely divergence-free flux
     * (\f$d F = 0\f$) is steady to round-off for every rule, and limiters and bounds act on the physical
     * density. The formal order is that of the rule on a smooth map, as without it.
     *
     * MixingRatio::volume() takes this path whether it is set or not. Changes nothing on rectilinear geometries or
     * for forms of degree below \f$n\f$ (they keep the reference
     * path). In a cell that a wall cuts \f$|c|\f$ is the volume inside the domain, and the exterior values
     * are taken over the volume of the part outside. Supplied face values of an offset reference
     * and limiters with an offset reference on a mapped geometry need it (they are physical face densities).
     */
    bool geometric_carrier = false;
};

/**
 * @brief Mixing-ratio reconstruction of a density \f$\alpha\f$ carried by a density \f$\rho\f$.
 *
 * With a carrier the face value of \f$\alpha\f$ is
 * \f$\hat\alpha_f = \hat\rho_f\, \hat\sigma_f\f$: \f$\hat\rho_f\f$ is the face value
 * of \f$\rho\f$ with the same scheme (limited by its FaceBound), and
 * \f$\hat\sigma_f\f$ the reconstruction of the ratio \f$\sigma = \alpha / \rho\f$
 * of the cell densities, limited to the RatioBounds of the scheme. So
 * \f$i_X \alpha = \hat\sigma\, i_X \rho\f$ face by face: \f$\alpha\f$ is transported by
 * the mass flux of \f$\rho\f$, a uniform ratio is transported exactly, and
 * the ratio keeps its bounds. For compressible Euler with \f$\alpha = s\f$
 * the entropy density, the bounds \f$\rho > 0\f$ and \f$s \ge \sigma_{\min} \rho\f$ of
 * the invariant domain become positivity of \f$\rho\f$ and
 * \f$\sigma \ge \sigma_{\min}\f$; for moisture or tracers \f$\sigma\f$ is the
 * mixing ratio. With the reconstruction frozen, \f$\hat\alpha_f\f$ is a linear
 * function of \f$\alpha\f$ (weights \f$\hat\rho_f \lambda_m / \rho_m\f$ over the
 * cells \f$m\f$ of the stencil, \f$\lambda\f$ the limited weights of
 * \f$\hat\sigma_f\f$), so the linearizations keep their exact adjoints.
 *
 * The carrier is a twisted scalar \f$n\f$-form in the same space as
 * \f$\alpha\f$, held by reference and read wherever \f$\alpha\f$ is (as the
 * reference of a linearization too, at its current value), positive on
 * the cells the stencils read; cells where it is not are left out of the
 * ratio stencils.
 *
 * **The volume form as the carrier** (volume()) bounds a plain density by its
 * neighbours. The ratio is the physical density \f$\sigma_c = \alpha_c / |c|\f$
 * and the carrier's face value is 1: nothing is stored, reconstructed or
 * bounded for it. The flux of the carrier is that of the volume, so with
 * \f$F\f$ the flux of \f$X\f$ a forward Euler step keeps
 * \f[
 *   m_i \le \frac{\alpha_i'}{\mu_i'} \le M_i, \qquad \mu_i' = |c_i| - \Delta t\, (dF)_i,
 * \f]
 * under \f$(1 + c)\, \Delta t \sum_{f\ \text{out}} u_f^+ |f| \le |c_i|\f$ (\f$c\f$ =
 * ExtrusionOptions::ratio_band, RatioBounds). Under a discretely
 * divergence-free flux \f$\mu_i' = |c_i|\f$ and this is a local minimum and
 * maximum principle for the density itself; elsewhere the density still grows
 * and falls by compression and expansion, which no bound may remove, and
 * nothing else changes it out of its neighbours' range. A uniform density
 * under a divergence-free flux is steady for every reconstruction. On a
 * mapped geometry the operator runs on the path of
 * ExtrusionOptions::geometric_carrier, whether it is set or not: the density
 * is the physical one and the flux the physical flux, with the restrictions of
 * that path. A FaceBound has nothing to act on (lower = 0 keeps the
 * density nonnegative), and with velocity order 6 the product correction is of
 * fourth order, as with a face bound. Of Reconstruction::Upwind only that correction is limited: the face values
 * keep the bounds by themselves. With an offset ReferenceState the deviation from it is reconstructed and the whole
 * density bounded.
 *
 * **Cells cut by walls** (twisted \f$n\f$-forms on the dual complex of a grid with walls). The product is the
 * extrusion of the scheme without a carrier, with its fluxes clipped by RatioLimitedFlux: the ratio of a cut cell is
 * its content over the carrier that it holds inside the domain. What passes the walls (WallFlux) counts in the bounds,
 * but it is no value of the result; \f$d\f$ of the product alone treats the walls as closed. LieDerivative adds it, and the
 * steps that keep the ratios in their range are those with it. The vector field has to be a flux, and the exterior
 * values of the form need those of the carrier. In a composed operator the product
 * is one step where the ghost layers reach its whole stencil (up to 8 in 2D) and otherwise a graph of its own, compiled
 * like the one around it; InteriorProduct::with_carrier() puts its steps into the graph around it, with any stencil
 * width that the extrusion takes.
 */
struct MixingRatio {
    const Form* carrier = nullptr;                               ///< The density \f$\rho\f$, or null (no mixing ratio).
    Real lower = -std::numeric_limits<Real>::infinity();         ///< Global lower bound of \f$\sigma\f$.
    Real upper = std::numeric_limits<Real>::infinity();          ///< Global upper bound of \f$\sigma\f$.
    bool volume_form = false;                                    ///< The volume form is the carrier (volume()).

    /**
     * @brief A mixing ratio whose carrier is the volume form: bounds of the density \f$\alpha_c / |c|\f$ itself.
     * @param lower Global lower bound of the density, on top of the local bounds (0 for a nonnegative one).
     * @param upper Global upper bound.
     */
    [[nodiscard]] static MixingRatio volume(Real lower = -std::numeric_limits<Real>::infinity(),
                                            Real upper = std::numeric_limits<Real>::infinity()) noexcept
    {
        return MixingRatio{nullptr, lower, upper, true};
    }
    /// @brief True with a carrier, a form or the volume form.
    [[nodiscard]] bool active() const noexcept { return carrier != nullptr || volume_form; }
};

/// @brief How the face values of a reference state are obtained (see ReferenceState). Never upwind-biased.
enum class ReferenceFace {
    /// The centered reconstruction of the reference's cell densities (Reconstruction::Centered on pencils) of
    /// order ReferenceState::face_order (the average of the two cells beside the face for order 2), with the
    /// same velocity interpolation and product correction as the scheme. Single valued whatever the upwind side. For a ratio reference the face ratio is the quotient
    /// of the centered face densities of ReferenceState::form and ReferenceState::carrier.
    Centered,
    /// Read from ReferenceState::face_values, one number per face: the face density \f$r_f\f$ of an offset
    /// reference, or the face ratio \f$\sigma_{\mathrm{ref},f}\f$ of a ratio reference. For \f$n\f$-forms
    /// only (other degrees have several swept axes per target). Use it for face values a discrete
    /// equilibrium asks for, such as the secant ratio \f$-\delta B_\rho / \delta B_S\f$ of a stratified rest
    /// state, which no reconstruction of the cell values gives.
    Supplied
};

/**
 * @brief A reference (equilibrium) state whose deviation an extrusion reconstruction reads.
 *
 * **Offset reference** (ReferenceState::carrier null). With a reference \f$\alpha_{\mathrm{ref}}\f$ the face
 * density of \f$\alpha\f$ is
 * \f[
 *   \hat a_f = r_f + \sum_m \lambda_m(w)\, w_m, \qquad w = \alpha - \alpha_{\mathrm{ref}},
 * \f]
 * with \f$\lambda(w)\f$ the weights of the scheme's reconstruction computed from the deviation (its WENO
 * scale included) and \f$r_f\f$ the face density of the reference (ReferenceFace). Without limiters this is
 * \f$i_X \alpha = i_X^{\mathrm{scheme}}(\alpha - \alpha_{\mathrm{ref}}) + i_X^{\mathrm{centered}}\,
 * \alpha_{\mathrm{ref}}\f$, and the exterior values of the deviation (inflow data) are those of
 * \f$\alpha\f$ minus those of the reference (zero where the reference has none). So:
 *
 * - every \f$\alpha = \alpha_{\mathrm{ref}} + c\,\mu\f$, with \f$\mu\f$ a form of constant density along the
 *   reconstruction axes (density 1 in every cell for \f$n\f$-forms) and \f$c\f$ any number, has the face
 *   densities \f$r_f + c\f$ exactly, from either upwind side: one stored state balances every member of
 *   that family (every level of a lake at rest with \f$\alpha_{\mathrm{ref}}\f$ the depth below a flat
 *   surface);
 * - at \f$\alpha = \alpha_{\mathrm{ref}} + \delta p\f$ the face densities differ from \f$r_f\f$ by exactly
 *   \f$\delta\f$ times those of \f$p\f$ (the weights are scale invariant), so a rest state perturbed by
 *   \f$\delta\f$ moves by \f$O(\delta)\f$ whatever the scheme;
 * - the nonlinear weights see the deviation only, so a smooth perturbation of a rough reference keeps the
 *   scheme's order.
 *
 * With ReferenceFace::Supplied the reference's part is \f$r_f\f$ times the transport of the unit density
 * (\f$i_X^{\mathrm{centered}} \mu\f$): the face value times the velocity interpolated to the face.
 *
 * **Ratio reference** (ReferenceState::carrier set, with a MixingRatio of carrier \f$\rho\f$; twisted scalar
 * \f$n\f$-forms). The reference is the ratio \f$\sigma_{\mathrm{ref}} = \alpha_{\mathrm{ref}} /
 * \rho_{\mathrm{ref}}\f$ (cell by cell) with the face ratio \f$\sigma_{\mathrm{ref},f}\f$ (ReferenceFace),
 * and
 * \f[
 *   w_m = \alpha_m - \sigma_{\mathrm{ref},m}\, \rho_m, \qquad
 *   i_X \alpha = \sigma_{\mathrm{ref},f}\, i_X^{\mathrm{scheme}} \rho + i_X^{\mathrm{scheme}} w
 * \f]
 * face by face: the face ratio is \f$s_f = \sigma_{\mathrm{ref},f} + \hat w_f / \hat\rho_f\f$, with
 * \f$\hat\rho_f\f$ the carrier's face density from the same scheme. The offset \f$\sigma_{\mathrm{ref}}\rho\f$
 * follows the live carrier. Every \f$\alpha = (\sigma_{\mathrm{ref}} + c)\rho\f$ is transported as
 * \f$(\sigma_{\mathrm{ref},f} + c)\f$ times the carrier's flux, for any carrier and any \f$c\f$ (exactly for the
 * linear reconstructions and the scale-invariant WENO weights; the deviation is zero at \f$c = 0\f$ for every
 * rule). A rest state of a model whose balance asks for a face ratio (a stratified atmosphere, the buoyancy of
 * thermal shallow water) is balanced when that ratio is \f$\sigma_{\mathrm{ref},f}\f$, whatever face densities
 * the scheme gives the carrier. With both bounds of the MixingRatio infinite the ratio is not limited
 * (ExtrusionOptions::ratio_bounds is not read; unlike a mixing ratio without a reference, so that the default
 * keeps the scheme's order). The exterior values of \f$w\f$ are those of \f$\alpha\f$
 * minus \f$\sigma_{\mathrm{ref}}\rho\f$ from the exterior values of the three other forms, which must then
 * have them.
 *
 * **Limiters with a reference** (on pencil and block stencils). The limiters
 * bound the face values of the total, not of the deviation, and their low-order values are balanced:
 *
 * - FaceBound::Positive with an offset reference: the low-order value is the upwind deviation carried to the
 *   face, \f$a_L = r_f + w_u\f$, clamped into \f$[0, \kappa\, a_u]\f$ (\f$a_u = \alpha_u\f$ the upwind
 *   total density), and the face value \f$r_f + \hat w_f\f$ is blended toward it by the largest
 *   \f$\theta \in [0, 1]\f$ that keeps it in that interval. With \f$\alpha_{\mathrm{ref}} = -b\f$ (a lake
 *   over the bottom \f$b\f$) this is the hydrostatic reconstruction of Audusse et al. (SIAM J. Sci. Comput.,
 *   2004), \f$h_L = \max(0, \eta_u - b_f)\f$. The positivity proof of FaceBound only uses
 *   \f$0 \le \hat a_f \le \kappa\, a_u\f$, so it stands; at an equilibrium nothing is blended unless the clamp
 *   acts (a face above the water). The upwind reconstruction is limited too, since \f$r_f + w_u\f$ need not
 *   lie in the bounds.
 * - FaceBound::Monotone and FaceBound::SmoothExtrema with an offset reference: the same with the interval of either
 *   sign, between 0 and \f$\kappa\, a_u\f$ (widened by the differences of the total slopes). In
 *   \f$L_X f = i_X\, df\f$ with the reference \f$f_{\mathrm{ref}}\f$ the slopes are those of \f$f\f$ itself, so
 *   its new values stay in the range of their neighbours, while \f$f_{\mathrm{ref}} + c\f$ keeps the
 *   transport of the reference wherever its centered slopes at the vertices lie in the interval.
 *
 *   Forms of every degree take these bounds, component by component; below degree \f$n\f$ each swept
 *   axis has its own face value \f$r_f\f$ of the reference. On block stencils of a grid with walls those are
 *   of order 2 (ReferenceState::face_order).
 * - Bounds of a ratio reference (a finite MixingRatio::lower or MixingRatio::upper turns them on, with the
 *   RatioBounds of the scheme): the bounds stay bounds of the ratio \f$\sigma = \alpha / \rho\f$ itself (the
 *   deviation obeys no maximum principle). The clip toward the admissible interval starts from the balanced
 *   ratio \f$\sigma_{\mathrm{ref},f} + (\sigma_u - \sigma_{\mathrm{ref},u})\f$ where that lies in it, from the
 *   upwind ratio \f$\sigma_u\f$ otherwise; the interval always holds \f$\sigma_u\f$, so the proof of the
 *   mixing ratio stands. Local bounds keep a rest state where the reference ratio is monotone along the axis
 *   and its face value lies between its neighbours (true for centered faces of order 2 and for the secant);
 *   at an extremum of the reference use RatioBounds::SmoothExtrema (if the grid resolves it),
 *   RatioBounds::Relaxed or RatioBounds::Global. FaceBound::Positive then
 *   bounds the carrier's face values, as without a reference.
 * - Bounds of the whole density (MixingRatio::volume()) with an offset reference, always on: the same with the densities
 *   of the reference as its ratios. The face value is clipped into the range of the neighbours' densities from
 *   \f$r_f + w_u\f$ where that lies in it, and the product correction is that of the whole density. The remarks on
 *   extrema of the reference hold here for \f$\alpha\f$ itself: over a hilly bottom a lake at rest keeps its face
 *   values with RatioBounds::SmoothExtrema and ExtrusionOptions::ratio_relaxation = 1, or RatioBounds::Global.
 *
 * A limited face value is written as weights over the deviation plus a constant per face, both frozen
 * together: the linearization is the frozen weights (the linear part), the constant goes into the lift, and
 * the derivative in the vector field (InteriorProduct::approximate_jacobian_left) carries both. The two
 * parts are then computed in one pass, and with velocity order 6 the product correction stays fourth order
 * (as with every limiter). On block stencils (Block, Directional, Sector) the block's face value and its
 * product terms get the same constants: the reference's face value and, for an offset reference, the
 * difference of its face values at the neighbours along each product axis (its centered correction); for a
 * ratio reference the reference's face ratio times the carrier's terms.
 *
 * For densities in cells cut by walls (twisted scalar \f$n\f$-forms and a flux as the vector field) FaceBound::Positive
 * and the bounds of a ratio clip the
 * whole flux of the unlimited product with the reference, as RatioLimitedFlux does without one (see MixingRatio):
 * between zero and \f$\kappa\f$ times the density that leaves, or in the interval of the ratio, what passes the walls
 * included. Where FaceBound::Positive reduces a face value of the carrier, the deviation there is blended toward its upwind
 * value by the same factor, as in the kernel on whole cells. The product is then a graph of statements, with the
 * derivatives of the active branch in both arguments.
 *
 * The structure the extrusion keeps for any face values (\f$d L_X = L_X d\f$, conservation of
 * \f$n\f$-forms, \f$L_X f = i_X df\f$) is kept. A reference is useful where a rest state is balanced by
 * its face values; see the user guide (well-balanced reconstruction) for which states need one.
 */
struct ReferenceState {
    /// \f$\alpha_{\mathrm{ref}}\f$, a form in the space of \f$\alpha\f$ without natural boundary data, held
    /// by reference and read at its current value; null for no reference.
    const Form* form = nullptr;
    ReferenceFace face = ReferenceFace::Centered; ///< How the face values of the reference are obtained.
    /// \f$\rho_{\mathrm{ref}}\f$ of a ratio reference, in the space of \f$\alpha\f$ and positive in every cell
    /// (and on the faces with ReferenceFace::Centered), held by reference; null for an offset reference.
    const Form* carrier = nullptr;
    /// The face values with ReferenceFace::Supplied: a form in the range space of the interior product
    /// (twisted scalar \f$(n-1)\f$-forms) used as an array, its value on each face being the number \f$r_f\f$
    /// or \f$\sigma_{\mathrm{ref},f}\f$ itself (not multiplied by the measure of the face). Cells cut by walls have no
    /// face in the wall: what leaves there is extrapolated from the fluxes of the faces inside, and what enters is the
    /// exterior value of ReferenceState::form. Held by reference.
    const Form* face_values = nullptr;
    /// Order of the centered face values with ReferenceFace::Centered: 2, 4 or 6 (see Reconstruction::Centered).
    /// At rest the order does not matter; in motion the reference is carried with these face values, so they
    /// cap the order of a smooth perturbation. The topology's stencil width must hold face_order / 2 cells.
    int face_order = 2;
    /// With an offset reference on scalar \f$n\f$-forms on pencils (rectilinear grids, or a mapped geometry with
    /// ExtrusionOptions::geometric_carrier, no cut cells): one pass of the kernel over the deviation that adds the
    /// reference's face values, cached while the reference does not change, instead of a second interior product
    /// of the reference. The two agree to round-off; false keeps the two-pass composition (for comparisons).
    bool single_pass = true;
};

/**
 * @brief The extrusion interior product of Mullen, Memari, de Goes and Desbrun.
 *
 * In "Discrete Lie advection of differential forms" (Found. Comput. Math.,
 * 2011) the interior product of a \f$k\f$-form is defined through the
 * extrusion of a \f$(k-1)\f$-cell \f$\sigma\f$ along the flow of \f$X\f$:
 * \f$\int_\sigma i_X \alpha = \frac{d}{dt}\big|_{t=0} \int_{E_X(\sigma, t)} \alpha\f$.
 * On a structured grid the extrusion is split by dimension. For each axis
 * \f$b\f$ that \f$\sigma\f$ does not span, the \f$k\f$-cells \f$\sigma + b\f$
 * form a row of finite volumes with \f$\sigma\f$ as the face between two of
 * them, and
 * \f[
 *   (i_X \alpha)(\sigma) = \sum_{b \notin \sigma} (-1)^{m_b}\, |\sigma|\, u^b(\sigma)\, \hat\alpha_b(\sigma),
 * \f]
 * where \f$m_b\f$ is the position of \f$b\f$ among the axes of
 * \f$\sigma + b\f$, \f$u^b\f$ is the velocity component averaged to the
 * centre of \f$\sigma\f$, and \f$\hat\alpha_b\f$ is the density
 * \f$\alpha / |\sigma + b|\f$ reconstructed at \f$\sigma\f$. The reconstruction
 * is the only free choice: Reconstruction::Centered gives a bilinear,
 * second-order centered scheme; the upwind and WENO reconstructions give
 * the upwind finite-volume fluxes of the paper.
 *
 * On a non-periodic grid the cells beyond the boundary hold the exterior
 * values of the forms (Form::set_exterior_values(), zero unless set). The
 * upwind and WENO reconstructions read them on the upwind side of a face
 * only: they are inflow data. Stencils that would read beyond the boundary
 * on the downwind side fall back to what stays inside: the WENO5
 * substencils that do (linear weights renormalized), then WENO3's linear
 * extrapolation from the upwind side, then the upwind cell. WENO of order 7
 * and more goes down to the candidates of order 5 also where the form has no
 * exterior values and fewer than three upwind cells lie inside. The centered
 * reconstruction reads the cells on both sides of every face. The velocity
 * interpolation reads the exterior values of X on both sides; without them
 * it falls back to lower orders near the boundary.
 *
 * Works for straight and twisted forms of every degree \f$k \ge 1\f$ on
 * either grid mapping, scalar or bundle-valued, with \f$X\f$ given as a flux
 * (twisted \f$(n-1)\f$-form) or a straight vector-valued 0-form.
 */
class ExtrusionScheme final : public InteriorScheme {
public:
    /// @brief Construction options.
    using Options = ExtrusionOptions;

    /// @brief A scheme with @p options.
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> create(Options options);

    /// @brief Shorthand for the centered reconstruction of order @p order (2, 4 or 6, see Reconstruction::Centered).
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> centered(int velocity_order = 2, int order = 2);

    /// @brief Shorthand for the first-order upwind reconstruction.
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> upwind(int velocity_order = 2);

    /// @brief Shorthand for a WENO reconstruction of order 3 or 5.
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> weno(int order = 5, Real epsilon = 1,
                                                                     int velocity_order = 2);

    /// @brief Shorthand for the WENO family (Reconstruction::WENO) of order 3, 5 or 7 with the weight rule
    ///        @p weights (default parameters, EpsilonScale::Auto), or order 6 with WenoWeights::CentralUpwind;
    ///        @p epsilon is ExtrusionOptions::weno_epsilon (used where the scale resolves to the domain mean).
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> weno(int order, WenoWeights weights, Real epsilon = 1,
                                                                     int velocity_order = 2);

    /// @brief Shorthand for Reconstruction::TENO of order 5, 6 or 8 with the cutoff @p cutoff (published
    ///        parameters, EpsilonScale::Auto, which is the fixed epsilon for TENO; @p epsilon, the domain-mean
    ///        coefficient, then has no effect).
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> teno(int order = 5,
                                                                     TenoCutoff cutoff = TenoCutoff::Sharp,
                                                                     Real epsilon = 1, int velocity_order = 2);

    /// @brief Shorthand for Reconstruction::AdaptiveOrder with the scheme @p scheme (published parameters,
    ///        EpsilonScale::Auto, which is the fixed epsilon for these schemes; @p epsilon, the domain-mean
    ///        coefficient, then has no effect).
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> adaptive_order(
        AdaptiveOrderScheme scheme = AdaptiveOrderScheme::WenoAO, Real epsilon = 1, int velocity_order = 2);
    /// @brief Shorthand for Reconstruction::Limited with the slope limiter @p limiter.
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> limited(
        SlopeLimiter limiter = SlopeLimiter::MonotonizedCentral, int velocity_order = 2);
    /// @brief Shorthand for Reconstruction::MP5 with \f$\alpha\f$ = @p alpha.
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> mp5(Real alpha = 4, int velocity_order = 2);
    /// @brief Shorthand for Reconstruction::PPM.
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> ppm(int velocity_order = 2);

    /// @brief The options in use.
    [[nodiscard]] const Options& options() const noexcept { return options_; }

    /**
     * @brief `extrusion-centered` (`extrusion-centered4` and `extrusion-centered6` for orders 4 and 6),
     *        `extrusion-upwind`, `extrusion-weno3`,
     *        `extrusion-weno5`, or for the WENO family `extrusion-weno<order>-<weights>`
     *        (`jiang-shu`, `z`, `z-plus`, `central-upwind`; `z` gains `-p<p>` for \f$p \ne 2\f$, `z-plus`
     *        `-lambda<lambda>` for a set \f$\lambda\f$), for TENO `extrusion-teno<order>` (then `-smooth`,
     *        `-s<s>` for a steepness other than 4, `-adaptive`, `-ct<C_T>` for a set cutoff), for the
     *        adaptive-order family `extrusion-weno-ao5` or `extrusion-cweno-z5` (then `-p<p>` for
     *        \f$p \ne 2\f$, `-hi<gamma_Hi>` and `-lo<gamma_Lo>` for set
     *        linear weights), `-c<C>` and
     *        `-q<q>` for set smoothness-measure parameters, `-mp` for the MP clip (then `-alpha<alpha>` for
     *        \f$\alpha \ne 4\f$), and `-eps<epsilon>` or `-dm` where the epsilon differs from the
     *        rule's automatic choice (resolved_epsilon_scale() with EpsilonScale::Auto and the default
     *        `fixed_epsilon`): `-eps<epsilon>` for EpsilonScale::Fixed where the rule would take the
     *        domain mean or with another `fixed_epsilon`, `-dm` for EpsilonScale::DomainMean where the rule
     *        would take the fixed epsilon (so `extrusion-weno5-z` has the fixed \f$10^{-40}\f$ and
     *        `extrusion-weno5-jiang-shu` the domain mean); `extrusion-limited-<limiter>`
     *        (`mc`, `koren`, `superbee`; on blocks `barth-jespersen`), `extrusion-mp5` (then `-alpha<alpha>`) or
     *        `extrusion-ppm`; with `-u4` or `-u6` appended for a velocity order above 2,
     *        `-tanh` or `-algebraic` for a smooth upwind switch, `-block` or `-directional` for
     *        block stencils, and `-geometric` for the geometric carrier.
     */
    [[nodiscard]] std::string name() const override;
    [[nodiscard]] bool supports(VectorRepresentation x, const FormType& form,
                                const GridMapping& mapping) const override;
    [[nodiscard]] bool is_bilinear() const noexcept override;
    [[nodiscard]] bool is_linear_in_form() const noexcept override;
    /**
     * @brief True for the reconstructions whose face densities are differentiable functions of the cell
     *        densities, without a face bound: centered, upwind, and the families Reconstruction::WENO (every
     *        weight rule), Reconstruction::TENO with TenoCutoff::Smooth (without
     *        ReconstructionOptions::adaptive_cutoff) and Reconstruction::AdaptiveOrder, all with
     *        EpsilonScale::Fixed and without the MP clip or THINC-BVD; on pencils and on the block stencils
     *        (ExtrusionStencil::Block, Directional, Sector) alike.
     *
     * The absolute values in the global indicators \f$\tau\f$ of the Z-type rules are differentiable away from
     * a set of measure zero, like the upwind side in \f$X\f$. Not differentiable: the WENO3 and WENO5
     * presets and EpsilonScale::DomainMean by themselves (the epsilon depends on the densities of the whole
     * axis: InteriorProduct::has_dense_jacobian_right() carries that dependence), the sharp and adaptive TENO cutoffs, the limiters
     * (Reconstruction::Limited on pencils and blocks with every BlockLimiter, MP5, PPM, the MP clip), THINC-BVD
     * (a selection) and face bounds. InteriorProduct::derivative_in_form() still gives the derivative of the
     * branch the data select for all of them.
     */
    [[nodiscard]] bool is_differentiable_in_form() const noexcept override;
    [[nodiscard]] int stencil_width() const noexcept override;

private:
    explicit ExtrusionScheme(Options options) : options_(options) {}
    Options options_;
};

class InteriorProductAdjoint;

/**
 * @brief The interior product \f$(X, \alpha) \mapsto i_X \alpha\f$, \f$\Lambda^k \to \Lambda^{k-1}\f$.
 *
 * Bilinear in the vector field \f$X\f$ (left argument) and the form
 * \f$\alpha\f$ (right argument). \f$X\f$ is a twisted \f$(n-1)\f$-form
 * (a flux) or a straight vector-valued 0-form, see representation_of().
 *
 * The scheme is a required argument with no default.
 *
 * On a structured mapped geometry (stag::GridMappedGeometry) the extrusion
 * runs on the reference grid, since cochains do not change under the
 * pull-back and \f$\Phi^*(i_X \alpha) = i_{\hat X} \Phi^* \alpha\f$:
 * densities are cochains over reference measures, a vector 0-form gives
 * \f$\hat X = J^{-1} X\f$ at its points (at the extended boundary vertices
 * on the wall, at the exterior points outside it), and a flux gives
 * \f$\hat u^b = \pm F / (|\hat f| \det J)\f$ with \f$\det J\f$ at the face
 * centre (second order whatever the velocity order). The operators built on
 * it (LieDerivative, the adjoint fiber term) follow; the gradient fiber term
 * needs VelocityGradient, which is not implemented on mapped geometries yet.
 */
class InteriorProduct final : public BilinearOperator {
public:
    /**
     * @brief Build \f$i_X\f$.
     * @param vector_space Space holding \f$X\f$: twisted scalar \f$(n-1)\f$-forms
     *                     or straight vector-valued 0-forms.
     * @param form_space   Space of \f$k\f$-forms, \f$k \ge 1\f$.
     * @param scheme       Discretization.
     * @throws TypeError if @p vector_space cannot hold a vector field, the
     *         scheme does not support the types, or it has FaceBound::SmoothExtrema and
     *         @p form_space does not hold 1-forms.
     */
    [[nodiscard]] static std::shared_ptr<const InteriorProduct>
    create(SpacePtr vector_space, SpacePtr form_space, std::shared_ptr<const InteriorScheme> scheme);

    /**
     * @brief Build \f$i_X\f$ with a mixing-ratio reconstruction of the form (see MixingRatio).
     * @throws TypeError unless @p form_space holds twisted scalar \f$n\f$-forms,
     *         the carrier is in @p form_space (or is the volume
     *         form, MixingRatio::volume(); not both), and the scheme is an
     *         upwind-biased ExtrusionScheme; in cells cut by walls also unless @p vector_space holds fluxes,
     *         twisted scalar \f$(n-1)\f$-forms.
     */
    [[nodiscard]] static std::shared_ptr<const InteriorProduct>
    create(SpacePtr vector_space, SpacePtr form_space, std::shared_ptr<const InteriorScheme> scheme,
           MixingRatio mixing_ratio);

    /**
     * @brief Build \f$i_X\f$ whose reconstruction reads the deviation from a reference state (see ReferenceState).
     *
     * With a reference the map \f$\alpha \mapsto i_X \alpha\f$ is affine: is_linear_in_right() is false,
     * fix_left() throws, linearization() is its linear part (the weights frozen at the deviation) and
     * linearization_lift() the rest.
     *
     * @throws TypeError if @p scheme is not an ExtrusionScheme, if it has a FaceBound on densities on a mapped
     *         geometry without ExtrusionOptions::geometric_carrier, FaceBound::Positive on densities in cells cut by
     *         walls with a vector field that is not a flux, or a FaceBound on block stencils of a grid with walls below
     *         degree \f$n\f$ with ReferenceState::face_order other than 2, if the reference is not in @p form_space or has
     *         natural boundary data, or if
     *         ReferenceState::carrier is set (a ratio reference needs the overload with a MixingRatio); and for
     *         the face values as the overload with a MixingRatio. A null ReferenceState::form gives the operator
     *         without a reference.
     */
    [[nodiscard]] static std::shared_ptr<const InteriorProduct>
    create(SpacePtr vector_space, SpacePtr form_space, std::shared_ptr<const InteriorScheme> scheme,
           ReferenceState reference);

    /**
     * @brief Build \f$i_X\f$ with a mixing ratio and a reference state: a ratio reference when
     *        ReferenceState::carrier is set (see ReferenceState).
     *
     * A null carrier of @p mixing_ratio gives the overload with a reference only, a null ReferenceState::form
     * the overload with a mixing ratio only. With both, any ExtrusionScheme (the centered one too) on pencils or
     * blocks; with a finite bound of the ratio (limited, see ReferenceState) an upwind-biased one.
     *
     * @throws TypeError as the two overloads, if the carrier of the mixing ratio is the volume form (not
     *         implemented yet with a reference), and if ReferenceState::carrier is set without a mixing ratio or
     *         is not in @p form_space, if a mixing ratio comes with an offset reference, if the bounds of the
     *         mixing ratio are finite with the centered reconstruction, if
     *         the scheme has a FaceBound while both bounds are infinite (it bounds the carrier's face values,
     *         which only matters with bounds of the ratio), or for
     *         ReferenceFace::Supplied on degrees other than \f$n\f$, without face values, or with face values not
     *         in range(); and for face values given with ReferenceFace::Centered.
     */
    [[nodiscard]] static std::shared_ptr<const InteriorProduct>
    create(SpacePtr vector_space, SpacePtr form_space, std::shared_ptr<const InteriorScheme> scheme,
           MixingRatio mixing_ratio, ReferenceState reference);

    /**
     * @brief The frozen extrusion \f$E(s, \omega; w, \beta)\f$ as a node of
     *        expression graphs, or one of its partial transposes.
     *
     * \f$E(s, \omega; w, \beta)\f$ extrudes \f$\beta\f$ by the velocity
     * \f$w\f$ with the upwind side read from \f$s\f$ and the
     * reconstruction weights from \f$\omega\f$, so that
     * \f$i_X \alpha = E(X, \alpha; X, \alpha)\f$ (without data),
     * linearization(X, alpha) is \f$\beta \mapsto E(X, \alpha; X, \beta)\f$
     * and approximate_jacobian_left(X, alpha) with the sign switch is
     * \f$w \mapsto E(X, \alpha; w, \alpha)\f$. It is bilinear in
     * \f$(w, \beta)\f$, and reads neither their exterior values nor
     * natural data (its value is the part linear in them); \f$s\f$ brings
     * its exterior values (the upwind side at the boundary) and
     * \f$\omega\f$ its own (the weights next to it).
     *
     * Derivatives: exact in \f$w\f$, \f$\beta\f$ (and the weight
     * \f$y\f$ of the transposes); in \f$\omega\f$ the derivative of the
     * weights, exact for the differentiable rules and of the active
     * branch for the piecewise-smooth ones, with the chain rule through an
     * epsilon of EpsilonScale::DomainMean (then dense); in \f$s\f$ zero,
     * the derivative of the active branch, with the sign switch, and with a
     * smooth switch the exact derivative
     * \f$\sum_r c_r(w)\, \theta'(u_r)\, (\lambda^L_r - \lambda^R_r)\cdot\beta_r\,
     * \partial_s u_r\f$ over the targets \f$r\f$ of the product correction
     * (\f$c_r\f$ the velocity coefficient of target \f$r\f$, \f$u_r\f$ its
     * side velocity, \f$\lambda^{L,R}_r\f$ the weights of the two sides).
     * With a face bound the weights are those of the bounded face values, and
     * the clip \f$\theta\f$ of the product correction reads the side
     * velocities: the derivative in \f$s\f$ is that of the active branch of
     * the clip.
     * Linearization::Approximate drops
     * the derivatives in \f$s\f$ and \f$\omega\f$ (Picard). Second
     * derivatives: every pair. Values, transposes and derivatives are all
     * gradients of derivatives of the one scalar \f$\langle y, E \rangle\f$,
     * whose statements the generated kernels run.
     *
     * Block, directional and sector stencils on a grid with a non-periodic
     * axis are the exception: a hand-written kernel evaluates them, with no
     * derivative in \f$s\f$ of a smooth switch, none in \f$\omega\f$ with an
     * epsilon of EpsilonScale::DomainMean, and the second derivatives of the
     * inputs whose first derivatives exist.
     *
     * frozen_apply() of linearization(), of approximate_jacobian_left() with
     * the sign switch and of their pairing adjoints lowers to these nodes, so
     * that their coefficients are differentiable.
     *
     * With a mixing ratio the node has a fifth input,
     * the carrier \f$\rho\f$: \f$E(s, \omega; w, \beta; \rho)\f$ extrudes
     * \f$\beta\f$ with the face ratios of \f$\omega\f$ over
     * \f$\rho\f$ (their weights, the carrier's face values, the clips of
     * the product correction all read from \f$s\f$, \f$\omega\f$ and
     * \f$\rho\f$), so that \f$i_X \alpha = E(X, \alpha; X, \alpha; \rho)\f$
     * with \f$\rho\f$ the carrier. Its derivatives in \f$s\f$ (the clips of
     * the product correction read the side velocities), \f$\omega\f$ and
     * \f$\rho\f$ and every second derivative are those of the active branch
     * (the upwind sides, the carrier's face bound, the clip of the face
     * ratio into its interval and the interval's minima and maxima, the
     * clips of the product correction).
     * With the volume form as the carrier (MixingRatio::volume()) there is no fifth
     * input.
     *
     * @throws TypeError with a reference state, and with a mixing ratio on
     *         cells that walls cut.
     */
    [[nodiscard]] NaryPtr frozen_extrusion(FrozenExtrusionPart part = FrozenExtrusionPart::Value) const;

    /**
     * @brief \f$i_X \alpha\f$ with a mixing ratio, its carrier \f$\rho\f$
     *        an input of the graph: the node
     *        \f$E(X, \alpha; X, \alpha; \rho)\f$ of frozen_extrusion().
     *
     * The interior product itself holds its carrier (MixingRatio::carrier)
     * and has no derivative in it; this node has the derivative in
     * \f$\rho\f$ too (of the active branch, as in \f$\alpha\f$). Its
     * value is \f$i_X \alpha\f$ with the carrier \f$\rho\f$ without
     * data: it reads no exterior values of the form in the place of
     * \f$\beta\f$ (see frozen_extrusion()).
     * @throws TypeError without a stored carrier or with a reference state.
     */
    [[nodiscard]] Expr with_carrier(const Expr& X, const Expr& alpha, const Expr& carrier) const;

    /// @brief The mixing-ratio reconstruction (inactive without one, see MixingRatio::active()).
    [[nodiscard]] const MixingRatio& mixing_ratio() const noexcept;

    /// @brief The reference state (a null form without one).
    [[nodiscard]] const ReferenceState& reference() const noexcept;

    /// @brief How the vector field is represented.
    [[nodiscard]] VectorRepresentation representation() const noexcept;

    /**
     * @brief The adjoint \f$(X, \beta) \mapsto i_X^\dagger \beta\f$.
     *
     * \f$\beta\f$ lives in `range()->dual_space()` and the result in
     * `right()->dual_space()`, with
     * \f$\langle i_X \alpha, \beta \rangle = \langle \alpha, i_X^\dagger \beta \rangle\f$
     * for all \f$X, \alpha, \beta\f$, to round-off.
     *
     * @throws TypeError if the scheme is not bilinear; use
     *         `linearization(X, alpha)->pairing_adjoint()` instead.
     */
    [[nodiscard]] std::shared_ptr<const InteriorProductAdjoint> adjoint() const;

    /**
     * @brief The operator \f$\alpha \mapsto i_X \alpha\f$, assembled from the stencil.
     *
     * Holds @p X by reference and reassembles its cached matrix when @p X
     * changes. With the upwind reconstruction the upwind side follows the
     * sign of @p X.
     * @throws TypeError if the scheme is not linear in the form
     *         (InteriorScheme::is_linear_in_form()), that is for WENO, if limits act on an upwind scheme's
     *         product correction, or with a
     *         reference state (the map is then affine; use linearization()).
     */
    [[nodiscard]] OpPtr fix_left(const Form& X) const override;

    /// @brief The operator \f$X \mapsto i_X \alpha\f$, including the reference's part with a reference state.
    ///        @throws TypeError if the scheme is not bilinear.
    [[nodiscard]] OpPtr fix_right(const Form& alpha) const override;

    /**
     * @brief The linear operator \f$\beta \mapsto i_X \beta\f$ with the
     *        reconstruction weights frozen at \f$(X, \alpha)\f$.
     *
     * Applied to \f$\alpha\f$ itself it gives exactly
     * `apply(X, alpha)`. For a scheme linear in the form (centered, upwind)
     * it equals fix_left(X) and ignores @p alpha. For WENO schemes it is the Picard
     * linearization used in implicit solvers, and its pairing_adjoint() is
     * the exact adjoint of that linearization. Holds both forms by
     * reference.
     *
     * With a reference state it is the linear part of the affine map: the
     * scheme's reconstruction with its weights frozen at
     * \f$(X, \alpha - \alpha_{\mathrm{ref}})\f$, and applied to \f$\alpha\f$ it gives
     * `apply(X, alpha)` minus linearization_lift(). It follows later changes of
     * \f$\alpha\f$ and of the reference.
     *
     * Where \f$\alpha\f$ has exterior values, those of its input are data, read with the same weights
     * (see has_data_derivative()); its matrix holds the part linear in the owned values.
     */
    [[nodiscard]] OpPtr linearization(const Form& X, const Form& alpha) const;

    /**
     * @brief `apply(X, alpha)` minus `linearization(X, alpha)` applied to the owned values of \f$\alpha\f$
     *        (without its data): the constant part of the frozen affine map \f$\beta \mapsto i_X \beta\f$,
     *        for Picard iterations.
     *
     * With a reference state it is \f$i_X^{\mathrm{centered}} \alpha_{\mathrm{ref}}\f$ minus the frozen
     * reconstruction of \f$\alpha_{\mathrm{ref}}\f$, plus the contribution of the exterior values; without
     * one, the contribution of the exterior values of \f$\alpha\f$ (zero without them). A form in range().
     */
    [[nodiscard]] Form linearization_lift(const Form& X, const Form& alpha) const;

    /**
     * @brief The derivative \f$\beta \mapsto \partial_\alpha (i_X \alpha)\, \beta\f$ at \f$(X, \alpha)\f$
     *        in the form, with \f$X\f$ fixed.
     *
     * Each face density \f$\hat\alpha_f = \sum_m \lambda_m(a)\, a_m\f$ (cell densities \f$a\f$)
     * contributes \f$\sum_m (\lambda_m + \sum_j a_j\, \partial \lambda_j / \partial a_m)\, \beta_m\f$:
     * the weights of linearization() plus the derivative of the weights. For a
     * scheme with InteriorScheme::is_differentiable_in_form() this is the exact Jacobian (it is
     * exact_jacobian_right()); for the piecewise-smooth rules (sharp or adaptive TENO cutoff, limiters
     * including the block limiters, MP clip, THINC-BVD) it is the derivative of the
     * branch the data select (a generalized Jacobian). An epsilon of EpsilonScale::DomainMean is differentiated
     * too: its chain rule couples every degree of freedom (has_dense_jacobian_right()), so that the matrix is
     * formed by applications. For schemes linear in the form it equals linearization(). With a
     * reference state it is the derivative at the deviation \f$\alpha - \alpha_{\mathrm{ref}}\f$ (of an
     * offset reference) or \f$\alpha - \sigma_{\mathrm{ref}}\rho\f$ (of a ratio reference, the carrier held
     * fixed); the reference's own part does not depend on \f$\alpha\f$. With a
     * face bound (FaceBound::Positive) it is the
     * derivative of the active branch of the positivity limiter of every face value and of the clip of the
     * product correction, with a MixingRatio that of the clips of the face ratios, the carrier \f$\rho\f$ held
     * fixed (with_carrier() differentiates in it). Holds both forms
     * by reference and follows their changes.
     *
     * On block stencils of a grid with a non-periodic axis an epsilon of EpsilonScale::DomainMean is held fixed,
     * which leaves out the derivative of the domain mean (has_piecewise_jacobian_right() is then false).
     * @throws TypeError on block stencils of a grid with a non-periodic axis for a face bound with a reference
     *         state, a bounded ratio reference, and a limiter with an epsilon of EpsilonScale::DomainMean.
     */
    [[nodiscard]] OpPtr derivative_in_form(const Form& X, const Form& alpha) const;

    /// @brief True if the scheme is differentiable in the form (InteriorScheme::is_differentiable_in_form()),
    ///        no mixing ratio is set (a ratio reference with an unbounded MixingRatio is fine) and no limiter
    ///        reads a reference state: exact_jacobian_right() is then derivative_in_form().
    [[nodiscard]] bool has_exact_jacobian_right() const noexcept override;
    /// @brief True when exact_jacobian_right() carries the chain rule through the domain-mean epsilon of the
    ///        weights (EpsilonScale::DomainMean): a rank-K term that couples every degree of freedom.
    [[nodiscard]] bool has_dense_jacobian_right() const noexcept override;
    /// @brief derivative_in_form(X, alpha) (fix_left(X) for schemes linear in the form without a reference).
    ///        @throws TypeError if has_exact_jacobian_right() is false.
    [[nodiscard]] OpPtr exact_jacobian_right(const Form& X, const Form& alpha) const override;
    /**
     * @brief True when derivative_in_form() is the exact derivative of the smooth schemes or the derivative
     *        of the active branch of the piecewise-smooth ones (Linearization::Piecewise): for every scheme, but
     *        for block stencils on a grid with a non-periodic axis with an epsilon of EpsilonScale::DomainMean
     *        or a limiter that reads a reference state.
     */
    [[nodiscard]] bool has_piecewise_jacobian_right() const noexcept override;
    /// @brief exact_jacobian_right() where there is one, else derivative_in_form(X, alpha).
    ///        @throws TypeError if has_piecewise_jacobian_right() is false.
    [[nodiscard]] OpPtr piecewise_jacobian_right(const Form& X, const Form& alpha) const override;
    /**
     * @brief True for bilinear schemes, and for upwind-biased extrusion schemes with a
     *        smooth upwind switch (UpwindSwitch::Tanh, UpwindSwitch::Algebraic), without a face bound or
     *        mixing ratio: approximate_jacobian_left() then holds the derivative of the
     *        switch at every target of the product correction, and is the exact derivative in \f$X\f$
     *        (the reconstruction weights depend on the form only). Not on block stencils of a grid with a
     *        non-periodic axis.
     */
    [[nodiscard]] bool has_exact_jacobian_left() const noexcept override;
    /// @brief fix_right(alpha) for bilinear schemes, else approximate_jacobian_left(X, alpha).
    ///        @throws TypeError if has_exact_jacobian_left() is false.
    [[nodiscard]] OpPtr exact_jacobian_left(const Form& X, const Form& alpha) const override;
    /**
     * @brief True where has_exact_jacobian_left() is, and for every upwind-biased extrusion scheme:
     *        with the UpwindSwitch::Sign switch the upwind side is constant away from \f$u = 0\f$ on each
     *        face, the reconstructed face values do not depend on \f$X\f$ there, and
     *        approximate_jacobian_left() is the derivative of the active branch; with a face bound or a mixing
     *        ratio it holds the derivative of the active branch of the clips of the product correction in the
     *        velocities. On block stencils of a grid with a non-periodic axis only with the sign switch and
     *        without a reference state.
     */
    [[nodiscard]] bool has_piecewise_jacobian_left() const noexcept override;
    /// @brief exact_jacobian_left() where there is one, else approximate_jacobian_left().
    ///        @throws TypeError if has_piecewise_jacobian_left() is false.
    [[nodiscard]] OpPtr piecewise_jacobian_left(const Form& X, const Form& alpha) const override;

    /**
     * @brief True for every scheme (of the active branch where the first derivative is), but for block stencils
     *        on a grid with a non-periodic axis: there where the frozen extrusion node has the second
     *        derivatives the pair needs (no reference state, no epsilon of EpsilonScale::DomainMean in
     *        \f$(\alpha, \alpha)\f$, the sign switch in pairs with \f$X\f$).
     *
     * A mixing ratio's carrier is held fixed.
     */
    [[nodiscard]] bool has_second_derivative(int s, int t) const noexcept override;
    /**
     * @brief The second derivative of \f$(X, \alpha) \mapsto i_X \alpha\f$: with \f$E(s, \omega; w,
     *        \beta)\f$ the frozen extrusion node, the sum of its second derivatives over the inputs the two
     *        arguments fill (\f$X\f$ in \f$s\f$ and \f$w\f$, \f$\alpha\f$ in \f$\omega\f$ and
     *        \f$\beta\f$) at \f$(X, \alpha; X, \alpha)\f$.
     * @throws TypeError when has_second_derivative(s, t) is false.
     */
    void apply_second_derivative(int s, int t, const Form& X, const Form& alpha, const Form& v, const Form& u,
                                 Form& y) const override;
    /// @brief The second-order adjoint of apply_second_derivative(), the same sum of transposes.
    ///        @throws TypeError when has_second_derivative(s, t) is false.
    void apply_second_derivative_transpose(int s, int t, const Form& X, const Form& alpha, const Form& v,
                                           const Form& w, Form& z) const override;

    /// @brief The discretization in use.
    [[nodiscard]] const InteriorScheme& scheme() const noexcept;

    /// @brief True for bilinear schemes (centered): linear in \f$X\f$.
    [[nodiscard]] bool is_linear_in_left() const noexcept override;
    /// @brief True for schemes linear in the form (centered, upwind) without a reference state.
    [[nodiscard]] bool is_linear_in_right() const noexcept override;
    /// @brief The Picard linearization(a, b) (fix_left(a) for schemes linear in the form).
    [[nodiscard]] OpPtr approximate_jacobian_right(const Form& a, const Form& b) const override;
    /**
     * @brief The derivative in \f$X\f$ of \f$i_X \alpha\f$ at @p X with the upwind side
     *        and the WENO weights frozen at (@p X, @p alpha): fix_right(alpha) for
     *        bilinear schemes.
     *
     * For an upwind-biased reconstruction with a smooth upwind switch it
     * includes the derivative of the switch, at every target of the product
     * correction of velocity interpolation of order 4 or 6, and is then the
     * exact derivative (exact_jacobian_left()), since the weights depend on
     * \f$\alpha\f$ only. With a face bound or a mixing ratio it holds the
     * derivative of the clips of the product correction in the velocities
     * (the active branch). On block stencils of a grid with a non-periodic
     * axis the derivative of the switch is that at the face only, none with a
     * limiter. With the sign switch it is the derivative of the
     * active branch. The derivative is in the owned values of \f$X\f$: where
     * @p X has exterior values the velocity is sampled on the stencils that
     * read them, as in apply(), and they are held fixed. Holds both forms by
     * reference; matrix-free (apply and transpose by kernels), assembled on
     * request. With a reference state the face densities held are those of
     * the reference plus the frozen reconstruction of the deviation, as in
     * apply().
     */
    [[nodiscard]] OpPtr approximate_jacobian_left(const Form& X, const Form& alpha) const override;
    /**
     * @brief The linear map \f$w \mapsto E(X, \alpha; w, \alpha)\f$ (frozen_extrusion()): the face values
     *        of apply() at (@p X, @p alpha), times the fluxes of \f$w\f$.
     *
     * Applied to \f$X\f$ it gives \f$i_X \alpha\f$ for every upwind switch. With the sign switch and for
     * bilinear schemes it is approximate_jacobian_left(). With a smooth switch it leaves out the derivative
     * of the switch, which approximate_jacobian_left() adds where \f$|X|\f$ is below the switch width. An
     * antisymmetric bracket \f$w \mapsto K w,\ \beta \mapsto K^T \beta\f$ needs this one: the transport keeps the
     * face values of the scheme, with the bounds of a mixing ratio.
     *
     * frozen_apply() lowers it and its pairing adjoint to frozen_extrusion() for every switch, so that they
     * are differentiable in the coefficients. With a smooth switch it reads the natural data of \f$w\f$, and
     * its transpose leaves out the part in them (LinearOperator::has_data_transpose()). Holds both
     * forms by reference.
     * @throws TypeError with a smooth switch and a reference state.
     */
    [[nodiscard]] OpPtr held_jacobian_left(const Form& X, const Form& alpha) const;
    /// @brief True: every scheme has a Picard linearization in the form.
    [[nodiscard]] bool has_approximate_jacobian_right() const noexcept override { return true; }
    /// @brief True: every scheme has the frozen derivative in the velocity (approximate_jacobian_left()).
    [[nodiscard]] bool has_approximate_jacobian_left() const noexcept override { return true; }

    [[nodiscard]] const SpacePtr& left() const noexcept override;
    [[nodiscard]] const SpacePtr& right() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& X, const Form& alpha, Form& out) const override;
    /// @brief True on a grid with a wall: the extrusion reads the exterior values (inflow data) of its arguments.
    ///        False when every axis is periodic (no cells outside the domain).
    [[nodiscard]] bool reads_data(int) const noexcept override { return walls_; }
    /**
     * @brief True if the derivatives in either argument carry the exterior values: for every extrusion scheme, but
     *        for block stencils on a grid with a non-periodic axis.
     *
     * The derivatives read the exterior values of a direction as data where the point has them (those of
     * \f$\alpha\f$ in the reconstruction, those of \f$X\f$ on the velocity stencils that read them), and
     * their transposes return the exterior part of the covector, so that inflow data and the vector field
     * outside the domain are differentiable inputs. Elsewhere a graph that differentiates through exterior values
     * throws TypeError (Linearization::Approximate freezes them).
     */
    [[nodiscard]] bool has_data_derivative(int s) const noexcept override;
    [[nodiscard]] std::string name() const override;
    /// @cond INTERNAL
    // True if the face values without a reference state are linear in the form: no nonlinear weights, and no limit
    // (is_linear_in_right() is also false for the affine map of a reference state).
    [[nodiscard]] bool linear_in_form() const noexcept;
    // The extrusion as statements (detail::InteriorKernel::lower_passes()).
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    // True on block stencils with nonlinear weights: the gather form of
    // their adjoints would recompute the blocks of every face that reads a
    // cell (megabytes of code), so their partials are stored first.
    [[nodiscard]] bool stores_adjoint_partials(int s) const override;
    /// @endcond

private:
    // True if the frozen extrusion node of a limiter (a mixing ratio, or a face bound on block stencils; no
    // reference state) has the derivative of the active branch in its input s.
    [[nodiscard]] bool limited_derivative(int s) const noexcept;
    // True for a face bound on block stencils with a nonlinear scheme.
    [[nodiscard]] bool block_bound() const noexcept;
    // True if the bounds of a mixing ratio limit the face values.
    [[nodiscard]] bool limits_ratio() const noexcept;
    // True if the weights are smooth in the form through an epsilon scaled by the domain mean of the form, whose
    // chain rule the derivatives carry (no limiter; not where the kernel runs them, block stencils at walls).
    [[nodiscard]] bool epsilon_chain() const noexcept;
    // True if the reconstruction reads an epsilon scaled by the domain mean of the form.
    [[nodiscard]] bool reads_domain_mean() const noexcept;
    // The derivative in argument t along u, or its transpose of the covector u, of that in argument s along v.
    void run_second_derivative(int s, int t, bool transpose, const Form& X, const Form& alpha, const Form& v,
                               const Form& u, Form& y) const;
    // The face values of the reference state as the statements read them.
    [[nodiscard]] detail::IxLowerFaces lowered_faces() const;
    // create(); `limit_walls`: the limits of densities in cells cut by walls bound the fluxes through the walls too.
    [[nodiscard]] static std::shared_ptr<const InteriorProduct>
    build(SpacePtr vector_space, SpacePtr form_space, std::shared_ptr<const InteriorScheme> scheme,
          MixingRatio mixing_ratio, ReferenceState reference, bool limit_walls);
    // frozen_extrusion(); with a reference that the kernel reads, on deviations from it (omega and beta).
    [[nodiscard]] NaryPtr extrusion_node(FrozenExtrusionPart part) const;
    // fix_right(alpha), at the vector field X when it has exterior values (the velocity stencils that read them).
    [[nodiscard]] OpPtr fix_right_at(const Form& alpha, const Form* X) const;
    InteriorProduct(SpacePtr vector_space, SpacePtr form_space, std::shared_ptr<const InteriorScheme> scheme,
                    MixingRatio mixing_ratio, ReferenceState reference = {});
    // The flux through the faces inside, limited by the ratio to the carrier (empty: the volume), and limited_ of it.
    [[nodiscard]] Expr limited_flux(const Expr& X, const Expr& alpha, const Expr& carrier) const;
    void limit_cut_cells();
    // The derivative of limited_ in argument s (0: X, 1: alpha).
    [[nodiscard]] OpPtr limited_jacobian(int s, const Form& X, const Form& alpha, Linearization kind) const;

    SpacePtr vector_space_;
    SpacePtr form_space_;
    SpacePtr range_;
    std::shared_ptr<const InteriorScheme> scheme_;
    VectorRepresentation representation_ = VectorRepresentation::Flux;
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    MixingRatio mixing_ratio_;
    ReferenceState reference_;
    // With a mixing ratio on cells that walls cut: (X, alpha) -> limited_flux(), which gives every value and
    // derivative in the place of kernel_.
    std::shared_ptr<const ComposedOperator> limited_;
    // With a reference: the centered transport of its face values, and scratch forms for apply().
    std::shared_ptr<const InteriorProduct> reference_product_;
    mutable std::shared_ptr<const detail::ExtrusionStatements> statements_;
    mutable bool statements_known_ = false;
    mutable std::string no_statements_; // why there are none
    mutable std::array<std::shared_ptr<detail::OwnStatements>, 2> tangent_statements_; // by argument
    mutable std::shared_ptr<const detail::ExteriorMatrix> exterior_matrix_; // assemble_exterior()
    mutable std::unique_ptr<Form> deviation_, shift_;
    // With a ratio reference, supplied faces or a limiter with a reference: the reference's face values (one
    // number per face), and the unit density whose transport the supplied offset multiplies.
    std::shared_ptr<const detail::ReferenceFaces> faces_;
    // True if a limiter reads the reference (FaceBound with an offset reference, bounds of a ratio reference).
    bool limited_reference_ = false;
    // True if the grid has a wall (cells outside the domain that hold data).
    bool walls_ = true;
    // True if kernel_ reads the reference and one pass over the deviation gives the whole result: with a limiter
    // that reads it, or ReferenceState::single_pass for an offset reference.
    bool kernel_reference_ = false;

public:
    /// @cond INTERNAL
    // The structured-grid kernel (used by LieDerivative's boundary closure).
    [[nodiscard]] const std::shared_ptr<const detail::InteriorKernel>& kernel() const noexcept { return kernel_; }
    // The statements of the frozen extrusion and its derivatives (null where the kernel runs them: block stencils
    // at walls).
    [[nodiscard]] const std::shared_ptr<const detail::ExtrusionStatements>& statements() const noexcept;
    // With statements(): the derivative of i_X alpha in argument s (0: X, 1: alpha) at (X, alpha) along v, or its
    // transpose of the covector v, by the product's own statements; an argument that they do not read may be null.
    void run_derivative(int s, bool transpose, const Form* X, const Form* alpha, const Form& v, Form& y) const;
    // Its matrix; null where it is dense.
    [[nodiscard]] Mat assemble_derivative(int s, const Form* X, const Form* alpha, MatType type) const;
    // With statements(): what the derivative in alpha takes from exterior values of its direction that the rows S
    // give from the cells of a form of `from` in the boundary (detail::ReadsExterior::exterior_matrix()).
    [[nodiscard]] Mat assemble_exterior(const Form* X, const Form* alpha, const detail::StencilOp& S,
                                        const FormSpace& from, MatType type) const;
    // create() with an offset reference that always bounds the face values one by one, also of densities in cells cut by
    // walls: for the i_X d alpha term of a LieDerivative, whose d alpha has either sign and is no density.
    [[nodiscard]] static std::shared_ptr<const InteriorProduct>
    create_for_derivative(SpacePtr vector_space, SpacePtr form_space, std::shared_ptr<const InteriorScheme> scheme,
                          ReferenceState reference);
    // A^T c, the transpose of the linear map A: w -> i_w alpha with the reconstruction frozen at (X, alpha) (the
    // upwind side, the weights and the limiter), an offset reference state included, as a differentiable node.
    // `approximate`: Linearization::Approximate freezes the reconstruction and keeps the part linear in alpha.
    [[nodiscard]] Expr transpose_in_velocity(const Expr& X, const Expr& alpha, const Expr& c, bool approximate) const;
    /// @endcond
};

/**
 * @brief The pairing adjoint \f$i_X^\dagger\f$ of an InteriorProduct.
 *
 * In the continuum the adjoint of \f$i_X\f$ under
 * \f$\int \alpha \wedge \beta\f$ is \f$(-1)^{k+1} i_X\f$ acting on the
 * complementary twisted forms. Discretely the two cannot be defined
 * independently and remain exactly adjoint, so this operator is defined as
 * the pairing adjoint of `InteriorProduct::fix_left(X)`, computed as
 * \f$S_V A^T S_W\f$ from the assembled matrix \f$A\f$ of
 * \f$\alpha \mapsto i_X \alpha\f$ and the sign patterns \f$S\f$ of the two
 * pairings. Exact adjointness is what makes discrete Lie derivatives and
 * Hamiltonian brackets conserve energy.
 *
 * Only constructed through InteriorProduct::adjoint().
 */
class InteriorProductAdjoint final : public BilinearOperator {
public:
    /// @brief The interior product this is the adjoint of.
    [[nodiscard]] const InteriorProduct& primal() const noexcept;

    [[nodiscard]] const SpacePtr& left() const noexcept override;
    [[nodiscard]] const SpacePtr& right() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& X, const Form& beta, Form& out) const override;

    /// @brief \f$\beta \mapsto i_X^\dagger \beta\f$; reuses its assembled matrix until @p X changes.
    [[nodiscard]] OpPtr fix_left(const Form& X) const override;

    /// @brief True: the transposed extrusion reads and writes data (see InteriorProduct::reads_data()).
    [[nodiscard]] bool reads_data(int) const noexcept override { return true; }
    /// @brief True (see reads_data()).
    [[nodiscard]] bool writes_data() const noexcept override { return true; }
    [[nodiscard]] std::string name() const override;

private:
    friend class InteriorProduct;
    explicit InteriorProductAdjoint(std::shared_ptr<const InteriorProduct> primal);

    std::shared_ptr<const InteriorProduct> primal_;
    SpacePtr right_, range_;
};

} // namespace declib
