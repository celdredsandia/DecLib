// Internal: the extrusion interior product on structured grids.
//
// For a target (k-1)-cell T and each axis b it does not span, the k-cells
// T + b on either side of T along b form a one-dimensional row of finite
// volumes, and T is the face between two of them. Extruding T along X for
// an instant sweeps the component u^b of X across that row, so
//
//   (i_X alpha)(T) = sum_{b not in T} (-1)^{pos(b, T + b)} |T| u^b(T) a_b(T),
//
// where a_b(T) is the density of alpha on the cells T + b reconstructed at
// T (Mullen, Memari, de Goes and Desbrun, "Discrete Lie advection of
// differential forms", 2011, with dimension splitting). The reconstruction
// is one choice: centered averaging gives a bilinear, second-order scheme;
// upwind and WENO reconstructions are upwind-biased and nonlinear. The other
// is how u^b is interpolated to T from the stored velocity: centered linear
// stencils of order 2, 4 or 6. Above order 2 the average over T of the
// product u^b a_b is also taken to fourth order,
//
//   <u a> = <u><a> + sum_{c spanned by T} h_c^2 / 12 d_c<u> d_c<a> + O(h^4),
//
// with the derivatives from central differences of the neighbouring targets,
// and at order 6 on pencils without a face bound to sixth order (see
// IxPlan).
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/detail/layout.hpp"
#include "stag/block_tables.hpp"
#include "stag/stencil.hpp"

namespace declib::ir {
class NodeBuilder;
} // namespace declib::ir

namespace declib::detail {

// ReconWeno is the WENO family of the reconstruction framework (any order
// and weight rule, IxGrid::order and IxGrid::weights; order 6 is WENO-CU6,
// IxGrid::cset); ReconTeno the targeted ENO schemes (IxGrid::cset);
// ReconAdaptive the adaptive-order schemes of a big
// stencil and smaller candidates with free positive linear weights
// (IxGrid::ao);
// ReconWeno3 and ReconWeno5 are the Jiang-Shu presets with their literal
// formulas.
enum ReconKind : int {
    ReconCentered = 0,
    ReconUpwind = 1,
    ReconWeno3 = 2,
    ReconWeno5 = 3,
    ReconWeno = 4,
    ReconTeno = 5,
    ReconAdaptive = 6,
    ReconLimited = 7,
    ReconMP5 = 8,
    ReconPPM = 9
};
// ReconLimited: the TVD (MUSCL) reconstruction with a slope limiter
// (IxGrid::limiter); ReconMP5: the fifth-order linear value with the
// monotonicity-preserving clip of Suresh and Huynh; ReconPPM: the edge value
// of the piecewise parabolic method with the extremum-preserving limiter of
// Colella and Sekora. IxGrid::mp adds the MP clip to the families.
// (ReconLimited on block stencils always uses Barth and Jespersen's limiter,
// block_side_limited().)
enum SlopeLimiterKind : int { SlopeMC = 0, SlopeKoren = 1, SlopeSuperbee = 2 };
// The adaptive-order schemes (ReconAdaptive): WENO-AO(5,3) of Balsara, Garain
// and Shu and CWENO-Z of Cravero et al.
enum AoKind : int { AoNone = 0, AoWenoAO = 1, AoCWenoZ = 2 };
enum WeightRuleKind : int { WeightsJiangShu = 0, WeightsZ = 1, WeightsZPlus = 2, WeightsTeno = 3 };
// WeightsTeno: the TENO cutoff over the candidates of the block stencils
// (Reconstruction::TENO on Block, Directional and Sector).

// Parameters of the nonlinear weight rules of the WENO family.
struct WeightParams {
    int rule = WeightsJiangShu; // a WeightRuleKind
    Real z_power = 2;           // exponent p of WeightsZ
    Real zplus_lambda = 0;      // lambda of WeightsZPlus; 0: N_b^(-2/3) per axis
    int eps_fixed = 0;          // 1: the WENO epsilon is eps itself (not scaled by the densities)
    // Candidate-set schemes (TENO, WENO-CU6): the set (a CandSetKind) and the
    // smoothness measure gamma_k = (gam_c + tau / (beta_k + eps))^gam_q.
    int cset = 0;
    Real gam_c = 1, gam_q = 6;
    Real teno_ct = 1e-5;   // the TENO cutoff C_T
    int teno_smooth = 0;   // 1: smooth cutoff chi^s / (chi^s + C_T^s)
    Real teno_s = 4;       // its steepness s
    int teno_adaptive = 0; // 1: C_T from the scale-separation sensor of TENO-A
    // Adaptive-order schemes: the scheme (an AoKind) and the linear weights
    // gamma_Hi of the big stencil and gamma_Lo of the central candidate
    // (see AoTables).
    int ao = 0;
    Real ao_hi = 0, ao_lo = 0;
    // Limiters: the slope limiter of ReconLimited (a SlopeLimiterKind), the MP
    // clip after a family's rule and its alpha (also that of ReconMP5).
    int limiter = SlopeMC;
    int mp = 0;
    Real mp_alpha = 4;
    // The densities the indicators read on mapped geometries (an
    // IndicatorSpaceKind): resolved by make_interior_kernel().
    int indicators = 0;
    // THINC-BVD after the rule: the selection by boundary variation and the
    // THINC steepness beta.
    int bvd = 0;
    Real thinc_beta = Real(1.6);
};
enum IndicatorSpaceKind : int { IndicatorAuto = 0, IndicatorReference = 1, IndicatorPhysical = 2 };
enum VelocityKind : int { VelocityFlux = 0, VelocityVector = 1 };
enum UpwindSwitchKind : int { UpwindSign = 0, UpwindTanh = 1, UpwindAlgebraic = 2 };
enum BoundKind : int { BoundNone = 0, BoundPositive = 1, BoundMonotone = 2, BoundSmooth = 3 };
enum RatioKind : int { RatioNone = 0, RatioLocal = 1, RatioGlobal = 2, RatioRelaxed = 3, RatioSmooth = 4 };
enum NeighbourKind : int { NeighboursAxis = 0, NeighboursStar = 1, NeighboursBlock = 2 };

// The limiter of an InteriorKernel: the bound of the face values and, with
// a carrier (a form, or with `unit` the volume form), the mixing-ratio reconstruction (see FaceBound,
// MixingRatio) with its neighbourhood (a NeighbourKind).
struct IxLimiter {
    int bound = BoundNone;
    Real kappa = 2;
    int ratio = RatioNone;
    Real lo = 0, hi = 0, c = 1, relax = 0.5;
    int near = NeighboursAxis;
    const Form* carrier = nullptr;
    bool unit = false;
};

// A reference state that the limiters of an InteriorKernel read (see
// ReferenceState and bound_positive_ref()): the kernel's form is
// then the deviation w from the reference, and the limited face values
// are those of the total, w plus the reference, written as weights over
// w plus a constant per face (frozen with the weights). RefOffset:
// w = alpha - ref, face values r_f of the reference; RefRatio: w = alpha -
// sigma_ref rho with sigma_ref = ref / carrier cell by cell, face ratios
// sigma_ref,f (IxLowerFaces).
enum ReferenceKind : int { RefNone = 0, RefOffset = 1, RefRatio = 2 };
struct IxReference {
    int kind = RefNone;
    const Form* form = nullptr;
    const Form* carrier = nullptr;
};

inline constexpr int ix_orders = 3;   // velocity interpolation of order 2, 4 and 6
inline constexpr int ix_vel_pts = 6;  // points of a one-dimensional velocity stencil
// Reconstruction cells along a pencil: offsets -3..4 from the left
// neighbour of the face, so the face lies between slots ix_left and
// ix_right. A scheme reads the slots slot_lo..slot_hi of IxGrid.
inline constexpr int ix_slots = 8;
inline constexpr int ix_left = 3;
inline constexpr int ix_right = 4;

// Reconstruction tables of the pencils (the reconstruction framework).
//
// For one face and one side (the reconstruction from the left, u > 0, or
// from the right), with offsets j from the upwind cell counted downwind:
//
// - the Jiang-Shu WENO5 and WENO3 data of the presets on irregular cells,
//   in the arithmetic of their literal formulas: the candidate weights at
//   the face, the linear weights and the derivative weights at the centre
//   of the upwind cell that their smoothness indicators use, and the
//   one-sided linear extrapolation of WENO3's fallback;
// - for each candidate size r = 2..rt_max_r, the data of the WENO family:
//   the r candidates of r cells (candidate k covers the offsets
//   k - r + 1 .. k), their weights C at the face, the linear weights d that
//   combine them into the polynomial of the 2r - 1 cells, and the matrices
//   B of their smoothness indicators beta_k = v^T B_k v,
//
//     beta(p) = sum_{l = 1}^{r - 1} D^(2l - 1) int_U (p^(l))^2 dx,
//
//   over the upwind cell U of width D (Jiang and Shu's definition).
//
// Entry 0 of a table is the uniform grid (unit cells); the others are the
// faces next to the walls of axes with irregular cells (IxGrid::rt_lo etc.).
inline constexpr int rt_max_r = 4; // candidates of up to 4 cells (order 7)

// Candidate sets of mixed sizes (TENO and WENO-CU6), with offsets counted
// downwind from the upwind cell: candidate k covers lo[k] .. lo[k] + r[k] -
// 1, the big stencil blo .. bhi. up, cen and down are the three-cell
// candidates (-2..0, -1..1, 0..2) that enter the global indicators tau.
enum CandSetKind : int { CandNone = 0, CandTeno5 = 1, CandTeno6 = 2, CandTeno8 = 3, CandCU6 = 4 };
inline constexpr int cs_max_k = 6; // candidates
inline constexpr int cs_max_r = 5; // cells of a candidate
inline constexpr int cs_max_b = 8; // cells of the big stencil

struct CandSet {
    int nc = 0;
    int lo[cs_max_k] = {};
    int r[cs_max_k] = {};
    int blo = 0, bhi = 0;
    int up = 0, cen = 1, down = 2;
};

inline CandSet cand_set(int kind)
{
    CandSet s;
    s.nc = 3;
    s.lo[0] = -2, s.r[0] = 3; // upwind
    s.lo[1] = -1, s.r[1] = 3; // central
    s.lo[2] = 0, s.r[2] = 3;  // downwind
    s.blo = -2, s.bhi = 2;
    if (kind == CandTeno6 || kind == CandTeno8) {
        s.nc = 4;
        s.lo[3] = 0, s.r[3] = 4;
        s.bhi = 3;
    }
    if (kind == CandTeno8) {
        s.nc = 6;
        s.lo[4] = -3, s.r[4] = 4;
        s.lo[5] = 0, s.r[5] = 5;
        s.blo = -3, s.bhi = 4;
    }
    if (kind == CandCU6) {
        s.nc = 4;
        s.lo[3] = 1, s.r[3] = 3;
        s.bhi = 3;
    }
    return s;
}

// The tables of a candidate set for one face and side: candidate weights C
// at the face, linear weights d (combining them into the polynomial of the
// big stencil), indicator matrices B of the candidates and Bb of the big
// stencil (Jiang and Shu's definition, as for RtLevel). ok = 0 if the linear
// weights do not exist or are not all positive (irregular cells): the
// scheme then falls back to the WENO family.
struct RtCands {
    Real C[cs_max_k][cs_max_r] = {};
    Real d[cs_max_k] = {};
    Real B[cs_max_k][cs_max_r][cs_max_r] = {};
    Real Bb[cs_max_b][cs_max_b] = {};
    int ok = 0;
};

// The tables of the adaptive-order schemes for one face and side, over the
// five cells -2..2 of their big stencil (offsets from the upwind cell,
// counted downwind): the weights c[k] of component k's face value and the
// matrices B[k] of its smoothness indicator v^T B v (Jiang and Shu's
// definition over the upwind cell). Components (AoWenoAO and AoCWenoZ):
// 0 the polynomial of the five cells, 1..3 the parabolas on -2..0, -1..1,
// 0..2.
// gam holds the linear weights of the components. ok = 0 if a polynomial
// does not exist (the scheme falls back to the WENO family).
inline constexpr int ao_max_k = 4;
struct AoTables {
    Real c[ao_max_k][5] = {};
    Real B[ao_max_k][5][5] = {};
    Real gam[ao_max_k] = {};
    int nk = 0;
    int ok = 0;
};

struct RtLevel {
    Real C[rt_max_r][rt_max_r] = {};
    Real d[rt_max_r] = {};
    Real B[rt_max_r][rt_max_r][rt_max_r] = {};
};

struct RtSide {
    Real D = 1;                        // width of the upwind cell
    Real c5[3][3] = {}, d5[3] = {}, w51[3][3] = {}, w52[3][3] = {};
    Real c3[2][2] = {}, d3[2] = {}, w31[2][2] = {};
    Real e2[2] = {};                   // one-sided linear extrapolation from offsets -1, 0
    RtLevel lev[rt_max_r - 1];         // candidate sizes r = 2..rt_max_r
    RtCands tc;                        // the candidate set of the kernel (IxGrid::cset), if any
    AoTables ao;                       // the adaptive-order scheme of the kernel (IxGrid::ao), if any
};

struct RtEntry {
    RtSide side[2];                    // from the left, from the right
    // The centered reconstruction next to irregular cells: three cells (the
    // third on the inner side) with the h^2/6 shift, or the two beside the face.
    Real cw3[3] = {}, cw2[2] = {};
    int c3ok = 0, c2ok = 0;
    // The centered reconstructions of order 4 and 6 (IxGrid::order): the
    // point value at the face of the polynomial matching the averages of the
    // slots ix_left - 1 .. ix_right + 1 and ix_left - 2 .. ix_right + 2.
    Real cw4[4] = {}, cw6[6] = {};
    int c4ok = 0, c6ok = 0;
};

// One-dimensional velocity interpolation along one axis, for each order.
// Point q of order o reads the source at offset lo[o] + q from the target.
struct IxAxis {
    int lo[ix_orders] = {};
    int cnt[ix_orders] = {1, 1, 1};
    Scalar w[ix_orders][ix_vel_pts] = {{1}, {1}, {1}};
};

// One direction b for one target stratum.
struct IxDir {
    int b = 0;
    Scalar sign = 1;                                 // (-1)^{pos(b, T + b)}
    int a_slot[stag::detail::max_components] = {};   // slots of the cells T + b in alpha
    int ma_slot = 0;                                 // slot of T + b in alpha's measure field
    unsigned a_mask = 0;                             // storage mask of the cells T + b
    int left_off = 0;                                // offset along b of the left neighbour
    int alpha_dual = 0;                              // 1 if alpha is hosted on the dual complex
    // Velocity component u^b at the target: a tensor product of IxAxis
    // stencils applied to X / |cell|, times rep_sign.
    int x_slot = 0;
    int x_slots[3] = {};                             // slots of every component of a vector 0-form X
    int mx_slot = 0;
    unsigned x_mask = 0;                             // storage mask of the X cells read
    int x_dual = 0;                                  // 1 if X is hosted on the dual complex
    Scalar rep_sign = 1;
    IxAxis vel[3];
    unsigned t_span = 0;                             // axes the target cells extend along
    int t_dual = 0;                                  // 1 if the targets are dual cells
};

// All directions for one target stratum.
struct IxGroup {
    unsigned dst_axes = 0;                           // storage mask of the target cells
    unsigned span = 0;                               // axes the target cells extend along
    int t_dual = 0;                                  // 1 if the targets are dual cells
    int out_slot[stag::detail::max_components] = {};
    int mt_slot = 0;
    int ndir = 0;
    IxDir dirs[3];
};

// Everything a kernel needs besides the form values.
struct IxGrid {
    int n = 0;
    int ncomp = 1;
    int kind = ReconCentered;
    int slot_lo = ix_left - 2, slot_hi = ix_right + 2; // the slots the reconstruction reads
    int order = 0;                 // design order of the WENO family (ReconWeno), or of ReconCentered (2, 4, 6)
    int weights = WeightsJiangShu; // its nonlinear weight rule, a WeightRuleKind
    Real z_power = 2;              // exponent p of WeightsZ
    Real zplus_lambda[3] = {};     // lambda of WeightsZPlus per axis
    int eps_fixed = 0;             // 1: eps is the WENO epsilon itself (scale 1)
    // Candidate-set schemes (see WeightParams): TENO and WENO-CU6.
    int cset = CandNone;
    Real gam_c = 1, gam_q = 6;
    Real teno_ct = 1e-5;
    int teno_smooth = 0;
    Real teno_s = 4;
    int teno_adaptive = 0;
    // Adaptive-order schemes (see WeightParams, AoTables).
    int ao = AoNone;
    Real ao_hi = 0, ao_lo = 0;
    // Limiters and BVD (see WeightParams).
    int limiter = SlopeMC;
    int mp = 0;
    Real mp_alpha = 4;
    int bvd = 0;
    Real thinc_beta = Real(1.6);
    // Reconstruction tables (RtEntry), bound per call (device or host).
    // rt_lo[b][s], rt_cnt[b][s] and rt_off[b][s]: the indices of the left
    // neighbours of the faces near the low (s = 0) and high (s = 1) walls of
    // axis b that read irregular cells, and the first of their entries.
    const RtEntry* rt = nullptr;
    int rt_lo[3][2] = {}, rt_cnt[3][2] = {}, rt_off[3][2] = {};
    Real eps = 1; // WENO epsilon along b for fiber component c = eps * scale[b][c]
    int upwind_switch = UpwindSign; // how upwind-biased reconstructions blend the two sides
    Real switch_width = 0;          // velocity scale delta of a smooth switch
    // Limiter of upwind-biased reconstructions (FaceBound, MixingRatio).
    int bound = BoundNone;  // a BoundKind
    bool to_points = false; // the contraction is a 0-form: no product correction, so no clip
    Real kappa = 2;         // face value <= kappa times the upwind density
    int ratio = RatioNone;  // a RatioKind: no carrier, or the bounds of the ratio alpha / carrier
    Real ratio_lo = 0, ratio_hi = 0, ratio_c = 1, ratio_relax = 0.5;
    int near = NeighboursAxis; // the cells the local bounds of the ratio read, a NeighbourKind
    int car_unit = 0;       // 1: the carrier is the volume form, of density 1 (no values, car stays null)
    // IndicatorSpace::Physical on a mapped geometry: |T + b|_ref / |T + b|_phys
    // per local index of alpha (the cell behind each value), bound per call;
    // null: the indicators read the reference densities.
    int ind_phys = 0; // 1 if the kernel has that table
    // A reference state read by the limiters (IxReference): its kind, the
    // reference's values (ghosted local layout of alpha) and exterior
    // values, those of its carrier (RefRatio), and the face values (ghosted
    // local layout of the result), or null (IxReference::faces). Bound per call.
    int refkind = RefNone;
    int vel_order = 0;     // highest velocity order index: 0, 1, 2 for orders 2, 4, 6
    // Average over the target of u^b times the density: 0 the product of the
    // averages, 1 fourth order, 2 sixth order (velocity order 6 on pencils).
    int product = 0;
    int N[3] = {1, 1, 1};
    int periodic[3] = {1, 1, 1};
    Real h[3] = {0, 0, 0}; // grid spacing on rectilinear geometries, 0 otherwise
    // The axis grids of a rectilinear geometry. On an axis with uniform dual
    // cells (irregular boundary cells) the stencils that touch the cells next
    // to the boundary take their weights from these positions.
    stag::AxisGrid ax[3];
    int irregular = 0;     // 1 if some axis has uniform dual cells
    stag::detail::LocalLayout xl, al, tl, mxl, mal, mtl;
    // Mapped geometries. convert = 1: a vector 0-form X (Cartesian
    // components), the reference velocity is J^{-1} X, with
    // jinv[3 * xl.index(p, x_slots[c]) + b] = (J^{-1})_{bc} at the point p of
    // X, and jinve the same at the points of the exterior values (dual
    // vertices beyond a wall are on the wall for the values, outside for the
    // exterior values). convert = 2: a flux X, mx holds |f^| det J and mxe
    // the same for the exterior values. Bound per call (device or host).
    int convert = 0;
    // Block stencils (ExtrusionStencil::Block): multi-dimensional least-squares reconstructions with
    // multi-resolution WENO weights; blk_L is the widest level (see BlockTables and AxisFit).
    int block = 0;
    int blk_dir = 0; // 1: Dumbser-Kaeser directional candidates (ExtrusionStencil::Directional), 2: sectors (Sector)
    int blk_L = 0;
    int blk_ncoef[3] = {1, 0, 0};
    signed char blk_exp[ix_block_coef][3] = {};
};

class InteriorKernel;

// How InteriorProduct::lower() composes kernels into statements (InteriorKernel::lower_passes()).
//
// The density a pass reconstructs: the node's form argument (held null) or a held form (a coefficient
// field), less `minus` (the deviation from an offset reference), or less (ratio_num / ratio_den) ratio_mul
// (the deviation from a ratio reference: alpha - (alpha_ref / rho_ref) rho).
struct IxLowerDensity {
    const Form* held = nullptr;
    const Form* minus = nullptr;
    const Form* ratio_num = nullptr;
    const Form* ratio_den = nullptr;
    const Form* ratio_mul = nullptr;
};
// The reference's face values (ReferenceFaces): supplied (a form of the range, one number per face) or
// the centered reconstruction of order `order` of num's densities over that of den's (null: of num's alone), at
// each face along each axis.
struct IxLowerFaces {
    const Form* supplied = nullptr;
    const Form* num = nullptr;
    const Form* den = nullptr;
    int order = 2;
};
// One kernel applied to a density, its result times the face values if scaled.
struct IxLowerPass {
    const InteriorKernel* kernel = nullptr;
    IxLowerDensity density;
    bool scaled = false;
};
// Which inputs of the node the statements read (indices into NodeBuilder::input()): the vector field of the
// upwind side (and smooth switch), the one whose velocity samples multiply the flux, the form the
// reconstruction weights are computed from, and the form they are applied to. The interior product reads
// (X, alpha) as (0, 0, 1, 1); the frozen extrusion node E(s, omega; w, beta) as (0, 2, 1, 3). carrier: the
// input holding a mixing ratio's carrier (else -1: the kernel's own carrier, a coefficient field).
struct IxLowerInputs {
    int side = 0, velocity = 0, weights = 1, data = 1, carrier = -1;
    [[nodiscard]] bool frozen() const noexcept { return side != velocity || weights != data; }
};
// The sum of the passes; faces are the reference's face values (read by kernels with a reference state
// and by scaled passes).
struct IxLowering {
    std::vector<IxLowerPass> passes;
    IxLowerFaces faces;
    IxLowerInputs inputs;
};

class InteriorKernel {
public:
    // Measure fields are ghosted local vectors owned by the geometry.
    InteriorKernel(IxGrid grid, std::vector<IxGroup> groups, DM xdm, DM adm, DM tdm, Vec mx, Vec ma, Vec mt,
                   std::shared_ptr<_p_Vec> jinv = nullptr, std::shared_ptr<_p_Vec> owned_mx = nullptr,
                   std::shared_ptr<const BlockTables> blocks = nullptr, std::vector<RtEntry> recon_tables = {},
                   std::shared_ptr<_p_Vec> owned_ma = nullptr);

    // True if a reconstruction reads the epsilon of the nonlinear weights: the WENO family and presets
    // everywhere; MP5 and PPM only in their WENO5 fallback next to walls and on irregular cells; never the
    // centered, upwind and TVD-limited ones.
    [[nodiscard]] bool reads_epsilon() const noexcept;
    // True on block stencils (Block, Directional, Sector) with nonlinear weights (not Barth and Jespersen's
    // limited linear blocks, whose gather-form adjoint stays small).
    [[nodiscard]] bool weighted_blocks() const noexcept
    {
        return grid_.block && grid_.kind >= ReconWeno3 && grid_.kind != ReconLimited;
    }
    // True with a limiter at the faces: a face bound (FaceBound::Positive) or a mixing ratio.
    [[nodiscard]] bool limits_faces() const noexcept;
    // True if every axis is periodic: no exterior values to read or write.
    [[nodiscard]] bool periodic() const noexcept
    {
        for (int a = 0; a < grid_.n; ++a)
            if (!grid_.periodic[a]) return false;
        return true;
    }

    // i_X alpha as statements (src/ir): the velocity samples, the densities and the reconstruction of every
    // target as expressions, the epsilon scaled by the domain mean as a reduction, the limiters, the face bound
    // and mixing ratios (the carrier a coefficient field) as selects. A kernel with a reference state lowers
    // through lower_passes() (InteriorProduct::lower()), which gives its face values. False (and why) for the few
    // combinations without statements.
    bool lower(ir::NodeBuilder& b, std::string& why) const;
    // The statements of a sum of passes (IxLowering): with a reference state, the deviation's kernel and
    // the reference's part (InteriorProduct::apply()), every pass on the same groups of faces.
    static bool lower_passes(ir::NodeBuilder& b, const IxLowering& L, std::string& why);

private:
    IxGrid grid_;
    std::vector<IxGroup> groups_;
    DM xdm_, adm_, tdm_;
    SpacePtr aspace_;
    Vec mx_, ma_, mt_;
    // The entries (J^{-1})_{bc} of IxGrid::jinv (or jinve with `exterior`) as a ghosted local vector on the grid of
    // X, the row b at the component c of X: the coefficients that the statements read.
    Vec inverse_jacobian(int b, bool exterior) const;
    mutable std::array<std::shared_ptr<_p_Vec>, 6> jinv_axes_;
    DM mxdm_ = nullptr, madm_ = nullptr; // the grids of mx_ and ma_
    std::shared_ptr<_p_Vec> jinv_; // the tables of IxGrid::jinv and jinve, or of mxe, or null
    std::shared_ptr<_p_Vec> owned_mx_; // mx_ when the kernel made it (fluxes on mapped geometries)
    std::shared_ptr<_p_Vec> ind_;      // the table of IxGrid::ind (local layout of alpha), or null
    std::shared_ptr<_p_Vec> owned_ma_; // ma_ when the kernel made it (physical measures: geometric carrier)
    std::shared_ptr<_p_Vec> mae_;      // the measures of the exterior values where those are not ma_, or null
    Vec mar_ = nullptr;                // with mae_, the reference measures of the cells
    const Form* carrier_ = nullptr;
    IxReference reference_;
    std::shared_ptr<const BlockTables> blocks_;       // of block stencils, or null
    std::shared_ptr<const std::vector<RtEntry>> recon_; // the reconstruction tables
    // One pass of lower_passes(): the value of every (group, component) as a node of b's program,
    // in groups_ order (terms[i * ncomp + c]).
    bool lower_terms(ir::NodeBuilder& b, std::string& why, const IxLowerDensity& density, const IxLowerFaces& faces,
                     bool scaled, const IxLowerInputs& in, std::vector<int>& terms) const;

public:
    // The carrier of a mixing-ratio reconstruction, or null.
    [[nodiscard]] const Form* carrier() const noexcept { return carrier_; }
    // True if the carrier is the volume form (MixingRatio::volume()).
    [[nodiscard]] bool volume_carrier() const noexcept { return grid_.car_unit != 0; }
    // Sets the limiter (before first use).
    void set_limiter(const IxLimiter& lim);
    // Sets the table of IxGrid::ind (IndicatorSpace::Physical), a local
    // vector of alpha's DM.
    void set_indicator_table(std::shared_ptr<_p_Vec> table);
    // The grids whose ghosted local layouts the measures have.
    void set_measure_grids(DM mx, DM ma)
    {
        mxdm_ = mx;
        madm_ = ma;
    }
    // The space of the form, on which the statements keep values of its cells.
    void set_form_space(SpacePtr space) { aspace_ = std::move(space); }
    // The measures by which the exterior values of the form are divided (layout of ma) where they are not those of
    // the values: a cut cell has two, of its parts inside and outside, on a mapped geometry with the geometric
    // carrier. `reference` holds the measures of the reference grid.
    void set_exterior_measures(std::shared_ptr<_p_Vec> measures, Vec reference)
    {
        mae_ = std::move(measures);
        mar_ = reference;
    }
    // True if the indicators read physical densities.
    [[nodiscard]] bool physical_indicators() const noexcept { return grid_.ind_phys != 0; }
    // True if the kernel reads a reference state.
    [[nodiscard]] bool reads_reference() const noexcept { return reference_.kind != RefNone; }
    // Sets the reference state the limiter reads (before first use; pencils only).
    void set_reference(IxReference ref);
};

// Build the kernel for X in `xspace` (a VelocityKind), alpha in `aspace` and
// the result in `tspace`, with velocity interpolation of `velocity_order`
// (2, 4 or 6) and the upwind switch `upwind_switch` (an UpwindSwitchKind) of
// width `switch_width`, and the stencil: 0 pencils, 1 blocks, 2 blocks with
// directional WENO candidates. For kind ReconWeno, ReconTeno and
// ReconAdaptive, `order` and `weights` (the rule and its parameters, the
// candidate set, the adaptive-order scheme) choose the member of the family.
// With `geometric` (the geometric carrier, ExtrusionOptions::geometric_carrier)
// and alpha a scalar n-form on a mapped geometry, the densities are physical
// (cell value over the cell integral of 1 in physical space, exterior cells
// too) and the velocity carries the physical flux (flux velocities undivided
// by det J, vector velocities through adj J = det J J^{-1}), so that a uniform
// physical density moves with the flux exactly; elsewhere it changes nothing.
InteriorKernel make_interior_kernel(const FormSpace& xspace, const FormSpace& aspace, const FormSpace& tspace,
                                    int velocity, int kind, Real eps, int velocity_order,
                                    int upwind_switch = UpwindSign, Real switch_width = 0, int stencil = 0,
                                    int order = 0, WeightParams weights = {}, bool geometric = false);

} // namespace declib::detail
