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
// make_plan()).
#pragma once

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
// ReferenceState and the comment at limit_face()): the kernel's form is
// then the deviation w from the reference, and the limited face values
// are those of the total, w plus the reference, written as weights over
// w plus a constant per face (frozen with the weights). RefOffset:
// w = alpha - ref, face values r_f of the reference; RefRatio: w = alpha -
// sigma_ref rho with sigma_ref = ref / carrier cell by cell, face ratios
// sigma_ref,f. `faces` brings the face values (a form in the range of the
// kernel) up to date and returns them.
enum ReferenceKind : int { RefNone = 0, RefOffset = 1, RefRatio = 2 };
struct IxReference {
    int kind = RefNone;
    const Form* form = nullptr;
    const Form* carrier = nullptr;
    std::function<const Form&()> faces;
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

KOKKOS_INLINE_FUNCTION CandSet cand_set(int kind)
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
    // Mean squared difference of neighbouring densities of component c along b, set per call.
    Scalar scale[3][stag::detail::max_components] = {};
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
    Scalar cscale[3] = {};                 // WENO scale of the carrier, set per call
    const Scalar* car = nullptr;           // carrier values (ghosted local layout of alpha), bound per call
    const Scalar* care = nullptr;          // its exterior values, or null
    // IndicatorSpace::Physical on a mapped geometry: |T + b|_ref / |T + b|_phys
    // per local index of alpha (the cell behind each value), bound per call;
    // null: the indicators read the reference densities.
    const Scalar* ind = nullptr;
    int ind_phys = 0; // 1 if the kernel has that table
    // A reference state read by the limiters (IxReference): its kind, the
    // reference's values (ghosted local layout of alpha) and exterior
    // values, those of its carrier (RefRatio), and the face values (ghosted
    // local layout of the result). Bound per call.
    int refkind = RefNone;
    const Scalar* rref = nullptr;
    const Scalar* rrefe = nullptr;
    const Scalar* rcar = nullptr;
    const Scalar* rcare = nullptr;
    const Scalar* rface = nullptr;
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
    const Scalar* jinv = nullptr;
    const Scalar* jinve = nullptr;
    const Scalar* mxe = nullptr;
    // Block stencils (ExtrusionStencil::Block): multi-dimensional
    // least-squares reconstructions with multi-resolution WENO weights (see
    // BlockTables). blk_L is the widest level; the tables are bound per call
    // (device or host).
    // 1: the plans hold the derivatives of the face densities in alpha
    // instead of the frozen weights (recon_derivative() on pencils; on
    // blocks the derivative terms of block_side() and its variants).
    // 2 and 3 (no limiter): the derivative of the weights lam(v) in the
    // densities v of the slots, contracted with the densities w of the form
    // `wform` (2: sum_m dlam_m/dv_k w_m over k, the weights of the derivative
    // of lam(v) . w in v) or applied to them (3: sum_k dlam_m/dv_k w_k over m);
    // see IxWeights. 4 and 5 (the same): the second derivative of the weights
    // along the direction of the form `wdir`, contracted with `wform` (4) or
    // applied to it (5). 6: the Hessian of the face density along `wdir`, as
    // weights (the second derivative of mode 1). On blocks the weights are
    // differentiated in their inputs (block_weight_modes()).
    int derivative = 0;
    const Scalar* wform = nullptr; // ghosted local layout of alpha, bound per call
    const Scalar* wdir = nullptr;  // ghosted local layout of alpha, bound per call (modes 4 and 5)
    // Their exterior values (or null), read where the densities read exterior values (pencils).
    const Scalar* wforme = nullptr;
    const Scalar* wdire = nullptr;
    int block = 0;
    int blk_dir = 0; // 1: Dumbser-Kaeser directional candidates (ExtrusionStencil::Directional), 2: sectors (Sector)
    int blk_L = 0;
    int blk_ncoef[3] = {1, 0, 0};
    int blk_ncell[3] = {1, 0, 0};
    signed char blk_exp[ix_block_coef][3] = {};
    int blk_h1 = 0, blk_h2 = 0; // offsets in blk of the indicator matrices of levels 1 and 2
    const Scalar* blk = nullptr;
    const int* blk_off = nullptr;
};

// The weights a frozen application gives the densities at each face
// (IxGrid::derivative): 0 the frozen weights lam(alpha_ref); 1 the
// derivative in the form at alpha_ref, lam + (dlam)^T alpha_ref; 2 the
// derivative of the weights contracted with `with`, (dlam)^T with, so that
// the application to a direction d of alpha_ref is the derivative of the
// frozen application to `with` in alpha_ref along d; 3 the derivative of the
// weights along `with`, (dlam) with, applied to a form x: the same number with
// the roles of x and `with` exchanged; 4 and 5 the same with the second
// derivative of the weights along `dir`: 4 (d2lam[dir, .])^T with, so that
// the application to a direction d is the second derivative of the frozen
// application to `with` along dir and d; 5 (d2lam[dir, with]) applied to a
// form x; 6 the derivative of mode 1 along `dir`, the Hessian of the face
// densities in alpha_ref applied to dir (with the exterior values of
// alpha_ref, as mode 1), as weights for x. With a face bound (pencils) the
// weights are the bounded ones, and the modes differentiate the limiter and
// the clip of the product correction too; modes 1, 4 and 6 then fold the
// velocity coefficients into the weights (no per-sample form: apply_mixed()
// and assemble_mixed() refuse them). No mode takes a mixing ratio, modes 2
// to 6 no reference state. `with` and `dir` are read as the frozen applications read their
// input: with their exterior values in the exterior layout (pencils).
struct IxWeights {
    int mode = 0;
    const Form* with = nullptr;
    const Form* dir = nullptr;
};

// The second derivatives of InteriorKernel::apply_side_derivative() (see
// there).
struct IxSideSecond {
    enum Kind { None = 0, InSide = 1, AlongWeights = 2, ContractedWeights = 3 };
    Kind kind = None;
    const Form* sdot = nullptr; // InSide: the second direction in s
    const Form* dir = nullptr;  // AlongWeights, ContractedWeights: the form in the omega space
};

// A term of the boundary fluxes or traces that reads the exterior values ae of the transported form
// (InteriorKernel::inflow_fluxes(), add_trace_data_transpose()): y[row] += v ae[col], in the owned values of y or
// (`outer`) in its exterior values; local indices in the layouts of the cut cells and of the form.
struct IxInflowTerm {
    PetscInt row, col;
    PetscScalar v;
    bool outer = false;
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
// the centered reconstruction of order `order` of num's densities over that of den's, at each face.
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
                   const BlockTables* blocks = nullptr, std::vector<RtEntry> recon_tables = {},
                   std::shared_ptr<_p_Vec> owned_ma = nullptr);

    // out = i_X alpha, with the configured reconstruction. The exterior
    // values of X and of alpha are read where they are set and the flag is
    // true; a false flag gives the part linear in that argument. With
    // exterior_layout and no exterior values of alpha read, zero exterior
    // values are read instead: cut dual cells count as whole cells, as with
    // data, so that this is the part linear in alpha of the call with data.
    void apply(const Form& X, const Form& alpha, Form& out, bool x_exterior = true, bool alpha_exterior = true,
               bool exterior_layout = false) const;

    // Matrix of alpha -> i_X alpha with the reconstruction weights frozen at
    // (X, alpha_ref), exterior values included; alpha_ref is ignored by the
    // centered reconstruction. Exterior values enter no entry; exterior_layout
    // as for apply(). With weights.mode 1 (no mixing ratio), the
    // derivative in alpha at alpha_ref instead: the weights of each face
    // density replaced by its derivative (IxGrid::derivative); modes 2 and 3
    // as IxWeights. The same for apply_frozen() and apply_transpose_in_form().
    // With Xdir, the upwind side from Xdir (with its exterior values) and the
    // velocity from X without its exterior values (as make_plan() does), so
    // that the result is linear in X too; `weights` as IxWeights.
    Mat assemble_in_form(const Form& X, const Form* alpha_ref, MatType type, bool exterior_layout = false,
                         IxWeights weights = {}, const Form* Xdir = nullptr) const;

    // Matrix of beta -> i_X e(beta), where e(beta) holds on the cells outside the domain (exterior values) what the
    // stencil S (an exterior derivative) gives from the cells of beta inside it, and zero inside: what the exterior
    // values of d beta contribute through beta's cells in the boundary. The reconstruction is frozen at
    // (X, alpha_ref) with its exterior values, `weights` as for assemble_in_form(). bdm is the DM of beta.
    Mat assemble_wall_inflow(const Form& X, const Form& alpha_ref, const StencilOp& S, DM bdm, MatType type,
                             IxWeights weights = {}) const;

    // A matrix (faces x cells of alpha) whose entries are the cells off the pencils that the bounds of a mixing
    // ratio read (RatioNeighbourhood::Star and Block), or null without such cells: what the derivatives in the
    // form add to the pattern of assemble_in_form().
    [[nodiscard]] Mat neighbour_pattern(MatType type) const;

    // Matrix of X -> i_X alpha (centered reconstruction only), with the
    // exterior values of alpha and without those of X. With Xdir, any
    // reconstruction: the derivative in the owned values of X at Xdir of
    // i_X alpha with the upwind side and the WENO weights frozen (from Xdir,
    // with its exterior values, and alpha), plus for a smooth upwind switch on
    // pencil stencils the derivative of the switch at every target of the
    // product correction (at the face itself on block stencils and with a
    // mixing ratio; left out with a face bound or a mixing ratio's limiter).
    // With a face bound, the derivative of its clip of the product correction
    // in the side velocities (the active branch; bound_theta()).
    // The velocity samples use the stencils of the value at Xdir: those with
    // exterior values where Xdir has them (the exterior values held fixed).
    Mat assemble_in_vector(const Form& alpha, MatType type, const Form* Xdir = nullptr) const;
    // Its matrix-free action x -> y, and apply_transpose_in_vector() its transpose.
    void apply_in_vector(const Form& alpha, const Form& x, Form& y, const Form* Xdir = nullptr) const;

    // Boundary fluxes for alpha hosted on the dual complex on a grid with
    // non-periodic axes. A dual k-cell cut in half by the boundary has a
    // face in the boundary: a boundary (k-1)-piece tau, where t = i_X alpha
    // is not a degree of freedom. d t on the cut cell needs t(tau), so these
    // add s t(tau) to y on each cut cell (s its incidence with tau):
    //
    // - Outflow pieces (u.n > 0 at tau, n the outward normal): t(tau)
    //   extrapolated from the parallel targets at h/2, 3h/2, 5h/2 inside
    //   (quadratic; linear for the upwind reconstruction). Linear in t.
    // - Inflow pieces: t(tau) = |tau| sum_b sign_b u^b(tau) a_b(tau), with
    //   the densities a_b at the boundary extrapolated from the exterior
    //   values of alpha (up to three ghost layers deep). Independent of the
    //   owned values of alpha.
    //
    // u^b(tau) is extrapolated linearly from the two nearest targets.
    // add_boundary_fluxes() adds both parts to y; assemble_boundary_closure()
    // gives the matrix of the outflow part, t -> y. Rectilinear geometries only.
    //
    // The same pieces carry the trace of a dual-hosted form, for its
    // derivative: in this kernel for d alpha (targets: the cells of alpha,
    // cells T + b: those of d alpha), d on a cut cell misses the piece of
    // alpha in the boundary. add_boundary_traces() adds it to the inner part
    // of d alpha (owned values) and takes the trace from the exterior values
    // off the outer part (exterior values), so that d alpha holds the parts
    // of d of alpha inside and outside the domain on each cut cell. The trace
    // on inflow and in the outer part comes from the exterior values of
    // alpha, on outflow pieces from alpha inside (quadratic extrapolation
    // from the cells 1/2, 3/2, 5/2 away, as above); with trace true,
    // assemble_boundary_closure() gives the matrix of that outflow part,
    // alpha -> d alpha.
    void add_boundary_fluxes(const Form& X, const Form& alpha, const Form& t, Form& y) const;
    // The inflow part of add_boundary_fluxes() as a linear map of the exterior values of the form: out = the
    // inflow pieces of the exterior values of `in` (owned values ignored); with transpose, the exterior part of
    // the covector `in` (a form of alpha's space) into out, whose owned values are zero.
    void inflow_fluxes(const Form& X, const Form& in, Form& out, bool transpose) const;
    void add_boundary_traces(const Form& X, const Form& alpha, Form& da) const;
    // The transpose of the part of add_boundary_traces() that reads alpha's exterior values: adds the exterior part
    // of the covector of alpha, from the owned and exterior parts of the covector `da`, to `alpha`.
    void add_trace_data_transpose(const Form& X, const Form& da, Form& alpha) const;
    [[nodiscard]] Mat assemble_boundary_closure(const Form& X, bool trace, MatType type) const;

    // Matrix-free apply of the first matrix: y = A x, with the reconstruction
    // weights frozen at (X, alpha_ref); exterior_layout as for apply().
    void apply_frozen(const Form& X, const Form* alpha_ref, const Form& x, Form& y,
                      bool exterior_layout = false, IxWeights weights = {}, const Form* Xdir = nullptr) const;

    // Matrix-free transposes of the two matrices above: x = A^T y, computed
    // by scattering the same entries with atomics and summing the ghost
    // contributions to their owners.
    // With Xdir, the upwind side is chosen by Xdir (with its exterior values)
    // instead of X: the transpose in alpha of the mixed operator below, with
    // X the input z.
    void apply_transpose_in_form(const Form& X, const Form* alpha_ref, const Form& y, Form& x,
                                 bool exterior_layout = false, const Form* Xdir = nullptr,
                                 IxWeights weights = {}) const;
    void apply_transpose_in_vector(const Form& alpha, const Form& y, Form& x, const Form* Xdir = nullptr) const;

    // The derivative in the upwind side s of the frozen application
    // E(s, omega; w, beta) = apply_frozen(w, &omega, beta, ., false, {}, &s)
    // under a smooth upwind switch, on pencil stencils (no mixing ratio or
    // reference state; with a face bound only the sign switch, and the term
    // of its clip of the product correction, bound_side_term()):
    //   D_s E[sdot] = sum_r cf_r(w) (dlam_r . beta_r) Du_r[sdot],
    // over the targets r of the product correction, with cf_r = sum_q C[q][r]
    // u_q(w), dlam_r = theta'(u_r) (lam_left - lam_right) the derivative of the
    // weights in the side velocity u_r of target r (read from s with its
    // exterior values) and Du_r its derivative in the owned values of s. It
    // is linear in w, beta and sdot; the modes give it and its transposes:
    //   Forward: out (range) = D_s E[sdot], from w, beta, sdot;
    //   TransposeSide: out (vector space) = (D_s E)^T y, from w, beta, y;
    //   TransposeVelocity: out (vector space), the transpose in w, from beta, y, sdot;
    //   TransposeForm: out (form space), the transpose in beta, from w, y, sdot.
    // Zero under the sign switch (away from u = 0).
    // `second` gives the second derivatives in (s, s) and (s, omega) the
    // same way, with dlam_r replaced by (SideSecond::kind):
    //   InSide: theta''(u_r) (lam_left - lam_right), the product with
    //     Du_r[SideSecond::sdot] as a further factor (D_s D_s E[sdot, sdot2]);
    //   AlongWeights: theta'(u_r) (dlam_left - dlam_right)[o], the
    //     derivative of the weights in omega along o = SideSecond::dir
    //     (D_omega D_s E[sdot, o]);
    //   ContractedWeights: theta'(u_r) (dlam_left - dlam_right)^T c with
    //     c = SideSecond::dir (in place of beta), whose product with a form is
    //     the one along that form, for TransposeForm into the omega space.
    enum class Side { Forward, TransposeSide, TransposeVelocity, TransposeForm };
    using SideSecond = IxSideSecond;
    void apply_side_derivative(Side mode, const Form& s, const Form& omega, const Form* w, const Form* beta,
                               const Form* y, const Form* sdot, Form& out, SideSecond second = {}) const;

    // The derivatives of the frozen application with a limiter (a mixing ratio whose carrier is the form rho, in
    // place of the kernel's carrier, or null when it is the volume form, on pencil or block stencils; a face bound
    // on block stencils, rho null),
    // without a reference state; pencils take the fourth-order product correction at most. With
    // E(s, omega, rho; w, beta) = apply_frozen(w, &omega, beta, ., false, {}, &s), the carrier being rho, the
    // scalar
    //   Psi(y, w, beta; s, omega, rho) = <y, E(s, omega, rho; w, beta)>
    // is linear in each of y, w and beta (the linear slots) and nonlinear in s, omega and rho (the nonlinear
    // slots; s through the clips of the product correction only, under the sign switch). LimitedSpec::out names
    // the slot of the output: a linear slot gives the derivative of Psi along the ndir (at most two) directions
    // dir[k] in the nonlinear slots dslot[k], as its gradient in that slot (y: one number per face, in the range;
    // w: the vector space; beta: the form space), the other two linear slots holding forms; a nonlinear slot
    // gives the gradient in it (s: the vector space, through the velocity samples with s's exterior values;
    // omega and rho: the form space) of the derivative along at most one direction, the three linear slots
    // holding forms. The derivatives are those of the active branch (upwind sides, clips, the bounds of the ratio
    // interval) in the owned values; the exterior values of s, omega and rho are data, beta's are not read. Every
    // first and second derivative of E and of its transposes in w and beta is one of these.
    struct LimitedSpec {
        int out = 0;                    // 0 y, 1 w, 2 beta, 3 s, 4 omega, 5 rho
        const Form* y = nullptr;        // the linear slots (the output's is unused)
        const Form* w = nullptr;
        const Form* beta = nullptr;
        int ndir = 0;                   // the directions in nonlinear slots
        int dslot[2] = {3, 3};
        const Form* dir[2] = {nullptr, nullptr};
    };
    void apply_limited_derivative(const Form& s, const Form& omega, const Form* rho, const LimitedSpec& spec,
                                  Form& out) const;
    // A copy of the kernel whose mixing ratio reads `carrier`.
    [[nodiscard]] InteriorKernel with_carrier(const Form* carrier) const;

    // The mixed operator alpha -> A(alpha)^T c, with A(alpha) the operator
    // z -> i_z alpha whose reconstruction is frozen: the upwind side chosen
    // by Xdir and the WENO weights taken from alpha_ref. Bilinear in (alpha,
    // c); z = A(alpha)^T c is in the layout of X. On a grid with a
    // non-periodic axis the reconstruction reads the exterior values of
    // alpha_ref and Xdir (inflow data, and the upwind side at the boundary),
    // and u^b(z) the owned values of z only (velocity interpolation without
    // exterior values); with alpha_exterior the exterior values of alpha_ref
    // also enter z as data, which makes it affine in alpha. No cut cells
    // (forms hosted on the dual complex of such a grid). With alpha =
    // alpha_ref and Xdir = X, A(alpha) X = i_X alpha on a periodic grid.
    // assemble_mixed() is its matrix (rows: X, columns: alpha), without the
    // data; its transpose is apply_transpose_in_form(z, &alpha_ref, c, x,
    // false, &Xdir).
    void apply_mixed(const Form& Xdir, const Form& alpha_ref, const Form& alpha, const Form& c, Form& z,
                     bool alpha_exterior = false, IxWeights weights = {}) const;
    [[nodiscard]] Mat assemble_mixed(const Form& Xdir, const Form& alpha_ref, const Form& c, MatType type,
                                     IxWeights weights = {}) const;

    // The epsilon of EpsilonScale::DomainMean as a function of the form alpha the weights read, for its chain
    // rule (InteriorProduct::frozen_extrusion()): eps_bc(alpha) = eps s_bc(alpha) + floor per axis b and fiber
    // component c, s_bc the mean over the pairs of neighbouring cells along b of the squared difference of the
    // densities of component c (grid_for()).
    //   epsilon_chain(): true if eps is scaled by the domain mean on pencils, and every output reads one (b, c)
    //     (one direction per target, as for n-forms);
    //   epsilon_values(): eps_bc(alpha), as the reconstructions read it;
    //   epsilon_pairs(): eps (2 / n_b) sum_pairs diff_c(a) diff_c(v) per (b, c), so that the derivative of eps_bc
    //     at a along v is epsilon_pairs(a, v) and its second derivative along (v, u) epsilon_pairs(v, u);
    //   epsilon_gradient(): the gradient of v -> epsilon_pairs(a, v)[b][c] in the form space (global vector);
    //   epsilon_mask(): 1 on the outputs that read eps_bc, 0 elsewhere (the range).
    using EpsilonTable = Real[3][stag::detail::max_components];
    [[nodiscard]] bool epsilon_chain() const noexcept;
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
    void epsilon_values(const Form& alpha, EpsilonTable& out) const;
    void epsilon_pairs(const Form& a, const Form& v, EpsilonTable& out) const;
    void epsilon_gradient(const Form& a, int b, int c, Form& out) const;
    void epsilon_mask(int b, int c, Form& out) const;
    [[nodiscard]] int components() const noexcept { return grid_.ncomp; }

    // i_X alpha as statements (src/ir): the velocity samples, the densities
    // and the reconstruction of every target as expressions, the epsilon
    // scaled by the domain mean as a reduction, the limiters, the face bound
    // and mixing ratios (the carrier a coefficient field) as selects. Pencil
    // stencils on periodic axes of rectilinear geometries; a kernel with a
    // reference state lowers through lower_passes() (InteriorProduct::lower()),
    // which gives its face values. False (and why) elsewhere.
    bool lower(ir::NodeBuilder& b, std::string& why) const;
    // The statements of a sum of passes (IxLowering): with a reference state, the deviation's kernel and
    // the reference's part (InteriorProduct::apply()), every pass on the same groups of faces.
    static bool lower_passes(ir::NodeBuilder& b, const IxLowering& L, std::string& why);

private:
    // The sums over the pairs of epsilon_pairs() (acc[b * mc + c]) and their number per axis (acc[3 * mc + b]).
    void pair_sums(const Form& a, const Form& v, PetscReal* acc) const;
    // The grid with `range` set from alpha (WENO reconstructions only), and
    // the WENO scales of the carrier and the ratio with a carrier.
    IxGrid grid_for(const Form* alpha) const;
    // Shared walk over the boundary pieces: outflow entries go to (ri, ci, v),
    // inflow values are added to yloc (local layout of the cut cells), and
    // for traces the outer-part correction to extloc. `data` holds the
    // exterior values read (alpha's for fluxes, the traced form's for
    // traces), or is null.
    // With `inflow`, what reads the exterior values is recorded there as terms instead.
    void boundary_walk(const Form& X, bool trace, const Form* data, std::vector<PetscInt>& ri,
                       std::vector<PetscInt>& ci, std::vector<PetscScalar>& v, PetscScalar* yloc,
                       PetscScalar* extloc, std::vector<IxInflowTerm>* inflow = nullptr) const;

    IxGrid grid_;
    std::vector<IxGroup> groups_;
    DM xdm_, adm_, tdm_;
    Vec mx_, ma_, mt_;
    std::shared_ptr<_p_Vec> jinv_; // the tables of IxGrid::jinv and jinve, or of mxe, or null
    std::shared_ptr<_p_Vec> owned_mx_; // mx_ when the kernel made it (fluxes on mapped geometries)
    std::shared_ptr<_p_Vec> ind_;      // the table of IxGrid::ind (local layout of alpha), or null
    std::shared_ptr<_p_Vec> owned_ma_; // ma_ when the kernel made it (physical measures: geometric carrier)
    const Form* carrier_ = nullptr;
    IxReference reference_;
    struct BlockStore;
    std::shared_ptr<const BlockStore> blocks_; // block tables, host and device copies, or null
    struct ReconStore;
    std::shared_ptr<const ReconStore> recon_; // reconstruction tables, host and device copies
    // Points the table pointers of g (blocks, reconstructions) at the host or device copies.
    void bind_tables(IxGrid& g, bool host) const;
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
    // True if the indicators read physical densities.
    [[nodiscard]] bool physical_indicators() const noexcept { return grid_.ind_phys != 0; }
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
