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
// is the only choice: centered averaging gives a bilinear, second-order
// scheme; upwind and WENO reconstructions are upwind-biased and nonlinear.
#pragma once

#include <vector>

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/stag/detail/layout.hpp"

namespace declib::detail {

enum ReconKind : int { ReconCentered = 0, ReconUpwind = 1, ReconWeno3 = 2, ReconWeno5 = 3 };

inline constexpr int ix_max_vel = 8; // velocity averaging points
inline constexpr int ix_slots = 6;   // reconstruction cells: offsets -2..3 from the left neighbour

// One direction b for one target stratum.
struct IxDir {
    int b = 0;
    Scalar sign = 1;                                 // (-1)^{pos(b, T + b)}
    int a_slot[stag::detail::max_components] = {};   // slots of the cells T + b in alpha
    int ma_slot = 0;                                 // slot of T + b in alpha's measure field
    int left_off = 0;                                // offset along b of the left neighbour
    int alpha_dual = 0;                              // 1 if alpha is hosted on the dual complex
    int nx = 0;                                      // velocity points
    int xoff[ix_max_vel][3] = {};
    Scalar xw[ix_max_vel] = {};                      // averaging weight times representation sign
    int x_slot = 0;
    int mx_slot = 0;
};

// All directions for one target stratum.
struct IxGroup {
    unsigned dst_axes = 0;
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
    Real eps = 1e-6;
    int N[3] = {1, 1, 1};
    int periodic[3] = {1, 1, 1};
    stag::detail::LocalLayout xl, al, tl, mxl, mal, mtl;
};

class InteriorKernel {
public:
    // Measure fields are ghosted local vectors owned by the geometry.
    InteriorKernel(IxGrid grid, std::vector<IxGroup> groups, DM xdm, DM adm, DM tdm, Vec mx, Vec ma, Vec mt);

    // out = i_X alpha, with the configured reconstruction.
    void apply(const Form& X, const Form& alpha, Form& out) const;

    // Matrix of alpha -> i_X alpha with the reconstruction weights frozen at
    // (X, alpha_ref); alpha_ref is ignored by the centered reconstruction.
    Mat assemble_in_form(const Form& X, const Form* alpha_ref, MatType type) const;

    // Matrix of X -> i_X alpha (centered reconstruction only).
    Mat assemble_in_vector(const Form& alpha, MatType type) const;

private:
    IxGrid grid_;
    std::vector<IxGroup> groups_;
    DM xdm_, adm_, tdm_;
    Vec mx_, ma_, mt_;
};

// Build the kernel for X in `xspace` (flux or circulation), alpha in `aspace`
// and the result in `tspace`.
InteriorKernel make_interior_kernel(const FormSpace& xspace, const FormSpace& aspace, const FormSpace& tspace,
                                    bool flux, int kind, Real eps);

} // namespace declib::detail
