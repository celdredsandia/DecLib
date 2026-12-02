#include "stag/boundary.hpp"

#include <bit>

#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"

namespace declib::stag::detail {

std::vector<BoundaryPair> boundary_pairs(DM dm, int n, int k)
{
    DMBoundaryType bt[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
    PetscInt N[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
    DECLIB_PETSC(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
    std::vector<BoundaryPair> pairs;
    for (int nb = 0; nb < n; ++nb) {
        if (bt[nb] == DM_BOUNDARY_PERIODIC) continue;
        for (unsigned axes = 0; axes < (1u << n); ++axes) {
            if (std::popcount(axes) != k || ((axes >> nb) & 1u)) continue;
            // (-1)^k s_A from <a, d b>, times the sign of the boundary term of
            // the dual derivative: -s on the low side, +s on the high side.
            const Scalar s0 = ((k % 2) ? -1 : 1) * complement_sign(axes, n) *
                              boundary_sign(complement(axes, n), nb);
            const Box box = owned_cells(dm, axes);
            for (bool high : {false, true}) {
                const int plane = high ? static_cast<int>(N[nb]) : 0;
                if (plane < box.lo[nb] || plane >= box.hi[nb]) continue;
                Box face = box;
                face.lo[nb] = plane;
                face.hi[nb] = plane + 1;
                for (int kk = face.lo[2]; kk < face.hi[2]; ++kk)
                    for (int j = face.lo[1]; j < face.hi[1]; ++j)
                        for (int i = face.lo[0]; i < face.hi[0]; ++i) {
                            BoundaryPair bp;
                            bp.nb = nb;
                            bp.high = high;
                            bp.axes = axes;
                            bp.p[0] = i, bp.p[1] = j, bp.p[2] = kk;
                            for (int a = 0; a < 3; ++a) bp.q[a] = bp.p[a];
                            if (!high) bp.q[nb] = -1;
                            bp.sign = high ? s0 : -s0;
                            pairs.push_back(bp);
                        }
            }
        }
    }
    return pairs;
}

} // namespace declib::stag::detail
