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

namespace declib::stag::detail {

void exchange_boundary_ghosts(DM dm, Vec local)
{
    PetscInt dim;
    DECLIB_PETSC(DMGetDimension(dm, &dim));
    const int n = static_cast<int>(dim);
    DMBoundaryType bt[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
    PetscInt N[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
    DECLIB_PETSC(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
    PetscInt gx[3] = {0, 0, 0}, gm[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetGhostCorners(dm, &gx[0], &gx[1], &gx[2], &gm[0], &gm[1], &gm[2]));
    const LocalLayout lay = local_layout(dm);
    const Slots slots = slots_of(dm, n);
    // Inclusive range of the cells of stratum `st` along `ax` in the domain.
    auto inside = [&](unsigned st, int ax, int i) {
        if (bt[ax] == DM_BOUNDARY_PERIODIC) return true;
        return i >= 0 && i <= static_cast<int>(N[ax]) - 1 + (((st >> ax) & 1u) ? 0 : 1);
    };
    for (int nb = 0; nb < n; ++nb) {
        if (bt[nb] == DM_BOUNDARY_PERIODIC) continue;
        for (bool high : {false, true}) {
            // Boundary data sit one layer out (index -1 or N along nb) on
            // the strata that span nb. Move them onto the domain plane next
            // to them (index 0 or N-1) in a scratch vector, exchange ghosts,
            // and copy the ghost copies back out.
            const int plane = high ? static_cast<int>(N[nb]) - 1 : 0;
            const int out = high ? static_cast<int>(N[nb]) : -1;
            const bool here = gx[nb] <= out && out < gx[nb] + gm[nb] && gx[nb] <= plane && plane < gx[nb] + gm[nb];
            Vec tmp, glob;
            DECLIB_PETSC(DMGetLocalVector(dm, &tmp));
            DECLIB_PETSC(DMGetGlobalVector(dm, &glob));
            DECLIB_PETSC(VecSet(tmp, 0));
            PetscScalar* t;
            PetscScalar* l;
            DECLIB_PETSC(VecGetArray(tmp, &t));
            DECLIB_PETSC(VecGetArray(local, &l));
            auto each = [&](bool owned_only, auto&& f) {
                if (!here) return;
                for (unsigned st = 0; st < (1u << n); ++st) {
                    if (!((st >> nb) & 1u)) continue;
                    const int si = stratum_index(st, n);
                    Box box;
                    if (owned_only)
                        box = owned_cells(dm, st);
                    else
                        for (int a = 0; a < n; ++a) {
                            box.lo[a] = static_cast<int>(gx[a]);
                            box.hi[a] = static_cast<int>(gx[a] + gm[a]);
                        }
                    if (plane < box.lo[nb] || plane >= box.hi[nb]) continue;
                    box.lo[nb] = plane;
                    box.hi[nb] = plane + 1;
                    for (int k = box.lo[2]; k < box.hi[2]; ++k)
                        for (int j = box.lo[1]; j < box.hi[1]; ++j)
                            for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                                const int idx[3] = {i, j, k};
                                bool ok = true;
                                for (int a = 0; a < n; ++a)
                                    if (a != nb && !inside(st, a, idx[a])) ok = false;
                                if (!ok) continue;
                                int q[3] = {i, j, k};
                                q[nb] = out;
                                for (int c = 0; c < max_components && slots.s[si][c] >= 0; ++c)
                                    f(lay.index(i, j, k, slots.s[si][c]), lay.index(q[0], q[1], q[2], slots.s[si][c]));
                            }
                }
            };
            each(true, [&](int p, int q) { t[p] = l[q]; });
            DECLIB_PETSC(VecRestoreArray(tmp, &t));
            DECLIB_PETSC(DMLocalToGlobal(dm, tmp, INSERT_VALUES, glob));
            DECLIB_PETSC(DMGlobalToLocal(dm, glob, INSERT_VALUES, tmp));
            DECLIB_PETSC(VecGetArray(tmp, &t));
            each(false, [&](int p, int q) { l[q] = t[p]; });
            DECLIB_PETSC(VecRestoreArray(tmp, &t));
            DECLIB_PETSC(VecRestoreArray(local, &l));
            DECLIB_PETSC(DMRestoreGlobalVector(dm, &glob));
            DECLIB_PETSC(DMRestoreLocalVector(dm, &tmp));
        }
    }
}

} // namespace declib::stag::detail
