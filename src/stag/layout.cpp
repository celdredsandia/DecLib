#include "declib/stag/detail/layout.hpp"

#include <algorithm>
#include <bit>

#include "stag/global_index.hpp"

#include "detail/petsc.hpp"

namespace declib::stag::detail {

LocalLayout local_layout(DM dm)
{
    LocalLayout l;
    PetscInt dim;
    PetscInt g[3] = {0, 0, 0}, n[3] = {1, 1, 1}, epe;
    DECLIB_PETSC(DMGetDimension(dm, &dim));
    DECLIB_PETSC(DMStagGetGhostCorners(dm, &g[0], &g[1], &g[2], &n[0], &n[1], &n[2]));
    DECLIB_PETSC(DMStagGetEntriesPerElement(dm, &epe));
    for (int a = 0; a < 3; ++a) {
        l.g0[a] = a < dim ? static_cast<int>(g[a]) : 0;
        l.gn[a] = a < dim ? static_cast<int>(n[a]) : 1;
    }
    l.epe = static_cast<int>(epe);
    return l;
}

Box owned_cells(DM dm, unsigned axes)
{
    Box b;
    PetscInt dim;
    PetscInt x[3] = {0, 0, 0}, m[3] = {1, 1, 1}, extra[3] = {0, 0, 0};
    DECLIB_PETSC(DMGetDimension(dm, &dim));
    DECLIB_PETSC(DMStagGetCorners(dm, &x[0], &x[1], &x[2], &m[0], &m[1], &m[2], &extra[0], &extra[1], &extra[2]));
    for (int a = 0; a < dim; ++a) {
        b.lo[a] = static_cast<int>(x[a]);
        b.hi[a] = static_cast<int>(x[a] + m[a]);
        if (!((axes >> a) & 1u)) b.hi[a] += static_cast<int>(extra[a]);
    }
    return b;
}

OwnedLayout owned_layout(DM dm)
{
    OwnedLayout l;
    PetscInt dim;
    PetscInt x[3] = {0, 0, 0}, m[3] = {1, 1, 1}, extra[3] = {0, 0, 0}, dof[4] = {0, 0, 0, 0};
    DECLIB_PETSC(DMGetDimension(dm, &dim));
    DECLIB_PETSC(DMStagGetCorners(dm, &x[0], &x[1], &x[2], &m[0], &m[1], &m[2], &extra[0], &extra[1], &extra[2]));
    DECLIB_PETSC(DMStagGetDOF(dm, &dof[0], &dof[1], &dof[2], &dof[3]));
    for (int a = 0; a < 3; ++a) {
        l.lo[a] = a < dim ? static_cast<int>(x[a]) : 0;
        l.n[a] = a < dim ? static_cast<int>(m[a]) : 1;
        if (a >= dim) extra[a] = 0;
    }
    for (unsigned mask = 0; mask < 8; ++mask) {
        PetscInt sum = 0;
        for (unsigned axes = 0; axes < (1u << dim); ++axes)
            if ((axes & mask) == 0) sum += dof[std::popcount(axes)];
        l.dofs[mask] = static_cast<int>(sum);
    }
    auto row = [&](unsigned mask) { return l.n[0] * l.dofs[mask] + (extra[0] ? l.dofs[mask | 1u] : 0); };
    l.row[0] = row(0);
    l.row[1] = row(4u);
    l.plane = l.n[1] * row(0) + (extra[1] ? row(2u) : 0);
    return l;
}

DMStagStencilLocation location_of(unsigned axes, int dim)
{
    // Low axes: the cell sits on the low plane of the element along them.
    const unsigned low = ~axes & ((1u << dim) - 1u);
    switch (dim) {
    case 1: return low ? DMSTAG_LEFT : DMSTAG_ELEMENT;
    case 2:
        switch (low) {
        case 3: return DMSTAG_DOWN_LEFT;
        case 2: return DMSTAG_DOWN;
        case 1: return DMSTAG_LEFT;
        default: return DMSTAG_ELEMENT;
        }
    default:
        switch (low) {
        case 7: return DMSTAG_BACK_DOWN_LEFT;
        case 6: return DMSTAG_BACK_DOWN;
        case 5: return DMSTAG_BACK_LEFT;
        case 3: return DMSTAG_DOWN_LEFT;
        case 4: return DMSTAG_BACK;
        case 2: return DMSTAG_DOWN;
        case 1: return DMSTAG_LEFT;
        default: return DMSTAG_ELEMENT;
        }
    }
}

int stratum_index(unsigned axes, int dim)
{
    // Strata are ordered by dimension, then by mask.
    int idx = 0;
    const int k = std::popcount(axes);
    for (unsigned m = 0; m < (1u << dim); ++m) {
        const int km = std::popcount(m);
        if (km < k || (km == k && m < axes)) ++idx;
    }
    return idx;
}

Slots slots_of(DM dm, int dim)
{
    Slots s;
    for (auto& row : s.s)
        for (int& v : row) v = -1;
    PetscInt dof[4] = {0, 0, 0, 0};
    DECLIB_PETSC(DMStagGetDOF(dm, &dof[0], &dof[1], &dof[2], &dof[3]));
    for (unsigned axes = 0; axes < (1u << dim); ++axes) {
        const int k = std::popcount(axes);
        const int si = stratum_index(axes, dim);
        if (dof[k] > max_components) throw Error("fiber rank exceeds the supported maximum");
        for (PetscInt c = 0; c < dof[k]; ++c) {
            PetscInt slot;
            DECLIB_PETSC(DMStagGetLocationSlot(dm, location_of(axes, dim), c, &slot));
            s.s[si][c] = static_cast<int>(slot);
        }
    }
    return s;
}

OwnedSlots owned_slots(DM dm, int dim, int stratum)
{
    OwnedSlots o;
    for (auto& row : o.s)
        for (int& v : row) v = -1;
    const Slots local = slots_of(dm, dim);
    PetscInt dof[4] = {0, 0, 0, 0};
    DECLIB_PETSC(DMStagGetDOF(dm, &dof[0], &dof[1], &dof[2], &dof[3]));
    unsigned axes_of[max_strata] = {};
    for (unsigned axes = 0; axes < (1u << dim); ++axes) axes_of[stratum_index(axes, dim)] = axes;
    const unsigned mine = axes_of[stratum];
    for (unsigned mask = 0; mask < 8; ++mask) {
        if (mine & mask) continue;
        for (PetscInt c = 0; c < dof[std::popcount(mine)]; ++c) {
            // The entries of the element before this one: the slots of the
            // strata present at the element that precede it.
            int before = 0;
            for (unsigned axes = 0; axes < (1u << dim); ++axes) {
                if (axes & mask) continue;
                for (PetscInt cc = 0; cc < dof[std::popcount(axes)]; ++cc)
                    if (local.s[stratum_index(axes, dim)][cc] < local.s[stratum][c]) ++before;
            }
            o.s[mask][c] = before;
        }
    }
    return o;
}

GlobalIndex::GlobalIndex(DM dm)
{
    PetscInt dim = 0;
    DECLIB_PETSC(DMGetDimension(dm, &dim));
    n_ = static_cast<int>(dim);
    PetscInt N[3] = {1, 1, 1}, r[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
    DECLIB_PETSC(DMStagGetNumRanks(dm, &r[0], &r[1], &r[2]));
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
    const PetscInt* l[3] = {nullptr, nullptr, nullptr};
    DECLIB_PETSC(DMStagGetOwnershipRanges(dm, &l[0], &l[1], &l[2]));
    for (int a = 0; a < 3; ++a) {
        const bool used = a < n_;
        N_[a] = used ? static_cast<int>(N[a]) : 1;
        ranks_[a] = used ? static_cast<int>(r[a]) : 1;
        periodic_[a] = !used || bt[a] == DM_BOUNDARY_PERIODIC;
        start_[a].assign(static_cast<std::size_t>(ranks_[a] + 1), 0);
        for (int q = 0; q < ranks_[a]; ++q)
            start_[a][q + 1] = start_[a][q] + (used ? static_cast<int>(l[a][q]) : 1);
    }
    DECLIB_PETSC(DMStagGetDOF(dm, &dof_[0], &dof_[1], &dof_[2], &dof_[3]));
    // Strata with dofs, in the order of their slots.
    std::vector<std::pair<PetscInt, unsigned>> slots;
    for (unsigned axes = 0; axes < (1u << n_); ++axes) {
        if (dof_[std::popcount(axes)] == 0) continue;
        PetscInt slot = 0;
        DECLIB_PETSC(DMStagGetLocationSlot(dm, location_of(axes, n_), 0, &slot));
        slots.emplace_back(slot, axes);
    }
    std::sort(slots.begin(), slots.end());
    for (const auto& s : slots) order_.push_back(s.second);
    // Tables of dofs_at() and within() (without the component), which every
    // index computation reads several times.
    for (unsigned dummy = 0; dummy < 8; ++dummy) {
        PetscInt sum = 0;
        for (unsigned t : order_) {
            within_[t][dummy] = sum;
            if ((t & dummy) == 0) sum += dof_[std::popcount(t)];
        }
        dofs_at_[dummy] = sum;
    }
    for (unsigned t = 0; t < 8; ++t) has_dofs_[t] = false;
    for (unsigned t : order_) has_dofs_[t] = true;
    // First global index of each rank, ranks in x-fastest order.
    const int nranks = ranks_[0] * ranks_[1] * ranks_[2];
    rank_offset_.assign(static_cast<std::size_t>(nranks + 1), 0);
    for (int q = 0; q < nranks; ++q) {
        const int rr[3] = {q % ranks_[0], (q / ranks_[0]) % ranks_[1], q / (ranks_[0] * ranks_[1])};
        rank_offset_[q + 1] = rank_offset_[q] + rank_size(rr);
    }
}

PetscInt GlobalIndex::dofs_at(unsigned dummy) const { return dofs_at_[dummy & 7u]; }

PetscInt GlobalIndex::within(unsigned axes, int c, unsigned dummy) const
{
    if (axes > 7u || !has_dofs_[axes]) throw Error("GlobalIndex: the stratum carries no dofs");
    return within_[axes][dummy & 7u] + c;
}

PetscInt GlobalIndex::rank_size(const int* r) const
{
    PetscInt cnt[3];
    bool extra[3];
    for (int a = 0; a < 3; ++a) {
        cnt[a] = start_[a][r[a] + 1] - start_[a][r[a]];
        extra[a] = !periodic_[a] && r[a] == ranks_[a] - 1;
    }
    auto row = [&](unsigned m) { return cnt[0] * dofs_at(m) + (extra[0] ? dofs_at(m | 1u) : 0); };
    auto plane = [&](unsigned m) { return cnt[1] * row(m) + (extra[1] ? row(m | 2u) : 0); };
    return cnt[2] * plane(0) + (extra[2] ? plane(4u) : 0);
}

PetscInt GlobalIndex::operator()(unsigned axes, int i, int j, int k, int c) const
{
    const int idx[3] = {i, j, k};
    int r[3], loc[3];
    PetscInt cnt[3];
    bool extra[3];
    for (int a = 0; a < 3; ++a) {
        const auto& st = start_[a];
        int q = 0;
        if (ranks_[a] > 1) {
            q = static_cast<int>(std::upper_bound(st.begin(), st.end(), idx[a]) - st.begin()) - 1;
            q = std::clamp(q, 0, ranks_[a] - 1);
        }
        r[a] = q;
        loc[a] = idx[a] - st[q];
        cnt[a] = st[q + 1] - st[q];
        extra[a] = !periodic_[a] && q == ranks_[a] - 1;
    }
    auto row = [&](unsigned m) { return cnt[0] * dofs_at(m) + (extra[0] ? dofs_at(m | 1u) : 0); };
    auto plane = [&](unsigned m) { return cnt[1] * row(m) + (extra[1] ? row(m | 2u) : 0); };
    const unsigned mz = loc[2] == cnt[2] ? 4u : 0u;
    const unsigned my = loc[1] == cnt[1] ? 2u : 0u;
    const unsigned mx = loc[0] == cnt[0] ? 1u : 0u;
    const int rank = r[0] + ranks_[0] * (r[1] + ranks_[1] * r[2]);
    return rank_offset_[rank] + loc[2] * plane(0) + loc[1] * row(mz) + loc[0] * dofs_at(mz | my) +
           within(axes, c, mz | my | mx);
}

} // namespace declib::stag::detail
