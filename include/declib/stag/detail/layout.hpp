// Internal: index arithmetic on ghosted DMStag local vectors.
#pragma once

#include <array>

#include <petscdmstag.h>

#include "declib/core/types.hpp"

namespace declib::stag::detail {

/// Maximum number of strata (2^3) and fiber components handled by kernels.
inline constexpr int max_strata = 8;

// Ghosted local layout of a DMStag, always padded to three axes. Element
// indices are global; entries for each point are contiguous.
struct LocalLayout {
    int g0[3] = {0, 0, 0}; // first ghosted element index per axis
    int gn[3] = {1, 1, 1}; // ghosted extent per axis
    int epe = 0;           // entries per element (point)

    KOKKOS_INLINE_FUNCTION int index(int i, int j, int k, int slot) const
    {
        return (((k - g0[2]) * gn[1] + (j - g0[1])) * gn[0] + (i - g0[0])) * epe + slot;
    }
};

// Half-open box of element indices, padded to three axes.
struct Box {
    int lo[3] = {0, 0, 0};
    int hi[3] = {1, 1, 1};

    [[nodiscard]] long size() const
    {
        long s = 1;
        for (int a = 0; a < 3; ++a) s *= (hi[a] > lo[a] ? hi[a] - lo[a] : 0);
        return s;
    }
};

// Layout of the ghosted local vector of `dm`.
LocalLayout local_layout(DM dm);

// Elements owned by this rank at which cells of the stratum with axis mask
// `axes` exist: one extra plane on the high boundary of non-periodic axes
// for strata that do not extend along that axis.
Box owned_cells(DM dm, unsigned axes);

// Layout of the part of the global vector of a DMStag that this rank owns,
// padded to three axes: the owned elements in k, j, i order and, on the last
// rank of a non-periodic axis, one extra layer of elements for the points on
// the high boundary; at each element the dofs of the strata present there
// (those that do not extend along an axis on whose extra layer the element
// lies), in slot order.
struct OwnedLayout {
    int lo[3] = {0, 0, 0}; // first owned element per axis
    int n[3] = {1, 1, 1};  // owned elements per axis, without the extra layer
    int dofs[8] = {};      // entries of an element, by the mask of the axes on whose extra layer it lies
    int row[2] = {0, 0};   // entries of a row of elements along the first axis, off and on the extra layer of the third
    int plane = 0;         // entries of a plane of rows off the extra layer of the third axis

    // Mask of the axes on whose extra layer the element (i, j, k) lies.
    KOKKOS_INLINE_FUNCTION unsigned extra(int i, int j, int k) const
    {
        return (i - lo[0] == n[0] ? 1u : 0u) | (j - lo[1] == n[1] ? 2u : 0u) | (k - lo[2] == n[2] ? 4u : 0u);
    }

    // Index of the first entry of the element (i, j, k); the entries of a
    // stratum follow at its owned_slots() position.
    KOKKOS_INLINE_FUNCTION int element(int i, int j, int k) const
    {
        const unsigned my = j - lo[1] == n[1] ? 2u : 0u;
        const unsigned mz = k - lo[2] == n[2] ? 4u : 0u;
        return (k - lo[2]) * plane + (j - lo[1]) * row[mz >> 2] + (i - lo[0]) * dofs[my | mz];
    }
};

// Layout of the owned part of the global vector of `dm`.
OwnedLayout owned_layout(DM dm);

// DMStag location of the stratum with axis mask `axes` in dimension `dim`.
DMStagStencilLocation location_of(unsigned axes, int dim);

// Index of the stratum with axis mask `axes` in Topology::all_strata().
int stratum_index(unsigned axes, int dim);

// Slots of every stratum and component in `dm`: slots[s][c], or -1 where the
// stratum carries no dofs. `ncomp` is at most `max_components`.
inline constexpr int max_components = 9;
struct Slots {
    int s[max_strata][max_components];
};
Slots slots_of(DM dm, int dim);

// Positions within an element of the owned part of the global vector
// (OwnedLayout): s[m][c] for component c of the stratum with index
// `stratum` at an element on the extra layers of the axes in the mask m, or
// -1 where the stratum is absent (it extends along one of those axes or
// carries no dofs).
struct OwnedSlots {
    int s[8][max_components];
};
OwnedSlots owned_slots(DM dm, int dim, int stratum);

} // namespace declib::stag::detail
