// Internal: global (PETSc) indices of DMStag points owned by any rank.
#pragma once

#include <array>
#include <vector>

#include <petscdmstag.h>

#include "declib/core/types.hpp"

namespace declib::stag::detail {

// The global vector index of any point of a DMStag, computed from the
// ownership ranges and the DMStag layout of the global vector (ranks in
// x-fastest order; on each rank the owned elements in k, j, i order, plus
// one extra layer on the last rank of a non-periodic axis that holds the
// points on the high boundary; at each element the dofs of the strata
// present there, in DMStag slot order). Unlike the local-to-global mapping
// it reaches points beyond the ghost layers, so operators whose rows reach
// further than the topology's stencil width can assemble with global COO
// indices.
class GlobalIndex {
public:
    explicit GlobalIndex(DM dm);

    // Global index of component c of the point of the stratum with axis
    // mask `axes` at element (i, j, k). Indices must be inside the domain
    // (wrapped on periodic axes): 0 <= i < N, or i == N on a non-periodic
    // axis that the stratum does not span.
    [[nodiscard]] PetscInt operator()(unsigned axes, int i, int j, int k, int c) const;

private:
    int n_ = 1;
    int N_[3] = {1, 1, 1};
    bool periodic_[3] = {true, true, true};
    int ranks_[3] = {1, 1, 1};
    std::array<std::vector<int>, 3> start_; // first element of each rank, per axis (size ranks + 1)
    std::vector<PetscInt> rank_offset_;     // first global index of each rank
    PetscInt dof_[4] = {0, 0, 0, 0};
    std::vector<unsigned> order_; // strata with dofs, in slot order
    PetscInt dofs_at_[8] = {0, 0, 0, 0, 0, 0, 0, 0}; // dofs_at() per dummy mask
    PetscInt within_[8][8] = {};                       // within() per stratum and dummy mask, component 0
    bool has_dofs_[8] = {};                            // strata with dofs

    [[nodiscard]] PetscInt dofs_at(unsigned dummy) const;
    [[nodiscard]] PetscInt within(unsigned axes, int c, unsigned dummy) const;
    [[nodiscard]] PetscInt rank_size(const int* r) const;
};

} // namespace declib::stag::detail
