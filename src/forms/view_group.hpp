// Component views of a MultiForm: forms whose global vectors share memory
// with slices of one monolithic vector.
#pragma once

#include <vector>

#include <petscvec.h>

namespace declib::detail {

// The monolithic vector and its component vectors. Writes through one of
// them do not change the PetscObjectState of the others, so cached data
// keyed on that state (ghost values, PETSc's cached norms, frozen
// operators) would go stale. sync() raises the state of the component
// vectors after a write through the monolithic one, and that of the
// monolithic vector after a write through a component; every accessor of
// the vectors calls it.
struct ViewGroup {
    Vec parent = nullptr;       // referenced
    std::vector<Vec> children;  // referenced
    PetscObjectState seen_parent = 0;
    std::vector<PetscObjectState> seen_children;

    ViewGroup() = default;
    ViewGroup(const ViewGroup&) = delete;
    ViewGroup& operator=(const ViewGroup&) = delete;
    ~ViewGroup();

    // Record the current states, after construction.
    void record() noexcept;
    void sync() noexcept;
};

} // namespace declib::detail
