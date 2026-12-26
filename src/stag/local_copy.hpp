// Internal: the ghosted local values of a global vector, for reading on the host.
#pragma once

#include <petscdm.h>

#include "detail/petsc.hpp"

namespace declib::detail {

class LocalCopy {
public:
    LocalCopy(DM dm, Vec global) : dm_(dm)
    {
        DECLIB_PETSC(DMGetLocalVector(dm_, &loc_));
        DECLIB_PETSC(DMGlobalToLocal(dm_, global, INSERT_VALUES, loc_));
        DECLIB_PETSC(VecGetArrayRead(loc_, &a_));
    }
    ~LocalCopy()
    {
        VecRestoreArrayRead(loc_, &a_);
        DMRestoreLocalVector(dm_, &loc_);
    }
    LocalCopy(const LocalCopy&) = delete;
    LocalCopy& operator=(const LocalCopy&) = delete;
    PetscScalar operator[](int i) const { return a_[i]; }

private:
    DM dm_;
    Vec loc_ = nullptr;
    const PetscScalar* a_ = nullptr;
};

} // namespace declib::detail
