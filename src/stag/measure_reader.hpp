// Internal: host read access to a structured cell measure field.
#pragma once

#include "declib/geometry/cell_field.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "stag/cell_field.hpp"

namespace declib::detail {

// Local value of a measure (or any one-dof-per-cell) field at (stratum T, index).
class MeasureReader {
public:
    MeasureReader(const CellField& f, int n) : n_(n)
    {
        const auto& sf = dynamic_cast<const stag::detail::StagCellField&>(f);
        layout_ = stag::detail::local_layout(sf.dm());
        slots_ = stag::detail::slots_of(sf.dm(), n);
        vec_ = f.local_vec();
        DECLIB_PETSC(VecGetArrayRead(vec_, &a_));
    }
    ~MeasureReader() { VecRestoreArrayRead(vec_, &a_); }
    MeasureReader(const MeasureReader&) = delete;
    MeasureReader& operator=(const MeasureReader&) = delete;
    Real operator()(unsigned T, const int* i) const
    {
        return a_[layout_.index(i[0], i[1], i[2], slots_.s[stag::detail::stratum_index(T, n_)][0])];
    }

private:
    int n_;
    stag::detail::LocalLayout layout_;
    stag::detail::Slots slots_;
    Vec vec_;
    const PetscScalar* a_ = nullptr;
};

} // namespace declib::detail
