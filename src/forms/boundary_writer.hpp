// Internal: lets kernels that compute natural boundary data of a result
// record that they wrote them into the form's ghosted local vector.
#pragma once

#include "declib/forms/form.hpp"

namespace declib::detail {

struct FormBoundaryWriter {
    static void mark(Form& f) { f.mark_boundary_values_set(); }
    // The writer also wrote the cells beyond two or more walls (data of their own).
    static void mark_with_corners(Form& f) { f.mark_boundary_values_set(true); }
};

} // namespace declib::detail
