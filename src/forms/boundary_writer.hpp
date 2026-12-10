// Internal: lets kernels that compute natural boundary data of a result
// record that they wrote them into the form's ghosted local vector.
#pragma once

#include "declib/forms/form.hpp"

namespace declib::detail {

struct FormBoundaryWriter {
    static void mark(Form& f) { f.mark_boundary_values_set(); }
};

} // namespace declib::detail
