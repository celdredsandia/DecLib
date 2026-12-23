// Internal: lets kernels that compute natural boundary data of a result
// record that they wrote them into the form's ghosted local vector.
#pragma once

#include "declib/forms/form.hpp"

namespace declib::detail {

struct FormBoundaryWriter {
    static void mark(Form& f) { f.mark_boundary_values_set(); }
    // The writer also wrote the cells beyond two or more walls (data of their own).
    static void mark_with_corners(Form& f) { f.mark_boundary_values_set(true); }
    // The writer wrote the data part of a covector (the transpose of an
    // operator that reads data) into the cells outside the domain of the
    // local vector, copies included: sum the copies, give each the sum, and
    // keep the result as it is (no derived corners).
    static void mark_covector(Form& f) { f.mark_covector_data(); }
    // As mark_covector(), for a writer that gave every copy of a cell
    // outside the domain its full value (the gather-form adjoints of
    // generated kernels): nothing to sum.
    static void mark_gathered(Form& f) { f.mark_covector_data(false); }
    // As Form::clear_data(), for a writer that then writes all owned values:
    // the ghosted local vector, zero, its owned and ghost values refreshed
    // by the next Form::local_vec() after the global vector has changed.
    static Vec cleared(Form& f) { return f.cleared_local(); }
};

} // namespace declib::detail
