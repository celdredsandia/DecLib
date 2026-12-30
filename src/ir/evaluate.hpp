// Internal: a host evaluator of the stencil representation (plan
// plans/TODO-stencil-dsl.md, section I.2): what the lowerings are checked
// with, and what operators run when no kernel can be compiled.
#pragma once

#include <functional>
#include <vector>

#include "declib/forms/form.hpp"
#include "declib/stag/detail/layout.hpp"
#include "ir/program.hpp"

namespace declib::ir {

// Evaluates `p` at the arguments `args` (one per argument of the lowered
// operator) into `outputs` (one per output): the statements of lowered
// steps on the host, a few points at a time and all statements of a step
// together, opaque steps by their operators. The
// outputs receive the data of their values, as ComposedOperator::apply()
// gives them.
void evaluate(const Program& p, const std::vector<const Form*>& args, const std::vector<Form*>& outputs);

// The cells of the rank's ghosted box that the statements of `out` on
// Region::Kind::Outside visit (those inside the domain are skipped). In
// gather form (no DataWrite::faces) the whole ghosted box: nothing
// completes the ghost copies afterwards. With faces, only the cells whose
// coordinates along the axes where they lie inside the domain are owned:
// their neighbours there are within the ghost layers, and
// finish_data_part() gives the ghost copies the owners' values.
stag::detail::Box outside_box(const Field& out);

// Whether the data part that the statements of `out` write is kept: always,
// or when a field of its triggers carries natural boundary data (DataWrite).
bool keeps_data_part(const Field& out, const std::function<const Form*(int)>& form_of);

// Whether an output of exterior values gets them: always, or because a form that they are copied from has some.
bool keeps_exterior(const Field& out, const std::function<const Form*(int)>& form_of);

// After the outside statements of the step that writes `out` have written
// the cells outside the domain of y's ghosted local vector: records the
// data part as its DataWrite says (gather form: as written; faces: ghost
// copies and corners completed, or cleared when no trigger carries data).
// `form_of(f)` is the form of field f read by the step (null if none).
void finish_data_part(const Field& out, Form& y, const std::function<const Form*(int)>& form_of);

} // namespace declib::ir
