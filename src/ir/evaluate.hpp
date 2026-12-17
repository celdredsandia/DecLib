// Internal: a host evaluator of the stencil representation, for the tests
// of the lowerings (plan plans/TODO-stencil-dsl.md, section I.2). It is
// written for clarity, not speed.
#pragma once

#include <vector>

#include "declib/forms/form.hpp"
#include "ir/program.hpp"

namespace declib::ir {

// Evaluates `p` at the arguments `args` (one per argument of the lowered
// operator) into `outputs` (one per output): the statements of lowered
// steps point by point on the host, opaque steps by their operators. The
// outputs receive the data of their values, as ComposedOperator::apply()
// gives them.
void evaluate(const Program& p, const std::vector<const Form*>& args, const std::vector<Form*>& outputs);

} // namespace declib::ir
