// Internal: Kokkos C++ source for the lowered steps of a program.
#pragma once

#include <string>
#include <vector>

#include "ir/program.hpp"

namespace declib::ir {

struct Emitted {
    std::string source;               // one translation unit
    std::vector<bool> compiled;       // by step: the step has a kernel, declib_step_<step>
    std::vector<std::string> reasons; // by step: why it has none (empty when it has one)
};

// One kernel per lowered step that writes every value of its output, as
// Kokkos functors over raw pointers: on host backends a parallel loop over
// grid rows with the elements of a row in an inner loop, on device backends
// a loop over the cells of the box. Slots, entries per element and offsets
// are constants of the code; extents, ghost boxes, the owned layout and
// the run-time scalars come in DeclibArgs (src/ir/kernel_abi.hpp), so one
// kernel serves every rank and resolution. The text depends only on the
// program, never on the rank.
Emitted emit(const Program& p);

} // namespace declib::ir
