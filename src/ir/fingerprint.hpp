// Internal: a number for everything the source of a program's kernels depends on, to find them without writing it.
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "ir/emit.hpp"
#include "ir/program.hpp"

namespace declib::ir {

using Fingerprint = std::array<std::uint64_t, 2>;

// The fingerprint of what emit(p, part, most) reads: the program with its tables, schedules and names, the entries per
// element, slots, ghost layers and periodic axes of its fields' grids, and the emitter itself (a digest of its source
// files, taken when the library is built); and of `build`, which says how the source is compiled. Programs with one
// fingerprint have one source. The reverse does not hold: of programs that differ in what the emitter leaves out, the
// sources, and so the kernels, are the same. The values of run-time scalars do not count.
//
// Whatever emit() or plan_groups() start to read has to be added here (-declib_kernels_index verify, which the weekly
// test run sets, compares).
Fingerprint fingerprint(const Program& p, EmitPart part, std::size_t most, const std::string& build);

} // namespace declib::ir
