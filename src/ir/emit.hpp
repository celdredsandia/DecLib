// Internal: Kokkos C++ source for the lowered steps of a program.
#pragma once

#include <string>
#include <vector>

#include "ir/group.hpp"
#include "ir/program.hpp"

namespace declib::ir {

struct Emitted {
    bool too_long = false;            // longer than emit() was asked for: no source
    std::string source;               // the translation unit compiled at run time (C entry points <kernel>_entry)
    int parts = 1;                    // the files source is cut into: with DECLIB_PART = 1, ..., parts, compiled at the same time
    std::string linked_source;        // the translation unit linked into an application ahead of time
    std::string linked_key;           // the name under which linked_source registers its kernels
    std::vector<std::string> kernels; // the kernels' names: declib_step_<step>, declib_group_<group>, declib_reduce_<step>
    std::vector<bool> compiled;       // by step: the step has a kernel, declib_step_<step>
    std::vector<std::string> reasons; // by step: why it has none (empty when it has one)
    GroupPlan plan;                   // the groups of the steps with kernels, declib_group_<group>
    std::vector<bool> reduces;        // by step: it has a reduce kernel, declib_reduce_<step> (after the groups)
    bool reduce_abi = false;          // the source declares DeclibReduce
    bool fill = false;                // the program has a fill: kernel declib_fill, last
};

// A loop body with more values than this is not worth a full optimization:
// its time grows much faster than the code and buys nothing measurable in
// code that is one branch after another (the points next to walls). The
// emitter puts such code into functions with less of it, so that the
// interior boxes are optimized in full; beside those the functions stand
// between these two comments.
inline constexpr int longest_optimized = 4000;
inline constexpr const char* long_function = " // long loop";
inline constexpr const char* long_function_end = " // end of the long loop";

// Which kernels a translation unit holds: those that evaluation runs (one
// per group, the reduce kernels, the fill), or one per lowered step, which
// the evaluations that keep every node's value (the linearizations) run and
// which are compiled only when one needs them.
enum class EmitPart { Evaluation, Steps };

// Why step s gets no kernel ("" if it gets one).
std::string no_kernel(const Program& p, const Step& s);

// One kernel per group of lowered steps (group.hpp) with the values read
// inside the group inlined (EmitPart::Evaluation), or one kernel per
// lowered step that writes every value of its output (EmitPart::Steps), as
// Kokkos functors over raw pointers: on host backends a parallel loop over
// grid rows with the elements of a row in an inner loop, on device backends
// a loop over the cells of the box. Slots, entries per element and offsets
// are constants of the code; extents, ghost boxes, the owned layout and
// the run-time scalars come in DeclibArgs (src/ir/kernel_abi.hpp), so one
// kernel serves every rank and resolution. The text depends only on the
// program, never on the rank or the build, and so does linked_key (a hash
// of the kernels' code).
//
// `most`: the longest source of interest in bytes (0: any). A kernel longer
// than that is given up while it is written, which would take gigabytes for
// the largest derivatives: too_long, with the plan and the reasons but no
// source.
Emitted emit(const Program& p, EmitPart part = EmitPart::Evaluation, std::size_t most = 0);

// The same without the source and the kernels' names: which steps have kernels, why the others have none, and the
// groups. It takes a small part of the time.
Emitted outline(const Program& p, EmitPart part = EmitPart::Evaluation);

// Leaves out the data that nobody reads, and rewrites the steps that read data outside the domain of values computed
// with them, where one kernel can then compute both (member_data.hpp, plan_groups()). By step, what it was: its statements and the field it writes.
std::map<int, std::pair<Step, Field>> join_member_data(Program& p);

} // namespace declib::ir
