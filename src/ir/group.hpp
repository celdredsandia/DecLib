// Internal: groups of lowered steps that run as one kernel (section G.1 to
// G.3 of plans/TODO-stencil-dsl.md).
#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include "ir/program.hpp"

namespace declib::ir {

// Where a statement reads a field once the values of its group are
// inlined. Relative to the point p it writes: lo[a] <= offset[a] <= hi[a]
// (what the ghost layers between ranks and across periodic axes must
// hold). At the walls of a non-periodic axis, the element indices read
// lie in [wlo[a], N[a] + whi[a]]: an inlined value is zero beyond the wall
// (its reads there do not count), and a statement on a stratum that does
// not extend along the axis also writes the extra plane at N.
struct Reach {
    std::array<int, 3> lo{0, 0, 0};
    std::array<int, 3> hi{0, 0, 0};
    std::array<int, 3> wlo{0, 0, 0};
    std::array<int, 3> whi{0, 0, 0};
};

// Consecutive lowered steps with kernels. The values a step reads from an
// earlier step of the group are inlined (recomputed at the offsets it reads
// them at, zero beyond a wall as the node-by-node evaluation reads them);
// the values that a step outside the group or an output reads are written.
class MemberData;

struct Group {
    std::vector<int> steps;     // the program's steps, in order
    std::vector<int> writes;    // fields written, in step order (the kernel's output slots)
    std::vector<int> inlined;   // member fields that are inlined where the group reads them
    std::map<int, Reach> reads; // the fields the kernel reads, with their offsets
    std::string split;          // why the next step starts a new group ("" if it does not, or
                                // the group ends at an opaque step or the end)
    std::vector<int> skipped;   // steps without kernels between its first and last step, which
                                // read none of its values and run before its kernel
    // By inlined field: the cost model's account of it (what one point of it
    // costs, how many times the group computes it per point).
    std::map<int, std::string> notes;
    // Inlined fields computed into rolling buffers (Schedule::Buffer): members
    // and temporaries of the steps (Step::locals), each once per point and
    // loop nest that reads it, with the notes of the temporaries.
    std::vector<int> buffered;
};

struct GroupPlan {
    std::vector<Group> groups;
    std::vector<int> group_of_step; // -1 for steps without a kernel
};

// The cost model of section G.2, in weighted operations per point: an
// addition or multiplication, a load or a table entry counts 1, a division
// 4, a square root 4, a select 8 (a branch keeps the row loop from
// vectorizing), a transcendental function 16, a dot of K values 2K. Writing a value of a step and reading it back after its ghost
// layers are exchanged (materializing it) counts `materialize_cost` per
// value, measured on host (tools/studies/stencil-dsl/results-step6a.txt).
inline constexpr double materialize_cost = 30.0;

// Buffering a value (Schedule::Buffer, host backends) computes it once per
// point of a box around each tile, buffer_overhead points per point of the
// tile, stores it (buffer_cost per value) and loads it where it is read (1
// per read); a kernel with buffers runs its statements in one loop nest, so
// each value is buffered once.
inline constexpr double buffer_overhead = 1.1;
inline constexpr double buffer_cost = 2.0;

// The statements of a step's stored temporaries (Step::stored) in the
// passes they are computed in: a temporary that reads others of them
// (relay_wide_reads()) comes in a pass after these, whose ghost layers are
// exchanged in between. Each pass has a kernel (declib_partials_<step>,
// declib_partials_<step>_<pass> from the second one on). The temporaries
// that only the statements for exterior values or outside cells need are
// passes of their own, which a launch leaves out when the output keeps no
// such values; so are those that depend on the direction of a derivative,
// since a launch leaves out the others while what they read stays the same.
std::vector<StoredPass> stored_passes(const Program& p, const Step& s);

// The weighted operations of one evaluation of expression `root`, each
// distinct node counted once; a read of a field in `inlined` (field ->
// (stratum, component) -> cost) counts the cost of the inlined value. Of a
// select by the class of the point next to a wall only the branch away from
// the walls counts.
using InlinedCosts = std::map<int, std::map<std::pair<unsigned, int>, double>>;
double expression_cost(const Program& p, Ref root, const InlinedCosts& inlined = {});
// The same for several expressions evaluated at the same point, the nodes
// they share counted once.
double expression_cost(const Program& p, const std::vector<Ref>& roots, const InlinedCosts& inlined = {});

// Moves every step that uses a call of a PointFunction directly behind the
// first step that uses the same call, where the values it reads are there. A
// function with several outputs gives one step per output; what reads them (a
// face mean, a difference) often ends the group that computes them
// (plan_groups()), and the next output's step in another group would call the
// function again at every point. In one group they share the call. Programs
// without calls keep their order. True if a step moved.
bool gather_calls(Program& p);

// Groups the steps that have kernels (has_kernel, by step). A step joins
// the group of the steps before it unless
// - an inlined read would need more ghost layers than the field has (its
//   DMStag's stencil width; the halo analysis of G.3),
// - it reads data outside the domain of a value of the group, which is
//   inlined without them (with `data`, the step computes them itself where
//   it can: member_data.hpp),
// - it reads a value of the group whose schedule (Program::schedule) is
//   Materialize, or
// - with Schedule::Auto, recomputing the values of the group that it reads
//   at each of their offsets costs more than computing them once, writing
//   them and reading them back (materialize_cost per value);
// then it starts a new group and the values it reads are written and
// exchanged. A step without a kernel that reads no value of the current
// group does not end it: it runs before the group's kernel, which runs at
// the group's last step (Group::skipped).
//
// With `buffers` (host backends), a member whose recomputation costs more
// than computing it once into a rolling buffer, and less than materializing,
// is buffered instead (Group::buffered), as are the members with
// Schedule::Buffer and the temporaries of each step that buffered_locals()
// chooses. A value whose call of a PointFunction another step uses too is
// not buffered with Schedule::Auto: materialized, the outputs of the call
// come from one loop, and a buffer of each would repeat it.
GroupPlan plan_groups(const Program& p, const std::vector<bool>& has_kernel, bool buffers = false,
                      MemberData* data = nullptr);


// The temporaries of step s (Step::locals) that the cost model buffers:
// those whose inlined evaluations, at every offset they are read at, cost
// more than computing them once per point into a buffer. Empty without
// `buffers`. With `notes`, the account of each temporary read.
std::vector<int> buffered_locals(const Program& p, const Step& s, bool buffers,
                                 std::map<int, std::string>* notes = nullptr);

// The ghost layers of the DMStag of field f, and whether each axis is periodic.
int stencil_width(const Field& f);
std::array<bool, 3> periodic_axes(DM dm);

} // namespace declib::ir
