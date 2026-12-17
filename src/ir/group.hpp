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
struct Group {
    std::vector<int> steps;     // the program's steps, in order
    std::vector<int> writes;    // fields written, in step order (the kernel's output slots)
    std::vector<int> inlined;   // member fields that are inlined where the group reads them
    std::map<int, Reach> reads; // the fields the kernel reads, with their offsets
    std::string split;          // why the next step starts a new group ("" if it does not, or
                                // the group ends at an opaque step or the end)
};

struct GroupPlan {
    std::vector<Group> groups;
    std::vector<int> group_of_step; // -1 for steps without a kernel
};

// Groups the steps that have kernels (has_kernel, by step). A step joins
// the group of the steps before it unless an inlined read would need more
// ghost layers than the field has (its DMStag's stencil width; the halo
// analysis of G.3) or reads a value of the group that cannot be inlined
// (one with data outside the domain); then it starts a new group and the
// values it reads are written and exchanged.
GroupPlan plan_groups(const Program& p, const std::vector<bool>& has_kernel);

// The ghost layers of the DMStag of field f, and whether each axis is periodic.
int stencil_width(const Field& f);
std::array<bool, 3> periodic_axes(DM dm);

} // namespace declib::ir
