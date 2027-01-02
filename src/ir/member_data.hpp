// Values with data outside the domain that the steps of one kernel compute and read.
//
// A kernel computes the values of its steps that others of its steps read on the spot (Group::inlined), without storing
// them: zero beyond the walls. A value with a data part (Region::Kind::Outside) is not zero there: a step reads it as
//
//   inside(q) x(q) + outside(q) d(q),   q = p + offset,
//
// with d the statement that writes the data part, and so reads no data of x. Then it can join the kernel that computes
// x (plan_groups()). Away from the walls no point q is outside, and the loops leave the second term out.
#pragma once

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <vector>

#include "ir/derivative.hpp"
#include "ir/program.hpp"

namespace declib::detail {
struct CornerValues;
}

namespace declib::ir {

// Whether step s reads the data part or the exterior values of field f, or keeps its own only where f has some.
bool reads_data_of(const Program& p, const Step& s, int f);

// The axes with walls along which the point p + o of `stratum` can lie outside the domain, p a point of the domain that a
// statement on `reader` writes.
unsigned ways_out(int dim, const std::array<bool, 3>& periodic, unsigned stratum, unsigned reader, const Offset& o);

class MemberData {
public:
    explicit MemberData(Program& p);
    ~MemberData();
    MemberData(const MemberData&) = delete;
    MemberData& operator=(const MemberData&) = delete;

    // Whether some step has a data part or exterior values that others may read.
    [[nodiscard]] bool any() const;
    // Leaves out the statements that write the data part or the exterior values of a value nobody reads them of: neither
    // a later step nor the program's caller (unless `returned`, the caller uses the owned values of the outputs only).
    // `compiled`: the steps with kernels; the others read their inputs whole.
    void drop_unread(const std::vector<bool>& compiled, bool returned = true);
    // Rewrites step s so that it reads no data of `fields`, values of steps before it. False where it cannot (the step
    // stays as it was).
    bool join(std::size_t s, const std::set<int>& fields);
    // Takes the last join() back.
    void undo();
    // The steps that drop_unread() and join() rewrote, as they were, with the fields they write.
    [[nodiscard]] std::map<int, std::pair<Step, Field>> take_joined() { return std::move(joined_); }

private:
    // What replaces the reads of a field.
    struct Source {
        const Step* step = nullptr;
        std::map<std::pair<unsigned, int>, Ref> outside, exterior; // by stratum and component
        bool corners = false;                                      // where walls meet, derived from the rest
    };
    std::optional<Source> source(int f);
    Ref data_at(int f, const Source& x, const Access& a, bool corners);

    Program& p_;
    std::map<int, std::size_t> step_of_;
    std::map<int, std::unique_ptr<detail::CornerValues>> corners_; // by field
    std::map<Offset, ShiftMemo> shifts_;
    std::map<int, std::pair<Step, Field>> joined_;
    int last_ = -1; // the step that join() rewrote last, and what it was before
    std::pair<Step, Field> before_;
};

} // namespace declib::ir
