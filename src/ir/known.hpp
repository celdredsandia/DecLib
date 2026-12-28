// Conditions that hold on whole parts of a grid, and what is known where they do.
//
// A formula next to a wall differs by the class of the point: its selects compare an entry of a table of small whole
// numbers (the wall class of a face) or the flag of a form with exterior values (Program::exterior_flag()). Where one
// of these conditions is known to hold, the others on the same entry are decided too. Derivatives use this to
// differentiate the classes apart (gradient()), and the generated kernels to give each class a loop of its own.
#pragma once

#include <functional>
#include <map>
#include <vector>

#include "ir/program.hpp"

namespace declib::ir {

class Known {
public:
    explicit Known(const Program& p) : p_(&p) {}

    // The entry or flag that condition c compares, its only operand that is not a constant; -1: another condition.
    [[nodiscard]] Ref subject(Ref c) const;
    // Whether subject x is the flag of a form.
    [[nodiscard]] bool is_flag(Ref x) const { return p_->node(x).op == Op::Scalar; }
    // 1: c holds (c >= 0), 0: it does not, -1: not known.
    [[nodiscard]] int decided(Ref c) const;
    // What is known where c holds, or where it does not. (c has a subject.)
    [[nodiscard]] Known where(Ref c, bool holding) const;
    // The same where subject x is v.
    [[nodiscard]] Known where(Ref x, Scalar v) const;
    // The values that an entry or a flag can have; none: it takes others than a few small whole numbers.
    [[nodiscard]] const std::vector<Scalar>& values_of(Ref x) const;
    // The one that an entry has away from the walls (the longest run of its table).
    [[nodiscard]] Scalar interior_value(Ref x) const;

private:
    [[nodiscard]] bool holds(Ref c, Ref x, Scalar v) const { return PetscRealPart(value(c, x, v)) >= 0; }
    [[nodiscard]] Scalar value(Ref r, Ref x, Scalar v) const;

    const Program* p_;
    mutable std::map<Ref, std::vector<Scalar>> values_;
};

// The condition of a select in the expressions `roots` that `which` accepts, the first from the roots; -1: none. With
// `known` the branches that are not taken are left out.
Ref find_condition(const Program& p, const std::vector<Ref>& roots, const std::function<bool(Ref)>& which,
                   const Known* known = nullptr);

// Whether r is zero whatever its other operands are (as finite numbers), given what is `known` and that the reads
// `zero` accepts are zero. False: it may not be.
bool vanishes(const Program& p, Ref r, const Known& known, const std::function<bool(const Access&)>& zero);

// The class of a point: the value of an entry or flag there, and within it that of the next, down to a case.
struct ClassTree {
    struct Node {
        Ref subject = -1;                          // -1: a case
        std::vector<std::pair<Scalar, int>> next;  // by value of the subject, a node
        int which = -1;                            // of a case: its number
    };
    std::vector<Node> nodes; // the first is the root; empty: no classes
    std::vector<Known> cases;
};

// The classes that are worth a loop of their own in the code of `roots`: those of the entry that leaves out the most
// operations, at least a quarter, and so on for the points away from the walls of that entry. (Points near two walls
// keep the conditions of the second in their loop: they are few, and the classes would be multiplied.)
ClassTree classes_of(const Program& p, const std::vector<Ref>& roots);

} // namespace declib::ir
