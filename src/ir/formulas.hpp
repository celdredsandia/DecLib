// Internal: the formulas that the bodies of a source repeat.
#pragma once

#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

#include "ir/program.hpp"

namespace declib::ir {

// The values that one loop body computes, as a graph: the values children
// first, each with the operation that makes it from others.
struct FormulaGraph {
    enum class Kind : unsigned char {
        Operation, // may become part of a formula
        Literal,   // a number: part of the formula that uses it
        Input,     // read from memory (or a run-time scalar, or a condition): may be read before a branch that uses it
        Other      // computed in the body only (a call of a PointFunction, a matrix row)
    };
    std::vector<Kind> kind;
    std::vector<int> op;        // values of equal op are the same function of what they are made from
    std::vector<int> first;     // value v is made from from[first[v]] ... from[first[v + 1] - 1]
    std::vector<int> from;
    std::vector<int> path;      // the block that computes it
    std::vector<char> used;     // the body itself uses it
    std::vector<int> around{-1}; // the block around each block: 0 is the body, the others are branches of selects

    FormulaGraph() { first.push_back(0); }
    int add(Kind k, int operation, const std::vector<int>& made_from, int block)
    {
        kind.push_back(k);
        op.push_back(operation);
        from.insert(from.end(), made_from.begin(), made_from.end());
        first.push_back(static_cast<int>(from.size()));
        path.push_back(block);
        used.push_back(0);
        return static_cast<int>(kind.size()) - 1;
    }
    [[nodiscard]] int size() const { return static_cast<int>(kind.size()); }
    // Equal for graphs that compute the same in the same order (from values read anywhere).
    [[nodiscard]] std::uint64_t hash() const;
};

// A formula: values made from inputs and from each other, some of them its results.
struct Formula {
    struct Value {
        int op = 0;
        std::vector<int> from; // >= 0: a value of the formula before this one; -1 - q: input q; or a literal, at -1 -
                               // inputs - q: literals[q]
    };
    std::vector<Value> values;
    int inputs = 0;
    std::vector<int> literals; // the ops of the numbers it uses
    std::vector<int> results;  // indices into values
};

// One use of a formula in a body: which values of the body's graph are its inputs and its results (-1: not used
// here), and every value it computes.
struct FormulaCall {
    int formula = 0;
    int path = 0;
    std::vector<int> inputs;
    std::vector<int> results;
    std::vector<int> values;
};

// Finds the parts of the graphs `graphs` that occur several times, equal up to what they read, and makes each a
// formula where calling it shortens the code. calls[g]: the calls in graph g; the values of no call stay as they are.
//
// The search merges values into groups, always the pair of neighbours that occurs most profitably as often as the
// two groups themselves do: as byte-pair encoding does with the letters of a text. All copies of a reconstruction grow
// together until they reach what they do not have in common. A group is always computed in one block, whole branches of
// a select included, and never both feeds and needs another value.
std::vector<Formula> find_formulas(const std::vector<FormulaGraph>& graphs, std::vector<std::vector<FormulaCall>>& calls);

} // namespace declib::ir
