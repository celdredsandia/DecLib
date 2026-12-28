// Internal: lowering of a ComposedOperator graph to the stencil representation.
#pragma once

#include <optional>
#include <string>

#include "ir/program.hpp"

namespace declib {
class LinearOperator;
} // namespace declib

namespace declib::ir {

// The program of the graph of `op` (after fusion, as it is evaluated): one
// step per node that is not an argument or a parameter, lowered to
// statements where the node's operator has a lowering (the exterior
// derivatives, the diagonal Hodge star, pointwise and value-wise maps with
// built-in functions, linear combinations, fused chains), opaque
// otherwise. Nodes on spaces other than the domain forms of a DMStag stay
// opaque.
//
// With keep_alive the program holds the operator (and so the operators of
// its nodes); the operator's own compiled program does not, which would be
// a cycle.
//
// With keep_partials the derivatives among the nodes store their partials
// where that pays when they are applied again at the same state
// (NodeBuilder::set_keeps_partials()).
Program lower(const ComposedOperator& op, bool keep_alive = true, bool keep_partials = false);

// Whether kernels are built from the programs with keep_partials: the PETSc option -declib_keep_partials (true).
bool keeps_partials();

// The program of one linear operator, or with `transpose` of its transpose
// (its gather form, Transposed::lower()), applied to one argument: a single
// step. Nothing when the operator has no statements (`why` says why, where
// the operator does). The program does not hold the operator.
std::optional<Program> lower_operator(const LinearOperator& op, bool transpose, std::string* why = nullptr);

// The program of one graph node applied to arguments in place of its
// inputs: a single step. Nothing when the node has no statements. `keep_partials` as for lower().
std::optional<Program> lower_call(const detail::ExprNode& n, std::string* why = nullptr, bool keep_partials = false);

class NodeBuilder;

// The statements of graph node n into b (its operator's lower(), or the
// lowering of a combination, pointwise product or fused chain); false when
// the node has none.
bool lower_node(NodeBuilder& b, const detail::ExprNode& n);

// Expression r with the reads of the values that `steps` write replaced by
// the statements that write them (recursively, moved to the offsets they are
// read at and zero where that point is beyond a wall, as the node-by-node
// evaluation reads a value there). Reads of other fields stay. False (with
// the reason in `why`) when r reads the value of one of the steps that is
// opaque, or exterior values that a step computes from cells beside theirs:
// those of the cells at the edge of the ghosted box come from another rank
// (Field::exterior_beside). With `beside` these are inlined too, without the
// guards that cut them off at the box: the caller checks that every read
// that results is within the ghost layers (reads_fit()).
bool inline_values(Program& p, const std::vector<Step>& steps, Ref r, Ref& out, std::string& why, bool beside = false);

// Whether field f is a temporary (Program::add_temporary()).
bool is_temporary(const Program& p, int f);

// Whether the expressions read temporaries only as the emitter inlines them
// (Step::locals): their owned values, without their exterior flags.
bool plain_temporaries(const Program& p, const std::vector<Ref>& roots);

} // namespace declib::ir
