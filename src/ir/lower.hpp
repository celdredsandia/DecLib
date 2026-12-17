// Internal: lowering of a ComposedOperator graph to the stencil representation.
#pragma once

#include "ir/program.hpp"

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
Program lower(const ComposedOperator& op, bool keep_alive = true);

class NodeBuilder;

// The statements of graph node n into b (its operator's lower(), or the
// lowering of a combination, pointwise product or fused chain); false when
// the node has none.
bool lower_node(NodeBuilder& b, const detail::ExprNode& n);

} // namespace declib::ir
