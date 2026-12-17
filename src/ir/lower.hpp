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
Program lower(const ComposedOperator& op);

} // namespace declib::ir
