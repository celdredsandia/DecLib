// Internal: the nodes of Expr graphs and the graph of a ComposedOperator,
// shared by the composed operators and the stencil representation (src/ir/).
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "declib/operators/composed.hpp"
#include "declib/operators/pointwise.hpp"
#include "operators/state_watch.hpp"

namespace declib {

namespace ir {
class CompiledProgram;
} // namespace ir

namespace detail {

enum class NodeKind { Argument, Parameter, Linear, Bilinear, Nonlinear, Combination, Pointwise, Fused, Nary };

struct ExprNode {
    NodeKind kind = NodeKind::Parameter;
    SpacePtr space;
    std::string name;
    std::vector<std::shared_ptr<const ExprNode>> inputs;
    std::optional<Linearization> rule;
    // Parameter
    const Form* form = nullptr;
    std::shared_ptr<const Form> owned;
    // Operators
    OpPtr linear;
    BilinearPtr bilinear;
    NonlinearPtr nonlinear;
    std::shared_ptr<const PointwiseBinaryMap> binary;
    PointwiseBinary binop = PointwiseBinary::Add;
    bool on_values = false; // Pointwise: a value-wise operation (valuewise::)
    // Combination: sum of coeffs[i] * inputs[i]
    std::vector<Scalar> coeffs;
    // Fused: a chain of pointwise operations of the inputs, in one kernel
    std::shared_ptr<const FusedKernel> fused;
    // Nary: an operator of any number of inputs
    NaryPtr nary;
};

// Evaluates node n (not an argument or parameter) on the values x of its
// inputs into y, as the node-by-node evaluation of a ComposedOperator does.
void apply_node(const ExprNode& n, const std::vector<const Form*>& x, Form& y);

// The node (inputs of n..., v) -> D_s n(inputs) v, or with `transpose` D_s n(inputs)^T v: its inputs those of n and
// an argument. With `data_covector`, a transpose's covector carries the data part that written_data_covector() gives
// (what the derived corners of natural data pass back is already in it). With `approximate_holds_point`,
// Linearization::Approximate keeps the derivative in v only.
std::shared_ptr<const ExprNode> derivative_node(std::shared_ptr<const ExprNode> n, int s, Linearization rule,
                                                bool transpose, bool data_covector = false,
                                                bool approximate_holds_point = false);

// Whether op evaluates through generated kernels: Evaluation::Compiled and
// its kernels built (compiles them at the first call; collective on the
// communicator of its output space).
bool runs_compiled(const ComposedOperator& op);

} // namespace detail

struct ComposedOperator::Impl {
    std::string name;
    std::vector<std::shared_ptr<const detail::ExprNode>> nodes; // topological order: inputs first
    std::vector<std::vector<int>> inputs;
    std::vector<int> arg_of;  // argument number of a node, or -1
    std::vector<int> arg_node; // node of an argument
    std::vector<SpacePtr> domains;
    std::vector<std::uint64_t> depends;
    std::vector<bool> exact;
    std::vector<bool> piecewise; // exact or active-branch derivatives on the active inputs
    std::vector<bool> dense;     // exact derivative on an active input dense once assembled
    std::vector<int> params; // parameter nodes
    std::vector<int> outs; // output nodes
    int out = 0;           // outs[0]
    MultiSpacePtr dom_multi, ran_multi;
    Structure structure = Structure::Nonlinear;
    bool all_exact = true;
    bool all_piecewise = true; // every active node has an exact or active-branch derivative
    bool any_dense = false;
    std::shared_ptr<void> ws; // workspace of apply()
    std::vector<Expr> out_exprs, arg_exprs; // as given, before fusion
    mutable std::map<int, DerivativeQuality> quality; // derivative_quality() by order
    // Derivative operators (tangent_operator() and the others) by kind of
    // operator, linearization and leaves; the leaves are kept alive.
    struct DerivedKey {
        int which;
        Linearization kind;
        std::vector<const void*> leaves;
        bool operator<(const DerivedKey& o) const
        {
            return std::tie(which, kind, leaves) < std::tie(o.which, o.kind, o.leaves);
        }
    };
    mutable std::map<DerivedKey, std::pair<std::vector<Expr>, ComposedPtr>> derived;
    // The linearizer of the sweeps (apply_jacobian(), apply_jacobian_transpose(),
    // apply_and_pullback()) by kind, kept with its workspace between calls.
    mutable std::map<Linearization, std::shared_ptr<void>> sweeps;
    // Evaluation::Compiled: the derived operators that apply_jacobian()
    // (which = 0) and apply_jacobian_transpose() (which = 1) run instead of
    // the sweeps, by kind; null where they cannot be built.
    mutable std::map<std::pair<int, Linearization>, std::shared_ptr<const ComposedOperator>> routed;
    // Evaluation::Compiled: the kernels, built at the first evaluation.
    Evaluation evaluation = Evaluation::PerNode;
    std::array<int, 2> row_tile{1, 1};
    mutable std::vector<std::pair<int, Schedule>> schedule; // ComposedOptions::schedule, by graph node
    std::weak_ptr<const ComposedOperator> self;
    mutable bool compile_tried = false;
    mutable std::shared_ptr<ir::CompiledProgram> compiled;
    // A graph with derivatives, applied again and again at one state: the same graph with the partials of these stored,
    // which stay while the state does.
    mutable detail::StateWatch watch;
    mutable std::vector<int> state; // the arguments and parameters that its derivatives are taken at
    mutable bool storing_tried = false;
    mutable std::shared_ptr<const ComposedOperator> storing;
    mutable bool keeps_partials = false; // this is that graph (set when it is made, before it is compiled)
    mutable int stored_without = 0;      // then: the steps that store partials in any case
    // By graph node: the graph whose kernels run in place of a linear
    // operator without statements (LinearOperator::kernel_chain()), or null.
    mutable std::vector<std::shared_ptr<const ComposedOperator>> chains;
};

} // namespace declib
