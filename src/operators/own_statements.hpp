// Internal: an operator evaluated by its own statements. Its apply(), the
// transposes of its derivatives and its matrices are programs of one step
// that its lower() writes (ir::lower_operator(), ir::lower_call()): the
// generated kernels of that one operator, built at the first use, or the
// host evaluator where kernels cannot be built.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <petscmat.h>

#include "declib/forms/form.hpp"
#include "declib/operators/bilinear_operator.hpp"
#include "declib/operators/nonlinear_operator.hpp"
#include "operators/frozen_extrusion.hpp"

namespace declib {
class BilinearOperator;
class LinearOperator;
class NaryOperator;
} // namespace declib

namespace declib::ir {
class GeneratedJacobian;
class NodeBuilder;
class Program;
} // namespace declib::ir

namespace declib::detail {

struct ExprNode;

class OwnStatements {
public:
    // Which map of the operator: its value, or its derivative in one
    // argument (the direction, or with Adjoint the covector, as a last
    // input after the arguments).
    enum class Part { Value, Tangent, Adjoint };

    OwnStatements();
    ~OwnStatements();
    OwnStatements(const OwnStatements&) = delete;
    OwnStatements& operator=(const OwnStatements&) = delete;

    // y = A x, or y = A^T x with `transpose`, with the data parts that the
    // statements write. x and y may be the same form. Collective. Throws
    // Error when `op` has no statements. Every call takes the operator that
    // holds this object: nothing here owns it.
    void run(const LinearOperator& op, bool transpose, const Form& x, Form& y);

    // The matrix of A. The host evaluator computes its entries: an operator
    // with fixed coefficients is assembled once, which does not pay for a
    // kernel. Collective.
    [[nodiscard]] Mat assemble(const LinearOperator& op, MatType type);

    // The same for an operator of any number of arguments, as the graph node
    // that `node` makes (at the first use only): y = the value at x, or the
    // derivative of the rule `rule` in argument s applied to x.back(). An
    // argument that the statements do not read (the one a multilinear
    // operator is differentiated in) may be null.
    using MakeNode = std::function<std::shared_ptr<const ExprNode>()>;
    void run(const MakeNode& node, Part part, int s, Linearization rule, const std::vector<const Form*>& x, Form& y);

    // Whether the statements give that matrix: not where the derivative goes
    // through a reduction over the grid (a dense matrix) or reads beyond the
    // ghost layers; `why` says which.
    bool has_matrix(const MakeNode& node, int s, Linearization rule, std::string& why);

    // The matrix of the derivative in argument s at x (null as above), with
    // a generated fill kernel: its values follow the arguments. Collective.
    [[nodiscard]] Mat assemble(const MakeNode& node, int s, Linearization rule, const std::vector<const Form*>& x,
                               MatType type);

    // Whether generated kernels run this part; false before its first use
    // and where the host evaluator runs it.
    [[nodiscard]] bool compiled(Part part, int s = 0, Linearization rule = Linearization::Exact) const;
    // Of a linear operator, forward or transposed.
    [[nodiscard]] bool compiled(bool transpose) const { return compiled(transpose ? Part::Adjoint : Part::Value); }

private:
    struct Key {
        Part part;
        int s;
        Linearization rule;
        bool operator<(const Key& o) const
        {
            return std::tie(part, s, rule) < std::tie(o.part, o.s, o.rule);
        }
    };
    struct Run;
    using MakeProgram = std::function<ir::Program(bool keep_partials)>;
    void run(const Key& k, const MakeProgram& program, const std::vector<const Form*>& x, Form& y);

    std::map<Key, std::unique_ptr<Run>> runs_;
    std::map<Key, std::shared_ptr<const ir::GeneratedJacobian>> matrices_;
};

// The node of `op` with its inputs as arguments, which does not own op.
std::shared_ptr<const ExprNode> own_node(const LinearOperator& op);
std::shared_ptr<const ExprNode> own_node(const BilinearOperator& op);
std::shared_ptr<const ExprNode> own_node(const NonlinearOperator& op);
std::shared_ptr<const ExprNode> own_node(const NaryOperator& op);

// The transpose of `node`, which is linear in input s, in that input, with the data parts of the covector and of the
// result (those of its adjoint node, derivative_node()): the inputs of b are the other inputs of the node, then the
// covector. False when the node has none (b.why()).
bool lower_data_transpose(const ExprNode& node, int s, ir::NodeBuilder& b);

// B(fixed, .) (s = 0) or B(., fixed) (s = 1) of a bilinear operator that
// runs its own statements: B's apply(), and its transpose and matrix in the
// other argument by B's statements. Holds `fixed` by reference. `writes`:
// whether the map writes natural boundary data for this fixed argument
// (null: when B does).
OpPtr with_fixed_argument(BilinearPtr B, int s, const Form& fixed, std::string name,
                          std::function<bool(const Form&)> writes = {});

// The statements of B(fixed, .) (s = 0) or B(., fixed) (s = 1) into b: those of B with the fixed argument read
// where it is held (its values and data parts may change between evaluations). False when B has none.
bool lower_fixed(const BilinearOperator& B, int s, const Form& fixed, ir::NodeBuilder& b);

// B(fixed, x) (s = 0) or B(x, fixed) (s = 1) and the transpose of that map, as nodes of the expressions of the
// coefficients (Lowerable): so that these maps join compiled graphs, and frozen_apply() gives nodes that are
// differentiable in the fixed argument too. Nothing when the fixed argument is no coefficient, or when the
// transpose would carry data parts.
std::optional<Expr> lower_fixed(const BilinearPtr& B, int s, const Form& fixed, const Lowerable::Coefficients& c,
                                const Expr& x);
std::optional<Expr> lower_fixed_transpose(const BilinearPtr& B, int s, const Form& fixed,
                                          const Lowerable::Coefficients& c, const Expr& y);

} // namespace declib::detail
