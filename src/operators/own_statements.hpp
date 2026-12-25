// Internal: a linear operator evaluated by its own statements. Its apply(),
// its transpose and its matrix are the program that its lower() writes
// (ir::lower_operator()): the generated kernels of that one operator, built
// at the first use, or the host evaluator where kernels cannot be built.
#pragma once

#include <memory>

#include <petscmat.h>

#include "declib/forms/form.hpp"

namespace declib {
class LinearOperator;
} // namespace declib

namespace declib::ir {
class GeneratedJacobian;
} // namespace declib::ir

namespace declib::detail {

class OwnStatements {
public:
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

    // Whether generated kernels run the forward (or transposed) statements;
    // false before their first use and where the host evaluator runs them.
    [[nodiscard]] bool compiled(bool transpose) const;

private:
    struct Run;
    std::unique_ptr<Run> runs_[2]; // forward, transposed
    std::shared_ptr<const ir::GeneratedJacobian> matrix_;
};

} // namespace declib::detail
