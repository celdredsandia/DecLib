// Internal: products A B of linear maps where B derives exterior values of
// its result from the owned values of its input, and A reads them (i_X after
// d for a form with cells in the boundary: the exterior values of d alpha
// there are differences with alpha's own values). Applied one after the
// other, the maps pass those values on as data of the form between them; the
// product of their matrices, which hold owned values only, leaves them out.
// These interfaces give the matrix that is missing.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <petscmat.h>

#include "declib/operators/linear_operator.hpp"
#include "stag/stencil.hpp"

namespace declib::ir {
class GeneratedJacobian;
} // namespace declib::ir

namespace declib::detail {

struct ExprNode;

// A map that reads the exterior values of its input.
class ReadsExterior {
public:
    virtual ~ReadsExterior() = default;
    // The matrix of beta -> A e(beta), where e(beta) is zero inside the domain and has as exterior values outside
    // it what the rows S give from the cells of beta (a form of `from`) inside it. Null for none.
    [[nodiscard]] virtual Mat exterior_matrix(const StencilOp& S, const FormSpace& from, MatType type) const = 0;
};

// A map that derives exterior values of its result from the owned values of its input.
class DerivesExterior {
public:
    virtual ~DerivesExterior() = default;
    // The matrix of x -> A e, with e the exterior values that this map gives for the owned values x. Null for none.
    [[nodiscard]] virtual Mat through_exterior(const ReadsExterior& A, MatType type) const = 0;
};

// A map that may derive natural boundary data or exterior values of its result from the owned values of its input (the
// derivatives of a node that computes data of its result, a form continued beyond closed walls). The product of its matrix with that of a map that reads such data leaves
// their part out as well; here the whole product is probed instead (LinearOperator::assemble()).
class InjectsData {
public:
    virtual ~InjectsData() = default;
    [[nodiscard]] virtual bool injects_data() const = 0;
};

[[nodiscard]] inline bool injects_data(const LinearOperator& A)
{
    const auto* a = dynamic_cast<const InjectsData*>(&A);
    return a && a->injects_data();
}

// What the matrix product of A and B lacks (above); null for nothing.
[[nodiscard]] inline Mat exterior_product(const LinearOperator& A, const LinearOperator& B, MatType type)
{
    const auto* b = dynamic_cast<const DerivesExterior*>(&B);
    const auto* a = b ? dynamic_cast<const ReadsExterior*>(&A) : nullptr;
    return a ? b->through_exterior(*a, type) : nullptr;
}

// ReadsExterior::exterior_matrix() for a map given by the statements of a graph node (own_node(), derivative_node()),
// linear in its input `s`. Built once for one stencil S; its values follow the other inputs.
class ExteriorMatrix {
public:
    ExteriorMatrix(const ExprNode& n, int s, const StencilOp& S, const FormSpace& from);
    // `x`: the inputs of the node (entry s, and any that it does not read, may be null).
    [[nodiscard]] Mat assemble(const std::vector<const Form*>& x, MatType type) const;

private:
    std::vector<SpacePtr> in_; // of the node's inputs, and `from`
    std::shared_ptr<const ir::GeneratedJacobian> J_;
};

} // namespace declib::detail
