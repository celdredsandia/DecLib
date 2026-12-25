// Internal: generated assembly (plan plans/TODO-stencil-dsl.md, section H.7).
// The block (output, argument) of the Jacobian of a composed operator whose
// nodes on the paths between them all lower: the tangent of the output's
// statements, inlined along the graph, is a sum over the reads of the
// argument (the columns) of coefficients (expressions of the point); the
// pattern of the matrix is fixed when it is built, and a generated kernel
// fills the values.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <petscmat.h>

#include "declib/forms/form.hpp"

namespace declib {
class ComposedOperator;
} // namespace declib

namespace declib::ir {

class CompiledProgram;
class Program;

class GeneratedJacobian {
public:
    // Block (out, arg) of the Jacobian of G, or null with the reason in
    // `why` when a node on the way does not lower, the coefficients read
    // beyond the ghost layers, or the kernel cannot be built. Without
    // `kernels` nothing is compiled: the host evaluator computes the same
    // entries. With `exterior`, also through exterior values that a node derives from the owned values of its input
    // (WallDerivative; without it they refuse). Collective on the communicator of G's output space.
    static std::shared_ptr<const GeneratedJacobian> build(const ComposedOperator& G, std::size_t out, int arg,
                                                          std::string& why, bool kernels = true, bool exterior = false);
    // The derivative in argument `arg` of the program of one operator (ir::lower_operator(), ir::lower_call()).
    static std::shared_ptr<const GeneratedJacobian> build(Program p, int arg, std::string& why, bool kernels);
    ~GeneratedJacobian();
    GeneratedJacobian(const GeneratedJacobian&) = delete;
    GeneratedJacobian& operator=(const GeneratedJacobian&) = delete;

    // The block at the arguments x (and G's parameters), as a new matrix of
    // `type`; its transpose with `transpose` (rows and columns swapped, the
    // same values). Collective.
    [[nodiscard]] Mat assemble(const std::vector<const Form*>& x, MatType type, bool transpose) const;

    // Refill A, a matrix returned by assemble(x, type, false) of this block,
    // with the values at x; false (and A unchanged) when A did not come from
    // this block. Collective.
    bool refill(const std::vector<const Form*>& x, Mat A) const;

    // The program of the fill (its printed form shows the rows and columns), of a block built with kernels.
    [[nodiscard]] const CompiledProgram& compiled() const { return *cp_; }

private:
    GeneratedJacobian();
    // The derivative of field yf in the argument field xf of p.
    static std::shared_ptr<const GeneratedJacobian> build_fields(Program p, int yf, int xf, std::string& why,
                                                                 bool kernels, bool exterior);
    // The values of the COO entries at x, on the host.
    [[nodiscard]] Kokkos::View<PetscScalar*, Kokkos::HostSpace> values(const std::vector<const Form*>& x) const;
    [[nodiscard]] Kokkos::View<PetscScalar*, Kokkos::HostSpace> host_values(const std::vector<const Form*>& x) const;

    std::shared_ptr<CompiledProgram> cp_;
    // Without kernels: a program whose output q holds, at every row, the
    // row's entry number q.
    std::shared_ptr<const Program> host_;
    std::vector<std::pair<int, int>> args_; // (field, argument) of the argument fields the fill reads
    std::vector<PetscInt> rows_, cols_;     // global COO indices (cols -1 outside the domain)
    std::vector<long> base_;                // by fill row: its first entry
    PetscInt nrows_ = 0, ncols_ = 0;        // owned rows and columns
    MPI_Comm comm_ = MPI_COMM_NULL;
    std::uintptr_t serial_; // tags the matrices assemble() returns, for refill()
};

// The number of matrices assembled from statements in this process, by
// generated kernels and by the host evaluator (the tests check that a block
// took one of these paths).
long generated_assemblies();
long evaluated_assemblies();

} // namespace declib::ir
