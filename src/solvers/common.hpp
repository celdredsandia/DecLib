// Pieces shared by LinearSolver and NonlinearSolver: matrix types, block
// assembly, elimination of essential conditions, masked shells, null spaces
// and the field-split setup.
#pragma once

#include <petscksp.h>

#include <string>
#include <vector>

#include "declib/forms/multi_form.hpp"
#include "declib/operators/multi_operator.hpp"
#include "declib/solvers/linear_solver.hpp"

namespace declib::solver_detail {

/// The one-component multi-form space of V.
MultiSpacePtr single(const SpacePtr& V);

/// Whether A is a MATSHELL.
bool is_shell(Mat A);

/// Takes a reference to A (if not null).
void reference(Mat A);

/// The PETSc null space spanned by the vectors of ns.
MatNullSpace make_null_space(MPI_Comm comm, const NullSpace& ns);

/// (P A P + I - P) with P zeroing the dofs of constrained; takes over the reference to inner.
Mat masked_shell(Mat inner, IS constrained);

/// The matrix type: option, else -<prefix>declib_mat_type, else AIJKOKKOS for one form and MATNEST otherwise.
std::string mat_type(const std::string& option, const std::string& prefix, bool single_form);

/// A assembled as type; null diagonal blocks of a MATNEST become explicit zero diagonals.
Mat assemble_op(const MultiOperator& A, const std::string& type);

/// Refill M, returned by assemble_op(A, type), with the current coefficients (shells are left alone).
/// Returns whether the sparsity pattern of M changed (an upwind side that flipped): see forget_pattern().
bool refill(const MultiOperator& A, Mat M, const std::string& type);

/// Make the preconditioner of ksp, and those of its field splits, redo their symbolic phase (the symbolic
/// factorization of LU or ILU) at their next setup. A refill that changes the pattern of a matrix in place can
/// keep its nonzero state, which is what a preconditioner compares to decide whether to redo it.
void forget_pattern(KSP ksp);

/// Zero the rows and columns of the essential dofs of W in A, with a unit diagonal.
void eliminate(const MultiSpacePtr& W, Mat A);

/// Component groups of field splits, by component name (see LinearSolverOptions::field_splits).
using SplitGroups = std::vector<std::vector<std::string>>;

/// The groups as sorted component indices: one per component when groups is empty. @throws TypeError unless they partition the components.
std::vector<std::vector<std::size_t>> split_indices(const MultiFormSpace& W, const SplitGroups& groups);

/// The name of a group's split: its component names joined by "_".
std::string split_name(const MultiFormSpace& W, const std::vector<std::size_t>& group);

/// One PCFIELDSPLIT split per group (per component when groups is empty), named after it.
void set_field_splits(PC pc, const MultiFormSpace& W, const SplitGroups& groups = {});

// Hands S to a field split as its user Schur complement preconditioner.
// PETSc ignores PCFieldSplitSetSchurPre unless the split is already a
// Schur factorization, so `select` first makes it one (before the options,
// which may still change it).
void set_schur_matrix(PC pc, Mat S, bool select);

/// Whether a group has several components (and so a nested split).
bool has_nested_splits(const MultiFormSpace& W, const SplitGroups& groups);

/// Sets up ksp (KSPSetUp) and gives every group of several components its own split per component, unless the options choose another preconditioner for it.
void configure_nested_splits(KSP ksp, const MultiFormSpace& W, const SplitGroups& groups);

/// Attach the null space and the transpose null space (if not empty) to A.
void set_null_spaces(MPI_Comm comm, Mat A, const NullSpace& kernel, const NullSpace& transpose_kernel);

/// If ksp's preconditioner is a two-way Schur field split, give the Schur
/// complement (its operator and preconditioner matrices) the second
/// components of the kernel and transpose kernel vectors as its null
/// spaces: if (a, b) is in the kernel of A and A00 is nonsingular, then
/// a = -A00^{-1} A01 b and S b = 0. Sets up ksp (KSPSetUp) when needed.
void set_schur_null_spaces(KSP ksp, const NullSpace& kernel, const NullSpace& transpose_kernel);

} // namespace declib::solver_detail
