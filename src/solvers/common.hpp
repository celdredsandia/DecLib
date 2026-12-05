// Pieces shared by LinearSolver and NonlinearSolver: matrix types, block
// assembly, elimination of essential conditions, masked shells, null spaces
// and the field-split setup.
#pragma once

#include <petscksp.h>

#include <string>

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
void refill(const MultiOperator& A, Mat M, const std::string& type);

/// Zero the rows and columns of the essential dofs of W in A, with a unit diagonal.
void eliminate(const MultiSpacePtr& W, Mat A);

/// One PCFIELDSPLIT split per component of W, named after it.
void set_field_splits(PC pc, const MultiFormSpace& W);

/// Attach the null space and the transpose null space (if not empty) to A.
void set_null_spaces(MPI_Comm comm, Mat A, const NullSpace& kernel, const NullSpace& transpose_kernel);

} // namespace declib::solver_detail
