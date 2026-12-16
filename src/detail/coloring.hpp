#pragma once

// Sparsity patterns: their signatures, and assembly of a matrix-free linear operator by coloring in a known
// pattern.

#include <cstdint>

#include <petscmat.h>

#include "declib/forms/form_space.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib::detail {

/// A signature of the sparsity pattern of @p A (row lengths and column indices of every row; the blocks' for a
/// MATNEST), the same on every rank; 0 for a shell. The nonzero state does not tell every change: a copy or a
/// sum into a matrix of another pattern (MatCopy or MatAXPY with DIFFERENT_NONZERO_PATTERN) can add entries
/// and keep its nonzero state. Collective.
std::uint64_t pattern_signature(Mat A);

/// A form of @p space with random values in [1, 2] (seeded with @p seed): a probe whose products do not cancel.
Form positive_probe(const SpacePtr& space, unsigned long seed);

/// The matrix of @p op, whose nonzeros lie in the pattern of @p pattern (an AIJ matrix, range x domain), by
/// coloring: columns that share no row get one color, and each color costs one application of @p op.
Mat assemble_in_pattern(const LinearOperator& op, Mat pattern, MatType type);

/// Whether @p M acts as @p op on a probe (to round-off): a check that a matrix assembled in a pattern missed no
/// entry outside it. Costs one application of @p op.
bool acts_as(const LinearOperator& op, Mat M);

} // namespace declib::detail
