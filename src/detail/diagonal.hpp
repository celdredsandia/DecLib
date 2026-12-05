// Internal: diagonal matrices.
#pragma once

#include <petscmat.h>

namespace declib::detail {

// The square matrix diag(d), of type `type`, with d's parallel layout.
// Owned by the caller.
Mat assemble_diagonal(Vec d, MatType type);

} // namespace declib::detail
