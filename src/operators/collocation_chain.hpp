// Internal: the collocation Hodge stars as chains of generated kernels.
#pragma once

#include <string>

#include "declib/forms/form_space.hpp"
#include "declib/operators/composed.hpp"
#include "stag/collocation.hpp"

namespace declib::detail {

// The maps of CollocationOperators that have a chain.
enum class CollocationMap {
    Mass,    // the Mass star with its row signs, mass_apply()
    Forward, // the cross-paired star, forward() or dual_forward() by the side of the metric
    Pairing  // the cross pairing P without the natural data, pairing()
};

// `map` of `ops` (with `transpose` its transpose) as a graph of small
// stencils, one per factor:
//
//   primal side: g = G x,   t = c H T g (Mass) or c T g (Forward),
//                then G^T t (Mass) or the Chebyshev sweeps for the S~_b^{-1},
//   dual side:   g = G~ y with its natural data, t = c T~ g off the walls,
//                then G~^T t or the sweeps for the S_int,a^{-1},
//
// and the reverse chain of the transposes; the cross pairing (primal side,
// no metric) is t = H G x, then prod_b S~_b^T / h_b. The values at the points of the
// construction are kept as forms of the dual space: a point is the cell of
// its stratum it sits at, a wall point the cell one layer beyond the wall,
// where the natural data of the form are stored. The one-dimensional
// factors are tables along their axes (Program::add_table()) and kappa is
// a form read at the points, so no matrix is built. A sweep reads
// neighbours of the previous one, so each runs on a ghost exchange of its
// own, which is why the star is a graph and not one statement.
// `primal` is the space of the primal k-forms, `dual` that of the dual
// (n-k)-forms. Null when a closure row of a rank reads beyond its ghosted
// box (few cells per rank next to a wall, or fewer ghost layers than the
// interior stencils reach): the matrices of CollocationOperators then stay
// in use. Collective.
ComposedPtr collocation_chain(const SpacePtr& primal, const SpacePtr& dual, const CollocationOperators& ops,
                              CollocationMap map, bool transpose, std::string name);

} // namespace declib::detail
