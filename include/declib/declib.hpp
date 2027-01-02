/**
 * @file declib.hpp
 * @brief Umbrella header for DecLib++.
 *
 * Including this header pulls in the full public C++ API: topology, grid
 * mapping, geometry, discrete manifolds, forms, operators and the
 * structured (`DMStag`) backend.
 */
#pragma once

#include "declib/core/error.hpp"
#include "declib/core/types.hpp"
#include "declib/forms/boundary_condition.hpp"
#include "declib/forms/boundary_space.hpp"
#include "declib/forms/global_space.hpp"
#include "declib/forms/bundle.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/geometry/cell_field.hpp"
#include "declib/geometry/connection.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/geometry/material.hpp"
#include "declib/io/checkpoint.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/mapping/grid_mapping.hpp"
#include "declib/operators/bilinear_operator.hpp"
#include "declib/operators/derived.hpp"
#include "declib/operators/essential.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/flux_limiter.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/interior_product.hpp"
#include "declib/operators/kernel_function.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/material_star.hpp"
#include "declib/operators/nonlinear_operator.hpp"
#include "declib/operators/pairing.hpp"
#include "declib/operators/point_function.hpp"
#include "declib/operators/pointwise.hpp"
#include "declib/operators/closed_walls.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/stencil.hpp"
#include "declib/operators/composed_functional.hpp"
#include "declib/operators/checks.hpp"
#include "declib/operators/derivative_quality.hpp"
#include "declib/operators/boundary_nodes.hpp"
#include "declib/operators/multi_operator.hpp"
#include "declib/operators/proxy.hpp"
#include "declib/operators/skew.hpp"
#include "declib/operators/velocity_gradient.hpp"
#include "declib/operators/trace.hpp"
#include "declib/operators/trisk.hpp"
#include "declib/operators/wedge.hpp"
#include "declib/operators/weighted_mass.hpp"
#include "declib/operators/wall_flux.hpp"
#include "declib/solvers/eigen_solver.hpp"
#include "declib/solvers/linear_solver.hpp"
#include "declib/solvers/nonlinear_solver.hpp"
#include "declib/stag/form_space.hpp"
#include "declib/stag/form_view.hpp"
#include "declib/stag/index_box.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/topology.hpp"
#include "declib/stag/analytic_geometry.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/polynomial_geometry.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "declib/topology/cell_set.hpp"
#include "declib/topology/topology.hpp"

/**
 * @namespace declib
 * @brief Top-level namespace of DecLib++, a discrete exterior calculus
 *        library built on Kokkos and PETSc.
 */
namespace declib {

/// @brief Library version as a `major.minor.patch` string.
inline constexpr const char* version = "0.1.0";

} // namespace declib

/**
 * @namespace declib::stag
 * @brief Structured backend: topologically Cartesian grids on PETSc `DMStag`.
 */
