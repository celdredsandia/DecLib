/**
 * @file mapped_geometry.hpp
 * @brief Geometries given by a map of a reference grid into physical space.
 */
#pragma once

#include <functional>
#include <span>

#include "declib/core/types.hpp"
#include "declib/geometry/geometry.hpp"

namespace declib {

/**
 * @brief A map evaluated at a batch of points.
 *
 * Called with @p in holding the coordinates of \f$P\f$ points, one after
 * the other (\f$P \cdot d_{in}\f$ values), and writes \f$P \cdot d_{out}\f$
 * values into @p out, again point after point. For a map
 * \f$\Phi: \hat x \mapsto x\f$ of the reference grid, \f$d_{in} = n\f$ and
 * \f$d_{out} = m\f$; for its Jacobian \f$J = \partial x / \partial \hat x\f$,
 * \f$d_{out} = m n\f$ in row-major order: entry
 * \f$J_{ia} = \partial x_i / \partial \hat x_a\f$ of point \f$p\f$ is
 * `out[p * m * n + i * n + a]`. Evaluated on the host. The number of points
 * is `in.size() / n`.
 */
using MapFunction = std::function<void(std::span<const Real> in, std::span<Real> out)>;

/**
 * @brief Geometry of the image of a reference grid under a map.
 *
 * The grid's cells are images \f$\Phi(\hat\sigma)\f$ of the cells of a
 * tensor-product reference grid, primal and dual alike: the dual vertex of
 * a primal \f$n\f$-cell is the image of the reference cell centre
 * (DualPlacement::ReferenceCentre), and the dual cells, including the
 * extended dual cells on the boundary, are the images of the reference
 * dual cells. Every metric quantity is a pull-back to the reference cells:
 *
 * - the integral of a \f$k\f$-form \f$\omega\f$ over a cell is
 *   \f$\int_{\hat\sigma} \omega(\Phi(\hat x))[J \hat t_1, \dots, J \hat t_k]\, d\hat x\f$,
 *   with \f$\hat t_j\f$ the reference axes the cell spans, so its tangents
 *   \f$J \hat t_j\f$ (and normals) change from point to point;
 * - the measure of a \f$k\f$-cell is
 *   \f$\int_{\hat\sigma} \sqrt{\det(J_A^T J_A)}\, d\hat x\f$, with \f$J_A\f$
 *   the columns of the axes \f$A\f$ it spans.
 *
 * The map must preserve orientation (\f$\det J > 0\f$), so cells keep the
 * orientations of their reference cells. Mapped geometries are not orthogonal in
 * general (is_orthogonal()), and then need a non-diagonal Hodge star.
 *
 * Only maps into the same dimension (\f$m = n\f$) are implemented;
 * embedded manifolds (\f$m > n\f$) are not implemented yet.
 */
class MappedGeometry : public Geometry {
public:
    /// @brief Dimension \f$m\f$ of the physical space (equal to the grid dimension).
    [[nodiscard]] virtual int physical_dimension() const noexcept = 0;

    /**
     * @brief Evaluate \f$\Phi\f$ at a batch of reference points (see MapFunction).
     * @param xi Reference coordinates, \f$n\f$ per point.
     * @param x  Physical coordinates, \f$m\f$ per point.
     */
    virtual void map(std::span<const Real> xi, std::span<Real> x) const = 0;

    /**
     * @brief Evaluate the Jacobian \f$J = \partial\Phi/\partial\hat x\f$ at a batch of reference points.
     * @param xi Reference coordinates, \f$n\f$ per point.
     * @param J  Row-major \f$m \times n\f$ matrices, one per point (see MapFunction).
     */
    virtual void jacobian(std::span<const Real> xi, std::span<Real> J) const = 0;
};

} // namespace declib
