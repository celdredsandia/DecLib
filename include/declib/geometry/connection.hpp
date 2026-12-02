/**
 * @file connection.hpp
 * @brief Discrete connections for vector-bundle valued forms.
 */
#pragma once

#include <memory>

#include <petscvec.h>

#include "declib/core/types.hpp"
#include "declib/forms/bundle.hpp"
#include "declib/topology/cell_set.hpp"

namespace declib {

/**
 * @brief Parallel transport matrices for every incidence pair of a cell set.
 *
 * For each \f$k\f$-cell \f$\sigma\f$ and each \f$(k-1)\f$-cell \f$\tau\f$ in
 * its boundary, stores \f$U(\tau \to \sigma) \in GL(r)\f$, a dense
 * \f$r \times r\f$ matrix, in the order of the incidence matrix entries.
 * An identity transport stores nothing.
 */
class TransportField {
public:
    virtual ~TransportField() = default;

    /// @brief The \f$k\f$-cells whose boundary incidences are stored.
    [[nodiscard]] virtual CellSet cells() const noexcept = 0;

    /// @brief Fiber rank \f$r\f$.
    [[nodiscard]] virtual int rank() const noexcept = 0;

    /// @brief True when every \f$U(\tau \to \sigma)\f$ is the identity.
    [[nodiscard]] virtual bool is_identity() const noexcept = 0;

    /// @brief Matrices stored row-major, \f$r^2\f$ values per incidence pair;
    ///        null for an identity transport.
    [[nodiscard]] virtual Vec local_vec() const noexcept = 0;
};

/**
 * @brief A discrete connection on a vector bundle.
 *
 * A bundle-valued form stores one fiber element per cell, in a frame
 * attached to that cell. Comparing fibers at different cells, as the
 * covariant exterior derivative \f$d^\nabla\f$ does, needs the parallel
 * transport between the frames of incident cells: that is the connection.
 * DiscreteManifold::connection() returns the connection used for a bundle.
 */
class Connection {
public:
    virtual ~Connection() = default;

    /// @brief The bundle this connection acts on.
    [[nodiscard]] virtual const Bundle& bundle() const noexcept = 0;

    /// @brief Transport from \f$(k-1)\f$-cells into incident \f$k\f$-cells.
    [[nodiscard]] virtual std::shared_ptr<const TransportField> transport(CellSet k_cells) const = 0;

    /// @brief True when every transport is the identity, so \f$d^\nabla\f$ is
    ///        \f$d\f$ acting componentwise.
    [[nodiscard]] virtual bool is_trivial() const noexcept = 0;

    /// @brief True when the curvature vanishes, so \f$d^\nabla \circ d^\nabla = 0\f$.
    [[nodiscard]] virtual bool is_flat() const noexcept = 0;
};

/**
 * @brief The trivial connection: parallel transport is the identity.
 *
 * Every geometry in DecLib++ is a domain of \f$\mathbb{R}^n\f$, and
 * bundle-valued forms are expressed in the global Cartesian frame:
 * \f$\partial_1, \dots, \partial_n\f$ for the tangent bundle,
 * \f$dx^1, \dots, dx^n\f$ for the cotangent bundle, and the standard basis
 * of \f$\mathbb{R}^r\f$ for a trivial bundle. The frame is the same at every
 * cell, so the Levi-Civita connection of \f$\mathbb{R}^n\f$ (and the
 * canonical flat connection of a trivial bundle) transports fibers by the
 * identity. This holds on uniform, rectilinear and curvilinear grids alike:
 * the connection does not read the geometry, only the frame does, and the
 * frame is global. The connection is flat and \f$d^\nabla\f$ is the exterior
 * derivative acting componentwise.
 *
 * DiscreteManifold::connection() returns a trivial connection for every
 * bundle other than BundleKind::Custom unless another one is attached.
 */
class TrivialConnection final : public Connection {
public:
    /**
     * @brief The trivial connection on @p bundle.
     * @throws TypeError for a BundleKind::Custom bundle, which has no global frame.
     */
    [[nodiscard]] static std::shared_ptr<const TrivialConnection> create(Bundle bundle);

    [[nodiscard]] const Bundle& bundle() const noexcept override { return bundle_; }
    [[nodiscard]] std::shared_ptr<const TransportField> transport(CellSet k_cells) const override;
    [[nodiscard]] bool is_trivial() const noexcept override { return true; }
    [[nodiscard]] bool is_flat() const noexcept override { return true; }

private:
    explicit TrivialConnection(Bundle bundle) noexcept : bundle_(bundle) {}

    Bundle bundle_;
};

} // namespace declib
