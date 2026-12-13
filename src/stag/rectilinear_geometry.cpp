#include "declib/stag/rectilinear_geometry.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <vector>

#include "declib/forms/boundary_condition.hpp"
#include "declib/forms/form.hpp"
#include "declib/geometry/material.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/form_space.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include "stag/cell_field.hpp"
#include "stag/diamond_average.hpp"
#include "stag/reference_grid.hpp"

namespace declib::stag {

namespace {

using detail::basis_index;
using detail::cell_extent;
using detail::clip_to_domain;
using detail::gauss_legendre;
using detail::num_basis;

} // namespace

template <int Dim>
RectilinearGeometry<Dim>::RectilinearGeometry(std::shared_ptr<const Topology<Dim>> topology, const Options& options)
    : topology_(std::move(topology)), options_(options)
{
    for (int a = 0; a < Dim; ++a) {
        if (options_.lengths[a] == 0) options_.lengths[a] = 1;
        if (options_.lengths[a] < 0) throw Error("RectilinearGeometry: lengths must be positive");
        const bool periodic = topology_->periodic(a);
        if (periodic) options_.layout[a] = AxisLayout::UniformPrimal;
        axes_[a] = AxisGrid::make(static_cast<int>(topology_->options().cells[a]), periodic, options_.layout[a],
                                  options_.origin[a], options_.lengths[a]);
    }
}

template <int Dim>
std::shared_ptr<const RectilinearGeometry<Dim>> RectilinearGeometry<Dim>::create(std::shared_ptr<const Topology<Dim>> topology,
                                                                         const Options& options)
{
    if (!topology) throw Error("RectilinearGeometry: null topology");
    return std::shared_ptr<const RectilinearGeometry<Dim>>(new RectilinearGeometry<Dim>(std::move(topology), options));
}

template <int Dim>
RectilinearGeometry<Dim>::~RectilinearGeometry() = default;

template <int Dim>
Real RectilinearGeometry<Dim>::spacing(int axis) const
{
    return axes_.at(axis).h;
}

template <int Dim>
Real RectilinearGeometry<Dim>::length(int axis) const
{
    return options_.lengths.at(axis);
}

template <int Dim>
Real RectilinearGeometry<Dim>::origin(int axis) const
{
    return options_.origin.at(axis);
}

template <int Dim>
AxisLayout RectilinearGeometry<Dim>::layout(int axis) const
{
    return axes_.at(axis).layout;
}

template <int Dim>
const AxisGrid& RectilinearGeometry<Dim>::axis(int axis) const
{
    return axes_.at(axis);
}

template <int Dim>
const declib::Topology& RectilinearGeometry<Dim>::topology() const noexcept
{
    return *topology_;
}

template <int Dim>
const CellField& RectilinearGeometry<Dim>::measure(CellSet cells) const
{
    std::lock_guard lock(mutex_);
    const auto key = std::make_pair(static_cast<int>(cells.complex), cells.k);
    if (auto it = measures_.find(key); it != measures_.end()) return *it->second;

    const int ks = cells.complex == Complex::Primal ? cells.k : Dim - cells.k;
    auto field = std::make_unique<detail::StagCellField>(topology_->create_compatible_dm(ks, 1), cells, 1);
    const auto layout = detail::local_layout(field->dm());
    const auto slots = detail::slots_of(field->dm(), Dim);
    const auto g = detail::local_layout(field->dm());
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(field->local_vec(), &a));
    for (const auto& s : topology_->strata(cells)) {
        const int slot = slots.s[detail::stratum_index(s.axes, Dim)][0];
        // Fill every ghosted point; values outside the domain are harmless.
        for (int k = g.g0[2]; k < g.g0[2] + g.gn[2]; ++k)
            for (int j = g.g0[1]; j < g.g0[1] + g.gn[1]; ++j)
                for (int i = g.g0[0]; i < g.g0[0] + g.gn[0]; ++i) {
                    const int idx[3] = {i, j, k};
                    Real m = 1;
                    for (int ax = 0; ax < Dim; ++ax) {
                        const bool in_primal = (s.axes >> ax) & 1u;
                        if (cells.complex == Complex::Primal) {
                            if (in_primal) m *= axes_[ax].primal_width(idx[ax]);
                        } else if (!in_primal) {
                            // The part inside the domain for cut dual cells,
                            // whole cells in the ghost layers beyond them.
                            m *= axes_[ax].dual_width(idx[ax]);
                        }
                    }
                    a[layout.index(i, j, k, slot)] = m;
                }
    }
    DECLIB_PETSC(VecRestoreArray(field->local_vec(), &a));
    const CellField& ref = *field;
    measures_.emplace(key, std::move(field));
    return ref;
}

template <int Dim>
const CellField& RectilinearGeometry<Dim>::coordinates(Complex complex) const
{
    std::lock_guard lock(mutex_);
    const int key = static_cast<int>(complex);
    if (auto it = coordinates_.find(key); it != coordinates_.end()) return *it->second;
    // Primal vertices live on stratum 0; dual vertices on elements.
    const int ks = complex == Complex::Primal ? 0 : Dim;
    auto field = std::make_unique<detail::StagCellField>(topology_->create_compatible_dm(ks, Dim),
                                                         CellSet{complex, 0}, Dim);
    const auto layout = detail::local_layout(field->dm());
    const auto slots = detail::slots_of(field->dm(), Dim);
    const unsigned axes = complex == Complex::Primal ? 0u : (1u << Dim) - 1u;
    const int si = detail::stratum_index(axes, Dim);
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(field->local_vec(), &a));
    for (int k = layout.g0[2]; k < layout.g0[2] + layout.gn[2]; ++k)
        for (int j = layout.g0[1]; j < layout.g0[1] + layout.gn[1]; ++j)
            for (int i = layout.g0[0]; i < layout.g0[0] + layout.gn[0]; ++i) {
                const int idx[3] = {i, j, k};
                for (int ax = 0; ax < Dim; ++ax)
                    a[layout.index(i, j, k, slots.s[si][ax])] =
                        complex == Complex::Dual ? axes_[ax].centre(idx[ax]) : axes_[ax].vertex(idx[ax]);
            }
    DECLIB_PETSC(VecRestoreArray(field->local_vec(), &a));
    const CellField& ref = *field;
    coordinates_.emplace(key, std::move(field));
    return ref;
}

template <int Dim>
void RectilinearGeometry<Dim>::de_rham(const FormFunction& omega, Form& out, Quadrature quad) const
{
    detail::de_rham_on_grid<Dim>(*topology_, axes_, omega, out, quad, detail::IdentityIntegrator<Dim>{},
                                 "RectilinearGeometry");
}

template <int Dim>
void RectilinearGeometry<Dim>::de_rham_boundary(const FormFunction& omega, const BoundaryRegion& region, Form& out,
                                            Quadrature quad) const
{
    detail::de_rham_boundary_on_grid<Dim>(*topology_, axes_, omega, region, out, quad,
                                          detail::IdentityIntegrator<Dim>{}, "RectilinearGeometry");
}

template <int Dim>
void RectilinearGeometry<Dim>::de_rham_boundary_corners(const FormFunction& omega, const BoundaryRegion& region,
                                                    Form& out, Quadrature quad) const
{
    detail::de_rham_boundary_on_grid<Dim>(*topology_, axes_, omega, region, out, quad,
                                          detail::IdentityIntegrator<Dim>{}, "RectilinearGeometry", true);
}

// One point of the 1D rule along an axis of a diamond: coordinate, weight
// and the primal element (cell) index whose interior holds it.
template <int Dim>
std::unique_ptr<CellField> RectilinearGeometry<Dim>::pair_average(const Material& material, int ks,
                                                              Complex straight_host) const
{
    if (&material.geometry() != this) throw TypeError("Material: the material lives on another geometry");
    return detail::diamond_average<Dim>(*topology_, axes_, material, ks, straight_host,
                                        detail::IdentityDiamondMap<Dim>{});
}

template <int Dim>
std::function<void(std::span<const Real>, std::span<Real>)> RectilinearGeometry<Dim>::interpolant(const Form& f) const
{
    if (&f.space().manifold().geometry() != this)
        throw TypeError("RectilinearGeometry::interpolant: the form is not on this geometry");
    return detail::reference_interpolant<Dim>(*topology_, axes_, f, "RectilinearGeometry");
}

template <int Dim>
void RectilinearGeometry<Dim>::de_rham_exterior(const FormFunction& omega, const Form& form, Vec ext, Quadrature quad) const
{
    detail::de_rham_exterior_on_grid<Dim>(*topology_, axes_, omega, form, ext, quad,
                                          detail::IdentityIntegrator<Dim>{}, "RectilinearGeometry");
}

template class RectilinearGeometry<1>;
template class RectilinearGeometry<2>;
template class RectilinearGeometry<3>;

namespace {

template <int Dim>
bool copy_axes(const declib::Geometry& geometry, std::array<AxisGrid, 3>& out)
{
    const auto* g = dynamic_cast<const RectilinearGeometry<Dim>*>(&geometry);
    if (!g) return false;
    for (int a = 0; a < Dim; ++a) out[a] = g->axis(a);
    return true;
}

} // namespace

std::optional<std::array<AxisGrid, 3>> axis_grids(const declib::Geometry& geometry)
{
    std::array<AxisGrid, 3> out{};
    if (copy_axes<1>(geometry, out) || copy_axes<2>(geometry, out) || copy_axes<3>(geometry, out)) return out;
    return std::nullopt;
}

} // namespace declib::stag
