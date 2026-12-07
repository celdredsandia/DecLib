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
        if (periodic) options_.uniform[a] = Complex::Primal;
        AxisGrid& g = axes_[a];
        g.N = static_cast<int>(topology_->options().cells[a]);
        g.periodic = periodic;
        g.uniform = options_.uniform[a];
        g.origin = options_.origin[a];
        g.length = options_.lengths[a];
        g.h = g.length / static_cast<Real>(g.dual_uniform() ? g.N + 1 : g.N);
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
Complex RectilinearGeometry<Dim>::uniform_complex(int axis) const
{
    return options_.uniform.at(axis);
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

// One point of the 1D rule along an axis of a diamond: coordinate, weight
// and the primal element (cell) index whose interior holds it.
struct AxisPoint {
    double x;
    double w;
    int cell;
};

template <int Dim>
std::unique_ptr<CellField> RectilinearGeometry<Dim>::pair_average(const Material& material, int ks,
                                                              Complex straight_host) const
{
    if (&material.geometry() != this) throw TypeError("Material: the material lives on another geometry");
    if (ks < 0 || ks > Dim) throw Error("Material::pair_weights: cell dimension out of range");
    const bool pwc = material.is_piecewise_constant();
    const int ncomp = material.components();
    const CoefficientAverage avg = material.average();

    const int npts = pwc ? 1 : std::max(1, (material.quadrature().order + 2) / 2);
    std::vector<double> qx, qw;
    gauss_legendre(npts, qx, qw);

    auto field = std::make_unique<detail::StagCellField>(topology_->create_compatible_dm(ks, 1),
                                                         CellSet{Complex::Primal, ks}, 1);
    const auto layout = detail::local_layout(field->dm());
    const auto slots = detail::slots_of(field->dm(), Dim);
    const auto& cells = topology_->options().cells;

    auto wrap = [&](int ax, double x) {
        if (!topology_->periodic(ax)) return x;
        const double L = length(ax);
        double t = std::fmod(x - origin(ax), L);
        if (t < 0) t += L;
        return origin(ax) + t;
    };

    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(field->local_vec(), &a));
    std::vector<Real> xv(Dim), vals(static_cast<std::size_t>(ncomp));
    for (const auto& s : topology_->strata(CellSet{Complex::Primal, ks})) {
        const int slot = slots.s[detail::stratum_index(s.axes, Dim)][0];
        // Axes of the cell holding the straight form (tensor reading), and the
        // axes the coefficient acts in series along (harmonic for Layered).
        const unsigned straight_axes = straight_host == Complex::Primal ? s.axes : complement(s.axes, Dim);
        const unsigned along =
            material.series() == MaterialSeries::Straight ? straight_axes : complement(straight_axes, Dim);
        int comp = 0;
        if (ncomp > 1) {
            const unsigned m = material.reading() == FieldKind::OneForm ? straight_axes : complement(straight_axes, Dim);
            if (std::popcount(m) != 1)
                throw TypeError("Material: a diagonal tensor read as " +
                                std::string(material.reading() == FieldKind::OneForm ? "a 1-form" : "an (n-1)-form") +
                                " does not apply to the star on these cells (degree " + std::to_string(ks) +
                                "); use a scalar coefficient");
            comp = std::countr_zero(m);
        }
        auto value_at = [&](const double* x, const int* cell) {
            for (int ax = 0; ax < Dim; ++ax) {
                if (pwc) {
                    int c = cell[ax];
                    const int N = static_cast<int>(cells[ax]);
                    if (topology_->periodic(ax)) c = ((c % N) + N) % N;
                    xv[ax] = axes_[ax].centre(c);
                } else {
                    xv[ax] = wrap(ax, x[ax]);
                }
            }
            std::fill(vals.begin(), vals.end(), 0);
            material.evaluate(std::span<const Real>(xv), std::span<Real>(vals));
            const Real v = vals[comp];
            if (!(v > 0) || !std::isfinite(v))
                throw Error("Material: the coefficient must be positive and finite, got " + std::to_string(v));
            return v;
        };

        const auto& g = layout;
        std::array<std::vector<AxisPoint>, 3> pts;
        for (int k = g.g0[2]; k < g.g0[2] + g.gn[2]; ++k)
            for (int j = g.g0[1]; j < g.g0[1] + g.gn[1]; ++j)
                for (int i = g.g0[0]; i < g.g0[0] + g.gn[0]; ++i) {
                    const int idx[3] = {i, j, k};
                    bool empty = false;
                    double centre[3] = {0, 0, 0};
                    for (int ax = 0; ax < Dim; ++ax) {
                        const AxisGrid& ag = axes_[ax];
                        const double xi = ag.vertex(idx[ax]);
                        const int N = static_cast<int>(cells[ax]);
                        auto& p = pts[ax];
                        p.clear();
                        auto add = [&](double lo, double hi, int cell) {
                            for (int q = 0; q < npts; ++q) p.push_back({lo + qx[q] * (hi - lo), qw[q] * (hi - lo), cell});
                        };
                        if ((s.axes >> ax) & 1u) {
                            // The primal cell spans [x_i, x_{i+1}].
                            const double xn = ag.vertex(idx[ax] + 1);
                            centre[ax] = 0.5 * (xi + xn);
                            if (!topology_->periodic(ax) && (idx[ax] < 0 || idx[ax] >= N)) empty = true;
                            else add(xi, xn, idx[ax]);
                        } else {
                            // The dual cell spans [c_{i-1}, c_i], cut at the boundary.
                            centre[ax] = xi;
                            const bool per = topology_->periodic(ax);
                            if (per || (idx[ax] >= 1 && idx[ax] <= N)) add(ag.centre(idx[ax] - 1), xi, idx[ax] - 1);
                            if (per || (idx[ax] >= 0 && idx[ax] <= N - 1)) add(xi, ag.centre(idx[ax]), idx[ax]);
                            if (p.empty()) empty = true;
                        }
                    }
                    Real result = 1;
                    if (!empty) {
                        if (avg == CoefficientAverage::Point && !pwc) {
                            const int dummy[3] = {0, 0, 0};
                            result = value_at(centre, dummy);
                        } else {
                            // Enumerate the tensor rule, "along" axes in the outer loop.
                            int no = 1, ni = 1;
                            for (int ax = 0; ax < Dim; ++ax) ((along >> ax) & 1u ? no : ni) *= static_cast<int>(pts[ax].size());
                            double sum_w = 0, sum_wv = 0, sum_wiv = 0; // arithmetic and harmonic over all
                            double out_w = 0, out_wiv = 0;            // Layered: harmonic of inner means
                            for (int o = 0; o < no; ++o) {
                                double in_w = 0, in_wv = 0;
                                for (int in = 0; in < ni; ++in) {
                                    double x[3], w = 1;
                                    int cell[3] = {0, 0, 0};
                                    int ro = o, ri = in;
                                    for (int ax = 0; ax < Dim; ++ax) {
                                        const int m = static_cast<int>(pts[ax].size());
                                        int& r = (along >> ax) & 1u ? ro : ri;
                                        const AxisPoint& ap = pts[ax][r % m];
                                        r /= m;
                                        x[ax] = ap.x;
                                        w *= ap.w;
                                        cell[ax] = ap.cell;
                                    }
                                    const double v = value_at(x, cell);
                                    sum_w += w;
                                    sum_wv += w * v;
                                    sum_wiv += w / v;
                                    in_w += w;
                                    in_wv += w * v;
                                }
                                const double inner = in_wv / in_w;
                                out_w += in_w;
                                out_wiv += in_w / inner;
                            }
                            switch (avg) {
                            case CoefficientAverage::Point: // piecewise constant: mean of the cells at the centre
                            case CoefficientAverage::Arithmetic: result = sum_wv / sum_w; break;
                            case CoefficientAverage::Harmonic: result = sum_w / sum_wiv; break;
                            case CoefficientAverage::Layered: result = out_w / out_wiv; break;
                            }
                        }
                        if (material.is_reciprocal()) result = 1 / result;
                    }
                    a[layout.index(i, j, k, slot)] = result;
                }
    }
    DECLIB_PETSC(VecRestoreArray(field->local_vec(), &a));
    return field;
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
