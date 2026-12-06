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

namespace declib::stag {

namespace {

// Gauss-Legendre nodes and weights on [0, 1].
void gauss_legendre(int npts, std::vector<double>& x, std::vector<double>& w)
{
    x.assign(npts, 0);
    w.assign(npts, 0);
    for (int i = 0; i < npts; ++i) {
        double z = std::cos(M_PI * (i + 0.75) / (npts + 0.5));
        double dp = 0;
        for (int it = 0; it < 100; ++it) {
            double p0 = 1, p1 = 0;
            for (int j = 1; j <= npts; ++j) {
                const double p2 = p1;
                p1 = p0;
                p0 = ((2.0 * j - 1) * z * p1 - (j - 1.0) * p2) / j;
            }
            dp = npts * (z * p0 - p1) / (z * z - 1);
            const double dz = p0 / dp;
            z -= dz;
            if (std::abs(dz) < 1e-15) break;
        }
        x[i] = 0.5 * (1 - z);
        w[i] = 1.0 / ((1 - z * z) * dp * dp);
    }
}

// Position of the k-subset `axes` in the basis dx^I of k-forms, ordered
// lexicographically by sorted index tuple I. For n <= 3 that is the order of
// the bit masks.
int basis_index(unsigned axes, int n)
{
    const int k = std::popcount(axes);
    int idx = 0;
    for (unsigned m = 0; m < axes && m < (1u << n); ++m)
        if (std::popcount(m) == k) ++idx;
    return idx;
}

// Integrate component `b` (all fiber components) of omega over the axis-aligned
// cell [lo, hi] that spans `cell_axes`, with a tensor Gauss rule of npts points.
template <int Dim>
void integrate_cell(const FormFunction& omega, unsigned cell_axes, int b, int r, int nbasis, const double* lo,
                    const double* hi, const std::vector<double>& qx, const std::vector<double>& qw, Scalar* acc)
{
    const int npts = static_cast<int>(qx.size());
    const int kc = std::popcount(cell_axes);
    int nq = 1;
    for (int i = 0; i < kc; ++i) nq *= npts;
    std::vector<Real> x(Dim);
    std::vector<Scalar> vals(static_cast<std::size_t>(nbasis * r));
    for (int c = 0; c < r; ++c) acc[c] = 0;
    for (int q = 0; q < nq; ++q) {
        double wgt = 1;
        int rem = q;
        for (int ax = 0; ax < Dim; ++ax) {
            if ((cell_axes >> ax) & 1u) {
                const int p = rem % npts;
                rem /= npts;
                x[ax] = lo[ax] + qx[p] * (hi[ax] - lo[ax]);
                wgt *= qw[p] * (hi[ax] - lo[ax]);
            } else {
                x[ax] = lo[ax];
            }
        }
        std::fill(vals.begin(), vals.end(), 0);
        omega(std::span<const Real>(x), std::span<Scalar>(vals));
        for (int c = 0; c < r; ++c) acc[c] += wgt * vals[b * r + c];
    }
}

int num_basis(int n, int k)
{
    int nb = 1;
    for (int i = 0; i < k; ++i) nb = nb * (n - i) / (i + 1);
    return nb;
}

// Extent along one axis of the cell with index i hosted on `host`: the
// primal extent [x_i, x_{i+1}] or the dual extent [c_{i-1}, c_i] when the
// cell extends along the axis, else the point x_i (primal) or c_i (dual).
void cell_extent(const AxisGrid& g, int i, bool extends, Complex host, double& lo, double& hi)
{
    if (!extends) {
        lo = hi = host == Complex::Primal ? g.vertex(i) : g.centre(i);
    } else if (host == Complex::Primal) {
        lo = g.vertex(i);
        hi = g.vertex(i + 1);
    } else {
        lo = g.centre(i - 1);
        hi = g.centre(i);
    }
}

// The part of [lo, hi] inside the domain along the axis (unchanged on a periodic axis).
void clip_to_domain(const AxisGrid& g, double& lo, double& hi)
{
    lo = std::max(lo, static_cast<double>(g.low()));
    hi = std::min(hi, static_cast<double>(g.high()));
}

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
        if (options_.uniform[a] == Complex::Dual)
            throw TypeError("RectilinearGeometry: uniform dual cells on a non-periodic axis are not implemented yet");
        AxisGrid& g = axes_[a];
        g.N = static_cast<int>(topology_->options().cells[a]);
        g.periodic = periodic;
        g.origin = options_.origin[a];
        g.length = options_.lengths[a];
        g.h = g.length / static_cast<Real>(g.N);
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
    const auto* space = dynamic_cast<const stag::FormSpace<Dim>*>(&out.space());
    if (!space) throw TypeError("RectilinearGeometry::de_rham: form is not on a structured grid of this dimension");
    const FormType& t = out.type();
    const Complex host = out.space().cells().complex;
    const int r = t.bundle.rank();
    const int nbasis = num_basis(Dim, t.degree);

    const int npts = std::max(1, (quad.order + 2) / 2);
    std::vector<double> qx, qw;
    gauss_legendre(npts, qx, qw);

    DM dm = space->dm();
    const auto layout = detail::local_layout(dm);
    const auto slots = detail::slots_of(dm, Dim);
    Vec loc;
    DECLIB_PETSC(DMGetLocalVector(dm, &loc));
    DECLIB_PETSC(VecSet(loc, 0));
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(loc, &a));

    for (const auto& s : space->strata()) {
        const int si = detail::stratum_index(s.axes, Dim);
        // Axes along which the integration cell extends.
        const unsigned cell_axes = host == Complex::Primal ? s.axes : complement(s.axes, Dim);
        const int b = basis_index(cell_axes, Dim);
        const auto box = detail::owned_cells(dm, s.axes);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const int idx[3] = {i, j, k};
                    // Cell extent per axis: [lo, hi] (lo == hi on axes it does not span).
                    double lo[3], hi[3];
                    for (int ax = 0; ax < Dim; ++ax) {
                        const bool extends = (cell_axes >> ax) & 1u;
                        cell_extent(axes_[ax], idx[ax], extends, host, lo[ax], hi[ax]);
                        if (extends && host == Complex::Dual) clip_to_domain(axes_[ax], lo[ax], hi[ax]);
                    }
                    std::vector<Scalar> acc(static_cast<std::size_t>(r), 0);
                    integrate_cell<Dim>(omega, cell_axes, b, r, nbasis, lo, hi, qx, qw, acc.data());
                    for (int c = 0; c < r; ++c) a[layout.index(i, j, k, slots.s[si][c])] = acc[c];
                }
    }
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    DECLIB_PETSC(DMLocalToGlobal(dm, loc, INSERT_VALUES, out.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &loc));
}

template <int Dim>
void RectilinearGeometry<Dim>::de_rham_boundary(const FormFunction& omega, const BoundaryRegion& region, Form& out,
                                            Quadrature quad) const
{
    const auto* space = dynamic_cast<const stag::FormSpace<Dim>*>(&out.space());
    if (!space) throw TypeError("RectilinearGeometry::de_rham_boundary: form is not on a structured grid of this dimension");
    if (out.space().cells().complex != Complex::Dual)
        throw TypeError("natural boundary data needs a form hosted on the dual complex");
    if (!region.label_name().empty()) throw TypeError("structured grids have no labelled boundary regions");

    // Faces to fill: (axis, side) pairs.
    std::vector<std::pair<int, Side>> faces;
    if (region.axis()) {
        const int ax = *region.axis();
        if (ax < 0 || ax >= Dim) throw TypeError("boundary region axis out of range");
        if (topology_->periodic(ax)) throw TypeError("boundary region names a periodic axis");
        faces.emplace_back(ax, region.side());
    } else {
        for (int ax = 0; ax < Dim; ++ax)
            if (!topology_->periodic(ax)) {
                faces.emplace_back(ax, Side::Low);
                faces.emplace_back(ax, Side::High);
            }
        if (faces.empty()) throw TypeError("the grid is periodic in every direction and has no boundary");
    }

    const int r = out.type().bundle.rank();
    const int nbasis = num_basis(Dim, out.type().degree);
    const int npts = std::max(1, (quad.order + 2) / 2);
    std::vector<double> qx, qw;
    gauss_legendre(npts, qx, qw);

    DM dm = space->dm();
    const auto layout = detail::local_layout(dm);
    const auto slots = detail::slots_of(dm, Dim);
    Vec loc = out.local_vec();
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(loc, &a));
    std::vector<Scalar> acc(static_cast<std::size_t>(r));
    for (const auto& [nb, side] : faces) {
        const int nn = static_cast<int>(topology_->options().cells[nb]);
        for (const auto& s : space->strata()) {
            // Boundary dual cells lie in the plane normal to nb: their primal
            // partners extend along nb, and they sit at index -1 or N along it.
            if (!((s.axes >> nb) & 1u)) continue;
            const int si = detail::stratum_index(s.axes, Dim);
            const unsigned cell_axes = complement(s.axes, Dim);
            const int b = basis_index(cell_axes, Dim);
            auto box = detail::owned_cells(dm, s.axes);
            if (side == Side::Low) {
                if (box.lo[nb] != 0) continue;
                box.lo[nb] = -1;
                box.hi[nb] = 0;
            } else {
                if (box.hi[nb] != nn) continue;
                box.lo[nb] = nn;
                box.hi[nb] = nn + 1;
            }
            for (int k = box.lo[2]; k < box.hi[2]; ++k)
                for (int j = box.lo[1]; j < box.hi[1]; ++j)
                    for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                        const int idx[3] = {i, j, k};
                        double lo[3], hi[3];
                        for (int ax = 0; ax < Dim; ++ax) {
                            const AxisGrid& g = axes_[ax];
                            if (ax == nb) {
                                lo[ax] = hi[ax] = side == Side::Low ? g.low() : g.high();
                            } else {
                                const bool extends = (cell_axes >> ax) & 1u;
                                cell_extent(g, idx[ax], extends, Complex::Dual, lo[ax], hi[ax]);
                                if (extends) clip_to_domain(g, lo[ax], hi[ax]);
                            }
                        }
                        integrate_cell<Dim>(omega, cell_axes, b, r, nbasis, lo, hi, qx, qw, acc.data());
                        for (int c = 0; c < r; ++c) a[layout.index(i, j, k, slots.s[si][c])] = acc[c];
                    }
        }
    }
    DECLIB_PETSC(VecRestoreArray(loc, &a));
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
    const auto* space = dynamic_cast<const stag::FormSpace<Dim>*>(&f.space());
    if (!space || &f.space().manifold().geometry() != this)
        throw TypeError("RectilinearGeometry::interpolant: the form is not on this geometry");
    if (f.type().degree != 0) throw TypeError("RectilinearGeometry::interpolant: needs a 0-form");
    const bool on_cells = f.space().cells().complex == Complex::Dual;
    const int r = f.type().bundle.rank();
    // Number of value points per axis: cells, or vertices (N + 1 unless periodic).
    std::array<int, 3> np{1, 1, 1}, N{1, 1, 1};
    std::array<bool, 3> per{false, false, false};
    std::array<double, 3> o{0, 0, 0}, h{1, 1, 1};
    for (int ax = 0; ax < Dim; ++ax) {
        N[ax] = static_cast<int>(topology_->options().cells[ax]);
        per[ax] = topology_->periodic(ax);
        np[ax] = on_cells || per[ax] ? N[ax] : N[ax] + 1;
        o[ax] = origin(ax);
        h[ax] = spacing(ax);
    }
    const std::size_t total = static_cast<std::size_t>(np[0]) * np[1] * np[2];
    auto data = std::make_shared<std::vector<double>>(total * r, 0.0);
    DM dm = space->dm();
    const auto layout = detail::local_layout(dm);
    const auto slots = detail::slots_of(dm, Dim);
    const PetscScalar* a;
    DECLIB_PETSC(VecGetArrayRead(f.local_vec(), &a));
    for (const auto& s : space->strata()) {
        const int si = detail::stratum_index(s.axes, Dim);
        const auto box = detail::owned_cells(dm, s.axes);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const std::size_t idx = (static_cast<std::size_t>(k) * np[1] + j) * np[0] + i;
                    for (int c = 0; c < r; ++c) (*data)[idx * r + c] = a[layout.index(i, j, k, slots.s[si][c])];
                }
    }
    DECLIB_PETSC(VecRestoreArrayRead(f.local_vec(), &a));
    DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, data->data(), static_cast<int>(data->size()), MPI_DOUBLE, MPI_SUM,
                               topology_->comm()));
    return [=](std::span<const Real> x, std::span<Real> v) {
        // Per axis: up to two points and their weights.
        int idx[3][2] = {{0, 0}, {0, 0}, {0, 0}};
        double wt[3][2] = {{1, 0}, {1, 0}, {1, 0}};
        for (int ax = 0; ax < Dim; ++ax) {
            const double t = (x[ax] - o[ax]) / h[ax];
            if (on_cells) {
                int c = static_cast<int>(std::floor(t));
                if (per[ax]) c = ((c % N[ax]) + N[ax]) % N[ax];
                else c = std::clamp(c, 0, N[ax] - 1);
                idx[ax][0] = c;
            } else {
                int i0 = static_cast<int>(std::floor(t));
                double s = t - i0;
                if (per[ax]) {
                    i0 = ((i0 % N[ax]) + N[ax]) % N[ax];
                    idx[ax][0] = i0;
                    idx[ax][1] = (i0 + 1) % N[ax];
                } else {
                    if (i0 < 0) { i0 = 0; s = 0; }
                    if (i0 > N[ax] - 1) { i0 = N[ax] - 1; s = 1; }
                    idx[ax][0] = i0;
                    idx[ax][1] = i0 + 1;
                }
                wt[ax][0] = 1 - s;
                wt[ax][1] = s;
            }
        }
        for (int c = 0; c < r; ++c) v[c] = 0;
        const int corners = on_cells ? 1 : (1 << Dim);
        for (int q = 0; q < corners; ++q) {
            double w = 1;
            std::size_t pos[3] = {0, 0, 0};
            for (int ax = 0; ax < Dim; ++ax) {
                const int b = (q >> ax) & 1;
                w *= wt[ax][b];
                pos[ax] = static_cast<std::size_t>(idx[ax][b]);
            }
            if (w == 0) continue;
            const std::size_t id = (pos[2] * np[1] + pos[1]) * np[0] + pos[0];
            for (int c = 0; c < r; ++c) v[c] += w * (*data)[id * r + c];
        }
    };
}

template <int Dim>
void RectilinearGeometry<Dim>::de_rham_exterior(const FormFunction& omega, const Form& form, Vec ext, Quadrature quad) const
{
    const auto* space = dynamic_cast<const stag::FormSpace<Dim>*>(&form.space());
    if (!space) throw TypeError("RectilinearGeometry::de_rham_exterior: form is not on a structured grid of this dimension");
    bool open = false;
    for (int ax = 0; ax < Dim; ++ax) open = open || !topology_->periodic(ax);
    if (!open) throw TypeError("exterior values need a non-periodic axis; the grid is periodic in every direction");
    const FormType& t = form.type();
    const Complex host = form.space().cells().complex;
    const int r = t.bundle.rank();
    const int nbasis = num_basis(Dim, t.degree);
    const int npts = std::max(1, (quad.order + 2) / 2);
    std::vector<double> qx, qw;
    gauss_legendre(npts, qx, qw);

    DM dm = space->dm();
    const auto layout = detail::local_layout(dm);
    const auto slots = detail::slots_of(dm, Dim);
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(ext, &a));
    std::vector<Scalar> full(static_cast<std::size_t>(r)), inner(static_cast<std::size_t>(r));
    for (const auto& s : space->strata()) {
        const int si = detail::stratum_index(s.axes, Dim);
        const unsigned cell_axes = host == Complex::Primal ? s.axes : complement(s.axes, Dim);
        const int b = basis_index(cell_axes, Dim);
        for (int k = layout.g0[2]; k < layout.g0[2] + layout.gn[2]; ++k)
            for (int j = layout.g0[1]; j < layout.g0[1] + layout.gn[1]; ++j)
                for (int i = layout.g0[0]; i < layout.g0[0] + layout.gn[0]; ++i) {
                    int idx[3] = {i, j, k};
                    // Only cells outside the domain, cut by the boundary or (primal) in a boundary plane.
                    bool relevant = false, cut = false;
                    for (int ax = 0; ax < Dim; ++ax) {
                        const int N = static_cast<int>(topology_->options().cells[ax]);
                        if (topology_->periodic(ax)) {
                            idx[ax] = ((idx[ax] % N) + N) % N;
                            continue;
                        }
                        const bool extends = (cell_axes >> ax) & 1u;
                        const int e = idx[ax];
                        if (host == Complex::Primal) {
                            if (extends ? (e < 0 || e > N - 1) : (e < 0 || e > N)) relevant = true;
                            else if (!extends && (e == 0 || e == N)) relevant = true;
                        } else if (extends) {
                            if (e < 0 || e > N) relevant = true;
                            else if (e == 0 || e == N) relevant = cut = true;
                        } else if (e < 0 || e > N - 1) {
                            relevant = true;
                        }
                    }
                    if (!relevant) continue;
                    // Cell extent per axis, and its part inside the domain.
                    double lo[3], hi[3], ilo[3], ihi[3];
                    bool inside = true;
                    for (int ax = 0; ax < Dim; ++ax) {
                        const AxisGrid& g = axes_[ax];
                        const bool extends = (cell_axes >> ax) & 1u;
                        cell_extent(g, idx[ax], extends, host, lo[ax], hi[ax]);
                        ilo[ax] = lo[ax];
                        ihi[ax] = hi[ax];
                        if (!topology_->periodic(ax)) {
                            const double x0 = g.low(), x1 = g.high();
                            clip_to_domain(g, ilo[ax], ihi[ax]);
                            const double tol = 1e-12 * g.h;
                            if (extends ? ihi[ax] <= ilo[ax] : (lo[ax] < x0 - tol || lo[ax] > x1 + tol)) inside = false;
                        }
                    }
                    integrate_cell<Dim>(omega, cell_axes, b, r, nbasis, lo, hi, qx, qw, full.data());
                    // Dual cells: only the part outside the domain. Primal cells
                    // are either outside or in a boundary plane: the whole cell.
                    if (host == Complex::Dual && cut && inside) {
                        integrate_cell<Dim>(omega, cell_axes, b, r, nbasis, ilo, ihi, qx, qw, inner.data());
                        for (int c = 0; c < r; ++c) full[c] -= inner[c];
                    }
                    for (int c = 0; c < r; ++c) a[layout.index(i, j, k, slots.s[si][c])] = full[c];
                }
    }
    DECLIB_PETSC(VecRestoreArray(ext, &a));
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
