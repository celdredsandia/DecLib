#include "declib/stag/grid_mapped_geometry.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <vector>

#include "declib/forms/form.hpp"
#include "declib/geometry/material.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include "stag/cell_field.hpp"
#include "stag/diamond_average.hpp"
#include "stag/reference_grid.hpp"
#include "stag/small_matrix.hpp"

namespace declib::stag {

using detail::grid_frame;
using detail::minor_det;
using detail::solve_small;
using detail::volume_element;

namespace {

constexpr int measure_points = 4; // Gauss points per axis for cell measures and barycentres

// Where a reference coordinate v lies along an axis: on the primal plane x_i
// (plane = true, index i), or inside the primal cell [x_i, x_{i+1}].
struct AxisSpot {
    bool plane;
    int index;
};

AxisSpot locate(const AxisGrid& g, Real v)
{
    const Real tol = Real(1e-9) * g.h;
    const int i0 = static_cast<int>(std::floor((v - g.origin) / g.h));
    for (int i = i0 - 3; i <= i0 + 3; ++i)
        if (std::abs(g.vertex(i) - v) <= tol) return {true, i};
    for (int i = i0 - 3; i <= i0 + 3; ++i)
        if (g.vertex(i) < v && v < g.vertex(i + 1)) return {false, i};
    return {false, i0};
}

// Breakpoints of [lo, hi] at the primal planes strictly inside it.
void breakpoints(const AxisGrid& g, Real lo, Real hi, std::vector<Real>& out)
{
    out.assign(1, lo);
    const Real tol = Real(1e-9) * g.h;
    const int i0 = static_cast<int>(std::floor((lo - g.origin) / g.h));
    for (int i = i0 - 3; i <= i0 + 6; ++i) {
        const Real x = g.vertex(i);
        if (x > lo + tol && x < hi - tol) out.push_back(x);
    }
    std::sort(out.begin() + 1, out.end());
    out.push_back(hi);
}

} // namespace

// Quadrature points of the pieces of cells, with the physical point, the
// tangent vectors (as columns of a Dim x Dim matrix) and the weight of each.
// Points on images of reference boxes are collected first and mapped in one
// batch by finish().
template <int Dim>
struct GridMappedAccess {
    const GridMappedGeometry<Dim>& g;

    struct Batch {
        std::vector<Real> x, J, w;
        std::vector<Real> xi;           // reference points still to map
        std::vector<std::size_t> slot;  // their point index
        std::size_t size() const { return w.size(); }
        void clear()
        {
            x.clear();
            J.clear();
            w.clear();
            xi.clear();
            slot.clear();
        }
        std::size_t add(Real wt)
        {
            w.push_back(wt);
            x.resize(x.size() + Dim, 0);
            J.resize(J.size() + Dim * Dim, 0);
            return w.size() - 1;
        }
    };

    bool barycentric() const { return g.ref_.dual_placement == DualPlacement::Barycentric; }

    // Points of the image of the reference box [lo, hi] spanning `span`.
    void append_mapped(unsigned span, const Real* lo, const Real* hi, const std::vector<double>& qx,
                       const std::vector<double>& qw, Batch& b) const
    {
        const int npts = static_cast<int>(qx.size());
        const int kc = std::popcount(span);
        int nq = 1;
        for (int i = 0; i < kc; ++i) nq *= npts;
        for (int q = 0; q < nq; ++q) {
            double wgt = 1;
            int rem = q;
            Real xi[3] = {0, 0, 0};
            for (int ax = 0; ax < Dim; ++ax) {
                if ((span >> ax) & 1u) {
                    const int p = rem % npts;
                    rem /= npts;
                    xi[ax] = lo[ax] + qx[p] * (hi[ax] - lo[ax]);
                    wgt *= qw[p] * (hi[ax] - lo[ax]);
                } else {
                    xi[ax] = lo[ax];
                }
            }
            const std::size_t s = b.add(wgt);
            for (int ax = 0; ax < Dim; ++ax) b.xi.push_back(xi[ax]);
            b.slot.push_back(s);
        }
    }

    // Points of the multilinear patch through the barycentres at the corners
    // of the reference box [lo, hi] (a piece of a dual cell inside one
    // primal n-cell, or a point).
    void append_patch(unsigned span, const Real* lo, const Real* hi, const std::vector<double>& qx,
                      const std::vector<double>& qw, Batch& b) const
    {
        int ax_of[3] = {0, 0, 0}, kc = 0;
        for (int ax = 0; ax < Dim; ++ax)
            if ((span >> ax) & 1u) ax_of[kc++] = ax;
        const int ncorner = 1 << kc;
        std::array<std::array<Real, Dim>, 8> P{};
        AxisSpot slo[3], shi[3];
        for (int ax = 0; ax < Dim; ++ax) {
            slo[ax] = locate(g.axes_[ax], lo[ax]);
            shi[ax] = locate(g.axes_[ax], hi[ax]);
        }
        for (int c = 0; c < ncorner; ++c) {
            unsigned mask = 0;
            std::array<int, Dim> idx{};
            for (int ax = 0; ax < Dim; ++ax) {
                bool upper = false;
                for (int j = 0; j < kc; ++j)
                    if (ax_of[j] == ax) upper = (c >> j) & 1;
                const AxisSpot s = upper ? shi[ax] : slo[ax];
                if (!s.plane) mask |= 1u << ax;
                idx[ax] = s.index;
            }
            P[static_cast<std::size_t>(c)] = g.barycentre(mask, idx);
        }
        const int npts = static_cast<int>(qx.size());
        int nq = 1;
        for (int i = 0; i < kc; ++i) nq *= npts;
        for (int q = 0; q < nq; ++q) {
            double wgt = 1, s[3] = {0, 0, 0};
            int rem = q;
            for (int j = 0; j < kc; ++j) {
                const int p = rem % npts;
                rem /= npts;
                s[j] = qx[p];
                wgt *= qw[p];
            }
            const std::size_t id = b.add(wgt);
            Real* x = b.x.data() + id * Dim;
            Real* J = b.J.data() + id * Dim * Dim;
            for (int c = 0; c < ncorner; ++c) {
                Real wc = 1;
                for (int j = 0; j < kc; ++j) wc *= ((c >> j) & 1) ? s[j] : 1 - s[j];
                for (int i = 0; i < Dim; ++i) x[i] += wc * P[static_cast<std::size_t>(c)][i];
                for (int j = 0; j < kc; ++j) {
                    Real dw = ((c >> j) & 1) ? 1 : -1;
                    for (int l = 0; l < kc; ++l)
                        if (l != j) dw *= ((c >> l) & 1) ? s[l] : 1 - s[l];
                    for (int i = 0; i < Dim; ++i) J[i * Dim + ax_of[j]] += dw * P[static_cast<std::size_t>(c)][i];
                }
            }
        }
    }

    // Points of a whole cell: split into pieces at the primal planes when the
    // map is piecewise or the cell is a barycentric dual cell.
    void append_cell(unsigned span, Complex cx, const double* lo, const double* hi, const std::vector<double>& qx,
                     const std::vector<double>& qw, Batch& b) const
    {
        const bool patch = cx == Complex::Dual && barycentric();
        Real l[3] = {0, 0, 0}, h[3] = {0, 0, 0};
        for (int ax = 0; ax < Dim; ++ax) {
            l[ax] = lo[ax];
            h[ax] = hi[ax];
        }
        if (!patch && !g.piecewise_) {
            append_mapped(span, l, h, qx, qw, b);
            return;
        }
        std::vector<Real> bp[3];
        int nseg[3] = {1, 1, 1};
        for (int ax = 0; ax < Dim; ++ax) {
            if ((span >> ax) & 1u) {
                breakpoints(g.axes_[ax], l[ax], h[ax], bp[ax]);
                nseg[ax] = static_cast<int>(bp[ax].size()) - 1;
            } else {
                bp[ax] = {l[ax], l[ax]};
            }
        }
        for (int s2 = 0; s2 < nseg[2]; ++s2)
            for (int s1 = 0; s1 < nseg[1]; ++s1)
                for (int s0 = 0; s0 < nseg[0]; ++s0) {
                    const int s[3] = {s0, s1, s2};
                    Real pl[3] = {0, 0, 0}, ph[3] = {0, 0, 0};
                    for (int ax = 0; ax < Dim; ++ax) {
                        pl[ax] = bp[ax][static_cast<std::size_t>(s[ax])];
                        ph[ax] = bp[ax][static_cast<std::size_t>(s[ax]) + 1];
                    }
                    if (patch) append_patch(span, pl, ph, qx, qw, b);
                    else append_mapped(span, pl, ph, qx, qw, b);
                }
    }

    // Map the collected reference points.
    void finish(Batch& b) const
    {
        if (b.slot.empty()) return;
        const std::size_t P = b.slot.size();
        std::vector<Real> x(P * Dim), J(P * Dim * Dim);
        g.map(b.xi, x);
        g.jacobian(b.xi, J);
        for (std::size_t p = 0; p < P; ++p) {
            const std::size_t s = b.slot[p];
            std::copy_n(x.data() + p * Dim, Dim, b.x.data() + s * Dim);
            std::copy_n(J.data() + p * Dim * Dim, Dim * Dim, b.J.data() + s * Dim * Dim);
        }
        b.xi.clear();
        b.slot.clear();
    }

    // Integral of component b of omega over one cell.
    struct Integrator {
        const GridMappedAccess& acc_;
        mutable Batch batch;
        mutable std::vector<Scalar> vals;

        void operator()(const FormFunction& omega, unsigned cell_axes, Complex cx, int /*b*/, int r, int nbasis,
                        const double* lo, const double* hi, const std::vector<double>& qx,
                        const std::vector<double>& qw, Scalar* acc) const
        {
            batch.clear();
            acc_.append_cell(cell_axes, cx, lo, hi, qx, qw, batch);
            acc_.finish(batch);
            const int kc = std::popcount(cell_axes);
            vals.resize(static_cast<std::size_t>(nbasis * r));
            for (int c = 0; c < r; ++c) acc[c] = 0;
            for (std::size_t q = 0; q < batch.size(); ++q) {
                std::fill(vals.begin(), vals.end(), 0);
                omega(std::span<const Real>(batch.x.data() + q * Dim, Dim), std::span<Scalar>(vals));
                // (Phi^* omega)_I = sum_K omega_K det J[K, I] over k-subsets K of the physical axes.
                for (unsigned K = 0; K < (1u << Dim); ++K) {
                    if (std::popcount(K) != kc) continue;
                    const Real m = kc == 0 ? Real(1) : minor_det(batch.J.data() + q * Dim * Dim, Dim, K, cell_axes);
                    const int bk = detail::basis_index(K, Dim);
                    for (int c = 0; c < r; ++c) acc[c] += batch.w[q] * m * vals[bk * r + c];
                }
            }
        }
    };

    Integrator integrator() const { return Integrator{*this, {}, {}}; }
};

template <int Dim>
GridMappedGeometry<Dim>::GridMappedGeometry(std::shared_ptr<const Topology<Dim>> topology,
                                            const ReferenceGrid<Dim>& ref, bool piecewise, const char* who)
    : topology_(std::move(topology)), ref_(ref), piecewise_(piecewise), who_(who)
{
    if (!topology_) throw Error(std::string(who) + ": null topology");
    if (ref_.dual_placement != DualPlacement::ReferenceCentre && ref_.dual_placement != DualPlacement::Barycentric)
        throw Error(std::string(who) + ": the dual placement must be ReferenceCentre or Barycentric");
    for (int a = 0; a < Dim; ++a) {
        if (ref_.lengths[a] == 0) ref_.lengths[a] = 1;
        if (ref_.lengths[a] < 0) throw Error(std::string(who) + ": lengths must be positive");
        const bool periodic = topology_->periodic(a);
        if (periodic) ref_.layout[a] = AxisLayout::UniformPrimal;
        axes_[a] = AxisGrid::make(static_cast<int>(topology_->options().cells[a]), periodic, ref_.layout[a],
                                  ref_.origin[a], ref_.lengths[a]);
    }
}

template <int Dim>
GridMappedGeometry<Dim>::~GridMappedGeometry() = default;

template <int Dim>
void GridMappedGeometry<Dim>::validate(bool detect_shifts)
{
    const std::string who(who_);
    // Sample points: the reference centres of the owned primal n-cells.
    PetscInt start[3] = {0, 0, 0}, count[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetCorners(topology_->base_dm(), &start[0], &start[1], &start[2], &count[0], &count[1], &count[2],
                                  nullptr, nullptr, nullptr));
    std::vector<Real> xi;
    for (PetscInt k = start[2]; k < start[2] + (Dim > 2 ? count[2] : 1); ++k)
        for (PetscInt j = start[1]; j < start[1] + (Dim > 1 ? count[1] : 1); ++j)
            for (PetscInt i = start[0]; i < start[0] + count[0]; ++i) {
                const PetscInt idx[3] = {i, j, k};
                for (int a = 0; a < Dim; ++a) xi.push_back(axes_[a].centre(static_cast<int>(idx[a])));
            }
    const std::size_t P = xi.size() / Dim;
    std::vector<Real> J(P * Dim * Dim), x(P * Dim);
    jacobian(xi, J);
    map(xi, x);

    int bad = 0;
    for (std::size_t p = 0; p < P; ++p) {
        const Real det = minor_det(J.data() + p * Dim * Dim, Dim, (1u << Dim) - 1u, (1u << Dim) - 1u);
        if (!(det > 0) || !std::isfinite(det)) bad = 1;
    }
    MPI_Comm comm = topology_->comm();
    DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, comm));
    if (bad) throw Error(who + ": the map must preserve orientation (det J > 0 at every reference cell centre)");

    if (ref_.orthogonal) {
        Real worst = 0;
        for (std::size_t p = 0; p < P; ++p) {
            const Real* Jp = J.data() + p * Dim * Dim;
            for (int a = 0; a < Dim; ++a)
                for (int b = a + 1; b < Dim; ++b) {
                    Real gab = 0, gaa = 0, gbb = 0;
                    for (int i = 0; i < Dim; ++i) {
                        gab += Jp[i * Dim + a] * Jp[i * Dim + b];
                        gaa += Jp[i * Dim + a] * Jp[i * Dim + a];
                        gbb += Jp[i * Dim + b] * Jp[i * Dim + b];
                    }
                    worst = std::max(worst, std::abs(gab) / std::sqrt(gaa * gbb));
                }
        }
        DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPIU_REAL, MPI_MAX, comm));
        if (worst > 1e-8)
            throw Error(who + ": the map is declared orthogonal, but its Jacobian columns are not (largest cosine " +
                        std::to_string(worst) + ")");
    }
    orthogonal_ = ref_.orthogonal || Dim == 1;

    if (!detect_shifts) return;
    for (int a = 0; a < Dim; ++a) {
        if (!axes_[a].periodic) continue;
        std::vector<Real> xs(xi), y(P * Dim);
        for (std::size_t p = 0; p < P; ++p) xs[p * Dim + a] += axes_[a].length;
        map(xs, y);
        std::array<Real, Dim> lo, hi;
        lo.fill(std::numeric_limits<Real>::max());
        hi.fill(std::numeric_limits<Real>::lowest());
        Real xscale = 1;
        for (std::size_t p = 0; p < P; ++p)
            for (int i = 0; i < Dim; ++i) {
                const Real d = y[p * Dim + i] - x[p * Dim + i];
                lo[i] = std::min(lo[i], d);
                hi[i] = std::max(hi[i], d);
                xscale = std::max({xscale, std::abs(x[p * Dim + i]), std::abs(y[p * Dim + i])});
            }
        DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, lo.data(), Dim, MPIU_REAL, MPI_MIN, comm));
        DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, hi.data(), Dim, MPIU_REAL, MPI_MAX, comm));
        DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &xscale, 1, MPIU_REAL, MPI_MAX, comm));
        for (int i = 0; i < Dim; ++i) {
            if (hi[i] - lo[i] > 1e-9 * xscale)
                throw Error(who + ": on periodic axis " + std::to_string(a) +
                            " the map must satisfy Phi(xi + L e_a) = Phi(xi) + s for a constant shift s");
            const Real s = Real(0.5) * (lo[i] + hi[i]);
            shifts_[a][i] = std::abs(s) <= 1e-12 * xscale ? Real(0) : s;
        }
    }
}

template <int Dim>
const AxisGrid& GridMappedGeometry<Dim>::reference_axis(int axis) const
{
    return axes_.at(axis);
}

template <int Dim>
const RectilinearGeometry<Dim>& GridMappedGeometry<Dim>::reference_geometry() const
{
    std::lock_guard lock(ref_mutex_);
    if (!reference_geometry_) {
        typename RectilinearGeometry<Dim>::Options o;
        for (int a = 0; a < Dim; ++a) {
            o.lengths[a] = axes_[a].length;
            o.origin[a] = axes_[a].origin;
            o.layout[a] = axes_[a].layout;
        }
        reference_geometry_ = RectilinearGeometry<Dim>::create(topology_, o);
    }
    return *reference_geometry_;
}

template <int Dim>
Real GridMappedGeometry<Dim>::length(int axis) const
{
    return ref_.lengths.at(axis);
}

template <int Dim>
Real GridMappedGeometry<Dim>::origin(int axis) const
{
    return ref_.origin.at(axis);
}

template <int Dim>
AxisLayout GridMappedGeometry<Dim>::layout(int axis) const
{
    return axes_.at(axis).layout;
}

template <int Dim>
std::array<Real, Dim> GridMappedGeometry<Dim>::period_shift(int axis) const
{
    return shifts_.at(axis);
}

template <int Dim>
const declib::Topology& GridMappedGeometry<Dim>::topology() const noexcept
{
    return *topology_;
}

template <int Dim>
std::array<Real, Dim> GridMappedGeometry<Dim>::barycentre(unsigned axes, std::array<int, Dim> index) const
{
    const int i1 = Dim > 1 ? index[1] : 0, i2 = Dim > 2 ? index[2] : 0;
    const auto key = std::make_tuple(axes, index[0], i1, i2);
    {
        std::lock_guard lock(bary_mutex_);
        if (auto it = barycentres_.find(key); it != barycentres_.end()) return it->second;
    }
    std::vector<double> qx, qw;
    detail::gauss_legendre(measure_points, qx, qw);
    const int kc = std::popcount(axes);
    int nq = 1;
    for (int i = 0; i < kc; ++i) nq *= measure_points;
    std::vector<Real> xi(static_cast<std::size_t>(nq * Dim)), w(static_cast<std::size_t>(nq));
    for (int q = 0; q < nq; ++q) {
        double wgt = 1;
        int rem = q;
        for (int ax = 0; ax < Dim; ++ax) {
            const AxisGrid& g = axes_[ax];
            Real& v = xi[static_cast<std::size_t>(q * Dim + ax)];
            if ((axes >> ax) & 1u) {
                const int p = rem % measure_points;
                rem /= measure_points;
                const Real lo = g.vertex(index[ax]), hi = g.vertex(index[ax] + 1);
                v = lo + qx[p] * (hi - lo);
                wgt *= qw[p] * (hi - lo);
            } else {
                v = g.vertex(index[ax]);
            }
        }
        w[static_cast<std::size_t>(q)] = wgt;
    }
    std::vector<Real> x(xi.size()), J(static_cast<std::size_t>(nq * Dim * Dim));
    map(xi, x);
    std::array<Real, Dim> b{};
    if (kc == 0) {
        for (int i = 0; i < Dim; ++i) b[i] = x[static_cast<std::size_t>(i)];
    } else {
        jacobian(xi, J);
        Real total = 0;
        for (int q = 0; q < nq; ++q) {
            const Real m = w[static_cast<std::size_t>(q)] * volume_element(J.data() + q * Dim * Dim, Dim, axes);
            total += m;
            for (int i = 0; i < Dim; ++i) b[i] += m * x[static_cast<std::size_t>(q * Dim + i)];
        }
        for (int i = 0; i < Dim; ++i) b[i] /= total;
    }
    std::lock_guard lock(bary_mutex_);
    barycentres_.emplace(key, b);
    return b;
}

template <int Dim>
const CellField& GridMappedGeometry<Dim>::measure(CellSet cells) const
{
    std::lock_guard lock(mutex_);
    const auto key = std::make_pair(static_cast<int>(cells.complex), cells.k);
    if (auto it = measures_.find(key); it != measures_.end()) return *it->second;

    const int ks = cells.complex == Complex::Primal ? cells.k : Dim - cells.k;
    auto field = std::make_unique<detail::StagCellField>(topology_->create_compatible_dm(ks, 1), cells, 1);
    const auto layout = detail::local_layout(field->dm());
    const auto slots = detail::slots_of(field->dm(), Dim);
    std::vector<double> qx, qw;
    detail::gauss_legendre(measure_points, qx, qw);
    const GridMappedAccess<Dim> acc{*this};
    typename GridMappedAccess<Dim>::Batch batch;
    std::vector<std::size_t> first;
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(field->local_vec(), &a));
    const auto& g = layout;
    for (const auto& s : topology_->strata(cells)) {
        const int slot = slots.s[detail::stratum_index(s.axes, Dim)][0];
        const unsigned span = cells.complex == Complex::Primal ? s.axes : complement(s.axes, Dim);
        // Fill every ghosted point (values outside the domain are harmless),
        // one batch of quadrature points per row of cells along x.
        for (int k = g.g0[2]; k < g.g0[2] + g.gn[2]; ++k)
            for (int j = g.g0[1]; j < g.g0[1] + g.gn[1]; ++j) {
                if (span == 0) {
                    for (int i = g.g0[0]; i < g.g0[0] + g.gn[0]; ++i) a[layout.index(i, j, k, slot)] = 1;
                    continue;
                }
                batch.clear();
                first.clear();
                // Barycentric dual cells are patches through the barycentres, not images of reference cells.
                const bool exact = static_cast<bool>(separable_axes_[0]) &&
                                   (cells.complex == Complex::Primal ||
                                    ref_.dual_placement == DualPlacement::ReferenceCentre);
                for (int i = g.g0[0]; i < g.g0[0] + g.gn[0]; ++i) {
                    const int idx[3] = {i, j, k};
                    double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
                    for (int ax = 0; ax < Dim; ++ax) {
                        const bool extends = (span >> ax) & 1u;
                        detail::cell_extent(axes_[ax], idx[ax], extends, cells.complex, lo[ax], hi[ax]);
                        // Dual cells cut by a boundary: their part inside the domain.
                        if (extends && cells.complex == Complex::Dual && axes_[ax].on_boundary(idx[ax]))
                            detail::clip_to_domain(axes_[ax], lo[ax], hi[ax]);
                        // Extended dual boundary cells (dual vertex index outside a
                        // bounded axis) lie in the boundary, as in de_rham_boundary().
                        if (!extends && cells.complex == Complex::Dual && !axes_[ax].periodic &&
                            (idx[ax] < 0 || idx[ax] >= axes_[ax].N))
                            lo[ax] = hi[ax] = idx[ax] < 0 ? axes_[ax].low() : axes_[ax].high();
                    }
                    if (exact) {
                        // A separable map: the product of the 1D lengths.
                        Real m = 1;
                        for (int ax = 0; ax < Dim; ++ax)
                            if ((span >> ax) & 1u) m *= std::abs(separable_axes_[ax](hi[ax]) - separable_axes_[ax](lo[ax]));
                        a[layout.index(i, j, k, slot)] = m;
                        continue;
                    }
                    first.push_back(batch.size());
                    acc.append_cell(span, cells.complex, lo, hi, qx, qw, batch);
                }
                if (exact) continue;
                first.push_back(batch.size());
                acc.finish(batch);
                for (int ii = 0; ii < g.gn[0]; ++ii) {
                    Real m = 0;
                    for (std::size_t p = first[static_cast<std::size_t>(ii)]; p < first[static_cast<std::size_t>(ii) + 1];
                         ++p)
                        m += batch.w[p] * volume_element(batch.J.data() + p * Dim * Dim, Dim, span);
                    a[layout.index(g.g0[0] + ii, j, k, slot)] = m;
                }
            }
    }
    DECLIB_PETSC(VecRestoreArray(field->local_vec(), &a));
    const CellField& ref = *field;
    measures_.emplace(key, std::move(field));
    return ref;
}

template <int Dim>
const CellField& GridMappedGeometry<Dim>::coordinates(Complex complex) const
{
    std::lock_guard lock(mutex_);
    const int key = static_cast<int>(complex);
    if (auto it = coordinates_.find(key); it != coordinates_.end()) return *it->second;
    const int ks = complex == Complex::Primal ? 0 : Dim;
    auto field = std::make_unique<detail::StagCellField>(topology_->create_compatible_dm(ks, Dim),
                                                         CellSet{complex, 0}, Dim);
    const auto layout = detail::local_layout(field->dm());
    const auto slots = detail::slots_of(field->dm(), Dim);
    const unsigned axes = complex == Complex::Primal ? 0u : (1u << Dim) - 1u;
    const int si = detail::stratum_index(axes, Dim);
    const bool bary = complex == Complex::Dual && ref_.dual_placement == DualPlacement::Barycentric;
    std::vector<Real> xi, x;
    for (int k = layout.g0[2]; k < layout.g0[2] + layout.gn[2]; ++k)
        for (int j = layout.g0[1]; j < layout.g0[1] + layout.gn[1]; ++j)
            for (int i = layout.g0[0]; i < layout.g0[0] + layout.gn[0]; ++i) {
                const int idx[3] = {i, j, k};
                if (bary) {
                    std::array<int, Dim> id{};
                    for (int ax = 0; ax < Dim; ++ax) id[ax] = idx[ax];
                    const auto b = barycentre(axes, id);
                    x.insert(x.end(), b.begin(), b.end());
                    continue;
                }
                for (int ax = 0; ax < Dim; ++ax)
                    xi.push_back(complex == Complex::Dual ? axes_[ax].centre(idx[ax]) : axes_[ax].vertex(idx[ax]));
            }
    if (!bary) {
        x.resize(xi.size());
        map(xi, x);
    }
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(field->local_vec(), &a));
    std::size_t p = 0;
    for (int k = layout.g0[2]; k < layout.g0[2] + layout.gn[2]; ++k)
        for (int j = layout.g0[1]; j < layout.g0[1] + layout.gn[1]; ++j)
            for (int i = layout.g0[0]; i < layout.g0[0] + layout.gn[0]; ++i, ++p)
                for (int ax = 0; ax < Dim; ++ax) a[layout.index(i, j, k, slots.s[si][ax])] = x[p * Dim + ax];
    DECLIB_PETSC(VecRestoreArray(field->local_vec(), &a));
    const CellField& ref = *field;
    coordinates_.emplace(key, std::move(field));
    return ref;
}

template <int Dim>
void GridMappedGeometry<Dim>::de_rham(const FormFunction& omega, Form& out, Quadrature quad) const
{
    const GridMappedAccess<Dim> acc{*this};
    detail::de_rham_on_grid<Dim>(*topology_, axes_, omega, out, quad, acc.integrator(), who_);
}

template <int Dim>
void GridMappedGeometry<Dim>::de_rham_boundary(const FormFunction& omega, const BoundaryRegion& region, Form& out,
                                               Quadrature quad) const
{
    const GridMappedAccess<Dim> acc{*this};
    detail::de_rham_boundary_on_grid<Dim>(*topology_, axes_, omega, region, out, quad, acc.integrator(), who_);
}

template <int Dim>
void GridMappedGeometry<Dim>::de_rham_boundary_corners(const FormFunction& omega, const BoundaryRegion& region,
                                                       Form& out, Quadrature quad) const
{
    const GridMappedAccess<Dim> acc{*this};
    detail::de_rham_boundary_on_grid<Dim>(*topology_, axes_, omega, region, out, quad, acc.integrator(), who_, true);
}

template <int Dim>
void GridMappedGeometry<Dim>::de_rham_exterior(const FormFunction& omega, const Form& form, Vec ext,
                                               Quadrature quad) const
{
    const GridMappedAccess<Dim> acc{*this};
    detail::de_rham_exterior_on_grid<Dim>(*topology_, axes_, omega, form, ext, quad, acc.integrator(), who_);
}

template <int Dim>
std::function<void(std::span<const Real>, std::span<Real>)> GridMappedGeometry<Dim>::interpolant(const Form& f) const
{
    if (&f.space().manifold().geometry() != this)
        throw TypeError(std::string(who_) + "::interpolant: the form is not on this geometry");
    auto ref = detail::reference_interpolant<Dim>(*topology_, axes_, f, who_);

    // Every rank gets the reference and physical coordinates of all
    // reference cell centres (the starting points of Newton's method), in buckets.
    std::array<int, Dim> N;
    std::size_t total = 1;
    for (int a = 0; a < Dim; ++a) {
        N[a] = axes_[a].N;
        total *= static_cast<std::size_t>(N[a]);
    }
    auto starts = std::make_shared<std::vector<Real>>(total * 2 * Dim, 0.0); // xi then x, per cell
    {
        PetscInt start[3] = {0, 0, 0}, count[3] = {1, 1, 1};
        DECLIB_PETSC(DMStagGetCorners(topology_->base_dm(), &start[0], &start[1], &start[2], &count[0], &count[1],
                                      &count[2], nullptr, nullptr, nullptr));
        std::vector<Real> xi, x;
        std::vector<std::size_t> ids;
        for (PetscInt k = start[2]; k < start[2] + (Dim > 2 ? count[2] : 1); ++k)
            for (PetscInt j = start[1]; j < start[1] + (Dim > 1 ? count[1] : 1); ++j)
                for (PetscInt i = start[0]; i < start[0] + count[0]; ++i) {
                    const PetscInt idx[3] = {i, j, k};
                    std::size_t id = 0;
                    for (int a = Dim - 1; a >= 0; --a) id = id * static_cast<std::size_t>(N[a]) + idx[a];
                    ids.push_back(id);
                    for (int a = 0; a < Dim; ++a) xi.push_back(axes_[a].centre(static_cast<int>(idx[a])));
                }
        x.resize(xi.size());
        map(xi, x);
        for (std::size_t p = 0; p < ids.size(); ++p)
            for (int a = 0; a < Dim; ++a) {
                (*starts)[ids[p] * 2 * Dim + a] = xi[p * Dim + a];
                (*starts)[ids[p] * 2 * Dim + Dim + a] = x[p * Dim + a];
            }
        DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, starts->data(), static_cast<int>(starts->size()), MPIU_REAL, MPI_SUM,
                                   topology_->comm()));
    }
    std::array<Real, Dim> bmin, bmax;
    bmin.fill(std::numeric_limits<Real>::max());
    bmax.fill(std::numeric_limits<Real>::lowest());
    for (std::size_t c = 0; c < total; ++c)
        for (int a = 0; a < Dim; ++a) {
            bmin[a] = std::min(bmin[a], (*starts)[c * 2 * Dim + Dim + a]);
            bmax[a] = std::max(bmax[a], (*starts)[c * 2 * Dim + Dim + a]);
        }
    const int nb = std::max(1, static_cast<int>(std::ceil(std::pow(static_cast<double>(total), 1.0 / Dim))));
    std::array<Real, Dim> bw;
    for (int a = 0; a < Dim; ++a) bw[a] = std::max<Real>((bmax[a] - bmin[a]) / nb, std::numeric_limits<Real>::min());
    std::size_t nbuckets = 1;
    for (int a = 0; a < Dim; ++a) nbuckets *= static_cast<std::size_t>(nb);
    auto first = std::make_shared<std::vector<std::size_t>>(nbuckets + 1, 0);
    auto members = std::make_shared<std::vector<std::size_t>>(total);
    auto bucket_of = [=](const Real* x, int* b) {
        for (int a = 0; a < Dim; ++a)
            b[a] = std::clamp(static_cast<int>(std::floor((x[a] - bmin[a]) / bw[a])), 0, nb - 1);
    };
    {
        std::vector<std::size_t> bid(total);
        for (std::size_t c = 0; c < total; ++c) {
            int b[3] = {0, 0, 0};
            bucket_of(starts->data() + c * 2 * Dim + Dim, b);
            std::size_t id = 0;
            for (int a = Dim - 1; a >= 0; --a) id = id * nb + b[a];
            bid[c] = id;
            ++(*first)[id + 1];
        }
        for (std::size_t q = 0; q < nbuckets; ++q) (*first)[q + 1] += (*first)[q];
        std::vector<std::size_t> fill(first->begin(), first->end() - 1);
        for (std::size_t c = 0; c < total; ++c) (*members)[fill[bid[c]]++] = c;
    }
    auto self = std::static_pointer_cast<const GridMappedGeometry<Dim>>(shared_from_this());
    Real hmin = std::numeric_limits<Real>::max();
    for (int a = 0; a < Dim; ++a) hmin = std::min(hmin, axes_[a].h);

    return [=](std::span<const Real> x, std::span<Real> v) {
        // Nearest cell centre: search rings of buckets until the ring is farther than the best.
        int b0[3] = {0, 0, 0};
        bucket_of(x.data(), b0);
        Real best = std::numeric_limits<Real>::max();
        std::size_t arg = 0;
        Real wmin = bw[0];
        for (int a = 1; a < Dim; ++a) wmin = std::min(wmin, bw[a]);
        for (int ring = 0; ring <= nb; ++ring) {
            int lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
            for (int a = 0; a < Dim; ++a) {
                lo[a] = std::max(0, b0[a] - ring);
                hi[a] = std::min(nb - 1, b0[a] + ring);
            }
            for (int bz = lo[2]; bz <= hi[2]; ++bz)
                for (int by = lo[1]; by <= hi[1]; ++by)
                    for (int bx = lo[0]; bx <= hi[0]; ++bx) {
                        const int bb[3] = {bx, by, bz};
                        bool on_ring = false;
                        for (int a = 0; a < Dim; ++a) on_ring = on_ring || std::abs(bb[a] - b0[a]) == ring;
                        if (!on_ring) continue;
                        std::size_t id = 0;
                        for (int a = Dim - 1; a >= 0; --a) id = id * nb + bb[a];
                        for (std::size_t m = (*first)[id]; m < (*first)[id + 1]; ++m) {
                            const std::size_t c = (*members)[m];
                            Real d = 0;
                            for (int a = 0; a < Dim; ++a) {
                                const Real e = x[a] - (*starts)[c * 2 * Dim + Dim + a];
                                d += e * e;
                            }
                            if (d < best) {
                                best = d;
                                arg = c;
                            }
                        }
                    }
            if (best < std::numeric_limits<Real>::max() && std::sqrt(best) <= ring * wmin) break;
        }
        // Newton's method on Phi(xi) = x.
        std::array<Real, Dim> xi, y;
        std::array<Real, Dim * Dim> J;
        for (int a = 0; a < Dim; ++a) xi[a] = (*starts)[arg * 2 * Dim + a];
        for (int it = 0; it < 50; ++it) {
            self->map(xi, y);
            self->jacobian(xi, J);
            Real rhs[3] = {0, 0, 0};
            for (int a = 0; a < Dim; ++a) rhs[a] = x[a] - y[a];
            if (!solve_small(J.data(), Dim, rhs)) break;
            Real step = 0;
            for (int a = 0; a < Dim; ++a) {
                xi[a] += rhs[a];
                step = std::max(step, std::abs(rhs[a]));
            }
            if (step <= 1e-13 * std::max<Real>(1, hmin)) break;
        }
        ref(xi, v);
    };
}

template <int Dim>
void GridMappedGeometry<Dim>::grid_jacobian(std::span<const Real> xi, std::span<Real> J) const
{
    if (!piecewise_) {
        jacobian(xi, J);
        return;
    }
    const std::size_t P = xi.size() / Dim;
    if (xi.size() % Dim != 0 || J.size() != P * Dim * Dim)
        throw Error(std::string(who_) + "::grid_jacobian: need n coordinates per point and n x n entries per point");
    constexpr int most = 7;
    // The columns of J at the points `at`, from seven points along an axis
    // whose centred stencil lies inside, else from `pts` points (one-sided).
    std::vector<char> one_sided(P, 0);
    const auto differences = [&](const std::vector<std::size_t>& at, int one_sided_pts, std::vector<Real>& out) {
        const std::size_t Q = at.size();
        out.assign(Q * Dim * Dim, 0);
        std::vector<Real> y(Q * most * Dim), x(Q * most * Dim), w(Q * most);
        for (int b = 0; b < Dim; ++b) {
            const AxisGrid& g = axes_[b];
            const Real h = g.h, lo = g.origin, hi = g.origin + g.length, tol = Real(1e-10) * h;
            for (std::size_t p = 0; p < Q; ++p) {
                const Real* point = &xi[at[p] * Dim];
                const Real s = point[b];
                // Offsets m0 .. m0 + pts - 1 of h from s, inside [lo, hi] on a non-periodic axis.
                int pts = most;
                Real m0 = -3;
                if (!g.periodic && (s + m0 * h < lo - tol || s + (m0 + most - 1) * h > hi + tol)) {
                    one_sided[at[p]] = 1;
                    pts = one_sided_pts;
                    m0 = -(pts / 2);
                    if (s + m0 * h < lo - tol) m0 = std::ceil((lo - tol - s) / h);
                    if (s + (m0 + pts - 1) * h > hi + tol) m0 = std::floor((hi + tol - s) / h) - (pts - 1);
                    if (s + m0 * h < lo - tol) m0 = (lo - s) / h; // fewer than pts cells: from the wall
                }
                Real t[most];
                for (int m = 0; m < most; ++m) {
                    t[m] = m < pts ? m0 + m : Real(0); // the points past pts have no weight
                    for (int a = 0; a < Dim; ++a) y[(p * most + m) * Dim + a] = point[a];
                    y[(p * most + m) * Dim + b] = s + t[m] * h;
                }
                // d/ds of the Lagrange polynomial through the offsets, at offset 0.
                for (int m = 0; m < most; ++m) {
                    Real sum = 0;
                    for (int q = 0; q < pts && m < pts; ++q) {
                        if (q == m) continue;
                        Real prod = 1 / (t[m] - t[q]);
                        for (int r = 0; r < pts; ++r)
                            if (r != m && r != q) prod *= (0 - t[r]) / (t[m] - t[r]);
                        sum += prod;
                    }
                    w[p * most + m] = sum / h;
                }
            }
            map(y, x);
            for (std::size_t p = 0; p < Q; ++p)
                for (int a = 0; a < Dim; ++a) {
                    Real d = 0;
                    for (int m = 0; m < most; ++m) d += w[p * most + m] * x[(p * most + m) * Dim + a];
                    out[p * Dim * Dim + a * Dim + b] = d;
                }
        }
    };

    std::vector<std::size_t> open(P);
    for (std::size_t p = 0; p < P; ++p) open[p] = p;
    std::vector<Real> d;
    differences(open, most, d);
    std::copy(d.begin(), d.end(), J.begin());

    // One-sided differences of high order have large weights (they sum to 28
    // in absolute value for seven points): on a mesh whose vertices are not
    // samples of a smooth map they can turn det J over. Where det J is far
    // from that of the edges next to the point, take fewer points.
    std::erase_if(open, [&](std::size_t p) { return !one_sided[p]; });
    if (open.empty()) return;
    const unsigned all = (1u << Dim) - 1u;
    std::vector<Real> edges;
    differences(open, 2, edges);
    std::vector<Real> det(P);
    for (std::size_t q = 0; q < open.size(); ++q) det[open[q]] = minor_det(&edges[q * Dim * Dim], Dim, all, all);
    const auto close = [&](const Real* M, std::size_t p) {
        const Real ratio = minor_det(M, Dim, all, all) / det[p];
        return ratio > Real(0.5) && ratio < Real(2);
    };
    std::erase_if(open, [&](std::size_t p) { return close(&J[p * Dim * Dim], p); });
    for (const int pts : {5, 3, 2}) {
        if (open.empty()) return;
        differences(open, pts, d);
        for (std::size_t q = 0; q < open.size(); ++q)
            std::copy_n(&d[q * Dim * Dim], Dim * Dim, &J[open[q] * Dim * Dim]);
        std::erase_if(open, [&](std::size_t p) { return close(&J[p * Dim * Dim], p); });
    }
}

template <int Dim>
std::unique_ptr<CellField> GridMappedGeometry<Dim>::pair_average(const Material& material, int ks,
                                                             Complex straight_host) const
{
    if (&material.geometry() != this) throw TypeError("Material: the material lives on another geometry");
    if (!orthogonal_)
        throw TypeError(std::string(who_) + ": the diagonal Hodge star takes materials only on orthogonal maps "
                        "(Options::orthogonal); use the Galerkin, discrete geometric or metric-averaged Hodge star");
    auto hook = [this](const Real* xi, Real* x, Real& jac, Real* frame) {
        Real J[Dim * Dim];
        map(std::span<const Real>(xi, Dim), std::span<Real>(x, Dim));
        jacobian(std::span<const Real>(xi, Dim), std::span<Real>(J, Dim * Dim));
        const unsigned all = (1u << Dim) - 1u;
        jac = std::abs(minor_det(J, Dim, all, all));
        grid_frame(J, Dim, frame);
    };
    return detail::diamond_average<Dim>(*topology_, axes_, material, ks, straight_host, hook);
}

template class GridMappedGeometry<1>;
template class GridMappedGeometry<2>;
template class GridMappedGeometry<3>;

namespace {

template <int Dim>
const declib::Geometry* reference_of(const declib::Geometry& geometry)
{
    const auto* g = dynamic_cast<const GridMappedGeometry<Dim>*>(&geometry);
    return g ? &g->reference_geometry() : nullptr;
}

template <int Dim>
bool copy_reference_axes(const declib::Geometry& geometry, std::array<AxisGrid, 3>& out)
{
    const auto* g = dynamic_cast<const GridMappedGeometry<Dim>*>(&geometry);
    if (!g) return false;
    for (int a = 0; a < Dim; ++a) out[a] = g->reference_axis(a);
    return true;
}

} // namespace

std::optional<std::array<AxisGrid, 3>> reference_axis_grids(const declib::Geometry& geometry)
{
    std::array<AxisGrid, 3> out{};
    if (copy_reference_axes<1>(geometry, out) || copy_reference_axes<2>(geometry, out) ||
        copy_reference_axes<3>(geometry, out))
        return out;
    return std::nullopt;
}

void grid_jacobian(const declib::MappedGeometry& geometry, std::span<const Real> xi, std::span<Real> J)
{
    if (const auto* g = dynamic_cast<const GridMappedGeometry<1>*>(&geometry)) return g->grid_jacobian(xi, J);
    if (const auto* g = dynamic_cast<const GridMappedGeometry<2>*>(&geometry)) return g->grid_jacobian(xi, J);
    if (const auto* g = dynamic_cast<const GridMappedGeometry<3>*>(&geometry)) return g->grid_jacobian(xi, J);
    geometry.jacobian(xi, J);
}

const declib::Geometry* reference_geometry(const declib::Geometry& geometry)
{
    if (const auto* g = reference_of<1>(geometry)) return g;
    if (const auto* g = reference_of<2>(geometry)) return g;
    return reference_of<3>(geometry);
}

} // namespace declib::stag
