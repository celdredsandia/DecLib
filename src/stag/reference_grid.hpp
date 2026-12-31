// Internal: metric loops over the cells of a tensor-product reference grid.
//
// RectilinearGeometry and AnalyticGeometry share these loops: both describe
// every cell by its extent [lo, hi] along each axis of a reference grid made
// of one AxisGrid per axis (the physical grid itself for RectilinearGeometry).
// Only the integral over one such box differs, so it is a template
// parameter `integ` with the signature of integrate_cell():
//
//     void integ(const FormFunction& omega, unsigned cell_axes, Complex cell_complex, int b, int r,
//                int nbasis, const double* lo, const double* hi, const std::vector<double>& qx,
//                const std::vector<double>& qw, Scalar* acc);
//
// writing into acc[0..r) the integral of component b (all r fiber components)
// of omega over the box spanned by cell_axes, a primal or a dual cell
// (cell_complex) of the reference grid.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "declib/forms/boundary_condition.hpp"
#include "declib/forms/form.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/form_space.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/topology.hpp"
#include "detail/petsc.hpp"

namespace declib::stag::detail {

// Gauss-Legendre nodes and weights on [0, 1].
inline void gauss_legendre(int npts, std::vector<double>& x, std::vector<double>& w)
{
    x.assign(npts, 0);
    w.assign(npts, 0);
    for (int i = 0; i < npts; ++i) {
        double z = std::cos(M_PI * (i + 0.75) / (npts + 0.5));
        double p = 0, dp = 0;
        const auto evaluate = [&] {
            double p0 = 1, p1 = 0;
            for (int j = 1; j <= npts; ++j) {
                const double p2 = p1;
                p1 = p0;
                p0 = ((2.0 * j - 1) * z * p1 - (j - 1.0) * p2) / j;
            }
            p = p0;
            dp = npts * (z * p0 - p1) / (z * z - 1);
        };
        // The weights need the derivative at the final node: with that of the step before they sum to 1 - 3e-15.
        evaluate();
        for (int it = 0; it < 100; ++it) {
            const double dz = p / dp;
            z -= dz;
            evaluate();
            if (std::abs(dz) < 1e-15) break;
        }
        x[i] = 0.5 * (1 - z);
        w[i] = 1.0 / ((1 - z * z) * dp * dp);
    }
}

// Position of the k-subset `axes` in the basis dx^I of k-forms, ordered
// lexicographically by sorted index tuple I. For n <= 3 that is the order of
// the bit masks.
inline int basis_index(unsigned axes, int n)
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

inline int num_basis(int n, int k)
{
    int nb = 1;
    for (int i = 0; i < k; ++i) nb = nb * (n - i) / (i + 1);
    return nb;
}

// Extent along one axis of the cell with index i hosted on `host`: the
// primal extent [x_i, x_{i+1}] or the dual extent [c_{i-1}, c_i] when the
// cell extends along the axis, else the point x_i (primal) or c_i (dual).
inline void cell_extent(const AxisGrid& g, int i, bool extends, Complex host, double& lo, double& hi)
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
inline void clip_to_domain(const AxisGrid& g, double& lo, double& hi)
{
    lo = std::max(lo, static_cast<double>(g.low()));
    hi = std::min(hi, static_cast<double>(g.high()));
}

// Gauss points per axis for a Quadrature.
inline int gauss_points(Quadrature quad) { return std::max(1, (quad.order + 2) / 2); }

// Integral of omega over the box, read in the physical coordinates of the
// reference grid itself (no map).
template <int Dim>
struct IdentityIntegrator {
    void operator()(const FormFunction& omega, unsigned cell_axes, Complex /*cell_complex*/, int b, int r, int nbasis,
                    const double* lo, const double* hi, const std::vector<double>& qx, const std::vector<double>& qw,
                    Scalar* acc) const
    {
        integrate_cell<Dim>(omega, cell_axes, b, r, nbasis, lo, hi, qx, qw, acc);
    }
};

// Geometry::de_rham on the cells of `out`.
template <int Dim, class Integ>
void de_rham_on_grid(const Topology<Dim>& topo, const std::array<AxisGrid, Dim>& axes_, const FormFunction& omega,
                     Form& out, Quadrature quad, const Integ& integ, const char* who)
{
    const auto* space = dynamic_cast<const stag::FormSpace<Dim>*>(&out.space());
    if (!space) throw TypeError(std::string(who) + "::de_rham: form is not on a structured grid of this dimension");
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
                    integ(omega, cell_axes, host, b, r, nbasis, lo, hi, qx, qw, acc.data());
                    for (int c = 0; c < r; ++c) a[layout.index(i, j, k, slots.s[si][c])] = acc[c];
                }
    }
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    DECLIB_PETSC(DMLocalToGlobal(dm, loc, INSERT_VALUES, out.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &loc));
}

// Geometry::de_rham_boundary on the extended dual boundary cells of `region`
// or, with `corners`, Geometry::de_rham_boundary_corners: the cells beyond two
// or more walls (edges and corners of the box) next to those of `region`.
template <int Dim, class Integ>
void de_rham_boundary_on_grid(const Topology<Dim>& topo, const std::array<AxisGrid, Dim>& axes_,
                              const FormFunction& omega, const BoundaryRegion& region, Form& out, Quadrature quad,
                              const Integ& integ, const char* who, bool corners = false)
{
    const auto* space = dynamic_cast<const stag::FormSpace<Dim>*>(&out.space());
    if (!space) throw TypeError(std::string(who) + "::de_rham_boundary: form is not on a structured grid of this dimension");
    if (out.space().cells().complex != Complex::Dual)
        throw TypeError("natural boundary data needs a form hosted on the dual complex");
    if (!region.label_name().empty()) throw TypeError("structured grids have no labelled boundary regions");

    // Faces to fill: (axis, side) pairs.
    std::vector<std::pair<int, Side>> faces;
    if (region.axis()) {
        const int ax = *region.axis();
        if (ax < 0 || ax >= Dim) throw TypeError("boundary region axis out of range");
        if (topo.periodic(ax)) throw TypeError("boundary region names a periodic axis");
        faces.emplace_back(ax, region.side());
    } else {
        for (int ax = 0; ax < Dim; ++ax)
            if (!topo.periodic(ax)) {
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
    if (corners) {
        // Every set W of two or more bounded axes of the stratum with a side
        // per axis; the set must hold a face of the region.
        for (const auto& s : space->strata()) {
            unsigned bounded = 0;
            for (int ax = 0; ax < Dim; ++ax)
                if (((s.axes >> ax) & 1u) && !topo.periodic(ax)) bounded |= 1u << ax;
            const int si = detail::stratum_index(s.axes, Dim);
            const unsigned cell_axes = complement(s.axes, Dim);
            const int b = basis_index(cell_axes, Dim);
            for (unsigned W = 1; W < (1u << Dim); ++W) {
                if ((W & ~bounded) != 0 || std::popcount(W) < 2) continue;
                for (unsigned high = 0; high < (1u << Dim); ++high) {
                    if ((high & ~W) != 0) continue;
                    bool in_region = false;
                    for (const auto& [nb, side] : faces)
                        in_region = in_region ||
                                    (((W >> nb) & 1u) && (((high >> nb) & 1u) != 0) == (side == Side::High));
                    if (!in_region) continue;
                    auto box = detail::owned_cells(dm, s.axes);
                    bool here = true;
                    for (int ax = 0; ax < Dim; ++ax) {
                        if (!((W >> ax) & 1u)) continue;
                        const int nn = static_cast<int>(topo.options().cells[ax]);
                        if ((high >> ax) & 1u) {
                            here = here && box.hi[ax] == nn;
                            box.lo[ax] = nn;
                            box.hi[ax] = nn + 1;
                        } else {
                            here = here && box.lo[ax] == 0;
                            box.lo[ax] = -1;
                            box.hi[ax] = 0;
                        }
                    }
                    if (!here) continue;
                    for (int k = box.lo[2]; k < box.hi[2]; ++k)
                        for (int j = box.lo[1]; j < box.hi[1]; ++j)
                            for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                                const int idx[3] = {i, j, k};
                                double lo[3], hi[3];
                                for (int ax = 0; ax < Dim; ++ax) {
                                    const AxisGrid& g = axes_[ax];
                                    if ((W >> ax) & 1u) {
                                        lo[ax] = hi[ax] = ((high >> ax) & 1u) ? g.high() : g.low();
                                    } else {
                                        const bool extends = (cell_axes >> ax) & 1u;
                                        cell_extent(g, idx[ax], extends, Complex::Dual, lo[ax], hi[ax]);
                                        if (extends) clip_to_domain(g, lo[ax], hi[ax]);
                                    }
                                }
                                integ(omega, cell_axes, Complex::Dual, b, r, nbasis, lo, hi, qx, qw, acc.data());
                                for (int c = 0; c < r; ++c) a[layout.index(i, j, k, slots.s[si][c])] = acc[c];
                            }
                }
            }
        }
        faces.clear();
    }
    for (const auto& [nb, side] : faces) {
        const int nn = static_cast<int>(topo.options().cells[nb]);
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
                        integ(omega, cell_axes, Complex::Dual, b, r, nbasis, lo, hi, qx, qw, acc.data());
                        for (int c = 0; c < r; ++c) a[layout.index(i, j, k, slots.s[si][c])] = acc[c];
                    }
        }
    }
    DECLIB_PETSC(VecRestoreArray(loc, &a));
}

// Geometry::de_rham_exterior on the cells outside the domain.
template <int Dim, class Integ>
void de_rham_exterior_on_grid(const Topology<Dim>& topo, const std::array<AxisGrid, Dim>& axes_,
                              const FormFunction& omega, const Form& form, Vec ext, Quadrature quad,
                              const Integ& integ, const char* who)
{
    const auto* space = dynamic_cast<const stag::FormSpace<Dim>*>(&form.space());
    if (!space) throw TypeError(std::string(who) + "::de_rham_exterior: form is not on a structured grid of this dimension");
    bool open = false;
    for (int ax = 0; ax < Dim; ++ax) open = open || !topo.periodic(ax);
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
    const int pieces = Dim == 1 ? 3 : Dim == 2 ? 9 : 27;
    std::vector<Scalar> full(static_cast<std::size_t>(r)), part(static_cast<std::size_t>(r));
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
                        const int N = static_cast<int>(topo.options().cells[ax]);
                        if (topo.periodic(ax)) {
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
                        if (!topo.periodic(ax)) {
                            const double x0 = g.low(), x1 = g.high();
                            clip_to_domain(g, ilo[ax], ihi[ax]);
                            const double tol = 1e-12 * g.h;
                            if (extends ? ihi[ax] <= ilo[ax] : (lo[ax] < x0 - tol || lo[ax] > x1 + tol)) inside = false;
                        }
                    }
                    // Dual cells: only the part outside the domain. Primal cells are either outside or in a boundary
                    // plane: the whole cell.
                    if (host != Complex::Dual || !cut || !inside) {
                        integ(omega, cell_axes, host, b, r, nbasis, lo, hi, qx, qw, full.data());
                    } else {
                        // The boxes that the walls cut the cell into, but the one inside: each by itself, not the whole
                        // cell less that one, so the densities stay in the range of a form that jumps next to a wall.
                        std::fill(full.begin(), full.end(), Scalar(0));
                        for (int piece = 1; piece < pieces; ++piece) {
                            double plo[3], phi[3];
                            bool empty = false;
                            for (int ax = 0, q = piece; ax < Dim; ++ax, q /= 3) {
                                const int side = q % 3; // inside, below, above
                                plo[ax] = side == 0 ? ilo[ax] : side == 1 ? lo[ax] : ihi[ax];
                                phi[ax] = side == 0 ? ihi[ax] : side == 1 ? ilo[ax] : hi[ax];
                                empty = empty || (side != 0 && !(phi[ax] > plo[ax]));
                            }
                            if (empty) continue;
                            integ(omega, cell_axes, host, b, r, nbasis, plo, phi, qx, qw, part.data());
                            for (int c = 0; c < r; ++c) full[c] += part[c];
                        }
                    }
                    for (int c = 0; c < r; ++c) a[layout.index(i, j, k, slots.s[si][c])] = full[c];
                }
    }
    DECLIB_PETSC(VecRestoreArray(ext, &a));
}

// The interpolant of the 0-form f in the coordinates of the reference grid:
// multilinear between vertices, or piecewise constant per primal n-cell for
// a 0-form hosted on the dual complex.
template <int Dim>
std::function<void(std::span<const Real>, std::span<Real>)>
reference_interpolant(const Topology<Dim>& topo, const std::array<AxisGrid, Dim>& axes_, const Form& f, const char* who)
{
    const auto* space = dynamic_cast<const stag::FormSpace<Dim>*>(&f.space());
    if (!space) throw TypeError(std::string(who) + "::interpolant: the form is not on a structured grid of this dimension");
    if (f.type().degree != 0) throw TypeError(std::string(who) + "::interpolant: needs a 0-form");
    const bool on_cells = f.space().cells().complex == Complex::Dual;
    const int r = f.type().bundle.rank();
    // Number of value points per axis: cells, or vertices (N + 1 unless periodic).
    std::array<int, 3> np{1, 1, 1}, N{1, 1, 1};
    std::array<bool, 3> per{false, false, false};
    std::array<AxisGrid, 3> g{};
    for (int ax = 0; ax < Dim; ++ax) {
        N[ax] = static_cast<int>(topo.options().cells[ax]);
        per[ax] = topo.periodic(ax);
        np[ax] = on_cells || per[ax] ? N[ax] : N[ax] + 1;
        g[ax] = axes_[ax];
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
                               topo.comm()));
    return [=](std::span<const Real> x, std::span<Real> v) {
        // Per axis: up to two points and their weights.
        int idx[3][2] = {{0, 0}, {0, 0}, {0, 0}};
        double wt[3][2] = {{1, 0}, {1, 0}, {1, 0}};
        for (int ax = 0; ax < Dim; ++ax) {
            const AxisGrid& ag = g[ax];
            if (on_cells) {
                int c = ag.cell_of(x[ax]);
                if (per[ax]) c = ((c % N[ax]) + N[ax]) % N[ax];
                else c = std::clamp(c, 0, N[ax] - 1);
                idx[ax][0] = c;
            } else {
                int i0 = ag.cell_of(x[ax]);
                double s = 0;
                if (per[ax]) {
                    s = (x[ax] - ag.vertex(i0)) / ag.h;
                    i0 = ((i0 % N[ax]) + N[ax]) % N[ax];
                    idx[ax][0] = i0;
                    idx[ax][1] = (i0 + 1) % N[ax];
                } else {
                    i0 = std::clamp(i0, 0, N[ax] - 1);
                    s = (x[ax] - ag.vertex(i0)) / (ag.vertex(i0 + 1) - ag.vertex(i0));
                    s = std::clamp(s, 0.0, 1.0);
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

} // namespace declib::stag::detail
