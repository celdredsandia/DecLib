// Diamond averages of a material coefficient over the primal-dual pairs of a
// structured grid (Geometry::pair_average), shared by RectilinearGeometry and
// the orthogonal structured mapped geometries.
//
// The diamond of a primal k-cell and its dual cell is a reference box: the
// primal cell along its own axes and the (cut) dual cell along the others.
// The averages are tensor Gauss rules on that box. A hook maps each reference
// point to the physical point where the material is evaluated, the volume
// factor of the map there (det J, 1 on a rectilinear grid) and the unit
// tangents of the coordinate lines (the grid frame, columns of a Dim x Dim
// matrix; the identity on a rectilinear grid).
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/geometry/material.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/topology.hpp"
#include "detail/petsc.hpp"
#include "stag/cell_field.hpp"
#include "stag/reference_grid.hpp"

namespace declib::stag::detail {

/// Largest grid-frame off-diagonal entry of a full tensor, relative to the
/// geometric mean of the diagonal entries, that still counts as diagonal.
inline constexpr Real grid_frame_tolerance = Real(1e-8);

// The reference geometry of a diamond rule: identity map.
template <int Dim>
struct IdentityDiamondMap {
    void operator()(const Real* xi, Real* x, Real& jac, Real* frame) const
    {
        for (int a = 0; a < Dim; ++a) x[a] = xi[a];
        jac = 1;
        for (int i = 0; i < Dim * Dim; ++i) frame[i] = 0;
        for (int a = 0; a < Dim; ++a) frame[a * Dim + a] = 1;
    }
};

// The value of component `comp` of `material` at x along the grid frame:
// the component itself for scalars and diagonal tensors (whose components
// are given along the coordinate lines), and the diagonal entry of
// R^T K R for a full tensor, which must be diagonal in that frame.
template <int Dim>
Real grid_frame_value(const Material& material, const Real* x, const Real* frame, int comp)
{
    std::array<Real, 6> v{};
    const int nc = material.components();
    material.evaluate(std::span<const Real>(x, Dim), std::span<Real>(v.data(), static_cast<std::size_t>(nc)));
    if (!material.is_full_tensor()) {
        const Real w = v[nc == 1 ? 0 : comp];
        if (!(w > 0) || !std::isfinite(w))
            throw Error("Material: the coefficient must be positive and finite, got " + std::to_string(w));
        return w;
    }
    Real K[Dim][Dim];
    int c = 0;
    for (int a = 0; a < Dim; ++a)
        for (int b = a; b < Dim; ++b) {
            if (!std::isfinite(v[c])) throw Error("Material: the coefficient must be finite");
            K[a][b] = K[b][a] = v[c++];
        }
    // G = R^T K R, R = frame (columns = unit tangents).
    Real G[Dim][Dim];
    for (int a = 0; a < Dim; ++a)
        for (int b = 0; b < Dim; ++b) {
            Real s = 0;
            for (int i = 0; i < Dim; ++i)
                for (int j = 0; j < Dim; ++j) s += frame[i * Dim + a] * K[i][j] * frame[j * Dim + b];
            G[a][b] = s;
        }
    for (int a = 0; a < Dim; ++a)
        if (!(G[a][a] > 0) || !std::isfinite(G[a][a]))
            throw Error("Material: a full tensor coefficient must be symmetric positive definite");
    for (int a = 0; a < Dim; ++a)
        for (int b = a + 1; b < Dim; ++b)
            if (std::abs(G[a][b]) > grid_frame_tolerance * std::sqrt(G[a][a] * G[b][b]))
                throw TypeError("Material: the Diagonal Hodge star takes a full tensor coefficient only where it is "
                                "diagonal along the grid lines; use the Galerkin, discrete geometric or "
                                "metric-averaged Hodge star (HodgeScheme)");
    return G[comp][comp];
}

/**
 * Diamond averages of `material` on the primal ks-cells (see
 * Geometry::pair_average). `axes` are the reference axis grids, `map` the
 * hook described above.
 */
template <int Dim, class Map>
std::unique_ptr<CellField> diamond_average(const Topology<Dim>& topology, const std::array<AxisGrid, Dim>& axes,
                                           const Material& material, int ks, Complex straight_host, const Map& map)
{
    struct AxisPoint {
        double x;
        double w;
        int cell;
    };
    if (ks < 0 || ks > Dim) throw Error("Material::pair_weights: cell dimension out of range");
    const bool pwc = material.is_piecewise_constant();
    const int ncomp = material.components();
    const CoefficientAverage avg = material.average();

    const int npts = pwc ? 1 : std::max(1, (material.quadrature().order + 2) / 2);
    std::vector<double> qx, qw;
    gauss_legendre(npts, qx, qw);

    auto field =
        std::make_unique<StagCellField>(topology.create_compatible_dm(ks, 1), CellSet{Complex::Primal, ks}, 1);
    const auto layout = local_layout(field->dm());
    const auto slots = slots_of(field->dm(), Dim);
    const auto& cells = topology.options().cells;

    auto wrap = [&](int ax, double x) {
        if (!axes[ax].periodic) return x;
        const double L = axes[ax].length;
        double t = std::fmod(x - axes[ax].origin, L);
        if (t < 0) t += L;
        return axes[ax].origin + t;
    };

    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(field->local_vec(), &a));
    for (const auto& s : topology.strata(CellSet{Complex::Primal, ks})) {
        const int slot = slots.s[stratum_index(s.axes, Dim)][0];
        // Axes of the cell holding the straight form (tensor reading), and the
        // axes the coefficient acts in series along (harmonic for Layered).
        const unsigned straight_axes = straight_host == Complex::Primal ? s.axes : complement(s.axes, Dim);
        const unsigned along =
            material.series() == MaterialSeries::Straight ? straight_axes : complement(straight_axes, Dim);
        int comp = 0;
        if (ncomp > 1) {
            const unsigned m = material.reading() == FieldKind::OneForm ? straight_axes : complement(straight_axes, Dim);
            if (std::popcount(m) != 1)
                throw TypeError("Material: a tensor read as " +
                                std::string(material.reading() == FieldKind::OneForm ? "a 1-form" : "an (n-1)-form") +
                                " does not apply to the diagonal star on these cells (degree " + std::to_string(ks) +
                                "); use a scalar coefficient");
            comp = std::countr_zero(m);
        }
        // The value at reference point xi (in the cell `cell` for piecewise
        // constant materials, read at the reference centre of that cell), and
        // the volume factor of the map there.
        auto value_at = [&](const double* xi, const int* cell, Real& jac) {
            Real r[3] = {0, 0, 0}, x[3] = {0, 0, 0}, frame[9];
            for (int ax = 0; ax < Dim; ++ax) {
                if (pwc) {
                    int c = cell[ax];
                    const int N = static_cast<int>(cells[ax]);
                    if (axes[ax].periodic) c = ((c % N) + N) % N;
                    r[ax] = axes[ax].centre(c);
                } else {
                    r[ax] = wrap(ax, xi[ax]);
                }
            }
            map(r, x, jac, frame);
            if (pwc) {
                // The weight is that of the quadrature point, not of the centre.
                Real xr[3] = {0, 0, 0}, xx[3], fr[9];
                for (int ax = 0; ax < Dim; ++ax) xr[ax] = wrap(ax, xi[ax]);
                map(xr, xx, jac, fr);
            }
            return grid_frame_value<Dim>(material, x, frame, comp);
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
                        const AxisGrid& ag = axes[ax];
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
                            if (!ag.periodic && (idx[ax] < 0 || idx[ax] >= N)) empty = true;
                            else add(xi, xn, idx[ax]);
                        } else {
                            // The dual cell spans [c_{i-1}, c_i], cut at the boundary.
                            centre[ax] = xi;
                            const bool per = ag.periodic;
                            if (per || (idx[ax] >= 1 && idx[ax] <= N)) add(ag.centre(idx[ax] - 1), xi, idx[ax] - 1);
                            if (per || (idx[ax] >= 0 && idx[ax] <= N - 1)) add(xi, ag.centre(idx[ax]), idx[ax]);
                            if (p.empty()) empty = true;
                        }
                    }
                    Real result = 1;
                    if (!empty) {
                        if (avg == CoefficientAverage::Point && !pwc) {
                            const int dummy[3] = {0, 0, 0};
                            Real jac;
                            result = value_at(centre, dummy, jac);
                        } else {
                            // Enumerate the tensor rule, "along" axes in the outer loop.
                            int no = 1, ni = 1;
                            for (int ax = 0; ax < Dim; ++ax)
                                ((along >> ax) & 1u ? no : ni) *= static_cast<int>(pts[ax].size());
                            double sum_w = 0, sum_wv = 0, sum_wiv = 0; // arithmetic and harmonic over all
                            double out_w = 0, out_wiv = 0;            // Layered: harmonic of inner means
                            for (int o = 0; o < no; ++o) {
                                double in_w = 0, in_wv = 0;
                                for (int in = 0; in < ni; ++in) {
                                    double x[3] = {0, 0, 0}, w = 1;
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
                                    Real jac = 1;
                                    const double v = value_at(x, cell, jac);
                                    w *= jac;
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

} // namespace declib::stag::detail
