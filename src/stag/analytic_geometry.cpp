#include "declib/stag/analytic_geometry.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <vector>

#include "declib/forms/form.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include "stag/cell_field.hpp"
#include "stag/reference_grid.hpp"

namespace declib::stag {

namespace {

// Determinant of the k x k submatrix of the row-major m x n matrix J with
// the rows in `rows` and the columns in `cols` (bit masks, k <= 3).
Real minor_det(const Real* J, int n, unsigned rows, unsigned cols)
{
    int r[3], c[3], k = 0, kc = 0;
    for (int i = 0; i < 3; ++i)
        if ((rows >> i) & 1u) r[k++] = i;
    for (int i = 0; i < 3; ++i)
        if ((cols >> i) & 1u) c[kc++] = i;
    auto e = [&](int i, int j) { return J[r[i] * n + c[j]]; };
    switch (k) {
    case 0: return 1;
    case 1: return e(0, 0);
    case 2: return e(0, 0) * e(1, 1) - e(0, 1) * e(1, 0);
    default:
        return e(0, 0) * (e(1, 1) * e(2, 2) - e(1, 2) * e(2, 1)) - e(0, 1) * (e(1, 0) * e(2, 2) - e(1, 2) * e(2, 0)) +
               e(0, 2) * (e(1, 0) * e(2, 1) - e(1, 1) * e(2, 0));
    }
}

// k-dimensional volume element sqrt(det(J_A^T J_A)) of the columns A of J (m = n).
Real volume_element(const Real* J, int n, unsigned cols)
{
    int c[3], k = 0;
    for (int i = 0; i < 3; ++i)
        if ((cols >> i) & 1u) c[k++] = i;
    if (k == 0) return 1;
    if (k == n) return std::abs(minor_det(J, n, (1u << n) - 1u, cols));
    Real G[3][3];
    for (int a = 0; a < k; ++a)
        for (int b = 0; b < k; ++b) {
            Real s = 0;
            for (int i = 0; i < n; ++i) s += J[i * n + c[a]] * J[i * n + c[b]];
            G[a][b] = s;
        }
    if (k == 1) return std::sqrt(G[0][0]);
    return std::sqrt(std::max<Real>(0, G[0][0] * G[1][1] - G[0][1] * G[1][0]));
}

// Solve the n x n system J d = rhs in place (n <= 3), by Cramer's rule.
bool solve_small(const Real* J, int n, Real* rhs)
{
    const unsigned all = (1u << n) - 1u;
    const Real det = minor_det(J, n, all, all);
    if (!(std::abs(det) > 0) || !std::isfinite(det)) return false;
    Real out[3] = {0, 0, 0};
    for (int a = 0; a < n; ++a) {
        Real M[9];
        for (int i = 0; i < n; ++i)
            for (int b = 0; b < n; ++b) M[i * n + b] = b == a ? rhs[i] : J[i * n + b];
        out[a] = minor_det(M, n, all, all) / det;
    }
    for (int a = 0; a < n; ++a) rhs[a] = out[a];
    return true;
}

// Pull-back integral over a reference box: omega(Phi(xi)) evaluated on the
// images J t_hat of the reference axes the box spans.
template <int Dim>
struct MappedIntegrator {
    const AnalyticGeometry<Dim>& g;
    mutable std::vector<Real> xi, x, J, w;
    mutable std::vector<Scalar> vals;

    void operator()(const FormFunction& omega, unsigned cell_axes, int /*b*/, int r, int nbasis, const double* lo,
                    const double* hi, const std::vector<double>& qx, const std::vector<double>& qw, Scalar* acc) const
    {
        const int npts = static_cast<int>(qx.size());
        const int kc = std::popcount(cell_axes);
        int nq = 1;
        for (int i = 0; i < kc; ++i) nq *= npts;
        xi.resize(static_cast<std::size_t>(nq * Dim));
        x.resize(static_cast<std::size_t>(nq * Dim));
        w.resize(static_cast<std::size_t>(nq));
        for (int q = 0; q < nq; ++q) {
            double wgt = 1;
            int rem = q;
            for (int ax = 0; ax < Dim; ++ax) {
                Real& v = xi[static_cast<std::size_t>(q * Dim + ax)];
                if ((cell_axes >> ax) & 1u) {
                    const int p = rem % npts;
                    rem /= npts;
                    v = lo[ax] + qx[p] * (hi[ax] - lo[ax]);
                    wgt *= qw[p] * (hi[ax] - lo[ax]);
                } else {
                    v = lo[ax];
                }
            }
            w[static_cast<std::size_t>(q)] = wgt;
        }
        g.map(xi, x);
        if (kc > 0) {
            J.resize(static_cast<std::size_t>(nq * Dim * Dim));
            g.jacobian(xi, J);
        }
        vals.resize(static_cast<std::size_t>(nbasis * r));
        for (int c = 0; c < r; ++c) acc[c] = 0;
        for (int q = 0; q < nq; ++q) {
            std::fill(vals.begin(), vals.end(), 0);
            omega(std::span<const Real>(x.data() + q * Dim, Dim), std::span<Scalar>(vals));
            // (Phi^* omega)_I = sum_K omega_K det J[K, I] over k-subsets K of the physical axes.
            for (unsigned K = 0; K < (1u << Dim); ++K) {
                if (std::popcount(K) != kc) continue;
                const Real m = kc == 0 ? Real(1) : minor_det(J.data() + q * Dim * Dim, Dim, K, cell_axes);
                const int bk = detail::basis_index(K, Dim);
                for (int c = 0; c < r; ++c) acc[c] += w[static_cast<std::size_t>(q)] * m * vals[bk * r + c];
            }
        }
    }
};

constexpr int measure_points = 4; // Gauss points per axis for cell measures

} // namespace

template <int Dim>
AnalyticGeometry<Dim>::AnalyticGeometry(std::shared_ptr<const Topology<Dim>> topology, const Options& options)
    : topology_(std::move(topology)), options_(options)
{
    for (int a = 0; a < Dim; ++a) {
        if (options_.lengths[a] == 0) options_.lengths[a] = 1;
        if (options_.lengths[a] < 0) throw Error("AnalyticGeometry: lengths must be positive");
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
std::shared_ptr<const AnalyticGeometry<Dim>> AnalyticGeometry<Dim>::create(std::shared_ptr<const Topology<Dim>> topology,
                                                                           const Options& options)
{
    if (!topology) throw Error("AnalyticGeometry: null topology");
    if (!options.map) throw Error("AnalyticGeometry: the map is required");
    auto g = std::shared_ptr<AnalyticGeometry<Dim>>(new AnalyticGeometry<Dim>(std::move(topology), options));
    g->validate();
    return g;
}

template <int Dim>
AnalyticGeometry<Dim>::~AnalyticGeometry() = default;

template <int Dim>
void AnalyticGeometry<Dim>::validate()
{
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

    // Orientation and finiteness.
    int bad = 0;
    for (std::size_t p = 0; p < P; ++p) {
        const Real det = minor_det(J.data() + p * Dim * Dim, Dim, (1u << Dim) - 1u, (1u << Dim) - 1u);
        if (!(det > 0) || !std::isfinite(det)) bad = 1;
    }
    MPI_Comm comm = topology_->comm();
    DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, comm));
    if (bad) throw Error("AnalyticGeometry: the map must preserve orientation (det J > 0 at every reference cell centre)");

    // Orthogonality, if declared.
    if (options_.orthogonal) {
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
            throw Error("AnalyticGeometry: the map is declared orthogonal, but its Jacobian columns are not "
                        "(largest cosine " + std::to_string(worst) + ")");
    }
    orthogonal_ = options_.orthogonal || Dim == 1;

    // Shift periodicity on periodic axes.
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
                throw Error("AnalyticGeometry: on periodic axis " + std::to_string(a) +
                            " the map must satisfy Phi(xi + L e_a) = Phi(xi) + s for a constant shift s");
            const Real s = Real(0.5) * (lo[i] + hi[i]);
            shifts_[a][i] = std::abs(s) <= 1e-12 * xscale ? Real(0) : s;
        }
    }
}

template <int Dim>
const AxisGrid& AnalyticGeometry<Dim>::reference_axis(int axis) const
{
    return axes_.at(axis);
}

template <int Dim>
Real AnalyticGeometry<Dim>::length(int axis) const
{
    return options_.lengths.at(axis);
}

template <int Dim>
Real AnalyticGeometry<Dim>::origin(int axis) const
{
    return options_.origin.at(axis);
}

template <int Dim>
Complex AnalyticGeometry<Dim>::uniform_complex(int axis) const
{
    return options_.uniform.at(axis);
}

template <int Dim>
std::array<Real, Dim> AnalyticGeometry<Dim>::period_shift(int axis) const
{
    return shifts_.at(axis);
}

template <int Dim>
bool AnalyticGeometry<Dim>::has_jacobian() const noexcept
{
    return static_cast<bool>(options_.jacobian);
}

template <int Dim>
void AnalyticGeometry<Dim>::map(std::span<const Real> xi, std::span<Real> x) const
{
    if (xi.size() % Dim != 0 || x.size() != xi.size())
        throw Error("AnalyticGeometry::map: need n coordinates per point in and out");
    options_.map(xi, x);
}

template <int Dim>
void AnalyticGeometry<Dim>::jacobian(std::span<const Real> xi, std::span<Real> J) const
{
    const std::size_t P = xi.size() / Dim;
    if (xi.size() % Dim != 0 || J.size() != P * Dim * Dim)
        throw Error("AnalyticGeometry::jacobian: need n coordinates per point and n x n entries per point");
    if (options_.jacobian) {
        options_.jacobian(xi, J);
        return;
    }
    // Sixth-order central difference: 6 shifted copies of the points per axis, one batch.
    static constexpr int off[6] = {-3, -2, -1, 1, 2, 3};
    static constexpr Real coef[6] = {-1, 9, -45, 45, -9, 1}; // over 60 delta
    std::vector<Real> pts(6 * Dim * P * Dim), vals(6 * Dim * P * Dim);
    std::array<Real, Dim> delta;
    for (int a = 0; a < Dim; ++a) delta[a] = Real(2e-3) * options_.lengths[a];
    for (int a = 0; a < Dim; ++a)
        for (int s = 0; s < 6; ++s) {
            Real* block = pts.data() + (static_cast<std::size_t>(a) * 6 + s) * P * Dim;
            std::copy(xi.begin(), xi.end(), block);
            for (std::size_t p = 0; p < P; ++p) block[p * Dim + a] += off[s] * delta[a];
        }
    options_.map(pts, vals);
    for (std::size_t p = 0; p < P; ++p)
        for (int a = 0; a < Dim; ++a)
            for (int i = 0; i < Dim; ++i) {
                Real d = 0;
                for (int s = 0; s < 6; ++s) d += coef[s] * vals[((static_cast<std::size_t>(a) * 6 + s) * P + p) * Dim + i];
                J[p * Dim * Dim + i * Dim + a] = d / (60 * delta[a]);
            }
}

template <int Dim>
const declib::Topology& AnalyticGeometry<Dim>::topology() const noexcept
{
    return *topology_;
}

template <int Dim>
const CellField& AnalyticGeometry<Dim>::measure(CellSet cells) const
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
    std::vector<Real> xi, J;
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(field->local_vec(), &a));
    const auto& g = layout;
    for (const auto& s : topology_->strata(cells)) {
        const int slot = slots.s[detail::stratum_index(s.axes, Dim)][0];
        const unsigned span = cells.complex == Complex::Primal ? s.axes : complement(s.axes, Dim);
        const int kc = std::popcount(span);
        int nq = 1;
        for (int i = 0; i < kc; ++i) nq *= measure_points;
        // Fill every ghosted point (values outside the domain are harmless),
        // one batch of quadrature points per row of cells along x.
        for (int k = g.g0[2]; k < g.g0[2] + g.gn[2]; ++k)
            for (int j = g.g0[1]; j < g.g0[1] + g.gn[1]; ++j) {
                if (kc == 0) {
                    for (int i = g.g0[0]; i < g.g0[0] + g.gn[0]; ++i) a[layout.index(i, j, k, slot)] = 1;
                    continue;
                }
                const int ni = g.gn[0];
                xi.assign(static_cast<std::size_t>(ni * nq * Dim), 0);
                std::vector<Real> wts(static_cast<std::size_t>(ni * nq));
                for (int ii = 0; ii < ni; ++ii) {
                    const int idx[3] = {g.g0[0] + ii, j, k};
                    double lo[3], hi[3];
                    for (int ax = 0; ax < Dim; ++ax) {
                        const bool extends = (span >> ax) & 1u;
                        detail::cell_extent(axes_[ax], idx[ax], extends, cells.complex, lo[ax], hi[ax]);
                        // Dual cells cut by a boundary: their part inside the domain.
                        if (extends && cells.complex == Complex::Dual && axes_[ax].on_boundary(idx[ax]))
                            detail::clip_to_domain(axes_[ax], lo[ax], hi[ax]);
                    }
                    for (int q = 0; q < nq; ++q) {
                        double wgt = 1;
                        int rem = q;
                        for (int ax = 0; ax < Dim; ++ax) {
                            Real& v = xi[static_cast<std::size_t>((ii * nq + q) * Dim + ax)];
                            if ((span >> ax) & 1u) {
                                const int p = rem % measure_points;
                                rem /= measure_points;
                                v = lo[ax] + qx[p] * (hi[ax] - lo[ax]);
                                wgt *= qw[p] * (hi[ax] - lo[ax]);
                            } else {
                                v = lo[ax];
                            }
                        }
                        wts[static_cast<std::size_t>(ii * nq + q)] = wgt;
                    }
                }
                J.resize(static_cast<std::size_t>(ni * nq * Dim * Dim));
                jacobian(xi, J);
                for (int ii = 0; ii < ni; ++ii) {
                    Real m = 0;
                    for (int q = 0; q < nq; ++q) {
                        const std::size_t p = static_cast<std::size_t>(ii * nq + q);
                        m += wts[p] * volume_element(J.data() + p * Dim * Dim, Dim, span);
                    }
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
const CellField& AnalyticGeometry<Dim>::coordinates(Complex complex) const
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
    std::vector<Real> xi, x;
    for (int k = layout.g0[2]; k < layout.g0[2] + layout.gn[2]; ++k)
        for (int j = layout.g0[1]; j < layout.g0[1] + layout.gn[1]; ++j)
            for (int i = layout.g0[0]; i < layout.g0[0] + layout.gn[0]; ++i) {
                const int idx[3] = {i, j, k};
                for (int ax = 0; ax < Dim; ++ax)
                    xi.push_back(complex == Complex::Dual ? axes_[ax].centre(idx[ax]) : axes_[ax].vertex(idx[ax]));
            }
    x.resize(xi.size());
    map(xi, x);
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
void AnalyticGeometry<Dim>::de_rham(const FormFunction& omega, Form& out, Quadrature quad) const
{
    detail::de_rham_on_grid<Dim>(*topology_, axes_, omega, out, quad, MappedIntegrator<Dim>{*this, {}, {}, {}, {}, {}},
                                 "AnalyticGeometry");
}

template <int Dim>
void AnalyticGeometry<Dim>::de_rham_boundary(const FormFunction& omega, const BoundaryRegion& region, Form& out,
                                             Quadrature quad) const
{
    detail::de_rham_boundary_on_grid<Dim>(*topology_, axes_, omega, region, out, quad,
                                          MappedIntegrator<Dim>{*this, {}, {}, {}, {}, {}}, "AnalyticGeometry");
}

template <int Dim>
void AnalyticGeometry<Dim>::de_rham_exterior(const FormFunction& omega, const Form& form, Vec ext, Quadrature quad) const
{
    detail::de_rham_exterior_on_grid<Dim>(*topology_, axes_, omega, form, ext, quad,
                                          MappedIntegrator<Dim>{*this, {}, {}, {}, {}, {}}, "AnalyticGeometry");
}

template <int Dim>
std::function<void(std::span<const Real>, std::span<Real>)> AnalyticGeometry<Dim>::interpolant(const Form& f) const
{
    if (&f.space().manifold().geometry() != this)
        throw TypeError("AnalyticGeometry::interpolant: the form is not on this geometry");
    auto ref = detail::reference_interpolant<Dim>(*topology_, axes_, f, "AnalyticGeometry");

    // Every rank gets the reference and physical coordinates of all dual
    // vertices (the starting points of Newton's method), in buckets.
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
    // Buckets over the bounding box of the physical dual vertices.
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
    auto self = std::static_pointer_cast<const AnalyticGeometry<Dim>>(shared_from_this());
    Real hmin = std::numeric_limits<Real>::max();
    for (int a = 0; a < Dim; ++a) hmin = std::min(hmin, axes_[a].h);

    return [=](std::span<const Real> x, std::span<Real> v) {
        // Nearest dual vertex: search rings of buckets until the ring is farther than the best.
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
            if (step <= 1e-13 * std::max<Real>(1, hmin) ) break;
        }
        ref(xi, v);
    };
}

template class AnalyticGeometry<1>;
template class AnalyticGeometry<2>;
template class AnalyticGeometry<3>;

} // namespace declib::stag
