#include "declib/stag/polynomial_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "declib/core/error.hpp"

namespace declib::stag {

namespace {

template <int Dim>
ReferenceGrid<Dim> reference_of(const typename PolynomialGeometry<Dim>::Options& o)
{
    ReferenceGrid<Dim> r;
    r.lengths = o.lengths;
    r.origin = o.origin;
    r.layout = o.layout;
    r.dual_placement = o.dual_placement;
    return r;
}

std::vector<Real> local_nodes(int degree)
{
    switch (degree) {
    case 1: return {0, 1};
    case 2: return {0, Real(0.5), 1};
    // Degrees 3 to 5: the Gauss-Lobatto points of degree + 1 nodes, mapped to [0, 1].
    case 3: {
        const Real d = Real(0.5) / std::sqrt(Real(5));
        return {0, Real(0.5) - d, Real(0.5) + d, 1};
    }
    case 4: {
        const Real d = Real(0.5) * std::sqrt(Real(3) / Real(7));
        return {0, Real(0.5) - d, Real(0.5), Real(0.5) + d, 1};
    }
    case 5: {
        const Real r = 2 * std::sqrt(Real(7)) / Real(21);
        const Real d1 = Real(0.5) * std::sqrt(Real(1) / Real(3) + r), d2 = Real(0.5) * std::sqrt(Real(1) / Real(3) - r);
        return {0, Real(0.5) - d1, Real(0.5) - d2, Real(0.5) + d2, Real(0.5) + d1, 1};
    }
    default: throw Error("PolynomialGeometry: the degree must be 1 to 5, not " + std::to_string(degree));
    }
}

// The reference axis grid of `axis`, as GridMappedGeometry builds it.
template <int Dim>
AxisGrid axis_of(const Topology<Dim>& topo, const typename PolynomialGeometry<Dim>::Options& o, int a)
{
    return AxisGrid::make(static_cast<int>(topo.options().cells[a]), topo.periodic(a), o.layout[a], o.origin[a],
                          o.lengths[a] == 0 ? Real(1) : o.lengths[a]);
}

// Lagrange basis values and derivatives at t for the nodes `tn`.
void lagrange(const std::vector<Real>& tn, Real t, Real* v, Real* dv)
{
    const int n = static_cast<int>(tn.size());
    for (int j = 0; j < n; ++j) {
        Real val = 1, der = 0;
        for (int m = 0; m < n; ++m) {
            if (m == j) continue;
            const Real f = (t - tn[m]) / (tn[j] - tn[m]);
            der = der * f + val / (tn[j] - tn[m]);
            val *= f;
        }
        v[j] = val;
        dv[j] = der;
    }
}

} // namespace

template <int Dim>
std::vector<Real> PolynomialGeometry<Dim>::reference_nodes(const AxisGrid& grid, int degree)
{
    const auto t = local_nodes(degree);
    std::vector<Real> out;
    out.reserve(static_cast<std::size_t>(degree * grid.N + 1));
    for (int e = 0; e < grid.N; ++e) {
        const Real x0 = grid.vertex(e), x1 = grid.vertex(e + 1);
        for (int j = 0; j < degree; ++j) out.push_back(x0 + t[static_cast<std::size_t>(j)] * (x1 - x0));
    }
    out.push_back(grid.vertex(grid.N));
    return out;
}

template <int Dim>
PolynomialGeometry<Dim>::PolynomialGeometry(std::shared_ptr<const Topology<Dim>> topology,
                                            std::span<const Real> nodes, const Options& options)
    : GridMappedGeometry<Dim>(std::move(topology), reference_of<Dim>(options), true, "PolynomialGeometry"),
      degree_(options.degree), nodes_(nodes.begin(), nodes.end()), t_(local_nodes(options.degree))
{
    std::size_t total = 1;
    for (int a = 0; a < Dim; ++a) {
        counts_[a] = degree_ * this->axes_[a].N + 1;
        total *= static_cast<std::size_t>(counts_[a]);
    }
    if (nodes_.size() != total * Dim)
        throw Error("PolynomialGeometry: expected " + std::to_string(total * Dim) + " node coordinates (" +
                    std::to_string(total) + " nodes), got " + std::to_string(nodes_.size()));
    for (Real v : nodes_)
        if (!std::isfinite(v)) throw Error("PolynomialGeometry: node coordinates must be finite");
    // Shift of each periodic axis: last node plane minus first, constant over the plane.
    Real scale = 1;
    for (Real v : nodes_) scale = std::max(scale, std::abs(v));
    for (int a = 0; a < Dim; ++a) {
        if (!this->axes_[a].periodic) continue;
        std::array<Real, Dim> lo, hi;
        lo.fill(std::numeric_limits<Real>::max());
        hi.fill(std::numeric_limits<Real>::lowest());
        std::array<int, 3> n{1, 1, 1};
        for (int b = 0; b < Dim; ++b) n[b] = counts_[b];
        for (int k = 0; k < n[2]; ++k)
            for (int j = 0; j < n[1]; ++j)
                for (int i = 0; i < n[0]; ++i) {
                    const int idx[3] = {i, j, k};
                    if (idx[a] != 0) continue;
                    int last[3] = {i, j, k};
                    last[a] = n[a] - 1;
                    const std::size_t p0 = (static_cast<std::size_t>(k) * n[1] + j) * n[0] + i;
                    const std::size_t p1 = (static_cast<std::size_t>(last[2]) * n[1] + last[1]) * n[0] + last[0];
                    for (int c = 0; c < Dim; ++c) {
                        const Real d = nodes_[p1 * Dim + c] - nodes_[p0 * Dim + c];
                        lo[c] = std::min(lo[c], d);
                        hi[c] = std::max(hi[c], d);
                    }
                }
        std::array<Real, Dim> s{};
        for (int c = 0; c < Dim; ++c) {
            if (hi[c] - lo[c] > 1e-9 * scale)
                throw Error("PolynomialGeometry: on periodic axis " + std::to_string(a) +
                            " the last node plane must be the first one shifted by a constant vector");
            s[c] = Real(0.5) * (lo[c] + hi[c]);
            if (std::abs(s[c]) <= 1e-12 * scale) s[c] = 0;
        }
        this->set_period_shift(a, s);
    }
}

template <int Dim>
std::shared_ptr<const PolynomialGeometry<Dim>>
PolynomialGeometry<Dim>::create(std::shared_ptr<const Topology<Dim>> topology, std::span<const Real> nodes,
                                const Options& options)
{
    if (!topology) throw Error("PolynomialGeometry: null topology");
    local_nodes(options.degree); // checks the degree
    auto g = std::shared_ptr<PolynomialGeometry<Dim>>(new PolynomialGeometry<Dim>(std::move(topology), nodes, options));
    g->validate(false);
    return g;
}

template <int Dim>
std::shared_ptr<const PolynomialGeometry<Dim>>
PolynomialGeometry<Dim>::interpolate(std::shared_ptr<const Topology<Dim>> topology, const MapFunction& map,
                                     const Options& options)
{
    if (!topology) throw Error("PolynomialGeometry: null topology");
    if (!map) throw Error("PolynomialGeometry::interpolate: the map is required");
    std::array<std::vector<Real>, 3> r{std::vector<Real>{0}, std::vector<Real>{0}, std::vector<Real>{0}};
    for (int a = 0; a < Dim; ++a) r[a] = reference_nodes(axis_of<Dim>(*topology, options, a), options.degree);
    std::vector<Real> xi;
    xi.reserve(r[0].size() * r[1].size() * r[2].size() * Dim);
    for (Real z : r[2])
        for (Real y : r[1])
            for (Real x : r[0]) {
                const Real p[3] = {x, y, z};
                for (int a = 0; a < Dim; ++a) xi.push_back(p[a]);
            }
    std::vector<Real> nodes(xi.size());
    map(xi, nodes);
    return create(std::move(topology), nodes, options);
}

template <int Dim>
PolynomialGeometry<Dim>::~PolynomialGeometry() = default;

template <int Dim>
std::vector<Real> PolynomialGeometry<Dim>::reference_nodes(int axis) const
{
    return reference_nodes(this->axes_.at(axis), degree_);
}

template <int Dim>
void PolynomialGeometry<Dim>::eval(const Real* xi, Real* x, Real* J, int depth) const
{
    // Beyond a non-periodic boundary: point reflection through it.
    for (int a = 0; a < Dim; ++a) {
        const AxisGrid& g = this->axes_[a];
        if (g.periodic) continue;
        const Real lo = g.origin, hi = g.origin + g.length, tol = Real(1e-12) * g.h;
        if (xi[a] >= lo - tol && xi[a] <= hi + tol) continue;
        if (depth > 8) throw Error("PolynomialGeometry: point too far outside the domain");
        const Real w = xi[a] < lo ? lo : hi;
        Real xw[3] = {0, 0, 0}, xm[3] = {0, 0, 0};
        for (int b = 0; b < Dim; ++b) xw[b] = xm[b] = xi[b];
        xw[a] = w;
        xm[a] = 2 * w - xi[a];
        Real Xw[3], Xm[3], Jw[9], Jm[9];
        eval(xw, Xw, J ? Jw : nullptr, depth + 1);
        eval(xm, Xm, J ? Jm : nullptr, depth + 1);
        for (int i = 0; i < Dim; ++i) x[i] = 2 * Xw[i] - Xm[i];
        if (J)
            for (int i = 0; i < Dim; ++i)
                for (int b = 0; b < Dim; ++b)
                    J[i * Dim + b] = b == a ? Jm[i * Dim + b] : 2 * Jw[i * Dim + b] - Jm[i * Dim + b];
        return;
    }
    const int p = degree_;
    Real shift[3] = {0, 0, 0};
    int e[3] = {0, 0, 0};
    Real width[3] = {1, 1, 1};
    Real v[3][6] = {{1, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0}}, dv[3][6] = {};
    for (int a = 0; a < Dim; ++a) {
        const AxisGrid& g = this->axes_[a];
        Real s = xi[a];
        if (g.periodic) {
            const Real m = std::floor((s - g.origin) / g.length);
            s -= m * g.length;
            for (int i = 0; i < Dim; ++i) shift[i] += m * this->shifts_[a][i];
        }
        int c = g.cell_of(s);
        c = std::clamp(c, 0, g.N - 1);
        const Real x0 = g.vertex(c), x1 = g.vertex(c + 1);
        e[a] = c;
        width[a] = x1 - x0;
        lagrange(t_, (s - x0) / width[a], v[a], dv[a]);
    }
    for (int i = 0; i < Dim; ++i) x[i] = shift[i];
    if (J) std::fill(J, J + Dim * Dim, Real(0));
    const int n1 = Dim > 1 ? p + 1 : 1, n2 = Dim > 2 ? p + 1 : 1;
    for (int j2 = 0; j2 < n2; ++j2)
        for (int j1 = 0; j1 < n1; ++j1)
            for (int j0 = 0; j0 <= p; ++j0) {
                const int jj[3] = {j0, j1, j2};
                std::size_t id = 0;
                for (int a = Dim - 1; a >= 0; --a) id = id * static_cast<std::size_t>(counts_[a]) + (p * e[a] + jj[a]);
                const Real* X = nodes_.data() + id * Dim;
                Real w = 1;
                for (int a = 0; a < Dim; ++a) w *= v[a][jj[a]];
                for (int i = 0; i < Dim; ++i) x[i] += w * X[i];
                if (!J) continue;
                for (int a = 0; a < Dim; ++a) {
                    Real d = dv[a][jj[a]] / width[a];
                    for (int b = 0; b < Dim; ++b)
                        if (b != a) d *= v[b][jj[b]];
                    for (int i = 0; i < Dim; ++i) J[i * Dim + a] += d * X[i];
                }
            }
}

template <int Dim>
void PolynomialGeometry<Dim>::map(std::span<const Real> xi, std::span<Real> x) const
{
    if (xi.size() % Dim != 0 || x.size() != xi.size())
        throw Error("PolynomialGeometry::map: need n coordinates per point in and out");
    for (std::size_t p = 0; p < xi.size() / Dim; ++p) eval(xi.data() + p * Dim, x.data() + p * Dim, nullptr, 0);
}

template <int Dim>
void PolynomialGeometry<Dim>::jacobian(std::span<const Real> xi, std::span<Real> J) const
{
    const std::size_t P = xi.size() / Dim;
    if (xi.size() % Dim != 0 || J.size() != P * Dim * Dim)
        throw Error("PolynomialGeometry::jacobian: need n coordinates per point and n x n entries per point");
    Real x[3];
    for (std::size_t p = 0; p < P; ++p) eval(xi.data() + p * Dim, x, J.data() + p * Dim * Dim, 0);
}

template <int Dim>
std::shared_ptr<const PolynomialGeometry<Dim>>
VertexGeometry<Dim>::create(std::shared_ptr<const Topology<Dim>> topology, std::span<const Real> vertices,
                            const ReferenceGrid<Dim>& reference)
{
    if (reference.orthogonal && Dim > 1)
        throw TypeError("VertexGeometry: multilinear cells are not orthogonal; only an AnalyticGeometry can be "
                        "declared orthogonal");
    typename PolynomialGeometry<Dim>::Options o;
    o.degree = 1;
    o.lengths = reference.lengths;
    o.origin = reference.origin;
    o.layout = reference.layout;
    o.dual_placement = reference.dual_placement;
    return PolynomialGeometry<Dim>::create(std::move(topology), vertices, o);
}

template class PolynomialGeometry<1>;
template class PolynomialGeometry<2>;
template class PolynomialGeometry<3>;
template struct VertexGeometry<1>;
template struct VertexGeometry<2>;
template struct VertexGeometry<3>;

} // namespace declib::stag
