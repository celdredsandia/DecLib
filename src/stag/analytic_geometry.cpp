#include "declib/stag/analytic_geometry.hpp"

#include <string>
#include <vector>

#include "declib/core/error.hpp"

namespace declib::stag {

namespace {

template <int Dim>
ReferenceGrid<Dim> reference_of(const typename AnalyticGeometry<Dim>::Options& o)
{
    ReferenceGrid<Dim> r;
    r.lengths = o.lengths;
    r.origin = o.origin;
    r.layout = o.layout;
    r.orthogonal = o.orthogonal;
    r.dual_placement = o.dual_placement;
    return r;
}

} // namespace

template <int Dim>
AnalyticGeometry<Dim>::AnalyticGeometry(std::shared_ptr<const Topology<Dim>> topology, const Options& options)
    : GridMappedGeometry<Dim>(std::move(topology), reference_of<Dim>(options), false, "AnalyticGeometry"),
      map_(options.map), jacobian_(options.jacobian), checkpoint_degree_(options.checkpoint_degree)
{
}

template <int Dim>
std::shared_ptr<const AnalyticGeometry<Dim>> AnalyticGeometry<Dim>::create(std::shared_ptr<const Topology<Dim>> topology,
                                                                           const Options& options)
{
    if (!topology) throw Error("AnalyticGeometry: null topology");
    if (!options.map) throw Error("AnalyticGeometry: the map is required");
    if (options.checkpoint_degree < 2 || options.checkpoint_degree > 5)
        throw Error("AnalyticGeometry: the checkpoint degree must be 2 to 5, not " +
                    std::to_string(options.checkpoint_degree));
    auto g = std::shared_ptr<AnalyticGeometry<Dim>>(new AnalyticGeometry<Dim>(std::move(topology), options));
    g->validate(true);
    return g;
}

template <int Dim>
AnalyticGeometry<Dim>::~AnalyticGeometry() = default;

template <int Dim>
bool AnalyticGeometry<Dim>::has_jacobian() const noexcept
{
    return static_cast<bool>(jacobian_);
}

template <int Dim>
void AnalyticGeometry<Dim>::map(std::span<const Real> xi, std::span<Real> x) const
{
    if (xi.size() % Dim != 0 || x.size() != xi.size())
        throw Error("AnalyticGeometry::map: need n coordinates per point in and out");
    map_(xi, x);
}

template <int Dim>
void AnalyticGeometry<Dim>::jacobian(std::span<const Real> xi, std::span<Real> J) const
{
    const std::size_t P = xi.size() / Dim;
    if (xi.size() % Dim != 0 || J.size() != P * Dim * Dim)
        throw Error("AnalyticGeometry::jacobian: need n coordinates per point and n x n entries per point");
    if (jacobian_) {
        jacobian_(xi, J);
        return;
    }
    // Sixth-order central difference: 6 shifted copies of the points per axis, one batch.
    static constexpr int off[6] = {-3, -2, -1, 1, 2, 3};
    static constexpr Real coef[6] = {-1, 9, -45, 45, -9, 1}; // over 60 delta
    std::vector<Real> pts(6 * Dim * P * Dim), vals(6 * Dim * P * Dim);
    std::array<Real, Dim> delta;
    for (int a = 0; a < Dim; ++a) delta[a] = Real(2e-3) * this->ref_.lengths[a];
    for (int a = 0; a < Dim; ++a)
        for (int s = 0; s < 6; ++s) {
            Real* block = pts.data() + (static_cast<std::size_t>(a) * 6 + s) * P * Dim;
            std::copy(xi.begin(), xi.end(), block);
            for (std::size_t p = 0; p < P; ++p) block[p * Dim + a] += off[s] * delta[a];
        }
    map_(pts, vals);
    for (std::size_t p = 0; p < P; ++p)
        for (int a = 0; a < Dim; ++a)
            for (int i = 0; i < Dim; ++i) {
                Real d = 0;
                for (int s = 0; s < 6; ++s) d += coef[s] * vals[((static_cast<std::size_t>(a) * 6 + s) * P + p) * Dim + i];
                J[p * Dim * Dim + i * Dim + a] = d / (60 * delta[a]);
            }
}

template class AnalyticGeometry<1>;
template class AnalyticGeometry<2>;
template class AnalyticGeometry<3>;

} // namespace declib::stag
