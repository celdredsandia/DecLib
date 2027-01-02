#include "operators/flux_velocity.hpp"

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/interior_product.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "operators/own_statements.hpp"
#include "stag/moments.hpp"
#include "stag/small_matrix.hpp"

namespace declib::detail {

namespace {

class AveragedVelocity final : public LinearOperator {
public:
    AveragedVelocity(SpacePtr space, const MappedGeometry& map, std::array<stag::AxisGrid, 3> grids)
        : space_(std::move(space)), grids_(std::move(grids))
    {
        const int n = space_->manifold().dimension();
        const unsigned all = (1u << n) - 1u;
        const auto det = [&map, n, all](std::span<const Real> xi) {
            Real J[9];
            stag::grid_jacobian(map, xi, std::span<Real>(J, static_cast<std::size_t>(n * n)));
            return stag::detail::minor_det(J, n, all, all);
        };
        // Averages over the reference faces: a flux of the reference grid over that of the unit velocity.
        const Form unit = flux([](std::span<const Real>) { return Real(1); }, {});
        const auto average = [&](const auto& f, Quadrature q) {
            Form a = flux(f, q);
            DECLIB_PETSC(VecPointwiseDivide(a.global_vec(), a.global_vec(), unit.global_vec()));
            return a;
        };
        const Form centre = average(det, {1}), g = average([&](std::span<const Real> xi) { return 1 / det(xi); }, {3});
        const auto scaled = [&](Form f) {
            DECLIB_PETSC(VecPointwiseMult(f.global_vec(), f.global_vec(), centre.global_vec()));
            return std::make_shared<const Form>(std::move(f));
        };
        for (int t = 0; t < n; ++t) {
            const std::size_t at = static_cast<std::size_t>(t);
            Form cov = average([&](std::span<const Real> xi) { return xi[at] / det(xi); }, {3});
            Form mean = average([&](std::span<const Real> xi) { return xi[at]; }, {3});
            DECLIB_PETSC(VecPointwiseMult(mean.global_vec(), mean.global_vec(), g.global_vec()));
            cov.axpy(-1, mean);
            covariance_[at] = scaled(std::move(cov));
        }
        mean_ = scaled(g.copy());
    }
    const SpacePtr& domain() const noexcept override { return space_; }
    const SpacePtr& range() const noexcept override { return space_; }
    void apply(const Form& x, Form& y) const override { apply_statements(x, y); }
    void apply_transpose(const Form& y, Form& x) const override { apply_statements_transpose(y, x); }
    Mat assemble(MatType type) const override { return assemble_statements(type); }
    bool reads_exterior_values() const noexcept override { return true; }
    bool writes_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return "flux of the averaged velocity"; }

    bool lower(ir::NodeBuilder& b) const override
    {
        ir::Program& p = b.program();
        const int n = space_->manifold().dimension(), x = b.input(0);
        const bool dual = space_->cells().complex == Complex::Dual;
        ir::pass_data(b, x, false, true);
        const int mean = p.add_held_form(mean_, "average of 1 / det J, times det J");
        for (unsigned m = 0; m < (1u << n); ++m) {
            if (!(b.field(b.output()).strata & (1u << m))) continue;
            ir::Ref v = p.multiply(p.read(x, m, 0), p.read(mean, m, 0));
            for (int t = 0; t < n; ++t) {
                const bool bit = ((m >> t) & 1u) != 0, extends = dual != bit;
                if (!extends) continue;
                const stag::AxisGrid& G = grids_[static_cast<std::size_t>(t)];
                const int cov = p.add_held_form(covariance_[static_cast<std::size_t>(t)], "covariance of 1 / det J, times det J");
                ir::Ref slope = p.constant(0);
                for (const auto& [shift, w] : difference(p, G, bit, dual, t)) {
                    ir::Offset o{0, 0, 0};
                    o[static_cast<std::size_t>(t)] = shift;
                    slope = p.add(slope, p.multiply(w, p.guard(p.read(x, m, 0, o), x, m, o)));
                }
                v = p.add(v, p.multiply(p.read(cov, m, 0), slope));
            }
            b.assign(m, 0, v);
        }
        return true;
    }

private:
    template <class F>
    [[nodiscard]] Form flux(const F& f, Quadrature q) const
    {
        const int n = space_->manifold().dimension();
        Form out = space_->zeros();
        stag::reference_geometry(space_->manifold().geometry())
            ->de_rham(components_of([&f, n](std::span<const Real> xi, std::span<Scalar> v) { std::fill_n(v.begin(), n, Scalar(f(xi))); },
                                    FieldKind::NMinusOneForm, space_->type(), n),
                      out, q);
        return out;
    }

    // The weights of the values of the faces at offsets along axis t in the derivative of their averages at the centre
    // of a face, times its extent along t.
    static std::vector<std::pair<int, ir::Ref>> difference(ir::Program& p, const stag::AxisGrid& G, bool centred, bool dual, int t)
    {
        constexpr int points = 3, reach = 2;
        const int count = centred || G.periodic ? G.N : G.N + 1;
        std::vector<Scalar> table(static_cast<std::size_t>(count * (2 * reach + 1)), Scalar(0));
        for (int i = 0; i < count; ++i) {
            const int first = G.periodic ? i - 1 : std::clamp(i - 1, 0, count - points);
            Real lo[points], hi[points], w[points], mlo = 0, mhi = 0;
            for (int q = 0; q < points; ++q) stag::detail::cell_extent(G, first + q, true, dual, false, lo[q], hi[q]);
            stag::detail::cell_extent(G, i, true, dual, false, mlo, mhi);
            const Real c = Real(0.5) * (mlo + mhi);
            if (!stag::detail::moment_weights(points, lo, hi, c, c, 1, w))
                throw Error("LieDerivative: no difference of the faces of a flux along a wall");
            for (int q = 0; q < points; ++q)
                table[static_cast<std::size_t>(i * (2 * reach + 1) + first + q - i + reach)] = w[q] * (mhi - mlo) / (hi[q] - lo[q]);
        }
        std::vector<std::pair<int, ir::Ref>> out;
        if (G.periodic) {
            for (int s : {-1, 1}) out.emplace_back(s, p.constant(table[static_cast<std::size_t>(s + reach)]));
            return out;
        }
        const int id = p.add_table(t, 2 * reach + 1, false, std::move(table), "differences of the faces of a flux");
        for (int s = -reach; s <= reach; ++s) out.emplace_back(s, p.table(id, s + reach));
        return out;
    }

    SpacePtr space_;
    std::array<stag::AxisGrid, 3> grids_;
    std::shared_ptr<const Form> mean_;
    std::array<std::shared_ptr<const Form>, 3> covariance_;
};

class CellAverages final : public LinearOperator {
public:
    CellAverages(SpacePtr space, bool inverse) : space_(std::move(space)), inverse_(inverse) {}
    const SpacePtr& domain() const noexcept override { return space_; }
    const SpacePtr& range() const noexcept override { return space_; }
    void apply(const Form& x, Form& y) const override { apply_statements(x, y); }
    void apply_transpose(const Form& y, Form& x) const override { apply_statements(y, x); }
    Mat assemble(MatType type) const override { return assemble_statements(type); }
    std::string name() const override { return inverse_ ? "values from cell averages" : "cell averages"; }
    bool lower(ir::NodeBuilder& b) const override
    {
        ir::Program& p = b.program();
        const int n = space_->manifold().dimension(), x = b.input(0);
        const Real beside = (inverse_ ? Real(-1) : Real(1)) / 24;
        for (unsigned m = 0; m < (1u << n); ++m) {
            if (!(b.field(b.output()).strata & (1u << m))) continue;
            for (int c = 0; c < space_->type().bundle.rank(); ++c) {
                ir::Ref v = p.constant(0);
                for (int q = 0; q < (n == 1 ? 3 : n == 2 ? 9 : 27); ++q) {
                    const ir::Offset o{q % 3 - 1, n > 1 ? q / 3 % 3 - 1 : 0, n > 2 ? q / 9 - 1 : 0};
                    Real w = 1;
                    for (int a = 0; a < n; ++a) w *= o[static_cast<std::size_t>(a)] ? beside : 1 - 2 * beside;
                    v = p.add(v, p.multiply(p.constant(w), p.read(x, m, c, o)));
                }
                b.assign(m, c, v);
            }
        }
        return true;
    }

private:
    SpacePtr space_;
    bool inverse_;
};

} // namespace

OpPtr cell_averages(const SpacePtr& space, bool inverse) { return std::make_shared<const CellAverages>(space, inverse); }

OpPtr averaged_velocity(const SpacePtr& vector_space, const InteriorScheme& scheme)
{
    const auto* e = dynamic_cast<const ExtrusionScheme*>(&scheme);
    const DiscreteManifold& M = vector_space->manifold();
    const int n = M.dimension();
    if (!e || e->options().velocity_order < 4 || e->options().geometric_carrier || n < 2) return nullptr;
    if (representation_of(vector_space->type(), n) != VectorRepresentation::Flux) return nullptr;
    const auto* map = dynamic_cast<const MappedGeometry*>(&M.geometry());
    const auto grids = stag::reference_axis_grids(M.geometry());
    if (!map || !grids || !stag::reference_geometry(M.geometry())) return nullptr;
    for (int a = 0; a < n; ++a)
        if ((*grids)[static_cast<std::size_t>(a)].N < 3) return nullptr;
    return std::make_shared<const AveragedVelocity>(vector_space, *map, *grids);
}

} // namespace declib::detail
