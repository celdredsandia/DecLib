// DensityWeightedVelocity as a node of an expression graph, X = F / rho_bar of (F, rho): its values are those of
// apply(), and its first and second derivatives in both arguments are exact (Taylor, adjoint and
// second-derivative checks), for the face densities of order 2 and 4, on periodic and bounded grids of every axis
// layout (the irregular ones take the positional weights), with and without exterior values. Densities whose face
// averages the windows reproduce give X in closed form, inside the domain and beyond its boundary.
#include <cmath>
#include <string>
#include <vector>

#include "common.hpp"
#include "declib/stag/detail/layout.hpp"
#include "ir/evaluate.hpp"
#include "ir/lower.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

using Q = DerivativeQuality;

void density_fn(std::span<const Real> x, std::span<Scalar> o)
{
    Real r = 1.5;
    for (std::size_t a = 0; a < x.size(); ++a) r += 0.4 * std::cos(2 * test::pi * x[a] + 0.3 * Real(a + 1));
    o[0] = r;
}

void flux_fn(std::span<const Real> x, Real* v)
{
    for (std::size_t a = 0; a < x.size(); ++a) v[a] = 1 + 0.5 * std::sin(2 * test::pi * (x[0] + 0.2 * Real(a)));
}

// A density away from zero and a flux, smooth plus a little noise.
std::pair<Form, Form> point(const SpacePtr& FS, const SpacePtr& RS, bool ext)
{
    const int n = RS->manifold().dimension();
    Form rho = RS->from_function(density_fn, {4});
    Form F = FS->from_function(test::flux_of(flux_fn, n), FieldKind::NMinusOneForm, {4});
    // Noise relative to each value: cut cells and corner cells hold small integrals.
    for (Form* f : {&rho, &F}) {
        Form r = test::random_form(f->space_ptr());
        VecScale(r.global_vec(), 0.02);
        VecShift(r.global_vec(), 1);
        VecPointwiseMult(f->global_vec(), f->global_vec(), r.global_vec());
    }
    if (ext) {
        rho.set_exterior_values(density_fn, {4});
        F.set_exterior_values(test::flux_of(flux_fn, n), FieldKind::NMinusOneForm, {4});
    }
    return {std::move(F), std::move(rho)};
}

} // namespace

TEST(DensityVelocityNode, ValuesAndExactDerivatives)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& mapping : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (const auto& [periodic, layout] : test::grid_kinds)
                for (int order : {2, 4})
                    for (bool ext : {false, true}) {
                        if (periodic && ext) continue;
                        const auto M = test::make_manifold(n, n == 1 ? 12 : n == 3 ? 6 : 8, periodic, mapping, 1,
                                                           PETSC_COMM_WORLD, 3, layout);
                        const auto FS = M->space(n - 1, Orientation::Twisted);
                        const auto RS = M->space(n, Orientation::Twisted);
                        // The fourth order on open grids needs a density on whole cells.
                        if (!periodic && RS->cells().complex != Complex::Primal && order == 4) continue;
                        const std::string what = std::to_string(n) + "D " + test::mapping_name(mapping) + " " +
                                                 (periodic ? "periodic" : "bounded " + test::layout_label(layout)) +
                                                 " order " + std::to_string(order) +
                                                 (ext ? " with exterior values" : "");
                        SCOPED_TRACE(what);
                        const auto w = DensityWeightedVelocity::create(FS, RS, order);
                        const Expr F = Expr::argument(FS, "F"), rho = Expr::argument(RS, "rho");
                        const auto G = ComposedOperator::create({(*w)(F, rho)}, {F, rho}, "F / rho_bar");
                        EXPECT_EQ(G->derivative_quality(1), Q::Exact);
                        EXPECT_EQ(G->derivative_quality(2), Q::Exact);
                        auto [F0, r0] = point(FS, RS, ext);
                        MultiForm x(G->domains()), v(G->domains()), u(G->domains()), wt(G->ranges());
                        x[0] = F0.copy();
                        x[1] = r0.copy();
                        MultiForm y(G->ranges());
                        G->apply(x, y);
                        const Form want = (*w)(F0, r0);
                        EXPECT_LT(test::diff_max(y[0], want), 1e-13 * want.norm_max()) << "value";
                        EXPECT_EQ(y[0].has_exterior_values(), want.has_exterior_values());
                        // Directions on the scale of each value of the point.
                        for (int j = 0; j < 2; ++j) {
                            const std::size_t J = static_cast<std::size_t>(j);
                            v[J] = test::random_form(G->domain(j));
                            u[J] = test::random_form(G->domain(j));
                            VecPointwiseMult(v[J].global_vec(), v[J].global_vec(), x[J].global_vec());
                            VecPointwiseMult(u[J].global_vec(), u[J].global_vec(), x[J].global_vec());
                        }
                        wt[0] = test::random_form(G->range(0));
                        // The derivative in rho agrees with jacobian().
                        MultiForm dr(G->domains()), out(G->ranges());
                        dr[0] = FS->zeros();
                        dr[1] = v[1].copy();
                        G->apply_jacobian(x, dr, out);
                        EXPECT_LT(test::diff_max(out[0], (*w->jacobian(F0, r0))(v[1])),
                                  1e-12 * std::max<Real>(1, out[0].norm_max()))
                            << "jacobian()";
                        // Taylor: quadratic remainders in both arguments at once.
                        MultiForm g0(G->ranges()), dv(G->ranges());
                        G->apply_jacobian(x, v, dv);
                        std::vector<Real> r;
                        for (int i = 0; i < 6; ++i) {
                            const Real h = 1e-3 * std::ldexp(1.0, -i);
                            MultiForm p = x.copy();
                            p.axpy(h, v);
                            MultiForm g(G->ranges());
                            G->apply(p, g);
                            g.axpy(-1, y);
                            g.axpy(-h, dv);
                            r.push_back(g.norm_max());
                        }
                        test::detail::expect_quadratic(r, 1e-11 * std::max<Real>(1, y.norm_max()), "Taylor");
                        EXPECT_LT(check_adjoint(*G, x, v, wt), 1e-12) << "adjoint";
                        const auto c = check_second_derivative(*G, x, v, u, wt, 1e-3, 6);
                        test::detail::expect_quadratic(c.remainders, 1e-10, "second derivative");
                        EXPECT_LT(c.symmetry, 1e-11) << "second-derivative symmetry";
                    }
}

TEST(DensityVelocityNode, ExactForPolynomialDensities)
{
    // A density that is a polynomial along one axis a, of the degree that the face averages are exact for, and
    // a flux of unit density along a: X = 1 / rho on the faces normal to a, zero on the others, inside
    // the domain and in the first layer beyond the boundary; and the compiled statements give what the host
    // evaluator does.
    for (int n = 1; n <= 3; ++n)
        for (int order : {2, 4})
            for (int a = 0; a < n; ++a) {
                const auto poly = [&](Real x) {
                    return order == 2 ? 1 + 0.5 * x : 1 + 0.5 * x - 0.3 * x * x + 0.2 * x * x * x;
                };
                const auto rho_fn = [&](std::span<const Real> x, std::span<Scalar> o) {
                    o[0] = poly(x[static_cast<std::size_t>(a)]);
                };
                const auto along = [&](bool divided) {
                    return test::vector_of([&, divided](std::span<const Real> x, Real* v) {
                        for (int c = 0; c < n; ++c)
                            v[c] = c != a ? 0 : divided ? 1 / poly(x[static_cast<std::size_t>(a)]) : 1;
                    }, n);
                };
                const int N = n == 1 ? 12 : n == 3 ? 6 : 8;
                const auto M = test::make_manifold(n, N, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
                const auto FS = M->space(n - 1, Orientation::Twisted);
                const auto RS = M->space(n, Orientation::Twisted);
                Form rho = RS->from_function(rho_fn, {4});
                rho.set_exterior_values(rho_fn, {4});
                Form F = FS->from_function(along(false), FieldKind::NMinusOneForm, {4});
                F.set_exterior_values(along(false), FieldKind::NMinusOneForm, {4});
                Form want = FS->from_function(along(true), FieldKind::NMinusOneForm, {4});
                want.set_exterior_values(along(true), FieldKind::NMinusOneForm, {4});
                const auto w = DensityWeightedVelocity::create(FS, RS, order);
                const Form X = (*w)(F, rho);
                SCOPED_TRACE(std::to_string(n) + "D order " + std::to_string(order) + " axis " + std::to_string(a));
                EXPECT_LT(test::diff_max(X, want), 1e-13);
                ASSERT_TRUE(X.has_exterior_values());

                const Expr Fe = Expr::argument(FS, "F"), re = Expr::argument(RS, "rho");
                const auto G = ComposedOperator::create({(*w)(Fe, re)}, {Fe, re}, "F / rho_bar");
                Form Y = FS->zeros();
                ir::evaluate(ir::lower(*G), {&F, &rho}, {&Y});
                EXPECT_LT(test::diff_max(Y, X), 1e-14);
                ASSERT_TRUE(Y.has_exterior_values());

                const auto l = stag::detail::local_layout(FS->dm());
                const int slot = stag::detail::slots_of(FS->dm(), n)
                                     .s[stag::detail::stratum_index(((1u << n) - 1) & ~(1u << a), n)][0];
                const PetscScalar *got, *ref, *host;
                VecGetArrayRead(X.exterior_vec(), &got);
                VecGetArrayRead(want.exterior_vec(), &ref);
                VecGetArrayRead(Y.exterior_vec(), &host);
                Real err = 0, diff = 0, size = 0;
                for (int k = l.g0[2]; k < l.g0[2] + l.gn[2]; ++k)
                    for (int j = l.g0[1]; j < l.g0[1] + l.gn[1]; ++j)
                        for (int i = l.g0[0]; i < l.g0[0] + l.gn[0]; ++i) {
                            const int at[3] = {i, j, k};
                            bool outside = at[a] < 0 || at[a] > N;
                            for (int c = 0; c < n; ++c) outside = outside || (c != a && (at[c] < 0 || at[c] >= N));
                            if (!outside || at[a] < -1 || at[a] > N + 1) continue;
                            const int q = l.index(i, j, k, slot);
                            err = std::max(err, std::abs(got[q] - ref[q]));
                            diff = std::max(diff, std::abs(got[q] - host[q]));
                            size = std::max(size, std::abs(got[q]));
                        }
                VecRestoreArrayRead(X.exterior_vec(), &got);
                VecRestoreArrayRead(want.exterior_vec(), &ref);
                VecRestoreArrayRead(Y.exterior_vec(), &host);
                EXPECT_LT(err, 1e-13) << "exterior values";
                EXPECT_LT(diff, 1e-14) << "exterior values of the host evaluator";
                MPI_Allreduce(MPI_IN_PLACE, &size, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
                EXPECT_GT(size, 0);
            }
}

TEST(DensityVelocityNode, Validation)
{
    const auto M = test::make_manifold(2, 6, true);
    const auto FS = M->space(1, Orientation::Twisted);
    const auto RS = M->space(2, Orientation::Twisted);
    const auto w = DensityWeightedVelocity::create(FS, RS);
    const Expr F = Expr::argument(FS, "F"), rho = Expr::argument(RS, "rho");
    EXPECT_THROW((void)(*w)(rho, rho), TypeError);
    EXPECT_THROW((void)(*w)(F, F), TypeError);
    EXPECT_NO_THROW((void)(*w)(F, rho));
}

