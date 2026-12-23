#include "common.hpp"

using namespace declib;

namespace {

// A smooth non-periodic k-form on [0,1]^n with nonzero boundary values.
struct PolyForm {
    int n, k;
    Real f(int I, std::span<const Real> x) const
    {
        Real v = 1;
        for (int a = 0; a < n; ++a) v *= std::exp(0.3 * (I + 1) * x[a]) + 0.5 * x[a];
        return v;
    }
    Real df(int I, int b, std::span<const Real> x) const
    {
        Real v = 1;
        for (int a = 0; a < n; ++a)
            v *= a == b ? 0.3 * (I + 1) * std::exp(0.3 * (I + 1) * x[a]) + 0.5 : std::exp(0.3 * (I + 1) * x[a]) + 0.5 * x[a];
        return v;
    }
    FormFunction value() const
    {
        return [*this](std::span<const Real> x, std::span<Scalar> out) {
            for (int I = 0; I < test::binomial(n, k); ++I) out[I] = f(I, x);
        };
    }
    FormFunction derivative() const
    {
        return [*this](std::span<const Real> x, std::span<Scalar> out) {
            const auto src = test::basis(n, k);
            const auto dst = test::basis(n, k + 1);
            for (std::size_t J = 0; J < dst.size(); ++J) out[J] = 0;
            for (std::size_t I = 0; I < src.size(); ++I)
                for (int b = 0; b < n; ++b) {
                    if ((src[I] >> b) & 1u) continue;
                    const unsigned mask = src[I] | (1u << b);
                    const int sign = (std::popcount(src[I] & ((1u << b) - 1u)) % 2) ? -1 : 1;
                    for (std::size_t J = 0; J < dst.size(); ++J)
                        if (dst[J] == mask) out[J] += sign * df(static_cast<int>(I), b, x);
                }
        };
    }
};

// Orientation of the forms hosted on the dual complex.
Orientation dual_hosted(const GridMapping& m)
{
    return m == GridMapping::straight_on_primal() ? Orientation::Twisted : Orientation::Straight;
}

} // namespace

TEST(NaturalBoundary, StokesHoldsWithBoundaryData)
{
    // d R(w) = R(dw) on every dual cell once the boundary cells carry R(w).
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (int k = 0; k < n; ++k) {
                const auto M = test::make_manifold(n, 5, false, m);
                const auto V = M->space(k, dual_hosted(m));
                const PolyForm w{n, k};
                Form a = test::from_components(V, w.value(), {8});
                const OpPtr d = ExteriorDerivative::create(V);
                const Form want = test::from_components(d->range(), w.derivative(), {8});
                const Real without = test::diff_max((*d)(a), want);
                a.set_boundary_values(BoundaryRegion::all(), w.value(), test::components_kind(*V), {8});
                EXPECT_TRUE(a.has_boundary_values());
                const Real with = test::diff_max((*d)(a), want);
                EXPECT_LT(with, 1e-12) << n << "D k=" << k << " " << test::mapping_name(m);
                EXPECT_GT(without, 1e-3) << n << "D k=" << k << " " << test::mapping_name(m);
            }
}

TEST(NaturalBoundary, StokesHoldsWhereARankOwnsNoCorner)
{
    // A long box: on 4 ranks each has a slice of it, and the middle ones touch no corner of the domain.
    stag::Topology<2>::Options o;
    o.cells = {4, 40};
    o.boundary.fill(stag::Boundary::Ghosted);
    const auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, o);
    for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
        const auto M = DiscreteManifold::create(topo, stag::RectilinearGeometry<2>::create(topo, {}), m);
        for (int k = 0; k < 2; ++k) {
            const auto V = M->space(k, dual_hosted(m));
            const PolyForm w{2, k};
            Form a = test::from_components(V, w.value(), {8});
            a.set_boundary_values(BoundaryRegion::all(), w.value(), test::components_kind(*V), {8});
            const OpPtr d = ExteriorDerivative::create(V);
            const Form want = test::from_components(d->range(), w.derivative(), {8});
            EXPECT_LT(test::diff_max((*d)(a), want), 1e-12) << "k=" << k << " " << test::mapping_name(m);
        }
    }
}

TEST(NaturalBoundary, FacesAreIndependent)
{
    const auto M = test::make_manifold(2, 6, false);
    const auto V = M->space(0, Orientation::Twisted);
    const PolyForm w{2, 0};
    const OpPtr d = ExteriorDerivative::create(V);
    const Form want = test::from_components(d->range(), w.derivative(), {8});
    Form a = test::from_components(V, w.value(), {8});
    for (int ax = 0; ax < 2; ++ax)
        for (Side s : {Side::Low, Side::High}) a.set_boundary_values(BoundaryRegion::face(ax, s), w.value(), {8});
    EXPECT_LT(test::diff_max((*d)(a), want), 1e-12);
    EXPECT_THROW(a.set_boundary_values(BoundaryRegion::face(2, Side::Low), w.value()), TypeError);
    const auto P = test::make_manifold(2, 6, true);
    Form p = P->space(0, Orientation::Twisted)->zeros();
    EXPECT_THROW(p.set_boundary_values(BoundaryRegion::face(0, Side::Low), w.value()), TypeError);
}

TEST(NaturalBoundary, CopyLiftAndClear)
{
    for (int n = 1; n <= 3; ++n) {
        const auto M = test::make_manifold(n, 5, false);
        const auto V = M->space(0, Orientation::Twisted);
        const PolyForm w{n, 0};
        Form a = test::random_form(V);
        a.set_boundary_values(BoundaryRegion::all(), w.value());
        const OpPtr d = ExteriorDerivative::create(V);
        const Form da = (*d)(a);

        // Copies keep the boundary data, ghost exchanges do not lose it.
        const Form b = a.copy();
        a.update_ghosts();
        EXPECT_LT(test::diff_max((*d)(b), da), 1e-14);
        EXPECT_LT(test::diff_max((*d)(a), da), 1e-14);

        // apply(x) = A x + A lift(g).
        Mat A = d->assemble();
        Form y = d->range()->zeros();
        MatMult(A, a.global_vec(), y.global_vec());
        y.axpy(1, (*d)(a.boundary_lift()));
        EXPECT_LT(test::diff_max(y, da), 1e-13);
        MatDestroy(&A);

        // Clearing returns to homogeneous data.
        const Form plain = test::random_form(V);
        Form c = plain.copy();
        c.set_boundary_values(BoundaryRegion::all(), w.value());
        const PetscObjectState s0 = c.state();
        c.clear_boundary_values();
        EXPECT_NE(c.state(), s0);
        EXPECT_FALSE(c.has_boundary_values());
        EXPECT_LT(test::diff_max((*d)(c), (*d)(plain)), 1e-14);
    }
}

TEST(NaturalBoundary, PoissonWithDualDirichletData)
{
    // -lap u = f for a 0-form on the dual complex with u = g on the boundary,
    // solved as A u0 = R(f) - A lift(g).
    auto error = [](int n, PetscInt N) {
        const auto M = test::make_manifold(n, N, false);
        const auto V = M->space(0, Orientation::Twisted);
        auto exact = [n](std::span<const Real> x) {
            Real v = 1;
            for (int a = 0; a < n; ++a) v *= std::cos(test::pi * x[a]) + 2 * x[a];
            return v;
        };
        auto source = [n](std::span<const Real> x) {
            // -lap prod_a g(x_a) = sum_a pi^2 cos(pi x_a) prod_{b != a} g(x_b).
            Real s = 0;
            for (int a = 0; a < n; ++a) {
                Real t = test::pi * test::pi * std::cos(test::pi * x[a]);
                for (int b = 0; b < n; ++b)
                    if (b != a) t *= std::cos(test::pi * x[b]) + 2 * x[b];
                s += t;
            }
            return s;
        };
        const FormFunction g = [exact](std::span<const Real> x, std::span<Scalar> o) { o[0] = exact(x); };
        const OpPtr L = hodge_laplacian(V);
        Form lift = V->zeros();
        lift.set_boundary_values(BoundaryRegion::all(), g);
        // Point values at dual vertices: R of a 0-form evaluates it there.
        Form rhs = test::from_components(V, [source](std::span<const Real> x, std::span<Scalar> o) { o[0] = source(x); });
        rhs.axpy(-1, (*L)(lift));
        Form u = V->zeros();
        inverse(L, {.rtol = 1e-12})->apply(rhs, u);
        const Form want = test::from_components(V, g);
        return test::diff_max(u, want);
    };
    for (int n = 1; n <= 3; ++n) {
        const PetscInt N = n == 3 ? 8 : 16;
        const Real e1 = error(n, N), e2 = error(n, 2 * N);
        const Real rate = std::log2(e1 / e2);
        PetscPrintf(PETSC_COMM_WORLD, "  dual Dirichlet %dD  error %.3e -> %.3e  rate %.2f\n", n, e1, e2, rate);
        EXPECT_GT(rate, 1.8) << n << "D errors " << e1 << " " << e2;
    }
}
