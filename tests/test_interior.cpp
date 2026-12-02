#include "common.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

std::string label(int n, int k, const GridMapping& m, bool flux, const std::string& scheme)
{
    return std::to_string(n) + "D k=" + std::to_string(k) + " " + test::mapping_name(m) +
           (flux ? " flux " : " circulation ") + scheme;
}

SpacePtr vector_space(const std::shared_ptr<const DiscreteManifold>& M, bool flux)
{
    const int n = M->dimension();
    return flux ? M->space(n - 1, Orientation::Twisted) : M->space(1, Orientation::Straight);
}

// Relative max-norm error of i_X alpha against the de Rham map of the exact
// interior product, on the periodic unit cube with N cells per axis.
Real consistency_error(int n, int k, PetscInt N, const GridMapping& m, bool flux, Orientation o,
                       std::shared_ptr<const InteriorScheme> scheme)
{
    const auto M = test::make_manifold(n, N, true, m, 1, PETSC_COMM_WORLD, scheme->stencil_width());
    const auto U = test::smooth_velocity();
    const test::TrigForm w{n, k};
    const auto XS = vector_space(M, flux);
    const auto V = M->space(k, o);
    const Form X = XS->from_function(flux ? test::flux_of(U, n) : test::circulation_of(U, n), {6});
    const Form a = V->from_function(w.value(), {6});
    const auto ip = InteriorProduct::create(XS, V, scheme);
    const Form got = (*ip)(X, a);
    const Form want = ip->range()->from_function(test::interior_of(U, w.value(), n, k), {6});
    return test::diff_max(got, want) / want.norm_max();
}

PetscInt coarse(int n) { return n == 3 ? 12 : 16; }

} // namespace

TEST(InteriorProduct, RepresentationOf)
{
    EXPECT_EQ(representation_of(FormType{2, Orientation::Twisted}, 3), VectorRepresentation::Flux);
    EXPECT_EQ(representation_of(FormType{1, Orientation::Straight}, 3), VectorRepresentation::Circulation);
    EXPECT_EQ(representation_of(FormType{1, Orientation::Twisted}, 2), VectorRepresentation::Flux);
    EXPECT_THROW((void)representation_of(FormType{2, Orientation::Straight}, 3), TypeError);
    EXPECT_THROW((void)representation_of(FormType{1, Orientation::Straight, Bundle::trivial(2)}, 3), TypeError);
}

TEST(InteriorProduct, CenteredConvergesAtSecondOrder)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool flux : {true, false})
                for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 1; k <= n; ++k) {
                        if (n == 3 && o == Orientation::Twisted) continue; // keep the 3D sweep short
                        const auto s = ExtrusionScheme::centered();
                        const Real e1 = consistency_error(n, k, coarse(n), m, flux, o, s);
                        const Real e2 = consistency_error(n, k, 2 * coarse(n), m, flux, o, s);
                        const Real rate = std::log2(e1 / e2);
                        EXPECT_GT(rate, 1.8) << label(n, k, m, flux, s->name()) << " errors " << e1 << " " << e2;
                    }
}

TEST(InteriorProduct, UpwindAndWenoConverge)
{
    struct Case {
        std::shared_ptr<const ExtrusionScheme> s;
        Real min_rate;
    };
    // The velocity is averaged to the target cells, which is second order,
    // so in general the WENO schemes converge at second order too.
    const Case cases[] = {{ExtrusionScheme::upwind(), 0.9}, {ExtrusionScheme::weno(3), 1.8},
                          {ExtrusionScheme::weno(5), 1.8}};
    for (int n = 1; n <= 2; ++n)
        for (const auto& m : mappings)
            for (bool flux : {true, false})
                for (int k = 1; k <= n; ++k)
                    for (const auto& c : cases) {
                        const Real e1 = consistency_error(n, k, 32, m, flux, Orientation::Straight, c.s);
                        const Real e2 = consistency_error(n, k, 64, m, flux, Orientation::Straight, c.s);
                        const Real rate = std::log2(e1 / e2);
                        EXPECT_GT(rate, c.min_rate) << label(n, k, m, flux, c.s->name()) << " errors " << e1 << " "
                                                    << e2;
                    }
}

TEST(InteriorProduct, WenoOrderWithConstantVelocity)
{
    // With a constant velocity the only error is the reconstruction of the
    // density, so each scheme shows its own order: i_X dq for a 0-form q in 1D.
    auto error = [](PetscInt N, const std::shared_ptr<const ExtrusionScheme>& s) {
        const auto M = test::make_manifold(1, N, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
        const auto XS = M->space(0, Orientation::Twisted);
        const auto V1 = M->space(1, Orientation::Straight);
        const Form X = XS->from_function([](std::span<const Real>, std::span<Scalar> o) { o[0] = 0.7; });
        const Form a = V1->from_function(
            [](std::span<const Real> x, std::span<Scalar> o) { o[0] = 2 * test::pi * std::cos(2 * test::pi * x[0]); },
            {10});
        const auto ip = InteriorProduct::create(XS, V1, s);
        const Form got = (*ip)(X, a);
        const Form want = ip->range()->from_function(
            [](std::span<const Real> x, std::span<Scalar> o) { o[0] = 0.7 * 2 * test::pi * std::cos(2 * test::pi * x[0]); });
        return test::diff_max(got, want);
    };
    struct Case {
        std::shared_ptr<const ExtrusionScheme> s;
        Real min_rate;
    };
    const Case cases[] = {{ExtrusionScheme::centered(), 1.9},
                          {ExtrusionScheme::upwind(), 0.9},
                          {ExtrusionScheme::weno(3), 1.9},
                          {ExtrusionScheme::weno(5), 4.0}};
    for (const auto& c : cases) {
        const Real e1 = error(64, c.s), e2 = error(128, c.s);
        const Real rate = std::log2(e1 / e2);
        PetscPrintf(PETSC_COMM_WORLD, "  i_X constant u  %-20s error %.3e -> %.3e  rate %.2f\n", c.s->name().c_str(),
                    e1, e2, rate);
        EXPECT_GT(rate, c.min_rate) << c.s->name() << " errors " << e1 << " " << e2;
    }
}

TEST(InteriorProduct, FixedArgumentsAgreeWithApply)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false})
                for (bool flux : {true, false}) {
                    const auto M = test::make_manifold(n, 5, periodic, m);
                    const auto XS = vector_space(M, flux);
                    for (int k = 1; k <= n; ++k) {
                        const auto V = M->space(k, Orientation::Straight);
                        const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::centered());
                        const Form X = test::random_form(XS);
                        const Form a = test::random_form(V);
                        const Form c = (*ip)(X, a);
                        const std::string what = label(n, k, m, flux, "centered") + (periodic ? " periodic" : " bounded");

                        Form y = ip->range()->zeros();
                        Mat A = ip->fix_left(X)->assemble();
                        MatMult(A, a.global_vec(), y.global_vec());
                        EXPECT_LT(test::diff_max(y, c), 1e-12) << what;
                        MatDestroy(&A);

                        Mat B = ip->fix_right(a)->assemble();
                        MatMult(B, X.global_vec(), y.global_vec());
                        EXPECT_LT(test::diff_max(y, c), 1e-12) << what;
                        MatDestroy(&B);

                        const Form y2 = (*ip->fix_right(a))(X);
                        EXPECT_LT(test::diff_max(y2, c), 1e-12) << what;
                    }
                }
}

TEST(InteriorProduct, AdjointIsExact)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                const auto XS = vector_space(M, true);
                const Form X = test::random_form(XS);
                for (int k = 1; k <= n; ++k)
                    for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                        const auto V = M->space(k, o);
                        const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::centered());
                        const auto adj = ip->adjoint();
                        const Form a = test::random_form(V);
                        const Form b = test::random_form(ip->range()->dual_space());
                        const Form ia = (*ip)(X, a);
                        const Form ib = (*adj)(X, b);
                        const Scalar lhs = (*Pairing::create(ip->range()))(ia, b);
                        const Scalar rhs = (*Pairing::create(V))(a, ib);
                        EXPECT_NEAR(lhs, rhs, 1e-12 * (std::abs(lhs) + 1))
                            << n << "D k=" << k << " " << test::mapping_name(m);
                    }
            }
}

TEST(InteriorProduct, CachedMatrixFollowsTheFrozenForm)
{
    const auto M = test::make_manifold(2, 6, true);
    const auto XS = vector_space(M, true);
    const auto V = M->space(1, Orientation::Straight);
    const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::centered());
    Form X = test::random_form(XS);
    const OpPtr adj = ip->fix_left(X)->pairing_adjoint();
    const Form b = test::random_form(ip->range()->dual_space());
    const Form r1 = (*adj)(b);
    X.scale(2);
    Form r2 = (*adj)(b);
    r2.scale(0.5);
    EXPECT_LT(test::diff_max(r1, r2), 1e-12);
}

TEST(InteriorProduct, WenoLinearizationReproducesApply)
{
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, 12, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
            const auto XS = vector_space(M, true);
            for (int k = 1; k <= n; ++k) {
                const auto V = M->space(k, Orientation::Straight);
                const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5));
                const Form X = test::random_form(XS);
                const Form a = test::random_form(V);
                const Form c = (*ip)(X, a);
                const OpPtr L = ip->linearization(X, a);
                EXPECT_LT(test::diff_max((*L)(a), c), 1e-12) << n << "D k=" << k;
                // The linearization is linear, and its pairing adjoint is exact.
                const Form b = test::random_form(ip->range()->dual_space());
                const Scalar lhs = (*Pairing::create(ip->range()))((*L)(a), b);
                const Scalar rhs = (*Pairing::create(V))(a, (*L->pairing_adjoint())(b));
                EXPECT_NEAR(lhs, rhs, 1e-11 * (std::abs(lhs) + 1));
                EXPECT_THROW((void)ip->fix_left(X), TypeError);
                EXPECT_THROW((void)ip->adjoint(), TypeError);
            }
        }
}

TEST(InteriorProduct, Validation)
{
    const auto M = test::make_manifold(2, 6, true);
    const auto XS = vector_space(M, true);
    EXPECT_THROW((void)InteriorProduct::create(XS, M->space(0, Orientation::Straight), ExtrusionScheme::centered()),
                 TypeError);
    // WENO5 needs a halo of three cells.
    EXPECT_THROW((void)InteriorProduct::create(XS, M->space(1, Orientation::Straight), ExtrusionScheme::weno(5)),
                 TypeError);
    EXPECT_THROW((void)ExtrusionScheme::weno(4), Error);
    EXPECT_EQ(ExtrusionScheme::weno(3)->name(), "extrusion-weno3");
}

TEST(LieDerivative, CommutesWithD)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                const auto XS = vector_space(M, false);
                const Form X = test::random_form(XS);
                for (int k = 0; k < n; ++k) {
                    const auto V = M->space(k, Orientation::Straight);
                    const OpPtr d = ExteriorDerivative::create(V);
                    const OpPtr L0 = lie_derivative(X, V, ExtrusionScheme::centered());
                    const OpPtr L1 = lie_derivative(X, d->range(), ExtrusionScheme::centered());
                    const Form a = test::random_form(V);
                    const Form lhs = (*d)((*L0)(a));
                    const Form rhs = (*L1)((*d)(a));
                    EXPECT_LT(test::diff_max(lhs, rhs), 1e-11 * (1 + lhs.norm_max()))
                        << n << "D k=" << k << " " << test::mapping_name(m);
                }
            }
}

TEST(LieDerivative, ZeroFormsAreDirectionalDerivatives)
{
    auto error = [](PetscInt N) {
        const auto M = test::make_manifold(2, N, true);
        const auto U = test::smooth_velocity();
        const auto XS = vector_space(M, true);
        const Form X = XS->from_function(test::flux_of(U, 2), {6});
        const auto V = M->space(0, Orientation::Straight);
        const test::TrigForm w{2, 0};
        const Form q = V->from_function(w.value());
        const Form got = (*lie_derivative(X, V, ExtrusionScheme::centered()))(q);
        const Form want = V->from_function(test::interior_of(U, w.derivative(), 2, 1));
        return test::diff_max(got, want) / want.norm_max();
    };
    const Real e1 = error(16), e2 = error(32);
    EXPECT_GT(std::log2(e1 / e2), 1.8) << "errors " << e1 << " " << e2;
}
