#include "common.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

using Rep = VectorRepresentation;
const Rep reps[] = {Rep::Flux, Rep::Vector};

const char* rep_name(Rep r) { return r == Rep::Flux ? " flux " : " vector "; }

std::string label(int n, int k, const GridMapping& m, Rep r, const std::string& scheme)
{
    return std::to_string(n) + "D k=" + std::to_string(k) + " " + test::mapping_name(m) + rep_name(r) + scheme;
}

// The space holding X: a flux is a twisted (n-1)-form, a vector a straight
// tangent-valued 0-form.
SpacePtr vector_space(const std::shared_ptr<const DiscreteManifold>& M, Rep r)
{
    const int n = M->dimension();
    return r == Rep::Flux ? M->space(n - 1, Orientation::Twisted)
                          : M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
}

// The de Rham map of the velocity U in the space XS.
Form velocity(const SpacePtr& XS, const test::VectorField& U, Rep r)
{
    const int n = XS->manifold().dimension();
    return XS->from_vector_field(test::vector_of(U, n), r == Rep::Flux ? FieldKind::NMinusOneForm : FieldKind::Components,
                                 {6});
}

// Relative max-norm error of i_X alpha against the de Rham map of the exact
// interior product, on the periodic unit cube with N cells per axis.
Real consistency_error(int n, int k, PetscInt N, const GridMapping& m, Rep rep, Orientation o,
                       std::shared_ptr<const InteriorScheme> scheme)
{
    const auto M = test::make_manifold(n, N, true, m, 1, PETSC_COMM_WORLD, scheme->stencil_width());
    const auto U = test::smooth_velocity();
    const test::TrigForm w{n, k};
    const auto XS = vector_space(M, rep);
    const auto V = M->space(k, o);
    const Form X = velocity(XS, U, rep);
    const Form a = test::from_components(V, w.value(), {6});
    const auto ip = InteriorProduct::create(XS, V, scheme);
    EXPECT_EQ(ip->representation(), rep);
    const Form got = (*ip)(X, a);
    const Form want = test::from_components(ip->range(), test::interior_of(U, w.value(), n, k), {6});
    return test::diff_max(got, want) / want.norm_max();
}

PetscInt coarse(int n) { return n == 3 ? 12 : 16; }

} // namespace

TEST(InteriorProduct, RepresentationOf)
{
    using O = Orientation;
    EXPECT_EQ(representation_of(FormType{2, O::Twisted}, 3), VectorRepresentation::Flux);
    EXPECT_EQ(representation_of(FormType{1, O::Twisted}, 2), VectorRepresentation::Flux);
    EXPECT_EQ(representation_of(FormType{0, O::Twisted}, 1), VectorRepresentation::Flux);
    EXPECT_EQ(representation_of(FormType{0, O::Straight, Bundle::tangent(3)}, 3), VectorRepresentation::Vector);
    EXPECT_EQ(representation_of(FormType{0, O::Straight, Bundle::trivial(2)}, 2), VectorRepresentation::Vector);
    // Only twisted (n-1)-forms and straight vector 0-forms advect.
    EXPECT_THROW((void)representation_of(FormType{2, O::Straight}, 3), TypeError);         // straight flux
    EXPECT_THROW((void)representation_of(FormType{1, O::Straight}, 2), TypeError);         // straight 2D 1-form
    EXPECT_THROW((void)representation_of(FormType{1, O::Straight}, 3), TypeError);         // circulation
    EXPECT_THROW((void)representation_of(FormType{1, O::Twisted}, 3), TypeError);
    EXPECT_THROW((void)representation_of(FormType{0, O::Twisted, Bundle::tangent(2)}, 2), TypeError);
    EXPECT_THROW((void)representation_of(FormType{0, O::Straight, Bundle::tangent(2)}, 3), TypeError);
    EXPECT_THROW((void)representation_of(FormType{2, O::Twisted, Bundle::trivial(2)}, 3), TypeError);

    const auto M = test::make_manifold(2, 6, true);
    const auto V = M->space(2, O::Straight);
    const auto s = ExtrusionScheme::centered();
    EXPECT_THROW((void)InteriorProduct::create(M->space(1, O::Straight), V, s), TypeError);
    EXPECT_THROW((void)InteriorProduct::create(M->space(FormType{0, O::Twisted, Bundle::tangent(2)}), V, s), TypeError);
    EXPECT_EQ(InteriorProduct::create(M->space(1, O::Twisted), V, s)->representation(), Rep::Flux);
}

TEST(InteriorProduct, CenteredConvergesAtSecondOrder)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (Rep rep : reps)
                for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 1; k <= n; ++k) {
                        if (n == 3 && o == Orientation::Twisted) continue; // keep the 3D sweep short
                        const auto s = ExtrusionScheme::centered();
                        const Real e1 = consistency_error(n, k, coarse(n), m, rep, o, s);
                        const Real e2 = consistency_error(n, k, 2 * coarse(n), m, rep, o, s);
                        const Real rate = std::log2(e1 / e2);
                        EXPECT_GT(rate, 1.8) << label(n, k, m, rep, s->name()) << " errors " << e1 << " " << e2;
                    }
}

TEST(InteriorProduct, UpwindAndWenoConverge)
{
    struct Case {
        std::shared_ptr<const ExtrusionScheme> s;
        Real min_rate;
    };
    // With second-order velocity interpolation the WENO schemes converge
    // at second order in general.
    const Case cases[] = {{ExtrusionScheme::upwind(), 0.9}, {ExtrusionScheme::weno(3), 1.8},
                          {ExtrusionScheme::weno(5), 1.8}};
    for (int n = 1; n <= 2; ++n)
        for (const auto& m : mappings)
            for (Rep rep : reps)
                for (int k = 1; k <= n; ++k)
                    for (const auto& c : cases) {
                        const Real e1 = consistency_error(n, k, 32, m, rep, Orientation::Straight, c.s);
                        const Real e2 = consistency_error(n, k, 64, m, rep, Orientation::Straight, c.s);
                        const Real rate = std::log2(e1 / e2);
                        EXPECT_GT(rate, c.min_rate) << label(n, k, m, rep, c.s->name()) << " errors " << e1 << " "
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
                          {ExtrusionScheme::weno(3), 2.8},
                          {ExtrusionScheme::weno(5), 4.8}};
    for (const auto& c : cases) {
        const Real e1 = error(64, c.s), e2 = error(128, c.s);
        const Real rate = std::log2(e1 / e2);
        PetscPrintf(PETSC_COMM_WORLD, "  i_X constant u  %-20s error %.3e -> %.3e  rate %.2f\n", c.s->name().c_str(),
                    e1, e2, rate);
        EXPECT_GT(rate, c.min_rate) << c.s->name() << " errors " << e1 << " " << e2;
    }
}

TEST(InteriorProduct, WenoHandlesDensitiesConstantAlongADirection)
{
    // A density that does not change along b makes the WENO epsilon's scale
    // zero there; the weights must stay finite and reproduce the constant.
    const auto constant = [](std::span<const Real>, std::span<Scalar> o) { o[0] = 1.5, o[1] = -0.5; };
    for (const auto& m : mappings)
        for (const auto& [periodic, layout] : test::grid_kinds)
            for (int order : {3, 5}) {
                const auto s = ExtrusionScheme::weno(order);
                const auto M = test::make_manifold(2, 8, periodic, m, 1, PETSC_COMM_WORLD, s->stencil_width(), layout);
                const auto XS = vector_space(M, Rep::Flux);
                const auto V = M->space(1, Orientation::Twisted);
                const Form X = XS->from_function(constant, FieldKind::NMinusOneForm);
                const Form a = V->from_function(constant, FieldKind::NMinusOneForm);
                const Form got = (*InteriorProduct::create(XS, V, s))(X, a);
                const Form want = (*InteriorProduct::create(XS, V, ExtrusionScheme::upwind()))(X, a);
                EXPECT_TRUE(std::isfinite(got.norm2())) << s->name() << " periodic=" << periodic;
                EXPECT_LT(test::diff_max(got, want), 1e-12) << s->name() << " periodic=" << periodic;
            }
}

TEST(InteriorProduct, HighOrderVelocityReachesTheReconstructionOrder)
{
    // With velocity interpolation of order 6 (and the fourth-order product
    // average for k >= 2), the WENO schemes show their own order for a
    // smooth, non-constant velocity, for every representation.
    struct Case {
        int n;
        PetscInt N;
        Reconstruction r;
        Real min_rate;
    };
    const Case cases[] = {{1, 64, Reconstruction::WENO3, 2.7},
                          {1, 64, Reconstruction::WENO5, 4.7},
                          {2, 32, Reconstruction::WENO5, 4.5},
                          {2, 32, Reconstruction::WENO3, 2.65}};
    for (const auto& c : cases)
        for (const auto& m : mappings)
            for (Rep rep : reps)
                for (int k = 1; k <= c.n; ++k) {
                    const auto s = ExtrusionScheme::create({.reconstruction = c.r, .velocity_order = 6});
                    const Real e1 = consistency_error(c.n, k, c.N, m, rep, Orientation::Straight, s);
                    const Real e2 = consistency_error(c.n, k, 2 * c.N, m, rep, Orientation::Straight, s);
                    const Real rate = std::log2(e1 / e2);
                    EXPECT_GT(rate, c.min_rate) << label(c.n, k, m, rep, s->name()) << " errors " << e1 << " " << e2;
                }
}

TEST(InteriorProduct, VelocityOrderLiftsCenteredLieDerivative)
{
    // The centered reconstruction is second order whatever the velocity
    // order; a higher velocity order must not break that, nor the exact
    // adjoint (checked below), in 3D as well.
    for (int vo : {4, 6}) {
        const auto s = ExtrusionScheme::centered(vo);
        for (Rep rep : reps)
            for (int k = 1; k <= 3; ++k) {
                const Real e1 = consistency_error(3, k, 12, mappings[1], rep, Orientation::Straight, s);
                const Real e2 = consistency_error(3, k, 24, mappings[1], rep, Orientation::Straight, s);
                EXPECT_GT(std::log2(e1 / e2), 1.8) << label(3, k, mappings[1], rep, s->name());
            }
    }
}

TEST(InteriorProduct, FixedArgumentsAgreeWithApply)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds)
                for (Rep rep : reps)
                    for (int vo : {2, 4}) {
                        // At least 3 cells per rank on 4 ranks.
                        const auto M =
                            test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 3, layout);
                        const auto XS = vector_space(M, rep);
                        for (int k = 1; k <= n; ++k) {
                            const auto V = M->space(k, Orientation::Straight);
                            const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::centered(vo));
                            const Form X = test::random_form(XS);
                            const Form a = test::random_form(V);
                            const Form c = (*ip)(X, a);
                            const std::string what =
                                label(n, k, m, rep, ip->scheme().name()) + (periodic ? " periodic" : " bounded");

                            Form y = ip->range()->zeros();
                            Mat A = ip->fix_left(X)->assemble();
                            MatMult(A, a.global_vec(), y.global_vec());
                            EXPECT_LT(test::diff_max(y, c), 1e-12 * (1 + c.norm_max())) << what;
                            MatDestroy(&A);

                            Mat B = ip->fix_right(a)->assemble();
                            MatMult(B, X.global_vec(), y.global_vec());
                            EXPECT_LT(test::diff_max(y, c), 1e-12 * (1 + c.norm_max())) << what;
                            MatDestroy(&B);

                            const Form y2 = (*ip->fix_right(a))(X);
                            EXPECT_LT(test::diff_max(y2, c), 1e-12 * (1 + c.norm_max())) << what;
                        }
                }
}

TEST(InteriorProduct, AdjointIsExact)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                // At least 3 cells per rank on 4 ranks.
                const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 3, layout);
                for (Rep rep : {Rep::Flux, Rep::Vector})
                    for (int k = 1; k <= n; ++k)
                        for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                            const auto XS = vector_space(M, rep);
                            const Form X = test::random_form(XS);
                            const auto V = M->space(k, o);
                            const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::centered(4));
                            const auto adj = ip->adjoint();
                            const Form a = test::random_form(V);
                            const Form b = test::random_form(ip->range()->dual_space());
                            const Form ia = (*ip)(X, a);
                            const Form ib = (*adj)(X, b);
                            const Scalar lhs = (*TopologicalPairing::create(ip->range()))(ia, b);
                            const Scalar rhs = (*TopologicalPairing::create(V))(a, ib);
                            EXPECT_NEAR(lhs, rhs, 1e-12 * (std::abs(lhs) + 1))
                                << n << "D k=" << k << " " << test::mapping_name(m);
                        }
            }
}

TEST(InteriorProduct, CachedMatrixFollowsTheFrozenForm)
{
    const auto M = test::make_manifold(2, 6, true);
    const auto XS = vector_space(M, Rep::Flux);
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
        for (const auto& [periodic, layout] : test::grid_kinds) {
            const auto M =
                test::make_manifold(n, 12, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3, layout);
            const auto XS = vector_space(M, Rep::Flux);
            for (int vo : {2, 4})
            for (int k = 1; k <= n; ++k) {
                const auto V = M->space(k, Orientation::Straight);
                const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5, 1, vo));
                const Form X = test::random_form(XS);
                const Form a = test::random_form(V);
                const Form c = (*ip)(X, a);
                const OpPtr L = ip->linearization(X, a);
                EXPECT_LT(test::diff_max((*L)(a), c), 1e-12 * (1 + c.norm_max())) << n << "D k=" << k;
                // The linearization is linear, and its pairing adjoint is exact.
                const Form b = test::random_form(ip->range()->dual_space());
                const Scalar lhs = (*TopologicalPairing::create(ip->range()))((*L)(a), b);
                const Scalar rhs = (*TopologicalPairing::create(V))(a, (*L->pairing_adjoint())(b));
                EXPECT_NEAR(lhs, rhs, 1e-11 * (std::abs(lhs) + 1));
                EXPECT_THROW((void)ip->fix_left(X), TypeError); // WENO is not linear in the form
                EXPECT_THROW((void)ip->adjoint(), TypeError);
            }
        }
}

TEST(InteriorProduct, Validation)
{
    const auto M = test::make_manifold(2, 6, true);
    const auto XS = vector_space(M, Rep::Flux);
    EXPECT_THROW((void)InteriorProduct::create(XS, M->space(0, Orientation::Straight), ExtrusionScheme::centered()),
                 TypeError);
    // WENO5 needs a halo of three cells.
    EXPECT_THROW((void)InteriorProduct::create(XS, M->space(1, Orientation::Straight), ExtrusionScheme::weno(5)),
                 TypeError);
    EXPECT_THROW((void)ExtrusionScheme::weno(4), Error);
    EXPECT_THROW((void)ExtrusionScheme::centered(3), Error);
    EXPECT_EQ(ExtrusionScheme::weno(3)->name(), "extrusion-weno3");
    EXPECT_EQ(ExtrusionScheme::centered(4)->name(), "extrusion-centered-u4");
    EXPECT_EQ(ExtrusionScheme::centered(6)->stencil_width(), 4);
    // Velocity order 4 needs a halo of three cells.
    EXPECT_THROW((void)InteriorProduct::create(XS, M->space(1, Orientation::Straight), ExtrusionScheme::centered(4)),
                 TypeError);
}

// Next to the walls of a shifted layout a centered face reads a third cell. With as many cells per rank that one ghost
// layer does not hold it, the product refuses instead of computing something else there than on one rank.
TEST(InteriorProduct, CenteredNeedsItsThirdCellOnEveryRank)
{
    int ranks = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &ranks);
    const auto product = [](const std::shared_ptr<const DiscreteManifold>& M) {
        return InteriorProduct::create(vector_space(M, Rep::Vector), M->space(1, Orientation::Twisted),
                                       ExtrusionScheme::centered());
    };
    const auto make = [](PetscInt N, int width) {
        return test::make_manifold(1, N, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, width,
                                   stag::AxisLayout::ShiftedDual);
    };
    // 3 or 2 cells per rank on 2 or 4 ranks.
    const PetscInt N = ranks > 2 ? 2 * ranks : 6;
    if (ranks == 1) EXPECT_NO_THROW(product(make(N, 1)));
    else EXPECT_THROW(product(make(N, 1)), Error);
    EXPECT_NO_THROW(product(make(N, 2)));
    EXPECT_NO_THROW(product(make(8 * ranks, 1)));
}

TEST(LieDerivative, CommutesWithD)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                const auto M = test::make_manifold(n, n == 1 ? 8 : 4, periodic, m, 1, PETSC_COMM_WORLD, 2, layout);
                const auto XS = vector_space(M, Rep::Vector);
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
        const auto XS = vector_space(M, Rep::Flux);
        const Form X = velocity(XS, U, Rep::Flux);
        const auto V = M->space(0, Orientation::Straight);
        const test::TrigForm w{2, 0};
        const Form q = test::from_components(V, w.value());
        const Form got = (*lie_derivative(X, V, ExtrusionScheme::centered()))(q);
        const Form want = test::from_components(V, test::interior_of(U, w.derivative(), 2, 1));
        return test::diff_max(got, want) / want.norm_max();
    };
    const Real e1 = error(16), e2 = error(32);
    EXPECT_GT(std::log2(e1 / e2), 1.8) << "errors " << e1 << " " << e2;
}

namespace {

std::vector<std::shared_ptr<const ExtrusionScheme>> all_schemes()
{
    return {ExtrusionScheme::centered(), ExtrusionScheme::upwind(), ExtrusionScheme::weno(3), ExtrusionScheme::weno(5)};
}

} // namespace

TEST(InteriorProduct, UpwindIsLinearInTheForm)
{
    // For a fixed X the upwind reconstruction depends only on the sign of
    // X: fix_left works and follows X when it changes sign.
    for (int n = 1; n <= 3; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds)
            for (Rep rep : reps) {
                const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, GridMapping::straight_on_primal(), 1,
                                                   PETSC_COMM_WORLD, 1, layout);
                const auto XS = vector_space(M, rep);
                for (int k = 1; k <= n; ++k) {
                    const auto V = M->space(k, Orientation::Straight);
                    const auto s = ExtrusionScheme::upwind();
                    EXPECT_TRUE(s->is_linear_in_form());
                    EXPECT_FALSE(s->is_bilinear());
                    const auto ip = InteriorProduct::create(XS, V, s);
                    Form X = test::random_form(XS);
                    const Form a = test::random_form(V);
                    const OpPtr A = ip->fix_left(X);
                    const std::string what = label(n, k, mappings[0], rep, s->name());
                    for (int flip = 0; flip < 2; ++flip) {
                        const Form c = (*ip)(X, a);
                        EXPECT_LT(test::diff_max((*A)(a), c), 1e-13 * (1 + c.norm_max())) << what;
                        Form y = ip->range()->zeros();
                        Mat B = A->assemble();
                        MatMult(B, a.global_vec(), y.global_vec());
                        EXPECT_LT(test::diff_max(y, c), 1e-12 * (1 + c.norm_max())) << what;
                        MatDestroy(&B);
                        // Linear: A(2a + b) = 2 A a + A b.
                        const Form b = test::random_form(V);
                        Form ab = b.copy();
                        ab.axpy(2, a);
                        Form want = (*A)(b);
                        want.axpy(2, (*A)(a));
                        EXPECT_LT(test::diff_max((*A)(ab), want), 1e-12 * (1 + want.norm_max())) << what;
                        X.scale(-1);
                    }
                    EXPECT_THROW((void)ip->fix_right(a), TypeError);
                }
            }
    EXPECT_FALSE(ExtrusionScheme::weno(3)->is_linear_in_form());
    EXPECT_TRUE(ExtrusionScheme::centered()->is_linear_in_form());
}

TEST(LieDerivative, EverySchemeCommutesWithD)
{
    // d L_X = L_X d holds exactly for any interior product: both sides are
    // d i_X d.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds)
                for (const auto& s : all_schemes()) {
                    const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD,
                                                       std::max(2, s->stencil_width()), layout);
                    const auto XS = vector_space(M, Rep::Flux);
                    const Form X = test::random_form(XS);
                    for (int k = 0; k < n; ++k) {
                        const auto V = M->space(k, Orientation::Straight);
                        const OpPtr d = ExteriorDerivative::create(V);
                        const auto L0 = LieDerivative::create(X, V, s);
                        const auto L1 = LieDerivative::create(X, d->range(), s);
                        const Form a = test::random_form(V);
                        Form La = V->zeros(), Lda = d->range()->zeros();
                        L0->apply(a, La);
                        L1->apply((*d)(a), Lda);
                        const Form lhs = (*d)(La);
                        EXPECT_LT(test::diff_max(lhs, Lda), 1e-11 * (1 + lhs.norm_max()))
                            << n << "D k=" << k << " " << test::mapping_name(m) << " " << s->name();
                    }
                }
}

TEST(LieDerivative, LinearSchemesMatchTheLinearOperator)
{
    // With the centered and upwind reconstructions L_X is linear in the
    // form: LieDerivative, its Jacobian at any form and lie_derivative() agree.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds)
                for (Rep rep : reps)
                    for (const auto& s : {ExtrusionScheme::centered(), ExtrusionScheme::upwind()}) {
                        const auto M =
                            test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 2, layout);
                        const auto XS = vector_space(M, rep);
                        const Form X = test::random_form(XS);
                        for (int k = 0; k <= n; ++k) {
                            const auto V = M->space(k, Orientation::Straight);
                            const std::string what = label(n, k, m, rep, s->name());
                            const OpPtr L = lie_derivative(X, V, s);
                            const auto N = LieDerivative::create(X, V, s);
                            const Form a = test::random_form(V), b = test::random_form(V);
                            Form y = V->zeros();
                            N->apply(b, y);
                            const Form want = (*L)(b);
                            EXPECT_LT(test::diff_max(y, want), 1e-12 * (1 + want.norm_max())) << what;
                            const OpPtr J = N->jacobian(a);
                            EXPECT_LT(test::diff_max((*J)(b), want), 1e-12 * (1 + want.norm_max())) << what;
                            Mat A = L->assemble();
                            MatMult(A, b.global_vec(), y.global_vec());
                            EXPECT_LT(test::diff_max(y, want), 1e-12 * (1 + want.norm_max())) << what;
                            MatDestroy(&A);
                        }
                    }
}

TEST(LieDerivative, WenoJacobianIsThePicardLinearization)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds)
            for (Rep rep : reps)
                for (int order : {3, 5}) {
                    const auto s = ExtrusionScheme::weno(order);
                    const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, GridMapping::straight_on_primal(),
                                                       1, PETSC_COMM_WORLD, s->stencil_width(), layout);
                    const auto XS = vector_space(M, rep);
                    const Form X = test::random_form(XS);
                    for (int k = 0; k <= n; ++k) {
                        const auto V = M->space(k, Orientation::Straight);
                        const std::string what = label(n, k, mappings[0], rep, s->name());
                        EXPECT_THROW((void)lie_derivative(X, V, s), TypeError);
                        const auto L = LieDerivative::create(X, V, s);
                        EXPECT_EQ(L->name(), "L_X(" + s->name() + ")");
                        Form a = test::random_form(V);
                        const OpPtr J = L->jacobian(a);
                        for (int round = 0; round < 2; ++round) {
                            // J(a) a = L_X a, and J follows later changes of a.
                            Form La = V->zeros();
                            L->apply(a, La);
                            EXPECT_LT(test::diff_max((*J)(a), La), 1e-12 * (1 + La.norm_max())) << what;
                            // apply, assemble and shell agree.
                            const Form b = test::random_form(V);
                            const Form Jb = (*J)(b);
                            Form y = V->zeros();
                            Mat A = J->assemble();
                            MatMult(A, b.global_vec(), y.global_vec());
                            EXPECT_LT(test::diff_max(y, Jb), 1e-12 * (1 + Jb.norm_max())) << what;
                            MatDestroy(&A);
                            Mat S = J->shell();
                            MatMult(S, b.global_vec(), y.global_vec());
                            EXPECT_LT(test::diff_max(y, Jb), 1e-12 * (1 + Jb.norm_max())) << what;
                            MatDestroy(&S);
                            // Its pairing adjoint is exact.
                            const Form c = test::random_form(V->dual_space());
                            const Scalar lhs = (*TopologicalPairing::create(V))(Jb, c);
                            const Scalar rhs = (*TopologicalPairing::create(V))(b, (*J->pairing_adjoint())(c));
                            EXPECT_NEAR(lhs, rhs, 1e-11 * (std::abs(lhs) + 1)) << what;
                            Form t = test::random_form(V);
                            a.axpy(0.5, t);
                        }
                    }
                }
}

TEST(LieDerivative, ZeroFormRatesForEveryScheme)
{
    // L_X q = X . grad q for 0-forms. With second-order velocity
    // interpolation upwind is first order and WENO second order.
    struct Case {
        std::shared_ptr<const ExtrusionScheme> s;
        Real min_rate;
    };
    const Case cases[] = {{ExtrusionScheme::centered(), 1.8},
                          {ExtrusionScheme::upwind(), 0.9},
                          {ExtrusionScheme::weno(3), 1.8},
                          {ExtrusionScheme::weno(5), 1.8}};
    for (const auto& c : cases)
        for (Rep rep : reps) {
            auto error = [&](PetscInt N) {
                const auto M = test::make_manifold(2, N, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                                                   c.s->stencil_width());
                const auto U = test::smooth_velocity();
                const auto XS = vector_space(M, rep);
                const Form X = velocity(XS, U, rep);
                const auto V = M->space(0, Orientation::Straight);
                const test::TrigForm w{2, 0};
                const Form q = test::from_components(V, w.value());
                Form got = V->zeros();
                LieDerivative::create(X, V, c.s)->apply(q, got);
                const Form want = test::from_components(V, test::interior_of(U, w.derivative(), 2, 1));
                return test::diff_max(got, want) / want.norm_max();
            };
            const Real e1 = error(32), e2 = error(64);
            EXPECT_GT(std::log2(e1 / e2), c.min_rate) << c.s->name() << rep_name(rep) << "errors " << e1 << " " << e2;
        }
}
