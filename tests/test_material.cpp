#include "common.hpp"

using namespace declib;

namespace {

const std::array<GridMapping, 2> mappings = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};
const std::array<Orientation, 2> orientations = {Orientation::Straight, Orientation::Twisted};
const std::array<CoefficientAverage, 4> averages = {CoefficientAverage::Point, CoefficientAverage::Arithmetic,
                                                    CoefficientAverage::Harmonic, CoefficientAverage::Layered};

// A smooth positive coefficient, periodic on [0, L]^n with L = 1.
CoefficientFunction smooth_scalar()
{
    return [](std::span<const Real> x, std::span<Real> v) {
        Real s = 2;
        for (std::size_t a = 0; a < x.size(); ++a) s += 0.5 * std::sin(2 * test::pi * x[a] + 0.3 * a);
        v[0] = s;
    };
}

MaterialPtr smooth(const DiscreteManifold& M, CoefficientAverage avg = CoefficientAverage::Layered)
{
    Material::Options o;
    o.average = avg;
    return Material::from_function(M.geometry_ptr(), smooth_scalar(), 1, o);
}

// The averaged weight per dof of a star: (star_w 1) / (star 1).
Form weights_of(const SpacePtr& space, const MaterialPtr& m)
{
    const auto s = HodgeStar::create(space);
    const auto sw = HodgeStar::create(space, HodgeScheme::Diagonal, m);
    Form one = space->zeros();
    one.fill(1);
    Form a = (*sw)(one);
    const Form b = (*s)(one);
    VecPointwiseDivide(a.global_vec(), a.global_vec(), b.global_vec());
    return a;
}

} // namespace

TEST(Material, UnitMaterialIsThePlainStar)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (auto m : mappings)
                for (auto o : orientations)
                    for (int k = 0; k <= n; ++k) {
                        const auto M = test::make_manifold(n, 4, periodic, m, 1.3);
                        const auto V = M->space(k, o);
                        const auto one = Material::from_function(
                            M->geometry_ptr(), [](std::span<const Real>, std::span<Real> v) { v[0] = 1; });
                        const Form x = test::random_form(V);
                        const Form y0 = (*HodgeStar::create(V))(x);
                        const Form y1 = (*HodgeStar::create(V, HodgeScheme::Diagonal, one))(x);
                        EXPECT_EQ(test::diff_max(y0, y1), 0) << "n=" << n << " k=" << k;
                        // A constant c gives c * star.
                        const auto c = Material::constant(M->geometry_ptr(), 2.5);
                        Form y2 = (*HodgeStar::create(V, HodgeScheme::Diagonal, c))(x);
                        y2.axpy(-2.5, y0);
                        EXPECT_LT(y2.norm_max(), 1e-13 * (1 + y0.norm_max()));
                    }
}

// star_{1/w} star_w = (-1)^{k(n-k)} exactly, for every average, both
// directions, both mappings and orientations: both stars use the same pair
// weights. Also star_w star_w = sign * w^2, the inverse is exact and the
// mass is positive.
TEST(Material, ReciprocalIsTheExactInverse)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (auto m : mappings)
                for (auto o : orientations)
                    for (int k = 0; k <= n; ++k)
                        for (auto avg : averages) {
                            const auto M = test::make_manifold(n, 4, periodic, m);
                            const auto w = smooth(*M, avg);
                            const auto s1 = HodgeStar::create(M->space(k, o), HodgeScheme::Diagonal, w);
                            const auto s2 = HodgeStar::create(s1->range(), HodgeScheme::Diagonal, w->reciprocal());
                            const Form x = test::random_form(s1->domain());
                            Form y = (*s2)((*s1)(x));
                            const Real sign = ((k * (n - k)) % 2) ? -1 : 1;
                            y.axpy(-sign, x);
                            EXPECT_LT(y.norm_max(), 1e-13) << "n=" << n << " k=" << k << " " << to_string(avg);
                            const Form z = (*inverse(s1))((*s1)(x));
                            EXPECT_LT(test::diff_max(z, x), 1e-13);
                            const auto P = TopologicalPairing::create(s1->domain());
                            if (!periodic) EXPECT_GT((*P)(x, (*s1)(x)), 0);
                            // star_w star_w = sign * w^2: compare with star_{w} applied twice to ones.
                            const Form wk = weights_of(s1->domain(), w);
                            const auto s3 = HodgeStar::create(s1->range(), HodgeScheme::Diagonal, w);
                            Form q = (*s3)((*s1)(x));
                            Form w2x = x.copy();
                            VecPointwiseMult(w2x.global_vec(), w2x.global_vec(), wk.global_vec());
                            VecPointwiseMult(w2x.global_vec(), w2x.global_vec(), wk.global_vec());
                            q.axpy(-sign, w2x);
                            EXPECT_LT(q.norm_max(), 1e-12);
                        }
}

TEST(Material, ApplyAssembleAgree)
{
    const auto M = test::make_manifold(3, 4, false);
    for (int k = 0; k <= 3; ++k) {
        const auto s = HodgeStar::create(M->space(k, Orientation::Straight), HodgeScheme::Diagonal, smooth(*M));
        EXPECT_TRUE(s->is_diagonal());
        EXPECT_NE(s->name().find("layered"), std::string::npos);
        const Form x = test::random_form(s->domain());
        Form y = s->range()->zeros();
        Mat A = s->assemble();
        MatMult(A, x.global_vec(), y.global_vec());
        EXPECT_LT(test::diff_max(y, (*s)(x)), 1e-13);
        MatDestroy(&A);
    }
}

// Every average of a smooth coefficient is within O(h^2) of the value at
// the pair centre (O(h) on the half diamonds at a physical boundary).
TEST(Material, AveragesAreSecondOrder)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (auto o : orientations)
                for (int k = 0; k <= n; ++k)
                    for (auto avg : {CoefficientAverage::Arithmetic, CoefficientAverage::Harmonic,
                                     CoefficientAverage::Layered}) {
                        Real err[2];
                        for (int level = 0; level < 2; ++level) {
                            const auto M = test::make_manifold(n, level == 0 ? 8 : 16, periodic);
                            const auto V = M->space(k, o);
                            Form a = weights_of(V, smooth(*M, avg));
                            const Form p = weights_of(V, smooth(*M, CoefficientAverage::Point));
                            err[level] = test::diff_max(a, p);
                        }
                        const Real rate = std::log2(err[0] / err[1]);
                        // At a physical boundary the diamond is a half box whose centroid is
                        // h/4 from the pair centre, so there the difference is first order.
                        if (err[0] > 1e-12)
                            EXPECT_GT(rate, periodic ? 1.9 : 0.9) << "n=" << n << " k=" << k << " " << to_string(avg);
                    }
}

namespace {

PetscInt count_equal(const Form& f, Real value)
{
    const PetscScalar* a;
    PetscInt nloc, count = 0, total = 0;
    VecGetLocalSize(f.global_vec(), &nloc);
    VecGetArrayRead(f.global_vec(), &a);
    for (PetscInt i = 0; i < nloc; ++i)
        if (std::abs(a[i] - value) < 1e-13) ++count;
    VecRestoreArrayRead(f.global_vec(), &a);
    MPI_Allreduce(&count, &total, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD);
    return total;
}

} // namespace

// Piecewise-constant layers along x with an interface on the primal grid
// plane x = 0.5: the pairs whose diamond straddles it get the parallel
// (arithmetic) or series (harmonic) combination. Straight forms on the
// primal complex never cross a primal plane along their extent, so there
// Layered is the parallel value; straight forms on the dual complex (the
// twisted_on_primal mapping) cross it, and Layered is the series value.
TEST(Material, LayeredPiecewiseConstantValues)
{
    const Real kl = 1, kr = 9; // x < 0.5 and x > 0.5
    const Real par = 0.5 * (kl + kr), ser = 2 / (1 / kl + 1 / kr);
    auto layers = [=](std::span<const Real> x, std::span<Real> v) { v[0] = x[0] < 0.5 ? kl : kr; };
    for (auto m : mappings)
        for (auto avg : averages) {
            const auto M = test::make_manifold(2, 4, false, m);
            Material::Options opt;
            opt.average = avg;
            const auto w = Material::from_cells(M->geometry_ptr(), layers, 1, opt);
            const bool dual_straight = m == GridMapping::twisted_on_primal();
            const bool series = avg == CoefficientAverage::Harmonic ||
                                (avg == CoefficientAverage::Layered && dual_straight);
            // Straight 1-forms: the four pairs on the y-edges of x = 0.5.
            const Form w1 = weights_of(M->space(1, Orientation::Straight), w);
            Real mn, mx;
            VecMin(w1.global_vec(), nullptr, &mn);
            VecMax(w1.global_vec(), nullptr, &mx);
            EXPECT_NEAR(mn, kl, 1e-13);
            EXPECT_NEAR(mx, kr, 1e-13);
            EXPECT_EQ(count_equal(w1, series ? ser : par), 4) << to_string(avg);
            // Straight 0-forms on primal vertices: the five vertices of x = 0.5,
            // whose dual 2-cells straddle the interface ("across" for Layered).
            if (!dual_straight) {
                const Form w0 = weights_of(M->space(0, Orientation::Straight), w);
                EXPECT_EQ(count_equal(w0, avg == CoefficientAverage::Harmonic ? ser : par), 5) << to_string(avg);
            } else {
                // Straight 0-forms on dual vertices (cell centres) sit inside one layer.
                const Form w0 = weights_of(M->space(0, Orientation::Straight), w);
                EXPECT_EQ(count_equal(w0, par) + count_equal(w0, ser), 0);
            }
        }
}

// MaterialSeries::Twisted makes Layered averages harmonic along the twisted
// member of each pair instead of the straight one.
TEST(Material, LayeredSeriesSide)
{
    const Real kl = 1, kr = 9;
    const Real par = 0.5 * (kl + kr), ser = 2 / (1 / kl + 1 / kr);
    auto layers = [=](std::span<const Real> x, std::span<Real> v) { v[0] = x[0] < 0.5 ? kl : kr; };
    for (auto m : mappings)
        for (auto side : {MaterialSeries::Straight, MaterialSeries::Twisted}) {
            const auto M = test::make_manifold(2, 4, false, m);
            Material::Options opt;
            opt.series = side;
            const auto w = Material::from_cells(M->geometry_ptr(), layers, 1, opt);
            EXPECT_EQ(w->series(), side);
            const bool dual_straight = m == GridMapping::twisted_on_primal();
            const bool twisted = side == MaterialSeries::Twisted;
            // The pairs on the y-edges of x = 0.5: in series along x on the dual edge.
            const Form w1 = weights_of(M->space(1, Orientation::Straight), w);
            EXPECT_EQ(count_equal(w1, dual_straight != twisted ? ser : par), 4) << to_string(side);
            // The reciprocal is still the exact inverse.
            const Form r1 = weights_of(M->space(1, Orientation::Straight), w->reciprocal());
            Form p = w1.copy();
            VecPointwiseMult(p.global_vec(), p.global_vec(), r1.global_vec());
            Real mn, mx;
            VecMin(p.global_vec(), nullptr, &mn);
            VecMax(p.global_vec(), nullptr, &mx);
            EXPECT_NEAR(mn, 1, 1e-14);
            EXPECT_NEAR(mx, 1, 1e-14);
            // Primal vertices of x = 0.5: their dual 2-cells straddle the interface.
            if (!dual_straight) {
                const Form w0 = weights_of(M->space(0, Orientation::Straight), w);
                EXPECT_EQ(count_equal(w0, twisted ? ser : par), 5) << to_string(side);
            }
        }
}

TEST(Material, DiagonalTensors)
{
    const std::array<Real, 3> K = {2, 3, 5};
    auto tensor = [&](std::span<const Real> x, std::span<Real> v) {
        for (std::size_t a = 0; a < x.size(); ++a) v[a] = K[a];
    };
    for (int n = 2; n <= 3; ++n)
        for (auto reading : {FieldKind::OneForm, FieldKind::NMinusOneForm})
            for (auto m : mappings)
                for (auto o : orientations)
                    for (int k = 0; k <= n; ++k) {
                        const auto M = test::make_manifold(n, 4, false, m);
                        Material::Options opt;
                        opt.reading = reading;
                        const auto w = Material::from_function(M->geometry_ptr(), tensor, n, opt);
                        EXPECT_TRUE(w->is_tensor());
                        const auto V = M->space(k, o);
                        // Degree of the straight form of the pairs.
                        const int ks = o == Orientation::Straight ? k : n - k;
                        const bool ok = reading == FieldKind::OneForm ? ks == 1 : ks == n - 1;
                        if (!ok) {
                            EXPECT_THROW((void)HodgeStar::create(V, HodgeScheme::Diagonal, w), TypeError);
                            continue;
                        }
                        // Exact inverse through the reciprocal tensor.
                        const auto s1 = HodgeStar::create(V, HodgeScheme::Diagonal, w);
                        const auto s2 = HodgeStar::create(s1->range(), HodgeScheme::Diagonal, w->reciprocal());
                        const Form x = test::random_form(V);
                        Form y = (*s2)((*s1)(x));
                        y.axpy(((k * (n - k)) % 2) ? 1 : -1, x);
                        EXPECT_LT(y.norm_max(), 1e-13);
                        // The weights are the entries K_i: compare with the de Rham map of a
                        // field along one axis at a time.
                        for (int axis = 0; axis < n; ++axis) {
                            // The straight form of the pair: a 1-form along `axis` (OneForm) or an
                            // (n-1)-form with normal `axis` (NMinusOneForm).
                            const FormType st{ks, Orientation::Straight, Bundle::scalar()};
                            const auto Vs = o == Orientation::Straight ? V : M->space(ks, Orientation::Straight);
                            auto field = [axis](std::span<const Real>, std::span<Scalar> v) {
                                std::fill(v.begin(), v.end(), 0);
                                v[axis] = 1;
                            };
                            (void)st;
                            Form f = Vs->from_vector_field(field, reading);
                            const Form wk = weights_of(Vs, w);
                            Form fw = f.copy();
                            VecPointwiseMult(fw.global_vec(), f.global_vec(), wk.global_vec());
                            fw.axpy(-K[axis], f);
                            EXPECT_LT(fw.norm_max(), 1e-12) << "n=" << n << " k=" << k << " axis=" << axis;
                        }
                    }
}

TEST(Material, Errors)
{
    const auto M = test::make_manifold(2, 4, true);
    const auto other = test::make_manifold(2, 4, true);
    const auto w = smooth(*other);
    EXPECT_THROW((void)HodgeStar::create(M->space(1, Orientation::Straight), HodgeScheme::Diagonal, w), TypeError);
    // 1, n or n(n+1)/2 = 3 components (scalar, diagonal or full tensor), nothing else.
    EXPECT_THROW((void)Material::from_function(M->geometry_ptr(), smooth_scalar(), 4), TypeError);
    EXPECT_TRUE(Material::from_function(M->geometry_ptr(), smooth_scalar(), 3)->is_full_tensor());
    EXPECT_THROW((void)Material::constant(M->geometry_ptr(), -1), Error);
    const auto neg = Material::from_function(M->geometry_ptr(),
                                             [](std::span<const Real>, std::span<Real> v) { v[0] = -1; });
    EXPECT_THROW((void)HodgeStar::create(M->space(0, Orientation::Straight), HodgeScheme::Diagonal, neg), Error);
    EXPECT_EQ(coefficient_average_from_string("layered"), CoefficientAverage::Layered);
    EXPECT_THROW((void)coefficient_average_from_string("geometric"), Error);
}

// ------------------------------------------------------- weighted operators

namespace {

CoefficientFunction smooth_scalar(Real mean, Real phase)
{
    return [=](std::span<const Real> x, std::span<Real> v) {
        Real s = mean;
        for (std::size_t a = 0; a < x.size(); ++a) s += 0.4 * std::cos(2 * test::pi * x[a] + phase + 0.7 * a);
        v[0] = s;
    };
}

MaterialSet smooth_set(const DiscreteManifold& M)
{
    MaterialSet w;
    for (int j = 0; j <= M.dimension(); ++j)
        w.set(j, Material::from_function(M.geometry_ptr(), smooth_scalar(1.5 + 0.5 * j, 0.4 * j)));
    return w;
}

MaterialSet constant_set(const DiscreteManifold& M, std::array<Real, 4> c)
{
    MaterialSet w;
    for (int j = 0; j <= M.dimension(); ++j) w.set(j, Material::constant(M.geometry_ptr(), c[static_cast<std::size_t>(j)]));
    return w;
}

} // namespace

TEST(WeightedOperators, UnitWeightsAreThePlainOperators)
{
    for (int n = 1; n <= 3; ++n)
        for (auto o : orientations)
            for (int k = 0; k <= n; ++k) {
                const auto M = test::make_manifold(n, 4, false);
                const auto V = M->space(k, o);
                const auto ones = constant_set(*M, {1, 1, 1, 1});
                const Form x = test::random_form(V);
                EXPECT_LT(test::diff_max((*hodge_laplacian(V, ones))(x), (*hodge_laplacian(V))(x)), 1e-10);
                EXPECT_EQ(test::diff_max((*hodge_laplacian(V, MaterialSet{}))(x), (*hodge_laplacian(V))(x)), 0);
            }
}

// M_k L_w is symmetric and positive semidefinite (natural and periodic
// conditions), for every dimension, degree, orientation and mapping.
TEST(WeightedOperators, MassTimesLaplacianIsSymmetric)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (auto m : mappings)
                for (auto o : orientations)
                    for (int k = 0; k <= n; ++k) {
                        const auto M = test::make_manifold(n, 4, periodic, m);
                        const auto V = M->space(k, o);
                        const auto w = smooth_set(*M);
                        const auto L = hodge_laplacian(V, w);
                        const auto Mk = mass(V, w);
                        const auto P = TopologicalPairing::create(V);
                        const Form x = test::random_form(V), y = test::random_form(V);
                        const Real a = (*P)(x, (*Mk)((*L)(y)));
                        const Real b = (*P)(y, (*Mk)((*L)(x)));
                        EXPECT_NEAR(a, b, 1e-10 * (std::abs(a) + std::abs(b) + 1)) << "n=" << n << " k=" << k;
                        EXPECT_GT((*P)(x, (*Mk)((*L)(x))), -1e-10);
                    }
}

// Constant weights scale the two halves: L_w = (c/b) delta d + (b/a) d delta.
TEST(WeightedOperators, ConstantWeightsScaleTheHalves)
{
    for (int n = 1; n <= 3; ++n)
        for (auto o : orientations)
            for (int k = 0; k <= n; ++k) {
                const auto M = test::make_manifold(n, 4, true);
                const auto V = M->space(k, o);
                const std::array<Real, 4> c = {2, 3, 5, 7};
                const auto w = constant_set(*M, c);
                const Form x = test::random_form(V);
                Form expected = V->zeros();
                if (k < n) {
                    const auto d = ExteriorDerivative::create(V);
                    expected.axpy(c[k + 1] / c[k], (*(codifferential(d->range()) * OpPtr(d)))(x));
                }
                if (k > 0) {
                    const auto delta = codifferential(V);
                    expected.axpy(c[k] / c[k - 1], (*(OpPtr(ExteriorDerivative::create(delta->range())) * delta))(x));
                }
                EXPECT_LT(test::diff_max((*hodge_laplacian(V, w))(x), expected), 1e-9 * (1 + expected.norm_max()))
                    << "n=" << n << " k=" << k;
            }
}

// star_{w_k} L_w = +-L_{w'} star_{w_k} with w' = (1/w_{k+1}, 1/w_k, 1/w_{k-1})
// on (n-k)-forms of the opposite orientation (periodic grids).
TEST(WeightedOperators, StarConjugation)
{
    for (int n = 1; n <= 3; ++n)
        for (auto o : orientations)
            for (int k = 0; k <= n; ++k) {
                const auto M = test::make_manifold(n, 4, true);
                const auto V = M->space(k, o);
                const auto w = smooth_set(*M);
                MaterialSet wp;
                for (int j = 0; j <= n; ++j) wp.set(n - j, w[j]->reciprocal());
                const auto s = HodgeStar::create(V, HodgeScheme::Diagonal, w[k]);
                const Form x = test::random_form(V);
                const Form lhs = (*s)((*hodge_laplacian(V, w))(x));
                const Form rhs = (*hodge_laplacian(s->range(), wp))((*s)(x));
                Form sum = lhs.copy();
                sum.axpy(1, rhs);
                const Real err = std::min(test::diff_max(lhs, rhs), sum.norm_max());
                EXPECT_LT(err, 1e-9 * (1 + lhs.norm_max())) << "n=" << n << " k=" << k;
            }
}

// 1D layered media with the interface on a grid vertex: the piecewise-linear
// exact solutions satisfy the discrete equations exactly at interior dofs.
TEST(WeightedOperators, LayeredExactIn1D)
{
    const Real kl = 1, kr = 9;
    auto layers = [=](std::span<const Real> x, std::span<Real> v) { v[0] = x[0] < 0.5 ? kl : kr; };
    for (auto avg : averages) {
        const auto M = test::make_manifold(1, 8, false);
        Material::Options opt;
        opt.average = avg;
        const auto kappa = Material::from_cells(M->geometry_ptr(), layers, 1, opt);
        // Interior vertices / cells: mask out dofs within h of the boundary.
        auto interior = [](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = (x[0] > 0.1 && x[0] < 0.9) ? 8 : 0; // 1 / h for the 1-form midpoint rule
        };
        // k = 0: -(kappa u')' = 0, u = q x / kappa piecewise, flux continuous.
        {
            const auto V = M->space(0, Orientation::Straight);
            MaterialSet w;
            w.set(1, kappa);
            const Real q = 1 / (0.5 / kl + 0.5 / kr);
            auto u = [=](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = x[0] < 0.5 ? q * x[0] / kl : q * (0.5 / kl + (x[0] - 0.5) / kr);
            };
            Form r = (*hodge_laplacian(V, w))(V->from_function(u));
            const Form mask = V->from_function(interior);
            VecPointwiseMult(r.global_vec(), r.global_vec(), mask.global_vec());
            EXPECT_LT(r.norm_max(), 1e-11) << to_string(avg);
        }
        // k = 1: -(a^{-1} f')' = 0 for u = f dx with the lower weight a, so f'
        // is proportional to a; exact for the parallel (arithmetic) value.
        if (avg != CoefficientAverage::Harmonic) {
            const auto V = M->space(1, Orientation::Straight);
            MaterialSet w;
            w.set(0, kappa);
            auto f = [=](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = x[0] < 0.5 ? kl * x[0] : kl * 0.5 + kr * (x[0] - 0.5);
            };
            Form r = (*hodge_laplacian(V, w))(V->from_function(f, Quadrature{4}));
            // Midpoint rule: the cells next to the boundary get 0.
            const Form mask = V->from_function(interior, Quadrature{0});
            VecPointwiseMult(r.global_vec(), r.global_vec(), mask.global_vec());
            EXPECT_LT(r.norm_max(), 1e-10) << to_string(avg);
        }
    }
}

// The weighted Laplacian of a smooth 0-form converges at second order to
// -rho^{-1} div(kappa grad u) (periodic 2D grid, values at the vertices).
TEST(WeightedOperators, SmoothConvergence)
{
    constexpr Real tp = 2 * test::pi;
    auto rho = [](const Real* x) { return 2 + 0.5 * std::sin(tp * x[0]) * std::cos(tp * x[1]); };
    auto kap = [](const Real* x) { return 1.5 + 0.4 * std::cos(tp * x[0] + 0.3); };
    auto dkap = [](const Real* x) { return -0.4 * tp * std::sin(tp * x[0] + 0.3); };
    for (auto avg : {CoefficientAverage::Point, CoefficientAverage::Arithmetic, CoefficientAverage::Harmonic,
                     CoefficientAverage::Layered}) {
        Real err[2];
        for (int level = 0; level < 2; ++level) {
            const auto M = test::make_manifold(2, level == 0 ? 16 : 32, true);
            const auto V = M->space(0, Orientation::Straight);
            Material::Options opt;
            opt.average = avg;
            MaterialSet w;
            w.set(0, Material::from_function(M->geometry_ptr(),
                                             [&](std::span<const Real> x, std::span<Real> v) { v[0] = rho(x.data()); },
                                             1, opt));
            w.set(1, Material::from_function(M->geometry_ptr(),
                                             [&](std::span<const Real> x, std::span<Real> v) { v[0] = kap(x.data()); },
                                             1, opt));
            const Form u = V->from_function([&](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = std::sin(tp * x[0]) * std::cos(tp * x[1]);
            });
            const Form exact = V->from_function([&](std::span<const Real> x, std::span<Scalar> v) {
                const Real ux = tp * std::cos(tp * x[0]) * std::cos(tp * x[1]);
                const Real lap = -2 * tp * tp * std::sin(tp * x[0]) * std::cos(tp * x[1]);
                v[0] = -(kap(x.data()) * lap + dkap(x.data()) * ux) / rho(x.data());
            });
            err[level] = test::diff_max((*hodge_laplacian(V, w))(u), exact);
        }
        EXPECT_GT(std::log2(err[0] / err[1]), 1.9) << to_string(avg);
    }
}

// --------------------------------------------- coefficients from 0-forms / files

TEST(MaterialIO, CellValuesRoundTripAndProlongation)
{
    auto layers = [](std::span<const Real> x, std::span<Real> v) {
        v[0] = x[0] < 0.5 ? 1 : 4;
        if (v.size() > 1) v[1] = x[1] < 0.25 ? 2 : 3;
        if (v.size() > 2) v[2] = 5;
    };
    for (int n = 1; n <= 3; ++n)
        for (auto m : mappings)
            for (int comps : {1, n}) {
                if (n == 1 && comps == 1) continue;
                const auto coarse = test::make_manifold(n, 4, false, m);
                const auto fine = test::make_manifold(n, 8, false, m);
                Material::Options opt;
                opt.reading = FieldKind::OneForm;
                const auto wc = Material::from_cells(coarse->geometry_ptr(), layers, comps, opt);
                const Form cv = wc->cell_values(*coarse);
                for (const auto& target : {coarse, fine}) {
                    const auto w1 = Material::from_form(target->geometry_ptr(), cv, opt);
                    const auto w2 = Material::from_cells(target->geometry_ptr(), layers, comps, opt);
                    EXPECT_TRUE(w1->is_piecewise_constant());
                    EXPECT_EQ(w1->components(), comps);
                    const auto V = target->space(1, Orientation::Straight);
                    const Form x = test::random_form(V);
                    EXPECT_EQ(test::diff_max((*HodgeStar::create(V, HodgeScheme::Diagonal, w1))(x),
                                             (*HodgeStar::create(V, HodgeScheme::Diagonal, w2))(x)),
                              0)
                        << "n=" << n << " comps=" << comps;
                }
            }
}

TEST(MaterialIO, VertexValuesInterpolateMultilinearly)
{
    auto lin = [](std::span<const Real> x, std::span<Real> v) {
        v[0] = 1;
        for (std::size_t a = 0; a < x.size(); ++a) v[0] += (a + 1) * 0.5 * x[a];
    };
    for (int n = 1; n <= 3; ++n) {
        const auto coarse = test::make_manifold(n, 4, false);
        const auto fine = test::make_manifold(n, 8, false);
        const auto V0 = coarse->space(0, Orientation::Straight);
        const Form vals = V0->from_function([&](std::span<const Real> x, std::span<Scalar> v) {
            Real r;
            lin(x, std::span<Real>(&r, 1));
            v[0] = r;
        });
        Material::Options opt;
        for (auto avg : {CoefficientAverage::Point, CoefficientAverage::Layered}) {
            opt.average = avg;
            const auto w1 = Material::from_form(fine->geometry_ptr(), vals, opt);
            EXPECT_FALSE(w1->is_piecewise_constant());
            const auto w2 = Material::from_function(fine->geometry_ptr(), lin, 1, opt);
            for (int k = 0; k <= n; ++k) {
                const auto V = fine->space(k, Orientation::Straight);
                const Form x = test::random_form(V);
                EXPECT_LT(test::diff_max((*HodgeStar::create(V, HodgeScheme::Diagonal, w1))(x),
                                         (*HodgeStar::create(V, HodgeScheme::Diagonal, w2))(x)),
                          1e-12);
            }
        }
    }
}

TEST(MaterialIO, Checkpoint)
{
    if (!CheckpointFile::available()) GTEST_SKIP() << "built without HDF5";
    const auto M = test::make_manifold(2, 4, true);
    const auto fine = test::make_manifold(2, 8, true);
    auto f = [](std::span<const Real> x, std::span<Real> v) { v[0] = x[0] < 0.5 ? 1 : 10; };
    const auto w = Material::from_cells(M->geometry_ptr(), f);
    {
        auto file = CheckpointFile::open(PETSC_COMM_WORLD, "material_test.h5", FileMode::Write);
        file->save(*M, "mesh");
        file->save(w->cell_values(*M), "kappa");
        file->close();
    }
    auto file = CheckpointFile::open(PETSC_COMM_WORLD, "material_test.h5", FileMode::Read);
    const auto w2 = Material::from_checkpoint(fine->geometry_ptr(), *file, "kappa");
    const auto w3 = Material::from_cells(fine->geometry_ptr(), f);
    const auto V = fine->space(1, Orientation::Straight);
    const Form x = test::random_form(V);
    EXPECT_EQ(test::diff_max((*HodgeStar::create(V, HodgeScheme::Diagonal, w2))(x),
                             (*HodgeStar::create(V, HodgeScheme::Diagonal, w3))(x)),
              0);
    file->close();
    const auto V1 = M->space(1, Orientation::Straight);
    EXPECT_THROW((void)Material::from_form(M->geometry_ptr(), test::random_form(V1)), TypeError);
}
