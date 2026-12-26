// Eigenvalue problems and EigenSolver: discrete box spectra (exact),
// repeated eigenvalues, essential conditions, mixed pencils, non-Hermitian
// problems.
#include <algorithm>
#include <cmath>
#include <vector>

#include "common.hpp"

using namespace declib;

namespace {

#define SKIP_WITHOUT_SLEPC()                                                    \
    do {                                                                        \
        if (!EigenSolver::available()) GTEST_SKIP() << "DecLib++ was built without SLEPc"; \
    } while (0)

// The inner-product weights of V: the magnitudes of the diagonal of the
// (diagonal) Hodge star, whose signs follow the orientations.
Form weights(const SpacePtr& V)
{
    const OpPtr s = HodgeStar::create(V);
    Mat M = s->assemble(MATAIJ);
    Form w(V);
    EXPECT_EQ(MatGetDiagonal(M, w.global_vec()), PETSC_SUCCESS);
    EXPECT_EQ(VecAbs(w.global_vec()), PETSC_SUCCESS);
    MatDestroy(&M);
    return w;
}

// The weights as a diagonal operator V -> V, or their reciprocals, zero
// on the values that essential conditions fix.
OpPtr weight_op(const SpacePtr& V, bool reciprocal = false)
{
    Form w = weights(V);
    if (reciprocal) {
        EXPECT_EQ(VecReciprocal(w.global_vec()), PETSC_SUCCESS);
        IS ess = MultiFormSpace::create({V})->essential_is();
        EXPECT_EQ(VecISSet(w.global_vec(), ess, 0), PETSC_SUCCESS);
        ISDestroy(&ess);
    }
    return diagonal(std::move(w));
}

enum class Axis { Dirichlet, Neumann, Periodic };

// Eigenvalues of the second difference on one axis of [0, 1] with N cells,
// for the lumped (diagonal-star) mass: 4/h^2 sin^2(m pi h / 2) for
// m = 1..N-1 (values fixed at the ends) or m = 0..N (free ends, or cell
// values with zero end fluxes, m = 0..N-1), 4/h^2 sin^2(m pi h) for
// m = 0..N-1 on a periodic axis.
std::vector<Real> axis_spectrum(Axis a, PetscInt N, bool cells = false)
{
    std::vector<Real> mu;
    const Real h = 1.0 / static_cast<Real>(N);
    auto s2 = [](Real t) { return std::sin(t) * std::sin(t); };
    switch (a) {
    case Axis::Dirichlet:
        for (PetscInt m = 1; m < N; ++m) mu.push_back(4 / (h * h) * s2(m * test::pi * h / 2));
        break;
    case Axis::Neumann:
        for (PetscInt m = 0; m < (cells ? N : N + 1); ++m) mu.push_back(4 / (h * h) * s2(m * test::pi * h / 2));
        break;
    case Axis::Periodic:
        for (PetscInt m = 0; m < N; ++m) mu.push_back(4 / (h * h) * s2(m * test::pi * h));
        break;
    }
    return mu;
}

// The sums over n axes, increasing.
std::vector<Real> box_spectrum(int n, const std::vector<Real>& mu)
{
    std::vector<Real> out = {0};
    for (int a = 0; a < n; ++a) {
        std::vector<Real> next;
        for (Real s : out)
            for (Real m : mu) next.push_back(s + m);
        out = std::move(next);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// |A x - lambda B x| / (max(1, |lambda|) |B x|) on the free values (B = I without mass).
Real residual(const EigenProblem& P, const MultiForm& x, Real lambda)
{
    MultiForm Ax(P.op()->ranges()), Bx(P.op()->ranges());
    P.op()->apply(x, Ax);
    if (P.mass())
        P.mass()->apply(x, Bx);
    else
        EXPECT_EQ(VecCopy(x.global_vec(), Bx.global_vec()), PETSC_SUCCESS);
    EXPECT_EQ(VecAXPY(Ax.global_vec(), -lambda, Bx.global_vec()), PETSC_SUCCESS);
    IS ess = P.space()->essential_is();
    EXPECT_EQ(VecISSet(Ax.global_vec(), ess, 0), PETSC_SUCCESS);
    ISDestroy(&ess);
    PetscReal r, b;
    VecNorm(Ax.global_vec(), NORM_2, &r);
    VecNorm(Bx.global_vec(), NORM_2, &b);
    return r / (std::max<Real>(1, std::abs(lambda)) * b);
}

// The largest value of x on the values fixed by the essential conditions.
Real max_on_essential(const MultiForm& x)
{
    IS ess = x.space().essential_is();
    Vec s;
    EXPECT_EQ(VecGetSubVector(x.global_vec(), ess, &s), PETSC_SUCCESS);
    PetscReal m;
    VecNorm(s, NORM_INFINITY, &m);
    VecRestoreSubVector(x.global_vec(), ess, &s);
    ISDestroy(&ess);
    return m;
}

// <x, B y> with B = I without mass.
Real b_inner(const EigenProblem& P, const MultiForm& x, const MultiForm& y)
{
    MultiForm By(P.op()->ranges());
    if (P.mass())
        P.mass()->apply(y, By);
    else
        VecCopy(y.global_vec(), By.global_vec());
    PetscScalar d;
    VecDot(x.global_vec(), By.global_vec(), &d);
    return PetscRealPart(d);
}

// The Hermitian pencil (D^T W1 D, W0) of 0-forms on V.
EigenProblemPtr primal_zero_forms(const SpacePtr& V)
{
    const OpPtr d = ExteriorDerivative::create(V);
    return EigenProblem::create(transpose(d) * weight_op(d->range()) * d, weight_op(V));
}

// Checks the eigenvalues against want (relative 1e-9) and every pair's
// residual, B-orthonormality and essential values.
void check_pairs(const EigenSolver& S, const std::vector<Real>& want)
{
    const EigenProblem& P = *S.problem();
    const EigenResult& r = S.result();
    ASSERT_EQ(r.eigenvalues.size(), want.size()) << [&] {
        std::string s = "found";
        for (Real l : r.eigenvalues) s += " " + std::to_string(l);
        s += "; want";
        for (Real l : want) s += " " + std::to_string(l);
        return s;
    }();
    std::vector<MultiForm> x;
    for (std::size_t i = 0; i < want.size(); ++i) {
        SCOPED_TRACE("pair " + std::to_string(i));
        EXPECT_NEAR(r.eigenvalues[i], want[i], 1e-9 * std::max<Real>(1, want[i]));
        EXPECT_EQ(r.imaginary[i], 0);
        x.emplace_back(P.space());
        S.eigenvector(i, x.back());
        EXPECT_LT(residual(P, x.back(), r.eigenvalues[i]), 1e-9);
        EXPECT_EQ(max_on_essential(x.back()), 0);
    }
    if (!P.is_mixed())
        for (std::size_t i = 0; i < x.size(); ++i)
            for (std::size_t j = 0; j <= i; ++j)
                EXPECT_NEAR(b_inner(P, x[i], x[j]), i == j ? 1 : 0, 1e-8) << i << " " << j;
}

} // namespace

TEST(EigenSolver, DirichletBoxSpectraWithRepeatedEigenvalues)
{
    SKIP_WITHOUT_SLEPC();
    // The lowest eigenvalues of the 0-form Laplacian with zero boundary
    // values, in 1D, 2D (pairs) and 3D (triples).
    for (int n = 1; n <= 3; ++n) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const PetscInt N = n == 1 ? 16 : 8;
        const auto M = test::make_manifold(n, N, false);
        const auto V = M->space(0, Orientation::Straight)->with_essential({EssentialCondition{}});
        EigenSolver S(PETSC_COMM_WORLD, {.count = 6, .target = -1});
        S.set_problem(primal_zero_forms(V));
        S.solve();
        std::vector<Real> want = box_spectrum(n, axis_spectrum(Axis::Dirichlet, N));
        // count 6, completed to the whole eigenspace of the sixth.
        std::size_t w = 6;
        while (w < want.size() && want[w] - want[5] < 1e-8 * want[5]) ++w;
        want.resize(w);
        EXPECT_EQ(S.result().size, static_cast<PetscInt>(std::pow(N - 1, n)));
        EXPECT_FALSE(S.result().mixed);
        check_pairs(S, want);
    }
}

TEST(EigenSolver, PeriodicSpectrumFindsEveryCopy)
{
    SKIP_WITHOUT_SLEPC();
    // Periodic square: 0 once, then fourfold eigenvalues. Asking for 2
    // gives the zero mode and all four copies of the first nonzero one.
    const PetscInt N = 8;
    const auto M = test::make_manifold(2, N, true);
    const auto V = M->space(0, Orientation::Straight);
    const std::vector<Real> all = box_spectrum(2, axis_spectrum(Axis::Periodic, N));
    for (PetscInt count : {2, 9}) {
        SCOPED_TRACE("count " + std::to_string(count));
        EigenSolver S(PETSC_COMM_WORLD, {.count = count, .target = -1});
        S.set_problem(primal_zero_forms(V));
        S.solve();
        std::vector<Real> want(all.begin(), all.begin() + (count == 2 ? 5 : 9));
        check_pairs(S, want);
        EXPECT_NEAR(S.eigenvalue(0), 0, 1e-9);
    }
}

TEST(EigenSolver, NaturalConditionsAndNonHermitianForm)
{
    SKIP_WITHOUT_SLEPC();
    // 1D 0-forms with free ends: the pencil (K, W0), and the standard
    // problem W0^{-1} K, which is not symmetric (half weights at the ends).
    const PetscInt N = 16;
    const auto M = test::make_manifold(1, N, false);
    const auto V = M->space(0, Orientation::Straight);
    const std::vector<Real> want = [&] {
        auto s = box_spectrum(1, axis_spectrum(Axis::Neumann, N));
        s.resize(5);
        return s;
    }();
    {
        EigenSolver S(PETSC_COMM_WORLD, {.count = 5, .target = -1});
        S.set_problem(primal_zero_forms(V));
        S.solve();
        check_pairs(S, want);
    }
    const OpPtr d = ExteriorDerivative::create(V);
    const OpPtr L = weight_op(V, true) * transpose(d) * weight_op(d->range()) * d;
    {
        EigenSolver S(PETSC_COMM_WORLD, {.count = 5, .target = -1});
        EXPECT_THROW(S.set_problem(EigenProblem::create(L)), TypeError);
    }
    EigenSolver S(PETSC_COMM_WORLD, {.count = 5, .target = -1});
    const auto P = EigenProblem::create(L, nullptr, EigenProblemType::NonHermitian);
    S.set_problem(P);
    S.solve();
    ASSERT_EQ(S.size(), want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
        EXPECT_NEAR(S.eigenvalue(i), want[i], 1e-9 * std::max<Real>(1, want[i]));
        EXPECT_NEAR(S.result().imaginary[i], 0, 1e-9);
        MultiForm x(P->space());
        S.eigenvector(i, x);
        EXPECT_LT(residual(*P, x, S.eigenvalue(i)), 1e-9);
    }
}

TEST(EigenSolver, ComplexEigenvaluesOfANonHermitianProblem)
{
    SKIP_WITHOUT_SLEPC();
    // [0, G; -G, 0] with G = diag(1 + x): eigenvalues +-i (1 + x_j). The two
    // nearest the target 1/2 are +-i, at x = 0. (A target away from
    // zero keeps the diagonal of A - target I nonzero for PETSc's own LU,
    // which does not pivot.)
    const PetscInt N = 16;
    const auto M = test::make_manifold(1, N, false);
    const auto V = M->space(0, Orientation::Straight);
    const OpPtr G = diagonal(V->from_function([](auto x, auto v) { v[0] = 1 + x[0]; }));
    const auto X = MultiFormSpace::create({V, V}, {"p", "q"});
    const OpPtr A = MultiOperator::create({{nullptr, G}, {-1.0 * G, nullptr}}, X);
    const auto P = EigenProblem::create(A, nullptr, EigenProblemType::NonHermitian);
    EigenSolver S(PETSC_COMM_WORLD, {.count = 2, .target = 0.5});
    S.set_problem(P);
    S.solve();
    ASSERT_EQ(S.size(), 2u);
    for (std::size_t i = 0; i < 2; ++i) {
        const Real a = S.eigenvalue(i), b = S.result().imaginary[i];
        EXPECT_NEAR(a, 0, 1e-10);
        EXPECT_NEAR(std::abs(b), 1, 1e-10);
        // A (xr + i xi) = (a + i b)(xr + i xi).
        MultiForm xr(X), xi(X), y(X);
        S.eigenvector(i, xr, &xi);
        A->apply(xr, y);
        VecAXPY(y.global_vec(), -a, xr.global_vec());
        VecAXPY(y.global_vec(), b, xi.global_vec());
        PetscReal r, nx;
        VecNorm(y.global_vec(), NORM_2, &r);
        VecNorm(xr.global_vec(), NORM_2, &nx);
        EXPECT_GT(nx, 0.1);
        EXPECT_LT(r, 1e-9);
    }
    EXPECT_NEAR(S.result().imaginary[0] + S.result().imaginary[1], 0, 1e-10);
}

TEST(EigenSolver, LargestRealPartAmongFastWaves)
{
    SKIP_WITHOUT_SLEPC();
    // [G, W; -W, G] with G = diag(g), W = diag(w) has the eigenvalues g_j +- i w_j. Frequencies up to 100 and
    // damping, but for two slow growing modes and a fast one.
    const PetscInt N = 48;
    const auto M = test::make_manifold(1, N, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto at = [N](Real x) { return static_cast<int>(std::lround(x * N)); };
    const auto growth = [at](Real x) {
        const int j = at(x);
        return j == 7 ? 0.8 : j == 20 ? 0.5 : j == 41 ? 0.65 : -0.2 * x;
    };
    const auto frequency = [at](Real x) { return at(x) == 7 ? 3.0 : 100 * x; };
    const OpPtr G = diagonal(V->from_function([&](auto x, auto v) { v[0] = growth(x[0]); }));
    const OpPtr W = diagonal(V->from_function([&](auto x, auto v) { v[0] = frequency(x[0]); }));
    const auto X = MultiFormSpace::create({V, V}, {"p", "q"});
    const OpPtr A = MultiOperator::create({{G, W}, {-1.0 * W, G}}, X);
    const auto P = EigenProblem::create(A, nullptr, EigenProblemType::NonHermitian);
    for (const PetscInt dense : {1000, 10}) {
        SCOPED_TRACE(dense);
        EigenSolver S(PETSC_COMM_WORLD, {.count = 5, .which = EigenWhich::LargestReal, .dense_size = dense});
        S.set_problem(P);
        S.solve();
        ASSERT_EQ(S.size(), 6u); // the last with its conjugate
        const Real re[] = {0.8, 0.65, 0.5}, im[] = {3, 100 * 41. / N, 100 * 20. / N};
        for (std::size_t i = 0; i < 6; ++i) {
            const Real a = S.eigenvalue(i), b = S.result().imaginary[i];
            EXPECT_NEAR(a, re[i / 2], 1e-8);
            EXPECT_NEAR(std::abs(b), im[i / 2], 1e-7);
            MultiForm xr(X), xi(X), y(X);
            S.eigenvector(i, xr, &xi);
            A->apply(xr, y);
            VecAXPY(y.global_vec(), -a, xr.global_vec());
            VecAXPY(y.global_vec(), b, xi.global_vec());
            PetscReal r, nx;
            VecNorm(y.global_vec(), NORM_2, &r);
            VecNorm(xr.global_vec(), NORM_2, &nx);
            EXPECT_GT(nx, 0.1);
            EXPECT_LT(r, 1e-5);
        }
        EXPECT_NEAR(S.result().imaginary[0] + S.result().imaginary[1], 0, 1e-7);
    }
}

TEST(EigenSolver, LargestEigenvaluesOfAHermitianPencil)
{
    SKIP_WITHOUT_SLEPC();
    // The upper end of the periodic Laplacian's spectrum: 4 N^2 sin^2(m pi / N), the largest once, the next twice.
    const PetscInt N = 16;
    const auto V = test::make_manifold(1, N, true)->space(0, Orientation::Straight);
    const OpPtr d = ExteriorDerivative::create(V);
    const auto P = EigenProblem::create(transpose(d) * diagonal(d->range()->from_function([N](auto, auto v) { v[0] = N * N; })) * d,
                                        diagonal(V->from_function([N](auto, auto v) { v[0] = 1.0 / N; })));
    EigenSolver S(PETSC_COMM_WORLD, {.count = 2, .which = EigenWhich::LargestReal});
    S.set_problem(P);
    S.solve();
    ASSERT_EQ(S.size(), 3u);
    const Real pi = std::acos(-1.0), next = 4.0 * N * N * std::pow(std::sin(7 * pi / N), 2);
    EXPECT_NEAR(S.eigenvalue(0), 4.0 * N * N, 1e-8 * N * N);
    EXPECT_NEAR(S.eigenvalue(1), next, 1e-8 * N * N);
    EXPECT_NEAR(S.eigenvalue(2), next, 1e-8 * N * N);
}

TEST(EigenSolver, MixedPencilMatchesPrimalAndExact)
{
    SKIP_WITHOUT_SLEPC();
    // n-forms u in 2D with sigma = W1^{-1} D^T W2 u:
    //   [-W1, D^T W2; W2 D, 0] (sigma, u) = lambda [0, 0; 0, W2] (sigma, u),
    // which B vanishes on sigma. Its finite eigenvalues are those of
    // (W2 D W1^{-1} D^T W2, W2), with W1^{-1} zero on the boundary edges
    // where sigma is fixed: cell values with zero normal derivative
    // (essential sigma) on bounded axes, or periodic ones.
    const PetscInt N = 8;
    for (bool periodic : {false, true}) {
        SCOPED_TRACE(periodic ? "periodic" : "bounded");
        const auto M = test::make_manifold(2, N, periodic);
        SpacePtr V1 = M->space(1, Orientation::Straight);
        if (!periodic) V1 = V1->with_essential({EssentialCondition{}});
        const OpPtr D = ExteriorDerivative::create(V1);
        const SpacePtr V2 = D->range();
        const OpPtr W1 = weight_op(V1), W2 = weight_op(V2);
        const auto X = MultiFormSpace::create({V1, V2}, {"sigma", "u"});
        const OpPtr A = MultiOperator::create({{-1.0 * W1, transpose(D) * W2}, {W2 * D, nullptr}}, X);
        const OpPtr B = MultiOperator::create({{nullptr, nullptr}, {nullptr, W2}}, X, X);
        const auto mixed = EigenProblem::create(A, B);
        EXPECT_TRUE(mixed->is_mixed());
        EXPECT_EQ(mixed->constraint_components(), std::vector<std::size_t>{0});

        EigenSolver Sm(PETSC_COMM_WORLD, {.count = 6, .target = -1});
        Sm.set_problem(mixed);
        Sm.solve();
        EXPECT_TRUE(Sm.result().mixed);
        EXPECT_EQ(Sm.result().solver_size, N * N);

        EigenSolver Sp(PETSC_COMM_WORLD, {.count = 6, .target = -1});
        Sp.set_problem(EigenProblem::create(W2 * D * weight_op(V1, true) * transpose(D) * W2, W2));
        Sp.solve();

        std::vector<Real> want = box_spectrum(2, axis_spectrum(periodic ? Axis::Periodic : Axis::Neumann, N, true));
        std::size_t w = 6;
        while (w < want.size() && want[w] - want[5] < 1e-8 * want[5]) ++w;
        want.resize(w);
        check_pairs(Sm, want);
        check_pairs(Sp, want);
        // The u parts of the mixed eigenvectors are W2-normalized, and
        // sigma = W1^{-1} D^T W2 u.
        for (std::size_t i = 0; i < want.size(); ++i) {
            MultiForm x(X);
            Sm.eigenvector(i, x);
            PetscScalar uu;
            Form Wu = (*W2)(x[1]);
            VecDot(x[1].global_vec(), Wu.global_vec(), &uu);
            EXPECT_NEAR(PetscRealPart(uu), 1, 1e-8);
            Form s = (*(weight_op(V1, true) * transpose(D) * W2))(x[1]);
            s.axpy(-1, x[0]);
            EXPECT_LT(s.norm_max(), 1e-8 * std::max<Real>(1, x[0].norm_max()));
        }
    }
}

TEST(EigenSolver, ProblemsAreChecked)
{
    const auto M = test::make_manifold(2, 8, true);
    const auto V0 = M->space(0, Orientation::Straight);
    const OpPtr d = ExteriorDerivative::create(V0);
    // Not square.
    EXPECT_THROW((void)EigenProblem::create(d), TypeError);
    // B on other spaces.
    EXPECT_THROW((void)EigenProblem::create(weight_op(V0), weight_op(d->range())), TypeError);
    // B with only null blocks.
    const auto X = MultiFormSpace::create({V0});
    EXPECT_THROW((void)EigenProblem::create(MultiOperator::create({{weight_op(V0)}}, X),
                                            MultiOperator::create({{nullptr}}, X, X)),
                 TypeError);
    if (!EigenSolver::available()) {
        EigenSolver S;
        EXPECT_THROW(S.set_problem(primal_zero_forms(V0)), Error);
        return;
    }
    // More pairs than values.
    EigenSolver S(PETSC_COMM_WORLD, {.count = 65, .target = -1});
    S.set_problem(primal_zero_forms(V0));
    EXPECT_THROW(S.solve(), Error);
    EXPECT_THROW((void)S.eigenvalue(0), Error);
    EigenSolver none;
    EXPECT_THROW(none.solve(), Error);
}

TEST(EigenSolver, TargetInsideTheSpectrum)
{
    SKIP_WITHOUT_SLEPC();
    // With the target between two eigenvalues (nearer the lower), the
    // nearest come first, from both sides; A - target B is indefinite.
    const PetscInt N = 16;
    const auto M = test::make_manifold(1, N, false);
    const auto V = M->space(0, Orientation::Straight)->with_essential({EssentialCondition{}});
    const std::vector<Real> mu = axis_spectrum(Axis::Dirichlet, N);
    const Real target = 0.6 * mu[4] + 0.4 * mu[5];
    EigenSolver S(PETSC_COMM_WORLD, {.count = 3, .target = target});
    S.set_problem(primal_zero_forms(V));
    S.solve();
    check_pairs(S, {mu[4], mu[5], target - mu[3] < mu[6] - target ? mu[3] : mu[6]});
}

TEST(EigenSolver, SymmetryCheckIgnoresRoundOffEntries)
{
    SKIP_WITHOUT_SLEPC();
    // The mass matrix of 1-forms with the order-6 collocation star and the Split
    // stencil stores entries at round-off size on one side of the diagonal only,
    // on the uniform-dual layout with walls. It is symmetric.
    const auto M = test::make_manifold(2, 24, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 5,
                                       stag::AxisLayout::UniformDual);
    HodgeOptions h(HodgeScheme::Collocation);
    h.order = 6;
    h.metric_stencil = MetricStencil::Split;
    const auto V = M->space(1, Orientation::Straight);
    const auto s = std::dynamic_pointer_cast<const HodgeStar>(HodgeStar::create(V, h));
    Vec signs = TopologicalPairing::signs(*V);
    Form d = V->zeros();
    VecCopy(signs, d.global_vec());
    VecDestroy(&signs);
    const OpPtr mass = diagonal(std::move(d)) * layout_identity(s->mass()->range(), V) * s->mass();
    const EigenSolverOptions o{.count = 1, .target = 0};
    EigenSolver S(PETSC_COMM_WORLD, o);
    EXPECT_NO_THROW({
        S.set_problem(EigenProblem::create(mass));
        S.solve();
    });

    // A real asymmetry is still refused: one row of a symmetric matrix scaled by 1 + 1e-6.
    const auto V0 = M->space(0, Orientation::Straight);
    const OpPtr D = ExteriorDerivative::create(V0);
    Form w = V0->zeros();
    w.fill(1);
    VecSetValue(w.global_vec(), 0, 1 + 1e-6, INSERT_VALUES);
    VecAssemblyBegin(w.global_vec());
    VecAssemblyEnd(w.global_vec());
    const OpPtr K = transpose(D) * D;
    EigenSolver T(PETSC_COMM_WORLD, o);
    const auto scaled = EigenProblem::create(diagonal(std::move(w)) * K);
    EXPECT_THROW(
        {
            T.set_problem(scaled);
            T.solve();
        },
        TypeError);
}
