// Linear and nonlinear problems and their solvers.
#include "operator_contract.hpp"

using namespace declib;

#define ASSERT_PETSC(call) EXPECT_EQ((call), PETSC_SUCCESS)

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

Orientation primal_of(const GridMapping& m)
{
    return m == GridMapping::straight_on_primal() ? Orientation::Straight : Orientation::Twisted;
}

PetscInt cells(int n) { return n == 1 ? 16 : n == 2 ? 8 : 4; }

// A smooth function with nonzero boundary values.
Real bump(int n, std::span<const Real> x)
{
    Real v = 1;
    for (int a = 0; a < n; ++a) v *= std::cos(test::pi * x[a]) + 2 * x[a];
    return v;
}

// -lap of bump.
Real bump_source(int n, std::span<const Real> x)
{
    Real s = 0;
    for (int a = 0; a < n; ++a) {
        Real t = test::pi * test::pi * std::cos(test::pi * x[a]);
        for (int b = 0; b < n; ++b)
            if (b != a) t *= std::cos(test::pi * x[b]) + 2 * x[b];
        s += t;
    }
    return s;
}

// The owned values of f outside the index set C, as a copy.
Real max_outside(const Form& f, IS C)
{
    Form g = f.copy();
    ASSERT_PETSC(VecISSet(g.global_vec(), C, 0));
    return g.norm_max();
}

void set_option(const char* name, const char* value) { ASSERT_PETSC(PetscOptionsSetValue(nullptr, name, value)); }
void clear_option(const char* name) { ASSERT_PETSC(PetscOptionsClearValue(nullptr, name)); }

// sigma in V_{n-1}, u in V_n: [[star, d^dagger star], [star d, 0]].
MultiOpPtr mixed_poisson(const std::shared_ptr<const DiscreteManifold>& M, Orientation o)
{
    const int n = M->dimension();
    const auto Vs = M->space(n - 1, o);
    const auto d = ExteriorDerivative::create(Vs);
    const OpPtr s0 = HodgeStar::create(Vs), s1 = HodgeStar::create(d->range());
    const auto W = MultiFormSpace::create({Vs, d->range()}, {"sigma", "u"});
    return MultiOperator::create({{s0, d->pairing_adjoint() * s1}, {s1 * d, nullptr}}, W);
}

// The exact Schur complement -A10 A00^{-1} A01 of mixed_poisson(), which the
// diagonal star lets the algebra assemble.
OpPtr schur_of(const MultiOpPtr& A)
{
    return -1.0 * (A->block(1, 0) * inverse(A->block(0, 0)) * A->block(0, 1));
}

} // namespace

TEST(LinearSolver, EssentialConditionsHoldAndTheEquationsElsewhere)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool matrix_free : {false, true}) {
                SCOPED_TRACE(std::to_string(n) + "D " + test::mapping_name(m) + (matrix_free ? " matrix-free" : ""));
                const auto M = test::make_manifold(n, cells(n), false, m);
                const FormFunction g = [n](std::span<const Real> x, std::span<Scalar> o) { o[0] = bump(n, x); };
                const auto V = M->space(0, primal_of(m))->with_essential({EssentialCondition{BoundaryRegion::all(), g}});
                const OpPtr L = hodge_laplacian(V);
                const Form b = test::random_form(V);
                auto problem = LinearProblem::create(L, b);
                if (matrix_free) problem->set_preconditioner(L);
                LinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-12, .matrix_free = matrix_free});
                solver.set_problem(problem);
                Form x = V->zeros();
                const SolveResult r = solver.solve(x);
                EXPECT_TRUE(r.converged && r.used_ksp);
                // The constrained values are the prescribed ones...
                Form want = x.copy();
                set_essential_values(*V, want);
                EXPECT_EQ(test::diff_max(x, want), 0);
                // ...and the equations hold at every other dof.
                Form res = (*L)(x);
                res.axpy(-1, b);
                IS C = MultiFormSpace::create({V})->essential_is();
                EXPECT_LT(max_outside(res, C), 1e-8 * std::max<Real>(1, b.norm_max()));
                ISDestroy(&C);
                // A second solve with a changed right-hand side.
                problem->rhs()[0].scale(2);
                Form x2 = V->zeros();
                solver.solve(x2);
                Form res2 = (*L)(x2);
                res2.axpy(-2, b);
                IS C2 = MultiFormSpace::create({V})->essential_is();
                EXPECT_LT(max_outside(res2, C2), 1e-8 * std::max<Real>(1, b.norm_max()));
                ISDestroy(&C2);
            }
}

TEST(LinearSolver, NaturalBoundaryDataIsHonoured)
{
    // -lap u = f for a 0-form on the dual complex with u = g as natural data
    // on the extended dual boundary cells: the solver moves A lift(g) to the
    // right-hand side itself, and the solution converges at second order.
    auto error = [](int n, PetscInt N) {
        const auto M = test::make_manifold(n, N, false);
        const auto V = M->space(0, Orientation::Twisted);
        const FormFunction g = [n](std::span<const Real> x, std::span<Scalar> o) { o[0] = bump(n, x); };
        const Form f = test::from_components(V, [n](std::span<const Real> x, std::span<Scalar> o) { o[0] = bump_source(n, x); });
        LinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-12});
        solver.set_problem(LinearProblem::create(hodge_laplacian(V), f));
        Form u = V->zeros();
        u.set_boundary_values(BoundaryRegion::all(), g);
        solver.solve(u);
        EXPECT_TRUE(u.has_boundary_values());
        return test::diff_max(u, test::from_components(V, g));
    };
    for (int n = 1; n <= 3; ++n) {
        const PetscInt N = n == 3 ? 8 : 16;
        const Real e1 = error(n, N), e2 = error(n, 2 * N);
        const Real rate = std::log2(e1 / e2);
        PetscPrintf(PETSC_COMM_WORLD, "  natural data %dD  error %.3e -> %.3e  rate %.2f\n", n, e1, e2, rate);
        EXPECT_GT(rate, 1.8) << n << "D errors " << e1 << " " << e2;
    }
}

TEST(LinearSolver, PeriodicPoissonWithANullSpace)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            SCOPED_TRACE(std::to_string(n) + "D " + test::mapping_name(m));
            const auto M = test::make_manifold(n, cells(n), true, m);
            const auto V = M->space(0, Orientation::Straight);
            const OpPtr L = hodge_laplacian(V);
            const auto s0 = HodgeStar::create(V);
            // A consistent right-hand side: L of a random form.
            const Form u = test::random_form(V);
            const Form b = (*L)(u);
            auto problem = LinearProblem::create(L, b);
            // The kernel is the constants; the kernel of the transpose of
            // star^-1 K is star of the constants.
            const Form one = pointwise::constant(V, 1);
            Form t = V->zeros();
            ASSERT_PETSC(VecCopy((*s0)(one).global_vec(), t.global_vec()));
            problem->set_null_space(NullSpace::constants(V), NullSpace::from_forms(std::vector<const Form*>{&t}));
            LinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-12});
            solver.set_problem(problem);
            Form x = V->zeros();
            solver.solve(x);
            // x = u up to a constant, and x has no constant component.
            Form dx = x.copy();
            dx.axpy(-1, u);
            Scalar mean;
            ASSERT_PETSC(VecSum(dx.global_vec(), &mean));
            mean /= static_cast<Real>(V->global_size());
            ASSERT_PETSC(VecShift(dx.global_vec(), -mean));
            EXPECT_LT(dx.norm_max(), 1e-8);
            Scalar s;
            ASSERT_PETSC(VecSum(x.global_vec(), &s));
            EXPECT_LT(std::abs(s), 1e-8 * static_cast<Real>(V->global_size()));
            // An inconsistent right-hand side: the transpose null space
            // projects it, so the solve still converges.
            Form b2 = b.copy();
            b2.axpy(1, one);
            Form x2 = V->zeros();
            const SolveResult r = solver.solve(b2, x2);
            EXPECT_TRUE(r.converged);
            EXPECT_LT(test::diff_max(x2, x), 1e-7);
        }
}

TEST(LinearSolver, MixedPoissonWithAnExactSchurComplement)
{
    // On the primal complex (the chain is exact there: d onto the n-forms).
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            SCOPED_TRACE(std::to_string(n) + "D " + test::mapping_name(m));
            const auto M = test::make_manifold(n, cells(n), false, m);
            const MultiOpPtr A = mixed_poisson(M, primal_of(m));
            const OpPtr S = schur_of(A);
            MultiForm b(A->range());
            b[1] = test::random_form(A->range()->component(1));
            auto problem = LinearProblem::create(A, b);
            problem->set_schur_preconditioner(S);
            set_option("-mixed_pc_fieldsplit_type", "schur");
            set_option("-mixed_pc_fieldsplit_schur_fact_type", "full");
            set_option("-mixed_fieldsplit_sigma_ksp_type", "preonly");
            set_option("-mixed_fieldsplit_sigma_pc_type", "jacobi");
            set_option("-mixed_fieldsplit_u_ksp_type", "gmres");
            set_option("-mixed_fieldsplit_u_ksp_rtol", "1e-11");
            set_option("-mixed_fieldsplit_u_ksp_gmres_restart", "300");
            set_option("-mixed_fieldsplit_u_pc_type", "jacobi");
            set_option("-mixed_ksp_type", "fgmres");
            LinearSolver solver(PETSC_COMM_WORLD, {.prefix = "mixed_", .rtol = 1e-8});
            solver.set_problem(problem);
            PC pc;
            KSPGetPC(solver.ksp(), &pc);
            PetscBool split;
            PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCFIELDSPLIT, &split);
            EXPECT_TRUE(split);
            MultiForm x(A->domain());
            const SolveResult r = solver.solve(x);
            for (const char* opt : {"-mixed_pc_fieldsplit_type", "-mixed_pc_fieldsplit_schur_fact_type",
                                    "-mixed_fieldsplit_sigma_ksp_type", "-mixed_fieldsplit_sigma_pc_type",
                                    "-mixed_fieldsplit_u_ksp_type", "-mixed_fieldsplit_u_ksp_rtol", "-mixed_fieldsplit_u_ksp_gmres_restart",
                                    "-mixed_fieldsplit_u_pc_type", "-mixed_ksp_type"})
                clear_option(opt);
            // One outer iteration with exact inner solves.
            EXPECT_EQ(r.iterations, 1);
            MultiForm res = (*A)(x);
            res.axpy(-1, b);
            EXPECT_LT(res.norm_max(), 1e-8 * std::max<Real>(1, b.norm_max()));
            // u solves the eliminated system S u = b_u.
            Form u = (*inverse(S, {.rtol = 1e-13}))(b[1]);
            EXPECT_LT(test::diff_max(x[1], u), 1e-7 * std::max<Real>(1, u.norm_max()));
            // The monolithic matrix gives the same solution.
            LinearSolver mono(PETSC_COMM_WORLD, {.prefix = "mono_", .rtol = 1e-12, .mat_type = MATAIJKOKKOS});
            set_option("-mono_pc_type", "none");
            set_option("-mono_ksp_gmres_restart", "500");
            mono.set_problem(LinearProblem::create(A, b));
            clear_option("-mono_pc_type");
            clear_option("-mono_ksp_gmres_restart");
            MultiForm y(A->domain());
            mono.solve(y);
            EXPECT_LT(test::multi_diff_max(x, y), 1e-6 * std::max<Real>(1, x.norm_max()));
        }
}

TEST(LinearSolver, IdentityAndDiagonalProblemsNeedNoKSP)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, 4, periodic);
            const auto V = M->space(0, Orientation::Straight);
            const Form b = test::random_form(V);
            // x = b.
            auto id = LinearProblem::identity(V);
            id->rhs()[0] = b.copy();
            LinearSolver s1;
            s1.set_problem(id);
            Form x = V->zeros();
            const SolveResult r1 = s1.solve(x);
            EXPECT_FALSE(r1.used_ksp);
            EXPECT_EQ(s1.ksp(), nullptr);
            EXPECT_EQ(test::diff_max(x, b), 0);
            // An identity operator takes the same path, and so does the
            // diagonal Hodge star (x = b / diag).
            LinearSolver s2;
            s2.set_problem(LinearProblem::create(identity(V), b));
            Form x2 = V->zeros();
            EXPECT_FALSE(s2.solve(x2).used_ksp);
            EXPECT_EQ(test::diff_max(x2, b), 0);
            const OpPtr star = HodgeStar::create(V);
            const Form sb = (*star)(b);
            LinearSolver s3;
            s3.set_problem(LinearProblem::create(star, sb));
            Form x3 = V->zeros();
            EXPECT_FALSE(s3.solve(x3).used_ksp);
            EXPECT_EQ(s3.ksp(), nullptr);
            EXPECT_LT(test::diff_max(x3, b), 1e-14 * std::max<Real>(1, b.norm_max()));
            // Krylov forces a KSP and agrees.
            LinearSolver s4(PETSC_COMM_WORLD, {.rtol = 1e-13, .strategy = SolverStrategy::Krylov});
            s4.set_problem(LinearProblem::create(star, sb));
            Form x4 = V->zeros();
            EXPECT_TRUE(s4.solve(x4).used_ksp);
            EXPECT_NE(s4.ksp(), nullptr);
            EXPECT_LT(test::diff_max(x4, b), 1e-10 * std::max<Real>(1, b.norm_max()));
            // Block diagonal operators of diagonal blocks, and identities on
            // multi-form spaces.
            const auto V1 = M->space(n, Orientation::Twisted);
            const MultiOpPtr D = block_diag({star, HodgeStar::create(V1)});
            MultiForm xb = test::random_multi(D->domain());
            const MultiForm bb = (*D)(xb);
            LinearSolver s5;
            s5.set_problem(LinearProblem::create(D, bb));
            MultiForm y(D->domain());
            EXPECT_FALSE(s5.solve(y).used_ksp);
            EXPECT_LT(test::multi_diff_max(y, xb), 1e-13 * std::max<Real>(1, xb.norm_max()));
            auto idm = LinearProblem::identity(D->domain());
            LinearSolver s6;
            s6.set_problem(idm);
            MultiForm z(D->domain());
            EXPECT_FALSE(s6.solve(xb, z).used_ksp);
            EXPECT_EQ(test::multi_diff_max(z, xb), 0);
            // Solving in place: x = b already.
            MultiForm w = xb.copy();
            s6.solve(w, w);
            EXPECT_EQ(test::multi_diff_max(w, xb), 0);
            if (!periodic) {
                // Essential conditions on the identity path.
                const FormFunction g = [](std::span<const Real>, std::span<Scalar> o) { o[0] = 3; };
                const auto Vc = V->with_essential({EssentialCondition{BoundaryRegion::all(), g}});
                auto ic = LinearProblem::identity(Vc);
                ic->rhs()[0] = b.copy();
                LinearSolver s7;
                s7.set_problem(ic);
                Form xc = Vc->zeros();
                s7.solve(xc);
                Form want = b.copy();
                set_essential_values(*Vc, want);
                EXPECT_EQ(test::diff_max(xc, want), 0);
            }
        }
}

TEST(LinearSolver, MatrixFollowsTheFrozenForm)
{
    // A = L + a ^ ., with a held by reference: after a changes, the solver
    // refills its matrix.
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto w = Wedge::create(V, V, CupProduct::create());
    Form a = pointwise::constant(V, 1);
    const OpPtr A = hodge_laplacian(V) + w->fix_left(a);
    const Form b = test::random_form(V);
    LinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-12});
    solver.set_problem(LinearProblem::create(A, b));
    Form x = V->zeros();
    solver.solve(x);
    a.scale(3);
    Form y = V->zeros();
    solver.solve(y);
    Form res = (*A)(y);
    res.axpy(-1, b);
    EXPECT_LT(res.norm_max(), 1e-9 * b.norm_max());
    EXPECT_GT(test::diff_max(x, y), 1e-3);
}

TEST(LinearSolver, ComposedOperators)
{
    const auto M = test::make_manifold(2, 8, false);
    const auto V = M->space(0, Orientation::Twisted);
    const OpPtr L = hodge_laplacian(V);
    const Form c = test::random_form(V);
    const Expr u = Expr::argument(V, "u");
    // Affine: G(u) = L u + c, so G(u) = b means L u = b - c.
    const auto G = ComposedOperator::create((*L)(u) + Expr::parameter(c), {u});
    ASSERT_EQ(G->structure(), Structure::Affine);
    const Form b = test::random_form(V);
    LinearSolver s1(PETSC_COMM_WORLD, {.rtol = 1e-12});
    s1.set_problem(LinearProblem::create(G, b));
    Form x = V->zeros();
    s1.solve(x);
    Form bc = b.copy();
    bc.axpy(-1, c);
    const Form want = (*inverse(L, {.rtol = 1e-12}))(bc);
    EXPECT_LT(test::diff_max(x, want), 1e-8 * std::max<Real>(1, want.norm_max()));
    // Linear, with natural data on the solution.
    const auto H = ComposedOperator::create((*L)(u) + 2.0 * u, {u});
    LinearSolver s2(PETSC_COMM_WORLD, {.rtol = 1e-12});
    s2.set_problem(LinearProblem::create(H, b));
    Form y = V->zeros();
    const FormFunction g = [](std::span<const Real> p, std::span<Scalar> o) { o[0] = 1 + p[0]; };
    y.set_boundary_values(BoundaryRegion::all(), g);
    s2.solve(y);
    Form res = (*L)(y);
    res.axpy(2, y);
    res.axpy(-1, b);
    EXPECT_LT(res.norm_max(), 1e-8 * std::max<Real>(1, b.norm_max()));
    // Not linear.
    EXPECT_THROW((void)LinearProblem::create(ComposedOperator::create(u * u, {u}), b), TypeError);
}

TEST(LinearSolver, DivergenceAndTypeErrors)
{
    const auto M = test::make_manifold(2, 8, false);
    const auto V = M->space(0, Orientation::Twisted);
    const OpPtr L = hodge_laplacian(V);
    const Form b = test::random_form(V);
    LinearSolver strict(PETSC_COMM_WORLD, {.prefix = "strict_", .rtol = 1e-14, .max_it = 1});
    strict.set_problem(LinearProblem::create(L, b));
    Form x = V->zeros();
    x.fill(1); // L + 3 I is not singular
    EXPECT_THROW(strict.solve(x), Error);
    LinearSolver lax(PETSC_COMM_WORLD, {.prefix = "lax_", .rtol = 1e-14, .max_it = 1, .throw_on_divergence = false});
    lax.set_problem(LinearProblem::create(L, b));
    const SolveResult r = lax.solve(x);
    EXPECT_FALSE(r.converged);
    EXPECT_LT(r.reason, 0);
    // Type errors.
    const auto V1 = M->space(1, Orientation::Twisted);
    EXPECT_THROW((void)LinearProblem::create(L, V1->zeros()), TypeError);
    EXPECT_THROW((void)LinearProblem::create(ExteriorDerivative::create(V), (*ExteriorDerivative::create(V))(b)), TypeError);
    auto p = LinearProblem::create(L, b);
    EXPECT_THROW(p->set_null_space(NullSpace::constants(M->space(2, Orientation::Twisted))), TypeError);
    EXPECT_THROW(p->set_schur_preconditioner(L), TypeError);
    EXPECT_THROW((void)NullSpace::constants(V1), TypeError);
    EXPECT_THROW((void)NullSpace::from_forms(std::vector<const Form*>{&b, &b}), TypeError);
    LinearSolver none;
    EXPECT_THROW(none.solve(x), Error);
}

// ---------------------------------------------------------------- nonlinear

namespace {

// -lap u + u^3 on V, as a composed operator.
ComposedPtr cubic_reaction(const SpacePtr& V)
{
    const Expr u = Expr::argument(V, "u");
    return ComposedOperator::create((*hodge_laplacian(V))(u) + u * u * u, {u}, "cubic");
}

// Residual norms of the SNES iterations.
std::vector<Real> history(SNES snes)
{
    const Real* h;
    PetscInt n;
    EXPECT_EQ(SNESGetConvergenceHistory(snes, const_cast<Real**>(&h), nullptr, &n), PETSC_SUCCESS);
    return {h, h + n};
}

} // namespace

TEST(NonlinearSolver, NewtonConvergesQuadratically)
{
    // -lap u + u^3 = f with essential conditions; f from a smooth u*, so the
    // discrete solution is u* itself.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (JacobianMode mode : {JacobianMode::Exact, JacobianMode::ExactMatrixFree, JacobianMode::FiniteDifference}) {
                SCOPED_TRACE(std::to_string(n) + "D " + test::mapping_name(m) + " mode " + std::to_string(int(mode)));
                const auto M = test::make_manifold(n, cells(n), false, m);
                const FormFunction g = [n](std::span<const Real> x, std::span<Scalar> o) { o[0] = 2 * bump(n, x); };
                const auto V = M->space(0, primal_of(m))->with_essential({EssentialCondition{BoundaryRegion::all(), g}});
                const auto F = cubic_reaction(V);
                const Form ustar = test::from_components(V, g);
                auto problem = NonlinearProblem::create(F, F->as_nonlinear()->operator()(ustar));
                EXPECT_EQ(problem->resolved_jacobian_mode(), JacobianMode::Exact);
                problem->set_jacobian(mode);
                NonlinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-13, .atol = 1e-13, .linear_rtol = 1e-13});
                solver.set_problem(problem);
                Real hist[64];
                ASSERT_PETSC(SNESSetConvergenceHistory(solver.snes(), hist, nullptr, 64, PETSC_TRUE));
                Form u = V->zeros();
                const NonlinearSolveResult r = solver.solve(u);
                EXPECT_TRUE(r.converged);
                EXPECT_LE(r.iterations, 8);
                EXPECT_LT(test::diff_max(u, ustar), 1e-9 * ustar.norm_max());
                // The essential values hold exactly.
                Form want = u.copy();
                set_essential_values(*V, want);
                EXPECT_EQ(test::diff_max(u, want), 0);
                // Quadratic convergence: once the residual is small, each
                // step squares it (relative to the first residual).
                const std::vector<Real> h = history(solver.snes());
                int quadratic = 0;
                for (std::size_t k = 1; k + 1 < h.size(); ++k)
                    if (h[k] < 1e-2 * h[0] && h[k + 1] > 1e-11 * h[0])
                        quadratic += h[k + 1] / h[0] < 10 * (h[k] / h[0]) * (h[k] / h[0]);
                EXPECT_GE(quadratic, 1) << "history of " << h.size();
            }
}

TEST(NonlinearSolver, ImplicitWenoAdvection)
{
    // One backward Euler step q + dt L_X(q) = q^n with the WENO5 Lie
    // derivative of a density: Picard (Approximate) converges linearly,
    // Jacobian-free Newton-Krylov (Auto) faster, to the same solution.
    for (int n = 1; n <= 2; ++n) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const auto M = test::make_manifold(n, n == 1 ? 24 : 12, true, GridMapping::straight_on_primal(), 1,
                                           PETSC_COMM_WORLD, 3);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const Form X = test::from_components(XS, [n](std::span<const Real> x, std::span<Scalar> o) {
            for (std::size_t c = 0; c < o.size(); ++c) o[c] = 0;
            o[0] = n == 1 ? 1.0 : std::sin(2 * test::pi * x[1]);
            if (n == 2) o[1] = 0.5;
        });
        const auto V = M->space(n, Orientation::Twisted);
        const auto L = LieDerivative::create(X, V, ExtrusionScheme::weno(5));
        const Form q0 = test::from_components(V, [n](std::span<const Real> x, std::span<Scalar> o) {
            Real r2 = 0;
            for (int a = 0; a < n; ++a) r2 += (x[a] - 0.5) * (x[a] - 0.5);
            o[0] = 1 + std::exp(-r2 / 0.02);
        });
        const Real dt = 1.0 / (n == 1 ? 24 : 12); // CFL about 1
        std::vector<Form> solutions;
        std::vector<PetscInt> iterations;
        for (JacobianMode mode : {JacobianMode::Approximate, JacobianMode::Auto}) {
            auto problem = NonlinearProblem::create(L, q0);
            problem->set_coefficients(1, dt);
            problem->set_jacobian(mode);
            if (mode == JacobianMode::Auto) EXPECT_EQ(problem->resolved_jacobian_mode(), JacobianMode::FiniteDifference);
            NonlinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-10, .atol = 1e-13, .stol = 0, .linear_rtol = 1e-10});
            solver.set_problem(problem);
            Form q = q0.copy();
            const NonlinearSolveResult r = solver.solve(q);
            EXPECT_TRUE(r.converged);
            iterations.push_back(r.iterations);
            // q + dt L(q) - q0 = 0
            Form res = (*L)(q);
            res.scale(dt).axpy(1, q).axpy(-1, q0);
            EXPECT_LT(res.norm_max(), 1e-9 * q0.norm_max());
            solutions.push_back(std::move(q));
        }
        EXPECT_LT(test::diff_max(solutions[0], solutions[1]), 1e-8 * q0.norm_max());
        EXPECT_LT(iterations[1], iterations[0]) << "Picard " << iterations[0] << ", JFNK " << iterations[1];
        // Exact Newton needs an exact Jacobian.
        auto problem = NonlinearProblem::create(L, q0);
        EXPECT_THROW(problem->set_jacobian(JacobianMode::Exact), TypeError);
    }
}

TEST(NonlinearSolver, ImplicitMidpointMatchesTheLinearStep)
{
    // The energy-conserving advection of examples/advection.cpp through a
    // NonlinearProblem (a linear operator, shifted) agrees with the inverse
    // of I + dt/2 A to round-off, and conserves the energy.
    const auto M = test::make_manifold(2, 16, true);
    const auto P = M->space(0, Orientation::Twisted);
    const Form psi = test::from_components(P, [](std::span<const Real> x, std::span<Scalar> o) {
        o[0] = std::sin(2 * test::pi * x[0]) * std::sin(2 * test::pi * x[1]) / (2 * test::pi);
    });
    const Form X = (*ExteriorDerivative::create(P))(psi);
    const auto V = M->space(0, Orientation::Straight);
    const OpPtr d = ExteriorDerivative::create(V);
    const auto ip = InteriorProduct::create(X.space_ptr(), d->range(), ExtrusionScheme::centered());
    const OpPtr K = ip->fix_left(X) * d;
    const OpPtr Mass = mass(V);
    const OpPtr A = 0.5 * (K - inverse(Mass) * K->pairing_adjoint() * Mass);
    const Real dt = 0.02;
    const OpPtr I = identity(V);
    const OpPtr step = inverse(I + (0.5 * dt) * A, {.rtol = 1e-14});
    const OpPtr rhs = I - (0.5 * dt) * A;

    Form q = test::from_components(V, [](std::span<const Real> x, std::span<Scalar> o) {
        o[0] = std::exp(-((x[0] - 0.3) * (x[0] - 0.3) + (x[1] - 0.5) * (x[1] - 0.5)) / 0.01);
    });
    Form ql = q.copy();
    auto energy = [&](const Form& f) { return 0.5 * (*TopologicalPairing::create(V))(f, (*Mass)(f)); };
    const Real e0 = energy(q);
    // Y + dt/2 A Y = q^n, then q^{n+1} = 2 Y - q^n.
    auto problem = NonlinearProblem::create(A, q);
    problem->set_coefficients(1, 0.5 * dt);
    NonlinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-14, .atol = 1e-15, .linear_rtol = 1e-14});
    solver.set_problem(problem);
    for (int s = 0; s < 5; ++s) {
        problem->rhs()[0] = q.copy();
        Form Y = q.copy();
        solver.solve(Y);
        q.scale(-1).axpy(2, Y);
        step->apply((*rhs)(ql), ql);
    }
    EXPECT_LT(test::diff_max(q, ql), 1e-11 * ql.norm_max());
    EXPECT_LT(std::abs(energy(q) - e0) / e0, 1e-11);
}

TEST(NonlinearSolver, NaturalBoundaryDataIsHonoured)
{
    // The Poisson problem of LinearSolver.NaturalBoundaryDataIsHonoured as a
    // nonlinear problem: the residual reads the natural data of the solution
    // form, and agrees with the linear solve.
    auto solve = [](int n, PetscInt N, bool nonlinear) {
        const auto M = test::make_manifold(n, N, false);
        const auto V = M->space(0, Orientation::Twisted);
        const FormFunction g = [n](std::span<const Real> x, std::span<Scalar> o) { o[0] = bump(n, x); };
        const Form f = test::from_components(V, [n](std::span<const Real> x, std::span<Scalar> o) { o[0] = bump_source(n, x); });
        Form u = V->zeros();
        u.set_boundary_values(BoundaryRegion::all(), g);
        if (nonlinear) {
            NonlinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-12, .atol = 1e-14, .linear_rtol = 1e-12});
            solver.set_problem(NonlinearProblem::create(hodge_laplacian(V), f));
            EXPECT_TRUE(solver.solve(u).converged);
        } else {
            LinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-12});
            solver.set_problem(LinearProblem::create(hodge_laplacian(V), f));
            solver.solve(u);
        }
        EXPECT_TRUE(u.has_boundary_values());
        return std::make_pair(test::diff_max(u, test::from_components(V, g)), u.copy());
    };
    for (int n = 1; n <= 3; ++n) {
        const PetscInt N = n == 3 ? 8 : 16;
        const auto [e1, u1] = solve(n, N, true);
        const auto [e2, u2] = solve(n, 2 * N, true);
        const auto [el, ul] = solve(n, N, false);
        const Real rate = std::log2(e1 / e2);
        EXPECT_GT(rate, 1.8) << n << "D errors " << e1 << " " << e2;
        Form d = u1.copy(); // the two solves have their own manifolds
        ASSERT_PETSC(VecAXPY(d.global_vec(), -1, const_cast<Form&>(ul).global_vec()));
        EXPECT_LT(d.norm_max(), 1e-8 * ul.norm_max());
    }
}

TEST(NonlinearSolver, BlockSystemWithFieldSplit)
{
    // (u, v) in V0 x V0: L u + u + v = a, v - u^3 = c (so L u + u + u^3 is
    // monotone), from a known solution.
    for (int n = 1; n <= 3; ++n) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const auto M = test::make_manifold(n, cells(n), true);
        const auto V = M->space(0, Orientation::Straight);
        const Expr u = Expr::argument(V, "u"), v = Expr::argument(V, "v");
        const auto F = ComposedOperator::create({(*hodge_laplacian(V))(u) + u + v, v - u * u * u}, {u, v}, "coupled");
        MultiForm xs(F->domains());
        xs[0] = test::random_form(V);
        xs[1] = test::random_form(V);
        MultiForm b(F->ranges());
        F->apply(xs, b);
        auto problem = NonlinearProblem::create(F, b);
        NonlinearSolver solver(PETSC_COMM_WORLD, {.prefix = "coupled_", .rtol = 1e-12, .atol = 1e-13, .linear_rtol = 1e-12});
        solver.set_problem(problem);
        PC pc;
        ASSERT_PETSC(KSPGetPC(solver.ksp(), &pc));
        PetscBool split;
        ASSERT_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCFIELDSPLIT, &split));
        EXPECT_TRUE(split);
        MultiForm x(F->domains());
        const NonlinearSolveResult r = solver.solve(x);
        EXPECT_TRUE(r.converged);
        EXPECT_LT(test::multi_diff_max(x, xs), 1e-8);
    }
}

TEST(NonlinearSolver, NullSpaceAndShiftOperator)
{
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const OpPtr L = hodge_laplacian(V);
    // A linear singular problem: one Newton step with the null spaces.
    const Form u = test::random_form(V);
    auto problem = NonlinearProblem::create(L, (*L)(u));
    Form t = V->zeros();
    ASSERT_PETSC(VecCopy((*HodgeStar::create(V))(pointwise::constant(V, 1)).global_vec(), t.global_vec()));
    problem->set_null_space(NullSpace::constants(V), NullSpace::from_forms(std::vector<const Form*>{&t}));
    NonlinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-10, .atol = 1e-12, .linear_rtol = 1e-12});
    solver.set_problem(problem);
    Form x = V->zeros();
    EXPECT_TRUE(solver.solve(x).converged);
    Form res = (*L)(x);
    res.axpy(-1, (*L)(u));
    EXPECT_LT(res.norm_max(), 1e-8 * (*L)(u).norm_max());

    // M Y + dt F(Y) = M y with a diagonal M as the shift operator and a
    // preconditioner operator that does not follow the iterate.
    const auto F = cubic_reaction(V);
    Form w = pointwise::constant(V, 2);
    w.axpy(0.5, test::random_form(V)); // positive weights
    const OpPtr Mass = diagonal(std::move(w));
    const Form y = test::random_form(V);
    auto pm = NonlinearProblem::create(F, (*Mass)(y));
    pm->set_shift_operator(Mass);
    pm->set_coefficients(1, 0.01);
    pm->set_preconditioner(Mass + 0.01 * L);
    for (JacobianMode mode : {JacobianMode::Exact, JacobianMode::Approximate, JacobianMode::FiniteDifference}) {
        pm->set_jacobian(mode);
        NonlinearSolver s(PETSC_COMM_WORLD, {.rtol = 1e-12, .atol = 1e-13, .linear_rtol = 1e-12});
        s.set_problem(pm);
        Form Y = y.copy();
        EXPECT_TRUE(s.solve(Y).converged);
        Form r = (*F->as_nonlinear())(Y);
        r.scale(0.01).axpy(1, (*Mass)(Y)).axpy(-1, (*Mass)(y));
        EXPECT_LT(r.norm_max(), 1e-10);
    }
}

TEST(NonlinearSolver, DivergenceAndErrors)
{
    const auto M = test::make_manifold(2, 8, false);
    const auto V = M->space(0, Orientation::Straight);
    const auto F = cubic_reaction(V);
    const Form b = test::random_form(V);
    auto problem = NonlinearProblem::create(F, b);
    NonlinearSolver strict(PETSC_COMM_WORLD, {.rtol = 1e-14, .atol = 1e-30, .stol = 0, .max_it = 1});
    strict.set_problem(problem);
    Form x = V->zeros();
    x.fill(1); // L + 3 I is not singular
    EXPECT_THROW(strict.solve(x), Error);
    NonlinearSolver quiet(PETSC_COMM_WORLD, {.rtol = 1e-14, .atol = 1e-30, .stol = 0, .max_it = 1, .throw_on_divergence = false});
    quiet.set_problem(problem);
    Form y = V->zeros();
    y.fill(1);
    const NonlinearSolveResult r = quiet.solve(y);
    EXPECT_FALSE(r.converged);
    EXPECT_LT(r.reason, 0);
    EXPECT_EQ(r.iterations, 1);
    NonlinearSolver unset;
    EXPECT_THROW(unset.solve(y), Error);
    Form w = test::random_form(M->space(1, Orientation::Straight));
    EXPECT_THROW(quiet.solve(w), TypeError);
    // Not square.
    const Expr a = Expr::argument(V);
    EXPECT_THROW((void)NonlinearProblem::create(ComposedOperator::create((*ExteriorDerivative::create(V))(a), {a}),
                                                M->space(1, Orientation::Straight)->zeros()),
                 TypeError);
}
