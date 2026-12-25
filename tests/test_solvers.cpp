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
            MultiForm b(A->ranges());
            b[1] = test::random_form(A->ranges()->component(1));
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
            // The split uses the assembled Schur complement.
            PCFieldSplitSchurPreType pre;
            Mat Sp = nullptr;
            ASSERT_PETSC(PCFieldSplitGetSchurPre(pc, &pre, &Sp));
            EXPECT_EQ(pre, PC_FIELDSPLIT_SCHUR_PRE_USER);
            ASSERT_NE(Sp, nullptr);
            MultiForm x(A->domains());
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
            MultiForm y(A->domains());
            mono.solve(y);
            EXPECT_LT(test::multi_diff_max(x, y), 1e-6 * std::max<Real>(1, x.norm_max()));
        }
}

// A singular block system has a singular Schur complement: on a periodic
// grid the mixed Poisson system has the kernel (0, constants), and the
// solver gives the Schur complement the u parts of the null space, so its
// inner solve (here GMRES with algebraic multigrid) converges.
TEST(LinearSolver, SchurComplementGetsTheNullSpace)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            SCOPED_TRACE(std::to_string(n) + "D " + test::mapping_name(m));
            const auto M = test::make_manifold(n, cells(n), true, m);
            const MultiOpPtr A = mixed_poisson(M, primal_of(m));
            // A consistent right-hand side: A of a random multi-form.
            MultiForm x0(A->domains());
            x0[0] = test::random_form(A->domains()->component(0));
            x0[1] = test::random_form(A->domains()->component(1));
            const MultiForm b = (*A)(x0);
            auto problem = LinearProblem::create(A, b);
            problem->set_schur_preconditioner(schur_of(A));
            // (0, constants) is also in the kernel of the transpose.
            problem->set_null_space(NullSpace::constants(A->domains(), 1), NullSpace::constants(A->ranges(), 1));
            set_option("-sn_pc_fieldsplit_schur_fact_type", "full");
            set_option("-sn_fieldsplit_sigma_ksp_type", "preonly");
            set_option("-sn_fieldsplit_sigma_pc_type", "jacobi");
            set_option("-sn_fieldsplit_u_ksp_type", "gmres");
            set_option("-sn_fieldsplit_u_ksp_rtol", "1e-12");
            set_option("-sn_fieldsplit_u_pc_type", "gamg");
            set_option("-sn_ksp_type", "fgmres");
            LinearSolver solver(PETSC_COMM_WORLD, {.prefix = "sn_", .rtol = 1e-10, .throw_on_divergence = false});
            solver.set_problem(problem);
            for (const char* opt : {"-sn_pc_fieldsplit_schur_fact_type", "-sn_fieldsplit_sigma_ksp_type",
                                    "-sn_fieldsplit_sigma_pc_type", "-sn_fieldsplit_u_ksp_type",
                                    "-sn_fieldsplit_u_ksp_rtol", "-sn_fieldsplit_u_pc_type", "-sn_ksp_type"})
                clear_option(opt);
            // The Schur complement and its preconditioner carry the constants.
            PC pc;
            ASSERT_PETSC(KSPGetPC(solver.ksp(), &pc));
            PetscInt nsub = 0;
            KSP* sub = nullptr;
            ASSERT_PETSC(PCFieldSplitSchurGetSubKSP(pc, &nsub, &sub));
            ASSERT_EQ(nsub, 2);
            Mat S, Sp;
            ASSERT_PETSC(KSPGetOperators(sub[1], &S, &Sp));
            ASSERT_PETSC(PetscFree(sub));
            const Form one = pointwise::constant(A->domains()->component(1), 1);
            for (Mat mat : {S, Sp}) {
                MatNullSpace ns = nullptr, tns = nullptr;
                ASSERT_PETSC(MatGetNullSpace(mat, &ns));
                ASSERT_PETSC(MatGetTransposeNullSpace(mat, &tns));
                ASSERT_NE(ns, nullptr);
                ASSERT_NE(tns, nullptr);
                PetscBool has_const;
                PetscInt nvec;
                const Vec* vecs;
                ASSERT_PETSC(MatNullSpaceGetVecs(ns, &has_const, &nvec, &vecs));
                ASSERT_EQ(nvec, 1);
                Scalar c;
                ASSERT_PETSC(VecDot(vecs[0], one.global_vec(), &c));
                EXPECT_NEAR(std::abs(c), one.norm2(), 1e-10 * one.norm2());
            }
            MultiForm x(A->domains());
            const SolveResult r = solver.solve(x);
            EXPECT_TRUE(r.converged) << "reason " << r.reason << " after " << r.iterations;
            MultiForm res = (*A)(x);
            res.axpy(-1, b);
            EXPECT_LT(res.norm_max(), 1e-7 * std::max<Real>(1, b.norm_max()));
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
            MultiForm xb = test::random_multi(D->domains());
            const MultiForm bb = (*D)(xb);
            LinearSolver s5;
            s5.set_problem(LinearProblem::create(D, bb));
            MultiForm y(D->domains());
            EXPECT_FALSE(s5.solve(y).used_ksp);
            EXPECT_LT(test::multi_diff_max(y, xb), 1e-13 * std::max<Real>(1, xb.norm_max()));
            auto idm = LinearProblem::identity(D->domains());
            LinearSolver s6;
            s6.set_problem(idm);
            MultiForm z(D->domains());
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

// Problems take a LinearOperator whether it acts on forms or on multi-forms:
// a block operator passed as an OpPtr is a block system, and a one-by-one
// block operator stands for its block.
TEST(LinearSolver, BlockAndSingleOperatorsAreOneKind)
{
    const auto M = test::make_manifold(2, 8, false);
    const MultiOpPtr A = mixed_poisson(M, Orientation::Straight);
    const OpPtr Aop = A;
    MultiForm b(A->ranges());
    b[1] = test::random_form(A->ranges()->component(1));
    const LinearSolverOptions options{.prefix = "kind_", .rtol = 1e-12, .max_it = 2000, .mat_type = MATAIJ};
    // Full GMRES without a preconditioner: the same iteration for both, and no factorization package needed
    // (the saddle-point matrix has structurally missing diagonal entries, which PETSc's own LU refuses).
    set_option("-kind_ksp_type", "gmres");
    set_option("-kind_ksp_gmres_restart", "500");
    set_option("-kind_pc_type", "none");
    LinearSolver block(PETSC_COMM_WORLD, options), single(PETSC_COMM_WORLD, options);
    block.set_problem(LinearProblem::create(A, b));
    single.set_problem(LinearProblem::create(Aop, b));
    MultiForm x(A->domains()), y(A->domains());
    block.solve(x);
    single.solve(y);
    EXPECT_LT(test::multi_diff_max(x, y), 1e-10 * std::max<Real>(1, x.norm_max()));
    // A one-by-one block operator on forms.
    const auto V = M->space(0, Orientation::Twisted);
    const OpPtr L = hodge_laplacian(V) + identity(V);
    const Form f = test::random_form(V);
    LinearSolver plain(PETSC_COMM_WORLD, options), wrapped(PETSC_COMM_WORLD, options);
    plain.set_problem(LinearProblem::create(L, f));
    auto problem = LinearProblem::create(OpPtr(MultiOperator::create({{L}})), f);
    // A one-by-one preconditioner is accepted as well.
    problem->set_preconditioner(OpPtr(MultiOperator::create({{L}})));
    EXPECT_TRUE(problem->preconditioner());
    wrapped.set_problem(problem);
    Form u = V->zeros(), w = V->zeros();
    plain.solve(u);
    wrapped.solve(w);
    clear_option("-kind_ksp_type");
    clear_option("-kind_ksp_gmres_restart");
    clear_option("-kind_pc_type");
    EXPECT_LT(test::diff_max(u, w), 1e-10 * std::max<Real>(1, u.norm_max()));
    // A block operator with several components needs multi-forms.
    EXPECT_THROW((void)LinearProblem::create(Aop, b[1]), TypeError);
    // A block preconditioner on a one-form problem must match its shape.
    EXPECT_THROW(problem->set_preconditioner(Aop), TypeError);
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
    // derivative of a density, whose Jacobian is exact (the chain rule
    // through the domain-mean epsilon) but dense once assembled (the epsilon
    // couples every cell): Auto resolves to Newton with that Jacobian applied
    // matrix-free (ExactMatrixFree), preconditioned by the sparse Picard
    // Jacobian; Approximate keeps the frozen weights (Picard, linear
    // convergence) and Jacobian-free Newton-Krylov (FiniteDifference) is no
    // faster than Newton; all reach the same solution.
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
        EXPECT_TRUE(L->has_exact_jacobian());
        EXPECT_TRUE(L->has_dense_jacobian());
        {
            // The Picard Jacobian stays sparse: a few entries per row (WENO5 stencils of both upwind sides, so that
            // its pattern does not depend on the velocity), not one per cell.
            Mat A = L->approximate_jacobian(q0)->assemble(MATAIJ);
            MatInfo info;
            PetscInt rows = 0;
            ASSERT_PETSC(MatGetInfo(A, MAT_GLOBAL_SUM, &info));
            ASSERT_PETSC(MatGetSize(A, &rows, nullptr));
            EXPECT_LE(info.nz_used / double(rows), n == 1 ? 7.0 : 20.0);
            ASSERT_PETSC(MatDestroy(&A));
        }
        const Real dt = 1.0 / (n == 1 ? 24 : 12); // CFL about 1
        std::vector<Form> solutions;
        std::vector<PetscInt> iterations;
        for (JacobianMode mode : {JacobianMode::Approximate, JacobianMode::FiniteDifference, JacobianMode::Auto}) {
            auto problem = NonlinearProblem::create(L, q0);
            problem->set_coefficients(1, dt);
            problem->set_jacobian(mode);
            if (mode == JacobianMode::Auto)
                EXPECT_EQ(problem->resolved_jacobian_mode(), JacobianMode::ExactMatrixFree);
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
        EXPECT_LT(test::diff_max(solutions[0], solutions[2]), 1e-8 * q0.norm_max());
        EXPECT_LT(iterations[2], iterations[0]) << "Picard " << iterations[0] << ", Newton " << iterations[2];
        EXPECT_LE(iterations[2], iterations[1]) << "JFNK " << iterations[1] << ", Newton " << iterations[2];
    }
}

TEST(NonlinearSolver, PiecewiseNewtonOnLimitedAdvection)
{
    // A backward Euler step of h_t + d i_X h = 0 with piecewise-smooth reconstructions, solved with
    // JacobianMode::Piecewise (Newton with the active-branch Jacobian) and with Picard (the flux node linearized
    // with frozen weights): the same solution; Newton (with full steps) takes fewer steps for WENO-Z. With a
    // direct solve of the assembled Jacobian (preonly LU), each Newton step is exact although the Jacobian's
    // sparsity changes between steps (upwind sides, limiter branches), so the iterations match those of GMRES
    // to within the last step. A Lie derivative with a
    // domain-mean epsilon and the MP clip has no active-branch Jacobian and refuses the mode.
    for (int n = 1; n <= 2; ++n) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const PetscInt N = n == 1 ? 32 : 12;
        const auto M = test::make_manifold(n, N, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto V = M->space(n, Orientation::Twisted);
        auto X = std::make_shared<const Form>(test::from_components(XS, [n](std::span<const Real> x, std::span<Scalar> o) {
            for (std::size_t c = 0; c < o.size(); ++c) o[c] = 0;
            o[0] = n == 1 ? 1.0 : 1 + 0.3 * std::sin(2 * test::pi * x[1]);
            if (n == 2) o[1] = 0.5;
        }));
        const Form h0 = test::from_components(V, [n](std::span<const Real> x, std::span<Scalar> o) {
            Real pulse = 1;
            for (int a = 0; a < n; ++a) pulse *= 0.5 * (1 + std::tanh((0.2 - std::abs(x[a] - 0.5)) / 0.05));
            o[0] = 1 + 0.2 * std::sin(2 * test::pi * x[0]) + 0.5 * pulse;
        });
        const Real dt = 1.0 / N;
        for (const auto& scheme : {ExtrusionScheme::weno(5, WenoWeights::Z), ExtrusionScheme::limited()}) {
            SCOPED_TRACE(scheme->name());
            const auto I = InteriorProduct::create(XS, V, scheme);
            const Expr h = Expr::argument(V, "h");
            const Expr flux = (*I)(Expr::parameter(X), h).linearized(Linearization::Approximate);
            const auto L = ComposedOperator::create((*ExteriorDerivative::create(I->range()))(flux), {h});
            std::vector<Form> solutions;
            std::vector<PetscInt> its;
            int run = 0;
            for (const auto& [mode, direct] :
                 {std::pair{JacobianMode::Approximate, false}, std::pair{JacobianMode::Piecewise, false},
                  std::pair{JacobianMode::Piecewise, true}}) {
                const std::string prefix = "pwn" + std::to_string(n) + "_" + std::to_string(run++) + "_";
                // Newton with full steps: a backtracking line search is not reliable at the kinks of the limiter.
                if (mode == JacobianMode::Piecewise)
                    PetscOptionsSetValue(nullptr, ("-" + prefix + "snes_linesearch_type").c_str(), "basic");
                if (direct) {
                    PetscOptionsSetValue(nullptr, ("-" + prefix + "ksp_type").c_str(), "preonly");
                    PetscOptionsSetValue(nullptr, ("-" + prefix + "pc_type").c_str(), "redundant");
                    PetscOptionsSetValue(nullptr, ("-" + prefix + "redundant_pc_type").c_str(), "lu");
                }
                auto problem = NonlinearProblem::create(L, h0);
                problem->set_coefficients(1, dt);
                problem->set_jacobian(mode);
                NonlinearSolverOptions o;
                o.prefix = prefix;
                o.rtol = 1e-10;
                o.atol = 1e-12;
                o.stol = 0;
                o.max_it = 100;
                o.linear_rtol = 1e-12;
                o.mat_type = MATAIJ;
                o.throw_on_divergence = false;
                NonlinearSolver solver(PETSC_COMM_WORLD, o);
                solver.set_problem(problem, h0);
                Form x = h0.copy();
                SCOPED_TRACE(std::string(mode == JacobianMode::Approximate ? "Picard" : "Newton") +
                             (direct ? ", direct solve" : ", GMRES"));
                const NonlinearSolveResult r = solver.solve(x);
                EXPECT_TRUE(r.converged);
                Form res = (*L)(x);
                res.scale(dt).axpy(1, x).axpy(-1, h0);
                EXPECT_LT(res.norm_max(), 1e-9 * h0.norm_max());
                its.push_back(r.iterations);
                solutions.push_back(std::move(x));
            }
            EXPECT_LT(test::diff_max(solutions[0], solutions[1]), 1e-8 * h0.norm_max());
            EXPECT_LT(test::diff_max(solutions[1], solutions[2]), 1e-8 * h0.norm_max());
            EXPECT_LE(std::abs(its[1] - its[2]), 1) << "Newton with GMRES " << its[1] << ", with a direct solve " << its[2];
            if (scheme->name().find("weno") != std::string::npos)
                EXPECT_LT(its[1], its[0]) << "Picard " << its[0] << ", Newton " << its[1];
        }
        // WENO5 with its domain-mean epsilon has an exact Jacobian (the chain rule through the epsilon), and with
        // the MP clip, which picks branches, an active-branch one; on blocks next to walls the epsilon is held
        // fixed: neither.
        EXPECT_TRUE(LieDerivative::create(*X, V, ExtrusionScheme::weno(5))->has_exact_jacobian());
        ExtrusionScheme::Options mp;
        mp.reconstruction = Reconstruction::WENO;
        mp.recon.order = 5;
        mp.recon.weights = WenoWeights::JiangShu;
        mp.recon.epsilon_scale = EpsilonScale::DomainMean;
        mp.recon.monotonicity_preserving = true;
        const auto Lie = LieDerivative::create(*X, V, ExtrusionScheme::create(mp));
        EXPECT_THROW(NonlinearProblem::create(Lie, h0)->set_jacobian(JacobianMode::Exact), TypeError);
        EXPECT_NO_THROW(NonlinearProblem::create(Lie, h0)->set_jacobian(JacobianMode::Piecewise));
        const auto Mw = test::make_manifold(2, 8, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
        const auto Vw = Mw->space(2, Orientation::Twisted);
        mp.recon.monotonicity_preserving = false; // on pencils only
        mp.bound = FaceBound::Positive;
        mp.stencil = ExtrusionStencil::Block;
        const auto blocks = LieDerivative::create(test::random_form(Mw->space(1, Orientation::Twisted)), Vw,
                                                  ExtrusionScheme::create(mp));
        EXPECT_THROW(NonlinearProblem::create(blocks, Vw->zeros())->set_jacobian(JacobianMode::Piecewise), TypeError);
    }
}

TEST(NonlinearSolver, RefillsFollowPatternChanges)
{
    // Refilling a product whose factor changes its sparsity (the upwind side of an interior product flips)
    // redoes the product's symbolic phase, also for Kokkos matrices, and gives the fresh matrix. A linear
    // solver whose matrix is refilled so redoes the symbolic factorization of a direct solve (preonly LU, the
    // redundant copy of the matrix in parallel), whose nonzero state may not tell the change: both solves are
    // exact.
    for (int n = 1; n <= 2; ++n) {
        const auto M = test::make_manifold(n, n == 1 ? 12 : 8, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto V = M->space(n, Orientation::Twisted);
        Form X = test::random_form(XS);
        VecAbs(X.global_vec());
        VecShift(X.global_vec(), 0.1);
        const Form h = test::random_form(V);
        const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::upwind());
        const OpPtr J = ExteriorDerivative::create(I->range()) * I->piecewise_jacobian_right(X, h);
        for (MatType type : {MATAIJ, MATAIJKOKKOS}) {
            SCOPED_TRACE(std::to_string(n) + "D " + type);
            Mat A = J->assemble(type);
            J->assemble_into(A);
            X.scale(-1); // every upwind side flips
            ASSERT_NO_THROW(J->assemble_into(A));
            Mat fresh = J->assemble(type);
            EXPECT_LT(test::mat_diff_norm(A, fresh), 1e-12 * std::max<Real>(1, test::detail::mat_norm(fresh)));
            MatDestroy(&fresh);
            MatDestroy(&A);
        }
        SCOPED_TRACE(std::to_string(n) + "D direct solve");
        const OpPtr A = identity(V) + 0.2 * J;
        const Form b = test::random_form(V);
        const std::string prefix = "refill" + std::to_string(n) + "_";
        set_option(("-" + prefix + "ksp_type").c_str(), "preonly");
        set_option(("-" + prefix + "pc_type").c_str(), "redundant");
        set_option(("-" + prefix + "redundant_pc_type").c_str(), "lu");
        LinearSolver solver(PETSC_COMM_WORLD, {.prefix = prefix, .mat_type = MATAIJ});
        solver.set_problem(LinearProblem::create(A, b));
        for (int flip = 0; flip < 3; ++flip) {
            SCOPED_TRACE("flip " + std::to_string(flip));
            Form x = V->zeros();
            solver.solve(x);
            Form res = (*A)(x);
            res.axpy(-1, b);
            EXPECT_LT(res.norm_max(), 1e-10 * b.norm_max());
            X.scale(-1);
        }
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

namespace {

// dot(S b1, b2) - dot(b1, S^T b2) relative to the norms, for the solution map S of solver.
template <class Solve, class SolveT>
Real adjoint_gap(const Form& b1, const Form& b2, Solve solve, SolveT solve_t)
{
    Form x1 = b2.space_ptr()->zeros(), x2 = b1.space_ptr()->zeros();
    solve(b1, x1);
    solve_t(b2, x2);
    const Real lhs = test::dot(x1, b2), rhs = test::dot(b1, x2);
    return std::abs(lhs - rhs) / std::max<Real>(1e-300, x1.norm2() * b2.norm2() + b1.norm2() * x2.norm2());
}

} // namespace

TEST(LinearSolver, TransposeSolvesWithEssentialConditions)
{
    // A = L D, not symmetric, with homogeneous essential conditions: the
    // transposed solve is the adjoint of the solution map.
    for (int n = 1; n <= 3; ++n)
        for (bool matrix_free : {false, true}) {
            SCOPED_TRACE(std::to_string(n) + "D" + (matrix_free ? " matrix-free" : ""));
            const auto M = test::make_manifold(n, cells(n), false);
            const FormFunction zero = [](std::span<const Real>, std::span<Scalar> o) { o[0] = 0; };
            const auto V = M->space(0, Orientation::Straight)->with_essential({EssentialCondition{BoundaryRegion::all(), zero}});
            Form w = pointwise::constant(V, 2);
            w.axpy(0.5, test::random_form(V));
            const OpPtr A = hodge_laplacian(V) * diagonal(std::move(w));
            auto problem = LinearProblem::create(A, V->zeros());
            if (matrix_free) problem->set_preconditioner(A);
            LinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-13, .matrix_free = matrix_free});
            solver.set_problem(problem);
            const Form b1 = test::random_form(V), b2 = test::random_form(V);
            EXPECT_LT(adjoint_gap(b1, b2, [&](const Form& b, Form& x) { solver.solve(b, x); },
                                  [&](const Form& b, Form& x) { solver.solve_transpose(b, x); }),
                      1e-9);
            // The constrained values of the right-hand side are ignored, and
            // those of the solution are zero.
            IS C = MultiFormSpace::create({V})->essential_is();
            Form y = V->zeros(), z = V->zeros();
            solver.solve_transpose(b2, y);
            Form b3 = b2.copy();
            ASSERT_PETSC(VecISSet(b3.global_vec(), C, 7));
            solver.solve_transpose(b3, z);
            EXPECT_LT(test::diff_max(y, z), 1e-9 * std::max<Real>(1, y.norm_max()));
            Form yc = y.copy();
            ASSERT_PETSC(VecISSet(yc.global_vec(), C, 0));
            EXPECT_EQ(test::diff_max(y, yc), 0);
            // A^T y = b2 at the other dofs.
            Form r = V->zeros();
            A->apply_transpose(y, r);
            r.axpy(-1, b2);
            EXPECT_LT(max_outside(r, C), 1e-8 * std::max<Real>(1, b2.norm_max()));
            ISDestroy(&C);
        }
}

TEST(LinearSolver, TransposeSolvesWithNullSpacesAndBlocks)
{
    // The periodic Poisson problem, whose null spaces exchange roles.
    for (int n = 1; n <= 3; ++n) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const auto M = test::make_manifold(n, cells(n), true);
        const auto V = M->space(0, Orientation::Straight);
        const OpPtr L = hodge_laplacian(V);
        Form t = V->zeros();
        ASSERT_PETSC(VecCopy((*HodgeStar::create(V))(pointwise::constant(V, 1)).global_vec(), t.global_vec()));
        auto problem = LinearProblem::create(L, V->zeros());
        const NullSpace N = NullSpace::constants(V), T = NullSpace::from_forms(std::vector<const Form*>{&t});
        problem->set_null_space(N, T);
        LinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-12});
        solver.set_problem(problem);
        // L^T y = b - (its part along the constants), y orthogonal to star 1.
        const Form b = test::random_form(V);
        Form y = V->zeros();
        EXPECT_TRUE(solver.solve_transpose(b, y).converged);
        const Form& c = N.vectors().front()->operator[](0);
        Form want = b.copy();
        want.axpy(-test::dot(c, b), c);
        Form r = V->zeros();
        L->apply_transpose(y, r);
        EXPECT_LT(test::diff_max(r, want), 1e-8 * std::max<Real>(1, b.norm_max()));
        const Form& tn = T.vectors().front()->operator[](0);
        EXPECT_LT(std::abs(test::dot(tn, y)), 1e-8 * std::max<Real>(1, y.norm2()));
    }
    // A block system: the adjoint of the mixed Poisson solution map.
    const auto M = test::make_manifold(2, 8, false);
    const MultiOpPtr A = mixed_poisson(M, Orientation::Straight);
    LinearSolver solver(PETSC_COMM_WORLD, {.prefix = "tmixed_", .rtol = 1e-13});
    set_option("-tmixed_pc_type", "none");
    set_option("-tmixed_ksp_type", "gmres");
    set_option("-tmixed_ksp_gmres_restart", "400");
    solver.set_problem(LinearProblem::create(A, MultiForm(A->ranges())));
    const MultiForm b1 = test::random_multi(A->ranges()), b2 = test::random_multi(A->domains());
    MultiForm x1(A->domains()), x2(A->ranges());
    solver.solve(b1, x1);
    solver.solve_transpose(b2, x2);
    for (const char* o : {"-tmixed_pc_type", "-tmixed_ksp_type", "-tmixed_ksp_gmres_restart"}) clear_option(o);
    const Real lhs = x1.dot(b2), rhs = b1.dot(x2);
    EXPECT_NEAR(lhs, rhs, 1e-8 * (x1.norm2() * b2.norm2() + b1.norm2() * x2.norm2()));
    MultiForm wrong(A->ranges());
    EXPECT_THROW(solver.solve_transpose(b1, wrong), TypeError);
}

TEST(LinearSolver, RefillsInPlaceWithEssentialConditions)
{
    // As MatrixFollowsTheFrozenForm, with essential conditions: the KSP
    // keeps its matrix, which is refilled and eliminated again.
    const auto M = test::make_manifold(2, 8, false);
    const FormFunction g = [](std::span<const Real> x, std::span<Scalar> o) { o[0] = bump(2, x); };
    const auto V = M->space(0, Orientation::Straight)->with_essential({EssentialCondition{BoundaryRegion::all(), g}});
    const auto w = Wedge::create(V, V, CupProduct::create());
    Form a = pointwise::constant(V, 1);
    const OpPtr A = hodge_laplacian(V) + w->fix_left(a);
    const Form b = test::random_form(V);
    LinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-12});
    solver.set_problem(LinearProblem::create(A, b));
    Form x = V->zeros();
    solver.solve(x);
    Mat before;
    ASSERT_PETSC(KSPGetOperators(solver.ksp(), &before, nullptr));
    a.scale(3);
    Form y = V->zeros();
    solver.solve(y);
    Mat after;
    ASSERT_PETSC(KSPGetOperators(solver.ksp(), &after, nullptr));
    EXPECT_EQ(before, after);
    Form want = y.copy();
    set_essential_values(*V, want);
    EXPECT_EQ(test::diff_max(y, want), 0);
    Form res = (*A)(y);
    res.axpy(-1, b);
    IS C = MultiFormSpace::create({V})->essential_is();
    EXPECT_LT(max_outside(res, C), 1e-8 * std::max<Real>(1, b.norm_max()));
    ISDestroy(&C);
    EXPECT_GT(test::diff_max(x, y), 1e-3);
}

namespace {

// (sigma, u, T): mixed Poisson for (sigma, u), and T + u = f.
MultiOpPtr mixed_with_tracer(const std::shared_ptr<const DiscreteManifold>& M, Orientation o)
{
    const MultiOpPtr P = mixed_poisson(M, o);
    const auto Vs = P->domains()->component(0), Vu = P->domains()->component(1);
    const auto W = MultiFormSpace::create({Vs, Vu, Vu}, {"sigma", "u", "T"});
    return MultiOperator::create({{P->block(0, 0), P->block(0, 1), nullptr},
                                  {P->block(1, 0), nullptr, nullptr},
                                  {nullptr, identity(Vu), identity(Vu)}},
                                 W);
}

} // namespace

TEST(LinearSolver, NestedFieldSplits)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            SCOPED_TRACE(std::to_string(n) + "D " + test::mapping_name(m));
            const auto M = test::make_manifold(n, cells(n), false, m);
            const MultiOpPtr A = mixed_with_tracer(M, primal_of(m));
            MultiForm b(A->ranges());
            b[1] = test::random_form(A->ranges()->component(1));
            b[2] = test::random_form(A->ranges()->component(2));
            const std::vector<std::pair<const char*, const char*>> opts = {
                {"-nest_ksp_type", "fgmres"},
                {"-nest_pc_fieldsplit_type", "multiplicative"},
                {"-nest_fieldsplit_sigma_u_ksp_type", "fgmres"},
                {"-nest_fieldsplit_sigma_u_ksp_rtol", "1e-12"},
                {"-nest_fieldsplit_sigma_u_pc_fieldsplit_type", "schur"},
                {"-nest_fieldsplit_sigma_u_pc_fieldsplit_schur_fact_type", "full"},
                {"-nest_fieldsplit_sigma_u_pc_fieldsplit_schur_precondition", "selfp"},
                {"-nest_fieldsplit_sigma_u_fieldsplit_sigma_ksp_type", "preonly"},
                {"-nest_fieldsplit_sigma_u_fieldsplit_sigma_pc_type", "jacobi"},
                {"-nest_fieldsplit_sigma_u_fieldsplit_u_ksp_type", "gmres"},
                {"-nest_fieldsplit_sigma_u_fieldsplit_u_ksp_rtol", "1e-13"},
                {"-nest_fieldsplit_sigma_u_fieldsplit_u_ksp_gmres_restart", "300"},
                {"-nest_fieldsplit_sigma_u_fieldsplit_u_pc_type", "jacobi"},
                {"-nest_fieldsplit_T_ksp_type", "preonly"},
                {"-nest_fieldsplit_T_pc_type", "jacobi"},
            };
            for (const auto& [k, v] : opts) set_option(k, v);
            LinearSolver solver(PETSC_COMM_WORLD,
                                {.prefix = "nest_", .rtol = 1e-9, .field_splits = {{"sigma", "u"}, {"T"}}});
            solver.set_problem(LinearProblem::create(A, b));
            MultiForm x(A->domains());
            const SolveResult r = solver.solve(x);
            for (const auto& [k, v] : opts) clear_option(k);
            EXPECT_TRUE(r.converged);
            EXPECT_LE(r.iterations, 3);
            MultiForm res = (*A)(x);
            res.axpy(-1, b);
            EXPECT_LT(res.norm_max(), 1e-7 * std::max<Real>(1, b.norm_max()));
            // Two outer splits, the first itself split by component.
            PC pc;
            ASSERT_PETSC(KSPGetPC(solver.ksp(), &pc));
            PetscInt nsub;
            KSP* sub;
            ASSERT_PETSC(PCFieldSplitGetSubKSP(pc, &nsub, &sub));
            ASSERT_EQ(nsub, 2);
            PC inner;
            ASSERT_PETSC(KSPGetPC(sub[0], &inner));
            PetscBool split;
            ASSERT_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(inner), PCFIELDSPLIT, &split));
            EXPECT_TRUE(split);
            PetscInt ninner;
            KSP* isub;
            ASSERT_PETSC(PCFieldSplitGetSubKSP(inner, &ninner, &isub));
            EXPECT_EQ(ninner, 2);
            ASSERT_PETSC(PetscFree(isub));
            ASSERT_PETSC(PetscFree(sub));
        }
    // Groups must partition the components.
    const auto M = test::make_manifold(2, 4, false);
    const MultiOpPtr A = mixed_with_tracer(M, Orientation::Straight);
    for (const std::vector<std::vector<std::string>>& g :
         std::vector<std::vector<std::vector<std::string>>>{{{"sigma", "u"}}, {{"sigma", "u"}, {"u", "T"}}, {{"sigma", "p"}, {"u", "T"}}}) {
        LinearSolver bad(PETSC_COMM_WORLD, {.field_splits = g});
        EXPECT_THROW(bad.set_problem(LinearProblem::create(A, MultiForm(A->ranges()))), TypeError);
    }
}

TEST(LinearSolver, SchurComplementHelper)
{
    const auto M = test::make_manifold(2, 8, false);
    const MultiOpPtr A = mixed_poisson(M, Orientation::Straight);
    const OpPtr S = schur_complement(A);
    const Form v = test::random_form(S->domain());
    EXPECT_LT(test::diff_max((*S)(v), (*schur_of(A))(v)), 1e-12 * std::max<Real>(1, (*schur_of(A))(v).norm_max()));
    Mat a = S->assemble(), b = schur_of(A)->assemble();
    EXPECT_LT(test::mat_diff_norm(a, b), 1e-12 * std::max<Real>(1, test::detail::mat_norm(b)));
    MatDestroy(&a);
    MatDestroy(&b);
    // A non-diagonal first block, or not two-by-two.
    const auto V = A->domains()->component(1);
    EXPECT_THROW((void)schur_complement(MultiOperator::create({{hodge_laplacian(V)}})), TypeError);
    const auto W = MultiFormSpace::create({V, V});
    EXPECT_THROW((void)schur_complement(MultiOperator::create({{hodge_laplacian(V), identity(V)}, {identity(V), nullptr}}, W)),
                 TypeError);
}

namespace {

// The mixed form of sigma = -grad u, div sigma - k u^3 = f on the primal
// complex: [star sigma + d^dagger star u, star d sigma - k u^3].
ComposedPtr nonlinear_mixed(const std::shared_ptr<const DiscreteManifold>& M, Orientation o, Real k)
{
    const MultiOpPtr P = mixed_poisson(M, o);
    const auto Vs = P->domains()->component(0), Vu = P->domains()->component(1);
    const Expr s = Expr::argument(Vs, "sigma"), u = Expr::argument(Vu, "u");
    const OpPtr star = HodgeStar::create(Vu);
    return ComposedOperator::create({(*P->block(0, 0))(s) + (*P->block(0, 1))(u), (*P->block(1, 0))(s) - k * (*star)(u * u * u)},
                                    {s, u}, "nonlinear mixed");
}

} // namespace

TEST(NonlinearSolver, SchurPreconditionerFollowsTheIterate)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            SCOPED_TRACE(std::to_string(n) + "D " + test::mapping_name(m));
            const auto M = test::make_manifold(n, cells(n), false, m);
            const auto F = nonlinear_mixed(M, primal_of(m), 0.5);
            MultiForm xs(F->domains());
            xs[0] = test::random_form(F->domain(0));
            xs[1] = test::random_form(F->domain(1));
            MultiForm b(F->ranges());
            F->apply(xs, b);
            auto problem = NonlinearProblem::create(F, b);
            int built = 0;
            problem->set_schur_preconditioner([&](const MultiOpPtr& J) {
                ++built;
                return schur_complement(J);
            });
            // The splits carry the names of the domain's fields.
            const std::string sp = "-nlmixed_fieldsplit_" + F->domains()->name(0) + "_";
            const std::string up = "-nlmixed_fieldsplit_" + F->domains()->name(1) + "_";
            const std::vector<std::pair<std::string, std::string>> opts = {
                {"-nlmixed_ksp_type", "fgmres"},
                {"-nlmixed_pc_fieldsplit_type", "schur"},
                {"-nlmixed_pc_fieldsplit_schur_fact_type", "full"},
                {sp + "ksp_type", "preonly"},
                {sp + "pc_type", "jacobi"},
                {up + "ksp_type", "gmres"},
                {up + "ksp_rtol", "1e-13"},
                {up + "ksp_gmres_restart", "300"},
                {up + "pc_type", "jacobi"},
            };
            for (const auto& [k, v] : opts) set_option(k.c_str(), v.c_str());
            NonlinearSolver solver(PETSC_COMM_WORLD,
                                   {.prefix = "nlmixed_", .rtol = 1e-11, .atol = 1e-12, .linear_rtol = 1e-10});
            solver.set_problem(problem);
            MultiForm x(F->domains());
            const NonlinearSolveResult r = solver.solve(x);
            EXPECT_TRUE(r.converged);
            EXPECT_EQ(built, 1);
            EXPECT_LT(test::multi_diff_max(x, xs), 1e-7 * std::max<Real>(1, xs.norm_max()));
            // With the exact Schur complement, each linear solve takes one or two outer iterations.
            EXPECT_LE(r.linear_iterations, 2 * r.iterations);
            // The Schur matrix holds the Schur complement at the last iterate.
            PC pc;
            ASSERT_PETSC(KSPGetPC(solver.ksp(), &pc));
            PCFieldSplitSchurPreType type;
            Mat Sp;
            ASSERT_PETSC(PCFieldSplitGetSchurPre(pc, &type, &Sp));
            EXPECT_EQ(type, PC_FIELDSPLIT_SCHUR_PRE_USER);
            ASSERT_NE(Sp, nullptr);
            Mat want = schur_complement(problem->jacobian(x))->assemble();
            EXPECT_LT(test::mat_diff_norm(Sp, want), 1e-5 * test::detail::mat_norm(want));
            MatDestroy(&want);
            for (const auto& [k, v] : opts) clear_option(k.c_str());
        }
    const auto M = test::make_manifold(2, 4, false);
    const auto V = M->space(0, Orientation::Straight);
    auto single = NonlinearProblem::create(cubic_reaction(V), V->zeros());
    EXPECT_THROW(single->set_schur_preconditioner(schur_complement), TypeError);
}

TEST(NonlinearSolver, CoefficientChangesRefillInPlace)
{
    // M Y + tau F(Y) = M y for two step sizes tau: the solver keeps its
    // matrices and the products their symbolic phase.
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto F = cubic_reaction(V);
    Form w = pointwise::constant(V, 2);
    w.axpy(0.5, test::random_form(V));
    const OpPtr Mass = diagonal(std::move(w));
    const Form y = test::random_form(V);
    auto problem = NonlinearProblem::create(F, (*Mass)(y));
    problem->set_shift_operator(Mass);
    problem->set_coefficients(1, 0.01);
    NonlinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-12, .atol = 1e-13, .linear_rtol = 1e-12});
    solver.set_problem(problem);
    const std::size_t version = problem->version();
    Mat first = nullptr;
    for (Real tau : {0.01, 0.05, 0.2}) {
        SCOPED_TRACE(tau);
        problem->set_coefficients(1, tau);
        EXPECT_EQ(problem->version(), version);
        Form Y = y.copy();
        EXPECT_TRUE(solver.solve(Y).converged);
        Form r = (*F->as_nonlinear())(Y);
        r.scale(tau).axpy(1, (*Mass)(Y)).axpy(-1, (*Mass)(y));
        EXPECT_LT(r.norm_max(), 1e-10);
        Mat A;
        ASSERT_PETSC(SNESGetJacobian(solver.snes(), &A, nullptr, nullptr, nullptr));
        if (!first) first = A;
        EXPECT_EQ(A, first);
    }
    // The Jacobian reads the coefficients.
    const MultiForm x = test::random_multi(problem->domain());
    const MultiOpPtr J = problem->jacobian(x);
    const MultiForm v = test::random_multi(problem->domain());
    const MultiForm j1 = (*J)(v);
    problem->set_coefficients(1, 0.4);
    MultiForm j2 = (*J)(v);
    MultiForm want = (*F->jacobian(x))(v);
    want.scale(0.4);
    want[0].axpy(1, (*Mass)(v[0]));
    EXPECT_LT(test::multi_diff_max(j2, want), 1e-12 * std::max<Real>(1, want.norm_max()));
    EXPECT_GT(test::multi_diff_max(j1, j2), 1e-6);
    // Removing the shift term changes the structure.
    problem->set_coefficients(0, 1);
    EXPECT_NE(problem->version(), version);
}

TEST(NonlinearSolver, PreconditionerBuilderFollowsTheIterate)
{
    // -lap u + u^3 = f with Jacobian-free Newton-Krylov, preconditioned by
    // L + diag(3 u^2) built from the iterate.
    const auto M = test::make_manifold(2, 8, false);
    const FormFunction g = [](std::span<const Real> x, std::span<Scalar> o) { o[0] = 2 * bump(2, x); };
    const auto V = M->space(0, Orientation::Straight)->with_essential({EssentialCondition{BoundaryRegion::all(), g}});
    const auto F = cubic_reaction(V);
    const Form ustar = test::from_components(V, g);
    auto problem = NonlinearProblem::create(F, F->as_nonlinear()->operator()(ustar));
    problem->set_jacobian(JacobianMode::FiniteDifference);
    const OpPtr L = hodge_laplacian(V);
    const auto cube = PointwiseMap::power(V, 3);
    int built = 0;
    problem->set_preconditioner_builder([&](const Form& x) -> OpPtr {
        ++built;
        return L + cube->jacobian(x);
    });
    EXPECT_FALSE(problem->preconditioner());
    NonlinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-12, .atol = 1e-13, .linear_rtol = 1e-10});
    solver.set_problem(problem);
    Form u = V->zeros();
    u.fill(1);
    const NonlinearSolveResult r = solver.solve(u);
    EXPECT_TRUE(r.converged);
    EXPECT_EQ(built, 1);
    EXPECT_LT(test::diff_max(u, ustar), 1e-8 * ustar.norm_max());
    // Pmat is L + diag(3 u^2) at the last iterate, with the essential conditions eliminated.
    Mat P;
    ASSERT_PETSC(SNESGetJacobian(solver.snes(), nullptr, &P, nullptr, nullptr));
    Mat want = (L + cube->jacobian(u))->assemble();
    const MultiSpacePtr W1 = V;
    MultiForm z0(W1), z1(W1);
    apply_essential(*W1, want, z0, z1);
    EXPECT_LT(test::mat_diff_norm(P, want), 1e-5 * test::detail::mat_norm(want));
    MatDestroy(&want);
    // A fixed preconditioner replaces the builder and the other way round.
    problem->set_preconditioner(L);
    EXPECT_FALSE(problem->preconditioner_builder());
    problem->set_preconditioner_builder([&](const MultiForm& x) {
        return MultiOperator::create({{L + cube->jacobian(x[0])}}, problem->domain(), problem->range());
    });
    EXPECT_FALSE(problem->preconditioner());
    Form u2 = V->zeros();
    u2.fill(1);
    EXPECT_TRUE(solver.solve(u2).converged);
    EXPECT_LT(test::diff_max(u2, ustar), 1e-8 * ustar.norm_max());
}

TEST(NonlinearSolver, NestedFieldSplits)
{
    // (u, v, w): L u + u + v = a, v - u^3 = c, w - v = e, with (u, v) grouped.
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const Expr u = Expr::argument(V, "u"), v = Expr::argument(V, "v"), w = Expr::argument(V, "w");
    const auto F = ComposedOperator::create({(*hodge_laplacian(V))(u) + u + v, v - u * u * u, w - v}, {u, v, w});
    MultiForm xs(F->domains());
    for (std::size_t i = 0; i < 3; ++i) xs[i] = test::random_form(V);
    MultiForm b(F->ranges());
    F->apply(xs, b);
    auto problem = NonlinearProblem::create(F, b);
    NonlinearSolver solver(PETSC_COMM_WORLD, {.prefix = "nlnest_", .rtol = 1e-12, .atol = 1e-13, .linear_rtol = 1e-12,
                                              .field_splits = {{"0", "1"}, {"2"}}});
    set_option("-nlnest_ksp_type", "fgmres");
    solver.set_problem(problem);
    MultiForm x(F->domains());
    const NonlinearSolveResult r = solver.solve(x);
    clear_option("-nlnest_ksp_type");
    EXPECT_TRUE(r.converged);
    EXPECT_LT(test::multi_diff_max(x, xs), 1e-8);
    PC pc;
    ASSERT_PETSC(KSPGetPC(solver.ksp(), &pc));
    PetscInt nsub;
    KSP* sub;
    ASSERT_PETSC(PCFieldSplitGetSubKSP(pc, &nsub, &sub));
    ASSERT_EQ(nsub, 2);
    PC inner;
    ASSERT_PETSC(KSPGetPC(sub[0], &inner));
    PetscBool split;
    ASSERT_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(inner), PCFIELDSPLIT, &split));
    EXPECT_TRUE(split);
    ASSERT_PETSC(PetscFree(sub));
}
