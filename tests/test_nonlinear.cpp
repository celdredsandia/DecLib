#include "common.hpp"
#include "operator_contract.hpp"

#define ASSERT_PETSC(call) EXPECT_EQ((call), PETSC_SUCCESS)

using namespace declib;

namespace {

// F(u) = L u + u^3 on primal 0-forms, with the cube taken pointwise through
// the cup product of 0-forms.
class CubicReaction final : public NonlinearOperator {
public:
    explicit CubicReaction(SpacePtr V)
        : V_(std::move(V)), L_(hodge_laplacian(V_)), w_(Wedge::create(V_, V_, CupProduct::create()))
    {
    }
    const SpacePtr& domain() const noexcept override { return V_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const Form& x, Form& y) const override
    {
        L_->apply(x, y);
        const Form x2 = (*w_)(x, x);
        y.axpy(1, (*w_)(x2, x));
    }
    OpPtr jacobian(const Form& x) const override { return std::make_shared<const Jacobian>(*this, x); }
    std::string name() const override { return "CubicReaction"; }

private:
    // DF(x) dx = L dx + 3 x^2 dx, following later changes of x.
    class Jacobian final : public LinearOperator {
    public:
        Jacobian(const CubicReaction& F, const Form& x) : F_(F), x_(&x) {}
        const SpacePtr& domain() const noexcept override { return F_.V_; }
        const SpacePtr& range() const noexcept override { return F_.V_; }
        void apply(const Form& dx, Form& y) const override
        {
            F_.L_->apply(dx, y);
            const Form x2 = (*F_.w_)(*x_, *x_);
            Form t = (*F_.w_)(x2, dx);
            y.axpy(3, t);
        }

    protected:
        PetscObjectState cache_key() const override { return x_->state(); }

    private:
        const CubicReaction& F_;
        const Form* x_;
    };

    SpacePtr V_;
    OpPtr L_;
    std::shared_ptr<const Wedge> w_;
};

// x -> M x, from V to its dual space (same layout, different type).
class MassMap final : public NonlinearOperator {
public:
    explicit MassMap(SpacePtr V) : V_(std::move(V)), W_(V_->dual_space()), M_(mass(V_)) {}
    const SpacePtr& domain() const noexcept override { return V_; }
    const SpacePtr& range() const noexcept override { return W_; }
    void apply(const Form& x, Form& y) const override { M_->apply(x, y); }
    OpPtr jacobian(const Form&) const override { return M_; }

private:
    SpacePtr V_, W_;
    OpPtr M_;
};

// E(u) = 1/2 (u, u) with the Hodge inner product; the gradient is M u.
class Energy final : public Functional {
public:
    explicit Energy(SpacePtr V) : V_(std::move(V)), M_(mass(V_)) {}
    const SpacePtr& domain() const noexcept override { return V_; }
    Scalar value(const Form& x) const override { return 0.5 * (*TopologicalPairing::create(V_))(x, (*M_)(x)); }
    void gradient(const Form& x, Form& g) const override { M_->apply(x, g); }

private:
    SpacePtr V_;
    OpPtr M_;
};

} // namespace

TEST(Nonlinear, NewtonSolvesCubicReaction)
{
    const auto M = test::make_manifold(2, 12, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto F = std::make_shared<const CubicReaction>(V);
    const Form ustar = test::from_components(V, [](std::span<const Real> x, std::span<Scalar> o) {
        o[0] = 0.5 * std::sin(2 * test::pi * x[0]) * std::cos(2 * test::pi * x[1]);
    });
    Form b = V->zeros();
    F->apply(ustar, b);
    auto problem = NonlinearProblem::create(F, b);
    EXPECT_EQ(problem->resolved_jacobian_mode(), JacobianMode::Exact);
    NonlinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-12, .atol = 1e-14, .linear_rtol = 1e-12});
    solver.set_problem(problem);
    Form u = V->zeros();
    const NonlinearSolveResult r = solver.solve(u);
    EXPECT_TRUE(r.converged);
    EXPECT_LE(r.iterations, 10);
    EXPECT_GT(r.linear_iterations, 0);
    EXPECT_LT(test::diff_max(u, ustar), 1e-8);
}

TEST(Nonlinear, ProblemChangesBetweenSolves)
{
    // Backward Euler for u' = -F(u): each step solves Y + h F(Y) = u^n with one
    // solver, the coefficients (1, h) and the right-hand side updated in the problem.
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto F = std::make_shared<const CubicReaction>(V);
    auto problem = NonlinearProblem::create(F, V->zeros());
    EXPECT_EQ(problem->sigma(), Scalar(0));
    EXPECT_EQ(problem->tau(), Scalar(1));
    EXPECT_EQ(problem->rhs().norm_max(), 0);
    const Real h = 0.01;
    problem->set_coefficients(1, h);
    NonlinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-12, .atol = 1e-14, .linear_rtol = 1e-13});
    solver.set_problem(problem);
    Form u = test::from_components(V, [](std::span<const Real> x, std::span<Scalar> o) {
        o[0] = std::sin(2 * test::pi * x[0]) * std::cos(2 * test::pi * x[1]);
    });
    for (int n = 0; n < 3; ++n) {
        problem->rhs()[0] = u.copy();
        Form Y = u.copy();
        EXPECT_TRUE(solver.solve(Y).converged) << "step " << n;
        // Y + h F(Y) - u^n = 0
        Form r = V->zeros();
        F->apply(Y, r);
        r.scale(h).axpy(1, Y).axpy(-1, u);
        EXPECT_LT(r.norm_max(), 1e-10) << "step " << n;
        MultiForm Ym(problem->domain()), rr(problem->range());
        Ym[0] = Y.copy();
        problem->residual(Ym, rr);
        EXPECT_LT(test::diff_max(rr[0], r), 1e-14);
        u = std::move(Y);
    }
    // A new step size rebuilds the Jacobian.
    problem->set_coefficients(1, 2 * h);
    problem->rhs()[0] = u.copy();
    Form Y = u.copy();
    EXPECT_TRUE(solver.solve(Y).converged);
    Form r = V->zeros();
    F->apply(Y, r);
    r.scale(2 * h).axpy(1, Y).axpy(-1, u);
    EXPECT_LT(r.norm_max(), 1e-10);
}

TEST(Nonlinear, ProblemJacobianAndChecks)
{
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto F = std::make_shared<const CubicReaction>(V);
    auto problem = NonlinearProblem::create(F, test::random_form(V));
    // DR(x) = sigma I + tau DF(x)
    problem->set_coefficients(2, -0.5);
    MultiForm x(problem->domain()), dx(problem->domain());
    x[0] = test::random_form(V);
    dx[0] = test::random_form(V);
    Form want = (*F->jacobian(x[0]))(dx[0]);
    want.scale(-0.5).axpy(2, dx[0]);
    EXPECT_LT(test::diff_max((*problem->jacobian(x))(dx)[0], want), 1e-12);
    // The right-hand side must be in the range; a shift needs domain and range of one type
    // or a shift operator.
    EXPECT_THROW((void)NonlinearProblem::create(F, V->dual_space()->zeros()), TypeError);
    const auto G = std::make_shared<const MassMap>(V);
    auto pg = NonlinearProblem::create(G, V->dual_space()->zeros());
    EXPECT_NO_THROW(pg->set_coefficients(0, 2));
    EXPECT_THROW(pg->set_coefficients(1, 2), TypeError);
    pg->set_shift_operator(mass(V));
    EXPECT_NO_THROW(pg->set_coefficients(1, 2));
    EXPECT_THROW(pg->set_shift_operator(identity(V)), TypeError);
    EXPECT_THROW(problem->set_preconditioner(mass(V)), TypeError);
}

TEST(Nonlinear, JacobianTaylorTest)
{
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const CubicReaction F(V);
    const Form x = test::random_form(V);
    const Form dx = test::random_form(V);
    const OpPtr J = F.jacobian(x);
    Real prev = 0;
    for (Real e : {1e-2, 5e-3, 2.5e-3}) {
        Form xe = x.copy();
        xe.axpy(e, dx);
        Form r = F.domain()->zeros(), fx = F.domain()->zeros();
        F.apply(xe, r);
        F.apply(x, fx);
        r.axpy(-1, fx);
        r.axpy(-e, (*J)(dx));
        const Real err = r.norm_max();
        if (prev > 0) EXPECT_NEAR(std::log2(prev / err), 2.0, 0.1);
        prev = err;
    }
}

TEST(Nonlinear, FunctionalGradientIsVariationalDerivative)
{
    const auto M = test::make_manifold(2, 6, false);
    const auto V = M->space(1, Orientation::Straight);
    const Energy E(V);
    const Form x = test::random_form(V);
    const Form dx = test::random_form(V);
    Form g = V->dual_space()->zeros();
    E.gradient(x, g);
    const Real e = 1e-6;
    Form xp = x.copy(), xm = x.copy();
    xp.axpy(e, dx);
    xm.axpy(-e, dx);
    const Scalar fd = (E.value(xp) - E.value(xm)) / (2 * e);
    const Scalar dir = (*TopologicalPairing::create(V))(dx, g);
    EXPECT_NEAR(fd, dir, 1e-6 * std::abs(dir));
    EXPECT_EQ(E.name(), "Functional");
}

namespace {

// G(u, v) = (L u + u + v, v - u^3) on V x V: the coupled reaction of the
// NonlinearSolver tests, here as a ComposedOperator to compare with.
ComposedPtr coupled_reaction(const SpacePtr& V)
{
    const Expr u = Expr::argument(V, "u"), v = Expr::argument(V, "v");
    return ComposedOperator::create({(*hodge_laplacian(V))(u) + u + v, v - u * u * u}, {u, v}, "coupled");
}

MultiForm apply_composed(const ComposedPtr& F, const MultiForm& x)
{
    MultiForm y(F->ranges());
    F->apply(x, y);
    return y;
}

// The Picard linearization [[L + I, I], [0, I]] (the cube dropped).
MultiOpPtr coupled_picard(const SpacePtr& V)
{
    return MultiOperator::create({{hodge_laplacian(V) + identity(V), identity(V)}, {nullptr, identity(V)}});
}

// The same map given by its action only, with the linearizations asked for.
NonlinearPtr coupled_from_functions(const ComposedPtr& F, bool exact, bool approximate)
{
    const auto V = F->domains()->component(0);
    NonlinearOperator::MultiFormJacobian J, P;
    if (exact) J = [F](const MultiForm& x) { return F->jacobian(x, Linearization::Exact); };
    if (approximate) {
        const MultiOpPtr picard = coupled_picard(V);
        P = [picard](const MultiForm&) { return picard; };
    }
    return NonlinearOperator::from_functions(
        F->domains(), F->ranges(), [F](const MultiForm& x, MultiForm& y) { F->apply(x, y); }, J, P,
        Structure::Nonlinear, "coupled (functions)");
}

} // namespace

TEST(NonlinearMultiForm, NewtonWithExactJacobian)
{
    for (int n = 1; n <= 3; ++n) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const auto M = test::make_manifold(n, n == 1 ? 16 : 8, true);
        const auto V = M->space(0, Orientation::Straight);
        const auto F = coupled_reaction(V);
        const auto G = coupled_from_functions(F, true, false);
        EXPECT_TRUE(G->has_exact_jacobian());
        EXPECT_TRUE(G->has_approximate_jacobian());
        EXPECT_EQ(G->structure(), Structure::Nonlinear);
        MultiForm xs(G->domains());
        xs[0] = test::random_form(V);
        xs[1] = test::random_form(V);
        const MultiForm b = (*G)(xs);
        // The action is the composed operator's.
        EXPECT_LT(test::multi_diff_max(b, apply_composed(F, xs)), 1e-14);
        auto problem = NonlinearProblem::create(G, b);
        EXPECT_EQ(problem->resolved_jacobian_mode(), JacobianMode::Exact);
        EXPECT_EQ(problem->residual_operator(), G);
        EXPECT_EQ(problem->op(), nullptr);
        NonlinearSolver solver(PETSC_COMM_WORLD, {.prefix = "mnl_", .rtol = 1e-12, .atol = 1e-13, .linear_rtol = 1e-12});
        solver.set_problem(problem);
        MultiForm x(G->domains());
        const NonlinearSolveResult r = solver.solve(x);
        EXPECT_TRUE(r.converged);
        EXPECT_LE(r.iterations, 10);
        EXPECT_LT(test::multi_diff_max(x, xs), 1e-8);
        // The composed operator's problem takes the same Newton steps.
        NonlinearSolver ref(PETSC_COMM_WORLD, {.prefix = "mnlref_", .rtol = 1e-12, .atol = 1e-13, .linear_rtol = 1e-12});
        ref.set_problem(NonlinearProblem::create(F, b));
        MultiForm y(G->domains());
        EXPECT_EQ(ref.solve(y).iterations, r.iterations);
    }
}

TEST(NonlinearMultiForm, JacobianFreeNewton)
{
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto F = coupled_reaction(V);
    MultiForm xs(F->domains());
    xs[0] = test::random_form(V);
    xs[1] = test::random_form(V);
    const MultiForm b = apply_composed(F, xs);
    for (const bool approximate : {true, false}) {
        SCOPED_TRACE(approximate ? "Picard preconditioner" : "no linearization");
        const auto G = coupled_from_functions(F, false, approximate);
        EXPECT_FALSE(G->has_exact_jacobian());
        EXPECT_EQ(G->has_approximate_jacobian(), approximate);
        auto problem = NonlinearProblem::create(G, b);
        EXPECT_EQ(problem->resolved_jacobian_mode(), JacobianMode::FiniteDifference);
        EXPECT_THROW(problem->set_jacobian(JacobianMode::Exact), TypeError);
        EXPECT_THROW(problem->set_jacobian(JacobianMode::ExactMatrixFree), TypeError);
        if (approximate) EXPECT_NO_THROW(problem->set_jacobian(JacobianMode::Approximate));
        else EXPECT_THROW(problem->set_jacobian(JacobianMode::Approximate), TypeError);
        problem->set_jacobian(JacobianMode::FiniteDifference);
        NonlinearSolver solver(PETSC_COMM_WORLD,
                               {.prefix = approximate ? "jfnkp_" : "jfnk_", .rtol = 1e-10, .atol = 1e-11, .linear_rtol = 1e-6});
        solver.set_problem(problem);
        PC pc;
        ASSERT_PETSC(KSPGetPC(solver.ksp(), &pc));
        PetscBool none;
        ASSERT_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCNONE, &none));
        EXPECT_EQ(static_cast<bool>(none), !approximate);
        MultiForm x(G->domains());
        const NonlinearSolveResult r = solver.solve(x);
        EXPECT_TRUE(r.converged);
        EXPECT_LT(test::multi_diff_max(x, xs), 1e-7);
    }
}

TEST(NonlinearMultiForm, ShiftedStageEquation)
{
    // A backward Euler stage Y - h G(Y) = u written with the problem's
    // coefficients (sigma = 1, tau = -h) on a map given by functions.
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto F = coupled_reaction(V);
    const auto G = coupled_from_functions(F, true, false);
    MultiForm u(G->domains());
    u[0] = test::random_form(V);
    u[1] = test::random_form(V);
    const Real h = 0.05;
    auto problem = NonlinearProblem::create(G, u);
    problem->set_coefficients(1, -h);
    NonlinearSolver solver(PETSC_COMM_WORLD, {.prefix = "stage_", .rtol = 1e-12, .atol = 1e-13, .linear_rtol = 1e-12});
    solver.set_problem(problem);
    MultiForm Y = u.copy();
    EXPECT_TRUE(solver.solve(Y).converged);
    MultiForm r = (*G)(Y);
    r.scale(-h);
    r.axpy(1, Y);
    r.axpy(-1, u);
    EXPECT_LT(r.norm_max(), 1e-10);
}

TEST(NonlinearMultiForm, LinearProblemFromAffineMap)
{
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const MultiOpPtr A = coupled_picard(V);
    const auto c = std::make_shared<MultiForm>(A->ranges());
    (*c)[0] = test::random_form(V);
    (*c)[1] = test::random_form(V);
    // G(x) = A x - c, so G(x) = b means A x = b + c.
    const auto affine = NonlinearOperator::from_functions(
        A->domains(), A->ranges(),
        [A, c](const MultiForm& x, MultiForm& y) {
            A->apply(x, y);
            y.axpy(-1, *c);
        },
        [A](const MultiForm&) { return A; }, {}, Structure::Affine, "affine");
    MultiForm b(A->ranges());
    b[0] = test::random_form(V);
    b[1] = test::random_form(V);
    auto problem = LinearProblem::create(affine, b);
    EXPECT_TRUE(problem->has_constant_part());
    EXPECT_EQ(problem->residual_operator(), affine);
    EXPECT_EQ(problem->composed(), nullptr);
    LinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-12});
    solver.set_problem(problem);
    MultiForm x(A->domains());
    solver.solve(x);
    MultiForm res = (*affine)(x);
    res.axpy(-1, b);
    EXPECT_LT(res.norm_max(), 1e-9 * std::max<Real>(1, b.norm_max()));
    // A linear map is its own operator.
    const auto linear = NonlinearOperator::from_functions(
        A->domains(), A->ranges(), [A](const MultiForm& x, MultiForm& y) { A->apply(x, y); },
        [A](const MultiForm&) { return A; }, {}, Structure::Linear, "linear");
    auto lp = LinearProblem::create(linear, b);
    EXPECT_FALSE(lp->has_constant_part());
    LinearSolver s2(PETSC_COMM_WORLD, {.rtol = 1e-12});
    s2.set_problem(lp);
    MultiForm y(A->domains());
    s2.solve(y);
    MultiForm res2 = (*A)(y);
    res2.axpy(-1, b);
    EXPECT_LT(res2.norm_max(), 1e-9 * std::max<Real>(1, b.norm_max()));
    // Nonlinear, or without an exact Jacobian: not a linear problem.
    const auto F = coupled_reaction(V);
    EXPECT_THROW((void)LinearProblem::create(coupled_from_functions(F, true, false), b), TypeError);
    const auto nojac = NonlinearOperator::from_functions(
        A->domains(), A->ranges(), [A](const MultiForm& x, MultiForm& y) { A->apply(x, y); }, {},
        [A](const MultiForm&) { return A; }, Structure::Linear, "no exact Jacobian");
    EXPECT_THROW((void)LinearProblem::create(nojac, b), TypeError);
}

TEST(NonlinearMultiForm, JacobiansChecksAndErrors)
{
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto F = coupled_reaction(V);
    const auto G = coupled_from_functions(F, true, true);
    MultiForm x(G->domains()), v(G->domains());
    for (std::size_t i = 0; i < 2; ++i) {
        x[i] = test::random_form(V);
        v[i] = test::random_form(V);
    }
    // Taylor remainders: second order for the derivative, first for Picard.
    const auto exact = G->check_jacobian(x, v, 1e-2, 4);
    const auto picard = G->check_jacobian(x, v, 1e-2, 4, Linearization::Approximate);
    for (std::size_t i = 1; i < exact.size(); ++i) {
        EXPECT_NEAR(std::log2(exact[i - 1] / exact[i]), 2.0, 0.1);
        EXPECT_NEAR(std::log2(picard[i - 1] / picard[i]), 1.0, 0.1);
    }
    // apply_jacobian and its transpose are the exact Jacobian's.
    MultiForm Jv(G->ranges()), want(G->ranges());
    G->apply_jacobian(x, v, Jv);
    F->apply_jacobian(x, v, want);
    EXPECT_LT(test::multi_diff_max(Jv, want), 1e-13);
    MultiForm JTv(G->domains());
    G->apply_jacobian_transpose(x, v, JTv);
    F->apply_jacobian_transpose(x, v, want);
    EXPECT_LT(test::multi_diff_max(JTv, want), 1e-13);
    // from_composed is the composed operator.
    const auto C = NonlinearOperator::from_composed(F);
    EXPECT_TRUE(C->domains()->same_type_as(*F->domains()));
    EXPECT_EQ(C->structure(), Structure::Nonlinear);
    EXPECT_TRUE(C->has_exact_jacobian());
    EXPECT_LT(test::multi_diff_max((*C)(x), apply_composed(F, x)), 1e-14);
    // Without linearizations.
    const auto bare = coupled_from_functions(F, false, false);
    EXPECT_FALSE(bare->has_approximate_jacobian());
    EXPECT_THROW((void)bare->jacobian(x), TypeError);
    EXPECT_THROW((void)bare->approximate_jacobian(x), TypeError);
    EXPECT_THROW(bare->apply_jacobian(x, v, Jv), TypeError);
    EXPECT_THROW(bare->apply_jacobian_transpose(x, v, JTv), TypeError);
    // Picard only: the exact kind is refused, the approximate one is Picard.
    const auto approx = coupled_from_functions(F, false, true);
    EXPECT_FALSE(approx->has_exact_jacobian());
    EXPECT_NO_THROW((void)approx->approximate_jacobian(x));
    // A linearization that does not map the domain to the range.
    const auto W = M->space(1, Orientation::Straight);
    const auto wrong = NonlinearOperator::from_functions(
        G->domains(), G->ranges(), [F](const MultiForm& a, MultiForm& y) { F->apply(a, y); },
        [W](const MultiForm&) { return block_diag({identity(W), identity(W)}); });
    EXPECT_THROW((void)wrong->jacobian(x), TypeError);
    EXPECT_THROW((void)NonlinearOperator::from_functions(G->domains(), G->ranges(), {}), Error);
    EXPECT_THROW((void)NonlinearOperator::from_functions(nullptr, G->ranges(), [](const MultiForm&, MultiForm&) {}),
                 Error);
    // A right-hand side outside the range; a non-square map.
    EXPECT_THROW((void)NonlinearProblem::create(G, MultiForm(MultiFormSpace::create({W, W}))), TypeError);
    const auto rect = NonlinearOperator::from_functions(
        G->domains(), MultiFormSpace::create({V}), [](const MultiForm&, MultiForm&) {});
    EXPECT_THROW((void)NonlinearProblem::create(rect, MultiForm(rect->ranges())), TypeError);
    EXPECT_THROW((void)NonlinearProblem::create(NonlinearPtr{}, MultiForm(G->ranges())), Error);
}

namespace {

// Overrides only the spaces: the defaults of apply() for forms and for
// multi-forms would call each other.
class NoAction final : public NonlinearOperator {
public:
    explicit NoAction(SpacePtr V) : V_(std::move(V)) {}
    const SpacePtr& domain() const override { return V_; }
    const SpacePtr& range() const override { return V_; }

private:
    SpacePtr V_;
};

} // namespace

TEST(NonlinearMultiForm, FormOperatorsTakeMultiForms)
{
    // An operator on forms is the one-component case of the multi-form interface.
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const NonlinearPtr F = std::make_shared<const CubicReaction>(V);
    ASSERT_EQ(F->domains()->size(), 1u);
    EXPECT_EQ(F->domains()->component(0), V);
    EXPECT_EQ(F->domains(), F->domains()); // built once
    MultiForm x(F->domains()), v(F->domains());
    x[0] = test::random_form(V);
    v[0] = test::random_form(V);
    EXPECT_LT(test::diff_max((*F)(x)[0], (*F)(x[0])), 1e-14);
    const MultiOpPtr J = F->jacobian(x);
    EXPECT_LT(test::diff_max((*J)(v)[0], (*F->jacobian(x[0]))(v[0])), 1e-13);
    EXPECT_EQ(F->structure(), Structure::Nonlinear);
    EXPECT_TRUE(F->has_approximate_jacobian());
    const auto r = F->check_jacobian(x, v, 1e-2, 3);
    EXPECT_NEAR(std::log2(r[1] / r[2]), 2.0, 0.1);
    // A multi-form problem from the operator on forms.
    const Form ustar = test::random_form(V);
    MultiForm b(F->ranges());
    b[0] = (*F)(ustar);
    auto problem = NonlinearProblem::create(F, b);
    EXPECT_FALSE(problem->is_single());
    NonlinearSolver solver(PETSC_COMM_WORLD, {.prefix = "formmulti_", .rtol = 1e-12, .atol = 1e-14, .linear_rtol = 1e-12});
    solver.set_problem(problem);
    MultiForm u(F->domains());
    u[0].fill(1); // L + 3 u^2 is singular at u = 0 on a periodic grid
    EXPECT_TRUE(solver.solve(u).converged);
    EXPECT_LT(test::diff_max(u[0], ustar), 1e-8);
    // Overriding neither form of apply() is an error, not a recursion.
    const NoAction bad(V);
    Form y = V->zeros();
    EXPECT_THROW(bad.apply(ustar, y), Error);
    EXPECT_THROW(bad.apply(x, u), Error);
}

TEST(NonlinearMultiForm, FunctionsOnForms)
{
    // -lap u + u^3 = f by functions on forms, with and without its Jacobian.
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto C = std::make_shared<const CubicReaction>(V);
    const Form ustar = test::random_form(V);
    const Form f = (*C)(ustar);
    for (const bool exact : {true, false}) {
        SCOPED_TRACE(exact ? "exact Jacobian" : "no linearization");
        const auto F = NonlinearOperator::from_functions(
            V, V, [C](const Form& x, Form& y) { C->apply(x, y); },
            exact ? NonlinearOperator::FormJacobian([C](const Form& x) { return C->jacobian(x); })
                  : NonlinearOperator::FormJacobian{},
            {}, Structure::Nonlinear, "cubic (functions)");
        EXPECT_EQ(F->domain(), V);
        EXPECT_EQ(F->has_exact_jacobian(), exact);
        EXPECT_EQ(F->has_approximate_jacobian(), exact);
        auto problem = NonlinearProblem::create(F, f);
        EXPECT_TRUE(problem->is_single());
        EXPECT_EQ(problem->resolved_jacobian_mode(), exact ? JacobianMode::Exact : JacobianMode::FiniteDifference);
        NonlinearSolver solver(PETSC_COMM_WORLD, {.prefix = exact ? "fe_" : "fn_",
                                                  .rtol = exact ? 1e-12 : 1e-10,
                                                  .atol = exact ? 1e-14 : 1e-12,
                                                  .linear_rtol = exact ? 1e-12 : 1e-6});
        solver.set_problem(problem);
        Form u = V->zeros();
        u.fill(1); // L + 3 u^2 is singular at u = 0 on a periodic grid
        EXPECT_TRUE(solver.solve(u).converged);
        EXPECT_LT(test::diff_max(u, ustar), 1e-7);
    }
    // A linear map on forms as a linear problem with a form right-hand side.
    const OpPtr A = hodge_laplacian(V) + identity(V);
    const auto L = NonlinearOperator::from_functions(
        V, V, [A](const Form& x, Form& y) { A->apply(x, y); }, [A](const Form&) { return A; }, {}, Structure::Linear,
        "linear");
    LinearSolver ls(PETSC_COMM_WORLD, {.rtol = 1e-12});
    ls.set_problem(LinearProblem::create(L, f));
    Form x = V->zeros();
    ls.solve(x);
    Form res = (*A)(x);
    res.axpy(-1, f);
    EXPECT_LT(res.norm_max(), 1e-9 * std::max<Real>(1, f.norm_max()));
}

TEST(Nonlinear, FirstJacobianAtAGivenPoint)
{
    // A Jacobian that is not defined at the zero state: set_problem() assembles
    // the first matrices at zero unless it is given a point.
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto C = std::make_shared<const CubicReaction>(V);
    const Form ustar = test::random_form(V);
    const Form f = (*C)(ustar);
    const auto F = NonlinearOperator::from_functions(
        V, V, [C](const Form& x, Form& y) { C->apply(x, y); },
        NonlinearOperator::FormJacobian([C](const Form& x) {
            if (x.norm_max() == 0) throw Error("the Jacobian is not defined at zero");
            return C->jacobian(x);
        }),
        {}, Structure::Nonlinear, "cubic away from zero");
    auto problem = NonlinearProblem::create(F, f);
    Form u = V->zeros();
    u.fill(1);
    {
        NonlinearSolver solver(PETSC_COMM_WORLD, {.prefix = "fz_"});
        EXPECT_THROW(solver.set_problem(problem), Error);
    }
    NonlinearSolver solver(PETSC_COMM_WORLD, {.prefix = "fp_", .rtol = 1e-12, .atol = 1e-14, .linear_rtol = 1e-12});
    EXPECT_THROW(solver.set_problem(problem, V->dual_space()->zeros()), TypeError);
    solver.set_problem(problem, u);
    EXPECT_TRUE(solver.solve(u).converged);
    EXPECT_LT(test::diff_max(u, ustar), 1e-7);
    // The same through a multi-form point.
    NonlinearSolver multi(PETSC_COMM_WORLD, {.prefix = "fm_", .rtol = 1e-12, .atol = 1e-14, .linear_rtol = 1e-12});
    Form w = V->zeros();
    w.fill(1);
    multi.set_problem(problem, MultiForm::view_of(problem->domain(), w.global_vec()));
    EXPECT_TRUE(multi.solve(w).converged);
    EXPECT_LT(test::diff_max(w, ustar), 1e-7);
}

TEST(NonlinearMultiForm, MultiFormOperatorsTakeForms)
{
    // An operator on one-component multi-forms acts on forms through views.
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto C = std::make_shared<const CubicReaction>(V);
    const auto W = MultiFormSpace::create({V});
    const auto F = NonlinearOperator::from_functions(
        W, W, [C](const MultiForm& x, MultiForm& y) { C->apply(x[0], y[0]); },
        [C, W](const MultiForm& x) { return MultiOperator::create({{C->jacobian(x[0])}}, W, W); });
    EXPECT_EQ(F->domain(), V);
    const Form x = test::random_form(V), v = test::random_form(V);
    EXPECT_LT(test::diff_max((*F)(x), (*C)(x)), 1e-14);
    const OpPtr J = F->jacobian(x);
    EXPECT_LT(test::diff_max((*J)(v), (*C->jacobian(x))(v)), 1e-13);
    // An operator on several forms has no single domain and takes no forms.
    const auto F2 = coupled_from_functions(coupled_reaction(V), true, false);
    EXPECT_EQ(F2->domain(), nullptr);
    Form y = V->zeros();
    EXPECT_THROW(F2->apply(x, y), TypeError);
    EXPECT_THROW((void)F2->jacobian(x), TypeError);
}

namespace {

// F(x) = h (L x + x + x^3) - b on periodic 0-forms: x - F(x) is a slowly
// contracting fixed-point map (rate about 1 - h), which Anderson accelerates.
struct SlowFixedPoint {
    SpacePtr V;
    Form ustar;
    NonlinearProblemPtr problem;
    static constexpr Real h = 1.0 / 600;

    explicit SlowFixedPoint(int n)
        : V(test::make_manifold(n, 8, true)->space(0, Orientation::Straight)),
          ustar(test::from_components(V, [](std::span<const Real> p, std::span<Scalar> o) {
              o[0] = 0.5 * std::sin(2 * test::pi * p[0]) + 0.2;
          }))
    {
        const OpPtr L = hodge_laplacian(V);
        const Expr x = Expr::argument(V, "x");
        const auto F = ComposedOperator::create(h * ((*L)(x) + x + x * x * x), {x}, "slow");
        problem = NonlinearProblem::create(F, (*F)(ustar));
    }

    NonlinearSolveResult solve(Form& u, AndersonOptions a, PetscInt max_it = 400) const
    {
        NonlinearSolver solver(PETSC_COMM_WORLD,
                               {.rtol = 1e-10, .atol = 1e-13, .stol = 0, .max_it = max_it,
                                .throw_on_divergence = false, .anderson = std::move(a)});
        solver.set_problem(problem);
        return solver.solve(u);
    }
};

} // namespace

TEST(Nonlinear, AndersonAcceleratesAFixedPointIteration)
{
    for (int n = 1; n <= 3; ++n) {
        SCOPED_TRACE("n = " + std::to_string(n));
        const SlowFixedPoint p(n);
        // Plain steps (one difference, never mixed) stall far from the solution.
        Form plain = p.V->zeros();
        const auto rp = p.solve(plain, {.depth = 1, .delay = 1000}, 200);
        EXPECT_FALSE(rp.converged);
        EXPECT_EQ(rp.iterations, 200);
        EXPECT_GT(test::diff_max(plain, p.ustar), 1e-2);
        // Anderson(5) converges.
        Form u = p.V->zeros();
        const auto r = p.solve(u, {.depth = 5});
        EXPECT_TRUE(r.converged) << r.iterations;
        EXPECT_LT(r.iterations, 200);
        EXPECT_EQ(r.rejected_steps, 0);
        EXPECT_LT(test::diff_max(u, p.ustar), 1e-6);
        // Uniform weights do not change the least-squares solution.
        auto w = std::make_shared<MultiForm>(p.problem->domain());
        VecSet(w->global_vec(), 2.0);
        Form uw = p.V->zeros();
        const auto rw = p.solve(uw, {.depth = 5, .weights = w});
        EXPECT_EQ(rw.iterations, r.iterations);
        EXPECT_LT(test::diff_max(uw, u), 1e-10);
    }
}

TEST(Nonlinear, AndersonStepCheckFallsBackToThePlainStep)
{
    const SlowFixedPoint p(2);
    Form plain = p.V->zeros();
    const auto rp = p.solve(plain, {.depth = 3, .delay = 1000}, 30);
    // A check that rejects every mix: the plain steps, with each mix counted.
    int calls = 0;
    Form u = p.V->zeros();
    const auto r = p.solve(u,
                           {.depth = 3, .delay = 2, .admissible = [&](const MultiForm& x) {
                                EXPECT_EQ(x.size(), 1u);
                                ++calls;
                                return false;
                            }},
                           30);
    EXPECT_EQ(r.iterations, rp.iterations);
    EXPECT_EQ(test::diff_max(u, plain), 0);
    EXPECT_EQ(r.rejected_steps, calls);
    EXPECT_EQ(calls, 28); // steps 3 to 30 mix: after the delay of 2, with differences from step 2 on
    // A check that bounds the iterate: every accepted mix satisfies it.
    const Real bound = 0.7;
    int rejected = 0;
    Form v = p.V->zeros();
    const auto rb = p.solve(v, {.depth = 5, .admissible = [&](const MultiForm& x) {
                                   const bool ok = x[0].norm_max() <= bound;
                                   rejected += ok ? 0 : 1;
                                   return ok;
                               }});
    EXPECT_TRUE(rb.converged);
    EXPECT_EQ(rb.rejected_steps, rejected);
    // Finishing with a plain step returns x - F(x) of the last iterate.
    Form f1 = p.V->zeros(), f2 = p.V->zeros();
    const auto r1 = p.solve(f1, {.depth = 5});
    const auto r2 = p.solve(f2, {.depth = 5, .finish_with_update = true});
    EXPECT_EQ(r1.iterations, r2.iterations);
    Form step = p.V->zeros();
    MultiForm sv = MultiForm::view_of(p.problem->domain(), step.global_vec());
    p.problem->residual(MultiForm::view_of(p.problem->domain(), f1.global_vec()), sv);
    Form want = f1.copy();
    want.axpy(-1, step);
    EXPECT_LT(test::diff_max(f2, want), 1e-14);
    EXPECT_THROW(NonlinearSolver(PETSC_COMM_WORLD, {.anderson = {.depth = -1}}), TypeError);
    EXPECT_THROW(NonlinearSolver(PETSC_COMM_WORLD, {.anderson = {.depth = 2, .damping = 0}}), TypeError);
}
