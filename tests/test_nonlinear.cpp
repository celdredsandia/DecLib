#include "common.hpp"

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
