// Gradients of small end-to-end problems, computed with the derivative graphs and the existing solvers and
// checked against finite differences of the whole solve: a steady nonlinear Poisson problem
// -div(c grad u) + u^3 = f with a coefficient control and one with a control of its essential (boundary) data,
// each solved by Newton's method with its adjoint from LinearSolver::solve_transpose on the converged
// Jacobian; and explicit and implicit time loops of a nonlinear diffusion with adjoint sweeps, checked against
// finite differences and against each other.
#include "operator_contract.hpp"

using namespace declib;

namespace {

// -div(c grad u) + u^3 - f on straight 0-forms, as a strong-form residual: the material star of the
// coefficient c (a 0-form on the primal complex), the dual d and the inverse star of twisted n-forms.
struct Model {
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr V, C;
    std::shared_ptr<const MaterialHodgeStar> S;
    OpPtr d0, dd, inv;
    bool periodic;
    std::vector<BoundaryRegion> walls{BoundaryRegion::all()};

    Model(int n, PetscInt N, bool per) : M(test::make_manifold(n, N, per)), periodic(per)
    {
        V = M->space(0, Orientation::Straight);
        C = V;
        d0 = ExteriorDerivative::create(V);
        S = MaterialHodgeStar::create(d0->range(), C);
        dd = ExteriorDerivative::create(S->range());
        inv = HodgeStar::create(dd->range());
    }

    // -div(c grad u).
    Expr diffusion(const Expr& u, const Expr& c) const { return -(*inv)((*dd)((*S)({c, (*d0)(u)}))); }

    // G(u, c) - f, and on a bounded grid the residual the solvers solve for u = g on the walls
    // (constrained_residual() spelled out, so that c stays a leaf): P G(Pu + (I - P) g) + (I - P)(u - g).
    Expr residual(const Expr& u, const Expr& c, const Expr& g, const Expr& f) const
    {
        if (periodic) return diffusion(u, c) + u * u * u - f;
        const Expr ue = with_essential_values(u, g, walls);
        const Expr r = diffusion(ue, c) + ue * ue * ue - f;
        const Expr ug = u - g;
        return (*boundary_projection(V, walls))(r - ug) + ug;
    }
};

Real dot(const Form& a, const Form& b)
{
    PetscScalar s;
    VecDot(a.global_vec(), b.global_vec(), &s);
    return PetscRealPart(s);
}

// A smooth positive form.
Form smooth(const SpacePtr& V, Real base, Real amp, Real phase)
{
    const int n = V->manifold().dimension();
    return test::from_components(V, [=](std::span<const Real> x, std::span<Scalar> o) {
        Real v = 1;
        for (int a = 0; a < n; ++a) v *= std::sin(2 * test::pi * x[a] + phase + 0.7 * a);
        o[0] = base + amp * v;
    });
}

// The steady problem with its observations: the misfit J(u, c, g) = (u - d, u - d) / 2 + beta (c - c0, c - c0) / 2
// at the solution u of R(u, c, g) = 0.
struct Steady {
    Model m;
    Form c, g, f, d, c0;
    Real beta = 1e-2;
    ComposedPtr R;       // R(u; c, g, f) in u: what Newton solves
    ComposedPtr Rall;    // R(u, c, g; f): its derivatives in every input
    ComposedFunctionalPtr J;

    Steady(int n, PetscInt N, bool periodic)
        : m(n, N, periodic), c(smooth(m.C, 1, 0.3, 0.2)), g(smooth(m.V, 0.5, 0.4, 1.1)), f(smooth(m.V, 1, 2, 0.5)),
          d(smooth(m.V, 0.8, 0.3, 2.0)), c0(smooth(m.C, 1, 0, 0))
    {
        const Expr u = Expr::argument(m.V, "u");
        R = ComposedOperator::create(
            m.residual(u, Expr::parameter(c, "c"), Expr::parameter(g, "g"), Expr::parameter(f, "f")), {u},
            "steady residual");
        const Expr ca = Expr::argument(m.C, "c"), ga = Expr::argument(m.V, "g");
        Rall = ComposedOperator::create(m.residual(u, ca, ga, Expr::parameter(f, "f")), {u, ca, ga},
                                        "steady residual (all inputs)");
        const Expr ud = u - Expr::parameter(d, "d"), cd = ca - Expr::parameter(c0, "c0");
        J = ComposedFunctional::create(0.5 * inner(ud, ud) + (0.5 * beta) * inner(cd, cd), {u, ca, ga});
    }

    // u(c, g) by Newton's method.
    Form solve() const
    {
        auto problem = NonlinearProblem::create(R, m.V->zeros());
        NonlinearSolverOptions o;
        o.rtol = 1e-14;
        o.atol = 1e-13;
        o.stol = 0;
        o.linear_rtol = 1e-13;
        NonlinearSolver solver(PETSC_COMM_WORLD, o);
        solver.set_problem(problem);
        Form u = g.copy();
        const auto r = solver.solve(u);
        EXPECT_TRUE(r.converged);
        return u;
    }

    Real reduced(const Form& u) const { return PetscRealPart(J->value(std::vector<const Form*>{&u, &c, &g})); }

    // The gradients of j(c, g) = J(u(c, g), c, g) as coefficient covectors: R_u^T lambda = J_u at the
    // solution (one transposed solve with the converged Jacobian), then j_c = J_c - R_c^T lambda and
    // j_g = J_g - R_g^T lambda (one reverse sweep of the residual graph).
    std::pair<Form, Form> gradient(const Form& u) const
    {
        Form Ju = m.V->zeros(), Jc = m.C->zeros(), Jg = m.V->zeros();
        (void)J->covector({&u, &c, &g}, {&Ju, &Jc, &Jg});
        const OpPtr A = Rall->jacobian({&u, &c, &g}, 0);
        LinearSolverOptions lo;
        lo.rtol = 1e-13;
        lo.essential_conditions = false;
        LinearSolver solver(PETSC_COMM_WORLD, lo);
        solver.set_problem(LinearProblem::create(A, Ju));
        Form lambda = m.V->zeros();
        EXPECT_TRUE(solver.solve_transpose(Ju, lambda).converged);
        Form Rc = m.C->zeros(), Rg = m.V->zeros();
        Rall->apply_jacobian_transpose({&u, &c, &g}, {&lambda}, {nullptr, &Rc, &Rg});
        Jc.axpy(-1, Rc);
        Jg.axpy(-1, Rg);
        return {std::move(Jc), std::move(Jg)};
    }
};

} // namespace

TEST(EndToEndGradients, SteadyCoefficientAndBoundaryControls)
{
    // The adjoint gradient of a misfit after a Newton solve against central differences of the whole solve,
    // in the coefficient (periodic and bounded grids) and in the essential data on the walls (bounded), in 1D
    // and 2D. The residual on the bounded grid is the one the solvers solve for essential conditions, with
    // u - g on the walls, so its transposed Jacobian gives the adjoint on the walls too.
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            SCOPED_TRACE(std::to_string(n) + "D " + (periodic ? "periodic" : "bounded"));
            Steady P(n, n == 1 ? 24 : 12, periodic);
            if (periodic) {
                // With c = 1 the model's diffusion is the Hodge Laplacian.
                const Expr ua = Expr::argument(P.m.V);
                Form one = P.m.C->zeros();
                VecSet(one.global_vec(), 1);
                const auto K = ComposedOperator::create(P.m.diffusion(ua, Expr::parameter(one)), {ua});
                const Form x = smooth(P.m.V, 0, 1, 0.3);
                const Form want = (*hodge_laplacian(P.m.V))(x);
                Form diff = (*K)(x);
                diff.axpy(-1, want);
                EXPECT_LT(diff.norm_max(), 1e-10 * want.norm_max());
            }
            const Form u = P.solve();
            auto [gc, gg] = P.gradient(u);
            for (int which = 0; which < (periodic ? 1 : 2); ++which) {
                SCOPED_TRACE(which == 0 ? "coefficient" : "boundary data");
                Form& control = which == 0 ? P.c : P.g;
                const Form& grad = which == 0 ? gc : gg;
                Form dir = smooth(control.space_ptr(), 0.3, 1, 0.9);
                // g enters only through its wall values (its gradient is zero elsewhere), as does the difference.
                const Real want = dot(grad, dir);
                const Real h = 1e-4;
                const Form saved = control.copy();
                control.axpy(h, dir);
                const Real jp = P.reduced(P.solve());
                control.axpy(-2 * h, dir);
                const Real jm = P.reduced(P.solve());
                VecCopy(saved.global_vec(), control.global_vec());
                const Real fd = (jp - jm) / (2 * h);
                EXPECT_NEAR(want, fd, 1e-6 * std::abs(fd)) << "fd " << fd << ", adjoint " << want;
                EXPECT_GT(std::abs(want), 1e-6);
            }
        }
}

namespace {

// u_t = -G(u, c), G(u, c) = -div(c grad u) + u^3 on a periodic grid, over T = steps * dt from u0, with the
// misfit J = (u(T) - d, u(T) - d) / 2: forward Euler or backward Euler (Newton at every step), the adjoint
// sweep of each scheme, and the gradients in c and u0 as coefficient covectors.
struct Loop {
    Model m;
    Form c, u0, d;
    ComposedPtr G;     // G(u; c) in u, for the implicit steps
    ComposedPtr Gall;  // G(u, c)
    ComposedFunctionalPtr J;

    Loop(int n, PetscInt N)
        : m(n, N, true), c(smooth(m.C, 1, 0.3, 0.2)), u0(smooth(m.V, 0.5, 0.8, 1.1)), d(smooth(m.V, 0.3, 0.2, 2.0))
    {
        const Expr u = Expr::argument(m.V, "u"), ca = Expr::argument(m.C, "c");
        G = ComposedOperator::create(m.diffusion(u, Expr::parameter(c, "c")) + u * u * u, {u}, "G");
        Gall = ComposedOperator::create(m.diffusion(u, ca) + u * u * u, {u, ca}, "G");
        const Expr ud = u - Expr::parameter(d, "d");
        J = ComposedFunctional::create(0.5 * inner(ud, ud), {u});
    }

    // The trajectory u_0 .. u_steps.
    std::vector<Form> run(bool implicit, Real dt, int steps) const
    {
        std::vector<Form> u;
        u.push_back(u0.copy());
        if (!implicit) {
            for (int k = 0; k < steps; ++k) {
                Form next = u.back().copy();
                next.axpy(-dt, (*G)(u.back()));
                u.push_back(std::move(next));
            }
            return u;
        }
        // u_{k+1} + dt G(u_{k+1}) = u_k.
        Form rhs = u0.copy();
        auto problem = NonlinearProblem::create(G, rhs);
        problem->set_coefficients(1, dt);
        NonlinearSolverOptions o;
        o.rtol = 1e-14;
        o.atol = 1e-14;
        o.stol = 0;
        o.linear_rtol = 1e-14;
        NonlinearSolver solver(PETSC_COMM_WORLD, o);
        solver.set_problem(problem);
        for (int k = 0; k < steps; ++k) {
            VecCopy(u.back().global_vec(), problem->rhs()[0].global_vec());
            Form next = u.back().copy();
            EXPECT_TRUE(solver.solve(next).converged);
            u.push_back(std::move(next));
        }
        return u;
    }

    Real misfit(bool implicit, Real dt, int steps) const { return PetscRealPart(J->value(run(implicit, dt, steps).back())); }

    // The gradients (in c, in u0) of the discrete misfit, by the adjoint of the scheme's own steps:
    // explicit, lambda_k = (I - dt G_u(u_k))^T lambda_{k+1}, j_c -= dt G_c(u_k)^T lambda_{k+1};
    // implicit, (I + dt G_u(u_{k+1}))^T mu = lambda_{k+1} (a transposed solve), lambda_k = mu,
    // j_c -= dt G_c(u_{k+1})^T mu.
    std::pair<Form, Form> gradient(bool implicit, Real dt, int steps) const
    {
        const std::vector<Form> u = run(implicit, dt, steps);
        Form lambda = m.V->zeros(), gc = m.C->zeros();
        (void)J->covector({&u.back()}, {&lambda});
        Form at = m.V->zeros(), zu = m.V->zeros(), zc = m.C->zeros();
        std::unique_ptr<LinearSolver> solver;
        if (implicit) {
            const OpPtr A = identity(m.V) + dt * Gall->jacobian({&at, &c}, 0);
            LinearSolverOptions lo;
            lo.rtol = 1e-12;
            lo.max_it = 200;
            solver = std::make_unique<LinearSolver>(PETSC_COMM_WORLD, lo);
            solver->set_problem(LinearProblem::create(A, lambda));
        }
        for (int k = steps - 1; k >= 0; --k) {
            if (!implicit) {
                VecCopy(u[k].global_vec(), at.global_vec());
                Gall->apply_jacobian_transpose({&at, &c}, {&lambda}, {&zu, &zc});
                lambda.axpy(-dt, zu);
            } else {
                VecCopy(u[k + 1].global_vec(), at.global_vec());
                Form mu = m.V->zeros();
                EXPECT_TRUE(solver->solve_transpose(lambda, mu).converged);
                Gall->apply_jacobian_transpose({&at, &c}, {&mu}, {nullptr, &zc});
                VecCopy(mu.global_vec(), lambda.global_vec());
            }
            gc.axpy(-dt, zc);
        }
        return {std::move(gc), std::move(lambda)};
    }
};

} // namespace

TEST(EndToEndGradients, ExplicitAndImplicitTimeLoops)
{
    // The adjoint sweeps of forward and backward Euler give the gradients of their discrete misfits in the
    // coefficient and in the initial state, as central differences of the whole runs say (1D and 2D). Both
    // discretize the gradient of the same continuous misfit, so they agree to first order in the time step:
    // halving dt halves their difference.
    for (int n = 1; n <= 2; ++n) {
        SCOPED_TRACE(std::to_string(n) + "D");
        Loop L(n, n == 1 ? 16 : 8);
        const Real T = 0.05;
        const int steps = 50;
        const Real dt = T / steps;
        const Form dc = smooth(L.m.C, 0.2, 1, 0.9), du = smooth(L.m.V, -0.1, 1, 0.4);
        Real dir[2][2];  // [implicit][control]
        for (bool implicit : {false, true}) {
            SCOPED_TRACE(implicit ? "backward Euler" : "forward Euler");
            auto [gc, gu] = L.gradient(implicit, dt, steps);
            for (int which = 0; which < 2; ++which) {
                SCOPED_TRACE(which == 0 ? "coefficient" : "initial state");
                Form& control = which == 0 ? L.c : L.u0;
                const Form& v = which == 0 ? dc : du;
                const Real want = dot(which == 0 ? gc : gu, v);
                const Real h = 1e-4;
                const Form saved = control.copy();
                control.axpy(h, v);
                const Real jp = L.misfit(implicit, dt, steps);
                control.axpy(-2 * h, v);
                const Real jm = L.misfit(implicit, dt, steps);
                VecCopy(saved.global_vec(), control.global_vec());
                const Real fd = (jp - jm) / (2 * h);
                EXPECT_NEAR(want, fd, 1e-6 * std::abs(fd)) << "fd " << fd << ", adjoint " << want;
                EXPECT_GT(std::abs(want), 1e-6);
                dir[implicit][which] = want;
            }
        }
        // Against each other: the difference is O(dt).
        auto [gc2e, gu2e] = L.gradient(false, dt / 2, 2 * steps);
        auto [gc2i, gu2i] = L.gradient(true, dt / 2, 2 * steps);
        for (int which = 0; which < 2; ++which) {
            SCOPED_TRACE(which == 0 ? "coefficient" : "initial state");
            const Form& v = which == 0 ? dc : du;
            const Real coarse = std::abs(dir[1][which] - dir[0][which]);
            const Real fine = std::abs(dot(which == 0 ? gc2i : gu2i, v) - dot(which == 0 ? gc2e : gu2e, v));
            EXPECT_LT(coarse, 0.2 * std::abs(dir[0][which]));
            EXPECT_NEAR(coarse / fine, 2, 0.3) << "difference " << coarse << " at dt, " << fine << " at dt / 2";
        }
    }
}
