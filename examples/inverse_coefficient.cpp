// An inverse problem: recover a diffusion coefficient from a solution.
//
// The state u (a primal 0-form on the unit square) solves the nonlinear
// Poisson problem
//
//     -div(c grad u) + u^3 = f,   u = g on the boundary,
//
// whose coefficient c (a 0-form too) enters through the material Hodge star
// MaterialHodgeStar (c, du) -> star_{w(c)} du. From observations d of u, the
// coefficient minimizes
//
//     j(c) = (u(c) - d, u(c) - d) / 2 + beta (grad(c - 1), grad(c - 1)) / 2.
//
// The gradient of j costs one Newton solve and one transposed linear solve.
// The residual R(u, c) is one expression graph: Newton solves R(u, c) = 0
// for u, and at the solution
//
//     R_u^T lambda = J_u          LinearSolver::solve_transpose
//     j_c = J_c - R_c^T lambda    one reverse sweep of R
//
// with R_u the Jacobian of the same graph. Nothing differentiates the
// solver: the adjoint is that of the converged residual. The script checks
// the gradient against a central difference of the whole solve, then runs
// L-BFGS in the L2 inner product of the coefficients (InnerProduct::riesz
// turns the coefficient covector j_c into a form). The data are noise-free
// and computed on the same grid, so the misfit can fall to round-off; the
// coefficient is recovered where the solution's gradient is large and
// smoothed by the regularization elsewhere.
#include <cmath>
#include <cstdio>
#include <deque>

#include <declib/declib.hpp>

using namespace declib;

namespace {

Real dot(const Form& a, const Form& b)
{
    PetscScalar s;
    VecDot(a.global_vec(), b.global_vec(), &s);
    return PetscRealPart(s);
}

struct Inverse {
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr V;                       // the state and the coefficient: primal 0-forms
    std::vector<BoundaryRegion> walls{BoundaryRegion::all()};
    Form c, g, f, d;
    Real beta = 1e-7;
    ComposedPtr R, Rall;
    ComposedFunctionalPtr J;
    std::shared_ptr<const InnerProduct> ip;

    static std::shared_ptr<const DiscreteManifold> unit_square(PetscInt N)
    {
        auto topo = stag::Topology<2>::create(
            PETSC_COMM_WORLD, {.cells = {N, N}, .boundary = {stag::Boundary::Ghosted, stag::Boundary::Ghosted}});
        return DiscreteManifold::create(topo, stag::RectilinearGeometry<2>::create(topo, {.lengths = {1.0, 1.0}}));
    }

    // Boundary values and source of u = 1 + sin(pi x) sin(pi y) / 2 + x y for c = 1.
    explicit Inverse(PetscInt N)
        : M(unit_square(N)), V(M->space(0, Orientation::Straight)), c(V->zeros()),
          g(V->from_function([](auto x, auto v) { v[0] = 1 + x[0] * x[1]; })),
          f(V->from_function([](auto x, auto v) {
              const Real s = std::sin(M_PI * x[0]) * std::sin(M_PI * x[1]);
              const Real u = 1 + 0.5 * s + x[0] * x[1];
              v[0] = M_PI * M_PI * s + u * u * u;
          })),
          d(V->zeros()), ip(InnerProduct::create(V))
    {
        VecSet(c.global_vec(), 1);
        const OpPtr d0 = ExteriorDerivative::create(V);
        const auto S = MaterialHodgeStar::create(d0->range(), V);
        const OpPtr dd = ExteriorDerivative::create(S->range()), inv = HodgeStar::create(dd->range());
        const OpPtr P = boundary_projection(V, walls);
        // The residual the solvers solve for u = g on the walls: P G(Pu + (I - P) g) + (I - P)(u - g).
        auto residual = [&](const Expr& u, const Expr& cc) {
            const Expr ue = with_essential_values(u, Expr::parameter(g, "g"), walls);
            const Expr r = -(*inv)((*dd)((*S)({cc, (*d0)(ue)}))) + ue * ue * ue - Expr::parameter(f, "f");
            const Expr ug = u - Expr::parameter(g, "g");
            return (*P)(r - ug) + ug;
        };
        const Expr u = Expr::argument(V, "u"), ca = Expr::argument(V, "c");
        R = ComposedOperator::create(residual(u, Expr::parameter(c, "c")), {u}, "residual");
        Rall = ComposedOperator::create(residual(u, ca), {u, ca}, "residual");
        const Expr ud = u - Expr::parameter(d, "d"), dc = (*d0)(ca - 1.0);
        J = ComposedFunctional::create(0.5 * inner(ud, ud) + (0.5 * beta) * inner(dc, dc), {u, ca}, "misfit");
    }

    // u(c) by Newton's method; false if it does not converge (a step too long for the line search).
    bool solve(Form& u) const
    {
        auto problem = NonlinearProblem::create(R, V->zeros());
        NonlinearSolver solver(PETSC_COMM_WORLD,
                               {.prefix = "inverse_", .rtol = 1e-12, .atol = 1e-13, .linear_rtol = 1e-12,
                                .throw_on_divergence = false});
        solver.set_problem(problem);
        VecCopy(g.global_vec(), u.global_vec());
        return solver.solve(u).converged;
    }

    Real value(const Form& u) const { return PetscRealPart(J->value(std::vector<const Form*>{&u, &c})); }

    // j(c) and its coefficient covector at the solution u.
    Real gradient(const Form& u, Form& gc) const
    {
        Form Ju = V->zeros();
        const Real j = PetscRealPart(J->covector({&u, &c}, {&Ju, &gc}));
        LinearSolver solver(PETSC_COMM_WORLD, {.prefix = "adjoint_", .rtol = 1e-12, .essential_conditions = false});
        solver.set_problem(LinearProblem::create(Rall->jacobian({&u, &c}, 0), Ju));
        Form lambda = V->zeros(), Rc = V->zeros();
        solver.solve_transpose(Ju, lambda);
        Rall->apply_jacobian_transpose({&u, &c}, {&lambda}, {nullptr, &Rc});
        gc.axpy(-1, Rc);
        return j;
    }
};

} // namespace

int main(int argc, char** argv)
{
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    bool ok = false;
    {
        Inverse P(32);
        // The data: the solution for c = 1 + a bump.
        const Form c_true = P.V->from_function([](auto x, auto v) {
            v[0] = 1 + 0.5 * std::exp(-((x[0] - 0.6) * (x[0] - 0.6) + (x[1] - 0.4) * (x[1] - 0.4)) / 0.02);
        });
        VecCopy(c_true.global_vec(), P.c.global_vec());
        Form u = P.V->zeros();
        P.solve(u);
        VecCopy(u.global_vec(), P.d.global_vec());
        VecSet(P.c.global_vec(), 1);
        auto c_error = [&] {
            Form e = P.c.copy();
            e.axpy(-1, c_true);
            return std::sqrt(PetscRealPart((*P.ip)(e, e)));
        };

        // The gradient against a central difference of the whole solve.
        P.solve(u);
        Form gc = P.V->zeros();
        Real j = P.gradient(u, gc);
        const Form dir = P.V->from_function([](auto x, auto v) { v[0] = std::sin(3 * x[0]) * std::cos(2 * x[1]); });
        const Real h = 1e-5;
        Real jp, jm;
        {
            Form uh = P.V->zeros();
            P.c.axpy(h, dir);
            P.solve(uh);
            jp = P.value(uh);
            P.c.axpy(-2 * h, dir);
            P.solve(uh);
            jm = P.value(uh);
            P.c.axpy(h, dir);
        }
        const Real fd = (jp - jm) / (2 * h), adj = dot(gc, dir);
        PetscPrintf(PETSC_COMM_WORLD, "gradient check: adjoint %.10e, central difference %.10e, relative error %.1e\n",
                    adj, fd, std::abs(adj - fd) / std::abs(fd));
        const Real j0 = j, e0 = c_error();

        // L-BFGS in the L2 inner product: r = M^{-1} j_c is the gradient as a form.
        struct Pair {
            Form s, y;
            Real rho;
        };
        std::deque<Pair> memory;
        Form r = P.ip->riesz(gc);
        PetscPrintf(PETSC_COMM_WORLD, "%4s %12s %12s %12s\n", "it", "j", "|grad j|", "|c - c_true|");
        PetscPrintf(PETSC_COMM_WORLD, "%4d %12.4e %12.4e %12.4e\n", 0, j, std::sqrt(PetscRealPart((*P.ip)(r, r))), e0);
        const int iterations = 40;
        for (int it = 1; it <= iterations; ++it) {
            // Two-loop recursion.
            Form q = r.copy();
            std::vector<Real> alpha(memory.size());
            for (std::size_t i = memory.size(); i-- > 0;) {
                alpha[i] = memory[i].rho * PetscRealPart((*P.ip)(memory[i].s, q));
                q.axpy(-alpha[i], memory[i].y);
            }
            if (!memory.empty()) {
                const auto& last = memory.back();
                q.scale(1 / (last.rho * PetscRealPart((*P.ip)(last.y, last.y))));
            }
            for (std::size_t i = 0; i < memory.size(); ++i) {
                const Real b = memory[i].rho * PetscRealPart((*P.ip)(memory[i].y, q));
                q.axpy(alpha[i] - b, memory[i].s);
            }
            q.scale(-1); // the search direction
            const Real slope = dot(gc, q);
            if (slope >= 0) {
                memory.clear();
                continue;
            }
            // Backtracking (Armijo); a first step of 1 for L-BFGS.
            const Form c_old = P.c.copy(), r_old = r.copy();
            Real t = memory.empty() ? 1 / std::sqrt(PetscRealPart((*P.ip)(r, r))) : 1;
            Real j_new = j;
            bool accepted = false;
            for (int k = 0; k < 30 && !accepted; ++k, t *= 0.5) {
                VecCopy(c_old.global_vec(), P.c.global_vec());
                P.c.axpy(t, q);
                Real cmin;
                VecMin(P.c.global_vec(), nullptr, &cmin);
                if (cmin <= 0 || !P.solve(u)) continue;
                j_new = P.value(u);
                accepted = j_new <= j + 1e-4 * t * slope;
            }
            if (!accepted) break;
            j = P.gradient(u, gc);
            r = P.ip->riesz(gc);
            Form s = P.c.copy(), y = r.copy();
            s.axpy(-1, c_old);
            y.axpy(-1, r_old);
            const Real sy = PetscRealPart((*P.ip)(s, y));
            if (sy > 0) {
                memory.push_back({std::move(s), std::move(y), 1 / sy});
                if (memory.size() > 6) memory.pop_front();
            }
            if (it % 5 == 0 || it == iterations)
                PetscPrintf(PETSC_COMM_WORLD, "%4d %12.4e %12.4e %12.4e\n", it, j,
                            std::sqrt(PetscRealPart((*P.ip)(r, r))), c_error());
        }
        const Real e1 = c_error();
        PetscPrintf(PETSC_COMM_WORLD, "misfit %.3e -> %.3e, coefficient error %.3e -> %.3e\n", j0, j, e0, e1);
        ok = std::abs(adj - fd) < 1e-5 * std::abs(fd) && j < 1e-2 * j0 && e1 < 0.25 * e0;
        if (!ok) PetscPrintf(PETSC_COMM_WORLD, "unexpected result\n");
    }
    PetscFinalize();
    return ok ? 0 : 1;
}
