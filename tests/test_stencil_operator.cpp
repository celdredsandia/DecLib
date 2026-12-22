// StencilOperator: operators written as statements on the grid. The exterior derivative written as a
// stencil against ExteriorDerivative, the generated kernels against the host evaluator of the statements,
// the derivatives, transposes and second derivatives derived from the statements (contract, Taylor and
// adjoint tests), the structure read off the statements (linearity, dependence, piecewise inputs), reads
// beyond walls, the operator as a node of composed graphs, and refusals.
#include "operator_contract.hpp"

#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/stencil.hpp"

using namespace declib;

namespace {

const Evaluation evaluations[] = {Evaluation::PerNode, Evaluation::Compiled};

const char* evaluation_name(Evaluation e) { return e == Evaluation::Compiled ? "compiled" : "host"; }

ComposedOptions with(Evaluation e) { return ComposedOptions{e}; }

std::array<int, 3> unit(int a)
{
    std::array<int, 3> e{0, 0, 0};
    e[static_cast<std::size_t>(a)] = 1;
    return e;
}

std::string label(int n, bool periodic, test::AxisLayout layout, const std::string& what)
{
    return std::to_string(n) + "D " + test::grid_label(periodic, layout) + " " + what;
}

// d of straight 0-forms on primal vertices: (d f)(edge along a) = f(high end) - f(low end).
void d0(Stencil& s)
{
    for (int a = 0; a < s.dimension(); ++a) s.assign(1u << a, s.read(0, 0, unit(a)) - s.read(0, 0));
}

// d of straight 1-forms in 2D: (d u)(face) = u_y(x + 1) - u_y - u_x(y + 1) + u_x.
void d1_2d(Stencil& s)
{
    s.assign(3, s.read(0, 2, unit(0)) - s.read(0, 2) - s.read(0, 1, unit(1)) + s.read(0, 1));
}

// A nonlinear operator of two 0-forms u, q and a coefficient c (0-forms on primal vertices):
// y = c u exp(q(+x)) + u(-x)^3 - sin(q) / (1 + u^2) + tanh(u(+y)) q(-y) in 2D and 3D.
void nonlinear_def(Stencil& s)
{
    const auto u = s.read(0, 0), q = s.read(1, 0);
    auto y = s.coefficient(0, 0) * u * stencil_math::exp(s.read(1, 0, unit(0))) + stencil_math::pow(s.read(0, 0, {-1, 0, 0}), 3.0) -
             stencil_math::sin(q) / (1.0 + u * u);
    if (s.dimension() > 1) y += stencil_math::tanh(s.read(0, 0, unit(1))) * s.read(1, 0, {0, -1, 0});
    s.assign(0, y);
}

Form positive(const SpacePtr& V)
{
    Form c = test::random_form(V);
    VecScale(c.global_vec(), 0.5);
    VecShift(c.global_vec(), 1);
    return c;
}

// apply() of two operators agree to round-off.
void expect_same_action(const NaryOperator& A, const NaryOperator& B, const std::vector<const Form*>& x,
                        const std::string& what)
{
    Form ya = A.range()->zeros(), yb = B.range()->zeros();
    VecSet(ya.global_vec(), 7); // every value is written
    A.apply(x, ya);
    B.apply(x, yb);
    EXPECT_LT(test::diff_max(ya, yb), 1e-12 * std::max<Real>(1, yb.norm_max())) << what;
}

} // namespace

TEST(StencilOperator, ExteriorDerivativeAsAStencil)
{
    // d written as statements is ExteriorDerivative: on 0-forms in 1D to 3D and on 1-forms in 2D, periodic
    // and bounded, its action, assembly and matrix-free transpose, by the host evaluator and by generated
    // kernels; the statements read it as linear.
    for (int n = 1; n <= 3; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds) {
            const auto M = test::make_manifold(n, 4, periodic, GridMapping::straight_on_primal(), 1,
                                               PETSC_COMM_WORLD, 1, layout);
            for (int k = 0; k <= (n == 2 ? 1 : 0); ++k) {
                const auto V = M->space(k, Orientation::Straight);
                const auto W = M->space(k + 1, Orientation::Straight);
                const auto d = ExteriorDerivative::create(V);
                for (Evaluation e : evaluations) {
                    const std::string w = label(n, periodic, layout, "d on " + std::to_string(k) + "-forms ") +
                                          evaluation_name(e);
                    SCOPED_TRACE(w);
                    const auto S = StencilOperator::create({V}, W, k == 0 ? d0 : d1_2d, "d", {}, with(e));
                    EXPECT_EQ(S->evaluation(), e);
                    EXPECT_TRUE(S->is_linear());
                    EXPECT_TRUE(S->is_linear_in(0));
                    EXPECT_TRUE(S->depends_on(0));
                    EXPECT_TRUE(S->has_exact_derivative(0));
                    const Form x = test::random_form(V);
                    Form y = W->zeros(), ref = W->zeros();
                    VecSet(y.global_vec(), 7);
                    S->apply({&x}, y);
                    d->apply(x, ref);
                    EXPECT_LT(test::diff_max(y, ref), 1e-13 * std::max<Real>(1, ref.norm_max()));
                    const OpPtr D = S->derivative(0, {&x});
                    test::check_linear_contract(D, w + " derivative");
                    Mat A = D->assemble(), B = d->assemble();
                    EXPECT_LT(test::mat_diff_norm(A, B), 1e-12);
                    MatDestroy(&A);
                    MatDestroy(&B);
                }
            }
        }
}

TEST(StencilOperator, ReadsBeyondAWallAreZero)
{
    // y(i) = u(i + 1) on the vertices of a bounded 1D grid: the last vertex reads zero beyond the wall,
    // also when the form carries natural boundary data there; on a periodic grid it wraps.
    for (bool periodic : {true, false}) {
        const auto M = test::make_manifold(1, 6, periodic);
        const auto V = M->space(0, Orientation::Straight);
        for (Evaluation e : evaluations) {
            SCOPED_TRACE(std::string(periodic ? "periodic " : "bounded ") + evaluation_name(e));
            const auto S = StencilOperator::create(
                {V}, V, [](Stencil& s) { s.assign(0, s.read(0, 0, {1, 0, 0})); }, "shift", {}, with(e));
            Form u = V->zeros(), y = V->zeros();
            u.fill(1);
            test::detail::give_natural_data(u, 0.3);
            S->apply({&u}, y);
            PetscScalar sum = 0, count = 0;
            VecSum(y.global_vec(), &sum);
            PetscInt size = 0;
            VecGetSize(u.global_vec(), &size);
            count = static_cast<PetscScalar>(size);
            EXPECT_NEAR(sum, periodic ? count : count - 1, 1e-12);
        }
    }
}

TEST(StencilOperator, GeneratedKernelsMatchTheHostEvaluator)
{
    // A nonlinear operator of two inputs and a coefficient: the generated kernels and the host evaluator of
    // the statements agree, for the action, the derivatives in each input and their transposes, and the
    // second derivatives; a change of the coefficient's values is followed.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, 4, periodic);
            const auto V = M->space(0, Orientation::Straight);
            auto c = std::make_shared<Form>(positive(V));
            const auto H = StencilOperator::create({V, V}, V, nonlinear_def, "nl", {c}, with(Evaluation::PerNode));
            const auto K = StencilOperator::create({V, V}, V, nonlinear_def, "nl", {c}, with(Evaluation::Compiled));
            const std::string w = std::to_string(n) + (periodic ? "D periodic" : "D bounded");
            SCOPED_TRACE(w);
            const Form u = test::random_form(V), q = test::random_form(V);
            const std::vector<const Form*> x{&u, &q};
            expect_same_action(*H, *K, x, "action");
            for (int s = 0; s < 2; ++s) {
                const Form v = test::random_form(V), w2 = test::random_form(V), t = test::random_form(V);
                Form a = V->zeros(), b = V->zeros();
                H->derivative(s, x)->apply(v, a);
                K->derivative(s, x)->apply(v, b);
                EXPECT_LT(test::diff_max(a, b), 1e-12 * std::max<Real>(1, a.norm_max())) << "tangent " << s;
                H->derivative(s, x)->apply_transpose(w2, a);
                K->derivative(s, x)->apply_transpose(w2, b);
                EXPECT_LT(test::diff_max(a, b), 1e-12 * std::max<Real>(1, a.norm_max())) << "adjoint " << s;
                for (int r = 0; r < 2; ++r) {
                    H->apply_second_derivative(s, r, x, v, t, a);
                    K->apply_second_derivative(s, r, x, v, t, b);
                    EXPECT_LT(test::diff_max(a, b), 1e-12 * std::max<Real>(1, a.norm_max())) << "second " << s << r;
                    H->apply_second_derivative_transpose(s, r, x, v, w2, a);
                    K->apply_second_derivative_transpose(s, r, x, v, w2, b);
                    EXPECT_LT(test::diff_max(a, b), 1e-12 * std::max<Real>(1, a.norm_max()))
                        << "second transpose " << s << r;
                }
            }
            // The coefficient is read at each application.
            Form y0 = V->zeros(), y1 = V->zeros();
            K->apply(x, y0);
            VecScale(c->global_vec(), 2);
            K->apply(x, y1);
            EXPECT_GT(test::diff_max(y0, y1), 1e-3);
            expect_same_action(*H, *K, x, "action after the coefficient changed");
        }
}

TEST(StencilOperator, DerivativesFromTheStatements)
{
    // The derivatives of the nonlinear operator in each input (the other a parameter): the nonlinear
    // contract (Jacobian action, assembly and transposes, Taylor test, second derivatives) and the
    // derivative operators' linear contract, by the host evaluator and by generated kernels.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, 4, periodic);
            const auto V = M->space(0, Orientation::Straight);
            auto c = std::make_shared<Form>(positive(V));
            const Form u = test::random_form(V), q = test::random_form(V);
            for (Evaluation e : evaluations) {
                const std::string w = std::to_string(n) + (periodic ? "D periodic " : "D bounded ") + evaluation_name(e);
                SCOPED_TRACE(w);
                const auto S = StencilOperator::create({V, V}, V, nonlinear_def, "nl", {c}, with(e));
                EXPECT_FALSE(S->is_linear_in(0));
                EXPECT_FALSE(S->is_linear_in(1));
                EXPECT_FALSE(S->is_affine());
                EXPECT_TRUE(S->has_exact_derivative(0));
                EXPECT_TRUE(S->has_exact_derivative(1));
                EXPECT_EQ(S->differentiability(0, 2), DerivativeQuality::Exact);
                test::check_linear_contract(S->derivative(0, {&u, &q}), w + " in u");
                test::check_linear_contract(S->derivative(1, {&u, &q}), w + " in q");
                const Expr U = Expr::argument(V, "u"), Q = Expr::argument(V, "q");
                const auto Gu = ComposedOperator::create((*S)({U, Expr::parameter(q)}), {U}, "in u", with(e));
                const auto Gq = ComposedOperator::create((*S)({Expr::parameter(u), Q}), {Q}, "in q", with(e));
                test::check_nonlinear_contract(*Gu->as_nonlinear(), u, w + " graph in u");
                test::check_nonlinear_contract(*Gq->as_nonlinear(), q, w + " graph in q");
            }
        }
}

TEST(StencilOperator, StructureFromTheStatements)
{
    // Linearity, affinity, dependence and piecewise inputs read off the statements; the active-branch
    // derivative of an upwind flux whose side the input chooses keeps the contract.
    const auto M = test::make_manifold(1, 6, true);
    const auto V = M->space(0, Orientation::Straight);
    auto c = std::make_shared<Form>(test::random_form(V));
    const auto opts = with(Evaluation::PerNode);
    auto make = [&](StencilOperator::Definition def) {
        return StencilOperator::create({V, V}, V, std::move(def), "op", {c}, opts);
    };
    // Linear in both together.
    auto L = make([](Stencil& s) { s.assign(0, 2.0 * s.read(0, 0) - s.read(1, 0, {1, 0, 0}) * s.coefficient(0, 0)); });
    EXPECT_TRUE(L->is_linear());
    EXPECT_TRUE(L->is_linear_in(0) && L->is_linear_in(1));
    // Affine: a constant part.
    auto A = make([](Stencil& s) { s.assign(0, s.read(0, 0) + s.read(1, 0) + 1.0); });
    EXPECT_FALSE(A->is_linear());
    EXPECT_TRUE(A->is_affine());
    EXPECT_FALSE(A->is_linear_in(0));
    // Bilinear: linear in each, not together; input 1 only.
    auto B = make([](Stencil& s) { s.assign(0, s.read(0, 0) * s.read(1, 0, {-1, 0, 0})); });
    EXPECT_FALSE(B->is_affine());
    EXPECT_TRUE(B->is_linear_in(0) && B->is_linear_in(1));
    EXPECT_EQ(B->differentiability(0, 2), DerivativeQuality::Exact);
    auto Q = make([](Stencil& s) { s.assign(0, s.read(1, 0) * s.read(1, 0)); });
    EXPECT_FALSE(Q->depends_on(0));
    EXPECT_TRUE(Q->depends_on(1));
    EXPECT_FALSE(Q->is_linear_in(1));
    EXPECT_TRUE(Q->is_linear_in(0));
    // Upwind by the sign of input 1: linear and exact in input 0, piecewise in input 1.
    auto U = make([](Stencil& s) {
        const auto v = s.read(1, 0);
        s.assign(0, stencil_math::select(v, v * s.read(0, 0, {-1, 0, 0}), v * s.read(0, 0)));
    });
    EXPECT_TRUE(U->is_linear_in(0));
    EXPECT_TRUE(U->has_exact_derivative(0));
    EXPECT_FALSE(U->has_exact_derivative(1));
    EXPECT_TRUE(U->has_piecewise_derivative(1));
    EXPECT_EQ(U->differentiability(1), DerivativeQuality::Piecewise);
    // abs, min, max make an input piecewise.
    auto P = make([](Stencil& s) { s.assign(0, stencil_math::abs(s.read(0, 0)) + stencil_math::max(s.read(1, 0), s.constant(0))); });
    EXPECT_FALSE(P->has_exact_derivative(0));
    EXPECT_FALSE(P->has_exact_derivative(1));
    // A select on a coefficient keeps the inputs exact and linear.
    auto C = make([](Stencil& s) {
        const auto k = s.coefficient(0, 0);
        s.assign(0, stencil_math::select(k, k * s.read(0, 0, {-1, 0, 0}), k * s.read(0, 0)));
    });
    EXPECT_TRUE(C->is_linear());
    EXPECT_TRUE(C->has_exact_derivative(0));
    // The active-branch Jacobian of the upwind flux in its velocity.
    const Form x0 = test::random_form(V), x1 = test::random_form(V);
    const Expr X = Expr::argument(V, "x");
    const auto G = ComposedOperator::create((*U)({Expr::parameter(x0), X}), {X}, "upwind in v", opts);
    test::check_nonlinear_contract(*G->as_nonlinear(), x1, "upwind in v", {.taylor_step = 1e-6});
}

TEST(StencilOperator, JoinsComposedGraphs)
{
    // A stencil operator inside a composed graph with d and pointwise products: the compiled graph (where it
    // fuses with the nodes around it) and the node-by-node one agree, and so do their Jacobians.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, 4, periodic);
            const auto V = M->space(0, Orientation::Straight);
            const auto W = M->space(1, Orientation::Straight);
            const auto d = ExteriorDerivative::create(V);
            SCOPED_TRACE(std::to_string(n) + (periodic ? "D periodic" : "D bounded"));
            auto build = [&](Evaluation e) {
                const auto S = StencilOperator::create({V}, V, [](Stencil& s) {
                    const auto u = s.read(0, 0);
                    s.assign(0, u * u * u - s.read(0, 0, {1, 0, 0}));
                }, "cubic", {}, with(e));
                const Expr u = Expr::argument(V, "u");
                const Expr y = (*d)((*S)({u}) + u);
                return ComposedOperator::create(y, {u}, "graph", with(e));
            };
            const auto C = build(Evaluation::Compiled), R = build(Evaluation::PerNode);
            const Form x = test::random_form(V), v = test::random_form(V);
            Form yc = W->zeros(), yr = W->zeros();
            C->apply(x, yc);
            R->apply(x, yr);
            EXPECT_LT(test::diff_max(yc, yr), 1e-12 * std::max<Real>(1, yr.norm_max()));
            Form jc = W->zeros(), jr = W->zeros();
            C->apply_jacobian(x, v, jc);
            R->apply_jacobian(x, v, jr);
            EXPECT_LT(test::diff_max(jc, jr), 1e-12 * std::max<Real>(1, jr.norm_max()));
            const Form w = test::random_form(W);
            Form tc = V->zeros(), tr = V->zeros();
            C->apply_jacobian_transpose(x, w, tc);
            R->apply_jacobian_transpose(x, w, tr);
            EXPECT_LT(test::diff_max(tc, tr), 1e-12 * std::max<Real>(1, tr.norm_max()));
        }
}

TEST(StencilOperator, Refusals)
{
    const auto M = test::make_manifold(2, 4, false);
    const auto M2 = test::make_manifold(2, 4, false);
    const auto V = M->space(0, Orientation::Straight);
    const auto W = M->space(1, Orientation::Straight);
    const auto opts = with(Evaluation::PerNode);
    auto make = [&](StencilOperator::Definition def) {
        return StencilOperator::create({V}, W, std::move(def), "bad", {}, opts);
    };
    // A stratum the range does not have, twice the same, a stratum or input the input does not have.
    EXPECT_THROW((void)make([](Stencil& s) { s.assign(0, s.read(0, 0)); }), TypeError);
    EXPECT_THROW((void)make([](Stencil& s) {
                     s.assign(1, s.read(0, 0));
                     s.assign(1, s.read(0, 0));
                 }),
                 TypeError);
    EXPECT_THROW((void)make([](Stencil& s) { s.assign(1, s.read(0, 3)); }), TypeError);
    EXPECT_THROW((void)make([](Stencil& s) { s.assign(1, s.read(1, 0)); }), TypeError);
    EXPECT_THROW((void)make([](Stencil& s) { s.assign(1, s.read(0, 0, {0, 0, 1})); }), TypeError);
    EXPECT_THROW((void)make([](Stencil& s) { s.assign(1, s.read(0, 0, {5, 0, 0})); }), TypeError);
    EXPECT_THROW((void)make([](Stencil& s) { s.assign(1, s.coefficient(0, 0)); }), TypeError);
    EXPECT_THROW((void)make([](Stencil& s) { s.assign(1, StencilValue()); }), TypeError);
    // Inputs on another mesh; a missing definition.
    EXPECT_THROW((void)StencilOperator::create({M2->space(0, Orientation::Straight)}, W, d0, "bad", {}, opts),
                 TypeError);
    EXPECT_THROW((void)StencilOperator::create({V}, W, nullptr, "bad", {}, opts), TypeError);
    // A stratum left unassigned is zero.
    const auto S = StencilOperator::create({V}, W, [](Stencil& s) { s.assign(1, s.read(0, 0)); }, "x only", {}, opts);
    const Form x = test::random_form(V);
    Form y = W->zeros();
    VecSet(y.global_vec(), 7);
    S->apply({&x}, y);
    EXPECT_LE(y.norm_max(), x.norm_max() + 1e-14);
}
