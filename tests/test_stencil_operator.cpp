// StencilOperator: operators written as statements on the grid. The exterior derivative written as a
// stencil against ExteriorDerivative, the generated kernels against the host evaluator of the statements,
// the derivatives, transposes and second derivatives derived from the statements (contract, Taylor and
// adjoint tests), their matrices against the matrix-free action on every column, the structure read off the statements (linearity, dependence, piecewise inputs), reads
// beyond walls, the operator as a node of composed graphs, functions called at each point against the same
// operator written as statements, domains of definition, and refusals.
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "operator_contract.hpp"

#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/stencil.hpp"
#include "ir/assemble.hpp"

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

TEST(StencilOperator, DerivativesAssembleFromTheStatements)
{
    // The matrix of a derivative and of its transpose comes from the statements, by a generated kernel or by the
    // host evaluator, not column by column: they agree with the matrix-free action on every column, at walls and
    // on a periodic grid so short that several reads of a row fall on one column; a change of the arguments and
    // of the coefficient is followed. The second operator has rows on two strata and four components.
    for (int n = 1; n <= 3; ++n)
        for (const auto& [periodic, cells] : {std::pair{true, 4}, std::pair{false, 4}, std::pair{true, 2}}) {
            int ranks = 1;
            MPI_Comm_size(PETSC_COMM_WORLD, &ranks);
            if (cells == 2 && ranks > 1) continue; // fewer cells than the ghost layers allow
            const auto M = test::make_manifold(n, cells, periodic);
            const auto V = M->space(0, Orientation::Straight), E1 = M->space(1, Orientation::Straight);
            auto c = std::make_shared<Form>(positive(V));
            const auto edges = [](Stencil& s) {
                for (int a = 0; a < s.dimension(); ++a) {
                    const auto m = s.read(0, 0) * s.read(1, 0, unit(a));
                    s.assign(1u << a, s.coefficient(0, 0) * m * m + stencil_math::exp(s.read(0, 0, unit(a))));
                }
            };
            for (Evaluation e : evaluations)
                for (const bool two : {false, true}) {
                    const auto S = StencilOperator::create({V, V}, two ? E1 : V, two ? edges : nonlinear_def,
                                                           two ? "edges" : "nl", {c}, with(e));
                    SCOPED_TRACE(std::to_string(n) + "D " + std::to_string(cells) + (periodic ? " periodic " : " bounded ") +
                                 S->name() + " " + evaluation_name(e));
                    for (int s = 0; s < 2; ++s)
                        for (int change = 0; change < 2; ++change) {
                            if (change) VecScale(c->global_vec(), 1.5);
                            const Form u = test::random_form(V), q = test::random_form(V);
                            const OpPtr D = S->derivative(s, {&u, &q});
                            const auto assemblies = e == Evaluation::Compiled ? ir::generated_assemblies
                                                                              : ir::evaluated_assemblies;
                            const long before = assemblies();
                            Mat A = D->assemble(), At = D->assemble_transpose();
                            EXPECT_EQ(assemblies() - before, 2);
                            Mat B = D->LinearOperator::assemble(), Bt;
                            MatTranspose(B, MAT_INITIAL_MATRIX, &Bt);
                            PetscReal size = 0;
                            MatNorm(B, NORM_FROBENIUS, &size);
                            EXPECT_GT(size, 0);
                            EXPECT_LT(test::mat_diff_norm(A, B), 1e-13 * size);
                            EXPECT_LT(test::mat_diff_norm(At, Bt), 1e-13 * size);
                            for (Mat* m : {&A, &At, &B, &Bt}) MatDestroy(m);
                        }
                }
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

namespace {

// (x, b) to (r, r b) with r the real root of r^3 + r = x, found by Newton's method until it converges; its
// derivatives by the implicit function theorem. Throws for |x| > 1e6.
class CubicRoot final : public PointFunction {
public:
    int num_inputs() const noexcept override { return 2; }
    int num_outputs() const noexcept override { return 2; }
    std::string name() const override { return "cubic root"; }
    void value(const Scalar* x, Scalar* y) const override
    {
        y[0] = root(x[0]);
        y[1] = y[0] * x[1];
    }
    void derivative(const Scalar* x, const Scalar* v, Scalar* y) const override
    {
        const Scalar r = root(x[0]);
        y[0] = v[0] / (3 * r * r + 1);
        y[1] = y[0] * x[1] + r * v[1];
    }
    void second_derivative(const Scalar* x, const Scalar* v, const Scalar* w, Scalar* y) const override
    {
        const Scalar r = root(x[0]), r1 = 1 / (3 * r * r + 1), r2 = -6 * r * r1 * r1 * r1;
        y[0] = r2 * v[0] * w[0];
        y[1] = y[0] * x[1] + r1 * (v[0] * w[1] + w[0] * v[1]);
    }

private:
    static Scalar root(Scalar x)
    {
        if (std::abs(x) > 1e6) throw std::runtime_error("no root wanted here");
        Scalar r = x / (1 + std::abs(x));
        for (int it = 0; it < 200; ++it) {
            const Scalar d = (r * r * r + r - x) / (3 * r * r + 1);
            r -= d;
            if (std::abs(d) <= 1e-16 * (1 + std::abs(r))) break;
        }
        return r;
    }
};

// A logarithm that throws outside its domain.
class PositiveLogarithm final : public PointFunction {
public:
    int num_inputs() const noexcept override { return 1; }
    int num_outputs() const noexcept override { return 1; }
    std::string name() const override { return "logarithm"; }
    void value(const Scalar* x, Scalar* y) const override { y[0] = std::log(positive(x[0])); }
    void derivative(const Scalar* x, const Scalar* v, Scalar* y) const override { y[0] = v[0] / positive(x[0]); }
    void second_derivative(const Scalar* x, const Scalar* v, const Scalar* w, Scalar* y) const override
    {
        y[0] = -v[0] * w[0] / (positive(x[0]) * x[0]);
    }

private:
    static Scalar positive(Scalar x)
    {
        if (!(x > 0)) throw std::runtime_error("not positive");
        return x;
    }
};

// CubicRoot, counting its calls.
class CountedRoot final : public PointFunction {
public:
    int num_inputs() const noexcept override { return f_.num_inputs(); }
    int num_outputs() const noexcept override { return f_.num_outputs(); }
    std::string name() const override { return f_.name(); }
    void value(const Scalar* x, Scalar* y) const override
    {
        ++calls;
        f_.value(x, y);
    }
    void derivative(const Scalar* x, const Scalar* v, Scalar* y) const override { f_.derivative(x, v, y); }
    void second_derivative(const Scalar* x, const Scalar* v, const Scalar* w, Scalar* y) const override
    {
        f_.second_derivative(x, v, w, y);
    }
    mutable std::atomic<PetscInt64> calls{0};

private:
    CubicRoot f_;
};

// The two values of CubicRoot as statements (Cardano's formula).
std::vector<StencilValue> cubic_statements(const StencilValue& x, const StencilValue& b)
{
    using namespace stencil_math;
    const auto h = 0.5 * x, d = sqrt(h * h + 1.0 / 27.0);
    const auto r = pow(d + h, 1.0 / 3.0) - pow(d - h, 1.0 / 3.0);
    return {r, r * b};
}

} // namespace

TEST(StencilOperator, CallsAFunctionAtEachPoint)
{
    // A root found by an iteration, as a function that the loops call, against the same root in closed form
    // as statements: values, derivatives, transposes, assembled Jacobians and second derivatives in both
    // inputs, by the host evaluator and by generated kernels.
    const auto f = std::make_shared<const CubicRoot>();
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, 4, periodic);
            const auto V = M->space(0, Orientation::Straight);
            const auto def = [&](bool call) {
                return [&f, call](Stencil& s) {
                    const auto x = s.read(0, 0, {1, 0, 0}) + 0.5 * s.read(0, 0), b = s.read(1, 0, {-1, 0, 0});
                    const auto y = call ? s.call(f, {x, b}) : cubic_statements(x, b);
                    s.assign(0, y[0] * s.read(1, 0) + y[1]);
                };
            };
            const Form u = test::random_form(V), q = test::random_form(V), v = test::random_form(V),
                       w = test::random_form(V), z = test::random_form(V);
            for (Evaluation e : evaluations) {
                const std::string what = std::to_string(n) + (periodic ? "D periodic " : "D bounded ") + evaluation_name(e);
                SCOPED_TRACE(what);
                const auto F = StencilOperator::create({V, V}, V, def(true), "call", {}, with(e));
                const auto S = StencilOperator::create({V, V}, V, def(false), "statements", {}, with(e));
                EXPECT_EQ(F->evaluation(), e);
                EXPECT_FALSE(F->is_linear_in(0));
                EXPECT_TRUE(F->has_exact_derivative(0) && F->has_exact_derivative(1));
                expect_same_action(*F, *S, {&u, &q}, what);
                const auto near = [&](const Form& a, const Form& b, const std::string& of) {
                    EXPECT_LT(test::diff_max(a, b), 1e-11 * std::max<Real>(1, b.norm_max())) << of;
                };
                for (int i = 0; i < 2; ++i) {
                    const OpPtr DF = F->derivative(i, {&u, &q}), DS = S->derivative(i, {&u, &q});
                    Form a = V->zeros(), b = V->zeros();
                    DF->apply(v, a);
                    DS->apply(v, b);
                    near(a, b, "derivative");
                    DF->apply_transpose(w, a);
                    DS->apply_transpose(w, b);
                    near(a, b, "transpose");
                    Mat A = DF->assemble(), B = DS->assemble();
                    EXPECT_LT(test::mat_diff_norm(A, B), 1e-11);
                    MatDestroy(&A);
                    MatDestroy(&B);
                    for (int j = 0; j < 2; ++j) {
                        F->apply_second_derivative(i, j, {&u, &q}, v, z, a);
                        S->apply_second_derivative(i, j, {&u, &q}, v, z, b);
                        near(a, b, "second derivative");
                        F->apply_second_derivative_transpose(i, j, {&u, &q}, v, w, a);
                        S->apply_second_derivative_transpose(i, j, {&u, &q}, v, w, b);
                        near(a, b, "second derivative, transpose");
                    }
                }
            }
        }
}

TEST(StencilOperator, FunctionsFailOnEveryRank)
{
    // A function that throws at one point of one rank: the application throws its message there and an error
    // on the other ranks, and the next application, with a value it takes, works.
    const auto f = std::make_shared<const CubicRoot>();
    const auto M = test::make_manifold(2, 6, true);
    const auto V = M->space(0, Orientation::Straight);
    for (Evaluation e : evaluations) {
        SCOPED_TRACE(evaluation_name(e));
        const auto F = StencilOperator::create({V}, V, [&f](Stencil& s) {
            s.assign(0, s.call(f, {s.read(0, 0), s.constant(1)})[0]);
        }, "root", {}, with(e));
        Form x = test::random_form(V), y = V->zeros();
        F->apply({&x}, y);
        const Real before = y.norm_max();
        PetscInt lo = 0;
        VecGetOwnershipRange(x.global_vec(), &lo, nullptr);
        const PetscScalar old = 0.25, bad = 1e7;
        if (lo == 0) VecSetValue(x.global_vec(), 0, bad, INSERT_VALUES);
        VecAssemblyBegin(x.global_vec());
        VecAssemblyEnd(x.global_vec());
        try {
            F->apply({&x}, y);
            ADD_FAILURE() << "no exception";
        } catch (const Error& err) {
            const std::string what = err.what();
            EXPECT_NE(what.find(lo == 0 ? "cubic root: no root wanted here" : "failed on another rank"), std::string::npos)
                << what;
        }
        if (lo == 0) VecSetValue(x.global_vec(), 0, old, INSERT_VALUES);
        VecAssemblyBegin(x.global_vec());
        VecAssemblyEnd(x.global_vec());
        F->apply({&x}, y);
        EXPECT_GT(before, 0);
        EXPECT_TRUE(std::isfinite(y.norm_max()));
    }
}

TEST(StencilOperator, FunctionsAreNotCalledBeyondWalls)
{
    // A function that takes positive arguments only, its values read at the neighbours of each vertex: at the
    // vertices of a wall the neighbour beyond it is zero, and the function is not called there, whether the
    // kernel recomputes the values where they are read, buffers them or stores them.
    const auto f = std::make_shared<const PositiveLogarithm>();
    for (int n = 1; n <= 3; ++n) {
        const auto M = test::make_manifold(n, 6, false);
        const auto V = M->space(0, Orientation::Straight);
        const auto L = StencilOperator::create({V}, V, [&f](Stencil& s) {
            s.assign(0, s.call(f, {s.read(0, 0) + 0.25 * s.read(0, 0) * s.read(0, 0)})[0]);
        }, "logarithm");
        const auto D = StencilOperator::create({V, V}, V, [n](Stencil& s) {
            auto y = 0.5 * s.read(0, 0) * s.read(1, 0);
            for (int a = 0; a < n; ++a) {
                std::array<int, 3> up{}, down{};
                up[static_cast<std::size_t>(a)] = 1;
                down[static_cast<std::size_t>(a)] = -1;
                y = y + (a + 2.0) * s.read(0, 0, up) - (a + 1.5) * s.read(0, 0, down) * s.read(1, 0);
            }
            s.assign(0, y);
        }, "neighbours");
        const Form r = test::random_form(V), v = test::random_form(V), w = test::random_form(V);
        Form x = V->zeros();
        VecCopy(r.global_vec(), x.global_vec());
        VecAbs(x.global_vec());
        VecShift(x.global_vec(), 0.5);
        const Expr X = Expr::argument(V, "x"), l = (*L)({X}), y = (*D)({l, X});
        const auto graph = [&](ComposedOptions o) { return ComposedOperator::create(y, {X}, "walls", o); };
        const auto P = graph(with(Evaluation::PerNode));
        for (const auto how : {Schedule::Auto, Schedule::Inline, Schedule::Buffer, Schedule::Materialize}) {
            SCOPED_TRACE(std::to_string(n) + "D, schedule " + std::to_string(static_cast<int>(how)));
            ComposedOptions o = with(Evaluation::Compiled);
            o.schedule.emplace_back(l, how);
            const auto C = graph(o);
            Form a = V->zeros(), b = V->zeros();
            const auto near = [&](const std::string& of) {
                EXPECT_GT(b.norm_max(), 0) << of;
                EXPECT_LT(test::diff_max(a, b), 1e-12 * std::max<Real>(1, b.norm_max())) << of;
            };
            C->apply(x, a);
            P->apply(x, b);
            near("values");
            C->apply_jacobian(x, v, a);
            P->apply_jacobian(x, v, b);
            near("Jacobian");
            C->apply_jacobian_transpose(x, w, a);
            P->apply_jacobian_transpose(x, w, b);
            near("transpose of the Jacobian");
        }
    }
}

TEST(StencilOperator, OutputsShareTheCallsOfAFunction)
{
    // Three outputs of a graph from the two values of one call: a generated kernel makes the call once per
    // point, also in a loop nest with a rolling buffer.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            SCOPED_TRACE(std::to_string(n) + (periodic ? "D periodic" : "D bounded"));
            const auto f = std::make_shared<const CountedRoot>();
            const auto M = test::make_manifold(n, 6, periodic);
            const auto V = M->space(0, Orientation::Straight);
            const auto value = [&](int which) {
                return StencilOperator::create({V, V}, V, [&f, which](Stencil& s) {
                    s.assign(0, s.call(f, {s.read(0, 0), s.read(1, 0)})[static_cast<std::size_t>(which)]);
                }, "value " + std::to_string(which));
            };
            const auto shift = StencilOperator::create({V, V}, V, [](Stencil& s) {
                s.assign(0, s.read(0, 0, {1, 0, 0}) * s.read(1, 0) - s.read(0, 0, {-1, 0, 0}));
            }, "neighbours");
            const Expr u = Expr::argument(V, "u"), q = Expr::argument(V, "q");
            const Expr r = (*value(0))({u, q}), rq = (*value(1))({u, q}), e = pointwise::exp(q);
            const Expr nb = (*shift)({e, q});
            const Form uf = test::random_form(V), qf = test::random_form(V);
            const auto run = [&](Evaluation ev, Schedule how, std::vector<Form>& y) {
                ComposedOptions o = with(ev);
                o.schedule.emplace_back(e, how);
                const auto G = ComposedOperator::create({r, rq, r * nb}, {u, q}, "shared", o);
                std::vector<Form*> out;
                for (int k = 0; k < 3; ++k) y.push_back(V->zeros());
                for (auto& z : y) out.push_back(&z);
                f->calls = 0;
                G->apply({&uf, &qf}, out);
                return f->calls.load();
            };
            std::vector<Form> yp;
            run(Evaluation::PerNode, Schedule::Auto, yp);
            for (const auto how : {Schedule::Auto, Schedule::Buffer}) {
                std::vector<Form> yc;
                const PetscInt64 calls = run(Evaluation::Compiled, how, yc);
                EXPECT_EQ(calls, static_cast<PetscInt64>(V->local_size()));
                for (std::size_t k = 0; k < 3; ++k)
                    EXPECT_LT(test::diff_max(yc[k], yp[k]), 1e-12 * std::max<Real>(1, yp[k].norm_max())) << k;
            }
        }
}

TEST(StencilOperator, OutputsReadAtSeveralPointsShareTheirCalls)
{
    // What reads an output of a call at two points ends the group that computes it. The step of the other output
    // comes later in the graph, and moves in front of that reader: the call is still made once per point.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            SCOPED_TRACE(std::to_string(n) + (periodic ? "D periodic" : "D bounded"));
            const auto f = std::make_shared<const CountedRoot>();
            const auto M = test::make_manifold(n, 6, periodic);
            const auto V = M->space(0, Orientation::Straight);
            const auto value = [&](int which) {
                return StencilOperator::create({V, V}, V, [&f, which](Stencil& s) {
                    s.assign(0, s.call(f, {s.read(0, 0), s.read(1, 0)})[static_cast<std::size_t>(which)]);
                }, "value " + std::to_string(which));
            };
            const auto jump = StencilOperator::create({V}, V, [](Stencil& s) {
                s.assign(0, s.read(0, 0, {1, 0, 0}) - s.read(0, 0));
            }, "jump");
            const Expr u = Expr::argument(V, "u"), q = Expr::argument(V, "q");
            const Expr r = (*value(0))({u, q}), jr = (*jump)({r});
            const Expr held = jr * jr;
            const Expr rq = (*value(1))({u, q}), jrq = (*jump)({rq});
            // Both outputs of a second call, of a value of the first one. (A call with one output in use may go into
            // a rolling buffer, which a rank also fills at the neighbour's points that it reads.)
            const Expr rr = (*value(0))({r, held}), rrq = (*value(1))({r, held});
            const Expr last = (*jump)({rr}) + rrq * rq;
            const Form uf = test::random_form(V), qf = test::random_form(V);
            const auto graph = [&](Evaluation ev) {
                return ComposedOperator::create({jr, held, jrq, last}, {u, q}, "read at two points", with(ev));
            };
            const auto P = graph(Evaluation::PerNode), C = graph(Evaluation::Compiled);
            const auto run = [&](const ComposedPtr& G, std::vector<Form>& y) {
                std::vector<Form*> out;
                for (int k = 0; k < 4; ++k) y.push_back(V->zeros());
                for (auto& z : y) out.push_back(&z);
                f->calls = 0;
                G->apply({&uf, &qf}, out);
                return f->calls.load();
            };
            std::vector<Form> yp;
            run(P, yp);
            for (int repeat = 0; repeat < 2; ++repeat) { // the second time with the storage of the first
                std::vector<Form> yc;
                EXPECT_EQ(run(C, yc), 2 * static_cast<PetscInt64>(V->local_size()));
                for (std::size_t k = 0; k < 4; ++k)
                    EXPECT_LT(test::diff_max(yc[k], yp[k]), 1e-12 * std::max<Real>(1, yp[k].norm_max())) << k;
            }
        }
}

TEST(StencilOperator, DomainsOfDefinitionKeepDerivativesExact)
{
    // where_defined(): the value inside the domain, NaN outside, and an exact derivative where the same
    // select() would make the input piecewise. A function that says it is piecewise makes its inputs so.
    const auto M = test::make_manifold(1, 6, true);
    const auto V = M->space(0, Orientation::Straight);
    for (Evaluation e : evaluations) {
        SCOPED_TRACE(evaluation_name(e));
        const auto S = StencilOperator::create({V}, V, [](Stencil& s) {
            const auto x = s.read(0, 0);
            s.assign(0, stencil_math::where_defined(x, stencil_math::sqrt(x + 1.0)));
        }, "root", {}, with(e));
        EXPECT_TRUE(S->has_exact_derivative(0));
        Form x = positive(V), y = V->zeros(), v = test::random_form(V), d = V->zeros();
        S->apply({&x}, y);
        VecPointwiseMult(y.global_vec(), y.global_vec(), y.global_vec());
        VecShift(y.global_vec(), -1);
        EXPECT_LT(test::diff_max(y, x), 1e-13);
        S->derivative(0, {&x})->apply(v, d);
        EXPECT_TRUE(std::isfinite(d.norm_max()));
        x.fill(-0.5);
        S->apply({&x}, y);
        PetscScalar sum = 0;
        VecSum(y.global_vec(), &sum);
        EXPECT_TRUE(std::isnan(PetscRealPart(sum)));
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
    EXPECT_THROW((void)make([](Stencil& s) { s.assign(1, s.call(nullptr, {s.read(0, 0)})[0]); }), TypeError);
    EXPECT_THROW((void)make([](Stencil& s) { // two arguments
                     s.assign(1, s.call(std::make_shared<CubicRoot>(), {s.read(0, 0)})[0]);
                 }), TypeError);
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
