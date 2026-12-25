// Value-wise maps on forms of any degree (valuewise::, PointwiseMap::on_values()),
// the layout identity of two spaces, and the transposes of bilinear operators
// in one argument (transpose_left(), transpose_right()), alone and as graph nodes.
#include <cmath>
#include <utility>

#include "operator_contract.hpp"

using namespace declib;

namespace {

std::shared_ptr<const DiscreteManifold> grid(int n, bool periodic = true,
                                             GridMapping m = GridMapping::straight_on_primal())
{
    return test::make_manifold(n, n == 1 ? 16 : 8, periodic, m, 1, PETSC_COMM_WORLD, 3);
}

std::vector<Scalar> owned(const Form& f)
{
    PetscInt len;
    const PetscScalar* a;
    VecGetLocalSize(f.global_vec(), &len);
    VecGetArrayRead(f.global_vec(), &a);
    std::vector<Scalar> v(a, a + len);
    VecRestoreArrayRead(f.global_vec(), &a);
    return v;
}

// Values in [0.75, 1.25].
Form positive_form(const SpacePtr& V)
{
    Form x = test::random_form(V);
    VecScale(x.global_vec(), 0.25);
    VecShift(x.global_vec(), 1);
    return x;
}

Real global_max(Real v)
{
    Real out;
    MPI_Allreduce(&v, &out, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
    return out;
}

// Max |got_i - f(x_i)| relative to max |f(x_i)|.
template <class F>
Real unary_error(const Form& got, const Form& x, F f)
{
    const auto g = owned(got), xv = owned(x);
    Real err = 0, scale = 0;
    for (std::size_t i = 0; i < g.size(); ++i) {
        const Scalar want = f(xv[i]);
        err = std::max(err, std::abs(g[i] - want));
        scale = std::max(scale, std::abs(want));
    }
    return global_max(err) / std::max<Real>(global_max(scale), 1e-300);
}

template <class G>
Real binary_error(const Form& got, const Form& x, const Form& y, G g)
{
    const auto z = owned(got), xv = owned(x), yv = owned(y);
    Real err = 0, scale = 0;
    for (std::size_t i = 0; i < z.size(); ++i) {
        const Scalar want = g(xv[i], yv[i]);
        err = std::max(err, std::abs(z[i] - want));
        scale = std::max(scale, std::abs(want));
    }
    return global_max(err) / std::max<Real>(global_max(scale), 1e-300);
}

Real rel_diff(const Form& a, const Form& b) { return test::diff_max(a, b) / std::max<Real>(1, b.norm_max()); }

std::vector<Expr> concat(std::vector<Expr> a, const std::vector<Expr>& b)
{
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// The tangent and adjoint graphs of outs(args) against the sweeps of the
// composed operator, at a point with values in [0.75, 1.25].
Real raw_diff(const Form& a, const Form& b)
{
    const auto x = owned(a), y = owned(b);
    Real d = 0;
    for (std::size_t i = 0; i < x.size(); ++i) d = std::max(d, std::abs(x[i] - y[i]));
    return global_max(d);
}

// raw_diff relative to the largest value of b (at least 1): compiled kernels sum in another order than the
// nodes, so values of size 100 differ by an ulp of 100.
Real scaled_diff(const Form& a, const Form& b)
{
    const auto y = owned(b);
    Real m = 1;
    for (const Real v : y) m = std::max(m, std::abs(v));
    return raw_diff(a, b) / global_max(m);
}

// Densities in [0.75, 1.25] on n-forms (values of the order of the cell measures).
Form positive_densities(const SpacePtr& V)
{
    return valuewise::multiply(positive_form(V), pointwise::cell_measures(V));
}

void check_sweeps(const std::vector<Expr>& outs, const std::vector<Expr>& args, const std::string& what,
                  Form (*point)(const SpacePtr&) = positive_form)
{
    SCOPED_TRACE(what);
    const auto G = ComposedOperator::create(outs, args, what);
    MultiForm x(G->domains()), v(G->domains()), w(G->ranges());
    for (std::size_t j = 0; j < args.size(); ++j) {
        x[j] = point(args[j].space());
        v[j] = test::random_form(args[j].space());
    }
    for (std::size_t i = 0; i < outs.size(); ++i) w[i] = test::random_form(outs[i].space());
    std::vector<Expr> dirs;
    std::vector<std::pair<Expr, Expr>> pairs;
    for (const auto& a : args) {
        dirs.push_back(Expr::argument(a.space(), "d" + a.name()));
        pairs.emplace_back(a, dirs.back());
    }
    const auto T = ComposedOperator::create(tangent(outs, pairs), concat(args, dirs), "tangent");
    MultiForm y(G->ranges()), yt(G->ranges());
    G->apply_jacobian(x, v, y);
    std::vector<const Form*> tx = std::as_const(x).pointers();
    for (const Form* f : std::as_const(v).pointers()) tx.push_back(f);
    T->apply(tx, yt.pointers());
    for (std::size_t i = 0; i < outs.size(); ++i) EXPECT_LT(rel_diff(yt[i], y[i]), 1e-12) << "tangent " << i;
    std::vector<Expr> ws;
    for (const auto& o : outs) ws.push_back(Expr::argument(o.space(), "w"));
    const auto A = ComposedOperator::create(adjoint(outs, ws, args), concat(args, ws), "adjoint");
    MultiForm z(G->domains()), za(G->domains());
    G->apply_jacobian_transpose(x, w, z);
    std::vector<const Form*> ax = std::as_const(x).pointers();
    for (const Form* f : std::as_const(w).pointers()) ax.push_back(f);
    A->apply(ax, za.pointers());
    for (std::size_t j = 0; j < args.size(); ++j) EXPECT_LT(rel_diff(za[j], z[j]), 1e-12) << "adjoint " << j;
    // The exact Jacobian passes the Taylor test.
    if (args.size() == 1 && outs.size() == 1) {
        const auto t = G->check_jacobian(point(args[0].space()), point(args[0].space()));
        EXPECT_GT(t[2] / t[3], 3.5);
    }
}

} // namespace

TEST(Valuewise, FunctionsMatchScalarFunctionsOnEveryDegree)
{
    for (int n = 1; n <= 3; ++n) {
        const auto M = grid(n, n != 2);
        for (int k = 0; k <= n; ++k)
            for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                SCOPED_TRACE(std::to_string(n) + "D k=" + std::to_string(k));
                const auto V = M->space(k, o);
                const Form x = positive_form(V), y = positive_form(V);
                const Real tol = 1e-14;
                EXPECT_LT(unary_error(valuewise::exp(x), x, [](Scalar u) { return std::exp(u); }), tol);
                EXPECT_LT(unary_error(valuewise::log(x), x, [](Scalar u) { return std::log(u); }), tol);
                EXPECT_LT(unary_error(valuewise::sqrt(x), x, [](Scalar u) { return std::sqrt(u); }), tol);
                EXPECT_LT(unary_error(valuewise::sin(x), x, [](Scalar u) { return std::sin(u); }), tol);
                EXPECT_LT(unary_error(valuewise::cos(x), x, [](Scalar u) { return std::cos(u); }), tol);
                EXPECT_LT(unary_error(valuewise::tan(x), x, [](Scalar u) { return std::tan(u); }), tol);
                EXPECT_LT(unary_error(valuewise::atan(x), x, [](Scalar u) { return std::atan(u); }), tol);
                EXPECT_LT(unary_error(valuewise::sinh(x), x, [](Scalar u) { return std::sinh(u); }), tol);
                EXPECT_LT(unary_error(valuewise::cosh(x), x, [](Scalar u) { return std::cosh(u); }), tol);
                EXPECT_LT(unary_error(valuewise::tanh(x), x, [](Scalar u) { return std::tanh(u); }), tol);
                const Form xm = valuewise::plus(x, -1.0); // values in [-0.25, 0.25]
                EXPECT_LT(unary_error(valuewise::asin(xm), xm, [](Scalar u) { return std::asin(u); }), tol);
                EXPECT_LT(unary_error(valuewise::acos(xm), xm, [](Scalar u) { return std::acos(u); }), tol);
                EXPECT_LT(unary_error(valuewise::abs(xm), xm, [](Scalar u) { return std::abs(u); }), tol);
                EXPECT_LT(unary_error(xm, x, [](Scalar u) { return u - 1.0; }), tol);
                EXPECT_LT(unary_error(valuewise::pow(x, -1.5), x, [](Scalar u) { return std::pow(u, -1.5); }), tol);
                EXPECT_LT(unary_error(valuewise::divide(2.0, x), x, [](Scalar u) { return 2.0 / u; }), tol);
                EXPECT_LT(unary_error(valuewise::min(x, 1.0), x, [](Scalar u) { return std::min<Real>(u, 1); }), tol);
                EXPECT_LT(unary_error(valuewise::max(x, 1.0), x, [](Scalar u) { return std::max<Real>(u, 1); }), tol);
                EXPECT_LT(binary_error(valuewise::multiply(x, y), x, y, [](Scalar a, Scalar b) { return a * b; }), tol);
                EXPECT_LT(binary_error(valuewise::divide(x, y), x, y, [](Scalar a, Scalar b) { return a / b; }), tol);
                EXPECT_LT(binary_error(valuewise::pow(x, y), x, y, [](Scalar a, Scalar b) { return std::pow(a, b); }),
                          tol);
                EXPECT_LT(
                    binary_error(valuewise::atan2(x, y), x, y, [](Scalar a, Scalar b) { return std::atan2(a, b); }),
                    tol);
                EXPECT_LT(binary_error(valuewise::min(x, y), x, y, [](Scalar a, Scalar b) { return std::min(a, b); }),
                          tol);
                EXPECT_LT(binary_error(valuewise::max(x, y), x, y, [](Scalar a, Scalar b) { return std::max(a, b); }),
                          tol);
                const Form c = valuewise::constant(V, 2.5);
                EXPECT_EQ(c.norm_max(), 2.5);
                EXPECT_LT(unary_error(c, x, [](Scalar) { return 2.5; }), tol);
                // On 0-forms value-wise and pointwise maps agree.
                if (k == 0) {
                    EXPECT_LT(test::diff_max(valuewise::exp(x), pointwise::exp(x)), 1e-15 * pointwise::exp(x).norm_max());
                    EXPECT_LT(test::diff_max(valuewise::multiply(x, y), x * y), 1e-15 * (x * y).norm_max());
                }
            }
    }
}

TEST(Valuewise, MapsAreDiagonalNonlinearOperators)
{
    const auto M = grid(3);
    for (int k : {1, 2}) {
        SCOPED_TRACE(std::to_string(k) + "-forms");
        const auto V = M->space(k, Orientation::Straight);
        const auto F = PointwiseMap::on_values(V, PointwiseFunction::Sin);
        EXPECT_TRUE(F->is_on_values());
        EXPECT_FALSE(PointwiseMap::create(M->space(0, Orientation::Straight), PointwiseFunction::Sin)->is_on_values());
        test::check_nonlinear_contract(*F, positive_form(V), "valuewise::sin");
        const auto P = PointwiseMap::power_on_values(V, 3.0);
        test::check_nonlinear_contract(*P, positive_form(V), "valuewise::pow");
        const auto G = PointwiseBinaryMap::on_values(V, PointwiseBinary::Divide);
        EXPECT_TRUE(G->is_on_values());
        const Form x = positive_form(V), y = positive_form(V);
        const OpPtr Jx = G->jacobian(0, x, y), Jy = G->jacobian(1, x, y);
        EXPECT_TRUE(Jx->is_diagonal());
        const Form v = test::random_form(V);
        EXPECT_LT(binary_error((*Jx)(v), v, y, [](Scalar a, Scalar b) { return a / b; }), 1e-14);
        EXPECT_LT(rel_diff((*Jy)(v), valuewise::multiply(valuewise::divide(-1.0, valuewise::multiply(y, y)),
                                                          valuewise::multiply(x, v))),
                  1e-14);
    }
    // Pointwise maps still refuse 1-forms.
    EXPECT_THROW((void)PointwiseMap::create(M->space(1, Orientation::Straight), PointwiseFunction::Exp), TypeError);
    EXPECT_THROW((void)pointwise::exp(test::random_form(M->space(2, Orientation::Straight))), TypeError);
}

TEST(Valuewise, ChainsFuseAndMatchTheForms)
{
    for (int n = 2; n <= 3; ++n)
        for (int k = 1; k < n; ++k) {
            SCOPED_TRACE(std::to_string(n) + "D " + std::to_string(k) + "-forms");
            const auto M = grid(n);
            const auto V = M->space(k, Orientation::Straight);
            const Expr u = Expr::argument(V, "u"), v = Expr::argument(V, "v");
            auto build = [&](bool fuse) {
                auto r = [&](const Expr& e) { return fuse ? e : e.linearized(Linearization::Exact); };
                const Expr e1 = r(valuewise::exp(r(valuewise::multiply(u, v))));
                const Expr e2 = r(2.0 * r(valuewise::sin(r(valuewise::multiply(u, u)))));
                const Expr e3 = r(valuewise::divide(u, r(valuewise::plus(r(valuewise::multiply(v, v)), 1.0))));
                const Expr e4 = r(valuewise::pow(r(valuewise::abs(u)), 3.0));
                return ComposedOperator::create(r(r(r(e1 + e2) - e3) + e4), {u, v});
            };
            const ComposedPtr G = build(true), R = build(false);
            EXPECT_EQ(G->num_nodes(), 4u); // u, v, the constant 1 and one fused node
            EXPECT_GT(R->num_nodes(), 10u);
            EXPECT_TRUE(G->has_exact_jacobian());
            const Form a = positive_form(V), b = positive_form(V);
            Form want = valuewise::exp(valuewise::multiply(a, b));
            want.axpy(2, valuewise::sin(valuewise::multiply(a, a)));
            want.axpy(-1, valuewise::divide(a, valuewise::plus(valuewise::multiply(b, b), 1.0)));
            want.axpy(1, valuewise::pow(valuewise::abs(a), 3.0));
            Form y = V->zeros(), yr = V->zeros();
            G->apply(std::vector<const Form*>{&a, &b}, y);
            R->apply(std::vector<const Form*>{&a, &b}, yr);
            EXPECT_LT(rel_diff(y, want), 1e-13);
            EXPECT_LT(rel_diff(yr, want), 1e-13);
            MultiForm x(G->domains());
            x[0] = a.copy();
            x[1] = b.copy();
            const MultiOpPtr J = G->jacobian(x), JR = R->jacobian(x);
            for (std::size_t j = 0; j < 2; ++j) {
                const Form w = test::random_form(V);
                EXPECT_LT(rel_diff((*J->block(0, j))(w), (*JR->block(0, j))(w)), 1e-13);
            }
            test::check_multi_contract(J, "fused value-wise Jacobian");
            // Value-wise products are bilinear.
            EXPECT_EQ(ComposedOperator::create(valuewise::multiply(u, v) + 3.0 * valuewise::multiply(v, u), {u, v})
                          ->structure(),
                      Structure::Bilinear);
            // Linear chains of these degrees stay unfused on their own.
            EXPECT_EQ(ComposedOperator::create(u + 2.0 * u, {u})->num_nodes(), 3u);
        }
}

TEST(Valuewise, DensityAndValueChainsStayApart)
{
    // On n-forms both kinds apply: a chain holds one kind, and the result
    // is the composition of the two.
    for (int n = 1; n <= 3; ++n) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const auto M = grid(n);
        const auto V = M->space(n, Orientation::Twisted);
        const Expr u = Expr::argument(V, "u");
        const Expr e = pointwise::exp(valuewise::exp(0.5 * u) * u) + valuewise::multiply(u, u);
        const auto G = ComposedOperator::create(e, {u});
        const Form a = positive_densities(V);
        Form want = pointwise::exp(valuewise::exp(0.5 * a) * a);
        want.axpy(1, valuewise::multiply(a, a));
        Form y = V->zeros();
        G->apply(a, y);
        EXPECT_LT(rel_diff(y, want), 1e-13);
        check_sweeps({e}, {u}, "mixed chain", positive_densities);
    }
}

TEST(Valuewise, DerivativeGraphs)
{
    const auto M = grid(3);
    const auto V1 = M->space(1, Orientation::Straight), V2 = M->space(2, Orientation::Straight);
    const auto d1 = ExteriorDerivative::create(V1);
    const Expr u = Expr::argument(V1, "u"), v = Expr::argument(V1, "v");
    // Every function with a derivative expression, and products, quotients
    // and operators between them; second derivatives through the tangents.
    const std::vector<std::pair<const char*, Expr>> cases = {
        {"exp", valuewise::exp(u)},
        {"log", valuewise::log(u)},
        {"sqrt", valuewise::sqrt(u)},
        {"sin", valuewise::sin(u)},
        {"cos", valuewise::cos(u)},
        {"tan", valuewise::tan(u)},
        {"asin", valuewise::asin(valuewise::plus(u, -1.0))},
        {"acos", valuewise::acos(valuewise::plus(u, -1.0))},
        {"atan", valuewise::atan(u)},
        {"sinh", valuewise::sinh(u)},
        {"cosh", valuewise::cosh(u)},
        {"tanh", valuewise::tanh(u)},
        {"pow", valuewise::pow(u, -2.5)},
        {"square", valuewise::pow(u, 2.0)},
        {"divide", valuewise::divide(1.0, u)},
        {"product", valuewise::multiply(valuewise::exp(u), valuewise::divide(u, valuewise::plus(u, 2.0)))},
        {"operators", valuewise::multiply((*d1)(u), (*d1)(valuewise::tanh(u)))},
    };
    for (const auto& [name, e] : cases) {
        check_sweeps({e}, {u}, name);
        // The tangent graph is again differentiable.
        const Expr du = Expr::argument(V1, "du");
        const Expr t = tangent(e, {{u, du}});
        check_sweeps({t}, {u, du}, std::string(name) + " tangent");
    }
    check_sweeps({valuewise::divide(u, v), valuewise::multiply(u, v)}, {u, v}, "two arguments");
    (void)V2;
}

TEST(Valuewise, CustomFunctorsWithTheirDerivatives)
{
    // f(x) = x^3 as Kokkos functors, against the built-in power; with f'' the tangent graph is again
    // differentiable exactly, without it the derivative's own derivative is unknown.
    const auto M = grid(3);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto f = KOKKOS_LAMBDA(Scalar x) { return x * x * x; };
    const auto df = KOKKOS_LAMBDA(Scalar x) { return 3 * x * x; };
    const auto d2f = KOKKOS_LAMBDA(Scalar x) { return 6 * x; };
    const auto cube = PointwiseMap::on_values(V1, f, df, d2f, "cube");
    const auto cube1 = PointwiseMap::on_values(V1, f, df, "cube");
    EXPECT_TRUE(cube->is_on_values());
    ASSERT_TRUE(cube->derivative_map());
    EXPECT_FALSE(cube1->derivative_map());
    const Expr u = Expr::argument(V1, "u");
    const Form x = test::random_form(V1);
    const auto G = ComposedOperator::create({(*cube)(u), valuewise::pow(u, 3.0)}, {u});
    MultiForm y(G->ranges());
    G->apply({&x}, y.pointers());
    EXPECT_LT(rel_diff(y[0], y[1]), 1e-14);
    test::check_nonlinear_contract(*cube, x, "cube");
    check_sweeps({(*cube)(u)}, {u}, "cube");
    const Expr du = Expr::argument(V1, "du");
    check_sweeps({tangent((*cube)(u), {{u, du}})}, {u, du}, "cube tangent");
    EXPECT_TRUE(ComposedOperator::create({tangent((*cube)(u), {{u, du}})}, {u, du})->has_exact_jacobian());
    EXPECT_FALSE(ComposedOperator::create({tangent((*cube1)(u), {{u, du}})}, {u, du})->has_exact_jacobian());
}

TEST(Valuewise, ErrorsNameTheTypes)
{
    const auto M = grid(2);
    const auto V1 = M->space(1, Orientation::Straight), V0 = M->space(0, Orientation::Straight);
    const Expr a = Expr::argument(V1, "a"), b = Expr::argument(V0, "b");
    EXPECT_THROW((void)valuewise::multiply(a, b), TypeError);
    EXPECT_THROW((void)valuewise::multiply(test::random_form(V1), test::random_form(V0)), TypeError);
    EXPECT_THROW((void)PointwiseMap::on_values(nullptr, PointwiseFunction::Exp), Error);
    EXPECT_THROW((void)valuewise::constant(nullptr, 1), Error);
}

TEST(LayoutIdentity, DualFacesAndPrimalEdges)
{
    const auto M = grid(3, false);
    const auto S1 = M->space(1, Orientation::Straight);
    const auto T2 = S1->dual_space(); // dual faces, numbered like the primal edges (straight-on-primal)
    const OpPtr I = layout_identity(S1, T2);
    EXPECT_EQ(I->domain(), S1);
    EXPECT_EQ(I->range(), T2);
    const Form x = test::random_form(S1);
    const Form y = (*I)(x);
    EXPECT_EQ(raw_diff(y, x), 0);
    test::check_linear_contract(I, "layout identity", {.pairing = false});
    test::check_linear_contract(layout_identity(T2, S1), "layout identity back", {.pairing = false});
    // As a graph node.
    const Expr u = Expr::argument(S1, "u");
    const auto G = ComposedOperator::create((*I)(valuewise::multiply(u, u)), {u});
    EXPECT_EQ(G->structure(), Structure::Nonlinear);
    EXPECT_EQ(raw_diff((*G)(x), valuewise::multiply(x, x)), 0);
    // Spaces of different layouts.
    EXPECT_THROW((void)layout_identity(S1, M->space(2, Orientation::Straight)), TypeError);
    EXPECT_THROW((void)layout_identity(nullptr, S1), Error);
}

TEST(FiberMap, SumCopyAndRotationOfFiberValues)
{
    for (int n = 2; n <= 3; ++n) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const auto M = grid(n, false);
        const auto H = M->space(n, Orientation::Twisted);
        const auto V = M->space(FormType{n, Orientation::Twisted, Bundle::cotangent(n, Orientation::Straight)});
        const OpPtr sum = fiber_map(V, H, std::vector<Scalar>(static_cast<std::size_t>(n), 1));
        const OpPtr copy = fiber_map(H, V, std::vector<Scalar>(static_cast<std::size_t>(n), 1));
        // The rotation (a, b, ...) -> (b, -a, ...) of the first two components.
        std::vector<Scalar> R(static_cast<std::size_t>(n * n), 0);
        R[1] = 1;
        R[static_cast<std::size_t>(n)] = -1;
        for (int k = 2; k < n; ++k) R[static_cast<std::size_t>(k * n + k)] = 2;
        const OpPtr rot = fiber_map(V, V, R);
        const Form x = test::random_form(V), h = test::random_form(H);
        const auto xs = owned(x), hs = owned(h), ys = owned((*sum)(x)), cs = owned((*copy)(h)), rs = owned((*rot)(x));
        const std::size_t cells = hs.size();
        ASSERT_EQ(xs.size(), cells * static_cast<std::size_t>(n));
        Real err = 0;
        for (std::size_t c = 0; c < cells; ++c) {
            Scalar t = 0;
            for (int k = 0; k < n; ++k) {
                t += xs[c * n + k];
                err = std::max(err, std::abs(cs[c * n + k] - hs[c]));
            }
            err = std::max(err, std::abs(ys[c] - t));
            err = std::max(err, std::abs(rs[c * n] - xs[c * n + 1]));
            err = std::max(err, std::abs(rs[c * n + 1] + xs[c * n]));
            for (int k = 2; k < n; ++k) err = std::max(err, std::abs(rs[c * n + k] - 2 * xs[c * n + k]));
        }
        EXPECT_LT(global_max(err), 1e-14);
        // The copy is the transpose of the sum.
        EXPECT_EQ(raw_diff((*transpose(sum))(h), (*copy)(h)), 0);
        test::check_linear_contract(sum, "fiber sum", {.pairing = false});
        test::check_linear_contract(copy, "fiber copy", {.pairing = false});
        test::check_linear_contract(rot, "fiber rotation", {.pairing = false});
        // As graph nodes: K = 1/2 sum m.m / h, with its gradient against the formula.
        const Expr m = Expr::argument(V, "m"), hh = Expr::argument(H, "h");
        const auto G = ComposedOperator::create(
            {(*sum)(valuewise::divide(valuewise::multiply(m, m), (*copy)(hh)))}, {m, hh});
        const Form hp = positive_form(H);
        MultiForm args = G->domains()->zeros();
        VecCopy(x.global_vec(), args[0].global_vec());
        VecCopy(hp.global_vec(), args[1].global_vec());
        MultiForm kout = G->ranges()->zeros();
        G->apply(args, kout);
        const auto ks = owned(kout[0]), hps = owned(hp);
        err = 0;
        for (std::size_t c = 0; c < cells; ++c) {
            Scalar t = 0;
            for (int k = 0; k < n; ++k) t += xs[c * n + k] * xs[c * n + k] / hps[c];
            err = std::max(err, std::abs(ks[c] - t) / std::abs(t));
        }
        EXPECT_LT(global_max(err), 1e-14);
        // On boundary forms, which have no grid of their own to write statements on.
        const auto B = M->boundary_space(n - 1, Orientation::Straight, V->type().bundle);
        const OpPtr wall = fiber_map(B, B, R);
        test::check_linear_contract(wall, "fiber rotation on the boundary", {.pairing = false, .kernels = false});
        // Wrong matrix sizes and spaces of other cells.
        EXPECT_THROW((void)fiber_map(V, H, {1}), TypeError);
        EXPECT_THROW((void)fiber_map(M->space(1, Orientation::Straight), H, {1}), TypeError);
        EXPECT_THROW((void)fiber_map(nullptr, H, {1}), Error);
    }
}

TEST(FrozenApply, AnOperatorOnHeldCoefficientsAsANode)
{
    // T(X, a) w = the derivative in X of the interior product i_X a at (X, a), held by reference.
    for (int n = 2; n <= 3; ++n) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const auto M = grid(n, true);
        const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Straight);
        const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5));
        Form Xh = XS->zeros(), ah = V->zeros();
        const OpPtr T = ip->approximate_jacobian_left(Xh, ah);
        const OpPtr TT = T->pairing_adjoint();
        const Expr X = Expr::argument(XS, "X"), a = Expr::argument(V, "a"), w = Expr::argument(XS, "w"),
                   b = Expr::argument(T->range()->dual_space(), "b");
        const Expr y = frozen_apply(T, {{&Xh, X}, {&ah, a}}, w, "transport");
        const Expr z = frozen_apply(TT, {{&Xh, X}, {&ah, a}}, b);
        const auto G = ComposedOperator::create({y, z}, {X, a, w, b});
        MultiForm args = G->domains()->zeros();
        const Form X0 = test::random_form(XS), a0 = test::random_form(V), w0 = test::random_form(XS),
                   b0 = test::random_form(T->range()->dual_space());
        VecCopy(X0.global_vec(), args[0].global_vec());
        VecCopy(a0.global_vec(), args[1].global_vec());
        VecCopy(w0.global_vec(), args[2].global_vec());
        VecCopy(b0.global_vec(), args[3].global_vec());
        MultiForm out = G->ranges()->zeros();
        G->apply(args, out);
        // The same as the operator built at (X0, a0) directly, and its pairing adjoint.
        const OpPtr T0 = ip->approximate_jacobian_left(X0, a0);
        EXPECT_LT(scaled_diff(out[0], (*T0)(w0)), 1e-13);
        EXPECT_LT(scaled_diff(out[1], (*T0->pairing_adjoint())(b0)), 1e-13);
        // At other coefficients the node follows them.
        const Form X1 = test::random_form(XS);
        VecCopy(X1.global_vec(), args[0].global_vec());
        MultiForm out1 = G->ranges()->zeros();
        G->apply(args, out1);
        EXPECT_LT(scaled_diff(out1[0], (*ip->approximate_jacobian_left(X1, a0))(w0)), 1e-13);
        // A held form written outside the graph is copied again before the next use.
        VecSet(Xh.global_vec(), 0);
        MultiForm out2 = G->ranges()->zeros();
        G->apply(args, out2);
        EXPECT_EQ(raw_diff(out2[0], out1[0]), 0);
        // Linear in w with derivative T; the coefficients are frozen: no exact Jacobian, and the approximate one
        // has T in the w block and nothing from X and a.
        EXPECT_THROW((void)G->jacobian(args), TypeError);
        const auto J = G->jacobian(args, Linearization::Approximate);
        MultiForm dir = G->domains()->zeros();
        VecCopy(X0.global_vec(), dir[0].global_vec());
        VecCopy(a0.global_vec(), dir[1].global_vec());
        VecCopy(w0.global_vec(), dir[2].global_vec());
        MultiForm Jd = J->ranges()->zeros();
        J->apply(dir, Jd);
        EXPECT_LT(scaled_diff(Jd[0], (*ip->approximate_jacobian_left(X1, a0))(w0)), 1e-13);
        test::check_linear_contract(J->block(0, 2), "frozen transport derivative", {.pairing = false});
    }
}

TEST(FrozenApply, FollowsFreshViewsOfTheSameOrOtherVectors)
{
    // A nonlinear solver hands the graph a new view of its work vectors at every evaluation; a new view can
    // sit at a freed view's address with the same state, so the node must not take it for the old one (and
    // all ranks must decide alike, or the ghost exchange of the held forms deadlocks).
    const auto M = grid(2, true);
    const auto XS = M->space(1, Orientation::Twisted), V = M->space(2, Orientation::Straight);
    const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5));
    Form Xh = XS->zeros(), ah = V->zeros();
    const OpPtr T = ip->approximate_jacobian_left(Xh, ah);
    const Expr X = Expr::argument(XS, "X"), a = Expr::argument(V, "a"), w = Expr::argument(XS, "w");
    const auto G = ComposedOperator::create({frozen_apply(T, {{&Xh, X}, {&ah, a}}, w)}, {X, a, w});
    const Form a0 = test::random_form(V), w0 = test::random_form(XS);
    std::vector<MultiForm> states;
    std::vector<Form> expected;
    for (int k = 0; k < 2; ++k) {
        states.push_back(G->domains()->zeros());
        const Form Xk = test::random_form(XS);
        VecCopy(Xk.global_vec(), states.back()[0].global_vec());
        VecCopy(a0.global_vec(), states.back()[1].global_vec());
        VecCopy(w0.global_vec(), states.back()[2].global_vec());
        expected.push_back((*ip->approximate_jacobian_left(Xk, a0))(w0));
    }
    Vec work;
    VecDuplicate(states[0].global_vec(), &work);
    for (int round = 0; round < 6; ++round) {
        const int k = round % 2;
        SCOPED_TRACE("round " + std::to_string(round));
        MultiForm out = G->ranges()->zeros();
        {
            // The same work vector with new values, as in a finite-difference Jacobian product.
            VecCopy(states[k].global_vec(), work);
            const MultiForm view = MultiForm::view_of(G->domains(), work);
            G->apply(view, out);
        }
        EXPECT_LT(raw_diff(out[0], expected[k]), 1e-13);
        {
            // Another vector.
            const MultiForm view = MultiForm::view_of(G->domains(), states[1 - k].global_vec());
            G->apply(view, out);
        }
        EXPECT_LT(raw_diff(out[0], expected[1 - k]), 1e-13);
    }
    VecDestroy(&work);
}

TEST(BilinearTranspose, WedgeInEitherArgument)
{
    for (int n = 2; n <= 3; ++n) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const auto M = grid(n, false);
        const auto S0 = M->space(0, Orientation::Straight), S1 = M->space(1, Orientation::Straight);
        const auto W = Wedge::create(S0, S1, CupProduct::create(CupProduct::Variant::Symmetrized));
        const BilinearPtr TL = transpose_left(W), TR = transpose_right(W);
        EXPECT_EQ(TL->left(), S1);
        EXPECT_EQ(TL->right(), W->range());
        EXPECT_EQ(TL->range(), S0);
        EXPECT_EQ(TR->left(), S0);
        EXPECT_EQ(TR->range(), S1);
        const Form a = test::random_form(S0), b = test::random_form(S1), w = test::random_form(W->range());
        // <T(b, w), a> = <w, B(a, b)> = <T(a, w), b> as coefficient vectors.
        PetscScalar lhs, rhs, mid;
        const Form B = (*W)(a, b), L = (*TL)(b, w), R = (*TR)(a, w);
        VecDot(w.global_vec(), B.global_vec(), &mid);
        VecDot(L.global_vec(), a.global_vec(), &lhs);
        VecDot(R.global_vec(), b.global_vec(), &rhs);
        EXPECT_NEAR(PetscRealPart(lhs), PetscRealPart(mid), 1e-12 * std::abs(PetscRealPart(mid)) + 1e-14);
        EXPECT_NEAR(PetscRealPart(rhs), PetscRealPart(mid), 1e-12 * std::abs(PetscRealPart(mid)) + 1e-14);
        // The fixed-argument operators of the transposes and their own transposes.
        test::check_linear_contract(TL->fix_left(b), "transpose_left fix_left", {.pairing = false});
        test::check_linear_contract(TL->fix_right(w), "transpose_left fix_right", {.pairing = false});
        test::check_linear_contract(TR->fix_left(a), "transpose_right fix_left", {.pairing = false});
        test::check_linear_contract(TR->fix_right(w), "transpose_right fix_right", {.pairing = false});
        EXPECT_LT(rel_diff((*TL->fix_right(w))(b), L), 1e-14);
        // The fixed-weight operators assemble by coloring, and follow later changes of the weight.
        for (const BilinearPtr& T : {TL, TR}) {
            Form wv = test::random_form(W->range());
            const OpPtr F = T->fix_right(wv);
            for (int pass = 0; pass < 2; ++pass) {
                Mat A = F->assemble();
                const Form p = test::random_form(F->domain());
                Form y = F->range()->zeros(), ya = F->range()->zeros();
                F->apply(p, y);
                MatMult(A, p.global_vec(), ya.global_vec());
                EXPECT_LT(rel_diff(ya, y), 1e-13) << "pass " << pass;
                MatDestroy(&A);
                wv.axpy(0.5, test::random_form(W->range()));
            }
        }
        // L(x)^T D L(x) a as a graph: bilinear nodes, their derivatives and adjoints.
        const Expr x = Expr::argument(S1, "x"), s = Expr::argument(S0, "s");
        const Expr f = (*W)(s, x);
        const Expr g = (*TL)(x, valuewise::multiply(valuewise::abs(x), f));
        check_sweeps({g}, {s, x}, "L^T D L");
        const auto G = ComposedOperator::create(g, {s, x});
        Form want = (*TL)(b, valuewise::multiply(valuewise::abs(b), (*W)(a, b)));
        Form y = S0->zeros();
        G->apply(std::vector<const Form*>{&a, &b}, y);
        EXPECT_LT(rel_diff(y, want), 1e-14);
    }
}

namespace {

// u^2 v: not linear in its first argument.
class SquareTimes final : public BilinearOperator {
public:
    explicit SquareTimes(SpacePtr V) : V_(std::move(V)) {}
    const SpacePtr& left() const noexcept override { return V_; }
    const SpacePtr& right() const noexcept override { return V_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const Form& a, const Form& b, Form& c) const override
    {
        VecPointwiseMult(c.global_vec(), a.global_vec(), a.global_vec());
        VecPointwiseMult(c.global_vec(), c.global_vec(), b.global_vec());
    }
    bool is_linear_in_left() const noexcept override { return false; }

private:
    SpacePtr V_;
};

} // namespace

TEST(BilinearTranspose, NeedsLinearity)
{
    const auto M = grid(2);
    const auto V = M->space(0, Orientation::Straight);
    const auto B = std::make_shared<const SquareTimes>(V);
    EXPECT_THROW((void)transpose_left(B), TypeError);
    const BilinearPtr T = transpose_right(B); // linear in b: T(a, w) = a^2 w
    EXPECT_FALSE(T->is_linear_in_left());
    const Form a = positive_form(V), w = test::random_form(V);
    EXPECT_LT(rel_diff((*T)(a, w), valuewise::multiply(valuewise::multiply(a, a), w)), 1e-14);
    EXPECT_THROW((void)transpose_left(nullptr), Error);
}
