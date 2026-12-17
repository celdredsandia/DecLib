// The stencil representation (src/ir/): lowered programs of composed
// operators, evaluated by the host evaluator, against the node-by-node
// evaluation, and the printed form of a few programs (golden files in
// tests/golden/ir/; DECLIB_UPDATE_GOLDEN=1 rewrites them).
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "operator_contract.hpp"

#include "ir/evaluate.hpp"
#include "ir/lower.hpp"

using namespace declib;

namespace {

constexpr Real tol = 1e-12;

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};
constexpr Orientation orientations[] = {Orientation::Straight, Orientation::Twisted};

// A grid with unequal axes (and so unequal measure ratios), with the
// layout of the grid kind along every axis.
std::shared_ptr<const DiscreteManifold> grid(int n, const test::GridKind& g, const GridMapping& m)
{
    PetscInt N = n == 1 ? 12 : n == 2 ? 6 : 4;
    if (!g.periodic && test::is_shifted(g.layout)) N = std::max<PetscInt>(N, stag::shifted_layout_min_cells);
    return test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {g.periodic, g.periodic, g.periodic}, m, 1,
                                   {g.layout, g.layout, g.layout});
}

std::string label(int n, const test::GridKind& g, const GridMapping& m, Orientation o)
{
    return std::to_string(n) + "D, " + test::grid_label(g.periodic, g.layout) + ", " + test::mapping_name(m) + ", " +
           (o == Orientation::Straight ? "straight" : "twisted");
}

// A form with random values and, where the space has them, natural
// boundary data (the reads outside the domain).
Form argument_form(const SpacePtr& V, Real phase)
{
    Form x = test::random_form(V);
    (void)test::detail::give_natural_data(x, phase);
    return x;
}

// A form with values in [0.5, 1.5] (densities on n-forms), for logs and powers.
Form positive_form(const SpacePtr& V)
{
    Form x = test::random_form(V);
    VecScale(x.global_vec(), 0.5);
    VecShift(x.global_vec(), 1);
    if (V->type().degree == V->manifold().dimension() && V->type().degree > 0)
        VecPointwiseMult(x.global_vec(), x.global_vec(), pointwise::cell_measures(V).global_vec());
    return x;
}

// The lowered program of G has `opaque` opaque steps, and its host
// evaluation equals G's node-by-node evaluation to round-off, data included.
void expect_equivalent(const ComposedPtr& G, const std::vector<const Form*>& x, int opaque, const std::string& what)
{
    const ir::Program p = ir::lower(*G);
    EXPECT_EQ(p.opaque_steps(), opaque) << what << "\n" << p.print();
    std::vector<Form> ref, got;
    std::vector<Form*> rp, gp;
    for (int i = 0; i < G->num_outputs(); ++i) {
        ref.push_back(G->range(i)->zeros());
        got.push_back(G->range(i)->zeros());
    }
    for (int i = 0; i < G->num_outputs(); ++i) {
        rp.push_back(&ref[static_cast<std::size_t>(i)]);
        gp.push_back(&got[static_cast<std::size_t>(i)]);
    }
    G->apply(x, rp);
    ir::evaluate(p, x, gp);
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const Real scale = std::max<Real>(1, test::detail::full_norm(ref[i]));
        EXPECT_LE(test::detail::full_norm(test::detail::full_diff(got[i], ref[i])), tol * scale)
            << what << ", output " << i << "\n"
            << p.print();
    }
}

std::string golden_path(const std::string& name)
{
    return std::string(DECLIB_TEST_SOURCE_DIR) + "/golden/ir/" + name + ".txt";
}

void expect_golden(const ir::Program& p, const std::string& name)
{
    const std::string text = p.print();
    const std::string path = golden_path(name);
    int rank = 0;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    if (std::getenv("DECLIB_UPDATE_GOLDEN")) {
        if (rank == 0) std::ofstream(path) << text;
        return;
    }
    std::ifstream in(path);
    ASSERT_TRUE(in.good()) << "missing golden file " << path << "; run with DECLIB_UPDATE_GOLDEN=1 to write it";
    std::stringstream s;
    s << in.rdbuf();
    EXPECT_EQ(text, s.str()) << "the printed program differs from " << path;
}

} // namespace

TEST(IR, BuilderSharesEqualExpressionsAndKeepsExactSimplifications)
{
    const auto M = test::make_manifold(2, 6, true);
    const auto V = M->space(1, Orientation::Straight);
    ir::Program p("test", 2);
    const int u = p.add_form_field(ir::Role::Argument, V, 0, 0, "u");
    const ir::Ref a = p.read(u, 1, 0, {1, 0, 0});
    const ir::Ref b = p.read(u, 1, 0);
    EXPECT_EQ(p.read(u, 1, 0, {1, 0, 0}), a);
    EXPECT_EQ(p.add(a, b), p.add(b, a));                   // commutative operands in one order
    EXPECT_EQ(p.multiply(p.constant(1), a), a);            // 1 x = x
    EXPECT_EQ(p.multiply(p.constant(-1), a), p.negate(a)); // (-1) x = -x
    EXPECT_EQ(p.add(p.negate(b), a), p.subtract(a, b));    // -b + a = a - b
    EXPECT_EQ(p.negate(p.negate(a)), a);
    EXPECT_NE(p.subtract(a, b), p.subtract(b, a));
    EXPECT_NE(p.scalar(2), p.scalar(2));                   // run-time scalars are never merged
    EXPECT_THROW((void)p.read(u, 0, 0), Error);            // a 1-form has no values on vertices
    EXPECT_THROW((void)p.read(u, 1, 0, {0, 0, 1}), Error); // no third axis
    EXPECT_EQ(p.print(p.subtract(a, p.add(b, a))), "a0[x](p+x) - (a0[x](p+x) + a0[x](p))");
    EXPECT_EQ(p.print(p.multiply(p.subtract(a, b), p.scalar(0.5))), "(a0[x](p+x) - a0[x](p)) * s2");
}

TEST(IR, ExteriorDerivativesAndStarsMatchTheNodeByNodeEvaluation)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : test::grid_kinds)
            for (const auto& m : mappings) {
                const auto M = grid(n, g, m);
                for (const Orientation o : orientations)
                    for (int k = 0; k < n; ++k) {
                        const std::string what = label(n, g, m, o) + ", k = " + std::to_string(k);
                        const auto V = M->space(k, o);
                        const auto d = ExteriorDerivative::create(V);
                        const auto s = HodgeStar::create(d->range());
                        const Expr u = Expr::argument(V, "u");
                        // d u, star d u, and d of the star (on the other complex, reading natural data).
                        const Form x = argument_form(V, 0.3);
                        expect_equivalent(ComposedOperator::create((*d)(u), {u}), {&x}, 0, what + ", d");
                        expect_equivalent(ComposedOperator::create((*s)((*d)(u)), {u}), {&x}, 0, what + ", star d");
                        if (k > 0) {
                            const auto W = HodgeStar::create(V)->range();
                            const auto dt = ExteriorDerivative::create(W);
                            const Expr w = Expr::argument(W, "w");
                            const Form y = argument_form(W, 0.7);
                            const auto D = ComposedOperator::create((*dt)(w), {w});
                            expect_equivalent(D, {&y}, 0, what + ", d on the other complex");
                            if (y.has_data()) {
                                // The natural data change the result: the comparison covers the reads outside the
                                // domain.
                                Form y0 = y.copy();
                                y0.clear_data();
                                EXPECT_GT(test::diff_max((*D)(y), (*D)(y0)), 1e-3) << what;
                            }
                        }
                        // The Hodge Laplacian pattern star d star d plus a pointwise term on 0-forms.
                        if (k == 0) {
                            const auto s1 = HodgeStar::create(d->range());
                            const auto d1 = ExteriorDerivative::create(s1->range());
                            const auto s0 = HodgeStar::create(d1->range());
                            const Expr L = (*s0)((*d1)((*s1)((*d)(u)))) + pointwise::pow(u, 3);
                            expect_equivalent(ComposedOperator::create(L, {u}), {&x}, 0, what + ", Laplacian");
                        }
                    }
            }
}

TEST(IR, CovariantDerivativesOfVectorValuedFormsMatch)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : {test::grid_kinds[0], test::grid_kinds[1], test::grid_kinds[3]})
            for (const auto& m : mappings) {
                const auto M = grid(n, g, m);
                for (const Orientation o : orientations)
                    for (int k = 0; k < n; ++k) {
                        const std::string what = label(n, g, m, o) + ", k = " + std::to_string(k) + ", fiber rank 2";
                        const auto V = M->space(k, o, Bundle::trivial(2));
                        const auto d = CovariantExteriorDerivative::create(V);
                        const auto s = HodgeStar::create(d->range());
                        const Expr u = Expr::argument(V, "u");
                        const Form x = argument_form(V, 0.4);
                        expect_equivalent(ComposedOperator::create((*s)((*d)(u)) - 0.5 * (*s)((*d)(u)), {u}), {&x}, 0,
                                          what);
                    }
            }
}

TEST(IR, PointwiseAndValueWiseOperationsMatch)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : {test::grid_kinds[0], test::grid_kinds[2]})
            for (const auto& m : mappings) {
                const auto M = grid(n, g, m);
                for (const Orientation o : orientations)
                    for (const int k : {0, n}) {
                        const std::string what = label(n, g, m, o) + ", k = " + std::to_string(k);
                        const auto V = M->space(k, o);
                        const Expr a = Expr::argument(V, "a"), b = Expr::argument(V, "b");
                        const Form x = positive_form(V), y = positive_form(V);
                        const std::vector<const Form*> xy{&x, &y};
                        // A fused chain, its unfused pieces (shared nodes are outputs and stay out of chains),
                        // and every built-in binary.
                        expect_equivalent(ComposedOperator::create(pointwise::exp(a) * b + 3.0 * a - 1.0, {a, b}), xy,
                                          0, what + ", fused chain");
                        const Expr e = pointwise::log(a), q = e / b;
                        expect_equivalent(
                            ComposedOperator::create(std::vector<Expr>{e, q, pointwise::sqrt(q * q)}, {a, b}), xy, 0,
                            what + ", shared nodes");
                        expect_equivalent(
                            ComposedOperator::create(std::vector<Expr>{pointwise::pow(a, b), pointwise::atan2(a, b),
                                                                       pointwise::min(a, b), pointwise::max(a, b),
                                                                       pointwise::pow(a, 2.5), a - b},
                                                     {a, b}),
                            xy, 0, what + ", binaries");
                    }
                // Value-wise operations on every degree.
                for (int k = 0; k <= n; ++k) {
                    const std::string what =
                        label(n, g, m, Orientation::Straight) + ", value-wise, k = " + std::to_string(k);
                    const auto V = M->space(k, Orientation::Straight);
                    const Expr a = Expr::argument(V, "a"), b = Expr::argument(V, "b");
                    Form x = test::random_form(V), y = test::random_form(V);
                    VecShift(x.global_vec(), 2);
                    const std::vector<const Form*> xy{&x, &y};
                    expect_equivalent(ComposedOperator::create(
                                          valuewise::multiply(valuewise::exp(a), b) + 0.25 * valuewise::log(a), {a, b}),
                                      xy, 0, what + ", fused");
                    expect_equivalent(
                        ComposedOperator::create(
                            std::vector<Expr>{valuewise::max(a, b), valuewise::tanh(b), valuewise::pow(a, -1.5)},
                            {a, b}),
                        xy, 0, what);
                }
            }
}

TEST(IR, OpaqueNodesAndParametersJoinLoweredSteps)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : {test::grid_kinds[0], test::grid_kinds[1]}) {
            const auto M = grid(n, g, GridMapping::straight_on_primal());
            const std::string what = label(n, g, GridMapping::straight_on_primal(), Orientation::Straight);
            const auto V0 = M->space(0, Orientation::Straight);
            const auto V1 = M->space(1, Orientation::Straight);
            const auto d0 = ExteriorDerivative::create(V0);
            const auto w = Wedge::create(V0, V1, CupProduct::create());
            const Form c = test::random_form(V1);
            const Expr f = Expr::argument(V0, "f"), q = Expr::parameter(c, "c");
            // The wedge is opaque; the d before it and the combination after it are lowered.
            const Expr e = (*w)(f, (*d0)(f)) + 2.0 * (*d0)(f)-q;
            const Form x = test::random_form(V0);
            expect_equivalent(ComposedOperator::create(e, {f}), {&x}, 1, what + ", wedge");
            // An argument as an output, next to a lowered one.
            expect_equivalent(ComposedOperator::create(std::vector<Expr>{f, (*d0)(f)}, {f}), {&x}, 0,
                              what + ", argument output");
        }
}

TEST(IR, PrintedPrograms)
{
    {
        // The first operator of the plan: star d star d u + u^3 on a 2D periodic grid.
        const auto M = test::make_manifold(2, 4, true);
        const auto V0 = M->space(0, Orientation::Straight);
        const auto d0 = ExteriorDerivative::create(V0);
        const auto s1 = HodgeStar::create(d0->range());
        const auto d1 = ExteriorDerivative::create(s1->range());
        const auto s2 = HodgeStar::create(d1->range());
        const Expr u = Expr::argument(V0, "u");
        const auto G = ComposedOperator::create((*s2)((*d1)((*s1)((*d0)(u)))) + pointwise::pow(u, 3), {u}, "laplacian");
        expect_golden(ir::lower(*G), "laplacian_2d");
    }
    {
        // A fused chain, a value-wise map and an opaque wedge on a bounded 1D grid with natural data.
        const auto M = test::make_manifold(1, 12, false, GridMapping::twisted_on_primal());
        const auto V0 = M->space(0, Orientation::Straight);
        const auto V1 = M->space(1, Orientation::Straight);
        const auto d0 = ExteriorDerivative::create(V0);
        const auto w = Wedge::create(V0, V1, CupProduct::create());
        const Expr a = Expr::argument(V0, "a");
        const Expr chain = pointwise::exp(a) * a + 3.0 * a - 1.0;
        const Expr grad = (*d0)(a);
        const auto G = ComposedOperator::create(std::vector<Expr>{chain, valuewise::sin(grad) - 0.5 * (*w)(a, grad)},
                                                {a}, "mixed");
        expect_golden(ir::lower(*G), "mixed_1d");
    }
}
