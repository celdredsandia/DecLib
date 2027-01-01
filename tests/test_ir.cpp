// The stencil representation (src/ir/): lowered programs of composed
// operators, evaluated by the host evaluator, against the node-by-node
// evaluation, and the printed form of a few programs (golden files in
// tests/golden/ir/; DECLIB_UPDATE_GOLDEN=1 rewrites them).
#include <cstdlib>
#include <functional>
#include <map>
#include <fstream>
#include <sstream>

#include "operator_contract.hpp"
#include "mapped_common.hpp"

#include "declib/operators/boundary_nodes.hpp"
#include "declib/operators/essential.hpp"
#include "declib/operators/skew.hpp"
#include "ir/derivative.hpp"
#include "ir/evaluate.hpp"
#include "ir/group.hpp"
#include "ir/lower.hpp"
#include "operators/composed_impl.hpp"
#include "stag/collocation_tables.hpp"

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

// The lowered program of G has `opaque` opaque steps (not checked if
// negative), and its host evaluation equals G's node-by-node evaluation to
// round-off, data included.
void expect_equivalent(const ComposedPtr& G, const std::vector<const Form*>& x, int opaque, const std::string& what)
{
    const ir::Program p = ir::lower(*G);
    if (opaque >= 0) EXPECT_EQ(p.opaque_steps(), opaque) << what << "\n" << G->explain() << "\n" << p.print();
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

namespace {

// An operator without a lowering (a stand-in for the nodes that stay
// opaque): another operator applied as it is.
class NoLowering final : public LinearOperator {
public:
    explicit NoLowering(OpPtr A) : A_(std::move(A)) {}
    const SpacePtr& domain() const noexcept override { return A_->domain(); }
    const SpacePtr& range() const noexcept override { return A_->range(); }
    void apply(const Form& x, Form& y) const override { A_->apply(x, y); }
    void apply_transpose(const Form& y, Form& x) const override { A_->apply_transpose(y, x); }
    Mat assemble(MatType type) const override { return A_->assemble(type); }
    std::string name() const override { return "opaque " + A_->name(); }

private:
    OpPtr A_;
};

} // namespace

TEST(IR, OpaqueNodesAndParametersJoinLoweredSteps)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : {test::grid_kinds[0], test::grid_kinds[1]}) {
            const auto M = grid(n, g, GridMapping::straight_on_primal());
            const std::string what = label(n, g, GridMapping::straight_on_primal(), Orientation::Straight);
            const auto V0 = M->space(0, Orientation::Straight);
            const auto V1 = M->space(1, Orientation::Straight);
            const auto d0 = ExteriorDerivative::create(V0);
            const auto opaque = std::make_shared<const NoLowering>(identity(V1));
            const Form c = test::random_form(V1);
            const Expr f = Expr::argument(V0, "f"), q = Expr::parameter(c, "c");
            // An opaque node; the d before it and the combination after it are lowered.
            const Expr e = (*opaque)((*d0)(f)) + 2.0 * (*d0)(f)-q;
            const Form x = test::random_form(V0);
            expect_equivalent(ComposedOperator::create(e, {f}), {&x}, 1, what + ", opaque node");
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
        // A fused chain, a value-wise map and a cup product on a bounded 1D grid with natural data.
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
    {
        // A form scaled by a normalized pairing and by a number: the reductions before the statements.
        const auto M = test::make_manifold(1, 12, true);
        const auto V0 = M->space(0, Orientation::Straight);
        const auto G = GlobalSpace::create(M, 2);
        const Expr a = Expr::argument(V0, "a"), b = Expr::argument(V0->dual_space(), "b"), g = Expr::argument(G, "g");
        const Expr y = pair(a, b) / scalar::sqrt(inner(a, a) + 1.0) * a + component(g, 1) * max_of(a) * a;
        expect_golden(ir::lower(*ComposedOperator::create(y, {a, b, g}, "normalized")), "reductions_1d");
    }
}

namespace {

// A lowered step appended to p: field `out` (a new value field on `space`)
// written by `statements` that read `inputs`.
int add_lowered_step(ir::Program& p, const SpacePtr& space, const std::vector<int>& inputs, int node,
                     const std::function<std::vector<ir::Statement>(int out)>& statements)
{
    const int out = p.add_form_field(ir::Role::Value, space, -1, node, "derivative");
    ir::Step s;
    s.node = node;
    s.name = "derivative";
    s.output = out;
    s.inputs = inputs;
    s.lowered = true;
    s.statements = statements(out);
    p.add_step(std::move(s));
    p.add_output(out);
    return out;
}

// Expression r with the reads of value fields replaced by the statements
// that write them (inlined recursively): an expression of the arguments.
ir::Ref inlined(ir::Program& p, ir::Ref r)
{
    std::map<std::pair<int, std::pair<unsigned, int>>, ir::Ref> writes;
    for (const auto& s : p.steps())
        for (const auto& st : s.statements) writes[{st.field, {st.stratum, st.component}}] = st.value;
    std::map<ir::Ref, ir::Ref> memo;
    std::function<ir::Ref(ir::Ref)> walk = [&](ir::Ref x) -> ir::Ref {
        if (auto it = memo.find(x); it != memo.end()) return it->second;
        const ir::Node n = p.node(x);
        ir::Ref y = x;
        switch (n.op) {
        case ir::Op::Read: {
            const ir::Access acc = p.accesses()[static_cast<std::size_t>(n.index)];
            if (auto w = writes.find({acc.field, {acc.stratum, acc.component}}); w != writes.end())
                y = ir::shifted(p, walk(w->second), acc.offset);
            break;
        }
        case ir::Op::Negate: y = p.negate(walk(n.a)); break;
        case ir::Op::Add: y = p.add(walk(n.a), walk(n.b)); break;
        case ir::Op::Subtract: y = p.subtract(walk(n.a), walk(n.b)); break;
        case ir::Op::Multiply: y = p.multiply(walk(n.a), walk(n.b)); break;
        case ir::Op::Divide: y = p.divide(walk(n.a), walk(n.b)); break;
        case ir::Op::Function: y = p.function(static_cast<PointwiseFunction>(n.index), walk(n.a)); break;
        case ir::Op::Power: y = p.power(walk(n.a), n.value); break;
        case ir::Op::Binary: y = p.binary(static_cast<PointwiseBinary>(n.index), walk(n.a), walk(n.b)); break;
        default: break;
        }
        memo[x] = y;
        return y;
    };
    return walk(r);
}

} // namespace

TEST(IR, TangentAndAdjointStatementsMatchTheGraphDerivatives)
{
    // One fused statement of two arguments with every built-in function and
    // binary operation (on 0-forms and, with measures, on top forms):
    // its tangent statements against the node-by-node tangent operator, its
    // adjoint statements in each argument against the adjoint operator.
    for (int n = 1; n <= 3; ++n)
        for (const bool periodic : {true, false})
            for (const int degree : {0, n}) {
                const std::string what = std::to_string(n) + "D, " + (periodic ? "periodic" : "bounded") + ", degree " +
                                         std::to_string(degree);
                const auto M = test::make_box_manifold(n, {6, 6, 6}, {1.0, 0.7, 1.3}, {periodic, periodic, periodic},
                                                       GridMapping::straight_on_primal(), 1);
                const auto V = M->space(degree, Orientation::Straight);
                const Expr a = Expr::argument(V, "a"), b = Expr::argument(V, "b");
                using namespace pointwise;
                const Expr e = exp(a) * sin(b) + log(a) * sqrt(b) - cos(a) / b + tan(0.3 * a) + atan(b) * tanh(a) +
                               sinh(0.5 * a) * cosh(0.5 * b) + abs(a - b) + asin(0.5 * a) - acos(0.4 * b) +
                               pow(a, 2.0) + pow(b, 3.0) * pow(a, -1.5) + pow(a, b) + atan2(a, b) +
                               min(a, b) * max(a, b) + sign(a - b) * step(b);
                const auto G = ComposedOperator::create(e, {a, b}, "chain");
                ir::Program p = ir::lower(*G);
                // The output's statements with every step inlined: one expression of a and b.
                for (const auto& st : p.steps()) ASSERT_TRUE(st.lowered) << what << "\n" << p.print();
                std::vector<ir::Statement> fwd = p.steps().back().statements;
                for (auto& st : fwd) st.value = inlined(p, st.value);
                int xa = -1, xb = -1;
                for (int f = 0; f < static_cast<int>(p.fields().size()); ++f) {
                    if (p.field(f).role != ir::Role::Argument) continue;
                    (p.field(f).argument == 0 ? xa : xb) = f;
                }
                ASSERT_GE(xa, 0);
                ASSERT_GE(xb, 0);
                const int va = p.add_form_field(ir::Role::Argument, V, 2, -1, "direction of a");
                const int vb = p.add_form_field(ir::Role::Argument, V, 3, -1, "direction of b");
                const int w = p.add_form_field(ir::Role::Argument, V, 4, -1, "covector");
                std::vector<int> ins{xa, xb, va, vb};
                add_lowered_step(p, V, ins, 100, [&](int o) {
                    return ir::tangent_statements(p, fwd, o, [&](const ir::Access& acc) {
                        if (acc.field == xa) return p.read(va, acc.stratum, acc.component, acc.offset);
                        if (acc.field == xb) return p.read(vb, acc.stratum, acc.component, acc.offset);
                        return ir::Ref(-1);
                    });
                });
                const std::vector<int> adj{xa, xb, w};
                for (const int x : {xa, xb})
                    add_lowered_step(p, V, adj, 101 + x,
                                     [&](int o) { return ir::adjoint_statements(p, fwd, x, w, o); });
                const Form x0 = positive_form(V), x1 = positive_form(V);
                const Form v0 = test::random_form(V), v1 = test::random_form(V), wf = test::random_form(V);
                Form y = V->zeros(), t = V->zeros(), z0 = V->zeros(), z1 = V->zeros();
                ir::evaluate(p, {&x0, &x1, &v0, &v1, &wf}, {&y, &t, &z0, &z1});
                // Against the node-by-node derivative operators.
                Form tr = V->zeros(), zr0 = V->zeros(), zr1 = V->zeros();
                G->tangent_operator({}, Linearization::Piecewise)->apply({&x0, &x1, &v0, &v1}, tr);
                G->adjoint_operator({}, Linearization::Piecewise)
                    ->apply(std::vector<const Form*>{&x0, &x1, &wf}, std::vector<Form*>{&zr0, &zr1});
                auto expect_near = [&](const Form& got, const Form& ref, const char* which) {
                    const Real scale = std::max<Real>(1, test::detail::full_norm(ref));
                    EXPECT_LE(test::detail::full_norm(test::detail::full_diff(got, ref)), tol * scale)
                        << what << ", " << which;
                };
                expect_near(t, tr, "tangent");
                expect_near(z0, zr0, "adjoint in a");
                expect_near(z1, zr1, "adjoint in b");
            }
}

TEST(IR, CupProductsMatchTheNodeByNodeEvaluation)
{
    // The cup products (straight with straight, both variants; the adjoint
    // cup of a straight and a twisted form, in either order; the Whitney
    // cup of two twisted forms) on every pair of degrees, and fiber
    // products, lower with no opaque step: their rows on owned cells, each
    // term guarded where its range ends at a wall, and at walls the rows on
    // extended boundary cells (natural boundary data of the result) as
    // statements outside the domain.
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : test::grid_kinds)
            for (const auto& m : mappings) {
                if (n == 3 && test::is_shifted(g.layout)) continue;
                const auto M = grid(n, g, m);
                const std::string at = label(n, g, m, Orientation::Straight);
                std::vector<Expr> args, outs;
                std::vector<Form> forms;
                std::map<std::pair<int, Orientation>, std::size_t> index;
                auto arg = [&](int k, Orientation o) {
                    auto [it, fresh] = index.try_emplace({k, o}, args.size());
                    if (fresh) {
                        const auto V = M->space(k, o);
                        args.push_back(Expr::argument(V, "a" + std::to_string(args.size())));
                        forms.push_back(argument_form(V, 0.1 * static_cast<Real>(args.size())));
                    }
                    return args[it->second];
                };
                const auto plain = CupProduct::create(CupProduct::Variant::Plain);
                const auto sym = CupProduct::create(CupProduct::Variant::Symmetrized);
                const auto adj = AdjointCup::create();
                const auto whit = WhitneyCup::create();
                for (int k = 0; k <= n; ++k)
                    for (int l = 0; k + l <= n; ++l) {
                        const auto S = Orientation::Straight, T = Orientation::Twisted;
                        auto wedge = [&](Orientation oa, Orientation ob, std::shared_ptr<const WedgeScheme> s) {
                            const Expr a = arg(k, oa), b = arg(l, ob);
                            outs.push_back((*Wedge::create(a.space(), b.space(), std::move(s)))(a, b));
                        };
                        wedge(S, S, k + l == n ? sym : plain);
                        wedge(S, T, adj);
                        wedge(T, S, adj);
                        wedge(T, T, whit);
                    }
                // Fiber products: a scalar 0-form times a vector 1-form, a dot product.
                const auto V0v = M->space(0, Orientation::Straight, Bundle::trivial(3));
                const auto V1v = M->space(1, Orientation::Straight, Bundle::trivial(3));
                args.push_back(Expr::argument(V0v, "v0"));
                forms.push_back(argument_form(V0v, 0.7));
                args.push_back(Expr::argument(V1v, "v1"));
                forms.push_back(argument_form(V1v, 0.8));
                const Expr f0 = arg(0, Orientation::Straight);
                const std::size_t nv = args.size();
                outs.push_back((*Wedge::create(f0.space(), V1v, plain, FiberProduct::scale()))(f0, args[nv - 1]));
                outs.push_back((*Wedge::create(V0v, V1v, plain, FiberProduct::dot()))(args[nv - 2], args[nv - 1]));
                const auto G = ComposedOperator::create(outs, args, "cups");
                std::vector<const Form*> x;
                for (const auto& f : forms) x.push_back(&f);
                expect_equivalent(G, x, 0, at + ", cups");
            }
}

TEST(IR, TransposedProductsMatchTheNodeByNodeEvaluation)
{
    // The transposes of products in either argument (transpose_left(), transpose_right()), the nodes of brackets
    // B(., x)^T D B(., x): the gather form of the products' rows, at walls those of their natural boundary data too.
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : test::grid_kinds)
            for (const auto& m : mappings) {
                if (n == 3 && test::is_shifted(g.layout)) continue;
                const auto M = grid(n, g, m);
                const std::string at = label(n, g, m, Orientation::Straight);
                std::vector<Expr> args, outs;
                std::vector<Form> forms;
                const auto arg = [&](const SpacePtr& V) {
                    args.push_back(Expr::argument(V, "a" + std::to_string(args.size())));
                    forms.push_back(argument_form(V, 0.1 * static_cast<Real>(args.size())));
                    return args.back();
                };
                const auto transposes = [&](const BilinearPtr& B) {
                    const Expr a = arg(B->left()), b = arg(B->right()), w = arg(B->range());
                    outs.push_back((*transpose_left(B))(b, w));
                    outs.push_back((*transpose_right(B))(a, w));
                };
                const auto S = Orientation::Straight, T = Orientation::Twisted;
                for (int k = 0; k <= n; ++k) {
                    const int l = n - k;
                    transposes(Wedge::create(M->space(k, S), M->space(l, S),
                                             CupProduct::create(CupProduct::Variant::Symmetrized)));
                    transposes(Wedge::create(M->space(k, S), M->space(l, T), AdjointCup::create()));
                    transposes(Wedge::create(M->space(k, T), M->space(l, T), WhitneyCup::create()));
                }
                if (n == 2 && !test::is_shifted(g.layout)) transposes(TriskPhi::create(M->space(1, S)));
                const auto G = ComposedOperator::create(outs, args, "transposed products");
                std::vector<const Form*> x;
                for (const auto& f : forms) x.push_back(&f);
                expect_equivalent(G, x, 0, at);
            }
}

TEST(IR, GradientsOfPairingsHaveNoOpaqueSteps)
{
    // The gradient of an energy in the dual spaces multiplies by the signs of the pairings; the zero of an
    // argument that it does not depend on is a constant.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = grid(n, test::grid_kinds[0], m);
            for (int k = 0; k <= n; ++k) {
                const auto V = M->space(k, Orientation::Twisted);
                const Expr a = Expr::argument(V, "a"), b = Expr::argument(V, "b");
                const auto E = ComposedFunctional::create(inner(a, a), {a, b}, "energy");
                const Form fa = argument_form(V, 0.1), fb = argument_form(V, 0.2);
                const auto G = ComposedOperator::create({E->gradient_expression(0), E->gradient_expression(1)}, {a, b}, "gradient");
                expect_equivalent(G, {&fa, &fb}, 0, std::to_string(n) + "D, " + std::to_string(k) + "-forms");
            }
        }
}

TEST(IR, HighOrderStarsMatchTheNodeByNodeEvaluation)
{
    // The high-order stars applied forward (Pam, Full, Sbp; orders 4 and 6;
    // either sparse direction) on every degree and orientation lower with no
    // opaque step: tensor-product rows with per-axis tables, the closure
    // rows of bounded and shifted axes included, each term guarded where it
    // reaches beyond a wall.
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : test::grid_kinds)
            for (const int order : {4, 6})
                for (const HighOrderVariant v : {HighOrderVariant::Pam, HighOrderVariant::Full, HighOrderVariant::Sbp}) {
                    const bool sbp = v == HighOrderVariant::Sbp;
                    if (n == 3 && order == 6) continue;
                    if (sbp && !g.periodic && (test::is_shifted(g.layout) || order == 6)) continue;
                    // Room for the wall blocks and the stencil width on 4 ranks.
                    const int w = sbp ? (g.periodic ? order - 2 : 3) : order / 2;
                    const PetscInt N0 = std::max<PetscInt>(12, 4 * w), N1 = std::max<PetscInt>(order == 4 ? 10 : 12, 2 * w);
                    const auto M = test::make_box_manifold(n, {N0, N1, N1}, {1.0, 0.7, 1.3},
                                                           {g.periodic, g.periodic, g.periodic},
                                                           GridMapping::straight_on_primal(), w,
                                                           {g.layout, g.layout, g.layout});
                    for (const bool flip : {false, true}) {
                        if (flip && (sbp || n == 3)) continue;
                        HodgeOptions h = HodgeOptions::high_order(order, v);
                        if (flip)
                            for (int ks = 0; ks <= n; ++ks)
                                h.sparse_from[static_cast<std::size_t>(ks)] = opposite(h.sparse_source(ks, n));
                        const std::string what = std::to_string(n) + "D, " + test::grid_label(g.periodic, g.layout) +
                                                 ", order " + std::to_string(order) +
                                                 (v == HighOrderVariant::Pam ? " pam" : v == HighOrderVariant::Full ? " full" : " sbp") +
                                                 (flip ? ", flipped" : "");
                        std::vector<Expr> args, outs;
                        std::vector<Form> forms;
                        for (int k = 0; k <= n; ++k)
                            for (const Orientation o : orientations) {
                                // The stars from the sparse side (the others are Krylov inverses).
                                const auto V = M->space(k, o);
                                const auto S = HodgeStar::create(V, h);
                                if (S->name().find("_inv") != std::string::npos) continue;
                                args.push_back(Expr::argument(V, "a" + std::to_string(args.size())));
                                forms.push_back(argument_form(V, 0.1 * static_cast<Real>(args.size())));
                                outs.push_back((*S)(args.back()));
                            }
                        ASSERT_FALSE(outs.empty()) << what;
                        const auto G = ComposedOperator::create(outs, args, "high-order stars");
                        std::vector<const Form*> x;
                        for (const auto& f : forms) x.push_back(&f);
                        expect_equivalent(G, x, 0, what);
                    }
                }
}

TEST(IR, MaterialStarsMatchTheNodeByNodeEvaluation)
{
    // The diagonal star with a material coefficient as an input
    // (MaterialHodgeStar) on every degree and orientation, with the
    // coefficient on cells or vertices, scalar or a diagonal tensor, every
    // average (both series for the layered one) and its reciprocal: the
    // weight is written from the coefficient's values with the quadrature
    // weights and coordinates as tables, no opaque step.
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : test::grid_kinds)
            for (const auto& m : mappings) {
                if (n != 2 && !(m == GridMapping::straight_on_primal())) continue;
                const auto M = grid(n, g, m);
                for (const Complex host : {Complex::Dual, Complex::Primal})
                    for (const int comps : {1, n})
                        for (const auto avg : {CoefficientAverage::Point, CoefficientAverage::Arithmetic,
                                               CoefficientAverage::Harmonic, CoefficientAverage::Layered})
                            for (const auto series : {MaterialSeries::Straight, MaterialSeries::Twisted})
                                for (const bool recip : {false, true}) {
                                    if (comps > 1 && n == 1) continue;
                                    if (series == MaterialSeries::Twisted && avg != CoefficientAverage::Layered) continue;
                                    // The coefficient: a 0-form on `host`, values in [0.5, 1.5].
                                    SpacePtr C;
                                    for (const Orientation o : orientations) {
                                        const auto V = M->space(FormType{0, o, comps == 1 ? Bundle::scalar() : Bundle::trivial(comps)});
                                        if (V->cells().complex == host) C = V;
                                    }
                                    Form c = test::random_form(C);
                                    VecScale(c.global_vec(), 0.5);
                                    VecShift(c.global_vec(), 1);
                                    MaterialOptions opt;
                                    opt.average = avg;
                                    opt.series = series;
                                    const Expr ce = Expr::argument(C, "c");
                                    std::vector<Expr> args{ce}, outs;
                                    std::vector<Form> forms;
                                    for (int k = 0; k <= n; ++k)
                                        for (const Orientation o : orientations) {
                                            if (comps > 1 && k != 1) continue;
                                            const auto V = M->space(k, o);
                                            std::shared_ptr<const MaterialHodgeStar> S;
                                            try {
                                                S = MaterialHodgeStar::create(V, C, opt, {}, recip);
                                            } catch (const TypeError&) {
                                                continue;
                                            }
                                            args.push_back(Expr::argument(V, "a" + std::to_string(args.size())));
                                            forms.push_back(argument_form(V, 0.1 * static_cast<Real>(args.size())));
                                            outs.push_back((*S)({ce, args.back()}));
                                        }
                                    if (outs.empty()) continue;
                                    const auto G = ComposedOperator::create(outs, args, "material stars");
                                    std::vector<const Form*> x{&c};
                                    for (const auto& f : forms) x.push_back(&f);
                                    expect_equivalent(G, x, 0,
                                                      label(n, g, m, Orientation::Straight) + ", " + to_string(avg) +
                                                          (host == Complex::Dual ? ", cells" : ", vertices") +
                                                          ", comps " + std::to_string(comps) + ", " +
                                                          to_string(series) + (recip ? ", reciprocal" : ""));
                                }
            }
}

TEST(IR, CollocationStarsMatchTheirChainsOfStencils)
{
    // The collocation stars, orders 4 and 6, the Mass and the cross-paired
    // variant, the metric on the primal and on the dual side, and their
    // transposes: the graph of small stencils (LinearOperator::kernel_chain():
    // point values, metric, one node per Chebyshev sweep) has no opaque step
    // and gives the values and the data of the star's matrices. Periodic and
    // walled grids of both layouts (closure rows wider than the ghost layers,
    // natural data at the walls, edges and corners), rectilinear (kappa
    // constant) and mapped, the three metric stencils, vector-valued forms.
    // Where a rank has too few cells next to a wall there is no chain.
    using namespace test::mapped;
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    struct Case {
        const char* name;
        bool walls, mapped;
        test::AxisLayout layout;
        MetricStencil stencil;
        int rank;
        bool in3d;
    };
    const Case cases[] = {
        {"periodic", false, false, test::AxisLayout::UniformPrimal, MetricStencil::Averaged, 2, false},
        {"periodic mapped", false, true, test::AxisLayout::UniformPrimal, MetricStencil::Averaged, 1, true},
        {"periodic mapped, collocated", false, true, test::AxisLayout::UniformPrimal, MetricStencil::Collocated, 1, true},
        {"walls", true, false, test::AxisLayout::UniformPrimal, MetricStencil::Averaged, 1, false},
        {"walls mapped", true, true, test::AxisLayout::UniformPrimal, MetricStencil::Averaged, 2, true},
        {"walls mapped, dual layout", true, true, test::AxisLayout::UniformDual, MetricStencil::Averaged, 1, false},
        {"walls mapped, split", true, true, test::AxisLayout::UniformPrimal, MetricStencil::Split, 1, true},
        {"walls, collocated", true, false, test::AxisLayout::UniformDual, MetricStencil::Collocated, 1, false},
    };
    int chains = 0, stars = 0;
    for (int n = 1; n <= 3; ++n)
        for (const int order : {4, 6})
            for (const auto& c : cases) {
                // 3D: the shapes of the statements alone (the weights are per axis, as in 1D and 2D).
                if (n == 3 && (order == 6 || !c.in3d)) continue;
                const int sw = order == 4 ? 2 : 3;
                const PetscInt least = c.walls ? detail::collocation_walls(c.layout, order).min_cells : 2 * order;
                const PetscInt N = n == 1 ? std::max<PetscInt>(least, 4 * sw) : least;
                std::shared_ptr<const DiscreteManifold> M;
                const std::array<bool, 3> per{!c.walls, !c.walls || n == 3, !c.walls};
                if (!c.mapped) {
                    M = test::make_box_manifold(n, {N, N + 1, n == 3 && c.walls ? N : N + 2}, {1.3, 0.8, 1.1}, per,
                                                GridMapping::straight_on_primal(), sw, {c.layout, c.layout, c.layout});
                } else {
                    const Perturbed pm{n, 0.03};
                    M = analytic_manifold(n, per, [&](auto& o) {
                        o.map = pm.map();
                        o.jacobian = pm.jacobian();
                        for (auto& l : o.layout) l = c.layout;
                    }, {N, N, N}, GridMapping::straight_on_primal(), sw);
                }
                for (const Complex side : {Complex::Primal, Complex::Dual})
                    for (const CollocationVariant v : {CollocationVariant::Mass, CollocationVariant::CrossPaired})
                        for (int k = 0; k <= n; ++k) {
                            if (side == Complex::Dual && c.stencil != MetricStencil::Averaged) continue;
                            HodgeOptions h = HodgeOptions::collocation(order, v);
                            h.metric_stencil = c.stencil;
                            for (auto& s : h.sparse_from) s = side;
                            const auto V = M->space(side == Complex::Primal ? k : n - k,
                                                    side == Complex::Primal ? Orientation::Straight : Orientation::Twisted,
                                                    Bundle::trivial(c.rank));
                            const auto S = HodgeStar::create(V, h);
                            const std::string what = std::to_string(n) + "D, " + c.name + ", order " + std::to_string(order) +
                                                     ", " + S->name() + (side == Complex::Dual ? ", dual side" : "");
                            const Form x = argument_form(V, 0.3);
                            const Form y = (*S)(x);
                            for (const bool transpose : {false, true}) {
                                ++stars;
                                const auto G = S->kernel_chain(transpose);
                                if (!G) continue;
                                ++chains;
                                const ir::Program p = ir::lower(*G);
                                ASSERT_EQ(p.opaque_steps(), 0) << what;
                                // The transposes read a covector with data of its own at every wall point.
                                const Form& in = transpose ? y : x;
                                Form got = G->range()->zeros();
                                ir::evaluate(p, {&in}, {&got});
                                Form ref = G->range()->zeros();
                                if (transpose)
                                    S->apply_transpose(in, ref);
                                else
                                    S->apply(in, ref);
                                const Real scale = std::max<Real>(1, test::detail::full_norm(ref));
                                EXPECT_LE(test::detail::full_norm(test::detail::full_diff(got, ref)), tol * scale)
                                    << what << (transpose ? ", transposed" : "");
                            }
                        }
            }
    EXPECT_GT(stars, 0);
    if (size == 1)
        EXPECT_EQ(chains, stars);
    else
        EXPECT_GT(chains, 0);
}

TEST(IR, CrossPairingsMatchTheirMatrices)
{
    // The cross pairings of the cross-paired stars: that of the MGD bases as
    // the rows of its matrix, that of the collocation star as a chain of
    // stencils (norms, S and S~ along each axis), P and its transpose, every
    // degree, periodic and with walls.
    int chains = 0, rows = 0, matrices = 0, size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    for (int n = 1; n <= 3; ++n)
        for (const bool walls : {false, true})
            for (const int order : {4, 6}) {
                if (n == 3 && order == 6) continue;
                const PetscInt N = n == 1 ? 28 : order == 4 ? 12 : 19;
                const bool per = !walls;
                for (const bool mgd : {false, true}) {
                    if (n == 3 && mgd) continue; // rows of the same kind, wide in 3D
                    const auto M = test::make_box_manifold(n, {N, N, N}, {1.3, 0.8, 1.1}, {per, per, per},
                                                           GridMapping::straight_on_primal(), mgd ? order + 1 : order / 2);
                    HodgeOptions h = mgd ? HodgeOptions::mgd(order, GalerkinVariant::CrossPaired)
                                         : HodgeOptions::collocation(order, CollocationVariant::CrossPaired);
                    for (int k = 0; k <= n; ++k) {
                        const auto V = M->space(k, Orientation::Straight);
                        const OpPtr P = CrossPairing::create(V, h)->matrix();
                        const std::string what = std::to_string(n) + "D, " + (walls ? "walls" : "periodic") + ", " + P->name();
                        Form x = argument_form(V, 0.3), y = test::random_form(P->range());
                        for (const bool transpose : {false, true}) {
                            const Form& in = transpose ? y : x;
                            Form ref = (transpose ? V : P->range())->zeros(), got = ref.copy();
                            if (transpose)
                                P->apply_transpose(in, ref);
                            else
                                P->apply(in, ref);
                            ++matrices;
                            ComposedPtr G = P->kernel_chain(transpose);
                            if (G) ++chains;
                            const Expr a = Expr::argument(in.space_ptr(), "x");
                            if (!G) G = ComposedOperator::create((*(transpose ? declib::transpose(P) : P))(a), {a});
                            const ir::Program p = ir::lower(*G);
                            if (p.opaque_steps() > 0) continue;
                            if (mgd) ++rows;
                            ir::evaluate(p, {&in}, {&got});
                            const Real scale = std::max<Real>(1, ref.norm_max());
                            EXPECT_LE(test::diff_max(got, ref), tol * scale) << what << (transpose ? ", transposed" : "");
                        }
                    }
                }
            }
    EXPECT_GT(chains, 0);
    EXPECT_GT(rows, 0);
    if (size == 1) EXPECT_EQ(chains + rows, matrices);
}

TEST(IR, MetricStarsMatchTheNodeByNodeEvaluation)
{
    // The sparse Galerkin (order 2), discrete geometric and metric-averaged
    // stars on mapped geometries (periodic, bounded with barycentric duals,
    // an annulus with walls), and the MGD Galerkin stars of orders 4 and 6
    // (periodic and bounded, rectilinear and mapped), every degree and
    // orientation, both sparse directions: the rows of their matrices with
    // the weights as hoisted coefficient fields, no opaque step; and the
    // adjoint graph (the transposes in gather form), also with no opaque
    // step. The MGD stars from dual forms at walls read natural data (their
    // wall columns), and their transposes write the data part of the
    // covector, gathered over the owned rows with the copies summed (the
    // columns reach along two axes). The Krylov inverses of the other
    // direction stay solves.
    using namespace test::mapped;
    struct Case {
        const char* name;
        std::function<std::shared_ptr<const DiscreteManifold>(int)> make;
    };
    const Case cases[] = {
        {"analytic perturbed periodic",
         [](int n) {
             const Perturbed pm{n, 0.06};
             return analytic_manifold(n, {true, true, true}, [&](auto& o) {
                 o.map = pm.map();
                 o.jacobian = pm.jacobian();
             });
         }},
        {"CG2 perturbed bounded barycentric",
         [](int n) {
             const Perturbed pm{n, 0.06};
             return polynomial_manifold(n, {false, true, false}, pm.map(), [&](auto& o) {
                 o.degree = 2;
                 o.dual_placement = DualPlacement::Barycentric;
             });
         }},
        {"analytic annulus",
         [](int n) {
             if (n == 1)
                 return analytic_manifold(1, {false, false, false}, [&](auto& o) {
                     o.map = per_point(1, [](const Real* xi, Real* x) { x[0] = xi[0] + 0.1 * xi[0] * xi[0]; }, 1);
                 });
             return analytic_manifold(n, {false, false, false}, [&](auto& o) {
                 annulus(n, o);
                 o.map = polar(n);
             });
         }},
    };
    // The stars of every degree and orientation in one graph, then its adjoint.
    auto check = [&](const std::shared_ptr<const DiscreteManifold>& M, int n, const HodgeOptions& h,
                     const std::string& what) {
        std::vector<Expr> args, outs;
        std::vector<Form> forms;
        for (int k = 0; k <= n; ++k)
            for (const Orientation o : orientations) {
                const auto V = M->space(k, o);
                const auto S = HodgeStar::create(V, h);
                if (S->name().find("_inv") != std::string::npos) continue;
                args.push_back(Expr::argument(V, "a" + std::to_string(args.size())));
                forms.push_back(argument_form(V, 0.1 * static_cast<Real>(args.size())));
                outs.push_back((*S)(args.back()));
            }
        ASSERT_FALSE(outs.empty()) << what;
        const auto G = ComposedOperator::create(outs, args, "metric stars");
        std::vector<const Form*> x;
        for (const auto& f : forms) x.push_back(&f);
        expect_equivalent(G, x, 0, what);
        // The adjoint graph: arguments x then the cotangents (one per output).
        const auto A = G->adjoint_operator();
        std::vector<Form> cot;
        for (int i = 0; i < G->num_outputs(); ++i) cot.push_back(test::random_form(G->range(i)));
        std::vector<const Form*> ax = x;
        for (const auto& f : cot) ax.push_back(&f);
        expect_equivalent(A, ax, 0, what + ", adjoint");
    };
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : cases) {
            const auto M = c.make(n);
            for (const HodgeScheme scheme :
                 {HodgeScheme::Galerkin, HodgeScheme::DiscreteGeometric, HodgeScheme::MetricAveraged})
                for (const bool flip : {false, true}) {
                    HodgeOptions h(scheme);
                    if (flip) h = flipped(h, n);
                    check(M, n, h,
                          std::to_string(n) + "D, " + c.name + ", " +
                              (scheme == HodgeScheme::Galerkin            ? "galerkin"
                               : scheme == HodgeScheme::DiscreteGeometric ? "discrete geometric"
                                                                          : "metric-averaged") +
                              (flip ? ", flipped" : ""));
                }
        }
    // MGD: stencil width p + 2 (p = order - 1), enough cells per rank on 4 ranks.
    for (int n = 1; n <= 2; ++n)
        for (const int order : {4, 6})
            for (const int geometry : {0, 1, 2}) {
                const int w = order + 1;
                const std::array<PetscInt, 3> N{n == 1 ? 4 * w : 2 * w, 2 * w + 1, 2 * w};
                const bool per = geometry == 0;
                std::shared_ptr<const DiscreteManifold> M;
                if (geometry < 2) {
                    M = test::make_box_manifold(n, N, {1.3, 0.8, 1.1}, {per, per, per},
                                                GridMapping::straight_on_primal(), w);
                } else {
                    const Perturbed pm{n, 0.04};
                    M = analytic_manifold(n, {false, false, false}, [&](auto& o) {
                        o.map = pm.map();
                        o.jacobian = pm.jacobian();
                    }, N, GridMapping::straight_on_primal(), w);
                }
                for (const bool flip : {false, true}) {
                    HodgeOptions h = HodgeOptions::mgd(order);
                    if (flip) h = flipped(h, n);
                    check(M, n, h,
                          std::to_string(n) + "D, MGD " + std::to_string(order) + ", " +
                              (geometry == 0 ? "periodic" : geometry == 1 ? "bounded" : "perturbed bounded") +
                              (flip ? ", flipped" : ""));
                }
            }
}

TEST(IR, TriskOperatorsMatchTheNodeByNodeEvaluation)
{
    // R, W, Phi (each weight scheme), the kinetic energy and the mass flux
    // (the diagonal star) on periodic, walled and mapped 2D grids under both
    // mappings: the rows of their assembled matrices with the weights as
    // constants where they are uniform, else as coefficient fields, the
    // star's rows inlined; no opaque step. The density-weighted velocity
    // F / rho_bar (face density of order 2) as the rows of the centered
    // interior product, with the densities outside at walls.
    const test::mapped::Perturbed pm{2};
    for (const auto& m : mappings) {
        std::vector<std::pair<std::string, std::shared_ptr<const DiscreteManifold>>> grids;
        grids.push_back({"periodic", test::make_box_manifold(2, {6, 6, 1}, {1, 1, 1}, {true, true, true}, m)});
        grids.push_back({"stretched box", test::make_box_manifold(2, {6, 8, 1}, {2.0, 0.7, 1}, {false, false, true}, m)});
        grids.push_back({"channel, dual layout",
                         test::make_box_manifold(2, {6, 6, 1}, {1, 1, 1}, {false, true, true}, m, 1,
                                                 {stag::AxisLayout::UniformDual, stag::AxisLayout::UniformDual,
                                                  stag::AxisLayout::UniformDual})});
        grids.push_back({"perturbed map", test::mapped::analytic_manifold(2, {true, true, true}, [&](auto& o) {
                             o.map = pm.map();
                             o.jacobian = pm.jacobian();
                         }, {6, 6, 1}, m)});
        for (const auto& [name, M] : grids) {
            const std::string at = name + ", " + test::mapping_name(m);
            const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
            const auto T2 = M->space(2, Orientation::Twisted);
            const Expr u = Expr::argument(S1, "u"), F = Expr::argument(T1, "F"), h = Expr::argument(T2, "h");
            Form uf = argument_form(S1, 0.1), Ff = argument_form(T1, 0.2), hf = test::random_form(T2);
            VecScale(hf.global_vec(), 0.5);
            VecShift(hf.global_vec(), 1);
            VecPointwiseMult(hf.global_vec(), hf.global_vec(), trisk_cell_measures(T2).global_vec());
            std::vector<Expr> outs;
            for (const auto w : {TriskWeights::Combinatorial, TriskWeights::Metric}) {
                outs.push_back((*TriskR::create(T2, w))(h));
                outs.push_back((*TriskW::create(T1, w))(F));
            }
            for (const auto s : {PhiScheme::Combinatorial, PhiScheme::Metric, PhiScheme::Blended}) {
                PhiOptions o = s;
                if (s == PhiScheme::Blended) o.blend = 0.3;
                outs.push_back((*TriskPhi::create(S1, o))(u, F));
                // On the map the default star is not diagonal (and stays opaque).
                if (name == "perturbed map") continue;
                outs.push_back((*KineticEnergy::create(S1, o))(u));
                outs.push_back((*MassFlux::create(S1, o))(h, u));
            }
            outs.push_back((*DensityWeightedVelocity::create(T1, T2))(F, h));
            const auto G = ComposedOperator::create(outs, {u, F, h}, "trisk");
            expect_equivalent(G, {&uf, &Ff, &hf}, 0, at);
        }
    }
}

TEST(IR, TriskPvFluxMatchesTheNodeByNodeEvaluation)
{
    // Q(q; u) F (TriskQ) with centered, APVM and WENO (orders 3 and 5, both
    // upwindings) edge values, both coefficient schemes and the wall rules on periodic,
    // channel and walled 2D grids under both mappings, as a node with the
    // velocity as an input and as the bilinear operator holding it: the edge
    // values' linear parts and Q's coefficients as stencil rows, the WENO
    // weights and the upwind side in the expression, the boundary data of q
    // read at walls, the loop-mean wall rule as a reduction per wall loop; no
    // opaque step.
    for (const auto& m : mappings) {
        std::vector<std::pair<std::string, std::shared_ptr<const DiscreteManifold>>> grids;
        grids.push_back({"periodic", test::make_box_manifold(2, {10, 10, 1}, {1, 1, 1}, {true, true, true}, m, 5)});
        grids.push_back({"channel", test::make_box_manifold(2, {10, 10, 1}, {1.3, 0.8, 1}, {false, true, true}, m, 5)});
        grids.push_back({"box", test::make_box_manifold(2, {10, 12, 1}, {2.0, 0.7, 1}, {false, false, true}, m, 5)});
        for (const auto& [name, M] : grids) {
            const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
            const auto T0 = M->space(0, Orientation::Twisted);
            const Expr q = Expr::argument(T0, "q"), F = Expr::argument(T1, "F"), u = Expr::argument(S1, "u");
            const Form qf = argument_form(T0, 0.3), Ff = argument_form(T1, 0.2), uf = argument_form(S1, 0.1);
            const bool walls = name != "periodic";
            for (const auto& [edge, upwind] :
                 {std::pair{QEdgeReconstruction::Centered, QWenoUpwind::Sign}, {QEdgeReconstruction::Apvm, QWenoUpwind::Sign},
                  {QEdgeReconstruction::Weno, QWenoUpwind::Sign}, {QEdgeReconstruction::Weno, QWenoUpwind::Smooth}})
                for (const auto scheme : {QScheme::EnergyConserving, QScheme::Accurate})
                    for (const auto rule : {QWallRule::BoundaryData, QWallRule::Plain, QWallRule::LoopMean})
                        for (const int order : {2, 3, 4, 5, 6}) {
                            if ((edge == QEdgeReconstruction::Weno) != (order % 2 == 1)) continue;
                            if (edge == QEdgeReconstruction::Apvm && order > 2) continue;
                            if (!walls && rule != QWallRule::BoundaryData) continue;
                            if (scheme == QScheme::Accurate && rule != QWallRule::BoundaryData) continue;
                            TriskQOptions o;
                            o.edge = edge;
                            o.weno_upwind = upwind;
                            o.scheme = scheme;
                            o.wall_rule = rule;
                            if (edge == QEdgeReconstruction::Weno) o.weno_order = order;
                            else o.centered_order = order;
                            const std::string what = name + ", " + test::mapping_name(m) + ", edge " +
                                                     std::to_string(static_cast<int>(edge)) + ", upwind " +
                                                     std::to_string(static_cast<int>(upwind)) + ", scheme " +
                                                     std::to_string(static_cast<int>(scheme)) + ", rule " +
                                                     std::to_string(static_cast<int>(rule)) + ", order " +
                                                     std::to_string(order);
                            const auto node = TriskQ::node(T1, o);
                            const auto G = ComposedOperator::create({(*node)({q, F, u})}, {q, F, u}, "trisk-q");
                            expect_equivalent(G, {&qf, &Ff, &uf}, 0, what);
                            if (edge != QEdgeReconstruction::Centered) o.velocity = &uf;
                            const auto Q = TriskQ::create(T1, o);
                            const auto H = ComposedOperator::create({(*Q)(q, F)}, {q, F}, "trisk-q");
                            expect_equivalent(H, {&qf, &Ff}, 0, what + ", held velocity");
                        }
        }
    }
}

TEST(IR, TriskMassFluxRatioMatchesTheNodeByNodeEvaluation)
{
    // r(h, F) G (MassFluxRatio) with upwind and WENO (orders 3 and 5) depths
    // on the flux and on the gradient, on periodic, channel and walled 2D
    // grids under both mappings, as a node with h and F as inputs and as the
    // operator holding them: the edge depth, the incidences and the line of
    // densities as stencil rows, the upwind side, the WENO weights and the
    // fallbacks (r = 1) in the expression; no opaque step.
    for (const auto& m : mappings) {
        std::vector<std::pair<std::string, std::shared_ptr<const DiscreteManifold>>> grids;
        grids.push_back({"periodic", test::make_box_manifold(2, {10, 10, 1}, {1, 1, 1}, {true, true, true}, m, 5)});
        grids.push_back({"channel", test::make_box_manifold(2, {10, 10, 1}, {1.3, 0.8, 1}, {false, true, true}, m, 5)});
        grids.push_back({"box", test::make_box_manifold(2, {10, 12, 1}, {2.0, 0.7, 1}, {false, false, true}, m, 5)});
        for (const auto& [name, M] : grids) {
            const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
            const auto T2 = M->space(2, Orientation::Twisted);
            const Expr h = Expr::argument(T2, "h"), F = Expr::argument(T1, "F");
            const Expr G = Expr::argument(T1, "G"), B = Expr::argument(S1, "B");
            const Form hf = positive_form(T2), Ff = argument_form(T1, 0.2), Gf = argument_form(T1, 0.4);
            const Form Bf = argument_form(S1, 0.1);
            for (const auto recon : {DepthReconstruction::Centered, DepthReconstruction::Upwind, DepthReconstruction::Weno})
                for (const int order : {3, 5}) {
                    if (recon != DepthReconstruction::Weno && order == 3) continue;
                    MassFluxRatioOptions o;
                    o.reconstruction = recon;
                    o.weno_order = order;
                    o.phi = PhiScheme::Metric;
                    const std::string what = name + ", " + test::mapping_name(m) + ", reconstruction " +
                                             std::to_string(static_cast<int>(recon)) + ", order " +
                                             std::to_string(order);
                    const auto flux = MassFluxRatio::node(T1, o, MassFluxRatioPart::Flux);
                    const auto grad = MassFluxRatio::node(T1, o, MassFluxRatioPart::Gradient);
                    const auto Gr = ComposedOperator::create({(*flux)({h, F, G}), (*grad)({h, F, B})}, {h, F, G, B},
                                                             "mass-flux ratio");
                    expect_equivalent(Gr, {&hf, &Ff, &Gf, &Bf}, 0, what);
                    const auto R = MassFluxRatio::create(hf, Ff, o);
                    const auto H = ComposedOperator::create({(*R)(G)}, {G}, "mass-flux ratio");
                    expect_equivalent(H, {&Gf}, 0, what + ", held mass and flux");
                }
        }
    }
}

TEST(IR, ScalingsByReductionsMatchTheNodeByNodeEvaluation)
{
    // s x with s a scalar of the forms: pairs, inner products (the mass
    // inlined), integrals, sums, maxima and minima of the coefficients and
    // the numbers of a GlobalSpace, with the scalar arithmetic on them. The
    // leaves are reductions over the owned values that the step computes
    // before its statements; no opaque step.
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : test::grid_kinds) {
            const auto M = grid(n, g, GridMapping::straight_on_primal());
            const auto G = GlobalSpace::create(M, 3);
            const Expr ge = Expr::argument(G, "g"), he = Expr::argument(G, "h");
            const std::vector<Scalar> gv{0.5, -1.25, 2}, hv{1.5, 0.25, -0.75};
            const Form gf = G->form(gv), hf = G->form(hv);
            for (int k = 0; k <= n; ++k)
                for (const Orientation o : orientations) {
                    const auto V = M->space(k, o);
                    const auto D = V->dual_space();
                    const Expr a = Expr::argument(V, "a"), x = Expr::argument(V, "x"), b = Expr::argument(D, "b");
                    const Form af = argument_form(V, 0.1), xf = argument_form(V, 0.2), bf = argument_form(D, 0.3);
                    std::vector<Expr> outs{pair(a, b) * x,
                                           inner(a, x) * x,
                                           sum_of(a) * x,
                                           max_of(a) * x,
                                           min_of(a) * x,
                                           (2.0 * pair(a, b) + 1.0) / scalar::sqrt(inner(a, a) + 1.0) * x,
                                           scalar::max(sum_of(a), min_of(a)) * scalar::exp(scalar::tanh(pair(a, b))) * x,
                                           scalar::abs(pair(a, b)) * scalar::log(inner(x, x) + 1.0) * x,
                                           scalar::pow(inner(a, a) + 2.0, 1.5) * x,
                                           component(ge, 1) * x,
                                           pair(ge, he) * x,
                                           (max_of(ge) - min_of(he) + sum_of(ge)) * x};
                    if (k == 0 || k == n) outs.push_back(integral(a) * x);
                    const auto Gop = ComposedOperator::create(outs, {a, x, b, ge, he}, "scalings");
                    expect_equivalent(Gop, {&af, &xf, &bf, &gf, &hf}, 0,
                                      label(n, g, GridMapping::straight_on_primal(), o) + ", k = " + std::to_string(k));
                }
        }
}

namespace {

// The extrusion schemes of the pencil lowering (InteriorKernel::lower()), by
// name: centered of orders 2, 4, 6, upwind, the WENO3 and WENO5 presets, the
// WENO family (Jiang-Shu, Z, Z+ weights of orders 3, 5, 7, WENO-CU6), TENO 5,
// 6, 8 (sharp and smooth cutoffs), the adaptive-order schemes, the smooth
// upwind switches; velocity orders 2, 4 and 6; epsilons scaled by the domain
// mean (a reduction) or fixed.
std::vector<std::pair<std::string, ExtrusionOptions>> pencil_extrusions()
{
    std::vector<std::pair<std::string, ExtrusionOptions>> s;
    auto add = [&](std::string name, ExtrusionOptions o) { s.emplace_back(std::move(name), o); };
    for (const int c : {2, 4, 6}) {
        ExtrusionOptions o;
        o.centered_order = c;
        o.velocity_order = c;
        add("centered " + std::to_string(c), o);
    }
    {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::Upwind;
        add("upwind", o);
    }
    for (const auto r : {Reconstruction::WENO3, Reconstruction::WENO5}) {
        ExtrusionOptions o;
        o.reconstruction = r;
        o.velocity_order = 4;
        add(r == Reconstruction::WENO3 ? "weno3" : "weno5", o);
    }
    for (const auto w : {WenoWeights::JiangShu, WenoWeights::Z, WenoWeights::ZPlus})
        for (const int order : {3, 5, 7}) {
            ExtrusionOptions o;
            o.reconstruction = Reconstruction::WENO;
            o.recon.order = order;
            o.recon.weights = w;
            o.velocity_order = order == 7 ? 6 : 2;
            o.recon.epsilon_scale = order == 5 ? EpsilonScale::Fixed : EpsilonScale::DomainMean;
            add("weno" + std::to_string(order) + (w == WenoWeights::Z ? "z" : w == WenoWeights::ZPlus ? "z+" : "js"), o);
        }
    {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::WENO;
        o.recon.order = 6;
        o.recon.weights = WenoWeights::CentralUpwind;
        add("weno-cu6", o);
    }
    for (const int order : {5, 6, 8})
        for (const auto cut : {TenoCutoff::Sharp, TenoCutoff::Smooth}) {
            ExtrusionOptions o;
            o.reconstruction = Reconstruction::TENO;
            o.recon.order = order;
            o.recon.teno_cutoff_kind = cut;
            o.velocity_order = order == 5 ? 4 : 2;
            add("teno" + std::to_string(order) + (cut == TenoCutoff::Smooth ? " smooth" : ""), o);
        }
    for (const auto a : {AdaptiveOrderScheme::WenoAO, AdaptiveOrderScheme::CentralWenoZ}) {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::AdaptiveOrder;
        o.recon.adaptive = a;
        add(a == AdaptiveOrderScheme::WenoAO ? "weno-ao" : "cweno-z", o);
    }
    for (const auto sw : {UpwindSwitch::Tanh, UpwindSwitch::Algebraic}) {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::WENO5;
        o.upwind_switch = sw;
        o.switch_width = 0.3;
        add(sw == UpwindSwitch::Tanh ? "weno5 tanh" : "weno5 algebraic", o);
    }
    return s;
}

// The limited pencil schemes (step 5b): the TVD limiters, MP5, PPM, the MP
// clip after a WENO family member and the THINC-BVD selection.
std::vector<std::pair<std::string, ExtrusionOptions>> limited_extrusions()
{
    std::vector<std::pair<std::string, ExtrusionOptions>> s;
    auto add = [&](std::string name, ExtrusionOptions o) { s.emplace_back(std::move(name), o); };
    for (const auto l : {SlopeLimiter::MonotonizedCentral, SlopeLimiter::Koren, SlopeLimiter::Superbee}) {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::Limited;
        o.recon.limiter = l;
        add(l == SlopeLimiter::Koren ? "koren" : l == SlopeLimiter::Superbee ? "superbee" : "mc", o);
    }
    for (const auto r : {Reconstruction::MP5, Reconstruction::PPM}) {
        ExtrusionOptions o;
        o.reconstruction = r;
        o.velocity_order = 4;
        add(r == Reconstruction::MP5 ? "mp5" : "ppm", o);
    }
    {
        // MP5 lowers to its value, except where its weights are needed (the face bound).
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::MP5;
        o.bound = FaceBound::Positive;
        add("mp5 positive", o);
        o.bound = FaceBound::None;
        o.recon.mp_alpha = 2;
        o.upwind_switch = UpwindSwitch::Tanh;
        o.switch_width = 0.3;
        add("mp5 tanh", o);
    }
    {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::WENO;
        o.recon.order = 5;
        o.recon.weights = WenoWeights::Z;
        o.recon.monotonicity_preserving = true;
        add("weno5z mp", o);
        o.recon.monotonicity_preserving = false;
        o.recon.bvd = true;
        add("weno5z bvd", o);
        ExtrusionOptions l;
        l.reconstruction = Reconstruction::Limited;
        l.recon.bvd = true;
        add("mc bvd", l);
        l.upwind_switch = UpwindSwitch::Tanh;
        l.switch_width = 0.3;
        add("mc bvd tanh", l);
    }
    // FaceBound::Positive (step 5b, second part): the face values blended
    // toward the upwind cell, and the clip of the product correction.
    for (const int vo : {2, 4}) {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::WENO5;
        o.velocity_order = vo;
        o.bound = FaceBound::Positive;
        add("weno5 positive u" + std::to_string(vo), o);
        o.reconstruction = Reconstruction::Limited;
        o.bound_kappa = 1.5;
        add("mc positive kappa u" + std::to_string(vo), o);
    }
    {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::WENO5;
        o.bound = FaceBound::Positive;
        o.upwind_switch = UpwindSwitch::Tanh;
        o.switch_width = 0.3;
        add("weno5 positive tanh", o);
    }
    return s;
}

// A periodic box with room for the pencils' reach on 4 ranks.
std::shared_ptr<const DiscreteManifold> extrusion_grid(int n)
{
    const PetscInt N = n == 1 ? 24 : n == 2 ? 10 : 8;
    return test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {true, true, true},
                                   GridMapping::straight_on_primal(), 4);
}

} // namespace

TEST(IR, ExtrusionsMatchTheNodeByNodeEvaluation)
{
    // i_X alpha with every pencil scheme above, on every degree and
    // orientation of alpha, with the flux of a twisted (n-1)-form as X (and
    // a vector 0-form once), and a fiber of two components once, lowers with
    // no opaque step and evaluates as the kernel does: the velocity samples,
    // the densities and the reconstructions of the targets as expressions,
    // the upwind side a selection, the domain-mean epsilon a reduction.
    for (int n = 1; n <= 3; ++n) {
        const auto M = extrusion_grid(n);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const Form X = argument_form(XS, 0.4);
        auto schemes = pencil_extrusions();
        for (auto& e : limited_extrusions()) schemes.push_back(e);
        for (const auto& [name, o] : schemes) {
            if (n == 3 && (o.recon.order == 7 || o.recon.order == 8)) continue;
            const auto scheme = ExtrusionScheme::create(o);
            std::vector<Expr> args{Expr::argument(XS, "X")}, outs;
            std::vector<Form> forms;
            for (int k = 1; k <= n; ++k)
                for (const Orientation or_ : orientations) {
                    if (n == 3 && k == 2 && or_ == Orientation::Twisted) continue;
                    const auto V = M->space(k, or_);
                    args.push_back(Expr::argument(V, "a" + std::to_string(args.size())));
                    forms.push_back(argument_form(V, 0.1 * static_cast<Real>(args.size())));
                    outs.push_back((*InteriorProduct::create(XS, V, scheme))(args[0], args.back()));
                }
            if (name == "weno5") {
                const auto Vb = M->space(n, Orientation::Twisted, Bundle::trivial(2));
                args.push_back(Expr::argument(Vb, "b"));
                forms.push_back(argument_form(Vb, 0.9));
                outs.push_back((*InteriorProduct::create(XS, Vb, scheme))(args[0], args.back()));
            }
            const auto G = ComposedOperator::create(outs, args, "extrusions");
            std::vector<const Form*> x{&X};
            for (const auto& f : forms) x.push_back(&f);
            expect_equivalent(G, x, 0, std::to_string(n) + "D, " + name);
        }
    }
}

TEST(IR, Mp5ClipsRoughDataAsItsKernelDoes)
{
    // Random densities, where most face values are clipped into the monotonicity-preserving interval, and densities
    // of zeros and ones, whose limiters meet ties: the statements, minima and maxima of the values, give the face
    // values and (away from ties) the derivatives of the kernel, which picks cell weights by comparisons.
    for (int n = 1; n <= 2; ++n)
        for (const bool periodic : {true, false}) {
            const PetscInt N = n == 1 ? 24 : 12;
            const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {periodic, periodic, periodic},
                                                   GridMapping::straight_on_primal(), 4);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const Form X = test::random_form(XS);
            for (int k = 1; k <= n; ++k) {
                const auto V = M->space(k, k == n ? Orientation::Twisted : Orientation::Straight);
                const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::mp5());
                const Expr x = Expr::argument(XS, "X"), a = Expr::argument(V, "a");
                const auto G = ComposedOperator::create({(*I)(x, a)}, {x, a}, "mp5", ComposedOptions{Evaluation::PerNode});
                const std::string what = std::to_string(n) + "D " + std::to_string(k) + (periodic ? "-form" : "-form, walls");
                const Form rough = test::random_form(V);
                expect_equivalent(G, {&X, &rough}, 0, what);
                Form steps = rough.copy();
                PetscScalar* v = nullptr;
                PetscInt m = 0;
                PetscCallAbort(PETSC_COMM_WORLD, VecGetLocalSize(steps.global_vec(), &m));
                PetscCallAbort(PETSC_COMM_WORLD, VecGetArray(steps.global_vec(), &v));
                for (PetscInt i = 0; i < m; ++i) v[i] = PetscRealPart(v[i]) > 0 ? 1 : 0;
                PetscCallAbort(PETSC_COMM_WORLD, VecRestoreArray(steps.global_vec(), &v));
                expect_equivalent(G, {&X, &steps}, 0, what + ", steps");
                const Form dX = test::random_form(XS), da = test::random_form(V);
                expect_equivalent(G->tangent_operator({}, Linearization::Piecewise), {&X, &rough, &dX, &da}, 0, what + ", tangent");
            }
        }
}

TEST(IR, StoredPartialsMatchTheNodeByNodeAdjoint)
{
    // The gather-form adjoint of the WENO5-Z flux in the density reads
    // further than the three ghost layers the flux needs (densities on the
    // dual complex): its partials are stored first (ir::Step::stored), and
    // the host evaluation computes them at their owned points, exchanges
    // their ghost layers and gathers them, as the generated kernels do.
    for (int n = 1; n <= 3; ++n) {
        const PetscInt N = n == 1 ? 16 : 8;
        const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {true, true, true},
                                               GridMapping::straight_on_primal(), 3);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto V = M->space(n, Orientation::Twisted);
        const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5, WenoWeights::Z));
        const Expr x = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
        const auto A = ComposedOperator::create({(*I)(x, h)}, {x, h}, "partials")
                           ->adjoint_operator({}, Linearization::Piecewise);
        const Form X = argument_form(XS, 0.4), hf = positive_form(V), w = test::random_form(I->range());
        const std::string what = std::to_string(n) + "D";
        const ir::Program p = ir::lower(*A);
        bool stored = false;
        for (const auto& s : p.steps()) stored = stored || s.stored;
        EXPECT_TRUE(stored) << what << "\n" << p.print();
        expect_equivalent(A, {&X, &hf, &w}, 0, what);
    }
}

TEST(IR, LargeTransposesStayInTermsOfTheirPartials)
{
    // Above ir::GatherLocals::max_expanded operations the gather form is not written out in terms of the inputs: its
    // statements read the stored partials only, and give the same covector. (Block stencils between walls in 3D
    // have over ten million operations written out, and tens of thousands like this.)
    for (int n = 1; n <= 2; ++n)
        for (const bool periodic : {true, false}) {
            const std::string what = std::to_string(n) + "D, " + (periodic ? "periodic" : "walls");
            const auto M = test::make_manifold(n, 12, periodic, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
            const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
            const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5, WenoWeights::Z));
            const Expr x = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
            const auto G = ComposedOperator::create((*I)(x, h), {x, h}, "flux");
            ir::Program p = ir::lower(*G);
            ASSERT_TRUE(p.steps().back().lowered) << what;
            const std::vector<ir::Statement> forward = p.steps().back().statements;
            const int xf = forward.front().field;
            int xx = -1, hh = -1;
            for (int f = 0; f < static_cast<int>(p.fields().size()); ++f)
                if (p.field(f).role == ir::Role::Argument) (p.field(f).argument == 0 ? xx : hh) = f;
            ASSERT_GE(xf, 0);
            const int w = p.add_form_field(ir::Role::Argument, I->range(), 2, -1, "covector");
            std::vector<std::size_t> sizes;
            for (const bool large : {false, true}) {
                const int out = p.add_form_field(ir::Role::Value, V, -1, 200 + large, "covector of h");
                ir::GatherLocals g;
                if (large) g.max_expanded = 1;
                const auto st = ir::adjoint_statements(p, forward, hh, w, out, false, &g);
                EXPECT_EQ(g.expanded, !large) << what;
                ASSERT_EQ(g.values.size(), st.size()) << what;
                ir::Step s;
                s.node = 200 + large;
                s.name = "covector of h";
                s.output = out;
                s.inputs = {xx, hh, w};
                s.lowered = s.stored = true;
                s.locals = g.locals;
                for (std::size_t k = 0; k < st.size(); ++k)
                    if (st[k].region.kind == ir::Region::Kind::Owned) {
                        s.statements.push_back(st[k]);
                        s.local_values.push_back(large ? st[k].value : g.values[k]); // the same values
                    }
                sizes.push_back(ir::size(p, s.statements));
                p.add_step(std::move(s));
                p.add_output(out);
            }
            EXPECT_LT(20 * sizes[1], sizes[0]) << what;
            const Form X = test::random_form(XS), hf = positive_form(V), wf = test::random_form(I->range());
            Form y = I->range()->zeros(), z0 = V->zeros(), z1 = V->zeros(), zx = XS->zeros(), zh = V->zeros();
            ir::evaluate(p, {&X, &hf, &wf}, {&y, &z0, &z1});
            G->adjoint_operator({}, Linearization::Piecewise)
                ->apply(std::vector<const Form*>{&X, &hf, &wf}, std::vector<Form*>{&zx, &zh});
            EXPECT_LT(test::diff_max(z0, zh), 1e-11 * zh.norm_max()) << what;
            EXPECT_LT(test::diff_max(z1, zh), 1e-11 * zh.norm_max()) << what;
        }
}

TEST(IR, WideStencilsAtWallsFitTheGhostLayers)
{
    // Where the first dual cell is a full cell (UniformDual, ShiftedDual,
    // ShiftedBoth) the one-sided velocity samples next to a wall read a face
    // or two past the scheme's own stencil width. The flux reads them within
    // the wall's rank (reads_fit()), and its adjoint in X gathers the partials
    // through copies shifted towards the reader (relay_wide_reads()), which are
    // stored in a pass of their own (stored_passes()).
    for (int n = 1; n <= 2; ++n)
        for (const auto layout :
             {stag::AxisLayout::UniformDual, stag::AxisLayout::ShiftedDual, stag::AxisLayout::ShiftedBoth})
            for (const int order : {2, 4}) {
                if (n == 2 && order == 4) continue; // large kernels in 2D, nothing new
                ExtrusionScheme::Options o;
                o.velocity_order = order;
                const auto scheme = ExtrusionScheme::create(o);
                const auto M = test::make_manifold(n, n == 1 ? 16 : 12, false, GridMapping::straight_on_primal(), 1,
                                                   PETSC_COMM_WORLD, scheme->stencil_width(), layout);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const auto V = M->space(n, Orientation::Straight);
                const auto I = InteriorProduct::create(XS, V, scheme);
                const Expr x = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
                const auto G = ComposedOperator::create({(*I)(x, h)}, {x, h}, "wide flux");
                const auto A = G->adjoint_operator({}, Linearization::Piecewise);
                const Form X = argument_form(XS, 0.4), hf = positive_form(V), w = test::random_form(I->range());
                const std::string what = std::to_string(n) + "D, layout " + std::to_string(static_cast<int>(layout)) +
                                         ", velocity order " + std::to_string(order);
                const ir::Program p = ir::lower(*A);
                // The most passes one after the other: those for the exterior values and those for the values in the
                // domain do not wait for each other, nor do those of the partials and of the cotangent.
                std::size_t passes = 0;
                for (const auto& s : p.steps()) {
                    if (!s.stored) continue;
                    std::map<std::pair<unsigned, bool>, std::size_t> n;
                    for (const auto& q : ir::stored_passes(p, s)) passes = std::max(passes, ++n[{q.serves, q.varies}]);
                }
                EXPECT_EQ(passes, 2u) << what << "\n" << p.print();
                expect_equivalent(G, {&X, &hf}, 0, what);
                expect_equivalent(A, {&X, &hf, &w}, 0, what + ", adjoint");
            }
}

TEST(IR, WallExtrusionsMatchTheNodeByNodeEvaluation)
{
    // i_X alpha at walls (step 5d, third part): every pencil scheme on the
    // forms hosted on the primal complex, on boxes with walls along some
    // axes, X and alpha with and without exterior values. The faces' wall
    // classes are chains of selects on tables, the velocity samples' weights
    // tables, and whether X has exterior values an exterior flag.
    for (int n = 1; n <= 3; ++n) {
        const PetscInt N = n == 1 ? 24 : n == 2 ? 10 : 8;
        std::vector<std::array<bool, 3>> boxes;
        if (n == 1) boxes = {{false, true, true}};
        if (n == 2) boxes = {{false, true, true}, {false, false, true}};
        if (n == 3) boxes = {{true, false, false}};
        for (const auto& per : boxes)
            for (const auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, per, m, 4);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const Form X = argument_form(XS, 0.4);
                Form Xe = X.copy();
                (void)test::detail::give_exterior_values(Xe, 0.3);
                auto schemes = pencil_extrusions();
                for (auto& e : limited_extrusions()) schemes.push_back(e);
                std::string box;
                for (int a = 0; a < n; ++a) box += per[static_cast<std::size_t>(a)] ? "p" : "w";
                for (const auto& [name, o] : schemes) {
                    if (n == 3 && name != "weno5" && name != "weno5z" && name != "mc" && name != "weno5 positive u4")
                        continue;
                    const auto scheme = ExtrusionScheme::create(o);
                    std::vector<Expr> args{Expr::argument(XS, "X")}, outs;
                    std::vector<Form> forms, ext;
                    for (int k = 1; k <= n; ++k)
                        for (const Orientation or_ : orientations) {
                            const auto V = M->space(k, or_);
                            if (V->cells().complex != Complex::Primal) continue;
                            args.push_back(Expr::argument(V, "a" + std::to_string(args.size())));
                            forms.push_back(argument_form(V, 0.1 * static_cast<Real>(args.size())));
                            ext.push_back(forms.back().copy());
                            (void)test::detail::give_exterior_values(ext.back(), 0.2 * static_cast<Real>(args.size()));
                            outs.push_back((*InteriorProduct::create(XS, V, scheme))(args[0], args.back()));
                        }
                    const auto G = ComposedOperator::create(outs, args, "wall extrusions");
                    const std::string what = std::to_string(n) + "D " + box + " " + test::mapping_name(m) + ", " + name;
                    std::vector<const Form*> x{&X}, xe{&Xe};
                    for (const auto& f : forms) x.push_back(&f);
                    for (const auto& f : ext) xe.push_back(&f);
                    expect_equivalent(G, x, 0, what);
                    expect_equivalent(G, xe, 0, what + ", exterior values");
                    if (name == "weno5") {
                        // The classes as tables, and X's exterior flag a run-time scalar.
                        const std::string text = ir::lower(*G).print();
                        EXPECT_NE(text.find("the wall classes of the faces"), std::string::npos) << what << "\n" << text;
                        EXPECT_NE(text.find("has exterior values, else 0"), std::string::npos) << what << "\n" << text;
                    }
                }
            }
    }
}

namespace {

// The block extrusions (step 5c): Block, Directional and Sector stencils,
// by name, with the grid's stencil width they need.
std::vector<std::pair<std::string, ExtrusionOptions>> block_extrusions()
{
    std::vector<std::pair<std::string, ExtrusionOptions>> s;
    auto add = [&](std::string name, ExtrusionStencil st, Reconstruction r, auto&& tweak) {
        ExtrusionOptions o;
        o.stencil = st;
        o.reconstruction = r;
        o.velocity_order = 4;
        tweak(o);
        s.emplace_back(std::move(name), o);
    };
    auto none = [](ExtrusionOptions&) {};
    add("block centered", ExtrusionStencil::Block, Reconstruction::Centered, none);
    add("block upwind", ExtrusionStencil::Block, Reconstruction::Upwind, none);
    add("block weno3", ExtrusionStencil::Block, Reconstruction::WENO3, none);
    add("block weno5", ExtrusionStencil::Block, Reconstruction::WENO5, none);
    add("block weno5z fixed", ExtrusionStencil::Block, Reconstruction::WENO, [](ExtrusionOptions& o) {
        o.recon.order = 5;
        o.recon.weights = WenoWeights::Z;
        o.recon.epsilon_scale = EpsilonScale::Fixed;
    });
    add("block teno5", ExtrusionStencil::Block, Reconstruction::TENO, [](ExtrusionOptions& o) { o.recon.order = 5; });
    add("block weno5 tanh", ExtrusionStencil::Block, Reconstruction::WENO5, [](ExtrusionOptions& o) {
        o.upwind_switch = UpwindSwitch::Tanh;
        o.switch_width = 0.3;
    });
    add("directional weno3", ExtrusionStencil::Directional, Reconstruction::WENO3, none);
    add("directional weno5", ExtrusionStencil::Directional, Reconstruction::WENO5, none);
    add("directional weno5z", ExtrusionStencil::Directional, Reconstruction::WENO, [](ExtrusionOptions& o) {
        o.recon.order = 5;
        o.recon.weights = WenoWeights::Z;
    });
    add("directional teno5 smooth", ExtrusionStencil::Directional, Reconstruction::TENO, [](ExtrusionOptions& o) {
        o.recon.order = 5;
        o.recon.teno_cutoff_kind = TenoCutoff::Smooth;
    });
    add("sector weno5", ExtrusionStencil::Sector, Reconstruction::WENO5, none);
    add("sector teno5", ExtrusionStencil::Sector, Reconstruction::TENO, [](ExtrusionOptions& o) { o.recon.order = 5; });
    return s;
}

// How the rules on blocks are written: the least-squares fits go axis by axis, the sums along the axes other than the
// face's as temporaries that the faces share; the indicators of the wider blocks and the limited slopes are rows of
// matrix tables (the loop node).
void expect_block_form(const ComposedOperator& G, int n, Reconstruction r, const std::string& name)
{
    const ir::Program p = ir::lower(G);
    const bool one_value = r == Reconstruction::Upwind, slopes = r == Reconstruction::Limited;
    if (n > 1 && !one_value && !slopes)
        EXPECT_TRUE(std::any_of(p.fields().begin(), p.fields().end(),
                                [](const ir::Field& f) { return f.what.find("over the blocks along") != std::string::npos; }))
            << name;
    const bool narrow = r == Reconstruction::Centered || r == Reconstruction::WENO3;
    if (!one_value && !narrow) EXPECT_NE(p.print().find("dot(T"), std::string::npos) << name;
}

} // namespace

TEST(IR, BlockExtrusionsMatchTheNodeByNodeEvaluation)
{
    // i_X alpha on block stencils: the least-squares fits axis by axis, the
    // indicator matrices of the blocks as matrix tables that Dot nodes read
    // over Packs of the coefficients (the loop node), the multi-resolution and
    // directional weights as expressions, the upwind side a selection.
    for (int n = 1; n <= 3; ++n)
        for (const auto& [name, o] : block_extrusions()) {
            const bool dir = o.stencil != ExtrusionStencil::Block;
            if (n == 3 && dir && name != "directional weno3") continue; // 7 or 9 candidates of 125 cells: slow here
            const auto scheme = ExtrusionScheme::create(o);
            const PetscInt N = n == 1 ? 24 : n == 2 ? 10 : 8;
            const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {true, true, true},
                                                   GridMapping::straight_on_primal(),
                                                   std::max(4, scheme->stencil_width()));
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const Form X = argument_form(XS, 0.4);
            std::vector<Expr> args{Expr::argument(XS, "X")}, outs;
            std::vector<Form> forms;
            for (int k = 1; k <= n; ++k)
                for (const Orientation or_ : orientations) {
                    if (n == 3 && (k != 3 || or_ != Orientation::Twisted)) continue;
                    const auto V = M->space(k, or_);
                    args.push_back(Expr::argument(V, "a" + std::to_string(args.size())));
                    forms.push_back(argument_form(V, 0.1 * static_cast<Real>(args.size())));
                    outs.push_back((*InteriorProduct::create(XS, V, scheme))(args[0], args.back()));
                }
            if (name == "block weno5") {
                const auto Vb = M->space(n, Orientation::Twisted, Bundle::trivial(2));
                args.push_back(Expr::argument(Vb, "b"));
                forms.push_back(argument_form(Vb, 0.9));
                outs.push_back((*InteriorProduct::create(XS, Vb, scheme))(args[0], args.back()));
            }
            const auto G = ComposedOperator::create(outs, args, "extrusions");
            std::vector<const Form*> x{&X};
            for (const auto& f : forms) x.push_back(&f);
            expect_block_form(*G, n, o.reconstruction, name);
            expect_equivalent(G, x, 0, std::to_string(n) + "D, " + name);
        }
}

TEST(IR, LimitedBlockExtrusionsMatchTheNodeByNodeEvaluation)
{
    // i_X alpha on block stencils with limiters (step 5c, second part):
    // Barth and Jespersen's limited linear polynomial (its least-squares
    // slopes a matrix table over the differences of the block's densities,
    // the limiter a minimum of selections over the vertices), the face bound
    // (the blend toward the upwind density and the clip of the product
    // correction) and an offset reference's face values, in one pass or two.
    for (int n = 1; n <= 3; ++n) {
        const auto M = extrusion_grid(n);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto V = M->space(n, Orientation::Twisted), V1 = M->space(1, Orientation::Straight);
        const Form X = argument_form(XS, 0.4), a = argument_form(V, 0.2), a1 = argument_form(V1, 0.3);
        const Form pa = positive_form(V), ref = positive_form(V), faces = argument_form(XS, 0.8);
        auto make = [](ExtrusionStencil st, Reconstruction r) {
            ExtrusionOptions o;
            o.stencil = st;
            o.reconstruction = r;
            o.velocity_order = 4;
            return o;
        };
        struct Case {
            std::string name;
            ExtrusionOptions o;
            ReferenceState r;
            bool one_form = false, positive = false;
        };
        std::vector<Case> cases;
        const ExtrusionOptions bj = make(ExtrusionStencil::Block, Reconstruction::Limited);
        ExtrusionOptions bjt = bj;
        bjt.upwind_switch = UpwindSwitch::Algebraic;
        bjt.switch_width = 0.3;
        ExtrusionOptions bjb = bj;
        bjb.bound = FaceBound::Positive;
        bjb.bound_kappa = 1.5;
        ExtrusionOptions w5b = make(ExtrusionStencil::Block, Reconstruction::WENO5);
        w5b.bound = FaceBound::Positive;
        ExtrusionOptions zt = make(ExtrusionStencil::Block, Reconstruction::WENO);
        zt.recon.order = 5;
        zt.recon.weights = WenoWeights::Z;
        zt.recon.epsilon_scale = EpsilonScale::Fixed;
        zt.bound = FaceBound::Positive;
        zt.upwind_switch = UpwindSwitch::Tanh;
        zt.switch_width = 0.3;
        ExtrusionOptions sb = make(ExtrusionStencil::Sector, Reconstruction::WENO3);
        sb.bound = FaceBound::Positive;
        const ExtrusionOptions w5 = make(ExtrusionStencil::Block, Reconstruction::WENO5);
        cases.push_back({"block limited", bj, {}});
        cases.push_back({"block limited 1-forms", bj, {}, true});
        cases.push_back({"block limited algebraic", bjt, {}});
        cases.push_back({"block limited positive kappa", bjb, {}});
        cases.push_back({"block limited positive kappa, positive data", bjb, {}, false, true});
        cases.push_back({"block weno5 positive", w5b, {}});
        cases.push_back({"block weno5 positive, positive data", w5b, {}, false, true});
        cases.push_back({"block weno5z positive tanh", zt, {}});
        cases.push_back({"sector weno3 positive", sb, {}});
        auto offset = [&](ReferenceFace f, bool single) {
            ReferenceState r{&ref, f};
            r.single_pass = single;
            if (f == ReferenceFace::Supplied) r.face_values = &faces;
            return r;
        };
        cases.push_back({"block weno5 offset single pass", w5, offset(ReferenceFace::Centered, true)});
        cases.push_back({"block weno5 offset two passes", w5, offset(ReferenceFace::Centered, false)});
        cases.push_back({"block weno5 offset supplied two passes", w5, offset(ReferenceFace::Supplied, false)});
        cases.push_back({"block weno5 offset positive", w5b, offset(ReferenceFace::Centered, true)});
        cases.push_back({"block limited offset positive supplied", bjb, offset(ReferenceFace::Supplied, true), false,
                         true});
        for (const auto& c : cases) {
            if (n == 3 && c.o.stencil != ExtrusionStencil::Block) continue; // 7 or 9 candidates: slow here
            const auto scheme = ExtrusionScheme::create(c.o);
            const auto& VV = c.one_form ? V1 : V;
            const auto I =
                c.r.form ? InteriorProduct::create(XS, VV, scheme, c.r) : InteriorProduct::create(XS, VV, scheme);
            const Expr x = Expr::argument(XS, "X"), y = Expr::argument(VV, "a");
            const auto G = ComposedOperator::create({(*I)(x, y)}, {x, y}, "limited blocks");
            expect_block_form(*G, n, c.o.reconstruction, c.name);
            expect_equivalent(G, {&X, c.one_form ? &a1 : c.positive ? &pa : &a}, 0, std::to_string(n) + "D, " + c.name);
        }
    }
}

namespace {

// The mixing-ratio extrusions (step 5b, second part): alpha / rho limited
// into the ratio bounds of RatioBounds, with or without the face bound on the
// carrier, by name, with the global bounds of the MixingRatio.
struct MixingCase {
    std::string name;
    ExtrusionOptions o;
    Real lower = -std::numeric_limits<Real>::infinity(), upper = std::numeric_limits<Real>::infinity();
};

std::vector<MixingCase> mixing_extrusions()
{
    std::vector<MixingCase> s;
    for (const int vo : {2, 4}) {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::WENO5;
        o.velocity_order = vo;
        s.push_back({"weno5 local u" + std::to_string(vo), o});
        o.ratio_bounds = RatioBounds::Global;
        s.push_back({"weno5 global u" + std::to_string(vo), o, -1.0, 1.5});
        o.ratio_bounds = RatioBounds::Relaxed;
        o.bound = FaceBound::Positive;
        s.push_back({"weno5 positive relaxed u" + std::to_string(vo), o, -2.0, 2.0});
        o.reconstruction = Reconstruction::Limited;
        o.ratio_bounds = RatioBounds::Local;
        o.bound_kappa = 1.5;
        s.push_back({"mc positive kappa local u" + std::to_string(vo), o});
    }
    {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::WENO;
        o.recon.order = 5;
        o.recon.weights = WenoWeights::Z;
        o.recon.epsilon_scale = EpsilonScale::Fixed;
        o.bound = FaceBound::Positive;
        o.upwind_switch = UpwindSwitch::Tanh;
        o.switch_width = 0.3;
        s.push_back({"weno5z positive tanh", o});
        ExtrusionOptions u;
        u.reconstruction = Reconstruction::Upwind;
        u.velocity_order = 4;
        s.push_back({"upwind local u4", u});
    }
    // The range along each axis: the default, the star, is in RatioNeighbourhoodsMatchTheNodeByNodeEvaluation.
    for (auto& c : s) c.o.ratio_neighbourhood = RatioNeighbourhood::Axis;
    return s;
}

// A carrier density with a few nonpositive cells (dofs in [-0.2, 1.8] times
// the measures), so that the branches without a carrier are taken too.
Form carrier_form(const SpacePtr& V)
{
    Form x = test::random_form(V);
    VecShift(x.global_vec(), 0.8);
    VecPointwiseMult(x.global_vec(), x.global_vec(), pointwise::cell_measures(V).global_vec());
    return x;
}

} // namespace

TEST(IR, MixingRatioExtrusionsMatchTheNodeByNodeEvaluation)
{
    // i_X alpha with alpha carried as a mixing ratio of rho (twisted
    // n-forms): the carrier's face value (bounded like alpha's), the ratio
    // interval of every RatioBounds, the clip of the face ratio and of the
    // product correction, as selections; rho a coefficient field.
    for (int n = 1; n <= 3; ++n) {
        const auto M = extrusion_grid(n);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto V = M->space(n, Orientation::Twisted);
        const Form X = argument_form(XS, 0.4), a = argument_form(V, 0.2), rho = carrier_form(V);
        for (const auto& mc : mixing_extrusions()) {
            const auto scheme = ExtrusionScheme::create(mc.o);
            const auto I = InteriorProduct::create(XS, V, scheme, MixingRatio{&rho, mc.lower, mc.upper});
            const Expr x = Expr::argument(XS, "X"), y = Expr::argument(V, "a");
            const auto G = ComposedOperator::create({(*I)(x, y)}, {x, y}, "mixing");
            expect_equivalent(G, {&X, &a}, 0, std::to_string(n) + "D, " + mc.name);
        }
    }
}

TEST(IR, BlockMixingRatioExtrusionsMatchTheNodeByNodeEvaluation)
{
    // Mixing ratios on block stencils (step 5c, second part): the carrier's
    // reconstruction on the same blocks, the cancellation guard of the face
    // ratio over the per-cell weights, the ratio interval of the pencil
    // cells and the clips as selections; also with a ratio reference.
    for (int n = 1; n <= 3; ++n) {
        const auto M = extrusion_grid(n);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto V = M->space(n, Orientation::Twisted);
        const Form X = argument_form(XS, 0.4), a = argument_form(V, 0.2), rho = carrier_form(V);
        const Form rho_p = positive_form(V), rref = positive_form(V);
        auto make = [](ExtrusionStencil st, Reconstruction r) {
            ExtrusionOptions o;
            o.stencil = st;
            o.reconstruction = r;
            o.velocity_order = 4;
            return o;
        };
        struct Case {
            std::string name;
            ExtrusionOptions o;
            Real lower = -std::numeric_limits<Real>::infinity(), upper = std::numeric_limits<Real>::infinity();
            bool reference = false;
        };
        std::vector<Case> cases;
        cases.push_back({"block weno5 local", make(ExtrusionStencil::Block, Reconstruction::WENO5)});
        {
            ExtrusionOptions o = make(ExtrusionStencil::Block, Reconstruction::WENO);
            o.recon.order = 5;
            o.recon.weights = WenoWeights::Z;
            o.recon.epsilon_scale = EpsilonScale::Fixed;
            o.bound = FaceBound::Positive;
            o.ratio_bounds = RatioBounds::Relaxed;
            o.upwind_switch = UpwindSwitch::Tanh;
            o.switch_width = 0.3;
            cases.push_back({"block weno5z positive relaxed tanh", o, -2.0, 2.0});
        }
        {
            ExtrusionOptions o = make(ExtrusionStencil::Block, Reconstruction::Limited);
            o.bound = FaceBound::Positive;
            o.bound_kappa = 1.5;
            cases.push_back({"block limited positive kappa local", o});
        }
        {
            ExtrusionOptions o = make(ExtrusionStencil::Directional, Reconstruction::WENO3);
            o.ratio_bounds = RatioBounds::Global;
            cases.push_back({"directional weno3 global", o, -1.0, 1.5});
            o.upwind_switch = UpwindSwitch::Algebraic;
            o.switch_width = 0.3;
            o.bound = FaceBound::Positive;
            cases.push_back({"directional weno3 global positive algebraic", o, -1.0, 1.5});
        }
        cases.push_back({"block weno5 ratio reference", make(ExtrusionStencil::Block, Reconstruction::WENO5), -1e300,
                         1e300, true});
        {
            ExtrusionOptions o = make(ExtrusionStencil::Block, Reconstruction::WENO5);
            o.bound = FaceBound::Positive;
            cases.push_back({"block weno5 ratio reference bounded", o, 0.2, 3.0, true});
        }
        for (const auto& c : cases) {
            if (n == 3 && c.o.stencil != ExtrusionStencil::Block) continue; // 7 or 9 candidates: slow here
            const auto scheme = ExtrusionScheme::create(c.o);
            const Form& r = c.reference ? rho_p : rho;
            const MixingRatio m{&r, c.lower, c.upper};
            const ReferenceState rs{&rref, ReferenceFace::Centered, &r};
            const auto I = c.reference ? InteriorProduct::create(XS, V, scheme, m, rs)
                                       : InteriorProduct::create(XS, V, scheme, m);
            const Expr x = Expr::argument(XS, "X"), y = Expr::argument(V, "a");
            const auto G = ComposedOperator::create({(*I)(x, y)}, {x, y}, "block mixing");
            expect_block_form(*G, n, c.o.reconstruction, c.name);
            expect_equivalent(G, {&X, &a}, 0, std::to_string(n) + "D, " + c.name);
        }
    }
}

TEST(IR, RatioNeighbourhoodsMatchTheNodeByNodeEvaluation)
{
    // The local ratio bounds over the star and the block of a cell (minima and maxima of selections over the
    // neighbours off the pencil), for a stored carrier and for the volume form (no carrier read: its face value is
    // 1), on pencils and blocks.
    struct Case {
        std::string name;
        ExtrusionStencil stencil;
        Reconstruction reconstruction;
        RatioNeighbourhood near;
        RatioBounds bounds;
        bool stored;
        bool tanh = false;
        bool reference = false; // a ratio reference
    };
    using St = ExtrusionStencil;
    using Near = RatioNeighbourhood;
    const std::vector<Case> cases = {
        {"weno5 axis volume", St::Pencil, Reconstruction::WENO5, Near::Axis, RatioBounds::Local, false},
        {"weno5 star volume", St::Pencil, Reconstruction::WENO5, Near::Star, RatioBounds::Local, false},
        {"weno5 block volume", St::Pencil, Reconstruction::WENO5, Near::Block, RatioBounds::Relaxed, false},
        {"weno5 global volume", St::Pencil, Reconstruction::WENO5, Near::Block, RatioBounds::Global, false},
        {"upwind star volume", St::Pencil, Reconstruction::Upwind, Near::Star, RatioBounds::Local, false},
        {"weno5 star", St::Pencil, Reconstruction::WENO5, Near::Star, RatioBounds::Relaxed, true},
        {"weno5 block tanh", St::Pencil, Reconstruction::WENO5, Near::Block, RatioBounds::Local, true, true},
        {"block weno5 axis volume", St::Block, Reconstruction::WENO5, Near::Axis, RatioBounds::Local, false},
        {"block weno5 block volume", St::Block, Reconstruction::WENO5, Near::Block, RatioBounds::Local, false},
        {"block limited star volume", St::Block, Reconstruction::Limited, Near::Star, RatioBounds::Relaxed, false},
        {"block limited block", St::Block, Reconstruction::Limited, Near::Block, RatioBounds::Local, true},
        {"directional weno3 block volume tanh", St::Directional, Reconstruction::WENO3, Near::Block,
         RatioBounds::Local, false, true},
        {"weno5 star, ratio reference", St::Pencil, Reconstruction::WENO5, Near::Star, RatioBounds::Local, true, false,
         true},
        {"block weno5 block, ratio reference", St::Block, Reconstruction::WENO5, Near::Block, RatioBounds::Local, true,
         false, true},
        {"weno5 star volume, smooth extrema", St::Pencil, Reconstruction::WENO5, Near::Star, RatioBounds::SmoothExtrema,
         false},
        {"weno3 axis, smooth extrema", St::Pencil, Reconstruction::WENO3, Near::Axis, RatioBounds::SmoothExtrema, true},
        {"block weno5 block volume, smooth extrema", St::Block, Reconstruction::WENO5, Near::Block,
         RatioBounds::SmoothExtrema, false},
        {"weno5 star, smooth extrema, ratio reference", St::Pencil, Reconstruction::WENO5, Near::Star,
         RatioBounds::SmoothExtrema, true, false, true},
    };
    for (int n = 1; n <= 3; ++n) {
        const auto M = extrusion_grid(n);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto V = M->space(n, Orientation::Twisted);
        const Form X = argument_form(XS, 0.4), a = argument_form(V, 0.2), rho = carrier_form(V);
        const Form rho_p = positive_form(V), rref = positive_form(V);
        // Smooth densities, whose extrema the bounds of RatioBounds::SmoothExtrema widen (with a stored carrier too).
        const Form wave = test::from_components(V, [](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = 1;
            for (const Real y : x) v[0] += 0.3 * std::sin(2 * test::pi * (y + 0.05));
        });
        const Form slow = test::from_components(V, [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1.3; });
        for (const auto& c : cases) {
            if (n == 3 && c.stencil == St::Directional) continue; // 7 candidates: slow here
            const bool smooth = c.bounds == RatioBounds::SmoothExtrema;
            for (const int vo : {2, 4, 6}) {
                if (vo == 6 && (c.stencil != St::Pencil || n == 3)) continue;
                if (vo == 2 && n != 2) continue;
                ExtrusionOptions o;
                o.stencil = c.stencil;
                o.reconstruction = c.reconstruction;
                o.velocity_order = vo;
                o.ratio_bounds = c.bounds;
                o.ratio_neighbourhood = c.near;
                if (c.tanh) {
                    o.upwind_switch = UpwindSwitch::Tanh;
                    o.switch_width = 0.3;
                }
                if (c.stored) o.bound = FaceBound::Positive;
                if (smooth) o.ratio_relaxation = 0.2; // the widened bounds clip too
                const auto scheme = ExtrusionScheme::create(o);
                const Form& car = smooth ? slow : rho;
                const auto I = c.reference
                                   ? InteriorProduct::create(XS, V, scheme, MixingRatio{&rho_p, 0.2, 3.0},
                                                             ReferenceState{&rref, ReferenceFace::Centered, &rho_p})
                                   : InteriorProduct::create(XS, V, scheme,
                                                             c.stored ? MixingRatio{&car, -2.0, 2.0}
                                                                      : MixingRatio::volume(-2.0, 2.0));
                const Expr x = Expr::argument(XS, "X"), y = Expr::argument(V, "a");
                const auto G = ComposedOperator::create({(*I)(x, y)}, {x, y}, "neighbourhoods");
                const std::string what = std::to_string(n) + "D, " + c.name + ", velocity order " + std::to_string(vo);
                expect_equivalent(G, {&X, &a}, 0, what);
                if (smooth) {
                    expect_equivalent(G, {&X, &wave}, 0, what + ", smooth data");
                    if (c.reference) continue;
                    // The widening acts on them.
                    o.ratio_bounds = RatioBounds::Local;
                    const auto L = InteriorProduct::create(XS, V, ExtrusionScheme::create(o),
                                                           c.stored ? MixingRatio{&car, -2.0, 2.0}
                                                                    : MixingRatio::volume(-2.0, 2.0));
                    const Form f = (*I)(X, wave);
                    EXPECT_GT(test::diff_max((*L)(X, wave), f), 1e-6 * f.norm_max()) << what;
                }
            }
        }
    }
}

TEST(IR, MappedVolumeCarriersMatchTheNodeByNodeEvaluation)
{
    // On mapped geometries the volume form as a carrier (and the geometric carrier) moves physical densities with the
    // physical flux: the statements of a rectilinear grid with the physical cell measures as a coefficient field;
    // also between the walls of the terrain-following grid, with inflow data.
    namespace mp = test::mapped;
    for (int n = 1; n <= 3; ++n) {
        const PetscInt N = n == 1 ? 24 : 10;
        const mp::Perturbed P{n, Real(0.1)};
        const mp::Terrain T{n};
        std::vector<std::shared_ptr<const DiscreteManifold>> grids;
        grids.push_back(mp::analytic_manifold(n, {true, true, true}, [&](auto& o) {
            o.map = P.map();
            o.jacobian = P.jacobian();
        }, {N, N, N}, GridMapping::twisted_on_primal(), 5));
        if (n > 1) {
            std::array<bool, 3> per{true, true, true};
            per[static_cast<std::size_t>(n - 1)] = false;
            grids.push_back(mp::analytic_manifold(n, per, [&](auto& o) {
                o.map = T.map();
                o.jacobian = T.jacobian();
            }, {N, N, N}, GridMapping::twisted_on_primal(), 5));
        }
        for (std::size_t i = 0; i < grids.size(); ++i) {
            const auto XS = grids[i]->space(n - 1, Orientation::Twisted);
            const auto V = grids[i]->space(n, Orientation::Twisted);
            const Form X = argument_form(XS, 0.4), a = argument_form(V, 0.2);
            for (const ExtrusionStencil st : {ExtrusionStencil::Pencil, ExtrusionStencil::Block})
                for (const Reconstruction r : {Reconstruction::WENO5, Reconstruction::Limited})
                    for (const bool volume : {true, false}) {
                        if (st == ExtrusionStencil::Block && i > 0) continue; // blocks at walls are not lowered
                        ExtrusionOptions o;
                        o.stencil = st;
                        o.reconstruction = r;
                        o.velocity_order = 4;
                        o.ratio_neighbourhood = RatioNeighbourhood::Block;
                        o.geometric_carrier = !volume;
                        const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::create(o),
                                                               volume ? MixingRatio::volume(-2.0, 2.0) : MixingRatio{});
                        const Expr x = Expr::argument(XS, "X"), y = Expr::argument(V, "a");
                        const auto G = ComposedOperator::create({(*I)(x, y)}, {x, y}, "mapped");
                        expect_equivalent(G, {&X, &a}, 0,
                                          std::to_string(n) + "D, " + (i ? "terrain, " : "perturbed, ") + I->name());
                    }
        }
    }
}

TEST(IR, FrozenExtrusionNodesMatchTheNodeByNodeEvaluation)
{
    // The frozen extrusion node E(s, omega; w, beta) (step 5d) and its two
    // transposes: the upwind side from s, the velocity samples from w, the
    // weights from omega (its domain-mean epsilon a reduction over omega)
    // dotted with the cells of beta; the limiters' coefficients (face
    // bounds, mixing ratios with the carrier rho as input 4) from s, omega
    // and rho; the transposes as the gather adjoints of the value in w and
    // in beta (those of weighted blocks with their partials stored first).
    using Part = FrozenExtrusionPart;
    struct Case {
        std::string name;
        ExtrusionOptions o;
        bool carrier = false;
        Real lower = -std::numeric_limits<Real>::infinity(), upper = std::numeric_limits<Real>::infinity();
        bool volume = false; // the volume form as the carrier: no input
    };
    std::vector<Case> cases;
    for (const auto& [name, o] : pencil_extrusions())
        if (name == "centered 4" || name == "upwind" || name == "weno5" || name == "weno5z" || name == "teno5" ||
            name == "weno5 tanh" || name == "weno-cu6")
            cases.push_back({name, o});
    for (const auto& [name, o] : block_extrusions())
        if (name == "block centered" || name == "block weno5" || name == "directional weno3" || name == "sector weno5")
            cases.push_back({name, o});
    {
        ExtrusionOptions o;
        o.stencil = ExtrusionStencil::Block;
        o.reconstruction = Reconstruction::Limited;
        o.velocity_order = 4;
        cases.push_back({"block limited", o});
    }
    for (const auto& [name, o] : limited_extrusions())
        if (name == "mc" || name == "mp5" || name == "ppm" || name == "weno5z mp" || name == "weno5z bvd" ||
            name == "mc bvd")
            cases.push_back({name, o});
        else if (name == "weno5 positive u4" || name == "mc positive kappa u2" || name == "weno5 positive tanh")
            cases.push_back({name, o});
    for (const auto& mc : mixing_extrusions())
        cases.push_back({"mixing " + mc.name, mc.o, true, mc.lower, mc.upper});
    {
        // Face bounds and mixing ratios on blocks.
        ExtrusionOptions o;
        o.stencil = ExtrusionStencil::Block;
        o.reconstruction = Reconstruction::WENO5;
        o.velocity_order = 4;
        o.bound = FaceBound::Positive;
        cases.push_back({"block weno5 positive", o});
        cases.push_back({"mixing block weno5 positive", o, true});
        o.reconstruction = Reconstruction::Limited;
        o.bound_kappa = 1.5;
        cases.push_back({"block limited positive kappa", o});
        o.ratio_bounds = RatioBounds::Relaxed;
        cases.push_back({"mixing block limited positive relaxed", o, true, -2.0, 2.0});
        // The bounds over the star and the block of a cell; the volume form as the carrier.
        o.bound = FaceBound::None;
        o.ratio_bounds = RatioBounds::Local;
        o.ratio_neighbourhood = RatioNeighbourhood::Block;
        cases.push_back({"mixing block limited, block bounds", o, true});
        cases.push_back({"volume block limited, block bounds", o, false, -2.0, 2.0, true});
        o.reconstruction = Reconstruction::WENO5;
        cases.push_back({"volume block weno5, block bounds", o, false, -2.0, 2.0, true});
        o.stencil = ExtrusionStencil::Pencil;
        cases.push_back({"volume weno5, block bounds", o, false, -2.0, 2.0, true});
        o.ratio_neighbourhood = RatioNeighbourhood::Star;
        o.ratio_bounds = RatioBounds::Relaxed;
        cases.push_back({"mixing weno5, star bounds", o, true, -2.0, 2.0});
    }
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : cases) {
            if (n == 3 && c.name != "centered 4" && c.name != "weno5" && c.name != "block weno5") continue;
            const auto scheme = ExtrusionScheme::create(c.o);
            const PetscInt N = n == 1 ? 24 : 12;
            const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {true, true, true},
                                                   GridMapping::straight_on_primal(),
                                                   std::max(6, scheme->stencil_width()));
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const auto V = M->space(n, Orientation::Twisted);
            // The node reads its carrier from input 4, not the interior product's.
            const Form rho = carrier_form(V), rho_in = carrier_form(V);
            const auto ip = std::static_pointer_cast<const InteriorProduct>(
                c.carrier  ? InteriorProduct::create(XS, V, scheme, MixingRatio{&rho, c.lower, c.upper})
                : c.volume ? InteriorProduct::create(XS, V, scheme, MixingRatio::volume(c.lower, c.upper))
                           : InteriorProduct::create(XS, V, scheme));
            const Form s = argument_form(XS, 0.4), w = argument_form(XS, 0.5), om = argument_form(V, 0.2),
                       be = argument_form(V, 0.3), y = argument_form(ip->range(), 0.6);
            for (const Part part : {Part::Value, Part::TransposeInVelocity, Part::TransposeInForm}) {
                if (n == 3 && part != Part::Value && c.name != "centered 4") continue;
                const auto E = ip->frozen_extrusion(part);
                std::vector<Expr> args;
                for (int i = 0; i < E->num_inputs(); ++i)
                    args.push_back(Expr::argument(E->input(i), "e" + std::to_string(i)));
                const auto G = ComposedOperator::create({(*E)(args)}, args, "frozen");
                using Fs = std::vector<const Form*>;
                Fs x = part == Part::Value                 ? Fs{&s, &om, &w, &be}
                       : part == Part::TransposeInVelocity ? Fs{&s, &om, &be, &y}
                                                           : Fs{&s, &om, &w, &y};
                if (c.carrier) x.push_back(&rho_in);
                const char* pname = part == Part::Value                 ? "value"
                                    : part == Part::TransposeInVelocity ? "transpose in w"
                                                                        : "transpose in beta";
                expect_equivalent(G, x, 0, std::to_string(n) + "D, " + c.name + ", " + pname);
            }
        }
}

TEST(IR, LieDerivativesMatchTheNodeByNodeEvaluation)
{
    // L_X alpha (step 5d, second part) as one step: the graph of
    // LieDerivative (d i_X alpha + i_X d alpha and the fiber terms) inlined,
    // on scalar k-forms of each degree, momentum densities with the gradient
    // and the adjoint fiber terms, and vector 0-forms; with mixing ratios and
    // reference states of n-forms. The linear lie_derivative() and
    // SkewLieDerivative lower through the expansion of their terms. With a
    // density (whose velocity apply() refreshes) the node stays opaque.
    struct Scheme {
        std::string name;
        ExtrusionOptions o;
    };
    std::vector<Scheme> schemes;
    for (const auto& [name, o] : pencil_extrusions())
        if (name == "centered 4" || name == "upwind" || name == "weno5" || name == "weno5z" || name == "teno5")
            schemes.push_back({name, o});
    for (const auto& [name, o] : limited_extrusions())
        if (name == "mc" || name == "mp5") schemes.push_back({name, o});
    // The transposes inside the adjoint fiber term and SkewLieDerivative read
    // the gather adjoints of the extrusion, twice as far: those cases run on
    // a grid with twice the ghost layers.
    for (int n = 1; n <= 3; ++n)
        for (const auto& sc : schemes)
            for (const bool wide : {false, true}) {
                if (n == 3 && sc.name != "centered 4" && sc.name != "weno5") continue;
                const auto scheme = ExtrusionScheme::create(sc.o);
                const int width = wide ? 2 * scheme->stencil_width() : std::max(3, scheme->stencil_width());
                const PetscInt N = n == 1 ? 24 : n == 2 ? 12 : (wide ? 12 : 8);
                const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {true, true, true},
                                                       GridMapping::straight_on_primal(), width);
                const auto V =
                    M->space(FormType{n, Orientation::Twisted, Bundle::cotangent(n, Orientation::Straight)});
                const auto U = V->dual_space();
                const auto F = M->space(n - 1, Orientation::Twisted);
                const auto Vn = M->space(n, Orientation::Twisted);
                const Form rho = positive_form(Vn), ref = positive_form(Vn);
                struct Case {
                    std::string what;
                    SpacePtr space, XS;
                    LieOptions options;
                    int opaque = 0;
                };
                std::vector<Case> cases;
                if (!wide) {
                    cases.push_back({"density, flux", Vn, F, {}});
                    cases.push_back({"density, velocity", Vn, U, {}});
                    cases.push_back({"0-form", M->space(0, Orientation::Straight), U, {}});
                    if (n >= 2) cases.push_back({"1-form", M->space(1, Orientation::Straight), U, {}});
                    if (n == 3) cases.push_back({"twisted 1-form", M->space(1, Orientation::Twisted), F, {}});
                    if (n != 3) {
                        cases.push_back({"momentum, gradient fiber", V, U, {}});
                        cases.push_back(
                            {"vector 0-form", M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)}), U, {}});
                        LieOptions mixing;
                        mixing.mixing_ratio = MixingRatio{&rho};
                        if (sc.name != "centered 4") cases.push_back({"density, mixing ratio", Vn, F, mixing});
                        LieOptions offset;
                        offset.reference = ReferenceState{&ref};
                        cases.push_back({"density, offset reference", Vn, F, offset});
                        LieOptions density;
                        density.density = &rho;
                        cases.push_back({"density weighted", Vn, F, density, 1});
                    }
                } else if (n != 3) {
                    LieOptions adjoint;
                    adjoint.fiber = LieFiber::Adjoint;
                    cases.push_back({"momentum, adjoint fiber", V, U, adjoint});
                }
                for (const auto& c : cases) {
                    const std::string what = std::to_string(n) + "D, " + sc.name + ", " + c.what;
                    const Form X = argument_form(c.XS, 0.4), alpha = positive_form(c.space);
                    const Expr a = Expr::argument(c.space, "alpha");
                    const auto L = LieDerivative::create(X, c.space, scheme, c.options);
                    expect_equivalent(ComposedOperator::create({(*L)(a)}, {a}, "lie"), {&alpha}, c.opaque, what);
                    if (!c.options.mixing_ratio.carrier && !c.options.reference.form && !c.options.density &&
                        scheme->is_linear_in_form()) {
                        const OpPtr A = lie_derivative(X, c.space, scheme);
                        expect_equivalent(ComposedOperator::create({(*A)(a)}, {a}, "linear lie"), {&alpha}, 0,
                                          what + ", lie_derivative()");
                    }
                }
                if (wide && sc.name == "centered 4")
                    for (int k = 0; k <= n; ++k) {
                        const auto S0 = M->space(k, Orientation::Straight);
                        const Form X = argument_form(U, 0.4), alpha = positive_form(S0);
                        const Expr a = Expr::argument(S0, "alpha");
                        const auto S = SkewLieDerivative::create(X, S0, scheme);
                        expect_equivalent(ComposedOperator::create({(*S)(a)}, {a}, "skew lie"), {&alpha}, 0,
                                          std::to_string(n) + "D, SkewLieDerivative of " + std::to_string(k) +
                                              "-forms");
                    }
            }
}

TEST(IR, ReferenceExtrusionsMatchTheNodeByNodeEvaluation)
{
    // i_X alpha with a reference state (step 5b, third part): the deviation
    // from an offset or ratio reference as expressions of held forms, the
    // reference's face values (centered of orders 2 and 4, or supplied)
    // computed in the statements, in one pass (the kernel adds them, or
    // bounds the total with them) or two (the reference's own transport, or
    // the face values times the transport of the carrier or unit density).
    for (int n = 1; n <= 3; ++n) {
        const auto M = extrusion_grid(n);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto V = M->space(n, Orientation::Twisted), V1 = M->space(1, Orientation::Straight);
        const Form X = argument_form(XS, 0.4), a = argument_form(V, 0.2), a1 = argument_form(V1, 0.3);
        const Form ref = positive_form(V), ref1 = argument_form(V1, 0.6);
        const Form rho = positive_form(V), rref = positive_form(V);
        const Form faces = argument_form(XS, 0.8);
        ExtrusionOptions w;
        w.reconstruction = Reconstruction::WENO5;
        w.velocity_order = 4;
        ExtrusionOptions w2 = w;
        w2.velocity_order = 2;
        ExtrusionOptions wb = w;
        wb.bound = FaceBound::Positive;
        ExtrusionOptions mc;
        mc.reconstruction = Reconstruction::Limited;
        mc.bound = FaceBound::Positive;
        struct Case {
            std::string name;
            ExtrusionOptions o;
            ReferenceState r;
            MixingRatio m;
            bool one_form = false;
        };
        std::vector<Case> cases;
        auto offset = [&](ReferenceFace f, int order, bool single) {
            ReferenceState r{&ref, f};
            r.face_order = order;
            r.single_pass = single;
            if (f == ReferenceFace::Supplied) r.face_values = &faces;
            return r;
        };
        cases.push_back({"offset single pass", w, offset(ReferenceFace::Centered, 2, true), {}});
        cases.push_back({"offset single pass faces 4", w, offset(ReferenceFace::Centered, 4, true), {}});
        cases.push_back({"offset two passes faces 4", w, offset(ReferenceFace::Centered, 4, false), {}});
        cases.push_back({"offset supplied single pass", w2, offset(ReferenceFace::Supplied, 2, true), {}});
        cases.push_back({"offset supplied two passes", w, offset(ReferenceFace::Supplied, 2, false), {}});
        cases.push_back({"offset positive", wb, offset(ReferenceFace::Centered, 2, true), {}});
        cases.push_back({"offset positive mc supplied", mc, offset(ReferenceFace::Supplied, 2, true), {}});
        {
            ReferenceState r1{&ref1};
            cases.push_back({"offset 1-forms", w, r1, {}, true});
        }
        ReferenceState rr{&rref, ReferenceFace::Centered, &rho};
        cases.push_back({"ratio", w, rr, MixingRatio{&rho}});
        ReferenceState rs{&rref, ReferenceFace::Supplied, &rho};
        rs.face_values = &faces;
        cases.push_back({"ratio supplied", w, rs, MixingRatio{&rho}});
        cases.push_back({"ratio bounded", wb, rr, MixingRatio{&rho, 0.2, 3.0}});
        cases.push_back({"ratio bounded relaxed", [&] {
                             ExtrusionOptions o = w;
                             o.ratio_bounds = RatioBounds::Relaxed;
                             return o;
                         }(),
                         rr, MixingRatio{&rho, 0.2, 3.0}});
        for (const auto& c : cases) {
            const auto scheme = ExtrusionScheme::create(c.o);
            const auto& VV = c.one_form ? V1 : V;
            const auto I = c.m.carrier ? InteriorProduct::create(XS, VV, scheme, c.m, c.r)
                                       : InteriorProduct::create(XS, VV, scheme, c.r);
            const Expr x = Expr::argument(XS, "X"), y = Expr::argument(VV, "a");
            const auto G = ComposedOperator::create({(*I)(x, y)}, {x, y}, "reference");
            expect_equivalent(G, {&X, c.one_form ? &a1 : &a}, 0, std::to_string(n) + "D, " + c.name);
        }
    }
}

namespace {

// Boxes with walls on every axis (n = 1), on one or both (n = 2) or on the
// last two (n = 3), hosted on either complex, with every layout of the cells
// along the bounded axes.
struct WallGrid {
    std::shared_ptr<const DiscreteManifold> M;
    std::string what;
};
std::vector<WallGrid> wall_grids(int n, int width)
{
    const PetscInt N = n == 1 ? 24 : n == 2 ? 12 : 8;
    std::vector<std::array<bool, 3>> boxes;
    if (n == 1) boxes = {{false, true, true}};
    if (n == 2) boxes = {{false, true, true}, {false, false, true}};
    if (n == 3) boxes = {{true, false, false}};
    const std::pair<stag::AxisLayout, const char*> layouts[] = {{stag::AxisLayout::UniformPrimal, "uniform primal"},
                                                          {stag::AxisLayout::UniformDual, "uniform dual"},
                                                          {stag::AxisLayout::ShiftedDual, "shifted dual"},
                                                          {stag::AxisLayout::ShiftedBoth, "shifted both"}};
    std::vector<WallGrid> out;
    for (const auto& per : boxes)
        for (const auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (const auto& [layout, name] : layouts) {
                if (n == 3 && layout != stag::AxisLayout::UniformPrimal && layout != stag::AxisLayout::ShiftedBoth) continue;
                std::array<stag::AxisLayout, 3> l;
                std::string box;
                for (int a = 0; a < 3; ++a) l[static_cast<std::size_t>(a)] = per[static_cast<std::size_t>(a)] ? stag::AxisLayout::UniformPrimal : layout;
                for (int a = 0; a < n; ++a) box += per[static_cast<std::size_t>(a)] ? "p" : "w";
                out.push_back({test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, per, m, width, l),
                               std::to_string(n) + "D " + box + " " + test::mapping_name(m) + " " + name});
            }
    return out;
}

// x with exterior values.
Form with_exterior(const Form& x, Real phase)
{
    Form e = x.copy();
    (void)test::detail::give_exterior_values(e, phase);
    return e;
}

} // namespace

TEST(IR, CutAndIrregularCellsAtWallsMatchTheNodeByNodeEvaluation)
{
    // i_X alpha at walls on every layout of the cells, for forms hosted on
    // the primal and on the dual complex (whose cells the walls cut), X and
    // alpha with and without exterior values, apart and together: the
    // layout of a pencil follows the flag of the form's exterior values.
    for (int n = 1; n <= 3; ++n)
        for (const auto& [M, grid_name] : wall_grids(n, 4)) {
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const Form X = argument_form(XS, 0.4), Xe = with_exterior(X, 0.3);
            auto schemes = pencil_extrusions();
            for (auto& e : limited_extrusions()) schemes.push_back(e);
            {
                ExtrusionOptions o;
                o.reconstruction = Reconstruction::TENO;
                o.recon.order = 5;
                o.recon.adaptive_cutoff = true;
                schemes.emplace_back("teno5-a", o);
            }
            for (const auto& [name, o] : schemes) {
                const bool few = name == "weno5" || name == "mc" || name == "centered 4";
                if (n == 3 && !few) continue;
                if (n == 2 && !few && name != "weno5z" && name != "weno7" && name != "weno5 positive u4" && name != "mp5" &&
                    name != "teno5-a")
                    continue;
                const auto scheme = ExtrusionScheme::create(o);
                std::vector<Expr> args{Expr::argument(XS, "X")}, outs;
                std::vector<Form> forms, ext;
                for (int k = 1; k <= n; ++k)
                    for (const Orientation or_ : orientations) {
                        const auto V = M->space(k, or_);
                        const auto I = [&]() -> std::shared_ptr<const InteriorProduct> {
                            try {
                                return InteriorProduct::create(XS, V, scheme);
                            } catch (const TypeError&) {
                                return nullptr; // not on this grid
                            }
                        }();
                        if (!I) continue;
                        args.push_back(Expr::argument(V, "a" + std::to_string(args.size())));
                        forms.push_back(argument_form(V, 0.1 * static_cast<Real>(args.size())));
                        ext.push_back(with_exterior(forms.back(), 0.2 * static_cast<Real>(args.size())));
                        outs.push_back((*I)(args[0], args.back()));
                    }
                if (outs.empty()) continue;
                const auto G = ComposedOperator::create(outs, args, "wall extrusions");
                const std::string what = grid_name + ", " + name;
                for (int e = 0; e < 4; ++e) {
                    std::vector<const Form*> x{(e & 1) ? &Xe : &X};
                    for (const auto& f : (e & 2) ? ext : forms) x.push_back(&f);
                    expect_equivalent(G, x, 0,
                                      what + ((e & 1) ? ", exterior values of X" : "") +
                                          ((e & 2) ? ", exterior values of alpha" : ""));
                }
            }
        }
}

TEST(IR, TransposesAtWallsMatchTheNodeByNodeEvaluation)
{
    // The adjoint of i_X alpha in alpha and in X at walls, with velocity samples of order 4: the partials read X
    // across the axis along which the covector's inflow cells reach into the domain, so the data part next to a
    // rank boundary is summed over the ranks.
    for (const auto& [M, grid_name] : wall_grids(2, 3)) {
        const auto XS = M->space(1, Orientation::Twisted);
        const Form X = argument_form(XS, 0.4);
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::Centered;
        o.velocity_order = 4;
        const auto V = M->space(2, Orientation::Twisted);
        const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
        const Expr x = Expr::argument(XS, "X"), a = Expr::argument(V, "a");
        const auto G = ComposedOperator::create({(*I)(x, a)}, {x, a}, "contraction");
        const Form f = argument_form(V, 0.1), w = argument_form(G->range(0), 0.7);
        expect_equivalent(G->adjoint_operator(), {&X, &f, &w}, 0, grid_name + ", adjoint");
    }
}

TEST(IR, MappedExtrusionsMatchTheNodeByNodeEvaluation)
{
    // i_X alpha on a non-orthogonal map, periodic and with walls: the
    // velocity from a flux (whose exterior values have their own measures)
    // and from a vector 0-form (the inverse Jacobians), and indicators that
    // read the physical densities.
    for (int n = 1; n <= 3; ++n)
        for (const bool per : {true, false})
            for (const auto& m : mappings) {
                if (n == 3 && !(m == GridMapping::straight_on_primal())) continue;
                const test::mapped::Perturbed pm{n, n == 3 ? 0.03 : 0.04};
                const PetscInt N = n == 1 ? 24 : n == 2 ? 12 : 8;
                const auto M = test::mapped::analytic_manifold(n, {per, per, per}, [&](auto& o) {
                    o.map = pm.map();
                    o.jacobian = pm.jacobian();
                }, {N, N, N}, m, 4);
                const std::string at = std::to_string(n) + "D " + (per ? "periodic " : "walls ") + test::mapping_name(m);
                struct Velocity {
                    std::string name;
                    SpacePtr X;
                };
                const std::vector<Velocity> velocities{
                    {"flux", M->space(n - 1, Orientation::Twisted)},
                    {"vector", M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)})}};
                for (const auto& [velocity, XS] : velocities) {
                    const Form X = argument_form(XS, 0.4), Xe = with_exterior(X, 0.3);
                    for (const std::string name : {"centered 4", "weno5", "weno5 physical", "teno5 physical", "mc", "weno5 positive",
                                                   "block weno5 physical", "directional weno3 physical"}) {
                        if (n == 3 && name != "weno5" && name != "weno5 physical") continue;
                        const bool block = name.starts_with("block"), directional = name.starts_with("directional");
                        if ((block || directional) && !per) continue; // blocks at walls are not lowered
                        ExtrusionOptions o;
                        o.velocity_order = 4;
                        o.reconstruction = name == "centered 4"       ? Reconstruction::Centered
                                           : name == "mc"             ? Reconstruction::Limited
                                           : name == "teno5 physical" ? Reconstruction::TENO
                                           : directional              ? Reconstruction::WENO3
                                                                      : Reconstruction::WENO5;
                        if (name == "teno5 physical") o.recon.order = 5;
                        if (block) o.stencil = ExtrusionStencil::Block;
                        if (directional) o.stencil = ExtrusionStencil::Directional;
                        o.indicators = name.ends_with("physical") ? IndicatorSpace::Physical : IndicatorSpace::Reference;
                        if (name.ends_with("positive")) o.bound = FaceBound::Positive;
                        const auto scheme = ExtrusionScheme::create(o);
                        std::vector<Expr> args{Expr::argument(XS, "X")}, outs;
                        std::vector<Form> forms, ext;
                        for (int k = 1; k <= n; ++k)
                            for (const Orientation or_ : orientations) {
                                const auto V = M->space(k, or_);
                                const auto I = [&]() -> std::shared_ptr<const InteriorProduct> {
                                    try {
                                        return InteriorProduct::create(XS, V, scheme);
                                    } catch (const TypeError&) {
                                        return nullptr;
                                    }
                                }();
                                if (!I) continue;
                                args.push_back(Expr::argument(V, "a" + std::to_string(args.size())));
                                forms.push_back(argument_form(V, 0.1 * static_cast<Real>(args.size())));
                                ext.push_back(with_exterior(forms.back(), 0.2 * static_cast<Real>(args.size())));
                                outs.push_back((*I)(args[0], args.back()));
                            }
                        ASSERT_FALSE(outs.empty());
                        const auto G = ComposedOperator::create(outs, args, "mapped extrusions");
                        const std::string what = at + ", " + velocity + ", " + name;
                        for (int e = 0; e < (per ? 1 : 2); ++e) {
                            std::vector<const Form*> x{e ? &Xe : &X};
                            for (const auto& f : e ? ext : forms) x.push_back(&f);
                            expect_equivalent(G, x, 0, what + (e ? ", exterior values" : ""));
                        }
                    }
                }
            }
}

TEST(IR, ReferencesAndCarriersAtWallsMatchTheNodeByNodeEvaluation)
{
    // Reference states, mixing ratios and the frozen extrusion node at
    // walls, on every layout of the cells and both complexes, without and
    // with exterior values of every form: the held forms' exterior values
    // are read with their own flags, which follow the forms from one
    // evaluation to the next.
    for (int n = 1; n <= 2; ++n)
        for (const auto& [M, grid_name] : wall_grids(n, 6)) {
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const auto V = M->space(n, Orientation::Twisted);
            const Form X = argument_form(XS, 0.4), a = argument_form(V, 0.2), Xe = with_exterior(X, 0.3),
                       ae = with_exterior(a, 0.7);
            const FormFunction one = [](std::span<const Real>, std::span<Scalar> v) {
                for (auto& x : v) x = 1.3;
            };
            // The held forms: values, and exterior values given below.
            Form ref = positive_form(V), rho = carrier_form(V), rref = positive_form(V), rcar = positive_form(V);
            const Form faces = argument_form(XS, 0.8);
            struct Case {
                std::string name;
                std::shared_ptr<const InteriorProduct> I;
            };
            std::vector<Case> cases;
            auto add = [&](const std::string& name, auto&& make) {
                cases.push_back({name, make()});
            };
            for (const auto& mc : mixing_extrusions()) {
                if (n == 2 && mc.name != "weno5 positive relaxed u4" && mc.name != "mc positive kappa local u4") continue;
                add("mixing " + mc.name, [&] {
                    return InteriorProduct::create(XS, V, ExtrusionScheme::create(mc.o), MixingRatio{&rho, mc.lower, mc.upper});
                });
            }
            for (const bool bounded : {false, true}) {
                ExtrusionOptions o;
                o.reconstruction = Reconstruction::WENO5;
                o.velocity_order = 4;
                if (bounded) o.bound = FaceBound::Positive;
                const auto scheme = ExtrusionScheme::create(o);
                const std::string b = bounded ? " bounded" : "";
                for (const int order : {2, 4, 6})
                    for (const bool single : {true, false}) {
                        if (bounded && !single) continue;
                        ReferenceState r{&ref, ReferenceFace::Centered};
                        r.face_order = order;
                        r.single_pass = single;
                        add("offset faces " + std::to_string(order) + (single ? " single pass" : "") + b,
                            [&] { return InteriorProduct::create(XS, V, scheme, r); });
                    }
                add("offset supplied" + b, [&] {
                    return InteriorProduct::create(XS, V, scheme, ReferenceState{&ref, ReferenceFace::Supplied, nullptr, &faces});
                });
                const MixingRatio m = bounded ? MixingRatio{&rho, 0.2, 3.0} : MixingRatio{&rho};
                add("ratio" + b, [&] {
                    return InteriorProduct::create(XS, V, scheme, m, ReferenceState{&rref, ReferenceFace::Centered, &rcar});
                });
                add("ratio supplied" + b, [&] {
                    return InteriorProduct::create(XS, V, scheme, m,
                                                   ReferenceState{&rref, ReferenceFace::Supplied, &rcar, &faces});
                });
            }
            const Expr x = Expr::argument(XS, "X"), y = Expr::argument(V, "a");
            for (const auto& c : cases) {
                const auto G = ComposedOperator::create({(*c.I)(x, y)}, {x, y}, "held forms at walls");
                // In 2D a mixing ratio on cells that walls cut (fluxes, bounds and clip) reads up to eight cells away
                // as one step, and is a graph of its own where the ghost layers do not reach: its steps, which
                // with_carrier() gives, are statements.
                // So are the limits with a reference state, whose steps the graph of a Lie derivative has
                // (tests/test_cut_cell_references.cpp).
                const bool cut = n == 2 && V->cells().complex == Complex::Dual;
                const bool referenced = c.I->reference().form != nullptr;
                const bool steps = cut && c.I->mixing_ratio().carrier && !referenced;
                const bool own_graph = cut && referenced && c.name.ends_with(" bounded");
                const auto S = steps ? ComposedOperator::create({c.I->with_carrier(x, y, Expr::parameter(rho, "rho"))},
                                                                {x, y}, "steps at walls")
                                     : nullptr;
                auto check = [&](const std::vector<const Form*>& in, const std::string& data) {
                    expect_equivalent(G, in, steps || own_graph ? -1 : 0, grid_name + ", " + c.name + data);
                    if (!steps) return;
                    expect_equivalent(S, in, 0, grid_name + ", " + c.name + ", steps" + data);
                    Form one_step = G->range()->zeros(), many = G->range()->zeros();
                    G->apply(in, one_step);
                    S->apply(in, many);
                    EXPECT_LE(test::detail::full_norm(test::detail::full_diff(one_step, many)),
                              tol * std::max<Real>(1, test::detail::full_norm(many)))
                        << grid_name << ", " << c.name << data;
                };
                for (Form* f : {&ref, &rho, &rref, &rcar}) f->clear_exterior_values();
                check({&X, &a}, "");
                for (Form* f : {&ref, &rho, &rref, &rcar}) f->set_exterior_values(one, FieldKind::Components);
                check({&Xe, &ae}, ", exterior values");
            }
            // The frozen node E(s, omega; w, beta; rho).
            for (Form* f : {&ref, &rho, &rref, &rcar}) f->clear_exterior_values();
            for (const std::string name : {"centered 4", "weno5", "mc", "weno5 positive u4", "mixing"}) {
                ExtrusionOptions o;
                o.velocity_order = 4;
                o.reconstruction = Reconstruction::WENO5;
                if (name == "centered 4") o.reconstruction = Reconstruction::Centered;
                if (name == "mc") o.reconstruction = Reconstruction::Limited;
                if (name == "weno5 positive u4" || name == "mixing") o.bound = FaceBound::Positive;
                const auto scheme = ExtrusionScheme::create(o);
                const auto I = name == "mixing" ? InteriorProduct::create(XS, V, scheme, MixingRatio{&rho})
                                                : InteriorProduct::create(XS, V, scheme);
                if (name == "mixing" && V->cells().complex == Complex::Dual) {
                    // On cells that walls cut the product limits the fluxes with a graph of its own: no frozen node.
                    EXPECT_THROW((void)I->frozen_extrusion(FrozenExtrusionPart::Value), TypeError);
                    continue;
                }
                const auto E = I->frozen_extrusion(FrozenExtrusionPart::Value);
                std::vector<Expr> args;
                for (int i = 0; i < E->num_inputs(); ++i)
                    args.push_back(Expr::argument(E->input(i), "e" + std::to_string(i)));
                const auto G = ComposedOperator::create({(*E)(args)}, args, "frozen");
                const Form w = argument_form(XS, 0.5), b = argument_form(V, 0.3), we = with_exterior(w, 0.1),
                           be = with_exterior(b, 0.6);
                Form rho_e = rho.copy();
                rho_e.set_exterior_values(one, FieldKind::Components);
                for (int e = 0; e < 5; ++e) {
                    // Exterior values of nothing, of the side and the weights, of the linear inputs, of the
                    // carrier, and of all.
                    const bool nl = e == 1 || e == 4, li = e == 2 || e == 4, ca = e == 3 || e == 4;
                    std::vector<const Form*> in{nl ? &Xe : &X, nl ? &ae : &a, li ? &we : &w, li ? &be : &b};
                    if (E->num_inputs() == 5) in.push_back(ca ? &rho_e : &rho);
                    expect_equivalent(G, in, 0, grid_name + ", frozen " + name + ", exterior values " + std::to_string(e));
                }
            }
        }
}

TEST(IR, TransposesWriteTheirDataPartsOutsideTheDomain)
{
    // d on a space of the dual complex reads the natural data of its
    // argument; its transpose has a data part, the sums of the covector on
    // the cells outside the domain (apply_transpose() with
    // has_data_transpose()). The lowered transpose writes it with
    // statements "for p outside the domain". In the adjoint graph of
    // u u + d^T w, (d^T)^T lowers as d: no opaque step.
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : test::grid_kinds) {
            if (g.periodic) continue;
            for (const auto& m : mappings) {
                const auto M = grid(n, g, m);
                for (const Orientation o : orientations)
                    for (int k = 0; k < n; ++k) {
                        const std::string what = label(n, g, m, o) + ", k = " + std::to_string(k);
                        const auto V = M->space(k, o);
                        const auto d = ExteriorDerivative::create(V);
                        const Expr w = Expr::argument(d->range(), "w");
                        const auto T = ComposedOperator::create((*transpose(d))(w), {w}, "transpose");
                        const Form y = argument_form(d->range(), 0.7);
                        expect_equivalent(T, {&y}, 0, what + ", transpose");
                        const ir::Program p = ir::lower(*T);
                        const bool outside = p.print().find("for p outside the domain") != std::string::npos;
                        EXPECT_EQ(outside, d->reads_boundary_data()) << what << "\n" << p.print();
                        if (d->reads_boundary_data()) {
                            // The data part is not zero.
                            Form t = (*T)(y);
                            Form t0 = t.copy();
                            t0.clear_data();
                            EXPECT_GT(test::detail::full_norm(test::detail::full_diff(t, t0)), 1e-3) << what;
                        }
                        // The adjoint graph of u u + d^T w.
                        const Expr u = Expr::argument(V, "u");
                        const auto S = ComposedOperator::create(valuewise::multiply(u, u) + (*transpose(d))(w), {u, w});
                        const Form x = argument_form(V, 0.3), z = argument_form(V, 0.9);
                        expect_equivalent(S->adjoint_operator(), {&x, &y, &z}, 0, what + ", adjoint graph");
                    }
            }
        }
    // A printed program: the transpose of d on the dual vertices of a 1D grid.
    const auto M = test::make_box_manifold(1, {4, 4, 4}, {1.0, 1.0, 1.0}, {false, false, false},
                                           GridMapping::twisted_on_primal(), 1);
    const auto V = M->space(0, Orientation::Straight);
    const auto d = ExteriorDerivative::create(V);
    ASSERT_TRUE(d->reads_boundary_data());
    const Expr w = Expr::argument(d->range(), "w");
    expect_golden(ir::lower(*ComposedOperator::create((*transpose(d))(w), {w}, "transpose")), "transpose_walls_1d");
}

TEST(IR, BoundaryDataNodesMatchTheNodeByNodeEvaluation)
{
    // The boundary data nodes lower to statements on the owned values, the
    // natural boundary data (outside the domain) and the exterior values
    // (Region::Kind::Exterior, reads of exterior values): with_exterior_values,
    // with_natural_values, with_boundary_values with constant data,
    // impose_inflow, and their tangent and adjoint graphs.
    const FormFunction smooth = [](std::span<const Real> x, std::span<Scalar> out) {
        Real r = 0.3;
        for (std::size_t a = 0; a < x.size(); ++a) r += std::sin(1.3 * x[a] + 0.2 * static_cast<Real>(a + 1));
        out[0] = r;
    };
    const test::GridKind walls{false, stag::AxisLayout::UniformPrimal};
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = grid(n, walls, m);
            for (const Orientation o : orientations)
                for (int k = 0; k <= n; ++k) {
                    const std::string what = label(n, walls, m, o) + ", k = " + std::to_string(k);
                    const auto V = M->space(k, o);
                    // with_exterior_values(x, e): x's natural data, e's exterior values, or none.
                    const Expr x = Expr::argument(V, "x"), e = Expr::argument(V, "e");
                    const auto W = ComposedOperator::create(with_exterior_values(x, e), {x, e}, "exterior");
                    Form xv = argument_form(V, 0.3), ev = test::random_form(V);
                    const bool ext = test::detail::give_exterior_values(ev, 0.9);
                    expect_equivalent(W, {&xv, &ev}, 0, what + ", with_exterior_values");
                    const Form plain = test::random_form(V);
                    expect_equivalent(W, {&plain, &plain}, 0, what + ", with_exterior_values without data");
                    if (ext) {
                        const ir::Program p = ir::lower(*W);
                        EXPECT_NE(p.print().find("exterior values, for p in the ghosted box"), std::string::npos)
                            << what << "\n" << p.print();
                    }
                    // Its derivatives: the tangent carries the data of the directions, the adjoint those of
                    // the covector.
                    const Form dx = argument_form(V, 0.5), w = argument_form(V, 1.1);
                    Form de = test::random_form(V);
                    (void)test::detail::give_exterior_values(de, 0.4);
                    Form wd = w.copy();
                    (void)test::detail::give_exterior_values(wd, 0.6);
                    expect_equivalent(W->tangent_operator(), {&xv, &ev, &dx, &de}, 0, what + ", tangent");
                    expect_equivalent(W->adjoint_operator(), {&xv, &ev, &wd}, 0, what + ", adjoint");
                    if (V->cells().complex != Complex::Dual || k >= n) continue;
                    // with_natural_values(x) on a space with a natural condition, under d.
                    if (k == 1 && n == 2) continue; // degree-1 data in 2D need a field kind
                    const auto Vn = V->with_natural({NaturalCondition{.region = BoundaryRegion::all(), .value = smooth}});
                    const auto d = ExteriorDerivative::create(Vn);
                    const Expr xn = Expr::argument(Vn, "x");
                    const auto N = ComposedOperator::create((*d)(with_natural_values(xn)), {xn}, "natural");
                    Form xs = Vn->zeros();
                    VecCopy(xv.global_vec(), xs.global_vec());
                    (void)test::detail::give_exterior_values(xs, 0.2);
                    expect_equivalent(N, {&xs}, 0, what + ", d(with_natural_values)");
                    const auto NW = ComposedOperator::create(with_natural_values(xn), {xn}, "natural values");
                    expect_equivalent(NW, {&xs}, 0, what + ", with_natural_values");
                    // with_boundary_values(x, g): data that are constant, and those of a parameter.
                    const Form gb = test::random_form(V->boundary_space());
                    const Expr xb = Expr::argument(V, "x");
                    const auto B = ComposedOperator::create(with_boundary_values(xb, Expr::constant(gb.copy(), "g")),
                                                            {xb}, "constant data");
                    expect_equivalent(B, {&xv}, 0, what + ", with_boundary_values (constant)");
                    const auto BP = ComposedOperator::create(with_boundary_values(xb, Expr::parameter(gb, "g")), {xb},
                                                             "parameter data");
                    expect_equivalent(BP, {&xv}, 0, what + ", with_boundary_values (parameter)");
                }
            // impose_inflow on 0-forms with the inflow data of a parameter, and its derivatives (the skew
            // Lie derivative needs three ghost layers for its exterior values).
            const auto M3 = test::make_manifold(n, n == 1 ? 12 : 6, false, m, 1, PETSC_COMM_WORLD, 3);
            auto V = M3->space(0, Orientation::Straight);
            if (V->cells().complex != Complex::Primal) V = M3->space(0, Orientation::Twisted);
            const auto XS = M3->space(n - 1, Orientation::Twisted);
            const auto U = [](std::span<const Real> y, Real* v) {
                const Real c[3] = {0.7, -0.45, 0.35};
                for (std::size_t a = 0; a < y.size(); ++a) v[a] = c[a];
            };
            Form X = XS->from_vector_field(test::vector_of(U, n), FieldKind::NMinusOneForm, {6});
            X.set_exterior_values(test::vector_of(U, n), FieldKind::NMinusOneForm, {6});
            const auto L = SkewLieDerivative::create(X, V, ExtrusionScheme::centered(), SkewInflow::Strong);
            Form data = V->zeros();
            data.set_exterior_values(smooth, {6});
            const Expr a = Expr::argument(V, "a");
            const auto I = ComposedOperator::create(impose_inflow(L, with_exterior_values(a, Expr::parameter(data, "data"))),
                                                    {a}, "imposed");
            const Form av = test::random_form(V), da = test::random_form(V);
            Form wa = test::random_form(V);
            (void)test::detail::give_exterior_values(wa, 0.6);
            const std::string what = std::to_string(n) + "D " + test::mapping_name(m) + ", impose_inflow";
            expect_equivalent(I, {&av}, 0, what);
            expect_equivalent(I->tangent_operator(), {&av, &da}, 0, what + ", tangent");
            expect_equivalent(I->adjoint_operator(), {&av, &wa}, 0, what + ", adjoint");
            // Its Jacobian and transpose as operators (the inflow data of the direction, or the covector).
            const Expr imposed = impose_inflow(L, Expr::argument(V, "b"));
            const auto J = imposed.node()->nonlinear->jacobian(av);
            const Expr v = Expr::argument(V, "v");
            Form dv = test::random_form(V);
            (void)test::detail::give_exterior_values(dv, 0.8);
            expect_equivalent(ComposedOperator::create((*J)(v), {v}, "J"), {&dv}, 0, what + ", J");
            expect_equivalent(ComposedOperator::create((*transpose(J))(v), {v}, "J^T"), {&wa}, 0, what + ", J^T");
        }
}

TEST(IR, DotsOfPacksPrintFoldDifferentiateAndEvaluate)
{
    // The loop node: dot(T[r], [values]) = sum_q T(r, q) values_q, the
    // matrix a table of coefficients. It folds over constants, its tangent is
    // the dot of the tangents (a unit seed folds to the coefficient), and it
    // evaluates as the sum it stands for.
    const auto M = test::make_box_manifold(2, {6, 6, 6}, {1.0, 0.7, 1.3}, {true, true, true},
                                           GridMapping::straight_on_primal(), 2);
    const auto V2 = M->space(2, Orientation::Straight);
    ir::Program p("dots", 2);
    const int a = p.add_form_field(ir::Role::Argument, V2, 0, -1, "cells");
    const ir::Ref x0 = p.read(a, 3u, 0, {-1, 0, 0}), x1 = p.read(a, 3u, 0), x2 = p.read(a, 3u, 0, {1, 1, 0});
    const int T = p.add_matrix(2, 3, {1, -2, 0.5, 0, 3, 0}, "a test matrix");
    EXPECT_EQ(p.add_matrix(2, 3, {1, -2, 0.5, 0, 3, 0}, "again"), T);
    const ir::Ref pk = p.pack({x0, x1, x2});
    EXPECT_EQ(p.pack({x0, x1, x2}), pk);
    const ir::Ref d0 = p.dot(T, 0, pk);
    EXPECT_EQ(p.print(d0), "dot(T0[0], [a0[xy](p-x), a0[xy](p), a0[xy](p+x+y)])");
    // Row 1 reads one value only: 3 x1.
    EXPECT_EQ(p.dot(T, 1, pk), p.multiply(p.constant(3), x1));
    EXPECT_EQ(p.dot(T, 0, {p.constant(1), p.constant(2), p.constant(4)}), p.constant(-1));
    EXPECT_EQ(p.dot(T, 0, {p.constant(1), x1, p.constant(4)}), p.add(p.multiply(p.constant(-2), x1), p.constant(3)));
    // Tangents: the dot of the tangents; seeded on x2 alone, the coefficient 0.5.
    const ir::Ref t = ir::tangent(p, d0, [&](const ir::Access& acc) { return p.read(a, acc.stratum, 0, acc.offset); });
    EXPECT_EQ(t, d0);
    const ir::Access a2 = p.accesses()[static_cast<std::size_t>(p.node(x2).index)];
    const ir::Ref t2 = ir::tangent(p, d0, [&](const ir::Access& acc) {
        return !(acc < a2) && !(a2 < acc) ? p.constant(1) : ir::Ref(-1);
    });
    EXPECT_EQ(t2, p.constant(0.5));
    EXPECT_EQ(ir::shifted(p, d0, {1, 0, 0}),
              p.dot(T, 0, {p.read(a, 3u, 0), p.read(a, 3u, 0, {1, 0, 0}), p.read(a, 3u, 0, {2, 1, 0})}));
    // Evaluated: the dot less the sum it stands for is zero.
    const ir::Ref sum = p.add(p.subtract(x0, p.multiply(p.constant(2), x1)), p.multiply(p.constant(0.5), x2));
    add_lowered_step(p, V2, {a}, 1, [&](int o) {
        return std::vector<ir::Statement>{{o, 3u, 0, {}, p.subtract(p.multiply(d0, d0), p.multiply(sum, sum))}};
    });
    const Form x = test::random_form(V2);
    Form y = V2->zeros();
    ir::evaluate(p, {&x}, {&y});
    EXPECT_LE(test::detail::full_norm(y), 1e-12);
    EXPECT_NE(p.print().find("T0: matrix, 2 rows of 3, a test matrix"), std::string::npos);
}

TEST(IR, QuotientsShareTheirReciprocals)
{
    // Quotients with one denominator divide once (compact(true), before kernels are written), a number in the
    // denominator never; a single quotient stays a division. The values change by round-off.
    const auto M = test::make_box_manifold(2, {6, 6, 6}, {1.0, 0.7, 1.3}, {true, true, true},
                                           GridMapping::straight_on_primal(), 2);
    const auto V = M->space(2, Orientation::Straight);
    const auto build = [&](bool share) {
        ir::Program p("quotients", 2);
        const int a = p.add_form_field(ir::Role::Argument, V, 0, -1, "cells");
        const ir::Ref x = p.read(a, 3u, 0), y = p.read(a, 3u, 0, {1, 0, 0}), one = p.constant(1);
        const ir::Ref d = p.add(p.constant(2), p.multiply(x, x)), e = p.add(p.constant(3), p.multiply(y, y));
        const ir::Ref shared = p.add(p.add(p.divide(x, d), p.divide(y, d)), p.divide(one, d));
        const ir::Ref rest = p.add(p.divide(y, e), p.divide(p.multiply(x, y), p.constant(3)));
        add_lowered_step(p, V, {a}, 1,
                         [&](int o) { return std::vector<ir::Statement>{{o, 3u, 0, {}, p.add(shared, rest)}}; });
        p.compact(share);
        return p;
    };
    const auto divisions = [](const ir::Program& p) {
        int n = 0;
        for (const ir::Node& v : p.nodes()) n += v.op == ir::Op::Divide;
        return n;
    };
    const ir::Program plain = build(false), shared = build(true);
    EXPECT_EQ(divisions(plain), 5);
    EXPECT_EQ(divisions(shared), 2); // 1 / d and y / e
    const Form x = test::random_form(V);
    Form y = V->zeros(), z = V->zeros();
    ir::evaluate(plain, {&x}, {&y});
    ir::evaluate(shared, {&x}, {&z});
    EXPECT_GT(y.norm2(), 0.1);
    z.axpy(-1.0, y);
    EXPECT_LT(z.norm2(), 1e-14 * y.norm2());
}

TEST(IR, ConditionsKeepTheirQuotients)
{
    // x / x is 1 and x * (1 / x) is not always: a quotient that a condition depends on stays a division, so that every
    // program (a value, its derivative, its transpose, its matrix) takes the same branch.
    const auto M = test::make_box_manifold(2, {16, 16, 6}, {1.0, 0.7, 1.3}, {true, true, true},
                                           GridMapping::straight_on_primal(), 1);
    const auto V = M->space(2, Orientation::Straight);
    ir::Program p("conditions", 2);
    const int a = p.add_form_field(ir::Role::Argument, V, 0, -1, "x"), b = p.add_form_field(ir::Role::Argument, V, 1, -1, "y");
    const ir::Ref x = p.read(a, 3u, 0), y = p.read(b, 3u, 0), one = p.constant(1);
    // Of two forms with the same values; the other quotients by y share their division.
    const ir::Ref at_least_one = p.select(p.subtract(p.divide(x, y), one), one, p.constant(0));
    const ir::Ref rest = p.add(p.divide(one, y), p.divide(p.multiply(x, x), y));
    // The derivatives of max(2 x / y, 2) and of |3 x / y - 3| jump there too, through the functions Step and Sign.
    const ir::Ref two = p.constant(2), three = p.constant(3);
    const ir::Ref step = p.function(PointwiseFunction::Step, p.subtract(p.divide(p.multiply(two, x), y), two));
    const ir::Ref sign = p.function(PointwiseFunction::Sign, p.subtract(p.divide(p.multiply(three, x), y), three));
    int node = 0;
    for (const ir::Ref e : {at_least_one, step, sign, rest})
        add_lowered_step(p, V, {a, b}, ++node, [&](int o) { return std::vector<ir::Statement>{{o, 3u, 0, {}, e}}; });
    p.compact(true);
    int divisions = 0;
    for (const ir::Node& v : p.nodes()) divisions += v.op == ir::Op::Divide;
    EXPECT_EQ(divisions, 4); // x / y, 2 x / y, 3 x / y and 1 / y
    Form v = test::random_form(V);
    std::vector<Form> out;
    for (int i = 0; i < 4; ++i) out.push_back(V->zeros());
    const Form w = v.copy();
    ir::evaluate(p, {&v, &w}, {&out[0], &out[1], &out[2], &out[3]});
    for (int i = 0; i < 3; ++i) {
        PetscReal least = 0;
        VecMin(out[static_cast<std::size_t>(i)].global_vec(), nullptr, &least);
        EXPECT_EQ(least, 1) << i;
    }
}

TEST(IR, GuardsAndStopGradientsPrintAndEvaluate)
{
    // inside(a0[x](p-x), a0[x](p-x)) on the vertices of a bounded 2D grid:
    // zero on the vertices of the first column, where the edge p - x is
    // beyond the wall; the value elsewhere. stop_gradient leaves the value
    // and has tangent zero.
    const auto M = test::make_box_manifold(2, {6, 6, 6}, {1.0, 0.7, 1.3}, {false, false, false},
                                           GridMapping::straight_on_primal(), 1);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto V0 = M->space(0, Orientation::Straight);
    ir::Program p("guards", 2);
    const int a = p.add_form_field(ir::Role::Argument, V1, 0, -1, "edges");
    const ir::Ref r = p.read(a, 1u, 0, {-1, 0, 0});
    const ir::Ref g = p.guard(r, a, 1u, {-1, 0, 0});
    const ir::Ref sg = p.stop_gradient(p.multiply(g, g));
    EXPECT_EQ(p.stop_gradient(sg), sg);
    EXPECT_EQ(p.stop_gradient(p.constant(2)), p.constant(2));
    EXPECT_EQ(p.print(g), "inside(a0[x](p-x), a0[x](p-x))");
    EXPECT_EQ(p.print(sg), "stop_gradient(inside(a0[x](p-x), a0[x](p-x)) * inside(a0[x](p-x), a0[x](p-x)))");
    EXPECT_EQ(ir::tangent(p, sg, [&](const ir::Access& acc) { return p.read(a, acc.stratum, 0, acc.offset); }), -1);
    EXPECT_EQ(ir::shifted(p, g, {1, 0, 0}), p.guard(p.read(a, 1u, 0), a, 1u, {0, 0, 0}));
    EXPECT_TRUE(ir::always_inside(2, 1u, 0u, {0, 0, 0}) == false); // the vertex at N has no edge x
    EXPECT_TRUE(ir::always_inside(2, 0u, 1u, {0, 0, 0}));
    EXPECT_TRUE(ir::always_inside(2, 0u, 1u, {1, 0, 0}));
    EXPECT_FALSE(ir::always_inside(2, 0u, 0u, {1, 0, 0}));
    add_lowered_step(p, V0, {a}, 1, [&](int o) { return std::vector<ir::Statement>{{o, 0u, 0, {}, p.add(g, sg)}}; });
    const Form x = test::random_form(V1);
    Form y = V0->zeros();
    ir::evaluate(p, {&x}, {&y});
    // The expected values from the global layout of the vertices.
    DM dm = V0->dm();
    DMStagStencil pos{};
    PetscInt xs, ys, zs, nx, ny, nz;
    DMStagGetCorners(dm, &xs, &ys, &zs, &nx, &ny, &nz, nullptr, nullptr, nullptr);
    PetscInt N[3];
    DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]);
    Vec xl, yl;
    DMGetLocalVector(x.space().dm(), &xl);
    DMGlobalToLocal(x.space().dm(), x.global_vec(), INSERT_VALUES, xl);
    DMGetLocalVector(dm, &yl);
    DMGlobalToLocal(dm, y.global_vec(), INSERT_VALUES, yl);
    Real err = 0;
    for (PetscInt j = ys; j < ys + ny + (ys + ny == N[1] ? 1 : 0); ++j)
        for (PetscInt i = xs; i < xs + nx + (xs + nx == N[0] ? 1 : 0); ++i) {
            Real expected = 0;
            if (i >= 1) {
                DMStagStencil e{};
                e.i = i - 1;
                e.j = j;
                e.loc = DMSTAG_DOWN;
                e.c = 0;
                PetscScalar v;
                DMStagVecGetValuesStencil(x.space().dm(), xl, 1, &e, &v);
                expected = v + v * v;
            }
            pos.i = i;
            pos.j = j;
            pos.loc = DMSTAG_DOWN_LEFT;
            pos.c = 0;
            PetscScalar got;
            DMStagVecGetValuesStencil(dm, yl, 1, &pos, &got);
            err = std::max<Real>(err, std::abs(got - expected));
        }
    DMRestoreLocalVector(x.space().dm(), &xl);
    DMRestoreLocalVector(dm, &yl);
    EXPECT_LE(err, 1e-14);
}

TEST(IR, BoundedZeroFormsMatchTheNodeByNodeEvaluation)
{
    // L_X f = i_X df with the bounds of a 0-form (FaceBound::Monotone and FaceBound::SmoothExtrema: the interval of
    // the face value of either sign, and its widening at resolved extrema), on pencils and blocks of periodic boxes;
    // i_X of 1-forms at walls with and without exterior values; and Monotone with the clip of the product correction
    // on densities of both signs.
    struct Case {
        std::string name;
        ExtrusionOptions o;
    };
    std::vector<Case> cases;
    for (FaceBound b : {FaceBound::Monotone, FaceBound::SmoothExtrema}) {
        const std::string n = b == FaceBound::Monotone ? " monotone" : " smooth extrema";
        ExtrusionOptions o;
        o.bound = b;
        o.velocity_order = 4;
        o.ratio_relaxation = 0.3; // the widened bounds clip too
        o.reconstruction = Reconstruction::WENO5;
        cases.push_back({"weno5" + n, o});
        o.stencil = ExtrusionStencil::Block;
        cases.push_back({"block weno5" + n, o});
        o.stencil = ExtrusionStencil::Directional;
        o.reconstruction = Reconstruction::WENO3;
        cases.push_back({"directional weno3" + n, o});
        o.stencil = ExtrusionStencil::Pencil;
        o.upwind_switch = UpwindSwitch::Tanh;
        o.switch_width = 0.3;
        o.bound_kappa = 1.5;
        cases.push_back({"weno3 tanh kappa" + n, o});
    }
    for (int n = 1; n <= 3; ++n) {
        const PetscInt N = n == 1 ? 24 : n == 2 ? 10 : 8;
        std::vector<std::array<bool, 3>> boxes{{true, true, true}, {false, true, true}};
        if (n == 2) boxes.push_back({false, false, true});
        for (const auto& per : boxes) {
            const bool walls = !per[0];
            const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, per, GridMapping::straight_on_primal(), 4);
            const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(0, Orientation::Straight),
                       D = M->space(n, Orientation::Twisted);
            const Form X = argument_form(XS, 0.4), a = argument_form(D, 0.2);
            // A wave that the grid resolves with a little noise, whose extrema are widened, and rough data.
            Form wave = test::from_components(V, [&](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = 0;
                for (int q = 0; q < n; ++q) v[0] += std::sin(2 * test::pi * (x[q] / std::array{1.0, 0.7, 1.3}[q] + 0.03));
            });
            wave.axpy(0.002, test::random_form(V));
            const Form rough = argument_form(V, 0.7);
            for (const auto& c : cases) {
                if (c.o.stencil != ExtrusionStencil::Pencil && (walls || n == 1)) continue;
                if (c.o.stencil == ExtrusionStencil::Directional && n == 3) continue; // nine candidates: slow here
                const std::string what = std::to_string(n) + "D " + (walls ? "walls " : "") + c.name;
                const auto scheme = ExtrusionScheme::create(c.o);
                const Expr f = Expr::argument(V, "f"), e = Expr::argument(D, "a"), x = Expr::argument(XS, "X");
                const auto L = LieDerivative::create(X, V, scheme);
                const auto E1 = M->space(1, Orientation::Straight);
                const Expr g = Expr::argument(E1, "g");
                const auto G = walls ? ComposedOperator::create({(*InteriorProduct::create(XS, E1, scheme))(x, g)}, {x, g},
                                                                "bounded 1-form")
                                     : ComposedOperator::create({(*L)(f)}, {f}, "bounded 0-form");
                for (const Form* d : {static_cast<const Form*>(&wave), &rough}) {
                    if (!walls) {
                        expect_equivalent(G, {d}, 0, what);
                        continue;
                    }
                    Form dd = (*ExteriorDerivative::create(V))(*d);
                    expect_equivalent(G, {&X, &dd}, 0, what);
                    dd.set_exterior_values([](std::span<const Real> y, std::span<Scalar> v) {
                        for (std::size_t q = 0; q < v.size(); ++q) v[q] = std::sin(7 * y[0] + Real(q));
                    }, test::components_kind(*E1));
                    expect_equivalent(G, {&X, &dd}, 0, what + ", exterior values");
                }
                if (c.o.bound != FaceBound::Monotone || walls) continue;
                const auto I = InteriorProduct::create(XS, D, scheme);
                expect_equivalent(ComposedOperator::create({(*I)(x, e)}, {x, e}, "monotone density"), {&X, &a}, 0,
                                  what + ", density");
            }
        }
    }
}

TEST(IR, MappedFluxTransportMatchesTheNodeByNodeEvaluation)
{
    // i_X alpha and L_X f with a flux on periodic mapped grids: the reference densities of a rectilinear grid, moved
    // by the flux over |f^| det J, for forms of every degree and orientation, with and without a bound of a 0-form.
    // A vector field in Cartesian components stays with the kernel.
    namespace mp = test::mapped;
    for (int n = 1; n <= 2; ++n)
        for (const auto map : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
            const mp::Perturbed P{n, Real(0.1)};
            const PetscInt N = n == 1 ? 24 : 10;
            const auto M = mp::analytic_manifold(n, {true, true, true}, [&](auto& o) {
                o.map = P.map();
                o.jacobian = P.jacobian();
            }, {N, N, N}, map, 4);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const Form X = argument_form(XS, 0.4);
            for (FaceBound bound : {FaceBound::None, FaceBound::Monotone, FaceBound::SmoothExtrema})
                for (ExtrusionStencil st : {ExtrusionStencil::Pencil, ExtrusionStencil::Block}) {
                    if (n == 1 && st != ExtrusionStencil::Pencil) continue;
                    ExtrusionOptions o;
                    o.reconstruction = Reconstruction::WENO5;
                    o.stencil = st;
                    o.velocity_order = 4;
                    o.bound = bound;
                    const auto scheme = ExtrusionScheme::create(o);
                    for (const Orientation or_ : orientations) {
                        const std::string what = std::to_string(n) + "D " + test::mapping_name(map) + " " + scheme->name() +
                                                 (or_ == Orientation::Straight ? " straight" : " twisted");
                        const auto V0 = M->space(0, or_);
                        const Form f = argument_form(V0, 0.7);
                        const Expr x = Expr::argument(XS, "X"), e = Expr::argument(V0, "f");
                        const auto L = LieDerivative::create(X, V0, scheme);
                        expect_equivalent(ComposedOperator::create({(*L)(e)}, {e}, "mapped 0-form"), {&f}, 0, what);
                        for (int k = 1; k <= (bound == FaceBound::SmoothExtrema ? 1 : n); ++k) {
                            const auto V = M->space(k, or_);
                            const Form a = argument_form(V, 0.2);
                            const Expr y = Expr::argument(V, "a");
                            const auto I = InteriorProduct::create(XS, V, scheme);
                            expect_equivalent(ComposedOperator::create({(*I)(x, y)}, {x, y}, "mapped"), {&X, &a}, 0,
                                              what + " degree " + std::to_string(k));
                        }
                    }
                }
        }
}
