// Generated kernels of composed operators (src/ir/emit.cpp, src/ir/compile.cpp):
// compiled evaluation against node-by-node evaluation, where the kernels
// come from, and the fallback when they cannot be compiled.
//
// Every distinct program is one compiled translation unit (a few seconds),
// so each test puts many operations in one composed operator. CTest points
// DECLIB_KERNEL_CACHE at the build tree, so later runs load them.
#include <dlfcn.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <tuple>

#include "operator_contract.hpp"
#include "mapped_common.hpp"
#include "recon_spec.hpp"

#include "declib/core/linked_kernels.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/operators/composed_functional.hpp"
#include "declib/operators/boundary_nodes.hpp"
#include "declib/operators/essential.hpp"
#include "declib/operators/flux_limiter.hpp"
#include "declib/operators/skew.hpp"
#include "declib/solvers/linear_solver.hpp"
#include "forms/boundary_space_data.hpp"
#include "ir/compile.hpp"
#include "ir/assemble.hpp"
#include "ir/emit.hpp"
#include "ir/formulas.hpp"
#include "ir/lower.hpp"
#include "operators/own_statements.hpp"
#include "operators/composed_impl.hpp"
#include "ir/kernel_abi.hpp"
#include "ir/kernel_target.hpp"

using namespace declib;

namespace {

constexpr Real tol = 1e-12;

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

std::shared_ptr<const DiscreteManifold> grid(int n, const test::GridKind& g, const GridMapping& m)
{
    PetscInt N = n == 1 ? 12 : n == 2 ? 6 : 4;
    if (!g.periodic && test::is_shifted(g.layout)) N = std::max<PetscInt>(N, stag::shifted_layout_min_cells);
    return test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {g.periodic, g.periodic, g.periodic}, m, 1,
                                   {g.layout, g.layout, g.layout});
}

std::string label(int n, const test::GridKind& g, const GridMapping& m)
{
    return std::to_string(n) + "D, " + test::grid_label(g.periodic, g.layout) + ", " + test::mapping_name(m);
}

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

// A form on the boundary with coefficients in [0.5, 1.5].
Form positive_boundary_form(const SpacePtr& B)
{
    Form x = test::random_form(B);
    VecScale(x.global_vec(), 0.5);
    VecShift(x.global_vec(), 1);
    return x;
}

ComposedPtr compiled(const std::vector<Expr>& outputs, const std::vector<Expr>& args, const std::string& name)
{
    return ComposedOperator::create(outputs, args, name, ComposedOptions{Evaluation::Compiled});
}

ComposedPtr per_node(const std::vector<Expr>& outputs, const std::vector<Expr>& args, const std::string& name)
{
    return ComposedOperator::create(outputs, args, name, ComposedOptions{Evaluation::PerNode});
}

// The number of steps with kernels, from explain() ("kernels: K of S steps, ...").
int kernel_count(const ComposedOperator& G)
{
    const std::string e = G.explain();
    const auto p = e.find("kernels: ");
    return p == std::string::npos ? -1 : std::atoi(e.c_str() + p + 9);
}

// The compiled and node-by-node evaluations of the same graph agree to
// round-off on every output, natural data included, and the compiled one
// ran `kernels` steps as generated kernels.
void expect_same(const ComposedPtr& C, const ComposedPtr& R, const std::vector<const Form*>& x, int kernels,
                 const std::string& what)
{
    ASSERT_EQ(C->evaluation(), Evaluation::Compiled);
    ASSERT_EQ(R->evaluation(), Evaluation::PerNode);
    std::vector<Form> ref, got;
    for (int i = 0; i < C->num_outputs(); ++i) {
        ref.push_back(C->range(i)->zeros());
        got.push_back(C->range(i)->zeros());
        VecSet(got.back().global_vec(), 7); // every value is written
    }
    std::vector<Form*> rp, gp;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        rp.push_back(&ref[i]);
        gp.push_back(&got[i]);
    }
    R->apply(x, rp);
    C->apply(x, gp);
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const Real scale = std::max<Real>(1, test::detail::full_norm(ref[i]));
        EXPECT_FALSE(std::isnan(scale)) << what << ", output " << i << ": the node-by-node value is NaN";
        EXPECT_FALSE(std::isnan(test::detail::full_norm(got[i]))) << what << ", output " << i << ": the compiled value is NaN";
        EXPECT_LE(test::detail::full_norm(test::detail::full_diff(got[i], ref[i])), tol * scale)
            << what << ", output " << i << "\n"
            << C->explain();
    }
    const std::string e = C->explain();
    EXPECT_EQ(kernel_count(*C), kernels) << what << "\n" << e;
    const std::string summary = e.substr(e.find("kernels: "), e.find('\n', e.find("kernels: ")) - e.find("kernels: "));
    EXPECT_EQ(summary.find("node by node"), std::string::npos) << what << ": fell back\n" << e;
}

// The cache directory of this test run: a new directory under the
// temporary directory, the same on every rank.
std::string fresh_cache(const std::string& tag)
{
    int rank = 0;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    long stamp = rank == 0 ? static_cast<long>(::getpid()) : 0;
    MPI_Bcast(&stamp, 1, MPI_LONG, 0, PETSC_COMM_WORLD);
    const auto dir = std::filesystem::temp_directory_path() / ("declib-kernels-" + tag + "-" + std::to_string(stamp));
    MPI_Barrier(PETSC_COMM_WORLD);
    if (rank == 0) std::filesystem::remove_all(dir);
    MPI_Barrier(PETSC_COMM_WORLD);
    return dir.string();
}

// Sets an environment variable for the life of the object.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const std::string& value) : name_(name)
    {
        if (const char* v = std::getenv(name)) old_ = v, had_ = true;
        ::setenv(name, value.c_str(), 1);
    }
    ~ScopedEnv()
    {
        if (had_)
            ::setenv(name_, old_.c_str(), 1);
        else
            ::unsetenv(name_);
    }

private:
    const char* name_;
    std::string old_;
    bool had_ = false;
};

} // namespace

TEST(Kernels, CompiledEvaluationMatchesNodeByNode)
{
    // One program per grid: d and stars of every degree on both complexes
    // (natural data on bounded grids), the Hodge Laplacian with a power,
    // fused chains and value-wise maps.
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : {test::grid_kinds[0], test::grid_kinds[1], test::grid_kinds[3]})
            for (const auto& m : mappings) {
                if (test::is_shifted(g.layout) && n != 2) continue;
                const auto M = grid(n, g, m);
                const std::string what = label(n, g, m);
                std::vector<Expr> outs, args;
                std::vector<Form> forms;
                forms.reserve(2 * static_cast<std::size_t>(n) + 4);
                int steps = 0;
                for (const Orientation o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k < n; ++k) {
                        const auto V = M->space(k, o);
                        const Expr u = Expr::argument(V, "u");
                        args.push_back(u);
                        forms.push_back(argument_form(V, 0.3 + 0.1 * k));
                        const auto d = ExteriorDerivative::create(V);
                        const auto s = HodgeStar::create(d->range());
                        const Expr du = (*d)(u);
                        outs.push_back(du);
                        outs.push_back(0.5 * (*s)(du) - (*s)(du)); // a combination with a scalar coefficient
                        steps += 3;
                        if (k == 0) {
                            const auto s1 = HodgeStar::create(d->range());
                            const auto d1 = ExteriorDerivative::create(s1->range());
                            const auto s0 = HodgeStar::create(d1->range());
                            outs.push_back((*s0)((*d1)((*s1)(du))) + pointwise::pow(u, 3));
                        }
                    }
                // Pointwise and value-wise operations on the top degree.
                const auto Vn = M->space(n, Orientation::Straight);
                const Expr a = Expr::argument(Vn, "a"), b = Expr::argument(Vn, "b");
                args.push_back(a);
                args.push_back(b);
                forms.push_back(positive_form(Vn));
                forms.push_back(positive_form(Vn));
                outs.push_back(pointwise::exp(a) * b + 3.0 * a - 1.0);
                outs.push_back(pointwise::atan2(a, b) + pointwise::min(a, b) * pointwise::log(b));
                outs.push_back(valuewise::multiply(valuewise::tanh(a), b) + 0.25 * valuewise::pow(b, -1.5));
                std::vector<const Form*> x;
                for (const auto& f : forms) x.push_back(&f);
                const auto C = compiled(outs, args, "kernels");
                const auto R = per_node(outs, args, "kernels");
                // Every step gets a kernel: no opaque nodes in this graph.
                const std::string e = C->explain();
                const int k = kernel_count(*C);
                EXPECT_GT(k, steps / 2) << what << "\n" << e;
                expect_same(C, R, x, k, what);
                // A second evaluation with other values (no stale state).
                for (auto& f : forms) VecScale(f.global_vec(), 0.75);
                expect_same(C, R, x, k, what + ", second evaluation");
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

TEST(Kernels, VectorValuedFormsOpaqueNodesAndParameters)
{
    for (int n = 1; n <= 3; ++n) {
        const auto& g = test::grid_kinds[1];
        const auto M = grid(n, g, GridMapping::straight_on_primal());
        const std::string what = label(n, g, GridMapping::straight_on_primal());
        // Covariant derivatives of a vector-valued form.
        const auto W = M->space(0, Orientation::Straight, Bundle::trivial(2));
        const auto dW = CovariantExteriorDerivative::create(W);
        const auto sW = HodgeStar::create(dW->range());
        const Expr w = Expr::argument(W, "w");
        // An opaque node between lowered ones (a cup product among them), a
        // parameter, and an argument as an output.
        const auto V0 = M->space(0, Orientation::Straight);
        const auto V1 = M->space(1, Orientation::Straight);
        const auto d0 = ExteriorDerivative::create(V0);
        const auto wedge = Wedge::create(V0, V1, CupProduct::create());
        Form c = test::random_form(V1);
        const Expr f = Expr::argument(V0, "f"), q = Expr::parameter(c, "c");
        const auto opaque = std::make_shared<const NoLowering>(identity(V1));
        const std::vector<Expr> outs{(*sW)((*dW)(w)), (*opaque)((*wedge)(f, (*d0)(f))) + 2.0 * (*d0)(f)-q, f};
        const auto C = compiled(outs, {w, f}, "mixed");
        const auto R = per_node(outs, {w, f}, "mixed");
        const Form xw = argument_form(W, 0.4), xf = argument_form(V0, 0.6);
        const std::string e = C->explain();
        EXPECT_NE(e.find("node by node (opaque)"), std::string::npos) << what << "\n" << e;
        const int k = kernel_count(*C);
        EXPECT_GE(k, 3) << what << "\n" << e;
        expect_same(C, R, {&xw, &xf}, k, what);
        // The parameter's new values reach the kernels.
        VecScale(c.global_vec(), -3);
        expect_same(C, R, {&xw, &xf}, k, what + ", changed parameter");
    }
}

TEST(Kernels, ProvenanceFallbackAndOption)
{
    const auto M = test::make_manifold(2, 6, false);
    const auto V0 = M->space(0, Orientation::Straight);
    const auto d0 = ExteriorDerivative::create(V0);
    const auto s1 = HodgeStar::create(d0->range());
    const Expr u = Expr::argument(V0, "u");
    const Form x = argument_form(V0, 0.2);
    const std::vector<Expr> outs{(*s1)((*d0)(u)) + 0.125 * (*s1)((*d0)(u))};

    // Compiled is the default (the test runs set -declib_kernels pernode: cleared here and restored).
    char held[32] = {0};
    PetscBool was_set = PETSC_FALSE;
    PetscOptionsGetString(nullptr, nullptr, "-declib_kernels", held, sizeof held, &was_set);
    PetscOptionsClearValue(nullptr, "-declib_kernels");
    EXPECT_EQ(ComposedOperator::create(outs, {u}, "default")->evaluation(), Evaluation::Compiled);

    // -declib_kernels pernode changes the default, and explain() then prints the program only.
    PetscOptionsSetValue(nullptr, "-declib_kernels", "pernode");
    const auto P = ComposedOperator::create(outs, {u}, "option");
    PetscOptionsClearValue(nullptr, "-declib_kernels");
    if (was_set) PetscOptionsSetValue(nullptr, "-declib_kernels", held);
    EXPECT_EQ(P->evaluation(), Evaluation::PerNode);
    EXPECT_NE(P->explain().find("evaluation: node by node"), std::string::npos);
    EXPECT_EQ(P->explain().find("kernels:"), std::string::npos);

    {
        // In an empty cache the kernels are compiled; the next operator with
        // the same program loads them from the process.
        const std::string dir = fresh_cache("provenance");
        ScopedEnv cache("DECLIB_KERNEL_CACHE", dir);
        // A flag of its own gives the program a key that no earlier run loaded.
        ScopedEnv flags("DECLIB_KERNEL_FLAGS",
                        ir::kernel_build().flags + " -DDECLIB_TEST_STAMP=" + dir.substr(dir.rfind('-') + 1));
        const auto A = compiled(outs, {u}, "first");
        (void)(*A)(x);
        const std::string ea = A->explain();
        EXPECT_NE(ea.find(", compiled in "), std::string::npos) << ea;
        EXPECT_NE(ea.find(dir), std::string::npos) << ea;
        const auto B = compiled(outs, {u}, "second");
        const std::string eb = B->explain();
        EXPECT_NE(eb.find(", loaded ("), std::string::npos) << eb;
        expect_same(B, P, {&x}, kernel_count(*B), "loaded kernels");
        int rank = 0;
        MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
        MPI_Barrier(PETSC_COMM_WORLD);
        if (rank == 0) std::filesystem::remove_all(dir);
    }
    {
        // A compiler that fails: every rank falls back to node-by-node
        // evaluation, says why, and the results do not change.
        const std::string dir = fresh_cache("fallback");
        ScopedEnv cache("DECLIB_KERNEL_CACHE", dir);
        ScopedEnv cxx("DECLIB_KERNEL_CXX", "false");
        const auto F = compiled(outs, {u}, "fallback");
        const Form yf = (*F)(x), yp = (*P)(x);
        EXPECT_LE(test::diff_max(yf, yp), 0);
        const std::string e = F->explain();
        EXPECT_EQ(kernel_count(*F), 0) << e;
        EXPECT_NE(e.find("node by node (compilation failed"), std::string::npos) << e;
        int rank = 0;
        MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
        MPI_Barrier(PETSC_COMM_WORLD);
        if (rank == 0) std::filesystem::remove_all(dir);
    }
}

TEST(Kernels, OperatorsRunTheirOwnStatements)
{
    // apply(), apply_transpose() and assemble() of an operator defined by its
    // statements: the generated kernels, the host evaluator (what runs where
    // kernels cannot be built) and the matrix give the same values.
    for (const bool periodic : {true, false}) {
        const auto M = test::make_manifold(2, 6, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 2);
        HodgeOptions high;
        high.order = 4;
        const std::vector<OpPtr> ops{ExteriorDerivative::create(M->space(0, Orientation::Straight)),
                                     ExteriorDerivative::create(M->space(1, Orientation::Twisted)),
                                     CovariantExteriorDerivative::create(
                                         M->space(0, Orientation::Straight, Bundle::trivial(2))),
                                     HodgeStar::create(M->space(1, Orientation::Straight)),
                                     HodgeStar::create(M->space(1, Orientation::Straight), high)};
        for (const OpPtr& A : ops) {
            const std::string what = A->name() + (periodic ? " periodic" : " bounded");
            const Form x = argument_form(A->domain(), 0.3), w = argument_form(A->range(), 0.7);
            Form y = A->range()->zeros(), z = A->domain()->zeros();
            detail::OwnStatements own;
            EXPECT_FALSE(own.compiled(false));
            own.run(*A, false, x, y);
            own.run(*A, true, w, z);
            EXPECT_TRUE(own.compiled(false) && own.compiled(true)) << what;
            EXPECT_LE(test::diff_max((*A)(x), y), 0) << what;

            const std::string dir = fresh_cache("own");
            {
                ScopedEnv cache("DECLIB_KERNEL_CACHE", dir);
                ScopedEnv cxx("DECLIB_KERNEL_CXX", "false");
                detail::OwnStatements host;
                Form yh = A->range()->zeros(), zh = A->domain()->zeros();
                host.run(*A, false, x, yh);
                host.run(*A, true, w, zh);
                EXPECT_FALSE(host.compiled(false) || host.compiled(true)) << what;
                EXPECT_LE(test::diff_max(y, yh), 1e-13 * y.norm_max()) << what;
                EXPECT_LE(test::diff_max(z, zh), 1e-13 * z.norm_max()) << what << ", transpose";
                EXPECT_EQ(z.has_boundary_values(), zh.has_boundary_values()) << what;
            }
            int rank = 0;
            MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
            MPI_Barrier(PETSC_COMM_WORLD);
            if (rank == 0) std::filesystem::remove_all(dir);

            Mat B = A->assemble(MATAIJ);
            Form yb = A->range()->zeros(), zb = A->domain()->zeros();
            Form x0 = x.copy();
            x0.clear_data(); // natural data are not columns of the matrix
            MatMult(B, x0.global_vec(), yb.global_vec());
            MatMultTranspose(B, w.global_vec(), zb.global_vec());
            EXPECT_LE(test::diff_max((*A)(x0), yb), 1e-13 * y.norm_max()) << what << ", matrix";
            EXPECT_LE(test::diff_max(z, zb), 1e-13 * z.norm_max()) << what << ", transposed matrix";
            MatDestroy(&B);
        }
    }
    // An operator without statements says so.
    const auto M = test::make_manifold(2, 6, true);
    HodgeOptions galerkin;
    galerkin.scheme = HodgeScheme::Galerkin;
    const auto G = inverse(HodgeStar::create(M->space(1, Orientation::Straight), galerkin));
    detail::OwnStatements none;
    Form a = G->domain()->zeros(), b = G->range()->zeros();
    EXPECT_THROW(none.run(*G, false, a, b), Error);
}

TEST(Kernels, ProductsRunTheirOwnStatements)
{
    // As OperatorsRunTheirOwnStatements, for operators of two arguments: the
    // product, its transposes and its matrices, with natural data on dual
    // forms at walls. The adjoint cup also writes natural data, whose
    // transposes read the covector on the cells beyond the walls.
    for (const bool periodic : {true, false}) {
        const auto M = test::make_manifold(2, 6, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 2);
        const auto s = [&](int k) { return M->space(k, Orientation::Straight); };
        const auto t = [&](int k) { return M->space(k, Orientation::Twisted); };
        const std::vector<BilinearPtr> ops{
            Wedge::create(s(0), s(1), CupProduct::create()), Wedge::create(s(0), t(1), AdjointCup::create()),
            Wedge::create(s(1), t(0), AdjointCup::create()), Wedge::create(t(0), t(1), WhitneyCup::create())};
        for (const BilinearPtr& B : ops) {
            const std::string what = B->name() + (periodic ? " periodic" : " bounded");
            const Form a = argument_form(B->left(), 0.3), b = argument_form(B->right(), 0.5);
            using Part = detail::OwnStatements::Part;
            const auto node = [&] { return detail::own_node(*B); };
            // The covector as BilinearOperator::apply_statements_transpose() hands it to the statements.
            Form w = argument_form(B->range(), 0.7);
            if (B->writes_data())
                w = detail::written_data_form(w);
            else
                w.clear_data();
            const auto run = [&](detail::OwnStatements& own, bool compiled) {
                std::vector<Form> out;
                out.push_back(B->range()->zeros());
                own.run(node, Part::Value, 0, Linearization::Exact, {&a, &b}, out[0]);
                EXPECT_EQ(own.compiled(Part::Value), compiled) << what;
                for (int slot = 0; slot < 2; ++slot) {
                    out.push_back((slot ? B->right() : B->left())->zeros());
                    own.run(node, Part::Adjoint, slot, Linearization::Exact, {&a, &b, &w}, out.back());
                    EXPECT_EQ(own.compiled(Part::Adjoint, slot), compiled) << what;
                }
                return out;
            };
            detail::OwnStatements own;
            const auto x = run(own, true);
            EXPECT_LE(test::detail::full_norm(test::detail::full_diff((*B)(a, b), x[0])), 0) << what;

            const std::string dir = fresh_cache("own_products");
            {
                ScopedEnv cache("DECLIB_KERNEL_CACHE", dir);
                ScopedEnv cxx("DECLIB_KERNEL_CXX", "false");
                detail::OwnStatements host;
                const auto y = run(host, false);
                for (std::size_t q = 0; q < x.size(); ++q)
                    EXPECT_LE(test::detail::full_norm(test::detail::full_diff(x[q], y[q])), 1e-13 * test::detail::full_norm(x[q]))
                        << what << ", output " << q;
            }
            int rank = 0;
            MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
            MPI_Barrier(PETSC_COMM_WORLD);
            if (rank == 0) std::filesystem::remove_all(dir);

            for (int slot = 0; slot < 2; ++slot) {
                const OpPtr A = slot ? B->fix_left(a) : B->fix_right(b);
                test::check_linear_contract(A, what);
                Mat m = A->assemble(MATAIJ);
                Form x0 = (slot ? b : a).copy(), y = B->range()->zeros();
                x0.clear_data(); // natural data are not columns of the matrix
                MatMult(m, x0.global_vec(), y.global_vec());
                EXPECT_LE(test::diff_max((*A)(x0), y), 1e-13 * (1 + y.norm_max())) << what << ", matrix " << slot;
                MatDestroy(&m);
            }
        }
    }
}

TEST(Kernels, TriskOperatorsRunTheirOwnStatements)
{
    // The bilinear TRiSK operators and the kinetic energy, which are graphs
    // of their statements: values and the contract of the fixed-argument
    // operators and Jacobians, with the matrices they assemble; and the PV
    // flux with centered edge values against its formula from the matrices
    // of |d| and W: Q(q) F = (qe W F + W (qe F)) / 2, qe the mean of q at the
    // ends of each edge.
    for (const bool periodic : {true, false})
        for (const auto& m : mappings) {
            const auto M = test::make_box_manifold(2, {6, 8, 1}, {1.0, 0.7, 1}, {periodic, periodic, true}, m, 3);
            const std::string what = std::string(periodic ? "periodic" : "box") + ", " + test::mapping_name(m);
            const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
            const auto T0 = M->space(0, Orientation::Twisted), T2 = M->space(2, Orientation::Twisted);
            const Form u = argument_form(S1, 0.1), F = argument_form(T1, 0.2), q = argument_form(T0, 0.3);
            const Form h = positive_form(T2);
            HodgeOptions galerkin;
            galerkin.scheme = HodgeScheme::Galerkin;
            const auto check = [&](const OpPtr& A, const std::string& name) {
                test::check_linear_contract(A, what + ", " + name);
                Form x = argument_form(A->domain(), 0.9);
                x.clear_data(); // natural data are not columns of the matrix
                Mat B = A->assemble(MATAIJ);
                Form y = A->range()->zeros(), y0 = A->range()->zeros();
                MatMult(B, x.global_vec(), y.global_vec());
                Form z = A->domain()->zeros();
                A->apply(z, y0); // the lift of the data that the operator holds
                y.axpy(1, y0);
                EXPECT_LE(test::diff_max((*A)(x), y), 1e-12 * (1 + y.norm_max())) << what << ", " << name << ", matrix";
                MatDestroy(&B);
            };
            for (const PhiScheme scheme : {PhiScheme::Metric, PhiScheme::Hollingsworth}) {
                const std::string n = scheme == PhiScheme::Metric ? "metric" : "hollingsworth";
                const auto K = KineticEnergy::create(S1, scheme);
                const auto MF = MassFlux::create(S1, scheme);
                check(K->jacobian(u), "K " + n);
                check(MF->fix_left(h), "mass flux of the velocity " + n);
                check(MF->fix_right(u), "mass flux of the depth " + n);
            }
            const auto Phi = TriskPhi::create(S1, PhiScheme::Metric);
            check(Phi->fix_left(u), "Phi(u, .)");
            check(Phi->fix_right(F), "Phi(., F)");
            // The energy of a Galerkin star, whose transpose the mass flux
            // needs (on the other mapping this star is a solve).
            if (m == GridMapping::straight_on_primal()) {
                const auto MG = MassFlux::create(S1, PhiScheme::Metric, HodgeStar::create(S1, galerkin));
                check(MG->fix_left(h), "mass flux with the Galerkin star");
            }
            for (const bool weno : {false, true}) {
                TriskQOptions o;
                o.edge = weno ? QEdgeReconstruction::Weno : QEdgeReconstruction::Centered;
                if (weno) o.velocity = &u;
                const auto Q = TriskQ::create(T1, o);
                const std::string n = weno ? "Q with WENO" : "Q";
                check(Q->fix_left(q), n + "(q, .)");
                check(Q->exact_jacobian_left(q, F), n + ", exact Jacobian in q");
                check(Q->linearization(q, F), n + ", linearization in q");
            }
            if (!periodic) continue;
            Mat W = TriskW::create(T1, TriskWeights::Metric)->assemble(MATAIJ);
            Mat D = ExteriorDerivative::create(T0)->assemble(MATAIJ);
            MatScale(D, 0.5);
            Vec one, qe, a, b, x;
            MatCreateVecs(D, &one, &qe);
            VecSet(one, 1);
            // |d| q / 2 by the entries' absolute values.
            PetscInt lo, hi;
            MatGetOwnershipRange(D, &lo, &hi);
            Mat E;
            MatDuplicate(D, MAT_DO_NOT_COPY_VALUES, &E);
            for (PetscInt i = lo; i < hi; ++i) {
                PetscInt n;
                const PetscInt* c;
                const PetscScalar* v;
                MatGetRow(D, i, &n, &c, &v);
                for (PetscInt k = 0; k < n; ++k) MatSetValue(E, i, c[k], std::abs(v[k]), INSERT_VALUES);
                MatRestoreRow(D, i, &n, &c, &v);
            }
            MatAssemblyBegin(E, MAT_FINAL_ASSEMBLY);
            MatAssemblyEnd(E, MAT_FINAL_ASSEMBLY);
            MatMult(E, q.global_vec(), qe);
            MatCreateVecs(W, &x, &a);
            VecDuplicate(a, &b);
            // An edge has the same number as a straight and as a twisted 1-cell.
            VecPointwiseMult(x, qe, F.global_vec());
            MatMult(W, x, a);
            MatMult(W, F.global_vec(), b);
            VecPointwiseMult(b, qe, b);
            VecAXPY(a, 1, b);
            Form y = S1->zeros();
            VecAXPY(y.global_vec(), 0.5, a);
            const Form z = (*TriskQ::create(T1))(q, F);
            EXPECT_LE(test::diff_max(y, z), 1e-13 * (1 + z.norm_max())) << what << ", formula of Q";
            for (Vec* v : {&one, &qe, &a, &b, &x}) VecDestroy(v);
            for (Mat* v : {&W, &D, &E}) MatDestroy(v);
        }
}

TEST(Kernels, CollectedKernelsAreFoundLinked)
{
    // An operator writes the source of its kernels for linking ahead of
    // time; once those kernels are registered (as the static initializers
    // of a linked source do), a new operator with the same program uses
    // them without compiling, and a registration with another interface
    // version is ignored. tests/package/kernels links real collected
    // sources into a separate program.
    const auto M = test::make_manifold(2, 6, false);
    const auto V0 = M->space(0, Orientation::Straight);
    const auto d0 = ExteriorDerivative::create(V0);
    const auto s1 = HodgeStar::create(d0->range());
    const Expr u = Expr::argument(V0, "u");
    const Form x = argument_form(V0, 0.3);
    const std::vector<Expr> outs{(*s1)((*d0)(u)) - 0.25 * (*s1)((*d0)(u)), pointwise::exp(u) * u};
    const auto P = per_node(outs, {u}, "reference");
    int rank = 0;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);

    const std::string cdir = fresh_cache("collect");
    std::string source, object;
    {
        ScopedEnv collect("DECLIB_KERNEL_COLLECT", cdir);
        const auto A = compiled(outs, {u}, "collecting");
        expect_same(A, P, {&x}, kernel_count(*A), "collecting");
        const std::string e = A->explain();
        const auto c = e.find("collected: ");
        ASSERT_NE(c, std::string::npos) << e;
        source = e.substr(c + 11, e.find('\n', c) - c - 11);
        const auto k = e.find("kernels: ");
        const std::string summary = e.substr(k, e.find('\n', k) - k);
        object = summary.substr(summary.find('(') + 1, summary.rfind(')') - summary.find('(') - 1);
    }
    MPI_Barrier(PETSC_COMM_WORLD);
    ASSERT_EQ(source.rfind(cdir, 0), 0u) << source;
    ASSERT_TRUE(std::filesystem::exists(source)) << source;
    std::ifstream in(source);
    std::stringstream text;
    text << in.rdbuf();
    const std::string key = std::filesystem::path(source).stem().string();
    EXPECT_EQ(key.rfind("declib_linked_", 0), 0u) << key;
    EXPECT_NE(text.str().find("declib::register_linked_kernels(\"" + key + "\""), std::string::npos) << text.str();

    // The kernels the collected source registers, taken from the shared
    // object the first operator loaded (the same code, compiled at run time).
    void* h = ::dlopen(object.c_str(), RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(h, nullptr) << object;
    std::vector<std::string> names;
    for (std::string line; std::getline(text, line);)
        if (const auto q = line.find("{\""); q != std::string::npos && line.find(", &declib_") != std::string::npos)
            names.push_back(line.substr(q + 2, line.find('"', q + 2) - q - 2));
    ASSERT_FALSE(names.empty()) << text.str();
    std::vector<LinkedKernel> table;
    for (const auto& n : names) {
        auto f = reinterpret_cast<ir::DeclibStep>(::dlsym(h, (n + "_entry").c_str()));
        ASSERT_NE(f, nullptr) << n;
        table.push_back({n.c_str(), f});
    }

    // No compiler and an empty cache from here on.
    const std::string dir = fresh_cache("linked");
    ScopedEnv cache("DECLIB_KERNEL_CACHE", dir);
    ScopedEnv cxx("DECLIB_KERNEL_CXX", "false");
    EXPECT_TRUE(
        register_linked_kernels(key.c_str(), ir::kernel_abi_version + 1, table.data(), static_cast<int>(table.size())));
    const auto S = compiled(outs, {u}, "stale");
    EXPECT_EQ(kernel_count(*S), 0) << S->explain();
    EXPECT_NE(S->explain().find("compilation failed"), std::string::npos) << S->explain();

    EXPECT_TRUE(
        register_linked_kernels(key.c_str(), ir::kernel_abi_version, table.data(), static_cast<int>(table.size())));
    const auto L = compiled(outs, {u}, "linked");
    expect_same(L, P, {&x}, kernel_count(*L), "linked kernels");
    const std::string e = L->explain();
    EXPECT_NE(e.find(", linked (" + key + ")"), std::string::npos) << e;
    MPI_Barrier(PETSC_COMM_WORLD);
    if (rank == 0) {
        std::filesystem::remove_all(dir);
        std::filesystem::remove_all(cdir);
    }
}

namespace {

// The number of group kernels, from explain() ("groups: K"); 0 without groups.
int group_count(const ComposedOperator& G)
{
    const std::string e = G.explain();
    const auto p = e.find("groups: ");
    return p == std::string::npos ? 0 : std::atoi(e.c_str() + p + 8);
}

} // namespace

TEST(Kernels, GroupsInlineAcrossWallsAndSplitWhenTheHaloRunsOut)
{
    // L u = star d star d u reads u within one cell; L(L u) within two. With
    // two ghost layers the whole graph is one kernel; with one the second L
    // starts a new group and the first one's value is written and exchanged.
    for (int n = 1; n <= 3; ++n)
        for (const bool periodic : {true, false})
            for (const int width : {1, 2})
                for (const Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                    const PetscInt N = n == 1 ? 12 : n == 2 ? 6 : 4;
                    const auto M =
                        test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {periodic, periodic, periodic},
                                                GridMapping::straight_on_primal(), width);
                    const std::string what = std::to_string(n) + "D, " + (periodic ? "periodic" : "bounded") +
                                             ", width " + std::to_string(width) +
                                             (o == Orientation::Straight ? ", straight" : ", twisted");
                    const auto V = M->space(0, o);
                    const auto d0 = ExteriorDerivative::create(V);
                    const auto s1 = HodgeStar::create(d0->range());
                    const auto d1 = ExteriorDerivative::create(s1->range());
                    const auto s0 = inverse(HodgeStar::create(V));
                    const Expr u = Expr::argument(V, "u");
                    auto L = [&](const Expr& x) { return (*s0)((*d1)((*s1)((*d0)(x)))); };
                    const Expr Lu = L(u);
                    // L u is an output too: written, and inlined into L(L u)
                    // (Schedule::Inline on L u and the second L's
                    // intermediates: the cost model alone would materialize them).
                    const Expr a1 = (*d0)(Lu), a2 = (*s1)(a1), a3 = (*d1)(a2);
                    const std::vector<Expr> outs{(*s0)(a3) + pointwise::pow(u, 3), Lu};
                    ComposedOptions inl{Evaluation::Compiled};
                    for (const Expr& z : {Lu, a1, a2, a3}) inl.schedule.emplace_back(z, Schedule::Inline);
                    const auto C = ComposedOperator::create(outs, {u}, "twice", inl);
                    const auto R = per_node(outs, {u}, "twice");
                    const Form x = argument_form(V, 0.5);
                    expect_same(C, R, {&x}, kernel_count(*C), what);
                    const std::string e = C->explain();
                    EXPECT_EQ(group_count(*C), width == 1 ? 2 : 1) << what << "\n" << e;
                    if (width == 1)
                        EXPECT_NE(e.find("starts a new group: reading a0 needs 2 ghost layers"), std::string::npos)
                            << what << "\n"
                            << e;
                    // The evaluations behind the Jacobian keep every value (node kernels).
                    if (n == 2) {
                        const Form v = test::random_form(V);
                        const auto Cs = compiled({outs[0]}, {u}, "jacobian");
                        const auto Rs = per_node({outs[0]}, {u}, "jacobian");
                        Form jc = V->zeros(), jr = V->zeros();
                        Cs->apply_jacobian(x, v, jc);
                        Rs->apply_jacobian(x, v, jr);
                        EXPECT_LE(test::detail::full_norm(test::detail::full_diff(jc, jr)),
                                  tol * std::max<Real>(1, test::detail::full_norm(jr)))
                            << what << ", Jacobian";
                    }
                }
}

TEST(Kernels, ScheduleInlinesOrMaterializesByCostOrOverride)
{
    // The cost model (section G.2): a cheap linear value read at a few
    // offsets is inlined (star d u inside the Laplacian), an expensive one
    // (exp(u) read by d at every neighbour) is buffered (host backends) or
    // materialized, and ComposedOptions::schedule overrides either way.
    // Every schedule agrees with the node-by-node evaluation.
    for (int n = 1; n <= 3; ++n)
        for (const bool periodic : {true, false}) {
            const PetscInt N = n == 1 ? 12 : n == 2 ? 6 : 4;
            const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {periodic, periodic, periodic},
                                                   GridMapping::straight_on_primal(), 2);
            const std::string what = std::to_string(n) + "D, " + (periodic ? "periodic" : "bounded");
            const auto V = M->space(0, Orientation::Straight);
            const auto d0 = ExteriorDerivative::create(V);
            const auto s1 = HodgeStar::create(d0->range());
            const auto d1 = ExteriorDerivative::create(s1->range());
            const auto s0 = inverse(HodgeStar::create(V));
            const Expr u = Expr::argument(V, "u");
            const Expr du = (*d0)(u);
            const Expr e = pointwise::exp(u);
            const Expr Lu = (*s0)((*d1)((*s1)(du)));
            const Expr de = (*d0)(e), sde = (*s1)(de), dsde = (*d1)(sde);
            const Expr Le = (*s0)(dsde);
            const Form x = positive_form(V);
            auto with = [&](const Expr& out, std::vector<std::pair<Expr, Schedule>> sch) {
                ComposedOptions o{Evaluation::Compiled};
                o.schedule = std::move(sch);
                return ComposedOperator::create(out, {u}, "schedule", o);
            };
            // Linear: one kernel; materializing d u splits it.
            {
                const auto C = with(Lu, {});
                expect_same(C, per_node({Lu}, {u}, "schedule"), {&x}, kernel_count(*C), what + ", Laplacian");
                EXPECT_EQ(group_count(*C), 1) << what << "\n" << C->explain();
                EXPECT_NE(C->explain().find("inlined t"), std::string::npos) << what << "\n" << C->explain();
                const auto Cm = with(Lu, {{du, Schedule::Materialize}});
                expect_same(Cm, per_node({Lu}, {u}, "schedule"), {&x}, kernel_count(*Cm), what + ", d u materialized");
                const std::string em = Cm->explain();
                EXPECT_GE(group_count(*Cm), 2) << what << "\n" << em;
                EXPECT_NE(em.find("materialized by ComposedOptions::schedule"), std::string::npos) << what << "\n" << em;
            }
            // exp(u) read at 2n points: buffered by the cost model on host
            // backends, materialized on device backends; inlined on request
            // (with the values that hold it inlined, which the cost model
            // would materialize or buffer next).
            {
                constexpr bool host = ir::host_kernels;
                const auto C = with(Le, {});
                const std::string ec = C->explain();
                expect_same(C, per_node({Le}, {u}, "schedule"), {&x}, kernel_count(*C), what + ", exp");
                if (host) {
                    EXPECT_EQ(group_count(*C), 1) << what << "\n" << ec;
                    EXPECT_NE(ec.find("buffered t"), std::string::npos) << what << "\n" << ec;
                } else {
                    EXPECT_GE(group_count(*C), 2) << what << "\n" << ec;
                    EXPECT_NE(ec.find("costs more than materializing"), std::string::npos) << what << "\n" << ec;
                }
                const auto Cm = with(Le, {{e, Schedule::Materialize}});
                expect_same(Cm, per_node({Le}, {u}, "schedule"), {&x}, kernel_count(*Cm), what + ", exp materialized");
                EXPECT_GE(group_count(*Cm), 2) << what << "\n" << Cm->explain();
                const auto Ci = with(Le, {{e, Schedule::Inline}, {de, Schedule::Inline}, {sde, Schedule::Inline},
                                          {dsde, Schedule::Inline}});
                expect_same(Ci, per_node({Le}, {u}, "schedule"), {&x}, kernel_count(*Ci), what + ", exp inlined");
                const std::string ei = Ci->explain();
                EXPECT_EQ(ei.find("costs more than materializing"), std::string::npos) << what << "\n" << ei;
                EXPECT_EQ(group_count(*Ci), 1) << what << "\n" << ei;
            }
        }
    // An expression that is not in the graph.
    const auto M = test::make_box_manifold(2, {6, 6, 6}, {1.0, 0.7, 1.3}, {true, true, true},
                                           GridMapping::straight_on_primal(), 1);
    const auto V = M->space(0, Orientation::Straight);
    const Expr u = Expr::argument(V, "u"), v = Expr::argument(V, "v");
    ComposedOptions o{Evaluation::Compiled};
    o.schedule.emplace_back(pointwise::exp(v), Schedule::Inline);
    EXPECT_THROW(ComposedOperator::create(2.0 * u, {u}, "schedule", o), TypeError);
}

TEST(Kernels, GroupsRunPastOpaqueNodesThatReadNoneOfTheirValues)
{
    // An opaque node between the steps of a group that reads none of the
    // group's values runs before the group's kernel: the group goes on past
    // it, and the step after it still inlines the values before it. A node
    // that reads one of them ends the group.
    for (int n = 1; n <= 3; ++n) {
        const auto& g = test::grid_kinds[1];
        const auto M = grid(n, g, GridMapping::straight_on_primal());
        const std::string what = label(n, g, GridMapping::straight_on_primal());
        const auto V = M->space(0, Orientation::Straight);
        const auto d0 = ExteriorDerivative::create(V);
        const auto s1 = HodgeStar::create(d0->range());
        const auto d1 = ExteriorDerivative::create(s1->range());
        const auto s0 = inverse(HodgeStar::create(V));
        const auto opaque = std::make_shared<const NoLowering>(identity(V));
        const Expr u = Expr::argument(V, "u"), w = Expr::argument(V, "w");
        const Expr Lu = (*s0)((*d1)((*s1)((*d0)(u))));
        const Form x = argument_form(V, 0.3), y = argument_form(V, 0.7);
        // The opaque node reads w only: one group around it.
        {
            const Expr out = Lu + 2.0 * (*opaque)(w);
            const auto C = compiled({out}, {u, w}, "past");
            expect_same(C, per_node({out}, {u, w}, "past"), {&x, &y}, kernel_count(*C), what + ", past");
            const std::string e = C->explain();
            EXPECT_EQ(group_count(*C), 1) << what << "\n" << e;
            EXPECT_NE(e.find("reading none of its values"), std::string::npos) << what << "\n" << e;
        }
        // It reads L u: the group ends before it.
        {
            const Expr out = Lu + 2.0 * (*opaque)(Lu);
            const auto C = compiled({out}, {u}, "reads");
            expect_same(C, per_node({out}, {u}, "reads"), {&x}, kernel_count(*C), what + ", reads");
            const std::string e = C->explain();
            EXPECT_EQ(group_count(*C), 2) << what << "\n" << e;
            EXPECT_EQ(e.find("reading none of its values"), std::string::npos) << what << "\n" << e;
        }
    }
}

TEST(Kernels, NodeKernelsCompileWhenALinearizationNeedsThem)
{
    // Evaluation compiles the group kernels only; the per-node kernels,
    // which the evaluations that keep every node's value run (the sweeps
    // of Jacobian products with the approximate rule, here), compile the
    // first time one needs them.
    const auto M = test::make_box_manifold(2, {6, 6, 6}, {1.0, 0.7, 1.3}, {true, true, true},
                                           GridMapping::straight_on_primal(), 1);
    const auto V = M->space(0, Orientation::Straight);
    const auto d0 = ExteriorDerivative::create(V);
    const auto s1 = HodgeStar::create(d0->range());
    const auto d1 = ExteriorDerivative::create(s1->range());
    const auto s0 = inverse(HodgeStar::create(V));
    const Expr u = Expr::argument(V, "u");
    const Expr out = (*s0)((*d1)((*s1)((*d0)(u)))) + pointwise::pow(u, 3);
    const auto C = compiled({out}, {u}, "lazy");
    const auto R = per_node({out}, {u}, "lazy");
    const Form x = argument_form(V, 0.4);
    expect_same(C, R, {&x}, kernel_count(*C), "evaluation");
    EXPECT_NE(C->explain().find("node kernels: compiled when an evaluation that keeps every node's value needs them"),
              std::string::npos)
        << C->explain();
    const Form v = test::random_form(V);
    Form jc = V->zeros(), jr = V->zeros();
    C->apply_jacobian(x, v, jc, Linearization::Approximate);
    R->apply_jacobian(x, v, jr, Linearization::Approximate);
    EXPECT_LE(test::detail::full_norm(test::detail::full_diff(jc, jr)), tol * std::max<Real>(1, test::detail::full_norm(jr)));
    const std::string e = C->explain();
    EXPECT_EQ(e.find("node kernels: compiled when"), std::string::npos) << e;
    EXPECT_EQ(e.find("node kernels: fallback"), std::string::npos) << e;
    EXPECT_NE(e.find("node kernels: "), std::string::npos) << e;
}

TEST(Kernels, BuffersMatchTheNodeByNodeEvaluation)
{
    // Rolling buffers (section G.2, choice 3; host backends): d of a
    // reconstructed flux (read at two faces per axis), exp(u) inside the
    // Laplacian (read at every neighbour), and a buffered value read by
    // another (star d exp(u), which reads exp(u) through d), with
    // Schedule::Buffer and with the cost model, on periodic boxes and boxes
    // with walls (a buffered value is zero beyond a wall, as an inlined one),
    // against the node-by-node evaluation. On device backends the buffered
    // values are inlined.
    constexpr bool host = ir::host_kernels;
    for (int n = 1; n <= 3; ++n)
        for (const bool periodic : {true, false}) {
            // Three ghost layers (the flux's reach plus d's), at least three cells per rank on 4 ranks.
            const PetscInt N = n == 1 ? 16 : n == 2 ? 8 : 6;
            const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {periodic, periodic, periodic},
                                                   GridMapping::twisted_on_primal(), 3);
            const std::string what = std::to_string(n) + "D, " + (periodic ? "periodic" : "walls");
            auto with = [&](const Expr& out, const std::vector<Expr>& args,
                            std::vector<std::pair<Expr, Schedule>> sch) {
                ComposedOptions o{Evaluation::Compiled};
                o.schedule = std::move(sch);
                return ComposedOperator::create(out, args, "buffers", o);
            };
            auto check = [&](const ComposedPtr& C, const ComposedPtr& R, const std::vector<const Form*>& x,
                             const std::string& w, bool buffered) {
                expect_same(C, R, x, kernel_count(*C), w);
                const std::string e = C->explain();
                if (host && buffered) EXPECT_NE(e.find("    buffers "), std::string::npos) << w << "\n" << e;
                if (!host) EXPECT_EQ(e.find("    buffers "), std::string::npos) << w << "\n" << e;
            };
            // d of the WENO3-Z flux.
            {
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const auto V = M->space(n, Orientation::Twisted);
                const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::weno(3, WenoWeights::Z));
                const auto d = ExteriorDerivative::create(I->range());
                const Expr x = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
                const Expr flux = (*I)(x, h), out = (*d)(flux);
                const Form X = argument_form(XS, 0.4), hf = positive_form(V);
                const auto R = per_node({out}, {x, h}, "buffers");
                check(with(out, {x, h}, {{flux, Schedule::Buffer}}), R, {&X, &hf}, what + ", flux buffered", true);
                check(with(out, {x, h}, {}), R, {&X, &hf}, what + ", flux, cost model", false);
            }
            // exp(u) in the Laplacian, buffered; then star d exp(u) buffered as well (it reads the buffer of exp(u)).
            {
                const auto V = M->space(0, Orientation::Straight);
                const auto d0 = ExteriorDerivative::create(V);
                const auto s1 = HodgeStar::create(d0->range());
                const auto d1 = ExteriorDerivative::create(s1->range());
                const auto s0 = inverse(HodgeStar::create(V));
                const Expr u = Expr::argument(V, "u");
                const Expr e = pointwise::exp(u), de = (*d0)(e), sde = (*s1)(de), Le = (*s0)((*d1)(sde));
                const Form x = positive_form(V);
                const auto R = per_node({Le}, {u}, "buffers");
                check(with(Le, {u}, {{e, Schedule::Buffer}}), R, {&x}, what + ", exp buffered", true);
                const auto C2 = with(Le, {u}, {{e, Schedule::Buffer}, {sde, Schedule::Buffer}});
                check(C2, R, {&x}, what + ", exp and star d exp buffered", true);
                if (host) {
                    const std::string e2 = C2->explain();
                    EXPECT_EQ(group_count(*C2), 1) << what << "\n" << e2;
                    // Both buffered: two names after "buffers".
                    const auto at = e2.find("    buffers ");
                    ASSERT_NE(at, std::string::npos) << e2;
                    const std::string line = e2.substr(at, e2.find('\n', at) - at);
                    EXPECT_EQ(std::count(line.begin(), line.end(), ' '), 6) << line;
                }
            }
        }
}

// A PETSc option for the operators that are first applied while this lives.
class PetscOption {
public:
    PetscOption(const char* name, const char* value) : name_(name)
    {
        EXPECT_EQ(PetscOptionsGetString(nullptr, nullptr, name, before_.data(), before_.size(), &set_), PETSC_SUCCESS);
        EXPECT_EQ(PetscOptionsSetValue(nullptr, name, value), PETSC_SUCCESS);
    }
    ~PetscOption()
    {
        (void)(set_ ? PetscOptionsSetValue(nullptr, name_, before_.data()) : PetscOptionsClearValue(nullptr, name_));
    }
    PetscOption(const PetscOption&) = delete;
    PetscOption& operator=(const PetscOption&) = delete;

private:
    const char* name_;
    std::array<char, 32> before_{};
    PetscBool set_ = PETSC_FALSE;
};

// Whether derivatives store their partials.
struct KeepPartials : PetscOption {
    explicit KeepPartials(const char* value) : PetscOption("-declib_keep_partials", value) {}
};

TEST(Kernels, GatherAdjointsBufferOrStoreTheirPartials)
{
    // The adjoint of the WENO5-Z flux in the density, in gather form, reads
    // further than the flux: its partials (one temporary per read,
    // ir::GatherLocals, from one reverse sweep per face) are computed once
    // per point. They are computed into storage first (Step::stored) and
    // gathered from there. With -declib_keep_partials false and ghost layers
    // for the whole reach they are inlined or buffered (host backends, the
    // cost model); with ghost layers for the flux alone (three, densities on
    // the dual complex) they are stored all the same, where the step would
    // otherwise run node by node. At walls (densities on the
    // primal complex) with the covector's data part. Against the
    // node-by-node adjoint. (At walls the covector's exterior values at the
    // boundary keep their expanded expressions: with three ghost layers
    // that step stays node by node.)
    constexpr bool host = ir::host_kernels;
    struct Case {
        bool periodic;
        int width;
    };
    for (int n = 1; n <= 3; ++n)
        for (const Case cs : {Case{true, 3}, Case{true, 6}, Case{false, 6}}) {
            // At least `width` cells per rank on 4 ranks.
            if (cs.width == 6 && n == 3) continue;
            const PetscInt N = cs.width == 6 ? (n == 1 ? 24 : 12) : (n == 1 ? 16 : 8);
            const auto M = test::make_box_manifold(
                n, {N, N, N}, {1.0, 0.7, 1.3}, {cs.periodic, cs.periodic, cs.periodic},
                cs.periodic ? GridMapping::straight_on_primal() : GridMapping::twisted_on_primal(), cs.width);
            const std::string what = std::to_string(n) + "D, " + (cs.periodic ? "periodic" : "walls") +
                                     ", stencil width " + std::to_string(cs.width);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const auto V = M->space(n, Orientation::Twisted);
            const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5, WenoWeights::Z));
            const Expr x = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
            const Expr flux = (*I)(x, h);
            const auto R = per_node({flux}, {x, h}, "partials")->adjoint_operator({}, Linearization::Piecewise);
            const Form X = argument_form(XS, 0.4), hf = positive_form(V), w = test::random_form(I->range());
            for (const bool keep : {true, false}) {
                const KeepPartials option(keep ? "true" : "false");
                const std::string which = what + (keep ? "" : ", nothing kept");
                const auto C = compiled({flux}, {x, h}, "partials")->adjoint_operator({}, Linearization::Piecewise);
                ASSERT_EQ(C->evaluation(), Evaluation::Compiled) << which;
                const std::string e = C->explain();
                const bool stored = e.find("    stores ") != std::string::npos;
                const auto steps = static_cast<int>(ir::lower(*C, false).steps().size());
                expect_same(C, R, {&X, &hf, &w}, steps, which);
                if (cs.periodic) EXPECT_EQ(stored, keep || cs.width == 3) << which << "\n" << e;
                // Otherwise the partials are temporaries of the adjoint's own kernel (inlined or buffered).
                if (host && !stored)
                    EXPECT_NE(e.find("temporaries filled together"), std::string::npos) << which << "\n" << e;
            }
        }
}

TEST(Kernels, WallsAndBoundaryDataRunGeneratedKernels)
{
    // At walls: the transpose of d on a dual-hosted space reads the natural
    // data of its argument, so its own transpose writes a data part (the
    // sums on the cells outside the domain), and the sum of such values
    // with others carries it on. The essential-boundary projection is a
    // diagonal mask. Every step runs as a generated kernel and agrees with
    // the node-by-node evaluation, data parts included.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            if (n != 2 && !(m == GridMapping::twisted_on_primal())) continue;
            const PetscInt N = n == 1 ? 12 : n == 2 ? 6 : 4;
            const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {false, false, false}, m, 1);
            const std::string what = std::to_string(n) + "D, bounded, " + test::mapping_name(m);
            for (int k = 0; k < n; ++k)
                for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                    const auto V = M->space(k, o);
                    const bool dual = V->cells().complex == Complex::Dual;
                    const std::string at = what + ", " + to_string(V->type());
                    const auto d = ExteriorDerivative::create(V);
                    const Expr u = Expr::argument(V, "u");
                    const Expr w = Expr::argument(d->range(), "w");
                    const Expr dt = (*transpose(d))(w);
                    std::vector<Expr> outs{dt, dt + valuewise::multiply(u, u), (*d)(dt)};
                    if (!dual) {
                        // The projection needs boundary cells of the space's own complex.
                        const std::vector<BoundaryRegion> low{BoundaryRegion::face(0, Side::Low)};
                        outs.push_back(with_essential_values(u, dt, low));
                        outs.push_back((*boundary_projection(V, low))(valuewise::tanh(u)));
                    }
                    const auto C = compiled(outs, {u, w}, "walls");
                    const auto R = per_node(outs, {u, w}, "walls");
                    const Form x = argument_form(V, 0.3), y = argument_form(d->range(), 0.7);
                    const auto steps = static_cast<int>(ir::lower(*C, false).steps().size());
                    expect_same(C, R, {&x, &y}, steps, at);
                    // The transpose writes the cells outside the domain when d reads the data there.
                    if (d->reads_boundary_data())
                        EXPECT_NE(C->explain().find("for p outside the domain"), std::string::npos) << at;
                }
        }
}

TEST(Kernels, DerivativeOperatorsRunGeneratedKernels)
{
    // The tangent, adjoint and second-order adjoint operators of a compiled
    // operator are compiled too: their transposed nodes (gather-form rows of
    // d and the stars) and their local derivatives run as kernels, and agree
    // with the node-by-node derivative operators, natural data included.
    // Every step lowers, at walls too: the transposes of operators that read
    // natural data (d on the dual complex) write their data parts.
    // apply_jacobian() and apply_jacobian_transpose() run the compiled
    // derivative operators.
    for (int n = 1; n <= 3; ++n)
        for (const bool periodic : {true, false})
            for (const auto& m : mappings) {
                if (n != 2 && !(m == GridMapping::straight_on_primal())) continue;
                const PetscInt N = n == 1 ? 12 : n == 2 ? 6 : 4;
                const auto M =
                    test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {periodic, periodic, periodic}, m, 1);
                const std::string what =
                    std::to_string(n) + "D, " + (periodic ? "periodic" : "bounded") + ", " + test::mapping_name(m);
                const auto V = M->space(0, Orientation::Straight);
                const auto d0 = ExteriorDerivative::create(V);
                const auto s1 = HodgeStar::create(d0->range());
                const auto d1 = ExteriorDerivative::create(s1->range());
                const auto s0 = inverse(HodgeStar::create(V));
                const Expr u = Expr::argument(V, "u");
                const Expr du = (*d0)(u);
                const std::vector<Expr> outs{(*s0)((*d1)((*s1)(du))) + pointwise::pow(u, 3) + pointwise::exp(u) * u,
                                             valuewise::multiply(valuewise::tanh(du), du)};
                const auto C = compiled(outs, {u}, "derivatives");
                const auto R = per_node(outs, {u}, "derivatives");
                const auto W = d0->range();
                const Form x = positive_form(V), v = test::random_form(V), w0 = test::random_form(V),
                           w1 = test::random_form(W), dv = test::random_form(V), dw0 = test::random_form(V),
                           dw1 = test::random_form(W);
                const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                    {C->tangent_operator(), R->tangent_operator()},
                    {C->adjoint_operator(), R->adjoint_operator()},
                    {C->second_order_adjoint_operator(), R->second_order_adjoint_operator()}};
                const std::vector<std::vector<const Form*>> args{
                    {&x, &v}, {&x, &w0, &w1}, {&x, &dv, &w0, &w1, &dw0, &dw1}};
                const char* names[] = {"tangent", "adjoint", "second-order adjoint"};
                for (std::size_t i = 0; i < pairs.size(); ++i) {
                    const auto& [Cd, Rd] = pairs[i];
                    ASSERT_EQ(Cd->evaluation(), Evaluation::Compiled) << what << ", " << names[i];
                    const std::string e = Cd->explain();
                    const int k = kernel_count(*Cd);
                    const auto steps = static_cast<int>(ir::lower(*Cd, false).steps().size());
                    EXPECT_EQ(k, steps) << what << ", " << names[i] << "\n" << e;
                    expect_same(Cd, Rd, args[i], k, what + ", " + names[i]);
                }
                // The Jacobian products of the one-output operator.
                const auto Cf = compiled({outs[0]}, {u}, "jacobian");
                const auto Rf = per_node({outs[0]}, {u}, "jacobian");
                Form jc = V->zeros(), jr = V->zeros(), tc = V->zeros(), tr = V->zeros();
                Cf->apply_jacobian(x, v, jc);
                Rf->apply_jacobian(x, v, jr);
                Cf->apply_jacobian_transpose(x, w0, tc);
                Rf->apply_jacobian_transpose(x, w0, tr);
                for (const auto& [got, ref, which] :
                     {std::tuple<const Form&, const Form&, const char*>{jc, jr, "J v"},
                      std::tuple<const Form&, const Form&, const char*>{tc, tr, "J^T w"}})
                    EXPECT_LE(test::detail::full_norm(test::detail::full_diff(got, ref)),
                              tol * std::max<Real>(1, test::detail::full_norm(ref)))
                        << what << ", " << which;
                EXPECT_TRUE(Cf->impl().routed.at({0, Linearization::Exact})) << what;
                EXPECT_TRUE(Cf->impl().routed.at({1, Linearization::Exact})) << what;
                EXPECT_TRUE(Rf->impl().routed.empty()) << what;
            }
}

namespace {

// ||A - B||_F <= tol (1 + ||B||_F), and the matrices have the same sizes.
void expect_same_matrix(Mat A, Mat B, const std::string& what)
{
    PetscInt ma, na, mb, nb;
    MatGetSize(A, &ma, &na);
    MatGetSize(B, &mb, &nb);
    ASSERT_EQ(ma, mb) << what;
    ASSERT_EQ(na, nb) << what;
    Mat D;
    MatDuplicate(A, MAT_COPY_VALUES, &D);
    MatAXPY(D, -1, B, DIFFERENT_NONZERO_PATTERN);
    PetscReal nd, nr;
    MatNorm(D, NORM_FROBENIUS, &nd);
    MatNorm(B, NORM_FROBENIUS, &nr);
    EXPECT_LE(nd, tol * (1 + nr)) << what;
    EXPECT_GT(nr, 0) << what;
    MatDestroy(&D);
}

// A.assemble() and A.assemble_transpose() against B's, and whether A's took the generated path.
void expect_same_assembly(const OpPtr& A, const OpPtr& B, bool generated, const std::string& what)
{
    for (const bool t : {false, true}) {
        const long before = ir::generated_assemblies();
        Mat a = t ? A->assemble_transpose(MATAIJ) : A->assemble(MATAIJ);
        const long used = ir::generated_assemblies() - before;
        Mat b = t ? B->assemble_transpose(MATAIJ) : B->assemble(MATAIJ);
        expect_same_matrix(a, b, what + (t ? ", transpose" : ""));
        if (generated)
            EXPECT_EQ(used, 1) << what << (t ? ", transpose" : "") << ": not assembled by a generated kernel";
        else
            EXPECT_EQ(used, 0) << what << (t ? ", transpose" : "");
        MatDestroy(&a);
        MatDestroy(&b);
    }
}

} // namespace

TEST(Kernels, CupProductsRunGeneratedKernels)
{
    // Cup products of every kind (straight with straight, the adjoint cup
    // in either order, the Whitney cup) on every pair of degrees, and fiber
    // products, as generated kernels: every step compiled, the values and
    // the natural data the products write at walls equal to the node-by-node
    // ones. Then the operator B of the benchmark,
    // star0^-1 d star1 ((u u + 1) cup d u): its derivative operators and
    // Jacobian products are compiled and its Jacobian is assembled by a
    // generated kernel (where its cups touch no data).
    for (int n = 1; n <= 3; ++n)
        for (const bool periodic : {true, false})
            for (const auto& m : mappings) {
                if (n != 2 && !(m == GridMapping::straight_on_primal())) continue;
                const PetscInt N = n == 1 ? 12 : n == 2 ? 6 : 4;
                const auto M =
                    test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {periodic, periodic, periodic}, m, 1);
                const std::string what =
                    std::to_string(n) + "D, " + (periodic ? "periodic" : "bounded") + ", " + test::mapping_name(m);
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
                for (int k = 0; k <= n; ++k)
                    for (int l = 0; k + l <= n; ++l) {
                        const auto S = Orientation::Straight, T = Orientation::Twisted;
                        auto wedge = [&](Orientation oa, Orientation ob, std::shared_ptr<const WedgeScheme> s) {
                            const Expr a = arg(k, oa), b = arg(l, ob);
                            outs.push_back((*Wedge::create(a.space(), b.space(), std::move(s)))(a, b));
                        };
                        wedge(S, S, k + l == n ? sym : plain);
                        wedge(S, T, AdjointCup::create());
                        wedge(T, S, AdjointCup::create());
                        wedge(T, T, WhitneyCup::create());
                    }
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
                const auto C = compiled(outs, args, "cups");
                const auto R = per_node(outs, args, "cups");
                std::vector<const Form*> x;
                for (const auto& f : forms) x.push_back(&f);
                const auto steps = static_cast<int>(ir::lower(*C, false).steps().size());
                expect_same(C, R, x, steps, what + ", cups");

                // Operator B and its derivatives.
                const auto V0 = M->space(0, Orientation::Straight);
                const auto d0 = ExteriorDerivative::create(V0);
                const auto s1 = HodgeStar::create(d0->range());
                const auto d1 = ExteriorDerivative::create(s1->range());
                const auto s0i = inverse(HodgeStar::create(V0));
                const auto w01 = Wedge::create(V0, d0->range(), plain);
                const Expr u = Expr::argument(V0, "u");
                const Expr B = (*s0i)((*d1)((*s1)((*w01)(u * u + 1.0, (*d0)(u)))));
                const auto CB = compiled({B}, {u}, "operator B");
                const auto RB = per_node({B}, {u}, "operator B");
                const Form xb = positive_form(V0), vb = test::random_form(V0), wb = test::random_form(V0);
                expect_same(CB, RB, {&xb}, static_cast<int>(ir::lower(*CB, false).steps().size()), what + ", B");
                const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                    {CB->tangent_operator(), RB->tangent_operator()}, {CB->adjoint_operator(), RB->adjoint_operator()}};
                const std::vector<std::vector<const Form*>> dargs{{&xb, &vb}, {&xb, &wb}};
                for (std::size_t i = 0; i < pairs.size(); ++i) {
                    const auto& [Cd, Rd] = pairs[i];
                    const int k = kernel_count(*Cd);
                    const auto st = static_cast<int>(ir::lower(*Cd, false).steps().size());
                    EXPECT_EQ(k, st) << what << "\n" << Cd->explain();
                    expect_same(Cd, Rd, dargs[i], k, what + (i ? ", B adjoint" : ", B tangent"));
                }
                if (periodic || V0->cells().complex == Complex::Primal) {
                    const long before = ir::generated_assemblies();
                    Mat A = CB->jacobian(xb)->assemble(MATAIJ);
                    EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", B Jacobian";
                    Mat Bm = RB->jacobian(xb)->assemble(MATAIJ);
                    expect_same_matrix(A, Bm, what + ", B Jacobian");
                    MatDestroy(&A);
                    MatDestroy(&Bm);
                }
            }
}

TEST(Kernels, TransposesOfWrittenDataRunGeneratedKernels)
{
    // The transposes of operators that write natural boundary data at walls (the adjoint and Whitney cups, bilinear and
    // with one argument held, and TriskQ): they read the data part of the covector on the cells beyond the walls.
    for (int n = 2; n <= 3; ++n)
        for (const auto& m : mappings) {
            const PetscInt N = n == 2 ? 6 : 4;
            const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {false, false, false}, m, 2);
            const std::string what = std::to_string(n) + "D, " + test::mapping_name(m);
            const auto s = [&](int k) { return M->space(k, Orientation::Straight); };
            const auto t = [&](int k) { return M->space(k, Orientation::Twisted); };
            std::vector<BilinearPtr> ops{Wedge::create(s(0), t(1), AdjointCup::create()),
                                         Wedge::create(s(1), t(0), AdjointCup::create()),
                                         Wedge::create(t(0), t(1), WhitneyCup::create()),
                                         Wedge::create(s(0), s(1), CupProduct::create())};
            if (n == 2) {
                TriskQOptions o;
                o.edge = QEdgeReconstruction::Centered;
                ops.push_back(TriskQ::create(t(1), o));
            }
            for (const BilinearPtr& B : ops) {
                const Form a = argument_form(B->left(), 0.3), b = argument_form(B->right(), 0.5);
                Form w = argument_form(B->range(), 0.7);
                if (!B->writes_data()) w.clear_data();
                const Expr xa = Expr::argument(B->left(), "a"), xb = Expr::argument(B->right(), "b"),
                           xw = Expr::argument(B->range(), "w");
                const std::vector<Expr> outs{(*transpose_left(B))(xb, xw), (*transpose_right(B))(xa, xw),
                                             (*transpose(B->fix_left(a)))(xw), (*transpose(B->fix_right(b)))(xw)};
                const auto C = compiled(outs, {xa, xb, xw}, "transposes");
                const auto R = per_node(outs, {xa, xb, xw}, "transposes");
                const auto steps = static_cast<int>(ir::lower(*C, false).steps().size());
                expect_same(C, R, {&a, &b, &w}, steps, what + ", " + B->name());
            }
        }
}

TEST(Kernels, HighOrderStarsRunGeneratedKernels)
{
    // The high-order stars applied forward (Pam, Full, Sbp) on every degree
    // and orientation as generated kernels with their tables, periodic and
    // bounded (shifted dual in 2D); then s0^-1 d1 s1 d0 u + u^3 with a
    // high-order star s1 (s0 diagonal; the Full variant): its tangent and adjoint operators compiled, the matrix of its
    // linear part and its Jacobian assembled by generated kernels.
    struct Case {
        int n;
        bool periodic;
        test::AxisLayout layout;
        int order;
    };
    const Case cases[] = {{1, true, test::AxisLayout::UniformPrimal, 6},  {1, false, test::AxisLayout::UniformDual, 4},
                          {2, true, test::AxisLayout::UniformPrimal, 4},  {2, false, test::AxisLayout::UniformPrimal, 4},
                          {2, false, test::AxisLayout::ShiftedDual, 6},   {3, true, test::AxisLayout::UniformPrimal, 4},
                          {3, false, test::AxisLayout::UniformPrimal, 4}};
    for (const auto& c : cases)
        for (const HighOrderVariant v : {HighOrderVariant::Pam, HighOrderVariant::Full, HighOrderVariant::Sbp}) {
            const bool sbp = v == HighOrderVariant::Sbp;
            if (sbp && !c.periodic && (test::is_shifted(c.layout) || c.order == 6)) continue;
            const int w = sbp ? (c.periodic ? c.order - 2 : 3) : c.order / 2;
            const PetscInt N0 = std::max<PetscInt>(12, 4 * w), N1 = std::max<PetscInt>(c.order == 4 ? 10 : 12, 2 * w);
            const auto M = test::make_box_manifold(c.n, {N0, N1, N1}, {1.0, 0.7, 1.3},
                                                   {c.periodic, c.periodic, c.periodic},
                                                   GridMapping::straight_on_primal(), w, {c.layout, c.layout, c.layout});
            const std::string what = std::to_string(c.n) + "D, " + test::grid_label(c.periodic, c.layout) + ", order " +
                                     std::to_string(c.order) +
                                     (v == HighOrderVariant::Pam ? " pam" : v == HighOrderVariant::Full ? " full" : " sbp");
            const HodgeOptions h = HodgeOptions::high_order(c.order, v);
            std::vector<Expr> args, outs;
            std::vector<Form> forms;
            for (int k = 0; k <= c.n; ++k)
                for (const Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                    const auto V = M->space(k, o);
                    const auto S = HodgeStar::create(V, h);
                    if (S->name().find("_inv") != std::string::npos) continue;
                    args.push_back(Expr::argument(V, "a" + std::to_string(args.size())));
                    forms.push_back(argument_form(V, 0.1 * static_cast<Real>(args.size())));
                    outs.push_back((*S)(args.back()));
                }
            const auto C = compiled(outs, args, "high-order stars");
            const auto R = per_node(outs, args, "high-order stars");
            std::vector<const Form*> x;
            for (const auto& f : forms) x.push_back(&f);
            expect_same(C, R, x, static_cast<int>(ir::lower(*C, false).steps().size()), what);

            // A graph with the star of 1-forms (sparse from the primal complex by default), for one
            // variant (each distinct program compiles once, a few seconds).
            if (v != HighOrderVariant::Full) continue;
            const auto V0 = M->space(0, Orientation::Straight);
            const auto d0 = ExteriorDerivative::create(V0);
            const auto s1 = HodgeStar::create(d0->range(), h);
            if (s1->name().find("_inv") != std::string::npos) continue;
            const auto d1 = ExteriorDerivative::create(s1->range());
            const auto s0i = inverse(HodgeStar::create(V0)); // diagonal
            const Expr u = Expr::argument(V0, "u");
            const Expr L = (*s0i)((*d1)((*s1)((*d0)(u))));
            const Expr F = L + pointwise::pow(u, 3);
            const auto CF = compiled({F}, {u}, "high-order Laplacian");
            const auto RF = per_node({F}, {u}, "high-order Laplacian");
            const Form xu = positive_form(V0), vu = test::random_form(V0), wu = test::random_form(V0);
            expect_same(CF, RF, {&xu}, static_cast<int>(ir::lower(*CF, false).steps().size()), what + ", F");
            const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                {CF->tangent_operator(), RF->tangent_operator()}, {CF->adjoint_operator(), RF->adjoint_operator()}};
            const std::vector<std::vector<const Form*>> dargs{{&xu, &vu}, {&xu, &wu}};
            for (std::size_t i = 0; i < pairs.size(); ++i) {
                const auto& [Cd, Rd] = pairs[i];
                const auto st = static_cast<int>(ir::lower(*Cd, false).steps().size());
                expect_same(Cd, Rd, dargs[i], st, what + (i ? ", F adjoint" : ", F tangent"));
            }
            const auto CL = compiled({L}, {u}, "high-order Laplacian, linear");
            const auto RL = per_node({L}, {u}, "high-order Laplacian, linear");
            expect_same_assembly(CL->as_linear(), RL->as_linear(), true, what + ", linear");
            const long before = ir::generated_assemblies();
            Mat A = CF->jacobian(xu)->assemble(MATAIJ);
            EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", Jacobian";
            Mat B = RF->jacobian(xu)->assemble(MATAIJ);
            expect_same_matrix(A, B, what + ", Jacobian");
            MatDestroy(&A);
            MatDestroy(&B);
        }
}

TEST(Kernels, MetricStarsRunGeneratedKernels)
{
    // The sparse Galerkin, discrete geometric, metric-averaged and MGD stars
    // on mapped 2D grids (periodic and with walls; the MGD stars also from
    // dual forms, whose wall columns read natural data) as generated
    // kernels with their weights as coefficient fields, every degree and
    // orientation; then F(u) = d s1 d u + s0 (u^3) with the metric stars s1
    // and s0 (no diagonal star on a non-orthogonal grid): its tangent and
    // adjoint operators compiled, the matrix of its linear part and its
    // Jacobian assembled by generated kernels.
    using namespace test::mapped;
    struct Case {
        const char* name;
        HodgeOptions h;
        bool periodic;
        int width;
    };
    const Case cases[] = {{"galerkin, periodic", HodgeOptions(HodgeScheme::Galerkin), true, 1},
                          {"discrete geometric, walls", HodgeOptions(HodgeScheme::DiscreteGeometric), false, 1},
                          {"metric-averaged, walls", HodgeOptions(HodgeScheme::MetricAveraged), false, 1},
                          {"MGD 4, walls, from dual forms", flipped(HodgeOptions::mgd(4), 2), false, 5}};
    for (const auto& c : cases) {
        const int n = 2;
        const std::array<PetscInt, 3> N{std::max(8, 2 * c.width), std::max(7, 2 * c.width + 1), 1};
        const Perturbed pm{n, 0.04};
        const auto M = analytic_manifold(n, {c.periodic, c.periodic, c.periodic}, [&](auto& o) {
            o.map = pm.map();
            o.jacobian = pm.jacobian();
        }, N, GridMapping::straight_on_primal(), c.width);
        const std::string what = c.name;
        std::vector<Expr> args, outs;
        std::vector<Form> forms;
        for (int k = 0; k <= n; ++k)
            for (const Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                const auto V = M->space(k, o);
                const auto S = HodgeStar::create(V, c.h);
                if (S->name().find("_inv") != std::string::npos) continue;
                args.push_back(Expr::argument(V, "a" + std::to_string(args.size())));
                forms.push_back(argument_form(V, 0.1 * static_cast<Real>(args.size())));
                outs.push_back((*S)(args.back()));
            }
        const auto C = compiled(outs, args, "metric stars");
        const auto R = per_node(outs, args, "metric stars");
        std::vector<const Form*> x;
        for (const auto& f : forms) x.push_back(&f);
        expect_same(C, R, x, static_cast<int>(ir::lower(*C, false).steps().size()), what);
        const auto CA = C->adjoint_operator(), RA = R->adjoint_operator();
        std::vector<Form> cot;
        for (int i = 0; i < C->num_outputs(); ++i) cot.push_back(test::random_form(C->range(i)));
        std::vector<const Form*> ax = x;
        for (const auto& f : cot) ax.push_back(&f);
        expect_same(CA, RA, ax, static_cast<int>(ir::lower(*CA, false).steps().size()), what + ", adjoint");

        // A graph with the stars of 1-forms and 0-forms from the primal complex.
        const HodgeOptions hp = c.h.order == 4 ? HodgeOptions::mgd(4) : c.h; // the MGD case: not flipped
        const auto V0 = M->space(0, Orientation::Straight);
        const auto d0 = ExteriorDerivative::create(V0);
        const auto s1 = HodgeStar::create(d0->range(), hp);
        const auto d1 = ExteriorDerivative::create(s1->range());
        const auto s0 = HodgeStar::create(V0, hp);
        ASSERT_EQ(s1->name().find("_inv"), std::string::npos) << what;
        ASSERT_EQ(s0->name().find("_inv"), std::string::npos) << what;
        const Expr u = Expr::argument(V0, "u");
        const Expr L = (*d1)((*s1)((*d0)(u)));
        const Expr F = L + (*s0)(pointwise::pow(u, 3));
        const auto CF = compiled({F}, {u}, "metric Laplacian");
        const auto RF = per_node({F}, {u}, "metric Laplacian");
        const Form xu = positive_form(V0), vu = test::random_form(V0), wu = test::random_form(F.space());
        expect_same(CF, RF, {&xu}, static_cast<int>(ir::lower(*CF, false).steps().size()), what + ", F");
        const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
            {CF->tangent_operator(), RF->tangent_operator()}, {CF->adjoint_operator(), RF->adjoint_operator()}};
        const std::vector<std::vector<const Form*>> dargs{{&xu, &vu}, {&xu, &wu}};
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            const auto& [Cd, Rd] = pairs[i];
            const auto st = static_cast<int>(ir::lower(*Cd, false).steps().size());
            expect_same(Cd, Rd, dargs[i], st, what + (i ? ", F adjoint" : ", F tangent"));
        }
        const auto CL = compiled({L}, {u}, "metric Laplacian, linear");
        const auto RL = per_node({L}, {u}, "metric Laplacian, linear");
        expect_same_assembly(CL->as_linear(), RL->as_linear(), true, what + ", linear");
        const long before = ir::generated_assemblies();
        Mat A = CF->jacobian(xu)->assemble(MATAIJ);
        EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", Jacobian";
        Mat B = RF->jacobian(xu)->assemble(MATAIJ);
        expect_same_matrix(A, B, what + ", Jacobian");
        MatDestroy(&A);
        MatDestroy(&B);
    }
}

TEST(Kernels, CollocationStarsRunChainsOfKernels)
{
    // The collocation stars (Mass and cross-paired, the metric on either
    // side) on mapped 2D grids, periodic and with walls: compiled graphs run
    // each as a chain of generated kernels (LinearOperator::kernel_chain()),
    // whose values and data (the natural data the cross-paired star writes
    // at walls) equal those of its matrices; so do those of the adjoint
    // graph, where the chain of the transpose runs.
    using namespace test::mapped;
    struct Case {
        const char* name;
        bool walls;
        CollocationVariant variant;
        Complex side;
        MetricStencil stencil;
    };
    const Case cases[] = {
        {"mass, periodic", false, CollocationVariant::Mass, Complex::Primal, MetricStencil::Averaged},
        {"cross-paired, walls", true, CollocationVariant::CrossPaired, Complex::Primal, MetricStencil::Averaged},
        {"cross-paired, walls, dual side", true, CollocationVariant::CrossPaired, Complex::Dual, MetricStencil::Averaged},
        {"mass, walls, split", true, CollocationVariant::Mass, Complex::Primal, MetricStencil::Split},
    };
    for (const auto& c : cases) {
        const int n = 2;
        const Perturbed pm{n, 0.03};
        const bool per = !c.walls;
        const auto M = analytic_manifold(n, {per, per, per}, [&](auto& o) {
            o.map = pm.map();
            o.jacobian = pm.jacobian();
        }, {13, 12, 1}, GridMapping::straight_on_primal(), 2);
        HodgeOptions h = HodgeOptions::collocation(4, c.variant);
        h.metric_stencil = c.stencil;
        for (auto& s : h.sparse_from) s = c.side;
        const std::string what = c.name;
        const int k = 1;
        const auto V = M->space(k, c.side == Complex::Primal ? Orientation::Straight : Orientation::Twisted);
        const auto S = HodgeStar::create(V, h);
        ASSERT_TRUE(S->kernel_chain(false)) << what;
        const Expr x = Expr::argument(V, "x");
        // A second output whose nodes have kernels in the graph itself.
        const auto V0 = M->space(0, Orientation::Straight);
        const Expr z = Expr::argument(V0, "z");
        const std::vector<Expr> outs{(*S)(x), 2.0 * z + pointwise::pow(z, 2)};
        const auto C = compiled(outs, {x, z}, "collocation star");
        const auto R = per_node(outs, {x, z}, "collocation star");
        const auto runs_chain = [&](const ComposedPtr& G) {
            EXPECT_NE(G->explain().find("a chain of"), std::string::npos) << what << "\n" << G->explain();
            const ir::Program p = ir::lower(*G, false);
            EXPECT_EQ(p.opaque_steps(), 1) << what;
            return static_cast<int>(p.steps().size()) - 1;
        };
        const Form fx = argument_form(V, 0.3), fz = test::random_form(V0);
        expect_same(C, R, {&fx, &fz}, runs_chain(C), what);
        const auto CA = C->adjoint_operator(), RA = R->adjoint_operator();
        const Form w = (*S)(argument_form(V, 0.7)), wz = test::random_form(V0);
        expect_same(CA, RA, {&fx, &fz, &w, &wz}, runs_chain(CA), what + ", adjoint");
    }
}

TEST(Kernels, CollocationStarsKeepTheirMatricesIn3DWithWalls)
{
    // Where the matrices are faster than the chain of kernels (host
    // backends in 3D with walls) a compiled graph applies them; the option
    // -declib_chains decides otherwise.
    const auto explained = [](int n, bool walls) {
        const auto M = test::make_box_manifold(n, {12, 12, 12}, {1.0, 0.7, 1.3}, {!walls, !walls, !walls},
                                               GridMapping::straight_on_primal(), 2);
        const auto V = M->space(1, Orientation::Straight);
        const auto S = HodgeStar::create(V, HodgeOptions::collocation(4, CollocationVariant::Mass));
        EXPECT_TRUE(S->kernel_chain(false));
        const Expr x = Expr::argument(V, "x");
        return compiled({(*S)(x)}, {x}, "collocation star")->explain();
    };
    const bool host = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
    const std::string chain = "a chain of", matrices = "its matrices, chosen over its chain";
    EXPECT_NE(explained(2, true).find(chain), std::string::npos);
    EXPECT_NE(explained(3, true).find(host ? matrices : chain), std::string::npos);
    ASSERT_EQ(PetscOptionsSetValue(nullptr, "-declib_chains", "never"), PETSC_SUCCESS);
    EXPECT_NE(explained(2, false).find(matrices), std::string::npos);
    ASSERT_EQ(PetscOptionsSetValue(nullptr, "-declib_chains", "sometimes"), PETSC_SUCCESS);
    EXPECT_THROW(explained(2, false), Error);
    ASSERT_EQ(PetscOptionsClearValue(nullptr, "-declib_chains"), PETSC_SUCCESS);
}

TEST(Kernels, InverseStarsAreSolvesOfTheGeneratedMatrices)
{
    // The inverse of a sparse star is a Krylov solve, not a kernel and not a
    // graph node: the same inverse as a LinearSolver solve of the star's
    // composed operator, whose matrix a generated kernel fills.
    using namespace test::mapped;
    const Perturbed pm{2, 0.05};
    for (const bool per : {true, false}) {
        const auto M = analytic_manifold(2, {per, per, per}, [&](auto& o) {
            o.map = pm.map();
            o.jacobian = pm.jacobian();
        }, {10, 10, 1}, GridMapping::straight_on_primal(), 5);
        for (const auto& [name, h] : {std::pair<std::string, HodgeOptions>{"galerkin", HodgeOptions(HodgeScheme::Galerkin)},
                                      {"mgd4", HodgeOptions::mgd(4)}}) {
            const std::string what = name + (per ? ", periodic" : ", walls");
            const auto V = M->space(1, Orientation::Straight);
            const auto S = HodgeStar::create(V, h);
            const Expr u = Expr::argument(V, "u");
            const auto C = compiled({(*S)(u)}, {u}, "star");
            const Form b = test::random_form(S->range());
            LinearSolverOptions o;
            o.rtol = 1e-13;
            o.ksp_type = KSPGMRES;
            LinearSolver solver(PETSC_COMM_WORLD, o);
            const long before = ir::generated_assemblies();
            solver.set_problem(LinearProblem::create(C, b));
            Form x = V->zeros();
            (void)solver.solve(x);
            EXPECT_GE(ir::generated_assemblies() - before, 1) << what;
            KSPOptions ko;
            ko.rtol = 1e-13;
            const Form ref = (*inverse(S, ko))(b);
            EXPECT_LE(test::diff_max(x, ref), 1e-9 * ref.norm_max()) << what;
        }
    }
}

TEST(Kernels, MaterialStarsRunGeneratedKernels)
{
    // The material star (MaterialHodgeStar) as generated kernels: every
    // average and its reciprocal, the coefficient on cells and on vertices,
    // on 1-forms in 2D and 3D, periodic and bounded (both mappings in 2D when
    // bounded); its tangent operator compiled, its adjoint compiled but for
    // the transpose in the coefficient (the node's own), and its matrices in the coefficient
    // (the Jacobian of c -> S(c, x)) and in the form (as_linear() of
    // x -> S(c, x)) assembled by generated kernels.
    for (int n = 2; n <= 3; ++n)
        for (const bool periodic : {true, false})
            for (const auto& m : mappings) {
                if (n == 3 && !(m == GridMapping::straight_on_primal())) continue;
                if (periodic && !(m == GridMapping::straight_on_primal())) continue;
                const PetscInt N = n == 2 ? 6 : 4;
                const auto M =
                    test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {periodic, periodic, periodic}, m, 1);
                const std::string what =
                    std::to_string(n) + "D, " + (periodic ? "periodic" : "bounded") + ", " + test::mapping_name(m);
                SpacePtr Cc, Cv;
                for (const Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                    const auto V = M->space(0, o);
                    (V->cells().complex == Complex::Dual ? Cc : Cv) = V;
                }
                auto positive = [](const SpacePtr& V) {
                    Form c = test::random_form(V);
                    VecScale(c.global_vec(), 0.5);
                    VecShift(c.global_vec(), 1);
                    return c;
                };
                const Form fc = positive(Cc), fv = positive(Cv);
                const auto V1 = M->space(1, Orientation::Straight);
                const Form fx = argument_form(V1, 0.3), vx = test::random_form(V1);
                const Expr c = Expr::argument(Cc, "c"), cv = Expr::argument(Cv, "cv"), x = Expr::argument(V1, "x");
                std::vector<Expr> outs;
                for (const auto avg : {CoefficientAverage::Point, CoefficientAverage::Arithmetic,
                                       CoefficientAverage::Harmonic, CoefficientAverage::Layered})
                    for (const bool recip : {false, true}) {
                        MaterialOptions opt;
                        opt.average = avg;
                        outs.push_back((*MaterialHodgeStar::create(V1, Cc, opt, {}, recip))({c, x}));
                        outs.push_back((*MaterialHodgeStar::create(V1, Cv, opt, {}, recip))({cv, x}));
                    }
                const auto C = compiled(outs, {c, cv, x}, "material stars");
                const auto R = per_node(outs, {c, cv, x}, "material stars");
                expect_same(C, R, {&fc, &fv, &fx}, static_cast<int>(ir::lower(*C, false).steps().size()), what);

                // One star, harmonic, as a graph of both inputs.
                MaterialOptions opt;
                opt.average = CoefficientAverage::Harmonic;
                const auto S = MaterialHodgeStar::create(V1, Cc, opt);
                const Expr y = (*S)({c, x});
                const Form wy = test::random_form(S->range());
                const auto CS = compiled({y}, {c, x}, "material star");
                const auto RS = per_node({y}, {c, x}, "material star");
                const Form dc = test::random_form(Cc);
                const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                    {CS->tangent_operator(), RS->tangent_operator()}, {CS->adjoint_operator(), RS->adjoint_operator()}};
                const std::vector<std::vector<const Form*>> dargs{{&fc, &fx, &dc, &vx}, {&fc, &fx, &wy}};
                for (std::size_t i = 0; i < pairs.size(); ++i) {
                    const auto& [Cd, Rd] = pairs[i];
                    const ir::Program pd = ir::lower(*Cd, false);
                    const auto st = static_cast<int>(pd.steps().size());
                    // The transpose in the coefficient stays the node's own (lowers_adjoint()).
                    EXPECT_EQ(pd.opaque_steps(), i ? 1 : 0) << what << "\n" << pd.print();
                    expect_same(Cd, Rd, dargs[i], st - (i ? 1 : 0), what + (i ? ", adjoint" : ", tangent"));
                }
                // In the coefficient: the Jacobian of c -> S(c, x) at fixed x.
                const Expr yc = (*S)({c, Expr::constant(fx.copy(), "x")});
                const auto Cc1 = compiled({yc}, {c}, "material star in c");
                const auto Rc1 = per_node({yc}, {c}, "material star in c");
                const long before = ir::generated_assemblies();
                Mat A = Cc1->jacobian(fc)->assemble(MATAIJ);
                EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", Jacobian in c";
                Mat B = Rc1->jacobian(fc)->assemble(MATAIJ);
                expect_same_matrix(A, B, what + ", Jacobian in c");
                MatDestroy(&A);
                MatDestroy(&B);
                // In the form: x -> S(c, x) at fixed c.
                const Expr yx = (*S)({Expr::constant(fc.copy(), "c"), x});
                expect_same_assembly(compiled({yx}, {x}, "material star in x")->as_linear(),
                                     per_node({yx}, {x}, "material star in x")->as_linear(), true, what + ", in x");
            }
}

TEST(Kernels, TriskOperatorsRunGeneratedKernels)
{
    // The TRiSK operators R, W, Phi, the kinetic energy and the mass flux as
    // generated kernels, periodic (uniform weights: constants) and in a box
    // (weights near the walls: coefficient fields), both mappings: every
    // step compiled. Then W F(h, u) and K(u) + Phi(u, F(h, u)): their
    // tangent and adjoint operators compiled, and the Jacobians of K and of
    // u -> F(h0, u) and the matrices of R and W assembled by generated kernels.
    for (const bool periodic : {true, false})
        for (const auto& m : mappings) {
            const auto M = test::make_box_manifold(2, {6, 8, 1}, {1.0, 0.7, 1}, {periodic, periodic, true}, m, 1);
            const std::string what = std::string(periodic ? "periodic" : "box") + ", " + test::mapping_name(m);
            const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
            const auto T2 = M->space(2, Orientation::Twisted);
            const Expr u = Expr::argument(S1, "u"), F = Expr::argument(T1, "F"), h = Expr::argument(T2, "h");
            const Form fu = argument_form(S1, 0.1), fF = argument_form(T1, 0.2), fh = positive_form(T2);
            const auto R = TriskR::create(T2, TriskWeights::Metric);
            const auto W = TriskW::create(T1, TriskWeights::Metric);
            const auto Phi = TriskPhi::create(S1, PhiScheme::Metric);
            const auto K = KineticEnergy::create(S1, PhiScheme::Metric);
            const auto MF = MassFlux::create(S1, PhiScheme::Metric);
            const std::vector<Expr> outs{(*R)(h), (*W)(F), (*Phi)(u, F), (*K)(u), (*MF)(h, u)};
            const auto C = compiled(outs, {u, F, h}, "trisk");
            const auto Rn = per_node(outs, {u, F, h}, "trisk");
            const auto steps = static_cast<int>(ir::lower(*C, false).steps().size());
            EXPECT_EQ(ir::lower(*C, false).opaque_steps(), 0) << what;
            expect_same(C, Rn, {&fu, &fF, &fh}, steps, what);

            const Expr flux = (*MF)(h, u);
            const std::vector<Expr> sw{(*W)(flux), (*K)(u) + (*Phi)(u, flux)};
            const auto CS = compiled(sw, {h, u}, "shallow water terms");
            const auto RS = per_node(sw, {h, u}, "shallow water terms");
            const Form dh = test::random_form(T2), du = test::random_form(S1);
            const Form w0 = test::random_form(S1), w1 = test::random_form(T2);
            const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                {CS->tangent_operator(), RS->tangent_operator()}, {CS->adjoint_operator(), RS->adjoint_operator()}};
            const std::vector<std::vector<const Form*>> dargs{{&fh, &fu, &dh, &du}, {&fh, &fu, &w0, &w1}};
            for (std::size_t i = 0; i < pairs.size(); ++i) {
                const auto& [Cd, Rd] = pairs[i];
                const int k = kernel_count(*Cd);
                EXPECT_EQ(k, static_cast<int>(ir::lower(*Cd, false).steps().size())) << what << "\n" << Cd->explain();
                expect_same(Cd, Rd, dargs[i], k, what + (i ? ", adjoint" : ", tangent"));
            }
            // The Jacobians of u -> K(u) and u -> F(h0, u). (Inlined into one
            // expression, W F(h0, u) reads h0 two cells away, beyond the ghost
            // layers, and is assembled as the product.)
            const Expr h0 = Expr::constant(fh.copy(), "h0");
            for (const Expr& y : {(*K)(u), (*MF)(h0, u)}) {
                const auto CJ = compiled({y}, {u}, "trisk Jacobian");
                const auto RJ = per_node({y}, {u}, "trisk Jacobian");
                const long before = ir::generated_assemblies();
                Mat A = CJ->jacobian(fu)->assemble(MATAIJ);
                EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", Jacobian";
                Mat B = RJ->jacobian(fu)->assemble(MATAIJ);
                expect_same_matrix(A, B, what + ", Jacobian");
                MatDestroy(&A);
                MatDestroy(&B);
            }
            expect_same_assembly(compiled({(*W)(F)}, {F}, "W")->as_linear(), per_node({(*W)(F)}, {F}, "W")->as_linear(),
                                 true, what + ", W");
            expect_same_assembly(compiled({(*R)(h)}, {h}, "R")->as_linear(), per_node({(*R)(h)}, {h}, "R")->as_linear(),
                                 true, what + ", R");
        }
}

TEST(Kernels, TriskPvFluxRunsGeneratedKernels)
{
    // Q(q; u) F (TriskQ as a node with the velocity as an input) with
    // centered, APVM and WENO5 (both upwindings) edge values, periodic and in a box (wall rule
    // with the boundary data of q), both mappings: every step compiled. Then
    // its tangent and adjoint operators, every step compiled (the WENO
    // weights differentiated: the node's derivative in q is exact), and the
    // Jacobian in q assembled by a generated kernel.
    for (const bool periodic : {true, false})
        for (const auto& m : mappings) {
            // Six ghost layers: the gather-form adjoints read twice the forward reach.
            const auto M = test::make_box_manifold(2, {12, 12, 1}, {1.0, 0.7, 1}, {periodic, periodic, true}, m, 6);
            const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
            const auto T0 = M->space(0, Orientation::Twisted);
            const Expr q = Expr::argument(T0, "q"), F = Expr::argument(T1, "F"), u = Expr::argument(S1, "u");
            const Form fq = argument_form(T0, 0.3), fF = argument_form(T1, 0.2), fu = argument_form(S1, 0.1);
            const Form dq = argument_form(T0, 0.4), dF = test::random_form(T1), du = test::random_form(S1);
            const Form w = test::random_form(S1);
            for (const auto& [edge, upwind] :
                 {std::pair{QEdgeReconstruction::Centered, QWenoUpwind::Sign}, {QEdgeReconstruction::Apvm, QWenoUpwind::Sign},
                  {QEdgeReconstruction::Weno, QWenoUpwind::Sign}, {QEdgeReconstruction::Weno, QWenoUpwind::Smooth}}) {
                const std::string what = std::string(periodic ? "periodic" : "box") + ", " + test::mapping_name(m) +
                                         ", edge " + std::to_string(static_cast<int>(edge)) + ", upwind " +
                                         std::to_string(static_cast<int>(upwind));
                TriskQOptions o;
                o.edge = edge;
                o.weno_upwind = upwind;
                const auto node = TriskQ::node(T1, o);
                const std::vector<Expr> outs{(*node)({q, F, u})};
                const auto C = compiled(outs, {q, F, u}, "trisk-q");
                const auto R = per_node(outs, {q, F, u}, "trisk-q");
                const ir::Program pc = ir::lower(*C, false);
                EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << pc.print();
                expect_same(C, R, {&fq, &fF, &fu}, static_cast<int>(pc.steps().size()), what);
                const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                    {C->tangent_operator({}, Linearization::Piecewise), R->tangent_operator({}, Linearization::Piecewise)},
                    {C->adjoint_operator({}, Linearization::Piecewise), R->adjoint_operator({}, Linearization::Piecewise)}};
                const std::vector<std::vector<const Form*>> dargs{{&fq, &fF, &fu, &dq, &dF, &du}, {&fq, &fF, &fu, &w}};
                for (std::size_t i = 0; i < pairs.size(); ++i) {
                    const auto& [Cd, Rd] = pairs[i];
                    const int k = kernel_count(*Cd);
                    EXPECT_EQ(k, static_cast<int>(ir::lower(*Cd, false).steps().size())) << what << "\n" << Cd->explain();
                    expect_same(Cd, Rd, dargs[i], k, what + (i ? ", adjoint" : ", tangent"));
                }
                // The Jacobian in q at fixed F and u.
                const Expr F0 = Expr::constant(fF.copy(), "F0"), u0 = Expr::constant(fu.copy(), "u0");
                const std::vector<Expr> yq{(*node)({q, F0, u0})};
                const auto CJ = compiled(yq, {q}, "trisk-q Jacobian");
                const auto RJ = per_node(yq, {q}, "trisk-q Jacobian");
                const long before = ir::generated_assemblies();
                Mat A = CJ->jacobian(fq)->assemble(MATAIJ);
                EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", Jacobian";
                Mat B = RJ->jacobian(fq)->assemble(MATAIJ);
                expect_same_matrix(A, B, what + ", Jacobian");
                MatDestroy(&A);
                MatDestroy(&B);
            }
        }
}

TEST(Kernels, TriskEdgeBoundsRunGeneratedKernels)
{
    // The bounds of MassFluxRatio and TriskQ in graphs, periodic and in a box, both mappings: every step compiled,
    // the tangent and the adjoint operators included, with the values of the nodes.
    for (const bool periodic : {true, false})
        for (const auto& m : mappings) {
            // Six ghost layers: the gather-form adjoints read twice the forward reach.
            const auto M = test::make_box_manifold(2, {12, 12, 1}, {1.0, 0.7, 1}, {periodic, periodic, true}, m, 6);
            const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
            const auto T0 = M->space(0, Orientation::Twisted), T2 = M->space(2, Orientation::Twisted);
            const Expr h = Expr::argument(T2, "h"), F = Expr::argument(T1, "F"), q = Expr::argument(T0, "q"),
                       u = Expr::argument(S1, "u");
            const Form fh = positive_form(T2), fF = argument_form(T1, 0.2), fq = argument_form(T0, 0.3),
                       fu = argument_form(S1, 0.1);
            const Form dh = test::random_form(T2), dF = test::random_form(T1), dq = test::random_form(T0),
                       du = test::random_form(S1), w0 = test::random_form(T1), w1 = test::random_form(S1);
            EdgeBoundOptions b = periodic ? EdgeBound::Positive : EdgeBound::Local;
            if (!periodic) {
                b.ratio_bounds = RatioBounds::SmoothExtrema;
                b.neighbourhood = RatioNeighbourhood::Star;
            }
            const std::string what = std::string(periodic ? "periodic" : "box") + ", " + test::mapping_name(m);
            MassFluxRatioOptions r;
            r.reconstruction = DepthReconstruction::Upwind;
            r.bound = b;
            TriskQOptions o;
            o.bound = b;
            const Expr rF = (*MassFluxRatio::node(T1, r))({h, F, F});
            const std::vector<Expr> outs{rF, (*TriskQ::node(T1, o))({q, F, u})};
            const auto C = compiled(outs, {h, F, q, u}, "trisk bounds"), R = per_node(outs, {h, F, q, u}, "trisk bounds");
            const ir::Program pc = ir::lower(*C, false);
            EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << pc.print();
            expect_same(C, R, {&fh, &fF, &fq, &fu}, static_cast<int>(pc.steps().size()), what);
            const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                {C->tangent_operator({}, Linearization::Piecewise), R->tangent_operator({}, Linearization::Piecewise)},
                {C->adjoint_operator({}, Linearization::Piecewise), R->adjoint_operator({}, Linearization::Piecewise)}};
            const std::vector<std::vector<const Form*>> dargs{{&fh, &fF, &fq, &fu, &dh, &dF, &dq, &du},
                                                              {&fh, &fF, &fq, &fu, &w0, &w1}};
            for (std::size_t i = 0; i < pairs.size(); ++i) {
                const auto& [Cd, Rd] = pairs[i];
                const int k = kernel_count(*Cd);
                EXPECT_EQ(k, static_cast<int>(ir::lower(*Cd, false).steps().size())) << what << "\n" << Cd->explain();
                expect_same(Cd, Rd, dargs[i], k, what + (i ? ", adjoint" : ", tangent"));
            }
        }
}

TEST(Kernels, AdjointsOfUntakenBranchesStayFinite)
{
    // The APVM edge values of TriskQ, and the WENO ones with the smooth
    // upwinding, divide by the norm of the velocity in a branch taken where it is not zero, and walls make it zero beyond them.
    // The reverse-mode partials of the gather adjoint keep the zero adjoint
    // of the branch not taken as a select branch, so the 1 / sqrt(0) of that
    // branch multiplies nothing: the compiled adjoint has no NaN and matches
    // the node's.
    for (const auto& m : mappings) {
        // Six ghost layers: the gather-form adjoint of WENO5 reads twice the forward reach.
        const auto M = test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {false, false, true}, m, 6);
        const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
        const auto T0 = M->space(0, Orientation::Twisted);
        const Form uf = test::random_form(S1), Ff = argument_form(T1, 0.2), qf = argument_form(T0, 0.3);
        for (const auto edge : {QEdgeReconstruction::Apvm, QEdgeReconstruction::Weno}) {
            TriskQOptions o;
            o.edge = edge;
            o.weno_upwind = QWenoUpwind::Smooth;
            o.velocity = &uf;
            const auto Q = TriskQ::create(T1, o);
            const Expr q = Expr::argument(T0, "q"), w = Expr::argument(Q->range(), "w");
            const std::vector<Expr> outs = adjoint({(*Q)(q, Expr::parameter(Ff, "F"))}, {w}, {q});
            const auto C = compiled(outs, {q, w}, "adjoint");
            const auto R = per_node(outs, {q, w}, "adjoint");
            const Form wf = test::random_form(Q->range());
            expect_same(C, R, {&qf, &wf}, static_cast<int>(ir::lower(*C, false).steps().size()),
                        std::string(test::mapping_name(m)) + (edge == QEdgeReconstruction::Apvm ? " apvm" : " weno"));
        }
    }
}

TEST(Kernels, TriskMassFluxRatioRunsGeneratedKernels)
{
    // r(h, F) G (MassFluxRatio as a node on the flux and on the gradient)
    // with upwind and WENO5 depths, periodic and in a box, both mappings:
    // every step compiled. Then the tangent and adjoint operators, every step
    // compiled (the WENO weights differentiated: the node's derivative in h
    // is exact; r(h, F) F reads F through two inputs, differentiated in each
    // with a stand-in field), and the Jacobian in h assembled by a generated
    // kernel.
    for (const bool periodic : {true, false})
        for (const auto& m : mappings) {
            const auto M = test::make_box_manifold(2, {12, 12, 1}, {1.0, 0.7, 1}, {periodic, periodic, true}, m, 6);
            const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
            const auto T2 = M->space(2, Orientation::Twisted);
            const Expr h = Expr::argument(T2, "h"), F = Expr::argument(T1, "F"), G = Expr::argument(T1, "G");
            const Expr B = Expr::argument(S1, "B");
            const Form fh = positive_form(T2), fF = argument_form(T1, 0.2), fG = argument_form(T1, 0.4);
            const Form fB = argument_form(S1, 0.1);
            const Form dh = test::random_form(T2), dF = test::random_form(T1), dG = test::random_form(T1);
            const Form dB = test::random_form(S1), w0 = test::random_form(T1), w1 = test::random_form(S1);
            const Form w2 = test::random_form(T1);
            for (const auto recon : {DepthReconstruction::Upwind, DepthReconstruction::Weno}) {
                const std::string what = std::string(periodic ? "periodic" : "box") + ", " + test::mapping_name(m) +
                                         ", reconstruction " + std::to_string(static_cast<int>(recon));
                MassFluxRatioOptions o;
                o.reconstruction = recon;
                o.phi = PhiScheme::Metric;
                const auto flux = MassFluxRatio::node(T1, o, MassFluxRatioPart::Flux);
                const auto grad = MassFluxRatio::node(T1, o, MassFluxRatioPart::Gradient);
                const std::vector<Expr> outs{(*flux)({h, F, G}), (*grad)({h, F, B}), (*flux)({h, F, F})};
                const auto C = compiled(outs, {h, F, G, B}, "mass-flux ratio");
                const auto R = per_node(outs, {h, F, G, B}, "mass-flux ratio");
                const ir::Program pc = ir::lower(*C, false);
                EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << pc.print();
                expect_same(C, R, {&fh, &fF, &fG, &fB}, static_cast<int>(pc.steps().size()), what);
                const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                    {C->tangent_operator({}, Linearization::Piecewise), R->tangent_operator({}, Linearization::Piecewise)},
                    {C->adjoint_operator({}, Linearization::Piecewise), R->adjoint_operator({}, Linearization::Piecewise)}};
                const std::vector<std::vector<const Form*>> dargs{{&fh, &fF, &fG, &fB, &dh, &dF, &dG, &dB},
                                                                  {&fh, &fF, &fG, &fB, &w0, &w1, &w2}};
                for (std::size_t i = 0; i < pairs.size(); ++i) {
                    const auto& [Cd, Rd] = pairs[i];
                    const int k = kernel_count(*Cd);
                    EXPECT_EQ(k, static_cast<int>(ir::lower(*Cd, false).steps().size())) << what << "\n" << Cd->explain();
                    expect_same(Cd, Rd, dargs[i], k, what + (i ? ", adjoint" : ", tangent"));
                }
                // The Jacobian in h at fixed F and G.
                const Expr F0 = Expr::constant(fF.copy(), "F0"), G0 = Expr::constant(fG.copy(), "G0");
                const std::vector<Expr> yh{(*flux)({h, F0, G0})};
                const auto CJ = compiled(yh, {h}, "mass-flux ratio Jacobian");
                const auto RJ = per_node(yh, {h}, "mass-flux ratio Jacobian");
                const long before = ir::generated_assemblies();
                Mat A = CJ->jacobian(fh)->assemble(MATAIJ);
                EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", Jacobian";
                Mat Bm = RJ->jacobian(fh)->assemble(MATAIJ);
                expect_same_matrix(A, Bm, what + ", Jacobian");
                MatDestroy(&A);
                MatDestroy(&Bm);
            }
        }
}

TEST(Kernels, ScalingsByReductionsRunGeneratedKernels)
{
    // Forms scaled by pairs, inner products, integrals, sums, maxima, minima
    // and the numbers of a GlobalSpace as generated kernels (a reduce kernel
    // per step with reductions, summed over the ranks), on 1D to 3D grids,
    // periodic and bounded. Then their tangent and adjoint operators, every
    // step compiled: the tangents of the sums are sums, the adjoints of the
    // scalars are sums of the cotangent against the statements.
    for (int n = 1; n <= 3; ++n)
        for (const bool periodic : {true, false}) {
            const PetscInt N = n == 1 ? 12 : n == 2 ? 6 : 4;
            const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {periodic, periodic, periodic},
                                                   GridMapping::straight_on_primal(), 1);
            const std::string what = std::to_string(n) + "D, " + (periodic ? "periodic" : "bounded");
            const auto V = M->space(1, Orientation::Straight), D = V->dual_space();
            const auto Vn = M->space(n, Orientation::Twisted);
            const auto G = GlobalSpace::create(M, 3);
            const Expr a = Expr::argument(V, "a"), x = Expr::argument(V, "x"), b = Expr::argument(D, "b");
            const Expr c = Expr::argument(Vn, "c"), g = Expr::argument(G, "g");
            const Form fa = argument_form(V, 0.1), fx = argument_form(V, 0.2), fb = argument_form(D, 0.3);
            const Form fc = positive_form(Vn);
            const std::vector<Scalar> gv{0.5, -1.25, 2};
            const Form fg = G->form(gv);
            const std::vector<Expr> outs{
                pair(a, b) / scalar::sqrt(inner(a, a) + 1.0) * x,
                (scalar::max(max_of(a), 0.5 * sum_of(x)) - min_of(b)) * x,
                integral(c) * scalar::exp(scalar::tanh(inner(a, x))) * x + component(g, 1) * a,
                (pair(g, g) - max_of(g)) * c};
            const auto C = compiled(outs, {a, x, b, c, g}, "scalings");
            const auto R = per_node(outs, {a, x, b, c, g}, "scalings");
            const ir::Program pc = ir::lower(*C, false);
            EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << pc.print();
            expect_same(C, R, {&fa, &fx, &fb, &fc, &fg}, static_cast<int>(pc.steps().size()), what);

            // Derivatives in a, x, b and c (the numbers and the maximum's form
            // fixed; no input both scaled and read by its scalar, whose
            // derivatives stay the node's own).
            const Expr m = Expr::constant(fb.copy(), "m"), gc = Expr::constant(fg.copy(), "g0");
            const std::vector<Expr> ys{pair(a, b) / scalar::sqrt(inner(a, a) + 1.0) * x +
                                           (sum_of(x) * max_of(m) + component(gc, 2)) * a,
                                       integral(c) * pair(x, b) * a};
            const auto CS = compiled(ys, {a, x, b, c}, "scalings");
            const auto RS = per_node(ys, {a, x, b, c}, "scalings");
            const Form da = test::random_form(V), dx = test::random_form(V), db = test::random_form(D);
            const Form dc = test::random_form(Vn), w0 = test::random_form(V), w1 = test::random_form(V);
            const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                {CS->tangent_operator(), RS->tangent_operator()}, {CS->adjoint_operator(), RS->adjoint_operator()}};
            const std::vector<std::vector<const Form*>> dargs{{&fa, &fx, &fb, &fc, &da, &dx, &db, &dc},
                                                              {&fa, &fx, &fb, &fc, &w0, &w1}};
            for (std::size_t i = 0; i < pairs.size(); ++i) {
                const auto& [Cd, Rd] = pairs[i];
                const ir::Program pd = ir::lower(*Cd, false);
                EXPECT_EQ(pd.opaque_steps(), 0) << what << "\n" << Cd->explain();
                expect_same(Cd, Rd, dargs[i], static_cast<int>(pd.steps().size()),
                            what + (i ? ", adjoint" : ", tangent"));
            }
            // A maximum of a differentiated form: its derivative stays the node's own.
            const auto CM = compiled({max_of(a) * x}, {a, x}, "maximum");
            EXPECT_EQ(ir::lower(*CM->tangent_operator(), false).opaque_steps(), 1) << what;
        }
}

TEST(Kernels, ReductionsReadTheirInputsWhenTheirGroupRuns)
{
    // A step's reductions run when its group's kernel runs, at the group's
    // last node: the values they read stay alive until then, also when no
    // statement of the group reads them (here a0 * a0, read by the integral
    // of the last group alone, would share storage with a later node).
    for (int n = 1; n <= 2; ++n) {
        const PetscInt N = n == 1 ? 12 : 6;
        const bool periodic = n == 2;
        const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {periodic, periodic, periodic},
                                               GridMapping::straight_on_primal(), 1);
        const auto V0 = M->space(0, Orientation::Straight);
        const Expr f = Expr::argument(V0, "f");
        const ScalarExpr E = integral(pointwise::exp(f) * f) + scalar::pow(inner(f, f), 2) / (1.0 + integral(f * f));
        const auto F = ComposedFunctional::create(E, {f});
        const Expr c = F->covector_expression(0);
        const auto C = compiled({c}, {f}, "covector");
        const auto R = per_node({c}, {f}, "covector");
        ASSERT_TRUE(C->explain().find("groups:") != std::string::npos);
        const Form x = positive_form(V0);
        const Form want = (*R)(x), got = (*C)(x);
        EXPECT_LE(test::diff_max(got, want), tol * std::max<Real>(1, want.norm_max())) << n << "D\n" << C->explain();
    }
}

TEST(Kernels, ExtrusionsRunGeneratedKernels)
{
    // The extrusion interior product on periodic pencils as generated
    // kernels: the upwind side and the TENO cutoff as branches, the
    // domain-mean epsilon as a reduce kernel. Then the tangent and adjoint
    // operators of i_X alpha in both arguments, every step compiled, against
    // the node's exact (dual-number) derivatives: on n-forms with the chain
    // rule through the domain-mean epsilon, on 1-forms with a fixed epsilon;
    // and the generated assembly of the Jacobian in the form (fixed epsilon:
    // with a reduction the assembly stays the products').
    struct Case {
        std::string name;
        ExtrusionOptions o;
    };
    std::vector<Case> cases;
    {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::WENO5;
        o.velocity_order = 4;
        cases.push_back({"weno5", o});
        o.upwind_switch = UpwindSwitch::Tanh;
        o.switch_width = 0.3;
        cases.push_back({"weno5 tanh", o});
    }
    {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::WENO;
        o.recon.order = 5;
        o.recon.weights = WenoWeights::Z;
        o.recon.epsilon_scale = EpsilonScale::Fixed;
        o.velocity_order = 6;
        cases.push_back({"weno-z5 fixed", o});
        o.reconstruction = Reconstruction::TENO;
        o.recon.order = 6;
        o.velocity_order = 2;
        cases.push_back({"teno6 fixed", o});
    }
    {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::AdaptiveOrder;
        o.recon.adaptive = AdaptiveOrderScheme::CentralWenoZ;
        cases.push_back({"cweno-z", o});
        ExtrusionOptions c;
        c.centered_order = 4;
        c.velocity_order = 4;
        cases.push_back({"centered 4", c});
    }
    {
        // The limited schemes: comparisons of the limiters as branches.
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::Limited;
        cases.push_back({"mc", o});
        o.recon.limiter = SlopeLimiter::Superbee;
        cases.push_back({"superbee", o});
        ExtrusionOptions m;
        m.reconstruction = Reconstruction::MP5;
        cases.push_back({"mp5", m});
        m.reconstruction = Reconstruction::PPM;
        cases.push_back({"ppm", m});
        ExtrusionOptions w;
        w.reconstruction = Reconstruction::WENO;
        w.recon.order = 5;
        w.recon.weights = WenoWeights::Z;
        w.recon.epsilon_scale = EpsilonScale::Fixed;
        w.recon.monotonicity_preserving = true;
        cases.push_back({"weno-z5 mp", w});
        w.recon.monotonicity_preserving = false;
        w.recon.bvd = true;
        cases.push_back({"weno-z5 bvd", w});
    }
    {
        // FaceBound::Positive: the bound's blend and the clip of the product
        // correction as branches.
        ExtrusionOptions w;
        w.reconstruction = Reconstruction::WENO;
        w.recon.order = 5;
        w.recon.weights = WenoWeights::Z;
        w.recon.epsilon_scale = EpsilonScale::Fixed;
        w.velocity_order = 4;
        w.bound = FaceBound::Positive;
        cases.push_back({"weno-z5 positive", w});
        ExtrusionOptions l;
        l.reconstruction = Reconstruction::Limited;
        l.bound = FaceBound::Positive;
        l.upwind_switch = UpwindSwitch::Tanh;
        l.switch_width = 0.3;
        cases.push_back({"mc positive tanh", l});
    }
    // Five ghost layers: the gather-form adjoint reads up to twice the
    // forward reach, five cells for WENO-Z5 with sixth-order velocities and
    // for TENO6 (with four the adjoint step stores its partials first).
    for (int n = 1; n <= 3; ++n) {
        const PetscInt N = n == 1 ? 24 : 10; // at least five cells per rank on 4 ranks
        const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {true, true, true},
                                               GridMapping::straight_on_primal(), 5);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto Vn = M->space(n, Orientation::Twisted), V1 = M->space(1, Orientation::Straight);
        const Form X = argument_form(XS, 0.4), an = positive_form(Vn), a1 = argument_form(V1, 0.2);
        const Form dX = test::random_form(XS), dn = test::random_form(Vn), d1 = test::random_form(V1);
        for (const auto& c : cases) {
            const std::string what = std::to_string(n) + "D, " + c.name;
            const auto scheme = ExtrusionScheme::create(c.o);
            const auto In = InteriorProduct::create(XS, Vn, scheme), I1 = InteriorProduct::create(XS, V1, scheme);
            const Expr x = Expr::argument(XS, "X"), en = Expr::argument(Vn, "a"), e1 = Expr::argument(V1, "b");
            if (n == 3 && c.name == "weno-z5 fixed") {
                // Over ir::max_derivative_nodes: the gather form of the
                // sixth-order velocities' products in 3D stores its partials
                // first (checked on the program, nothing compiled).
                const auto Cd = compiled({(*I1)(x, e1)}, {x, e1}, "extrusion")
                                    ->adjoint_operator({}, Linearization::Piecewise);
                const ir::Program pd = ir::lower(*Cd, false);
                EXPECT_EQ(pd.opaque_steps(), 0) << what;
                bool stored = false;
                for (const auto& s : pd.steps()) stored = stored || s.stored;
                EXPECT_TRUE(stored) << what;
                continue;
            }
            // In 3D only WENO5 and MC compile: every scheme's kernels compile
            // in 1D and 2D, and a 3D kernel of a wide scheme takes up to a minute.
            if (n == 3 && c.name != "weno5" && c.name != "mc") continue;
            const std::vector<Expr> outs{(*In)(x, en), (*I1)(x, e1)};
            const auto C = compiled(outs, {x, en, e1}, "extrusions");
            const auto R = per_node(outs, {x, en, e1}, "extrusions");
            const ir::Program pc = ir::lower(*C, false);
            EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << pc.print();
            expect_same(C, R, {&X, &an, &a1}, static_cast<int>(pc.steps().size()), what);

            // Derivatives where the node's are exact or of the active branch.
            const bool fixed = c.o.recon.epsilon_scale == EpsilonScale::Fixed ||
                               c.o.reconstruction == Reconstruction::Centered ||
                               c.o.reconstruction == Reconstruction::Limited ||
                               c.o.reconstruction == Reconstruction::MP5 || c.o.reconstruction == Reconstruction::PPM;
            const auto& I = fixed ? I1 : In;
            const auto& e = fixed ? e1 : en;
            const Form& a = fixed ? a1 : an;
            const Form& da = fixed ? d1 : dn;
            const std::vector<Expr> ys{(*I)(x, e)};
            const auto CD = compiled(ys, {x, e}, "extrusion");
            const auto RD = per_node(ys, {x, e}, "extrusion");
            // MP5 and PPM: the node's derivatives are approximate (frozen
            // branches), which the statements do not reproduce.
            if (RD->derivative_quality(1) != DerivativeQuality::Exact &&
                RD->derivative_quality(1) != DerivativeQuality::Piecewise)
                continue;
            const Form w = test::random_form(I->range());
            const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                {CD->tangent_operator({}, Linearization::Piecewise), RD->tangent_operator({}, Linearization::Piecewise)},
                {CD->adjoint_operator({}, Linearization::Piecewise), RD->adjoint_operator({}, Linearization::Piecewise)}};
            const std::vector<std::vector<const Form*>> dargs{{&X, &a, &dX, &da}, {&X, &a, &w}};
            for (std::size_t i = 0; i < pairs.size(); ++i) {
                const auto& [Cd, Rd] = pairs[i];
                const ir::Program pd = ir::lower(*Cd, false);
                EXPECT_EQ(pd.opaque_steps(), 0) << what << "\n" << pd.print();
                expect_same(Cd, Rd, dargs[i], static_cast<int>(pd.steps().size()),
                            what + (i ? ", adjoint" : ", tangent"));
            }
            if (fixed) {
                // The Jacobian in the form, X a constant of the graph.
                const Expr xc = Expr::constant(X.copy(), "X0");
                const auto CJ = compiled({(*I)(xc, e)}, {e}, "extrusion in the form");
                const auto RJ = per_node({(*I)(xc, e)}, {e}, "extrusion in the form");
                const long before = ir::generated_assemblies();
                Mat A = CJ->jacobian(a, Linearization::Piecewise)->assemble(MATAIJ);
                EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", Jacobian";
                Mat B = RJ->jacobian(a, Linearization::Piecewise)->assemble(MATAIJ);
                expect_same_matrix(A, B, what + ", Jacobian");
                MatDestroy(&A);
                MatDestroy(&B);
            }
        }
    }
}

TEST(Kernels, WallExtrusionsRunGeneratedKernels)
{
    // The extrusion at walls (step 5d, third part) as generated kernels: the
    // faces' wall classes as branches on tables, the velocity samples'
    // weights from tables, whether X has exterior values a run-time flag.
    // Then the tangent and adjoint operators in both arguments, every step
    // compiled, against the node's: the adjoint's exterior part at the
    // boundary in gather form over the owned points, its copies summed over
    // the ranks; and the generated assembly of the Jacobian in the form.
    struct Case {
        std::string name;
        ExtrusionOptions o;
    };
    std::vector<Case> cases;
    {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::WENO5;
        o.velocity_order = 4;
        cases.push_back({"weno5", o});
        ExtrusionOptions z;
        z.reconstruction = Reconstruction::WENO;
        z.recon.order = 5;
        z.recon.weights = WenoWeights::Z;
        z.recon.epsilon_scale = EpsilonScale::Fixed;
        z.velocity_order = 4;
        cases.push_back({"weno-z5 fixed", z});
        ExtrusionOptions l;
        l.reconstruction = Reconstruction::Limited;
        cases.push_back({"mc", l});
        ExtrusionOptions m;
        m.reconstruction = Reconstruction::MP5;
        cases.push_back({"mp5", m});
        z.bound = FaceBound::Positive;
        cases.push_back({"weno-z5 positive", z});
    }
    // Six ghost layers: the gather-form adjoint reads twice the forward reach.
    const PetscInt N = 12;
    for (const auto& per : std::vector<std::array<bool, 3>>{{false, true, true}, {false, false, true}})
        for (const auto mp : {GridMapping::twisted_on_primal(), GridMapping::straight_on_primal()}) {
            const auto M = test::make_box_manifold(2, {N, N, N}, {1.0, 0.7, 1.3}, per, mp, 6);
            const auto XS = M->space(1, Orientation::Twisted);
            // The form hosted on the primal complex: n-forms (twisted) or 1-forms (straight).
            const bool twisted = M->space(2, Orientation::Twisted)->cells().complex == Complex::Primal;
            const auto V = twisted ? M->space(2, Orientation::Twisted) : M->space(1, Orientation::Straight);
            const Form X = argument_form(XS, 0.4), a = twisted ? positive_form(V) : argument_form(V, 0.2);
            Form Xe = X.copy(), ae = a.copy();
            (void)test::detail::give_exterior_values(Xe, 0.3);
            (void)test::detail::give_exterior_values(ae, 0.7);
            const Form dX = test::random_form(XS), da = test::random_form(V);
            const std::string box = per[1] ? "wall x" : "walls x, y";
            for (const auto& c : cases) {
                const std::string what = box + ", " + test::mapping_name(mp) + ", " + c.name;
                const auto scheme = ExtrusionScheme::create(c.o);
                const auto I = InteriorProduct::create(XS, V, scheme);
                const Expr x = Expr::argument(XS, "X"), e = Expr::argument(V, "a");
                const std::vector<Expr> outs{(*I)(x, e)};
                const auto C = compiled(outs, {x, e}, "wall extrusion");
                const auto R = per_node(outs, {x, e}, "wall extrusion");
                const ir::Program pc = ir::lower(*C, false);
                EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << pc.print();
                const int ks = static_cast<int>(pc.steps().size());
                expect_same(C, R, {&X, &a}, ks, what);
                expect_same(C, R, {&Xe, &ae}, ks, what + ", exterior values");
                // Derivatives where the node's are exact or of the active branch, with data derivatives.
                if (R->derivative_quality(1) != DerivativeQuality::Exact &&
                    R->derivative_quality(1) != DerivativeQuality::Piecewise)
                    continue;
                // No derivative in the data where the clip of the product correction reads owned values.
                if (c.o.bound != FaceBound::None && twisted) continue;
                const Form w = test::random_form(I->range());
                const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                    {C->tangent_operator({}, Linearization::Piecewise), R->tangent_operator({}, Linearization::Piecewise)},
                    {C->adjoint_operator({}, Linearization::Piecewise), R->adjoint_operator({}, Linearization::Piecewise)}};
                for (const bool ext : {false, true}) {
                    const Form& xa = ext ? Xe : X;
                    const Form& aa = ext ? ae : a;
                    const std::vector<std::vector<const Form*>> dargs{{&xa, &aa, &dX, &da}, {&xa, &aa, &w}};
                    for (std::size_t i = 0; i < pairs.size(); ++i) {
                        const auto& [Cd, Rd] = pairs[i];
                        const ir::Program pd = ir::lower(*Cd, false);
                        EXPECT_EQ(pd.opaque_steps(), 0) << what << "\n" << pd.print();
                        expect_same(Cd, Rd, dargs[i], static_cast<int>(pd.steps().size()),
                                    what + (i ? ", adjoint" : ", tangent") + (ext ? ", exterior values" : ""));
                    }
                }
                if (c.o.recon.epsilon_scale == EpsilonScale::Fixed || c.o.reconstruction == Reconstruction::Limited) {
                    // The Jacobian in the form, X a constant of the graph.
                    const Expr xc = Expr::constant(X.copy(), "X0");
                    const auto CJ = compiled({(*I)(xc, e)}, {e}, "wall extrusion in the form");
                    const auto RJ = per_node({(*I)(xc, e)}, {e}, "wall extrusion in the form");
                    const long before = ir::generated_assemblies();
                    Mat A = CJ->jacobian(a, Linearization::Piecewise)->assemble(MATAIJ);
                    EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", Jacobian";
                    Mat B = RJ->jacobian(a, Linearization::Piecewise)->assemble(MATAIJ);
                    expect_same_matrix(A, B, what + ", Jacobian");
                    MatDestroy(&A);
                    MatDestroy(&B);
                }
            }
        }
}

// The generated source of a compiled operator's evaluation kernels, from
// the cache path that explain() names ("" when it names none, e.g. of a
// linked one).
std::string generated_source(const ComposedOperator& G)
{
    const std::string e = G.explain();
    const auto b = e.find(".so)");
    if (b == std::string::npos) return "";
    const auto a = e.rfind('(', b);
    std::ifstream in(e.substr(a + 1, b - a - 1) + ".cpp");
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

TEST(Kernels, WallStatementsSplitOffAnInteriorBox)
{
    // Region splitting (G.6, host backends): a statement that reads wall
    // tables (the classes of the faces, the weights of the velocity samples)
    // or conditions of the walls gets a second body for the box where every
    // table holds its interior row and every point it reads is inside the
    // domain: the rows as constants, no conditions, no clamped loads. The
    // box is found at launch (from the tables, the extents), so on grids
    // large enough to have one the interior and the wall points both run,
    // on 1, 2 and 4 ranks.
    constexpr bool host = ir::host_kernels;
    for (int n = 2; n <= 3; ++n) {
        const PetscInt N = n == 2 ? 24 : 12;
        const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {false, false, n == 3},
                                               GridMapping::twisted_on_primal(), 3);
        const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
        const Form X = argument_form(XS, 0.4), h = positive_form(V);
        Form Xe = X.copy(), he = h.copy();
        (void)test::detail::give_exterior_values(Xe, 0.3);
        (void)test::detail::give_exterior_values(he, 0.7);
        for (const auto& scheme : {ExtrusionScheme::weno(5, WenoWeights::Z), ExtrusionScheme::limited(SlopeLimiter::MonotonizedCentral)}) {
            const std::string what = std::to_string(n) + "D, " + scheme->name();
            const auto I = InteriorProduct::create(XS, V, scheme);
            const Expr x = Expr::argument(XS, "X"), a = Expr::argument(V, "h");
            const auto C = compiled({(*I)(x, a)}, {x, a}, "interior box");
            const auto R = per_node({(*I)(x, a)}, {x, a}, "interior box");
            expect_same(C, R, {&X, &h}, 1, what);
            expect_same(C, R, {&Xe, &he}, 1, what + ", exterior values");
            const std::string src = generated_source(*C);
            if (host && !src.empty()) {
                EXPECT_NE(src.find("// interior box"), std::string::npos) << what;
                EXPECT_NE(src.find("declib_run("), std::string::npos) << what;
            }
            // d of the flux: the conditions of the walls on the flux read by d.
            const auto d = ExteriorDerivative::create(I->range());
            const auto Cd = compiled({(*d)((*I)(x, a))}, {x, a}, "interior box, d");
            const auto Rd = per_node({(*d)((*I)(x, a))}, {x, a}, "interior box, d");
            expect_same(Cd, Rd, {&X, &h}, kernel_count(*Cd), what + ", d of the flux");
        }
    }
}

TEST(Kernels, TransposesAtWallsKeepToTheirClass)
{
    // The transpose of the WENO5-Z flux in the density between walls, with
    // ghost layers for the flux alone: its partials are stored first. On
    // host backends their kernel has a loop for each wall class of the
    // faces. The partials in the exterior values are stored by a kernel of
    // their own, which runs only at densities that have such values: the
    // covector has some there, and none otherwise. Against the
    // node-by-node adjoint, on 1, 2 and 4 ranks.
    constexpr bool host = ir::host_kernels;
    for (int n = 1; n <= 3; ++n) {
        const PetscInt N = n == 1 ? 24 : n == 2 ? 16 : 10;
        const std::string what = std::to_string(n) + "D";
        const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {false, false, n == 3},
                                               GridMapping::straight_on_primal(), 3);
        const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
        const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5, WenoWeights::Z));
        const Expr x = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
        const auto C = compiled({(*I)(x, h)}, {x, h}, "wall transpose")->adjoint_operator({h}, Linearization::Piecewise);
        const auto R = per_node({(*I)(x, h)}, {x, h}, "wall transpose")->adjoint_operator({h}, Linearization::Piecewise);
        const Form X = argument_form(XS, 0.4), hf = positive_form(V), w = test::random_form(I->range());
        Form Xe = X.copy(), he = hf.copy();
        (void)test::detail::give_exterior_values(Xe, 0.3);
        (void)test::detail::give_exterior_values(he, 0.7);
        ASSERT_NE(C->explain().find("    stores "), std::string::npos) << what << "\n" << C->explain();
        expect_same(C, R, {&X, &hf, &w}, kernel_count(*C), what);
        expect_same(C, R, {&Xe, &he, &w}, kernel_count(*C), what + ", exterior values");
        expect_same(C, R, {&Xe, &hf, &w}, kernel_count(*C), what + ", exterior values of X");
        expect_same(C, R, {&X, &he, &w}, kernel_count(*C), what + ", exterior values of h");
        // At new densities, for which nothing is stored yet.
        std::array<long, 2> launches{};
        for (const bool exterior : {false, true}) {
            const Form at = exterior ? he.copy() : hf.copy();
            Form y = V->zeros();
            const long before = ir::kernel_launches();
            C->apply({&X, &at, &w}, {&y});
            launches[exterior] = ir::kernel_launches() - before;
            EXPECT_EQ(y.has_exterior_values(), exterior) << what;
        }
        EXPECT_LT(launches[0], launches[1]) << what;
        if (const std::string src = generated_source(*C); host && n > 1 && !src.empty()) {
            EXPECT_NE(src.find("wall_class == 1"), std::string::npos) << what;
        }
    }
}

TEST(Kernels, StoredPartialsStayWhileTheStateDoes)
{
    // The stored partials of a transpose do not depend on the vector it is
    // applied to, and stay in storage while nothing that they are computed
    // from changes: nor do the reductions they read (the scale of h in the
    // weights). An application at the same state starts one kernel, the
    // gather (and those of the graph's other nodes); the values are those of
    // an operator that starts afresh after every change of an input: its
    // values, its exterior values, and its place in the arguments. The state
    // of a value that the graph itself computes (the density e^h here) is that
    // of its arguments, though it is computed again.
    for (int n = 1; n <= 2; ++n)
        for (const bool periodic : {true, false})
            for (const bool inner : {false, true}) {
                const PetscInt N = n == 1 ? 24 : 12;
                const std::string what = std::to_string(n) + "D, " + (periodic ? "periodic" : "walls") +
                                         (inner ? ", a density of the graph" : "");
                const auto M = test::make_box_manifold(n, {N, N, 1}, {1.0, 0.7, 1.0}, {periodic, periodic, true},
                                                       GridMapping::straight_on_primal(), 3);
                const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
                const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5, WenoWeights::Z));
                const Expr x = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
                const Expr flux = (*I)(x, inner ? pointwise::exp(h) : h);
                const auto make = [&] {
                    return compiled({flux}, {x, h}, "kept partials")->adjoint_operator({h}, Linearization::Piecewise);
                };
                const auto C = make();
                ASSERT_NE(C->explain().find("    stores "), std::string::npos) << what << "\n" << C->explain();
                EXPECT_NE(C->explain().find("kept while the state stays the same"), std::string::npos)
                    << what << "\n" << C->explain();
                // The values of a density of the graph have no exterior values.
                EXPECT_EQ(C->explain().find("only for") != std::string::npos, !periodic && !inner)
                    << what << "\n" << C->explain();
                Form X = argument_form(XS, 0.4), hf = positive_form(V), other = positive_form(V);
                const auto launches_at = [&](const Form& at, const std::string& when) {
                    const Form w = test::random_form(I->range());
                    Form got = V->zeros(), ref = V->zeros();
                    const long before = ir::kernel_launches();
                    C->apply({&X, &at, &w}, {&got});
                    const long launches = ir::kernel_launches() - before;
                    make()->apply({&X, &at, &w}, {&ref});
                    EXPECT_LE(test::detail::full_norm(test::detail::full_diff(got, ref)),
                              tol * std::max<Real>(1, test::detail::full_norm(ref)))
                        << what << ", " << when;
                    return launches;
                };
                const long first = launches_at(hf, "first"), again = launches_at(hf, "again");
                EXPECT_LT(again, first) << what;
                EXPECT_LE(again, inner ? 3 : 1) << what << "\n" << C->explain();
                VecScale(hf.global_vec(), 1.25);
                EXPECT_EQ(launches_at(hf, "h changed"), first) << what;
                VecShift(X.global_vec(), 0.5);
                EXPECT_GT(launches_at(hf, "X changed"), again) << what;
                EXPECT_EQ(launches_at(hf, "again after X changed"), again) << what;
                EXPECT_EQ(launches_at(other, "another h"), first) << what;
                EXPECT_EQ(launches_at(hf, "the first h"), first) << what;
                if (periodic) continue;
                (void)test::detail::give_exterior_values(hf, 0.7);
                EXPECT_GT(launches_at(hf, "with exterior values"), again) << what;
                (void)launches_at(hf, "again with exterior values");
                hf.clear_exterior_values();
                EXPECT_GT(launches_at(hf, "without them"), again) << what;
            }
}

TEST(Kernels, DerivativesStoreTheirPartials)
{
    // The derivatives of the WENO5-Z flux in each input, and the transposed
    // one in X (which multiplies the values at a face by one partial there),
    // with their partials stored and without, against the node-by-node
    // derivative: on periodic grids and between walls, without exterior
    // values and with those of the state, of the direction, and of both; at
    // one state in several directions, and at states that change.
    for (int n = 1; n <= 3; ++n)
        for (const bool periodic : {true, false}) {
            if (n == 3 && periodic) continue;
            const PetscInt N = n == 1 ? 24 : n == 2 ? 12 : 10;
            const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {periodic, periodic, n == 3 || periodic},
                                                   GridMapping::straight_on_primal(), 3);
            const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
            const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5, WenoWeights::Z));
            const Expr x = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
            enum { InDensity, InVelocity, TransposedInVelocity };
            for (const int which : {InDensity, InVelocity, TransposedInVelocity}) {
                const bool in_h = which == InDensity, transposed = which == TransposedInVelocity;
                const std::string what = std::to_string(n) + "D, " + (periodic ? "periodic" : "walls") +
                                         (in_h ? ", in h" : transposed ? ", transposed in X" : ", in X");
                const std::vector<Expr> in{in_h ? h : x};
                const auto of = [&](const ComposedPtr& F) {
                    return transposed ? F->adjoint_operator(in, Linearization::Piecewise)
                                      : F->tangent_operator(in, Linearization::Piecewise);
                };
                const auto P = of(per_node({(*I)(x, h)}, {x, h}, "derivative"));
                const auto derivative = [&](const char* value) {
                    return std::pair{of(compiled({(*I)(x, h)}, {x, h}, "derivative")), std::make_unique<KeepPartials>(value)};
                };
                Form X = argument_form(XS, 0.4), hf = positive_form(V);
                const SpacePtr D = transposed ? I->range() : in_h ? V : XS, to = transposed ? XS : I->range();
                Form v = test::random_form(D);
                std::shared_ptr<const ComposedOperator> S, C;
                const auto same = [&](const std::string& when) {
                    Form a = to->zeros(), b = to->zeros(), c = to->zeros();
                    // The option is read at the first application.
                    if (!S) {
                        const auto [op, option] = derivative("true");
                        S = op;
                        S->apply({&X, &hf, &v}, {&a});
                    } else {
                        S->apply({&X, &hf, &v}, {&a});
                    }
                    if (!C) {
                        const auto [op, option] = derivative("false");
                        C = op;
                        C->apply({&X, &hf, &v}, {&b});
                    } else {
                        C->apply({&X, &hf, &v}, {&b});
                    }
                    P->apply({&X, &hf, &v}, {&c});
                    const Real scale = std::max<Real>(1, test::detail::full_norm(c));
                    EXPECT_LE(test::detail::full_norm(test::detail::full_diff(a, c)), 10 * tol * scale) << what << ", " << when;
                    EXPECT_LE(test::detail::full_norm(test::detail::full_diff(b, c)), 10 * tol * scale) << what << ", " << when;
                };
                same("first");
                ASSERT_NE(S->explain().find("first (kernel declib_partials_"), std::string::npos) << what << "\n" << S->explain();
                ASSERT_EQ(C->explain().find("first (kernel declib_partials_"), std::string::npos) << what;
                v = test::random_form(D);
                same("another direction");
                VecScale(hf.global_vec(), 1.25);
                same("h changed");
                VecShift(X.global_vec(), 0.5);
                same("X changed");
                if (periodic) continue;
                if (!transposed) (void)test::detail::give_exterior_values(v, 0.4);
                same("exterior values of the direction");
                (void)test::detail::give_exterior_values(hf, 0.7);
                same("exterior values of h and the direction");
                (void)test::detail::give_exterior_values(X, 0.3);
                same("exterior values of all");
                v.clear_exterior_values();
                same("exterior values of the state");
                hf.clear_exterior_values();
                X.clear_exterior_values();
                same("without exterior values again");
            }
        }
}

TEST(Kernels, RepeatedDerivativesReuseTheirPartials)
{
    // A derivative stores its partials at the first application at a state,
    // and the next ones there start the kernel that multiplies them by the
    // direction alone. As the derivative of a graph, and as the
    // linearization that an operator gives itself. Without the option every
    // application starts the same kernels.
    const auto M = test::make_box_manifold(2, {12, 12, 1}, {1.0, 0.7, 1.0}, {true, true, true},
                                           GridMapping::straight_on_primal(), 3);
    const auto XS = M->space(1, Orientation::Twisted), V = M->space(2, Orientation::Twisted);
    const auto scheme = ExtrusionScheme::weno(5, WenoWeights::Z);
    const Expr x = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
    // Its own operator: the node-by-node derivative applies that of the operator.
    const auto P = per_node({(*InteriorProduct::create(XS, V, scheme))(x, h)}, {x, h}, "reuse")
                       ->tangent_operator({h}, Linearization::Piecewise);
    const Form X = argument_form(XS, 0.4);
    Form hf = positive_form(V);
    for (const bool keep : {true, false}) {
        const KeepPartials option(keep ? "true" : "false");
        const auto I = InteriorProduct::create(XS, V, scheme);
        const auto T = compiled({(*I)(x, h)}, {x, h}, "reuse")->tangent_operator({h}, Linearization::Piecewise);
        const OpPtr J = I->piecewise_jacobian_right(X, hf);
        for (const bool graph : {true, false}) {
            const std::string what = std::string(graph ? "graph" : "linearization") + (keep ? "" : ", nothing kept");
            const auto launches = [&] {
                const Form v = test::random_form(V);
                Form a = I->range()->zeros(), b = I->range()->zeros();
                const long before = ir::kernel_launches();
                if (graph) T->apply({&X, &hf, &v}, {&a});
                else J->apply(v, a);
                const long n = ir::kernel_launches() - before;
                P->apply({&X, &hf, &v}, {&b});
                EXPECT_LE(test::diff_max(a, b), 10 * tol * std::max<Real>(1, b.norm_max())) << what;
                return n;
            };
            VecScale(hf.global_vec(), 1.01);
            const long first = launches(), again = launches();
            if (keep) EXPECT_GT(first, again) << what << ": stored at the first application";
            else EXPECT_EQ(first, again) << what;
            EXPECT_EQ(launches(), again) << what;
            VecScale(hf.global_vec(), 1.01);
            EXPECT_EQ(launches(), first) << what << ": a new state";
            EXPECT_EQ(launches(), again) << what;
        }
    }
}

TEST(Kernels, TransposedSecondDerivativesStoreTheirOwnPartials)
{
    // The transposed second derivative of a WENO flux is the derivative of
    // its transposed derivative, a node that stores partials itself, some for
    // the sums over the grid that its weights are scaled by. The step of the
    // second derivative computes those sums from the arguments, or from
    // temporaries of its own.
    for (const bool periodic : {true, false})
        for (const auto weights : {WenoWeights::JiangShu, WenoWeights::Z}) {
            const std::string what = std::string(periodic ? "periodic" : "walls") +
                                     (weights == WenoWeights::Z ? ", Z" : ", Jiang and Shu");
            const auto M = test::make_box_manifold(2, {12, 12, 1}, {1.0, 0.7, 1.0}, {periodic, periodic, true},
                                                   GridMapping::straight_on_primal(), 3);
            const auto XS = M->space(1, Orientation::Twisted), V = M->space(2, Orientation::Twisted);
            const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5, weights));
            const Form X = argument_form(XS, 0.4);
            const Expr h = Expr::argument(V, "h");
            const std::vector<Expr> y{(*I)(Expr::parameter(X), h)};
            const auto C = compiled(y, {h}, "second"), P = per_node(y, {h}, "second");
            const Form hf = positive_form(V), v = test::random_form(V), w = test::random_form(I->range());
            Form a = V->zeros(), b = V->zeros();
            const std::vector<const Form*> at{&hf}, along{&v}, with{&w};
            C->apply_second_derivative_transpose(at, along, with, std::vector<Form*>{&a}, Linearization::Piecewise);
            P->apply_second_derivative_transpose(at, along, with, std::vector<Form*>{&b}, Linearization::Piecewise);
            EXPECT_GT(b.norm_max(), 0) << what;
            EXPECT_LT(test::diff_max(a, b), 1e-10 * b.norm_max()) << what;
        }
}

TEST(Kernels, IndexFindsKernelsWithoutTheirSource)
{
    // The kernel cache has an index from the lowered program (ir::fingerprint()) to its kernels: a program it knows
    // runs without its source being written. Any change of the program, the schedule or the build gives another entry, and
    // an entry without its kernel does not count.
    const auto M = test::make_manifold(2, 6, false);
    const auto V0 = M->space(0, Orientation::Straight);
    const auto d0 = ExteriorDerivative::create(V0);
    const auto s1 = HodgeStar::create(d0->range());
    const Expr u = Expr::argument(V0, "u");
    const Form x = argument_form(V0, 0.2);
    const auto outs = [&](const Expr& du, double c, double power) {
        return std::vector<Expr>{(*s1)(du) + c * (*s1)((*d0)(pointwise::pow(u, power)))};
    };
    int rank = 0;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    const std::string dir = fresh_cache("index");
    const auto files = [&](const std::string& start) {
        std::vector<std::filesystem::path> out;
        MPI_Barrier(PETSC_COMM_WORLD);
        if (!std::filesystem::exists(dir)) return out;
        for (const auto& f : std::filesystem::directory_iterator(dir))
            if (f.path().filename().string().rfind(start, 0) == 0) out.push_back(f.path());
        MPI_Barrier(PETSC_COMM_WORLD);
        return out;
    };
    {
        ScopedEnv cache("DECLIB_KERNEL_CACHE", dir);
        // A flag of its own: no earlier run loaded these kernels.
        const std::string flags = ir::kernel_build().flags + " -DDECLIB_TEST_STAMP=" + dir.substr(dir.rfind('-') + 1);
        ScopedEnv stamp("DECLIB_KERNEL_FLAGS", flags);
        bool added = false; // the last run added an entry
        const auto runs = [&](double c, double power, const std::string& what, bool stored = false) {
            const Expr du = (*d0)(u);
            ComposedOptions o{Evaluation::Compiled};
            if (stored) o.schedule = {{du, Schedule::Materialize}};
            const auto C = ComposedOperator::create(outs(du, c, power), {u}, "index", o);
            // The kernels of C alone: d and the star, evaluated on their own below, have some too.
            const long before = ir::indexed_kernels();
            const std::size_t entries = files("index_").size();
            const int kernels = kernel_count(*C); // (compiles)
            const long found = ir::indexed_kernels() - before;
            EXPECT_LE(files("index_").size() - entries, 1u) << what;
            added = files("index_").size() > entries;
            expect_same(C, per_node(outs(du, c, power), {u}, "index"), {&x}, kernels, what);
            return found;
        };
        {
            const PetscOption use("-declib_kernels_index", "on");
            EXPECT_EQ(runs(0.125, 3, "first"), 0);
            EXPECT_TRUE(added);
            EXPECT_EQ(runs(0.125, 3, "again"), 1);
            EXPECT_FALSE(added);
            // A factor is a run-time scalar, an exponent a number of the code.
            EXPECT_EQ(runs(0.25, 3, "another factor"), 1);
            EXPECT_FALSE(added);
            EXPECT_EQ(runs(0.125, 5, "another exponent"), 0);
            EXPECT_TRUE(added);
            EXPECT_EQ(runs(0.125, 3, "another schedule", true), 0);
            EXPECT_TRUE(added);
            ScopedEnv other("DECLIB_KERNEL_FLAGS", flags + "1");
            EXPECT_EQ(runs(0.125, 3, "other flags"), 0);
            EXPECT_TRUE(added);
            EXPECT_EQ(runs(0.125, 3, "other flags, again"), 1);
        }
        {
            // The source written all the same and compared, as the weekly run does.
            const PetscOption use("-declib_kernels_index", "verify");
            EXPECT_EQ(runs(0.125, 3, "verified"), 1);
        }
        {
            const PetscOption use("-declib_kernels_index", "off");
            EXPECT_EQ(runs(0.5, 7, "without the index"), 0);
            EXPECT_FALSE(added);
            EXPECT_EQ(runs(0.5, 7, "without the index, again"), 0);
        }
    }
    MPI_Barrier(PETSC_COMM_WORLD);
    if (rank == 0) std::filesystem::remove_all(dir);
}

TEST(Kernels, PartialsBeyondWallsStayFinite)
{
    // The transposed second derivative of a mixing ratio's Lie derivative
    // with a ratio reference, in 1D between walls. The partials of the faces
    // beyond a wall are guarded, zero there, and so are their sums; the
    // reference's ratio, 0 / 0 at the cells beyond, must not multiply them.
    const PetscOption compiled_kernels("-declib_kernels", "compiled");
    const auto M = test::make_manifold(1, 16, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4);
    const auto XS = M->space(0, Orientation::Twisted), V = M->space(1, Orientation::Twisted);
    const Form X = test::random_form(XS), reference = test::random_form(V);
    const Form carrier = positive_form(V), reference_carrier = positive_form(V);
    const Form a = test::random_form(V), v = test::random_form(V), w = test::random_form(V);
    LieOptions options;
    options.mixing_ratio = MixingRatio{&carrier};
    options.reference = ReferenceState{&reference, ReferenceFace::Centered, &reference_carrier};
    const auto product = [&](const char* keep) {
        const KeepPartials option(keep);
        const auto L = LieDerivative::create(X, V, ExtrusionScheme::weno(5), options);
        Form z = V->zeros();
        L->apply_second_derivative_transpose(a, v, w, z);
        return z;
    };
    const Form stored = product("true"), direct = product("false");
    // (The largest entry of a vector passes over NaN; its 2-norm does not.)
    PetscReal norm = 0;
    PetscCallVoid(VecNorm(stored.global_vec(), NORM_2, &norm));
    EXPECT_TRUE(std::isfinite(norm)) << norm;
    EXPECT_GT(direct.norm_max(), 0);
    EXPECT_LT(test::diff_max(stored, direct), 1e-10 * direct.norm_max());
}

TEST(Kernels, FormulasThatRepeatAreFound)
{
    // The search of the emitter on graphs of its own: a polynomial at twelve
    // points, in two bodies, among sums that occur once. What the bodies
    // compute with calls of the formulas is what they compute without.
    using ir::FormulaGraph;
    using K = FormulaGraph::Kind;
    enum Op : int { Add = 0, Times = 1, Minus = 2, Number = 100 }; // Number + q: the number q
    constexpr int points = 6, degree = 40;
    std::vector<FormulaGraph> graphs(2);
    for (auto& g : graphs) {
        std::vector<int> number, x;
        for (int q = 0; q < degree; ++q) number.push_back(g.add(K::Literal, Number + q, {}, 0));
        for (int q = 0; q <= points; ++q) x.push_back(g.add(K::Input, 0, {}, 0));
        int sum = x[0];
        for (int p = 0; p < points; ++p) {
            const int d = g.add(K::Operation, Minus, {x[static_cast<std::size_t>(p) + 1], x[static_cast<std::size_t>(p)]}, 0);
            int y = d;
            for (int q = 0; q < degree; ++q)
                y = g.add(K::Operation, Add, {g.add(K::Operation, Times, {y, d}, 0), number[static_cast<std::size_t>(q)]}, 0);
            sum = g.add(K::Operation, Add, {sum, y}, 0);
        }
        g.used[static_cast<std::size_t>(sum)] = 1;
    }
    std::vector<std::vector<ir::FormulaCall>> calls;
    const auto formulas = ir::find_formulas(graphs, calls);
    ASSERT_FALSE(formulas.empty());
    ASSERT_EQ(calls.size(), graphs.size());

    const auto value = [](int op, double a, double b) {
        return op == Add ? a + b : op == Times ? a * b : op == Minus ? a - b : static_cast<double>(op - Number);
    };
    for (std::size_t g = 0; g < graphs.size(); ++g) {
        const FormulaGraph& G = graphs[g];
        const auto n = static_cast<std::size_t>(G.size());
        std::vector<double> plain(n, 0), shared(n, 0);
        std::vector<char> known(n, 0), in_call(n, 0);
        int inputs = 0, operations = 0;
        for (std::size_t v = 0; v < n; ++v) {
            const auto a = static_cast<std::size_t>(G.first[v]);
            if (G.kind[v] == K::Input)
                plain[v] = 0.1 * ++inputs * inputs;
            else if (G.kind[v] == K::Literal)
                plain[v] = value(G.op[v], 0, 0);
            else
                plain[v] = value(G.op[v], plain[static_cast<std::size_t>(G.from[a])], plain[static_cast<std::size_t>(G.from[a + 1])]);
            if (G.kind[v] != K::Operation) shared[v] = plain[v], known[v] = 1;
            operations += G.kind[v] == K::Operation;
        }
        std::size_t computed = 0;
        for (const auto& c : calls[g])
            for (int v : c.values) {
                EXPECT_FALSE(in_call[static_cast<std::size_t>(v)]) << "a value of two calls";
                in_call[static_cast<std::size_t>(v)] = 1;
                ++computed;
            }
        EXPECT_GT(2 * computed, static_cast<std::size_t>(operations));
        // The values and the calls in any order in which what they read is known.
        std::vector<char> written(calls[g].size(), 0);
        for (bool more = true; more;) {
            more = false;
            for (std::size_t v = 0; v < n; ++v) {
                const auto a = static_cast<std::size_t>(G.first[v]);
                if (known[v] || in_call[v]) continue;
                const auto p = static_cast<std::size_t>(G.from[a]), q = static_cast<std::size_t>(G.from[a + 1]);
                if (!known[p] || !known[q]) continue;
                shared[v] = value(G.op[v], shared[p], shared[q]);
                known[v] = more = true;
            }
            for (std::size_t c = 0; c < calls[g].size(); ++c) {
                const ir::FormulaCall& call = calls[g][c];
                if (written[c] || std::any_of(call.inputs.begin(), call.inputs.end(), [&](int v) { return !known[static_cast<std::size_t>(v)]; }))
                    continue;
                const ir::Formula& F = formulas[static_cast<std::size_t>(call.formula)];
                ASSERT_EQ(call.inputs.size(), static_cast<std::size_t>(F.inputs));
                ASSERT_EQ(call.results.size(), F.results.size());
                std::vector<double> y;
                for (const auto& v : F.values) {
                    double from[2] = {0, 0};
                    for (std::size_t q = 0; q < 2; ++q) {
                        const int r = v.from[q];
                        from[q] = r >= 0 ? y[static_cast<std::size_t>(r)]
                                  : -1 - r < F.inputs
                                      ? shared[static_cast<std::size_t>(call.inputs[static_cast<std::size_t>(-1 - r)])]
                                      : value(F.literals[static_cast<std::size_t>(-1 - r - F.inputs)], 0, 0);
                    }
                    y.push_back(value(v.op, from[0], from[1]));
                }
                for (std::size_t q = 0; q < F.results.size(); ++q) {
                    if (call.results[q] < 0) continue;
                    shared[static_cast<std::size_t>(call.results[q])] = y[static_cast<std::size_t>(F.results[q])];
                    known[static_cast<std::size_t>(call.results[q])] = 1;
                }
                written[c] = more = true;
            }
        }
        for (std::size_t v = 0; v < n; ++v)
            if (G.used[v]) {
                EXPECT_TRUE(known[v]);
                EXPECT_EQ(shared[v], plain[v]);
            }
    }
}

TEST(Kernels, FormulasThatRepeatAreFunctions)
{
    // The points next to walls run bodies with the same reconstruction many
    // times over (host backends): one function for each formula, called by
    // the bodies beside the interior boxes, while the boxes themselves keep
    // their code inline, where it vectorizes. Sources that stay long are cut
    // into files compiled at the same time. The values are those of the
    // node-by-node evaluation, with branches of limiters inside and around
    // the formulas, and data at the walls.
    constexpr bool host = ir::host_kernels;
    const auto M = test::make_box_manifold(3, {12, 12, 12}, {1.0, 0.7, 1.3}, {false, false, false},
                                           GridMapping::straight_on_primal(), 3);
    const auto XS = M->space(2, Orientation::Twisted), V = M->space(3, Orientation::Twisted);
    Form X = argument_form(XS, 0.4), h = positive_form(V);
    (void)test::detail::give_exterior_values(X, 0.3);
    (void)test::detail::give_exterior_values(h, 0.7);
    const Form dX = argument_form(XS, 0.9), dh = test::random_form(V), w = test::random_form(XS);
    bool files = false, sources = true; // (a kernel cache may hold the libraries alone)
    for (const auto& scheme : {ExtrusionScheme::weno(5, WenoWeights::Z), ExtrusionScheme::limited(SlopeLimiter::MonotonizedCentral)}) {
        const auto I = InteriorProduct::create(XS, V, scheme);
        const Expr x = Expr::argument(XS, "X"), a = Expr::argument(V, "h");
        const auto C = compiled({(*I)(x, a)}, {x, a}, "formulas");
        const auto R = per_node({(*I)(x, a)}, {x, a}, "formulas");
        const auto T = C->tangent_operator({}, Linearization::Piecewise), TR = R->tangent_operator({}, Linearization::Piecewise);
        expect_same(T, TR, {&X, &h, &dX, &dh}, kernel_count(*T), scheme->name() + ", tangent");
        const auto A = C->adjoint_operator({a}, Linearization::Piecewise), AR = R->adjoint_operator({a}, Linearization::Piecewise);
        expect_same(A, AR, {&X, &h, &w}, kernel_count(*A), scheme->name() + ", adjoint");
        for (const auto& G : {T, A}) {
            const std::string src = generated_source(*G);
            files = files || src.find("DECLIB_PART == 2") != std::string::npos;
            sources = sources && !src.empty();
            if (!host || src.empty() || scheme->name().find("weno") == std::string::npos) continue;
            const auto calls = [&](std::size_t from, std::size_t to) {
                int n = 0;
                for (std::size_t at = src.find(" g0(", from); at < to; at = src.find(" g0(", at + 1)) ++n;
                return n;
            };
            EXPECT_NE(src.find("DECLIB_FORMULA"), std::string::npos);
            EXPECT_GT(calls(0, src.size()), 2) << "one definition, several calls";
            for (std::size_t at = src.find("// interior box"); at != std::string::npos; at = src.find("// interior box", at + 1))
                EXPECT_EQ(calls(at, src.find("DECLIB_CALLS", at)), 0) << "a call in the main loop";
        }
    }
    if (host && sources) EXPECT_TRUE(files);
}

TEST(Kernels, StoredPartialsSplitOffAnInteriorBox)
{
    // The loops that store the partials of an adjoint (Step::stored) have an
    // interior box too: at walls with half cells (densities on the dual
    // complex) and ghost layers for the flux alone, the adjoint of the
    // WENO5-Z flux in the density against that of the tangent, on a grid
    // whose interior and wall points both run on 1, 2 and 4 ranks.
    constexpr bool host = ir::host_kernels;
    const auto M = test::make_box_manifold(2, {32, 24, 1}, {1.0, 0.7, 1.0}, {false, false, false},
                                           GridMapping::straight_on_primal(), 3);
    const auto XS = M->space(1, Orientation::Twisted), V = M->space(2, Orientation::Twisted);
    const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5, WenoWeights::Z));
    const Expr x = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
    const Form X = argument_form(XS, 0.4), hf = positive_form(V);
    const auto C = compiled({(*I)(x, h)}, {x, h}, "stored partials");
    const OpPtr J = I->piecewise_jacobian_right(X, hf);
    const Form v = test::random_form(V), w = test::random_form(I->range());
    Form Jv = I->range()->zeros(), JTw = V->zeros();
    J->apply(v, Jv);
    J->apply_transpose(w, JTw);
    const Scalar a = test::dot(w, Jv), b = test::dot(JTw, v);
    EXPECT_NEAR(a, b, 1e-12 * (1 + std::abs(a)));
    const auto A = C->adjoint_operator({h}, Linearization::Piecewise);
    Form g = V->zeros();
    A->apply({&X, &hf, &w}, {&g});
    g.axpy(-1.0, JTw);
    EXPECT_LT(g.norm2(), 1e-12 * (1 + JTw.norm2()));
    const std::string src = generated_source(*A);
    if (const auto at = src.find("void declib_partials_"); host && at != std::string::npos)
        EXPECT_NE(src.substr(at, src.find("void declib_group_", at) - at).find("// interior box"), std::string::npos);
    else if (host && !src.empty())
        ADD_FAILURE() << "the adjoint stores no partials\n" << A->explain();
}

TEST(Kernels, AdjointsWithLongDataPartsStoreTheirPartials)
{
    // The covector of a vector field has a data part on the cells beyond the walls. Written out, that of a WENO5 flux along a vector field in the cells with
    // fourth-order velocities takes tens of thousands of operations a cell there, so this adjoint stores its partials
    // (max_outside_nodes); with second-order velocities it is short, and a single application reads partials from
    // buffers. The compiled operators store them in both cases, to keep them between applications at one state. Both
    // against the nodes, and the transpose against the derivative.
    const auto M = test::make_box_manifold(2, {16, 14, 1}, {1.0, 0.7, 1.0}, {false, false, false},
                                           GridMapping::twisted_on_primal(), 3);
    const auto XS = M->space(FormType{0, Orientation::Straight, Bundle::tangent(2)}), V = M->space(2, Orientation::Twisted);
    const Form X = argument_form(XS, 0.4), hf = positive_form(V), v = test::random_form(XS);
    for (const int order : {2, 4}) {
        ExtrusionOptions o = ExtrusionScheme::weno(5)->options();
        o.velocity_order = order;
        const std::string what = "velocities of order " + std::to_string(order);
        const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
        const Expr x = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
        const auto C = compiled({(*I)(x, h)}, {x, h}, "flux"), R = per_node({(*I)(x, h)}, {x, h}, "flux");
        const auto A = C->adjoint_operator({x}, Linearization::Piecewise), B = R->adjoint_operator({x}, Linearization::Piecewise);
        const ir::Program once = ir::lower(*A, false), kept = ir::lower(*A, false, true);
        const auto stores = [](const ir::Program& p) {
            return std::any_of(p.steps().begin(), p.steps().end(), [](const auto& s) { return s.stored; });
        };
        EXPECT_EQ(stores(once), order == 4) << what << "\n" << A->explain();
        EXPECT_TRUE(stores(kept)) << what << "\n" << A->explain();
        EXPECT_NE(A->explain().find("    stores "), std::string::npos) << what << "\n" << A->explain();
        const Form w = test::random_form(I->range());
        expect_same(A, B, {&X, &hf, &w}, static_cast<int>(ir::lower(*A, false).steps().size()), what);
        Form g = XS->zeros(), Iv = I->range()->zeros();
        A->apply({&X, &hf, &w}, {&g});
        I->piecewise_jacobian_left(X, hf)->apply(v, Iv);
        const Scalar a = test::dot(w, Iv);
        EXPECT_NEAR(a, test::dot(g, v), 1e-11 * (1 + std::abs(a))) << what;
    }
}

TEST(Kernels, OptimizedKernelsFoldConstantsAndVectorize)
{
    // The tests compile kernels with -O0; the library's default is -O3 for the host's instruction set, with the
    // loops over a row marked independent and the wall loops of a long kernel in functions of their own. The value
    // of a WENO5-Z flux between walls and its adjoint in the density with those flags, against the nodes.
    if (!ir::host_kernels) GTEST_SKIP() << "host kernels";
    std::string flags = ir::kernel_build().flags;
    if (const auto at = flags.find("-O0"); at != std::string::npos) flags.replace(at, 3, "-O3");
    if (flags.find("native") == std::string::npos) flags += " -march=native";
    ScopedEnv env("DECLIB_KERNEL_FLAGS", flags);
    const auto M = test::make_box_manifold(2, {32, 24, 1}, {1.0, 0.7, 1.0}, {false, false, false},
                                           GridMapping::straight_on_primal(), 3);
    const auto XS = M->space(1, Orientation::Twisted), V = M->space(2, Orientation::Twisted);
    const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5, WenoWeights::Z));
    const Expr x = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
    const Form X = argument_form(XS, 0.4), hf = positive_form(V);
    const auto C = compiled({(*I)(x, h)}, {x, h}, "optimized"), R = per_node({(*I)(x, h)}, {x, h}, "optimized");
    expect_same(C, R, {&X, &hf}, 1, "value");
    const auto A = C->adjoint_operator({h}, Linearization::Piecewise), B = R->adjoint_operator({h}, Linearization::Piecewise);
    const Form w = test::random_form(I->range());
    Form g = V->zeros(), r = V->zeros();
    A->apply({&X, &hf, &w}, {&g});
    B->apply({&X, &hf, &w}, {&r});
    g.axpy(-1.0, r);
    EXPECT_LT(g.norm2(), 1e-12 * (1 + r.norm2()));
    // The wall classes are constants in the interior box: no condition on them is left there or anywhere.
    for (const std::string& src : {generated_source(*C), generated_source(*A)}) {
        if (src.empty()) return; // a kernel cache with the libraries alone: checked when they were compiled
        EXPECT_EQ(src.find("if (Scalar("), std::string::npos);
        EXPECT_EQ(src.find("= Scalar(1.0) * "), std::string::npos);
        EXPECT_NE(src.find("DECLIB_INDEPENDENT\n"), std::string::npos);
    }
    EXPECT_NE(generated_source(*A).find(ir::long_function), std::string::npos);
}

TEST(Kernels, UniformCoefficientsBecomeRunTimeScalars)
{
    // Coefficient structure (G.4): a coefficient with one value on every
    // point of a stratum (the measures of a uniform grid) is read as a
    // run-time scalar, so kernels divide by it once; on layouts whose
    // measures vary near walls it stays a field. When the coefficient
    // changes the launches set the scalar again, and refuse one that is no
    // longer uniform.
    for (const auto& g : test::grid_kinds) {
        // The diagonal star of 1-forms and 2-forms (bounded shifted layouts: measures that vary near the walls).
        const auto M = test::make_manifold(2, 8, g.periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 1,
                                           g.layout);
        const std::string what = test::grid_label(g.periodic, g.layout);
        for (int k = 1; k <= 2; ++k) {
            const auto V = M->space(k, Orientation::Straight);
            const auto S = HodgeStar::create(V);
            const Expr u = Expr::argument(V, "u");
            const Form x = argument_form(V, 0.3);
            const auto C = compiled({(*S)(u)}, {u}, "uniform");
            expect_same(C, per_node({(*S)(u)}, {u}, "uniform"), {&x}, 1, what + ", star of " + std::to_string(k) + "-forms");
            const std::string e = C->explain();
            if (g.periodic) EXPECT_NE(e.find("(uniform)"), std::string::npos) << what << "\n" << e;
            if (test::is_shifted(g.layout) && k == 1) // dual edges that vary near the walls
                EXPECT_EQ(e.find("(uniform)"), std::string::npos) << what << "\n" << e;
        }
    }
    {
        // The measures in the fourth-order centered extrusion, divided once.
        const auto M = test::make_manifold(2, 8, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
        const auto XS = M->space(1, Orientation::Twisted), V = M->space(2, Orientation::Twisted);
        const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::centered(4, 4));
        const Expr x = Expr::argument(XS, "X"), a = Expr::argument(V, "h");
        const Form X = argument_form(XS, 0.4), h = positive_form(V);
        const auto C = compiled({(*I)(x, a)}, {x, a}, "uniform");
        expect_same(C, per_node({(*I)(x, a)}, {x, a}, "uniform"), {&X, &h}, 1, "centered4");
        EXPECT_NE(C->explain().find("(uniform)"), std::string::npos) << C->explain();
    }
    // The diagonal star of 1-forms, its coefficient changed after the kernels were generated.
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(1, Orientation::Straight);
    const auto S = HodgeStar::create(V);
    const Expr u = Expr::argument(V, "u");
    const auto G = compiled({(*S)(u)}, {u}, "star");
    ir::Program p = ir::lower(*G);
    int coef = -1;
    for (std::size_t f = 0; f < p.fields().size(); ++f)
        if (p.fields()[f].role == ir::Role::Coefficient) coef = static_cast<int>(f);
    ASSERT_GE(coef, 0) << p.print();
    Vec c = p.field(coef).vec;
    PetscObjectReference(reinterpret_cast<PetscObject>(c));
    auto cp = ir::compile(std::move(p), PETSC_COMM_WORLD);
    EXPECT_GE(cp->program.uniform_scalar(coef, 1u, 0), 0) << cp->program.print();
    cp->ensure_step_kernels();
    const int node = cp->program.steps().front().node;
    const Form x = test::random_form(V);
    Form y1 = S->range()->zeros(), y2 = S->range()->zeros();
    ASSERT_TRUE(cp->run(node, {&x}, y1)) << cp->message;
    EXPECT_LT(test::diff_max(y1, (*S)(x)), 1e-14);
    VecScale(c, 2);
    ASSERT_TRUE(cp->run(node, {&x}, y2));
    VecScale(y1.global_vec(), 2);
    EXPECT_LT(test::diff_max(y2, y1), 1e-14);
    // A few values changed (in the middle of rank 0's values, owned ones among them; the vector may be a ghosted
    // local one): no longer uniform.
    int rank = 0;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    PetscScalar* cv = nullptr;
    PetscInt cn = 0;
    VecGetLocalSize(c, &cn);
    VecGetArray(c, &cv);
    if (rank == 0)
        for (PetscInt q = cn / 2; q < std::min(cn, cn / 2 + 8); ++q) cv[q] = 5.0;
    VecRestoreArray(c, &cv);
    EXPECT_THROW((void)cp->run(node, {&x}, y2), Error);
    VecDestroy(&c);
}

TEST(Kernels, BlockExtrusionsRunGeneratedKernels)
{
    // The extrusion on periodic block stencils (Block, Directional, Sector)
    // as generated kernels: the least-squares maps and indicator matrices as
    // tables the loops of the Dot nodes read, the weights as expressions.
    // Then, on Block stencils with a fixed epsilon, the tangent operators in
    // both arguments, every step compiled, against the node's exact
    // derivatives, and the generated assembly of the Jacobian in the form.
    // The adjoints of nonlinear weights stay the node's own (their gather
    // form recomputes the blocks of every face that reads a cell: megabytes
    // of code); the linear blocks' compile.
    struct Case {
        std::string name;
        ExtrusionOptions o;
    };
    std::vector<Case> cases;
    auto add = [&](std::string name, ExtrusionStencil st, Reconstruction r, int order, WenoWeights w,
                   EpsilonScale e) {
        ExtrusionOptions o;
        o.stencil = st;
        o.reconstruction = r;
        o.velocity_order = 4;
        if (r == Reconstruction::WENO || r == Reconstruction::TENO) {
            o.recon.order = order;
            o.recon.weights = w;
        }
        o.recon.epsilon_scale = e;
        cases.push_back({std::move(name), o});
    };
    const auto fixed = EpsilonScale::Fixed, mean = EpsilonScale::DomainMean;
    add("block weno5", ExtrusionStencil::Block, Reconstruction::WENO5, 5, WenoWeights::JiangShu, mean);
    add("block weno-z5 fixed", ExtrusionStencil::Block, Reconstruction::WENO, 5, WenoWeights::Z, fixed);
    add("block teno5 fixed", ExtrusionStencil::Block, Reconstruction::TENO, 5, WenoWeights::JiangShu, fixed);
    add("block weno3 fixed", ExtrusionStencil::Block, Reconstruction::WENO3, 3, WenoWeights::JiangShu, fixed);
    add("block centered", ExtrusionStencil::Block, Reconstruction::Centered, 2, WenoWeights::JiangShu, fixed);
    add("directional weno5", ExtrusionStencil::Directional, Reconstruction::WENO5, 5, WenoWeights::JiangShu, mean);
    add("sector teno5", ExtrusionStencil::Sector, Reconstruction::TENO, 5, WenoWeights::JiangShu, fixed);
    for (int n = 1; n <= 3; ++n) {
        const PetscInt N = n == 1 ? 24 : n == 2 ? 12 : 10; // at least six (five in 3D) cells per rank on 4 ranks
        const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {true, true, true},
                                               GridMapping::straight_on_primal(), n == 3 ? 5 : 6);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto Vn = M->space(n, Orientation::Twisted), V1 = M->space(1, Orientation::Straight);
        const Form X = argument_form(XS, 0.4), an = positive_form(Vn), a1 = argument_form(V1, 0.2);
        const Form dX = test::random_form(XS), d1 = test::random_form(V1);
        for (const auto& c : cases) {
            // In 3D only Block WENO5 compiles (the 3D block kernels take up to a minute).
            if (n == 3 && c.name != "block weno5") continue;
            const std::string what = std::to_string(n) + "D, " + c.name;
            const auto scheme = ExtrusionScheme::create(c.o);
            const auto In = InteriorProduct::create(XS, Vn, scheme), I1 = InteriorProduct::create(XS, V1, scheme);
            const Expr x = Expr::argument(XS, "X"), en = Expr::argument(Vn, "a"), e1 = Expr::argument(V1, "b");
            const std::vector<Expr> outs{(*In)(x, en), (*I1)(x, e1)};
            const auto C = compiled(outs, {x, en, e1}, "extrusions");
            const auto R = per_node(outs, {x, en, e1}, "extrusions");
            const ir::Program pc = ir::lower(*C, false);
            EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << C->explain();
            expect_same(C, R, {&X, &an, &a1}, static_cast<int>(pc.steps().size()), what);
            if (n == 3 || c.o.stencil != ExtrusionStencil::Block || c.o.recon.epsilon_scale != fixed) continue;

            // Derivatives of i_X beta on 1-forms (fixed epsilon: no reduction).
            const std::vector<Expr> ys{(*I1)(x, e1)};
            const auto CD = compiled(ys, {x, e1}, "extrusion");
            const auto RD = per_node(ys, {x, e1}, "extrusion");
            ASSERT_TRUE(RD->derivative_quality(1) == DerivativeQuality::Exact ||
                        RD->derivative_quality(1) == DerivativeQuality::Piecewise)
                << what;
            const Form w = test::random_form(I1->range());
            const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                {CD->tangent_operator({}, Linearization::Piecewise), RD->tangent_operator({}, Linearization::Piecewise)},
                {CD->adjoint_operator({}, Linearization::Piecewise), RD->adjoint_operator({}, Linearization::Piecewise)}};
            const std::vector<std::vector<const Form*>> dargs{{&X, &a1, &dX, &d1}, {&X, &a1, &w}};
            const bool linear = c.o.reconstruction == Reconstruction::Centered;
            for (std::size_t i = 0; i < pairs.size(); ++i) {
                const auto& [Cd, Rd] = pairs[i];
                const ir::Program pd = ir::lower(*Cd, false);
                if (i == 1 && !linear) {
                    // The adjoints in X and in the form: their partials stored first (stores_adjoint_partials()).
                    EXPECT_EQ(pd.opaque_steps(), 0) << what << "\n" << Cd->explain();
                    EXPECT_NE(Cd->explain().find("    stores "), std::string::npos) << what << "\n" << Cd->explain();
                }
                EXPECT_EQ(pd.opaque_steps(), 0) << what << "\n" << Cd->explain();
                expect_same(Cd, Rd, dargs[i], static_cast<int>(pd.steps().size()),
                            what + (i ? ", adjoint" : ", tangent"));
            }
            // The Jacobian in the form, X a constant of the graph.
            const Expr xc = Expr::constant(X.copy(), "X0");
            const auto CJ = compiled({(*I1)(xc, e1)}, {e1}, "extrusion in the form");
            const auto RJ = per_node({(*I1)(xc, e1)}, {e1}, "extrusion in the form");
            const long before = ir::generated_assemblies();
            Mat A = CJ->jacobian(a1, Linearization::Piecewise)->assemble(MATAIJ);
            EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", Jacobian";
            Mat B = RJ->jacobian(a1, Linearization::Piecewise)->assemble(MATAIJ);
            expect_same_matrix(A, B, what + ", Jacobian");
            MatDestroy(&A);
            MatDestroy(&B);
        }
    }
}

TEST(Kernels, LimitedBlockExtrusionsRunGeneratedKernels)
{
    // Limiters on periodic block stencils as generated kernels: Barth and
    // Jespersen's limited linear blocks (least-squares slopes as a table,
    // the limiter as branches), the face bound and an offset reference's
    // face values, a mixing ratio (the carrier on the same blocks; also with a
    // ratio reference). Then the tangent operators against the node's derivatives
    // where these are of the active branch, the adjoints (compiled for the
    // limited linear blocks; the node's own for nonlinear weights), and the
    // generated assembly of the Jacobian in the form.
    struct Case {
        std::string name;
        ExtrusionOptions o;
        bool reference = false, mixing = false;
        Real lower = -std::numeric_limits<Real>::infinity(), upper = std::numeric_limits<Real>::infinity();
    };
    std::vector<Case> cases;
    {
        ExtrusionOptions bj;
        bj.stencil = ExtrusionStencil::Block;
        bj.reconstruction = Reconstruction::Limited;
        bj.velocity_order = 4;
        cases.push_back({"block limited", bj});
        bj.bound = FaceBound::Positive;
        bj.bound_kappa = 1.5;
        cases.push_back({"block limited positive kappa", bj});
        ExtrusionOptions z = bj;
        z.reconstruction = Reconstruction::WENO;
        z.recon.order = 5;
        z.recon.weights = WenoWeights::Z;
        z.recon.epsilon_scale = EpsilonScale::Fixed;
        z.bound_kappa = 2;
        cases.push_back({"block weno-z5 fixed positive", z});
        cases.push_back({"block weno-z5 fixed positive offset", z, true});
        ExtrusionOptions m = z;
        m.ratio_bounds = RatioBounds::Relaxed;
        cases.push_back({"block weno-z5 fixed positive mixing relaxed", m, false, true, -2.0, 2.0});
        ExtrusionOptions l = bj;
        l.bound = FaceBound::None;
        cases.push_back({"block limited mixing", l, false, true});
        ExtrusionOptions dg;
        dg.stencil = ExtrusionStencil::Directional;
        dg.reconstruction = Reconstruction::WENO3;
        dg.velocity_order = 4;
        dg.ratio_bounds = RatioBounds::Global;
        cases.push_back({"directional weno3 mixing global", dg, false, true, -1.0, 1.5});
        cases.push_back({"block weno-z5 fixed positive mixing ratio reference", z, true, true, 0.2, 3.0});
    }
    for (int n = 1; n <= 3; ++n) {
        const PetscInt N = n == 1 ? 24 : n == 2 ? 12 : 10; // at least six (five in 3D) cells per rank on 4 ranks
        const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {true, true, true},
                                               GridMapping::straight_on_primal(), n == 3 ? 5 : 6);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto V = M->space(n, Orientation::Twisted);
        const Form X = argument_form(XS, 0.4), a = positive_form(V), ref = positive_form(V);
        const Form dX = test::random_form(XS), da = test::random_form(V);
        // Densities about the reference's, so that the bound acts on the total.
        Form dev = argument_form(V, 0.2);
        VecScale(dev.global_vec(), 0.3);
        // A carrier with a few nonpositive cells (dofs in [-0.2, 1.8] times the measures), and a positive one
        // for the ratio reference.
        Form rho = test::random_form(V);
        VecShift(rho.global_vec(), 0.8);
        VecPointwiseMult(rho.global_vec(), rho.global_vec(), pointwise::cell_measures(V).global_vec());
        const Form rho_p = positive_form(V), rref = positive_form(V), ma = argument_form(V, 0.2);
        for (const auto& c : cases) {
            // In 3D only the limited linear blocks (the 3D WENO blocks take up to a minute).
            if (n == 3 && c.name != "block limited") continue;
            const std::string what = std::to_string(n) + "D, " + c.name;
            const auto scheme = ExtrusionScheme::create(c.o);
            std::shared_ptr<const InteriorProduct> Iop;
            if (c.mixing) {
                const Form& r = c.reference ? rho_p : rho;
                const MixingRatio mr{&r, c.lower, c.upper};
                const ReferenceState rs{&rref, ReferenceFace::Centered, &r};
                Iop = c.reference ? InteriorProduct::create(XS, V, scheme, mr, rs)
                                  : InteriorProduct::create(XS, V, scheme, mr);
            } else {
                Iop = c.reference ? InteriorProduct::create(XS, V, scheme, ReferenceState{&ref})
                                  : InteriorProduct::create(XS, V, scheme);
            }
            const auto& I = Iop;
            const Form& alpha = c.mixing ? ma : c.reference ? dev : a;
            const Expr x = Expr::argument(XS, "X"), e = Expr::argument(V, "a");
            const std::vector<Expr> ys{(*I)(x, e)};
            const auto C = compiled(ys, {x, e}, "limited blocks");
            const auto R = per_node(ys, {x, e}, "limited blocks");
            const ir::Program pc = ir::lower(*C, false);
            EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << C->explain();
            expect_same(C, R, {&X, &alpha}, static_cast<int>(pc.steps().size()), what);
            if (n == 3 || (R->derivative_quality(1) != DerivativeQuality::Exact &&
                           R->derivative_quality(1) != DerivativeQuality::Piecewise))
                continue;
            const Form w = test::random_form(I->range());
            const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                {C->tangent_operator({}, Linearization::Piecewise), R->tangent_operator({}, Linearization::Piecewise)},
                {C->adjoint_operator({}, Linearization::Piecewise), R->adjoint_operator({}, Linearization::Piecewise)}};
            const std::vector<std::vector<const Form*>> dargs{{&X, &alpha, &dX, &da}, {&X, &alpha, &w}};
            const bool weights = c.o.reconstruction != Reconstruction::Limited;
            for (std::size_t i = 0; i < pairs.size(); ++i) {
                const auto& [Cd, Rd] = pairs[i];
                const ir::Program pd = ir::lower(*Cd, false);
                if (i == 1 && weights) {
                    // The adjoints in X and in the form: their partials stored first where they lower
                    // (stores_adjoint_partials()).
                    EXPECT_NE(Cd->explain().find("    stores "), std::string::npos) << what << "\n" << Cd->explain();
                    expect_same(Cd, Rd, dargs[i], static_cast<int>(pd.steps().size()) - pd.opaque_steps(),
                                what + ", adjoint");
                    continue;
                }
                EXPECT_EQ(pd.opaque_steps(), 0) << what << "\n" << Cd->explain();
                expect_same(Cd, Rd, dargs[i], static_cast<int>(pd.steps().size()),
                            what + (i ? ", adjoint" : ", tangent"));
            }
            const Expr xc = Expr::constant(X.copy(), "X0");
            const auto CJ = compiled({(*I)(xc, e)}, {e}, "limited blocks in the form");
            const auto RJ = per_node({(*I)(xc, e)}, {e}, "limited blocks in the form");
            const long before = ir::generated_assemblies();
            Mat A = CJ->jacobian(alpha, Linearization::Piecewise)->assemble(MATAIJ);
            // Dense through a domain-mean epsilon of the form's own densities: not a fixed stencil.
            EXPECT_EQ(CJ->has_dense_jacobian(), c.name == "directional weno3 mixing global") << what;
            EXPECT_EQ(ir::generated_assemblies() - before, CJ->has_dense_jacobian() ? 0 : 1) << what << ", Jacobian";
            Mat B = RJ->jacobian(alpha, Linearization::Piecewise)->assemble(MATAIJ);
            expect_same_matrix(A, B, what + ", Jacobian");
            MatDestroy(&A);
            MatDestroy(&B);
        }
    }
}

TEST(Kernels, FrozenExtrusionsRunGeneratedKernels)
{
    // The frozen extrusion node E(s, omega; w, beta; rho) (step 5d) and its
    // transposes in w and beta as generated kernels, in one graph: pencils
    // (the domain-mean epsilon a reduction over omega, a slope limiter, the
    // face bound), a mixing ratio with the carrier as an input, limited and
    // weighted blocks (the transposes of weighted blocks node by node). Then
    // the tangent and adjoint operators of the graph against the nodes'
    // derivatives where these are of the active branch, the generated
    // assembly of the value in beta, and frozen_apply() of an interior
    // product's linearizations (the Picard graph) lowered through the node.
    using Part = FrozenExtrusionPart;
    struct Case {
        std::string name;
        ExtrusionOptions o;
        bool mixing = false;
    };
    std::vector<Case> cases;
    {
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::WENO5;
        o.velocity_order = 4;
        cases.push_back({"weno5", o});
        o.reconstruction = Reconstruction::WENO;
        o.recon.order = 5;
        o.recon.weights = WenoWeights::Z;
        o.recon.epsilon_scale = EpsilonScale::Fixed;
        cases.push_back({"weno-z5 fixed", o});
        o.bound = FaceBound::Positive;
        cases.push_back({"weno-z5 fixed positive", o});
        o.ratio_bounds = RatioBounds::Relaxed;
        cases.push_back({"weno-z5 fixed positive mixing relaxed", o, true});
        ExtrusionOptions l;
        l.reconstruction = Reconstruction::Limited;
        cases.push_back({"mc", l});
        ExtrusionOptions b;
        b.stencil = ExtrusionStencil::Block;
        b.reconstruction = Reconstruction::Limited;
        b.velocity_order = 4;
        cases.push_back({"block limited", b});
        b.bound = FaceBound::Positive;
        b.bound_kappa = 1.5;
        cases.push_back({"block limited positive kappa", b});
        cases.push_back({"block limited positive kappa mixing", b, true});
        ExtrusionOptions w = b;
        w.reconstruction = Reconstruction::WENO;
        w.recon.order = 5;
        w.recon.weights = WenoWeights::Z;
        w.recon.epsilon_scale = EpsilonScale::Fixed;
        w.bound = FaceBound::None;
        cases.push_back({"block weno-z5 fixed", w});
    }
    for (int n = 1; n <= 2; ++n) {
        const PetscInt N = n == 1 ? 24 : 12; // at least six cells per rank on 4 ranks
        const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {true, true, true},
                                               GridMapping::straight_on_primal(), 6);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto V = M->space(n, Orientation::Twisted);
        const Form s = argument_form(XS, 0.4), w = argument_form(XS, 0.5), om = positive_form(V),
                   be = argument_form(V, 0.3);
        // A carrier with a few nonpositive cells (dofs in [-0.2, 1.8] times the measures).
        Form rho = test::random_form(V);
        VecShift(rho.global_vec(), 0.8);
        VecPointwiseMult(rho.global_vec(), rho.global_vec(), pointwise::cell_measures(V).global_vec());
        for (const auto& c : cases) {
            // 1D once; the limiters without a bound (and plain WENO-Z) are in the IR test (cold compiles).
            if ((n == 1 && c.name != "weno5") || c.name == "weno-z5 fixed" || c.name == "block limited") continue;
            // Limiters at the faces: the derivatives of the transposes stay the nodes' (too large to compile).
            const bool limits = c.mixing || c.o.bound != FaceBound::None;
            const std::string what = std::to_string(n) + "D, " + c.name;
            const auto scheme = ExtrusionScheme::create(c.o);
            const auto ip = std::static_pointer_cast<const InteriorProduct>(
                c.mixing ? InteriorProduct::create(XS, V, scheme, MixingRatio{&rho, -2.0, 2.0})
                         : InteriorProduct::create(XS, V, scheme));
            const bool weighted =
                c.o.stencil != ExtrusionStencil::Pencil && c.o.reconstruction != Reconstruction::Limited;
            const Expr es = Expr::argument(XS, "s"), eo = Expr::argument(V, "omega"), ew = Expr::argument(XS, "w"),
                       eb = Expr::argument(V, "beta"), ey = Expr::argument(ip->range(), "y"),
                       er = Expr::argument(V, "rho");
            auto node = [&](Part part, const Expr& a, const Expr& b) {
                std::vector<Expr> in{es, eo, a, b};
                if (c.mixing) in.push_back(er);
                return (*ip->frozen_extrusion(part))(in);
            };
            std::vector<Expr> ys{node(Part::Value, ew, eb)};
            if (!weighted) {
                ys.push_back(node(Part::TransposeInVelocity, eb, ey));
                ys.push_back(node(Part::TransposeInForm, ew, ey));
            }
            std::vector<Expr> args{es, eo, ew, eb, ey};
            if (c.mixing) args.push_back(er);
            const Form y = test::random_form(ip->range());
            std::vector<const Form*> x{&s, &om, &w, &be, &y};
            if (c.mixing) x.push_back(&rho);
            const auto C = compiled(ys, args, "frozen extrusions");
            const auto R = per_node(ys, args, "frozen extrusions");
            const ir::Program pc = ir::lower(*C, false);
            EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << C->explain();
            expect_same(C, R, x, static_cast<int>(pc.steps().size()), what);
            // The derivatives of the graph (of the value alone with limiters at the faces), where the nodes' are
            // exact or of the active branch.
            const std::vector<Expr> yd = limits ? std::vector<Expr>{ys[0]} : ys;
            const auto Cg = compiled(yd, args, "frozen extrusions"), Rg = per_node(yd, args, "frozen extrusions");
            const auto q = Rg->derivative_quality(1);
            EXPECT_TRUE(q == DerivativeQuality::Exact || q == DerivativeQuality::Piecewise)
                << what << ": derivative quality " << static_cast<int>(q);
            std::vector<Form> dx, wy;
            for (int i = 0; i < Rg->num_arguments(); ++i) dx.push_back(test::random_form(Rg->domain(i)));
            for (int i = 0; i < Rg->num_outputs(); ++i) wy.push_back(test::random_form(Rg->range(i)));
            std::vector<const Form*> targs = x, aargs = x;
            for (const auto& f : dx) targs.push_back(&f);
            for (const auto& f : wy) aargs.push_back(&f);
            const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                {Cg->tangent_operator({}, Linearization::Piecewise), Rg->tangent_operator({}, Linearization::Piecewise)},
                {Cg->adjoint_operator({}, Linearization::Piecewise), Rg->adjoint_operator({}, Linearization::Piecewise)}};
            for (std::size_t i = 0; i < pairs.size(); ++i) {
                const auto& [Cd, Rd] = pairs[i];
                const ir::Program pd = ir::lower(*Cd, false);
                const std::string wd = what + (i ? ", adjoint" : ", tangent");
                EXPECT_EQ(pd.opaque_steps(), 0) << wd << "\n" << Cd->explain();
                expect_same(Cd, Rd, i ? aargs : targs, static_cast<int>(pd.steps().size()), wd);
            }
            // The value in beta: generated assembly.
            const Expr sc = Expr::constant(s.copy(), "s0"), oc = Expr::constant(om.copy(), "omega0"),
                       wc = Expr::constant(w.copy(), "w0"), rc = Expr::constant(rho.copy(), "rho0");
            std::vector<Expr> in{sc, oc, wc, eb};
            if (c.mixing) in.push_back(rc);
            const Expr vb = (*ip->frozen_extrusion())(in);
            const auto CJ = compiled({vb}, {eb}, "frozen extrusion in beta");
            const auto RJ = per_node({vb}, {eb}, "frozen extrusion in beta");
            const long before = ir::generated_assemblies();
            Mat A = CJ->jacobian(be, Linearization::Piecewise)->assemble(MATAIJ);
            // Also with a domain-mean epsilon: its reduction reads the frozen omega, not beta.
            EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", assembly";
            Mat B = RJ->jacobian(be, Linearization::Piecewise)->assemble(MATAIJ);
            expect_same_matrix(A, B, what + ", assembly");
            MatDestroy(&A);
            MatDestroy(&B);
        }
        // frozen_apply() of the linearization and the velocity Jacobian of an interior product, and the
        // linearization's pairing adjoint: the Picard graph, lowered through the node.
        for (const char* name : {"weno5", "weno-z5 fixed"}) {
            const std::string what = std::to_string(n) + "D, frozen_apply " + name;
            ExtrusionOptions o;
            o.reconstruction = Reconstruction::WENO;
            o.recon.order = 5;
            o.recon.weights = std::string(name) == "weno5" ? WenoWeights::JiangShu : WenoWeights::Z;
            o.recon.epsilon_scale = std::string(name) == "weno5" ? EpsilonScale::DomainMean : EpsilonScale::Fixed;
            const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
            Form Xc = XS->zeros(), ac = V->zeros();
            const Expr X = Expr::argument(XS, "X"), a = Expr::argument(V, "alpha"), b = Expr::argument(V, "b");
            const Expr wv = Expr::argument(XS, "w");
            const OpPtr L = ip->linearization(Xc, ac), A = ip->approximate_jacobian_left(Xc, ac);
            const OpPtr Ld = L->pairing_adjoint();
            const Expr yd = Expr::argument(Ld->domain(), "y");
            const std::vector<std::pair<Form*, Expr>> coef = {{&Xc, X}, {&ac, a}};
            const std::vector<Expr> ys{frozen_apply(L, coef, b), frozen_apply(A, coef, wv), frozen_apply(Ld, coef, yd)};
            const std::vector<Expr> args{X, a, b, wv, yd};
            const Form yv = test::random_form(Ld->domain());
            const std::vector<const Form*> x{&s, &om, &be, &w, &yv};
            const auto C = compiled(ys, args, "picard");
            const auto R = per_node(ys, args, "picard");
            const ir::Program pc = ir::lower(*C, false);
            EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << C->explain();
            expect_same(C, R, x, static_cast<int>(pc.steps().size()), what);
        }
    }
}

TEST(Kernels, LieDerivativesRunGeneratedKernels)
{
    // L_X alpha (step 5d, second part) as one generated kernel, the graph of
    // LieDerivative inlined (d i_X alpha + i_X d alpha and the fiber terms):
    // n-forms with WENO-Z, 1-forms with the domain-mean epsilon (a reduce
    // kernel), momentum densities with the adjoint fiber term, vector
    // 0-forms with the gradient fiber term; inside an explicit step
    // alpha - dt L_X alpha. Then the tangent and adjoint operators where the
    // node's derivatives are exact or of the active branch, the generated
    // assembly of the Jacobian, SkewLieDerivative, and frozen_apply() of the
    // velocity Jacobian.
    const int n = 2;
    const PetscInt N = 12;
    // The transposes in the adjoint fiber term read twice as far as the extrusion.
    const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {true, true, true},
                                           GridMapping::straight_on_primal(), 6);
    const auto V = M->space(FormType{n, Orientation::Twisted, Bundle::cotangent(n, Orientation::Straight)});
    const auto U = V->dual_space();
    const auto F = M->space(n - 1, Orientation::Twisted);
    const auto Vn = M->space(n, Orientation::Twisted);
    ExtrusionOptions wz;
    wz.reconstruction = Reconstruction::WENO;
    wz.recon.order = 5;
    wz.recon.weights = WenoWeights::Z;
    wz.recon.epsilon_scale = EpsilonScale::Fixed;
    wz.velocity_order = 4;
    ExtrusionOptions w5;
    w5.reconstruction = Reconstruction::WENO5;
    ExtrusionOptions up;
    up.reconstruction = Reconstruction::Upwind;
    LieOptions adjoint;
    adjoint.fiber = LieFiber::Adjoint;
    struct Case {
        std::string name;
        SpacePtr space, XS;
        ExtrusionOptions o;
        LieOptions options;
        bool reductions = false;
    };
    const std::vector<Case> cases{
        {"density, weno-z5", Vn, F, wz, {}},
        {"1-form, weno5", M->space(1, Orientation::Straight), U, w5, {}, true},
        {"momentum, adjoint fiber, centered", V, U, ExtrusionOptions{}, adjoint},
        {"vector 0-form, upwind", M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)}), U, up, {}},
    };
    for (const auto& c : cases) {
        const std::string what = "2D, " + c.name;
        const auto scheme = ExtrusionScheme::create(c.o);
        Form X = argument_form(c.XS, 0.4);
        const Form alpha = positive_form(c.space);
        const auto L = LieDerivative::create(X, c.space, scheme, c.options);
        const Expr a = Expr::argument(c.space, "alpha");
        const std::vector<Expr> ys{a - 0.1 * (*L)(a)};
        const auto C = compiled(ys, {a}, "lie step"), R = per_node(ys, {a}, "lie step");
        const ir::Program pc = ir::lower(*C, false);
        EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << C->explain();
        expect_same(C, R, {&alpha}, static_cast<int>(pc.steps().size()), what);
        const auto q = R->derivative_quality(1);
        if (q == DerivativeQuality::Exact || q == DerivativeQuality::Piecewise) {
            const Form da = test::random_form(c.space), wy = test::random_form(c.space);
            const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                {C->tangent_operator({}, Linearization::Piecewise), R->tangent_operator({}, Linearization::Piecewise)},
                {C->adjoint_operator({}, Linearization::Piecewise), R->adjoint_operator({}, Linearization::Piecewise)}};
            for (std::size_t i = 0; i < pairs.size(); ++i) {
                const auto& [Cd, Rd] = pairs[i];
                const ir::Program pd = ir::lower(*Cd, false);
                const std::string wd = what + (i ? ", adjoint" : ", tangent");
                EXPECT_EQ(pd.opaque_steps(), 0) << wd << "\n" << Cd->explain();
                expect_same(Cd, Rd, {&alpha, i ? &wy : &da}, static_cast<int>(pd.steps().size()), wd);
            }
            // The Jacobian in alpha: generated assembly (not with a reduction: not a fixed stencil).
            const long before = ir::generated_assemblies();
            Mat A = C->jacobian(alpha, Linearization::Piecewise)->assemble(MATAIJ);
            EXPECT_EQ(ir::generated_assemblies() - before, c.reductions ? 0 : 1) << what << ", assembly";
            Mat B = R->jacobian(alpha, Linearization::Piecewise)->assemble(MATAIJ);
            expect_same_matrix(A, B, what + ", assembly");
            MatDestroy(&A);
            MatDestroy(&B);
        } else {
            // The domain-mean epsilon of WENO5 (its chain rule is not part of the interior product's derivative).
            EXPECT_TRUE(c.reductions) << what << ": derivative quality " << static_cast<int>(q);
        }
        // frozen_apply() of the velocity Jacobian at (X, alpha): the fiber terms and the frozen extrusions
        // of its interior products, lowered.
        if (c.options.fiber == LieFiber::Gradient) {
            Form ac = c.space->zeros();
            const OpPtr J = L->vector_field_jacobian(ac);
            const Expr ex = Expr::argument(c.XS, "X"), ea = Expr::argument(c.space, "alpha"),
                       ew = Expr::argument(c.XS, "w");
            const std::vector<std::pair<Form*, Expr>> coef = {{&X, ex}, {&ac, ea}};
            const std::vector<Expr> yj{frozen_apply(J, coef, ew)};
            const Form wv = argument_form(c.XS, 0.6);
            const auto CJ = compiled(yj, {ex, ea, ew}, "velocity jacobian");
            const auto RJ = per_node(yj, {ex, ea, ew}, "velocity jacobian");
            const ir::Program pj = ir::lower(*CJ, false);
            EXPECT_EQ(pj.opaque_steps(), 0) << what << ", velocity Jacobian\n" << CJ->explain();
            expect_same(CJ, RJ, {&X, &alpha, &wv}, static_cast<int>(pj.steps().size()), what + ", velocity Jacobian");
        }
    }
    // SkewLieDerivative (linear): the expansion of its terms, and its generated assembly.
    for (int k = 0; k <= n; ++k) {
        const std::string what = "2D, SkewLieDerivative of " + std::to_string(k) + "-forms";
        const auto S0 = M->space(k, Orientation::Straight);
        const Form X = argument_form(U, 0.4), alpha = positive_form(S0);
        const auto S = SkewLieDerivative::create(X, S0, ExtrusionScheme::centered());
        const Expr a = Expr::argument(S0, "alpha");
        const auto C = compiled({(*S)(a)}, {a}, "skew"), R = per_node({(*S)(a)}, {a}, "skew");
        const ir::Program pc = ir::lower(*C, false);
        EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << C->explain();
        expect_same(C, R, {&alpha}, static_cast<int>(pc.steps().size()), what);
        const long before = ir::generated_assemblies();
        Mat A = C->jacobian(alpha, Linearization::Exact)->assemble(MATAIJ);
        EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", assembly";
        Mat B = R->jacobian(alpha, Linearization::Exact)->assemble(MATAIJ);
        expect_same_matrix(A, B, what + ", assembly");
        MatDestroy(&A);
        MatDestroy(&B);
    }
}

TEST(Kernels, BoundaryDataNodesRunGeneratedKernels)
{
    // The boundary data nodes (step 5d) as generated kernels on a bounded 2D
    // grid: with_exterior_values, with_natural_values under d, constant
    // with_boundary_values, sums that carry the data, their tangent and
    // adjoint operators; impose_inflow with its derivatives and the
    // generated assembly of its Jacobian. The exterior values are written
    // by the kernels (Region::Kind::Exterior) and agree with the
    // node-by-node evaluation, as do the natural data.
    const int n = 2;
    const FormFunction smooth = [](std::span<const Real> x, std::span<Scalar> out) {
        out[0] = 0.3 + std::sin(1.3 * x[0] + 0.2) + std::sin(1.3 * x[1] + 0.4);
    };
    const auto M = test::make_manifold(n, 8, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
    for (const Orientation o : {Orientation::Straight, Orientation::Twisted}) {
        const auto V0 = M->space(0, o);
        const bool dual = V0->cells().complex == Complex::Dual;
        const std::string what = std::string("2D, ") + (dual ? "dual" : "primal") + " 0-forms";
        const auto V = dual ? V0->with_natural({NaturalCondition{.region = BoundaryRegion::all(), .value = smooth}})
                            : V0;
        const Expr x = Expr::argument(V, "x"), e = Expr::argument(V, "e");
        const Expr we = with_exterior_values(x, e);
        std::vector<Expr> ys{we, we + valuewise::multiply(x, x), 2.0 * we - e};
        if (dual) {
            const auto d = ExteriorDerivative::create(V);
            const Form gb = test::random_form(V->boundary_space());
            ys.push_back((*d)(with_natural_values(x)));
            ys.push_back((*d)(with_boundary_values(x, Expr::constant(gb.copy(), "g"))));
        }
        const auto C = compiled(ys, {x, e}, "boundary data"), R = per_node(ys, {x, e}, "boundary data");
        Form xv = argument_form(V, 0.3), ev = test::random_form(V);
        (void)test::detail::give_exterior_values(ev, 0.9);
        const ir::Program pc = ir::lower(*C, false);
        EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << C->explain();
        expect_same(C, R, {&xv, &ev}, static_cast<int>(pc.steps().size()), what);
        EXPECT_NE(C->explain().find("exterior values, for p in the ghosted box"), std::string::npos) << what;
        // Without data: the exterior values are cleared, as node by node.
        const Form plain = test::random_form(V);
        expect_same(C, R, {&plain, &plain}, static_cast<int>(pc.steps().size()), what + ", no data");
        // The derivatives of with_exterior_values and the sum.
        const std::vector<Expr> yd{we, we + valuewise::multiply(x, x)};
        const auto Cd = compiled(yd, {x, e}, "data derivatives"), Rd = per_node(yd, {x, e}, "data derivatives");
        Form dx = argument_form(V, 0.5), de = test::random_form(V), w0 = argument_form(V, 1.1), w1 = argument_form(V, 1.3);
        (void)test::detail::give_exterior_values(de, 0.4);
        (void)test::detail::give_exterior_values(w0, 0.6);
        const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{{Cd->tangent_operator(), Rd->tangent_operator()},
                                                                     {Cd->adjoint_operator(), Rd->adjoint_operator()}};
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            const auto& [Ct, Rt] = pairs[i];
            const ir::Program pd = ir::lower(*Ct, false);
            const std::string wd = what + (i ? ", adjoint" : ", tangent");
            EXPECT_EQ(pd.opaque_steps(), 0) << wd << "\n" << Ct->explain();
            if (i == 0)
                expect_same(Ct, Rt, {&xv, &ev, &dx, &de}, static_cast<int>(pd.steps().size()), wd);
            else
                expect_same(Ct, Rt, {&xv, &ev, &w0, &w1}, static_cast<int>(pd.steps().size()), wd);
        }
    }
    // impose_inflow on primal 0-forms, with the inflow data of a parameter.
    auto V = M->space(0, Orientation::Straight);
    if (V->cells().complex != Complex::Primal) V = M->space(0, Orientation::Twisted);
    const auto XS = M->space(n - 1, Orientation::Twisted);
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
    const std::vector<Expr> yi{impose_inflow(L, with_exterior_values(a, Expr::parameter(data, "data")))};
    const auto C = compiled(yi, {a}, "inflow"), R = per_node(yi, {a}, "inflow");
    const Form av = argument_form(V, 0.2), da = test::random_form(V);
    Form wa = test::random_form(V);
    (void)test::detail::give_exterior_values(wa, 0.6);
    const ir::Program pc = ir::lower(*C, false);
    EXPECT_EQ(pc.opaque_steps(), 0) << "impose_inflow\n" << C->explain();
    expect_same(C, R, {&av}, static_cast<int>(pc.steps().size()), "impose_inflow");
    expect_same(C->tangent_operator(), R->tangent_operator(), {&av, &da},
                static_cast<int>(ir::lower(*C->tangent_operator(), false).steps().size()), "impose_inflow, tangent");
    expect_same(C->adjoint_operator(), R->adjoint_operator(), {&av, &wa},
                static_cast<int>(ir::lower(*C->adjoint_operator(), false).steps().size()), "impose_inflow, adjoint");
    // The generated assembly of its Jacobian: diag(1 - m), the inflow data a constant part.
    const long before = ir::generated_assemblies();
    Mat A = C->jacobian(av)->assemble(MATAIJ);
    EXPECT_EQ(ir::generated_assemblies() - before, 1) << "impose_inflow, assembly";
    Mat B = R->jacobian(av)->assemble(MATAIJ);
    expect_same_matrix(A, B, "impose_inflow, assembly");
    MatDestroy(&A);
    MatDestroy(&B);
}

TEST(Kernels, BoundaryFormsRunGeneratedKernels)
{
    // Forms on the boundary as fields on the grid: the trace and the natural data of a form, d, the diagonal star and
    // the mean on the boundary, value-wise maps there (a quotient, whose denominator is zero away from the boundary),
    // and with_boundary_values with those values as data. Their derivative graphs run compiled too, with the transpose
    // of natural data whose corners are derived from the faces (0-forms and 1-forms in 3D and 0-forms in 2D where two
    // walls meet).
    struct Case {
        int n;
        std::array<bool, 3> periodic;
    };
    for (const Case& c : {Case{1, {false, false, false}}, Case{2, {false, false, false}}, Case{2, {false, true, true}},
                          Case{2, {true, false, true}}, Case{3, {false, false, false}}, Case{3, {true, false, true}}})
        for (const auto& m : mappings) {
            const int walls = static_cast<int>(std::count(c.periodic.begin(), c.periodic.begin() + c.n, false));
            // (The transpose of derived corners reads the cotangent two cells away.)
            const auto M = test::make_box_manifold(c.n, {8, 6, 4}, {1.0, 0.7, 1.3}, c.periodic, m, walls >= 2 ? 2 : 1);
            for (int k = 0; k < std::max(1, c.n - 1); ++k)
                for (const Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                    const auto V = M->space(k, o);
                    const auto B = V->boundary_space();
                    const bool dual = V->cells().complex == Complex::Dual;
                    const std::string what = std::to_string(c.n) + "D, " + std::to_string(walls) + " axes with walls, " +
                                             (dual ? "dual " : "primal ") + std::to_string(k) + "-form";
                    const Expr x = Expr::argument(V, "x"), y = Expr::argument(V, "y"), g = Expr::argument(B, "g");
                    const Expr bx = boundary_values(x), by = boundary_values(y);
                    const Expr h = 0.7 * bx + valuewise::divide(by, valuewise::multiply(g, g)) - g;
                    std::vector<Expr> ys{h, (*BoundaryHodgeStar::create(B))(h)};
                    if (k <= c.n - 2) ys.push_back((*BoundaryExteriorDerivative::create(B))(bx));
                    if (k == 0 && c.n >= 2) ys.push_back((*BoundaryMean::create(B))(h));
                    if (dual) ys.push_back((*ExteriorDerivative::create(V))(with_boundary_values(x, h)));
                    // Diagonals with values on the walls only: a given one, and the signs in the gradient of a pairing.
                    ys.push_back((*diagonal(positive_boundary_form(B)))(h));
                    const Expr q = Expr::argument(B->dual_space(), "q");
                    ys.push_back(ComposedFunctional::create(pair(h, q), {x, y, g, q})->gradient_expression(3));
                    const auto C = compiled(ys, {x, y, g}, "boundary forms"), R = per_node(ys, {x, y, g}, "boundary forms");
                    const Form xv = argument_form(V, 0.3), yv = argument_form(V, 0.8);
                    const Form gv = positive_boundary_form(B);
                    const auto steps = [&](const ComposedPtr& G, const std::string& w) {
                        const ir::Program p = ir::lower(*G, false);
                        EXPECT_EQ(p.opaque_steps(), 0) << w << "\n" << G->explain();
                        return static_cast<int>(p.steps().size());
                    };
                    expect_same(C, R, {&xv, &yv, &gv}, steps(C, what), what);
                    const auto Ct = C->tangent_operator(), Rt = R->tangent_operator();
                    const Form dx = argument_form(V, 0.5), dy = argument_form(V, 1.7), dg = test::random_form(B);
                    expect_same(Ct, Rt, {&xv, &yv, &gv, &dx, &dy, &dg}, steps(Ct, what + ", tangent"), what + ", tangent");
                    const auto Ca = C->adjoint_operator(), Ra = R->adjoint_operator();
                    std::vector<Form> w;
                    for (int i = 0; i < C->num_outputs(); ++i)
                        w.push_back(C->range(i)->is_boundary() ? test::random_form(C->range(i)) : argument_form(C->range(i), 0.2 + i));
                    std::vector<const Form*> in{&xv, &yv, &gv};
                    for (const Form& f : w) in.push_back(&f);
                    expect_same(Ca, Ra, in, steps(Ca, what + ", adjoint"), what + ", adjoint");
                }
        }
}

TEST(Kernels, StepsThatReadDataJoinTheirKernel)
{
    // Steps that read data outside the domain of values that the same kernel computes: natural data given by a form on
    // the boundary, their corner cells derived from the faces and the owned values, passed on by a sum, read by d and by
    // a cup product with its own data; exterior values passed on. One kernel computes the graph, with the values and
    // data of the node-by-node evaluation, and so do its derivative operators; evaluations that keep every node's value
    // run the steps by themselves. Device kernels, which recompute instead of keeping rows, may take two.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const bool channel : {false, true}) {
                if (channel && n == 1) continue;
                const std::string what = std::to_string(n) + "D, " + test::mapping_name(m) + (channel ? ", channel" : "");
                const auto M = test::make_box_manifold(n, {n == 1 ? 16 : 8, 6, 6}, {1.0, 0.7, 1.3}, {false, channel, channel}, m, 3);
                const auto o = m == GridMapping::straight_on_primal() ? Orientation::Twisted : Orientation::Straight;
                const auto V = M->space(0, o);
                ASSERT_EQ(V->cells().complex, Complex::Dual);
                const Expr x = Expr::argument(V, "x"), e = Expr::argument(V, "e"), g = Expr::argument(V->boundary_space(), "g");
                const auto d = ExteriorDerivative::create(V);
                const Expr y = with_boundary_values(2.0 * x, 0.5 * boundary_values(x) + g);
                const Expr z = 0.5 * y + x - 3.0 * with_exterior_values(y, e);
                const Expr dz = (*d)(z);
                std::vector<Expr> ys{dz, (*HodgeStar::create(d->range()))(dz + (*d)(y))};
                const auto C = compiled(ys, {x, e, g}, "data"), R = per_node(ys, {x, e, g}, "data");
                const Form xv = argument_form(V, 0.3), gv = positive_boundary_form(V->boundary_space());
                Form ev = argument_form(V, 0.8);
                ev.set_exterior_values(argument_form(V, 1.1));
                const auto steps = [&](const ComposedPtr& G) { return static_cast<int>(ir::lower(*G, false).steps().size()); };
                expect_same(C, R, {&xv, &ev, &gv}, steps(C), what);
                if (ir::host_kernels)
                    EXPECT_NE(C->explain().find("groups: 1\n"), std::string::npos) << what << "\n" << C->explain();
                // The value with its data as an output, the cells where walls meet too.
                ys.push_back(z);
                const auto Cz = compiled(ys, {x, e, g}, "data out"), Rz = per_node(ys, {x, e, g}, "data out");
                expect_same(Cz, Rz, {&xv, &ev, &gv}, steps(Cz), what + ", data out");
                if (ir::host_kernels)
                    EXPECT_NE(Cz->explain().find("groups: 1\n"), std::string::npos) << what << "\n" << Cz->explain();
                const Form dx = argument_form(V, 0.5), de = argument_form(V, 1.7), dg = test::random_form(V->boundary_space());
                expect_same(Cz->tangent_operator(), Rz->tangent_operator(), {&xv, &ev, &gv, &dx, &de, &dg},
                            steps(Cz->tangent_operator()), what + ", tangent");
                std::vector<Form> w;
                for (int i = 0; i < Cz->num_outputs(); ++i) w.push_back(argument_form(Cz->range(i), 0.2 + i));
                std::vector<const Form*> in{&xv, &ev, &gv};
                for (const Form& f : w) in.push_back(&f);
                expect_same(Cz->adjoint_operator(), Rz->adjoint_operator(), in, steps(Cz->adjoint_operator()), what + ", adjoint");
                // The graph squared, whose linearization keeps the values of its nodes.
                const Expr s = valuewise::multiply(dz, dz);
                const auto Cs = compiled({s}, {x, e, g}, "squared"), Rs = per_node({s}, {x, e, g}, "squared");
                const std::vector<const Form*> at{&xv, &ev, &gv};
                expect_same(Cs, Rs, at, steps(Cs), what + ", squared");
                expect_same(Cs->tangent_operator(), Rs->tangent_operator(), {&xv, &ev, &gv, &dx, &de, &dg},
                            steps(Cs->tangent_operator()), what + ", squared, tangent");
                const auto Jc = Cs->jacobian(at, 0), Jr = Rs->jacobian(at, 0);
                const Form a = (*Jc)(dx), b = (*Jr)(dx);
                EXPECT_LE(test::diff_max(a, b), tol * std::max<Real>(1, b.norm_max())) << what << ", jacobian";
            }
}

TEST(Kernels, ExteriorValuesInTheGhostLayersTakeStoredValues)
{
    // The derivatives of the transport of a 0-form in its inflow data: exterior values on every ghost layer, written
    // from traces that extrapolate the data beside their point. A rank whose outermost ghost layer lies at the wall
    // (4 cells and 4 ghost layers per rank on 4 ranks) cannot compute these traces there: they are stored first.
    const auto M = test::make_manifold(1, 16, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4);
    const auto V = M->space(0, Orientation::Straight);
    const Form X = positive_form(M->space(0, Orientation::Twisted));
    ExtrusionScheme::Options o;
    test::apply_recon_spec("weno:5:jiang_shu:eps=1e-2", o);
    o.bound = FaceBound::Monotone;
    o.velocity_order = 4;
    const auto data = [&](Real p, Real q) {
        Form f = argument_form(V, p);
        f.set_exterior_values(
            [q](std::span<const Real> at, std::span<Scalar> v) {
                v[0] = 1 + 0.3 * std::sin(2 * test::pi * (at[0] + q));
            },
            test::components_kind(*V));
        return f;
    };
    const Form x = argument_form(V, 0.3), e = data(0.8, 1.1), dx = argument_form(V, 0.5), de = data(1.7, 0.6);
    const Form w = argument_form(V, 1.3), dw = argument_form(V, 2.1);
    const auto values = [&](const char* evaluation) {
        // The operator evaluates its own statements as graphs do.
        const PetscOption kernels("-declib_kernels", evaluation);
        const auto L = LieDerivative::create(X, V, ExtrusionScheme::create(o));
        const auto arg = [&](const char* name) { return Expr::argument(V, name); };
        const Expr ax = arg("x"), ae = arg("e"), aw = arg("w"), adx = arg("dx"), ade = arg("de"), adw = arg("dw");
        const Expr y = (*L)(with_exterior_values(ax, ae));
        const std::vector<std::pair<Expr, Expr>> along{{ax, adx}, {ae, ade}};
        std::vector<Expr> out{tangent(y, along, Linearization::Piecewise)};
        for (const Expr& z : adjoint(y, aw, {ax, ae}, Linearization::Piecewise))
            out.push_back(tangent(z, {{ax, adx}, {ae, ade}, {aw, adw}}, Linearization::Piecewise));
        const auto G = ComposedOperator::create(out, {ax, ae, aw, adx, ade, adw}, "inflow");
        std::vector<Form> r;
        std::vector<Form*> rp;
        for (int i = 0; i < G->num_outputs(); ++i) r.push_back(G->range(i)->zeros());
        for (Form& f : r) rp.push_back(&f);
        G->apply({&x, &e, &w, &dx, &de, &dw}, rp);
        return r;
    };
    const std::vector<Form> R = values("pernode"), C = values("compiled");
    for (std::size_t i = 0; i < R.size(); ++i) {
        const Real scale = test::detail::full_norm(R[i]);
        EXPECT_GT(scale, 0) << "output " << i;
        EXPECT_LE(test::detail::full_norm(test::detail::full_diff(C[i], R[i])), 1e-11 * scale) << "output " << i;
    }
}

TEST(Kernels, StepsWithReductionsJoinAGroup)
{
    // A step whose reductions read stored values joins the kernel of the steps before it, its reductions run first; one
    // whose reductions read a value of the group starts a new one.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const bool periodic : {true, false}) {
                const std::string what = std::to_string(n) + "D, " + test::mapping_name(m) + (periodic ? "" : ", walls");
                const auto M = test::make_box_manifold(n, {n == 1 ? 16 : 8, 6, 6}, {1.0, 0.7, 1.3},
                                                       {periodic, periodic, periodic}, m, 3);
                const auto V = M->space(0, Orientation::Straight);
                const auto d = ExteriorDerivative::create(V);
                const Expr x = Expr::argument(V, "x"), y = Expr::argument(V, "y");
                const Form xv = argument_form(V, 0.3), yv = argument_form(V, 0.7);
                const std::vector<const Form*> at{&xv, &yv};
                const auto steps = [](const ComposedPtr& G) { // (the derivative of a maximum, a point covector, has no kernel)
                    const ir::Program p = ir::lower(*G, false);
                    return static_cast<int>(p.steps().size()) - p.opaque_steps();
                };
                const Expr dx = (*d)(valuewise::multiply(x, y));
                const Expr z = inner(x, x) * dx, w = max_of(y) * z + (*d)(x);
                const std::vector<Expr> ys{(*HodgeStar::create(d->range()))(w)};
                const auto C = compiled(ys, {x, y}, "joins"), R = per_node(ys, {x, y}, "joins");
                expect_same(C, R, at, steps(C), what);
                EXPECT_EQ(group_count(*C), 1) << what << "\n" << C->explain();
                expect_same(C->tangent_operator(), R->tangent_operator(), {&xv, &yv, &yv, &xv}, steps(C->tangent_operator()),
                            what + ", tangent");
                const Form c = argument_form(C->range(0), 0.2);
                expect_same(C->adjoint_operator(), R->adjoint_operator(), {&xv, &yv, &c}, steps(C->adjoint_operator()),
                            what + ", adjoint");
                const std::vector<Expr> zs{inner(dx, dx) * dx};
                const auto D = compiled(zs, {x, y}, "splits"), S = per_node(zs, {x, y}, "splits");
                expect_same(D, S, at, steps(D), what + ", its own value");
                EXPECT_EQ(group_count(*D), 2) << what << "\n" << D->explain();
                EXPECT_NE(D->explain().find("it computes a reduction of "), std::string::npos) << D->explain();
            }
}

TEST(Kernels, DataNobodyReadsAreNotWritten)
{
    // The statements for the data of a value that only the kernel reads, and no data of, are left out of the kernel;
    // evaluations that keep every node's value write them, and so does a kernel with a reader of the data or with the
    // value as an output.
    const auto M = test::make_box_manifold(2, {8, 6, 1}, {1.0, 0.7, 1.0}, {false, false, false}, GridMapping::straight_on_primal(), 2);
    const auto V = M->space(0, Orientation::Twisted);
    ASSERT_EQ(V->cells().complex, Complex::Dual);
    const auto star = HodgeStar::create(V);
    const auto d = ExteriorDerivative::create(V);
    const Expr x = Expr::argument(V, "x"), g = Expr::argument(V->boundary_space(), "g");
    const Expr y = with_boundary_values(2.0 * x, g);
    const Expr s = (*star)(valuewise::multiply(y, y));
    const Form xv = argument_form(V, 0.3), gv = positive_boundary_form(V->boundary_space());
    const auto written = [](const ComposedPtr& G) {
        ir::Program p = ir::lower(*G, false);
        (void)ir::join_member_data(p);
        int r = 0;
        for (const auto& st : p.steps()) r += p.field(st.output).written_outside;
        return r;
    };
    int k = 0;
    for (const std::vector<Expr>& ys : {std::vector<Expr>{s}, {s, (*d)(y)}, {s, y}}) {
        const std::string what = "graph " + std::to_string(k++);
        const auto C = compiled(ys, {x, g}, "unread"), R = per_node(ys, {x, g}, "unread");
        expect_same(C, R, {&xv, &gv}, static_cast<int>(ir::lower(*C, false).steps().size()), what);
        if (k == 1) EXPECT_EQ(written(C), 0) << C->explain();
        if (k == 3) EXPECT_GT(written(C), 0) << C->explain();
        if (ys.size() > 1) continue;
        const std::vector<const Form*> at{&xv, &gv};
        const Form dx = argument_form(V, 0.5);
        const Form a = (*C->jacobian(at, 0))(dx), b = (*R->jacobian(at, 0))(dx);
        EXPECT_LE(test::diff_max(a, b), tol * std::max<Real>(1, b.norm_max())) << what << ", jacobian";
    }
}

TEST(Kernels, LoopsOfAFusedKernelAreJudgedAlone)
{
    // DECLIB_LONG on the loop over the tiles would hold for every loop inside: a kernel of many buffered values keeps
    // its fills and interior boxes at the full optimization, however long they are together.
    if (!ir::host_kernels) GTEST_SKIP() << "host kernels only";
    const auto M = test::make_box_manifold(2, {16, 12, 1}, {1.0, 0.7, 1.0}, {false, false, false}, GridMapping::twisted_on_primal(), 3);
    const auto X = M->space(1, Orientation::Twisted), V = M->space(2, Orientation::Twisted);
    const auto I = InteriorProduct::create(X, V, ExtrusionScheme::weno(5, WenoWeights::Z));
    const auto d = ExteriorDerivative::create(I->range());
    std::vector<Expr> args{Expr::argument(X, "X")}, outs;
    ComposedOptions o{Evaluation::Compiled};
    for (int i = 0; i < 8; ++i) {
        args.push_back(Expr::argument(V, "h" + std::to_string(i)));
        const Expr flux = (*I)(args.front(), args.back());
        o.schedule.emplace_back(flux, Schedule::Buffer);
        outs.push_back((*d)(flux));
    }
    const auto C = ComposedOperator::create(outs, args, "long", o);
    const std::string source = ir::emit(ir::lower(*C, false)).source;
    const std::string values = "const Scalar v", tiles = "ntj * ntk, [=](int t) ";
    int n = 0;
    for (auto at = source.find(values); at != std::string::npos; at = source.find(values, at + 1)) ++n;
    EXPECT_GT(n, ir::longest_optimized) << C->explain();
    EXPECT_NE(source.find(tiles), std::string::npos) << C->explain();
    EXPECT_EQ(source.find(tiles + "DECLIB_LONG"), std::string::npos);
}

TEST(Kernels, MixingRatioExtrusionsRunGeneratedKernels)
{
    // i_X alpha with alpha carried as a mixing ratio of a carrier rho (a
    // coefficient field of the kernels; a few cells without carrier) as
    // generated kernels: the carrier's face value, the ratio interval, the
    // clips of the face ratio and of the product correction as branches, the
    // carrier's domain-mean epsilon a reduce kernel. Then the tangent and
    // adjoint operators against the node's derivatives where these are of the
    // active branch, and the generated assembly of the Jacobian in alpha.
    struct Case {
        std::string name;
        ExtrusionOptions o;
        Real lower = -std::numeric_limits<Real>::infinity(), upper = std::numeric_limits<Real>::infinity();
    };
    std::vector<Case> cases;
    {
        ExtrusionOptions w;
        w.reconstruction = Reconstruction::WENO;
        w.recon.order = 5;
        w.recon.weights = WenoWeights::Z;
        w.recon.epsilon_scale = EpsilonScale::Fixed;
        w.velocity_order = 4;
        w.bound = FaceBound::Positive;
        cases.push_back({"weno-z5 positive local", w});
        ExtrusionOptions l;
        l.reconstruction = Reconstruction::Limited;
        l.ratio_bounds = RatioBounds::Relaxed;
        cases.push_back({"mc relaxed", l, -2.0, 2.0});
        ExtrusionOptions d;
        d.reconstruction = Reconstruction::WENO5;
        d.ratio_bounds = RatioBounds::Global;
        cases.push_back({"weno5 global", d, -1.0, 1.5});
        // The range along each axis: the star and the block are in LocalDensityBoundsRunGeneratedKernels.
        for (auto& c : cases) c.o.ratio_neighbourhood = RatioNeighbourhood::Axis;
    }
    for (int n = 1; n <= 2; ++n) {
        const PetscInt N = n == 1 ? 24 : 10;
        const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {true, true, true},
                                               GridMapping::straight_on_primal(), 5);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto V = M->space(n, Orientation::Twisted);
        const Form X = argument_form(XS, 0.4), a = argument_form(V, 0.2);
        const Form dX = test::random_form(XS), da = test::random_form(V);
        // The carrier: dofs in [-0.2, 1.8] times the measures.
        Form rho = test::random_form(V);
        VecShift(rho.global_vec(), 0.8);
        VecPointwiseMult(rho.global_vec(), rho.global_vec(), pointwise::cell_measures(V).global_vec());
        for (const auto& c : cases) {
            const std::string what = std::to_string(n) + "D, " + c.name;
            const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::create(c.o),
                                                   MixingRatio{&rho, c.lower, c.upper});
            const Expr x = Expr::argument(XS, "X"), e = Expr::argument(V, "a");
            const std::vector<Expr> ys{(*I)(x, e)};
            const auto C = compiled(ys, {x, e}, "mixing");
            const auto R = per_node(ys, {x, e}, "mixing");
            const ir::Program pc = ir::lower(*C, false);
            EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << pc.print();
            expect_same(C, R, {&X, &a}, static_cast<int>(pc.steps().size()), what);
            if (R->derivative_quality(1) != DerivativeQuality::Exact &&
                R->derivative_quality(1) != DerivativeQuality::Piecewise)
                continue;
            const Form w = test::random_form(I->range());
            const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                {C->tangent_operator({}, Linearization::Piecewise), R->tangent_operator({}, Linearization::Piecewise)},
                {C->adjoint_operator({}, Linearization::Piecewise), R->adjoint_operator({}, Linearization::Piecewise)}};
            const std::vector<std::vector<const Form*>> dargs{{&X, &a, &dX, &da}, {&X, &a, &w}};
            for (std::size_t i = 0; i < pairs.size(); ++i) {
                const auto& [Cd, Rd] = pairs[i];
                const ir::Program pd = ir::lower(*Cd, false);
                EXPECT_EQ(pd.opaque_steps(), 0) << what << "\n" << pd.print();
                expect_same(Cd, Rd, dargs[i], static_cast<int>(pd.steps().size()),
                            what + (i ? ", adjoint" : ", tangent"));
            }
            if (c.o.reconstruction == Reconstruction::WENO5) continue; // a reduction: the products' assembly
            const Expr xc = Expr::constant(X.copy(), "X0");
            const auto CJ = compiled({(*I)(xc, e)}, {e}, "mixing in the form");
            const auto RJ = per_node({(*I)(xc, e)}, {e}, "mixing in the form");
            const long before = ir::generated_assemblies();
            Mat A = CJ->jacobian(a, Linearization::Piecewise)->assemble(MATAIJ);
            EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", Jacobian";
            Mat B = RJ->jacobian(a, Linearization::Piecewise)->assemble(MATAIJ);
            expect_same_matrix(A, B, what + ", Jacobian");
            MatDestroy(&A);
            MatDestroy(&B);
        }
    }
}

TEST(Kernels, LocalDensityBoundsRunGeneratedKernels)
{
    // The volume form as the carrier of a mixing ratio (no carrier read), and the ratio bounds over the star and
    // the block of a cell, as generated kernels: the values, the tangent and adjoint operators against the node's
    // derivatives of the active branch, and the generated assembly of the Jacobian in alpha; on pencils and blocks,
    // and on a mapped grid (physical densities).
    struct Case {
        std::string name;
        ExtrusionOptions o;
        bool stored = false;
    };
    std::vector<Case> cases;
    {
        ExtrusionOptions w;
        w.reconstruction = Reconstruction::WENO;
        w.recon.order = 5;
        w.recon.weights = WenoWeights::Z;
        w.recon.epsilon_scale = EpsilonScale::Fixed;
        w.velocity_order = 4;
        w.ratio_neighbourhood = RatioNeighbourhood::Block;
        cases.push_back({"weno-z5 volume, block bounds", w});
        ExtrusionOptions l;
        l.reconstruction = Reconstruction::Limited;
        l.ratio_bounds = RatioBounds::Relaxed;
        l.ratio_neighbourhood = RatioNeighbourhood::Star;
        cases.push_back({"mc stored carrier, star bounds", l, true});
        ExtrusionOptions b;
        b.stencil = ExtrusionStencil::Block;
        b.reconstruction = Reconstruction::Limited;
        b.velocity_order = 4;
        b.ratio_neighbourhood = RatioNeighbourhood::Block;
        cases.push_back({"block limited volume, block bounds", b});
        ExtrusionOptions s = w;
        s.ratio_bounds = RatioBounds::SmoothExtrema;
        s.ratio_relaxation = 0.2; // the widened bounds clip too
        s.ratio_neighbourhood = RatioNeighbourhood::Star;
        cases.push_back({"weno-z5 volume, smooth extrema", s});
    }
    namespace mp = test::mapped;
    const mp::Perturbed P{2, Real(0.1)};
    for (const bool mapped : {false, true}) {
        const PetscInt N = 12;
        const auto M = mapped ? mp::analytic_manifold(2, {true, true, true}, [&](auto& o) {
            o.map = P.map();
            o.jacobian = P.jacobian();
        }, {N, N, N}, GridMapping::twisted_on_primal(), 5)
                              : test::make_box_manifold(2, {N, N, N}, {1.0, 0.7, 1.3}, {true, true, true},
                                                        GridMapping::straight_on_primal(), 5);
        const auto XS = M->space(1, Orientation::Twisted);
        const auto V = M->space(2, Orientation::Twisted);
        const Form X = argument_form(XS, 0.4), rough = argument_form(V, 0.2);
        const Form rho = mapped ? V->zeros() : positive_form(V);
        // A wave with a little noise, whose extrema RatioBounds::SmoothExtrema widens.
        Form wave = test::from_components(V, [](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = 0.5 + 0.3 * std::sin(2 * test::pi * (x[0] + 0.03)) + 0.2 * std::sin(2 * test::pi * x[1] / 0.7);
        });
        wave.axpy(0.004 / Real(N * N), test::random_form(V));
        const Form dX = test::random_form(XS), da = test::random_form(V);
        for (const auto& c : cases) {
            if (mapped && c.stored) continue; // reference densities there: not lowered
            const std::string what = (mapped ? "mapped, " : "box, ") + c.name;
            const Form& a = c.o.ratio_bounds == RatioBounds::SmoothExtrema ? wave : rough;
            const auto I = InteriorProduct::create(XS, V, ExtrusionScheme::create(c.o),
                                                   c.stored ? MixingRatio{&rho, -2.0, 2.0} : MixingRatio::volume(-2, 2));
            const Expr x = Expr::argument(XS, "X"), e = Expr::argument(V, "a");
            const std::vector<Expr> ys{(*I)(x, e)};
            const auto C = compiled(ys, {x, e}, "density bounds");
            const auto R = per_node(ys, {x, e}, "density bounds");
            const ir::Program pc = ir::lower(*C, false);
            EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << C->explain();
            expect_same(C, R, {&X, &a}, static_cast<int>(pc.steps().size()), what);
            EXPECT_EQ(R->derivative_quality(1), DerivativeQuality::Piecewise) << what;
            const Form w = test::random_form(I->range());
            const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                {C->tangent_operator({}, Linearization::Piecewise), R->tangent_operator({}, Linearization::Piecewise)},
                {C->adjoint_operator({}, Linearization::Piecewise), R->adjoint_operator({}, Linearization::Piecewise)}};
            const std::vector<std::vector<const Form*>> dargs{{&X, &a, &dX, &da}, {&X, &a, &w}};
            for (std::size_t i = 0; i < pairs.size(); ++i) {
                const auto& [Cd, Rd] = pairs[i];
                const ir::Program pd = ir::lower(*Cd, false);
                const std::string wd = what + (i ? ", adjoint" : ", tangent");
                EXPECT_EQ(pd.opaque_steps(), 0) << wd << "\n" << Cd->explain();
                expect_same(Cd, Rd, dargs[i], static_cast<int>(pd.steps().size()), wd);
            }
            const Expr xc = Expr::constant(X.copy(), "X0");
            const auto CJ = compiled({(*I)(xc, e)}, {e}, "density bounds in the form");
            const auto RJ = per_node({(*I)(xc, e)}, {e}, "density bounds in the form");
            const long before = ir::generated_assemblies();
            Mat A = CJ->jacobian(a, Linearization::Piecewise)->assemble(MATAIJ);
            EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", Jacobian";
            Mat B = RJ->jacobian(a, Linearization::Piecewise)->assemble(MATAIJ);
            expect_same_matrix(A, B, what + ", Jacobian");
            MatDestroy(&A);
            MatDestroy(&B);
        }
    }
}

TEST(Kernels, ReferenceExtrusionsRunGeneratedKernels)
{
    // i_X alpha with offset and ratio references as generated kernels: the
    // deviation and the reference's face values from held forms (coefficient
    // fields), one or two passes, the offset bound and the ratio reference's
    // clip as branches. Then, X a constant, the tangent and adjoint operators
    // and the generated Jacobian in alpha against the node's (the references
    // held) where the node's derivative in alpha is exact or piecewise.
    for (int n = 1; n <= 2; ++n) {
        const PetscInt N = n == 1 ? 24 : 10;
        const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {true, true, true},
                                               GridMapping::straight_on_primal(), 5);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto V = M->space(n, Orientation::Twisted);
        const Form X = argument_form(XS, 0.4), a = argument_form(V, 0.2);
        const Form da = test::random_form(V);
        const Form ref = positive_form(V), rho = positive_form(V), rref = positive_form(V);
        const Form faces = argument_form(XS, 0.8);
        ExtrusionOptions w;
        w.reconstruction = Reconstruction::WENO;
        w.recon.order = 5;
        w.recon.weights = WenoWeights::Z;
        w.recon.epsilon_scale = EpsilonScale::Fixed;
        w.velocity_order = 4;
        ExtrusionOptions wb = w;
        wb.bound = FaceBound::Positive;
        struct Case {
            std::string name;
            ExtrusionOptions o;
            ReferenceState r;
            MixingRatio m;
        };
        std::vector<Case> cases;
        cases.push_back({"offset single pass", w, ReferenceState{&ref}, {}});
        {
            ReferenceState r{&ref};
            r.face_order = 4;
            r.single_pass = false;
            cases.push_back({"offset two passes", w, r, {}});
            ReferenceState s{&ref, ReferenceFace::Supplied};
            s.face_values = &faces;
            s.single_pass = false;
            cases.push_back({"offset supplied", w, s, {}});
        }
        cases.push_back({"offset positive", wb, ReferenceState{&ref}, {}});
        cases.push_back({"ratio", w, ReferenceState{&rref, ReferenceFace::Centered, &rho}, MixingRatio{&rho}});
        cases.push_back(
            {"ratio bounded", wb, ReferenceState{&rref, ReferenceFace::Centered, &rho}, MixingRatio{&rho, 0.2, 3.0}});
        for (const auto& c : cases) {
            const std::string what = std::to_string(n) + "D, " + c.name;
            const auto scheme = ExtrusionScheme::create(c.o);
            const auto I = c.m.carrier ? InteriorProduct::create(XS, V, scheme, c.m, c.r)
                                       : InteriorProduct::create(XS, V, scheme, c.r);
            const Expr x = Expr::argument(XS, "X"), e = Expr::argument(V, "a");
            const std::vector<Expr> ys{(*I)(x, e)};
            const auto C = compiled(ys, {x, e}, "reference");
            const auto R = per_node(ys, {x, e}, "reference");
            const ir::Program pc = ir::lower(*C, false);
            EXPECT_EQ(pc.opaque_steps(), 0) << what << "\n" << pc.print();
            expect_same(C, R, {&X, &a}, static_cast<int>(pc.steps().size()), what);
            // Derivatives in the form, X a constant: the nodes' derivatives in X with a reference state are
            // approximate (and bounded ratio references' in the form too), so only where they are exact or of
            // the active branch.
            const Expr xc = Expr::constant(X.copy(), "X0");
            const auto CJ = compiled({(*I)(xc, e)}, {e}, "reference in the form");
            const auto RJ = per_node({(*I)(xc, e)}, {e}, "reference in the form");
            if (RJ->derivative_quality(1) != DerivativeQuality::Exact &&
                RJ->derivative_quality(1) != DerivativeQuality::Piecewise)
                continue;
            const Form wv = test::random_form(I->range());
            const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
                {CJ->tangent_operator({}, Linearization::Piecewise), RJ->tangent_operator({}, Linearization::Piecewise)},
                {CJ->adjoint_operator({}, Linearization::Piecewise), RJ->adjoint_operator({}, Linearization::Piecewise)}};
            const std::vector<std::vector<const Form*>> dargs{{&a, &da}, {&a, &wv}};
            for (std::size_t i = 0; i < pairs.size(); ++i) {
                const auto& [Cd, Rd] = pairs[i];
                const ir::Program pd = ir::lower(*Cd, false);
                EXPECT_EQ(pd.opaque_steps(), 0) << what << "\n" << pd.print();
                expect_same(Cd, Rd, dargs[i], static_cast<int>(pd.steps().size()),
                            what + (i ? ", adjoint" : ", tangent"));
            }
            const long before = ir::generated_assemblies();
            Mat A = CJ->jacobian(a, Linearization::Piecewise)->assemble(MATAIJ);
            EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", Jacobian";
            Mat B = RJ->jacobian(a, Linearization::Piecewise)->assemble(MATAIJ);
            expect_same_matrix(A, B, what + ", Jacobian");
            MatDestroy(&A);
            MatDestroy(&B);
        }
    }
}

TEST(Kernels, GeneratedAssemblyMatchesTheProducts)
{
    // The matrices of compiled composed operators come from a generated fill
    // (the tangent inlined along the lowered graph) and agree with the
    // products of the node-by-node assembly: a linear operator (as_linear()),
    // a bilinear one with one argument frozen, the Jacobian of a nonlinear
    // one and the Jacobian of its adjoint graph, with their transposes.
    for (int n = 1; n <= 3; ++n)
        for (const bool periodic : {true, false})
            for (const auto& m : mappings) {
                if (n != 2 && !(m == GridMapping::straight_on_primal())) continue;
                const PetscInt N = n == 1 ? 12 : n == 2 ? 6 : 4;
                const auto M =
                    test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {periodic, periodic, periodic}, m, 2);
                const std::string what =
                    std::to_string(n) + "D, " + (periodic ? "periodic" : "bounded") + ", " + test::mapping_name(m);
                const auto V = M->space(0, Orientation::Straight);
                const auto d0 = ExteriorDerivative::create(V);
                const auto s1 = HodgeStar::create(d0->range());
                const auto d1 = ExteriorDerivative::create(s1->range());
                const auto s0 = inverse(HodgeStar::create(V));
                const Expr u = Expr::argument(V, "u"), b = Expr::argument(V, "b");
                const Expr Lu = (*s0)((*d1)((*s1)((*d0)(u))));
                const Form x = positive_form(V), w = test::random_form(V), y = positive_form(V);
                // Linear.
                {
                    const auto C = compiled({Lu + 2.0 * u}, {u}, "linear");
                    const auto R = per_node({Lu + 2.0 * u}, {u}, "linear");
                    expect_same_assembly(C->as_linear(), R->as_linear(), true, what + ", linear");
                }
                // Bilinear with the first argument frozen: (L a) * b.
                {
                    const Expr B = Lu * b;
                    const auto C = compiled({B}, {u, b}, "bilinear");
                    const auto R = per_node({B}, {u, b}, "bilinear");
                    expect_same_assembly(C->as_bilinear()->fix_left(x), R->as_bilinear()->fix_left(x), true,
                                         what + ", fix_left");
                    expect_same_assembly(C->as_bilinear()->fix_right(y), R->as_bilinear()->fix_right(y), true,
                                         what + ", fix_right");
                }
                // Nonlinear: the Jacobian, and the Jacobian of the adjoint graph in the point.
                {
                    const Expr F = Lu + pointwise::pow(u, 3) + pointwise::exp(u) * u;
                    const auto C = compiled({F}, {u}, "nonlinear");
                    const auto R = per_node({F}, {u}, "nonlinear");
                    expect_same_assembly(C->jacobian(x), R->jacobian(x), true, what + ", Jacobian");
                    // A refill writes the values of the new point into the matrix in place.
                    Form z = x.copy();
                    const auto J = C->jacobian(z);
                    Mat A = J->assemble(MATAIJ);
                    z.scale(1.5);
                    const long before = ir::generated_assemblies();
                    J->assemble_into(A);
                    EXPECT_EQ(ir::generated_assemblies() - before, 1) << what << ", refill";
                    Mat B = R->jacobian(z)->assemble(MATAIJ);
                    expect_same_matrix(A, B, what + ", refill");
                    // A matrix of another operator's pattern takes the general refill.
                    z.scale(0.5);
                    J->assemble_into(B);
                    MatDestroy(&A);
                    A = R->jacobian(z)->assemble(MATAIJ);
                    expect_same_matrix(B, A, what + ", refill of another matrix");
                    MatDestroy(&A);
                    MatDestroy(&B);
                    // A sum assembles into the Jacobian's matrix and adds entries the
                    // Laplacian has beyond its pattern: its refill takes the general path.
                    {
                        Form zp = x.copy();
                        const auto CP = compiled({pointwise::pow(u, 3)}, {u}, "pointwise");
                        const auto RP = per_node({pointwise::pow(u, 3)}, {u}, "pointwise");
                        const auto lap = per_node({Lu}, {u}, "laplacian")->as_linear();
                        const OpPtr S = CP->jacobian(zp) - lap;
                        Mat P = S->assemble(MATAIJ);
                        zp.scale(1.5);
                        S->assemble_into(P);
                        Mat Q = (RP->jacobian(zp) - lap)->assemble(MATAIJ);
                        expect_same_matrix(P, Q, what + ", refill of a sum");
                        MatDestroy(&P);
                        MatDestroy(&Q);
                    }
                    const auto CA = C->adjoint_operator(), RA = R->adjoint_operator();
                    expect_same_assembly(CA->jacobian({&x, &w}, 0), RA->jacobian({&x, &w}, 0), true,
                                         what + ", Jacobian of the adjoint");
                }
                // Two outputs of two arguments: the blocks of the multi-form Jacobian.
                {
                    const Expr F = Lu + pointwise::pow(u, 3), H = u * pointwise::exp(b);
                    const auto C = compiled({F, H}, {u, b}, "blocks");
                    const auto R = per_node({F, H}, {u, b}, "blocks");
                    MultiForm X(C->domains());
                    VecCopy(x.global_vec(), X.component(0).global_vec());
                    VecCopy(y.global_vec(), X.component(1).global_vec());
                    const auto JC = C->jacobian(X), JR = R->jacobian(X);
                    int blocks = 0;
                    for (std::size_t i = 0; i < 2; ++i)
                        for (std::size_t j = 0; j < 2; ++j) {
                            ASSERT_EQ(!JC->block(i, j), !JR->block(i, j));
                            if (!JR->block(i, j)) continue;
                            ++blocks;
                            expect_same_assembly(JC->block(i, j), JR->block(i, j), true,
                                                 what + ", block " + std::to_string(i) + std::to_string(j));
                        }
                    EXPECT_EQ(blocks, 3) << what;
                }
            }
}

TEST(Kernels, FunctionalDerivativesRunCompiledOperators)
{
    // A compiled functional pulls its gradient back through the compiled
    // adjoint operator of its graph of forms, and its Hessian actions are
    // compiled operators; both agree with the node-by-node functional.
    for (int n = 1; n <= 3; ++n)
        for (const bool periodic : {true, false}) {
            const PetscInt N = n == 1 ? 12 : n == 2 ? 6 : 4;
            const auto M = test::make_box_manifold(n, {N, N, N}, {1.0, 0.7, 1.3}, {periodic, periodic, periodic},
                                                   GridMapping::straight_on_primal(), 2);
            const std::string what = std::to_string(n) + "D, " + (periodic ? "periodic" : "bounded");
            const auto V = M->space(0, Orientation::Straight);
            const auto d0 = ExteriorDerivative::create(V);
            const auto s1 = HodgeStar::create(d0->range());
            const auto d1 = ExteriorDerivative::create(s1->range());
            const auto s0 = inverse(HodgeStar::create(V));
            const Expr u = Expr::argument(V, "u");
            const Expr F = (*s0)((*d1)((*s1)((*d0)(u)))) + pointwise::pow(u, 3) + pointwise::exp(u) * u;
            const ScalarExpr J = 0.5 * inner(F, F);
            const auto C = ComposedFunctional::create(J, {u}, "J", ComposedOptions{Evaluation::Compiled});
            const auto R = ComposedFunctional::create(J, {u}, "J", ComposedOptions{Evaluation::PerNode});
            const Form x = positive_form(V), v = test::random_form(V);
            const Scalar jc = C->value(x), jr = R->value(x);
            EXPECT_NEAR(jc, jr, tol * (1 + std::abs(jr))) << what;
            Form gc = V->dual_space()->zeros(), gr = V->dual_space()->zeros();
            C->gradient(x, gc);
            R->gradient(x, gr);
            EXPECT_LT(test::diff_max(gc, gr), tol * (1 + gr.norm_max())) << what << ", gradient";
            // The gradient took the compiled adjoint operator.
            const auto& routed = C->forms()->impl().routed;
            const auto it = routed.find({1, Linearization::Exact});
            ASSERT_TRUE(it != routed.end() && it->second) << what;
            Form hc = V->dual_space()->zeros(), hr = V->dual_space()->zeros();
            C->hessian_action(x, v, hc);
            R->hessian_action(x, v, hr);
            EXPECT_LT(test::diff_max(hc, hr), tol * (1 + hr.norm_max())) << what << ", Hessian action";
        }
}

TEST(Kernels, NativeFlagsKeyTheCacheByTheHostCpu)
{
    // Without "native" in the flags the generated code does not depend on
    // the CPU, so a cached kernel serves any host (a CI cache, a shared file
    // system) and the build has no target.
    const ir::KernelBuild plain = ir::kernel_build();
    if (plain.flags.find("native") != std::string::npos) GTEST_SKIP() << "DECLIB_KERNEL_FLAGS asks for native code";
    EXPECT_TRUE(plain.target.empty());
    EXPECT_EQ(plain.identity(), plain.compiler + " " + plain.flags);
    // With -march=native the identity (and so every cache key) carries the
    // host's instruction set, the same on every call.
    ScopedEnv flags("DECLIB_KERNEL_FLAGS", plain.flags + " -march=native");
    const ir::KernelBuild native = ir::kernel_build();
    EXPECT_EQ(native.target.rfind("native target ", 0), 0u) << native.target;
    EXPECT_EQ(ir::kernel_build().target, native.target);
    EXPECT_NE(native.identity(), plain.compiler + " " + native.flags);
}

TEST(Kernels, GroupsOpenTheFieldsOnlyTemporariesRead)
{
    // The second-order adjoint of a WENO momentum transport frozen at its coefficients (a Lie derivative
    // with the adjoint fiber term): steps inlined into a later one of their group whose temporaries read a
    // field that the expanded statements no longer do. The group's kernel reads it all the same.
    for (int n = 1; n <= 2; ++n) {
        const auto M = test::make_manifold(n, n == 1 ? 16 : 8, true, GridMapping::straight_on_primal(), 1,
                                           PETSC_COMM_WORLD, 3);
        const auto V = M->space(FormType{n, Orientation::Twisted, Bundle::cotangent(n, Orientation::Straight)});
        const auto U = V->dual_space();
        Form u0 = U->zeros(), m0 = V->zeros();
        LieOptions o;
        o.fiber = LieFiber::Adjoint;
        const OpPtr A = LieDerivative::create(u0, V, ExtrusionScheme::weno(3), o)->vector_field_jacobian(m0);
        const Expr m = Expr::argument(V, "m"), w = Expr::argument(U, "w");
        const std::vector<Expr> y{frozen_apply(A, {{&u0, w}, {&m0, m}}, w, "momentum advection")};
        const auto C = compiled(y, {m, w}, "adjoint"), P = per_node(y, {m, w}, "adjoint");
        const Form x0 = test::random_form(V), x1 = test::random_form(U), v0 = test::random_form(V),
                   v1 = test::random_form(U), c = test::random_form(y[0].space());
        Form a0 = V->zeros(), a1 = U->zeros(), b0 = V->zeros(), b1 = U->zeros();
        const std::vector<const Form*> x{&x0, &x1}, v{&v0, &v1}, weights{&c};
        C->apply_second_derivative_transpose(x, v, weights, std::vector<Form*>{&a0, &a1}, Linearization::Piecewise);
        P->apply_second_derivative_transpose(x, v, weights, std::vector<Form*>{&b0, &b1}, Linearization::Piecewise);
        EXPECT_GT(b0.norm_max(), 0);
        EXPECT_LT(test::diff_max(a0, b0), 1e-11 * b0.norm_max()) << n << "D";
        EXPECT_LT(test::diff_max(a1, b1), 1e-11 * b1.norm_max()) << n << "D";
    }
}

TEST(Kernels, BoundedZeroFormsRunGeneratedKernels)
{
    // f - dt L_X f with the bounds of a 0-form as generated kernels: the values, the tangent and adjoint operators
    // against the node's derivatives of the active branch and the generated assembly of the Jacobian; on pencils and
    // blocks and on a mapped grid. At walls i_X of a 1-form with exterior values, in the point and
    // in the direction.
    struct Case {
        std::string name;
        ExtrusionOptions o;
        enum { Box, Mapped, Walls } grid = Box;
    };
    std::vector<Case> cases;
    {
        ExtrusionOptions w;
        w.reconstruction = Reconstruction::WENO;
        w.recon.order = 5;
        w.recon.weights = WenoWeights::Z;
        w.recon.epsilon_scale = EpsilonScale::Fixed;
        w.velocity_order = 4;
        w.bound = FaceBound::Monotone;
        w.ratio_relaxation = 0.3; // the widened bounds clip too
        cases.push_back({"weno-z5 monotone", w});
        w.bound = FaceBound::SmoothExtrema;
        cases.push_back({"weno-z5 smooth extrema", w});
        cases.push_back({"weno-z5 smooth extrema, mapped", w, Case::Mapped});
        cases.push_back({"weno-z5 smooth extrema, walls", w, Case::Walls});
        w.stencil = ExtrusionStencil::Block;
        cases.push_back({"block weno-z5 smooth extrema", w});
    }
    namespace mp = test::mapped;
    const mp::Perturbed P{2, Real(0.1)};
    const PetscInt N = 12;
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        const bool walls = c.grid == Case::Walls;
        const auto M = c.grid == Case::Mapped ? mp::analytic_manifold(2, {true, true, true}, [&](auto& o) {
            o.map = P.map();
            o.jacobian = P.jacobian();
        }, {N, N, N}, GridMapping::straight_on_primal(), 6)
                                              : test::make_box_manifold(2, {N, N, N}, {1.0, 0.7, 1.3}, {!walls, true, true},
                                                                        GridMapping::straight_on_primal(), 6);
        const auto XS = M->space(1, Orientation::Twisted), V = M->space(0, Orientation::Straight);
        const Form X = argument_form(XS, 0.4);
        const Real Ly = c.grid == Case::Mapped ? 1.0 : 0.7;
        Form f = test::from_components(V, [Ly](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = 0.3 * std::sin(2 * test::pi * (x[0] + 0.03)) + 0.2 * std::sin(2 * test::pi * x[1] / Ly);
        });
        f.axpy(c.o.bound == FaceBound::Monotone ? 0.3 : 0.002, test::random_form(V));
        const auto E1 = M->space(1, Orientation::Straight), S = walls ? E1 : V;
        const auto outside = [&](Form& a1, Real phase) {
            a1.set_exterior_values([phase](std::span<const Real> x, std::span<Scalar> v) {
                for (std::size_t q = 0; q < v.size(); ++q) v[q] = std::sin(7 * x[0] + 4 * x[1] + phase + Real(q));
            }, test::components_kind(*E1));
        };
        if (walls) {
            f = (*ExteriorDerivative::create(V))(f);
            outside(f, 0.7);
        }
        const auto L = LieDerivative::create(X, V, ExtrusionScheme::create(c.o));
        const auto I = InteriorProduct::create(XS, E1, ExtrusionScheme::create(c.o));
        const Expr a = Expr::argument(S, "f");
        const std::vector<Expr> ys{walls ? (*I)(Expr::constant(X.copy(), "X"), a) : a - 0.01 * (*L)(a)};
        const auto C = compiled(ys, {a}, "bounded 0-form"), R = per_node(ys, {a}, "bounded 0-form");
        const ir::Program pc = ir::lower(*C, false);
        EXPECT_EQ(pc.opaque_steps(), 0) << C->explain();
        expect_same(C, R, {&f}, static_cast<int>(pc.steps().size()), c.name);
        EXPECT_EQ(R->derivative_quality(1), DerivativeQuality::Piecewise);
        Form df = test::random_form(S);
        const Form w = test::random_form(V);
        if (walls) outside(df, 0.2);
        const std::vector<std::pair<ComposedPtr, ComposedPtr>> pairs{
            {C->tangent_operator({}, Linearization::Piecewise), R->tangent_operator({}, Linearization::Piecewise)},
            {C->adjoint_operator({}, Linearization::Piecewise), R->adjoint_operator({}, Linearization::Piecewise)}};
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            const auto& [Cd, Rd] = pairs[i];
            const ir::Program pd = ir::lower(*Cd, false);
            const std::string wd = c.name + (i ? ", adjoint" : ", tangent");
            EXPECT_EQ(pd.opaque_steps(), 0) << wd << "\n" << Cd->explain();
            expect_same(Cd, Rd, {&f, i ? &w : &df}, static_cast<int>(pd.steps().size()), wd);
        }
        const long before = ir::generated_assemblies();
        Mat A = C->jacobian(f, Linearization::Piecewise)->assemble(MATAIJ);
        EXPECT_EQ(ir::generated_assemblies() - before, 1) << "Jacobian";
        Mat B = R->jacobian(f, Linearization::Piecewise)->assemble(MATAIJ);
        expect_same_matrix(A, B, c.name + ", Jacobian");
        MatDestroy(&A);
        MatDestroy(&B);
    }
}

namespace {

// The steps of a program without a kernel, but those that sum a derivative over the grid into the number of a
// GlobalSpace (the adjoints in the time step), which run node by node.
int opaque_field_steps(const ComposedOperator& G)
{
    std::istringstream lines(G.explain());
    int count = 0;
    for (std::string line; std::getline(lines, line);)
        if (line.find("node by node (opaque)") != std::string::npos && !(line.find("adjoint[0]((") != std::string::npos && line.find("dt[0]") != std::string::npos) &&
            line.find("(adjoint):") == std::string::npos)
            ++count;
    return count;
}

} // namespace

TEST(Kernels, LimitedFluxesRunGeneratedKernels)
{
    // The limited flux as generated kernels in all its arguments, the time step included: the values, the tangent and
    // adjoint operators of the active branch and with the factors held; periodic and between walls, on both
    // grid mappings and a mapped grid, with and without a carrier.
    struct Case {
        std::string name;
        LimitedFluxOptions o;
        GridMapping mapping;
        enum { Box, Mapped, Walls } grid = Box;
        FluxCarrierKind carrier = FluxCarrierKind::None;
    };
    std::vector<Case> cases;
    {
        LimitedFluxOptions o;
        cases.push_back({"local star", o, GridMapping::twisted_on_primal()});
        o.bounds = RatioBounds::SmoothExtrema;
        o.neighbourhood = RatioNeighbourhood::Block;
        o.relaxation = 0.3;
        cases.push_back({"smooth extrema block, walls", o, GridMapping::twisted_on_primal(), Case::Walls});
        cases.push_back({"smooth extrema block, dual walls", o, GridMapping::straight_on_primal(), Case::Walls});
        o = {};
        o.bounds = RatioBounds::Relaxed;
        o.lower = 0.4;
        o.low_order_range = true;
        cases.push_back({"relaxed with the low-order range, mapped", o, GridMapping::twisted_on_primal(), Case::Mapped});
        cases.push_back({"tracer, relaxed with the low-order range, walls", o, GridMapping::twisted_on_primal(), Case::Walls,
                         FluxCarrierKind::Density});
        cases.push_back({"moving volume, local star", {}, GridMapping::straight_on_primal(), Case::Walls, FluxCarrierKind::Volume});
        LimitedFluxOptions two;
        two.passes = 2;
        two.prelimit = true;
        cases.push_back({"two passes, prelimited, walls", two, GridMapping::twisted_on_primal(), Case::Walls});
    }
    namespace mp = test::mapped;
    const mp::Perturbed P{2, Real(0.1)};
    const PetscInt N = 12;
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        const auto M = c.grid == Case::Mapped ? mp::analytic_manifold(2, {true, true, true}, [&](auto& o) {
            o.map = P.map();
            o.jacobian = P.jacobian();
        }, {N, N, N}, c.mapping, 3)
                                              : test::make_box_manifold(2, {N, N, N}, {1, 1, 1}, {c.grid != Case::Walls, true, true},
                                                                        c.mapping, 3);
        const auto W = M->space(1, Orientation::Twisted), V = M->space(2, Orientation::Twisted);
        const auto L = LimitedFlux::create(V, c.o, ComposedOptions{Evaluation::Compiled});
        const auto LR = LimitedFlux::create(V, c.o, ComposedOptions{Evaluation::PerNode});
        const ComposedPtr C = L->flux_operator(c.carrier), R = LR->flux_operator(c.carrier);
        // Densities around 1, fluxes that move a tenth of a cell and differ by as much.
        Form alpha = V->from_function([](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = 1 + 0.4 * std::sin(2 * test::pi * (x[0] + 0.03)) * std::sin(2 * test::pi * x[1] + 0.5);
        }, FieldKind::Components);
        const Real cell = alpha.norm_max();
        alpha.axpy(0.1 * cell, test::random_form(V));
        Form low = test::random_form(W), high = low.copy();
        low.scale(5 * cell);
        high.scale(5 * cell);
        high.axpy(5 * cell, test::random_form(W));
        const Form dt = L->steps()->form(std::vector<Scalar>{0.02});
        const ir::Program pc = ir::lower(*C, false);
        EXPECT_EQ(pc.opaque_steps(), 0) << C->explain();
        // The carrier: a flux that changes the volumes by a twentieth, and a mass around them.
        Form flux = test::random_form(W), mass = V->from_function([](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = 1 + 0.3 * std::cos(2 * test::pi * (x[0] + x[1]));
        }, FieldKind::Components);
        flux.scale(2.5 * cell);
        std::vector<const Form*> x{&alpha, &low, &high, &dt};
        if (c.carrier != FluxCarrierKind::None) x.push_back(&flux);
        if (c.carrier == FluxCarrierKind::Density) x.push_back(&mass);
        const auto with = [](std::vector<const Form*> a, const std::vector<const Form*>& b) {
            a.insert(a.end(), b.begin(), b.end());
            return a;
        };
        expect_same(C, R, x, static_cast<int>(pc.steps().size()), c.name);
        Form theta = W->zeros();
        LR->blend_operator(c.carrier)->apply(x, theta);
        PetscReal least = 1, most = 0;
        VecMin(theta.global_vec(), nullptr, &least);
        VecMax(theta.global_vec(), nullptr, &most);
        EXPECT_LT(least, 0.9); // some fluxes are limited
        EXPECT_GT(most, 0.1);
        Form da = test::random_form(V);
        da.scale(cell);
        const Form dl = test::random_form(W), dh = test::random_form(W), one = L->steps()->form(std::vector<Scalar>{0.7});
        const Form u = test::random_form(W), df = test::random_form(W);
        Form dm = test::random_form(V);
        dm.scale(cell);
        std::vector<const Form*> dx{&da, &dl, &dh, &one, &df, &dm};
        dx.resize(x.size());
        for (Linearization kind : {Linearization::Piecewise, Linearization::Approximate}) {
            const std::string what = c.name + " " + to_string(kind);
            const auto Ct = C->tangent_operator({}, kind), Rt = R->tangent_operator({}, kind);
            const auto Ca = C->adjoint_operator({}, kind), Ra = R->adjoint_operator({}, kind);
            const ir::Program pt = ir::lower(*Ct, false), pa = ir::lower(*Ca, false);
            EXPECT_EQ(pt.opaque_steps(), 0) << what << "\n" << Ct->explain();
            expect_same(Ct, Rt, with(x, dx), static_cast<int>(pt.steps().size()), what + " tangent");
            expect_same(Ca, Ra, with(x, {&u}), static_cast<int>(pa.steps().size()) - pa.opaque_steps(), what + " adjoint");
            EXPECT_EQ(opaque_field_steps(*Ca), 0) << what << "\n" << Ca->explain();
        }
    }
}

TEST(Kernels, SharedBudgetsRunGeneratedKernels)
{
    // Donor-cell substeps and a limiter that counts cell sources, in one graph with every input: values, tangent and adjoint,
    // periodic on dual cells and between walls on primal ones.
    for (const bool periodic : {true, false})
        for (const GridMapping& mapping : {periodic ? GridMapping::straight_on_primal() : GridMapping::twisted_on_primal()}) {
            const std::string what = std::string(periodic ? "periodic " : "walls ") + test::mapping_name(mapping);
            SCOPED_TRACE(what);
            const auto M = test::make_box_manifold(2, {12, 12, 12}, {1, 1, 1}, {periodic, true, true}, mapping, 2);
            const auto V = M->space(2, Orientation::Twisted), W = M->space(1, Orientation::Twisted);
            const auto steps = GlobalSpace::create(M, 1);
            const auto d = ExteriorDerivative::create(W);
            const Expr a = Expr::argument(V, "a"), mu = Expr::argument(V, "mu"), G = Expr::argument(W, "G"), H = Expr::argument(W, "H"),
                       L = Expr::argument(V, "L"), S = Expr::argument(V, "S"), t = Expr::argument(steps, "dt");
            const ScalarExpr dt = component(t, 0);
            const Expr low = (*DonorCellFlux::create(V, 2))(a, dt, {G, mu}), state = a - dt * (*d)(low);
            const auto r = FluxLimiter::create(V)->limit(state, 0.1 * mu, 1.5 * mu, dt * (H - low), {dt * L, dt * S});
            const Expr y = state - (*d)(r.flux) - r.losses + r.gains;
            const auto C = ComposedOperator::create(y, {a, mu, G, H, L, S, t}, "shared budget", ComposedOptions{Evaluation::Compiled});
            const auto R = ComposedOperator::create(y, {a, mu, G, H, L, S, t}, "shared budget", ComposedOptions{Evaluation::PerNode});
            Form fa = test::random_form(V), fmu = test::random_form(V);
            VecShift(fa.global_vec(), 1);
            VecShift(fmu.global_vec(), 3);
            const Form fG = test::random_form(W), fH = test::random_form(W), fL = test::random_form(V), fS = test::random_form(V),
                       one = steps->form(std::vector<Scalar>{0.4});
            const std::vector<const Form*> x{&fa, &fmu, &fG, &fH, &fL, &fS, &one};
            const ir::Program pc = ir::lower(*C, false);
            EXPECT_EQ(pc.opaque_steps(), 0) << C->explain();
            expect_same(C, R, x, static_cast<int>(pc.steps().size()), what);
            std::vector<Form> dx;
            for (const Form* f : x) dx.push_back(test::random_form(f->space_ptr()));
            std::vector<const Form*> xd = x, xu = x;
            for (const Form& f : dx) xd.push_back(&f);
            xu.push_back(&dx[0]);
            const auto Ct = C->tangent_operator({}, Linearization::Piecewise), Rt = R->tangent_operator({}, Linearization::Piecewise);
            const auto Ca = C->adjoint_operator({}, Linearization::Piecewise), Ra = R->adjoint_operator({}, Linearization::Piecewise);
            const ir::Program pt = ir::lower(*Ct, false), pa = ir::lower(*Ca, false);
            EXPECT_EQ(pt.opaque_steps(), 0) << Ct->explain();
            expect_same(Ct, Rt, xd, static_cast<int>(pt.steps().size()), what + " tangent");
            expect_same(Ca, Ra, xu, static_cast<int>(pa.steps().size()) - pa.opaque_steps(), what + " adjoint");
            EXPECT_EQ(opaque_field_steps(*Ca), 0) << Ca->explain();
        }
}
