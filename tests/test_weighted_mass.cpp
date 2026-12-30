// Tests of WeightedMass, the mass matrix of a Hodge star with a weight at
// every vertex: with every star and grid the weight 1 gives the star's mass
// matrix to round-off, the matrix is symmetric, each vertex has a positive
// semidefinite part, the density is the transpose in the weight; partial
// applications, assembly and derivatives; convergence to the weighted
// integral.

#include <array>
#include <cmath>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "mapped_common.hpp"
#include "operator_contract.hpp"

using namespace declib;
using namespace declib::test::mapped;

namespace {

constexpr std::array<bool, 3> all_periodic{true, true, true};
constexpr std::array<bool, 3> all_walls{false, false, false};

// x = xi + eps prod_b sin(2 pi xi_b), whose components couple in the metric.
std::shared_ptr<const DiscreteManifold> wavy(int n, PetscInt N, bool walls, int width, Real eps = 0.03)
{
    const Perturbed pm{n, eps};
    return analytic_manifold(n, walls ? all_walls : all_periodic, [&](auto& o) {
        o.map = pm.map();
        o.jacobian = pm.jacobian();
    }, {N, N, N}, GridMapping::straight_on_primal(), width);
}

struct Star {
    std::string name;
    HodgeOptions options;
    PetscInt cells;  // least cells per axis
    int width;       // stencil width of the topology
    bool mapped;     // has a form on grids whose metric couples the components
};

// A square: the wavy map, or a uniform grid for the stars that need one.
std::shared_ptr<const DiscreteManifold> grid_of(const Star& s, PetscInt N, bool walls)
{
    if (s.mapped) return wavy(2, N, walls, s.width);
    return test::make_manifold(2, N, !walls, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, s.width);
}

std::vector<Star> stars()
{
    using CV = CollocationVariant;
    std::vector<Star> s{
        {"diagonal", HodgeOptions(), 6, 1, false},
        {"metric-averaged", HodgeOptions::metric_averaged(), 6, 1, true},
        {"discrete-geometric", HodgeOptions::discrete_geometric(), 6, 1, true},
        {"whitney", HodgeOptions::galerkin(), 6, 3, true},
        {"galerkin 4", HodgeOptions::mgd(4), 8, 5, true},
    };
    for (int order : {4, 6})
        for (MetricStencil m : {MetricStencil::Averaged, MetricStencil::Split, MetricStencil::Collocated})
            s.push_back({"collocation " + std::to_string(order) + " stencil " + std::to_string(static_cast<int>(m)),
                         HodgeOptions::collocation(order, CV::CrossPaired, m), order == 4 ? 10 : 14, order == 4 ? 1 : 2, true});
    return s;
}

// The star's own mass matrix on the primal side.
OpPtr mass_of(const SpacePtr& V, HodgeOptions h, MaterialPtr material = nullptr)
{
    h.sparse_from.fill(Complex::Primal);
    const auto star = HodgeStar::create(V, h, std::move(material));
    return h.scheme == HodgeScheme::Diagonal ? OpPtr(star) : star->mass();
}

Form one(const SpacePtr& V)
{
    Form f = V->zeros();
    VecSet(f.global_vec(), 1);
    return f;
}

Real sum(const Form& f)
{
    PetscScalar s = 0;
    VecSum(f.global_vec(), &s);
    return PetscRealPart(s);
}

Real least(const Form& f)
{
    PetscReal v = 0;
    VecMin(f.global_vec(), nullptr, &v);
    return v;
}

void check(const SpacePtr& V, const Star& star, const std::string& what, MaterialPtr material = nullptr)
{
    SCOPED_TRACE(what + " " + star.name + " k=" + std::to_string(V->type().degree));
    std::shared_ptr<const WeightedMass> W;
    ASSERT_NO_THROW(W = WeightedMass::create(V, star.options, material));
    const Form a = test::random_form(V), b = test::random_form(V), w = test::random_form(W->left());
    // The weight 1. The proxies of two mass matrices can differ by the sign of a row.
    const Form ma = (*W)(one(W->left()), a);
    Form ref = (*mass_of(V, star.options, material))(a);
    EXPECT_GT(test::dot(a, ma), 0);
    Form flip = ref.copy();
    VecPointwiseDivide(flip.global_vec(), ref.global_vec(), ma.global_vec());
    VecAbs(flip.global_vec());
    VecAXPY(flip.global_vec(), -1, one(V).global_vec());
    VecPointwiseMult(flip.global_vec(), flip.global_vec(), ma.global_vec());
    EXPECT_LT(flip.norm_max(), 1e-11 * ma.norm_max()) << "weight 1";
    // Symmetry.
    const Form wa = (*W)(w, a), wb = (*W)(w, b);
    const Real scale = std::abs(test::dot(b, ma)) + test::dot(a, ma);
    EXPECT_NEAR(test::dot(b, wa), test::dot(a, wb), 1e-12 * scale) << "symmetry";
    // The density.
    Form rho = W->left()->zeros(), sq = W->left()->zeros();
    W->density(a, b, rho);
    W->density(a, a, sq);
    EXPECT_NEAR(test::dot(w, rho), test::dot(a, wb), 1e-12 * scale) << "transpose in the weight";
    EXPECT_NEAR(sum(rho), test::dot(b, ma), 1e-12 * scale) << "sum of the density";
    EXPECT_GE(least(sq), -1e-14 * scale) << "a^T M_v a";
}

} // namespace

TEST(WeightedMass, SplitsTheMassMatrixByVertices)
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    for (const Star& s : stars())
        // In 3D the discrete geometric star is not diagonally dominant.
        for (int n = 1; n <= (s.cells > 6 || s.options.scheme == HodgeScheme::DiscreteGeometric ? 2 : 3); ++n)
            for (bool walls : {false, true}) {
                const PetscInt N = s.cells * (n == 1 ? size : std::min(size, 2));
                const std::string what = std::to_string(n) + "D" + (walls ? " walls" : " periodic");
                const auto M = test::make_manifold(n, N, !walls, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, s.width);
                for (int k = 0; k <= n; ++k) check(M->space(k, Orientation::Straight), s, what);
                if (!s.mapped || n == 1) continue;
                const auto P = wavy(n, N, walls, s.width);
                for (int k = 0; k <= n; ++k) check(P->space(k, Orientation::Straight), s, what + " wavy");
            }
}

TEST(WeightedMass, KeepsTheMaterialAndTheTwistedForms)
{
    const auto profile = [](std::span<const Real> x, std::span<Real> v) {
        const std::size_t P = v.size(), n = x.size() / P;
        for (std::size_t p = 0; p < P; ++p) v[p] = 1.5 + std::sin(2 * test::pi * x[p * n]);
    };
    for (const Star& s : stars()) {
        if (s.cells > 10) continue;
        const auto M = test::make_manifold(2, 2 * s.cells, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, s.width);
        for (int k = 0; k <= 2; ++k) check(M->space(k, Orientation::Straight), s, "material", Material::from_function(M->geometry_ptr(), profile));
        const auto T = test::make_manifold(2, 2 * s.cells, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, s.width);
        for (int k = 0; k <= 2; ++k) check(T->space(k, Orientation::Twisted), s, "twisted");
    }
}

TEST(WeightedMass, Contract)
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    for (const Star& s : stars()) {
        if (s.cells > 10) continue;
        for (bool walls : {false, true}) {
            const PetscInt N = s.cells * (size > 1 ? 2 : 1);
            const auto M = grid_of(s, N, walls);
            for (int k = 0; k <= 2; ++k) {
                const auto V = M->space(k, Orientation::Straight);
                const auto W = WeightedMass::create(V, s.options);
                test::check_bilinear_contract(W, test::random_form(W->left()), test::random_form(V),
                                              s.name + (walls ? " walls k=" : " periodic k=") + std::to_string(k));
            }
        }
    }
}

// e -> M[1/T] e and T -> its density in one graph, with the derivatives of
// both arguments.
TEST(WeightedMass, DerivativesInAGraph)
{
    for (const Star& s : stars()) {
        if (s.cells > 10) continue;
        const auto M = grid_of(s, 2 * s.cells, true);
        const auto V = M->space(1, Orientation::Straight);
        const auto W = WeightedMass::create(V, s.options);
        const Expr T = Expr::argument(W->left(), "T"), e = Expr::argument(V, "e");
        const std::vector<Expr> outs{(*W)(T, e), T * (*transpose_left(W))(e, e)};
        const auto G = ComposedOperator::create(outs, {T, e}, s.name);
        MultiForm x(G->domains()), v(G->domains()), w(G->ranges()), y(G->ranges()), z(G->domains());
        for (std::size_t i = 0; i < 2; ++i) {
            VecCopy(test::random_form(x[i].space_ptr()).global_vec(), x[i].global_vec());
            VecCopy(test::random_form(x[i].space_ptr()).global_vec(), v[i].global_vec());
            VecCopy(test::random_form(w[i].space_ptr()).global_vec(), w[i].global_vec());
        }
        G->apply_jacobian(x, v, y, Linearization::Exact);
        G->apply_jacobian_transpose(x, w, z, Linearization::Exact);
        Real l = 0, r = 0;
        for (std::size_t i = 0; i < 2; ++i) {
            l += test::dot(w[i], y[i]);
            r += test::dot(z[i], v[i]);
        }
        EXPECT_NEAR(l, r, 1e-12 * (std::abs(l) + 1)) << s.name;
        // Central differences: exact but for the cubic term, h^2 times a constant.
        const Real h = 1e-4;
        MultiForm p(G->domains()), m(G->domains()), fp(G->ranges()), fm(G->ranges());
        for (std::size_t i = 0; i < 2; ++i) {
            VecWAXPY(p[i].global_vec(), h, v[i].global_vec(), x[i].global_vec());
            VecWAXPY(m[i].global_vec(), -h, v[i].global_vec(), x[i].global_vec());
        }
        G->apply(p, fp);
        G->apply(m, fm);
        for (std::size_t i = 0; i < 2; ++i) {
            VecAXPY(fp[i].global_vec(), -1, fm[i].global_vec());
            VecScale(fp[i].global_vec(), 1 / (2 * h));
            EXPECT_LT(test::diff_max(fp[i], y[i]), 1e-6 * (1 + y[i].norm_max())) << s.name << " output " << i;
        }
    }
}

// a^T M[w] a converges to the integral of w |a|^2 at order 2 at least: the
// weight is a piecewise linear function.
TEST(WeightedMass, ConvergesToTheWeightedIntegral)
{
    const auto w = [](std::span<const Real> x, std::span<Real> v) {
        for (std::size_t p = 0; p < v.size(); ++p) v[p] = 2 + std::cos(4 * test::pi * x[2 * p]);
    };
    // a = cos(2 pi x) dy: the integral of (2 + cos 4 pi x) cos^2 is 5/4.
    const auto a = [](std::span<const Real> x, std::span<Real> v) {
        for (std::size_t p = 0; p < x.size() / 2; ++p) {
            v[2 * p] = 0;
            v[2 * p + 1] = std::cos(2 * test::pi * x[2 * p]);
        }
    };
    for (const Star& s : stars()) {
        Real err[2];
        for (int l = 0; l < 2; ++l) {
            const auto M = grid_of(s, 16 << l, false);
            const auto V = M->space(1, Orientation::Straight);
            const auto W = WeightedMass::create(V, s.options);
            const Form f = test::from_components(V, a);
            const Form g = test::from_components(W->left(), w);
            err[l] = std::abs(test::dot(f, (*W)(g, f)) - 1.25);
        }
        PetscPrintf(PETSC_COMM_WORLD, "  %-28s %.2e %.2e order %.2f\n", s.name.c_str(), static_cast<double>(err[0]),
                    static_cast<double>(err[1]), static_cast<double>(std::log2(err[0] / err[1])));
        // The diagonal star on a uniform grid is exact here.
        if (err[1] > 1e-12) EXPECT_GT(std::log2(err[0] / err[1]), 1.7) << s.name << " " << err[0] << " " << err[1];
    }
}

TEST(WeightedMass, RefusesWhatHasNoSuchForm)
{
    const auto M = test::make_manifold(2, 12, true);
    EXPECT_THROW((void)WeightedMass::create(M->space(1, Orientation::Twisted)), TypeError);
    EXPECT_THROW((void)WeightedMass::create(M->space(FormType{1, Orientation::Straight, Bundle::tangent(2)})), TypeError);
    EXPECT_THROW((void)WeightedMass::create(M->space(1, Orientation::Straight), HodgeOptions::high_order(4)), TypeError);
    // A strongly sheared map: no pairs of points, but the split stencil holds.
    const auto S = analytic_manifold(2, all_periodic, [](auto& o) {
        o.map = per_point(2, [](const Real* xi, Real* x) {
            x[0] = xi[0] + 0.35 * std::sin(2 * test::pi * xi[1]);
            x[1] = xi[1];
        }, 2);
    }, {16, 16, 16});
    const auto V = S->space(1, Orientation::Straight);
    EXPECT_THROW((void)WeightedMass::create(V, HodgeOptions::collocation(4)), TypeError);
    EXPECT_NO_THROW((void)WeightedMass::create(
        V, HodgeOptions::collocation(4, CollocationVariant::CrossPaired, MetricStencil::Split)));
}
