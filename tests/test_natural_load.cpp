// natural_load: the boundary term of weak forms with every star's own basis.
// Exact wall integrals, a symmetric boundary value problem with natural data on
// all or some faces, consistency between regions, refused arguments.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <string>
#include <vector>

#include "common.hpp"

using namespace declib;

namespace {

enum class Grid { Uniform, UniformDual, ShiftedDual, ShiftedBoth, Stretched, Wavy, Curved };

const char* name(Grid g)
{
    switch (g) {
    case Grid::Uniform: return "uniform";
    case Grid::UniformDual: return "uniform dual";
    case Grid::ShiftedDual: return "shifted dual";
    case Grid::ShiftedBoth: return "shifted both";
    case Grid::Stretched: return "stretched";
    case Grid::Wavy: return "wavy";
    default: return "curved walls";
    }
}

// The unit box, cut into N cells per axis. Stretched and Wavy keep the box; Curved bends its walls.
template <int Dim>
std::shared_ptr<const DiscreteManifold> build(Grid kind, PetscInt N, int width, const GridMapping& mapping)
{
    typename stag::Topology<Dim>::Options t;
    t.cells.fill(N);
    t.boundary.fill(stag::Boundary::Ghosted);
    t.stencil_width = width;
    auto topo = stag::Topology<Dim>::create(PETSC_COMM_WORLD, t);
    if (kind != Grid::Stretched && kind != Grid::Wavy && kind != Grid::Curved) {
        typename stag::RectilinearGeometry<Dim>::Options o;
        if (kind == Grid::UniformDual) o.layout.fill(stag::AxisLayout::UniformDual);
        if (kind == Grid::ShiftedDual) o.layout.fill(stag::AxisLayout::ShiftedDual);
        if (kind == Grid::ShiftedBoth) o.layout.fill(stag::AxisLayout::ShiftedBoth);
        return DiscreteManifold::create(topo, stag::RectilinearGeometry<Dim>::create(topo, o), mapping);
    }
    typename stag::AnalyticGeometry<Dim>::Options o;
    o.orthogonal = kind == Grid::Stretched;
    o.map = [kind](std::span<const Real> xi, std::span<Real> x) {
        for (std::size_t p = 0; p < xi.size(); p += Dim) {
            Real product = 0.04;
            for (int a = 0; a < Dim; ++a) product *= std::sin(2 * test::pi * xi[p + a]);
            for (int a = 0; a < Dim; ++a) {
                const Real s = xi[p + a], next = xi[p + (a + 1) % Dim];
                x[p + a] = kind == Grid::Stretched ? s + 0.05 * std::sin(2 * test::pi * s)
                           : kind == Grid::Wavy    ? s + product
                                                   : s + 0.04 * std::sin(2 * next + a);
            }
        }
    };
    return DiscreteManifold::create(topo, stag::AnalyticGeometry<Dim>::create(topo, o), mapping);
}

// N, or on a line the cells that give every rank more than a stencil width.
PetscInt fit(int n, PetscInt N, int width)
{
    PetscMPIInt size;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    return n == 1 ? std::max<PetscInt>(N, (width + 1) * size) : N;
}

std::shared_ptr<const DiscreteManifold> grid(int n, Grid kind, PetscInt N, int width,
                                             const GridMapping& mapping = GridMapping::straight_on_primal())
{
    return n == 1 ? build<1>(kind, N, width, mapping)
         : n == 2 ? build<2>(kind, N, width, mapping)
                  : build<3>(kind, N, width, mapping);
}

struct Star {
    const char* name;
    HodgeOptions options;
    bool any_map; // runs on non-orthogonal maps
    int width;
    PetscInt cells; // a grid the star accepts on every layout
    Real rate[2];   // least rate of the largest error of u (0-forms) and of du
    bool rectilinear = false; // runs on rectilinear grids only
    [[nodiscard]] bool runs_on(Grid g) const
    {
        return g < Grid::Stretched || (!rectilinear && (any_map || g == Grid::Stretched));
    }
};

HodgeOptions collocation(int order)
{
    HodgeOptions o(HodgeScheme::Collocation);
    o.order = order;
    return o;
}

// Pam and Full with every star sparse from the primal complex, the mass matrix.
HodgeOptions high_order(int order, HighOrderVariant variant)
{
    HodgeOptions o = HodgeOptions::high_order(order, variant);
    o.sparse_from.fill(Complex::Primal);
    return o;
}

const std::vector<Star>& stars()
{
    static const std::vector<Star> list{{"diagonal", {}, false, 1, 8, {1.7, 1.6}},
                                        {"metric-averaged", HodgeOptions(HodgeScheme::MetricAveraged), true, 1, 8, {1.7, 1.6}},
                                        {"discrete-geometric", HodgeOptions(HodgeScheme::DiscreteGeometric), true, 1, 8, {1.6, 1.6}},
                                        {"whitney", HodgeOptions::galerkin(), true, 1, 8, {1.7, 1.6}},
                                        {"collocation 4", collocation(4), true, 3, 10, {2.4, 1.7}},
                                        {"collocation 6", collocation(6), true, 5, 20, {3.5, 2.6}},
                                        {"mgd 4", HodgeOptions::mgd(4), true, 3, 8, {3.4, 2.5}},
                                        {"mgd 6", HodgeOptions::mgd(6), true, 5, 12, {5.2, 3.8}},
                                        {"pam 4", high_order(4, HighOrderVariant::Pam), false, 1, 10, {1.7, 0.9}, true},
                                        {"pam 6", high_order(6, HighOrderVariant::Pam), false, 2, 12, {1.7, 0.9}, true},
                                        {"full 4", high_order(4, HighOrderVariant::Full), false, 1, 10, {1.7, 0.9}, true},
                                        {"full 6", high_order(6, HighOrderVariant::Full), false, 2, 12, {1.7, 0.9}, true}};
    return list;
}

// Constant forms as values per axis set.
using Components = std::array<Real, 8>;

// The sign that sorts dx^A dx^B, 0 if they share an axis.
Real sort_sign(unsigned A, unsigned B)
{
    if (A & B) return 0;
    int swaps = 0;
    for (int a = 0; a < 3; ++a)
        if ((B >> a) & 1u) swaps += std::popcount(A >> (a + 1));
    return swaps % 2 ? -1 : 1;
}

Components star(const Components& w, int n)
{
    Components out{};
    const unsigned all = (1u << n) - 1u;
    for (unsigned A = 0; A <= all; ++A) out[all & ~A] += sort_sign(A, all & ~A) * w[A];
    return out;
}

// The plane wave u = a cos(k.x + phase) of degree j with du = -sin (k ^ a) and
// delta du = cos (k . (k ^ a)), where k . is the contraction with k.
struct Wave {
    int n, j;
    std::array<Real, 3> k{1.1, -0.8, 0.6};
    Real phase = 0.4;
    Components a{}, ka{}, kka{};

    Wave(int dim, int degree) : n(dim), j(degree)
    {
        for (unsigned A = 0; A < (1u << n); ++A)
            if (std::popcount(A) == j) a[A] = 1 - 0.3 * static_cast<Real>(A);
        for (unsigned A = 0; A < (1u << n); ++A)
            for (int b = 0; b < n; ++b) ka[A | (1u << b)] += sort_sign(1u << b, A) * k[static_cast<std::size_t>(b)] * a[A];
        for (unsigned A = 0; A < (1u << n); ++A)
            for (int b = 0; b < n; ++b)
                if ((A >> b) & 1u) {
                    const unsigned rest = A & ~(1u << b);
                    kka[rest] += sort_sign(1u << b, rest) * k[static_cast<std::size_t>(b)] * ka[A];
                }
    }

    // c * f(k.x + phase), in the component order of the library.
    [[nodiscard]] FormFunction field(const Components& c, int degree, bool cosine, Real scale = 1) const
    {
        std::vector<Real> values;
        for (unsigned A : test::basis(n, degree)) values.push_back(scale * c[A]);
        return [*this, values, cosine](std::span<const Real> x, std::span<Scalar> out) {
            Real t = phase;
            for (int b = 0; b < n; ++b) t += k[static_cast<std::size_t>(b)] * x[static_cast<std::size_t>(b)];
            for (std::size_t c = 0; c < values.size(); ++c) out[c] = values[c] * (cosine ? std::cos(t) : std::sin(t));
        };
    }
    [[nodiscard]] FormFunction u() const { return field(a, j, true); }
    [[nodiscard]] FormFunction star_du() const { return field(star(ka, n), n - 1 - j, false, -1); }
    // delta du + u
    [[nodiscard]] FormFunction source() const
    {
        Components c = kka;
        for (std::size_t i = 0; i < c.size(); ++i) c[i] += a[i];
        return field(c, j, true);
    }
};

FieldKind kind_of(int n, int degree) { return n == 2 && degree == 1 ? FieldKind::OneForm : FieldKind::Components; }

// The symmetric mass matrix of a star, V to V (pairing signs removed).
OpPtr mass_matrix(const SpacePtr& V, const HodgeOptions& h)
{
    const auto s = std::dynamic_pointer_cast<const HodgeStar>(HodgeStar::create(V, h));
    const bool sparse = h.scheme == HodgeScheme::Diagonal || h.scheme == HodgeScheme::HighOrder;
    const OpPtr m = sparse ? OpPtr(s) : s->mass();
    Vec signs = TopologicalPairing::signs(*V);
    Form d = V->zeros();
    EXPECT_EQ(VecCopy(signs, d.global_vec()), PETSC_SUCCESS);
    VecDestroy(&signs);
    return diagonal(std::move(d)) * layout_identity(m->range(), V) * m;
}

Form product(const OpPtr& A, const Form& x)
{
    Form y = A->range()->zeros();
    A->apply(x, y);
    return y;
}

// (D^T M_{j+1} D + M_j) u = M_j f + load, the weak form of delta du + u = f with
// tr *du given on every face, or on the high faces with u given on the low ones.
// Relative error in the largest value: of u for 0-forms, of du above (the rest of
// u is only as accurate as the mass matrix applied to the point data of f).
enum class Data { Natural, Mixed };

Real solve_error(int n, int j, Grid kind, PetscInt N, const Star& s, Data data)
{
    const auto M = grid(n, kind, N, s.width);
    const Wave w(n, j);
    SpacePtr V = M->space(j, Orientation::Straight);
    std::vector<EssentialCondition> essential;
    for (int a = 0; a < n; ++a)
        for (Side side : {Side::Low, Side::High}) {
            if (data == Data::Natural || side == Side::High) continue;
            EssentialCondition c;
            c.region = BoundaryRegion::face(a, side);
            c.value = w.u();
            c.kind = kind_of(n, j);
            essential.push_back(std::move(c));
        }
    if (!essential.empty()) V = V->with_essential(essential);
    const Quadrature quad{10};
    const OpPtr D = ExteriorDerivative::create(V);
    const OpPtr M0 = mass_matrix(V, s.options), M1 = mass_matrix(D->range(), s.options);
    Form b = product(M0, V->from_function(w.source(), kind_of(n, j), quad));
    if (data == Data::Natural)
        b.axpy(1, natural_load(V, BoundaryRegion::all(), w.star_du(), kind_of(n, n - 1 - j), s.options));
    else
        for (int a = 0; a < n; ++a)
            b.axpy(1, natural_load(V, BoundaryRegion::face(a, Side::High), w.star_du(), kind_of(n, n - 1 - j), s.options));
    LinearSolverOptions o;
    o.rtol = 1e-13;
    o.atol = 1e-50;
    o.max_it = 5000;
    o.mat_type = MATAIJ;
    o.ksp_type = KSPCG;
    o.pc_type = PCJACOBI;
    LinearSolver solver(PETSC_COMM_WORLD, o);
    solver.set_problem(LinearProblem::create(transpose(D) * M1 * D + M0, b));
    Form x = V->zeros();
    (void)solver.solve(x);
    const Form exact = V->from_function(w.u(), kind_of(n, j), quad);
    if (j == 0) return test::diff_max(x, exact) / exact.norm_max();
    const Form dx = product(D, x), de = product(D, exact);
    return test::diff_max(dx, de) / de.norm_max();
}

} // namespace

TEST(NaturalLoad, WallIntegrals)
{
    // sum_i load_i R(tau)_i = int_F tau ^ omega: exact on one flat face for constant
    // forms, and by Stokes' theorem on a region with curved walls,
    // int_{dM} x^0 omega = int_M dx^0 ^ omega = |M| when dx^0 ^ omega = vol.
    for (const Star& s : stars())
        for (int n = 1; n <= 3; ++n)
            for (Grid kind : {Grid::Uniform, Grid::UniformDual, Grid::ShiftedDual, Grid::ShiftedBoth, Grid::Stretched,
                              Grid::Wavy}) {
                if (!s.runs_on(kind) || (kind == Grid::Wavy && n == 1)) continue;
                if (!s.rectilinear && (kind == Grid::ShiftedDual || kind == Grid::ShiftedBoth)) continue;
                const auto M = grid(n, kind, fit(n, s.cells, s.width), s.width);
                for (int j = 0; j < n; ++j) {
                    const SpacePtr V = M->space(j, Orientation::Straight);
                    const auto taus = test::basis(n, j), omegas = test::basis(n, n - 1 - j);
                    // tau = sum of all dx^A, omega = sum of c_B dx^B
                    const Form tau = V->from_function(
                        [](std::span<const Real>, std::span<Scalar> v) { std::fill(v.begin(), v.end(), Scalar(1)); },
                        kind_of(n, j), Quadrature{8});
                    const FormFunction omega = [](std::span<const Real>, std::span<Scalar> v) {
                        for (std::size_t c = 0; c < v.size(); ++c) v[c] = 1 + 0.5 * static_cast<Real>(c);
                    };
                    for (int a = 0; a < n; ++a)
                        for (Side side : {Side::Low, Side::High}) {
                            const unsigned face = ((1u << n) - 1u) & ~(1u << a);
                            Real want = 0;
                            for (unsigned A : taus)
                                for (std::size_t c = 0; c < omegas.size(); ++c)
                                    if ((A | omegas[c]) == face)
                                        want += sort_sign(A, omegas[c]) * (1 + 0.5 * static_cast<Real>(c));
                            want *= (side == Side::High ? 1 : -1) * (a % 2 ? -1 : 1);
                            const Form load = natural_load(V, BoundaryRegion::face(a, side), omega,
                                                           kind_of(n, n - 1 - j), s.options);
                            // On the wavy grid the reference components of a constant form are not
                            // constant along the wall: the order of the star.
                            const bool averaged = s.options.scheme == HodgeScheme::MetricAveraged ||
                                                  s.options.scheme == HodgeScheme::DiscreteGeometric;
                            const Real tol = kind < Grid::Stretched ? 1e-11
                                             : averaged || s.options.scheme == HodgeScheme::Diagonal ? 0.05
                                                                                                     : 0.01;
                            EXPECT_NEAR(test::dot(load, tau), want, tol)
                                << s.name << " n=" << n << " j=" << j << " axis " << a << " " << name(kind);
                        }
                }
            }
    // Curved walls, n = 2: x^0 dx^1, whose integral over the boundary is the area.
    for (const Star& s : stars()) {
        if (!s.any_map) continue;
        const auto M = grid(2, Grid::Curved, 16, s.width);
        const SpacePtr V = M->space(0, Orientation::Straight);
        const Form x0 = V->from_function([](std::span<const Real> x, std::span<Scalar> v) { v[0] = x[0]; });
        const Form load = natural_load(V, BoundaryRegion::all(), [](std::span<const Real>, std::span<Scalar> v) {
            v[0] = 0, v[1] = 1;
        }, FieldKind::OneForm, s.options);
        Real area = 0;
        PetscScalar sum;
        VecSum(M->space(2, Orientation::Straight)
                   ->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, FieldKind::Components,
                                   Quadrature{10})
                   .global_vec(),
               &sum);
        area = PetscRealPart(sum);
        EXPECT_NEAR(test::dot(load, x0), area, s.options.effective_order() > 2 ? 1e-5 : 1e-2) << s.name;
    }
}

// The rate between N and M cells, printed on rank 0.
Real solve_rate(int n, int j, Grid kind, PetscInt N, PetscInt M, const Star& s, Data data)
{
    const Real e1 = solve_error(n, j, kind, N, s, data), e2 = solve_error(n, j, kind, M, s, data);
    const Real rate = std::log(e1 / e2) / std::log(static_cast<Real>(M) / static_cast<Real>(N));
    PetscMPIInt rank;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    if (rank == 0)
        std::printf("n=%d j=%d %-18s %-12s %s: %.2e %.2e rate %.2f\n", n, j, s.name, name(kind),
                    data == Data::Natural ? "natural" : "mixed", e1, e2, rate);
    return rate;
}

TEST(NaturalLoad, BoundaryValueProblems)
{
    // Natural data on every face, and on the high faces with u given on the low
    // ones: the largest error of u (j = 0) or du (j > 0) falls as with essential
    // data. The de Rham integrals over dual boundary cells leave it at O(1) for the
    // stars of order 4 and 6.
    for (const Star& s : stars()) {
        for (int j = 0; j < 2; ++j)
            for (Grid kind : {Grid::Uniform, Grid::Stretched, Grid::Wavy, Grid::Curved}) {
                if (!s.runs_on(kind)) continue;
                EXPECT_GT(solve_rate(2, j, kind, 2 * s.cells, 3 * s.cells, s, Data::Natural), s.rate[j != 0])
                    << s.name << " j=" << j << " " << name(kind);
            }
        // Pam and Full keep only the diagonal next to the walls of a uniform grid, which costs du
        // an order there, and close their rows on the shifted ones; 0-forms stay second order
        // everywhere (the vertices of the walls). Both as with essential data.
        for (Grid kind : {Grid::ShiftedDual, Grid::ShiftedBoth})
            for (int j = 0; j < 2 && s.rectilinear; ++j)
                EXPECT_GT(solve_rate(2, j, kind, 2 * s.cells, 3 * s.cells, s, Data::Natural), 1.6)
                    << s.name << " j=" << j << " " << name(kind);
        EXPECT_GT(solve_rate(2, 0, Grid::Uniform, 2 * s.cells, 3 * s.cells, s, Data::Mixed), s.rate[0]) << s.name;
        EXPECT_GT(solve_rate(2, 1, Grid::Uniform, 2 * s.cells, 3 * s.cells, s, Data::Mixed), s.rate[1]) << s.name;
        EXPECT_GT(solve_rate(1, 0, Grid::Uniform, 2 * s.cells, 3 * s.cells, s, Data::Natural), s.rate[0]) << s.name;
    }
}

TEST(NaturalLoad, BoundaryValueProblems3D)
{
    for (const Star& s : stars()) {
        if (s.options.effective_order() > 4) continue;
        for (int j = 0; j < 3; ++j)
            for (Grid kind : {Grid::Uniform, Grid::Curved}) {
                if (!s.runs_on(kind)) continue;
                // The second-order stars are first order for 1-forms in the largest error, next to
                // the edges of the box, and so are Pam and Full next to the walls.
                const bool edges = j > 0 && (s.rectilinear || (j == 1 && s.options.effective_order() == 2));
                EXPECT_GT(solve_rate(3, j, kind, s.cells, s.cells + 4, s, Data::Natural),
                          edges ? 0.9 : s.rate[j != 0] - 0.2)
                    << s.name << " j=" << j << " " << name(kind);
            }
    }
}

TEST(NaturalLoad, RegionsAndHosts)
{
    // The load of the whole boundary is the sum over its faces, and twisted forms
    // on the primal complex have the load of straight ones.
    for (int n = 1; n <= 3; ++n)
        for (int j = 0; j < n; ++j) {
            const Wave w(n, j);
            const HodgeOptions h = HodgeOptions::mgd(4);
            const FieldKind kind = kind_of(n, n - 1 - j);
            const SpacePtr V = grid(n, Grid::Curved, fit(n, 8, 3), 3)->space(j, Orientation::Straight);
            const Form all = natural_load(V, BoundaryRegion::all(), w.star_du(), kind, h);
            Form sum = V->zeros();
            for (int a = 0; a < n; ++a)
                for (Side side : {Side::Low, Side::High})
                    sum.axpy(1, natural_load(V, BoundaryRegion::face(a, side), w.star_du(), kind, h));
            EXPECT_LT(test::diff_max(all, sum), 1e-14 * all.norm_max());
            const SpacePtr T =
                grid(n, Grid::Curved, fit(n, 8, 3), 3, GridMapping::twisted_on_primal())->space(j, Orientation::Twisted);
            const Form twisted = natural_load(T, BoundaryRegion::all(), w.star_du(), kind, h);
            Vec d;
            PetscReal norm;
            VecDuplicate(all.global_vec(), &d);
            VecWAXPY(d, -1, all.global_vec(), twisted.global_vec());
            VecNorm(d, NORM_INFINITY, &norm);
            VecDestroy(&d);
            EXPECT_LT(norm, 1e-14 * all.norm_max());
        }
}

TEST(NaturalLoad, Refused)
{
    const FormFunction one = [](std::span<const Real>, std::span<Scalar> v) { std::fill(v.begin(), v.end(), Scalar(1)); };
    const auto M = grid(2, Grid::Uniform, 8, 1);
    const auto all = BoundaryRegion::all();
    const auto V = M->space(0, Orientation::Straight);
    EXPECT_THROW((void)natural_load(nullptr, all, one, FieldKind::OneForm), Error);
    EXPECT_THROW((void)natural_load(M->space(0, Orientation::Twisted), all, one, FieldKind::OneForm), TypeError);
    EXPECT_THROW((void)natural_load(V->boundary_space(), all, one, FieldKind::OneForm), TypeError);
    EXPECT_THROW((void)natural_load(M->space(2, Orientation::Straight), all, one, FieldKind::Components), TypeError);
    EXPECT_THROW((void)natural_load(V, all, one, FieldKind::Components), TypeError); // a 1-form in 2D must say how it is read
    EXPECT_THROW((void)natural_load(V, BoundaryRegion::label("wall", 1), one, FieldKind::OneForm), TypeError);
    EXPECT_THROW((void)natural_load(grid(2, Grid::Stretched, 10, 1)->space(0, Orientation::Straight), all, one,
                                    FieldKind::OneForm, HodgeOptions::high_order(4, HighOrderVariant::Full)),
                 TypeError); // the Pam and Full stars need a rectilinear geometry
    EXPECT_THROW((void)natural_load(grid(2, Grid::Wavy, 8, 1)->space(0, Orientation::Straight), all, one, FieldKind::OneForm),
                 TypeError); // the diagonal star needs an orthogonal geometry
    const auto P = test::make_manifold(2, 8, true)->space(0, Orientation::Straight);
    EXPECT_THROW((void)natural_load(P, BoundaryRegion::face(0, Side::Low), one, FieldKind::OneForm), TypeError);
    EXPECT_EQ(natural_load(P, all, one, FieldKind::OneForm).norm_max(), 0);
}
