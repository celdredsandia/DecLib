// Point values and vector proxies of cochains (ProxyReconstruction).
#include <cmath>
#include <vector>

#include "common.hpp"

using namespace declib;

namespace {

struct Case {
    int n;
    int k;
    FieldKind kind;
};

std::vector<Case> cases()
{
    std::vector<Case> out;
    for (int n : {2, 3}) {
        out.push_back({n, 0, FieldKind::Components});
        out.push_back({n, n, FieldKind::Components});
        out.push_back({n, 1, FieldKind::OneForm});
        out.push_back({n, n - 1, FieldKind::NMinusOneForm});
        if (n == 3) {
            out.push_back({n, 1, FieldKind::Components});
            out.push_back({n, 2, FieldKind::Components});
        }
    }
    out.push_back({1, 0, FieldKind::Components});
    out.push_back({1, 1, FieldKind::Components});
    return out;
}

// Smooth components g_b(x) = prod_a sin(2 pi x_a + phase(b, a)); `values` of them.
FormFunction smooth(int values)
{
    return [values](std::span<const Real> x, std::span<Scalar> out) {
        for (int b = 0; b < values; ++b) {
            Real v = 1;
            for (std::size_t a = 0; a < x.size(); ++a) v *= std::sin(2 * test::pi * x[a] + 0.3 + 0.7 * b + 1.1 * a);
            out[static_cast<std::size_t>(b)] = v;
        }
    };
}

// Multilinear components g_b(x) = prod_a (1 + (0.3 + 0.2 b) x_a - 0.1 a).
FormFunction multilinear(int values)
{
    return [values](std::span<const Real> x, std::span<Scalar> out) {
        for (int b = 0; b < values; ++b) {
            Real v = 1;
            for (std::size_t a = 0; a < x.size(); ++a) v *= 1 + (0.3 + 0.2 * b) * x[a] - 0.1 * static_cast<Real>(a);
            out[static_cast<std::size_t>(b)] = v;
        }
    };
}

FormFunction constant(int values)
{
    return [values](std::span<const Real>, std::span<Scalar> out) {
        for (int b = 0; b < values; ++b) out[static_cast<std::size_t>(b)] = 1.5 - 0.7 * b;
    };
}

int components(const Case& c)
{
    return c.kind == FieldKind::Components ? test::binomial(c.n, c.k) : c.n;
}

// Max error of the reconstruction of the de Rham map of `field` against `field` at the targets.
Real proxy_error(const Case& c, PetscInt N, bool periodic, Orientation o, ProxyLocation at, int rank,
                 const FormFunction& field, test::AxisLayout layout = test::AxisLayout::UniformPrimal, int order = 2)
{
    auto M = test::make_manifold(c.n, N, periodic, GridMapping::straight_on_primal(), 1.0, PETSC_COMM_WORLD, 1, layout);
    auto V = M->space(c.k, o, rank == 1 ? Bundle::scalar() : Bundle::trivial(rank));
    Form w = V->from_function(field, c.kind, {8});
    auto R = ProxyReconstruction::create(V, c.kind, at, order);
    Form p(R->range());
    R->apply(w, p);
    Form expect = R->range()->from_function(field, FieldKind::Components);
    return test::diff_max(p, expect);
}

// Tensor-product polynomial components of degree `deg` along every axis.
FormFunction polynomial(int values, int deg)
{
    return [values, deg](std::span<const Real> x, std::span<Scalar> out) {
        for (int b = 0; b < values; ++b) {
            Real v = 1;
            for (std::size_t a = 0; a < x.size(); ++a) {
                Real q = 0, xp = 1;
                for (int d = 0; d <= deg; ++d, xp *= x[a]) q += (0.5 + 0.1 * (b + 1) * (d + 1) - 0.05 * a) * xp;
                v *= q;
            }
            out[static_cast<std::size_t>(b)] = v;
        }
    };
}

// Cells (per rank) for the MGD reconstruction tests: at least `N`, and enough on 4 ranks.
PetscInt mgd_cells(int n, PetscInt N)
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    return std::max<PetscInt>(N, n == 1 ? 2 * size : 4);
}

} // namespace

TEST(Proxy, RangeIsAZeroFormAtTheTargets)
{
    auto M = test::make_manifold(3, 4, true);
    auto V = M->space(1, Orientation::Straight);
    auto Rc = ProxyReconstruction::create(V, FieldKind::OneForm);
    EXPECT_EQ(Rc->location(), ProxyLocation::Cells);
    EXPECT_EQ(Rc->range()->type().degree, 0);
    EXPECT_EQ(Rc->range()->cells().complex, Complex::Dual);
    EXPECT_EQ(Rc->range()->type().bundle.rank(), 3);
    auto Rv = ProxyReconstruction::create(V, FieldKind::OneForm, ProxyLocation::Vertices);
    EXPECT_EQ(Rv->range()->cells().complex, Complex::Primal);
    auto R0 = ProxyReconstruction::create(M->space(0, Orientation::Straight), FieldKind::Components);
    EXPECT_EQ(R0->range()->type().bundle.kind(), BundleKind::Scalar);
}

TEST(Proxy, RejectsReadingsThatDoNotFit)
{
    auto M2 = test::make_manifold(2, 4, true);
    EXPECT_THROW(ProxyReconstruction::create(M2->space(1, Orientation::Straight), FieldKind::Components), TypeError);
    auto M3 = test::make_manifold(3, 4, true);
    EXPECT_THROW(ProxyReconstruction::create(M3->space(2, Orientation::Straight), FieldKind::OneForm), TypeError);
    EXPECT_THROW(ProxyReconstruction::create(M3->space(1, Orientation::Straight), FieldKind::NMinusOneForm), TypeError);
    auto Mb = test::make_manifold(2, 4, false);
    EXPECT_THROW(ProxyReconstruction::create(Mb->boundary_space(0, Orientation::Straight), FieldKind::Components),
                 TypeError);
}

TEST(Proxy, ConstantFieldsAreExactEverywhere)
{
    for (const auto& c : cases())
        for (const auto& [periodic, layout] : test::grid_kinds)
            for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                for (ProxyLocation at : {ProxyLocation::Cells, ProxyLocation::Vertices})
                    for (int rank : {1, 2}) {
                        const Real e = proxy_error(c, 6, periodic, o, at, rank, constant(components(c) * rank), layout);
                        EXPECT_LT(e, 1e-12) << "n=" << c.n << " k=" << c.k << " periodic=" << periodic << " "
                                            << test::layout_label(layout) << " twisted=" << (o == Orientation::Twisted)
                                            << " vertices=" << (at == ProxyLocation::Vertices) << " r=" << rank;
                    }
}

TEST(Proxy, SecondOrderOnPeriodicGrids)
{
    for (const auto& c : cases())
        for (Orientation o : {Orientation::Straight, Orientation::Twisted})
            for (ProxyLocation at : {ProxyLocation::Cells, ProxyLocation::Vertices}) {
                const PetscInt N = c.n == 3 ? 8 : 16;
                const auto f = smooth(components(c));
                const Real e1 = proxy_error(c, N, true, o, at, 1, f);
                const Real e2 = proxy_error(c, 2 * N, true, o, at, 1, f);
                if (e1 < 1e-13) continue; // the targets are the form's own points
                const Real order = std::log2(e1 / e2);
                EXPECT_GT(order, c.n == 3 ? 1.7 : 1.8) << "n=" << c.n << " k=" << c.k << " twisted=" << (o == Orientation::Twisted)
                                      << " vertices=" << (at == ProxyLocation::Vertices) << " errors " << e1 << " " << e2;
            }
}

TEST(Proxy, CellProxiesAreExactForMultilinearFieldsWithBoundaries)
{
    // At the dual vertices the reconstruction interpolates linearly between
    // the midpoints of the cells' parts inside the domain, along each axis:
    // exact for multilinear fields with uniform primal cells (half dual
    // cells at the boundary) and with uniform dual cells (3h/2 primal cells,
    // dual vertices h from the boundary).
    for (test::AxisLayout layout : test::bounded_layouts)
        for (const auto& c : cases())
            for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                const Real e = proxy_error(c, 6, false, o, ProxyLocation::Cells, 1, multilinear(components(c)), layout);
                EXPECT_LT(e, 1e-12) << "n=" << c.n << " k=" << c.k << " twisted=" << (o == Orientation::Twisted) << " "
                                    << test::layout_label(layout);
            }
}

TEST(Proxy, AtLeastFirstOrderWithBoundaries)
{
    for (test::AxisLayout layout : test::bounded_layouts)
        for (const auto& c : cases())
            for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                for (ProxyLocation at : {ProxyLocation::Cells, ProxyLocation::Vertices}) {
                    // The boundary vertices read the one cell beside them, whose midpoint is
                    // 3h/4 away with uniform dual cells: first order from 16 cells on.
                    const PetscInt N = c.n == 3 && layout == test::AxisLayout::UniformPrimal ? 8 : 16;
                    const auto f = smooth(components(c));
                    const Real e1 = proxy_error(c, N, false, o, at, 1, f, layout);
                    const Real e2 = proxy_error(c, 2 * N, false, o, at, 1, f, layout);
                    if (e1 < 1e-13) continue;
                    EXPECT_GT(std::log2(e1 / e2), 0.9) << test::layout_label(layout) << " n=" << c.n << " k=" << c.k
                                                       << " twisted=" << (o == Orientation::Twisted)
                                                       << " vertices=" << (at == ProxyLocation::Vertices);
                }
}

TEST(Proxy, AssembledMatrixMatchesApply)
{
    auto M = test::make_manifold(3, 5, false);
    auto V = M->space(2, Orientation::Twisted);
    auto R = ProxyReconstruction::create(V, FieldKind::NMinusOneForm, ProxyLocation::Vertices);
    Form x = test::random_form(V);
    Form y(R->range()), z(R->range());
    R->apply(x, y);
    Mat A = R->assemble(MATAIJ);
    MatMult(A, x.global_vec(), z.global_vec());
    MatDestroy(&A);
    EXPECT_LT(test::diff_max(y, z), 1e-13);
    Form p = reconstruct_proxy(x, FieldKind::NMinusOneForm, ProxyLocation::Vertices);
    EXPECT_LT(test::diff_max(y, p), 1e-13);
    // <R x, y> = <x, R^T y>.
    Form q = test::random_form(R->range());
    Form rt(V);
    R->apply_transpose(q, rt);
    EXPECT_NEAR(test::dot(y, q), test::dot(x, rt), 1e-10);
}

// The MGD reconstruction (order 4 and 6) reproduces tensor-product
// polynomials of degree p - 1 = order - 2 along every axis (the degree its
// edge functions reproduce) at both targets, for every reading, both hosts
// and every bounded layout, up to the walls: the wall nodes of the dual
// basis are extrapolated at degree p.
TEST(MgdProxy, PolynomialsAreExact)
{
    for (int order : {4, 6})
        for (test::AxisLayout layout : test::bounded_layouts)
            for (const auto& c : cases())
                for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                    for (ProxyLocation at : {ProxyLocation::Cells, ProxyLocation::Vertices}) {
                        if (c.n == 3 && order == 6) continue; // cost
                        const auto f = polynomial(components(c), order - 2);
                        const Real e = proxy_error(c, mgd_cells(c.n, order + 1), false, o, at, 1, f, layout, order);
                        EXPECT_LT(e, 1e-10) << "order " << order << " " << test::layout_label(layout) << " n=" << c.n
                                            << " k=" << c.k << " twisted=" << (o == Orientation::Twisted)
                                            << " vertices=" << (at == ProxyLocation::Vertices);
                    }
}

// Rates of the MGD reconstruction of smooth fields: the order on periodic
// grids; with walls, p + 1 = order for 0-forms and p for the others (edge
// functions reproduce degree p - 1).
TEST(MgdProxy, ConvergesAtTheOrder)
{
    for (int order : {4, 6})
        for (bool periodic : {true, false})
            for (const auto& c : cases())
                for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                    for (ProxyLocation at : {ProxyLocation::Cells, ProxyLocation::Vertices}) {
                        if (c.n == 3 && order == 6) continue; // cost
                        const PetscInt N = c.n == 3 ? 8 : 16;
                        const auto f = smooth(components(c));
                        const Real e1 = proxy_error(c, N, periodic, o, at, 1, f, test::AxisLayout::UniformPrimal, order);
                        const Real e2 =
                            proxy_error(c, 2 * N, periodic, o, at, 1, f, test::AxisLayout::UniformPrimal, order);
                        if (e1 < 1e-13) continue; // the targets are the form's own points
                        const Real rate = std::log2(e1 / e2);
                        // Periodic grids: the order everywhere (the stencils are centred on
                        // the targets); walls: p + 1 for 0-forms, p for the others.
                        const int expect = periodic || c.k == 0 ? order : order - 1;
                        EXPECT_GT(rate, expect - 0.6)
                            << "order " << order << (periodic ? " periodic" : " bounded") << " n=" << c.n
                            << " k=" << c.k << " twisted=" << (o == Orientation::Twisted)
                            << " vertices=" << (at == ProxyLocation::Vertices) << " errors " << e1 << " " << e2;
                    }
}

// Assembled matrix, apply, transpose and the shorthand at order 4 (global
// indices: the stencils reach past the ghost layers on several ranks), and
// the errors.
TEST(MgdProxy, AssemblyTransposeAndErrors)
{
    auto M = test::make_manifold(3, mgd_cells(3, 6), false);
    for (auto o : {Orientation::Straight, Orientation::Twisted}) {
        auto V = M->space(2, o);
        auto R = ProxyReconstruction::create(V, FieldKind::NMinusOneForm, ProxyLocation::Vertices, 4);
        EXPECT_EQ(R->order(), 4);
        EXPECT_EQ(R->name(), "proxy_vertices4");
        Form x = test::random_form(V);
        Form y(R->range()), z(R->range());
        R->apply(x, y);
        Mat A = R->assemble(MATAIJ);
        MatMult(A, x.global_vec(), z.global_vec());
        MatDestroy(&A);
        EXPECT_LT(test::diff_max(y, z), 1e-13 * (y.norm_max() + 1));
        Form p = reconstruct_proxy(x, FieldKind::NMinusOneForm, ProxyLocation::Vertices, 4);
        EXPECT_LT(test::diff_max(y, p), 1e-13 * (y.norm_max() + 1));
        Form q = test::random_form(R->range());
        Form rt(V);
        R->apply_transpose(q, rt);
        EXPECT_NEAR(test::dot(y, q), test::dot(x, rt), 1e-10 * (std::abs(test::dot(y, q)) + 1));
    }
    EXPECT_THROW(ProxyReconstruction::create(M->space(0, Orientation::Straight), FieldKind::Components,
                                             ProxyLocation::Cells, 3),
                 TypeError);
    auto small = test::make_manifold(2, 4, true);
    EXPECT_THROW(ProxyReconstruction::create(small->space(0, Orientation::Straight), FieldKind::Components,
                                             ProxyLocation::Cells, 6),
                 TypeError);
}
