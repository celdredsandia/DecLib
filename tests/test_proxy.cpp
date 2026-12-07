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
                 const FormFunction& field, Complex uniform = Complex::Primal)
{
    auto M =
        test::make_manifold(c.n, N, periodic, GridMapping::straight_on_primal(), 1.0, PETSC_COMM_WORLD, 1, uniform);
    auto V = M->space(c.k, o, rank == 1 ? Bundle::scalar() : Bundle::trivial(rank));
    Form w = V->from_function(field, c.kind, {8});
    auto R = ProxyReconstruction::create(V, c.kind, at);
    Form p(R->range());
    R->apply(w, p);
    Form expect = R->range()->from_function(field, FieldKind::Components);
    return test::diff_max(p, expect);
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
        for (const auto& [periodic, uniform] : test::grid_kinds)
            for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                for (ProxyLocation at : {ProxyLocation::Cells, ProxyLocation::Vertices})
                    for (int rank : {1, 2}) {
                        const Real e =
                            proxy_error(c, 6, periodic, o, at, rank, constant(components(c) * rank), uniform);
                        EXPECT_LT(e, 1e-12) << "n=" << c.n << " k=" << c.k << " periodic=" << periodic
                                            << " uniform dual=" << (uniform == Complex::Dual)
                                            << " twisted=" << (o == Orientation::Twisted)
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
    for (Complex uniform : {Complex::Primal, Complex::Dual})
        for (const auto& c : cases())
            for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                const Real e =
                    proxy_error(c, 6, false, o, ProxyLocation::Cells, 1, multilinear(components(c)), uniform);
                EXPECT_LT(e, 1e-12) << "n=" << c.n << " k=" << c.k << " twisted=" << (o == Orientation::Twisted)
                                    << " uniform dual=" << (uniform == Complex::Dual);
            }
}

TEST(Proxy, AtLeastFirstOrderWithBoundaries)
{
    for (Complex uniform : {Complex::Primal, Complex::Dual})
        for (const auto& c : cases())
            for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                for (ProxyLocation at : {ProxyLocation::Cells, ProxyLocation::Vertices}) {
                    // The boundary vertices read the one cell beside them, whose midpoint is
                    // 3h/4 away with uniform dual cells: first order from 16 cells on.
                    const PetscInt N = c.n == 3 && uniform == Complex::Primal ? 8 : 16;
                    const auto f = smooth(components(c));
                    const Real e1 = proxy_error(c, N, false, o, at, 1, f, uniform);
                    const Real e2 = proxy_error(c, 2 * N, false, o, at, 1, f, uniform);
                    if (e1 < 1e-13) continue;
                    EXPECT_GT(std::log2(e1 / e2), 0.9) << "uniform dual=" << (uniform == Complex::Dual) << " n=" << c.n
                                                       << " k=" << c.k << " twisted=" << (o == Orientation::Twisted)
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
