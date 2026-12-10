// Boundary Hodge stars of the Galerkin, discrete geometric and
// metric-averaged schemes on curved and non-orthogonal boundaries:
// symmetry, positivity, star-star, exactness for uniform fields on affine
// faces, reduction to the diagonal star, and convergence of the boundary
// inner product on curved faces.

#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"
#include "mapped_common.hpp"
#include "stag/reference_grid.hpp"

using namespace declib;
using namespace declib::test::mapped;

namespace {

constexpr std::array<bool, 3> bounded{false, false, false};
const std::array<HodgeScheme, 3> schemes = {HodgeScheme::Galerkin, HodgeScheme::DiscreteGeometric,
                                            HodgeScheme::MetricAveraged};

std::string scheme_name(HodgeScheme s)
{
    switch (s) {
    case HodgeScheme::Galerkin: return "galerkin";
    case HodgeScheme::DiscreteGeometric: return "dg";
    case HodgeScheme::MetricAveraged: return "ma";
    default: return "diagonal";
    }
}

Real rel(Scalar a, Scalar b) { return std::abs(a - b) / (1 + std::abs(a) + std::abs(b)); }

// An affine shear x = A xi: planar, non-orthogonal boundary faces.
const Real Ash[3][3] = {{1.0, 0.3, -0.2}, {0.1, 0.9, 0.25}, {-0.15, 0.2, 1.1}};

// A curved map whose boundary faces are curved and non-orthogonal:
// x_a = xi_a + eps sin(pi (xi_0 + 2 xi_1 + 3 xi_2) + a).

struct MapPair {
    MapFunction map, jacobian;
};

MapPair shear(int n)
{
    return {per_point(n, [n](const Real* xi, Real* x) {
                for (int a = 0; a < n; ++a) {
                    x[a] = 0;
                    for (int b = 0; b < n; ++b) x[a] += Ash[a][b] * xi[b];
                }
            }, n),
            per_point(n, [n](const Real*, Real* J) {
                for (int a = 0; a < n; ++a)
                    for (int b = 0; b < n; ++b) J[a * n + b] = Ash[a][b];
            }, n * n)};
}

MapPair twisted(int n, Real eps_twist = 0.03)
{
    auto phase = [n](const Real* xi) {
        Real p = 0;
        for (int b = 0; b < n; ++b) p += (b + 1) * xi[b];
        return test::pi * p;
    };
    return {per_point(n, [n, phase, eps_twist](const Real* xi, Real* x) {
                const Real p = phase(xi);
                for (int a = 0; a < n; ++a) x[a] = xi[a] + eps_twist * std::sin(p + a);
            }, n),
            per_point(n, [n, phase, eps_twist](const Real* xi, Real* J) {
                const Real p = phase(xi);
                for (int a = 0; a < n; ++a)
                    for (int b = 0; b < n; ++b)
                        J[a * n + b] = (a == b ? 1 : 0) + eps_twist * test::pi * (b + 1) * std::cos(p + a);
            }, n * n)};
}

std::shared_ptr<const DiscreteManifold> mapped_box(int n, const MapPair& mp, PetscInt N,
                                                   const GridMapping& m = GridMapping::straight_on_primal())
{
    return analytic_manifold(n, bounded, [&](auto& o) {
        o.map = mp.map;
        o.jacobian = mp.jacobian;
    }, {N, N, N}, m);
}

// sum over the boundary faces of int_F f(x, t) dA, with f given the point,
// the tangential columns of the Jacobian and the surface metric: Gauss
// quadrature on a fine subdivision of the reference faces.
Real surface_integral(int n, const MapPair& mp,
                      const std::function<Real(const Real* x, const Real* T, const Real* gi, int m)>& f)
{
    const int sub = 12, q = 6;
    std::vector<double> gx, gw;
    stag::detail::gauss_legendre(q, gx, gw);
    const int m = n - 1;
    Real total = 0;
    for (int nb = 0; nb < n; ++nb)
        for (int side = 0; side < 2; ++side) {
            int t[2] = {0, 0}, j = 0;
            for (int a = 0; a < n; ++a)
                if (a != nb) t[j++] = a;
            const int cells = m == 1 ? sub : sub * sub, pts = m == 1 ? q : q * q;
            for (int c = 0; c < cells; ++c)
                for (int p = 0; p < pts; ++p) {
                    Real xi[3] = {0, 0, 0}, w = 1;
                    xi[nb] = side;
                    const int cc[2] = {c % sub, c / sub}, pp[2] = {p % q, p / q};
                    for (int s = 0; s < m; ++s) {
                        xi[t[s]] = (cc[s] + gx[pp[s]]) / sub;
                        w *= gw[pp[s]] / sub;
                    }
                    std::vector<Real> xin(xi, xi + n), x(static_cast<std::size_t>(n)),
                        J(static_cast<std::size_t>(n * n));
                    mp.map(xin, x);
                    mp.jacobian(xin, J);
                    Real T[6], g[4];
                    for (int s = 0; s < m; ++s)
                        for (int i = 0; i < n; ++i) T[s * n + i] = J[i * n + t[s]];
                    for (int s = 0; s < m; ++s)
                        for (int u = 0; u < m; ++u) {
                            Real v = 0;
                            for (int i = 0; i < n; ++i) v += T[s * n + i] * T[u * n + i];
                            g[s * m + u] = v;
                        }
                    const Real det = m == 1 ? g[0] : g[0] * g[3] - g[1] * g[2];
                    Real gi[4];
                    if (m == 1) {
                        gi[0] = 1 / g[0];
                    } else {
                        gi[0] = g[3] / det, gi[1] = -g[1] / det, gi[2] = -g[2] / det, gi[3] = g[0] / det;
                    }
                    total += w * std::sqrt(det) * f(x.data(), T, gi, m);
                }
        }
    return total;
}

// |P_F u|^2 for a covector u at x: u_s = u . T_s, then u^T g^{-1} u.
Real tangential_square(const std::array<Real, 3>& u, const Real* T, const Real* gi, int m, int n)
{
    Real us[2] = {0, 0};
    for (int s = 0; s < m; ++s)
        for (int i = 0; i < n; ++i) us[s] += u[i] * T[s * n + i];
    Real v = 0;
    for (int s = 0; s < m; ++s)
        for (int z = 0; z < m; ++z) v += us[s] * gi[s * m + z] * us[z];
    return v;
}

} // namespace

// On non-orthogonal and curved boundaries, for every scheme, degree and
// host: the inner product is symmetric positive definite and equals the
// pairing with the star, the two directions of the star compose to
// (-1)^{k(n-1-k)}, the star is an isometry, and the sparse primal star
// assembles to a symmetric matrix that agrees with its action.
TEST(CurvedBoundaryHodgeStar, SymmetricPositiveAndStarStar)
{
    for (auto scheme : schemes)
        for (int n = 2; n <= 3; ++n)
            for (int geo = 0; geo < 2; ++geo) {
                const auto M = mapped_box(n, geo ? twisted(n) : shear(n), 4);
                for (int k = 0; k < n; ++k)
                    for (auto o : {Orientation::Straight, Orientation::Twisted}) {
                        const auto V = M->boundary_space(k, o);
                        const std::string what = scheme_name(scheme) + " n=" + std::to_string(n) +
                                                 (geo ? " twisted" : " shear") + " k=" + std::to_string(k) +
                                                 (o == Orientation::Straight ? " straight" : " twisted");
                        const auto B = BoundaryInnerProduct::create(V, scheme);
                        const auto S = BoundaryHodgeStar::create(V, scheme);
                        const Form a = test::random_form(V), b = test::random_form(V);
                        const Real tol = S->is_diagonal() ? 1e-13 : 1e-7;
                        EXPECT_LT(rel((*B)(a, b), (*B)(b, a)), tol) << what;
                        EXPECT_GT((*B)(a, a), 0) << what;
                        EXPECT_LT(rel((*B)(a, b), (*BoundaryTopologicalPairing::create(V))(a, (*S)(b))), 1e-13)
                            << what;
                        const auto T = BoundaryHodgeStar::create(S->range(), scheme);
                        const int kc = V->cells().complex == Complex::Primal ? k : n - 1 - k;
                        Form tsa = (*T)((*S)(a));
                        tsa.axpy((kc * (n - 1 - kc)) % 2 ? 1 : -1, a);
                        EXPECT_LT(tsa.norm_max(), 1e-7 * a.norm_max()) << what;
                        const auto C = BoundaryInnerProduct::create(S->range(), scheme);
                        EXPECT_LT(rel((*C)((*S)(a), (*S)(b)), (*B)(a, b)), 1e-7) << what;
                        if (V->cells().complex == Complex::Primal && !S->is_diagonal()) {
                            Mat A = S->assemble(MATAIJ);
                            PetscBool sym = PETSC_FALSE;
                            MatIsSymmetric(A, 1e-12, &sym);
                            EXPECT_TRUE(sym) << what;
                            Form y = S->range()->zeros();
                            MatMult(A, a.global_vec(), y.global_vec());
                            y.axpy(-1, (*S)(a));
                            EXPECT_LT(y.norm_max(), 1e-13 * (1 + a.norm_max())) << what;
                            MatDestroy(&A);
                        } else if (!S->is_diagonal()) {
                            EXPECT_THROW((void)S->assemble(MATAIJ), TypeError) << what;
                        }
                    }
            }
}

// Which boundary stars are sparse: Galerkin 0-forms everywhere and 1-forms
// in 3D, discrete geometric and metric-averaged 1-forms in 3D; the rest are
// the diagonal ratio. The Diagonal scheme refuses non-orthogonal grids.
TEST(CurvedBoundaryHodgeStar, SparsityAndValidation)
{
    for (int n = 2; n <= 3; ++n) {
        const auto M = mapped_box(n, shear(n), 4);
        for (auto scheme : schemes)
            for (int k = 0; k < n; ++k) {
                const auto S = BoundaryHodgeStar::create(M->boundary_space(k, Orientation::Straight), scheme);
                const bool sparse = (scheme == HodgeScheme::Galerkin && k < n - 1) || (n == 3 && k == 1);
                EXPECT_EQ(S->is_diagonal(), !sparse) << scheme_name(scheme) << " n=" << n << " k=" << k;
                EXPECT_EQ(S->scheme(), scheme);
            }
        EXPECT_THROW((void)BoundaryHodgeStar::create(M->boundary_space(0, Orientation::Straight)), TypeError);
        EXPECT_THROW((void)BoundaryHodgeStar::create(M->boundary_space(0, Orientation::Straight),
                                                     HodgeOptions::high_order(4)),
                     TypeError);
    }
}

// On an affine map (planar non-orthogonal faces) the boundary inner product
// of the traces of uniform fields is exact: constants for 0-forms (the
// boundary area), uniform 1-forms in 3D (sum_F |P_F u|^2 |F|).
TEST(CurvedBoundaryHodgeStar, UniformFieldsOnAffineFaces)
{
    for (int n = 2; n <= 3; ++n) {
        const MapPair mp = shear(n);
        const auto M = mapped_box(n, mp, 4);
        const Real area = surface_integral(n, mp, [](const Real*, const Real*, const Real*, int) { return 1.0; });
        const auto V0 = M->space(0, Orientation::Straight);
        Form one = V0->zeros();
        one.fill(1);
        const std::array<Real, 3> u{0.7, -0.4, 1.1};
        const Real exact1 = surface_integral(n, mp, [&](const Real*, const Real* T, const Real* gi, int m) {
            return tangential_square(u, T, gi, m, n);
        });
        const auto V1 = M->space(1, Orientation::Straight);
        const Form a = V1->from_function([&](std::span<const Real>, std::span<Scalar> v) {
            for (int i = 0; i < n; ++i) v[i] = u[i];
        }, FieldKind::OneForm);
        for (auto scheme : schemes) {
            EXPECT_LT(rel((*BoundaryInnerProduct::create(V0, scheme))(one, one), area), 1e-12)
                << scheme_name(scheme) << " n=" << n;
            if (n == 3)
                EXPECT_LT(rel((*BoundaryInnerProduct::create(V1, scheme))(a, a), exact1), 1e-12)
                    << scheme_name(scheme);
        }
    }
}

// On a rectilinear grid the metric-averaged boundary star is the diagonal
// star, and the rows of the Galerkin 0-form star sum to it (the lumped mass
// matrix); the discrete geometric 1-form star in 3D has the rows
// [1, 6, 1] / 8 across the edge times the measure ratio away from the face
// edges.
TEST(CurvedBoundaryHodgeStar, OrthogonalReduction)
{
    for (int n = 2; n <= 3; ++n) {
        const auto M = test::make_manifold(n, 5, false);
        for (int k = 0; k < n; ++k)
            for (auto o : {Orientation::Straight, Orientation::Twisted}) {
                const auto V = M->boundary_space(k, o);
                const Form a = test::random_form(V);
                Form y = (*BoundaryHodgeStar::create(V, HodgeScheme::MetricAveraged))(a);
                y.axpy(-1, (*BoundaryHodgeStar::create(V))(a));
                EXPECT_LT(y.norm_max(), 1e-7 * a.norm_max()) << "n=" << n << " k=" << k;
            }
        const auto V0 = M->boundary_space(0, Orientation::Straight);
        Form one = V0->zeros();
        one.fill(1);
        Form y = (*BoundaryHodgeStar::create(V0, HodgeScheme::Galerkin))(one);
        y.axpy(-1, (*BoundaryHodgeStar::create(V0))(one));
        EXPECT_LT(y.norm_max(), 1e-13) << "n=" << n;
    }
}

// On curved non-orthogonal faces the boundary inner products of the traces
// of smooth fields converge at second order to the surface integrals:
// 0-forms (Galerkin) and, in 3D, 1-forms (every scheme). (On the stronger
// default twist, 6 to 12 cells are pre-asymptotic for the 1-forms.)
TEST(CurvedBoundaryHodgeStar, Convergence)
{
    auto f = [](const Real* x) { return 1 + 0.5 * std::sin(2 * x[0] + x[1]) * std::cos(x[2] - x[0]); };
    auto u = [](const Real* x) {
        return std::array<Real, 3>{std::cos(x[1] + 0.3), 0.5 + std::sin(x[0] * x[2]), std::cos(x[0] - 2 * x[2])};
    };
    for (int n = 2; n <= 3; ++n) {
        const MapPair mp = twisted(n, 0.01);
        const Real exact0 = surface_integral(n, mp, [&](const Real* x, const Real*, const Real*, int) {
            Real y[3] = {x[0], x[1], n > 2 ? x[2] : 0};
            return f(y) * f(y);
        });
        const Real exact1 = surface_integral(n, mp, [&](const Real* x, const Real* T, const Real* gi, int m) {
            Real y[3] = {x[0], x[1], n > 2 ? x[2] : 0};
            return tangential_square(u(y), T, gi, m, n);
        });
        for (auto scheme : schemes) {
            const bool zero = scheme == HodgeScheme::Galerkin;
            if (!zero && n == 2) continue;
            Real e0[2] = {0, 0}, e1[2] = {0, 0};
            const PetscInt Ns[2] = {6, 12};
            for (int l = 0; l < 2; ++l) {
                const auto M = mapped_box(n, mp, Ns[l]);
                if (zero) {
                    const auto V0 = M->space(0, Orientation::Straight);
                    const Form a = V0->from_function([&](std::span<const Real> x, std::span<Scalar> v) {
                        Real y[3] = {x[0], x[1], n > 2 ? x[2] : 0};
                        v[0] = f(y);
                    });
                    e0[l] = std::abs((*BoundaryInnerProduct::create(V0, scheme))(a, a) - exact0);
                }
                if (n == 3) {
                    const auto V1 = M->space(1, Orientation::Straight);
                    const Form a = V1->from_function([&](std::span<const Real> x, std::span<Scalar> v) {
                        const auto w = u(x.data());
                        for (int i = 0; i < 3; ++i) v[i] = w[i];
                    }, FieldKind::OneForm);
                    e1[l] = std::abs((*BoundaryInnerProduct::create(V1, scheme))(a, a) - exact1);
                }
            }
            if (zero) {
                const Real r0 = std::log2(e0[0] / e0[1]);
                std::printf("curved boundary %s n=%d 0-forms: errors %.2e %.2e rate %.2f\n",
                            scheme_name(scheme).c_str(), n, e0[0], e0[1], r0);
                EXPECT_GT(r0, 1.7) << scheme_name(scheme) << " n=" << n;
            }
            if (n == 3) {
                const Real r1 = std::log2(e1[0] / e1[1]);
                std::printf("curved boundary %s n=3 1-forms: errors %.2e %.2e rate %.2f\n",
                            scheme_name(scheme).c_str(), e1[0], e1[1], r1);
                EXPECT_GT(r1, 1.7) << scheme_name(scheme);
            }
        }
    }
}


// The extended dual boundary cells of a curved geometry lie in the boundary:
// on the polar annulus (orthogonal, curved walls) the diagonal boundary star
// gives the boundary integral of a smooth 0-form at second order, and the
// boundary dual cells of the vertices add up to the boundary length.
TEST(CurvedBoundaryHodgeStar, ExtendedDualCellsLieInTheBoundary)
{
    auto f = [](const Real* x) { return 1 + 0.5 * std::sin(2 * x[0] + x[1]); };
    // Exact: the arcs r = 1, 2 over theta in [0, pi/2] and the segments 1 <= r <= 2 on the axes.
    const int nq = 4000;
    Real exact = 0, length = 0;
    for (int i = 0; i < nq; ++i) {
        const Real t = (i + 0.5) / nq;
        for (Real r : {1.0, 2.0}) {
            const Real th = t * test::pi / 2, x[2] = {r * std::cos(th), r * std::sin(th)};
            exact += f(x) * f(x) * r * test::pi / 2 / nq;
            length += r * test::pi / 2 / nq;
        }
        const Real r = 1 + t, xa[2] = {r, 0}, xb[2] = {0, r};
        exact += (f(xa) * f(xa) + f(xb) * f(xb)) / nq;
        length += 2.0 / nq;
    }
    Real e[2] = {0, 0};
    const PetscInt Ns[2] = {8, 16};
    for (int l = 0; l < 2; ++l) {
        const auto M = analytic_manifold(2, bounded, [](auto& o) {
            annulus(2, o);
            o.map = polar(2);
            o.orthogonal = true;
        }, {Ns[l], Ns[l], 1});
        const auto V0 = M->space(0, Orientation::Straight);
        const Form a = V0->from_function([&](std::span<const Real> x, std::span<Scalar> v) { v[0] = f(x.data()); });
        e[l] = std::abs((*BoundaryInnerProduct::create(V0))(a, a) - exact);
        const auto Vb = M->boundary_space(0, Orientation::Straight);
        Scalar total;
        VecSum(dynamic_cast<const BoundaryFormSpace&>(*Vb).dual_measures(), &total);
        EXPECT_LT(std::abs(total - length), 0.02 / (Ns[l] * Ns[l])) << "N=" << Ns[l];
    }
    const Real rate = std::log2(e[0] / e[1]);
    std::printf("annulus diagonal boundary star 0-forms: errors %.2e %.2e rate %.2f\n", e[0], e[1], rate);
    EXPECT_GT(rate, 1.8);
}
