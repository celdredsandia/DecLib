// Orthogonal mapped grids: materials with the diagonal Hodge star (diamond
// averages weighted by det J), diagonal tensors read along the grid lines by
// every star, full tensors that are diagonal in the grid frame, CG
// interpolants that are never orthogonal, and second-order Poisson problems
// with materials on the polar annulus.

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"
#include "mapped_common.hpp"

using namespace declib;
using namespace declib::test::mapped;

namespace {

const std::array<HodgeScheme, 4> schemes{HodgeScheme::Diagonal, HodgeScheme::Galerkin, HodgeScheme::DiscreteGeometric,
                                         HodgeScheme::MetricAveraged};

const char* scheme_name(HodgeScheme s)
{
    switch (s) {
    case HodgeScheme::Diagonal: return "diagonal";
    case HodgeScheme::Galerkin: return "galerkin";
    case HodgeScheme::DiscreteGeometric: return "discrete geometric";
    default: return "metric averaged";
    }
}

// Copies the values of a form into a space with the same layout on another geometry.
Form transfer(const Form& a, const SpacePtr& space)
{
    Form b = space->zeros();
    VecCopy(a.global_vec(), b.global_vec());
    return b;
}

Real rel_diff(const Form& a, const Form& b)
{
    Vec t;
    VecDuplicate(a.global_vec(), &t);
    VecWAXPY(t, -1, b.global_vec(), a.global_vec());
    Real e;
    VecNorm(t, NORM_INFINITY, &e);
    VecDestroy(&t);
    return e / std::max(Real(1e-300), b.norm_max());
}

// A smooth positive coefficient of the reference coordinates, per component.
Real coef(const Real* y, int n, int c)
{
    Real v = 1.5 + 0.3 * c;
    for (int a = 0; a < n; ++a) v += 0.4 * std::sin(2 * test::pi * y[a] + 0.7 * a + 0.3 * c);
    return v;
}

// A rotation (n = 2, 3) and scales: the orthogonal affine map x = Q S xi.
struct Rotated {
    int n;
    Real Q[3][3];
    std::array<Real, 3> s{1.3, 0.7, 1.1};

    explicit Rotated(int n_) : n(n_)
    {
        const Real t = 0.6, u = 0.4;
        const Real Rz[3][3] = {{std::cos(t), -std::sin(t), 0}, {std::sin(t), std::cos(t), 0}, {0, 0, 1}};
        const Real Rx[3][3] = {{1, 0, 0}, {0, std::cos(u), -std::sin(u)}, {0, std::sin(u), std::cos(u)}};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                Q[i][j] = 0;
                for (int m = 0; m < 3; ++m) Q[i][j] += Rz[i][m] * (n == 3 ? Rx[m][j] : (m == j ? 1 : 0));
            }
    }
    MapFunction map() const
    {
        const Rotated self = *this;
        return per_point(n, [self](const Real* xi, Real* x) {
            for (int i = 0; i < self.n; ++i) {
                x[i] = 0;
                for (int j = 0; j < self.n; ++j) x[i] += self.Q[i][j] * self.s[j] * xi[j];
            }
        }, n);
    }
    // y = Q^T x: the point of the box [0, s_0] x ... that maps to x.
    void back(const Real* x, Real* y) const
    {
        for (int j = 0; j < n; ++j) {
            y[j] = 0;
            for (int i = 0; i < n; ++i) y[j] += Q[i][j] * x[i];
        }
    }
};

} // namespace

// On the identity map declared orthogonal, the diamond averages and the
// material stars are those of RectilinearGeometry, for scalar, diagonal
// tensor and piecewise-constant materials and every average, periodic and
// bounded, every degree and orientation; tensors on degrees without a
// proxy axis throw on both.
TEST(OrthogonalMaps, IdentityMapReproducesRectilinearMaterials)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const std::array<bool, 3> per{periodic, periodic, periodic};
            const auto R = test::make_box_manifold(n, cells, {1, 1, 1}, per);
            const auto X = analytic_manifold(n, per, [n](auto& o) {
                o.map = identity(n);
                o.orthogonal = true;
            });
            ASSERT_TRUE(X->geometry().is_orthogonal());
            auto mats = [n](const std::shared_ptr<const Geometry>& g) {
                std::vector<MaterialPtr> out;
                auto f = [n](std::span<const Real> x, std::span<Real> v) {
                    for (std::size_t c = 0; c < v.size(); ++c) v[c] = coef(x.data(), n, static_cast<int>(c));
                };
                for (auto avg : {CoefficientAverage::Point, CoefficientAverage::Arithmetic, CoefficientAverage::Harmonic,
                                 CoefficientAverage::Layered}) {
                    MaterialOptions mo;
                    mo.average = avg;
                    out.push_back(Material::from_function(g, f, 1, mo));
                }
                out.push_back(Material::from_cells(g, f));
                if (n > 1) {
                    out.push_back(Material::from_function(g, f, n));
                    MaterialOptions mo;
                    mo.reading = FieldKind::NMinusOneForm;
                    mo.average = CoefficientAverage::Harmonic;
                    out.push_back(Material::from_function(g, f, n, mo));
                }
                return out;
            };
            const auto mr = mats(R->geometry().shared_from_this());
            const auto mx = mats(X->geometry().shared_from_this());
            for (std::size_t i = 0; i < mr.size(); ++i)
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k <= n; ++k) {
                        const std::string what = "n=" + std::to_string(n) + (periodic ? " periodic" : " bounded") +
                                                 (o == Orientation::Straight ? " straight" : " twisted") +
                                                 " k=" + std::to_string(k) + " " + mr[i]->name();
                        std::shared_ptr<const HodgeStar> sr;
                        try {
                            sr = HodgeStar::create(R->space(k, o), HodgeScheme::Diagonal, mr[i]);
                        } catch (const TypeError&) {
                            EXPECT_THROW((void)HodgeStar::create(X->space(k, o), HodgeScheme::Diagonal, mx[i]),
                                         TypeError)
                                << what;
                            continue;
                        }
                        const auto sx = HodgeStar::create(X->space(k, o), HodgeScheme::Diagonal, mx[i]);
                        const Form a = test::random_form(sr->domain());
                        EXPECT_LT(rel_diff((*sx)(transfer(a, sx->domain())), (*sr)(a)), 1e-12) << what;
                    }
        }
}

// Diagonal tensors act along the grid lines: on the rotated and scaled box
// x = Q S xi every scheme gives the star of the rectilinear box [0, s_a]
// with the same components (a material of the box coordinates Q^T x), and
// the diagonal star takes the full tensor Q diag(K) Q^T as the diagonal
// tensor K. A full tensor that is not diagonal in the grid frame throws.
TEST(OrthogonalMaps, DiagonalTensorsActAlongGridLines)
{
    for (int n = 2; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const std::array<bool, 3> per{periodic, periodic, periodic};
            const Rotated rot(n);
            const auto R = test::make_box_manifold(n, cells, rot.s, per);
            const auto X = analytic_manifold(n, per, [&](auto& o) {
                o.map = rot.map();
                o.orthogonal = true;
            });
            ASSERT_TRUE(X->geometry().is_orthogonal());
            const auto gr = R->geometry().shared_from_this();
            const auto gx = X->geometry().shared_from_this();
            for (FieldKind reading : {FieldKind::OneForm, FieldKind::NMinusOneForm}) {
                MaterialOptions mo;
                mo.reading = reading;
                const auto mr = Material::from_function(gr, [n](std::span<const Real> y, std::span<Real> v) {
                    for (int c = 0; c < n; ++c) v[c] = coef(y.data(), n, c);
                }, n, mo);
                const auto mx = Material::from_function(gx, [n, rot](std::span<const Real> x, std::span<Real> v) {
                    Real y[3];
                    rot.back(x.data(), y);
                    for (int c = 0; c < n; ++c) v[c] = coef(y, n, c);
                }, n, mo);
                // The same tensor in Cartesian components: Q diag(K) Q^T, upper triangle.
                const auto full = Material::from_function(gx, [n, rot](std::span<const Real> x, std::span<Real> v) {
                    Real y[3];
                    rot.back(x.data(), y);
                    int c = 0;
                    for (int i = 0; i < n; ++i)
                        for (int j = i; j < n; ++j) {
                            Real s = 0;
                            for (int m = 0; m < n; ++m) s += rot.Q[i][m] * coef(y, n, m) * rot.Q[j][m];
                            v[c++] = s;
                        }
                }, Material::full_tensor_components(n), mo);
                const int ds = reading == FieldKind::OneForm ? 1 : n - 1; // degree of the straight form
                for (auto o : {Orientation::Straight, Orientation::Twisted}) {
                    const int k = o == Orientation::Straight ? ds : n - ds;
                    for (HodgeScheme scheme : schemes) {
                        const std::string what = "n=" + std::to_string(n) + (periodic ? " periodic" : " bounded") +
                                                 (o == Orientation::Straight ? " straight" : " twisted") +
                                                 " k=" + std::to_string(k) + " " + scheme_name(scheme) + " " +
                                                 mx->name();
                        // The same quadrature on both geometries (their defaults differ).
                        HodgeOptions ho(scheme);
                        ho.quadrature_points = 3;
                        const auto sr = HodgeStar::create(R->space(k, o), ho, mr);
                        const auto sx = HodgeStar::create(X->space(k, o), ho, mx);
                        const Form a = test::random_form(sr->domain());
                        const Form yr = (*sr)(a);
                        EXPECT_LT(rel_diff((*sx)(transfer(a, sx->domain())), yr), 1e-10) << what;
                        const auto sf = HodgeStar::create(X->space(k, o), ho, full);
                        EXPECT_LT(rel_diff((*sf)(transfer(a, sf->domain())), yr), 1e-10) << what << " full";
                    }
                }
            }
            // Off-diagonal in the grid frame: the diagonal star refuses it, the others take it.
            const auto skew = Material::from_function(gx, [n](std::span<const Real>, std::span<Real> v) {
                for (int c = 0; c < Material::full_tensor_components(n); ++c) v[c] = 0.1;
                v[0] = 2;
                v[n] = 2;
                if (n == 3) v[5] = 2;
            }, Material::full_tensor_components(n));
            EXPECT_THROW((void)HodgeStar::create(X->space(1, Orientation::Straight), HodgeScheme::Diagonal, skew),
                         TypeError);
            EXPECT_NO_THROW((void)HodgeStar::create(X->space(1, Orientation::Straight), HodgeScheme::Galerkin, skew));
        }
}

// CG interpolants are never orthogonal: the interpolant of the polar map is
// not declared orthogonal, so the diagonal star and its materials throw;
// VertexGeometry refuses a declared orthogonality. Non-orthogonal analytic
// maps refuse materials on the diagonal star.
TEST(OrthogonalMaps, OnlyAnalyticMapsAreOrthogonal)
{
    for (int n = 2; n <= 3; ++n) {
        const std::array<bool, 3> per{false, false, false};
        const auto P = polynomial_manifold(n, per, polar(n), [n](auto& o) {
            annulus(n, o);
            o.degree = 3;
        });
        EXPECT_FALSE(P->geometry().is_orthogonal());
        EXPECT_THROW((void)HodgeStar::create(P->space(1, Orientation::Straight)), TypeError);
        EXPECT_THROW((void)Material::constant(P->geometry().shared_from_this(), 2.0)->pair_weights(1, Complex::Primal),
                     TypeError);
        auto build = [&]<int Dim>() {
            auto topo = topology<Dim>(per);
            std::vector<Real> v;
            const auto& N = topo->options().cells;
            for (PetscInt k = 0; k <= (Dim > 2 ? N[2] : 0); ++k)
                for (PetscInt j = 0; j <= N[1]; ++j)
                    for (PetscInt i = 0; i <= N[0]; ++i) {
                        const PetscInt idx[3] = {i, j, k};
                        for (int a = 0; a < Dim; ++a) v.push_back(static_cast<Real>(idx[a]) / N[a]);
                    }
            stag::ReferenceGrid<Dim> ref;
            ref.orthogonal = true;
            EXPECT_THROW((void)stag::VertexGeometry<Dim>::create(topo, v, ref), TypeError);
            ref.orthogonal = false;
            EXPECT_FALSE(stag::VertexGeometry<Dim>::create(topo, v, ref)->is_orthogonal());
        };
        if (n == 2) build.template operator()<2>();
        else build.template operator()<3>();
    }
}

namespace {

// Sum of a cell field over the owned cells of its family.
Real owned_sum(const CellField& f, int n, int ks)
{
    DM dm;
    VecGetDM(f.local_vec(), &dm);
    const auto layout = stag::detail::local_layout(dm);
    const auto slots = stag::detail::slots_of(dm, n);
    const PetscScalar* a;
    VecGetArrayRead(f.local_vec(), &a);
    Real total = 0;
    for (unsigned mask = 0; mask < (1u << n); ++mask) {
        if (std::popcount(mask) != ks) continue;
        const int slot = slots.s[stag::detail::stratum_index(mask, n)][0];
        const auto box = stag::detail::owned_cells(dm, mask);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) total += a[layout.index(i, j, k, slot)];
    }
    VecRestoreArrayRead(f.local_vec(), &a);
    Real sum = 0;
    MPI_Allreduce(&total, &sum, 1, MPIU_REAL, MPI_SUM, PETSC_COMM_WORLD);
    return sum;
}

// The stretching x = xi + 0.15 sin(2 pi xi) / (2 pi) of [0, 1] (increasing, fixes 0 and 1).
Real stretch(Real t) { return t + 0.15 * std::sin(2 * test::pi * t) / (2 * test::pi); }
Real stretch_d(Real t) { return 1 + 0.15 * std::cos(2 * test::pi * t); }

// The separable stretched box: x_a = stretch(xi_a), periodic axes shifted by 1.
std::shared_ptr<const DiscreteManifold> stretched_manifold(int n, std::array<bool, 3> per, std::array<PetscInt, 3> N,
                                                         bool derivatives = true)
{
    auto build = [&]<int Dim>() -> std::shared_ptr<const DiscreteManifold> {
        auto topo = topology<Dim>(per, N);
        std::array<typename stag::AnalyticGeometry<Dim>::AxisMap, Dim> axes;
        for (int a = 0; a < Dim; ++a) {
            axes[a].f = stretch;
            if (derivatives) axes[a].derivative = stretch_d;
        }
        return DiscreteManifold::create(topo, stag::AnalyticGeometry<Dim>::separable(topo, axes),
                                        GridMapping::straight_on_primal());
    };
    switch (n) {
    case 1: return build.template operator()<1>();
    case 2: return build.template operator()<2>();
    default: return build.template operator()<3>();
    }
}

// -div(K grad u) = f on the annulus (2D) or the cylindrical shell (3D) with
// u = prod sin(pi x_a + 1/2) and the tensor K = k_t I + (k_r - k_t) r r^T
// (radial and tangential components along the grid lines, k_z = k_t), or a
// smooth scalar w (scalar = true).
struct Problem {
    int n;
    bool scalar;
    bool box = false; // stretched box: K = diag(kr, kt, kt) along the axes
    Real kr = 2.0, kt = 0.5;

    Real w(const Real* x) const { return 1 + 0.25 * x[0] * x[1]; }
    void grad(const Real* x, Real* g, Real H[3][3], Real& u) const
    {
        Real s[3], c[3];
        for (int a = 0; a < n; ++a) {
            s[a] = std::sin(test::pi * x[a] + 0.5);
            c[a] = std::cos(test::pi * x[a] + 0.5);
        }
        u = 1;
        for (int a = 0; a < n; ++a) u *= s[a];
        for (int a = 0; a < n; ++a) {
            g[a] = test::pi * c[a];
            for (int b = 0; b < n; ++b)
                if (b != a) g[a] *= s[b];
            for (int b = 0; b < n; ++b) {
                if (a == b) {
                    H[a][b] = -test::pi * test::pi * u;
                    continue;
                }
                Real h = test::pi * test::pi * c[a] * c[b];
                for (int m = 0; m < n; ++m)
                    if (m != a && m != b) h *= s[m];
                H[a][b] = h;
            }
        }
    }
    Real f(const Real* x) const
    {
        Real g[3], H[3][3], u;
        grad(x, g, H, u);
        const Real lap = -n * test::pi * test::pi * u;
        if (scalar) {
            const Real gw[3] = {0.25 * x[1], 0.25 * x[0], 0};
            Real s = w(x) * lap;
            for (int a = 0; a < n; ++a) s += gw[a] * g[a];
            return -s;
        }
        if (box) return -(kr * H[0][0] + kt * (lap - H[0][0]));
        const Real r = std::hypot(x[0], x[1]);
        const Real e[2] = {x[0] / r, x[1] / r};
        Real eHe = 0, eg = 0;
        for (int a = 0; a < 2; ++a) {
            eg += e[a] * g[a];
            for (int b = 0; b < 2; ++b) eHe += e[a] * H[a][b] * e[b];
        }
        return -(kt * lap + (kr - kt) * (eHe + eg / r));
    }
};

// Primal-hosted 0-forms with Dirichlet data: -d~ star_1^K d u = star_0 f,
// both stars of `scheme` (sparse from the primal complex).
Real annulus_poisson_error(int n, PetscInt N, HodgeScheme scheme, bool scalar, bool box = false)
{
    const std::array<PetscInt, 3> nn{N, N, N};
    const auto M = box ? stretched_manifold(n, {false, false, false}, nn)
                       : analytic_manifold(n, {false, false, false}, [&](auto& o) {
                             annulus(n, o);
                             o.map = polar(n);
                             o.orthogonal = true;
                         }, nn);
    const Problem pb{n, scalar, box};
    auto exact = [pb](std::span<const Real> x, std::span<Scalar> v) {
        Real g[3], H[3][3], u;
        pb.grad(x.data(), g, H, u);
        v[0] = u;
    };
    auto rhs = [pb](std::span<const Real> x, std::span<Scalar> v) { v[0] = pb.f(x.data()); };
    const auto geo = M->geometry().shared_from_this();
    const MaterialPtr K =
        scalar ? Material::from_function(geo, [pb](std::span<const Real> x, std::span<Real> v) { v[0] = pb.w(x.data()); })
               : Material::from_function(geo, [pb, n](std::span<const Real>, std::span<Real> v) {
                     v[0] = pb.kr;
                     for (int a = 1; a < n; ++a) v[a] = pb.kt;
                 }, n);
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V = V0->with_essential({EssentialCondition{BoundaryRegion::all(), exact}});
    HodgeOptions h(scheme);
    for (auto& s : h.sparse_from) s = Complex::Primal;
    const auto d0 = ExteriorDerivative::create(V);
    const auto star1 = HodgeStar::create(d0->range(), h, K);
    const auto d1 = ExteriorDerivative::create(star1->range());
    const OpPtr S = -1.0 * (d1 * (star1 * d0));
    const auto star0 = HodgeStar::create(V, h);
    const Form f = V->from_function(rhs, Quadrature{6});
    auto problem = LinearProblem::create(S, (*star0)(f));
    LinearSolverOptions o;
    o.rtol = 1e-12;
    LinearSolver solver(PETSC_COMM_WORLD, o);
    solver.set_problem(problem);
    Form x = V->zeros();
    (void)solver.solve(x);
    const Form want = V->from_function(exact, Quadrature{6});
    Form d = x.copy();
    d.axpy(-1, want);
    return d.norm_max() / want.norm_max();
}

} // namespace

// The Poisson problem -div(K grad u) = f on the annulus and the cylindrical
// shell converges at second order with the diagonal star carrying the
// material, for a smooth scalar and for a tensor with different radial and
// tangential components (along the grid lines), as with the Galerkin star
// (measured 1.9-2.0 in 2D, 1.7-2.0 in 3D).
TEST(OrthogonalMaps, PoissonWithMaterialsConverges)
{
    for (int n = 2; n <= 3; ++n)
        for (HodgeScheme scheme : {HodgeScheme::Diagonal, HodgeScheme::Galerkin})
            for (bool scalar : {true, false}) {
                const PetscInt N0 = n == 2 ? 8 : 6;
                const Real e1 = annulus_poisson_error(n, N0, scheme, scalar);
                const Real e2 = annulus_poisson_error(n, 2 * N0, scheme, scalar);
                const Real rate = std::log2(e1 / e2);
                const std::string what = "n=" + std::to_string(n) + " " + scheme_name(scheme) +
                                         (scalar ? " scalar" : " tensor");
                std::printf("orthogonal annulus poisson %s: %.3e %.3e rate %.2f\n", what.c_str(), e1, e2, rate);
                // 1.69 for the Galerkin star with the scalar on the coarse 3D shell (6 to 12 cells).
                EXPECT_GT(rate, n == 2 ? 1.85 : 1.6) << what;
            }
}

// The Poisson problem on the stretched box with the diagonal star carrying a
// smooth scalar or a diagonal tensor converges at second order.
TEST(OrthogonalMaps, PoissonOnStretchedBoxConverges)
{
    for (int n = 2; n <= 3; ++n)
        for (bool scalar : {true, false}) {
            const PetscInt N0 = n == 2 ? 8 : 6;
            const Real e1 = annulus_poisson_error(n, N0, HodgeScheme::Diagonal, scalar, true);
            const Real e2 = annulus_poisson_error(n, 2 * N0, HodgeScheme::Diagonal, scalar, true);
            const Real rate = std::log2(e1 / e2);
            const std::string what = "n=" + std::to_string(n) + (scalar ? " scalar" : " tensor");
            std::printf("stretched box poisson %s: %.3e %.3e rate %.2f\n", what.c_str(), e1, e2, rate);
            EXPECT_GT(rate, 1.8) << what;
        }
}

// Separable maps: exact measures (products of 1D lengths, the primal
// n-cells tile the box, dual edges join the images of the reference
// centres), the same measures as the general analytic map up to
// quadrature error, vertex planes, the diagonal boundary star (boundary dual

// The closed-form metric of orthogonal maps (J^{-1} = diag(h)^{-2} J^T,
// det J = prod h, the compound matrices of J^{-T}) gives the numbers of the
// general path (Cramer's rule, compound inverses) up to round-off: the
// annulus declared orthogonal against the same map undeclared, for the
// reference velocities of the extrusion interior product, the velocity
// gradient and the Piola proxies of 1-forms and (n-1)-forms.
TEST(OrthogonalMaps, ClosedFormMetricMatchesGeneralPath)
{
    for (int n = 2; n <= 3; ++n) {
        const PetscInt N = n == 2 ? 12 : 8;
        auto make = [&](bool orthogonal) {
            return analytic_manifold(n, {false, false, false}, [&](auto& o) {
                annulus(n, o);
                o.map = polar(n);
                o.orthogonal = orthogonal;
            }, {N, N, N});
        };
        const auto A = make(true), B = make(false);
        ASSERT_TRUE(A->geometry().is_orthogonal());
        ASSERT_FALSE(B->geometry().is_orthogonal());
        const auto U = test::smooth_velocity();
        const FormFunction u = test::vector_of(U, n);
        const FormType xt{0, Orientation::Straight, Bundle::tangent(n)};
        auto velocity = [&](const std::shared_ptr<const DiscreteManifold>& M) {
            Form X = M->space(xt)->from_vector_field(u, FieldKind::Components, {6});
            X.set_exterior_values(u, FieldKind::Components, {6});
            return X;
        };
        const std::string dim = std::to_string(n) + "D";

        // i_X alpha with X a vector 0-form (reference velocity J^{-1} X).
        ExtrusionScheme::Options eo;
        eo.reconstruction = Reconstruction::Centered;
        const auto scheme = ExtrusionScheme::create(eo);
        for (int k : {1, n - 1, n}) {
            auto ix = [&](const std::shared_ptr<const DiscreteManifold>& M) {
                const auto V = M->space(k, Orientation::Straight);
                const Form a = k == n ? V->from_function([](std::span<const Real> x, std::span<Scalar> v) {
                    v[0] = 1 + 0.3 * x[0] * x[1];
                }, Quadrature{6})
                                      : V->from_vector_field(u, k == 1 ? FieldKind::OneForm : FieldKind::NMinusOneForm,
                                                             {6});
                return (*InteriorProduct::create(M->space(xt), V, scheme))(velocity(M), a);
            };
            EXPECT_LT(rel_diff(ix(A), ix(B)), 1e-11) << dim << " interior product k=" << k;
        }

        // The velocity gradient of a vector 0-form (chain rule with J^{-1}).
        auto grad = [&](const std::shared_ptr<const DiscreteManifold>& M) {
            return (*VelocityGradient::create(M->space(xt), M->space(0, Orientation::Straight)))(velocity(M));
        };
        EXPECT_LT(rel_diff(grad(A), grad(B)), 1e-11) << dim << " velocity gradient";

        // Piola proxies at cells and vertices.
        for (int k : {1, n - 1})
            for (ProxyLocation at : {ProxyLocation::Cells, ProxyLocation::Vertices}) {
                const FieldKind kind = k == 1 ? FieldKind::OneForm : FieldKind::NMinusOneForm;
                auto proxy = [&](const std::shared_ptr<const DiscreteManifold>& M) {
                    const auto V = M->space(k, Orientation::Straight);
                    return (*ProxyReconstruction::create(V, kind, at))(V->from_vector_field(u, kind, {6}));
                };
                EXPECT_LT(rel_diff(proxy(A), proxy(B)), 1e-11)
                    << dim << " proxy k=" << k << (at == ProxyLocation::Cells ? " cells" : " vertices");
            }
    }
}
// cells add up to the boundary area), and validation.
TEST(OrthogonalMaps, SeparableMaps)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const std::array<bool, 3> per{periodic, periodic, periodic};
            const auto S = stretched_manifold(n, per, cells);
            const auto F = stretched_manifold(n, per, cells, false); // derivatives by differences
            const auto A = analytic_manifold(n, per, [n](auto& o) {
                o.map = per_point(n, [n](const Real* xi, Real* x) {
                    for (int a = 0; a < n; ++a) x[a] = stretch(xi[a]);
                }, n);
                o.orthogonal = true;
            });
            ASSERT_TRUE(S->geometry().is_orthogonal());
            const std::string where = "n=" + std::to_string(n) + (periodic ? " periodic" : " bounded");
            for (Complex c : {Complex::Primal, Complex::Dual})
                for (int k = 0; k <= n; ++k) {
                    Vec ms = S->geometry().measure({c, k}).local_vec(), ma = A->geometry().measure({c, k}).local_vec(),
                        mf = F->geometry().measure({c, k}).local_vec();
                    Vec t;
                    VecDuplicate(ms, &t);
                    VecWAXPY(t, -1, ma, ms);
                    Real e, m;
                    VecNorm(t, NORM_INFINITY, &e);
                    VecNorm(ms, NORM_INFINITY, &m);
                    EXPECT_LT(e, 1e-7 * m) << where << " k=" << k; // quadrature and differenced J of A
                    VecWAXPY(t, -1, mf, ms);
                    VecNorm(t, NORM_INFINITY, &e);
                    EXPECT_LT(e, 1e-14 * m) << where << " k=" << k << " (measures do not use derivatives)";
                    VecDestroy(&t);
                }
            // Owned primal n-cells tile [0, 1]^n.
            EXPECT_NEAR(owned_sum(S->geometry().measure({Complex::Primal, n}), n, n), 1.0, 1e-13) << where;
            if (n >= 2 && !periodic) {
                const auto Vb = S->boundary_space(0, Orientation::Straight);
                Scalar perim;
                VecSum(dynamic_cast<const BoundaryFormSpace&>(*Vb).dual_measures(), &perim);
                EXPECT_NEAR(perim, n == 2 ? 4.0 : 6.0, 1e-12) << where;
                EXPECT_NO_THROW((void)BoundaryHodgeStar::create(Vb, HodgeScheme::Diagonal)) << where;
            }
        }
    {
        // Vertex planes and validation.
        auto topo = topology<2>({false, true, false});
        std::array<stag::AnalyticGeometry<2>::AxisMap, 2> axes;
        axes[0].f = stretch;
        axes[1].f = [](Real t) { return 2 * t; };
        const auto G = stag::AnalyticGeometry<2>::separable(topo, axes);
        EXPECT_TRUE(G->is_separable());
        const auto planes = G->vertex_planes(1);
        ASSERT_EQ(planes.size(), static_cast<std::size_t>(cells[1] + 1));
        for (std::size_t i = 0; i < planes.size(); ++i)
            EXPECT_NEAR(planes[i], 2.0 * static_cast<Real>(i) / cells[1], 1e-12);
        axes[0].f = [](Real t) { return -t; };
        EXPECT_THROW((void)stag::AnalyticGeometry<2>::separable(topo, axes), Error);
        axes[0].f = nullptr;
        EXPECT_THROW((void)stag::AnalyticGeometry<2>::separable(topo, axes), Error);
        typename stag::AnalyticGeometry<2>::Options o;
        o.map = polar(2);
        annulus(2, o);
        EXPECT_THROW((void)stag::AnalyticGeometry<2>::create(topology<2>({false, false, false}), o)->vertex_planes(0),
                     Error);
    }
}
