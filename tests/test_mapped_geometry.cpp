// Tests of stag::AnalyticGeometry: an analytic map of a rectilinear reference grid.
#include <cmath>

#include "common.hpp"
#include "mapped_common.hpp"
#include "declib/stag/detail/layout.hpp"

using namespace declib;
using namespace declib::test::mapped;

namespace {

using test::AxisLayout;
using Layout = std::array<AxisLayout, 3>;
constexpr Complex P = Complex::Primal;
constexpr Complex D = Complex::Dual;
constexpr AxisLayout UP = AxisLayout::UniformPrimal, UD = AxisLayout::UniformDual, SD = AxisLayout::ShiftedDual,
                     SB = AxisLayout::ShiftedBoth;


// Periodic everywhere, bounded everywhere, and bounded x and z with periodic y.
std::vector<std::array<bool, 3>> boundary_cases(int n)
{
    std::vector<std::array<bool, 3>> c{{true, true, true}, {false, false, false}};
    if (n >= 2) c.push_back({false, true, false});
    return c;
}

std::string label(int n, const std::array<bool, 3>& per, const Layout& u = {UP, UP, UP})
{
    std::string s = "n=" + std::to_string(n) + " ";
    for (int a = 0; a < n; ++a) s += per[a] ? 'P' : 'B';
    s += " layout";
    for (int a = 0; a < n; ++a) s += " " + test::layout_label(u[a]);
    return s;
}

// Max |a - b| over two local vectors of the same layout.
Real local_diff(Vec a, Vec b)
{
    Vec t;
    VecDuplicate(a, &t);
    VecWAXPY(t, -1, b, a);
    Real r;
    VecNorm(t, NORM_INFINITY, &r);
    VecDestroy(&t);
    Real g = 0;
    MPI_Allreduce(&r, &g, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
    return g;
}

// Max |a - b| of two cell fields of the same family over its owned cells.
Real owned_diff(const CellField& fa, const CellField& fb, int n, int ks)
{
    DM dm;
    VecGetDM(fa.local_vec(), &dm);
    const auto layout = stag::detail::local_layout(dm);
    const auto slots = stag::detail::slots_of(dm, n);
    const PetscScalar *a, *b;
    VecGetArrayRead(fa.local_vec(), &a);
    VecGetArrayRead(fb.local_vec(), &b);
    Real m = 0;
    for (unsigned mask = 0; mask < (1u << n); ++mask) {
        if (std::popcount(mask) != ks) continue;
        const int slot = slots.s[stag::detail::stratum_index(mask, n)][0];
        const auto box = stag::detail::owned_cells(dm, mask);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i)
                    m = std::max(m, std::abs(a[layout.index(i, j, k, slot)] - b[layout.index(i, j, k, slot)]));
    }
    VecRestoreArrayRead(fa.local_vec(), &a);
    VecRestoreArrayRead(fb.local_vec(), &b);
    Real g = 0;
    MPI_Allreduce(&m, &g, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
    return g;
}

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

} // namespace

// With the identity map, an AnalyticGeometry reproduces the measures,
// coordinates and all three de Rham maps of the RectilinearGeometry on the
// same reference grid, on every layout and anisotropic boxes.
TEST(AnalyticGeometry, IdentityMapReproducesRectilinear)
{
    const std::array<Real, 3> lengths{1.0, 0.5, 2.0}, origin{0.25, -1.0, 0.5};
    // Six cells along z for the shifted layouts.
    const std::array<PetscInt, 3> ncells{6, 5, 6};
    const std::vector<Layout> layouts{{UP, UP, UP}, {UD, UD, UD}, {UD, UP, UD}, {SD, UP, SB}, {SB, UD, SD}};
    for (int n = 1; n <= 3; ++n)
        for (const auto& per : boundary_cases(n))
            for (const auto& u : layouts) {
                auto build = [&]<int Dim>() {
                    auto topo = topology<Dim>(per, ncells);
                    typename stag::RectilinearGeometry<Dim>::Options ro;
                    typename stag::AnalyticGeometry<Dim>::Options ao;
                    ao.map = identity(Dim);
                    for (int a = 0; a < Dim; ++a) {
                        ro.lengths[a] = ao.lengths[a] = lengths[a];
                        ro.origin[a] = ao.origin[a] = origin[a];
                        ro.layout[a] = ao.layout[a] = u[a];
                    }
                    return std::make_pair(
                        DiscreteManifold::create(topo, stag::RectilinearGeometry<Dim>::create(topo, ro),
                                                 GridMapping::straight_on_primal()),
                        DiscreteManifold::create(topo, stag::AnalyticGeometry<Dim>::create(topo, ao),
                                                 GridMapping::straight_on_primal()));
                };
                auto [R, A] = n == 1 ? build.template operator()<1>()
                                     : n == 2 ? build.template operator()<2>() : build.template operator()<3>();
                const std::string where = label(n, per, u);
                EXPECT_TRUE(A->geometry().is_orthogonal() || n > 1) << where;
                EXPECT_EQ(A->geometry().dual_placement(), DualPlacement::ReferenceCentre);
                for (Complex c : {P, D}) {
                    for (int k = 0; k <= n; ++k)
                        EXPECT_LT(local_diff(R->geometry().measure({c, k}).local_vec(),
                                             A->geometry().measure({c, k}).local_vec()),
                                  1e-13)
                            << where << " measure k=" << k;
                    EXPECT_LT(local_diff(R->geometry().coordinates(c).local_vec(),
                                         A->geometry().coordinates(c).local_vec()),
                              1e-13)
                        << where << " coordinates";
                }
                // Whole periods along each axis of the box.
                for (int k = 0; k <= n; ++k)
                    for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                        test::TrigForm w{n, k};
                        const FormFunction f = [w, lengths, n](std::span<const Real> x, std::span<Scalar> out) {
                            Real y[3];
                            for (int a = 0; a < n; ++a) y[a] = x[a] / lengths[a];
                            w.value()(std::span<const Real>(y, static_cast<std::size_t>(n)), out);
                        };
                        const Form a = test::from_components(R->space(k, o), f);
                        const Form b = test::from_components(A->space(k, o), f);
                        EXPECT_LT(local_diff(a.global_vec(), b.global_vec()), 1e-12)
                            << where << " de Rham k=" << k << " " << (o == Orientation::Straight ? "straight" : "twisted");
                        bool open = false;
                        for (int ax = 0; ax < n; ++ax) open = open || !per[ax];
                        if (!open) continue;
                        Form ea = R->space(k, o)->zeros(), eb = A->space(k, o)->zeros();
                        const FieldKind kind = test::components_kind(*R->space(k, o));
                        ea.set_exterior_values(f, kind);
                        eb.set_exterior_values(f, kind);
                        EXPECT_LT(local_diff(ea.exterior_vec(), eb.exterior_vec()), 1e-12)
                            << where << " exterior k=" << k << " " << (o == Orientation::Straight ? "straight" : "twisted");
                        if (R->space(k, o)->cells().complex == D && k < n) {
                            Form ba = R->space(k, o)->zeros(), bb = A->space(k, o)->zeros();
                            ba.set_boundary_values(BoundaryRegion::all(), f, kind);
                            bb.set_boundary_values(BoundaryRegion::all(), f, kind);
                            EXPECT_LT(local_diff(ba.local_vec(), bb.local_vec()), 1e-12)
                                << where << " boundary k=" << k << " " << (o == Orientation::Straight ? "straight" : "twisted");
                        }
                    }
            }
}

// Stokes' theorem for the de Rham map on a curved, non-orthogonal grid:
// d R(w) = R(dw) up to quadrature error, for straight forms on every grid
// and twisted (dual-hosted) forms on periodic grids. This checks the curved
// tangents and normals and the orientations of every cell family.
TEST(AnalyticGeometry, DeRhamCommutesWithD)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& per : boundary_cases(n))
            for (int k = 0; k < n; ++k)
                for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                    bool periodic = true;
                    for (int a = 0; a < n; ++a) periodic = periodic && per[a];
                    if (o == Orientation::Twisted && !periodic) continue;
                    const Perturbed pm{n};
                    const auto M = analytic_manifold(n, per, [&](auto& opt) {
                        opt.map = pm.map();
                        opt.jacobian = pm.jacobian();
                    });
                    EXPECT_EQ(M->geometry().is_orthogonal(), n == 1);
                    const test::TrigForm w{n, k};
                    const auto d = ExteriorDerivative::create(M->space(k, o));
                    const Form Rw = test::from_components(d->domain(), w.value(), Quadrature{14});
                    const Form Rdw = test::from_components(d->range(), w.derivative(), Quadrature{14});
                    const Form dRw = (*d)(Rw);
                    EXPECT_LT(test::diff_max(dRw, Rdw), 1e-9 * Rdw.norm_max())
                        << label(n, per) << " k=" << k << " " << (o == Orientation::Straight ? "straight" : "twisted");
                }
}

// The cells of each family tile the image of the reference box: on the
// annulus sector (and its 3D shell) the primal and dual n-cell measures
// sum to its area (3 pi / 4) or volume, and the arcs at radius r have
// length r * pi / 2 in all.
TEST(AnalyticGeometry, MeasuresTileCurvedDomain)
{
    for (int n = 2; n <= 3; ++n) {
        const auto M = analytic_manifold(n, {false, false, false}, [&](auto& opt) {
            opt.map = polar(n);
            opt.lengths[0] = 1;
            opt.origin[0] = 1;
            opt.lengths[1] = test::pi / 2;
            opt.orthogonal = true;
        });
        EXPECT_TRUE(M->geometry().is_orthogonal());
        const Real volume = 3 * test::pi / 4;
        for (Complex c : {P, D})
            EXPECT_NEAR(owned_sum(M->geometry().measure({c, n}), n, c == P ? n : 0), volume, 1e-12)
                << "n=" << n << (c == P ? " primal" : " dual");
        // Primal edges along theta (stratum mask 2): N_r + 1 arcs per z plane.
        if (n == 2) {
            Real arcs = 0;
            for (int i = 0; i <= cells[0]; ++i) arcs += (1 + Real(i) / cells[0]) * test::pi / 2;
            const CellField& e = M->geometry().measure({P, 1});
            DM dm;
            VecGetDM(e.local_vec(), &dm);
            const auto layout = stag::detail::local_layout(dm);
            const int slot = stag::detail::slots_of(dm, 2).s[stag::detail::stratum_index(2u, 2)][0];
            const auto box = stag::detail::owned_cells(dm, 2u);
            const PetscScalar* a;
            VecGetArrayRead(e.local_vec(), &a);
            Real local = 0, sum = 0;
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) local += a[layout.index(i, j, 0, slot)];
            VecRestoreArrayRead(e.local_vec(), &a);
            MPI_Allreduce(&local, &sum, 1, MPIU_REAL, MPI_SUM, PETSC_COMM_WORLD);
            EXPECT_NEAR(sum, arcs, 1e-12);
        }
    }
}

// A curved non-orthogonal map: primal and dual n-cell measures each sum to
// the volume of the image, which for a periodic perturbation of the
// identity is the volume of the reference box.
TEST(AnalyticGeometry, PerturbedMeasuresSumToVolume)
{
    for (int n = 2; n <= 3; ++n)
        for (const auto& per : boundary_cases(n)) {
            const Perturbed pm{n};
            const auto M = analytic_manifold(n, per, [&](auto& opt) { opt.map = pm.map(); });
            for (Complex c : {P, D})
                EXPECT_NEAR(owned_sum(M->geometry().measure({c, n}), n, c == P ? n : 0), 1.0, 1e-6)
                    << label(n, per) << (c == P ? " primal" : " dual");
        }
}

// The finite-difference Jacobian agrees with the analytic one.
TEST(AnalyticGeometry, FiniteDifferenceJacobian)
{
    for (int n = 1; n <= 3; ++n) {
        const Perturbed pm{n};
        const auto Mfd = analytic_manifold(n, {true, true, true}, [&](auto& opt) { opt.map = pm.map(); });
        const auto& g = dynamic_cast<const MappedGeometry&>(Mfd->geometry());
        std::vector<Real> xi;
        for (int p = 0; p < 7; ++p)
            for (int a = 0; a < n; ++a) xi.push_back(0.13 * p + 0.29 * a);
        std::vector<Real> J(7 * n * n), Jx(7 * n * n);
        g.jacobian(xi, J);
        pm.jacobian()(xi, Jx);
        for (std::size_t i = 0; i < J.size(); ++i) EXPECT_NEAR(J[i], Jx[i], 1e-10) << "n=" << n;
    }
}

// The interpolant of a primal 0-form inverts the map: on the annulus a
// function affine in (r, theta) is reproduced exactly at any point.
TEST(AnalyticGeometry, InterpolantInvertsTheMap)
{
    const auto M = analytic_manifold(2, {false, false, false}, [&](auto& opt) {
        opt.map = polar(2);
        opt.lengths[0] = 1;
        opt.origin[0] = 1;
        opt.lengths[1] = test::pi / 2;
    });
    const FormFunction f = [](std::span<const Real> x, std::span<Scalar> out) {
        const Real r = std::hypot(x[0], x[1]), th = std::atan2(x[1], x[0]);
        out[0] = 2 + 3 * r - th;
    };
    const Form u = M->space(0, Orientation::Straight)->from_function(f);
    const auto I = M->geometry().interpolant(u);
    for (const auto& [r, th] : std::vector<std::pair<Real, Real>>{{1.1, 0.2}, {1.73, 1.31}, {1.5, 0.77}, {1.99, 0.01}}) {
        const Real x[2] = {r * std::cos(th), r * std::sin(th)};
        Real v = 0;
        I(std::span<const Real>(x, 2), std::span<Real>(&v, 1));
        EXPECT_NEAR(v, 2 + 3 * r - th, 1e-10) << "r=" << r << " theta=" << th;
    }
}

// Orthogonal (stretched) maps keep the diagonal Hodge star; non-orthogonal
// maps reject it, and the operators not implemented on mapped geometries
// throw TypeError when they are built.
TEST(AnalyticGeometry, OperatorSupport)
{
    for (int n = 2; n <= 3; ++n) {
        // Separable stretching, periodic with shift 1.
        const auto S = analytic_manifold(n, {true, false, true}, [&](auto& opt) {
            opt.map = per_point(n, [n](const Real* xi, Real* x) {
                for (int a = 0; a < n; ++a) x[a] = xi[a] + 0.05 * std::sin(2 * test::pi * xi[a]);
            }, n);
            opt.orthogonal = true;
        });
        EXPECT_TRUE(S->geometry().is_orthogonal());
        for (int k = 0; k <= n; ++k) {
            const auto star = HodgeStar::create(S->space(k, Orientation::Straight));
            const auto back = HodgeStar::create(star->range());
            const Form a = test::random_form(star->domain());
            const Form b = (*back)((*star)(a));
            const Real sign = (k * (n - k)) % 2 ? -1 : 1;
            Form t = a.copy();
            t.scale(sign);
            EXPECT_LT(test::diff_max(b, t), 1e-12) << "n=" << n << " k=" << k;
        }

        const Perturbed pm{n};
        const auto M = analytic_manifold(n, {true, true, true}, [&](auto& opt) { opt.map = pm.map(); });
        EXPECT_FALSE(M->geometry().is_orthogonal());
        EXPECT_THROW((void)HodgeStar::create(M->space(1, Orientation::Straight)), TypeError);
        const auto X = M->space(n - 1, Orientation::Twisted);
        // The extrusion runs on the reference grid of a mapped geometry
        // (test_curvilinear_extrusion.cpp checks it).
        EXPECT_NO_THROW((void)InteriorProduct::create(X, M->space(1, Orientation::Straight), ExtrusionScheme::create({})));
        EXPECT_THROW((void)Material::constant(M->geometry().shared_from_this(), 2.0)->pair_weights(1, Complex::Primal),
                     TypeError);
    }
}

// create() rejects maps that reverse orientation, are not shift periodic
// on a periodic axis, or are declared orthogonal but are not.
TEST(AnalyticGeometry, RejectsBadMaps)
{
    auto make = [](std::array<bool, 3> per, MapFunction map, bool orthogonal) {
        auto topo = topology<2>(per);
        typename stag::AnalyticGeometry<2>::Options o;
        o.map = std::move(map);
        o.orthogonal = orthogonal;
        return stag::AnalyticGeometry<2>::create(topo, o);
    };
    EXPECT_THROW((void)make({false, false, false}, per_point(2, [](const Real* xi, Real* x) {
                     x[0] = -xi[0];
                     x[1] = xi[1];
                 }, 2), false),
                 Error);
    EXPECT_THROW((void)make({true, false, false}, per_point(2, [](const Real* xi, Real* x) {
                     x[0] = xi[0] * xi[0] + 1;
                     x[1] = xi[1];
                 }, 2), false),
                 Error);
    EXPECT_THROW((void)make({false, false, false}, Perturbed{2}.map(), true), Error);
    EXPECT_NO_THROW((void)make({true, true, false}, Perturbed{2}.map(), false));
    EXPECT_THROW((void)make({false, false, false}, MapFunction{}, false), Error);
    for (int deg : {1, 6}) {
        typename stag::AnalyticGeometry<2>::Options o;
        o.map = Perturbed{2}.map();
        o.checkpoint_degree = deg;
        EXPECT_THROW((void)stag::AnalyticGeometry<2>::create(topology<2>({false, false, false}), o), Error) << deg;
    }
}

// Saving a mesh with an analytic geometry stores the images of the
// reference midpoints; reloading it needs the map, which is checked.
TEST(AnalyticGeometry, CheckpointRoundTrip)
{
    if (!CheckpointFile::available()) GTEST_SKIP() << "built without HDF5";
    const std::string path = "analytic_geometry_test.h5";
    for (int n = 2; n <= 3; ++n) {
        const Perturbed pm{n};
        const auto M = analytic_manifold(n, {true, false, true}, [&](auto& opt) { opt.map = pm.map(); });
        const Form u = test::from_components(M->space(1, Orientation::Straight), test::TrigForm{n, 1}.value());
        {
            auto f = CheckpointFile::open(PETSC_COMM_WORLD, path, FileMode::Write);
            f->save(*M, "mesh");
            f->save(u, "u");
            EXPECT_EQ(f->mesh_geometry("mesh"), "analytic");
            EXPECT_EQ(f->mesh_dimension("mesh"), n);
            f->write_xdmf("analytic_geometry_test.xmf");
            f->close();
        }
        auto f = CheckpointFile::open(PETSC_COMM_WORLD, path, FileMode::Read);
        // Without the map: the degree-2 polynomial geometry of the saved coordinates.
        const auto Mp = f->load_manifold("mesh");
        const auto* pg = dynamic_cast<const MappedGeometry*>(&Mp->geometry());
        ASSERT_NE(pg, nullptr);
        EXPECT_EQ(f->mesh_geometry("mesh"), "analytic");
        const Form up = f->load(Mp->space(1, Orientation::Straight), "u");
        EXPECT_LT(local_diff(u.global_vec(), up.global_vec()), 1e-14) << "n=" << n;
        EXPECT_NEAR(owned_sum(Mp->geometry().measure({P, n}), n, n), owned_sum(M->geometry().measure({P, n}), n, n),
                    1e-4);
        EXPECT_THROW((void)f->load_manifold("mesh", MapFunction{}, pm.jacobian()), TypeError);
        Perturbed other = pm;
        other.eps = 0.03;
        EXPECT_THROW((void)f->load_manifold("mesh", other.map()), Error);
        const auto M2 = f->load_manifold("mesh", pm.map(), pm.jacobian());
        EXPECT_NE(dynamic_cast<const MappedGeometry*>(&M2->geometry()), nullptr);
        const Form v = f->load(M2->space(1, Orientation::Straight), "u");
        EXPECT_LT(local_diff(u.global_vec(), v.global_vec()), 1e-14) << "n=" << n;
        for (int k = 0; k <= n; ++k)
            EXPECT_LT(local_diff(M->geometry().measure({P, k}).local_vec(), M2->geometry().measure({P, k}).local_vec()),
                      1e-12);
        f->close();
    }
    // A checkpoint degree above 2 stores the nodes of that interpolant too:
    // without the map the mesh comes back as the polynomial geometry of that
    // degree, much closer to the map than the degree-2 one.
    for (int n = 2; n <= 3; ++n) {
        const Perturbed pm{n};
        Real err[2] = {0, 0};
        for (int deg : {2, 5}) {
            const auto M = analytic_manifold(n, {true, false, true}, [&](auto& opt) {
                opt.map = pm.map();
                opt.checkpoint_degree = deg;
            });
            {
                auto f = CheckpointFile::open(PETSC_COMM_WORLD, path, FileMode::Write);
                f->save(*M, "mesh");
                f->close();
            }
            auto f = CheckpointFile::open(PETSC_COMM_WORLD, path, FileMode::Read);
            const auto Mp = f->load_manifold("mesh");
            const auto* pg = dynamic_cast<const stag::GridMappedGeometry<2>*>(&Mp->geometry());
            const auto* pg3 = dynamic_cast<const stag::GridMappedGeometry<3>*>(&Mp->geometry());
            ASSERT_TRUE(pg || pg3);
            int got = 0;
            if (n == 2) got = dynamic_cast<const stag::PolynomialGeometry<2>&>(Mp->geometry()).degree();
            else got = dynamic_cast<const stag::PolynomialGeometry<3>&>(Mp->geometry()).degree();
            EXPECT_EQ(got, deg) << "n=" << n;
            err[deg == 5] = owned_diff(Mp->geometry().measure({P, n}), M->geometry().measure({P, n}), n, n);
            // With the map: the analytic geometry, keeping its checkpoint degree.
            const auto M2 = f->load_manifold("mesh", pm.map(), pm.jacobian());
            if (n == 2) EXPECT_EQ(dynamic_cast<const stag::AnalyticGeometry<2>&>(M2->geometry()).checkpoint_degree(), deg);
            else EXPECT_EQ(dynamic_cast<const stag::AnalyticGeometry<3>&>(M2->geometry()).checkpoint_degree(), deg);
            f->close();
        }
        EXPECT_LT(err[1], 1e-3 * err[0]) << "n=" << n << " degree 2 " << err[0] << " degree 5 " << err[1];
    }
}

// ---------------------------------------------------------------------------
// PolynomialGeometry (CG coordinates) and VertexGeometry
// ---------------------------------------------------------------------------

namespace {

// x_a = xi_a + eps * prod_b q(xi_b), with q of degree p on [0, 1]: a
// polynomial of degree p in each reference coordinate.
MapFunction poly_map(int n, int p, Real eps = 0.05)
{
    return per_point(n, [n, p, eps](const Real* xi, Real* x) {
        Real v = 1;
        for (int b = 0; b < n; ++b) {
            const Real t = xi[b];
            Real q = p == 1 ? (1 + t) : t * (1 - t);
            if (p >= 3) q *= t - Real(0.3);
            if (p >= 4) q *= t - Real(0.7);
            if (p >= 5) q *= t - Real(0.45);
            v *= q;
        }
        for (int a = 0; a < n; ++a) x[a] = xi[a] + (a + 1) * eps * v;
    }, n);
}

// A k-form with polynomial coefficients of degree 3 in each coordinate.
FormFunction poly_form(int n, int k)
{
    return [n, k](std::span<const Real> x, std::span<Scalar> out) {
        for (int I = 0; I < test::binomial(n, k); ++I) {
            Real v = 1;
            for (int a = 0; a < n; ++a) {
                const Real t = x[a];
                v *= 1 + (0.3 + 0.2 * I) * t - (0.5 + 0.1 * a) * t * t + 0.25 * t * t * t;
            }
            out[I] = v;
        }
    };
}

Real max_abs_diff(const std::vector<Real>& a, const std::vector<Real>& b)
{
    Real m = 0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

} // namespace

// CG coordinates interpolated from the identity reproduce the
// RectilinearGeometry exactly for every degree: measures, coordinates and
// all three de Rham maps, including the ghost cells beyond walls (point
// reflection) and the pieces of dual cells split at primal planes.
TEST(PolynomialGeometry, IdentityReproducesRectilinear)
{
    const std::vector<Layout> layouts{{UP, UP, UP}, {UD, UP, UD}, {SB, UP, SD}};
    for (int deg = 1; deg <= 5; ++deg)
        for (int n = 1; n <= 3; ++n)
            for (const auto& per : boundary_cases(n))
                for (const auto& u : layouts) {
                    // In 3D: uniform primal cells, degrees 1, 3 and 5 (2D covers the rest).
                    if (n == 3 && (u[0] != UP || deg % 2 == 0)) continue;
                    auto build = [&]<int Dim>() {
                        auto topo = topology<Dim>(per);
                        typename stag::RectilinearGeometry<Dim>::Options ro;
                        typename stag::PolynomialGeometry<Dim>::Options po;
                        po.degree = deg;
                        for (int a = 0; a < Dim; ++a) {
                            ro.lengths[a] = po.lengths[a] = 1 + 0.5 * a;
                            ro.layout[a] = po.layout[a] = u[a];
                        }
                        return std::make_pair(
                            DiscreteManifold::create(topo, stag::RectilinearGeometry<Dim>::create(topo, ro),
                                                     GridMapping::straight_on_primal()),
                            DiscreteManifold::create(topo, stag::PolynomialGeometry<Dim>::interpolate(topo, identity(Dim), po),
                                                     GridMapping::straight_on_primal()));
                    };
                    auto [R, G] = n == 1 ? build.template operator()<1>()
                                         : n == 2 ? build.template operator()<2>() : build.template operator()<3>();
                    const std::string where = label(n, per, u) + " degree " + std::to_string(deg);
                    for (Complex c : {P, D}) {
                        for (int k = 0; k <= n; ++k)
                            EXPECT_LT(local_diff(R->geometry().measure({c, k}).local_vec(),
                                                 G->geometry().measure({c, k}).local_vec()),
                                      1e-12)
                                << where << " measure k=" << k;
                        EXPECT_LT(local_diff(R->geometry().coordinates(c).local_vec(),
                                             G->geometry().coordinates(c).local_vec()),
                                  1e-12)
                            << where << " coordinates";
                    }
                    bool open = false;
                    for (int ax = 0; ax < n; ++ax) open = open || !per[ax];
                    for (int k = 0; k <= n; ++k)
                        for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                            // Dual cells are integrated in pieces here: a polynomial form,
                            // integrated exactly by both, makes the results comparable.
                            const FormFunction wv = poly_form(n, k);
                            const Quadrature q{6};
                            const Form a = test::from_components(R->space(k, o), wv, q);
                            const Form b = test::from_components(G->space(k, o), wv, q);
                            EXPECT_LT(local_diff(a.global_vec(), b.global_vec()), 1e-11) << where << " de Rham k=" << k;
                            if (!open) continue;
                            Form ea = R->space(k, o)->zeros(), eb = G->space(k, o)->zeros();
                            const FieldKind kind = test::components_kind(*R->space(k, o));
                            ea.set_exterior_values(wv, kind, q);
                            eb.set_exterior_values(wv, kind, q);
                            EXPECT_LT(local_diff(ea.exterior_vec(), eb.exterior_vec()), 1e-11)
                                << where << " exterior k=" << k;
                        }
                }
}

// Degree p reproduces maps that are polynomials of degree p in each
// reference coordinate: the map and its Jacobian agree with the analytic
// ones at any point, and so do the primal measures.
TEST(PolynomialGeometry, ReproducesPolynomialMaps)
{
    for (int deg = 1; deg <= 5; ++deg)
        for (int n = 1; n <= 3; ++n) {
            const MapFunction m = poly_map(n, deg);
            const auto G = polynomial_manifold(n, {false, false, false}, m, [&](auto& o) { o.degree = deg; });
            const auto A = analytic_manifold(n, {false, false, false}, [&](auto& o) { o.map = m; });
            const auto& g = dynamic_cast<const MappedGeometry&>(G->geometry());
            const auto& ga = dynamic_cast<const MappedGeometry&>(A->geometry());
            std::vector<Real> xi;
            for (int p = 0; p < 9; ++p)
                for (int a = 0; a < n; ++a) xi.push_back(std::fmod(0.071 + 0.113 * p + 0.37 * a, 1.0));
            std::vector<Real> x(xi.size()), xa(xi.size()), J(9 * n * n), Ja(9 * n * n);
            g.map(xi, x);
            ga.map(xi, xa);
            g.jacobian(xi, J);
            ga.jacobian(xi, Ja);
            const std::string where = "n=" + std::to_string(n) + " degree " + std::to_string(deg);
            EXPECT_LT(max_abs_diff(x, xa), 1e-13) << where;
            EXPECT_LT(max_abs_diff(J, Ja), 1e-8) << where; // analytic side: finite differences
            // Owned cells only: beyond the walls the analytic map is evaluated, the CG one reflected.
            for (int k = 0; k <= n; ++k)
                EXPECT_LT(owned_diff(G->geometry().measure({P, k}), A->geometry().measure({P, k}), n, k), 1e-8)
                    << where << " k=" << k;
        }
}

// The smooth Jacobian of the velocity conversions: jacobian() itself for
// an analytic map; for a CG map, differences of positions along the grid,
// which see the smooth map through its nodes: exact for polynomial maps the
// interpolant reproduces, and high order at the vertices of a degree-1
// interpolant, where jacobian() jumps from one element to the next.
TEST(PolynomialGeometry, GridJacobianIsSmooth)
{
    for (int n = 1; n <= 3; ++n) {
        const Perturbed pm{n};
        const auto A = analytic_manifold(n, {true, true, true}, [&](auto& o) {
            o.map = pm.map();
            o.jacobian = pm.jacobian();
        });
        const auto& ga = dynamic_cast<const MappedGeometry&>(A->geometry());
        std::vector<Real> xi;
        for (int p = 0; p < 9; ++p)
            for (int a = 0; a < n; ++a) xi.push_back(std::fmod(0.071 + 0.113 * p + 0.37 * a, 1.0));
        std::vector<Real> J(9 * n * n), Jg(9 * n * n);
        ga.jacobian(xi, J);
        stag::grid_jacobian(ga, xi, Jg);
        EXPECT_EQ(max_abs_diff(J, Jg), 0) << "analytic n=" << n;

        const MapFunction m = poly_map(n, 3);
        // At least 6 cells per axis, so the seven points fit inside the walls.
        const auto G = polynomial_manifold(n, {false, false, false}, m, [&](auto& o) { o.degree = 3; }, {6, 7, 6});
        const auto A3 = analytic_manifold(n, {false, false, false}, [&](auto& o) { o.map = m; }, {6, 7, 6});
        std::vector<Real> J3(9 * n * n);
        stag::grid_jacobian(dynamic_cast<const MappedGeometry&>(G->geometry()), xi, Jg);
        dynamic_cast<const MappedGeometry&>(A3->geometry()).jacobian(xi, J3);
        EXPECT_LT(max_abs_diff(Jg, J3), 1e-8) << "cubic n=" << n;
    }
    // Degree 1 at the vertices, periodic and with walls (one-sided stencils).
    for (bool walls : {false, true})
        for (int n = 2; n <= 3; ++n) {
            Real e[2];
            for (int g = 0; g < 2; ++g) {
                const PetscInt N = 8 << g;
                const MapFunction map = walls ? polar(n) : Perturbed{n}.map();
                const auto G = polynomial_manifold(n, {!walls, !walls, !walls}, map, [&](auto& o) {
                    o.degree = 1;
                    if (walls) annulus(n, o);
                }, {N, N, N});
                const auto& geom = dynamic_cast<const MappedGeometry&>(G->geometry());
                const auto axes = *stag::reference_axis_grids(G->geometry());
                std::vector<Real> xi;
                for (int k = 0; k <= (n == 3 ? N : 0); ++k)
                    for (int j = 0; j <= N; ++j)
                        for (int i = 0; i <= N; ++i) {
                            const int idx[3] = {i, j, k};
                            for (int a = 0; a < n; ++a) xi.push_back(axes[a].vertex(idx[a]));
                        }
                const std::size_t P = xi.size() / n;
                std::vector<Real> Jg(P * n * n), Jx(P * n * n);
                stag::grid_jacobian(geom, xi, Jg);
                const auto A = analytic_manifold(n, {!walls, !walls, !walls}, [&](auto& o) {
                    o.map = map;
                    if (walls) annulus(n, o);
                    else o.jacobian = Perturbed{n}.jacobian();
                }, {N, N, N});
                dynamic_cast<const MappedGeometry&>(A->geometry()).jacobian(xi, Jx);
                e[g] = max_abs_diff(Jg, Jx);
            }
            EXPECT_GT(std::log2(e[0] / e[1]), 4.5) << "degree 1 n=" << n << (walls ? " walls" : " periodic") << ": "
                                                    << e[0] << " " << e[1];
        }
}

// Vertices moved at random by up to a quarter of a cell: the seven-point
// one-sided differences turn det J over at some wall vertices, where fewer
// points are taken. The orientation of every point is that of the grid.
TEST(PolynomialGeometry, GridJacobianKeepsTheOrientationOnIrregularMeshes)
{
    for (int n = 2; n <= 3; ++n) {
        const PetscInt N = n == 2 ? 32 : 10;
        const MapFunction map = [n, N](std::span<const Real> xi, std::span<Real> x) {
            for (std::size_t p = 0; p < xi.size() / n; ++p)
                for (int a = 0; a < n; ++a) {
                    const Real s = xi[p * n + a];
                    Real phase = 12.9898 * a;
                    for (int b = 0; b < n; ++b) phase += (78.233 + 37.719 * b) * std::round(xi[p * n + b] * N);
                    const Real r = std::sin(phase) * 43758.5453;
                    const bool wall = s < 1e-12 || s > 1 - 1e-12;
                    x[p * n + a] = s + (wall ? 0 : (r - std::floor(r) - Real(0.5)) / (n * N));
                }
        };
        const auto G = polynomial_manifold(n, {false, false, false}, map, [&](auto& o) { o.degree = 1; }, {N, N, N});
        const auto axes = *stag::reference_axis_grids(G->geometry());
        std::vector<Real> xi;
        for (int k = 0; k <= (n == 3 ? N : 0); ++k)
            for (int j = 0; j <= N; ++j)
                for (int i = 0; i <= N; ++i) {
                    const int idx[3] = {i, j, k};
                    for (int a = 0; a < n; ++a) xi.push_back(axes[a].vertex(idx[a]));
                }
        const std::size_t P = xi.size() / n;
        std::vector<Real> J(P * n * n);
        stag::grid_jacobian(dynamic_cast<const MappedGeometry&>(G->geometry()), xi, J);
        Real least = 1e9, most = -1e9;
        for (std::size_t p = 0; p < P; ++p) {
            const Real* M = &J[p * n * n];
            const Real det = n == 2 ? M[0] * M[3] - M[1] * M[2]
                                    : M[0] * (M[4] * M[8] - M[5] * M[7]) - M[1] * (M[3] * M[8] - M[5] * M[6]) +
                                          M[2] * (M[3] * M[7] - M[4] * M[6]);
            least = std::min(least, det);
            most = std::max(most, det);
        }
        EXPECT_GT(least, 0.15) << "n=" << n;
        EXPECT_LT(most, 4) << "n=" << n;
    }
}

// Stokes' theorem on CG grids of every degree and on both dual placements:
// cells are exact images of reference cells (or barycentric patches), so
// d R(w) = R(dw) up to quadrature error.
TEST(PolynomialGeometry, DeRhamCommutesWithD)
{
    for (int deg = 1; deg <= 5; ++deg)
        for (DualPlacement place : {DualPlacement::ReferenceCentre, DualPlacement::Barycentric})
            for (int n = 1; n <= 3; ++n)
                for (const auto& per : boundary_cases(n))
                    for (int k = 0; k < n; ++k)
                        for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                            // In 3D, degree 2 on every grid; degrees 1, 3 and 5 on the periodic one.
                            if (n == 3 && deg != 2 && (!per[0] || deg == 4)) continue;
                            bool periodic = true;
                            for (int a = 0; a < n; ++a) periodic = periodic && per[a];
                            if (o == Orientation::Twisted && !periodic) continue;
                            const auto M = polynomial_manifold(n, per, Perturbed{n}.map(), [&](auto& opt) {
                                opt.degree = deg;
                                opt.dual_placement = place;
                            }, n == 3 ? std::array<PetscInt, 3>{4, 4, 4} : cells);
                            EXPECT_EQ(M->geometry().dual_placement(), place);
                            const test::TrigForm w{n, k};
                            const auto d = ExteriorDerivative::create(M->space(k, o));
                            const Form Rw = test::from_components(d->domain(), w.value(), Quadrature{14});
                            const Form Rdw = test::from_components(d->range(), w.derivative(), Quadrature{14});
                            const Form dRw = (*d)(Rw);
                            EXPECT_LT(test::diff_max(dRw, Rdw), 1e-9 * Rdw.norm_max())
                                << label(n, per) << " degree " << deg << " k=" << k
                                << (place == DualPlacement::Barycentric ? " barycentric" : "")
                                << (o == Orientation::Straight ? " straight" : " twisted");
                        }
}

// Barycentric dual cells: on the identity map with uniform primal cells
// they are the rectilinear dual cells; on a curved periodic grid the dual
// n-cells still tile the domain (they are the images of a continuous,
// degree-one, piecewise multilinear map of the reference torus).
TEST(PolynomialGeometry, BarycentricDualCells)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& per : boundary_cases(n)) {
            const auto R = analytic_manifold(n, per, [&](auto& o) { o.map = identity(n); });
            const auto B = analytic_manifold(n, per, [&](auto& o) {
                o.map = identity(n);
                o.dual_placement = DualPlacement::Barycentric;
            });
            for (int k = 0; k <= n; ++k)
                EXPECT_LT(local_diff(R->geometry().measure({D, k}).local_vec(), B->geometry().measure({D, k}).local_vec()),
                          1e-12)
                    << label(n, per) << " k=" << k;
            EXPECT_LT(local_diff(R->geometry().coordinates(D).local_vec(), B->geometry().coordinates(D).local_vec()), 1e-12);
        }
    for (int deg = 1; deg <= 5; ++deg)
        for (int n = 2; n <= 3; ++n) {
            if (n == 3 && deg == 4) continue; // cost
            const auto M = polynomial_manifold(n, {true, true, true}, Perturbed{n, 0.08}.map(), [&](auto& o) {
                o.degree = deg;
                o.dual_placement = DualPlacement::Barycentric;
            });
            EXPECT_NEAR(owned_sum(M->geometry().measure({D, n}), n, 0), 1.0, 1e-12) << "n=" << n << " degree " << deg;
            EXPECT_NEAR(owned_sum(M->geometry().measure({P, n}), n, n), 1.0, 1e-12) << "n=" << n << " degree " << deg;
        }
}

// A closed annulus with a periodic angle (shift zero across the seam): the
// vertex geometry is the polygonal annulus, whose area is known exactly,
// and Stokes' theorem holds across the seam.
TEST(PolynomialGeometry, AnnulusAcrossTheSeam)
{
    const std::array<PetscInt, 3> N{4, 24, 3};
    auto topo = topology<2>({false, true, false}, N);
    const int nr = 5, nt = 25; // vertex planes, including the last angle plane
    std::vector<Real> vertices;
    for (int j = 0; j < nt; ++j)
        for (int i = 0; i < nr; ++i) {
            const Real r = 1 + Real(i) / 4, th = 2 * test::pi * j / 24;
            vertices.push_back(r * std::cos(th));
            vertices.push_back(r * std::sin(th));
        }
    stag::ReferenceGrid<2> ref;
    ref.lengths = {1.0, 2 * test::pi};
    ref.origin = {1.0, 0.0};
    auto geom = stag::VertexGeometry<2>::create(topo, vertices, ref);
    EXPECT_EQ(geom->degree(), 1);
    EXPECT_EQ(geom->period_shift(1)[0], 0.0);
    EXPECT_EQ(geom->period_shift(1)[1], 0.0);
    const auto M = DiscreteManifold::create(topo, geom, GridMapping::straight_on_primal());
    const Real polygon = 12 * std::sin(2 * test::pi / 24) * (4 - 1);
    EXPECT_NEAR(owned_sum(M->geometry().measure({P, 2}), 2, 2), polygon, 1e-12);
    EXPECT_NEAR(owned_sum(M->geometry().measure({D, 2}), 2, 0), polygon, 1e-12);
    for (int k = 0; k < 2; ++k) {
        const test::TrigForm w{2, k};
        const auto d = ExteriorDerivative::create(M->space(k, Orientation::Straight));
        const Form Rw = test::from_components(d->domain(), w.value(), Quadrature{30});
        const Form Rdw = test::from_components(d->range(), w.derivative(), Quadrature{30});
        EXPECT_LT(test::diff_max((*d)(Rw), Rdw), 1e-9 * Rdw.norm_max()) << "k=" << k;
    }
    // Degree 2 from the polar map: the area converges to 3 pi.
    typename stag::PolynomialGeometry<2>::Options o;
    o.lengths = {1.0, 2 * test::pi};
    o.origin = {1.0, 0.0};
    auto g2 = stag::PolynomialGeometry<2>::interpolate(topo, polar(2), o);
    const auto M2 = DiscreteManifold::create(topo, g2, GridMapping::straight_on_primal());
    EXPECT_NEAR(owned_sum(M2->geometry().measure({P, 2}), 2, 2), 3 * test::pi, 2e-3);
}

// create() rejects a bad degree, a node array of the wrong size, a periodic
// axis whose last node plane is not a shifted copy of the first, and
// orientation-reversing nodes.
TEST(PolynomialGeometry, RejectsBadNodes)
{
    auto topo = topology<2>({true, false, false});
    typename stag::PolynomialGeometry<2>::Options o;
    for (int deg : {0, 6}) {
        o.degree = deg;
        EXPECT_THROW((void)stag::PolynomialGeometry<2>::interpolate(topo, identity(2), o), Error) << deg;
    }
    o.degree = 2;
    EXPECT_THROW((void)stag::PolynomialGeometry<2>::create(topo, std::vector<Real>(10, 0.0), o), Error);
    EXPECT_THROW((void)stag::PolynomialGeometry<2>::interpolate(topo, per_point(2, [](const Real* xi, Real* x) {
                     x[0] = xi[0] + 0.1 * xi[0] * xi[1];
                     x[1] = xi[1];
                 }, 2), o),
                 Error);
    EXPECT_THROW((void)stag::PolynomialGeometry<2>::interpolate(topo, per_point(2, [](const Real* xi, Real* x) {
                     x[0] = xi[0];
                     x[1] = -xi[1];
                 }, 2), o),
                 Error);
    EXPECT_NO_THROW((void)stag::PolynomialGeometry<2>::interpolate(topo, Perturbed{2}.map(), o));
}

// ---------------------------------------------------------------------------
// Proxy reconstruction (Piola maps)
// ---------------------------------------------------------------------------

namespace {

// x = A xi: a non-orthogonal affine map, shift periodic with s_a = A L e_a.
MapFunction affine(int n)
{
    return per_point(n, [n](const Real* xi, Real* x) {
        static constexpr Real A[3][3] = {{1.0, 0.3, 0.0}, {0.2, 1.1, 0.1}, {0.0, 0.25, 0.9}};
        for (int i = 0; i < n; ++i) {
            x[i] = 0;
            for (int a = 0; a < n; ++a) x[i] += A[i][a] * xi[a];
        }
    }, n);
}

} // namespace

// On an affine (non-orthogonal) map the Piola maps make the proxies of a
// constant field exact, at cells and at vertices, for every degree, reading,
// orientation and grid; on a curved CG grid the cell proxies of a smooth
// 1-form converge at second order.
TEST(MappedProxy, PiolaMaps)
{
    for (int n = 2; n <= 3; ++n)
        for (const auto& per : boundary_cases(n)) {
            const auto M = analytic_manifold(n, per, [&](auto& o) { o.map = affine(n); });
            for (int k = 0; k <= n; ++k)
                for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                    for (ProxyLocation at : {ProxyLocation::Cells, ProxyLocation::Vertices}) {
                        std::vector<FieldKind> kinds;
                        if (!(n == 2 && k == 1)) kinds.push_back(FieldKind::Components);
                        if (k == 1) kinds.push_back(FieldKind::OneForm);
                        if (k == n - 1) kinds.push_back(FieldKind::NMinusOneForm);
                        for (FieldKind kind : kinds) {
                            const int m = kind == FieldKind::Components ? test::binomial(n, k) : n;
                            const FormFunction c = [m](std::span<const Real>, std::span<Scalar> out) {
                                for (int i = 0; i < m; ++i) out[i] = 0.5 + 0.75 * i - 0.2 * i * i;
                            };
                            const Form f = M->space(k, o)->from_function(c, kind);
                            const Form y = reconstruct_proxy(f, kind, at);
                            const Form want = y.space_ptr()->from_function(c);
                            EXPECT_LT(test::diff_max(y, want), 1e-12)
                                << label(n, per) << " k=" << k << (o == Orientation::Straight ? " straight" : " twisted")
                                << (at == ProxyLocation::Cells ? " cells" : " vertices") << " kind "
                                << static_cast<int>(kind);
                        }
                    }
        }
    // Convergence on a curved periodic CG grid.
    Real prev = 0;
    for (int N : {8, 16}) {
        const auto M = polynomial_manifold(2, {true, true, true}, Perturbed{2, 0.06}.map(), [&](auto&) {},
                                           std::array<PetscInt, 3>{N, N, 1});
        const FormFunction u = [](std::span<const Real> x, std::span<Scalar> out) {
            out[0] = std::sin(2 * test::pi * x[0]) * std::cos(2 * test::pi * x[1]);
            out[1] = std::cos(2 * test::pi * (x[0] + x[1]));
        };
        const Form f = M->space(1, Orientation::Straight)->from_function(u, FieldKind::OneForm, Quadrature{8});
        const Form y = reconstruct_proxy(f, FieldKind::OneForm);
        const Form want = y.space_ptr()->from_function(u);
        const Real err = test::diff_max(y, want);
        if (prev > 0) EXPECT_GT(prev / err, 3.0) << "N=" << N << " error " << err;
        prev = err;
    }
}

// A polynomial mesh saves its nodes and comes back identical, with forms
// loading into it; its XDMF file is written too.
TEST(PolynomialGeometry, CheckpointRoundTrip)
{
    if (!CheckpointFile::available()) GTEST_SKIP() << "built without HDF5";
    const std::string path = "polynomial_geometry_test.h5";
    for (int deg = 1; deg <= 5; ++deg)
        for (int n = 1; n <= 3; ++n) {
            if (n == 3 && deg == 4) continue; // cost
            const auto M = polynomial_manifold(n, {true, false, true}, Perturbed{n}.map(), [&](auto& o) {
                o.degree = deg;
                o.dual_placement = deg == 2 ? DualPlacement::Barycentric : DualPlacement::ReferenceCentre;
            });
            const Form u = test::from_components(M->space(n - 1, Orientation::Twisted), test::TrigForm{n, n - 1}.value());
            {
                auto f = CheckpointFile::open(PETSC_COMM_WORLD, path, FileMode::Write);
                f->save(*M, "mesh");
                f->save(u, "u");
                EXPECT_EQ(f->mesh_geometry("mesh"), "polynomial");
                if (n > 1) f->write_xdmf("polynomial_geometry_test.xmf");
                f->close();
            }
            auto f = CheckpointFile::open(PETSC_COMM_WORLD, path, FileMode::Read);
            EXPECT_THROW((void)f->load_manifold("mesh", Perturbed{n}.map()), TypeError);
            const auto M2 = f->load_manifold("mesh");
            EXPECT_EQ(M2->geometry().dual_placement(), M->geometry().dual_placement());
            const Form v = f->load(M2->space(n - 1, Orientation::Twisted), "u");
            EXPECT_LT(local_diff(u.global_vec(), v.global_vec()), 1e-14);
            // The same mesh: forms also load into the original one.
            const Form w = f->load(M->space(n - 1, Orientation::Twisted), "u");
            EXPECT_LT(local_diff(u.global_vec(), w.global_vec()), 1e-14);
            for (Complex c : {P, D})
                for (int k = 0; k <= n; ++k)
                    EXPECT_LT(local_diff(M->geometry().measure({c, k}).local_vec(), M2->geometry().measure({c, k}).local_vec()),
                              1e-13)
                        << "n=" << n << " degree " << deg << " k=" << k;
            f->close();
        }
}
