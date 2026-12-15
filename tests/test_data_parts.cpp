// Data parts of tangents and covectors: natural boundary data and exterior
// values as differentiable inputs (Form data algebra, transposes with the
// data parts, derivatives of with_boundary_values / with_exterior_values /
// with_natural_values, the essential-data leaf and constrained_residual;
// the stars, cups and TRiSK operators that read or write natural data).
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "operator_contract.hpp"

#include "declib/operators/boundary_nodes.hpp"
#include "declib/operators/derived.hpp"
#include "declib/operators/essential.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/interior_product.hpp"
#include "declib/operators/trisk.hpp"
#include "declib/operators/wedge.hpp"
#include "declib/solvers/nonlinear_solver.hpp"

using namespace declib;
using test::detail::full_diff;
using test::detail::full_dot;
using test::detail::full_norm;
using test::detail::give_exterior_values;
using test::detail::give_natural_data;

namespace {

struct Grid {
    int n;
    std::array<bool, 3> periodic;
    std::string label;
};

// Walls on every axis (corners of two and three walls), and walls with a periodic axis (periodic images of
// the cells outside the domain).
const Grid grids[] = {{1, {false, false, false}, "1D"},
                      {2, {false, false, false}, "2D"},
                      {2, {true, false, false}, "2D periodic x"},
                      {3, {false, false, false}, "3D"},
                      {3, {false, false, true}, "3D periodic z"}};

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

std::shared_ptr<const DiscreteManifold> manifold(const Grid& g, const GridMapping& m)
{
    const PetscInt N = g.n == 1 ? 12 : (g.n == 2 ? 6 : 4);
    return test::make_box_manifold(g.n, {N, N, N}, {1, 1, 1}, g.periodic, m);
}

// The space of k-forms hosted on the dual (primal) complex.
SpacePtr hosted(const std::shared_ptr<const DiscreteManifold>& M, int k, bool primal)
{
    for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
        const auto V = M->space(k, o);
        if ((V->cells().complex == Complex::Primal) == primal) return V;
    }
    return nullptr;
}

// A random form of V with natural data (phase p) and, where V takes them, exterior values.
Form random_with_data(const SpacePtr& V, Real p, bool natural = true, bool exterior = true)
{
    Form x = test::random_form(V);
    if (natural) give_natural_data(x, p);
    if (exterior) give_exterior_values(x, p + 0.4);
    return x;
}

Real tol_of(const std::vector<Real>& sizes)
{
    Real s = 1;
    for (Real r : sizes) s = std::max(s, r);
    return 1e-12 * s;
}

std::string name_of(const SpacePtr& V, const Grid& g)
{
    return to_string(V->type()) + " " + g.label;
}

} // namespace

TEST(DataParts, FormDataAlgebra)
{
    // add_data / scale_data / data_dot act on the natural data and exterior
    // values and leave the owned values alone; data_dot counts each cell
    // outside the domain once on any number of ranks.
    for (const auto& g : grids)
        for (int k = 0; k < g.n; ++k) {
            const auto M = manifold(g, GridMapping::straight_on_primal());
            const auto V = hosted(M, k, false);
            SCOPED_TRACE(name_of(V, g));
            Form a = random_with_data(V, 0.1), b = random_with_data(V, 0.7), c = random_with_data(V, 1.3);
            ASSERT_TRUE(a.has_data());
            const Real aa = PetscRealPart(a.data_dot(a));
            EXPECT_GT(aa, 0);
            EXPECT_NEAR(PetscRealPart(a.data_dot(b)), PetscRealPart(b.data_dot(a)), 1e-13 * (1 + aa));
            const Scalar ac = a.data_dot(c), bc = b.data_dot(c);
            const Form owned = a.copy();
            a.add_data(2, b);
            EXPECT_NEAR(PetscRealPart(a.data_dot(c)), PetscRealPart(ac + Scalar(2) * bc), 1e-12 * (1 + aa));
            EXPECT_EQ(test::diff_max(a, owned), 0) << "add_data changed owned values";
            a.scale_data(-0.5);
            EXPECT_NEAR(PetscRealPart(a.data_dot(c)), PetscRealPart(Scalar(-0.5) * (ac + Scalar(2) * bc)),
                        1e-12 * (1 + aa));
            // A form without data adds them.
            Form z = test::random_form(V);
            z.add_data(1, b);
            EXPECT_NEAR(PetscRealPart(z.data_dot(c)), PetscRealPart(bc), 1e-12 * (1 + aa));
            z.clear_data();
            EXPECT_FALSE(z.has_data());
            EXPECT_EQ(PetscRealPart(z.data_dot(c)), 0);
        }
}

TEST(DataParts, ExteriorDerivativeTransposeCarriesData)
{
    // <d x, w> = <x, d^T w> with the natural data of x and the data part of
    // d^T w (including the corners that the fill derives from faces and
    // owned values), on walls, corners and periodic images.
    for (const auto& m : mappings)
        for (const auto& g : grids)
            for (int k = 0; k < g.n; ++k) {
                const auto M = manifold(g, m);
                const auto V = hosted(M, k, false);
                SCOPED_TRACE(name_of(V, g) + " " + test::mapping_name(m));
                const auto d = ExteriorDerivative::create(V);
                EXPECT_TRUE(d->reads_boundary_data());
                EXPECT_TRUE(d->has_data_transpose());
                const Form x = random_with_data(V, 0.3, true, false);
                const Form w = test::random_form(d->range());
                const Form y = (*d)(x);
                Form z = V->zeros();
                d->apply_transpose(w, z);
                const Scalar lhs = test::dot(y, w), rhs = full_dot(x, z);
                EXPECT_NEAR(PetscRealPart(lhs), PetscRealPart(rhs),
                            tol_of({full_norm(y) * full_norm(w), full_norm(x) * full_norm(z)}));
                EXPECT_TRUE(z.has_boundary_values());
                EXPECT_GT(PetscRealPart(z.data_dot(z)), 0) << "the data part of d^T w";
            }
}

TEST(DataParts, BoundaryValuesAreALeaf)
{
    // y = d(with_boundary_values(x, g)) (squared for n-forms): tangents carry the direction of
    // g, adjoints return its covector in the boundary space; sweeps,
    // tangent()/adjoint() graphs and a Taylor test agree.
    for (const auto& m : mappings)
        for (const auto& gr : grids)
            for (int k = 0; k < gr.n; ++k) {
                const auto M = manifold(gr, m);
                const auto V = hosted(M, k, false);
                const auto B = V->boundary_space();
                SCOPED_TRACE(name_of(V, gr) + " " + test::mapping_name(m));
                const auto d = ExteriorDerivative::create(V);
                const Expr x = Expr::argument(V, "x"), g = Expr::argument(B, "g");
                const Expr u = (*d)(with_boundary_values(x, g));
                // A nonlinear output where pointwise products exist (n-forms).
                const bool square = k + 1 == gr.n;
                const Expr y = square ? u * u : u;
                const auto G = ComposedOperator::create(y, {x, g}, "d(x with g)^2");
                const auto L = ComposedOperator::create(u, {x, g}, "d(x with g)");
                EXPECT_EQ(L->structure(), Structure::Linear);
                // Point and directions; the natural data of the direction of x are replaced by those of g.
                const Form px = test::random_form(V), pg = test::random_form(B);
                const Form vx = random_with_data(V, 0.2, true, false), vg = test::random_form(B);
                const Form w = test::random_form(d->range());
                MultiForm X(G->domains()), Vd(G->domains()), Y(G->ranges()), Z(G->domains());
                X[0] = px.copy();
                X[1] = pg.copy();
                Vd[0] = vx.copy();
                Vd[1] = vg.copy();
                G->apply_jacobian(X, Vd, Y);
                // Tangent graph.
                const Expr dx = Expr::argument(V, "dx"), dg = Expr::argument(B, "dg");
                const auto T = ComposedOperator::create(tangent(y, {{x, dx}, {g, dg}}), {x, g, dx, dg}, "tangent");
                Form yt = d->range()->zeros();
                T->apply({&px, &pg, &vx, &vg}, yt);
                EXPECT_LT(full_norm(full_diff(yt, Y[0])), 1e-12 * std::max<Real>(1, full_norm(Y[0])));
                // The linear part: its Jacobian is itself, with the data of the direction g.
                Form lv = d->range()->zeros();
                L->apply({&vx, &vg}, lv);
                MultiForm LY(L->ranges());
                L->apply_jacobian(X, Vd, LY);
                EXPECT_LT(full_norm(full_diff(LY[0], lv)), 1e-12 * std::max<Real>(1, full_norm(lv)));
                // Adjoint: sweep and graph.
                G->apply_jacobian_transpose({&px, &pg}, {&w}, Z.pointers());
                const Expr we = Expr::argument(d->range(), "w");
                const auto A = ComposedOperator::create(adjoint({y}, {we}, {x, g}), {x, g, we}, "adjoint");
                Form zx = V->zeros(), zg = B->zeros();
                A->apply({&px, &pg, &w}, {&zx, &zg});
                EXPECT_LT(full_norm(full_diff(zx, Z[0])), 1e-12 * std::max<Real>(1, full_norm(Z[0])));
                EXPECT_LT(full_norm(full_diff(zg, Z[1])), 1e-12 * std::max<Real>(1, full_norm(Z[1])));
                EXPECT_FALSE(Z[0].has_boundary_values() && PetscRealPart(Z[0].data_dot(Z[0])) > 0)
                    << "the covector of x has no natural data (they come from g)";
                EXPECT_GT(Z[1].norm_max(), 1e-6);
                const Scalar lhs = test::dot(Y[0], w);
                const Scalar rhs = full_dot(vx, Z[0]) + test::dot(vg, Z[1]);
                EXPECT_NEAR(PetscRealPart(lhs), PetscRealPart(rhs),
                            tol_of({full_norm(Y[0]) * w.norm_max(), full_norm(vx) * full_norm(Z[0]),
                                    vg.norm_max() * Z[1].norm_max()}));
                // Taylor in g: G(x, g + h vg) - G(x, g) - h J vg = O(h^2).
                std::vector<Real> r;
                Form ylin = d->range()->zeros();
                {
                    const Form zero = V->zeros();
                    MultiForm Vg(G->domains()), Yg(G->ranges());
                    Vg[1] = vg.copy();
                    G->apply_jacobian(X, Vg, Yg);
                    ylin = Yg[0].copy();
                }
                const Form y0 = [&] {
                    Form t = d->range()->zeros();
                    G->apply({&px, &pg}, t);
                    return t;
                }();
                for (Real h : {1e-2, 1e-3}) {
                    Form gh = pg.copy();
                    gh.axpy(h, vg);
                    Form yh = d->range()->zeros();
                    G->apply({&px, &gh}, yh);
                    yh.axpy(-1, y0);
                    yh.axpy(-h, ylin);
                    r.push_back(yh.norm_max());
                }
                if (square)
                    EXPECT_GT(r[0] / std::max<Real>(r[1], 1e-300), 50) << r[0] << " " << r[1];
                else
                    EXPECT_LT(r[0], 1e-11 * std::max<Real>(1, y0.norm_max()));
            }
}

TEST(DataParts, DirectionsCarryNaturalData)
{
    // A direction with natural data: J v = d v + d' v with the data, and the
    // covector J^T w sums the data parts of both paths.
    for (const auto& gr : grids)
        for (int k = 0; k < gr.n; ++k) {
            const auto M = manifold(gr, GridMapping::straight_on_primal());
            const auto V = hosted(M, k, false);
            SCOPED_TRACE(name_of(V, gr));
            const auto d1 = ExteriorDerivative::create(V), d2 = ExteriorDerivative::create(V);
            const Expr x = Expr::argument(V, "x");
            const auto G = ComposedOperator::create((*d1)(x) + Scalar(2) * (*d2)(x), {x}, "d + 2d");
            const Form px = test::random_form(V);
            const Form v = random_with_data(V, 0.6, true, false);
            const Form w = test::random_form(d1->range());
            Form y = d1->range()->zeros(), z = V->zeros();
            G->apply_jacobian(px, v, y);
            Form want = (*d1)(v);
            want.scale(3);
            EXPECT_LT(test::diff_max(y, want), 1e-12 * std::max<Real>(1, want.norm_max()));
            G->apply_jacobian_transpose(px, w, z);
            Form zw = V->zeros();
            d1->apply_transpose(w, zw);
            zw.scale(3);
            zw.scale_data(3);
            EXPECT_LT(full_norm(full_diff(z, zw)), 1e-12 * std::max<Real>(1, full_norm(zw)));
            EXPECT_NEAR(PetscRealPart(test::dot(y, w)), PetscRealPart(full_dot(v, z)),
                        tol_of({y.norm_max() * w.norm_max(), full_norm(v) * full_norm(z)}));
            // The adjoint graph sums the two covectors with their data.
            const Expr we = Expr::argument(d1->range(), "w");
            const auto A = ComposedOperator::create(adjoint((*d1)(x) + Scalar(2) * (*d2)(x), we, {x}), {x, we});
            Form za = V->zeros();
            A->apply({&px, &w}, za);
            EXPECT_LT(full_norm(full_diff(za, zw)), 1e-12 * std::max<Real>(1, full_norm(zw)))
                << "owned " << test::diff_max(za, zw) << " data " << PetscRealPart(za.data_dot(za)) << " vs "
                << PetscRealPart(zw.data_dot(zw)) << " cross " << PetscRealPart(za.data_dot(zw));
        }
}

TEST(DataParts, ExteriorValuesAreALeaf)
{
    // with_exterior_values(x, e) is linear in (x, e): its tangent takes the
    // exterior values of the direction of e, its adjoint returns the
    // exterior part of the covector to e and the rest to x.
    for (const auto& gr : grids)
        for (int k = 0; k <= gr.n; ++k)
            for (bool primal : {true, false}) {
                const auto M = manifold(gr, GridMapping::straight_on_primal());
                const auto V = hosted(M, k, primal);
                Form probe = V->zeros();
                if (!give_exterior_values(probe, 0)) continue;
                SCOPED_TRACE(name_of(V, gr));
                const Expr x = Expr::argument(V, "x"), e = Expr::argument(V, "e");
                const Expr y = with_exterior_values(x, e);
                const auto G = ComposedOperator::create(y, {x, e}, "x with e");
                EXPECT_EQ(G->structure(), Structure::Linear);
                const Form px = test::random_form(V), pe = test::random_form(V);
                const bool natural = !primal && k < gr.n;
                const Form vx = random_with_data(V, 0.2, natural, true), ve = random_with_data(V, 0.9, natural, true);
                MultiForm X(G->domains()), Vd(G->domains()), Y(G->ranges());
                X[0] = px.copy();
                X[1] = pe.copy();
                Vd[0] = vx.copy();
                Vd[1] = ve.copy();
                G->apply_jacobian(X, Vd, Y);
                // Owned values and natural data of vx, exterior values of ve.
                Form want = vx.copy();
                want.set_exterior_values(ve);
                EXPECT_LT(full_norm(full_diff(Y[0], want)), 1e-13 * std::max<Real>(1, full_norm(want)));
                const Form w = random_with_data(V, 1.5, natural, true);
                Form zx = V->zeros(), ze = V->zeros();
                G->apply_jacobian_transpose({&px, &pe}, {&w}, {&zx, &ze});
                EXPECT_NEAR(PetscRealPart(full_dot(Y[0], w)), PetscRealPart(full_dot(vx, zx) + full_dot(ve, ze)),
                            tol_of({full_norm(Y[0]) * full_norm(w), full_norm(vx) * full_norm(zx),
                                    full_norm(ve) * full_norm(ze)}));
                EXPECT_EQ(ze.norm_max(), 0) << "e contributes only its exterior values";
                EXPECT_TRUE(ze.has_exterior_values());
            }
}

TEST(DataParts, NaturalValuesAreAffine)
{
    // with_natural_values(x) replaces the natural data by those the space
    // declares: affine, with the derivative dropping the natural data of the
    // direction.
    for (const auto& gr : grids) {
        const auto M = manifold(gr, GridMapping::straight_on_primal());
        const auto V0 = hosted(M, 0, false);
        SCOPED_TRACE(name_of(V0, gr));
        const FormFunction f = [](std::span<const Real> p, std::span<Scalar> o) { o[0] = 1 + p[0]; };
        const auto V = V0->with_natural({NaturalCondition{.region = BoundaryRegion::all(), .value = f}});
        const auto d = ExteriorDerivative::create(V);
        const Expr x = Expr::argument(V, "x");
        const auto G = ComposedOperator::create((*d)(with_natural_values(x)), {x}, "d(natural)");
        EXPECT_EQ(G->structure(), Structure::Affine);
        Form px = V->zeros(), v = V->zeros();
        VecCopy(test::random_form(V0).global_vec(), px.global_vec());
        VecCopy(test::random_form(V0).global_vec(), v.global_vec());
        give_natural_data(v, 0.5);
        Form y = d->range()->zeros(), z = V->zeros();
        G->apply_jacobian(px, v, y);
        Form vo = v.copy();
        vo.clear_data();
        const Form want = (*d)(vo);
        EXPECT_LT(test::diff_max(y, want), 1e-12 * std::max<Real>(1, want.norm_max()));
        const Form w = test::random_form(d->range());
        G->apply_jacobian_transpose(px, w, z);
        EXPECT_EQ(PetscRealPart(z.data_dot(z)), 0);
        EXPECT_NEAR(PetscRealPart(test::dot(y, w)), PetscRealPart(full_dot(v, z)),
                    tol_of({y.norm_max() * w.norm_max(), full_norm(v) * full_norm(z)}));
    }
}

TEST(DataParts, ReadersWithoutDataDerivativesAreRefused)
{
    // The interior product reads the natural data of its form and has no
    // derivative in them (exterior values in transport: the next step):
    // the exact derivative in g is refused, naming the node; the approximate
    // one freezes the data.
    const auto M = manifold(grids[1], GridMapping::straight_on_primal());
    const int n = 2;
    const auto XS = M->space(n - 1, Orientation::Twisted);
    const auto V = hosted(M, 1, false);
    const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::upwind());
    const Form Xf = test::random_form(XS);
    const Expr X = Expr::parameter(Xf, "X");
    const Expr a = Expr::argument(V, "a"), g = Expr::argument(V->boundary_space(), "g");
    const Expr y = (*ip)(X, with_boundary_values(a, g));
    const Expr w = Expr::argument(ip->range(), "w");
    try {
        (void)adjoint(y, w, {g});
        ADD_FAILURE() << "no TypeError";
    } catch (const TypeError& e) {
        EXPECT_NE(std::string(e.what()).find(ip->name()), std::string::npos) << e.what();
    }
    EXPECT_THROW((void)tangent(y, {{g, Expr::argument(V->boundary_space(), "dg")}}), TypeError);
    const auto G = ComposedOperator::create(y, {a, g}, "ip with g");
    MultiForm P(G->domains());
    P[0] = test::random_form(V);
    P[1] = test::random_form(V->boundary_space());
    EXPECT_THROW((void)G->jacobian(P, Linearization::Exact), TypeError);
    // Approximate: no derivative in g.
    const auto J = G->jacobian(P, Linearization::Approximate);
    MultiForm Vd(G->domains()), Y(G->ranges());
    Vd[1] = test::random_form(V->boundary_space());
    J->apply(Vd, Y);
    EXPECT_EQ(Y[0].norm_max(), 0);
    const auto Aa = ComposedOperator::create(adjoint(y, w, {a, g}, Linearization::Approximate), {a, g, w});
    Form za = V->zeros(), zg = V->boundary_space()->zeros();
    const Form wf = test::random_form(ip->range());
    Aa->apply({&P[0], &P[1], &wf}, {&za, &zg});
    EXPECT_EQ(zg.norm_max(), 0);
}

TEST(DataParts, ConstrainedResidualMatchesTheSolver)
{
    // constrained_residual(G, x, g) is the residual NonlinearSolver solves
    // (G at the constrained point on the free cells, x - g on the
    // constrained ones): zero at the solution, and its adjoint in the
    // essential data g passes the dot test.
    for (int n = 1; n <= 2; ++n) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const auto M = test::make_manifold(n, n == 1 ? 12 : 6, false);
        const FormFunction gf = [](std::span<const Real> p, std::span<Scalar> o) {
            Real s = 0.5;
            for (Real c : p) s += 0.3 * std::sin(2 * c);
            o[0] = s;
        };
        const auto V = hosted(M, 0, true)->with_essential({EssentialCondition{BoundaryRegion::all(), gf}});
        const Expr u = Expr::argument(V, "u");
        const auto F = ComposedOperator::create((*hodge_laplacian(V))(u) + u * u * u, {u}, "cubic");
        const Form ustar = test::from_components(V, gf);
        const Form b = (*F)(ustar);
        // The residual graph, with the essential data a leaf.
        const auto gdata = essential_data(V);
        const Expr gl = Expr::argument(V, "g");
        const Expr bl = Expr::parameter(b, "b");
        const auto Fb = ComposedOperator::create((*hodge_laplacian(V))(u) + u * u * u - bl, {u}, "cubic - b");
        const Expr R = constrained_residual(Fb->as_nonlinear(), u, gl);
        const auto RG = ComposedOperator::create(R, {u, gl}, "constrained residual");
        // At the solution: zero.
        auto problem = NonlinearProblem::create(F, b);
        NonlinearSolver solver(PETSC_COMM_WORLD, {.rtol = 1e-13, .atol = 1e-13, .linear_rtol = 1e-13});
        solver.set_problem(problem);
        Form us = V->zeros();
        ASSERT_TRUE(solver.solve(us).converged);
        Form r = V->zeros();
        RG->apply({&us, gdata.get()}, r);
        EXPECT_LT(r.norm_max(), 1e-9 * std::max<Real>(1, b.norm_max()));
        // At an iterate with the essential values g: the solver's residual (F(x) - b free, x - g = 0 on the
        // constrained cells).
        Form xi = test::random_form(V);
        set_essential_values(*V, xi);
        RG->apply({&xi, gdata.get()}, r);
        Form fr = (*F)(xi);
        fr.axpy(-1, b);
        const OpPtr P = boundary_projection(V, {BoundaryRegion::all()});
        const Form want = (*P)(fr);
        EXPECT_LT(test::diff_max(r, want), 1e-11 * std::max<Real>(1, want.norm_max()));
        // Off the constraint: x - g on the constrained cells.
        Form xo = test::random_form(V);
        RG->apply({&xo, gdata.get()}, r);
        Form xg = xo.copy();
        xg.axpy(-1, *gdata);
        Form rc = r.copy();
        rc.axpy(-1, (*P)(r));
        Form xc = xg.copy();
        xc.axpy(-1, (*P)(xg));
        EXPECT_LT(test::diff_max(rc, xc), 1e-12 * std::max<Real>(1, xc.norm_max()));
        // Adjoint in g: dot test against the tangent.
        const Form vg = test::random_form(V), w = test::random_form(V);
        MultiForm X(RG->domains()), Vd(RG->domains()), Y(RG->ranges());
        X[0] = xo.copy();
        X[1] = gdata->copy();
        Vd[1] = vg.copy();
        RG->apply_jacobian(X, Vd, Y);
        Form zu = V->zeros(), zg = V->zeros();
        RG->apply_jacobian_transpose({&xo, gdata.get()}, {&w}, {&zu, &zg});
        EXPECT_NEAR(PetscRealPart(test::dot(Y[0], w)), PetscRealPart(test::dot(vg, zg)),
                    tol_of({Y[0].norm_max() * w.norm_max() * 100, vg.norm_max() * zg.norm_max() * 100}));
        EXPECT_GT(zg.norm_max(), 1e-6);
        // The refillable leaf: essential_data() holds the values of the conditions.
        Form want_g = V->zeros();
        set_essential_values(*V, want_g);
        EXPECT_EQ(test::diff_max(*gdata, want_g), 0);
        EXPECT_THROW((void)essential_data(hosted(M, 0, true)), TypeError);
    }
}


namespace {

// y(x, g), with g the natural data of x (with_boundary_values()): the
// sweeps and the tangent and adjoint graphs in (x, g) agree, the duality of
// tangents and covectors holds with the data parts (of the output too), and
// a Taylor test in g (exact where y is linear in g).
void check_data_leaf(const Expr& y, const Expr& x, const Expr& g, const SpacePtr& R, bool linear)
{
    const SpacePtr V = x.space(), B = g.space();
    const auto G = ComposedOperator::create(y, {x, g}, "G");
    const Form px = test::random_form(V), pg = test::random_form(B);
    const Form vx = random_with_data(V, 0.2, true, false), vg = test::random_form(B);
    Form w = test::random_form(R);
    give_natural_data(w, 0.7);
    MultiForm X(G->domains()), Vd(G->domains()), Y(G->ranges()), Z(G->domains());
    X[0] = px.copy();
    X[1] = pg.copy();
    Vd[0] = vx.copy();
    Vd[1] = vg.copy();
    G->apply_jacobian(X, Vd, Y);
    const Expr dx = Expr::argument(V, "dx"), dg = Expr::argument(B, "dg");
    const auto T = ComposedOperator::create(tangent(y, {{x, dx}, {g, dg}}), {x, g, dx, dg}, "tangent");
    Form yt = R->zeros();
    T->apply({&px, &pg, &vx, &vg}, yt);
    EXPECT_LT(full_norm(full_diff(yt, Y[0])), 1e-11 * std::max<Real>(1, full_norm(Y[0]))) << "tangent graph";
    G->apply_jacobian_transpose({&px, &pg}, {&w}, Z.pointers());
    const Expr we = Expr::argument(R, "w");
    const auto A = ComposedOperator::create(adjoint({y}, {we}, {x, g}), {x, g, we}, "adjoint");
    Form zx = V->zeros(), zg = B->zeros();
    A->apply({&px, &pg, &w}, {&zx, &zg});
    EXPECT_LT(full_norm(full_diff(zx, Z[0])), 1e-11 * std::max<Real>(1, full_norm(Z[0]))) << "adjoint graph (x)";
    EXPECT_LT(full_norm(full_diff(zg, Z[1])), 1e-11 * std::max<Real>(1, full_norm(Z[1]))) << "adjoint graph (g)";
    EXPECT_GT(Z[1].norm_max(), 1e-8) << "the output depends on g";
    const Scalar lhs = full_dot(Y[0], w);
    const Scalar rhs = full_dot(vx, Z[0]) + test::dot(vg, Z[1]);
    EXPECT_NEAR(PetscRealPart(lhs), PetscRealPart(rhs),
                tol_of({full_norm(Y[0]) * full_norm(w), full_norm(vx) * full_norm(Z[0]), vg.norm_max() * Z[1].norm_max()}) *
                    10)
        << "tangents and covectors";
    // Taylor in g.
    MultiForm Vg(G->domains()), Yg(G->ranges());
    Vg[1] = vg.copy();
    G->apply_jacobian(X, Vg, Yg);
    Form y0 = R->zeros();
    G->apply({&px, &pg}, y0);
    std::vector<Real> r;
    for (Real h : {1e-2, 1e-3}) {
        Form gh = pg.copy();
        gh.axpy(h, vg);
        Form yh = R->zeros();
        G->apply({&px, &gh}, yh);
        r.push_back(full_norm(full_diff(full_diff(yh, y0), [&] {
            Form t = Yg[0].copy();
            t.scale(h);
            t.scale_data(h);
            return t;
        }())));
    }
    if (linear)
        EXPECT_LT(r[0], 1e-11 * std::max<Real>(1, full_norm(y0))) << "Taylor";
    else
        EXPECT_GT(r[0] / std::max<Real>(r[1], 1e-300), 50) << "Taylor " << r[0] << " " << r[1];
}

} // namespace

TEST(DataParts, StarsWithWallColumnsTakeBoundaryData)
{
    // The sparse MGD star from dual forms reads their natural data through
    // its wall columns; the cross-paired MGD star with the metric on the
    // dual side reads them through its Mass star.
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    for (const auto& m : mappings) {
        const PetscInt N = size > 1 ? 10 : 6;
        const auto M = test::make_box_manifold(2, {N, N, N}, {1, 1, 1}, {false, false, false}, m, 5);
        for (int k = 0; k < 2; ++k)
            for (auto variant : {GalerkinVariant::Mass, GalerkinVariant::CrossPaired}) {
                const auto V = hosted(M, k, false);
                HodgeOptions h = HodgeOptions::mgd(4, variant);
                for (int ks = 0; ks <= 2; ++ks) h.sparse_from[static_cast<std::size_t>(ks)] = Complex::Dual;
                const auto S = HodgeStar::create(V, h);
                ASSERT_TRUE(S->reads_boundary_data());
                SCOPED_TRACE(S->name() + " " + test::mapping_name(m));
                const Expr x = Expr::argument(V, "x"), g = Expr::argument(V->boundary_space(), "g");
                check_data_leaf((*S)(with_boundary_values(x, g)), x, g, S->range(), true);
            }
    }
}

TEST(DataParts, CollocationStarWritesDataThatDReads)
{
    // The forward cross-paired collocation star writes the natural data of
    // its result, which d reads: the derivative and the adjoint of d S pass
    // the data between the two.
    for (const auto& m : mappings) {
        const auto M = test::make_box_manifold(2, {12, 12, 12}, {1, 1, 1}, {false, false, false}, m, 3);
        for (int k = 1; k <= 2; ++k) { // d of the dual (2 - k)-forms
            const auto V = hosted(M, k, true);
            const auto S = HodgeStar::create(V, HodgeOptions::collocation(4, CollocationVariant::CrossPaired));
            ASSERT_TRUE(S->writes_boundary_data());
            const auto d = ExteriorDerivative::create(S->range());
            SCOPED_TRACE(S->name() + " " + test::mapping_name(m));
            const Expr x = Expr::argument(V, "x");
            const Expr y = (*d)((*S)(x));
            const auto G = ComposedOperator::create(y, {x}, "d S");
            const Form px = test::random_form(V), v = test::random_form(V), w = test::random_form(d->range());
            Form jv = d->range()->zeros(), z = V->zeros();
            G->apply_jacobian(px, v, jv);
            const Form want = (*d)((*S)(v));
            EXPECT_LT(test::diff_max(jv, want), 1e-11 * std::max<Real>(1, want.norm_max()));
            G->apply_jacobian_transpose(px, w, z);
            EXPECT_NEAR(PetscRealPart(test::dot(jv, w)), PetscRealPart(test::dot(v, z)),
                        tol_of({jv.norm_max() * w.norm_max(), v.norm_max() * z.norm_max()}) * 100);
            const Expr we = Expr::argument(d->range(), "w");
            const auto A = ComposedOperator::create(adjoint(y, we, {x}), {x, we}, "adjoint");
            Form za = V->zeros();
            A->apply({&px, &w}, za);
            EXPECT_LT(test::diff_max(za, z), 1e-11 * std::max<Real>(1, z.norm_max()));
        }
    }
}

TEST(DataParts, CupsTakeAndWriteBoundaryData)
{
    // Straight cups of dual-hosted forms and adjoint cups (the twisted form
    // dual-hosted): the natural data of an argument as a leaf, the result's
    // natural data (with corner cells derived from the faces) in the output.
    for (const auto& gr : {grids[1], grids[2], grids[3]}) {
        {
            const auto M = manifold(gr, GridMapping::twisted_on_primal());
            for (int k = 0; k < gr.n; ++k)
                for (int l = 0; k + l < gr.n; ++l) {
                    const auto Va = M->space(k, Orientation::Straight), Vb = M->space(l, Orientation::Straight);
                    const auto W = Wedge::create(Va, Vb, CupProduct::create(CupProduct::Variant::Symmetrized));
                    SCOPED_TRACE("cup " + std::to_string(k) + "," + std::to_string(l) + " " + gr.label);
                    const Form bf = random_with_data(Vb, 0.5, true, false);
                    const Expr a = Expr::argument(Va, "a"), g = Expr::argument(Va->boundary_space(), "g");
                    check_data_leaf((*W)(with_boundary_values(a, g), Expr::parameter(bf, "b")), a, g, W->range(), true);
                }
        }
        {
            const auto M = manifold(gr, GridMapping::straight_on_primal());
            for (int k = 0; k < gr.n; ++k)
                for (int l = 0; k + l < gr.n; ++l) {
                    const auto Vb = M->space(k, Orientation::Straight), Vc = M->space(l, Orientation::Twisted);
                    const auto W = Wedge::create(Vb, Vc, AdjointCup::create());
                    SCOPED_TRACE("adjoint cup " + std::to_string(k) + "," + std::to_string(l) + " " + gr.label);
                    const Form bf = test::random_form(Vb);
                    const Expr c = Expr::argument(Vc, "c"), g = Expr::argument(Vc->boundary_space(), "g");
                    check_data_leaf((*W)(Expr::parameter(bf, "b"), with_boundary_values(c, g)), c, g, W->range(), true);
                }
        }
    }
}

TEST(DataParts, TriskOperatorsTakeBoundaryData)
{
    // Q reads the boundary data of q at walls (QWallRule::BoundaryData) and,
    // with open faces, the slot fluxes in the natural data of F with the
    // boundary data of q as coefficients; W reads the slot fluxes.
    const auto M = test::make_manifold(2, 12, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto T0 = M->space(0, Orientation::Twisted), T1 = M->space(1, Orientation::Twisted);
    const auto S1 = M->space(1, Orientation::Straight);
    const Form vel = test::random_form(S1);
    for (QEdgeReconstruction e : {QEdgeReconstruction::Centered, QEdgeReconstruction::Apvm})
        for (bool open : {false, true}) {
            TriskQOptions o;
            o.edge = e;
            o.velocity = &vel;
            if (open) o.open = {BoundaryRegion::all()};
            const auto Q = TriskQ::create(T1, o);
            SCOPED_TRACE(std::string(e == QEdgeReconstruction::Apvm ? "apvm" : "centered") + (open ? " open" : ""));
            const Form Ff = random_with_data(T1, 0.3, true, false), qf = random_with_data(T0, 0.6, true, false);
            const Expr q = Expr::argument(T0, "q"), gq = Expr::argument(T0->boundary_space(), "gq");
            check_data_leaf((*Q)(with_boundary_values(q, gq), Expr::parameter(Ff, "F")), q, gq, Q->range(), true);
            if (open) {
                const Expr F = Expr::argument(T1, "F"), gF = Expr::argument(T1->boundary_space(), "gF");
                check_data_leaf((*Q)(Expr::parameter(qf, "q"), with_boundary_values(F, gF)), F, gF, Q->range(), true);
                const auto W = TriskW::create(T1, TriskWeights::Combinatorial, o.open);
                check_data_leaf((*W)(with_boundary_values(F, gF)), F, gF, W->range(), true);
            }
        }
}
