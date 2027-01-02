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
#include "recon_spec.hpp"

#include "declib/operators/boundary_nodes.hpp"
#include "declib/operators/derived.hpp"
#include "declib/operators/essential.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/interior_product.hpp"
#include "declib/operators/skew.hpp"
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

TEST(DataParts, BoundaryValuesReadTheDataBack)
{
    // boundary_values(x) is Form::boundary_values() as a node: the inverse of with_boundary_values() on
    // dual-hosted forms, the trace on primal-hosted ones; linear in x and its data, with the transpose in the
    // data part (faces only, a merged boundary cell counted once per face it touches).
    for (const auto& m : mappings)
        for (const auto& gr : grids)
            for (int k = 0; k < gr.n; ++k) {
                const auto M = manifold(gr, m);
                for (bool primal : {false, true}) {
                    const auto V = hosted(M, k, primal);
                    const auto B = V->boundary_space();
                    SCOPED_TRACE(name_of(V, gr) + " " + test::mapping_name(m) + (primal ? " primal" : " dual"));
                    const Expr x = Expr::argument(V, "x"), g = Expr::argument(B, "g"), we = Expr::argument(B, "w");
                    const auto L = ComposedOperator::create(boundary_values(x), {x}, "boundary values");
                    EXPECT_EQ(L->structure(), Structure::Linear);
                    const Form v = random_with_data(V, 0.4, !primal, false);
                    const Form w = test::random_form(B);
                    Form y = B->zeros(), z = V->zeros();
                    L->apply(v, y);
                    EXPECT_EQ(test::diff_max(y, v.boundary_values()), 0);
                    EXPECT_GT(y.norm_max(), 1e-6);
                    L->apply_jacobian_transpose(v, w, z);
                    EXPECT_NEAR(PetscRealPart(test::dot(y, w)), PetscRealPart(full_dot(v, z)),
                                tol_of({y.norm_max() * w.norm_max(), full_norm(v) * full_norm(z)}));
                    const auto A = ComposedOperator::create(adjoint({boundary_values(x)}, {we}, {x}), {x, we}, "adjoint");
                    Form za = V->zeros();
                    A->apply({&v, &w}, {&za});
                    EXPECT_LT(full_norm(full_diff(za, z)), 1e-13 * full_norm(z));
                    if (primal) continue;
                    EXPECT_EQ(z.norm_max(), 0) << "the owned values do not enter";
                    // The inverse of with_boundary_values(), and its adjoint in g is w itself.
                    const Expr back = boundary_values(with_boundary_values(x, g));
                    const auto G = ComposedOperator::create(back, {x, g}, "data and back");
                    const Form pg = test::random_form(B);
                    G->apply({&v, &pg}, y);
                    EXPECT_LT(test::diff_max(y, pg), 1e-14);
                    const auto GA = ComposedOperator::create(adjoint({back}, {we}, {x, g}), {x, g, we}, "adjoint of both");
                    Form zg = B->zeros();
                    GA->apply({&v, &pg, &w}, {&z, &zg});
                    EXPECT_LT(test::diff_max(zg, w), 1e-14);
                    EXPECT_LT(full_norm(z), 1e-14);
                }
            }
    const auto M = manifold(grids[0], GridMapping::straight_on_primal());
    const auto V = hosted(M, 0, false);
    EXPECT_THROW((void)boundary_values(Expr::argument(V->boundary_space(), "g")), TypeError);
    EXPECT_THROW((void)boundary_values(Expr::argument(hosted(M, grids[0].n, false), "top")), TypeError);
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

namespace {

// An interior product that keeps to itself that its derivatives carry exterior values: a node that reads data and has
// no derivative in them.
class WithoutDataDerivatives final : public BilinearOperator {
public:
    explicit WithoutDataDerivatives(std::shared_ptr<const InteriorProduct> ip) : ip_(std::move(ip)) {}
    const SpacePtr& left() const noexcept override { return ip_->left(); }
    const SpacePtr& right() const noexcept override { return ip_->right(); }
    const SpacePtr& range() const noexcept override { return ip_->range(); }
    void apply(const Form& X, const Form& a, Form& y) const override { ip_->apply(X, a, y); }
    bool is_linear_in_left() const noexcept override { return false; }
    bool is_linear_in_right() const noexcept override { return false; }
    bool has_exact_jacobian_right() const noexcept override { return ip_->has_exact_jacobian_right(); }
    OpPtr exact_jacobian_right(const Form& X, const Form& a) const override { return ip_->exact_jacobian_right(X, a); }
    bool has_approximate_jacobian_right() const noexcept override { return true; }
    OpPtr approximate_jacobian_right(const Form& X, const Form& a) const override
    {
        return ip_->approximate_jacobian_right(X, a);
    }
    bool reads_data(int s) const noexcept override { return ip_->reads_data(s); }
    std::string name() const override { return "wrapped " + ip_->name(); }

private:
    std::shared_ptr<const InteriorProduct> ip_;
};

} // namespace

TEST(DataParts, ReadersWithoutDataDerivativesAreRefused)
{
    // An operator that reads the exterior values of its form and has no derivative in them: the exact derivative in e is refused, naming the node; the approximate one freezes the data.
    const auto M = test::make_manifold(2, 8, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4);
    const auto XS = M->space(1, Orientation::Twisted), V = M->space(2, Orientation::Twisted);
    ExtrusionScheme::Options o;
    test::apply_recon_spec("weno:5:jiang_shu:eps=1e-6", o);
    const auto ip = std::make_shared<const WithoutDataDerivatives>(
        InteriorProduct::create(XS, V, ExtrusionScheme::create(o)));
    ASSERT_FALSE(ip->has_data_derivative(1));
    const Form Xf = test::random_form(XS);
    const Expr X = Expr::parameter(Xf, "X");
    const Expr a = Expr::argument(V, "a"), e = Expr::argument(V, "e");
    const Expr y = (*ip)(X, with_exterior_values(a, e));
    const Expr w = Expr::argument(ip->range(), "w");
    try {
        (void)adjoint(y, w, {e});
        ADD_FAILURE() << "no TypeError";
    } catch (const TypeError& err) {
        EXPECT_NE(std::string(err.what()).find(ip->name()), std::string::npos) << err.what();
    }
    EXPECT_THROW((void)tangent(y, {{e, Expr::argument(V, "de")}}), TypeError);
    EXPECT_THROW((void)tangent(y, {{e, Expr::argument(V, "de")}}, Linearization::Piecewise), TypeError);
    const auto G = ComposedOperator::create(y, {a, e}, "ip with e");
    MultiForm P(G->domains());
    P[0] = test::random_form(V);
    P[1] = test::random_form(V);
    give_exterior_values(P[1], 0.4);
    EXPECT_THROW((void)G->jacobian(P, Linearization::Exact), TypeError);
    // Approximate: no derivative in e.
    const auto J = G->jacobian(P, Linearization::Approximate);
    MultiForm Vd(G->domains()), Y(G->ranges());
    Vd[1] = V->zeros();
    give_exterior_values(Vd[1], 0.9);
    J->apply(Vd, Y);
    EXPECT_EQ(Y[0].norm_max(), 0);
    const auto Aa = ComposedOperator::create(adjoint(y, w, {a, e}, Linearization::Approximate), {a, e, w});
    Form za = V->zeros(), ze = V->zeros();
    const Form wf = test::random_form(ip->range());
    Aa->apply({&P[0], &P[1], &wf}, {&za, &ze});
    EXPECT_EQ(PetscRealPart(ze.data_dot(ze)), 0);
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

// Exterior values (inflow data) in the transport kernels: the interior product on pencil stencils, the cut cells
// of the Lie derivative of densities, the frozen extrusion node, the SAT forcing and the strong inflow condition
// of SkewLieDerivative take them as differentiable inputs.
namespace {

std::shared_ptr<const ExtrusionScheme> extrusion(const std::string& spec)
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    return ExtrusionScheme::create(o);
}

std::shared_ptr<const DiscreteManifold> open_grid(int n, const GridMapping& m)
{
    return test::make_manifold(n, n == 1 ? 16 : 8, false, m, 1, PETSC_COMM_WORLD, 4);
}

// A smooth positive field.
void smooth(std::span<const Real> x, std::span<Scalar> v, Real p)
{
    Real s = 1;
    for (std::size_t q = 0; q < x.size(); ++q) s += 0.3 * std::sin(2 * test::pi * (x[q] + 0.13 * q + p));
    for (auto& c : v) c = s;
}

// Smooth positive values plus small noise, with smooth positive exterior values: the upwind sides (fluxes) and
// the active branches do not change under small steps.
Form positive(const SpacePtr& V, Real p, bool exterior = true)
{
    Form a = test::from_components(V, [p](std::span<const Real> x, std::span<Scalar> v) { smooth(x, v, p); });
    Form r = test::random_form(V);
    a.axpy(0.02, r);
    if (exterior)
        a.set_exterior_values([p](std::span<const Real> x, std::span<Scalar> v) { smooth(x, v, p + 0.3); },
                              test::components_kind(*V));
    return a;
}

// Random owned values and random-phase exterior values (a direction or a covector with data).
Form with_exterior(const SpacePtr& V, Real p)
{
    Form v = test::random_form(V);
    give_exterior_values(v, p);
    return v;
}

// y of the leaves at the point p along the directions v: the tangent and adjoint graphs (kind) are dual with the
// data parts, the output depends on the data of the leaves (unless !reads_data), and the Taylor remainders of
// y along v from the step h0 on fall as h^2 (at round-off where y is linear; h0 small where v crosses kinks).
// Returns the squared data part of the covectors.
Real check_leaves(const Expr& y, const std::vector<Expr>& leaves, const std::vector<const Form*>& p,
                  const std::vector<const Form*>& v, Linearization kind, bool linear, bool reads_data = true,
                  Real h0 = 1e-3)
{
    const SpacePtr R = y.space();
    std::vector<std::pair<Expr, Expr>> dirs;
    std::vector<Expr> targs = leaves;
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        const Expr d = Expr::argument(leaves[i].space(), "d" + std::to_string(i));
        dirs.emplace_back(leaves[i], d);
        targs.push_back(d);
    }
    const auto T = ComposedOperator::create(tangent(y, dirs, kind), targs, "tangent");
    std::vector<const Form*> tin = p;
    tin.insert(tin.end(), v.begin(), v.end());
    Form yt = R->zeros();
    T->apply(tin, yt);
    const Expr we = Expr::argument(R, "w");
    std::vector<Expr> aargs = leaves;
    aargs.push_back(we);
    const auto A = ComposedOperator::create(adjoint(y, we, leaves, kind), aargs, "adjoint");
    Form w = test::random_form(R);
    give_exterior_values(w, 0.61);
    std::vector<const Form*> ain = p;
    ain.push_back(&w);
    std::vector<Form> z;
    for (const Expr& l : leaves) z.push_back(l.space()->zeros());
    std::vector<Form*> zp;
    for (Form& f : z) zp.push_back(&f);
    A->apply(ain, zp);
    Scalar rhs = 0;
    std::vector<Real> sizes = {full_norm(yt) * full_norm(w)};
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        rhs += full_dot(*v[i], z[i]);
        sizes.push_back(full_norm(*v[i]) * full_norm(z[i]));
    }
    EXPECT_NEAR(PetscRealPart(full_dot(yt, w)), PetscRealPart(rhs), 10 * tol_of(sizes)) << "tangents and covectors";
    Real data = 0;
    for (const Form& f : z) data += PetscRealPart(f.data_dot(f));
    if (reads_data) EXPECT_GT(data, 1e-16) << "the output depends on the data";
    // Taylor along v.
    const auto G = ComposedOperator::create(y, leaves, "G");
    Form y0 = R->zeros();
    G->apply(p, y0);
    const Real scale = std::max<Real>(1, full_norm(y0));
    std::vector<Real> r;
    for (Real h : {h0, h0 / 10}) {
        std::vector<Form> ph;
        for (std::size_t i = 0; i < p.size(); ++i) {
            ph.push_back(p[i]->copy());
            ph.back().axpy(h, *v[i]);
            ph.back().add_data(h, *v[i]);
        }
        std::vector<const Form*> pp;
        for (const Form& f : ph) pp.push_back(&f);
        Form yh = R->zeros();
        G->apply(pp, yh);
        Form t = yt.copy();
        t.scale(h);
        t.scale_data(h);
        r.push_back(full_norm(full_diff(full_diff(yh, y0), t)));
    }
    if (linear)
        EXPECT_LT(r[0], 1e-11 * scale) << "Taylor (linear)";
    else
        EXPECT_TRUE(r[1] < 1e-11 * scale || r[0] / r[1] > 30) << "Taylor " << r[0] << " " << r[1];
    return data;
}

const std::pair<GridMapping, const char*> open_mappings[] = {{GridMapping::straight_on_primal(), "straight_on_primal"},
                                                             {GridMapping::twisted_on_primal(), "twisted_on_primal"}};

} // namespace

TEST(DataParts, InteriorProductTakesInflowData)
{
    // i_X alpha with alpha's exterior values a leaf (with_exterior_values()), on pencil stencils: the
    // reconstruction reads them in its weights and densities, on cut dual cells too.
    for (int n = 1; n <= 2; ++n)
        for (const auto& [mapping, mname] : open_mappings)
            for (const char* spec : {"upwind", "centered", "weno:5:jiang_shu:eps=1e-6", "weno:3:jiang_shu:eps=1e-6"}) {
                const auto M = open_grid(n, mapping);
                const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
                SCOPED_TRACE(std::to_string(n) + "D " + mname + " " + spec);
                const auto ip = InteriorProduct::create(XS, V, extrusion(spec));
                ASSERT_TRUE(ip->has_data_derivative(1));
                const Form X = positive(XS, 0.1);
                const Expr x = Expr::argument(V, "x"), e = Expr::argument(V, "e");
                const Expr y = (*ip)(Expr::parameter(X, "X"), with_exterior_values(x, e));
                const Form px = positive(V, 0.4, false), pe = positive(V, 0.7);
                const Form vx = test::random_form(V), ve = with_exterior(V, 0.2);
                const bool linear = std::string(spec) == "upwind" || std::string(spec) == "centered";
                check_leaves(y, {x, e}, {&px, &pe}, {&vx, &ve}, Linearization::Exact, linear);
            }
}

TEST(DataParts, InteriorProductTakesTheVelocityOutside)
{
    // i_X alpha in X, with the data of X (the velocity at walls, its natural data, and beside the walls, its
    // exterior values) in the point and the directions: the velocity samples at wall faces and beside the
    // walls read them, and the derivative in X (the active branch of the upwind sides) carries them.
    for (int n = 1; n <= 2; ++n) {
        Real data = 0;
        for (const auto& [mapping, mname] : open_mappings)
            for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                for (const char* spec : {"centered", "upwind", "weno:5:jiang_shu:eps=1e-6"}) {
                    const auto M = open_grid(n, mapping);
                    const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, o);
                    SCOPED_TRACE(std::to_string(n) + "D " + mname + " " + name_of(V, grids[n == 1 ? 0 : 1]) + " " + spec);
                    const auto ip = InteriorProduct::create(XS, V, extrusion(spec));
                    const Form alpha = positive(V, 0.4);
                    const Expr x = Expr::argument(XS, "X");
                    const Expr y = (*ip)(x, Expr::parameter(alpha, "alpha"));
                    Form px = positive(XS, 0.1), vx = with_exterior(XS, 0.3);
                    give_natural_data(px, 0.7);
                    give_natural_data(vx, 0.25);
                    data += check_leaves(y, {x}, {&px}, {&vx}, Linearization::Piecewise,
                                         std::string(spec) == "centered", false);
                }
        EXPECT_GT(data, 1e-16) << n << "D: the output depends on the data of X";
    }
}

TEST(DataParts, LieDerivativeTakesInflowData)
{
    // L_X alpha of a density (a twisted n-form): hosted on the dual complex its cut cells take the inflow pieces
    // of the boundary fluxes from the inflow data, a linear part the Jacobian adds.
    for (int n = 1; n <= 2; ++n)
        for (const auto& [mapping, mname] : open_mappings)
            for (const char* spec : {"upwind", "weno:5:jiang_shu:eps=1e-6"}) {
                const auto M = open_grid(n, mapping);
                const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
                SCOPED_TRACE(std::to_string(n) + "D " + mname + " " + spec);
                const Form X = positive(XS, 0.1, false);
                const auto L = LieDerivative::create(X, V, extrusion(spec));
                ASSERT_TRUE(L->has_data_derivative());
                const Expr x = Expr::argument(V, "x"), e = Expr::argument(V, "e");
                const Expr y = (*L)(with_exterior_values(x, e));
                const Form px = positive(V, 0.4, false), pe = positive(V, 0.7);
                const Form vx = test::random_form(V), ve = with_exterior(V, 0.2);
                check_leaves(y, {x, e}, {&px, &pe}, {&vx, &ve}, Linearization::Exact, std::string(spec) == "upwind");
            }
}

TEST(DataParts, FrozenExtrusionNodeTakesData)
{
    // E(s, omega; w, beta): the exterior values of s and omega set the sides, stencils and weights, those of w
    // and beta are data there; every input with its data a leaf, for the value and the two transposes.
    for (int n = 1; n <= 2; ++n)
        for (const auto& [mapping, mname] : open_mappings)
            for (FrozenExtrusionPart part : {FrozenExtrusionPart::Value, FrozenExtrusionPart::TransposeInVelocity,
                                             FrozenExtrusionPart::TransposeInForm}) {
                const auto M = open_grid(n, mapping);
                const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
                SCOPED_TRACE(std::to_string(n) + "D " + mname + " part " + std::to_string(static_cast<int>(part)));
                ExtrusionScheme::Options o;
                test::apply_recon_spec("weno:5:jiang_shu:eps=1e-6", o);
                o.upwind_switch = UpwindSwitch::Tanh;
                o.switch_width = 0.5;
                const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
                const NaryPtr E = ip->frozen_extrusion(part);
                std::vector<Expr> leaves, in;
                std::vector<Form> pts, dirs;
                for (int i = 0; i < 4; ++i) {
                    const SpacePtr S = E->input(i);
                    const Expr a = Expr::argument(S, "a" + std::to_string(i)), d = Expr::argument(S, "e" + std::to_string(i));
                    const bool data = S->same_type_as(*XS) || S->same_type_as(*V);
                    leaves.push_back(a);
                    pts.push_back(positive(S, 0.1 * i, false));
                    dirs.push_back(test::random_form(S));
                    if (!data) {
                        in.push_back(a);
                        continue;
                    }
                    leaves.push_back(d);
                    pts.push_back(positive(S, 0.1 * i + 0.05));
                    dirs.push_back(with_exterior(S, 0.2 * i));
                    in.push_back(with_exterior_values(a, d));
                }
                std::vector<const Form*> p, v;
                for (std::size_t i = 0; i < pts.size(); ++i) {
                    p.push_back(&pts[i]);
                    v.push_back(&dirs[i]);
                }
                // The last leaf is the data of beta (value), of beta (velocity transpose) or of w (form transpose).
                check_leaves((*E)(in), leaves, p, v, Linearization::Exact, false);
            }
}

TEST(DataParts, SkewInflowDataAreLinearInputs)
{
    // The SAT forcing and the strong inflow condition are linear in the inflow data on the cells in the
    // boundary planes.
    for (int n = 1; n <= 2; ++n)
        for (SkewInflow inflow : {SkewInflow::Sat, SkewInflow::Strong}) {
            SCOPED_TRACE(std::to_string(n) + "D " + (inflow == SkewInflow::Sat ? "SAT" : "strong"));
            const auto M = open_grid(n, GridMapping::straight_on_primal());
            const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(0, Orientation::Straight);
            const Form X = positive(XS, 0.1, false);
            const auto L = SkewLieDerivative::create(X, V, ExtrusionScheme::centered(), inflow);
            const Expr x = Expr::argument(V, "x"), e = Expr::argument(V, "e");
            const Expr a = with_exterior_values(x, e);
            const Expr y = inflow == SkewInflow::Sat ? (*L)(a) : (*L)(impose_inflow(L, a));
            const Form px = positive(V, 0.4, false), pe = positive(V, 0.7);
            const Form vx = test::random_form(V), ve = with_exterior(V, 0.2);
            check_leaves(y, {x, e}, {&px, &pe}, {&vx, &ve}, Linearization::Exact, true);
            if (inflow == SkewInflow::Strong)
                check_leaves(impose_inflow(L, a), {x, e}, {&px, &pe}, {&vx, &ve}, Linearization::Exact, true);
        }
}

TEST(DataParts, SecondDerivativesInInflowData)
{
    // The Hessian of i_X alpha in the inflow data (the weights read them): the tangent of the adjoint graph
    // in e is the derivative of the adjoint (a second-order Taylor test with the data parts).
    for (int n = 1; n <= 2; ++n)
        for (const auto& [mapping, mname] : open_mappings) {
            const auto M = open_grid(n, mapping);
            const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
            SCOPED_TRACE(std::to_string(n) + "D " + mname);
            const auto ip = InteriorProduct::create(XS, V, extrusion("weno:5:jiang_shu:eps=1e-6"));
            const Form X = positive(XS, 0.1);
            const Expr x = Expr::argument(V, "x"), e = Expr::argument(V, "e"), w = Expr::argument(ip->range(), "w");
            const Expr y = (*ip)(Expr::parameter(X, "X"), with_exterior_values(x, e));
            const Expr ze = adjoint(y, w, {x, e})[1];
            const Expr de = Expr::argument(V, "de");
            const auto Z = ComposedOperator::create(ze, {x, e, w}, "adjoint in e");
            const auto H = ComposedOperator::create(tangent(ze, {{e, de}}), {x, e, w, de}, "Hessian in e");
            const Form px = positive(V, 0.4, false), pe = positive(V, 0.7), ve = with_exterior(V, 0.2);
            const Form pw = test::random_form(ip->range());
            Form z0 = V->zeros(), hz = V->zeros();
            Z->apply({&px, &pe, &pw}, z0);
            H->apply({&px, &pe, &pw, &ve}, hz);
            EXPECT_GT(PetscRealPart(hz.data_dot(hz)), 1e-16) << "the weights read the data";
            std::vector<Real> r;
            for (Real h : {1e-3, 1e-4}) {
                Form eh = pe.copy();
                eh.add_data(h, ve);
                Form zh = V->zeros();
                Z->apply({&px, &eh, &pw}, zh);
                Form t = hz.copy();
                t.scale(h);
                t.scale_data(h);
                r.push_back(full_norm(full_diff(full_diff(zh, z0), t)));
            }
            EXPECT_TRUE(r[1] < 1e-11 * std::max<Real>(1, full_norm(z0)) || r[0] / r[1] > 30)
                << "Taylor " << r[0] << " " << r[1];
        }
}

TEST(DataParts, LimitedAndReferencedTransportTakesInflowData)
{
    // A reference state (deviations of the inflow data from those of the reference), a mixing ratio (divided by
    // the carrier's data) and a face bound (the clip reads the data) on pencils: the active branch's derivative in
    // the inflow data. The reference and the carrier are held fixed.
    for (int n = 1; n <= 2; ++n)
        for (const auto& [mapping, mname] : open_mappings) {
            const auto M = open_grid(n, mapping);
            const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
            const Form X = positive(XS, 0.1), ref = positive(V, 0.2), rho = positive(V, 0.3);
            ExtrusionScheme::Options o;
            test::apply_recon_spec("weno:5:jiang_shu:eps=1e-6", o);
            ExtrusionScheme::Options ob = o;
            ob.bound = FaceBound::Positive;
            std::vector<std::shared_ptr<const InteriorProduct>> ips = {
                InteriorProduct::create(XS, V, ExtrusionScheme::create(o), ReferenceState{&ref}),
                InteriorProduct::create(XS, V, ExtrusionScheme::create(ob)),
                InteriorProduct::create(XS, V, ExtrusionScheme::create(o), MixingRatio{&rho})};
            // On cut cells local bounds clip every face that reads the data in 1D, so take bounds that no ratio reaches.
            if (V->cells().complex == Complex::Dual) {
                ExtrusionScheme::Options wide = o;
                wide.ratio_bounds = RatioBounds::Global;
                ips.back() = InteriorProduct::create(XS, V, ExtrusionScheme::create(wide), MixingRatio{&rho, -100, 100});
            }
            for (const auto& ip : ips) {
                SCOPED_TRACE(std::to_string(n) + "D " + mname + " " + ip->name());
                ASSERT_TRUE(ip->has_data_derivative(1));
                const Expr x = Expr::argument(V, "x"), e = Expr::argument(V, "e");
                const Expr y = (*ip)(Expr::parameter(X, "X"), with_exterior_values(x, e));
                const Form px = positive(V, 0.4, false), pe = positive(V, 0.7);
                const Form vx = test::random_form(V), ve = with_exterior(V, 0.2);
                // (The weights vary within steps of 1e-4: eps is 1e-6.)
                check_leaves(y, {x, e}, {&px, &pe}, {&vx, &ve}, Linearization::Piecewise, false, true, 1e-5);
            }
        }
}

TEST(DataParts, LieDerivativeOfOtherFormsTakesInflowData)
{
    // L_X of 0-forms and 1-forms: on cut dual cells d alpha and its exterior values read the trace of alpha on the
    // boundary, from the inflow data on inflow pieces and in the outer parts, from inside on outflow pieces.
    for (int n = 1; n <= 3; ++n)
        for (const auto& [mapping, mname] : open_mappings)
            for (int k = 0; k <= std::min(n - 1, 1); ++k)
                for (const char* spec : {"upwind", "weno:5:jiang_shu:eps=1e-6"}) {
                    if (n == 3 && std::string(spec) != "upwind") continue;
                    const auto M = open_grid(n, mapping);
                    const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(k, Orientation::Straight);
                    SCOPED_TRACE(std::to_string(n) + "D " + mname + " degree " + std::to_string(k) + " " + spec);
                    const Form X = positive(XS, 0.1, false);
                    const auto L = LieDerivative::create(X, V, extrusion(spec));
                    ASSERT_TRUE(L->has_data_derivative());
                    const Expr x = Expr::argument(V, "x"), e = Expr::argument(V, "e");
                    const Expr y = (*L)(with_exterior_values(x, e));
                    const Form px = positive(V, 0.4, false), pe = positive(V, 0.7);
                    const Form vx = test::random_form(V), ve = with_exterior(V, 0.2);
                    check_leaves(y, {x, e}, {&px, &pe}, {&vx, &ve}, Linearization::Exact, std::string(spec) == "upwind");
                }
}

TEST(DataParts, BoundedZeroFormsTakeInflowData)
{
    // L_X f = i_X df with a face bound: the bounds and the reconstruction read the inflow data of f, and so do the
    // first derivatives and their transposes, and the Hessian in the data (the tangent of the adjoint graph).
    for (int n = 1; n <= 2; ++n)
        for (const auto& [mapping, mname] : open_mappings)
            for (FaceBound bound : {FaceBound::Positive, FaceBound::Monotone, FaceBound::SmoothExtrema}) {
                const auto M = open_grid(n, mapping);
                const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(0, Orientation::Straight);
                ExtrusionScheme::Options o;
                test::apply_recon_spec("weno:5:jiang_shu:eps=1e-2", o);
                o.bound = bound;
                o.bound_kappa = 1.2;
                o.velocity_order = 4;
                o.ratio_relaxation = 0.3;
                SCOPED_TRACE(std::to_string(n) + "D " + mname + " " + ExtrusionScheme::create(o)->name());
                const Form X = positive(XS, 0.1, false);
                const auto L = LieDerivative::create(X, V, ExtrusionScheme::create(o));
                ASSERT_TRUE(L->has_data_derivative());
                const Expr x = Expr::argument(V, "x"), e = Expr::argument(V, "e"), w = Expr::argument(V, "w");
                const Expr y = (*L)(with_exterior_values(x, e));
                const Form px = positive(V, 0.4, false), pe = positive(V, 0.7);
                const Form vx = test::random_form(V), ve = with_exterior(V, 0.2);
                check_leaves(y, {x, e}, {&px, &pe}, {&vx, &ve}, Linearization::Piecewise, false, true, 1e-5);
                const auto z = adjoint(y, w, {x, e}, Linearization::Piecewise);
                const Form pw = test::random_form(V), vw = test::random_form(V);
                for (const Expr& zi : z)
                    check_leaves(zi, {x, e, w}, {&px, &pe, &pw}, {&vx, &ve, &vw}, Linearization::Piecewise, false, false,
                                 1e-6);
            }
}

TEST(DataParts, BlocksTakeInflowData)
{
    // i_X alpha on block stencils next to walls, alone, with a mixing ratio and with a face bound, with the exterior
    // values of alpha a leaf: the blocks upstream of the walls read them, and so do the derivatives (of the active
    // branch) and their transposes.
    const auto M = open_grid(2, GridMapping::twisted_on_primal());
    const auto XS = M->space(1, Orientation::Twisted), V = M->space(2, Orientation::Twisted);
    const Form X = positive(XS, 0.1), rho = positive(V, 0.3);
    ExtrusionScheme::Options o;
    test::apply_recon_spec("weno:5:jiang_shu:eps=1e-2", o);
    o.stencil = ExtrusionStencil::Block;
    ExtrusionScheme::Options ob = o;
    ob.bound = FaceBound::Positive;
    const std::shared_ptr<const InteriorProduct> ips[] = {
        InteriorProduct::create(XS, V, ExtrusionScheme::create(o)),
        InteriorProduct::create(XS, V, ExtrusionScheme::create(o), MixingRatio{&rho}),
        InteriorProduct::create(XS, V, ExtrusionScheme::create(ob))};
    for (const auto& ip : ips) {
        SCOPED_TRACE(ip->name());
        EXPECT_TRUE(ip->has_data_derivative(0));
        EXPECT_TRUE(ip->has_data_derivative(1));
        const Expr x = Expr::argument(V, "x"), e = Expr::argument(V, "e");
        const Expr y = (*ip)(Expr::parameter(X, "X"), with_exterior_values(x, e));
        const Form px = positive(V, 0.4, false), pe = positive(V, 0.7);
        const Form vx = test::random_form(V), ve = with_exterior(V, 0.2);
        check_leaves(y, {x, e}, {&px, &pe}, {&vx, &ve}, Linearization::Piecewise, false, true, 1e-5);
    }
}
