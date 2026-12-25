// LieOptions::flux_limiter: the Lie derivative of a density with its flux limited inside a time step. The bounds up to the
// full upwind Courant number for every kind of scheme, in flows that compress, on mapped grids and with inflow; the graph
// written out; the derivatives in the form, the vector field and the time step; refusals.
#include <cmath>
#include <string>
#include <vector>

#include "mapped_common.hpp"
#include "operator_contract.hpp"

#include "declib/operators/checks.hpp"
#include "declib/operators/derived.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/flux_limiter.hpp"
#include "declib/operators/pointwise.hpp"

using namespace declib;

namespace {

namespace mp = test::mapped;
const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

Real minimum(const Form& f)
{
    PetscReal v = 0;
    VecMin(f.global_vec(), nullptr, &v);
    return v;
}

Real maximum(const Form& f)
{
    PetscReal v = 0;
    VecMax(f.global_vec(), nullptr, &v);
    return v;
}

Form minus(const Form& a, const Form& b)
{
    Form c = a.copy();
    c.axpy(-1, b);
    return c;
}

// c + s x, value by value.
Form shifted(const Form& x, Real c, Real s)
{
    Form y = x.space().zeros();
    y.fill(c);
    y.axpy(s, x);
    return y;
}

ExtrusionOptions scheme(Reconstruction r, int order = 2, ExtrusionStencil s = ExtrusionStencil::Pencil)
{
    ExtrusionOptions o;
    o.reconstruction = r;
    o.velocity_order = order;
    o.stencil = s;
    o.recon.epsilon_scale = EpsilonScale::Fixed;
    o.recon.fixed_epsilon = 1e-3;
    return o;
}

struct Problem {
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr V, W;
    Form volume, X, alpha; // densities between 0.55 and 1.45
    std::shared_ptr<const LimitedFlux> limiter;
    Form dt;
    Real step = 0;
};

// A random density and flux, which compresses unless `divergence` is false, with the step at which the most emptied cell
// loses the fraction `courant` of its volume.
Problem setup(const std::shared_ptr<const DiscreteManifold>& M, Real courant, bool divergence = true, const LimitedFluxOptions& o = {})
{
    const int n = M->dimension();
    const auto V = M->space(n, Orientation::Twisted), W = M->space(n - 1, Orientation::Twisted);
    Form volume = V->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, FieldKind::Components);
    Form X = test::random_form(W);
    if (!divergence) {
        if (n == 1) X.fill(0.7);
        else X = (*ExteriorDerivative::create(M->space(n - 2, Orientation::Twisted)))(test::random_form(M->space(n - 2, Orientation::Twisted)));
    }
    Form out = V->zeros();
    FluxLimiter::create(V)->outflow(X, out);
    const Real step = courant / maximum(valuewise::divide(out, volume));
    Form alpha = valuewise::multiply(shifted(test::random_form(V), 1, 0.45), volume);
    auto limiter = LimitedFlux::create(V, o);
    Form dt = limiter->steps()->form(std::vector<Scalar>{step});
    return {M, V, W, std::move(volume), std::move(X), std::move(alpha), std::move(limiter), std::move(dt), step};
}

LieOptions limited(const Problem& s, bool moving = true)
{
    LieOptions o;
    o.flux_limiter = s.limiter;
    o.time_step = &s.dt;
    o.moving_volume = moving;
    return o;
}

// How far the values alpha' / mu' of an Euler step leave the range of each cell and its face neighbours.
Real violation(const Problem& s, const LieDerivative& L)
{
    Form after = s.alpha.copy(), mu = s.volume.copy();
    after.axpy(-s.step, L(s.alpha));
    mu.axpy(-s.step, (*ExteriorDerivative::create(s.W))(s.X));
    const Form c = valuewise::divide(s.alpha, s.volume), ratio = valuewise::divide(after, mu);
    Form low = s.V->zeros(), high = s.V->zeros();
    NeighbourExtremum::create(s.V, Extremum::Minimum)->apply({&c}, low);
    NeighbourExtremum::create(s.V, Extremum::Maximum)->apply({&c}, high);
    return -std::min(minimum(minus(ratio, low)), minimum(minus(high, ratio)));
}

} // namespace

TEST(LieFluxLimiter, KeepsTheRangeForEverySchemeAtTheFullCourantNumber)
{
    // Pencil, block, directional and sector stencils, a centered flux and velocity order 6, whose product terms no
    // interval limiter takes: 0.95 of the full Courant number of a flow that compresses.
    using S = ExtrusionStencil;
    for (int n : {1, 2, 3})
        for (const GridMapping& m : mappings) {
            const Problem s = setup(test::make_manifold(n, n == 1 ? 24 : n == 2 ? 14 : 10, true, m, 1, PETSC_COMM_WORLD, 5), 0.95);
            std::vector<ExtrusionOptions> schemes{scheme(Reconstruction::WENO), scheme(Reconstruction::Centered),
                                                  scheme(Reconstruction::TENO, 6)};
            if (n > 1) schemes.push_back(scheme(Reconstruction::WENO, 2, S::Block));
            if (n == 2) schemes.push_back(scheme(Reconstruction::WENO3, 2, S::Sector));
            for (const ExtrusionOptions& o : schemes) {
                const auto e = ExtrusionScheme::create(o);
                SCOPED_TRACE(std::to_string(n) + "D " + test::mapping_name(m) + " " + e->name());
                EXPECT_GT(violation(s, *LieDerivative::create(s.X, s.V, e)), 1e-3);
                const auto L = LieDerivative::create(s.X, s.V, e, limited(s));
                // Round-off, over what is left of the volume of the most emptied cell (a twentieth).
                EXPECT_LT(violation(s, *L), 1e-12);
                EXPECT_NE(L->name().find("limited in dt"), std::string::npos);
            }
        }
}

namespace {

// The flux of a 2D problem with densities on primal cells, zero through the faces in walls.
Form through_two_cells(const Problem& s)
{
    auto one = std::make_shared<Form>(s.V->zeros());
    one->fill(1);
    const auto op = StencilOperator::create({s.W}, s.W, [](Stencil& t) {
        for (int b = 0; b < 2; ++b) {
            const unsigned face = 3u & ~(1u << b);
            std::array<int, 3> below{0, 0, 0};
            below[static_cast<std::size_t>(b)] = -1;
            t.assign(face, t.coefficient(0, 3u) * t.coefficient(0, 3u, below) * t.read(0, face));
        }
    }, "through-two-cells", {one});
    Form y = s.W->zeros();
    op->apply({&s.X}, y);
    return y;
}

} // namespace

TEST(LieFluxLimiter, MappedGridsAndWalls)
{
    // The walls of the terrain cut the cells of the first mapping.
    for (const auto& [walls, mapping] : {std::pair{false, mappings[1]}, std::pair{true, mappings[1]}, std::pair{true, mappings[0]}}) {
        SCOPED_TRACE(std::string(walls ? "terrain " : "periodic ") + test::mapping_name(mapping));
        const mp::Terrain hill{2};
        const mp::Perturbed box{.n = 2, .eps = 0.08, .L = {1, 1, 1}};
        const MapFunction map = walls ? hill.map() : box.map();
        const auto M = mp::polynomial_manifold(2, {true, !walls, true}, map, [](auto& o) { o.degree = 2; },
                                               std::array<PetscInt, 3>{12, 10, 0}, mapping, 4);
        Problem s = setup(M, 0.95);
        if (mapping == mappings[1]) s.X = through_two_cells(s); // no inflow without data, which would bring in the density 0
        const auto e = ExtrusionScheme::create(scheme(Reconstruction::WENO));
        EXPECT_GT(violation(s, *LieDerivative::create(s.X, s.V, e)), 1e-2);
        EXPECT_LT(violation(s, *LieDerivative::create(s.X, s.V, e, limited(s))), 1e-13);
    }
}

TEST(LieFluxLimiter, InflowEntersWithTheUpwindFlux)
{
    // A uniform flow through walls: a density of the inflow's value stays as it is, and another value enters without
    // leaving the range that spans both.
    for (int n : {1, 2}) {
        SCOPED_TRACE(n);
        const auto M = test::make_manifold(n, 16, false, mappings[1], 1, PETSC_COMM_WORLD, 4);
        Problem s = setup(M, 1);
        const auto flow = [](std::span<const Real>, std::span<Scalar> v) {
            for (Scalar& x : v) x = 0;
            v[0] = 1;
        };
        s.X = s.W->from_function(flow, FieldKind::NMinusOneForm);
        s.dt = s.limiter->steps()->form(std::vector<Scalar>{0.9 / 16});
        const auto L = LieDerivative::create(s.X, s.V, ExtrusionScheme::weno(5), limited(s));
        const auto value = [](Real c) { return [c](std::span<const Real>, std::span<Scalar> v) { v[0] = c; }; };
        Form a = s.volume.copy();
        a.set_exterior_values(value(1), FieldKind::Components);
        EXPECT_LT((*L)(a).norm_max(), 1e-13);
        a.set_exterior_values(value(2), FieldKind::Components);
        for (int k = 0; k < 6; ++k) {
            Form b = a.copy();
            b.set_exterior_values(value(2), FieldKind::Components);
            b.axpy(-0.9 / 16, (*L)(a));
            a = std::move(b);
        }
        const Form c = valuewise::divide(a, s.volume);
        EXPECT_GE(minimum(c), 1 - 1e-13);
        EXPECT_LE(maximum(c), 2 + 1e-13);
        EXPECT_GT(maximum(c), 1.9);
    }
}

TEST(LieFluxLimiter, SmoothDataKeepTheOrderOfTheScheme)
{
    // A resolved wave in a flow that varies and compresses, velocity order 6: with the bounds that keep smooth extrema
    // no factor is below 1, so the operator is the scheme, sixth-order product and all; the strict bounds clip it.
    for (int n : {1, 2})
        for (int N : {20, 40}) {
            const auto M = test::make_manifold(n, N, true, mappings[1], 1, PETSC_COMM_WORLD, 5);
            LimitedFluxOptions o;
            o.bounds = RatioBounds::SmoothExtrema;
            Problem s = setup(M, 0.4, true, o);
            s.X = s.W->from_vector_field([n](std::span<const Real> x, std::span<Scalar> u) {
                for (int a = 0; a < n; ++a) u[static_cast<std::size_t>(a)] = 1 + 0.3 * std::sin(2 * test::pi * x[static_cast<std::size_t>((a + 1) % n)]) + 0.1 * std::cos(2 * test::pi * x[static_cast<std::size_t>(a)]);
            }, FieldKind::NMinusOneForm);
            s.alpha = s.V->from_function([n](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = 1 + 0.5 * std::sin(2 * test::pi * x[0]) * (n > 1 ? std::cos(2 * test::pi * x[1]) : 1);
            });
            s.dt = s.limiter->steps()->form(std::vector<Scalar>{0.2 / N});
            ExtrusionOptions six = scheme(Reconstruction::TENO, 6);
            const auto e = ExtrusionScheme::create(six);
            const Form plain = (*LieDerivative::create(s.X, s.V, e))(s.alpha);
            SCOPED_TRACE(std::to_string(n) + "D " + std::to_string(N) + " " + e->name());
            EXPECT_LT(test::diff_max((*LieDerivative::create(s.X, s.V, e, limited(s)))(s.alpha), plain), 1e-12 * plain.norm_max());
            s.limiter = LimitedFlux::create(s.V);
            EXPECT_GT(test::diff_max((*LieDerivative::create(s.X, s.V, e, limited(s)))(s.alpha), plain), 1e-4 * plain.norm_max());
        }
}

TEST(LieFluxLimiter, IsTheGraphWrittenOut)
{
    // d of the LimitedFlux of the upwind and the WENO flux, with the volume moved by X or at rest; the two agree without
    // divergence; a changed step is seen.
    for (int n : {1, 2, 3}) {
        SCOPED_TRACE(n);
        Problem s = setup(test::make_manifold(n, n == 1 ? 16 : n == 2 ? 12 : 8, true, mappings[0], 1, PETSC_COMM_WORLD, 4), 0.8, false);
        const auto e = ExtrusionScheme::create(scheme(Reconstruction::WENO));
        const auto up = InteriorProduct::create(s.W, s.V, ExtrusionScheme::upwind()), hi = InteriorProduct::create(s.W, s.V, e);
        const auto d = ExteriorDerivative::create(s.W);
        const auto L = LieDerivative::create(s.X, s.V, e, limited(s)), rest = LieDerivative::create(s.X, s.V, e, limited(s, false));
        for (Real scale : {1.0, 0.5}) {
            s.dt = s.limiter->steps()->form(std::vector<Scalar>{scale * s.step});
            Form F = s.W->zeros();
            s.limiter->apply(s.alpha, (*up)(s.X, s.alpha), (*hi)(s.X, s.alpha), scale * s.step, s.X, nullptr, F);
            const Form want = (*d)(F);
            EXPECT_LT(test::diff_max((*L)(s.alpha), want), 1e-12 * want.norm_max());
            EXPECT_LT(test::diff_max((*rest)(s.alpha), want), 1e-11 * want.norm_max());
        }
    }
}

TEST(LieFluxLimiter, DerivativesInTheForm)
{
    // jacobian() holds the factors, piecewise_jacobian() is the derivative of the active branch: contracts, a Taylor test.
    for (int n : {1, 2}) {
        for (Reconstruction r : {Reconstruction::WENO, Reconstruction::Centered}) {
            const Problem s = setup(test::make_manifold(n, n == 1 ? 24 : 10, true, mappings[1], 1, PETSC_COMM_WORLD, 4), 0.8);
            const auto L = LieDerivative::create(s.X, s.V, ExtrusionScheme::create(scheme(r)), limited(s));
            const std::string what = std::to_string(n) + "D " + L->name();
            SCOPED_TRACE(what);
            EXPECT_FALSE(L->has_exact_jacobian());
            EXPECT_TRUE(L->has_piecewise_jacobian());
            EXPECT_TRUE(L->has_second_derivative());
            test::check_nonlinear_contract(*L, s.alpha, what);
            const Form v = test::random_form(s.V);
            const Form Jv = (*L->piecewise_jacobian(s.alpha))(v), y0 = (*L)(s.alpha);
            std::vector<Real> r2;
            Real h = 1e-5;
            for (int k = 0; k < 4; ++k, h /= 2) {
                Form a = s.alpha.copy();
                a.axpy(h, v);
                Form e = minus((*L)(a), y0);
                e.axpy(-h, Jv);
                r2.push_back(e.norm2());
            }
            test::detail::expect_quadratic(r2, 1e-10, "Taylor");
            if (r == Reconstruction::Centered) {
                // The factors held: the blend of two linear fluxes, so the Jacobian gives the value back.
                EXPECT_LT(test::diff_max((*L->approximate_jacobian(s.alpha))(s.alpha), y0), 1e-12 * y0.norm_max());
            }
        }
    }
}

TEST(LieFluxLimiter, DerivativeInTheVectorField)
{
    // With the factors and the reconstruction held the map is linear in X, gives the value back at X, and its pairing
    // adjoint is the diamond term of the limited transport.
    for (int n : {1, 2, 3}) {
        SCOPED_TRACE(n);
        const Problem s = setup(test::make_manifold(n, n == 1 ? 16 : n == 2 ? 12 : 8, true, mappings[0], 1, PETSC_COMM_WORLD, 4), 0.8);
        const auto L = LieDerivative::create(s.X, s.V, ExtrusionScheme::create(scheme(Reconstruction::WENO)), limited(s));
        const OpPtr J = L->vector_field_jacobian(s.alpha);
        const Form y = (*L)(s.alpha);
        EXPECT_LT(test::diff_max((*J)(s.X), y), 1e-12 * y.norm_max());
        test::check_linear_contract(J, "vector field Jacobian");
        const Form w = test::random_form(s.W), beta = test::random_form(s.V->dual_space());
        const Real left = test::detail::pair(s.V, (*J)(w), beta), right = test::detail::pair(s.W, w, (*J->pairing_adjoint())(beta));
        EXPECT_NEAR(left, right, 1e-12 * std::max<Real>(1, std::abs(left)));
    }
}

TEST(LieFluxLimiter, EveryInputOfTheGraph)
{
    // The same operator with the density, the vector field and the time step as arguments: the derivative of the active
    // branch in all three.
    for (int n : {1, 2}) {
        SCOPED_TRACE(n);
        const Problem s = setup(test::make_manifold(n, n == 1 ? 24 : 10, true, mappings[1], 1, PETSC_COMM_WORLD, 4), 0.8);
        const auto e = ExtrusionScheme::create(scheme(Reconstruction::WENO));
        const auto up = InteriorProduct::create(s.W, s.V, ExtrusionScheme::upwind()), hi = InteriorProduct::create(s.W, s.V, e);
        const Expr a = Expr::argument(s.V, "alpha"), X = Expr::argument(s.W, "X"), dt = Expr::argument(s.limiter->steps(), "dt");
        const auto G = ComposedOperator::create(
            (*ExteriorDerivative::create(s.W))((*s.limiter)(a, (*up)(X, a), (*hi)(X, a), dt, FluxCarrier{X, {}})), {a, X, dt},
            "limited transport");
        MultiForm x(G->domains()), v(G->domains()), w(G->ranges()), y(G->ranges());
        x[0] = s.alpha.copy();
        x[1] = s.X.copy();
        x[2] = s.dt.copy();
        G->apply(x, y);
        const auto L = LieDerivative::create(s.X, s.V, e, limited(s));
        EXPECT_LT(test::diff_max(y[0], (*L)(s.alpha)), 1e-12 * y[0].norm_max());
        v[0] = test::random_form(s.V);
        v[1] = test::random_form(s.W);
        v[2] = s.limiter->steps()->form(std::vector<Scalar>{s.step});
        w[0] = test::random_form(s.V);
        const auto J = G->jacobian(x, Linearization::Piecewise);
        MultiForm Jv(G->ranges());
        J->apply(v, Jv);
        std::vector<Real> r;
        Real h = 1e-5;
        for (int k = 0; k < 4; ++k, h /= 2) {
            MultiForm z = x.copy(), q(G->ranges());
            z.axpy(h, v);
            G->apply(z, q);
            q.axpy(-1, y);
            q.axpy(-h, Jv);
            r.push_back(q.norm2());
        }
        test::detail::expect_quadratic(r, 1e-10, "Taylor");
        EXPECT_LT(check_adjoint(*G, x, v, w, Linearization::Piecewise), 1e-12);
    }
}

TEST(LieFluxLimiter, Refusals)
{
    const Problem s = setup(test::make_manifold(2, 8, true, mappings[0], 1, PETSC_COMM_WORLD, 3), 0.5);
    const auto e = ExtrusionScheme::weno(5);
    const auto refuse = [&](const LieOptions& o, const SpacePtr& V, const Form& X) {
        EXPECT_THROW((void)LieDerivative::create(X, V, e, o), TypeError);
    };
    LieOptions o = limited(s);
    o.time_step = nullptr;
    refuse(o, s.V, s.X);
    const Form two = GlobalSpace::create(s.M, 2)->zeros();
    o.time_step = &two;
    refuse(o, s.V, s.X);
    o = limited(s);
    o.flux_limiter = nullptr;
    refuse(o, s.V, s.X);
    o = limited(s);
    refuse(o, s.M->space(1, Orientation::Twisted), s.X); // the degree
    refuse(o, s.V, s.M->space(0, Orientation::Straight, Bundle::tangent(2))->zeros());
    o.mixing_ratio = MixingRatio::volume();
    refuse(o, s.V, s.X);
    o = limited(s);
    o.reference = ReferenceState{&s.alpha};
    refuse(o, s.V, s.X);
    // Exterior values where the walls stay closed: cut cells of a mapped grid.
    const mp::Terrain hill{2};
    const auto M = mp::polynomial_manifold(2, {true, false, true}, hill.map(), [](auto& q) { q.degree = 2; },
                                           std::array<PetscInt, 3>{12, 10, 0}, mappings[0], 4);
    const Problem c = setup(M, 0.5);
    const auto L = LieDerivative::create(c.X, c.V, e, limited(c));
    EXPECT_NO_THROW((void)(*L)(c.alpha));
    Form a = c.alpha.copy();
    (void)a.exterior_vec_mut();
    EXPECT_THROW((void)(*L)(a), TypeError);
}
