// IndicatorSpace of the extrusion reconstructions on mapped geometries: which
// densities the nonlinear weights read (reference or physical), how the
// default resolves, the orders on smooth maps, the frozen linearizations and
// contracts, and the gain on jittered vertex grids.
#include <cstdint>
#include <optional>

#include "mapped_common.hpp"
#include "operator_contract.hpp"

using namespace declib;
namespace mp = test::mapped;

namespace {

std::shared_ptr<const ExtrusionScheme> scheme(Reconstruction r, IndicatorSpace ind,
                                              ExtrusionStencil st = ExtrusionStencil::Pencil, int velocity_order = 6,
                                              int order = 5)
{
    ExtrusionScheme::Options o;
    o.reconstruction = r;
    o.velocity_order = velocity_order;
    o.stencil = st;
    o.indicators = ind;
    if (r == Reconstruction::TENO || r == Reconstruction::WENO) o.recon.order = order;
    return ExtrusionScheme::create(o);
}

// A pseudo-random number in [-1, 1] from integers.
Real hash_unit(std::uint64_t a, std::uint64_t b, std::uint64_t c)
{
    std::uint64_t z = a * 0x9E3779B97F4A7C15ull ^ (b + 0x632BE59BD9B4E019ull) * 0xBF58476D1CE4E5B9ull ^
                      (c + 0x94D049BB133111EBull) * 0xD6E8FEB86969D7Bull;
    z ^= z >> 31;
    z *= 0xBF58476D1CE4E5B9ull;
    z ^= z >> 29;
    return Real(z >> 11) * Real(0x1.0p-53) * 2 - 1;
}

// The identity with every vertex moved by up to amp cells along each axis,
// pseudo-randomly and periodically (N cells per unit length): the vertex grid
// of a randomly perturbed mesh.
MapFunction jittered(int n, PetscInt N, Real amp)
{
    return mp::per_point(n, [n, N, amp](const Real* xi, Real* x) {
        std::uint64_t idx[3] = {0, 0, 0};
        for (int b = 0; b < n; ++b) idx[b] = std::uint64_t(((std::lround(xi[b] * N) % N) + N) % N);
        for (int a = 0; a < n; ++a) x[a] = xi[a] + amp / Real(N) * hash_unit(idx[0] + 7 * a, idx[1], idx[2]);
    }, n);
}

std::shared_ptr<const DiscreteManifold> vertex_grid(const MapFunction& map, PetscInt N, int width,
                                                    std::array<bool, 3> per = {true, true, true})
{
    return mp::polynomial_manifold(2, per, map, [](auto& o) { o.degree = 1; }, {N, N, N},
                                   GridMapping::straight_on_primal(), width);
}

std::shared_ptr<const DiscreteManifold> analytic(PetscInt N, int width)
{
    const mp::Perturbed P{2, Real(0.1)};
    return mp::analytic_manifold(2, {true, true, true}, [&](auto& o) {
        o.map = P.map();
        o.jacobian = P.jacobian();
    }, {N, N, N}, GridMapping::straight_on_primal(), width);
}

// i_X alpha for the straight k-form of test::TrigForm and the flux of the
// smooth velocity; with want, also the de Rham map of the exact result.
Form interior(const std::shared_ptr<const DiscreteManifold>& M, int k,
              const std::shared_ptr<const ExtrusionScheme>& s, std::optional<Form>* want = nullptr)
{
    const auto U = test::smooth_velocity();
    const test::TrigForm w{2, k};
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(k, Orientation::Straight);
    const Form X = XS->from_vector_field(test::vector_of(U, 2), FieldKind::NMinusOneForm, {6});
    const Form a = test::from_components(V, w.value(), {6});
    const auto ip = InteriorProduct::create(XS, V, s);
    if (want) *want = test::from_components(ip->range(), test::interior_of(U, w.value(), 2, k), {6});
    return (*ip)(X, a);
}

Real rel(const Form& a, const Form& b) { return test::diff_max(a, b) / b.norm_max(); }

} // namespace

TEST(IndicatorSpace, NamesAndDefault)
{
    ExtrusionScheme::Options o;
    EXPECT_EQ(o.indicators, IndicatorSpace::Auto);
    EXPECT_EQ(scheme(Reconstruction::WENO5, IndicatorSpace::Auto)->name(), "extrusion-weno5-u6");
    EXPECT_EQ(scheme(Reconstruction::WENO5, IndicatorSpace::Reference)->name(),
              "extrusion-weno5-u6-reference-indicators");
    EXPECT_EQ(scheme(Reconstruction::WENO5, IndicatorSpace::Physical, ExtrusionStencil::Block)->name(),
              "extrusion-weno5-u6-block-physical-indicators");
}

TEST(IndicatorSpace, DefaultIsPhysicalOnVertexGridsOnly)
{
    // On a vertex grid the default reads the physical densities; on an
    // analytic map and on a rectilinear grid the reference ones (which on a
    // rectilinear grid are the physical ones).
    const auto run = [](const std::shared_ptr<const DiscreteManifold>& M, ExtrusionStencil st, IndicatorSpace ind) {
        return interior(M, 2, scheme(Reconstruction::WENO5, ind, st));
    };
    for (ExtrusionStencil st : {ExtrusionStencil::Pencil, ExtrusionStencil::Block, ExtrusionStencil::Directional}) {
        const auto V = vertex_grid(jittered(2, 16, Real(0.25)), 16, 5);
        const Form aut = run(V, st, IndicatorSpace::Auto);
        EXPECT_LT(rel(aut, run(V, st, IndicatorSpace::Physical)), 1e-14);
        EXPECT_GT(rel(aut, run(V, st, IndicatorSpace::Reference)), 1e-8);
        const auto A = analytic(16, 5);
        const Form auta = run(A, st, IndicatorSpace::Auto);
        EXPECT_LT(rel(auta, run(A, st, IndicatorSpace::Reference)), 1e-14);
        EXPECT_GT(rel(auta, run(A, st, IndicatorSpace::Physical)), 1e-10);
        const auto R = test::make_manifold(2, 16, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 5);
        const Form autr = run(R, st, IndicatorSpace::Auto);
        EXPECT_LT(rel(autr, run(R, st, IndicatorSpace::Physical)), 1e-14);
        EXPECT_LT(rel(autr, run(R, st, IndicatorSpace::Reference)), 1e-14);
    }
}

TEST(IndicatorSpace, NoSecondScalingWithTheGeometricCarrier)
{
    // The carrier path reconstructs the physical densities, so every choice reads the same ones. On a vertex
    // grid the default used to scale them once more: the weights of a uniform density then followed the grid,
    // and round-off grew from step to step.
    const auto M = vertex_grid(jittered(2, 16, Real(0.25)), 16, 5);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(2, Orientation::Twisted);
    const test::TrigForm w{2, 2};
    const Form X = XS->from_vector_field(test::vector_of(test::smooth_velocity(), 2), FieldKind::NMinusOneForm, {6});
    const Form a = test::from_components(V, w.value(), {6});
    for (Reconstruction r : {Reconstruction::WENO5, Reconstruction::WENO, Reconstruction::TENO}) {
        const auto run = [&](IndicatorSpace ind) {
            ExtrusionScheme::Options o = scheme(r, ind)->options();
            o.geometric_carrier = true;
            return (*InteriorProduct::create(XS, V, ExtrusionScheme::create(o)))(X, a);
        };
        const Form ref = run(IndicatorSpace::Reference);
        EXPECT_LT(rel(run(IndicatorSpace::Auto), ref), 1e-14);
        EXPECT_LT(rel(run(IndicatorSpace::Physical), ref), 1e-14);
    }
}

TEST(IndicatorSpace, PhysicalIndicatorsKeepTheOrder)
{
    // On the smooth analytic map, physical indicators keep the orders of the
    // reference ones: WENO5 above fourth order from 32 to 64 cells on every
    // stencil; TENO6 (still pre-asymptotic there, about 2.3 and 3.3 with
    // either space) within 0.1 of the reference rate. (The max-norm rates of
    // the slope limiters scatter at extrema, see test_slope_limiters.cpp.)
    struct Case {
        Reconstruction r;
        ExtrusionStencil st;
        int order;
        Real min_rate;
    };
    const Case cases[] = {{Reconstruction::WENO5, ExtrusionStencil::Pencil, 5, 4.0},
                          {Reconstruction::WENO5, ExtrusionStencil::Block, 5, 4.0},
                          {Reconstruction::WENO5, ExtrusionStencil::Directional, 5, 4.0},
                          {Reconstruction::TENO, ExtrusionStencil::Pencil, 6, 0}};
    for (const auto& c : cases)
        for (int k = 1; k <= 2; ++k) {
            Real rate[2];
            for (IndicatorSpace ind : {IndicatorSpace::Reference, IndicatorSpace::Physical}) {
                const auto s = scheme(c.r, ind, c.st, 6, c.order);
                Real e[2];
                for (int g = 0; g < 2; ++g) {
                    std::optional<Form> want;
                    const Form got = interior(analytic(PetscInt(32) << g, s->stencil_width()), k, s, &want);
                    e[g] = rel(got, *want);
                }
                rate[ind == IndicatorSpace::Physical] = std::log2(e[0] / e[1]);
                PetscPrintf(PETSC_COMM_WORLD, "  k=%d %-48s errors %.3e %.3e rate %.2f\n", k, s->name().c_str(), e[0],
                            e[1], std::log2(e[0] / e[1]));
            }
            EXPECT_GT(rate[1], c.min_rate > 0 ? c.min_rate : rate[0] - Real(0.1)) << "k=" << k << " reconstruction "
                                                                                   << static_cast<int>(c.r);
        }
}

TEST(IndicatorSpace, FrozenLinearizationsAndContracts)
{
    // The weights of the physical densities applied to the reference ones:
    // the frozen linearization reproduces the operator, and the operators keep
    // their contracts, on a jittered vertex grid, periodic and with walls.
    for (bool periodic : {true, false}) {
        const auto M = vertex_grid(jittered(2, 12, Real(0.25)), 12, 5, {periodic, true, true});
        const auto XS = M->space(1, Orientation::Twisted);
        const auto U = test::smooth_velocity();
        const Form X = XS->from_vector_field(test::vector_of(U, 2), FieldKind::NMinusOneForm, {4});
        ExtrusionScheme::Options mpo;
        mpo.reconstruction = Reconstruction::WENO;
        mpo.recon.weights = WenoWeights::Z;
        mpo.recon.monotonicity_preserving = true;
        mpo.indicators = IndicatorSpace::Physical;
        const std::shared_ptr<const ExtrusionScheme> schemes[] = {
            scheme(Reconstruction::WENO5, IndicatorSpace::Physical, ExtrusionStencil::Pencil, 4),
            ExtrusionScheme::create(mpo),
            scheme(Reconstruction::TENO, IndicatorSpace::Physical, ExtrusionStencil::Pencil, 2, 6),
            scheme(Reconstruction::WENO5, IndicatorSpace::Physical, ExtrusionStencil::Block, 4),
            scheme(Reconstruction::WENO5, IndicatorSpace::Physical, ExtrusionStencil::Directional, 2)};
        for (const auto& s : schemes)
            for (int k = 1; k <= 2; ++k) {
                const auto V = M->space(k, Orientation::Straight);
                const Form a = test::random_form(V);
                const auto ip = InteriorProduct::create(XS, V, s);
                const Form want = (*ip)(X, a);
                const Form got = (*ip->linearization(X, a))(a);
                const std::string what = s->name() + (periodic ? " periodic" : " walls") + " k=" + std::to_string(k);
                EXPECT_LT(test::diff_max(got, want), 1e-11 * (1 + want.norm_max())) << what;
                // The kernels of the block stencils at walls are written by hand.
                test::check_linear_contract(ip->linearization(X, a), what,
                                            {.kernels = periodic || s->options().stencil == ExtrusionStencil::Pencil});
            }
    }
    const auto M = vertex_grid(jittered(2, 12, Real(0.25)), 12, 5);
    const Form X = M->space(1, Orientation::Twisted)
                       ->from_vector_field(test::vector_of(test::smooth_velocity(), 2), FieldKind::NMinusOneForm, {4});
    for (int k = 0; k <= 2; ++k) {
        const auto V = M->space(k, Orientation::Straight);
        const auto s = scheme(Reconstruction::WENO5, IndicatorSpace::Physical, ExtrusionStencil::Pencil, 2);
        test::check_nonlinear_contract(*LieDerivative::create(X, V, s), test::random_form(V),
                                       "Lie k=" + std::to_string(k) + " " + s->name());
    }
}

TEST(IndicatorSpace, JitteredVertexGridsFavourPhysicalIndicators)
{
    // On a vertex grid with vertices moved by up to a quarter cell, the
    // reference densities of a smooth field jump with the cell areas, and the
    // indicators read them as rough: physical indicators keep the weights
    // nearer the linear ones (the same scheme with a huge epsilon).
    for (ExtrusionStencil st : {ExtrusionStencil::Pencil, ExtrusionStencil::Block, ExtrusionStencil::Directional}) {
        const auto M = vertex_grid(jittered(2, 32, Real(0.25)), 32, 5);
        ExtrusionScheme::Options lo;
        lo.reconstruction = Reconstruction::WENO5;
        lo.velocity_order = 6;
        lo.stencil = st;
        lo.weno_epsilon = 1e12;
        const Form lin = interior(M, 2, ExtrusionScheme::create(lo));
        const Form ref = interior(M, 2, scheme(Reconstruction::WENO5, IndicatorSpace::Reference, st));
        const Form phys = interior(M, 2, scheme(Reconstruction::WENO5, IndicatorSpace::Physical, st));
        const Real dr = rel(ref, lin), dp = rel(phys, lin);
        PetscPrintf(PETSC_COMM_WORLD, "  jittered vertex grid, WENO5 %-12s distance to linear: reference %.3e physical %.3e\n",
                    st == ExtrusionStencil::Pencil ? "pencil" : st == ExtrusionStencil::Block ? "block" : "directional",
                    dr, dp);
        EXPECT_LT(dp, Real(0.5) * dr);
    }
}


TEST(IndicatorSpace, UniformStatesGetTheLinearWeights)
{
    // A uniform physical density has constant physical densities, whose
    // indicators are rounding noise: they count as zero, so physical
    // indicators give the linear weights (here WENO5 with a huge epsilon, and
    // TENO6 with every candidate kept), also with a fixed tiny epsilon. On
    // a degree-2 polynomial map, where the de Rham map of the constant and the
    // physical cell measures are exact (on an analytic map they differ by the
    // quadrature error, which the indicators see).
    const mp::Perturbed P{2, Real(0.1)};
    const auto M = mp::polynomial_manifold(2, {true, true, true}, P.map(), [](auto& o) { o.degree = 2; }, {24, 24, 24},
                                           GridMapping::straight_on_primal(), 5);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(2, Orientation::Straight);
    const Form X = XS->from_vector_field(test::vector_of(test::smooth_velocity(), 2), FieldKind::NMinusOneForm, {6});
    const Form a = V->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, {6});
    const auto run = [&](const std::shared_ptr<const ExtrusionScheme>& s) {
        return (*InteriorProduct::create(XS, V, s))(X, a);
    };
    const auto make = [](Reconstruction r, int order, ExtrusionStencil st, bool tiny, bool linear) {
        ExtrusionScheme::Options o;
        o.reconstruction = r;
        o.recon.order = order;
        o.stencil = st;
        o.indicators = IndicatorSpace::Physical;
        if (tiny) {
            if (r == Reconstruction::WENO) o.recon.weights = WenoWeights::Z;
            o.recon.epsilon_scale = EpsilonScale::Fixed;
            o.recon.fixed_epsilon = 1e-40;
        }
        if (linear) {
            o.recon.epsilon_scale = EpsilonScale::Fixed;
            o.recon.fixed_epsilon = 1e12;
            o.weno_epsilon = 1e12;
        }
        return ExtrusionScheme::create(o);
    };
    struct Case {
        Reconstruction r;
        int order;
        ExtrusionStencil st;
        bool tiny;
    };
    const Case cases[] = {{Reconstruction::WENO5, 5, ExtrusionStencil::Pencil, false},
                          {Reconstruction::WENO, 5, ExtrusionStencil::Pencil, true},
                          {Reconstruction::TENO, 6, ExtrusionStencil::Pencil, true},
                          {Reconstruction::WENO5, 5, ExtrusionStencil::Block, false},
                          {Reconstruction::WENO5, 5, ExtrusionStencil::Directional, false}};
    for (const auto& c : cases) {
        const auto s = make(c.r, c.order, c.st, c.tiny, false);
        const Form lin = run(make(c.r, c.order, c.st, false, true));
        const Real d = rel(run(s), lin);
        PetscPrintf(PETSC_COMM_WORLD, "  uniform state, %-56s distance to linear %.3e\n", s->name().c_str(), d);
        EXPECT_LT(d, 1e-9) << s->name();
    }
}

TEST(IndicatorSpace, LimitersReadTheReferenceDensities)
{
    // Limiter decisions stay on the reference densities: Physical gives the
    // results of Reference for the limited, MP5 and PPM reconstructions.
    const auto M = vertex_grid(jittered(2, 16, Real(0.25)), 16, 5);
    for (Reconstruction r : {Reconstruction::Limited, Reconstruction::MP5, Reconstruction::PPM}) {
        const Form ref = interior(M, 2, scheme(r, IndicatorSpace::Reference));
        const Form phys = interior(M, 2, scheme(r, IndicatorSpace::Physical));
        EXPECT_LT(rel(phys, ref), 1e-15) << static_cast<int>(r);
    }
}
