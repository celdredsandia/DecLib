// The limited linear reconstruction on block stencils
// (Reconstruction::Limited on ExtrusionStencil::Block, BlockLimiter):
// names and validation, linear data reproduced, second order on smooth
// data, face values in the range of the block (Barth-Jespersen) or of the
// vertex cells (MLP), scale invariance and the uniform ratio under global
// ratio bounds, the frozen linearizations and the contracts.
#include "common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

const BlockLimiter limiters[] = {BlockLimiter::BarthJespersen, BlockLimiter::Venkatakrishnan,
                                 BlockLimiter::MultiDimensional};

std::shared_ptr<const ExtrusionScheme> limited(BlockLimiter l, int velocity_order = 2, Real k = 1,
                                               FaceBound bound = FaceBound::None,
                                               RatioBounds ratio = RatioBounds::Local)
{
    ExtrusionScheme::Options o;
    o.reconstruction = Reconstruction::Limited;
    o.stencil = ExtrusionStencil::Block;
    o.recon.block_limiter = l;
    o.recon.venkatakrishnan_k = k;
    o.velocity_order = velocity_order;
    o.bound = bound;
    o.ratio_bounds = ratio;
    return ExtrusionScheme::create(o);
}

// A square of ones on zero (a box in 3D).
void square(std::span<const Real> x, std::span<Scalar> v)
{
    bool in = x[0] > 0.3 && x[0] < 0.7;
    if (x.size() > 1) in = in && x[1] > 0.25 && x[1] < 0.65;
    if (x.size() > 2) in = in && x[2] > 0.35 && x[2] < 0.6;
    v[0] = in ? 1 : 0;
}

void step_density(std::span<const Real> x, std::span<Scalar> o)
{
    bool in = true;
    for (std::size_t a = 0; a < x.size(); ++a) in = in && x[a] > 0.3 && x[a] < 0.6;
    o[0] = in ? 1.0 : 1e-10;
}

} // namespace

TEST(LimitedBlocks, NamesAndValidation)
{
    EXPECT_EQ(limited(BlockLimiter::BarthJespersen)->name(), "extrusion-limited-barth-jespersen-block");
    EXPECT_EQ(limited(BlockLimiter::Venkatakrishnan, 2, 0.5)->name(),
              "extrusion-limited-venkatakrishnan-k0.5-block");
    EXPECT_EQ(limited(BlockLimiter::MultiDimensional, 4)->name(), "extrusion-limited-mlp-u4-block");
    EXPECT_EQ(limited(BlockLimiter::MultiDimensional)->stencil_width(), 2);
    ExtrusionScheme::Options o;
    o.reconstruction = Reconstruction::Limited;
    // No directional or sector candidates, no MP5 or PPM on blocks.
    for (ExtrusionStencil st : {ExtrusionStencil::Directional, ExtrusionStencil::Sector}) {
        o.stencil = st;
        EXPECT_THROW((void)ExtrusionScheme::create(o), TypeError);
    }
    o.stencil = ExtrusionStencil::Block;
    for (Reconstruction r : {Reconstruction::MP5, Reconstruction::PPM}) {
        o.reconstruction = r;
        EXPECT_THROW((void)ExtrusionScheme::create(o), TypeError);
    }
    o.reconstruction = Reconstruction::Limited;
    o.recon.limiter = SlopeLimiter::Minmod; // the pencil limiter
    EXPECT_THROW((void)ExtrusionScheme::create(o), Error);
    o.recon.limiter = SlopeLimiter::MonotonizedCentral;
    o.recon.venkatakrishnan_k = 2; // Venkatakrishnan only
    EXPECT_THROW((void)ExtrusionScheme::create(o), Error);
    o.recon.block_limiter = BlockLimiter::Venkatakrishnan;
    EXPECT_NO_THROW((void)ExtrusionScheme::create(o));
    o.recon.venkatakrishnan_k = 0;
    EXPECT_THROW((void)ExtrusionScheme::create(o), Error);
    o.recon.venkatakrishnan_k = 1;
    o.stencil = ExtrusionStencil::Pencil; // block limiters on pencils
    EXPECT_THROW((void)ExtrusionScheme::create(o), Error);
}

TEST(LimitedBlocks, LinearDataAreReproduced)
{
    // On an open box with the exterior values of a linear density the
    // limiters keep the full gradient (phi = 1 away from extrema; next to a
    // wall the gradient extrapolates), so i_X of a linear n-form with a
    // constant flux is exact.
    for (int n = 1; n <= 3; ++n)
        for (BlockLimiter l : limiters) {
            const auto s = limited(l);
            const PetscInt N = n == 1 ? 24 : n == 2 ? 12 : 8; // at least the halo per rank on 4 ranks
            const auto M = test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, {false, false, false},
                                                   GridMapping::twisted_on_primal(), s->stencil_width() + 1);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const auto V = M->space(n, Orientation::Twisted);
            const test::VectorField U = [](std::span<const Real>, Real* v) {
                v[0] = 1;
                v[1] = -0.5;
                v[2] = 0.75;
            };
            auto lin = [n](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = 1 + 0.3 * x[0] + (n > 1 ? -0.2 * x[1] : 0) + (n > 2 ? 0.1 * x[2] : 0);
            };
            Form X = test::from_components(XS, test::flux_of(U, n), {4});
            X.set_exterior_values(test::vector_of(U, n), FieldKind::NMinusOneForm, {4});
            Form a = test::from_components(V, lin, {4});
            a.set_exterior_values(lin, test::components_kind(*V), {4});
            const auto ip = InteriorProduct::create(XS, V, s);
            const Form got = (*ip)(X, a);
            const Form want = test::from_components(ip->range(), test::interior_of(U, lin, n, n), {4});
            EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max()) << n << "D " << s->name();
        }
}

TEST(LimitedBlocks, SecondOrderOnSmoothData)
{
    // A smooth density with extrema: second order in the 2-norm (the
    // limiters clip at the extrema, so the max-norm rates scatter), 1D and
    // 2D, from 32 to 64 cells.
    for (int n = 1; n <= 2; ++n)
        for (BlockLimiter l : limiters) {
            const auto s = limited(l);
            Real e[2];
            for (int g = 0; g < 2; ++g) {
                const PetscInt N = PetscInt(n == 1 ? 64 : 32) << g;
                const auto M = test::make_manifold(n, N, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD,
                                                   s->stencil_width());
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const auto V = M->space(n, Orientation::Twisted);
                const auto U = test::smooth_velocity();
                const test::TrigForm w{n, n};
                const Form X = test::from_components(XS, test::flux_of(U, n), {6});
                const Form a = test::from_components(V, w.value(), {6});
                const auto ip = InteriorProduct::create(XS, V, s);
                Form got = (*ip)(X, a);
                const Form want = test::from_components(ip->range(), test::interior_of(U, w.value(), n, n), {6});
                got.axpy(-1, want);
                e[g] = got.norm2() / want.norm2();
            }
            EXPECT_GT(std::log2(e[0] / e[1]), 1.8) << n << "D " << limited(l)->name() << " errors " << e[0] << " "
                                                   << e[1];
        }
}

TEST(LimitedBlocks, FaceValuesStayInRange)
{
    // A square of ones on zero swept diagonally: Barth-Jespersen and MLP
    // keep every face value in [0, 1] (in the upwind range, times the
    // velocity), Venkatakrishnan within a few percent.
    for (int n = 2; n <= 3; ++n)
        for (BlockLimiter l : limiters) {
            const auto s = limited(l);
            const auto M = test::make_manifold(n, n == 2 ? 32 : 12, true, GridMapping::straight_on_primal(), 1,
                                               PETSC_COMM_WORLD, s->stencil_width());
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const Form X = XS->from_vector_field(
                [](std::span<const Real>, std::span<Real> v) {
                    for (std::size_t a = 0; a < v.size(); ++a) v[a] = a == 0 ? 1 : a == 1 ? 0.5 : 0.25;
                },
                FieldKind::NMinusOneForm, {2});
            const auto V = M->space(n, Orientation::Straight);
            const Form a = V->from_function(square, FieldKind::Components, {2});
            const Form up = (*InteriorProduct::create(XS, V, ExtrusionScheme::upwind()))(X, a);
            const Form got = (*InteriorProduct::create(XS, V, s))(X, a);
            const Real top = up.norm_max();
            PetscReal lo, ulo;
            VecMin(got.global_vec(), nullptr, &lo);
            VecMin(up.global_vec(), nullptr, &ulo);
            const Real tol = l == BlockLimiter::Venkatakrishnan ? Real(0.05) : Real(1e-12);
            EXPECT_LT(got.norm_max(), (1 + tol) * top) << n << "D " << s->name();
            EXPECT_GT(lo, ulo - tol * top) << n << "D " << s->name();
        }
}

TEST(LimitedBlocks, ScaleInvariantAndUniformRatio)
{
    // phi depends on ratios of increments (and Venkatakrishnan's epsilon
    // on the domain-mean scale), so i_X (c a) = c i_X a, and a uniform ratio
    // under global ratio bounds is transported exactly next to vacuum.
    const auto M = test::make_manifold(2, 24, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(2, Orientation::Twisted);
    const Form X = test::from_components(XS, test::flux_of(test::smooth_velocity(), 2), {4});
    const Form rho = test::from_components(V, step_density, {4});
    for (BlockLimiter l : limiters) {
        const auto s = limited(l);
        const auto ip = InteriorProduct::create(XS, V, s);
        const Form want = (*ip)(X, rho);
        for (Real c : {Real(1e-6), Real(1e5)}) {
            Form ac = rho.copy();
            ac.scale(c);
            Form got = (*ip)(X, ac);
            got.scale(1 / c);
            EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max()) << s->name() << " c=" << c;
        }
        for (int vo : {2, 4}) {
            const auto sc = limited(l, vo, 1, FaceBound::Positive, RatioBounds::Global);
            Form q = rho.copy();
            q.scale(3.7);
            LieOptions lo;
            lo.mixing_ratio = {&rho, 0.0, 10.0};
            Form Lr = V->zeros(), Ls = V->zeros();
            LieDerivative::create(X, V, sc)->apply(rho, Lr);
            LieDerivative::create(X, V, sc, lo)->apply(q, Ls);
            Ls.axpy(-3.7, Lr);
            EXPECT_LT(Ls.norm_max(), 1e-8 * Lr.norm_max()) << sc->name();
        }
    }
}

TEST(LimitedBlocks, FrozenLinearizationsAndContracts)
{
    // A(alpha) alpha = i_X alpha with phi frozen at alpha, 1D to 3D,
    // periodic and bounded, velocity orders 2 and 4; the frozen operators,
    // their transposes and the Lie derivative's Jacobian keep their
    // contracts.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (BlockLimiter l : limiters)
                for (int vo : {2, 4}) {
                    const auto s = limited(l, vo);
                    const PetscInt N = n == 1 ? 12 : n == 2 ? 8 : 6;
                    const auto M = test::make_manifold(n, N, periodic, GridMapping::straight_on_primal(), 1,
                                                       PETSC_COMM_WORLD, s->stencil_width());
                    const auto XS = M->space(n - 1, Orientation::Twisted);
                    const Form X = test::random_form(XS);
                    for (int k = 1; k <= n; ++k) {
                        const auto V = M->space(k, Orientation::Straight);
                        const Form a = test::random_form(V);
                        const auto ip = InteriorProduct::create(XS, V, s);
                        const Form want = (*ip)(X, a);
                        const Form got = (*ip->linearization(X, a))(a);
                        const std::string what = std::to_string(n) + "D k=" + std::to_string(k) +
                                                 (periodic ? " periodic " : " bounded ") + s->name();
                        EXPECT_LT(test::diff_max(got, want), 1e-11 * (1 + want.norm_max())) << what;
                        if (n == 2 && periodic && vo == 4)
                            test::check_linear_contract(ip->linearization(X, a), what);
                    }
                    if (n == 2 && periodic && vo == 4)
                        for (int k = 0; k <= 2; ++k) {
                            const auto V = M->space(k, Orientation::Straight);
                            const Form a = test::random_form(V);
                            test::check_nonlinear_contract(*LieDerivative::create(X, V, s), a,
                                                           "k=" + std::to_string(k) + " Lie " + s->name());
                        }
                }
}
