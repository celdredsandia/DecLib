// Weight rules on the block stencils of the extrusion interior product: the
// Z weights and the TENO cutoff on the multi-resolution blocks
// (ExtrusionStencil::Block), on the Dumbser-Kaeser directional candidates
// (Directional) and on the sector candidates (Sector). Names and validation,
// the Jiang-Shu family rule against the preset, orders on smooth periodic
// data and at walls, scale invariance with a fixed epsilon, the uniform
// ratio under global ratio bounds, the frozen linearizations, the contracts
// and the bounds near discontinuities.
#include "common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

const ExtrusionStencil stencils[] = {ExtrusionStencil::Block, ExtrusionStencil::Directional, ExtrusionStencil::Sector};

enum class Rule { JiangShu, Z, Teno };

const char* rule_name(Rule r) { return r == Rule::JiangShu ? "js" : r == Rule::Z ? "z" : "teno"; }

// WENO (Jiang-Shu or Z) or TENO of order 5 (3 for WENO with order 3), with
// the domain-mean epsilon or the fixed one of the papers.
std::shared_ptr<const ExtrusionScheme> family(ExtrusionStencil st, Rule rule, bool fixed_eps = false,
                                              int velocity_order = 2, int order = 5)
{
    ExtrusionScheme::Options o;
    o.reconstruction = rule == Rule::Teno ? Reconstruction::TENO : Reconstruction::WENO;
    o.recon.order = order;
    o.recon.weights = rule == Rule::JiangShu ? WenoWeights::JiangShu : WenoWeights::Z;
    o.recon.epsilon_scale = fixed_eps ? EpsilonScale::Fixed : EpsilonScale::DomainMean;
    o.velocity_order = velocity_order;
    o.stencil = st;
    return ExtrusionScheme::create(o);
}

// Relative max-norm error of i_X alpha against the de Rham map of the exact
// field (smooth velocity and trigonometric form, flux velocity); on a grid
// with walls the exterior values hold the exact fields and the error is
// that of the Lie derivative.
Real error(const std::shared_ptr<const DiscreteManifold>& M, int k, const std::shared_ptr<const ExtrusionScheme>& s,
           bool walls)
{
    const int n = M->dimension();
    const auto U = test::smooth_velocity();
    const test::TrigForm w{n, k};
    const auto XS = M->space(n - 1, Orientation::Twisted);
    const auto V = M->space(k, Orientation::Straight);
    Form X = XS->from_vector_field(test::vector_of(U, n), FieldKind::NMinusOneForm, {6});
    Form a = test::from_components(V, w.value(), {6});
    if (!walls) {
        const auto ip = InteriorProduct::create(XS, V, s);
        const Form got = (*ip)(X, a);
        const Form want = test::from_components(ip->range(), test::interior_of(U, w.value(), n, k), {6});
        return test::diff_max(got, want) / want.norm_max();
    }
    X.set_exterior_values(test::vector_of(U, n), FieldKind::NMinusOneForm, {6});
    a.set_exterior_values(w.value(), test::components_kind(*V), {6});
    Form got = V->zeros();
    LieDerivative::create(X, V, s)->apply(a, got);
    Form want = V->zeros();
    if (k >= 1) {
        const auto ip = InteriorProduct::create(XS, V, s);
        const Form t = test::from_components(ip->range(), test::interior_of(U, w.value(), n, k), {6});
        want.axpy(1, (*ExteriorDerivative::create(ip->range()))(t));
    }
    if (k < n) want.axpy(1, test::from_components(V, test::interior_of(U, w.derivative(), n, k + 1), {6}));
    return test::diff_max(got, want) / want.norm_max();
}

// A square of ones on zero (a box in 3D).
void square(std::span<const Real> x, std::span<Scalar> v)
{
    bool in = x[0] > 0.3 && x[0] < 0.7;
    if (x.size() > 1) in = in && x[1] > 0.25 && x[1] < 0.65;
    if (x.size() > 2) in = in && x[2] > 0.35 && x[2] < 0.6;
    v[0] = in ? 1 : 0;
}

// rho = 1 on a box, 1e-10 elsewhere (near vacuum).
void step_density(std::span<const Real> x, std::span<Scalar> o)
{
    bool in = true;
    for (std::size_t a = 0; a < x.size(); ++a) in = in && x[a] > 0.3 && x[a] < 0.6;
    o[0] = in ? 1.0 : 1e-10;
}

} // namespace

TEST(BlockWeights, NamesAndValidation)
{
    EXPECT_EQ(family(ExtrusionStencil::Block, Rule::Z)->name(), "extrusion-weno5-z-block");
    // The epsilon appears where it differs from the automatic one (fixed on directional and sector
    // candidates for Z and TENO, the domain mean on blocks).
    EXPECT_EQ(family(ExtrusionStencil::Sector, Rule::Teno)->name(), "extrusion-teno5-dm-sector");
    EXPECT_EQ(family(ExtrusionStencil::Sector, Rule::Teno, true)->name(), "extrusion-teno5-sector");
    EXPECT_EQ(family(ExtrusionStencil::Directional, Rule::Z, true)->name(), "extrusion-weno5-z-directional");
    EXPECT_EQ(family(ExtrusionStencil::Block, Rule::Z, true)->name(), "extrusion-weno5-z-eps1e-40-block");
    // The block levels set the widths: 3 (2) on blocks, 5 (3) on directional and sector candidates.
    EXPECT_EQ(family(ExtrusionStencil::Block, Rule::Z)->stencil_width(), 3);
    EXPECT_EQ(family(ExtrusionStencil::Block, Rule::Z, false, 2, 3)->stencil_width(), 2);
    EXPECT_EQ(family(ExtrusionStencil::Sector, Rule::Teno)->stencil_width(), 5);
    EXPECT_EQ(family(ExtrusionStencil::Sector, Rule::Z, false, 2, 3)->stencil_width(), 3);
    // The preset reconstructions build on sectors.
    ExtrusionScheme::Options o;
    o.stencil = ExtrusionStencil::Sector;
    o.reconstruction = Reconstruction::WENO5;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno5-sector");
    // Rules without a block form throw.
    for (ExtrusionStencil st : stencils) {
        ExtrusionScheme::Options b;
        b.stencil = st;
        b.reconstruction = Reconstruction::WENO;
        b.recon.weights = WenoWeights::ZPlus;
        EXPECT_THROW((void)ExtrusionScheme::create(b), TypeError);
        b.recon.weights = WenoWeights::Z;
        b.recon.order = 7;
        EXPECT_THROW((void)ExtrusionScheme::create(b), TypeError);
        b.recon.order = 5;
        b.recon.monotonicity_preserving = true;
        EXPECT_THROW((void)ExtrusionScheme::create(b), TypeError);
        b.recon.monotonicity_preserving = false;
        EXPECT_NO_THROW((void)ExtrusionScheme::create(b));
        b.reconstruction = Reconstruction::TENO;
        b.recon.weights = WenoWeights::JiangShu;
        b.recon.order = 6;
        EXPECT_THROW((void)ExtrusionScheme::create(b), TypeError);
        b.recon.order = 5;
        b.recon.adaptive_cutoff = true;
        EXPECT_THROW((void)ExtrusionScheme::create(b), TypeError);
        b.recon.adaptive_cutoff = false;
        b.reconstruction = Reconstruction::AdaptiveOrder;
        EXPECT_THROW((void)ExtrusionScheme::create(b), TypeError);
    }
}

TEST(BlockWeights, JiangShuFamilyIsThePreset)
{
    // The WENO family with Jiang-Shu weights runs the preset block rule.
    const auto M = test::make_manifold(2, 16, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 5);
    const auto XS = M->space(1, Orientation::Twisted);
    const Form X = test::random_form(XS);
    for (ExtrusionStencil st : stencils)
        for (int order : {3, 5}) {
            ExtrusionScheme::Options o;
            o.stencil = st;
            o.reconstruction = order == 3 ? Reconstruction::WENO3 : Reconstruction::WENO5;
            const auto preset = ExtrusionScheme::create(o);
            const auto fam = family(st, Rule::JiangShu, false, 2, order);
            for (int k = 1; k <= 2; ++k) {
                const auto V = M->space(k, Orientation::Straight);
                const Form a = test::random_form(V);
                const Form want = (*InteriorProduct::create(XS, V, preset))(X, a);
                const Form got = (*InteriorProduct::create(XS, V, fam))(X, a);
                EXPECT_LT(test::diff_max(got, want), 1e-13 * (1 + want.norm_max())) << fam->name() << " k=" << k;
            }
        }
}

TEST(BlockWeights, ConvergeOnPeriodicGrids)
{
    // Velocity order 6 lets the reconstruction set the order. On smooth
    // data Z and TENO keep the linear weights (the full block or the central
    // candidate): fifth order (4.5 from 16 to 32 cells in 2D), and third for
    // WENO3-Z.
    for (ExtrusionStencil st : stencils)
        for (Rule rule : {Rule::Z, Rule::Teno})
            for (int n = 1; n <= 2; ++n)
                for (int k = 1; k <= n; ++k) {
                    const auto s = family(st, rule, false, 6);
                    const PetscInt N = n == 1 ? 32 : 16;
                    Real e[2];
                    for (int g = 0; g < 2; ++g) {
                        const auto M = test::make_manifold(n, N << g, true, GridMapping::straight_on_primal(), 1,
                                                           PETSC_COMM_WORLD, s->stencil_width());
                        e[g] = error(M, k, s, false);
                    }
                    EXPECT_GT(std::log2(e[0] / e[1]), 4.4)
                        << n << "D k=" << k << " " << s->name() << " errors " << e[0] << " " << e[1];
                }
    for (ExtrusionStencil st : stencils) {
        const auto s = family(st, Rule::Z, false, 6, 3);
        Real e[2];
        for (int g = 0; g < 2; ++g) {
            const auto M = test::make_manifold(2, PetscInt(16) << g, true, GridMapping::straight_on_primal(), 1,
                                               PETSC_COMM_WORLD, s->stencil_width());
            e[g] = error(M, 2, s, false);
        }
        EXPECT_GT(std::log2(e[0] / e[1]), 2.6) << s->name() << " errors " << e[0] << " " << e[1];
    }
}

TEST(BlockWeights, InflowDataAtWalls)
{
    // Open box: Z and TENO keep the Lie derivative above third order in 2D
    // like the Jiang-Shu blocks.
    for (ExtrusionStencil st : stencils)
        for (Rule rule : {Rule::Z, Rule::Teno})
            for (int k = 0; k <= 2; ++k) {
                const auto s = family(st, rule, false, 6);
                Real e[2];
                for (int g = 0; g < 2; ++g) {
                    const auto M = test::make_box_manifold(2, {PetscInt(32) << g, PetscInt(32) << g, 1}, {1, 1, 1},
                                                           {false, false, false}, GridMapping::straight_on_primal(),
                                                           s->stencil_width() + 1);
                    e[g] = error(M, k, s, true);
                }
                EXPECT_GT(std::log2(e[0] / e[1]), 2.5)
                    << s->name() << " k=" << k << " errors " << e[0] << " " << e[1];
            }
}

TEST(BlockWeights, FixedEpsilonIsScaleInvariant)
{
    // With the fixed epsilon of the papers tau / (beta + eps) has degree 0
    // in the data, so i_X (c alpha) = c i_X alpha for Z and TENO on every
    // block stencil (the Jiang-Shu multi-resolution weights are not: see
    // BlockLimiters.MultiResolutionWeightsAreNotScaleInvariant).
    const auto M = test::make_manifold(2, 24, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 5);
    const auto XS = M->space(1, Orientation::Twisted);
    const Form X = test::from_components(XS, test::flux_of(test::smooth_velocity(), 2), {4});
    const auto V = M->space(2, Orientation::Twisted);
    const Form a = test::from_components(V, square, {4});
    for (ExtrusionStencil st : stencils)
        for (Rule rule : {Rule::Z, Rule::Teno})
            for (Real c : {Real(1e-6), Real(3.7), Real(1e5)}) {
                const auto s = family(st, rule, true);
                const auto ip = InteriorProduct::create(XS, V, s);
                Form ac = a.copy();
                ac.scale(c);
                Form got = (*ip)(X, ac);
                const Form want = (*ip)(X, a);
                got.scale(1 / c);
                EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max()) << s->name() << " c=" << c;
            }
}

TEST(BlockWeights, UniformRatioUnderGlobalBounds)
{
    // With global ratio bounds the face ratio is alpha's own reconstruction
    // over the carrier's: exact for scale-invariant weights, now also on the
    // multi-resolution blocks with the Z weights (and TENO) and a fixed
    // epsilon (the tolerance covers the cancellation in carrier face values
    // next to the vacuum).
    const auto M = test::make_manifold(2, 24, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 5);
    const auto V = M->space(2, Orientation::Twisted);
    const Form X = test::from_components(M->space(1, Orientation::Twisted), test::flux_of(test::smooth_velocity(), 2),
                                         {4});
    const Form rho = test::from_components(V, step_density, {4});
    Form s = rho.copy();
    s.scale(3.7);
    for (ExtrusionStencil st : stencils)
        for (Rule rule : {Rule::Z, Rule::Teno})
            for (int vo : {2, 4}) {
                ExtrusionScheme::Options o;
                o.reconstruction = rule == Rule::Teno ? Reconstruction::TENO : Reconstruction::WENO;
                if (rule == Rule::Z) o.recon.weights = WenoWeights::Z;
                o.recon.epsilon_scale = EpsilonScale::Fixed;
                o.bound = FaceBound::Positive;
                o.ratio_bounds = RatioBounds::Global;
                o.velocity_order = vo;
                o.stencil = st;
                const auto sc = ExtrusionScheme::create(o);
                LieOptions lo;
                lo.mixing_ratio = {&rho, 0.0, 10.0};
                Form Lr = V->zeros(), Ls = V->zeros();
                LieDerivative::create(X, V, sc)->apply(rho, Lr);
                LieDerivative::create(X, V, sc, lo)->apply(s, Ls);
                Ls.axpy(-3.7, Lr);
                EXPECT_LT(Ls.norm_max(), 1e-8 * Lr.norm_max()) << sc->name();
            }
}

TEST(BlockWeights, FrozenLinearizationsAndContracts)
{
    // A(alpha) alpha = i_X alpha with the weights frozen at alpha; the
    // frozen operators, their transposes and the Lie derivative's Jacobian
    // keep their contracts; periodic and bounded, 1D to 3D (sectors in 3D
    // have eight candidates).
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (ExtrusionStencil st : stencils)
                for (Rule rule : {Rule::Z, Rule::Teno}) {
                    if (n == 3 && (rule == Rule::Z || st == ExtrusionStencil::Block)) continue;
                    const auto s = family(st, rule, false, 4);
                    const PetscInt N = st == ExtrusionStencil::Block ? (n == 1 ? 12 : 6) : (n == 1 ? 24 : n == 2 ? 12 : 10);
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
                        if (n == 2 && periodic) test::check_linear_contract(ip->linearization(X, a), what);
                    }
                    if (n == 2 && periodic)
                        for (int k = 0; k <= 2; ++k) {
                            const auto V = M->space(k, Orientation::Straight);
                            const Form a = test::random_form(V);
                            // The kinks of tau (|beta_i - beta_j|) lie close to these random states.
                            test::ContractOptions o;
                            o.second_taylor_step = 1e-7;
                            test::check_nonlinear_contract(*LieDerivative::create(X, V, s), a,
                                                           "k=" + std::to_string(k) + " Lie " + s->name(), o);
                        }
                }
}

TEST(BlockWeights, BoundedNearDiscontinuities)
{
    // A square of ones on zero, swept by a constant velocity: the face
    // values stay close to the upwind range for every stencil and rule
    // (sectors and TENO reject the candidates across the edges).
    for (ExtrusionStencil st : stencils)
        for (Rule rule : {Rule::JiangShu, Rule::Z, Rule::Teno}) {
            const auto s = family(st, rule);
            const auto M = test::make_manifold(2, 32, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                                               s->stencil_width());
            const auto XS = M->space(1, Orientation::Twisted);
            const Form X = XS->from_vector_field(
                [](std::span<const Real>, std::span<Real> v) {
                    v[0] = 1;
                    v[1] = 0.5;
                },
                FieldKind::NMinusOneForm, {2});
            const auto V = M->space(2, Orientation::Straight);
            const Form a = V->from_function(square, FieldKind::Components, {2});
            const Form up = (*InteriorProduct::create(XS, V, ExtrusionScheme::upwind()))(X, a);
            const Form got = (*InteriorProduct::create(XS, V, s))(X, a);
            const Real top = up.norm_max();
            EXPECT_LT(got.norm_max(), Real(1.1) * top) << s->name();
            PetscReal lo, ulo;
            VecMin(got.global_vec(), nullptr, &lo);
            VecMin(up.global_vec(), nullptr, &ulo);
            EXPECT_GT(lo, ulo - Real(0.1) * top) << s->name() << " (" << rule_name(rule) << ")";
        }
}

TEST(BlockWeights, SectorsConvergeIn3D)
{
    // Eight corner candidates around the central block in 3D: the central
    // block dominates on smooth data (4.2 from 10 to 20 cells, still rising).
    const auto s = family(ExtrusionStencil::Sector, Rule::Teno, false, 6);
    Real e[2];
    for (int g = 0; g < 2; ++g) {
        const auto M = test::make_manifold(3, PetscInt(10) << g, true, GridMapping::straight_on_primal(), 1,
                                           PETSC_COMM_WORLD, s->stencil_width());
        e[g] = error(M, 3, s, false);
    }
    EXPECT_GT(std::log2(e[0] / e[1]), 4.0) << s->name() << " errors " << e[0] << " " << e[1];
}
