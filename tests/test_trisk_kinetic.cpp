// TRiSK kinetic energies that control the Hollingsworth instability:
// Gassmann's blended Phi, the Hollingsworth (HKRB) energy and sums of
// energies of mapped velocities (PhiScheme::Custom).
#include "common.hpp"
#include "mapped_common.hpp"

#include <cmath>

using namespace declib;
using stag::AxisLayout;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

struct Case {
    std::string label;
    std::shared_ptr<const DiscreteManifold> M;
    bool rectilinear = true;
};

std::vector<Case> cases(const GridMapping& m)
{
    std::vector<Case> out;
    const std::string mn = test::mapping_name(m);
    out.push_back({mn + " periodic", test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {true, true, true}, m)});
    out.push_back({mn + " box", test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {false, false, true}, m)});
    out.push_back({mn + " channel", test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {true, false, true}, m)});
    out.push_back({mn + " stretched box",
                   test::make_box_manifold(2, {8, 12, 1}, {2.0, 0.7, 1}, {false, false, true}, m, 1,
                                           {AxisLayout::UniformDual, AxisLayout::UniformPrimal, AxisLayout::UniformPrimal})});
    const test::mapped::Perturbed pm{2};
    out.push_back({mn + " perturbed map",
                   test::mapped::analytic_manifold(2, {true, true, true}, [&](auto& o) {
                       o.map = pm.map();
                       o.jacobian = pm.jacobian();
                   }, {8, 8, 1}, m),
                   false});
    return out;
}

Real vsum(const Form& f)
{
    PetscScalar s;
    VecSum(f.global_vec(), &s);
    return PetscRealPart(s);
}

Real vmin(const Form& f)
{
    Real v;
    VecMin(f.global_vec(), nullptr, &v);
    return v;
}

Real pair(const Form& a, const Form& b) { return (*TopologicalPairing::create(a.space_ptr()))(a, b); }

Form depth_of(const Form& h)
{
    Form d = h.space().zeros();
    const Form meas = trisk_cell_measures(h.space_ptr());
    VecPointwiseDivide(d.global_vec(), h.global_vec(), meas.global_vec());
    return d;
}

// A non-symmetric map of the straight 1-forms: W star.
OpPtr w_star(const DiscreteManifold& M)
{
    return TriskW::create(M.space(1, Orientation::Twisted)) *
           HodgeStar::create(M.space(1, Orientation::Straight), HodgeOptions::galerkin());
}

PhiOptions custom_of(const DiscreteManifold& M)
{
    PhiOptions o(PhiScheme::Custom);
    o.terms = {{0.5, nullptr}, {0.25, w_star(M)}};
    return o;
}

// The schemes of a case: every scheme, with the stars they accept.
struct Scheme {
    PhiOptions options;
    std::string name;
};
std::vector<Scheme> schemes(const DiscreteManifold& M)
{
    PhiOptions blend(PhiScheme::Blended);
    blend.blend = 0.625;
    PhiOptions hkrb(PhiScheme::Hollingsworth);
    hkrb.cross_weight = 1.0 / 3.0;
    return {{PhiScheme::Blended, "blended"},
            {blend, "blended 0.625"},
            {PhiScheme::Hollingsworth, "hollingsworth"},
            {hkrb, "hollingsworth 1/3"},
            {custom_of(M), "custom"}};
}

// The diagonal star on rectilinear grids, the Galerkin star on maps.
OpPtr star_of(const Case& c)
{
    return c.rectilinear ? nullptr
                         : OpPtr(HodgeStar::create(c.M->space(1, Orientation::Straight), HodgeOptions::galerkin()));
}

} // namespace

TEST(KineticEnergyVariants, BlendedIsLinearInTheBlend)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            const auto S1 = c.M->space(1, Orientation::Straight);
            const Form u = test::random_form(S1);
            PhiOptions o(PhiScheme::Blended);
            o.blend = 1;
            const OpPtr star = star_of(c);
            const Form k1 = (*KineticEnergy::create(S1, o, star))(u);
            EXPECT_LT(test::diff_max(k1, (*KineticEnergy::create(S1, PhiScheme::Combinatorial, star))(u)), 1e-14)
                << c.label;
            o.blend = 0;
            const Form k0 = (*KineticEnergy::create(S1, o, star))(u);
            o.blend = 0.3;
            Form expect = k1.copy();
            expect.scale(0.3);
            expect.axpy(0.7, k0);
            EXPECT_LT(test::diff_max((*KineticEnergy::create(S1, o, star))(u), expect), 1e-14) << c.label;
        }
}

TEST(KineticEnergyVariants, UniformFlowOnAUniformGrid)
{
    // A uniform flow has K = 1/2 |U|^2 |c| in every cell, for every scheme
    // (the cross average of a uniform flow is the flow).
    for (const auto& m : mappings) {
        const auto M = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {true, true, true}, m);
        const auto S1 = M->space(1, Orientation::Straight);
        const Form u = S1->from_function([](std::span<const Real>, std::span<Scalar> v) {
            v[0] = 0.8;
            v[1] = -0.6;
        }, FieldKind::OneForm);
        const Form meas = trisk_cell_measures(M->space(2, Orientation::Twisted));
        Form expect = meas.copy();
        expect.scale(0.5);
        for (const auto& s : schemes(*M)) {
            if (s.options.scheme == PhiScheme::Custom) continue;
            EXPECT_LT(test::diff_max((*KineticEnergy::create(S1, s.options))(u), expect), 1e-14)
                << test::mapping_name(m) << " " << s.name;
        }
    }
}

TEST(KineticEnergyVariants, HollingsworthAveragesAcrossTheFlow)
{
    // u = cos(2 pi y / (4 dy)) dx: the cross average of the edges one row
    // away on either side across the flow is zero, so K = (1 - beta) K_comb
    // cell by cell; an average along the flow would keep u (K = K_comb).
    // Same for v along y.
    for (const auto& m : mappings)
        for (int axis : {0, 1})
            for (Real beta : {0.25, 1.0 / 3.0}) {
                const auto M = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {true, true, true}, m);
                const auto S1 = M->space(1, Orientation::Straight);
                const Form u = S1->from_function([axis](std::span<const Real> x, std::span<Scalar> v) {
                    v[axis] = std::cos(2 * M_PI * x[1 - axis] / 0.5);
                    v[1 - axis] = 0;
                }, FieldKind::OneForm);
                Form expect = (*KineticEnergy::create(S1))(u);
                expect.scale(1 - beta);
                PhiOptions o(PhiScheme::Hollingsworth);
                o.cross_weight = beta;
                const Form k = (*KineticEnergy::create(S1, o))(u);
                EXPECT_GT(vsum(expect), 0.1) << test::mapping_name(m);
                EXPECT_LT(test::diff_max(k, expect), 1e-14) << test::mapping_name(m) << " axis " << axis;
            }
}

TEST(KineticEnergyVariants, HollingsworthEnergyNormSmoothsAcrossTheFlow)
{
    // On a uniform periodic grid sum K = (1 - beta + beta cos^2 k dy) 1/2 <u, star u>
    // for a single transverse mode cos(k y) dx.
    for (const auto& m : mappings) {
        const auto M = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {true, true, true}, m);
        const auto S1 = M->space(1, Orientation::Straight);
        const auto K = KineticEnergy::create(S1, PhiScheme::Hollingsworth);
        const Real beta = PhiOptions().cross_weight;
        for (int n : {1, 2, 3}) {
            const Real k = 2 * M_PI * n;
            const Form u = S1->from_function([k](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = std::cos(k * x[1]);
                v[1] = 0;
            }, FieldKind::OneForm);
            const Real full = 0.5 * pair(u, (*K->star())(u));
            const Real c = std::cos(k / 8);
            EXPECT_NEAR(vsum((*K)(u)), (1 - beta + beta * c * c) * full, 1e-13) << test::mapping_name(m) << " " << n;
        }
    }
}

TEST(KineticEnergyVariants, CustomIsTheWeightedSumOfMappedEnergies)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            const auto S1 = c.M->space(1, Orientation::Straight);
            const OpPtr A = w_star(*c.M);
            const Form u = test::random_form(S1);
            const OpPtr star = star_of(c);
            const auto K0 = KineticEnergy::create(S1, PhiScheme::Combinatorial, star);
            Form expect = (*K0)(u);
            expect.scale(0.5);
            expect.axpy(0.25, (*K0)((*A)(u)));
            EXPECT_LT(test::diff_max((*KineticEnergy::create(S1, custom_of(*c.M), star))(u), expect), 1e-13)
                << c.label;
            PhiOptions one(PhiScheme::Custom);
            one.terms = {{1, nullptr}};
            EXPECT_LT(test::diff_max((*KineticEnergy::create(S1, one, star))(u), (*K0)(u)), 1e-14) << c.label;
        }
}

TEST(KineticEnergyVariants, IsPositiveQuadraticWithItsJacobian)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            if (!c.rectilinear) continue;
            const auto S1 = c.M->space(1, Orientation::Straight);
            for (const auto& s : schemes(*c.M)) {
                const std::string what = c.label + " " + s.name;
                const auto K = KineticEnergy::create(S1, s.options);
                EXPECT_EQ(K->scheme(), s.options.scheme) << what;
                const Form u = test::random_form(S1);
                const Form k = (*K)(u);
                EXPECT_GE(vmin(k), -1e-15) << what;
                if (s.options.scheme == PhiScheme::Blended)
                    EXPECT_NEAR(vsum(k), 0.5 * pair(u, (*K->star())(u)), 1e-12) << what;
                const Form v = test::random_form(S1);
                Form uv = u.copy();
                uv.axpy(1, v);
                Form expect = (*K)(uv);
                expect.axpy(-1, k);
                expect.axpy(-1, (*K)(v));
                const OpPtr J = K->jacobian(u);
                EXPECT_LT(test::diff_max((*J)(v), expect), 1e-13) << what;
                const Form w = test::random_form(K->range());
                Form jtw = S1->zeros();
                J->apply_transpose(w, jtw);
                EXPECT_NEAR(test::dot(w, (*J)(v)), test::dot(jtw, v), 1e-12) << what;
            }
        }
}

TEST(MassFluxVariants, IsTheDerivativeOfTheKineticEnergy)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m))
            for (const auto& s : schemes(*c.M))
                for (bool galerkin : {false, true}) {
                    if (!c.rectilinear && !galerkin) continue; // the diagonal star needs an orthogonal grid
                    if (galerkin && s.options.scheme == PhiScheme::Hollingsworth) continue;
                    const std::string what = c.label + " " + s.name + (galerkin ? " galerkin" : " diagonal");
                    const auto S1 = c.M->space(1, Orientation::Straight);
                    OpPtr star = galerkin ? OpPtr(HodgeStar::create(S1, HodgeOptions::galerkin())) : nullptr;
                    const auto K = KineticEnergy::create(S1, s.options, star);
                    const auto F = MassFlux::create(S1, s.options, star);
                    EXPECT_EQ(F->scheme(), s.options.scheme) << what;
                    const auto T2 = F->left();
                    const Form h = test::random_form(T2);
                    const Form u = test::random_form(S1);
                    const Form v = test::random_form(S1);
                    const Form d = depth_of(h), jv = (*K->jacobian(u))(v);
                    const Real lhs = test::dot(d, jv);
                    const Real scale = std::sqrt(test::dot(d, d) * test::dot(jv, jv));
                    EXPECT_NEAR(lhs, pair(v, (*F)(h, u)), 1e-12 * (1 + scale)) << what;
                    // The fixed-argument operators and their transposes.
                    const Form w = test::random_form(F->range());
                    const OpPtr L = F->fix_left(h), R = F->fix_right(u);
                    EXPECT_LT(test::diff_max((*L)(u), (*F)(h, u)), 1e-13) << what;
                    EXPECT_LT(test::diff_max((*R)(h), (*F)(h, u)), 1e-13) << what;
                    Form lt = S1->zeros(), rt = T2->zeros();
                    L->apply_transpose(w, lt);
                    R->apply_transpose(w, rt);
                    // Round-off relative to the terms of the sums (Cauchy-Schwarz bound).
                    const Form lv = (*L)(v), rh = (*R)(h);
                    const Real ww = std::sqrt(test::dot(w, w));
                    EXPECT_NEAR(test::dot(w, lv), test::dot(lt, v), 1e-12 * (1 + ww * std::sqrt(test::dot(lv, lv))))
                        << what;
                    EXPECT_NEAR(test::dot(w, rh), test::dot(rt, h), 1e-12 * (1 + ww * std::sqrt(test::dot(rh, rh))))
                        << what;
                }
}

TEST(MassFluxVariants, ConstantDepthOfHollingsworth)
{
    // A constant depth h0 gives h0 (2/3 star u + 1/3 A^dagger star A u): the
    // flux of a uniform flow is h0 star u.
    for (const auto& m : mappings) {
        const auto M = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {true, true, true}, m);
        const auto S1 = M->space(1, Orientation::Straight);
        const auto F = MassFlux::create(S1, PhiScheme::Hollingsworth);
        Form h = trisk_cell_measures(F->left());
        h.scale(2.5);
        const Form u = S1->from_function([](std::span<const Real>, std::span<Scalar> v) {
            v[0] = 0.8;
            v[1] = -0.6;
        }, FieldKind::OneForm);
        Form expect = (*F->star())(u);
        expect.scale(2.5);
        EXPECT_LT(test::diff_max((*F)(h, u), expect), 1e-13) << test::mapping_name(m);
    }
}

TEST(KineticEnergyVariants, Validation)
{
    const auto M = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {true, true, true},
                                           GridMapping::straight_on_primal());
    const auto S1 = M->space(1, Orientation::Straight);
    EXPECT_THROW((void)TriskPhi::create(S1, PhiScheme::Hollingsworth), TypeError);
    EXPECT_THROW((void)TriskPhi::create(S1, custom_of(*M)), TypeError);
    EXPECT_NO_THROW((void)TriskPhi::create(S1, PhiScheme::Blended));
    PhiOptions bad(PhiScheme::Blended);
    bad.blend = 1.5;
    EXPECT_THROW((void)KineticEnergy::create(S1, bad), TypeError);
    EXPECT_THROW((void)MassFluxRatio::create(trisk_cell_measures(M->space(2, Orientation::Twisted)),
                                             M->space(1, Orientation::Twisted)->zeros(),
                                             MassFluxRatioOptions{.phi = bad}),
                 TypeError);
    // Hollingsworth scales by the diagonal star.
    EXPECT_THROW((void)MassFlux::create(S1, PhiScheme::Hollingsworth, HodgeStar::create(S1, HodgeOptions::galerkin())),
                 TypeError);
    PhiOptions hb(PhiScheme::Hollingsworth);
    hb.cross_weight = -0.1;
    EXPECT_THROW((void)KineticEnergy::create(S1, hb), TypeError);
    PhiOptions c(PhiScheme::Custom);
    EXPECT_THROW((void)KineticEnergy::create(S1, c), TypeError); // no terms
    c.terms = {{-1, nullptr}};
    EXPECT_THROW((void)KineticEnergy::create(S1, c), TypeError);
    c.terms = {{1, HodgeStar::create(S1)}}; // straight to twisted
    EXPECT_THROW((void)MassFlux::create(S1, c), TypeError);
}
