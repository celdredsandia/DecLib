// TRiSK operators: R, W, Phi, the kinetic energy and the mass flux.
#include "common.hpp"
#include "mapped_common.hpp"
#include "stag/trisk.hpp"

using namespace declib;
using stag::AxisLayout;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};
const TriskWeights all_weights[] = {TriskWeights::Combinatorial, TriskWeights::Metric};
const PhiScheme all_phi[] = {PhiScheme::Combinatorial, PhiScheme::Metric, PhiScheme::Blended};

struct Case {
    std::string label;
    std::shared_ptr<const DiscreteManifold> M;
    bool periodic = false; // periodic along both axes
    bool rectilinear = true;
};

const char* weights_name(TriskWeights w) { return w == TriskWeights::Metric ? "metric" : "combinatorial"; }
const char* phi_name(PhiScheme p)
{
    return p == PhiScheme::Metric ? "metric" : (p == PhiScheme::Blended ? "blended" : "combinatorial");
}

// Rectilinear grids (periodic; box and channel with every wall layout; a
// stretched box with different cell counts and lengths) and mapped ones
// (a periodic perturbed map and an annulus sector with walls).
std::vector<Case> cases(const GridMapping& m)
{
    std::vector<Case> out;
    const std::string mn = test::mapping_name(m);
    out.push_back({mn + " periodic", test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {true, true, true}, m), true});
    for (AxisLayout l : test::bounded_layouts) {
        const PetscInt N = test::is_shifted(l) ? std::max<PetscInt>(8, stag::shifted_layout_min_cells) : 8;
        out.push_back({mn + " box " + test::layout_label(l),
                       test::make_box_manifold(2, {N, N, 1}, {1, 1, 1}, {false, false, true}, m, 1, {l, l, l})});
        out.push_back({mn + " channel " + test::layout_label(l),
                       test::make_box_manifold(2, {N, 8, 1}, {1, 1, 1}, {false, true, true}, m, 1, {l, l, l})});
    }
    out.push_back({mn + " stretched box",
                   test::make_box_manifold(2, {8, 12, 1}, {2.0, 0.7, 1}, {false, false, true}, m, 1,
                                           {AxisLayout::UniformDual, AxisLayout::UniformPrimal, AxisLayout::UniformPrimal})});
    const test::mapped::Perturbed pm{2};
    out.push_back({mn + " perturbed map",
                   test::mapped::analytic_manifold(2, {true, true, true}, [&](auto& o) {
                       o.map = pm.map();
                       o.jacobian = pm.jacobian();
                   }, {8, 8, 1}, m),
                   true, false});
    out.push_back({mn + " annulus",
                   test::mapped::analytic_manifold(2, {false, false, false}, [&](auto& o) {
                       o.map = test::mapped::polar(2);
                       test::mapped::annulus(2, o);
                   }, {8, 8, 1}, m),
                   false, false});
    return out;
}

// Zeros the values of a primal-hosted form on the walls (the essential
// condition of no flux, and u = 0 on the wall-crossing dual edges, with
// twisted_on_primal()).
void zero_walls(Form& f, const SpacePtr& primal_like)
{
    IS is = primal_like->boundary_indices(BoundaryRegion::all());
    VecISSet(f.global_vec(), is, 0.0);
    ISDestroy(&is);
}

bool mapping1(const DiscreteManifold& M) { return M.mapping().host(Orientation::Twisted) == Complex::Primal; }

// A random flux, with zero flux through the walls under twisted_on_primal().
Form random_flux(const DiscreteManifold& M, bool periodic)
{
    const auto T1 = M.space(1, Orientation::Twisted);
    Form F = test::random_form(T1);
    if (mapping1(M) && !periodic) zero_walls(F, T1);
    return F;
}

Real vsum(const Form& f)
{
    PetscScalar s;
    VecSum(f.global_vec(), &s);
    return s;
}

Real pair(const Form& a, const Form& b) { return (*TopologicalPairing::create(a.space_ptr()))(a, b); }

Form ones(const SpacePtr& V)
{
    Form f = V->zeros();
    VecSet(f.global_vec(), 1.0);
    return f;
}

Form measures(const SpacePtr& V)
{
    Form m = V->zeros();
    Vec v = detail::trisk_cell_measures(*V);
    VecCopy(v, m.global_vec());
    VecDestroy(&v);
    return m;
}

} // namespace

TEST(TriskR, KeepsMassAndSpreadsCellsByArea)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m))
            for (TriskWeights w : all_weights) {
                const std::string what = c.label + " " + weights_name(w);
                const auto R = TriskR::create(c.M->space(2, Orientation::Twisted), w);
                const Form h = test::random_form(R->domain());
                const Form Rh = (*R)(h);
                EXPECT_NEAR(vsum(Rh), vsum(h), 1e-11) << what;
                if (w == TriskWeights::Metric) {
                    // The areas of the twisted cells spread to those of the straight cells.
                    const Form r = (*R)(measures(R->domain()));
                    const Real tol = c.rectilinear ? 1e-13 : 1e-9;
                    EXPECT_LT(test::diff_max(r, measures(R->range())), tol) << what;
                }
            }
}

TEST(TriskR, MetricEqualsCombinatorialWithCentredDualVertices)
{
    const auto m = GridMapping::twisted_on_primal();
    for (bool periodic : {true, false}) {
        const auto M = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {periodic, periodic, true}, m);
        const auto V = M->space(2, Orientation::Twisted);
        const Form h = test::random_form(V);
        const Form a = (*TriskR::create(V, TriskWeights::Metric))(h);
        const Form b = (*TriskR::create(V, TriskWeights::Combinatorial))(h);
        EXPECT_LT(test::diff_max(a, b), 1e-14) << periodic;
    }
    // ... and differs on dual-uniform cells.
    const auto M = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {false, false, true}, m, 1,
                                           {AxisLayout::UniformDual, AxisLayout::UniformDual, AxisLayout::UniformDual});
    const auto V = M->space(2, Orientation::Twisted);
    const Form h = ones(V);
    EXPECT_GT(test::diff_max((*TriskR::create(V, TriskWeights::Metric))(h),
                             (*TriskR::create(V, TriskWeights::Combinatorial))(h)),
              1e-3);
}

TEST(TriskW, PotentialVorticityCompatibility)
{
    // d_S W F = R d_T F on every straight 2-cell, half and quarter cells included.
    for (const auto& m : mappings)
        for (const auto& c : cases(m))
            for (TriskWeights w : all_weights) {
                const std::string what = c.label + " " + weights_name(w);
                const auto W = TriskW::create(c.M->space(1, Orientation::Twisted), w);
                const auto R = TriskR::create(c.M->space(2, Orientation::Twisted), w);
                const Form F = random_flux(*c.M, c.periodic);
                const Form lhs = (*ExteriorDerivative::create(W->range()))((*W)(F));
                const Form rhs = (*R)((*ExteriorDerivative::create(W->domain()))(F));
                EXPECT_LT(test::diff_max(lhs, rhs), 1e-13) << what;
            }
}

TEST(TriskW, IsAntisymmetricInThePairing)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m))
            for (TriskWeights w : all_weights) {
                const std::string what = c.label + " " + weights_name(w);
                const auto W = TriskW::create(c.M->space(1, Orientation::Twisted), w);
                Form F = random_flux(*c.M, c.periodic);
                Form G = random_flux(*c.M, c.periodic);
                const Real a = pair((*W)(F), G);
                const Real b = pair((*W)(G), F);
                EXPECT_NEAR(a, -b, 1e-12) << what;
                EXPECT_NEAR(pair((*W)(F), F), 0.0, 1e-12) << what;
            }
}

TEST(TriskW, CombinatorialWeightsAreTheWhitneyProductWithOne)
{
    // R h~ = 1~ ^ h~ and W F~ = 1~ ^ F~ (WhitneyCup) for combinatorial
    // weights: on every grid with twisted_on_primal() (no-flux F), on periodic
    // grids with straight_on_primal() (its half dual cells are not Whitney cubes).
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            if (!c.rectilinear) continue;
            if (!mapping1(*c.M) && !c.periodic) continue;
            const auto T0 = c.M->space(0, Orientation::Twisted);
            const auto T1 = c.M->space(1, Orientation::Twisted);
            const auto T2 = c.M->space(2, Orientation::Twisted);
            const Form one = ones(T0);
            const Form h = test::random_form(T2);
            const Form F = random_flux(*c.M, c.periodic);
            const auto w2 = Wedge::create(T0, T2, WhitneyCup::create());
            const auto w1 = Wedge::create(T0, T1, WhitneyCup::create());
            EXPECT_LT(test::diff_max((*TriskR::create(T2, TriskWeights::Combinatorial))(h), (*w2)(one, h)), 1e-14)
                << c.label;
            EXPECT_LT(test::diff_max((*TriskW::create(T1, TriskWeights::Combinatorial))(F), (*w1)(one, F)), 1e-14)
                << c.label;
        }
}

TEST(TriskHalfCellFlux, CorrectsFlowAlongWalls)
{
    // W of a flow along a wall misses half of its value on the edges normal to
    // the wall that leave its half cells. P^+ W P is exact there for a uniform
    // flow, and on uniform cells for a flow that varies linearly with the
    // distance from the wall. (With the shifted layouts W itself is not exact
    // on the next edges, from which P^+ extrapolates.)
    for (AxisLayout l : {AxisLayout::UniformPrimal, AxisLayout::UniformDual})
        for (Real shear : {0.0, 0.9}) {
            if (shear != 0 && l != AxisLayout::UniformPrimal) continue;
            const std::string what = test::layout_label(l) + " shear " + std::to_string(shear);
            const auto M = test::make_box_manifold(2, {8, 8, 1}, {1.6, 1, 1}, {false, true, true},
                                                   GridMapping::straight_on_primal(), 1, {l, l, l});
            const auto T1 = M->space(1, Orientation::Twisted);
            const auto S1 = M->space(1, Orientation::Straight);
            const Form F = T1->from_function([=](auto x, auto v) { v[0] = 0, v[1] = 0.7 + shear * x[0]; },
                                             FieldKind::NMinusOneForm);
            const Form want = S1->from_function([=](auto x, auto v) { v[0] = -0.7 - shear * x[0], v[1] = 0; },
                                                FieldKind::OneForm);
            const auto W = TriskW::create(T1);
            const OpPtr P = TriskHalfCellFlux::correction(T1);
            EXPECT_GT(test::diff_max((*W)(F), want), 0.02) << what;
            EXPECT_LT(test::diff_max((*P)(F), F), 1e-15) << what; // no divergence
            EXPECT_LT(test::diff_max((*P->pairing_adjoint())((*W)((*P)(F))), want), 1e-14) << what;
        }
}

TEST(TriskHalfCellFlux, KeepsUniformPotentialVorticityAwayFromTheWall)
{
    // d W P F = R d F but for the four straight cells next to each wall.
    const auto M = test::make_box_manifold(2, {12, 8, 1}, {1.2, 1, 1}, {false, true, true},
                                           GridMapping::straight_on_primal(), 1);
    const auto T1 = M->space(1, Orientation::Twisted);
    const auto T2 = M->space(2, Orientation::Twisted);
    const auto W = TriskW::create(T1);
    const OpPtr P = TriskHalfCellFlux::correction(T1);
    const Form F = test::random_form(T1);
    Form r = (*ExteriorDerivative::create(W->range()))((*W)((*P)(F)));
    const Form want = (*TriskR::create(T2))((*ExteriorDerivative::create(T1))(F));
    r.axpy(-1, want);
    EXPECT_GT(r.norm_max(), 1e-3);
    const Form inside = r.space().from_function([](auto x, auto v) { v[0] = x[0] > 0.4 && x[0] < 0.8 ? 1 : 0; });
    Vec prod;
    DECLIB_PETSC(VecDuplicate(r.global_vec(), &prod));
    DECLIB_PETSC(VecPointwiseMult(prod, r.global_vec(), inside.global_vec()));
    PetscReal m = 0;
    DECLIB_PETSC(VecNorm(prod, NORM_INFINITY, &m));
    DECLIB_PETSC(VecDestroy(&prod));
    EXPECT_GT(inside.norm_max(), 1e-3);
    EXPECT_LT(m, 1e-14);
}

TEST(TriskHalfCellFlux, KeepsTheIdentitiesOfW)
{
    const GridMapping m = GridMapping::straight_on_primal();
    for (const auto& c : cases(m))
        for (TriskWeights w : all_weights) {
            const std::string what = c.label + " " + weights_name(w);
            const auto T1 = c.M->space(1, Orientation::Twisted);
            const auto T2 = c.M->space(2, Orientation::Twisted);
            const auto W = TriskW::create(T1, w);
            const OpPtr P = TriskHalfCellFlux::correction(T1), Pt = P->pairing_adjoint();
            const auto dS = ExteriorDerivative::create(W->range());
            const Form F = test::random_form(T1), G = test::random_form(T1);
            const Form PF = (*P)(F), y = (*W)(PF);
            // Antisymmetric, and the adjoint adds a gradient: the vorticity tendency is that of W P F.
            const Real a = pair((*Pt)(y), G), b = pair((*Pt)((*W)((*P)(G))), F);
            EXPECT_NEAR(a, -b, 1e-12 * (1 + std::abs(a))) << what;
            EXPECT_LT(test::diff_max((*dS)((*Pt)(y)), (*dS)(y)), 1e-12) << what;
            const auto dT = ExteriorDerivative::create(T1);
            const Form D = (*dT)(F);
            if (c.periodic) {
                EXPECT_LT(test::diff_max(PF, F), 1e-15) << what;
                continue;
            }
            EXPECT_GT(test::diff_max(PF, F), 1e-3) << what;
            // Mass is not made: the sum of the outflows stays zero without flux data.
            EXPECT_NEAR(vsum((*dT)(PF)), 0, 1e-12) << what;
            // A flux without outflow from the boundary cells is not changed (the curl of a stream function).
            const Form psi = test::random_form(c.M->space(0, Orientation::Twisted));
            const Form curl = (*ExteriorDerivative::create(psi.space_ptr()))(psi);
            EXPECT_LT(test::diff_max((*P)(curl), curl), 1e-12) << what;
        }
}

TEST(TriskPhi, IntegratesToThePairing)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m))
            for (PhiScheme p : all_phi) {
                const std::string what = c.label + " " + phi_name(p);
                const auto Phi = TriskPhi::create(c.M->space(1, Orientation::Straight), p);
                const Form u = test::random_form(Phi->left());
                const Form y = test::random_form(Phi->right());
                EXPECT_NEAR(vsum((*Phi)(u, y)), pair(u, y), 1e-12) << what;
            }
}

TEST(TriskPhi, CombinatorialWeightsAreTheAdjointCup)
{
    for (const auto& m : mappings) {
        const auto c = cases(m).front(); // periodic
        const auto S1 = c.M->space(1, Orientation::Straight);
        const auto T1 = c.M->space(1, Orientation::Twisted);
        const Form u = test::random_form(S1);
        const Form y = test::random_form(T1);
        const auto cup = Wedge::create(S1, T1, AdjointCup::create());
        EXPECT_LT(test::diff_max((*TriskPhi::create(S1))(u, y), (*cup)(u, y)), 1e-14) << c.label;
    }
}

TEST(KineticEnergy, IsPositiveAndSumsToHalfTheEnergyNorm)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            if (!c.rectilinear) continue;
            for (PhiScheme p : all_phi) {
                const std::string what = c.label + " " + phi_name(p);
                const auto K = KineticEnergy::create(c.M->space(1, Orientation::Straight), p);
                const Form u = test::random_form(K->domain());
                const Form k = (*K)(u);
                Real kmin;
                VecMin(k.global_vec(), nullptr, &kmin);
                EXPECT_GE(kmin, -1e-15) << what;
                EXPECT_NEAR(vsum(k), 0.5 * pair(u, (*K->star())(u)), 1e-12) << what;
                // Quadratic: K(u + v) = K(u) + J(u) v + K(v).
                const Form v = test::random_form(K->domain());
                Form uv = u.copy();
                uv.axpy(1, v);
                Form expect = (*K)(uv);
                expect.axpy(-1, k);
                expect.axpy(-1, (*K)(v));
                EXPECT_LT(test::diff_max((*K->jacobian(u))(v), expect), 1e-13) << what;
            }
        }
}

TEST(MassFlux, IsTheDerivativeOfTheKineticEnergy)
{
    // sum (h / |c|) J_K(u) v = <v, F(h, u)> for every Hodge star, so that the
    // shallow water energy is conserved.
    for (const auto& m : mappings)
        for (const auto& c : cases(m))
            for (PhiScheme p : all_phi)
                for (bool galerkin : {false, true}) {
                    if (!c.rectilinear && !galerkin) continue; // the diagonal star needs an orthogonal grid
                    const std::string what = c.label + " " + phi_name(p) + (galerkin ? " galerkin" : " diagonal");
                    const auto S1 = c.M->space(1, Orientation::Straight);
                    OpPtr star = galerkin ? OpPtr(HodgeStar::create(S1, HodgeOptions::galerkin())) : nullptr;
                    const auto K = KineticEnergy::create(S1, p, star);
                    const auto F = MassFlux::create(S1, p, star);
                    const auto T2 = F->left();
                    const Form h = test::random_form(T2);
                    const Form u = test::random_form(S1);
                    const Form v = test::random_form(S1);
                    Form depth = T2->zeros();
                    VecPointwiseDivide(depth.global_vec(), h.global_vec(), measures(T2).global_vec());
                    // Round-off relative to the terms of the sum (Cauchy-Schwarz bound).
                    const Form jv = (*K->jacobian(u))(v);
                    const Real lhs = test::dot(depth, jv);
                    const Real scale = std::sqrt(test::dot(depth, depth) * test::dot(jv, jv));
                    EXPECT_NEAR(lhs, pair(v, (*F)(h, u)), 1e-12 * (1 + scale)) << what;
                }
}

TEST(MassFlux, ConstantDepthGivesDepthTimesStar)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            if (!c.rectilinear) continue;
            for (PhiScheme p : all_phi) {
                const auto S1 = c.M->space(1, Orientation::Straight);
                const auto F = MassFlux::create(S1, p);
                Form h = measures(F->left());
                h.scale(2.5);
                const Form u = test::random_form(S1);
                Form expect = (*F->star())(u);
                expect.scale(2.5);
                EXPECT_LT(test::diff_max((*F)(h, u), expect), 1e-13) << c.label << " " << phi_name(p);
                Form he = F->range()->zeros();
                F->edge_depth(h, he);
                Real lo, hi;
                VecMin(he.global_vec(), nullptr, &lo);
                VecMax(he.global_vec(), nullptr, &hi);
                EXPECT_NEAR(lo, 2.5, 1e-13) << c.label;
                EXPECT_NEAR(hi, 2.5, 1e-13) << c.label;
            }
        }
}

TEST(Trisk, PotentialVorticity)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            const auto R = TriskR::create(c.M->space(2, Orientation::Twisted));
            Form h = measures(R->domain());
            const Form noise = test::random_form(R->domain());
            h.axpy(0.1 * 1e-3, noise);
            const Form eta = test::random_form(R->range());
            const Form q = trisk_potential_vorticity(eta, h, *R);
            EXPECT_TRUE(q.space().same_type_as(*c.M->space(0, Orientation::Twisted)));
            Form qrh = R->range()->zeros();
            VecPointwiseMult(qrh.global_vec(), q.global_vec(), (*R)(h).global_vec());
            EXPECT_NEAR(vsum(qrh), vsum(eta), 1e-10) << c.label;
            // q = 1 when eta = R h.
            const Form q1 = trisk_potential_vorticity((*R)(h), h, *R);
            EXPECT_LT(test::diff_max(q1, ones(q1.space_ptr())), 1e-14) << c.label;
        }
}

TEST(Trisk, Validation)
{
    const auto m = GridMapping::straight_on_primal();
    for (int n : {1, 3}) {
        const auto M = test::make_manifold(n, 4, true, m);
        EXPECT_THROW((void)TriskR::create(M->space(n == 1 ? 1 : 2, Orientation::Twisted)), TypeError) << n;
        EXPECT_THROW((void)TriskW::create(M->space(1, Orientation::Twisted)), TypeError) << n;
        EXPECT_THROW((void)KineticEnergy::create(M->space(1, Orientation::Straight)), TypeError) << n;
    }
    const auto M = test::make_manifold(2, 4, true, m);
    EXPECT_THROW((void)TriskR::create(M->space(2, Orientation::Straight)), TypeError);
    EXPECT_THROW((void)TriskW::create(M->space(1, Orientation::Straight)), TypeError);
    EXPECT_THROW((void)TriskHalfCellFlux::create(M->space(2, Orientation::Straight)), TypeError);
    EXPECT_THROW((void)TriskHalfCellFlux::create(M->space(1, Orientation::Twisted)), TypeError);
    EXPECT_THROW((void)TriskHalfCellFlux::correction(M->space(2, Orientation::Twisted)), TypeError);
    // Three edges inward from a boundary.
    const auto thin = test::make_box_manifold(2, {2, 8, 1}, {1, 1, 1}, {false, true, true});
    EXPECT_THROW((void)TriskHalfCellFlux::create(thin->space(2, Orientation::Twisted)), TypeError);
    // Under twisted_on_primal() no twisted cell is cut.
    const auto M1 = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {false, false, true}, GridMapping::twisted_on_primal(), 1);
    EXPECT_THROW((void)TriskHalfCellFlux::create(M1->space(2, Orientation::Twisted)), TypeError);
    EXPECT_THROW((void)TriskPhi::create(M->space(1, Orientation::Twisted)), TypeError);
    EXPECT_THROW((void)MassFlux::create(M->space(FormType{1, Orientation::Straight, Bundle::trivial(2)})), TypeError);
    // A Hodge star between the wrong spaces.
    EXPECT_THROW((void)KineticEnergy::create(M->space(1, Orientation::Straight), PhiScheme::Combinatorial,
                                             HodgeStar::create(M->space(1, Orientation::Twisted))),
                 TypeError);
    // Metric weights need dual vertices at the reference centres.
    const test::mapped::Perturbed pm{2};
    const auto B = test::mapped::analytic_manifold(2, {true, true, true}, [&](auto& o) {
        o.map = pm.map();
        o.dual_placement = DualPlacement::Barycentric;
    }, {8, 8, 1});
    EXPECT_THROW((void)TriskR::create(B->space(2, Orientation::Twisted)), TypeError);
    EXPECT_NO_THROW((void)TriskR::create(B->space(2, Orientation::Twisted), TriskWeights::Combinatorial));
    // Operators check their arguments.
    const auto R = TriskR::create(M->space(2, Orientation::Twisted));
    Form wrong = M->space(2, Orientation::Straight)->zeros();
    Form out = R->range()->zeros();
    EXPECT_THROW(R->apply(wrong, out), TypeError);
    const auto Phi = TriskPhi::create(M->space(1, Orientation::Straight));
    const Form u = M->space(1, Orientation::Straight)->zeros();
    EXPECT_THROW((void)(*Phi)(u, u), TypeError);
}
