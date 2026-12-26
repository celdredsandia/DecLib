// TRiSK PV flux Q: coefficients, wall rules, centred, APVM and WENO edge values.
#include "common.hpp"
#include "mapped_common.hpp"
#include "stag/trisk_weno.hpp"

#include <random>

using namespace declib;
using stag::AxisLayout;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};
const QScheme schemes[] = {QScheme::EnergyConserving, QScheme::Accurate};
const QWallRule rules[] = {QWallRule::BoundaryData, QWallRule::LoopMean, QWallRule::Plain};
const QEdgeReconstruction edges[] = {QEdgeReconstruction::Centered, QEdgeReconstruction::Apvm,
                                     QEdgeReconstruction::Weno};

const char* scheme_name(QScheme s) { return s == QScheme::EnergyConserving ? "energy" : "accurate"; }
const char* rule_name(QWallRule r)
{
    return r == QWallRule::BoundaryData ? "boundary-data" : (r == QWallRule::LoopMean ? "loop-mean" : "plain");
}
const char* edge_name(QEdgeReconstruction e)
{
    return e == QEdgeReconstruction::Centered ? "centered" : (e == QEdgeReconstruction::Apvm ? "apvm" : "weno");
}

struct Case {
    std::string label;
    std::shared_ptr<const DiscreteManifold> M;
    bool periodic = false;
    bool rectilinear = true;
};

// Periodic, box, channel (both directions), a stretched box, a perturbed
// periodic map and an annulus sector; stencil width 3 for WENO5, at least
// 4 cells per rank on 4 ranks.
std::vector<Case> cases(const GridMapping& m)
{
    std::vector<Case> out;
    const std::string mn = test::mapping_name(m);
    out.push_back({mn + " periodic", test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {true, true, true}, m, 3), true});
    out.push_back({mn + " box", test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {false, false, true}, m, 3)});
    out.push_back({mn + " channel x", test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {true, false, true}, m, 3)});
    out.push_back({mn + " channel y", test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {false, true, true}, m, 3)});
    out.push_back({mn + " stretched box",
                   test::make_box_manifold(2, {12, 16, 1}, {2.0, 0.7, 1}, {false, false, true}, m, 3,
                                           {AxisLayout::UniformDual, AxisLayout::UniformPrimal, AxisLayout::UniformPrimal})});
    const test::mapped::Perturbed pm{2};
    out.push_back({mn + " perturbed map",
                   test::mapped::analytic_manifold(2, {true, true, true}, [&](auto& o) {
                       o.map = pm.map();
                       o.jacobian = pm.jacobian();
                   }, {12, 12, 1}, m, 3),
                   true, false});
    out.push_back({mn + " annulus",
                   test::mapped::analytic_manifold(2, {false, false, false}, [&](auto& o) {
                       o.map = test::mapped::polar(2);
                       test::mapped::annulus(2, o);
                   }, {12, 12, 1}, m, 3),
                   false, false});
    return out;
}

bool mapping1(const DiscreteManifold& M) { return M.mapping().host(Orientation::Twisted) == Complex::Primal; }

// The primal-hosted space of straight and twisted 1-forms (walls are its boundary).
SpacePtr primal_edges(const DiscreteManifold& M)
{
    return M.space(1, mapping1(M) ? Orientation::Twisted : Orientation::Straight);
}

void zero_walls(Form& f, const DiscreteManifold& M)
{
    IS is = primal_edges(M)->boundary_indices(BoundaryRegion::all());
    VecISSet(f.global_vec(), is, 0.0);
    ISDestroy(&is);
}

// A random flux, with zero flux through the walls under twisted_on_primal().
Form random_flux(const DiscreteManifold& M, bool periodic)
{
    Form F = test::random_form(M.space(1, Orientation::Twisted));
    if (mapping1(M) && !periodic) zero_walls(F, M);
    return F;
}

Real vsum(const Form& f)
{
    PetscScalar s;
    VecSum(f.global_vec(), &s);
    return s;
}

Real pair(const Form& a, const Form& b) { return (*TopologicalPairing::create(a.space_ptr()))(a, b); }

bool has_walls(const DiscreteManifold& M)
{
    IS is = nullptr;
    try {
        is = primal_edges(M)->boundary_indices(BoundaryRegion::all());
    } catch (const Error&) {
        return false; // periodic in every direction
    }
    PetscInt n = 0;
    ISGetSize(is, &n);
    ISDestroy(&is);
    return n > 0;
}

// Boundary data of q at the wall-edge midpoints (straight_on_primal with
// walls; elsewhere q has none).
void set_boundary(Form& q, const FormFunction& qb)
{
    const DiscreteManifold& M = q.space().manifold();
    if (!mapping1(M) && has_walls(M)) q.set_boundary_values(BoundaryRegion::all(), qb);
}

// A potential vorticity: smooth plus random, with boundary data `qb`.
Form random_pv(const DiscreteManifold& M, const FormFunction& qb)
{
    const auto T0 = M.space(0, Orientation::Twisted);
    Form q = T0->from_function([](auto x, auto v) { v[0] = 1 + 0.5 * std::sin(3 * x[0]) * std::cos(2 * x[1]); });
    q.axpy(0.1, test::random_form(T0));
    set_boundary(q, qb);
    return q;
}

std::shared_ptr<const TriskQ> make_q(const DiscreteManifold& M, QScheme s, QWallRule r, QEdgeReconstruction e,
                                     const Form* u, TriskWeights w = TriskWeights::Metric,
                                     QWenoUpwind up = QWenoUpwind::Sign)
{
    TriskQOptions o;
    o.weno_upwind = up;
    o.scheme = s;
    o.wall_rule = r;
    o.edge = e;
    o.weights = w;
    o.velocity = u;
    // The diagonal star needs an orthogonal geometry.
    if (!M.geometry().is_orthogonal()) o.star = HodgeStar::create(M.space(1, Orientation::Straight), HodgeOptions::galerkin());
    return TriskQ::create(M.space(1, Orientation::Twisted), o);
}

Form velocity(const DiscreteManifold& M)
{
    const auto S1 = M.space(1, Orientation::Straight);
    Form u = S1->from_vector_field([](auto x, auto v) {
        v[0] = 0.6 + 0.3 * std::sin(2 * x[1]);
        v[1] = -0.4 + 0.2 * std::cos(3 * x[0]);
    }, FieldKind::OneForm);
    u.axpy(0.05, test::random_form(S1));
    return u;
}

} // namespace

TEST(TriskQ, OneGivesW)
{
    // q = 1 with boundary data 1 makes every coefficient 1: Q(1) = W.
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            const auto T0 = c.M->space(0, Orientation::Twisted);
            Form q = T0->zeros();
            VecSet(q.global_vec(), 1.0);
            set_boundary(q, [](auto, auto v) { v[0] = 1; });
            const Form u = velocity(*c.M);
            const Form F = random_flux(*c.M, c.periodic);
            for (TriskWeights w : {TriskWeights::Combinatorial, TriskWeights::Metric}) {
                const Form WF = (*TriskW::create(c.M->space(1, Orientation::Twisted), w))(F);
                for (QScheme s : schemes)
                    for (QWallRule r : rules)
                        for (QEdgeReconstruction e : edges) {
                            const std::string what = c.label + " " + scheme_name(s) + " " + rule_name(r) + " " +
                                                     edge_name(e);
                            const auto Q = make_q(*c.M, s, r, e, &u, w);
                            EXPECT_LT(test::diff_max((*Q)(q, F), WF), 1e-13) << what;
                            Form qe = Q->range()->zeros();
                            Q->edge_values(q, qe);
                            Form one = Q->range()->zeros();
                            VecSet(one.global_vec(), 1.0);
                            EXPECT_LT(test::diff_max(qe, one), 1e-13) << what;
                        }
            }
        }
}

TEST(TriskQ, EnergyConservingIsAntisymmetric)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            const Form u = velocity(*c.M);
            const Form q = random_pv(*c.M, [](auto x, auto v) { v[0] = 0.7 + 0.2 * x[0]; });
            for (QWallRule r : rules)
                for (QEdgeReconstruction e : edges) {
                    const std::string what = c.label + " " + rule_name(r) + " " + edge_name(e);
                    const auto Q = make_q(*c.M, QScheme::EnergyConserving, r, e, &u);
                    const Form F = random_flux(*c.M, c.periodic);
                    const Form G = random_flux(*c.M, c.periodic);
                    EXPECT_NEAR(pair((*Q)(q, F), G), -pair((*Q)(q, G), F), 1e-12) << what;
                    EXPECT_NEAR(pair((*Q)(q, F), F), 0.0, 1e-12) << what;
                }
            // The accurate coefficients are not antisymmetric.
            const auto A = make_q(*c.M, QScheme::Accurate, QWallRule::Plain, QEdgeReconstruction::Centered, nullptr);
            const Form F = random_flux(*c.M, c.periodic);
            EXPECT_GT(std::abs(pair((*A)(q, F), F)), 1e-6) << c.label;
        }
}

TEST(TriskQ, WallRulesKeepTotalCirculation)
{
    // straight_on_primal with walls: sum_c (d Q F)_c = 0 for BoundaryData
    // (boundary data constant on each wall loop) and LoopMean (any data).
    for (const auto& c : cases(GridMapping::straight_on_primal())) {
        if (c.periodic) continue;
        const Form u = velocity(*c.M);
        const auto S1 = c.M->space(1, Orientation::Straight);
        const auto d = ExteriorDerivative::create(S1);
        // One constant per wall loop: a channel's two walls differ.
        const bool channel_x = c.label.find("channel x") != std::string::npos;
        const bool channel_y = c.label.find("channel y") != std::string::npos;
        const Form qc = random_pv(*c.M, [&](auto x, auto v) {
            v[0] = channel_x ? (x[1] < 0.5 ? 0.3 : 0.8) : (channel_y ? (x[0] < 0.5 ? 0.4 : 0.9) : 0.7);
        });
        const Form qv = random_pv(*c.M, [](auto x, auto v) { v[0] = 0.5 + x[0] * x[0] + 0.3 * x[1]; });
        for (QScheme s : schemes)
            for (QEdgeReconstruction e : edges) {
                const std::string what = c.label + " " + scheme_name(s) + " " + edge_name(e);
                const Form F = random_flux(*c.M, false);
                const auto Qb = make_q(*c.M, s, QWallRule::BoundaryData, e, &u);
                EXPECT_NEAR(vsum((*d)((*Qb)(qc, F))), 0.0, 1e-12) << what << " boundary data";
                const auto Ql = make_q(*c.M, s, QWallRule::LoopMean, e, &u);
                EXPECT_NEAR(vsum((*d)((*Ql)(qv, F))), 0.0, 1e-12) << what << " loop mean";
                const auto Qp = make_q(*c.M, s, QWallRule::Plain, e, &u);
                EXPECT_GT(std::abs(vsum((*d)((*Qp)(qv, F)))), 1e-6) << what << " plain";
            }
    }
}

TEST(TriskQ, CentredAndApvmEdgeValuesOfLinearData)
{
    // Square cells in a box, a uniform flow along axis t and q linear: the
    // centred value is exact and APVM subtracts c |e| (u . grad q) / |u|
    // exactly, off the wall edges and away from the walls the flow crosses
    // (where the TRiSK velocity sees the zero wall flux).
    const Real speed = -0.7, c_apvm = 0.7, gt = 2, gn = 1.5;
    const PetscInt N = 16;
    const Real h = 1.0 / N;
    for (const auto& m : mappings)
        for (int t = 0; t < 2; ++t) {
            const int a = 1 - t;
            const auto M = test::make_box_manifold(2, {N, N, 1}, {1, 1, 1}, {false, false, true}, m);
            const auto S1 = M->space(1, Orientation::Straight), T0 = M->space(0, Orientation::Twisted);
            const Form u = S1->from_vector_field([&](auto, auto v) {
                v[a] = 0;
                v[t] = speed;
            }, FieldKind::OneForm);
            const auto lin = [&](auto x) { return 0.3 + gt * x[t] + gn * x[a]; };
            const FormFunction qf = [&](auto x, auto v) { v[0] = lin(x); };
            Form q = T0->from_function(qf);
            set_boundary(q, qf);
            // q at the edge midpoints: a straight 1-form of the vector field
            // (q / h, q / h), read as line integrals over edges of length h.
            Form exact = S1->from_vector_field([&](auto x, auto v) {
                v[0] = lin(x) / h;
                v[1] = v[0];
            }, FieldKind::OneForm, Quadrature{6});
            // 1 on the edges inside 2.5 h < x_t < 1 - 2.5 h.
            Form inside = S1->from_vector_field([&](auto x, auto v) {
                v[0] = v[1] = (x[t] > 2.5 * h && x[t] < 1 - 2.5 * h) ? 1 / h : 0;
            }, FieldKind::OneForm, Quadrature{6});
            TriskQOptions o;
            const auto Qc = TriskQ::create(M->space(1, Orientation::Twisted), o);
            o.edge = QEdgeReconstruction::Apvm;
            o.velocity = &u;
            o.apvm_c = c_apvm;
            const auto Qa = TriskQ::create(M->space(1, Orientation::Twisted), o);
            Form qc = S1->zeros(), qa = S1->zeros();
            Qc->edge_values(q, qc);
            Qa->edge_values(q, qa);
            Form want = exact.copy();
            VecShift(want.global_vec(), -c_apvm * h * gt * (speed > 0 ? 1 : -1));
            // Leave out the wall edges.
            IS is = primal_edges(*M)->boundary_indices(BoundaryRegion::all());
            for (Form* f : {&qc, &qa, &exact, &want}) VecISSet(f->global_vec(), is, 0.0);
            ISDestroy(&is);
            const std::string what = std::string(test::mapping_name(m)) + " flow along " + std::to_string(t);
            EXPECT_LT(test::diff_max(qc, exact), 1e-12) << what << " centred";
            for (Form* f : {&qa, &want}) {
                // Keep the edges well inside (the mask is 1 or at most 1/2 elsewhere).
                Form keep = inside.copy();
                Vec k = keep.global_vec();
                PetscInt n;
                VecGetLocalSize(k, &n);
                PetscScalar* p;
                VecGetArray(k, &p);
                for (PetscInt i = 0; i < n; ++i) p[i] = std::abs(p[i] - 1) < 1e-9 ? 1 : 0;
                VecRestoreArray(k, &p);
                VecPointwiseMult(f->global_vec(), f->global_vec(), k);
            }
            EXPECT_LT(test::diff_max(qa, want), 1e-12) << what << " apvm";
        }
}

TEST(TriskWeno, ReproducesPolynomialsOnCellsOfAnyWidth)
{
    // The means of a polynomial over cells of random widths: every candidate has a third (second) order polynomial, the
    // linear weights (large epsilon) the whole stencil's, and the centred weights that of their cells. A first cell of
    // width 0 holds the value at its point.
    std::mt19937 gen(7);
    std::uniform_real_distribution<Real> draw(0.3, 1.7);
    using Line = std::array<Real, 6>;
    const auto mean = [](int k, Real a, Real b) { // of x^k over [a, b]
        return a == b ? std::pow(a, k) : (std::pow(b, k + 1) - std::pow(a, k + 1)) / ((k + 1) * (b - a));
    };
    for (int trial = 0; trial < 20; ++trial)
        for (const bool point : {false, true}) {
            Line w{};
            for (Real& x : w) x = draw(gen);
            const std::size_t first5 = 0, first3 = 1;
            const auto line = [&](int k, std::size_t zero) {
                Line v = w, q{};
                if (point) v[zero] = 0;
                Real x = -(v[0] + v[1] + v[2]); // the face is at 0
                for (std::size_t m = 0; m < 6; ++m) {
                    q[m] = mean(k, x, x + v[m]);
                    x += v[m];
                }
                return std::pair{q, v};
            };
            for (const WenoWeights kind : {WenoWeights::JiangShu, WenoWeights::Z}) {
                for (int k = 0; k <= 4; ++k) {
                    const auto [q, v] = line(k, first5);
                    EXPECT_NEAR(detail::trisk::weno_value(5, q, q, v, 1e16, kind), k == 0 ? 1 : 0, 1e-9) << k;
                    if (k <= 2) EXPECT_NEAR(detail::trisk::weno_value(5, q, q, v, 1e-6, kind), k == 0 ? 1 : 0, 1e-12) << k;
                }
                for (int k = 0; k <= 2; ++k) {
                    const auto [q, v] = line(k, first3);
                    EXPECT_NEAR(detail::trisk::weno_value(3, q, q, v, 1e16, kind), k == 0 ? 1 : 0, 1e-9) << k;
                    if (k <= 1) EXPECT_NEAR(detail::trisk::weno_value(3, q, q, v, 1e-6, kind), k == 0 ? 1 : 0, 1e-12) << k;
                }
            }
            for (int k = 0; k <= 5; ++k) {
                const auto [q, v] = line(k, first5);
                const auto c6 = detail::trisk::centered_weights<3>(v);
                Real sum = 0;
                for (std::size_t m = 0; m < 6; ++m) sum += c6[m] * q[m];
                if (!point) EXPECT_NEAR(sum, k == 0 ? 1 : 0, 1e-11) << k;
                const auto c4 = detail::trisk::centered_weights<2>({v[1], v[2], v[3], v[4]});
                sum = 0;
                for (std::size_t m = 0; m < 4; ++m) sum += c4[m] * q[m + 1];
                if (k <= 3) EXPECT_NEAR(sum, k == 0 ? 1 : 0, 1e-11) << k;
            }
        }
    // On equal cells the indicators and weights are those of Jiang and Shu.
    const Line q{0.3, -0.2, 0.9, 1.4, 0.1, 0.7};
    const Real eps = 1e-3, b0 = 13.0 / 12 * std::pow(0.3 + 0.4 + 0.9, 2) + 0.25 * std::pow(0.3 + 0.8 + 2.7, 2),
               b1 = 13.0 / 12 * std::pow(-0.2 - 1.8 + 1.4, 2) + 0.25 * std::pow(-0.2 - 1.4, 2),
               b2 = 13.0 / 12 * std::pow(0.9 - 2.8 + 0.1, 2) + 0.25 * std::pow(2.7 - 5.6 + 0.1, 2);
    const Real a0 = 0.1 / std::pow(eps + b0, 2), a1 = 0.6 / std::pow(eps + b1, 2), a2 = 0.3 / std::pow(eps + b2, 2);
    const Real want = (a0 * (0.6 + 1.4 + 9.9) + a1 * (0.2 + 4.5 + 2.8) + a2 * (1.8 + 7.0 - 0.1)) / 6 / (a0 + a1 + a2);
    const Line one{1, 1, 1, 1, 1, 1};
    EXPECT_NEAR(detail::trisk::weno_value(5, q, q, one, eps, WenoWeights::JiangShu), want, 1e-13);
    for (const WenoWeights kind : {WenoWeights::JiangShu, WenoWeights::Z}) // the formula for equal cells
        for (int order : {3, 5})
            EXPECT_NEAR(detail::trisk::weno_value(order, q, q, eps, kind), detail::trisk::weno_value(order, q, q, one, eps, kind), 1e-13);
}

TEST(TriskQ, EdgeValuesConvergeOnUnequalCells)
{
    // As WenoEdgeValuesConverge, on y = eta + 0.06 sin(2 pi eta): the means over the straight 2-cells of f(y).
    const auto f = [](Real y) { return std::sin(2 * M_PI * y) + 0.5 * std::cos(4 * M_PI * y); };
    struct Scheme {
        QEdgeReconstruction edge;
        int order;
        WenoWeights weights;
        Real rate;
    };
    for (const auto& m : mappings)
        for (const Scheme& c : {Scheme{QEdgeReconstruction::Weno, 5, WenoWeights::JiangShu, 4.3},
                                Scheme{QEdgeReconstruction::Weno, 5, WenoWeights::Z, 4.5},
                                Scheme{QEdgeReconstruction::Weno, 3, WenoWeights::Z, 1.8},
                                Scheme{QEdgeReconstruction::Centered, 4, WenoWeights::JiangShu, 3.7},
                                Scheme{QEdgeReconstruction::Centered, 6, WenoWeights::JiangShu, 5.5}}) {
            std::vector<Real> err;
            for (PetscInt N : {64, 128}) {
                const auto M = test::mapped::analytic_manifold(2, {true, true, true}, [&](auto& o) {
                    o.map = test::mapped::per_point(2, [](const Real* xi, Real* x) {
                        x[0] = xi[0];
                        x[1] = xi[1] + 0.06 * std::sin(2 * M_PI * xi[1]);
                    }, 2);
                    o.orthogonal = true;
                }, {16, N, 1}, m, 3);
                const auto S1 = M->space(1, Orientation::Straight), S2 = M->space(2, Orientation::Straight);
                Form q = M->space(0, Orientation::Twisted)->zeros();
                const Form mass = S2->from_function([&](auto x, auto v) { v[0] = f(x[1]); }, Quadrature{10});
                const Form area = S2->from_function([&](auto, auto v) { v[0] = 1; }, Quadrature{10});
                VecPointwiseDivide(q.global_vec(), mass.global_vec(), area.global_vec());
                const Form u = S1->from_vector_field([](auto, auto v) { v[0] = 0.3; v[1] = 1; }, FieldKind::OneForm);
                TriskQOptions o;
                o.edge = c.edge;
                o.velocity = &u;
                o.weno_order = c.edge == QEdgeReconstruction::Weno ? c.order : 5;
                if (c.edge == QEdgeReconstruction::Centered) o.centered_order = c.order;
                o.weno_epsilon = c.weights == WenoWeights::Z ? 1e-8 : 1e-40;
                o.weno_weights = c.weights;
                Form qe = S1->zeros();
                TriskQ::create(M->space(1, Orientation::Twisted), o)->edge_values(q, qe);
                Form want = S1->from_vector_field([&](auto x, auto v) { v[0] = v[1] = f(x[1]); }, FieldKind::OneForm, Quadrature{10});
                const Form length = S1->from_vector_field([&](auto, auto v) { v[0] = v[1] = 1; }, FieldKind::OneForm, Quadrature{10});
                VecPointwiseDivide(want.global_vec(), want.global_vec(), length.global_vec());
                err.push_back(test::diff_max(qe, want));
            }
            EXPECT_GT(std::log2(err[0] / err[1]), c.rate) << test::mapping_name(m) << " order " << c.order << " " << err[0] << " " << err[1];
        }
}

TEST(TriskQ, WenoEdgeValuesConverge)
{
    // q = cell means of f(y) on a periodic grid (straight_on_primal): the
    // WENO values on the x-edges approach f at the edge, at order 3 / 5;
    // the y-edges reproduce the cell means (constant along x).
    for (QWenoUpwind up : {QWenoUpwind::Sign, QWenoUpwind::Smooth})
        for (int order : {3, 5}) {
            std::vector<Real> err;
            for (PetscInt N : {32, 64, 128}) {
                const auto M = test::make_box_manifold(2, {N, N, 1}, {1, 1, 1}, {true, true, true},
                                                       GridMapping::straight_on_primal(), 3);
                const auto S1 = M->space(1, Orientation::Straight), S2 = M->space(2, Orientation::Straight);
                const auto T0 = M->space(0, Orientation::Twisted);
                const Real h = 1.0 / static_cast<Real>(N);
                const auto f = [](Real y) { return std::sin(2 * M_PI * y) + 0.5 * std::cos(4 * M_PI * y); };
                Form means = S2->from_function([&](auto x, auto v) { v[0] = f(x[1]); }, Quadrature{10});
                Form q = T0->zeros();
                VecCopy(means.global_vec(), q.global_vec());
                q.scale(1 / (h * h));
                const Form u = S1->from_vector_field([](auto, auto v) { v[0] = 0.3; v[1] = 1; }, FieldKind::OneForm);
                TriskQOptions o;
                o.edge = QEdgeReconstruction::Weno;
                o.velocity = &u;
                o.weno_order = order;
                o.weno_epsilon = 1e-40;
                o.weno_upwind = up;
                const auto Q = TriskQ::create(M->space(1, Orientation::Twisted), o);
                Form qe = S1->zeros();
                Q->edge_values(q, qe);
                Form exact = S1->from_vector_field([&](auto x, auto v) {
                    v[0] = f(x[1]) / h;
                    v[1] = f(x[1]) / h;
                }, FieldKind::OneForm, Quadrature{10});
                err.push_back(test::diff_max(qe, exact));
            }
            for (std::size_t k = 1; k < err.size(); ++k) {
                const Real rate = std::log2(err[k - 1] / err[k]);
                PetscPrintf(PETSC_COMM_WORLD, "WENO%d edge values: error %.3e rate %.2f\n", order, static_cast<double>(err[k]), static_cast<double>(rate));
                // Jiang-Shu WENO3 is second order in the max norm at extrema.
                EXPECT_GT(rate, order == 5 ? 4.5 : 1.8) << "WENO" << order;
            }
        }
}

TEST(TriskQ, CenteredEdgeValuesOfHigherOrder)
{
    // Orders 4 and 6 on cell means of f(y): the rates on a periodic grid.
    for (int order : {4, 6}) {
        std::vector<Real> err;
        for (PetscInt N : {16, 32, 64}) {
            const auto M = test::make_box_manifold(2, {N, N, 1}, {1, 1, 1}, {true, true, true},
                                                   GridMapping::straight_on_primal(), order / 2);
            const auto S1 = M->space(1, Orientation::Straight), S2 = M->space(2, Orientation::Straight);
            const Real h = 1.0 / static_cast<Real>(N);
            const auto f = [](Real y) { return std::sin(2 * M_PI * y); };
            const Form means = S2->from_function([&](auto x, auto v) { v[0] = f(x[1]); }, Quadrature{10});
            Form q = M->space(0, Orientation::Twisted)->zeros();
            VecCopy(means.global_vec(), q.global_vec());
            q.scale(1 / (h * h));
            TriskQOptions o;
            o.centered_order = order;
            Form qe = S1->zeros();
            TriskQ::create(M->space(1, Orientation::Twisted), o)->edge_values(q, qe);
            // The x-edges hold f at the edge; the y-edges keep the cell means, which do not vary along x.
            const Form exact = S1->from_vector_field([&](auto x, auto v) { v[0] = v[1] = f(x[1]) / h; }, FieldKind::OneForm,
                                                     Quadrature{10});
            err.push_back(test::diff_max(qe, exact));
        }
        for (std::size_t k = 1; k < err.size(); ++k) EXPECT_GT(std::log2(err[k - 1] / err[k]), order - 0.2) << order;
    }
    // With walls: antisymmetric, Q(1) = W and exact for linear data up to the walls, where the order drops.
    for (const auto& m : mappings)
        for (const auto& c : cases(m))
            for (int order : {4, 6}) {
                const std::string what = c.label + " " + std::to_string(order);
                TriskQOptions o;
                o.centered_order = order;
                const auto T1 = c.M->space(1, Orientation::Twisted);
                const auto Q = TriskQ::create(T1, o);
                const Form q = random_pv(*c.M, [](auto, auto v) { v[0] = 0.7; });
                const Form F = random_flux(*c.M, c.periodic), G = random_flux(*c.M, c.periodic);
                EXPECT_NEAR(pair((*Q)(q, F), G), -pair((*Q)(q, G), F), 1e-12) << what;
                Form one = Q->left()->zeros();
                VecSet(one.global_vec(), 1.0);
                set_boundary(one, [](auto, auto v) { v[0] = 1; });
                EXPECT_LT(test::diff_max((*Q)(one, F), (*TriskW::create(T1))(F)), 1e-13) << what;
                // Linear in q: fix_right and its transpose.
                const OpPtr R = Q->fix_right(F);
                EXPECT_LT(test::diff_max((*R)(q), (*Q)(q, F)), 1e-13) << what;
                EXPECT_GT(test::diff_max((*Q)(q, F), (*TriskQ::create(T1))(q, F)), 1e-6) << what;
            }
    for (const auto& m : mappings) {
        const auto M = test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {false, false, true}, m, 3);
        const auto S1 = M->space(1, Orientation::Straight);
        const Real h = 1.0 / 12;
        const auto lin = [](auto x) { return 0.3 + 2 * x[0] - 1.5 * x[1]; };
        const Form q = M->space(0, Orientation::Twisted)->from_function([&](auto x, auto v) { v[0] = lin(x); });
        const Form exact = S1->from_vector_field([&](auto x, auto v) { v[0] = v[1] = lin(x) / h; }, FieldKind::OneForm,
                                                 Quadrature{6});
        TriskQOptions o;
        o.centered_order = 6;
        Form gap = S1->zeros();
        TriskQ::create(M->space(1, Orientation::Twisted), o)->edge_values(q, gap);
        gap.axpy(-1, exact);
        IS is = primal_edges(*M)->boundary_indices(BoundaryRegion::all());
        VecISSet(gap.global_vec(), is, 0.0);
        ISDestroy(&is);
        EXPECT_LT(gap.norm_max(), 1e-13) << test::mapping_name(m);
    }
}

TEST(TriskQ, SmoothUpwindOfWeno)
{
    // QWenoUpwind::Smooth in a uniform flow (a, b): the edge value is the
    // mean of the two one-sided values (the edge values by sign of the flow
    // and of the opposite flow) with the weights (1 +- cos) / 2, cos the
    // cosine of the angle between the flow and the direction across the edge.
    // A flow along an edge with round-off across it: the edge values stay,
    // while those by the sign jump. The scale of the velocity does not matter.
    for (const auto& m : mappings) {
        const auto M = test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {true, true, true}, m, 3);
        const auto S1 = M->space(1, Orientation::Straight);
        const Form q = test::random_form(M->space(0, Orientation::Twisted));
        const auto edge_values = [&](Real a, Real b, QWenoUpwind up) {
            const Form u = S1->from_vector_field([&](auto, auto v) { v[0] = a; v[1] = b; }, FieldKind::OneForm);
            TriskQOptions o;
            o.edge = QEdgeReconstruction::Weno;
            o.velocity = &u;
            o.weno_upwind = up;
            Form qe = S1->zeros();
            TriskQ::create(M->space(1, Orientation::Twisted), o)->edge_values(q, qe);
            return qe;
        };
        const Form plus = edge_values(3, 4, QWenoUpwind::Sign), minus = edge_values(-3, -4, QWenoUpwind::Sign);
        // The cosines: 4/5 on the x-edges, 3/5 on the y-edges (1-form components of an edge of length 1/12).
        const Form cosine = S1->from_vector_field([](auto, auto v) { v[0] = 12 * 0.8; v[1] = 12 * 0.6; }, FieldKind::OneForm);
        Form want = plus.copy(), half = plus.copy();
        want.axpy(1, minus);
        half.axpy(-1, minus);
        VecPointwiseMult(half.global_vec(), half.global_vec(), cosine.global_vec());
        want.axpy(1, half);
        want.scale(0.5);
        const std::string what = test::mapping_name(m);
        EXPECT_LT(test::diff_max(edge_values(3, 4, QWenoUpwind::Smooth), want), 1e-13) << what;
        EXPECT_LT(test::diff_max(edge_values(3e-9, 4e-9, QWenoUpwind::Smooth), want), 1e-13) << what << " scaled";
        const Real tiny = 1e-14;
        EXPECT_LT(test::diff_max(edge_values(1, tiny, QWenoUpwind::Smooth), edge_values(1, -tiny, QWenoUpwind::Smooth)), 1e-12)
            << what << " along";
        EXPECT_GT(test::diff_max(edge_values(1, tiny, QWenoUpwind::Sign), edge_values(1, -tiny, QWenoUpwind::Sign)), 1e-2)
            << what << " along, by the sign";
        // At rest: the mean of both sides.
        Form mean = plus.copy();
        mean.axpy(1, minus);
        mean.scale(0.5);
        EXPECT_LT(test::diff_max(edge_values(0, 0, QWenoUpwind::Smooth), mean), 1e-13) << what << " at rest";
    }
}

TEST(TriskQ, FixedArgumentsAndLinearization)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            const Form u = velocity(*c.M);
            for (QEdgeReconstruction e : edges) {
                const std::string what = c.label + " " + edge_name(e);
                const auto Q = make_q(*c.M, QScheme::EnergyConserving, QWallRule::BoundaryData, e, &u);
                Form q = random_pv(*c.M, [](auto x, auto v) { v[0] = 0.6 + 0.1 * x[1]; });
                const Form F = random_flux(*c.M, c.periodic);
                const Form ref = (*Q)(q, F);
                const auto A = Q->fix_left(q);
                Form y = Q->range()->zeros();
                A->apply(F, y);
                EXPECT_LT(test::diff_max(y, ref), 1e-13) << what << " fix_left";
                const auto L = Q->linearization(q, F);
                L->apply(q, y);
                EXPECT_LT(test::diff_max(y, ref), 1e-13) << what << " linearization";
                if (e != QEdgeReconstruction::Weno) {
                    Q->fix_right(F)->apply(q, y);
                    EXPECT_LT(test::diff_max(y, ref), 1e-13) << what << " fix_right";
                } else {
                    EXPECT_THROW((void)Q->fix_right(F), TypeError) << what;
                }
                // The cached matrix follows q.
                VecScale(q.global_vec(), 2.0);
                A->apply(F, y);
                EXPECT_LT(test::diff_max(y, (*Q)(q, F)), 1e-13) << what << " fix_left after a change";
            }
        }
}

TEST(TriskQ, VelocityDerivative)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            Form u = velocity(*c.M);
            const Form q = random_pv(*c.M, [](auto x, auto v) { v[0] = 0.6 + 0.1 * x[1]; });
            const Form F = random_flux(*c.M, c.periodic);
            const Form du = test::random_form(u.space_ptr());
            for (QEdgeReconstruction e : {QEdgeReconstruction::Apvm, QEdgeReconstruction::Weno}) {
                const auto Q = make_q(*c.M, QScheme::EnergyConserving, QWallRule::LoopMean, e, &u, TriskWeights::Metric,
                                      QWenoUpwind::Smooth);
                const auto D = Q->velocity_derivative(q, F);
                ASSERT_TRUE(D);
                Form Ddu = Q->range()->zeros();
                D->apply(du, Ddu);
                EXPECT_GT(Ddu.norm_max(), 0) << c.label << " " << edge_name(e);
                const Real eps = 1e-6;
                const Form u0 = u.copy();
                u.axpy(eps, du);
                Form fd = (*Q)(q, F);
                u.axpy(-2 * eps, du);
                fd.axpy(-1, (*Q)(q, F));
                fd.scale(1 / (2 * eps));
                VecCopy(u0.global_vec(), u.global_vec());
                EXPECT_LT(test::diff_max(fd, Ddu), 1e-6 * (1 + Ddu.norm_max())) << c.label << " " << edge_name(e);
            }
            EXPECT_FALSE(make_q(*c.M, QScheme::EnergyConserving, QWallRule::LoopMean, QEdgeReconstruction::Weno, &u)
                             ->velocity_derivative(q, F))
                << c.label;
        }
}

TEST(TriskQ, Validation)
{
    const auto M = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {false, false, true});
    const auto T1 = M->space(1, Orientation::Twisted);
    TriskQOptions o;
    o.edge = QEdgeReconstruction::Apvm;
    EXPECT_THROW((void)TriskQ::create(T1, o), TypeError); // no velocity
    const Form wrong = M->space(1, Orientation::Twisted)->zeros();
    o.velocity = &wrong;
    EXPECT_THROW((void)TriskQ::create(T1, o), TypeError); // velocity of the wrong type
    const Form u = M->space(1, Orientation::Straight)->zeros();
    o.velocity = &u;
    o.edge = QEdgeReconstruction::Weno;
    EXPECT_THROW((void)TriskQ::create(T1, o), TypeError); // stencil width 1
    o.weno_order = 4;
    EXPECT_THROW((void)TriskQ::create(T1, o), TypeError);
    TriskQOptions c;
    c.centered_order = 4;
    EXPECT_THROW((void)TriskQ::create(T1, c), TypeError); // stencil width 1
    c.centered_order = 3;
    EXPECT_THROW((void)TriskQ::create(T1, c), TypeError);
    EXPECT_THROW((void)TriskQ::create(M->space(1, Orientation::Straight)), TypeError);
    EXPECT_THROW((void)TriskQ::create(M->space(0, Orientation::Twisted)), TypeError);
    const auto M3 = test::make_box_manifold(3, {4, 4, 4}, {1, 1, 1}, {true, true, true});
    EXPECT_THROW((void)TriskQ::create(M3->space(1, Orientation::Twisted)), TypeError);
    const auto Q = TriskQ::create(T1);
    EXPECT_THROW((void)Q->fix_left(u), TypeError);
}
