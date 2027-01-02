// The bounds of the edge values of the TRiSK operators (EdgeBound): the
// thickness that MassFluxRatio transports and the potential vorticity of
// TriskQ keep their bounds in forward Euler steps up to the stated length,
// smooth data are left alone, and the derivatives are those of the branch. The
// cap of the coefficients of TriskQ by the depth (TriskQOptions::depth_ratio):
// the size of every coefficient, the structure of Q, a thin layer in rotation.
#include "common.hpp"
#include "mapped_common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

bool primal_twisted(const DiscreteManifold& M) { return M.mapping().host(Orientation::Twisted) == Complex::Primal; }

struct Case {
    std::string label;
    std::shared_ptr<const DiscreteManifold> M;
};

std::vector<Case> cases(const GridMapping& m)
{
    std::vector<Case> out;
    const std::string mn = test::mapping_name(m);
    out.push_back({mn + " periodic", test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {true, true, true}, m, 3)});
    out.push_back({mn + " box", test::make_box_manifold(2, {12, 12, 1}, {1, 0.7, 1}, {false, false, true}, m, 3)});
    out.push_back({mn + " channel", test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {true, false, true}, m, 3)});
    const test::mapped::Perturbed pm{2};
    out.push_back({mn + " perturbed map",
                   test::mapped::analytic_manifold(2, {true, true, true}, [&](auto& o) {
                       o.map = pm.map();
                       o.jacobian = pm.jacobian();
                   }, {12, 12, 1}, m, 3)});
    return out;
}

// Zero on the walls of twisted_on_primal(): no flux.
void close_walls(Form& F)
{
    IS is = nullptr;
    if (!primal_twisted(F.space().manifold())) return;
    try {
        is = F.space().boundary_indices(BoundaryRegion::all());
    } catch (const Error&) {
        return;
    }
    VecISSet(F.global_vec(), is, 0.0);
    ISDestroy(&is);
}

// A sparse matrix with every rank's rows on each rank, for the neighbours of cells.
struct Rows {
    std::vector<std::vector<PetscInt>> col;
    std::vector<std::vector<Real>> val;
};
Rows all_rows(Mat A)
{
    Mat S = nullptr, *sub = nullptr;
    PetscInt M, N;
    MatGetSize(A, &M, &N);
    IS r, c;
    ISCreateStride(PETSC_COMM_SELF, M, 0, 1, &r);
    ISCreateStride(PETSC_COMM_SELF, N, 0, 1, &c);
    MatCreateSubMatrices(A, 1, &r, &c, MAT_INITIAL_MATRIX, &sub);
    S = sub[0];
    Rows out;
    for (PetscInt i = 0; i < M; ++i) {
        PetscInt n;
        const PetscInt* j;
        const PetscScalar* v;
        MatGetRow(S, i, &n, &j, &v);
        out.col.emplace_back(j, j + n);
        out.val.emplace_back();
        for (PetscInt k = 0; k < n; ++k) out.val.back().push_back(PetscRealPart(v[k]));
        MatRestoreRow(S, i, &n, &j, &v);
    }
    MatDestroySubMatrices(1, &sub);
    ISDestroy(&r);
    ISDestroy(&c);
    return out;
}
std::vector<Real> all_values(const Form& f)
{
    Vec s;
    VecScatter sc;
    VecScatterCreateToAll(f.global_vec(), &sc, &s);
    VecScatterBegin(sc, f.global_vec(), s, INSERT_VALUES, SCATTER_FORWARD);
    VecScatterEnd(sc, f.global_vec(), s, INSERT_VALUES, SCATTER_FORWARD);
    PetscInt n;
    const PetscScalar* a;
    VecGetSize(s, &n);
    VecGetArrayRead(s, &a);
    std::vector<Real> out(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = PetscRealPart(a[i]);
    VecRestoreArrayRead(s, &a);
    VecScatterDestroy(&sc);
    VecDestroy(&s);
    return out;
}

// Cells that carry a mass mu and lose the flux V through their edges, by the incidences D of d on 1-forms.
struct Cells {
    explicit Cells(const SpacePtr& edges)
    {
        Mat A = ExteriorDerivative::create(edges)->assemble(MATAIJ);
        PetscInt ne;
        MatGetSize(A, nullptr, &ne);
        D = all_rows(A);
        MatDestroy(&A);
        cells_of.resize(static_cast<std::size_t>(ne));
        for (std::size_t c = 0; c < D.col.size(); ++c)
            for (std::size_t k = 0; k < D.col[c].size(); ++k)
                if (D.val[c][k] != 0) cells_of[static_cast<std::size_t>(D.col[c][k])].push_back(c);
    }
    std::size_t size() const { return D.col.size(); }
    // sum_e inc V_e, and the part that leaves.
    Real net(std::size_t c, const std::vector<Real>& V, bool out) const
    {
        Real s = 0;
        for (std::size_t k = 0; k < D.col[c].size(); ++k) {
            const Real f = D.val[c][k] * V[static_cast<std::size_t>(D.col[c][k])];
            s += out ? std::max(f, Real(0)) : f;
        }
        return s;
    }
    // The longest step with factor * dt * outflow <= mu in every cell.
    Real step(const std::vector<Real>& mu, const std::vector<Real>& V, Real factor) const
    {
        Real dt = 1e300;
        for (std::size_t c = 0; c < size(); ++c) dt = std::min(dt, mu[c] / std::max(factor * net(c, V, true), Real(1e-300)));
        return dt;
    }
    // How far s' lies outside the range of s over the star of each cell, at most.
    Real excess(const std::vector<Real>& s, const std::vector<Real>& snew) const
    {
        Real e = -1e300;
        for (std::size_t c = 0; c < size(); ++c) {
            Real lo = s[c], hi = s[c];
            for (PetscInt k : D.col[c])
                for (std::size_t n : cells_of[static_cast<std::size_t>(k)]) {
                    lo = std::min(lo, s[n]);
                    hi = std::max(hi, s[n]);
                }
            e = std::max({e, lo - snew[c], snew[c] - hi});
        }
        return e;
    }
    Rows D;
    std::vector<std::vector<std::size_t>> cells_of;
};

// Rough nonnegative values with empty cells: a power of |noise|, cut off.
Form rough(const SpacePtr& V, Real cut)
{
    Form f = test::random_form(V);
    VecAbs(f.global_vec());
    VecShift(f.global_vec(), -cut);
    PetscScalar* a;
    PetscInt n;
    VecGetLocalSize(f.global_vec(), &n);
    VecGetArray(f.global_vec(), &a);
    for (PetscInt i = 0; i < n; ++i) a[i] = std::max(PetscRealPart(a[i]), Real(0));
    VecRestoreArray(f.global_vec(), &a);
    return f;
}

Real vmin(const std::vector<Real>& v) { return *std::min_element(v.begin(), v.end()); }

const char* name(DepthReconstruction r)
{
    return r == DepthReconstruction::Centered ? "centered" : r == DepthReconstruction::Upwind ? "upwind" : "weno";
}
const char* name(QEdgeReconstruction r)
{
    return r == QEdgeReconstruction::Centered ? "centered" : r == QEdgeReconstruction::Apvm ? "apvm" : "weno";
}

// One forward Euler step of h_t = -d~(r F) with F = h_e U: the densities before and after, the latter over the
// volume moved (|c| - dt d~U), and the step for the factor of the bound.
struct DepthStep {
    std::vector<Real> before, density, ratio;
};
DepthStep depth_step(const DiscreteManifold& M, const Form& h, const Form& U, const EdgeBoundOptions& bound,
                     DepthReconstruction rec, Real factor)
{
    const auto T1 = M.space(1, Orientation::Twisted), T2 = M.space(2, Orientation::Twisted);
    const Cells cells(T1);
    Form he = T1->zeros();
    const auto S1 = M.space(1, Orientation::Straight);
    MassFlux::create(S1, PhiScheme::Combinatorial,
                     M.geometry().is_orthogonal() ? nullptr : HodgeStar::create(S1, HodgeOptions::galerkin()))
        ->edge_depth(h, he);
    Form F = T1->zeros();
    VecPointwiseMult(F.global_vec(), he.global_vec(), U.global_vec());
    MassFluxRatioOptions o;
    o.reconstruction = rec;
    o.bound = bound;
    const std::vector<Real> G = all_values((*MassFluxRatio::create(h, F, o))(F)), V = all_values(U), H = all_values(h),
                            mu = all_values(trisk_cell_measures(T2));
    const Real dt = cells.step(mu, V, factor);
    DepthStep s;
    for (std::size_t c = 0; c < cells.size(); ++c) {
        s.before.push_back(H[c] / mu[c]);
        const Real hn = H[c] - dt * cells.net(c, G, false);
        s.density.push_back(hn / mu[c]);
        s.ratio.push_back(hn / (mu[c] - dt * cells.net(c, V, false)));
    }
    return s;
}

} // namespace

TEST(TriskBounds, ThicknessStaysNonnegative)
{
    // Rough layers with dry cells, every reconstruction, walls and cut cells included, at the longest step.
    bool needed = false;
    for (const auto& m : mappings)
        for (const auto& c : cases(m))
            for (DepthReconstruction rec :
                 {DepthReconstruction::Centered, DepthReconstruction::Upwind, DepthReconstruction::Weno}) {
                const std::string what = c.label + " " + name(rec);
                const auto T2 = c.M->space(2, Orientation::Twisted);
                Form h = rough(T2, 0.4);
                VecPointwiseMult(h.global_vec(), h.global_vec(), trisk_cell_measures(T2).global_vec());
                Form U = test::random_form(c.M->space(1, Orientation::Twisted));
                close_walls(U);
                EdgeBoundOptions b = EdgeBound::Positive;
                for (Real kappa : {1.0, 2.0}) {
                    b.kappa = kappa;
                    EXPECT_GT(vmin(depth_step(*c.M, h, U, b, rec, kappa).density), -1e-14) << what << " " << kappa;
                }
                EXPECT_GT(vmin(depth_step(*c.M, h, U, EdgeBound::Local, rec, 2).density), -1e-14) << what;
                if (vmin(depth_step(*c.M, h, U, EdgeBound::None, rec, 2).density) < -1e-3) needed = true;
            }
    EXPECT_TRUE(needed) << "no case where the bound does anything";
}

TEST(TriskBounds, ThicknessKeepsLocalBounds)
{
    // The density over the volume that the flux leaves in the cell lies in the range of the cell and its neighbours.
    for (const auto& m : mappings)
        for (const auto& c : cases(m))
            for (DepthReconstruction rec :
                 {DepthReconstruction::Centered, DepthReconstruction::Upwind, DepthReconstruction::Weno}) {
                const std::string what = c.label + " " + name(rec);
                const auto T2 = c.M->space(2, Orientation::Twisted);
                Form h = test::random_form(T2);
                VecAbs(h.global_vec());
                VecPointwiseMult(h.global_vec(), h.global_vec(), trisk_cell_measures(T2).global_vec());
                Form U = test::random_form(c.M->space(1, Orientation::Twisted));
                close_walls(U);
                const Cells cells(c.M->space(1, Orientation::Twisted));
                for (RatioNeighbourhood n : {RatioNeighbourhood::Axis, RatioNeighbourhood::Star})
                    for (Real band : {0.5, 1.0}) {
                        EdgeBoundOptions b = EdgeBound::Local;
                        b.neighbourhood = n;
                        b.band = band;
                        const DepthStep s = depth_step(*c.M, h, U, b, rec, 1 + band);
                        EXPECT_LT(cells.excess(s.before, s.ratio), 1e-13) << what << " " << band;
                    }
                // A global bound on top, and alone.
                EdgeBoundOptions b = EdgeBound::Local;
                b.ratio_bounds = RatioBounds::Global;
                b.upper = 1.0;
                const DepthStep s = depth_step(*c.M, h, U, b, rec, 2);
                EXPECT_LT(*std::max_element(s.ratio.begin(), s.ratio.end()), 1 + 1e-13) << what;
                EXPECT_GT(vmin(s.ratio), -1e-13) << what;
            }
}

TEST(TriskBounds, PotentialVorticityKeepsLocalBounds)
{
    // With QScheme::Accurate the absolute vorticity over the mass of the straight 2-cells stays in the range of the
    // cell and its neighbours, for any mass flux and every edge reconstruction.
    bool needed = false;
    for (const auto& m : mappings)
        for (const auto& c : cases(m))
            for (const auto& [rec, order] :
                 {std::pair{QEdgeReconstruction::Centered, 2}, {QEdgeReconstruction::Centered, 6},
                  {QEdgeReconstruction::Apvm, 2}, {QEdgeReconstruction::Weno, 2}}) {
                const std::string what = c.label + " " + name(rec) + " " + std::to_string(order);
                const auto S1 = c.M->space(1, Orientation::Straight);
                const auto T0 = c.M->space(0, Orientation::Twisted), T1 = c.M->space(1, Orientation::Twisted),
                           T2 = c.M->space(2, Orientation::Twisted);
                const Form q = test::random_form(T0), u = test::random_form(S1);
                Form F = test::random_form(T1);
                close_walls(F);
                Form h = trisk_cell_measures(T2);
                TriskQOptions o;
                o.scheme = QScheme::Accurate;
                o.wall_rule = QWallRule::Plain;
                o.edge = rec;
                o.centered_order = order;
                o.velocity = &u;
                o.flux = &F;
                if (!c.M->geometry().is_orthogonal()) o.star = HodgeStar::create(S1, HodgeOptions::galerkin());
                const auto step = [&](const EdgeBoundOptions& b, Real factor) {
                    o.bound = b;
                    const std::vector<Real> QF = all_values((*TriskQ::create(T1, o))(q, F)),
                                            WF = all_values((*TriskW::create(T1, o.weights))(F)),
                                            mu = all_values((*TriskR::create(T2, o.weights))(h)), s = all_values(q);
                    const Cells cells(S1);
                    const Real dt = cells.step(mu, WF, factor);
                    std::vector<Real> sn;
                    for (std::size_t i = 0; i < cells.size(); ++i)
                        sn.push_back((s[i] * mu[i] - dt * cells.net(i, QF, false)) / (mu[i] - dt * cells.net(i, WF, false)));
                    return cells.excess(s, sn);
                };
                EdgeBoundOptions b = EdgeBound::Local;
                EXPECT_LT(step(b, 2), 1e-12) << what;
                b.neighbourhood = RatioNeighbourhood::Star;
                b.band = 0.5;
                EXPECT_LT(step(b, 1.5), 1e-12) << what;
                if (step(EdgeBound::None, 2) > 1e-2) needed = true;
            }
    EXPECT_TRUE(needed) << "no case where the bound does anything";
}

TEST(TriskBounds, SmoothDataAreLeftAlone)
{
    // Positive depths that vary little, and resolved extrema with RatioBounds::SmoothExtrema: the values without
    // a bound. The strict local bounds clip the extrema.
    for (const auto& m : mappings) {
        const auto M = test::make_box_manifold(2, {32, 32, 1}, {1, 1, 1}, {true, true, true}, m, 3);
        const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
        const auto T0 = M->space(0, Orientation::Twisted), T2 = M->space(2, Orientation::Twisted);
        const auto wave = [](auto x, auto v) { v[0] = 2 + std::sin(2 * M_PI * x[0] + 0.3) * std::cos(2 * M_PI * x[1] + 0.2); };
        const Form h = T2->from_function(wave), q = T0->from_function(wave);
        const auto flow = [](auto x, auto v) {
            v[0] = 1.2 + std::cos(2 * M_PI * x[1]);
            v[1] = 1.5 + std::sin(2 * M_PI * x[0]);
        };
        const Form F = T1->from_function(flow, FieldKind::NMinusOneForm), u = S1->from_function(flow, FieldKind::OneForm);
        const auto ratio = [&](const EdgeBoundOptions& b) {
            MassFluxRatioOptions o;
            o.reconstruction = DepthReconstruction::Weno;
            o.bound = b;
            return (*MassFluxRatio::create(h, F, o))(F);
        };
        const auto edges = [&](const EdgeBoundOptions& b) {
            TriskQOptions o;
            o.edge = QEdgeReconstruction::Weno;
            o.velocity = &u;
            o.flux = &F;
            o.bound = b;
            Form e = S1->zeros();
            TriskQ::create(T1, o)->edge_values(q, e);
            return e;
        };
        EdgeBoundOptions smooth = EdgeBound::Local;
        smooth.ratio_bounds = RatioBounds::SmoothExtrema;
        EdgeBoundOptions relaxed = EdgeBound::Local;
        relaxed.ratio_bounds = RatioBounds::Relaxed;
        const std::string what = test::mapping_name(m);
        for (const EdgeBoundOptions& b : {EdgeBoundOptions(EdgeBound::Positive), smooth, relaxed}) {
            EXPECT_LT(test::diff_max(ratio(b), ratio(EdgeBound::None)), 1e-14) << what;
            EXPECT_LT(test::diff_max(edges(b), edges(EdgeBound::None)), 1e-14) << what;
        }
        EXPECT_GT(test::diff_max(ratio(EdgeBound::Local), ratio(EdgeBound::None)), 1e-6) << what;
        EXPECT_GT(test::diff_max(edges(EdgeBound::Local), edges(EdgeBound::None)), 1e-6) << what;
    }
}

TEST(TriskBounds, QKeepsItsStructure)
{
    // With a bound Q stays linear in its flux at a held one, antisymmetric for the energy conserving
    // coefficients, and exact for q = 1; the node with the same flux gives the same values.
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            const auto S1 = c.M->space(1, Orientation::Straight), T1 = c.M->space(1, Orientation::Twisted);
            const auto T0 = c.M->space(0, Orientation::Twisted);
            const Form q = test::random_form(T0), u = test::random_form(S1);
            Form F = test::random_form(T1), G = test::random_form(T1);
            close_walls(F);
            close_walls(G);
            for (QEdgeReconstruction rec : {QEdgeReconstruction::Centered, QEdgeReconstruction::Weno}) {
                const std::string what = c.label + " " + name(rec);
                TriskQOptions o;
                o.edge = rec;
                o.velocity = &u;
                o.flux = &F;
                o.bound = EdgeBound::Local;
                if (!c.M->geometry().is_orthogonal()) o.star = HodgeStar::create(S1, HodgeOptions::galerkin());
                const auto Q = TriskQ::create(T1, o);
                EXPECT_FALSE(Q->is_linear_in_left());
                const Form QF = (*Q)(q, F), QG = (*Q)(q, G);
                const auto pair = TopologicalPairing::create(S1);
                const Real a = (*pair)(QF, G), b = (*pair)(QG, F);
                EXPECT_NEAR(a, -b, 1e-12 * (1 + std::abs(a))) << what;
                Form sum = F.copy();
                sum.axpy(-2.5, G);
                Form lin = QF.copy();
                lin.axpy(-2.5, QG);
                EXPECT_LT(test::diff_max((*Q)(q, sum), lin), 1e-12) << what;
                Form y = S1->zeros();
                TriskQ::node(T1, o)->apply({&q, &F, &u}, y);
                EXPECT_LT(test::diff_max(y, QF), 1e-13) << what;
                // The frozen blends give the product back at q.
                EXPECT_LT(test::diff_max((*Q->linearization(q, F))(q), QF), 1e-12) << what;
                Form one = T0->zeros();
                VecSet(one.global_vec(), 1.0);
                if (c.label.find("periodic") != std::string::npos)
                    EXPECT_LT(test::diff_max((*Q)(one, F), (*TriskW::create(T1, o.weights))(F)), 1e-12) << what;
            }
        }
}

TEST(TriskBounds, DerivativesOfTheActiveBranch)
{
    // Taylor tests of the nodes in every input with rough data, where many edges are limited.
    for (const auto& m : mappings)
        for (const bool periodic : {true, false}) {
            const auto M = test::make_box_manifold(2, {12, 12, 1}, {1, 0.7, 1}, {periodic, periodic, true}, m, 3);
            const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
            const auto T0 = M->space(0, Orientation::Twisted), T2 = M->space(2, Orientation::Twisted);
            Form h = test::random_form(T2);
            VecAbs(h.global_vec());
            VecShift(h.global_vec(), 0.05);
            const Form F = test::random_form(T1), G = test::random_form(T1), q = test::random_form(T0);
            const Form u = test::random_form(S1);
            const auto check = [&](const NaryPtr& N, const std::vector<const Form*>& x, const std::string& what) {
                EXPECT_FALSE(N->has_exact_derivative(0)) << what;
                for (int s = 0; s < N->num_inputs(); ++s) {
                    ASSERT_TRUE(N->has_piecewise_derivative(s)) << what;
                    const Form v = test::random_form(N->input(s));
                    const auto D = N->piecewise_derivative(s, x);
                    const Form Dv = (*D)(v);
                    test::detail::expect_taylor(
                        [&](Real t, Form& y) {
                            Form at = x[static_cast<std::size_t>(s)]->copy();
                            at.axpy(t, v);
                            std::vector<const Form*> xs = x;
                            xs[static_cast<std::size_t>(s)] = &at;
                            N->apply(xs, y);
                        },
                        Dv, 1e-5, (what + ", input " + std::to_string(s)).c_str());
                }
            };
            EdgeBoundOptions block = EdgeBound::Local;
            block.neighbourhood = RatioNeighbourhood::Block;
            EdgeBoundOptions smooth = EdgeBound::Local;
            smooth.ratio_bounds = RatioBounds::SmoothExtrema;
            for (const EdgeBoundOptions& b : {periodic ? EdgeBoundOptions(EdgeBound::Positive) : block, smooth}) {
                const std::string what = std::string(test::mapping_name(m)) + (periodic ? " periodic " : " box ") +
                                         std::to_string(static_cast<int>(b.bound)) +
                                         std::to_string(static_cast<int>(b.ratio_bounds));
                MassFluxRatioOptions r;
                r.reconstruction = DepthReconstruction::Weno;
                r.weno_epsilon = 1e-2;
                r.bound = b;
                check(MassFluxRatio::node(T1, r), {&h, &F, &G}, what + " ratio");
                TriskQOptions o;
                o.edge = QEdgeReconstruction::Weno;
                o.weno_upwind = QWenoUpwind::Smooth;
                o.weno_epsilon = 1e-2;
                o.bound = b;
                check(TriskQ::node(T1, o), {&q, &F, &u}, what + " Q");
            }
        }
}

namespace {

// A layer whose depth jumps by a factor of up to 1000 from cell to cell, per area.
Form uneven_layer(const SpacePtr& T2)
{
    Form h = test::random_form(T2);
    PetscScalar* a;
    PetscInt n;
    VecGetLocalSize(h.global_vec(), &n);
    VecGetArray(h.global_vec(), &a);
    for (PetscInt i = 0; i < n; ++i) a[i] = std::pow(10.0, -3 * std::min(std::abs(PetscRealPart(a[i])), Real(1)));
    VecRestoreArray(h.global_vec(), &a);
    VecPointwiseMult(h.global_vec(), h.global_vec(), trisk_cell_measures(T2).global_vec());
    return h;
}

// The areas of the straight 2-cells, around the points of the potential vorticity.
Form cell_areas(const DiscreteManifold& M)
{
    return M.space(2, Orientation::Straight)->from_function([](auto, auto v) { v[0] = 1; });
}

// (absolute vorticity) / R h for a random vorticity per area.
Form vorticity_over(const Form& h)
{
    const DiscreteManifold& M = h.space().manifold();
    const auto S2 = M.space(2, Orientation::Straight);
    Form eta = test::random_form(S2);
    VecPointwiseMult(eta.global_vec(), eta.global_vec(), cell_areas(M).global_vec());
    return trisk_potential_vorticity(eta, h, *TriskR::create(h.space_ptr()));
}

} // namespace

TEST(TriskBounds, CapOfTheCoefficientsByTheDepth)
{
    // Every entry of the matrix of Q times the depth of its column's edge is at most kappa max|eta| times that of W.
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            const auto S1 = c.M->space(1, Orientation::Straight), T1 = c.M->space(1, Orientation::Twisted);
            const auto T2 = c.M->space(2, Orientation::Twisted);
            const Form h = uneven_layer(T2), u = test::random_form(S1);
            const Form q = vorticity_over(h);
            const std::vector<Real> Rh = all_values((*TriskR::create(T2))(h)), around = all_values(cell_areas(*c.M)),
                                    qs = all_values(q);
            Real most = 0;
            for (std::size_t i = 0; i < qs.size(); ++i) most = std::max(most, std::abs(qs[i]) * Rh[i] / around[i]);
            Form he = T1->zeros();
            MassFlux::create(S1, PhiScheme::Combinatorial,
                             c.M->geometry().is_orthogonal() ? nullptr : HodgeStar::create(S1, HodgeOptions::galerkin()))
                ->edge_depth(h, he);
            const std::vector<Real> depth = all_values(he);
            Mat A = TriskW::create(T1)->assemble(MATAIJ);
            const Rows W = all_rows(A);
            MatDestroy(&A);
            // The largest |Q_ij| h_j / (max|eta| |W_ij|).
            const auto worst = [&](const TriskQOptions& o) {
                Mat B = TriskQ::create(T1, o)->fix_left(q)->assemble(MATAIJ);
                const Rows Q = all_rows(B);
                MatDestroy(&B);
                Real r = 0;
                for (std::size_t i = 0; i < Q.col.size(); ++i) {
                    std::map<PetscInt, Real> w;
                    for (std::size_t k = 0; k < W.col[i].size(); ++k) w[W.col[i][k]] += W.val[i][k];
                    for (std::size_t k = 0; k < Q.col[i].size(); ++k) {
                        const PetscInt j = Q.col[i][k];
                        if (std::abs(Q.val[i][k]) < 1e-14) continue;
                        r = std::max(r, std::abs(Q.val[i][k]) * depth[static_cast<std::size_t>(j)] /
                                            (most * std::max(std::abs(w[j]), Real(1e-300))));
                    }
                }
                return r;
            };
            for (QWallRule rule : {QWallRule::LoopMean, QWallRule::Plain})
                for (QEdgeReconstruction rec : {QEdgeReconstruction::Centered, QEdgeReconstruction::Weno}) {
                    const std::string what = c.label + " " + name(rec) + " rule " + std::to_string(static_cast<int>(rule));
                    TriskQOptions o;
                    o.edge = rec;
                    o.wall_rule = rule;
                    o.velocity = &u;
                    if (!c.M->geometry().is_orthogonal()) o.star = HodgeStar::create(S1, HodgeOptions::galerkin());
                    EXPECT_GT(worst(o), 3) << what << ": the data need no cap";
                    o.mass = &h;
                    for (Real kappa : {1.0, 3.0}) {
                        o.depth_ratio = kappa;
                        EXPECT_LT(worst(o), kappa * (1 + 1e-12)) << what;
                    }
                }
        }
}

TEST(TriskBounds, CappedQKeepsItsStructure)
{
    // Linear in its flux and antisymmetric for every wall rule, the same from the node and from the product with
    // frozen factors, and without effect on depths that vary by less than kappa.
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            const auto S1 = c.M->space(1, Orientation::Straight), T1 = c.M->space(1, Orientation::Twisted);
            const auto T2 = c.M->space(2, Orientation::Twisted), T0 = c.M->space(0, Orientation::Twisted);
            const Form u = test::random_form(S1);
            Form F = test::random_form(T1), G = test::random_form(T1);
            close_walls(F);
            close_walls(G);
            Form h = uneven_layer(T2);
            Form q = vorticity_over(h);
            const bool walls = c.label.find("box") != std::string::npos || c.label.find("channel") != std::string::npos;
            if (walls && !primal_twisted(*c.M))
                q.set_boundary_values(BoundaryRegion::all(), [](auto x, auto v) { v[0] = 3 + std::sin(5 * x[0] + 7 * x[1]); });
            const auto pair = TopologicalPairing::create(S1);
            for (QWallRule rule : {QWallRule::BoundaryData, QWallRule::LoopMean, QWallRule::Plain})
                for (const auto& [rec, bound] : {std::pair{QEdgeReconstruction::Centered, EdgeBound::None},
                                                 {QEdgeReconstruction::Centered, EdgeBound::Local},
                                                 {QEdgeReconstruction::Weno, EdgeBound::None}}) {
                    const std::string what = c.label + " " + name(rec) + " rule " + std::to_string(static_cast<int>(rule)) +
                                             " bound " + std::to_string(static_cast<int>(bound));
                    TriskQOptions o;
                    o.wall_rule = rule;
                    o.edge = rec;
                    o.velocity = &u;
                    o.flux = &F;
                    o.bound = bound;
                    if (!c.M->geometry().is_orthogonal()) o.star = HodgeStar::create(S1, HodgeOptions::galerkin());
                    const Form free = (*TriskQ::create(T1, o))(q, F);
                    o.depth_ratio = 2;
                    o.mass = &h;
                    const auto Q = TriskQ::create(T1, o);
                    EXPECT_FALSE(Q->is_linear_in_left());
                    EXPECT_FALSE(Q->has_exact_jacobian_left());
                    const Form QF = (*Q)(q, F), QG = (*Q)(q, G);
                    EXPECT_GT(test::diff_max(QF, free), 1) << what;
                    const Real a = (*pair)(QF, G), b = (*pair)(QG, F);
                    EXPECT_NEAR(a, -b, 1e-12 * (1 + std::abs(a))) << what;
                    Form sum = F.copy();
                    sum.axpy(-2.5, G);
                    Form lin = QF.copy();
                    lin.axpy(-2.5, QG);
                    EXPECT_LT(test::diff_max((*Q)(q, sum), lin), 1e-11) << what;
                    EXPECT_LT(test::diff_max((*Q->fix_left(q))(F), QF), 1e-12) << what;
                    Form y = S1->zeros();
                    TriskQ::node(T1, o)->apply({&q, &F, &u, &h}, y);
                    EXPECT_LT(test::diff_max(y, QF), 1e-12) << what;
                    EXPECT_LT(test::diff_max((*Q->linearization(q, F))(q), QF), 1e-11) << what;
                }
            // Depths between 1 and 1.9 and no edge value outside those of the ends.
            Form even = test::random_form(T2);
            VecAbs(even.global_vec());
            VecScale(even.global_vec(), 0.9);
            VecShift(even.global_vec(), 1);
            VecPointwiseMult(even.global_vec(), even.global_vec(), trisk_cell_measures(T2).global_vec());
            Form qe = vorticity_over(even);
            TriskQOptions o;
            o.wall_rule = QWallRule::Plain;
            const Form free = (*TriskQ::create(T1, o))(qe, F);
            o.depth_ratio = 2;
            o.mass = &even;
            EXPECT_LT(test::diff_max((*TriskQ::create(T1, o))(qe, F), free), 1e-12) << c.label;
        }
}

TEST(TriskBounds, CappedQOnAThinLayerInRotation)
{
    // A column falls onto a layer a thousandth as deep on a fast rotating plane (SSP-RK3). With the cap the layer
    // keeps its energy and speeds of the order of the wave speed; without it the fluid speeds up without limit.
    for (const auto& m : mappings)
        for (const bool periodic : {true, false}) {
            const int n = 12;
            const Real g = 10, f0 = 10, wave = std::sqrt(0.5 * g);
            const auto M = test::make_box_manifold(2, {n, n, 1}, {1, 1, 1}, {periodic, periodic, true}, m, 3);
            const auto S0 = M->space(0, Orientation::Straight), S1 = M->space(1, Orientation::Straight);
            const auto S2 = M->space(2, Orientation::Straight);
            const auto T1 = M->space(1, Orientation::Twisted), T2 = M->space(2, Orientation::Twisted);
            const auto R = TriskR::create(T2);
            const auto K = KineticEnergy::create(S1);
            const auto MF = MassFlux::create(S1);
            const auto d0 = ExteriorDerivative::create(S0), d1 = ExteriorDerivative::create(S1),
                       dt1 = ExteriorDerivative::create(T1);
            const Form area = trisk_cell_measures(T2);
            const auto closure = !periodic && primal_twisted(*M) ? TriskWallClosure::create(S1) : nullptr;
            const Form f = S2->from_function([&](auto, auto v) { v[0] = f0; });
            const auto run = [&](Real ratio) {
                Form h = T2->from_function([](auto x, auto v) {
                    const auto a = x[0] - 0.5, b = x[1] - 0.5;
                    const auto top = 1 - (a * a + b * b) / 0.06;
                    v[0] = 1e-3 + 0.5 * (top > 0 ? top : 0 * top);
                });
                Form u = S1->zeros(), F = T1->zeros();
                std::optional<Form> wall, wall0; // the circulations along the walls
                if (closure) wall.emplace(closure->wall_circulation_space()->zeros());
                MassFluxRatioOptions ro;
                ro.reconstruction = DepthReconstruction::Weno;
                ro.bound = EdgeBound::Positive;
                const auto r = MassFluxRatio::create(h, F, ro);
                TriskQOptions qo;
                qo.wall_rule = QWallRule::Plain;
                qo.bound = EdgeBound::Local;
                qo.flux = &F;
                qo.depth_ratio = ratio;
                qo.mass = &h;
                const auto Q = TriskQ::create(T1, qo);
                const auto energy = [&] {
                    Form e = (*K)(u), depth = T2->zeros();
                    e.axpy(g / 2, h);
                    VecPointwiseDivide(depth.global_vec(), h.global_vec(), area.global_vec());
                    PetscScalar v;
                    VecDot(depth.global_vec(), e.global_vec(), &v);
                    return PetscRealPart(v);
                };
                const Real e0 = energy(), end = 1.25 / wave;
                Real t = 0, fastest = 0;
                for (int step = 0; step < 400 && t < end && fastest < 1e3; ++step) {
                    const Real speed = n * u.norm_max();
                    fastest = std::max(fastest, speed);
                    const Real dt = std::min({0.2 / n / wave, 0.5 / (n * 8 * std::max(speed, Real(1e-12))), end - t});
                    const Form h0 = h.copy(), u0 = u.copy();
                    if (wall) wall0.emplace(wall->copy());
                    for (const auto& [a, b] : {std::pair{0.0, 1.0}, {0.75, 0.25}, {1.0 / 3, 2.0 / 3}}) {
                        if (wall) u.set_boundary_values(*wall);
                        MF->apply(h, u, F);
                        Form B = S0->zeros(), kg = (*K)(u);
                        kg.axpy(g, h);
                        VecPointwiseDivide(B.global_vec(), kg.global_vec(), area.global_vec());
                        Form eta = (*d1)(u);
                        eta.axpy(1, f);
                        Form du = (*Q)(trisk_potential_vorticity(eta, h, *R), F);
                        if (closure) {
                            closure->set_wall_bernoulli(du, B);
                            Form dw = wall->space_ptr()->zeros();
                            closure->wall_circulation_tendency(B, dw);
                            wall->axpy(dt, dw);
                            wall->scale(b);
                            wall->axpy(a, *wall0);
                        }
                        du.axpy(1, (*r->pairing_adjoint())((*d0)(B)));
                        const Form dh = (*dt1)((*r)(F));
                        h.axpy(-dt, dh);
                        u.axpy(-dt, du);
                        h.scale(b);
                        u.scale(b);
                        h.axpy(a, h0);
                        u.axpy(a, u0);
                    }
                    t += dt;
                }
                struct End {
                    Real speed, energy;
                    bool done;
                };
                return End{fastest, energy() / e0 - 1, t >= end};
            };
            const std::string what = std::string(test::mapping_name(m)) + (periodic ? " periodic" : " box");
            const auto with = run(2), without = run(0);
            EXPECT_TRUE(with.done) << what;
            EXPECT_LT(with.speed, 15) << what;
            EXPECT_LT(std::abs(with.energy), 1e-2) << what;
            EXPECT_TRUE(without.speed > 5 * with.speed || !without.done) << what << " " << without.speed;
        }
}

TEST(TriskBounds, DerivativesOfTheCappedQ)
{
    // Taylor tests of the node in every input on a layer where most coefficients are capped, for every wall rule.
    for (const auto& m : mappings)
        for (const QWallRule rule : {QWallRule::BoundaryData, QWallRule::LoopMean, QWallRule::Plain}) {
            const auto M = test::make_box_manifold(2, {12, 12, 1}, {1, 0.7, 1}, {false, false, true}, m, 3);
            const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
            const Form h = uneven_layer(M->space(2, Orientation::Twisted)), F = test::random_form(T1),
                       u = test::random_form(S1);
            Form q = vorticity_over(h);
            if (!primal_twisted(*M))
                q.set_boundary_values(BoundaryRegion::all(), [](auto x, auto v) { v[0] = 30 + 10 * x[0]; });
            TriskQOptions o;
            o.wall_rule = rule;
            o.edge = QEdgeReconstruction::Weno;
            o.weno_upwind = QWenoUpwind::Smooth;
            o.bound = EdgeBound::Local;
            o.depth_ratio = 2;
            const auto N = TriskQ::node(T1, o);
            ASSERT_EQ(N->num_inputs(), 4);
            EXPECT_FALSE(N->has_exact_derivative(0) || N->has_exact_derivative(3));
            EXPECT_FALSE(N->has_approximate_derivative(3));
            const std::vector<const Form*> x = {&q, &F, &u, &h};
            const std::string what = std::string(test::mapping_name(m)) + " rule " + std::to_string(static_cast<int>(rule));
            o.velocity = &u;
            o.flux = &F;
            o.mass = &h;
            const auto Q = TriskQ::create(T1, o);
            for (int s = 0; s < 4; ++s) {
                // Relative changes: q and h range over three decades.
                Form v = test::random_form(N->input(s));
                if (s == 0 || s == 3) VecPointwiseMult(v.global_vec(), v.global_vec(), x[static_cast<std::size_t>(s)]->global_vec());
                const auto D = N->piecewise_derivative(s, x);
                const Form Dv = (*D)(v);
                test::detail::expect_taylor(
                    [&](Real t, Form& y) {
                        Form at = x[static_cast<std::size_t>(s)]->copy();
                        at.axpy(t, v);
                        std::vector<const Form*> xs = x;
                        xs[static_cast<std::size_t>(s)] = &at;
                        N->apply(xs, y);
                    },
                    Dv, 1e-6, (what + ", input " + std::to_string(s)).c_str());
                if (s == 3) EXPECT_LT(test::diff_max((*Q->mass_derivative(q, F))(v), Dv), 1e-10) << what;
            }
        }
}

TEST(TriskBounds, Validation)
{
    const auto M = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {true, true, true},
                                           GridMapping::straight_on_primal(), 2);
    const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
    const auto T0 = M->space(0, Orientation::Twisted);
    const Form h = trisk_cell_measures(M->space(2, Orientation::Twisted)), F = test::random_form(T1),
               u = test::random_form(S1), q = test::random_form(T0);
    const auto ratio = [&](const EdgeBoundOptions& b) {
        MassFluxRatioOptions o;
        o.bound = b;
        return MassFluxRatio::create(h, F, o);
    };
    EXPECT_NO_THROW((void)ratio(EdgeBound::Local));
    EdgeBoundOptions b = EdgeBound::Local;
    b.ratio_bounds = RatioBounds::SmoothExtrema; // three cells
    EXPECT_THROW((void)ratio(b), TypeError);
    b = EdgeBound::Positive;
    b.kappa = 0.5;
    EXPECT_THROW((void)ratio(b), TypeError);
    b = EdgeBound::Local;
    b.band = 0;
    EXPECT_THROW((void)ratio(b), TypeError);
    b.band = 1;
    b.upper = -1; // below the lower bound of a depth
    EXPECT_THROW((void)ratio(b), TypeError);

    TriskQOptions o;
    o.bound = EdgeBound::Local;
    EXPECT_THROW((void)TriskQ::create(T1, o), TypeError); // no flux
    o.flux = &u;
    EXPECT_THROW((void)TriskQ::create(T1, o), TypeError);
    o.flux = &F;
    const auto Q = TriskQ::create(T1, o);
    EXPECT_THROW((void)Q->fix_right(F), TypeError);
    EXPECT_THROW((void)Q->exact_jacobian_left(q, F), TypeError);
    EXPECT_NO_THROW((void)Q->piecewise_jacobian_left(q, F));

    o = {};
    o.depth_ratio = 2;
    EXPECT_THROW((void)TriskQ::create(T1, o), TypeError); // no mass
    o.mass = &F;
    EXPECT_THROW((void)TriskQ::create(T1, o), TypeError);
    o.mass = &h;
    EXPECT_NO_THROW((void)TriskQ::create(T1, o));
    EXPECT_THROW((void)TriskQ::create(T1, o)->fix_right(F), TypeError);
    o.scheme = QScheme::Accurate;
    EXPECT_THROW((void)TriskQ::create(T1, o), TypeError);
    o.scheme = QScheme::EnergyConserving;
    o.depth_ratio = 0.5;
    EXPECT_THROW((void)TriskQ::create(T1, o), TypeError);
    EXPECT_EQ(TriskQ::create(T1)->mass_derivative(q, F), nullptr); // no cap
}
