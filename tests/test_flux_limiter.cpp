// Face values of cell values, their extrema over the neighbours and the flux limiter: the donor cell and the WENO line
// against exact values in the interior and next to walls, the bounds a limited step keeps (exactly the documented
// theorem, in 1D to 3D, on both grid mappings, with vacuum and with empty bounds), and refusals.
#include <algorithm>
#include <cmath>

#include "mapped_common.hpp"
#include "operator_contract.hpp"

#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/flux_limiter.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

std::string label(int n, bool periodic, const GridMapping& m)
{
    return std::to_string(n) + "D " + (periodic ? "periodic " : "walls ") + test::mapping_name(m);
}

// Runs f(density space, label) on every dimension, boundary and mapping.
template <class F>
void on_grids(F&& f, int width = 1)
{
    for (int n : {1, 2, 3})
        for (bool periodic : {true, false})
            for (const GridMapping& m : mappings) {
                const auto M = test::make_manifold(n, n == 1 ? 24 : n == 2 ? 14 : 12, periodic, m, 1, PETSC_COMM_WORLD, width);
                const std::string what = label(n, periodic, m);
                SCOPED_TRACE(what);
                f(M->space(n, Orientation::Twisted), what);
            }
}

// x with each owned entry replaced by f of it.
template <class F>
Form map(const Form& x, F&& f)
{
    Form y = x.space().zeros();
    PetscInt n = 0;
    const PetscScalar* a = nullptr;
    PetscScalar* b = nullptr;
    VecGetLocalSize(x.global_vec(), &n);
    VecGetArrayRead(x.global_vec(), &a);
    VecGetArray(y.global_vec(), &b);
    for (PetscInt i = 0; i < n; ++i) b[i] = f(a[i]);
    VecRestoreArray(y.global_vec(), &b);
    VecRestoreArrayRead(x.global_vec(), &a);
    return y;
}

Form times(const Form& a, const Form& b)
{
    Form c = a.space().zeros();
    VecPointwiseMult(c.global_vec(), a.global_vec(), b.global_vec());
    return c;
}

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

// a - b
Form minus(const Form& a, const Form& b)
{
    Form c = a.space().zeros();
    VecWAXPY(c.global_vec(), -1, b.global_vec(), a.global_vec());
    return c;
}

// a / b, 0 where b = 0.
Form ratio(const Form& a, const Form& b)
{
    Form inverse = map(b, [](Real v) { return v != 0 ? 1 / v : 0; });
    return times(a, inverse);
}

} // namespace

TEST(FluxLimiter, FaceValuesOfConstantCellsAreTheConstant)
{
    for (FaceReconstruction r : {FaceReconstruction::Centered, FaceReconstruction::Upwind, FaceReconstruction::Weno})
        for (int order : {3, 5}) {
            on_grids([&](const SpacePtr& V, const std::string&) {
                FaceValueOptions o;
                o.reconstruction = r;
                o.weno_order = order;
                const auto op = FaceValue::create(V, o);
                Form c = V->zeros();
                c.fill(3.25);
                const Form F = test::random_form(op->input(1));
                Form y = op->range()->zeros();
                op->apply({&c, &F}, y);
                EXPECT_NEAR(minimum(y), 3.25, 1e-13);
                EXPECT_NEAR(maximum(y), 3.25, 1e-13);
            }, 3);
            if (r != FaceReconstruction::Weno) break;
        }
}

TEST(FluxLimiter, UpwindFaceValueIsTheCellTheFluxLeaves)
{
    // With F the unit flux of one sign, -d~(c_up F) of a cell loses its own c on the side the flux leaves by: the sum
    // over all cells of c_up F's losses is what outflow() says of the weighted flux, and equals the sum of c times the
    // number of faces it leaves by, cell by cell.
    on_grids([](const SpacePtr& V, const std::string&) {
        const auto up = FaceValue::create(V);
        const auto lim = FluxLimiter::create(V);
        const Form c = map(test::random_form(V), [](Real v) { return 2 + v; });
        const Form F = test::random_form(lim->fluxes());
        Form s = up->range()->zeros(), out = V->zeros(), weighted = V->zeros();
        up->apply({&c, &F}, s);
        lim->outflow(F, out);
        lim->outflow(times(s, F), weighted);
        EXPECT_LT(test::diff_max(weighted, times(c, out)), 1e-13);
        // outflow - inflow = d~ F, with the signs of the exterior derivative.
        const auto d = ExteriorDerivative::create(lim->fluxes());
        Form in = V->zeros();
        lim->outflow(map(F, [](Real v) { return -v; }), in);
        EXPECT_LT(test::diff_max(minus(out, in), (*d)(F)), 1e-13);
    });
}

TEST(FluxLimiter, WenoFaceValuesConvergeAtTheirOrder)
{
    // Averages of a smooth function over the cells of a periodic line, against its value at the faces.
    const Real k = 2 * test::pi;
    for (const GridMapping& m : mappings)
        for (int order : {3, 5})
            for (Real direction : {1.0, -1.0}) {
                std::array<Real, 2> error{};
                for (int level : {0, 1}) {
                    const int N = 32 << level;
                    const auto M = test::make_manifold(1, N, true, m, 1, PETSC_COMM_WORLD, 3);
                    const auto V = M->space(1, Orientation::Twisted);
                    FaceValueOptions o;
                    o.reconstruction = FaceReconstruction::Weno;
                    o.weno_order = order;
                    o.weno_epsilon = 1; // the linear weights to leading order, for the order of a smooth function
                    const auto op = FaceValue::create(V, o);
                    Form c = test::from_components(V, [k](std::span<const Real> x, std::span<Scalar> v) { v[0] = std::sin(k * x[0]); });
                    VecScale(c.global_vec(), N);
                    Form F = op->range()->zeros();
                    F.fill(direction);
                    const Form exact =
                        test::from_components(op->range(), [k](std::span<const Real> x, std::span<Scalar> v) { v[0] = std::sin(k * x[0]); });
                    Form y = op->range()->zeros();
                    op->apply({&c, &F}, y);
                    error[static_cast<std::size_t>(level)] = test::diff_max(y, exact);
                }
                EXPECT_GT(std::log2(error[0] / error[1]), order - 0.3) << order << " " << direction;
            }
}

TEST(FluxLimiter, WenoFaceValuesConvergeOnUnequalCells)
{
    // As above on x = eta + 0.06 sin(2 pi eta).
    const Real k = 2 * test::pi;
    for (const GridMapping& m : mappings)
        for (const WenoWeights weights : {WenoWeights::JiangShu, WenoWeights::Z})
            for (Real direction : {1.0, -1.0}) {
                std::array<Real, 2> error{};
                for (int level : {0, 1}) {
                    const auto M = test::mapped::analytic_manifold(1, {true, true, true}, [k](auto& o) {
                        o.map = test::mapped::per_point(1, [k](const Real* xi, Real* x) { x[0] = xi[0] + 0.06 * std::sin(k * xi[0]); }, 1);
                    }, {64 << level, 1, 1}, m, 3);
                    const auto V = M->space(1, Orientation::Twisted);
                    FaceValueOptions o;
                    o.reconstruction = FaceReconstruction::Weno;
                    o.weno_epsilon = 1;
                    o.weno_weights = weights;
                    const auto op = FaceValue::create(V, o);
                    Form c = V->from_function([k](auto x, auto v) { v[0] = std::sin(k * x[0]); }, Quadrature{10});
                    const Form volume = V->from_function([](auto, auto v) { v[0] = 1; }, Quadrature{10});
                    VecPointwiseDivide(c.global_vec(), c.global_vec(), volume.global_vec());
                    Form F = op->range()->zeros();
                    F.fill(direction);
                    const Form exact = op->range()->from_function([k](auto x, auto v) { v[0] = std::sin(k * x[0]); });
                    Form y = op->range()->zeros();
                    op->apply({&c, &F}, y);
                    error[static_cast<std::size_t>(level)] = test::diff_max(y, exact);
                }
                EXPECT_GT(std::log2(error[0] / error[1]), 4.6) << test::mapping_name(m) << " " << direction;
            }
}

TEST(FluxLimiter, FaceValuesNextToWallsStayWithinTheirCells)
{
    // WENO falls back where the line runs out of cells: no value beyond a wall (a zero) enters, so values of cells
    // that are 1 + 1e-3 (noise) give faces near 1 everywhere.
    for (int order : {3, 5})
        on_grids([&](const SpacePtr& V, const std::string&) {
            FaceValueOptions o;
            o.reconstruction = FaceReconstruction::Weno;
            o.weno_order = order;
            const auto op = FaceValue::create(V, o);
            const Form c = map(test::random_form(V), [](Real v) { return 1 + 1e-3 * v; });
            const Form F = test::random_form(op->input(1));
            Form y = op->range()->zeros();
            op->apply({&c, &F}, y);
            EXPECT_GT(minimum(y), 0.99);
            EXPECT_LT(maximum(y), 1.01);
        }, 3);
}

TEST(FluxLimiter, NeighbourExtremaEncloseTheCellsBesideEachFace)
{
    on_grids([](const SpacePtr& V, const std::string&) {
        const auto lo = NeighbourExtremum::create(V, Extremum::Minimum), hi = NeighbourExtremum::create(V, Extremum::Maximum);
        const Form c = map(test::random_form(V), [](Real v) { return 5 + v; });
        Form l = V->zeros(), h = V->zeros();
        lo->apply({&c}, l);
        hi->apply({&c}, h);
        EXPECT_GE(minimum(minus(c, l)), 0.0);
        EXPECT_GE(minimum(minus(h, c)), 0.0);
        EXPECT_GE(minimum(l), minimum(c)); // no zero from beyond a wall
        EXPECT_LE(maximum(h), maximum(c));
        // One cell raised: it and its 2n neighbours (fewer at a wall) see it.
        Form one = V->zeros(), seen = V->zeros();
        const PetscInt where = V->global_size() / 2;
        PetscMPIInt rank = 0;
        MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
        if (rank == 0) VecSetValue(one.global_vec(), where, 1, INSERT_VALUES);
        VecAssemblyBegin(one.global_vec());
        VecAssemblyEnd(one.global_vec());
        hi->apply({&one}, seen);
        PetscScalar count = 0;
        VecSum(seen.global_vec(), &count);
        const int n = V->manifold().dimension();
        EXPECT_GE(count, n + 1.0);
        EXPECT_LE(count, 2.0 * n + 1.0);
    });
}

TEST(FluxLimiter, LimitedStepsKeepTheirBounds)
{
    // The theorem of the header: h1 = h0 - d F and a1 = a0 - d(sigma F) with a wild high-order ratio. The outflow of F
    // is 0.9 h0 in the worst cell, some cells are nearly empty, and the tracer is zero in half of them.
    on_grids([](const SpacePtr& V, const std::string& what) {
        const auto lim = FluxLimiter::create(V);
        const auto up = FaceValue::create(V);
        const auto d = ExteriorDerivative::create(lim->fluxes());
        const Form h0 = map(test::random_form(V), [](Real v) { return v > -0.8 ? 1 + 0.5 * v : 1e-8; });
        const Form c0 = map(test::random_form(V), [](Real v) { return std::max(v, 0.0); });
        const Form a0 = times(c0, h0);
        Form F = test::random_form(lim->fluxes()), out = V->zeros();
        // Scale each face by what both of its cells allow: the smallest h0 / outflow of the two is the upwind value of
        // the ratio, so use a limiter against zero.
        Form cap = lim->fluxes()->zeros();
        cap.fill(1);
        const Form zero = V->zeros();
        const Form room = map(h0, [](Real v) { return 0.9 * v; });
        lim->factors(room, &zero, nullptr, F, cap);
        F = times(cap, F);
        lim->outflow(F, out);
        ASSERT_LE(maximum(minus(out, h0)), 0.0) << what;
        const Form h1 = minus(h0, (*d)(F));
        ASSERT_GT(minimum(h1), 0.0);
        Form cup = lim->fluxes()->zeros();
        up->apply({&c0, &F}, cup);
        const Form wild = map(test::random_form(lim->fluxes()), [](Real v) { return 0.5 + 2 * v; });
        const Form low = minus(a0, (*d)(times(cup, F)));
        const Form A = times(minus(wild, cup), F);
        Form cmin = V->zeros(), cmax = V->zeros();
        NeighbourExtremum::create(V, Extremum::Minimum)->apply({&c0}, cmin);
        NeighbourExtremum::create(V, Extremum::Maximum)->apply({&c0}, cmax);
        const Form lower = times(cmin, h1), upper = times(cmax, h1);
        const auto step = [&](const Form& theta) { return minus(low, (*d)(times(theta, A))); };
        // The low order alone keeps the bounds, the wild flux does not.
        EXPECT_GE(minimum(minus(low, lower)), -1e-14);
        EXPECT_GE(minimum(minus(upper, low)), -1e-14);
        Form theta = lim->fluxes()->zeros();
        theta.fill(1);
        EXPECT_LT(minimum(minus(step(theta), lower)), -1e-3);
        lim->factors(low, &lower, &upper, A, theta);
        EXPECT_GE(minimum(theta), 0.0);
        EXPECT_LE(maximum(theta), 1.0);
        EXPECT_GT(maximum(theta), 0.5); // it does not just return the low order
        const Form a1 = step(theta);
        EXPECT_GE(minimum(minus(a1, lower)), -1e-14);
        EXPECT_GE(minimum(minus(upper, a1)), -1e-14);
        // Only a lower bound: positivity, with larger factors.
        Form positive = lim->fluxes()->zeros();
        positive.fill(1);
        lim->factors(low, &zero, nullptr, A, positive);
        EXPECT_GE(minimum(step(positive)), -1e-14);
        EXPECT_GT(minimum(minus(positive, theta)), -1e-12);
        // The factors do not exceed the ones given.
        Form half = lim->fluxes()->zeros();
        half.fill(0.5);
        lim->factors(low, &lower, &upper, A, half);
        EXPECT_LT(test::diff_max(half, map(theta, [](Real v) { return std::min(v, 0.5); })), 1e-14);
        // Conservation: the limited fluxes move the same total.
        PetscScalar before = 0, after = 0;
        VecSum(a0.global_vec(), &before);
        VecSum(a1.global_vec(), &after);
        if (what.find("periodic") != std::string::npos) {
            EXPECT_NEAR(before, after, 1e-12 * std::abs(before));
        }
    });
}

TEST(FluxLimiter, FluxesWithinTheBoundsAreNotLimited)
{
    on_grids([](const SpacePtr& V, const std::string&) {
        const auto lim = FluxLimiter::create(V);
        Form a = V->zeros(), lower = V->zeros(), upper = V->zeros(), theta = lim->fluxes()->zeros();
        a.fill(1);
        upper.fill(2);
        theta.fill(1);
        const Form A = map(test::random_form(lim->fluxes()), [](Real v) { return 0.1 * v; });
        lim->factors(a, &lower, &upper, A, theta);
        EXPECT_EQ(minimum(theta), 1.0);
        // No flux at all, and a cell at its bound.
        lower.fill(1);
        const Form none = lim->fluxes()->zeros();
        lim->factors(a, &lower, &upper, none, theta);
        EXPECT_EQ(minimum(theta), 1.0);
    });
}

TEST(FluxLimiter, FaceValueIsADifferentiableNode)
{
    const auto M = test::make_manifold(2, 12, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto V = M->space(2, Orientation::Twisted);
    for (FaceReconstruction r : {FaceReconstruction::Centered, FaceReconstruction::Upwind, FaceReconstruction::Weno}) {
        FaceValueOptions o;
        o.reconstruction = r;
        o.weno_epsilon = 1e-2;
        const auto op = FaceValue::create(V, o);
        const Form c = test::random_form(V), F = test::random_form(op->input(1));
        test::check_linear_contract(op->derivative(0, {&c, &F}), "face value");
    }
}

TEST(FluxLimiter, Refusals)
{
    const auto M = test::make_manifold(2, 12, true);
    const auto V = M->space(2, Orientation::Twisted);
    EXPECT_THROW(FaceValue::create(nullptr), TypeError);
    EXPECT_THROW(FaceValue::create(M->space(2, Orientation::Straight)), TypeError);
    EXPECT_THROW(FaceValue::create(M->space(1, Orientation::Twisted)), TypeError);
    EXPECT_THROW(NeighbourExtremum::create(M->space(0, Orientation::Straight), Extremum::Minimum), TypeError);
    EXPECT_THROW(FluxLimiter::create(M->space(1, Orientation::Twisted)), TypeError);
    FaceValueOptions o;
    o.reconstruction = FaceReconstruction::Weno;
    EXPECT_THROW(FaceValue::create(V, o), TypeError); // stencil width 1
    o.weno_order = 4;
    EXPECT_THROW(FaceValue::create(V, o), TypeError);
    o.weno_order = 3;
    o.weno_epsilon = 0;
    EXPECT_THROW(FaceValue::create(V, o), TypeError);
    const auto lim = FluxLimiter::create(V);
    Form a = V->zeros(), theta = lim->fluxes()->zeros();
    EXPECT_THROW(lim->factors(theta, nullptr, nullptr, theta, theta), TypeError);
    EXPECT_THROW(lim->factors(a, &theta, nullptr, theta, theta), TypeError);
    EXPECT_THROW(lim->factors(a, nullptr, nullptr, a, theta), TypeError);
    EXPECT_THROW(lim->factors(a, nullptr, nullptr, theta, a), TypeError);
    EXPECT_THROW(lim->outflow(a, a), TypeError);
}
