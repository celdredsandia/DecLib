// The skew-symmetric split form of the centered Lie derivative, with SAT and
// strong inflow on non-periodic grids.
#include "common.hpp"

#include <cmath>

using namespace declib;

namespace {

SpacePtr flux_space(const std::shared_ptr<const DiscreteManifold>& M)
{
    return M->space(M->dimension() - 1, Orientation::Twisted);
}

Form flux_of(const SpacePtr& XS, const test::VectorField& U, bool exterior)
{
    const int n = XS->manifold().dimension();
    Form X = XS->from_vector_field(test::vector_of(U, n), FieldKind::NMinusOneForm, {6});
    if (exterior) X.set_exterior_values(test::vector_of(U, n), FieldKind::NMinusOneForm, {6});
    return X;
}

const Real cvel[3] = {0.7, -0.45, 0.35};

test::VectorField constant_velocity()
{
    return [](std::span<const Real> x, Real* v) {
        for (std::size_t a = 0; a < x.size(); ++a) v[a] = cvel[a];
    };
}

// Solid-body rotation about the box centre in the (x, y) plane (x in 1D: a constant).
test::VectorField rotation()
{
    return [](std::span<const Real> x, Real* v) {
        if (x.size() == 1) {
            v[0] = 0.6;
            return;
        }
        v[0] = -(x[1] - 0.5);
        v[1] = x[0] - 0.5;
        if (x.size() == 3) v[2] = 0.3;
    };
}

// A smooth scalar and its gradient.
Real phi(std::span<const Real> x)
{
    Real r = 1;
    for (std::size_t a = 0; a < x.size(); ++a) r *= std::sin(test::pi * (x[a] + 0.1 * (a + 1)));
    return r + 0.5 * x[0];
}

Real dphi(std::span<const Real> x, std::size_t b)
{
    Real r = 1;
    for (std::size_t a = 0; a < x.size(); ++a)
        r *= a == b ? test::pi * std::cos(test::pi * (x[a] + 0.1 * (a + 1)))
                    : std::sin(test::pi * (x[a] + 0.1 * (a + 1)));
    return r + (b == 0 ? 0.5 : 0);
}

const FormFunction phi_f = [](std::span<const Real> x, std::span<Scalar> out) { out[0] = phi(x); };

FormFunction lie_phi(const test::VectorField& U)
{
    return [U](std::span<const Real> x, std::span<Scalar> out) {
        Real v[3];
        U(x, v);
        out[0] = 0;
        for (std::size_t b = 0; b < x.size(); ++b) out[0] += v[b] * dphi(x, b);
    };
}

// |M| as a form of the domain's layout (0-forms on the primal complex: the
// dual n-cells sit at the vertices).
Form abs_mass(const SpacePtr& V)
{
    const OpPtr M = mass(V);
    Form one = V->zeros();
    one.fill(1);
    Form m = M->range()->zeros();
    M->apply(one, m);
    Form out = V->zeros();
    VecCopy(m.global_vec(), out.global_vec());
    VecAbs(out.global_vec());
    return out;
}

// sum_i |M_ii| a_i b_i
Real energy_product(const Form& m, const Form& a, const Form& b)
{
    Form t = a.copy();
    VecPointwiseMult(t.global_vec(), t.global_vec(), m.global_vec());
    return test::dot(t, b);
}

std::shared_ptr<const DiscreteManifold> open_box(int n, PetscInt N)
{
    return test::make_manifold(n, N, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
}

// Max-norm error of L phi against X . grad phi, with exact inflow data.
Real consistency_error(int n, PetscInt N, const test::VectorField& U, SkewInflow inflow)
{
    const auto M = open_box(n, N);
    const auto XS = flux_space(M);
    const Form X = flux_of(XS, U, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto L = SkewLieDerivative::create(X, V, ExtrusionScheme::centered(), inflow);
    Form a = test::from_components(V, phi_f, {6});
    a.set_exterior_values(phi_f, {6});
    Form got = V->zeros();
    L->apply(a, got);
    Form want = test::from_components(V, lie_phi(U), {6});
    if (inflow == SkewInflow::Strong) VecPointwiseMult(want.global_vec(), want.global_vec(), [&] {
        Form k = V->zeros();
        k.fill(1);
        k.axpy(-1, L->inflow_cells());
        return k;
    }().global_vec());
    return test::diff_max(got, want) / want.norm_max();
}

} // namespace

TEST(SkewLie, PeriodicIsTheSplitOfTheCenteredLieDerivative)
{
    for (int n : {1, 2, 3})
        for (int k = 0; k <= n; ++k) {
            const auto M = test::make_manifold(n, n == 3 ? 4 : 8, true);
            const auto XS = flux_space(M);
            const Form X = flux_of(XS, test::smooth_velocity(), false);
            const auto V = M->space(k, Orientation::Straight);
            const auto S = SkewLieDerivative::create(X, V, ExtrusionScheme::centered());
            EXPECT_FALSE(S->bounded());
            const OpPtr A = lie_derivative(X, V, ExtrusionScheme::centered());
            const OpPtr Mk = mass(V);
            const OpPtr want = 0.5 * (A - inverse(Mk) * A->pairing_adjoint() * Mk);
            const Form a = test::random_form(V);
            Form got = V->zeros(), ref = V->zeros();
            S->apply(a, got);
            want->apply(a, ref);
            EXPECT_LT(test::diff_max(got, ref), 1e-12 * (1 + ref.norm_max())) << n << " " << k;
            EXPECT_EQ(S->boundary_energy_rate(a), 0);
        }
}

TEST(SkewLie, BoundaryFormIsTheFluxThroughTheBoundary)
{
    // Constant X: B_ii is X . n times the boundary measure of the dual cell,
    // negative on inflow, and sums to zero over the boundary.
    for (int n : {1, 2, 3}) {
        const PetscInt N = n == 3 ? 6 : 12; // at least the stencil width (3) per rank on 4 ranks
        const Real h = 1.0 / N;
        const auto M = open_box(n, N);
        const auto XS = flux_space(M);
        const Form X = flux_of(XS, constant_velocity(), true);
        const auto V = M->space(0, Orientation::Straight);
        const auto L = SkewLieDerivative::create(X, V, ExtrusionScheme::centered());
        ASSERT_TRUE(L->bounded());
        const Form& B = L->boundary_form();
        Real sum = 0;
        VecSum(B.global_vec(), &sum);
        EXPECT_NEAR(sum, 0, 1e-12) << n;
        // A vertex inside a face has the whole dual face, h^(n-1): the extremes
        // are the faces normal to the fastest axis.
        Real lo = 0, hi = 0;
        VecMin(B.global_vec(), nullptr, &lo);
        VecMax(B.global_vec(), nullptr, &hi);
        Real cmax = 0;
        for (int a = 0; a < n; ++a) {
            cmax = std::max(cmax, std::abs(cvel[a]));
        }
        EXPECT_NEAR(lo, -cmax * std::pow(h, n - 1), 1e-12) << n;
        EXPECT_NEAR(hi, cmax * std::pow(h, n - 1), 1e-12) << n;
        // Inflow cells are where B < 0.
        Form t = L->inflow_cells().copy();
        VecPointwiseMult(t.global_vec(), t.global_vec(), B.global_vec());
        Real tin = 0;
        VecSum(t.global_vec(), &tin);
        EXPECT_LT(tin, 0);
    }
}

TEST(SkewLie, EnergyChangesByTheBoundaryTerms)
{
    // SAT: -<alpha, |M| L alpha> = boundary_energy_rate(alpha) to round-off,
    // for any alpha and data, with a constant and a rotating X. Strong: for
    // alpha zero on the inflow cells the rate is the outflow loss
    // -1/2 alpha^T B_out alpha (the split part conserves energy).
    for (int n : {1, 2, 3})
        for (const auto& U : {constant_velocity(), rotation()})
            for (SkewInflow inflow : {SkewInflow::Sat, SkewInflow::Strong}) {
                const PetscInt N = n == 3 ? 6 : 12;
                const auto M = open_box(n, N);
                const auto XS = flux_space(M);
                const Form X = flux_of(XS, U, true);
                const auto V = M->space(0, Orientation::Straight);
                const auto L = SkewLieDerivative::create(X, V, ExtrusionScheme::centered(), inflow);
                const Form m = abs_mass(V);
                Form a = test::random_form(V);
                Real want = 0;
                if (inflow == SkewInflow::Sat) {
                    a.set_exterior_values(
                        [](std::span<const Real> x, std::span<Scalar> o) { o[0] = std::cos(3 * x[0]) + 0.2; });
                    want = L->boundary_energy_rate(a);
                } else {
                    Form in = a.copy();
                    VecPointwiseMult(in.global_vec(), in.global_vec(), L->inflow_cells().global_vec());
                    a.axpy(-1, in);
                    Form bo = L->boundary_form().copy(), a2 = a.copy();
                    VecPointwiseMax(bo.global_vec(), bo.global_vec(), V->zeros().global_vec());
                    VecPointwiseMult(a2.global_vec(), a2.global_vec(), a.global_vec());
                    want = -0.5 * test::dot(bo, a2);
                    EXPECT_NEAR(L->boundary_energy_rate(a), want, 1e-12 * (1 + std::abs(want)));
                }
                Form y = V->zeros();
                L->apply(a, y);
                const Real rate = -energy_product(m, a, y);
                if (inflow == SkewInflow::Strong) EXPECT_LE(want, 1e-14); // a loss
                EXPECT_NEAR(rate, want, 1e-11 * (1 + std::abs(want))) << n << " " << int(inflow);
            }
}

TEST(SkewLie, ConsistentWithTheLieDerivativeOfZeroForms)
{
    // With exact data, L phi approximates X . grad phi: first order in the
    // max norm (the one-sided boundary rows), for a constant and a rotating
    // (divergence-free, Killing) X.
    for (int n : {1, 2})
        for (const auto& U : {constant_velocity(), rotation()})
            for (SkewInflow inflow : {SkewInflow::Sat, SkewInflow::Strong}) {
                const PetscInt N = n == 1 ? 32 : 16;
                const Real e1 = consistency_error(n, N, U, inflow), e2 = consistency_error(n, 2 * N, U, inflow);
                EXPECT_LT(e2, 0.1) << n;
                EXPECT_GT(std::log2(e1 / e2), 0.9) << n << " " << int(inflow) << ": " << e1 << " " << e2;
            }
}

TEST(SkewLie, StrongInflowSetsTheInflowCellsToTheData)
{
    const auto M = open_box(2, 8);
    const auto XS = flux_space(M);
    const Form X = flux_of(XS, constant_velocity(), true);
    const auto V = M->space(0, Orientation::Straight);
    const auto L = SkewLieDerivative::create(X, V, ExtrusionScheme::centered(), SkewInflow::Strong);
    Form a = test::random_form(V);
    a.set_exterior_values(phi_f, {6});
    L->impose_inflow(a);
    const Form want = test::from_components(V, phi_f, {6});
    Form d = a.copy();
    d.axpy(-1, want);
    VecPointwiseMult(d.global_vec(), d.global_vec(), L->inflow_cells().global_vec());
    EXPECT_LT(d.norm_max(), 1e-12);
    Real nin = 0;
    VecSum(L->inflow_cells().global_vec(), &nin);
    // X = (0.7, -0.45) enters through x = 0 (9 vertices) and y = 1, where the
    // corner (1, 1) has a net outflow: 9 + 7.
    EXPECT_EQ(nin, 16);
    // Rows of the inflow cells are zero.
    Form y = V->zeros();
    L->apply(a, y);
    VecPointwiseMult(y.global_vec(), y.global_vec(), L->inflow_cells().global_vec());
    EXPECT_EQ(y.norm_max(), 0);
}

TEST(SkewLie, RejectsWhatItCannotDo)
{
    const auto M = open_box(2, 8);
    const Form X = flux_of(flux_space(M), constant_velocity(), true);
    EXPECT_THROW((void)SkewLieDerivative::create(X, M->space(1, Orientation::Straight), ExtrusionScheme::centered()),
                 TypeError);
    EXPECT_THROW((void)SkewLieDerivative::create(X, M->space(0, Orientation::Twisted), ExtrusionScheme::centered()),
                 TypeError); // hosted on the dual complex
    EXPECT_THROW((void)SkewLieDerivative::create(X, M->space(0, Orientation::Straight), ExtrusionScheme::weno(5)),
                 TypeError);
    EXPECT_THROW((void)SkewLieDerivative::create(
                     X, M->space(FormType{0, Orientation::Straight, Bundle::tangent(2)}), ExtrusionScheme::centered()),
                 TypeError);
}
