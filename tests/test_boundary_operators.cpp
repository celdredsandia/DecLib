// Topological pairings, inner products and Hodge stars of the domain and of
// its boundary.
#include "common.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

// The orientation hosted on the primal complex under a mapping.
Orientation primal_orientation(const GridMapping& m)
{
    return m == GridMapping::straight_on_primal() ? Orientation::Straight : Orientation::Twisted;
}

// A manifold on [0, L0] x [0, L1] x [0, L2] with non-periodic boundaries.
std::shared_ptr<const DiscreteManifold> box_manifold(int n, std::array<PetscInt, 3> N, std::array<Real, 3> L,
                                                     GridMapping m = GridMapping::straight_on_primal(),
                                                     DualBoundary db = DualBoundary::Extended)
{
    auto build = [&]<int Dim>() {
        typename stag::Topology<Dim>::Options o;
        for (int a = 0; a < Dim; ++a) o.cells[a] = N[a];
        o.boundary.fill(stag::Boundary::Ghosted);
        o.dual_boundary = db;
        auto topo = stag::Topology<Dim>::create(PETSC_COMM_WORLD, o);
        typename stag::UniformGeometry<Dim>::Options g;
        for (int a = 0; a < Dim; ++a) g.lengths[a] = L[a];
        return DiscreteManifold::create(topo, stag::UniformGeometry<Dim>::create(topo, g), m);
    };
    switch (n) {
    case 1: return build.template operator()<1>();
    case 2: return build.template operator()<2>();
    default: return build.template operator()<3>();
    }
}

// A smooth, non-polynomial function for every component.
FormFunction wiggly(int seed)
{
    return [seed](std::span<const Real> x, std::span<Scalar> out) {
        for (std::size_t I = 0; I < out.size(); ++I) {
            Real v = 0.3 * seed + 0.7 * static_cast<Real>(I);
            for (std::size_t a = 0; a < x.size(); ++a) v += (1.3 + a + seed) * x[a];
            out[I] = std::sin(3 * v) + 0.5 * std::cos(5 * v + 1);
        }
    };
}

// The form with boundary data `seed` and random owned values.
Form with_boundary_data(const SpacePtr& V, int seed)
{
    Form b = test::random_form(V);
    b.set_boundary_values(BoundaryRegion::all(), wiggly(seed), test::components_kind(*V), {6});
    return b;
}

std::string label(int n, int k, const GridMapping& m) { return std::to_string(n) + "D k=" + std::to_string(k) + " " + test::mapping_name(m); }

Real rel(Scalar a, Scalar b) { return std::abs(a - b) / (1 + std::abs(a) + std::abs(b)); }

} // namespace

TEST(BoundaryTopologicalPairing, IntegrationByPartsIsExact)
{
    // <d a, b> = (-1)^(k+1) <a, d b> + <a, b>_boundary for a k-form a hosted
    // on the primal complex and b on the dual complex with boundary data.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = box_manifold(n, {5, 4, 3}, {1.0, 2.0, 0.5}, m);
            const Orientation op = primal_orientation(m);
            for (int k = 0; k < n; ++k) {
                const auto V = M->space(k, op);
                const auto d = ExteriorDerivative::create(V);
                const auto Pb = BoundaryTopologicalPairing::create(V);
                const auto dt = ExteriorDerivative::create(Pb->right());
                const Form a = test::random_form(V);
                const Form b = with_boundary_data(Pb->right(), 3 + k);
                const Scalar lhs = (*TopologicalPairing::create(d->range()))((*d)(a), b);
                const Scalar sign = (k % 2 == 0) ? -1 : 1;
                const Scalar rhs = sign * (*TopologicalPairing::create(V))(a, (*dt)(b)) + (*Pb)(a, b);
                EXPECT_LT(rel(lhs, rhs), 1e-13) << label(n, k, m);
                EXPECT_GT(std::abs((*Pb)(a, b)), 1e-3) << label(n, k, m); // the boundary term matters
                // Without boundary data the boundary term vanishes.
                Form b0 = b.copy();
                b0.clear_boundary_values();
                EXPECT_EQ((*Pb)(a, b0), 0) << label(n, k, m);
                // Either argument may come first.
                const auto Pr = BoundaryTopologicalPairing::create(Pb->right());
                EXPECT_TRUE(Pr->right()->same_type_as(*V));
                const Scalar swap = ((k * (n - 1 - k)) % 2) ? -1 : 1;
                EXPECT_LT(rel((*Pr)(b, a), swap * (*Pb)(a, b)), 1e-14) << label(n, k, m);
            }
        }
}

TEST(BoundaryTopologicalPairing, IsTheOutwardFlux)
{
    // <1, i_u vol>_boundary is the flux of u out of the box, the integral of
    // div u: exact for polynomial u.
    for (int n = 2; n <= 3; ++n)
        for (const auto& m : mappings) {
            const std::array<Real, 3> L{1.5, 0.75, 2.0};
            const auto M = box_manifold(n, {4, 5, 3}, L, m);
            const auto V0 = M->space(0, primal_orientation(m));
            const auto P = BoundaryTopologicalPairing::create(V0);
            Form one = V0->zeros();
            one.fill(1);
            Form flux = P->right()->zeros();
            // u = (x, y^2, z^3): div u = 1 + 2y + 3z^2.
            flux.set_boundary_values(
                BoundaryRegion::all(),
                [](std::span<const Real> x, std::span<Scalar> o) {
                    for (std::size_t a = 0; a < x.size(); ++a) o[a] = std::pow(x[a], static_cast<Real>(a + 1));
                },
                FieldKind::NMinusOneForm, {6});
            // int div u = sum_a int d_a u^a = sum_a L_a^(a+1) * prod_{b != a} L_b.
            Real want = 0;
            for (int a = 0; a < n; ++a) {
                Real t = std::pow(L[a], a + 1);
                for (int b = 0; b < n; ++b)
                    if (b != a) t *= L[b];
                want += t;
            }
            EXPECT_NEAR((*P)(one, flux), want, 1e-12) << n << "D " << test::mapping_name(m);
        }
}

TEST(BoundaryHodgeStar, UsesCodimensionOneMeasures)
{
    // <1, star 1>_boundary = (1, 1)_boundary = the measure of the boundary.
    const std::array<Real, 3> L{2.0, 0.5, 1.5};
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = box_manifold(n, {4, 3, 5}, L, m);
            const auto V0 = M->space(0, primal_orientation(m));
            Form one = V0->zeros();
            one.fill(1);
            Real area = 0; // sum over faces of the product of the other lengths
            for (int a = 0; a < n; ++a) {
                Real t = 2;
                for (int b = 0; b < n; ++b)
                    if (b != a) t *= L[b];
                area += t;
            }
            const auto S = BoundaryHodgeStar::create(V0);
            EXPECT_NEAR((*BoundaryTopologicalPairing::create(V0))(one, (*S)(one)), area, 1e-12);
            EXPECT_NEAR((*BoundaryInnerProduct::create(V0))(one, one), area, 1e-12);
        }
    // Tangential traces of a constant 1-form c dx + e dy in 2D: c^2 on the
    // two y-faces (length L0 each), e^2 on the two x-faces.
    const auto M = box_manifold(2, {4, 6, 1}, L);
    const auto V1 = M->space(1, Orientation::Straight);
    const Form a = V1->from_function([](std::span<const Real>, std::span<Scalar> o) { o[0] = 3, o[1] = -2; },
                                     FieldKind::OneForm);
    EXPECT_NEAR((*BoundaryInnerProduct::create(V1))(a, a), 2 * 9 * L[0] + 2 * 4 * L[1], 1e-12);
}

TEST(BoundaryHodgeStar, SquaresToPlusMinusOneOnTraces)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = box_manifold(n, {5, 4, 3}, {1.0, 3.0, 0.5}, m);
            for (int k = 0; k < n; ++k) {
                const auto V = M->space(k, primal_orientation(m));
                const auto S = BoundaryHodgeStar::create(V);
                const auto St = BoundaryHodgeStar::create(S->range());
                EXPECT_TRUE(St->range()->same_type_as(*V));
                const Form x = test::random_form(V);
                const Form y = (*St)((*S)(x));
                const Scalar sign = ((k * (n - 1 - k)) % 2) ? -1 : 1;
                // y = sign * x on the boundary cells, zero inside.
                IS is = V->boundary_indices(BoundaryRegion::all());
                Form e = y.copy();
                e.axpy(-sign, x);
                Vec sub;
                Real on_boundary;
                VecGetSubVector(e.global_vec(), is, &sub);
                VecNorm(sub, NORM_INFINITY, &on_boundary);
                VecRestoreSubVector(e.global_vec(), is, &sub);
                Form inside = y.copy();
                VecISSet(inside.global_vec(), is, 0);
                ISDestroy(&is);
                EXPECT_LT(on_boundary, 1e-13) << label(n, k, m);
                EXPECT_EQ(inside.norm_max(), 0) << label(n, k, m);
                EXPECT_GT(y.norm_max(), 0.1) << label(n, k, m);
            }
        }
}

TEST(BoundaryInnerProduct, SymmetricAndPositive)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = box_manifold(n, {5, 4, 3}, {1.0, 3.0, 0.5}, m);
            for (int k = 0; k < n; ++k) {
                // Traces of forms hosted on the primal complex.
                const auto V = M->space(k, primal_orientation(m));
                const auto B = BoundaryInnerProduct::create(V);
                const Form a = test::random_form(V), b = test::random_form(V);
                EXPECT_LT(rel((*B)(a, b), (*B)(b, a)), 1e-14) << label(n, k, m);
                EXPECT_GT((*B)(a, a), 0) << label(n, k, m);
                // It is <a, star b>_boundary.
                const auto S = BoundaryHodgeStar::create(V);
                EXPECT_LT(rel((*B)(a, b), (*BoundaryTopologicalPairing::create(V))(a, (*S)(b))), 1e-14);
                // Boundary data of forms hosted on the dual complex.
                const auto W = S->range();
                const auto C = BoundaryInnerProduct::create(W);
                const Form p = with_boundary_data(W, 1), q = with_boundary_data(W, 2);
                EXPECT_LT(rel((*C)(p, q), (*C)(q, p)), 1e-14) << label(n, k, m);
                EXPECT_GT((*C)(p, p), 0) << label(n, k, m);
                // Boundary data consistent with a trace: (star a, star b) = (a, b).
                EXPECT_LT(rel((*C)((*S)(a), (*S)(b)), (*B)(a, b)), 1e-13) << label(n, k, m);
            }
        }
}

TEST(BoundaryOperators, PeriodicAndValidation)
{
    // A fully periodic grid has no boundary.
    const auto P = test::make_manifold(2, 4, true);
    const auto V0 = P->space(0, Orientation::Straight);
    const Form a = test::random_form(V0);
    EXPECT_EQ((*BoundaryInnerProduct::create(V0))(a, a), 0);
    // n-forms have no trace; truncated dual boundaries have no boundary cells.
    const auto M = box_manifold(2, {4, 4, 1}, {1, 1, 1});
    EXPECT_THROW((void)BoundaryHodgeStar::create(M->space(2, Orientation::Straight)), TypeError);
    EXPECT_THROW((void)BoundaryTopologicalPairing::create(M->space(2, Orientation::Twisted)), TypeError);
    const auto T = box_manifold(2, {4, 4, 1}, {1, 1, 1}, GridMapping::straight_on_primal(), DualBoundary::Truncated);
    EXPECT_THROW((void)BoundaryInnerProduct::create(T->space(0, Orientation::Straight)), TypeError);
    const auto S = BoundaryHodgeStar::create(M->space(1, Orientation::Straight));
    EXPECT_THROW((void)(*S)(M->space(1, Orientation::Twisted)->zeros()), TypeError);
}

TEST(InnerProduct, IsPairingWithTheStar)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = box_manifold(n, {5, 4, 3}, {1.0, 3.0, 0.5}, m);
            for (int k = 0; k <= n; ++k)
                for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                    const auto V = M->space(k, o);
                    const auto I = InnerProduct::create(V);
                    const Form a = test::random_form(V), b = test::random_form(V);
                    const Scalar ab = (*I)(a, b);
                    EXPECT_LT(rel(ab, (*TopologicalPairing::create(V))(a, (*I->mass())(b))), 1e-14);
                    EXPECT_LT(rel(ab, (*I)(b, a)), 1e-14) << label(n, k, m);
                    EXPECT_GT((*I)(a, a), 0) << label(n, k, m);
                }
            // Vector-valued forms use the Euclidean fiber metric.
            const auto T = M->space(0, Orientation::Straight, Bundle::tangent(n));
            const Form u = test::random_form(T);
            EXPECT_GT((*InnerProduct::create(T))(u, u), 0);
        }
    // (1, 1) is the volume.
    const auto M = box_manifold(3, {4, 4, 4}, {2.0, 0.5, 1.5});
    Form one = M->space(0, Orientation::Straight)->zeros();
    one.fill(1);
    EXPECT_NEAR((*InnerProduct::create(one.space_ptr()))(one, one), 1.5, 1e-12);
}
