// Boundary form spaces, the trace, and the topological pairings, inner
// products and Hodge stars of the domain and of its boundary.
#include <bit>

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
                                                     GridMapping m = GridMapping::straight_on_primal())
{
    auto build = [&]<int Dim>() {
        typename stag::Topology<Dim>::Options o;
        for (int a = 0; a < Dim; ++a) o.cells[a] = N[a];
        o.boundary.fill(stag::Boundary::Ghosted);
        auto topo = stag::Topology<Dim>::create(PETSC_COMM_WORLD, o);
        typename stag::RectilinearGeometry<Dim>::Options g;
        for (int a = 0; a < Dim; ++a) g.lengths[a] = L[a];
        return DiscreteManifold::create(topo, stag::RectilinearGeometry<Dim>::create(topo, g), m);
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


// Number of primal k-cells that lie in the boundary of a box with N cells per axis.
PetscInt boundary_cells(int n, int k, std::array<PetscInt, 3> N)
{
    PetscInt total = 0;
    for (unsigned axes = 0; axes < (1u << n); ++axes) {
        if (std::popcount(axes) != k) continue;
        PetscInt all = 1, inner = 1;
        for (int a = 0; a < n; ++a) {
            const bool along = (axes >> a) & 1u;
            all *= along ? N[a] : N[a] + 1;
            inner *= along ? N[a] : N[a] - 1;
        }
        total += all - inner;
    }
    return total;
}

} // namespace

TEST(BoundaryFormSpace, SizesTypesAndCaching)
{
    const std::array<PetscInt, 3> N{5, 4, 3};
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = box_manifold(n, N, {1.0, 2.0, 0.5}, m);
            const Orientation op = primal_orientation(m);
            for (int k = 0; k < n; ++k) {
                const auto V = M->space(k, op);
                const auto B = V->boundary_space();
                EXPECT_TRUE(B->is_boundary());
                EXPECT_FALSE(V->is_boundary());
                EXPECT_TRUE(B->type() == V->type());
                EXPECT_FALSE(B->same_type_as(*V));
                EXPECT_EQ(B.get(), M->boundary_space(V->type()).get()); // cached
                EXPECT_EQ(B->cells().complex, Complex::Primal);
                EXPECT_EQ(B->global_size(), boundary_cells(n, k, N)) << label(n, k, m);
                const auto& BB = dynamic_cast<const BoundaryFormSpace&>(*B);
                EXPECT_EQ(BB.domain_space().get(), V.get());
                EXPECT_EQ(BB.cell_dimension(), k);
                // The partner: degree n-1-k on the dual complex, indexed by the same cells.
                const auto D = B->dual_space();
                EXPECT_TRUE(D->is_boundary());
                EXPECT_EQ(D->type().degree, n - 1 - k);
                EXPECT_EQ(D->type().orientation, opposite(op));
                EXPECT_EQ(D->cells().complex, Complex::Dual);
                EXPECT_EQ(D->global_size(), B->global_size());
                EXPECT_EQ(dynamic_cast<const BoundaryFormSpace&>(*D).cell_dimension(), k);
                EXPECT_TRUE(D->dual_space()->same_type_as(*B));
                // Vector-valued forms: one value per cell and fiber component.
                EXPECT_EQ(M->boundary_space(k, op, Bundle::tangent(n))->global_size(), n * B->global_size());
                EXPECT_THROW((void)B->boundary_space(), TypeError);
                EXPECT_THROW((void)B->with_essential({EssentialCondition{}}), TypeError);
            }
            EXPECT_THROW((void)M->boundary_space(n, op), TypeError);
        }
}

TEST(Trace, ApplyAssembleShellAndTransposeAgree)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = box_manifold(n, {5, 4, 3}, {1.0, 2.0, 0.5}, m);
            for (int k = 0; k < n; ++k)
                for (const Bundle& bundle : {Bundle::scalar(), Bundle::tangent(n)}) {
                    const auto V = M->space(k, primal_orientation(m), bundle);
                    const auto T = Trace::create(V);
                    EXPECT_TRUE(T->range()->same_type_as(*V->boundary_space()));
                    EXPECT_EQ(T->name(), "tr" + std::to_string(k));
                    const Form x = test::random_form(V);
                    const Form y = (*T)(x);
                    EXPECT_EQ(test::diff_max(y, x.boundary_values()), 0) << label(n, k, m);
                    Form z = T->range()->zeros();
                    Mat A = T->assemble();
                    MatMult(A, x.global_vec(), z.global_vec());
                    EXPECT_EQ(test::diff_max(y, z), 0) << label(n, k, m);
                    // The transpose extends by zero: it is the trace's right inverse.
                    const Form g = test::random_form(T->range());
                    Form e = V->zeros(), f = V->zeros();
                    T->apply_transpose(g, e);
                    MatMultTranspose(A, g.global_vec(), f.global_vec());
                    EXPECT_EQ(test::diff_max(e, f), 0) << label(n, k, m);
                    EXPECT_EQ(test::diff_max((*T)(e), g), 0) << label(n, k, m);
                    Real inside = 0;
                    {
                        IS is = V->boundary_indices(BoundaryRegion::all());
                        Form t = e.copy();
                        VecISSet(t.global_vec(), is, 0);
                        ISDestroy(&is);
                        inside = t.norm_max();
                    }
                    EXPECT_EQ(inside, 0) << label(n, k, m);
                    MatDestroy(&A);
                    Mat S = T->shell();
                    MatMult(S, x.global_vec(), z.global_vec());
                    EXPECT_EQ(test::diff_max(y, z), 0) << label(n, k, m);
                    MatDestroy(&S);
                    // Pairing adjoint: <tr a, b>_boundary = <a, tr^dagger b>.
                    const auto adj = T->pairing_adjoint();
                    const Form b = test::random_form(adj->domain());
                    const Scalar lhs = (*BoundaryTopologicalPairing::create(T->range()))(y, b);
                    const Scalar rhs = (*TopologicalPairing::create(V))(x, (*adj)(b));
                    EXPECT_LT(rel(lhs, rhs), 1e-14) << label(n, k, m);
                }
        }
}

TEST(Trace, CommutesWithDeRham)
{
    // tr R(w) = R_boundary(w): both integrate w over the primal boundary cells.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = box_manifold(n, {4, 3, 5}, {1.0, 2.0, 0.5}, m);
            for (int k = 0; k < n; ++k) {
                const auto V = M->space(k, primal_orientation(m));
                const Form a = test::from_components(V, wiggly(k));
                const Form b = test::from_components(V->boundary_space(), wiggly(k));
                EXPECT_LT(test::diff_max((*Trace::create(V))(a), b), 1e-14) << label(n, k, m);
                EXPECT_GT(b.norm_max(), 1e-3);
            }
        }
}

TEST(BoundaryValues, NaturalBoundaryDataRoundTrip)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = box_manifold(n, {5, 4, 3}, {1.0, 2.0, 0.5}, m);
            for (int k = 0; k < n; ++k) {
                const auto W = M->space(k, opposite(primal_orientation(m)));
                const auto B = W->boundary_space();
                EXPECT_EQ(B->cells().complex, Complex::Dual);
                // set_boundary_values(g) then boundary_values() gives g back; owned values stay.
                const Form g = test::random_form(B);
                Form w = test::random_form(W);
                const Form w0 = w.copy();
                w.set_boundary_values(g);
                EXPECT_TRUE(w.has_boundary_values());
                EXPECT_LT(test::diff_max(w.boundary_values(), g), 1e-14) << label(n, k, m);
                EXPECT_EQ(test::diff_max(w, w0), 0);
                w.clear_boundary_values();
                EXPECT_EQ(w.boundary_values().norm_max(), 0);
                // The de Rham map of the boundary space gathers the integrals
                // over the parts of each boundary dual cell.
                Form v = W->zeros();
                v.set_boundary_values(BoundaryRegion::all(), wiggly(k), test::components_kind(*W), {6});
                const Form r = test::from_components(B, wiggly(k), Quadrature{6});
                EXPECT_LT(test::diff_max(v.boundary_values(), r), 1e-14) << label(n, k, m);
                EXPECT_GT(r.norm_max(), 1e-3) << label(n, k, m);
            }
        }
}

TEST(BoundaryTopologicalPairing, IntegrationByPartsIsExact)
{
    // <d a, b> = (-1)^(k+1) <a, d b> + <tr a, b|boundary>_boundary for a
    // k-form a hosted on the primal complex and b on the dual complex with
    // boundary data.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = box_manifold(n, {5, 4, 3}, {1.0, 2.0, 0.5}, m);
            const Orientation op = primal_orientation(m);
            for (int k = 0; k < n; ++k) {
                const auto V = M->space(k, op);
                const auto d = ExteriorDerivative::create(V);
                const auto Pb = BoundaryTopologicalPairing::create(V->boundary_space());
                const auto W = d->range()->dual_space();
                const auto dt = ExteriorDerivative::create(W);
                EXPECT_TRUE(Pb->right()->same_type_as(*W->boundary_space()));
                const Form a = test::random_form(V);
                const Form b = with_boundary_data(W, 3 + k);
                const Form ta = (*Trace::create(V))(a);
                const Form gb = b.boundary_values();
                const Scalar lhs = (*TopologicalPairing::create(d->range()))((*d)(a), b);
                const Scalar sign = (k % 2 == 0) ? -1 : 1;
                const Scalar rhs = sign * (*TopologicalPairing::create(V))(a, (*dt)(b)) + (*Pb)(ta, gb);
                EXPECT_LT(rel(lhs, rhs), 1e-13) << label(n, k, m);
                EXPECT_GT(std::abs((*Pb)(ta, gb)), 1e-3) << label(n, k, m); // the boundary term matters
                // Domain forms are read through their boundary values.
                EXPECT_EQ((*BoundaryTopologicalPairing::create(V))(a, b), (*Pb)(ta, gb));
                // Without boundary data the boundary term vanishes.
                Form b0 = b.copy();
                b0.clear_boundary_values();
                EXPECT_EQ((*Pb)(a, b0), 0) << label(n, k, m);
                // Either argument may come first.
                const auto Pr = BoundaryTopologicalPairing::create(Pb->right());
                EXPECT_TRUE(Pr->right()->same_type_as(*Pb->left()));
                const Scalar swap = ((k * (n - 1 - k)) % 2) ? -1 : 1;
                EXPECT_LT(rel((*Pr)(gb, ta), swap * (*Pb)(ta, gb)), 1e-14) << label(n, k, m);
                EXPECT_THROW((void)(*Pb)(gb, ta), TypeError);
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
            Form one = P->left()->zeros();
            one.fill(1);
            // u = (x, y^2, z^3): div u = 1 + 2y + 3z^2.
            const FormFunction u = [](std::span<const Real> x, std::span<Scalar> o) {
                for (std::size_t a = 0; a < x.size(); ++a) o[a] = std::pow(x[a], static_cast<Real>(a + 1));
            };
            const Form flux = P->right()->from_function(u, FieldKind::NMinusOneForm, {6});
            // int div u = sum_a int d_a u^a = sum_a L_a^(a+1) * prod_{b != a} L_b.
            Real want = 0;
            for (int a = 0; a < n; ++a) {
                Real t = std::pow(L[a], a + 1);
                for (int b = 0; b < n; ++b)
                    if (b != a) t *= L[b];
                want += t;
            }
            EXPECT_NEAR((*P)(one, flux), want, 1e-12) << n << "D " << test::mapping_name(m);
            // The same through natural boundary data of a domain form.
            Form q = dynamic_cast<const BoundaryFormSpace&>(*P->right()).domain_space()->zeros();
            q.set_boundary_values(BoundaryRegion::all(), u, FieldKind::NMinusOneForm, {6});
            EXPECT_NEAR((*P)(one, q), want, 1e-12) << n << "D " << test::mapping_name(m);
        }
}

TEST(BoundaryHodgeStar, IsAnAssembledDiagonalOperator)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = box_manifold(n, {5, 4, 3}, {1.0, 3.0, 0.5}, m);
            for (int k = 0; k < n; ++k)
                for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                    const auto V = M->boundary_space(k, o);
                    const auto S = BoundaryHodgeStar::create(V);
                    EXPECT_TRUE(S->is_diagonal());
                    EXPECT_EQ(S->range()->type().degree, n - 1 - k);
                    EXPECT_TRUE(S->range()->is_boundary());
                    // Built from the domain space, it is the same operator.
                    EXPECT_TRUE(BoundaryHodgeStar::create(M->space(k, o))->domain()->same_type_as(*V));
                    const Form x = test::random_form(V);
                    const Form y = (*S)(x);
                    Form z = S->range()->zeros();
                    Mat A = S->assemble();
                    MatMult(A, x.global_vec(), z.global_vec());
                    EXPECT_EQ(test::diff_max(y, z), 0) << label(n, k, m);
                    MatDestroy(&A);
                    Mat Sh = S->shell();
                    MatMult(Sh, x.global_vec(), z.global_vec());
                    EXPECT_EQ(test::diff_max(y, z), 0) << label(n, k, m);
                    MatDestroy(&Sh);
                    // Exact inverse; the star of the partner is its inverse up to sign.
                    const auto St = BoundaryHodgeStar::create(S->range());
                    EXPECT_TRUE(St->range()->same_type_as(*V));
                    const Scalar sign = ((k * (n - 1 - k)) % 2) ? -1 : 1;
                    EXPECT_LT(test::diff_max((*inverse(S))(y), x), 1e-14) << label(n, k, m);
                    Form xx = (*St)(y);
                    xx.scale(sign);
                    EXPECT_LT(test::diff_max(xx, x), 1e-14) << label(n, k, m);
                    // <a, star a>_boundary >= 0, in either order of the arguments.
                    const auto P = BoundaryTopologicalPairing::create(V);
                    EXPECT_GT((*P)(x, y), 0) << label(n, k, m);
                    // Generic pairing adjoint.
                    const auto adj = S->pairing_adjoint();
                    const Form b = test::random_form(adj->domain());
                    const Scalar lhs = (*BoundaryTopologicalPairing::create(S->range()))(y, b);
                    const Scalar rhs = (*P)(x, (*adj)(b));
                    EXPECT_LT(rel(lhs, rhs), 1e-14) << label(n, k, m);
                }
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
            const Form t1 = one.boundary_values();
            EXPECT_NEAR((*BoundaryTopologicalPairing::create(V0))(t1, (*S)(t1)), area, 1e-12);
            EXPECT_NEAR((*BoundaryInnerProduct::create(V0))(one, one), area, 1e-12);
            // The measures of the dual cells in the boundary add up to its area too.
            const auto& B = dynamic_cast<const BoundaryFormSpace&>(*S->domain());
            Scalar total;
            VecSum(B.dual_measures(), &total);
            EXPECT_NEAR(total, area, 1e-12);
            Real smallest;
            VecMin(B.primal_measures(), nullptr, &smallest);
            EXPECT_EQ(smallest, 1); // vertices count 1
        }
    // Tangential traces of a constant 1-form c dx + e dy in 2D: c^2 on the
    // two y-faces (length L0 each), e^2 on the two x-faces.
    const auto M = box_manifold(2, {4, 6, 1}, L);
    const auto V1 = M->space(1, Orientation::Straight);
    const Form a = V1->from_function([](std::span<const Real>, std::span<Scalar> o) { o[0] = 3, o[1] = -2; },
                                     FieldKind::OneForm);
    EXPECT_NEAR((*BoundaryInnerProduct::create(V1))(a, a), 2 * 9 * L[0] + 2 * 4 * L[1], 1e-12);
}

TEST(BoundaryInnerProduct, SymmetricAndPositive)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = box_manifold(n, {5, 4, 3}, {1.0, 3.0, 0.5}, m);
            for (int k = 0; k < n; ++k)
                for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                    const auto V = M->boundary_space(k, o);
                    const auto B = BoundaryInnerProduct::create(V);
                    const Form a = test::random_form(V), b = test::random_form(V);
                    EXPECT_LT(rel((*B)(a, b), (*B)(b, a)), 1e-14) << label(n, k, m);
                    EXPECT_GT((*B)(a, a), 0) << label(n, k, m);
                    // It is <a, star b>_boundary, with the star as mass matrix.
                    EXPECT_TRUE(B->mass()->is_diagonal());
                    EXPECT_LT(rel((*B)(a, b), (*BoundaryTopologicalPairing::create(V))(a, (*B->mass())(b))), 1e-14);
                    // The star is an isometry: (star a, star b) = (a, b).
                    const auto S = BoundaryHodgeStar::create(V);
                    const auto C = BoundaryInnerProduct::create(S->range());
                    EXPECT_LT(rel((*C)((*S)(a), (*S)(b)), (*B)(a, b)), 1e-13) << label(n, k, m);
                }
        }
}

TEST(BoundaryOperators, PeriodicAndValidation)
{
    // A fully periodic grid has no boundary.
    const auto P = test::make_manifold(2, 4, true);
    const auto V0 = P->space(0, Orientation::Straight);
    EXPECT_EQ(V0->boundary_space()->global_size(), 0);
    const Form a = test::random_form(V0);
    EXPECT_EQ((*BoundaryInnerProduct::create(V0))(a, a), 0);
    EXPECT_EQ((*Trace::create(V0))(a).norm_max(), 0);
    // n-forms have no trace.
    const auto M = box_manifold(2, {4, 4, 1}, {1, 1, 1});
    EXPECT_THROW((void)BoundaryHodgeStar::create(M->space(2, Orientation::Straight)), TypeError);
    EXPECT_THROW((void)BoundaryTopologicalPairing::create(M->space(2, Orientation::Twisted)), TypeError);
    // The boundary star acts on boundary forms.
    const auto S = BoundaryHodgeStar::create(M->space(1, Orientation::Straight));
    EXPECT_THROW((void)(*S)(M->space(1, Orientation::Straight)->zeros()), TypeError);
    // Domain operators reject boundary spaces.
    const auto B0 = M->boundary_space(0, Orientation::Straight);
    EXPECT_THROW((void)HodgeStar::create(B0), TypeError);
    EXPECT_THROW((void)ExteriorDerivative::create(B0), TypeError);
    EXPECT_THROW((void)CovariantExteriorDerivative::create(B0), TypeError);
    EXPECT_THROW((void)TopologicalPairing::create(B0), TypeError);
    EXPECT_THROW((void)InnerProduct::create(B0), TypeError);
    EXPECT_THROW((void)Trace::create(B0), TypeError);
    // The trace is for forms hosted on the primal complex; natural boundary
    // data for forms hosted on the dual complex.
    EXPECT_THROW((void)Trace::create(M->space(0, Orientation::Twisted)), TypeError);
    Form p = M->space(0, Orientation::Straight)->zeros();
    EXPECT_THROW(p.set_boundary_values(B0->zeros()), TypeError);
    Form w = M->space(1, Orientation::Twisted)->zeros();
    EXPECT_THROW(w.set_boundary_values(M->boundary_space(0, Orientation::Twisted)->zeros()), TypeError);
    EXPECT_THROW((void)B0->zeros().boundary_values(), TypeError);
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

// ---------------------------------------------------------- boundary derivative

TEST(BoundaryExteriorDerivative, SquaresToZeroAndCommutesWithTrace)
{
    for (int n : {2, 3})
        for (const auto& m : mappings)
            for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                for (int k = 0; k <= n - 2; ++k) {
                    const auto M = box_manifold(n, {5, 4, 3}, {1.0, 1.3, 0.7}, m);
                    const SpacePtr V = M->space(k, o);
                    const auto D = BoundaryExteriorDerivative::create(V);
                    EXPECT_TRUE(D->domain()->is_boundary());
                    EXPECT_EQ(D->range()->type().degree, k + 1);
                    const Form a = test::random_form(D->domain());
                    const Form da = (*D)(a);
                    EXPECT_GT(da.norm_max(), 0) << label(n, k, m);
                    if (k + 1 <= n - 2) {
                        const Form dda = (*BoundaryExteriorDerivative::create(D->range()))(da);
                        EXPECT_LT(dda.norm_max(), 1e-12) << label(n, k, m);
                    }
                    // Assembled matrix and transpose agree with apply.
                    Mat A = D->assemble(MATAIJ);
                    Form y = D->range()->zeros();
                    MatMult(A, a.global_vec(), y.global_vec());
                    EXPECT_LT(test::diff_max(y, da), 1e-13) << label(n, k, m);
                    const Form b = test::random_form(D->range());
                    Form tb = D->domain()->zeros();
                    D->apply_transpose(b, tb);
                    EXPECT_NEAR(test::dot(da, b), test::dot(a, tb), 1e-10) << label(n, k, m);
                    MatDestroy(&A);
                    if (M->space(k, o)->cells().complex != Complex::Primal) continue;
                    // tr d u = d tr u exactly.
                    const Form u = test::random_form(V);
                    const Form lhs = (*Trace::create(M->space(k + 1, o)))((*ExteriorDerivative::create(V))(u));
                    const Form rhs = (*D)((*Trace::create(V))(u));
                    EXPECT_LT(test::diff_max(lhs, rhs), 1e-12) << label(n, k, m);
                }
}

TEST(BoundaryExteriorDerivative, StokesOnTheBoundary)
{
    // d R = R d for the de Rham map of the boundary spaces, primal and dual:
    // on each boundary cell, the integral of d w is the integral of w over
    // its boundary. Exact up to quadrature error.
    for (int n : {2, 3})
        for (const auto& m : mappings)
            for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                for (int k = 0; k <= n - 2; ++k) {
                    const auto M = box_manifold(n, {6, 5, 4}, {1.0, 1.3, 0.7}, m);
                    const test::TrigForm w{n, k};
                    const SpacePtr B = M->boundary_space(k, o);
                    const SpacePtr B1 = M->boundary_space(k + 1, o);
                    const Form lhs = (*BoundaryExteriorDerivative::create(B))(B->from_function(w.value(), test::components_kind(*B), {12}));
                    const Form rhs = B1->from_function(w.derivative(), test::components_kind(*B1), {12});
                    EXPECT_LT(test::diff_max(lhs, rhs), 1e-9 * (1 + rhs.norm_max()))
                        << label(n, k, m) << (o == Orientation::Twisted ? " twisted" : " straight") << " complex "
                        << (B->cells().complex == Complex::Primal ? "primal" : "dual");
                }
}

TEST(BoundaryExteriorDerivative, SummationByPartsOnTheClosedBoundary)
{
    // <d a, b> = (-1)^(k+1) <a, d b> for a primal-hosted k-form a and a
    // dual-hosted (n-2-k)-form b on the boundary, with no boundary term.
    for (int n : {2, 3})
        for (const auto& m : mappings)
            for (int k = 0; k <= n - 2; ++k) {
                const auto M = box_manifold(n, {5, 4, 3}, {1.0, 1.3, 0.7}, m);
                const Orientation op = primal_orientation(m);
                const SpacePtr A = M->boundary_space(k, op);
                const SpacePtr Bd = M->boundary_space(n - 2 - k, opposite(op));
                const Form a = test::random_form(A);
                const Form b = test::random_form(Bd);
                const Form da = (*BoundaryExteriorDerivative::create(A))(a);
                const Form db = (*BoundaryExteriorDerivative::create(Bd))(b);
                const Scalar lhs = (*BoundaryTopologicalPairing::create(da.space_ptr()))(da, b);
                const Scalar rhs = (*BoundaryTopologicalPairing::create(A))(a, db);
                EXPECT_NEAR(lhs, ((k % 2) ? 1 : -1) * rhs, 1e-10) << label(n, k, m);
            }
}

TEST(BoundaryExteriorDerivative, Validation)
{
    const auto M = box_manifold(2, {4, 4, 1}, {1, 1, 1});
    EXPECT_THROW((void)BoundaryExteriorDerivative::create(M->boundary_space(1, Orientation::Straight)), TypeError);
    EXPECT_THROW((void)ExteriorDerivative::create(M->boundary_space(0, Orientation::Straight)), TypeError);
    // A domain space stands for its boundary space; vector-valued forms work componentwise.
    const auto M3 = box_manifold(3, {3, 3, 3}, {1, 1, 1});
    const auto D = BoundaryExteriorDerivative::create(M3->space(FormType{1, Orientation::Straight, Bundle::trivial(2)}));
    EXPECT_EQ(D->range()->type().bundle.rank(), 2);
    EXPECT_EQ((*D)(D->domain()->zeros()).norm_max(), 0);
}

// ---------------------------------------------------------------- the mean

TEST(BoundaryMean, KeepsConstantsAndGivesTheProductRule)
{
    // A(1) = 1 although the values of a dual-hosted 0-form carry the orientation of the boundary, and
    // d(ab) = A(a) d(b) + A(b) d(a) cell by cell, corners included.
    const FormFunction ones = [](std::span<const Real>, std::span<Scalar> v) { std::fill(v.begin(), v.end(), Scalar(1)); };
    for (int n : {2, 3})
        for (const auto& m : mappings)
            for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                const auto M = box_manifold(n, {5, 4, 3}, {1.0, 1.3, 0.7}, m);
                const SpacePtr B = M->boundary_space(0, o);
                const auto A = BoundaryMean::create(M->space(0, o));
                const auto D = BoundaryExteriorDerivative::create(B);
                SCOPED_TRACE(label(n, 0, m) + (o == Orientation::Twisted ? " twisted" : " straight"));
                EXPECT_TRUE(A->domain()->same_type_as(*B));
                EXPECT_TRUE(A->range()->same_type_as(*D->range()));
                const Form one = B->from_function(ones);
                Form want = A->range()->zeros();
                want.fill(1);
                EXPECT_LT(test::diff_max((*A)(one), want), 1e-15);
                const Form a = test::random_form(B), b = test::random_form(B);
                Form ab = B->zeros();
                VecPointwiseMult(ab.global_vec(), a.global_vec(), b.global_vec());
                VecPointwiseMult(ab.global_vec(), ab.global_vec(), one.global_vec());
                Form p = D->range()->zeros(), q = D->range()->zeros();
                VecPointwiseMult(p.global_vec(), (*A)(a).global_vec(), (*D)(b).global_vec());
                VecPointwiseMult(q.global_vec(), (*A)(b).global_vec(), (*D)(a).global_vec());
                p.axpy(1, q);
                EXPECT_LT(test::diff_max((*D)(ab), p), 1e-13);
                EXPECT_GT(p.norm_max(), 1e-3);
            }
    const auto M = box_manifold(2, {4, 4, 1}, {1, 1, 1});
    EXPECT_THROW((void)BoundaryMean::create(M->boundary_space(1, Orientation::Straight)), TypeError);
    EXPECT_THROW((void)BoundaryMean::create(box_manifold(1, {4, 1, 1}, {1, 1, 1})->space(0, Orientation::Straight)), TypeError);
}

// -------------------------------------------------- essential boundary forms

TEST(EssentialCondition, BoundaryFormMatchesFunction)
{
    // Prescribing the trace of the de Rham map as a boundary form gives the
    // same constrained system as prescribing the function.
    for (int n : {2, 3})
        for (const auto& m : mappings)
            for (int k = 0; k <= n - 1; ++k) {
                const auto M = box_manifold(n, {5, 4, 3}, {1.0, 1.3, 0.7}, m);
                const SpacePtr V = M->space(k, primal_orientation(m));
                const FormFunction f = wiggly(k + 1);
                const FieldKind kind = test::components_kind(*V);
                const Form g = (*Trace::create(V))(V->from_function(f, kind));
                for (const BoundaryRegion& region : {BoundaryRegion::all(), BoundaryRegion::face(0, Side::Low)}) {
                    const auto Vf = V->with_essential({EssentialCondition{region, f, kind}});
                    const auto Vg = V->with_essential({EssentialCondition::from_boundary_form(region, g)});
                    Mat Af = hodge_laplacian(Vf)->assemble(MATAIJ);
                    Mat Ag = hodge_laplacian(Vg)->assemble(MATAIJ);
                    Form bf = test::random_form(Vf), xf = Vf->zeros();
                    Form bg = Vg->zeros(), xg = Vg->zeros();
                    VecCopy(bf.global_vec(), bg.global_vec());
                    apply_essential(*Vf, Af, xf, bf);
                    apply_essential(*Vg, Ag, xg, bg);
                    EXPECT_LT(test::diff_max(xf, xg), 1e-12) << label(n, k, m);
                    EXPECT_LT(test::diff_max(bf, bg), 1e-10) << label(n, k, m);
                    PetscBool same = PETSC_FALSE;
                    MatEqual(Af, Ag, &same);
                    EXPECT_TRUE(same) << label(n, k, m);
                    MatDestroy(&Af);
                    MatDestroy(&Ag);
                }
            }
}

TEST(EssentialCondition, BoundaryFormValidation)
{
    const auto M = box_manifold(2, {4, 4, 1}, {1, 1, 1});
    const SpacePtr V0 = M->space(0, Orientation::Straight);
    const Form g1 = M->boundary_space(1, Orientation::Straight)->zeros();
    EXPECT_THROW((void)V0->with_essential({EssentialCondition::from_boundary_form(BoundaryRegion::all(), g1)}), TypeError);
    EXPECT_THROW((void)EssentialCondition::from_boundary_form(BoundaryRegion::all(), V0->zeros()), TypeError);
    auto both = EssentialCondition::from_boundary_form(BoundaryRegion::all(), V0->boundary_space()->zeros());
    both.value = wiggly(1);
    EXPECT_THROW((void)V0->with_essential({both}), TypeError);
}
