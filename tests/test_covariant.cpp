// Connections and the covariant exterior derivative on tangent, cotangent
// and trivial bundles. Every geometry is a domain of R^n with forms in the
// global Cartesian frame, so the connection is trivial and d_nabla is d
// applied to each fiber component.
#include "common.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

std::vector<Bundle> bundles(int n)
{
    return {Bundle::tangent(n), Bundle::cotangent(n, Orientation::Straight), Bundle::cotangent(n, Orientation::Twisted),
            Bundle::trivial(2), Bundle::scalar()};
}

const char* bundle_name(const Bundle& b)
{
    switch (b.kind()) {
    case BundleKind::Scalar: return "scalar";
    case BundleKind::Trivial: return "trivial";
    case BundleKind::Tangent: return "tangent";
    case BundleKind::Cotangent: return b.fiber_orientation() == Orientation::Straight ? "cotangent" : "twisted cotangent";
    default: return "custom";
    }
}

std::string label(int n, int k, const GridMapping& m, Orientation o, const Bundle& b, bool periodic)
{
    return std::to_string(n) + "D k=" + std::to_string(k) + " " + test::mapping_name(m) +
           (o == Orientation::Straight ? " straight " : " twisted ") + bundle_name(b) +
           (periodic ? " periodic" : " bounded");
}

// The same values viewed as a form of another type with the same layout.
Form view_as(const SpacePtr& space, const Form& f) { return Form::view_of(space, f.global_vec()); }

// A bundle-valued form whose fiber component c is (c + 1) times the scalar form.
FormFunction fiberwise(const FormFunction& scalar, int values, int r)
{
    return [scalar, values, r](std::span<const Real> x, std::span<Scalar> out) {
        std::vector<Scalar> v(values);
        scalar(x, std::span<Scalar>(v));
        for (int I = 0; I < values; ++I)
            for (int c = 0; c < r; ++c) out[I * r + c] = (c + 1) * v[I];
    };
}

} // namespace

TEST(Connection, TrivialForEveryBundleWithAGlobalFrame)
{
    for (int n = 1; n <= 3; ++n) {
        const auto M = test::make_manifold(n, 4, true);
        for (const Bundle& b : bundles(n)) {
            const auto c = M->connection(b);
            ASSERT_TRUE(c) << bundle_name(b);
            EXPECT_TRUE(c->bundle() == b);
            EXPECT_TRUE(c->is_trivial());
            EXPECT_TRUE(c->is_flat());
            const auto U = c->transport(CellSet{Complex::Primal, 1});
            EXPECT_TRUE(U->is_identity());
            EXPECT_EQ(U->rank(), b.rank());
            EXPECT_EQ(U->local_vec(), nullptr);
        }
    }
}

TEST(Connection, AttachedConnectionsWin)
{
    stag::Topology<2>::Options o;
    o.cells = {4, 4};
    const auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, o);
    const auto geom = stag::RectilinearGeometry<2>::create(topo, {});
    const auto c = TrivialConnection::create(Bundle::tangent(2));
    const auto M = DiscreteManifold::create(topo, geom, GridMapping::straight_on_primal(), {c});
    EXPECT_EQ(M->connection(Bundle::tangent(2)).get(), c.get());
    EXPECT_NE(M->connection(Bundle::trivial(2)).get(), nullptr);
    EXPECT_THROW((void)DiscreteManifold::create(topo, geom, GridMapping::straight_on_primal(),
                                                {c, TrivialConnection::create(Bundle::tangent(2))}),
                 TypeError);
}

TEST(CovariantExteriorDerivative, SquaresToZero)
{
    for (int n = 2; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                for (const Bundle& b : bundles(n))
                    for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                        for (int k = 0; k + 2 <= n; ++k) {
                            const auto d0 = CovariantExteriorDerivative::create(M->space(k, o, b));
                            const auto d1 = CovariantExteriorDerivative::create(d0->range());
                            const Form x = test::random_form(d0->domain());
                            EXPECT_LT((*d1)((*d0)(x)).norm_max(), 1e-13) << label(n, k, m, o, b, periodic);
                        }
            }
}

TEST(CovariantExteriorDerivative, IsComponentwiseD)
{
    // With the trivial connection d_nabla equals d on the trivial bundle of
    // the same rank, value for value; apply, assemble and shell agree.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                for (const Bundle& b : {Bundle::tangent(n), Bundle::cotangent(n, Orientation::Straight)})
                    for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                        for (int k = 0; k < n; ++k) {
                            const std::string what = label(n, k, m, o, b, periodic);
                            const auto dn = CovariantExteriorDerivative::create(M->space(k, o, b));
                            const auto d = ExteriorDerivative::create(M->space(k, o, Bundle::trivial(n)));
                            const Form x = test::random_form(dn->domain());
                            const Form y = (*dn)(x);
                            EXPECT_EQ(test::diff_max(y, view_as(dn->range(), (*d)(view_as(d->domain(), x)))), 0)
                                << what;

                            Form z = dn->range()->zeros();
                            Mat A = dn->assemble();
                            MatMult(A, x.global_vec(), z.global_vec());
                            EXPECT_LT(test::diff_max(y, z), 1e-14) << what;
                            MatDestroy(&A);
                            Mat S = dn->shell();
                            MatMult(S, x.global_vec(), z.global_vec());
                            EXPECT_LT(test::diff_max(y, z), 1e-14) << what;
                            MatDestroy(&S);
                            EXPECT_EQ(dn->name(), "d_nabla" + std::to_string(k));
                            EXPECT_TRUE(dn->connection().is_trivial());
                        }
            }
}

TEST(CovariantExteriorDerivative, CommutesWithDeRham)
{
    // Stokes' theorem for each fiber component of a smooth vector-valued form.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = test::make_manifold(n, 6, true, m);
            const Bundle b = Bundle::tangent(n);
            for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                for (int k = 0; k < n; ++k) {
                    const test::TrigForm w{n, k};
                    const auto d = CovariantExteriorDerivative::create(M->space(k, o, b));
                    const Form Rw = test::from_components(d->domain(), fiberwise(w.value(), test::binomial(n, k), n),
                                                          Quadrature{14});
                    const Form Rdw = test::from_components(
                        d->range(), fiberwise(w.derivative(), test::binomial(n, k + 1), n), Quadrature{14});
                    EXPECT_LT(test::diff_max((*d)(Rw), Rdw), 1e-10 * Rdw.norm_max())
                        << label(n, k, m, o, b, true);
                }
        }
}

TEST(CovariantExteriorDerivative, PairingAdjointIsExact)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                for (const Bundle& b : {Bundle::tangent(n), Bundle::cotangent(n, Orientation::Twisted)})
                    for (int k = 0; k < n; ++k) {
                        const auto d = CovariantExteriorDerivative::create(M->space(k, Orientation::Straight, b));
                        const OpPtr adj = d->pairing_adjoint();
                        EXPECT_TRUE(adj->domain()->same_type_as(*d->range()->dual_space()));
                        EXPECT_TRUE(adj->range()->same_type_as(*d->domain()->dual_space()));
                        const Form a = test::random_form(d->domain());
                        const Form c = test::random_form(adj->domain());
                        const Scalar lhs = (*TopologicalPairing::create(d->range()))((*d)(a), c);
                        const Scalar rhs = (*TopologicalPairing::create(d->domain()))(a, (*adj)(c));
                        EXPECT_NEAR(lhs, rhs, 1e-12 * (std::abs(lhs) + 1)) << label(n, k, m, Orientation::Straight, b, periodic);
                        // The structured adjoint equals the generic S_V d^T S_W.
                        const OpPtr generic = d->LinearOperator::pairing_adjoint();
                        EXPECT_LT(test::diff_max((*adj)(c), (*generic)(c)), 1e-13);
                    }
            }
}

TEST(CovariantExteriorDerivative, DoesNotDependOnTheGeometry)
{
    // The frame is global, so the connection, and d_nabla, are the same on
    // any geometry of the same topology.
    stag::Topology<2>::Options o;
    o.cells = {5, 4};
    o.boundary.fill(stag::Boundary::Ghosted);
    const auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, o);
    stag::RectilinearGeometry<2>::Options g1, g2;
    g1.lengths = {1.0, 1.0};
    g2.lengths = {3.0, 0.25};
    const auto M1 = DiscreteManifold::create(topo, stag::RectilinearGeometry<2>::create(topo, g1));
    const auto M2 = DiscreteManifold::create(topo, stag::RectilinearGeometry<2>::create(topo, g2));
    for (int k = 0; k < 2; ++k) {
        const auto d1 = CovariantExteriorDerivative::create(M1->space(k, Orientation::Straight, Bundle::tangent(2)));
        const auto d2 = CovariantExteriorDerivative::create(M2->space(k, Orientation::Straight, Bundle::tangent(2)));
        const Form x = test::random_form(d1->domain());
        EXPECT_EQ(test::diff_max(view_as(d2->range(), (*d1)(x)), (*d2)(view_as(d2->domain(), x))), 0);
        EXPECT_TRUE(M2->connection(Bundle::tangent(2))->is_trivial());
    }
}

TEST(CovariantExteriorDerivative, HodgeLaplacianOfVectorValuedForms)
{
    // The Hodge Laplacian of tangent-valued forms uses d_nabla and equals the
    // componentwise Laplacian, since the connection is trivial.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = test::make_manifold(n, 4, false, m);
            for (int k = 0; k <= n; ++k) {
                const auto V = M->space(k, Orientation::Straight, Bundle::tangent(n));
                const auto T = M->space(k, Orientation::Straight, Bundle::trivial(n));
                const Form x = test::random_form(V);
                const Form y = (*hodge_laplacian(V))(x);
                const Form z = (*hodge_laplacian(T))(view_as(T, x));
                EXPECT_LT(test::diff_max(y, view_as(V, z)), 1e-12 * (1 + y.norm_max()))
                    << n << "D k=" << k << " " << test::mapping_name(m);
            }
        }
}

TEST(CovariantExteriorDerivative, Validation)
{
    const auto M = test::make_manifold(2, 4, true);
    EXPECT_THROW((void)CovariantExteriorDerivative::create(M->space(2, Orientation::Straight, Bundle::tangent(2))),
                 TypeError);
    // The plain exterior derivative is for scalar and trivial bundles only.
    EXPECT_THROW((void)ExteriorDerivative::create(M->space(0, Orientation::Straight, Bundle::tangent(2))), TypeError);
    EXPECT_NO_THROW((void)CovariantExteriorDerivative::create(M->space(0, Orientation::Straight)));
}
