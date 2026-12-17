// Scalar parameters as forms (GlobalSpace): the layout on every rank, multi-form controls mixing fields
// and numbers, the pairing and inner product, component() as a scalar leaf, and tangents, adjoints and
// second derivatives of graphs and functionals in the numbers.
#include "operator_contract.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

int rank_of()
{
    PetscMPIInt r;
    MPI_Comm_rank(PETSC_COMM_WORLD, &r);
    return r;
}

Form positive(const SpacePtr& V)
{
    Form c = test::random_form(V);
    VecScale(c.global_vec(), 0.25);
    VecShift(c.global_vec(), 1);
    return c;
}

// Taylor remainders |G(x + h v) - G(x) - h DG(x) v| for h = h0 2^-i.
std::vector<Real> taylor(const ComposedOperator& G, const MultiForm& x, const MultiForm& v, Real h0)
{
    MultiForm g0(G.ranges()), dv(G.ranges());
    G.apply(x, g0);
    G.apply_jacobian(x, v, dv, Linearization::Exact);
    std::vector<Real> r;
    for (int i = 0; i < 6; ++i) {
        const Real h = h0 * std::ldexp(1.0, -i);
        MultiForm p = x.copy();
        p.axpy(h, v);
        MultiForm g(G.ranges());
        G.apply(p, g);
        g.axpy(-1, g0);
        g.axpy(-h, dv);
        r.push_back(g.norm_max());
    }
    return r;
}

} // namespace

TEST(GlobalSpace, LayoutOnEveryRank)
{
    const auto M = test::make_manifold(2, 4, false);
    const auto G = GlobalSpace::create(M, 3);
    EXPECT_TRUE(G->is_global());
    EXPECT_FALSE(G->is_boundary());
    EXPECT_EQ(G->size(), 3);
    EXPECT_EQ(G->global_size(), 3);
    EXPECT_EQ(G->local_size(), rank_of() == 0 ? 3u : 0u);
    const std::vector<Scalar> vals = {1.5, -2, 4};
    const Form c = G->form(vals);
    EXPECT_EQ(G->values(c), vals);
    // The local vector holds every value on every rank.
    {
        const PetscScalar* a;
        PetscInt n;
        VecGetLocalSize(c.local_vec(), &n);
        ASSERT_EQ(n, 3);
        VecGetArrayRead(c.local_vec(), &a);
        for (int j = 0; j < 3; ++j) EXPECT_EQ(a[j], vals[static_cast<std::size_t>(j)]);
        VecRestoreArrayRead(c.local_vec(), &a);
    }
    EXPECT_EQ(c.norm_max(), 4);
    Form d = c.copy();
    d.axpy(-1, c);
    EXPECT_EQ(d.norm_max(), 0);
    // Spaces: the dual space is the space itself; a global space is not a 0-form space.
    EXPECT_EQ(G->dual_space().get(), G.get());
    const auto G2 = GlobalSpace::create(M, 3);
    EXPECT_TRUE(G->same_type_as(*G2));
    EXPECT_FALSE(G->same_type_as(*M->space(FormType{0, Orientation::Straight, Bundle::trivial(3)})));
    EXPECT_FALSE(GlobalSpace::create(M, 1)->same_type_as(*M->space(0, Orientation::Straight)));
    // Pairing and inner product: the Euclidean dot product; the Riesz representative is the covector.
    const Form e = G->form(std::vector<Scalar>{2, 1, 0.5});
    EXPECT_DOUBLE_EQ(PetscRealPart((*TopologicalPairing::create(G))(c, e)), 3 - 2 + 2);
    const auto ip = InnerProduct::create(G);
    EXPECT_DOUBLE_EQ(PetscRealPart((*ip)(c, e)), 3);
    EXPECT_EQ(G->values(ip->riesz(e)), G->values(e));
    // No geometry.
    EXPECT_THROW((void)GlobalSpace::create(M, 0), TypeError);
    EXPECT_THROW((void)G->form(std::vector<Scalar>{1, 2}), TypeError);
    EXPECT_THROW((void)G->boundary_space(), TypeError);
    EXPECT_THROW((void)G->with_essential({EssentialCondition{}}), TypeError);
    EXPECT_THROW((void)G->with_natural({NaturalCondition{}}), TypeError);
    EXPECT_THROW((void)G->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }), TypeError);
    Form f = G->zeros();
    EXPECT_THROW(f.set_boundary_values(BoundaryRegion::all(), [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }),
                 TypeError);
    EXPECT_THROW((void)f.boundary_values(), TypeError);
    EXPECT_THROW((void)HodgeStar::create(G), TypeError);
    EXPECT_THROW((void)ExteriorDerivative::create(G), TypeError);
    EXPECT_THROW((void)MaterialHodgeStar::create(M->space(1, Orientation::Straight), GlobalSpace::create(M, 1)), TypeError);
}

TEST(GlobalSpace, MultiFormControls)
{
    // Fields and numbers in one multi-form: one vector, the numbers on rank 0.
    const auto M = test::make_manifold(2, 4, true);
    const auto V = M->space(1, Orientation::Straight);
    const auto G = GlobalSpace::create(M, 2);
    const auto W = MultiFormSpace::create({V, G}, {"u", "c"});
    EXPECT_EQ(W->global_size(), V->global_size() + 2);
    EXPECT_EQ(W->local_size(), V->local_size() + (rank_of() == 0 ? 2u : 0u));
    MultiForm x(W);
    x[0] = test::random_form(V);
    x[1] = G->form(std::vector<Scalar>{3, -1});
    MultiForm y = x.copy();
    y.axpy(-2, x);
    EXPECT_EQ(G->values(y[1]), (std::vector<Scalar>{-3, 1}));
    Form mx = x[0].copy();
    mx.scale(-1);
    EXPECT_LT(test::diff_max(y[0], mx), 1e-15);
}

// A graph G(c, u) that reads numbers of c through component(): tangents (Taylor), adjoints, second-order
// adjoints and the Jacobian's operator contract, with the numbers and the field as arguments.
TEST(GlobalSpace, GraphsAreDifferentiableInTheNumbers)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                const auto V = M->space(0, Orientation::Straight);
                const auto G = GlobalSpace::create(M, 3);
                const Expr c = Expr::argument(G, "c"), u = Expr::argument(V, "u");
                const ScalarExpr c0 = component(c, 0), c1 = component(c, 1), c2 = component(c, 2);
                const Expr y = c0 * u + scalar::exp(c1) * pointwise::exp(u) + (c0 * c2 * integral(u * u)) * u;
                const auto Gop = ComposedOperator::create({y}, {c, u}, "G");
                const std::string where = std::to_string(n) + "D " + test::mapping_name(m) +
                                          (periodic ? " periodic" : " bounded");
                SCOPED_TRACE(where);
                EXPECT_EQ(Gop->derivative_quality(), DerivativeQuality::Exact);
                EXPECT_EQ(Gop->derivative_quality(2), DerivativeQuality::Exact);
                MultiForm x(Gop->domains()), v(Gop->domains()), w(Gop->domains()), wt(Gop->ranges());
                x[0] = G->form(std::vector<Scalar>{0.7, -0.3, 0.4});
                x[1] = positive(V);
                for (int j = 0; j < 2; ++j) {
                    v[static_cast<std::size_t>(j)] = test::random_form(Gop->domain(j));
                    w[static_cast<std::size_t>(j)] = test::random_form(Gop->domain(j));
                }
                wt[0] = test::random_form(Gop->range(0));
                test::detail::expect_quadratic(taylor(*Gop, x, v, 1e-2), 1e-12, "Taylor");
                EXPECT_LT(check_adjoint(*Gop, x, v, wt), 1e-12);
                const auto r = check_second_derivative(*Gop, x, v, w, wt, 1e-2, 6);
                test::detail::expect_quadratic(r.remainders, 1e-12, "second derivative");
                EXPECT_LT(r.symmetry, 1e-12);
                // The tangent in the numbers alone: d/dc0 of c0 u is u.
                MultiForm e(Gop->domains());
                e[0] = G->form(std::vector<Scalar>{1, 0, 0});
                e[1] = V->zeros();
                MultiForm out(Gop->ranges());
                Gop->apply_jacobian(x, e, out);
                // c0 * c2 * integral(u u) u also depends on c0.
                const auto F = ComposedFunctional::create(integral(u * u), {u});
                Form expect = x[1].copy();
                expect.scale(1 + 0.4 * F->value(x[1]));
                EXPECT_LT(test::diff_max(out[0], expect), 1e-12 * (1 + expect.norm_max()));
                // The Jacobian as a block operator with a column of numbers.
                test::check_multi_contract(Gop->jacobian(x), where + " jacobian");
            }
}

// A functional of numbers and a field: gradient, Hessian covector and their Taylor tests.
TEST(GlobalSpace, FunctionalsOfNumbers)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, 4, periodic);
            const auto V = M->space(n, Orientation::Twisted);
            const auto G = GlobalSpace::create(M, 2);
            const Expr c = Expr::argument(G, "c"), u = Expr::argument(V, "u");
            const ScalarExpr a = component(c, 0), b = component(c, 1);
            // A misfit with a Tikhonov term on the numbers: 0.5 a (u, u) + b^2 int u + 0.5 (c, c).
            const auto J = ComposedFunctional::create(0.5 * a * inner(u, u) + b * b * integral(u) + 0.5 * inner(c, c),
                                                      {c, u});
            SCOPED_TRACE(std::to_string(n) + (periodic ? "D periodic" : "D bounded"));
            MultiForm x(J->domains()), v(J->domains());
            x[0] = G->form(std::vector<Scalar>{1.3, 0.6});
            x[1] = positive(V);
            v[0] = test::random_form(G);
            v[1] = test::random_form(V);
            test::detail::expect_quadratic(J->check_gradient(x, v), 1e-12, "gradient");
            // The covector in the numbers: (0.5 (u, u) + a, 2 b int u + b).
            std::vector<Form*> cv = {nullptr, nullptr};
            Form gc = G->zeros();
            cv[0] = &gc;
            (void)J->covector({&x[0], &x[1]}, cv);
            const Real uu = PetscRealPart((*InnerProduct::create(V))(x[1], x[1]));
            const Real iu = PetscRealPart(ComposedFunctional::create(integral(u), {u})->value(x[1]));
            const auto g = G->values(gc);
            EXPECT_NEAR(PetscRealPart(g[0]), 0.5 * uu + 1.3, 1e-12 * (1 + uu));
            EXPECT_NEAR(PetscRealPart(g[1]), 2 * 0.6 * iu + 0.6, 1e-12 * (1 + std::abs(iu)));
            // Hessian covectors: symmetric, and the derivative of the covector.
            MultiForm u2(J->domains());
            u2[0] = test::random_form(G);
            u2[1] = test::random_form(V);
            std::vector<Form> hv, hu;
            for (int j = 0; j < 2; ++j) {
                hv.push_back(J->domain(j)->zeros());
                hu.push_back(J->domain(j)->zeros());
            }
            J->hessian_covector({&x[0], &x[1]}, {&v[0], &v[1]}, {&hv[0], &hv[1]});
            J->hessian_covector({&x[0], &x[1]}, {&u2[0], &u2[1]}, {&hu[0], &hu[1]});
            const Real a1 = test::dot(hv[0], u2[0]) + test::dot(hv[1], u2[1]);
            const Real a2 = test::dot(hu[0], v[0]) + test::dot(hu[1], v[1]);
            EXPECT_NEAR(a1, a2, 1e-12 * (1 + std::abs(a1)));
        }
}

// Scaling a form by a scalar expression of fields has second derivatives in every pair: the scalar's
// leaves together, a leaf with the form, the form twice.
TEST(GlobalSpace, ScalarScalingHasSecondDerivatives)
{
    for (int n = 1; n <= 3; ++n) {
        const auto M = test::make_manifold(n, 4, false);
        const auto V0 = M->space(0, Orientation::Straight), V1 = M->space(1, Orientation::Straight);
        const auto G = GlobalSpace::create(M, 1);
        const Expr f = Expr::argument(V0, "f"), x = Expr::argument(V1, "x"), c = Expr::argument(G, "c");
        const Expr y = (scalar::exp(0.1 * integral(f * f)) * component(c, 0) * component(c, 0)) * x;
        const auto Gop = ComposedOperator::create({y}, {f, x, c}, "s x");
        EXPECT_EQ(Gop->derivative_quality(2), DerivativeQuality::Exact);
        MultiForm p(Gop->domains()), v(Gop->domains()), w(Gop->domains()), wt(Gop->ranges());
        p[0] = test::random_form(V0);
        p[1] = test::random_form(V1);
        p[2] = G->form(std::vector<Scalar>{0.8});
        for (int j = 0; j < 3; ++j) {
            v[static_cast<std::size_t>(j)] = test::random_form(Gop->domain(j));
            w[static_cast<std::size_t>(j)] = test::random_form(Gop->domain(j));
        }
        wt[0] = test::random_form(Gop->range(0));
        const auto r = check_second_derivative(*Gop, p, v, w, wt, 1e-2, 6);
        test::detail::expect_quadratic(r.remainders, 1e-12, "second derivative");
        EXPECT_LT(r.symmetry, 1e-12);
        // A scalar without a second derivative (max) refuses second order.
        const Expr z = scalar::max(integral(f), component(c, 0)) * x;
        EXPECT_NE(ComposedOperator::create({z}, {f, x, c}, "max x")->derivative_quality(2), DerivativeQuality::Exact);
    }
}

TEST(GlobalSpace, ComponentRefusals)
{
    const auto M = test::make_manifold(2, 4, true);
    const auto G = GlobalSpace::create(M, 2);
    const Expr c = Expr::argument(G, "c");
    EXPECT_THROW((void)component(c, 2), TypeError);
    EXPECT_THROW((void)component(c, -1), TypeError);
    EXPECT_THROW((void)component(Expr::argument(M->space(0, Orientation::Straight), "f"), 0), TypeError);
    EXPECT_EQ(component(c, 1).name(), "c[1]");
}
