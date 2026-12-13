// Multi-form spaces, multi-forms and block operators.
#include "operator_contract.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

// A mixed space: a straight 0-form, a twisted 1-form and a straight n-form.
MultiSpacePtr mixed(const std::shared_ptr<const DiscreteManifold>& M)
{
    const int n = M->dimension();
    return MultiFormSpace::create({M->space(0, Orientation::Straight), M->space(1, Orientation::Twisted),
                                   M->space(n, Orientation::Straight)},
                                  {"p", "u", "rho"});
}

MultiForm random_multi(const MultiSpacePtr& W)
{
    MultiForm x(W);
    for (std::size_t i = 0; i < W->size(); ++i) x[i] = test::random_form(W->component(i));
    return x;
}

Real sum_owned(const Form& f)
{
    Scalar s;
    VecSum(f.global_vec(), &s);
    return s;
}

} // namespace

TEST(Multi, ComponentsAreViewsOfTheMonolithicVector)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                const auto W = mixed(M);
                MultiForm x(W);
                EXPECT_EQ(x.size(), 3u);
                PetscInt N;
                VecGetSize(x.global_vec(), &N);
                EXPECT_EQ(N, W->global_size());
                // Writes through a component reach the monolithic vector...
                x["u"].fill(2);
                Scalar s;
                VecSum(x.global_vec(), &s);
                EXPECT_DOUBLE_EQ(s, 2.0 * static_cast<Real>(W->component(1)->global_size()));
                EXPECT_EQ(x.norm_max(), 2);
                // ...and writes through the monolithic vector reach the
                // components, their cached norms and their ghost values.
                EXPECT_EQ(x[0].norm_max(), 0);
                const auto st = x[0].state();
                VecSet(x.global_vec(), 3);
                EXPECT_EQ(x[0].norm_max(), 3);
                EXPECT_NE(x[0].state(), st);
                const auto lv = x[0].local_values();
                auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), lv);
                bool ghosts = true;
                for (std::size_t k = 0; k < h.extent(0); ++k) ghosts = ghosts && (h(k) == 3 || h(k) == 0);
                EXPECT_TRUE(ghosts);
                EXPECT_DOUBLE_EQ(sum_owned(x[2]), 3.0 * static_cast<Real>(W->component(2)->global_size()));
                // Assigning a form to a component copies it into the view.
                const Form r = test::random_form(W->component(1));
                x[1] = r.copy();
                EXPECT_EQ(test::diff_max(x[1], r), 0);
                Vec sub;
                IS is = W->global_is(1);
                VecGetSubVector(x.global_vec(), is, &sub);
                Form viewed = Form::view_of(W->component(1), sub);
                EXPECT_EQ(test::diff_max(viewed, r), 0);
                VecRestoreSubVector(x.global_vec(), is, &sub);
                ISDestroy(&is);
                EXPECT_THROW(x[1] = W->component(0)->zeros(), TypeError);
                // Copies are independent.
                MultiForm y = x.copy();
                y.scale(2);
                EXPECT_EQ(test::diff_max(x[1], r), 0);
                EXPECT_NEAR(y.norm_max(), 2 * x.norm_max(), 1e-14);
            }
}

TEST(Multi, IndexSetsPartitionTheVector)
{
    for (int n = 1; n <= 3; ++n) {
        const auto M = test::make_manifold(n, 4, false);
        const auto W = mixed(M);
        PetscInt lo, hi;
        MultiForm x(W);
        VecGetOwnershipRange(x.global_vec(), &lo, &hi);
        EXPECT_EQ(lo, W->first_index());
        EXPECT_EQ(hi - lo, W->local_size());
        PetscInt total = 0;
        for (std::size_t i = 0; i < W->size(); ++i) {
            IS is = W->global_is(i);
            PetscInt len, first;
            PetscBool stride;
            ISGetLocalSize(is, &len);
            ISStrideGetInfo(is, &first, nullptr);
            PetscObjectTypeCompare(reinterpret_cast<PetscObject>(is), ISSTRIDE, &stride);
            EXPECT_TRUE(stride);
            EXPECT_EQ(first, lo + W->local_offset(i));
            EXPECT_EQ(static_cast<std::size_t>(len), W->component(i)->local_size());
            total += len;
            // The component's own numbering maps onto the index set.
            Form probe = W->component(i)->zeros();
            PetscInt clo, chi;
            VecGetOwnershipRange(probe.global_vec(), &clo, &chi);
            if (chi > clo) {
                EXPECT_EQ(W->monolithic_index(i, clo), first);
                EXPECT_EQ(W->monolithic_index(i, chi - 1), first + len - 1);
            }
            ISDestroy(&is);
        }
        EXPECT_EQ(total, W->local_size());
        EXPECT_EQ(W->index("rho"), 2u);
        EXPECT_EQ(W->name(1), "u");
        EXPECT_THROW((void)W->index("q"), Error);
        EXPECT_TRUE(W->dual_space()->component(1)->same_type_as(*W->component(1)->dual_space()));
    }
}

TEST(Multi, SpaceErrors)
{
    const auto M = test::make_manifold(2, 4, true);
    const auto N = test::make_manifold(2, 4, true);
    const auto V = M->space(0, Orientation::Straight);
    EXPECT_THROW((void)MultiFormSpace::create({}), TypeError);
    EXPECT_THROW((void)MultiFormSpace::create({V, N->space(0, Orientation::Straight)}), TypeError);
    EXPECT_THROW((void)MultiFormSpace::create({V, V}, {"a"}), TypeError);
    EXPECT_THROW((void)MultiFormSpace::create({V, V}, {"a", "a"}), TypeError);
    const auto W = MultiFormSpace::create({V, V});
    EXPECT_EQ(W->name(1), "1");
    Vec v;
    VecCreateMPI(PETSC_COMM_WORLD, W->local_size(), PETSC_DETERMINE, &v);
    VecSetType(v, VECKOKKOS);
    VecSet(v, 5);
    {
        MultiForm x = MultiForm::view_of(W, v);
        EXPECT_EQ(x[1].norm_max(), 5);
        x[0].fill(1);
    }
    Real mn;
    VecMin(v, nullptr, &mn);
    EXPECT_EQ(mn, 1);
    VecDestroy(&v);
}

namespace {

// The mixed Hodge Laplacian on (k-1, k)-forms, with ranges in the dual spaces:
// [[ star, d^dagger star ], [ star d, 0 ]].
MultiOpPtr mixed_laplacian(const std::shared_ptr<const DiscreteManifold>& M, int k, Orientation o)
{
    const auto V0 = M->space(k - 1, o);
    const auto d = ExteriorDerivative::create(V0);
    const auto V1 = d->range();
    const OpPtr s0 = HodgeStar::create(V0), s1 = HodgeStar::create(V1);
    return MultiOperator::create({{s0, d->pairing_adjoint() * s1}, {s1 * d, nullptr}});
}

} // namespace

TEST(Multi, BlockOperatorsHaveTheContract)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                for (int k = 1; k <= n; ++k)
                    for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                        const std::string what = std::to_string(n) + "D " + test::mapping_name(m) +
                                                 (periodic ? " periodic" : " bounded") + " k=" + std::to_string(k) +
                                                 (o == Orientation::Straight ? " straight" : " twisted");
                        const auto A = mixed_laplacian(M, k, o);
                        test::check_multi_contract(A, what + " mixed Laplacian");
                        test::check_multi_contract(transpose(A), what + " transpose");
                        test::check_multi_contract(transpose(A) * A, what + " normal operator");
                    }
            }
}

TEST(Multi, BlockAlgebra)
{
    const auto M = test::make_manifold(2, 4, false);
    const auto A = mixed_laplacian(M, 1, Orientation::Straight);
    const auto At = transpose(A);
    const MultiForm x = test::random_multi(A->domains());
    // Products, sums and scalings act like their definitions.
    const MultiForm ax = (*A)(x);
    const MultiForm p = (*(At * A))(x);
    EXPECT_LT(test::multi_diff_max(p, (*At)(ax)), 1e-12 * std::max<Real>(1, p.norm_max()));
    MultiForm s = (*(A + 2.0 * A - A))(x);
    MultiForm want = ax.copy();
    want.scale(2);
    EXPECT_LT(test::multi_diff_max(s, want), 1e-12 * std::max<Real>(1, want.norm_max()));
    // Identity, block diagonals and one-by-one operators.
    const auto I = identity(A->domains());
    EXPECT_TRUE(I->is_identity());
    EXPECT_TRUE(I->is_diagonal());
    EXPECT_FALSE(A->is_diagonal());
    EXPECT_EQ(test::multi_diff_max((*I)(x), x), 0);
    const auto D = block_diag({HodgeStar::create(A->domains()->component(0)), HodgeStar::create(A->domains()->component(1))});
    EXPECT_TRUE(D->is_diagonal());
    EXPECT_FALSE(D->is_identity());
    test::check_multi_contract(D, "block diagonal");
    const auto d = ExteriorDerivative::create(M->space(0, Orientation::Straight));
    const auto one = MultiOperator::create({{d}});
    EXPECT_EQ(one->as_operator(), d);
    EXPECT_THROW((void)A->as_operator(), TypeError);
    // A zero row needs its space.
    EXPECT_THROW((void)MultiOperator::create({{d}, {nullptr}}), TypeError);
    const auto W = MultiFormSpace::create({d->range(), M->space(2, Orientation::Twisted)});
    const auto Z = MultiOperator::create({{d}, {nullptr}}, {}, W);
    test::check_multi_contract(Z, "zero row");
    const MultiForm z = (*Z)(test::random_multi(Z->domains()));
    EXPECT_EQ(z[1].norm_max(), 0);
    // Mismatched blocks.
    EXPECT_THROW((void)MultiOperator::create({{d, d}, {d}}), TypeError);
    EXPECT_THROW((void)MultiOperator::create({{d}, {HodgeStar::create(d->range())}}), TypeError);
    EXPECT_THROW((void)(A * A), TypeError);
}

TEST(Multi, EssentialConditionsOnOneComponent)
{
    // A block-diagonal system whose first component carries a Dirichlet
    // condition: the result agrees with apply_essential() on that block
    // alone, for MATNEST and monolithic matrices.
    for (int n = 1; n <= 3; ++n) {
        const auto M = test::make_manifold(n, 4, false);
        const FormFunction g = [](std::span<const Real> x, std::span<Scalar> v) { v[0] = 1 + x[0]; };
        const auto V0 = M->space(0, Orientation::Straight)->with_essential({EssentialCondition{BoundaryRegion::all(), g}});
        const auto V1 = M->space(1, Orientation::Straight);
        const auto W = MultiFormSpace::create({V0, V1});
        const OpPtr L = hodge_laplacian(V0);
        const OpPtr S = HodgeStar::create(V1);
        const auto A = MultiOperator::create({{L, nullptr}, {nullptr, transpose(S) * S}});
        // Reference: the first block alone.
        Mat L0 = L->assemble();
        Form x0 = V0->zeros(), b0 = test::random_form(V0);
        const Form b0in = b0.copy();
        apply_essential(*V0, L0, x0, b0);
        for (MatType type : {MATNEST, MATAIJKOKKOS}) {
            SCOPED_TRACE(type);
            Mat Am = A->assemble(type);
            MultiForm x(W), b(W);
            b[0] = b0in.copy();
            b[1] = test::random_form(V1);
            const Form b1 = b[1].copy();
            apply_essential(*W, Am, x, b);
            EXPECT_LT(test::diff_max(x[0], x0), 1e-13);
            EXPECT_LT(test::diff_max(b[0], b0), 1e-12 * std::max<Real>(1, b0.norm_max()));
            EXPECT_EQ(test::diff_max(b[1], b1), 0);
            EXPECT_EQ(x[1].norm_max(), 0);
            // The modified matrix acts like the modified block.
            const MultiForm v = test::random_multi(W);
            MultiForm av(W);
            MatMult(Am, v.global_vec(), av.global_vec());
            Form want = V0->zeros();
            MatMult(L0, v[0].global_vec(), want.global_vec());
            EXPECT_LT(test::diff_max(av[0], want), 1e-12 * std::max<Real>(1, want.norm_max()));
            MatDestroy(&Am);
        }
        MatDestroy(&L0);
        // A coupled system: MATNEST (eliminated block by block) and the
        // monolithic matrix (MatZeroRowsColumns) agree, and the constrained
        // rows are unit rows with the prescribed values on the right.
        const auto d = ExteriorDerivative::create(V0);
        const auto B = MultiOperator::create({{L, transpose(d)}, {d, nullptr}});
        MultiForm bin = test::random_multi(W);
        Mat An = B->assemble(MATNEST), Am = B->assemble(MATAIJKOKKOS);
        MultiForm xn(W), bn = bin.copy(), xm(W), bm = bin.copy();
        apply_essential(*W, An, xn, bn);
        apply_essential(*W, Am, xm, bm);
        EXPECT_LT(test::multi_diff_max(bn, bm), 1e-12 * std::max<Real>(1, bm.norm_max()));
        const MultiForm v = test::random_multi(W);
        MultiForm an(W), am(W);
        MatMult(An, v.global_vec(), an.global_vec());
        MatMult(Am, v.global_vec(), am.global_vec());
        EXPECT_LT(test::multi_diff_max(an, am), 1e-12 * std::max<Real>(1, am.norm_max()));
        MatMultTranspose(An, v.global_vec(), an.global_vec());
        MatMultTranspose(Am, v.global_vec(), am.global_vec());
        EXPECT_LT(test::multi_diff_max(an, am), 1e-12 * std::max<Real>(1, am.norm_max()));
        IS c = W->essential_is();
        PetscInt nc;
        ISGetSize(c, &nc);
        EXPECT_GT(nc, 0);
        Vec bc, vc, ac;
        MatMult(Am, v.global_vec(), am.global_vec());
        VecGetSubVector(am.global_vec(), c, &ac);
        VecGetSubVector(v.global_vec(), c, &vc);
        Real e;
        VecAXPY(ac, -1, vc);
        VecNorm(ac, NORM_INFINITY, &e);
        EXPECT_LT(e, 1e-14);
        VecRestoreSubVector(v.global_vec(), c, &vc);
        VecRestoreSubVector(am.global_vec(), c, &ac);
        VecGetSubVector(bm.global_vec(), c, &bc);
        VecGetSubVector(xm.global_vec(), c, &vc);
        VecAXPY(bc, -1, vc);
        VecNorm(bc, NORM_INFINITY, &e);
        EXPECT_LT(e, 1e-14);
        VecRestoreSubVector(xm.global_vec(), c, &vc);
        VecRestoreSubVector(bm.global_vec(), c, &bc);
        ISDestroy(&c);
        MatDestroy(&An);
        MatDestroy(&Am);
        MultiForm wrong(MultiFormSpace::create({V1, V1}));
        Mat Aw = A->assemble();
        MultiForm x(W);
        EXPECT_THROW(apply_essential(*W, Aw, x, wrong), TypeError);
        MatDestroy(&Aw);
    }
}

namespace {

std::shared_ptr<const DiscreteManifold> coupled_grid()
{
    return test::make_manifold(2, 12, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
}

Real op_rel_diff(const OpPtr& A, const OpPtr& B)
{
    const Form v = test::random_form(A->domain());
    const Form y1 = (*A)(v), y2 = (*B)(v);
    return test::diff_max(y1, y2) / std::max<Real>(1, y2.norm_max());
}

Real multi_rel_diff(const MultiForm& a, const MultiForm& b)
{
    return test::multi_diff_max(a, b) / std::max<Real>(1, b.norm_max());
}

} // namespace

TEST(Multi, ComposedOperatorsWithSeveralOutputs)
{
    const auto M = coupled_grid();
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto d0 = ExteriorDerivative::create(V0);
    const auto d1 = ExteriorDerivative::create(V1);
    const auto w = Wedge::create(V0, V1, CupProduct::create());
    const Expr p = Expr::argument(V0, "p"), u = Expr::argument(V1, "u");
    // G0 = p^2 + p/2 (no u), G1 = p ^ u + d p, G2 = d u (no p). The outputs share p.
    const std::vector<Expr> out{p * p + 0.5 * p, (*w)(p, u) + (*d0)(p), (*d1)(u)};
    const auto G = ComposedOperator::create(out, {p, u}, "coupled");
    ASSERT_EQ(G->num_outputs(), 3);
    EXPECT_EQ(G->structure(), Structure::Nonlinear);
    EXPECT_TRUE(G->range(2)->same_type_as(*d1->range()));
    EXPECT_EQ(G->domains()->size(), 2u);
    EXPECT_EQ(G->ranges()->size(), 3u);
    MultiForm x = test::random_multi(G->domains());
    // Each output agrees with the operator built from it alone.
    MultiForm y(G->ranges());
    G->apply(x, y);
    for (int i = 0; i < 3; ++i) {
        const auto Gi = ComposedOperator::create(out[i], {p, u});
        Form yi = Gi->range()->zeros();
        Gi->apply({&x[0], &x[1]}, yi);
        EXPECT_LT(test::diff_max(y[i], yi), 1e-13 * std::max<Real>(1, yi.norm_max()));
    }
    // The single-output interface refuses.
    EXPECT_THROW((void)G->as_nonlinear(), TypeError);
    EXPECT_THROW((void)G->jacobian({&x[0], &x[1]}, 0), TypeError);
    // Jacobian blocks are the partials; blocks with no dependence are null.
    const MultiOpPtr J = G->jacobian(x);
    ASSERT_EQ(J->rows(), 3u);
    ASSERT_EQ(J->cols(), 2u);
    EXPECT_EQ(J->block(0, 1), nullptr);
    EXPECT_EQ(J->block(2, 0), nullptr);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 2; ++j) {
            if (!J->block(i, j)) continue;
            const OpPtr want = ComposedOperator::create(out[i], {p, u})->jacobian({&x[0], &x[1]}, j);
            EXPECT_LT(op_rel_diff(J->block(i, j), want), 1e-13) << i << j;
        }
    test::check_multi_contract(J, "multi-output Jacobian");
    // One forward and one reverse sweep agree with the blocks.
    const MultiOpPtr B = MultiOperator::create({{J->block(0, 0), nullptr}, {J->block(1, 0), J->block(1, 1)},
                                                {nullptr, J->block(2, 1)}},
                                               J->domains(), J->ranges());
    const MultiForm v = test::random_multi(G->domains());
    MultiForm jv(G->ranges());
    G->apply_jacobian(x, v, jv);
    EXPECT_LT(multi_rel_diff(jv, (*B)(v)), 1e-13);
    EXPECT_LT(multi_rel_diff((*J)(v), (*B)(v)), 1e-13);
    const MultiForm wv = test::random_multi(G->ranges());
    MultiForm z(G->domains()), zb(G->domains());
    G->apply_jacobian_transpose(x, wv, z);
    B->apply_transpose(wv, zb);
    EXPECT_LT(multi_rel_diff(z, zb), 1e-13);
    J->apply_transpose(wv, zb);
    EXPECT_LT(multi_rel_diff(z, zb), 1e-13);
    // Taylor test: the remainder of G(x + h v) - G(x) - h J v is second order.
    Real prev = 0;
    for (Real h : {1e-2, 5e-3, 2.5e-3}) {
        MultiForm xh = x.copy();
        xh.axpy(h, v);
        MultiForm r(G->ranges());
        G->apply(xh, r);
        r.axpy(-1, y);
        r.axpy(-h, jv);
        const Real e = r.norm2();
        if (prev > 0) EXPECT_GT(prev / e, 3.5);
        prev = e;
    }
    // The Jacobian follows later changes of the point.
    x[1].scale(3);
    EXPECT_LT(op_rel_diff(J->block(1, 0), w->fix_right(x[1]) + d0), 1e-13);
    // Several outputs without arguments, and repeated outputs.
    const auto R = ComposedOperator::create({u, u, (*d1)(u)}, {u});
    MultiForm xr = test::random_multi(R->domains()), yr(R->ranges());
    R->apply(xr, yr);
    EXPECT_EQ(test::diff_max(yr[0], xr[0]), 0);
    EXPECT_EQ(test::diff_max(yr[1], xr[0]), 0);
    EXPECT_THROW((void)ComposedOperator::create(std::vector<Expr>{}, {u}), TypeError);
}

namespace {

// A WENO interior product whose approximate Jacobian drops the derivative in
// X (the default approximate_jacobian_left of an operator not linear in X).
class DropsLeft final : public BilinearOperator {
public:
    explicit DropsLeft(std::shared_ptr<const InteriorProduct> ip) : ip_(std::move(ip)) {}
    const SpacePtr& left() const noexcept override { return ip_->left(); }
    const SpacePtr& right() const noexcept override { return ip_->right(); }
    const SpacePtr& range() const noexcept override { return ip_->range(); }
    void apply(const Form& a, const Form& b, Form& c) const override { ip_->apply(a, b, c); }
    bool is_linear_in_left() const noexcept override { return false; }
    bool is_linear_in_right() const noexcept override { return false; }
    OpPtr approximate_jacobian_right(const Form& a, const Form& b) const override
    {
        return ip_->approximate_jacobian_right(a, b);
    }
    bool has_approximate_jacobian_right() const noexcept override { return true; }
    std::string name() const override { return "drops-left " + ip_->name(); }

private:
    std::shared_ptr<const InteriorProduct> ip_;
};

} // namespace

TEST(Multi, ApproximateMultiOutputJacobians)
{
    const auto M = coupled_grid();
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(1, Orientation::Straight);
    const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5));
    const Expr X = Expr::argument(XS, "X"), a = Expr::argument(V, "a");
    // (i_X a, a): WENO is not differentiable in X or a, so only Approximate works.
    const auto G = ComposedOperator::create({(*ip)(X, a), a}, {X, a});
    const MultiForm x = test::random_multi(G->domains());
    EXPECT_THROW((void)G->jacobian(x), TypeError);
    const MultiOpPtr J = G->jacobian(x, Linearization::Approximate);
    // Output 0 depends on X through the frozen derivative in X.
    ASSERT_NE(J->block(0, 0), nullptr);
    EXPECT_LT(op_rel_diff(J->block(0, 0), ip->approximate_jacobian_left(x[0], x[1])), 1e-13);
    EXPECT_EQ(J->block(1, 0), nullptr);
    // An operator whose approximation drops the path through X: output 0
    // depends on X, but the block is null, as for an output that does not
    // depend on X at all.
    const auto drop = std::make_shared<const DropsLeft>(ip);
    const auto Gd = ComposedOperator::create({(*drop)(X, a), a}, {X, a});
    const MultiOpPtr Jd = Gd->jacobian(x, Linearization::Approximate);
    EXPECT_EQ(Jd->block(0, 0), nullptr);
    EXPECT_LT(op_rel_diff(Jd->block(0, 1), ip->linearization(x[0], x[1])), 1e-13);
    EXPECT_LT(op_rel_diff(J->block(0, 1), ip->linearization(x[0], x[1])), 1e-13);
    EXPECT_LT(op_rel_diff(J->block(1, 1), identity(V)), 1e-14);
    test::check_multi_contract(J, "approximate multi-output Jacobian");
}

TEST(Multi, LinearComposedOperatorsAsBlockOperators)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            SCOPED_TRACE("n = " + std::to_string(n) + (periodic ? " periodic" : " bounded"));
            const auto M = test::make_manifold(n, 4, periodic);
            const auto A = mixed_laplacian(M, 1, Orientation::Straight);
            const auto V = A->domains()->component(0), U = A->domains()->component(1);
            const Expr s = Expr::argument(V, "s"), q = Expr::argument(U, "q");
            const auto s0 = HodgeStar::create(V);
            const auto d = ExteriorDerivative::create(V);
            const auto s1 = HodgeStar::create(d->range());
            const auto G = ComposedOperator::create({(*s0)(s) + (*(d->pairing_adjoint() * s1))(q), (*s1)((*d)(s))},
                                                    {s, q});
            ASSERT_EQ(G->structure(), Structure::Linear);
            const MultiOpPtr L = G->as_multi_linear();
            const MultiForm x = test::random_multi(L->domains());
            EXPECT_LT(multi_rel_diff((*L)(x), (*A)(x)), 1e-12);
            EXPECT_EQ(L->block(1, 1), nullptr);
            Mat a = L->assemble(MATAIJKOKKOS), b = A->assemble(MATAIJKOKKOS);
            EXPECT_LT(test::mat_diff_norm(a, b), 1e-12 * std::max<Real>(1, test::detail::mat_norm(b)));
            MatDestroy(&a);
            MatDestroy(&b);
            test::check_multi_contract(L, "as_multi_linear");
        }
    const auto M = coupled_grid();
    const auto V0 = M->space(0, Orientation::Straight);
    const Expr p = Expr::argument(V0, "p");
    EXPECT_THROW((void)ComposedOperator::create({p * p, p}, {p})->as_multi_linear(), TypeError);
}

TEST(Multi, BilinearJacobians)
{
    const auto M = coupled_grid();
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto w = Wedge::create(V0, V1, CupProduct::create());
    const Form a = test::random_form(V0), b = test::random_form(V1);
    const MultiOpPtr J = w->jacobian(a, b);
    ASSERT_EQ(J->rows(), 1u);
    ASSERT_EQ(J->cols(), 2u);
    EXPECT_EQ(J->domains()->name(0), "left");
    EXPECT_EQ(J->domains()->name(1), "right");
    EXPECT_LT(op_rel_diff(J->block(0, 0), w->fix_right(b)), 1e-14);
    EXPECT_LT(op_rel_diff(J->block(0, 1), w->fix_left(a)), 1e-14);
    // Exact for a bilinear map: B(a + da, b + db) - B(a, b) - B(da, db) = J (da, db).
    const MultiForm v = test::random_multi(J->domains());
    Form r = (*w)(a + v[0], b + v[1]);
    r.axpy(-1, (*w)(a, b));
    r.axpy(-1, (*w)(v[0], v[1]));
    const MultiForm jv = (*J)(v);
    EXPECT_LT(test::diff_max(jv[0], r), 1e-12 * std::max<Real>(1, r.norm_max()));
    test::check_multi_contract(J, "wedge Jacobian");
    const MultiOpPtr Ja = w->approximate_jacobian(a, b);
    EXPECT_LT(multi_rel_diff((*Ja)(v), jv), 1e-14);
    EXPECT_THROW((void)w->jacobian(b, a), TypeError);
    // Centered interior products are bilinear; WENO ones only have the
    // approximate Jacobian, whose X block freezes the reconstruction.
    const Form X = test::random_form(XS);
    const auto ce = InteriorProduct::create(XS, V1, ExtrusionScheme::centered());
    test::check_multi_contract(ce->jacobian(X, b), "centered i_X Jacobian");
    const auto we = InteriorProduct::create(XS, V1, ExtrusionScheme::weno(5));
    EXPECT_THROW((void)we->jacobian(X, b), TypeError);
    const MultiOpPtr Jw = we->approximate_jacobian(X, b);
    ASSERT_NE(Jw->block(0, 0), nullptr);
    EXPECT_LT(op_rel_diff(Jw->block(0, 0), we->approximate_jacobian_left(X, b)), 1e-13);
    EXPECT_LT(op_rel_diff(Jw->block(0, 1), we->linearization(X, b)), 1e-13);
    test::check_multi_contract(Jw, "WENO i_X approximate Jacobian");
}

TEST(Multi, FormSpacesConvertToOneComponentSpaces)
{
    const auto M = test::make_manifold(2, 4, true);
    const auto V = M->space(0, Orientation::Straight);
    // A FormSpace stands for its one-component multi-form space.
    const MultiSpacePtr W = V;
    ASSERT_TRUE(W);
    EXPECT_EQ(W->size(), 1u);
    EXPECT_EQ(W->name(0), "0");
    EXPECT_TRUE(W->component(0)->same_type_as(*V));
    EXPECT_FALSE(MultiSpacePtr(SpacePtr{}));
    MultiForm x(V);
    x[0] = test::random_form(V);
    const MultiOpPtr I = identity(MultiSpacePtr(V));
    EXPECT_TRUE(I->is_identity());
    EXPECT_EQ(test::multi_diff_max((*I)(x), x), 0);
    const OpPtr L = hodge_laplacian(V);
    const MultiOpPtr A = MultiOperator::create({{L}}, V, V);
    EXPECT_EQ(test::diff_max((*A)(x)[0], (*L)(x[0])), 0);
    const NullSpace N = NullSpace::constants(MultiSpacePtr(V), 0);
    EXPECT_EQ(N.size(), 1u);
}

TEST(Multi, LinearOperatorsAndBlockOperatorsAreOneKind)
{
    const auto M = test::make_manifold(2, 4, true);
    const auto V0 = M->space(0, Orientation::Straight);
    const auto d = ExteriorDerivative::create(V0);
    const OpPtr L = hodge_laplacian(V0);
    // A single-form operator acts on one-component multi-forms and is its own
    // only block.
    EXPECT_EQ(L->rows(), 1u);
    EXPECT_EQ(L->cols(), 1u);
    EXPECT_TRUE(L->domains()->component(0)->same_type_as(*V0));
    EXPECT_EQ(L->block(0, 0), L);
    EXPECT_THROW((void)L->block(0, 1), Error);
    MultiForm x(V0);
    x[0] = test::random_form(V0);
    EXPECT_EQ(test::diff_max((*L)(x)[0], (*L)(x[0])), 0);
    MultiForm y(d->range());
    y[0] = test::random_form(d->range());
    MultiForm dty(V0);
    d->apply_transpose(y, dty);
    Form want(V0);
    d->apply_transpose(y[0], want);
    EXPECT_EQ(test::diff_max(dty[0], want), 0);
    // A block operator is a LinearOperator: a one-by-one block acts on forms,
    // a larger one has no single domain.
    const MultiOpPtr one = MultiOperator::create({{L}});
    const OpPtr as_op = one;
    EXPECT_TRUE(as_op->domain()->same_type_as(*V0));
    EXPECT_EQ(test::diff_max((*as_op)(x[0]), (*L)(x[0])), 0);
    EXPECT_EQ(as_op->block(0, 0), L);
    const MultiOpPtr A = mixed_laplacian(M, 1, Orientation::Straight);
    const OpPtr Aop = A;
    EXPECT_FALSE(Aop->domain());
    EXPECT_FALSE(Aop->range());
    EXPECT_EQ(Aop->rows(), 2u);
    EXPECT_THROW((void)(*Aop)(x[0]), TypeError);
    EXPECT_EQ(MultiOperator::from(Aop), A);
    // from() wraps a single-form operator as a one-by-one block.
    const MultiOpPtr wrapped = MultiOperator::from(L);
    EXPECT_EQ(wrapped->block(0, 0), L);
    EXPECT_EQ(wrapped->as_operator(), L);
    // Mixed algebra: block operators combine with single-form operators through
    // the OpPtr operators, and one-by-one results act like the single-form ones.
    const OpPtr sum = as_op + L;
    Form twice = (*L)(x[0]);
    twice.scale(2);
    EXPECT_LT(test::diff_max((*sum)(x[0]), twice), 1e-12 * std::max<Real>(1, twice.norm_max()));
    const OpPtr prod = transpose(OpPtr(A)) * OpPtr(A);
    const MultiForm z = test::random_multi(A->domains());
    const MultiForm pz = (*prod)(z);
    const MultiForm want_pz = (*transpose(A))((*A)(z));
    EXPECT_LT(test::multi_diff_max(pz, want_pz), 1e-12 * std::max<Real>(1, want_pz.norm_max()));
    EXPECT_THROW((void)(Aop * L), TypeError);
    // The inverse of a one-by-one block is the inverse of its block; a larger
    // block operator has none.
    const OpPtr star = HodgeStar::create(V0);
    const OpPtr inv = inverse(OpPtr(MultiOperator::create({{star}})));
    const Form sx = (*star)(x[0]);
    EXPECT_LT(test::diff_max((*inv)(sx), x[0]), 1e-10 * std::max<Real>(1, x[0].norm_max()));
    EXPECT_THROW((void)inverse(Aop), TypeError);
}
