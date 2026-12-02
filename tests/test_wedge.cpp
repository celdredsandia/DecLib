#include "common.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

std::shared_ptr<const CupProduct> variant(bool symmetrized)
{
    return CupProduct::create(symmetrized ? CupProduct::Variant::Symmetrized : CupProduct::Variant::Plain);
}

// Straight forms are on the dual complex with twisted_on_primal; there the
// result carries no boundary data, so exact identities are checked on
// periodic grids only.
bool skip(const GridMapping& m, bool periodic) { return m == GridMapping::twisted_on_primal() && !periodic; }

} // namespace

TEST(Wedge, LeibnizRuleIsExact)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false})
                for (bool sym : {false, true}) {
                    if (skip(m, periodic)) continue;
                    const auto M = test::make_manifold(n, 4, periodic, m);
                    for (int k = 0; k <= n; ++k)
                        for (int l = 0; k + l + 1 <= n; ++l) {
                            const auto Vk = M->space(k, Orientation::Straight);
                            const auto Vl = M->space(l, Orientation::Straight);
                            const auto dk = ExteriorDerivative::create(Vk);
                            const auto dl = ExteriorDerivative::create(Vl);
                            const auto w = Wedge::create(Vk, Vl, variant(sym));
                            const auto w1 = Wedge::create(dk->range(), Vl, variant(sym));
                            const auto w2 = Wedge::create(Vk, dl->range(), variant(sym));
                            const auto dkl = ExteriorDerivative::create(w->range());
                            const Form a = test::random_form(Vk);
                            const Form b = test::random_form(Vl);
                            const Form lhs = (*dkl)((*w)(a, b));
                            Form rhs = (*w1)((*dk)(a), b);
                            rhs.axpy(k % 2 ? -1 : 1, (*w2)(a, (*dl)(b)));
                            EXPECT_LT(test::diff_max(lhs, rhs), 1e-12)
                                << n << "D k=" << k << " l=" << l << " " << test::mapping_name(m)
                                << (periodic ? " periodic" : " bounded") << (sym ? " symmetrized" : " plain");
                        }
                }
}

TEST(Wedge, SymmetrizedIsGradedCommutative)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = test::make_manifold(n, 4, true, m);
            for (int k = 0; k <= n; ++k)
                for (int l = 0; k + l <= n; ++l) {
                    const auto Vk = M->space(k, Orientation::Straight);
                    const auto Vl = M->space(l, Orientation::Straight);
                    const Form a = test::random_form(Vk);
                    const Form b = test::random_form(Vl);
                    const Form ab = (*Wedge::create(Vk, Vl, variant(true)))(a, b);
                    Form ba = (*Wedge::create(Vl, Vk, variant(true)))(b, a);
                    if ((k * l) % 2) ba.scale(-1);
                    EXPECT_LT(test::diff_max(ab, ba), 1e-12) << n << "D k=" << k << " l=" << l;
                }
        }
}

TEST(Wedge, PlainIsAssociative)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = test::make_manifold(n, 4, true, m);
            for (int k = 0; k <= n; ++k)
                for (int l = 0; k + l <= n; ++l)
                    for (int p = 0; k + l + p <= n; ++p) {
                        const auto Vk = M->space(k, Orientation::Straight);
                        const auto Vl = M->space(l, Orientation::Straight);
                        const auto Vp = M->space(p, Orientation::Straight);
                        const auto s = variant(false);
                        const Form a = test::random_form(Vk);
                        const Form b = test::random_form(Vl);
                        const Form c = test::random_form(Vp);
                        const auto wab = Wedge::create(Vk, Vl, s);
                        const auto wbc = Wedge::create(Vl, Vp, s);
                        const Form lhs = (*Wedge::create(wab->range(), Vp, s))((*wab)(a, b), c);
                        const Form rhs = (*Wedge::create(Vk, wbc->range(), s))(a, (*wbc)(b, c));
                        EXPECT_LT(test::diff_max(lhs, rhs), 1e-12) << n << "D " << k << l << p;
                    }
        }
}

TEST(Wedge, ConvergesToContinuousWedge)
{
    // 1-form ^ 1-form in 2D: (a ^ b)_xy = a_x b_y - a_y b_x.
    auto error = [](PetscInt N, const GridMapping& m, bool sym) {
        const auto M = test::make_manifold(2, N, true, m);
        const auto V1 = M->space(1, Orientation::Straight);
        const test::TrigForm ta{2, 1, {1, 2, 1}}, tb{2, 1, {2, 1, 1}};
        const Form a = test::from_components(V1, ta.value(), {6});
        const Form b = test::from_components(V1, tb.value(), {6});
        const auto w = Wedge::create(V1, V1, variant(sym));
        const Form got = (*w)(a, b);
        const Form want = test::from_components(w->range(), 
            [&](std::span<const Real> x, std::span<Scalar> o) {
                o[0] = ta.f(0, x) * tb.f(1, x) - ta.f(1, x) * tb.f(0, x);
            },
            {6});
        return test::diff_max(got, want) / want.norm_max();
    };
    for (const auto& m : mappings)
        for (bool sym : {false, true}) {
            const Real e1 = error(16, m, sym), e2 = error(32, m, sym);
            const Real rate = std::log2(e1 / e2);
            PetscPrintf(PETSC_COMM_WORLD, "  wedge 2D 1^1  %-20s %-16s error %.3e -> %.3e  rate %.2f\n",
                        test::mapping_name(m), sym ? "symmetrized" : "plain", e1, e2, rate);
            EXPECT_GT(rate, sym ? 1.8 : 0.9) << test::mapping_name(m) << " errors " << e1 << " " << e2;
        }
}

TEST(Wedge, FixedArgumentsAgreeWithApply)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, 4, periodic);
            for (int k = 0; k <= n; ++k)
                for (int l = 0; k + l <= n; ++l) {
                    const auto Vk = M->space(k, Orientation::Straight);
                    const auto Vl = M->space(l, Orientation::Straight);
                    const auto w = Wedge::create(Vk, Vl, variant(true));
                    const Form a = test::random_form(Vk);
                    const Form b = test::random_form(Vl);
                    const Form c = (*w)(a, b);
                    Form y = w->range()->zeros();
                    Mat A = w->fix_left(a)->assemble();
                    MatMult(A, b.global_vec(), y.global_vec());
                    EXPECT_LT(test::diff_max(y, c), 1e-12);
                    MatDestroy(&A);
                    Mat B = w->fix_right(b)->assemble();
                    MatMult(B, a.global_vec(), y.global_vec());
                    EXPECT_LT(test::diff_max(y, c), 1e-12);
                    MatDestroy(&B);
                }
        }
}

TEST(Wedge, BilinearTaylorRemainderIsExact)
{
    // B(a + e da, b + e db) - B(a, b) - e (B(da, b) + B(a, db)) = e^2 B(da, db).
    const auto M = test::make_manifold(2, 6, true);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto w = Wedge::create(V1, V1, variant(false));
    const Form a = test::random_form(V1), b = test::random_form(V1);
    const Form da = test::random_form(V1), db = test::random_form(V1);
    for (Real e : {1e-1, 1e-2, 1e-3}) {
        Form ae = a.copy(), be = b.copy();
        ae.axpy(e, da);
        be.axpy(e, db);
        Form r = (*w)(ae, be);
        r.axpy(-1, (*w)(a, b));
        Form lin = (*w->fix_right(b))(da);
        lin.axpy(1, (*w->fix_left(a))(db));
        r.axpy(-e, lin);
        Form q = (*w)(da, db);
        q.scale(e * e);
        EXPECT_LT(test::diff_max(r, q), 1e-13);
    }
}

TEST(Wedge, FiberProducts)
{
    const auto M = test::make_manifold(3, 3, true);
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto V1v = M->space(1, Orientation::Straight, Bundle::trivial(3));
    const auto V0v = M->space(0, Orientation::Straight, Bundle::trivial(3));
    const auto s = variant(false);
    // scale: f ^ (v_c) equals the scalar product componentwise; dot and cross follow.
    const auto ws = Wedge::create(V0, V1v, s, FiberProduct::scale());
    EXPECT_EQ(ws->range()->type().bundle.rank(), 3);
    const auto wd = Wedge::create(V0v, V1v, s, FiberProduct::dot());
    EXPECT_EQ(wd->range()->type().bundle.rank(), 1);
    const auto wc = Wedge::create(V0v, V1v, s, FiberProduct::cross());
    EXPECT_EQ(wc->range()->type().bundle.rank(), 3);
    // Dot of a vector form with itself shifted: compare against scalar wedges of components.
    const Form f = test::random_form(V0v);
    const Form g = test::random_form(V1v);
    const Form fd = (*wd)(f, g);
    const auto w11 = Wedge::create(V0, V1, s);
    // Extract components through the local arrays of the owned values.
    auto component = [](const Form& v, const SpacePtr& scalar_space, int c) {
        Form out = scalar_space->zeros();
        const PetscScalar* src;
        PetscScalar* dst;
        VecGetArrayRead(v.global_vec(), &src);
        VecGetArray(out.global_vec(), &dst);
        PetscInt nl;
        VecGetLocalSize(out.global_vec(), &nl);
        for (PetscInt i = 0; i < nl; ++i) dst[i] = src[3 * i + c];
        VecRestoreArray(out.global_vec(), &dst);
        VecRestoreArrayRead(v.global_vec(), &src);
        return out;
    };
    Form sum = V1->zeros();
    for (int c = 0; c < 3; ++c) sum.axpy(1, (*w11)(component(f, V0, c), component(g, V1, c)));
    EXPECT_LT(test::diff_max(sum, fd), 1e-12);
    const Form fc = (*wc)(f, g);
    Form cz = (*w11)(component(f, V0, 0), component(g, V1, 1));
    cz.axpy(-1, (*w11)(component(f, V0, 1), component(g, V1, 0)));
    EXPECT_LT(test::diff_max(component(fc, V1, 2), cz), 1e-12);
}

TEST(Wedge, Validation)
{
    const auto M = test::make_manifold(2, 4, true);
    const auto s = variant(false);
    EXPECT_THROW((void)Wedge::create(M->space(1, Orientation::Straight), M->space(1, Orientation::Twisted), s),
                 TypeError);
    EXPECT_THROW((void)Wedge::create(M->space(2, Orientation::Straight), M->space(1, Orientation::Straight), s),
                 TypeError);
    EXPECT_TRUE(s->exact_leibniz());
    EXPECT_FALSE(s->exact_graded_commutativity());
    EXPECT_TRUE(variant(true)->exact_graded_commutativity());
}
