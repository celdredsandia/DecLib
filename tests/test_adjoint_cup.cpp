// Products of straight and twisted forms (AdjointCup) and the boundary
// values of products on the dual complex.
#include "common.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

// Grids for the identities: periodic, bounded in every direction (box) and
// bounded along the first axis only (channel, from 2D up).
enum class Grid { Periodic, Box, Channel };

const char* grid_name(Grid g)
{
    switch (g) {
    case Grid::Periodic: return "periodic";
    case Grid::Box: return "box";
    default: return "channel";
    }
}

std::shared_ptr<const DiscreteManifold> make_grid(int n, Grid g, const GridMapping& m, PetscInt N = 4)
{
    std::array<bool, 3> periodic = {g == Grid::Periodic, g != Grid::Box, g != Grid::Box};
    return test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, periodic, m);
}

std::vector<Grid> grids(int n)
{
    if (n == 1) return {Grid::Periodic, Grid::Box};
    return {Grid::Periodic, Grid::Box, Grid::Channel};
}

CupProduct::Variant variant_of(bool sym) { return sym ? CupProduct::Variant::Symmetrized : CupProduct::Variant::Plain; }

bool has_boundary(const SpacePtr& V, Grid g)
{
    return g != Grid::Periodic && V->cells().complex == Complex::Dual && V->type().degree < V->manifold().dimension();
}

// Random natural boundary data on a dual-hosted form of a bounded grid.
void random_boundary_values(Form& f, Grid g)
{
    if (!has_boundary(f.space_ptr(), g)) return;
    f.set_boundary_values(test::random_form(f.space().boundary_space()));
}

// d f, with the boundary derivative of the boundary data of f as its boundary data.
Form derivative(const Form& f, Grid g)
{
    const auto d = ExteriorDerivative::create(f.space_ptr());
    Form df = (*d)(f);
    if (f.has_boundary_values() && has_boundary(d->range(), g))
        df.set_boundary_values((*BoundaryExteriorDerivative::create(f.space().boundary_space()))(f.boundary_values()));
    return df;
}

Real pair(const SpacePtr& V, const Form& x, const Form& y) { return (*TopologicalPairing::create(V))(x, y); }

std::string label(int n, int k, int l, const GridMapping& m, Grid g, bool sym)
{
    return std::to_string(n) + "D k=" + std::to_string(k) + " l=" + std::to_string(l) + " " + test::mapping_name(m) +
           " " + grid_name(g) + (sym ? " symmetrized" : " plain");
}

} // namespace

TEST(AdjointCup, IsThePairingAdjointOfTheCup)
{
    // <a, b ^ c~> = <a cup b, c~>, with natural boundary data on b and c~.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (Grid g : grids(n))
                for (bool sym : {true, false}) {
                    if (!sym && g != Grid::Periodic) continue; // plain needs periodic axes
                    const auto M = make_grid(n, g, m);
                    for (int k = 0; k <= n; ++k)
                        for (int l = 0; k + l <= n; ++l) {
                            const auto Va = M->space(n - k - l, Orientation::Straight);
                            const auto Vb = M->space(k, Orientation::Straight);
                            const auto Vc = M->space(l, Orientation::Twisted);
                            const auto w = Wedge::create(Vb, Vc, AdjointCup::create(variant_of(sym)));
                            const auto cup = Wedge::create(Va, Vb, CupProduct::create(variant_of(sym)));
                            EXPECT_EQ(w->range()->type(), FormType(k + l, Orientation::Twisted));
                            const Form a = test::random_form(Va);
                            Form b = test::random_form(Vb);
                            Form c = test::random_form(Vc);
                            random_boundary_values(b, g);
                            random_boundary_values(c, g);
                            const Real lhs = pair(Va, a, (*w)(b, c));
                            const Real rhs = pair(cup->range(), (*cup)(a, b), c);
                            EXPECT_NEAR(lhs, rhs, 1e-12 * (1 + std::abs(rhs))) << label(n, k, l, m, g, sym);
                        }
                }
}

TEST(AdjointCup, TwistedFirstIsGradedCommutative)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (Grid g : grids(n)) {
                const auto M = make_grid(n, g, m);
                for (int k = 0; k <= n; ++k)
                    for (int l = 0; k + l <= n; ++l) {
                        const auto Vb = M->space(k, Orientation::Straight);
                        const auto Vc = M->space(l, Orientation::Twisted);
                        Form b = test::random_form(Vb);
                        Form c = test::random_form(Vc);
                        random_boundary_values(b, g);
                        random_boundary_values(c, g);
                        const auto s = AdjointCup::create();
                        const Form bc = (*Wedge::create(Vb, Vc, s))(b, c);
                        Form cb = (*Wedge::create(Vc, Vb, s))(c, b);
                        const Scalar sign = (k * l) % 2 ? -1 : 1;
                        EXPECT_EQ(bc.has_boundary_values(), cb.has_boundary_values());
                        if (bc.has_boundary_values()) {
                            Form gb = cb.boundary_values();
                            gb.axpy(-sign, bc.boundary_values());
                            EXPECT_LT(gb.norm_max(), 1e-12) << label(n, k, l, m, g, true) << " boundary values";
                        }
                        cb.scale(sign);
                        EXPECT_LT(test::diff_max(bc, cb), 1e-12) << label(n, k, l, m, g, true);
                    }
            }
}

TEST(AdjointCup, LeibnizRuleIsExact)
{
    // d(b ^ c~) = db ^ c~ + (-1)^k b ^ dc~ on every cell, with boundary data
    // on both arguments.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (Grid g : grids(n))
                for (bool sym : {true, false}) {
                    if (!sym && g != Grid::Periodic) continue; // plain needs periodic axes
                    const auto M = make_grid(n, g, m);
                    const auto s = AdjointCup::create(variant_of(sym));
                    for (int k = 0; k <= n; ++k)
                        for (int l = 0; k + l + 1 <= n; ++l) {
                            const auto Vb = M->space(k, Orientation::Straight);
                            const auto Vc = M->space(l, Orientation::Twisted);
                            Form b = test::random_form(Vb);
                            Form c = test::random_form(Vc);
                            random_boundary_values(b, g);
                            random_boundary_values(c, g);
                            const Form db = derivative(b, g);
                            const Form dc = derivative(c, g);
                            const auto w = Wedge::create(Vb, Vc, s);
                            const Form lhs = (*ExteriorDerivative::create(w->range()))((*w)(b, c));
                            Form rhs = (*Wedge::create(db.space_ptr(), Vc, s))(db, c);
                            rhs.axpy(k % 2 ? -1 : 1, (*Wedge::create(Vb, dc.space_ptr(), s))(b, dc));
                            EXPECT_LT(test::diff_max(lhs, rhs), 1e-12) << label(n, k, l, m, g, sym);
                        }
                }
}

TEST(CupProduct, LeibnizRuleIsExactWithBoundaryValues)
{
    // On the dual complex, the trace boundary values make the Leibniz rule
    // exact next to walls (box edges and corners included) when the boundary
    // data of da and db are the boundary derivatives of those of a and b.
    for (int n = 1; n <= 3; ++n)
        for (Grid g : grids(n))
            for (bool sym : {false, true}) {
                const auto m = GridMapping::twisted_on_primal();
                const auto M = make_grid(n, g, m);
                const auto s = CupProduct::create(variant_of(sym));
                for (int k = 0; k <= n; ++k)
                    for (int l = 0; k + l + 1 <= n; ++l) {
                        const auto Va = M->space(k, Orientation::Straight);
                        const auto Vb = M->space(l, Orientation::Straight);
                        Form a = test::random_form(Va);
                        Form b = test::random_form(Vb);
                        random_boundary_values(a, g);
                        random_boundary_values(b, g);
                        const Form da = derivative(a, g);
                        const Form db = derivative(b, g);
                        const auto w = Wedge::create(Va, Vb, s);
                        const Form lhs = (*ExteriorDerivative::create(w->range()))((*w)(a, b));
                        Form rhs = (*Wedge::create(da.space_ptr(), Vb, s))(da, b);
                        rhs.axpy(k % 2 ? -1 : 1, (*Wedge::create(Va, db.space_ptr(), s))(a, db));
                        EXPECT_LT(test::diff_max(lhs, rhs), 1e-12) << label(n, k, l, m, g, sym);
                    }
            }
}


TEST(AdjointCup, PlainIsAssociativeWithTheCup)
{
    // (a cup b) ^ c~ = a ^ (b ^ c~) for the plain variant on periodic grids.
    const auto s = AdjointCup::create(CupProduct::Variant::Plain);
    const auto cup = CupProduct::create(CupProduct::Variant::Plain);
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = make_grid(n, Grid::Periodic, m);
            for (int k = 0; k <= n; ++k)
                for (int l = 0; k + l <= n; ++l)
                    for (int p = 0; k + l + p <= n; ++p) {
                        const auto Va = M->space(k, Orientation::Straight);
                        const auto Vb = M->space(l, Orientation::Straight);
                        const auto Vc = M->space(p, Orientation::Twisted);
                        const Form a = test::random_form(Va), b = test::random_form(Vb), c = test::random_form(Vc);
                        const auto wab = Wedge::create(Va, Vb, cup);
                        const auto wbc = Wedge::create(Vb, Vc, s);
                        const Form lhs = (*Wedge::create(wab->range(), Vc, s))((*wab)(a, b), c);
                        const Form rhs = (*Wedge::create(Va, wbc->range(), s))(a, (*wbc)(b, c));
                        EXPECT_LT(test::diff_max(lhs, rhs), 1e-12) << n << "D " << k << l << p << " "
                                                                   << test::mapping_name(m);
                    }
        }
}

TEST(AdjointCup, ConvergesToContinuousWedge)
{
    // Every degree pair in 2D, against the de Rham map of the continuous
    // product, in the max norm on periodic and bounded grids (with the
    // arguments' natural boundary data from the same functions).
    const test::TrigForm t0{2, 0, {1, 2, 1}}, t1{2, 1, {2, 1, 1}}, t2{2, 2, {1, 1, 1}};
    const test::TrigForm s0{2, 0, {2, 1, 1}}, s1{2, 1, {1, 2, 1}}, s2{2, 2, {2, 2, 1}};
    const test::TrigForm* tf[] = {&t0, &t1, &t2};
    const test::TrigForm* sf[] = {&s0, &s1, &s2};
    auto product = [&](int k, int l) {
        return [&, k, l](std::span<const Real> x, std::span<Scalar> o) {
            const auto& A = *tf[k];
            const auto& B = *sf[l];
            if (k == 1 && l == 1)
                o[0] = A.f(0, x) * B.f(1, x) - A.f(1, x) * B.f(0, x);
            else if (k == 0)
                for (int I = 0; I < (l == 1 ? 2 : 1); ++I) o[I] = A.f(0, x) * B.f(I, x);
            else
                for (int I = 0; I < (k == 1 ? 2 : 1); ++I) o[I] = A.f(I, x) * B.f(0, x);
        };
    };
    auto error = [&](PetscInt N, const GridMapping& m, Grid g, bool sym, int k, int l) {
        const auto M = make_grid(2, g, m, N);
        const auto Vb = M->space(k, Orientation::Straight);
        const auto Vc = M->space(l, Orientation::Twisted);
        Form b = test::from_components(Vb, tf[k]->value(), {6});
        Form c = test::from_components(Vc, sf[l]->value(), {6});
        for (Form* f : {&b, &c})
            if (has_boundary(f->space_ptr(), g))
                f->set_boundary_values(BoundaryRegion::all(), f == &b ? tf[k]->value() : sf[l]->value(),
                                       test::components_kind(f->space()), {6});
        const auto w = Wedge::create(Vb, Vc, AdjointCup::create(variant_of(sym)));
        const Form got = (*w)(b, c);
        const Form want = test::from_components(w->range(), product(k, l), {6});
        return test::diff_max(got, want) / want.norm_max();
    };
    for (const auto& m : mappings)
        for (Grid g : grids(2))
            for (bool sym : {true, false})
                for (int k = 0; k <= 2; ++k)
                    for (int l = 0; k + l <= 2; ++l) {
                        if (!sym && g != Grid::Periodic) continue; // plain needs periodic axes
                        const Real e1 = error(16, m, g, sym, k, l), e2 = error(32, m, g, sym, k, l);
                        const Real rate = std::log2(e1 / e2);
                        PetscPrintf(PETSC_COMM_WORLD, "  adjoint cup 2D %d^%d~ %-18s %-8s %-11s error %.3e -> %.3e  rate %.2f\n",
                                    k, l, test::mapping_name(m), grid_name(g), sym ? "symmetrized" : "plain", e1, e2,
                                    rate);
                        // Symmetrized: second order on periodic grids, at least
                        // first order next to walls with straight_on_primal.
                        // Plain: first order on periodic grids. The wall rows of
                        // twisted_on_primal are not consistent in general (exact
                        // Frobenius fixes them): printed only.
                        if (g == Grid::Periodic)
                            EXPECT_GT(rate, sym ? 1.8 : 0.75) << k << l << test::mapping_name(m);
                        else if (sym && m == GridMapping::straight_on_primal())
                            EXPECT_GT(rate, 0.9) << k << l << grid_name(g);
                    }
}

TEST(AdjointCup, FixedArgumentsAgreeWithApply)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                for (int k = 0; k <= n; ++k)
                    for (int l = 0; k + l <= n; ++l)
                        for (bool twisted_first : {false, true}) {
                            auto Va = M->space(k, Orientation::Straight);
                            auto Vb = M->space(l, Orientation::Twisted);
                            if (twisted_first) std::swap(Va, Vb);
                            const auto w = Wedge::create(Va, Vb, AdjointCup::create());
                            const Form a = test::random_form(Va);
                            const Form b = test::random_form(Vb);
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

TEST(AdjointCup, BoundaryValuesPolicy)
{
    // straight_on_primal: the result is dual-hosted; Trace gives it boundary
    // data from those of c~, None leaves the result's boundary data alone.
    const auto M = make_grid(2, Grid::Box, GridMapping::straight_on_primal());
    const auto Vb = M->space(1, Orientation::Straight);
    const auto Vc = M->space(0, Orientation::Twisted);
    const Form b = test::random_form(Vb);
    Form c = test::random_form(Vc);
    const auto trace = Wedge::create(Vb, Vc, AdjointCup::create());
    const auto none = Wedge::create(Vb, Vc, AdjointCup::create(CupProduct::Variant::Symmetrized, BoundaryValues::None));
    EXPECT_EQ(trace->scheme().boundary_values(), BoundaryValues::Trace);
    EXPECT_EQ(none->scheme().boundary_values(), BoundaryValues::None);
    EXPECT_FALSE((*trace)(b, c).has_boundary_values()); // c~ has no boundary data
    random_boundary_values(c, Grid::Box);
    const Form t = (*trace)(b, c);
    const Form u = (*none)(b, c);
    EXPECT_TRUE(t.has_boundary_values());
    EXPECT_GT(t.boundary_values().norm_max(), 0.1);
    EXPECT_FALSE(u.has_boundary_values());
    EXPECT_LT(test::diff_max(t, u), 1e-14);
    // The cup on the dual complex.
    const auto Md = make_grid(2, Grid::Box, GridMapping::twisted_on_primal());
    const auto V0 = Md->space(0, Orientation::Straight);
    Form a = test::random_form(V0);
    random_boundary_values(a, Grid::Box);
    EXPECT_TRUE((*Wedge::create(V0, V0, CupProduct::create()))(a, a).has_boundary_values());
    EXPECT_FALSE(
        (*Wedge::create(V0, V0, CupProduct::create(CupProduct::Variant::Plain, BoundaryValues::None)))(a, a)
            .has_boundary_values());
}

TEST(AdjointCup, Validation)
{
    const auto M = test::make_manifold(2, 4, true);
    const auto s = AdjointCup::create();
    EXPECT_EQ(s->name(), "adjoint-cup");
    EXPECT_EQ(AdjointCup::create(CupProduct::Variant::Plain)->name(), "adjoint-cup-plain");
    EXPECT_TRUE(s->exact_leibniz());
    EXPECT_TRUE(s->exact_frobenius());
    EXPECT_TRUE(s->is_metric_free());
    EXPECT_FALSE(CupProduct::create()->exact_frobenius());
    EXPECT_THROW((void)Wedge::create(M->space(1, Orientation::Straight), M->space(1, Orientation::Straight), s),
                 TypeError);
    EXPECT_THROW((void)Wedge::create(M->space(1, Orientation::Twisted), M->space(1, Orientation::Twisted), s),
                 TypeError);
    // The plain variant needs periodic axes, with either mapping.
    for (const auto& m : mappings) {
        const auto B = make_grid(2, Grid::Channel, m);
        EXPECT_THROW((void)Wedge::create(B->space(1, Orientation::Straight), B->space(0, Orientation::Twisted),
                                         AdjointCup::create(CupProduct::Variant::Plain)),
                     TypeError);
        EXPECT_NO_THROW((void)Wedge::create(B->space(1, Orientation::Straight), B->space(0, Orientation::Twisted), s));
    }
    EXPECT_THROW((void)Wedge::create(M->space(2, Orientation::Straight), M->space(1, Orientation::Twisted), s),
                 TypeError);
    // Twisted x twisted has no scheme yet.
    EXPECT_THROW((void)Wedge::create(M->space(1, Orientation::Twisted), M->space(1, Orientation::Twisted),
                                     CupProduct::create()),
                 TypeError);
}


TEST(CupProduct, LeibnizRuleIsExactAtBoxEdgesOnEveryLayout)
{
    // Where walls meet, the boundary data on extended cells outside the
    // domain along two or three axes are filled from the faces with the
    // measure-weighted split of merged boundary cells; the uneven pieces of
    // the dual-uniform and shifted layouts check the weights.
    for (int n = 2; n <= 3; ++n)
        for (auto layout : test::bounded_layouts) {
            const auto m = GridMapping::twisted_on_primal();
            const PetscInt N = test::is_shifted(layout) ? stag::shifted_layout_min_cells : 4;
            const auto M = test::make_box_manifold(n, {N, N, N}, {1, 1.5, 2}, {false, false, false}, m, 1,
                                                   {layout, layout, layout});
            const auto s = CupProduct::create(CupProduct::Variant::Symmetrized);
            for (int k = 0; k <= n; ++k)
                for (int l = 0; k + l + 1 <= n; ++l) {
                    const auto Va = M->space(k, Orientation::Straight);
                    const auto Vb = M->space(l, Orientation::Straight);
                    Form a = test::random_form(Va);
                    Form b = test::random_form(Vb);
                    random_boundary_values(a, Grid::Box);
                    random_boundary_values(b, Grid::Box);
                    const Form da = derivative(a, Grid::Box);
                    const Form db = derivative(b, Grid::Box);
                    const auto w = Wedge::create(Va, Vb, s);
                    const Form lhs = (*ExteriorDerivative::create(w->range()))((*w)(a, b));
                    Form rhs = (*Wedge::create(da.space_ptr(), Vb, s))(da, b);
                    rhs.axpy(k % 2 ? -1 : 1, (*Wedge::create(Va, db.space_ptr(), s))(a, db));
                    EXPECT_LT(test::diff_max(lhs, rhs), 1e-12)
                        << n << "D k=" << k << " l=" << l << " " << test::layout_label(layout);
                }
        }
}
