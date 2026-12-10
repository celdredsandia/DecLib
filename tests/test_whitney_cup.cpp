// Products of two twisted forms from Whitney triple forms (WhitneyCup).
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

// The 0-form with every value 1.
Form ones(const SpacePtr& V)
{
    Form f = V->zeros();
    VecSet(f.global_vec(), 1.0);
    return f;
}

Real pair(const SpacePtr& V, const Form& x, const Form& y) { return (*TopologicalPairing::create(V))(x, y); }

std::string label(int n, int k, int l, const GridMapping& m, Grid g)
{
    return std::to_string(n) + "D k=" + std::to_string(k) + " l=" + std::to_string(l) + " " + test::mapping_name(m) +
           " " + grid_name(g);
}

} // namespace

TEST(WhitneyCup, LeibnizRuleIsExact)
{
    // d(a~ ^ b~) = da~ ^ b~ + (-1)^k a~ ^ db~ on every cell, with random
    // boundary data on both arguments where they have them.
    const auto s = WhitneyCup::create();
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (Grid g : grids(n)) {
                const auto M = make_grid(n, g, m);
                for (int k = 0; k <= n; ++k)
                    for (int l = 0; k + l + 1 <= n; ++l) {
                        const auto Va = M->space(k, Orientation::Twisted);
                        const auto Vb = M->space(l, Orientation::Twisted);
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
                        EXPECT_LT(test::diff_max(lhs, rhs), 1e-12) << label(n, k, l, m, g);
                    }
            }
}

TEST(WhitneyCup, LeibnizRuleIsExactOnEveryBoundedLayout)
{
    // The product reads no geometry, so the uneven cells of the dual-uniform
    // and shifted layouts change nothing; with twisted_on_primal the trace
    // values meet the corner values at box edges.
    const auto s = WhitneyCup::create();
    for (int n = 2; n <= 3; ++n)
        for (const auto& m : mappings)
            for (auto layout : test::bounded_layouts) {
                const PetscInt N = test::is_shifted(layout) ? stag::shifted_layout_min_cells : 4;
                const auto M = test::make_box_manifold(n, {N, N, N}, {1, 1.5, 2}, {false, false, false}, m, 1,
                                                       {layout, layout, layout});
                for (int k = 0; k <= n; ++k)
                    for (int l = 0; k + l + 1 <= n; ++l) {
                        const auto Va = M->space(k, Orientation::Twisted);
                        const auto Vb = M->space(l, Orientation::Twisted);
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
                            << n << "D k=" << k << " l=" << l << " " << test::mapping_name(m) << " "
                            << test::layout_label(layout);
                    }
            }
}

TEST(WhitneyCup, IsGradedCommutative)
{
    // a~ ^ b~ = (-1)^{kl} b~ ^ a~, boundary data included.
    const auto s = WhitneyCup::create();
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (Grid g : grids(n)) {
                const auto M = make_grid(n, g, m);
                for (int k = 0; k <= n; ++k)
                    for (int l = 0; k + l <= n; ++l) {
                        const auto Va = M->space(k, Orientation::Twisted);
                        const auto Vb = M->space(l, Orientation::Twisted);
                        Form a = test::random_form(Va);
                        Form b = test::random_form(Vb);
                        random_boundary_values(a, g);
                        random_boundary_values(b, g);
                        const Form ab = (*Wedge::create(Va, Vb, s))(a, b);
                        Form ba = (*Wedge::create(Vb, Va, s))(b, a);
                        const Scalar sign = (k * l) % 2 ? -1 : 1;
                        EXPECT_EQ(ab.has_boundary_values(), ba.has_boundary_values());
                        if (ab.has_boundary_values()) {
                            Form gb = ba.boundary_values();
                            gb.axpy(-sign, ab.boundary_values());
                            EXPECT_LT(gb.norm_max(), 1e-12) << label(n, k, l, m, g) << " boundary values";
                        }
                        ba.scale(sign);
                        EXPECT_LT(test::diff_max(ab, ba), 1e-12) << label(n, k, l, m, g);
                    }
            }
}

TEST(WhitneyCup, FrobeniusIdentityHolds)
{
    // <a~ ^ b~, c~> = <a~, b~ ^ c~>: both are the Whitney triple integral.
    // With straight_on_primal boundary data enter the integral and the
    // pairings leave them out, so the identity holds when only the middle
    // argument has them.
    const auto s = WhitneyCup::create();
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (Grid g : grids(n)) {
                const auto M = make_grid(n, g, m);
                for (int k = 0; k <= n; ++k)
                    for (int l = 0; k + l <= n; ++l) {
                        const int p = n - k - l;
                        const auto Va = M->space(k, Orientation::Twisted);
                        const auto Vb = M->space(l, Orientation::Twisted);
                        const auto Vc = M->space(p, Orientation::Twisted);
                        const Form a = test::random_form(Va);
                        Form b = test::random_form(Vb);
                        const Form c = test::random_form(Vc);
                        random_boundary_values(b, g);
                        const auto wab = Wedge::create(Va, Vb, s);
                        const auto wbc = Wedge::create(Vb, Vc, s);
                        const Real lhs = pair(wab->range(), (*wab)(a, b), c);
                        const Real rhs = pair(Va, a, (*wbc)(b, c));
                        EXPECT_NEAR(lhs, rhs, 1e-12 * (1 + std::abs(lhs))) << label(n, k, l, m, g);
                    }
            }
}

TEST(WhitneyCup, UnitTimesTwistedFormIsACochainMap)
{
    // x~ -> 1~ ^ x~ maps twisted k-forms to straight k-forms and commutes
    // with d; in 2D it gives the TRiSK R (a quarter of each cell to each of
    // its vertices) and the four-point C-grid average on 1-forms.
    const auto s = WhitneyCup::create();
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (Grid g : grids(n)) {
                const auto M = make_grid(n, g, m);
                const auto V0 = M->space(0, Orientation::Twisted);
                Form one = ones(V0);
                if (has_boundary(V0, g)) // the de Rham map of 1 on the extended cells
                    one.set_boundary_values(BoundaryRegion::all(),
                                            [](std::span<const Real>, std::span<Scalar> o) { o[0] = 1; });
                for (int k = 0; k < n; ++k) {
                    const auto Vx = M->space(k, Orientation::Twisted);
                    Form x = test::random_form(Vx);
                    random_boundary_values(x, g);
                    const Form dx = derivative(x, g);
                    const auto w = Wedge::create(V0, Vx, s);
                    const Form lhs = (*ExteriorDerivative::create(w->range()))((*w)(one, x));
                    const Form rhs = (*Wedge::create(V0, dx.space_ptr(), s))(one, dx);
                    EXPECT_LT(test::diff_max(lhs, rhs), 1e-12) << label(n, k, 0, m, g);
                }
            }
    for (const auto& m : mappings) {
        const auto M = make_grid(2, Grid::Periodic, m, 6);
        const auto V0 = M->space(0, Orientation::Twisted);
        const Form one = ones(V0);
        for (int k : {1, 2}) {
            const auto Vx = M->space(k, Orientation::Twisted);
            // One twisted cell (k = 2) or edge (k = 1) with value 1.
            Form x = Vx->zeros();
            {
                Vec v = x.global_vec();
                PetscInt lo, hi;
                VecGetOwnershipRange(v, &lo, &hi);
                if (lo == 0) VecSetValue(v, 0, 1.0, INSERT_VALUES);
                VecAssemblyBegin(v);
                VecAssemblyEnd(v);
            }
            const Form r = (*Wedge::create(V0, Vx, s))(one, x);
            Vec v = r.global_vec();
            PetscInt nnz = 0, nnz_all = 0;
            PetscReal amax = 0, amin = 1;
            const PetscScalar* a;
            PetscInt nl;
            VecGetLocalSize(v, &nl);
            VecGetArrayRead(v, &a);
            for (PetscInt i = 0; i < nl; ++i)
                if (std::abs(a[i]) > 1e-14) {
                    ++nnz;
                    amax = std::max(amax, std::abs(a[i]));
                    amin = std::min(amin, std::abs(a[i]));
                }
            VecRestoreArrayRead(v, &a);
            MPI_Allreduce(&nnz, &nnz_all, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD);
            PetscReal mx = amax, mn = amin;
            MPI_Allreduce(&amax, &mx, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
            MPI_Allreduce(&amin, &mn, 1, MPIU_REAL, MPI_MIN, PETSC_COMM_WORLD);
            EXPECT_EQ(nnz_all, 4) << "k=" << k << " " << test::mapping_name(m);
            EXPECT_NEAR(mx, 0.25, 1e-14) << "k=" << k << " " << test::mapping_name(m);
            EXPECT_NEAR(mn, 0.25, 1e-14) << "k=" << k << " " << test::mapping_name(m);
            // The value is shared out: R sums to 1 (k = 2), the C-grid
            // average of one edge has zero sum of signed values per axis.
            Scalar total = 0;
            VecSum(v, &total);
            if (k == 2) EXPECT_NEAR(total, 1.0, 1e-14) << test::mapping_name(m);
        }
    }
}

TEST(WhitneyCup, ConvergesToContinuousWedge)
{
    // Every degree pair in 2D, against the de Rham map of the continuous
    // product, in the max norm relative to its largest value, on periodic
    // and bounded grids (natural boundary data from the same functions).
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
    auto error = [&](PetscInt N, const GridMapping& m, Grid g, int k, int l) {
        const auto M = make_grid(2, g, m, N);
        const auto Va = M->space(k, Orientation::Twisted);
        const auto Vb = M->space(l, Orientation::Twisted);
        Form a = test::from_components(Va, tf[k]->value(), {6});
        Form b = test::from_components(Vb, sf[l]->value(), {6});
        for (Form* f : {&a, &b})
            if (has_boundary(f->space_ptr(), g))
                f->set_boundary_values(BoundaryRegion::all(), f == &a ? tf[k]->value() : sf[l]->value(),
                                       test::components_kind(f->space()), {6});
        const auto w = Wedge::create(Va, Vb, WhitneyCup::create());
        const Form got = (*w)(a, b);
        const Form want = test::from_components(w->range(), product(k, l), {6});
        return test::diff_max(got, want) / want.norm_max();
    };
    for (const auto& m : mappings)
        for (Grid g : grids(2))
            for (int k = 0; k <= 2; ++k)
                for (int l = 0; k + l <= 2; ++l) {
                    const Real e1 = error(16, m, g, k, l), e2 = error(32, m, g, k, l);
                    const Real rate = std::log2(e1 / e2);
                    PetscPrintf(PETSC_COMM_WORLD, "  whitney cup 2D %d~^%d~ %-18s %-8s error %.3e -> %.3e  rate %.2f\n",
                                k, l, test::mapping_name(m), grid_name(g), e1, e2, rate);
                    // Second order on periodic grids and with twisted_on_primal.
                    // With straight_on_primal the rows next to walls weigh the
                    // half dual cells there as whole cells (the hat of the first
                    // dual vertex covers three quarters of its primal cell), so
                    // they are not consistent: printed only.
                    if (g == Grid::Periodic || m == GridMapping::twisted_on_primal())
                        EXPECT_GT(rate, 1.8) << k << l << test::mapping_name(m) << grid_name(g);
                }
}

TEST(WhitneyCup, FixedArgumentsAgreeWithApply)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                for (int k = 0; k <= n; ++k)
                    for (int l = 0; k + l <= n; ++l) {
                        const auto Va = M->space(k, Orientation::Twisted);
                        const auto Vb = M->space(l, Orientation::Twisted);
                        const auto w = Wedge::create(Va, Vb, WhitneyCup::create());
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

TEST(WhitneyCup, BoundaryValuesPolicy)
{
    // twisted_on_primal: the result is dual-hosted; Trace gives it boundary
    // data from the arguments' values on the faces, None leaves them alone.
    const auto M = make_grid(2, Grid::Box, GridMapping::twisted_on_primal());
    const auto V0 = M->space(0, Orientation::Twisted);
    const auto V1 = M->space(1, Orientation::Twisted);
    const Form a = test::random_form(V0);
    const Form b = test::random_form(V1);
    const auto trace = Wedge::create(V0, V1, WhitneyCup::create());
    const auto none = Wedge::create(V0, V1, WhitneyCup::create(BoundaryValues::None));
    EXPECT_EQ(trace->scheme().boundary_values(), BoundaryValues::Trace);
    EXPECT_EQ(none->scheme().boundary_values(), BoundaryValues::None);
    const Form t = (*trace)(a, b);
    const Form u = (*none)(a, b);
    EXPECT_TRUE(t.has_boundary_values());
    EXPECT_GT(t.boundary_values().norm_max(), 0.01);
    EXPECT_FALSE(u.has_boundary_values());
    EXPECT_LT(test::diff_max(t, u), 1e-14);
    // straight_on_primal: the result is primal-hosted and has no boundary data.
    const auto Mp = make_grid(2, Grid::Box, GridMapping::straight_on_primal());
    const auto W0 = Mp->space(0, Orientation::Twisted);
    EXPECT_FALSE((*Wedge::create(W0, W0, WhitneyCup::create()))(test::random_form(W0), test::random_form(W0))
                     .has_boundary_values());
}

TEST(WhitneyCup, Validation)
{
    const auto M = test::make_manifold(2, 4, true);
    const auto s = WhitneyCup::create();
    EXPECT_EQ(s->name(), "whitney-cup");
    EXPECT_TRUE(s->exact_leibniz());
    EXPECT_TRUE(s->exact_graded_commutativity());
    EXPECT_TRUE(s->exact_frobenius());
    EXPECT_TRUE(s->is_metric_free());
    const auto w = Wedge::create(M->space(1, Orientation::Twisted), M->space(1, Orientation::Twisted), s);
    EXPECT_EQ(w->range()->type(), FormType(2, Orientation::Straight));
    EXPECT_THROW((void)Wedge::create(M->space(1, Orientation::Straight), M->space(1, Orientation::Twisted), s),
                 TypeError);
    EXPECT_THROW((void)Wedge::create(M->space(1, Orientation::Straight), M->space(0, Orientation::Straight), s),
                 TypeError);
    EXPECT_THROW((void)Wedge::create(M->space(2, Orientation::Twisted), M->space(1, Orientation::Twisted), s),
                 TypeError);
}
