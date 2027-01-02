#include "common.hpp"
#include "declib/stag/detail/layout.hpp"
#include "stag/hodge_closure_tables.hpp"
#include "stag/hodge_sbp_tables.hpp"

using namespace declib;

TEST(HodgeStar, StarStarIsSign)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k <= n; ++k) {
                        const auto M = test::make_manifold(n, 4, periodic, m, 1.7);
                        const auto s1 = HodgeStar::create(M->space(k, o));
                        const auto s2 = HodgeStar::create(s1->range());
                        EXPECT_TRUE(s2->range()->same_type_as(*s1->domain()));
                        const Form x = test::random_form(s1->domain());
                        Form y = (*s2)((*s1)(x));
                        y.axpy(((k * (n - k)) % 2) ? 1 : -1, x);
                        EXPECT_LT(y.norm_max(), 1e-13) << "n=" << n << " k=" << k;
                    }
}

// <a, *a> > 0: the pairing signs and the star signs agree.
TEST(HodgeStar, MassIsPositive)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (auto o : {Orientation::Straight, Orientation::Twisted})
                for (int k = 0; k <= n; ++k) {
                    const auto M = test::make_manifold(n, 4, false, m);
                    const auto s = HodgeStar::create(M->space(k, o));
                    const auto P = TopologicalPairing::create(s->domain());
                    for (int trial = 0; trial < 3; ++trial) {
                        const Form x = test::random_form(s->domain());
                        EXPECT_GT((*P)(x, (*s)(x)), 0) << "n=" << n << " k=" << k;
                    }
                }
}

TEST(HodgeStar, ApplyAssembleAgreeAndDiagonal)
{
    const auto M = test::make_manifold(3, 4, false);
    for (int k = 0; k <= 3; ++k) {
        const auto s = HodgeStar::create(M->space(k, Orientation::Straight));
        EXPECT_TRUE(s->is_diagonal());
        const Form x = test::random_form(s->domain());
        Form y = s->range()->zeros();
        Mat A = s->assemble();
        MatMult(A, x.global_vec(), y.global_vec());
        EXPECT_LT(test::diff_max(y, (*s)(x)), 1e-13);
        MatDestroy(&A);
        const OpPtr inv = inverse(s);
        EXPECT_LT(test::diff_max((*inv)((*s)(x)), x), 1e-13);
    }
}

TEST(HodgeStar, UniformValues)
{
    // 2D, h = 0.5: the star of a primal 0-form multiplies by the dual cell area,
    // h^2 inside, h^2/2 on edges, h^2/4 at corners.
    const auto M = test::make_manifold(2, 2, false);
    const auto s = HodgeStar::create(M->space(0, Orientation::Straight));
    Form x = s->domain()->zeros();
    x.fill(1);
    const Form y = (*s)(x);
    Scalar total;
    VecSum(y.global_vec(), &total);
    EXPECT_NEAR(total, 1.0, 1e-14); // the dual cells tile the domain
    EXPECT_NEAR(y.norm_max(), 0.25, 1e-14);
}

TEST(HodgeStar, UnsupportedSchemes)
{
    const auto M = test::make_manifold(2, 4, true);
    EXPECT_THROW((void)HodgeStar::create(M->space(1, Orientation::Straight), HodgeOptions::high_order(3)), TypeError);
    // The boundary star has the same orders.
    EXPECT_THROW((void)BoundaryHodgeStar::create(M->space(1, Orientation::Straight), HodgeOptions::high_order(3)),
                 TypeError);
    EXPECT_NO_THROW((void)BoundaryHodgeStar::create(M->space(1, Orientation::Straight), HodgeOptions::high_order(4)));
}

// ------------------------------------------------------------ high-order stars

namespace {

const std::array<PetscInt, 3> ho_cells{8, 6, 6}; // at least 2 cells per rank on 4 ranks (stencil width 2)
const std::array<Real, 3> ho_lengths{1.3, 0.8, 1.1};
constexpr std::array<bool, 3> all_periodic{true, true, true};

// The grids of the high-order tests: periodic, bounded with each layout,
// and a mix.
using test::AxisLayout;
constexpr AxisLayout UP = AxisLayout::UniformPrimal, UD = AxisLayout::UniformDual, SD = AxisLayout::ShiftedDual,
                     SB = AxisLayout::ShiftedBoth;
struct HoGrid {
    const char* name;
    std::array<bool, 3> periodic;
    std::array<AxisLayout, 3> layout;
};
const HoGrid ho_grids[] = {
    {"periodic", {true, true, true}, {UP, UP, UP}},
    {"bounded primal-uniform", {false, false, false}, {UP, UP, UP}},
    {"bounded dual-uniform", {false, false, false}, {UD, UD, UD}},
    {"bounded shifted-dual", {false, false, false}, {SD, SD, SD}},
    {"bounded shifted-both", {false, false, false}, {SB, SB, SB}},
    {"mixed", {false, true, false}, {UD, UP, SD}},
};

// True if some bounded axis of the first n has a shifted layout.
bool has_shifted(const HoGrid& g, int n)
{
    for (int a = 0; a < n; ++a)
        if (!g.periodic[a] && test::is_shifted(g.layout[a])) return true;
    return false;
}

// Shifted axes need 12 cells for the order-6 wall closures.
std::shared_ptr<const DiscreteManifold> ho_manifold(int n, const GridMapping& m, int stencil_width = 2,
                                                    const HoGrid& g = ho_grids[0])
{
    std::array<PetscInt, 3> cells = ho_cells;
    for (int a = 0; a < 3; ++a)
        if (!g.periodic[a] && test::is_shifted(g.layout[a])) cells[a] = 12;
    return test::make_box_manifold(n, cells, ho_lengths, g.periodic, m, stencil_width, g.layout);
}

const char* variant_name(HighOrderVariant v) { return v == HighOrderVariant::Pam ? "pam" : "full"; }

// The options with every pair's sparse direction reversed.
HodgeOptions flipped(HodgeOptions o, int n)
{
    for (int ks = 0; ks <= n; ++ks) o.sparse_from[static_cast<std::size_t>(ks)] = opposite(o.sparse_source(ks, n));
    return o;
}

std::string ho_label(int n, const GridMapping& m, Orientation o, int k, const HodgeOptions& h, bool flip)
{
    return "n=" + std::to_string(n) + " " + test::mapping_name(m) +
           (o == Orientation::Straight ? " straight" : " twisted") + " k=" + std::to_string(k) + " order " +
           std::to_string(h.order) + " " + variant_name(h.variant) + (flip ? " flipped" : "");
}

} // namespace

// star star = (-1)^{k(n-k)} for both choices of the sparse direction of each pair.
TEST(HighOrderHodgeStar, StarStarIsSign)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (const auto& g : ho_grids) {
                const auto M = ho_manifold(n, m, 2, g);
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int order : {4, 6})
                        for (auto v : {HighOrderVariant::Pam, HighOrderVariant::Full})
                            for (bool flip : {false, true})
                                for (int k = 0; k <= n; ++k) {
                                    HodgeOptions h = HodgeOptions::high_order(order, v);
                                    if (flip) h = flipped(h, n);
                                    const auto s1 = HodgeStar::create(M->space(k, o), h);
                                    const auto s2 = HodgeStar::create(s1->range(), h);
                                    EXPECT_NE(s1->is_sparse(), s2->is_sparse())
                                        << g.name << " " << ho_label(n, m, o, k, h, flip);
                                    EXPECT_FALSE(s1->is_diagonal());
                                    const Form x = test::random_form(s1->domain());
                                    Form y = (*s2)((*s1)(x));
                                    y.axpy(((k * (n - k)) % 2) ? 1 : -1, x);
                                    EXPECT_LT(y.norm_max(), 1e-9) << g.name << " " << ho_label(n, m, o, k, h, flip);
                                }
            }
}

// <a, *b> = <b, *a> and <a, *a> > 0 in both directions: the stencil is
// symmetric positive definite up to the pairing signs, and so its inverse.
TEST(HighOrderHodgeStar, MassIsSymmetricPositive)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (const auto& g : ho_grids) {
                const auto M = ho_manifold(n, m, 2, g);
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int order : {4, 6})
                        for (auto v : {HighOrderVariant::Pam, HighOrderVariant::Full})
                            for (int k = 0; k <= n; ++k) {
                                const HodgeOptions h = HodgeOptions::high_order(order, v);
                                const auto s = HodgeStar::create(M->space(k, o), h);
                                const auto P = TopologicalPairing::create(s->domain());
                                const Form a = test::random_form(s->domain());
                                const Form b = test::random_form(s->domain());
                                const Scalar ab = (*P)(a, (*s)(b));
                                const Scalar ba = (*P)(b, (*s)(a));
                                EXPECT_NEAR(ab, ba, 1e-9 * (std::abs(ab) + std::abs(ba) + 1))
                                    << g.name << " " << ho_label(n, m, o, k, h, false);
                                EXPECT_GT((*P)(a, (*s)(a)), 0) << g.name << " " << ho_label(n, m, o, k, h, false);
                            }
            }
}

// The codifferential built from the same options is the exact adjoint of d
// in the inner products of those stars, whichever direction is sparse.
TEST(HighOrderHodgeStar, CodifferentialIsAdjointOfD)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (const auto& g : ho_grids) {
                const auto M = ho_manifold(n, m, 2, g);
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (bool flip : {false, true})
                        for (int k = 0; k < n; ++k) {
                            HodgeOptions h = HodgeOptions::high_order(4, HighOrderVariant::Full);
                            if (flip) h = flipped(h, n);
                            const auto V = M->space(k, o);
                            const auto W = M->space(k + 1, o);
                            const auto d = ExteriorDerivative::create(V);
                            const auto delta = codifferential(W, h);
                            const Form a = test::random_form(V);
                            const Form b = test::random_form(W);
                            const Scalar lhs = (*InnerProduct::create(W, h))((*d)(a), b);
                            const Scalar rhs = (*InnerProduct::create(V, h))(a, (*delta)(b));
                            EXPECT_NEAR(lhs, rhs, 1e-8 * (std::abs(lhs) + 1))
                                << g.name << " " << ho_label(n, m, o, k, h, flip);
                        }
            }
}

// The sparse direction assembles to the matrix it applies, with its
// transpose; the inverse direction applies a transpose that agrees with
// its action and refuses to assemble.
TEST(HighOrderHodgeStar, AssembleAndTranspose)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : ho_grids) {
            const auto M = ho_manifold(n, GridMapping::straight_on_primal(), 2, g);
            for (int order : {4, 6})
                for (int k = 0; k <= n; ++k) {
                    const HodgeOptions h = HodgeOptions::high_order(order, HighOrderVariant::Full);
                    const auto s = HodgeStar::create(M->space(k, Orientation::Straight), h);
                    const auto r = HodgeStar::create(s->range(), h);
                    const auto& sparse = s->is_sparse() ? s : r;
                    const auto& dense = s->is_sparse() ? r : s;
                    const Form x = test::random_form(sparse->domain());
                    const Form y = test::random_form(sparse->range());
                    Mat A = sparse->assemble();
                    Form Ax = sparse->range()->zeros();
                    MatMult(A, x.global_vec(), Ax.global_vec());
                    // Relative to the values, which grow with the cell count (12 on shifted axes).
                    const Form Sx = (*sparse)(x);
                    EXPECT_LT(test::diff_max(Ax, Sx), 1e-12 * (1 + Sx.norm_max()))
                        << g.name << " n=" << n << " k=" << k;
                    Form ATy = sparse->domain()->zeros();
                    MatMultTranspose(A, y.global_vec(), ATy.global_vec());
                    Form t = sparse->domain()->zeros();
                    sparse->apply_transpose(y, t);
                    EXPECT_LT(test::diff_max(ATy, t), 1e-12 * (1 + t.norm_max())) << g.name << " n=" << n << " k=" << k;
                    MatDestroy(&A);
                    EXPECT_THROW((void)dense->assemble(), TypeError);
                    const Form u = test::random_form(dense->domain());
                    const Form w = test::random_form(dense->range());
                    Form tw = dense->domain()->zeros();
                    dense->apply_transpose(w, tw);
                    const Real lhs = test::dot(w, (*dense)(u));
                    const Real rhs = test::dot(tw, u);
                    EXPECT_NEAR(lhs, rhs, 1e-8 * (std::abs(lhs) + 1)) << g.name << " n=" << n << " k=" << k;
                }
        }
}

// The stencils of PAM: H1 (primal edges to dual edges in 2D) has exactly
// PAM's entries; H2 (primal faces to dual vertices) is the tensor product,
// PAM's additive H2 plus the cross term dx^2 dy^2 / 576.
TEST(HighOrderHodgeStar, PamStencils)
{
    const PetscInt N = 6;
    const Real Lx = 1.2, Ly = 0.9;
    const auto M = test::make_box_manifold(2, {N, N, 1}, {Lx, Ly, 1}, all_periodic);
    const Real hx = Lx / N, hy = Ly / N;
    const HodgeOptions h = HodgeOptions::high_order(4);
    {
        // H1: an x-edge's dual edge reads the primal x-edges at offsets -1, 0, 1 along x.
        const auto s = HodgeStar::create(M->space(1, Orientation::Straight), h);
        ASSERT_TRUE(s->is_sparse());
        Form x = s->domain()->zeros();
        x.fill(1);
        const Form y = (*s)(x);
        // On a constant, the deconvolution weights sum to 1: the diagonal ratio.
        const auto sd = HodgeStar::create(M->space(1, Orientation::Straight));
        EXPECT_LT(test::diff_max(y, (*sd)(x)), 1e-13);
        Mat A = s->assemble();
        PetscInt ncols;
        const PetscInt* cols;
        const PetscScalar* vals;
        PetscInt rstart;
        MatGetOwnershipRange(A, &rstart, nullptr);
        MatGetRow(A, rstart, &ncols, &cols, &vals);
        std::vector<Real> mags;
        for (PetscInt c = 0; c < ncols; ++c)
            if (vals[c] != 0) mags.push_back(std::abs(vals[c]));
        std::sort(mags.begin(), mags.end());
        MatRestoreRow(A, rstart, &ncols, &cols, &vals);
        MatDestroy(&A);
        ASSERT_EQ(mags.size(), 3u);
        // Either an x-edge (ratio hy/hx) or a y-edge (ratio hx/hy) owns the first row.
        const Real ratio = std::abs(mags[2] - 26.0 / 24 * hy / hx) < 1e-12 ? hy / hx : hx / hy;
        EXPECT_NEAR(mags[0], ratio / 24, 1e-13);
        EXPECT_NEAR(mags[1], ratio / 24, 1e-13);
        EXPECT_NEAR(mags[2], 26 * ratio / 24, 1e-13);
    }
    {
        // H2: primal faces to dual vertices, 9 entries.
        const auto s = HodgeStar::create(M->space(2, Orientation::Straight), h);
        ASSERT_TRUE(s->is_sparse());
        Mat A = s->assemble();
        PetscInt ncols;
        const PetscInt* cols;
        const PetscScalar* vals;
        PetscInt rstart;
        MatGetOwnershipRange(A, &rstart, nullptr);
        MatGetRow(A, rstart, &ncols, &cols, &vals);
        std::vector<Real> got;
        for (PetscInt c = 0; c < ncols; ++c)
            if (vals[c] != 0) got.push_back(vals[c] * hx * hy);
        std::sort(got.begin(), got.end());
        MatRestoreRow(A, rstart, &ncols, &cols, &vals);
        MatDestroy(&A);
        // PAM's additive stencil: centre 28/24, edges -1/24, corners 0; the
        // tensor product adds 4/576 at the centre, -2/576 at the edges and
        // 1/576 at the corners.
        std::vector<Real> want{-26.0 / 576, -26.0 / 576, -26.0 / 576, -26.0 / 576, 1.0 / 576,
                               1.0 / 576,   1.0 / 576,   1.0 / 576,   676.0 / 576};
        std::sort(want.begin(), want.end());
        ASSERT_EQ(got.size(), want.size());
        const Real s0 = got[8] > 0 ? 1 : -1; // the sign of the star of 2-forms
        for (std::size_t i = 0; i < want.size(); ++i) EXPECT_NEAR(s0 * got[s0 > 0 ? i : 8 - i], want[i], 1e-13);
        EXPECT_NEAR(676.0 / 576, 28.0 / 24 + 4.0 / 576, 1e-15);
        EXPECT_NEAR(-26.0 / 576, -1.0 / 24 - 2.0 / 576, 1e-15);
    }
}

namespace {

// The continuum star of the dx-coefficients of a k-form in n dimensions:
// star dx^I = sign(I, I^c) dx^{I^c}.
FormFunction star_of(const FormFunction& f, int n, int k)
{
    return [f, n, k](std::span<const Real> x, std::span<Scalar> out) {
        const auto src = test::basis(n, k);
        const auto dst = test::basis(n, n - k);
        std::vector<Scalar> in(src.size());
        f(x, in);
        for (std::size_t I = 0; I < src.size(); ++I) {
            const unsigned c = stag::complement(src[I], n);
            // Sign of the permutation (I, I^c): count the pairs i in I, j in I^c with j < i.
            int inv = 0;
            for (int i = 0; i < n; ++i)
                if ((src[I] >> i) & 1u) inv += std::popcount(c & ((1u << i) - 1u));
            for (std::size_t J = 0; J < dst.size(); ++J)
                if (dst[J] == c) out[J] = (inv % 2 ? -1 : 1) * in[I];
        }
    };
}

// Relative max errors of star(R w) against R(star w) on N cells per axis,
// for each of `options`; the de Rham maps are computed once.
std::vector<Real> star_errors(int n, int k, Orientation o, const GridMapping& m,
                              const std::vector<HodgeOptions>& options, PetscInt N)
{
    const auto M = test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, all_periodic, m, 2);
    const test::TrigForm w{n, k};
    const auto V = M->space(k, o);
    const auto W = HodgeStar::create(V)->range();
    const Quadrature q{6};
    const Form x = test::from_components(V, w.value(), q);
    const Form want = test::from_components(W, star_of(w.value(), n, k), q);
    std::vector<Real> e;
    for (const auto& h : options) e.push_back(test::diff_max((*HodgeStar::create(V, h))(x), want) / want.norm_max());
    return e;
}

} // namespace

// Convergence of star(R w) to R(star w): the Full variant at its order for
// every degree, in both directions; the Pam variant at its order where the
// target cells are points (k = n) or the source cells are (k = 0, the
// inverse of that stencil) and at order 2 otherwise; the diagonal star at
// order 2. Sixth order is still pre-asymptotic on 8 cells per axis, so it
// is measured on 12 and 24.
TEST(HighOrderHodgeStar, Convergence)
{
    std::vector<HodgeOptions> low{HodgeOptions::high_order(2), HodgeOptions::high_order(4, HighOrderVariant::Pam),
                                  HodgeOptions::high_order(4, HighOrderVariant::Full)};
    std::vector<HodgeOptions> high{HodgeOptions::high_order(6, HighOrderVariant::Pam),
                                   HodgeOptions::high_order(6, HighOrderVariant::Full)};
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (auto o : {Orientation::Straight, Orientation::Twisted})
                for (int k = 0; k <= n; ++k)
                    for (const auto& [opts, N0] : {std::pair{low, PetscInt(8)}, std::pair{high, PetscInt(12)}}) {
                        const auto e1 = star_errors(n, k, o, m, opts, N0);
                        const auto e2 = star_errors(n, k, o, m, opts, 2 * N0);
                        for (std::size_t i = 0; i < opts.size(); ++i) {
                            const HodgeOptions& h = opts[i];
                            const bool full_rate =
                                h.order == 2 || h.variant == HighOrderVariant::Full || k == 0 || k == n;
                            const Real rate = std::log2(e1[i] / e2[i]);
                            const std::string what = ho_label(n, m, o, k, h, false);
                            std::printf("%s: %.3e %.3e rate %.2f\n", what.c_str(), e1[i], e2[i], rate);
                            EXPECT_GT(rate, (full_rate ? h.order : 2) - 0.4) << what;
                        }
                    }
}

// The Hodge Laplacian with Full stars converges at the order of the stars.
TEST(HighOrderHodgeStar, LaplacianConvergence)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (int order : {4, 6})
                for (int k = 0; k <= n; ++k) {
                    const HodgeOptions h = HodgeOptions::high_order(order, HighOrderVariant::Full);
                    const auto err = [&](PetscInt N) {
                        const auto M = test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, all_periodic, m, 2);
                        const test::TrigForm w{n, k};
                        const auto V = M->space(k, Orientation::Straight);
                        const Form u = test::from_components(V, w.value(), Quadrature{order});
                        const Form want = test::from_components(V, w.laplacian(), Quadrature{order});
                        return test::diff_max((*hodge_laplacian(V, h))(u), want) / want.norm_max();
                    };
                    const PetscInt N0 = 8;
                    const Real e1 = err(N0), e2 = err(2 * N0);
                    const Real rate = std::log2(e1 / e2);
                    std::printf("laplacian n=%d %s k=%d order %d: %.3e %.3e rate %.2f\n", n, test::mapping_name(m), k,
                                order, e1, e2, rate);
                    EXPECT_GT(rate, order - 0.5) << "n=" << n << " k=" << k << " order " << order;
                }
}

TEST(HighOrderHodgeStar, OrderTwoIsDiagonal)
{
    const auto M = ho_manifold(2, GridMapping::straight_on_primal());
    for (int k = 0; k <= 2; ++k) {
        const auto V = M->space(k, Orientation::Straight);
        const auto s = HodgeStar::create(V, HodgeOptions::high_order(2));
        EXPECT_TRUE(s->is_diagonal());
        const Form x = test::random_form(V);
        EXPECT_LT(test::diff_max((*s)(x), (*HodgeStar::create(V))(x)), 1e-14);
    }
}

TEST(HighOrderHodgeStar, Errors)
{
    const auto M = ho_manifold(2, GridMapping::straight_on_primal());
    const auto V = M->space(1, Orientation::Straight);
    HodgeOptions bad = HodgeOptions::high_order(4);
    bad.order = 3;
    EXPECT_THROW((void)HodgeStar::create(V, bad), TypeError);
    EXPECT_THROW((void)BoundaryHodgeStar::create(V->boundary_space(), bad), TypeError);
    const auto w = Material::constant(M->geometry_ptr(), 2.0);
    EXPECT_THROW((void)HodgeStar::create(V, HodgeOptions::high_order(4), w), TypeError);
    // Order 6 needs a stencil width of 2.
    const auto M1 = ho_manifold(2, GridMapping::straight_on_primal(), 1);
    EXPECT_NO_THROW((void)HodgeStar::create(M1->space(1, Orientation::Straight), HodgeOptions::high_order(4)));
    EXPECT_THROW((void)HodgeStar::create(M1->space(1, Orientation::Straight), HodgeOptions::high_order(6)), TypeError);
    // The wall closures of a shifted axis need 10 cells at order 4 and 12 at order 6.
    for (PetscInt N : {8, 10}) {
        const auto Ms = test::make_box_manifold(1, {N, 1, 1}, {1, 1, 1}, {false, true, true},
                                                GridMapping::straight_on_primal(), 2, {SB, UP, UP});
        const auto V0 = Ms->space(0, Orientation::Straight);
        if (N < 10)
            EXPECT_THROW((void)HodgeStar::create(V0, HodgeOptions::high_order(4)), TypeError);
        else
            EXPECT_NO_THROW((void)HodgeStar::create(V0, HodgeOptions::high_order(4)));
        EXPECT_THROW((void)HodgeStar::create(V0, HodgeOptions::high_order(6)), TypeError);
    }
}

// The boundary star of Pam and Full is the star of each face: on the cells of
// the walls it is the star of the domain over that of the diagonal scheme,
// because the normal factor of a wall cell is the same in both. Symmetric,
// positive, assembled = applied, and star star = (-1)^{k(n-1-k)} with its inverse.
TEST(HighOrderHodgeStar, BoundaryStar)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (const auto& g : ho_grids) {
                if (g.periodic[0]) continue;
                const auto M = ho_manifold(n, m, 2, g);
                const Orientation o = m == GridMapping::straight_on_primal() ? Orientation::Straight : Orientation::Twisted;
                for (int order : {4, 6})
                    for (auto v : {HighOrderVariant::Pam, HighOrderVariant::Full})
                        for (int k = 0; k < n; ++k) {
                            HodgeOptions h = HodgeOptions::high_order(order, v);
                            h.sparse_from.fill(Complex::Primal); // the star of the domain as a matrix
                            h.inverse_solver.rtol = 1e-14;
                            const std::string what = std::string(g.name) + " " + ho_label(n, m, o, k, h, false);
                            const auto V = M->space(k, o);
                            const auto B = V->boundary_space();
                            const auto s = BoundaryHodgeStar::create(B, h);
                            const auto T = Trace::create(V);
                            const Form a = test::random_form(B), b = test::random_form(B);
                            const Form sa = (*s)(a);

                            // Row by row against the domain: (star / diagonal star of 1), which drops signs and sizes.
                            const auto E = transpose(OpPtr(T));
                            Form one = B->zeros();
                            one.fill(1);
                            auto on_walls = [&](const HodgeOptions& opt, const Form& x) {
                                const auto S = HodgeStar::create(V, opt);
                                return (*T)((*layout_identity(S->range(), V))((*S)((*E)(x))));
                            };
                            const Form wa = on_walls(h, a), w1 = on_walls(HodgeOptions(), one);
                            const Form d1 = (*BoundaryHodgeStar::create(B))(one);
                            Vec left, right;
                            VecDuplicate(sa.global_vec(), &left);
                            VecDuplicate(wa.global_vec(), &right);
                            VecPointwiseDivide(left, sa.global_vec(), d1.global_vec());
                            VecPointwiseDivide(right, wa.global_vec(), w1.global_vec());
                            VecAXPY(left, -1, right);
                            PetscReal off;
                            VecNorm(left, NORM_INFINITY, &off);
                            VecDestroy(&left);
                            VecDestroy(&right);
                            EXPECT_LT(off, 1e-12) << what;

                            const auto P = BoundaryTopologicalPairing::create(B);
                            const Real ab = (*P)(a, (*s)(b)), ba = (*P)(b, sa);
                            EXPECT_NEAR(ab, ba, 1e-10 * (std::abs(ab) + 1)) << what;
                            EXPECT_GT((*P)(a, sa), 0) << what;
                            Mat A = s->assemble();
                            Form z = s->range()->zeros();
                            MatMult(A, a.global_vec(), z.global_vec());
                            MatDestroy(&A);
                            EXPECT_LT(test::diff_max(z, sa), 1e-12) << what;
                            Form back = (*BoundaryHodgeStar::create(s->range(), h))(sa);
                            back.axpy((k * (n - 1 - k)) % 2 ? 1 : -1, a);
                            EXPECT_LT(back.norm_max(), 1e-8) << what;
                        }
            }
}

// On bounded grids of the uniform layouts the symmetric truncation keeps
// only the diagonal entry at the cells next to the walls, which are first
// order in the max norm (as for the diagonal star) and of order 3/2 in the
// root-mean-square; the truncated stars match the diagonal star's wall
// errors. The shifted layouts have closures (BoundedClosureConvergence).
TEST(HighOrderHodgeStar, BoundedConvergence)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : ho_grids) {
            if ((g.periodic[0] && g.periodic[1]) || has_shifted(g, n)) continue;
            for (int order : {4, 6})
                for (int k = 0; k <= n; ++k) {
                    const HodgeOptions h = HodgeOptions::high_order(order, HighOrderVariant::Full);
                    const PetscInt N0 = n == 3 ? 6 : 8;
                    Real e[2][2];
                    for (int l = 0; l < 2; ++l) {
                        const PetscInt N = N0 << l;
                        const auto M = test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, g.periodic,
                                                               GridMapping::straight_on_primal(), 2, g.layout);
                        const test::TrigForm w{n, k};
                        const auto V = M->space(k, Orientation::Straight);
                        const auto s = HodgeStar::create(V, h);
                        const Form x = test::from_components(V, w.value(), Quadrature{6});
                        const Form want = test::from_components(s->range(), star_of(w.value(), n, k), Quadrature{6});
                        Form d = (*s)(x);
                        d.axpy(-1, want);
                        e[l][0] = d.norm_max() / want.norm_max();
                        e[l][1] = d.norm2() / want.norm2();
                    }
                    const Real r_inf = std::log2(e[0][0] / e[1][0]);
                    const Real r_rms = std::log2(e[0][1] / e[1][1]);
                    const std::string what = std::string(g.name) + " n=" + std::to_string(n) +
                                             " k=" + std::to_string(k) + " order " + std::to_string(order);
                    std::printf("bounded star %s: max %.2e rate %.2f, rms %.2e rate %.2f\n", what.c_str(), e[1][0],
                                r_inf, e[1][1], r_rms);
                    EXPECT_GT(r_inf, 0.7) << what;
                    EXPECT_GT(r_rms, 1.25) << what;
                }
        }
}

namespace {
// Max |d| over the owned cells of d, leaving out along each bounded axis
// the cells closer than `margin_span` to a wall (axes the cell spans: index
// = primal element) or `margin_vertex` (axes it does not span: index =
// primal vertex, 0 and N on the walls).
Real masked_max(const Form& d, const DiscreteManifold& M, int margin_span, int margin_vertex)
{
    const int n = M.dimension();
    const auto axes = *stag::axis_grids(M.geometry());
    DM dm = d.space().dm();
    const auto layout = stag::detail::local_layout(dm);
    const auto slots = stag::detail::slots_of(dm, n);
    const PetscScalar* a;
    VecGetArrayRead(d.local_vec(), &a);
    Real worst = 0;
    for (unsigned T = 0; T < (1u << n); ++T) {
        const int ks = d.space().cells().complex == Complex::Primal ? d.type().degree : n - d.type().degree;
        if (std::popcount(T) != ks) continue;
        const int slot = slots.s[stag::detail::stratum_index(T, n)][0];
        const auto box = stag::detail::owned_cells(dm, T);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const int idx[3] = {i, j, k};
                    bool keep = true;
                    for (int ax = 0; ax < n && keep; ++ax) {
                        if (axes[ax].periodic) continue;
                        const bool spans = (T >> ax) & 1u;
                        const int count = spans ? axes[ax].N : axes[ax].N + 1;
                        const int dist = std::min(idx[ax], count - 1 - idx[ax]);
                        keep = dist >= (spans ? margin_span : margin_vertex);
                    }
                    if (keep) worst = std::max(worst, std::abs(a[layout.index(i, j, k, slot)]));
                }
    }
    VecRestoreArrayRead(d.local_vec(), &a);
    Real out = 0;
    MPI_Allreduce(&worst, &out, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
    return out;
}
} // namespace

// The closure tables pasted from tools/generate_hodge_closures.py, checked
// against the geometry of their layout: every coupled row is exact for
// constants and linear functions, the factor is symmetric, and the wall
// vertex cell is decoupled. A mistyped constant fails here.
TEST(HighOrderHodgeStar, ClosureTables)
{
    const int N = 20;
    for (AxisLayout layout : {SD, SB})
        for (int order : {4, 6})
            for (bool primal : {true, false})
                for (bool dec : {true, false}) {
                    const auto g = stag::AxisGrid::make(N, false, layout, 0.0, Real(N)); // h = 1
                    const detail::ClosureTable t = detail::closure_table(layout, order, primal, dec);
                    const int r = order / 2 - 1;
                    ASSERT_GT(t.rows, 0);
                    ASSERT_EQ(t.width, 2 * r + 1);
                    const std::vector<Real> uni =
                        dec ? (order == 4 ? std::vector<Real>{-1.0 / 24, 26.0 / 24, -1.0 / 24}
                                          : std::vector<Real>{9.0 / 1920, -116.0 / 1920, 2134.0 / 1920, -116.0 / 1920,
                                                              9.0 / 1920})
                            : (order == 4 ? std::vector<Real>{1.0 / 24, 22.0 / 24, 1.0 / 24}
                                          : std::vector<Real>{-17.0 / 5760, 308.0 / 5760, 5178.0 / 5760, 308.0 / 5760,
                                                              -17.0 / 5760});
                    const auto weight = [&](int i, int o) {
                        return i < t.rows ? t.w[i * t.width + o + r] : uni[static_cast<std::size_t>(o + r)];
                    };
                    // Interval [a, b] and point p of index j of the family.
                    const auto cell = [&](int j, Real& a, Real& b, Real& p) {
                        if (primal) {
                            a = g.vertex(j), b = g.vertex(j + 1), p = g.centre(j);
                        }
                        else {
                            a = j == 0 ? 0 : g.centre(j - 1), b = g.centre(j), p = g.vertex(j);
                        }
                    };
                    const std::string what = std::string(layout == SD ? "shifted dual" : "shifted both") + " order " +
                                             std::to_string(order) + (primal ? " primal" : " vertex") +
                                             (dec ? " dec" : " con");
                    const int first = primal ? 0 : 1;
                    if (!primal)
                        for (int o = -r; o <= r; ++o) EXPECT_EQ(weight(0, o), o == 0 ? 1 : 0) << what;
                    for (int i = first; i < t.rows; ++i) {
                        Real ai, bi, pi_;
                        cell(i, ai, bi, pi_);
                        for (int m = 0; m <= 1; ++m) {
                            // y_i = num_i sum_j w_ij x_j / den_j.
                            Real y = 0;
                            for (int o = -r; o <= r; ++o) {
                                const int j = i + o;
                                if (j < 0) continue;
                                Real a, b, p;
                                cell(j, a, b, p);
                                const Real x =
                                    dec ? (std::pow(b, m + 1) - std::pow(a, m + 1)) / (m + 1) : std::pow(p, m);
                                y += weight(i, o) * x / (dec ? b - a : 1);
                            }
                            if (!dec) y *= bi - ai;
                            const Real want =
                                dec ? std::pow(pi_, m) : (std::pow(bi, m + 1) - std::pow(ai, m + 1)) / (m + 1);
                            EXPECT_NEAR(y, want, 1e-12) << what << " row " << i << " degree " << m;
                        }
                        // Symmetry of the factor: w_ij / |j| = w_ji / |i| (dec), |i| w_ij = |j| w_ji (con).
                        for (int o = -r; o <= r; ++o) {
                            const int j = i + o;
                            if (j < first) continue;
                            Real a, b, p;
                            cell(j, a, b, p);
                            const Real li = bi - ai, lj = b - a;
                            const Real sij = dec ? weight(i, o) / lj : li * weight(i, o);
                            const Real sji = dec ? weight(j, -o) / li : lj * weight(j, -o);
                            EXPECT_NEAR(sij, sji, 1e-13) << what << " entries " << i << ", " << j;
                        }
                    }
                }
}

// On the shifted layouts the rows next to the walls come from the
// symmetric closure tables: exact for linear functions there, so second
// order (4/2 and 6/2), except the decoupled wall vertex cells (first order,
// as essential conditions need them alone). Away from the walls the stars
// keep their order.
TEST(HighOrderHodgeStar, BoundedClosureConvergence)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (const auto& g : ho_grids) {
                if (g.periodic[0] || !has_shifted(g, n) || g.layout[0] != g.layout[n - 1]) continue;
                for (int order : {4, 6})
                    for (int k = 0; k <= n; ++k) {
                        const HodgeOptions h = HodgeOptions::high_order(order, HighOrderVariant::Full);
                        const PetscInt N0 = n == 3 ? 12 : 24;
                        const int margin = order == 4 ? 5 : 7; // closure rows + stencil radius
                        Real wall[2], all[2], inner[2];
                        for (int l = 0; l < 2; ++l) {
                            const PetscInt N = N0 << l;
                            const auto M = test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, g.periodic, m, 2, g.layout);
                            const test::TrigForm w{n, k};
                            const auto V = M->space(k, Orientation::Straight);
                            const auto s = HodgeStar::create(V, h);
                            const Form x = test::from_components(V, w.value(), Quadrature{8});
                            const Form want =
                                test::from_components(s->range(), star_of(w.value(), n, k), Quadrature{8});
                            Form d = (*s)(x);
                            d.axpy(-1, want);
                            const Real scale = want.norm_max();
                            all[l] = d.norm_max() / scale;
                            wall[l] = masked_max(d, *M, 0, 1) / scale;
                            inner[l] = masked_max(d, *M, margin, margin + 1) / scale;
                        }
                        const Real r_all = std::log2(all[0] / all[1]);
                        const Real r_wall = std::log2(wall[0] / wall[1]);
                        const Real r_inner = std::log2(inner[0] / inner[1]);
                        const std::string what = std::string(g.name) + " n=" + std::to_string(n) + " " +
                                                 test::mapping_name(m) + " k=" + std::to_string(k) + " order " +
                                                 std::to_string(order);
                        std::printf("closure star %s: all %.2e rate %.2f, wall rows %.2e rate %.2f, interior %.2e "
                                    "rate %.2f\n",
                                    what.c_str(), all[1], r_all, wall[1], r_wall, inner[1], r_inner);
                        // 3D runs on 12 and 24 cells: pre-asymptotic (wall rows 1.6-2.4, all
                        // rows 0.84-2.2), and no interior row is far enough from the walls.
                        EXPECT_GT(r_all, n < 3 ? 0.9 : 0.75) << what;
                        EXPECT_GT(r_wall, n < 3 ? 1.7 : 1.5) << what;
                        if (n < 3) EXPECT_GT(r_inner, order == 4 ? 3.7 : 5.5) << what;
                    }
            }
}

namespace {
// u = prod_a sin(pi x_a + c), -lap u = n pi^2 u.
FormFunction ho_product_sine(int n, Real c, Real factor)
{
    return [=](std::span<const Real> x, std::span<Scalar> v) {
        Real u = factor;
        for (int a = 0; a < n; ++a) u *= std::sin(test::pi * x[a] + c);
        v[0] = u;
    };
}

// Poisson for 0-forms on the unit cube with the high-order stars: Dirichlet
// data as essential conditions (primal-hosted), or homogeneous data in the
// extended dual cells (dual-hosted, c = 0). Max-norm relative error.
Real ho_poisson_error(int n, PetscInt N, const GridMapping& m, const HoGrid& g, const HodgeOptions& h)
{
    const auto M = test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, g.periodic, m, 2, g.layout);
    const bool primal = m == GridMapping::straight_on_primal();
    const Real c = primal ? 0.5 : 0.0;
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V =
        primal ? V0->with_essential({EssentialCondition{BoundaryRegion::all(), ho_product_sine(n, c, 1)}}) : V0;
    const OpPtr L = hodge_laplacian(V, h);
    Form b = test::from_components(V, ho_product_sine(n, c, n * test::pi * test::pi), Quadrature{6});
    auto problem = LinearProblem::create(L, b);
    problem->set_preconditioner(hodge_laplacian(V));
    LinearSolverOptions o;
    o.matrix_free = true;
    o.rtol = 1e-12;
    LinearSolver solver(PETSC_COMM_WORLD, o);
    solver.set_problem(problem);
    Form x = V->zeros();
    (void)solver.solve(x);
    const Form exact = test::from_components(V, ho_product_sine(n, c, 1), Quadrature{6});
    Form d = x.copy();
    d.axpy(-1, exact);
    return d.norm_max() / exact.norm_max();
}
} // namespace

// The Poisson problem with high-order stars stays second order on bounded
// grids of the uniform layouts, under both mappings (the truncated wall
// rows are first order), and is third order for values at cell centres on
// uniform primal cells. On the shifted layouts the wall closures make it
// third order under both mappings.
TEST(HighOrderHodgeStar, BoundedPoisson)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (const auto& g : ho_grids) {
                if (g.periodic[0] || g.periodic[1]) continue; // the manufactured solution is not periodic
                for (int order : {4, 6}) {
                    const HodgeOptions h = HodgeOptions::high_order(order, HighOrderVariant::Full);
                    const PetscInt N0 = has_shifted(g, n) ? 12 : n == 3 ? 6 : 8;
                    const Real e1 = ho_poisson_error(n, N0, m, g, h);
                    const Real e2 = ho_poisson_error(n, 2 * N0, m, g, h);
                    const Real rate = std::log2(e1 / e2);
                    const std::string what = std::string(g.name) + " n=" + std::to_string(n) + " " +
                                             test::mapping_name(m) + " order " + std::to_string(order);
                    std::printf("bounded poisson %s: %.2e %.2e rate %.2f\n", what.c_str(), e1, e2, rate);
                    // Primal-hosted unknowns on uniform dual cells approach second order
                    // from below, as with the diagonal star (1.6-1.8 on these grids).
                    const bool from_below = g.layout[0] == UD && m == GridMapping::straight_on_primal();
                    if (has_shifted(g, n)) {
                        // The wall closures: third order (2.7-3.0 measured) for both mappings,
                        // with errors 5-10x below the uniform layouts'.
                        EXPECT_GT(rate, 2.6) << what;
                        EXPECT_LT(e2, 5e-4) << what;
                        continue;
                    }
                    EXPECT_GT(rate, from_below ? 1.5 : 1.8) << what;
                    EXPECT_LT(e2, 0.02) << what;
                }
            }
}

// ------------------------------------------------------------ SBP stars

namespace {

const HoGrid sbp_grids[] = {
    {"periodic", {true, true, true}, {UP, UP, UP}},
    {"bounded primal-uniform", {false, false, false}, {UP, UP, UP}},
    {"bounded dual-uniform", {false, false, false}, {UD, UD, UD}},
    {"mixed", {false, true, false}, {UD, UP, UP}},
};

// The stencil width the SBP star of `order` needs on the first n axes of g.
int sbp_width(int n, int order, const HoGrid& g)
{
    int w = order - 2; // interior radius of the edge factor
    for (int a = 0; a < n; ++a)
        if (!g.periodic[a]) w = std::max(w, detail::sbp_table(g.layout[a], order).radius);
    return w;
}

// A box with enough cells for the wall blocks and for the stencil width on
// 4 ranks (axis 0 is the longest, so it is the one split most).
std::shared_ptr<const DiscreteManifold> sbp_manifold(int n, const GridMapping& m, int order, const HoGrid& g)
{
    const int w = sbp_width(n, order, g);
    std::array<PetscInt, 3> cells{};
    for (int a = 0; a < 3; ++a) {
        const int walls = g.periodic[a] ? 0 : detail::sbp_table(g.layout[a], order).min_cells;
        cells[a] = std::max(walls, (a == 0 ? 4 : 2) * w);
    }
    return test::make_box_manifold(n, cells, ho_lengths, g.periodic, m, w, g.layout);
}

std::string sbp_label(const HoGrid& g, int n, const GridMapping& m, Orientation o, int k, int order)
{
    return std::string(g.name) + " n=" + std::to_string(n) + " " + test::mapping_name(m) +
           (o == Orientation::Straight ? " straight" : " twisted") + " k=" + std::to_string(k) + " order " +
           std::to_string(order);
}

} // namespace

// The generated tables: symmetric edge factor, positive vertex weights, and
// the SBP identity for the 0-form Laplacian K = d^T A d: for polynomials of
// degree up to p = order / 2, K x^d = B^T (x^d)' - Hn (x^d)'' with B the
// exact boundary operator (all rows), and up to degree `order` in the rows
// away from the walls.
TEST(SbpHodgeStar, Tables)
{
    for (AxisLayout layout : {UP, UD})
        for (int order : {4, 6}) {
            const detail::SbpTable t = detail::sbp_table(layout, order);
            ASSERT_NE(t.edge, nullptr);
            const int N = 40, R = t.radius, W = 2 * R + 1;
            const auto g = stag::AxisGrid::make(N, false, layout, 0.0, Real(layout == UD ? N + 1 : N)); // h = 1
            const std::string what = std::string(layout == UP ? "uniform primal" : "uniform dual") + " order " +
                                     std::to_string(order);
            std::vector<Real> A(static_cast<std::size_t>(N * N), 0.0), Hn(static_cast<std::size_t>(N + 1), 1.0);
            for (int i = 0; i < N; ++i)
                for (int o = -R; o <= R; ++o) {
                    const int j = i + o;
                    if (j < 0 || j >= N) continue;
                    Real w;
                    if (i < t.edge_rows)
                        w = t.edge[i * W + o + R];
                    else if (N - 1 - i < t.edge_rows)
                        w = t.edge[(N - 1 - i) * W - o + R];
                    else
                        w = t.interior[o + R];
                    A[static_cast<std::size_t>(i * N + j)] = w;
                }
            for (int i = 0; i < t.vertex_rows; ++i) {
                EXPECT_GT(t.vertex[i], 0) << what;
                Hn[static_cast<std::size_t>(i)] = Hn[static_cast<std::size_t>(N - i)] = t.vertex[i];
            }
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    EXPECT_NEAR(A[static_cast<std::size_t>(i * N + j)], A[static_cast<std::size_t>(j * N + i)], 1e-14)
                        << what << " entries " << i << ", " << j;
            // Positive definite: a Cholesky factorization succeeds.
            std::vector<Real> L = A;
            for (int j = 0; j < N; ++j) {
                Real d = L[static_cast<std::size_t>(j * N + j)];
                for (int q = 0; q < j; ++q) d -= L[static_cast<std::size_t>(j * N + q)] * L[static_cast<std::size_t>(j * N + q)];
                ASSERT_GT(d, 1e-3) << what << " pivot " << j;
                const Real s = std::sqrt(d);
                L[static_cast<std::size_t>(j * N + j)] = s;
                for (int i = j + 1; i < N; ++i) {
                    Real v = L[static_cast<std::size_t>(i * N + j)];
                    for (int q = 0; q < j; ++q) v -= L[static_cast<std::size_t>(i * N + q)] * L[static_cast<std::size_t>(j * N + q)];
                    L[static_cast<std::size_t>(i * N + j)] = v / s;
                }
            }
            const int p = order / 2;
            const int interior = std::max(t.edge_rows, t.vertex_rows) + 2 * R;
            for (int deg = 0; deg <= order; ++deg) {
                const auto u = [&](Real x) { return std::pow(x / N, deg); };
                const auto du = [&](Real x) { return deg ? deg * std::pow(x / N, deg - 1) / N : 0.0; };
                const auto ddu = [&](Real x) { return deg > 1 ? deg * (deg - 1) * std::pow(x / N, deg - 2) / (N * N) : 0.0; };
                std::vector<Real> e(static_cast<std::size_t>(N)); // d u on the edges
                for (int i = 0; i < N; ++i) e[static_cast<std::size_t>(i)] = u(g.vertex(i + 1)) - u(g.vertex(i));
                for (int jv = 0; jv <= N; ++jv) {
                    if (deg > p && (jv < interior || jv > N - interior)) continue;
                    // (d^T A e)_jv = (A e)_{jv-1} - (A e)_jv.
                    Real Ku = 0;
                    for (int q = 0; q < N; ++q) {
                        const Real a = (jv >= 1 ? A[static_cast<std::size_t>((jv - 1) * N + q)] : 0) -
                                       (jv < N ? A[static_cast<std::size_t>(jv * N + q)] : 0);
                        Ku += a * e[static_cast<std::size_t>(q)];
                    }
                    Real want = -Hn[static_cast<std::size_t>(jv)] * ddu(g.vertex(jv));
                    if (jv == 0) want -= du(g.vertex(0));
                    if (jv == N) want += du(g.vertex(N));
                    EXPECT_NEAR(Ku, want, 1e-12) << what << " vertex " << jv << " degree " << deg;
                }
            }
        }
}

// star star = (-1)^{k(n-k)}, <a, *b> = <b, *a>, <a, *a> > 0, and the
// sparse direction assembles to what it applies (with its transpose), on
// periodic and bounded grids of both uniform layouts.
TEST(SbpHodgeStar, Identities)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (const auto& g : sbp_grids)
                for (int order : {4, 6}) {
                    const auto M = sbp_manifold(n, m, order, g);
                    const HodgeOptions h = HodgeOptions::high_order(order, HighOrderVariant::Sbp);
                    for (auto o : {Orientation::Straight, Orientation::Twisted})
                        for (int k = 0; k <= n; ++k) {
                            const std::string what = sbp_label(g, n, m, o, k, order);
                            const auto s1 = HodgeStar::create(M->space(k, o), h);
                            const auto s2 = HodgeStar::create(s1->range(), h);
                            const bool primal = s1->domain()->cells().complex == Complex::Primal;
                            const auto& sp = primal ? s1 : s2; // the primal-sourced star
                            const auto& du = primal ? s2 : s1;
                            EXPECT_TRUE(sp->is_sparse()) << what;
                            // The dual-sourced star is applied directly when its partner is primal vertices.
                            const int ks = sp->domain()->type().degree;
                            EXPECT_EQ(du->is_sparse(), ks == 0) << what;
                            EXPECT_FALSE(s1->is_diagonal()) << what;
                            const Form x = test::random_form(s1->domain());
                            Form y = (*s2)((*s1)(x));
                            y.axpy(((k * (n - k)) % 2) ? 1 : -1, x);
                            EXPECT_LT(y.norm_max(), 1e-8 * (1 + x.norm_max())) << what;
                            const auto P = TopologicalPairing::create(s1->domain());
                            const Form a = test::random_form(s1->domain());
                            const Form b = test::random_form(s1->domain());
                            const Scalar ab = (*P)(a, (*s1)(b));
                            const Scalar ba = (*P)(b, (*s1)(a));
                            EXPECT_NEAR(ab, ba, 1e-9 * (std::abs(ab) + std::abs(ba) + 1)) << what;
                            EXPECT_GT((*P)(a, (*s1)(a)), 0) << what;
                            if (o == Orientation::Twisted || n == 3) continue; // assembly: once per pair
                            const Form xs = test::random_form(sp->domain());
                            const Form ys = test::random_form(sp->range());
                            Mat A = sp->assemble();
                            Form Ax = sp->range()->zeros();
                            MatMult(A, xs.global_vec(), Ax.global_vec());
                            const Form Sx = (*sp)(xs);
                            EXPECT_LT(test::diff_max(Ax, Sx), 1e-12 * (1 + Sx.norm_max())) << what;
                            Form ATy = sp->domain()->zeros();
                            MatMultTranspose(A, ys.global_vec(), ATy.global_vec());
                            Form tr = sp->domain()->zeros();
                            sp->apply_transpose(ys, tr);
                            EXPECT_LT(test::diff_max(ATy, tr), 1e-12 * (1 + tr.norm_max())) << what;
                            MatDestroy(&A);
                        }
                }
}

// The codifferential built from the SBP stars is the exact adjoint of d in
// their inner products.
TEST(SbpHodgeStar, CodifferentialIsAdjointOfD)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : sbp_grids)
            for (int order : {4, 6}) {
                const auto m = GridMapping::straight_on_primal();
                const auto M = sbp_manifold(n, m, order, g);
                const HodgeOptions h = HodgeOptions::high_order(order, HighOrderVariant::Sbp);
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k < n; ++k) {
                        const auto V = M->space(k, o);
                        const auto W = M->space(k + 1, o);
                        const Form a = test::random_form(V);
                        const Form b = test::random_form(W);
                        const Scalar lhs = (*InnerProduct::create(W, h))((*ExteriorDerivative::create(V))(a), b);
                        const Scalar rhs = (*InnerProduct::create(V, h))(a, (*codifferential(W, h))(b));
                        EXPECT_NEAR(lhs, rhs, 1e-8 * (std::abs(lhs) + 1)) << sbp_label(g, n, m, o, k, order);
                    }
            }
}

// The 1D stars are the tables: the vertex factor h Hn on primal 0-forms and
// the edge factor A / h on primal 1-forms (up to the pairing sign).
TEST(SbpHodgeStar, OneDimensionalFactors)
{
    for (AxisLayout layout : {UP, UD})
        for (int order : {4, 6}) {
            const HoGrid g{"", {false, true, true}, {layout, UP, UP}};
            const auto M = sbp_manifold(1, GridMapping::straight_on_primal(), order, g);
            const stag::AxisGrid ax = (*stag::axis_grids(M->geometry()))[0];
            const detail::SbpTable t = detail::sbp_table(layout, order);
            const HodgeOptions h = HodgeOptions::high_order(order, HighOrderVariant::Sbp);
            const auto s0 = HodgeStar::create(M->space(0, Orientation::Straight), h);
            Form one = s0->domain()->zeros();
            one.fill(1);
            // Sum of the vertex factor: the length of the axis (degree-0 accuracy).
            Scalar total;
            VecSum((*s0)(one).global_vec(), &total);
            EXPECT_NEAR(std::abs(total), ax.length, 1e-12);
            // Wall entry: h Hn_0.
            const Form y = (*s0)(one);
            const Scalar* v;
            VecGetArrayRead(y.global_vec(), &v);
            PetscInt lo;
            VecGetOwnershipRange(y.global_vec(), &lo, nullptr);
            if (lo == 0) EXPECT_NEAR(std::abs(v[0]), ax.h * t.vertex[0], 1e-13);
            VecRestoreArrayRead(y.global_vec(), &v);
        }
}

TEST(SbpHodgeStar, Errors)
{
    const HodgeOptions h4 = HodgeOptions::high_order(4, HighOrderVariant::Sbp);
    const HodgeOptions h6 = HodgeOptions::high_order(6, HighOrderVariant::Sbp);
    const auto star = [](const std::shared_ptr<const DiscreteManifold>& M, const HodgeOptions& h) {
        return HodgeStar::create(M->space(1, Orientation::Straight), h);
    };
    // One rank each: these axes are too short to split with these stencil widths.
    const auto line = [](PetscInt N, int w, AxisLayout l) {
        return test::make_manifold(1, N, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_SELF, w, l);
    };
    // Shifted layouts throw.
    for (AxisLayout l : {SD, SB}) {
        const auto M = line(20, 7, l);
        EXPECT_THROW((void)star(M, h4), TypeError);
    }
    // Too few cells: 10 at order 4, 14 (UniformPrimal) and 18 (UniformDual) at order 6.
    for (auto [l, order, N] : {std::tuple{UP, 4, 10}, std::tuple{UD, 4, 10}, std::tuple{UP, 6, 14},
                               std::tuple{UD, 6, 18}}) {
        const HodgeOptions& h = order == 4 ? h4 : h6;
        const int w = detail::sbp_table(l, order).radius;
        const auto ok = line(N, w, l);
        EXPECT_NO_THROW((void)star(ok, h)) << order << " " << N;
        const auto shortm = line(N - 1, w, l);
        EXPECT_THROW((void)star(shortm, h), TypeError) << order << " " << N;
        // The stencil width must reach the wall rows.
        const auto narrow = line(N, w - 1, l);
        EXPECT_THROW((void)star(narrow, h), TypeError) << order << " " << N;
    }
    // Sparse from the primal complex only.
    const auto M = line(12, 3, UP);
    HodgeOptions flip = h4;
    flip.sparse_from[1] = Complex::Dual;
    EXPECT_THROW((void)star(M, flip), TypeError);
    // No materials.
    EXPECT_THROW((void)HodgeStar::create(M->space(1, Orientation::Straight), h4,
                                         Material::constant(M->geometry_ptr(), 2.0)),
                 TypeError);
}
