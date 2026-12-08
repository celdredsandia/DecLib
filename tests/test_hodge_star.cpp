#include "common.hpp"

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
    // The boundary star has no high-order scheme.
    EXPECT_THROW((void)BoundaryHodgeStar::create(M->space(1, Orientation::Straight), HodgeOptions::high_order(4)),
                 TypeError);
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

std::shared_ptr<const DiscreteManifold> ho_manifold(int n, const GridMapping& m, int stencil_width = 2,
                                                    const HoGrid& g = ho_grids[0])
{
    return test::make_box_manifold(n, ho_cells, ho_lengths, g.periodic, m, stencil_width, g.layout);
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
                    EXPECT_LT(test::diff_max(Ax, (*sparse)(x)), 1e-12) << g.name << " n=" << n << " k=" << k;
                    Form ATy = sparse->domain()->zeros();
                    MatMultTranspose(A, y.global_vec(), ATy.global_vec());
                    Form t = sparse->domain()->zeros();
                    sparse->apply_transpose(y, t);
                    EXPECT_LT(test::diff_max(ATy, t), 1e-12) << g.name << " n=" << n << " k=" << k;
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
    const auto w = Material::constant(M->geometry_ptr(), 2.0);
    EXPECT_THROW((void)HodgeStar::create(V, HodgeOptions::high_order(4), w), TypeError);
    // Order 6 needs a stencil width of 2.
    const auto M1 = ho_manifold(2, GridMapping::straight_on_primal(), 1);
    EXPECT_NO_THROW((void)HodgeStar::create(M1->space(1, Orientation::Straight), HodgeOptions::high_order(4)));
    EXPECT_THROW((void)HodgeStar::create(M1->space(1, Orientation::Straight), HodgeOptions::high_order(6)), TypeError);
}

// On bounded grids the symmetric truncation keeps only the diagonal entry
// at the cells next to the walls, which are first order in the max norm
// (as for the diagonal star) and of order 3/2 in the root-mean-square; the
// truncated stars match the diagonal star's wall errors.
TEST(HighOrderHodgeStar, BoundedConvergence)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : ho_grids) {
            if (g.periodic[0] && g.periodic[1]) continue;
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
                    // The shifted layouts are first order too (measured to 128 cells in
                    // 1D), but still pre-asymptotic on these grids with truncation.
                    const bool shifted = test::is_shifted(g.layout[0]) || test::is_shifted(g.layout[2]);
                    EXPECT_GT(r_inf, shifted ? 0.45 : 0.7) << what;
                    EXPECT_GT(r_rms, shifted ? 1.0 : 1.25) << what;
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
// grids of both layouts, under both mappings (the wall closures are second
// order), and is third order for values at cell centres on uniform primal
// cells.
TEST(HighOrderHodgeStar, BoundedPoisson)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (const auto& g : ho_grids) {
                if (g.periodic[0] || g.periodic[1]) continue; // the manufactured solution is not periodic
                for (int order : {4, 6}) {
                    const HodgeOptions h = HodgeOptions::high_order(order, HighOrderVariant::Full);
                    const PetscInt N0 = n == 3 ? 6 : 8;
                    const Real e1 = ho_poisson_error(n, N0, m, g, h);
                    const Real e2 = ho_poisson_error(n, 2 * N0, m, g, h);
                    const Real rate = std::log2(e1 / e2);
                    const std::string what = std::string(g.name) + " n=" + std::to_string(n) + " " +
                                             test::mapping_name(m) + " order " + std::to_string(order);
                    std::printf("bounded poisson %s: %.2e %.2e rate %.2f\n", what.c_str(), e1, e2, rate);
                    // Primal-hosted unknowns on uniform dual cells approach second order
                    // from below, as with the diagonal star (1.6-1.8 on these grids).
                    const bool from_below = g.layout[0] == UD && m == GridMapping::straight_on_primal();
                    EXPECT_GT(rate, from_below ? 1.5 : 1.8) << what;
                    EXPECT_LT(e2, 0.02) << what;
                }
            }
}
