// Tests of the fast paths of the Galerkin (Whitney and MGD) Hodge stars:
// the tensor-product assembly on rectilinear grids against the cell loop
// of a mapped geometry with the identity map, the exact tensor-product
// solves (Mass inverse, cross pairing) against the Krylov solves, also on
// grids split between ranks, and the matrix-free star.
#include <bit>
#include <cmath>
#include <string>

#include "common.hpp"
#include "mapped_common.hpp"
#include "mgd_common.hpp"
#include "declib/stag/detail/layout.hpp"
#include "stag/global_index.hpp"
#include "stag/tensor_solve.hpp"

using namespace declib;
using namespace declib::test::mapped;
using namespace declib::test::mgd;

namespace {

// The identity map with its exact Jacobian.
MapFunction identity_jacobian(int n)
{
    return per_point(n, [n](const Real*, Real* J) {
        for (int a = 0; a < n * n; ++a) J[a] = (a % (n + 1) == 0) ? 1 : 0;
    }, n * n);
}

std::shared_ptr<const DiscreteManifold> identity_manifold(int n, bool periodic, PetscInt N, const GridMapping& m)
{
    const std::array<bool, 3> per{periodic, periodic, periodic};
    return analytic_manifold(n, per, [&](auto& o) {
        o.map = identity(n);
        o.jacobian = identity_jacobian(n);
    }, {N, N, N}, m);
}

Real mat_diff(Mat A, Mat B)
{
    Mat D;
    MatDuplicate(A, MAT_COPY_VALUES, &D);
    MatAXPY(D, -1, B, DIFFERENT_NONZERO_PATTERN);
    PetscReal d = 0, a = 0;
    MatNorm(D, NORM_INFINITY, &d);
    MatNorm(A, NORM_INFINITY, &a);
    MatDestroy(&D);
    return d / a;
}

} // namespace

// On a rectilinear grid without a material the Galerkin star is assembled
// from 1D factors (tensor-product rows); with the identity map the cell
// loop of mapped geometries (sum-factorized cell integrals) builds the same
// matrix and the same natural-data columns. Orders 2, 4 and 6, both
// complexes, every degree, periodic and bounded.
TEST(MgdFastPaths, TensorAssemblyMatchesCellLoop)
{
    for (int order : {2, 4, 6})
        for (int n = 1; n <= 3; ++n)
            for (bool periodic : {true, false})
                for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                    if (n == 3 && order == 6) continue; // cost
                    const PetscInt N = std::max(order, 4) + (n == 3 ? 0 : 2);
                    const auto R = test::make_manifold(n, N, periodic, m);
                    const auto I = identity_manifold(n, periodic, N, m);
                    for (int k = 0; k <= n; ++k) {
                        const std::string what = "order " + std::to_string(order) + " n=" + std::to_string(n) +
                                                 (periodic ? " periodic" : " bounded") +
                                                 (m == GridMapping::straight_on_primal() ? " primal" : " dual") +
                                                 " k=" + std::to_string(k);
                        HodgeOptions h = HodgeOptions::mgd(order);
                        for (auto& sf : h.sparse_from)
                            sf = m == GridMapping::straight_on_primal() ? Complex::Primal : Complex::Dual;
                        const auto Vr = R->space(k, Orientation::Straight);
                        const auto Vi = I->space(k, Orientation::Straight);
                        const auto Sr = HodgeStar::create(Vr, h);
                        const auto Si = HodgeStar::create(Vi, h);
                        Mat Ar = Sr->assemble(MATAIJ), Ai = Si->assemble(MATAIJ);
                        EXPECT_LT(mat_diff(Ar, Ai), 1e-12) << what;
                        MatDestroy(&Ar);
                        MatDestroy(&Ai);
                        // Natural data (dual sources on bounded grids).
                        if (!periodic && m != GridMapping::straight_on_primal()) {
                            const FormFunction g = [](std::span<const Real> x, std::span<Scalar> v) {
                                for (auto& e : v) e = std::cos(x[0] + 2 * x[x.size() - 1]);
                            };
                            Form xr = Vr->from_function(g, test::components_kind(*Vr));
                            Form xi = Vi->from_function(g, test::components_kind(*Vi));
                            xr.set_boundary_values(BoundaryRegion::all(), g, test::components_kind(*Vr), Quadrature{6});
                            xi.set_boundary_values(BoundaryRegion::all(), g, test::components_kind(*Vi), Quadrature{6});
                            const Form yr = (*Sr)(xr), yi = (*Si)(xi);
                            Form d = yr.copy();
                            VecAXPY(d.global_vec(), -1, yi.global_vec());
                            EXPECT_LT(d.norm_max(), 1e-12 * yr.norm_max()) << what;
                        }
                    }
                }
}

// The exact tensor-product solves (default inverse solver; on several
// ranks the pencils are swapped along split axes) against Krylov solves
// (selected by any inverse_solver option): the inverse direction of the
// Mass star on rectilinear grids, and both directions of the cross-paired
// star with the metric on either side, on rectilinear and mapped grids
// (the cross pairing is metric free); 3D at orders 2 and 4 on boxes.
TEST(MgdFastPaths, ExactTensorSolvesMatchKrylov)
{
    const auto list = cases();
    for (int order : {2, 4, 6})
        for (std::size_t ci : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{5}})
            for (int n = 1; n <= 3; ++n)
                for (auto variant : {GalerkinVariant::Mass, GalerkinVariant::CrossPaired})
                    for (Complex metric : {Complex::Primal, Complex::Dual}) {
                        if (n == 3 && (order == 6 || ci > 1)) continue; // cost
                        const auto M = list[ci].make(n, GridMapping::straight_on_primal(), std::max(order, 4));
                        for (int k = 0; k <= n; ++k)
                            for (auto o : {Orientation::Straight, Orientation::Twisted}) {
                                HodgeOptions h = HodgeOptions::mgd(order, variant);
                                for (auto& s : h.sparse_from) s = metric;
                                HodgeOptions hk = h;
                                hk.inverse_solver.ksp_type = KSPGMRES;
                                hk.inverse_solver.rtol = 1e-14;
                                const auto V = M->space(k, o);
                                const auto a = HodgeStar::create(V, h);
                                if (a->is_sparse()) continue;
                                const auto b = HodgeStar::create(V, hk);
                                const Form x = test::random_form(V);
                                const Form ya = (*a)(x);
                                const std::string what = std::string(list[ci].name) + " order " +
                                                         std::to_string(order) + " n=" + std::to_string(n) + " " +
                                                         a->name();
                                EXPECT_LT(test::diff_max(ya, (*b)(x)), 1e-9 * ya.norm_max()) << what;
                                // The transpose.
                                const Form w = test::random_form(a->range());
                                Form ta = V->zeros(), tb = V->zeros();
                                a->apply_transpose(w, ta);
                                b->apply_transpose(w, tb);
                                EXPECT_LT(test::diff_max(ta, tb), 1e-9 * ta.norm_max()) << what;
                            }
                    }
}

// The matrix-free Galerkin star (HodgeOptions::matrix_free) against the
// assembled one: both directions, the transpose, the natural-data columns,
// assembly, a material; orders 2, 4 and 6 on rectilinear and mapped grids,
// periodic and bounded, primal and dual sources, every degree.
TEST(MgdFastPaths, MatrixFreeMatchesAssembled)
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    for (int order : {2, 4, 6})
        for (int n = 1; n <= 3; ++n)
            for (int geo = 0; geo < 4; ++geo)
                for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                    if (n == 3 && (order == 6 || geo == 2 || (order == 4 && geo != 0))) continue; // cost
                    if (geo == 3 && n == 1) continue;
                    const int sw = order + 1;
                    // Every rank holds at least sw cells along each axis.
                    const PetscInt N = std::max<PetscInt>(order + 2, (n == 1 ? size : (size > 1 ? 2 : 1)) * sw);
                    std::shared_ptr<const DiscreteManifold> M;
                    const bool periodic = geo == 0 || geo == 2;
                    if (geo < 2)
                        M = test::make_box_manifold(n, {N, N + 1, N}, {1.3, 0.8, 1.1},
                                                    {periodic, periodic, periodic}, m, sw);
                    else if (geo == 2)
                        M = analytic_manifold(n, {true, true, true}, [&](auto& o) {
                            const Perturbed pm{n, 0.06};
                            o.map = pm.map();
                            o.jacobian = pm.jacobian();
                        }, {N, N, N}, m, sw);
                    else
                        M = analytic_manifold(n, {false, false, false}, [&](auto& o) {
                            annulus(n, o);
                            o.map = polar(n);
                        }, {N, N, N}, m, sw);
                    const Complex host = m == GridMapping::straight_on_primal() ? Complex::Primal : Complex::Dual;
                    for (int k = 0; k <= n; ++k)
                        for (bool with_material : {false, true}) {
                            if (with_material && (k != 0 || geo != 3)) continue;
                            const std::string what = "order " + std::to_string(order) + " n=" + std::to_string(n) +
                                                     " geometry " + std::to_string(geo) +
                                                     (host == Complex::Primal ? " primal" : " dual") +
                                                     " k=" + std::to_string(k) + (with_material ? " material" : "");
                            HodgeOptions h = HodgeOptions::mgd(order);
                            for (auto& sf : h.sparse_from) sf = host;
                            h.inverse_solver.rtol = 1e-14;
                            HodgeOptions hf = h;
                            hf.matrix_free = true;
                            MaterialPtr w;
                            if (with_material)
                                w = Material::from_function(M->geometry().shared_from_this(),
                                                            [](std::span<const Real> x, std::span<Real> v) {
                                                                v[0] = 1.5 + 0.5 * std::sin(3 * x[0]);
                                                            });
                            const auto V = M->space(k, Orientation::Straight);
                            const auto A = HodgeStar::create(V, h, w), F = HodgeStar::create(V, hf, w);
                            const FormFunction g = [](std::span<const Real> x, std::span<Scalar> v) {
                                for (auto& e : v) e = std::cos(x[0] + 2 * x[x.size() - 1]);
                            };
                            Form x = V->from_function(g, test::components_kind(*V));
                            if (!periodic && host == Complex::Dual)
                                x.set_boundary_values(BoundaryRegion::all(), g, test::components_kind(*V), Quadrature{6});
                            const Form ya = (*A)(x), yf = (*F)(x);
                            EXPECT_LT(test::diff_max(ya, yf), 1e-12 * ya.norm_max()) << what;
                            const Form r = test::random_form(A->range());
                            Form ta = V->zeros(), tf = V->zeros();
                            A->apply_transpose(r, ta);
                            F->apply_transpose(r, tf);
                            EXPECT_LT(test::diff_max(ta, tf), 1e-12 * ta.norm_max()) << what;
                            Mat Ma = A->assemble(MATAIJ), Mf = F->assemble(MATAIJ);
                            EXPECT_LT(mat_diff(Ma, Mf), 1e-14) << what;
                            MatDestroy(&Ma);
                            MatDestroy(&Mf);
                            // The inverse direction (CG on the kernel unless the exact
                            // tensor solve applies).
                            if (n == 3) continue; // cost
                            const MaterialPtr wr = w ? w->reciprocal() : nullptr;
                            const auto Ai = HodgeStar::create(A->range(), h, wr), Fi = HodgeStar::create(A->range(), hf, wr);
                            const Form za = (*Ai)(ya), zf = (*Fi)(ya);
                            EXPECT_LT(test::diff_max(za, zf), 1e-9 * za.norm_max()) << what;
                        }
                }
}

// The matrix-free star needs ghost layers that cover the basis functions
// of the owned cells (here periodic images), and the Galerkin scheme.
TEST(MgdFastPaths, MatrixFreeErrors)
{
    const auto M = test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {true, true, true},
                                           GridMapping::straight_on_primal(), 1);
    HodgeOptions h = HodgeOptions::mgd(4);
    h.matrix_free = true;
    EXPECT_THROW((void)HodgeStar::create(M->space(1, Orientation::Straight), h), TypeError);
    HodgeOptions d = HodgeOptions::high_order(4);
    d.matrix_free = true;
    EXPECT_THROW((void)HodgeStar::create(M->space(1, Orientation::Straight), d), TypeError);
}

// tensor_solvable (the tensor solves need no messages): true on one rank
// in every dimension (DMStag leaves the rank counts of missing axes
// unset), false once an axis is split.
TEST(MgdFastPaths, TensorSolvableOnOneRank)
{
    const auto list = cases();
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    for (int n = 1; n <= 3; ++n) {
        const auto M = list[0].make(n, GridMapping::straight_on_primal(), 8);
        const auto V = M->space(0, Orientation::Straight);
        PetscInt r[3] = {1, 1, 1};
        DMStagGetNumRanks(V->dm(), &r[0], n > 1 ? &r[1] : nullptr, n > 2 ? &r[2] : nullptr);
        bool one = true;
        for (int a = 0; a < n; ++a) one = one && r[a] == 1;
        EXPECT_EQ(detail::tensor_solvable(*V), one) << "n=" << n;
        if (size == 1) EXPECT_TRUE(detail::tensor_solvable(*V)) << "n=" << n;
    }
}

// The 1D factors of the tensor-product solves: band storage, a band that
// wraps around the corners (periodic: band plus dense border) and dense,
// against a dense solve, both orientations.
TEST(MgdFastPaths, AxisFactorSolves)
{
    for (int n : {6, 40, 97})
        for (int kl : {1, 3})
            for (int ku : {0, 2, 5})
                for (bool wraps : {false, true}) {
                    std::vector<Real> a(static_cast<std::size_t>(n * n), 0);
                    unsigned seed = 7u * n + 3u * kl + ku + (wraps ? 1000u : 0u);
                    auto rnd = [&] {
                        seed = seed * 1103515245u + 12345u;
                        return static_cast<Real>((seed >> 8) % 2001) / 1000 - 1;
                    };
                    for (int i = 0; i < n; ++i)
                        for (int d = -kl; d <= ku; ++d) {
                            int j = i + d;
                            if (j < 0 || j >= n) {
                                if (!wraps) continue;
                                j = (j + n) % n;
                            }
                            a[static_cast<std::size_t>(i * n + j)] += d == 0 ? 4 + rnd() : rnd();
                        }
                    const detail::AxisFactor f(n, a);
                    // Ten interleaved lines: eight solved together, two alone.
                    const int L = 10;
                    std::vector<Real> x(static_cast<std::size_t>(L * n)), work;
                    std::vector<std::ptrdiff_t> starts;
                    for (int l = 0; l < L; ++l) starts.push_back(l);
                    for (bool transpose : {false, true}) {
                        std::vector<Real> b(x.size());
                        for (auto& v : b) v = rnd();
                        x = b;
                        f.solve(x.data(), starts, L, transpose, work);
                        Real err = 0;
                        for (int l = 0; l < L; ++l)
                            for (int i = 0; i < n; ++i) {
                                Real r = -b[static_cast<std::size_t>(L * i + l)];
                                for (int j = 0; j < n; ++j)
                                    r += (transpose ? a[static_cast<std::size_t>(j * n + i)] : a[static_cast<std::size_t>(i * n + j)]) *
                                         x[static_cast<std::size_t>(L * j + l)];
                                err = std::max(err, std::abs(r));
                            }
                        EXPECT_LT(err, 1e-12) << "n=" << n << " kl=" << kl << " ku=" << ku << " wraps=" << wraps
                                              << " transpose=" << transpose;
                    }
                }
}

// The tensor-product solve on grids split between ranks (pencils swapped
// along the lines of split axes): with random banded 1D factors (wrapped
// on periodic axes), A x = b for x the solve of b, also transposed, where
// A is the Kronecker product assembled with global indices. 1D to 3D,
// periodic and bounded, unequal cell counts per axis, 0- and 1-forms.
TEST(MgdFastPaths, DistributedTensorSolve)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (int k : {0, 1}) {
                const std::array<PetscInt, 3> cells{9, 8, 7};
                const auto M = test::make_box_manifold(n, cells, {1, 1, 1}, {periodic, periodic, periodic});
                const auto V = M->space(k, Orientation::Straight);
                const unsigned all = (1u << n) - 1u;
                unsigned seed = 17u * n + (periodic ? 5u : 0u) + 3u * k;
                auto rnd = [&] {
                    seed = seed * 1103515245u + 12345u;
                    return static_cast<Real>((seed >> 8) % 2001) / 1000 - 1;
                };
                // Row-major 1D factors per axis and kind (0: edges, 1: vertices).
                std::vector<Real> a1[3][2];
                int sz[3][2] = {};
                std::shared_ptr<const detail::AxisFactor> f[3][2];
                for (int a = 0; a < n; ++a)
                    for (int v = 0; v < 2; ++v) {
                        const int m = static_cast<int>(cells[static_cast<std::size_t>(a)]) + (v && !periodic ? 1 : 0);
                        sz[a][v] = m;
                        std::vector<Real>& A = a1[a][v];
                        A.assign(static_cast<std::size_t>(m * m), 0);
                        for (int i = 0; i < m; ++i)
                            for (int d = -2; d <= 1; ++d) {
                                int j = i + d;
                                if (j < 0 || j >= m) {
                                    if (!periodic) continue;
                                    j = (j + m) % m;
                                }
                                A[static_cast<std::size_t>(i * m + j)] += d == 0 ? 5 + rnd() : rnd();
                            }
                        f[a][v] = std::make_shared<const detail::AxisFactor>(m, A);
                    }
                std::vector<detail::TensorBlock> blocks;
                for (unsigned S = 0; S <= all; ++S) {
                    if (std::popcount(S) != k) continue;
                    detail::TensorBlock b;
                    b.axes = S;
                    b.scale = 1.7;
                    for (int a = 0; a < n; ++a) b.factor[static_cast<std::size_t>(a)] = f[a][((S >> a) & 1u) ? 0 : 1];
                    blocks.push_back(b);
                }
                const detail::TensorSolve T(V, V, blocks, "test_solve");
                // A = scale * kron(A_a), assembled with global indices.
                const stag::detail::GlobalIndex gi(V->dm());
                std::vector<PetscInt> ri, ci;
                std::vector<PetscScalar> vals;
                for (const auto& b : blocks) {
                    const auto box = stag::detail::owned_cells(V->dm(), b.axes);
                    int m[3] = {1, 1, 1}, v[3] = {0, 0, 0};
                    for (int a = 0; a < n; ++a) {
                        v[a] = ((b.axes >> a) & 1u) ? 0 : 1;
                        m[a] = sz[a][v[a]];
                    }
                    auto e1 = [&](int a, int i, int j) {
                        return a < n ? a1[a][v[a]][static_cast<std::size_t>(i * m[a] + j)] : Real(i == j);
                    };
                    for (int r2 = box.lo[2]; r2 < (n > 2 ? box.hi[2] : 1); ++r2)
                        for (int r1 = box.lo[1]; r1 < (n > 1 ? box.hi[1] : 1); ++r1)
                            for (int r0 = box.lo[0]; r0 < box.hi[0]; ++r0)
                                for (int c2 = 0; c2 < m[2]; ++c2)
                                    for (int c1 = 0; c1 < m[1]; ++c1)
                                        for (int c0 = 0; c0 < m[0]; ++c0) {
                                            const Real w = b.scale * e1(0, r0, c0) * e1(1, r1, c1) * e1(2, r2, c2);
                                            if (w == 0) continue;
                                            ri.push_back(gi(b.axes, r0, r1, r2, 0));
                                            ci.push_back(gi(b.axes, c0, c1, c2, 0));
                                            vals.push_back(w);
                                        }
                }
                Mat A;
                PetscInt nl = 0;
                VecGetLocalSize(V->zeros().global_vec(), &nl);
                MatCreate(PETSC_COMM_WORLD, &A);
                MatSetSizes(A, nl, nl, PETSC_DETERMINE, PETSC_DETERMINE);
                MatSetType(A, MATAIJ);
                MatSetPreallocationCOO(A, static_cast<PetscCount>(ri.size()), ri.data(), ci.data());
                MatSetValuesCOO(A, vals.data(), INSERT_VALUES);
                const std::string what = "n=" + std::to_string(n) + (periodic ? " periodic" : " bounded") +
                                         " k=" + std::to_string(k);
                const Form rhs = test::random_form(V);
                for (bool transpose : {false, true}) {
                    Form x = V->zeros(), r = V->zeros();
                    if (transpose)
                        T.apply_transpose(rhs, x);
                    else
                        T.apply(rhs, x);
                    if (transpose)
                        MatMultTranspose(A, x.global_vec(), r.global_vec());
                    else
                        MatMult(A, x.global_vec(), r.global_vec());
                    VecAXPY(r.global_vec(), -1, rhs.global_vec());
                    EXPECT_LT(r.norm_max(), 1e-12 * rhs.norm_max()) << what << (transpose ? " transpose" : "");
                }
                MatDestroy(&A);
            }
}

// The preconditioner of the Galerkin mass matrices where they are no tensor
// products (HodgeStar::mass_approximate_inverse(), used by default): the
// inverse star with it against Jacobi-preconditioned CG, and its transpose;
// on a periodic wavy map and an annulus, both complexes, with a material,
// assembled and matrix free, on 1, 2 and 4 ranks.
TEST(MgdFastPaths, MappedInverseMatchesJacobi)
{
    const auto list = cases();
    for (int order : {2, 4})
        for (std::size_t ci : {std::size_t{4}, std::size_t{5}})
            for (int n = 2; n <= 3; ++n)
                for (Complex host : {Complex::Primal, Complex::Dual}) {
                    if (n == 3 && host == Complex::Dual) continue; // cost
                    const auto M = list[ci].make(n, GridMapping::straight_on_primal(), order + 2);
                    const auto w = Material::from_function(
                        M->geometry_ptr(), [](std::span<const Real> x, std::span<Real> v) { v[0] = 2 + std::sin(3 * x[0]); });
                    for (int k = 0; k <= n; ++k) {
                        HodgeOptions h = HodgeOptions::mgd(order);
                        for (auto& s : h.sparse_from) s = host;
                        HodgeOptions hj = h;
                        hj.inverse_solver.pc_type = PCJACOBI;
                        hj.inverse_solver.rtol = 1e-14;
                        const auto V = M->space(k, host == Complex::Primal ? Orientation::Twisted : Orientation::Straight);
                        const MaterialPtr m = k == 1 ? w : nullptr;
                        const auto a = HodgeStar::create(V, h, m), b = HodgeStar::create(V, hj, m);
                        const std::string what = std::string(list[ci].name) + " order " + std::to_string(order) +
                                                 " n=" + std::to_string(n) + " " + a->name();
                        ASSERT_FALSE(a->is_sparse()) << what;
                        const Form x = test::random_form(V), y = (*a)(x);
                        EXPECT_LT(test::diff_max(y, (*b)(x)), 1e-9 * y.norm_max()) << what;
                        const Form z = test::random_form(a->range());
                        Form ta = V->zeros(), tb = V->zeros();
                        a->apply_transpose(z, ta);
                        b->apply_transpose(z, tb);
                        EXPECT_LT(test::diff_max(ta, tb), 1e-9 * ta.norm_max()) << what;
                    }
                }
}

// CG iterations for P M P + I - P (essential walls) and for M: one with the
// approximate inverse on a box, whose matrices are tensor products, and
// several times fewer than with Jacobi on an annulus, not growing with the
// grid.
TEST(MgdFastPaths, ApproximateInverseIterations)
{
    const auto list = cases();
    for (int order : {2, 4})
        for (bool annulus : {false, true})
            for (bool walls : {false, true}) {
                int last = 0;
                for (PetscInt N : {8, 12}) {
                    const auto M = list[annulus ? 5 : 1].make(2, GridMapping::straight_on_primal(), N);
                    const auto V = M->space(1, Orientation::Straight);
                    const auto star = std::dynamic_pointer_cast<const HodgeStar>(
                        HodgeStar::create(V, HodgeOptions::mgd(order)));
                    ASSERT_TRUE(star);
                    std::vector<BoundaryRegion> faces;
                    if (walls) faces = {BoundaryRegion::face(0, Side::Low), BoundaryRegion::face(1, Side::High)};
                    const OpPtr near = star->mass_approximate_inverse(faces);
                    ASSERT_TRUE(near);
                    // M on V, without the signs of the star.
                    Form s = V->zeros();
                    Vec v = TopologicalPairing::signs(*V);
                    VecCopy(v, s.global_vec());
                    VecDestroy(&v);
                    const OpPtr back = layout_identity(star->range(), V);
                    OpPtr A = diagonal(std::move(s)) * back * OpPtr(star);
                    if (walls) {
                        const OpPtr P = boundary_projection(V, faces);
                        A = P * A * P + (identity(V) - P);
                    }
                    const OpPtr B = near * layout_identity(V, star->range());
                    // Symmetric and positive.
                    const Form p = test::random_form(V), q = test::random_form(V);
                    PetscScalar pq = 0, qp = 0, pp = 0;
                    VecDot(p.global_vec(), (*B)(q).global_vec(), &pq);
                    VecDot(q.global_vec(), (*B)(p).global_vec(), &qp);
                    VecDot(p.global_vec(), (*B)(p).global_vec(), &pp);
                    EXPECT_NEAR(pq, qp, 1e-12 * pp);
                    EXPECT_GT(pp, 0);
                    // A right-hand side that is zero in the walls, as the projected systems have.
                    Form f = test::random_form(V);
                    if (walls) f = (*boundary_projection(V, faces))(f);
                    LinearSolverOptions o;
                    o.ksp_type = KSPCG;
                    o.rtol = 1e-10;
                    o.strategy = SolverStrategy::Krylov;
                    auto iterations = [&](bool tensor) {
                        auto problem = LinearProblem::create(A, f);
                        LinearSolverOptions oo = o;
                        if (tensor)
                            problem->set_approximate_inverse(B);
                        else
                            oo.pc_type = PCJACOBI;
                        LinearSolver solver(PETSC_COMM_WORLD, oo);
                        solver.set_problem(std::move(problem));
                        Form u = V->zeros();
                        const int it = solver.solve(f, u).iterations;
                        Form r = (*A)(u);
                        VecAXPY(r.global_vec(), -1, f.global_vec());
                        EXPECT_LT(r.norm2(), 1e-8 * f.norm2());
                        return it;
                    };
                    const int with = iterations(true), jacobi = iterations(false);
                    const std::string what = "order " + std::to_string(order) + (annulus ? " annulus" : " box") +
                                             (walls ? " walls" : "") + " N=" + std::to_string(N);
                    if (annulus) {
                        EXPECT_LE(2 * with, jacobi) << what << ": " << with << " against " << jacobi;
                        if (last > 0) EXPECT_LE(with, last + 1) << what;
                    } else {
                        EXPECT_LE(with, 2) << what;
                    }
                    last = with;
                }
            }
}

// Where there is no approximate inverse, and what it refuses.
TEST(MgdFastPaths, ApproximateInverseLimits)
{
    const auto M = test::make_manifold(2, 12, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 4);
    const auto V = M->space(1, Orientation::Straight);
    auto make = [&](const HodgeOptions& o) {
        return std::dynamic_pointer_cast<const HodgeStar>(HodgeStar::create(V, o));
    };
    EXPECT_FALSE(make(HodgeOptions::discrete_geometric())->mass_approximate_inverse());
    EXPECT_FALSE(make(HodgeOptions::metric_averaged())->mass_approximate_inverse());
    HodgeOptions dual = HodgeOptions::mgd(4);
    for (auto& s : dual.sparse_from) s = Complex::Dual;
    EXPECT_TRUE(make(dual)->mass_approximate_inverse());
    EXPECT_THROW((void)make(dual)->mass_approximate_inverse({BoundaryRegion::all()}), TypeError);
    EXPECT_THROW((void)make(HodgeOptions::mgd(4))->mass_approximate_inverse({BoundaryRegion::label("wall", 1)}), TypeError);
    // The approximate inverse replaces the other preconditioners.
    KSPOptions k;
    k.approximate_inverse = identity(V);
    k.pc_type = PCJACOBI;
    EXPECT_THROW((void)inverse(HodgeStar::create(M->space(1, Orientation::Twisted), HodgeOptions::mgd(4)), k), TypeError);
}
