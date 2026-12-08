// Full symmetric tensor materials: validation, the coefficient matrix,
// exactness of the Galerkin, discrete geometric and metric-averaged stars
// under an affine change of variables, and saving to a checkpoint.

#include <array>
#include <cmath>
#include <string>

#include "common.hpp"
#include "mapped_common.hpp"

using namespace declib;
using namespace declib::test::mapped;

namespace {

// A non-orthogonal affine map x = A xi.
const Real Amat[3][3] = {{1.0, 0.3, -0.2}, {0.1, 0.9, 0.25}, {-0.15, 0.2, 1.1}};

MapFunction affine(int n)
{
    return per_point(n, [n](const Real* xi, Real* x) {
        for (int a = 0; a < n; ++a) {
            x[a] = 0;
            for (int b = 0; b < n; ++b) x[a] += Amat[a][b] * xi[b];
        }
    }, n);
}

// The upper triangle, row by row, of the tensor that turns the star of the
// reference box into the star of the image of the affine map:
// |det A| A^{-1} A^{-T} on the 1-form proxy, A^T A / |det A| on the flux
// proxy (Piola transforms of the vector proxies).
std::vector<Real> pulled_back_tensor(int n, bool one_form_proxy)
{
    Real A[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, Ai[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) A[a * n + b] = Amat[a][b];
    Real det = 0;
    if (n == 2) {
        det = A[0] * A[3] - A[1] * A[2];
        Ai[0] = A[3] / det;
        Ai[1] = -A[1] / det;
        Ai[2] = -A[2] / det;
        Ai[3] = A[0] / det;
    } else {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                const int i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
                Ai[j * 3 + i] = A[i1 * 3 + j1] * A[i2 * 3 + j2] - A[i1 * 3 + j2] * A[i2 * 3 + j1];
            }
        det = A[0] * Ai[0] + A[1] * Ai[3] + A[2] * Ai[6];
        for (auto& v : Ai) v /= det;
    }
    std::vector<Real> K;
    for (int a = 0; a < n; ++a)
        for (int b = a; b < n; ++b) {
            Real s = 0;
            for (int m = 0; m < n; ++m)
                s += one_form_proxy ? Ai[a * n + m] * Ai[b * n + m] * std::abs(det)
                                    : A[m * n + a] * A[m * n + b] / std::abs(det);
            K.push_back(s);
        }
    return K;
}

Real rel_diff(const Form& a, const Form& b)
{
    return test::diff_max(a, b) / std::max(b.norm_max(), Real(1e-300));
}

} // namespace

TEST(TensorMaterial, ComponentsAndMatrix)
{
    const auto M2 = test::make_manifold(2, 4, true);
    const auto M3 = test::make_manifold(3, 4, true);
    auto vals = [](std::vector<Real> v) {
        return [v](std::span<const Real>, std::span<Real> out) {
            for (std::size_t c = 0; c < out.size(); ++c) out[c] = v[c];
        };
    };
    const auto full2 = Material::from_function(M2->geometry_ptr(), vals({2, 1, 3}), 3);
    EXPECT_TRUE(full2->is_full_tensor());
    EXPECT_TRUE(full2->is_tensor());
    EXPECT_EQ(full2->components(), 3);
    EXPECT_EQ(Material::full_tensor_components(3), 6);
    EXPECT_TRUE(Material::from_function(M3->geometry_ptr(), vals({3, 1, 0, 3, 1, 3}), 6)->is_full_tensor());
    EXPECT_FALSE(Material::from_function(M3->geometry_ptr(), vals({1, 2, 3}), 3)->is_full_tensor());
    EXPECT_THROW((void)Material::from_function(M2->geometry_ptr(), vals({1, 2, 3, 4}), 4), TypeError);
    EXPECT_THROW((void)Material::from_function(M3->geometry_ptr(), vals({1, 2, 3, 4}), 4), TypeError);

    const std::array<Real, 2> x{0.3, 0.4};
    std::array<Real, 4> K{};
    full2->matrix_at(x, K);
    EXPECT_EQ(K, (std::array<Real, 4>{2, 1, 1, 3}));
    full2->reciprocal()->matrix_at(x, K);
    for (int i = 0; i < 4; ++i) EXPECT_NEAR(K[i], (std::array<Real, 4>{0.6, -0.2, -0.2, 0.4})[i], 1e-15);
    Material::constant(M2->geometry_ptr(), 2.5)->reciprocal()->matrix_at(x, K);
    EXPECT_EQ(K, (std::array<Real, 4>{0.4, 0, 0, 0.4}));
    Material::from_function(M2->geometry_ptr(), vals({2, 5}), 2)->matrix_at(x, K);
    EXPECT_EQ(K, (std::array<Real, 4>{2, 0, 0, 5}));
    std::array<Real, 9> K3{};
    const std::array<Real, 3> x3{0.1, 0.2, 0.3};
    const auto full3 = Material::from_function(M3->geometry_ptr(), vals({3, 1, 0.5, 4, -1, 5}), 6);
    std::array<Real, 9> Ki{};
    full3->matrix_at(x3, K3);
    full3->reciprocal()->matrix_at(x3, Ki);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Real s = 0;
            for (int m = 0; m < 3; ++m) s += K3[i * 3 + m] * Ki[m * 3 + j];
            EXPECT_NEAR(s, i == j ? 1 : 0, 1e-14);
        }
    // Indefinite and non-finite tensors are refused when evaluated.
    const auto bad = Material::from_function(M2->geometry_ptr(), vals({1, 2, 1}), 3);
    EXPECT_THROW(bad->matrix_at(x, K), Error);
    EXPECT_THROW(Material::from_function(M2->geometry_ptr(), vals({1, NAN, 1}), 3)->matrix_at(x, K), Error);
    EXPECT_THROW((void)HodgeStar::create(M2->space(1, Orientation::Straight), HodgeScheme::MetricAveraged, bad),
                 Error);
}

// The diagonal star cannot carry a full tensor, and a full tensor needs a
// degree with a vector proxy, like a diagonal one.
TEST(TensorMaterial, Errors)
{
    const auto M = test::make_manifold(2, 6, false);
    const auto full = Material::from_function(M->geometry_ptr(), [](std::span<const Real>, std::span<Real> v) {
        v[0] = 2;
        v[1] = 0.5;
        v[2] = 1;
    }, 3);
    EXPECT_THROW((void)HodgeStar::create(M->space(1, Orientation::Straight), HodgeScheme::Diagonal, full),
                 TypeError);
    EXPECT_THROW((void)full->pair_weights(1, Complex::Primal), TypeError);
    for (auto s : {HodgeScheme::Galerkin, HodgeScheme::DiscreteGeometric, HodgeScheme::MetricAveraged}) {
        EXPECT_THROW((void)HodgeStar::create(M->space(0, Orientation::Straight), s, full), TypeError);
        EXPECT_NO_THROW((void)HodgeStar::create(M->space(1, Orientation::Straight), s, full));
    }
}

// On the reference box with the pulled-back tensor each scheme gives the
// star of the (non-orthogonal) image of an affine map exactly, on periodic
// and bounded grids, both orientations and both readings. Twisted sources
// are the inverse direction, which inverts the star of the reciprocal: the
// matrix inverse of the tensor.
TEST(TensorMaterial, AffineChangeOfVariables)
{
    for (auto scheme : {HodgeScheme::MetricAveraged, HodgeScheme::DiscreteGeometric, HodgeScheme::Galerkin})
        for (int n = 2; n <= 3; ++n)
            for (bool periodic : {true, false}) {
                const std::array<bool, 3> per{periodic, periodic, periodic};
                const auto R = analytic_manifold(n, per, [n](auto& o) {
                    o.map = identity(n);
                    o.orthogonal = true;
                });
                const auto X = analytic_manifold(n, per, [n](auto& o) { o.map = affine(n); });
                const auto geo = R->geometry().shared_from_this();
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 1; k < n; ++k) {
                        const bool straight = o == Orientation::Straight;
                        const int ds = straight ? k : n - k;
                        const auto sx = HodgeStar::create(X->space(k, o), scheme);
                        const Form ax = test::random_form(sx->domain());
                        const Form yx = (*sx)(ax);
                        for (FieldKind reading : {FieldKind::OneForm, FieldKind::NMinusOneForm}) {
                            if (ds != (reading == FieldKind::OneForm ? 1 : n - 1)) continue;
                            const bool one_form_proxy = straight == (reading == FieldKind::OneForm);
                            MaterialOptions mo;
                            mo.reading = reading;
                            const std::vector<Real> K = pulled_back_tensor(n, one_form_proxy);
                            const auto mat = Material::from_function(
                                geo, [K](std::span<const Real>, std::span<Real> v) {
                                    for (std::size_t c = 0; c < v.size(); ++c) v[c] = K[c];
                                }, static_cast<int>(K.size()), mo);
                            const auto sr = HodgeStar::create(R->space(k, o), scheme, mat);
                            Form ar = sr->domain()->zeros();
                            VecCopy(ax.global_vec(), ar.global_vec());
                            const Form yr = (*sr)(ar);
                            Form d = yr.space().zeros();
                            VecCopy(yx.global_vec(), d.global_vec());
                            EXPECT_LT(rel_diff(yr, d), 1e-10)
                                << static_cast<int>(scheme) << " n=" << n << (periodic ? " periodic" : " bounded")
                                << (straight ? " straight" : " twisted") << " k=" << k << " " << mat->name();
                        }
                    }
            }
}

// A piecewise-constant full tensor saved with cell_values() and read back
// gives the same star, here the metric-averaged star of a rectilinear grid
// (the off-diagonal entries make it non-diagonal).
TEST(TensorMaterial, Checkpoint)
{
    if (!CheckpointFile::available()) GTEST_SKIP() << "built without HDF5";
    auto f = [](std::span<const Real> x, std::span<Real> v) {
        const bool left = x[0] < 0.5;
        v[0] = left ? 2 : 5;
        v[1] = left ? 0.5 : -1;
        v[2] = left ? 1 : 3;
    };
    for (int n : {2, 3}) {
        const auto M = test::make_manifold(n, 6, false);
        auto g = [f, n](std::span<const Real> x, std::span<Real> v) {
            if (n == 2) return f(x, v);
            std::array<Real, 3> t{};
            f(x, t);
            v[0] = t[0];
            v[1] = t[1];
            v[2] = 0.2;
            v[3] = t[2];
            v[4] = 0.1;
            v[5] = 2;
        };
        const auto w = Material::from_cells(M->geometry_ptr(), g, Material::full_tensor_components(n));
        const std::string file_name = "tensor_material_test.h5";
        {
            auto file = CheckpointFile::open(PETSC_COMM_WORLD, file_name, FileMode::Write);
            file->save(*M, "mesh");
            file->save(w->cell_values(*M), "K");
            file->close();
        }
        auto file = CheckpointFile::open(PETSC_COMM_WORLD, file_name, FileMode::Read);
        const auto w2 = Material::from_checkpoint(M->geometry_ptr(), *file, "K");
        file->close();
        EXPECT_TRUE(w2->is_full_tensor());
        EXPECT_TRUE(w2->is_piecewise_constant());
        for (auto o : {Orientation::Straight, Orientation::Twisted}) {
            // The straight form of the pair is the 1-form of the reading.
            const auto V = M->space(o == Orientation::Straight ? 1 : n - 1, o);
            const Form x = test::random_form(V);
            const Form y1 = (*HodgeStar::create(V, HodgeScheme::MetricAveraged, w))(x);
            const Form y2 = (*HodgeStar::create(V, HodgeScheme::MetricAveraged, w2))(x);
            EXPECT_LT(rel_diff(y2, y1), 1e-13) << "n=" << n;
            // Non-diagonal: differs from the star of the diagonal part.
            auto gd = [g](std::span<const Real> x0, std::span<Real> v) {
                std::array<Real, 6> t{};
                g(x0, std::span<Real>(t.data(), v.size() == 2 ? 3 : 6));
                if (v.size() == 2) {
                    v[0] = t[0];
                    v[1] = t[2];
                } else {
                    v[0] = t[0];
                    v[1] = t[3];
                    v[2] = t[5];
                }
            };
            const auto wd = Material::from_cells(M->geometry_ptr(), gd, n);
            const Form y3 = (*HodgeStar::create(V, HodgeScheme::MetricAveraged, wd))(x);
            EXPECT_GT(rel_diff(y3, y1), 1e-3) << "n=" << n;
        }
    }
}
