// Pointwise algebra and special functions on 0-forms and n-forms.
#include "operator_contract.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};
const Orientation orientations[] = {Orientation::Straight, Orientation::Twisted};

std::string label(int n, const GridMapping& m, bool periodic, int k, Orientation o)
{
    return std::to_string(n) + "D " + test::mapping_name(m) + (periodic ? " periodic" : " bounded") + " k=" +
           std::to_string(k) + (o == Orientation::Straight ? " straight" : " twisted");
}

std::vector<Scalar> values(const Form& f)
{
    PetscInt len;
    const PetscScalar* a;
    VecGetLocalSize(f.global_vec(), &len);
    VecGetArrayRead(f.global_vec(), &a);
    std::vector<Scalar> v(a, a + len);
    VecRestoreArrayRead(f.global_vec(), &a);
    return v;
}

// A form whose values (0-forms) or densities (n-forms) are uniform random
// numbers in [lo, hi], with a new seed at every call.
Form random_density(const SpacePtr& V, Real lo, Real hi)
{
    static unsigned long seed = 1;
    Form r = V->zeros();
    PetscRandom rnd;
    PetscRandomCreate(PETSC_COMM_WORLD, &rnd);
    PetscRandomSetInterval(rnd, lo, hi);
    PetscRandomSetSeed(rnd, ++seed);
    PetscRandomSeed(rnd);
    VecSetRandom(r.global_vec(), rnd);
    PetscRandomDestroy(&rnd);
    const Form m = pointwise::cell_measures(V);
    VecPointwiseMult(r.global_vec(), r.global_vec(), m.global_vec());
    return r;
}

// Max over the owned values of |got - m f(x / m)|, relative to the largest
// expected value.
template <class F>
Real unary_error(const Form& got, const Form& x, F f)
{
    const auto g = values(got), xv = values(x), m = values(pointwise::cell_measures(x.space_ptr()));
    Real err = 0, scale = 1;
    for (std::size_t i = 0; i < g.size(); ++i) {
        const Scalar want = m[i] * f(xv[i] / m[i]);
        err = std::max(err, std::abs(g[i] - want));
        scale = std::max(scale, std::abs(want));
    }
    Real out;
    MPI_Allreduce(&err, &out, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
    Real s;
    MPI_Allreduce(&scale, &s, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
    return out / s;
}

template <class G>
Real binary_error(const Form& got, const Form& x, const Form& y, G g)
{
    const auto r = values(got), xv = values(x), yv = values(y), m = values(pointwise::cell_measures(x.space_ptr()));
    Real err = 0, scale = 1;
    for (std::size_t i = 0; i < r.size(); ++i) {
        const Scalar want = m[i] * g(xv[i] / m[i], yv[i] / m[i]);
        err = std::max(err, std::abs(r[i] - want));
        scale = std::max(scale, std::abs(want));
    }
    Real out, s;
    MPI_Allreduce(&err, &out, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
    MPI_Allreduce(&scale, &s, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
    return out / s;
}

// Every space with pointwise values: 0-forms and n-forms of both
// orientations, plus a vector-valued 0-form.
template <class Body>
void for_each_space(Body body, Real L = 1)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m, L);
                for (int k : {0, n})
                    for (Orientation o : orientations) body(M->space(k, o), label(n, m, periodic, k, o));
                body(M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)}),
                     label(n, m, periodic, 0, Orientation::Straight) + " tangent-valued");
            }
}

constexpr Real tol = 1e-13;

} // namespace

TEST(Pointwise, CellMeasures)
{
    // The measures of an n-form sum to the volume of the domain (half and
    // quarter dual cells at the boundary included); a 0-form has ones.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const Real L = 1.5;
                const auto M = test::make_manifold(n, 4, periodic, m, L);
                for (Orientation o : orientations) {
                    Real s;
                    const Form mn = pointwise::cell_measures(M->space(n, o));
                    VecSum(mn.global_vec(), &s);
                    EXPECT_NEAR(s, std::pow(L, n), 1e-12) << label(n, m, periodic, n, o);
                    Real lo;
                    VecMin(mn.global_vec(), nullptr, &lo);
                    EXPECT_GT(lo, 0) << label(n, m, periodic, n, o);
                    const Form m0 = pointwise::cell_measures(M->space(0, o));
                    Real a, b;
                    VecMin(m0.global_vec(), nullptr, &a);
                    VecMax(m0.global_vec(), nullptr, &b);
                    EXPECT_EQ(a, 1);
                    EXPECT_EQ(b, 1);
                    // constant() is the de Rham map of the constant.
                    const Form c = pointwise::constant(M->space(n, o), 2.5);
                    const Form want = M->space(n, o)->from_function(
                        [](std::span<const Real>, std::span<Scalar> v) { v[0] = 2.5; });
                    EXPECT_LT(test::diff_max(c, want), 1e-12) << label(n, m, periodic, n, o);
                }
            }
}

TEST(Pointwise, UnaryFunctionsMatchScalarFunctions)
{
    for_each_space([](const SpacePtr& V, const std::string& what) {
        const Form x = random_density(V, 0.1, 0.9);
        EXPECT_LT(unary_error(pointwise::exp(x), x, [](Real u) { return std::exp(u); }), tol) << what << " exp";
        EXPECT_LT(unary_error(pointwise::log(x), x, [](Real u) { return std::log(u); }), tol) << what << " log";
        EXPECT_LT(unary_error(pointwise::sqrt(x), x, [](Real u) { return std::sqrt(u); }), tol) << what << " sqrt";
        EXPECT_LT(unary_error(pointwise::sin(x), x, [](Real u) { return std::sin(u); }), tol) << what << " sin";
        EXPECT_LT(unary_error(pointwise::cos(x), x, [](Real u) { return std::cos(u); }), tol) << what << " cos";
        EXPECT_LT(unary_error(pointwise::tan(x), x, [](Real u) { return std::tan(u); }), tol) << what << " tan";
        EXPECT_LT(unary_error(pointwise::asin(x), x, [](Real u) { return std::asin(u); }), tol) << what << " asin";
        EXPECT_LT(unary_error(pointwise::acos(x), x, [](Real u) { return std::acos(u); }), tol) << what << " acos";
        EXPECT_LT(unary_error(pointwise::atan(x), x, [](Real u) { return std::atan(u); }), tol) << what << " atan";
        EXPECT_LT(unary_error(pointwise::sinh(x), x, [](Real u) { return std::sinh(u); }), tol) << what << " sinh";
        EXPECT_LT(unary_error(pointwise::cosh(x), x, [](Real u) { return std::cosh(u); }), tol) << what << " cosh";
        EXPECT_LT(unary_error(pointwise::tanh(x), x, [](Real u) { return std::tanh(u); }), tol) << what << " tanh";
        const Form xn = random_density(V, -0.9, 0.9);
        EXPECT_LT(unary_error(pointwise::abs(xn), xn, [](Real u) { return std::abs(u); }), tol) << what << " abs";
        EXPECT_LT(unary_error(pointwise::pow(x, 2.5), x, [](Real u) { return std::pow(u, 2.5); }), tol)
            << what << " pow";
        EXPECT_LT(unary_error(-xn, xn, [](Real u) { return -u; }), tol) << what << " negation";
        EXPECT_LT(unary_error(3 * xn, xn, [](Real u) { return 3 * u; }), tol) << what << " multiple";
        EXPECT_LT(unary_error(xn / 4, xn, [](Real u) { return u / 4; }), tol) << what << " quotient by a scalar";
        EXPECT_LT(unary_error(xn + 2, xn, [](Real u) { return u + 2; }), tol) << what << " sum with a scalar";
        EXPECT_LT(unary_error(2 - xn, xn, [](Real u) { return 2 - u; }), tol) << what << " scalar minus form";
        EXPECT_LT(unary_error(2 / x, x, [](Real u) { return 2 / u; }), tol) << what << " scalar over form";
        EXPECT_LT(unary_error(pointwise::pow(2.0, xn), xn, [](Real u) { return std::pow(2.0, u); }), tol)
            << what << " scalar power";
        EXPECT_LT(unary_error(pointwise::min(xn, 0.2), xn, [](Real u) { return std::min(u, 0.2); }), tol)
            << what << " min with a scalar";
        EXPECT_LT(unary_error(pointwise::max(xn, 0.2), xn, [](Real u) { return std::max(u, 0.2); }), tol)
            << what << " max with a scalar";
    });
}

TEST(Pointwise, BinaryOperationsMatchScalarFunctions)
{
    for_each_space([](const SpacePtr& V, const std::string& what) {
        const Form x = random_density(V, 0.1, 0.9), y = random_density(V, -0.9, 0.9);
        EXPECT_LT(binary_error(x + y, x, y, [](Real a, Real b) { return a + b; }), tol) << what << " +";
        EXPECT_LT(binary_error(x - y, x, y, [](Real a, Real b) { return a - b; }), tol) << what << " -";
        EXPECT_LT(binary_error(x * y, x, y, [](Real a, Real b) { return a * b; }), tol) << what << " *";
        EXPECT_LT(binary_error(y / x, y, x, [](Real a, Real b) { return a / b; }), tol) << what << " /";
        EXPECT_LT(binary_error(pointwise::pow(x, y), x, y, [](Real a, Real b) { return std::pow(a, b); }), tol)
            << what << " pow";
        EXPECT_LT(binary_error(pointwise::atan2(y, x), y, x, [](Real a, Real b) { return std::atan2(a, b); }), tol)
            << what << " atan2";
        EXPECT_LT(binary_error(pointwise::min(x, y), x, y, [](Real a, Real b) { return std::min(a, b); }), tol)
            << what << " min";
        EXPECT_LT(binary_error(pointwise::max(x, y), x, y, [](Real a, Real b) { return std::max(a, b); }), tol)
            << what << " max";
    });
}

TEST(Pointwise, Identities)
{
    for_each_space([](const SpacePtr& V, const std::string& what) {
        const Form x = random_density(V, 0.1, 0.9), y = random_density(V, -0.9, 0.9);
        const Form one = pointwise::constant(V, 1);
        const Real s = std::max<Real>(1, x.norm_max());
        EXPECT_LT(test::diff_max(pointwise::exp(pointwise::log(x)), x), 1e-14 * s) << what;
        EXPECT_LT(test::diff_max(pointwise::sin(y) * pointwise::sin(y) + pointwise::cos(y) * pointwise::cos(y), one),
                  1e-14 * std::max<Real>(1, one.norm_max()))
            << what;
        EXPECT_LT(test::diff_max(x * (1 / x), one), 1e-14 * std::max<Real>(1, one.norm_max())) << what;
        EXPECT_LT(test::diff_max((x + y) - y, x), 1e-14 * s) << what;
        EXPECT_LT(test::diff_max(pointwise::sqrt(x) * pointwise::sqrt(x), x), 1e-14 * s) << what;
        // The de Rham map of a constant goes to that of f(c).
        EXPECT_LT(test::diff_max(pointwise::exp(pointwise::constant(V, 0.3)), pointwise::constant(V, std::exp(0.3))),
                  1e-14 * std::max<Real>(1, one.norm_max()))
            << what;
    });
}

TEST(Pointwise, InPlaceAndOwnFunctors)
{
    for_each_space([](const SpacePtr& V, const std::string& what) {
        const Form x = random_density(V, 0.1, 0.9), y = random_density(V, -0.9, 0.9);
        // The output may alias an argument.
        const auto mul = PointwiseBinaryMap::create(V, PointwiseBinary::Multiply);
        Form z = x.copy();
        mul->apply(z, y, z);
        EXPECT_LT(test::diff_max(z, x * y), 1e-15) << what;
        Form w = x.copy();
        PointwiseMap::create(V, PointwiseFunction::Exp)->apply(w, w);
        EXPECT_LT(test::diff_max(w, pointwise::exp(x)), 1e-14 * w.norm_max()) << what;
        // A Kokkos functor and its derivative.
        const auto cube = PointwiseMap::create(
            V, KOKKOS_LAMBDA(Scalar u) { return u * u * u; }, KOKKOS_LAMBDA(Scalar u) { return 3 * u * u; },
            "cube");
        EXPECT_EQ(cube->name(), "cube");
        EXPECT_LT(test::diff_max((*cube)(x), pointwise::pow(x, 3.0)), 1e-14) << what;
        const auto hyp = PointwiseBinaryMap::create(
            V, KOKKOS_LAMBDA(Scalar a, Scalar b) { return Kokkos::sqrt(a * a + b * b); },
            KOKKOS_LAMBDA(Scalar a, Scalar b) { return a / Kokkos::sqrt(a * a + b * b); },
            KOKKOS_LAMBDA(Scalar a, Scalar b) { return b / Kokkos::sqrt(a * a + b * b); }, "hypot");
        EXPECT_LT(binary_error((*hyp)(x, y), x, y, [](Real a, Real b) { return std::hypot(a, b); }), tol) << what;
    });
}

TEST(Pointwise, Jacobians)
{
    // Unit cells (L = N) keep densities and values alike, so random
    // directions stay inside the domains of the functions.
    for_each_space(
        [](const SpacePtr& V, const std::string& what) {
            const Form x = random_density(V, 0.2, 0.8);
            for (auto f : {PointwiseFunction::Exp, PointwiseFunction::Log, PointwiseFunction::Sqrt,
                           PointwiseFunction::Sin, PointwiseFunction::Cos, PointwiseFunction::Tan,
                           PointwiseFunction::Asin, PointwiseFunction::Acos, PointwiseFunction::Atan,
                           PointwiseFunction::Sinh, PointwiseFunction::Cosh, PointwiseFunction::Tanh,
                           PointwiseFunction::Abs}) {
                const auto F = PointwiseMap::create(V, f);
                test::check_nonlinear_contract(*F, x, what + " " + F->name());
                EXPECT_TRUE(F->jacobian(x)->is_diagonal());
            }
            test::check_nonlinear_contract(*PointwiseMap::power(V, 2.5), x, what + " pow");
            // The Jacobian follows later changes of x.
            Form xx = x.copy();
            const auto E = PointwiseMap::create(V, PointwiseFunction::Exp);
            const OpPtr J = E->jacobian(xx);
            const Form v = test::random_form(V);
            const Form j0 = (*J)(v);
            xx.scale(0.5);
            const Form j1 = (*J)(v);
            Form want = V->zeros();
            E->apply_jacobian(xx, v, want);
            EXPECT_LT(test::diff_max(j1, want), 1e-14 * want.norm_max()) << what;
            EXPECT_GT(test::diff_max(j0, j1), 1e-3) << what;
            // Partial derivatives of binary operations: diagonal operators,
            // and directional derivatives by central differences.
            const Form y = random_density(V, 0.2, 0.8);
            for (auto op : {PointwiseBinary::Add, PointwiseBinary::Subtract, PointwiseBinary::Multiply,
                            PointwiseBinary::Divide, PointwiseBinary::Power, PointwiseBinary::Atan2,
                            PointwiseBinary::Min, PointwiseBinary::Max}) {
                const auto G = PointwiseBinaryMap::create(V, op);
                for (int arg = 0; arg < 2; ++arg) {
                    const OpPtr D = G->jacobian(arg, x, y);
                    test::check_linear_contract(D, what + " " + G->name() + " partial " + std::to_string(arg));
                    const Form dv = (*D)(v);
                    const Real h = 1e-6;
                    Form xp = x.copy(), xm = x.copy(), yp = y.copy(), ym = y.copy();
                    (arg == 0 ? xp : yp).axpy(h, v);
                    (arg == 0 ? xm : ym).axpy(-h, v);
                    Form fd = (*G)(xp, yp);
                    fd.axpy(-1, (*G)(xm, ym)).scale(1 / (2 * h));
                    // min/max have kinks where x = y; random data avoids them.
                    EXPECT_LT(test::diff_max(fd, dv), 1e-6 * std::max<Real>(1, dv.norm_max()))
                        << what << " " << G->name() << " partial " << arg;
                }
            }
        },
        4);
}

TEST(Pointwise, DiagonalOperator)
{
    for_each_space([](const SpacePtr& V, const std::string& what) {
        const Form d = test::random_form(V);
        const OpPtr D = diagonal(d.copy());
        test::check_linear_contract(D, what + " diagonal");
        const Form x = test::random_form(V);
        Form want = V->zeros();
        VecPointwiseMult(want.global_vec(), d.global_vec(), x.global_vec());
        EXPECT_LT(test::diff_max((*D)(x), want), 1e-15) << what;
        EXPECT_TRUE(D->is_diagonal());
    });
}

TEST(Pointwise, TypeErrors)
{
    const auto M = test::make_manifold(2, 4, false);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto V0 = M->space(0, Orientation::Straight), W0 = M->space(0, Orientation::Twisted);
    EXPECT_THROW((void)PointwiseMap::create(V1, PointwiseFunction::Exp), TypeError);
    EXPECT_THROW((void)PointwiseBinaryMap::create(V1, PointwiseBinary::Multiply), TypeError);
    EXPECT_THROW((void)PointwiseMap::create(V0->boundary_space(), PointwiseFunction::Exp), TypeError);
    EXPECT_THROW((void)pointwise::cell_measures(V1), TypeError);
    const Form a = test::random_form(V1), b = test::random_form(V1);
    EXPECT_THROW((void)pointwise::exp(a), TypeError);
    EXPECT_THROW((void)(a * b), TypeError);
    EXPECT_THROW((void)(a + 1.0), TypeError);
    // Cochain operations work for any degree.
    EXPECT_NO_THROW((void)(a + b));
    EXPECT_NO_THROW((void)(2.0 * a - b));
    // Mismatched types.
    const Form x = test::random_form(V0), y = test::random_form(W0);
    EXPECT_THROW((void)(x * y), TypeError);
    EXPECT_THROW((void)(x + y), TypeError);
    Form z = W0->zeros();
    EXPECT_THROW(PointwiseMap::create(V0, PointwiseFunction::Exp)->apply(x, z), TypeError);
}

TEST(Pointwise, CellMeasuresAreKeptBySpace)
{
    for (int n = 1; n <= 3; ++n) {
        const auto M = test::make_manifold(n, 4, false);
        for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
            const auto V = M->space(n, o);
            // Computed once per space; callers get copies.
            const Vec cached = detail::cached_cell_measures(*V);
            EXPECT_EQ(detail::cached_cell_measures(*V), cached);
            Form m = pointwise::cell_measures(V);
            const Form want = m.copy();
            m.scale(2);
            EXPECT_EQ(test::diff_max(pointwise::cell_measures(V), want), 0);
            // Pointwise maps scale by them: exp of the constant 1 is e on the densities.
            const Form e = pointwise::exp(pointwise::constant(V, 1));
            Form ref = want.copy();
            ref.scale(std::exp(Real(1)));
            EXPECT_LT(test::diff_max(e, ref), 1e-14 * ref.norm_max());
        }
    }
}
