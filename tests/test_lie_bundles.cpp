// The Lie derivative of bundle-valued forms and the velocity gradient.
#include "common.hpp"
#include "mapped_common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};
using Rep = VectorRepresentation;
const Rep reps[] = {Rep::Flux, Rep::Vector};

SpacePtr vector_space(const std::shared_ptr<const DiscreteManifold>& M, Rep r)
{
    const int n = M->dimension();
    return r == Rep::Flux ? M->space(n - 1, Orientation::Twisted)
                          : M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
}

Form velocity(const SpacePtr& XS, const test::VectorField& U, Rep r)
{
    const int n = XS->manifold().dimension();
    return XS->from_vector_field(test::vector_of(U, n), r == Rep::Flux ? FieldKind::NMinusOneForm : FieldKind::Components,
                                 {6});
}

// X with its exterior values set too, for non-periodic grids.
Form velocity_with_inflow(const SpacePtr& XS, const test::VectorField& U, Rep r)
{
    Form X = velocity(XS, U, r);
    const int n = XS->manifold().dimension();
    X.set_exterior_values(test::vector_of(U, n), r == Rep::Flux ? FieldKind::NMinusOneForm : FieldKind::Components, {6});
    return X;
}

// Number of entries of f within 1e-10 of want(i), and the total, over all ranks.
template <class Want>
std::pair<PetscInt, PetscInt> count_exact(const Form& f, Want want)
{
    const PetscScalar* v;
    PetscInt len;
    VecGetLocalSize(f.global_vec(), &len);
    VecGetArrayRead(f.global_vec(), &v);
    PetscInt exact = 0;
    for (PetscInt i = 0; i < len; ++i)
        if (std::abs(v[i] - want(i)) < 1e-10) ++exact;
    VecRestoreArrayRead(f.global_vec(), &v);
    PetscInt counts[2] = {exact, len};
    MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD);
    return {counts[0], counts[1]};
}

std::vector<std::shared_ptr<const ExtrusionScheme>> all_schemes()
{
    return {ExtrusionScheme::centered(), ExtrusionScheme::upwind(), ExtrusionScheme::weno(3), ExtrusionScheme::weno(5)};
}

// X = c + B x: an affine field, with gradient B (row-major, B[a n + b] = d_b X^a).
struct Affine {
    int n;
    Real c[3] = {0.3, -0.2, 0.25};
    Real B[9] = {0.1, -0.7, 0.2, 0.5, -0.3, 0.4, -0.6, 0.15, 0.2};
    test::VectorField field() const
    {
        return [*this](std::span<const Real> x, Real* v) {
            for (int a = 0; a < n; ++a) {
                v[a] = c[a];
                for (int b = 0; b < n; ++b) v[a] += B[a * n + b] * x[b];
            }
        };
    }
};

// Fiber component c of a bundle-valued form, as a scalar form.
Form component(const Form& f, const SpacePtr& scalar, int c)
{
    const int r = f.type().bundle.rank();
    Form out = scalar->zeros();
    PetscInt n0, n1;
    VecGetLocalSize(f.global_vec(), &n0);
    VecGetLocalSize(out.global_vec(), &n1);
    EXPECT_EQ(n0, n1 * r);
    const PetscScalar* a;
    PetscScalar* b;
    VecGetArrayRead(f.global_vec(), &a);
    VecGetArray(out.global_vec(), &b);
    for (PetscInt i = 0; i < n1; ++i) b[i] = a[i * r + c];
    VecRestoreArray(out.global_vec(), &b);
    VecRestoreArrayRead(f.global_vec(), &a);
    return out;
}

} // namespace

TEST(VelocityGradient, ExactForAffineFields)
{
    // Affine X on a periodic grid is not periodic, so the gradient is checked
    // away from the wrap: only cells whose stencil does not cross it. A
    // smooth periodic field checks the whole grid below.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (Rep rep : reps) {
                const PetscInt N = n == 3 ? 6 : 8;
                const auto M = test::make_manifold(n, N, true, m);
                const Affine A{n};
                const auto XS = vector_space(M, rep);
                const Form X = velocity(XS, A.field(), rep);
                for (int k = 0; k <= n; ++k)
                    for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                        const auto V = M->space(k, o);
                        const auto G = VelocityGradient::create(XS, V);
                        EXPECT_EQ(G->range()->type().degree, k);
                        EXPECT_EQ(G->range()->type().bundle.rank(), n * n);
                        const Form g = (*G)(X);
                        // Count the cells where the value is B exactly.
                        const PetscScalar* v;
                        PetscInt len;
                        VecGetLocalSize(g.global_vec(), &len);
                        VecGetArrayRead(g.global_vec(), &v);
                        PetscInt exact = 0;
                        for (PetscInt i = 0; i < len; ++i)
                            if (std::abs(v[i] - A.B[i % (n * n)]) < 1e-10) ++exact;
                        VecRestoreArrayRead(g.global_vec(), &v);
                        PetscInt counts[2] = {exact, len};
                        MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD);
                        exact = counts[0];
                        len = counts[1];
                        // Away from the wrap (about 3 of N cells per axis) every value is exact.
                        Real interior = 1;
                        for (int a = 0; a < n; ++a) interior *= Real(N - 3) / N;
                        EXPECT_GE(exact, PetscInt(interior * len)) << n << "D k=" << k << " " << test::mapping_name(m);
                    }
            }
}

TEST(VelocityGradient, ExactForAffineFieldsOnABoundedGrid)
{
    // On a non-periodic grid the boundary cells use one-sided stencils, so
    // affine X gives B exactly everywhere, boundary cells included, with
    // uniform primal or uniform dual cells (weights from the positions).
    for (test::AxisLayout layout : test::bounded_layouts)
        for (int n = 1; n <= 3; ++n)
            for (const auto& m : mappings)
                for (Rep rep : reps) {
                    const auto M = test::make_manifold(n, n == 3 ? 5 : 8, false, m, 1, PETSC_COMM_WORLD, 1, layout);
                    const Affine A{n};
                    const auto XS = vector_space(M, rep);
                    const Form X = velocity(XS, A.field(), rep);
                    for (int k = 0; k <= n; ++k)
                        for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                            const Form g = (*VelocityGradient::create(XS, M->space(k, o)))(X);
                            const auto [exact, len] = count_exact(g, [&](PetscInt i) { return A.B[i % (n * n)]; });
                            EXPECT_EQ(exact, len)
                                << n << "D k=" << k << " " << test::mapping_name(m)
                                << (rep == Rep::Flux ? " flux" : " vector") << " " << test::layout_label(layout);
                        }
                }
}

TEST(VelocityGradient, SecondOrderForSmoothFields)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (Rep rep : reps)
                for (int k : {0, n - 1}) {
                    auto error = [&](PetscInt N) {
                        const auto M = test::make_manifold(n, N, true, m);
                        const auto U = test::smooth_velocity();
                        const auto XS = vector_space(M, rep);
                        const Form X = velocity(XS, U, rep);
                        const auto V = M->space(k, Orientation::Straight);
                        const auto G = VelocityGradient::create(XS, V);
                        const Form got = (*G)(X);
                        // The exact gradient at the cell centers: the de Rham map
                        // of a 0-form is point values, so read G's space as one.
                        const auto P = M->space(FormType{0, Orientation::Straight,
                                                         n == 1 ? Bundle::scalar() : Bundle::trivial(n * n)});
                        auto grad = [U, n](std::span<const Real> x, std::span<Scalar> out) {
                            const Real e = 1e-6;
                            for (int b = 0; b < n; ++b) {
                                Real xp[3], xm[3], vp[3], vm[3];
                                for (int c = 0; c < n; ++c) xp[c] = xm[c] = x[c];
                                xp[b] += e;
                                xm[b] -= e;
                                U(std::span<const Real>(xp, n), vp);
                                U(std::span<const Real>(xm, n), vm);
                                for (int a = 0; a < n; ++a) out[a * n + b] = (vp[a] - vm[a]) / (2 * e);
                            }
                        };
                        // Compare on the cells of V via a k = 0 space only when they coincide.
                        if (k != 0 || got.space().cells().complex != P->cells().complex) return Real(-1);
                        const Form want = P->from_function(grad, FieldKind::Components);
                        return test::diff_max(got, want);
                    };
                    const Real e1 = error(16), e2 = error(32);
                    if (e1 < 0) continue;
                    EXPECT_GT(std::log2(e1 / e2), 1.8) << n << "D " << test::mapping_name(m) << " errors " << e1 << " "
                                                       << e2;
                }
}

TEST(LieDerivative, TrivialBundlesActOnEachComponent)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& s : all_schemes())
                for (Rep rep : reps) {
                    const auto M = test::make_manifold(n, n == 1 ? 12 : 6, true, m, 1, PETSC_COMM_WORLD,
                                                       s->stencil_width());
                    const auto XS = vector_space(M, rep);
                    const Form X = test::random_form(XS);
                    for (int k = 0; k <= n; ++k)
                        for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                            const auto S = M->space(k, o);
                            const auto V = M->space(FormType{k, o, Bundle::trivial(2)});
                            const Form a = test::random_form(V);
                            Form La = V->zeros();
                            LieDerivative::create(X, V, s)->apply(a, La);
                            const auto LS = LieDerivative::create(X, S, s);
                            for (int c = 0; c < 2; ++c) {
                                Form want = S->zeros();
                                LS->apply(component(a, S, c), want);
                                EXPECT_LT(test::diff_max(component(La, S, c), want), 1e-12 * (1 + want.norm_max()))
                                    << n << "D k=" << k << " " << s->name();
                            }
                        }
                }
}

TEST(LieDerivative, VectorFieldsGiveTheBracket)
{
    // For vector-valued 0-forms L_X Y = [X, Y] = X.grad Y - Y.grad X. With
    // X affine and Y constant, [X, Y] = -B Y exactly, for every scheme.
    for (int n = 2; n <= 3; ++n)
        for (const auto& s : all_schemes())
            for (Rep rep : reps) {
                const auto M = test::make_manifold(n, 8, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                                                   s->stencil_width());
                const Affine A{n};
                const auto XS = vector_space(M, rep);
                const Form X = velocity(XS, A.field(), rep);
                const auto V = M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
                const Real Y[3] = {0.7, -0.4, 0.9};
                const Form y = V->from_function(
                    [Y, n](std::span<const Real>, std::span<Scalar> out) {
                        for (int a = 0; a < n; ++a) out[a] = Y[a];
                    },
                    FieldKind::Components);
                Form got = V->zeros();
                LieDerivative::create(X, V, s)->apply(y, got);
                // Away from the wrap, where affine X is not periodic.
                const PetscScalar* v;
                PetscInt len;
                VecGetLocalSize(got.global_vec(), &len);
                VecGetArrayRead(got.global_vec(), &v);
                PetscInt exact = 0;
                for (PetscInt i = 0; i < len; ++i) {
                    const int a = static_cast<int>(i % n);
                    Real want = 0;
                    for (int b = 0; b < n; ++b) want -= A.B[a * n + b] * Y[b];
                    if (std::abs(v[i] - want) < 1e-10) ++exact;
                }
                VecRestoreArrayRead(got.global_vec(), &v);
                PetscInt counts[2] = {exact, len};
                MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD);
                exact = counts[0];
                len = counts[1];
                EXPECT_GE(exact, len / 4) << n << "D " << s->name();
            }
}

TEST(LieDerivative, VectorFieldsGiveTheBracketOnAnOpenBox)
{
    // As above, on a non-periodic box with inflow data for X and Y: affine X
    // is no longer cut by a wrap, so [X, Y] = -B Y holds on every cell.
    for (int n = 2; n <= 3; ++n)
        for (const auto& s : all_schemes())
            for (Rep rep : reps) {
                const auto M = test::make_manifold(n, 8, false, GridMapping::straight_on_primal(), 1,
                                                   PETSC_COMM_WORLD, s->stencil_width() + 1);
                const Affine A{n};
                const auto XS = vector_space(M, rep);
                const Form X = velocity_with_inflow(XS, A.field(), rep);
                const auto V = M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
                const Real Y[3] = {0.7, -0.4, 0.9};
                const FormFunction y_fn = [Y, n](std::span<const Real>, std::span<Scalar> out) {
                    for (int a = 0; a < n; ++a) out[a] = Y[a];
                };
                Form y = V->from_function(y_fn, FieldKind::Components);
                y.set_exterior_values(y_fn, FieldKind::Components);
                Form got = V->zeros();
                LieDerivative::create(X, V, s)->apply(y, got);
                const auto [exact, len] = count_exact(got, [&](PetscInt i) {
                    const int a = static_cast<int>(i % n);
                    Real want = 0;
                    for (int b = 0; b < n; ++b) want -= A.B[a * n + b] * Y[b];
                    return want;
                });
                EXPECT_EQ(exact, len) << n << "D " << s->name() << (rep == Rep::Flux ? " flux" : " vector");
            }
}

TEST(LieDerivative, CovectorsCommuteWithTheGradient)
{
    // For a function f, L_X df = d L_X f. Read df as a covector-valued 0-form
    // w_a = d_a f: then (L_X w)_a = d_a (X.grad f), which the discrete
    // operator reaches at second order for smooth X.
    // On an open box, with inflow data for X and w, the same holds up to
    // the boundary.
    for (bool periodic : {true, false})
    for (int n = 2; n <= 3; ++n)
        for (Rep rep : reps) {
            auto error = [&](PetscInt N) {
                const auto M = test::make_manifold(n, N, periodic, GridMapping::straight_on_primal(), 1,
                                                   PETSC_COMM_WORLD,
                                                   ExtrusionScheme::weno(5)->stencil_width() + (periodic ? 0 : 1));
                const auto U = test::smooth_velocity();
                const auto XS = vector_space(M, rep);
                const Form X = periodic ? velocity(XS, U, rep) : velocity_with_inflow(XS, U, rep);
                const auto V = M->space(FormType{0, Orientation::Straight, Bundle::cotangent(n, Orientation::Straight)});
                const test::TrigForm w{n, 0};
                auto df = [w, n](std::span<const Real> x, std::span<Scalar> out) {
                    for (int a = 0; a < n; ++a) out[a] = w.df(0, a, x);
                };
                // d_a (u . grad f) by central differences of the exact field.
                auto want_fn = [w, U, n](std::span<const Real> x, std::span<Scalar> out) {
                    auto g = [&](std::span<const Real> y) {
                        Real u[3];
                        U(y, u);
                        Real s = 0;
                        for (int b = 0; b < n; ++b) s += u[b] * w.df(0, b, y);
                        return s;
                    };
                    const Real e = 1e-5;
                    for (int a = 0; a < n; ++a) {
                        Real xp[3], xm[3];
                        for (int c = 0; c < n; ++c) xp[c] = xm[c] = x[c];
                        xp[a] += e;
                        xm[a] -= e;
                        out[a] = (g(std::span<const Real>(xp, n)) - g(std::span<const Real>(xm, n))) / (2 * e);
                    }
                };
                Form a = V->from_function(df, FieldKind::Components);
                if (!periodic) a.set_exterior_values(df, FieldKind::Components, {6});
                Form got = V->zeros();
                LieDerivative::create(X, V, ExtrusionScheme::weno(5))->apply(a, got);
                const Form want = V->from_function(want_fn, FieldKind::Components);
                return test::diff_max(got, want) / want.norm_max();
            };
            const Real e1 = error(16), e2 = error(32);
            EXPECT_GT(std::log2(e1 / e2), 1.8)
                << n << "D " << (periodic ? "periodic" : "open") << " errors " << e1 << " " << e2;
        }
}

TEST(LieDerivative, BundleJacobiansAndLinearOperatorAgree)
{
    for (int n = 1; n <= 3; ++n)
        for (Rep rep : reps)
            for (const auto& bundle : {Bundle::tangent(n), Bundle::cotangent(n, Orientation::Twisted)}) {
                const auto M = test::make_manifold(n, n == 1 ? 12 : 6, true, GridMapping::straight_on_primal(), 1,
                                                   PETSC_COMM_WORLD, ExtrusionScheme::weno(5)->stencil_width());
                const auto XS = vector_space(M, rep);
                Form X = test::random_form(XS);
                for (int k = 0; k <= n; ++k) {
                    const auto V = M->space(FormType{k, Orientation::Straight, bundle});
                    const std::string what = std::to_string(n) + "D k=" + std::to_string(k);
                    // Centered: LieDerivative, its Jacobian, lie_derivative() and its matrix agree.
                    const auto s = ExtrusionScheme::centered();
                    const OpPtr L = lie_derivative(X, V, s);
                    const auto N = LieDerivative::create(X, V, s);
                    const Form a = test::random_form(V), b = test::random_form(V);
                    Form y = V->zeros();
                    N->apply(b, y);
                    const Form want = (*L)(b);
                    EXPECT_LT(test::diff_max(y, want), 1e-12 * (1 + want.norm_max())) << what;
                    EXPECT_LT(test::diff_max((*N->jacobian(a))(b), want), 1e-12 * (1 + want.norm_max())) << what;
                    Mat A = L->assemble();
                    MatMult(A, b.global_vec(), y.global_vec());
                    EXPECT_LT(test::diff_max(y, want), 1e-12 * (1 + want.norm_max())) << what;
                    MatDestroy(&A);
                    // WENO: J(a) a = L_X a, also after X changes.
                    const auto W = LieDerivative::create(X, V, ExtrusionScheme::weno(5));
                    const OpPtr J = W->jacobian(a);
                    for (int round = 0; round < 2; ++round) {
                        Form La = V->zeros();
                        W->apply(a, La);
                        EXPECT_LT(test::diff_max((*J)(a), La), 1e-12 * (1 + La.norm_max())) << what;
                        X.scale(-0.5);
                    }
                }
            }
}

namespace {

// A k-form with values in `bundle`: component I of basis form and b of the fiber is a sine of its own.
Real wave(int n, int I, int b, std::span<const Real> x)
{
    Real s = 0.4 * I + 1.1 * b;
    for (int c = 0; c < n; ++c) s += (c == b % n ? 2 : 1) * 2 * test::pi * x[c];
    return 1 + 0.5 * std::sin(s);
}

int binomial(int n, int k)
{
    int r = 1;
    for (int i = 0; i < k; ++i) r = r * (n - i) / (i + 1);
    return r;
}

FormFunction waves(int n, int k)
{
    return [n, k](std::span<const Real> x, std::span<Scalar> v) {
        for (int I = 0; I < binomial(n, k); ++I)
            for (int b = 0; b < n; ++b) v[I * n + b] = wave(n, I, b, x);
    };
}

// -(grad X) T, or (grad X)^T omega for covectors, for T = waves(n, k).
FormFunction dragged(int n, int k, const test::VectorField& U, bool cotangent)
{
    return [=](std::span<const Real> x, std::span<Scalar> v) {
        const Real e = 1e-4; // fourth-order differences of the exact field
        Real G[3][3];
        for (int b = 0; b < n; ++b) {
            Real u[4][3];
            const Real at[4] = {-2 * e, -e, e, 2 * e};
            for (int q = 0; q < 4; ++q) {
                Real y[3] = {0, 0, 0};
                for (int c = 0; c < n; ++c) y[c] = x[c] + (c == b ? at[q] : 0);
                U(std::span<const Real>(y, n), u[q]);
            }
            for (int a = 0; a < n; ++a) G[a][b] = (u[0][a] - 8 * u[1][a] + 8 * u[2][a] - u[3][a]) / (12 * e);
        }
        for (int I = 0; I < binomial(n, k); ++I)
            for (int a = 0; a < n; ++a) {
                Real s = 0;
                for (int b = 0; b < n; ++b) s += (cotangent ? G[b][a] : -G[a][b]) * wave(n, I, b, x);
                v[I * n + a] = s;
            }
    };
}

// The fiber term alone: the Lie derivative of the bundle-valued form less that of its components.
Form fiber_part(const Form& X, const SpacePtr& V, const Form& t, int order)
{
    LieOptions o;
    o.gradient_order = order;
    const auto s = ExtrusionScheme::centered();
    Form with = V->zeros(), W = V->manifold().space(FormType{V->type().degree, V->type().orientation,
                                                             Bundle::trivial(V->type().bundle.rank())})->zeros();
    LieDerivative::create(X, V, s, o)->apply(t, with);
    Form plain = W.copy();
    VecCopy(t.global_vec(), W.global_vec());
    LieDerivative::create(X, W.space_ptr(), s)->apply(W, plain);
    VecAXPY(with.global_vec(), -1, plain.global_vec());
    return with;
}

} // namespace

TEST(LieDerivative, FiberTermOfFourthOrder)
{
    // Against the integrals of the exact product, for forms of every degree on both complexes: fourth order on periodic
    // grids, uniform and mapped, and in the mean square with walls.
    const test::VectorField U = test::smooth_velocity();
    for (const int grid : {0, 1, 2}) // periodic, with walls, mapped
        for (int n = 1; n <= 2; ++n)
            for (const auto& m : mappings)
                for (Rep rep : reps)
                    for (int k = 0; k <= n; ++k)
                        for (const bool cotangent : {false, true}) {
                            if (grid == 2 && n == 1) continue;
                            const FieldKind kind = n == 2 && k == 1 ? FieldKind::OneForm : FieldKind::Components;
                            const auto error = [&](PetscInt N, int order) {
                                const auto M = grid == 2
                                                   ? test::mapped::analytic_manifold(n, {true, true, true},
                                                                                     [&](auto& o) { const test::mapped::Perturbed pm{n}; o.map = pm.map(); o.jacobian = pm.jacobian(); },
                                                                                     {N, N, N}, m, 3)
                                                   : test::make_manifold(n, N, grid == 0, m, 1, PETSC_COMM_WORLD, 3);
                                const Form X = velocity(vector_space(M, rep), U, rep);
                                const auto V = M->space(FormType{k, Orientation::Straight,
                                                                 cotangent ? Bundle::cotangent(n, Orientation::Straight) : Bundle::tangent(n)});
                                const Form got = fiber_part(X, V, V->from_function(waves(n, k), kind, {6}), order);
                                Form want = V->from_function(dragged(n, k, U, cotangent), kind, {6});
                                const Real size = grid == 1 ? want.norm2() : want.norm_max();
                                VecAXPY(want.global_vec(), -1, got.global_vec());
                                return (grid == 1 ? want.norm2() : want.norm_max()) / size;
                            };
                            // In 1D the velocity has half the wave length, and walls need more cells for it.
                            const PetscInt N = grid == 1 && n == 1 ? 64 : 16;
                            const Real e1 = error(N, 4), e2 = error(2 * N, 4), low = error(2 * N, 2);
                            const std::string what = std::to_string(n) + "D k=" + std::to_string(k) + " " + test::mapping_name(m) +
                                                     (rep == Rep::Flux ? " flux" : " vector") + (cotangent ? " covectors" : " vectors") +
                                                     " grid " + std::to_string(grid);
                            PetscPrintf(PETSC_COMM_WORLD, "  %-60s %.2e %.2e rate %.2f, order 2: %.2e\n", what.c_str(), double(e1), double(e2),
                                        double(std::log2(e1 / e2)), double(low));
                            EXPECT_GT(std::log2(e1 / e2), 3.4) << what;
                            EXPECT_LT(e2, low) << what;
                        }
}

TEST(LieDerivative, FiberTermOfFourthOrderIsDifferentiable)
{
    // The centered Lie derivative is bilinear in (X, T): its Jacobian in T is itself, and that in X at T applied to W is
    // L_W T. Transposes and matrices agree with them, with walls too.
    for (const bool periodic : {true, false})
        for (Rep rep : reps)
            for (const auto& bundle : {Bundle::tangent(2), Bundle::cotangent(2, Orientation::Straight)})
                for (int k : {0, 1, 2}) {
                    const auto M = test::make_manifold(2, 8, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
                    const auto XS = vector_space(M, rep);
                    const auto V = M->space(FormType{k, k == 2 ? Orientation::Twisted : Orientation::Straight, bundle});
                    if (!periodic && V->cells().complex == Complex::Dual) continue;
                    const Form X = test::random_form(XS), W = test::random_form(XS), T = test::random_form(V), S = test::random_form(V);
                    LieOptions o;
                    o.gradient_order = 4;
                    const auto L = LieDerivative::create(X, V, ExtrusionScheme::centered(), o);
                    const std::string what = (periodic ? "periodic k=" : "walls k=") + std::to_string(k) + (rep == Rep::Flux ? " flux" : " vector");
                    Form want = V->zeros();
                    L->apply(S, want);
                    EXPECT_LT(test::diff_max((*L->jacobian(T))(S), want), 1e-12 * (1 + want.norm_max())) << what;
                    test::check_linear_contract(L->jacobian(T), what + ", Jacobian in the form");
                    LieDerivative::create(W, V, ExtrusionScheme::centered(), o)->apply(T, want);
                    const OpPtr J = L->vector_field_jacobian(T);
                    EXPECT_LT(test::diff_max((*J)(W), want), 1e-12 * (1 + want.norm_max())) << what;
                    test::check_linear_contract(J, what + ", Jacobian in the velocity");
                }
}

TEST(VelocityGradient, OrderFourNeedsItsGrid)
{
    const auto M = test::make_manifold(2, 4, true);
    EXPECT_THROW((void)VelocityGradient::create(vector_space(M, Rep::Flux), M->space(0, Orientation::Straight), 4), TypeError);
    const auto M8 = test::make_manifold(2, 8, true);
    EXPECT_THROW((void)VelocityGradient::create(vector_space(M8, Rep::Flux), M8->space(0, Orientation::Straight), 3), TypeError);
}

TEST(LieDerivative, BundleValidation)
{
    const auto M = test::make_manifold(2, 6, false);
    const auto XS = vector_space(M, Rep::Flux);
    const Form X = test::random_form(XS);
    // Every bundle works on a non-periodic grid.
    for (const auto& bundle : {Bundle::tangent(2), Bundle::cotangent(2, Orientation::Twisted), Bundle::trivial(3)})
        EXPECT_NO_THROW((void)LieDerivative::create(X, M->space(FormType{1, Orientation::Straight, bundle}),
                                                    ExtrusionScheme::centered()));
    // Not a vector field.
    const auto P = test::make_manifold(2, 6, true);
    EXPECT_THROW((void)VelocityGradient::create(P->space(1, Orientation::Straight), P->space(0, Orientation::Straight)),
                 TypeError);
}
