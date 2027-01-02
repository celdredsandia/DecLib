// The extrusion interior product and the Lie derivative on structured
// mapped geometries, which run on the reference grid (reference measures,
// reference velocities J^{-1} X or flux / det J): agreement with
// RectilinearGeometry on maps that are rectilinear, exactness for uniform
// fields on affine maps, convergence on curved maps (periodic and with
// walls), conservation, and the structure of the adjoint fiber term. The
// velocity gradient on mapped geometries (reference differences of the
// Piola proxy and the chain rule with J^{-1}) and the gradient fiber term of
// the Lie derivative of vector-valued forms.

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "common.hpp"
#include "mapped_common.hpp"
#include "operator_contract.hpp"

using namespace declib;
using namespace declib::test::mapped;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};
const Reconstruction recons[] = {Reconstruction::Centered, Reconstruction::Upwind, Reconstruction::WENO3,
                                 Reconstruction::WENO5};

std::shared_ptr<const ExtrusionScheme> scheme(Reconstruction r, int velocity_order = 2)
{
    ExtrusionScheme::Options o;
    o.reconstruction = r;
    o.velocity_order = velocity_order;
    return ExtrusionScheme::create(o);
}

std::string what(int n, int k, bool flux, const GridMapping& m, const ExtrusionScheme& s, bool periodic)
{
    return std::to_string(n) + "D k=" + std::to_string(k) + (flux ? " flux " : " vector ") +
           (m.host(Orientation::Straight) == Complex::Primal ? "straight-on-primal " : "twisted-on-primal ") + s.name() +
           (periodic ? " periodic" : " walls");
}

// The velocity space: a flux (twisted (n-1)-form) or a straight tangent vector 0-form.
SpacePtr velocity_space(const std::shared_ptr<const DiscreteManifold>& M, bool flux)
{
    const int n = M->dimension();
    return flux ? M->space(n - 1, Orientation::Twisted) : M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
}

FieldKind velocity_kind(bool flux) { return flux ? FieldKind::NMinusOneForm : FieldKind::Components; }

// i_X alpha for the smooth velocity and `form`, with inflow data on open grids.
Form interior(const std::shared_ptr<const DiscreteManifold>& M, bool flux, int k, const FormFunction& form,
              const std::shared_ptr<const ExtrusionScheme>& s, bool periodic,
              const test::VectorField& U = test::smooth_velocity(), int quad = 6)
{
    const int n = M->dimension();
    const auto XS = velocity_space(M, flux);
    Form X = XS->from_vector_field(test::vector_of(U, n), velocity_kind(flux), {quad});
    const auto V = M->space(k, Orientation::Straight);
    Form a = test::from_components(V, form, {quad});
    if (!periodic) {
        X.set_exterior_values(test::vector_of(U, n), velocity_kind(flux), {quad});
        a.set_exterior_values(form, test::components_kind(*V), {quad});
    }
    return (*InteriorProduct::create(XS, V, s))(X, a);
}

Real rel_diff(const Form& a, const Form& b)
{
    Vec d;
    VecDuplicate(b.global_vec(), &d);
    VecCopy(a.global_vec(), d);
    VecAXPY(d, -1, b.global_vec());
    PetscReal e = 0, m = 0;
    VecNorm(d, NORM_INFINITY, &e);
    VecNorm(b.global_vec(), NORM_INFINITY, &m);
    VecDestroy(&d);
    return e / std::max<PetscReal>(m, 1e-300);
}

// x = s_a xi_a: a rectilinear grid described by a map.
MapFunction scaling(int n)
{
    return per_point(n, [n](const Real* xi, Real* x) {
        const Real s[3] = {2, 0.5, 1.5};
        for (int a = 0; a < n; ++a) x[a] = s[a] * xi[a];
    }, n);
}

// An affine shear x = A xi, shift periodic along every axis.
const Real Ash[3][3] = {{1.0, 0.3, -0.2}, {0.1, 0.9, 0.25}, {-0.15, 0.2, 1.1}};

MapFunction shear(int n)
{
    return per_point(n, [n](const Real* xi, Real* x) {
        for (int a = 0; a < n; ++a) {
            x[a] = 0;
            for (int b = 0; b < n; ++b) x[a] += Ash[a][b] * xi[b];
        }
    }, n);
}

// The annulus (polar / cylindrical coordinates) with `width` ghost layers.
std::shared_ptr<const DiscreteManifold> annulus_manifold(int n, PetscInt N, const GridMapping& m, int width)
{
    return analytic_manifold(n, {false, false, false}, [&](auto& o) {
        annulus(n, o);
        o.map = polar(n);
    }, {N, N, N}, m, width);
}

std::shared_ptr<const DiscreteManifold> perturbed_manifold(int n, PetscInt N, const GridMapping& m, int width)
{
    const Perturbed P{n};
    return analytic_manifold(n, {true, true, true}, [&](auto& o) {
        o.map = P.map();
        o.jacobian = P.jacobian();
    }, {N, N, N}, m, width);
}

} // namespace

TEST(CurvilinearExtrusion, AgreesWithRectilinearGrids)
{
    // On the identity map every reconstruction gives the numbers of
    // RectilinearGeometry; on an anisotropic scaling the linear ones do (the
    // WENO weights of the reference densities differ from those of the
    // physical densities). In 3D the centered and WENO5 reconstructions.
    for (int n = 2; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (const auto& m : mappings)
                for (bool scaled : {false, true})
                    for (Reconstruction r : recons) {
                        if (scaled && (r == Reconstruction::WENO3 || r == Reconstruction::WENO5)) continue;
                        if (n == 3 && (r == Reconstruction::Upwind || r == Reconstruction::WENO3)) continue;
                        const auto s = scheme(r, 4);
                        const int width = s->stencil_width() + (periodic ? 0 : 1);
                        // Every rank of a 2- or 4-rank run needs width cells along each axis.
                        const std::array<PetscInt, 3> N = width > 3 ? std::array<PetscInt, 3>{8, 9, 8}
                                                                    : std::array<PetscInt, 3>{6, 7, 6};
                        const std::array<bool, 3> per{periodic, periodic, periodic};
                        const auto A = analytic_manifold(n, per, [&](auto& o) {
                            o.map = scaled ? scaling(n) : identity(n);
                        }, N, m, width);
                        const auto R = test::make_box_manifold(
                            n, N, {scaled ? Real(2) : Real(1), scaled ? Real(0.5) : Real(1), scaled ? Real(1.5) : Real(1)},
                            per, m, width,
                            {test::AxisLayout::UniformPrimal, test::AxisLayout::UniformPrimal,
                             test::AxisLayout::UniformPrimal});
                        for (bool flux : {true, false})
                            for (int k = 1; k <= n; ++k) {
                                const FormFunction f = smooth_form(n, k);
                                const auto U = test::smooth_velocity();
                                const Form a = interior(A, flux, k, f, s, periodic, U, 2);
                                const Form b = interior(R, flux, k, f, s, periodic, U, 2);
                                EXPECT_LT(rel_diff(a, b), 1e-12)
                                    << what(n, k, flux, m, *s, periodic) << (scaled ? " scaled" : " identity");
                            }
                    }
}

TEST(CurvilinearExtrusion, UniformFieldsOnAffineMapsAreExact)
{
    // A uniform velocity and a uniform k-form on a sheared (non-orthogonal)
    // periodic grid: uniform reference velocity and densities, so every
    // reconstruction and velocity order gives i_X alpha exactly. Checks the
    // J^{-1} conversion of vector velocities and the det J of fluxes.
    for (int n = 2; n <= 3; ++n)
        for (const auto& m : mappings)
            for (Reconstruction r : recons)
                for (int vo : {2, 4}) {
                    const auto s = scheme(r, vo);
                    const auto M = analytic_manifold(n, {true, true, true}, [&](auto& o) { o.map = shear(n); },
                                                     {6, 6, 6}, m, s->stencil_width());
                    const test::VectorField U = [](std::span<const Real> x, Real* v) {
                        const Real c[3] = {0.7, -0.4, 0.3};
                        for (std::size_t a = 0; a < x.size(); ++a) v[a] = c[a];
                    };
                    for (bool flux : {true, false})
                        for (int k = 1; k <= n; ++k) {
                            const FormFunction f = [](std::span<const Real>, std::span<Scalar> out) {
                                for (std::size_t I = 0; I < out.size(); ++I) out[I] = 1 + 0.5 * static_cast<Real>(I);
                            };
                            const Form got = interior(M, flux, k, f, s, true, U);
                            const Form want = test::from_components(M->space(k - 1, Orientation::Straight),
                                                                    test::interior_of(U, f, n, k), {6});
                            EXPECT_LT(rel_diff(got, want), 1e-11) << what(n, k, flux, m, *s, true);
                        }
                }
}

TEST(CurvilinearExtrusion, ConvergesOnCurvedMaps)
{
    // Relative max-norm error of i_X alpha against the de Rham map of the
    // continuum interior product, on 16 and 32 cells: the perturbed periodic
    // map and the annulus with inflow data, second order for the centered
    // reconstruction, higher for WENO5 with fourth-order vector velocities.
    for (bool periodic : {true, false})
        for (bool flux : {true, false})
            for (int k = 1; k <= 2; ++k)
                for (auto [r, vo, rate] : {std::tuple{Reconstruction::Centered, 2, 1.7},
                                           std::tuple{Reconstruction::WENO5, 4, 2.7}}) {
                    const auto s = scheme(r, vo);
                    const int width = s->stencil_width() + 1;
                    const FormFunction f = periodic ? test::TrigForm{2, k}.value() : smooth_form(2, k);
                    Real e[2];
                    for (int g = 0; g < 2; ++g) {
                        const PetscInt N = 16 << g;
                        const auto M = periodic ? perturbed_manifold(2, N, GridMapping::straight_on_primal(), width)
                                                : annulus_manifold(2, N, GridMapping::straight_on_primal(), width);
                        const Form got = interior(M, flux, k, f, s, periodic);
                        const Form want = test::from_components(M->space(k - 1, Orientation::Straight),
                                                                test::interior_of(test::smooth_velocity(), f, 2, k),
                                                                {6});
                        e[g] = test::diff_max(got, want) / want.norm_max();
                    }
                    // Fluxes divided by det J at face centres: a second-order
                    // velocity conversion whatever the velocity order.
                    const Real observed = std::log2(e[0] / e[1]);
                    EXPECT_GT(observed, flux ? std::min(rate, 1.7) : rate) << what(2, k, flux, GridMapping::straight_on_primal(), *s, periodic)
                                              << ": errors " << e[0] << ", " << e[1];
                }
}

TEST(CurvilinearExtrusion, ConvergesOnVertexGrids)
{
    // The degree-1 (vertex) interpolant of the perturbed periodic map: J
    // jumps between elements, so the velocity conversion reads the smooth
    // grid Jacobian (GridMappedGeometry::grid_jacobian()); the densities on
    // the reference grid are smooth samples already. Both mappings and
    // representations, k = 1, 2, as on the analytic map.
    const Perturbed P{2, Real(0.1)};
    for (const auto& m : mappings)
        for (bool flux : {true, false})
            for (int k = 1; k <= 2; ++k)
                for (auto [r, vo, rate] : {std::tuple{Reconstruction::Centered, 2, 1.6},
                                           std::tuple{Reconstruction::WENO5, 4, 2.7}}) {
                    const auto s = scheme(r, vo);
                    const FormFunction f = test::TrigForm{2, k}.value();
                    Real e[2];
                    for (int g = 0; g < 2; ++g) {
                        const PetscInt N = 16 << g;
                        const auto M = polynomial_manifold(2, {true, true, true}, P.map(),
                                                           [](auto& o) { o.degree = 1; }, {N, N, N}, m,
                                                           s->stencil_width());
                        const Form got = interior(M, flux, k, f, s, true);
                        const Form want = test::from_components(M->space(k - 1, Orientation::Straight),
                                                                test::interior_of(test::smooth_velocity(), f, 2, k),
                                                                {6});
                        e[g] = test::diff_max(got, want) / want.norm_max();
                    }
                    EXPECT_GT(std::log2(e[0] / e[1]), rate)
                        << what(2, k, flux, m, *s, true) << " degree 1: errors " << e[0] << ", " << e[1];
                }
}

TEST(CurvilinearExtrusion, ConvergesIn3D)
{
    // The cylinder (annulus x [0, 1]) with walls, centered reconstruction; 8
    // and 16 cells are pre-asymptotic for the 3-forms (rate 1.56).
    const auto s = scheme(Reconstruction::Centered);
    for (bool flux : {true, false})
        for (int k : {1, 3}) {
            const FormFunction f = smooth_form(3, k);
            Real e[2];
            for (int g = 0; g < 2; ++g) {
                const auto M = annulus_manifold(3, 8 << g, GridMapping::straight_on_primal(), s->stencil_width() + 1);
                const Form got = interior(M, flux, k, f, s, false);
                const Form want = test::from_components(M->space(k - 1, Orientation::Straight),
                                                        test::interior_of(test::smooth_velocity(), f, 3, k), {6});
                e[g] = test::diff_max(got, want) / want.norm_max();
            }
            EXPECT_GT(std::log2(e[0] / e[1]), 1.5) << what(3, k, flux, GridMapping::straight_on_primal(), *s, false)
                                                   << ": errors " << e[0] << ", " << e[1];
        }
}

TEST(CurvilinearExtrusion, LieDerivativeConverges)
{
    // L_X alpha through LieDerivative (with inflow data) on the annulus,
    // against the de Rham map of i_X d alpha + d i_X alpha.
    const auto s = scheme(Reconstruction::WENO3);
    for (bool flux : {true, false})
        for (int k = 0; k <= 2; ++k) {
            Real e[2];
            for (int g = 0; g < 2; ++g) {
                const auto M = annulus_manifold(2, 16 << g, GridMapping::straight_on_primal(), s->stencil_width() + 1);
                const auto XS = velocity_space(M, flux);
                const auto U = test::smooth_velocity();
                Form X = XS->from_vector_field(test::vector_of(U, 2), velocity_kind(flux), {6});
                X.set_exterior_values(test::vector_of(U, 2), velocity_kind(flux), {6});
                const auto V = M->space(k, Orientation::Straight);
                const FormFunction f = smooth_form(2, k);
                Form a = test::from_components(V, f, {6});
                a.set_exterior_values(f, test::components_kind(*V), {6});
                Form lie = V->zeros();
                LieDerivative::create(X, V, s)->apply(a, lie);
                Form want = V->zeros();
                if (k < 2) want.axpy(1, test::from_components(V, test::interior_of(U, smooth_form_derivative(2, k), 2, k + 1), {6}));
                if (k > 0) {
                    const auto R = M->space(k - 1, Orientation::Straight);
                    const Form i = test::from_components(R, test::interior_of(U, f, 2, k), {6});
                    want.axpy(1, (*ExteriorDerivative::create(R))(i));
                }
                e[g] = test::diff_max(lie, want) / want.norm_max();
            }
            EXPECT_GT(std::log2(e[0] / e[1]), 1.7) << "k=" << k << (flux ? " flux" : " vector") << ": errors " << e[0]
                                                   << ", " << e[1];
        }
}

// d of a trigonometric form in 2D.
FormFunction derivative_of(const test::TrigForm& f)
{
    return [f](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = f.k == 0 ? f.df(0, 0, x) : f.df(1, 0, x) - f.df(0, 1, x);
        if (f.k == 0) v[1] = f.df(0, 1, x);
    };
}

TEST(CurvilinearExtrusion, LieDerivativeOfAFluxKeepsTheVelocityOrder)
{
    // A flux on a curved grid gives det J times the velocity, averaged over the faces. With a velocity order of 4 or more
    // the average of the velocity itself is taken from it, and the Lie derivative converges as with a vector field.
    const auto U = test::smooth_velocity();
    for (int order : {2, 4})
        for (const auto& m : mappings)
            for (bool flux : {true, false})
                for (int k = 0; k <= 2; ++k) {
                    const auto s = scheme(Reconstruction::WENO5, order);
                    Real e[2];
                    for (int g = 0; g < 2; ++g) {
                        const auto M = perturbed_manifold(2, 24 << g, m, s->stencil_width());
                        const Form X = velocity_space(M, flux)->from_vector_field(test::vector_of(U, 2), velocity_kind(flux), {6});
                        const auto V = M->space(k, Orientation::Straight);
                        const test::TrigForm f{2, k, {1, 1, 1}};
                        Form lie = V->zeros();
                        LieDerivative::create(X, V, s)->apply(test::from_components(V, f.value(), {6}), lie);
                        Form want = V->zeros();
                        if (k < 2) want.axpy(1, test::from_components(V, test::interior_of(U, derivative_of(f), 2, k + 1), {6}));
                        if (k > 0) {
                            const auto R = M->space(k - 1, Orientation::Straight);
                            want.axpy(1, (*ExteriorDerivative::create(R))(test::from_components(R, test::interior_of(U, f.value(), 2, k), {6})));
                        }
                        e[g] = test::diff_max(lie, want) / want.norm_max();
                    }
                    const Real rate = std::log2(e[0] / e[1]);
                    PetscPrintf(PETSC_COMM_WORLD, "  L_X order %d k=%d %-6s %-18s %.2e %.2e rate %.2f\n", order, k, flux ? "flux" : "vector",
                                test::mapping_name(m), double(e[0]), double(e[1]), double(rate));
                    EXPECT_GT(rate, order == 2 ? 1.7 : 3.4) << "order " << order << " k=" << k << (flux ? " flux" : " vector");
                }
}

TEST(CurvilinearExtrusion, LieDerivativeOfAFluxIsDifferentiableInIt)
{
    // The centered Lie derivative is bilinear: its derivative in the flux X, applied to W, is L_W alpha, with the velocity
    // averaged from the flux, on periodic grids and between walls.
    for (const bool periodic : {true, false})
        for (const auto& m : mappings)
            for (int k = 0; k <= 2; ++k) {
                const auto s = scheme(Reconstruction::Centered, 4);
                const auto M = periodic ? perturbed_manifold(2, 8, m, 4) : annulus_manifold(2, 8, m, 4);
                const auto XS = velocity_space(M, true);
                const auto V = M->space(FormType{k, Orientation::Twisted, k == 1 ? Bundle::tangent(2) : Bundle::scalar()});
                if (!periodic && V->cells().complex == Complex::Dual) continue;
                const Form X = test::random_form(XS), W = test::random_form(XS), a = test::random_form(V);
                LieOptions o;
                o.gradient_order = 4;
                const std::string name = (periodic ? "periodic k=" : "walls k=") + std::to_string(k) + " " + test::mapping_name(m);
                const auto L = LieDerivative::create(X, V, s, o);
                test::check_linear_contract(L->jacobian(a), name + ", in the form");
                const OpPtr J = L->vector_field_jacobian(a);
                test::check_linear_contract(J, name + ", in the flux");
                Form want = V->zeros();
                LieDerivative::create(W, V, s, o)->apply(a, want);
                EXPECT_LT(test::diff_max((*J)(W), want), 1e-12 * (1 + want.norm_max())) << name;
            }
}

TEST(CurvilinearExtrusion, ConservesTheTotal)
{
    // L_X rho = d i_X rho for a twisted n-form: its total vanishes on a
    // periodic curved grid, for every reconstruction and both representations.
    for (int n = 2; n <= 3; ++n)
        for (const auto& m : mappings)
            for (Reconstruction r : recons)
                for (bool flux : {true, false}) {
                    const auto s = scheme(r, 4);
                    const auto M = perturbed_manifold(n, 6, m, s->stencil_width());
                    const auto XS = velocity_space(M, flux);
                    const Form X = XS->from_vector_field(test::vector_of(test::smooth_velocity(), n), velocity_kind(flux),
                                                         {6});
                    const auto V = M->space(n, Orientation::Twisted);
                    const Form rho = test::random_form(V);
                    Form lie = V->zeros();
                    LieDerivative::create(X, V, s)->apply(rho, lie);
                    PetscScalar total = 0;
                    VecSum(lie.global_vec(), &total);
                    EXPECT_LT(std::abs(total), 1e-12 * lie.norm_max() * std::pow(6.0, n))
                        << what(n, n, flux, m, *s, true);
                }
}

TEST(CurvilinearExtrusion, AdjointFiberDoesNoWorkOnTheVelocity)
{
    // <L_u m, u> = <K_m u, u> - <u, K_m u> = 0 on a curved grid too: the
    // conversion u^ = J^{-1} u enters the transport term and its adjoint alike.
    for (int n = 2; n <= 3; ++n)
        for (auto s : {scheme(Reconstruction::Centered), scheme(Reconstruction::WENO5, 4)}) {
            const auto M = perturbed_manifold(n, 6, GridMapping::straight_on_primal(), s->stencil_width());
            const auto V = M->space(FormType{n, Orientation::Twisted, Bundle::cotangent(n, Orientation::Straight)});
            const Form u = V->dual_space()->from_function(test::vector_of(test::smooth_velocity(), n),
                                                          FieldKind::Components);
            const Form m = test::random_form(V);
            LieOptions o;
            o.fiber = LieFiber::Adjoint;
            Form Lm = V->zeros();
            LieDerivative::create(u, V, s, o)->apply(m, Lm);
            const Real work = (*TopologicalPairing::create(V))(Lm, u);
            EXPECT_LT(std::abs(work), 1e-12 * Lm.norm_max() * u.norm_max() * std::pow(6.0, n)) << n << "D " << s->name();
        }
}

namespace {

// X = c + B x: an affine field, with gradient B (row-major, B[a n + b] = d_b X^a).
struct AffineField {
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

// Largest |f_i - want(i)| over all ranks.
template <class Want>
Real max_error(const Form& f, Want want)
{
    const PetscScalar* v;
    PetscInt len;
    VecGetLocalSize(f.global_vec(), &len);
    VecGetArrayRead(f.global_vec(), &v);
    Real e = 0;
    for (PetscInt i = 0; i < len; ++i) e = std::max<Real>(e, std::abs(v[i] - want(i)));
    VecRestoreArrayRead(f.global_vec(), &v);
    MPI_Allreduce(MPI_IN_PLACE, &e, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
    return e;
}

// Central-difference gradient of U: out[a n + b] = d_b U^a.
FormFunction gradient_of(const test::VectorField& U, int n)
{
    return [U, n](std::span<const Real> x, std::span<Scalar> out) {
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
}

} // namespace

TEST(CurvilinearVelocityGradient, ExactForAffineFieldsOnAffineMaps)
{
    // Affine X on a sheared grid with walls: the Piola proxy and the reference
    // differences are exact, and the chain rule with the constant J^{-1} gives
    // B on every cell, boundary cells included.
    for (int n = 2; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool flux : {true, false}) {
                const auto M = analytic_manifold(n, {false, false, false}, [&](auto& o) { o.map = shear(n); },
                                                 {6, 6, 5}, m, 1);
                const AffineField A{n};
                const auto XS = velocity_space(M, flux);
                const Form X = XS->from_vector_field(test::vector_of(A.field(), n), velocity_kind(flux), {6});
                for (int k = 0; k <= n; ++k)
                    for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                        const Form g = (*VelocityGradient::create(XS, M->space(k, o)))(X);
                        EXPECT_LT(max_error(g, [&](PetscInt i) { return A.B[i % (n * n)]; }), 1e-10)
                            << n << "D k=" << k << " " << test::mapping_name(m) << (flux ? " flux" : " vector");
                    }
            }
}

TEST(CurvilinearVelocityGradient, SecondOrderOnCurvedMaps)
{
    // A smooth X on the perturbed periodic map and on the annulus (one-sided
    // differences at the walls), against the gradient at the cell points of
    // a 0-form space. Second order on the periodic map; with walls the
    // largest error, at the walls, converges at 1.5-1.7 on these grids (1.8
    // on an identity-mapped box: the one-sided differences of the proxy).
    for (bool annular : {false, true})
        for (const auto& m : mappings)
            for (bool flux : {true, false}) {
                Real e[2];
                for (int g = 0; g < 2; ++g) {
                    const PetscInt N = (annular ? 32 : 16) << g;
                    const auto M = annular ? annulus_manifold(2, N, m, 1) : perturbed_manifold(2, N, m, 1);
                    const auto U = test::smooth_velocity();
                    const auto XS = velocity_space(M, flux);
                    const Form X = XS->from_vector_field(test::vector_of(U, 2), velocity_kind(flux), {6});
                    const Form got = (*VelocityGradient::create(XS, M->space(0, Orientation::Straight)))(X);
                    const auto P = M->space(FormType{0, Orientation::Straight, Bundle::trivial(4)});
                    const Form want = P->from_function(gradient_of(U, 2), FieldKind::Components);
                    e[g] = test::diff_max(got, want) / want.norm_max();
                }
                EXPECT_GT(std::log2(e[0] / e[1]), annular ? 1.4 : 1.8)
                    << (annular ? "annulus " : "perturbed ") << test::mapping_name(m) << (flux ? " flux" : " vector")
                    << ": errors " << e[0] << ", " << e[1];
            }
}

TEST(CurvilinearVelocityGradient, SecondOrderOnVertexGrids)
{
    // On the degree-1 interpolant J jumps at the vertices where the gradient
    // of a straight 0-form lives; the chain rule reads the grid Jacobian.
    const Perturbed P{2, Real(0.1)};
    for (bool flux : {true, false}) {
        Real e[2];
        for (int g = 0; g < 2; ++g) {
            const PetscInt N = 32 << g; // 16 -> 32 is pre-asymptotic for fluxes (1.6)
            const auto M = polynomial_manifold(2, {true, true, true}, P.map(), [](auto& o) { o.degree = 1; },
                                               {N, N, N});
            const auto U = test::smooth_velocity();
            const auto XS = velocity_space(M, flux);
            const Form X = XS->from_vector_field(test::vector_of(U, 2), velocity_kind(flux), {6});
            const Form got = (*VelocityGradient::create(XS, M->space(0, Orientation::Straight)))(X);
            const auto PS = M->space(FormType{0, Orientation::Straight, Bundle::trivial(4)});
            const Form want = PS->from_function(gradient_of(U, 2), FieldKind::Components);
            e[g] = test::diff_max(got, want) / want.norm_max();
        }
        EXPECT_GT(std::log2(e[0] / e[1]), 1.8) << (flux ? "flux" : "vector") << ": errors " << e[0] << ", " << e[1];
    }
}

TEST(CurvilinearVelocityGradient, LieDerivativeOfVectorsGivesTheBracket)
{
    // L_X Y = [X, Y] for tangent vector 0-forms (the gradient fiber term).
    // With X affine and Y constant on a sheared grid with walls, [X, Y] = -B Y
    // exactly for every reconstruction; with smooth X and Y on the annulus
    // it converges.
    for (int n = 2; n <= 3; ++n)
        for (Reconstruction r : recons)
            for (bool flux : {true, false}) {
                const auto s = scheme(r);
                const auto M = analytic_manifold(n, {false, false, false}, [&](auto& o) { o.map = shear(n); },
                                                 {8, 8, 6}, GridMapping::straight_on_primal(), s->stencil_width() + 1);
                const AffineField A{n};
                const auto XS = velocity_space(M, flux);
                Form X = XS->from_vector_field(test::vector_of(A.field(), n), velocity_kind(flux), {6});
                X.set_exterior_values(test::vector_of(A.field(), n), velocity_kind(flux), {6});
                const auto V = M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
                const Real Y[3] = {0.7, -0.4, 0.9};
                const FormFunction y_fn = [Y, n](std::span<const Real>, std::span<Scalar> out) {
                    for (int a = 0; a < n; ++a) out[a] = Y[a];
                };
                Form y = V->from_function(y_fn, FieldKind::Components);
                y.set_exterior_values(y_fn, FieldKind::Components);
                Form got = V->zeros();
                LieDerivative::create(X, V, s)->apply(y, got);
                const Real err = max_error(got, [&](PetscInt i) {
                    const int a = static_cast<int>(i % n);
                    Real want = 0;
                    for (int b = 0; b < n; ++b) want -= A.B[a * n + b] * Y[b];
                    return want;
                });
                EXPECT_LT(err, 1e-10) << n << "D " << s->name() << (flux ? " flux" : " vector");
            }

    const auto s = scheme(Reconstruction::Centered);
    const test::VectorField W = [](std::span<const Real> x, Real* v) {
        v[0] = std::cos(x[0] + 0.5 * x[1]);
        v[1] = 0.3 + std::sin(x[0] * x[1]);
    };
    for (bool flux : {true, false}) {
        Real e[2];
        for (int g = 0; g < 2; ++g) {
            const auto M = annulus_manifold(2, 16 << g, GridMapping::straight_on_primal(), s->stencil_width() + 1);
            const auto U = test::smooth_velocity();
            const auto XS = velocity_space(M, flux);
            Form X = XS->from_vector_field(test::vector_of(U, 2), velocity_kind(flux), {6});
            X.set_exterior_values(test::vector_of(U, 2), velocity_kind(flux), {6});
            const auto V = M->space(FormType{0, Orientation::Straight, Bundle::tangent(2)});
            Form y = V->from_function(test::vector_of(W, 2), FieldKind::Components);
            y.set_exterior_values(test::vector_of(W, 2), FieldKind::Components);
            Form got = V->zeros();
            LieDerivative::create(X, V, s)->apply(y, got);
            const FormFunction bracket = [U, W](std::span<const Real> x, std::span<Scalar> out) {
                Scalar gu[4], gw[4];
                gradient_of(U, 2)(x, gu);
                gradient_of(W, 2)(x, gw);
                Real u[2], w[2];
                U(x, u);
                W(x, w);
                for (int a = 0; a < 2; ++a)
                    out[a] = u[0] * gw[a * 2] + u[1] * gw[a * 2 + 1] - w[0] * gu[a * 2] - w[1] * gu[a * 2 + 1];
            };
            const Form want = V->from_function(bracket, FieldKind::Components);
            e[g] = test::diff_max(got, want) / want.norm_max();
        }
        EXPECT_GT(std::log2(e[0] / e[1]), 1.7) << (flux ? "flux" : "vector") << ": errors " << e[0] << ", " << e[1];
    }
}

namespace {

void density_fn(std::span<const Real> x, std::span<Scalar> o)
{
    Real r = 1.5;
    for (std::size_t a = 0; a < x.size(); ++a) r += 0.4 * std::cos(2 * test::pi * x[a] + 0.3 * Real(a + 1));
    if (x.size() > 1) r += 0.2 * std::sin(2 * test::pi * (x[0] + x[1]));
    o[0] = r;
}

// rho u.
test::VectorField mass_flux_field(const test::VectorField& U)
{
    return [U](std::span<const Real> x, Real* v) {
        U(x, v);
        Scalar r;
        density_fn(x, std::span<Scalar>(&r, 1));
        for (std::size_t a = 0; a < x.size(); ++a) v[a] *= r;
    };
}

// The density and the mass flux on M, with exterior values if `ext`.
std::pair<Form, Form> density_and_mass_flux(const std::shared_ptr<const DiscreteManifold>& M, bool ext)
{
    const int n = M->dimension();
    const auto FS = M->space(n - 1, Orientation::Twisted);
    const auto RS = M->space(n, Orientation::Twisted);
    Form rho = RS->from_function(density_fn, {6});
    Form F = FS->from_function(test::flux_of(mass_flux_field(test::smooth_velocity()), n), FieldKind::NMinusOneForm, {6});
    if (ext) {
        rho.set_exterior_values(density_fn, {6});
        F.set_exterior_values(test::flux_of(mass_flux_field(test::smooth_velocity()), n), FieldKind::NMinusOneForm, {6});
    }
    return {std::move(rho), std::move(F)};
}

} // namespace

TEST(CurvilinearFaceDensity, FourthOrderOnCurvedMaps)
{
    // X = F / rho_bar with the fourth-order face density on the perturbed
    // periodic map (both hosts of the density) and on the annulus (density
    // on the primal complex, with and without exterior values): the reference
    // averages of the physical density, corrected for the variation of
    // det J, keep fourth order.
    struct Case {
        bool annular;
        GridMapping m;
        bool ext;
    };
    const Case cases[] = {{false, GridMapping::twisted_on_primal(), false},
                          {false, GridMapping::straight_on_primal(), false},
                          {true, GridMapping::twisted_on_primal(), false},
                          {true, GridMapping::twisted_on_primal(), true}};
    for (const Case& c : cases) {
        Real e[2];
        for (int g = 0; g < 2; ++g) {
            const PetscInt N = 16 << g;
            const auto M = c.annular ? annulus_manifold(2, N, c.m, 3) : perturbed_manifold(2, N, c.m, 3);
            const auto [rho, F] = density_and_mass_flux(M, c.ext);
            const auto FS = M->space(1, Orientation::Twisted);
            const Form X = (*DensityWeightedVelocity::create(FS, M->space(2, Orientation::Twisted), 4))(F, rho);
            EXPECT_EQ(X.has_exterior_values(), c.ext);
            const Form want = FS->from_function(test::flux_of(test::smooth_velocity(), 2), FieldKind::NMinusOneForm, {6});
            e[g] = test::diff_max(X, want) / want.norm_max();
        }
        const std::string what = std::string(c.annular ? "annulus " : "perturbed ") + test::mapping_name(c.m) +
                                 (c.ext ? " with exterior values" : "");
        PetscPrintf(PETSC_COMM_WORLD, "  fourth-order rho_bar, %s: %.3e -> %.3e\n", what.c_str(), e[0], e[1]);
        EXPECT_GT(std::log2(e[0] / e[1]), 3.5) << what << ": errors " << e[0] << ", " << e[1];
    }
}

TEST(CurvilinearFaceDensity, JacobianIsTheDerivative)
{
    // The derivative of F / rho_bar in rho, which on a mapped geometry also
    // runs through the det J correction of the cell densities, against a
    // Taylor expansion.
    for (bool annular : {false, true})
        for (bool ext : {false, true}) {
            if (ext && !annular) continue;
            const auto M = annular ? annulus_manifold(2, 8, GridMapping::twisted_on_primal(), 3)
                                   : perturbed_manifold(2, 8, GridMapping::twisted_on_primal(), 3);
            const auto [rho, F] = density_and_mass_flux(M, ext);
            const auto RS = M->space(2, Orientation::Twisted);
            const auto w = DensityWeightedVelocity::create(M->space(1, Orientation::Twisted), RS, 4);
            const std::string what = std::string(annular ? "annulus" : "perturbed") + (ext ? " with exterior values" : "");
            const OpPtr J = w->jacobian(F, rho);
            test::check_linear_contract(J, what);
            const Form v = test::random_form(RS);
            const Form X0 = (*w)(F, rho), jv = (*J)(v);
            Real prev = -1;
            int quadratic = 0;
            for (Real h = 1e-2; h > 3e-5; h /= 2) {
                Form rp = rho.copy();
                rp.axpy(h, v);
                Form Xp = (*w)(F, rp);
                Xp.axpy(-1, X0).axpy(-h, jv);
                const Real err = Xp.norm_max();
                if (prev > 0 && prev / err > 3.5) ++quadratic;
                prev = err;
            }
            EXPECT_GE(quadratic, 4) << what;
        }
}

TEST(CurvilinearFaceDensity, NodeDerivativesAreExact)
{
    // F / rho_bar as a graph node of (F, rho) on curved maps: exact first and second derivatives, also through
    // the det J correction of the cell densities.
    for (bool annular : {false, true})
        for (bool ext : {false, true}) {
            if (ext && !annular) continue;
            const auto M = annular ? annulus_manifold(2, 8, GridMapping::twisted_on_primal(), 3)
                                   : perturbed_manifold(2, 8, GridMapping::twisted_on_primal(), 3);
            const std::string what = std::string(annular ? "annulus" : "perturbed") + (ext ? " with exterior values" : "");
            SCOPED_TRACE(what);
            const auto [rho, F] = density_and_mass_flux(M, ext);
            const auto FS = M->space(1, Orientation::Twisted);
            const auto RS = M->space(2, Orientation::Twisted);
            const auto w = DensityWeightedVelocity::create(FS, RS, 4);
            const Expr Fe = Expr::argument(FS, "F"), re = Expr::argument(RS, "rho");
            const auto G = ComposedOperator::create({(*w)(Fe, re)}, {Fe, re}, "F / rho_bar");
            EXPECT_EQ(G->derivative_quality(2), DerivativeQuality::Exact);
            MultiForm x(G->domains()), v(G->domains()), u(G->domains()), wt(G->ranges()), y(G->ranges());
            x[0] = F.copy();
            x[1] = rho.copy();
            G->apply(x, y);
            const Form want = (*w)(F, rho);
            EXPECT_LT(test::diff_max(y[0], want), 1e-13 * want.norm_max());
            for (std::size_t j = 0; j < 2; ++j) {
                v[j] = test::random_form(G->domain(static_cast<int>(j)));
                u[j] = test::random_form(G->domain(static_cast<int>(j)));
                VecPointwiseMult(v[j].global_vec(), v[j].global_vec(), x[j].global_vec());
                VecPointwiseMult(u[j].global_vec(), u[j].global_vec(), x[j].global_vec());
            }
            wt[0] = test::random_form(G->range(0));
            EXPECT_LT(check_adjoint(*G, x, v, wt), 1e-12);
            const auto c = check_second_derivative(*G, x, v, u, wt, 1e-3, 6);
            test::detail::expect_quadratic(c.remainders, 1e-10, "second derivative");
            EXPECT_LT(c.symmetry, 1e-11);
        }
}

TEST(CurvilinearFaceDensity, NeedsAStencilWidthOf3)
{
    const auto M = perturbed_manifold(2, 8, GridMapping::twisted_on_primal(), 2);
    EXPECT_THROW((void)DensityWeightedVelocity::create(M->space(1, Orientation::Twisted),
                                                       M->space(2, Orientation::Twisted), 4),
                 TypeError);
}
