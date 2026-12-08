// The extrusion interior product and the Lie derivative on structured
// mapped geometries, which run on the reference grid (reference measures,
// reference velocities J^{-1} X or flux / det J): agreement with
// RectilinearGeometry on maps that are rectilinear, exactness for uniform
// fields on affine maps, convergence on curved maps (periodic and with
// walls), conservation, and the structure of the adjoint fiber term.

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "common.hpp"
#include "mapped_common.hpp"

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
