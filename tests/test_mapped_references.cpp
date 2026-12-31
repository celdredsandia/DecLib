// Reference states and uniform states on mapped geometries. The geometric
// carrier (ExtrusionOptions::geometric_carrier) reconstructs physical
// densities and moves them with the physical flux, so a uniform density under
// a discretely divergence-free flux is steady to round-off for every rule; on
// rectilinear grids it changes nothing. With it, supplied face values and
// limiters of an offset reference work on mapped grids (physical face
// densities). A stratified atmosphere at rest over a mountain on a
// terrain-following grid is balanced to round-off by the secant face ratios of
// a ratio reference, with and without the geometric carrier.
#include <cmath>
#include <limits>

#include "common.hpp"
#include "mapped_common.hpp"

using namespace declib;

namespace {

namespace mp = test::mapped;

std::shared_ptr<const ExtrusionScheme> geometric(const std::shared_ptr<const ExtrusionScheme>& s, bool on = true,
                                                 FaceBound bound = FaceBound::None)
{
    auto o = s->options();
    o.geometric_carrier = on;
    o.bound = bound;
    return ExtrusionScheme::create(o);
}

// The upwind-biased rules of the tests (and the centered one).
std::vector<std::pair<std::string, std::shared_ptr<const ExtrusionScheme>>> rules()
{
    return {{"centered4", ExtrusionScheme::centered(2, 4)},
            {"upwind", ExtrusionScheme::upwind()},
            {"weno3", ExtrusionScheme::weno(3)},
            {"weno5", ExtrusionScheme::weno(5)},
            {"weno5-z-fixed", [] {
                 auto o = ExtrusionScheme::weno(5, WenoWeights::Z)->options();
                 o.recon.epsilon_scale = EpsilonScale::Fixed;
                 return ExtrusionScheme::create(o);
             }()},
            {"teno6", ExtrusionScheme::teno(6)},
            {"limited-mc", ExtrusionScheme::limited(SlopeLimiter::MonotonizedCentral)},
            {"mp5", ExtrusionScheme::mp5()},
            {"ppm", ExtrusionScheme::ppm()}};
}

// The unit density (the volume form: cell integrals of 1), with exterior values beyond any wall.
Form unit_density(const SpacePtr& V)
{
    const FormFunction one = [](std::span<const Real>, std::span<Scalar> v) {
        for (auto& x : v) x = 1;
    };
    Form u = V->from_function(one, FieldKind::Components);
    bool open = false;
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DMStagGetBoundaryTypes(V->dm(), &bt[0], &bt[1], &bt[2]);
    for (int a = 0; a < V->manifold().dimension(); ++a)
        if (bt[a] != DM_BOUNDARY_PERIODIC) open = true;
    if (open) u.set_exterior_values(one, FieldKind::Components);
    return u;
}

struct Grid {
    std::string name;
    std::shared_ptr<const DiscreteManifold> M;
    // A stream function whose d is a divergence-free flux tangent to the walls.
    FormFunction psi;
};

// Mapped grids of the tests: the periodic perturbation of the identity (analytic and its degree-1 interpolant,
// which has jumps of det J across cells) and the terrain-following box with walls at the ground and the lid.
std::vector<Grid> grids(int n, const GridMapping& mapping, PetscInt N = 8, int width = 3)
{
    std::vector<Grid> out;
    const mp::Perturbed P{n, Real(0.1)};
    const FormFunction periodic_psi = [n](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = std::sin(2 * test::pi * x[0]) * (n > 1 ? std::cos(2 * test::pi * x[1]) : 1) + 0.3 * std::cos(2 * test::pi * x[n - 1]);
        for (std::size_t i = 1; i < v.size(); ++i) v[i] = 0.2 * std::sin(2 * test::pi * (x[0] + x[n - 1])) * Real(i);
    };
    out.push_back({"perturbed", mp::analytic_manifold(n, {true, true, true}, [&](auto& o) {
                       o.map = P.map();
                       o.jacobian = P.jacobian();
                   }, {N, N, N}, mapping, width), periodic_psi});
    if (n == 2)
        out.push_back({"polynomial1", mp::polynomial_manifold(n, {true, true, true}, P.map(), [](auto& o) { o.degree = 1; },
                                                               {N, N, N}, mapping, width),
                       periodic_psi});
    if (n >= 2) {
        const mp::Terrain T{n};
        // psi vanishes at the ground (eta = 0) and the lid (eta = H): eta from the physical height.
        const FormFunction terrain_psi = [T, n](std::span<const Real> x, std::span<Scalar> v) {
            Real xi[3] = {x[0], n > 2 ? x[1] : 0, 0}, b, db[2];
            T.bottom(xi, b, db);
            const Real eta = (x[n - 1] - b) / (1 - b / T.height());
            for (std::size_t i = 0; i < v.size(); ++i)
                v[i] = std::sin(test::pi * eta / T.height()) * (1 + 0.5 * std::cos(2 * test::pi * (x[0] + 0.1 * Real(i))));
        };
        std::array<bool, 3> per{true, true, true};
        per[std::size_t(n - 1)] = false;
        out.push_back({"terrain", mp::analytic_manifold(n, per, [&](auto& o) {
                           o.map = T.map();
                           o.jacobian = T.jacobian();
                       }, {N, N, N}, mapping, width), terrain_psi});
    }
    return out;
}

// A discretely divergence-free flux: d of a twisted (n-2)-form (a constant in 1D).
Form free_flux(const Grid& g)
{
    const int n = g.M->dimension();
    const auto X = g.M->space(n - 1, Orientation::Twisted);
    if (n == 1) {
        Form F = X->zeros();
        F.fill(0.7);
        return F;
    }
    const auto Psi = g.M->space(n - 2, Orientation::Twisted);
    const Form psi = Psi->from_function(g.psi, test::components_kind(*Psi));
    return (*ExteriorDerivative::create(Psi))(psi);
}

// max |d i_X alpha| over max |i_X alpha|.
Real divergence(const SpacePtr& XS, const SpacePtr& V, const std::shared_ptr<const ExtrusionScheme>& s, const Form& X,
                const Form& alpha)
{
    const auto ip = InteriorProduct::create(XS, V, s);
    const Form f = (*ip)(X, alpha);
    const Form r = (*ExteriorDerivative::create(ip->range()))(f);
    return r.norm_max() / f.norm_max();
}

} // namespace

TEST(GeometricCarrier, RectilinearUnchanged)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, n == 1 ? 16 : 8, periodic, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const auto V = M->space(n, Orientation::Twisted);
            const Form X = test::random_form(XS), a = test::random_form(V);
            for (const auto& [name, s] : rules()) {
                const Form y0 = (*InteriorProduct::create(XS, V, s))(X, a);
                const Form y1 = (*InteriorProduct::create(XS, V, geometric(s)))(X, a);
                EXPECT_EQ(test::diff_max(y0, y1), 0) << n << "D " << (periodic ? "periodic " : "walls ") << name;
            }
        }
}

TEST(GeometricCarrier, UniformStateIsKept)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& mapping : {GridMapping::twisted_on_primal(), GridMapping::straight_on_primal()})
            for (const Grid& g : grids(n, mapping, n == 1 ? 16 : n == 3 ? 6 : 8)) {
                const auto V = g.M->space(n, Orientation::Twisted);
                const auto XS = g.M->space(n - 1, Orientation::Twisted);
                const Form X = free_flux(g);
                ASSERT_LT((*ExteriorDerivative::create(XS))(X).norm_max(), 1e-12 * X.norm_max()) << g.name;
                Form alpha = unit_density(V);
                alpha.scale(1.7);
                alpha.scale_data(1.7);
                const std::string where = std::to_string(n) + "D " + g.name + " " + test::mapping_name(mapping);
                for (const auto& [name, s] : rules()) {
                    EXPECT_LT(divergence(XS, V, geometric(s), X, alpha), 1e-12) << where << " " << name;
                    if (name != "centered4")
                        EXPECT_LT(divergence(XS, V, geometric(s, true, FaceBound::Positive), X, alpha), 1e-12)
                            << where << " " << name << " positive";
                }
                // Block and directional stencils (forms on primal cells there).
                if (n > 1 && V->cells().complex == Complex::Primal)
                    for (ExtrusionStencil st : {ExtrusionStencil::Block, ExtrusionStencil::Directional})
                        for (Reconstruction r : {Reconstruction::Upwind, Reconstruction::WENO3, Reconstruction::WENO5}) {
                            if (st == ExtrusionStencil::Directional && r != Reconstruction::WENO3) continue;
                            ExtrusionScheme::Options o;
                            o.reconstruction = r;
                            o.stencil = st;
                            o.geometric_carrier = true;
                            EXPECT_LT(divergence(XS, V, ExtrusionScheme::create(o), X, alpha), 1e-12)
                                << where << " " << ExtrusionScheme::create(o)->name();
                        }
                // The reference path loses it (the reconstruction error of det J).
                if (n > 1) EXPECT_GT(divergence(XS, V, ExtrusionScheme::weno(5), X, alpha), 1e-6) << where;
            }
}

TEST(GeometricCarrier, VectorVelocitiesCarryThePhysicalFlux)
{
    // With a vector velocity the face value is the physical density times adj(J) X integrated over the face:
    // a uniform density gives the flux of X (the centered reconstruction of the flux, to the velocity order).
    for (int n = 2; n <= 3; ++n) {
        const auto g = grids(n, GridMapping::twisted_on_primal(), n == 3 ? 6 : 8).front();
        const auto V = g.M->space(n, Orientation::Twisted);
        const auto XF = g.M->space(n - 1, Orientation::Twisted);
        const auto XV = g.M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
        const test::VectorField u = [n](std::span<const Real> x, Real* v) {
            v[0] = 1 + 0.3 * std::sin(2 * test::pi * x[n - 1]);
            v[1] = 0.5 * std::cos(2 * test::pi * x[0]);
            if (n == 3) v[2] = 0.2;
        };
        const Form Xv = XV->from_function(test::vector_of(u, n), FieldKind::Components);
        const Form Xf = XF->from_function(test::flux_of(u, n), test::components_kind(*XF), {6});
        Form alpha = unit_density(V);
        alpha.scale(2);
        const Form f = (*InteriorProduct::create(XV, V, geometric(ExtrusionScheme::weno(5))))(Xv, alpha);
        Form e = Xf.copy();
        e.scale(2);
        e.axpy(-1, f);
        // Second order (the velocity interpolation), with no det J reconstruction error.
        EXPECT_LT(e.norm_max(), 0.05 * f.norm_max()) << n << "D";
    }
}

TEST(GeometricCarrier, OffsetReferencesOnMappedGrids)
{
    // Supplied, centered and limited offset references: at alpha = alpha_ref + c 1 (the offset family), the face
    // value is (r_f + c) times the physical flux, r_f the reference's face density.
    for (int n = 2; n <= 3; ++n)
        for (const Grid& g : grids(n, GridMapping::twisted_on_primal(), n == 3 ? 6 : 8)) {
            const auto V = g.M->space(n, Orientation::Twisted);
            const auto XS = g.M->space(n - 1, Orientation::Twisted);
            const Form X = free_flux(g);
            const FormFunction rho = [n](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = 2 + std::sin(2 * test::pi * x[0]) * std::cos(test::pi * x[n - 1]);
            };
            Form ref = V->from_function(rho, FieldKind::Components);
            if (g.name == "terrain") ref.set_exterior_values(rho, FieldKind::Components);
            const Form unit = unit_density(V);
            Form alpha = ref.copy();
            alpha.axpy(0.4, unit);
            if (g.name == "terrain") {
                Form ext = unit.copy();
                ext.scale(0.4);
                // Exterior values of the total: those of the reference plus c times the unit's.
                alpha.set_exterior_values(ref);
                VecAXPY(alpha.exterior_vec_mut(), 0.4, unit.exterior_vec());
            }
            // r_f: the centered physical face density of the reference, read from the centered geometric scheme.
            const auto c = InteriorProduct::create(XS, V, geometric(ExtrusionScheme::centered()));
            const Form flux = (*c)(X, unit); // the physical flux itself
            Form rf = (*c)(X, ref);
            VecPointwiseDivide(rf.global_vec(), rf.global_vec(), flux.global_vec());
            // Faces without flux: 1 (they carry nothing).
            {
                PetscInt m;
                VecGetLocalSize(rf.global_vec(), &m);
                PetscScalar* r;
                const PetscScalar* fl;
                VecGetArray(rf.global_vec(), &r);
                VecGetArrayRead(flux.global_vec(), &fl);
                for (PetscInt i = 0; i < m; ++i)
                    if (!std::isfinite(r[i]) || std::abs(fl[i]) < 1e-14) r[i] = 1;
                VecRestoreArrayRead(flux.global_vec(), &fl);
                VecRestoreArray(rf.global_vec(), &r);
            }
            Form want = rf.copy();
            VecShift(want.global_vec(), 0.4);
            VecPointwiseMult(want.global_vec(), want.global_vec(), flux.global_vec());
            const std::string where = std::to_string(n) + "D " + g.name;
            for (const auto& [name, s] : rules()) {
                if (name == "centered4") continue;
                for (FaceBound bound : {FaceBound::None, FaceBound::Positive}) {
                    const auto sch = geometric(s, true, bound);
                    const auto sup =
                        InteriorProduct::create(XS, V, sch, ReferenceState{&ref, ReferenceFace::Supplied, nullptr, &rf});
                    EXPECT_LT(test::diff_max((*sup)(X, alpha), want), 1e-12 * want.norm_max())
                        << where << " " << name << " supplied" << (bound == FaceBound::Positive ? " positive" : "");
                    const auto cen = InteriorProduct::create(XS, V, sch, ReferenceState{&ref});
                    EXPECT_LT(test::diff_max((*cen)(X, alpha), want), 1e-12 * want.norm_max())
                        << where << " " << name << " centered" << (bound == FaceBound::Positive ? " positive" : "");
                }
            }
        }
}

namespace {

// The face values -dB1 / dB2 where |dB2| is above 1e-12 of its maximum, `fallback` elsewhere.
Form secant_faces(const Form& dB1, const Form& dB2, const Form& fallback)
{
    Form out = fallback.copy();
    const Real scale = dB2.norm_max();
    PetscInt m = 0;
    VecGetLocalSize(out.global_vec(), &m);
    const PetscScalar *p, *q;
    PetscScalar* o;
    VecGetArrayRead(dB1.global_vec(), &p);
    VecGetArrayRead(dB2.global_vec(), &q);
    VecGetArray(out.global_vec(), &o);
    for (PetscInt i = 0; i < m; ++i)
        if (std::abs(q[i]) > 1e-12 * scale) o[i] = -p[i] / q[i];
    VecRestoreArray(out.global_vec(), &o);
    VecRestoreArrayRead(dB2.global_vec(), &q);
    VecRestoreArrayRead(dB1.global_vec(), &p);
    return out;
}

} // namespace

TEST(MappedReferences, AtmosphereAtRestOverAMountain)
{
    // Compressible Euler at rest in the collocated Lie-Poisson form of the study (densities rho and S = rho s,
    // B_rho = c_p T - T s + g z, B_S = T): R = T_rho^dagger B_rho + T_S^dagger B_S with T = d i_u(.) frozen at
    // u = 0. A stable atmosphere (constant Brunt-Vaisala frequency) over a mountain of 1 km on a
    // terrain-following grid of [0, 20 km] x [0, 10 km]: with the secant face ratios of a ratio reference the
    // rest state is balanced to round-off on every face (the faces along the sloping coordinate lines too);
    // the plain scheme leaves a residual of the reconstruction error.
    const int n = 2;
    const Real g = 9.80616, Rd = 287.0, cp = 1004.5, kappa = Rd / cp, gamma = cp / (cp - Rd), p0 = 1e5;
    const Real Nb = 0.01, th0 = 300;
    mp::Terrain T{n};
    T.h0 = 1000;
    T.L = {20e3, 10e3, 1};
    const auto M = mp::analytic_manifold(n, {true, false, true}, [&](auto& o) {
        o.map = T.map();
        o.jacobian = T.jacobian();
        for (std::size_t a = 0; a < o.lengths.size(); ++a) o.lengths[a] = T.L[a];
    }, {16, 12, 1}, GridMapping::twisted_on_primal(), 3);
    const auto H = M->space(n, Orientation::Twisted);
    const auto C = H->dual_space();
    const auto U = M->space(FormType{n, Orientation::Twisted, Bundle::cotangent(n, Orientation::Straight)})->dual_space();
    const auto TP = [&](Real z, Real& Tz, Real& p) {
        const Real th = th0 * std::exp(Nb * Nb * z / g);
        const Real pi = 1 + g * g / (cp * th0 * Nb * Nb) * (std::exp(-Nb * Nb * z / g) - 1);
        Tz = th * pi;
        p = p0 * std::pow(pi, 1 / kappa);
    };
    const auto rho_of = [&](Real z) {
        Real Tz, p;
        TP(z, Tz, p);
        return p / (Rd * Tz);
    };
    const auto s_of = [&](Real z) {
        Real Tz, p;
        TP(z, Tz, p);
        return cp * std::log(Tz * std::pow(p0 / p, kappa) / 250);
    };
    const Form D1 = H->from_function([&](auto x, auto v) { v[0] = rho_of(x[1]); }, FieldKind::Components, {6});
    const Form D2 = H->from_function([&](auto x, auto v) { v[0] = rho_of(x[1]) * s_of(x[1]); }, FieldKind::Components, {6});
    const Form unit = unit_density(H);
    const Form z = C->from_function([](auto x, auto v) { v[0] = x[1]; });
    // B from the physical cell densities.
    Form B1 = C->zeros(), B2 = C->zeros();
    {
        PetscInt m;
        VecGetLocalSize(D1.global_vec(), &m);
        const PetscScalar *r, *s, *u, *zc;
        PetscScalar *b1, *b2;
        VecGetArrayRead(D1.global_vec(), &r);
        VecGetArrayRead(D2.global_vec(), &s);
        VecGetArrayRead(unit.global_vec(), &u);
        VecGetArrayRead(z.global_vec(), &zc);
        VecGetArray(B1.global_vec(), &b1);
        VecGetArray(B2.global_vec(), &b2);
        for (PetscInt i = 0; i < m; ++i) {
            const Real rc = r[i] / u[i], sp = s[i] / r[i], theta = 250 * std::exp(sp / cp);
            const Real Tc = p0 * std::pow(rc * Rd * theta / p0, gamma) / (rc * Rd);
            b1[i] = cp * Tc - Tc * sp + g * zc[i];
            b2[i] = Tc;
        }
        VecRestoreArray(B2.global_vec(), &b2);
        VecRestoreArray(B1.global_vec(), &b1);
        VecRestoreArrayRead(z.global_vec(), &zc);
        VecRestoreArrayRead(unit.global_vec(), &u);
        VecRestoreArrayRead(D2.global_vec(), &s);
        VecRestoreArrayRead(D1.global_vec(), &r);
    }
    B1.set_boundary_values(BoundaryRegion::all(), [&](auto x, auto v) {
        Real Tz, p;
        TP(x[1], Tz, p);
        v[0] = cp * Tz - Tz * s_of(x[1]) + g * x[1];
    });
    B2.set_boundary_values(BoundaryRegion::all(), [&](auto x, auto v) {
        Real Tz, p;
        TP(x[1], Tz, p);
        v[0] = Tz;
    });
    const OpPtr dC = ExteriorDerivative::create(C);
    for (bool geom : {false, true}) {
        const auto s = geometric(ExtrusionScheme::weno(5), geom);
        const auto i1 = InteriorProduct::create(U, H, s);
        const OpPtr d = ExteriorDerivative::create(i1->range());
        Form one = i1->range()->zeros();
        one.fill(1);
        const auto ic = InteriorProduct::create(i1->range(), H, ExtrusionScheme::centered());
        Form fallback = (*ic)(one, D2);
        const Form den = (*ic)(one, D1);
        VecPointwiseDivide(fallback.global_vec(), fallback.global_vec(), den.global_vec());
        const Form secant = secant_faces((*dC)(B1), (*dC)(B2), fallback);
        const Form u0 = U->zeros();
        const OpPtr T1 = d * i1->approximate_jacobian_left(u0, D1);
        Form phi = z.copy();
        phi.scale(g);
        const Real gravity = (*T1->pairing_adjoint())(phi).norm_max();
        for (const std::string option : {"none", "secant"}) {
            const auto i2 = option == "none"
                                ? InteriorProduct::create(U, H, s)
                                : InteriorProduct::create(U, H, s, MixingRatio{&D1},
                                                          ReferenceState{&D2, ReferenceFace::Supplied, &D1, &secant});
            const OpPtr T2 = d * i2->approximate_jacobian_left(u0, D2);
            Form R = (*T1->pairing_adjoint())(B1);
            R.axpy(1, (*T2->pairing_adjoint())(B2));
            const Real r = R.norm_max() / gravity;
            const std::string where = std::string(geom ? "geometric " : "") + option;
            if (option == "secant") EXPECT_LT(r, 1e-11) << where;
            else EXPECT_GT(r, 1e-6) << where;
        }
    }
}

TEST(GeometricCarrier, Validation)
{
    const int n = 2;
    const mp::Perturbed P{n, Real(0.1)};
    const auto mapped = [&](std::array<bool, 3> per, const GridMapping& m) {
        return mp::analytic_manifold(n, per, [&](auto& o) {
            o.map = P.map();
            o.jacobian = P.jacobian();
        }, {8, 8, 8}, m, 3);
    };
    // Dual-hosted n-forms with walls: limiters with a reference state hold in the cells that the walls cut, too
    // (their values are checked in test_cut_cell_references.cpp).
    {
        const mp::Terrain T{n};
        const auto M = mp::analytic_manifold(n, {true, false, true}, [&](auto& o) {
            o.map = T.map();
            o.jacobian = T.jacobian();
        }, {8, 8, 8}, GridMapping::straight_on_primal(), 3);
        const auto V = M->space(n, Orientation::Twisted);
        ASSERT_EQ(V->cells().complex, Complex::Dual);
        const Form ref = unit_density(V);
        EXPECT_NO_THROW((void)InteriorProduct::create(M->space(n - 1, Orientation::Twisted), V,
                                                      geometric(ExtrusionScheme::weno(5)), ReferenceState{&ref}));
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto limited = InteriorProduct::create(XS, V, geometric(ExtrusionScheme::weno(5), true, FaceBound::Positive),
                                                     ReferenceState{&ref});
        // The reference itself is transported as without the limiter.
        const Form X = test::random_form(XS);
        const Form plain = (*InteriorProduct::create(XS, V, geometric(ExtrusionScheme::weno(5)), ReferenceState{&ref}))(X, ref);
        Form difference = (*limited)(X, ref);
        difference.axpy(-1, plain);
        EXPECT_GT(plain.norm_max(), 1e-3);
        EXPECT_LT(difference.norm_max(), 1e-12 * plain.norm_max());
        // Lower degrees keep the reference path: no error.
        EXPECT_NO_THROW((void)InteriorProduct::create(M->space(n - 1, Orientation::Twisted), M->space(1, Orientation::Twisted),
                                                      geometric(ExtrusionScheme::weno(5))));
    }
    const auto M = mapped({true, true, true}, GridMapping::twisted_on_primal());
    const auto V = M->space(n, Orientation::Twisted);
    const auto XS = M->space(n - 1, Orientation::Twisted);
    const Form ref = unit_density(V);
    Form faces = M->space(n - 1, Orientation::Twisted)->zeros();
    faces.fill(1);
    // Supplied faces and limiters of an offset reference on a mapped geometry need the geometric carrier.
    EXPECT_THROW((void)InteriorProduct::create(XS, V, ExtrusionScheme::weno(5),
                                               ReferenceState{&ref, ReferenceFace::Supplied, nullptr, &faces}),
                 TypeError);
    EXPECT_THROW((void)InteriorProduct::create(XS, V, geometric(ExtrusionScheme::weno(5), false, FaceBound::Positive),
                                               ReferenceState{&ref}),
                 TypeError);
    EXPECT_NO_THROW((void)InteriorProduct::create(XS, V, geometric(ExtrusionScheme::weno(5)),
                                                  ReferenceState{&ref, ReferenceFace::Supplied, nullptr, &faces}));
    EXPECT_NO_THROW((void)InteriorProduct::create(XS, V, geometric(ExtrusionScheme::weno(5), true, FaceBound::Positive),
                                                  ReferenceState{&ref}));
    // A centered offset reference without the geometric carrier stays allowed.
    EXPECT_NO_THROW((void)InteriorProduct::create(XS, V, ExtrusionScheme::weno(5), ReferenceState{&ref}));
    EXPECT_NE(geometric(ExtrusionScheme::weno(5))->name().find("geometric"), std::string::npos);
}
