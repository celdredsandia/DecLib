// Reference states in one kernel pass and exact Jacobians with a reference.
// An offset reference on scalar n-forms on pencils is applied in one pass of
// the kernel over the deviation, which adds the reference's face values
// (ReferenceState::single_pass); it agrees with the two-pass composition to
// round-off for every rule, velocity order and face order, on periodic and
// bounded grids, and on mapped grids with the geometric carrier, in apply()
// and in every linear map (linearization, derivative in X, transposes,
// assembly). Exact Jacobians with a reference: the derivative at the
// deviation for offset references (one and two passes, supplied faces,
// mapped grids) and ratio references with an unbounded MixingRatio, against
// central differences, through the Lie derivative's Taylor test, and the
// cases that stay Picard (limiters that read the reference).
#include "common.hpp"
#include "mapped_common.hpp"
#include "operator_contract.hpp"
#include "recon_spec.hpp"

using namespace declib;

namespace {

namespace mp = test::mapped;

std::shared_ptr<const ExtrusionScheme> spec_scheme(const std::string& spec, int velocity_order = 2,
                                                   bool geometric = false, FaceBound bound = FaceBound::None)
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    o.velocity_order = velocity_order;
    o.geometric_carrier = geometric;
    o.bound = bound;
    return ExtrusionScheme::create(o);
}

// The rules of the comparison: linear, differentiable and piecewise-smooth ones.
const char* const specs[] = {"centered", "centered4", "upwind", "weno5", "weno:5:z:eps=1e-6", "teno:6",
                             "limited:mc", "mp5", "ppm"};

// A positive smooth form plus a little noise.
Form smooth_form(const SpacePtr& V, Real shift = 0)
{
    Form a = test::from_components(V, [shift](std::span<const Real> x, std::span<Scalar> v) {
        Real s = 1.5 + shift;
        for (std::size_t q = 0; q < x.size(); ++q) s += 0.5 * std::sin(2 * test::pi * (x[q] + 0.21 * q));
        for (auto& c : v) c = s;
    });
    Form r = test::random_form(V);
    a.axpy(0.05, r);
    return a;
}

Real rel_diff(const Form& a, const Form& b) { return test::diff_max(a, b) / std::max<Real>(1, b.norm_max()); }

// Exterior values beyond walls (inflow data), smooth.
void set_inflow(Form& f, Real c)
{
    f.set_exterior_values(
        [c](std::span<const Real> x, std::span<Scalar> v) {
            Real s = 1 + c;
            for (std::size_t a = 0; a < x.size(); ++a) s += 0.3 * std::sin(3 * x[a] + a);
            for (auto& q : v) q = s;
        },
        test::components_kind(f.space()));
}

bool open_grid(const FormSpace& V)
{
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DMStagGetBoundaryTypes(V.dm(), &bt[0], &bt[1], &bt[2]);
    for (int a = 0; a < V.manifold().dimension(); ++a)
        if (bt[a] != DM_BOUNDARY_PERIODIC) return true;
    return false;
}

// max |D v - R| / max |D v| with R the Richardson extrapolation of central differences of F = i_X(.).
Real fd_error(const InteriorProduct& ip, const Form& X, const Form& a, const OpPtr& D, const Form& v, Real h)
{
    Form dv = D->range()->zeros();
    D->apply(v, dv);
    auto central = [&](Real s) {
        Form ap = a.copy(), am = a.copy();
        ap.axpy(s, v);
        am.axpy(-s, v);
        Form fp = ip(X, ap);
        const Form fm = ip(X, am);
        fp.axpy(-1, fm);
        fp.scale(1 / (2 * s));
        return fp;
    };
    Form r = central(h / 2);
    r.scale(Real(4) / 3);
    r.axpy(Real(-1) / 3, central(h));
    return test::diff_max(r, dv) / std::max<Real>(dv.norm_max(), 1e-300);
}

// One and two passes of the same interior product with reference `rs` agree: apply, linearization,
// derivative in X, transposes and assembly (and the derivative in the form where there is one).
void compare_passes(const SpacePtr& XS, const SpacePtr& V, const std::shared_ptr<const ExtrusionScheme>& s,
                    ReferenceState rs, const Form& X, const Form& a, const std::string& what)
{
    SCOPED_TRACE(what);
    rs.single_pass = true;
    const auto one = InteriorProduct::create(XS, V, s, rs);
    rs.single_pass = false;
    const auto two = InteriorProduct::create(XS, V, s, rs);
    const Real tol = 1e-12;
    EXPECT_LT(rel_diff((*one)(X, a), (*two)(X, a)), tol) << "apply";
    const Form v = test::random_form(V);
    const Form Y = test::random_form(XS);
    const Form w = test::random_form(one->range());
    const OpPtr L1 = one->linearization(X, a), L2 = two->linearization(X, a);
    EXPECT_LT(rel_diff((*L1)(v), (*L2)(v)), tol) << "linearization";
    Form t1 = V->zeros(), t2 = V->zeros();
    L1->apply_transpose(w, t1);
    L2->apply_transpose(w, t2);
    EXPECT_LT(rel_diff(t1, t2), tol) << "linearization transpose";
    EXPECT_LT(rel_diff(one->linearization_lift(X, a), two->linearization_lift(X, a)), tol) << "lift";
    const OpPtr J1 = one->approximate_jacobian_left(X, a), J2 = two->approximate_jacobian_left(X, a);
    EXPECT_LT(rel_diff((*J1)(Y), (*J2)(Y)), tol) << "derivative in X";
    Form y1 = XS->zeros(), y2 = XS->zeros();
    J1->apply_transpose(w, y1);
    J2->apply_transpose(w, y2);
    EXPECT_LT(rel_diff(y1, y2), tol) << "derivative in X transpose";
    {
        Mat A1 = J1->assemble(MATAIJ), A2 = J2->assemble(MATAIJ);
        Form z1 = one->range()->zeros(), z2 = one->range()->zeros();
        MatMult(A1, Y.global_vec(), z1.global_vec());
        MatMult(A2, Y.global_vec(), z2.global_vec());
        EXPECT_LT(rel_diff(z1, z2), tol) << "assembled derivative in X";
        MatDestroy(&A1);
        MatDestroy(&A2);
    }
    if (s->is_bilinear()) EXPECT_LT(rel_diff((*one->fix_right(a))(Y), (*two->fix_right(a))(Y)), tol) << "fix_right";
    if (one->has_exact_jacobian_right()) {
        EXPECT_TRUE(two->has_exact_jacobian_right());
        EXPECT_LT(rel_diff((*one->exact_jacobian_right(X, a))(v), (*two->exact_jacobian_right(X, a))(v)), tol)
            << "exact Jacobian";
    }
}

} // namespace

// Every rule, velocity orders 2 and 4, centered faces of order 2 and 4
// and supplied faces, periodic or bounded (inflow data on the
// walls), forms of degree n hosted on either complex (dual-hosted forms
// with walls fall back to two passes; the comparison holds either way)
// and of lower degree (two passes).
static void compare_on_rectilinear_grids(int n, bool walls, const GridMapping& m)
{
    for (const auto& [periodic, layout] : test::grid_kinds) {
        if (periodic == walls) continue;
        const PetscInt N = n == 1 ? 16 : n == 2 ? 8 : 6;
        const auto M = test::make_manifold(n, N, periodic, m, 1, PETSC_COMM_WORLD, 3, layout);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        Form X = test::random_form(XS);
        if (!periodic) X.set_exterior_values([](std::span<const Real>, std::span<Scalar> v) {
            for (auto& q : v) q = 0.3;
        }, FieldKind::NMinusOneForm);
        for (int k = n == 3 ? n : 1; k <= n; ++k)
            for (Orientation ori : {Orientation::Straight, Orientation::Twisted}) {
                const auto V = M->space(k, ori);
                Form ref = smooth_form(V), a = smooth_form(V, 0.2);
                if (open_grid(*V)) {
                    set_inflow(ref, 0);
                    set_inflow(a, 0.1);
                }
                const auto range = M->space(FormType{k - 1, ori, V->type().bundle});
                const Form faces = smooth_form(range);
                for (const char* spec : specs)
                    for (int vo : {2, 4}) {
                        if (n == 3 && vo == 4) continue;
                        DECLIB_SWEEP_COMBINATION();
                        const auto s = spec_scheme(spec, vo);
                        const std::string what = std::to_string(n) + "D " + test::mapping_name(m) + " " +
                                                 test::grid_label(periodic, layout) + " k=" +
                                                 std::to_string(k) + " " + to_string(V->type()) + " " +
                                                 s->name();
                        for (int fo : {2, 4}) {
                            ReferenceState rs{&ref};
                            rs.face_order = fo;
                            compare_passes(XS, V, s, rs, X, a, what + " faces " + std::to_string(fo));
                        }
                        const bool cut = !periodic && V->cells().complex == Complex::Dual;
                        if (k == n && !cut) {
                            ReferenceState rs{&ref, ReferenceFace::Supplied};
                            rs.face_values = &faces;
                            compare_passes(XS, V, s, rs, X, a, what + " supplied");
                        }
                    }
            }
    }
}

// A test per dimension, boundary and mapping: together they compile kernels for hours when no cache holds them.
TEST(SinglePass, AgreesWithTwoPasses1D)
{
    for (const bool walls : {false, true})
        for (const auto& m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            compare_on_rectilinear_grids(1, walls, m);
}
TEST(SinglePass, AgreesWithTwoPasses2DPeriodicStraight)
{
    compare_on_rectilinear_grids(2, false, GridMapping::straight_on_primal());
}
TEST(SinglePass, AgreesWithTwoPasses2DPeriodicTwisted)
{
    compare_on_rectilinear_grids(2, false, GridMapping::twisted_on_primal());
}
TEST(SinglePass, AgreesWithTwoPasses2DWallsStraight)
{
    compare_on_rectilinear_grids(2, true, GridMapping::straight_on_primal());
}
TEST(SinglePass, AgreesWithTwoPasses2DWallsTwisted)
{
    compare_on_rectilinear_grids(2, true, GridMapping::twisted_on_primal());
}
TEST(SinglePass, AgreesWithTwoPasses3DStraight)
{
    compare_on_rectilinear_grids(3, false, GridMapping::straight_on_primal());
}
TEST(SinglePass, AgreesWithTwoPasses3DTwisted)
{
    compare_on_rectilinear_grids(3, false, GridMapping::twisted_on_primal());
}

TEST(SinglePass, AgreesWithTwoPassesOnMappedGrids)
{
    // With the geometric carrier on a perturbed periodic map and on the
    // terrain-following box (walls at the ground and the lid), flux and
    // vector velocities.
    for (int n = 2; n <= 2; ++n) {
        const mp::Perturbed P{n, Real(0.1)};
        const mp::Terrain T{n};
        for (bool terrain : {false, true}) {
            const auto M = mp::analytic_manifold(n, {true, !terrain, true}, [&](auto& o) {
                o.map = terrain ? T.map() : P.map();
                o.jacobian = terrain ? T.jacobian() : P.jacobian();
            }, {8, 8, 1}, GridMapping::twisted_on_primal(), 3);
            const auto V = M->space(n, Orientation::Twisted);
            Form ref = smooth_form(V), a = smooth_form(V, 0.2);
            if (terrain) {
                set_inflow(ref, 0);
                set_inflow(a, 0.1);
            }
            for (bool flux : {true, false}) {
                const auto XS = flux ? M->space(n - 1, Orientation::Twisted)
                                     : M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
                const Form X = test::random_form(XS);
                for (const char* spec : {"upwind", "weno:5:z:eps=1e-6", "ppm", "centered"}) {
                    const auto s = spec_scheme(spec, 2, true);
                    const std::string what = std::string(terrain ? "terrain" : "perturbed") +
                                             (flux ? " flux " : " vector ") + s->name();
                    compare_passes(XS, V, s, ReferenceState{&ref}, X, a, what);
                }
            }
        }
    }
}

TEST(ReferenceJacobians, MatchCentralDifferences)
{
    // The exact Jacobian with an offset reference (one and two passes,
    // centered faces of order 2 and 4, supplied faces) and with a ratio
    // reference with an unbounded MixingRatio, on periodic and bounded grids,
    // velocity orders 2 and 4.
    for (bool periodic : {true, false}) {
        const auto M = test::make_manifold(2, 10, periodic, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
        const auto XS = M->space(1, Orientation::Twisted);
        const auto V = M->space(2, Orientation::Twisted);
        const Form X = test::random_form(XS);
        Form ref = smooth_form(V), a = smooth_form(V, 0.2), rho = smooth_form(V, 0.5), rho_ref = smooth_form(V, 0.7);
        if (!periodic) {
            set_inflow(ref, 0);
            set_inflow(a, 0.1);
            set_inflow(rho, 0.3);
            set_inflow(rho_ref, 0.5);
        }
        const Form v = test::random_form(V);
        const Form faces = smooth_form(M->space(1, Orientation::Twisted));
        for (const char* spec : {"weno:5:jiang_shu:eps=1e-6", "weno:5:z:eps=1e-6", "teno:6:smooth:eps=1e-6"})
            for (int vo : {2, 4}) {
                const auto s = spec_scheme(spec, vo);
                const std::string what = s->name() + (periodic ? " periodic" : " bounded");
                for (bool single : {true, false})
                    for (int fo : {2, 4}) {
                        ReferenceState rs{&ref};
                        rs.face_order = fo;
                        rs.single_pass = single;
                        const auto ip = InteriorProduct::create(XS, V, s, rs);
                        ASSERT_TRUE(ip->has_exact_jacobian_right()) << what;
                        EXPECT_LT(fd_error(*ip, X, a, ip->exact_jacobian_right(X, a), v, 1e-5), 1e-7)
                            << what << " offset, faces " << fo << (single ? " one pass" : " two passes");
                    }
                ReferenceState sup{&ref, ReferenceFace::Supplied};
                sup.face_values = &faces;
                const auto ips = InteriorProduct::create(XS, V, s, sup);
                EXPECT_LT(fd_error(*ips, X, a, ips->exact_jacobian_right(X, a), v, 1e-5), 1e-7) << what << " supplied";
                ReferenceState rr{&ref};
                rr.carrier = &rho_ref;
                const auto ipr = InteriorProduct::create(XS, V, s, MixingRatio{&rho}, rr);
                ASSERT_TRUE(ipr->has_exact_jacobian_right()) << what;
                EXPECT_LT(fd_error(*ipr, X, a, ipr->exact_jacobian_right(X, a), v, 1e-5), 1e-7) << what << " ratio";
            }
    }
    // Mapped grid with the geometric carrier.
    const mp::Perturbed P{2, Real(0.1)};
    const auto M = mp::analytic_manifold(2, {true, true, true}, [&](auto& o) {
        o.map = P.map();
        o.jacobian = P.jacobian();
    }, {10, 10, 1}, GridMapping::twisted_on_primal(), 3);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(2, Orientation::Twisted);
    const Form X = test::random_form(XS);
    const Form ref = smooth_form(V), a = smooth_form(V, 0.2), v = test::random_form(V);
    for (bool geometric : {false, true}) {
        const auto ip = InteriorProduct::create(XS, V, spec_scheme("weno:5:z:eps=1e-6", 2, geometric), ReferenceState{&ref});
        EXPECT_LT(fd_error(*ip, X, a, ip->exact_jacobian_right(X, a), v, 1e-5), 1e-7)
            << "mapped" << (geometric ? " geometric" : "");
    }
}

TEST(ReferenceJacobians, LieDerivativeContracts)
{
    // The composed Lie derivative with a reference: exact Jacobian (Taylor
    // test of the contract) for the smooth Jiang-Shu weights, offset
    // references of every degree and a ratio reference with an unbounded
    // mixing ratio; at the reference state itself the exact Jacobian of the
    // offset family is the Jacobian at the deviation zero.
    const auto s = spec_scheme("weno:5:jiang_shu:eps=1e-2", 4);
    // The remainder is pre-asymptotic at the default first step on the bounded grid (with and without a
    // reference); from 1e-3 it drops by 4 per halving, that of the second derivative from 2.5e-5.
    test::ContractOptions co;
    co.taylor_step = 1e-3;
    co.second_taylor_step = 2.5e-5;
    for (bool periodic : {true, false}) {
        const auto M = test::make_manifold(2, 10, periodic, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD,
                                           s->stencil_width());
        const auto XS = M->space(1, Orientation::Twisted);
        const Form X = test::random_form(XS);
        for (int k = 1; k <= 2; ++k) {
            const auto V = M->space(k, Orientation::Twisted);
            const Form ref = smooth_form(V), a = smooth_form(V, 0.2);
            LieOptions lo;
            lo.reference.form = &ref;
            const auto L = LieDerivative::create(X, V, s, lo);
            const std::string what = std::string(periodic ? "periodic" : "bounded") + " k=" + std::to_string(k);
            EXPECT_TRUE(L->has_exact_jacobian()) << what;
            test::check_nonlinear_contract(*L, a, what + " offset", co);
            // Exact and Picard differ away from the reference.
            const Form v = test::random_form(V);
            EXPECT_GT(test::diff_max((*L->approximate_jacobian(a))(v), (*L->jacobian(a))(v)), 1e-6) << what;
        }
        const auto V = M->space(2, Orientation::Twisted);
        const Form ref = smooth_form(V), rho_ref = smooth_form(V, 0.7), rho = smooth_form(V, 0.5),
                   a = smooth_form(V, 0.2);
        LieOptions lo;
        lo.reference.form = &ref;
        lo.reference.carrier = &rho_ref;
        lo.mixing_ratio.carrier = &rho;
        const auto L = LieDerivative::create(X, V, s, lo);
        EXPECT_TRUE(L->has_exact_jacobian());
        test::check_nonlinear_contract(*L, a, std::string(periodic ? "periodic" : "bounded") + " ratio", co);
    }
}

TEST(ReferenceJacobians, LimitersThatReadTheReferenceTakeTheActiveBranch)
{
    // Limiters that clip against the reference pick branches: no exact Jacobian, and the derivative of the active
    // branch against central differences at small steps, which keep the branch.
    const auto M = test::make_manifold(2, 8, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(2, Orientation::Twisted);
    const Form X = test::random_form(XS);
    const Form ref = smooth_form(V), a = smooth_form(V, 0.2), rho = smooth_form(V, 0.5), rho_ref = smooth_form(V, 0.7);
    const Form v = test::random_form(V);
    // FaceBound with an offset reference (the upwind rule is limited too).
    for (const char* spec : {"upwind", "weno:5:z:eps=1e-6"}) {
        const auto ip = InteriorProduct::create(XS, V, spec_scheme(spec, 2, false, FaceBound::Positive),
                                                ReferenceState{&ref});
        EXPECT_FALSE(ip->has_exact_jacobian_right()) << spec;
        EXPECT_THROW((void)ip->exact_jacobian_right(X, a), TypeError) << spec;
        ASSERT_TRUE(ip->has_piecewise_jacobian_right()) << spec;
        EXPECT_LT(fd_error(*ip, X, a, ip->piecewise_jacobian_right(X, a), v, 1e-6), 1e-7) << spec;
        LieOptions lo;
        lo.reference.form = &ref;
        EXPECT_FALSE(LieDerivative::create(X, V, spec_scheme(spec, 2, false, FaceBound::Positive), lo)
                         ->has_exact_jacobian())
            << spec;
    }
    // Bounds of a ratio reference.
    ReferenceState rr{&ref};
    rr.carrier = &rho_ref;
    const auto s = spec_scheme("weno:5:z:eps=1e-6");
    const auto ipb = InteriorProduct::create(XS, V, s, MixingRatio{&rho, 0, 10}, rr);
    EXPECT_FALSE(ipb->has_exact_jacobian_right());
    EXPECT_LT(fd_error(*ipb, X, a, ipb->derivative_in_form(X, a), v, 1e-6), 1e-7);
    // A mixing ratio without a reference has the derivative of the active branch (no exact one).
    const auto ipm = InteriorProduct::create(XS, V, s, MixingRatio{&rho});
    EXPECT_FALSE(ipm->has_exact_jacobian_right());
    EXPECT_NO_THROW((void)ipm->derivative_in_form(X, a));
}


