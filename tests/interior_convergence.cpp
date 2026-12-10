// Convergence study of the extrusion interior product and the Lie
// derivative: prints the relative max-norm error and observed rate for each
// dimension, form degree, velocity representation, reconstruction and
// velocity order on the periodic unit cube, or on an open box with inflow
// data. Not part of CTest; run
//
//     ./build/tests/declib_interior_convergence [dims] [mapping] [N] [recon] [eps] [grid] [lengths] [geometry] [stencil]
//
// with dims a subset of "123" (default all), mapping "straight" or
// "twisted" (default straight), N the coarsest grid (three grids N, 2N,
// 4N; 0 for the defaults), recon a comma-separated list of reconstruction
// specs (centered, upwind, weno3, weno5, weno:<order>:<weights>; see
// recon_spec.hpp; default centered,weno3,weno5), eps the WENO epsilon coefficient (default 1), grid "periodic"
// (default), "primal" (open box, uniform primal cells) or "dual" (open box,
// uniform dual cells; 3h/2 primal cells at the walls), "shifted_dual" or
// "shifted_both" (open box, shifted wall layouts), lengths "unit"
// (default) or "aniso" (box lengths 1, 0.5, 2: dx != dy != dz), and
// geometry "rectilinear" (default), "perturbed" (the periodic sine-perturbed
// AnalyticGeometry of the mapped-geometry tests, eps 0.1; grid and lengths
// ignored), "polynomial" (its PolynomialGeometry interpolant of degree 3;
// "polynomial1" and "polynomial2" for degrees 1 and 2) or
// "annulus" (polar or cylindrical coordinates on r in [1, 2], theta in
// [0, pi/2], with inflow data; grid gives the reference layout, lengths
// ignored), and stencil "pencil" (default), "block" or "directional" (ExtrusionStencil). On
// mapped geometries the extrusion runs on the reference grid. On open boxes the
// Lie error of dual-hosted k-forms, k >= 1, prints n/a (see errors()).
#include <cstdlib>
#include <cstring>
#include <string>

#include "mapped_common.hpp"
#include "recon_spec.hpp"

using namespace declib;

namespace {

enum class Rep { Flux, Vector };

Real weno_epsilon = 1;
bool periodic = true;
test::AxisLayout layout = test::AxisLayout::UniformPrimal;
bool aniso = false;
std::string geometry = "rectilinear";
ExtrusionStencil stencil = ExtrusionStencil::Pencil;

const char* rep_name(Rep r) { return r == Rep::Flux ? "flux" : "vector"; }

struct Errors {
    Real ix = 0; // i_X alpha
    Real lie = 0; // L_X alpha
};

Errors errors(int n, int k, PetscInt N, const GridMapping& m, Rep rep, const std::string& recon, int vorder)
{
    ExtrusionScheme::Options o;
    o.weno_epsilon = weno_epsilon;
    test::apply_recon_spec(recon, o);
    o.velocity_order = vorder;
    o.stencil = stencil;
    const auto s = ExtrusionScheme::create(o);
    const Real L[3] = {1, aniso ? Real(0.5) : Real(1), aniso ? Real(2) : Real(1)};
    namespace mp = test::mapped;
    // Open boxes: one more cell for the exterior values of d alpha, and 3 for dual-hosted forms.
    const int width = periodic ? s->stencil_width() : std::max(s->stencil_width() + 1, 3);
    std::shared_ptr<const DiscreteManifold> M;
    const mp::Perturbed P{n, Real(0.1)};
    if (geometry == "perturbed")
        M = mp::analytic_manifold(n, {true, true, true}, [&](auto& op) {
            op.map = P.map();
            op.jacobian = P.jacobian();
        }, {N, N, N}, m, width);
    else if (geometry.rfind("polynomial", 0) == 0) {
        const int degree = geometry == "polynomial1" ? 1 : geometry == "polynomial2" ? 2 : 3;
        M = mp::polynomial_manifold(n, {true, true, true}, P.map(), [degree](auto& op) { op.degree = degree; },
                                    {N, N, N}, m, width);
    }
    else if (geometry == "annulus")
        M = mp::analytic_manifold(n, {false, false, false}, [&](auto& op) {
            mp::annulus(n, op);
            op.map = mp::polar(n);
            for (int a = 0; a < n; ++a) op.layout[static_cast<std::size_t>(a)] = layout;
        }, {N, N, N}, m, width);
    else
        M = test::make_box_manifold(n, {N, N, N}, {L[0], L[1], L[2]}, {periodic, periodic, periodic}, m, width,
                                    {layout, layout, layout});
    const auto U = test::smooth_velocity();
    // The velocity is a flux (twisted (n-1)-form) or a straight tangent vector 0-form.
    const SpacePtr XS = rep == Rep::Flux ? M->space(n - 1, Orientation::Twisted)
                                         : M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
    const FieldKind xk = rep == Rep::Flux ? FieldKind::NMinusOneForm : FieldKind::Components;
    Form X = XS->from_vector_field(test::vector_of(U, n), xk, {6});
    // On the annulus a smooth non-periodic form (and its derivative), else a periodic one.
    const bool annulus = geometry == "annulus";
    const test::TrigForm w{n, k};
    const FormFunction value = annulus ? mp::smooth_form(n, k) : w.value();
    const auto V = M->space(k, Orientation::Straight);
    Form a = test::from_components(V, value, {6});
    if (!periodic) {
        X.set_exterior_values(test::vector_of(U, n), xk, {6});
        a.set_exterior_values(value, test::components_kind(*V), {6});
    }
    Errors e;
    // L_X alpha = i_X d alpha + d i_X alpha; R(d i_X alpha) = d R(i_X alpha) exactly.
    Form lie = V->zeros(), want_lie = V->zeros();
    if (k >= 1) {
        const auto ip = InteriorProduct::create(XS, V, s);
        const Form got = (*ip)(X, a);
        const Form want = test::from_components(ip->range(), test::interior_of(U, value, n, k), {6});
        e.ix = test::diff_max(got, want) / want.norm_max();
        const OpPtr d = ExteriorDerivative::create(ip->range());
        lie.axpy(1, (*d)(got));
        want_lie.axpy(1, (*d)(want));
    }
    if (k < n) {
        const OpPtr d = ExteriorDerivative::create(V);
        const auto ip = InteriorProduct::create(XS, d->range(), s);
        const test::TrigForm w1{n, k};
        const FormFunction derivative = annulus ? mp::smooth_form_derivative(n, k) : w1.derivative();
        lie.axpy(1, (*ip)(X, (*d)(a)));
        want_lie.axpy(1, test::from_components(V, test::interior_of(U, derivative, n, k + 1), {6}));
    }
    if (!periodic) {
        // With inflow data (and the cut cells of dual-hosted forms) through the operator itself.
        lie = V->zeros();
        LieDerivative::create(X, V, s)->apply(a, lie);
    }
    // On an open box the reference d R(i_X alpha) of a dual-hosted k-form, k >= 1, does not hold the
    // de Rham map on the cut cells at the walls (test_inflow.cpp measures that case against the exact
    // Lie derivative of a constant velocity): no Lie error there.
    if (!periodic && k >= 1 && V->cells().complex == Complex::Dual) e.lie = -1;
    else e.lie = test::diff_max(lie, want_lie) / want_lie.norm_max();
    return e;
}

} // namespace

int main(int argc, char** argv)
{
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    {
        const std::string dims = argc > 1 ? argv[1] : "123";
        const bool twisted = argc > 2 && std::strcmp(argv[2], "twisted") == 0;
        const PetscInt base = argc > 3 ? std::atoi(argv[3]) : 0; // coarsest grid, 0 for the defaults
        const std::string specs = argc > 4 && argv[4][0] ? argv[4] : "centered,weno3,weno5";
        weno_epsilon = argc > 5 ? std::atof(argv[5]) : 1;
        const std::string grid = argc > 6 ? argv[6] : "periodic";
        periodic = grid == "periodic";
        layout = grid == "dual"           ? test::AxisLayout::UniformDual
                 : grid == "shifted_dual" ? test::AxisLayout::ShiftedDual
                 : grid == "shifted_both" ? test::AxisLayout::ShiftedBoth
                                          : test::AxisLayout::UniformPrimal;
        aniso = argc > 7 && std::strcmp(argv[7], "aniso") == 0;
        geometry = argc > 8 ? argv[8] : "rectilinear";
        if (argc > 9 && std::strcmp(argv[9], "block") == 0) stencil = ExtrusionStencil::Block;
        if (argc > 9 && std::strcmp(argv[9], "directional") == 0) stencil = ExtrusionStencil::Directional;
        if (geometry == "perturbed" || geometry.rfind("polynomial", 0) == 0) periodic = true;
        if (geometry == "annulus") periodic = false;
        const GridMapping m = twisted ? GridMapping::twisted_on_primal() : GridMapping::straight_on_primal();
        PetscPrintf(PETSC_COMM_WORLD, "%-3s %-2s %-6s %-14s %-2s | %-28s | %-28s\n", "n", "k", "X", "recon", "u",
                    "i_X alpha: errors, rates", "L_X alpha: errors, rates");
        for (char dc : dims) {
            const int n = dc - '0';
            const PetscInt c0 = base > 0 ? base : (n == 1 ? 32 : n == 2 ? 16 : 8);
            const PetscInt grids[3] = {c0, 2 * c0, 4 * c0};
            for (int k = 0; k <= n; ++k)
                for (Rep rep : {Rep::Flux, Rep::Vector})
                    for (const std::string& r : test::split_specs(specs))
                        for (int vo : {2, 4, 6}) {
                            Errors e[3];
                            for (int g = 0; g < 3; ++g) e[g] = errors(n, k, grids[g], m, rep, r, vo);
                            auto rate = [](Real a, Real b) { return a > 0 && b > 0 ? std::log2(a / b) : 0.0; };
                            char ix[64] = "-", lie[64];
                            if (k >= 1)
                                std::snprintf(ix, sizeof ix, "%.1e %5.2f %5.2f", e[2].ix, rate(e[0].ix, e[1].ix),
                                              rate(e[1].ix, e[2].ix));
                            if (e[2].lie < 0) std::snprintf(lie, sizeof lie, "n/a");
                            else
                                std::snprintf(lie, sizeof lie, "%.1e %5.2f %5.2f", e[2].lie, rate(e[0].lie, e[1].lie),
                                              rate(e[1].lie, e[2].lie));
                            PetscPrintf(PETSC_COMM_WORLD, "%-3d %-2d %-6s %-14s %-2d | %-28s | %-28s\n", n, k,
                                        rep_name(rep), r.c_str(), vo, ix, lie);
                        }
        }
    }
    PetscFinalize();
    return 0;
}
