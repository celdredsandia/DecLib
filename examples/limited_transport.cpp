// A density and a tracer kept within local bounds up to the full Courant number.
//
// The density h and the tracer density q = sigma h are twisted 2-forms (cells),
// moved by a flux X that shears and compresses:
//
//     h_t + d G = 0,  q_t + d Q = 0.
//
// Each flux is limited inside the time step (LimitedFlux): it blends the
// upwind flux, which keeps bounds, with a WENO flux, which is accurate,
//
//     G = G_L + theta (G_H - G_L),
//
// as far as the bounds of every cell allow. The bounds come from the cell and
// its neighbours before the step:
//
// - for h, relative to the volume that X moves (the carrier {X}), so that h
//   grows where the flow compresses and nowhere else;
// - for q, relative to the density that G moves (the carrier {G, h}), so that
//   they are bounds of the mixing ratio sigma, whatever the flow does.
//
// One graph takes both steps, so its evaluation compiles into kernels and it
// has derivatives in h, q and the time step. The program checks every bound in
// every stage of SSP-RK3, at 0.8 of the largest step for which the upwind flux
// of h keeps them, and does the same without limiting. It fails if a bound of
// the limited run does not hold to round-off.
//
// The same program in Python is examples/limited_transport.py.
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <span>

#include <declib/declib.hpp>

using namespace declib;
using valuewise::divide;
using valuewise::multiply;

namespace {

const Real pi = 3.14159265358979323846;

Real largest(const Form& f)
{
    PetscReal v = 0;
    VecMax(f.global_vec(), nullptr, &v);
    return v;
}

Real smallest(const Form& f)
{
    PetscReal v = 0;
    VecMin(f.global_vec(), nullptr, &v);
    return v;
}

Real sum(const Form& f)
{
    PetscScalar v = 0;
    VecSum(f.global_vec(), &v);
    return PetscRealPart(v);
}

struct Worst {
    Real h = 0, sigma = 0, given = 0;
};

int run()
{
    const PetscInt N = 48;
    auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD,
                                          {.cells = {N, N}, .stencil_width = ExtrusionScheme::weno(5)->stencil_width() + 1});
    auto geom = stag::RectilinearGeometry<2>::create(topo, {.lengths = {1.0, 1.0}});
    auto M = DiscreteManifold::create(topo, geom, GridMapping::twisted_on_primal());
    const auto V = M->space(2, Orientation::Twisted), W = M->space(1, Orientation::Twisted);
    const auto d = ExteriorDerivative::create(W);

    const Form X = W->from_vector_field(
        [](std::span<const Real> x, std::span<Scalar> u) {
            const Real s = std::sin(pi * x[0]), t = std::sin(pi * x[1]);
            u[0] = s * s * std::sin(2 * pi * x[1]) + 0.25 * std::sin(2 * pi * x[0]);
            u[1] = -t * t * std::sin(2 * pi * x[0]);
        },
        FieldKind::NMinusOneForm);
    const auto density = [](std::span<const Real> x) { return std::hypot(x[0] - 0.35, x[1] - 0.4) < 0.2 ? 1.0 : 0.1; };
    const Form volume = V->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; });
    const Form h0 = V->from_function([&](std::span<const Real> x, std::span<Scalar> v) { v[0] = density(x); });
    const Form q0 = V->from_function([&](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = (x[0] + 0.3 * x[1] < 0.5 ? 2 : 1) * density(x);
    });

    // The step: X takes 0.8 of its volume from the cell that it empties most. The bounds of q ask the same of h: no
    // cell may give away more than it holds. The accurate flux takes a little more than the upwind one, so 0.8 and
    // not 1.
    const auto limited = LimitedFlux::create(V);
    const auto limiter = FluxLimiter::create(V);
    const auto outflow = [&](const Form& F) {
        Form out = V->zeros();
        limiter->outflow(F, out);
        return out;
    };
    const Real dt = 0.8 / largest(divide(outflow(X), volume));
    const Form time_step = limited->steps()->form(std::array<Scalar, 1>{dt});

    // One Euler step of (h, q), as a graph of h, q and the time step.
    const Expr h = Expr::argument(V, "h"), q = Expr::argument(V, "q");
    const Expr U = Expr::parameter(X, "X"), tau = Expr::parameter(time_step, "dt"), vol = Expr::parameter(volume, "volume");
    FaceValueOptions accurate_options;
    accurate_options.reconstruction = FaceReconstruction::Weno;
    const auto upwind = FaceValue::create(V), accurate = FaceValue::create(V, accurate_options);
    const auto euler = [&](bool limiting) {
        // A face value of h / volume times X, a face value of q / h times the flux of h.
        const Expr c = divide(h, vol), sigma = divide(q, h);
        Expr G = multiply((*accurate)({c, U}), U);
        if (limiting) G = (*limited)(h, multiply((*upwind)({c, U}), U), G, tau, {U, {}});
        Expr Q = multiply((*accurate)({sigma, G}), G);
        if (limiting) Q = (*limited)(q, multiply((*upwind)({sigma, G}), G), Q, tau, {G, h});
        const ScalarExpr step = component(tau, 0);
        return ComposedOperator::create({h - step * (*d)(G), q - step * (*d)(Q), G}, {h, q}, "Euler step");
    };

    // How far the values of `after` leave the range of each cell and its neighbours in `before`.
    const auto lower = NeighbourExtremum::create(V, Extremum::Minimum), upper = NeighbourExtremum::create(V, Extremum::Maximum);
    const auto excess = [&](const Form& before, const Form& after) {
        Form below = V->zeros(), above = V->zeros();
        lower->apply({&before}, below);
        upper->apply({&before}, above);
        below.axpy(-1, after);
        above.axpy(-1, after);
        return std::max(largest(below), -smallest(above));
    };
    Form moved = volume.copy(); // the volumes after the step
    moved.axpy(-dt, (*d)(X));

    bool ok = true;
    for (const bool limiting : {false, true}) {
        const ComposedPtr E = euler(limiting);
        MultiForm state(E->domains());
        state[0] = h0.copy();
        state[1] = q0.copy();
        Worst worst;
        // a state + (1 - a) (h, q) after an Euler step of x.
        const auto stage = [&](Real a, const MultiForm& x) {
            MultiForm y(E->ranges()), z = state.copy();
            E->apply(x, y);
            worst.h = std::max(worst.h, excess(divide(x[0], volume), divide(y[0], moved)));
            worst.sigma = std::max(worst.sigma, excess(divide(x[1], x[0]), divide(y[1], y[0])));
            worst.given = std::max(worst.given, dt * largest(divide(outflow(y[2]), x[0])));
            z.scale(a);
            for (std::size_t i = 0; i < 2; ++i) z[i].axpy(1 - a, y[i]);
            return z;
        };
        for (int k = 0; k < 40; ++k) state = stage(1.0 / 3, stage(0.75, stage(0, state))); // SSP-RK3
        const Form c = divide(state[0], volume), sigma = divide(state[1], state[0]);
        PetscPrintf(PETSC_COMM_WORLD, "%s: h / volume in [%.4f, %.4f], q / h in [%.6f, %.6f]\n",
                    limiting ? "limited" : "WENO alone", smallest(c), largest(c), smallest(sigma), largest(sigma));
        PetscPrintf(PETSC_COMM_WORLD,
                    "  worst stage: h leaves its bounds by %.1e, q / h by %.1e; a cell gives away %.2f of its h\n", worst.h,
                    worst.sigma, worst.given);
        ok = ok && std::abs(sum(state[0]) - sum(h0)) < 1e-12 && std::abs(sum(state[1]) - sum(q0)) < 1e-12;
        if (limiting) ok = ok && worst.given < 1 && worst.h < 1e-12 && worst.sigma < 1e-12;
    }
    if (!ok) PetscPrintf(PETSC_COMM_WORLD, "a bound or a sum does not hold\n");
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    if (PetscInitialize(&argc, &argv, nullptr, nullptr)) return 1;
    const int status = run();
    PetscFinalize();
    return status;
}
