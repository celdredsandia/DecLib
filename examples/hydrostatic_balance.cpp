// Discrete hydrostatic balance of a two-density model: thermal shallow water at rest.
//
// The depth h and the buoyancy density S = s h are twisted 2-forms (cells),
// transported by the interior product of an extrusion reconstruction. The
// momentum tendency of a state at rest is, on every face f,
//
//     h_f dB_h + S_f dB_S,    B_h = *S / 2,  B_S = *h / 2 + b,
//
// with h_f and S_f the face densities of the reconstruction and B the
// Bernoulli functions at the cell centres (straight dual 0-forms). A state
// is a discrete equilibrium when this vanishes on every face, from either
// upwind side. Two ways to get one:
//
// 1. Where the rest state is a pointwise relation between the B's (uniform
//    buoyancy: h + b constant), set the cell centre values and apply the
//    inverse star: h = *^{-1}(h0 - b). Every rule is then balanced, with no
//    reference; the de Rham map of the same depth is not an equilibrium.
// 2. Otherwise (buoyancy varying with the bottom) keep the cells however
//    they were set and give the buoyancy flux a ratio reference whose face
//    ratio is the secant S_f / h_f = -dB_h / dB_S of the state
//    (ReferenceState with a carrier and ReferenceFace::Supplied). Every
//    member (s_ref + c) h of the family is then transported with the face
//    ratio s_f + c, whatever face density the scheme gives h.
//
// The program prints the face residual relative to the size of one term,
// and fails if a balanced case is not balanced to round-off.
#include <cmath>
#include <cstdio>
#include <memory>

#include <declib/declib.hpp>

using namespace declib;

namespace {

const Real h0 = 0.75, s0 = 9.8;

Real mountain(Real x, Real y) { return 0.15 * std::exp(-((x - 0.5) * (x - 0.5) + (y - 0.45) * (y - 0.45)) / 0.04); }

// max |h_f dB_h + S_f dB_S| / max |h_f dB_h| over the faces, for both upwind sides of a unit flux.
Real face_residual(const InteriorProduct& ih, const InteriorProduct& iS, const Form& h, const Form& S,
                   const Form& dBh, const Form& dBS)
{
    Real worst = 0;
    for (Real sign : {1.0, -1.0}) {
        Form unit = ih.left()->zeros();
        unit.fill(sign);
        Form th = ih(unit, h), tS = iS(unit, S);
        VecPointwiseMult(th.global_vec(), th.global_vec(), dBh.global_vec());
        VecPointwiseMult(tS.global_vec(), tS.global_vec(), dBS.global_vec());
        const Real scale = th.norm_max();
        th.axpy(1, tS);
        worst = std::max(worst, th.norm_max() / scale);
    }
    return worst;
}

} // namespace

int main(int argc, char** argv)
{
    if (PetscInitialize(&argc, &argv, nullptr, nullptr)) return 1;
    int status = 0;
    {
        const auto weno = ExtrusionScheme::weno(5);
        auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, {.cells = {32, 32}, .stencil_width = weno->stencil_width()});
        auto geom = stag::RectilinearGeometry<2>::create(topo, {.lengths = {1.0, 1.0}});
        auto M = DiscreteManifold::create(topo, geom, GridMapping::twisted_on_primal());
        const auto H = M->space(2, Orientation::Twisted); // h and S on the cells
        const auto C = H->dual_space();                  // B at the cell centres
        const auto F = M->space(1, Orientation::Twisted); // fluxes on the faces
        const OpPtr star_H = HodgeStar::create(H), star_C = HodgeStar::create(C);
        const OpPtr dC = ExteriorDerivative::create(C);
        const auto ih = InteriorProduct::create(F, H, weno);

        // The Bernoulli differences dB_h and dB_S of a state.
        auto bernoulli = [&](const Form& h, const Form& S, const Form& b, Form& dBh, Form& dBS) {
            Form Bh = (*star_H)(S), BS = (*star_H)(h);
            Bh.scale(0.5);
            BS.scale(0.5);
            BS.axpy(1, b);
            dBh = (*dC)(Bh);
            dBS = (*dC)(BS);
        };

        // 1. Uniform buoyancy, h + b = h0: the cells from centre values are an equilibrium for every rule.
        {
            const Form b = C->from_function([](auto x, auto v) { v[0] = mountain(x[0], x[1]); });
            const auto depth = [](auto x, auto v) { v[0] = h0 - mountain(x[0], x[1]); };
            const auto buoyancy = [](auto x, auto v) { v[0] = s0 * (h0 - mountain(x[0], x[1])); };
            const Form h_centre = (*star_C)(C->from_function(depth)), S_centre = (*star_C)(C->from_function(buoyancy));
            const Form h_derham = H->from_function(depth), S_derham = H->from_function(buoyancy);
            Form dBh = F->zeros(), dBS = F->zeros();
            bernoulli(h_derham, S_derham, b, dBh, dBS);
            const Real r_derham = face_residual(*ih, *ih, h_derham, S_derham, dBh, dBS);
            bernoulli(h_centre, S_centre, b, dBh, dBS);
            const Real r_centre = face_residual(*ih, *ih, h_centre, S_centre, dBh, dBS);
            PetscPrintf(PETSC_COMM_WORLD, "uniform buoyancy, WENO5:  de Rham cells %.2e   centre values %.2e\n",
                        double(r_derham), double(r_centre));
            if (!(r_centre < 1e-12)) status = 1;
        }

        // 2. Buoyancy following the mountain, h = h0: a ratio reference with secant faces balances any cells.
        {
            const Form b = C->from_function([](auto x, auto v) { v[0] = mountain(x[0], x[1]); });
            const Form h = H->from_function([](auto, auto v) { v[0] = h0; });
            const Form S = H->from_function([](auto x, auto v) { v[0] = h0 * s0 * std::exp(-2 * mountain(x[0], x[1]) / h0); });
            Form dBh = F->zeros(), dBS = F->zeros();
            bernoulli(h, S, b, dBh, dBS);
            const Real plain = face_residual(*ih, *ih, h, S, dBh, dBS);
            // The secant face ratio -dB_h / dB_S, and the centered ratio where dB_S vanishes (so does dB_h).
            Form unit = F->zeros();
            unit.fill(1);
            const auto ic = InteriorProduct::create(F, H, ExtrusionScheme::centered());
            Form secant = ic->operator()(unit, S);
            {
                const Form hc = (*ic)(unit, h);
                VecPointwiseDivide(secant.global_vec(), secant.global_vec(), hc.global_vec());
                const Real scale = dBS.norm_max();
                PetscInt n = 0;
                VecGetLocalSize(secant.global_vec(), &n);
                const PetscScalar *p, *q;
                PetscScalar* o;
                VecGetArrayRead(dBh.global_vec(), &p);
                VecGetArrayRead(dBS.global_vec(), &q);
                VecGetArray(secant.global_vec(), &o);
                for (PetscInt i = 0; i < n; ++i)
                    if (std::abs(q[i]) > 1e-12 * scale) o[i] = -p[i] / q[i];
                VecRestoreArray(secant.global_vec(), &o);
                VecRestoreArrayRead(dBS.global_vec(), &q);
                VecRestoreArrayRead(dBh.global_vec(), &p);
            }
            // The reference is the state itself (S over h); the carrier is the live depth.
            const auto iS = InteriorProduct::create(F, H, weno, MixingRatio{&h},
                                                    ReferenceState{&S, ReferenceFace::Supplied, &h, &secant});
            const Real balanced = face_residual(*ih, *iS, h, S, dBh, dBS);
            PetscPrintf(PETSC_COMM_WORLD, "buoyancy over the mountain, WENO5:  plain %.2e   secant ratio reference %.2e\n",
                        double(plain), double(balanced));
            if (!(balanced < 1e-12)) status = 1;
        }
    }
    PetscFinalize();
    return status;
}
