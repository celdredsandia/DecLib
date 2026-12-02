// Convergence study of the extrusion interior product and the Lie
// derivative: prints the relative max-norm error and observed rate for each
// dimension, form degree, velocity representation, reconstruction and
// velocity order on the periodic unit cube. Not part of CTest; run
//
//     ./build/tests/declib_interior_convergence [dims] [mapping] [N] [recon] [eps]
//
// with dims a subset of "123" (default all), mapping "straight" or
// "twisted" (default straight), N the coarsest grid (three grids N, 2N,
// 4N; 0 for the defaults), recon one of centered, weno3, weno5 (default
// all) and eps the WENO epsilon coefficient (default 1).
#include <cstdlib>
#include <cstring>
#include <string>

#include "common.hpp"

using namespace declib;

namespace {

enum class Rep { Flux, Circulation, Vector };

Real weno_epsilon = 1;

const char* rep_name(Rep r) { return r == Rep::Flux ? "flux" : r == Rep::Circulation ? "circ" : "vector"; }

struct Errors {
    Real ix = 0; // i_X alpha
    Real lie = 0; // L_X alpha
};

Errors errors(int n, int k, PetscInt N, const GridMapping& m, Rep rep, Reconstruction recon, int vorder)
{
    ExtrusionScheme::Options o;
    o.reconstruction = recon;
    o.velocity_order = vorder;
    o.weno_epsilon = weno_epsilon;
    const auto s = ExtrusionScheme::create(o);
    const auto M = test::make_manifold(n, N, true, m, 1, PETSC_COMM_WORLD, s->stencil_width());
    const auto U = test::smooth_velocity();
    SpacePtr XS;
    FormFunction xf;
    switch (rep) {
    case Rep::Flux: XS = M->space(n - 1, Orientation::Twisted), xf = test::flux_of(U, n); break;
    case Rep::Circulation: XS = M->space(1, Orientation::Straight), xf = test::circulation_of(U, n); break;
    case Rep::Vector:
        XS = M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
        xf = test::vector_of(U, n);
        break;
    }
    const Form X = XS->from_function(xf, {6});
    const test::TrigForm w{n, k};
    const auto V = M->space(k, Orientation::Straight);
    const Form a = V->from_function(w.value(), {6});
    Errors e;
    // L_X alpha = i_X d alpha + d i_X alpha; R(d i_X alpha) = d R(i_X alpha) exactly.
    Form lie = V->zeros(), want_lie = V->zeros();
    if (k >= 1) {
        const auto ip = InteriorProduct::create(XS, V, s);
        const Form got = (*ip)(X, a);
        const Form want = ip->range()->from_function(test::interior_of(U, w.value(), n, k), {6});
        e.ix = test::diff_max(got, want) / want.norm_max();
        const OpPtr d = ExteriorDerivative::create(ip->range());
        lie.axpy(1, (*d)(got));
        want_lie.axpy(1, (*d)(want));
    }
    if (k < n) {
        const OpPtr d = ExteriorDerivative::create(V);
        const auto ip = InteriorProduct::create(XS, d->range(), s);
        const test::TrigForm w1{n, k};
        lie.axpy(1, (*ip)(X, (*d)(a)));
        want_lie.axpy(1, V->from_function(test::interior_of(U, w1.derivative(), n, k + 1), {6}));
    }
    e.lie = test::diff_max(lie, want_lie) / want_lie.norm_max();
    return e;
}

const char* recon_name(Reconstruction r)
{
    switch (r) {
    case Reconstruction::Centered: return "centered";
    case Reconstruction::Upwind: return "upwind";
    case Reconstruction::WENO3: return "weno3";
    case Reconstruction::WENO5: return "weno5";
    }
    return "";
}

} // namespace

int main(int argc, char** argv)
{
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    {
        const std::string dims = argc > 1 ? argv[1] : "123";
        const bool twisted = argc > 2 && std::strcmp(argv[2], "twisted") == 0;
        const PetscInt base = argc > 3 ? std::atoi(argv[3]) : 0; // coarsest grid, 0 for the defaults
        const std::string only = argc > 4 ? argv[4] : "";         // reconstruction to run, empty for all
        weno_epsilon = argc > 5 ? std::atof(argv[5]) : 1;
        const GridMapping m = twisted ? GridMapping::twisted_on_primal() : GridMapping::straight_on_primal();
        PetscPrintf(PETSC_COMM_WORLD, "%-3s %-2s %-6s %-9s %-2s | %-28s | %-28s\n", "n", "k", "X", "recon", "u",
                    "i_X alpha: errors, rates", "L_X alpha: errors, rates");
        for (char dc : dims) {
            const int n = dc - '0';
            const PetscInt c0 = base > 0 ? base : (n == 1 ? 32 : n == 2 ? 16 : 8);
            const PetscInt grids[3] = {c0, 2 * c0, 4 * c0};
            for (int k = 0; k <= n; ++k)
                for (Rep rep : {Rep::Flux, Rep::Circulation, Rep::Vector})
                    for (Reconstruction r : {Reconstruction::Centered, Reconstruction::WENO3, Reconstruction::WENO5})
                        for (int vo : {2, 4, 6}) {
                            if (!only.empty() && only != recon_name(r)) continue;
                            Errors e[3];
                            for (int g = 0; g < 3; ++g) e[g] = errors(n, k, grids[g], m, rep, r, vo);
                            auto rate = [](Real a, Real b) { return a > 0 && b > 0 ? std::log2(a / b) : 0.0; };
                            char ix[64] = "-", lie[64];
                            if (k >= 1)
                                std::snprintf(ix, sizeof ix, "%.1e %5.2f %5.2f", e[2].ix, rate(e[0].ix, e[1].ix),
                                              rate(e[1].ix, e[2].ix));
                            std::snprintf(lie, sizeof lie, "%.1e %5.2f %5.2f", e[2].lie, rate(e[0].lie, e[1].lie),
                                          rate(e[1].lie, e[2].lie));
                            PetscPrintf(PETSC_COMM_WORLD, "%-3d %-2d %-6s %-9s %-2d | %-28s | %-28s\n", n, k,
                                        rep_name(rep), recon_name(r), vo, ix, lie);
                        }
        }
    }
    PetscFinalize();
    return 0;
}
