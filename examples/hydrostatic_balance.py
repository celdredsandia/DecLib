"""Discrete hydrostatic balance of a two-density model: thermal shallow water at rest.

The depth h and the buoyancy density S = s h are twisted 2-forms (cells),
transported by the interior product of an extrusion reconstruction. The
momentum tendency of a state at rest is, on every face f,

    h_f dB_h + S_f dB_S,    B_h = *S / 2,  B_S = *h / 2 + b,

with h_f and S_f the face densities of the reconstruction and B the
Bernoulli functions at the cell centres. A state is a discrete equilibrium
when this vanishes on every face, from either upwind side. Two ways to get
one:

1. Where the rest state is a pointwise relation between the B's (uniform
   buoyancy: h + b constant), set the cell centre values and apply the
   inverse star. Every rule is then balanced, with no reference; the de Rham
   map of the same depth is not an equilibrium.
2. Otherwise keep the cells and give the buoyancy flux a ratio reference
   whose face ratio is the secant S_f / h_f = -dB_h / dB_S of the state
   (``reference_carrier`` and ``reference_face_values``).

The same program in C++ is examples/hydrostatic_balance.cpp.
"""

import math

import numpy as np

import declib as dl

h0, s0 = 0.75, 9.8


def mountain(x, y):
    return 0.15 * math.exp(-((x - 0.5) ** 2 + (y - 0.45) ** 2) / 0.04)


weno = dl.ExtrusionScheme(dl.Reconstruction.WENO5)
topo = dl.StagTopology((32, 32), stencil_width=weno.stencil_width)
M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=(1.0, 1.0)), dl.GridMapping.twisted_on_primal())
H = M.space(2, dl.Orientation.TWISTED)  # h and S on the cells
C = H.dual_space()                      # B at the cell centres
F = M.space(1, dl.Orientation.TWISTED)  # fluxes on the faces
star_H, star_C, dC = dl.HodgeStar(H), dl.HodgeStar(C), dl.ExteriorDerivative(C)
ih = dl.InteriorProduct(F, H, weno)
b = C.from_function(mountain)


def bernoulli_differences(h, S):
    Bh, BS = star_H(S), star_H(h)
    Bh.vec.scale(0.5)
    BS.vec.scale(0.5)
    BS.axpy(1.0, b)
    return dC(Bh).vec.getArray().copy(), dC(BS).vec.getArray().copy()


def face_residual(iS, h, S):
    """max |h_f dB_h + S_f dB_S| / max |h_f dB_h|, for both upwind sides of a unit flux."""
    dBh, dBS = bernoulli_differences(h, S)
    worst = 0.0
    for sign in (1.0, -1.0):
        unit = F.zeros().fill(sign)
        th, tS = ih(unit, h).vec.getArray() * dBh, iS(unit, S).vec.getArray() * dBS
        worst = max(worst, np.abs(th + tS).max() / np.abs(th).max())
    return worst


# 1. Uniform buoyancy: the cells from centre values are an equilibrium for every rule.
depth = lambda x, y: h0 - mountain(x, y)
buoyancy = lambda x, y: s0 * (h0 - mountain(x, y))
h_c, S_c = star_C(C.from_function(depth)), star_C(C.from_function(buoyancy))
h_d, S_d = H.from_function(depth), H.from_function(buoyancy)
r_derham, r_centre = face_residual(ih, h_d, S_d), face_residual(ih, h_c, S_c)
print(f"uniform buoyancy, WENO5:  de Rham cells {r_derham:.2e}   centre values {r_centre:.2e}")
assert r_centre < 1e-12

# 2. Buoyancy following the mountain: a ratio reference with secant face ratios balances any cells.
h = H.from_function(lambda x, y: h0)
S = H.from_function(lambda x, y: h0 * s0 * math.exp(-2 * mountain(x, y) / h0))
dBh, dBS = bernoulli_differences(h, S)
unit = F.zeros().fill(1.0)
centered = dl.InteriorProduct(F, H, dl.ExtrusionScheme(dl.Reconstruction.CENTERED))
ratio = centered(unit, S).vec.getArray() / centered(unit, h).vec.getArray()
use = np.abs(dBS) > 1e-12 * np.abs(dBS).max()  # where dB_S vanishes, so does dB_h: keep the centered ratio
ratio[use] = -dBh[use] / dBS[use]
secant = F.zeros()
secant.vec.setArray(ratio)
iS = dl.InteriorProduct(F, H, weno, carrier=h, reference=S, reference_carrier=h, reference_face_values=secant)
plain, balanced = face_residual(ih, h, S), face_residual(iS, h, S)
print(f"buoyancy over the mountain, WENO5:  plain {plain:.2e}   secant ratio reference {balanced:.2e}")
assert balanced < 1e-12
