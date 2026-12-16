"""1D periodic transport of a density by a given flux on a mapped grid.

S (cell integrals of rho) on primal cells; flux values F at vertices.
Variant 'true': F = point values of the velocity (cross-paired star output).
Variant 'mass': F_M = D F (the mass-star numbers, D = [-1,26,-1]/24 pairing).
Face values of the density by centred order 4 or linear upwind order 5.
"""
import numpy as np, sys

A = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15   # map amplitude
Phi  = lambda s: s + A*np.sin(2*np.pi*s)/(2*np.pi)
dPhi = lambda s: 1 + A*np.cos(2*np.pi*s)
vel  = lambda x: 1 + 0.3*np.sin(2*np.pi*x)
rho0 = lambda x: np.exp(np.sin(2*np.pi*x))

gq, gw = np.polynomial.legendre.leggauss(6)

def init(N):
    h = 1.0/N; s0 = np.arange(N)*h
    s = s0[:, None] + 0.5*h*(gq[None, :] + 1)
    return (0.5*h*gw[None, :]*rho0(Phi(s))*dPhi(s)).sum(1)

def face(Aavg, scheme):
    r = lambda k: np.roll(Aavg, -k)          # A_{j+k}
    # face j-1/2 is vertex j, between cells j-1 and j (velocity > 0: upwind = j-1)
    if scheme == 'c4':
        return (-r(-2) + 7*r(-1) + 7*r(0) - r(1))/12
    if scheme == 'u5':
        return (2*r(-3) - 13*r(-2) + 47*r(-1) + 27*r(0) - 3*r(1))/60

def run(N, variant, scheme, T=0.25):
    h = 1.0/N; sv = np.arange(N)*h
    F = vel(Phi(sv))
    if variant == 'mass':
        F = (-np.roll(F, 1) + 26*F - np.roll(F, -1))/24
    jac = dPhi(sv)
    def rhs(S):
        rs = face(S/h, scheme)               # rho_s at vertices
        flux = rs/jac*F                      # rho * v
        return -(np.roll(flux, -1) - flux)
    S = init(N); dt = 0.2*h; n = int(round(T/dt)); dt = T/n
    for _ in range(n):
        k1 = rhs(S); k2 = rhs(S+0.5*dt*k1); k3 = rhs(S+0.5*dt*k2); k4 = rhs(S+dt*k3)
        S = S + dt/6*(k1+2*k2+2*k3+k4)
    return S

Nref = 4096
for scheme in ('c4', 'u5'):
    ref = run(Nref, 'true', scheme)
    for variant in ('true', 'mass'):
        prev = None; out = []
        for N in (32, 64, 128, 256):
            e = np.abs(run(N, variant, scheme) - ref.reshape(N, -1).sum(1)).max()*N
            out.append(f"N={N:4d} err={e:.3e}" + (f" rate={np.log2(prev/e):.2f}" if prev else ""))
            prev = e
        print(f"map A={A} scheme={scheme} flux={variant}: " + "; ".join(out))
