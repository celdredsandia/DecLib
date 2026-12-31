"""A 2:1 non-conforming face interface in 3D: a coarse and a fine block side
by side along x, walls in y, periodic in z (a solid torus, Betti 1, 1, 0, 0),
and the same with x periodic too (two interfaces, Betti 1, 2, 1, 0).  Edges
that lie in the interface are the delicate case."""
import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
from complexes import (Block, embedding, selection_columns, betti, glued_d, hodge_laplacian_sym,
                       face_transfer, kron_all, P0, P1, P1_parabolic)


def build(N, two_interfaces, spec, rng=None):
    per = (False, False, True)
    c = Block((N, N, N), h=(1.0 / N,) * 3, periodic=per)
    f = Block((2 * N,) * 3, h=(0.5 / N,) * 3, periodic=per)
    n = 3
    nb = [c.size[k] + f.size[k] for k in range(n + 1)]
    liftc = lambda T, k: sp.hstack([T, sp.csr_matrix((T.shape[0], f.size[k]))], format="csr")
    liftf = lambda T, k: sp.hstack([sp.csr_matrix((T.shape[0], c.size[k])), T], format="csr")
    db = [sp.block_diag([c.d(k), f.d(k)], format="csr") for k in range(n)]
    star = [np.concatenate([c.star(k), f.star(k)]) for k in range(n + 1)]
    if rng is not None:
        star = [s * rng.uniform(0.5, 2.0, s.size) for s in star]
    Sb = [sp.diags(s) for s in star]
    E, free = [], []
    for k in range(n):
        Tc = [liftc(c.trace(k, 0, 1), k)] + ([liftc(c.trace(k, 0, 0), k)] if two_interfaces else [])
        Tf = [liftf(f.trace(k, 0, 0), k)] + ([liftf(f.trace(k, 0, 1), k)] if two_interfaces else [])
        kind, X = spec[k]
        if kind == "R":
            slaves = np.concatenate([selection_columns(T) for T in Tc]); M = sp.vstack([X @ T for T in Tf])
        else:
            slaves = np.concatenate([selection_columns(T) for T in Tf]); M = sp.vstack([X @ T for T in Tc])
        Ek, fk = embedding(nb[k], slaves, M); E.append(Ek); free.append(fk)
    E.append(sp.identity(nb[n], format="csr")); free.append(np.arange(nb[n]))
    dg, sub = [], []
    for k in range(n):
        d, r = glued_d(db[k], E[k], E[k + 1], free[k + 1]); dg.append(d); sub.append(r)
    Sg = [sp.csr_matrix(E[k].T @ Sb[k] @ E[k]) for k in range(n + 1)]
    return dg, Sg, max(sub), [E[k].shape[1] for k in range(n + 1)]


def specs(N):
    fb = Block((N, N), periodic=(False, True))          # the interface, axes (y, z)
    R = [face_transfer(fb, k, "R") for k in range(3)]
    P = [face_transfer(fb, k, "P") for k in range(3)]
    # edges along z split by a conservative parabola instead of in halves: not the partner of linear vertices
    Pz = sp.block_diag([kron_all([P1(N), P0(N, True)]), kron_all([P0(N), P1_parabolic(N)])], format="csr")
    return {
        "coarse trace = sum of the fine trace, every degree": {k: ("R", R[k]) for k in range(3)},
        "fine trace = Whitney interpolant, every degree": {k: ("P", P[k]) for k in range(3)},
        "vertices interpolated, edges and faces summed": {0: ("P", P[0]), 1: ("R", R[1]), 2: ("R", R[2])},
        "vertices and edges interpolated, faces summed": {0: ("P", P[0]), 1: ("P", P[1]), 2: ("R", R[2])},
        "z edges split by parabolas (not the partner)": {0: ("P", P[0]), 1: ("P", Pz), 2: ("P", P[2])},
    }


for N in (3,):
    for two, name, expect in ((False, "solid torus, one interface", (1, 1, 0, 0)), (True, "thick torus, two interfaces", (1, 2, 1, 0))):
        print(f"\n{name}, coarse block {N}^3, fine block {2 * N}^3, expected Betti {expect}")
        print(f"  {'interface condition':52s} {'range':>8s} {'dd':>8s} {'Betti':>15s} {'ker L_k':>13s} {'random star':>13s}")
        for label, spec in specs(N).items():
            dg, Sg, sub, sizes = build(N, two, spec)
            dd = max(abs(dg[k + 1] @ dg[k]).max() for k in range(2))
            bet = betti(dg, sizes)
            kers = []
            for rng in (None, np.random.default_rng(2)):
                dg2, Sg2, _, _ = build(N, two, spec, rng)
                ker = []
                for k in range(4):
                    A, S = hodge_laplacian_sym(dg2, Sg2, k)
                    w = la.eigh(A.toarray(), S.toarray(), eigvals_only=True)
                    ker.append(int((np.abs(w) < 1e-9 * np.abs(w).max()).sum()))
                kers.append(str(tuple(ker)))
            print(f"  {label:52s} {sub:8.1e} {dd:8.1e} {str(tuple(bet)):>15s} {kers[0]:>13s} {kers[1]:>13s}")
