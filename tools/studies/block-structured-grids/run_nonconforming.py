"""A 2:1 non-conforming interface in 2D.  Two blocks, coarse (N x N) and fine
(2N x 2N), side by side and periodic in x, so there are two coarse-fine
interfaces.  The interface condition slaves one side's trace to the other's
through a transfer operator.  Structure is exact when the transfers commute
with d; accuracy then depends on the star."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la
from complexes import (Block, embedding, selection_columns, betti, glued_d, hodge_laplacian_sym,
                       R0, R1, P0, P1, P0_cubic, P1_parabolic, rank)


def build(N, py, spec):
    """spec[k] = ('R', matrix fine->coarse) or ('P', matrix coarse->fine) for k = 0, 1."""
    c = Block((N, N), h=(1.0 / N, 1.0 / N), periodic=(False, py))
    f = Block((2 * N, 2 * N), h=(0.5 / N, 0.5 / N), periodic=(False, py))
    nb = [c.size[k] + f.size[k] for k in range(3)]
    liftc = lambda T, k: sp.hstack([T, sp.csr_matrix((T.shape[0], f.size[k]))], format="csr")
    liftf = lambda T, k: sp.hstack([sp.csr_matrix((T.shape[0], c.size[k])), T], format="csr")
    db = [sp.block_diag([c.d(k), f.d(k)], format="csr") for k in range(2)]
    Sb = [sp.diags(np.concatenate([c.star(k), f.star(k)])) for k in range(3)]
    E, free = [], []
    for k in range(2):
        Tc = [liftc(c.trace(k, 0, 1), k), liftc(c.trace(k, 0, 0), k)]
        Tf = [liftf(f.trace(k, 0, 0), k), liftf(f.trace(k, 0, 1), k)]
        kind, X = spec[k]
        if kind == "R":
            slaves = np.concatenate([selection_columns(T) for T in Tc]); M = sp.vstack([X @ T for T in Tf])
        else:
            slaves = np.concatenate([selection_columns(T) for T in Tf]); M = sp.vstack([X @ T for T in Tc])
        Ek, fk = embedding(nb[k], slaves, M); E.append(Ek); free.append(fk)
    E.append(sp.identity(nb[2], format="csr")); free.append(np.arange(nb[2]))
    dg, sub = [], []
    for k in range(2):
        d, r = glued_d(db[k], E[k], E[k + 1], free[k + 1]); dg.append(d); sub.append(r)
    Sg = [sp.csr_matrix(E[k].T @ Sb[k] @ E[k]) for k in range(3)]
    return dict(c=c, f=f, db=db, Sb=Sb, E=E, dg=dg, sub=max(sub), Sg=Sg, sizes=[E[k].shape[1] for k in range(3)])


def variants(N, py):
    v = {
        "coarse trace = sum of the fine trace (fine side free)": {0: ("R", R0(N, py)), 1: ("R", R1(N, py))},
        "fine trace = Whitney interpolant of the coarse trace": {0: ("P", P0(N, py)), 1: ("P", P1(N, py))},
        "vertices interpolated, edges summed": {0: ("P", P0(N, py)), 1: ("R", R1(N, py))},
    }
    if py:
        v["cubic vertices with their parabolic edge partner"] = {0: ("P", P0_cubic(N)), 1: ("P", P1_parabolic(N))}
        v["linear vertices with parabolic edges (not partners)"] = {0: ("P", P0(N, True)), 1: ("P", P1_parabolic(N))}
        v["cubic vertices with halved edges (not partners)"] = {0: ("P", P0_cubic(N)), 1: ("P", P1(N, True))}
    v["vertices injected, edges interpolated (not partners)"] = {0: ("R", R0(N, py)), 1: ("P", P1(N, py))}
    return v


print("Structure, N = 4.  'range' is the part of d(coupled space) outside the coupled space; 'ker L_k' counts zero eigenvalues (geometric stars, then stars scaled by random factors in [0.5, 2]).")
for py, name, expect in ((False, "strip with walls", (1, 1, 0)), (True, "torus", (1, 2, 1))):
    print(f"\n{name}, expected Betti {expect}")
    print(f"  {'interface condition':56s} {'range':>8s} {'dd':>8s} {'Betti':>11s} {'ker L_k':>10s} {'random star':>12s}")
    for label, spec in variants(4, py).items():
        m = build(4, py, spec)
        dd = abs(m["dg"][1] @ m["dg"][0]).max()
        bet = betti(m["dg"], m["sizes"])
        kers = []
        rng = np.random.default_rng(1)
        for Sg in (m["Sg"], [sp.csr_matrix(m["E"][k].T @ sp.diags(m["Sb"][k].diagonal() * rng.uniform(0.5, 2.0, m["Sb"][k].shape[0])) @ m["E"][k]) for k in range(3)]):
            ker = []
            for k in range(3):
                A, S = hodge_laplacian_sym(m["dg"], Sg, k)
                w = la.eigh(A.toarray(), S.toarray(), eigvals_only=True)
                ker.append(int((np.abs(w) < 1e-9 * np.abs(w).max()).sum()))
            kers.append(str(tuple(ker)))
        print(f"  {label:56s} {m['sub']:8.1e} {dd:8.1e} {str(tuple(bet)):>11s} {kers[0]:>10s} {kers[1]:>12s}")


PHASE = 0.6


def coords(m, k):
    out = []
    for blk, x0 in ((m["c"], 0.0), (m["f"], 1.0)):
        for t in blk.types[k]:
            X = blk.coords(t).copy(); X[:, 0] += x0; out.append(X)
    return np.vstack(out)


def poisson_vertices(m):
    """(-Laplace + 1) u = f for a straight 0-form on the primal vertices, natural walls."""
    X = coords(m, 0)
    uex = np.sin(np.pi * X[:, 0] + PHASE) * np.cos(np.pi * X[:, 1])
    fb = (2 * np.pi ** 2 + 1) * uex
    E0 = m["E"][0]
    A = m["dg"][0].T @ m["Sg"][1] @ m["dg"][0] + m["Sg"][0]
    u = spla.spsolve(sp.csc_matrix(A), E0.T @ (m["Sb"][0] @ fb))
    e = E0 @ u - uex
    return np.sqrt(e @ (m["Sb"][0] @ e)), abs(e).max()


def poisson_cells(m):
    """(-Laplace + 1) p = f for a 0-form on the dual vertices (cell centres), p = 0 on the walls:
    star_1 u = d_1^T p, d_1 u + area p = area f."""
    X = coords(m, 2)
    pex = np.sin(np.pi * X[:, 0] + PHASE) * np.sin(np.pi * X[:, 1])
    area = 1.0 / m["Sb"][2].diagonal()
    rhs = np.concatenate([np.zeros(m["sizes"][1]), area * (2 * np.pi ** 2 + 1) * pex])
    K = sp.bmat([[m["Sg"][1], -m["dg"][1].T], [m["dg"][1], sp.diags(area)]], format="csc")
    p = spla.spsolve(K, rhs)[m["sizes"][1]:]
    e = p - pex
    return np.sqrt(e @ (area * e)), abs(e).max()


def first_eigs(m):
    """First nonzero eigenvalue of L_0 and of L_2 (those of L_1 are the union of the two)."""
    out = []
    A0 = sp.csc_matrix(m["dg"][0].T @ m["Sg"][1] @ m["dg"][0])
    S1inv = spla.inv(sp.csc_matrix(m["Sg"][1]))
    B = m["Sg"][2] @ m["dg"][1]
    A2 = sp.csc_matrix(B @ S1inv @ B.T)
    for A, S in ((A0, sp.csc_matrix(m["Sg"][0])), (A2, sp.csc_matrix(m["Sg"][2]))):
        w = spla.eigsh(A, k=8, M=S, sigma=6.0, which="LM", return_eigenvectors=False)
        w = np.sort(w[w > 1.0])
        out.append(abs(w[0] - np.pi ** 2))
    return out


def rate(errs):
    return ["  -  "] + [f"{np.log2(errs[i - 1] / errs[i]):5.2f}" for i in range(1, len(errs))]


print("\nAccuracy on the strip with the assembled block stars (diagonal stars of each block, summed through E)")
conf = lambda N: build_conforming(N)


def build_conforming(N):
    """Reference: both blocks N x N, identified cell by cell."""
    c = Block((N, N), h=(1.0 / N, 1.0 / N))
    m = {}
    nb = [2 * c.size[k] for k in range(3)]
    liftc = lambda T, k: sp.hstack([T, sp.csr_matrix((T.shape[0], c.size[k]))], format="csr")
    liftf = lambda T, k: sp.hstack([sp.csr_matrix((T.shape[0], c.size[k])), T], format="csr")
    db = [sp.block_diag([c.d(k), c.d(k)], format="csr") for k in range(2)]
    Sb = [sp.diags(np.tile(c.star(k), 2)) for k in range(3)]
    E, free = [], []
    for k in range(2):
        Tc = [liftc(c.trace(k, 0, 1), k), liftc(c.trace(k, 0, 0), k)]
        Tf = [liftf(c.trace(k, 0, 0), k), liftf(c.trace(k, 0, 1), k)]
        Ek, fk = embedding(nb[k], np.concatenate([selection_columns(T) for T in Tf]), sp.vstack(Tc)); E.append(Ek); free.append(fk)
    E.append(sp.identity(nb[2], format="csr")); free.append(np.arange(nb[2]))
    dg = [glued_d(db[k], E[k], E[k + 1], free[k + 1])[0] for k in range(2)]
    Sg = [sp.csr_matrix(E[k].T @ Sb[k] @ E[k]) for k in range(3)]
    return dict(c=c, f=c, db=db, Sb=Sb, E=E, dg=dg, Sg=Sg, sizes=[E[k].shape[1] for k in range(3)])


Ns = (8, 16, 32, 64)
cases = [("conforming, both blocks N x N", lambda N: build_conforming(N))]
for label in ("coarse trace = sum of the fine trace (fine side free)", "fine trace = Whitney interpolant of the coarse trace"):
    cases.append((label, lambda N, label=label: build(N, False, variants(N, False)[label])))
for test, fn in (("0-form on primal vertices", poisson_vertices), ("0-form on dual vertices (cell centres)", poisson_cells)):
    print(f"\n  Poisson, {test}: L2 error (rate), max error (rate), N = {Ns}")
    for label, mk in cases:
        res = [fn(mk(N)) for N in Ns]
        l2 = [r[0] for r in res]; mx = [r[1] for r in res]
        print(f"    {label:56s}")
        print("      L2  " + "  ".join(f"{e:.2e} ({r})" for e, r in zip(l2, rate(l2))))
        print("      max " + "  ".join(f"{e:.2e} ({r})" for e, r in zip(mx, rate(mx))))

Ne = (8, 16, 32, 64)
print(f"\n  First nonzero eigenvalue of the Hodge Laplacian (exact pi^2), error (rate), N = {Ne}")
for label, mk in cases:
    res = np.array([first_eigs(mk(N)) for N in Ne])
    print(f"    {label}")
    for i, k in enumerate((0, 2)):
        print(f"      k = {k}: " + "  ".join(f"{e:.2e} ({r})" for e, r in zip(res[:, i], rate(res[:, i]))))
