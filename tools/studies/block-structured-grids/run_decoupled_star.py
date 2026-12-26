"""A discrete geometric star that works with a local projection.

Cell-matrix stars for 1-forms in 2D (the family of the discrete geometric
star): on a cell with edge chords a_i and pieces of dual edges
b_i = R(x_c - m_i) (rotated chords from the edge midpoints to the cell
point x_c), every symmetric M with M A = B is exact for uniform fields
(sum_i b_i a_i^T = V I for any x_c).

  standard    x_c = mean of the corners, M = B B^T / V + gamma (I - A A^+)
  decoupled   in the cells next to a glued face, x_c is moved onto the
              normal of the interface edge through its midpoint, so that
              b_e is parallel to a_e, and the member of the family whose
              row of e is diagonal is taken:
              M = |b_e| / |a_e|  (+)  B' (A'^T B')^-1 B'^T + gamma (I - A' A'^+)

With the decoupled star the two parts of the dual edge of an interface
edge are collinear and in a fixed ratio, so the local projection (weights:
the diagonal of the block stars) is the star-orthogonal one.

Checked on two mapped blocks with a kinked interface (run_mapped_interface)
and on the cubed sphere (run_cubed_sphere), cells flattened to their planes."""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
from run_conforming import glue
from run_cubed_sphere import PANELS, cluster_error
import run_mapped_interface as rm

ROT = lambda v: np.array([-v[1], v[0]])
area = lambda P: 0.5 * abs(sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P))))


def flatten(Vs):
    """Coordinates of a cell's four corners (00, 10, 01, 11) in its own plane."""
    Vs = np.asarray(Vs, dtype=float)
    if Vs.shape[1] == 2:
        return Vs
    o = Vs.mean(axis=0)
    e1 = (Vs[1] - Vs[0]) + (Vs[3] - Vs[2]); e1 /= np.linalg.norm(e1)
    n = np.cross(Vs[3] - Vs[0], Vs[2] - Vs[1]); n /= np.linalg.norm(n)
    e2 = np.cross(n, e1)
    return np.stack([(Vs - o) @ e1, (Vs - o) @ e2], axis=1)


EDGES = ((0, 1), (2, 3), (0, 2), (1, 3))       # bottom, top, left, right as corner pairs
STATS = {"corner_fallback": 0, "min_eig": np.inf}


def cell_matrix(P, glued_edges):
    """(M, kites, V): the 4 x 4 star of the cell, the part of each corner's dual cell, the area."""
    A = np.array([P[j] - P[i] for i, j in EDGES]); m = np.array([0.5 * (P[i] + P[j]) for i, j in EDGES])
    c0 = P.mean(axis=0)
    V = area([P[0], P[1], P[3], P[2]])

    def build(dec):
        if len(dec) == 0:
            xc = c0
        elif len(dec) == 1:
            e = dec[0]; n = ROT(A[e]) / np.linalg.norm(A[e])
            xc = m[e] + n * ((c0 - m[e]) @ n)
        else:
            e, f = dec
            xc = np.linalg.solve(np.array([A[e], A[f]]), np.array([A[e] @ m[e], A[f] @ m[f]]))
        B = np.array([ROT(xc - m[i]) for i in range(4)])
        B *= np.sign(np.sum(A * B, axis=1))[:, None]
        if np.any(np.sum(A * B, axis=1) <= 1e-12 * V):
            return None
        assert np.abs(B.T @ A - V * np.eye(2)).max() < 1e-10 * V
        rest = [i for i in range(4) if i not in dec]
        M = np.zeros((4, 4))
        for e in dec:
            M[e, e] = np.linalg.norm(B[e]) / np.linalg.norm(A[e])
        Ar, Br = A[rest], B[rest]
        G = Ar.T @ Br
        if abs(G[0, 1] - G[1, 0]) > 1e-9 * V or np.linalg.eigvalsh(0.5 * (G + G.T)).min() <= 1e-9 * V:
            return None
        Mr = Br @ np.linalg.solve(G, Br.T)
        if len(rest) > 2:
            gamma = np.trace(Mr) / len(rest)
            Mr = Mr + gamma * (np.eye(len(rest)) - Ar @ np.linalg.solve(Ar.T @ Ar, Ar.T))
        M[np.ix_(rest, rest)] = Mr
        if np.linalg.eigvalsh(M).min() <= 0:
            return None
        kites = [area([P[v], m[e1], xc, m[e2]]) for v, (e1, e2) in enumerate(((0, 2), (0, 3), (1, 2), (1, 3)))]
        return M, kites

    out = build(list(glued_edges))
    if out is None and len(glued_edges) == 2:          # a corner of the block: decouple one of the two edges only
        STATS["corner_fallback"] += 1
        out = build([glued_edges[0]])
    assert out is not None, "no valid decoupled cell matrix"
    STATS["min_eig"] = min(STATS["min_eig"], np.linalg.eigvalsh(out[0]).min() / np.trace(out[0]))
    return out[0], out[1], V


def block_stars(f, N, glued_faces, decoupled):
    """Stars of degrees 0, 1, 2 on one block; glued_faces: subset of 'left', 'right', 'bottom', 'top'."""
    xi = np.arange(N + 1) / N
    X, Y = np.meshgrid(xi, xi, indexing="ij")
    pts = f(X.ravel(), Y.ravel()).reshape(N + 1, N + 1, -1)
    nxe = N * (N + 1)
    EX = lambda i, j: i * (N + 1) + j
    EY = lambda i, j: nxe + i * N + j
    S0 = np.zeros((N + 1) ** 2); S1 = np.zeros((2 * nxe, 2 * nxe)); S2 = np.zeros(N * N)
    for i in range(N):
        for j in range(N):
            P = flatten([pts[i, j], pts[i + 1, j], pts[i, j + 1], pts[i + 1, j + 1]])
            g = []
            if decoupled:
                if j == 0 and "bottom" in glued_faces: g.append(0)
                if j == N - 1 and "top" in glued_faces: g.append(1)
                if i == 0 and "left" in glued_faces: g.append(2)
                if i == N - 1 and "right" in glued_faces: g.append(3)
            assert len(g) <= 2
            M, kites, V = cell_matrix(P, g)
            ei = [EX(i, j), EX(i, j + 1), EY(i, j), EY(i + 1, j)]
            S1[np.ix_(ei, ei)] += M
            for v, (di, dj) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
                S0[(i + di) * (N + 1) + j + dj] += kites[v]
            S2[i * N + j] = 1.0 / V
    return sp.diags(S0).tocsr(), sp.csr_matrix(S1), sp.diags(S2).tocsr()


def setup(maps, faces, N, decoupled):
    blk, (E0, E1), _, _, _ = glue(maps, N)
    stars = [block_stars(f, N, fc, decoupled) for f, fc in zip(maps, faces)]
    S = [sp.block_diag([s[k] for s in stars]).toarray() for k in range(3)]
    db = [sp.block_diag([blk.d(k)] * len(maps)).toarray() for k in range(2)]
    return blk, [E0.toarray(), E1.toarray()], S, db


def analyse(maps, faces, N, decoupled, exact0, exact2, alpha=None):
    blk, E, S, db = setup(maps, faces, N, decoupled)
    res = {}
    P = {}
    for name in ("exact", "local"):
        P[name] = []
        for k in range(2):
            lam = S[k] if name == "exact" else np.diag(np.diag(S[k]))
            P[name].append(E[k] @ np.linalg.solve(E[k].T @ lam @ E[k], E[k].T @ lam))
    res["P"] = np.abs(P["local"][1] - P["exact"][1]).max()
    for name in ("exact", "local"):
        D0 = db[0] @ P[name][0]; D1 = db[1] @ P[name][1]
        w0 = la.eigh(D0.T @ S[1] @ D0, S[0], eigvals_only=True); w0 = w0[w0 > 1e-6]
        B = S[2] @ D1
        w2 = la.eigh(B @ np.linalg.solve(S[1], B.T), S[2], eigvals_only=True); w2 = w2[w2 > 1e-6]
        res[name] = (exact0(w0), exact2(w2))
    return res


def table(title, maps, faces, Ns, exact0, exact2):
    rate = lambda e: "  ".join(f"{x:.2e}" + ("        " if i == 0 else f" ({np.log2(e[i - 1] / x):5.2f})") for i, x in enumerate(e))
    print(f"\n{title}: largest relative eigenvalue error for N = {Ns} (rate); |P_local - P_exact| on 1-forms at the finest N")
    for decoupled in (False, True):
        STATS["corner_fallback"] = 0; STATS["min_eig"] = np.inf
        r = [analyse(maps, faces, N, decoupled, exact0, exact2) for N in Ns]
        print(f"  {'decoupled' if decoupled else 'standard'} star" + (f"  (block corners where only one edge could be decoupled: {STATS['corner_fallback'] // len(Ns)} per grid)" if decoupled else ""))
        for name in ("exact", "local"):
            print(f"    {name} projection, 0-forms  " + rate([x[name][0] for x in r]))
            print(f"    {name} projection, 2-forms  " + rate([x[name][1] for x in r]))
        print(f"    |P_local - P_exact| = {r[-1]['P']:.1e}")
        sys.stdout.flush()


if __name__ == "__main__":
    e0 = lambda w: np.max(np.abs(w[:3] - rm.EXACT0) / rm.EXACT0)
    e2 = lambda w: np.max(np.abs(w[:3] - rm.EXACT2) / rm.EXACT2)
    for kind in ("smooth", "kinked"):
        table(f"two mapped blocks, {kind} interface", rm.maps(kind), [("right",), ("left",)], (4, 8, 16, 32), e0, e2)
    allf = ("left", "right", "bottom", "top")
    table("cubed sphere", PANELS, [allf] * 6, (4, 8, 16), lambda w: cluster_error(w[:8]), lambda w: cluster_error(w[:8]))
