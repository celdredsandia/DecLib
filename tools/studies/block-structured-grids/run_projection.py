"""The projection approach, d_h = d_b P and delta_h = star_b^-1 P^T d_b^T star_b,
on two conforming blocks of different normal spacing (torus, periods 2 and 1;
block a has N x N cells, block b 2N x N).  Which projections P keep second
order, with diagonal block stars and with block stars that couple the cells
on the interface to the interior (the Whitney mass star)."""
import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
from complexes import Block, embedding, selection_columns, kron_all, D1


def vertex_mass(n, h, periodic, decoupled=False):
    nv = n if periodic else n + 1
    M = np.zeros((nv, nv))
    for i in range(n):
        j = (i + 1) % nv
        M[i, i] += h / 3; M[j, j] += h / 3; M[i, j] += h / 6; M[j, i] += h / 6
    if decoupled and not periodic:
        for a, b in ((0, 1), (nv - 1, nv - 2)):
            w = M[a, b]; M[a, b] = M[b, a] = 0.0; M[a, a] += w; M[b, b] += w
    return sp.csr_matrix(M)


def whitney_star(blk, k, decoupled):
    parts = []
    for t in blk.types[k]:
        mats = []
        for a in range(blk.n):
            if t[a] == "E":
                mats.append(sp.identity(blk.cells[a]) / blk.h[a])
            else:
                mats.append(vertex_mass(blk.cells[a], blk.h[a], blk.periodic[a], decoupled))
        parts.append(kron_all(mats))
    return sp.block_diag(parts, format="csr")


def setup(N, star):
    a = Block((N, N), h=(1.0 / N, 1.0 / N), periodic=(False, True))
    b = Block((2 * N, N), h=(0.5 / N, 1.0 / N), periodic=(False, True))
    nb = [a.size[k] + b.size[k] for k in range(3)]
    la_ = lambda T, k: sp.hstack([T, sp.csr_matrix((T.shape[0], b.size[k]))], format="csr")
    lb_ = lambda T, k: sp.hstack([sp.csr_matrix((T.shape[0], a.size[k])), T], format="csr")
    db = [sp.block_diag([a.d(k), b.d(k)], format="csr") for k in range(2)]
    if star == "diagonal":
        Sb = [sp.diags(np.concatenate([a.star(k), b.star(k)])).tocsr() for k in range(3)]
    else:
        Sb = [sp.block_diag([whitney_star(a, k, star == "decoupled"), whitney_star(b, k, star == "decoupled")], format="csr") for k in range(3)]
    share = [np.concatenate([a.star(k), b.star(k)]) for k in range(3)]     # partial dual measure / primal measure
    E, free, pairs = [], [], []
    for k in range(2):
        Ta = [la_(a.trace(k, 0, 1), k), la_(a.trace(k, 0, 0), k)]
        Tb = [lb_(b.trace(k, 0, 0), k), lb_(b.trace(k, 0, 1), k)]
        slaves = np.concatenate([selection_columns(T) for T in Tb]); masters = np.concatenate([selection_columns(T) for T in Ta])
        Ek, fk = embedding(nb[k], slaves, sp.vstack(Ta)); E.append(Ek); free.append(fk); pairs.append((masters, slaves))
    E.append(sp.identity(nb[2], format="csr")); free.append(np.arange(nb[2])); pairs.append((np.array([], int), np.array([], int)))
    return db, Sb, share, E, free, pairs, nb


def projections(kind, Sb, share, E, free, pairs, nb):
    P = []
    for k in range(3):
        Ek = E[k]
        if kind == "orthogonal":
            Sg = (Ek.T @ Sb[k] @ Ek).toarray()
            Q = np.linalg.solve(Sg, (Ek.T @ Sb[k]).toarray())
        else:
            m, s = pairs[k]
            w = np.ones(nb[k])
            if kind == "share":                 # weights by the partial dual measures
                tot = share[k][m] + share[k][s]
                w[m] = share[k][m] / tot; w[s] = share[k][s] / tot
            elif kind == "average":
                w[m] = 0.5; w[s] = 0.5
            elif kind == "copy":
                w[s] = 0.0
            Q = (Ek.T @ sp.diags(w)).toarray()  # each coupled dof: weighted sum of its copies
        P.append(Ek.toarray() @ Q)
    return P


def first_eigs(db, Sb, P, alpha=1e4):
    """Largest error over the cluster of eigenvalues at pi^2 of L_0, L_1, L_2
    (2, 4 and 2 of them: both phases, so that no mode hides from the interface)."""
    S = [s.toarray() for s in Sb]
    d0 = db[0].toarray() @ P[0]; d1 = db[1].toarray() @ P[1]
    I0 = np.eye(P[0].shape[0]); I1 = np.eye(P[1].shape[0])
    A0 = d0.T @ S[1] @ d0 + alpha * (I0 - P[0]).T @ S[0] @ (I0 - P[0])
    B0 = S[1] @ d0
    A1 = B0 @ np.linalg.solve(S[0], B0.T) + d1.T @ S[2] @ d1 + alpha * (I1 - P[1]).T @ S[1] @ (I1 - P[1])
    B = S[2] @ d1
    A2 = B @ np.linalg.solve(S[1], B.T)
    out = []
    for A, M, mult in ((A0, S[0], 2), (A1, S[1], 4), (A2, S[2], 2)):
        w = la.eigh(A, M, eigvals_only=True)
        w = w[w > 1e-6][:mult]
        out.append(np.max(np.abs(w - np.pi ** 2)))
    return out


rate = lambda e: ["  -  "] + [f"{np.log2(e[i - 1] / e[i]):5.2f}" for i in range(1, len(e))]
Ns = (4, 8, 16, 32)
print(f"Eigenvalues of L_0, L_1, L_2 at pi^2 (both phases): largest error (rate) for N = {Ns}")
for star, label in (("diagonal", "diagonal block stars"), ("whitney", "Whitney mass block stars (interface cells coupled to the interior)"),                    ):
    print(f"\n{label}")
    for kind, klabel in (("orthogonal", "star-orthogonal P (= gluing)"), ("share", "P weighted by the partial dual measures"),
                         ("average", "P = plain average of the copies"), ("copy", "P = copy from block a")):
        res = []
        for N in Ns:
            db, Sb, share, E, free, pairs, nb = setup(N, star)
            P = projections(kind, Sb, share, E, free, pairs, nb)
            res.append(first_eigs(db, Sb, P))
        res = np.array(res)
        print(f"  {klabel}")
        for i, k in enumerate((0, 1, 2)):
            print(f"    k = {k}: " + "  ".join(f"{e:.2e} ({r})" for e, r in zip(res[:, i], rate(res[:, i]))))
