"""Ways to couple conforming blocks, compared on a ring of four blocks
(a periodic strip, Betti numbers 1, 1, 0): glued, uncoupled, penalty,
duplicated dofs with a conforming projection (broken FEEC), and Lagrange
multipliers.  Then the cross-point redundancy of pairwise multipliers."""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
from complexes import Block, embedding, selection_columns, betti, glued_d, hodge_laplacian_sym, rank

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
NB = 4
b = Block((N, N))
nbk = [NB * b.size[k] for k in range(3)]


def lift(T, ib, k):
    """A block matrix placed in the broken space."""
    blocks = [sp.csr_matrix((T.shape[0], b.size[k]))] * NB
    blocks[ib] = T
    return sp.hstack(blocks, format="csr")


db = [sp.block_diag([b.d(k)] * NB, format="csr") for k in range(2)]
Sb = [sp.diags(np.tile(b.star(k), NB)) for k in range(3)]
J, E, free = [], [], []
for k in range(2):
    Thi = [lift(b.trace(k, 0, 1), i, k) for i in range(NB)]
    Tlo = [lift(b.trace(k, 0, 0), (i + 1) % NB, k) for i in range(NB)]
    J.append(sp.vstack([Thi[i] - Tlo[i] for i in range(NB)], format="csr"))
    slaves = np.concatenate([selection_columns(Tlo[i]) for i in range(NB)])
    Ek, fk = embedding(nbk[k], slaves, sp.vstack(Thi, format="csr"))
    E.append(Ek); free.append(fk)
E.append(sp.identity(nbk[2], format="csr")); free.append(np.arange(nbk[2]))
J.append(sp.csr_matrix((0, nbk[2])))

dg, sub = [], []
for k in range(2):
    d, r = glued_d(db[k], E[k], E[k + 1], free[k + 1]); dg.append(d); sub.append(r)
Sg = [sp.csr_matrix(E[k].T @ Sb[k] @ E[k]) for k in range(3)]
sizes = [E[k].shape[1] for k in range(3)]
print(f"ring of {NB} blocks, {N} x {N} cells each")
print("glued:    dd =", abs(dg[1] @ dg[0]).max(), " range check =", max(sub), " Betti =", betti(dg, sizes))
print("uncoupled: Betti =", betti(db, nbk))

ref = {}
for k in range(3):
    A, S = hodge_laplacian_sym(dg, Sg, k)
    ref[k] = la.eigh(A.toarray(), S.toarray(), eigvals_only=True)
scale = max(w.max() for w in ref.values())
zero = lambda w: int((np.abs(w) < 1e-9 * scale).sum())
print("glued Hodge Laplacians: zero eigenvalues", [zero(ref[k]) for k in range(3)],
      " smallest nonzero", [float(np.round(ref[k][zero(ref[k])], 4)) for k in range(3)])

print("\npenalty coupling of the mixed form: tau * (jump)^2 on the traces of sigma = delta u and of u; eigenvalues against the block stars")
Sgam = [sp.diags(np.asarray(abs(J[k]) @ Sb[k].diagonal()).ravel() / 2) for k in range(2)]
for k in (0, 1):
    for tau in (1.0, 1e2, 1e4, 1e6):
        A = db[k].T @ Sb[k + 1] @ db[k] + tau * J[k].T @ Sgam[k] @ J[k]
        if k == 1:
            M0 = (Sb[0] + tau * J[0].T @ Sgam[0] @ J[0]).toarray()
            B = (Sb[1] @ db[0]).toarray()
            A = A.toarray() + B @ np.linalg.solve(M0, B.T)
        else:
            A = A.toarray()
        w = la.eigh(A, Sb[k].toarray(), eigvals_only=True)
        print(f"  k = {k}, tau = {tau:7.0e}: zero eigenvalues {zero(w)} (glued {zero(ref[k])}),  smallest three {np.array2string(w[:3], precision=6)}")

print("\nduplicated dofs with a conforming projection P, d_h = d P (broken FEEC), stabilization alpha = 1e3")
alpha = 1e3


def conga(P, k):
    I = sp.identity(nbk[k], format="csr")
    A = alpha * (I - P[k]).T @ Sb[k] @ (I - P[k])
    if k < 2:
        dh = db[k] @ P[k]
        A = A + dh.T @ Sb[k + 1] @ dh
    if k > 0:
        dh = db[k - 1] @ P[k - 1]
        B = Sb[k] @ dh
        A = A + B @ sp.diags(1.0 / Sb[k - 1].diagonal()) @ B.T
    return la.eigh(A.toarray(), Sb[k].toarray(), eigvals_only=True)


Porth = [sp.csr_matrix(E[k] @ np.linalg.solve(Sg[k].toarray(), (E[k].T @ Sb[k]).toarray())) for k in range(3)]
Pinj = []
for k in range(3):
    F = sp.csr_matrix((np.ones(free[k].size), (np.arange(free[k].size), free[k])), shape=(free[k].size, nbk[k]))
    Pinj.append(sp.csr_matrix(E[k] @ F))
for label, P in (("star-orthogonal average", Porth), ("copy from the master side", Pinj)):
    dd = abs((db[1] @ P[1]) @ (db[0] @ P[0])).max()
    print(f"  P = {label}: d_h d_h = {dd:.1e}")
    for k in range(3):
        w = conga(P, k)
        nz = zero(w)
        njump = nbk[k] - sizes[k]
        wc = np.sort(np.concatenate([ref[k], np.full(njump, alpha)]))
        exact = (np.pi / 2) ** 2 if k < 2 else np.pi ** 2
        print(f"    k = {k}: zero eigenvalues {nz}; first nonzero {w[nz]:.5f} (glued {ref[k][zero(ref[k])]:.5f}, exact {exact:.5f});"
              f" largest distance to (glued spectrum + alpha x {njump}): {abs(np.sort(w) - wc).max():.1e}")

print("\nLagrange multipliers on the interface cells (pairwise constraints on the traces of sigma and u, mixed form)")


def saddle(k, J0, J1):
    """Mixed Hodge Laplacian of degree k with multipliers for both degrees."""
    if k == 0:
        K = sp.bmat([[db[0].T @ Sb[1] @ db[0], J0.T], [J0, None]], format="csr")
    else:
        K = sp.bmat([[-Sb[0], db[0].T @ Sb[1], J0.T, None],
                     [Sb[1] @ db[0], db[1].T @ Sb[2] @ db[1], None, J1.T],
                     [J0, None, None, None],
                     [None, J1, None, None]], format="csr")
    K = K.toarray()
    return K.shape[0] - rank(K, 1e-9)


for k in (0, 1):
    print(f"  ring, k = {k}: constraints {J[k].shape[0]}, rank {rank(J[k])}; nullity of the saddle matrix {saddle(k, J[0], J[1])} (Betti {betti(dg, sizes)[k]})")

# 2 x 2 blocks in a square: one cross point
pairs = [(0, 1, 0), (2, 3, 0), (0, 2, 1), (1, 3, 1)]     # (block a high side, block b low side, axis)
Jc = [sp.vstack([lift(b.trace(k, ax, 1), ia, k) - lift(b.trace(k, ax, 0), ib, k) for ia, ib, ax in pairs], format="csr") for k in (0, 1)]
for k in (0, 1):
    print(f"  2 x 2 square, k = {k}: constraints {Jc[k].shape[0]}, rank {rank(Jc[k])};"
          f" nullity of the saddle matrix {saddle(k, Jc[0], Jc[1])} (Betti {(1, 0, 0)[k]})")
