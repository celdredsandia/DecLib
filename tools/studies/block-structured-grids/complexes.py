"""Tensor-product cubical complexes of one block, traces, and gluing helpers.

A block of dimension n has, per axis, vertices V and edges E.  A k-cell type is
a tuple of 'V'/'E' with k E's.  Cochains of degree k are stacked type by type
(types ordered by the positions of their E's).  The coboundary uses the usual
tensor sign rule: raising axis a of type t has sign (-1)^(number of E's of t
before a).  Orientation conventions follow increasing index along every axis.
"""
import itertools

import numpy as np
import scipy.sparse as sp


def D1(n, periodic=False):
    """Difference matrix edges <- vertices of a 1D grid with n cells."""
    nv = n if periodic else n + 1
    rows = np.repeat(np.arange(n), 2)
    cols = np.stack([np.arange(n), (np.arange(n) + 1) % nv], axis=1).ravel()
    vals = np.tile([-1.0, 1.0], n)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, nv))


def kron_all(mats):
    out = mats[0]
    for m in mats[1:]:
        out = sp.kron(out, m, format="csr")
    return sp.csr_matrix(out)


class Block:
    """One logically rectangular block: cells per axis, spacing per axis."""

    def __init__(self, cells, h=None, periodic=None):
        self.n = len(cells)
        self.cells = tuple(cells)
        self.periodic = tuple(periodic) if periodic is not None else (False,) * self.n
        self.h = tuple(h) if h is not None else tuple(1.0 / c for c in cells)
        self.nv = tuple(c if p else c + 1 for c, p in zip(self.cells, self.periodic))
        self.types = {}
        self.offsets = {}
        self.size = {}
        for k in range(self.n + 1):
            ts = []
            for pos in itertools.combinations(range(self.n), k):
                ts.append(tuple("E" if a in pos else "V" for a in range(self.n)))
            self.types[k] = ts
            off = [0]
            for t in ts:
                off.append(off[-1] + self.tsize(t))
            self.offsets[k] = off
            self.size[k] = off[-1]

    def tsize(self, t):
        return int(np.prod([self.cells[a] if t[a] == "E" else self.nv[a] for a in range(self.n)]))

    def tshape(self, t):
        return tuple(self.cells[a] if t[a] == "E" else self.nv[a] for a in range(self.n))

    def eye(self, a, kind):
        return sp.identity(self.cells[a] if kind == "E" else self.nv[a], format="csr")

    def d(self, k):
        """Coboundary C^k -> C^{k+1} (sparse)."""
        rows = []
        for tt in self.types[k + 1]:
            row = []
            for t in self.types[k]:
                diff = [a for a in range(self.n) if t[a] != tt[a]]
                if len(diff) == 1 and t[diff[0]] == "V":
                    a = diff[0]
                    sign = (-1.0) ** sum(1 for b in range(a) if t[b] == "E")
                    mats = [D1(self.cells[b], self.periodic[b]) if b == a else self.eye(b, t[b]) for b in range(self.n)]
                    row.append(sign * kron_all(mats))
                else:
                    row.append(sp.csr_matrix((self.tsize(tt), self.tsize(t))))
            rows.append(row)
        return sp.bmat(rows, format="csr")

    def star(self, k):
        """Diagonal Hodge star (dual measure / primal measure), with half dual
        cells at non-periodic walls, as a vector."""
        parts = []
        for t in self.types[k]:
            fac = []
            for a in range(self.n):
                if t[a] == "E":
                    fac.append(np.full(self.cells[a], 1.0 / self.h[a]))
                else:
                    w = np.full(self.nv[a], self.h[a])
                    if not self.periodic[a]:
                        w[0] *= 0.5
                        w[-1] *= 0.5
                    fac.append(w)
            v = fac[0]
            for f in fac[1:]:
                v = np.kron(v, f)
            parts.append(v)
        return np.concatenate(parts)

    def trace(self, k, axis, side):
        """Selection matrix of the k-cells lying in the face (axis, side); side
        0 = low, 1 = high.  Interface types are ordered as induced."""
        idx = 0 if side == 0 else self.nv[axis] - 1
        s = sp.csr_matrix(([1.0], ([0], [idx])), shape=(1, self.nv[axis]))
        rows = []
        for t in self.types[k]:
            if t[axis] != "V":
                continue
            row = []
            for t2 in self.types[k]:
                if t2 == t:
                    mats = [s if b == axis else self.eye(b, t[b]) for b in range(self.n)]
                    row.append(kron_all(mats))
                else:
                    n_r = self.tsize(t) // self.nv[axis]
                    row.append(sp.csr_matrix((n_r, self.tsize(t2))))
            rows.append(row)
        return sp.bmat(rows, format="csr")

    def face_block(self, axis):
        """The (n-1)-dimensional block of a face normal to axis."""
        keep = [a for a in range(self.n) if a != axis]
        return Block([self.cells[a] for a in keep], [self.h[a] for a in keep], [self.periodic[a] for a in keep])

    def coords(self, t):
        """Cell-centre coordinates in the unit-spacing logical frame, array (size, n)."""
        axes = []
        for a in range(self.n):
            if t[a] == "E":
                axes.append((np.arange(self.cells[a]) + 0.5) * self.h[a])
            else:
                axes.append(np.arange(self.nv[a]) * self.h[a])
        grids = np.meshgrid(*axes, indexing="ij")
        return np.stack([g.ravel() for g in grids], axis=1)


# 1D transfers between a coarse grid (n cells) and its 2:1 refinement ------------

def R0(n, periodic=False):
    """Fine vertices -> coarse vertices: injection at coincident vertices."""
    nvc = n if periodic else n + 1
    nvf = 2 * n if periodic else 2 * n + 1
    i = np.arange(nvc)
    return sp.csr_matrix((np.ones(nvc), (i, 2 * i)), shape=(nvc, nvf))


def R1(n, periodic=False):
    """Fine edges -> coarse edges: sum of the two halves (the de Rham map)."""
    i = np.repeat(np.arange(n), 2)
    return sp.csr_matrix((np.ones(2 * n), (i, np.arange(2 * n))), shape=(n, 2 * n))


def P0(n, periodic=False):
    """Coarse vertices -> fine vertices: linear interpolation (Whitney)."""
    nvc = n if periodic else n + 1
    nvf = 2 * n if periodic else 2 * n + 1
    r, c, v = [], [], []
    for i in range(nvc):
        r.append(2 * i); c.append(i); v.append(1.0)
    for i in range(n):
        r += [2 * i + 1, 2 * i + 1]; c += [i, (i + 1) % nvc]; v += [0.5, 0.5]
    return sp.csr_matrix((v, (r, c)), shape=(nvf, nvc))


def P1(n, periodic=False):
    """Coarse edges -> fine edges: each half takes half (Whitney)."""
    i = np.repeat(np.arange(n), 2)
    return sp.csr_matrix((np.full(2 * n, 0.5), (np.arange(2 * n), i)), shape=(2 * n, n))


def P0_cubic(n, periodic=True):
    """Coarse vertices -> fine vertices: 4-point cubic interpolation (periodic only)."""
    assert periodic
    r, c, v = [], [], []
    for i in range(n):
        r.append(2 * i); c.append(i); v.append(1.0)
        for off, w in zip((-1, 0, 1, 2), (-1 / 16, 9 / 16, 9 / 16, -1 / 16)):
            r.append(2 * i + 1); c.append((i + off) % n); v.append(w)
    return sp.csr_matrix((v, (r, c)), shape=(2 * n, n))


def P1_parabolic(n, periodic=True):
    """Coarse edges -> fine edges: conservative parabolic split (sums are kept).
    This is the derivative partner of P0_cubic."""
    assert periodic
    r, c, v = [], [], []
    for i in range(n):
        # fine halves of coarse cell i from the parabola through cells i-1, i, i+1
        for half, sgn in ((0, 1.0), (1, -1.0)):
            for off, w in zip((-1, 0, 1), (sgn / 16, 0.5, -sgn / 16)):
                r.append(2 * i + half); c.append((i + off) % n); v.append(w)
    return sp.csr_matrix((v, (r, c)), shape=(2 * n, n))


def face_transfer(fb_coarse, k, kind):
    """Tensor-product transfer on a face block for degree k.
    kind 'R': fine -> coarse (sums); 'P': coarse -> fine (Whitney)."""
    blocks = []
    for t in fb_coarse.types[k]:
        mats = []
        for a in range(fb_coarse.n):
            n, per = fb_coarse.cells[a], fb_coarse.periodic[a]
            if kind == "R":
                mats.append(R1(n, per) if t[a] == "E" else R0(n, per))
            else:
                mats.append(P1(n, per) if t[a] == "E" else P0(n, per))
        blocks.append(kron_all(mats) if mats else sp.identity(1, format="csr"))
    return sp.block_diag(blocks, format="csr")


# Gluing by master/slave constraints ------------------------------------------------

def embedding(nbroken, slaves, M):
    """E with x_broken = E y: the slave entries are M[s, :] x (M only reads
    non-slave entries); every other broken dof is free."""
    slaves = np.asarray(slaves, dtype=int)
    free = np.setdiff1d(np.arange(nbroken), slaves)
    col_of = -np.ones(nbroken, dtype=int)
    col_of[free] = np.arange(free.size)
    M = sp.csr_matrix(M)
    assert M.shape == (slaves.size, nbroken)
    assert abs(M[:, slaves]).sum() == 0, "a slave depends on a slave"
    Efree = sp.csr_matrix((np.ones(free.size), (free, np.arange(free.size))), shape=(nbroken, free.size))
    Mfree = M[:, free]
    Sel = sp.csr_matrix((np.ones(slaves.size), (slaves, np.arange(slaves.size))), shape=(nbroken, slaves.size))
    return sp.csr_matrix(Efree + Sel @ Mfree), free


def selection_columns(T):
    """Column index of the single 1 in every row of a selection matrix."""
    T = sp.csr_matrix(T)
    assert (np.diff(T.indptr) == 1).all()
    return T.indices.copy()


def rank(A, tol=1e-9):
    A = A.toarray() if sp.issparse(A) else np.asarray(A)
    if min(A.shape) == 0:
        return 0
    return int(np.linalg.matrix_rank(A, tol=tol))


def betti(ds, sizes):
    """Betti numbers from coboundaries ds[k]: C^k -> C^{k+1} (k = 0..n-1)."""
    n = len(sizes) - 1
    ranks = [rank(d) for d in ds]
    return [sizes[k] - (ranks[k] if k < n else 0) - (ranks[k - 1] if k > 0 else 0) for k in range(n + 1)]


def glued_d(db, Ek, Ek1, freek1):
    """d of the coupled complex and the size of its part outside range(E_{k+1})."""
    full = sp.csr_matrix(db @ Ek)
    dg = full[freek1, :]
    resid = abs(Ek1 @ dg - full).max() if full.nnz else 0.0
    return sp.csr_matrix(dg), float(resid)


def hodge_laplacian_sym(ds, stars, k):
    """Symmetric form A_k with A_k x = lambda S_k x; stars may be sparse SPD."""
    n = len(stars) - 1
    S = [sp.csr_matrix(s) if sp.issparse(s) else sp.diags(s) for s in stars]
    A = sp.csr_matrix((S[k].shape[0], S[k].shape[0]))
    if k < n:
        A = A + ds[k].T @ S[k + 1] @ ds[k]
    if k > 0:
        Sinv = np.linalg.inv(S[k - 1].toarray())
        B = S[k] @ ds[k - 1]
        A = A + sp.csr_matrix(B @ Sinv @ B.T)
    return sp.csr_matrix(A), S[k]


def kernel_dim(A, S, tol=1e-8):
    """Number of generalized eigenvalues of (A, S) below tol, and the spectrum."""
    import scipy.linalg as la
    w = la.eigh(A.toarray(), S.toarray(), eigvals_only=True)
    return int((np.abs(w) < tol * max(1.0, np.abs(w).max())).sum()), w
