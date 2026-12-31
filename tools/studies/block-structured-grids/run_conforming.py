"""Conforming multi-block gluing in 2D: one cell complex made by identifying
the primal cells that blocks share.  Checks dd = 0, the Betti numbers, the
kernel of the Hodge Laplacians with assembled stars, and the sign rule for
twisted forms (transition determinant) on orientable and non-orientable
block layouts."""
import sys
import numpy as np
import scipy.sparse as sp
from complexes import Block, betti, hodge_laplacian_sym, kernel_dim

N = int(sys.argv[1]) if len(sys.argv) > 1 and __name__ == "__main__" else 3


def bilinear(c00, c10, c01, c11):
    c00, c10, c01, c11 = map(np.asarray, (c00, c10, c01, c11))
    return lambda x, e: (np.outer((1 - x) * (1 - e), c00) + np.outer(x * (1 - e), c10)
                         + np.outer((1 - x) * e, c01) + np.outer(x * e, c11))


def offset(i, j):
    return lambda x, e: np.stack([x + i, e + j], axis=1)


def layouts():
    L = {}
    L["rectangle, 2 blocks"] = ([offset(0, 0), offset(1, 0)], (1, 0, 0), (1, 0, 0))
    L["annulus, 8 blocks (3x3 minus centre)"] = ([offset(i, j) for i in range(3) for j in range(3) if (i, j) != (1, 1)], (1, 1, 0), None)
    L["plate with two holes, 13 blocks"] = ([offset(i, j) for i in range(5) for j in range(3) if (i, j) not in ((1, 1), (3, 1))], (1, 2, 0), None)
    og = [bilinear((-1, -1), (1, -1), (-1, 1), (1, 1)), bilinear((1, -1), (2, -2), (1, 1), (2, 2)),
          bilinear((-1, 1), (1, 1), (-2, 2), (2, 2)), bilinear((-2, -2), (-1, -1), (-2, 2), (-1, 1)),
          bilinear((-2, -2), (2, -2), (-1, -1), (1, -1))]
    L["disk as an O-grid, 5 blocks (valence-3 vertices)"] = (og, (1, 0, 0), None)
    cube = []
    for a in range(3):
        for s in (0.0, 1.0):
            def f(x, e, a=a, s=s):
                p = np.zeros((x.size, 3)); o = [b for b in range(3) if b != a]
                p[:, a] = s; p[:, o[0]] = x; p[:, o[1]] = e
                return p
            cube.append(f)
    L["cube surface = cubed sphere, 6 blocks (mixed handedness)"] = (cube, (1, 0, 1), None)
    tor = []
    for i in range(3):
        for j in range(3):
            def f(x, e, i=i, j=j):
                u = 2 * np.pi * (x + i) / 3; v = 2 * np.pi * (e + j) / 3
                return np.stack([np.cos(u), np.sin(u), np.cos(v), np.sin(v)], axis=1)
            tor.append(f)
    L["torus, 9 blocks"] = (tor, (1, 2, 1), None)
    mob = []
    for i in range(3):
        def f(x, e, i=i):
            u = 2 * np.pi * (x + i) / 3; v = 2 * e - 1
            r = 1 + 0.5 * v * np.cos(u / 2)
            return np.stack([r * np.cos(u), r * np.sin(u), 0.5 * v * np.sin(u / 2)], axis=1)
        mob.append(f)
    L["Moebius band, 3 blocks"] = (mob, (1, 1, 0), (0, 0, 0))
    kl = []
    for i in range(3):
        for j in range(3):
            def f(x, e, i=i, j=j):
                u = 2 * np.pi * (x + i) / 3; v = 2 * np.pi * (e + j) / 3
                r = 1 + 0.5 * np.cos(v)
                return np.stack([r * np.cos(u), r * np.sin(u), 0.5 * np.sin(v) * np.cos(u / 2), 0.5 * np.sin(v) * np.sin(u / 2)], axis=1)
            kl.append(f)
    L["Klein bottle, 9 blocks"] = (kl, (1, 1, 0), (0, 1, 1))
    rp = []
    for a in range(3):
        def f(x, e, a=a):
            p = np.ones((x.size, 3)); o = [b for b in range(3) if b != a]
            p[:, o[0]] = 2 * x - 1; p[:, o[1]] = 2 * e - 1
            p /= np.linalg.norm(p, axis=1)[:, None]
            X, Y, Z = p.T
            return np.stack([X * Y, X * Z, Y * Y - Z * Z, 2 * Y * Z], axis=1)
        rp.append(f)
    L["projective plane, 3 blocks"] = (rp, (1, 0, 0), (0, 0, 1))
    return L


def glue(maps, N):
    b = Block((N, N))
    nb = len(maps)
    nv, ne, nf = b.size[0], b.size[1], b.size[2]
    xi = np.arange(N + 1) / N
    X, E_ = np.meshgrid(xi, xi, indexing="ij")
    vid = {}
    gv = np.zeros((nb, nv), dtype=int)
    for ib, m in enumerate(maps):
        P = m(X.ravel(), E_.ravel())
        for iv, p in enumerate(P):
            key = tuple(np.round(p, 8) + 0.0)
            gv[ib, iv] = vid.setdefault(key, len(vid))
    ng0 = len(vid)
    V = lambda ix, iy: ix * (N + 1) + iy
    # block edges: (tail, head, side-orientation o) ; o is the sign of det(t, inward n), 0 for interior edges
    edges = []
    for ix in range(N):
        for iy in range(N + 1):
            edges.append((V(ix, iy), V(ix + 1, iy), 1 if iy == 0 else (-1 if iy == N else 0)))
    for ix in range(N + 1):
        for iy in range(N):
            edges.append((V(ix, iy), V(ix, iy + 1), -1 if ix == 0 else (1 if ix == N else 0)))
    eid, copies = {}, {}
    r1, c1, v1 = [], [], []
    for ib in range(nb):
        for ie, (t, h, o) in enumerate(edges):
            a, c = gv[ib, t], gv[ib, h]
            assert a != c
            key = (min(a, c), max(a, c))
            g = eid.setdefault(key, len(eid))
            s = 1.0 if a < c else -1.0
            copies.setdefault(g, []).append((ib, ie, s, o, t, h))
            r1.append(ib * ne + ie); c1.append(g); v1.append(s)
    ng1 = len(eid)
    assert all(len(c) <= 2 for c in copies.values()), "an edge is shared by more than two blocks"
    E0 = sp.csr_matrix((np.ones(nb * nv), (np.arange(nb * nv), gv.ravel())), shape=(nb * nv, ng0))
    E1 = sp.csr_matrix((v1, (r1, c1)), shape=(nb * ne, ng1))
    # twisted cochains: each interface carries the transition sign tau = -s o_a o_b
    parent = list(range(nb * nv)); par = [1] * (nb * nv)

    def find(i):
        s = 1
        while parent[i] != i:
            s *= par[i]; i = parent[i]
        return i, s

    v1t = np.array(v1)
    consistent = True
    for g, cs in copies.items():
        if len(cs) != 2:
            continue
        (ba, ea, sa, oa, ta, ha), (bb, eb, sb, ob, tb, hb) = cs
        assert oa != 0 and ob != 0
        tau = -(sa * sb) * oa * ob
        v1t[bb * ne + eb] = sb * tau          # copy b relative to copy a
        # the two endpoints: match copies by glued vertex id
        for va in (ta, ha):
            vb = tb if gv[bb, tb] == gv[ba, va] else hb
            ra, sga = find(ba * nv + va); rb, sgb = find(bb * nv + vb)
            if ra == rb:
                consistent &= (sga == sgb * tau)
            else:
                parent[rb] = ra; par[rb] = int(sga * tau * sgb)
    roots = {}
    r0, c0, v0 = [], [], []
    for i in range(nb * nv):
        r, s = find(i)
        r0.append(i); c0.append(roots.setdefault(r, len(roots))); v0.append(float(s))
    # the twisted vertex classes must coincide with the straight ones
    E0t = sp.csr_matrix((v0, (r0, c0)), shape=(nb * nv, len(roots)))
    E1t = sp.csr_matrix((v1t, (r1, c1)), shape=(nb * ne, ng1))
    return b, (E0, E1), (E0t, E1t), consistent, len(roots) == ng0


def coupled(b, nb, E0, E1):
    d0b = sp.block_diag([b.d(0)] * nb, format="csr"); d1b = sp.block_diag([b.d(1)] * nb, format="csr")
    D1 = sp.diags(1.0 / np.asarray((E1.multiply(E1)).sum(axis=0)).ravel())
    d0 = sp.csr_matrix(D1 @ E1.T @ d0b @ E0)
    res = abs(E1 @ d0 - d0b @ E0).max()
    d1 = sp.csr_matrix(d1b @ E1)
    stars = [E0.T @ sp.diags(np.tile(b.star(0), nb)) @ E0, E1.T @ sp.diags(np.tile(b.star(1), nb)) @ E1, sp.diags(np.tile(b.star(2), nb))]
    return [d0, d1], stars, res


def main():
    global N
    print(f"N = {N} cells per block side")
    print(f"{'layout':58s} {'form':8s} {'dd':>7s} {'sub':>7s} {'Betti':>10s} {'ker L_k':>10s} {'expected':>10s}")
    for name, (maps, bs, bt) in layouts().items():
        b, Es, Et, consistent, same = glue(maps, N)
        nb = len(maps)
        for label, (E0, E1), expect in (("straight", Es, bs), ("twisted", Et, bt if bt is not None else bs)):
            ds, stars, res = coupled(b, nb, E0, E1)
            dd = abs(ds[1] @ ds[0]).max()
            sizes = [E0.shape[1], E1.shape[1], nb * b.size[2]]
            bet = betti(ds, sizes)
            ker = []
            for k in range(3):
                A, S = hodge_laplacian_sym(ds, stars, k)
                ker.append(kernel_dim(A, S)[0])
            flag = "" if tuple(bet) == tuple(expect) == tuple(ker) else "  <-- MISMATCH"
            print(f"{name:58s} {label:8s} {dd:7.1e} {res:7.1e} {str(tuple(bet)):>10s} {str(tuple(ker)):>10s} {str(tuple(expect)):>10s}{flag}")
        assert consistent and same

    # the twisted sign rule matters even on an orientable layout whose blocks have mixed handedness
    name = "cube surface = cubed sphere, 6 blocks (mixed handedness)"
    maps = layouts()[name][0]
    b, Es, Et, _, _ = glue(maps, N)
    ds, stars, res = coupled(b, 6, Es[0], Es[1])
    # twisted 2-forms hosted on primal faces: the pairing with a constant needs the orientation signs
    ones_straight_faces = np.ones(6 * b.size[2])
    print("\ncube surface: sum of d(1-form) over all faces, a random 1-form")
    rng = np.random.default_rng(0)
    for label, (E0, E1) in (("twisted rule (transition determinant)", Et), ("straight rule used for a twisted form", Es)):
        ds, _, _ = coupled(b, 6, E0, E1)
        a = rng.standard_normal(E1.shape[1])
        print(f"  {label:40s}: total = {abs(ones_straight_faces @ (ds[1] @ a)):.2e}")

    # two glued blocks reproduce the single block exactly
    import scipy.linalg as la
    b, Es, _, _, _ = glue([offset(0, 0), offset(1, 0)], N)
    ds, stars, _ = coupled(b, 2, *Es)
    one = Block((2 * N, N), h=(1.0 / N, 1.0 / N))
    ds1 = [one.d(0), one.d(1)]; st1 = [one.star(k) for k in range(3)]
    print("\ntwo glued blocks against one block of twice the length: largest difference of the Hodge Laplacian spectra")
    for k in range(3):
        A, S = hodge_laplacian_sym(ds, stars, k); A1, S1 = hodge_laplacian_sym(ds1, st1, k)
        w = la.eigh(A.toarray(), S.toarray(), eigvals_only=True); w1 = la.eigh(A1.toarray(), S1.toarray(), eigvals_only=True)
        print(f"  k = {k}: {abs(w - w1).max():.2e}  (largest eigenvalue {w1.max():.1f})")


if __name__ == "__main__":
    main()
