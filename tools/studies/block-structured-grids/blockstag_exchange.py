"""Prototype of the DMBlockStag ghost exchange with PETSc's public interface
(petsc4py): one DMStag per block, block connectivity from corner ids, a
concatenated global vector with duplicated interface dofs, and one scatter per
block that fills the ghost layers beyond block faces from the neighbour block,
with the index transform and the orientation sign of every stratum.

Checked on every rank, in the first ghost layer beyond every shared face:
  C0  d of a 0-form taken with the block's own stencil on the ghosted vector
      equals the exchanged d of the neighbour (normal and tangential edges);
  C1  the same for d of a 1-form on ghost elements (straight 2-forms: the
      sign is the relative orientation of the two block frames);
  C2  exchanged edge values equal alpha(midpoint) . chord from the exchanged
      coordinates (coordinates in R^3 are just vertex dofs).

Run: mpiexec -n {1,2,4} python blockstag_exchange.py"""
import sys
import numpy as np
from petsc4py import PETSc
from mpi4py import MPI

comm = PETSc.COMM_WORLD
mpi = comm.tompi4py()
rank = mpi.Get_rank()
W = 2                      # stencil width: the vertices one cell beyond a high face need two ghost elements
LOC = PETSc.DMStag.StencilLocation
NV = 4                     # vertex dofs: three coordinates and a 0-form


# ---------------------------------------------------------------- layouts: corner coordinates, blocks, cells
def d4(corners, cells, g):
    """Another frame for the same block: g in 0..7 (rotations and a mirror)."""
    c, n = list(corners), list(cells)
    if g >= 4:
        c = [c[1], c[0], c[3], c[2]]
    for _ in range(g % 4):
        c = [c[1], c[3], c[0], c[2]]; n = [n[1], n[0]]
    return tuple(c), tuple(n)


def layout_grid(rng):
    nx, ny = (4, 5, 6), (3, 5, 4)
    xs = np.concatenate([[0], np.cumsum([1.0, 1.3, 0.8])]); ys = np.concatenate([[0], np.cumsum([0.7, 1.0, 1.2])])
    P = {(i, j): (xs[i] + 0.1 * ys[j], ys[j], 0.0) for i in range(4) for j in range(4)}
    ids = {k: n for n, k in enumerate(P)}
    blocks = []
    for i in range(3):
        for j in range(3):
            c = (ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1])
            blocks.append(d4(c, (nx[i], ny[j]), int(rng.integers(8))))
    return np.array(list(P.values())), blocks


def layout_cube(rng):
    P = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
    vid = lambda p: int((p[0] > 0) * 4 + (p[1] > 0) * 2 + (p[2] > 0))
    blocks = []
    for a in range(3):
        for s in (-1.0, 1.0):
            o = [b for b in range(3) if b != a]
            c = []
            for e in (-1.0, 1.0):
                for x in (-1.0, 1.0):
                    p = np.zeros(3); p[a] = s; p[o[0]] = x; p[o[1]] = e
                    c.append(vid(p))
            blocks.append(d4(tuple(c), (5, 5), int(rng.integers(8))))
    return P, blocks


def layout_moebius(rng):
    P, n = [], 3
    for i in range(n):
        u = 2 * np.pi * i / n
        for v in (-1.0, 1.0):
            r = 1 + 0.4 * v * np.cos(u / 2)
            P.append((r * np.cos(u), r * np.sin(u), 0.4 * v * np.sin(u / 2)))
    b = lambda i: 2 * i
    t = lambda i: 2 * i + 1
    blocks = [((b(0), b(1), t(0), t(1)), (4, 3)), ((b(1), b(2), t(1), t(2)), (5, 3)), ((b(2), t(0), t(2), b(0)), (6, 3))]
    return np.array(P), [d4(c, n_, int(rng.integers(8))) for c, n_ in blocks]


def layout_ogrid(rng):
    P = np.array([(-1, -1, 0), (1, -1, 0), (-1, 1, 0), (1, 1, 0), (-2, -2, 0), (2, -2, 0), (-2, 2, 0), (2, 2, 0)], dtype=float)
    blocks = [((0, 1, 2, 3), (5, 5)), ((1, 5, 3, 7), (3, 5)), ((2, 3, 6, 7), (5, 3)), ((4, 0, 6, 2), (3, 5)), ((4, 5, 0, 1), (5, 3))]
    return P, [d4(c, n_, int(rng.integers(8))) for c, n_ in blocks]


# ---------------------------------------------------------------- connectivity from corner ids
def face_corners(c, a, s):
    return (c[s], c[s + 2]) if a == 0 else (c[2 * s], c[2 * s + 1])


def connectivity(blocks):
    faces = {}
    for ib, (c, n) in enumerate(blocks):
        for a in (0, 1):
            for s in (0, 1):
                faces.setdefault(frozenset(face_corners(c, a, s)), []).append((ib, a, s))
    nbr = {}
    for key, fs in faces.items():
        assert len(fs) <= 2, "a block face is shared by more than two blocks"
        if len(fs) == 2:
            for (A, a, s), (B, b, t) in (fs, fs[::-1]):
                rev = face_corners(blocks[A][0], a, s) != face_corners(blocks[B][0], b, t)
                assert blocks[A][1][1 - a] == blocks[B][1][1 - b], "cell counts differ along a shared face"
                nbr[A, a, s] = (B, b, t, rev)
    return nbr


# ---------------------------------------------------------------- the blocks
class BlockDM:
    def __init__(self, cells):
        self.n = cells
        self.dm = PETSc.DMStag().create(2, dofs=(NV, 1, 1), sizes=cells, boundary_types=("ghosted", "ghosted"),
                                        stencil_type="box", stencil_width=W, comm=comm, setUp=True)
        (self.xs, self.ys), (self.xm, self.ym), (self.ex, self.ey) = self.dm.getCorners()
        (self.gxs, self.gys), (self.gxm, self.gym) = self.dm.getGhostCorners()
        self.epe = self.dm.getEntriesPerElement()
        self.slot = {"V": [self.dm.getLocationSlot(LOC.DOWN_LEFT, c) for c in range(NV)], "X": [self.dm.getLocationSlot(LOC.DOWN, 0)],
                     "Y": [self.dm.getLocationSlot(LOC.LEFT, 0)], "E": [self.dm.getLocationSlot(LOC.ELEMENT, 0)]}
        self.lg = self.dm.getLGMap().indices
        self.gvec = self.dm.createGlobalVec(); self.lvec = self.dm.createLocalVec()
        self.rstart, self.rend = self.gvec.getOwnershipRange()

    def local(self, i, j, kind, c=0):
        """Index in the ghosted local vector, or -1 outside this rank's ghost range."""
        if not (self.gxs <= i < self.gxs + self.gxm and self.gys <= j < self.gys + self.gym):
            return -1
        return ((j - self.gys) * self.gxm + (i - self.gxs)) * self.epe + self.slot[kind][c]

    def exists(self, i, j, kind):
        nx, ny = self.n
        return {"V": 0 <= i <= nx and 0 <= j <= ny, "X": 0 <= i < nx and 0 <= j <= ny,
                "Y": 0 <= i <= nx and 0 <= j < ny, "E": 0 <= i < nx and 0 <= j < ny}[kind]

    def owned(self):
        for j in range(self.ys, self.ys + self.ym + self.ey):
            for i in range(self.xs, self.xs + self.xm + self.ex):
                for kind in "VXYE":
                    if self.exists(i, j, kind):
                        for c in range(len(self.slot[kind])):
                            yield i, j, kind, c


def ij(a, normal, tang):
    return (normal, tang) if a == 0 else (tang, normal)


def ghost_map(blocks, nbr, A, a, s, m=1):
    """Ghost dofs of block A in layer m beyond face (a, s): (i, j, kind) -> (B, i', j', kind', sign)."""
    B, b, t, rev = nbr[A, a, s]
    nA, nB, nt = blocks[A][1][a], blocks[B][1][b], blocks[A][1][1 - a]
    tang_kind = lambda ax: "Y" if ax == 0 else "X"          # edges along the face
    norm_kind = lambda ax: "X" if ax == 0 else "Y"          # edges across it
    sn = 1.0 if s != t else -1.0; st = -1.0 if rev else 1.0
    pi = lambda ax: 1.0 if ax == 0 else -1.0
    vA = nA + m if s == 1 else -m; vB = m if t == 0 else nB - m                 # vertex lines
    cA = nA + m - 1 if s == 1 else -m; cB = m - 1 if t == 0 else nB - m         # cells and crossing edges
    out = []
    for k in range(nt + 1):
        kB = nt - k if rev else k
        out.append((ij(a, vA, k) + ("V",), (B,) + ij(b, vB, kB) + ("V",), 1.0))
        out.append((ij(a, cA, k) + (norm_kind(a),), (B,) + ij(b, cB, kB) + (norm_kind(b),), sn))
    for k in range(nt):
        kB = nt - 1 - k if rev else k
        out.append((ij(a, vA, k) + (tang_kind(a),), (B,) + ij(b, vB, kB) + (tang_kind(b),), st))
        out.append((ij(a, cA, k) + ("E",), (B,) + ij(b, cB, kB) + ("E",), sn * st * pi(a) * pi(b)))
    return out


def run(name, P, blocks):
    nbr = connectivity(blocks)
    dms = [BlockDM(n) for _, n in blocks]
    nloc = [d.rend - d.rstart for d in dms]
    X = PETSc.Vec().createMPI((sum(nloc), PETSc.DECIDE), comm=comm)       # the concatenated global vector
    cstart = X.getOwnershipRange()[0]
    off = np.concatenate([[0], np.cumsum(nloc)])
    # a stand-in for the global numbering that the DM itself would compute: every rank publishes its owned dofs
    mine = {}
    for ib, d in enumerate(dms):
        for i, j, kind, c in d.owned():
            g = d.lg[d.local(i, j, kind, c)]
            assert d.rstart <= g < d.rend
            mine[ib, i, j, kind, c] = cstart + off[ib] + g - d.rstart
    table = {}
    for part in mpi.allgather(mine):
        table.update(part)
    assert len(table) == X.getSize()
    # one scatter per block: the ghost layers beyond its shared faces
    scat = []
    for A, d in enumerate(dms):
        src, dst, sign = [], [], []
        for a in (0, 1):
            for s in (0, 1):
                if (A, a, s) not in nbr:
                    continue
                for (i, j, kind), (B, ib_, jb_, kindB), sg in ghost_map(blocks, nbr, A, a, s):
                    for c in range(len(d.slot[kind])):
                        l = d.local(i, j, kind, c)
                        if l >= 0:
                            src.append(table[B, ib_, jb_, kindB, c]); dst.append(l); sign.append(sg)
        sc = PETSc.Scatter().create(X, PETSc.IS().createGeneral(np.array(src, dtype=PETSc.IntType), comm=PETSc.COMM_SELF),
                                    d.lvec, PETSc.IS().createGeneral(np.array(dst, dtype=PETSc.IntType), comm=PETSc.COMM_SELF))
        scat.append((sc, np.array(dst, dtype=int), np.array(sign)))

    def to_local():
        """Global to local: DMStag inside each block, then the block faces."""
        xa = X.getArray(readonly=True)
        for ib, d in enumerate(dms):
            d.gvec.setArray(xa[off[ib]:off[ib + 1]])
            d.lvec.set(np.nan)
            d.dm.globalToLocal(d.gvec, d.lvec)
        for d, (sc, dst, sign) in zip(dms, scat):
            sc.scatter(X, d.lvec, addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
            arr = d.lvec.getArray(); arr[dst] *= sign

    def from_local():
        xa = X.getArray()
        for ib, d in enumerate(dms):
            d.dm.localToGlobal(d.lvec, d.gvec, addv=PETSc.InsertMode.INSERT)
            xa[off[ib]:off[ib + 1]] = d.gvec.getArray(readonly=True)

    # coordinates (bilinear in the corners) and a 0-form on the vertices
    F = lambda p: np.sin(1.3 * p[0] - 0.7 * p[1] + 0.9 * p[2] + 0.2)
    alpha = lambda p: np.array([np.cos(p[1] + 0.3 * p[2]), np.sin(0.8 * p[0]) + p[2], p[0] * p[1] + 0.5])
    for (c, n), d in zip(blocks, dms):
        arr = d.lvec.getArray(); arr[:] = 0.0
        for i, j, kind, comp in d.owned():
            if kind == "V" and comp == 0:
                x, e = i / n[0], j / n[1]
                p = (1 - x) * (1 - e) * P[c[0]] + x * (1 - e) * P[c[1]] + (1 - x) * e * P[c[2]] + x * e * P[c[3]]
                l = d.local(i, j, "V")
                arr[l:l + 3] = p; arr[l + 3] = F(p)
    from_local(); to_local()

    def edge(d, arr, i, j, kind):
        """alpha(midpoint) . chord and the difference of the 0-form, from the ghosted vertex data."""
        l0 = d.local(i, j, "V"); l1 = d.local(i + 1, j, "V") if kind == "X" else d.local(i, j + 1, "V")
        p0, p1 = arr[l0:l0 + 3], arr[l1:l1 + 3]
        return alpha(0.5 * (p0 + p1)) @ (p1 - p0), arr[l1 + 3] - arr[l0 + 3]

    # 1-forms on the edges: alpha (component 0 of the edge dofs)... one edge dof, so two passes: first d F, then alpha
    worst = {"C0": 0.0, "C1": 0.0, "C2": 0.0}; count = 0
    for which in ("dF", "alpha"):
        for d in dms:
            arr = d.lvec.getArray()
            vals = {}
            for i, j, kind, comp in d.owned():
                if kind in "XY":
                    vals[d.local(i, j, kind)] = edge(d, arr, i, j, kind)[0 if which == "alpha" else 1]
            for l, v in vals.items():
                arr[l] = v
        from_local(); to_local()
        if which == "alpha":                                  # the 2-form d alpha with each block's own stencil
            for d in dms:
                arr = d.lvec.getArray()
                vals = {}
                for i, j, kind, comp in d.owned():
                    if kind == "E":
                        vals[d.local(i, j, "E")] = arr[d.local(i, j, "X")] + arr[d.local(i + 1, j, "Y")] - arr[d.local(i, j + 1, "X")] - arr[d.local(i, j, "Y")]
                for l, v in vals.items():
                    arr[l] = v
            from_local(); to_local()
        for A, d in enumerate(dms):
            arr = d.lvec.getArray(readonly=True)
            for a in (0, 1):
                for s in (0, 1):
                    if (A, a, s) not in nbr:
                        continue
                    for (i, j, kind), _, _ in ghost_map(blocks, nbr, A, a, s):
                        tang = j if a == 0 else i
                        lo, hi = (d.ys, d.ys + d.ym) if a == 0 else (d.xs, d.xs + d.xm)
                        if not (lo <= tang < hi) or d.local(i, j, kind) < 0:
                            continue                           # checked by the rank that owns this part of the face
                        if kind in "XY":
                            ok = d.local(i + (kind == "X"), j + (kind == "Y"), "V") >= 0
                            if not ok:
                                continue
                            ea, ef = edge(d, arr, i, j, kind)
                            key = "C2" if which == "alpha" else "C0"
                            worst[key] = max(worst[key], abs(arr[d.local(i, j, kind)] - (ea if which == "alpha" else ef))); count += 1
                        elif kind == "E" and which == "alpha":
                            dd = arr[d.local(i, j, "X")] + arr[d.local(i + 1, j, "Y")] - arr[d.local(i, j + 1, "X")] - arr[d.local(i, j, "Y")]
                            worst["C1"] = max(worst["C1"], abs(arr[d.local(i, j, "E")] - dd)); count += 1
    worst = {k: mpi.allreduce(v, op=MPI.MAX) for k, v in worst.items()}
    count = mpi.allreduce(count, op=MPI.SUM)
    if rank == 0:
        shared = len(nbr) // 2
        print(f"{name:34s} ranks {mpi.Get_size()}  blocks {len(blocks):2d}  shared faces {shared:2d}  dofs {X.getSize():6d}  checks {count:5d}  "
              + "  ".join(f"{k} {v:.1e}" for k, v in worst.items()), flush=True)
    return max(worst.values())


def main():
    bad = 0.0
    for seed in range(4):
        rng = np.random.default_rng(seed)
        for name, make in (("3 x 3 blocks, random frames", layout_grid), ("cube surface (in R^3)", layout_cube),
                           ("Moebius band (in R^3)", layout_moebius), ("O-grid, 5 blocks", layout_ogrid)):
            P, blocks = make(rng)
            # every block is spread over all ranks here, and DMStag needs at least W cells per rank and axis
            sc = 1 if mpi.Get_size() < 3 else 2
            blocks = [(c, (sc * n[0], sc * n[1])) for c, n in blocks]
            bad = max(bad, run(f"{name}, seed {seed}", P, blocks))
    if rank == 0:
        print("largest defect", bad)
    assert bad < 1e-12


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc(); sys.stderr.flush()
        mpi.Abort(1)
