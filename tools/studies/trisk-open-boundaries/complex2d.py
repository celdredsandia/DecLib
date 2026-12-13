"""2D tensor-product primal and dual complexes with walls, for the TRiSK study.

Primal complex P: vertices (i,j), x-edges Ex(i,j) from (i,j) to (i+1,j),
y-edges Ey(i,j) from (i,j) to (i,j+1), cells C(i,j), counter-clockwise.

Dual complex Q (extended): dual vertices at the cell "centres" (placed at a
fraction theta of each cell, theta = 1/2 is the midpoint) plus boundary dual
vertices at wall-edge midpoints; dual edges crossing every primal edge (half
edges at walls) plus one boundary dual edge per wall vertex (from the
midpoint of the previous wall edge to the next one, counter-clockwise along
the domain boundary, bent at corners); dual cells around every primal vertex
(half and quarter cells at walls).

Every primal k-cell pairs with the dual (2-k)-cell that crosses it with sign
+1 (the study fixes that convention; the twisted-side operators are then
defined through summation by parts).
"""
import numpy as np


class Grid2D:
    def __init__(self, xs, ys, periodic=(False, False), thx=None, thy=None):
        self.px, self.py = periodic
        self.xs = np.asarray(xs, float)
        self.ys = np.asarray(ys, float)
        # number of cells along each axis
        self.nx = len(xs) - 1
        self.ny = len(ys) - 1
        nx, ny = self.nx, self.ny
        thx = np.full(nx, 0.5) if thx is None else np.asarray(thx, float)
        thy = np.full(ny, 0.5) if thy is None else np.asarray(thy, float)
        self.xc = self.xs[:-1] + thx * np.diff(self.xs)
        self.yc = self.ys[:-1] + thy * np.diff(self.ys)
        self.nvx = nx if self.px else nx + 1
        self.nvy = ny if self.py else ny + 1
        self._index()
        self._primal()
        self._dual()

    # ---------------------------------------------------------------- indexing
    def _index(self):
        nx, ny, nvx, nvy = self.nx, self.ny, self.nvx, self.nvy
        self.V = {(i, j): k for k, (i, j) in enumerate((i, j) for j in range(nvy) for i in range(nvx))}
        ex = [(i, j) for j in range(nvy) for i in range(nx)]
        ey = [(i, j) for j in range(ny) for i in range(nvx)]
        self.E = {}
        for (i, j) in ex:
            self.E[("x", i, j)] = len(self.E)
        for (i, j) in ey:
            self.E[("y", i, j)] = len(self.E)
        self.C = {(i, j): k for k, (i, j) in enumerate((i, j) for j in range(ny) for i in range(nx))}
        self.nV, self.nE, self.nC = len(self.V), len(self.E), len(self.C)
        self._ck = {v: k for k, v in self.C.items()}
        self._vk = {v: k for k, v in self.V.items()}

    def wv(self, i, j):  # wrap a vertex index
        if self.px:
            i %= self.nx
        if self.py:
            j %= self.ny
        return self.V.get((i, j))

    def wc(self, i, j):  # wrap a cell index; None outside
        if self.px:
            i %= self.nx
        if self.py:
            j %= self.ny
        return self.C.get((i, j))

    def is_wall_edge(self, key):
        d, i, j = key
        if d == "x":
            return (not self.py) and (j == 0 or j == self.ny)
        return (not self.px) and (i == 0 or i == self.nx)

    def is_wall_vertex(self, i, j):
        return ((not self.px) and (i == 0 or i == self.nx)) or ((not self.py) and (j == 0 or j == self.ny))

    # ----------------------------------------------------------------- primal
    def _primal(self):
        P1 = np.zeros((self.nE, self.nV))
        for (d, i, j), e in self.E.items():
            if d == "x":
                P1[e, self.wv(i + 1, j)] += 1
                P1[e, self.wv(i, j)] -= 1
            else:
                P1[e, self.wv(i, j + 1)] += 1
                P1[e, self.wv(i, j)] -= 1
        P2 = np.zeros((self.nC, self.nE))
        for (i, j), c in self.C.items():
            P2[c, self.E[("x", i, j)]] += 1
            P2[c, self.E[("y", (i + 1) % self.nx if self.px else i + 1, j)]] += 1
            P2[c, self.E[("x", i, (j + 1) % self.ny if self.py else j + 1)]] -= 1
            P2[c, self.E[("y", i, j)]] -= 1
        assert np.abs(P2 @ P1).max() == 0
        self.P1, self.P2 = P1, P2
        self.wall_edges = [e for key, e in self.E.items() if self.is_wall_edge(key)]
        self.int_edges = [e for key, e in self.E.items() if not self.is_wall_edge(key)]
        self.wall_vertices = [v for (i, j), v in self.V.items() if self.is_wall_vertex(i, j)]

    # ------------------------------------------------------------------- dual
    def _dual(self):
        """Extended dual complex: vertices = cells + wall-edge midpoints,
        edges = crossings of primal edges + boundary edges (one per wall vertex),
        cells = primal vertices."""
        nC = self.nC
        self.QV = {("c",) + k: v for k, v in self.C.items()}
        for e in self.wall_edges:
            self.QV[("b", e)] = len(self.QV)
        nQV = len(self.QV)
        # dual edges: index e for the crossing of primal edge e, then boundary edges
        self.QE_b = {}
        for v in self.wall_vertices:
            self.QE_b[v] = self.nE + len(self.QE_b)
        nQE = self.nE + len(self.QE_b)
        Q1 = np.zeros((nQE, nQV))
        for (d, i, j), e in self.E.items():
            if d == "x":  # crossing is +y, from cell (i,j-1) to cell (i,j)
                lo, hi = self.wc(i, j - 1), self.wc(i, j)
            else:  # crossing is +x, from cell (i-1,j) to cell (i,j)
                lo, hi = self.wc(i - 1, j), self.wc(i, j)
            lo = self.QV[("c",) + self.key_c(lo)] if lo is not None else self.QV[("b", e)]
            hi = self.QV[("c",) + self.key_c(hi)] if hi is not None else self.QV[("b", e)]
            Q1[e, hi] += 1
            Q1[e, lo] -= 1
        # boundary dual edges: from previous wall-edge midpoint to next, ccw
        for v, be in self.QE_b.items():
            prev_e, next_e = self.wall_neighbours(v)
            Q1[be, self.QV[("b", next_e)]] += 1
            Q1[be, self.QV[("b", prev_e)]] -= 1
        # dual cells around primal vertices, ccw
        Q2 = np.zeros((self.nV, nQE))
        for (d, i, j), e in self.E.items():
            if d == "x":  # +y crossing: ccw around left end (i,j), cw around right end
                Q2[self.wv(i, j), e] += 1
                Q2[self.wv(i + 1, j), e] -= 1
            else:  # +x crossing: cw around bottom end, ccw around top end
                Q2[self.wv(i, j), e] -= 1
                Q2[self.wv(i, j + 1), e] += 1
        for v, be in self.QE_b.items():
            Q2[v, be] += 1
        assert np.abs(Q2 @ Q1).max() < 1e-14, np.abs(Q2 @ Q1).max()
        self.Q1, self.Q2 = Q1, Q2
        self.nQV, self.nQE = nQV, nQE
        self.cell_qv = np.arange(nC)  # dual vertices that are cell centres
        self.bdry_qv = np.arange(nC, nQV)
        self.bdry_qe = np.arange(self.nE, nQE)

    def key_c(self, c):
        return self._ck[c]

    def wall_neighbours(self, v):
        """Wall edges before and after wall vertex v going ccw along the boundary."""
        (i, j) = self._vk[v]
        nx, ny = self.nx, self.ny
        # ccw boundary: bottom (j=0) +x, right (i=nx) +y, top (j=ny) -x, left (i=0) -y
        cand_in, cand_out = [], []
        if not self.py and j == 0:
            if i > 0 or self.px: cand_in.append(("x", (i - 1) % nx if self.px else i - 1, 0))
            if i < nx or self.px: cand_out.append(("x", i % nx if self.px else i, 0))
        if not self.px and i == nx:
            if j > 0 or self.py: cand_in.append(("y", nx, (j - 1) % ny if self.py else j - 1))
            if j < ny or self.py: cand_out.append(("y", nx, j % ny if self.py else j))
        if not self.py and j == ny:
            if i < nx or self.px: cand_in.append(("x", i % nx if self.px else i, ny))
            if i > 0 or self.px: cand_out.append(("x", (i - 1) % nx if self.px else i - 1, ny))
        if not self.px and i == 0:
            if j < ny or self.py: cand_in.append(("y", 0, j % ny if self.py else j))
            if j > 0 or self.py: cand_out.append(("y", 0, (j - 1) % ny if self.py else j - 1))
        assert len(cand_in) == 1 and len(cand_out) == 1, (i, j, cand_in, cand_out)
        return self.E[cand_in[0]], self.E[cand_out[0]]

    def wall_loops(self):
        """Wall edges grouped by connected wall (sharing vertices)."""
        walls = list(self.wall_edges)
        adj = {e: set() for e in walls}
        for v in self.wall_vertices:
            a, b = self.wall_neighbours(v)
            adj[a].add(b)
            adj[b].add(a)
        loops, seen = [], set()
        for e in walls:
            if e in seen:
                continue
            stack, comp = [e], []
            while stack:
                x = stack.pop()
                if x in seen:
                    continue
                seen.add(x)
                comp.append(x)
                stack.extend(adj[x] - seen)
            loops.append(comp)
        return loops

    # --------------------------------------------------------------- geometry
    def vx(self, i):
        return self.xs[i % self.nx] if self.px and i == self.nx else self.xs[i]

    def overlap(self):
        """O[v, c] = area of primal cell c inside the dual cell of vertex v."""
        O = np.zeros((self.nV, self.nC))
        for (i, j), c in self.C.items():
            dxl = self.xc[i] - self.xs[i]
            dxr = self.xs[i + 1] - self.xc[i]
            dyl = self.yc[j] - self.ys[j]
            dyr = self.ys[j + 1] - self.yc[j]
            O[self.wv(i, j), c] += dxl * dyl
            O[self.wv(i + 1, j), c] += dxr * dyl
            O[self.wv(i, j + 1), c] += dxl * dyr
            O[self.wv(i + 1, j + 1), c] += dxr * dyr
        return O

    def cell_area(self):
        return np.array([(self.xs[i + 1] - self.xs[i]) * (self.ys[j + 1] - self.ys[j]) for (i, j) in self.C])

    def primal_length(self):
        L = np.zeros(self.nE)
        for (d, i, j), e in self.E.items():
            L[e] = self.xs[i + 1] - self.xs[i] if d == "x" else self.ys[j + 1] - self.ys[j]
        return L

    def dual_length(self):
        """Length of the dual edge crossing each primal edge (half at walls)."""
        L = np.zeros(self.nE)
        for (d, i, j), e in self.E.items():
            if d == "x":
                lo, hi = self.wc(i, j - 1), self.wc(i, j)
                if lo is not None:
                    jj = (j - 1) % self.ny
                    L[e] += self.ys[jj + 1] - self.yc[jj]
                if hi is not None:
                    L[e] += self.yc[j % self.ny] - self.ys[j % self.ny]
            else:
                lo, hi = self.wc(i - 1, j), self.wc(i, j)
                if lo is not None:
                    ii = (i - 1) % self.nx
                    L[e] += self.xs[ii + 1] - self.xc[ii]
                if hi is not None:
                    L[e] += self.xc[i % self.nx] - self.xs[i % self.nx]
        return L

    def diamond_split(self):
        """D[c, e] = fraction of the diamond of primal edge e (edge x crossing dual edge)
        lying in primal cell c; columns sum to 1."""
        D = np.zeros((self.nC, self.nE))
        for (d, i, j), e in self.E.items():
            if d == "x":
                parts = [(self.wc(i, j - 1), None), (self.wc(i, j), None)]
                lo, hi = parts[0][0], parts[1][0]
                wlo = (self.ys[(j - 1) % self.ny + 1] - self.yc[(j - 1) % self.ny]) if lo is not None else 0
                whi = (self.yc[j % self.ny] - self.ys[j % self.ny]) if hi is not None else 0
            else:
                lo, hi = self.wc(i - 1, j), self.wc(i, j)
                wlo = (self.xs[(i - 1) % self.nx + 1] - self.xc[(i - 1) % self.nx]) if lo is not None else 0
                whi = (self.xc[i % self.nx] - self.xs[i % self.nx]) if hi is not None else 0
            s = wlo + whi
            if lo is not None:
                D[lo, e] += wlo / s
            if hi is not None:
                D[hi, e] += whi / s
        return D


def make_grid(nx, ny, periodic=(False, False), stretch=0.0, theta=None, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, 1, nx + 1)
    ys = np.linspace(0, 1, ny + 1)
    if stretch:
        xs[1:-1] += stretch * (rng.random(nx - 1) - 0.5) / nx
        ys[1:-1] += stretch * (rng.random(ny - 1) - 0.5) / ny
    thx = thy = None
    if theta is not None:
        thx = 0.5 + theta * (rng.random(nx) - 0.5)
        thy = 0.5 + theta * (rng.random(ny) - 0.5)
    return Grid2D(xs, ys, periodic, thx, thy)
