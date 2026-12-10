"""Polynomial (CG) geometries: which metric the star can read, and what the degree caps.

A `PolynomialGeometry` of degree p is the piecewise polynomial interpolant of a map on the
cells of the grid (Gauss-Lobatto nodes). Its cells, and so the cochains of a field, are the
images of the reference cells under the interpolant; its own Jacobian jumps across cells.
2D periodic map of periodic.py; the star reads the metric

    grid     : as `GridMappedGeometry::grid_jacobian()`: seven-point (sixth-order) differences
               along each axis of the interpolant at the points xi + m h e_b;
    lattice  : from the positions of the grid vertices alone: derivative of the eight-point
               Lagrange interpolant of the vertex positions (a smooth map through the vertices);
    element  : the interpolant's own Jacobian at the point (one-sided at cell boundaries).

The true cochains are integrals over the cells of the interpolant (dual cells in two panels
per axis, since they straddle the cells). 0-form problems only use the vertices.

    OMP_NUM_THREADS=1 python3 polynomial.py
"""
import sys
import time

import numpy as np

from axis import Axis
from colloc import Map, Star, cg, lin, maxnorm, row
from periodic import smooth_form, waves


def lobatto(deg):
    if deg == 1:
        return np.array([0.0, 1.0])
    r = np.polynomial.legendre.Legendre.basis(deg).deriv().roots()
    return (np.concatenate([[-1.0], np.sort(r.real), [1.0]]) + 1) / 2


def lagrange(nodes, t):
    """Values and derivatives of the Lagrange basis on `nodes` at t: two lists of arrays."""
    m = len(nodes)
    val, der = [], []
    for i in range(m):
        v = np.ones_like(t)
        for j in range(m):
            if j != i:
                v = v * (t - nodes[j]) / (nodes[i] - nodes[j])
        d = np.zeros_like(t)
        for j in range(m):
            if j == i:
                continue
            term = np.ones_like(t) / (nodes[i] - nodes[j])
            for l in range(m):
                if l not in (i, j):
                    term = term * (t - nodes[l]) / (nodes[i] - nodes[l])
            d = d + term
        val.append(v)
        der.append(d)
    return val, der


class PiecewiseMap:
    """The degree-`deg` interpolant of `mp` on N^n cells (n = 2), or the Lagrange interpolant of the vertices."""

    def __init__(self, mp, N, deg, metric="grid"):
        self.mp, self.N, self.deg, self.n, self.A = mp, N, deg, mp.n, mp.A
        self.nodes = lobatto(deg)
        self.metric = metric

    def _interp(self, s, nodes, with_der):
        """Tensor-product Lagrange interpolation of the map through the nodes (in cells) of each point's cell."""
        N, n = self.N, self.n
        s = np.broadcast_arrays(*s)
        cell = [np.floor(v * N) for v in s]
        t = [v * N - c for v, c in zip(s, cell)]
        basis = [lagrange(nodes, tt) for tt in t]
        x = [0.0] * n
        dx = [[0.0] * n for _ in range(n)]
        m = len(nodes)
        for i0 in range(m):
            for i1 in range(m):
                X = self.mp.x([(cell[0] + nodes[i0]) / N, (cell[1] + nodes[i1]) / N])
                w = basis[0][0][i0] * basis[1][0][i1]
                for i in range(n):
                    x[i] = x[i] + w * X[i]
                if with_der:
                    w0 = basis[0][1][i0] * basis[1][0][i1] * N
                    w1 = basis[0][0][i0] * basis[1][1][i1] * N
                    for i in range(n):
                        dx[i][0] = dx[i][0] + w0 * X[i]
                        dx[i][1] = dx[i][1] + w1 * X[i]
        if not with_der:
            return x
        J = np.empty(s[0].shape + (n, n))
        for i in range(n):
            for j in range(n):
                J[..., i, j] = dx[i][j]
        return x, J

    def x(self, s):
        return self._interp(s, self.nodes, False)

    def jac(self, s):
        """The interpolant's own Jacobian (exact inside the cells)."""
        return self._interp(s, self.nodes, True)[1]

    def grid_jac(self, s):
        """Seven-point differences of the interpolant along each axis (grid_jacobian of the library)."""
        w = np.array([-1 / 60, 3 / 20, -3 / 4, 0, 3 / 4, -3 / 20, 1 / 60]) * self.N
        s = np.broadcast_arrays(*s)
        J = np.zeros(s[0].shape + (self.n, self.n))
        for b in range(self.n):
            for m in range(-3, 4):
                if w[m + 3] == 0:
                    continue
                sh = [v + (m / self.N if a == b else 0.0) for a, v in enumerate(s)]
                X = self.x(sh)
                for i in range(self.n):
                    J[..., i, b] += w[m + 3] * X[i]
        return J

    def lattice_jac(self, s):
        """Derivative of the eight-point Lagrange interpolant of the vertex positions."""
        return self._interp(s, np.arange(-3.0, 5.0), True)[1]

    def star_jac(self, s):
        return {"grid": self.grid_jac, "lattice": self.lattice_jac, "element": self.jac}[self.metric](s)


def star_error(order, N, mp, deg, metric):
    pm = PiecewiseMap(mp, N, deg, metric) if deg else mp
    st = Star([Axis(N, order) for _ in range(2)], pm, "ma", jacobian=pm.star_jac if deg else None,
              dual_panels=2 if deg else 1)
    c, f = st.cochains(1, st.pullback(1, smooth_form(mp, 1)))
    s = st.star(1, c)
    return max(np.max(np.abs(a - b)) for a, b in zip(s, f)) / maxnorm(f)


def poisson_error(order, N, mp, deg, metric):
    pm = PiecewiseMap(mp, N, deg, metric) if deg else mp
    st = Star([Axis(N, order) for _ in range(2)], pm, "ma", jacobian=pm.star_jac if deg else None)
    x = mp.x(st.coords(()))            # the vertices are exact for every degree
    u = f = 0
    for K, amp, ph in waves(mp):
        phase = K[0] * x[0] + K[1] * x[1] + ph
        u = u + amp * np.cos(phase)
        f = f + amp * (K @ K + 1) * np.cos(phase)
    u = np.broadcast_to(u, (N, N)).copy()
    f = np.broadcast_to(f, (N, N)).copy()
    A = lambda v: lin(1, st.dT(0, st.mass(1, st.d(0, v))), 1, st.mass(0, v))
    sol, it = cg(A, st.mass(0, [f]))
    return np.max(np.abs(sol[0] - u)) / np.max(np.abs(u))


def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    mp = Map(2, 0.5, 0.25)
    ns = [16, 32, 64] if quick else [16, 32, 64, 128]
    cases = [(0, "grid", "analytic map"), (1, "element", "degree 1, element Jacobian"), (1, "grid", "degree 1, grid differences"),
             (1, "lattice", "degree 1, vertex lattice"), (2, "grid", "degree 2, grid differences"),
             (3, "element", "degree 3, element Jacobian"), (3, "grid", "degree 3, grid differences"),
             (4, "grid", "degree 4, grid differences"), (5, "grid", "degree 5, grid differences"),
             (5, "lattice", "degree 5, vertex lattice")]
    print(f"2D periodic map (sigma = 0.5, a = 0.25), 'ma' stencil, N = {ns}; relative max errors\n")
    for order in (4, 6):
        print(f"order {order}: star of 1-forms, true cochains on the cells of the geometry")
        for deg, metric, name in cases:
            row(name, [star_error(order, N, mp, deg, metric) for N in ns])
        print(f"order {order}: (-Lap + 1) u = f for 0-forms")
        for deg, metric, name in cases:
            row(name, [poisson_error(order, N, mp, deg, metric) for N in ns])
        print(f"   [{time.time() - t0:.0f} s]\n", flush=True)


if __name__ == "__main__":
    main()
