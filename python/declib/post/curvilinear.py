"""Curvilinear (mapped) meshes in NumPy: the coordinate map, its Jacobian, cell measures and Piola maps.

A mapped mesh is the image of its rectilinear reference grid (the
:class:`~declib.post.hdf5.MeshData` reference box, cells and layout) under
continuous piecewise-polynomial (CG) coordinates of degree 1 to 5, as
:class:`declib.geometry.PolynomialGeometry` defines them: on each primal
:math:`n`-cell the map is the tensor-product Lagrange interpolant of its nodes
(equispaced for degrees 1 and 2, Gauss–Lobatto for degrees 3 to 5). An
:class:`~declib.geometry.AnalyticGeometry` mesh is read through its interpolant
of degree ``checkpoint_degree`` (2 by default), as when it is reloaded without
its map. Everything here works on a mesh alone, with NumPy; :class:`~declib.post.hdf5.MeshData` uses it for its
:meth:`~declib.post.hdf5.MeshData.map` and
:meth:`~declib.post.hdf5.MeshData.jacobian`.
"""

from __future__ import annotations

from itertools import combinations, product

import numpy as np

#: Local node positions in a cell, per degree, on [0, 1].
LOCAL_NODES = {
    1: np.array([0.0, 1.0]),
    2: np.array([0.0, 0.5, 1.0]),
    3: np.array([0.0, 0.5 - 0.5 / np.sqrt(5.0), 0.5 + 0.5 / np.sqrt(5.0), 1.0]),
    4: np.array([0.0, 0.5 - 0.5 * np.sqrt(3.0 / 7.0), 0.5, 0.5 + 0.5 * np.sqrt(3.0 / 7.0), 1.0]),
    5: np.array([0.0, 0.5 - 0.5 * np.sqrt(1.0 / 3.0 + 2.0 * np.sqrt(7.0) / 21.0),
                 0.5 - 0.5 * np.sqrt(1.0 / 3.0 - 2.0 * np.sqrt(7.0) / 21.0),
                 0.5 + 0.5 * np.sqrt(1.0 / 3.0 - 2.0 * np.sqrt(7.0) / 21.0),
                 0.5 + 0.5 * np.sqrt(1.0 / 3.0 + 2.0 * np.sqrt(7.0) / 21.0), 1.0]),
}


def local_nodes(degree: int) -> np.ndarray:
    """Positions on [0, 1] of the Lagrange nodes of a cell for ``degree`` 1 to 5."""
    if degree not in LOCAL_NODES:
        raise ValueError(f"the coordinate degree must be 1 to 5, got {degree}")
    return LOCAL_NODES[degree]


def reference_nodes(mesh, axis: int, degree: int | None = None) -> np.ndarray:
    """Reference positions of the :math:`pN + 1` nodes along ``axis`` (the last one on the far wall or seam)."""
    p = mesh.degree if degree is None else degree
    t = local_nodes(p)
    N = mesh.cells[axis]
    v = mesh.vertex(axis, np.arange(N + 1))
    inner = (v[:-1, None] + t[None, :-1] * (v[1:] - v[:-1])[:, None]).reshape(-1)
    return np.concatenate([inner, v[-1:]])


def _lagrange(t: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lagrange basis values and derivatives at ``t`` (shape (P,)) for ``nodes``, both (P, len(nodes))."""
    m = len(nodes)
    B = np.ones((len(t), m))
    D = np.zeros((len(t), m))
    for i in range(m):
        others = [j for j in range(m) if j != i]
        den = np.prod([nodes[i] - nodes[j] for j in others])
        for j in others:
            B[:, i] *= t - nodes[j]
            term = np.ones_like(t)
            for q in others:
                if q != j:
                    term = term * (t - nodes[q])
            D[:, i] += term
        B[:, i] /= den
        D[:, i] /= den
    return B, D


def period_shifts(mesh) -> np.ndarray:
    """Shift :math:`\\Phi(\\xi + L_a e_a) - \\Phi(\\xi)` of each periodic axis (zero rows elsewhere), shape (n, n)."""
    n = mesh.dim
    out = np.zeros((n, n))
    for a in range(n):
        if mesh.periodic[a]:
            out[a] = np.take(mesh.nodes, -1, axis=a).reshape(-1, n)[0] - np.take(mesh.nodes, 0, axis=a).reshape(-1, n)[0]
    return out


def _evaluate_inside(mesh, xi: np.ndarray, want_j: bool):
    """The CG map (and Jacobian) at points inside the reference box along non-periodic axes."""
    n, p = mesh.dim, mesh.degree
    t_nodes = local_nodes(p)
    xi = xi.copy()
    offset = np.zeros((len(xi), n))
    shifts = period_shifts(mesh)
    cells, Bs, Ds = [], [], []
    for a in range(n):
        o, L, N = mesh.origin[a], mesh.lengths[a], mesh.cells[a]
        if mesh.periodic[a]:
            m = np.floor((xi[:, a] - o) / L)
            xi[:, a] -= m * L
            offset += m[:, None] * shifts[a][None, :]
        v = mesh.vertex(a, np.arange(N + 1))
        e = np.clip(np.searchsorted(v, xi[:, a], side="right") - 1, 0, N - 1)
        w = v[e + 1] - v[e]
        B, D = _lagrange((xi[:, a] - v[e]) / w, t_nodes)
        cells.append(e)
        Bs.append(B)
        Ds.append(D / w[:, None])
    x = offset
    J = np.zeros((len(xi), n, n)) if want_j else None
    for loc in product(range(p + 1), repeat=n):
        node = mesh.nodes[tuple(p * cells[a] + loc[a] for a in range(n))]
        basis = np.ones(len(xi))
        for a in range(n):
            basis = basis * Bs[a][:, loc[a]]
        x = x + basis[:, None] * node
        if want_j:
            for b in range(n):
                db = Ds[b][:, loc[b]].copy()
                for a in range(n):
                    if a != b:
                        db *= Bs[a][:, loc[a]]
                J[:, :, b] += db[:, None] * node
    return x, J


def _evaluate(mesh, xi: np.ndarray, want_j: bool, axis: int = 0):
    """The map with point reflection beyond the walls of non-periodic axes ``axis`` and above."""
    n = mesh.dim
    for a in range(axis, n):
        if mesh.periodic[a]:
            continue
        lo, hi = mesh.origin[a], mesh.origin[a] + mesh.lengths[a]
        out = (xi[:, a] < lo) | (xi[:, a] > hi)
        if not np.any(out):
            continue
        x = np.zeros((len(xi), n))
        J = np.zeros((len(xi), n, n)) if want_j else None
        keep = ~out
        if np.any(keep):
            xk, Jk = _evaluate(mesh, xi[keep], want_j, a + 1)
            x[keep] = xk
            if want_j:
                J[keep] = Jk
        q = xi[out]
        wall = np.where(q[:, a] < lo, lo, hi)
        on_wall = q.copy()
        on_wall[:, a] = wall
        mirror = q.copy()
        mirror[:, a] = 2 * wall - q[:, a]
        xw, Jw = _evaluate(mesh, on_wall, want_j, a)
        xm, Jm = _evaluate(mesh, mirror, want_j, a)
        x[out] = 2 * xw - xm
        if want_j:
            Jo = 2 * Jw - Jm
            Jo[:, :, a] = Jm[:, :, a]
            J[out] = Jo
        return x, J
    return _evaluate_inside(mesh, xi, want_j)


def evaluate(mesh, xi, jacobian: bool = False):
    """Physical points (and Jacobians) of the reference points ``xi`` of shape (..., n).

    Returns ``x`` of shape (..., n), and with ``jacobian`` also ``J`` of shape
    (..., n, n) with ``J[..., i, a]`` = :math:`\\partial x_i / \\partial \\xi_a`.
    A periodic axis wraps with its shift; beyond a wall the map is extended
    by point reflection, as in the library.
    """
    xi = np.asarray(xi, dtype=float)
    n = mesh.dim
    flat = xi.reshape(-1, n)
    x, J = _evaluate(mesh, flat, jacobian)
    x = x.reshape(xi.shape)
    if jacobian:
        return x, J.reshape(xi.shape + (n,))
    return x


def nodes_from_strata(cells, strata: dict[int, np.ndarray]) -> np.ndarray:
    """Degree-2 node grid (``indexing="ij"``) from the images of the reference midpoints of every primal cell.

    ``strata[mask]`` holds the points of stratum ``mask`` with shape
    ``(*extent, n)`` (``N`` entries along spanned axes, ``N + 1`` along the
    others, periodic ones included): entry ``e`` along axis ``a`` is node
    ``2 e`` (``2 e + 1`` where the stratum spans the axis).
    """
    n = len(cells)
    out = np.zeros(tuple(2 * N + 1 for N in cells) + (n,))
    for mask, pts in strata.items():
        idx = tuple(slice(1 if mask >> a & 1 else 0, None, 2) for a in range(n))
        out[idx] = pts
    return out


def volume_element(J: np.ndarray, axes: int) -> np.ndarray:
    """:math:`\\sqrt{\\det(J_A^T J_A)}` for the columns ``axes`` (a bit mask) of the Jacobians ``J`` (..., n, n)."""
    cols = [a for a in range(J.shape[-1]) if axes >> a & 1]
    if not cols:
        return np.ones(J.shape[:-2])
    JA = J[..., cols]
    return np.sqrt(np.abs(np.linalg.det(np.swapaxes(JA, -1, -2) @ JA)))


def _axis_rule(mesh, mask: int, complex: str, axis: int, npts: int) -> tuple[np.ndarray, np.ndarray]:
    """Points and weights along ``axis`` for the cells of stratum ``mask`` (rows: cells; columns: points)."""
    from declib.post import cells as _cells

    count = _cells.extent(mesh, mask)[axis]
    i = np.arange(count)
    spans = bool(mask >> axis & 1)
    extends = spans if complex == "primal" else not spans
    if not extends:
        x = mesh.centre(axis, i) if spans else mesh.vertex(axis, i)
        return x[:, None], np.ones((count, 1))
    g, w = np.polynomial.legendre.leggauss(npts)
    g, w = 0.5 * (g + 1), 0.5 * w
    if complex == "primal":
        pieces = [(mesh.vertex(axis, i), mesh.vertex(axis, i + 1))]
    else:  # the dual cell, split at the primal plane it crosses (the map is piecewise)
        lo, hi = mesh.centre(axis, i - 1), mesh.centre(axis, i)
        if not mesh.periodic[axis]:
            lo = np.maximum(lo, mesh.origin[axis])
            hi = np.minimum(hi, mesh.origin[axis] + mesh.lengths[axis])
        mid = mesh.vertex(axis, i)
        pieces = [(lo, mid), (mid, hi)]
    pts = np.concatenate([a[:, None] + g[None, :] * (b - a)[:, None] for a, b in pieces], axis=1)
    wts = np.concatenate([w[None, :] * (b - a)[:, None] for a, b in pieces], axis=1)
    return pts, wts


def measures(mesh, mask: int, complex: str) -> np.ndarray:
    """Measure of each cell stored on stratum ``mask`` of a mapped mesh, by tensor Gauss quadrature.

    Primal cells are images of reference boxes; dual cells are the images of
    the reference dual cells (reference-centre placement), split at the
    primal planes they cross, cut off at the walls.
    """
    from declib.post import cells as _cells

    n = mesh.dim
    axes = _cells.cell_axes(mask, n, complex)
    npts = mesh.degree + 1
    rules = [_axis_rule(mesh, mask, complex, a, npts) for a in range(n)]
    out = np.zeros(_cells.extent(mesh, mask))
    for i0 in range(out.shape[0]):  # one plane at a time keeps memory bounded in 3D
        P = [rules[0][0][i0:i0 + 1]] + [r[0] for r in rules[1:]]
        W = [rules[0][1][i0:i0 + 1]] + [r[1] for r in rules[1:]]
        # Broadcast to (c_0, q_0, c_1, q_1, ...).
        shape = []
        for a in range(n):
            shape += list(P[a].shape)
        xi = np.zeros(tuple(shape) + (n,))
        wt = np.ones(tuple(shape))
        for a in range(n):
            s = [1] * (2 * n)
            s[2 * a], s[2 * a + 1] = P[a].shape
            xi[..., a] = P[a].reshape(s)
            wt = wt * W[a].reshape(s)
        _, J = evaluate(mesh, xi, jacobian=True)
        vals = volume_element(J, axes) * wt
        out[i0] = vals.sum(axis=tuple(range(1, 2 * n, 2))).reshape(out.shape[1:])
    return out


def piola(J: np.ndarray, k: int, kind: str) -> np.ndarray:
    """The matrices taking reference proxies to physical ones at Jacobians ``J`` (..., n, n).

    ``"n_minus_one_form"``: :math:`J / \\det J` (a flux vector);
    ``"one_form"`` and ``"components"``: the inverse transpose of the
    :math:`k`-th compound matrix of :math:`J` (:math:`J^{-T}` for a 1-form),
    acting on the coefficients in the basis :math:`dx^I`, ordered by axis
    mask. As :cpp:class:`declib::ProxyReconstruction`.
    """
    n = J.shape[-1]
    if kind == "n_minus_one_form":
        return J / np.linalg.det(J)[..., None, None]
    sets = sorted(sum(1 << a for a in c) for c in combinations(range(n), k))
    idx = [[a for a in range(n) if s >> a & 1] for s in sets]
    m = len(sets)
    C = np.ones(J.shape[:-2] + (m, m))
    if k > 0:
        for r in range(m):
            for c in range(m):
                C[..., r, c] = np.linalg.det(J[..., idx[r], :][..., idx[c]])
    return np.swapaxes(np.linalg.inv(C), -1, -2)
