"""Cells of a structured (DMStag) complex: strata, coordinates and measures.

Everything here is computed from a :class:`~declib.post.MeshData` alone, with
NumPy, following the conventions of the *Structured grids* user-guide page:

- a stratum is the set of primal cells spanning a given set of axes, written
  as an axis bit mask (bit ``a`` set when the cells extend along axis ``a``)
  and named as in checkpoint files (``vertex``, ``edge_x``, ..., ``element``);
- along an axis a stratum spans there are :math:`N` cells; along an axis it
  does not span there are :math:`N+1` planes on a non-periodic axis and
  :math:`N` on a periodic one;
- a dual cell is stored on the stratum of the primal cell it crosses and
  spans the complementary axes; dual cells crossing a primal cell in a
  boundary plane are cut in half along each such axis.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

AXES = "xyz"


def stratum_name(mask: int, dim: int) -> str:
    """Name of the stratum ``mask`` in dimension ``dim``, as in checkpoint files."""
    k = bin(mask).count("1")
    if k == 0:
        return "vertex"
    if k == dim:
        return "element"
    return ("edge_" if k == 1 else "face_") + "".join(AXES[a] for a in range(dim) if mask >> a & 1)


def stratum_mask(name: str, dim: int) -> int:
    """Axis bit mask of the stratum called ``name`` in dimension ``dim``."""
    if name == "vertex":
        return 0
    if name == "element":
        return (1 << dim) - 1
    kind, _, letters = name.partition("_")
    if kind not in ("edge", "face") or not letters or any(c not in AXES[:dim] for c in letters):
        raise ValueError(f"unknown stratum {name!r} in {dim}D")
    return sum(1 << AXES.index(c) for c in letters)


def strata(dim: int, k: int) -> list[int]:
    """Masks of the strata of primal ``k``-cells, in increasing order (the file and DMStag order)."""
    return sorted(sum(1 << a for a in c) for c in combinations(range(dim), k))


def complement(mask: int, dim: int) -> int:
    """The axes of dimension ``dim`` not in ``mask``."""
    return ~mask & ((1 << dim) - 1)


def basis_index(mask: int, dim: int) -> int:
    r"""Position of :math:`dx^A` among the basis :math:`k`-forms (axis sets of the same size, by mask)."""
    k = bin(mask).count("1")
    return sum(1 for m in range(mask) if bin(m).count("1") == k and m < (1 << dim))


def extent(mesh, mask: int) -> tuple[int, ...]:
    """Number of cells of stratum ``mask`` along each axis."""
    out = []
    for a in range(mesh.dim):
        N = mesh.cells[a]
        out.append(N if (mask >> a & 1) or mesh.periodic[a] else N + 1)
    return tuple(out)


def axis_coordinates(mesh, mask: int, axis: int) -> np.ndarray:
    """Coordinates along ``axis`` of the points representing the cells of stratum ``mask``.

    Along a spanned axis this is the dual vertex plane inside the primal
    cell (its midpoint with uniform primal cells), otherwise the vertex plane.
    """
    i = np.arange(extent(mesh, mask)[axis])
    return mesh.centre(axis, i) if mask >> axis & 1 else mesh.vertex(axis, i)


def coordinates(mesh, mask: int) -> tuple[np.ndarray, ...]:
    """Centres of the primal cells of stratum ``mask``, as ``meshgrid(indexing="ij")`` arrays.

    This is also where the dual cell stored on that stratum crosses it (a
    dual vertex at an element centre, a dual edge through a face centre...),
    so it is the point that represents a value of either complex. On a
    mapped mesh these are the images of the reference points.
    """
    grids = np.meshgrid(*(axis_coordinates(mesh, mask, a) for a in range(mesh.dim)), indexing="ij")
    return mesh.map_arrays(*grids)


def axis_lengths(mesh, mask: int, axis: int, complex: str) -> np.ndarray:
    """Length along ``axis`` of each cell stored on stratum ``mask`` (1 where the cell does not extend along it).

    Primal cells extend along the axes of ``mask``, dual cells along the
    others; a dual cell crossing a boundary plane of a non-periodic axis is
    cut off at the wall along that axis.
    """
    n = extent(mesh, mask)[axis]
    spans = bool(mask >> axis & 1)
    i = np.arange(n)
    if complex == "primal":
        return mesh.vertex(axis, i + 1) - mesh.vertex(axis, i) if spans else np.ones(n)
    if complex != "dual":
        raise ValueError(f"complex must be 'primal' or 'dual', got {complex!r}")
    if spans:
        return np.ones(n)
    lo = mesh.centre(axis, i - 1)
    hi = mesh.centre(axis, i)
    if not mesh.periodic[axis]:
        lo = np.maximum(lo, mesh.origin[axis])
        hi = np.minimum(hi, mesh.origin[axis] + mesh.lengths[axis])
    return hi - lo


def measures(mesh, mask: int, complex: str) -> np.ndarray:
    """Measure of each cell stored on stratum ``mask``: primal cells, or the dual cells crossing them.

    On a mapped mesh the measures of the curved cells, by quadrature
    (:func:`declib.post.curvilinear.measures`).
    """
    if mesh.mapped:
        from declib.post import curvilinear as _curv

        return _curv.measures(mesh, mask, complex)
    out = np.ones(extent(mesh, mask))
    for a in range(mesh.dim):
        shape = [1] * mesh.dim
        shape[a] = -1
        out = out * axis_lengths(mesh, mask, a, complex).reshape(shape)
    return out


def storage_strata(dim: int, degree: int, complex: str) -> list[int]:
    """Strata holding a ``degree``-form hosted on ``complex``: primal ``degree``-cells, or primal ``(dim - degree)``-cells."""
    return strata(dim, degree if complex == "primal" else dim - degree)


def cell_axes(mask: int, dim: int, complex: str) -> int:
    """Axes along which the cell (primal, or the dual cell crossing it) stored on ``mask`` extends."""
    return mask if complex == "primal" else complement(mask, dim)


# ---------------------------------------------------------------------------
# Cell geometry for mesh plots

#: DMStag slot names of each stratum mask, per dimension.
SLOT_NAMES = {
    1: {0b0: "LEFT", 0b1: "ELEMENT"},
    2: {0b00: "DOWN_LEFT", 0b01: "DOWN", 0b10: "LEFT", 0b11: "ELEMENT"},
    3: {0b000: "BACK_DOWN_LEFT", 0b001: "BACK_DOWN", 0b010: "BACK_LEFT", 0b100: "DOWN_LEFT",
        0b011: "BACK", 0b101: "DOWN", 0b110: "LEFT", 0b111: "ELEMENT"},
}


def _gauss_legendre(npts: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [0, 1]."""
    x, w = np.polynomial.legendre.leggauss(npts)
    return 0.5 * (x + 1.0), 0.5 * w


def quadrature_points_per_axis(order: int) -> int:
    """Points per spanned axis of the tensor Gauss rule the de Rham map uses for ``order``."""
    return max(1, (order + 2) // 2)


def _intervals(mesh, axis: int, i: int, spans_primal: bool, complex: str):
    """Pieces [lo, hi] along ``axis`` of the cell (primal or dual) stored at index ``i`` of a stratum.

    A degenerate piece (lo == hi) means the cell does not extend along the
    axis. A dual cell crossing plane 0 of a periodic axis wraps around the
    domain and comes back as two pieces, one at each end.
    """
    o, L, N = mesh.origin[axis], mesh.lengths[axis], mesh.cells[axis]
    x = lambda j: float(mesh.vertex(axis, j))
    c = lambda j: float(mesh.centre(axis, j))
    if complex == "primal":
        if spans_primal:
            return [(x(i), x(i + 1))]
        return [(x(i), x(i))]
    if spans_primal:  # the dual cell sits at the dual vertex plane inside the primal cell
        return [(c(i), c(i))]
    lo, hi = c(i - 1), c(i)
    if mesh.periodic[axis]:
        if i == 0:
            return [(o, c(0)), (c(N - 1), o + L)]
        return [(lo, hi)]
    return [(max(lo, o), min(hi, o + L))]


def _on_boundary_plane(mesh, mask: int, idx) -> list[tuple[int, int]]:
    """(axis, side) of every boundary plane the primal cell (mask, idx) lies in; side 0 low, 1 high."""
    out = []
    for a in range(mesh.dim):
        if mesh.periodic[a] or (mask >> a & 1):
            continue
        if idx[a] == 0:
            out.append((a, 0))
        elif idx[a] == mesh.cells[a]:
            out.append((a, 1))
    return out


def _product(pieces):
    out = [()]
    for p in pieces:
        out = [q + (r,) for q in out for r in p]
    return out


def cell_boxes(mesh, complex: str, k: int):
    """Every ``k``-cell of the primal or dual complex as axis-aligned boxes.

    Yields dictionaries with:

    - ``boxes``: list of (lo, hi) corner pairs (several when a dual cell
      wraps around a periodic axis or is an extended boundary cell lying in
      several boundary faces);
    - ``axes``: mask of the axes the cell extends along;
    - ``storage``: (stratum mask, i, j, k) of the slot that stores the cell,
      with -1 or N along the face axis for an extended boundary dual cell
      (as in the user guide);
    - ``primal``: (mask, i, j, k) of the primal cell it belongs to (itself,
      the primal cell it crosses, or the primal boundary cell it is paired
      with);
    - ``kind``: ``"interior"``, ``"boundary"`` (a primal cell in a boundary
      plane, or an extended boundary dual cell), or ``"half"`` (a dual cell
      crossing a primal cell in a boundary plane, cut along that axis).
    """
    n = mesh.dim
    pad = (0,) * (3 - n)
    if complex == "primal":
        for mask in strata(n, k):
            for idx in np.ndindex(*extent(mesh, mask)):
                pieces = [_intervals(mesh, a, idx[a], bool(mask >> a & 1), "primal") for a in range(n)]
                lo_hi = _product(pieces)
                box = (tuple(p[0] for p in lo_hi[0]), tuple(p[1] for p in lo_hi[0]))
                yield dict(boxes=[box], axes=mask, storage=(mask,) + idx + pad, primal=(mask,) + idx + pad,
                           kind="boundary" if _on_boundary_plane(mesh, mask, idx) else "interior")
        return
    if complex != "dual":
        raise ValueError(f"complex must be 'primal' or 'dual', got {complex!r}")
    # Dual k-cells crossing primal (n-k)-cells.
    for T in strata(n, n - k):
        axes = complement(T, n)
        for idx in np.ndindex(*extent(mesh, T)):
            pieces = [_intervals(mesh, a, idx[a], bool(T >> a & 1), "dual") for a in range(n)]
            boxes = [(tuple(p[0] for p in c), tuple(p[1] for p in c)) for c in _product(pieces)]
            yield dict(boxes=boxes, axes=axes, storage=(T,) + idx + pad, primal=(T,) + idx + pad,
                       kind="half" if _on_boundary_plane(mesh, T, idx) else "interior")
    # Extended boundary dual k-cells, paired with primal boundary (n-1-k)-cells.
    if k > n - 1:
        return
    for A in strata(n, n - 1 - k):
        for idx in np.ndindex(*extent(mesh, A)):
            faces = _on_boundary_plane(mesh, A, idx)
            if not faces:
                continue
            boxes = []
            for b, side in faces:
                pieces = []
                for a in range(n):
                    if a == b:
                        x = mesh.origin[a] + side * mesh.lengths[a]
                        pieces.append([(x, x)])
                    else:
                        pieces.append(_intervals(mesh, a, idx[a], bool(A >> a & 1), "dual"))
                boxes += [(tuple(p[0] for p in c), tuple(p[1] for p in c)) for c in _product(pieces)]
            b, side = faces[0]
            slot = list(idx)
            slot[b] = -1 if side == 0 else mesh.cells[b]
            yield dict(boxes=boxes, axes=complement(A, n) & ~(1 << b), storage=(A | (1 << b),) + tuple(slot) + pad,
                       primal=(A,) + idx + pad, kind="boundary", faces=faces)


def _box_corners(lo, hi, axes: int, n: int) -> np.ndarray:
    """Corners of a box, in the order 0..2^k-1 over its spanned axes (x fastest)."""
    span = [a for a in range(n) if axes >> a & 1]
    out = []
    for bits in range(1 << len(span)):
        p = list(lo)
        for m, a in enumerate(span):
            if bits >> m & 1:
                p[a] = hi[a]
        out.append(p)
    return np.array(out, dtype=float)


def mesh_entities(mesh, complex: str, k: int, part: str = "all", include_half_cells: bool = False,
                  quadrature: int | None = None) -> dict:
    """The geometry behind the mesh plots, as arrays, for one family of cells.

    Parameters
    ----------
    mesh : ~declib.post.hdf5.MeshData
        The mesh.
    complex : {"primal", "dual"}
        Which complex.
    k : int
        Cell dimension.
    part : {"all", "interior", "boundary"}
        Interior and/or boundary cells. Primal boundary cells are those
        lying in a boundary plane of a non-periodic axis. Dual boundary cells
        are the extended boundary dual cells, which lie in the boundary; dual
        cells crossing a boundary plane (half cells) count as interior unless
        ``include_half_cells`` is True.
    include_half_cells : bool, default False
        Count dual half cells as boundary cells.
    quadrature : int, optional
        Also return the points and weights of the tensor Gauss rule of this
        polynomial order on every piece, with unit tangents (``k = 1``) and
        unit normals (``k = n - 1``) there.

    Returns
    -------
    dict
        ``pieces`` (array of shape (pieces, 2**k, dim) with the corners of
        each box piece, x fastest), ``piece_cell`` (cell of each piece),
        ``centers`` (cells, dim; the point that represents the cell, as in
        :meth:`~declib.post.hdf5.FormData.coordinates`), ``storage`` and
        ``primal`` (cells, 4), ``kind`` (cells,), ``axes`` (cells,), and with
        ``quadrature``: ``points`` (q, dim), ``weights`` (q,), ``point_cell``
        (q,), and ``tangents`` or ``normals`` (q, dim) where defined.
        ``segments`` (pieces, s, 2, dim; for ``k = 1``) and ``quads``
        (pieces, f, 4, dim; for ``k >= 2``, the faces of each piece) are
        what a plot draws: one segment or face per piece on a rectilinear
        mesh, and on a mapped mesh the curved pieces split at the primal
        planes and into :data:`CURVE_SEGMENTS` parts, mapped. All points,
        weights, tangents and normals are physical on a mapped mesh, where
        the quadrature rule is applied on each part of a piece between the
        primal planes it crosses.
    """
    from declib.post import orientation as _or

    if part not in ("all", "interior", "boundary"):
        raise ValueError(f"part must be 'all', 'interior' or 'boundary', got {part!r}")
    n = mesh.dim
    pieces, piece_cell, centers, storage, primal, kinds, axes_list = [], [], [], [], [], [], []
    for cell in cell_boxes(mesh, complex, k):
        is_bnd = cell["kind"] == "boundary" or (include_half_cells and cell["kind"] == "half")
        if (part == "interior" and is_bnd) or (part == "boundary" and not is_bnd):
            continue
        c = len(centers)
        for lo, hi in cell["boxes"]:
            pieces.append(_box_corners(lo, hi, cell["axes"], n))
            piece_cell.append(c)
        pm = cell["primal"]
        spans = np.array([pm[0] >> a & 1 for a in range(n)], dtype=float)
        centers.append(np.array([mesh.centre(a, pm[1 + a]) if spans[a] else mesh.vertex(a, pm[1 + a])
                                 for a in range(n)], dtype=float))
        storage.append(cell["storage"])
        primal.append(pm)
        kinds.append(cell["kind"])
        axes_list.append(cell["axes"])
    out = dict(
        pieces=np.array(pieces, dtype=float).reshape(len(pieces), 1 << k, n),
        piece_cell=np.array(piece_cell, dtype=int),
        centers=np.array(centers, dtype=float).reshape(-1, n),
        storage=np.array(storage, dtype=int).reshape(-1, 4),
        primal=np.array(primal, dtype=int).reshape(-1, 4),
        kind=np.array(kinds, dtype=object),
        axes=np.array(axes_list, dtype=int),
    )
    _add_drawing(mesh, out, k)
    if quadrature is not None:
        npts = quadrature_points_per_axis(quadrature)
        gx, gw = _gauss_legendre(npts)
        pts, wts, pcell, tang, norm = [], [], [], [], []
        for p, c in zip(out["pieces"], out["piece_cell"]):
            ax = out["axes"][c]
            span = [a for a in range(n) if ax >> a & 1]
            # A mapped mesh is piecewise polynomial: split the piece at the primal planes it crosses.
            breaks = [_breakpoints(mesh, p[0][a], p[-1][a], a) for a in span]
            for sub in np.ndindex(*[len(b) - 1 for b in breaks]):
                lo, hi = p[0].copy(), p[-1].copy()
                for m, a in enumerate(span):
                    lo[a], hi[a] = breaks[m][sub[m]], breaks[m][sub[m] + 1]
                for ii in np.ndindex(*([npts] * len(span))):
                    x = lo.copy()
                    w = 1.0
                    for m, a in enumerate(span):
                        x[a] = lo[a] + gx[ii[m]] * (hi[a] - lo[a])
                        w *= gw[ii[m]] * (hi[a] - lo[a])
                    pts.append(x)
                    wts.append(w)
                    pcell.append(c)
                    if k == 1:
                        tang.append(_or.tangent(ax, n))
                    if k == n - 1:
                        norm.append(_or.normal(ax, n))
        out["points"] = np.array(pts, dtype=float).reshape(-1, n)
        out["weights"] = np.array(wts, dtype=float)
        out["point_cell"] = np.array(pcell, dtype=int)
        if k == 1:
            out["tangents"] = np.array(tang, dtype=float).reshape(-1, n)
        if k == n - 1:
            out["normals"] = np.array(norm, dtype=float).reshape(-1, n)
        if mesh.mapped:
            _map_quadrature(mesh, out, k)
    if mesh.mapped:
        out["pieces"] = mesh.map(out["pieces"])
        out["centers"] = mesh.map(out["centers"])
    return out


#: Parts each curved piece of a mapped mesh is drawn with, between primal planes, per axis.
CURVE_SEGMENTS = 8


def _breakpoints(mesh, lo: float, hi: float, axis: int) -> np.ndarray:
    """[lo, hi] split at the primal planes strictly inside it on a mapped mesh (just [lo, hi] otherwise)."""
    if not mesh.mapped or hi == lo:
        return np.array([lo, hi])
    v = mesh.vertex(axis, np.arange(-1, mesh.cells[axis] + 2))
    tol = 1e-12 * (hi - lo)
    return np.concatenate([[lo], v[(v > lo + tol) & (v < hi - tol)], [hi]])


def _piece_params(mesh, lo: float, hi: float, axis: int) -> np.ndarray:
    """Parameters along ``axis`` drawing [lo, hi]: split at the primal planes inside, then into parts."""
    if not mesh.mapped or hi == lo:
        return np.array([lo, hi])
    br = _breakpoints(mesh, lo, hi, axis)
    t = np.linspace(0.0, 1.0, CURVE_SEGMENTS + 1)[:-1]
    return np.concatenate([(a + t * (b - a)) for a, b in zip(br[:-1], br[1:])] + [[hi]])


def _grid_quads(mesh, lo, hi, a: int, b: int) -> np.ndarray:
    """Quads (q, 4, n) tiling the face spanning axes a < b of the box (lo, hi) at fixed other coordinates."""
    ta, tb = _piece_params(mesh, lo[a], hi[a], a), _piece_params(mesh, lo[b], hi[b], b)
    out = []
    for i in range(len(ta) - 1):
        for j in range(len(tb) - 1):
            q = np.tile(np.asarray(lo, dtype=float), (4, 1))
            q[:, a] = [ta[i], ta[i + 1], ta[i + 1], ta[i]]
            q[:, b] = [tb[j], tb[j], tb[j + 1], tb[j + 1]]
            out.append(q)
    return np.array(out).reshape(-1, 4, len(lo))


def _add_drawing(mesh, out: dict, k: int) -> None:
    """Add ``segments`` (k = 1) or ``quads`` (k >= 2) for the pieces of ``out`` (reference corners)."""
    n = mesh.dim
    if k == 1:
        segs = []
        for p, c in zip(out["pieces"], out["piece_cell"]):
            a = (int(out["axes"][c]) & -int(out["axes"][c])).bit_length() - 1
            t = _piece_params(mesh, p[0][a], p[1][a], a)
            pts = np.tile(p[0], (len(t), 1))
            pts[:, a] = t
            segs.append(np.stack([pts[:-1], pts[1:]], axis=1))
        width = max((len(s) for s in segs), default=1)
        # Pad with degenerate copies of the last segment so all pieces have the same count.
        arr = np.array([np.concatenate([s, np.repeat(s[-1:], width - len(s), axis=0)]) for s in segs])
        out["segments"] = mesh.map(arr.reshape(-1, width, 2, n)) if mesh.mapped else arr.reshape(-1, width, 2, n)
    elif k >= 2:
        quads = []
        for p, c in zip(out["pieces"], out["piece_cell"]):
            span = [a for a in range(n) if out["axes"][c] >> a & 1]
            lo, hi = p[0], p[-1]
            if k == 2:
                faces = [_grid_quads(mesh, lo, hi, span[0], span[1])]
            else:
                faces = []
                for fixed in range(3):
                    a, b = [x for x in range(3) if x != fixed]
                    for side in (lo, hi):
                        base = np.array(lo, dtype=float)
                        base[fixed] = side[fixed]
                        top = np.array(hi, dtype=float)
                        top[fixed] = side[fixed]
                        faces.append(_grid_quads(mesh, base, top, a, b))
            quads.append(np.concatenate(faces))
        width = max((len(q) for q in quads), default=1)
        arr = np.array([np.concatenate([q, np.repeat(q[-1:], width - len(q), axis=0)]) for q in quads])
        arr = arr.reshape(-1, width, 4, n)
        out["quads"] = mesh.map(arr) if mesh.mapped else arr


def _map_quadrature(mesh, out: dict, k: int) -> None:
    """Map quadrature points to a mapped mesh: weights times the volume element, tangents and normals turned."""
    from declib.post import curvilinear as _curv

    n = mesh.dim
    xi = out["points"]
    J = mesh.jacobian(xi)
    axes = out["axes"][out["point_cell"]]
    vol = np.ones(len(xi))
    for A in np.unique(axes):
        sel = axes == A
        vol[sel] = _curv.volume_element(J[sel], int(A))
    out["weights"] = out["weights"] * vol
    if "tangents" in out:
        t = np.einsum("pij,pj->pi", J, out["tangents"])
        out["tangents"] = t / np.linalg.norm(t, axis=1, keepdims=True)
    if "normals" in out:
        nu = np.einsum("pji,pj->pi", np.linalg.inv(J), out["normals"])
        out["normals"] = nu / np.linalg.norm(nu, axis=1, keepdims=True)
    out["points"] = mesh.map(xi)
