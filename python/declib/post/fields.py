"""From cochains to plottable fields: densities, vector proxies, norms and comparisons."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from math import comb

import numpy as np

from declib.post import cells as _cells
from declib.post.hdf5 import FormData, MeshData

KINDS = ("one_form", "n_minus_one_form", "components")


def _require_trimmed(data: FormData, what: str) -> None:
    if not data.trimmed:
        raise ValueError(f"{what} needs data loaded with trim_periodic=True")


def density(data: FormData) -> FormData:
    """Divide each value by the measure of its cell (primal, or the dual cell crossing it).

    For a :math:`k`-cochain this gives the average of the form over each
    cell: line integrals become mean tangential components, fluxes mean
    normal components, cell integrals cell averages. Dual cells crossing a
    boundary plane are half cells, so their values are divided by half a cell.
    0-forms on the primal complex are unchanged.
    """
    _require_trimmed(data, "density")
    vals = {s: v / data.measures(s)[None, ..., None] for s, v in data.values.items()}
    return data.with_values(vals)


def _default_kind(n: int, k: int) -> str:
    if n == 2 and k == 1:
        raise TypeError("a degree-1 form in 2D is read either as a 1-form (kind='one_form': u with "
                        "u.t integrated along edges) or as an (n-1)-form (kind='n_minus_one_form': flux F "
                        "with F.nu integrated across edges); say which")
    if k == 1:
        return "one_form"
    if k == n - 1:
        return "n_minus_one_form"
    return "components"


def _average_to_cells(d: np.ndarray, axis: int, spans: bool, periodic: bool, dual: bool = False) -> np.ndarray:
    if spans:
        return d
    if periodic:
        return 0.5 * (d + np.roll(d, -1, axis=axis))
    lo = np.take(d, np.arange(d.shape[axis] - 1), axis=axis)
    hi = np.take(d, np.arange(1, d.shape[axis]), axis=axis)
    out = 0.5 * (lo + hi)
    if dual:
        # A dual half cell at the boundary has its centre a quarter cell from
        # it: weight it 2/3 against 1/3, which keeps the average exact for
        # affine fields.
        m = out.shape[axis]
        idx = [slice(None)] * out.ndim
        idx[axis] = 0
        out[tuple(idx)] = (2.0 * np.take(d, 0, axis=axis) + np.take(d, 1, axis=axis)) / 3.0
        idx[axis] = m - 1
        out[tuple(idx)] = (np.take(d, m - 1, axis=axis) + 2.0 * np.take(d, m, axis=axis)) / 3.0
    return out


def _average_to_vertices(d: np.ndarray, axis: int, spans: bool, periodic: bool, dual: bool = False) -> np.ndarray:
    if not spans:
        return d
    if periodic:
        return 0.5 * (np.roll(d, 1, axis=axis) + d)
    n = d.shape[axis]
    first = np.take(d, [0], axis=axis)
    last = np.take(d, [n - 1], axis=axis)
    mid = 0.5 * (np.take(d, np.arange(n - 1), axis=axis) + np.take(d, np.arange(1, n), axis=axis))
    return np.concatenate([first, mid, last], axis=axis)


def _interp(d: np.ndarray, axis: int, src: np.ndarray, x: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Linear interpolation along ``axis`` to the points ``x`` between the sources ``pairs[:, 0]`` and
    ``pairs[:, 1]`` at the positions ``src`` (one source where the two indices agree)."""
    i0, i1 = pairs[:, 0], pairs[:, 1]
    span = src[i1] - src[i0]
    w = np.where(i0 == i1, 0.0, (x - src[i0]) / np.where(span == 0, 1.0, span))
    shape = [1] * d.ndim
    shape[axis] = len(x)
    w = w.reshape(shape)
    return (1 - w) * np.take(d, i0, axis=axis) + w * np.take(d, i1, axis=axis)


def _source_positions(mesh, a: int, count: int, extends: bool, dual: bool) -> np.ndarray:
    """Positions along axis ``a`` of the sources 0 .. count-1: the midpoints of the cells' parts inside the
    domain, or their points where they do not extend along ``a``."""
    i = np.arange(count)
    if not dual:
        return 0.5 * (mesh.vertex(a, i) + mesh.vertex(a, i + 1)) if extends else mesh.vertex(a, i)
    if not extends:
        return mesh.centre(a, i)
    lo = np.maximum(mesh.centre(a, i - 1), mesh.origin[a])
    hi = np.minimum(mesh.centre(a, i), mesh.origin[a] + mesh.lengths[a])
    return 0.5 * (lo + hi)


def _positional(d: np.ndarray, axis: int, mesh, a: int, spans: bool, dual: bool, cells: bool) -> np.ndarray:
    """The averages of :func:`_average_to_cells` and :func:`_average_to_vertices` along a non-periodic axis with
    an irregular layout (uniform dual cells or a shifted layout), from the positions (as ProxyReconstruction in
    C++)."""
    N = mesh.cells[a]
    extends = spans != dual  # primal cells extend along the axes they are stored on, dual ones along the others
    count = d.shape[axis]
    src = _source_positions(mesh, a, count, extends, dual)
    if cells:
        e = np.arange(N)
        x = mesh.centre(a, e)
        if spans:
            # Collocated, except where the dual vertex is off the midpoint of its cell next to a wall:
            # interpolate towards it, or extrapolate from the other neighbour at a wall.
            other = np.where(x > src[e], e + 1, e - 1)
            other = np.where(other < 0, e + 1, np.where(other > N - 1, e - 1, other))
            other = np.where(np.abs(src[e] - x) > 1e-12 * mesh.spacing[a], other, e)
            pairs = np.stack([e, other], axis=1)
        else:
            pairs = np.stack([e, e + 1], axis=1)
        return _interp(d, axis, src, x, pairs)
    if not spans:
        return d
    e = np.arange(N + 1)
    pairs = np.stack([np.maximum(e - 1, 0), np.minimum(e, N - 1)], axis=1)
    return _interp(d, axis, src, mesh.vertex(a, e), pairs)


def _target_jacobians(mesh: MeshData, location: str) -> np.ndarray:
    """Jacobians at the proxy targets of a mapped mesh, shape (*extent, n, n), as ProxyReconstruction in C++.

    At element centres the Jacobian at the reference centre; at a vertex the
    mean of the Jacobians of the elements around it inside the domain.
    """
    n = mesh.dim
    if location == "cells":
        grids = np.meshgrid(*(mesh.centre(a, np.arange(mesh.cells[a])) for a in range(n)), indexing="ij")
        return mesh.jacobian(np.stack(grids, axis=-1))
    shape = _cells.extent(mesh, 0)
    idx = np.meshgrid(*(np.arange(c) for c in shape), indexing="ij")
    total = np.zeros(shape + (n, n))
    count = np.zeros(shape)
    for corner in range(1 << n):
        inside = np.ones(shape, dtype=bool)
        xi = np.zeros(shape + (n,))
        for a in range(n):
            up = corner >> a & 1
            e = idx[a] if up else idx[a] - 1
            if not mesh.periodic[a]:
                inside &= (e >= 0) & (e < mesh.cells[a])
            xi[..., a] = mesh.vertex(a, idx[a]) + (1 if up else -1) * 1e-9 * mesh.spacing[a]
        J = mesh.jacobian(xi)
        total += np.where(inside[..., None, None], J, 0.0)
        count += inside
    return total / count[..., None, None]


def _apply_piola(out: np.ndarray, mesh: MeshData, location: str, k: int, kind: str, m: int, r: int) -> np.ndarray:
    """Turn reference proxies (components ``b * r + c``) into physical ones with the Piola matrices."""
    from declib.post import curvilinear as _curv

    P = _curv.piola(_target_jacobians(mesh, location), k, kind)  # (*extent, m, m)
    shp = out.shape
    ref = out.reshape(shp[:-1] + (m, r))
    phys = np.einsum("...ij,s...jc->s...ic", P, ref)
    return phys.reshape(shp)


def proxy(data: FormData, kind: str | None = None, location: str = "cells") -> FormData:
    """Point values of a cochain at the element centres or the vertices.

    A NumPy version of :cpp:class:`declib::ProxyReconstruction` with the same
    result: the value of each cell divided by its measure (:func:`density`) is
    averaged over the two neighbouring cells along each axis the cell does not
    reach the target point along (one-sided at a non-periodic boundary, where
    a dual half cell is weighted 2/3 against 1/3 for its neighbour). Along a
    non-periodic axis with uniform dual cells or a shifted layout the values are interpolated
    linearly between the midpoints of the cells' parts inside the domain,
    from their positions. Cell values are exact for affine fields and second
    order; vertex values are first order in the layer next to a non-periodic
    boundary.

    On a mapped mesh the proxy of the pulled-back cochain is built on the
    reference grid and then mapped with the Piola map of its kind at the
    target (:func:`declib.post.curvilinear.piola`), with the Jacobian at the
    reference centre, or averaged over the elements around a vertex.

    Parameters
    ----------
    data : ~declib.post.hdf5.FormData
        A form of any degree.
    kind : {"one_form", "n_minus_one_form", "components"}, optional
        How to read the cochain, as :class:`declib.forms.FieldKind`: the vector
        :math:`u` of :math:`u^\\flat` (degree 1), the flux vector :math:`F` of
        :math:`i_F \\mathrm{vol}` (degree :math:`n-1`), or the
        :math:`\\binom{n}{k}` coefficients in the basis :math:`dx^I`. Defaults
        to ``"one_form"`` for degree 1, ``"n_minus_one_form"`` for degree
        :math:`n-1` and ``"components"`` otherwise; it must be given for
        degree 1 in 2D, which has both readings.
    location : {"cells", "vertices"}, default "cells"
        Element centres (the dual vertices) or primal vertices.

    Returns
    -------
    ~declib.post.hdf5.FormData
        A 0-form on the dual (cells) or primal (vertices) complex with
        :math:`m r` components, component ``b * r + c`` for basis element or
        vector component ``b`` and fiber component ``c``.
    """
    _require_trimmed(data, "proxy")
    n, k, r = data.dim, data.degree, data.bundle_rank
    kind = _default_kind(n, k) if kind is None else kind
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if kind == "one_form" and k != 1:
        raise TypeError(f"kind='one_form' needs a 1-form, got a {k}-form")
    if kind == "n_minus_one_form" and k != n - 1:
        raise TypeError(f"kind='n_minus_one_form' needs an {n - 1}-form, got a {k}-form")
    if kind == "components" and n == 2 and k == 1:
        _default_kind(n, k)
    if location not in ("cells", "vertices"):
        raise ValueError(f"location must be 'cells' or 'vertices', got {location!r}")
    m = n if kind != "components" else comb(n, k)
    phys = data.mesh
    if phys.mapped:  # work on the reference grid, then map the reference proxy (Piola)
        data = data.with_values(data.values, mesh=phys.reference())
    mesh = data.mesh
    target_mask = (1 << n) - 1 if location == "cells" else 0
    shape = _cells.extent(mesh, target_mask)
    out = np.zeros((data.num_steps,) + shape + (m * r,))
    dens = density(data)
    for sname, d in dens.values.items():
        T = _cells.stratum_mask(sname, n)
        A = _cells.cell_axes(T, n, data.complex)
        if kind == "n_minus_one_form":
            comp = (_cells.complement(A, n) & -_cells.complement(A, n)).bit_length() - 1
            sign = -1.0 if comp % 2 else 1.0
        else:
            comp, sign = _cells.basis_index(A, n), 1.0
        for a in range(n):
            if mesh.irregular(a):
                d = _positional(d, a + 1, mesh, a, bool(T >> a & 1), data.complex == "dual", location == "cells")
                continue
            avg = _average_to_cells if location == "cells" else _average_to_vertices
            d = avg(d, a + 1, bool(T >> a & 1), mesh.periodic[a], data.complex == "dual")
        out[..., comp * r:(comp + 1) * r] += sign * d
    if phys.mapped:
        out = _apply_piola(out, phys, location, k, kind, m, r)
    complex_ = "dual" if location == "cells" else "primal"
    orientation = "straight" if mesh.host("straight") == complex_ else "twisted"
    return data.with_values({_cells.stratum_name(target_mask, n): out}, name=f"{data.name}_{location}",
                            mesh=phys, degree=0, orientation=orientation, complex=complex_, bundle_rank=m * r,
                            bundle_kind="trivial" if m * r > 1 else "scalar", boundary=None)


def vector_field(data: FormData, kind: str | None = None, location: str = "cells") -> FormData:
    """A vector field from a 1-form, an :math:`(n-1)`-form, or a saved vector proxy.

    A 0-form whose fiber rank is :math:`n` (or a multiple of it) is taken as
    the vector field itself, at the points it is stored at; any other form
    goes through :func:`proxy`.
    """
    if data.degree == 0 and data.bundle_rank % data.dim == 0:
        return data
    if data.degree == 0 or data.degree == data.dim or (data.degree not in (1, data.dim - 1)):
        raise TypeError(f"{data.name!r} is a {data.degree}-form; vector plots take 1-forms, (n-1)-forms "
                        f"or vector proxies")
    return proxy(data, kind, location)


def magnitude(data: FormData, fiber_component: int = 0) -> FormData:
    """Euclidean norm of a vector field (see :func:`vector_field`), for fiber component ``fiber_component``."""
    n = data.dim
    r = data.bundle_rank // n
    vals = {s: np.linalg.norm(v[..., fiber_component::r][..., :n], axis=-1, keepdims=True)
            for s, v in data.values.items()}
    return data.with_values(vals, name=f"|{data.name}|", bundle_rank=1, bundle_kind="scalar")


def vector_components(data: FormData, step: int = -1, fiber_component: int = 0) -> tuple[np.ndarray, ...]:
    """The :math:`n` component arrays of a vector field at one step."""
    (v,) = data.values.values()
    r = data.bundle_rank // data.dim
    return tuple(v[step, ..., b * r + fiber_component] for b in range(data.dim))


def _hodge_weights(data: FormData, stratum: str) -> np.ndarray:
    mask = data.stratum_mask(stratum)
    other = "dual" if data.complex == "primal" else "primal"
    return _cells.measures(data.mesh, mask, other) / _cells.measures(data.mesh, mask, data.complex)


def norms(data: FormData, kind: str = "l2") -> np.ndarray:
    """One norm per step and fiber component, shape (steps, components).

    - ``"l2"``: the discrete :math:`L^2` norm of the diagonal Hodge star,
      :math:`\\big(\\sum_\\sigma \\omega_\\sigma^2 |\\star\\sigma| / |\\sigma|\\big)^{1/2}`,
      which approximates :math:`\\|\\omega\\|_{L^2}`;
    - ``"l1"``: the discrete :math:`L^1` norm,
      :math:`\\sum_\\sigma |\\omega_\\sigma|\\, |\\star\\sigma|` (each density
      :math:`|\\omega_\\sigma|/|\\sigma|` weighted by the volume
      :math:`|\\sigma|\\,|\\star\\sigma|` of the cell and its dual), which
      approximates :math:`\\|\\omega\\|_{L^1}`;
    - ``"max"``: the largest absolute :func:`density`;
    - ``"integral"``: :math:`\\int_M \\omega` for an :math:`n`-form (the sum of
      its values) or :math:`\\int_M f\\,\\mathrm{vol}` for a 0-form
      (:math:`\\sum_\\sigma f_\\sigma |\\star\\sigma|`).
    """
    _require_trimmed(data, "norms")
    S, C = data.num_steps, data.bundle_rank
    if kind == "l2":
        tot = np.zeros((S, C))
        for s, v in data.values.items():
            w = _hodge_weights(data, s)[None, ..., None]
            tot += (v * v * w).reshape(S, -1, C).sum(axis=1)
        return np.sqrt(tot)
    if kind == "l1":
        tot = np.zeros((S, C))
        for s, v in data.values.items():
            mask = data.stratum_mask(s)
            other = "dual" if data.complex == "primal" else "primal"
            w = _cells.measures(data.mesh, mask, other)[None, ..., None]
            tot += (np.abs(v) * w).reshape(S, -1, C).sum(axis=1)
        return tot
    if kind == "max":
        dens = density(data)
        return np.max([np.abs(v).reshape(S, -1, C).max(axis=1) for v in dens.values.values()], axis=0)
    if kind == "integral":
        (s, v), = data.values.items()
        if data.degree == data.dim:
            return v.reshape(S, -1, C).sum(axis=1)
        if data.degree == 0:
            w = _hodge_weights(data, s)[None, ..., None]
            return (v * w).reshape(S, -1, C).sum(axis=1)
        raise TypeError(f"'integral' needs a 0-form or an n-form, got a {data.degree}-form")
    raise ValueError(f"kind must be 'l2', 'l1', 'max' or 'integral', got {kind!r}")


def _same_type(a: FormData, b: FormData) -> None:
    if (a.degree, a.complex, a.bundle_rank) != (b.degree, b.complex, b.bundle_rank):
        raise TypeError(f"{a.name!r} and {b.name!r} have different types")


def difference(a: FormData, b: FormData) -> FormData:
    """``a - b`` for two forms of the same type on the same mesh, with the same number of steps (or one)."""
    _same_type(a, b)
    if a.mesh.cells != b.mesh.cells or a.mesh.lengths != b.mesh.lengths or a.mesh.periodic != b.mesh.periodic:
        raise ValueError("difference needs the same mesh; restrict the finer form first (restrict)")
    if a.trimmed != b.trimmed:
        raise ValueError("difference needs both forms trimmed, or both untrimmed")
    return a.with_values({s: a.values[s] - b.values[s] for s in a.values}, name=f"{a.name}-{b.name}")


def restrict(fine: FormData, coarse: MeshData) -> FormData:
    """Restrict a primal-hosted cochain to a coarser mesh whose cells are unions of fine cells.

    A coarse cell's value is the sum of the values of the fine cells it is
    made of, which is exact for cochains (integrals are additive). The
    number of fine cells per coarse cell must be an integer on every axis.
    Dual cells do not nest, so dual-hosted forms are refused.
    """
    _require_trimmed(fine, "restrict")
    if fine.complex != "primal":
        raise ValueError("restrict needs a form hosted on the primal complex (dual cells do not nest)")
    fm = fine.mesh
    if coarse.dim != fm.dim or coarse.periodic != fm.periodic or not np.allclose(coarse.lengths, fm.lengths):
        raise ValueError("the coarse mesh must cover the same domain with the same boundaries")
    ratios = []
    for Nf, Nc in zip(fm.cells, coarse.cells):
        if Nf % Nc:
            raise ValueError(f"{Nf} fine cells do not split into {Nc} coarse cells")
        ratios.append(Nf // Nc)
    vals = {}
    for s, v in fine.values.items():
        mask = fine.stratum_mask(s)
        for a, q in enumerate(ratios):
            ax = a + 1
            if mask >> a & 1:
                shp = v.shape[:ax] + (coarse.cells[a], q) + v.shape[ax + 1:]
                v = v.reshape(shp).sum(axis=ax + 1)
            else:
                v = np.take(v, np.arange(0, v.shape[ax], q), axis=ax)
        vals[s] = v
    return fine.with_values(vals, mesh=coarse)


def time_series(data: FormData | Iterable[FormData], reducer: Callable[[FormData], np.ndarray] | str = "l2"):
    """Apply ``reducer`` to every step: a FormData with several steps, or an iterable such as :func:`~declib.post.hdf5.open_series`.

    ``reducer`` is a function of a one-step FormData, or the name of a
    :func:`norms` kind. Returns ``(times, values)`` with one row of values per
    step (times are step indices for a form saved without a time).
    """
    if isinstance(reducer, str):
        kind = reducer
        reducer = lambda d: norms(d, kind)[0]  # noqa: E731
    if isinstance(data, FormData):
        frames = (data.select(s) for s in range(data.num_steps))
        t = data.times if data.times is not None else data.steps.astype(float)
    else:
        frames, t = data, None
    rows, ts = [], []
    for f in frames:
        rows.append(np.asarray(reducer(f)))
        ts.append(f.times[0] if f.times is not None else float(f.steps[0]))
    return (np.asarray(t if t is not None else ts), np.asarray(rows))
