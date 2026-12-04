"""Helpers shared by the plot modules: picking values, cell edges along an axis, periodic closure."""

from __future__ import annotations

import numpy as np

from declib.post import cells as _cells
from declib.post.fields import density as _density
from declib.post.hdf5 import FormData


def require(data: FormData, dim: int, degrees: tuple[int, ...], what: str, hint: str) -> None:
    """TypeError unless ``data`` is a form of one of ``degrees`` on a ``dim``-dimensional mesh."""
    if not isinstance(data, FormData):
        raise TypeError(f"{what} takes a FormData (from declib.post.load_form), got {type(data).__name__}")
    if data.dim != dim:
        raise TypeError(f"{what} plots {dim}D forms; {data.name!r} is on a {data.dim}D mesh. {hint}")
    if data.degree not in degrees:
        raise TypeError(f"{what} plots {', '.join(map(str, degrees))}-forms; {data.name!r} is a "
                        f"{data.degree}-form. {hint}")
    if not data.trimmed:
        raise ValueError(f"{what} needs data loaded with trim_periodic=True")


def scalar_values(data: FormData, step: int, component: int | None, density: bool) -> tuple[str, np.ndarray]:
    """The single stratum of a scalar form and its values at ``step`` (density of k-forms when asked)."""
    if len(data.values) != 1:
        raise TypeError(f"{data.name!r} has several strata {sorted(data.values)}; it is not a scalar field")
    d = _density(data) if density and data.degree > 0 else data
    (stratum, v), = d.values.items()
    if v.shape[-1] > 1 and component is None:
        raise ValueError(f"{data.name!r} has {v.shape[-1]} components; pass component=")
    return stratum, v[step, ..., 0 if component is None else component]


def flat_edges(mesh, axis: int, on: str) -> np.ndarray:
    """Cell boundaries along ``axis`` for values on primal cells (``on="primal"``) or on dual cells (``on="dual"``).

    Primal cells: the N+1 vertex planes. Dual cells: x_0, the N element
    centres and x_N (half cells at both ends; on a periodic axis the cell
    around plane 0 shows up as the two end halves, see :func:`wrap_dual`).
    """
    if on == "primal":
        return mesh.vertex_coordinates(axis)
    o, L = mesh.origin[axis], mesh.lengths[axis]
    return np.concatenate([[o], mesh.center_coordinates(axis), [o + L]])


def wrap_dual(v: np.ndarray, mesh, axes) -> np.ndarray:
    """Values on dual cells along periodic ``axes``: repeat plane 0 at the end (the half cell at x_N)."""
    for a in axes:
        if mesh.periodic[a]:
            v = np.concatenate([v, np.take(v, [0], axis=a)], axis=a)
    return v


def close_periodic(v: np.ndarray, x: list[np.ndarray], mesh, mask: int):
    """Point values and their coordinates with plane 0 repeated at x_N on periodic axes ``mask`` does not span."""
    x = [np.asarray(c) for c in x]
    for a in range(mesh.dim):
        if mesh.periodic[a] and not (mask >> a & 1):
            v = np.concatenate([v, np.take(v, [0], axis=a)], axis=a)
            x = [np.concatenate([c, np.take(c, [0], axis=a) + (mesh.lengths[a] if b == a else 0.0)], axis=a)
                 for b, c in enumerate(x)]
    return v, x


def is_vertex(stratum: str) -> bool:
    return stratum == "vertex"


def stratum_mask(data: FormData, stratum: str) -> int:
    return _cells.stratum_mask(stratum, data.dim)


def default_stride(cells, per_axis: int = 32) -> int:
    """Stride giving about ``per_axis`` arrows along the longest axis."""
    return max(1, int(np.ceil(max(cells) / per_axis)))
