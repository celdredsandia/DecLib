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
    """Coordinates along ``axis`` of the centres of the primal cells of stratum ``mask``."""
    h = mesh.spacing[axis]
    n = extent(mesh, mask)[axis]
    i = np.arange(n, dtype=float)
    if mask >> axis & 1:
        i += 0.5
    return mesh.origin[axis] + h * i


def coordinates(mesh, mask: int) -> tuple[np.ndarray, ...]:
    """Centres of the primal cells of stratum ``mask``, as ``meshgrid(indexing="ij")`` arrays.

    This is also where the dual cell stored on that stratum crosses it (a
    dual vertex at an element centre, a dual edge through a face centre...),
    so it is the point that represents a value of either complex.
    """
    return tuple(np.meshgrid(*(axis_coordinates(mesh, mask, a) for a in range(mesh.dim)), indexing="ij"))


def axis_lengths(mesh, mask: int, axis: int, complex: str) -> np.ndarray:
    """Length along ``axis`` of each cell stored on stratum ``mask`` (1 where the cell does not extend along it).

    Primal cells extend along the axes of ``mask``, dual cells along the
    others; a dual cell crossing a boundary plane of a non-periodic axis is a
    half cell along that axis.
    """
    h = mesh.spacing[axis]
    n = extent(mesh, mask)[axis]
    spans = bool(mask >> axis & 1)
    if complex == "primal":
        return np.full(n, h if spans else 1.0)
    if complex != "dual":
        raise ValueError(f"complex must be 'primal' or 'dual', got {complex!r}")
    if spans:
        return np.ones(n)
    out = np.full(n, h)
    if not mesh.periodic[axis]:
        out[0] = out[-1] = 0.5 * h
    return out


def measures(mesh, mask: int, complex: str) -> np.ndarray:
    """Measure of each cell stored on stratum ``mask``: primal cells, or the dual cells crossing them."""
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
