"""Orientation conventions of structured complexes, a NumPy-free port of ``declib/stag/orientation.hpp``.

- A primal :math:`k`-cell spanning the sorted axes :math:`A` carries the
  inner orientation :math:`dx^{a_1} \\wedge \\dots \\wedge dx^{a_k}`; edges
  point along the positive axis.
- A dual cell crossing the primal cell with axes :math:`A` spans the
  complementary axes :math:`A^c` and is oriented by them in the same way.
- Twisted forms are identified with straight forms on :math:`\\mathbb{R}^n`,
  so a cell's outer orientation is the transverse orientation :math:`T` with
  :math:`T \\wedge dx^A = dx^1 \\wedge \\dots \\wedge dx^n`.
"""

from __future__ import annotations


def complement_sign(mask: int, n: int) -> int:
    """Sign :math:`s` in :math:`dx^A \\wedge dx^{A^c} = s\\, dx^1 \\wedge \\dots \\wedge dx^n` (``complement_sign``)."""
    inversions = 0
    for i in range(n):
        if mask >> i & 1:
            below = (1 << i) - 1
            inversions += bin(~mask & below & ((1 << n) - 1)).count("1")
    return 1 if inversions % 2 == 0 else -1


def axis_position(mask: int, b: int) -> int:
    """Position of axis ``b`` among the sorted axes of ``mask``."""
    return bin(mask & ((1 << b) - 1)).count("1")


def boundary_sign(mask: int, b: int) -> int:
    """:math:`(-1)^m` for the position :math:`m` of axis ``b`` in ``mask``."""
    return 1 if axis_position(mask, b) % 2 == 0 else -1


def outer_sign(mask: int, n: int) -> int:
    """Sign :math:`s` of the outer orientation :math:`T = s\\, dx^{A^c}` of a cell with inner orientation :math:`dx^A`.

    :math:`T \\wedge dx^A = dx^1 \\wedge \\dots \\wedge dx^n` gives
    :math:`s = (-1)^{k(n-k)} \\cdot` ``complement_sign(A, n)``.
    """
    k = bin(mask).count("1")
    return (-1) ** (k * (n - k)) * complement_sign(mask, n)


def tangent(mask: int, n: int) -> tuple[float, ...]:
    """Unit tangent of an edge spanning the single axis in ``mask``, along its inner orientation."""
    if bin(mask).count("1") != 1:
        raise ValueError("tangent needs an edge (one axis)")
    return tuple(1.0 if mask >> a & 1 else 0.0 for a in range(n))


def normal(mask: int, n: int) -> tuple[float, ...]:
    """Unit normal of an :math:`(n-1)`-cell spanning ``mask``, along its outer orientation.

    It is :math:`(-1)^c e_c` for the missing axis :math:`c`; this is the
    normal of :class:`declib.forms.FieldKind` ``N_MINUS_ONE_FORM`` (fluxes).
    """
    if bin(mask).count("1") != n - 1:
        raise ValueError("normal needs an (n-1)-cell")
    s = outer_sign(mask, n)
    return tuple(float(s) if not mask >> a & 1 else 0.0 for a in range(n))
