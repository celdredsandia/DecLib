#!/usr/bin/env python3
"""Generate the structured-grid diagrams of the user guide as SVG files.

Run from anywhere; the SVG files are written next to this script:

    python3 docs/user-guide/figures/make_figures.py

The orientation glyphs are computed from the same rules as
``include/declib/stag/orientation.hpp``: a cell spanning the sorted axes Q has
inner orientation +dx^Q, and its outer orientation is the transverse
orientation T with T ^ dx^Q = dx^1 ^ ... ^ dx^n.
"""

from __future__ import annotations

import math
from pathlib import Path

OUT = Path(__file__).resolve().parent

PRIMAL = "#1d4ed8"  # blue
PRIMAL_FILL = "#dbe7fd"
DUAL = "#c2410c"  # orange
DUAL_FILL = "#fde4d3"
GRID = "#9ca3af"
FAINT = "#d1d5db"
INK = "#111827"
MUTED = "#4b5563"
FONT = "Helvetica, Arial, sans-serif"

# --------------------------------------------------------------------------
# Orientation rules (mirror of declib/stag/orientation.hpp)


def complement_sign(axes: tuple[int, ...], n: int) -> int:
    """Sign s in dx^A ^ dx^(A^c) = s dx^1 ^ ... ^ dx^n."""
    comp = [b for b in range(n) if b not in axes]
    perm = list(axes) + comp
    inversions = sum(1 for i in range(n) for j in range(i + 1, n) if perm[i] > perm[j])
    return -1 if inversions % 2 else 1


def inner(axes: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
    return 1, tuple(sorted(axes))


def outer(axes: tuple[int, ...], n: int) -> tuple[int, tuple[int, ...]]:
    """Transverse orientation T of a cell with inner orientation dx^axes: T ^ dx^axes = vol."""
    comp = tuple(b for b in range(n) if b not in axes)
    return complement_sign(comp, n), comp


# --------------------------------------------------------------------------
# A small SVG writer


def fmt(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


class Svg:
    def __init__(self, width: float, height: float):
        self.w, self.h = width, height
        self.items: list[str] = []
        self.colors: set[str] = set()

    def marker(self, color: str) -> str:
        self.colors.add(color)
        return f"url(#arrow-{color.lstrip('#')})"

    def line(self, p, q, color=INK, width=1.0, dash=None, arrow=False, opacity=1.0):
        attrs = f'stroke="{color}" stroke-width="{fmt(width)}" stroke-linecap="round"'
        if dash:
            attrs += f' stroke-dasharray="{dash}"'
        if opacity != 1.0:
            attrs += f' stroke-opacity="{fmt(opacity)}"'
        if arrow:
            attrs += f' marker-end="{self.marker(color)}"'
        self.items.append(f'<line x1="{fmt(p[0])}" y1="{fmt(p[1])}" x2="{fmt(q[0])}" y2="{fmt(q[1])}" {attrs}/>')

    def polyline(self, pts, color=INK, width=1.0, arrow=False):
        d = " ".join(f"{fmt(x)},{fmt(y)}" for x, y in pts)
        attrs = f'fill="none" stroke="{color}" stroke-width="{fmt(width)}" stroke-linecap="round" stroke-linejoin="round"'
        if arrow:
            attrs += f' marker-end="{self.marker(color)}"'
        self.items.append(f'<polyline points="{d}" {attrs}/>')

    def polygon(self, pts, fill, stroke="none", width=1.0, opacity=1.0, dash=None):
        d = " ".join(f"{fmt(x)},{fmt(y)}" for x, y in pts)
        attrs = f'fill="{fill}" stroke="{stroke}" stroke-width="{fmt(width)}"'
        if opacity != 1.0:
            attrs += f' fill-opacity="{fmt(opacity)}"'
        if dash:
            attrs += f' stroke-dasharray="{dash}"'
        self.items.append(f'<polygon points="{d}" {attrs}/>')

    def circle(self, p, r, fill, stroke="none", width=1.0):
        self.items.append(
            f'<circle cx="{fmt(p[0])}" cy="{fmt(p[1])}" r="{fmt(r)}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{fmt(width)}"/>'
        )

    def text(self, p, s, size=13, color=INK, anchor="middle", weight="normal", italic=False):
        """Text with simple _{...} subscripts."""
        style = ' font-style="italic"' if italic else ""
        out, i, sub = [], 0, round(size * 0.3)
        while i < len(s):
            j = s.find("_{", i)
            if j < 0:
                out.append(escape(s[i:]))
                break
            out.append(escape(s[i:j]))
            k = s.index("}", j)
            out.append(
                f'<tspan dy="{sub}" font-size="{fmt(size * 0.72)}">{escape(s[j + 2 : k])}</tspan>'
                f'<tspan dy="{-sub}">​</tspan>'
            )
            i = k + 1
        self.items.append(
            f'<text x="{fmt(p[0])}" y="{fmt(p[1])}" font-family="{FONT}" font-size="{fmt(size)}" '
            f'fill="{color}" text-anchor="{anchor}" font-weight="{weight}"{style}>{"".join(out)}</text>'
        )

    def write(self, name: str) -> None:
        defs = "".join(
            f'<marker id="arrow-{c.lstrip("#")}" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="10" markerHeight="10" markerUnits="userSpaceOnUse" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
            for c in sorted(self.colors)
        )
        body = "\n".join(self.items)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{fmt(self.w)}" height="{fmt(self.h)}" '
            f'viewBox="0 0 {fmt(self.w)} {fmt(self.h)}">\n'
            f"<defs>{defs}</defs>\n"
            f'<rect x="0" y="0" width="{fmt(self.w)}" height="{fmt(self.h)}" rx="8" fill="#ffffff"/>\n'
            f"{body}\n</svg>\n"
        )
        (OUT / name).write_text(svg)


def escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# --------------------------------------------------------------------------
# Projections from world coordinates to the page


class Proj:
    """Affine map from world coordinates (1-3 components) to page coordinates."""

    def __init__(self, origin, scale, axes):
        self.o = origin
        self.s = scale
        self.ax = axes  # page vector of each unit world axis

    def __call__(self, *x):
        u, v = self.o
        for a, xa in enumerate(x):
            u += self.s * xa * self.ax[a][0]
            v += self.s * xa * self.ax[a][1]
        return (u, v)

    def e(self, a):
        return (self.s * self.ax[a][0], self.s * self.ax[a][1])


def proj1(origin, scale):
    return Proj(origin, scale, [(1, 0)])


def proj2(origin, scale):
    return Proj(origin, scale, [(1, 0), (0, -1)])


def proj3(origin, scale):
    # Cabinet projection: x right, y up, z toward the viewer (drawn down-left).
    return Proj(origin, scale, [(1, 0), (0, -1), (-0.42, 0.30)])


def add(p, v, t=1.0):
    return (p[0] + t * v[0], p[1] + t * v[1])


# --------------------------------------------------------------------------
# Orientation glyphs


def sign_badge(svg, p, sign, color, r=8):
    svg.circle(p, r, "#ffffff", color, 1.4)
    t = 3.6
    svg.line((p[0] - t, p[1]), (p[0] + t, p[1]), color, 1.6)
    if sign > 0:
        svg.line((p[0], p[1] - t), (p[0], p[1] + t), color, 1.6)


def arc_arrow(svg, P, c, a, b, sign, r, color, width=1.6, span=290):
    """Circular arrow at world point c in the plane of axes a, b, turning from a toward b if sign > 0."""
    pc, ea, eb = P(*c), P.e(a), P.e(b)
    start = 35
    pts = []
    for i in range(41):
        t = math.radians(start + span * i / 40)
        if sign < 0:
            t = math.radians(start + span) - (t - math.radians(start))
        pts.append((pc[0] + r * (math.cos(t) * ea[0] + math.sin(t) * eb[0]),
                    pc[1] + r * (math.cos(t) * ea[1] + math.sin(t) * eb[1])))
    svg.polyline(pts, color, width, arrow=True)


def glyph(svg, P, c, orientation, color, r=0.16, offset=(0, 0)):
    """Draw an orientation (sign, axes) at world point c.

    Signs and triads can be moved by a page @p offset, with a dotted leader
    back to the cell.
    """
    sign, axes = orientation
    pc = P(*c)
    if len(axes) in (0, 3) and offset != (0, 0):
        q = add(pc, offset)
        svg.line(pc, add(pc, offset, 0.62 if len(axes) == 0 else 1.0), color, 1, dash="1.5 2.5")
        pc = q
    if len(axes) == 0:
        sign_badge(svg, pc, sign, color)
    elif len(axes) == 1:
        e = P.e(axes[0])
        svg.line(add(pc, e, -sign * r), add(pc, e, sign * r), color, 1.8, arrow=True)
    elif len(axes) == 2:
        arc_arrow(svg, P, c, axes[0], axes[1], sign, r, color)
    else:
        for i, a in enumerate(axes):
            s = -1 if (sign < 0 and i == 0) else 1
            svg.line(pc, add(pc, P.e(a), s * r * 1.6), color, 1.6, arrow=True)
            svg.text(add(add(pc, P.e(a), s * r * 2.05), (0, 4)), "xyz"[a], 10, color, italic=True)


def thick(svg, P, p, q, color, width=3.2, dash=None):
    svg.line(P(*p), P(*q), color, width, dash)


# --------------------------------------------------------------------------
# 1D


def layout_1d():
    svg = Svg(620, 230)
    P = proj1((150, 0), 150)
    rows = {"primal": 70, "dual": 165}
    svg.text((20, 26), "Element i of a 1D DMStag and the cells stored there", 14, INK, "start", "bold")
    for name, y in rows.items():
        Q = proj1((150, y), 150)
        color = PRIMAL if name == "primal" else DUAL
        svg.text((20, y + 4), name, 13, color, "start", "bold")
        if name == "primal":
            svg.line(Q(-0.6), Q(2.4), GRID, 1.2)
            for i in range(0, 3):
                svg.circle(Q(i), 3.5, GRID)
            thick(svg, Q, (0,), (1,), PRIMAL)
            svg.circle(Q(0), 5.5, PRIMAL)
            svg.text(add(Q(0), (0, -14)), "LEFT", 12, PRIMAL)
            svg.text(add(Q(0.5), (0, -12)), "ELEMENT", 12, PRIMAL)
            svg.text(add(Q(0), (0, 24)), "vertex x_{i}", 12, MUTED)
            svg.text(add(Q(0.5), (0, 24)), "edge [x_{i}, x_{i+1}]", 12, MUTED)
            svg.text(add(Q(1), (0, 24)), "x_{i+1}", 12, MUTED)
        else:
            svg.line(Q(-0.6), Q(2.4), FAINT, 1.0)
            svg.line(Q(-0.6), Q(2.4), DUAL, 1.0, dash="5 4", opacity=0.6)
            for i in range(-1, 3):
                svg.circle(Q(i + 0.5), 3.5, DUAL_FILL, DUAL, 1)
            thick(svg, Q, (-0.5,), (0.5,), DUAL)
            svg.circle(Q(0.5), 5.5, DUAL)
            svg.text(add(Q(0), (0, -12)), "LEFT", 12, DUAL)
            svg.text(add(Q(0.5), (12, -14)), "ELEMENT", 12, DUAL, "start")
            svg.text(add(Q(0), (0, 24)), "dual edge [x_{i-½}, x_{i+½}]", 12, MUTED)
            svg.text(add(Q(0.5), (52, 24)), "dual vertex x_{i+½}", 12, MUTED, "start")
    for x in (0, 0.5, 1):
        svg.line((P(x)[0], 92), (P(x)[0], 145), FAINT, 1, dash="2 3")
    svg.write("stag-layout-1d.svg")


def orientation_panels(n, title, draw_cells, size, file):
    """A 2x2 figure: rows primal / dual, columns inner / outer orientation."""
    pw, ph = size
    left, top = 104, 70
    W, H = left + 2 * pw + 20, top + 2 * ph + 16
    svg = Svg(W, H)
    svg.text((20, 26), title, 14, INK, "start", "bold")
    heads = ["inner orientation: straight forms", "outer orientation: twisted forms"]
    for c, h in enumerate(heads):
        svg.text((left + c * pw + pw / 2, top - 14), h, 13, INK)
    for r, (name, color) in enumerate([("primal", PRIMAL), ("dual", DUAL)]):
        y0 = top + r * ph
        svg.text((20, y0 + ph / 2 - 6), name, 13, color, "start", "bold")
        svg.text((20, y0 + ph / 2 + 10), "complex", 13, color, "start", "bold")
        for c, kind in enumerate(["inner", "outer"]):
            x0 = left + c * pw
            svg.polygon([(x0 + 4, y0 + 4), (x0 + pw - 4, y0 + 4), (x0 + pw - 4, y0 + ph - 4), (x0 + 4, y0 + ph - 4)],
                        "#f9fafb", "#e5e7eb", 1)
            draw_cells(svg, (x0, y0, pw, ph), name, kind)
    svg.write(file)


def orient_of(axes, n, kind):
    return inner(axes) if kind == "inner" else outer(axes, n)


def cells_1d(svg, box, complex_, kind):
    x0, y0, pw, ph = box
    P = proj1((x0 + pw * 0.27, y0 + ph * 0.5), pw * 0.5)
    if complex_ == "primal":
        svg.line(P(-0.45), P(1.45), GRID, 1.2)
        thick(svg, P, (0,), (1,), PRIMAL)
        svg.circle(P(0), 4.5, PRIMAL)
        svg.circle(P(1), 3.5, GRID)
        glyph(svg, P, (0,), orient_of((), 1, kind), PRIMAL, 0.13, (0, -22))
        glyph(svg, P, (0.5,), orient_of((0,), 1, kind), PRIMAL, 0.13, (0, -22))
        svg.text(add(P(0), (0, 26)), "vertex", 11, MUTED)
        svg.text(add(P(0.5), (0, 26)), "edge", 11, MUTED)
    else:
        svg.line(P(-0.45), P(1.45), FAINT, 1)
        for i in (0, 1):
            svg.line(add(P(i), (0, -5)), add(P(i), (0, 5)), GRID, 1.2)
        thick(svg, P, (-0.5,), (0.5,), DUAL)
        svg.circle(P(0.5), 4.5, DUAL)
        glyph(svg, P, (0,), orient_of((0,), 1, kind), DUAL, 0.13, (0, -22))
        glyph(svg, P, (0.5,), orient_of((), 1, kind), DUAL, 0.13, (0, -22))
        svg.text(add(P(0), (0, 26)), "dual edge", 11, MUTED)
        svg.text(add(P(0.5), (8, 26)), "dual vertex", 11, MUTED, "start")


# --------------------------------------------------------------------------
# 2D


def layout_2d():
    pw, ph = 330, 320
    svg = Svg(2 * pw + 20, ph + 60)
    svg.text((20, 26), "Element (i, j) of a 2D DMStag and the cells stored there", 14, INK, "start", "bold")
    for c, complex_ in enumerate(["primal", "dual"]):
        x0, y0 = 10 + c * pw, 44
        color = PRIMAL if complex_ == "primal" else DUAL
        svg.text((x0 + pw / 2, y0 + 12), f"{complex_} cells", 13, color, weight="bold")
        P = proj2((x0 + 110, y0 + ph - 95), 130)
        lo, hi = -0.62, 1.55
        for t in (0, 1):
            svg.line(P(lo, t), P(hi, t), GRID if complex_ == "primal" else FAINT, 1)
            svg.line(P(t, lo), P(t, hi), GRID if complex_ == "primal" else FAINT, 1)
        if complex_ == "primal":
            svg.polygon([P(0, 0), P(1, 0), P(1, 1), P(0, 1)], PRIMAL_FILL)
            thick(svg, P, (0, 0), (1, 0), PRIMAL)
            thick(svg, P, (0, 0), (0, 1), PRIMAL)
            svg.circle(P(0, 0), 5.5, PRIMAL)
            svg.text(add(P(0, 0), (-10, 20)), "DOWN_LEFT", 12, PRIMAL, "end", "bold")
            svg.text(add(P(0, 0), (-10, 34)), "vertex", 11, MUTED, "end")
            svg.text(add(P(0.5, 0), (0, 20)), "DOWN", 12, PRIMAL, weight="bold")
            svg.text(add(P(0.5, 0), (0, 34)), "x-edge", 11, MUTED)
            svg.text(add(P(0, 0.5), (-10, 0)), "LEFT", 12, PRIMAL, "end", "bold")
            svg.text(add(P(0, 0.5), (-10, 14)), "y-edge", 11, MUTED, "end")
            svg.text(P(0.5, 0.52), "ELEMENT", 12, PRIMAL, weight="bold")
            svg.text(add(P(0.5, 0.52), (0, 14)), "face", 11, MUTED)
        else:
            for t in (-0.5, 0.5, 1.5):
                svg.line(P(lo, t), P(hi, t), DUAL, 0.8, dash="5 4", opacity=0.5)
                svg.line(P(t, lo), P(t, hi), DUAL, 0.8, dash="5 4", opacity=0.5)
            svg.polygon([P(-0.5, -0.5), P(0.5, -0.5), P(0.5, 0.5), P(-0.5, 0.5)], DUAL_FILL, opacity=0.9)
            thick(svg, P, (0.5, -0.5), (0.5, 0.5), DUAL)
            thick(svg, P, (-0.5, 0.5), (0.5, 0.5), DUAL)
            svg.circle(P(0.5, 0.5), 5.5, DUAL)
            svg.circle(P(0, 0), 3, GRID)
            svg.text(add(P(0, -0.22), (0, 0)), "DOWN_LEFT", 12, DUAL, weight="bold")
            svg.text(add(P(0, -0.22), (0, 14)), "dual face", 11, MUTED)
            svg.text(add(P(0.5, -0.1), (8, 0)), "DOWN", 12, DUAL, "start", "bold")
            svg.text(add(P(0.5, -0.1), (8, 14)), "dual y-edge", 11, MUTED, "start")
            svg.text(add(P(0, 0.5), (0, -24)), "LEFT", 12, DUAL, weight="bold")
            svg.text(add(P(0, 0.5), (0, -10)), "dual x-edge", 11, MUTED)
            svg.text(add(P(0.5, 0.5), (10, -24)), "ELEMENT", 12, DUAL, "start", "bold")
            svg.text(add(P(0.5, 0.5), (10, -10)), "dual vertex", 11, MUTED, "start")
        svg.text(add(P(0, lo), (0, 16)), "x_{i}", 11, MUTED)
        svg.text(add(P(1, lo), (0, 16)), "x_{i+1}", 11, MUTED)
        svg.text(add(P(hi, 0), (6, 4)), "y_{j}", 11, MUTED, "start")
        svg.text(add(P(hi, 1), (6, 4)), "y_{j+1}", 11, MUTED, "start")
    svg.write("stag-layout-2d.svg")


def cells_2d(svg, box, complex_, kind):
    x0, y0, pw, ph = box
    P = proj2((x0 + pw * 0.3, y0 + ph * 0.7), pw * 0.42)
    for t in (0, 1):
        svg.line(P(-0.55, t), P(1.5, t), GRID if complex_ == "primal" else FAINT, 1)
        svg.line(P(t, -0.55), P(t, 1.5), GRID if complex_ == "primal" else FAINT, 1)
    if complex_ == "primal":
        svg.polygon([P(0, 0), P(1, 0), P(1, 1), P(0, 1)], PRIMAL_FILL)
        thick(svg, P, (0, 0), (1, 0), PRIMAL)
        thick(svg, P, (0, 0), (0, 1), PRIMAL)
        svg.circle(P(0, 0), 4.5, PRIMAL)
        cells = [((0, 0), ()), ((0.5, 0), (0,)), ((0, 0.5), (1,)), ((0.5, 0.5), (0, 1))]
        badge = {(): (-15, 15)}
        for c, axes in cells:
            glyph(svg, P, c, orient_of(axes, 2, kind), PRIMAL, 0.17, badge.get(axes, (0, 0)))
    else:
        for t in (-0.5, 0.5):
            svg.line(P(-0.55, t), P(1.5, t), DUAL, 0.8, dash="5 4", opacity=0.5)
            svg.line(P(t, -0.55), P(t, 1.5), DUAL, 0.8, dash="5 4", opacity=0.5)
        svg.polygon([P(-0.5, -0.5), P(0.5, -0.5), P(0.5, 0.5), P(-0.5, 0.5)], DUAL_FILL, opacity=0.9)
        thick(svg, P, (0.5, -0.5), (0.5, 0.5), DUAL)
        thick(svg, P, (-0.5, 0.5), (0.5, 0.5), DUAL)
        svg.circle(P(0.5, 0.5), 4.5, DUAL)
        # Dual cells by the primal cell they cross: they span the complementary axes.
        cells = [((0, 0), (0, 1)), ((0.5, 0), (1,)), ((0, 0.5), (0,)), ((0.5, 0.5), ())]
        badge = {(): (15, -15)}
        for c, axes in cells:
            glyph(svg, P, c, orient_of(axes, 2, kind), DUAL, 0.17, badge.get(axes, (0, 0)))


# --------------------------------------------------------------------------
# 3D

CUBE_EDGES = [((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0)), ((0, 0, 1), (1, 0, 1)), ((0, 1, 1), (1, 1, 1)),
              ((0, 0, 0), (0, 1, 0)), ((1, 0, 0), (1, 1, 0)), ((0, 0, 1), (0, 1, 1)), ((1, 0, 1), (1, 1, 1)),
              ((0, 0, 0), (0, 0, 1)), ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (0, 1, 1)), ((1, 1, 0), (1, 1, 1))]


def face_pts(axes, at=(0, 0, 0), lo=0.0, hi=1.0):
    a, b = axes
    pts = []
    for u, v in ((lo, lo), (hi, lo), (hi, hi), (lo, hi)):
        p = list(at)
        p[a] += u
        p[b] += v
        pts.append(tuple(p))
    return pts


def cube_frame(svg, P, color=GRID):
    for p, q in CUBE_EDGES:
        svg.line(P(*p), P(*q), color, 1)


def layout_3d():
    W, H = 660, 430
    svg = Svg(W, H)
    svg.text((20, 26), "Element (i, j, k) of a 3D DMStag and the primal cells stored there", 14, INK, "start", "bold")
    P = proj3((310, 300), 200)
    cube_frame(svg, P)
    colors = {(0, 1): "#bfd4fb", (0, 2): "#cddcfc", (1, 2): "#e1e9fd"}
    for axes, fill in colors.items():
        svg.polygon([P(*p) for p in face_pts(axes)], fill, PRIMAL, 0.8, opacity=0.75)
    for a in range(3):
        q = [0, 0, 0]
        q[a] = 1
        thick(svg, P, (0, 0, 0), tuple(q), PRIMAL)
    svg.circle(P(0, 0, 0), 5.5, PRIMAL)
    svg.circle(P(0.5, 0.5, 0.5), 4, PRIMAL)
    # (cell centre, label anchor on the page, DMStag location, cell, text anchor)
    labels = [
        ((0, 0.5, 0), (150, 112), "BACK_LEFT", "y-edge", "end"),
        ((0, 0.5, 0.5), (150, 200), "LEFT", "yz-face, x = x_{i}", "end"),
        ((0, 0, 0), (150, 282), "BACK_DOWN_LEFT", "vertex", "end"),
        ((0, 0, 0.5), (150, 360), "DOWN_LEFT", "z-edge", "end"),
        ((0.5, 0.5, 0), (545, 150), "BACK", "xy-face, z = z_{k}", "start"),
        ((0.5, 0.5, 0.5), (545, 226), "ELEMENT", "cell", "start"),
        ((0.5, 0, 0), (545, 330), "BACK_DOWN", "x-edge", "start"),
        ((0.5, 0, 0.5), (420, 400), "DOWN", "xz-face, y = y_{j}", "start"),
    ]
    for c, at, loc, what, anchor in labels:
        pc = P(*c)
        end = (at[0] + (6 if anchor == "end" else -6), at[1] - 4)
        svg.line(pc, end, MUTED, 0.8, dash="2 2")
        svg.circle(pc, 2.2, MUTED)
        svg.text(at, loc, 12, PRIMAL, anchor, "bold")
        svg.text(add(at, (0, 14)), what, 11, MUTED, anchor)
    o = (600, 395)
    K = proj3(o, 34)
    for a, name in enumerate("xyz"):
        q = [0, 0, 0]
        q[a] = 1
        svg.line(K(0, 0, 0), K(*q), INK, 1.4, arrow=True)
        svg.text(add(K(*[1.35 * v for v in q]), (0, 4)), name, 12, INK, italic=True)
    svg.write("stag-layout-3d.svg")


def cells_3d(svg, box, complex_, kind):
    x0, y0, pw, ph = box
    P = proj3((x0 + pw * 0.36, y0 + ph * 0.66), pw * 0.47)
    r = 0.13
    if complex_ == "primal":
        cube_frame(svg, P)
        for axes in ((0, 1), (0, 2), (1, 2)):
            svg.polygon([P(*p) for p in face_pts(axes)], PRIMAL_FILL, PRIMAL, 0.6, opacity=0.55)
        for a in range(3):
            q = [0, 0, 0]
            q[a] = 1
            thick(svg, P, (0, 0, 0), tuple(q), PRIMAL, 2.6)
        svg.circle(P(0, 0, 0), 4, PRIMAL)
        cells = [((0, 0, 0), ()), ((0.5, 0, 0), (0,)), ((0, 0.5, 0), (1,)), ((0, 0, 0.5), (2,)),
                 ((0.55, 0.55, 0), (0, 1)), ((0.55, 0, 0.55), (0, 2)), ((0, 0.55, 0.55), (1, 2)),
                 ((0.5, 0.5, 0.5), (0, 1, 2))]
        for c, axes in cells:
            col = PRIMAL
            o = orient_of(axes, 3, kind)
            if axes == ():
                off = (-66, -10) if len(o[1]) == 3 else (-14, 12)
            elif axes == (0, 1, 2):
                off = (84, -88) if len(o[1]) == 3 else (80, -84)
            else:
                off = (0, 0)
            glyph(svg, P, c, o, col, r, off)
        svg.text(add(P(1, 1, 1), (40, -12)), "element", 10, MUTED, "start")
        svg.text(add(P(0, 0, 0), (-66, 26) if kind == "outer" else (-14, 34)), "vertex", 10, MUTED)
    else:
        cube_frame(svg, P, FAINT)
        # Dual cells stored at element (i, j, k), by the primal cell they cross.
        svg.polygon([P(*p) for p in face_pts((1, 2), (0.5, -0.5, -0.5), 0, 1)], DUAL_FILL, DUAL, 0.6, opacity=0.6,
                    dash="3 3")
        thick(svg, P, (0.5, 0.5, -0.5), (0.5, 0.5, 0.5), DUAL, 2.6)
        svg.circle(P(0.5, 0.5, 0.5), 4, DUAL)
        cells = [
            ((0.5, 0.5, 0.5), (0, 1, 2), ()),            # dual vertex in the element
            ((0.5, 0.5, 0.0), (0, 1), (2,)),             # dual z-edge through the xy-face
            ((0.5, 0.0, 0.0), (0,), (1, 2)),             # dual yz-face across the x-edge
        ]
        for c, primal_axes, dual_axes in cells:
            o = orient_of(dual_axes, 3, kind)
            if dual_axes == ():
                off = (-50, -30) if len(o[1]) == 3 else (-18, -16)
            else:
                off = (0, 0)
            glyph(svg, P, c, o, DUAL, r, off)
        svg.text(add(P(0.5, 0.5, 0.5), (10, 14)), "dual vertex", 10, MUTED, "start")
        svg.text(add(P(0.5, 0.5, -0.5), (8, -4)), "dual z-edge", 10, MUTED, "start")
        svg.text(add(P(0.5, -0.5, 0.5), (0, 16)), "dual yz-face", 10, MUTED)


# --------------------------------------------------------------------------
# Extended dual complex at a boundary


def square(svg, p, color, r=5):
    svg.polygon([(p[0] - r, p[1] - r), (p[0] + r, p[1] - r), (p[0] + r, p[1] + r), (p[0] - r, p[1] + r)],
                "#ffffff", color, 1.8)


def dual_boundary():
    W, H = 660, 470
    svg = Svg(W, H)
    svg.text((20, 26), "The extended dual complex at a non-periodic boundary", 14, INK, "start", "bold")
    # 1D: N = 4 elements.
    svg.text((20, 62), "1D, N = 4", 13, INK, "start", "bold")
    P = proj1((60, 100), 120)
    svg.line(P(0), P(4), GRID, 1.2)
    for i in range(5):
        svg.circle(P(i), 3.5, GRID)
        svg.text(add(P(i), (0, -12)), f"x_{{{i}}}", 11, MUTED)
    for lo, hi in ((0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4)):
        thick(svg, P, (lo,), (hi,), DUAL, 2.4)
        svg.line(add(P(lo), (0, -5)), add(P(lo), (0, 5)), DUAL, 1.2)
    svg.line(add(P(4), (0, -5)), add(P(4), (0, 5)), DUAL, 1.2)
    for i in range(4):
        svg.circle(P(i + 0.5), 4.5, DUAL)
    square(svg, P(0), DUAL)
    square(svg, P(4), DUAL)
    svg.text(add(P(0.25), (0, 22)), "half dual edge", 11, MUTED)
    svg.text(add(P(2), (0, 22)), "dual edge", 11, MUTED)
    svg.text(add(P(0), (0, 40)), "boundary dual vertex", 11, DUAL, "start")
    svg.text(add(P(4), (0, 40)), "boundary dual vertex", 11, DUAL, "end")

    # 2D: the lower-left corner of a grid.
    svg.text((20, 182), "2D, lower-left corner", 13, INK, "start", "bold")
    Q = proj2((80, 445), 110)
    for t in range(3):
        svg.line(Q(0, t), Q(2.4, t), GRID, 1)
        svg.line(Q(t, 0), Q(t, 1.9), GRID, 1)
    # Dual cells around the boundary vertices: quarter and half cells.
    svg.polygon([Q(0, 0), Q(0.5, 0), Q(0.5, 0.5), Q(0, 0.5)], DUAL_FILL)
    svg.polygon([Q(0.5, 0), Q(1.5, 0), Q(1.5, 0.5), Q(0.5, 0.5)], "#fdf0e6")
    svg.polygon([Q(0, 0.5), Q(0.5, 0.5), Q(0.5, 1.5), Q(0, 1.5)], "#fdf0e6")
    for t in (0.5, 1.5):
        svg.line(Q(0, t), Q(2.4, t), DUAL, 1, dash="5 4")
        svg.line(Q(t, 0), Q(t, 1.9), DUAL, 1, dash="5 4")
    # Boundary dual edges lie in the boundary.
    svg.line(Q(0, 0), Q(0, 1.9), DUAL, 3.2, dash="7 4")
    svg.line(Q(0, 0), Q(2.4, 0), DUAL, 3.2, dash="7 4")
    for i in range(2):
        for j in range(2):
            svg.circle(Q(i + 0.5, j + 0.5), 4.5, DUAL)
    for t in (0.5, 1.5):
        square(svg, Q(0, t), DUAL)
        square(svg, Q(t, 0), DUAL)
    svg.text(add(Q(0.25, 0.25), (0, 4)), "¼", 12, DUAL)
    svg.text(add(Q(1.0, 0.25), (0, 4)), "½ dual face", 11, DUAL)
    # Legend.
    lx, ly = 360, 270
    svg.circle((lx, ly), 4.5, DUAL)
    svg.text((lx + 16, ly + 4), "dual cells inside the domain: degrees of freedom", 11, INK, "start")
    square(svg, (lx, ly + 28), DUAL)
    svg.text((lx + 16, ly + 32), "boundary dual vertices", 11, INK, "start")
    svg.line((lx - 10, ly + 56), (lx + 10, ly + 56), DUAL, 3.2, dash="7 4")
    svg.text((lx + 16, ly + 60), "boundary dual edges", 11, INK, "start")
    svg.text((lx, ly + 92), "Boundary cells hold natural boundary data", 11, MUTED, "start")
    svg.text((lx, ly + 108), "(Form::set_boundary_values); they are not", 11, MUTED, "start")
    svg.text((lx, ly + 124), "degrees of freedom. Dual cells crossing the", 11, MUTED, "start")
    svg.text((lx, ly + 140), "boundary are half (or quarter) cells.", 11, MUTED, "start")
    svg.write("dual-boundary.svg")


def main():
    layout_1d()
    layout_2d()
    layout_3d()
    dual_boundary()
    orientation_panels(1, "Orientations in 1D (cells stored at element i)", cells_1d, (250, 130),
                       "stag-orientation-1d.svg")
    orientation_panels(2, "Orientations in 2D (cells stored at element (i, j))", cells_2d, (270, 270),
                       "stag-orientation-2d.svg")
    orientation_panels(3, "Orientations in 3D (representative cells of element (i, j, k))", cells_3d, (290, 290),
                       "stag-orientation-3d.svg")


if __name__ == "__main__":
    main()
