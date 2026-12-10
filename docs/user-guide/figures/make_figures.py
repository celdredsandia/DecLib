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


def chevrons(svg, p, d, count, color):
    """`count` small arrowheads at page point p pointing along the page direction d."""
    for c in range(count):
        q = add(p, d, 7 * (c - (count - 1) / 2))
        svg.line(add(q, d, -4), add(q, d, 4), color, 1.6, arrow=True)


def label_box(svg, p, s, color, size=11):
    svg.circle(p, 8, "#ffffff", color, 1.4)
    svg.text(add(p, (0, 4)), s, size, color, weight="bold")


def primal_dual_grids():
    W, H = 760, 490
    svg = Svg(W, H)
    svg.text((20, 26), "Primal and dual grids overlaid (4 × 4 elements)", 14, INK, "start", "bold")
    hollow = "#ffffff"

    def grid(Q, periodic):
        for t in range(5):
            svg.line(Q(t, 0), Q(t, 4), PRIMAL, 1.4)
            svg.line(Q(0, t), Q(4, t), PRIMAL, 1.4)
        for t in range(4):
            svg.line(Q(t + 0.5, 0), Q(t + 0.5, 4), DUAL, 1.2, dash="5 4")
            svg.line(Q(0, t + 0.5), Q(4, t + 0.5), DUAL, 1.2, dash="5 4")
        for i in range(5):
            for j in range(5):
                image = periodic and (i == 4 or j == 4)
                svg.circle(Q(i, j), 3.6, hollow if image else PRIMAL, PRIMAL, 1.4)
        for i in range(4):
            for j in range(4):
                svg.circle(Q(i + 0.5, j + 0.5), 4, DUAL)
        for i in range(5):
            svg.text(add(Q(i, 0), (0, 20)), f"x_{{{i}}}", 11, MUTED)
            svg.text(add(Q(0, i), (-26, 4)), f"y_{{{i}}}", 11, MUTED)

    # (a) Periodic.
    Q = proj2((70, 350), 64)
    svg.polygon([Q(1.5, 1.5), Q(2.5, 1.5), Q(2.5, 2.5), Q(1.5, 2.5)], DUAL_FILL)
    for cx, cy in ((0, 0), (4, 0), (0, 4), (4, 4)):
        x0, x1 = sorted((cx, cx + (0.5 if cx == 0 else -0.5)))
        y0, y1 = sorted((cy, cy + (0.5 if cy == 0 else -0.5)))
        svg.polygon([Q(x0, y0), Q(x1, y0), Q(x1, y1), Q(x0, y1)], "#f8b98f")
    grid(Q, True)
    for x in (0, 4):
        chevrons(svg, Q(x, 2), (0, -1), 1, INK)
    for y in (0, 4):
        chevrons(svg, Q(2, y), (1, 0), 2, INK)
    svg.text(add(Q(0, 4), (0, -34)), "(a) Periodic in x and y", 13, INK, "start", "bold")
    svg.text(add(Q(0, 4), (0, -16)), "Opposite sides are identified (matching chevrons).", 11, MUTED, "start")
    svg.text(add(Q(0, 0), (0, 42)), "Hollow vertices are images of x_{0} or y_{0}. The four", 11, MUTED, "start")
    svg.text(add(Q(0, 0), (0, 57)), "dark corners are one dual cell, around the vertex", 11, MUTED, "start")
    svg.text(add(Q(0, 0), (0, 72)), "(x_{0}, y_{0}); every dual cell is a full cell.", 11, MUTED, "start")

    # (b) Non-periodic.
    R = proj2((440, 350), 64)
    svg.polygon([R(1.5, 1.5), R(2.5, 1.5), R(2.5, 2.5), R(1.5, 2.5)], DUAL_FILL)
    svg.polygon([R(1.5, 0), R(2.5, 0), R(2.5, 0.5), R(1.5, 0.5)], "#fbcfae")
    svg.polygon([R(0, 0), R(0.5, 0), R(0.5, 0.5), R(0, 0.5)], "#f8b98f")
    grid(R, False)
    svg.text(add(R(2, 0.25), (0, 4)), "½", 12, DUAL, weight="bold")
    svg.text(add(R(0.25, 0.25), (0, 4)), "¼", 12, DUAL, weight="bold")
    # The extended boundary, drawn just outside the domain so it does not hide
    # the primal boundary: boundary dual edges around each boundary vertex,
    # boundary dual vertices at the midpoints of the boundary edges.
    off = 9
    sides = [((0, 0), (4, 0), (0, off)), ((0, 4), (4, 4), (0, -off)),
             ((0, 0), (0, 4), (-off, 0)), ((4, 0), (4, 4), (off, 0))]
    for a, b, o in sides:
        svg.line(add(R(*a), o), add(R(*b), o), DUAL, 3.0)
        for t in range(4):
            m = (a[0] + (b[0] - a[0]) * (t + 0.5) / 4, a[1] + (b[1] - a[1]) * (t + 0.5) / 4)
            svg.line(R(*m), add(R(*m), o), DUAL, 1, dash="2 2")
            square(svg, add(R(*m), o), DUAL, 4.5)
    svg.text(add(R(0, 4), (0, -34)), "(b) Non-periodic in x and y", 13, INK, "start", "bold")
    svg.text(add(R(0, 4), (0, -16)), "Extended boundary drawn just outside the domain.", 11, MUTED, "start")
    svg.text(add(R(0, 0), (0, 42)), "Dual cells crossing the boundary are halves (½) and", 11, MUTED, "start")
    svg.text(add(R(0, 0), (0, 57)), "quarters (¼): degrees of freedom. The extended", 11, MUTED, "start")
    svg.text(add(R(0, 0), (0, 72)), "boundary cells lie in ∂M and hold boundary data.", 11, MUTED, "start")

    # Legend.
    ly = 462
    items = [("line", "primal edges"), ("pv", "primal vertices"), ("dash", "dual edges"), ("dv", "dual vertices"),
             ("bde", "boundary dual edges"), ("bdv", "boundary dual vertices")]
    x = 30
    for kind, text in items:
        if kind == "line":
            svg.line((x - 10, ly), (x + 10, ly), PRIMAL, 1.4)
        elif kind == "pv":
            svg.circle((x, ly), 3.6, PRIMAL)
        elif kind == "dash":
            svg.line((x - 10, ly), (x + 10, ly), DUAL, 1.2, dash="5 4")
        elif kind == "dv":
            svg.circle((x, ly), 4, DUAL)
        elif kind == "bde":
            svg.line((x - 10, ly), (x + 10, ly), DUAL, 3.0)
        else:
            square(svg, (x, ly), DUAL, 4.5)
        svg.text((x + 16, ly + 4), text, 11, INK, "start")
        x += 28 + 6.2 * len(text)
    svg.write("primal-dual-grids.svg")


def dual_boundary():
    W, H = 760, 450
    svg = Svg(W, H)
    svg.text((20, 26), "Primal and dual cells at a non-periodic boundary (lower-left corner)", 14, INK, "start", "bold")

    def backdrop(Q):
        for t in range(3):
            svg.line(Q(0, t), Q(2.6, t), FAINT, 1.2)
            svg.line(Q(t, 0), Q(t, 2.1), FAINT, 1.2)
        for t in (0.5, 1.5):
            svg.line(Q(0, t), Q(2.6, t), DUAL, 0.8, dash="4 4", opacity=0.45)
            svg.line(Q(t, 0), Q(t, 2.1), DUAL, 0.8, dash="4 4", opacity=0.45)

    # Inside: each primal k-cell and the dual (n-k)-cell crossing it.
    Q = proj2((70, 340), 110)
    svg.text((40, 62), "Interior pairs: primal k-cell and the dual (n−k)-cell crossing it", 12, INK, "start", "bold")
    svg.text((40, 79), "Both are degrees of freedom of their spaces.", 11, MUTED, "start")
    svg.polygon([Q(1, 1.02), Q(2, 1.02), Q(2, 2), Q(1, 2)], PRIMAL_FILL, opacity=0.8)
    svg.polygon([Q(0, 0), Q(0.5, 0), Q(0.5, 0.5), Q(0, 0.5)], "#f8b98f")
    svg.polygon([Q(0.5 + 0.02, 0), Q(1.5, 0), Q(1.5, 0.5), Q(0.5 + 0.02, 0.5)], "#fbcfae")
    backdrop(Q)
    # A: corner vertex and quarter dual face; B: boundary vertex and half dual face.
    svg.circle(Q(0, 0), 5, PRIMAL)
    svg.circle(Q(1, 0), 5, PRIMAL)
    label_box(svg, add(Q(0, 0), (-16, 14)), "A", PRIMAL)
    label_box(svg, add(Q(0.25, 0.25), (0, 0)), "A", DUAL)
    label_box(svg, add(Q(1, 0), (0, 18)), "B", PRIMAL)
    label_box(svg, add(Q(1.15, 0.25), (0, 0)), "B", DUAL)
    # C: boundary edge on x = 0 and the half dual edge crossing it.
    thick(svg, Q, (0, 1), (0, 2), PRIMAL, 4)
    thick(svg, Q, (0, 1.5), (0.5, 1.5), DUAL, 4)
    label_box(svg, add(Q(0, 1.75), (-18, 0)), "C", PRIMAL)
    label_box(svg, add(Q(0.3, 1.5), (0, -16)), "C", DUAL)
    # D: interior edge and the full dual edge crossing it.
    thick(svg, Q, (1, 1), (2, 1), PRIMAL, 4)
    thick(svg, Q, (1.5, 0.5), (1.5, 1.5), DUAL, 4)
    label_box(svg, add(Q(1.25, 1), (0, 16)), "D", PRIMAL)
    label_box(svg, add(Q(1.5, 0.75), (16, 0)), "D", DUAL)
    # E: element and the dual vertex at its centre.
    svg.circle(Q(1.5, 1.5), 5.5, DUAL)
    label_box(svg, add(Q(1.78, 1.82), (0, 0)), "E", PRIMAL)
    label_box(svg, add(Q(1.5, 1.5), (16, -12)), "E", DUAL)
    for i, line in enumerate(("A  corner vertex ↔ quarter dual face", "B  boundary vertex ↔ half dual face",
                              "C  boundary edge ↔ half dual edge")):
        svg.text((40, 382 + 16 * i), line, 11, INK, "start")
    for i, line in enumerate(("D  interior edge ↔ dual edge", "E  element ↔ dual vertex")):
        svg.text((235, 382 + 16 * i), line, 11, INK, "start")

    # On the boundary: each primal boundary k-cell and the boundary dual
    # (n-1-k)-cell lying in the boundary with it.
    R = proj2((450, 340), 110)
    svg.text((420, 62), "Boundary pairs: primal boundary k-cell and the", 12, INK, "start", "bold")
    svg.text((420, 78), "extended boundary dual (n−1−k)-cell in ∂M", 12, INK, "start", "bold")
    svg.text((420, 95), "Boundary data, stored in the ghost layer.", 11, MUTED, "start")
    backdrop(R)
    svg.line(R(0, 0), R(2.6, 0), PRIMAL, 1.4)
    svg.line(R(0, 0), R(0, 2.1), PRIMAL, 1.4)
    # F: boundary edge and the boundary dual vertex at its midpoint.
    thick(svg, R, (1, 0), (2, 0), PRIMAL, 4)
    square(svg, R(1.5, 0), DUAL, 6)
    label_box(svg, add(R(1.5, 0), (0, 22)), "F", PRIMAL)
    label_box(svg, add(R(1.5, 0), (0, -20)), "F", DUAL)
    # G: boundary vertex and the boundary dual edge around it.
    thick(svg, R, (0, 0.5), (0, 1.5), DUAL, 5)
    svg.circle(R(0, 1), 5, PRIMAL)
    label_box(svg, add(R(0, 1), (20, 0)), "G", PRIMAL)
    label_box(svg, add(R(0, 1.3), (-20, 0)), "G", DUAL)
    # H: corner vertex and its two boundary dual pieces, one in each face.
    thick(svg, R, (0, 0), (0.5, 0), DUAL, 5)
    thick(svg, R, (0, 0), (0, 0.5), DUAL, 5)
    svg.circle(R(0, 0), 5, PRIMAL)
    label_box(svg, add(R(0, 0), (-16, 16)), "H", PRIMAL)
    label_box(svg, add(R(0.3, 0), (0, -18)), "H", DUAL)
    label_box(svg, add(R(0, 0.3), (-20, 0)), "H", DUAL)
    ty = 382
    for line in ("F boundary edge ↔ boundary dual vertex",
                 "G boundary vertex ↔ boundary dual edge",
                 "H corner vertex ↔ two pieces, one per face, merged",
                 "   into one value of the boundary space"):
        svg.text((420, ty), line, 11, INK, "start")
        ty += 16
    svg.write("dual-boundary.svg")


def dual_storage():
    W, H = 760, 400
    svg = Svg(W, H)
    svg.text((20, 26), "Where a 1D grid stores each cell (N = 4, non-periodic)", 14, INK, "start", "bold")
    P = proj1((225, 92), 85)
    # Geometry: the domain [x_0, x_4] and one ghost element on each side.
    svg.line(P(-1), P(0), FAINT, 1.4, dash="4 4")
    svg.line(P(4), P(5), FAINT, 1.4, dash="4 4")
    svg.line(P(0), P(4), PRIMAL, 1.6)
    for i in range(5):
        svg.circle(P(i), 4, PRIMAL)
        svg.text(add(P(i), (0, -12)), f"x_{{{i}}}", 11, MUTED)
    for i in range(4):
        svg.circle(P(i + 0.5), 4.5, DUAL)
    square(svg, P(0), DUAL, 5)
    square(svg, P(4), DUAL, 5)
    svg.text(add(P(-0.5), (0, -12)), "ghost", 10, MUTED)
    svg.text(add(P(4.5), (0, -12)), "ghost", 10, MUTED)
    # Elements and their two slots: LEFT at x_i, ELEMENT at x_{i+1/2}.
    top = 120
    for i in range(-1, 5):
        a, b = P(i), P(i + 1)
        ghost = i in (-1, 4)
        svg.line((a[0] + 3, top), (b[0] - 3, top), MUTED if not ghost else FAINT, 1.2)
        svg.line((a[0] + 3, top), (a[0] + 3, top + 5), MUTED if not ghost else FAINT, 1.2)
        svg.line((b[0] - 3, top), (b[0] - 3, top + 5), MUTED if not ghost else FAINT, 1.2)
        name = f"element {i}" + (" (extra layer)" if i == 4 else " (ghost)" if i == -1 else "")
        svg.text(((a[0] + b[0]) / 2, top - 6), name, 10, MUTED if not ghost else GRID)
    rows = [
        ("primal 0-form", "LEFT", {i: ("dof", f"x_{{{i}}}") for i in range(5)}),
        ("primal 1-form", "ELEMENT", {i: ("dof", "edge") for i in range(4)}),
        ("dual 1-form", "LEFT", {**{i: ("dual", "") for i in range(1, 4)}, 0: ("dual", "½"), 4: ("dual", "½")}),
        ("dual 0-form", "ELEMENT", {**{i: ("dual", f"x_{{{i}+½}}") for i in range(4)},
                                    -1: ("bnd", "x_{0}"), 4: ("bnd", "x_{4}")}),
    ]
    y = 160
    for name, slot, cells in rows:
        svg.text((20, y + 4), name, 11, INK, "start", "bold")
        svg.text((20, y + 18), f"{slot} slots", 10, MUTED, "start")
        for i in range(-1, 5):
            c = P(i) if slot == "LEFT" else P(i + 0.5)
            kind, text = cells.get(i, ("none", ""))
            w, h = 52, 26
            box = [(c[0] - w / 2, y - h / 2 + 4), (c[0] + w / 2, y - h / 2 + 4),
                   (c[0] + w / 2, y + h / 2 + 4), (c[0] - w / 2, y + h / 2 + 4)]
            if kind == "dof":
                svg.polygon(box, PRIMAL_FILL, PRIMAL, 1.2)
                svg.text((c[0], y + 8), text, 11, PRIMAL)
            elif kind == "dual":
                svg.polygon(box, DUAL_FILL, DUAL, 1.2)
                svg.text((c[0], y + 8), text or "dual edge", 11, DUAL)
            elif kind == "bnd":
                svg.polygon(box, "#ffffff", DUAL, 2.4)
                svg.text((c[0], y + 8), text, 11, DUAL, weight="bold")
            else:
                svg.polygon(box, "#ffffff", FAINT, 1, dash="3 3")
        y += 46
    # Legend and notes.
    ly = 352
    svg.polygon([(20, ly - 8), (40, ly - 8), (40, ly + 6), (20, ly + 6)], PRIMAL_FILL, PRIMAL, 1.2)
    svg.polygon([(150, ly - 8), (170, ly - 8), (170, ly + 6), (150, ly + 6)], DUAL_FILL, DUAL, 1.2)
    svg.text((46, ly + 3), "primal dof", 11, INK, "start")
    svg.text((176, ly + 3), "dual dof (half cells included)", 11, INK, "start")
    svg.polygon([(370, ly - 8), (390, ly - 8), (390, ly + 6), (370, ly + 6)], "#ffffff", DUAL, 2.4)
    svg.text((396, ly + 3), "boundary dual vertex (boundary data)", 11, INK, "start")
    svg.polygon([(620, ly - 8), (640, ly - 8), (640, ly + 6), (620, ly + 6)], "#ffffff", FAINT, 1, dash="3 3")
    svg.text((646, ly + 3), "unused", 11, INK, "start")
    svg.text((20, ly + 30), "The global vector holds the dofs of elements 0 to 4; elements −1 and 4 also have ghost slots in the local",
             11, MUTED, "start")
    svg.text((20, ly + 45), "vector. A boundary dual vertex sits in the ELEMENT slot just outside the domain: element −1 or element N.",
             11, MUTED, "start")
    svg.write("dual-storage-1d.svg")


def multi_form_layout():
    """Monolithic vector of a two-component multi-form space on two ranks, and its MATNEST blocks."""
    W, H = 760, 380
    svg = Svg(W, H)
    svg.text((20, 26), "A multi-form space W = V_{p} × V_{u} on two ranks", 14, INK, "start", "bold")
    # Owned sizes per rank: p (a 0-form) and u (a 1-form).
    sizes = [(4, 7), (3, 6)]
    unit, x0, y0, h = 24, 40, 80, 30
    svg.text((x0, y0 - 14), "monolithic vector (DMComposite ordering)", 12, MUTED, "start")
    x = x0
    starts = []
    for r, (np_, nu) in enumerate(sizes):
        rank_x = x
        for name, n, stroke, fill in (("p", np_, PRIMAL, PRIMAL_FILL), ("u", nu, DUAL, DUAL_FILL)):
            starts.append((r, name, x, n, stroke, fill))
            for k in range(n):
                cell = [(x + k * unit, y0), (x + (k + 1) * unit, y0), (x + (k + 1) * unit, y0 + h), (x + k * unit, y0 + h)]
                svg.polygon(cell, fill, stroke, 1.0)
            x += n * unit
        svg.line((rank_x, y0 + h + 10), (x, y0 + h + 10), MUTED, 1.2)
        svg.line((rank_x, y0 + h + 5), (rank_x, y0 + h + 15), MUTED, 1.2)
        svg.line((x, y0 + h + 5), (x, y0 + h + 15), MUTED, 1.2)
        svg.text(((rank_x + x) / 2, y0 + h + 28), f"rank {r}", 11, MUTED)
        x += 16
    # Component views: each rank's slice of each component, drawn under the
    # storage it shares.
    vy = 200
    for name, label, stroke, fill, row in (("p", "view p (0-form)", PRIMAL, PRIMAL_FILL, 0),
                                           ("u", "view u (1-form)", DUAL, DUAL_FILL, 1)):
        y = vy + row * 56
        lx = x0 + sizes[0][0] * unit + 10 if row == 0 else x0
        svg.text((lx, y + 15), label, 11, stroke, "start", "bold")
        for r, nm, sx, n, _, _ in starts:
            if nm != name:
                continue
            for k in range(n):
                cell = [(sx + k * unit, y), (sx + (k + 1) * unit, y), (sx + (k + 1) * unit, y + 22), (sx + k * unit, y + 22)]
                svg.polygon(cell, fill, stroke, 1.0)
            top = y0 + h + 20 if row == 0 else vy + 26
            svg.line((sx + n * unit / 2, top), (sx + n * unit / 2, y - 2), stroke, 1.0, dash="3 3", arrow=True)
    svg.text((x0, vy + 116), "Each component is a Form that views its slices of the monolithic storage, without", 11, MUTED, "start")
    svg.text((x0, vy + 131), "copies: a write through either side is seen by the other.", 11, MUTED, "start")
    # Block operator as MATNEST.
    bx, by, bs = 600, 196, 60
    svg.text((bx + bs, by - 22), "MultiOperator as MATNEST", 11, MUTED)
    blocks = [("A_{pp}", PRIMAL_FILL, PRIMAL), ("A_{pu}", "#ffffff", MUTED),
              ("A_{up}", "#ffffff", MUTED), ("0", "#ffffff", FAINT)]
    for idx, (t, fill, stroke) in enumerate(blocks):
        i, j = divmod(idx, 2)
        cell = [(bx + j * bs, by + i * bs), (bx + (j + 1) * bs, by + i * bs),
                (bx + (j + 1) * bs, by + (i + 1) * bs), (bx + j * bs, by + (i + 1) * bs)]
        if t == "0":
            svg.polygon(cell, fill, stroke, 1.0, dash="4 4")
            svg.text((bx + (j + 0.5) * bs, by + (i + 0.5) * bs + 5), "null", 12, GRID, italic=True)
        else:
            svg.polygon(cell, fill if i == j else (DUAL_FILL if i == 1 else "#eef2ff"), stroke, 1.2)
            svg.text((bx + (j + 0.5) * bs, by + (i + 0.5) * bs + 5), t, 13, INK)
    svg.text((bx - 14, by + 0.5 * bs + 4), "p", 12, PRIMAL, "end", "bold")
    svg.text((bx - 14, by + 1.5 * bs + 4), "u", 12, DUAL, "end", "bold")
    svg.text((bx + 0.5 * bs, by + 2 * bs + 18), "p", 12, PRIMAL, "middle", "bold")
    svg.text((bx + 1.5 * bs, by + 2 * bs + 18), "u", 12, DUAL, "middle", "bold")
    svg.text((20, H - 22), "Block (i, j) is a LinearOperator from component j to component i; a null block is zero and not stored.",
             11, MUTED, "start")
    svg.write("multi-form-layout.svg")


def rectilinear_layouts():
    """One bounded axis with N = 6 elements in the four layouts of RectilinearGeometry."""
    W, H, dy = 820, 600, 128
    svg = Svg(W, H)
    svg.text((20, 26), "The four layouts of a bounded axis (N = 6 elements on [0, L])", 14, INK, "start", "bold")
    L, N, scale, x0 = 1.0, 6, 620, 170
    c0, c1, x1 = math.sqrt(3) / 6, 47 / 24 - math.sqrt(3) / 6, 25 * (9 + math.sqrt(3)) / 312
    h = L / N
    up_x, up_c = [i * h for i in range(N + 1)], [(i + 0.5) * h for i in range(N)]
    sd_c = list(up_c)
    sd_c[0], sd_c[1], sd_c[-2], sd_c[-1] = c0 * h, c1 * h, L - c1 * h, L - c0 * h
    sb_x, sb_c = list(up_x), list(up_c)
    sb_x[1], sb_x[-2] = x1 * h, L - x1 * h
    sb_c[0], sb_c[-1] = c0 * h, L - c0 * h
    hd = L / (N + 1)
    layouts = [
        ("uniform primal (default): h = L/N", h, up_x, up_c),
        ("uniform dual: h = L/(N+1)", hd, [0.0] + [(i + 0.5) * hd for i in range(1, N)] + [L],
         [(i + 1) * hd for i in range(N)]),
        ("shifted dual: h = L/N, c_{0} and c_{1} moved", h, up_x, sd_c),
        ("shifted both: h = L/N, c_{0} and x_{1} moved", h, sb_x, sb_c),
    ]

    def width_label(r):
        for v, t in ((1, "h"), (1.5, "3h/2"), (0.5, "h/2")):
            if abs(r - v) < 1e-9:
                return t
        return f"{r:.2f}h"

    for row, (title, hh, xs, cs) in enumerate(layouts):
        y = 92 + row * dy
        Q = proj1((x0, y), scale)
        svg.text((20, y - 38), title, 13, INK, "start", "bold")
        svg.text((20, y + 5), "primal", 12, PRIMAL, "start", "bold")
        svg.text((20, y + 50), "dual", 12, DUAL, "start", "bold")
        # Primal edges and vertices.
        svg.line(Q(0), Q(L), PRIMAL, 2.2)
        for i, x in enumerate(xs):
            svg.circle(Q(x), 4, PRIMAL)
            dx = -12 if i == 0 else (12 if i == len(xs) - 1 else 0)
            svg.text(add(Q(x), (dx, -12)), f"x_{{{i}}}", 11, MUTED)
        # Dual vertices and edges, drawn below, cut at the walls.
        D = proj1((x0, y + 45), scale)
        bounds = [0.0] + cs + [L]
        for j in range(len(bounds) - 1):
            a, b = bounds[j], bounds[j + 1]
            svg.line(add(D(a), (2 if j else 0, 0)), add(D(b), (-2 if j < len(bounds) - 2 else 0, 0)), DUAL, 2.0,
                     dash="6 3")
        for i, c in enumerate(cs):
            svg.circle(D(c), 4, DUAL)
            svg.text(add(D(c), (0, 18)), f"c_{{{i}}}", 11, MUTED)
            svg.line(Q(c), D(c), FAINT, 1, dash="2 3")
        for x in (0.0, L):
            svg.line(add(Q(x), (0, -26)), add(D(x), (0, 26)), INK, 1.4)
        # Width labels of the first three cells of each family (the other wall mirrors them).
        for i in range(3):
            svg.text(add(Q(0.5 * (xs[i] + xs[i + 1])), (0, 16)), width_label((xs[i + 1] - xs[i]) / hh), 10, PRIMAL)
            svg.text(add(D(0.5 * (bounds[i] + bounds[i + 1])), (0, -8)),
                     width_label((bounds[i + 1] - bounds[i]) / hh), 10, DUAL)
    svg.text((20, H - 18), "Walls in black. Uniform primal cells cut the dual cells at the walls; the other layouts move"
             " vertices next to them. Ghost layers mirror the interior.", 11, MUTED, "start")
    svg.write("rectilinear-layouts.svg")


def mgd_nodes(N, dual):
    """Nodes of the MGD basis on [0, 1] with N uniform primal cells (bounded axis)."""
    h = 1.0 / N
    if not dual:
        return [i * h for i in range(N + 1)]
    return [0.0] + [(i + 0.5) * h for i in range(N)] + [1.0]


def mgd_eval(y, p, s, x):
    """Values at x in interval s of the p + 1 nodal and p edge functions of the stencil of s
    (as src/stag/mgd_basis.hpp: Lagrange interpolant on p + 1 nodes, shifted inward at walls)."""
    m, M = (p + 1) // 2, len(y) - 1
    st = min(max(s - m + 1, 0), M - p)
    nodes = y[st:st + p + 1]
    phi, dphi = [], []
    for l in range(p + 1):
        v, dv = 1.0, 0.0
        for r in range(p + 1):
            if r == l:
                continue
            v *= (x - nodes[r]) / (nodes[l] - nodes[r])
            t = 1.0 / (nodes[l] - nodes[r])
            for q in range(p + 1):
                if q not in (l, r):
                    t *= (x - nodes[q]) / (nodes[l] - nodes[q])
            dv += t
        phi.append(v)
        dphi.append(dv)
    e, acc = [], 0.0
    for l in range(p):
        acc += dphi[l]
        e.append(-acc)
    return st, phi, e


def mgd_basis():
    """Nodal and edge functions of the MGD basis of degree p = 1, 3, 5 next to a wall."""
    W, H = 860, 600
    svg = Svg(W, H)
    svg.text((20, 26), "Mimetic Galerkin difference basis on a bounded axis (N = 8 primal cells)", 14, INK, "start",
             "bold")
    N = 8
    y = mgd_nodes(N, False)
    pw, ph, top = 360, 120, 70
    cols = [(60, "nodal functions φ_{0}, φ_{1}, φ_{4}"), (470, "edge functions e_{0}, e_{1}, e_{4} (×h)")]
    colors = [DUAL, PRIMAL, INK]
    for row, p in enumerate((1, 3, 5)):
        y0 = top + row * (ph + 60)
        for c, (x0, title) in enumerate(cols):
            if row == 0:
                svg.text((x0, top - 22), title, 12, INK, "start", "bold")
            svg.text((x0 - 40, y0 + ph / 2), f"p = {p}", 12, MUTED, "start", "bold")
            lo, hi = (-0.6, 1.6) if c == 0 else (-4.0, 3.5)

            def P(xx, vv):
                return (x0 + pw * xx, y0 + ph * (hi - vv) / (hi - lo))

            svg.line(P(0, 0), P(1, 0), GRID, 1)
            for i, xi in enumerate(y):
                svg.line(P(xi, lo * 0.15), P(xi, -lo * 0.15), GRID, 1)
            svg.line(P(0, lo), P(0, hi), INK, 1.6)
            svg.line(P(1, lo), P(1, hi), INK, 1.6)
            for idx, t in enumerate((0, 1, 4)):
                pts = []
                for s in range(N):
                    for q in range(21):
                        xx = y[s] + (y[s + 1] - y[s]) * q / 20
                        st, phi, e = mgd_eval(y, p, s, xx)
                        if c == 0:
                            v = phi[t - st] if 0 <= t - st <= p else 0.0
                        else:
                            v = e[t - st] / N if 0 <= t - st < p else 0.0
                        pts.append(P(xx, max(lo, min(hi, v))))
                svg.polyline(pts, colors[idx], 1.8)
    svg.text((20, H - 18), "Walls in black. Next to a wall the stencils of the p + 1 nodes shift inward (no ghost dofs);"
             " p = 1 is the Whitney basis.", 11, MUTED, "start")
    svg.write("mgd-basis.svg")


def mapped_grid():
    """A reference grid and its image under a smooth map: AnalyticGeometry."""
    W, H = 760, 380
    svg = Svg(W, H)
    svg.text((20, 26), "A mapped geometry: every primal and dual cell is the image of its reference cell", 14, INK,
             "start", "bold")
    N, eps = 4, 0.07

    def phi(u, v):
        s = math.sin(math.pi * u) * math.sin(math.pi * v)
        return u + eps * 1.6 * s, v + eps * s

    def jac(u, v):
        du = math.pi * math.cos(math.pi * u) * math.sin(math.pi * v)
        dv = math.pi * math.sin(math.pi * u) * math.cos(math.pi * v)
        return ((1 + eps * 1.6 * du, eps * 1.6 * dv), (eps * du, 1 + eps * dv))

    panels = [(60, "reference grid", lambda u, v: (u, v)), (430, "image under the map", phi)]
    size = 260
    for x0, title, f in panels:
        def P(u, v, f=f, x0=x0):
            x, y = f(u, v)
            return (x0 + size * x, 330 - size * y)

        svg.text((x0, 52), title, 13, INK, "start", "bold")
        # Element fill for one primal cell and one dual cell.
        cell = [P(1 / N + t / 8 / N, 1 / N) for t in range(9)] + [P(2 / N, 1 / N + t / 8 / N) for t in range(9)] + \
               [P(2 / N - t / 8 / N, 2 / N) for t in range(9)] + [P(1 / N, 2 / N - t / 8 / N) for t in range(9)]
        svg.polygon(cell, PRIMAL_FILL)
        a, b = 2.5 / N, 3.5 / N
        dcell = [P(a + (b - a) * t / 8, a) for t in range(9)] + [P(b, a + (b - a) * t / 8) for t in range(9)] + \
                [P(b - (b - a) * t / 8, b) for t in range(9)] + [P(a, b - (b - a) * t / 8) for t in range(9)]
        svg.polygon(dcell, DUAL_FILL)
        steps = 24
        for i in range(N + 1):
            t = i / N
            svg.polyline([P(t, j / steps) for j in range(steps + 1)], PRIMAL, 1.8)
            svg.polyline([P(j / steps, t) for j in range(steps + 1)], PRIMAL, 1.8)
        # Dual lines through the reference centres, cut at the walls.
        for i in range(N):
            c = (i + 0.5) / N
            svg.polyline([P(c, j / steps) for j in range(steps + 1)], DUAL, 1.2)
            svg.polyline([P(j / steps, c) for j in range(steps + 1)], DUAL, 1.2)
            for k in range(N):
                svg.circle(P(c, (k + 0.5) / N), 3, DUAL)
        for i in range(N + 1):
            for k in range(N + 1):
                svg.circle(P(i / N, k / N), 3.2, PRIMAL)
        # Normals of one curved edge at three quadrature points: J^{-T} applied to the reference normal.
        v = 2 / N
        for q in (0.15, 0.5, 0.85):
            u = 1 / N + q / N
            (a11, a12), (a21, a22) = jac(u, v) if f is phi else ((1, 0), (0, 1))
            det = a11 * a22 - a12 * a21
            nx, ny = -a21 / det, a11 / det  # cofactor column of the reference normal e_y
            ln = math.hypot(nx, ny)
            p0 = P(u, v)
            svg.line(p0, (p0[0] + 34 * nx / ln, p0[1] - 34 * ny / ln), INK, 1.4, arrow=True)
    svg.line((340, 190), (405, 190), MUTED, 1.6, arrow=True)
    svg.text((372, 180), "\u03a6", 15, MUTED)
    svg.text((20, H - 14), "Primal (blue) and dual (orange) cells map together; the normal of a curved edge (arrows) "
             "changes from one quadrature point to the next.", 11, MUTED, "start")
    svg.write("mapped-grid.svg")


def barycentric_dual():
    """Reference-centre and barycentric dual vertices on a distorted vertex grid (VertexGeometry)."""
    W, H = 760, 380
    svg = Svg(W, H)
    svg.text((20, 26), "Dual placements on a vertex grid: images of reference centres, or barycentres", 14, INK,
             "start", "bold")
    N = 3
    # A distorted grid: interior vertices pushed around, boundary vertices kept on the walls.
    shift = {(1, 1): (0.3, 0.25), (2, 1): (0.1, -0.3), (1, 2): (-0.2, 0.3), (2, 2): (0.35, 0.2)}

    def vert(i, k):
        dx, dy = shift.get((i, k), (0.0, 0.0))
        return (i + dx) / N, (k + dy) / N

    def quad(i, k):
        return [vert(i, k), vert(i + 1, k), vert(i + 1, k + 1), vert(i, k + 1)]

    def bilinear_centre(i, k):
        q = quad(i, k)
        return sum(p[0] for p in q) / 4, sum(p[1] for p in q) / 4

    def barycentre(i, k):
        q = quad(i, k)
        a = cx = cy = 0.0
        for j in range(4):
            (x0, y0), (x1, y1) = q[j], q[(j + 1) % 4]
            c = x0 * y1 - x1 * y0
            a += c
            cx += (x0 + x1) * c
            cy += (y0 + y1) * c
        return cx / (3 * a), cy / (3 * a)

    def mid(p, q):
        return (0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1]))

    size = 270
    for x0, title, centre in ((60, "reference-centre images (default)", bilinear_centre),
                              (430, "barycentres", barycentre)):
        def P(p, x0=x0):
            return (x0 + size * p[0], 335 - size * p[1])

        svg.text((x0, 52), title, 13, INK, "start", "bold")
        # The dual 2-cell around vertex (2, 1): element centres and edge midpoints around it.
        ring = []
        for (i, k), (a, b) in (((1, 0), ((2, 0), (2, 1))), ((2, 0), ((2, 1), (3, 1))),
                               ((2, 1), ((2, 1), (2, 2))), ((1, 1), ((1, 1), (2, 1)))):  # ccw around it
            ring += [centre(i, k), mid(vert(*a), vert(*b))]
        svg.polygon([P(p) for p in ring], DUAL_FILL)
        for i in range(N + 1):
            for k in range(N):
                svg.line(P(vert(i, k)), P(vert(i, k + 1)), PRIMAL, 1.8)
                svg.line(P(vert(k, i)), P(vert(k + 1, i)), PRIMAL, 1.8)
        # Dual edges: from each element centre to the midpoints of its four edges (straight edges).
        for i in range(N):
            for k in range(N):
                c = centre(i, k)
                q = quad(i, k)
                for j in range(4):
                    svg.line(P(c), P(mid(q[j], q[(j + 1) % 4])), DUAL, 1.2)
                svg.circle(P(c), 3.4, DUAL)
                if centre is barycentre:  # the other placement, for comparison
                    svg.circle(P(bilinear_centre(i, k)), 4.5, "none", MUTED, 1.2)
        for i in range(N + 1):
            for k in range(N + 1):
                svg.circle(P(vert(i, k)), 3.2, PRIMAL)
    svg.text((20, H - 14), "Primal cells blue, dual cells orange (one dual 2-cell shaded); grey rings on the right "
             "mark the reference centres.", 11, MUTED, "start")
    svg.write("barycentric-dual.svg")


def collocation_stencil():
    """The staggered points and the two stencils of the collocation star of 1-forms in 2D (order 4)."""
    W, H = 760, 412
    svg = Svg(W, H)
    svg.text((20, 26), "Collocation star of 1-forms, order 4: the points of the two components and the stencils",
             14, INK, "start", "bold")
    N, size = 5, 280

    def panel(x0, title):
        def P(u, v):
            return (x0 + size * u / N, 350 - size * v / N)

        svg.text((x0, 52), title, 13, INK, "start", "bold")
        for i in range(N + 1):
            svg.line(P(i, 0), P(i, N), GRID, 1.2)
            svg.line(P(0, i), P(N, i), GRID, 1.2)
        # The points of the dx-component (midpoints of the x-edges) and of the dy-component.
        for i in range(N):
            for j in range(N + 1):
                svg.circle(P(i + 0.5, j), 2.6, FAINT)
                square(svg, P(j, i + 0.5), FAINT, 2.6)
        return P

    # Left: the deconvolution along the edge, cell integrals to the point value.
    P = panel(60, "G: edge integrals to the value at a point")
    j = 2
    for i, w in ((1, "-1/24"), (2, "26/24"), (3, "-1/24")):
        thick(svg, P, (i, j), (i + 1, j), PRIMAL, 4.0)
        svg.text(add(P(i + 0.5, j), (0, -12)), w, 11, PRIMAL)
    svg.circle(P(2.5, j), 5.5, INK)
    svg.text(add(P(2.5, j), (0, 22)), "x_{A}", 12, INK, italic=True)
    # Right: the cross term reads the other component at 4 x 4 points.
    P = panel(430, "T: the other component interpolated to that point")
    weights = (-1, 9, 9, -1)
    for a in range(4):
        for b in range(4):
            q = (1 + a, 0.5 + b)  # y-edge midpoints around the x-edge midpoint (2.5, 2)
            square(svg, P(*q), DUAL, 4.2)
    for a in range(4):
        svg.text(add(P(1 + a, 4.5 - 0.5), (0, -30)), f"{weights[a]}/16", 10, DUAL)
        svg.text(add(P(4, 0.5 + a), (30, 4)), f"{weights[a]}/16", 10, DUAL)
    svg.circle(P(2.5, 2), 5.5, INK)
    svg.text((20, H - 30), "Circles: points of the dx-component (midpoints of the x-edges); squares: points of "
             "the dy-component.", 11, MUTED, "start")
    svg.text((20, H - 14), "The cross term of the metric reads the 16 nearest points of the other component, "
             "with the product of the two midpoint interpolations.", 11, MUTED, "start")
    svg.write("collocation-stencil.svg")


def main():
    layout_1d()
    layout_2d()
    layout_3d()
    primal_dual_grids()
    rectilinear_layouts()
    mgd_basis()
    mapped_grid()
    barycentric_dual()
    collocation_stencil()
    dual_boundary()
    dual_storage()
    multi_form_layout()
    orientation_panels(1, "Orientations in 1D (cells stored at element i)", cells_1d, (250, 130),
                       "stag-orientation-1d.svg")
    orientation_panels(2, "Orientations in 2D (cells stored at element (i, j))", cells_2d, (270, 270),
                       "stag-orientation-2d.svg")
    orientation_panels(3, "Orientations in 3D (representative cells of element (i, j, k))", cells_3d, (290, 290),
                       "stag-orientation-3d.svg")


if __name__ == "__main__":
    main()
