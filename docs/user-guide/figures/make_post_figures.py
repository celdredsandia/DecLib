#!/usr/bin/env python3
"""Generate the figures of the Post-processing and plotting page with declib.post itself.

Run from anywhere; PNG files are written next to this script:

    python3 docs/user-guide/figures/make_post_figures.py

Needs matplotlib and pyvista (python/requirements-post.txt); pyvista renders
off screen. The mesh figures need only declib.post; the field figures write
their forms with DecLib++ (build it with Python and HDF5 and put petsc4py on
PYTHONPATH), and are skipped without it.
"""

from __future__ import annotations

import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2] / "python"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import math  # noqa: E402
import tempfile  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

from declib import post  # noqa: E402
from declib.post import MeshData, plot_mesh  # noqa: E402

DPI = 110


def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def mesh_figures():
    bounded = MeshData("m", 2, (4, 3), (4.0, 3.0), (0.0, 0.0), (False, False))
    periodic_x = MeshData("m", 2, (4, 3), (4.0, 3.0), (0.0, 0.0), (True, False))

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    plot_mesh(bounded, ax=axs[0])
    axs[0].set_title("which='both' (dual dashed)")
    plot_mesh(bounded, ax=axs[1], part="interior")
    axs[1].set_title("part='interior'")
    plot_mesh(bounded, ax=axs[2], part="boundary")
    axs[2].set_title("part='boundary'")
    save(fig, "post-mesh-parts.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    plot_mesh(bounded, ax=axs[0], which="primal", quadrature=2, tangents=True, normals=True)
    axs[0].set_title("primal edges: quadrature=2, tangents, normals")
    plot_mesh(periodic_x, ax=axs[1], which="both", entities=("edges",), labels="ijk", labels_on=("edges",))
    axs[1].set_title("periodic in x, labels='ijk' on edges")
    save(fig, "post-mesh-details.png")

    m3 = MeshData("m", 3, (3, 2, 2), (3.0, 2.0, 2.0), (0.0, 0.0, 0.0), (False, False, False))
    pl = plot_mesh(m3, which="both", off_screen=True)
    pl.window_size = (900, 700)
    pl.screenshot(OUT / "post-mesh-3d.png")
    pl.close()
    print("wrote", OUT / "post-mesh-3d.png")


def field_figures():
    try:
        import declib as dl

        dl.StagTopology
    except ImportError:
        print("DecLib++ is not built; skipping the field figures")
        return
    S, T = dl.Orientation.STRAIGHT, dl.Orientation.TWISTED
    tmp = Path(tempfile.mkdtemp())

    def mesh(n, N, bnd):
        topo = dl.StagTopology((N,) * n, boundary=bnd)
        return dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo))

    # 1D: primal and dual 0- and 1-forms on a bounded grid.
    M = mesh(1, 10, dl.Boundary.GHOSTED)
    f = lambda x: math.sin(2 * math.pi * x) + 0.5 * x  # noqa: E731
    with dl.CheckpointFile(tmp / "f1.h5", "w") as out:
        out.save(M, "mesh")
        out.save(M.space(0, S).from_function(f), "u_primal")
        out.save(M.space(0, T).from_function(f), "u_dual")
        out.save(M.space(1, S).from_function(f), "w_primal")
        out.save(M.space(1, T).from_function(f), "w_dual")
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
    for name in ("u_primal", "u_dual"):
        post.plot_1d(post.load_form(tmp / "f1.h5", name), ax=axs[0])
    for name in ("w_primal", "w_dual"):
        post.plot_1d(post.load_form(tmp / "f1.h5", name), ax=axs[1])
    axs[0].set_title("0-forms (style='line')")
    axs[1].set_title("1-form densities (style='stairs')")
    for ax in axs:
        ax.legend()
    save(fig, "post-fields-1d.png")

    # 2D: scalars and a vector field, bounded in x and periodic in y.
    M = mesh(2, 16, (dl.Boundary.GHOSTED, dl.Boundary.PERIODIC))
    g = lambda x, y: x * math.sin(2 * math.pi * y)  # noqa: E731
    u = lambda x, y: (-math.sin(2 * math.pi * y), 0.5 + x)  # noqa: E731
    with dl.CheckpointFile(tmp / "f2.h5", "w") as out:
        out.save(M, "mesh")
        out.save(M.space(0, S).from_function(g), "p")
        out.save(M.space(2, T).from_function(g), "rho")
        out.save(M.space(1, S).from_vector_field(u, kind=dl.FieldKind.ONE_FORM), "u")
    fig, axs = plt.subplots(1, 4, figsize=(21, 4.6), layout="constrained")
    post.plot_scalar_2d(post.load_form(tmp / "f2.h5", "p"), ax=axs[0])
    axs[0].set_title("primal 0-form")
    post.plot_scalar_2d(post.load_form(tmp / "f2.h5", "rho"), ax=axs[1])
    axs[1].set_title("dual 2-form (dual cells)")
    uu = post.load_form(tmp / "f2.h5", "u")
    post.plot_vector_2d(uu, kind="one_form", ax=axs[2], stride=1)
    axs[2].set_title("1-form, style='quiver'")
    post.plot_vector_2d(uu, kind="one_form", style="magnitude", arrows=True, stride=2, ax=axs[3])
    axs[3].set_title("style='magnitude', arrows=True")
    save(fig, "post-fields-2d.png")

    # 3D: slices of a 0-form and glyphs of a 2-form (flux vector).
    M = mesh(3, 12, dl.Boundary.GHOSTED)
    with dl.CheckpointFile(tmp / "f3.h5", "w") as out:
        out.save(M, "mesh")
        out.save(M.space(0, S).from_function(lambda x, y, z: math.sin(math.pi * x) * math.cos(math.pi * y) * z), "s")
        out.save(M.space(2, S).from_vector_field(lambda x, y, z: (0.5 - y, x - 0.5, 0.2),
                                                 kind=dl.FieldKind.N_MINUS_ONE_FORM), "F")
    for name, plot, kw in (("s", post.plot_scalar_3d, {"show_mesh": True}), ("F", post.plot_vector_3d, {"stride": 2})):
        pl = plot(post.load_form(tmp / "f3.h5", name), off_screen=True, **kw)
        pl.window_size = (800, 650)
        pl.screenshot(OUT / f"post-fields-3d-{name}.png")
        pl.close()
        print("wrote", OUT / f"post-fields-3d-{name}.png")


def main():
    mesh_figures()
    field_figures()


if __name__ == "__main__":
    main()
