#!/usr/bin/env python3
"""Generate the figures of the Post-processing and plotting page with declib.post itself.

Run from anywhere; PNG files are written next to this script:

    python3 docs/user-guide/figures/make_post_figures.py

Needs matplotlib and pyvista (python/requirements-post.txt); pyvista renders
off screen. Only the mesh figures need no DecLib++ build.
"""

from __future__ import annotations

import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2] / "python"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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


def main():
    mesh_figures()


if __name__ == "__main__":
    main()
