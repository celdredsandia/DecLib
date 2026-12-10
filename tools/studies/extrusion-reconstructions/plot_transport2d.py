"""Final fields of the 2D transport benchmarks (results/profiles2d/<case>-<spec>.txt,
written by `declib_extrusion_study transport2d ... <profile>`).

Usage: python plot_transport2d.py <results dir> <case> <schemes>
with case rotation or deform and schemes a comma-separated list of specs.
Writes transport2d-<case>.png next to the results: one panel per scheme,
the density after one period (the exact solution is the initial data) on a
single-hue scale, with the cells below -1e-6 or above 1 + 1e-6 outlined.
"""

import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    d = np.loadtxt(path)
    n = int(round(math.sqrt(len(d))))
    return d[:, 2].reshape(n, n)


def main():
    results = pathlib.Path(sys.argv[1])
    case = sys.argv[2]
    schemes = sys.argv[3].split(",")
    cols = 3
    rows = (len(schemes) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.1 * rows), squeeze=False)
    for ax, spec in zip(axes.flat, schemes):
        tag = spec.replace(":", "-").replace("/", "-")
        path = results / "profiles2d" / f"{case}-{tag}.txt"
        if not path.exists():
            ax.set_visible(False)
            continue
        v = load(path)
        ax.imshow(v, origin="lower", extent=(0, 1, 0, 1), cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        bad = (v < -1e-6) | (v > 1 + 1e-6)
        if bad.any():
            ax.contour(np.linspace(0, 1, v.shape[0]), np.linspace(0, 1, v.shape[1]), bad.astype(float), levels=[0.5],
                       colors="#ec4647", linewidths=0.6)
        ax.set_title(f"{spec}\nmin {v.min():.2e}, max {v.max():.3f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in list(axes.flat)[len(schemes):]:
        ax.set_visible(False)
    title = {"rotation": "Solid-body rotation, one revolution, 100 x 100",
             "deform": "Swirling deformation, T = 1.5, 100 x 100"}.get(case, case)
    fig.suptitle(title + " (red: outside [0, 1] by more than 1e-6)", fontsize=9)
    fig.tight_layout()
    fig.savefig(results / f"transport2d-{case}.png", dpi=110)


if __name__ == "__main__":
    main()
