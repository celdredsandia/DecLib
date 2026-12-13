"""Figures of the reconstruction study from results/: the approximate dispersion
relation (spectral.txt) and the Jiang-Shu profiles (profile-p*-<spec>.txt).

Usage: python plot_study.py [results dir] [schemes] [suffix]
with schemes a comma-separated list of specs (default upwind,centered,weno3,weno5).
Writes spectral<suffix>.png and jiangshu-p1<suffix>.png, jiangshu-p10<suffix>.png
next to the results.
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Categorical slots in fixed order; the exact solution in neutral gray.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STYLES = ["-", "--", "-.", ":"] * 2
EXACT = "#9c9c9c"


def read_spectral(path):
    lines = [ln for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    header = lines[0].split()
    data = np.array([[float(v) for v in ln.split()] for ln in lines[1:]])
    cols = {name: data[:, i] for i, name in enumerate(header)}
    return cols


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)


def spectral(results, schemes, suffix=""):
    cols = read_spectral(results / "spectral.txt")
    phi = cols["phi"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.4), constrained_layout=True)
    a1.plot(phi, phi, color=EXACT, linewidth=1.5, label="exact")
    a2.plot(phi, 0 * phi, color=EXACT, linewidth=1.5, label="exact")
    for i, s in enumerate(schemes):
        if s + ":re" not in cols:  # not in this spectral run
            continue
        a1.plot(phi, cols[s + ":re"], color=COLORS[i], linestyle=STYLES[i], linewidth=2, label=s)
        a2.plot(phi, -cols[s + ":im"], color=COLORS[i], linestyle=STYLES[i], linewidth=2, label=s)
    a1.set(xlabel=r"$\varphi = k h$", ylabel=r"Re $\varphi'$", title="Dispersion")
    a2.set(xlabel=r"$\varphi = k h$", ylabel=r"$-$Im $\varphi'$", title="Dissipation")
    for a in (a1, a2):
        style(a)
    a1.legend(frameon=False, fontsize=8)
    fig.suptitle("Approximate dispersion relation of the face reconstructions (sine mode, N = 64)", fontsize=10)
    fig.savefig(results / f"spectral{suffix}.png", dpi=150)


def jiangshu(results, schemes, tag, suffix=""):
    fig, ax = plt.subplots(figsize=(8, 3.4), constrained_layout=True)
    drew_exact = False
    for i, s in enumerate(schemes):
        path = results / f"profile-{tag}-{s.replace(':', '-')}.txt"
        if not path.exists():
            continue
        d = np.loadtxt(path)
        if not drew_exact:
            ax.plot(d[:, 0], d[:, 2], color=EXACT, linewidth=1.5, label="exact")
            drew_exact = True
        ax.plot(d[:, 0], d[:, 1], color=COLORS[i], linestyle=STYLES[i], linewidth=1.5, label=s)
    periods = tag[1:]
    ax.set(xlabel="x", ylabel="cell average",
           title=f"Jiang-Shu combination after {periods} period(s), N = 200, SSP-RK3 at CFL 0.4")
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=min(len(schemes) + 1, 4), loc="upper center")
    ax.set_ylim(-0.45, 1.25)
    fig.savefig(results / f"jiangshu-{tag}{suffix}.png", dpi=150)


def main():
    here = pathlib.Path(__file__).resolve().parent
    results = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here / "results"
    schemes = (sys.argv[2] if len(sys.argv) > 2 else "upwind,centered,weno3,weno5").split(",")
    suffix = sys.argv[3] if len(sys.argv) > 3 else ""
    spectral(results, schemes, suffix)
    for tag in ("p1", "p10"):
        jiangshu(results, schemes, tag, suffix)


if __name__ == "__main__":
    main()
