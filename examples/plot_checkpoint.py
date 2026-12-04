"""Plotting: read the output of checkpoint.py with declib.post and plot it.

Loads the heat-equation series in heat.h5 (run checkpoint.py first), plots
the mesh, the last step of q and its gradient, prints norms, and writes an
animation of q. Needs only NumPy, h5py and matplotlib, not PETSc: the files
can be copied from a cluster and plotted on a laptop.
"""

import sys
from pathlib import Path

try:
    import matplotlib
except ImportError:
    print("matplotlib is not installed; nothing to do")
    sys.exit(0)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from declib import post  # noqa: E402

if not Path("heat.h5").exists():
    sys.exit("heat.h5 not found: run examples/checkpoint.py first")

print("forms in heat.h5:", ", ".join(post.list_forms("heat.h5")))
q = post.load_form("heat.h5", "q")            # every step, periodic plane dropped
grad = post.load_form("heat.h5", "grad_q")    # a saved vector proxy
print(f"q: degree {q.degree}, {q.num_steps} steps, t = {q.times[0]:.4g} ... {q.times[-1]:.4g}")
qmax, ql2 = post.norms(q, "max")[:, 0], post.norms(q, "l2")[:, 0]  # one row per step, one column per component
for t, a, b in zip(q.times, qmax, ql2):
    print(f"  t = {t:.5f}: max |q| = {a:.4f}, L2 norm = {b:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
post.plot_mesh(q.mesh, which="both", ax=axes[0])
axes[0].set_xlim(0, 0.25)
axes[0].set_ylim(0, 0.25)
axes[0].set_title("primal and dual mesh (corner)")
post.plot_scalar_2d(q, ax=axes[1])
axes[1].set_title(f"q at t = {q.times[-1]:.4g}")
post.plot_vector_2d(grad, ax=axes[2], stride=2)
axes[2].set_title("grad q")
fig.savefig("heat.png", dpi=100)
print("wrote heat.png")

out = post.animate("heat.h5", "q", "heat.gif", fps=2)  # colour limits fixed over all steps
print("wrote", out)
