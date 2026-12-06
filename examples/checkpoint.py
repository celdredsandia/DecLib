"""Checkpointing: save a time series, restart from it, and write plotting output.

Runs the heat equation q_t = lap q with explicit Euler on the periodic unit
square, saves q and the vector proxy of its gradient every 10 steps to
heat.h5, restarts from the last saved step in append mode, and writes
heat.xmf for ParaView or VisIt. Needs DecLib++ built with HDF5.
"""

import math
import sys

import declib as dl

if not dl.CheckpointFile.available():
    print("DecLib++ was built without HDF5; nothing to do")
    sys.exit(0)

S, T = dl.Orientation.STRAIGHT, dl.Orientation.TWISTED


def laplacian(M):
    V0, V1, tV1 = M.space(0, S), M.space(1, S), M.space(1, T)
    d0 = dl.ExteriorDerivative(V0)
    return d0, dl.inverse(dl.HodgeStar(V0)) @ dl.ExteriorDerivative(tV1) @ dl.HodgeStar(V1) @ d0


def advance(q, lap, dt, steps):
    for _ in range(steps):
        dq = lap(q)
        dq *= dt
        q += dq


def save_step(f, q, d0, t):
    with f.step(t):
        f.save(q, "q")
        f.save(dl.reconstruct_proxy(d0(q), dl.FieldKind.ONE_FORM), "grad_q")


# First run: 30 steps, saved every 10.
topo = dl.StagTopology((32, 32))
M = dl.DiscreteManifold(topo, dl.RectilinearGeometry(topo, lengths=(1.0, 1.0)))
d0, lap = laplacian(M)
q = M.space(0, S).from_function(lambda x, y: math.cos(2 * math.pi * x) * math.cos(2 * math.pi * y))
dt = 0.2 * (1 / 32) ** 2
with dl.CheckpointFile("heat.h5", "w") as f:
    f.save(M, "mesh")
    save_step(f, q, d0, 0.0)
    for n in range(1, 4):
        advance(q, lap, dt, 10)
        save_step(f, q, d0, 10 * n * dt)

# Restart: rebuild the mesh from the file, load the last step and continue.
with dl.CheckpointFile("heat.h5", "a") as f:
    M2 = f.load_manifold("mesh")
    d0, lap = laplacian(M2)
    q2 = f.load(M2.space(0, S), "q")
    t = f.times("q")[-1]
    assert abs(q2.vec.norm() - q.vec.norm()) < 1e-12 * q.vec.norm()
    for n in range(1, 3):
        advance(q2, lap, dt, 10)
        save_step(f, q2, d0, t + 10 * n * dt)
    f.write_xdmf("heat.xmf")
    steps, t_end = f.steps("q"), f.times("q")[-1]

# Each Fourier mode decays like exp(-8 pi^2 t).
decay = q2.norm("max") / math.exp(-8 * math.pi**2 * t_end)
print(f"{steps} steps saved to heat.h5 (t = {t_end:.4f}); max q / exp(-8 pi^2 t) = {decay:.4f}")
print("open heat.xmf in ParaView or VisIt")
if abs(decay - 1) > 0.02:
    sys.exit("unexpected decay")
