"""One axis of the collocation star: the 1D operators of a periodic or bounded axis.

Bounded axes use the wall blocks of `tools/generate_sbp_star.py` (the tables of
`HighOrderVariant::Sbp`) on the `UniformPrimal` or `UniformDual` layout. Everything is in
wall units (reference spacing 1): N cells, vertices x (N + 1, or N on a periodic axis),
points c (the dual vertices; N + 2 with the two wall points, or N on a periodic axis).

    d    vertices -> primal edges            dt   points -> dual edges
    S    primal edge integrals -> points     St   dual edge integrals -> vertices   (Dc = S d, Dn = St dt)
    Hc   point norm                          Hn   vertex norm
    Ixc  vertex values -> points             Icx  point values -> vertices          (Hc Ixc = (Hn Icx)^T)
    B    boundary operator on points x vertices, Hc Dc + (Hn Dn)^T = B

On a periodic axis S = St = the deconvolution D ([-1, 26, -1]/24 at order 4), the norms
are 1 and the interpolations are the midpoint stencils. Order 2 (S = St = 1, two-point
averages) is there for comparison. NumPy only.
"""
import hashlib
import os
import pickle
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import generate_sbp_star as gen  # noqa: E402

DECONV = {2: np.array([1.0]), 4: np.array([-1, 26, -1]) / 24, 6: np.array([9, -116, 2134, -116, 9]) / 1920}
INTERP = {2: np.array([1, 1]) / 2, 4: gen.INTERP[4], 6: gen.INTERP[6]}


def _blocks():
    """The wall blocks of the generator; its search takes about a minute, so they are cached per user."""
    key = repr((gen.BLOCKS, gen.MIN_WEIGHT, gen.MIN_EIG_A, gen.RHO_SLACK, gen.RHO_N))
    name = "declib_sbp_blocks_" + hashlib.sha1(key.encode()).hexdigest()[:12] + ".pkl"
    path = os.path.join(tempfile.gettempdir(), name)
    if os.path.exists(path):
        with open(path, "rb") as f:
            gen._BLOCKS.update(pickle.load(f))
    else:
        for layout in gen.LAYOUTS:
            for order in gen.ORDERS:
                gen.find_block(order, layout)
        with open(path, "wb") as f:
            pickle.dump(dict(gen._BLOCKS), f)


def circulant(st, N, first):
    """N x N circulant with row j holding st at columns j + first, j + first + 1, ..."""
    M = np.zeros((N, N))
    for a, w in enumerate(st):
        M[np.arange(N), (np.arange(N) + first + a) % N] += w
    return M


class Axis:
    def __init__(self, N, order=4, kind="periodic"):
        self.N, self.order, self.kind = N, order, kind
        self.periodic = kind == "periodic"
        if self.periodic:
            r = len(DECONV[order]) // 2
            self.x = np.arange(N, dtype=float)
            self.c = np.arange(N) + 0.5
            self.length = float(N)
            self.d = circulant([-1, 1], N, 0)          # edge j = [x_j, x_j+1]
            self.dt = circulant([-1, 1], N, -1)        # dual edge j = [c_j-1, c_j], centred at x_j
            self.S = circulant(DECONV[order], N, -r)
            self.St = self.S.copy()
            self.Hc = np.ones(N)
            self.Hn = np.ones(N)
            ri = len(INTERP[order]) // 2
            self.Ixc = circulant(INTERP[order], N, -ri + 1)     # c_k between x_k and x_k+1
            self.Icx = circulant(INTERP[order], N, -ri)         # x_j between c_j-1 and c_j
            self.B = np.zeros((N, N))
            return
        if not gen._BLOCKS:
            _blocks()
        blk = gen.find_block(order, kind)
        self.blk = blk
        self.x, self.c = gen.positions(N, kind)
        self.length = self.x[-1]
        self.d = np.diff(np.eye(N + 1), axis=0)
        self.dt = np.diff(np.eye(N + 2), axis=0)
        _, self.Hc, self.Hn = gen.operators(N, order, blk)
        self.S = gen.factors(N, order, blk)[2]
        self.St = gen.dual_factor(N, order, blk)
        self.Ixc, self.Icx = gen.interpolations(N, order, kind)
        self.B = gen.boundary_operator(N)

    @property
    def nx(self):
        return len(self.x)

    @property
    def nc(self):
        return len(self.c)
