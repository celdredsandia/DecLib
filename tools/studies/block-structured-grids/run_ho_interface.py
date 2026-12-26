"""High-order Hodge stars at a block interface, with DecLib's own star matrices.

A ring of length 2 made of two bounded 1D blocks (N cells each, or N and 2N).
One-sided: each block's star with its wall closure, glued (E^T star_b E).
Across the interface: the periodic star of the merged grid (equal spacings).
Reported: the largest relative error of the eigenvalue pair (pi m)^2, m = 1, 2,
of the Laplacian on 0-forms (both phases, so that no mode hides from the
interfaces), and its rate.

Run with DecLib's Python package on the path (see declib_env.sh)."""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
import declib as dl

S = dl.Orientation.STRAIGHT


def mat(A):
    ia, ja, a = A.getValuesCSR()
    return sp.csr_matrix((a, ja, ia), shape=A.getSize()).toarray()


def block_stars(N, length, opt, layout, periodic=False, width=3):
    topo = dl.StagTopology((N,), boundary=dl.Boundary.PERIODIC if periodic else dl.Boundary.GHOSTED, stencil_width=width)
    geom = dl.RectilinearGeometry(topo, lengths=(length,), layout=None if periodic else (layout,))
    M = dl.DiscreteManifold(topo, geom)
    out = []
    for k in (0, 1):
        out.append(mat(dl.HodgeStar(M.space(k, S), opt).assemble("aij")))
    return out


def D(N, periodic=False):
    nv = N if periodic else N + 1
    d = np.zeros((N, nv))
    for i in range(N):
        d[i, i] = -1.0; d[i, (i + 1) % nv] = 1.0
    return d


def eig_error(K, M):
    w = la.eigh(K, M, eigvals_only=True)
    w = w[w > 1e-8]
    return max(np.max(np.abs(w[:2] - np.pi ** 2)) / np.pi ** 2, np.max(np.abs(w[2:4] - 4 * np.pi ** 2)) / (4 * np.pi ** 2))


def one_sided(Na, Nb, opt, layout):
    S0a, S1a = block_stars(Na, 1.0, opt, layout); S0b, S1b = block_stars(Nb, 1.0, opt, layout)
    E = np.zeros((Na + Nb + 2, Na + Nb))
    for i in range(Na + 1):
        E[i, i % (Na + Nb)] = 1.0                     # block a: vertices 0 .. Na
    for i in range(Nb + 1):
        E[Na + 1 + i, (Na + i) % (Na + Nb)] = 1.0     # block b: vertices Na .. Na + Nb = 0
    d = la.block_diag(D(Na), D(Nb)) @ E
    S0 = E.T @ la.block_diag(S0a, S0b) @ E; S1 = la.block_diag(S1a, S1b)
    return eig_error(d.T @ S1 @ d, S0)


def across(N, opt):
    S0, S1 = block_stars(2 * N, 2.0, opt, None, periodic=True)
    d = D(2 * N, periodic=True)
    return eig_error(d.T @ S1 @ d, S0)


def options(name, order):
    P = (dl.Complex.PRIMAL,) * 4
    if name == "diagonal":
        return dl.HodgeOptions()
    if name in ("pam", "full", "sbp"):
        o = dl.HodgeOptions.high_order(order, {"pam": dl.HighOrderVariant.PAM, "full": dl.HighOrderVariant.FULL, "sbp": dl.HighOrderVariant.SBP}[name])
    elif name == "mgd":
        o = dl.HodgeOptions.mgd(order)
    elif name == "collocation":
        o = dl.HodgeOptions.collocation(order, dl.CollocationVariant.MASS)
    o.sparse_from = P
    return o


if __name__ == "__main__":
    rates = lambda e: "  ".join(f"{x:.2e}" + ("        " if i == 0 else f" ({np.log2(e[i - 1] / x):5.2f})") for i, x in enumerate(e))
    Ns = (12, 24, 48, 96)
    print(f"Largest relative error of the eigenvalue pairs (pi m)^2, m = 1, 2; N = {Ns} cells in block a (rate)")
    for name, order in (("diagonal", 2), ("pam", 4), ("full", 4), ("full", 6), ("sbp", 4), ("mgd", 4), ("mgd", 6), ("collocation", 4)):
        print(f"\n{name}, order {order}")
        opt = options(name, order)
        try:
            print(f"  across the interface (periodic star of the merged grid)   " + rates([across(N, opt) for N in Ns]))
        except Exception as e:
            print("  across: not available:", str(e).splitlines()[0][:100])
        for layout in ("uniform_primal", "uniform_dual", "shifted_dual", "shifted_both"):
            for ratio in (1, 2):
                try:
                    e = [one_sided(N, ratio * N, opt, layout) for N in Ns]
                    print(f"  one-sided, {layout:15s} blocks N and {'N ' if ratio == 1 else '2N'}              " + rates(e))
                except Exception as e:
                    print(f"  one-sided, {layout:15s}: not available:", str(e).splitlines()[0][:100])
        sys.stdout.flush()
