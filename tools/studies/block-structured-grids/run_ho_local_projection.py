"""Do the one-sided high-order stars work with a local projection?

Same ring of two 1D blocks as run_ho_interface.py, DecLib's own star
matrices, blocks of N and 2N cells.  The codifferential of 1-forms goes
through the inverse star of 0-forms; compared are

  exact   (E^T star_b E)^-1                 the assembled star (= gluing)
  local   Q star_b^-1 Q^T                   block-local inverse stars, then the
                                            average of the two copies of each
                                            interface vertex, weighted by the
                                            row sums of the block stars

by the largest relative error of the eigenvalue pairs (pi m)^2, m = 1, 2, of
the Laplacian on 1-forms, and by the relative size of
Q star_b^-1 Q^T - (E^T star_b E)^-1 (zero when the local projection is the
star-orthogonal one)."""
import sys
import numpy as np
import scipy.linalg as la
from run_ho_interface import block_stars, D, options

rates = lambda e: "  ".join(f"{x:.2e}" + ("        " if i == 0 else f" ({np.log2(e[i - 1] / x):5.2f})") for i, x in enumerate(e))


def run(Na, Nb, opt, layout):
    S0a, S1a = block_stars(Na, 1.0, opt, layout); S0b, S1b = block_stars(Nb, 1.0, opt, layout)
    E = np.zeros((Na + Nb + 2, Na + Nb))
    for i in range(Na + 1):
        E[i, i % (Na + Nb)] = 1.0
    for i in range(Nb + 1):
        E[Na + 1 + i, (Na + i) % (Na + Nb)] = 1.0
    S0 = la.block_diag(S0a, S0b); S1 = la.block_diag(S1a, S1b)
    d = la.block_diag(D(Na), D(Nb)) @ E
    lam = np.diag(S0.sum(axis=1))
    Q = np.linalg.solve(E.T @ lam @ E, E.T @ lam)
    exact = np.linalg.inv(E.T @ S0 @ E); local = Q @ np.linalg.inv(S0) @ Q.T
    out = []
    for H in (exact, local):
        B = S1 @ d
        w = la.eigh(B @ H @ B.T, S1, eigvals_only=True); w = w[w > 1e-8]
        out.append(max(np.max(np.abs(w[:2] - np.pi ** 2)) / np.pi ** 2, np.max(np.abs(w[2:4] - 4 * np.pi ** 2)) / (4 * np.pi ** 2)))
    return out[0], out[1], np.abs(local - exact).max() / np.abs(exact).max()


if __name__ == "__main__":
    Ns = (12, 24, 48, 96)
    print(f"Blocks of N and 2N cells, N = {Ns}: eigenvalue error of the 1-form Laplacian (rate); last column: |local - exact| / |exact| of the inverse star at N = {Ns[-1]}")
    for name, order in (("diagonal", 2), ("pam", 4), ("full", 4), ("full", 6), ("sbp", 4), ("collocation", 4), ("mgd", 2), ("mgd", 4), ("mgd", 6)):
        print(f"\n{name}, order {order}")
        opt = options(name, order) if (name, order) != ("mgd", 2) else options("mgd", 2)
        for layout in ("uniform_primal", "uniform_dual", "shifted_dual", "shifted_both"):
            try:
                r = np.array([run(N, 2 * N, opt, layout) for N in Ns])
            except Exception as e:
                print(f"  {layout:15s} not available: {str(e).splitlines()[0][:80]}"); continue
            print(f"  {layout:15s} exact  " + rates(r[:, 0]))
            print(f"  {'':15s} local  " + rates(r[:, 1]) + f"   {r[-1, 2]:.1e}")
        sys.stdout.flush()
