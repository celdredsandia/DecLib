"""Cost of the star-orthogonal projection on the cubed sphere: the inverse of
the assembled star E^T star_b E, by conjugate gradients preconditioned with
block-local inverse stars and the local projection, Q star_b^-1 Q^T."""
import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
from run_cubed_sphere import glued

print("cubed sphere, Whitney stars: condition number of (Q star_b^-1 Q^T)(E^T star_b E), and of the Jacobi-preconditioned assembled star")
for N in (4, 8, 16):
    blk, E, Sb, db, Sg, d0, d1 = glued(N)
    out = []
    for k in (0, 1):
        Ek = E[k]; S = Sb[k].toarray()
        lam = sp.diags(Sb[k].diagonal())
        Q = (sp.diags(1.0 / (Ek.T @ lam @ Ek).diagonal()) @ Ek.T @ lam).toarray()
        Minv = Q @ np.linalg.solve(S, Q.T)
        A = Sg[k].toarray()
        w = np.sort(la.eigvals(Minv @ A).real)
        dj = 1.0 / np.sqrt(np.diag(A)); wj = la.eigvalsh(dj[:, None] * A * dj[None, :])
        out.append(f"k = {k}: {w[-1] / w[0]:.2f} (Jacobi {wj[-1] / wj[0]:.2f})")
    print(f"  N = {N:2d}   " + "   ".join(out))
