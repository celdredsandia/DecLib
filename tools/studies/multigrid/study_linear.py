"""Convergence of multigrid cycles for the DEC model problems (see the plan, section C)."""
import sys, time
import numpy as np, scipy.sparse as sp
from dec2d import *

rng = np.random.default_rng(7)


def essential(A, cons):
    """Rows and columns of the constrained dofs replaced by the identity (as apply_essential does)."""
    if cons is None or len(cons) == 0:
        return A.tocsr()
    n = A.shape[0]
    free = np.ones(n); free[cons] = 0
    D = sp.diags(free)
    return (D @ A @ D + sp.diags(1 - free)).tocsr()


def mask_P(P, cons_f, cons_c):
    if cons_f is None or len(cons_f) == 0:
        return P
    ff = np.ones(P.shape[0]); ff[cons_f] = 0
    fc = np.ones(P.shape[1]); fc[cons_c] = 0
    return (sp.diags(ff) @ P @ sp.diags(fc)).tocsr()


def boundary_vertices(cx):
    return np.array([cx.v(i, j) for i in range(cx.ax.nv) for j in range(cx.ay.nv)
                     if (not cx.ax.periodic and i in (0, cx.ax.N)) or (not cx.ay.periodic and j in (0, cx.ay.N))], int)


def boundary_edges(cx):
    out = []
    if not cx.ay.periodic:
        out += [cx.ex(i, j) for i in range(cx.ax.ne) for j in (0, cx.ay.N)]
    if not cx.ax.periodic:
        out += [cx.ey(i, j) for i in (0, cx.ax.N) for j in range(cx.ay.ne)]
    return np.array(out, int)


def build(cxs, make_A, make_P, make_smooth, cons=None, galerkin=False, make_R=None, nu=(1, 1), gamma=1, null=None):
    """cons(cx) -> constrained dofs. make_P(fine cx) -> P. R = P^T unless make_R."""
    levels = []
    A = essential(make_A(cxs[0]), cons(cxs[0]) if cons else None)
    for l, cx in enumerate(cxs):
        L = {"A": A, "cx": cx}
        if l < len(cxs) - 1:
            P = mask_P(make_P(cx), cons(cx) if cons else None, cons(cxs[l + 1]) if cons else None)
            R = P.T.tocsr() if make_R is None else mask_P(make_R(cx), cons(cx) if cons else None,
                                                             cons(cxs[l + 1]) if cons else None).T.tocsr()
            L["P"], L["R"] = P, R
            L["smooth"] = make_smooth(cx, A)
            if galerkin:
                A = (R @ A @ P).tocsr()
                if cons:
                    c = cons(cxs[l + 1])
                    if len(c):
                        A = (A + sp.csr_matrix((np.ones(len(c)), (c, c)), shape=A.shape)).tocsr()
            else:
                A = essential(make_A(cxs[l + 1]), cons(cxs[l + 1]) if cons else None)
        levels.append(L)
    mg = Multigrid(levels, nu=nu, gamma=gamma)
    if null is not None:
        Q, _ = np.linalg.qr(null(cxs[0]))
        mg.project = lambda x: x - Q @ (Q.T @ x)
    return mg


def grids(N, periodic, Ly=1.0, semi=None):
    return hierarchy(Complex2D(Axis(N, periodic), Axis(N, periodic, Ly)), semi=semi)


def row(name, vals, fmt="{:.3f}"):
    print(f"  {name:58s}" + "  ".join(fmt.format(v) if isinstance(v, float) else str(v) for v in vals), flush=True)


NS = (32, 64, 128)

# ------------------------------------------------------------------ E1 0-forms
def A0(cx, s1=None):
    return (cx.d0.T @ (cx.star1 if s1 is None else s1(cx)) @ cx.d0).tocsr()


def e1():
    print("E1. 0-form Poisson d^T *1 d (vertex unknowns); factor per V-cycle at N =", NS)
    for label, per, cons in (("periodic", True, None), ("walls, essential", False, boundary_vertices),
                             ("walls, natural", False, None)):
        for sm_label, sm, nu in (("Jacobi(0.8) V(1,1)", lambda cx, A: Jacobi(A, 0.8), (1, 1)),
                                 ("Jacobi(0.8) V(2,2)", lambda cx, A: Jacobi(A, 0.8), (2, 2)),
                                 ("Chebyshev(2) V(1,1)", lambda cx, A: Chebyshev(A, 2), (1, 1)),
                                 ("Chebyshev(3) V(1,1)", lambda cx, A: Chebyshev(A, 3), (1, 1))):
            for gal in (False, True):
                f = [build(grids(N, per), A0, lambda cx: prolongation(cx, 0), sm, cons, gal, nu=nu,
                           null=None if cons else (lambda cx: np.ones((cx.n0, 1)))).factor() for N in NS]
                row(f"{label}; {sm_label}; {'Galerkin' if gal else 'rediscretized'}", f)
    for sm_label, sm in (("Jacobi(0.8)", lambda cx, A: Jacobi(A, 0.8)), ("Chebyshev(2)", lambda cx, A: Chebyshev(A, 2))):
        f = [build(grids(N, True), A0, lambda cx: prolongation(cx, 0, 4), sm, None, False,
                   null=lambda cx: np.ones((cx.n0, 1))).factor() for N in NS]
        row(f"periodic; {sm_label} V(1,1); cubic P, R = P^T; rediscretized", f)
        f = [build(grids(N, True), A0, lambda cx: prolongation(cx, 0, 4), sm, None, False,
                   make_R=lambda cx: prolongation(cx, 0), null=lambda cx: np.ones((cx.n0, 1))).factor() for N in NS]
        row(f"periodic; {sm_label} V(1,1); cubic P, R = linear^T; rediscretized", f)


# ------------------------------------------------- E2 cell-centred (dual 0-forms)
def Acc(cx):
    return (cx.d1 @ sp.diags(1.0 / cx.s1) @ cx.d1.T).tocsr()


def e2():
    print("E2. Cell-centred Poisson d *1^-1 d^T (dual 0-forms / n-forms); factor per V(1,1), Chebyshev(2), N =", NS)
    Pconst = lambda cx: restriction(cx, 2).T.tocsr()
    Plin = lambda cx: dual_prolongation(cx, 0)
    for per in (True, False):
        tag = "periodic" if per else "walls, zero natural data"
        for label, P, R, gal in (("P constant, R = P^T, rediscretized", Pconst, None, False),
                                 ("P constant, R = P^T, Galerkin", Pconst, None, True),
                                 ("P linear, R = constant^T, rediscretized", Plin, Pconst, False),
                                 ("P linear, R = P^T, rediscretized", Plin, None, False),
                                 ("P linear, R = P^T, Galerkin", Plin, None, True)):
            f = [build(grids(N, per), Acc, P, lambda cx, A: Chebyshev(A, 2), None, gal, make_R=R,
                       null=(lambda cx: np.ones((cx.n2, 1))) if per else None).factor() for N in NS]
            row(f"{tag}; {label}", f)


# --------------------------------------------------------- E3 curl-curl + mass
def A1(sigma):
    return lambda cx: (sigma * cx.star1 + cx.d1.T @ cx.star2 @ cx.d1).tocsr()


def cheb_patch(A, patches, degree=2, ratio=4.0):
    ps = PatchSmoother(A, patches, 1.0, None)
    return Chebyshev(A, degree, ratio, B=ps.additive)


def smoothers_1form(cons=None):
    def free_pot(cx):
        if cons is None:
            return None
        k = np.ones(cx.n0, bool); k[boundary_vertices(cx)] = False
        return np.nonzero(k)[0]
    return (("Jacobi(0.8)", lambda cx, A: Jacobi(A, 0.8)),
            ("Chebyshev(2) on Jacobi", lambda cx, A: Chebyshev(A, 2)),
            ("Hiptmair (Jacobi + potential Jacobi)", lambda cx, A: Hiptmair(A, cx.d0, keep_pot=free_pot(cx))),
            ("vertex star, additive, damping 1/2", lambda cx, A: PatchSmoother(A, vertex_star_edges(cx), 0.5, None)),
            ("vertex star, additive, damping 2/3", lambda cx, A: PatchSmoother(A, vertex_star_edges(cx), 2 / 3, None)),
            ("vertex star, Chebyshev(2) on the additive sum", lambda cx, A: cheb_patch(A, vertex_star_edges(cx))),
            ("vertex star, coloured multiplicative", lambda cx, A: PatchSmoother(A, vertex_star_edges(cx), 1.0, 2)))


def e3():
    print("E3. 1-forms, sigma *1 + d^T *2 d; factor per V(1,1) (>= 1: no convergence)")
    for per, cons, tag in ((True, None, "periodic"), (False, boundary_edges, "walls, essential"), (False, None, "walls, natural")):
        for sigma in (1.0, 1e-3, 1e-6):
            for name, sm in smoothers_1form(cons):
                if name.startswith(("Jacobi", "Cheb")) and sigma < 1:
                    continue
                Ns = NS if "mult" in name or "Hipt" in name else (32, 64)
                f = [build(grids(N, per), A1(sigma), lambda cx: prolongation(cx, 1), sm, cons).factor() for N in Ns]
                row(f"{tag}; sigma = {sigma:g}; {name}", f)
    print("  Galerkin instead of rediscretized, periodic, sigma = 1e-4:")
    for name, sm in smoothers_1form()[2:]:
        if "additive, damping" in name:
            continue
        f = [build(grids(N, True), A1(1e-4), lambda cx: prolongation(cx, 1), sm, None, True).factor() for N in (32, 64)]
        row(f"  {name}", f)
    print("  Krylov (CG, rtol 1e-8) iterations with one V(1,1), periodic, sigma = 1e-4:")
    for name, sm in smoothers_1form()[2:]:
        its = []
        for N in NS:
            mg = build(grids(N, True), A1(1e-4), lambda cx: prolongation(cx, 1), sm)
            b = rng.standard_normal(mg.levels[0]["A"].shape[0])
            its.append(mg.krylov(b, symmetric=True)[0])
        row(f"  {name}", its)


# ------------------------------------------------------- E4 Hodge Laplacian, k=1
def sample(cx, fn):
    """fn at the vertices, edge midpoints (x-edges then y-edges) and face centres."""
    ax, ay = cx.ax, cx.ay
    xe = (np.arange(ax.ne) + 0.5) * ax.h; xv = np.arange(ax.nv) * ax.h
    ye = (np.arange(ay.ne) + 0.5) * ay.h; yv = np.arange(ay.nv) * ay.h
    g = lambda x, y: fn(*np.meshgrid(x, y, indexing="ij")).ravel()
    return g(xv, yv), np.concatenate([g(xe, yv), g(xv, ye)]), g(xe, ye)


def stars(cx, kind):
    """Stars of the test materials: none; 'conformal' (a smooth conformal factor a: *0 a^2, *2 / a^2, the
    stars of an orthogonal map with equal scale factors); 'smooth' and 'jump' weight the 1-form star only."""
    s0, s1, s2 = cx.s0, cx.s1, cx.s2
    if kind == "conformal":
        a0, _, a2 = sample(cx, lambda x, y: 1 + 0.5 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y))
        return s0 * a0**2, s1, s2 / a2**2
    if kind == "smooth":
        return s0, s1 * sample(cx, lambda x, y: 1 + 0.9 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y))[1], s2
    if kind == "jump":
        return s0, s1 * sample(cx, lambda x, y: np.where((abs(x - 0.5) < 0.2501) & (abs(y - 0.5) < 0.2501), 100.0, 1.0))[1], s2
    return s0, s1, s2


def L1(kind=None, shift=1.0):
    """Hodge Laplacian of 1-forms in symmetric (eliminated) form, plus shift times the mass."""
    def make(cx):
        s0, s1, s2 = (sp.diags(s) for s in stars(cx, kind))
        return (cx.d1.T @ s2 @ cx.d1 + s1 @ cx.d0 @ sp.diags(1 / s0.diagonal()) @ cx.d0.T @ s1 + shift * s1).tocsr()
    return make


def L1mixed(kind=None, shift=1.0):
    """The same problem in mixed form on (sigma, u), sigma = delta u a 0-form."""
    def make(cx):
        s0, s1, s2 = (sp.diags(s) for s in stars(cx, kind))
        return sp.bmat([[-s0, cx.d0.T @ s1], [s1 @ cx.d0, cx.d1.T @ s2 @ cx.d1 + shift * s1]]).tocsr()
    return make


def vertex_star_mixed(cx):
    """The vertex and the edges that touch it: dofs of (sigma, u) in the star of a vertex."""
    return [((i, j), np.concatenate([[cx.v(i, j)], cx.n0 + idx])) for ((i, j), idx) in vertex_star_edges(cx)]


def e4():
    print("E4. Hodge Laplacian of 1-forms plus the mass (nonsingular), periodic; factor per V(1,1) at N = 24, 48, 96")
    cheb = lambda cx, A: Chebyshev(A, 2)
    star9 = lambda cx, A: PatchSmoother(A, vertex_star_edges(cx), 1.0, 3)
    Ns = (24, 48, 96)
    print("  eliminated form d^T *2 d + *1 d *0^-1 d^T *1:")
    for kind in (None, "conformal", "smooth", "jump"):
        for name, sm in (("Chebyshev(2) on Jacobi", cheb), ("vertex star, coloured multiplicative", star9)):
            for order in (2, 4):
                for gal in (False, True):
                    if name.startswith("vertex") and (order == 4 or kind in (None, "conformal")):
                        continue
                    f = [build(grids(N, True), L1(kind), lambda cx: prolongation(cx, 1, order), sm, galerkin=gal).factor() for N in Ns]
                    row(f"  material {kind or 'none'}; {name}; P order {order}; {'Galerkin' if gal else 'rediscretized'}", f)
    print("  mixed form on (sigma, u), vertex-star patches (the vertex and its edges), coloured multiplicative;")
    print("  GMRES iterations (rtol 1e-8) with one V(1,1):")
    P = lambda cx: sp.block_diag([prolongation(cx, 0), prolongation(cx, 1)]).tocsr()
    for kind in (None, "conformal", "smooth", "jump"):
        for gal in (False, True):
            its = []
            for N in Ns:
                mg = build(grids(N, True), L1mixed(kind), P, lambda cx, A: PatchSmoother(A, vertex_star_mixed(cx), 1.0, 2), galerkin=gal)
                b = rng.standard_normal(mg.levels[0]["A"].shape[0])
                k, res = mg.krylov(b, maxiter=100)
                its.append(k if res < 1e-6 else f">{k}")
            row(f"  material {kind or 'none'}; {'Galerkin' if gal else 'rediscretized'}", its)
    cx = Complex2D(Axis(8, True), Axis(8, True))
    A = L1(None, 0.0)(cx)
    lap = sp.kron(cx.ax.D().T @ cx.ax.D(), cx.ay.Iv()) + sp.kron(cx.ax.Iv(), cx.ay.D().T @ cx.ay.D())
    print("  uniform grid: the x-edge block is the 5-point Laplacian, the off-diagonal block vanishes:",
          abs(A[:cx.nx, :cx.nx] - lap / cx.ax.h**2).max(), abs(A[:cx.nx, cx.nx:]).max() if A[:cx.nx, cx.nx:].nnz else 0.0)


# ------------------------------------------------------------------ E5 saddle
def perp(cx):
    """A skew average of the other component (Coriolis-like), periodic grids."""
    rows, cols = [], []
    for i in range(cx.ax.ne):
        for j in range(cx.ay.nv):
            for (k, l) in ((i, j), (i + 1, j), (i, j - 1), (i + 1, j - 1)):
                rows.append(cx.ex(i, j)); cols.append(cx.ey(k, l) - cx.nx)
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(cx.nx, cx.ny))
    return sp.bmat([[None, -0.25 * A], [0.25 * A.T, None]]).tocsr()


def K(c, eps, N0):
    """Implicit midpoint of the linear rotating shallow water equations on (flux F, mass m).

    a = dt/2 fixed by the wave Courant number c on the finest grid (N0 cells)."""
    a = c / N0
    def make(cx):
        M = cx.star1 if eps == 0 else cx.star1 @ (sp.identity(cx.n1) + eps * perp(cx))
        return sp.bmat([[M, -a * cx.d1.T @ cx.star2], [a * cx.star2 @ cx.d1, cx.star2]]).tocsr()
    return make


def e5(Ns=(32, 64)):
    print("E5. Saddle point system of the implicit midpoint rule, linear rotating shallow water, periodic;")
    print("    GMRES iterations (rtol 1e-8) with one V(1,1); c = wave Courant number of dt/2, eps = f dt/2; N =", Ns)
    P = lambda cx: sp.block_diag([prolongation(cx, 1), prolongation(cx, 2)]).tocsr()
    cellp = lambda cx: cell_patches(cx, cx.n1)
    starp = lambda cx: vertex_star_edges_faces(cx, cx.n1)
    sms = (("cell (Vanka) patch, additive, damping 1/2", lambda cx, A: PatchSmoother(A, cellp(cx), 0.5, None)),
           ("cell (Vanka) patch, coloured multiplicative", lambda cx, A: PatchSmoother(A, cellp(cx), 1.0, 2)),
           ("vertex star (edges + cells), additive, damping 1/2", lambda cx, A: PatchSmoother(A, starp(cx), 0.5, None)),
           ("vertex star (edges + cells), coloured multiplicative", lambda cx, A: PatchSmoother(A, starp(cx), 1.0, 2)),
           ("point Jacobi(0.8)", lambda cx, A: Jacobi(A, 0.8)))
    for eps in (0.0, 0.5):
        for c in (1.0, 8.0, 64.0):
            for name, sm in sms:
                its = []
                for N in Ns:
                    mg = build(grids(N, True), K(c, eps, N), P, sm)
                    b = rng.standard_normal(mg.levels[0]["A"].shape[0])
                    k, res = mg.krylov(b, maxiter=60)
                    its.append(k if res < 1e-6 else f">{k}")
                row(f"eps = {eps:g}; c = {c:g}; {name}", its)


def e5b(Ns=(32, 64, 128)):
    print("E5b. The same step with the mass eliminated through its conservation law: sigma *1 (1 + eps Q) + d^T *2 d on the")
    print("     flux, sigma = 1/a^2; Krylov iterations with one V(1,1): vertex star coloured multiplicative / Hiptmair; N =", Ns)
    for eps in (0.0, 0.5):
        for c in (1.0, 8.0, 64.0):
            its, its2 = [], []
            for N in Ns:
                a = c / N
                def mk(cx):
                    M = cx.star1 if eps == 0 else cx.star1 @ (sp.identity(cx.n1) + eps * perp(cx))
                    return (M / a**2 + cx.d1.T @ cx.star2 @ cx.d1).tocsr()
                mg = build(grids(N, True), mk, lambda cx: prolongation(cx, 1), lambda cx, A: PatchSmoother(A, vertex_star_edges(cx), 1.0, 2))
                b = rng.standard_normal(mg.levels[0]["A"].shape[0]); its.append(mg.krylov(b, symmetric=(eps == 0))[0])
                mg = build(grids(N, True), mk, lambda cx: prolongation(cx, 1), lambda cx, A: Hiptmair(A, cx.d0))
                its2.append(mg.krylov(b, symmetric=(eps == 0))[0])
            row(f"eps = {eps:g}; c = {c:g}", [f"{i}/{j}" for i, j in zip(its, its2)])


# -------------------------------------------------------------- E6 high order
def star1_ho(cx, order):
    """Tensor-product high-order star of 1-forms on a periodic uniform grid: deconvolution of the cell
    average along the edge, convolution of the point value across (PAM-like stencils)."""
    def circ(n, st):
        m = len(st) // 2
        return sum(st[m + k] * sp.diags([np.ones(n)], [0]).tocsr()[:, (np.arange(n) + k) % n] for k in range(-m, m + 1))
    if order == 4:
        dec, con = np.array([-1, 26, -1]) / 24, np.array([1, 22, 1]) / 24
    else:
        dec, con = np.array([9, -116, 2134, -116, 9]) / 1920, np.array([-17, 308, 5178, 308, -17]) / 5760
    nx, ny = cx.ax.N, cx.ay.N
    Sx = sp.kron(circ(nx, dec), circ(ny, con)); Sy = sp.kron(circ(nx, con), circ(ny, dec))
    return (cx.star1 @ sp.block_diag([Sx, Sy])).tocsr()


def e6():
    print("E6. High-order star in d^T *1 d (0-forms, periodic): low-order multigrid as the preconditioner")
    for order in (4, 6):
        its_lo, its_ho, cond = [], [], []
        for N in NS:
            cxs = grids(N, True)
            Aho = A0(cxs[0], lambda cx: star1_ho(cx, order))
            mg = build(cxs, A0, lambda cx: prolongation(cx, 0), lambda cx, A: Chebyshev(A, 2))
            b = rng.standard_normal(cxs[0].n0); b -= b.mean()
            its_lo.append(mg.krylov(b, symmetric=True)[0])
            mg.levels[0]["A_lo"] = mg.levels[0]["A"]
            import scipy.sparse.linalg as spla
            M = spla.LinearOperator(Aho.shape, matvec=lambda r: mg.cycle(r))
            cnt = [0]
            x, info = spla.cg(Aho, b, rtol=1e-8, M=M, callback=lambda _: cnt.__setitem__(0, cnt[0] + 1))
            its_ho.append(cnt[0])
            # defect correction: high-order residual, low-order V-cycle
            x = rng.standard_normal(cxs[0].n0); x -= x.mean(); rates = []
            for it in range(20):
                r0 = np.linalg.norm(Aho @ x)
                x = x - mg.cycle(Aho @ x); x -= x.mean()
                rates.append(np.linalg.norm(Aho @ x) / r0); x /= np.linalg.norm(x)
            cond.append(float(np.exp(np.mean(np.log(rates[10:])))))
        row(f"order {order}: CG its on the low-order operator / on the high-order operator, same V(1,1)",
            [f"{a}/{b}" for a, b in zip(its_lo, its_ho)])
        row(f"order {order}: factor of the defect correction x -= V_lo(A_ho x)", cond)
        # multigrid on the high-order operator itself (rediscretized high-order coarse operators, Chebyshev)
        f = [build(grids(N, True), lambda cx: A0(cx, lambda c: star1_ho(c, order)) if cx.ax.N >= 8 else A0(cx),
                   lambda cx: prolongation(cx, 0), lambda cx, A: Chebyshev(A, 2), null=lambda cx: np.ones((cx.n0, 1))).factor() for N in NS]
        row(f"order {order}: V(1,1) on the high-order operator, linear P", f)
        f = [build(grids(N, True), lambda cx: A0(cx, lambda c: star1_ho(c, order)) if cx.ax.N >= 8 else A0(cx),
                   lambda cx: prolongation(cx, 0, 4), lambda cx, A: Chebyshev(A, 2), null=lambda cx: np.ones((cx.n0, 1))).factor() for N in NS]
        row(f"order {order}: V(1,1) on the high-order operator, cubic P", f)


# -------------------------------------------------------------- E7 anisotropy
def e7():
    print("E7. Anisotropic cells (hx / hy = rho), 0-form Poisson, Chebyshev(2) V(2,2); N = 32, 64")
    for rho in (1, 4, 16, 64):
        f = [build(grids(N, True, 1.0 / rho), A0, lambda cx: prolongation(cx, 0), lambda cx, A: Chebyshev(A, 2), nu=(2, 2),
                   null=lambda cx: np.ones((cx.n0, 1))).factor() for N in (32, 64)]
        g = [build(grids(N, True, 1.0 / rho, semi="y"), A0, lambda cx: prolongation(cx, 0, semi="y"),
                   lambda cx, A: Chebyshev(A, 2), nu=(2, 2), null=lambda cx: np.ones((cx.n0, 1))).factor() for N in (32, 64)]
        row(f"rho = {rho}: full coarsening / coarsening only along the short direction",
            [f"{a:.3f}/{b:.3f}" for a, b in zip(f, g)])


if __name__ == "__main__":
    which = sys.argv[1:] or ["e1", "e2", "e3", "e4", "e5", "e6", "e7"]
    for w in which:
        t = time.time()
        globals()[w]()
        print(f"  [{w}: {time.time() - t:.0f} s]\n", flush=True)
