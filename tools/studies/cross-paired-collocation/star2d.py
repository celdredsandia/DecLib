"""2D periodic non-orthogonal map: a 4th-order metric-averaged-type star for 1-forms.

Reference torus (s,t) in [0,1)^2, uniform N x N grid, map
    x = s + sigma t + a p(s,t),   y = t + a q(s,t)
(sigma = global shear, a = smooth distortion). Physical fields are periodic in
(xi, eta) = (x - sigma y, y).

Cochains are true integrals of the pulled-back forms:
  primal 1: c1[i,j] = int alpha_1 ds over the s-edge at (i+1/2, j)
            c2[i,j] = int alpha_2 dt over the t-edge at (i, j+1/2)
  dual   1: f1[i,j] = int (kappa alpha)^1 dt over the dual edge crossing (i+1/2, j)
            f2[i,j] = int (kappa alpha)^2 ds over the dual edge crossing (i, j+1/2)
with kappa = sqrt(g) g^{-1} (orientation signs left out).

Star (order 4):   S = A_perp  T  D_par ,   M = P^T S = D_par^T T D_par
  D_par : deconvolution [-1,26,-1]/24 along the axis the primal edge spans
  T     : symmetric point stencil for kappa (metric-averaged type), two versions
          'ma'  : kappa_aa at the edge's own point, cross terms as the mean of
                  "multiply then interpolate" and "interpolate then multiply"
          'col' : (E1^T kappa E1 + E2^T kappa E2)/2 with both components
                  collocated at the s-edge points (E1) and at the t-edge points (E2)
  A_perp: exact inverse of the deconvolution along the axis the dual edge spans
          ('cross'), or the sparse average [1,22,1]/24 ('sparse')
  P     : D_s D_t for both blocks, metric-free.
Order 2 uses D = A = 1 and two-point averages (the metric-averaged star itself, up
to where kappa is sampled).
NumPy only.
"""
import sys
import numpy as np

TWO_PI = 2 * np.pi
GL_X, GL_W = np.polynomial.legendre.leggauss(12)


# ---------------------------------------------------------------- geometry
class Map:
    """x = s + sigma t + a p, y = t + a q; m = wavenumber of the distortion (amplitude a/m)."""

    def __init__(self, sigma=0.0, a=0.0, m=1):
        self.sigma, self.a, self.m = sigma, a, m

    def jac(self, s, t):
        a, sg = self.a, self.sigma
        w = TWO_PI * self.m
        cs, sn = np.cos, np.sin
        # p = (sin(w s) cos(w t) + 0.5 sin(w t)) / w
        # q = (0.8 cos(w s) sin(w t) + 0.5 sin(w s)) / w
        xs = 1 + a * cs(w * s) * cs(w * t)
        xt = sg + a * (-sn(w * s) * sn(w * t) + 0.5 * cs(w * t))
        ys = a * (-0.8 * sn(w * s) * sn(w * t) + 0.5 * cs(w * s))
        yt = 1 + a * 0.8 * cs(w * s) * cs(w * t)
        return xs, xt, ys, yt

    def xieta(self, s, t):
        a = self.a
        w = TWO_PI * self.m
        p = (np.sin(w * s) * np.cos(w * t) + 0.5 * np.sin(w * t)) / w
        q = (0.8 * np.cos(w * s) * np.sin(w * t) + 0.5 * np.sin(w * s)) / w
        y = t + a * q
        x = s + self.sigma * t + a * p
        return x - self.sigma * y, y

    def kappa(self, s, t):
        xs, xt, ys, yt = self.jac(s, t)
        det = xs * yt - xt * ys
        return (xt**2 + yt**2) / det, -(xs * xt + ys * yt) / det, (xs**2 + ys**2) / det, det


# ---------------------------------------------------------------- fields
def field_AB(xi, eta):
    A = np.cos(TWO_PI * xi) * np.sin(TWO_PI * eta) + 0.5 + 0.3 * np.sin(TWO_PI * (xi + eta))
    B = np.sin(TWO_PI * xi) + 0.4 * np.cos(TWO_PI * (xi - 2 * eta)) - 0.2
    return A, B


def field_AB2(xi, eta):
    A = np.sin(TWO_PI * (2 * xi - eta)) + 0.3
    B = np.cos(TWO_PI * xi) * np.cos(TWO_PI * eta) + 0.6 * np.sin(TWO_PI * eta) + 0.1
    return A, B


def cochains(mp, n, fld):
    """True primal and dual 1-cochains of A dx + B dy and of its Hodge dual."""
    h = 1.0 / n
    i = np.arange(n)[:, None, None] * h
    j = np.arange(n)[None, :, None] * h
    q = (GL_X[None, None, :] + 1) * h / 2      # in [0, h]
    w = GL_W[None, None, :] * h / 2

    def integ(s, t, kind):
        s, t = np.broadcast_arrays(s, t)
        xs, xt, ys, yt = mp.jac(s, t)
        A, B = fld(*mp.xieta(s, t))
        g = {"a1": A * xs + B * ys, "a2": A * xt + B * yt,
             "f1": A * yt - B * xt, "f2": -A * ys + B * xs}[kind]
        return np.sum(g * w, axis=-1)

    c1 = integ(i + q, j + 0 * q, "a1")
    c2 = integ(i + 0 * q, j + q, "a2")
    f1 = integ(i + h / 2 + 0 * q, j - h / 2 + q, "f1")
    f2 = integ(i - h / 2 + q, j + h / 2 + 0 * q, "f2")
    return (c1, c2), (f1, f2)


# ---------------------------------------------------------------- 1D stencils on axes -2 (s), -1 (t)
def R(f, k, ax):
    return np.roll(f, k, axis=ax)


class Ops:
    def __init__(self, mp, n, order=4, version="ma", perp="cross"):
        self.n, self.order, self.version, self.perp = n, order, version, perp
        h = 1.0 / n
        self.h = h
        I, J = np.meshgrid(np.arange(n) * h, np.arange(n) * h, indexing="ij")
        self.k1 = mp.kappa(I + h / 2, J)          # at s-edge points
        self.k2 = mp.kappa(I, J + h / 2)          # at t-edge points
        self.detv = mp.kappa(I, J)[3]             # vertices
        self.detc = mp.kappa(I + h / 2, J + h / 2)[3]
        kk = np.arange(n)
        self.dsym = (26 - 2 * np.cos(TWO_PI * kk / n)) / 24

    # deconvolution, its inverse, sparse average
    def D(self, f, ax):
        if self.order == 2:
            return f
        return (26 * f - R(f, 1, ax) - R(f, -1, ax)) / 24

    def Dinv(self, f, ax):
        if self.order == 2:
            return f
        sym = self.dsym if ax == -1 else self.dsym[:, None]
        return np.real(np.fft.ifft(np.fft.fft(f, axis=ax) / sym, axis=ax))

    def C(self, f, ax):
        if self.order == 2:
            return f
        return (22 * f + R(f, 1, ax) + R(f, -1, ax)) / 24

    def A(self, f, ax):
        return self.Dinv(f, ax) if self.perp == "cross" else self.C(f, ax)

    # interpolation index -> index + 1/2 and its transpose
    def Ip(self, f, ax):
        if self.order == 2:
            return (f + R(f, -1, ax)) / 2
        return (-R(f, 1, ax) + 9 * f + 9 * R(f, -1, ax) - R(f, -2, ax)) / 16

    def Im(self, g, ax):
        if self.order == 2:
            return (g + R(g, 1, ax)) / 2
        return (-R(g, 2, ax) + 9 * R(g, 1, ax) + 9 * g - R(g, -1, ax)) / 16

    def I21(self, f):    # t-edge points -> s-edge points
        return self.Ip(self.Im(f, -1), -2)

    def I12(self, f):    # s-edge points -> t-edge points
        return self.Im(self.Ip(f, -1), -2)

    def T(self, a1, a2):
        k11a, k12a, k22a, _ = self.k1
        k11b, k12b, k22b, _ = self.k2
        if self.version == "ma":
            b1 = k11a * a1 + 0.5 * (k12a * self.I21(a2) + self.I21(k12b * a2))
            b2 = k22b * a2 + 0.5 * (k12b * self.I12(a1) + self.I12(k12a * a1))
        else:
            e2 = self.I21(a2)
            e1 = self.I12(a1)
            b1 = 0.5 * (k11a * a1 + k12a * e2 + self.I21(k11b * e1 + k12b * a2))
            b2 = 0.5 * (self.I12(k12a * a1 + k22a * e2) + k12b * e1 + k22b * a2)
        return b1, b2

    def star(self, c1, c2):
        b1, b2 = self.T(self.D(c1, -2), self.D(c2, -1))
        return self.A(b1, -1), self.A(b2, -2)

    def mass1(self, c1, c2):
        b1, b2 = self.T(self.D(c1, -2), self.D(c2, -1))
        return self.D(b1, -2), self.D(b2, -1)

    def pair(self, c1, c2):           # P^T applied to a dual cochain
        return self.D(self.D(c1, -2), -1), self.D(self.D(c2, -2), -1)

    # exterior derivatives
    @staticmethod
    def grad(u):
        return R(u, -1, -2) - u, R(u, -1, -1) - u

    @staticmethod
    def gradT(c1, c2):
        return R(c1, 1, -2) - c1 + R(c2, 1, -1) - c2

    @staticmethod
    def curl(c1, c2):
        return c1 + R(c2, -1, -2) - R(c1, -1, -1) - c2

    @staticmethod
    def curlT(b):
        return b - R(b, 1, -1), R(b, 1, -2) - b

    def mass0(self, u):
        return self.h**2 * self.detv * u

    def mass2(self, b):
        g = self.D(self.D(b, -2), -1) / (self.h**2 * self.detc)
        return self.D(self.D(g, -2), -1)


def dot(a, b):
    return sum(np.sum(x * y) for x, y in zip(a, b))


def rates(e):
    e = np.array(e)
    return " ".join(f"{x:5.2f}" for x in np.log2(e[:-1] / e[1:]))


def row(label, e):
    print(f"  {label:42s}", " ".join(f"{x:9.2e}" for x in e), "  rates", rates(e))


# ---------------------------------------------------------------- experiments
def consistency(mp, ns, order, version, perp):
    err, asym, psym = [], [], []
    for n in ns:
        op = Ops(mp, n, order, version, perp)
        c, f = cochains(mp, n, field_AB)
        c2, _ = cochains(mp, n, field_AB2)
        s = op.star(*c)
        err.append(max(np.max(np.abs(s[0] - f[0])), np.max(np.abs(s[1] - f[1])))
                   / max(np.max(np.abs(f[0])), np.max(np.abs(f[1]))))
        s2 = op.star(*c2)
        asym.append(abs(dot(c2, s) - dot(c, s2)) / abs(dot(c2, s)))
        psym.append(abs(dot(op.pair(*c2), s) - dot(op.pair(*c), s2)) / abs(dot(c2, s)))
    return err, asym, psym


def cg(apply, b, tol=1e-13, maxit=20000):
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr = np.sum(r * r)
    b2 = rr
    for it in range(maxit):
        Ap = apply(p)
        al = rr / np.sum(p * Ap)
        x += al * p
        r -= al * Ap
        rn = np.sum(r * r)
        if rn < tol**2 * b2:
            break
        p = r + (rn / rr) * p
        rr = rn
    return x, it


def poisson(mp, n, order, version):
    op = Ops(mp, n, order, version)
    h = 1.0 / n
    I, J = np.meshgrid(np.arange(n) * h, np.arange(n) * h, indexing="ij")
    xi, eta = mp.xieta(I, J)
    sg = mp.sigma
    c = TWO_PI
    phi = np.sin(c * xi) * np.cos(c * eta) + 0.3 * np.cos(c * (xi + 2 * eta))
    Fxx = -c**2 * np.sin(c * xi) * np.cos(c * eta) - 0.3 * c**2 * np.cos(c * (xi + 2 * eta))
    Fee = -c**2 * np.sin(c * xi) * np.cos(c * eta) - 0.3 * 4 * c**2 * np.cos(c * (xi + 2 * eta))
    Fxe = -c**2 * np.cos(c * xi) * np.sin(c * eta) - 0.3 * 2 * c**2 * np.cos(c * (xi + 2 * eta))
    f = -((1 + sg**2) * Fxx - 2 * sg * Fxe + Fee)
    b = op.mass0(f)
    b -= b.mean()
    u, it = cg(lambda v: op.gradT(*op.mass1(*op.grad(v))), b)
    w = op.h**2 * op.detv
    e = (u - np.sum(w * u) / np.sum(w)) - (phi - np.sum(w * phi) / np.sum(w))
    return np.max(np.abs(e)), it


def dense(apply, shape_in):
    """Matrix of a linear map on a tuple of (n,n) arrays."""
    n = shape_in[0].shape[-1]
    nb = len(shape_in)
    N = nb * n * n
    eye = np.eye(N).reshape(N, nb, n, n)
    out = apply(*[eye[:, k] for k in range(nb)])
    if not isinstance(out, tuple):
        out = (out,)
    return np.stack(out, axis=1).reshape(N, -1).T


def positivity(n, order, version, cases):
    out = []
    for sg, a, m in cases:
        mp = Map(sg, a, m)
        op = Ops(mp, n, order, version)
        z = np.zeros((n, n))
        Tm = dense(op.T, (z, z))
        lam = np.linalg.eigvalsh((Tm + Tm.T) / 2)
        k11, k12, k22, det = op.k1
        lk = 0.5 * (k11 + k22) - np.sqrt(0.25 * (k11 - k22) ** 2 + k12**2)
        ang = np.degrees(np.arccos(np.abs(k12) / np.sqrt(k11 * k22)))   # angle between grid lines
        out.append((sg, a, m, det.min(), ang.min(), lk.min(), lam.min(), np.abs(Tm - Tm.T).max()))
    return out


def maxwell(mp, n, order, version, nev=8):
    op = Ops(mp, n, order, version)
    z = np.zeros((n, n))
    M1 = dense(op.mass1, (z, z))
    M1 = (M1 + M1.T) / 2
    K = dense(lambda c1, c2: op.curlT(op.mass2(op.curl(c1, c2))), (z, z))
    K = (K + K.T) / 2
    L = np.linalg.cholesky(M1)
    Li = np.linalg.inv(L)
    lam = np.linalg.eigvalsh(Li @ K @ Li.T)
    lam = lam[lam > 1.0][:nev]
    sg = mp.sigma
    ex = sorted(TWO_PI**2 * (m**2 + (k - sg * m) ** 2) for m in range(-6, 7) for k in range(-6, 7)
                if (m, k) != (0, 0))[:nev]
    return np.max(np.abs(lam - np.array(ex)) / np.array(ex)), np.linalg.eigvalsh(M1).min() * n**0


def main():
    quick = "--quick" in sys.argv
    ns = [16, 32, 64] if quick else [16, 32, 64, 128]
    mp = Map(sigma=0.5, a=0.25)
    k11, k12, k22, det = Ops(mp, 64).k1
    ang = np.degrees(np.arccos(np.abs(k12) / np.sqrt(k11 * k22)))
    print(f"map: sigma = {mp.sigma}, a = {mp.a}; det J in [{det.min():.2f}, {det.max():.2f}], "
          f"angle between grid lines down to {ang.min():.0f} deg\n")

    print(f"1. star of true primal cochains against true dual cochains, max norm (N = {ns})")
    for order, version, perp, name in [
            (2, "ma", "cross", "order 2, metric-averaged type"),
            (4, "ma", "cross", "order 4 'ma', exact A (cross-paired)"),
            (4, "ma", "sparse", "order 4 'ma', sparse A"),
            (4, "col", "cross", "order 4 'col', exact A (cross-paired)")]:
        err, asym, psym = consistency(mp, ns, order, version, perp)
        row(name, err)
        row("   asymmetry in the cell pairing", np.maximum(asym, 1e-17))
        row("   asymmetry in the pairing P", np.maximum(psym, 1e-17))
    print()

    print("2. the same on the affine grid (sigma = 0.5, a = 0): asymmetry in the cell pairing")
    mpa = Map(0.5, 0.0)
    for order, version, perp, name in [(4, "ma", "cross", "order 4 'ma', exact A"),
                                       (4, "ma", "sparse", "order 4 'ma', sparse A")]:
        err, asym, psym = consistency(mpa, ns[:3], order, version, perp)
        row(name + ": error", err)
        row("   asymmetry in the cell pairing", np.maximum(asym, 1e-17))
    print()

    print(f"3. Poisson for 0-forms, d^T M1 d u = M0 f, max error (N = {ns})")
    for order, version, name in [(2, "ma", "order 2"), (4, "ma", "order 4 'ma'"), (4, "col", "order 4 'col'")]:
        e = [poisson(mp, n, order, version)[0] for n in ns]
        row(name, e)
    print()

    nm = [8, 12, 16, 24] if quick else [8, 12, 16, 24, 32]
    print(f"4. Maxwell eigenvalues curl^T M2 curl e = lambda M1 e, first 8 nonzero, max rel. error (N = {nm})")
    for order, version, name in [(2, "ma", "order 2"), (4, "ma", "order 4 'ma'"), (4, "col", "order 4 'col'")]:
        e = [maxwell(mp, n, order, version)[0] for n in nm]
        print(f"  {name:42s}", " ".join(f"{x:9.2e}" for x in e), "  rates",
              " ".join(f"{np.log(e[i] / e[i + 1]) / np.log(nm[i + 1] / nm[i]):5.2f}" for i in range(len(e) - 1)))
    print()

    print("5. positivity of the point stencil T (N = 24): smallest eigenvalue against min eig of kappa")
    print("   (m = wavenumber of the distortion: m = 6 is 4 cells per wavelength, m = 12 is 2)")
    cases = [(0.0, 0.0, 1), (1.0, 0.0, 1), (4.0, 0.0, 1), (0.5, 0.25, 1), (1.0, 0.4, 1), (2.0, 0.3, 1),
             (3.0, 0.25, 1), (0.0, 0.55, 1), (1.0, 0.4, 3), (1.0, 0.4, 6), (2.0, 0.3, 6), (3.0, 0.25, 6),
             (1.0, 0.4, 12), (3.0, 0.25, 12)]
    print("    sigma    a   m  min detJ  min angle  min eig kappa |   'ma' order 2   'ma' order 4   'col' order 4")
    res = {}
    for key in [(2, "ma"), (4, "ma"), (4, "col")]:
        res[key] = positivity(24, key[0], key[1], cases)
    for i, (sg, a, m) in enumerate(cases):
        r = res[(2, "ma")][i]
        print(f"    {sg:5.2f} {a:5.2f} {m:3d}  {r[3]:7.3f}   {r[4]:6.1f}    {r[5]:9.4f}    |"
              f"   {res[(2, 'ma')][i][6]:10.4f}   {res[(4, 'ma')][i][6]:10.4f}   {res[(4, 'col')][i][6]:10.4f}")


if __name__ == "__main__":
    main()
