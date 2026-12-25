"""Checks of the split (bigraded) calculus on a product complex B x I.

Conventions are those of include/declib/stag/orientation.hpp: a cell is
oriented by its sorted axes, the extruded axis is the last one, the star of
dx^A is complement_sign(A) dx^(A^c). The script builds d, the diagonal star
and the cubical cup product in n = 2, 3, 4 dimensions from one-dimensional
pieces and checks, with random data:

  1. d d = 0, and d = d_h (x) 1 + (-1)^p 1 (x) d_v on the tensor strata (p, q);
  2. star = (-1)^(q (m - p)) star_h (x) star_v for a product metric, and
     star star = (-1)^(k (n - k));
  3. the Leibniz rule of the cup product, and its sign (-1)^(q p') on
     bidegrees (p, q) and (p', q');
  4. the same with walls along the extruded axis, the base axes, or both.
"""
import itertools
import sys

import numpy as np

rng = np.random.default_rng(7)


def popcount(a):
    return bin(a).count("1")


def complement_sign(a, n):
    inv = 0
    for i in range(n):
        if (a >> i) & 1:
            inv += popcount(~a & ((1 << i) - 1))
    return 1 if inv % 2 == 0 else -1


def boundary_sign(a, b):
    return 1 if popcount(a & ((1 << b) - 1)) % 2 == 0 else -1


class Axis:
    def __init__(self, N, periodic):
        self.N, self.periodic = N, periodic
        self.nv = N if periodic else N + 1
        D = np.zeros((N, self.nv))
        for e in range(N):
            D[e, e] = -1.0
            D[e, (e + 1) % self.nv] = 1.0
        self.D = D
        self.hp = rng.uniform(0.5, 1.5, N)        # primal edge lengths
        self.hd = rng.uniform(0.5, 1.5, self.nv)  # dual edge lengths (per vertex)
        # front (low vertex) and back (high vertex) maps: edges x vertices
        self.front = np.zeros((N, self.nv))
        self.back = np.zeros((N, self.nv))
        for e in range(N):
            self.front[e, e] = 1.0
            self.back[e, (e + 1) % self.nv] = 1.0

    def size(self, edge):
        return self.N if edge else self.nv


class Complex:
    def __init__(self, axes):
        self.axes = axes
        self.n = len(axes)

    def size(self, A):
        return int(np.prod([ax.size((A >> a) & 1) for a, ax in enumerate(self.axes)]))

    def kron(self, mats):
        out = np.ones((1, 1))
        for M in mats:  # axis 0 outermost
            out = np.kron(out, M)
        return out

    def d(self, A, b):
        """Block of d from stratum A to stratum A + b."""
        mats = [ax.D if a == b else np.eye(ax.size((A >> a) & 1)) for a, ax in enumerate(self.axes)]
        return boundary_sign(A | (1 << b), b) * self.kron(mats)

    def strata(self, k):
        return [A for A in range(1 << self.n) if popcount(A) == k]

    def dk(self, k, only=None):
        """d from k-cochains to (k+1)-cochains, as blocks {(A, C): matrix}; `only` selects the axes."""
        blocks = {}
        for A in self.strata(k):
            for b in range(self.n):
                if (A >> b) & 1 or (only is not None and b not in only):
                    continue
                blocks[(A, A | (1 << b))] = self.d(A, b)
        return blocks

    def star(self, A):
        """Diagonal star of a product metric on stratum A (primal to dual)."""
        w = np.ones(1)
        for a, ax in enumerate(self.axes):
            wa = 1.0 / ax.hp if (A >> a) & 1 else ax.hd
            w = np.kron(w, wa)
        return complement_sign(A, self.n) * w

    def star_back(self, A):
        """Dual (stored on stratum A, spanning A^c) to primal."""
        Ac = ~A & ((1 << self.n) - 1)
        w = np.ones(1)
        for a, ax in enumerate(self.axes):
            wa = ax.hp if (A >> a) & 1 else 1.0 / ax.hd
            w = np.kron(w, wa)
        return complement_sign(Ac, self.n) * w

    def cup(self, A, B, alpha, beta):
        """Cubical cup of alpha on stratum A and beta on stratum B (disjoint): value on A + B."""
        assert A & B == 0
        fa, fb = [], []
        for a, ax in enumerate(self.axes):
            if (A >> a) & 1:      # alpha's edge, beta's vertex at the high end
                fa.append(np.eye(ax.N))
                fb.append(ax.back)
            elif (B >> a) & 1:    # beta's edge, alpha's vertex at the low end
                fa.append(ax.front)
                fb.append(np.eye(ax.N))
            else:
                fa.append(np.eye(ax.nv))
                fb.append(np.eye(ax.nv))
        seq = [a for a in range(self.n) if (A >> a) & 1] + [a for a in range(self.n) if (B >> a) & 1]
        inv = sum(1 for i in range(len(seq)) for j in range(i + 1, len(seq)) if seq[i] > seq[j])
        return (-1) ** inv * (self.kron(fa) @ alpha) * (self.kron(fb) @ beta)


def apply(blocks, x, cx):
    out = {}
    for (A, C), M in blocks.items():
        out[C] = out.get(C, np.zeros(M.shape[0])) + M @ x[A]
    return out


def random_form(cx, k):
    return {A: rng.standard_normal(cx.size(A)) for A in cx.strata(k)}


def norm(x):
    return max((np.abs(v).max() for v in x.values()), default=0.0)


def check(m, base_periodic, column_periodic):
    n = m + 1
    axes = [Axis(3 + a, base_periodic) for a in range(m)] + [Axis(4, column_periodic)]
    cx, base, col = Complex(axes), Complex(axes[:m]), Complex(axes[m:])
    z = m
    worst = {}
    # 1. d d = 0 and the split of d.
    err = 0.0
    for k in range(n - 1):
        x = random_form(cx, k)
        err = max(err, norm(apply(cx.dk(k + 1), apply(cx.dk(k), x, cx), cx)))
    worst["dd"] = err
    err = 0.0
    for A in range(1 << n):
        Ah, q, p = A & ((1 << m) - 1), (A >> z) & 1, popcount(A & ((1 << m) - 1))
        Iq = np.eye(col.size(q))
        for b in range(m):  # horizontal part: the base's d times the identity of the column
            if (Ah >> b) & 1:
                continue
            err = max(err, np.abs(cx.d(A, b) - np.kron(base.d(Ah, b), Iq)).max())
        if q == 0:          # vertical part: (-1)^p identity of the base times the column's d
            err = max(err, np.abs(cx.d(A, z) - (-1) ** p * np.kron(np.eye(base.size(Ah)), col.axes[0].D)).max())
    worst["d split"] = err
    # 2. The product star and star star.
    err = 0.0
    for A in range(1 << n):
        Ah, q, p, k = A & ((1 << m) - 1), (A >> z) & 1, popcount(A & ((1 << m) - 1)), popcount(A)
        prod = (-1) ** (q * (m - p)) * np.kron(base.star(Ah), col.star(q))
        err = max(err, np.abs(cx.star(A) - prod).max())
        err = max(err, np.abs(cx.star_back(A) * cx.star(A) - (-1) ** (k * (n - k))).max())
    worst["star"] = err
    # 3. Leibniz, and the sign of the cup on bidegrees.
    err = 0.0
    for k, j in itertools.product(range(n), repeat=2):
        if k + j + 1 > n:
            continue
        a, b = random_form(cx, k), random_form(cx, j)

        def cupf(x, kx, y, ky):
            out = {}
            for A in cx.strata(kx):
                for B in cx.strata(ky):
                    if A & B:
                        continue
                    v = cx.cup(A, B, x[A], y[B])
                    out[A | B] = out.get(A | B, 0) + v
            return out

        lhs = apply(cx.dk(k + j), cupf(a, k, b, j), cx)
        r1 = cupf(apply(cx.dk(k), a, cx), k + 1, b, j)
        r2 = cupf(a, k, apply(cx.dk(j), b, cx), j + 1)
        for C in cx.strata(k + j + 1):
            err = max(err, np.abs(lhs.get(C, 0) - r1.get(C, 0) - (-1) ** k * r2.get(C, 0)).max())
    worst["Leibniz"] = err
    err = 0.0
    for A in range(1 << n):
        for B in range(1 << n):
            if A & B:
                continue
            Ah, Bh = A & ((1 << m) - 1), B & ((1 << m) - 1)
            qa, qb, pb = (A >> z) & 1, (B >> z) & 1, popcount(Bh)
            x, y = rng.standard_normal(cx.size(A)), rng.standard_normal(cx.size(B))
            # tensor product of the base cup and the column cup, with the Koszul sign
            xa = x.reshape(base.size(Ah), col.size(qa))
            yb = y.reshape(base.size(Bh), col.size(qb))
            ref = np.zeros((base.size(Ah | Bh), col.size(qa | qb)))
            fa = col.axes[0].front if (qb and not qa) else np.eye(col.size(qa))
            fb = col.axes[0].back if (qa and not qb) else np.eye(col.size(qb))
            xa2, yb2 = xa @ fa.T, yb @ fb.T
            for l in range(col.size(qa | qb)):
                ref[:, l] = base.cup(Ah, Bh, xa2[:, l], yb2[:, l])
            ref *= (-1) ** (qa * pb)
            err = max(err, np.abs(cx.cup(A, B, x, y) - ref.ravel()).max())
    worst["cup split"] = err
    return worst


if __name__ == "__main__":
    ok = True
    for m in (1, 2, 3):
        for bp, cp in ((True, True), (True, False), (False, True), (False, False)):
            w = check(m, bp, cp)
            line = ", ".join(f"{k} {v:.1e}" for k, v in w.items())
            good = all(v < 1e-12 for v in w.values())
            ok = ok and good
            print(f"{m}+1 D, base {'periodic' if bp else 'walls'}, column {'periodic' if cp else 'walls'}: {line} {'ok' if good else 'FAILED'}")
    sys.exit(0 if ok else 1)
