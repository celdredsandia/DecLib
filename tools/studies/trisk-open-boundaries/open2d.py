"""TRiSK shallow water with open boundaries: exact balance laws, both mappings.

Usage: python open2d.py            (identities on small grids)
       python open2d.py kelvin     (a Kelvin wave leaving a channel)

Builds on complex2d.py (2D primal and extended dual complexes). Some sides
of the box are open, the others walls.

Mapping II (straight_on_primal; T = dual, S = primal). h on dual cells, F on
dual edges, u on all primal edges. The flux F_b through the boundary part of
each boundary dual cell (one slot per boundary vertex and open side next to
it) is boundary data: the natural data of the twisted 1-form. W gains one
column per slot, solved from PV compatibility with the extended divergence.

Mapping I (twisted_on_primal; T = primal, S = dual). h on primal cells, F
on primal edges; the open boundary edges carry flux (their half dual edges
carry a prognostic u). The Bernoulli value B_w at the midpoint of an open
edge is boundary data; on wall edges it is the multiplier that keeps u = 0.
W gains columns for the open edges and rows on the extended boundary dual
edges (the tangential circulation u_b).

local_rule=True gives the sparsity patterns that make W unique (see
FINDINGS.md); local_rule=False allows wider boundary couplings (exact but
not unique).

Budgets checked (outward boundary flux F_out, q_b the boundary PV: inflow
data where the flux enters, the interior value where it leaves):

    mass         d/dt sum h   = -sum F_out
    energy       d/dt E       = -sum B* F_out
    circulation  d/dt sum eta = -sum q_b F_out
    PV compat.   q = 1 and inflow q = 1  =>  d eta/dt = R dh/dt

with B* = B_w (mapping I) or B* = B_v + sum_e F_e W_eb c_eb (mapping II;
the PV flux of the boundary columns, O(dx) next to B).
"""
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from complex2d import make_grid  # noqa: E402

SIDES = ("bottom", "right", "top", "left")


def side_of(g, key):
    d, i, j = key
    if d == "x":
        return "bottom" if j == 0 else ("top" if j == g.ny else None)
    return "left" if i == 0 else ("right" if i == g.nx else None)


def _pairs(share, dyn):
    sub = share[np.ix_(dyn, dyn)]
    a, b = np.nonzero(np.triu(sub, 1))
    dyn = np.asarray(dyn)
    return list(zip(dyn[a].tolist(), dyn[b].tolist()))


class OpenTrisk:
    """R, W (from PV compatibility and antisymmetry) and the open-boundary layout."""

    def __init__(self, g, mapping, open_sides, R_kind="metric", solver="dense", local_rule=True):
        self.g, self.mapping = g, mapping
        self.open_sides = set(open_sides)
        key_of = {e: k for k, e in g.E.items()}
        self.open_edges = [e for e in g.wall_edges if side_of(g, key_of[e]) in self.open_sides]
        self.closed_edges = [e for e in g.wall_edges if e not in self.open_edges]
        O = g.overlap()
        A = g.cell_area()
        oset = set(self.open_edges)
        if mapping == "II":
            # One boundary flux slot per boundary vertex and open side next to
            # it (a corner with two open sides has two, as the ghost layer of
            # DMStag stores them): the flux through that side's half edges.
            self.slots = []  # (vertex, side, boundary edges of that side at the vertex)
            for v in g.wall_vertices:
                by_side = {}
                for e in g.wall_neighbours(v):
                    s = side_of(g, key_of[e])
                    if s in self.open_sides:
                        by_side.setdefault(s, []).append(e)
                for s in SIDES:
                    if s in by_side:
                        self.slots.append((v, s, by_side[s]))
            self.OB = [v for (v, _, _) in self.slots]
            nB = len(self.OB)
            self.nF = g.nE + nB
            self.T_D2 = np.zeros((g.nV, self.nF))
            self.T_D2[:, : g.nE] = -g.P1.T
            for k, v in enumerate(self.OB):
                self.T_D2[v, g.nE + k] = 1.0
            dualA = O.sum(1)
            if R_kind == "metric":
                self.R = (O / dualA[:, None]).T
            else:
                cnt = (O > 0).sum(1)
                self.R = ((O > 0) / cnt[:, None]).T
            self.S_D2 = g.P2
            self.nrows = g.nE
            self.T_area, self.S_area = dualA, A
            share = (np.abs(g.P1) @ np.abs(g.P1).T) > 0
            dyn = list(range(g.nE))
            pairs = _pairs(share, dyn)
            free = []
            for k, (v, side, edges) in enumerate(self.slots):
                rows = edges if local_rule else np.nonzero(g.P1[:, v])[0]
                for e in rows:
                    free.append((e, g.nE + k))
            self.dyn = dyn
        else:
            self.T_D2 = -g.Q1[: g.nE, : g.nC].T  # outward divergence on primal cells
            self.nF = g.nE
            self.R = O / A[None, :] if R_kind == "metric" else (O > 0) / 4.0
            self.S_D2 = g.Q2
            self.nrows = g.nQE
            self.T_area, self.S_area = A, O.sum(1)
            share = (np.abs(g.P2).T @ np.abs(g.P2)) > 0
            dyn = sorted(set(g.int_edges) | oset)
            dset = set(dyn)
            pairs = _pairs(share, dyn)
            free = [(e, ep) for e in self.closed_edges for ep in np.nonzero(share[e])[0] if ep in dset]
            # Rows on the extended boundary dual edges (u_b): only the open
            # edges at the boundary vertex (local rule: unique W), or every
            # open edge of the cells around it (wide rule: W not unique).
            # Closed wall rows read the open columns of the cell they share
            # with them (corner cells); without those the system has no
            # solution.
            cells_of_v = [np.nonzero(O[v] > 0)[0] for v in range(g.nV)]
            for v, be in g.QE_b.items():
                if local_rule:
                    cols = {ep for ep in g.wall_neighbours(v) if ep in oset}
                else:
                    cols = set()
                    for c in cells_of_v[v]:
                        cols |= {ep for ep in np.nonzero(g.P2[c])[0] if ep in oset}
                free += [(be, ep) for ep in sorted(cols)]
            self.dyn = dyn
            self.ext_rows = list(g.bdry_qe)
            self.s_w = {w: g.Q1[w, g.QV[("b", w)]] for w in g.wall_edges}
        self.pairs, self.free = pairs, free
        self.W, self.residual, self.nullity = self._solve(solver)

    def _solve(self, solver):
        cols = self.dyn + ([] if self.mapping == "I" else list(range(self.g.nE, self.nF)))
        RT = self.R @ self.T_D2
        nP = len(self.pairs)
        nu = nP + len(self.free)
        # entries[col] = list of (row, unknown, sign)
        entries = {c: [] for c in cols}
        for k, (e, ep) in enumerate(self.pairs):
            entries[ep].append((e, k, 1.0))
            entries[e].append((ep, k, -1.0))
        for k, (e, c) in enumerate(self.free):
            entries[c].append((e, nP + k, 1.0))
        rows, cs, vals, rhs = [], [], [], []
        neq = 0
        for c in cols:
            cells = set(np.nonzero(RT[:, c])[0])
            for (e, _, _) in entries[c]:
                cells |= set(np.nonzero(self.S_D2[:, e])[0])
            for v in sorted(cells):
                for (e, k, s) in entries[c]:
                    if self.S_D2[v, e] != 0:
                        rows.append(neq)
                        cs.append(k)
                        vals.append(s * self.S_D2[v, e])
                rhs.append(RT[v, c])
                neq += 1
        M = sp.csr_matrix((vals, (rows, cs)), shape=(neq, nu))
        b = np.array(rhs)
        if solver == "dense":
            Md = M.toarray()
            x, *_ = np.linalg.lstsq(Md, b, rcond=None)
            s = np.linalg.svd(Md, compute_uv=False)
            nullity = nu - int((s > 1e-10 * s.max()).sum())
        else:  # normal equations (W unique: M has full column rank), one refinement
            Mc = M.tocsc()
            lu = spla.splu((Mc.T @ Mc).tocsc())
            x = lu.solve(Mc.T @ b)
            x += lu.solve(Mc.T @ (b - Mc @ x))
            nullity = -1
        res = np.abs(M @ x - b).max()
        W = np.zeros((self.nrows, self.nF))
        for k, (e, ep) in enumerate(self.pairs):
            W[e, ep] = x[k]
            W[ep, e] = -x[k]
        for k, (e, c) in enumerate(self.free):
            W[e, c] = x[nP + k]
        P = np.array(self.pairs, dtype=int).reshape(-1, 2)
        Fr = np.array(self.free, dtype=int).reshape(-1, 2)
        self.pe, self.pep, self.pval = P[:, 0], P[:, 1], x[:nP]
        self.fe, self.fc, self.fval = Fr[:, 0], Fr[:, 1], x[nP:]
        return W, res, nullity

    def qflux(self, cpair, cfree, Fx):
        """(W o C) Fx with C given on the pairs and the free entries."""
        out = np.zeros(self.nrows)
        wp = self.pval * cpair
        np.add.at(out, self.pe, wp * Fx[self.pep])
        np.add.at(out, self.pep, -wp * Fx[self.pe])
        np.add.at(out, self.fe, self.fval * cfree * Fx[self.fc])
        return out

    def compat_error(self):
        cols = self.dyn + ([] if self.mapping == "I" else list(range(self.g.nE, self.nF)))
        return np.abs(self.S_D2 @ self.W[:, cols] - (self.R @ self.T_D2)[:, cols]).max()


# ------------------------------------------------------------------ dynamics
def _setup_II(tr):
    """Cached index data for the mapping II tendencies."""
    if hasattr(tr, "_c2"):
        return tr._c2
    g = tr.g
    Lp, Ld = g.primal_length(), g.dual_length()
    O = g.overlap()
    nB = len(tr.OB)
    near = sp.csr_matrix((O[tr.OB] > 0).astype(float))
    near = sp.diags(1.0 / np.asarray(near.sum(1)).ravel()) @ near  # mean over cells around v
    isb = np.zeros(g.nE, bool)
    isb[g.wall_edges] = True
    cells_e = sp.csr_matrix(np.abs(g.P2).T)
    cells_e = sp.diags(1.0 / np.asarray(cells_e.sum(1)).ravel()) @ cells_e
    tr._c2 = dict(Hd=Ld / Lp, Phi=sp.csr_matrix(0.5 * np.abs(g.P1).T), near=near, nB=nB,
                  isb=isb, cells_e=cells_e, P1=sp.csr_matrix(g.P1), P2=sp.csr_matrix(g.P2),
                  T=sp.csr_matrix(tr.T_D2), R=sp.csr_matrix(tr.R))
    return tr._c2


def tendencies_II(tr, h, u, Fb, q_in, gconst, f, q_one=False, wall_rule="loop-mean", radiation=None):
    """Mapping II tendencies. Fb: outward boundary fluxes of the slots, or None
    with radiation = (lam, Bext): F_b = lam (B* - Bext) (Flather type).
    wall_rule: "loop-mean" (Kelvin rule: one value for all boundary-boundary
    pairs) or anything else for the mean of the pair's two edge values."""
    g = tr.g
    c = _setup_II(tr)
    A = tr.T_area
    Hu = c["Hd"] * u
    K = 0.5 * (c["Phi"] @ (u * Hu))
    F = (c["Phi"].T @ (h / A)) * Hu
    B = (K + gconst * h) / A
    eta = c["P2"] @ u + f * tr.S_area
    q = np.ones(g.nC) if q_one else eta / (c["R"] @ h)
    qe = c["cells_e"] @ q
    # PV flux of the boundary columns without the PV: X_b = sum_e W_eb F_e
    X = np.bincount(tr.fc - g.nE, weights=tr.fval * F[tr.fe], minlength=c["nB"])
    Bv = B[tr.OB]
    q_out = c["near"] @ q
    if radiation is not None:
        lam, Bext = radiation
        sign = lam * (Bv + q_out * X - Bext)  # predictor: outflow PV
    else:
        sign = Fb
    q_inflow = np.ones(c["nB"]) if q_one else q_in
    qb = np.where(sign < 0, q_inflow, q_out)
    Bstar = Bv + qb * X
    if radiation is not None:
        Fb = lam * (Bstar - Bext)
    isb = c["isb"]
    e, ep = tr.pe, tr.pep
    qloop = qe[g.wall_edges].mean() if wall_rule == "loop-mean" else np.nan
    pair_mean = 0.5 * (qe[e] + qe[ep])
    cp = np.where(isb[e] & isb[ep], qloop if wall_rule == "loop-mean" else pair_mean,
                  np.where(isb[e], qe[ep], np.where(isb[ep], qe[e], 0.5 * (qe[e] + qe[ep]))))
    cf = qb[tr.fc - g.nE]
    Fx = np.concatenate([F, Fb])
    QF = tr.qflux(cp, cf, Fx)
    h_t = -(c["T"] @ Fx)
    u_t = -QF - c["P1"] @ B
    return dict(h_t=h_t, u_t=u_t, F=F, B=B, K=K, eta_t=c["P2"] @ u_t, Fout=np.asarray(Fb),
                Bstar=Bstar, qb=qb, eta=eta)


def _setup_I(tr):
    if hasattr(tr, "_c1"):
        return tr._c1
    g = tr.g
    Lp, Ld = g.primal_length(), g.dual_length()
    oset = set(tr.open_edges)
    is_open = np.zeros(g.nE, bool)
    is_open[tr.open_edges] = True
    slot = -np.ones(g.nE, int)
    slot[tr.open_edges] = np.arange(len(tr.open_edges))
    s_w = np.array([tr.s_w[w] for w in tr.open_edges])
    bw_open = np.array([g.QV[("b", w)] for w in tr.open_edges], int)
    bw_closed = np.array([g.QV[("b", w)] for w in tr.closed_edges], int)
    tr._c1 = dict(Hd=Lp / Ld, Phi=sp.csr_matrix(g.diamond_split()), is_open=is_open, slot=slot,
                  s_w=s_w, bw_open=bw_open, bw_closed=bw_closed, closed=np.array(tr.closed_edges, int),
                  Q1=sp.csr_matrix(g.Q1), Q1d=g.Q1, Q2=sp.csr_matrix(g.Q2), T=sp.csr_matrix(tr.T_D2),
                  R=sp.csr_matrix(tr.R), aP1=sp.csr_matrix(0.5 * np.abs(g.P1)), oset=oset)
    return tr._c1


def tendencies_I(tr, h, u, ub, Bw_open, q_in, gconst, f, q_one=False, radiation=None):
    """Mapping I tendencies. u on the crossing edges (closed wall ones are
    zero), ub on the boundary dual edges, Bw_open the Bernoulli data at open
    edge midpoints, or None with radiation = (lam, Bext): B_w = Bext + F_out / lam."""
    g = tr.g
    c = _setup_I(tr)
    A = tr.T_area
    Hu = c["Hd"] * u
    K = 0.5 * (c["Phi"] @ (u * Hu))
    F = (c["Phi"].T @ (h / A)) * Hu
    B = (K + gconst * h) / A
    uext = np.concatenate([u, ub])
    eta = c["Q2"] @ uext + f * tr.S_area
    q = np.ones(g.nV) if q_one else eta / (c["R"] @ h)
    qe = c["aP1"] @ q
    Fout = c["s_w"] * F[tr.open_edges]
    q_inflow = np.ones(len(tr.open_edges)) if q_one else q_in
    qw = np.where(Fout < 0, q_inflow, qe[tr.open_edges])
    if radiation is not None:
        lam, Bext = radiation
        Bw_open = Bext + Fout / lam
    cp = 0.5 * (qe[tr.pe] + qe[tr.pep])
    # rows on the boundary dual edges use the PV of the column (boundary PV on open ones)
    qw_pad = np.append(qw, 0.0)  # slot -1: not an open column
    cf = np.where(c["is_open"][tr.fc], qw_pad[c["slot"][tr.fc]], qe[tr.fc])
    QF = tr.qflux(cp, cf, F)
    h_t = -(c["T"] @ F)
    Bext = np.zeros(g.nQV)
    Bext[: g.nC] = B
    Bext[c["bw_open"]] = Bw_open
    # multiplier: keeps u = 0 on the wall-crossing half edges
    cl, bwc = c["closed"], c["bw_closed"]
    Q1d = c["Q1d"]
    Bext[bwc] = (-QF[cl] - (c["Q1"][cl][:, : g.nC] @ B)) / Q1d[cl, bwc]
    ut_all = -QF - c["Q1"] @ Bext
    assert np.abs(ut_all[cl]).max(initial=0) < 1e-9 * (1 + np.abs(QF).max())
    u_t = ut_all[: g.nE].copy()
    u_t[cl] = 0
    return dict(h_t=h_t, u_t=u_t, ub_t=ut_all[g.nE:], F=F, B=B, K=K, eta_t=c["Q2"] @ ut_all,
                Fout=Fout, Bstar=np.asarray(Bw_open), qb=qw, eta=eta)


def budgets(tr, seed=1, gconst=9.8, f=1.0):
    g = tr.g
    rng = np.random.default_rng(seed)
    h = (1 + 0.3 * rng.random(len(tr.T_area))) * tr.T_area
    if tr.mapping == "II":
        u = rng.standard_normal(g.nE)
        Fb = rng.standard_normal(len(tr.OB)) * 0.1
        q_in = 1 + rng.random(len(tr.OB))
        args = (h, u, Fb, q_in, gconst, f)
        T = tendencies_II(tr, *args)
        T1 = tendencies_II(tr, *args, q_one=True)
        dE = T["F"] @ T["u_t"] + T["B"] @ T["h_t"]
    else:
        u = rng.standard_normal(g.nE)
        u[tr.closed_edges] = 0
        ub = rng.standard_normal(len(g.bdry_qe))
        Bw = gconst * (1 + 0.3 * rng.random(len(tr.open_edges)))
        q_in = 1 + rng.random(len(tr.open_edges))
        args = (h, u, ub, Bw, q_in, gconst, f)
        T = tendencies_I(tr, *args)
        T1 = tendencies_I(tr, *args, q_one=True)
        dE = T["F"] @ T["u_t"] + T["B"] @ T["h_t"]
    Fo, Bs, qb = T["Fout"], T["Bstar"], T["qb"]
    scale_m = np.abs(T["h_t"]).sum()
    mass = abs(T["h_t"].sum() + Fo.sum()) / scale_m
    energy = abs(dE + Bs @ Fo) / (np.abs(T["F"] * T["u_t"]).sum() + np.abs(T["B"] * T["h_t"]).sum())
    circ = abs(T["eta_t"].sum() + qb @ Fo) / np.abs(T["eta_t"]).sum()
    compat = np.abs(T1["eta_t"] - tr.R @ T1["h_t"]).max() / np.abs(T1["eta_t"]).max()
    return mass, energy, circ, compat


def identities():
    cases = [
        ("uniform", dict()),
        ("stretched", dict(stretch=0.6)),
        ("off-centre duals", dict(theta=0.5)),
    ]
    opens = [("channel open left+right", ("left", "right")), ("box open right", ("right",)),
             ("box open bottom+right", ("bottom", "right")), ("all open", SIDES)]
    print("budget residuals relative to the size of their terms; nullity of the W solve")
    for mapping in ("II", "I"):
        print(f"\n=== Mapping {mapping}")
        for R_kind in ("combinatorial", "metric"):
            for name, kw in cases:
                for oname, sides in opens:
                  for local in (True, False):
                    g = make_grid(6, 5, **kw)
                    tr = OpenTrisk(g, mapping, sides, R_kind, local_rule=local)
                    m, e, c, p = budgets(tr)
                    print(f"{'local' if local else 'wide ':5s} {R_kind:13s} {name:16s} {oname:24s} W res {tr.residual:7.1e} null {tr.nullity:2d} "
                          f"compat {tr.compat_error():7.1e} | mass {m:7.1e} energy {e:7.1e} circ {c:7.1e} "
                          f"q=1 {p:7.1e}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "kelvin":
        from kelvin import main as kelvin_main

        kelvin_main()
    else:
        identities()
