#include "stag/boundary.hpp"

#include <bit>

#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include <array>
#include <vector>

namespace declib::stag::detail {

Scalar boundary_piece_sign(unsigned axes, int nb, bool high, int n)
{
    // (-1)^k s_A from <a, d b>, times the sign of the boundary term of
    // the dual derivative: -s on the low side, +s on the high side.
    const Scalar s = ((std::popcount(axes) % 2) ? -1 : 1) * complement_sign(axes, n) * boundary_sign(complement(axes, n), nb);
    return high ? s : -s;
}

std::vector<BoundaryPair> boundary_pairs(DM dm, int n, int k)
{
    DMBoundaryType bt[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
    PetscInt N[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
    DECLIB_PETSC(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
    std::vector<BoundaryPair> pairs;
    for (int nb = 0; nb < n; ++nb) {
        if (bt[nb] == DM_BOUNDARY_PERIODIC) continue;
        for (unsigned axes = 0; axes < (1u << n); ++axes) {
            if (std::popcount(axes) != k || ((axes >> nb) & 1u)) continue;
            const Box box = owned_cells(dm, axes);
            for (bool high : {false, true}) {
                const int plane = high ? static_cast<int>(N[nb]) : 0;
                if (plane < box.lo[nb] || plane >= box.hi[nb]) continue;
                Box face = box;
                face.lo[nb] = plane;
                face.hi[nb] = plane + 1;
                for (int kk = face.lo[2]; kk < face.hi[2]; ++kk)
                    for (int j = face.lo[1]; j < face.hi[1]; ++j)
                        for (int i = face.lo[0]; i < face.hi[0]; ++i) {
                            BoundaryPair bp;
                            bp.nb = nb;
                            bp.high = high;
                            bp.axes = axes;
                            bp.p[0] = i, bp.p[1] = j, bp.p[2] = kk;
                            for (int a = 0; a < 3; ++a) bp.q[a] = bp.p[a];
                            if (!high) bp.q[nb] = -1;
                            bp.sign = boundary_piece_sign(axes, nb, high, n);
                            pairs.push_back(bp);
                        }
            }
        }
    }
    return pairs;
}

} // namespace declib::stag::detail

namespace declib::stag::detail {

namespace {

// x = M^{-1} b for a nonsingular 3x3 matrix (Cramer's rule).
void small_solve3(const Real (&M)[3][3], const Real (&b)[3], Real (&x)[3])
{
    auto det = [](const Real (&A)[3][3]) {
        return A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
               A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    };
    const Real d = det(M);
    for (int c = 0; c < 3; ++c) {
        Real A[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) A[i][j] = j == c ? b[i] : M[i][j];
        x[c] = det(A) / d;
    }
}

// A linear combination of entries of a ghosted local vector, sum c_j l[j]:
// the corner fill is recorded in these, so that it can be applied and
// transposed (the transpose of the natural data's corners for adjoints).
struct Lin {
    std::vector<std::pair<int, Real>> t;
    static Lin of(int j) { return Lin{{{j, Real(1)}}}; }
    Lin& operator+=(const Lin& o)
    {
        t.insert(t.end(), o.t.begin(), o.t.end());
        return *this;
    }
    friend Lin operator*(Real a, Lin x)
    {
        for (auto& e : x.t) e.second *= a;
        return x;
    }
    friend Lin operator+(Lin a, const Lin& b) { return a += b; }
    friend Lin operator-(Lin a, const Lin& b) { return a += Real(-1) * b; }
    friend Lin operator-(const Lin& a) { return Real(-1) * a; }
};

// One recorded corner value: l[dst] = sum c l[j] over src.
struct CornerTerm {
    int dst = 0;
    std::vector<std::pair<int, Real>> src;
};

struct GridSides {
    int n = 0;
    PetscInt N[3] = {1, 1, 1};
    bool periodic[3] = {true, true, true};
    PetscInt xs[3] = {0, 0, 0}, xm[3] = {1, 1, 1}; // owned elements
    PetscInt gx[3] = {0, 0, 0}, gm[3] = {1, 1, 1}; // ghosted elements
};

GridSides grid_sides(DM dm)
{
    GridSides g;
    PetscInt dim;
    DECLIB_PETSC(DMGetDimension(dm, &dim));
    g.n = static_cast<int>(dim);
    DMBoundaryType bt[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
    DECLIB_PETSC(DMStagGetGlobalSizes(dm, &g.N[0], &g.N[1], &g.N[2]));
    DECLIB_PETSC(DMStagGetCorners(dm, &g.xs[0], &g.xs[1], &g.xs[2], &g.xm[0], &g.xm[1], &g.xm[2], nullptr, nullptr,
                                  nullptr));
    DECLIB_PETSC(DMStagGetGhostCorners(dm, &g.gx[0], &g.gx[1], &g.gx[2], &g.gm[0], &g.gm[1], &g.gm[2]));
    for (int a = 0; a < g.n; ++a) g.periodic[a] = bt[a] == DM_BOUNDARY_PERIODIC;
    return g;
}

// Inclusive range of the cells of stratum `st` along `ax` inside the domain.
bool inside(const GridSides& g, unsigned st, int ax, int i)
{
    if (g.periodic[ax]) return true;
    return i >= 0 && i <= static_cast<int>(g.N[ax]) - 1 + (((st >> ax) & 1u) ? 0 : 1);
}

// Copy the boundary data of the cells one layer out along every axis of O
// (side per axis in `high`) into the ghost region along the other axes.
void exchange_layer(DM dm, Vec local, const GridSides& g, unsigned O, unsigned high)
{
    const int n = g.n;
    const LocalLayout lay = local_layout(dm);
    const Slots slots = slots_of(dm, n);
    int plane[3] = {0, 0, 0}, out[3] = {0, 0, 0};
    bool here = true;
    for (int a = 0; a < n; ++a) {
        if (!((O >> a) & 1u)) continue;
        const bool hi = (high >> a) & 1u;
        plane[a] = hi ? static_cast<int>(g.N[a]) - 1 : 0;
        out[a] = hi ? static_cast<int>(g.N[a]) : -1;
        for (int v : {plane[a], out[a]})
            if (v < g.gx[a] || v >= g.gx[a] + g.gm[a]) here = false;
    }
    Vec tmp, glob;
    DECLIB_PETSC(DMGetLocalVector(dm, &tmp));
    DECLIB_PETSC(DMGetGlobalVector(dm, &glob));
    DECLIB_PETSC(VecSet(tmp, 0));
    PetscScalar* t;
    PetscScalar* l;
    DECLIB_PETSC(VecGetArray(tmp, &t));
    DECLIB_PETSC(VecGetArray(local, &l));
    auto each = [&](bool owned_only, auto&& f) {
        if (!here) return;
        for (unsigned st = 0; st < (1u << n); ++st) {
            if ((st & O) != O) continue;
            const int si = stratum_index(st, n);
            Box box;
            if (owned_only)
                box = owned_cells(dm, st);
            else
                for (int a = 0; a < n; ++a) {
                    box.lo[a] = static_cast<int>(g.gx[a]);
                    box.hi[a] = static_cast<int>(g.gx[a] + g.gm[a]);
                }
            bool empty = false;
            for (int a = 0; a < n; ++a) {
                if (!((O >> a) & 1u)) continue;
                if (plane[a] < box.lo[a] || plane[a] >= box.hi[a]) empty = true;
                box.lo[a] = plane[a];
                box.hi[a] = plane[a] + 1;
            }
            if (empty) continue;
            for (int k = box.lo[2]; k < box.hi[2]; ++k)
                for (int j = box.lo[1]; j < box.hi[1]; ++j)
                    for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                        const int idx[3] = {i, j, k};
                        bool ok = true;
                        for (int a = 0; a < n; ++a)
                            if (!((O >> a) & 1u) && !inside(g, st, a, idx[a])) ok = false;
                        if (!ok) continue;
                        int q[3] = {i, j, k};
                        for (int a = 0; a < n; ++a)
                            if ((O >> a) & 1u) q[a] = out[a];
                        for (int c = 0; c < max_components && slots.s[si][c] >= 0; ++c)
                            f(lay.index(i, j, k, slots.s[si][c]), lay.index(q[0], q[1], q[2], slots.s[si][c]));
                    }
        }
    };
    each(true, [&](int p, int q) { t[p] = l[q]; });
    DECLIB_PETSC(VecRestoreArray(tmp, &t));
    DECLIB_PETSC(DMLocalToGlobal(dm, tmp, INSERT_VALUES, glob));
    DECLIB_PETSC(DMGlobalToLocal(dm, glob, INSERT_VALUES, tmp));
    DECLIB_PETSC(VecGetArray(tmp, &t));
    each(false, [&](int p, int q) { l[q] = t[p]; });
    DECLIB_PETSC(VecRestoreArray(tmp, &t));
    DECLIB_PETSC(VecRestoreArray(local, &l));
    DECLIB_PETSC(DMRestoreGlobalVector(dm, &glob));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &tmp));
}

void exchange_layers(DM dm, Vec local, const GridSides& g, bool corners)
{
    unsigned bounded = 0;
    for (int a = 0; a < g.n; ++a)
        if (!g.periodic[a]) bounded |= 1u << a;
    for (unsigned O = 1; O < (1u << g.n); ++O) {
        if ((O & ~bounded) || (std::popcount(O) >= 2) != corners) continue;
        for (unsigned high = 0; high < (1u << g.n); ++high)
            if (!(high & ~O)) exchange_layer(dm, local, g, O, high);
    }
}

} // namespace

void exchange_boundary_ghosts(DM dm, Vec local)
{
    const GridSides g = grid_sides(dm);
    exchange_layers(dm, local, g, false);
}

static std::vector<CornerTerm> record_corner_fill(DM dm, int k, Vec measure)
{
    std::vector<CornerTerm> terms;
    const GridSides g = grid_sides(dm);
    const int n = g.n;
    unsigned bounded = 0;
    for (int a = 0; a < n; ++a)
        if (!g.periodic[a]) bounded |= 1u << a;
    if (std::popcount(bounded) < 2 || k > n - 2) return terms;
    DM mdm;
    DECLIB_PETSC(VecGetDM(measure, &mdm));
    const LocalLayout lay = local_layout(dm), mlay = local_layout(mdm);
    const Slots slots = slots_of(dm, n), mslots = slots_of(mdm, n);
    const PetscScalar* mv;
    DECLIB_PETSC(VecGetArrayRead(measure, &mv));
    // Entries per cell: the form's fiber rank.
    const int st0 = stratum_index(complement((1u << k) - 1u, n), n);
    int r = 0;
    while (r < max_components && slots.s[st0][r] >= 0) ++r;
    auto index_of = [&](const int* idx, unsigned st, int c) {
        return lay.index(idx[0], idx[1], idx[2], slots.s[stratum_index(st, n)][c]);
    };
    auto at = [&](const int* idx, unsigned st, int c) { return Lin::of(index_of(idx, st, c)); };
    auto put = [&](const int* idx, unsigned st, int c, Lin v) {
        terms.push_back(CornerTerm{index_of(idx, st, c), std::move(v.t)});
    };
    auto meas = [&](const int* idx, unsigned st) {
        return PetscRealPart(mv[mlay.index(idx[0], idx[1], idx[2], mslots.s[stratum_index(st, n)][0])]);
    };
    auto out_axes = [&](const int* idx, unsigned st) {
        unsigned o = 0;
        for (int a = 0; a < n; ++a)
            if (!inside(g, st, a, idx[a])) o |= 1u << a;
        return o;
    };
    // The dual exterior derivative of the k-form on the dual (k+1)-cell
    // stored on `st` at `idx`: the terms other than the cell `skip` (stored
    // on skip_st at skip_idx), and the coefficient of that cell. Returns
    // false if another face lies outside the domain along two axes.
    auto piece = [&](const int* idx, unsigned st, const int* skip_idx, unsigned skip_st, int c, Lin& rest,
                     int& kappa) {
        const unsigned D = complement(st, n);
        rest = Lin{};
        kappa = 0;
        for (int b = 0; b < n; ++b) {
            if (!((D >> b) & 1u)) continue;
            const int s = boundary_sign(D, b);
            for (int side = 0; side < 2; ++side) {
                int f[3] = {idx[0], idx[1], idx[2]};
                if (side == 1) f[b] -= 1;
                const int coef = side == 0 ? s : -s;
                const unsigned fst = st | (1u << b);
                if (fst == skip_st && f[0] == skip_idx[0] && f[1] == skip_idx[1] && f[2] == skip_idx[2]) {
                    kappa = coef;
                    continue;
                }
                if (std::popcount(out_axes(f, fst)) >= 2) return false;
                rest += Real(coef) * at(f, fst, c);
            }
        }
        return true;
    };
    // Owned corner cells: storage st, outside along every axis of O (sides
    // in `high`), owned along the others.
    auto corners = [&](unsigned st, unsigned O, unsigned high, auto&& f) {
        Box box = owned_cells(dm, st);
        for (int a = 0; a < n; ++a) {
            if (!((O >> a) & 1u)) continue;
            const bool hi = (high >> a) & 1u;
            const bool owns = hi ? g.xs[a] + g.xm[a] == g.N[a] : g.xs[a] == 0;
            if (!owns) return;
            box.lo[a] = hi ? static_cast<int>(g.N[a]) : -1;
            box.hi[a] = box.lo[a] + 1;
        }
        for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const int idx[3] = {i, j, kk};
                    f(idx);
                }
    };
    // Index of the half cell next to a wall along a (spanning a).
    auto half = [&](unsigned high, int a) { return ((high >> a) & 1u) ? static_cast<int>(g.N[a]) : 0; };

    // Codimension two, two pieces: c is outside along x1 and x2; the piece in
    // the face normal to x_i spans x_j (j != i). Consistency of the dual
    // derivative with the measure-weighted split of merged boundary cells,
    // d(piece_i) = f_i * (merged), gives c = -(f_2 k_1 r_1 + f_1 k_2 r_2).
    for (unsigned st = 0; st < (1u << n); ++st) {
        if (std::popcount(complement(st, n)) != k) continue;
        for (unsigned O = 0; O < (1u << n); ++O) {
            if (std::popcount(O) != 2 || (O & ~bounded) || (st & O) != O) continue;
            int x[2], m = 0;
            for (int a = 0; a < n; ++a)
                if ((O >> a) & 1u) x[m++] = a;
            for (unsigned high = 0; high < (1u << n); ++high) {
                if (high & ~O) continue;
                corners(st, O, high, [&](const int* c) {
                    Lin rest[2][max_components];
                    int kap[2];
                    Real w[2];
                    for (int i = 0; i < 2; ++i) {
                        const int j = x[1 - i];
                        int p[3] = {c[0], c[1], c[2]};
                        p[j] = half(high, j);
                        const unsigned pst = st & ~(1u << j);
                        w[i] = meas(p, pst);
                        for (int cc = 0; cc < r; ++cc)
                            if (!piece(p, pst, c, st, cc, rest[i][cc], kap[i])) {
                                kap[i] = 0;
                                break;
                            }
                        if (kap[i] == 0) return; // another corner face: vertex case
                    }
                    const Real tot = w[0] + w[1];
                    if (tot <= 0) return;
                    const Real f1 = w[0] / tot, f2 = w[1] / tot;
                    for (int cc = 0; cc < r; ++cc)
                        put(c, st, cc, -(f2 * Real(kap[0]) * rest[0][cc] + f1 * Real(kap[1]) * rest[1][cc]));
                });
            }
        }
    }

    if (n == 3 && bounded == 7u) {
        for (unsigned high = 0; high < 8u; ++high) {
            const bool owns = [&] {
                for (int a = 0; a < 3; ++a) {
                    const bool hi = (high >> a) & 1u;
                    if (hi ? g.xs[a] + g.xm[a] != g.N[a] : g.xs[a] != 0) return false;
                }
                return true;
            }();
            if (!owns) continue;
            int v[3];
            for (int a = 0; a < 3; ++a) v[a] = ((high >> a) & 1u) ? static_cast<int>(g.N[a]) : -1;
            if (k == 1) {
                // The three box-edge segments at a box vertex: segment e spans
                // axis e and is outside along the other two; the quarter piece
                // in the face normal to F spans the two other axes. Solve the
                // three piece equations (rank two) for the minimum-norm values.
                int seg[3][3];
                for (int e = 0; e < 3; ++e)
                    for (int a = 0; a < 3; ++a) seg[e][a] = a == e ? half(high, a) : v[a];
                for (int cc = 0; cc < r; ++cc) {
                    Real K[3][3] = {}, wF[3] = {};
                    Lin rhs[3], in[3];
                    for (int F = 0; F < 3; ++F) {
                        int p[3];
                        for (int a = 0; a < 3; ++a) p[a] = a == F ? v[a] : half(high, a);
                        const unsigned pst = 1u << F;
                        wF[F] = meas(p, pst);
                        const unsigned D = complement(pst, 3);
                        for (int b = 0; b < 3; ++b) {
                            if (!((D >> b) & 1u)) continue;
                            const int s = boundary_sign(D, b);
                            for (int side = 0; side < 2; ++side) {
                                int f[3] = {p[0], p[1], p[2]};
                                if (side == 1) f[b] -= 1;
                                const int coef = side == 0 ? s : -s;
                                const unsigned fst = pst | (1u << b);
                                if (std::popcount(out_axes(f, fst)) >= 2) {
                                    const int e = 3 - F - b; // the segment spans the third axis
                                    K[F][e] += coef;
                                } else {
                                    in[F] += Real(coef) * at(f, fst, cc);
                                }
                            }
                        }
                    }
                    // Orientations of the pieces in the merged cell, from the
                    // cancellation of each shared segment: eps_F K_Fe + eps_G K_Ge = 0.
                    Real eps[3] = {1, 0, 0};
                    for (int pass = 0; pass < 2; ++pass)
                        for (int e = 0; e < 3; ++e) {
                            int Fs[2], q = 0;
                            for (int F = 0; F < 3; ++F)
                                if (K[F][e] != 0) Fs[q++] = F;
                            if (q != 2) continue;
                            if (eps[Fs[0]] != 0 && eps[Fs[1]] == 0) eps[Fs[1]] = -eps[Fs[0]] * K[Fs[0]][e] * K[Fs[1]][e];
                            if (eps[Fs[1]] != 0 && eps[Fs[0]] == 0) eps[Fs[0]] = -eps[Fs[1]] * K[Fs[1]][e] * K[Fs[0]][e];
                        }
                    const Real tot = wF[0] + wF[1] + wF[2];
                    if (tot <= 0) continue;
                    Lin Gam;
                    for (int F = 0; F < 3; ++F) Gam += eps[F] * in[F];
                    // eps_F (in_F + K_F . s) = f_F Gam
                    Real A[3][3];
                    for (int F = 0; F < 3; ++F) {
                        rhs[F] = (wF[F] / tot * eps[F]) * Gam - in[F];
                        for (int e = 0; e < 3; ++e) A[F][e] = K[F][e];
                    }
                    // Minimum-norm solution: (A^T A + w w^T) s = A^T rhs, w the null vector.
                    Real nv[3] = {A[0][1] * A[1][2] - A[0][2] * A[1][1], A[0][2] * A[1][0] - A[0][0] * A[1][2],
                                  A[0][0] * A[1][1] - A[0][1] * A[1][0]};
                    Real nn = nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2];
                    if (nn == 0) continue;
                    Real Mx[3][3];
                    Lin b3[3];
                    for (int i = 0; i < 3; ++i) {
                        for (int F = 0; F < 3; ++F) b3[i] += A[F][i] * rhs[F];
                        for (int j = 0; j < 3; ++j) {
                            Mx[i][j] = nv[i] * nv[j] / nn;
                            for (int F = 0; F < 3; ++F) Mx[i][j] += A[F][i] * A[F][j];
                        }
                    }
                    // sol = Mx^{-1} b3, linear in the cell values.
                    Real inv[3][3];
                    for (int c2 = 0; c2 < 3; ++c2) {
                        const Real unit[3] = {Real(c2 == 0), Real(c2 == 1), Real(c2 == 2)};
                        Real col[3];
                        small_solve3(Mx, unit, col);
                        for (int e = 0; e < 3; ++e) inv[e][c2] = col[e];
                    }
                    for (int e = 0; e < 3; ++e) {
                        Lin sol;
                        for (int c2 = 0; c2 < 3; ++c2) sol += inv[e][c2] * b3[c2];
                        put(seg[e], 1u << ((e + 1) % 3) | 1u << ((e + 2) % 3), cc, std::move(sol));
                    }
                }
            } else if (k == 0) {
                // A 0-form at a box vertex: any value is consistent; take the
                // mean of the three box-edge neighbours (the value that gives
                // the derivative the minimum-norm box-edge segments).
                for (int cc = 0; cc < r; ++cc) {
                    Lin sum;
                    for (int e = 0; e < 3; ++e) {
                        int p[3] = {v[0], v[1], v[2]};
                        p[e] = ((high >> e) & 1u) ? static_cast<int>(g.N[e]) - 1 : 0;
                        sum += at(p, 7u, cc);
                    }
                    put(v, 7u, cc, (Real(1) / 3) * sum);
                }
            }
        }
    }
    DECLIB_PETSC(VecRestoreArrayRead(measure, &mv));
    return terms;
}

void fill_corner_ghosts(DM dm, Vec local, int k, Vec measure)
{
    const std::vector<CornerTerm> terms = record_corner_fill(dm, k, measure);
    PetscScalar* l;
    DECLIB_PETSC(VecGetArray(local, &l));
    // In recording order: a vertex reads the box-edge cells written before it.
    for (const CornerTerm& t : terms) {
        PetscScalar v = 0;
        for (const auto& [j, c] : t.src) v += c * l[j];
        l[t.dst] = v;
    }
    DECLIB_PETSC(VecRestoreArray(local, &l));
    // Collective: a rank that owns no corner takes part in the exchange too.
    exchange_layers(dm, local, grid_sides(dm), true);
}

void fill_corner_ghosts_transpose(DM dm, Vec local, int k, Vec measure)
{
    const std::vector<CornerTerm> terms = record_corner_fill(dm, k, measure);
    if (terms.empty()) return;
    PetscScalar* l;
    DECLIB_PETSC(VecGetArray(local, &l));
    // Reverse order: the transpose of l[dst] = sum c l[src] (dst not among its sources).
    for (auto it = terms.rbegin(); it != terms.rend(); ++it) {
        const PetscScalar w = l[it->dst];
        l[it->dst] = 0;
        for (const auto& [j, c] : it->src) l[j] += c * w;
    }
    DECLIB_PETSC(VecRestoreArray(local, &l));
}

// ---------------------------------------------------------------- cells outside the domain

namespace {

// The cells of the ghosted local vector of a DMStag that lie outside the
// domain (beyond a non-periodic boundary): their local indices, an index
// in an extended global grid that names each such cell once over all ranks
// (copies on several ranks share it), and whether this rank's copy is the
// one that counts. Built once per DM and kept on it.
struct OutsideCells {
    std::vector<PetscInt> loc;
    std::vector<char> canonical;
    Vec seq = nullptr, ext = nullptr;
    VecScatter scatter = nullptr;
    bool copies = false; // some rank holds a non-canonical copy (a fold must communicate)

    ~OutsideCells()
    {
        VecScatterDestroy(&scatter);
        VecDestroy(&ext);
        VecDestroy(&seq);
    }
};

// From PETSc 3.23 the destroy callback (PetscCtxDestroyFn) receives the
// address of the context pointer rather than the pointer itself.
PetscErrorCode destroy_outside(void* ctx)
{
#if PETSC_VERSION_GE(3, 23, 0)
    auto** p = static_cast<OutsideCells**>(ctx);
    delete *p;
    *p = nullptr;
#else
    delete static_cast<OutsideCells*>(ctx);
#endif
    return PETSC_SUCCESS;
}

// With `plane`, also the cells inside the domain that lie in a boundary plane (index 0 or N along a bounded axis
// on which the stratum is not stored: dual cells cut by the boundary, primal cells in it), which hold exterior
// values too (Form::set_exterior_values()).
const OutsideCells& outside_cells(DM dm, bool plane = false)
{
    void* ctx = nullptr;
    const char* key = plane ? "declib_exterior_cells" : "declib_outside_cells";
    DECLIB_PETSC(PetscObjectContainerQuery(reinterpret_cast<PetscObject>(dm), key, &ctx));
    if (ctx) return *static_cast<const OutsideCells*>(ctx);
    auto* oc = new OutsideCells;
    const GridSides g = grid_sides(dm);
    const int n = g.n;
    PetscInt w;
    DECLIB_PETSC(DMStagGetStencilWidth(dm, &w));
    const LocalLayout lay = local_layout(dm);
    const Slots slots = slots_of(dm, n);
    // Extended grid: w + 1 extra cells on both sides of a bounded axis.
    PetscInt E[3] = {1, 1, 1}, shift[3] = {0, 0, 0};
    for (int a = 0; a < n; ++a) {
        E[a] = g.periodic[a] ? g.N[a] : g.N[a] + 2 * (w + 1);
        shift[a] = g.periodic[a] ? 0 : w + 1;
    }
    std::vector<PetscInt> ids;
    // The ghosted box, padded to three axes.
    int lo[3] = {0, 0, 0}, hi[3] = {1, 1, 1};
    for (int a = 0; a < n; ++a) {
        lo[a] = static_cast<int>(g.gx[a]);
        hi[a] = static_cast<int>(g.gx[a] + g.gm[a]);
    }
    for (unsigned st = 0; st < (1u << n); ++st) {
        const int si = stratum_index(st, n);
        const Box own = owned_cells(dm, st);
        for (int k = lo[2]; k < hi[2]; ++k)
            for (int j = lo[1]; j < hi[1]; ++j)
                for (int i = lo[0]; i < hi[0]; ++i) {
                    const int idx[3] = {i, j, k};
                    bool out = false, canon = true;
                    PetscInt gidx[3] = {0, 0, 0};
                    for (int a = 0; a < n; ++a) {
                        if (inside(g, st, a, idx[a])) {
                            if (plane && !g.periodic[a] && !((st >> a) & 1u) &&
                                (idx[a] == 0 || idx[a] == static_cast<int>(g.N[a])))
                                out = true;
                            if (idx[a] < own.lo[a] || idx[a] >= own.hi[a]) canon = false;
                        } else {
                            out = true;
                            const bool low = idx[a] < 0;
                            if (low ? g.xs[a] != 0 : g.xs[a] + g.xm[a] != g.N[a]) canon = false;
                        }
                        PetscInt v = idx[a];
                        if (g.periodic[a]) v = ((v % g.N[a]) + g.N[a]) % g.N[a];
                        gidx[a] = v + shift[a];
                    }
                    if (!out) continue;
                    for (int c = 0; c < max_components && slots.s[si][c] >= 0; ++c) {
                        oc->loc.push_back(lay.index(i, j, k, slots.s[si][c]));
                        oc->canonical.push_back(canon ? 1 : 0);
                        ids.push_back(((gidx[2] * E[1] + gidx[1]) * E[0] + gidx[0]) * lay.epe + slots.s[si][c]);
                        if (!canon) oc->copies = true;
                    }
                }
    }
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(dm));
    int any = oc->copies ? 1 : 0, all_any = 0;
    DECLIB_PETSC(MPIU_Allreduce(&any, &all_any, 1, MPI_INT, MPI_LOR, comm));
    oc->copies = all_any != 0;
    if (oc->copies) {
        const auto m = static_cast<PetscInt>(oc->loc.size());
        DECLIB_PETSC(VecCreateSeq(PETSC_COMM_SELF, m, &oc->seq));
        DECLIB_PETSC(VecCreateMPI(comm, PETSC_DECIDE, E[0] * E[1] * E[2] * lay.epe, &oc->ext));
        IS from, to;
        DECLIB_PETSC(ISCreateStride(PETSC_COMM_SELF, m, 0, 1, &from));
        DECLIB_PETSC(ISCreateGeneral(PETSC_COMM_SELF, m, ids.data(), PETSC_COPY_VALUES, &to));
        DECLIB_PETSC(VecScatterCreate(oc->seq, from, oc->ext, to, &oc->scatter));
        DECLIB_PETSC(ISDestroy(&from));
        DECLIB_PETSC(ISDestroy(&to));
    }
    DECLIB_PETSC(PetscObjectContainerCompose(reinterpret_cast<PetscObject>(dm), key, oc, destroy_outside));
    return *oc;
}

} // namespace

namespace {

void fold_cells(const OutsideCells& oc, Vec local)
{
    PetscScalar* l;
    if (oc.copies) {
        PetscScalar* s;
        DECLIB_PETSC(VecGetArray(local, &l));
        DECLIB_PETSC(VecGetArray(oc.seq, &s));
        for (std::size_t i = 0; i < oc.loc.size(); ++i) s[i] = l[oc.loc[i]];
        DECLIB_PETSC(VecRestoreArray(oc.seq, &s));
        DECLIB_PETSC(VecRestoreArray(local, &l));
        DECLIB_PETSC(VecSet(oc.ext, 0));
        DECLIB_PETSC(VecScatterBegin(oc.scatter, oc.seq, oc.ext, ADD_VALUES, SCATTER_FORWARD));
        DECLIB_PETSC(VecScatterEnd(oc.scatter, oc.seq, oc.ext, ADD_VALUES, SCATTER_FORWARD));
        DECLIB_PETSC(VecScatterBegin(oc.scatter, oc.ext, oc.seq, INSERT_VALUES, SCATTER_REVERSE));
        DECLIB_PETSC(VecScatterEnd(oc.scatter, oc.ext, oc.seq, INSERT_VALUES, SCATTER_REVERSE));
        DECLIB_PETSC(VecGetArray(local, &l));
        DECLIB_PETSC(VecGetArray(oc.seq, &s));
        for (std::size_t i = 0; i < oc.loc.size(); ++i) l[oc.loc[i]] = s[i];
        DECLIB_PETSC(VecRestoreArray(oc.seq, &s));
        DECLIB_PETSC(VecRestoreArray(local, &l));
    }
}

} // namespace

void fold_outside(DM dm, Vec local) { fold_cells(outside_cells(dm), local); }

void fold_exterior(DM dm, Vec local) { fold_cells(outside_cells(dm, true), local); }

void share_exterior(DM dm, Vec local)
{
    const OutsideCells& oc = outside_cells(dm, true);
    PetscScalar* v;
    DECLIB_PETSC(VecGetArray(local, &v));
    for (std::size_t i = 0; i < oc.loc.size(); ++i)
        if (!oc.canonical[i]) v[oc.loc[i]] = 0;
    DECLIB_PETSC(VecRestoreArray(local, &v));
    fold_exterior(dm, local);
}

void outside_canonical(DM dm, Vec dst, Vec src, bool plane)
{
    const OutsideCells& oc = outside_cells(dm, plane);
    PetscScalar* d;
    const PetscScalar* v;
    DECLIB_PETSC(VecGetArray(dst, &d));
    DECLIB_PETSC(VecGetArrayRead(src, &v));
    for (std::size_t i = 0; i < oc.loc.size(); ++i) d[oc.loc[i]] = oc.canonical[i] ? v[oc.loc[i]] : 0;
    DECLIB_PETSC(VecRestoreArrayRead(src, &v));
    DECLIB_PETSC(VecRestoreArray(dst, &d));
}

Scalar outside_dot(DM dm, Vec a, Vec b, bool plane)
{
    const OutsideCells& oc = outside_cells(dm, plane);
    const PetscScalar *x, *y;
    DECLIB_PETSC(VecGetArrayRead(a, &x));
    DECLIB_PETSC(VecGetArrayRead(b, &y));
    PetscScalar s = 0;
    for (std::size_t i = 0; i < oc.loc.size(); ++i)
        if (oc.canonical[i]) s += x[oc.loc[i]] * y[oc.loc[i]];
    DECLIB_PETSC(VecRestoreArrayRead(b, &y));
    DECLIB_PETSC(VecRestoreArrayRead(a, &x));
    PetscScalar r;
    DECLIB_PETSC(MPIU_Allreduce(&s, &r, 1, MPIU_SCALAR, MPIU_SUM, PetscObjectComm(reinterpret_cast<PetscObject>(dm))));
    return r;
}

void outside_axpy(DM dm, Vec y, Scalar alpha, Vec x, bool plane)
{
    const OutsideCells& oc = outside_cells(dm, plane);
    PetscScalar* l;
    const PetscScalar* v;
    DECLIB_PETSC(VecGetArray(y, &l));
    DECLIB_PETSC(VecGetArrayRead(x, &v));
    for (PetscInt i : oc.loc) l[i] += alpha * v[i];
    DECLIB_PETSC(VecRestoreArrayRead(x, &v));
    DECLIB_PETSC(VecRestoreArray(y, &l));
}

void outside_scale(DM dm, Vec y, Scalar alpha, bool plane)
{
    const OutsideCells& oc = outside_cells(dm, plane);
    PetscScalar* l;
    DECLIB_PETSC(VecGetArray(y, &l));
    for (PetscInt i : oc.loc) l[i] *= alpha;
    DECLIB_PETSC(VecRestoreArray(y, &l));
}

} // namespace declib::stag::detail
