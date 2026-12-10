#include "stag/boundary.hpp"

#include <bit>

#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include <array>
#include <vector>

namespace declib::stag::detail {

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
            // (-1)^k s_A from <a, d b>, times the sign of the boundary term of
            // the dual derivative: -s on the low side, +s on the high side.
            const Scalar s0 = ((k % 2) ? -1 : 1) * complement_sign(axes, n) *
                              boundary_sign(complement(axes, n), nb);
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
                            bp.sign = high ? s0 : -s0;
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

void fill_corner_ghosts(DM dm, Vec local, int k, Vec measure)
{
    const GridSides g = grid_sides(dm);
    const int n = g.n;
    unsigned bounded = 0;
    for (int a = 0; a < n; ++a)
        if (!g.periodic[a]) bounded |= 1u << a;
    if (std::popcount(bounded) < 2 || k > n - 2) return;
    DM mdm;
    DECLIB_PETSC(VecGetDM(measure, &mdm));
    const LocalLayout lay = local_layout(dm), mlay = local_layout(mdm);
    const Slots slots = slots_of(dm, n), mslots = slots_of(mdm, n);
    PetscScalar* l;
    const PetscScalar* mv;
    DECLIB_PETSC(VecGetArray(local, &l));
    DECLIB_PETSC(VecGetArrayRead(measure, &mv));
    // Entries per cell: the form's fiber rank.
    const int st0 = stratum_index(complement((1u << k) - 1u, n), n);
    int r = 0;
    while (r < max_components && slots.s[st0][r] >= 0) ++r;
    auto at = [&](const int* idx, unsigned st, int c) -> PetscScalar& {
        return l[lay.index(idx[0], idx[1], idx[2], slots.s[stratum_index(st, n)][c])];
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
    auto piece = [&](const int* idx, unsigned st, const int* skip_idx, unsigned skip_st, int c, PetscScalar& rest,
                     int& kappa) {
        const unsigned D = complement(st, n);
        rest = 0;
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
                rest += Scalar(coef) * at(f, fst, c);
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
                    PetscScalar rest[2][max_components];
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
                        at(c, st, cc) = -(f2 * Scalar(kap[0]) * rest[0][cc] + f1 * Scalar(kap[1]) * rest[1][cc]);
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
                    Real K[3][3] = {}, rhs[3] = {}, wF[3] = {};
                    PetscScalar in[3] = {};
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
                                    in[F] += Scalar(coef) * at(f, fst, cc);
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
                    Real Gam = 0;
                    for (int F = 0; F < 3; ++F) Gam += eps[F] * PetscRealPart(in[F]);
                    // eps_F (in_F + K_F . s) = f_F Gam
                    Real A[3][3];
                    for (int F = 0; F < 3; ++F) {
                        rhs[F] = wF[F] / tot * Gam * eps[F] - PetscRealPart(in[F]);
                        for (int e = 0; e < 3; ++e) A[F][e] = K[F][e];
                    }
                    // Minimum-norm solution: (A^T A + w w^T) s = A^T rhs, w the null vector.
                    Real nv[3] = {A[0][1] * A[1][2] - A[0][2] * A[1][1], A[0][2] * A[1][0] - A[0][0] * A[1][2],
                                  A[0][0] * A[1][1] - A[0][1] * A[1][0]};
                    Real nn = nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2];
                    if (nn == 0) continue;
                    Real Mx[3][3], b3[3];
                    for (int i = 0; i < 3; ++i) {
                        b3[i] = 0;
                        for (int F = 0; F < 3; ++F) b3[i] += A[F][i] * rhs[F];
                        for (int j = 0; j < 3; ++j) {
                            Mx[i][j] = nv[i] * nv[j] / nn;
                            for (int F = 0; F < 3; ++F) Mx[i][j] += A[F][i] * A[F][j];
                        }
                    }
                    Real sol[3];
                    small_solve3(Mx, b3, sol);
                    for (int e = 0; e < 3; ++e) at(seg[e], 1u << ((e + 1) % 3) | 1u << ((e + 2) % 3), cc) = sol[e];
                }
            } else if (k == 0) {
                // A 0-form at a box vertex: any value is consistent; take the
                // mean of the three box-edge neighbours (the value that gives
                // the derivative the minimum-norm box-edge segments).
                for (int cc = 0; cc < r; ++cc) {
                    PetscScalar sum = 0;
                    for (int e = 0; e < 3; ++e) {
                        int p[3] = {v[0], v[1], v[2]};
                        p[e] = ((high >> e) & 1u) ? static_cast<int>(g.N[e]) - 1 : 0;
                        sum += at(p, 7u, cc);
                    }
                    at(v, 7u, cc) = sum / Scalar(3);
                }
            }
        }
    }
    DECLIB_PETSC(VecRestoreArrayRead(measure, &mv));
    DECLIB_PETSC(VecRestoreArray(local, &l));
    exchange_layers(dm, local, g, true);
}

} // namespace declib::stag::detail
