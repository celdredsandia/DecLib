// Internal: per-axis tables of the mimetic Galerkin difference (MGD) basis.
//
// On one axis, a source complex (primal or dual) has nodes y_0 < y_1 < ...
// and intervals [y_s, y_{s+1}] between them. The nodal (0-form) functions
// phi_t of odd degree p = 2m - 1 are the Galerkin difference cardinal
// functions of Banks and Hagstrom: on interval s a nodal field is the
// degree-p Lagrange interpolant through the p + 1 nodes st(s), ..., st(s) + p
// with st(s) = s - m + 1, shifted inward next to a wall (the extrapolation
// closure: no ghost dofs). The edge (1-form) functions are
// e_t = -sum_{l <= t} phi_l', piecewise of degree p - 1 and histopolating
// (int over interval s of e_t = delta_st), so the derivative of a nodal
// reconstruction is the edge reconstruction of its coboundary. At p = 1 the
// functions are the hat functions and the cell indicators divided by the
// cell widths: the 1D Whitney forms.
//
// Nodes and intervals in storage indices (the index along the axis of the
// DMStag point that holds the dof):
//
// - Primal: node t is vertex t, interval s is primal cell s.
// - Dual, bounded axis: node 0 is the low wall vertex, node t (1 <= t <= N)
//   the centre of primal cell t - 1, node N + 1 the high wall vertex;
//   interval s is the dual cell crossing primal vertex s (half cells at the
//   walls). The wall nodes are not dofs: they are the extended boundary
//   cells (storage -1 and N), which hold natural boundary data.
// - Dual, periodic axis: node t is the centre of primal cell t - 1,
//   interval s the dual cell crossing primal vertex s.
//
// Periodic axes use unwrapped node numbers internally; the storage indices
// are wrapped into [0, N).
#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/core/types.hpp"
#include "declib/stag/axis_grid.hpp"

namespace declib::stag::detail {

struct AxisBasis {
    int p = 1;          // odd degree of the nodal functions
    int N = 1;          // primal cells of the axis
    int M = 1;          // intervals of the source complex
    bool dual = false;  // nodes of the dual complex
    bool periodic = true;
    AxisGrid grid;

    // The basis of degree `p` on the primal (dual false) or dual nodes of
    // `g`. Throws TypeError when the axis has fewer than p + 1 cells.
    static AxisBasis make(const AxisGrid& g, bool dual, int p)
    {
        if (p < 1 || p % 2 == 0) throw Error("AxisBasis: the degree must be odd and positive");
        if (g.N < p + 1)
            throw TypeError("HodgeStar: the Galerkin scheme of order " + std::to_string(p + 1) +
                            " needs at least " + std::to_string(p + 1) + " cells along every axis, not " +
                            std::to_string(g.N));
        AxisBasis b;
        b.p = p;
        b.N = g.N;
        b.dual = dual;
        b.periodic = g.periodic;
        b.grid = g;
        b.M = g.periodic ? g.N : (dual ? g.N + 1 : g.N);
        return b;
    }

    [[nodiscard]] int m() const { return (p + 1) / 2; }

    // Position of node t (unwrapped on periodic axes).
    [[nodiscard]] Real node(int t) const
    {
        if (!dual) return grid.vertex(t);
        if (!periodic) {
            if (t <= 0) return grid.vertex(0);
            if (t >= M) return grid.vertex(N);
        }
        return grid.centre(t - 1);
    }

    // First node of the stencil of interval s.
    [[nodiscard]] int stencil_start(int s) const
    {
        const int st = s - m() + 1;
        return periodic ? st : std::clamp(st, 0, M - p);
    }

    // True for the wall nodes of a bounded dual axis (extended boundary cells).
    [[nodiscard]] bool extended(int t) const { return dual && !periodic && (t == 0 || t == M); }

    [[nodiscard]] int wrap(int t) const { return ((t % N) + N) % N; }

    // Storage index of node t (-1 and N for the extended boundary cells).
    [[nodiscard]] int node_storage(int t) const
    {
        const int s = dual ? t - 1 : t;
        return periodic ? wrap(s) : s;
    }

    // Storage index of the edge function of interval t.
    [[nodiscard]] int edge_storage(int t) const { return periodic ? wrap(t) : t; }

    // The values on interval s at x of the p + 1 nodal functions of nodes
    // stencil_start(s) + l and of the p edge functions of intervals
    // stencil_start(s) + l (all other functions vanish there).
    void eval(int s, Real x, Real* phi, Real* e) const
    {
        const int st = stencil_start(s);
        Real y[8];
        for (int l = 0; l <= p; ++l) y[l] = node(st + l);
        Real dphi[8];
        for (int l = 0; l <= p; ++l) {
            Real v = 1, dv = 0;
            for (int r = 0; r <= p; ++r) {
                if (r == l) continue;
                v *= (x - y[r]) / (y[l] - y[r]);
                Real t = 1 / (y[l] - y[r]);
                for (int q = 0; q <= p; ++q)
                    if (q != l && q != r) t *= (x - y[q]) / (y[l] - y[q]);
                dv += t;
            }
            phi[l] = v;
            dphi[l] = dv;
        }
        Real acc = 0;
        for (int l = 0; l < p; ++l) {
            acc += dphi[l];
            e[l] = -acc;
        }
    }

    // Weights of the degree-p extrapolation of a field from the p + 1
    // nodes next to wall node t (t = 0: nodes 1..p+1; t = M: nodes
    // M-p-1..M-1) to the wall: value(t) = sum_l w[l] value(first + l).
    // Returns the first node.
    int wall_extrapolation(int t, Real* w) const
    {
        const int first = t == 0 ? 1 : M - p - 1;
        const Real x = node(t);
        for (int l = 0; l <= p; ++l) {
            Real v = 1;
            for (int r = 0; r <= p; ++r)
                if (r != l) v *= (x - node(first + r)) / (node(first + l) - node(first + r));
            w[l] = v;
        }
        return first;
    }
};

} // namespace declib::stag::detail
