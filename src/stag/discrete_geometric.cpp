// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/discrete_geometric.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "stag/cell_field.hpp"
#include "stag/measure_reader.hpp"
#include "stag/reference_grid.hpp"
#include "stag/small_matrix.hpp"
#include "stag/stencil.hpp"

namespace declib::detail {

namespace {

using stag::AxisGrid;
using stag::complement_sign;
using V3 = std::array<Real, 3>;
using M3 = std::array<Real, 9>; // row-major

V3 operator+(const V3& u, const V3& v) { return {u[0] + v[0], u[1] + v[1], u[2] + v[2]}; }
V3 operator-(const V3& u, const V3& v) { return {u[0] - v[0], u[1] - v[1], u[2] - v[2]}; }
V3 operator*(Real s, const V3& v) { return {s * v[0], s * v[1], s * v[2]}; }
Real dot(const V3& u, const V3& v) { return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]; }
V3 cross(const V3& u, const V3& v)
{
    return {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
}
Real norm(const V3& v) { return std::sqrt(dot(v, v)); }
V3 mid(const V3& u, const V3& v) { return Real(0.5) * (u + v); }
// Rotation by -90 degrees in the plane: the outward normal of a curve
// traversed counterclockwise, as a vector area of a 1D piece in 2D.
V3 rot_cw(const V3& v) { return {v[1], -v[0], 0}; }
// Vector area of the closed polygon p0 p1 p2 p3.
V3 quad_area(const V3& p0, const V3& p1, const V3& p2, const V3& p3) { return Real(0.5) * cross(p2 - p0, p3 - p1); }

M3 outer(const V3& u, const V3& v)
{
    M3 m{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) m[i * 3 + j] = u[i] * v[j];
    return m;
}
void add_to(M3& m, const M3& d, Real s = 1)
{
    for (int i = 0; i < 9; ++i) m[i] += s * d[i];
}
V3 mul(const M3& m, const V3& v)
{
    return {m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2]};
}
// Rows of the inverse of the matrix with columns c0, c1, c2 (the dual basis).
std::array<V3, 3> dual_basis(const V3& c0, const V3& c1, const V3& c2)
{
    const Real det = dot(c0, cross(c1, c2));
    if (!(std::abs(det) > 0)) throw Error("HodgeStar: degenerate cell in the discrete geometric star");
    return {(1 / det) * cross(c1, c2), (1 / det) * cross(c2, c0), (1 / det) * cross(c0, c1)};
}

// A part of the region of one dof: a fraction of its volume, a point for a
// material that is a function of x, and the primal n-cell it lies in (for
// piecewise-constant materials).
struct Sub {
    Real frac = 1;
    V3 x{};
    int cell[3] = {0, 0, 0};
};

// A dof of a source n-cell: its local face (axes and sides as in
// galerkin.cpp), whether it is a dof (cut dual cells lose the faces that
// lie in the wall), its measurement vector a and partner vector b, and the
// parts of its region.
struct Dof {
    unsigned axes = 0, side = 0;
    bool present = true;
    V3 a{}, b{};
    Sub sub[4];
    int nsub = 0;
};

// Points of the reference grid, mapped in batches.
class Points {
public:
    Points(int n, const MappedGeometry* mapped) : n_(n), mapped_(mapped) {}
    int add(const V3& xi)
    {
        for (int a = 0; a < n_; ++a) xi_.push_back(xi[a]);
        return static_cast<int>(xi_.size() / n_) - 1;
    }
    void run(bool jac)
    {
        const std::size_t P = xi_.size() / n_;
        x_.assign(xi_.size(), 0);
        if (mapped_) {
            mapped_->map(xi_, x_);
        } else {
            x_ = xi_;
        }
        if (jac) {
            J_.assign(P * n_ * n_, 0);
            if (mapped_) {
                mapped_->jacobian(xi_, J_);
            } else {
                for (std::size_t p = 0; p < P; ++p)
                    for (int a = 0; a < n_; ++a) J_[p * n_ * n_ + a * n_ + a] = 1;
            }
        }
    }
    V3 x(int id) const
    {
        V3 v{};
        for (int a = 0; a < n_; ++a) v[a] = x_[static_cast<std::size_t>(id * n_ + a)];
        return v;
    }
    // J d for a reference direction d.
    V3 jd(int id, const V3& d) const
    {
        V3 v{};
        const Real* J = &J_[static_cast<std::size_t>(id * n_ * n_)];
        for (int i = 0; i < n_; ++i)
            for (int b = 0; b < n_; ++b) v[i] += J[i * n_ + b] * d[b];
        return v;
    }
    void clear()
    {
        xi_.clear();
        x_.clear();
        J_.clear();
    }

private:
    int n_;
    const MappedGeometry* mapped_;
    std::vector<Real> xi_, x_, J_;
};

// The geometry as the kernel sees it.
struct Context {
    int n = 0;
    std::array<AxisGrid, 3> G;
    const MappedGeometry* mapped = nullptr;
    bool barycentric = false;
    std::function<V3(unsigned, const int*)> barycentre;
    std::vector<double> gx, gw;

    // Reference position of the dual vertex of the primal cell spanning S at idx.
    V3 ref(unsigned S, const int* idx) const
    {
        V3 v{};
        for (int a = 0; a < n; ++a) v[a] = ((S >> a) & 1u) ? G[a].centre(idx[a]) : G[a].vertex(idx[a]);
        return v;
    }
};

// Per-cell evaluation of points: images of reference positions (batched)
// and dual vertices (barycentres with barycentric placement).
class CellPoints {
public:
    explicit CellPoints(const Context& c) : c_(c), pts_(c.n, c.mapped) {}
    // The image of the reference position of (S, idx).
    int image(unsigned S, const int* idx)
    {
        ids_.push_back(pts_.add(c_.ref(S, idx)));
        bary_.push_back(false);
        bval_.push_back({});
        return static_cast<int>(ids_.size()) - 1;
    }
    // The dual vertex of the primal cell spanning S at idx.
    int dual_vertex(unsigned S, const int* idx)
    {
        if (!c_.barycentric || S == 0) return image(S, idx);
        ids_.push_back(-1);
        bary_.push_back(true);
        bval_.push_back(c_.barycentre(S, idx));
        return static_cast<int>(ids_.size()) - 1;
    }
    void run() { pts_.run(false); }
    V3 operator[](int i) const
    {
        return bary_[static_cast<std::size_t>(i)] ? bval_[static_cast<std::size_t>(i)] : pts_.x(ids_[static_cast<std::size_t>(i)]);
    }
    void clear()
    {
        pts_.clear();
        ids_.clear();
        bary_.clear();
        bval_.clear();
    }

private:
    const Context& c_;
    Points pts_;
    std::vector<int> ids_;
    std::vector<char> bary_;
    std::vector<V3> bval_;
};

// Index of the 3D edge along axis a whose corner bits (on the other axes)
// are given by the bit mask `bits`: 4 a + bit(o0) + 2 bit(o1), o0 < o1.
int edge_id(int a, unsigned bits)
{
    const int o0 = a == 0 ? 1 : 0, o1 = a == 2 ? 1 : 2;
    return 4 * a + static_cast<int>((bits >> o0) & 1u) + 2 * static_cast<int>((bits >> o1) & 1u);
}

// A hexahedral cell in index space (a primal 3-cell or a dual 3-cell) for
// the edge construction: corners (bit a: high end along axis a), face points
// (face f = 2 c + side), the centre, and the sliver of each curved segment
// from a face point to the centre (1/2 int x cross dx minus the straight
// segment's share).
struct Hex {
    V3 X[8], xX[8], P[6], xP[6], C, xC, sl[6];
    bool edge[12];
    // Position of the edge point along each edge, from its low corner:
    // 1/2 (the chord midpoint), or 0 or 1 for a half dual edge of a cut
    // cell, whose partner crosses it at the wall end.
    Real lambda[12];
};

// The edge construction on a hexahedron: a = chords, b = vector areas of the
// virtual partner pieces m -> P_F1 -> C -> P_F2 (m the chord midpoint),
// corrected face by face so that sum b a^T is a multiple of the identity.
void edge_vectors_3d(const Hex& h, Dof* dofs)
{
    for (int e = 0; e < 12; ++e) {
        Dof& d = dofs[e];
        if (!h.edge[e]) continue;
        const int a = e / 4, o0 = a == 0 ? 1 : 0, o1 = a == 2 ? 1 : 2;
        const unsigned s0 = e & 1, s1 = (e >> 1) & 1;
        const unsigned lo = (s0 << o0) | (s1 << o1), hi = lo | (1u << a);
        d.a = h.X[hi] - h.X[lo];
        const Real l = h.lambda[e];
        const V3 m = h.X[lo] + l * d.a, xm = h.xX[lo] + l * (h.xX[hi] - h.xX[lo]);
        int f1 = 2 * o0 + static_cast<int>(s0), f2 = 2 * o1 + static_cast<int>(s1);
        if (quad_area(xm, h.xP[f1], h.xC, h.xP[f2])[a] < 0) std::swap(f1, f2);
        d.b = quad_area(m, h.P[f1], h.C, h.P[f2]) + h.sl[f1] - h.sl[f2];
    }
    // Face corrections. The defect of face F (with corner loop x_k and face
    // point p, triangles t = (x_k, x_k+1, p) with vector areas a_t) is
    // D_F = -1/3 sum_t a_t (p - m_t)^T, and the cell has
    // sum b a^T = V I + sum_F sigma_F D_F. Writing D_F + kappa I with
    // (D_F + kappa I) nu = 0 (nu the unit normal of the chord loop) as
    // g_1 b_1^T + g_2 b_2^T over the bimedians b_1, b_2 of the face moves
    // g_1 / 2, g_2 / 2 onto the pieces of its edges; the two cells of an
    // interior face apply opposite moves, so the dual faces are unchanged.
    for (int f = 0; f < 6; ++f) {
        const int c = f / 2;
        const unsigned side = f & 1;
        const int o0 = c == 0 ? 1 : 0, o1 = c == 2 ? 1 : 2;
        const unsigned base = side << c;
        const int ea[2] = {edge_id(o0, base), edge_id(o0, base | (1u << o1))};
        const int eb[2] = {edge_id(o1, base), edge_id(o1, base | (1u << o0))};
        if (!h.edge[ea[0]] || !h.edge[ea[1]] || !h.edge[eb[0]] || !h.edge[eb[1]]) continue;
        unsigned loop[4] = {base, base | (1u << o0), base | (1u << o0) | (1u << o1), base | (1u << o1)};
        if (c == 1) std::swap(loop[1], loop[3]); // normal +e_c in reference space
        const V3& p = h.P[f];
        M3 D{};
        V3 aF{};
        for (int t = 0; t < 4; ++t) {
            const V3& x0 = h.X[loop[t]];
            const V3& x1 = h.X[loop[(t + 1) % 4]];
            const V3 at = Real(0.5) * cross(x1 - x0, p - x0);
            aF = aF + at;
            add_to(D, outer(at, p - mid(x0, x1)), Real(-1) / 3);
        }
        const V3 nu = (1 / norm(aF)) * aF;
        const Real kappa = -dot(nu, mul(D, nu));
        for (int i = 0; i < 3; ++i) D[i * 4] += kappa;
        const V3 b1 = Real(0.5) * (dofs[ea[0]].a + dofs[ea[1]].a);
        const V3 b2 = Real(0.5) * (dofs[eb[0]].a + dofs[eb[1]].a);
        const auto r = dual_basis(b1, b2, nu);
        const V3 g1 = mul(D, r[0]), g2 = mul(D, r[1]);
        const Real sigma = side ? Real(-0.5) : Real(0.5); // -sigma_F / 2
        for (int e : ea) dofs[e].b = dofs[e].b + sigma * g1;
        for (int e : eb) dofs[e].b = dofs[e].b + sigma * g2;
    }
}

// The face construction for one (n-1)-cell: a = its vector area (oriented
// as the dof), T = int x n^T over it, p its point on the partner chord, C
// the centre of the cell and s = +-1 the orientation of the chord p - C
// relative to a. The point p is moved, by the same amount from both
// cells, so that the defect p a^T - T becomes kappa I plus a part that
// vanishes on planar faces.
V3 face_partner(const V3& aF, const M3& T, const V3& p, const V3& C, Real s)
{
    M3 E = outer(p, aF);
    add_to(E, T, -1);
    const Real an = norm(aF);
    const V3 nu = (1 / an) * aF;
    // kappa = tr(E (I - nu nu^T)) / 2
    const V3 En = mul(E, nu);
    const Real kappa = Real(0.5) * (E[0] + E[4] + E[8] - dot(nu, En));
    const V3 delta = (-1 / an) * (En - kappa * nu);
    return s * (p + delta - C);
}

// Gauss points on the reference rectangle at `xi0` spanning axes u < v over
// [lo, hi] (each extent positive): adds int J e_u x J e_v and int x n^T.
void integrate_rectangle(const Context& c, Points& pts, V3 xi0, int u, int v, Real ulo, Real uhi, Real vlo, Real vhi,
                         V3& area, M3& T)
{
    pts.clear();
    const int q = static_cast<int>(c.gx.size());
    for (int i = 0; i < q; ++i)
        for (int j = 0; j < q; ++j) {
            V3 xi = xi0;
            xi[u] = ulo + c.gx[i] * (uhi - ulo);
            xi[v] = vlo + c.gx[j] * (vhi - vlo);
            pts.add(xi);
        }
    pts.run(true);
    V3 eu{}, ev{};
    eu[u] = 1;
    ev[v] = 1;
    for (int i = 0; i < q; ++i)
        for (int j = 0; j < q; ++j) {
            const int id = i * q + j;
            const Real w = c.gw[i] * c.gw[j] * (uhi - ulo) * (vhi - vlo);
            const V3 nn = w * cross(pts.jd(id, eu), pts.jd(id, ev));
            area = area + nn;
            add_to(T, outer(pts.x(id), nn));
        }
}

// The same on the bilinear patch through q00, q10, q01, q11, with the
// normal multiplied by `orient`.
void integrate_bilinear(const Context& c, const V3& q00, const V3& q10, const V3& q01, const V3& q11, Real orient,
                        V3& area, M3& T)
{
    const int q = static_cast<int>(c.gx.size());
    for (int i = 0; i < q; ++i)
        for (int j = 0; j < q; ++j) {
            const Real s = c.gx[i], t = c.gx[j];
            const V3 x = ((1 - s) * (1 - t)) * q00 + (s * (1 - t)) * q10 + ((1 - s) * t) * q01 + (s * t) * q11;
            const V3 xs = (1 - t) * (q10 - q00) + t * (q11 - q01);
            const V3 xt = (1 - s) * (q01 - q00) + s * (q11 - q10);
            const V3 nn = (orient * c.gw[i] * c.gw[j]) * cross(xs, xt);
            area = area + nn;
            add_to(T, outer(x, nn));
        }
}

// 1/2 int x cross dx along the image of the reference segment xi0 -> xi1,
// minus 1/2 x0 cross x1: zero for a straight segment.
V3 sliver(const Context& c, Points& pts, const V3& xi0, const V3& xi1)
{
    if (!c.mapped || c.n < 3) return {};
    pts.clear();
    const int q = static_cast<int>(c.gx.size());
    pts.add(xi0);
    pts.add(xi1);
    for (int i = 0; i < q; ++i) pts.add(xi0 + c.gx[i] * (xi1 - xi0));
    pts.run(true);
    V3 s{};
    for (int i = 0; i < q; ++i) s = s + (Real(0.5) * c.gw[i]) * cross(pts.x(2 + i), pts.jd(2 + i, xi1 - xi0));
    return s - Real(0.5) * cross(pts.x(0), pts.x(1));
}

// The cell matrix sum_r |tau_r| w_i(tau_r) . K_r w_j(tau_r) of the present
// dofs, with K_r = sum_parts frac Kpart (a symmetric 3 x 3 matrix, `kmat` per part).
void cell_matrix(int n, const std::vector<Dof>& dofs, const std::vector<std::array<Real, 9>>& kmat,
                 std::vector<Real>& M)
{
    const int m = static_cast<int>(dofs.size());
    M.assign(static_cast<std::size_t>(m * m), 0);
    std::vector<Real> t(static_cast<std::size_t>(m));
    Real V = 0;
    for (int r = 0; r < m; ++r) {
        if (!dofs[r].present) continue;
        t[r] = dot(dofs[r].a, dofs[r].b);
        if (!(t[r] > 0))
            throw Error("HodgeStar: a cell is too distorted for the discrete geometric star (a . b <= 0)");
        V += t[r] / n;
    }
    std::vector<V3> w(static_cast<std::size_t>(m));
    std::size_t part = 0;
    for (int r = 0; r < m; ++r) {
        if (!dofs[r].present) continue;
        const Dof& dr = dofs[r];
        for (int i = 0; i < m; ++i) {
            if (!dofs[i].present) continue;
            const V3& bi = dofs[i].b;
            w[i] = (1 / V) * (bi - (dot(dr.a, bi) / t[r]) * dr.b);
            if (i == r) w[i] = w[i] + (1 / t[r]) * dr.b;
        }
        std::array<Real, 9> K{};
        for (int p = 0; p < dr.nsub; ++p)
            for (int a = 0; a < 9; ++a) K[a] += dr.sub[p].frac * kmat[part + p][a];
        part += dr.nsub;
        const Real vol = t[r] / n;
        for (int i = 0; i < m; ++i) {
            if (!dofs[i].present) continue;
            for (int j = i; j < m; ++j) {
                if (!dofs[j].present) continue;
                Real s = 0;
                for (int a = 0; a < n; ++a)
                    for (int b = 0; b < n; ++b) s += w[i][a] * K[a * 3 + b] * w[j][b];
                M[i * m + j] += vol * s;
                if (j != i) M[j * m + i] += vol * s;
            }
        }
    }
}

// The 3 x 3 matrix acting on the reconstructed vector of a part, from the
// n x n material matrix K (identity without material). For the 2D Flux
// proxy the reconstructed vector is the edge vector, the flux proxy rotated
// by a quarter turn R, so the matrix is R K R^T.
std::array<Real, 9> matrix_of(const Real* K, int n, bool swap2)
{
    std::array<Real, 9> M{1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (!K) return M;
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) M[a * 3 + b] = K[a * n + b];
    if (swap2) {
        M[0] = K[3];
        M[4] = K[0];
        M[1] = -K[1];
        M[3] = -K[2];
    }
    return M;
}

// Material values at points (pwc: at the centre of the primal n-cell).
class MaterialEval {
public:
    MaterialEval(const Context& c, const Material* m) : c_(c), m_(m), pts_(c.n, c.mapped)
    {
        if (m_) nmat_ = c.n * c.n;
    }
    // Values per part: the n x n matrix (Material::matrix()), 0 without material.
    int components() const { return nmat_; }
    // Values (nmat per point) of the parts, in order.
    void evaluate(const std::vector<const Sub*>& parts, std::vector<Real>& out)
    {
        out.assign(parts.size() * static_cast<std::size_t>(std::max(nmat_, 1)), 1);
        if (!m_) return;
        const int n = c_.n;
        std::vector<V3> x(parts.size());
        if (m_->is_piecewise_constant()) {
            pts_.clear();
            for (const Sub* s : parts) {
                V3 xi{};
                for (int a = 0; a < n; ++a) {
                    int cc = s->cell[a];
                    if (c_.G[a].periodic) cc = ((cc % c_.G[a].N) + c_.G[a].N) % c_.G[a].N;
                    xi[a] = c_.G[a].centre(cc);
                }
                pts_.add(xi);
            }
            pts_.run(false);
            for (std::size_t p = 0; p < parts.size(); ++p) x[p] = pts_.x(static_cast<int>(p));
        } else {
            for (std::size_t p = 0; p < parts.size(); ++p) x[p] = parts[p]->x;
        }
        for (std::size_t p = 0; p < parts.size(); ++p) {
            std::span<Real> o(&out[p * static_cast<std::size_t>(nmat_)], static_cast<std::size_t>(nmat_));
            m_->matrix_at(std::span<const Real>(x[p].data(), static_cast<std::size_t>(n)), o);
        }
        // On an orthogonal map the components of a diagonal tensor act along
        // the grid lines: the frame at the reference point of each part
        // (Newton's method on the map from the centre of its primal n-cell).
        if (!(c_.mapped && c_.mapped->is_orthogonal() && n > 1 && m_->is_tensor() && !m_->is_full_tensor())) return;
        for (std::size_t p = 0; p < parts.size(); ++p) {
            Real xi[3] = {0, 0, 0}, y[3] = {0, 0, 0}, J[9];
            for (int a = 0; a < n; ++a) xi[a] = c_.G[a].centre(parts[p]->cell[a]);
            const std::span<const Real> xs(xi, static_cast<std::size_t>(n));
            const std::span<Real> Js(J, static_cast<std::size_t>(n * n));
            for (int it = 0; it < 8 && !m_->is_piecewise_constant(); ++it) {
                c_.mapped->map(xs, std::span<Real>(y, static_cast<std::size_t>(n)));
                c_.mapped->jacobian(xs, Js);
                Real r[3] = {0, 0, 0}, rn = 0, xn = 0;
                for (int a = 0; a < n; ++a) {
                    r[a] = x[p][a] - y[a];
                    rn += r[a] * r[a];
                    xn += x[p][a] * x[p][a];
                }
                if (rn <= Real(1e-28) * (1 + xn)) break;
                if (!stag::detail::solve_small(J, n, r)) break;
                for (int a = 0; a < n; ++a) xi[a] += r[a];
            }
            c_.mapped->jacobian(xs, Js);
            stag::detail::rotate_to_grid_frame(J, n, &out[p * static_cast<std::size_t>(nmat_)]);
        }
    }

private:
    const Context& c_;
    const Material* m_;
    Points pts_;
    int nmat_ = 0;
};

} // namespace

Mat discrete_geometric_star(DM xdm, DM ydm, const Geometry& geometry, Complex source, int k, int ncomp, int q,
                            const Material* material, GalerkinProxy proxy, MatType type, bool row_signs)
{
    Context c;
    c.n = geometry.topology().dimension();
    const int n = c.n;
    std::optional<std::array<AxisGrid, 3>> grids = stag::axis_grids(geometry);
    if (!grids) {
        grids = stag::reference_axis_grids(geometry);
        c.mapped = dynamic_cast<const MappedGeometry*>(&geometry);
        if (!grids || !c.mapped)
            throw TypeError(
                "HodgeStar: the discrete geometric scheme needs a rectilinear or structured mapped geometry");
        c.barycentric = c.mapped->dual_placement() == DualPlacement::Barycentric;
        if (c.barycentric) {
            if (const auto* g = dynamic_cast<const stag::GridMappedGeometry<2>*>(&geometry))
                c.barycentre = [g](unsigned S, const int* i) {
                    const auto b = g->barycentre(S, {i[0], i[1]});
                    return V3{b[0], b[1], 0};
                };
            else if (const auto* g3 = dynamic_cast<const stag::GridMappedGeometry<3>*>(&geometry))
                c.barycentre = [g3](unsigned S, const int* i) {
                    const auto b = g3->barycentre(S, {i[0], i[1], i[2]});
                    return V3{b[0], b[1], b[2]};
                };
            else
                c.barycentric = false; // 1D: only diagonal stars
        }
    }
    if (q < 1) throw TypeError("HodgeStar: the discrete geometric scheme needs at least one quadrature point");
    PetscInt sw = 0;
    DECLIB_PETSC(DMStagGetStencilWidth(xdm, &sw));
    if (sw < 1)
        throw TypeError("HodgeStar: the discrete geometric scheme needs a topology stencil width of at least 1");
    c.G = *grids;
    stag::detail::gauss_legendre(q, c.gx, c.gw);
    const auto& G = c.G;
    const unsigned all = (1u << n) - 1u;
    const bool primal = source == Complex::Primal;
    const bool tensor = material && material->is_tensor();
    if (tensor && proxy == GalerkinProxy::None) throw Error("discrete_geometric_star: a tensor material needs a proxy");

    const auto xl = stag::detail::local_layout(xdm);
    const auto yl = stag::detail::local_layout(ydm);
    const auto xs = stag::detail::slots_of(xdm, n);
    const auto ys = stag::detail::slots_of(ydm, n);
    std::array<stag::detail::Box, stag::detail::max_strata> owned;
    for (unsigned T = 0; T <= all; ++T) owned[stag::detail::stratum_index(T, n)] = stag::detail::owned_cells(ydm, T);
    auto stratum_of = [&](unsigned axes) { return primal ? axes : (all & ~axes); };
    auto is_owned = [&](unsigned T, const int* o) {
        const auto& b = owned[stag::detail::stratum_index(T, n)];
        for (int a = 0; a < n; ++a)
            if (o[a] < b.lo[a] || o[a] >= b.hi[a]) return false;
        return true;
    };

    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    MaterialEval meval(c, material);
    const int nmat = std::max(meval.components(), 1);
    const bool swap2 = n == 2 && proxy == GalerkinProxy::Flux;

    PetscInt c0[3] = {0, 0, 0}, cm[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetCorners(ydm, &c0[0], &c0[1], &c0[2], &cm[0], &cm[1], &cm[2], nullptr, nullptr, nullptr));

    // Degrees 0 and n: diagonal, the measure ratio times the material
    // averaged over the n-cell of the pair.
    if (k == 0 || k == n) {
        const bool cells = (k == n) == primal; // the n-cell of the pair is a primal cell
        const unsigned T = cells ? all : 0;
        const unsigned A = primal ? T : (all & ~T);
        const CellSet from{source, k}, to{opposite(source), n - k};
        MeasureReader num(geometry.measure(to), n), den(geometry.measure(from), n);
        const Real sg = row_signs ? complement_sign(A, n) : 1;
        const auto b = owned[stag::detail::stratum_index(T, n)];
        Points pts(n, c.mapped);
        std::vector<Sub> subs;
        std::vector<const Sub*> parts;
        std::vector<Real> wv, vol;
        int idx[3] = {0, 0, 0};
        for (idx[2] = b.lo[2]; idx[2] < b.hi[2]; ++idx[2])
            for (idx[1] = b.lo[1]; idx[1] < b.hi[1]; ++idx[1])
                for (idx[0] = b.lo[0]; idx[0] < b.hi[0]; ++idx[0]) {
                    Real w = 1;
                    if (material) {
                        subs.clear();
                        vol.clear();
                        if (cells) {
                            Sub s;
                            for (int a = 0; a < n; ++a) s.cell[a] = idx[a];
                            pts.clear();
                            pts.add(c.ref(all, idx));
                            pts.run(false);
                            s.x = pts.x(0);
                            subs.push_back(s);
                            vol.push_back(1);
                        } else {
                            // The parts of the dual cell around the vertex, one per primal n-cell.
                            pts.clear();
                            for (unsigned o = 0; o <= all; ++o) {
                                Sub s;
                                V3 xi{};
                                Real rv = 1;
                                bool in = true;
                                for (int a = 0; a < n; ++a) {
                                    const int bit = static_cast<int>((o >> a) & 1u);
                                    const int cc = idx[a] - 1 + bit;
                                    if (!G[a].periodic && (cc < 0 || cc >= G[a].N)) in = false;
                                    s.cell[a] = cc;
                                    const Real v = G[a].vertex(idx[a]), ce = G[a].centre(cc);
                                    xi[a] = Real(0.5) * (v + ce);
                                    rv *= std::abs(ce - v);
                                }
                                if (!in) continue;
                                pts.add(xi);
                                subs.push_back(s);
                                vol.push_back(rv);
                            }
                            pts.run(true);
                            for (std::size_t p = 0; p < subs.size(); ++p) {
                                subs[p].x = pts.x(static_cast<int>(p));
                                Real J[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
                                V3 e[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                                for (int a = 0; a < n; ++a) {
                                    const V3 col = pts.jd(static_cast<int>(p), e[a]);
                                    for (int i = 0; i < n; ++i) J[i * n + a] = col[i];
                                }
                                vol[p] *= std::abs(stag::detail::minor_det(J, n, all, all));
                            }
                        }
                        parts.clear();
                        for (const auto& s : subs) parts.push_back(&s);
                        meval.evaluate(parts, wv);
                        Real sw0 = 0, sv = 0;
                        for (std::size_t p = 0; p < subs.size(); ++p) {
                            sw0 += vol[p] * wv[p * static_cast<std::size_t>(nmat)];
                            sv += vol[p];
                        }
                        w = sw0 / sv;
                    }
                    const Real v = sg * w * num(T, idx) / den(T, idx);
                    for (int cc = 0; cc < ncomp; ++cc) {
                        ri.push_back(yl.index(idx[0], idx[1], idx[2], ys.s[stag::detail::stratum_index(T, n)][cc]));
                        ci.push_back(xl.index(idx[0], idx[1], idx[2], xs.s[stag::detail::stratum_index(T, n)][cc]));
                        vals.push_back(v);
                    }
                }
        return assemble_coo_local(ydm, xdm, ri, ci, vals, type);
    }
    if (!(k == 1 || (n == 3 && k == 2))) throw Error("discrete_geometric_star: unsupported degree");
    const bool edges = k == 1; // the edge construction (else the face construction, 3D)
    if (n == 3 && tensor && proxy != (edges ? GalerkinProxy::OneForm : GalerkinProxy::Flux))
        throw Error("discrete_geometric_star: unexpected material proxy");

    // Local dofs of a source cell, in the order of galerkin.cpp's faces
    // (k-cells of the cell, by axes then sides).
    std::vector<Dof> proto;
    for (unsigned A = 0; A <= all; ++A) {
        if (std::popcount(A) != k) continue;
        const unsigned others = all & ~A;
        for (unsigned s = 0; s <= others; ++s)
            if ((s & ~others) == 0) {
                Dof d;
                d.axes = A;
                d.side = s;
                proto.push_back(d);
            }
    }
    const int nd = static_cast<int>(proto.size());
    // Map from the construction's numbering to proto.
    auto local_of = [&](unsigned A, unsigned s) {
        for (int i = 0; i < nd; ++i)
            if (proto[i].axes == A && proto[i].side == s) return i;
        throw Error("discrete_geometric_star: missing local dof");
    };
    std::vector<int> from_edge(static_cast<std::size_t>(n == 3 ? 12 : 4)), from_face(6);
    if (n == 3) {
        for (int e = 0; e < 12; ++e) {
            const int a = e / 4, o0 = a == 0 ? 1 : 0, o1 = a == 2 ? 1 : 2;
            const unsigned s = ((e & 1u) << o0) | (((e >> 1) & 1u) << o1);
            if (edges) from_edge[e] = local_of(1u << a, s);
        }
        if (!edges)
            for (int f = 0; f < 6; ++f) from_face[f] = local_of(all & ~(1u << (f / 2)), (f & 1u) << (f / 2));
    } else {
        for (int e = 0; e < 4; ++e) {
            const int a = e / 2, o = 1 - a;
            from_edge[e] = local_of(1u << a, (e & 1u) << o);
        }
    }

    // Range of source cells per axis (as galerkin.cpp).
    int lo[3] = {0, 0, 0}, hi[3] = {1, 1, 1};
    for (int a = 0; a < n; ++a) {
        const int s = static_cast<int>(c0[a]), m = static_cast<int>(cm[a]), N = G[a].N;
        if (primal) {
            lo[a] = s - 1;
            hi[a] = s + m;
            if (!G[a].periodic) {
                lo[a] = std::max(lo[a], 0);
                hi[a] = std::min(hi[a], N);
            }
        } else {
            lo[a] = s;
            hi[a] = s + m + 1;
            if (!G[a].periodic) hi[a] = std::min(hi[a], N + 1);
        }
    }

    CellPoints cp(c);
    Points work(n, c.mapped);
    std::vector<Dof> dofs;
    std::vector<int> fidx(static_cast<std::size_t>(nd * 3));
    std::vector<char> fowned(static_cast<std::size_t>(nd));
    std::vector<Real> M, wv;
    std::vector<const Sub*> parts;
    std::vector<std::array<Real, 9>> kmat;
    std::vector<int> fsign(static_cast<std::size_t>(nd));
    for (int f = 0; f < nd; ++f) fsign[f] = row_signs ? complement_sign(proto[f].axes, n) : 1;

    int idx[3] = {0, 0, 0};
    for (idx[2] = lo[2]; idx[2] < hi[2]; ++idx[2])
        for (idx[1] = lo[1]; idx[1] < hi[1]; ++idx[1])
            for (idx[0] = lo[0]; idx[0] < hi[0]; ++idx[0]) {
                // Cut flags of a dual cell at the walls.
                bool lowcut[3] = {false, false, false}, highcut[3] = {false, false, false};
                if (!primal)
                    for (int a = 0; a < n; ++a) {
                        lowcut[a] = !G[a].periodic && idx[a] == 0;
                        highcut[a] = !G[a].periodic && idx[a] == G[a].N;
                    }
                auto cut = [&](int a, unsigned bit) { return bit ? highcut[a] : lowcut[a]; };
                // Edge point of an edge along axis a (see Hex::lambda).
                auto edge_lambda = [&](int a) { return lowcut[a] ? Real(0) : highcut[a] ? Real(1) : Real(0.5); };

                dofs = proto;
                bool any = false;
                for (int f = 0; f < nd; ++f) {
                    Dof& d = dofs[f];
                    int* o = &fidx[static_cast<std::size_t>(3 * f)];
                    o[0] = o[1] = o[2] = 0;
                    for (int a = 0; a < n; ++a) {
                        const bool spans = (d.axes >> a) & 1u;
                        const unsigned sd = (d.side >> a) & 1u;
                        o[a] = primal ? idx[a] + (spans ? 0 : static_cast<int>(sd))
                                      : (spans ? idx[a] : idx[a] - 1 + static_cast<int>(sd));
                        if (!spans && cut(a, sd)) d.present = false;
                    }
                    fowned[f] = d.present && is_owned(stratum_of(d.axes), o);
                    any = any || fowned[f];
                }
                if (!any) continue;

                // Corners of the cell: position per axis of corner bit b.
                auto corner = [&](unsigned bits, unsigned& S, int* ci3) {
                    S = 0;
                    for (int a = 0; a < 3; ++a) ci3[a] = 0;
                    for (int a = 0; a < n; ++a) {
                        const unsigned bit = (bits >> a) & 1u;
                        if (primal) {
                            ci3[a] = idx[a] + static_cast<int>(bit);
                        } else if (cut(a, bit)) {
                            ci3[a] = idx[a];
                        } else {
                            ci3[a] = idx[a] - 1 + static_cast<int>(bit);
                            S |= 1u << a;
                        }
                    }
                };
                // The primal n-cell holding the part of the cell next to corner `bits`.
                auto corner_cell = [&](unsigned bits, int* out) {
                    for (int a = 0; a < 3; ++a) out[a] = 0;
                    for (int a = 0; a < n; ++a) {
                        const unsigned bit = (bits >> a) & 1u;
                        if (primal)
                            out[a] = idx[a];
                        else if (cut(a, bit))
                            out[a] = bit ? idx[a] - 1 : idx[a];
                        else
                            out[a] = idx[a] - 1 + static_cast<int>(bit);
                    }
                };

                cp.clear();
                const int ncorner = 1 << n;
                int cid[8], cpos[8][3];
                unsigned cS[8];
                V3 cxi[8];
                for (unsigned b = 0; b < static_cast<unsigned>(ncorner); ++b) {
                    corner(b, cS[b], cpos[b]);
                    cid[b] = cp.dual_vertex(cS[b], cpos[b]);
                    cxi[b] = c.ref(cS[b], cpos[b]);
                }
                // Centre: the dual vertex of the primal cell, or the primal vertex.
                const int cen = primal ? cp.dual_vertex(all, idx) : cp.image(0, idx);
                const V3 cenxi = primal ? c.ref(all, idx) : c.ref(0, idx);
                // Face points (3D): face f = 2 c + side.
                int fid[6] = {0, 0, 0, 0, 0, 0}, fpos[6][3];
                unsigned fS[6] = {0, 0, 0, 0, 0, 0};
                V3 fxi[6];
                if (n == 3)
                    for (int f = 0; f < 6; ++f) {
                        const int cc = f / 2;
                        const unsigned side = f & 1;
                        for (int a = 0; a < 3; ++a) fpos[f][a] = idx[a];
                        if (primal) {
                            fS[f] = all & ~(1u << cc);
                            fpos[f][cc] = idx[cc] + static_cast<int>(side);
                            fid[f] = cp.dual_vertex(fS[f], fpos[f]);
                        } else {
                            fS[f] = 1u << cc;
                            fpos[f][cc] = cut(cc, side) ? idx[cc] : idx[cc] - 1 + static_cast<int>(side);
                            // The point of the primal edge along cc (on the edge itself).
                            fid[f] = edges ? cp.image(fS[f], fpos[f]) : cp.dual_vertex(fS[f], fpos[f]);
                        }
                        fxi[f] = c.ref(fS[f], fpos[f]);
                    }
                cp.run();
                const V3 C = cp[cen];

                if (n == 2) {
                    // Edge construction in 2D: b = rot(centre - chord midpoint).
                    for (int e = 0; e < 4; ++e) {
                        Dof& d = dofs[from_edge[e]];
                        if (!d.present) continue;
                        const int a = e / 2, o = 1 - a;
                        const unsigned lob = (e & 1u) << o, hib = lob | (1u << a);
                        d.a = cp[cid[hib]] - cp[cid[lob]];
                        const Real l = edge_lambda(a);
                        const V3 m = cp[cid[lob]] + l * d.a;
                        d.b = rot_cw(C - m);
                        if (rot_cw(cenxi - (cxi[lob] + l * (cxi[hib] - cxi[lob])))[a] < 0) d.b = Real(-1) * d.b;
                        const unsigned ends[2] = {lob, hib};
                        d.nsub = 2;
                        for (int p = 0; p < 2; ++p) {
                            Sub& s = d.sub[p];
                            s.frac = p == 0 ? l : 1 - l;
                            s.x = Real(1.0 / 3) * (cp[cid[ends[p]]] + m + C);
                            corner_cell(ends[p], s.cell);
                        }
                    }
                } else if (edges) {
                    Hex h;
                    for (int b = 0; b < 8; ++b) {
                        h.X[b] = cp[cid[b]];
                        h.xX[b] = cxi[b];
                    }
                    for (int f = 0; f < 6; ++f) {
                        h.P[f] = cp[fid[f]];
                        h.xP[f] = fxi[f];
                        // Curved segments: face point to centre of a primal
                        // cell (reference-centre placement), primal edge
                        // halves of a dual cell.
                        const bool curved = primal ? !c.barycentric : true;
                        const bool exists = primal || !cut(f / 2, f & 1u);
                        h.sl[f] = curved && exists ? sliver(c, work, fxi[f], cenxi) : V3{};
                    }
                    h.C = C;
                    h.xC = cenxi;
                    Dof tmp[12];
                    for (int e = 0; e < 12; ++e) {
                        h.edge[e] = dofs[from_edge[e]].present;
                        h.lambda[e] = edge_lambda(e / 4);
                    }
                    edge_vectors_3d(h, tmp);
                    for (int e = 0; e < 12; ++e) {
                        Dof& d = dofs[from_edge[e]];
                        if (!d.present) continue;
                        d.a = tmp[e].a;
                        d.b = tmp[e].b;
                        const int a = e / 4, o0 = a == 0 ? 1 : 0, o1 = a == 2 ? 1 : 2;
                        const unsigned lob = ((e & 1u) << o0) | (((e >> 1) & 1u) << o1), hib = lob | (1u << a);
                        const unsigned ends[2] = {lob, hib};
                        const Real l = h.lambda[e];
                        const V3 base = Real(0.25) * (h.X[lob] + l * d.a + h.P[2 * o0 + (e & 1)] + C +
                                                      h.P[2 * o1 + ((e >> 1) & 1)]);
                        d.nsub = 2;
                        for (int p = 0; p < 2; ++p) {
                            Sub& s = d.sub[p];
                            s.frac = p == 0 ? l : 1 - l;
                            s.x = base + Real(0.25) * (h.X[ends[p]] - base);
                            corner_cell(ends[p], s.cell);
                        }
                    }
                } else {
                    // Face construction (3D).
                    for (int f = 0; f < 6; ++f) {
                        Dof& d = dofs[from_face[f]];
                        if (!d.present) continue;
                        const int cc = f / 2;
                        const unsigned side = f & 1;
                        const int o0 = cc == 0 ? 1 : 0, o1 = cc == 2 ? 1 : 2;
                        V3 eo0{}, eo1{};
                        eo0[o0] = 1;
                        eo1[o1] = 1;
                        const V3 nref = cross(eo0, eo1);
                        V3 area{};
                        M3 T{};
                        const V3 p = cp[fid[f]];
                        if (primal) {
                            V3 xi0 = c.ref(0, idx);
                            xi0[cc] = G[cc].vertex(idx[cc] + static_cast<int>(side));
                            integrate_rectangle(c, work, xi0, o0, o1, G[o0].vertex(idx[o0]),
                                                G[o0].vertex(idx[o0] + 1), G[o1].vertex(idx[o1]),
                                                G[o1].vertex(idx[o1] + 1), area, T);
                            const Real s = dot(fxi[f] - cenxi, nref) > 0 ? 1 : -1;
                            d.a = area;
                            d.b = face_partner(area, T, p, C, s);
                            d.nsub = 1;
                            d.sub[0].frac = 1;
                            d.sub[0].x = Real(0.25) * (Real(3) * p + C);
                            for (int a = 0; a < 3; ++a) d.sub[0].cell[a] = idx[a];
                            continue;
                        }
                        // The dual face of the primal edge along cc: one
                        // piece per primal cell around the edge.
                        const int cpos_c = idx[cc] - 1 + static_cast<int>(side);
                        V3 parea[4];
                        int pcell[4][3];
                        V3 pctr[4];
                        int np = 0;
                        for (unsigned s1 = 0; s1 < 2; ++s1)
                            for (unsigned s0 = 0; s0 < 2; ++s0) {
                                if (cut(o0, s0) || cut(o1, s1)) continue;
                                int cell3[3] = {0, 0, 0};
                                cell3[cc] = cpos_c;
                                cell3[o0] = idx[o0] - 1 + static_cast<int>(s0);
                                cell3[o1] = idx[o1] - 1 + static_cast<int>(s1);
                                V3 pa{};
                                M3 pT{};
                                int e3[3] = {idx[0], idx[1], idx[2]};
                                e3[cc] = cpos_c;
                                int f0[3] = {e3[0], e3[1], e3[2]}, f1[3] = {e3[0], e3[1], e3[2]};
                                f0[o0] = cell3[o0];
                                f1[o1] = cell3[o1];
                                if (c.barycentric) {
                                    const V3 q00 = c.barycentre(1u << cc, e3);
                                    const V3 q10 = c.barycentre((1u << cc) | (1u << o0), f0);
                                    const V3 q01 = c.barycentre((1u << cc) | (1u << o1), f1);
                                    const V3 q11 = c.barycentre(all, cell3);
                                    const Real orient = (s0 ? 1 : -1) * (s1 ? 1 : -1);
                                    integrate_bilinear(c, q00, q10, q01, q11, orient, pa, pT);
                                    pctr[np] = Real(0.25) * (q00 + q10 + q01 + q11);
                                } else {
                                    V3 xi0{};
                                    xi0[cc] = G[cc].centre(cpos_c);
                                    const Real u0 = G[o0].vertex(idx[o0]), u1 = G[o0].centre(cell3[o0]);
                                    const Real v0 = G[o1].vertex(idx[o1]), v1 = G[o1].centre(cell3[o1]);
                                    integrate_rectangle(c, work, xi0, o0, o1, std::min(u0, u1), std::max(u0, u1),
                                                        std::min(v0, v1), std::max(v0, v1), pa, pT);
                                    V3 xm = xi0;
                                    xm[o0] = Real(0.5) * (u0 + u1);
                                    xm[o1] = Real(0.5) * (v0 + v1);
                                    work.clear();
                                    work.add(xm);
                                    work.run(false);
                                    pctr[np] = work.x(0);
                                }
                                area = area + pa;
                                add_to(T, pT);
                                parea[np] = pa;
                                for (int a = 0; a < 3; ++a) pcell[np][a] = cell3[a];
                                ++np;
                            }
                        const Real s = dot(fxi[f] - cenxi, nref) > 0 ? 1 : -1;
                        d.a = area;
                        // A dual face cut at a wall keeps its point: its
                        // defect balances the wall faces of the cut cell
                        // (exactly on affine grids), which no move can.
                        d.b = np == 4 ? face_partner(area, T, p, C, s) : s * (p - C);
                        const Real tot = dot(d.b, area);
                        d.nsub = np;
                        for (int pi = 0; pi < np; ++pi) {
                            Sub& sb = d.sub[pi];
                            sb.frac = tot > 0 ? std::max<Real>(0, dot(d.b, parea[pi]) / tot) : Real(1) / np;
                            sb.x = pctr[pi] + Real(0.25) * (C - pctr[pi]);
                            for (int a = 0; a < 3; ++a) sb.cell[a] = pcell[pi][a];
                        }
                        Real fs = 0;
                        for (int pi = 0; pi < np; ++pi) fs += d.sub[pi].frac;
                        for (int pi = 0; pi < np; ++pi) d.sub[pi].frac /= fs;
                    }
                }

                // Material per part.
                parts.clear();
                for (const auto& d : dofs)
                    if (d.present)
                        for (int p = 0; p < d.nsub; ++p) parts.push_back(&d.sub[p]);
                meval.evaluate(parts, wv);
                kmat.resize(parts.size());
                for (std::size_t p = 0; p < parts.size(); ++p)
                    kmat[p] = matrix_of(material ? &wv[p * static_cast<std::size_t>(nmat)] : nullptr, n, swap2);
                cell_matrix(n, dofs, kmat, M);

                // Rows of the owned dofs.
                for (int f = 0; f < nd; ++f) {
                    if (!fowned[f]) continue;
                    const int* rf = &fidx[static_cast<std::size_t>(3 * f)];
                    const int rs = stag::detail::stratum_index(stratum_of(dofs[f].axes), n);
                    for (int g = 0; g < nd; ++g) {
                        if (!dofs[g].present) continue;
                        const Real v = fsign[f] * M[f * nd + g];
                        if (v == 0) continue;
                        const int* cg = &fidx[static_cast<std::size_t>(3 * g)];
                        const int cs = stag::detail::stratum_index(stratum_of(dofs[g].axes), n);
                        for (int cc = 0; cc < ncomp; ++cc) {
                            ri.push_back(yl.index(rf[0], rf[1], rf[2], ys.s[rs][cc]));
                            ci.push_back(xl.index(cg[0], cg[1], cg[2], xs.s[cs][cc]));
                            vals.push_back(v);
                        }
                    }
                }
            }
    return assemble_coo_local(ydm, xdm, ri, ci, vals, type);
}

} // namespace declib::detail
