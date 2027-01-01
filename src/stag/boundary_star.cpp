// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/boundary_star.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_space_data.hpp"
#include "stag/boundary.hpp"
#include "stag/collocation.hpp"
#include "stag/galerkin.hpp"
#include "stag/mgd_basis.hpp"
#include "stag/hodge_high_order.hpp"
#include "stag/pull_back.hpp"
#include "stag/reference_grid.hpp"
#include "stag/small_matrix.hpp"

namespace declib::detail {

namespace {

using stag::AxisGrid;
using Key = std::array<int, 4>; // axes, element index

using V3 = std::array<Real, 3>;
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Real dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

// Map and Jacobian at batches of reference points (identity on rectilinear grids).
struct Evaluator {
    int n;
    const MappedGeometry* mapped;
    void map(const std::vector<Real>& xi, std::vector<Real>& x) const
    {
        x.assign(xi.size(), 0);
        if (xi.empty()) return;
        if (mapped)
            mapped->map(xi, x);
        else
            x = xi;
    }
    void jacobian(const std::vector<Real>& xi, std::vector<Real>& J) const
    {
        const std::size_t P = xi.size() / static_cast<std::size_t>(n);
        J.assign(P * static_cast<std::size_t>(n * n), 0);
        if (!P) return;
        if (mapped) {
            mapped->jacobian(xi, J);
        } else {
            for (std::size_t p = 0; p < P; ++p)
                for (int a = 0; a < n; ++a) J[p * n * n + a * n + a] = 1;
        }
    }
};

// The m x m surface metric of the tangential axes t at the n x n Jacobian J.
void surface_metric(const Real* J, int n, const int* t, int m, Real* g)
{
    for (int s = 0; s < m; ++s)
        for (int u = 0; u < m; ++u) {
            Real v = 0;
            for (int i = 0; i < n; ++i) v += J[i * n + t[s]] * J[i * n + t[u]];
            g[s * m + u] = v;
        }
}

Real det_small(const Real* g, int m)
{
    if (m == 1) return g[0];
    return g[0] * g[3] - g[1] * g[2];
}

} // namespace

bool boundary_star_is_diagonal(const HodgeOptions& options, int n, int kc)
{
    if (options.is_diagonal()) return true;
    // Pam leaves the point values of 0-forms as they are; the other factors couple the cells of a face.
    if (options.scheme == HodgeScheme::HighOrder && options.variant != HighOrderVariant::Sbp)
        return n == 1 || (kc == 0 && options.variant == HighOrderVariant::Pam);
    if (options.scheme == HodgeScheme::HighOrder) return false;
    if (options.scheme == HodgeScheme::Collocation) return n == 1; // points on the boundary of a 1D box
    const bool mgd = options.scheme == HodgeScheme::Galerkin && options.effective_order() > 2;
    if (kc == n - 1) return n == 1 || !mgd; // the MGD functions of faces overlap
    return kc == 0 && options.scheme != HodgeScheme::Galerkin;
}

Mat boundary_mass(const FormSpace& space, const HodgeOptions& options, MatType type, int mgd_degree,
                  const BoundaryFace* only)
{
    // Degree of the MGD basis (0: the Whitney construction of order 2).
    const int mgd = mgd_degree > 0                                                            ? mgd_degree
                    : options.scheme == HodgeScheme::Galerkin && options.effective_order() > 2 ? options.effective_order() - 1
                                                                                               : 0;
    const auto& d = boundary_data(space);
    const int n = d.n, kc = d.kc, r = d.r, m = n - 1;
    const Geometry& geometry = space.manifold().geometry();
    std::optional<std::array<AxisGrid, 3>> grids = stag::axis_grids(geometry);
    const MappedGeometry* mapped = nullptr;
    if (!grids) {
        grids = stag::reference_axis_grids(geometry);
        mapped = dynamic_cast<const MappedGeometry*>(&geometry);
        if (!grids || !mapped)
            throw TypeError("BoundaryHodgeStar: the scheme needs a rectilinear or structured mapped geometry");
    }
    const auto& G = *grids;
    const Evaluator ev{n, mapped};
    const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(d.domain->dm()));

    // Global value index of every boundary kc-cell (keys gathered from all ranks).
    auto key_of = [&](unsigned axes, const int* p) {
        Key k{static_cast<int>(axes), p[0], p[1], p[2]};
        for (int a = 0; a < n; ++a)
            if (G[a].periodic) k[1 + a] = ((k[1 + a] % G[a].N) + G[a].N) % G[a].N;
        return k;
    };
    std::map<Key, PetscInt> global;
    {
        std::vector<PetscInt> mine;
        for (std::size_t c = 0; c < d.cells(); ++c) {
            const auto& b = d.pairs[static_cast<std::size_t>(d.cell_pair[c])];
            const Key k = key_of(b.axes, b.p);
            for (int v : k) mine.push_back(v);
            mine.push_back(d.offset + static_cast<PetscInt>(c) * r);
        }
        PetscMPIInt size = 1;
        MPI_Comm_size(comm, &size);
        const PetscMPIInt count = static_cast<PetscMPIInt>(mine.size());
        std::vector<PetscMPIInt> counts(static_cast<std::size_t>(size)), displs(static_cast<std::size_t>(size), 0);
        if (MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, comm) != MPI_SUCCESS)
            throw Error("BoundaryHodgeStar: MPI_Allgather failed");
        for (int i = 1; i < size; ++i) displs[i] = displs[i - 1] + counts[i - 1];
        std::vector<PetscInt> all(static_cast<std::size_t>(displs[size - 1] + counts[size - 1]));
        if (MPI_Allgatherv(mine.data(), count, MPIU_INT, all.data(), counts.data(), displs.data(), MPIU_INT, comm) !=
            MPI_SUCCESS)
            throw Error("BoundaryHodgeStar: MPI_Allgatherv failed");
        for (std::size_t i = 0; i + 4 < all.size(); i += 5)
            global[{static_cast<int>(all[i]), static_cast<int>(all[i + 1]), static_cast<int>(all[i + 2]),
                    static_cast<int>(all[i + 3])}] = all[i + 4];
    }
    auto index_of = [&](unsigned axes, const int* p) {
        const auto it = global.find(key_of(axes, p));
        if (it == global.end()) throw Error("BoundaryHodgeStar: a boundary cell has no value");
        return it->second;
    };

    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    auto add = [&](PetscInt row, PetscInt col, Real v) {
        if (v == 0) return;
        for (int c = 0; c < r; ++c) {
            ri.push_back(row + c);
            ci.push_back(col + c);
            vals.push_back(v);
        }
    };

    // The owned face cells (primal boundary (n-1)-cells), with their tangential axes, and the
    // (cell, piece) pairs with their indices in d.pairs: of every face, or of `only`.
    auto wanted = [&](const stag::detail::BoundaryPair& b) {
        return !only || (b.nb == only->axis && b.high == only->high);
    };
    auto faces = stag::detail::boundary_pairs(d.domain->dm(), n, m);
    std::erase_if(faces, [&](const auto& f) { return !wanted(f); });
    std::vector<stag::detail::BoundaryPair> pairs;
    std::vector<std::size_t> pair_index;
    for (std::size_t i = 0; i < d.pairs.size(); ++i)
        if (wanted(d.pairs[i])) {
            pairs.push_back(d.pairs[i]);
            pair_index.push_back(i);
        }
    auto tangential = [&](int nb, int* t) {
        int j = 0;
        for (int a = 0; a < n; ++a)
            if (a != nb) t[j++] = a;
    };
    // Reference point of the face cell at local coordinates s in [0, 1]^m.
    auto face_point = [&](const stag::detail::BoundaryPair& f, const int* t, const Real* s, Real* xi) {
        xi[f.nb] = G[f.nb].vertex(f.p[f.nb]);
        for (int j = 0; j < m; ++j) {
            const Real lo = G[t[j]].vertex(f.p[t[j]]), hi = G[t[j]].vertex(f.p[t[j]] + 1);
            xi[t[j]] = lo + s[j] * (hi - lo);
        }
    };
    auto widths = [&](const stag::detail::BoundaryPair& f, const int* t, Real* h) {
        for (int j = 0; j < m; ++j) h[j] = G[t[j]].vertex(f.p[t[j]] + 1) - G[t[j]].vertex(f.p[t[j]]);
    };
    // The kc-cells of a face cell: (axes, index) and the local numbering of the scheme below.
    struct Sub {
        unsigned axes;
        int p[3];
    };
    auto subcells = [&](const stag::detail::BoundaryPair& f, const int* t) {
        std::vector<Sub> out;
        if (kc == 0) {
            for (int o = 0; o < (1 << m); ++o) {
                Sub s{0, {f.p[0], f.p[1], f.p[2]}};
                for (int j = 0; j < m; ++j) s.p[t[j]] += (o >> j) & 1;
                out.push_back(s);
            }
        } else { // kc = 1, m = 2: along t0 at offset 0, 1 along t1; along t1 at offset 0, 1 along t0
            for (int j = 0; j < 2; ++j)
                for (int o = 0; o < 2; ++o) {
                    Sub s{1u << t[j], {f.p[0], f.p[1], f.p[2]}};
                    s.p[t[1 - j]] += o;
                    out.push_back(s);
                }
        }
        return out;
    };

    if (options.scheme == HodgeScheme::Collocation) {
        // Per face: the mass matrix of the (n-1)-dimensional collocation
        // construction with the surface metric, rows of the owned cells.
        std::map<std::pair<int, bool>, std::vector<const stag::detail::BoundaryPair*>> by_face;
        for (const auto& b : pairs) by_face[{b.nb, b.high}].push_back(&b);
        // Every rank builds the faces in the same order (collective-free, but
        // the face matrices are global objects).
        for (int nb = 0; nb < n; ++nb)
            for (bool high : {false, true}) {
                if (G[nb].periodic) continue;
                const auto it = by_face.find({nb, high});
                if (it == by_face.end()) continue;
                const FaceMass F = collocation_face_mass(geometry, nb, high, kc, options.effective_order(),
                                                         options.metric_stencil);
                std::map<Key, int> local;
                for (std::size_t c = 0; c < F.cells.size(); ++c)
                    local[key_of(F.cells[c].axes, F.cells[c].p)] = static_cast<int>(c);
                for (const auto* b : it->second) {
                    const auto lc = local.find(key_of(b->axes, b->p));
                    if (lc == local.end()) throw Error("BoundaryHodgeStar: a boundary cell is not on its face");
                    const PetscInt row = index_of(b->axes, b->p);
                    for (const auto& [c, v] : F.rows[static_cast<std::size_t>(lc->second)])
                        add(row, index_of(F.cells[static_cast<std::size_t>(c)].axes,
                                          F.cells[static_cast<std::size_t>(c)].p),
                            v);
                }
            }
    } else if (options.scheme == HodgeScheme::HighOrder && options.variant == HighOrderVariant::Sbp) {
        // Per face: the tensor product over its tangential axes of the edge
        // factor A / h (axes the boundary cell spans) and the vertex factor
        // Hn h (the others), as the domain star of an (n-1)-dimensional grid.
        const int order = options.effective_order();
        std::array<SbpFactor, 3> fe, fv;
        for (int a = 0; a < n; ++a) {
            fe[static_cast<std::size_t>(a)] = sbp_factor(G[a], order, true);
            fv[static_cast<std::size_t>(a)] = sbp_factor(G[a], order, false);
        }
        if (mapped) {
            // Orthogonal maps: as the domain star (HighOrderStar::build_sbp_metric),
            // S^T diag(Hc w) S along the spanned tangential axes and Hn h w
            // along the others, w = prod L_a (other tangential axes) / prod
            // L_a (spanned axes) at each point of the wall.
            if (!geometry.is_orthogonal())
                throw TypeError("BoundaryHodgeStar: the SBP high-order star needs a rectilinear geometry or an "
                                "orthogonal map");
            std::array<SbpPointMap, 3> pm;
            for (int a = 0; a < n; ++a) pm[static_cast<std::size_t>(a)] = sbp_point_map(G[a], order);
            auto wrap = [&](int a, int q) {
                const int c = static_cast<int>(pm[static_cast<std::size_t>(a)].points.size());
                return ((q % c) + c) % c;
            };
            for (const auto& b : pairs) {
                int t[2] = {0, 0};
                tangential(b.nb, t);
                const PetscInt row = index_of(b.axes, b.p);
                // The joint points (S point along spanned tangential axes, the
                // cell's vertex along the others) with their S weights.
                std::array<std::vector<std::pair<int, Scalar>>, 2> lists;
                for (int j = 0; j < m; ++j) {
                    const int a = t[j];
                    if ((b.axes >> a) & 1u) {
                        const int N = G[a].N;
                        for (const auto& [q, w] : pm[static_cast<std::size_t>(a)].reads[static_cast<std::size_t>(
                                 ((b.p[a] % N) + N) % N)]) {
                            int qq = q;
                            if (G[a].periodic) qq = b.p[a] + ((q - b.p[a]) % N + N + N / 2) % N - N / 2;
                            lists[static_cast<std::size_t>(j)].emplace_back(qq, w);
                        }
                    } else
                        lists[static_cast<std::size_t>(j)] = {{b.p[a], Scalar(1)}};
                }
                if (m == 1) lists[1] = {{0, Scalar(1)}};
                std::vector<Real> xi;
                std::vector<std::array<int, 2>> qs;
                std::vector<Scalar> sw;
                for (const auto& e1 : lists[1])
                    for (const auto& e0 : lists[0]) {
                        const int q[2] = {e0.first, e1.first};
                        std::array<Real, 3> x{};
                        x[static_cast<std::size_t>(b.nb)] = G[b.nb].vertex(b.p[b.nb]);
                        for (int j = 0; j < m; ++j) {
                            const int a = t[j];
                            x[static_cast<std::size_t>(a)] =
                                (b.axes >> a) & 1u
                                    ? pm[static_cast<std::size_t>(a)].points[static_cast<std::size_t>(wrap(a, q[j]))].x
                                    : G[a].vertex(q[j]);
                        }
                        for (int a = 0; a < n; ++a) xi.push_back(x[static_cast<std::size_t>(a)]);
                        qs.push_back({q[0], q[1]});
                        sw.push_back(e0.second * e1.second);
                    }
                std::vector<Real> J;
                ev.jacobian(xi, J);
                for (std::size_t iq = 0; iq < qs.size(); ++iq) {
                    Scalar w = sw[iq];
                    for (int j = 0; j < m; ++j) {
                        const int a = t[j];
                        Real l = 0;
                        for (int i = 0; i < n; ++i) {
                            const Real v = J[iq * static_cast<std::size_t>(n * n) + static_cast<std::size_t>(i * n + a)];
                            l += v * v;
                        }
                        l = std::sqrt(l);
                        if ((b.axes >> a) & 1u)
                            w *= pm[static_cast<std::size_t>(a)].points[static_cast<std::size_t>(wrap(a, qs[iq][j]))].hc /
                                 (G[a].h * l);
                        else
                            w *= fv[static_cast<std::size_t>(a)].w[static_cast<std::size_t>(qs[iq][j])] * l;
                    }
                    // The cells the point reads along the spanned axes.
                    std::array<std::vector<std::pair<int, Scalar>>, 2> cols;
                    for (int j = 0; j < 2; ++j) {
                        if (j >= m) {
                            cols[static_cast<std::size_t>(j)] = {{0, Scalar(1)}};
                            continue;
                        }
                        const int a = t[j];
                        if ((b.axes >> a) & 1u) {
                            const int pw = wrap(a, qs[iq][j]), shift = qs[iq][j] - pw;
                            for (const auto& [e, sv] : pm[static_cast<std::size_t>(a)].points[static_cast<std::size_t>(pw)].edges)
                                cols[static_cast<std::size_t>(j)].emplace_back(e + shift, sv);
                        } else
                            cols[static_cast<std::size_t>(j)] = {{b.p[a], Scalar(1)}};
                    }
                    for (const auto& c1 : cols[1])
                        for (const auto& c0 : cols[0]) {
                            int p[3] = {b.p[0], b.p[1], b.p[2]};
                            p[t[0]] = c0.first;
                            if (m == 2) p[t[1]] = c1.first;
                            add(row, index_of(b.axes, p), w * c0.second * c1.second);
                        }
                }
            }
        } else
        for (const auto& b : pairs) {
            int t[2] = {0, 0};
            tangential(b.nb, t);
            const PetscInt row = index_of(b.axes, b.p);
            const SbpFactor* f[2] = {nullptr, nullptr};
            int R[2] = {0, 0};
            for (int j = 0; j < m; ++j) {
                const auto a = static_cast<std::size_t>(t[j]);
                f[j] = ((b.axes >> t[j]) & 1u) ? &fe[a] : &fv[a];
                R[j] = f[j]->radius;
            }
            const int span0 = 2 * R[0] + 1, span1 = m == 2 ? 2 * R[1] + 1 : 1;
            for (int o1 = 0; o1 < span1; ++o1)
                for (int o0 = 0; o0 < span0; ++o0) {
                    const int off[2] = {o0, o1};
                    Real w = 1;
                    int p[3] = {b.p[0], b.p[1], b.p[2]};
                    bool inside = true;
                    for (int j = 0; j < m; ++j) {
                        const int a = t[j];
                        const SbpFactor& fj = *f[j];
                        w *= fj.w[static_cast<std::size_t>(b.p[a] * (2 * R[j] + 1) + off[j])];
                        p[a] = b.p[a] + off[j] - R[j];
                        if (!G[a].periodic && (p[a] < 0 || p[a] >= fj.count)) inside = false;
                    }
                    if (w == 0) continue;
                    if (!inside) throw Error("BoundaryHodgeStar: an SBP wall row reaches beyond the wall");
                    add(row, index_of(b.axes, p), w);
                }
        }
    } else if (options.scheme == HodgeScheme::HighOrder && !options.is_diagonal()) {
        // Pam and Full, per face: the factors of the domain star along the
        // tangential axes, times |sigma'_F| / |sigma|. The axis normal to the
        // face takes no part.
        if (mapped)
            throw TypeError("BoundaryHodgeStar: the Pam and Full high-order stars need a rectilinear geometry");
        const HighOrderStar S =
            HighOrderStar::build(n, Complex::Primal, kc, 1, options.effective_order(), options.variant, G);
        for (const auto& b : pairs) {
            int t[2] = {0, 0};
            tangential(b.nb, t);
            const PetscInt row = index_of(b.axes, b.p);
            const auto factors = std::ranges::find(S.rows, b.axes, &HighOrderStar::Row::axes);
            if (factors == S.rows.end()) throw Error("BoundaryHodgeStar: no high-order row for a boundary cell");
            // Along tangential axis t[j]: the cells read and their weights.
            std::array<std::vector<std::pair<int, Scalar>>, 2> read;
            read.fill({{0, Scalar(1)}});
            for (int j = 0; j < m; ++j) {
                const int a = t[j], R = factors->radius[a];
                const bool spanned = (b.axes >> a) & 1u;
                const int count = static_cast<int>(factors->host[a].extent(0));
                const int i = G[a].periodic ? ((b.p[a] % count) + count) % count : b.p[a];
                auto& list = read[static_cast<std::size_t>(j)];
                list.clear();
                for (int o = -R; o <= R; ++o) {
                    const Scalar w = factors->host[a](i, o + R);
                    if (w == Scalar(0)) continue; // also every cell beyond the face's edges
                    list.emplace_back(b.p[a] + o, spanned ? w / G[a].primal_width(i + o) : w * G[a].dual_width(i));
                }
            }
            for (const auto& [p1, w1] : read[1])
                for (const auto& [p0, w0] : read[0]) {
                    int p[3] = {b.p[0], b.p[1], b.p[2]};
                    if (m > 0) p[t[0]] = p0;
                    if (m > 1) p[t[1]] = p1;
                    add(row, index_of(b.axes, p), w0 * w1);
                }
        }
    } else if (options.scheme == HodgeScheme::Galerkin && mgd > 0) {
        // The MGD mass matrix of the face as an (n-1)-dimensional grid: the
        // kc-form functions are tensor products over the tangential axes of
        // nodal functions (axes the cell does not span) and edge functions
        // (axes it spans) of degree mgd on the primal nodes, shifted inward
        // next to the face's own edges; the integrand is the surface metric
        // inner product of the reference forms, sqrt(det g) times 1, the
        // entries of g^{-1} (kc = 1) or 1 / det g (kc = m).
        const int p = mgd;
        std::array<stag::detail::AxisBasis, 3> ab;
        for (int a = 0; a < n; ++a) ab[static_cast<std::size_t>(a)] = stag::detail::AxisBasis::make(G[a], false, p);
        const int q =
            options.quadrature_points > 0 ? options.quadrature_points : galerkin_default_points(geometry, p);
        std::vector<double> gx, gw;
        stag::detail::gauss_legendre(q, gx, gw);
        const int nq = m == 1 ? q : q * q;
        // Strata of the face: subsets S of the m tangential slots with |S| = kc.
        std::vector<unsigned> strata;
        for (unsigned S = 0; S < (1u << m); ++S)
            if (std::popcount(S) == kc) strata.push_back(S);
        std::vector<Real> xi, J;
        for (const auto& f : faces) {
            int t[2] = {0, 0};
            tangential(f.nb, t);
            int cell[2] = {0, 0}, st[2] = {0, 0};
            Real lo[2] = {0, 0}, hi[2] = {1, 1};
            for (int j = 0; j < m; ++j) {
                const auto& B = ab[static_cast<std::size_t>(t[j])];
                cell[j] = f.p[t[j]];
                st[j] = B.stencil_start(cell[j]);
                lo[j] = G[t[j]].vertex(cell[j]);
                hi[j] = G[t[j]].vertex(cell[j] + 1);
            }
            xi.assign(static_cast<std::size_t>(nq * n), 0);
            std::vector<Real> w(static_cast<std::size_t>(nq));
            for (int i = 0; i < nq; ++i) {
                const int iq[2] = {i % q, i / q};
                Real* x = &xi[static_cast<std::size_t>(i * n)];
                x[f.nb] = G[f.nb].vertex(f.p[f.nb]);
                w[i] = 1;
                for (int j = 0; j < m; ++j) {
                    x[t[j]] = lo[j] + gx[iq[j]] * (hi[j] - lo[j]);
                    w[i] *= gw[iq[j]] * (hi[j] - lo[j]);
                }
            }
            ev.jacobian(xi, J);
            // Local functions: per stratum, a tuple of per-slot indices.
            struct Fn {
                unsigned S;
                int l[2];
            };
            std::vector<Fn> fns;
            for (const unsigned S : strata) {
                const int c0 = ((S >> 0) & 1u) ? p : p + 1, c1 = m == 2 ? (((S >> 1) & 1u) ? p : p + 1) : 1;
                for (int l1 = 0; l1 < c1; ++l1)
                    for (int l0 = 0; l0 < c0; ++l0) fns.push_back({S, {l0, l1}});
            }
            const int nf = static_cast<int>(fns.size());
            std::vector<Real> Ml(static_cast<std::size_t>(nf * nf), 0), v(static_cast<std::size_t>(nf));
            for (int i = 0; i < nq; ++i) {
                Real g[4] = {0, 0, 0, 0};
                surface_metric(&J[static_cast<std::size_t>(i * n * n)], n, t, m, g);
                const Real det = m == 1 ? g[0] : det_small(g, m);
                if (!(det > 0)) throw Error("BoundaryHodgeStar: the map is singular on a boundary face");
                const Real area = std::sqrt(det) * w[i];
                Real phi[2][8], e[2][8];
                for (int j = 0; j < m; ++j)
                    ab[static_cast<std::size_t>(t[j])].eval(cell[j], xi[static_cast<std::size_t>(i * n + t[j])],
                                                             phi[j], e[j]);
                for (int a = 0; a < nf; ++a) {
                    Real val = 1;
                    for (int j = 0; j < m; ++j)
                        val *= ((fns[a].S >> j) & 1u) ? e[j][fns[a].l[j]] : phi[j][fns[a].l[j]];
                    v[a] = val;
                }
                // Inner product of the reference forms dxi^S, dxi^T.
                auto coef = [&](unsigned S, unsigned T) -> Real {
                    if (kc == 0) return 1;
                    if (kc == m) return 1 / det;
                    const int u = std::countr_zero(S), z = std::countr_zero(T); // kc = 1, m = 2
                    const Real gi[4] = {g[3] / det, -g[1] / det, -g[2] / det, g[0] / det};
                    return gi[u * 2 + z];
                };
                for (int a = 0; a < nf; ++a)
                    for (int b = 0; b < nf; ++b)
                        Ml[static_cast<std::size_t>(a * nf + b)] += area * coef(fns[a].S, fns[b].S) * v[a] * v[b];
            }
            std::vector<PetscInt> idx(static_cast<std::size_t>(nf));
            for (int a = 0; a < nf; ++a) {
                int pp[3] = {f.p[0], f.p[1], f.p[2]};
                unsigned axes = 0;
                for (int j = 0; j < m; ++j) {
                    const auto& B = ab[static_cast<std::size_t>(t[j])];
                    const bool edge = (fns[a].S >> j) & 1u;
                    if (edge) axes |= 1u << t[j];
                    pp[t[j]] = edge ? B.edge_storage(st[j] + fns[a].l[j]) : B.node_storage(st[j] + fns[a].l[j]);
                }
                idx[static_cast<std::size_t>(a)] = index_of(axes, pp);
            }
            for (int a = 0; a < nf; ++a)
                for (int b = 0; b < nf; ++b)
                    add(idx[static_cast<std::size_t>(a)], idx[static_cast<std::size_t>(b)],
                        Ml[static_cast<std::size_t>(a * nf + b)]);
        }
    } else if (options.scheme == HodgeScheme::Galerkin) {
        const int q = options.quadrature_points > 0 ? options.quadrature_points : galerkin_default_points(geometry);
        std::vector<double> gx, gw;
        stag::detail::gauss_legendre(q, gx, gw);
        const int nq = m == 1 ? q : q * q;
        std::vector<Real> xi, J;
        for (const auto& f : faces) {
            int t[2] = {0, 0};
            tangential(f.nb, t);
            xi.assign(static_cast<std::size_t>(nq * n), 0);
            std::vector<Real> s(static_cast<std::size_t>(nq * m)), w(static_cast<std::size_t>(nq));
            for (int i = 0; i < nq; ++i) {
                const int i0 = i % q, i1 = i / q;
                s[i * m] = gx[i0];
                w[i] = gw[i0];
                if (m == 2) {
                    s[i * m + 1] = gx[i1];
                    w[i] *= gw[i1];
                }
                face_point(f, t, &s[i * m], &xi[i * n]);
            }
            ev.jacobian(xi, J);
            Real h[2] = {1, 1};
            widths(f, t, h);
            const auto subs = subcells(f, t);
            const int ns = static_cast<int>(subs.size());
            std::vector<Real> M(static_cast<std::size_t>(ns * ns), 0);
            for (int i = 0; i < nq; ++i) {
                Real g[4] = {0, 0, 0, 0};
                surface_metric(&J[i * n * n], n, t, m, g);
                const Real det = det_small(g, m);
                if (!(det > 0)) throw Error("BoundaryHodgeStar: the map is singular on a boundary face");
                const Real area = std::sqrt(det) * h[0] * (m == 2 ? h[1] : 1) * w[i];
                const Real* si = &s[i * m];
                if (kc == 0) {
                    std::vector<Real> phi(static_cast<std::size_t>(ns));
                    for (int a = 0; a < ns; ++a) {
                        Real v = 1;
                        for (int j = 0; j < m; ++j) v *= ((a >> j) & 1) ? si[j] : 1 - si[j];
                        phi[a] = v;
                    }
                    for (int a = 0; a < ns; ++a)
                        for (int b = 0; b < ns; ++b) M[a * ns + b] += area * phi[a] * phi[b];
                } else {
                    // Edge basis: component j = (0 or 1) over 1 / h_j, weight (1 - s) or s across.
                    const Real gi[4] = {g[3] / det, -g[1] / det, -g[2] / det, g[0] / det};
                    Real W[4][2] = {};
                    for (int e = 0; e < 4; ++e) {
                        const int j = e / 2, o = e % 2;
                        const Real across = o ? si[1 - j] : 1 - si[1 - j];
                        W[e][j] = across / h[j];
                    }
                    for (int a = 0; a < 4; ++a)
                        for (int b = 0; b < 4; ++b) {
                            Real v = 0;
                            for (int u = 0; u < 2; ++u)
                                for (int z = 0; z < 2; ++z) v += W[a][u] * gi[u * 2 + z] * W[b][z];
                            M[a * ns + b] += area * v;
                        }
                }
            }
            for (int a = 0; a < ns; ++a) {
                const PetscInt ra = index_of(subs[a].axes, subs[a].p);
                for (int b = 0; b < ns; ++b) add(ra, index_of(subs[b].axes, subs[b].p), M[a * ns + b]);
            }
        }
    } else if (options.scheme == HodgeScheme::DiscreteGeometric) {
        if (kc != 1 || n != 3) throw Error("boundary_mass: the discrete geometric boundary star is diagonal here");
        // Corners and centre of every face cell, mapped in one batch.
        std::vector<Real> xi(faces.size() * 5 * 3), x;
        for (std::size_t c = 0; c < faces.size(); ++c) {
            int t[2] = {0, 0};
            tangential(faces[c].nb, t);
            const Real s[5][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0.5, 0.5}};
            for (int v = 0; v < 5; ++v) face_point(faces[c], t, s[v], &xi[(c * 5 + v) * 3]);
        }
        ev.map(xi, x);
        for (std::size_t c = 0; c < faces.size(); ++c) {
            int t[2] = {0, 0};
            tangential(faces[c].nb, t);
            V3 X[5];
            for (int v = 0; v < 5; ++v) X[v] = {x[(c * 5 + v) * 3], x[(c * 5 + v) * 3 + 1], x[(c * 5 + v) * 3 + 2]};
            V3 nu = cross(sub(X[3], X[0]), sub(X[2], X[1]));
            const Real len = std::sqrt(dot(nu, nu));
            if (!(len > 0)) throw Error("BoundaryHodgeStar: a degenerate boundary face cell");
            for (auto& v : nu) v /= len;
            // Edges in the order of subcells(): along t0 at o = 0, 1; along t1 at o = 0, 1 (corner o0 + 2 o1).
            const int ends[4][2] = {{0, 1}, {2, 3}, {0, 2}, {1, 3}};
            V3 a[4], b[4];
            Real tr[4], V = 0;
            for (int e = 0; e < 4; ++e) {
                a[e] = sub(X[ends[e][1]], X[ends[e][0]]);
                const V3 mid{0.5 * (X[ends[e][0]][0] + X[ends[e][1]][0]), 0.5 * (X[ends[e][0]][1] + X[ends[e][1]][1]),
                             0.5 * (X[ends[e][0]][2] + X[ends[e][1]][2])};
                b[e] = cross(nu, sub(X[4], mid));
                if (dot(a[e], b[e]) < 0)
                    for (auto& v : b[e]) v = -v;
                tr[e] = dot(a[e], b[e]);
                if (!(tr[e] > 0))
                    throw Error("BoundaryHodgeStar: a boundary face cell is too distorted for the discrete geometric "
                                "star (a . b <= 0)");
                V += tr[e] / 2;
            }
            Real M[16] = {};
            for (int rr = 0; rr < 4; ++rr) {
                V3 w[4];
                for (int i = 0; i < 4; ++i) {
                    const Real f = dot(a[rr], b[i]) / tr[rr];
                    for (int u = 0; u < 3; ++u) w[i][u] = (b[i][u] - f * b[rr][u]) / V + (i == rr ? b[rr][u] / tr[rr] : 0);
                }
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) M[i * 4 + j] += tr[rr] / 2 * dot(w[i], w[j]);
            }
            const auto subs = subcells(faces[c], t);
            for (int i = 0; i < 4; ++i) {
                const PetscInt ra = index_of(subs[i].axes, subs[i].p);
                for (int j = 0; j < 4; ++j) add(ra, index_of(subs[j].axes, subs[j].p), M[i * 4 + j]);
            }
        }
    } else if (options.scheme == HodgeScheme::MetricAveraged) {
        if (kc != 1 || n != 3) throw Error("boundary_mass: the metric-averaged boundary star is diagonal here");
        // Diagonal: one entry per (edge, face piece), at the centre of the
        // reference box of the edge and its piece; cross terms at the face cell centres.
        std::vector<Real> xi;
        for (const auto& b : pairs) {
            const int p = std::countr_zero(b.axes);
            int t[2] = {0, 0};
            tangential(b.nb, t);
            const int qa = t[0] == p ? t[1] : t[0];
            Real pt[3] = {0, 0, 0};
            pt[b.nb] = G[b.nb].vertex(b.p[b.nb]);
            pt[p] = 0.5 * (G[p].vertex(b.p[p]) + G[p].vertex(b.p[p] + 1));
            const int i = b.p[qa];
            const AxisGrid& g = G[qa];
            const Real lo = (!g.periodic && i == 0) ? g.vertex(0) : g.centre(i - 1);
            const Real hi = (!g.periodic && i == g.N) ? g.vertex(g.N) : g.centre(i);
            pt[qa] = 0.5 * (lo + hi);
            for (int a = 0; a < 3; ++a) xi.push_back(pt[a]);
        }
        const std::size_t np = pairs.size();
        for (const auto& f : faces) {
            int t[2] = {0, 0};
            tangential(f.nb, t);
            const Real s[2] = {0.5, 0.5};
            Real pt[3] = {0, 0, 0};
            face_point(f, t, s, pt);
            for (int a = 0; a < 3; ++a) xi.push_back(pt[a]);
        }
        std::vector<Real> J;
        ev.jacobian(xi, J);
        for (std::size_t i = 0; i < np; ++i) {
            const auto& b = pairs[i];
            const int p = std::countr_zero(b.axes);
            int t[2] = {0, 0};
            tangential(b.nb, t);
            const int tt[2] = {p, t[0] == p ? t[1] : t[0]};
            Real g[4];
            surface_metric(&J[i * 9], 3, tt, 2, g);
            const Real det = det_small(g, 2);
            if (!(det > 0)) throw Error("BoundaryHodgeStar: the map is singular on a boundary face");
            const std::size_t pair = pair_index[i];
            const auto c = static_cast<std::size_t>(d.pair_cell[pair]);
            const Real v = d.piece_measure[pair] / d.primal_measure[c] * std::sqrt(g[0] * g[3] / det);
            const PetscInt row = d.offset + static_cast<PetscInt>(c) * r;
            add(row, row, v);
        }
        for (std::size_t c = 0; c < faces.size(); ++c) {
            int t[2] = {0, 0};
            tangential(faces[c].nb, t);
            Real g[4];
            surface_metric(&J[(np + c) * 9], 3, t, 2, g);
            const Real det = det_small(g, 2);
            if (!(det > 0)) throw Error("BoundaryHodgeStar: the map is singular on a boundary face");
            const Real kappa = -g[1] / std::sqrt(det);
            const auto subs = subcells(faces[c], t);
            for (int i = 0; i < 2; ++i)
                for (int j = 2; j < 4; ++j) {
                    const PetscInt a = index_of(subs[i].axes, subs[i].p), bb = index_of(subs[j].axes, subs[j].p);
                    add(a, bb, kappa / 4);
                    add(bb, a, kappa / 4);
                }
        }
    } else {
        throw Error("boundary_mass: not a cell scheme");
    }

    Mat A;
    DECLIB_PETSC(MatCreate(comm, &A));
    DECLIB_PETSC(MatSetSizes(A, d.local_size(), d.local_size(), PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(ri.size()), ri.data(), ci.data()));
    DECLIB_PETSC(MatSetValuesCOO(A, vals.data(), ADD_VALUES));
    return A;
}

void add_natural_load(const FormSpace& space, const HodgeOptions& options, const BoundaryFace& face,
                      const FormFunction& omega, Quadrature quad, Vec load)
{
    const auto& d = boundary_data(space);
    const int n = d.n, j = d.kc, m = n - 1, r = d.r;
    const Geometry& geometry = space.manifold().geometry();
    auto grids = stag::axis_grids(geometry);
    const MappedGeometry* mapped = nullptr;
    if (!grids) {
        grids = stag::reference_axis_grids(geometry);
        mapped = dynamic_cast<const MappedGeometry*>(&geometry);
        if (!grids || !mapped) throw TypeError("natural_load: needs a rectilinear or structured mapped geometry");
    }
    const auto& G = *grids;
    const FormFunction w = mapped ? stag::detail::pull_back(omega, *mapped, n, m - j, r) : omega;

    // eta = star_F^{-1} omega on the face, F oriented by the outward normal: sigma is the sign of (t0, t1).
    const int nb = face.axis;
    int t[2] = {0, 0};
    for (int a = 0, i = 0; a < n; ++a)
        if (a != nb) t[i++] = a;
    const Real sigma = (face.high ? 1 : -1) * (nb % 2 ? -1 : 1);

    // The owned j-cells of the face and their Gauss points.
    std::vector<double> gx, gw;
    const int q = std::max(quad.order, 2 * options.effective_order()) / 2 + 1;
    stag::detail::gauss_legendre(q, gx, gw);
    int nq = 1;
    for (int i = 0; i < j; ++i) nq *= q;
    std::vector<std::size_t> cells;
    std::vector<Real> xi, weight;
    for (std::size_t i = 0; i < d.pairs.size(); ++i) {
        const auto& b = d.pairs[i];
        if (b.nb != nb || b.high != face.high) continue;
        cells.push_back(i);
        for (int k = 0; k < nq; ++k) {
            Real point_weight = 1;
            for (int a = 0, rest = k; a < n; ++a) {
                const Real lo = G[a].vertex(b.p[a]);
                if (!((b.axes >> a) & 1u)) {
                    xi.push_back(lo);
                    continue;
                }
                const Real h = G[a].vertex(b.p[a] + 1) - lo;
                xi.push_back(lo + gx[static_cast<std::size_t>(rest % q)] * h);
                point_weight *= gw[static_cast<std::size_t>(rest % q)] * h;
                rest /= q;
            }
            weight.push_back(point_weight);
        }
    }

    Vec eta, y;
    DECLIB_PETSC(VecDuplicate(load, &eta));
    DECLIB_PETSC(VecSet(eta, 0));
    PetscScalar* e;
    DECLIB_PETSC(VecGetArray(eta, &e));
    if (!cells.empty()) {
        const int nc = stag::detail::num_basis(n, m - j);
        std::vector<Scalar> v(weight.size() * static_cast<std::size_t>(nc * r));
        for (std::size_t p = 0; p < weight.size(); ++p) // a FormFunction takes one point at a time
            w(std::span<const Real>(xi).subspan(p * static_cast<std::size_t>(n), static_cast<std::size_t>(n)),
              std::span<Scalar>(v).subspan(p * static_cast<std::size_t>(nc * r), static_cast<std::size_t>(nc * r)));
        std::vector<Real> J;
        Evaluator{n, mapped}.jacobian(xi, J);
        for (std::size_t p = 0; p < weight.size(); ++p) {
            const std::size_t i = cells[p / static_cast<std::size_t>(nq)];
            const auto cell = static_cast<std::size_t>(d.pair_cell[i]);
            Real g[4] = {1, 0, 0, 1};
            surface_metric(&J[p * static_cast<std::size_t>(n * n)], n, t, m, g);
            const Real det = m == 0 ? 1 : det_small(g, m);
            if (!(det > 0)) throw Error("natural_load: the map is singular on a boundary face");
            const Real root = std::sqrt(det);
            auto component = [&](unsigned axes, int c) {
                return v[p * static_cast<std::size_t>(nc * r) +
                         static_cast<std::size_t>(stag::detail::basis_index(axes, n) * r + c)];
            };
            for (int c = 0; c < r; ++c) {
                Scalar value;
                if (j == m) { // omega = f, eta = f vol_F
                    value = sigma * root * component(0, c);
                } else if (j == 0) { // omega = eta vol_F
                    unsigned tangential = 0;
                    for (int s = 0; s < m; ++s) tangential |= 1u << t[s];
                    value = sigma / root * component(tangential, c);
                } else { // 1-forms on a surface: eta_b = -sigma sqrt(g) eps_ab g^ac omega_c
                    const Scalar w0 = component(1u << t[0], c), w1 = component(1u << t[1], c);
                    const bool along0 = (d.pairs[i].axes >> t[0]) & 1u;
                    value = along0 ? sigma / root * (g[0] * w1 - g[1] * w0) : sigma / root * (g[1] * w1 - g[3] * w0);
                }
                e[cell * static_cast<std::size_t>(r) + static_cast<std::size_t>(c)] += weight[p] * value;
            }
        }
    }
    if (boundary_star_is_diagonal(options, n, j)) {
        for (const std::size_t i : cells) {
            const auto cell = static_cast<std::size_t>(d.pair_cell[i]);
            for (int c = 0; c < r; ++c)
                e[cell * static_cast<std::size_t>(r) + static_cast<std::size_t>(c)] *=
                    d.piece_measure[i] / d.primal_measure[cell];
        }
        DECLIB_PETSC(VecRestoreArray(eta, &e));
        DECLIB_PETSC(VecAXPY(load, 1, eta));
    } else {
        DECLIB_PETSC(VecRestoreArray(eta, &e));
        Mat M = boundary_mass(space, options, MATAIJ, 0, &face);
        DECLIB_PETSC(VecDuplicate(load, &y));
        DECLIB_PETSC(MatMult(M, eta, y));
        DECLIB_PETSC(VecAXPY(load, 1, y));
        DECLIB_PETSC(VecDestroy(&y));
        DECLIB_PETSC(MatDestroy(&M));
    }
    DECLIB_PETSC(VecDestroy(&eta));
}

} // namespace declib::detail
