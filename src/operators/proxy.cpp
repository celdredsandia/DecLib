#include "declib/operators/proxy.hpp"

#include <array>
#include <bit>
#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/topology.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "stag/global_index.hpp"
#include "stag/mgd_basis.hpp"
#include "stag/moments.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "ir/matrix.hpp"
#include "detail/spaces.hpp"
#include "stag/small_matrix.hpp"
#include "stag/stencil.hpp"

namespace declib {

namespace {

namespace sd = stag::detail;

int binomial(int n, int k)
{
    int b = 1;
    for (int i = 0; i < k; ++i) b = b * (n - i) / (i + 1);
    return b;
}

// Position of the axis set `axes` among the sets of its size in lexicographic order.
int basis_index(unsigned axes, int n)
{
    const int k = std::popcount(axes);
    int idx = 0;
    for (unsigned m = 0; m < axes && m < (1u << n); ++m)
        if (std::popcount(m) == k) ++idx;
    return idx;
}

// The axis grids the reconstruction works in: the grid of a rectilinear
// geometry, or the reference grid of a structured mapped geometry.
std::array<stag::AxisGrid, 3> grids_of(const Geometry& g)
{
    if (const auto axes = stag::axis_grids(g)) return *axes;
    if (const auto axes = stag::reference_axis_grids(g)) return *axes;
    throw TypeError("ProxyReconstruction: only rectilinear and structured mapped geometries are supported");
}

// Inverse of the small m x m matrix A (m <= 3), row-major.
bool invert_small(const std::vector<Real>& A, int m, std::vector<Real>& out)
{
    out.assign(static_cast<std::size_t>(m * m), 0);
    for (int c = 0; c < m; ++c) {
        Real rhs[3] = {0, 0, 0};
        rhs[c] = 1;
        if (!stag::detail::solve_small(A.data(), m, rhs)) return false;
        for (int r = 0; r < m; ++r) out[static_cast<std::size_t>(r * m + c)] = rhs[r];
    }
    return true;
}

// The m x m matrix taking the reference proxy (components of the pull-back,
// or the reference vector) to the physical proxy at a point with Jacobian J:
// the inverse transpose of the k-th compound matrix of J for components
// (J^{-T} for OneForm), and J / det J for NMinusOneForm.
// On an orthogonal map (`orthogonal`), J^{-T} = J diag(h)^{-2} is explicit
// and the inverse transpose of the compound matrix is the compound matrix of
// J^{-T}, so no system is solved and det J = prod h.
std::vector<Real> piola(const Real* J, int n, int k, FieldKind kind, bool orthogonal)
{
    const unsigned all = (1u << n) - 1u;
    Real h2[3] = {1, 1, 1};
    if (orthogonal)
        for (int a = 0; a < n; ++a) {
            h2[a] = 0;
            for (int i = 0; i < n; ++i) h2[a] += J[i * n + a] * J[i * n + a];
        }
    Real det = 1;
    if (orthogonal)
        for (int a = 0; a < n; ++a) det *= std::sqrt(h2[a]);
    else
        det = stag::detail::minor_det(J, n, all, all);
    if (kind == FieldKind::NMinusOneForm) {
        std::vector<Real> M(static_cast<std::size_t>(n * n));
        for (int i = 0; i < n * n; ++i) M[static_cast<std::size_t>(i)] = J[i] / det;
        return M;
    }
    std::vector<unsigned> sets;
    for (unsigned m = 0; m <= all; ++m)
        if (std::popcount(m) == k) sets.push_back(m);
    const int m = static_cast<int>(sets.size());
    if (orthogonal) {
        if (!(det > 0) || !std::isfinite(det)) throw Error("ProxyReconstruction: singular Jacobian of the map");
        Real JiT[9];
        for (int i = 0; i < n; ++i)
            for (int a = 0; a < n; ++a) JiT[i * n + a] = J[i * n + a] / h2[a];
        std::vector<Real> M(static_cast<std::size_t>(m * m));
        for (int r = 0; r < m; ++r)
            for (int c = 0; c < m; ++c)
                M[static_cast<std::size_t>(r * m + c)] =
                    k == 0 ? Real(1) : stag::detail::minor_det(JiT, n, sets[r], sets[c]);
        return M;
    }
    std::vector<Real> C(static_cast<std::size_t>(m * m)), Ci;
    for (int r = 0; r < m; ++r)
        for (int c = 0; c < m; ++c)
            C[static_cast<std::size_t>(r * m + c)] = k == 0 ? Real(1) : stag::detail::minor_det(J, n, sets[r], sets[c]);
    if (!invert_small(C, m, Ci)) throw Error("ProxyReconstruction: singular Jacobian of the map");
    std::vector<Real> M(static_cast<std::size_t>(m * m));
    for (int r = 0; r < m; ++r)
        for (int c = 0; c < m; ++c) M[static_cast<std::size_t>(r * m + c)] = Ci[static_cast<std::size_t>(c * m + r)];
    return M;
}

struct Term {
    int p;
    Real w;
};

} // namespace

ProxyReconstruction::ProxyReconstruction(SpacePtr domain, FieldKind kind, ProxyLocation at, int order)
    : domain_(std::move(domain)), kind_(kind), at_(at), order_(order)
{
    if (order != 2 && order != 4 && order != 6)
        throw TypeError("ProxyReconstruction: the order is 2, 4 or 6, not " + std::to_string(order));
    detail::require_domain_space(*domain_, "ProxyReconstruction");
    const DiscreteManifold& M = domain_->manifold();
    if (M.topology().backend() != Backend::Stag)
        throw TypeError("ProxyReconstruction: only structured grids are supported");
    const int n = M.dimension();
    const FormType& t = domain_->type();
    const int k = t.degree;
    switch (kind) {
    case FieldKind::Components:
        if (n == 2 && k == 1)
            throw TypeError("ProxyReconstruction: a 1-form in 2D is read either as a 1-form (FieldKind::OneForm) or "
                            "as an (n-1)-form (FieldKind::NMinusOneForm); say which");
        m_ = binomial(n, k);
        break;
    case FieldKind::OneForm:
        if (k != 1) throw TypeError("ProxyReconstruction: FieldKind::OneForm needs a 1-form, got a " + to_string(t));
        m_ = n;
        break;
    case FieldKind::NMinusOneForm:
        if (k != n - 1)
            throw TypeError("ProxyReconstruction: FieldKind::NMinusOneForm needs an (n-1)-form, got a " + to_string(t));
        m_ = n;
        break;
    }
    const int r = t.bundle.rank();
    const Complex target = at == ProxyLocation::Cells ? Complex::Dual : Complex::Primal;
    const Orientation o = M.mapping().host(Orientation::Straight) == target ? Orientation::Straight : Orientation::Twisted;
    range_ = M.space(0, o, m_ * r == 1 ? Bundle::scalar() : Bundle::trivial(m_ * r));

    const std::array<stag::AxisGrid, 3> G = grids_of(M.geometry());
    DM xdm = domain_->dm(), ydm = range_->dm();
    PetscInt N[3] = {1, 1, 1};
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetGlobalSizes(xdm, &N[0], &N[1], &N[2]));
    DECLIB_PETSC(DMStagGetBoundaryTypes(xdm, &bt[0], &bt[1], &bt[2]));
    const auto xl = sd::local_layout(xdm), yl = sd::local_layout(ydm);
    const auto xs = sd::slots_of(xdm, n), ys = sd::slots_of(ydm, n);
    const unsigned all = (1u << n) - 1;
    const unsigned taxes = at == ProxyLocation::Cells ? all : 0u;
    const int ystratum = sd::stratum_index(taxes, n);
    const auto box = sd::owned_cells(ydm, taxes);
    const bool primal = domain_->cells().complex == Complex::Primal;
    const int storage = primal ? k : n - k;

    // On a mapped geometry: the Piola matrix at every target point, from the
    // Jacobian at the reference centre (cells) or averaged over the cells
    // around the vertex inside the domain (vertices, where a piecewise map
    // has one Jacobian per cell).
    const auto* mapped = dynamic_cast<const MappedGeometry*>(&M.geometry());
    std::vector<std::vector<Real>> piolas;
    if (mapped) {
        std::vector<Real> xi;
        std::vector<int> owner;
        for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
            for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                for (int ii = box.lo[0]; ii < box.hi[0]; ++ii) {
                    const int tgt[3] = {ii, jj, kk};
                    const int t = static_cast<int>(piolas.size());
                    piolas.emplace_back();
                    if (at == ProxyLocation::Cells) {
                        for (int a = 0; a < n; ++a) xi.push_back(G[a].centre(tgt[a]));
                        owner.push_back(t);
                        continue;
                    }
                    for (unsigned c = 0; c < (1u << n); ++c) {
                        Real p[3] = {0, 0, 0};
                        bool inside = true;
                        for (int a = 0; a < n; ++a) {
                            const int e = ((c >> a) & 1u) ? tgt[a] : tgt[a] - 1; // adjacent cell
                            if (bt[a] != DM_BOUNDARY_PERIODIC && (e < 0 || e >= N[a])) inside = false;
                            const Real v = G[a].vertex(tgt[a]);
                            p[a] = v + ((c >> a) & 1u ? 1 : -1) * Real(1e-9) * G[a].h;
                        }
                        if (!inside) continue;
                        for (int a = 0; a < n; ++a) xi.push_back(p[a]);
                        owner.push_back(t);
                    }
                }
        std::vector<Real> Js(xi.size() * static_cast<std::size_t>(n));
        mapped->jacobian(xi, Js);
        std::vector<std::vector<Real>> Jsum(piolas.size(), std::vector<Real>(static_cast<std::size_t>(n * n), 0));
        std::vector<int> cnt(piolas.size(), 0);
        for (std::size_t q = 0; q < owner.size(); ++q) {
            for (int i = 0; i < n * n; ++i)
                Jsum[static_cast<std::size_t>(owner[q])][static_cast<std::size_t>(i)] += Js[q * n * n + i];
            ++cnt[static_cast<std::size_t>(owner[q])];
        }
        for (std::size_t t = 0; t < piolas.size(); ++t) {
            for (auto& v : Jsum[t]) v /= cnt[t];
            piolas[t] = piola(Jsum[t].data(), n, k, kind, mapped->is_orthogonal());
        }
    }

    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    if (order > 2) {
        // The MGD reconstruction evaluated at the targets, with global indices
        // (its stencils reach past the ghost layers).
        const int p = order - 1;
        for (int a = 0; a < n; ++a)
            if (N[a] < p + 1)
                throw TypeError("ProxyReconstruction: order " + std::to_string(order) + " needs at least " +
                                std::to_string(p + 1) + " cells along every axis, not " + std::to_string(N[a]));
        if (!primal && M.geometry().dual_placement() == DualPlacement::Barycentric)
            throw TypeError("ProxyReconstruction: order " + std::to_string(order) +
                            " needs reference-centre dual vertices for a dual-hosted form (the dual basis lives on the "
                            "reference dual boxes)");
        std::array<sd::AxisBasis, 3> basis;
        for (int a = 0; a < n; ++a) basis[static_cast<std::size_t>(a)] = sd::AxisBasis::make(G[a], !primal, p);
        const sd::GlobalIndex gx(xdm), gy(ydm);
        // Weights along axis a of the storage indices read at target index e,
        // by nodal (extends false) or edge functions.
        auto axis_terms = [&](int a, int e, bool extends) {
            const sd::AxisBasis& B = basis[static_cast<std::size_t>(a)];
            Real x = 0;
            std::vector<int> pieces;
            if (at == ProxyLocation::Cells) {
                x = G[a].centre(e);
                if (primal) pieces = {e};
                else pieces = {e, e + 1}; // the centre is the node between dual intervals e and e + 1
            } else {
                x = G[a].vertex(e);
                if (!primal) pieces = {e};
                else if (B.periodic) pieces = {e - 1, e};
                else if (e == 0) pieces = {0};
                else if (e == B.M) pieces = {B.M - 1};
                else pieces = {e - 1, e};
            }
            std::vector<Term> out;
            auto put = [&](int storage_index, Real w) {
                for (auto& t : out)
                    if (t.p == storage_index) {
                        t.w += w;
                        return;
                    }
                out.push_back({storage_index, w});
            };
            Real phi[8], ed[8], wx[8];
            for (const int s : pieces) {
                const Real share = Real(1) / static_cast<Real>(pieces.size());
                B.eval(s, x, phi, ed);
                const int st = B.stencil_start(s);
                if (extends) {
                    for (int l = 0; l < p; ++l) put(B.edge_storage(st + l), share * ed[l]);
                    continue;
                }
                for (int l = 0; l <= p; ++l) {
                    const int t = st + l;
                    if (!B.extended(t)) {
                        put(B.node_storage(t), share * phi[l]);
                        continue;
                    }
                    // A wall node of the dual basis: extrapolated from the inner nodes.
                    const int first = B.wall_extrapolation(t, wx);
                    for (int j = 0; j <= p; ++j) put(B.node_storage(first + j), share * phi[l] * wx[j]);
                }
            }
            return out;
        };
        for (unsigned T = 0; T <= all; ++T) {
            if (std::popcount(T) != storage) continue;
            const unsigned A = primal ? T : stag::complement(T, n);
            int comp = 0;
            Real sign = 1;
            if (kind == FieldKind::NMinusOneForm) {
                comp = std::countr_zero(stag::complement(A, n));
                sign = comp % 2 == 0 ? 1 : -1;
            } else {
                comp = basis_index(A, n);
            }
            for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
                for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                    for (int ii = box.lo[0]; ii < box.hi[0]; ++ii) {
                        const int tgt[3] = {ii, jj, kk};
                        const std::size_t tpos =
                            (static_cast<std::size_t>(kk - box.lo[2]) * (box.hi[1] - box.lo[1]) + (jj - box.lo[1])) *
                                (box.hi[0] - box.lo[0]) +
                            (ii - box.lo[0]);
                        std::vector<Term> terms[3];
                        for (int a = 0; a < 3; ++a)
                            terms[a] = a < n ? axis_terms(a, tgt[a], (A >> a) & 1u) : std::vector<Term>{{0, 1}};
                        for (const auto& tz : terms[2])
                            for (const auto& ty : terms[1])
                                for (const auto& tx : terms[0]) {
                                    const Real coef = sign * tx.w * ty.w * tz.w;
                                    if (coef == 0) continue;
                                    for (int out = 0; out < m_; ++out) {
                                        Real cf = coef;
                                        if (mapped) cf *= piolas[tpos][static_cast<std::size_t>(out * m_ + comp)];
                                        else if (out != comp) continue;
                                        if (cf == 0) continue;
                                        for (int c = 0; c < r; ++c) {
                                            ri.push_back(gy(taxes, tgt[0], tgt[1], tgt[2], out * r + c));
                                            ci.push_back(gx(T, tx.p, ty.p, tz.p, c));
                                            vals.push_back(cf);
                                        }
                                    }
                                }
                    }
        }
        A_ = detail::assemble_coo_global(ydm, xdm, ri, ci, vals, MATAIJKOKKOS);
        return;
    }
    for (unsigned T = 0; T <= all; ++T) {
        if (std::popcount(T) != storage) continue;
        const unsigned A = primal ? T : stag::complement(T, n); // axes the integration cell spans
        int comp = 0;
        Real sign = 1;
        if (kind == FieldKind::NMinusOneForm) {
            comp = std::countr_zero(stag::complement(A, n));
            sign = comp % 2 == 0 ? 1 : -1;
        } else {
            comp = basis_index(A, n); // the axis itself for OneForm
        }
        const int xstratum = sd::stratum_index(T, n);
        for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
            for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                for (int ii = box.lo[0]; ii < box.hi[0]; ++ii) {
                    const int tgt[3] = {ii, jj, kk};
                    const std::size_t tpos =
                        (static_cast<std::size_t>(kk - box.lo[2]) * (box.hi[1] - box.lo[1]) + (jj - box.lo[1])) *
                            (box.hi[0] - box.lo[0]) +
                        (ii - box.lo[0]);
                    std::vector<Term> terms[3];
                    for (int a = 0; a < 3; ++a) {
                        if (a >= n) {
                            terms[a] = {{0, 1}};
                            continue;
                        }
                        // Along a the target sits at a dual vertex (cells) or a
                        // primal vertex; the source cells at the midpoints of
                        // their parts inside the domain (or at their points if
                        // they do not extend along a). One collocated source,
                        // or linear interpolation between the two around the
                        // target (exact for affine fields): the one source
                        // inside at a boundary vertex.
                        const bool spans = (T >> a) & 1u;
                        const bool extends = (A >> a) & 1u;
                        const int e = tgt[a];
                        const bool open = bt[a] != DM_BOUNDARY_PERIODIC;
                        int p0 = e, p1 = e;
                        if (at == ProxyLocation::Cells) {
                            if (!spans) p1 = e + 1;
                            else if (open && G[a].irregular() && N[a] > 1) {
                                // Next to the walls of an irregular axis the dual vertex can
                                // lie off the centre of its cell: interpolate towards it.
                                Real lo, hi;
                                sd::cell_extent(G[a], e, extends, !primal, false, lo, hi);
                                const Real x = G[a].centre(e), mid = Real(0.5) * (lo + hi);
                                if (std::abs(x - mid) > Real(1e-12) * G[a].h) {
                                    // The neighbour towards it, or the other one at a wall
                                    // (linear extrapolation).
                                    p1 = x > mid ? e + 1 : e - 1;
                                    if (p1 < 0) p1 = e + 1;
                                    if (p1 > static_cast<int>(N[a]) - 1) p1 = e - 1;
                                }
                            }
                        } else if (spans) {
                            p0 = e - 1;
                            if (open && e == 0) p0 = 0;
                            if (open && e == N[a]) p1 = e - 1;
                        }
                        if (p0 == p1) {
                            terms[a] = {{p0, 1}};
                            continue;
                        }
                        const Real x = at == ProxyLocation::Cells ? G[a].centre(e) : G[a].vertex(e);
                        Real lo0, hi0, lo1, hi1;
                        sd::cell_extent(G[a], p0, extends, !primal, false, lo0, hi0);
                        sd::cell_extent(G[a], p1, extends, !primal, false, lo1, hi1);
                        const Real m0 = Real(0.5) * (lo0 + hi0), m1 = Real(0.5) * (lo1 + hi1);
                        const Real w1 = (x - m0) / (m1 - m0);
                        terms[a] = {{p0, 1 - w1}, {p1, w1}};
                    }
                    for (const auto& tz : terms[2])
                        for (const auto& ty : terms[1])
                            for (const auto& tx : terms[0]) {
                                const int p[3] = {tx.p, ty.p, tz.p};
                                Real measure = 1;
                                for (int a = 0; a < n; ++a) {
                                    if (!((A >> a) & 1u)) continue;
                                    Real lo, hi;
                                    sd::cell_extent(G[a], p[a], true, !primal, false, lo, hi);
                                    measure *= hi - lo;
                                }
                                const Real coef = sign * tx.w * ty.w * tz.w / measure;
                                for (int out = 0; out < m_; ++out) {
                                    Real cf = coef;
                                    if (mapped) cf *= piolas[tpos][static_cast<std::size_t>(out * m_ + comp)];
                                    else if (out != comp) continue;
                                    if (cf == 0) continue;
                                    for (int c = 0; c < r; ++c) {
                                        ri.push_back(yl.index(tgt[0], tgt[1], tgt[2], ys.s[ystratum][out * r + c]));
                                        ci.push_back(xl.index(p[0], p[1], p[2], xs.s[xstratum][c]));
                                        vals.push_back(cf);
                                    }
                                }
                            }
                }
    }
    A_ = detail::assemble_coo_local(ydm, xdm, ri, ci, vals, MATAIJKOKKOS);
}

ProxyReconstruction::~ProxyReconstruction() { MatDestroy(&A_); }

std::shared_ptr<const ProxyReconstruction> ProxyReconstruction::create(SpacePtr domain, FieldKind kind, ProxyLocation at,
                                                                       int order)
{
    if (!domain) throw Error("ProxyReconstruction::create: null space");
    return std::shared_ptr<const ProxyReconstruction>(new ProxyReconstruction(std::move(domain), kind, at, order));
}

void ProxyReconstruction::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMult(A_, x.global_vec(), y.global_vec()));
}

void ProxyReconstruction::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMultTranspose(A_, y.global_vec(), x.global_vec()));
}

Mat ProxyReconstruction::assemble(MatType type) const
{
    Mat B;
    DECLIB_PETSC(MatConvert(A_, type, MAT_INITIAL_MATRIX, &B));
    return B;
}

bool ProxyReconstruction::lower(ir::NodeBuilder& b) const
{
    if (!rows_tried_) {
        rows_tried_ = true;
        rows_ = ir::MatrixStencil::create(A_, range_->dm(), domain_->dm(), domain_->manifold().dimension(),
                                          "weights of " + name());
    }
    return ir::MatrixStencil::lower(rows_, b);
}

std::string ProxyReconstruction::name() const
{
    return std::string("proxy_") + (at_ == ProxyLocation::Cells ? "cells" : "vertices") +
           (order_ > 2 ? std::to_string(order_) : std::string());
}

Form reconstruct_proxy(const Form& f, FieldKind kind, ProxyLocation at, int order)
{
    const auto R = ProxyReconstruction::create(f.space_ptr(), kind, at, order);
    Form y(R->range());
    R->apply(f, y);
    return y;
}

} // namespace declib
