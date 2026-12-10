// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/collocation.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "stag/collocation_tables.hpp"
#include "stag/galerkin.hpp"
#include "stag/global_index.hpp"
#include "stag/metric_averaged.hpp"
#include "stag/small_matrix.hpp"

namespace declib::detail {

namespace {

using stag::AxisGrid;

// The reference axes of a rectilinear or structured mapped geometry, and
// the map when there is one.
struct Reference {
    std::array<AxisGrid, 3> axes;
    const MappedGeometry* mapped = nullptr;
};

Reference reference_of(const Geometry& geometry)
{
    Reference r;
    if (const auto g = stag::axis_grids(geometry)) {
        r.axes = *g;
        return r;
    }
    const auto g = stag::reference_axis_grids(geometry);
    r.mapped = dynamic_cast<const MappedGeometry*>(&geometry);
    if (!g || !r.mapped)
        throw TypeError("HodgeStar: the collocation scheme needs a rectilinear or structured mapped geometry");
    r.axes = *g;
    return r;
}

int wrapped(int i, int N) { return ((i % N) + N) % N; }

// The staggered points at which the stencil reads the metric: the points of
// the cells of each stratum (cell centres along the axes of the stratum,
// vertices along the others), numbered as they are first met.
class Points {
public:
    Points(int n, const std::array<AxisGrid, 3>& axes) : n_(n), axes_(axes) {}

    int add(unsigned A, const int* idx)
    {
        std::uint64_t key = A;
        int w[3] = {0, 0, 0};
        for (int a = n_ - 1; a >= 0; --a) {
            w[a] = wrapped(idx[a], axes_[a].N);
            key = key * static_cast<std::uint64_t>(axes_[a].N) + static_cast<std::uint64_t>(w[a]);
        }
        const auto [it, fresh] = index_.try_emplace(key, static_cast<int>(strata.size()));
        if (fresh) {
            strata.push_back(A);
            for (int a = 0; a < 3; ++a) cells.push_back(w[a]);
        }
        return it->second;
    }

    [[nodiscard]] std::size_t size() const { return strata.size(); }

    std::vector<unsigned> strata; // axes of the cell of each point
    std::vector<int> cells;       // its element index, 3 per point

private:
    int n_;
    std::array<AxisGrid, 3> axes_;
    std::unordered_map<std::uint64_t, int> index_;
};

} // namespace

void check_collocation(DM dm, const Geometry& geometry, int order, MetricStencil stencil, const Material* material)
{
    if (order == 2)
        throw TypeError("HodgeStar: the collocation scheme has orders 4 and 6; its second-order form is "
                        "HodgeScheme::MetricAveraged");
    if (order != 4 && order != 6)
        throw TypeError("HodgeStar: the order of the collocation scheme must be 4 or 6, not " + std::to_string(order));
    const Reference ref = reference_of(geometry);
    const int n = geometry.topology().dimension();
    if (geometry.dual_placement() == DualPlacement::Barycentric)
        throw TypeError("HodgeStar: the collocation scheme needs reference-centre dual vertices (its dual cells are "
                        "the images of the reference dual boxes)");
    if (stencil == MetricStencil::Collocated)
        throw TypeError("HodgeStar: MetricStencil::Collocated is not implemented yet");
    if (material && material->is_tensor())
        throw TypeError("HodgeStar: the collocation scheme does not support tensor materials yet (use a scalar "
                        "coefficient)");
    for (int a = 0; a < n; ++a) {
        const AxisGrid& g = ref.axes[static_cast<std::size_t>(a)];
        if (!g.periodic)
            throw TypeError("HodgeStar: the collocation scheme is not implemented yet on non-periodic axes");
        if (g.N < order)
            throw TypeError("HodgeStar: the collocation scheme of order " + std::to_string(order) +
                            " needs at least " + std::to_string(order) + " cells along every axis, not " +
                            std::to_string(g.N));
    }
    PetscInt sw = 0;
    DECLIB_PETSC(DMStagGetStencilWidth(dm, &sw));
    if (sw < order / 2 - 1)
        throw TypeError("HodgeStar: the collocation scheme of order " + std::to_string(order) +
                        " needs a topology stencil width of at least " + std::to_string(order / 2 - 1) + ", not " +
                        std::to_string(sw));
}

Mat collocation_star(DM xdm, DM ydm, const Geometry& geometry, int k, int ncomp, int order, MetricStencil stencil,
                     const Material* material, MatType type, bool row_signs)
{
    check_collocation(xdm, geometry, order, stencil, material);
    const Reference ref = reference_of(geometry);
    const auto& G = ref.axes;
    const int n = geometry.topology().dimension();
    const unsigned all = (1u << n) - 1u;
    const CollocationStencils st = collocation_stencils(order);
    const int R = st.radius, reach = st.reach;
    // Cross terms only where the metric has them.
    const bool cross = ref.mapped && !geometry.is_orthogonal() && k > 0 && k < n;
    const bool pwc = material && material->is_piecewise_constant();

    std::vector<unsigned> masks; // the strata of k-cells; a component is its position here
    int comp_of[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    for (unsigned A = 0; A <= all; ++A)
        if (std::popcount(A) == k) {
            comp_of[A] = static_cast<int>(masks.size());
            masks.push_back(A);
        }
    const int m = static_cast<int>(masks.size());
    Real volume = 1;
    for (int a = 0; a < n; ++a) volume *= G[static_cast<std::size_t>(a)].h;

    // The interpolation of component B to a point of component A: the
    // offsets of the cells of B it reads along the axis p that A spans and B
    // does not (vertices around the centre) and the axis q that B spans and
    // A does not (centres around the vertex), with the product weights.
    struct Neighbour {
        int off[3];
        Real weight;
    };
    auto make_neighbours = [&](unsigned A, unsigned B) {
        const int p = std::countr_zero(A & ~B), q = std::countr_zero(B & ~A);
        std::vector<Neighbour> out;
        for (int mp = 0; mp < 2 * reach; ++mp)
            for (int mq = 0; mq < 2 * reach; ++mq) {
                Neighbour nb{{0, 0, 0}, PetscRealPart(st.interpolation[mp]) * PetscRealPart(st.interpolation[mq])};
                nb.off[p] = mp - (reach - 1);
                nb.off[q] = mq - reach;
                out.push_back(nb);
            }
        return out;
    };
    std::vector<Neighbour> table[8][8];
    if (cross)
        for (const unsigned A : masks)
            for (const unsigned B : masks)
                if (A != B) table[A][B] = make_neighbours(A, B);
    auto neighbours = [&](unsigned A, unsigned B) -> const std::vector<Neighbour>& { return table[A][B]; };

    // Pass 1: the points the owned rows read.
    Points points(n, G);
    for (const unsigned A : masks) {
        const auto own = stag::detail::owned_cells(ydm, A);
        int idx[3] = {0, 0, 0};
        for (idx[2] = own.lo[2]; idx[2] < own.hi[2]; ++idx[2])
            for (idx[1] = own.lo[1]; idx[1] < own.hi[1]; ++idx[1])
                for (idx[0] = own.lo[0]; idx[0] < own.hi[0]; ++idx[0]) {
                    points.add(A, idx);
                    if (!cross) continue;
                    for (const unsigned B : masks) {
                        if (B == A) continue;
                        for (const Neighbour& nb : neighbours(A, B)) {
                            const int j[3] = {idx[0] + nb.off[0], idx[1] + nb.off[1], idx[2] + nb.off[2]};
                            points.add(B, j);
                        }
                    }
                }
    }

    // kappa at the points: sqrt(g) times the k-th compound of g^{-1}, with the material inside.
    const std::size_t np = points.size();
    const auto un = static_cast<std::size_t>(n);
    std::vector<Real> xi(np * un), J(np * un * un, 0);
    for (std::size_t p = 0; p < np; ++p)
        for (int a = 0; a < n; ++a) {
            const AxisGrid& g = G[static_cast<std::size_t>(a)];
            const int i = points.cells[p * 3 + static_cast<std::size_t>(a)];
            xi[p * un + static_cast<std::size_t>(a)] = (points.strata[p] >> a) & 1u ? g.centre(i) : g.vertex(i);
        }
    if (ref.mapped) {
        if (np) stag::grid_jacobian(*ref.mapped, xi, J);
    } else {
        for (std::size_t p = 0; p < np; ++p)
            for (std::size_t a = 0; a < un; ++a) J[p * un * un + a * un + a] = 1;
    }
    std::vector<Real> weight(np, 1);
    if (material) {
        // A smooth coefficient at the point; a piecewise-constant one as the
        // mean of the primal n-cells that meet there.
        std::vector<Real> pts, x;
        std::vector<std::size_t> first(np + 1, 0);
        for (std::size_t p = 0; p < np; ++p) {
            if (!pwc) {
                for (std::size_t a = 0; a < un; ++a) pts.push_back(xi[p * un + a]);
                first[p + 1] = first[p] + 1;
                continue;
            }
            const unsigned across = all & ~points.strata[p];
            const int count = 1 << std::popcount(across);
            for (int s = 0; s < count; ++s) {
                int bit = 0;
                for (int a = 0; a < n; ++a) {
                    const AxisGrid& g = G[static_cast<std::size_t>(a)];
                    int i = points.cells[p * 3 + static_cast<std::size_t>(a)];
                    if ((across >> a) & 1u) i = wrapped(i - ((s >> bit++) & 1), g.N);
                    pts.push_back(g.centre(i));
                }
            }
            first[p + 1] = first[p] + static_cast<std::size_t>(count);
        }
        x.assign(pts.size(), 0);
        if (ref.mapped) {
            if (!pts.empty()) ref.mapped->map(pts, x);
        } else {
            x = pts;
        }
        std::vector<Real> K(un * un);
        for (std::size_t p = 0; p < np; ++p) {
            Real sum = 0;
            for (std::size_t s = first[p]; s < first[p + 1]; ++s) {
                material->matrix_at(std::span<const Real>(&x[s * un], un), K);
                sum += K[0];
            }
            weight[p] = sum / static_cast<Real>(first[p + 1] - first[p]);
        }
    }
    const auto um = static_cast<std::size_t>(m);
    std::vector<Real> kappa(np * um * um);
    for (std::size_t p = 0; p < np; ++p) {
        const Real* Jp = &J[p * un * un];
        const Real adet = std::abs(stag::detail::minor_det(Jp, n, all, all));
        Real Ji[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, gi[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (!stag::detail::inverse_jacobian(Jp, n, Ji, false))
            throw Error("HodgeStar: the map of the geometry is singular at a metric point");
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b) {
                Real s = 0;
                for (int c = 0; c < n; ++c) s += Ji[a * n + c] * Ji[b * n + c];
                gi[a * n + b] = s;
            }
        for (int a = 0; a < m; ++a)
            for (int b = 0; b < m; ++b)
                kappa[(p * um + static_cast<std::size_t>(a)) * um + static_cast<std::size_t>(b)] =
                    stag::detail::minor_det(gi, n, masks[static_cast<std::size_t>(a)],
                                            masks[static_cast<std::size_t>(b)]) *
                    adet * weight[p];
    }

    // Pass 2: G (cell integrals to point values) and H T (the weighted point
    // stencil), rows owned by this rank, in global indices.
    const stag::detail::GlobalIndex gx(xdm), gy(ydm);
    std::vector<PetscInt> gr, gc, tr, tc;
    std::vector<PetscScalar> gv, tv;
    for (const unsigned A : masks) {
        const int ia = comp_of[A];
        // The tensor-product deconvolution along the axes of A.
        std::vector<Neighbour> deconv{{{0, 0, 0}, Real(1)}};
        for (int a = 0; a < n; ++a) {
            if (!((A >> a) & 1u)) continue;
            std::vector<Neighbour> next;
            for (const Neighbour& d : deconv)
                for (int o = -R; o <= R; ++o) {
                    Neighbour e = d;
                    e.off[a] = o;
                    e.weight *= PetscRealPart(st.deconvolution[o + R]) / G[static_cast<std::size_t>(a)].h;
                    next.push_back(e);
                }
            deconv = std::move(next);
        }
        const auto own = stag::detail::owned_cells(ydm, A);
        int idx[3] = {0, 0, 0};
        auto index = [&](const stag::detail::GlobalIndex& gi, unsigned S, const int* j, int c) {
            int w[3] = {0, 0, 0};
            for (int a = 0; a < n; ++a) w[a] = wrapped(j[a], G[static_cast<std::size_t>(a)].N);
            return gi(S, w[0], w[1], w[2], c);
        };
        for (idx[2] = own.lo[2]; idx[2] < own.hi[2]; ++idx[2])
            for (idx[1] = own.lo[1]; idx[1] < own.hi[1]; ++idx[1])
                for (idx[0] = own.lo[0]; idx[0] < own.hi[0]; ++idx[0]) {
                    const auto p = static_cast<std::size_t>(points.add(A, idx));
                    const Real* kp = &kappa[p * um * um];
                    for (int c = 0; c < ncomp; ++c) {
                        const PetscInt row = index(gy, A, idx, c);
                        for (const Neighbour& d : deconv) {
                            const int j[3] = {idx[0] + d.off[0], idx[1] + d.off[1], idx[2] + d.off[2]};
                            gr.push_back(row);
                            gc.push_back(index(gx, A, j, c));
                            gv.push_back(d.weight);
                        }
                        tr.push_back(row);
                        tc.push_back(row);
                        tv.push_back(volume * kp[ia * m + ia]);
                    }
                    if (!cross) continue;
                    for (const unsigned B : masks) {
                        if (B == A) continue;
                        const int ib = comp_of[B];
                        for (const Neighbour& nb : neighbours(A, B)) {
                            const int j[3] = {idx[0] + nb.off[0], idx[1] + nb.off[1], idx[2] + nb.off[2]};
                            const auto q = static_cast<std::size_t>(points.add(B, j));
                            const Real v = volume * nb.weight * Real(0.5) *
                                           (kp[ia * m + ib] + kappa[q * um * um + static_cast<std::size_t>(ia * m + ib)]);
                            for (int c = 0; c < ncomp; ++c) {
                                tr.push_back(index(gy, A, idx, c));
                                tc.push_back(index(gy, B, j, c));
                                tv.push_back(v);
                            }
                        }
                    }
                }
    }
    Mat Gm = assemble_coo_global(ydm, xdm, gr, gc, gv, MATAIJ);
    Mat Tm = assemble_coo_global(ydm, ydm, tr, tc, tv, MATAIJ);
    Mat M;
    DECLIB_PETSC(MatPtAP(Tm, Gm, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &M));
    MatDestroy(&Gm);
    MatDestroy(&Tm);

    if (cross && stencil == MetricStencil::Averaged) {
        const Positivity pos = check_positivity(M);
        if (pos.estimated && !(pos.lambda_min > positivity_floor)) {
            MatDestroy(&M);
            throw TypeError("HodgeStar: the collocation star of " + std::to_string(k) +
                            "-forms with MetricStencil::Averaged is not positive definite on this grid (scaled "
                            "off-diagonal row sum " +
                            std::to_string(pos.row_sum) + ", estimated smallest scaled eigenvalue " +
                            std::to_string(pos.lambda_min) +
                            "): the grid is too skewed; use the Galerkin scheme (HodgeOptions::mgd)");
        }
    }

    // The star in the requested type, with the row signs.
    Vec signs = nullptr;
    if (row_signs) {
        DECLIB_PETSC(MatCreateVecs(M, nullptr, &signs));
        galerkin_row_signs(ydm, Complex::Primal, k, ncomp, signs);
        DECLIB_PETSC(MatDiagonalScale(M, signs, nullptr));
        VecDestroy(&signs);
    }
    PetscInt r0 = 0, r1 = 0;
    DECLIB_PETSC(MatGetOwnershipRange(M, &r0, &r1));
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    for (PetscInt row = r0; row < r1; ++row) {
        PetscInt nc = 0;
        const PetscInt* cols = nullptr;
        const PetscScalar* v = nullptr;
        DECLIB_PETSC(MatGetRow(M, row, &nc, &cols, &v));
        for (PetscInt j = 0; j < nc; ++j) {
            if (v[j] == PetscScalar(0)) continue;
            ri.push_back(row);
            ci.push_back(cols[j]);
            vals.push_back(v[j]);
        }
        DECLIB_PETSC(MatRestoreRow(M, row, &nc, &cols, &v));
    }
    MatDestroy(&M);
    return assemble_coo_global(ydm, xdm, ri, ci, vals, type);
}

Mat collocation_pairing(DM rdm, DM cdm, const Geometry& geometry, int ks, int ncomp, int order, MatType type)
{
    check_collocation(cdm, geometry, order, MetricStencil::Averaged, nullptr);
    const Reference ref = reference_of(geometry);
    const int n = geometry.topology().dimension();
    const CollocationStencils st = collocation_stencils(order);
    const int R = st.radius, w = 2 * R + 1;
    const stag::detail::GlobalIndex gr(rdm), gc(cdm);
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    int total = 1;
    for (int a = 0; a < n; ++a) total *= w;
    for (unsigned T = 0; T < (1u << n); ++T) {
        if (std::popcount(T) != ks) continue;
        const auto own = stag::detail::owned_cells(rdm, T);
        int idx[3] = {0, 0, 0};
        for (idx[2] = own.lo[2]; idx[2] < own.hi[2]; ++idx[2])
            for (idx[1] = own.lo[1]; idx[1] < own.hi[1]; ++idx[1])
                for (idx[0] = own.lo[0]; idx[0] < own.hi[0]; ++idx[0])
                    for (int e = 0; e < total; ++e) {
                        int j[3] = {idx[0], idx[1], idx[2]}, r = e;
                        Scalar v = 1;
                        for (int a = 0; a < n; ++a) {
                            const int o = r % w - R;
                            r /= w;
                            v *= st.deconvolution[o + R];
                            j[a] = wrapped(idx[a] + o, ref.axes[static_cast<std::size_t>(a)].N);
                        }
                        for (int c = 0; c < ncomp; ++c) {
                            ri.push_back(gr(T, idx[0], idx[1], idx[2], c));
                            ci.push_back(gc(T, j[0], j[1], j[2], c));
                            vals.push_back(v);
                        }
                    }
    }
    return assemble_coo_global(rdm, cdm, ri, ci, vals, type);
}

StencilOp collocation_deconvolution(int n, int ks, int ncomp, int axis, int order)
{
    const CollocationStencils st = collocation_stencils(order);
    StencilOp op;
    op.dim = n;
    op.ncomp = ncomp;
    for (unsigned T = 0; T < (1u << n); ++T) {
        if (std::popcount(T) != ks) continue;
        StencilRow row;
        row.dst_axes = T;
        row.dst = stag::detail::stratum_index(T, n);
        for (int o = -st.radius; o <= st.radius; ++o) {
            StencilTerm t{row.dst, {0, 0, 0}, st.deconvolution[o + st.radius]};
            t.off[axis] = o;
            row.terms.push_back(t);
        }
        op.rows.push_back(std::move(row));
    }
    return op;
}

} // namespace declib::detail
