// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/collocation.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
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
#include "stag/global_index.hpp"
#include "stag/hodge_sbp_tables.hpp"
#include "stag/metric_averaged.hpp"
#include "stag/small_matrix.hpp"
#include "stag/stencil.hpp"

namespace declib::detail {

namespace {

using stag::AxisGrid;
using Axis = CollocationAxis;
using Rows = Axis::Rows;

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

Rows band_rows(const CollocationBand& b, int nr, int nc)
{
    Rows r(static_cast<std::size_t>(nr));
    for (int j = 0; j < nr; ++j) {
        auto& row = r[static_cast<std::size_t>(j)];
        if (j < b.rows) {
            for (int i = 0; i < b.cols; ++i)
                if (const Real w = PetscRealPart(b.wall[j * b.cols + i]); w != 0) row.emplace_back(i, w);
        } else if (nr - 1 - j < b.rows) { // the mirror image of the low wall
            const int jj = nr - 1 - j;
            for (int i = 0; i < b.cols; ++i)
                if (const Real w = PetscRealPart(b.wall[jj * b.cols + i]); w != 0) row.emplace_back(nc - 1 - i, w);
        } else {
            for (int o = -b.radius; o <= b.radius; ++o) {
                const Real w = PetscRealPart(b.interior[o + b.radius]);
                if (w != 0 && j + o >= 0 && j + o < nc) row.emplace_back(j + o, w);
            }
        }
    }
    return r;
}

Axis make_axis(const AxisGrid& g, int order)
{
    Axis ax;
    ax.N = g.N;
    ax.periodic = g.periodic;
    ax.h = g.h;
    const int N = g.N;
    if (g.periodic) {
        const CollocationStencils st = collocation_stencils(order);
        ax.np = ax.nv = N;
        ax.hc.assign(static_cast<std::size_t>(N), 1);
        ax.hn.assign(static_cast<std::size_t>(N), 1);
        ax.S.resize(static_cast<std::size_t>(N));
        ax.Ixc.resize(static_cast<std::size_t>(N));
        ax.Icx.resize(static_cast<std::size_t>(N));
        for (int j = 0; j < N; ++j) {
            ax.xp.push_back(g.centre(j));
            ax.xv.push_back(g.vertex(j));
            for (int o = -st.radius; o <= st.radius; ++o)
                ax.S[static_cast<std::size_t>(j)].emplace_back(wrapped(j + o, N),
                                                               PetscRealPart(st.deconvolution[o + st.radius]));
            // The centre of cell j lies between vertices j and j + 1; vertex j between centres j - 1 and j.
            for (int m = 0; m < 2 * st.reach; ++m) {
                const Real w = PetscRealPart(st.interpolation[m]);
                ax.Ixc[static_cast<std::size_t>(j)].emplace_back(wrapped(j - (st.reach - 1) + m, N), w);
                ax.Icx[static_cast<std::size_t>(j)].emplace_back(wrapped(j - st.reach + m, N), w);
            }
        }
        ax.St = ax.S;
        ax.lo = ax.ilo = st.symbol_min;
        ax.hi = ax.ihi = st.symbol_max;
        ax.terms = ax.iterms = st.chebyshev_terms;
        return ax;
    }
    const SbpTable sb = sbp_table(g.layout, order);
    const CollocationWalls cw = collocation_walls(g.layout, order);
    ax.np = N + 2;
    ax.nv = N + 1;
    for (int j = 0; j < N + 2; ++j) {
        ax.xp.push_back(j == 0 ? g.vertex(0) : j == N + 1 ? g.vertex(N) : g.centre(j - 1));
        ax.hc.push_back(PetscRealPart(j < sb.hc_rows           ? sb.hc[j]
                                      : N + 1 - j < sb.hc_rows ? sb.hc[N + 1 - j]
                                                               : Scalar(1)));
    }
    for (int i = 0; i <= N; ++i) {
        ax.xv.push_back(g.vertex(i));
        ax.hn.push_back(PetscRealPart(i < sb.vertex_rows       ? sb.vertex[i]
                                      : N - i < sb.vertex_rows ? sb.vertex[N - i]
                                                               : Scalar(1)));
    }
    ax.S.resize(static_cast<std::size_t>(N + 2));
    const int Rs = sb.smap_radius;
    for (int j = 0; j < N + 2; ++j) {
        auto& row = ax.S[static_cast<std::size_t>(j)];
        if (j < sb.smap_rows) {
            for (int i = 0; i < sb.smap_cols; ++i)
                if (const Real w = PetscRealPart(sb.smap[j * sb.smap_cols + i]); w != 0) row.emplace_back(i, w);
        } else if (N + 1 - j < sb.smap_rows) { // the mirror image of the low wall
            const int jj = N + 1 - j;
            for (int i = 0; i < sb.smap_cols; ++i)
                if (const Real w = PetscRealPart(sb.smap[jj * sb.smap_cols + i]); w != 0) row.emplace_back(N - 1 - i, w);
        } else {
            for (int o = -Rs; o <= Rs; ++o)
                if (const Real w = PetscRealPart(sb.smap_interior[o + Rs]); w != 0) row.emplace_back(j - 1 + o, w);
        }
    }
    ax.St = band_rows(cw.dual, N + 1, N + 1);
    ax.Ixc = band_rows(cw.to_points, N + 2, N + 1);
    ax.Icx = band_rows(cw.to_vertices, N + 1, N + 2);
    ax.lo = cw.dual_min;
    ax.hi = cw.dual_max;
    ax.terms = cw.dual_terms;
    ax.ilo = cw.interior_min;
    ax.ihi = cw.interior_max;
    ax.iterms = cw.interior_terms;
    return ax;
}

// Global indices of the points of the construction: for each stratum A of
// k-cells, the points of S along the axes of A and the vertices along the
// others (q[a] the point or vertex number of axis a), with `ncomp`
// components each. A point belongs to the rank that owns the DMStag cell it
// sits at (a wall point to the rank of the first or last cell); on each rank
// the strata follow one another, each a box in k, j, i order with the
// components innermost.
class PointIndex {
public:
    PointIndex(DM dm, int n, int ncomp, const std::vector<unsigned>& masks, const std::array<Axis, 3>& ax)
        : n_(n), ncomp_(ncomp), masks_(masks)
    {
        PetscInt r[3] = {1, 1, 1};
        DECLIB_PETSC(DMStagGetNumRanks(dm, &r[0], &r[1], &r[2]));
        const PetscInt* l[3] = {nullptr, nullptr, nullptr};
        DECLIB_PETSC(DMStagGetOwnershipRanges(dm, &l[0], &l[1], &l[2]));
        for (int a = 0; a < 3; ++a) {
            const bool used = a < n;
            ranks_[a] = used ? static_cast<int>(r[a]) : 1;
            N_[a] = used ? ax[static_cast<std::size_t>(a)].N : 1;
            periodic_[a] = !used || ax[static_cast<std::size_t>(a)].periodic;
            start_[a].assign(static_cast<std::size_t>(ranks_[a] + 1), 0);
            for (int q = 0; q < ranks_[a]; ++q)
                start_[a][static_cast<std::size_t>(q + 1)] = start_[a][static_cast<std::size_t>(q)] +
                                                              (used ? static_cast<int>(l[a][q]) : 1);
        }
        MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(dm));
        PetscMPIInt rank = 0;
        DECLIB_PETSC(MPI_Comm_rank(comm, &rank));
        rank_ = static_cast<int>(rank);
        const int nranks = ranks_[0] * ranks_[1] * ranks_[2];
        const std::size_t ms = masks_.size() + 1;
        soff_.assign(static_cast<std::size_t>(nranks) * ms, 0);
        offset_.assign(static_cast<std::size_t>(nranks + 1), 0);
        for (int q = 0; q < nranks; ++q) {
            const int rr[3] = {q % ranks_[0], (q / ranks_[0]) % ranks_[1], q / (ranks_[0] * ranks_[1])};
            for (std::size_t s = 0; s < masks_.size(); ++s)
                soff_[static_cast<std::size_t>(q) * ms + s + 1] =
                    soff_[static_cast<std::size_t>(q) * ms + s] + rank_box(rr, masks_[s]).size() * ncomp_;
            offset_[static_cast<std::size_t>(q + 1)] =
                offset_[static_cast<std::size_t>(q)] + soff_[static_cast<std::size_t>(q) * ms + masks_.size()];
        }
        me_[0] = rank_ % ranks_[0];
        me_[1] = (rank_ / ranks_[0]) % ranks_[1];
        me_[2] = rank_ / (ranks_[0] * ranks_[1]);
    }

    [[nodiscard]] PetscInt local_size() const
    {
        return offset_[static_cast<std::size_t>(rank_ + 1)] - offset_[static_cast<std::size_t>(rank_)];
    }
    [[nodiscard]] PetscInt rstart() const { return offset_[static_cast<std::size_t>(rank_)]; }

    // The points of stratum A this rank owns.
    [[nodiscard]] stag::detail::Box box(unsigned A) const { return rank_box(me_, A); }
    // Local offset of the first point of stratum A, and the number of entries.
    [[nodiscard]] PetscInt stratum_begin(unsigned A) const
    {
        return soff_[static_cast<std::size_t>(rank_) * (masks_.size() + 1) + slot(A)];
    }
    [[nodiscard]] PetscInt stratum_size(unsigned A) const
    {
        const std::size_t base = static_cast<std::size_t>(rank_) * (masks_.size() + 1) + slot(A);
        return soff_[base + 1] - soff_[base];
    }

    // Global index of component c of point q of stratum A (wrapped on periodic axes).
    [[nodiscard]] PetscInt operator()(unsigned A, const int* q, int c) const
    {
        int r[3] = {0, 0, 0};
        for (int a = 0; a < n_; ++a) {
            const bool in = (A >> a) & 1u;
            int e = q[a];
            if (!periodic_[a]) e = in ? std::clamp(q[a] - 1, 0, N_[a] - 1) : std::min(q[a], N_[a] - 1);
            const auto& s = start_[a];
            r[a] = static_cast<int>(std::upper_bound(s.begin(), s.end(), e) - s.begin()) - 1;
        }
        const int rank = r[0] + ranks_[0] * (r[1] + ranks_[1] * r[2]);
        const stag::detail::Box b = rank_box(r, A);
        long lin = 0;
        for (int a = 2; a >= 0; --a) lin = lin * (b.hi[a] - b.lo[a]) + (a < n_ ? q[a] - b.lo[a] : 0);
        return offset_[static_cast<std::size_t>(rank)] +
               soff_[static_cast<std::size_t>(rank) * (masks_.size() + 1) + slot(A)] + lin * ncomp_ + c;
    }

private:
    [[nodiscard]] std::size_t slot(unsigned A) const
    {
        return static_cast<std::size_t>(std::find(masks_.begin(), masks_.end(), A) - masks_.begin());
    }

    [[nodiscard]] stag::detail::Box rank_box(const int* r, unsigned A) const
    {
        stag::detail::Box b;
        for (int a = 0; a < n_; ++a) {
            const int s = start_[a][static_cast<std::size_t>(r[a])], e = start_[a][static_cast<std::size_t>(r[a] + 1)];
            const bool in = (A >> a) & 1u;
            if (periodic_[a]) {
                b.lo[a] = s;
                b.hi[a] = e;
            } else if (in) {
                b.lo[a] = s == 0 ? 0 : s + 1;
                b.hi[a] = e == N_[a] ? N_[a] + 2 : e + 1;
            } else {
                b.lo[a] = s;
                b.hi[a] = e == N_[a] ? N_[a] + 1 : e;
            }
        }
        return b;
    }

    int n_, ncomp_;
    std::vector<unsigned> masks_;
    int ranks_[3] = {1, 1, 1};
    int N_[3] = {1, 1, 1};
    bool periodic_[3] = {true, true, true};
    std::array<std::vector<int>, 3> start_;
    int rank_ = 0;
    int me_[3] = {0, 0, 0};
    std::vector<PetscInt> soff_;
    std::vector<PetscInt> offset_;
};

} // namespace

Mat coo_matrix(MPI_Comm comm, PetscInt rows, PetscInt cols, std::vector<PetscInt>& ri, std::vector<PetscInt>& ci,
               std::vector<PetscScalar>& v, MatType type)
{
    Mat A;
    DECLIB_PETSC(MatCreate(comm, &A));
    DECLIB_PETSC(MatSetSizes(A, rows, cols, PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(v.size()), ri.data(), ci.data()));
    DECLIB_PETSC(MatSetValuesCOO(A, v.data(), INSERT_VALUES));
    return A;
}

namespace {

// The owned rows of A, re-emitted with global COO indices between two DMStag layouts.
Mat reemit(Mat A, DM rdm, DM cdm, MatType type)
{
    PetscInt r0 = 0, r1 = 0;
    DECLIB_PETSC(MatGetOwnershipRange(A, &r0, &r1));
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    for (PetscInt row = r0; row < r1; ++row) {
        PetscInt nc = 0;
        const PetscInt* cols = nullptr;
        const PetscScalar* v = nullptr;
        DECLIB_PETSC(MatGetRow(A, row, &nc, &cols, &v));
        for (PetscInt j = 0; j < nc; ++j) {
            if (v[j] == PetscScalar(0)) continue;
            ri.push_back(row);
            ci.push_back(cols[j]);
            vals.push_back(v[j]);
        }
        DECLIB_PETSC(MatRestoreRow(A, row, &nc, &cols, &v));
    }
    return assemble_coo_global(rdm, cdm, ri, ci, vals, type);
}

// d_i = sum_p A_pi B_pi over all rows p (A and B with the same row and
// column layouts, sorted rows): column sums of the entrywise product,
// accumulated across ranks into d (layout of the columns).
void column_sums_of_product(Mat A, Mat B, Vec d)
{
    DECLIB_PETSC(VecSet(d, 0));
    PetscInt r0 = 0, r1 = 0;
    DECLIB_PETSC(MatGetOwnershipRange(A, &r0, &r1));
    std::vector<PetscInt> idx;
    std::vector<PetscScalar> val;
    for (PetscInt row = r0; row < r1; ++row) {
        PetscInt na = 0, nb = 0;
        const PetscInt *ca = nullptr, *cb = nullptr;
        const PetscScalar *va = nullptr, *vb = nullptr;
        DECLIB_PETSC(MatGetRow(A, row, &na, &ca, &va));
        std::vector<PetscInt> cols(ca, ca + na);
        std::vector<PetscScalar> vals(va, va + na);
        PetscInt keep = na; // MatRestoreRow zeroes the count
        DECLIB_PETSC(MatRestoreRow(A, row, &keep, &ca, &va));
        DECLIB_PETSC(MatGetRow(B, row, &nb, &cb, &vb));
        for (PetscInt i = 0, j = 0; i < na && j < nb;) {
            if (cols[static_cast<std::size_t>(i)] < cb[j]) {
                ++i;
            } else if (cb[j] < cols[static_cast<std::size_t>(i)]) {
                ++j;
            } else {
                idx.push_back(cb[j]);
                val.push_back(vals[static_cast<std::size_t>(i)] * vb[j]);
                ++i;
                ++j;
            }
        }
        DECLIB_PETSC(MatRestoreRow(B, row, &nb, &cb, &vb));
    }
    DECLIB_PETSC(VecSetValues(d, static_cast<PetscInt>(idx.size()), idx.data(), val.data(), ADD_VALUES));
    DECLIB_PETSC(VecAssemblyBegin(d));
    DECLIB_PETSC(VecAssemblyEnd(d));
}

// The positivity check of check_positivity() on M = G^T (H T) G without
// assembling M: the scaled off-diagonal row sums are bounded by those of
// |G|^T |H T| |G| (diagonal dominance below 1 proves positivity), and
// otherwise the smallest eigenvalue of the scaled M is estimated by Lanczos
// (CG) on the factored product.
Positivity check_positivity_factored(Mat G, Mat HT, Mat absG, Mat absHT, Vec diag)
{
    Positivity out;
    Vec l, t, u, v;
    DECLIB_PETSC(VecDuplicate(diag, &l));
    DECLIB_PETSC(VecCopy(diag, l));
    DECLIB_PETSC(VecAbs(l));
    DECLIB_PETSC(VecSqrtAbs(l));
    DECLIB_PETSC(VecReciprocal(l));
    DECLIB_PETSC(MatCreateVecs(G, nullptr, &t));
    DECLIB_PETSC(VecDuplicate(t, &u));
    DECLIB_PETSC(VecDuplicate(l, &v));
    DECLIB_PETSC(MatMult(absG, l, t));
    DECLIB_PETSC(MatMult(absHT, t, u));
    DECLIB_PETSC(MatMultTranspose(absG, u, v));
    DECLIB_PETSC(VecPointwiseMult(v, v, l));
    DECLIB_PETSC(VecShift(v, -1)); // the scaled diagonal is 1
    PetscReal worst = 0;
    DECLIB_PETSC(VecMax(v, nullptr, &worst));
    out.row_sum = worst;
    if (!(worst < 1)) {
        out.estimated = true;
        struct Ctx {
            Mat G, HT;
            Vec l, t, u, s;
        } ctx{G, HT, l, t, u, nullptr};
        DECLIB_PETSC(VecDuplicate(l, &ctx.s));
        PetscInt m = 0, N = 0;
        DECLIB_PETSC(VecGetLocalSize(l, &m));
        DECLIB_PETSC(VecGetSize(l, &N));
        MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(G));
        Mat S;
        DECLIB_PETSC(MatCreateShell(comm, m, m, N, N, &ctx, &S));
        auto mult = [](Mat A, Vec x, Vec y) -> PetscErrorCode {
            Ctx* c = nullptr;
            PetscCall(MatShellGetContext(A, &c));
            PetscCall(VecPointwiseMult(c->s, c->l, x));
            PetscCall(MatMult(c->G, c->s, c->t));
            PetscCall(MatMult(c->HT, c->t, c->u));
            PetscCall(MatMultTranspose(c->G, c->u, y));
            PetscCall(VecPointwiseMult(y, y, c->l));
            return PETSC_SUCCESS;
        };
        DECLIB_PETSC(MatShellSetOperation(S, MATOP_MULT, reinterpret_cast<void (*)(void)>(+mult)));
        DECLIB_PETSC(MatShellSetVecType(S, VECSTANDARD));
        out.lambda_min = lanczos_lambda_min(S, l);
        MatDestroy(&S);
        VecDestroy(&ctx.s);
    }
    VecDestroy(&l);
    VecDestroy(&t);
    VecDestroy(&u);
    VecDestroy(&v);
    return out;
}

// Chebyshev iteration of `terms` terms for S z = v (or S^T z = v) on the
// interval [lo, hi], from z = 0; z overwrites v.
void chebyshev(Mat S, Vec v, Real lo, Real hi, int terms, bool transpose)
{
    const Real theta = Real(0.5) * (hi + lo), delta = Real(0.5) * (hi - lo), sigma = theta / delta;
    Vec z, s, d, t;
    DECLIB_PETSC(VecDuplicate(v, &z));
    DECLIB_PETSC(VecDuplicate(v, &s));
    DECLIB_PETSC(VecDuplicate(v, &d));
    DECLIB_PETSC(VecDuplicate(v, &t));
    DECLIB_PETSC(VecCopy(v, z));
    DECLIB_PETSC(VecSet(s, 0));
    DECLIB_PETSC(VecCopy(z, d));
    DECLIB_PETSC(VecScale(d, 1 / theta));
    Real rho = 1 / sigma;
    for (int i = 0; i < terms; ++i) {
        DECLIB_PETSC(VecAXPY(s, 1, d));
        if (i + 1 == terms) break;
        if (transpose)
            DECLIB_PETSC(MatMultTranspose(S, d, t));
        else
            DECLIB_PETSC(MatMult(S, d, t));
        DECLIB_PETSC(VecAXPY(z, -1, t));
        const Real next = 1 / (2 * sigma - rho);
        DECLIB_PETSC(VecAXPBY(d, 2 * next / delta, next * rho, z));
        rho = next;
    }
    DECLIB_PETSC(VecCopy(s, v));
    VecDestroy(&z);
    VecDestroy(&s);
    VecDestroy(&d);
    VecDestroy(&t);
}

// The metric at points of the construction (CollocationOperators): the
// matrix kappa of every point, and the split s of its diagonal.
struct PointMetric {
    const Geometry* geometry = nullptr;
    const Material* material = nullptr;
    GalerkinProxy proxy = GalerkinProxy::None;
    MetricStencil stencil = MetricStencil::Averaged;
    int n = 1, k = 0;
    std::array<Axis, 3> ax;
    std::vector<unsigned> masks; // the strata of k-cells, the components of kappa
    bool dual = false;           // kappa~ = kappa^{-1}
    bool cross = false;          // the components couple

    // kappa (masks x masks, row-major) at the points `pq` (three numbers
    // each, point or vertex numbers) of the strata `pstrata`; for Split
    // with cross terms `sdiag` holds s and kappa is kappa_r.
    void at(const std::vector<unsigned>& pstrata, const std::vector<int>& pq, std::vector<Real>& kappa,
            std::vector<Real>& sdiag) const;
};

void PointMetric::at(const std::vector<unsigned>& pstrata, const std::vector<int>& pq, std::vector<Real>& kappa,
                     std::vector<Real>& sdiag) const
{
    const Reference ref = reference_of(*geometry);
    const int m = static_cast<int>(masks.size());
    const auto um = static_cast<std::size_t>(m), un = static_cast<std::size_t>(n);
    const bool tensor = material && material->is_tensor();
    const bool full = tensor && material->is_full_tensor();
    const bool pwc = material && material->is_piecewise_constant();
    // kappa at the points: sqrt(g) times the k-th compound of g^{-1}, with the material inside.
    const std::size_t np = pstrata.size();
    std::vector<Real> xi(np * un), J(np * un * un, 0);
    for (std::size_t p = 0; p < np; ++p)
        for (int a = 0; a < n; ++a) {
            const Axis& g = ax[static_cast<std::size_t>(a)];
            const auto qa = static_cast<std::size_t>(pq[p * 3 + static_cast<std::size_t>(a)]);
            xi[p * un + static_cast<std::size_t>(a)] = ((pstrata[p] >> a) & 1u) ? g.xp[qa] : g.xv[qa];
        }
    if (ref.mapped) {
        if (np) stag::grid_jacobian(*ref.mapped, xi, J);
    } else {
        for (std::size_t p = 0; p < np; ++p)
            for (std::size_t a = 0; a < un; ++a) J[p * un * un + a * un + a] = 1;
    }
    // The material at the points (n x n matrix, or the scalar in its first
    // entry): a smooth coefficient at the point; a piecewise-constant one as
    // the mean of the primal n-cells that meet there.
    const std::size_t nmat = un * un;
    std::vector<Real> wmat;
    if (material) {
        wmat.assign(np * nmat, 0);
        std::vector<Real> pts, x;
        std::vector<std::size_t> first(np + 1, 0);
        for (std::size_t p = 0; p < np; ++p) {
            if (!pwc) {
                for (std::size_t a = 0; a < un; ++a) pts.push_back(xi[p * un + a]);
                first[p + 1] = first[p] + 1;
                continue;
            }
            std::vector<std::vector<int>> cells(un);
            for (int a = 0; a < n; ++a) {
                const Axis& g = ax[static_cast<std::size_t>(a)];
                const int q = pq[p * 3 + static_cast<std::size_t>(a)];
                auto& c = cells[static_cast<std::size_t>(a)];
                if ((pstrata[p] >> a) & 1u) { // a point of S: a cell centre or a wall
                    c.push_back(g.wall(q) ? (q == 0 ? 0 : g.N - 1) : g.point_cell(q));
                } else if (g.periodic) {
                    c = {wrapped(q - 1, g.N), q};
                } else {
                    if (q > 0) c.push_back(q - 1);
                    if (q < g.N) c.push_back(q);
                }
            }
            std::size_t total = 1;
            for (const auto& c : cells) total *= c.size();
            for (std::size_t s = 0; s < total; ++s) {
                std::size_t r = s;
                for (int a = 0; a < n; ++a) {
                    const auto& c = cells[static_cast<std::size_t>(a)];
                    pts.push_back(ref.axes[static_cast<std::size_t>(a)].centre(c[r % c.size()]));
                    r /= c.size();
                }
            }
            first[p + 1] = first[p] + total;
        }
        x.assign(pts.size(), 0);
        if (ref.mapped) {
            if (!pts.empty()) ref.mapped->map(pts, x);
        } else {
            x = pts;
        }
        std::vector<Real> K(nmat);
        const bool frame = ref.mapped && geometry->is_orthogonal() && n > 1 && tensor && !full;
        for (std::size_t p = 0; p < np; ++p) {
            Real* wp = &wmat[p * nmat];
            for (std::size_t s = first[p]; s < first[p + 1]; ++s) {
                material->matrix_at(std::span<const Real>(&x[s * un], un), K);
                for (std::size_t e = 0; e < nmat; ++e) wp[e] += K[e];
            }
            const auto cnt = static_cast<Real>(first[p + 1] - first[p]);
            for (std::size_t e = 0; e < nmat; ++e) wp[e] /= cnt;
            // On an orthogonal map the components of a diagonal tensor act along the grid lines.
            if (frame) stag::detail::rotate_to_grid_frame(&J[p * nmat], n, wp);
        }
    }
    kappa.assign(np * um * um, 0);
    for (std::size_t p = 0; p < np; ++p) {
        const Real* Jp = &J[p * un * un];
        const Real* wp = material ? &wmat[p * nmat] : nullptr;
        for (int a = 0; a < m; ++a)
            for (int b = 0; b < m; ++b)
                kappa[(p * um + static_cast<std::size_t>(a)) * um + static_cast<std::size_t>(b)] =
                    metric_kappa(Jp, n, wp, tensor, proxy, masks[static_cast<std::size_t>(a)],
                                 masks[static_cast<std::size_t>(b)]);
    }
    // The dual side: kappa~ = kappa^{-1} at each point.
    if (dual)
        for (std::size_t p = 0; p < np; ++p) {
            Real* kp = &kappa[p * um * um];
            Real inv[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            if (!stag::detail::inverse_jacobian(kp, m, inv, false))
                throw Error("HodgeStar: the metric of the collocation star is singular at a point");
            std::copy(inv, inv + m * m, kp);
        }
    // Split: the diagonal part s_A / m at each component's own point, and
    // the rest kappa_r = kappa - diag(s)/m collocated.
    sdiag.clear();
    if (stencil == MetricStencil::Split && cross) {
        sdiag.assign(np * um, 0);
        for (std::size_t p = 0; p < np; ++p) {
            Real* kp = &kappa[p * um * um];
            Real inv[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            if (!stag::detail::inverse_jacobian(kp, m, inv, false))
                throw Error("HodgeStar: the metric of the collocation star is singular at a point");
            for (int a = 0; a < m; ++a) {
                const Real sa = 1 / inv[a * m + a];
                sdiag[p * um + static_cast<std::size_t>(a)] = sa;
                kp[a * m + a] -= sa / static_cast<Real>(m);
            }
        }
    }
}

} // namespace

void check_collocation(DM dm, const Geometry& geometry, int order)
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
    for (int a = 0; a < n; ++a) {
        const AxisGrid& g = ref.axes[static_cast<std::size_t>(a)];
        if (g.periodic) {
            if (g.N < order)
                throw TypeError("HodgeStar: the collocation scheme of order " + std::to_string(order) +
                                " needs at least " + std::to_string(order) + " cells along a periodic axis, not " +
                                std::to_string(g.N));
            continue;
        }
        const CollocationWalls cw = collocation_walls(g.layout, order);
        if (!cw.dual.wall)
            throw TypeError("HodgeStar: the collocation scheme on a bounded axis needs the UniformPrimal or "
                            "UniformDual layout (it has no wall tables for the shifted layouts)");
        if (g.N < cw.min_cells)
            throw TypeError("HodgeStar: the collocation scheme of order " + std::to_string(order) +
                            " on this layout needs at least " + std::to_string(cw.min_cells) +
                            " cells along a bounded axis, not " + std::to_string(g.N));
        // The natural data of its dual forms sit on the extended boundary
        // cells, one ghost layer outside the domain.
        PetscInt sw = 0;
        DECLIB_PETSC(DMStagGetStencilWidth(dm, &sw));
        if (sw < 1)
            throw TypeError("HodgeStar: the collocation scheme on a bounded axis needs a topology stencil width of at "
                            "least 1 (the natural boundary data of its dual forms)");
    }
}

struct CollocationOperators::Impl {
    DM xdm = nullptr, ydm = nullptr;
    int n = 1, k = 0, ncomp = 1, order = 4;
    std::array<Axis, 3> ax;
    std::vector<unsigned> masks;
    std::unique_ptr<PointIndex> E;
    PointMetric metric; // the metric at any point, for the generated kernels (point_metric())
    Mat G = nullptr;  // points <- cochains
    Mat T = nullptr;  // the point stencil
    Mat HT = nullptr; // H T (the mass matrix is G^T (H T) G, applied factored)
    Vec diag = nullptr;  // the diagonal of G^T H T G (no signs), layout of xdm
    Vec signs = nullptr; // the row signs of the star, layout of xdm
    mutable Vec wg = nullptr, wt = nullptr; // work vectors on the points
    bool forward = false; // the forward star: R = T G, applied factored
    struct Solve {
        int axis = 0;
        Mat S = nullptr; // S~ along the axis on the points of the stratum (S_int on the dual side)
        Real lo = 1, hi = 1;
        int terms = 0;
    };
    struct Stratum {
        unsigned A = 0;
        IS is = nullptr;
        std::vector<Solve> solves;
    };
    std::vector<Stratum> strata;
    // Owned points copied to y: interior points to the global vector, wall
    // points (faces, edges and corners of the box) to the cells outside the
    // domain in the local vector.
    std::vector<PetscInt> int_e, int_y, face_e, face_y;
    std::vector<Scalar> int_s, face_s;
    // Metric on the dual side: G~ on the wall points along A (from the wall
    // points, whose values are the natural data), and the forward star.
    bool dual = false;
    Mat Gw = nullptr;
    bool dual_forward = false;

    ~Impl()
    {
        MatDestroy(&G);
        MatDestroy(&T);
        MatDestroy(&HT);
        MatDestroy(&Gw);
        VecDestroy(&diag);
        VecDestroy(&signs);
        VecDestroy(&wg);
        VecDestroy(&wt);
        for (auto& s : strata) {
            ISDestroy(&s.is);
            for (auto& v : s.solves) MatDestroy(&v.S);
        }
    }
};

CollocationOperators::CollocationOperators(DM xdm, DM ydm, const Geometry& geometry, int k, int ncomp, int order,
                                           MetricStencil stencil, const Material* material, GalerkinProxy proxy,
                                           unsigned parts, Complex side)
    : impl_(std::make_unique<Impl>()), parts_((parts == MassOnly ? Mass : parts)), side_(side)
{
    check_collocation(xdm, geometry, order);
    const bool dual = side == Complex::Dual;
    if (dual && (parts & Pairing)) throw Error("CollocationOperators: the cross pairing is built on the primal side");
    Impl& I = *impl_;
    I.dual = dual;
    I.xdm = xdm;
    I.ydm = ydm;
    I.k = k;
    I.ncomp = ncomp;
    I.order = order;
    const Reference ref = reference_of(geometry);
    const int n = geometry.topology().dimension();
    I.n = n;
    const unsigned all = (1u << n) - 1u;
    for (int a = 0; a < n; ++a)
        I.ax[static_cast<std::size_t>(a)] = make_axis(ref.axes[static_cast<std::size_t>(a)], order);
    const auto& ax = I.ax;
    // Off-diagonal blocks: where the metric or a full tensor has cross terms
    // (Averaged), always between two or more components (Collocated, Split:
    // their diagonal blocks are interpolated too).
    const bool tensor = material && material->is_tensor();
    if (tensor && proxy == GalerkinProxy::None) throw Error("CollocationOperators: a tensor material needs a proxy");
    const bool full = tensor && material->is_full_tensor();
    const bool averaged = stencil == MetricStencil::Averaged;
    const bool cross = k > 0 && k < n && (!averaged || (ref.mapped && !geometry.is_orthogonal()) || full);
    // The pieces each part needs: the metric (kappa, T) for the mass matrix
    // and the forward star; the cross pairing reads G and the norms only.
    const bool need_mass = parts == MassOnly || (parts & Mass);
    const bool need_metric = need_mass || (parts & Forward);
    int comp_of[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    for (unsigned A = 0; A <= all; ++A)
        if (std::popcount(A) == k) {
            comp_of[A] = static_cast<int>(I.masks.size());
            I.masks.push_back(A);
        }
    const auto& masks = I.masks;
    const int m = static_cast<int>(masks.size());
    const auto um = static_cast<std::size_t>(m);
    I.E = std::make_unique<PointIndex>(xdm, n, ncomp, masks, ax);
    const PointIndex& E = *I.E;
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(xdm));

    auto count = [&](unsigned A, int a) {
        const Axis& g = ax[static_cast<std::size_t>(a)];
        return ((A >> a) & 1u) ? g.np : g.nv;
    };
    auto for_box = [&](const stag::detail::Box& b, auto&& fn) {
        int q[3] = {0, 0, 0};
        for (q[2] = b.lo[2]; q[2] < b.hi[2]; ++q[2])
            for (q[1] = b.lo[1]; q[1] < b.hi[1]; ++q[1])
                for (q[0] = b.lo[0]; q[0] < b.hi[0]; ++q[0]) fn(q);
    };

    // The interpolation of component B to the points of component A: along
    // the axis p that A spans and B does not (vertices to a point) and the
    // axis r that B spans and A does not (points to a vertex).
    auto for_neighbours = [&](unsigned A, unsigned B, const int* q, auto&& fn) {
        const int p = std::countr_zero(A & ~B), r = std::countr_zero(B & ~A);
        const auto& lp = ax[static_cast<std::size_t>(p)].Ixc[static_cast<std::size_t>(q[p])];
        const auto& lr = ax[static_cast<std::size_t>(r)].Icx[static_cast<std::size_t>(q[r])];
        for (const auto& [v, wv] : lp)
            for (const auto& [pt, wp] : lr) {
                int j[3] = {q[0], q[1], q[2]};
                j[p] = v;
                j[r] = pt;
                fn(j, wv * wp);
            }
    };

    // Pass 1: the points at which the owned rows read the metric.
    std::unordered_map<std::uint64_t, int> point_id;
    std::vector<unsigned> pstrata;
    std::vector<int> pq;
    auto add_point = [&](unsigned A, const int* q) {
        std::uint64_t key = A;
        for (int a = n - 1; a >= 0; --a)
            key = key * static_cast<std::uint64_t>(count(A, a)) + static_cast<std::uint64_t>(q[a]);
        key = key * 8u + A;
        const auto [it, fresh] = point_id.try_emplace(key, static_cast<int>(pstrata.size()));
        if (fresh) {
            pstrata.push_back(A);
            for (int a = 0; a < 3; ++a) pq.push_back(q[a]);
        }
        return it->second;
    };
    for (const unsigned A : masks)
        for_box(E.box(A), [&](const int* q) {
            add_point(A, q);
            if (!cross || !need_metric) return;
            for (const unsigned B : masks)
                if (B != A) for_neighbours(A, B, q, [&](const int* j, Real) { add_point(B, j); });
        });

    // kappa at the points: sqrt(g) times the k-th compound of g^{-1}, with the material inside.
    PointMetric& metric = I.metric;
    metric.geometry = &geometry;
    metric.material = material;
    metric.proxy = proxy;
    metric.stencil = stencil;
    metric.k = k;
    metric.n = n;
    metric.ax = ax;
    metric.masks = masks;
    metric.dual = dual;
    metric.cross = cross;
    std::vector<Real> kappa, sdiag;
    if (need_metric) metric.at(pstrata, pq, kappa, sdiag);

    // The quadrature weight H of a point, and its element index along each axis.
    auto norm_weight = [&](unsigned A, const int* q) {
        Real w = 1;
        for (int a = 0; a < n; ++a) {
            const Axis& g = ax[static_cast<std::size_t>(a)];
            const auto qa = static_cast<std::size_t>(q[a]);
            w *= (((A >> a) & 1u) ? g.hc[qa] : g.hn[qa]) * g.h;
        }
        return w;
    };
    auto walls = [&](unsigned A, const int* q) {
        unsigned w = 0;
        for (int a = 0; a < n; ++a)
            if (((A >> a) & 1u) && ax[static_cast<std::size_t>(a)].wall(q[a])) w |= 1u << a;
        return w;
    };
    auto element = [&](unsigned A, const int* q, int* e) {
        for (int a = 0; a < 3; ++a)
            e[a] = a < n && ((A >> a) & 1u) ? ax[static_cast<std::size_t>(a)].point_cell(q[a]) : (a < n ? q[a] : 0);
    };

    // Pass 2: G (cochains to point values) and T (the point stencil), owned rows.
    const stag::detail::GlobalIndex gx(xdm);
    const PetscInt nE = E.local_size();
    PetscInt nx = 0;
    {
        Vec v;
        DECLIB_PETSC(DMGetGlobalVector(xdm, &v));
        DECLIB_PETSC(VecGetLocalSize(v, &nx));
        DECLIB_PETSC(DMRestoreGlobalVector(xdm, &v));
    }
    // |G| and |T| for the diagonal-dominance bound of the positivity check.
    const bool check = need_mass && cross && averaged;
    Mat absG = nullptr, absT = nullptr;
    {
        std::vector<PetscInt> gr, gc, tr, tc, wr, wc;
        std::vector<PetscScalar> gv, tv, wv;
        for (const unsigned A : masks) {
            const int ia = comp_of[A];
            const Real sA = stag::complement_sign(A, n);
            for_box(E.box(A), [&](const int* q) {
                // Primal side: the tensor product of the rows of S along the
                // axes of A (columns: cells). Dual side: of the rows of S~
                // along the other axes (columns: points), on the points off
                // the walls along A, with the sign of the stratum.
                std::vector<std::pair<std::array<int, 3>, Real>> cols{{{q[0], q[1], q[2]}, dual ? sA : Real(1)}};
                const bool on_wall = walls(A, q) != 0;
                for (int a = 0; a < n; ++a) {
                    if (((A >> a) & 1u) == (dual ? 1u : 0u)) continue;
                    const Axis& g = ax[static_cast<std::size_t>(a)];
                    const Rows& R = dual ? g.St : g.S;
                    std::vector<std::pair<std::array<int, 3>, Real>> next;
                    for (const auto& [e, w] : cols)
                        for (const auto& [i, s] : R[static_cast<std::size_t>(q[a])]) {
                            auto f = e;
                            f[static_cast<std::size_t>(a)] = i;
                            next.emplace_back(f, w * s / g.h);
                        }
                    cols = std::move(next);
                }
                if (dual) {
                    // Off the walls: columns are the dual cochain values of
                    // the points; on them: the wall points themselves (Gw).
                    for (int c = 0; c < ncomp; ++c) {
                        const PetscInt row = E(A, q, c);
                        for (const auto& [f, w] : cols) {
                            if (on_wall) {
                                wr.push_back(row);
                                wc.push_back(E(A, f.data(), c));
                                wv.push_back(w);
                            } else {
                                int e[3];
                                element(A, f.data(), e);
                                gr.push_back(row);
                                gc.push_back(gx(A, e[0], e[1], e[2], c));
                                gv.push_back(w);
                            }
                        }
                    }
                } else {
                    for (int c = 0; c < ncomp; ++c) {
                        const PetscInt row = E(A, q, c);
                        for (const auto& [e, w] : cols) {
                            gr.push_back(row);
                            gc.push_back(gx(A, e[0], e[1], e[2], c));
                            gv.push_back(w);
                        }
                    }
                }
                if (!need_metric) return;
                const auto p = static_cast<std::size_t>(add_point(A, q));
                const Real* kp = &kappa[p * um * um];
                for (int c = 0; c < ncomp; ++c) {
                    const PetscInt row = E(A, q, c);
                    // The own-point term: kappa_AA (Averaged, or a single
                    // component), s_A / m (Split); Collocated has none.
                    Real d = 0;
                    if (averaged || !cross)
                        d = kp[ia * m + ia];
                    else if (stencil == MetricStencil::Split)
                        d = sdiag[p * um + static_cast<std::size_t>(ia)] / static_cast<Real>(m);
                    if (d != 0) {
                        tr.push_back(row);
                        tc.push_back(row);
                        tv.push_back(d);
                    }
                }
                if (!cross) return;
                if (!averaged) {
                    // Row (A, q) of (1/m) sum_C E_C^T kappa(x_C) E_C in the
                    // H-adjoint: E_C^T brings point values of C back to the
                    // points of A (H_A(q) w^{CA}_{jq} = H_C(j) w^{AC}_{qj}).
                    const Real inv_m = Real(1) / static_cast<Real>(m);
                    auto collocate = [&](unsigned C, const int* j, Real w1) {
                        const auto pc = static_cast<std::size_t>(add_point(C, j));
                        const Real* kc = &kappa[pc * um * um];
                        for (const unsigned B : masks) {
                            const int ib = comp_of[B];
                            const Real kab = kc[ia * m + ib] * inv_m;
                            auto put = [&](const int* l, Real w2) {
                                const Real v = w1 * w2 * kab;
                                if (v == 0) return;
                                for (int c = 0; c < ncomp; ++c) {
                                    tr.push_back(E(A, q, c));
                                    tc.push_back(E(B, l, c));
                                    tv.push_back(v);
                                }
                            };
                            if (B == C)
                                put(j, 1);
                            else
                                for_neighbours(C, B, j, put);
                        }
                    };
                    for (const unsigned C : masks) {
                        if (C == A)
                            collocate(C, q, 1);
                        else
                            for_neighbours(A, C, q, [&](const int* j, Real w) { collocate(C, j, w); });
                    }
                    return;
                }
                for (const unsigned B : masks) {
                    if (B == A) continue;
                    const int ib = comp_of[B];
                    for_neighbours(A, B, q, [&](const int* j, Real w) {
                        const auto pb = static_cast<std::size_t>(add_point(B, j));
                        const Real v = w * Real(0.5) *
                                       (kp[ia * m + ib] + kappa[pb * um * um + static_cast<std::size_t>(ia * m + ib)]);
                        for (int c = 0; c < ncomp; ++c) {
                            tr.push_back(E(A, q, c));
                            tc.push_back(E(B, j, c));
                            tv.push_back(v);
                        }
                    });
                }
            });
        }
        if (check) {
            // MatSetPreallocationCOO may modify the index arrays: use copies.
            std::vector<PetscInt> gr2 = gr, gc2 = gc, tr2 = tr, tc2 = tc;
            std::vector<PetscScalar> ga(gv.size()), ta(tv.size());
            for (std::size_t i = 0; i < gv.size(); ++i) ga[i] = std::abs(gv[i]);
            for (std::size_t i = 0; i < tv.size(); ++i) ta[i] = std::abs(tv[i]);
            absG = coo_matrix(comm, nE, nx, gr2, gc2, ga, MATAIJ);
            absT = coo_matrix(comm, nE, nE, tr2, tc2, ta, MATAIJ);
        }
        I.G = coo_matrix(comm, nE, nx, gr, gc, gv, MATAIJ);
        I.T = coo_matrix(comm, nE, nE, tr, tc, tv, MATAIJ);
        if (dual) {
            I.Gw = coo_matrix(comm, nE, nE, wr, wc, wv, MATAIJ);
            for (int a = 0; a < n; ++a) dual_reads_ = dual_reads_ || (cross && !ax[static_cast<std::size_t>(a)].periodic);
        }
        PetscInt r0 = 0;
        DECLIB_PETSC(MatGetOwnershipRange(I.G, &r0, nullptr));
        if (r0 != E.rstart()) throw Error("HodgeStar: the collocation points are not numbered in rank order");
    }

    // The mass matrix M = G^T (H T) G, kept factored: H T and G, with the
    // diagonal of M for Jacobi. It is assembled (MatPtAP) only for the
    // positivity check of Averaged with cross terms and on request (mass()).
    if (need_mass) {
        Vec Hv;
        DECLIB_PETSC(MatCreateVecs(I.G, nullptr, &Hv));
        {
            PetscScalar* h;
            DECLIB_PETSC(VecGetArray(Hv, &h));
            for (const unsigned A : masks)
                for_box(E.box(A), [&](const int* q) {
                    for (int c = 0; c < ncomp; ++c) h[E(A, q, c) - E.rstart()] = norm_weight(A, q);
                });
            DECLIB_PETSC(VecRestoreArray(Hv, &h));
        }
        DECLIB_PETSC(MatDuplicate(I.T, MAT_COPY_VALUES, &I.HT));
        DECLIB_PETSC(MatDiagonalScale(I.HT, Hv, nullptr));
        DECLIB_PETSC(MatCreateVecs(I.G, &I.diag, nullptr));
        // diag(M)_i = sum_p G_pi (H T G)_pi: column sums of the entrywise
        // product, accumulated across ranks.
        {
            Mat W;
            DECLIB_PETSC(MatMatMult(I.HT, I.G, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &W));
            column_sums_of_product(I.G, W, I.diag);
            MatDestroy(&W);
        }
        if (check) {
            DECLIB_PETSC(MatDiagonalScale(absT, Hv, nullptr));
            const Positivity pos = check_positivity_factored(I.G, I.HT, absG, absT, I.diag);
            MatDestroy(&absG);
            MatDestroy(&absT);
            if (pos.estimated && !(pos.lambda_min > positivity_floor))
                throw TypeError("HodgeStar: the collocation star of " + std::to_string(k) +
                                "-forms with MetricStencil::Averaged is not positive definite on this grid (scaled "
                                "off-diagonal row sum at most " +
                                std::to_string(pos.row_sum) + ", estimated smallest scaled eigenvalue " +
                                std::to_string(pos.lambda_min) +
                                "): the grid is too skewed; use MetricStencil::Collocated or MetricStencil::Split, "
                                "which are positive definite on every valid map");
        }
        VecDestroy(&Hv);
        DECLIB_PETSC(MatCreateVecs(I.G, &I.signs, nullptr));
        // The Mass star from the primal side is s M; from the dual side
        // (-1)^{k(n-k)} s M~, the sign of the dual source cells.
        if (dual)
            galerkin_row_signs(I.ydm, Complex::Dual, n - I.k, I.ncomp, I.signs);
        else
            galerkin_row_signs(I.ydm, Complex::Primal, I.k, I.ncomp, I.signs);
        DECLIB_PETSC(MatCreateVecs(I.G, nullptr, &I.wg));
        DECLIB_PETSC(VecDuplicate(I.wg, &I.wt));
    }

    const stag::detail::GlobalIndex gy(ydm);
    const auto yl = stag::detail::local_layout(ydm);
    const auto ys = stag::detail::slots_of(ydm, n);
    PetscInt y0 = 0;
    {
        Vec v;
        DECLIB_PETSC(DMGetGlobalVector(ydm, &v));
        DECLIB_PETSC(VecGetOwnershipRange(v, &y0, nullptr));
        DECLIB_PETSC(DMRestoreGlobalVector(ydm, &v));
    }

    if (dual) {
        // The wall points along A carry the natural data of the dual form
        // (layout of xdm); Gw holds the sign of the stratum, as G~.
        const auto dl = stag::detail::local_layout(xdm);
        const auto dsl = stag::detail::slots_of(xdm, n);
        for (const unsigned A : masks) {
            const Scalar sign = 1;
            const int si = stag::detail::stratum_index(A, n);
            for_box(E.box(A), [&](const int* q) {
                if (walls(A, q) == 0) return;
                int e[3];
                element(A, q, e);
                for (int c = 0; c < ncomp; ++c) {
                    I.face_e.push_back(E(A, q, c) - E.rstart());
                    I.face_y.push_back(dl.index(e[0], e[1], e[2], dsl.s[si][c]));
                    I.face_s.push_back(sign);
                }
            });
        }
        // The data part of the mass matrix, L = G~^T (H T~) Gw J: its
        // transpose has the wall points as rows, emitted by their owners
        // (whose ghosted local vectors hold the natural data).
        if (need_mass) {
            Mat HTG, Lt;
            DECLIB_PETSC(MatMatMult(I.HT, I.G, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &HTG));
            DECLIB_PETSC(MatTransposeMatMult(I.Gw, HTG, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &Lt));
            MatDestroy(&HTG);
            for (std::size_t t = 0; t < I.face_e.size(); ++t) {
                const PetscInt row = E.rstart() + I.face_e[t];
                PetscInt nc = 0;
                const PetscInt* cols = nullptr;
                const PetscScalar* v = nullptr;
                DECLIB_PETSC(MatGetRow(Lt, row, &nc, &cols, &v));
                for (PetscInt j = 0; j < nc; ++j) {
                    if (v[j] == PetscScalar(0)) continue;
                    lift_.rows.push_back(cols[j]);
                    lift_.cols.push_back(I.face_y[t]);
                    lift_.vals.push_back(v[j] * I.face_s[t]);
                }
                DECLIB_PETSC(MatRestoreRow(Lt, row, &nc, &cols, &v));
            }
            MatDestroy(&Lt);
            int any = lift_.vals.empty() ? 0 : 1;
            DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, comm));
            lift_.any = any != 0;
        }
        if (parts & Forward) {
            I.dual_forward = true;
            // S_int along each axis of A, on the points of stratum A off the
            // walls along A (the cell centres: point j holds edge j - 1 on a
            // bounded axis).
            const Scalar sigma = (k * (n - k)) % 2 ? -1 : 1;
            for (const unsigned A : masks) {
                Impl::Stratum st;
                st.A = A;
                std::vector<PetscInt> idx;
                for_box(E.box(A), [&](const int* q) {
                    if (walls(A, q) != 0) return;
                    for (int c = 0; c < ncomp; ++c) idx.push_back(E(A, q, c));
                });
                DECLIB_PETSC(ISCreateGeneral(comm, static_cast<PetscInt>(idx.size()), idx.data(), PETSC_COPY_VALUES,
                                             &st.is));
                for (int a = 0; a < n; ++a) {
                    if (!((A >> a) & 1u)) continue;
                    const Axis& g = ax[static_cast<std::size_t>(a)];
                    std::vector<PetscInt> sr, sc;
                    std::vector<PetscScalar> sv;
                    for_box(E.box(A), [&](const int* q) {
                        if (walls(A, q) != 0) return;
                        for (const auto& [i, w] : g.S[static_cast<std::size_t>(q[a])]) {
                            int j[3] = {q[0], q[1], q[2]};
                            j[a] = g.periodic ? i : i + 1;
                            for (int c = 0; c < ncomp; ++c) {
                                sr.push_back(E(A, q, c));
                                sc.push_back(E(A, j, c));
                                sv.push_back(w);
                            }
                        }
                    });
                    Mat Sa = coo_matrix(comm, nE, nE, sr, sc, sv, MATAIJ);
                    Impl::Solve sol;
                    sol.axis = a;
                    sol.lo = g.ilo;
                    sol.hi = g.ihi;
                    sol.terms = g.iterms;
                    DECLIB_PETSC(MatCreateSubMatrix(Sa, st.is, st.is, MAT_INITIAL_MATRIX, &sol.S));
                    MatDestroy(&Sa);
                    st.solves.push_back(sol);
                }
                I.strata.push_back(st);
                // Where the points off the walls go in x (layout of ydm).
                for_box(E.box(A), [&](const int* q) {
                    if (walls(A, q) != 0) return;
                    int e[3];
                    element(A, q, e);
                    for (int c = 0; c < ncomp; ++c) {
                        I.int_e.push_back(E(A, q, c) - E.rstart());
                        I.int_y.push_back(gy(A, e[0], e[1], e[2], c) - y0);
                        I.int_s.push_back(sigma);
                    }
                });
            }
        }
    } else if (parts & Forward) {
        I.forward = true; // R = T G, applied factored
        // S~ along each axis, on the points of the strata that do not span it.
        for (int b = 0; b < n; ++b) {
            const Axis& g = ax[static_cast<std::size_t>(b)];
            std::vector<PetscInt> sr, sc;
            std::vector<PetscScalar> sv;
            for (const unsigned A : masks) {
                if ((A >> b) & 1u) continue;
                for_box(E.box(A), [&](const int* q) {
                    for (const auto& [v, w] : g.St[static_cast<std::size_t>(q[b])]) {
                        int j[3] = {q[0], q[1], q[2]};
                        j[b] = v;
                        for (int c = 0; c < ncomp; ++c) {
                            sr.push_back(E(A, q, c));
                            sc.push_back(E(A, j, c));
                            sv.push_back(w);
                        }
                    }
                });
            }
            Mat Sb = coo_matrix(comm, nE, nE, sr, sc, sv, MATAIJ);
            for (const unsigned A : masks) {
                if ((A >> b) & 1u) continue;
                auto it = std::find_if(I.strata.begin(), I.strata.end(),
                                       [&](const Impl::Stratum& s) { return s.A == A; });
                if (it == I.strata.end()) {
                    Impl::Stratum s;
                    s.A = A;
                    DECLIB_PETSC(ISCreateStride(comm, E.stratum_size(A), E.rstart() + E.stratum_begin(A), 1, &s.is));
                    I.strata.push_back(s);
                    it = I.strata.end() - 1;
                }
                Impl::Solve sol;
                sol.axis = b;
                sol.lo = g.lo;
                sol.hi = g.hi;
                sol.terms = g.terms;
                DECLIB_PETSC(MatCreateSubMatrix(Sb, it->is, it->is, MAT_INITIAL_MATRIX, &sol.S));
                it->solves.push_back(sol);
            }
            MatDestroy(&Sb);
        }
        // Where the owned points go in y.
        for (const unsigned A : masks) {
            const Scalar sign = stag::complement_sign(A, n);
            const int si = stag::detail::stratum_index(A, n);
            for_box(E.box(A), [&](const int* q) {
                const unsigned w = walls(A, q);
                int e[3];
                element(A, q, e);
                for (int c = 0; c < ncomp; ++c) {
                    const PetscInt le = E(A, q, c) - E.rstart();
                    if (w == 0) {
                        I.int_e.push_back(le);
                        I.int_y.push_back(gy(A, e[0], e[1], e[2], c) - y0);
                        I.int_s.push_back(sign);
                    } else {
                        I.face_e.push_back(le);
                        I.face_y.push_back(yl.index(e[0], e[1], e[2], ys.s[si][c]));
                        I.face_s.push_back(sign);
                    }
                }
            });
        }
    }

    if (parts & Pairing) {
        // HS = H prod_{b not in A} S~_b / h_b.
        std::vector<PetscInt> hr, hcol;
        std::vector<PetscScalar> hv;
        for (const unsigned A : masks)
            for_box(E.box(A), [&](const int* q) {
                std::vector<std::pair<std::array<int, 3>, Real>> cols{{{q[0], q[1], q[2]}, norm_weight(A, q)}};
                for (int b = 0; b < n; ++b) {
                    if ((A >> b) & 1u) continue;
                    const Axis& g = ax[static_cast<std::size_t>(b)];
                    std::vector<std::pair<std::array<int, 3>, Real>> next;
                    for (const auto& [e, w] : cols)
                        for (const auto& [v, s] : g.St[static_cast<std::size_t>(q[b])]) {
                            auto f = e;
                            f[static_cast<std::size_t>(b)] = v;
                            next.emplace_back(f, w * s / g.h);
                        }
                    cols = std::move(next);
                }
                for (int c = 0; c < ncomp; ++c) {
                    const PetscInt row = E(A, q, c);
                    for (const auto& [e, v] : cols) {
                        hr.push_back(row);
                        hcol.push_back(E(A, e.data(), c));
                        hv.push_back(v);
                    }
                }
            });
        Mat HS = coo_matrix(comm, nE, nE, hr, hcol, hv, MATAIJ);
        Mat Pf;
        DECLIB_PETSC(MatTransposeMatMult(HS, I.G, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &Pf));
        MatDestroy(&HS);
        // P = (G^T HS)^T: its interior rows pair with the dual cochain
        // values, its wall rows (faces, edges and corners of the box) with
        // the natural data.
        std::vector<PetscInt> pr, pc;
        std::vector<PetscScalar> pv;
        for (const unsigned A : masks) {
            const int si = stag::detail::stratum_index(A, n);
            for_box(E.box(A), [&](const int* q) {
                const unsigned w = walls(A, q);
                int e[3];
                element(A, q, e);
                for (int c = 0; c < ncomp; ++c) {
                    const PetscInt row = E(A, q, c);
                    PetscInt nc = 0;
                    const PetscInt* cols = nullptr;
                    const PetscScalar* v = nullptr;
                    DECLIB_PETSC(MatGetRow(Pf, row, &nc, &cols, &v));
                    for (PetscInt t = 0; t < nc; ++t) {
                        if (v[t] == PetscScalar(0)) continue;
                        if (w == 0) {
                            pr.push_back(gy(A, e[0], e[1], e[2], c));
                            pc.push_back(cols[t]);
                            pv.push_back(v[t]);
                        } else {
                            boundary_.rows.push_back(cols[t]);
                            boundary_.cols.push_back(yl.index(e[0], e[1], e[2], ys.s[si][c]));
                            boundary_.vals.push_back(v[t]);
                        }
                    }
                    DECLIB_PETSC(MatRestoreRow(Pf, row, &nc, &cols, &v));
                }
            });
        }
        MatDestroy(&Pf);
        pairing_ = assemble_coo_global(ydm, xdm, pr, pc, pv, MATAIJ);
        int any = boundary_.vals.empty() ? 0 : 1;
        DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, comm));
        boundary_.any = any != 0;
    }
    // The factors applied by mass_apply() and forward(), as Kokkos matrices.
    auto to_kokkos = [](Mat& A) {
        if (A) DECLIB_PETSC(MatConvert(A, MATAIJKOKKOS, MAT_INPLACE_MATRIX, &A));
    };
    to_kokkos(I.G);
    to_kokkos(I.T);
    to_kokkos(I.HT);
    to_kokkos(I.Gw);
    for (auto& st : I.strata)
        for (auto& sol : st.solves) to_kokkos(sol.S);
    // Vectors of the points (left) and of the cochains (right) to match.
    auto to_kokkos_vec = [&](Vec& v, bool points) {
        if (!v) return;
        Vec w;
        DECLIB_PETSC(points ? MatCreateVecs(I.G, nullptr, &w) : MatCreateVecs(I.G, &w, nullptr));
        DECLIB_PETSC(VecCopy(v, w));
        VecDestroy(&v);
        v = w;
    };
    to_kokkos_vec(I.wg, true);
    to_kokkos_vec(I.wt, true);
    to_kokkos_vec(I.diag, false);
    to_kokkos_vec(I.signs, false);
}

CollocationOperators::~CollocationOperators()
{
    MatDestroy(&pairing_);
}

const std::array<CollocationAxis, 3>& CollocationOperators::axes() const noexcept { return impl_->ax; }

const std::vector<unsigned>& CollocationOperators::strata() const noexcept { return impl_->masks; }

int CollocationOperators::components() const noexcept { return impl_->ncomp; }

MetricStencil CollocationOperators::stencil() const noexcept { return impl_->metric.stencil; }

bool CollocationOperators::cross() const noexcept { return impl_->metric.cross; }

void CollocationOperators::point_metric(const std::vector<unsigned>& strata, const std::vector<int>& points,
                                        std::vector<Real>& kappa, std::vector<Real>& s) const
{
    impl_->metric.at(strata, points, kappa, s);
}

bool dominant_squares(Mat C, Mat P, Mat* L, Mat* V, Real& worst)
{
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(C));
    Vec d;
    DECLIB_PETSC(MatCreateVecs(C, &d, nullptr));
    DECLIB_PETSC(MatGetDiagonal(C, d));
    DECLIB_PETSC(VecSqrtAbs(d));
    Vec r;
    DECLIB_PETSC(VecDuplicate(d, &r));
    DECLIB_PETSC(VecCopy(d, r));
    DECLIB_PETSC(VecReciprocal(r));
    Mat S;
    DECLIB_PETSC(MatDuplicate(C, MAT_COPY_VALUES, &S));
    DECLIB_PETSC(MatDiagonalScale(S, r, r));
    VecDestroy(&r);
    // The squares of the scaled unknowns: (row, column, value) of L, and the
    // unknowns whose places a square takes.
    PetscInt r0 = 0, r1 = 0, nl = 0;
    DECLIB_PETSC(MatGetOwnershipRange(S, &r0, &r1));
    std::vector<PetscInt> li, lj, pi, pj;
    std::vector<PetscScalar> lv, pv;
    Real sum_max = 0;
    for (PetscInt a = r0; a < r1; ++a) {
        PetscInt nc = 0;
        const PetscInt* cols = nullptr;
        const PetscScalar* v = nullptr;
        DECLIB_PETSC(MatGetRow(S, a, &nc, &cols, &v));
        Real sum = 0;
        for (PetscInt e = 0; e < nc; ++e) {
            const PetscInt b = cols[e];
            const Real x = PetscRealPart(v[e]);
            if (b == a || x == 0) continue;
            sum += std::abs(x);
            if (b < a) continue;
            const Real w = std::sqrt(std::abs(x));
            li.insert(li.end(), {nl, nl});
            lj.insert(lj.end(), {a, b});
            lv.insert(lv.end(), {w, x > 0 ? w : -w});
            pi.insert(pi.end(), {nl, nl});
            pj.insert(pj.end(), {a, b});
            pv.insert(pv.end(), {0.5, 0.5});
            ++nl;
        }
        DECLIB_PETSC(MatRestoreRow(S, a, &nc, &cols, &v));
        sum_max = std::max(sum_max, sum);
        li.push_back(nl);
        lj.push_back(a);
        lv.push_back(std::sqrt(std::max<Real>(1 - sum, 0)));
        pi.push_back(nl);
        pj.push_back(a);
        pv.push_back(1);
        ++nl;
    }
    MatDestroy(&S);
    DECLIB_PETSC(MPI_Allreduce(&sum_max, &worst, 1, MPIU_REAL, MPI_MAX, comm));
    if (!(worst <= 1 + 1e-12)) {
        VecDestroy(&d);
        return false;
    }
    PetscInt first = 0;
    DECLIB_PETSC(MPI_Exscan(&nl, &first, 1, MPIU_INT, MPI_SUM, comm));
    for (auto& i : li) i += first;
    for (auto& i : pi) i += first;
    const PetscInt n = r1 - r0;
    *L = coo_matrix(comm, nl, n, li, lj, lv, MATAIJ);
    DECLIB_PETSC(MatDiagonalScale(*L, nullptr, d));
    VecDestroy(&d);
    Mat R = coo_matrix(comm, nl, n, pi, pj, pv, MATAIJ);
    DECLIB_PETSC(MatMatMult(R, P, MAT_INITIAL_MATRIX, PETSC_DEFAULT, V));
    MatDestroy(&R);
    return true;
}

namespace {

// Adds the row `row` of a share matrix: the mean of the vertices of the
// box [lo, hi] of vertex numbers.
void add_shares(const stag::detail::GlobalIndex& gv, PetscInt row, const int* lo, const int* hi, std::vector<PetscInt>& ri,
                std::vector<PetscInt>& ci, std::vector<PetscScalar>& v, const int* wrap_at)
{
    const int count = (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1);
    for (int k = lo[2]; k <= hi[2]; ++k)
        for (int j = lo[1]; j <= hi[1]; ++j)
            for (int i = lo[0]; i <= hi[0]; ++i) {
                int e[3] = {i, j, k};
                for (int a = 0; a < 3; ++a)
                    if (wrap_at[a] > 0) e[a] = wrapped(e[a], wrap_at[a]);
                ri.push_back(row);
                ci.push_back(gv(0u, e[0], e[1], e[2], 0));
                v.push_back(Real(1) / static_cast<Real>(count));
            }
}

PetscInt local_dofs(DM dm)
{
    Vec v;
    PetscInt n = 0;
    DECLIB_PETSC(DMGetGlobalVector(dm, &v));
    DECLIB_PETSC(VecGetLocalSize(v, &n));
    DECLIB_PETSC(DMRestoreGlobalVector(dm, &v));
    return n;
}

} // namespace

Mat vertex_shares(DM dm, DM vdm, int k)
{
    PetscInt dim = 0, N[3] = {1, 1, 1};
    DECLIB_PETSC(DMGetDimension(dm, &dim));
    DECLIB_PETSC(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
    DMBoundaryType bt[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
    const int n = static_cast<int>(dim);
    int wrap_at[3] = {0, 0, 0};
    for (int a = 0; a < n; ++a)
        if (bt[a] == DM_BOUNDARY_PERIODIC) wrap_at[a] = static_cast<int>(N[a]);
    const stag::detail::GlobalIndex gx(dm), gv(vdm);
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    for (unsigned A = 0; A < (1u << n); ++A) {
        if (std::popcount(A) != k) continue;
        const stag::detail::Box b = stag::detail::owned_cells(dm, A);
        int q[3];
        for (q[2] = b.lo[2]; q[2] < b.hi[2]; ++q[2])
            for (q[1] = b.lo[1]; q[1] < b.hi[1]; ++q[1])
                for (q[0] = b.lo[0]; q[0] < b.hi[0]; ++q[0]) {
                    int hi[3];
                    for (int a = 0; a < 3; ++a) hi[a] = q[a] + static_cast<int>((A >> a) & 1u);
                    add_shares(gv, gx(A, q[0], q[1], q[2], 0), q, hi, ri, ci, v, wrap_at);
                }
    }
    return coo_matrix(PetscObjectComm(reinterpret_cast<PetscObject>(dm)), local_dofs(dm), local_dofs(vdm), ri, ci, v, MATAIJ);
}

void CollocationOperators::squares(DM vdm, Mat* G, Mat* L, Mat* V) const
{
    const Impl& I = *impl_;
    if (!I.HT || I.dual || I.ncomp != 1)
        throw Error("CollocationOperators::squares: needs the primal mass matrix of scalar-valued forms");
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(I.xdm));
    const PointIndex& E = *I.E;
    const auto& ax = I.ax;
    const auto& masks = I.masks;
    const int n = I.n, m = static_cast<int>(masks.size());
    const auto um = static_cast<std::size_t>(m);
    int wrap_at[3] = {0, 0, 0};
    for (int a = 0; a < n; ++a)
        if (ax[static_cast<std::size_t>(a)].periodic) wrap_at[a] = ax[static_cast<std::size_t>(a)].N;
    const stag::detail::GlobalIndex gv(vdm);
    const PetscInt nv = local_dofs(vdm), np = E.local_size();
    // The points this rank owns, in the order of their numbers.
    std::vector<unsigned> pstrata;
    std::vector<int> pq;
    for (const unsigned A : masks) {
        const stag::detail::Box b = E.box(A);
        for (int k = b.lo[2]; k < b.hi[2]; ++k)
            for (int j = b.lo[1]; j < b.hi[1]; ++j)
                for (int i = b.lo[0]; i < b.hi[0]; ++i) {
                    pstrata.push_back(A);
                    pq.insert(pq.end(), {i, j, k});
                }
    }
    // A point lies at a vertex along the axes its stratum does not span and
    // on the walls, and between two vertices elsewhere.
    auto shares = [&](std::size_t p, PetscInt row, std::vector<PetscInt>& ri, std::vector<PetscInt>& ci,
                      std::vector<PetscScalar>& v) {
        int lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
        for (int a = 0; a < n; ++a) {
            const Axis& g = ax[static_cast<std::size_t>(a)];
            const int q = pq[p * 3 + static_cast<std::size_t>(a)];
            if (!((pstrata[p] >> a) & 1u)) {
                lo[a] = hi[a] = q;
            } else if (g.wall(q)) {
                lo[a] = hi[a] = q == 0 ? 0 : g.N;
            } else {
                lo[a] = g.point_cell(q);
                hi[a] = lo[a] + 1;
            }
        }
        add_shares(gv, row, lo, hi, ri, ci, v, wrap_at);
    };
    std::vector<PetscInt> li, lj, vi, vj;
    std::vector<PetscScalar> lv, vv;
    const bool blocks = I.metric.cross && I.metric.stencil != MetricStencil::Averaged;
    if (blocks) {
        // Per point C: the own-point square of Split, and the factored
        // kappa of all components brought to the point (H_C / m times).
        std::vector<Real> kappa, sdiag;
        I.metric.at(pstrata, pq, kappa, sdiag);
        PetscInt row = 0;
        const PetscInt per = m + (sdiag.empty() ? 0 : 1);
        PetscInt first = 0;
        const PetscInt nl = np * per;
        DECLIB_PETSC(MPI_Exscan(&nl, &first, 1, MPIU_INT, MPI_SUM, comm));
        for (std::size_t p = 0; p < pstrata.size(); ++p) {
            const unsigned C = pstrata[p];
            const int* q = &pq[p * 3];
            Real h = Real(1) / static_cast<Real>(m);
            for (int a = 0; a < n; ++a) {
                const Axis& g = ax[static_cast<std::size_t>(a)];
                const auto qa = static_cast<std::size_t>(q[a]);
                h *= (((C >> a) & 1u) ? g.hc[qa] : g.hn[qa]) * g.h;
            }
            const auto ic = static_cast<std::size_t>(std::find(masks.begin(), masks.end(), C) - masks.begin());
            if (!sdiag.empty()) {
                li.push_back(first + row);
                lj.push_back(E(C, q, 0));
                lv.push_back(std::sqrt(h * sdiag[p * um + ic]));
                shares(p, first + row, vi, vj, vv);
                ++row;
            }
            // kappa = R^T R by the Cholesky factor of a semidefinite matrix.
            const Real* K = &kappa[p * um * um];
            Real R[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, scale = 0;
            for (int a = 0; a < m; ++a) scale = std::max(scale, K[a * m + a]);
            for (int a = 0; a < m; ++a) {
                Real d = K[a * m + a];
                for (int c = 0; c < a; ++c) d -= R[c * m + a] * R[c * m + a];
                if (d <= 1e-13 * scale) continue; // a null direction
                R[a * m + a] = std::sqrt(d);
                for (int b = a + 1; b < m; ++b) {
                    Real x = K[a * m + b];
                    for (int c = 0; c < a; ++c) x -= R[c * m + a] * R[c * m + b];
                    R[a * m + b] = x / R[a * m + a];
                }
            }
            for (int s = 0; s < m; ++s, ++row) {
                shares(p, first + row, vi, vj, vv);
                for (int b = s; b < m; ++b) {
                    const Real w = std::sqrt(h) * R[s * m + b];
                    if (w == 0) continue;
                    const unsigned B = masks[static_cast<std::size_t>(b)];
                    if (B == C) {
                        li.push_back(first + row);
                        lj.push_back(E(C, q, 0));
                        lv.push_back(w);
                        continue;
                    }
                    const int ap = std::countr_zero(C & ~B), ar = std::countr_zero(B & ~C);
                    for (const auto& [v, wv] : ax[static_cast<std::size_t>(ap)].Ixc[static_cast<std::size_t>(q[ap])])
                        for (const auto& [t, wt] : ax[static_cast<std::size_t>(ar)].Icx[static_cast<std::size_t>(q[ar])]) {
                            int j[3] = {q[0], q[1], q[2]};
                            j[ap] = v;
                            j[ar] = t;
                            li.push_back(first + row);
                            lj.push_back(E(B, j, 0));
                            lv.push_back(w * wv * wt);
                        }
                }
            }
        }
        *L = coo_matrix(comm, nl, np, li, lj, lv, MATAIJ);
        *V = coo_matrix(comm, nl, nv, vi, vj, vv, MATAIJ);
    } else {
        for (std::size_t p = 0; p < pstrata.size(); ++p) shares(p, E.rstart() + static_cast<PetscInt>(p), vi, vj, vv);
        Mat P = coo_matrix(comm, np, nv, vi, vj, vv, MATAIJ), HT;
        DECLIB_PETSC(MatConvert(I.HT, MATAIJ, MAT_INITIAL_MATRIX, &HT));
        Real worst = 0;
        const bool ok = dominant_squares(HT, P, L, V, worst);
        MatDestroy(&HT);
        MatDestroy(&P);
        if (!ok)
            throw TypeError("WeightedMass: the averaged metric stencil of the collocation star is not diagonally dominant on "
                            "this grid (scaled off-diagonal row sum " +
                            std::to_string(worst) + "), so it is no sum of squares with one weight each; use "
                                                    "MetricStencil::Split or MetricStencil::Collocated");
    }
    DECLIB_PETSC(MatConvert(I.G, MATAIJ, MAT_INITIAL_MATRIX, G));
}

Mat CollocationOperators::mass(MatType type, bool row_signs) const
{
    const Impl& I = *impl_;
    if (!I.HT) throw Error("CollocationOperators: the mass matrix was not built");
    Mat M;
    DECLIB_PETSC(MatPtAP(I.HT, I.G, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &M));
    if (row_signs) DECLIB_PETSC(MatDiagonalScale(M, I.signs, nullptr));
    Mat out = reemit(M, I.ydm, I.xdm, type);
    MatDestroy(&M);
    return out;
}

void CollocationOperators::mass_apply(Vec x, Vec y, bool row_signs, bool transpose) const
{
    const Impl& I = *impl_;
    if (!I.HT) throw Error("CollocationOperators: the mass matrix was not built");
    // M is symmetric: (s M)^T y = M (s y).
    if (row_signs && transpose) {
        DECLIB_PETSC(VecPointwiseMult(y, I.signs, x));
        DECLIB_PETSC(MatMult(I.G, y, I.wg));
    } else {
        DECLIB_PETSC(MatMult(I.G, x, I.wg));
    }
    DECLIB_PETSC(MatMult(I.HT, I.wg, I.wt));
    DECLIB_PETSC(MatMultTranspose(I.G, I.wt, y));
    if (row_signs && !transpose) DECLIB_PETSC(VecPointwiseMult(y, I.signs, y));
}

void CollocationOperators::mass_diagonal(Vec d, bool row_signs) const
{
    const Impl& I = *impl_;
    if (!I.HT) throw Error("CollocationOperators: the mass matrix was not built");
    if (row_signs)
        DECLIB_PETSC(VecPointwiseMult(d, I.signs, I.diag));
    else
        DECLIB_PETSC(VecCopy(I.diag, d));
}

void CollocationOperators::row_signs(Vec d) const
{
    const Impl& I = *impl_;
    if (!I.signs) throw Error("CollocationOperators: the mass matrix was not built");
    DECLIB_PETSC(VecCopy(I.signs, d));
}

void CollocationOperators::forward(Vec x, Vec y, Vec ylocal) const
{
    const Impl& I = *impl_;
    if (!I.forward) throw Error("CollocationOperators: the forward star was not built");
    Vec e, g;
    DECLIB_PETSC(MatCreateVecs(I.G, nullptr, &e));
    DECLIB_PETSC(VecDuplicate(e, &g));
    DECLIB_PETSC(MatMult(I.G, x, g));
    DECLIB_PETSC(MatMult(I.T, g, e));
    VecDestroy(&g);
    for (const auto& s : I.strata) {
        Vec v;
        DECLIB_PETSC(VecGetSubVector(e, s.is, &v));
        for (const auto& sol : s.solves) {
            const Axis& g = I.ax[static_cast<std::size_t>(sol.axis)];
            chebyshev(sol.S, v, sol.lo, sol.hi, sol.terms, false);
            DECLIB_PETSC(VecScale(v, g.h));
        }
        DECLIB_PETSC(VecRestoreSubVector(e, s.is, &v));
    }
    const PetscScalar* ea;
    PetscScalar* ya;
    DECLIB_PETSC(VecGetArrayRead(e, &ea));
    DECLIB_PETSC(VecGetArray(y, &ya));
    for (std::size_t t = 0; t < I.int_e.size(); ++t) ya[I.int_y[t]] = I.int_s[t] * ea[I.int_e[t]];
    DECLIB_PETSC(VecRestoreArray(y, &ya));
    if (ylocal) {
        PetscScalar* la;
        DECLIB_PETSC(VecGetArray(ylocal, &la));
        for (std::size_t t = 0; t < I.face_e.size(); ++t) la[I.face_y[t]] = I.face_s[t] * ea[I.face_e[t]];
        DECLIB_PETSC(VecRestoreArray(ylocal, &la));
    }
    DECLIB_PETSC(VecRestoreArrayRead(e, &ea));
    VecDestroy(&e);
}

void CollocationOperators::forward_transpose(Vec y, Vec ylocal, Vec x) const
{
    const Impl& I = *impl_;
    if (!I.forward) throw Error("CollocationOperators: the forward star was not built");
    Vec e;
    DECLIB_PETSC(MatCreateVecs(I.G, nullptr, &e));
    DECLIB_PETSC(VecSet(e, 0));
    {
        PetscScalar* ea;
        const PetscScalar* ya;
        DECLIB_PETSC(VecGetArray(e, &ea));
        DECLIB_PETSC(VecGetArrayRead(y, &ya));
        for (std::size_t t = 0; t < I.int_e.size(); ++t) ea[I.int_e[t]] = I.int_s[t] * ya[I.int_y[t]];
        DECLIB_PETSC(VecRestoreArrayRead(y, &ya));
        if (ylocal) {
            const PetscScalar* la;
            DECLIB_PETSC(VecGetArrayRead(ylocal, &la));
            for (std::size_t t = 0; t < I.face_e.size(); ++t) ea[I.face_e[t]] += I.face_s[t] * la[I.face_y[t]];
            DECLIB_PETSC(VecRestoreArrayRead(ylocal, &la));
        }
        DECLIB_PETSC(VecRestoreArray(e, &ea));
    }
    for (const auto& s : I.strata) {
        Vec v;
        DECLIB_PETSC(VecGetSubVector(e, s.is, &v));
        for (const auto& sol : s.solves) {
            const Axis& g = I.ax[static_cast<std::size_t>(sol.axis)];
            chebyshev(sol.S, v, sol.lo, sol.hi, sol.terms, true);
            DECLIB_PETSC(VecScale(v, g.h));
        }
        DECLIB_PETSC(VecRestoreSubVector(e, s.is, &v));
    }
    {
        Vec g;
        DECLIB_PETSC(VecDuplicate(e, &g));
        DECLIB_PETSC(MatMultTranspose(I.T, e, g));
        DECLIB_PETSC(MatMultTranspose(I.G, g, x));
        VecDestroy(&g);
    }
    VecDestroy(&e);
}

void CollocationOperators::dual_forward(Vec y, Vec ylocal, Vec x) const
{
    const Impl& I = *impl_;
    if (!I.dual_forward) throw Error("CollocationOperators: the dual-side star was not built");
    Vec g, e;
    DECLIB_PETSC(MatCreateVecs(I.G, nullptr, &g));
    DECLIB_PETSC(VecDuplicate(g, &e));
    DECLIB_PETSC(MatMult(I.G, y, g));
    if (ylocal) {
        // The natural data at the wall points, then S~ along the other axes.
        DECLIB_PETSC(VecSet(e, 0));
        PetscScalar* ea;
        const PetscScalar* la;
        DECLIB_PETSC(VecGetArray(e, &ea));
        DECLIB_PETSC(VecGetArrayRead(ylocal, &la));
        for (std::size_t t = 0; t < I.face_e.size(); ++t) ea[I.face_e[t]] = I.face_s[t] * la[I.face_y[t]];
        DECLIB_PETSC(VecRestoreArrayRead(ylocal, &la));
        DECLIB_PETSC(VecRestoreArray(e, &ea));
        DECLIB_PETSC(MatMultAdd(I.Gw, e, g, g));
    }
    DECLIB_PETSC(MatMult(I.T, g, e));
    VecDestroy(&g);
    for (const auto& s : I.strata) {
        Vec v;
        DECLIB_PETSC(VecGetSubVector(e, s.is, &v));
        for (const auto& sol : s.solves) {
            chebyshev(sol.S, v, sol.lo, sol.hi, sol.terms, false);
            DECLIB_PETSC(VecScale(v, I.ax[static_cast<std::size_t>(sol.axis)].h));
        }
        DECLIB_PETSC(VecRestoreSubVector(e, s.is, &v));
    }
    const PetscScalar* ea;
    PetscScalar* xa;
    DECLIB_PETSC(VecGetArrayRead(e, &ea));
    DECLIB_PETSC(VecGetArray(x, &xa));
    for (std::size_t t = 0; t < I.int_e.size(); ++t) xa[I.int_y[t]] = I.int_s[t] * ea[I.int_e[t]];
    DECLIB_PETSC(VecRestoreArray(x, &xa));
    DECLIB_PETSC(VecRestoreArrayRead(e, &ea));
    VecDestroy(&e);
}

void CollocationOperators::dual_forward_transpose(Vec x, Vec y, Vec ylocal) const
{
    const Impl& I = *impl_;
    if (!I.dual_forward) throw Error("CollocationOperators: the dual-side star was not built");
    Vec e, g;
    DECLIB_PETSC(MatCreateVecs(I.G, nullptr, &e));
    DECLIB_PETSC(VecDuplicate(e, &g));
    DECLIB_PETSC(VecSet(e, 0));
    {
        PetscScalar* ea;
        const PetscScalar* xa;
        DECLIB_PETSC(VecGetArray(e, &ea));
        DECLIB_PETSC(VecGetArrayRead(x, &xa));
        for (std::size_t t = 0; t < I.int_e.size(); ++t) ea[I.int_e[t]] = I.int_s[t] * xa[I.int_y[t]];
        DECLIB_PETSC(VecRestoreArrayRead(x, &xa));
        DECLIB_PETSC(VecRestoreArray(e, &ea));
    }
    for (const auto& s : I.strata) {
        Vec v;
        DECLIB_PETSC(VecGetSubVector(e, s.is, &v));
        // (S_1^{-1} ... S_m^{-1})^T = S_m^{-T} ... S_1^{-T}; the factors act on different axes and commute.
        for (const auto& sol : s.solves) {
            chebyshev(sol.S, v, sol.lo, sol.hi, sol.terms, true);
            DECLIB_PETSC(VecScale(v, I.ax[static_cast<std::size_t>(sol.axis)].h));
        }
        DECLIB_PETSC(VecRestoreSubVector(e, s.is, &v));
    }
    DECLIB_PETSC(MatMultTranspose(I.T, e, g));
    DECLIB_PETSC(MatMultTranspose(I.G, g, y));
    if (ylocal) {
        DECLIB_PETSC(MatMultTranspose(I.Gw, g, e));
        const PetscScalar* ea;
        PetscScalar* la;
        DECLIB_PETSC(VecGetArrayRead(e, &ea));
        DECLIB_PETSC(VecGetArray(ylocal, &la));
        for (std::size_t t = 0; t < I.face_e.size(); ++t) la[I.face_y[t]] += I.face_s[t] * ea[I.face_e[t]];
        DECLIB_PETSC(VecRestoreArray(ylocal, &la));
        DECLIB_PETSC(VecRestoreArrayRead(e, &ea));
    }
    VecDestroy(&e);
    VecDestroy(&g);
}

Mat CollocationOperators::pairing(MatType type) const
{
    if (!pairing_) throw Error("CollocationOperators: the cross pairing was not built");
    return reemit(pairing_, impl_->ydm, impl_->xdm, type);
}

Mat CollocationOperators::pairing_transpose(MatType type) const
{
    if (!pairing_) throw Error("CollocationOperators: the cross pairing was not built");
    Mat Pt;
    DECLIB_PETSC(MatTranspose(pairing_, MAT_INITIAL_MATRIX, &Pt));
    Mat out = reemit(Pt, impl_->xdm, impl_->ydm, type);
    MatDestroy(&Pt);
    return out;
}

FaceMass collocation_face_mass(const Geometry& geometry, int nb, bool high, int kc, int order, MetricStencil stencil)
{
    const Reference ref = reference_of(geometry);
    const int n = geometry.topology().dimension();
    const int m = n - 1;
    int t[2] = {0, 0};
    for (int a = 0, j = 0; a < n; ++a)
        if (a != nb) t[j++] = a;
    std::array<Axis, 2> ax;
    for (int j = 0; j < m; ++j) ax[static_cast<std::size_t>(j)] = make_axis(ref.axes[static_cast<std::size_t>(t[j])], order);
    const AxisGrid& gn = ref.axes[static_cast<std::size_t>(nb)];
    const Real wall = gn.vertex(high ? gn.N : 0);
    const unsigned all = (1u << m) - 1u;

    // Components: the kc-subsets of the m tangential axes (bit j: axis t[j]).
    std::vector<unsigned> masks;
    int comp_of[4] = {-1, -1, -1, -1};
    for (unsigned A = 0; A <= all; ++A)
        if (std::popcount(A) == kc) {
            comp_of[A] = static_cast<int>(masks.size());
            masks.push_back(A);
        }
    const int mc = static_cast<int>(masks.size());
    const auto umc = static_cast<std::size_t>(mc);

    // Points of component A: points of S along its axes, vertices along the
    // others; cells: edges along its axes, vertices along the others.
    auto pdim = [&](unsigned A, int j) {
        const Axis& g = ax[static_cast<std::size_t>(j)];
        return ((A >> j) & 1u) ? g.np : g.nv;
    };
    auto cdim = [&](unsigned A, int j) {
        const Axis& g = ax[static_cast<std::size_t>(j)];
        return ((A >> j) & 1u) ? g.N : g.nv;
    };
    std::vector<int> poff(umc + 1, 0), coff(umc + 1, 0);
    for (int c = 0; c < mc; ++c) {
        int np = 1, nc = 1;
        for (int j = 0; j < m; ++j) {
            np *= pdim(masks[static_cast<std::size_t>(c)], j);
            nc *= cdim(masks[static_cast<std::size_t>(c)], j);
        }
        poff[static_cast<std::size_t>(c) + 1] = poff[static_cast<std::size_t>(c)] + np;
        coff[static_cast<std::size_t>(c) + 1] = coff[static_cast<std::size_t>(c)] + nc;
    }
    auto pid = [&](unsigned A, const int* q) {
        const int c = comp_of[A];
        int i = 0;
        for (int j = m - 1; j >= 0; --j) i = i * pdim(A, j) + q[j];
        return poff[static_cast<std::size_t>(c)] + i;
    };
    auto cid = [&](unsigned A, const int* e) {
        const int c = comp_of[A];
        int i = 0;
        for (int j = m - 1; j >= 0; --j) i = i * cdim(A, j) + e[j];
        return coff[static_cast<std::size_t>(c)] + i;
    };
    auto for_points = [&](unsigned A, auto&& fn) {
        int q[2] = {0, 0};
        const int n1 = m == 2 ? pdim(A, 1) : 1;
        for (q[1] = 0; q[1] < n1; ++q[1])
            for (q[0] = 0; q[0] < pdim(A, 0); ++q[0]) fn(q);
    };

    FaceMass out;
    out.cells.resize(static_cast<std::size_t>(coff[umc]));
    for (const unsigned A : masks) {
        int e[2] = {0, 0};
        const int n1 = m == 2 ? cdim(A, 1) : 1;
        for (e[1] = 0; e[1] < n1; ++e[1])
            for (e[0] = 0; e[0] < cdim(A, 0); ++e[0]) {
                FaceCell& c = out.cells[static_cast<std::size_t>(cid(A, e))];
                c.axes = 0;
                c.p[0] = c.p[1] = c.p[2] = 0;
                c.p[nb] = high ? gn.N : 0;
                for (int j = 0; j < m; ++j) {
                    if ((A >> j) & 1u) c.axes |= 1u << t[j];
                    c.p[t[j]] = e[j];
                }
            }
    }

    // kappa at every point: sqrt(det g_F) times the kc-th compound of g_F^{-1},
    // g_F the metric of the tangential axes.
    const int npts = poff[umc];
    std::vector<Real> xi(static_cast<std::size_t>(npts * n)), J(static_cast<std::size_t>(npts * n * n), 0);
    for (const unsigned A : masks)
        for_points(A, [&](const int* q) {
            Real* x = &xi[static_cast<std::size_t>(pid(A, q) * n)];
            x[nb] = wall;
            for (int j = 0; j < m; ++j) {
                const Axis& g = ax[static_cast<std::size_t>(j)];
                x[t[j]] = ((A >> j) & 1u) ? g.xp[static_cast<std::size_t>(q[j])] : g.xv[static_cast<std::size_t>(q[j])];
            }
        });
    if (ref.mapped) {
        if (npts) stag::grid_jacobian(*ref.mapped, xi, J);
    } else {
        for (int p = 0; p < npts; ++p)
            for (int a = 0; a < n; ++a) J[static_cast<std::size_t>(p * n * n + a * n + a)] = 1;
    }
    std::vector<Real> kappa(static_cast<std::size_t>(npts) * umc * umc), sdiag;
    const bool cross = mc > 1;
    const bool averaged = stencil == MetricStencil::Averaged;
    if (stencil == MetricStencil::Split && cross) sdiag.assign(static_cast<std::size_t>(npts) * umc, 0);
    for (int p = 0; p < npts; ++p) {
        const Real* Jp = &J[static_cast<std::size_t>(p * n * n)];
        Real g[4] = {0, 0, 0, 0}, gi[4] = {0, 0, 0, 0};
        for (int s = 0; s < m; ++s)
            for (int u = 0; u < m; ++u) {
                Real v = 0;
                for (int i = 0; i < n; ++i) v += Jp[i * n + t[s]] * Jp[i * n + t[u]];
                g[s * m + u] = v;
            }
        const Real det = m == 1 ? g[0] : g[0] * g[3] - g[1] * g[2];
        if (!(det > 0)) throw Error("BoundaryHodgeStar: the map is singular on a boundary face");
        if (m == 1) {
            gi[0] = 1 / g[0];
        } else {
            gi[0] = g[3] / det;
            gi[1] = -g[1] / det;
            gi[2] = -g[2] / det;
            gi[3] = g[0] / det;
        }
        Real* kp = &kappa[static_cast<std::size_t>(p) * umc * umc];
        for (int a = 0; a < mc; ++a)
            for (int b = 0; b < mc; ++b)
                kp[a * mc + b] = std::sqrt(det) * stag::detail::minor_det(gi, m, masks[static_cast<std::size_t>(a)],
                                                                          masks[static_cast<std::size_t>(b)]);
        if (!sdiag.empty()) {
            Real inv[4] = {0, 0, 0, 0};
            if (!stag::detail::inverse_jacobian(kp, mc, inv, false))
                throw Error("BoundaryHodgeStar: the surface metric is singular at a point");
            for (int a = 0; a < mc; ++a) {
                const Real sa = 1 / inv[a * mc + a];
                sdiag[static_cast<std::size_t>(p) * umc + static_cast<std::size_t>(a)] = sa;
                kp[a * mc + a] -= sa / static_cast<Real>(mc);
            }
        }
    }

    // Interpolation of component B to the points of component A (m = 2:
    // along the axis A spans, vertices to points; along the other, points to
    // vertices).
    auto for_neighbours = [&](unsigned A, unsigned B, const int* q, auto&& fn) {
        const int pa = std::countr_zero(A & ~B), ra = std::countr_zero(B & ~A);
        const auto& lp = ax[static_cast<std::size_t>(pa)].Ixc[static_cast<std::size_t>(q[pa])];
        const auto& lr = ax[static_cast<std::size_t>(ra)].Icx[static_cast<std::size_t>(q[ra])];
        for (const auto& [v, wv] : lp)
            for (const auto& [pt, wp] : lr) {
                int j[2] = {q[0], q[1]};
                j[pa] = v;
                j[ra] = pt;
                fn(j, wv * wp);
            }
    };
    // G row of a point: (cell, weight).
    auto grow = [&](unsigned A, const int* q) {
        std::vector<std::pair<int, Real>> cols;
        std::vector<std::pair<std::array<int, 2>, Real>> cur{{{q[0], q[1]}, Real(1)}};
        for (int j = 0; j < m; ++j) {
            if (!((A >> j) & 1u)) continue;
            const Axis& g = ax[static_cast<std::size_t>(j)];
            std::vector<std::pair<std::array<int, 2>, Real>> next;
            for (const auto& [e, w] : cur)
                for (const auto& [i, sv] : g.S[static_cast<std::size_t>(q[j])]) {
                    auto f = e;
                    f[static_cast<std::size_t>(j)] = i;
                    next.emplace_back(f, w * sv / g.h);
                }
            cur = std::move(next);
        }
        for (const auto& [e, w] : cur) cols.emplace_back(cid(A, e.data()), w);
        return cols;
    };
    auto hweight = [&](unsigned A, const int* q) {
        Real w = 1;
        for (int j = 0; j < m; ++j) {
            const Axis& g = ax[static_cast<std::size_t>(j)];
            const auto qj = static_cast<std::size_t>(q[j]);
            w *= (((A >> j) & 1u) ? g.hc[qj] : g.hn[qj]) * g.h;
        }
        return w;
    };

    // M = G^T H T G, row by row of T.
    std::vector<std::map<int, Real>> M(static_cast<std::size_t>(coff[umc]));
    for (const unsigned A : masks) {
        const int ia = comp_of[A];
        for_points(A, [&](const int* q) {
            const int pa = pid(A, q);
            const Real* kp = &kappa[static_cast<std::size_t>(pa) * umc * umc];
            std::map<int, Real> tg; // (T G) row of the point
            auto addp = [&](unsigned B, const int* l, Real v) {
                if (v == 0) return;
                for (const auto& [c, w] : grow(B, l)) tg[c] += v * w;
            };
            Real d = 0;
            if (averaged || !cross)
                d = kp[ia * mc + ia];
            else if (!sdiag.empty())
                d = sdiag[static_cast<std::size_t>(pa) * umc + static_cast<std::size_t>(ia)] / static_cast<Real>(mc);
            addp(A, q, d);
            if (cross && averaged) {
                for (const unsigned B : masks) {
                    if (B == A) continue;
                    const int ib = comp_of[B];
                    for_neighbours(A, B, q, [&](const int* j, Real w) {
                        const Real* kb = &kappa[static_cast<std::size_t>(pid(B, j)) * umc * umc];
                        addp(B, j, w * Real(0.5) * (kp[ia * mc + ib] + kb[ia * mc + ib]));
                    });
                }
            } else if (cross) {
                const Real inv_m = Real(1) / static_cast<Real>(mc);
                auto collocate = [&](unsigned C, const int* j, Real w1) {
                    const Real* kc_ = &kappa[static_cast<std::size_t>(pid(C, j)) * umc * umc];
                    for (const unsigned B : masks) {
                        const Real kab = kc_[ia * mc + comp_of[B]] * inv_m * w1;
                        if (B == C)
                            addp(B, j, kab);
                        else
                            for_neighbours(C, B, j, [&](const int* l, Real w2) { addp(B, l, kab * w2); });
                    }
                };
                for (const unsigned C : masks) {
                    if (C == A)
                        collocate(C, q, 1);
                    else
                        for_neighbours(A, C, q, [&](const int* j, Real w) { collocate(C, j, w); });
                }
            }
            const Real h = hweight(A, q);
            for (const auto& [r, gw] : grow(A, q))
                for (const auto& [c, v] : tg) M[static_cast<std::size_t>(r)][c] += gw * h * v;
        });
    }
    out.rows.resize(M.size());
    for (std::size_t r = 0; r < M.size(); ++r)
        for (const auto& [c, v] : M[r])
            if (v != 0) out.rows[r].emplace_back(c, v);
    return out;
}

Mat collocation_star(DM xdm, DM ydm, const Geometry& geometry, int k, int ncomp, int order, MetricStencil stencil,
                     const Material* material, GalerkinProxy proxy, MatType type, bool row_signs)
{
    const CollocationOperators ops(xdm, ydm, geometry, k, ncomp, order, stencil, material, proxy,
                                   CollocationOperators::MassOnly);
    return ops.mass(type, row_signs);
}

} // namespace declib::detail
