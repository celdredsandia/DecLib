// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/stencil.hpp"

#include <bit>


#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"

namespace declib::detail {

namespace {

constexpr int max_terms = 6;

// Device copy of one StencilRow with slots resolved.
struct RowData {
    int nterms = 0;
    int off[max_terms][3] = {};
    Scalar coef[max_terms] = {};
    int xslot[max_terms][stag::detail::max_components] = {};
    int yslot[stag::detail::max_components] = {};
    int sslot = -1;
};

RowData row_data(const StencilRow& row, int ncomp, const stag::detail::Slots& xs, const stag::detail::Slots& ys,
                 const stag::detail::Slots* ss)
{
    RowData r;
    if (row.terms.size() > static_cast<std::size_t>(max_terms)) throw Error("stencil has too many terms");
    r.nterms = static_cast<int>(row.terms.size());
    for (int t = 0; t < r.nterms; ++t) {
        for (int a = 0; a < 3; ++a) r.off[t][a] = row.terms[t].off[a];
        r.coef[t] = row.terms[t].coef;
        for (int c = 0; c < ncomp; ++c) r.xslot[t][c] = xs.s[row.terms[t].src][c];
    }
    for (int c = 0; c < ncomp; ++c) r.yslot[c] = ys.s[row.dst][c];
    if (ss) r.sslot = ss->s[row.dst][0];
    return r;
}

// Device copy of a wide row (the high-order Hodge stars): up to 125 terms,
// all reading the same source stratum, with compact offsets.
constexpr int max_wide_terms = 125;

struct WideRow {
    int nterms = 0;
    signed char off[max_wide_terms][3] = {};
    Scalar coef[max_wide_terms] = {};
    int xslot[stag::detail::max_components] = {};
    int yslot[stag::detail::max_components] = {};
    int sslot = -1;
};

WideRow wide_row(const StencilRow& row, int ncomp, const stag::detail::Slots& xs, const stag::detail::Slots& ys,
                 const stag::detail::Slots* ss)
{
    WideRow r;
    if (row.terms.size() > static_cast<std::size_t>(max_wide_terms)) throw Error("stencil has too many terms");
    r.nterms = static_cast<int>(row.terms.size());
    for (int t = 0; t < r.nterms; ++t) {
        if (row.terms[t].src != row.terms[0].src) throw Error("wide stencil rows must read one source stratum");
        for (int a = 0; a < 3; ++a) r.off[t][a] = static_cast<signed char>(row.terms[t].off[a]);
        r.coef[t] = row.terms[t].coef;
    }
    for (int c = 0; c < ncomp; ++c) {
        r.xslot[c] = xs.s[row.terms[0].src][c];
        r.yslot[c] = ys.s[row.dst][c];
    }
    if (ss) r.sslot = ss->s[row.dst][0];
    return r;
}

DM dm_of(Vec v)
{
    DM dm;
    DECLIB_PETSC(VecGetDM(v, &dm));
    return dm;
}

PetscInt global_local_size(DM dm)
{
    Vec g;
    PetscInt n;
    DECLIB_PETSC(DMGetGlobalVector(dm, &g));
    DECLIB_PETSC(VecGetLocalSize(g, &n));
    DECLIB_PETSC(DMRestoreGlobalVector(dm, &g));
    return n;
}

} // namespace

void StencilOp::apply_local(DM xdm, Vec xloc, DM ydm, Vec yloc) const
{
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    const auto xl = stag::detail::local_layout(xdm);
    const auto yl = stag::detail::local_layout(ydm);
    const auto xs = stag::detail::slots_of(xdm, dim);
    const auto ys = stag::detail::slots_of(ydm, dim);
    const bool scaled = scale_num != nullptr;
    stag::detail::LocalLayout sl;
    stag::detail::Slots ss{};
    ConstView num, den;
    if (scaled) {
        sl = stag::detail::local_layout(dm_of(scale_num));
        ss = stag::detail::slots_of(dm_of(scale_num), dim);
        DECLIB_PETSC(VecGetKokkosView(scale_num, &num));
        DECLIB_PETSC(VecGetKokkosView(scale_den, &den));
    }
    ConstView x;
    View y;
    DECLIB_PETSC(VecGetKokkosView(xloc, &x));
    DECLIB_PETSC(VecGetKokkosView(yloc, &y));
    const int nc = ncomp;
    for (const auto& row : rows) {
        const auto box = stag::detail::owned_cells(ydm, row.dst_axes);
        if (box.size() == 0) continue;
        if (row.terms.size() > static_cast<std::size_t>(max_terms)) {
            const WideRow r = wide_row(row, nc, xs, ys, scaled ? &ss : nullptr);
            Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                     {box.hi[0], box.hi[1], box.hi[2]});
            Kokkos::parallel_for(
                "declib::stencil_wide", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                    for (int c = 0; c < nc; ++c) {
                        Scalar acc = 0;
                        for (int t = 0; t < r.nterms; ++t)
                            acc +=
                                r.coef[t] * x(xl.index(i + r.off[t][0], j + r.off[t][1], k + r.off[t][2], r.xslot[c]));
                        if (scaled) acc *= num(sl.index(i, j, k, r.sslot)) / den(sl.index(i, j, k, r.sslot));
                        y(yl.index(i, j, k, r.yslot[c])) = acc;
                    }
                });
            continue;
        }
        const RowData r = row_data(row, nc, xs, ys, scaled ? &ss : nullptr);
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        Kokkos::parallel_for(
            "declib::stencil", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                for (int c = 0; c < nc; ++c) {
                    Scalar acc = 0;
                    for (int t = 0; t < r.nterms; ++t)
                        acc += r.coef[t] *
                               x(xl.index(i + r.off[t][0], j + r.off[t][1], k + r.off[t][2], r.xslot[t][c]));
                    if (scaled) acc *= num(sl.index(i, j, k, r.sslot)) / den(sl.index(i, j, k, r.sslot));
                    y(yl.index(i, j, k, r.yslot[c])) = acc;
                }
            });
    }
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosView(xloc, &x));
    DECLIB_PETSC(VecRestoreKokkosView(yloc, &y));
    if (scaled) {
        DECLIB_PETSC(VecRestoreKokkosView(scale_num, &num));
        DECLIB_PETSC(VecRestoreKokkosView(scale_den, &den));
    }
}

void StencilOp::apply_ghosted(DM xdm, Vec xloc, DM ydm, Vec yloc) const
{
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    if (scale_num) throw Error("StencilOp::apply_ghosted: scaled stencils are not supported");
    const auto xl = stag::detail::local_layout(xdm);
    const auto yl = stag::detail::local_layout(ydm);
    const auto xs = stag::detail::slots_of(xdm, dim);
    const auto ys = stag::detail::slots_of(ydm, dim);
    ConstView x;
    View y;
    DECLIB_PETSC(VecGetKokkosView(xloc, &x));
    DECLIB_PETSC(VecGetKokkosView(yloc, &y));
    const int nc = ncomp;
    for (const auto& row : rows) {
        const RowData r = row_data(row, nc, xs, ys, nullptr);
        // Ghost cells have negative indices: the default index type is unsigned.
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>, Kokkos::IndexType<int>> policy(
            {yl.g0[0], yl.g0[1], yl.g0[2]}, {yl.g0[0] + yl.gn[0], yl.g0[1] + yl.gn[1], yl.g0[2] + yl.gn[2]});
        Kokkos::parallel_for(
            "declib::stencil_ghosted", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                bool inside = true;
                for (int t = 0; t < r.nterms && inside; ++t) {
                    const int q[3] = {i + r.off[t][0], j + r.off[t][1], k + r.off[t][2]};
                    for (int a = 0; a < 3; ++a)
                        if (q[a] < xl.g0[a] || q[a] >= xl.g0[a] + xl.gn[a]) inside = false;
                }
                for (int c = 0; c < nc; ++c) {
                    Scalar acc = 0;
                    if (inside)
                        for (int t = 0; t < r.nterms; ++t)
                            acc += r.coef[t] *
                                   x(xl.index(i + r.off[t][0], j + r.off[t][1], k + r.off[t][2], r.xslot[t][c]));
                    y(yl.index(i, j, k, r.yslot[c])) = acc;
                }
            });
    }
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosView(xloc, &x));
    DECLIB_PETSC(VecRestoreKokkosView(yloc, &y));
}

void StencilOp::apply(const Form& x, Form& y) const
{
    DM xdm = x.space().dm();
    DM ydm = y.space().dm();
    Vec yloc;
    DECLIB_PETSC(DMGetLocalVector(ydm, &yloc));
    apply_local(xdm, x.local_vec(), ydm, yloc);
    DECLIB_PETSC(DMLocalToGlobal(ydm, yloc, INSERT_VALUES, y.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(ydm, &yloc));
}

Mat StencilOp::assemble(DM xdm, DM ydm, MatType type) const
{
    const auto xl = stag::detail::local_layout(xdm);
    const auto yl = stag::detail::local_layout(ydm);
    const auto xs = stag::detail::slots_of(xdm, dim);
    const auto ys = stag::detail::slots_of(ydm, dim);
    const PetscScalar* num = nullptr;
    const PetscScalar* den = nullptr;
    stag::detail::LocalLayout sl;
    stag::detail::Slots ss{};
    if (scale_num) {
        sl = stag::detail::local_layout(dm_of(scale_num));
        ss = stag::detail::slots_of(dm_of(scale_num), dim);
        DECLIB_PETSC(VecGetArrayRead(scale_num, &num));
        DECLIB_PETSC(VecGetArrayRead(scale_den, &den));
    }
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    for (const auto& row : rows) {
        const auto b = stag::detail::owned_cells(ydm, row.dst_axes);
        const int sslot = scale_num ? ss.s[row.dst][0] : -1;
        for (int k = b.lo[2]; k < b.hi[2]; ++k)
            for (int j = b.lo[1]; j < b.hi[1]; ++j)
                for (int i = b.lo[0]; i < b.hi[0]; ++i) {
                    const Scalar f = num ? num[sl.index(i, j, k, sslot)] / den[sl.index(i, j, k, sslot)] : 1;
                    for (int c = 0; c < ncomp; ++c)
                        for (const auto& t : row.terms) {
                            ri.push_back(yl.index(i, j, k, ys.s[row.dst][c]));
                            ci.push_back(xl.index(i + t.off[0], j + t.off[1], k + t.off[2], xs.s[t.src][c]));
                            v.push_back(t.coef * f);
                        }
                }
    }
    if (scale_num) {
        DECLIB_PETSC(VecRestoreArrayRead(scale_num, &num));
        DECLIB_PETSC(VecRestoreArrayRead(scale_den, &den));
    }
    return assemble_coo_local(ydm, xdm, ri, ci, v, type);
}

Mat assemble_coo_local(DM ydm, DM xdm, std::vector<PetscInt>& ri, std::vector<PetscInt>& ci,
                       std::vector<PetscScalar>& v, MatType type)
{
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(ydm));
    ISLocalToGlobalMapping rmap, cmap;
    DECLIB_PETSC(DMGetLocalToGlobalMapping(ydm, &rmap));
    DECLIB_PETSC(DMGetLocalToGlobalMapping(xdm, &cmap));
    Mat A;
    DECLIB_PETSC(MatCreate(comm, &A));
    DECLIB_PETSC(MatSetSizes(A, global_local_size(ydm), global_local_size(xdm), PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetLocalToGlobalMapping(A, rmap, cmap));
    DECLIB_PETSC(MatSetPreallocationCOOLocal(A, static_cast<PetscCount>(v.size()), ri.data(), ci.data()));
    DECLIB_PETSC(MatSetValuesCOO(A, v.data(), INSERT_VALUES));
    return A;
}

StencilOp exterior_derivative_stencil(int n, Complex host, int k, int ncomp)
{
    if (k < 0 || k >= n) throw TypeError("exterior derivative needs 0 <= k < n");
    StencilOp op;
    op.dim = n;
    op.ncomp = ncomp;
    for (unsigned axes = 0; axes < (1u << n); ++axes) {
        StencilRow row;
        row.dst_axes = axes;
        row.dst = stag::detail::stratum_index(axes, n);
        if (host == Complex::Primal) {
            // Range: primal (k+1)-cells T; d w(T) = sum_m (-1)^m [w(T - b_m at +e_b) - w(T - b_m)].
            if (std::popcount(axes) != k + 1) continue;
            for (int b = 0; b < n; ++b) {
                if (!((axes >> b) & 1u)) continue;
                const int s = stag::boundary_sign(axes, b);
                const int src = stag::detail::stratum_index(axes & ~(1u << b), n);
                StencilTerm hi{src, {0, 0, 0}, Scalar(s)};
                hi.off[b] = 1;
                row.terms.push_back(hi);
                row.terms.push_back(StencilTerm{src, {0, 0, 0}, Scalar(-s)});
            }
        } else {
            // Range: dual (k+1)-cells crossing primal (n-k-1)-cells A, spanning B = A^c.
            if (std::popcount(axes) != n - k - 1) continue;
            const unsigned dual_axes = stag::complement(axes, n);
            for (int b = 0; b < n; ++b) {
                if (!((dual_axes >> b) & 1u)) continue;
                const int s = stag::boundary_sign(dual_axes, b);
                const int src = stag::detail::stratum_index(axes | (1u << b), n);
                row.terms.push_back(StencilTerm{src, {0, 0, 0}, Scalar(s)});
                StencilTerm lo{src, {0, 0, 0}, Scalar(-s)};
                lo.off[b] = -1;
                row.terms.push_back(lo);
            }
        }
        op.rows.push_back(std::move(row));
    }
    return op;
}

StencilOp hodge_stencil(int n, Complex host, int k, int ncomp)
{
    StencilOp op;
    op.dim = n;
    op.ncomp = ncomp;
    const int ks = host == Complex::Primal ? k : n - k;
    for (unsigned axes = 0; axes < (1u << n); ++axes) {
        if (std::popcount(axes) != ks) continue;
        const unsigned form_axes = host == Complex::Primal ? axes : stag::complement(axes, n);
        StencilRow row;
        row.dst_axes = axes;
        row.dst = stag::detail::stratum_index(axes, n);
        row.terms.push_back(
            StencilTerm{row.dst, {0, 0, 0}, Scalar(stag::complement_sign(form_axes, n))});
        op.rows.push_back(std::move(row));
    }
    return op;
}

namespace {

// One-dimensional weights at offsets -r..r: cell average -> point value.
std::vector<Scalar> deconvolution_weights(int order)
{
    if (order == 4) return {-1.0 / 24, 26.0 / 24, -1.0 / 24};
    return {9.0 / 1920, -116.0 / 1920, 2134.0 / 1920, -116.0 / 1920, 9.0 / 1920};
}

// One-dimensional weights at offsets -r..r: point value -> cell average.
std::vector<Scalar> convolution_weights(int order)
{
    if (order == 4) return {1.0 / 24, 22.0 / 24, 1.0 / 24};
    return {-17.0 / 5760, 308.0 / 5760, 5178.0 / 5760, 308.0 / 5760, -17.0 / 5760};
}

} // namespace

StencilOp high_order_hodge_stencil(int n, Complex host, int k, int ncomp, int order, bool full)
{
    if (order != 4 && order != 6) throw TypeError("high-order Hodge star: the order must be 4 or 6");
    StencilOp op = hodge_stencil(n, host, k, ncomp);
    const std::vector<Scalar> dec = deconvolution_weights(order);
    const std::vector<Scalar> con = convolution_weights(order);
    const int r = order / 2 - 1;
    for (auto& row : op.rows) {
        const StencilTerm centre = row.terms.front();
        const unsigned src_axes = host == Complex::Primal ? row.dst_axes : stag::complement(row.dst_axes, n);
        std::vector<StencilTerm> terms{centre};
        for (int b = 0; b < n; ++b) {
            const bool along_src = (src_axes >> b) & 1u;
            if (!along_src && !full) continue;
            const std::vector<Scalar>& w = along_src ? dec : con;
            std::vector<StencilTerm> next;
            next.reserve(terms.size() * w.size());
            for (const auto& t : terms)
                for (int o = -r; o <= r; ++o) {
                    StencilTerm u = t;
                    u.off[b] += o;
                    u.coef *= w[static_cast<std::size_t>(o + r)];
                    next.push_back(u);
                }
            terms = std::move(next);
        }
        row.terms = std::move(terms);
    }
    return op;
}

} // namespace declib::detail
