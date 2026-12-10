// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/tensor_solve.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <utility>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"

namespace declib::detail {

namespace {

// Dense LU with partial pivoting of the row-major b x b matrix a (in place).
void dense_lu(int b, std::vector<Real>& a, std::vector<int>& piv)
{
    piv.assign(static_cast<std::size_t>(b), 0);
    auto A = [&](int i, int j) -> Real& { return a[static_cast<std::size_t>(i) * b + j]; };
    Real amax = 0;
    for (const Real v : a) amax = std::max(amax, std::abs(v));
    for (int k = 0; k < b; ++k) {
        int r = k;
        for (int i = k + 1; i < b; ++i)
            if (std::abs(A(i, k)) > std::abs(A(r, k))) r = i;
        if (!(std::abs(A(r, k)) > 1e-14 * amax)) throw Error("AxisFactor: singular 1D factor");
        piv[static_cast<std::size_t>(k)] = r;
        if (r != k)
            for (int j = 0; j < b; ++j) std::swap(A(k, j), A(r, j));
        for (int i = k + 1; i < b; ++i) {
            const Real m = A(i, k) / A(k, k);
            A(i, k) = m;
            if (m != 0)
                for (int j = k + 1; j < b; ++j) A(i, j) -= m * A(k, j);
        }
    }
}

void dense_solve(int b, const std::vector<Real>& a, const std::vector<int>& piv, Real* w, bool transpose)
{
    auto A = [&](int i, int j) { return a[static_cast<std::size_t>(i) * b + j]; };
    if (!transpose) {
        for (int k = 0; k < b; ++k) std::swap(w[k], w[piv[static_cast<std::size_t>(k)]]);
        for (int i = 0; i < b; ++i)
            for (int j = 0; j < i; ++j) w[i] -= A(i, j) * w[j];
        for (int i = b - 1; i >= 0; --i) {
            for (int j = i + 1; j < b; ++j) w[i] -= A(i, j) * w[j];
            w[i] /= A(i, i);
        }
    } else {
        for (int i = 0; i < b; ++i) {
            for (int j = 0; j < i; ++j) w[i] -= A(j, i) * w[j];
            w[i] /= A(i, i);
        }
        for (int i = b - 1; i >= 0; --i)
            for (int j = i + 1; j < b; ++j) w[i] -= A(j, i) * w[j];
        for (int k = b - 1; k >= 0; --k) std::swap(w[k], w[piv[static_cast<std::size_t>(k)]]);
    }
}

} // namespace

void AxisFactor::Band::factor()
{
    piv.assign(static_cast<std::size_t>(m), 0);
    Real amax = 0;
    for (const Real v : ab) amax = std::max(amax, std::abs(v));
    for (int k = 0; k < m; ++k) {
        const int last = std::min(m - 1, k + kl);
        int r = k;
        for (int i = k + 1; i <= last; ++i)
            if (std::abs(at(i, k)) > std::abs(at(r, k))) r = i;
        if (!(std::abs(at(r, k)) > 1e-14 * amax)) throw Error("AxisFactor: singular 1D factor");
        piv[static_cast<std::size_t>(k)] = r;
        const int jmax = std::min(m - 1, k + ku + kl);
        if (r != k)
            for (int j = k; j <= jmax; ++j) std::swap(at(k, j), at(r, j));
        for (int i = k + 1; i <= last; ++i) {
            const Real f = at(i, k) / at(k, k);
            at(i, k) = f;
            if (f != 0)
                for (int j = k + 1; j <= jmax; ++j) at(i, j) -= f * at(k, j);
        }
    }
}

void AxisFactor::Band::solve(Real* b, bool transpose) const
{
    if (!transpose) {
        for (int k = 0; k < m; ++k) {
            std::swap(b[k], b[piv[static_cast<std::size_t>(k)]]);
            const int last = std::min(m - 1, k + kl);
            for (int i = k + 1; i <= last; ++i) b[i] -= at(i, k) * b[k];
        }
        for (int i = m - 1; i >= 0; --i) {
            const int jmax = std::min(m - 1, i + ku + kl);
            Real v = b[i];
            for (int j = i + 1; j <= jmax; ++j) v -= at(i, j) * b[j];
            b[i] = v / at(i, i);
        }
    } else {
        for (int i = 0; i < m; ++i) {
            const int j0 = std::max(0, i - ku - kl);
            Real v = b[i];
            for (int j = j0; j < i; ++j) v -= at(j, i) * b[j];
            b[i] = v / at(i, i);
        }
        for (int k = m - 1; k >= 0; --k) {
            const int last = std::min(m - 1, k + kl);
            for (int i = k + 1; i <= last; ++i) b[k] -= at(i, k) * b[i];
            std::swap(b[k], b[piv[static_cast<std::size_t>(k)]]);
        }
    }
}

AxisFactor::AxisFactor(int n, const std::vector<Real>& a) : n_(n)
{
    if (a.size() != static_cast<std::size_t>(n) * static_cast<std::size_t>(n))
        throw Error("AxisFactor: the matrix has the wrong size");
    auto A = [&](int i, int j) { return a[static_cast<std::size_t>(i) * n + j]; };
    // Half-bandwidths with offsets folded around the corners, and whether
    // the band wraps.
    int kl = 0, ku = 0;
    bool wraps = false;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            if (A(i, j) == 0) continue;
            int d = j - i;
            if (2 * std::abs(d) > n) {
                wraps = true;
                d -= d > 0 ? n : -n;
            }
            kl = std::max(kl, -d);
            ku = std::max(ku, d);
        }
    int border = wraps ? kl + ku : 0;
    // Small matrices: dense (the band block would not be much smaller).
    if (n <= 4 * (kl + ku + 1)) {
        border = n;
        kl = ku = 0;
    }
    m_ = n - border;
    band_.m = m_;
    band_.kl = kl;
    band_.ku = ku;
    band_.w = 2 * kl + ku + 1;
    band_.ab.assign(static_cast<std::size_t>(m_) * band_.w, 0);
    for (int i = 0; i < m_; ++i)
        for (int j = std::max(0, i - kl); j <= std::min(m_ - 1, i + ku); ++j) band_.at(i, j) = A(i, j);
    band_.factor();
    const int b = n - m_;
    if (b == 0) return;
    // Border blocks, column-major m_ x b (a12_, z_) and (a21_^T, wt_).
    a12_.assign(static_cast<std::size_t>(m_) * b, 0);
    a21_.assign(static_cast<std::size_t>(m_) * b, 0);
    for (int c = 0; c < b; ++c)
        for (int i = 0; i < m_; ++i) {
            a12_[static_cast<std::size_t>(c) * m_ + i] = A(i, m_ + c);
            a21_[static_cast<std::size_t>(c) * m_ + i] = A(m_ + c, i);
        }
    z_ = a12_;
    wt_ = a21_;
    for (int c = 0; c < b; ++c) {
        band_.solve(&z_[static_cast<std::size_t>(c) * m_], false);
        band_.solve(&wt_[static_cast<std::size_t>(c) * m_], true);
    }
    s_.assign(static_cast<std::size_t>(b) * b, 0);
    for (int r = 0; r < b; ++r)
        for (int c = 0; c < b; ++c) {
            Real v = A(m_ + r, m_ + c);
            for (int i = 0; i < m_; ++i)
                v -= a21_[static_cast<std::size_t>(r) * m_ + i] * z_[static_cast<std::size_t>(c) * m_ + i];
            s_[static_cast<std::size_t>(r) * b + c] = v;
        }
    dense_lu(b, s_, spiv_);
}

void AxisFactor::solve(Real* x, std::ptrdiff_t stride, bool transpose, Real* w) const
{
    const int n = n_, b = n_ - m_;
    for (int i = 0; i < n; ++i) w[i] = x[i * stride];
    band_.solve(w, transpose);
    if (b > 0) {
        // [A11 A12; A21 A22] x = r: y1 = A11^{-1} r1, x2 = S^{-1} (r2 - A21 y1),
        // x1 = y1 - Z x2; transposed with A12^T, W and S^T.
        const std::vector<Real>& left = transpose ? a12_ : a21_;
        const std::vector<Real>& corr = transpose ? wt_ : z_;
        Real* x2 = w + m_;
        for (int r = 0; r < b; ++r) {
            Real v = 0;
            for (int i = 0; i < m_; ++i) v += left[static_cast<std::size_t>(r) * m_ + i] * w[i];
            x2[r] -= v;
        }
        dense_solve(b, s_, spiv_, x2, transpose);
        for (int c = 0; c < b; ++c)
            for (int i = 0; i < m_; ++i) w[i] -= corr[static_cast<std::size_t>(c) * m_ + i] * x2[c];
    }
    for (int i = 0; i < n; ++i) x[i * stride] = w[i];
}

TensorSolve::TensorSolve(SpacePtr rows, SpacePtr cols, std::vector<TensorBlock> blocks, std::string name)
    : rows_(std::move(rows)), cols_(std::move(cols)), blocks_(std::move(blocks)), name_(std::move(name))
{
    if (!tensor_solvable(*rows_) || !tensor_solvable(*cols_))
        throw Error("TensorSolve: every axis must lie on one rank");
    const int n = rows_->manifold().dimension();
    for (const TensorBlock& b : blocks_) {
        const auto rb = stag::detail::owned_cells(rows_->dm(), b.axes);
        const auto cb = stag::detail::owned_cells(cols_->dm(), b.axes);
        for (int a = 0; a < n; ++a) {
            const int m = b.factor[static_cast<std::size_t>(a)] ? b.factor[static_cast<std::size_t>(a)]->size() : -1;
            if (m != rb.hi[a] - rb.lo[a] || m != cb.hi[a] - cb.lo[a])
                throw Error("TensorSolve: a 1D factor does not match the grid");
        }
    }
}

void TensorSolve::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    solve(x, y, false);
}

void TensorSolve::apply_transpose(const Form& y, Form& x) const { solve(y, x, true); }

void TensorSolve::solve(const Form& x, Form& y, bool transpose) const
{
    const FormSpace& in = transpose ? *cols_ : *rows_;
    const FormSpace& out = transpose ? *rows_ : *cols_;
    const int n = in.manifold().dimension();
    const int ncomp = in.type().bundle.rank();
    const auto il = stag::detail::local_layout(in.dm()), ol = stag::detail::local_layout(out.dm());
    const auto is = stag::detail::slots_of(in.dm(), n), os = stag::detail::slots_of(out.dm(), n);
    Vec xl, yl;
    DECLIB_PETSC(DMGetLocalVector(in.dm(), &xl));
    DECLIB_PETSC(DMGlobalToLocal(in.dm(), x.global_vec(), INSERT_VALUES, xl));
    DECLIB_PETSC(DMGetLocalVector(out.dm(), &yl));
    DECLIB_PETSC(VecSet(yl, 0));
    const PetscScalar* xa;
    PetscScalar* ya;
    DECLIB_PETSC(VecGetArrayRead(xl, &xa));
    DECLIB_PETSC(VecGetArray(yl, &ya));
    std::vector<Real> buf, work;
    for (const TensorBlock& b : blocks_) {
        const int si = stag::detail::stratum_index(b.axes, n);
        const auto box = stag::detail::owned_cells(in.dm(), b.axes);
        const auto obox = stag::detail::owned_cells(out.dm(), b.axes);
        int e[3] = {1, 1, 1};
        for (int a = 0; a < n; ++a) e[a] = box.hi[a] - box.lo[a];
        const std::size_t sz = static_cast<std::size_t>(e[0]) * e[1] * e[2];
        buf.resize(sz);
        work.resize(static_cast<std::size_t>(std::max({e[0], e[1], e[2]})));
        for (int c = 0; c < ncomp; ++c) {
            std::size_t pos = 0;
            for (int k = 0; k < e[2]; ++k)
                for (int j = 0; j < e[1]; ++j)
                    for (int i = 0; i < e[0]; ++i, ++pos)
                        buf[pos] = xa[il.index(box.lo[0] + i, box.lo[1] + j, box.lo[2] + k, is.s[si][c])];
            // Axis by axis along pencils (axis 0 fastest in buf).
            std::ptrdiff_t stride = 1;
            for (int a = 0; a < n; ++a) {
                const AxisFactor& f = *b.factor[static_cast<std::size_t>(a)];
                const std::size_t len = static_cast<std::size_t>(e[a]);
                const std::size_t inner = static_cast<std::size_t>(stride), outer = sz / (len * inner);
                for (std::size_t o = 0; o < outer; ++o)
                    for (std::size_t i = 0; i < inner; ++i)
                        f.solve(&buf[o * len * inner + i], stride, transpose, work.data());
                stride *= static_cast<std::ptrdiff_t>(len);
            }
            pos = 0;
            for (int k = 0; k < e[2]; ++k)
                for (int j = 0; j < e[1]; ++j)
                    for (int i = 0; i < e[0]; ++i, ++pos)
                        ya[ol.index(obox.lo[0] + i, obox.lo[1] + j, obox.lo[2] + k, os.s[si][c])] = buf[pos] / b.scale;
        }
    }
    DECLIB_PETSC(VecRestoreArrayRead(xl, &xa));
    DECLIB_PETSC(VecRestoreArray(yl, &ya));
    DECLIB_PETSC(DMLocalToGlobal(out.dm(), yl, INSERT_VALUES, y.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(in.dm(), &xl));
    DECLIB_PETSC(DMRestoreLocalVector(out.dm(), &yl));
}

Mat TensorSolve::assemble(MatType) const
{
    throw TypeError("TensorSolve: " + name_ + " is the inverse of a sparse matrix (dense) and cannot be assembled");
}

bool tensor_solvable(const FormSpace& space)
{
    // Only the entries of existing axes are meaningful (PETSc leaves the
    // others unset or zero).
    PetscInt r[3] = {1, 1, 1};
    const int n = space.manifold().dimension();
    DECLIB_PETSC(DMStagGetNumRanks(space.dm(), &r[0], n > 1 ? &r[1] : nullptr, n > 2 ? &r[2] : nullptr));
    for (int a = 0; a < n; ++a)
        if (r[a] != 1) return false;
    return true;
}

bool default_inverse_solver(const KSPOptions& o)
{
    return o.prefix.empty() && o.ksp_type.empty() && o.pc_type.empty() && !o.preconditioner;
}

} // namespace declib::detail
