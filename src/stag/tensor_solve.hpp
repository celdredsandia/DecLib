// Internal: exact solves with tensor-product matrices on structured grids.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <mpi.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib::detail {

// A square matrix of one axis with its LU factorization (partial
// pivoting): the 1D factor of a tensor-product matrix. Rows and columns are
// storage indices along the axis, from 0. Banded matrices (half-bandwidths
// kl below and ku above the diagonal) are factored in band storage, and
// periodic ones (the band wraps around the corners) as a band with a dense
// border of the last kl + ku rows and columns (a Schur complement), so a
// solve costs O(n (kl + ku)); small matrices are factored densely.
class AxisFactor {
public:
    AxisFactor() = default;
    // Factors the row-major n x n matrix `a`. Throws Error when it is singular.
    AxisFactor(int n, const std::vector<Real>& a);

    [[nodiscard]] int size() const noexcept { return n_; }
    // Entry i of the diagonal of A.
    [[nodiscard]] Real diagonal(int i) const { return diag_[static_cast<std::size_t>(i)]; }
    // x <- A^{-1} x (transpose: A^{-T} x) for every line of size() entries
    // x[s], x[s + stride], x[s + 2 stride], ... with s in `starts`, several
    // lines at a time. `work` is resized as needed.
    void solve(Real* x, const std::vector<std::ptrdiff_t>& starts, std::ptrdiff_t stride, bool transpose,
               std::vector<Real>& work) const;

private:
    // LU of a band matrix of order m with half-bandwidths kl, ku (row i
    // stores columns i - kl to i + ku + kl, the fill of the pivoting).
    struct Band {
        int m = 0, kl = 0, ku = 0, w = 1;
        std::vector<Real> ab;
        std::vector<int> piv;
        std::vector<Real> inv; // reciprocals of the diagonal of U
        Real& at(int i, int j) { return ab[static_cast<std::size_t>(i) * w + (j - i + kl)]; }
        [[nodiscard]] Real at(int i, int j) const { return ab[static_cast<std::size_t>(i) * w + (j - i + kl)]; }
        void factor();
        // W right-hand sides side by side: entry i of the l-th is b[i W + l].
        template <int W>
        void solve(Real* b, bool transpose) const;
    };
    // Solves for the W lines that start at starts[0..W-1]; w holds size() W entries.
    template <int W>
    void solve_lanes(Real* x, const std::ptrdiff_t* starts, std::ptrdiff_t stride, bool transpose, Real* w) const;
    std::vector<Real> diag_;
    int n_ = 0;
    int m_ = 0; // order of the band block (n_ without a border)
    Band band_;
    // Border (periodic): A = [A11 A12; A21 A22], A11 = band_, b = n_ - m_;
    // Z = A11^{-1} A12 and W = A11^{-T} A21^T (m_ x b, column-major), S the
    // Schur complement A22 - A21 Z, LU in s_ / spiv_ (dense b x b).
    std::vector<Real> a12_, a21_, z_, wt_, s_;
    std::vector<int> spiv_;
    std::vector<Real> sinv_; // reciprocals of the diagonal of its U
};

// The factors of one stratum: the matrix restricted to the stratum is
// scale * (A_0 x A_1 x A_2) (Kronecker product over the axes, axis 0
// fastest), with rows on the points of the stratum in the row space and
// columns on its points in the column space.
struct TensorBlock {
    unsigned axes = 0; // primal stratum (axis mask of the DMStag points)
    std::array<std::shared_ptr<const AxisFactor>, 3> factor{};
    Real scale = 1;
};

// The inverse of a tensor-product matrix A, block diagonal over strata:
// apply() maps a form of `rows` (the range of A) to one of `cols` (its
// domain), apply_transpose() the reverse with A^{-T}. Exact: one LU solve
// per pencil and axis. The 1D factors are those of the whole grid. Along
// an axis split between ranks, the ranks of each grid line exchange their
// pieces (an all-to-all in the line's communicator) so that each holds
// whole pencils for a share of the transverse points, solve them and send
// them back.
class TensorSolve final : public LinearOperator {
public:
    TensorSolve(SpacePtr rows, SpacePtr cols, std::vector<TensorBlock> blocks, std::string name);
    ~TensorSolve() override;
    TensorSolve(const TensorSolve&) = delete;
    TensorSolve& operator=(const TensorSolve&) = delete;
    const SpacePtr& domain() const noexcept override { return rows_; }
    const SpacePtr& range() const noexcept override { return cols_; }
    void apply(const Form& x, Form& y) const override;
    void apply_transpose(const Form& y, Form& x) const override;
    Mat assemble(MatType type) const override;
    std::string name() const override { return name_; }
    // The diagonal of A (rows and columns of a stratum are the same points), as a form of `rows`.
    [[nodiscard]] Form diagonal() const;

private:
    void solve(const Form& x, Form& y, bool transpose) const;
    // Solves the pencils along split axis a of the block buffer `buf`
    // (extents e, axis 0 fastest); ext the extents of the line's ranks.
    void solve_split(std::vector<Real>& buf, const int e[3], int a, const AxisFactor& f,
                     const std::vector<int>& ext, bool transpose) const;

    SpacePtr rows_, cols_;
    std::vector<TensorBlock> blocks_;
    std::string name_;
    int dim_ = 0;
    // Per axis: the communicator of the ranks on this rank's grid line
    // (MPI_COMM_NULL when the axis lies on one rank), and per block the
    // extents of the block's stratum on those ranks, in line order.
    std::array<MPI_Comm, 3> line_{MPI_COMM_NULL, MPI_COMM_NULL, MPI_COMM_NULL};
    std::vector<std::array<std::vector<int>, 3>> extents_;
};

// C A^{-1} C with a tensor-product matrix A and the positive diagonal C that
// gives C^{-1} A C^{-1} the diagonal d (a form of the rows of A): an
// approximate inverse of a symmetric positive definite matrix with the
// diagonal d that A resembles up to a smooth scaling, such as a mass matrix
// on a mapped grid and that of its reference grid.
class ScaledTensorSolve final : public LinearOperator {
public:
    ScaledTensorSolve(std::shared_ptr<const TensorSolve> solve, const Form& d);
    const SpacePtr& domain() const noexcept override { return solve_->domain(); }
    const SpacePtr& range() const noexcept override { return solve_->range(); }
    void apply(const Form& x, Form& y) const override;
    void apply_transpose(const Form& y, Form& x) const override;
    Mat assemble(MatType type) const override { return solve_->assemble(type); }
    std::string name() const override { return "scaled_" + solve_->name(); }

private:
    std::shared_ptr<const TensorSolve> solve_;
    Form scale_; // C, on the rows of A; its columns have the same layout
};

// True when no axis of the space's grid is split between ranks (each rank
// then holds the whole grid: one rank), so TensorSolve needs no messages.
[[nodiscard]] bool tensor_solvable(const FormSpace& space);

// True when `o` asks for nothing but the defaults (no type, preconditioner
// or prefix), so an exact solve may replace the Krylov solve.
[[nodiscard]] bool default_inverse_solver(const KSPOptions& o);

} // namespace declib::detail
