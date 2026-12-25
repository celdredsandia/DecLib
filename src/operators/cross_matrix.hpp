// Internal: the cross pairing of the MGD bases as an assembled linear operator.
#pragma once

#include <string>

#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/linear_operator.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "ir/matrix.hpp"
#include "stag/cross_pairing.hpp"

namespace declib::detail {

// The cross pairing of the MGD bases as an assembled operator: P (primal
// k-forms to the layout of dual (n-k)-forms), P^T on the dual space (rows
// the primal functions, metric on the primal side) or P on the primal space
// (rows the dual functions, metric on the dual side).
class CrossMatrix final : public LinearOperator {
public:
    CrossMatrix(SpacePtr domain, SpacePtr range, int k, int p, bool transpose,
                GalerkinBoundary* boundary = nullptr)
        : domain_(std::move(domain)), range_(std::move(range)), k_(k), p_(p), transpose_(transpose)
    {
        mat_ = build(MATAIJKOKKOS, boundary);
    }
    ~CrossMatrix() override { MatDestroy(&mat_); }
    const SpacePtr& domain() const noexcept override { return domain_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMult(mat_, x.global_vec(), y.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        DECLIB_PETSC(MatMultTranspose(mat_, y.global_vec(), x.global_vec()));
    }
    Mat assemble(MatType type) const override { return build(type, nullptr); }
    std::string name() const override
    {
        return std::string(transpose_ ? "crossT" : "cross") + std::to_string(p_ + 1) + "_" + std::to_string(k_);
    }

    // The rows of the matrix, when they reach no further than the ghost layers.
    bool lower(ir::NodeBuilder& b) const override
    {
        if (!rows_tried_) {
            rows_tried_ = true;
            rows_ = ir::MatrixStencil::create(mat_, range_->dm(), domain_->dm(), domain_->manifold().dimension(),
                                              "weights of " + name());
        }
        return ir::MatrixStencil::lower(rows_, b);
    }

private:
    Mat build(MatType type, GalerkinBoundary* boundary) const
    {
        return cross_pairing(range_->dm(), domain_->dm(), domain_->manifold().geometry(), k_,
                                     domain_->type().bundle.rank(), p_, transpose_, type, boundary);
    }

    SpacePtr domain_, range_;
    int k_, p_;
    bool transpose_;
    Mat mat_ = nullptr;
    mutable bool rows_tried_ = false;
    mutable std::shared_ptr<const ir::MatrixStencil> rows_; // lower()
};

} // namespace declib::detail
