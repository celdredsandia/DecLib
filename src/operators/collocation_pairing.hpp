// Internal: the cross-paired collocation star and its cross pairing as
// linear operators.
#pragma once

#include <memory>
#include <string>

#include "declib/core/error.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/linear_operator.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_writer.hpp"
#include "stag/collocation.hpp"

namespace declib::detail {

// The pieces of the collocation star between the primal k-forms of
// `primal` and the dual forms of `dual`.
inline std::shared_ptr<const CollocationOperators> collocation_operators(const SpacePtr& primal, const SpacePtr& dual,
                                                                         const HodgeOptions& o,
                                                                         const Material* material, unsigned parts)
{
    const FormType& t = primal->type();
    const GalerkinProxy proxy =
        material_proxy(t.degree, t.orientation == Orientation::Straight, primal->manifold().dimension(), material);
    return std::make_shared<const CollocationOperators>(primal->dm(), dual->dm(), primal->manifold().geometry(),
                                                        t.degree, t.bundle.rank(), o.effective_order(),
                                                        o.metric_stencil, material, proxy, parts);
}

// The cross-paired collocation star from primal k-forms to dual (n-k)-forms,
// y = s prod_{b not in A} h_b S~_b^{-1} T G x (CollocationOperators): one
// sparse product, then a fixed Chebyshev polynomial in S~ along each axis
// the dual cells span. It writes the values at the wall points as the
// natural boundary data of y. The transpose acts on the owned values.
class CollocationForward final : public LinearOperator {
public:
    CollocationForward(SpacePtr domain, SpacePtr range, std::shared_ptr<const CollocationOperators> ops,
                       std::string name)
        : domain_(std::move(domain)), range_(std::move(range)), ops_(std::move(ops)), name_(std::move(name))
    {
    }
    const SpacePtr& domain() const noexcept override { return domain_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        // The data on the extended boundary cells go to the ghosted local
        // vector, where the ghost exchange after the new owned values keeps
        // them.
        Vec l = y.local_vec();
        ops_->forward(x.global_vec(), y.global_vec(), l);
        FormBoundaryWriter::mark_with_corners(y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        ops_->forward_transpose(y.global_vec(), x.global_vec());
    }
    Mat assemble(MatType) const override
    {
        throw TypeError(name_ + " is a cross-paired star (a solve along the dual cells) and cannot be assembled");
    }
    std::string name() const override { return name_; }

private:
    SpacePtr domain_, range_;
    std::shared_ptr<const CollocationOperators> ops_;
    std::string name_;
};

// The cross pairing P (primal k-forms to the layout of the dual forms) or
// P^T (dual forms to the layout of the primal ones), assembled.
class CollocationMatrix final : public LinearOperator {
public:
    CollocationMatrix(SpacePtr domain, SpacePtr range, std::shared_ptr<const CollocationOperators> ops, bool transpose,
                      std::string name)
        : domain_(std::move(domain)), range_(std::move(range)), ops_(std::move(ops)), transpose_(transpose),
          name_(std::move(name))
    {
        A_ = assemble(MATAIJKOKKOS);
    }
    ~CollocationMatrix() override { MatDestroy(&A_); }
    const SpacePtr& domain() const noexcept override { return domain_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMult(A_, x.global_vec(), y.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        DECLIB_PETSC(MatMultTranspose(A_, y.global_vec(), x.global_vec()));
    }
    Mat assemble(MatType type) const override
    {
        return transpose_ ? ops_->pairing_transpose(type) : ops_->pairing(type);
    }
    std::string name() const override { return name_; }

private:
    SpacePtr domain_, range_;
    std::shared_ptr<const CollocationOperators> ops_;
    bool transpose_;
    std::string name_;
    Mat A_ = nullptr;
};

} // namespace declib::detail
