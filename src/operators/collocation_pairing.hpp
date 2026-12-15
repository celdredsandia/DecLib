// Internal: the cross-paired collocation star and its cross pairing as
// linear operators.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/linear_operator.hpp"
#include "detail/diagonal.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_writer.hpp"
#include "stag/collocation.hpp"

namespace declib::detail {

// The pieces of the collocation star between the primal k-forms of
// `primal` and the dual forms of `dual`. Operators built for the same
// layouts, geometry, degree, order, stencil and material are shared while
// alive (a star and the Mass star it holds, a star and its inverse), when
// they hold every part asked for. The caller keeps `material` alive as long
// as the operators.
inline std::shared_ptr<const CollocationOperators> collocation_operators(const SpacePtr& primal, const SpacePtr& dual,
                                                                         const HodgeOptions& o,
                                                                         const Material* material, unsigned parts)
{
    struct Key {
        DM x, y;
        const Geometry* g;
        int k, ncomp, order;
        MetricStencil stencil;
        const Material* material;
        bool operator==(const Key&) const = default;
    };
    struct Entry {
        Key key;
        std::weak_ptr<const CollocationOperators> ops;
    };
    static std::vector<Entry> cache;
    const FormType& t = primal->type();
    const Geometry& geometry = primal->manifold().geometry();
    const Key key{primal->dm(), dual->dm(), &geometry, t.degree, t.bundle.rank(), o.effective_order(),
                  o.metric_stencil, material};
    std::erase_if(cache, [](const Entry& e) { return e.ops.expired(); });
    for (const auto& e : cache)
        if (e.key == key)
            if (auto ops = e.ops.lock(); ops && ops->has(parts)) return ops;
    const GalerkinProxy proxy =
        material_proxy(t.degree, t.orientation == Orientation::Straight, primal->manifold().dimension(), material);
    auto ops = std::make_shared<const CollocationOperators>(primal->dm(), dual->dm(), geometry, t.degree,
                                                            t.bundle.rank(), o.effective_order(), o.metric_stencil,
                                                            material, proxy, parts);
    cache.push_back({key, ops});
    return ops;
}

// The mass-form collocation star s M (with `row_signs`, from the primal
// forms of `domain` to the dual forms of `range`) or the plain M, applied
// factored (CollocationOperators::mass_apply) and assembled on request.
class CollocationMass final : public LinearOperator {
public:
    // `material`: kept alive with the operators (the cache of
    // collocation_operators() keys on its address).
    CollocationMass(SpacePtr domain, SpacePtr range, std::shared_ptr<const CollocationOperators> ops, bool row_signs,
                    std::string name, MaterialPtr material = nullptr)
        : domain_(std::move(domain)), range_(std::move(range)), ops_(std::move(ops)), row_signs_(row_signs),
          name_(std::move(name)), material_(std::move(material))
    {
    }
    const SpacePtr& domain() const noexcept override { return domain_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        ops_->mass_apply(x.global_vec(), y.global_vec(), row_signs_, false);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        ops_->mass_apply(y.global_vec(), x.global_vec(), row_signs_, true);
    }
    Mat assemble(MatType type) const override { return ops_->mass(type, row_signs_); }
    std::string name() const override { return name_; }
    // Its diagonal, as a diagonal operator between the same spaces (the
    // Jacobi preconditioner of a solve with it).
    [[nodiscard]] OpPtr diagonal_part() const
    {
        Form d = range_->zeros();
        ops_->mass_diagonal(d.global_vec(), row_signs_);
        return std::make_shared<const Diag>(domain_, range_, std::move(d));
    }

private:
    class Diag final : public LinearOperator {
    public:
        Diag(SpacePtr domain, SpacePtr range, Form d) : domain_(std::move(domain)), range_(std::move(range)), d_(std::move(d))
        {
        }
        const SpacePtr& domain() const noexcept override { return domain_; }
        const SpacePtr& range() const noexcept override { return range_; }
        void apply(const Form& x, Form& y) const override
        {
            DECLIB_PETSC(VecPointwiseMult(y.global_vec(), d_.global_vec(), x.global_vec()));
        }
        void apply_transpose(const Form& y, Form& x) const override
        {
            DECLIB_PETSC(VecPointwiseMult(x.global_vec(), d_.global_vec(), y.global_vec()));
        }
        Mat assemble(MatType type) const override { return assemble_diagonal(d_.global_vec(), type); }
        bool is_diagonal() const noexcept override { return true; }
        std::string name() const override { return "diag"; }

    private:
        SpacePtr domain_, range_;
        Form d_;
    };
    SpacePtr domain_, range_;
    std::shared_ptr<const CollocationOperators> ops_;
    bool row_signs_;
    std::string name_;
    MaterialPtr material_;
};

// The cross-paired collocation star from primal k-forms to dual (n-k)-forms,
// y = s prod_{b not in A} h_b S~_b^{-1} T G x (CollocationOperators): one
// sparse product, then a fixed Chebyshev polynomial in S~ along each axis
// the dual cells span. It writes the values at the wall points as the
// natural boundary data of y. The transpose reads the natural data of its
// argument (a covector's data) with its owned values.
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
        ops_->forward_transpose(y.global_vec(), y.has_boundary_values() ? y.local_vec() : nullptr, x.global_vec());
        x.clear_data();
    }
    bool writes_boundary_data() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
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
