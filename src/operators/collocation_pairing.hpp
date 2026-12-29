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
#include "stag/boundary.hpp"
#include "operators/collocation_chain.hpp"
#include "stag/collocation.hpp"

namespace declib::detail {

// The two graphs of a map of the collocation star (collocation_chain()),
// built the first time one is asked for.
class CollocationChains {
public:
    ComposedPtr get(const SpacePtr& primal, const SpacePtr& dual, const CollocationOperators& ops, CollocationMap map,
                    bool transpose, const std::string& name) const
    {
        const std::size_t t = transpose ? 1 : 0;
        if (!tried_[t]) {
            tried_[t] = true;
            chain_[t] = collocation_chain(primal, dual, ops, map, transpose, name + (transpose ? "^T" : ""));
        }
        return chain_[t];
    }

private:
    mutable bool tried_[2] = {false, false};
    mutable ComposedPtr chain_[2];
};

// The pieces of the collocation star between the primal k-forms of
// `primal` and the dual forms of `dual`, with the metric on `side` (on the
// dual side `material` is that of the primal-side reading, whose kappa is
// inverted). Operators built for the same layouts, geometry, degree, order,
// stencil, material and side are shared while alive (a star and the Mass
// star it holds, a star and its inverse), when they hold every part asked
// for. The caller keeps `material` alive as long as the operators.
inline std::shared_ptr<const CollocationOperators> collocation_operators(const SpacePtr& primal, const SpacePtr& dual,
                                                                         const HodgeOptions& o,
                                                                         const Material* material, unsigned parts,
                                                                         Complex side = Complex::Primal)
{
    struct Key {
        DM x, y;
        const Geometry* g;
        int k, ncomp, order;
        MetricStencil stencil;
        const Material* material;
        Complex side;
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
                  o.metric_stencil, material, side};
    std::erase_if(cache, [](const Entry& e) { return e.ops.expired(); });
    for (const auto& e : cache)
        if (e.key == key)
            if (auto ops = e.ops.lock(); ops && ops->has(parts)) return ops;
    const GalerkinProxy proxy =
        material_proxy(t.degree, t.orientation == Orientation::Straight, primal->manifold().dimension(), material);
    const bool d = side == Complex::Dual;
    auto ops = std::make_shared<const CollocationOperators>(d ? dual->dm() : primal->dm(), d ? primal->dm() : dual->dm(),
                                                            geometry, t.degree, t.bundle.rank(), o.effective_order(),
                                                            o.metric_stencil, material, proxy, parts, side);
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
        // Metric on the dual side: the natural data of x through the cross
        // terms (the Mass star from the dual forms, with its row signs).
        if (row_signs_ && reads_boundary_data() && x.has_boundary_values()) {
            Form b = range_->zeros();
            apply_galerkin_boundary(ops_->mass_boundary(), x.local_vec(), b.global_vec());
            Form d = range_->zeros();
            ops_->row_signs(d.global_vec());
            DECLIB_PETSC(VecPointwiseMult(b.global_vec(), b.global_vec(), d.global_vec()));
            y.axpy(1, b);
        }
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        ops_->mass_apply(y.global_vec(), x.global_vec(), row_signs_, true);
        if (row_signs_ && reads_boundary_data()) {
            Form d = range_->zeros();
            ops_->row_signs(d.global_vec());
            Form ys = y.copy();
            DECLIB_PETSC(VecPointwiseMult(ys.global_vec(), ys.global_vec(), d.global_vec()));
            x.clear_exterior_values();
            Vec xl = x.local_vec();
            stag::detail::outside_scale(x.space().dm(), xl, 0);
            apply_galerkin_boundary_transpose(ops_->mass_boundary(), ys.global_vec(), xl);
            FormBoundaryWriter::mark_covector(x);
        } else {
            x.clear_data();
        }
    }
    bool reads_boundary_data() const noexcept override { return ops_->mass_boundary().any; }
    bool has_data_transpose() const noexcept override { return reads_boundary_data(); }
    Mat assemble(MatType type) const override { return ops_->mass(type, row_signs_); }
    std::string name() const override { return name_; }
    // The Mass star; the plain M of the inverse star runs in a Krylov solve.
    ComposedPtr kernel_chain(bool transpose) const override
    {
        if (!row_signs_) return nullptr;
        const bool d = ops_->side() == Complex::Dual;
        return chains_.get(d ? range_ : domain_, d ? domain_ : range_, *ops_, CollocationMap::Mass, transpose, name_);
    }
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
    CollocationChains chains_;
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
        stag::detail::outside_scale(y.space().dm(), l, 0);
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
    ComposedPtr kernel_chain(bool transpose) const override
    {
        return chains_.get(domain_, range_, *ops_, CollocationMap::Forward, transpose, name_);
    }

private:
    SpacePtr domain_, range_;
    std::shared_ptr<const CollocationOperators> ops_;
    std::string name_;
    CollocationChains chains_;
};

// The cross-paired collocation star with the metric on the dual side, from
// dual (n-k)-forms to primal k-forms: x = star~ y = (-1)^{k(n-k)} prod_{a in
// A} h_a S_int,a^{-1} E^T T~ G~ y (CollocationOperators, side Complex::Dual):
// one sparse product, then a fixed Chebyshev polynomial in S_int along each
// axis the primal cells span. It reads the natural data of y at the wall
// points through the cross terms of T~ (affine); the transpose writes the
// transpose of that part as covector data.
class CollocationDualForward final : public LinearOperator {
public:
    // `material`: the primal-side material, kept alive with the operators.
    CollocationDualForward(SpacePtr domain, SpacePtr range, std::shared_ptr<const CollocationOperators> ops,
                           std::string name, MaterialPtr material = nullptr)
        : domain_(std::move(domain)), range_(std::move(range)), ops_(std::move(ops)), name_(std::move(name)),
          material_(std::move(material))
    {
    }
    const SpacePtr& domain() const noexcept override { return domain_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        ops_->dual_forward(x.global_vec(), x.has_boundary_values() ? x.local_vec() : nullptr, y.global_vec());
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        x.clear_exterior_values();
        Vec xl = x.local_vec();
        stag::detail::outside_scale(x.space().dm(), xl, 0);
        ops_->dual_forward_transpose(y.global_vec(), x.global_vec(), xl);
        FormBoundaryWriter::mark_covector(x);
    }
    bool reads_boundary_data() const noexcept override { return ops_->dual_reads_data(); }
    bool has_data_transpose() const noexcept override { return true; }
    Mat assemble(MatType) const override
    {
        throw TypeError(name_ + " is a cross-paired star (a solve along the primal cells) and cannot be assembled");
    }
    std::string name() const override { return name_; }
    ComposedPtr kernel_chain(bool transpose) const override
    {
        return chains_.get(range_, domain_, *ops_, CollocationMap::Forward, transpose, name_);
    }

private:
    SpacePtr domain_, range_;
    std::shared_ptr<const CollocationOperators> ops_;
    std::string name_;
    MaterialPtr material_;
    CollocationChains chains_;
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
    // Between a primal and a dual space (the inverse stars read P x as a
    // vector on the space of x).
    ComposedPtr kernel_chain(bool transpose) const override
    {
        const SpacePtr& primal = transpose_ ? range_ : domain_;
        const SpacePtr& dual = transpose_ ? domain_ : range_;
        if (primal->cells().complex != Complex::Primal || dual->cells().complex != Complex::Dual) return nullptr;
        // (chains_[t]: the chain of P or, t = 1, of P^T.)
        return chains_.get(primal, dual, *ops_, CollocationMap::Pairing, transpose_ != transpose,
                           "colloc" + std::to_string(primal->type().degree) + "_cross");
    }

private:
    SpacePtr domain_, range_;
    std::shared_ptr<const CollocationOperators> ops_;
    bool transpose_;
    std::string name_;
    Mat A_ = nullptr;
    CollocationChains chains_;
};

} // namespace declib::detail
