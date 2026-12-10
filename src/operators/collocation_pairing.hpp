// Internal: the cross pairing of the collocation Hodge star and its
// polynomial inverse, as linear operators.
#pragma once

#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/linear_operator.hpp"
#include "detail/petsc.hpp"
#include "stag/collocation.hpp"
#include "stag/collocation_tables.hpp"

namespace declib::detail {

// On forms stored on the primal ks-cells (the layout of `domain` and of
// `range`, two spaces on the same strata): the cross pairing
// P = prod_a D_a of the collocation star, one deconvolution sweep per axis,
// or with `inverse` the fixed polynomial prod_a q(D_a) that equals P^{-1} to
// round-off: per axis the Chebyshev iteration for D z = b on the interval of
// the symbol of D, with the number of terms of collocation_tables.hpp, so
// the operator is exactly linear and symmetric. Matrix free (Kokkos stencil
// sweeps); on periodic axes D is symmetric, so the transpose is the same
// operator between the swapped spaces.
class CollocationPairing final : public LinearOperator {
public:
    CollocationPairing(SpacePtr domain, SpacePtr range, int ks, int order, bool inverse)
        : domain_(std::move(domain)), range_(std::move(range)), ks_(ks), order_(order), inverse_(inverse),
          stencils_(collocation_stencils(order))
    {
        const DiscreteManifold& M = domain_->manifold();
        check_collocation(domain_->dm(), M.geometry(), order, MetricStencil::Averaged, nullptr);
        const int n = M.dimension();
        for (int a = 0; a < n; ++a)
            sweeps_.push_back(collocation_deconvolution(n, ks, domain_->type().bundle.rank(), a, order));
    }
    const SpacePtr& domain() const noexcept override { return domain_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        run(x.global_vec(), y.global_vec());
    }
    void apply_transpose(const Form& y, Form& x) const override { run(y.global_vec(), x.global_vec()); }
    Mat assemble(MatType type) const override
    {
        if (inverse_)
            throw TypeError(name() + " is the inverse of the cross pairing (a dense matrix) and cannot be assembled");
        return collocation_pairing(range_->dm(), domain_->dm(), domain_->manifold().geometry(), ks_,
                                   domain_->type().bundle.rank(), order_, type);
    }
    std::string name() const override
    {
        return std::string("colloc_cross") + std::to_string(order_) + "_" + std::to_string(ks_) +
               (inverse_ ? "_inv" : "");
    }

private:
    // out = P in or its polynomial inverse; both vectors have the layout of the spaces.
    void run(Vec in, Vec out) const
    {
        Form z = range_->zeros(), t = range_->zeros();
        DECLIB_PETSC(VecCopy(in, z.global_vec()));
        if (!inverse_) {
            for (const StencilOp& D : sweeps_) {
                D.apply(z, t);
                DECLIB_PETSC(VecCopy(t.global_vec(), z.global_vec()));
            }
            DECLIB_PETSC(VecCopy(z.global_vec(), out));
            return;
        }
        // Chebyshev iteration for D s = z from s = 0, with a fixed number of terms.
        const Real theta = Real(0.5) * (stencils_.symbol_max + stencils_.symbol_min);
        const Real delta = Real(0.5) * (stencils_.symbol_max - stencils_.symbol_min);
        const Real sigma = theta / delta;
        Form s = range_->zeros(), d = range_->zeros();
        for (const StencilOp& D : sweeps_) {
            // z holds the residual, s the solution, d the direction.
            DECLIB_PETSC(VecSet(s.global_vec(), 0));
            DECLIB_PETSC(VecCopy(z.global_vec(), d.global_vec()));
            DECLIB_PETSC(VecScale(d.global_vec(), 1 / theta));
            Real rho = 1 / sigma;
            for (int i = 0; i < stencils_.chebyshev_terms; ++i) {
                DECLIB_PETSC(VecAXPY(s.global_vec(), 1, d.global_vec()));
                if (i + 1 == stencils_.chebyshev_terms) break;
                D.apply(d, t);
                DECLIB_PETSC(VecAXPY(z.global_vec(), -1, t.global_vec()));
                const Real next = 1 / (2 * sigma - rho);
                DECLIB_PETSC(VecAXPBY(d.global_vec(), 2 * next / delta, next * rho, z.global_vec()));
                rho = next;
            }
            DECLIB_PETSC(VecCopy(s.global_vec(), z.global_vec()));
        }
        DECLIB_PETSC(VecCopy(z.global_vec(), out));
    }

    SpacePtr domain_, range_;
    int ks_, order_;
    bool inverse_;
    CollocationStencils stencils_;
    std::vector<StencilOp> sweeps_;
};

} // namespace declib::detail
