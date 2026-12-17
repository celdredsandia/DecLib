#include "declib/operators/pairing.hpp"

#include <bit>

#include "declib/core/error.hpp"
#include "declib/forms/boundary_space.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/topology.hpp"
#include "declib/topology/topology.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "detail/petsc.hpp"
#include "detail/spaces.hpp"
#include "operators/collocation_pairing.hpp"
#include "operators/cross_matrix.hpp"

namespace declib {

TopologicalPairing::TopologicalPairing(SpacePtr space) : left_(std::move(space))
{
    detail::require_domain_space(*left_, "TopologicalPairing", "BoundaryTopologicalPairing", true);
    right_ = left_->dual_space();
    signs_ = signs(*left_);
}

std::shared_ptr<const TopologicalPairing> TopologicalPairing::create(SpacePtr space)
{
    if (!space) throw Error("TopologicalPairing::create: null space");
    return std::shared_ptr<const TopologicalPairing>(new TopologicalPairing(std::move(space)));
}

TopologicalPairing::~TopologicalPairing() { VecDestroy(&signs_); }

const SpacePtr& TopologicalPairing::left() const noexcept { return left_; }

const SpacePtr& TopologicalPairing::right() const noexcept { return right_; }

Scalar TopologicalPairing::operator()(const Form& alpha, const Form& beta) const
{
    if (!alpha.space().same_type_as(*left_) || !beta.space().same_type_as(*right_))
        throw TypeError("TopologicalPairing: forms do not match the paired spaces");
    Vec t;
    DECLIB_PETSC(VecDuplicate(alpha.global_vec(), &t));
    DECLIB_PETSC(VecPointwiseMult(t, signs_, alpha.global_vec()));
    Scalar r;
    const PetscErrorCode ierr = VecDot(t, beta.global_vec(), &r);
    VecDestroy(&t);
    if (ierr) detail::throw_petsc(ierr, "VecDot", __FILE__, __LINE__);
    return r;
}

Vec TopologicalPairing::signs(const FormSpace& space)
{
    // alpha ^ beta on a cell pair (sigma, *sigma) is sign * dx^1 ^ ... ^ dx^n,
    // with sign the parity of moving the axes of the left form's cell in front
    // of the complementary axes.
    if (space.is_global()) {
        // Numbers pair with their covectors by the Euclidean dot product.
        Vec out;
        DECLIB_PETSC(DMCreateGlobalVector(space.dm(), &out));
        DECLIB_PETSC(VecSet(out, 1.0));
        return out;
    }
    const int n = space.manifold().dimension();
    if (const auto* b = dynamic_cast<const BoundaryFormSpace*>(&space)) {
        // Boundary dual cells are oriented to agree with their primal
        // partners: +1 with the primal-hosted form first, (-1)^{k(n-1-k)}
        // with the dual-hosted form first.
        const int kc = b->cell_dimension();
        const bool primal = space.cells().complex == Complex::Primal;
        Vec out;
        DECLIB_PETSC(VecDuplicate(b->primal_measures(), &out));
        DECLIB_PETSC(VecSet(out, primal || (kc * (n - 1 - kc)) % 2 == 0 ? 1.0 : -1.0));
        return out;
    }
    if (space.manifold().topology().backend() != Backend::Stag)
        throw Error("TopologicalPairing: only structured grids are supported");
    const bool primal = space.cells().complex == Complex::Primal;
    DM dm = space.dm();
    const auto layout = stag::detail::local_layout(dm);
    const auto slots = stag::detail::slots_of(dm, n);
    const int ks = primal ? space.type().degree : n - space.type().degree;
    const int r = space.type().bundle.rank();
    Vec loc, out;
    DECLIB_PETSC(DMCreateLocalVector(dm, &loc));
    DECLIB_PETSC(VecSet(loc, 0));
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(loc, &a));
    for (unsigned axes = 0; axes < (1u << n); ++axes) {
        if (std::popcount(axes) != ks) continue;
        const unsigned form_axes = primal ? axes : stag::complement(axes, n);
        const Scalar s = stag::complement_sign(form_axes, n);
        const int si = stag::detail::stratum_index(axes, n);
        const auto box = stag::detail::owned_cells(dm, axes);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i)
                    for (int c = 0; c < r; ++c) a[layout.index(i, j, k, slots.s[si][c])] = s;
    }
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    DECLIB_PETSC(DMCreateGlobalVector(dm, &out));
    DECLIB_PETSC(DMLocalToGlobal(dm, loc, INSERT_VALUES, out));
    DECLIB_PETSC(VecDestroy(&loc));
    return out;
}

// ----------------------------------------------------------------- cross pairing

CrossPairing::CrossPairing(SpacePtr space, int order) : left_(std::move(space))
{
    detail::require_domain_space(*left_, "CrossPairing", "BoundaryTopologicalPairing");
    if (order != 2 && order != 4 && order != 6)
        throw TypeError("CrossPairing: the order of the MGD bases must be 2, 4 or 6, not " + std::to_string(order));
    right_ = left_->dual_space();
    const DiscreteManifold& M = left_->manifold();
    if (M.topology().backend() != Backend::Stag)
        throw TypeError("CrossPairing: only structured grids are supported");
    if (order > 2 && M.geometry().dual_placement() == DualPlacement::Barycentric)
        throw TypeError("CrossPairing: the MGD bases of order " + std::to_string(order) +
                        " need reference-centre dual vertices");
    const bool primal_left = left_->cells().complex == Complex::Primal;
    const SpacePtr& primal = primal_left ? left_ : right_;
    const SpacePtr& dual = primal_left ? right_ : left_;
    const int k = primal->type().degree;
    matrix_ = std::make_shared<const detail::CrossMatrix>(primal, dual, k, order - 1, false);
    auto b = std::make_shared<detail::GalerkinBoundary>();
    transpose_ = std::make_shared<const detail::CrossMatrix>(dual, primal, k, order - 1, true, b.get());
    if (b->any) boundary_ = std::move(b);
    signs_ = TopologicalPairing::signs(*left_);
}

// The pairing of the deconvolutions of the collocation star.
CrossPairing::CrossPairing(SpacePtr space, const HodgeOptions& options) : left_(std::move(space))
{
    detail::require_domain_space(*left_, "CrossPairing", "BoundaryTopologicalPairing");
    right_ = left_->dual_space();
    const DiscreteManifold& M = left_->manifold();
    if (M.topology().backend() != Backend::Stag)
        throw TypeError("CrossPairing: only structured grids are supported");
    const bool primal_left = left_->cells().complex == Complex::Primal;
    const SpacePtr& primal = primal_left ? left_ : right_;
    const SpacePtr& dual = primal_left ? right_ : left_;
    auto ops = detail::collocation_operators(primal, dual, options, nullptr, detail::CollocationOperators::Pairing);
    // With the metric on the dual side the star is symmetric in the pairing
    // without the wall points: the natural data are not paired.
    const int n = M.dimension();
    const bool dual_side = options.sparse_source(primal->type().degree, n) == Complex::Dual;
    if (ops->pairing_boundary().any && !dual_side)
        boundary_ = std::make_shared<const detail::GalerkinBoundary>(ops->pairing_boundary());
    const std::string tag = std::to_string(options.effective_order());
    matrix_ = std::make_shared<const detail::CollocationMatrix>(primal, dual, ops, false, "colloc" + tag + "_cross");
    transpose_ = std::make_shared<const detail::CollocationMatrix>(dual, primal, ops, true, "colloc" + tag + "_crossT");
    signs_ = TopologicalPairing::signs(*left_);
}

std::shared_ptr<const CrossPairing> CrossPairing::create(SpacePtr space, int order)
{
    if (!space) throw Error("CrossPairing::create: null space");
    return std::shared_ptr<const CrossPairing>(new CrossPairing(std::move(space), order));
}

std::shared_ptr<const CrossPairing> CrossPairing::create(SpacePtr space, const HodgeOptions& options)
{
    if (!space) throw Error("CrossPairing::create: null space");
    if (options.scheme == HodgeScheme::Galerkin && options.galerkin_variant == GalerkinVariant::CrossPaired)
        return create(std::move(space), options.effective_order());
    if (options.scheme == HodgeScheme::Collocation && options.collocation_variant == CollocationVariant::CrossPaired) {
        if (options.effective_order() != 4 && options.effective_order() != 6)
            throw TypeError("CrossPairing: the order of the collocation scheme must be 4 or 6, not " +
                            std::to_string(options.effective_order()));
        return std::shared_ptr<const CrossPairing>(new CrossPairing(std::move(space), options));
    }
    throw TypeError("CrossPairing: the options must be a cross-paired star (GalerkinVariant::CrossPaired or "
                    "CollocationVariant::CrossPaired)");
}

CrossPairing::~CrossPairing() { VecDestroy(&signs_); }

const SpacePtr& CrossPairing::left() const noexcept { return left_; }

const SpacePtr& CrossPairing::right() const noexcept { return right_; }

const OpPtr& CrossPairing::matrix() const noexcept { return matrix_; }

Scalar CrossPairing::operator()(const Form& alpha, const Form& beta) const
{
    if (!alpha.space().same_type_as(*left_) || !beta.space().same_type_as(*right_))
        throw TypeError("CrossPairing: forms do not match the paired spaces");
    // sum_i s_i (P a)_i b~_i = sum_j s_j a_j (P^T b~)_j (the signs are
    // constant on each block of P), with the wall columns of P^T applied to
    // the natural data of b~.
    const bool primal_left = left_->cells().complex == Complex::Primal;
    const Form& a = primal_left ? alpha : beta;
    const Form& b = primal_left ? beta : alpha;
    Form z = (*transpose_)(b);
    if (boundary_ && b.has_boundary_values())
        detail::apply_galerkin_boundary(*boundary_, b.local_vec(), z.global_vec());
    Vec t;
    DECLIB_PETSC(VecDuplicate(a.global_vec(), &t));
    DECLIB_PETSC(VecPointwiseMult(t, signs_, a.global_vec()));
    Scalar r;
    const PetscErrorCode ierr = VecDot(t, z.global_vec(), &r);
    VecDestroy(&t);
    if (ierr) detail::throw_petsc(ierr, "VecDot", __FILE__, __LINE__);
    return r;
}

// ----------------------------------------------------------------- inner product

InnerProduct::InnerProduct(SpacePtr space, const HodgeOptions& scheme) : space_(std::move(space))
{
    detail::require_domain_space(*space_, "InnerProduct", "BoundaryInnerProduct", true);
    // The numbers of a global space: the Euclidean inner product.
    mass_ = space_->is_global() ? identity(space_) : detail::mass_star(space_, scheme, nullptr, "InnerProduct");
    signs_ = TopologicalPairing::signs(*space_);
}

std::shared_ptr<const InnerProduct> InnerProduct::create(SpacePtr space, const HodgeOptions& scheme)
{
    if (!space) throw Error("InnerProduct::create: null space");
    return std::shared_ptr<const InnerProduct>(new InnerProduct(std::move(space), scheme));
}

InnerProduct::~InnerProduct() { VecDestroy(&signs_); }

const SpacePtr& InnerProduct::space() const noexcept { return space_; }

const OpPtr& InnerProduct::mass() const noexcept { return mass_; }

Scalar InnerProduct::operator()(const Form& alpha, const Form& beta) const
{
    if (!alpha.space().same_type_as(*space_) || !beta.space().same_type_as(*space_))
        throw TypeError("InnerProduct: forms do not match the space");
    // <alpha, star beta>. The star keeps the bundle and the dual space takes
    // the dual bundle; with the Euclidean fiber metric of the Cartesian frame
    // the two have the same values, so the pairing is taken on raw vectors.
    const Form sb = (*mass_)(beta);
    Vec t;
    DECLIB_PETSC(VecDuplicate(alpha.global_vec(), &t));
    DECLIB_PETSC(VecPointwiseMult(t, signs_, alpha.global_vec()));
    Scalar r;
    const PetscErrorCode ierr = VecDot(t, sb.global_vec(), &r);
    VecDestroy(&t);
    if (ierr) detail::throw_petsc(ierr, "VecDot", __FILE__, __LINE__);
    return r;
}

void InnerProduct::riesz(const Form& c, Form& r) const
{
    if (!r.space().same_type_as(*space_)) throw TypeError("InnerProduct::riesz: the result must be in the space");
    const bool covector = c.space().same_type_as(*space_);
    if (!covector && !c.space().same_type_as(*space_->dual_space()))
        throw TypeError("InnerProduct::riesz: " + to_string(c.type()) + " is neither a covector of " +
                        to_string(space_->type()) + " nor a form of its dual space");
    // M itself carries the pairing signs (s M is the symmetric one): the default Krylov method.
    if (!inverse_mass_) inverse_mass_ = inverse(mass_);
    if (!covector) {
        inverse_mass_->apply(c, r);
        return;
    }
    // g = s c, a dual form with the coefficients of c indexed like those of space().
    Form g = space_->dual_space()->zeros();
    DECLIB_PETSC(VecPointwiseMult(g.global_vec(), signs_, c.global_vec()));
    inverse_mass_->apply(g, r);
}

Form InnerProduct::riesz(const Form& c) const
{
    Form r = space_->zeros();
    riesz(c, r);
    return r;
}

Form riesz(const Form& c, const InnerProduct& inner_product) { return inner_product.riesz(c); }

} // namespace declib
