// The Hodge star, topological pairing and inner product of the boundary.

#include <optional>
#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/forms/boundary_space.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/pairing.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_space_data.hpp"
#include "ir/builder.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "stag/boundary_star.hpp"
#include "stag/collocation.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "stag/hodge_sbp_tables.hpp"

namespace declib {

namespace {

// The boundary space of @p space: itself, or the boundary space of a domain space.
SpacePtr on_boundary(SpacePtr space, const char* who)
{
    if (!space) throw Error(std::string(who) + "::create: null space");
    return space->is_boundary() ? space : space->boundary_space();
}

// @p f as a form of the boundary space @p B: itself, or its boundary values
// when it belongs to the domain space behind @p B.
const Form& boundary_form(const Form& f, const FormSpace& B, std::optional<Form>& tmp, const char* who)
{
    if (f.space().same_type_as(B)) return f;
    if (!f.space().is_boundary() && f.space().same_type_as(*detail::boundary_data(B).domain)) {
        tmp.emplace(f.boundary_values());
        return *tmp;
    }
    throw TypeError(std::string(who) + ": a " + to_string(f.type()) +
                    (f.space().is_boundary() ? " on the boundary" : " on the domain") + " does not match the " +
                    to_string(B.type()) + " on the boundary");
}

// sum_i s_i a_i b_i over all ranks.
Scalar signed_dot(Vec s, Vec a, Vec b)
{
    Vec t;
    DECLIB_PETSC(VecDuplicate(a, &t));
    DECLIB_PETSC(VecPointwiseMult(t, s, a));
    Scalar r;
    const PetscErrorCode ierr = VecDot(t, b, &r);
    VecDestroy(&t);
    if (ierr) detail::throw_petsc(ierr, "VecDot", __FILE__, __LINE__);
    return r;
}

// The tables of the SBP star along every non-periodic axis: a uniform layout
// and enough cells for its two wall blocks.
void check_sbp_boundary(const DiscreteManifold& M, int order)
{
    auto axes = stag::axis_grids(M.geometry());
    if (!axes) {
        axes = stag::reference_axis_grids(M.geometry());
        if (!axes || !M.geometry().is_orthogonal())
            throw TypeError("BoundaryHodgeStar: the SBP high-order star needs a rectilinear geometry or an orthogonal "
                            "map");
    }
    if (order != 4 && order != 6) throw TypeError("BoundaryHodgeStar: the SBP high-order star has order 4 or 6");
    for (int a = 0; a < M.dimension(); ++a) {
        const stag::AxisGrid& g = (*axes)[a];
        if (g.periodic) continue;
        if (g.layout != stag::AxisLayout::UniformPrimal && g.layout != stag::AxisLayout::UniformDual)
            throw TypeError("BoundaryHodgeStar: the SBP high-order star needs the UniformPrimal or UniformDual "
                            "layout on non-periodic axes");
        const detail::SbpTable st = detail::sbp_table(g.layout, order);
        if (g.N < st.min_cells)
            throw TypeError("BoundaryHodgeStar: the SBP high-order star of order " + std::to_string(order) +
                            " needs at least " + std::to_string(st.min_cells) +
                            " cells along each non-periodic axis, not " + std::to_string(g.N));
    }
}

// The Pam and Full stars: a rectilinear grid, with room for the two closure
// blocks of a shifted axis (as the star of the domain).
void check_high_order_boundary(const DiscreteManifold& M, int order)
{
    const auto axes = stag::axis_grids(M.geometry());
    if (!axes) throw TypeError("BoundaryHodgeStar: the Pam and Full high-order stars need a rectilinear geometry");
    if (order != 4 && order != 6) throw TypeError("BoundaryHodgeStar: the high-order star has order 4 or 6");
    const int min_cells = order == 4 ? 10 : 12;
    for (int a = 0; a < M.dimension(); ++a)
        if ((*axes)[a].shifted() && (*axes)[a].N < min_cells)
            throw TypeError("BoundaryHodgeStar: the high-order star of order " + std::to_string(order) +
                            " needs at least " + std::to_string(min_cells) +
                            " cells along an axis with a shifted layout, not " + std::to_string((*axes)[a].N));
}

// @throws TypeError where the boundary space @p B has no star of @p options.
void check_boundary_options(const FormSpace& B, const HodgeOptions& options)
{
    const HodgeScheme scheme = options.scheme;
    const bool sbp = scheme == HodgeScheme::HighOrder && options.variant == HighOrderVariant::Sbp;
    if (scheme != HodgeScheme::Diagonal && scheme != HodgeScheme::Galerkin &&
        scheme != HodgeScheme::DiscreteGeometric && scheme != HodgeScheme::MetricAveraged &&
        scheme != HodgeScheme::HighOrder && scheme != HodgeScheme::Collocation)
        throw TypeError("BoundaryHodgeStar: the scheme must be Diagonal, Galerkin, DiscreteGeometric, "
                        "MetricAveraged, Collocation or HighOrder");
    if (sbp && !options.is_diagonal()) check_sbp_boundary(B.manifold(), options.effective_order());
    if (scheme == HodgeScheme::HighOrder && !sbp && !options.is_diagonal())
        check_high_order_boundary(B.manifold(), options.effective_order());
    if (scheme == HodgeScheme::Collocation) {
        const SpacePtr D = dynamic_cast<const BoundaryFormSpace&>(B).domain_space();
        detail::check_collocation(D->dm(), B.manifold().geometry(), options.effective_order());
    }
    if (scheme == HodgeScheme::Galerkin) {
        const int order = options.effective_order();
        if (order != 2 && order != 4 && order != 6)
            throw TypeError("BoundaryHodgeStar: the Galerkin scheme has order 2, 4 or 6, not " + std::to_string(order));
    }
    if (options.is_diagonal() && !B.manifold().geometry().is_orthogonal())
        throw TypeError("BoundaryHodgeStar: the Diagonal scheme needs an orthogonal geometry");
}

} // namespace

// --------------------------------------------------------------- boundary star

BoundaryHodgeStar::BoundaryHodgeStar(SpacePtr domain, HodgeOptions options)
    : domain_(on_boundary(std::move(domain), "BoundaryHodgeStar")), options_(options)
{
    check_boundary_options(*domain_, options_);
    const DiscreteManifold& M = domain_->manifold();
    const FormType& t = domain_->type();
    const int n = M.dimension();
    range_ = M.boundary_space(n - 1 - t.degree, opposite(t.orientation), t.bundle);
    const auto* B = dynamic_cast<const BoundaryFormSpace*>(domain_.get());
    const int kc = B->cell_dimension();
    const bool primal = domain_->cells().complex == Complex::Primal;
    if (!detail::boundary_star_is_diagonal(options_, n, kc)) {
        if (primal) {
            mass_ = detail::boundary_mass(*domain_, options_, MATAIJKOKKOS);
            return;
        }
        // The opposite direction: (-1)^{k(n-1-k)} times the inverse of the
        // symmetric positive definite star of the primal-hosted range.
        KSPOptions ko = options_.inverse_solver;
        if (ko.ksp_type.empty()) ko.ksp_type = KSPCG;
        if (ko.pc_type.empty() && !ko.preconditioner) ko.pc_type = PCJACOBI;
        const Scalar sign = (kc * (n - 1 - kc)) % 2 ? -1 : 1;
        inverse_ = sign * inverse(BoundaryHodgeStar::create(range_, options_), ko);
        return;
    }
    // Primal to dual: |sigma'| / |sigma|. Dual to primal: (-1)^{k(n-1-k)} |sigma| / |sigma'|.
    DECLIB_PETSC(VecDuplicate(B->primal_measures(), &diagonal_));
    if (primal) {
        DECLIB_PETSC(VecPointwiseDivide(diagonal_, B->dual_measures(), B->primal_measures()));
    } else {
        DECLIB_PETSC(VecPointwiseDivide(diagonal_, B->primal_measures(), B->dual_measures()));
        if ((kc * (n - 1 - kc)) % 2) DECLIB_PETSC(VecScale(diagonal_, -1));
    }
}

BoundaryHodgeStar::~BoundaryHodgeStar()
{
    VecDestroy(&diagonal_);
    MatDestroy(&mass_);
}

std::shared_ptr<const BoundaryHodgeStar> BoundaryHodgeStar::create(SpacePtr domain, HodgeOptions options)
{
    return std::shared_ptr<const BoundaryHodgeStar>(new BoundaryHodgeStar(std::move(domain), options));
}

HodgeScheme BoundaryHodgeStar::scheme() const noexcept { return options_.scheme; }

const SpacePtr& BoundaryHodgeStar::domain() const noexcept { return domain_; }

const SpacePtr& BoundaryHodgeStar::range() const noexcept { return range_; }

void BoundaryHodgeStar::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    if (inverse_) {
        inverse_->apply(x, y);
        return;
    }
    if (mass_) {
        DECLIB_PETSC(MatMult(mass_, x.global_vec(), y.global_vec()));
        return;
    }
    DECLIB_PETSC(VecPointwiseMult(y.global_vec(), diagonal_, x.global_vec()));
}

void BoundaryHodgeStar::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    if (inverse_) {
        inverse_->apply_transpose(y, x);
        return;
    }
    if (mass_) {
        DECLIB_PETSC(MatMultTranspose(mass_, y.global_vec(), x.global_vec()));
        return;
    }
    DECLIB_PETSC(VecPointwiseMult(x.global_vec(), diagonal_, y.global_vec()));
}

Mat BoundaryHodgeStar::assemble(MatType type) const
{
    if (inverse_)
        throw TypeError("BoundaryHodgeStar: " + name() +
                        " is the inverse of a sparse boundary star (a dense matrix) and cannot be assembled");
    if (mass_) return detail::boundary_mass(*domain_, options_, type);
    return detail::diagonal_matrix(*range_, diagonal_, type);
}

bool BoundaryHodgeStar::lower(ir::NodeBuilder& b) const
{
    if (inverse_ || mass_) return b.refuse("a boundary star with a matrix of several entries per row");
    return ir::lower_boundary_diagonal(b, domain_, diagonal_, "|sigma'| / |sigma| of the boundary cells");
}

std::string BoundaryHodgeStar::name() const
{
    std::string s = "star_boundary" + std::to_string(domain_->type().degree);
    switch (options_.scheme) {
    case HodgeScheme::Galerkin:
        s += "_galerkin";
        if (options_.effective_order() > 2) s += std::to_string(options_.effective_order());
        break;
    case HodgeScheme::DiscreteGeometric: s += "_dg"; break;
    case HodgeScheme::MetricAveraged: s += "_ma"; break;
    case HodgeScheme::Collocation: s += "_colloc" + std::to_string(options_.effective_order()); break;
    case HodgeScheme::HighOrder:
        if (!options_.is_diagonal()) {
            s += "_ho" + std::to_string(options_.effective_order());
            s += options_.variant == HighOrderVariant::Sbp   ? "_sbp"
                 : options_.variant == HighOrderVariant::Pam ? "_pam"
                                                             : "_full";
        }
        break;
    default: break;
    }
    return inverse_ ? s + "_inv" : s;
}

Form natural_load(const SpacePtr& space, const BoundaryRegion& region, const FormFunction& omega, FieldKind kind,
                  const HodgeOptions& options, Quadrature quad)
{
    if (!space) throw Error("natural_load: null space");
    if (space->is_boundary() || space->cells().complex != Complex::Primal)
        throw TypeError("natural_load: needs a space of forms on the domain hosted on the primal complex, got a " +
                        to_string(space->type()));
    if (!region.label_name().empty()) throw TypeError("natural_load: label regions are for unstructured grids");
    const DiscreteManifold& M = space->manifold();
    const int n = M.dimension();
    const FormType& t = space->type();
    const SpacePtr B = space->boundary_space(); // throws for n-forms
    check_boundary_options(*B, options);
    const FormType data{n - 1 - t.degree, opposite(t.orientation), t.bundle};
    const FormFunction components = components_of(omega, kind, data, n);
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetBoundaryTypes(space->dm(), &bt[0], &bt[1], &bt[2]));
    if (region.axis() && (*region.axis() < 0 || *region.axis() >= n || bt[*region.axis()] == DM_BOUNDARY_PERIODIC))
        throw TypeError("natural_load: axis " + std::to_string(*region.axis()) + " has no boundary face");
    Form g = B->zeros();
    for (int axis = 0; axis < n; ++axis)
        for (bool high : {false, true}) {
            if (bt[axis] == DM_BOUNDARY_PERIODIC) continue;
            if (region.axis() && (axis != *region.axis() || high != (region.side() == Side::High))) continue;
            detail::add_natural_load(*B, options, {axis, high}, components, quad, g.global_vec());
        }
    Form load = space->zeros();
    detail::extend_into(g, load);
    return load;
}

// ------------------------------------------------------------ boundary pairing

BoundaryTopologicalPairing::BoundaryTopologicalPairing(SpacePtr space)
    : left_(on_boundary(std::move(space), "BoundaryTopologicalPairing"))
{
    right_ = left_->dual_space();
    signs_ = TopologicalPairing::signs(*left_);
}

BoundaryTopologicalPairing::~BoundaryTopologicalPairing() { VecDestroy(&signs_); }

std::shared_ptr<const BoundaryTopologicalPairing> BoundaryTopologicalPairing::create(SpacePtr space)
{
    return std::shared_ptr<const BoundaryTopologicalPairing>(new BoundaryTopologicalPairing(std::move(space)));
}

const SpacePtr& BoundaryTopologicalPairing::left() const noexcept { return left_; }

const SpacePtr& BoundaryTopologicalPairing::right() const noexcept { return right_; }

Scalar BoundaryTopologicalPairing::operator()(const Form& alpha, const Form& beta) const
{
    std::optional<Form> ta, tb;
    const Form& a = boundary_form(alpha, *left_, ta, "BoundaryTopologicalPairing");
    const Form& b = boundary_form(beta, *right_, tb, "BoundaryTopologicalPairing");
    return signed_dot(signs_, a.global_vec(), b.global_vec());
}

// ------------------------------------------------------ boundary inner product

BoundaryInnerProduct::BoundaryInnerProduct(SpacePtr space, const HodgeOptions& options)
    : space_(on_boundary(std::move(space), "BoundaryInnerProduct"))
{
    mass_ = BoundaryHodgeStar::create(space_, options);
    signs_ = TopologicalPairing::signs(*space_);
}

BoundaryInnerProduct::~BoundaryInnerProduct() { VecDestroy(&signs_); }

std::shared_ptr<const BoundaryInnerProduct> BoundaryInnerProduct::create(SpacePtr space, HodgeOptions options)
{
    return std::shared_ptr<const BoundaryInnerProduct>(new BoundaryInnerProduct(std::move(space), options));
}

const SpacePtr& BoundaryInnerProduct::space() const noexcept { return space_; }

const OpPtr& BoundaryInnerProduct::mass() const noexcept { return mass_; }

Scalar BoundaryInnerProduct::operator()(const Form& alpha, const Form& beta) const
{
    std::optional<Form> ta, tb;
    const Form& a = boundary_form(alpha, *space_, ta, "BoundaryInnerProduct");
    const Form& b = boundary_form(beta, *space_, tb, "BoundaryInnerProduct");
    // <a, star b>. The star keeps the bundle and the dual space takes the
    // dual bundle; with the Euclidean fiber metric of the Cartesian frame the
    // two have the same values, so the pairing is taken on raw vectors.
    const Form sb = (*mass_)(b);
    return signed_dot(signs_, a.global_vec(), sb.global_vec());
}

} // namespace declib
