#include "declib/operators/hodge_star.hpp"

#include <algorithm>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "detail/spaces.hpp"
#include "stag/discrete_geometric.hpp"
#include "stag/galerkin.hpp"
#include "stag/hodge_high_order.hpp"
#include "stag/hodge_sbp_tables.hpp"
#include "stag/metric_averaged.hpp"
#include "stag/stencil.hpp"

namespace declib {

namespace {

// Validate a high-order star of order 4 or 6 on `domain`.
void check_high_order(const FormSpace& domain, const HodgeOptions& o, const MaterialPtr& material)
{
    const int order = o.effective_order();
    if (material) throw TypeError("HodgeStar: the high-order scheme does not support a material yet");
    const DiscreteManifold& M = domain.manifold();
    const auto axes = stag::axis_grids(M.geometry());
    if (!axes) throw TypeError("HodgeStar: the high-order scheme needs a rectilinear geometry");
    PetscInt sw = 0;
    DECLIB_PETSC(DMStagGetStencilWidth(domain.dm(), &sw));
    if (o.variant == HighOrderVariant::Sbp) {
        for (int ks = 0; ks < 4; ++ks)
            if (o.sparse_from[static_cast<std::size_t>(ks)] == Complex::Dual)
                throw TypeError("HodgeStar: the SBP high-order star is sparse from the primal complex only "
                                "(sparse_from must not be Complex::Dual)");
        // The edge factor's wall rows reach further than its interior stencil.
        int width = order - 2; // interior radius of the edge factor
        for (int a = 0; a < M.dimension(); ++a) {
            const stag::AxisGrid& g = (*axes)[a];
            if (g.periodic) continue;
            if (g.layout != stag::AxisLayout::UniformPrimal && g.layout != stag::AxisLayout::UniformDual)
                throw TypeError("HodgeStar: the SBP high-order star needs the UniformPrimal or UniformDual layout on "
                                "non-periodic axes");
            const detail::SbpTable st = detail::sbp_table(g.layout, order);
            width = std::max(width, st.radius);
            if (g.N < st.min_cells)
                throw TypeError("HodgeStar: the SBP high-order star of order " + std::to_string(order) +
                                " needs at least " + std::to_string(st.min_cells) +
                                " cells along this non-periodic axis, not " + std::to_string(g.N));
        }
        if (sw < width)
            throw TypeError("HodgeStar: the SBP high-order star of order " + std::to_string(order) +
                            " on this grid needs a topology stencil width of at least " + std::to_string(width) +
                            ", not " + std::to_string(sw));
        return;
    }
    if (sw < order / 2 - 1)
        throw TypeError("HodgeStar: the high-order scheme of order " + std::to_string(order) +
                        " needs a topology stencil width of at least " + std::to_string(order / 2 - 1) + ", not " +
                        std::to_string(sw));
    // The two wall closure blocks of a shifted axis need room for an interior row.
    const int min_cells = order == 4 ? 10 : 12;
    for (int a = 0; a < M.dimension(); ++a)
        if ((*axes)[a].shifted() && (*axes)[a].N < min_cells)
            throw TypeError("HodgeStar: the high-order scheme of order " + std::to_string(order) +
                            " needs at least " + std::to_string(min_cells) +
                            " cells along an axis with a shifted layout, not " + std::to_string((*axes)[a].N));
}

// The proxy a tensor material acts on in the Galerkin star of
// forms of type t (TypeError if it does not apply).
detail::GalerkinProxy galerkin_proxy(const FormType& t, int n, const Material* material)
{
    if (!material || !material->is_tensor()) return detail::GalerkinProxy::None;
    // The pair's straight form has degree k (straight source) or n - k; the
    // reading names the degree whose proxy the tensor acts on.
    const bool straight = t.orientation == Orientation::Straight;
    const int ds = straight ? t.degree : n - t.degree;
    const bool one = material->reading() == FieldKind::OneForm;
    if (ds != (one ? 1 : n - 1))
        throw TypeError("HodgeStar: a tensor read as " + std::string(one ? "a 1-form" : "an (n-1)-form") +
                        " does not apply to the star of " + std::to_string(t.degree) +
                        "-forms of this orientation; use a scalar coefficient");
    // A straight source is the form of the reading; a twisted source is its star.
    return straight == one ? detail::GalerkinProxy::OneForm : detail::GalerkinProxy::Flux;
}

// The matrix of a Galerkin, discrete geometric or metric-averaged star from
// the forms of `from` to the rows of `to` (with the row signs of the star,
// or the plain symmetric positive definite matrix).
Mat cell_scheme_matrix(const FormSpace& from, const FormSpace& to, const HodgeOptions& o, const Material* material,
                       MatType type, bool row_signs, detail::GalerkinBoundary* boundary = nullptr)
{
    const FormType& t = from.type();
    const Geometry& G = from.manifold().geometry();
    const int n = from.manifold().dimension();
    if (o.scheme == HodgeScheme::MetricAveraged)
        return detail::metric_averaged_star(from.dm(), to.dm(), G, from.cells().complex, t.degree, t.bundle.rank(),
                                            material, galerkin_proxy(t, n, material), type, row_signs);
    if (o.scheme == HodgeScheme::DiscreteGeometric) {
        const int q = o.quadrature_points > 0 ? o.quadrature_points : detail::galerkin_default_points(G);
        return detail::discrete_geometric_star(from.dm(), to.dm(), G, from.cells().complex, t.degree, t.bundle.rank(),
                                               q, material, galerkin_proxy(t, n, material), type, row_signs);
    }
    // Galerkin: the basis of degree p = order - 1 (1: Whitney, 3 and 5: MGD).
    const int p = o.effective_order() - 1;
    if (p > 1 && from.cells().complex == Complex::Dual && G.dual_placement() == DualPlacement::Barycentric)
        throw TypeError("HodgeStar: the Galerkin scheme of order " + std::to_string(p + 1) +
                        " needs reference-centre dual vertices for a dual source complex (the dual basis lives on "
                        "the reference dual boxes); use DualPlacement::ReferenceCentre or sparse_from Primal");
    const int q = o.quadrature_points > 0 ? o.quadrature_points : detail::galerkin_default_points(G, p);
    return detail::galerkin_star(from.dm(), to.dm(), G, from.cells().complex, t.degree, t.bundle.rank(), q, p,
                                 material, galerkin_proxy(t, n, material), type, row_signs, boundary);
}

// "4" or "6" for an MGD Galerkin star, "" otherwise (names of operators).
std::string galerkin_order_tag(const HodgeOptions& o)
{
    if (o.scheme != HodgeScheme::Galerkin || o.effective_order() == 2) return "";
    return std::to_string(o.effective_order());
}

// The symmetric positive definite matrix M of a cell-matrix scheme (the star
// without its row signs) from the forms of its domain to the layout of its
// range, so the inverse direction of a pair solves with CG.
class CellMass final : public LinearOperator {
public:
    CellMass(SpacePtr domain, SpacePtr range, const HodgeOptions& o, MaterialPtr material,
             detail::GalerkinBoundary* boundary = nullptr)
        : domain_(std::move(domain)), range_(std::move(range)), options_(o), material_(std::move(material))
    {
        mat_ = cell_scheme_matrix(*domain_, *range_, options_, material_.get(), MATAIJKOKKOS, false, boundary);
    }
    ~CellMass() override { MatDestroy(&mat_); }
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
    Mat assemble(MatType type) const override
    {
        return cell_scheme_matrix(*domain_, *range_, options_, material_.get(), type, false);
    }
    std::string name() const override
    {
        const char* tag = options_.scheme == HodgeScheme::Galerkin             ? "galerkin"
                          : options_.scheme == HodgeScheme::DiscreteGeometric ? "dg"
                                                                              : "ma";
        std::string s = std::string(tag) + galerkin_order_tag(options_) + "_mass" +
                        std::to_string(domain_->type().degree);
        return material_ ? s + "[" + material_->name() + "]" : s;
    }

private:
    SpacePtr domain_, range_;
    HodgeOptions options_;
    MaterialPtr material_;
    Mat mat_ = nullptr;
};

} // namespace

HodgeStar::HodgeStar(SpacePtr domain, HodgeOptions options, MaterialPtr material)
    : domain_(std::move(domain)), options_(options), material_(std::move(material))
{
    detail::require_domain_space(*domain_, "HodgeStar", "BoundaryHodgeStar");
    const FormType& t = domain_->type();
    const DiscreteManifold& M = domain_->manifold();
    const Geometry& G = M.geometry();
    const int n = M.dimension();
    const int order = options_.effective_order();
    if (options_.scheme == HodgeScheme::HighOrder && order != 2 && order != 4 && order != 6)
        throw TypeError("HodgeStar: the order of the high-order scheme must be 2, 4 or 6, not " +
                        std::to_string(order));
    if (options_.scheme == HodgeScheme::Galerkin) {
        if (order != 2 && order != 4 && order != 6)
            throw TypeError("HodgeStar: the order of the Galerkin scheme must be 2, 4 or 6, not " +
                            std::to_string(order));
        if (options_.galerkin_variant == GalerkinVariant::CrossPaired)
            throw TypeError("HodgeStar: the cross-paired Galerkin star is not implemented yet");
    }
    if (options_.is_diagonal() && !G.is_orthogonal())
        throw TypeError("HodgeStar: the Diagonal scheme needs an orthogonal geometry");
    if (M.topology().backend() != Backend::Stag) throw Error("HodgeStar: only structured grids are supported");
    range_ = M.space(n - t.degree, opposite(t.orientation), t.bundle);

    const CellSet from = domain_->cells();
    const CellSet to = range_->cells();
    if (material_ && &material_->geometry() != &G)
        throw TypeError("HodgeStar: the material lives on another geometry");
    const bool galerkin = options_.scheme == HodgeScheme::Galerkin ||
                          options_.scheme == HodgeScheme::DiscreteGeometric ||
                          options_.scheme == HodgeScheme::MetricAveraged;
    const bool high = !options_.is_diagonal() && !galerkin;
    if (material_ && material_->is_full_tensor() && !galerkin)
        throw TypeError("HodgeStar: a full tensor material needs the Galerkin, discrete geometric or "
                        "metric-averaged scheme");
    if (high) check_high_order(*domain_, options_, material_);
    if (high || galerkin) {
        const int ks = from.complex == Complex::Primal ? t.degree : n - t.degree;
        if (options_.sparse_source(ks, n) != from.complex) {
            // The inverse direction: star star = (-1)^{k(n-k)} with the sparse star of the range.
            const int k = t.degree;
            const Scalar sign = (k * (n - k)) % 2 ? -1 : 1;
            KSPOptions ko = options_.inverse_solver;
            // With a material the inverse direction inverts the star of the
            // reciprocal material, so that both directions approximate w star
            // and star_w^{-1} = star_{1/w} as for the diagonal star.
            const MaterialPtr back = material_ ? material_->reciprocal() : nullptr;
            if (galerkin) {
                // The sparse star of the range is D M, with M the symmetric
                // positive definite mass matrix and D = diag(+-1) the
                // pairing signs, so its inverse is M^{-1} D: flip the signs,
                // then solve with M by CG (Jacobi by default; the mass
                // matrix is well conditioned).
                const int r = n - k;
                Form signs = domain_->zeros();
                detail::galerkin_row_signs(domain_->dm(), to.complex, r, t.bundle.rank(), signs.global_vec());
                if (ko.ksp_type.empty()) ko.ksp_type = KSPCG;
                if (ko.pc_type.empty() && !ko.preconditioner) ko.pc_type = PCJACOBI;
                // A dual-sourced Galerkin star reads natural data at walls:
                // keep its boundary columns (without the row signs) so that
                // apply() can use the natural data of the result.
                auto b = std::make_shared<detail::GalerkinBoundary>();
                const OpPtr mass = std::make_shared<const CellMass>(range_, domain_, options_, back, b.get());
                OpPtr d = diagonal(std::move(signs));
                if (b->any) {
                    boundary_ = std::move(b);
                    signs_ = d;
                    inverse_sign_ = sign;
                }
                inverse_ = sign * (inverse(mass, ko) * std::move(d));
                return;
            }
            // The SBP star of primal 0-forms is diagonal, so its inverse
            // (from dual n-forms) is the reciprocal diagonal, applied directly.
            if (options_.scheme == HodgeScheme::HighOrder && options_.variant == HighOrderVariant::Sbp &&
                n - t.degree == 0) {
                auto op = detail::HighOrderStar::build(n, from.complex, t.degree, t.bundle.rank(), order,
                                                       options_.variant, *stag::axis_grids(G));
                op.num = G.measure(to).local_vec();
                op.den = G.measure(from).local_vec();
                high_ = std::make_shared<const detail::HighOrderStar>(std::move(op));
                return;
            }
            // The high-order stencil is a small perturbation of the diagonal
            // star (its condition number stays below 2 after diagonal
            // scaling), so a matrix-free Krylov solve preconditioned by the
            // diagonal star converges in a few iterations and never
            // assembles the stencil.
            // The SBP star's wide wall rows are too far from diagonal for
            // the diagonal star (no convergence for 3-forms on UniformDual
            // at order 6, cubed through the tensor product): precondition
            // with the assembled star itself, whose incomplete factorization
            // (PETSc's default, block Jacobi with ILU in parallel) makes the
            // solve take a few iterations.
            if (!ko.preconditioner)
                ko.preconditioner = options_.variant == HighOrderVariant::Sbp ? HodgeStar::create(range_, options_, back)
                                                                              : HodgeStar::create(range_);
            inverse_ = sign * inverse(HodgeStar::create(range_, options_, back), ko);
            return;
        }
    }
    if (galerkin) {
        auto b = std::make_shared<detail::GalerkinBoundary>();
        galerkin_ = cell_scheme_matrix(*domain_, *range_, options_, material_.get(), MATAIJKOKKOS, true, b.get());
        if (b->any) boundary_ = std::move(b);
        return;
    }

    // Both forms sit on the same primal strata; the star is the ratio of the
    // range cell measure to the domain cell measure, times the high-order
    // stencil for HighOrder.
    if (high) {
        auto op = detail::HighOrderStar::build(n, from.complex, t.degree, t.bundle.rank(), order, options_.variant,
                                               *stag::axis_grids(G));
        op.num = G.measure(to).local_vec();
        op.den = G.measure(from).local_vec();
        high_ = std::make_shared<const detail::HighOrderStar>(std::move(op));
        return;
    }
    auto op = detail::hodge_stencil(n, from.complex, t.degree, t.bundle.rank());
    op.scale_num = G.measure(to).local_vec();
    op.scale_den = G.measure(from).local_vec();
    if (material_) {
        const int ks = from.complex == Complex::Primal ? t.degree : n - t.degree;
        const Complex straight_host = t.orientation == Orientation::Straight ? from.complex : opposite(from.complex);
        const CellField& w = material_->pair_weights(ks, straight_host);
        DM dm;
        DECLIB_PETSC(VecGetDM(op.scale_num, &dm));
        DECLIB_PETSC(VecDuplicate(op.scale_num, &weighted_num_));
        DECLIB_PETSC(VecSetDM(weighted_num_, dm));
        DECLIB_PETSC(VecPointwiseMult(weighted_num_, op.scale_num, w.local_vec()));
        op.scale_num = weighted_num_;
    }
    stencil_ = std::make_shared<const detail::StencilOp>(std::move(op));
}

Mat HodgeStar::assemble_galerkin(MatType type) const
{
    return cell_scheme_matrix(*domain_, *range_, options_, material_.get(), type, true);
}

std::shared_ptr<const HodgeStar> HodgeStar::create(SpacePtr domain, HodgeOptions options, MaterialPtr material)
{
    if (!domain) throw Error("HodgeStar::create: null space");
    return std::shared_ptr<const HodgeStar>(new HodgeStar(std::move(domain), options, std::move(material)));
}

HodgeStar::~HodgeStar()
{
    VecDestroy(&weighted_num_);
    MatDestroy(&galerkin_);
}

HodgeScheme HodgeStar::scheme() const noexcept { return options_.scheme; }

const SpacePtr& HodgeStar::domain() const noexcept { return domain_; }

const SpacePtr& HodgeStar::range() const noexcept { return range_; }

void HodgeStar::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    if (inverse_) {
        if (boundary_ && y.has_boundary_values()) {
            // The sparse star S of the range reads the natural data g of y:
            // S y = D M y + D B g = sign x, so y = inverse(x - sign D B g).
            Form bg = domain_->zeros();
            detail::apply_galerkin_boundary(*boundary_, y.local_vec(), bg.global_vec());
            Form xs = x.copy();
            xs.axpy(-inverse_sign_, (*signs_)(bg));
            inverse_->apply(xs, y);
            return;
        }
        inverse_->apply(x, y);
        return;
    }
    if (high_) {
        high_->apply(x, y);
        return;
    }
    if (galerkin_) {
        DECLIB_PETSC(MatMult(galerkin_, x.global_vec(), y.global_vec()));
        // Columns that read natural boundary data (dual sources at walls).
        if (boundary_ && x.has_boundary_values())
            detail::apply_galerkin_boundary(*boundary_, x.local_vec(), y.global_vec());
        return;
    }
    stencil_->apply(x, y);
}

void HodgeStar::apply_transpose(const Form& y, Form& x) const
{
    if (inverse_) {
        inverse_->apply_transpose(y, x);
        return;
    }
    if (galerkin_) {
        DECLIB_PETSC(MatMultTranspose(galerkin_, y.global_vec(), x.global_vec()));
        return;
    }
    LinearOperator::apply_transpose(y, x);
}

Mat HodgeStar::assemble(MatType type) const
{
    if (inverse_)
        throw TypeError("HodgeStar: " + name() +
                        " is the inverse of a sparse star (a dense matrix) and cannot be assembled");
    if (galerkin_) return assemble_galerkin(type);
    if (high_) return high_->assemble(domain_->dm(), range_->dm(), type);
    return stencil_->assemble(domain_->dm(), range_->dm(), type);
}

OpPtr HodgeStar::mass() const
{
    if (options_.scheme != HodgeScheme::Galerkin && options_.scheme != HodgeScheme::DiscreteGeometric &&
        options_.scheme != HodgeScheme::MetricAveraged)
        throw TypeError("HodgeStar::mass: " + name() +
                        " is not a Galerkin, discrete geometric or metric-averaged star");
    if (!mass_) {
        if (inverse_)
            mass_ = HodgeStar::create(range_, options_, material_ ? material_->reciprocal() : nullptr);
        else
            mass_ = HodgeStar::create(domain_, options_, material_);
    }
    return mass_;
}

bool HodgeStar::is_diagonal() const noexcept { return !inverse_ && options_.is_diagonal(); }

std::string HodgeStar::name() const
{
    std::string s = "star" + std::to_string(domain_->type().degree);
    if (options_.scheme == HodgeScheme::Galerkin)
        s += std::string("_galerkin") + galerkin_order_tag(options_) + (inverse_ ? "_inv" : "");
    else if (options_.scheme == HodgeScheme::DiscreteGeometric)
        s += std::string("_dg") + (inverse_ ? "_inv" : "");
    else if (options_.scheme == HodgeScheme::MetricAveraged)
        s += std::string("_ma") + (inverse_ ? "_inv" : "");
    else if (!options_.is_diagonal())
        s += "_ho" + std::to_string(options_.effective_order()) +
             (options_.variant == HighOrderVariant::Sbp ? "_sbp" : "") + (inverse_ ? "_inv" : "");
    return material_ ? s + "[" + material_->name() + "]" : s;
}

} // namespace declib
