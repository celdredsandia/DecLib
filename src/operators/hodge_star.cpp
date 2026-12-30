// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "declib/operators/hodge_star.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <span>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/mass_options.hpp"
#include "detail/diagonal.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "stag/pull_back.hpp"
#include "detail/spaces.hpp"
#include "operators/collocation_pairing.hpp"
#include "operators/cross_matrix.hpp"
#include "stag/collocation.hpp"
#include "stag/discrete_geometric.hpp"
#include "stag/cross_pairing.hpp"
#include "ir/matrix.hpp"
#include "stag/galerkin.hpp"
#include "stag/tensor_solve.hpp"
#include "stag/hodge_high_order.hpp"
#include "stag/hodge_sbp_tables.hpp"
#include "stag/metric_averaged.hpp"
#include "stag/reference_grid.hpp"
#include "stag/stencil.hpp"
#include "stag/boundary.hpp"
#include "forms/boundary_writer.hpp"

namespace declib {

namespace {

// The natural-data part of the transpose of wall columns B that read the
// natural data of the domain (the owned values of x are already set): the
// cells outside the domain of x get B^T y, a covector's data.
void boundary_columns_transpose(const detail::GalerkinBoundary& b, const Form& y, Form& x)
{
    x.clear_exterior_values();
    Vec xl = x.local_vec();
    stag::detail::outside_scale(x.space().dm(), xl, 0);
    detail::apply_galerkin_boundary_transpose(b, y.global_vec(), xl);
    detail::FormBoundaryWriter::mark_covector(x);
}

// Validate a high-order star of order 4 or 6 on `domain`.
void check_high_order(const FormSpace& domain, const HodgeOptions& o, const MaterialPtr& material)
{
    const int order = o.effective_order();
    if (material) throw TypeError("HodgeStar: the high-order scheme does not support a material yet");
    const DiscreteManifold& M = domain.manifold();
    auto axes = stag::axis_grids(M.geometry());
    if (!axes) {
        // Mapped geometries: the Sbp star on orthogonal maps only. A symmetric
        // Pam or Full star with the varying metric factor is at most second
        // order on any non-uniform map (see the docs), and Sbp needs the
        // diagonal metric of an orthogonal map to stay positive.
        axes = stag::reference_axis_grids(M.geometry());
        if (!axes) throw TypeError("HodgeStar: the high-order scheme needs a rectilinear or structured mapped geometry");
        if (o.variant != HighOrderVariant::Sbp)
            throw TypeError("HodgeStar: on a mapped geometry the high-order scheme needs HighOrderVariant::Sbp (the Pam "
                            "and Full stars need a rectilinear geometry)");
        if (!M.geometry().is_orthogonal())
            throw TypeError("HodgeStar: the SBP high-order star needs a rectilinear geometry or an orthogonal map");
    }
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

// The sparse high-order star from `domain` to `range`: the tensor-product
// stencil on rectilinear geometries, the assembled Sbp star with the Lame
// coefficients of the map on orthogonal mapped ones (check_high_order() has
// accepted the options).
std::shared_ptr<const detail::HighOrderStar> high_order_star(const FormSpace& domain, const FormSpace& range,
                                                             const HodgeOptions& o)
{
    const Geometry& G = domain.manifold().geometry();
    const FormType& t = domain.type();
    const int n = domain.manifold().dimension();
    const CellSet from = domain.cells(), to = range.cells();
    if (const auto axes = stag::axis_grids(G)) {
        auto op = detail::HighOrderStar::build(n, from.complex, t.degree, t.bundle.rank(), o.effective_order(),
                                               o.variant, *axes);
        op.num = G.measure(to).local_vec();
        op.den = G.measure(from).local_vec();
        return std::make_shared<const detail::HighOrderStar>(std::move(op));
    }
    const auto& mg = dynamic_cast<const MappedGeometry&>(G);
    const detail::LameFunction lame = [&mg, n](std::span<const Real> xi, std::span<Real> L) {
        std::vector<Real> J(xi.size() * static_cast<std::size_t>(n));
        stag::grid_jacobian(mg, xi, J);
        const std::size_t P = xi.size() / static_cast<std::size_t>(n);
        for (std::size_t p = 0; p < P; ++p)
            for (int a = 0; a < n; ++a) {
                Real s = 0;
                for (int i = 0; i < n; ++i) {
                    const Real v = J[p * static_cast<std::size_t>(n * n) + static_cast<std::size_t>(i * n + a)];
                    s += v * v;
                }
                L[p * static_cast<std::size_t>(n) + static_cast<std::size_t>(a)] = std::sqrt(s);
            }
    };
    auto op = detail::HighOrderStar::build_sbp_metric(n, from.complex, t.degree, t.bundle.rank(), o.effective_order(),
                                                      *stag::reference_axis_grids(G), lame, domain.dm(), range.dm());
    return std::make_shared<const detail::HighOrderStar>(std::move(op));
}

// The proxy a tensor material acts on in the star of forms of type t.
detail::GalerkinProxy galerkin_proxy(const FormType& t, int n, const Material* material)
{
    return detail::material_proxy(t.degree, t.orientation == Orientation::Straight, n, material);
}

// The matrix of a Galerkin, discrete geometric or metric-averaged star from
// the forms of `from` to the rows of `to` (with the row signs of the star,
// or the plain symmetric positive definite matrix). `natural_walls`: the
// order-2 Galerkin basis reads natural data at walls (detail::galerkin_star()).
Mat cell_scheme_matrix(const FormSpace& from, const FormSpace& to, const HodgeOptions& o, const Material* material,
                       MatType type, bool row_signs, detail::GalerkinBoundary* boundary = nullptr,
                       bool natural_walls = false, detail::GalerkinMassKernel* kernel = nullptr)
{
    const FormType& t = from.type();
    const Geometry& G = from.manifold().geometry();
    const int n = from.manifold().dimension();
    if (o.scheme == HodgeScheme::Collocation)
        return detail::collocation_star(from.dm(), to.dm(), G, t.degree, t.bundle.rank(), o.effective_order(),
                                        o.metric_stencil, material, galerkin_proxy(t, n, material), type, row_signs);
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
                                 material, galerkin_proxy(t, n, material), type, row_signs, boundary, natural_walls,
                                 kernel);
}

// "4" or "6" for an MGD Galerkin star or a collocation star, "" otherwise (names of operators).
std::string galerkin_order_tag(const HodgeOptions& o)
{
    if (o.scheme == HodgeScheme::Collocation) return std::to_string(o.effective_order());
    if (o.scheme != HodgeScheme::Galerkin || o.effective_order() == 2) return "";
    return std::to_string(o.effective_order());
}

// The symmetric positive definite matrix M of a cell-matrix scheme (the star
// without its row signs) from the forms of its domain to the layout of its
// range, so the inverse direction of a pair solves with CG.
class CellMass final : public LinearOperator {
public:
    CellMass(SpacePtr domain, SpacePtr range, const HodgeOptions& o, MaterialPtr material,
             detail::GalerkinBoundary* boundary = nullptr, bool natural_walls = false)
        : domain_(std::move(domain)), range_(std::move(range)), options_(o), material_(std::move(material)),
          natural_walls_(natural_walls)
    {
        mat_ = cell_scheme_matrix(*domain_, *range_, options_, material_.get(), MATAIJKOKKOS, false, boundary,
                                  natural_walls_);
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
        // A copy of the matrix already built (a Krylov inverse assembles its
        // operator for the preconditioner), converted to `type`.
        Mat A = nullptr;
        DECLIB_PETSC(MatConvert(mat_, type, MAT_INITIAL_MATRIX, &A));
        return A;
    }
    // The diagonal of the matrix, as a form of the range space.
    Form diagonal_form() const
    {
        Form d = range_->zeros();
        DECLIB_PETSC(MatGetDiagonal(mat_, d.global_vec()));
        return d;
    }
    std::string name() const override
    {
        const char* tag = options_.scheme == HodgeScheme::Galerkin             ? "galerkin"
                          : options_.scheme == HodgeScheme::DiscreteGeometric ? "dg"
                          : options_.scheme == HodgeScheme::Collocation       ? "colloc"
                                                                              : "ma";
        std::string s = std::string(tag) + galerkin_order_tag(options_) + "_mass" +
                        std::to_string(domain_->type().degree);
        return material_ ? s + "[" + material_->name() + "]" : s;
    }

private:
    SpacePtr domain_, range_;
    HodgeOptions options_;
    MaterialPtr material_;
    bool natural_walls_ = false;
    Mat mat_ = nullptr;
};

// The Galerkin mass matrix applied matrix free (HodgeOptions::matrix_free):
// D M (row_signs) or M from the forms of `domain` to the layout of `range`,
// by the sum-factorization kernel of detail::GalerkinMassKernel.
class KernelMass final : public LinearOperator {
public:
    KernelMass(SpacePtr domain, SpacePtr range, const HodgeOptions& o, MaterialPtr material, bool row_signs,
               detail::GalerkinBoundary* boundary, bool natural_walls)
        : domain_(std::move(domain)), range_(std::move(range)), options_(o), material_(std::move(material)),
          row_signs_(row_signs), natural_walls_(natural_walls)
    {
        (void)cell_scheme_matrix(*domain_, *range_, options_, material_.get(), MATAIJKOKKOS, row_signs_, boundary,
                                 natural_walls_, &kernel_);
    }
    const SpacePtr& domain() const noexcept override { return domain_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        run(x, y, false);
    }
    void apply_transpose(const Form& y, Form& x) const override { run(y, x, true); }
    Mat assemble(MatType type) const override
    {
        return cell_scheme_matrix(*domain_, *range_, options_, material_.get(), type, row_signs_, nullptr,
                                  natural_walls_);
    }
    // The diagonal of the operator, as a form of the range space.
    Form diagonal_form() const
    {
        DM dm = range_->dm();
        Vec loc;
        DECLIB_PETSC(DMGetLocalVector(dm, &loc));
        DECLIB_PETSC(VecSet(loc, 0));
        Kokkos::View<PetscScalar*, MemSpace> v;
        DECLIB_PETSC(VecGetKokkosView(loc, &v));
        kernel_.diagonal(v);
        DECLIB_PETSC(VecRestoreKokkosView(loc, &v));
        Form d = range_->zeros();
        DECLIB_PETSC(DMLocalToGlobal(dm, loc, ADD_VALUES, d.global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(dm, &loc));
        return d;
    }
    std::string name() const override
    {
        std::string s = "galerkin" + galerkin_order_tag(options_) + "_mass" + std::to_string(domain_->type().degree) +
                        "_mf";
        return material_ ? s + "[" + material_->name() + "]" : s;
    }

private:
    // out = S in (transpose: S^T), with in a form of the source side.
    void run(const Form& in, Form& out, bool transpose) const
    {
        DM odm = out.space().dm();
        Vec loc;
        DECLIB_PETSC(DMGetLocalVector(odm, &loc));
        DECLIB_PETSC(VecSet(loc, 0));
        Kokkos::View<const PetscScalar*, MemSpace> iv;
        Kokkos::View<PetscScalar*, MemSpace> ov;
        DECLIB_PETSC(VecGetKokkosView(in.local_vec(), &iv));
        DECLIB_PETSC(VecGetKokkosView(loc, &ov));
        kernel_.apply(iv, ov, transpose);
        DECLIB_PETSC(VecRestoreKokkosView(in.local_vec(), &iv));
        DECLIB_PETSC(VecRestoreKokkosView(loc, &ov));
        DECLIB_PETSC(VecSet(out.global_vec(), 0));
        DECLIB_PETSC(DMLocalToGlobal(odm, loc, ADD_VALUES, out.global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(odm, &loc));
    }

    SpacePtr domain_, range_;
    HodgeOptions options_;
    MaterialPtr material_;
    bool row_signs_ = true, natural_walls_ = false;
    detail::GalerkinMassKernel kernel_;
};

// A diagonal matrix between two spaces of the same layout (the two sides of
// a Galerkin mass matrix): y = d .* x, the Jacobi preconditioner of
// KernelMass.
class SidesDiagonal final : public LinearOperator {
public:
    SidesDiagonal(SpacePtr domain, Form d) : domain_(std::move(domain)), d_(std::move(d)) {}
    const SpacePtr& domain() const noexcept override { return domain_; }
    const SpacePtr& range() const noexcept override { return d_.space_ptr(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(VecPointwiseMult(y.global_vec(), d_.global_vec(), x.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        DECLIB_PETSC(VecPointwiseMult(x.global_vec(), d_.global_vec(), y.global_vec()));
    }
    Mat assemble(MatType type) const override { return detail::assemble_diagonal(d_.global_vec(), type); }
    bool is_diagonal() const noexcept override { return true; }
    std::string name() const override { return "diag"; }

private:
    SpacePtr domain_;
    Form d_;
};

// True when every axis of the geometry is periodic (no natural data).
bool all_periodic(const Geometry& G, int n)
{
    auto grids = stag::axis_grids(G);
    if (!grids) grids = stag::reference_axis_grids(G);
    if (!grids) return false;
    for (int a = 0; a < n; ++a)
        if (!(*grids)[a].periodic) return false;
    return true;
}

HodgeOptions mass_variant(HodgeOptions o)
{
    o.galerkin_variant = GalerkinVariant::Mass;
    o.collocation_variant = CollocationVariant::Mass;
    return o;
}

} // namespace

HodgeStar::HodgeStar(SpacePtr domain, HodgeOptions options, MaterialPtr material, bool natural_walls)
    : domain_(std::move(domain)), options_(options), material_(std::move(material)), natural_walls_(natural_walls)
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
    }
    if (options_.matrix_free && options_.scheme != HodgeScheme::Galerkin)
        throw TypeError("HodgeStar: matrix_free applies to the Galerkin scheme only");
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
                          options_.scheme == HodgeScheme::MetricAveraged ||
                          options_.scheme == HodgeScheme::Collocation;
    if (options_.scheme == HodgeScheme::Collocation) detail::check_collocation(domain_->dm(), G, order);
    const bool high = !options_.is_diagonal() && !galerkin;
    // A full tensor couples the axes; the diagonal star takes it where it is
    // diagonal along the grid lines (checked by Material::pair_weights()).
    if (material_ && material_->is_full_tensor() && high)
        throw TypeError("HodgeStar: a full tensor material needs the Diagonal, Galerkin, discrete geometric or "
                        "metric-averaged scheme");
    if (options_.is_cross_paired()) {
        build_cross_paired();
        return;
    }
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
                // then solve with M by CG (the mass matrix is well
                // conditioned).
                const int r = n - k;
                Form signs = domain_->zeros();
                detail::galerkin_row_signs(domain_->dm(), to.complex, r, t.bundle.rank(), signs.global_vec());
                // On a rectilinear grid without a material, on one rank and
                // with the default inverse solver, M is the tensor product
                // of 1D matrices per stratum: solve exactly, axis by axis.
                const bool default_solver = detail::default_inverse_solver(options_.inverse_solver);
                OpPtr solve;
                if (default_solver && !material_ && stag::axis_grids(G))
                    solve = tensor_mass_solve(domain_, range_, r, to.complex, {});
                // Otherwise the default preconditioner of a Galerkin mass
                // matrix is the tensor product of the reference grid, scaled
                // to its diagonal.
                std::shared_ptr<const detail::TensorSolve> near;
                if (!solve && default_solver) near = tensor_mass_solve(domain_, range_, r, to.complex, {});
                if (ko.ksp_type.empty()) ko.ksp_type = KSPCG;
                if (ko.pc_type.empty() && !ko.preconditioner && !ko.approximate_inverse && !near) ko.pc_type = PCJACOBI;
                // A dual-sourced Galerkin star reads natural data at walls:
                // keep its boundary columns (without the row signs) so that
                // apply() can use the natural data of the result.
                auto b = std::make_shared<detail::GalerkinBoundary>();
                OpPtr d = diagonal(std::move(signs));
                if (options_.scheme == HodgeScheme::Collocation) {
                    // The mass matrix applied factored, Jacobi from its
                    // diagonal (unless the options name a preconditioner).
                    // Metric on the dual side: M~ of the dual forms of the
                    // range, whose primal-side material is that of this star,
                    // with the data part of the range's natural data.
                    const bool dual_side = to.complex == Complex::Dual;
                    auto ops = dual_side ? detail::collocation_operators(domain_, range_, options_, material_.get(),
                                                                         detail::CollocationOperators::MassOnly,
                                                                         Complex::Dual)
                                         : detail::collocation_operators(range_, domain_, options_, back.get(),
                                                                         detail::CollocationOperators::MassOnly);
                    if (dual_side && ops->mass_boundary().any) *b = ops->mass_boundary();
                    const auto mass = std::make_shared<const detail::CollocationMass>(
                        range_, domain_, std::move(ops), false,
                        "colloc" + galerkin_order_tag(options_) + "_mass" + std::to_string(r),
                        dual_side ? material_ : back);
                    if (!ko.preconditioner && (options_.inverse_solver.pc_type.empty() ||
                                               options_.inverse_solver.pc_type == PCJACOBI))
                        ko.preconditioner = mass->diagonal_part();
                    solve = inverse(mass, ko);
                } else if (!solve || (to.complex == Complex::Dual && !all_periodic(G, n))) {
                    if (options_.matrix_free) {
                        // CG on the kernel, Jacobi with its diagonal.
                        auto mass =
                            std::make_shared<const KernelMass>(range_, domain_, options_, back, false, b.get(), natural_walls_);
                        if (!solve) {
                            if (near)
                                ko.approximate_inverse =
                                    std::make_shared<const detail::ScaledTensorSolve>(near, mass->diagonal_form());
                            else if (!ko.preconditioner && ko.pc_type == PCJACOBI)
                                ko.preconditioner = std::make_shared<const SidesDiagonal>(range_, mass->diagonal_form());
                            solve = inverse(mass, ko);
                        }
                    } else {
                        const auto mass =
                            std::make_shared<const CellMass>(range_, domain_, options_, back, b.get(), natural_walls_);
                        if (near)
                            ko.approximate_inverse =
                                std::make_shared<const detail::ScaledTensorSolve>(near, mass->diagonal_form());
                        if (!solve) solve = inverse(mass, ko);
                    }
                }
                if (b->any) {
                    boundary_ = std::move(b);
                    signs_ = d;
                    inverse_sign_ = sign;
                }
                inverse_ = sign * (std::move(solve) * std::move(d));
                return;
            }
            // The SBP star of primal 0-forms is diagonal, so its inverse
            // (from dual n-forms) is the reciprocal diagonal, applied directly.
            if (options_.scheme == HodgeScheme::HighOrder && options_.variant == HighOrderVariant::Sbp &&
                n - t.degree == 0) {
                high_ = high_order_star(*domain_, *range_, options_);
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
    if (options_.scheme == HodgeScheme::Collocation) {
        if (from.complex == Complex::Dual) {
            // Metric on the dual side: (-1)^{k(n-k)} s M~ from the dual
            // forms, with the primal-side material 1/w.
            const MaterialPtr back = material_ ? material_->reciprocal() : nullptr;
            collocation_ = std::make_shared<const detail::CollocationMass>(
                domain_, range_,
                detail::collocation_operators(range_, domain_, options_, back.get(),
                                              detail::CollocationOperators::MassOnly, Complex::Dual),
                true, name(), back);
            return;
        }
        collocation_ = std::make_shared<const detail::CollocationMass>(
            domain_, range_,
            detail::collocation_operators(domain_, range_, options_, material_.get(),
                                          detail::CollocationOperators::MassOnly),
            true, name());
        return;
    }
    if (galerkin) {
        auto b = std::make_shared<detail::GalerkinBoundary>();
        if (options_.matrix_free)
            galerkin_mf_ =
                std::make_shared<const KernelMass>(domain_, range_, options_, material_, true, b.get(), natural_walls_);
        else
            galerkin_ = cell_scheme_matrix(*domain_, *range_, options_, material_.get(), MATAIJKOKKOS, true, b.get(),
                                           natural_walls_);
        if (b->any) boundary_ = std::move(b);
        return;
    }

    // Both forms sit on the same primal strata; the star is the ratio of the
    // range cell measure to the domain cell measure, times the high-order
    // stencil for HighOrder.
    if (high) {
        high_ = high_order_star(*domain_, *range_, options_);
        return;
    }
    auto op = detail::hodge_stencil(n, from.complex, t.degree, t.bundle.rank());
    // The factor of every cell, computed once: the measure of the range
    // cell, times the pair weight of a material, over that of the domain cell.
    Vec num = G.measure(to).local_vec();
    Vec den = G.measure(from).local_vec();
    Vec weights = nullptr;
    if (material_) {
        const int ks = from.complex == Complex::Primal ? t.degree : n - t.degree;
        const Complex straight_host = t.orientation == Orientation::Straight ? from.complex : opposite(from.complex);
        weights = material_->pair_weights(ks, straight_host).local_vec();
    }
    DM dm;
    DECLIB_PETSC(VecGetDM(num, &dm));
    DECLIB_PETSC(VecDuplicate(num, &scale_));
    DECLIB_PETSC(VecSetDM(scale_, dm));
    {
        PetscInt size;
        const PetscScalar *a, *b, *w = nullptr;
        PetscScalar* s;
        DECLIB_PETSC(VecGetLocalSize(num, &size));
        DECLIB_PETSC(VecGetArrayRead(num, &a));
        DECLIB_PETSC(VecGetArrayRead(den, &b));
        if (weights) DECLIB_PETSC(VecGetArrayRead(weights, &w));
        DECLIB_PETSC(VecGetArrayWrite(scale_, &s));
        // Entries without a cell (outside the domain) have no measure and are not read.
        for (PetscInt i = 0; i < size; ++i) s[i] = b[i] != PetscScalar(0) ? (w ? a[i] * w[i] : a[i]) / b[i] : 0;
        DECLIB_PETSC(VecRestoreArrayWrite(scale_, &s));
        if (weights) DECLIB_PETSC(VecRestoreArrayRead(weights, &w));
        DECLIB_PETSC(VecRestoreArrayRead(den, &b));
        DECLIB_PETSC(VecRestoreArrayRead(num, &a));
    }
    op.scale = scale_;
    stencil_ = std::make_shared<const detail::StencilOp>(std::move(op));
}

// The cross-paired star from the Mass star of the side that carries the
// metric (S, HodgeOptions::sparse_from) and the cross pairing P:
//   S primal: forward  y = P^{-T} (D M x - P_wall^T g(y)),  inverse y = (D M)^{-1} (P^T x + P_wall^T g(x));
//   S dual:   forward  y = P^{-1} (D~ M~ x),                inverse y = (D~ M~)^{-1} (P x)
// (the inverse Mass stars carry the sign (-1)^{k(n-k)} and, on the dual
// side, read the natural data of their result).
void HodgeStar::build_cross_paired()
{
    const FormType& t = domain_->type();
    const DiscreteManifold& M = domain_->manifold();
    const int n = M.dimension();
    const int p = options_.effective_order() - 1;
    const bool collocation = options_.scheme == HodgeScheme::Collocation;
    if (!collocation && p > 1 && M.geometry().dual_placement() == DualPlacement::Barycentric)
        throw TypeError("HodgeStar: the cross-paired Galerkin star of order " + std::to_string(p + 1) +
                        " needs reference-centre dual vertices (the dual basis lives on the reference dual boxes)");
    const Complex from = domain_->cells().complex;
    const int ks = from == Complex::Primal ? t.degree : n - t.degree;
    const Complex S = options_.sparse_source(ks, n);
    const bool forward = S == from;
    const SpacePtr& primal = from == Complex::Primal ? domain_ : range_;
    const SpacePtr& dual = from == Complex::Primal ? range_ : domain_;
    // The Mass star of this direction (sparse forward, its inverse otherwise),
    // with the natural-data wall functions of the cross pairing also at order
    // 2 (the Galerkin star of order 2 merges them), so that both use the same
    // dual basis. The flag only concerns the Galerkin basis.
    // The forward collocation star and its Mass star share one set of
    // operators (the metric is read once): build them with both parts first.
    std::shared_ptr<const detail::CollocationOperators> shared_ops;
    // The material of the primal-side reading: that of this star from
    // primal forms, its reciprocal from dual ones.
    const MaterialPtr primal_material =
        from == Complex::Primal ? material_ : (material_ ? material_->reciprocal() : nullptr);
    if (collocation && forward)
        shared_ops = detail::collocation_operators(
            primal, dual, options_, primal_material.get(),
            detail::CollocationOperators::Forward | detail::CollocationOperators::Mass, S);
    cross_mass_ = std::shared_ptr<const HodgeStar>(new HodgeStar(domain_, mass_variant(options_), material_, true));
    if (collocation && S == Complex::Dual) {
        // Metric on the dual side. Forward (from dual forms):
        // x = (-1)^{k(n-k)} prod_a h_a S_int,a^{-1} E^T T~ G~ y, reading the
        // natural data of y. Inverse: y = (D~ M~)^{-1} P x, reading those of
        // its result (the Mass star of the primal forms).
        const std::string tag = std::to_string(options_.effective_order());
        if (forward) {
            cross_x_inv_ = std::make_shared<const detail::CollocationDualForward>(
                domain_, range_, std::move(shared_ops), "colloc" + tag + "_dual_forward", primal_material);
            cross_mode_ = 3;
            return;
        }
        // P x as a vector on the primal space (the inverse Mass star reads it there).
        cross_x_ = std::make_shared<const detail::CollocationMatrix>(
            primal, primal,
            detail::collocation_operators(primal, dual, options_, nullptr, detail::CollocationOperators::Pairing),
            false, "colloc" + tag + "_cross");
        cross_mode_ = 4;
        return;
    }
    if (collocation) {
        // Metric on the primal side. Forward: y = s prod_b h_b S~_b^{-1} T G x,
        // which writes the natural data of y at the walls. Inverse:
        // y = (D M)^{-1} (P^T x + P_wall^T g(x)), reading the natural data of x.
        const std::string tag = std::to_string(options_.effective_order());
        if (forward) {
            cross_x_inv_ = std::make_shared<const detail::CollocationForward>(domain_, range_, std::move(shared_ops),
                                                                               "colloc" + tag + "_forward");
            cross_mode_ = 1;
            return;
        }
        auto ops =
            detail::collocation_operators(primal, dual, options_, nullptr, detail::CollocationOperators::Pairing);
        if (ops->pairing_boundary().any)
            cross_boundary_ = std::make_shared<const detail::GalerkinBoundary>(ops->pairing_boundary());
        cross_x_ = std::make_shared<const detail::CollocationMatrix>(dual, dual, std::move(ops), true,
                                                                      "colloc" + tag + "_crossT");
        cross_mode_ = 2;
        return;
    }
    KSPOptions ko = options_.inverse_solver;
    if (ko.ksp_type.empty()) ko.ksp_type = KSPGMRES;
    if (ko.pc_type.empty() && !ko.preconditioner) ko.pc_type = PCJACOBI;
    if (S == Complex::Primal) {
        auto b = std::make_shared<detail::GalerkinBoundary>();
        cross_x_ = std::make_shared<const detail::CrossMatrix>(dual, dual, ks, p, true, b.get());
        if (b->any) cross_boundary_ = std::move(b);
        cross_mode_ = forward ? 1 : 2;
    } else {
        cross_x_ = std::make_shared<const detail::CrossMatrix>(primal, primal, ks, p, false);
        cross_mode_ = forward ? 3 : 4;
    }
    if (forward) {
        cross_x_inv_ = tensor_cross_inverse(ks, S == Complex::Primal);
        if (!cross_x_inv_) cross_x_inv_ = inverse(cross_x_, ko);
    }
}

// The inverse of the tensor-product Galerkin mass matrix (without row
// signs) of r-forms on `source`, from the layout of `rows` to that of
// `cols`: the matrix of the Mass star itself on a rectilinear geometry
// without a material, that of the reference grid on a mapped one. On the
// `essential` faces the rows and columns of the primal cells in the wall are
// reduced to their diagonal. Null for the other schemes and without a
// structured grid.
std::shared_ptr<const detail::TensorSolve> HodgeStar::tensor_mass_solve(const SpacePtr& rows, const SpacePtr& cols,
                                                                        int r, Complex source,
                                                                        const std::vector<BoundaryRegion>& essential) const
{
    const DiscreteManifold& M = domain_->manifold();
    auto grids = stag::axis_grids(M.geometry());
    if (!grids) grids = stag::reference_axis_grids(M.geometry());
    if (options_.scheme != HodgeScheme::Galerkin || !grids) return nullptr;
    const int n = M.dimension();
    const unsigned all = (1u << n) - 1u;
    const int p = options_.effective_order() - 1;
    const bool natural = p > 1 || natural_walls_;
    const int q = options_.quadrature_points > 0 ? options_.quadrature_points
                                                 : detail::galerkin_default_points(M.geometry(), p);
    const bool dual = source == Complex::Dual;
    // The nodes that lie in an essential wall, per axis and side.
    bool fixed[3][2] = {};
    for (const BoundaryRegion& w : essential) {
        if (dual)
            throw TypeError("HodgeStar::mass_approximate_inverse: essential walls need a star that is sparse from the "
                            "primal complex");
        if (!w.label_name().empty())
            throw TypeError("HodgeStar::mass_approximate_inverse: label regions are for unstructured grids");
        if (w.axis() && (*w.axis() < 0 || *w.axis() >= n))
            throw TypeError("HodgeStar::mass_approximate_inverse: axis " + std::to_string(*w.axis()) + " has no boundary face");
        for (int a = 0; a < n; ++a)
            for (int side = 0; side < 2; ++side)
                if (!(*grids)[a].periodic && (!w.axis() || (*w.axis() == a && (w.side() == Side::High) == (side == 1))))
                    fixed[a][side] = true;
    }
    std::shared_ptr<const detail::AxisFactor> f[3][2];
    for (int a = 0; a < n; ++a)
        for (int e = 0; e < 2; ++e) {
            int size = 0;
            auto m = detail::galerkin_axis_matrix((*grids)[a], dual, p, q, natural, e != 0, size);
            for (int side = 0; side < 2 && e == 0; ++side) {
                if (!fixed[a][side]) continue;
                const int w = side == 0 ? 0 : size - 1;
                for (int i = 0; i < size; ++i)
                    if (i != w)
                        m[static_cast<std::size_t>(w) * size + i] = m[static_cast<std::size_t>(i) * size + w] = 0;
            }
            f[a][e] = std::make_shared<const detail::AxisFactor>(size, m);
        }
    std::vector<detail::TensorBlock> blocks;
    for (unsigned A = 0; A <= all; ++A) {
        if (std::popcount(A) != r) continue;
        detail::TensorBlock b;
        b.axes = dual ? (all & ~A) : A;
        for (int a = 0; a < n; ++a) b.factor[static_cast<std::size_t>(a)] = f[a][(A >> a) & 1u];
        blocks.push_back(std::move(b));
    }
    return std::make_shared<const detail::TensorSolve>(rows, cols, std::move(blocks),
                                                      "galerkin" + std::to_string(p + 1) + "_mass_solve");
}

OpPtr HodgeStar::mass_approximate_inverse(const std::vector<BoundaryRegion>& essential) const
{
    if (options_.scheme != HodgeScheme::Galerkin) return nullptr;
    if (inverse_ || cross_mode_) {
        const auto m = mass();
        return dynamic_cast<const HodgeStar&>(*m).mass_approximate_inverse(essential);
    }
    if (!galerkin_ && !galerkin_mf_) return nullptr;
    auto near = tensor_mass_solve(range_, domain_, domain_->type().degree, domain_->cells().complex, essential);
    if (!near) return nullptr;
    Form d = range_->zeros();
    if (galerkin_)
        DECLIB_PETSC(MatGetDiagonal(galerkin_, d.global_vec()));
    else
        d = dynamic_cast<const KernelMass&>(*galerkin_mf_).diagonal_form();
    DECLIB_PETSC(VecAbs(d.global_vec())); // without the row signs
    return std::make_shared<const detail::ScaledTensorSolve>(std::move(near), d);
}

// The exact inverse of the cross pairing as cross_x_ applies it (P^T on
// the dual space with transpose, P on the primal space otherwise), for
// primal ks-cells, as a tensor-product solve with the default inverse
// solver. Null otherwise.
OpPtr HodgeStar::tensor_cross_inverse(int ks, bool transpose) const
{
    const DiscreteManifold& M = domain_->manifold();
    auto grids = stag::axis_grids(M.geometry());
    if (!grids) grids = stag::reference_axis_grids(M.geometry());
    if (!grids || !detail::default_inverse_solver(options_.inverse_solver))
        return nullptr;
    const int n = M.dimension();
    const unsigned all = (1u << n) - 1u;
    const int p = options_.effective_order() - 1;
    std::shared_ptr<const detail::AxisFactor> f[3][2];
    auto tr = [](int m, const std::vector<Real>& a) {
        std::vector<Real> t(a.size());
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                t[static_cast<std::size_t>(j) * m + i] = a[static_cast<std::size_t>(i) * m + j];
        return t;
    };
    try {
        for (int a = 0; a < n; ++a) {
            const detail::AxisCrossDense X = detail::axis_cross_dense((*grids)[a], p);
            f[a][1] = std::make_shared<const detail::AxisFactor>(X.nn, transpose ? tr(X.nn, X.node) : X.node);
            f[a][0] = std::make_shared<const detail::AxisFactor>(X.ne, transpose ? tr(X.ne, X.edge) : X.edge);
        }
    } catch (const Error&) {
        return nullptr; // a 1D factor without a pivot-free leading block: the Krylov solve
    }
    std::vector<detail::TensorBlock> blocks;
    for (unsigned A = 0; A <= all; ++A) {
        if (std::popcount(A) != ks) continue;
        detail::TensorBlock b;
        b.axes = A;
        for (int a = 0; a < n; ++a) b.factor[static_cast<std::size_t>(a)] = f[a][(A >> a) & 1u];
        blocks.push_back(std::move(b));
    }
    const SpacePtr& sp = cross_x_->domain();
    return std::make_shared<const detail::TensorSolve>(cross_x_->range(), sp, std::move(blocks),
                                                      std::string(transpose ? "crossT" : "cross") +
                                                          std::to_string(p + 1) + "_solve");
}

void HodgeStar::apply_cross(const Form& x, Form& y) const
{
    switch (cross_mode_) {
    case 1: {
        if (options_.scheme == HodgeScheme::Collocation) {
            cross_x_inv_->apply(x, y);
            return;
        }
        Form z = (*cross_mass_)(x);
        if (cross_boundary_ && y.has_boundary_values()) {
            Form bg = z.space_ptr()->zeros();
            detail::apply_galerkin_boundary(*cross_boundary_, y.local_vec(), bg.global_vec());
            z.axpy(-1, bg);
        }
        cross_x_inv_->apply(z, y);
        return;
    }
    case 2: {
        Form z = (*cross_x_)(x);
        if (cross_boundary_ && x.has_boundary_values())
            detail::apply_galerkin_boundary(*cross_boundary_, x.local_vec(), z.global_vec());
        cross_mass_->apply(z, y);
        return;
    }
    case 3:
        if (options_.scheme == HodgeScheme::Collocation) {
            cross_x_inv_->apply(x, y);
            return;
        }
        cross_x_inv_->apply((*cross_mass_)(x), y);
        return;
    default: cross_mass_->apply((*cross_x_)(x), y); return;
    }
}

void HodgeStar::apply_transpose_cross(const Form& y, Form& x) const
{
    const bool forward = cross_mode_ == 1 || cross_mode_ == 3;
    if ((cross_mode_ == 1 || cross_mode_ == 3) && options_.scheme == HodgeScheme::Collocation) {
        cross_x_inv_->apply_transpose(y, x);
        return;
    }
    const OpPtr& first = forward ? cross_x_inv_ : cross_mass_;
    const OpPtr& second = forward ? cross_mass_ : cross_x_;
    Form z = first->domain()->zeros();
    first->apply_transpose(y, z);
    second->apply_transpose(z, x);
    // The wall columns of P^T read the natural data of x; forward, the Mass
    // star gives (or clears) the data part itself.
    if (cross_mode_ == 2 && cross_boundary_)
        boundary_columns_transpose(*cross_boundary_, z, x);
    else if (!forward)
        x.clear_data();
}

OpPtr HodgeStar::cross_pairing() const
{
    if (!cross_mode_) throw TypeError("HodgeStar::cross_pairing: " + name() + " is not a cross-paired star");
    if (!cross_pairing_) {
        const bool primal_domain = domain_->cells().complex == Complex::Primal;
        const SpacePtr& primal = primal_domain ? domain_ : range_;
        const SpacePtr& dual = primal_domain ? range_ : domain_;
        const int ks = primal->type().degree;
        if (options_.scheme == HodgeScheme::Collocation)
            cross_pairing_ = std::make_shared<const detail::CollocationMatrix>(
                primal, dual,
                detail::collocation_operators(primal, dual, options_, nullptr, detail::CollocationOperators::Pairing),
                false, "colloc" + std::to_string(options_.effective_order()) + "_cross");
        else
            cross_pairing_ =
                std::make_shared<const detail::CrossMatrix>(primal, dual, ks, options_.effective_order() - 1, false);
    }
    return cross_pairing_;
}

Mat HodgeStar::assemble_galerkin(MatType type) const
{
    return cell_scheme_matrix(*domain_, *range_, options_, material_.get(), type, true, nullptr, natural_walls_);
}

std::shared_ptr<const HodgeStar> detail::mass_star(SpacePtr space, const HodgeOptions& scheme, MaterialPtr material,
                                                   const char* who)
{
    // The Mass star of the side with the metric of a cross-paired star
    // (mass_options()) uses the dual basis of its cross pairing, which reads
    // natural data at walls also at order 2.
    const bool cross = scheme.scheme == HodgeScheme::Galerkin && scheme.galerkin_variant == GalerkinVariant::CrossPaired;
    const HodgeOptions o = mass_options(*space, scheme, who);
    return std::shared_ptr<const HodgeStar>(new HodgeStar(std::move(space), o, std::move(material), cross));
}

std::shared_ptr<const HodgeStar> HodgeStar::create(SpacePtr domain, HodgeOptions options, MaterialPtr material)
{
    if (!domain) throw Error("HodgeStar::create: null space");
    return std::shared_ptr<const HodgeStar>(new HodgeStar(std::move(domain), options, std::move(material)));
}

HodgeStar::~HodgeStar()
{
    VecDestroy(&scale_);
    MatDestroy(&galerkin_);
}

HodgeScheme HodgeStar::scheme() const noexcept { return options_.scheme; }

const SpacePtr& HodgeStar::domain() const noexcept { return domain_; }

const SpacePtr& HodgeStar::range() const noexcept { return range_; }

void HodgeStar::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    if (cross_mode_) {
        apply_cross(x, y);
        return;
    }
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
    if (high_ && high_->matrix) {
        DECLIB_PETSC(MatMult(high_->matrix.get(), x.global_vec(), y.global_vec()));
        return;
    }
    if (collocation_) {
        collocation_->apply(x, y);
        return;
    }
    if (galerkin_mf_) {
        galerkin_mf_->apply(x, y);
        if (boundary_ && x.has_boundary_values())
            detail::apply_galerkin_boundary(*boundary_, x.local_vec(), y.global_vec());
        return;
    }
    if (galerkin_) {
        DECLIB_PETSC(MatMult(galerkin_, x.global_vec(), y.global_vec()));
        // Columns that read natural boundary data (dual sources at walls).
        if (boundary_ && x.has_boundary_values())
            detail::apply_galerkin_boundary(*boundary_, x.local_vec(), y.global_vec());
        return;
    }
    apply_statements(x, y);
}

void HodgeStar::apply_transpose(const Form& y, Form& x) const
{
    if (cross_mode_) {
        apply_transpose_cross(y, x);
        return;
    }
    if (inverse_)
        inverse_->apply_transpose(y, x);
    else if (collocation_)
        collocation_->apply_transpose(y, x);
    else if (galerkin_mf_)
        galerkin_mf_->apply_transpose(y, x);
    else if (galerkin_)
        DECLIB_PETSC(MatMultTranspose(galerkin_, y.global_vec(), x.global_vec()));
    else if (high_ && high_->matrix)
        DECLIB_PETSC(MatMultTranspose(high_->matrix.get(), y.global_vec(), x.global_vec()));
    else
        apply_statements_transpose(y, x);
    // The data part: the transpose of the wall columns that read the natural
    // data of x (the inverse direction reads those of its result instead).
    if (!inverse_ && (galerkin_ || galerkin_mf_) && boundary_)
        boundary_columns_transpose(*boundary_, y, x);
    else if (!(collocation_ && collocation_->reads_boundary_data()))
        x.clear_data(); // the Mass star from dual forms writes its own data part
}

Mat HodgeStar::assemble(MatType type) const
{
    if (cross_mode_)
        throw TypeError("HodgeStar: " + name() +
                        " is a cross-paired star (a solve in each direction) and cannot be assembled; use mass() "
                        "and cross_pairing()");
    if (inverse_)
        throw TypeError("HodgeStar: " + name() +
                        " is the inverse of a sparse star (a dense matrix) and cannot be assembled");
    if (collocation_) return collocation_->assemble(type);
    if (galerkin_ || galerkin_mf_) return assemble_galerkin(type);
    if (high_ && high_->matrix) {
        Mat A;
        DECLIB_PETSC(MatConvert(high_->matrix.get(), type, MAT_INITIAL_MATRIX, &A));
        return A;
    }
    return assemble_statements(type);
}

OpPtr HodgeStar::mass() const
{
    if (options_.scheme != HodgeScheme::Galerkin && options_.scheme != HodgeScheme::DiscreteGeometric &&
        options_.scheme != HodgeScheme::MetricAveraged && options_.scheme != HodgeScheme::Collocation)
        throw TypeError("HodgeStar::mass: " + name() +
                        " is not a Galerkin, discrete geometric, metric-averaged or collocation star");
    if (!mass_ && cross_mode_) {
        // The Mass star of the side with the metric.
        const HodgeOptions m = mass_variant(options_);
        if (cross_mode_ == 1 || cross_mode_ == 3)
            mass_ = cross_mass_; // the forward Mass star, already built
        else
            mass_ = std::shared_ptr<const HodgeStar>(
                new HodgeStar(range_, m, material_ ? material_->reciprocal() : nullptr, true));
    }
    if (!mass_) {
        if (inverse_)
            mass_ = std::shared_ptr<const HodgeStar>(
                new HodgeStar(range_, options_, material_ ? material_->reciprocal() : nullptr, natural_walls_));
        else
            mass_ = std::shared_ptr<const HodgeStar>(new HodgeStar(domain_, options_, material_, natural_walls_));
    }
    return mass_;
}

bool HodgeStar::is_diagonal() const noexcept { return !inverse_ && !cross_mode_ && options_.is_diagonal(); }

bool HodgeStar::reads_boundary_data() const noexcept
{
    switch (cross_mode_) {
    case 0: break;
    case 2: return cross_boundary_ != nullptr; // the wall columns of P^T
    case 4: return false;                      // from primal forms
    case 3:                                    // forward from dual forms
        if (options_.scheme == HodgeScheme::Collocation) return cross_x_inv_->reads_boundary_data();
        return cross_mass_->reads_boundary_data();
    default:                                   // forward: the Mass star of the domain
        return options_.scheme != HodgeScheme::Collocation && cross_mass_->reads_boundary_data();
    }
    if (collocation_) return collocation_->reads_boundary_data();
    return !inverse_ && (galerkin_ || galerkin_mf_) && boundary_;
}

bool HodgeStar::writes_boundary_data() const noexcept
{
    return cross_mode_ == 1 && options_.scheme == HodgeScheme::Collocation;
}

bool HodgeStar::lower_transpose(ir::NodeBuilder& b) const
{
    // The transpose of the high-order star is a tensor product too.
    return high_ && !cross_mode_ && !inverse_ && high_->lower(b, name(), true);
}

bool HodgeStar::lower(ir::NodeBuilder& b) const
{
    // The high-order star applied forward: its tensor-product rows with
    // the per-axis factors as tables (not the assembled star of a mapped
    // geometry). The diagonal star: the sign times the measure ratio (with
    // the pair weight of a material) of each cell. The sparse Galerkin,
    // discrete geometric and metric-averaged stars: the rows of their
    // matrix, with the weights that vary from cell to cell as hoisted
    // coefficient fields, and the wall columns that read natural data read
    // unguarded. The collocation stars are chains of statements
    // (kernel_chain()); Krylov inverses and the Galerkin cross-paired stars,
    // which end in a solve, stay opaque.
    if (cross_mode_ || inverse_) return false;
    if (high_) return high_->lower(b, name());
    if (galerkin_ || galerkin_mf_) {
        if (!rows_tried_) {
            rows_tried_ = true;
            Mat A = galerkin_;
            if (!A) A = cell_scheme_matrix(*domain_, *range_, options_, material_.get(), MATAIJ, true, nullptr,
                                           natural_walls_);
            std::vector<ir::MatrixStencil::OutsideEntry> outside;
            if (boundary_)
                for (std::size_t e = 0; e < boundary_->vals.size(); ++e)
                    outside.push_back({boundary_->rows[e], static_cast<int>(boundary_->cols[e]), boundary_->vals[e]});
            rows_ = ir::MatrixStencil::create(A, range_->dm(), domain_->dm(), domain_->manifold().dimension(),
                                              "weights of " + name(), outside);
            if (A != galerkin_) DECLIB_PETSC(MatDestroy(&A));
        }
        return ir::MatrixStencil::lower(rows_, b);
    }
    if (collocation_) return b.refuse("a factor of the collocation star reaches beyond the ghost layers");
    if (!stencil_) return false;
    return ir::lower_stencil(b, *stencil_, "measure ratio of " + name());
}

std::shared_ptr<const ComposedOperator> HodgeStar::kernel_chain(bool transpose) const
{
    if (inverse_ || options_.scheme != HodgeScheme::Collocation) return nullptr;
    if (cross_mode_ == 1 || cross_mode_ == 3) return cross_x_inv_->kernel_chain(transpose);
    return !cross_mode_ && collocation_ ? collocation_->kernel_chain(transpose) : nullptr;
}

std::string HodgeStar::name() const
{
    std::string s = "star" + std::to_string(domain_->type().degree);
    if (options_.scheme == HodgeScheme::Galerkin && cross_mode_)
        s += std::string("_galerkin") + std::to_string(options_.effective_order()) + "_cross" +
             (cross_mode_ % 2 == 0 ? "_inv" : "");
    else if (options_.scheme == HodgeScheme::Galerkin)
        s += std::string("_galerkin") + galerkin_order_tag(options_) + (inverse_ ? "_inv" : "");
    else if (options_.scheme == HodgeScheme::DiscreteGeometric)
        s += std::string("_dg") + (inverse_ ? "_inv" : "");
    else if (options_.scheme == HodgeScheme::MetricAveraged)
        s += std::string("_ma") + (inverse_ ? "_inv" : "");
    else if (options_.scheme == HodgeScheme::Collocation && cross_mode_)
        s += "_colloc" + std::to_string(options_.effective_order()) + "_cross" + (cross_mode_ % 2 == 0 ? "_inv" : "");
    else if (options_.scheme == HodgeScheme::Collocation)
        s += "_colloc" + std::to_string(options_.effective_order()) + (inverse_ ? "_inv" : "");
    else if (!options_.is_diagonal())
        s += "_ho" + std::to_string(options_.effective_order()) +
             (options_.variant == HighOrderVariant::Sbp ? "_sbp" : "") + (inverse_ ? "_inv" : "");
    return material_ ? s + "[" + material_->name() + "]" : s;
}

Form star_reduction(const SpacePtr& space, const FormFunction& omega, FieldKind kind, const HodgeOptions& options,
                    Quadrature quad)
{
    if (!space) throw Error("star_reduction: null space");
    if (space->is_boundary()) throw TypeError("star_reduction: needs a space of forms on the domain");
    const DiscreteManifold& M = space->manifold();
    const bool sbp = options.scheme == HodgeScheme::HighOrder && options.variant == HighOrderVariant::Sbp &&
                     !options.is_diagonal() && space->cells().complex == Complex::Dual;
    // On an orthogonal map the Sbp reduction integrates the pull-back of the
    // Hodge dual over reference cells (the HodgeStar below checks the map).
    const bool mapped_sbp = sbp && !stag::axis_grids(M.geometry()) && stag::reference_axis_grids(M.geometry());
    if (!stag::axis_grids(M.geometry()) && !mapped_sbp)
        throw TypeError("star_reduction: needs a rectilinear geometry, or the SBP high-order star of a space of dual "
                        "forms on an orthogonal map");
    const FormType& t = space->type();
    const int n = M.dimension(), k = t.degree, r = t.bundle.rank();
    const FormFunction w = components_of(omega, kind, t, n);
    // eta = star^{-1} omega = (-1)^{k(n-k)} star omega, star dx^I = s(I) dx^{I^c}.
    const int src = stag::detail::num_basis(n, k), dst = stag::detail::num_basis(n, n - k);
    const Scalar sign = (k * (n - k)) % 2 ? -1 : 1;
    const auto dual_of = [n, k, r, src, dst, sign](const FormFunction& f) -> FormFunction {
        return [f, n, k, r, src, dst, sign](std::span<const Real> x, std::span<Scalar> out) {
        std::vector<Scalar> in(static_cast<std::size_t>(src * r));
        f(x, in);
        std::fill(out.begin(), out.end(), Scalar(0));
        for (unsigned I = 0; I < (1u << n); ++I) {
            if (std::popcount(I) != k) continue;
            const unsigned C = ((1u << n) - 1u) & ~I;
            const int i = stag::detail::basis_index(I, n), j = stag::detail::basis_index(C, n);
            const Scalar s = sign * Scalar(stag::complement_sign(I, n));
            for (int c = 0; c < r; ++c)
                out[static_cast<std::size_t>(j * r + c)] = s * in[static_cast<std::size_t>(i * r + c)];
        }
        (void)dst;
        };
    };
    const FormFunction eta = dual_of(w);
    const auto forward = HodgeStar::create(M.space(t), options);
    const SpacePtr& P = forward->range();
    const FieldKind pk = n == 2 && n - k == 1 ? FieldKind::OneForm : FieldKind::Components;
    const auto back = HodgeStar::create(P, options);
    Form out = space->zeros();
    if (!sbp) {
        const Form y = (*back)(P->from_function(eta, pk, quad));
        DECLIB_PETSC(VecCopy(y.global_vec(), out.global_vec()));
        return out;
    }
    // Sbp: per axis the partner cells span, S^T Hc applied to point values
    // (walls included) in place of A applied to edge integrals; Hn h times the
    // value at the vertex on the other axes. The sign of each value is that
    // of the star applied to the de Rham map of the unit field (whose
    // magnitude is the product of the vertex factors, as S^T Hc keeps
    // constants).
    const FormFunction ones = [](std::span<const Real>, std::span<Scalar> v) {
        std::fill(v.begin(), v.end(), Scalar(1));
    };
    // The signs on the reference grid when mapped (the pull-back keeps the
    // orientations, a constant physical field does not keep the signs).
    Form unit = space->zeros();
    if (mapped_sbp) {
        const SpacePtr RP = stag::detail::reference_space(*P);
        const Form ru = (*HodgeStar::create(RP, options))(RP->from_function(ones, pk, quad));
        DECLIB_PETSC(VecCopy(ru.global_vec(), unit.global_vec()));
    } else {
        const Form y = (*back)(P->from_function(ones, pk, quad));
        DECLIB_PETSC(VecCopy(y.global_vec(), unit.global_vec()));
    }
    const auto grids = mapped_sbp ? stag::reference_axis_grids(M.geometry()) : stag::axis_grids(M.geometry());
    const auto& G = *grids;
    // The coefficients the weights below read: those of eta on rectilinear
    // grids; on a map those of the dual of the pull-back of omega, as the dual
    // k-cell integral of omega is the reference cell integral of its pull-back
    // (the metric cancels).
    const FormFunction values =
        mapped_sbp ? dual_of(stag::detail::pull_back(w, dynamic_cast<const MappedGeometry&>(M.geometry()), n, k, r))
                   : eta;
    const int order = options.effective_order();
    std::array<stag::detail::LocalLayout, 1> lay{stag::detail::local_layout(space->dm())};
    const auto slots = stag::detail::slots_of(space->dm(), n);
    std::array<detail::SbpPointFactor, 3> pf;
    std::array<detail::SbpFactor, 3> vf;
    for (int a = 0; a < n; ++a) {
        pf[static_cast<std::size_t>(a)] = detail::sbp_point_factor(G[a], order);
        vf[static_cast<std::size_t>(a)] = detail::sbp_factor(G[a], order, false);
    }
    Vec loc, uloc;
    DECLIB_PETSC(DMGetLocalVector(space->dm(), &loc));
    DECLIB_PETSC(DMGetLocalVector(space->dm(), &uloc));
    DECLIB_PETSC(VecSet(loc, 0));
    DECLIB_PETSC(DMGlobalToLocal(space->dm(), unit.global_vec(), INSERT_VALUES, uloc));
    PetscScalar* a;
    const PetscScalar* ua;
    DECLIB_PETSC(VecGetArray(loc, &a));
    DECLIB_PETSC(VecGetArrayRead(uloc, &ua));
    std::vector<Scalar> vals(static_cast<std::size_t>(dst * r));
    std::vector<Real> x(static_cast<std::size_t>(n));
    std::vector<Scalar> acc(static_cast<std::size_t>(r));
    for (unsigned T = 0; T < (1u << n); ++T) {
        if (std::popcount(T) != n - k) continue; // the partner primal cells span T
        const int si = stag::detail::stratum_index(T, n);
        const int comp = stag::detail::basis_index(T, n);
        const auto box = stag::detail::owned_cells(space->dm(), T);
        for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
            for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                for (int ii = box.lo[0]; ii < box.hi[0]; ++ii) {
                    const int idx[3] = {ii, jj, kk};
                    // Per axis: the (coordinate, weight) list.
                    std::array<std::vector<std::pair<Real, Scalar>>, 3> lists;
                    for (int ax = 0; ax < n; ++ax) {
                        const auto u = static_cast<std::size_t>(ax);
                        if ((T >> ax) & 1u)
                            lists[u] = pf[u].points[static_cast<std::size_t>(idx[ax])];
                        else
                            lists[u] = {{G[ax].vertex(idx[ax]), vf[u].w[static_cast<std::size_t>(idx[ax])]}};
                    }
                    std::fill(acc.begin(), acc.end(), Scalar(0));
                    const std::size_t n0 = lists[0].size(), n1 = n > 1 ? lists[1].size() : 1,
                                      n2 = n > 2 ? lists[2].size() : 1;
                    for (std::size_t q2 = 0; q2 < n2; ++q2)
                        for (std::size_t q1 = 0; q1 < n1; ++q1)
                            for (std::size_t q0 = 0; q0 < n0; ++q0) {
                                const std::size_t q[3] = {q0, q1, q2};
                                Scalar w = 1;
                                for (int ax = 0; ax < n; ++ax) {
                                    const auto& e = lists[static_cast<std::size_t>(ax)][q[ax]];
                                    x[static_cast<std::size_t>(ax)] = e.first;
                                    w *= e.second;
                                }
                                values(std::span<const Real>(x), std::span<Scalar>(vals));
                                for (int c = 0; c < r; ++c)
                                    acc[static_cast<std::size_t>(c)] += w * vals[static_cast<std::size_t>(comp * r + c)];
                            }
                    for (int c = 0; c < r; ++c) {
                        const int li = lay[0].index(ii, jj, kk, slots.s[si][c]);
                        a[li] = (ua[li] < 0 ? -1 : 1) * acc[static_cast<std::size_t>(c)];
                    }
                }
    }
    DECLIB_PETSC(VecRestoreArrayRead(uloc, &ua));
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    DECLIB_PETSC(DMLocalToGlobal(space->dm(), loc, INSERT_VALUES, out.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(space->dm(), &uloc));
    DECLIB_PETSC(DMRestoreLocalVector(space->dm(), &loc));
    return out;
}

} // namespace declib
