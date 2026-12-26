#include "declib/operators/derived.hpp"

#include <algorithm>
#include <bit>
#include <map>
#include <memory>
#include <cmath>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/essential.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/flux_limiter.hpp"
#include "declib/operators/pairing.hpp"
#include "declib/operators/pointwise.hpp"
#include "declib/operators/velocity_gradient.hpp"
#include "declib/operators/wall_flux.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "stag/moments.hpp"
#include "detail/mass_options.hpp"
#include "detail/petsc.hpp"
#include "stag/interior.hpp"
#include "stag/boundary.hpp"
#include "stag/stencil.hpp"
#include "operators/frozen_extrusion.hpp"
#include "operators/limiter_cells.hpp"
#include "operators/node_helpers.hpp"
#include "ir/builder.hpp"
#include "ir/matrix.hpp"

namespace declib {

namespace {

// d on scalar and trivial bundles, d^nabla on the others.
OpPtr derivative(const SpacePtr& space)
{
    if (space->type().bundle.is_trivial()) return ExteriorDerivative::create(space);
    return CovariantExteriorDerivative::create(space);
}

// True if @p space lives on a grid with a non-periodic axis.
bool has_open_axis(const FormSpace& space)
{
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetBoundaryTypes(space.dm(), &bt[0], &bt[1], &bt[2]));
    for (int a = 0; a < space.manifold().dimension(); ++a)
        if (bt[a] != DM_BOUNDARY_PERIODIC) return true;
    return false;
}

// The fiber term of L_X on forms valued in the tangent or cotangent bundle,
// in the global Cartesian frame: y_sigma = -G_sigma x_sigma for vectors and
// y_sigma = G_sigma^T x_sigma for covectors, with G_sigma = grad X at the
// center of sigma (G^a_b = d_b X^a). Holds X by reference and reassembles
// when X changes.
class FiberTerm final : public LinearOperator {
public:
    FiberTerm(const Form& X, SpacePtr space)
        : X_(&X), space_(std::move(space)), grad_(VelocityGradient::create(X.space_ptr(), space_)), G_(grad_->range())
    {
        cotangent_ = space_->type().bundle.kind() == BundleKind::Cotangent;
    }
    const SpacePtr& domain() const noexcept override { return space_; }
    const SpacePtr& range() const noexcept override { return space_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMult(cached_matrix(), x.global_vec(), y.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMultTranspose(cached_matrix(), y.global_vec(), x.global_vec()));
    }
    Mat assemble(MatType type) const override
    {
        namespace sd = stag::detail;
        grad_->apply(*X_, G_);
        const int n = space_->manifold().dimension();
        DM vdm = space_->dm(), gdm = G_.space().dm();
        const auto vl = sd::local_layout(vdm), gl = sd::local_layout(gdm);
        const auto vs = sd::slots_of(vdm, n), gs = sd::slots_of(gdm, n);
        const int k = space_->type().degree;
        const int storage = space_->cells().complex == Complex::Primal ? k : n - k;
        const PetscScalar* g = nullptr;
        Vec gloc = G_.local_vec();
        DECLIB_PETSC(VecGetArrayRead(gloc, &g));
        std::vector<PetscInt> ri, ci;
        std::vector<PetscScalar> v;
        for (unsigned T = 0; T < (1u << n); ++T) {
            if (std::popcount(T) != storage) continue;
            const int s = sd::stratum_index(T, n);
            const auto box = sd::owned_cells(vdm, T);
            for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
                for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                    for (int ii = box.lo[0]; ii < box.hi[0]; ++ii)
                        for (int a = 0; a < n; ++a)
                            for (int b = 0; b < n; ++b) {
                                // Vectors: -d_b X^a; covectors: d_a X^b.
                                const int comp = cotangent_ ? b * n + a : a * n + b;
                                const Scalar Gab = g[gl.index(ii, jj, kk, gs.s[s][comp])];
                                ri.push_back(vl.index(ii, jj, kk, vs.s[s][a]));
                                ci.push_back(vl.index(ii, jj, kk, vs.s[s][b]));
                                v.push_back(cotangent_ ? Gab : -Gab);
                            }
        }
        DECLIB_PETSC(VecRestoreArrayRead(gloc, &g));
        return detail::assemble_coo_local(vdm, vdm, ri, ci, v, type);
    }
    std::string name() const override { return cotangent_ ? "-(grad X)^T" : "grad X"; }
    // y[s, a] = sum_b (+-) G[s, comp](p) x[s, b](p), with the rows of G = grad X computed from the values of X
    // (a coefficient field, followed as X changes) by the velocity gradient's stencil rows.
    bool lower(ir::NodeBuilder& b) const override
    {
        const ir::MatrixStencil* S = grad_->stencil();
        if (!S || b.inputs() != 1) return false;
        ir::Program& p = b.program();
        const int n = space_->manifold().dimension();
        const int x = b.input(0);
        const int xf =
            p.add_coefficient(X_->global_vec(), X_->space().dm(), false, "the vector field of the fiber term");
        std::map<std::pair<unsigned, int>, ir::Ref> G;
        for (const auto& r : S->rows())
            G[{r.stratum, r.component}] = S->sum(p, r, xf, [&](const ir::MatrixStencil::Term& t) {
                return p.read(xf, t.stratum, t.component, t.offset);
            });
        const ir::Field& out = b.field(b.output());
        if (out.ncomp != n) return false;
        for (unsigned T = 0; T < 8; ++T) {
            if (!((out.strata >> T) & 1u)) continue;
            for (int a = 0; a < n; ++a) {
                ir::Ref y = -1;
                for (int c = 0; c < n; ++c) {
                    // Vectors: -d_c X^a; covectors: d_a X^c.
                    const int comp = cotangent_ ? c * n + a : a * n + c;
                    const auto it = G.find({T, comp});
                    if (it == G.end() || it->second < 0) continue;
                    const ir::Ref t = p.multiply(it->second, p.read(x, T, c));
                    y = y < 0 ? t : p.add(y, t);
                }
                if (y < 0) y = p.constant(0);
                b.assign(T, a, cotangent_ ? y : p.negate(y));
            }
        }
        return true;
    }

protected:
    PetscObjectState cache_key() const override { return X_->state(); }

private:
    const Form* X_;
    SpacePtr space_;
    std::shared_ptr<const VelocityGradient> grad_;
    mutable Form G_;
    bool cotangent_ = false;
};

// The fiber term for @p space, or null when L_X acts componentwise.
// @throws TypeError for bundles without a natural Lie derivative.
OpPtr fiber_term(const Form& X, const SpacePtr& space, const char* who)
{
    switch (space->type().bundle.kind()) {
    case BundleKind::Scalar:
    case BundleKind::Trivial: return nullptr;
    case BundleKind::Tangent:
    case BundleKind::Cotangent: return std::make_shared<const FiberTerm>(X, space);
    case BundleKind::Custom: break;
    }
    throw TypeError(std::string(who) + ": the Lie derivative of forms valued in a custom bundle is not defined; "
                                       "only scalar, trivial, tangent and cotangent bundles have one");
}

} // namespace

namespace {

// The linear part of a star that writes the natural data of its result (the
// forward cross-paired collocation star): inside a composition the next
// operator would read those data, a channel that apply_transpose() and
// assemble() do not have. Intermediate forms of the compositions below carry
// zero natural data, as with every other star; data enter as explicit terms.
class WithoutNaturalData final : public LinearOperator {
public:
    explicit WithoutNaturalData(OpPtr op) : op_(std::move(op)) {}
    const SpacePtr& domain() const noexcept override { return op_->domain(); }
    const SpacePtr& range() const noexcept override { return op_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        op_->apply(x, y);
        y.clear_boundary_values();
    }
    void apply_transpose(const Form& y, Form& x) const override { op_->apply_transpose(y, x); }
    Mat assemble(MatType type) const override { return op_->assemble(type); }
    PetscObjectState cache_key() const override { return op_->cache_key(); }
    std::string name() const override { return op_->name(); }

private:
    OpPtr op_;
};

OpPtr linear_part(const OpPtr& star, const HodgeOptions&)
{
    return star->writes_boundary_data() ? std::make_shared<const WithoutNaturalData>(star) : star;
}

} // namespace

OpPtr codifferential(SpacePtr space, const MaterialSet& materials, const HodgeOptions& scheme)
{
    if (!space) throw Error("codifferential: null space");
    const int n = space->manifold().dimension();
    const int k = space->type().degree;
    if (k < 1) throw TypeError("codifferential: needs a k-form with k >= 1");
    // delta_w = (-1)^(n(k+1)+1) star_{1/w_{k-1}} d star_{w_k}
    const MaterialPtr lower = materials[k - 1];
    const HodgeOptions stars = detail::codifferential_options(*space, scheme);
    const OpPtr s1 = HodgeStar::create(space, stars, materials[k]);
    const OpPtr d = derivative(s1->range());
    const OpPtr s2 =
        linear_part(HodgeStar::create(d->range(), stars, lower ? lower->reciprocal() : nullptr), stars);
    const Scalar sign = ((n * (k + 1) + 1) % 2 == 0) ? Scalar(1) : Scalar(-1);
    return sign * (s2 * (d * linear_part(s1, stars)));
}

OpPtr codifferential(SpacePtr space, const HodgeOptions& scheme)
{
    return codifferential(std::move(space), MaterialSet{}, scheme);
}

OpPtr hodge_laplacian(SpacePtr space, const MaterialSet& materials, const HodgeOptions& scheme)
{
    if (!space) throw Error("hodge_laplacian: null space");
    const int n = space->manifold().dimension();
    const int k = space->type().degree;
    OpPtr dd, dd2;
    if (k < n) {
        const OpPtr d = derivative(space);
        dd = codifferential(d->range(), materials, scheme) * d;
    }
    if (k > 0) {
        OpPtr delta = codifferential(space, materials, scheme);
        // Relative complex: delta u is a (k-1)-form that vanishes on the
        // essential faces, so its boundary dofs there are zeroed. Otherwise
        // the zero dual boundary data would impose tr *u = 0 through delta u.
        const auto conditions = space->essential_conditions();
        if (!conditions.empty()) {
            std::vector<BoundaryRegion> regions;
            for (const auto& c : conditions) regions.push_back(c.region);
            delta = boundary_projection(delta->range(), regions) * delta;
        }
        dd2 = derivative(delta->range()) * delta;
    }
    if (dd && dd2) return dd2 + dd;
    return dd ? dd : dd2;
}

OpPtr hodge_laplacian(SpacePtr space, const HodgeOptions& scheme)
{
    return hodge_laplacian(std::move(space), MaterialSet{}, scheme);
}

namespace {

// Natural data on the extended dual boundary cells of an intermediate form:
// one function per region.
struct DualData {
    BoundaryRegion region;
    FormFunction function;
    FieldKind kind;
};

// d applied to the form of `space` that holds `data` on its boundary cells
// and zeros elsewhere: the constant part of d on a form with that data, as
// an expression node; empty without data.
// The data are reduced as the stars of `scheme` read them (norm-weighted for
// the Sbp variant, see Form::set_boundary_values).
Expr data_term(const OpPtr& d, const std::vector<DualData>& data, const char* name, const HodgeOptions& scheme)
{
    if (data.empty()) return {};
    Form z = d->domain()->zeros();
    for (const auto& c : data) z.set_boundary_values(c.region, c.function, c.kind, scheme);
    return Expr::constant((*d)(z), name);
}

// delta_w x with the data of *_w x, as in codifferential(SpacePtr, ...).
Expr codifferential_with(const Expr& x, const MaterialSet& materials, const HodgeOptions& scheme,
                         const std::vector<DualData>& star_data)
{
    const SpacePtr& space = x.space();
    const int n = space->manifold().dimension();
    const int k = space->type().degree;
    if (k < 1) throw TypeError("codifferential: needs a k-form with k >= 1");
    const MaterialPtr lower = materials[k - 1];
    const HodgeOptions stars = detail::codifferential_options(*space, scheme);
    const OpPtr s1 = linear_part(HodgeStar::create(space, stars, materials[k]), stars);
    const OpPtr d = derivative(s1->range());
    const OpPtr s2 =
        linear_part(HodgeStar::create(d->range(), stars, lower ? lower->reciprocal() : nullptr), stars);
    const Scalar sign = ((n * (k + 1) + 1) % 2 == 0) ? Scalar(1) : Scalar(-1);
    Expr inner = (*d)((*s1)(x));
    if (Expr c = data_term(d, star_data, "d lift(tr *u)", scheme)) inner = inner + c;
    return sign * (*s2)(inner);
}

bool hosted_on_primal(const SpacePtr& space, const char* who)
{
    if (space->is_boundary()) throw TypeError(std::string(who) + ": needs a space of forms on the domain");
    return space->cells().complex == Complex::Primal;
}

std::vector<DualData> star_data(const SpacePtr& space, bool derivative_data)
{
    std::vector<DualData> out;
    if (!hosted_on_primal(space, "codifferential")) return out;
    for (const auto& c : space->natural_conditions()) {
        const auto& f = derivative_data ? c.star_derivative_value : c.star_value;
        if (f) out.push_back({c.region, *f, derivative_data ? c.star_derivative_kind : c.star_kind});
    }
    return out;
}

// g_sigma: the essential codifferential values on the (k-1)-dofs of the
// essential regions, zero elsewhere; null when no condition has one.
std::optional<Form> essential_codifferential_values(const FormSpace& V, const SpacePtr& low)
{
    bool any = false;
    for (const auto& c : V.essential_conditions()) any = any || c.codifferential_value.has_value();
    if (!any) return std::nullopt;
    Form g = low->zeros();
    for (const auto& c : V.essential_conditions()) {
        IS is = low->boundary_indices(c.region);
        if (c.codifferential_value) {
            Form gf = low->from_function(*c.codifferential_value, c.codifferential_kind);
            Vec sub;
            DECLIB_PETSC(VecGetSubVector(gf.global_vec(), is, &sub));
            DECLIB_PETSC(VecISCopy(g.global_vec(), is, SCATTER_FORWARD, sub));
            DECLIB_PETSC(VecRestoreSubVector(gf.global_vec(), is, &sub));
        } else {
            DECLIB_PETSC(VecISSet(g.global_vec(), is, 0));
        }
        DECLIB_PETSC(ISDestroy(&is));
    }
    return g;
}

} // namespace

Expr codifferential(const Expr& u, const MaterialSet& materials, const HodgeOptions& scheme)
{
    if (!u) throw TypeError("codifferential: empty expression");
    return codifferential_with(u, materials, scheme, star_data(u.space(), false));
}

HodgeLaplacianTerms hodge_laplacian_terms(const Expr& u, const MaterialSet& materials, const HodgeOptions& scheme)
{
    if (!u) throw TypeError("hodge_laplacian: empty expression");
    const SpacePtr& V = u.space();
    const bool primal = hosted_on_primal(V, "hodge_laplacian");
    const int n = V->manifold().dimension();
    const int k = V->type().degree;
    HodgeLaplacianTerms t;
    if (k > 0) {
        t.codifferential = codifferential(u, materials, scheme);
        Expr sigma = t.codifferential;
        const SpacePtr low = sigma.space();
        const OpPtr d = derivative(low);
        const auto conditions = V->essential_conditions();
        if (primal && !conditions.empty()) {
            // Relative complex: delta u takes the prescribed values on the
            // essential faces (zero unless codifferential_value says otherwise).
            std::vector<BoundaryRegion> regions;
            for (const auto& c : conditions) regions.push_back(c.region);
            sigma = (*boundary_projection(low, regions))(sigma);
            if (auto g = essential_codifferential_values(*V, low))
                sigma = sigma + Expr::constant(std::move(*g), "tr delta u");
        }
        t.derivative_of_codifferential = (*d)(sigma);
        if (!primal) {
            std::vector<DualData> data;
            for (const auto& c : V->natural_conditions())
                if (c.codifferential_value) data.push_back({c.region, *c.codifferential_value, c.codifferential_kind});
            if (Expr c = data_term(d, data, "d lift(tr delta u)", scheme))
                t.derivative_of_codifferential = t.derivative_of_codifferential + c;
        }
    }
    if (k < n) {
        const Expr du = (*derivative(V))(u);
        t.codifferential_of_derivative = codifferential_with(du, materials, scheme, star_data(V, true));
    }
    return t;
}

Expr hodge_laplacian(const Expr& u, const MaterialSet& materials, const HodgeOptions& scheme)
{
    const HodgeLaplacianTerms t = hodge_laplacian_terms(u, materials, scheme);
    if (t.derivative_of_codifferential && t.codifferential_of_derivative)
        return t.derivative_of_codifferential + t.codifferential_of_derivative;
    return t.derivative_of_codifferential ? t.derivative_of_codifferential : t.codifferential_of_derivative;
}

OpPtr mass(SpacePtr space, const HodgeOptions& scheme)
{
    if (!space) throw Error("mass: null space");
    return detail::mass_star(std::move(space), scheme, nullptr, "mass");
}

OpPtr mass(SpacePtr space, const MaterialSet& materials, const HodgeOptions& scheme)
{
    if (!space) throw Error("mass: null space");
    const int k = space->type().degree;
    return detail::mass_star(std::move(space), scheme, materials[k], "mass");
}

OpPtr lie_derivative(const Form& X, SpacePtr space, std::shared_ptr<const InteriorScheme> scheme)
{
    if (!space || !scheme) throw Error("lie_derivative: null argument");
    if (!scheme->is_linear_in_form())
        throw TypeError("lie_derivative: with scheme " + scheme->name() +
                        " the Lie derivative is not linear in the form; use LieDerivative");
    const int n = space->manifold().dimension();
    const int k = space->type().degree;
    OpPtr di, id;
    if (k >= 1) {
        // d i_X
        const OpPtr ix = InteriorProduct::create(X.space_ptr(), space, scheme)->fix_left(X);
        di = derivative(ix->range()) * ix;
    }
    if (k < n) {
        // i_X d
        const OpPtr d = derivative(space);
        id = InteriorProduct::create(X.space_ptr(), d->range(), scheme)->fix_left(X) * d;
    }
    const OpPtr f = fiber_term(X, space, "lie_derivative");
    OpPtr L = di && id ? di + id : (di ? di : id);
    return f ? L + f : L;
}

// ----------------------------------------------------------------- LieDerivative

namespace {

// True if @p space is hosted on the primal complex of a grid with a
// non-periodic axis: some of its cells of degree < n lie in the boundary.
bool has_wall_cells(const FormSpace& space)
{
    return space.cells().complex == Complex::Primal && space.type().degree < space.manifold().dimension() &&
           has_open_axis(space);
}

// What d reads on the cells of a primal-hosted form that lie in the
// boundary, when it derives exterior values: the values of the form itself,
// or zero (the part linear in the exterior values).
enum class WallValues { Own, Zero };

// Exterior values of d alpha from those of alpha: d of the de Rham
// projection is the projection of d omega, cell by cell, wherever the
// faces of a cell are in the ghost layers. The cells of a primal-hosted
// form in the boundary are degrees of freedom, so d reads their own values
// and not the data's: a wall value that differs from the data makes a jump
// between the wall and the first cells outside, which the flow carries away.
// From the data alone the wall value would drop out of L_X alpha, and data
// that disagree with it would never enter.
void derive_exterior(const Form& alpha, Form& da, WallValues walls = WallValues::Own)
{
    if (!alpha.has_exterior_values()) {
        da.clear_exterior_values();
        return;
    }
    const FormSpace& s = alpha.space();
    const FormType& t = s.type();
    const auto S = detail::exterior_derivative_stencil(s.manifold().dimension(), s.cells().complex, t.degree,
                                                       t.bundle.rank());
    if (!has_wall_cells(s)) {
        S.apply_ghosted(s.dm(), alpha.exterior_vec(), da.space().dm(), da.exterior_vec_mut());
        return;
    }
    DM dm = s.dm();
    Vec x;
    DECLIB_PETSC(DMGetLocalVector(dm, &x));
    if (walls == WallValues::Own) {
        DECLIB_PETSC(VecCopy(alpha.local_vec(), x));
        stag::detail::outside_scale(dm, x, 0);
    }
    else DECLIB_PETSC(VecSet(x, 0));
    stag::detail::outside_axpy(dm, x, 1, alpha.exterior_vec());
    S.apply_ghosted(dm, x, da.space().dm(), da.exterior_vec_mut());
    DECLIB_PETSC(DMRestoreLocalVector(dm, &x));
}

// The transpose of derive_exterior() on the exterior cells, with WallValues::Zero for primal-hosted forms with cells
// in the boundary: alpha's exterior part from those of da.
void derive_exterior_transpose(const Form& da, Form& alpha)
{
    if (!da.has_exterior_values()) {
        alpha.clear_exterior_values();
        return;
    }
    const FormSpace& s = alpha.space();
    const FormType& t = s.type();
    const auto S = detail::exterior_derivative_stencil(s.manifold().dimension(), s.cells().complex, t.degree,
                                                       t.bundle.rank());
    DM ydm = da.space().dm(), xdm = s.dm();
    Vec yc, xt;
    DECLIB_PETSC(DMGetLocalVector(ydm, &yc));
    DECLIB_PETSC(VecSet(yc, 0));
    stag::detail::outside_canonical(ydm, yc, da.exterior_vec(), true);
    DECLIB_PETSC(DMGetLocalVector(xdm, &xt));
    DECLIB_PETSC(VecSet(xt, 0));
    S.apply_ghosted_transpose(ydm, yc, xdm, xt);
    Vec e = alpha.exterior_vec_mut();
    DECLIB_PETSC(VecSet(e, 0));
    stag::detail::outside_axpy(xdm, e, 1, xt, !has_wall_cells(s));
    stag::detail::fold_exterior(xdm, e);
    DECLIB_PETSC(DMRestoreLocalVector(xdm, &xt));
    DECLIB_PETSC(DMRestoreLocalVector(ydm, &yc));
}

// True if L_X of alpha needs the boundary fluxes of a dual-hosted form: alpha
// is hosted on the dual complex, has inflow data and the grid has a
// non-periodic axis.
// True if @p space is hosted on the dual complex of a grid with a
// non-periodic axis: its boundary cells are cut by the boundary.
bool has_cut_cells(const FormSpace& space)
{
    if (space.cells().complex != Complex::Dual) return false;
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetBoundaryTypes(space.dm(), &bt[0], &bt[1], &bt[2]));
    for (int a = 0; a < space.manifold().dimension(); ++a)
        if (bt[a] != DM_BOUNDARY_PERIODIC) return true;
    return false;
}

bool needs_boundary_fluxes(const Form& alpha)
{
    return alpha.has_exterior_values() && has_cut_cells(alpha.space());
}

// Inflow data on alpha need one ghost layer more than the scheme reads for
// d alpha, and dual-hosted forms three: their boundary fluxes and traces
// extrapolate from three cells beyond the boundary.
void check_exterior(const Form& alpha, const InteriorScheme& scheme, bool needs_derivative, const std::string& who)
{
    if (!alpha.has_exterior_values()) return;
    const FormSpace& s = alpha.space();
    const int w = s.manifold().topology().stencil_width();
    int need = needs_derivative ? scheme.stencil_width() + 1 : 0;
    if (needs_boundary_fluxes(alpha)) need = std::max(need, 3);
    if (w < need)
        throw TypeError(who + ": exterior values need a stencil width of at least " + std::to_string(need) +
                        " (one more than scheme " + scheme.name() +
                        " reads, for the exterior values of d alpha, and 3 for dual-hosted forms); create the "
                        "topology with a wider stencil_width");
}


// The outflow part of the boundary fluxes of a dual-hosted form, t -> y with
// t = i_X alpha (see detail::InteriorKernel::add_boundary_fluxes). Holds X
// by reference and reassembles when it changes.
class BoundaryClosure final : public LinearOperator {
public:
    BoundaryClosure(std::shared_ptr<const detail::InteriorKernel> kernel, const Form& X, SpacePtr t, SpacePtr y,
                    bool trace)
        : kernel_(std::move(kernel)), X_(&X), t_(std::move(t)), y_(std::move(y)), trace_(trace)
    {
    }
    const SpacePtr& domain() const noexcept override { return t_; }
    const SpacePtr& range() const noexcept override { return y_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMult(cached_matrix(), x.global_vec(), y.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMultTranspose(cached_matrix(), y.global_vec(), x.global_vec()));
    }
    Mat assemble(MatType type) const override { return kernel_->assemble_boundary_closure(*X_, trace_, type); }
    std::string name() const override { return trace_ ? "boundary_trace" : "boundary_closure"; }

protected:
    PetscObjectState cache_key() const override { return X_->state(); }

private:
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    const Form* X_;
    SpacePtr t_, y_;
    bool trace_;
};

// The inflow part of the boundary fluxes of a dual-hosted form (see
// detail::InteriorKernel::inflow_fluxes()) as a linear map of the exterior
// values of its input: the derivative of the cut cells' inflow pieces in the
// inflow data. Its matrix (the part linear in the owned values) is zero.
// Holds X by reference.
class InflowFluxes final : public LinearOperator {
public:
    InflowFluxes(std::shared_ptr<const detail::InteriorKernel> kernel, const Form& X, SpacePtr space, SpacePtr range)
        : kernel_(std::move(kernel)), X_(&X), space_(std::move(space)), range_(std::move(range))
    {
    }
    const SpacePtr& domain() const noexcept override { return space_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        kernel_->inflow_fluxes(*X_, x, y, false);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        kernel_->inflow_fluxes(*X_, y, x, true);
    }
    Mat assemble(MatType type) const override { return detail::ZeroMap(space_, range_).assemble(type); }
    bool reads_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return "inflow fluxes"; }

private:
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    const Form* X_;
    SpacePtr space_, range_;
};

// d followed by derive_exterior: d alpha with the exterior values of d alpha
// derived from those of alpha. Linear, with d's transpose and matrix
// (exterior values are data, not part of the linear part). On primal-hosted
// forms the cells in the boundary count as zero in the exterior values: what
// d alpha reads there from the form itself is WallInflow. @p d may carry
// more linear terms with d's spaces (DualDerivative's Jacobian).
class DerivativeWithExterior final : public LinearOperator {
public:
    explicit DerivativeWithExterior(OpPtr d) : d_(std::move(d)) {}
    const SpacePtr& domain() const noexcept override { return d_->domain(); }
    const SpacePtr& range() const noexcept override { return d_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        d_->apply(x, y);
        derive_exterior(x, y, WallValues::Zero);
    }
    // The transpose of d, and the exterior part: the transpose of the stencil that derives the exterior values
    // of the result from those of x, from the exterior cells of y (each once) to those of x.
    void apply_transpose(const Form& y, Form& x) const override
    {
        d_->apply_transpose(y, x);
        derive_exterior_transpose(y, x);
    }
    Mat assemble(MatType type) const override { return d_->assemble(type); }
    Mat assemble_transpose(MatType type) const override { return d_->assemble_transpose(type); }
    bool reads_boundary_data() const noexcept override { return d_->reads_boundary_data(); }
    bool writes_boundary_data() const noexcept override { return d_->writes_boundary_data(); }
    // A periodic grid has no exterior values.
    bool reads_exterior_values() const noexcept override { return has_open_axis(*domain()); }
    bool writes_exterior_values() const noexcept override { return has_open_axis(*domain()); }
    bool has_data_transpose() const noexcept override { return d_->has_data_transpose(); }
    std::string name() const override { return d_->name(); }
    // d's statements: on a periodic grid there are no exterior values to derive.
    bool lower(ir::NodeBuilder& b) const override { return !has_open_axis(*domain()) && d_->lower(b); }

private:
    OpPtr d_;
};

// The nodes of L_X for a dual-hosted form on a grid with a non-periodic
// axis, one per term (DualFluxDivergence, BoundedInteriorDerivative). With
// inflow data on alpha they add the closure of its cut cells; without, they
// give the plain terms. Whether alpha has inflow data is only known when
// they are applied, so they are nonlinear nodes whose Jacobian is the
// linear part at alpha.

// alpha -> d i_X alpha, plus the boundary fluxes of the cut cells (see
// detail::InteriorKernel::add_boundary_fluxes): the d i_X term in one node,
// since the fluxes need both t = i_X alpha and the inflow data of alpha.
// Holds X by reference.
// The zero second derivative of a node that is linear in its form (its
// exterior values are data), or TypeError when it is not.
void zero_second_derivative(const NonlinearOperator& op, Form& y)
{
    if (!op.has_second_derivative())
        throw TypeError(op.name() + ": no second derivative (the interior product is not linear in the form)");
    y.fill(0);
}

#define DECLIB_ZERO_SECOND_DERIVATIVE(LINEAR)                                                                   \
    bool has_second_derivative() const noexcept override { return LINEAR; }                                    \
    void apply_second_derivative(const Form&, const Form&, const Form&, Form& y) const override                \
    {                                                                                                           \
        zero_second_derivative(*this, y);                                                                       \
    }                                                                                                           \
    void apply_second_derivative_transpose(const Form&, const Form&, const Form&, Form& z) const override      \
    {                                                                                                           \
        zero_second_derivative(*this, z);                                                                       \
    }                                                                                                           \
    using NonlinearOperator::apply_second_derivative;                                                           \
    using NonlinearOperator::apply_second_derivative_transpose;

class DualFluxDivergence final : public NonlinearOperator {
public:
    DualFluxDivergence(const Form& X, SpacePtr space, std::shared_ptr<const InteriorProduct> ik, OpPtr d)
        : X_(&X), space_(std::move(space)), ik_(std::move(ik)), d_(std::move(d)), t_(ik_->range()->zeros()),
          closure_(std::make_shared<const BoundaryClosure>(ik_->kernel(), X, ik_->range(), d_->range(), false)),
          inflow_(std::make_shared<const InflowFluxes>(ik_->kernel(), X, space_, d_->range()))
    {
    }
    const SpacePtr& domain() const noexcept override { return space_; }
    const SpacePtr& range() const noexcept override { return d_->range(); }
    void apply(const Form& alpha, Form& y) const override
    {
        ik_->apply(*X_, alpha, t_);
        d_->apply(t_, y);
        if (needs_boundary_fluxes(alpha)) ik_->kernel()->add_boundary_fluxes(*X_, alpha, t_, y);
    }
    // (d + closure) times the derivative of i_X in alpha (exact where the
    // scheme has one, else the reconstruction frozen at alpha).
    OpPtr jacobian(const Form& alpha) const override
    {
        // derivative_in_form(), not exact_jacobian_right(): like linearization() it
        // reads the exterior values and traces of alpha, which set how the cut cells
        // are read (for schemes linear in the form it is linearization()).
        const OpPtr lin = ik_->has_exact_jacobian_right() ? ik_->derivative_in_form(*X_, alpha)
                                                          : ik_->linearization(*X_, alpha);
        return with_inflow(alpha, (needs_boundary_fluxes(alpha) ? d_ + closure_ : d_) * lin);
    }
    // The reconstruction frozen at alpha (Picard).
    OpPtr approximate_jacobian(const Form& alpha) const override
    {
        return (needs_boundary_fluxes(alpha) ? d_ + closure_ : d_) * ik_->linearization(*X_, alpha);
    }
    bool has_exact_jacobian() const noexcept override { return ik_->has_exact_jacobian_right(); }
    bool has_dense_jacobian() const noexcept override { return ik_->has_dense_jacobian_right(); }
    bool has_piecewise_jacobian() const noexcept override { return ik_->has_piecewise_jacobian_right(); }
    // The derivative of the active branch of i_X in alpha.
    OpPtr piecewise_jacobian(const Form& alpha) const override
    {
        if (!has_piecewise_jacobian()) return NonlinearOperator::piecewise_jacobian(alpha);
        return with_inflow(alpha, (needs_boundary_fluxes(alpha) ? d_ + closure_ : d_) *
                                      ik_->derivative_in_form(*X_, alpha));
    }
    // (d + closure) times the second derivative of i_X in alpha.
    bool has_second_derivative() const noexcept override
    {
        return ik_->is_linear_in_right() || ik_->has_second_derivative(1, 1);
    }
    void apply_second_derivative(const Form& alpha, const Form& v, const Form& u, Form& y) const override
    {
        if (!has_second_derivative()) NonlinearOperator::apply_second_derivative(alpha, v, u, y);
        if (ik_->is_linear_in_right()) {
            y.fill(0);
            return;
        }
        ik_->apply_second_derivative(1, 1, *X_, alpha, v, u, t_);
        ((needs_boundary_fluxes(alpha) ? d_ + closure_ : d_))->apply(t_, y);
    }
    void apply_second_derivative_transpose(const Form& alpha, const Form& v, const Form& w, Form& z) const override
    {
        if (!has_second_derivative()) NonlinearOperator::apply_second_derivative_transpose(alpha, v, w, z);
        if (ik_->is_linear_in_right()) {
            z.fill(0);
            return;
        }
        ((needs_boundary_fluxes(alpha) ? d_ + closure_ : d_))->apply_transpose(w, t_);
        // i_X writes no data: the data part of the covector of t does not take part.
        t_.clear_data();
        ik_->apply_second_derivative_transpose(1, 1, *X_, alpha, v, t_, z);
    }
    using NonlinearOperator::apply_second_derivative;
    using NonlinearOperator::apply_second_derivative_transpose;
    bool reads_data() const noexcept override { return true; }
    // The exterior values of alpha (inflow data) enter i_X and the inflow pieces of the cut cells; both carry
    // them where the interior product does.
    bool has_data_derivative() const noexcept override { return ik_->has_data_derivative(1); }
    std::string name() const override { return "d i_X (cut cells)"; }

private:
    // J plus the inflow pieces' derivative in the inflow data (with inflow data on alpha).
    OpPtr with_inflow(const Form& alpha, OpPtr J) const
    {
        return needs_boundary_fluxes(alpha) ? J + inflow_ : J;
    }
    const Form* X_;
    SpacePtr space_;
    std::shared_ptr<const InteriorProduct> ik_;
    OpPtr d_;
    mutable Form t_;
    OpPtr closure_;
    OpPtr inflow_;
};

// DualDerivative's Jacobian at a form with inflow data, d and the outflow traces (`d`), with the part that reads the
// exterior values of the input: d's, and the traces on inflow pieces and in the outer parts of the cut cells. Its
// matrix holds the part linear in the owned values. Holds X by reference.
class DerivativeWithTraces final : public LinearOperator {
public:
    DerivativeWithTraces(const Form& X, std::shared_ptr<const detail::InteriorKernel> kernel, OpPtr d, OpPtr traced)
        : X_(&X), kernel_(std::move(kernel)), d_(std::move(d)), traced_(std::move(traced))
    {
    }
    const SpacePtr& domain() const noexcept override { return d_->domain(); }
    const SpacePtr& range() const noexcept override { return d_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        if (!x.has_exterior_values()) {
            traced_->apply(x, y);
            y.clear_exterior_values();
            return;
        }
        d_->apply(x, y);
        DECLIB_PETSC(VecSet(y.exterior_vec_mut(), 0));
        derive_exterior(x, y);
        kernel_->add_boundary_traces(*X_, x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        traced_->apply_transpose(y, x);
        if (y.has_exterior_values()) derive_exterior_transpose(y, x);
        else DECLIB_PETSC(VecSet(x.exterior_vec_mut(), 0));
        kernel_->add_trace_data_transpose(*X_, y, x);
    }
    Mat assemble(MatType type) const override { return traced_->assemble(type); }
    Mat assemble_transpose(MatType type) const override { return traced_->assemble_transpose(type); }
    bool reads_boundary_data() const noexcept override { return traced_->reads_boundary_data(); }
    bool writes_boundary_data() const noexcept override { return traced_->writes_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return true; }
    bool writes_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return traced_->has_data_transpose(); }
    std::string name() const override { return traced_->name(); }

private:
    const Form* X_;
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    OpPtr d_, traced_;
};

// alpha -> d alpha with its exterior values (DerivativeWithExterior), plus
// the trace of alpha on the pieces of the cut cells in the boundary (see
// detail::InteriorKernel::add_boundary_traces, from the kernel of
// i_X on d alpha). Holds X by reference.
class DualDerivative final : public NonlinearOperator {
public:
    DualDerivative(const Form& X, std::shared_ptr<const detail::InteriorKernel> kernel, OpPtr d)
        : X_(&X), kernel_(std::move(kernel)), d_(std::move(d)),
          trace_(std::make_shared<const BoundaryClosure>(kernel_, X, d_->domain(), d_->range(), true))
    {
    }
    const SpacePtr& domain() const noexcept override { return d_->domain(); }
    const SpacePtr& range() const noexcept override { return d_->range(); }
    void apply(const Form& alpha, Form& y) const override
    {
        d_->apply(alpha, y);
        // y is the node's own form, reused: the traces subtract from its
        // exterior values, so they start from zero.
        if (alpha.has_exterior_values()) DECLIB_PETSC(VecSet(y.exterior_vec_mut(), 0));
        derive_exterior(alpha, y);
        if (needs_boundary_fluxes(alpha)) kernel_->add_boundary_traces(*X_, alpha, y);
    }
    // d with the exterior values it derives, and with inflow data on alpha the traces.
    OpPtr jacobian(const Form& alpha) const override
    {
        if (!needs_boundary_fluxes(alpha)) return std::make_shared<const DerivativeWithExterior>(d_);
        return std::make_shared<const DerivativeWithTraces>(*X_, kernel_, d_, d_ + trace_);
    }
    DECLIB_ZERO_SECOND_DERIVATIVE(true)
    // The exterior values of alpha and those of d alpha.
    bool reads_data() const noexcept override { return true; }
    bool writes_data() const noexcept override { return true; }
    bool has_data_derivative() const noexcept override { return true; }
    std::string name() const override { return d_->name() + " (cut cells)"; }

private:
    const Form* X_;
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    OpPtr d_;
    OpPtr trace_;
};

// alpha -> d alpha with its exterior values for a primal-hosted form with
// cells in the boundary. In alpha's own values the exterior values are
// linear too (derive_exterior()); that part of the derivative is not in
// jacobian() but in WallInflow, after i_X.
class WallDerivative final : public NonlinearOperator {
public:
    explicit WallDerivative(OpPtr d) : d_(std::move(d)) {}
    const SpacePtr& domain() const noexcept override { return d_->domain(); }
    const SpacePtr& range() const noexcept override { return d_->range(); }
    void apply(const Form& alpha, Form& y) const override
    {
        d_->apply(alpha, y);
        derive_exterior(alpha, y);
    }
    OpPtr jacobian(const Form&) const override { return std::make_shared<const DerivativeWithExterior>(d_); }
    DECLIB_ZERO_SECOND_DERIVATIVE(true)
    std::string name() const override { return d_->name() + " (walls)"; }

private:
    OpPtr d_;
};

// The part of the derivative of i_X d alpha that goes through the exterior
// values of d alpha derived from the cells of alpha in the boundary (see
// derive_exterior()): beta -> i_X of those exterior values, with the
// reconstruction frozen at (X, da) or its derivative there (@p weights, as
// InteriorKernel::assemble_in_form()). A matrix with entries next to the
// boundary only; zero while @p alpha has no exterior values. Holds the forms
// by reference; @p da is d alpha, kept up to date by the caller.
class WallInflow final : public LinearOperator {
public:
    WallInflow(std::shared_ptr<const detail::InteriorKernel> kernel, const Form& X, const Form& alpha, const Form& da,
               SpacePtr range, detail::IxWeights weights)
        : kernel_(std::move(kernel)), X_(&X), alpha_(&alpha), da_(&da), range_(std::move(range)), weights_(weights)
    {
    }
    const SpacePtr& domain() const noexcept override { return alpha_->space_ptr(); }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMult(cached_matrix(), x.global_vec(), y.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMultTranspose(cached_matrix(), y.global_vec(), x.global_vec()));
    }
    Mat assemble(MatType type) const override
    {
        if (!alpha_->has_exterior_values()) return detail::ZeroMap(domain(), range_).assemble(type);
        const FormSpace& s = alpha_->space();
        const auto S = detail::exterior_derivative_stencil(s.manifold().dimension(), s.cells().complex,
                                                           s.type().degree, s.type().bundle.rank());
        return kernel_->assemble_wall_inflow(*X_, *da_, S, s.dm(), type, weights_);
    }
    std::string name() const override { return "wall inflow"; }

protected:
    PetscObjectState cache_key() const override { return X_->state() + alpha_->state(); }

private:
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    const Form *X_, *alpha_, *da_;
    SpacePtr range_;
    detail::IxWeights weights_;
};

// The Jacobian of BoundedInteriorDerivative at alpha: i_X frozen at
// d alpha (with its exterior values and traces, which set how the cut cells
// are read) after the Jacobian of DualDerivative or WallDerivative, plus
// WallInflow for the latter. Holds X and alpha by
// reference and recomputes d alpha when either changes.
class BoundedInteriorJacobian final : public LinearOperator {
public:
    // derivative: the derivative of i_X in the form (derivative_in_form(), exact or of the active branch),
    // else the frozen reconstruction (Picard).
    BoundedInteriorJacobian(const Form& X, const Form& alpha, NonlinearPtr dnode,
                            const std::shared_ptr<const InteriorProduct>& ik1, bool derivative)
        : X_(&X), alpha_(&alpha), dnode_(std::move(dnode)), da_(dnode_->range()->zeros())
    {
        // derivative_in_form() reads the exterior values of d alpha like linearization().
        op_ = (derivative ? ik1->derivative_in_form(X, da_) : ik1->linearization(X, da_)) * dnode_->jacobian(alpha);
        if (has_wall_cells(alpha.space()))
            op_ = op_ + std::make_shared<const WallInflow>(ik1->kernel(), X, alpha, da_, ik1->range(),
                                                           detail::IxWeights{derivative ? 1 : 0});
    }
    const SpacePtr& domain() const noexcept override { return op_->domain(); }
    const SpacePtr& range() const noexcept override { return op_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        refresh();
        op_->apply(x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        refresh();
        op_->apply_transpose(y, x);
    }
    Mat assemble(MatType type) const override
    {
        refresh();
        return op_->assemble(type);
    }
    Mat assemble_transpose(MatType type) const override
    {
        refresh();
        return op_->assemble_transpose(type);
    }
    bool reads_boundary_data() const noexcept override { return op_->reads_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return op_->reads_exterior_values(); }
    bool has_data_transpose() const noexcept override { return op_->has_data_transpose(); }
    std::string name() const override { return "linearized i_X d (open boundary)"; }

private:
    void refresh() const
    {
        const PetscObjectState s = alpha_->state() + X_->state();
        if (s == seen_) return;
        dnode_->apply(*alpha_, da_);
        seen_ = s;
    }

    const Form* X_;
    const Form* alpha_;
    NonlinearPtr dnode_;
    mutable Form da_;
    mutable PetscObjectState seen_ = -1;
    OpPtr op_;
};

// alpha -> i_X d alpha on a grid with a non-periodic axis, with d alpha from
// DualDerivative (dual-hosted forms) or WallDerivative (primal-hosted ones):
// the i_X d term in one node, since i_X reads the cut cells of d alpha by its
// exterior values (InteriorProduct::linearization() at d alpha, not
// fix_left()), and those exterior values depend on alpha's cells in the
// boundary. Holds X by reference.
class BoundedInteriorDerivative final : public NonlinearOperator {
public:
    BoundedInteriorDerivative(const Form& X, std::shared_ptr<const InteriorProduct> ik1, NonlinearPtr dnode)
        : X_(&X), ik1_(std::move(ik1)), dnode_(std::move(dnode)), da_(dnode_->range()->zeros())
    {
        if (!has_wall_cells(*dnode_->domain())) return;
        // Without cut cells i_X has statements at the boundary too: as a graph it runs compiled.
        const Expr da = Expr::argument(ik1_->right(), "da");
        ix_ = ComposedOperator::create((*ik1_)(Expr::parameter(X, "X"), da), {da}, ik1_->name());
    }
    const SpacePtr& domain() const noexcept override { return dnode_->domain(); }
    const SpacePtr& range() const noexcept override { return ik1_->range(); }
    void apply(const Form& alpha, Form& y) const override
    {
        dnode_->apply(alpha, da_);
        if (ix_) ix_->apply(da_, y);
        else ik1_->apply(*X_, da_, y);
    }
    OpPtr jacobian(const Form& alpha) const override
    {
        return std::make_shared<const BoundedInteriorJacobian>(*X_, alpha, dnode_, ik1_,
                                                            ik1_->has_exact_jacobian_right());
    }
    // The reconstruction frozen at d alpha (Picard).
    OpPtr approximate_jacobian(const Form& alpha) const override
    {
        return std::make_shared<const BoundedInteriorJacobian>(*X_, alpha, dnode_, ik1_, false);
    }
    bool has_exact_jacobian() const noexcept override { return ik1_->has_exact_jacobian_right(); }
    bool has_dense_jacobian() const noexcept override { return ik1_->has_dense_jacobian_right(); }
    bool has_piecewise_jacobian() const noexcept override { return ik1_->has_piecewise_jacobian_right(); }
    OpPtr piecewise_jacobian(const Form& alpha) const override
    {
        if (!has_piecewise_jacobian()) return NonlinearOperator::piecewise_jacobian(alpha);
        return std::make_shared<const BoundedInteriorJacobian>(*X_, alpha, dnode_, ik1_, true);
    }
    // The second derivative of i_X in the form at d alpha, after the Jacobian of DualDerivative (whose second
    // derivative is zero).
    bool has_second_derivative() const noexcept override
    {
        return ik1_->is_linear_in_right() || ik1_->has_second_derivative(1, 1);
    }
    void apply_second_derivative(const Form& alpha, const Form& v, const Form& u, Form& y) const override
    {
        if (!has_second_derivative()) NonlinearOperator::apply_second_derivative(alpha, v, u, y);
        if (ik1_->is_linear_in_right()) {
            y.fill(0);
            return;
        }
        dnode_->apply(alpha, da_);
        const Form jv = derivative_along(alpha, v), ju = (*dnode_->jacobian(alpha))(u);
        ik1_->apply_second_derivative(1, 1, *X_, da_, jv, ju, y);
        if (!at_walls(alpha)) return;
        // The part of u in the boundary cells, through the exterior values of d u.
        Form t = y.space_ptr()->zeros();
        WallInflow(ik1_->kernel(), *X_, alpha, da_, ik1_->range(), {6, nullptr, &jv}).apply(u, t);
        y.axpy(1, t);
        if (!ik1_->epsilon_chain()) return;
        const Form W = epsilon_factor(jv);
        WallInflow(ik1_->kernel(), *X_, alpha, da_, ik1_->range(), {6, nullptr, &da_}).apply(u, t);
        DECLIB_PETSC(VecPointwiseMult(t.global_vec(), t.global_vec(), W.global_vec()));
        y.axpy(1, t);
    }
    void apply_second_derivative_transpose(const Form& alpha, const Form& v, const Form& w, Form& z) const override
    {
        if (!has_second_derivative()) NonlinearOperator::apply_second_derivative_transpose(alpha, v, w, z);
        if (ik1_->is_linear_in_right()) {
            z.fill(0);
            return;
        }
        const OpPtr J = dnode_->jacobian(alpha);
        dnode_->apply(alpha, da_);
        const Form jv = derivative_along(alpha, v);
        Form h = J->range()->zeros();
        ik1_->apply_second_derivative_transpose(1, 1, *X_, da_, jv, w, h);
        J->apply_transpose(h, z);
        if (!at_walls(alpha)) return;
        Form t = z.space_ptr()->zeros();
        WallInflow(ik1_->kernel(), *X_, alpha, da_, ik1_->range(), {6, nullptr, &jv}).apply_transpose(w, t);
        z.axpy(1, t);
        if (!ik1_->epsilon_chain()) return;
        Form cw = epsilon_factor(jv);
        DECLIB_PETSC(VecPointwiseMult(cw.global_vec(), cw.global_vec(), w.global_vec()));
        WallInflow(ik1_->kernel(), *X_, alpha, da_, ik1_->range(), {6, nullptr, &da_}).apply_transpose(cw, t);
        z.axpy(1, t);
    }
    using NonlinearOperator::apply_second_derivative;
    using NonlinearOperator::apply_second_derivative_transpose;
    bool reads_data() const noexcept override { return true; }
    // The exterior values of alpha enter i_X through those of d alpha and the traces (DerivativeWithTraces).
    bool has_data_derivative() const noexcept override { return ik1_->has_data_derivative(1); }
    std::string name() const override { return "i_X d (open boundary)"; }

private:
    static bool at_walls(const Form& alpha)
    {
        return alpha.has_exterior_values() && has_wall_cells(alpha.space());
    }
    // Where the epsilon e of the weights is scaled by the domain mean of d alpha, the derivative of WallInflow along
    // jv (a derivative of d alpha) has a part through e. The face densities have degree 1 in (d alpha, sqrt e), so
    // their mixed derivative in e and d alpha is their Hessian applied to d alpha times -1 / (2 e): this is
    // -e'[jv] / (2 e) on every output, the factor of WallInflow with that Hessian.
    Form epsilon_factor(const Form& jv) const
    {
        const detail::EpsilonChain chain(ik1_->kernel(), ik1_->range());
        const std::vector<Real> e = chain.values(da_), de = chain.pairs(da_, jv);
        std::vector<Real> c(e.size());
        for (std::size_t k = 0; k < e.size(); ++k) c[k] = -de[k] / (2 * e[k]);
        Form W = ik1_->range()->zeros();
        chain.combine(c, W);
        return W;
    }
    // The derivative of d alpha along v, with its exterior values where alpha has them.
    Form derivative_along(const Form& alpha, const Form& v) const
    {
        Form dv = (*dnode_->jacobian(alpha))(v);
        if (!at_walls(alpha)) return dv;
        if (v.has_exterior_values()) {
            derive_exterior(v, dv);
            return dv;
        }
        Form x = v.copy();
        DECLIB_PETSC(VecSet(x.exterior_vec_mut(), 0));
        derive_exterior(x, dv);
        return dv;
    }

    const Form* X_;
    std::shared_ptr<const InteriorProduct> ik1_;
    NonlinearPtr dnode_;
    std::shared_ptr<const ComposedOperator> ix_; // da -> i_X da, for primal-hosted forms
    mutable Form da_;
};

// The derivative da of a 0-form f on dual vertices, with the edges cut by outflow walls limited where they are upwind.
// Between an outflow wall and the first vertex inside the velocity may change sign. The edge between them, whose value on
// the wall is extrapolated from inside, is then the upwind edge of that vertex, and with a face bound the vertex moves
// towards f at the other end of it. This node keeps that value between the f of the two vertices nearest to the wall:
// it adds to the edge what brings its jump, as the extrusion reads it (with its outer part), between zero and the jump
// to the second vertex. Rectilinear grids only. (da, f, the velocity along each bounded axis at the vertices) -> the 1-form to add.
Expr limited_outflow_traces(const Expr& x, const Expr& f, const Expr& da, int velocity_order)
{
    const DiscreteManifold& M = f.space()->manifold();
    const int n = M.dimension();
    const auto grids = stag::axis_grids(M.geometry());
    const SpacePtr V = f.space(), E = da.space();
    ExtrusionOptions o;
    o.reconstruction = Reconstruction::Upwind;
    o.velocity_order = velocity_order;
    const auto ik = InteriorProduct::create(x.space(), E, ExtrusionScheme::create(o));
    const FieldKind kind = n == 1 ? FieldKind::Components : FieldKind::OneForm;
    std::vector<int> axes;
    std::vector<Expr> inputs{da, f};
    for (int b = 0; b < n; ++b) {
        if ((*grids)[static_cast<std::size_t>(b)].periodic) continue;
        axes.push_back(b);
        // u^b = i_X dx^b, with the scheme's interpolation.
        const FormFunction dx = [b](std::span<const Real>, std::span<Scalar> v) {
            std::fill(v.begin(), v.end(), Scalar(0));
            v[static_cast<std::size_t>(b)] = 1;
        };
        auto unit = std::make_shared<Form>(E->from_function(dx, kind));
        unit->set_exterior_values(dx, kind);
        inputs.push_back((*ik)(x, Expr::parameter(std::shared_ptr<const Form>(std::move(unit)), "dx" + std::to_string(b))));
    }
    // The edges' lengths with the sign of their orientation.
    auto lengths = std::make_shared<Form>(E->from_function(
        [](std::span<const Real>, std::span<Scalar> v) { std::fill(v.begin(), v.end(), Scalar(1)); }, kind));
    const auto statements = [n, axes, grids](Stencil& s) {
        namespace sm = stencil_math;
        const unsigned cell = (1u << n) - 1u;
        for (std::size_t k = 0; k < axes.size(); ++k) {
            const int b = axes[k];
            const stag::AxisGrid& G = (*grids)[static_cast<std::size_t>(b)];
            const unsigned edge = cell ^ (1u << b);
            const auto side = [&](bool low) {
                const auto vertex = [&](int q) { return detail::Cells::along(b, low ? q : -1 - q); };
                // The velocity out of the domain at the wall, extrapolated from the two nearest vertices as for the trace.
                const int first = low ? 0 : G.N - 1, in = low ? 1 : -1;
                const Real at[2] = {G.centre(first), G.centre(first + in)}, wall = low ? G.origin : G.origin + G.length;
                Real w[2] = {1, 0};
                stag::detail::moment_weights(2, at, at, wall, wall, 0, w);
                const Scalar out = low ? -1 : 1;
                const int velocity = 2 + static_cast<int>(k);
                const StencilValue u0 = out * s.read(velocity, cell, vertex(0));
                const StencilValue leaves = w[0] * u0 + w[1] * (out * s.read(velocity, cell, vertex(1)));
                // The jump along +b over the edge; with uniform dual cells its part inside is an edge of its own.
                const StencilValue sign = sm::select(s.coefficient(0, edge), s.constant(1), s.constant(-1));
                StencilValue jump = s.read(0, edge);
                if (!G.dual_uniform()) jump += s.exterior(0, edge);
                const StencilValue next = (-out) * sign * (s.read(1, cell, vertex(0)) - s.read(1, cell, vertex(1)));
                const StencilValue zero = s.constant(0);
                const StencilValue kept = sm::min(sm::max(jump, sm::min(zero, next)), sm::max(zero, next));
                return sm::select(u0, zero, sm::select(-leaves, zero, kept - jump));
            };
            std::vector<Scalar> low(static_cast<std::size_t>(G.N) + 1, 0), high = low;
            low.front() = high.back() = 1;
            s.assign(edge, sm::select(s.table(b, low) - 0.5, side(true),
                                      sm::select(s.table(b, high) - 0.5, side(false), s.constant(0))));
        }
    };
    std::vector<SpacePtr> spaces{E};
    spaces.insert(spaces.end(), inputs.size() - 1, V);
    return (*StencilOperator::create(spaces, E, statements, "limited outflow traces", {lengths}))(inputs);
}

// The signs of the topological pairing of @p space, as a form of it.
Form pairing_signs(const SpacePtr& space)
{
    Form f = space->zeros();
    Vec s = TopologicalPairing::signs(*space);
    const PetscErrorCode ierr = VecCopy(s, f.global_vec());
    VecDestroy(&s);
    if (ierr) detail::throw_petsc(ierr, "VecCopy", __FILE__, __LINE__);
    return f;
}

// What the adjoint fiber term and its Jacobian share. With V the space of m,
// W = V* that of u, T that of t = i_w m, D = d : T -> V and A_m the matrix
// of w -> i_w m with the reconstruction frozen (upwind side from u, WENO
// weights from m_ref),
//
//   <K_m w, u>_V = (S_V D A_m w) . u = w . A_m^T c,   c = D^T (S_V u),
//
// so K_m^dagger u = S_W A_m^T c and the fiber term is -S_W A_m^T c. The
// kernel's mixed operator gives m -> A_m^T c, bilinear in (m, c). Holds u
// by reference and recomputes c when it changes.
struct AdjointFiberData {
    AdjointFiberData(const Form& u, SpacePtr space, std::shared_ptr<const InteriorProduct> ik, OpPtr d)
        : u_(&u), space_(std::move(space)), ik_(std::move(ik)), d_(std::move(d)), sv_(pairing_signs(space_)),
          sw_(pairing_signs(u.space_ptr())), su_(space_->zeros()), c_(ik_->range()->zeros()),
          z_(u.space_ptr()->zeros())
    {
    }
    const detail::InteriorKernel& kernel() const { return *ik_->kernel(); }
    const Form& c() const
    {
        const PetscObjectState s = u_->state();
        if (s != seen_) {
            DECLIB_PETSC(VecPointwiseMult(su_.global_vec(), sv_.global_vec(), u_->global_vec()));
            d_->apply_transpose(su_, c_);
            // c on the owned cells; the cells beyond the boundary come from the exterior values of u below.
            c_.clear_data();
            if (u_->has_exterior_values()) add_exterior(c_);
            seen_ = s;
        }
        return c_;
    }
    // On a grid with a non-periodic axis a boundary face of D also bounds a
    // cell beyond the boundary: c there takes S_V u of that cell from the
    // exterior values of u, as D^T would on the unbounded grid, so that the
    // fiber term stays consistent at the boundary cells.
    void add_exterior(Form& c) const
    {
        namespace sd = stag::detail;
        const int n = space_->manifold().dimension();
        const int r = space_->type().bundle.rank();
        DM vdm = space_->dm(), udm = u_->space().dm(), tdm = c.space().dm();
        const auto vl = sd::local_layout(vdm), ul = sd::local_layout(udm), tl = sd::local_layout(tdm);
        const auto vs = sd::slots_of(vdm, n), us = sd::slots_of(udm, n), ts = sd::slots_of(tdm, n);
        PetscInt N[3] = {1, 1, 1};
        DECLIB_PETSC(DMStagGetGlobalSizes(vdm, &N[0], &N[1], &N[2]));
        DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
        DECLIB_PETSC(DMStagGetBoundaryTypes(vdm, &bt[0], &bt[1], &bt[2]));
        const unsigned full = (1u << n) - 1u;
        const int cs = sd::stratum_index(full, n);
        // The signs S_V are constant on the cells, per component.
        Scalar sv[sd::max_components] = {};
        {
            const sd::Box own = sd::owned_cells(vdm, full);
            const PetscScalar* a = nullptr;
            Vec svl = sv_.local_vec();
            DECLIB_PETSC(VecGetArrayRead(svl, &a));
            if (own.size() > 0)
                for (int k = 0; k < r; ++k) sv[k] = a[vl.index(own.lo[0], own.lo[1], own.lo[2], vs.s[cs][k])];
            DECLIB_PETSC(VecRestoreArrayRead(svl, &a));
        }
        const auto D = detail::exterior_derivative_stencil(n, space_->cells().complex, n - 1, 1);
        Vec cloc = nullptr;
        DECLIB_PETSC(DMGetLocalVector(tdm, &cloc));
        DECLIB_PETSC(VecSet(cloc, 0));
        PetscScalar* y = nullptr;
        const PetscScalar* ue = nullptr;
        Vec uev = u_->exterior_vec();
        DECLIB_PETSC(VecGetArray(cloc, &y));
        DECLIB_PETSC(VecGetArrayRead(uev, &ue));
        for (const auto& row : D.rows)
            for (const auto& t : row.terms) {
                unsigned fmask = 0;
                for (unsigned m = 0; m <= full; ++m)
                    if (sd::stratum_index(m, n) == t.src) fmask = m;
                const sd::Box box = sd::owned_cells(tdm, fmask);
                for (int k = box.lo[2]; k < box.hi[2]; ++k)
                    for (int j = box.lo[1]; j < box.hi[1]; ++j)
                        for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                            const int q[3] = {i - t.off[0], j - t.off[1], k - t.off[2]};
                            bool beyond = false, in_box = true;
                            for (int a = 0; a < 3; ++a) {
                                if (a < n && bt[a] != DM_BOUNDARY_PERIODIC && (q[a] < 0 || q[a] >= N[a])) beyond = true;
                                if (q[a] < ul.g0[a] || q[a] >= ul.g0[a] + ul.gn[a]) in_box = false;
                            }
                            if (!beyond || !in_box) continue;
                            for (int cmp = 0; cmp < r; ++cmp)
                                y[tl.index(i, j, k, ts.s[t.src][cmp])] +=
                                    t.coef * sv[cmp] * ue[ul.index(q[0], q[1], q[2], us.s[cs][cmp])];
                        }
            }
        DECLIB_PETSC(VecRestoreArrayRead(uev, &ue));
        DECLIB_PETSC(VecRestoreArray(cloc, &y));
        DECLIB_PETSC(DMLocalToGlobal(tdm, cloc, ADD_VALUES, c.global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(tdm, &cloc));
    }
    // y = -S_W z_, with y in V (V and W share the layout).
    void finish(Form& y) const
    {
        DECLIB_PETSC(VecPointwiseMult(y.global_vec(), sw_.global_vec(), z_.global_vec()));
        DECLIB_PETSC(VecScale(y.global_vec(), -1));
    }

    const Form* u_;
    SpacePtr space_;
    std::shared_ptr<const InteriorProduct> ik_;
    OpPtr d_;
    Form sv_, sw_;
    mutable Form su_, c_, z_;
    mutable PetscObjectState seen_ = -1;
};

// The Jacobian of AdjointFiber at m_ref: v -> -S_W A_v^T c with the
// reconstruction frozen at (u, m_ref). Holds m_ref by reference.
class AdjointFiberLinear final : public LinearOperator {
public:
    AdjointFiberLinear(std::shared_ptr<const AdjointFiberData> data, const Form& mref)
        : data_(std::move(data)), mref_(&mref)
    {
    }
    const SpacePtr& domain() const noexcept override { return data_->space_; }
    const SpacePtr& range() const noexcept override { return data_->space_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        data_->kernel().apply_mixed(*data_->u_, *mref_, x, data_->c(), data_->z_);
        data_->finish(y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        // (-S_W M)^T y = M^T (-S_W y): the kernel's transpose in the form,
        // with -S_W y as the velocity values and the upwind side from u.
        Form t = data_->u_->space_ptr()->zeros();
        DECLIB_PETSC(VecPointwiseMult(t.global_vec(), data_->sw_.global_vec(), y.global_vec()));
        DECLIB_PETSC(VecScale(t.global_vec(), -1));
        data_->kernel().apply_transpose_in_form(t, mref_, data_->c(), x, false, data_->u_);
    }
    Mat assemble(MatType type) const override
    {
        Mat A = data_->kernel().assemble_mixed(*data_->u_, *mref_, data_->c(), type);
        Vec s = nullptr;
        PetscErrorCode ierr = VecDuplicate(data_->sw_.global_vec(), &s);
        if (!ierr) ierr = VecAXPY(s, -1, data_->sw_.global_vec());
        if (!ierr) ierr = MatDiagonalScale(A, s, nullptr);
        VecDestroy(&s);
        if (ierr) {
            MatDestroy(&A);
            detail::throw_petsc(ierr, "MatDiagonalScale", __FILE__, __LINE__);
        }
        return A;
    }
    std::string name() const override { return "-K_m^dagger u (frozen)"; }

private:
    std::shared_ptr<const AdjointFiberData> data_;
    const Form* mref_;
};

// m -> -K_m^dagger u, the fiber term of L_u on covector-valued volume forms
// that makes L_u skew-adjoint (see LieDerivative).
class AdjointFiber final : public NonlinearOperator {
public:
    explicit AdjointFiber(std::shared_ptr<const AdjointFiberData> data) : data_(std::move(data)) {}
    const SpacePtr& domain() const noexcept override { return data_->space_; }
    const SpacePtr& range() const noexcept override { return data_->space_; }
    void apply(const Form& m, Form& y) const override
    {
        // The exterior values of m (inflow data) enter as in the transport term.
        data_->kernel().apply_mixed(*data_->u_, m, m, data_->c(), data_->z_, true);
        data_->finish(y);
    }
    OpPtr jacobian(const Form& m) const override { return std::make_shared<const AdjointFiberLinear>(data_, m); }
    bool has_exact_jacobian() const noexcept override { return data_->ik_->scheme().is_linear_in_form(); }
    DECLIB_ZERO_SECOND_DERIVATIVE(data_->ik_->scheme().is_linear_in_form())
    std::string name() const override { return "-K_m^dagger u"; }
    // On a periodic grid: -S_W A_m^T c as the transpose in the velocity of the frozen extrusion
    // E(u, m; ., m) applied to c = D^T (S_V u), with u a held form (a coefficient field), as a graph in m
    // inlined into one step.
    bool lower(ir::NodeBuilder& b) const override
    {
        const AdjointFiberData& a = *data_;
        if (has_open_axis(*a.space_)) return false;
        NaryPtr E;
        try {
            E = a.ik_->frozen_extrusion(FrozenExtrusionPart::TransposeInVelocity);
        } catch (const TypeError&) {
            return false;
        }
        const SpacePtr& U = a.u_->space_ptr();
        const Expr m = Expr::argument(a.space_, "m");
        const Expr u = Expr::parameter(*a.u_, "u");
        const Expr su = (*diagonal(a.sv_.copy()))((*layout_identity(U, a.space_))(u));
        const Expr c = (*transpose(a.d_))(su);
        const Expr z = (*E)({u, m, m, c});
        Form msw = a.sw_.copy();
        msw.scale(-1);
        const Expr y = (*layout_identity(U, a.space_))((*diagonal(std::move(msw)))(z));
        return ir::lower_subgraph(b, *ComposedOperator::create(y, {m}, name()));
    }

private:
    std::shared_ptr<const AdjointFiberData> data_;
};

} // namespace

namespace {

bool is_rectilinear(const FormSpace& s)
{
    return stag::axis_grids(s.manifold().geometry()).has_value();
}

// A structured mapped geometry: the fourth-order face density works on its reference grid.
bool is_grid_mapped(const FormSpace& s)
{
    return stag::reference_axis_grids(s.manifold().geometry()).has_value();
}

// One stratum of faces of the fourth-order face density: the slot of its
// fluxes, its storage mask, its normal axis b and the offsets of the cells
// on its low and high sides along b.
struct FaceStratum {
    int fslot = -1;
    unsigned mask = 0;
    int b = 0;
    int lo[3] = {0, 0, 0};
};

// What the fourth-order face density reads from the grid.
struct FaceGrid {
    int n = 1;
    int N[3] = {1, 1, 1};
    int periodic[3] = {1, 1, 1};
    stag::AxisGrid ax[3]; // positions of the primal vertices, which bound the density's cells
    bool mapped = false;  // ax is the reference grid of a mapped geometry
    stag::detail::LocalLayout fl, rl;
    int rslot = 0;
    std::vector<FaceStratum> strata;

    bool in_box(const stag::detail::LocalLayout& l, const int* q) const
    {
        for (int a = 0; a < 3; ++a)
            if (q[a] < l.g0[a] || q[a] >= l.g0[a] + l.gn[a]) return false;
        return true;
    }
    // A cell of the density (hosted on the primal complex where an axis is open) inside the domain.
    bool cell_inside(const int* q) const
    {
        for (int a = 0; a < n; ++a)
            if (!periodic[a] && (q[a] < 0 || q[a] >= N[a])) return false;
        return true;
    }
    // A face with normal b inside the domain (its boundary included).
    bool face_inside(const int* p, int b) const
    {
        for (int a = 0; a < n; ++a)
            if (!periodic[a] && (p[a] < 0 || p[a] > (a == b ? N[a] : N[a] - 1))) return false;
        return true;
    }
};

FaceGrid face_grid(const FormSpace& flux, const FormSpace& density)
{
    namespace sd = stag::detail;
    FaceGrid g;
    g.n = flux.manifold().dimension();
    DM fdm = flux.dm(), rdm = density.dm();
    PetscInt N[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetGlobalSizes(rdm, &N[0], &N[1], &N[2]));
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetBoundaryTypes(rdm, &bt[0], &bt[1], &bt[2]));
    for (int a = 0; a < g.n; ++a) {
        g.N[a] = static_cast<int>(N[a]);
        g.periodic[a] = bt[a] == DM_BOUNDARY_PERIODIC ? 1 : 0;
    }
    g.fl = sd::local_layout(fdm);
    g.rl = sd::local_layout(rdm);
    if (const auto axes = stag::axis_grids(density.manifold().geometry())) {
        for (int a = 0; a < 3; ++a) g.ax[a] = (*axes)[a];
    } else if (const auto ref = stag::reference_axis_grids(density.manifold().geometry())) {
        for (int a = 0; a < 3; ++a) g.ax[a] = (*ref)[a];
        g.mapped = true;
    }
    const auto fs = sd::slots_of(fdm, g.n), rs = sd::slots_of(rdm, g.n);
    // The two cells beside each face: the terms of d from fluxes to densities.
    const auto d = detail::exterior_derivative_stencil(g.n, flux.cells().complex, g.n - 1, 1);
    for (const auto& row : d.rows) {
        g.rslot = rs.s[row.dst][0];
        for (const auto& t : row.terms) {
            auto it = std::find_if(g.strata.begin(), g.strata.end(),
                                   [&](const FaceStratum& s) { return s.fslot == fs.s[t.src][0]; });
            // The cell at -t.off from the face; keep the one lower along the axis where the two differ.
            const int off[3] = {-t.off[0], -t.off[1], -t.off[2]};
            if (it == g.strata.end()) {
                FaceStratum s;
                s.fslot = fs.s[t.src][0];
                for (unsigned m = 0; m < (1u << g.n); ++m)
                    if (sd::stratum_index(m, g.n) == t.src) s.mask = m;
                s.b = -1;
                for (int a = 0; a < 3; ++a) s.lo[a] = off[a];
                g.strata.push_back(s);
                continue;
            }
            for (int a = 0; a < 3; ++a)
                if (off[a] != it->lo[a]) {
                    it->b = a;
                    if (off[a] < it->lo[a]) it->lo[a] = off[a];
                }
        }
    }
    return g;
}

// Weights (over twelve) of the average over a face from the averages over
// four cells of equal width, the face p cells from the low end of the four.
constexpr Scalar face_weights[5][4] = {
    {25, -23, 13, -3}, {3, 13, -5, 1}, {-1, 7, 7, -1}, {1, -5, 13, 3}, {-3, 13, -23, 25}};

// The face density as sum w[m] * R[idx[m]] of cell integrals R (cnt cells).
struct FaceWindow {
    int cnt = 0;
    int idx[4] = {};
    Scalar w[4] = {};
    bool inner[4] = {}; // the cell is inside the domain (else exterior data)
};

// A cell density of a mapped geometry as a linear combination of the cell
// integrals of the density inside the domain, sum c[t] r[idx[t]], plus data.
struct CellTerms {
    int cnt = 0;
    int idx[10] = {};
    Scalar c[10] = {};
};

// Densities and fluxes of the fourth-order face density, over the ghosted
// local layout of the fluxes.
struct FaceDensities {
    std::vector<Scalar> rho, q; // face density, F / rho_bar
    std::vector<char> ok;       // both are defined
    std::vector<FaceWindow> win;
};

class FourthOrderFaces {
public:
    FourthOrderFaces(const FaceGrid& g, const PetscScalar* r, const PetscScalar* o, const PetscScalar* re,
                     const PetscScalar* oe, const PetscScalar* f, const PetscScalar* fe)
        : g_(g), r_(r), o_(o), re_(re), oe_(oe), f_(f), fe_(fe)
    {
        if (g_.mapped) reference_densities();
        const auto& l = g_.fl;
        const std::size_t size = static_cast<std::size_t>(l.gn[0]) * l.gn[1] * l.gn[2] * l.epe;
        d_.rho.assign(size, 0);
        d_.q.assign(size, 0);
        d_.ok.assign(size, 0);
        d_.win.assign(size, FaceWindow{});
        for (const auto& s : g_.strata)
            for (int k = l.g0[2]; k < l.g0[2] + l.gn[2]; ++k)
                for (int j = l.g0[1]; j < l.g0[1] + l.gn[1]; ++j)
                    for (int i = l.g0[0]; i < l.g0[0] + l.gn[0]; ++i) {
                        const int p[3] = {i, j, k};
                        const int fi = l.index(i, j, k, s.fslot);
                        const bool inside = g_.face_inside(p, s.b);
                        if (!inside && !fe_) continue;
                        FaceWindow w;
                        if (!window(s, p, w)) continue;
                        Scalar rb = 0;
                        for (int m = 0; m < w.cnt; ++m) rb += w.w[m] * R(w.idx[m], w.inner[m]);
                        if (rb == Scalar(0)) continue;
                        d_.win[static_cast<std::size_t>(fi)] = w;
                        d_.rho[static_cast<std::size_t>(fi)] = rb;
                        d_.q[static_cast<std::size_t>(fi)] = (inside ? f_[fi] : fe_[fi]) / rb;
                        d_.ok[static_cast<std::size_t>(fi)] = 1;
                    }
    }

    // The differences of C along each axis tangent to the face fi (position p of stratum s): Delta_c v =
    // sum_t delta_t v_(g_t) of the face densities and sum_t eps_t q_(g_t) of the fluxes over the densities,
    // with C = sum_c Delta_c rho Delta_c q / div_c.
    struct Diff {
        int cnt = 0;
        int g[3] = {};
        Scalar delta[3] = {};
        Scalar eps[3] = {};
        Scalar div = 48;
        bool inside[3] = {}; // the face g_t is inside the domain (else its flux is exterior data)
    };
    // The differences of the face at p (up to one per axis tangent to it); false where X is not defined.
    bool differences(const FaceStratum& s, const int* p, std::vector<Diff>& out) const
    {
        out.clear();
        const auto& l = g_.fl;
        const int fi = l.index(p[0], p[1], p[2], s.fslot);
        if (!d_.ok[static_cast<std::size_t>(fi)]) return false;
        for (int c = 0; c < g_.n; ++c) {
            if (c == s.b) continue;
            auto at = [&](int step) {
                int q[3] = {p[0], p[1], p[2]};
                q[c] += step;
                if (!g_.in_box(l, q)) return -1;
                const int gi = l.index(q[0], q[1], q[2], s.fslot);
                return d_.ok[static_cast<std::size_t>(gi)] ? gi : -1;
            };
            const int m1 = at(-1), p1 = at(1);
            Diff D;
            int steps[3] = {0, 0, 0};
            if (m1 >= 0 && p1 >= 0) {
                D.cnt = 2;
                D.g[0] = p1, D.g[1] = m1;
                D.delta[0] = 1, D.delta[1] = -1;
                steps[0] = 1;
                steps[1] = -1;
            } else if (p1 >= 0 && at(2) >= 0) {
                D.cnt = 3;
                D.g[0] = fi, D.g[1] = p1, D.g[2] = at(2);
                D.delta[0] = -3, D.delta[1] = 4, D.delta[2] = -1;
                steps[1] = 1;
                steps[2] = 2;
            } else if (m1 >= 0 && at(-2) >= 0) {
                D.cnt = 3;
                D.g[0] = fi, D.g[1] = m1, D.g[2] = at(-2);
                D.delta[0] = 3, D.delta[1] = -4, D.delta[2] = 1;
                steps[1] = -1;
                steps[2] = -2;
            } else {
                continue;
            }
            // C = sum_c w_c^2 / 12 rho' (q / w_c)' w_c over the face of width
            // w_c (q = F / rho_bar holds the face's measure): with uniform
            // cells Delta = 2 w_c f', so Delta rho Delta q / 48. With uniform
            // dual cells, delta = w_c times the weights of the derivative at
            // the face's centre from the faces' averages, and eps = delta
            // scaled by the ratio of the face's width to theirs.
            for (int t = 0; t < D.cnt; ++t) {
                D.eps[t] = D.delta[t];
                int q[3] = {p[0], p[1], p[2]};
                q[c] += steps[t];
                D.inside[t] = g_.face_inside(q, s.b);
            }
            const stag::AxisGrid& G = g_.ax[c];
            if (G.irregular()) {
                Real lo[3], hi[3], w[3];
                for (int t = 0; t < D.cnt; ++t) {
                    lo[t] = G.vertex(p[c] + steps[t]);
                    hi[t] = G.vertex(p[c] + steps[t] + 1);
                }
                const Real x0 = G.vertex(p[c]), x1 = G.vertex(p[c] + 1), xm = Real(0.5) * (x0 + x1);
                stag::detail::moment_weights(D.cnt, lo, hi, xm, xm, 1, w);
                for (int t = 0; t < D.cnt; ++t) {
                    D.delta[t] = w[t] * (x1 - x0);
                    D.eps[t] = D.delta[t] * (x1 - x0) / (hi[t] - lo[t]);
                }
                D.div = 12;
            }
            out.push_back(D);
        }
        return true;
    }

    // X at the face fi (position p of stratum s), and with dx the derivative
    // dX / d rho_bar(g) for each face g it reads, as (g, value) pairs.
    Scalar velocity(const FaceStratum& s, const int* p, std::vector<std::pair<int, Scalar>>* dx) const
    {
        const auto& l = g_.fl;
        const int fi = l.index(p[0], p[1], p[2], s.fslot);
        std::vector<Diff> diffs;
        if (!differences(s, p, diffs)) return 0;
        const Scalar rf = d_.rho[static_cast<std::size_t>(fi)];
        const Scalar F = rf * d_.q[static_cast<std::size_t>(fi)];
        Scalar C = 0;
        for (const Diff& D : diffs) {
            Scalar dr = 0, dq = 0;
            for (int t = 0; t < D.cnt; ++t) {
                dr += D.delta[t] * d_.rho[static_cast<std::size_t>(D.g[t])];
                dq += D.eps[t] * d_.q[static_cast<std::size_t>(D.g[t])];
            }
            C += dr * dq / D.div;
            if (dx) {
                // dC / d rho_g = (delta_g Delta q - eps_g Delta rho q_g / rho_g) / div.
                for (int t = 0; t < D.cnt; ++t) {
                    const std::size_t gg = static_cast<std::size_t>(D.g[t]);
                    const Scalar dC = (D.delta[t] * dq - D.eps[t] * dr * d_.q[gg] / d_.rho[gg]) / D.div;
                    dx->emplace_back(D.g[t], -dC / rf);
                }
            }
        }
        const Scalar X = (F - C) / rf;
        if (dx) dx->emplace_back(fi, -X / rf);
        return X;
    }

    // The face density of a direction u of rho (host array over the ghosted local layout of the densities) at
    // the face fi, without the exterior data: the window of fi read with u.
    Scalar direction(int fi, const PetscScalar* u) const
    {
        const FaceWindow& w = d_.win[static_cast<std::size_t>(fi)];
        Scalar a = 0;
        for (int m = 0; m < w.cnt; ++m) {
            if (g_.mapped) {
                const CellTerms& T = cell_terms(w.idx[m], w.inner[m]);
                for (int t = 0; t < T.cnt; ++t) a += w.w[m] * T.c[t] * u[T.idx[t]];
            } else if (w.inner[m]) {
                a += w.w[m] * u[w.idx[m]] / o_[w.idx[m]];
            }
        }
        return a;
    }
    // The transpose of direction(): z (ghosted local layout of the densities) += g * d direction(fi) / d u.
    void direction_transpose(int fi, Scalar g, PetscScalar* z) const
    {
        const FaceWindow& w = d_.win[static_cast<std::size_t>(fi)];
        for (int m = 0; m < w.cnt; ++m) {
            if (g_.mapped) {
                const CellTerms& T = cell_terms(w.idx[m], w.inner[m]);
                for (int t = 0; t < T.cnt; ++t) z[T.idx[t]] += g * w.w[m] * T.c[t];
            } else if (w.inner[m]) {
                z[w.idx[m]] += g * w.w[m] / o_[w.idx[m]];
            }
        }
    }

    const FaceDensities& densities() const { return d_; }

    // On a mapped geometry: the dependence of the density of the cell at idx
    // (inside, or exterior data) on the cell integrals inside the domain.
    const CellTerms& cell_terms(int idx, bool inner) const
    {
        return (inner ? terms_ : terms_ext_)[static_cast<std::size_t>(idx)];
    }

private:
    // The density of the cell at idx (inside, or exterior data): R / M on a
    // rectilinear geometry, the corrected reference average on a mapped one.
    Scalar R(int idx, bool inner) const
    {
        if (g_.mapped) return (inner ? rt_ : rt_ext_)[static_cast<std::size_t>(idx)];
        return Rp(idx, inner);
    }
    // R / M: the average of rho over the physical cell.
    Scalar Rp(int idx, bool inner) const { return inner ? r_[idx] / o_[idx] : re_[idx] / oe_[idx]; }

    // On a mapped geometry the windows interpolate along the reference grid,
    // so they need the averages of the physical density rho over reference
    // cells. R / M is the ratio <rho J> / <J> of reference averages (J the
    // Jacobian determinant of the map, <J> = M / |reference cell|), and
    // <rho J> = <rho> <J> + sum_c w_c^2 / 12 d_c rho d_c J + O(h^4) along
    // each axis c of width w_c, so
    //   <rho> = R / M - sum_c w_c^2 / 12 d_c rho d_c <J> / <J>,
    // with the derivatives at the cell's centre from the averages of three
    // cells along c (centred, else one-sided; skipped where there are none).
    void reference_densities()
    {
        const auto& l = g_.rl;
        const std::size_t size = static_cast<std::size_t>(l.gn[0]) * l.gn[1] * l.gn[2] * l.epe;
        rt_.assign(size, 0);
        rt_ext_.assign(size, 0);
        terms_.assign(size, CellTerms{});
        terms_ext_.assign(size, CellTerms{});
        auto usable = [&](const int* q, int& idx, bool& inner) {
            if (!g_.in_box(l, q)) return false;
            idx = l.index(q[0], q[1], q[2], g_.rslot);
            inner = g_.cell_inside(q);
            if (inner) return o_[idx] != Scalar(0);
            return re_ != nullptr && oe_ != nullptr && oe_[idx] != Scalar(0);
        };
        auto jac = [&](const int* q, int idx, bool inner) {
            Real ref = 1;
            for (int a = 0; a < g_.n; ++a) ref *= g_.ax[a].vertex(q[a] + 1) - g_.ax[a].vertex(q[a]);
            return (inner ? o_[idx] : oe_[idx]) / ref;
        };
        for (int k = l.g0[2]; k < l.g0[2] + l.gn[2]; ++k)
            for (int j = l.g0[1]; j < l.g0[1] + l.gn[1]; ++j)
                for (int i = l.g0[0]; i < l.g0[0] + l.gn[0]; ++i) {
                    const int q[3] = {i, j, k};
                    int idx = 0;
                    bool inner = false;
                    if (!usable(q, idx, inner)) continue;
                    CellTerms T;
                    auto add = [&](int at, bool in, Scalar c) {
                        if (!in) return; // exterior data: no dependence on rho
                        T.idx[T.cnt] = at;
                        T.c[T.cnt] = c / o_[at];
                        ++T.cnt;
                    };
                    Scalar value = Rp(idx, inner);
                    add(idx, inner, 1);
                    const Scalar J0 = jac(q, idx, inner);
                    for (int c = 0; c < g_.n; ++c) {
                        int cells[3] = {};
                        bool in[3] = {};
                        int start = 0;
                        bool found = false;
                        for (int s0 : {-1, 0, -2}) {
                            found = true;
                            for (int t = 0; t < 3 && found; ++t) {
                                int r[3] = {q[0], q[1], q[2]};
                                r[c] += s0 + t;
                                found = usable(r, cells[t], in[t]);
                            }
                            if (found) {
                                start = s0;
                                break;
                            }
                        }
                        if (!found) continue;
                        const stag::AxisGrid& G = g_.ax[c];
                        Real lo[3], hi[3], w[3];
                        for (int t = 0; t < 3; ++t) {
                            lo[t] = G.vertex(q[c] + start + t);
                            hi[t] = G.vertex(q[c] + start + t + 1);
                        }
                        const Real width = G.vertex(q[c] + 1) - G.vertex(q[c]);
                        const Real xm = G.vertex(q[c]) + Real(0.5) * width;
                        if (!stag::detail::moment_weights(3, lo, hi, xm, xm, 1, w)) continue;
                        Scalar dJ = 0;
                        for (int t = 0; t < 3; ++t) {
                            int r[3] = {q[0], q[1], q[2]};
                            r[c] += start + t;
                            dJ += w[t] * jac(r, cells[t], in[t]);
                        }
                        const Scalar K = width * width / 12 * dJ / J0;
                        for (int t = 0; t < 3; ++t) {
                            value -= K * w[t] * Rp(cells[t], in[t]);
                            add(cells[t], in[t], -K * w[t]);
                        }
                    }
                    (inner ? rt_ : rt_ext_)[static_cast<std::size_t>(idx)] = value;
                    (inner ? terms_ : terms_ext_)[static_cast<std::size_t>(idx)] = T;
                }
    }

    // The cells of the face density at p: four cells along b, centred if
    // they are usable, else shifted towards the side that has them, else the
    // two cells beside the face, else the one that is usable.
    bool window(const FaceStratum& s, const int* p, FaceWindow& w) const
    {
        auto cell = [&](int j, int& idx, bool& inner) {
            int q[3] = {p[0] + s.lo[0], p[1] + s.lo[1], p[2] + s.lo[2]};
            q[s.b] += j;
            if (!g_.in_box(g_.rl, q)) return false;
            idx = g_.rl.index(q[0], q[1], q[2], g_.rslot);
            inner = g_.cell_inside(q);
            if (inner) return o_[idx] != Scalar(0);
            return re_ != nullptr && oe_ != nullptr && oe_[idx] != Scalar(0);
        };
        // Cell j = 0 is the low neighbour, 1 the high one.
        static constexpr int order[5] = {2, 1, 3, 0, 4};
        for (int p0 : order) {
            FaceWindow t;
            bool ok = true;
            for (int m = 0; m < 4 && ok; ++m) {
                ok = cell(1 - p0 + m, t.idx[m], t.inner[m]);
                t.w[m] = face_weights[p0][m] / Scalar(12);
            }
            if (ok) {
                t.cnt = 4;
                if (g_.ax[s.b].irregular()) positional(s, p, 1 - p0, t);
                w = t;
                return true;
            }
        }
        FaceWindow t;
        const bool a = cell(0, t.idx[0], t.inner[0]);
        int ib = 0;
        bool inb = false;
        const bool b = cell(1, ib, inb);
        if (a && b) {
            t.cnt = 2;
            t.idx[1] = ib;
            t.inner[1] = inb;
            t.w[0] = t.w[1] = Scalar(0.5);
            if (g_.ax[s.b].irregular()) positional(s, p, 0, t);
        } else if (a || b) {
            t.cnt = 1;
            if (b) {
                t.idx[0] = ib;
                t.inner[0] = inb;
            }
            t.w[0] = 1;
        } else {
            return false;
        }
        w = t;
        return true;
    }

    // With uniform dual cells along b the cells next to the boundary are
    // 3h/2 wide: the weights of the face average of the polynomial matching
    // the averages over the cells j0 .. j0 + cnt - 1 (j = 0 is the low
    // neighbour of the face), at their positions.
    void positional(const FaceStratum& s, const int* p, int j0, FaceWindow& t) const
    {
        const stag::AxisGrid& G = g_.ax[s.b];
        const int q0 = p[s.b] + s.lo[s.b];
        Real lo[4], hi[4], w[4];
        for (int m = 0; m < t.cnt; ++m) {
            lo[m] = G.vertex(q0 + j0 + m);
            hi[m] = G.vertex(q0 + j0 + m + 1);
        }
        const Real xf = G.vertex(q0 + 1);
        if (stag::detail::moment_weights(t.cnt, lo, hi, xf, xf, 0, w))
            for (int m = 0; m < t.cnt; ++m) t.w[m] = w[m];
    }

    const FaceGrid& g_;
    const PetscScalar *r_, *o_, *re_, *oe_, *f_, *fe_;
    std::vector<Scalar> rt_, rt_ext_;           // mapped: densities of the cells inside / exterior
    std::vector<CellTerms> terms_, terms_ext_; // mapped: their dependence on rho
    FaceDensities d_;
};

// Host views of what the fourth-order face density reads.
struct FaceArrays {
    FaceArrays(const Form& F, const Form& rho, const Form& one)
        : fl(F.local_vec()), rl(rho.local_vec()), ol(one.local_vec()),
          fe(F.has_exterior_values() ? F.exterior_vec() : nullptr),
          re(rho.has_exterior_values() ? rho.exterior_vec() : nullptr),
          oe(one.has_exterior_values() ? one.exterior_vec() : nullptr)
    {
        DECLIB_PETSC(VecGetArrayRead(fl, &f));
        DECLIB_PETSC(VecGetArrayRead(rl, &r));
        DECLIB_PETSC(VecGetArrayRead(ol, &o));
        if (fe) DECLIB_PETSC(VecGetArrayRead(fe, &fx));
        if (re) DECLIB_PETSC(VecGetArrayRead(re, &rx));
        if (oe) DECLIB_PETSC(VecGetArrayRead(oe, &ox));
    }
    ~FaceArrays()
    {
        if (oe) VecRestoreArrayRead(oe, &ox);
        if (re) VecRestoreArrayRead(re, &rx);
        if (fe) VecRestoreArrayRead(fe, &fx);
        VecRestoreArrayRead(ol, &o);
        VecRestoreArrayRead(rl, &r);
        VecRestoreArrayRead(fl, &f);
    }
    FaceArrays(const FaceArrays&) = delete;
    FaceArrays& operator=(const FaceArrays&) = delete;

    Vec fl, rl, ol, fe, re, oe;
    const PetscScalar *f = nullptr, *r = nullptr, *o = nullptr, *fx = nullptr, *rx = nullptr, *ox = nullptr;
};

} // namespace

namespace {

// A number with two infinitesimal parts and their product: the first and second derivatives of a face's X in
// two directions at once.
struct Hyper {
    Scalar v = 0, a = 0, b = 0, ab = 0;
};
Hyper operator+(const Hyper& x, const Hyper& y) { return {x.v + y.v, x.a + y.a, x.b + y.b, x.ab + y.ab}; }
Hyper operator-(const Hyper& x, const Hyper& y) { return {x.v - y.v, x.a - y.a, x.b - y.b, x.ab - y.ab}; }
Hyper operator*(Scalar c, const Hyper& x) { return {c * x.v, c * x.a, c * x.b, c * x.ab}; }
Hyper operator*(const Hyper& x, const Hyper& y)
{
    return {x.v * y.v, x.a * y.v + x.v * y.a, x.b * y.v + x.v * y.b, x.ab * y.v + x.a * y.b + x.b * y.a + x.v * y.ab};
}
Hyper operator/(const Hyper& x, const Hyper& y)
{
    // x * (1 / y), with 1 / y = (1/v, -a/v^2, -b/v^2, 2ab/v^3 - ab_y/v^2).
    const Scalar iv = Scalar(1) / y.v;
    const Hyper r{iv, -y.a * iv * iv, -y.b * iv * iv, (2 * y.a * y.b * iv - y.ab) * iv * iv};
    return x * r;
}

} // namespace

// The face velocities X = F / rho_bar at a point (F, rho), face by face as functions of the face densities rho_bar
// and the fluxes of their stencils, for the derivatives of the graph node: X_f = (F_f - C_f) / rho_bar_f with
// C_f = sum_c (sum_t delta_t rho_bar_t) (sum_t eps_t F_t / rho_bar_t) / div_c (order 4; C = 0 for order 2). The
// stencils and the data are those of the point; the directions carry no data. Holds host views of the forms
// while it lives.
// The lowering of X = F / rho_bar for the stencil representation: with the
// face density of order 2 on a periodic grid, X = F (i_E 1) / (i_E rho) with
// the rows of the centered interior product (fixed vector E) and i_E 1 as a
// coefficient. Walls (exterior values of F and rho, the data of X) and the
// face density of order 4 stay opaque.
class DensityVelocityLowering {
public:
    static bool lower(const DensityWeightedVelocity& w, ir::NodeBuilder& b)
    {
        if (w.order_ != 2 || b.inputs() != 2) return false;
        const int n = w.flux_->manifold().dimension();
        DM fdm = w.flux_->dm();
        DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
        DECLIB_PETSC(DMStagGetBoundaryTypes(fdm, &bt[0], &bt[1], &bt[2]));
        for (int a = 0; a < n; ++a)
            if (bt[a] != DM_BOUNDARY_PERIODIC) return false;
        if (!w.lowered_) {
            w.lowered_ = true;
            const OpPtr A = w.ip_->fix_left(w.E_);
            Mat M = A->assemble(MATAIJ);
            w.num_rows_ = ir::MatrixStencil::create(M, A->range()->dm(), A->domain()->dm(), n,
                                                    "centered interior product weights");
            DECLIB_PETSC(MatDestroy(&M));
        }
        if (!w.num_rows_) return false;
        ir::Program& p = b.program();
        const int F = b.input(0), rho = b.input(1);
        const int den = p.add_coefficient(w.den_.local_vec(), fdm, true, "i_E 1 (centered)");
        for (const auto& r : w.num_rows_->rows()) {
            const ir::Ref num = w.num_rows_->sum(p, r, rho, [&](const ir::MatrixStencil::Term& t) {
                return p.read(rho, t.stratum, t.component, t.offset);
            });
            if (num < 0) return false;
            b.assign(r.stratum, r.component,
                     p.divide(p.multiply(p.read(F, r.stratum, r.component), p.read(den, r.stratum, r.component)),
                              num));
        }
        return true;
    }
};

class DensityVelocityTerms {
public:
    DensityVelocityTerms(const DensityWeightedVelocity& w, const Form& F, const Form& rho)
        : w_(w), fdm_(w.flux_->dm()), rdm_(w.density_->dm()), fl_(stag::detail::local_layout(fdm_))
    {
        w_.sync_one(rho);
        if (w_.order_ == 4) {
            g_ = std::make_unique<FaceGrid>(face_grid(*w_.flux_, *w_.density_));
            h_ = std::make_unique<FaceArrays>(F, rho, w_.one_);
            faces_ = std::make_unique<FourthOrderFaces>(*g_, h_->r, h_->o, h_->rx, h_->ox, h_->f, h_->fx);
            build4();
        } else {
            build2(F, rho);
        }
    }

    // y += the first derivative in F along dF (a form of the flux space), at the owned faces.
    void flux_derivative(const Form& dF, Form& y) const
    {
        Vec dl = dF.local_vec();
        const PetscScalar* d = nullptr;
        DECLIB_PETSC(VecGetArrayRead(dl, &d));
        each(y, [&](const Face& f, std::vector<Hyper>& rb, std::vector<Hyper>& Fs) {
            for (int t = 0; t < f.cnt; ++t) Fs[t].a = inside(f, t) ? d[at(f, t)] : 0;
            return value(f, rb, Fs).a;
        });
        DECLIB_PETSC(VecRestoreArrayRead(dl, &d));
    }
    // z = the transpose of flux_derivative(): z_h = sum_f wt_f dX_f / dF_h.
    void flux_derivative_transpose(const Form& wt, Form& z) const
    {
        scatter_flux(wt, z, [&](const Face& f, int h, std::vector<Hyper>& rb, std::vector<Hyper>& Fs) {
            (void)rb;
            Fs[h].a = 1;
            return value(f, rb, Fs).a;
        });
    }
    // y = d^2 X [v, u] with v, u each in F (in_rho false) or in rho (true).
    void second(bool v_rho, const Form& v, bool u_rho, const Form& u, Form& y) const
    {
        Direction dv(*this, v, v_rho), du(*this, u, u_rho);
        each(y, [&](const Face& f, std::vector<Hyper>& rb, std::vector<Hyper>& Fs) {
            for (int t = 0; t < f.cnt; ++t) {
                (v_rho ? rb : Fs)[t].a = dv(f, t);
                (u_rho ? rb : Fs)[t].b += du(f, t);
            }
            return value(f, rb, Fs).ab;
        });
    }
    // z (in rho if z_rho, else in F) with <z, u> = <wt, d^2 X [v, u]>.
    void second_transpose(bool v_rho, const Form& v, const Form& wt, bool z_rho, Form& z) const
    {
        Direction dv(*this, v, v_rho);
        auto fn = [&](const Face& f, int h, std::vector<Hyper>& rb, std::vector<Hyper>& Fs) {
            for (int t = 0; t < f.cnt; ++t) (v_rho ? rb : Fs)[t].a = dv(f, t);
            (z_rho ? rb : Fs)[h].b += 1;
            return value(f, rb, Fs).ab;
        };
        if (z_rho)
            scatter_density(wt, z, fn);
        else
            scatter_flux(wt, z, fn);
    }

private:
    struct Face {
        int fi = 0;     // local index of the owned face
        int first = 0;  // its stencil: pos_[first .. first + cnt)
        int cnt = 0;
        int dfirst = 0; // its differences: diffs_[dfirst .. dfirst + dcnt)
        int dcnt = 0;
    };
    struct Diff {
        int cnt = 0;
        int pos[3] = {};
        Scalar delta[3] = {}, eps[3] = {};
        Scalar div = 48;
    };
    // One stencil face: its local index, whether it is inside the domain (else its flux is exterior data), and
    // the face density and flux of the point.
    struct Slot {
        int fi = 0;
        bool inside = true;
        Scalar rb = 0, F = 0;
    };

    // The face densities of a direction of rho (without data), or the fluxes of a direction of F (inside faces
    // only), at the stencil faces.
    class Direction {
    public:
        Direction(const DensityVelocityTerms& t, const Form& x, bool rho) : t_(t), rho_(rho)
        {
            if (rho && t.w_.order_ == 2) {
                // (i_E x) / (i_E 1) with the data of x cleared.
                Form xc = x.copy();
                xc.clear_data();
                Form a = t.w_.ip_->range()->zeros();
                t.w_.ip_->apply(t.w_.E_, xc, a);
                DECLIB_PETSC(VecPointwiseDivide(a.global_vec(), a.global_vec(), t.w_.den_.global_vec()));
                held_ = std::make_unique<Form>(std::move(a));
                vec_ = held_->local_vec();
            } else {
                vec_ = x.local_vec();
            }
            DECLIB_PETSC(VecGetArrayRead(vec_, &x_));
        }
        ~Direction() { VecRestoreArrayRead(vec_, &x_); }
        Direction(const Direction&) = delete;
        Direction& operator=(const Direction&) = delete;
        Scalar operator()(const Face& f, int t) const
        {
            const Slot& s = t_.slots_[static_cast<std::size_t>(f.first + t)];
            if (!rho_) return s.inside ? x_[s.fi] : Scalar(0);
            if (t_.w_.order_ == 2) return x_[s.fi];
            return t_.faces_->direction(s.fi, x_);
        }

    private:
        const DensityVelocityTerms& t_;
        bool rho_;
        std::unique_ptr<Form> held_;
        Vec vec_ = nullptr;
        const PetscScalar* x_ = nullptr;
    };

    bool inside(const Face& f, int t) const { return slots_[static_cast<std::size_t>(f.first + t)].inside; }
    int at(const Face& f, int t) const { return slots_[static_cast<std::size_t>(f.first + t)].fi; }

    template <class T>
    T value(const Face& f, const std::vector<T>& rb, const std::vector<T>& Fs) const
    {
        T C{};
        for (int k = 0; k < f.dcnt; ++k) {
            const Diff& D = diffs_[static_cast<std::size_t>(f.dfirst + k)];
            T dr{}, dq{};
            for (int t = 0; t < D.cnt; ++t) {
                const std::size_t q = static_cast<std::size_t>(D.pos[t]);
                dr = dr + D.delta[t] * rb[q];
                dq = dq + D.eps[t] * (Fs[q] / rb[q]);
            }
            C = C + (Scalar(1) / D.div) * (dr * dq);
        }
        return (Fs[0] - C) / rb[0];
    }

    // y_f = fn(face, rb, F) at the owned faces, with rb and F the point's values (no infinitesimal parts).
    template <class Fn>
    void each(Form& y, Fn&& fn) const
    {
        Vec yl = nullptr;
        DECLIB_PETSC(DMGetLocalVector(fdm_, &yl));
        DECLIB_PETSC(VecSet(yl, 0));
        PetscScalar* yy = nullptr;
        DECLIB_PETSC(VecGetArray(yl, &yy));
        std::vector<Hyper> rb, Fs;
        for (const Face& f : faces_list_) {
            load(f, rb, Fs);
            yy[f.fi] = fn(f, rb, Fs);
        }
        DECLIB_PETSC(VecRestoreArray(yl, &yy));
        DECLIB_PETSC(DMLocalToGlobal(fdm_, yl, INSERT_VALUES, y.global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(fdm_, &yl));
        y.clear_data();
    }
    void load(const Face& f, std::vector<Hyper>& rb, std::vector<Hyper>& Fs) const
    {
        rb.assign(static_cast<std::size_t>(f.cnt), Hyper{});
        Fs.assign(static_cast<std::size_t>(f.cnt), Hyper{});
        for (int t = 0; t < f.cnt; ++t) {
            const Slot& s = slots_[static_cast<std::size_t>(f.first + t)];
            rb[static_cast<std::size_t>(t)].v = s.rb;
            Fs[static_cast<std::size_t>(t)].v = s.F;
        }
    }
    // z_h = sum_f wt_f fn(f, h) over the inside stencil faces h of the owned faces f, summed over the ranks.
    template <class Fn>
    void scatter_flux(const Form& wt, Form& z, Fn&& fn) const
    {
        const PetscScalar* w = nullptr;
        Vec wl = wt.local_vec();
        DECLIB_PETSC(VecGetArrayRead(wl, &w));
        Vec zl = nullptr;
        DECLIB_PETSC(DMGetLocalVector(fdm_, &zl));
        DECLIB_PETSC(VecSet(zl, 0));
        PetscScalar* zz = nullptr;
        DECLIB_PETSC(VecGetArray(zl, &zz));
        std::vector<Hyper> rb, Fs;
        for (const Face& f : faces_list_)
            for (int h = 0; h < f.cnt; ++h) {
                if (!inside(f, h)) continue;
                load(f, rb, Fs);
                zz[at(f, h)] += w[f.fi] * fn(f, h, rb, Fs);
            }
        DECLIB_PETSC(VecRestoreArray(zl, &zz));
        DECLIB_PETSC(VecRestoreArrayRead(wl, &w));
        DECLIB_PETSC(VecSet(z.global_vec(), 0));
        DECLIB_PETSC(DMLocalToGlobal(fdm_, zl, ADD_VALUES, z.global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(fdm_, &zl));
        z.clear_data();
    }
    // z = the transpose of the face densities of a direction: g_h = sum_f wt_f fn(f, h) at the stencil faces h,
    // then back to the densities.
    template <class Fn>
    void scatter_density(const Form& wt, Form& z, Fn&& fn) const
    {
        const PetscScalar* w = nullptr;
        Vec wl = wt.local_vec();
        DECLIB_PETSC(VecGetArrayRead(wl, &w));
        std::vector<std::pair<int, Scalar>> g; // (local face, sum)
        std::vector<Hyper> rb, Fs;
        for (const Face& f : faces_list_)
            for (int h = 0; h < f.cnt; ++h) {
                load(f, rb, Fs);
                g.emplace_back(at(f, h), w[f.fi] * fn(f, h, rb, Fs));
            }
        DECLIB_PETSC(VecRestoreArrayRead(wl, &w));
        if (w_.order_ == 2) {
            // Owned faces only: K^T (g / (i_E 1)).
            Form G = w_.ip_->range()->zeros();
            Vec gl = nullptr;
            DECLIB_PETSC(DMGetLocalVector(fdm_, &gl));
            DECLIB_PETSC(VecSet(gl, 0));
            PetscScalar* gg = nullptr;
            DECLIB_PETSC(VecGetArray(gl, &gg));
            for (const auto& [fi, v] : g) gg[fi] += v;
            DECLIB_PETSC(VecRestoreArray(gl, &gg));
            DECLIB_PETSC(DMLocalToGlobal(fdm_, gl, ADD_VALUES, G.global_vec()));
            DECLIB_PETSC(DMRestoreLocalVector(fdm_, &gl));
            DECLIB_PETSC(VecPointwiseDivide(G.global_vec(), G.global_vec(), w_.den_.global_vec()));
            w_.ip_->fix_left(w_.E_)->apply_transpose(G, z);
            z.clear_data();
            return;
        }
        Vec zl = nullptr;
        DECLIB_PETSC(DMGetLocalVector(rdm_, &zl));
        DECLIB_PETSC(VecSet(zl, 0));
        PetscScalar* zz = nullptr;
        DECLIB_PETSC(VecGetArray(zl, &zz));
        for (const auto& [fi, v] : g) faces_->direction_transpose(fi, v, zz);
        DECLIB_PETSC(VecRestoreArray(zl, &zz));
        DECLIB_PETSC(VecSet(z.global_vec(), 0));
        DECLIB_PETSC(DMLocalToGlobal(rdm_, zl, ADD_VALUES, z.global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(rdm_, &zl));
        z.clear_data();
    }

    // Order 2: X_f = F_f / (num_f / den_f) at each owned face with num_f nonzero.
    void build2(const Form& F, const Form& rho)
    {
        w_.ip_->apply(w_.E_, rho, w_.num_);
        const PetscScalar *f = nullptr, *nm = nullptr, *dn = nullptr;
        Vec Fl = F.local_vec(), nl = w_.num_.local_vec(), dl = w_.den_.local_vec();
        DECLIB_PETSC(VecGetArrayRead(Fl, &f));
        DECLIB_PETSC(VecGetArrayRead(nl, &nm));
        DECLIB_PETSC(VecGetArrayRead(dl, &dn));
        const int n = w_.flux_->manifold().dimension();
        const auto fs = stag::detail::slots_of(fdm_, n);
        for (unsigned T = 0; T < (1u << n); ++T) {
            if (std::popcount(T) != n - 1 && w_.flux_->cells().complex == Complex::Primal) continue;
            if (std::popcount(T) != 1 && w_.flux_->cells().complex == Complex::Dual) continue;
            const int st = stag::detail::stratum_index(T, n);
            const int slot = fs.s[st][0];
            if (slot < 0) continue;
            const auto box = stag::detail::owned_cells(fdm_, T);
            for (int k = box.lo[2]; k < box.hi[2]; ++k)
                for (int j = box.lo[1]; j < box.hi[1]; ++j)
                    for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                        const int fi = fl_.index(i, j, k, slot);
                        if (nm[fi] == Scalar(0)) continue;
                        Face face;
                        face.fi = fi;
                        face.first = static_cast<int>(slots_.size());
                        face.cnt = 1;
                        slots_.push_back(Slot{fi, true, nm[fi] / dn[fi], f[fi]});
                        faces_list_.push_back(face);
                    }
        }
        DECLIB_PETSC(VecRestoreArrayRead(dl, &dn));
        DECLIB_PETSC(VecRestoreArrayRead(nl, &nm));
        DECLIB_PETSC(VecRestoreArrayRead(Fl, &f));
    }

    // Order 4: the stencils of FourthOrderFaces::velocity() at the owned faces inside the domain.
    void build4()
    {
        const auto& d = faces_->densities();
        const auto& l = g_->fl;
        std::vector<FourthOrderFaces::Diff> diffs;
        for (const auto& s : g_->strata) {
            const auto box = stag::detail::owned_cells(fdm_, s.mask);
            for (int k = box.lo[2]; k < box.hi[2]; ++k)
                for (int j = box.lo[1]; j < box.hi[1]; ++j)
                    for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                        const int p[3] = {i, j, k};
                        if (!g_->face_inside(p, s.b)) continue;
                        if (!faces_->differences(s, p, diffs)) continue;
                        Face face;
                        face.fi = l.index(i, j, k, s.fslot);
                        face.first = static_cast<int>(slots_.size());
                        face.dfirst = static_cast<int>(diffs_.size());
                        auto slot_of = [&](int gi, bool in) {
                            for (int t = 0; t < face.cnt; ++t)
                                if (slots_[static_cast<std::size_t>(face.first + t)].fi == gi) return t;
                            const std::size_t u = static_cast<std::size_t>(gi);
                            slots_.push_back(Slot{gi, in, d.rho[u], d.rho[u] * d.q[u]});
                            return face.cnt++;
                        };
                        (void)slot_of(face.fi, true);
                        for (const auto& D : diffs) {
                            Diff e;
                            e.cnt = D.cnt;
                            e.div = D.div;
                            for (int t = 0; t < D.cnt; ++t) {
                                e.pos[t] = slot_of(D.g[t], D.inside[t]);
                                e.delta[t] = D.delta[t];
                                e.eps[t] = D.eps[t];
                            }
                            diffs_.push_back(e);
                            ++face.dcnt;
                        }
                        faces_list_.push_back(face);
                    }
        }
    }

    const DensityWeightedVelocity& w_;
    DM fdm_, rdm_;
    stag::detail::LocalLayout fl_;
    std::unique_ptr<FaceGrid> g_;
    std::unique_ptr<FaceArrays> h_;
    std::unique_ptr<FourthOrderFaces> faces_;
    std::vector<Face> faces_list_;
    std::vector<Slot> slots_;
    std::vector<Diff> diffs_;
};

namespace {

// The first derivative of the node in F at (F, rho): linear in F, so also its value map.
class DensityVelocityFluxPartial final : public LinearOperator {
public:
    DensityVelocityFluxPartial(std::shared_ptr<const DensityWeightedVelocity> w, const Form& F, const Form& rho)
        : w_(std::move(w)), F_(&F), rho_(&rho)
    {
    }
    const SpacePtr& domain() const noexcept override { return w_->flux_space(); }
    const SpacePtr& range() const noexcept override { return w_->flux_space(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DensityVelocityTerms(*w_, *F_, *rho_).flux_derivative(x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        DensityVelocityTerms(*w_, *F_, *rho_).flux_derivative_transpose(y, x);
    }
    PetscObjectState cache_key() const override { return F_->state() + rho_->state(); }
    std::string name() const override { return "d(F / rho_bar) / dF"; }

private:
    std::shared_ptr<const DensityWeightedVelocity> w_;
    const Form *F_, *rho_;
};

// X = F / rho_bar as a node of (F, rho).
class DensityVelocityNode final : public NaryOperator {
public:
    explicit DensityVelocityNode(std::shared_ptr<const DensityWeightedVelocity> w) : w_(std::move(w)) {}
    int num_inputs() const noexcept override { return 2; }
    const SpacePtr& input(int s) const override { return s == 0 ? w_->flux_space() : w_->density_space(); }
    const SpacePtr& range() const noexcept override { return w_->flux_space(); }
    void apply(const std::vector<const Form*>& x, Form& y) const override { w_->apply(*x[0], *x[1], y); }
    bool is_linear_in(int s) const noexcept override { return s == 0; }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override
    {
        if (s == 0) return std::make_shared<const DensityVelocityFluxPartial>(w_, *x[0], *x[1]);
        return w_->jacobian(*x[0], *x[1]);
    }
    bool has_second_derivative(int, int) const noexcept override { return true; }
    void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        if (s == 0 && t == 0) {
            DECLIB_PETSC(VecSet(y.global_vec(), 0));
            y.clear_data();
            return;
        }
        DensityVelocityTerms(*w_, *x[0], *x[1]).second(s == 1, v, t == 1, u, y);
    }
    void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& w, Form& z) const override
    {
        if (s == 0 && t == 0) {
            DECLIB_PETSC(VecSet(z.global_vec(), 0));
            z.clear_data();
            return;
        }
        DensityVelocityTerms(*w_, *x[0], *x[1]).second_transpose(s == 1, v, w, t == 1, z);
    }
    // The data of F and rho are read as data (constants of the derivatives), and the result's exterior values
    // are made from them.
    bool reads_data(int) const noexcept override { return true; }
    bool writes_data() const noexcept override { return true; }
    std::string name() const override { return "F / rho_bar"; }
    bool lower(ir::NodeBuilder& b) const override { return DensityVelocityLowering::lower(*w_, b); }

private:
    std::shared_ptr<const DensityWeightedVelocity> w_;
};

} // namespace

// The derivative of F / rho_bar in rho, reassembled when F or rho changes.
class DensityJacobian final : public LinearOperator {
public:
    DensityJacobian(std::shared_ptr<const DensityWeightedVelocity> w, const Form& F, const Form& rho)
        : w_(std::move(w)), F_(&F), rho_(&rho)
    {
    }
    ~DensityJacobian() override { MatDestroy(&A_); }
    const SpacePtr& domain() const noexcept override { return w_->density_space(); }
    const SpacePtr& range() const noexcept override { return w_->flux_space(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMult(matrix(), x.global_vec(), y.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMultTranspose(matrix(), y.global_vec(), x.global_vec()));
    }
    // Assembled in the requested type rather than converted: some PETSc
    // versions cannot multiply a matrix converted to a Kokkos type.
    Mat assemble(MatType type) const override { return w_->assemble_jacobian(*F_, *rho_, type); }
    std::string name() const override { return "d(F / rho_bar) / d rho"; }

private:
    Mat matrix() const
    {
        const PetscObjectState s = F_->state() + rho_->state();
        if (!A_ || s != seen_) {
            MatDestroy(&A_);
            A_ = w_->assemble_jacobian(*F_, *rho_, MATAIJKOKKOS);
            seen_ = s;
        }
        return A_;
    }

    std::shared_ptr<const DensityWeightedVelocity> w_;
    const Form *F_, *rho_;
    mutable Mat A_ = nullptr;
    mutable PetscObjectState seen_ = -1;
};

// ------------------------------------------------------- DensityWeightedVelocity

DensityWeightedVelocity::DensityWeightedVelocity(SpacePtr flux_space, SpacePtr density_space, int order)
    : flux_(std::move(flux_space)), density_(std::move(density_space)), order_(order),
      ip_(InteriorProduct::create(flux_, density_, ExtrusionScheme::centered())),
      E_(flux_->from_vector_field(
          [](std::span<const Real>, std::span<Scalar> o) { std::fill(o.begin(), o.end(), Scalar(1)); },
          FieldKind::NMinusOneForm)),
      one_(density_->from_function([](std::span<const Real>, std::span<Scalar> o) { o[0] = 1; })),
      num_(ip_->range()->zeros()), den_(ip_->range()->zeros())
{
    ip_->apply(E_, one_, den_);
}

std::shared_ptr<const DensityWeightedVelocity> DensityWeightedVelocity::create(SpacePtr flux_space,
                                                                               SpacePtr density_space, int order)
{
    if (!flux_space || !density_space) throw Error("DensityWeightedVelocity: null space");
    const int n = flux_space->manifold().dimension();
    const FormType& ft = flux_space->type();
    const FormType& rt = density_space->type();
    if (ft.degree != n - 1 || ft.orientation != Orientation::Twisted || ft.bundle.kind() != BundleKind::Scalar)
        throw TypeError("DensityWeightedVelocity: the flux must be a twisted scalar (n-1)-form, not " +
                        to_string(ft));
    if (rt.degree != n || rt.orientation != Orientation::Twisted || rt.bundle.kind() != BundleKind::Scalar)
        throw TypeError("DensityWeightedVelocity: the density must be a twisted scalar n-form, not " +
                        to_string(rt));
    if (&flux_space->manifold() != &density_space->manifold())
        throw TypeError("DensityWeightedVelocity: the flux and the density live on different manifolds");
    if (order != 2 && order != 4)
        throw TypeError("DensityWeightedVelocity: the order of the face density must be 2 or 4, not " +
                        std::to_string(order));
    if (order == 4) {
        const bool mapped = !is_rectilinear(*density_space) && is_grid_mapped(*density_space);
        if (!is_rectilinear(*density_space) && !mapped)
            throw TypeError("DensityWeightedVelocity: the fourth-order face density needs a rectilinear or a "
                            "structured mapped geometry");
        PetscInt sw = 0;
        DECLIB_PETSC(DMStagGetStencilWidth(density_space->dm(), &sw));
        const PetscInt need = mapped ? 3 : 2;
        if (sw < need)
            throw TypeError("DensityWeightedVelocity: the fourth-order face density needs a topology stencil "
                            "width of at least " +
                            std::to_string(need) + (mapped ? " on a mapped geometry" : "") + ", not " +
                            std::to_string(sw));
        if (has_open_axis(*density_space) && density_space->cells().complex != Complex::Primal)
            throw TypeError("DensityWeightedVelocity: on a grid with a non-periodic axis the fourth-order face "
                            "density needs a density hosted on the primal complex (whole cells)");
    }
    return std::shared_ptr<const DensityWeightedVelocity>(
        new DensityWeightedVelocity(std::move(flux_space), std::move(density_space), order));
}

int DensityWeightedVelocity::order() const noexcept { return order_; }

const SpacePtr& DensityWeightedVelocity::flux_space() const noexcept { return flux_; }

const SpacePtr& DensityWeightedVelocity::density_space() const noexcept { return density_; }

void DensityWeightedVelocity::sync_one(const Form& rho) const
{
    // A boundary face reads exterior values in both or in neither.
    if (rho.has_exterior_values() == one_.has_exterior_values()) return;
    if (rho.has_exterior_values())
        one_.set_exterior_values([](std::span<const Real>, std::span<Scalar> o) { o[0] = 1; });
    else
        one_.clear_exterior_values();
    ip_->apply(E_, one_, den_);
}

void DensityWeightedVelocity::apply(const Form& F, const Form& rho, Form& X) const
{
    if (!F.space().same_type_as(*flux_) || !X.space().same_type_as(*flux_) || !rho.space().same_type_as(*density_))
        throw TypeError("DensityWeightedVelocity: the forms do not match the spaces");
    sync_one(rho);
    if (order_ == 4) {
        apply4(F, rho, X);
        return;
    }
    // rho_bar on each face is (i_E rho) / (i_E 1): both carry the same
    // measure and orientation sign, which cancel. The centered reconstruction
    // does not depend on the direction of E. Without exterior values both
    // see zero outside, and the ratio is the inner density.
    ip_->apply(E_, rho, num_);
    DECLIB_PETSC(VecPointwiseMult(X.global_vec(), F.global_vec(), den_.global_vec()));
    DECLIB_PETSC(VecPointwiseDivide(X.global_vec(), X.global_vec(), num_.global_vec()));
    exterior(F, rho, X);
}

void DensityWeightedVelocity::apply4(const Form& F, const Form& rho, Form& X) const
{
    const FaceGrid g = face_grid(*flux_, *density_);
    FaceArrays h(F, rho, one_);
    const FourthOrderFaces faces(g, h.r, h.o, h.rx, h.ox, h.f, h.fx);
    DM fdm = flux_->dm();
    Vec xloc = nullptr;
    DECLIB_PETSC(DMGetLocalVector(fdm, &xloc));
    DECLIB_PETSC(VecSet(xloc, 0));
    PetscScalar* x = nullptr;
    PetscScalar* xe = nullptr;
    Vec xev = nullptr;
    if (F.has_exterior_values()) {
        xev = X.exterior_vec_mut();
        DECLIB_PETSC(VecSet(xev, 0));
        DECLIB_PETSC(VecGetArray(xev, &xe));
    }
    DECLIB_PETSC(VecGetArray(xloc, &x));
    const auto& l = g.fl;
    for (const auto& s : g.strata) {
        const stag::detail::Box box = stag::detail::owned_cells(fdm, s.mask);
        for (int k = l.g0[2]; k < l.g0[2] + l.gn[2]; ++k)
            for (int j = l.g0[1]; j < l.g0[1] + l.gn[1]; ++j)
                for (int i = l.g0[0]; i < l.g0[0] + l.gn[0]; ++i) {
                    const int p[3] = {i, j, k};
                    const int fi = l.index(i, j, k, s.fslot);
                    if (!g.face_inside(p, s.b)) {
                        if (xe) xe[fi] = faces.velocity(s, p, nullptr);
                        continue;
                    }
                    bool owned = true;
                    for (int a = 0; a < 3; ++a) owned = owned && p[a] >= box.lo[a] && p[a] < box.hi[a];
                    if (owned) x[fi] = faces.velocity(s, p, nullptr);
                }
    }
    DECLIB_PETSC(VecRestoreArray(xloc, &x));
    if (xe) DECLIB_PETSC(VecRestoreArray(xev, &xe));
    if (!xev) X.clear_exterior_values();
    DECLIB_PETSC(DMLocalToGlobal(fdm, xloc, INSERT_VALUES, X.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(fdm, &xloc));
}

OpPtr DensityWeightedVelocity::jacobian(const Form& F, const Form& rho) const
{
    if (!F.space().same_type_as(*flux_) || !rho.space().same_type_as(*density_))
        throw TypeError("DensityWeightedVelocity: the forms do not match the spaces");
    return std::make_shared<const DensityJacobian>(shared_from_this(), F, rho);
}

Mat DensityWeightedVelocity::assemble_jacobian(const Form& F, const Form& rho, MatType type) const
{
    sync_one(rho);
    if (order_ == 2) {
        // X = F (i_E 1) / (i_E rho): dX = -(X / i_E rho) i_E d rho.
        Form X = flux_->zeros();
        apply(F, rho, X); // also sets num_ = i_E rho
        {
            PetscScalar* x = nullptr;
            const PetscScalar* nm = nullptr;
            PetscInt cnt = 0;
            DECLIB_PETSC(VecGetLocalSize(X.global_vec(), &cnt));
            DECLIB_PETSC(VecGetArray(X.global_vec(), &x));
            DECLIB_PETSC(VecGetArrayRead(num_.global_vec(), &nm));
            for (PetscInt i = 0; i < cnt; ++i) x[i] = nm[i] != Scalar(0) ? -x[i] / nm[i] : Scalar(0);
            DECLIB_PETSC(VecRestoreArrayRead(num_.global_vec(), &nm));
            DECLIB_PETSC(VecRestoreArray(X.global_vec(), &x));
        }
        Mat A = ip_->fix_left(E_)->assemble(type);
        const PetscErrorCode ierr = MatDiagonalScale(A, X.global_vec(), nullptr);
        if (ierr) {
            MatDestroy(&A);
            detail::throw_petsc(ierr, "MatDiagonalScale", __FILE__, __LINE__);
        }
        return A;
    }
    const FaceGrid g = face_grid(*flux_, *density_);
    FaceArrays h(F, rho, one_);
    const FourthOrderFaces faces(g, h.r, h.o, h.rx, h.ox, h.f, h.fx);
    const auto& win = faces.densities().win;
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    std::vector<std::pair<int, Scalar>> dx;
    const auto& l = g.fl;
    DM fdm = flux_->dm();
    for (const auto& s : g.strata) {
        const stag::detail::Box box = stag::detail::owned_cells(fdm, s.mask);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const int p[3] = {i, j, k};
                    const int fi = l.index(i, j, k, s.fslot);
                    dx.clear();
                    (void)faces.velocity(s, p, &dx);
                    // rho_bar(g) = sum w R / M over the cells of its window; cells outside are data.
                    for (const auto& [gi, dv] : dx) {
                        const FaceWindow& w = win[static_cast<std::size_t>(gi)];
                        for (int m = 0; m < w.cnt; ++m) {
                            if (g.mapped) {
                                const CellTerms& T = faces.cell_terms(w.idx[m], w.inner[m]);
                                for (int t = 0; t < T.cnt; ++t) {
                                    ri.push_back(fi);
                                    ci.push_back(T.idx[t]);
                                    v.push_back(dv * w.w[m] * T.c[t]);
                                }
                                continue;
                            }
                            if (!w.inner[m]) continue;
                            ri.push_back(fi);
                            ci.push_back(w.idx[m]);
                            v.push_back(dv * w.w[m] / h.o[w.idx[m]]);
                        }
                    }
                }
    }
    return detail::assemble_coo_local(fdm, density_->dm(), ri, ci, v, type);
}

// Exterior values of X from those of F, divided by face densities beyond the
// boundary. Each cell beside a face counts by its part outside the domain
// where it has one (the outer part of a cut cell, or a cell beyond the
// boundary) and by its inner part otherwise, with density rho_c = R_c / M_c
// (R from rho, M from the density 1). rho_bar is their linear interpolation
// to the face, (M_R rho_L + M_L rho_R) / (M_L + M_R), which weights the
// nearer centre more when a part is a half cell; a face with one such cell
// takes its density, and one with none gets X = 0.
void DensityWeightedVelocity::exterior(const Form& F, const Form& rho, Form& X) const
{
    namespace sd = stag::detail;
    if (!F.has_exterior_values()) {
        X.clear_exterior_values();
        return;
    }
    const int n = flux_->manifold().dimension();
    DM fdm = flux_->dm(), rdm = density_->dm();
    const auto fl = sd::local_layout(fdm), rl = sd::local_layout(rdm);
    const auto fs = sd::slots_of(fdm, n), rs = sd::slots_of(rdm, n);
    // The two cells beside each face: the terms of d from fluxes to
    // densities, read backwards.
    struct Side {
        int src;
        int off[3];
    };
    struct FaceRow {
        int dst;
        std::vector<Side> sides;
    };
    std::vector<FaceRow> rows;
    const auto d = detail::exterior_derivative_stencil(n, flux_->cells().complex, n - 1, 1);
    for (const auto& row : d.rows)
        for (const auto& t : row.terms) {
            auto it = std::find_if(rows.begin(), rows.end(), [&](const FaceRow& r) { return r.dst == t.src; });
            if (it == rows.end()) {
                rows.push_back(FaceRow{t.src, {}});
                it = rows.end() - 1;
            }
            it->sides.push_back(Side{row.dst, {-t.off[0], -t.off[1], -t.off[2]}});
        }
    Vec rloc = rho.local_vec(), oloc = one_.local_vec(), xe = X.exterior_vec_mut();
    Vec rext = rho.exterior_vec(), oext = one_.exterior_vec(), fext = F.exterior_vec();
    const PetscScalar *r = nullptr, *o = nullptr, *re = nullptr, *oe = nullptr, *f = nullptr;
    PetscScalar* x = nullptr;
    DECLIB_PETSC(VecGetArrayRead(rloc, &r));
    DECLIB_PETSC(VecGetArrayRead(oloc, &o));
    if (rext) DECLIB_PETSC(VecGetArrayRead(rext, &re));
    if (oext) DECLIB_PETSC(VecGetArrayRead(oext, &oe));
    DECLIB_PETSC(VecGetArrayRead(fext, &f));
    DECLIB_PETSC(VecGetArray(xe, &x));
    auto inside = [&](const int* q) {
        for (int ax = 0; ax < 3; ++ax)
            if (q[ax] < rl.g0[ax] || q[ax] >= rl.g0[ax] + rl.gn[ax]) return false;
        return true;
    };
    for (const auto& row : rows) {
        const int fslot = fs.s[row.dst][0];
        if (fslot < 0) continue;
        for (int k = fl.g0[2]; k < fl.g0[2] + fl.gn[2]; ++k)
            for (int j = fl.g0[1]; j < fl.g0[1] + fl.gn[1]; ++j)
                for (int i = fl.g0[0]; i < fl.g0[0] + fl.gn[0]; ++i) {
                    Scalar M[2] = {0, 0}, D[2] = {0, 0};
                    int found = 0;
                    for (std::size_t sd_ = 0; sd_ < row.sides.size() && sd_ < 2; ++sd_) {
                        const Side& sdd = row.sides[sd_];
                        const int q[3] = {i + sdd.off[0], j + sdd.off[1], k + sdd.off[2]};
                        if (!inside(q) || rs.s[sdd.src][0] < 0) continue;
                        const int idx = rl.index(q[0], q[1], q[2], rs.s[sdd.src][0]);
                        const bool outer = oe && oe[idx] != Scalar(0);
                        const Scalar m = outer ? oe[idx] : o[idx];
                        const Scalar rr = outer ? (re ? re[idx] : Scalar(0)) : r[idx];
                        if (m == Scalar(0)) continue;
                        M[found] = std::abs(m);
                        D[found] = rr / m;
                        ++found;
                    }
                    Scalar rb = 0;
                    if (found == 1) rb = D[0];
                    if (found == 2) rb = (M[1] * D[0] + M[0] * D[1]) / (M[0] + M[1]);
                    const int fi = fl.index(i, j, k, fslot);
                    x[fi] = rb != Scalar(0) ? f[fi] / rb : Scalar(0);
                }
    }
    DECLIB_PETSC(VecRestoreArray(xe, &x));
    DECLIB_PETSC(VecRestoreArrayRead(fext, &f));
    if (oext) DECLIB_PETSC(VecRestoreArrayRead(oext, &oe));
    if (rext) DECLIB_PETSC(VecRestoreArrayRead(rext, &re));
    DECLIB_PETSC(VecRestoreArrayRead(oloc, &o));
    DECLIB_PETSC(VecRestoreArrayRead(rloc, &r));
}

Form DensityWeightedVelocity::operator()(const Form& F, const Form& rho) const
{
    Form X = flux_->zeros();
    apply(F, rho, X);
    return X;
}

Expr DensityWeightedVelocity::operator()(const Expr& F, const Expr& rho) const
{
    if (!F || !rho) throw Error("DensityWeightedVelocity: null expression");
    if (!F.space()->same_type_as(*flux_))
        throw TypeError("DensityWeightedVelocity: the flux is a " + to_string(F.space()->type()) + ", expected a " +
                        to_string(flux_->type()));
    if (!rho.space()->same_type_as(*density_))
        throw TypeError("DensityWeightedVelocity: the density is a " + to_string(rho.space()->type()) +
                        ", expected a " + to_string(density_->type()));
    const auto node = std::make_shared<const DensityVelocityNode>(shared_from_this());
    return (*node)({F, rho});
}

namespace {

// rho -> F / rho_bar(rho), the velocity of L_X with an advected density.
// Holds F by reference; also copies its result to `out` (velocity()).
class AdvectedVelocity final : public NonlinearOperator {
public:
    AdvectedVelocity(std::shared_ptr<const DensityWeightedVelocity> w, const Form& F, std::shared_ptr<Form> out)
        : w_(std::move(w)), F_(&F), out_(std::move(out))
    {
    }
    const SpacePtr& domain() const noexcept override { return w_->density_space(); }
    const SpacePtr& range() const noexcept override { return w_->flux_space(); }
    void apply(const Form& rho, Form& y) const override
    {
        w_->apply(*F_, rho, y);
        DECLIB_PETSC(VecCopy(y.global_vec(), out_->global_vec()));
        if (y.has_exterior_values())
            out_->set_exterior_values(y);
        else
            out_->clear_exterior_values();
    }
    OpPtr jacobian(const Form& rho) const override { return w_->jacobian(*F_, rho); }
    bool has_exact_jacobian() const noexcept override { return true; }
    std::string name() const override { return "F / rho_bar"; }

private:
    std::shared_ptr<const DensityWeightedVelocity> w_;
    const Form* F_;
    std::shared_ptr<Form> out_;
};

} // namespace

// ----------------------------------------------------------------- LieDerivative

namespace {

// The fiber term's derivative in the vector field contracts the velocity gradient g = grad w (VelocityGradient's
// range) with the form alpha cell by cell: y_c = sum_b sign g_(comp(b, c)) alpha_b, with comp = b n + c and sign +1
// for covectors ((grad w)^T omega), comp = c n + b and sign -1 for vectors (-(grad w) T). FiberTerms lists the
// local dofs of each product (y_c, g_comp, alpha_b) on the owned cells; the contraction is bilinear in (alpha, g).
struct FiberTerms {
    SpacePtr V, G; // the form's space and the gradient's range
    Scalar sign = 1;
    std::vector<PetscInt> y, g, a;

    FiberTerms(SpacePtr form_space, SpacePtr gradient_space) : V(std::move(form_space)), G(std::move(gradient_space))
    {
        namespace sd = stag::detail;
        const int n = V->manifold().dimension();
        const bool cotangent = V->type().bundle.kind() == BundleKind::Cotangent;
        sign = cotangent ? Scalar(1) : Scalar(-1);
        DM vdm = V->dm(), gdm = G->dm();
        const auto vl = sd::local_layout(vdm), gl = sd::local_layout(gdm);
        const auto vs = sd::slots_of(vdm, n), gs = sd::slots_of(gdm, n);
        const int k = V->type().degree;
        const int storage = V->cells().complex == Complex::Primal ? k : n - k;
        for (unsigned T = 0; T < (1u << n); ++T) {
            if (std::popcount(T) != storage) continue;
            const int st = sd::stratum_index(T, n);
            const auto box = sd::owned_cells(vdm, T);
            for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
                for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                    for (int ii = box.lo[0]; ii < box.hi[0]; ++ii)
                        for (int c = 0; c < n; ++c)
                            for (int b = 0; b < n; ++b) {
                                const int comp = cotangent ? b * n + c : c * n + b;
                                y.push_back(vl.index(ii, jj, kk, vs.s[st][c]));
                                g.push_back(gl.index(ii, jj, kk, gs.s[st][comp]));
                                a.push_back(vl.index(ii, jj, kk, vs.s[st][b]));
                            }
        }
    }
};

// The partial maps of the contraction, each linear in its argument with the third form held by reference:
// C(alpha): g -> y; D(g): alpha -> y; E(y): alpha -> C(alpha)^T y (the transpose in g as a function of alpha).
enum class FiberMap { C, D, E };

class FiberMatrix final : public LinearOperator {
public:
    FiberMatrix(std::shared_ptr<const FiberTerms> t, FiberMap map, const Form& held)
        : t_(std::move(t)), map_(map), held_(&held)
    {
    }
    ~FiberMatrix() override
    {
        if (M_) MatDestroy(&M_);
    }
    FiberMatrix(const FiberMatrix&) = delete;
    FiberMatrix& operator=(const FiberMatrix&) = delete;
    const SpacePtr& domain() const noexcept override { return map_ == FiberMap::C ? t_->G : t_->V; }
    const SpacePtr& range() const noexcept override { return map_ == FiberMap::E ? t_->G : t_->V; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMult(matrix(), x.global_vec(), y.global_vec()));
        y.clear_data();
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMultTranspose(matrix(), y.global_vec(), x.global_vec()));
        x.clear_data();
    }
    Mat assemble(MatType type) const override { return build(type); }
    PetscObjectState cache_key() const override { return held_->state(); }
    std::string name() const override
    {
        return map_ == FiberMap::C ? "fiber contraction" : map_ == FiberMap::D ? "fiber contraction (in alpha)"
                                                                               : "fiber contraction^T (in alpha)";
    }

private:
    Mat build(MatType type) const
    {
        const FiberTerms& t = *t_;
        const PetscScalar* h = nullptr;
        Vec hl = held_->local_vec();
        DECLIB_PETSC(VecGetArrayRead(hl, &h));
        std::vector<PetscInt> ri, ci;
        std::vector<PetscScalar> v;
        const std::size_t m = t.y.size();
        ri.reserve(m);
        ci.reserve(m);
        v.reserve(m);
        for (std::size_t i = 0; i < m; ++i) switch (map_) {
            case FiberMap::C: // held alpha
                ri.push_back(t.y[i]), ci.push_back(t.g[i]), v.push_back(t.sign * h[t.a[i]]);
                break;
            case FiberMap::D: // held g
                ri.push_back(t.y[i]), ci.push_back(t.a[i]), v.push_back(t.sign * h[t.g[i]]);
                break;
            case FiberMap::E: // held y
                ri.push_back(t.g[i]), ci.push_back(t.a[i]), v.push_back(t.sign * h[t.y[i]]);
                break;
            }
        DECLIB_PETSC(VecRestoreArrayRead(hl, &h));
        return detail::assemble_coo_local(range()->dm(), domain()->dm(), ri, ci, v, type);
    }
    Mat matrix() const
    {
        const PetscObjectState key = held_->state();
        if (!M_ || key != key_) {
            if (M_) DECLIB_PETSC(MatDestroy(&M_));
            M_ = build(MATAIJ);
            key_ = key;
        }
        return M_;
    }

    std::shared_ptr<const FiberTerms> t_;
    FiberMap map_;
    const Form* held_;
    mutable Mat M_ = nullptr;
    mutable PetscObjectState key_ = -1;
};

// The contraction as a bilinear node: (alpha, g) -> C(alpha) g, or with `transpose` (alpha, y) -> C(alpha)^T y.
class FiberContraction final : public NaryOperator {
public:
    FiberContraction(std::shared_ptr<const FiberTerms> t, bool transpose) : t_(std::move(t)), transpose_(transpose) {}
    int num_inputs() const noexcept override { return 2; }
    const SpacePtr& input(int s) const override { return s == 0 || transpose_ ? t_->V : t_->G; }
    const SpacePtr& range() const noexcept override { return transpose_ ? t_->G : t_->V; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        const FiberMatrix C(t_, FiberMap::C, *x[0]);
        if (transpose_)
            C.apply_transpose(*x[1], y);
        else
            C.apply(*x[1], y);
    }
    bool is_linear_in(int) const noexcept override { return true; }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override
    {
        if (s == 1) {
            const auto C = std::make_shared<const FiberMatrix>(t_, FiberMap::C, *x[0]);
            return transpose_ ? transpose(C) : OpPtr(C);
        }
        return std::make_shared<const FiberMatrix>(t_, transpose_ ? FiberMap::E : FiberMap::D, *x[1]);
    }
    std::string name() const override { return transpose_ ? "fiber contraction^T" : "fiber contraction"; }
    // Cell by cell: y_c = sign sum_b g_comp(b, c) alpha_b, or g_comp(b, c) = sign alpha_b y_c.
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 2) return false;
        ir::Program& p = b.program();
        const int n = t_->V->manifold().dimension();
        const bool cotangent = t_->V->type().bundle.kind() == BundleKind::Cotangent;
        const int a = b.input(0), x = b.input(1);
        const ir::Field& out = b.field(b.output());
        const ir::Ref sign = p.constant(t_->sign);
        for (unsigned T = 0; T < 8; ++T) {
            if (!((out.strata >> T) & 1u)) continue;
            for (int c = 0; c < n; ++c) {
                ir::Ref y = -1;
                for (int bb = 0; bb < n; ++bb) {
                    const int comp = cotangent ? bb * n + c : c * n + bb;
                    if (transpose_) {
                        b.assign(T, comp, p.multiply(sign, p.multiply(p.read(a, T, bb), p.read(x, T, c))));
                        continue;
                    }
                    const ir::Ref t = p.multiply(p.read(x, T, comp), p.read(a, T, bb));
                    y = y < 0 ? t : p.add(y, t);
                }
                if (!transpose_) b.assign(T, c, p.multiply(sign, y));
            }
        }
        return true;
    }

private:
    std::shared_ptr<const FiberTerms> t_;
    bool transpose_;
};

// w -> (grad w)^T omega for covectors and -(grad w) T for vectors: the derivative in the vector field of the fiber
// term, C(alpha) G w with the velocity gradient G at the cell centers. Holds the form by reference; frozen_apply()
// lowers it to the bilinear contraction node of (alpha, G w).
class FiberVectorFieldJacobian final : public LinearOperator, public detail::Lowerable {
public:
    FiberVectorFieldJacobian(const Form& alpha, SpacePtr vector_space)
        : alpha_(&alpha), grad_(VelocityGradient::create(std::move(vector_space), alpha.space_ptr())),
          terms_(std::make_shared<const FiberTerms>(alpha.space_ptr(), grad_->range())),
          C_(std::make_shared<const FiberMatrix>(terms_, FiberMap::C, alpha))
    {
    }
    const SpacePtr& domain() const noexcept override { return grad_->domain(); }
    const SpacePtr& range() const noexcept override { return terms_->V; }
    void apply(const Form& w, Form& y) const override
    {
        check_args(w, y);
        Form g = grad_->range()->zeros();
        grad_->apply(w, g);
        C_->apply(g, y);
    }
    void apply_transpose(const Form& y, Form& w) const override
    {
        check_args(w, y);
        Form g = grad_->range()->zeros();
        C_->apply_transpose(y, g);
        grad_->apply_transpose(g, w);
    }
    Mat assemble(MatType type) const override
    {
        Mat C = C_->assemble(type);
        Mat G = grad_->assemble(type);
        Mat A = nullptr;
        DECLIB_PETSC(MatMatMult(C, G, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &A));
        DECLIB_PETSC(MatDestroy(&C));
        DECLIB_PETSC(MatDestroy(&G));
        return A;
    }
    PetscObjectState cache_key() const override { return alpha_->state(); }
    std::string name() const override
    {
        return terms_->V->type().bundle.kind() == BundleKind::Cotangent ? "(grad w)^T m" : "-(grad w) T";
    }
    std::optional<Expr> lower(const Coefficients& c, const Expr& w) const override
    {
        const Expr* ea = detail::coefficient_expr(c, alpha_);
        if (!ea) return std::nullopt;
        const auto node = std::make_shared<const FiberContraction>(terms_, false);
        return (*node)({*ea, (*grad_)(w)});
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        const Expr* ea = detail::coefficient_expr(c, alpha_);
        if (!ea) return std::nullopt;
        const auto node = std::make_shared<const FiberContraction>(terms_, true);
        return (*transpose(grad_))((*node)({*ea, y}));
    }

private:
    const Form* alpha_;
    std::shared_ptr<const VelocityGradient> grad_;
    std::shared_ptr<const FiberTerms> terms_;
    std::shared_ptr<const FiberMatrix> C_;
};

// w -> d i_w alpha + i_w d alpha (+ the fiber term's derivative) with the
// reconstruction frozen at (X, alpha); refreshes d alpha when alpha changes.
class LieVectorFieldJacobian final : public LinearOperator, public detail::Lowerable {
public:
    // With a reference state @p ref, @p dref is d of it (kept up to date by the caller).
    LieVectorFieldJacobian(const Form& X, const Form& alpha, const std::shared_ptr<const InteriorScheme>& scheme,
                           LieFiber fiber, const MixingRatio& mixing_ratio = {}, ReferenceState ref = {},
                           const Form* dref = nullptr, SwitchDerivative rule = SwitchDerivative::Included)
        : alpha_(&alpha), domain_(X.space_ptr()), range_(alpha.space_ptr())
    {
        const auto frozen = [&X, rule](const InteriorProduct& ik, const Form& a) {
            return rule == SwitchDerivative::Held ? ik.held_jacobian_left(X, a) : ik.approximate_jacobian_left(X, a);
        };
        const int n = range_->manifold().dimension();
        const int k = range_->type().degree;
        OpPtr transport;
        if (k >= 1) {
            const auto ik = InteriorProduct::create(domain_, range_, scheme, mixing_ratio, ref);
            transport = derivative(ik->range()) * frozen(*ik, alpha);
        }
        if (k < n) {
            d_ = derivative(range_);
            da_ = std::make_unique<Form>(d_->range()->zeros());
            ReferenceState dref_state{dref};
            dref_state.face_order = ref.face_order;
            const auto ik1 = InteriorProduct::create(domain_, d_->range(), scheme, dref_state);
            const OpPtr t = frozen(*ik1, *da_);
            transport = transport ? transport + t : t;
        }
        op_ = transport;
        const BundleKind kind = range_->type().bundle.kind();
        if (kind == BundleKind::Tangent || kind == BundleKind::Cotangent) {
            if (fiber == LieFiber::Adjoint)
                op_ = transport - transport->pairing_adjoint();
            else
                op_ = transport + std::make_shared<const FiberVectorFieldJacobian>(alpha, domain_);
        }
    }
    const SpacePtr& domain() const noexcept override { return domain_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& w, Form& y) const override
    {
        refresh();
        op_->apply(w, y);
    }
    void apply_transpose(const Form& y, Form& w) const override
    {
        refresh();
        op_->apply_transpose(y, w);
    }
    Mat assemble(MatType type) const override
    {
        refresh();
        return op_->assemble(type);
    }
    PetscObjectState cache_key() const override
    {
        refresh();
        return op_->cache_key() + alpha_->state();
    }
    bool reads_boundary_data() const noexcept override { return op_->reads_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return op_->reads_exterior_values(); }
    bool writes_boundary_data() const noexcept override { return op_->writes_boundary_data(); }
    bool writes_exterior_values() const noexcept override { return op_->writes_exterior_values(); }
    bool has_data_transpose() const noexcept override { return op_->has_data_transpose(); }
    std::string name() const override { return "LieDerivative::vector_field_jacobian"; }
    // The lowered parts, with d alpha (and its exterior values) a node of alpha's expression.
    std::optional<Expr> lower(const Coefficients& c, const Expr& w) const override
    {
        const auto cc = with_derivative(c);
        return cc ? detail::lower_operator(op_, *cc, w) : std::nullopt;
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        const auto cc = with_derivative(c);
        return cc ? detail::lower_operator_transpose(op_, *cc, y) : std::nullopt;
    }

private:
    std::optional<Coefficients> with_derivative(const Coefficients& c) const
    {
        Coefficients cc = c;
        if (d_) {
            const Expr* ea = detail::coefficient_expr(c, alpha_);
            if (!ea) return std::nullopt;
            cc.emplace_back(da_.get(), (*std::make_shared<const DerivativeWithExterior>(d_))(*ea));
        }
        return cc;
    }
    void refresh() const
    {
        if (!d_) return;
        const PetscObjectState s = alpha_->state();
        if (s == seen_) return;
        d_->apply(*alpha_, *da_);
        derive_exterior(*alpha_, *da_);
        seen_ = s;
    }

    const Form* alpha_;
    SpacePtr domain_, range_;
    OpPtr op_, d_;
    std::unique_ptr<Form> da_;
    mutable PetscObjectState seen_ = -1;
};

} // namespace

LieDerivative::LieDerivative(const Form& X, SpacePtr space, std::shared_ptr<const InteriorScheme> scheme,
                             LieOptions options)
    : X_(&X), options_(options), space_(std::move(space)), scheme_(std::move(scheme))
{
    const int n = space_->manifold().dimension();
    const int k = space_->type().degree;
    // With a density the operator transports by the velocity F / rho_bar,
    // a form of its own that check() refreshes.
    // With an advected density it is a node of the graph, in alpha.
    if (options_.reference.form && k < n) {
        // d alpha_ref, the reference of the i_X d alpha term; check() refreshes it.
        dref_ = std::make_shared<Form>(derivative(space_)->range()->zeros());
        refresh_reference();
    }
    if (options_.density || options_.advected_density) {
        weight_ = DensityWeightedVelocity::create(
            X.space_ptr(), options_.advected_density ? space_ : options_.density->space_ptr(), options_.density_order);
        velocity_ = std::make_shared<Form>(X.space_ptr()->zeros());
        refresh_velocity();
    }
    const Form& U = velocity();
    // L_X alpha = d i_X alpha + i_X d alpha (+ fiber term), as a composed
    // operator in alpha with X as a parameter.
    const Expr alpha = Expr::argument(space_, "alpha");
    const Expr x = options_.advected_density
                       ? (*std::make_shared<const AdvectedVelocity>(weight_, X, velocity_))(alpha)
                       : Expr::parameter(U, "X");
    // Dual-hosted forms on a grid with a non-periodic axis close their cut
    // cells with nodes of their own (DualFluxDivergence, DualDerivative), and
    // primal-hosted ones read their cells in the boundary (WallDerivative).
    const bool cut = has_cut_cells(*space_);
    // approximate_jacobian() is the Picard linearization also where the
    // interior products have an exact derivative: their nodes carry the
    // approximate rule (Linearization::Exact ignores it).
    const bool picard = !scheme_->is_linear_in_form();
    auto rule = [picard](const Expr& e) { return picard ? e.linearized(Linearization::Approximate) : e; };
    Expr L;
    std::shared_ptr<const AdjointFiberData> adjoint;
    if (limits_cut_cells()) prepare_cut_cells();
    if (k >= 1) {
        const auto ik = InteriorProduct::create(U.space_ptr(), space_, scheme_, cut ? MixingRatio{} : options_.mixing_ratio,
                                                options_.reference);
        const OpPtr d = derivative(ik->range());
        if (limits_cut_cells())
            L = limited_divergence(x, alpha, picard);
        else if (cut)
            L = rule((*std::make_shared<const DualFluxDivergence>(U, space_, ik, d))(alpha));
        else if (options_.flux_limiter)
            L = (*d)(limited_flux(x, alpha, rule((*ik)(x, alpha))));
        else
            L = (*d)(rule((*ik)(x, alpha)));
        if (options_.fiber == LieFiber::Adjoint) adjoint = std::make_shared<const AdjointFiberData>(U, space_, ik, d);
    }
    if (k < n) {
        const OpPtr d = derivative(space_);
        ReferenceState dref_state{dref_.get(), options_.reference.face};
        dref_state.face_order = options_.reference.face_order;
        const auto ik1 = InteriorProduct::create(U.space_ptr(), d->range(), scheme_, dref_state);
        Expr t;
        const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
        const bool bounded_values = k == 0 && e && (e->options().bound == FaceBound::Monotone ||
                                                    e->options().bound == FaceBound::SmoothExtrema);
        NonlinearPtr dnode;
        if (cut) dnode = std::make_shared<const DualDerivative>(U, ik1->kernel(), d);
        else if (has_wall_cells(*space_)) dnode = std::make_shared<const WallDerivative>(d);
        if (cut && bounded_values && stag::axis_grids(space_->manifold().geometry())) {
            const Expr da = (*dnode)(alpha);
            // The sum keeps the exterior values of da: i_X reads the cut cells next to inflow walls by them.
            t = rule((*ik1)(x, detail::combination_with_data(
                                   {1, 1}, {da, limited_outflow_traces(x, alpha, da, e->options().velocity_order)})));
        } else if (dnode)
            t = rule((*std::make_shared<const BoundedInteriorDerivative>(U, ik1, dnode))(alpha));
        else
            t = rule((*ik1)(x, (*std::make_shared<const DerivativeWithExterior>(d))(alpha)));
        L = L ? L + t : t;
        needs_derivative_ = true;
    }
    if (adjoint)
        L = L + (*std::make_shared<const AdjointFiber>(adjoint))(alpha);
    else if (const OpPtr fiber = fiber_term(U, space_, "LieDerivative"))
        L = L + (*fiber)(alpha);
    G_ = ComposedOperator::create(L, {alpha}, name());
}

Expr LieDerivative::limited_flux(const Expr& x, const Expr& alpha, const Expr& high) const
{
    ExtrusionOptions upwind;
    upwind.reconstruction = Reconstruction::Upwind;
    upwind.geometric_carrier = true; // physical densities, whose step keeps their range on mapped grids too
    const auto low = InteriorProduct::create(x.space(), space_, ExtrusionScheme::create(upwind));
    return (*options_.flux_limiter)(alpha, (*low)(x, alpha), high, Expr::parameter(*options_.time_step, "dt"),
                                    options_.moving_volume ? FluxCarrier{x, {}} : FluxCarrier{});
}

bool LieDerivative::limits_cut_cells() const
{
    return (options_.mixing_ratio.active() || options_.flux_limiter) && has_cut_cells(*space_);
}

void LieDerivative::prepare_cut_cells()
{
    const DiscreteManifold& M = space_->manifold();
    // The ratios of the cut cells are their contents over their volumes. On a mapped grid the extrusion divides by the
    // cells of the reference grid instead, so it takes the density times their volumes over the physical ones.
    const std::shared_ptr<Form> volume = detail::cell_volumes(space_);
    inverse_volume_ = std::make_shared<Form>(valuewise::divide(1, *volume));
    if (const auto axes = stag::reference_axis_grids(M.geometry())) {
        const int n = M.dimension();
        const auto widths = StencilOperator::create({space_}, space_, [n, &axes](Stencil& s) {
            StencilValue v = s.constant(1);
            for (int a = 0; a < n; ++a) {
                const stag::AxisGrid& G = (*axes)[static_cast<std::size_t>(a)];
                std::vector<Scalar> w;
                for (int i = 0; i < G.N + (G.periodic ? 0 : 1); ++i) {
                    Real lo = 0, hi = 0;
                    stag::detail::cell_extent(G, i, true, true, false, lo, hi);
                    w.push_back(hi - lo);
                }
                v *= s.table(a, w);
            }
            s.assign(0, v);
        }, "reference volumes", {}, ComposedOptions{Evaluation::PerNode});
        Form reference = space_->zeros();
        widths->apply({volume.get()}, reference);
        to_reference_ = std::make_shared<Form>(valuewise::multiply(reference, *inverse_volume_));
        return; // no exterior values on mapped grids: closed walls
    }
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    PetscInt N[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetGlobalSizes(space_->dm(), &N[0], &N[1], &N[2]));
    const auto axes = stag::axis_grids(M.geometry());
    bool open = axes && M.topology().stencil_width() >= 3;
    for (int a = 0; open && a < M.dimension(); ++a) open = (*axes)[static_cast<std::size_t>(a)].periodic || N[a] >= 3;
    // The upwind reconstruction extrapolates to outflow walls linearly, as the closure without limiters does.
    if (open) walls_ = WallFlux::create(space_, e && e->options().reconstruction == Reconstruction::Upwind ? 2 : 3);
}

Expr LieDerivative::limited_divergence(const Expr& x, const Expr& alpha, bool picard) const
{
    const MixingRatio& mr = options_.mixing_ratio;
    std::shared_ptr<const InteriorScheme> scheme = scheme_;
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    if (mr.active() && e && e->options().bound == FaceBound::Monotone) {
        // With a carrier the ratio bounds the range; the carrier itself stays positive, as in the extrusion.
        ExtrusionOptions o = e->options();
        o.bound = FaceBound::Positive;
        scheme = ExtrusionScheme::create(o);
    }
    const auto ik = InteriorProduct::create(x.space(), space_, scheme);
    const auto flux = [&](const Expr& a) {
        const Expr F = (*ik)(x, to_reference_ ? valuewise::multiply(a, Expr::parameter(to_reference_, "to reference")) : a);
        return picard ? F.linearized(Linearization::Approximate) : F;
    };
    const Expr high = flux(alpha);
    LimitedFluxes F;
    if (mr.active()) {
        RatioLimitedFluxOptions o;
        o.bounds = e->options().ratio_bounds;
        o.neighbourhood = e->options().ratio_neighbourhood;
        o.band = e->options().ratio_band;
        o.relaxation = e->options().ratio_relaxation;
        o.lower = mr.lower;
        o.upper = mr.upper;
        const Expr mu = mr.carrier ? Expr::parameter(*mr.carrier, "carrier") : Expr();
        const FluxCarrier carrier{mu ? flux(mu) : x, mu};
        const WallFluxes w = !walls_ ? WallFluxes{}
                             : mu    ? walls_->fluxes(x, alpha, high, mu, carrier.flux)
                                     : walls_->fluxes(x, alpha, high);
        F = (*RatioLimitedFlux::create(space_, o))(alpha, high, carrier, w);
    } else {
        // The upwind flux of the ratios to the volumes, cut or not.
        const Expr ratio = valuewise::multiply(alpha, Expr::parameter(inverse_volume_, "1/volume"));
        const Expr low = valuewise::multiply(x, (*FaceValue::create(space_))({ratio, x}));
        F = (*options_.flux_limiter)(alpha, low, high, component(Expr::parameter(*options_.time_step, "dt"), 0),
                                     options_.moving_volume ? FluxCarrier{x, {}} : FluxCarrier{},
                                     walls_ ? walls_->fluxes(x, alpha, high) : WallFluxes{});
    }
    const Expr L = (*derivative(ik->range()))(F.flux);
    return F.walls ? L + F.walls : L;
}

std::shared_ptr<const LieDerivative> LieDerivative::create(const Form& X, SpacePtr space,
                                                           std::shared_ptr<const InteriorScheme> scheme,
                                                           LieOptions options)
{
    if (!space || !scheme) throw Error("LieDerivative: null argument");
    const int n = space->manifold().dimension();
    if (options.fiber == LieFiber::Adjoint) {
        const FormType& t = space->type();
        if (t.bundle.kind() != BundleKind::Cotangent || t.degree != n || t.orientation != Orientation::Twisted ||
            t.bundle.fiber_orientation() != Orientation::Straight)
            throw TypeError("LieDerivative: the adjoint fiber term needs covector-valued twisted n-forms with "
                            "straight fibers (whose dual space holds the velocity as a straight vector-valued "
                            "0-form), not " +
                            to_string(t));
        if (!X.space().same_type_as(*space->dual_space()))
            throw TypeError("LieDerivative: the adjoint fiber term needs the velocity in the dual space " +
                            to_string(space->dual_space()->type()) + " of the form, not " +
                            to_string(X.space().type()));
        if (has_open_axis(*space)) {
            if (space->cells().complex != Complex::Primal)
                throw TypeError("LieDerivative: on a grid with a non-periodic axis the adjoint fiber term needs the "
                                "form hosted on the primal complex (no cut cells), as with "
                                "GridMapping::twisted_on_primal()");
            const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme.get());
            if (!e || e->options().velocity_order != 2)
                throw TypeError("LieDerivative: on a grid with a non-periodic axis the adjoint fiber term needs "
                                "second-order velocity interpolation");
        }
        if (options.density || options.advected_density)
            throw TypeError("LieDerivative: the adjoint fiber term takes a velocity, not a mass flux with a density");
    }
    if (options.mixing_ratio.active() && (options.density || options.advected_density))
        throw TypeError("LieDerivative: a mixing ratio transports by the carrier's mass flux; it cannot be combined "
                        "with a density");
    if (const Form* ref = options.reference.form) {
        const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme.get());
        if (!e) throw TypeError("LieDerivative: a reference state needs an ExtrusionScheme, not " + scheme->name());
        if (e->options().bound != FaceBound::None && space->type().degree != n)
            throw TypeError("LieDerivative: a FaceBound with a reference state is for n-forms only, not " +
                            to_string(space->type()));
        if (!ref->space().same_type_as(*space) || &ref->space().manifold() != &space->manifold())
            throw TypeError("LieDerivative: the reference state must be in the space of the form, " +
                            to_string(space->type()));
        if (ref->has_boundary_values())
            throw TypeError("LieDerivative: a reference state with natural boundary data is not supported");
        if (options.fiber == LieFiber::Adjoint)
            throw TypeError("LieDerivative: the adjoint fiber term with a reference state is not implemented yet");
        if (options.mixing_ratio.volume_form)
            throw TypeError("LieDerivative: the volume form as the carrier of a mixing ratio (MixingRatio::volume()) "
                            "with a reference state is not implemented yet");
        if (options.mixing_ratio.carrier && !options.reference.carrier)
            throw TypeError("LieDerivative: a mixing ratio with an offset reference is not supported; set "
                            "ReferenceState::carrier for a ratio reference");
        if (options.reference.carrier && !options.mixing_ratio.carrier)
            throw TypeError("LieDerivative: a ratio reference (ReferenceState::carrier) needs LieOptions::mixing_ratio");
        if (options.reference.face == ReferenceFace::Supplied && space->type().degree != n)
            throw TypeError("LieDerivative: supplied reference face values are for n-forms only, not " +
                            to_string(space->type()));
        if (has_cut_cells(*space))
            throw TypeError("LieDerivative: a reference state on forms hosted on the dual complex of a grid with a "
                            "non-periodic axis (cut cells) is not implemented yet");
    }
    if (options.advected_density) {
        const FormType& t = space->type();
        if (options.density)
            throw TypeError("LieDerivative: an advected density is the form itself; leave LieOptions::density null");
        if (t.degree != n || t.orientation != Orientation::Twisted || t.bundle.kind() != BundleKind::Scalar)
            throw TypeError("LieDerivative: an advected density needs twisted scalar n-forms, not " + to_string(t));
        if (has_cut_cells(*space))
            throw TypeError("LieDerivative: an advected density hosted on the dual complex of a grid with a "
                            "non-periodic axis (cut cells) is not supported");
    }
    if (options.time_step && !options.flux_limiter)
        throw TypeError("LieDerivative: a time step (LieOptions::time_step) is for LieOptions::flux_limiter only");
    if (const LimitedFlux* limiter = options.flux_limiter.get()) {
        const FormType& t = space->type();
        if (t.degree != n || t.orientation != Orientation::Twisted || t.bundle.kind() != BundleKind::Scalar ||
            &limiter->densities()->manifold() != &space->manifold() || !limiter->densities()->same_type_as(*space))
            throw TypeError("LieDerivative: a flux limiter acts on the twisted scalar n-forms it was created for, not " +
                            to_string(t));
        if (!X.space().same_type_as(*limiter->fluxes()))
            throw TypeError("LieDerivative: a flux limiter needs the vector field as a flux, a " +
                            to_string(limiter->fluxes()->type()) + ", not " + to_string(X.space().type()));
        if (!options.time_step || !options.time_step->space().same_type_as(*limiter->steps()))
            throw TypeError("LieDerivative: a flux limiter needs LieOptions::time_step, a number of LimitedFlux::steps()");
        if (options.mixing_ratio.active())
            throw TypeError("LieDerivative: a flux limiter with a mixing ratio is not supported; call LimitedFlux with "
                            "the mass and its flux as the carrier");
        if (options.reference.form)
            throw TypeError("LieDerivative: a flux limiter with a reference state is not implemented yet");
    }
    if (const MixingRatio& mr = options.mixing_ratio; mr.active() && has_cut_cells(*space)) {
        // The checks of InteriorProduct, which does not take the ratios of cut cells.
        const FormType& t = space->type();
        if (mr.carrier && mr.volume_form)
            throw TypeError("LieDerivative: a mixing ratio has one carrier: a form (MixingRatio::carrier) or the volume "
                            "form (MixingRatio::volume())");
        if (t.degree != n || t.orientation != Orientation::Twisted || t.bundle.kind() != BundleKind::Scalar)
            throw TypeError("LieDerivative: a mixing ratio needs twisted scalar n-forms, not " + to_string(t));
        if (mr.carrier && (!mr.carrier->space().same_type_as(*space) || &mr.carrier->space().manifold() != &space->manifold()))
            throw TypeError("LieDerivative: the carrier of a mixing ratio must be in the space of the form, " + to_string(t));
        const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme.get());
        if (!e || e->options().reconstruction == Reconstruction::Centered)
            throw TypeError("LieDerivative: a mixing ratio needs an upwind-biased ExtrusionScheme (any but the centered one)");
        const FormType flux{n - 1, Orientation::Twisted, Bundle::scalar()};
        if (X.space().type() != flux)
            throw TypeError("LieDerivative: a mixing ratio of forms hosted on the dual complex of a grid with a "
                            "non-periodic axis (cut cells) needs the vector field as a flux, a " +
                            to_string(flux) + ", not " + to_string(X.space().type()));
    }
    return std::shared_ptr<const LieDerivative>(new LieDerivative(X, std::move(space), std::move(scheme), options));
}

const LieOptions& LieDerivative::options() const noexcept { return options_; }

const Form& LieDerivative::velocity() const noexcept { return velocity_ ? *velocity_ : *X_; }

void LieDerivative::refresh_velocity() const
{
    if (!weight_ || !options_.density) return;
    const PetscObjectState s = X_->state() + options_.density->state();
    if (s == velocity_seen_) return;
    weight_->apply(*X_, *options_.density, *velocity_);
    velocity_seen_ = s;
}

const InteriorScheme& LieDerivative::scheme() const noexcept { return *scheme_; }

const Form& LieDerivative::vector_field() const noexcept { return *X_; }

const SpacePtr& LieDerivative::domain() const noexcept { return space_; }

const SpacePtr& LieDerivative::range() const noexcept { return space_; }

void LieDerivative::refresh_reference() const
{
    if (!dref_) return;
    const Form& ref = *options_.reference.form;
    const PetscObjectState s = ref.state();
    if (s == dref_seen_) return;
    derivative(space_)->apply(ref, *dref_);
    derive_exterior(ref, *dref_);
    dref_seen_ = s;
}

void LieDerivative::check(const Form& alpha) const
{
    refresh_velocity();
    refresh_reference();
    if (!alpha.space().same_type_as(*space_))
        throw TypeError(name() + ": the form does not match the space " + to_string(space_->type()));
    check_exterior(alpha, *scheme_, needs_derivative_, name());
    if (inverse_volume_ && !walls_ && alpha.has_exterior_values())
        throw TypeError(name() + ": exterior values of forms on cells cut by walls need a rectilinear geometry and three "
                                 "cells along each axis with walls");
}

void LieDerivative::apply(const Form& alpha, Form& y) const
{
    check(alpha);
    if (!y.space().same_type_as(*space_))
        throw TypeError(name() + ": forms do not match the space " + to_string(space_->type()));
    G_->apply(alpha, y);
}

bool LieDerivative::reads_data() const noexcept { return has_open_axis(*space_); }

bool LieDerivative::lower(ir::NodeBuilder& b) const
{
    // The velocity of a density and the derivative of a reference state are refreshed by check(), which a
    // compiled evaluation does not call; walls (exterior values, inflow data) are not lowered yet.
    if (weight_ || dref_ || has_open_axis(*space_)) return false;
    return ir::lower_subgraph(b, *G_);
}

bool LieDerivative::limited_by_reference() const noexcept
{
    // A limiter that reads a reference state limits the upwind
    // reconstruction too, and has no exact derivative.
    if (!options_.reference.form) return false;
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    const MixingRatio& mr = options_.mixing_ratio;
    return options_.reference.carrier ? std::isfinite(double(mr.lower)) || std::isfinite(double(mr.upper))
                                      : e && e->options().bound != FaceBound::None;
}

bool LieDerivative::has_piecewise_jacobian() const noexcept
{
    if (limited_by_reference()) return false;
    const DerivativeQuality q = differentiability(1);
    return q == DerivativeQuality::Exact || q == DerivativeQuality::Piecewise;
}

OpPtr LieDerivative::piecewise_jacobian(const Form& alpha) const
{
    check(alpha);
    if (has_exact_jacobian()) return G_->jacobian(alpha, Linearization::Exact);
    if (!has_piecewise_jacobian())
        throw TypeError(name() + "::piecewise_jacobian: no derivative of the active branch (a limiter reads the "
                                 "reference state, or an interior product has none)");
    return G_->jacobian(alpha, Linearization::Piecewise);
}

DerivativeQuality LieDerivative::differentiability(int order) const noexcept
{
    if (order <= 0) return DerivativeQuality::Exact;
    DerivativeQuality q = DerivativeQuality::None;
    try {
        q = G_->derivative_quality(order);
    } catch (...) {
        return DerivativeQuality::None;
    }
    return limited_by_reference() ? weakest(q, DerivativeQuality::Approximate) : q;
}

bool LieDerivative::has_exact_jacobian() const noexcept
{
    if (limited_by_reference()) return false;
    // The graph's: with an advected density the velocity depends on alpha,
    // and i_X alpha is linear in X for the centered reconstruction only; the
    // interior products need their exact derivative in the form
    // (InteriorProduct::has_exact_jacobian_right()).
    return G_->has_exact_jacobian();
}

bool LieDerivative::has_dense_jacobian() const noexcept { return G_->has_dense_jacobian(); }

Linearization LieDerivative::kind() const noexcept
{
    return has_exact_jacobian() ? Linearization::Exact : Linearization::Approximate;
}

bool LieDerivative::writes_data() const noexcept { return G_->writes_data(); }

bool LieDerivative::has_data_derivative() const noexcept { return G_->has_data_derivative(); }

OpPtr LieDerivative::jacobian(const Form& alpha) const
{
    check(alpha);
    return G_->jacobian(alpha, kind());
}

OpPtr LieDerivative::approximate_jacobian(const Form& alpha) const
{
    check(alpha);
    return G_->jacobian(alpha, Linearization::Approximate);
}

bool LieDerivative::has_second_derivative() const noexcept
{
    const DerivativeQuality q = differentiability(2);
    return q == DerivativeQuality::Exact || q == DerivativeQuality::Piecewise;
}

Linearization LieDerivative::second_kind() const noexcept
{
    return differentiability(2) == DerivativeQuality::Exact ? Linearization::Exact : Linearization::Piecewise;
}

void LieDerivative::apply_second_derivative(const Form& alpha, const Form& v1, const Form& v2, Form& y) const
{
    if (!has_second_derivative())
        throw TypeError(name() + "::apply_second_derivative: no second derivative (has_second_derivative() is false)");
    check(alpha);
    G_->apply_second_derivative(alpha, v1, v2, y, second_kind());
}

void LieDerivative::apply_second_derivative_transpose(const Form& alpha, const Form& v, const Form& w, Form& z) const
{
    if (!has_second_derivative())
        throw TypeError(name() +
                        "::apply_second_derivative_transpose: no second derivative (has_second_derivative() is false)");
    check(alpha);
    G_->apply_second_derivative_transpose(alpha, v, w, z, second_kind());
}

void LieDerivative::apply_jacobian(const Form& alpha, const Form& v, Form& y) const
{
    check(alpha);
    G_->apply_jacobian(alpha, v, y, kind());
}

void LieDerivative::apply_jacobian_transpose(const Form& alpha, const Form& w, Form& z) const
{
    check(alpha);
    G_->apply_jacobian_transpose(alpha, w, z, kind());
}

OpPtr LieDerivative::vector_field_jacobian(const Form& alpha) const
{
    return vector_field_jacobian(alpha, SwitchDerivative::Included);
}

OpPtr LieDerivative::vector_field_jacobian(const Form& alpha, SwitchDerivative rule) const
{
    check(alpha);
    if (const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
        rule == SwitchDerivative::Held && options_.flux_limiter && e && e->options().upwind_switch != UpwindSwitch::Sign)
        throw TypeError("LieDerivative::vector_field_jacobian: SwitchDerivative::Held does not combine a smooth upwind "
                        "switch with a flux limiter");
    if (options_.density || options_.advected_density)
        throw TypeError("LieDerivative::vector_field_jacobian: not defined with a density (the vector field is then a "
                        "mass flux divided by the face density)");
    if (limits_cut_cells()) {
        const Expr x = Expr::argument(X_->space_ptr(), "X");
        return ComposedOperator::create(limited_divergence(x, Expr::parameter(alpha, "alpha"), false), {x}, name() + " in X")
            ->jacobian(*X_, Linearization::Approximate);
    }
    if (has_cut_cells(*space_))
        throw TypeError("LieDerivative::vector_field_jacobian: forms hosted on the dual complex of a grid with a "
                        "non-periodic axis (cut cells) are not supported");
    if (options_.flux_limiter) {
        // The same graph with the vector field as its argument.
        const Expr x = Expr::argument(X_->space_ptr(), "X"), a = Expr::parameter(alpha, "alpha");
        const auto ik = InteriorProduct::create(X_->space_ptr(), space_, scheme_);
        const Expr L = (*derivative(ik->range()))(limited_flux(x, a, (*ik)(x, a)));
        return ComposedOperator::create(L, {x}, name() + " in X")->jacobian(*X_, Linearization::Approximate);
    }
    return std::make_shared<const LieVectorFieldJacobian>(*X_, alpha, scheme_, options_.fiber, options_.mixing_ratio,
                                                          options_.reference, dref_.get(), rule);
}

const ComposedOperator& LieDerivative::composed() const noexcept { return *G_; }

std::string LieDerivative::name() const
{
    std::string s = "L_X(" + scheme_->name();
    if (options_.fiber == LieFiber::Adjoint) s += ", adjoint fiber";
    if (options_.density) s += ", F/rho";
    if (options_.advected_density) s += ", F/rho(alpha)";
    if ((options_.density || options_.advected_density) && options_.density_order != 2)
        s += ", rho_bar order " + std::to_string(options_.density_order);
    if (options_.mixing_ratio.carrier) s += ", mixing ratio";
    if (options_.mixing_ratio.volume_form) s += ", volume carrier";
    if (options_.flux_limiter) s += ", limited in dt";
    if (options_.reference.form) s += options_.reference.carrier ? ", ratio reference" : ", reference";
    return s + ")";
}

} // namespace declib
