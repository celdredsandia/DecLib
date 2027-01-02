#include "declib/operators/derived.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <map>
#include <memory>
#include <optional>
#include <cmath>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/essential.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/flux_limiter.hpp"
#include "declib/operators/rate_limiter.hpp"
#include "declib/operators/pairing.hpp"
#include "declib/operators/pointwise.hpp"
#include "declib/operators/stencil.hpp"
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
#include "operators/cut_cell_limits.hpp"
#include "operators/exterior_channel.hpp"
#include "operators/extrusion_statements.hpp"
#include "operators/frozen_extrusion.hpp"
#include "operators/limiter_cells.hpp"
#include "operators/node_helpers.hpp"
#include "operators/statement_node.hpp"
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

// The fiber term's derivative in the vector field contracts the velocity gradient g = grad w (VelocityGradient's
// range) with the form alpha cell by cell: y_c = sum_b sign g_(comp(b, c)) alpha_b, with comp = b n + c and sign +1
// for covectors ((grad w)^T omega), comp = c n + b and sign -1 for vectors (-(grad w) T). A bilinear node:
// (alpha, g) -> C(alpha) g, or with `transpose` (alpha, y) -> C(alpha)^T y.
class FiberContraction final : public detail::StatementNode {
public:
    FiberContraction(const SpacePtr& form, const SpacePtr& gradient, bool transpose)
        : StatementNode({{form, true}, {transpose ? form : gradient, true}}, transpose ? gradient : form,
                        transpose ? "fiber contraction^T" : "fiber contraction"),
          cotangent_(form->type().bundle.kind() == BundleKind::Cotangent), transpose_(transpose)
    {
    }
    // Cell by cell: y_c = sign sum_b g_comp(b, c) alpha_b, or g_comp(b, c) = sign alpha_b y_c.
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 2) return false;
        ir::Program& p = b.program();
        const int n = range()->manifold().dimension();
        const int a = b.input(0), x = b.input(1);
        const ir::Field& out = b.field(b.output());
        const ir::Ref sign = p.constant(cotangent_ ? 1 : -1);
        for (unsigned T = 0; T < 8; ++T) {
            if (!((out.strata >> T) & 1u)) continue;
            for (int c = 0; c < n; ++c) {
                ir::Ref y = -1;
                for (int bb = 0; bb < n; ++bb) {
                    const int comp = cotangent_ ? bb * n + c : c * n + bb;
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
    bool cotangent_, transpose_;
};

// The same to fourth order, with g the averages of the gradient over the cells (VelocityGradient of order 4): the
// average of a product is the product of the averages plus, along each axis a on which the cells extend, w_a^2 / 12
// times the product of the derivatives. With central differences of the averages that is
//
//   y_c = sum_b sign (g alpha_b + sum_a k_a (g_+ - g_-)(alpha_b+ - alpha_b-)),   k_a = 1/48,
//
// as in the extrusion's product correction, and left out where that leaves it out: where a neighbour along a is not a
// whole cell of the same width (beside walls).
class FiberContraction4 final : public detail::StatementNode {
public:
    FiberContraction4(const SpacePtr& form, const SpacePtr& gradient, bool transpose, std::function<void(Stencil&)> statements)
        : StatementNode({{form, true}, {transpose ? form : gradient, true}}, transpose ? gradient : form,
                        transpose ? "fiber contraction of order 4^T" : "fiber contraction of order 4"),
          statements_(std::move(statements))
    {
    }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 2) return false;
        const std::vector<std::shared_ptr<const Form>> none;
        Stencil s(b, none);
        statements_(s);
        s.finish();
        return true;
    }

private:
    std::function<void(Stencil&)> statements_;
};

NaryPtr fiber_contraction4(const SpacePtr& form, const SpacePtr& gradient, bool transpose)
{
    const bool cotangent = form->type().bundle.kind() == BundleKind::Cotangent;
    const int n = form->manifold().dimension();
    const bool dual = form->cells().complex == Complex::Dual;
    const Geometry& geometry = form->manifold().geometry();
    auto grids = stag::axis_grids(geometry);
    if (!grids) grids = stag::reference_axis_grids(geometry);
    if (!grids) throw TypeError("fiber term of order 4: needs a rectilinear or structured mapped geometry");
    // k_a by the index along a of cells that extend along it: primal cells, or dual cells around the vertices.
    std::vector<std::vector<Scalar>> k(static_cast<std::size_t>(n));
    for (int a = 0; a < n; ++a) {
        const stag::AxisGrid& G = (*grids)[static_cast<std::size_t>(a)];
        if (G.periodic) continue;
        const auto width = [&](int i) { return dual ? G.centre(i) - G.centre(i - 1) : G.vertex(i + 1) - G.vertex(i); };
        const int first = dual ? 1 : 0, last = G.N - 1; // the whole cells
        for (int i = 0; i <= G.N; ++i) {
            bool same = i > first && i < last;
            for (int s = -1; s <= 1 && same; ++s) same = std::abs(width(i + s) - G.h) < 1e-12 * G.h;
            k[static_cast<std::size_t>(a)].push_back(same ? Scalar(1) / 48 : Scalar(0));
        }
    }
    const auto statements = [=](Stencil& s) {
        const auto at = [](int a, int m) {
            std::array<int, 3> o{};
            o[static_cast<std::size_t>(a)] = m;
            return o;
        };
        const auto weight = [&](int a, int shift) {
            const auto& t = k[static_cast<std::size_t>(a)];
            return t.empty() ? s.constant(Scalar(1) / 48) : s.table(a, t, shift);
        };
        const Scalar sign = cotangent ? 1 : -1;
        for (const unsigned T : s.range_strata())
            for (int c = 0; c < n; ++c) {
                StencilValue y = s.constant(0);
                for (int b = 0; b < n; ++b) {
                    const int comp = cotangent ? b * n + c : c * n + b;
                    // Input 1 is g, or with `transpose` the covector y, whose component c it is.
                    const int from = transpose ? c : comp;
                    StencilValue v = s.read(1, T, {0, 0, 0}, from) * s.read(0, T, {0, 0, 0}, b);
                    for (int a = 0; a < n; ++a) {
                        if ((((T >> a) & 1u) != 0) == dual) continue;
                        const auto slope = [&](int m) { return s.read(0, T, at(a, m + 1), b) - s.read(0, T, at(a, m - 1), b); };
                        if (transpose)
                            v += weight(a, -1) * slope(-1) * s.read(1, T, at(a, -1), from) -
                                 weight(a, 1) * slope(1) * s.read(1, T, at(a, 1), from);
                        else
                            v += weight(a, 0) * slope(0) * (s.read(1, T, at(a, 1), from) - s.read(1, T, at(a, -1), from));
                    }
                    if (transpose) s.assign(T, sign * v, comp);
                    else y += v;
                }
                if (!transpose) s.assign(T, sign * y, c);
            }
    };
    return std::make_shared<const FiberContraction4>(form, gradient, transpose, statements);
}

NaryPtr fiber_contraction(const SpacePtr& form, const SpacePtr& gradient, bool transpose, int order)
{
    if (order == 4) return fiber_contraction4(form, gradient, transpose);
    return std::make_shared<const FiberContraction>(form, gradient, transpose);
}

// The fiber term of L_X on forms valued in the tangent or cotangent bundle,
// in the global Cartesian frame: y_sigma = -G_sigma x_sigma for vectors and
// y_sigma = G_sigma^T x_sigma for covectors, with G_sigma = grad X at the
// center of sigma (G^a_b = d_b X^a), or to fourth order (fiber_contraction4()). Holds X by reference.
class FiberTerm final : public LinearOperator {
public:
    FiberTerm(const Form& X, SpacePtr space, int order)
        : X_(&X), space_(std::move(space)), grad_(VelocityGradient::create(X.space_ptr(), space_, order))
    {
        cotangent_ = space_->type().bundle.kind() == BundleKind::Cotangent;
        // Order 4 reads the gradient at neighbouring cells too: as a form, not from the rows of the matrix.
        if (order == 4 || !grad_->stencil()) {
            G_.emplace(grad_->range()->zeros());
            C_ = fiber_contraction(space_, grad_->range(), false, order)->derivative(0, {nullptr, &*G_});
        }
    }
    const SpacePtr& domain() const noexcept override { return space_; }
    const SpacePtr& range() const noexcept override { return space_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        if (C_)
            contraction().apply(x, y);
        else
            apply_statements(x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        if (C_)
            contraction().apply_transpose(y, x);
        else
            apply_statements_transpose(y, x);
    }
    Mat assemble(MatType type) const override
    {
        return C_ ? contraction().assemble(type) : assemble_statements(type);
    }
    std::string name() const override { return cotangent_ ? "-(grad X)^T" : "grad X"; }
    // y[s, a] = sum_b (+-) G[s, comp](p) x[s, b](p), with the rows of G = grad X computed from the values of X
    // (a coefficient field, followed as X changes) by the velocity gradient's stencil rows.
    bool lower(ir::NodeBuilder& b) const override
    {
        const ir::MatrixStencil* S = C_ ? nullptr : grad_->stencil();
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
    // C_ with grad X brought up to date.
    const LinearOperator& contraction() const
    {
        if (X_->state() != seen_) {
            grad_->apply(*X_, *G_);
            seen_ = X_->state();
        }
        return *C_;
    }

    const Form* X_;
    SpacePtr space_;
    std::shared_ptr<const VelocityGradient> grad_;
    bool cotangent_ = false;
    // Where the gradient's rows have no statements (one-sided differences at walls of a curved grid that reach
    // beyond a narrow ghost layer): grad X as a form, and its contraction with the argument.
    mutable std::optional<Form> G_;
    OpPtr C_;
    mutable PetscObjectState seen_ = -1;
};

// The fiber term for @p space, or null when L_X acts componentwise.
// @throws TypeError for bundles without a natural Lie derivative.
OpPtr fiber_term(const Form& X, const SpacePtr& space, const char* who, int order = 2)
{
    switch (space->type().bundle.kind()) {
    case BundleKind::Scalar:
    case BundleKind::Trivial: return nullptr;
    case BundleKind::Tangent:
    case BundleKind::Cotangent: return std::make_shared<const FiberTerm>(X, space, order);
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

detail::StencilOp derivative_rows(const FormSpace& space)
{
    const FormType& t = space.type();
    return detail::exterior_derivative_stencil(space.manifold().dimension(), space.cells().complex, t.degree,
                                               t.bundle.rank());
}

ir::Offset offset(const detail::StencilTerm& t) { return {t.off[0], t.off[1], t.off[2]}; }

// f(row, the strata its terms read, fiber component) for the rows of d on @p space.
template <class F>
void for_each_row(const FormSpace& space, const F& f)
{
    const int n = space.manifold().dimension();
    const auto S = derivative_rows(space);
    std::array<unsigned, 8> axes_of{};
    for (unsigned m = 0; m < (1u << n); ++m)
        axes_of[static_cast<std::size_t>(stag::detail::stratum_index(m, n))] = m;
    for (const auto& row : S.rows) {
        std::vector<unsigned> src;
        for (const auto& term : row.terms) src.push_back(axes_of[static_cast<std::size_t>(term.src)]);
        for (int c = 0; c < S.ncomp; ++c) f(row, src, c);
    }
}

// The exterior values of d alpha from those of alpha: d of the de Rham
// projection is the projection of d omega, cell by cell, wherever the faces
// of a cell are in the ghost layers. A linear map between the exterior
// values only (its owned part is zero), with its transpose. The cells of a
// primal-hosted form in the boundary count as zero: they are values of the
// form itself (WallDerivative).
class ExteriorOfDerivative final : public LinearOperator {
public:
    ExteriorOfDerivative(SpacePtr domain, SpacePtr range)
        : domain_(std::move(domain)), range_(std::move(range)), out_(range_->zeros()), out_t_(domain_->zeros())
    {
    }
    const SpacePtr& domain() const noexcept override { return domain_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override { apply_statements(x, y); }
    void apply_transpose(const Form& y, Form& x) const override { apply_statements_transpose(y, x); }
    bool reads_exterior_values() const noexcept override { return true; }
    bool writes_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return "exterior values of d"; }
    // The exterior part of y alone.
    void write(const Form& x, Form& y, bool transpose) const
    {
        if (!x.has_exterior_values()) {
            y.clear_exterior_values();
            return;
        }
        Form& t = transpose ? out_t_ : out_;
        if (transpose) apply_transpose(x, t);
        else apply(x, t);
        DECLIB_PETSC(VecCopy(t.exterior_vec(), y.exterior_vec_mut()));
    }
    // ext y(p) = sum_t coef_t ext x(p + off_t), zero where a cell of the
    // sum is not in the ghosted box.
    bool lower(ir::NodeBuilder& b) const override
    {
        ir::Program& p = b.program();
        const int x = b.input(0);
        for_each_row(*domain_, [&](const detail::StencilRow& row, const std::vector<unsigned>& src, int c) {
            ir::Ref v = -1;
            for (std::size_t t = 0; t < row.terms.size(); ++t) {
                const ir::Ref r = p.multiply(p.constant(row.terms[t].coef),
                                             beyond(p, p.read_exterior(x, src[t], c, offset(row.terms[t])), x, src[t],
                                                    offset(row.terms[t])));
                v = v < 0 ? r : p.add(v, r);
            }
            for (std::size_t t = 0; t < row.terms.size(); ++t)
                v = p.guard(v, x, src[t], offset(row.terms[t]), ir::guard_ghosted);
            b.assign_exterior(row.dst_axes, c, v);
        });
        return true;
    }
    // In gather form: x(p) takes coef_t y(p - off_t) from the rows whose
    // cells are all in the ghosted box.
    bool lower_transpose(ir::NodeBuilder& b) const override
    {
        ir::Program& p = b.program();
        const int y = b.input(0), x = b.output();
        std::map<std::pair<unsigned, int>, ir::Ref> sum;
        for_each_row(*domain_, [&](const detail::StencilRow& row, const std::vector<unsigned>& src, int c) {
            for (std::size_t t = 0; t < row.terms.size(); ++t) {
                const ir::Offset o = offset(row.terms[t]), at{-o[0], -o[1], -o[2]};
                ir::Ref v = p.multiply(p.constant(row.terms[t].coef), p.read_exterior(y, row.dst_axes, c, at));
                for (std::size_t s = 0; s < row.terms.size(); ++s) {
                    const ir::Offset q = offset(row.terms[s]);
                    v = p.guard(v, x, src[s], {at[0] + q[0], at[1] + q[1], at[2] + q[2]}, ir::guard_ghosted);
                }
                v = p.guard(v, y, row.dst_axes, at, ir::guard_ghosted);
                const auto [it, first] = sum.emplace(std::pair{src[t], c}, v);
                if (!first) it->second = p.add(it->second, v);
            }
        });
        for (const auto& [at, v] : sum) b.assign_exterior(at.first, at.second, beyond(p, v, x, at.first, {0, 0, 0}));
        return true;
    }

private:
    // r where the cell is outside the domain, else 0; r itself for forms without cells in the boundary.
    ir::Ref beyond(ir::Program& p, ir::Ref r, int field, unsigned stratum, ir::Offset at) const
    {
        return has_wall_cells(*domain_) ? p.guard(r, field, stratum, at, ir::guard_outside) : r;
    }
    SpacePtr domain_, range_;
    mutable Form out_, out_t_;
};

// True if L_X of alpha needs the boundary fluxes of a dual-hosted form: alpha
// is hosted on the dual complex, has inflow data and the grid has a
// non-periodic axis.
using detail::has_cut_cells;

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

// d alpha with the exterior values of d alpha derived from those of alpha.
// Linear; its matrix is d's (exterior values are data, not part of the
// linear part). @p d may carry more linear terms with d's spaces
// (DualDerivative's Jacobian).
class DerivativeWithExterior final : public LinearOperator {
public:
    explicit DerivativeWithExterior(OpPtr d) : d_(std::move(d))
    {
        // A periodic grid has no exterior values.
        if (has_open_axis(*d_->domain()))
            exterior_ = std::make_shared<const ExteriorOfDerivative>(d_->domain(), d_->range());
    }
    const SpacePtr& domain() const noexcept override { return d_->domain(); }
    const SpacePtr& range() const noexcept override { return d_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        d_->apply(x, y);
        if (exterior_) exterior_->write(x, y, false);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        d_->apply_transpose(y, x);
        if (exterior_) exterior_->write(y, x, true);
    }
    Mat assemble(MatType type) const override { return d_->assemble(type); }
    Mat assemble_transpose(MatType type) const override { return d_->assemble_transpose(type); }
    bool reads_boundary_data() const noexcept override { return d_->reads_boundary_data(); }
    bool writes_boundary_data() const noexcept override { return d_->writes_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return exterior_ != nullptr; }
    bool writes_exterior_values() const noexcept override { return exterior_ != nullptr; }
    bool has_data_transpose() const noexcept override { return d_->has_data_transpose(); }
    std::string name() const override { return d_->name(); }
    bool lower(ir::NodeBuilder& b) const override
    {
        return d_->lower(b) && (!exterior_ || exterior_->lower(b));
    }
    bool lower_transpose(ir::NodeBuilder& b) const override
    {
        return exterior_ && transpose(d_)->lower(b) && exterior_->lower_transpose(b);
    }

private:
    OpPtr d_;
    std::shared_ptr<const ExteriorOfDerivative> exterior_;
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

// alpha -> d alpha with its exterior values, for a primal-hosted form with
// cells in the boundary. Those cells are degrees of freedom, so the exterior
// values of d alpha beside them read alpha's own values there and the data
// only beyond the boundary: a wall value that differs from the data makes a
// jump between the wall and the first cells outside, which the flow carries
// away. (From the data alone the wall value would drop out of L_X alpha, and
// data that disagree with it would never enter.) Linear in alpha and its
// data, but d alpha has exterior values only where alpha has them: a
// nonlinear node, whose derivative takes that from the point.
class WallDerivative final : public NonlinearOperator {
public:
    explicit WallDerivative(OpPtr d) : d_(std::move(d)) {}
    const SpacePtr& domain() const noexcept override { return d_->domain(); }
    const SpacePtr& range() const noexcept override { return d_->range(); }
    void apply(const Form& alpha, Form& y) const override { run(Part::Value, {&alpha}, y); }
    OpPtr jacobian(const Form& alpha) const override;
    DECLIB_ZERO_SECOND_DERIVATIVE(true)
    bool reads_data() const noexcept override { return true; }
    bool writes_data() const noexcept override { return true; }
    bool has_data_derivative() const noexcept override { return true; }
    std::string name() const override { return d_->name() + " (walls)"; }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (!d_->lower(b)) return false;
        ir::Program& p = b.program();
        const int x = b.input(0);
        const ir::Ref has = p.exterior_flag(x);
        b.keep_exterior_with(x);
        for_each_row(*domain(), [&](const detail::StencilRow& row, const std::vector<unsigned>& src, int c) {
            ir::Ref v = p.constant(0);
            for (std::size_t t = 0; t < row.terms.size(); ++t) {
                const ir::Offset o = offset(row.terms[t]);
                const ir::Ref own = p.guard(p.read(x, src[t], c, o), x, src[t], o),
                              data = p.guard(p.read_exterior(x, src[t], c, o), x, src[t], o, ir::guard_outside);
                v = p.add(v, p.multiply(p.constant(row.terms[t].coef), p.add(own, data)));
            }
            for (std::size_t t = 0; t < row.terms.size(); ++t)
                v = p.guard(v, x, src[t], offset(row.terms[t]), ir::guard_ghosted);
            // Outside the domain only, so that the transpose reads no more of a covector.
            v = p.guard(v, b.output(), row.dst_axes, {0, 0, 0}, ir::guard_outside);
            b.assign_exterior(row.dst_axes, c, p.multiply(has, v));
        });
        return true;
    }

    // d alpha with the exterior values that alpha's data give, the cells in the boundary counted as zero there.
    OpPtr of_the_data() const { return std::make_shared<const DerivativeWithExterior>(d_); }

private:
    friend class WallDerivativeAt;
    using Part = detail::OwnStatements::Part;
    void run(Part part, const std::vector<const Form*>& x, Form& y) const
    {
        own_.run([this] { return detail::own_node(*this); }, part, 0, Linearization::Exact, x, y);
    }
    OpPtr d_;
    mutable detail::OwnStatements own_;
};

// The derivative of WallDerivative at alpha (by reference). Its matrix is
// d's; what the boundary cells give through the exterior values enters the
// products with it (detail::DerivesExterior).
class WallDerivativeAt final : public LinearOperator, public detail::DerivesExterior {
public:
    WallDerivativeAt(std::shared_ptr<const WallDerivative> D, const Form& alpha) : D_(std::move(D)), alpha_(&alpha) {}
    const SpacePtr& domain() const noexcept override { return D_->domain(); }
    const SpacePtr& range() const noexcept override { return D_->range(); }
    void apply(const Form& x, Form& y) const override { D_->run(WallDerivative::Part::Tangent, {alpha_, &x}, y); }
    void apply_transpose(const Form& y, Form& x) const override
    {
        D_->run(WallDerivative::Part::Adjoint, {alpha_, &y}, x);
    }
    Mat assemble(MatType type) const override { return D_->d_->assemble(type); }
    Mat assemble_transpose(MatType type) const override { return D_->d_->assemble_transpose(type); }
    Mat through_exterior(const detail::ReadsExterior& A, MatType type) const override
    {
        return alpha_->has_exterior_values() ? A.exterior_matrix(derivative_rows(*domain()), *domain(), type) : nullptr;
    }
    bool reads_exterior_values() const noexcept override { return true; }
    bool writes_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return D_->name(); }

private:
    std::shared_ptr<const WallDerivative> D_;
    const Form* alpha_;
};

OpPtr WallDerivative::jacobian(const Form& alpha) const
{
    return std::make_shared<const WallDerivativeAt>(std::static_pointer_cast<const WallDerivative>(shared_from_this()),
                                                    alpha);
}

// alpha -> d alpha with its exterior values on forms without cut cells.
class DerivativeNode {
public:
    explicit DerivativeNode(const OpPtr& d)
    {
        if (has_wall_cells(*d->domain())) walls_ = std::make_shared<const WallDerivative>(d);
        else plain_ = std::make_shared<const DerivativeWithExterior>(d);
    }
    [[nodiscard]] const SpacePtr& range() const { return walls_ ? walls_->range() : plain_->range(); }
    void apply(const Form& alpha, Form& y) const
    {
        if (walls_) walls_->apply(alpha, y);
        else plain_->apply(alpha, y);
    }
    [[nodiscard]] Expr operator()(const Expr& alpha) const { return walls_ ? (*walls_)(alpha) : (*plain_)(alpha); }

private:
    std::shared_ptr<const WallDerivative> walls_;
    OpPtr plain_;
};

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
        : X_(&X), kernel_(std::move(kernel)), d_(std::move(d)), traced_(std::move(traced)),
          exterior_(d_->domain(), d_->range())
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
        exterior_.write(x, y, false);
        kernel_->add_boundary_traces(*X_, x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        traced_->apply_transpose(y, x);
        if (y.has_exterior_values()) exterior_.write(y, x, true);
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
    ExteriorOfDerivative exterior_;
};

// alpha -> d alpha with its exterior values (DerivativeWithExterior), plus
// the trace of alpha on the pieces of the cut cells in the boundary (see
// detail::InteriorKernel::add_boundary_traces, from the kernel of
// i_X on d alpha). Holds X by reference.
class DualDerivative final : public NonlinearOperator {
public:
    DualDerivative(const Form& X, std::shared_ptr<const detail::InteriorKernel> kernel, OpPtr d)
        : X_(&X), kernel_(std::move(kernel)), d_(std::move(d)),
          with_exterior_(std::make_shared<const DerivativeWithExterior>(d_)),
          trace_(std::make_shared<const BoundaryClosure>(kernel_, X, d_->domain(), d_->range(), true))
    {
    }
    const SpacePtr& domain() const noexcept override { return d_->domain(); }
    const SpacePtr& range() const noexcept override { return d_->range(); }
    void apply(const Form& alpha, Form& y) const override
    {
        with_exterior_->apply(alpha, y);
        if (needs_boundary_fluxes(alpha)) kernel_->add_boundary_traces(*X_, alpha, y);
    }
    // d with the exterior values it derives, and with inflow data on alpha the traces.
    OpPtr jacobian(const Form& alpha) const override
    {
        if (!needs_boundary_fluxes(alpha)) return with_exterior_;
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
    OpPtr with_exterior_;
    OpPtr trace_;
};

// On block stencils at walls, whose i_X is a kernel and not statements: the
// part of the derivative of i_X d alpha that goes through the exterior
// values of d alpha derived from the cells of alpha in the boundary (see
// WallDerivative): beta -> i_X of those exterior values, with the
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
        return kernel_->assemble_wall_inflow(*X_, *da_, derivative_rows(s), s.dm(), type, weights_);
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
        const OpPtr i = derivative ? ik1->derivative_in_form(X, da_) : ik1->linearization(X, da_);
        if (const auto* D = dynamic_cast<const WallDerivative*>(dnode_.get()))
            op_ = i * D->of_the_data() + std::make_shared<const WallInflow>(ik1->kernel(), X, alpha, da_, ik1->range(),
                                                                            detail::IxWeights{derivative ? 1 : 0});
        else op_ = i * dnode_->jacobian(alpha);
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
// DualDerivative (dual-hosted forms) or, with block stencils, WallDerivative (primal-hosted ones):
// the i_X d term in one node, since i_X reads the cut cells of d alpha by its
// exterior values (InteriorProduct::linearization() at d alpha, not
// fix_left()), and those exterior values depend on alpha's cells in the
// boundary. Holds X by reference.
class BoundedInteriorDerivative final : public NonlinearOperator {
public:
    BoundedInteriorDerivative(const Form& X, std::shared_ptr<const InteriorProduct> ik1, NonlinearPtr dnode)
        : X_(&X), ik1_(std::move(ik1)), dnode_(std::move(dnode)), da_(dnode_->range()->zeros())
    {
    }
    const SpacePtr& domain() const noexcept override { return dnode_->domain(); }
    const SpacePtr& range() const noexcept override { return ik1_->range(); }
    void apply(const Form& alpha, Form& y) const override
    {
        dnode_->apply(alpha, da_);
        ik1_->apply(*X_, da_, y);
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
        const Form jv = (*dnode_->jacobian(alpha))(v), ju = (*linear_part(alpha))(u);
        ik1_->apply_second_derivative(1, 1, *X_, da_, jv, ju, y);
        if (!at_walls(alpha)) return;
        // The part of u in the boundary cells, through the exterior values of d u.
        Form t = y.space_ptr()->zeros();
        WallInflow(ik1_->kernel(), *X_, alpha, da_, ik1_->range(), {6, nullptr, &jv}).apply(u, t);
        y.axpy(1, t);
    }
    void apply_second_derivative_transpose(const Form& alpha, const Form& v, const Form& w, Form& z) const override
    {
        if (!has_second_derivative()) NonlinearOperator::apply_second_derivative_transpose(alpha, v, w, z);
        if (ik1_->is_linear_in_right()) {
            z.fill(0);
            return;
        }
        const OpPtr J = linear_part(alpha);
        dnode_->apply(alpha, da_);
        const Form jv = (*dnode_->jacobian(alpha))(v);
        Form h = J->range()->zeros();
        ik1_->apply_second_derivative_transpose(1, 1, *X_, da_, jv, w, h);
        J->apply_transpose(h, z);
        if (!at_walls(alpha)) return;
        Form t = z.space_ptr()->zeros();
        WallInflow(ik1_->kernel(), *X_, alpha, da_, ik1_->range(), {6, nullptr, &jv}).apply_transpose(w, t);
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
    // The derivative of d alpha, without what its exterior values take from alpha's cells in the boundary (WallInflow).
    OpPtr linear_part(const Form& alpha) const
    {
        const auto* D = dynamic_cast<const WallDerivative*>(dnode_.get());
        return D ? D->of_the_data() : dnode_->jacobian(alpha);
    }

    const Form* X_;
    std::shared_ptr<const InteriorProduct> ik1_;
    NonlinearPtr dnode_;
    mutable Form da_;
};

// The velocity u^b = i_X dx^b at the points of the 0-forms V along each bounded axis b, with the extrusion's interpolation; x^b is
// the coordinate of the reference grid on a mapped one.
std::pair<std::vector<int>, std::vector<Expr>> velocities_across_walls(const Expr& x, const SpacePtr& V, int velocity_order)
{
    const DiscreteManifold& M = V->manifold();
    const Geometry* mapped = stag::reference_geometry(M.geometry());
    const auto grids = mapped ? stag::reference_axis_grids(M.geometry()) : stag::axis_grids(M.geometry());
    const Geometry& flat = mapped ? *mapped : M.geometry();
    const SpacePtr E = derivative(V)->range();
    ExtrusionOptions o;
    o.reconstruction = Reconstruction::Upwind;
    o.velocity_order = velocity_order;
    const auto ik = InteriorProduct::create(x.space(), E, ExtrusionScheme::create(o));
    std::pair<std::vector<int>, std::vector<Expr>> out;
    for (int b = 0; b < M.dimension(); ++b) {
        if ((*grids)[static_cast<std::size_t>(b)].periodic) continue;
        out.first.push_back(b);
        const FormFunction dx = [b](std::span<const Real>, std::span<Scalar> v) {
            std::fill(v.begin(), v.end(), Scalar(0));
            v[static_cast<std::size_t>(b)] = 1;
        };
        auto unit = std::make_shared<Form>(E->zeros());
        flat.de_rham(dx, *unit);
        flat.de_rham_exterior(dx, *unit, unit->exterior_vec_mut());
        out.second.push_back((*ik)(x, Expr::parameter(std::shared_ptr<const Form>(std::move(unit)), "dx" + std::to_string(b))));
    }
    return out;
}

// The velocity out of the domain at the wall of axis b on the low or high side: from u^b (input `input`) at the two dual vertices
// nearest to it, the first at the offset `nearest` along b, extrapolated to the wall as for the trace of a 0-form.
StencilValue velocity_out(Stencil& s, int input, int b, const stag::AxisGrid& G, bool low, int nearest)
{
    const unsigned cell = (1u << s.dimension()) - 1u;
    const Scalar out = low ? -1 : 1;
    const int first = low ? 0 : G.N - 1, in = low ? 1 : -1;
    const Real at[2] = {G.centre(first), G.centre(first + in)}, wall = low ? G.origin : G.origin + G.length;
    Real w[2] = {1, 0};
    stag::detail::moment_weights(2, at, at, wall, wall, 0, w);
    return w[0] * (out * s.read(input, cell, detail::Cells::along(b, nearest))) +
           w[1] * (out * s.read(input, cell, detail::Cells::along(b, nearest + in)));
}

// The derivative da of a 0-form f on dual vertices, with the edges cut by outflow walls limited where they are upwind.
// Between an outflow wall and the first vertex inside the velocity may change sign. The edge between them, whose value on
// the wall is extrapolated from inside, is then the upwind edge of that vertex, and with a face bound the vertex moves
// towards f at the other end of it. This node keeps that value between the f of the two vertices nearest to the wall:
// it adds to the edge what brings its jump, as the extrusion reads it (with its outer part), between zero and the jump
// to the second vertex. On a mapped geometry the axes, the edges and the velocity's components are those of the reference grid,
// as for the trace itself. (da, f, the velocity along each bounded axis at the vertices) -> the 1-form to add.
Expr limited_outflow_traces(const Expr& x, const Expr& f, const Expr& da, int velocity_order)
{
    const DiscreteManifold& M = f.space()->manifold();
    const int n = M.dimension();
    const Geometry* mapped = stag::reference_geometry(M.geometry());
    const auto grids = mapped ? stag::reference_axis_grids(M.geometry()) : stag::axis_grids(M.geometry());
    const Geometry& flat = mapped ? *mapped : M.geometry();
    const SpacePtr V = f.space(), E = da.space();
    const auto [axes, velocities] = velocities_across_walls(x, V, velocity_order);
    std::vector<Expr> inputs{da, f};
    inputs.insert(inputs.end(), velocities.begin(), velocities.end());
    // The edges' lengths with the sign of their orientation.
    auto lengths = std::make_shared<Form>(E->zeros());
    flat.de_rham([](std::span<const Real>, std::span<Scalar> v) { std::fill(v.begin(), v.end(), Scalar(1)); }, *lengths);
    const auto statements = [n, axes, grids](Stencil& s) {
        namespace sm = stencil_math;
        const unsigned cell = (1u << n) - 1u;
        for (std::size_t k = 0; k < axes.size(); ++k) {
            const int b = axes[k];
            const stag::AxisGrid& G = (*grids)[static_cast<std::size_t>(b)];
            const unsigned edge = cell ^ (1u << b);
            const auto side = [&](bool low) {
                const auto vertex = [&](int q) { return detail::Cells::along(b, low ? q : -1 - q); };
                const Scalar out = low ? -1 : 1;
                const int velocity = 2 + static_cast<int>(k);
                const StencilValue u0 = out * s.read(velocity, cell, vertex(0));
                const StencilValue leaves = velocity_out(s, velocity, b, G, low, low ? 0 : -1);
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

// The smallest and the largest exterior value of the 0-form f beside each point that the flow along x brings in through a wall, f
// itself where there is none: RateSurroundings::least_entering and most_entering.
std::pair<Expr, Expr> entering_range(const Expr& x, const Expr& f, int velocity_order)
{
    const SpacePtr V = f.space();
    const Geometry& geometry = V->manifold().geometry();
    const auto grids = stag::reference_geometry(geometry) ? stag::reference_axis_grids(geometry) : stag::axis_grids(geometry);
    const auto [axes, velocities] = velocities_across_walls(x, V, velocity_order);
    const bool dual = V->cells().complex == Complex::Dual;
    const unsigned points = dual ? (1u << V->manifold().dimension()) - 1u : 0u;
    std::vector<Expr> inputs{f};
    inputs.insert(inputs.end(), velocities.begin(), velocities.end());
    const auto side = [&](bool least) {
        const auto statements = [=, axes = axes](Stencil& s) {
            namespace sm = stencil_math;
            const StencilValue own = s.read(0, points), one = s.constant(1);
            StencilValue bound = own;
            for (std::size_t k = 0; k < axes.size(); ++k) {
                const int b = axes[k], velocity = 1 + static_cast<int>(k);
                const stag::AxisGrid& G = (*grids)[static_cast<std::size_t>(b)];
                for (bool low : {true, false}) {
                    std::vector<Scalar> at(static_cast<std::size_t>(G.N) + 1, 0);
                    at[static_cast<std::size_t>(low ? 0 : dual ? G.N - 1 : G.N)] = 1;
                    const StencilValue away = 0.5 - s.table(b, at); // >= 0 but beside this wall
                    StencilValue leaves = (low ? -1.0 : 1.0) * s.read(velocity, points);
                    // On dual vertices the value at the wall itself is the data's where the flow enters there.
                    if (dual) leaves = sm::max(leaves, velocity_out(s, velocity, b, G, low, 0));
                    const StencilValue closed = sm::select(away, one, sm::select(0.5 - s.has_exterior(0), one, sm::select(leaves, one, -one)));
                    const StencilValue v = sm::select(closed, own, s.exterior(0, points, detail::Cells::along(b, low ? -1 : 1)));
                    bound = least ? sm::min(bound, v) : sm::max(bound, v);
                }
            }
            s.assign(points, bound);
        };
        return (*StencilOperator::create(std::vector<SpacePtr>(inputs.size(), V), V, statements,
                                         least ? "smallest entering value" : "largest entering value"))(inputs);
    };
    return {side(true), side(false)};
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

// The part of D^T S_V u from the cells beyond the boundary. On a grid with a
// non-periodic axis a boundary face of D also bounds a cell beyond the
// boundary: c there takes S_V u of that cell from the exterior values of u,
// as D^T would on the unbounded grid, so that the fiber term stays
// consistent at the boundary cells.
class OuterCells final : public LinearOperator {
public:
    // The signs are constant on the cells, per component.
    OuterCells(SpacePtr u, const Form& signs, SpacePtr range) : u_(std::move(u)), range_(std::move(range))
    {
        namespace sd = stag::detail;
        const int n = u_->manifold().dimension();
        const unsigned full = (1u << n) - 1u;
        DM dm = signs.space().dm();
        const auto l = sd::local_layout(dm);
        const auto slots = sd::slots_of(dm, n);
        const sd::Box own = sd::owned_cells(dm, full);
        std::vector<Real> s(static_cast<std::size_t>(signs.space().type().bundle.rank()), 0);
        const PetscScalar* a = nullptr;
        Vec local = signs.local_vec();
        DECLIB_PETSC(VecGetArrayRead(local, &a));
        if (own.size() > 0)
            for (std::size_t c = 0; c < s.size(); ++c)
                s[c] = PetscRealPart(a[l.index(own.lo[0], own.lo[1], own.lo[2], slots.s[sd::stratum_index(full, n)][c])]);
        DECLIB_PETSC(VecRestoreArrayRead(local, &a));
        signs_ = std::move(s);
    }
    const SpacePtr& domain() const noexcept override { return u_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override { apply_statements(x, y); }
    void apply_transpose(const Form&, Form&) const override { throw Error(name() + ": no transpose"); }
    bool reads_exterior_values() const noexcept override { return true; }
    std::string name() const override { return "D^T from the cells beyond the boundary"; }
    bool lower(ir::NodeBuilder& b) const override
    {
        ir::Program& p = b.program();
        const int n = u_->manifold().dimension(), u = b.input(0);
        const unsigned full = (1u << n) - 1u;
        std::map<std::pair<unsigned, int>, ir::Ref> sum;
        for (const auto& row : detail::exterior_derivative_stencil(n, range_->cells().complex, n - 1, 1).rows)
            for (const auto& t : row.terms) {
                unsigned src = 0;
                for (unsigned m = 0; m <= full; ++m)
                    if (stag::detail::stratum_index(m, n) == t.src) src = m;
                const ir::Offset at{-t.off[0], -t.off[1], -t.off[2]};
                for (std::size_t c = 0; c < signs_.size(); ++c) {
                    const int k = static_cast<int>(c);
                    const ir::Ref v = p.multiply(p.constant(t.coef * signs_[c]),
                                                 p.guard(p.read_exterior(u, full, k, at), u, full, at, ir::guard_outside));
                    const auto [it, first] = sum.emplace(std::pair{src, k}, v);
                    if (!first) it->second = p.add(it->second, v);
                }
            }
        for (const auto& [at, v] : sum) b.assign(at.first, at.second, v);
        return true;
    }

private:
    SpacePtr u_, range_;
    std::vector<Real> signs_;
};

// The fiber term of L_u on covector-valued volume forms that makes L_u skew-adjoint (see LieDerivative),
// -K_m^dagger u. With V the space of m, W = V* that of u, T that of t = i_w m, D = d : T -> V and A_m the
// matrix of w -> i_w m with the reconstruction frozen (upwind side from u, WENO weights from m),
//
//   <K_m w, u>_V = (S_V D A_m w) . u = w . A_m^T c,   c = D^T (S_V u),
//
// so K_m^dagger u = S_W A_m^T c: A_m^T is the transpose in the velocity of the frozen extrusion E(u, m; ., m).
// Its derivatives in m are those of E, the weights included; with `picard` Picard linearizations freeze them. A
// reference state is part of A_m, which is then affine in m.
Expr adjoint_fiber(const Expr& u, const Expr& m, const SpacePtr& V, const InteriorProduct& ik, const OpPtr& d, bool picard)
{
    const SpacePtr& U = u.space();
    const Form sv = pairing_signs(V);
    Form sw = pairing_signs(U);
    sw.scale(-1);
    Expr c = (*transpose(d))((*diagonal(sv.copy()))((*layout_identity(U, V))(u)));
    // The cells beyond the boundary come from the exterior values of u.
    if (has_open_axis(*V)) c = c + (*std::make_shared<const OuterCells>(U, sv, ik.range()))(u);
    return (*layout_identity(U, V))((*diagonal(std::move(sw)))(ik.transpose_in_velocity(u, m, c, picard)));
}

} // namespace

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

// w -> (grad w)^T omega for covectors and -(grad w) T for vectors: the derivative in the vector field of the fiber
// term, C(alpha) G w with the velocity gradient G at the cell centers. Holds the form by reference; frozen_apply()
// lowers it to the bilinear contraction node of (alpha, G w).
class FiberVectorFieldJacobian final : public LinearOperator, public detail::Lowerable {
public:
    FiberVectorFieldJacobian(const Form& alpha, SpacePtr vector_space, int order)
        : alpha_(&alpha), grad_(VelocityGradient::create(std::move(vector_space), alpha.space_ptr(), order)),
          C_(fiber_contraction(alpha.space_ptr(), grad_->range(), false, order)),
          Ct_(fiber_contraction(alpha.space_ptr(), grad_->range(), true, order))
    {
    }
    const SpacePtr& domain() const noexcept override { return grad_->domain(); }
    const SpacePtr& range() const noexcept override { return C_->range(); }
    void apply(const Form& w, Form& y) const override
    {
        check_args(w, y);
        Form g = grad_->range()->zeros();
        grad_->apply(w, g);
        C_->apply({alpha_, &g}, y);
    }
    void apply_transpose(const Form& y, Form& w) const override
    {
        check_args(w, y);
        Form g = grad_->range()->zeros();
        Ct_->apply({alpha_, &y}, g);
        grad_->apply_transpose(g, w);
    }
    Mat assemble(MatType type) const override
    {
        Mat C = C_->derivative(1, {alpha_, nullptr})->assemble(type);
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
        return range()->type().bundle.kind() == BundleKind::Cotangent ? "(grad w)^T m" : "-(grad w) T";
    }
    std::optional<Expr> lower(const Coefficients& c, const Expr& w) const override
    {
        const Expr* ea = detail::coefficient_expr(c, alpha_);
        if (!ea) return std::nullopt;
        return (*C_)({*ea, (*grad_)(w)});
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        const Expr* ea = detail::coefficient_expr(c, alpha_);
        if (!ea) return std::nullopt;
        return (*transpose(grad_))((*Ct_)({*ea, y}));
    }

private:
    const Form* alpha_;
    std::shared_ptr<const VelocityGradient> grad_;
    NaryPtr C_, Ct_; // the contraction with alpha and its transpose
};

// w -> d i_w alpha + i_w d alpha (+ the fiber term's derivative) with the
// reconstruction frozen at (X, alpha); refreshes d alpha when alpha changes.
class LieVectorFieldJacobian final : public LinearOperator, public detail::Lowerable {
public:
    // With a reference state @p ref, @p dref is d of it (kept up to date by the caller).
    LieVectorFieldJacobian(const Form& X, const Form& alpha, const std::shared_ptr<const InteriorScheme>& scheme,
                           LieFiber fiber, int gradient_order = 2, const MixingRatio& mixing_ratio = {}, ReferenceState ref = {},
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
            d_.emplace(derivative(range_));
            da_ = std::make_unique<Form>(d_->range()->zeros());
            ReferenceState dref_state{dref};
            dref_state.face_order = ref.face_order;
            const auto ik1 = InteriorProduct::create_for_derivative(domain_, d_->range(), scheme, dref_state);
            const OpPtr t = frozen(*ik1, *da_);
            transport = transport ? transport + t : t;
        }
        op_ = transport;
        const BundleKind kind = range_->type().bundle.kind();
        if (kind == BundleKind::Tangent || kind == BundleKind::Cotangent) {
            if (fiber == LieFiber::Adjoint)
                op_ = transport - transport->pairing_adjoint();
            else
                op_ = transport + std::make_shared<const FiberVectorFieldJacobian>(alpha, domain_, gradient_order);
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
            cc.emplace_back(da_.get(), (*d_)(*ea));
        }
        return cc;
    }
    void refresh() const
    {
        if (!d_) return;
        const PetscObjectState s = alpha_->state();
        if (s == seen_) return;
        d_->apply(*alpha_, *da_);
        seen_ = s;
    }

    const Form* alpha_;
    SpacePtr domain_, range_;
    OpPtr op_;
    std::optional<DerivativeNode> d_;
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
    if (options_.reference.form && k < n) {
        // d alpha_ref, the reference of the i_X d alpha term; check() refreshes it. On cut cells with the traces of the
        // reference on the outflow walls of the velocity, as d alpha has those of alpha.
        const OpPtr d = derivative(space_);
        dref_ = std::make_shared<Form>(d->range()->zeros());
        if (cut) {
            const auto ik = InteriorProduct::create(U.space_ptr(), d->range(), scheme_);
            const auto D = std::make_shared<const DualDerivative>(U, ik->kernel(), d);
            dref_from_ = [D](const Form& ref, Form& dref) { D->apply(ref, dref); };
        } else {
            dref_from_ = [D = DerivativeNode(d)](const Form& ref, Form& dref) { D.apply(ref, dref); };
        }
        refresh_reference();
    }
    // approximate_jacobian() is the Picard linearization also where the
    // interior products have an exact derivative: their nodes carry the
    // approximate rule (Linearization::Exact ignores it).
    bool picard = !scheme_->is_linear_in_form();
    auto rule = [&picard](const Expr& e) { return picard ? e.linearized(Linearization::Approximate) : e; };
    Expr L;
    Expr adjoint;
    if (limits_cut_cells()) prepare_cut_cells();
    if (k >= 1) {
        const auto ik = InteriorProduct::create(U.space_ptr(), space_, scheme_,
                                                cut && !options_.reference.form ? MixingRatio{} : options_.mixing_ratio,
                                                options_.reference);
        // (The bounds of a mixing ratio limit an upwind scheme's product correction.)
        picard = picard || (options_.mixing_ratio.active() && (!options_.reference.form || options_.mixing_ratio.volume_form) &&
                            !ik->linear_in_form());
        const OpPtr d = derivative(ik->range());
        if (limits_cut_cells())
            L = limited_divergence(x, alpha, picard);
        else if (cut)
            L = rule((*std::make_shared<const DualFluxDivergence>(U, space_, ik, d))(alpha));
        else if (options_.flux_limiter)
            L = (*d)(limited_flux(x, alpha, rule((*ik)(x, alpha))));
        else
            L = (*d)(rule((*ik)(x, alpha)));
        if (options_.fiber == LieFiber::Adjoint) adjoint = adjoint_fiber(x, alpha, space_, *ik, d, picard);
    }
    if (k < n) {
        const OpPtr d = derivative(space_);
        ReferenceState dref_state{dref_.get(), options_.reference.face};
        dref_state.face_order = options_.reference.face_order;
        const auto ik1 = InteriorProduct::create_for_derivative(U.space_ptr(), d->range(), scheme_, dref_state);
        const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
        const bool bounded_values = k == 0 && e && (e->options().bound == FaceBound::Monotone ||
                                                    e->options().bound == FaceBound::SmoothExtrema);
        const auto rate = [&](const Expr& a) -> Expr {
            if (cut && bounded_values) {
                const Expr da = (*std::make_shared<const DualDerivative>(U, ik1->kernel(), d))(a);
                // The sum keeps the exterior values of da: i_X reads the cut cells next to inflow walls by them.
                return rule((*ik1)(x, detail::combination_with_data(
                                       {1, 1}, {da, limited_outflow_traces(x, a, da, e->options().velocity_order)})));
            }
            if (cut)
                return rule((*std::make_shared<const BoundedInteriorDerivative>(
                    U, ik1, std::make_shared<const DualDerivative>(U, ik1->kernel(), d)))(a));
            if (has_wall_cells(*space_) && !ik1->statements())
                return rule((*std::make_shared<const BoundedInteriorDerivative>(
                    U, ik1, std::make_shared<const WallDerivative>(d)))(a));
            return rule((*ik1)(x, DerivativeNode(d)(a)));
        };
        const Expr t = options_.rate_limiter ? limited_rate(x, alpha, rate) : rate(alpha);
        L = L ? L + t : t;
        needs_derivative_ = true;
    }
    if (adjoint)
        L = L + adjoint;
    else if (const OpPtr fiber = fiber_term(U, space_, "LieDerivative", options_.gradient_order))
        L = L + (*fiber)(alpha);
    G_ = ComposedOperator::create(L, {alpha}, name());
}

Expr LieDerivative::limited_rate(const Expr& x, const Expr& alpha, const std::function<Expr(const Expr&)>& rate) const
{
    RateSurroundings around;
    Expr values = alpha;
    if (options_.reference.form) {
        around.reference = Expr::parameter(*options_.reference.form, "reference");
        around.reference_rate = rate(around.reference);
        values = detail::combination_with_data({1, -1}, {alpha, around.reference}); // the deviation, and what enters of it
    }
    if (has_open_axis(*space_)) {
        const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
        std::tie(around.least_entering, around.most_entering) = entering_range(x, values, e ? e->options().velocity_order : 2);
    }
    return (*options_.rate_limiter)(alpha, rate(alpha), component(Expr::parameter(*options_.time_step, "dt"), 0), around);
}

Expr LieDerivative::limited_flux(const Expr& x, const Expr& alpha, const Expr& high) const
{
    ExtrusionOptions upwind;
    upwind.reconstruction = Reconstruction::Upwind;
    upwind.geometric_carrier = true; // physical densities, whose step keeps their range on mapped grids too
    const auto low = InteriorProduct::create(x.space(), space_, ExtrusionScheme::create(upwind));
    const ScalarExpr dt = component(Expr::parameter(*options_.time_step, "dt"), 0);
    const FluxCarrier carrier = options_.moving_volume ? FluxCarrier{x, {}} : FluxCarrier{};
    if (!options_.reference.form) return (*options_.flux_limiter)(alpha, (*low)(x, alpha), high, dt, carrier);
    // The flux of the reference state itself, which the high-order flux of the reference is to the last digit, plus the
    // upwind flux of the deviation.
    const Expr ref = Expr::parameter(*options_.reference.form, "reference");
    const Expr balanced = (*InteriorProduct::create(x.space(), space_, scheme_, options_.reference))(x, ref);
    const Expr deviation = detail::combination_with_data({1, -1}, {alpha, ref});
    return (*options_.flux_limiter)(alpha, (*low)(x, deviation) + balanced, high, dt, carrier, FluxReference{ref, balanced});
}

namespace {

// Whether the bounds of a mixing ratio act: a ratio reference without finite bounds has no limiter.
bool limits_ratio(const LieOptions& o)
{
    const MixingRatio& m = o.mixing_ratio;
    return m.active() && (!o.reference.carrier || std::isfinite(double(m.lower)) || std::isfinite(double(m.upper)));
}

} // namespace

bool LieDerivative::limits_cut_cells() const
{
    if (!has_cut_cells(*space_)) return false;
    const FormType& t = space_->type();
    const bool density = t.degree == space_->manifold().dimension() && t.orientation == Orientation::Twisted &&
                         t.bundle.kind() == BundleKind::Scalar;
    return limits_ratio(options_) || options_.flux_limiter ||
           (density && detail::positive_with_reference(*scheme_, options_.reference));
}

void LieDerivative::prepare_cut_cells()
{
    // The ratios of the cut cells are their contents over their volumes.
    inverse_volume_ = std::make_shared<Form>(valuewise::divide(1, *detail::cell_volumes(space_)));
    walls_ = detail::wall_fluxes(space_, *scheme_);
}

Expr LieDerivative::limited_divergence(const Expr& x, const Expr& alpha, bool picard) const
{
    const MixingRatio& mr = options_.mixing_ratio;
    LimitedFluxes F;
    if (mr.active()) {
        F = detail::ratio_limited_fluxes(x, alpha, mr.carrier ? Expr::parameter(*mr.carrier, "carrier") : Expr(), mr,
                                         scheme_, walls_, picard, options_.reference);
    } else if (!options_.flux_limiter) {
        F = detail::positive_fluxes(x, alpha, scheme_, walls_, picard, options_.reference);
    } else {
        // The bounds are those of the physical densities, on mapped grids too.
        const auto ik = InteriorProduct::create(
            x.space(), space_, detail::with_physical_densities(scheme_, space_->manifold().geometry()), options_.reference);
        Expr high = (*ik)(x, alpha);
        if (picard) high = high.linearized(Linearization::Approximate);
        // The upwind flux of the ratios to the volumes, cut or not.
        const auto upwind = [&](const Expr& a) {
            const Expr ratio = valuewise::multiply(a, Expr::parameter(inverse_volume_, "1/volume"));
            return valuewise::multiply(x, (*FaceValue::create(space_))({ratio, x}));
        };
        const ScalarExpr dt = component(Expr::parameter(*options_.time_step, "dt"), 0);
        const FluxCarrier carrier = options_.moving_volume ? FluxCarrier{x, {}} : FluxCarrier{};
        const WallFluxes walls = walls_ ? walls_->fluxes(x, alpha, high) : WallFluxes{};
        if (options_.reference.form) {
            // As in limited_flux(), with the reference's own fluxes through the walls.
            const Expr ref = Expr::parameter(*options_.reference.form, "reference");
            FluxReference balanced{ref, (*ik)(x, ref)};
            if (walls_) balanced = walls_->reference(x, alpha, balanced, walls);
            F = (*options_.flux_limiter)(alpha, upwind(alpha - ref) + balanced.flux, high, dt, carrier, walls, balanced);
        } else {
            F = (*options_.flux_limiter)(alpha, upwind(alpha), high, dt, carrier, walls);
        }
    }
    const Expr L = (*derivative(x.space()))(F.flux);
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
        if (!ref->space().same_type_as(*space) || &ref->space().manifold() != &space->manifold())
            throw TypeError("LieDerivative: the reference state must be in the space of the form, " +
                            to_string(space->type()));
        if (ref->has_boundary_values())
            throw TypeError("LieDerivative: a reference state with natural boundary data is not supported");
        if (options.mixing_ratio.volume_form && options.reference.carrier)
            throw TypeError("LieDerivative: the volume form as the carrier of a mixing ratio (MixingRatio::volume()) "
                            "bounds the density itself: it takes an offset reference (no ReferenceState::carrier)");
        if (options.mixing_ratio.carrier && !options.reference.carrier)
            throw TypeError("LieDerivative: a mixing ratio with an offset reference is not supported; set "
                            "ReferenceState::carrier for a ratio reference");
        if (options.reference.carrier && !options.mixing_ratio.carrier)
            throw TypeError("LieDerivative: a ratio reference (ReferenceState::carrier) needs LieOptions::mixing_ratio");
        if (options.reference.face == ReferenceFace::Supplied && space->type().degree != n)
            throw TypeError("LieDerivative: supplied reference face values are for n-forms only, not " +
                            to_string(space->type()));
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
    if (options.time_step && !options.flux_limiter && !options.rate_limiter)
        throw TypeError("LieDerivative: a time step (LieOptions::time_step) is for LieOptions::flux_limiter and "
                        "LieOptions::rate_limiter only");
    if (const LimitedRate* limiter = options.rate_limiter.get()) {
        if (&limiter->functions()->manifold() != &space->manifold() || !limiter->functions()->same_type_as(*space))
            throw TypeError("LieDerivative: a rate limiter acts on the scalar 0-forms it was created for, not " +
                            to_string(space->type()));
        if (!options.time_step || !options.time_step->space().same_type_as(*limiter->steps()))
            throw TypeError("LieDerivative: a rate limiter needs LieOptions::time_step, a number of LimitedRate::steps()");
    }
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
    }
    if (const MixingRatio& mr = options.mixing_ratio; limits_ratio(options) && has_cut_cells(*space)) {
        // The checks of InteriorProduct for its flux inside, which limited_divergence() forms with those through the walls.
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
    // On cut cells the traces at outflow walls follow the velocity too.
    const PetscObjectState s = ref.state() + (has_cut_cells(*space_) ? velocity().state() : 0);
    if (s == dref_seen_) return;
    dref_from_(ref, *dref_);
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
        throw TypeError(name() + ": the bounds of cells cut by walls with exterior values need a stencil width of 3 and "
                                 "three cells along each axis with walls");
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

bool LieDerivative::has_piecewise_jacobian() const noexcept
{
    const DerivativeQuality q = differentiability(1);
    return q == DerivativeQuality::Exact || q == DerivativeQuality::Piecewise;
}

OpPtr LieDerivative::piecewise_jacobian(const Form& alpha) const
{
    check(alpha);
    if (has_exact_jacobian()) return G_->jacobian(alpha, Linearization::Exact);
    if (!has_piecewise_jacobian())
        throw TypeError(name() + "::piecewise_jacobian: no derivative of the active branch (an interior product "
                                 "has none: block stencils next to walls)");
    return G_->jacobian(alpha, Linearization::Piecewise);
}

DerivativeQuality LieDerivative::differentiability(int order) const noexcept
{
    if (order <= 0) return DerivativeQuality::Exact;
    try {
        return G_->derivative_quality(order);
    } catch (...) {
        return DerivativeQuality::None;
    }
}

bool LieDerivative::has_exact_jacobian() const noexcept
{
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
        rule == SwitchDerivative::Held && (options_.flux_limiter || options_.rate_limiter) && e && e->options().upwind_switch != UpwindSwitch::Sign)
        throw TypeError("LieDerivative::vector_field_jacobian: SwitchDerivative::Held does not combine a smooth upwind "
                        "switch with a limiter inside a time step");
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
        const auto ik = InteriorProduct::create(X_->space_ptr(), space_, scheme_, options_.reference);
        const Expr L = (*derivative(ik->range()))(limited_flux(x, a, (*ik)(x, a)));
        return ComposedOperator::create(L, {x}, name() + " in X")->jacobian(*X_, Linearization::Approximate);
    }
    if (options_.rate_limiter) {
        const Expr x = Expr::argument(X_->space_ptr(), "X");
        const OpPtr d = derivative(space_);
        ReferenceState dref_state{dref_.get(), options_.reference.face};
        dref_state.face_order = options_.reference.face_order;
        const auto ik = InteriorProduct::create_for_derivative(X_->space_ptr(), d->range(), scheme_, dref_state);
        const Expr L = limited_rate(x, Expr::parameter(alpha, "alpha"),
                                    [&](const Expr& a) { return (*ik)(x, DerivativeNode(d)(a)); });
        return ComposedOperator::create(L, {x}, name() + " in X")->jacobian(*X_, Linearization::Approximate);
    }
    return std::make_shared<const LieVectorFieldJacobian>(*X_, alpha, scheme_, options_.fiber, options_.gradient_order,
                                                          options_.mixing_ratio,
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
    if (options_.flux_limiter || options_.rate_limiter) s += ", limited in dt";
    if (options_.reference.form) s += options_.reference.carrier ? ", ratio reference" : ", reference";
    return s + ")";
}

} // namespace declib
