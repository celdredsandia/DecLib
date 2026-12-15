#include "declib/forms/form_space.hpp"

#include <vector>

#include "declib/core/error.hpp"
#include "declib/forms/form.hpp"
#include "declib/manifold/discrete_manifold.hpp"

namespace declib {

FormFunction components_of(const FormFunction& field, FieldKind kind, const FormType& type, int n)
{
    const int k = type.degree;
    switch (kind) {
    case FieldKind::Components:
        if (n == 2 && k == 1)
            throw TypeError("a degree-1 form in 2D is either a 1-form (FieldKind::OneForm: line integrals of a "
                            "vector field along the edge tangent) or an (n-1)-form (FieldKind::NMinusOneForm: "
                            "fluxes through the edge along its normal); say which");
        return field;
    case FieldKind::OneForm:
        if (k != 1) throw TypeError("FieldKind::OneForm needs a 1-form, got a " + to_string(type));
        return field;
    case FieldKind::NMinusOneForm: {
        if (k != n - 1)
            throw TypeError("FieldKind::NMinusOneForm needs an (n-1)-form, here a " + std::to_string(n - 1) +
                            "-form, got a " + to_string(type));
        const int r = type.bundle.rank();
        // i_F vol = sum_b (-1)^b F^b dx^{b^c}; in lexicographic order the
        // complement of axis b is basis element n-1-b.
        return [field, n, r](std::span<const Real> x, std::span<Scalar> out) {
            std::vector<Scalar> F(static_cast<std::size_t>(n * r), Scalar(0));
            field(x, std::span<Scalar>(F));
            for (int b = 0; b < n; ++b)
                for (int c = 0; c < r; ++c)
                    out[static_cast<std::size_t>((n - 1 - b) * r + c)] =
                        (b % 2 == 0 ? Scalar(1) : Scalar(-1)) * F[static_cast<std::size_t>(b * r + c)];
        };
    }
    }
    throw Error("components_of: unknown FieldKind");
}

namespace {

bool is_vector_zero_form(const FormType& t, int n)
{
    const BundleKind kind = t.bundle.kind();
    return t.degree == 0 && t.bundle.rank() == n && (kind == BundleKind::Tangent || kind == BundleKind::Trivial);
}

} // namespace

FormSpace::FormSpace(std::shared_ptr<const DiscreteManifold> manifold, FormType type)
    : manifold_(std::move(manifold)), type_(std::move(type))
{
    if (!manifold_) throw Error("FormSpace: null manifold");
}

FormSpace::~FormSpace() { VecDestroy(&measures_); }

const DiscreteManifold& FormSpace::manifold() const noexcept { return *manifold_; }

const std::shared_ptr<const DiscreteManifold>& FormSpace::manifold_ptr() const noexcept { return manifold_; }

const FormType& FormSpace::type() const noexcept { return type_; }

CellSet FormSpace::cells() const noexcept { return manifold_->mapping().cells(type_.degree, type_.orientation); }

bool FormSpace::same_type_as(const FormSpace& other) const noexcept
{
    return manifold_.get() == other.manifold_.get() && type_ == other.type_ && is_boundary() == other.is_boundary() &&
           is_global() == other.is_global();
}

Form FormSpace::zeros() const { return Form(shared_from_this()); }

Form FormSpace::from_function(const FormFunction& omega, Quadrature quad) const
{
    return from_function(omega, FieldKind::Components, quad);
}

Form FormSpace::from_function(const FormFunction& omega, FieldKind kind, Quadrature quad) const
{
    const FormFunction components = components_of(omega, kind, type_, manifold_->dimension());
    Form f(shared_from_this());
    de_rham(components, f, quad);
    return f;
}

void FormSpace::de_rham(const FormFunction& components, Form& out, Quadrature quad) const
{
    manifold_->geometry().de_rham(components, out, quad);
}

Form FormSpace::from_vector_field(const FormFunction& u, Quadrature quad) const
{
    const int n = manifold_->dimension();
    const int k = type_.degree;
    if (is_vector_zero_form(type_, n)) return from_function(u, FieldKind::Components, quad);
    if (k == 1 && k == n - 1)
        throw TypeError("from_vector_field: a degree-1 form in 2D can hold a vector field as a 1-form "
                        "(FieldKind::OneForm) or as an (n-1)-form (FieldKind::NMinusOneForm); say which");
    if (k == 1) return from_function(u, FieldKind::OneForm, quad);
    if (k == n - 1) return from_function(u, FieldKind::NMinusOneForm, quad);
    throw TypeError("from_vector_field: a vector field is a vector-valued 0-form, a 1-form or an (n-1)-form, got a " +
                    to_string(type_));
}

Form FormSpace::from_vector_field(const FormFunction& u, FieldKind kind, Quadrature quad) const
{
    if (kind == FieldKind::Components && !is_vector_zero_form(type_, manifold_->dimension()))
        throw TypeError("from_vector_field: FieldKind::Components holds a vector field only in a vector-valued "
                        "0-form, got a " +
                        to_string(type_));
    return from_function(u, kind, quad);
}

SpacePtr FormSpace::dual_space() const
{
    if (is_global()) return shared_from_this();
    const int n = manifold_->dimension();
    if (is_boundary()) return manifold_->boundary_space(dual_type(type_, n - 1));
    return manifold_->space(dual_type(type_, n));
}

SpacePtr FormSpace::boundary_space() const
{
    if (is_boundary()) throw TypeError("FormSpace::boundary_space: a boundary space has no boundary");
    if (is_global()) throw TypeError("FormSpace::boundary_space: a global space holds numbers and has no boundary");
    return manifold_->boundary_space(type_);
}

namespace {

// True when the two regions share boundary cells of a face: all() overlaps
// everything, faces overlap only themselves (neighbouring faces share edges,
// which is allowed). Label regions are compared by name.
bool overlaps(const BoundaryRegion& a, const BoundaryRegion& b)
{
    if (a.is_all() || b.is_all()) return true;
    if (a.axis() && b.axis()) return *a.axis() == *b.axis() && a.side() == b.side();
    return a.label_name() == b.label_name();
}

void check_kind(const std::optional<FormFunction>& f, FieldKind kind, const FormType& type, int n)
{
    if (f) (void)components_of(*f, kind, type, n);
}

} // namespace

SpacePtr FormSpace::with_essential(std::vector<EssentialCondition> conditions) const
{
    if (is_global()) throw TypeError("FormSpace::with_essential: a global space holds numbers and has no boundary");
    const int n = manifold_->dimension();
    if (!is_boundary() && cells().complex != Complex::Primal)
        throw TypeError("essential conditions need forms hosted on the primal complex; forms on the dual "
                        "complex take boundary data through the extended dual cells (FormSpace::with_natural)");
    for (const auto& c : conditions) {
        validate_region(c.region);
        for (const auto& nat : natural_)
            if (overlaps(c.region, nat.region))
                throw TypeError("FormSpace::with_essential: a region of an essential condition overlaps a region "
                                "of a natural condition");
        if (c.codifferential_value) {
            if (type_.degree < 1)
                throw TypeError("FormSpace::with_essential: a 0-form has no codifferential; "
                                "codifferential_value needs a k-form with k >= 1");
            check_kind(c.codifferential_value, c.codifferential_kind,
                       FormType{type_.degree - 1, type_.orientation, type_.bundle}, n);
        }
        if (c.value && c.boundary_value)
            throw TypeError("FormSpace::with_essential: give the prescribed values as a function or as a boundary "
                            "form, not both");
        if (c.value) (void)components_of(*c.value, c.kind, type_, manifold_->dimension());
        if (c.boundary_value && !c.boundary_value->space().same_type_as(*boundary_space()))
            throw TypeError("FormSpace::with_essential: the boundary values must be a form of boundary_space(), got a " +
                            to_string(c.boundary_value->type()) +
                            (c.boundary_value->space().is_boundary() ? " on the boundary" : " on the domain"));
    }
    auto all = essential_;
    all.insert(all.end(), conditions.begin(), conditions.end());
    return clone_with(std::move(all), natural_);
}

std::span<const EssentialCondition> FormSpace::essential_conditions() const noexcept { return essential_; }

SpacePtr FormSpace::with_natural(std::vector<NaturalCondition> conditions) const
{
    if (is_boundary()) throw TypeError("FormSpace::with_natural: boundary spaces take no boundary conditions");
    if (is_global()) throw TypeError("FormSpace::with_natural: a global space holds numbers and has no boundary");
    const int n = manifold_->dimension();
    const int k = type_.degree;
    const bool primal = cells().complex == Complex::Primal;
    const auto& o = type_.orientation;
    const auto& bundle = type_.bundle;
    for (const auto& c : conditions) {
        validate_region(c.region);
        for (const auto& e : essential_)
            if (overlaps(c.region, e.region))
                throw TypeError("FormSpace::with_natural: a region of a natural condition overlaps a region of an "
                                "essential condition");
        const auto misplaced = [&](const char* field, const char* why) {
            return TypeError(std::string("FormSpace::with_natural: ") + field + " " + why + " (space of " +
                             to_string(type_) + "s hosted on the " + (primal ? "primal" : "dual") + " complex)");
        };
        if (primal) {
            if (c.value)
                throw misplaced("value", "is data of forms hosted on the dual complex; prescribe tr u of a form "
                                         "hosted on the primal complex with an EssentialCondition");
            if (c.codifferential_value)
                throw misplaced("codifferential_value",
                                "is data of forms hosted on the dual complex; prescribe tr delta u of a form "
                                "hosted on the primal complex with EssentialCondition::codifferential_value");
            if (c.star_value && k < 1) throw misplaced("star_value", "needs k >= 1 (a 0-form has no codifferential)");
            if (c.star_derivative_value && k >= n) throw misplaced("star_derivative_value", "needs k < n (du = 0)");
            check_kind(c.star_value, c.star_kind, FormType{n - k, opposite(o), bundle}, n);
            check_kind(c.star_derivative_value, c.star_derivative_kind, FormType{n - k - 1, opposite(o), bundle}, n);
        } else {
            if (c.star_value || c.star_derivative_value)
                throw misplaced(c.star_value ? "star_value" : "star_derivative_value",
                                "would be an essential condition on the star of a form hosted on the dual complex, "
                                "which is not implemented yet; solve for v = *u instead");
            if (c.value && k >= n) throw misplaced("value", "needs k < n (an n-form has no boundary values)");
            if (c.codifferential_value && k < 1)
                throw misplaced("codifferential_value", "needs k >= 1 (a 0-form has no codifferential)");
            check_kind(c.value, c.kind, type_, n);
            check_kind(c.codifferential_value, c.codifferential_kind, FormType{k - 1, o, bundle}, n);
        }
    }
    auto all = natural_;
    all.insert(all.end(), conditions.begin(), conditions.end());
    return clone_with(essential_, std::move(all));
}

std::span<const NaturalCondition> FormSpace::natural_conditions() const noexcept { return natural_; }

} // namespace declib

namespace declib {

EssentialCondition EssentialCondition::from_boundary_form(BoundaryRegion region, const Form& g)
{
    if (!g.space().is_boundary())
        throw TypeError("EssentialCondition::from_boundary_form: expected a form on the boundary, got a " +
                        to_string(g.type()) + " on the domain");
    EssentialCondition c;
    c.region = std::move(region);
    c.boundary_value = std::make_shared<const Form>(g.copy());
    return c;
}

} // namespace declib
