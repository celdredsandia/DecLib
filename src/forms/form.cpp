// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "declib/forms/form.hpp"


#include <petsc/private/petscimpl.h> // PetscObjectStateGet

#include <atomic>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "detail/petsc.hpp"
#include "forms/view_group.hpp"
#include "stag/boundary.hpp"

namespace declib {

namespace {

bool stag_domain_space(const FormSpace& V)
{
    if (V.is_boundary()) return false;
    PetscBool stag = PETSC_FALSE;
    DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(V.dm()), DMSTAG, &stag));
    return stag == PETSC_TRUE;
}

// Revisions of boundary data only increase, so Form::state() never repeats.
std::atomic<PetscObjectState> next_revision{1};
} // namespace

Form::Form(SpacePtr space) : space_(std::move(space))
{
    if (!space_) throw Error("Form: null space");
    DECLIB_PETSC(DMCreateGlobalVector(space_->dm(), &global_));
    DECLIB_PETSC(VecSet(global_, 0));
}

Form::Form(SpacePtr space, Vec vec, bool owned) : space_(std::move(space)), global_(vec), owns_global_(owned) {}

Form::Form(SpacePtr space, Vec vec, std::shared_ptr<detail::ViewGroup> group)
    : space_(std::move(space)), global_(vec), owns_global_(true), group_(std::move(group))
{
}

// ---------------------------------------------------------------- view groups

detail::ViewGroup::~ViewGroup()
{
    for (Vec& c : children) VecDestroy(&c);
    VecDestroy(&parent);
}

void detail::ViewGroup::record() noexcept
{
    PetscObjectStateGet(reinterpret_cast<PetscObject>(parent), &seen_parent);
    seen_children.resize(children.size());
    for (std::size_t i = 0; i < children.size(); ++i)
        PetscObjectStateGet(reinterpret_cast<PetscObject>(children[i]), &seen_children[i]);
}

void detail::ViewGroup::sync() noexcept
{
    PetscObjectState p;
    PetscObjectStateGet(reinterpret_cast<PetscObject>(parent), &p);
    bool child_changed = false;
    for (std::size_t i = 0; i < children.size(); ++i) {
        PetscObjectState c;
        PetscObjectStateGet(reinterpret_cast<PetscObject>(children[i]), &c);
        if (c != seen_children[i]) child_changed = true;
    }
    if (p != seen_parent)
        for (Vec c : children) PetscObjectStateIncrease(reinterpret_cast<PetscObject>(c));
    if (child_changed) PetscObjectStateIncrease(reinterpret_cast<PetscObject>(parent));
    record();
}

void Form::sync() const noexcept
{
    if (group_) group_->sync();
}

Form Form::view_of(SpacePtr space, Vec vec)
{
    if (!space || !vec) throw Error("Form::view_of: null space or vector");
    PetscInt n, nl;
    DECLIB_PETSC(VecGetSize(vec, &n));
    DECLIB_PETSC(VecGetLocalSize(vec, &nl));
    if (n != space->global_size() || static_cast<std::size_t>(nl) != space->local_size())
        throw TypeError("Form::view_of: vector layout does not match the space");
    return Form(std::move(space), vec, false);
}

Form::Form(Form&& other) noexcept
    : space_(std::move(other.space_)), global_(other.global_), owns_global_(other.owns_global_),
      local_(other.local_), local_state_(other.local_state_), boundary_revision_(other.boundary_revision_),
      has_boundary_(other.has_boundary_), explicit_corners_(other.explicit_corners_), exterior_(other.exterior_),
      group_(std::move(other.group_))
{
    other.global_ = nullptr;
    other.local_ = nullptr;
    other.exterior_ = nullptr;
    other.local_state_ = -1;
}

Form& Form::operator=(Form&& other)
{
    if (this == &other) return *this;
    if (group_) {
        // A component of a MultiForm stays a view: copy into it.
        if (!other.space().same_type_as(*space_))
            throw TypeError("Form: cannot assign a " + to_string(other.type()) + " to a component that is a " +
                            to_string(type()));
        DECLIB_PETSC(VecCopy(other.global_vec(), global_vec()));
        copy_boundary_values_from(other);
        if (other.exterior_)
            set_exterior_values(other);
        else
            clear_exterior_values();
        return *this;
    }
    VecDestroy(&local_);
    VecDestroy(&exterior_);
    if (owns_global_) VecDestroy(&global_);
    space_ = std::move(other.space_);
    global_ = other.global_;
    owns_global_ = other.owns_global_;
    local_ = other.local_;
    local_state_ = other.local_state_;
    boundary_revision_ = other.boundary_revision_;
    has_boundary_ = other.has_boundary_;
    explicit_corners_ = other.explicit_corners_;
    exterior_ = other.exterior_;
    group_ = std::move(other.group_);
    other.global_ = nullptr;
    other.local_ = nullptr;
    other.exterior_ = nullptr;
    other.local_state_ = -1;
    return *this;
}

Form::~Form()
{
    VecDestroy(&local_);
    VecDestroy(&exterior_);
    if (owns_global_) VecDestroy(&global_);
}

const FormSpace& Form::space() const noexcept { return *space_; }

const SpacePtr& Form::space_ptr() const noexcept { return space_; }

const FormType& Form::type() const noexcept { return space_->type(); }

Vec Form::global_vec() noexcept
{
    sync();
    return global_;
}

Vec Form::global_vec() const noexcept
{
    sync();
    return global_;
}

Vec Form::local_vec() const
{
    if (!local_) {
        DECLIB_PETSC(DMCreateLocalVector(space_->dm(), &local_));
        // Points outside the domain and DMStag's dummy points are never
        // written by a scatter, so they stay zero.
        DECLIB_PETSC(VecSet(local_, 0));
    }
    PetscObjectState state;
    DECLIB_PETSC(PetscObjectStateGet(reinterpret_cast<PetscObject>(global_vec()), &state));
    if (state != local_state_) {
        DECLIB_PETSC(DMGlobalToLocal(space_->dm(), global_, INSERT_VALUES, local_));
        local_state_ = state;
    }
    return local_;
}

void Form::update_ghosts() const
{
    local_state_ = -1;
    (void)local_vec();
}

Kokkos::View<const Scalar*, MemSpace> Form::local_values() const
{
    Vec l = local_vec();
    Kokkos::View<const Scalar*, MemSpace> v;
    DECLIB_PETSC(VecGetKokkosView(l, &v));
    DECLIB_PETSC(VecRestoreKokkosView(l, &v));
    return v;
}

Kokkos::View<Scalar*, MemSpace> Form::local_values_mut()
{
    Vec l = local_vec();
    Kokkos::View<Scalar*, MemSpace> v;
    // Restoring right away marks the device copy as the current one; the
    // view aliases it until commit_local() scatters it back.
    DECLIB_PETSC(VecGetKokkosView(l, &v));
    DECLIB_PETSC(VecRestoreKokkosView(l, &v));
    return v;
}

void Form::commit_local()
{
    if (!local_) return;
    DECLIB_PETSC(DMLocalToGlobal(space_->dm(), local_, INSERT_VALUES, global_vec()));
    local_state_ = -1;
}

void Form::set_boundary_values(const BoundaryRegion& region, const FormFunction& omega, Quadrature quad)
{
    set_boundary_values(region, omega, FieldKind::Components, quad);
}

void Form::set_boundary_values(const BoundaryRegion& region, const FormFunction& omega, FieldKind kind,
                               Quadrature quad)
{
    if (space_->is_global()) throw TypeError("Form::set_boundary_values: a form of a global space has no boundary");
    if (space_->cells().complex != Complex::Dual)
        throw TypeError("Form::set_boundary_values: forms hosted on the primal complex take essential "
                        "conditions (FormSpace::with_essential), not natural boundary data");
    (void)local_vec();
    const FormFunction components = components_of(omega, kind, space_->type(), space_->manifold().dimension());
    space_->manifold().geometry().de_rham_boundary(components, region, *this, quad);
    mark_boundary_values_set();
}

void Form::mark_boundary_values_set(bool corners_written)
{
    explicit_corners_ = corners_written;
    // Operators read boundary data next to their own cells, also across
    // periodic seams and rank boundaries: give the ghost copies the values.
    DM dm = space_->dm();
    PetscBool stag = PETSC_FALSE;
    DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(dm), DMSTAG, &stag));
    if (stag && !space_->is_boundary()) {
        stag::detail::exchange_boundary_ghosts(dm, local_vec());
        const int k = space_->type().degree;
        const int n = space_->manifold().dimension();
        if (space_->cells().complex == Complex::Dual && k <= n - 2 && !corners_written)
            stag::detail::fill_corner_ghosts(
                dm, local_vec(), k, space_->manifold().geometry().measure(CellSet{Complex::Dual, k + 1}).local_vec());
    }
    boundary_revision_ = next_revision++;
    has_boundary_ = true;
}

void Form::mark_covector_data(bool fold)
{
    if (fold && stag_domain_space(*space_)) stag::detail::fold_outside(space_->dm(), local_vec());
    boundary_revision_ = next_revision++;
    has_boundary_ = true;
    explicit_corners_ = true;
}

void Form::clear_boundary_values()
{
    if (!has_boundary_) return;
    Vec l = local_vec();
    // Keep the owned and ghost values, zero everything else.
    Vec g;
    DECLIB_PETSC(DMGetLocalVector(space_->dm(), &g));
    DECLIB_PETSC(VecSet(g, 0));
    DECLIB_PETSC(DMGlobalToLocal(space_->dm(), global_vec(), INSERT_VALUES, g));
    DECLIB_PETSC(VecCopy(g, l));
    DECLIB_PETSC(DMRestoreLocalVector(space_->dm(), &g));
    boundary_revision_ = next_revision++;
    has_boundary_ = false;
    explicit_corners_ = false;
}

void Form::copy_boundary_values_from(const Form& other)
{
    if (!other.space().same_type_as(*space_))
        throw TypeError("Form::copy_boundary_values_from: a " + to_string(other.type()) + " cannot give boundary data to a " +
                        to_string(type()));
    if (&other == this) return;
    if (!other.has_boundary_) {
        clear_boundary_values();
        return;
    }
    Vec l = local_vec();
    DECLIB_PETSC(VecCopy(other.local_vec(), l));
    // Owned and ghost values come back from this form's global vector; only
    // the boundary cells, which no scatter writes, keep other's values.
    DECLIB_PETSC(DMGlobalToLocal(space_->dm(), global_vec(), INSERT_VALUES, l));
    mark_boundary_values_set(other.explicit_corners_);
}

Form Form::boundary_lift() const
{
    Form f(space_);
    if (!has_boundary_) return f;
    Vec src = local_vec();
    Vec dst = f.local_vec();
    DECLIB_PETSC(VecCopy(src, dst));
    // Zero the values a scatter writes, leaving only the boundary data.
    Vec z;
    DECLIB_PETSC(DMGetGlobalVector(space_->dm(), &z));
    DECLIB_PETSC(VecSet(z, 0));
    DECLIB_PETSC(DMGlobalToLocal(space_->dm(), z, INSERT_VALUES, dst));
    DECLIB_PETSC(DMRestoreGlobalVector(space_->dm(), &z));
    f.boundary_revision_ = next_revision++;
    f.has_boundary_ = true;
    f.explicit_corners_ = explicit_corners_;
    return f;
}

void Form::set_exterior_values(const FormFunction& omega, Quadrature quad)
{
    set_exterior_values(omega, FieldKind::Components, quad);
}

void Form::set_exterior_values(const FormFunction& omega, FieldKind kind, Quadrature quad)
{
    if (space_->is_global()) throw TypeError("Form::set_exterior_values: a form of a global space has no boundary");
    const FormFunction components = components_of(omega, kind, space_->type(), space_->manifold().dimension());
    space_->manifold().geometry().de_rham_exterior(components, *this, exterior_vec_mut(), quad);
}

void Form::set_exterior_values(const Form& other)
{
    if (&other == this) return;
    if (!other.space().same_type_as(*space_) || &other.space().manifold() != &space_->manifold())
        throw TypeError("Form::set_exterior_values: the form is in another space");
    if (!other.exterior_) {
        clear_exterior_values();
        return;
    }
    DECLIB_PETSC(VecCopy(other.exterior_, exterior_vec_mut()));
}

Vec Form::cleared_local()
{
    if (!local_) DECLIB_PETSC(DMCreateLocalVector(space_->dm(), &local_));
    DECLIB_PETSC(VecSet(local_, 0));
    local_state_ = -1;
    if (has_boundary_) boundary_revision_ = next_revision++;
    has_boundary_ = false;
    explicit_corners_ = false;
    clear_exterior_values();
    return local_;
}

void Form::clear_data()
{
    clear_boundary_values();
    clear_exterior_values();
}

Form& Form::scale_data(Scalar a)
{
    if (!has_data() || !stag_domain_space(*space_)) return *this;
    if (has_boundary_) {
        stag::detail::outside_scale(space_->dm(), local_vec(), a);
        explicit_corners_ = true;
    }
    if (exterior_) stag::detail::outside_scale(space_->dm(), exterior_vec_mut(), a, true);
    boundary_revision_ = next_revision++;
    return *this;
}

Form& Form::add_data(Scalar a, const Form& x)
{
    if (!x.space().same_type_as(*space_)) throw TypeError("Form::add_data: forms of different types");
    if (&x == this) return scale_data(1 + a);
    if (!x.has_data()) return *this;
    if (!stag_domain_space(*space_)) throw TypeError("Form::add_data: the form has no cells outside the domain");
    DM dm = space_->dm();
    if (x.has_boundary_) {
        stag::detail::outside_axpy(dm, local_vec(), a, x.local_vec());
        has_boundary_ = true;
        explicit_corners_ = true;
        boundary_revision_ = next_revision++;
    }
    if (x.exterior_) stag::detail::outside_axpy(dm, exterior_vec_mut(), a, x.exterior_, true);
    return *this;
}

Scalar Form::data_dot(const Form& w) const
{
    if (!w.space().same_type_as(*space_)) throw TypeError("Form::data_dot: forms of different types");
    if (!stag_domain_space(*space_)) return 0;
    DM dm = space_->dm();
    Scalar s = 0;
    if (has_boundary_ && w.has_boundary_) s += stag::detail::outside_dot(dm, local_vec(), w.local_vec());
    if (exterior_ && w.exterior_) s += stag::detail::outside_dot(dm, exterior_, w.exterior_, true);
    return s;
}

void Form::clear_exterior_values()
{
    if (!exterior_) return;
    VecDestroy(&exterior_);
    boundary_revision_ = next_revision++;
}

Vec Form::exterior_vec_mut()
{
    if (!exterior_) {
        DECLIB_PETSC(DMCreateLocalVector(space_->dm(), &exterior_));
        DECLIB_PETSC(VecSet(exterior_, 0));
    }
    boundary_revision_ = next_revision++;
    return exterior_;
}

PetscObjectState Form::state() const
{
    PetscObjectState s;
    DECLIB_PETSC(PetscObjectStateGet(reinterpret_cast<PetscObject>(global_vec()), &s));
    return s + boundary_revision_;
}

Form& Form::axpy(Scalar a, const Form& x)
{
    if (!x.space().same_type_as(*space_)) throw TypeError("Form::axpy: forms of different types");
    DECLIB_PETSC(VecAXPY(global_vec(), a, x.global_vec()));
    return *this;
}

Form& Form::scale(Scalar a)
{
    DECLIB_PETSC(VecScale(global_vec(), a));
    return *this;
}

Form& Form::fill(Scalar a)
{
    DECLIB_PETSC(VecSet(global_vec(), a));
    return *this;
}

Form Form::copy() const
{
    Form f(space_);
    DECLIB_PETSC(VecCopy(global_vec(), f.global_));
    if (has_boundary_) {
        DECLIB_PETSC(VecCopy(local_vec(), f.local_vec()));
        f.boundary_revision_ = next_revision++;
        f.has_boundary_ = true;
        f.explicit_corners_ = explicit_corners_;
    }
    if (exterior_) f.set_exterior_values(*this);
    return f;
}

Real Form::norm2() const
{
    Real r;
    DECLIB_PETSC(VecNorm(global_vec(), NORM_2, &r));
    return r;
}

Real Form::norm_max() const
{
    Real r;
    DECLIB_PETSC(VecNorm(global_vec(), NORM_INFINITY, &r));
    return r;
}

} // namespace declib

namespace declib {

void Geometry::de_rham_exterior(const FormFunction&, const Form&, Vec, Quadrature) const
{
    throw TypeError("this geometry cannot integrate outside the domain, so it takes no exterior values");
}

void Geometry::de_rham_boundary_corners(const FormFunction&, const BoundaryRegion&, Form&, Quadrature) const
{
    throw TypeError("this geometry has no corner cells of the extended dual complex");
}

} // namespace declib
