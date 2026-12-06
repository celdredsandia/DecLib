// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "declib/forms/multi_form.hpp"

#include <algorithm>
#include <set>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "detail/petsc.hpp"
#include "forms/view_group.hpp"

namespace declib {

// ---------------------------------------------------------------- MultiFormSpace

MultiSpacePtr::MultiSpacePtr(const SpacePtr& space)
{
    if (space) *this = MultiFormSpace::create({space});
}

MultiSpacePtr MultiFormSpace::create(std::vector<SpacePtr> components, std::vector<std::string> names)
{
    return MultiSpacePtr(new MultiFormSpace(std::move(components), std::move(names)));
}

MultiFormSpace::MultiFormSpace(std::vector<SpacePtr> components, std::vector<std::string> names)
    : components_(std::move(components)), names_(std::move(names))
{
    if (components_.empty()) throw TypeError("MultiFormSpace: needs at least one component");
    for (const auto& c : components_)
        if (!c) throw Error("MultiFormSpace: null component");
    for (const auto& c : components_)
        if (&c->manifold() != &components_.front()->manifold())
            throw TypeError("MultiFormSpace: the components must live on the same manifold");
    if (names_.empty())
        for (std::size_t i = 0; i < components_.size(); ++i) names_.push_back(std::to_string(i));
    if (names_.size() != components_.size())
        throw TypeError("MultiFormSpace: " + std::to_string(names_.size()) + " names for " +
                        std::to_string(components_.size()) + " components");
    if (std::set<std::string>(names_.begin(), names_.end()).size() != names_.size())
        throw TypeError("MultiFormSpace: component names must be unique");

    const std::size_t m = components_.size();
    MPI_Comm c = comm();
    int size, rank;
    MPI_Comm_size(c, &size);
    MPI_Comm_rank(c, &rank);
    std::vector<PetscInt> mine(m);
    for (std::size_t i = 0; i < m; ++i) mine[i] = static_cast<PetscInt>(components_[i]->local_size());
    std::vector<PetscInt> all(m * static_cast<std::size_t>(size));
    MPI_Allgather(mine.data(), static_cast<int>(m), MPIU_INT, all.data(), static_cast<int>(m), MPIU_INT, c);
    auto n = [&](std::size_t i, int r) { return all[static_cast<std::size_t>(r) * m + i]; };

    ranges_.assign(m, std::vector<PetscInt>(static_cast<std::size_t>(size) + 1, 0));
    for (std::size_t i = 0; i < m; ++i)
        for (int r = 0; r < size; ++r) ranges_[i][static_cast<std::size_t>(r) + 1] = ranges_[i][static_cast<std::size_t>(r)] + n(i, r);
    firsts_.assign(static_cast<std::size_t>(size) + 1, 0);
    rank_offsets_.assign(static_cast<std::size_t>(size), std::vector<PetscInt>(m + 1, 0));
    for (int r = 0; r < size; ++r) {
        auto& o = rank_offsets_[static_cast<std::size_t>(r)];
        for (std::size_t i = 0; i < m; ++i) o[i + 1] = o[i] + n(i, r);
        firsts_[static_cast<std::size_t>(r) + 1] = firsts_[static_cast<std::size_t>(r)] + o[m];
    }
    offsets_ = rank_offsets_[static_cast<std::size_t>(rank)];
    local_size_ = offsets_[m];
    first_ = firsts_[static_cast<std::size_t>(rank)];
    global_size_ = firsts_.back();
}

const SpacePtr& MultiFormSpace::component(std::size_t i) const
{
    if (i >= components_.size())
        throw Error("MultiFormSpace: no component " + std::to_string(i) + " (" + std::to_string(size()) + " components)");
    return components_[i];
}

const std::string& MultiFormSpace::name(std::size_t i) const
{
    (void)component(i);
    return names_[i];
}

std::size_t MultiFormSpace::index(const std::string& name) const
{
    auto it = std::find(names_.begin(), names_.end(), name);
    if (it == names_.end()) throw Error("MultiFormSpace: no component named '" + name + "'");
    return static_cast<std::size_t>(it - names_.begin());
}

const DiscreteManifold& MultiFormSpace::manifold() const noexcept { return components_.front()->manifold(); }

MPI_Comm MultiFormSpace::comm() const noexcept
{
    return PetscObjectComm(reinterpret_cast<PetscObject>(components_.front()->dm()));
}

MultiSpacePtr MultiFormSpace::dual_space() const
{
    std::vector<SpacePtr> d;
    for (const auto& c : components_) d.push_back(c->dual_space());
    return create(std::move(d), names_);
}

bool MultiFormSpace::same_type_as(const MultiFormSpace& other) const noexcept
{
    if (other.size() != size()) return false;
    for (std::size_t i = 0; i < size(); ++i)
        if (!components_[i]->same_type_as(*other.components_[i])) return false;
    return true;
}

PetscInt MultiFormSpace::local_offset(std::size_t i) const
{
    (void)component(i);
    return offsets_[i];
}

IS MultiFormSpace::global_is(std::size_t i) const
{
    (void)component(i);
    IS is;
    DECLIB_PETSC(ISCreateStride(comm(), offsets_[i + 1] - offsets_[i], first_ + offsets_[i], 1, &is));
    return is;
}

PetscInt MultiFormSpace::monolithic_index(std::size_t i, PetscInt g) const
{
    (void)component(i);
    const auto& R = ranges_[i];
    if (g < 0 || g >= R.back()) throw Error("MultiFormSpace: index out of range");
    const auto r = static_cast<std::size_t>(std::upper_bound(R.begin(), R.end(), g) - R.begin() - 1);
    return firsts_[r] + rank_offsets_[r][i] + (g - R[r]);
}

IS MultiFormSpace::essential_is() const
{
    int rank;
    MPI_Comm_rank(comm(), &rank);
    std::vector<PetscInt> idx;
    for (std::size_t i = 0; i < size(); ++i)
        for (const auto& cond : components_[i]->essential_conditions()) {
            IS is = components_[i]->boundary_indices(cond.region);
            PetscInt n;
            const PetscInt* p;
            DECLIB_PETSC(ISGetLocalSize(is, &n));
            DECLIB_PETSC(ISGetIndices(is, &p));
            const PetscInt shift = first_ + offsets_[i] - ranges_[i][static_cast<std::size_t>(rank)];
            for (PetscInt k = 0; k < n; ++k) idx.push_back(p[k] + shift);
            DECLIB_PETSC(ISRestoreIndices(is, &p));
            DECLIB_PETSC(ISDestroy(&is));
        }
    std::sort(idx.begin(), idx.end());
    idx.erase(std::unique(idx.begin(), idx.end()), idx.end());
    IS out;
    DECLIB_PETSC(ISCreateGeneral(comm(), static_cast<PetscInt>(idx.size()), idx.data(), PETSC_COPY_VALUES, &out));
    return out;
}

MultiForm MultiFormSpace::zeros() const { return MultiForm(shared_from_this()); }

// ---------------------------------------------------------------- MultiForm

namespace {

Vec new_monolithic(const MultiFormSpace& s)
{
    Vec v;
    DECLIB_PETSC(VecCreate(s.comm(), &v));
    DECLIB_PETSC(VecSetSizes(v, s.local_size(), s.global_size()));
    DECLIB_PETSC(VecSetType(v, VECKOKKOS));
    DECLIB_PETSC(VecSet(v, 0));
    return v;
}

} // namespace

MultiForm::MultiForm(MultiSpacePtr space) : MultiForm(space, nullptr) {}

MultiForm::MultiForm(MultiSpacePtr space, Vec vec) : space_(std::move(space))
{
    if (!space_) throw Error("MultiForm: null space");
    group_ = std::make_shared<detail::ViewGroup>();
    if (vec) {
        DECLIB_PETSC(PetscObjectReference(reinterpret_cast<PetscObject>(vec)));
        group_->parent = vec;
    } else {
        group_->parent = new_monolithic(*space_);
    }
    // The components wrap slices of the monolithic vector's (device) array.
    Kokkos::View<PetscScalar*, MemSpace> a;
    DECLIB_PETSC(VecGetKokkosView(group_->parent, &a));
    PetscScalar* base = a.data();
    DECLIB_PETSC(VecRestoreKokkosView(group_->parent, &a));
    for (std::size_t i = 0; i < space_->size(); ++i) {
        const SpacePtr& c = space_->component(i);
        Vec v;
        DECLIB_PETSC(VecCreateMPIKokkosWithArray(space_->comm(), 1, static_cast<PetscInt>(c->local_size()),
                                                 c->global_size(), base + space_->local_offset(i), &v));
        group_->children.push_back(v);
        DECLIB_PETSC(PetscObjectReference(reinterpret_cast<PetscObject>(v)));
        components_.push_back(std::unique_ptr<Form>(new Form(c, v, group_)));
    }
    group_->record();
}

MultiForm MultiForm::view_of(MultiSpacePtr space, Vec vec)
{
    if (!space || !vec) throw Error("MultiForm::view_of: null space or vector");
    PetscInt n, nl;
    DECLIB_PETSC(VecGetSize(vec, &n));
    DECLIB_PETSC(VecGetLocalSize(vec, &nl));
    if (n != space->global_size() || nl != space->local_size())
        throw TypeError("MultiForm::view_of: vector layout does not match the space");
    return MultiForm(std::move(space), vec);
}

MultiForm::MultiForm(MultiForm&&) noexcept = default;
MultiForm& MultiForm::operator=(MultiForm&&) noexcept = default;

MultiForm::~MultiForm()
{
    components_.clear(); // before the group drops the monolithic vector
}

Form& MultiForm::component(std::size_t i)
{
    (void)space_->component(i);
    return *components_[i];
}

const Form& MultiForm::component(std::size_t i) const
{
    (void)space_->component(i);
    return *components_[i];
}

Form& MultiForm::component(const std::string& name) { return component(space_->index(name)); }

const Form& MultiForm::component(const std::string& name) const { return component(space_->index(name)); }

Vec MultiForm::global_vec() noexcept
{
    group_->sync();
    return group_->parent;
}

Vec MultiForm::global_vec() const noexcept
{
    group_->sync();
    return group_->parent;
}

std::vector<const Form*> MultiForm::pointers() const
{
    std::vector<const Form*> p;
    for (const auto& c : components_) p.push_back(c.get());
    return p;
}

std::vector<Form*> MultiForm::pointers()
{
    std::vector<Form*> p;
    for (auto& c : components_) p.push_back(c.get());
    return p;
}

PetscObjectState MultiForm::state() const
{
    PetscObjectState s = 0;
    for (const auto& c : components_) s += c->state();
    return s;
}

MultiForm MultiForm::copy() const
{
    MultiForm out(space_);
    for (std::size_t i = 0; i < size(); ++i) out.component(i) = components_[i]->copy();
    return out;
}

MultiForm& MultiForm::axpy(Scalar a, const MultiForm& x)
{
    if (!x.space().same_type_as(*space_)) throw TypeError("MultiForm::axpy: multi-forms of different types");
    DECLIB_PETSC(VecAXPY(global_vec(), a, x.global_vec()));
    return *this;
}

MultiForm& MultiForm::scale(Scalar a)
{
    DECLIB_PETSC(VecScale(global_vec(), a));
    return *this;
}

MultiForm& MultiForm::fill(Scalar a)
{
    DECLIB_PETSC(VecSet(global_vec(), a));
    return *this;
}

Scalar MultiForm::dot(const MultiForm& x) const
{
    if (!x.space().same_type_as(*space_)) throw TypeError("MultiForm::dot: multi-forms of different types");
    Scalar r;
    DECLIB_PETSC(VecDot(global_vec(), x.global_vec(), &r));
    return r;
}

Real MultiForm::norm2() const
{
    Real r;
    DECLIB_PETSC(VecNorm(global_vec(), NORM_2, &r));
    return r;
}

Real MultiForm::norm_max() const
{
    Real r;
    DECLIB_PETSC(VecNorm(global_vec(), NORM_INFINITY, &r));
    return r;
}

} // namespace declib
