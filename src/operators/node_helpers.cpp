// Forms held by reference and refreshed from the inputs of graph nodes.

#include "operators/node_helpers.hpp"

#include <unordered_map>

#include <petscmat.h>
#include <petscvec.h>

#include "detail/petsc.hpp"
#include "ir/builder.hpp"

namespace declib::detail {

namespace {

// What was last copied into a held form: the input Vec's PETSc id and state, and the form's state after the
// copy. The id and not the Vec's address: a solver hands the graph fresh views of its work vectors, and a new
// view can sit at a freed one's address with the same state.
struct Copied {
    PetscObjectId from = 0;
    PetscObjectState from_state = 0, to_state = 0;
};

std::unordered_map<const Form*, Copied>& copies()
{
    static std::unordered_map<const Form*, Copied> map;
    return map;
}

} // namespace

void HeldForms::refresh(const std::vector<const Form*>& x) const
{
    if (forms.empty()) return;
    // States are rank-local, and a form copied on one rank only would exchange its ghosts on that rank alone
    // at its next read: the ranks decide together.
    std::vector<int> stale(forms.size(), 0);
    std::vector<PetscObjectId> ids(forms.size(), 0);
    for (std::size_t i = 0; i < forms.size(); ++i) {
        Vec v = x[i]->global_vec();
        if (v == forms[i]->global_vec()) continue;
        DECLIB_PETSC(PetscObjectGetId(reinterpret_cast<PetscObject>(v), &ids[i]));
        const Copied& c = copies()[forms[i]];
        stale[i] = !(c.from == ids[i] && c.from_state == x[i]->state() && c.to_state == forms[i]->state());
    }
    DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, stale.data(), static_cast<int>(stale.size()), MPI_INT, MPI_LOR,
                               PetscObjectComm(reinterpret_cast<PetscObject>(forms[0]->global_vec()))));
    for (std::size_t i = 0; i < forms.size(); ++i) {
        if (!stale[i]) continue;
        DECLIB_PETSC(VecCopy(x[i]->global_vec(), forms[i]->global_vec()));
        copies()[forms[i]] = {ids[i], x[i]->state(), forms[i]->state()};
    }
}

bool ZeroMap::lower(ir::NodeBuilder& b) const { return ir::lower_zero(b); }

Mat ZeroMap::assemble(MatType type) const
{
    const Form x = d_->zeros(), y = r_->zeros();
    PetscInt m, n;
    DECLIB_PETSC(VecGetLocalSize(y.global_vec(), &m));
    DECLIB_PETSC(VecGetLocalSize(x.global_vec(), &n));
    Mat A;
    DECLIB_PETSC(MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(x.global_vec())), &A));
    DECLIB_PETSC(MatSetSizes(A, m, n, PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetPreallocationCOO(A, 0, nullptr, nullptr));
    DECLIB_PETSC(MatSetValuesCOO(A, nullptr, INSERT_VALUES));
    return A;
}

HeldAtPoint::HeldAtPoint(OpPtr T, std::shared_ptr<const HeldForms> held, std::vector<const Form*> sources,
                         std::vector<const Form*> point, std::string name)
    : T_(std::move(T)), held_(std::move(held)), sources_(std::move(sources)), point_(std::move(point)),
      name_(name.empty() ? T_->name() + " (frozen coefficients)" : std::move(name))
{
}

void HeldAtPoint::apply(const Form& x, Form& y) const
{
    held_->refresh(sources_);
    T_->apply(x, y);
}

void HeldAtPoint::apply_transpose(const Form& y, Form& x) const
{
    held_->refresh(sources_);
    T_->apply_transpose(y, x);
}

Mat HeldAtPoint::assemble(MatType type) const
{
    held_->refresh(sources_);
    return T_->assemble(type);
}

Mat HeldAtPoint::assemble_transpose(MatType type) const
{
    held_->refresh(sources_);
    return T_->assemble_transpose(type);
}

PetscObjectState HeldAtPoint::cache_key() const
{
    PetscObjectState k = T_->cache_key();
    for (const Form* f : point_) k += f->state();
    return k;
}

} // namespace declib::detail
