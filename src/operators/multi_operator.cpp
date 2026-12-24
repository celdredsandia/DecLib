#include "declib/operators/multi_operator.hpp"

#include <utility>

#include "declib/core/error.hpp"
#include "declib/forms/form_type.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"

// PETSc's error macros call PetscError unqualified; the callbacks live
// outside namespace declib so that nothing there can shadow it.
namespace {

struct MultiShellContext {
    declib::MultiOpPtr op;
};

PetscErrorCode multi_shell_mult(Mat A, Vec x, Vec y)
{
    MultiShellContext* ctx;
    PetscFunctionBeginUser;
    PetscCall(MatShellGetContext(A, &ctx));
    try {
        const declib::MultiForm fx = declib::MultiForm::view_of(ctx->op->domains(), x);
        declib::MultiForm fy = declib::MultiForm::view_of(ctx->op->ranges(), y);
        ctx->op->apply(fx, fy);
    } catch (const std::exception& e) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "%s", e.what());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode multi_shell_mult_transpose(Mat A, Vec y, Vec x)
{
    MultiShellContext* ctx;
    PetscFunctionBeginUser;
    PetscCall(MatShellGetContext(A, &ctx));
    try {
        const declib::MultiForm fy = declib::MultiForm::view_of(ctx->op->ranges(), y);
        declib::MultiForm fx = declib::MultiForm::view_of(ctx->op->domains(), x);
        ctx->op->apply_transpose(fy, fx);
    } catch (const std::exception& e) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "%s", e.what());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

// From PETSc 3.23 the destroy callback (PetscCtxDestroyFn) receives the
// address of the context pointer rather than the pointer itself.
PetscErrorCode multi_shell_destroy(void* p)
{
    PetscFunctionBeginUser;
#if PETSC_VERSION_GE(3, 23, 0)
    auto** ctx = static_cast<MultiShellContext**>(p);
    delete *ctx;
    *ctx = nullptr;
#else
    delete static_cast<MultiShellContext*>(p);
#endif
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

namespace declib {

namespace {

struct MatHolder {
    Mat m = nullptr;
    explicit MatHolder(Mat a = nullptr) : m(a) {}
    MatHolder(const MatHolder&) = delete;
    MatHolder& operator=(const MatHolder&) = delete;
    ~MatHolder() { MatDestroy(&m); }
};

struct ISHolder {
    IS is = nullptr;
    explicit ISHolder(IS a = nullptr) : is(a) {}
    ISHolder(ISHolder&& o) noexcept : is(std::exchange(o.is, nullptr)) {}
    ISHolder(const ISHolder&) = delete;
    ISHolder& operator=(const ISHolder&) = delete;
    ~ISHolder() { ISDestroy(&is); }
};

bool is_nest(MatType type)
{
    return std::string(type) == MATNEST;
}

// The zero operator between two spaces.
class ZeroOp final : public LinearOperator {
public:
    ZeroOp(SpacePtr d, SpacePtr r) : d_(std::move(d)), r_(std::move(r)) {}
    const SpacePtr& domain() const noexcept override { return d_; }
    const SpacePtr& range() const noexcept override { return r_; }
    void apply(const Form&, Form& y) const override { y.fill(0); }
    void apply_transpose(const Form&, Form& x) const override { x.fill(0); }
    Mat assemble(MatType type) const override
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
    Mat assemble_transpose(MatType type) const override { return ZeroOp(r_, d_).assemble(type); }
    std::string name() const override { return "0"; }
    bool lower(ir::NodeBuilder& b) const override { return ir::lower_zero(b); }

private:
    SpacePtr d_, r_;
};

} // namespace

// ---------------------------------------------------------------- construction

void MultiOperator::check(const std::vector<std::vector<OpPtr>>& blocks, MultiSpacePtr& domain, MultiSpacePtr& range)
{
    if (blocks.empty() && !range) throw TypeError("MultiOperator: no blocks");
    const std::size_t m = blocks.size();
    std::size_t n = blocks.empty() ? 0 : blocks.front().size();
    for (const auto& row : blocks)
        if (row.size() != n) throw TypeError("MultiOperator: the block rows have different lengths");
    if (domain && n != domain->size())
        throw TypeError("MultiOperator: " + std::to_string(n) + " block columns for a domain of " +
                        std::to_string(domain->size()) + " components");
    if (range && m != range->size())
        throw TypeError("MultiOperator: " + std::to_string(m) + " block rows for a range of " +
                        std::to_string(range->size()) + " components");
    std::vector<SpacePtr> dom(n), ran(m);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            const OpPtr& A = blocks[i][j];
            if (!A) continue;
            if (!A->domain() || !A->range())
                throw TypeError("MultiOperator: block (" + std::to_string(i) + ", " + std::to_string(j) +
                                ") acts on several forms; blocks are operators on forms");
            if (!dom[j]) dom[j] = A->domain();
            if (!ran[i]) ran[i] = A->range();
            if (!A->domain()->same_type_as(*dom[j]))
                throw TypeError("MultiOperator: block (" + std::to_string(i) + ", " + std::to_string(j) + ") maps from a " +
                                to_string(A->domain()->type()) + ", but column " + std::to_string(j) + " is a " +
                                to_string(dom[j]->type()));
            if (!A->range()->same_type_as(*ran[i]))
                throw TypeError("MultiOperator: block (" + std::to_string(i) + ", " + std::to_string(j) + ") maps to a " +
                                to_string(A->range()->type()) + ", but row " + std::to_string(i) + " is a " +
                                to_string(ran[i]->type()));
        }
    auto settle = [](std::vector<SpacePtr>& found, MultiSpacePtr& given, const char* what) {
        if (given) {
            for (std::size_t k = 0; k < found.size(); ++k)
                if (found[k] && !found[k]->same_type_as(*given->component(k)))
                    throw TypeError(std::string("MultiOperator: the blocks of ") + what + " " + std::to_string(k) +
                                    " do not match component " + std::to_string(k) + " of the given space (" +
                                    to_string(given->component(k)->type()) + ")");
            return;
        }
        for (std::size_t k = 0; k < found.size(); ++k)
            if (!found[k])
                throw TypeError(std::string("MultiOperator: ") + what + " " + std::to_string(k) +
                                " has only zero blocks; pass the space explicitly");
        given = MultiFormSpace::create(found);
    };
    settle(dom, domain, "column");
    settle(ran, range, "row");
}

MultiOperator::MultiOperator(std::vector<std::vector<OpPtr>> blocks, MultiSpacePtr domain, MultiSpacePtr range)
    : blocks_(std::move(blocks)), domain_(std::move(domain)), range_(std::move(range))
{
    if (blocks_.empty()) blocks_.assign(range_->size(), std::vector<OpPtr>(domain_->size()));
}

MultiOpPtr MultiOperator::create(std::vector<std::vector<OpPtr>> blocks, MultiSpacePtr domain, MultiSpacePtr range)
{
    check(blocks, domain, range);
    return MultiOpPtr(new MultiOperator(std::move(blocks), std::move(domain), std::move(range)));
}

MultiOpPtr MultiOperator::from(OpPtr A)
{
    if (!A) throw Error("MultiOperator::from: null operator");
    if (auto M = std::dynamic_pointer_cast<const MultiOperator>(A)) return M;
    if (!A->domain() || !A->range())
        throw TypeError("MultiOperator::from: " + A->name() + " acts on several forms but is not a block operator");
    return create({{A}}, A->domains(), A->ranges());
}

MultiOpPtr MultiOperator::self() const { return std::static_pointer_cast<const MultiOperator>(shared_from_this()); }

const SpacePtr& MultiOperator::domain() const noexcept
{
    static const SpacePtr none;
    return domain_->size() == 1 ? domain_->component(0) : none;
}

const SpacePtr& MultiOperator::range() const noexcept
{
    static const SpacePtr none;
    return range_->size() == 1 ? range_->component(0) : none;
}

OpPtr MultiOperator::block(std::size_t i, std::size_t j) const
{
    if (i >= rows() || j >= cols())
        throw Error(name() + ": no block (" + std::to_string(i) + ", " + std::to_string(j) + ")");
    return blocks_[i][j];
}

PetscObjectState MultiOperator::cache_key() const
{
    PetscObjectState k = 0;
    for (const auto& row : blocks_)
        for (const auto& A : row)
            if (A) k += A->cache_key();
    return k;
}

std::string MultiOperator::name() const
{
    return "MultiOperator(" + std::to_string(rows()) + "x" + std::to_string(cols()) + ")";
}

// ---------------------------------------------------------------- actions

void MultiOperator::apply(const MultiForm& x, MultiForm& y) const
{
    if (!x.space().same_type_as(*domain_) || !y.space().same_type_as(*range_))
        throw TypeError(name() + ": multi-forms do not match the domain and range");
    for (std::size_t i = 0; i < rows(); ++i) {
        bool first = true;
        for (std::size_t j = 0; j < cols(); ++j) {
            const OpPtr& A = blocks_[i][j];
            if (!A) continue;
            if (first)
                A->apply(x[j], y[i]);
            else
                A->apply_add(x[j], y[i]);
            first = false;
        }
        if (first) y[i].fill(0);
    }
}

void MultiOperator::apply(const Form& x, Form& y) const
{
    if (rows() != 1 || cols() != 1)
        throw TypeError(name() + ": acts on multi-forms of " + std::to_string(cols()) + " components; pass multi-forms");
    if (blocks_[0][0]) blocks_[0][0]->apply(x, y);
    else y.fill(0);
}

void MultiOperator::apply_transpose(const Form& y, Form& x) const
{
    if (rows() != 1 || cols() != 1)
        throw TypeError(name() + ": acts on multi-forms of " + std::to_string(cols()) + " components; pass multi-forms");
    if (blocks_[0][0]) blocks_[0][0]->apply_transpose(y, x);
    else x.fill(0);
}

void MultiOperator::apply_transpose(const MultiForm& y, MultiForm& x) const
{
    if (!x.space().same_type_as(*domain_) || !y.space().same_type_as(*range_))
        throw TypeError(name() + ": multi-forms do not match the domain and range");
    for (std::size_t j = 0; j < cols(); ++j) {
        bool first = true;
        for (std::size_t i = 0; i < rows(); ++i) {
            const OpPtr& A = blocks_[i][j];
            if (!A) continue;
            if (first) {
                A->apply_transpose(y[i], x[j]);
            } else {
                Form t = domain_->component(j)->zeros();
                A->apply_transpose(y[i], t);
                x[j].axpy(1, t);
            }
            first = false;
        }
        if (first) x[j].fill(0);
    }
}

OpPtr MultiOperator::pairing_adjoint() const
{
    std::vector<std::vector<OpPtr>> b(cols(), std::vector<OpPtr>(rows()));
    for (std::size_t i = 0; i < rows(); ++i)
        for (std::size_t j = 0; j < cols(); ++j)
            if (blocks_[i][j]) b[j][i] = blocks_[i][j]->pairing_adjoint();
    return create(std::move(b), range_->dual_space(), domain_->dual_space());
}

Mat MultiOperator::shell() const
{
    auto* ctx = new MultiShellContext{self()};
    Mat A;
    PetscErrorCode ierr = MatCreateShell(range_->comm(), range_->local_size(), domain_->local_size(),
                                         range_->global_size(), domain_->global_size(), ctx, &A);
    if (ierr) {
        delete ctx;
        detail::throw_petsc(ierr, "MatCreateShell", __FILE__, __LINE__);
    }
    DECLIB_PETSC(MatShellSetContextDestroy(A, multi_shell_destroy));
    DECLIB_PETSC(MatShellSetOperation(A, MATOP_MULT, reinterpret_cast<void (*)(void)>(multi_shell_mult)));
    DECLIB_PETSC(
        MatShellSetOperation(A, MATOP_MULT_TRANSPOSE, reinterpret_cast<void (*)(void)>(multi_shell_mult_transpose)));
    DECLIB_PETSC(MatShellSetVecType(A, VECKOKKOS));
    return A;
}

// ---------------------------------------------------------------- assembly

Mat MultiOperator::assemble(MatType type) const
{
    if (is_nest(type)) {
        std::vector<ISHolder> isr, isc;
        std::vector<IS> rs, cs;
        for (std::size_t i = 0; i < rows(); ++i) {
            isr.emplace_back(range_->global_is(i));
            rs.push_back(isr.back().is);
        }
        for (std::size_t j = 0; j < cols(); ++j) {
            isc.emplace_back(domain_->global_is(j));
            cs.push_back(isc.back().is);
        }
        std::vector<Mat> mats(rows() * cols(), nullptr);
        try {
            for (std::size_t i = 0; i < rows(); ++i)
                for (std::size_t j = 0; j < cols(); ++j)
                    if (blocks_[i][j]) mats[i * cols() + j] = blocks_[i][j]->assemble(MATAIJKOKKOS);
        } catch (...) {
            for (Mat& m : mats) MatDestroy(&m);
            throw;
        }
        Mat A = nullptr;
        const PetscErrorCode ierr =
            MatCreateNest(range_->comm(), static_cast<PetscInt>(rows()), rs.data(), static_cast<PetscInt>(cols()),
                          cs.data(), mats.data(), &A);
        for (Mat& m : mats) MatDestroy(&m); // the nest holds references
        if (ierr) detail::throw_petsc(ierr, "MatCreateNest", __FILE__, __LINE__);
        DECLIB_PETSC(MatNestSetVecType(A, VECKOKKOS));
        return A;
    }
    // One monolithic matrix: the local rows of every block, with row and
    // column indices moved to the monolithic numbering, assembled by COO.
    std::vector<PetscInt> I, J;
    std::vector<PetscScalar> V;
    for (std::size_t i = 0; i < rows(); ++i)
        for (std::size_t j = 0; j < cols(); ++j) {
            if (!blocks_[i][j]) continue;
            MatHolder B(blocks_[i][j]->assemble(MATAIJ));
            PetscInt lo, hi;
            DECLIB_PETSC(MatGetOwnershipRange(B.m, &lo, &hi));
            for (PetscInt r = lo; r < hi; ++r) {
                PetscInt nc;
                const PetscInt* cols_;
                const PetscScalar* vals;
                DECLIB_PETSC(MatGetRow(B.m, r, &nc, &cols_, &vals));
                const PetscInt mr = range_->monolithic_index(i, r);
                for (PetscInt k = 0; k < nc; ++k) {
                    I.push_back(mr);
                    J.push_back(domain_->monolithic_index(j, cols_[k]));
                    V.push_back(vals[k]);
                }
                DECLIB_PETSC(MatRestoreRow(B.m, r, &nc, &cols_, &vals));
            }
        }
    Mat A;
    DECLIB_PETSC(MatCreate(range_->comm(), &A));
    DECLIB_PETSC(MatSetSizes(A, range_->local_size(), domain_->local_size(), range_->global_size(),
                             domain_->global_size()));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(I.size()), I.data(), J.data()));
    DECLIB_PETSC(MatSetValuesCOO(A, V.data(), INSERT_VALUES));
    return A;
}

Mat MultiOperator::assemble_transpose(MatType type) const { return transpose(self())->assemble(type); }

void MultiOperator::assemble_into(Mat A) const
{
    if (!A) throw Error(name() + ": assemble_into needs a matrix");
    MatType type;
    DECLIB_PETSC(MatGetType(A, &type));
    if (is_nest(type)) {
        PetscInt m, n;
        DECLIB_PETSC(MatNestGetSize(A, &m, &n));
        if (static_cast<std::size_t>(m) != rows() || static_cast<std::size_t>(n) != cols())
            throw Error(name() + ": assemble_into got a nest of another block size");
        for (std::size_t i = 0; i < rows(); ++i)
            for (std::size_t j = 0; j < cols(); ++j) {
                if (!blocks_[i][j]) continue;
                Mat sub;
                DECLIB_PETSC(MatNestGetSubMat(A, static_cast<PetscInt>(i), static_cast<PetscInt>(j), &sub));
                if (!sub)
                    throw Error(name() + ": assemble_into: the nest has no block (" + std::to_string(i) + ", " +
                                std::to_string(j) + "); assemble anew");
                blocks_[i][j]->assemble_into(sub);
            }
        // Mark the nest as changed for preconditioners that cache it.
        DECLIB_PETSC(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
        DECLIB_PETSC(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
        return;
    }
    MatHolder B(assemble(type));
    DECLIB_PETSC(MatSetOption(A, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
    DECLIB_PETSC(MatCopy(B.m, A, DIFFERENT_NONZERO_PATTERN));
}

bool MultiOperator::is_identity() const noexcept
{
    if (rows() != cols()) return false;
    for (std::size_t i = 0; i < rows(); ++i)
        for (std::size_t j = 0; j < cols(); ++j) {
            const OpPtr& A = blocks_[i][j];
            if (i == j ? !(A && A->is_identity()) : A != nullptr) return false;
        }
    return true;
}

bool MultiOperator::is_diagonal() const noexcept
{
    if (rows() != cols()) return false;
    for (std::size_t i = 0; i < rows(); ++i)
        for (std::size_t j = 0; j < cols(); ++j) {
            const OpPtr& A = blocks_[i][j];
            if (i == j ? !(A && A->is_diagonal()) : A != nullptr) return false;
        }
    return true;
}

OpPtr MultiOperator::as_operator() const
{
    if (rows() != 1 || cols() != 1) throw TypeError(name() + ": as_operator() needs a one-by-one block operator");
    if (blocks_[0][0]) return blocks_[0][0];
    return std::make_shared<const ZeroOp>(domain_->component(0), range_->component(0));
}

// ---------------------------------------------------------------- algebra

MultiOpPtr operator*(MultiOpPtr A, MultiOpPtr B)
{
    if (!A || !B) throw Error("MultiOperator product: null operator");
    if (!B->ranges()->same_type_as(*A->domains())) throw TypeError("MultiOperator product: the spaces do not match");
    std::vector<std::vector<OpPtr>> c(A->rows(), std::vector<OpPtr>(B->cols()));
    for (std::size_t i = 0; i < A->rows(); ++i)
        for (std::size_t k = 0; k < B->cols(); ++k)
            for (std::size_t j = 0; j < A->cols(); ++j) {
                const OpPtr a = A->block(i, j);
                const OpPtr b = B->block(j, k);
                if (!a || !b) continue;
                const OpPtr t = a * b;
                c[i][k] = c[i][k] ? c[i][k] + t : t;
            }
    return MultiOperator::create(std::move(c), B->domains(), A->ranges());
}

MultiOpPtr operator+(MultiOpPtr A, MultiOpPtr B)
{
    if (!A || !B) throw Error("MultiOperator sum: null operator");
    if (!A->domains()->same_type_as(*B->domains()) || !A->ranges()->same_type_as(*B->ranges()))
        throw TypeError("MultiOperator sum: the spaces do not match");
    std::vector<std::vector<OpPtr>> c(A->rows(), std::vector<OpPtr>(A->cols()));
    for (std::size_t i = 0; i < A->rows(); ++i)
        for (std::size_t j = 0; j < A->cols(); ++j) {
            const OpPtr a = A->block(i, j), b = B->block(i, j);
            c[i][j] = a && b ? a + b : (a ? a : b);
        }
    return MultiOperator::create(std::move(c), A->domains(), A->ranges());
}

MultiOpPtr operator*(Scalar a, MultiOpPtr A)
{
    if (!A) throw Error("MultiOperator scale: null operator");
    std::vector<std::vector<OpPtr>> c(A->rows(), std::vector<OpPtr>(A->cols()));
    for (std::size_t i = 0; i < A->rows(); ++i)
        for (std::size_t j = 0; j < A->cols(); ++j)
            if (A->block(i, j)) c[i][j] = a * A->block(i, j);
    return MultiOperator::create(std::move(c), A->domains(), A->ranges());
}

MultiOpPtr operator-(MultiOpPtr A, MultiOpPtr B) { return std::move(A) + Scalar(-1) * std::move(B); }

MultiOpPtr transpose(MultiOpPtr A)
{
    if (!A) throw Error("MultiOperator transpose: null operator");
    std::vector<std::vector<OpPtr>> c(A->cols(), std::vector<OpPtr>(A->rows()));
    for (std::size_t i = 0; i < A->rows(); ++i)
        for (std::size_t j = 0; j < A->cols(); ++j)
            if (A->block(i, j)) c[j][i] = transpose(A->block(i, j));
    return MultiOperator::create(std::move(c), A->ranges(), A->domains());
}

MultiOpPtr identity(MultiSpacePtr space)
{
    if (!space) throw Error("identity: null space");
    std::vector<std::vector<OpPtr>> c(space->size(), std::vector<OpPtr>(space->size()));
    for (std::size_t i = 0; i < space->size(); ++i) c[i][i] = identity(space->component(i));
    return MultiOperator::create(std::move(c), space, space);
}

MultiOpPtr block_diag(std::vector<OpPtr> blocks)
{
    const std::size_t n = blocks.size();
    std::vector<std::vector<OpPtr>> c(n, std::vector<OpPtr>(n));
    for (std::size_t i = 0; i < n; ++i) {
        if (!blocks[i]) throw Error("block_diag: null block");
        c[i][i] = blocks[i];
    }
    return MultiOperator::create(std::move(c));
}

} // namespace declib
