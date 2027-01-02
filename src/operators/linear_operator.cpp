#include "declib/operators/linear_operator.hpp"
#include "declib/solvers/linear_solver.hpp"

#include <algorithm>
#include <functional>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

#include <petscdmstag.h>

#include "declib/core/error.hpp"
#include "detail/spaces.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/multi_operator.hpp"
#include "declib/operators/pairing.hpp"
#include "detail/coloring.hpp"
#include "detail/diagonal.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "operators/exterior_channel.hpp"
#include "operators/frozen_extrusion.hpp"
#include "operators/own_statements.hpp"

// ---------------------------------------------------------------- shell
// PETSc's error macros call PetscError unqualified; the callbacks live
// outside namespace declib so that nothing there can shadow it.

namespace {


struct ShellContext {
    declib::OpPtr op;
};

PetscErrorCode shell_mult(Mat A, Vec x, Vec y)
{
    ShellContext* ctx;
    PetscFunctionBeginUser;
    PetscCall(MatShellGetContext(A, &ctx));
    try {
        const declib::Form fx = declib::Form::view_of(ctx->op->domain(), x);
        declib::Form fy = declib::Form::view_of(ctx->op->range(), y);
        ctx->op->apply(fx, fy);
    } catch (const std::exception& e) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "%s", e.what());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode shell_mult_transpose(Mat A, Vec y, Vec x)
{
    ShellContext* ctx;
    PetscFunctionBeginUser;
    PetscCall(MatShellGetContext(A, &ctx));
    try {
        const declib::Form fy = declib::Form::view_of(ctx->op->range(), y);
        declib::Form fx = declib::Form::view_of(ctx->op->domain(), x);
        ctx->op->apply_transpose(fy, fx);
    } catch (const std::exception& e) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "%s", e.what());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

// From PETSc 3.23 the destroy callback (PetscCtxDestroyFn) receives the
// address of the context pointer rather than the pointer itself.
PetscErrorCode shell_destroy(void* p)
{
    PetscFunctionBeginUser;
#if PETSC_VERSION_GE(3, 23, 0)
    auto** ctx = static_cast<ShellContext**>(p);
    delete *ctx;
    *ctx = nullptr;
#else
    delete static_cast<ShellContext*>(p);
#endif
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

namespace declib {

namespace {

// RAII for matrices produced inside composites.
struct MatHolder {
    Mat m = nullptr;
    MatHolder() = default;
    explicit MatHolder(Mat a) : m(a) {}
    MatHolder(const MatHolder&) = delete;
    MatHolder& operator=(const MatHolder&) = delete;
    ~MatHolder() { MatDestroy(&m); }
    Mat release() { return std::exchange(m, nullptr); }
};

struct VecHolder {
    Vec v = nullptr;
    VecHolder() = default;
    VecHolder(const VecHolder&) = delete;
    VecHolder& operator=(const VecHolder&) = delete;
    ~VecHolder() { VecDestroy(&v); }
};

Mat convert(Mat A, MatType type)
{
    PetscBool same;
    DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(A), type, &same));
    if (same) return A;
    Mat B;
    DECLIB_PETSC(MatConvert(A, type, MAT_INITIAL_MATRIX, &B));
    DECLIB_PETSC(MatDestroy(&A));
    return B;
}

// Diagonal of an operator known to be diagonal, as a vector in its range
// layout whose type matches matrices of type `type`.
Vec diagonal_of(const LinearOperator& A, MatType type = MATAIJKOKKOS)
{
    MatHolder m(A.assemble(type));
    Vec d;
    DECLIB_PETSC(MatCreateVecs(m.m, nullptr, &d));
    DECLIB_PETSC(MatGetDiagonal(m.m, d));
    return d;
}

void require_same(const FormSpace& a, const FormSpace& b, const char* what)
{
    if (!a.same_type_as(b))
        throw TypeError(std::string(what) + ": " + to_string(a.type()) + " does not match " + to_string(b.type()));
}

// The type name of A, copied: refills may replace A's header (MatAXPY with
// a new pattern) and free the original string.
std::string type_of(Mat A)
{
    MatType t;
    DECLIB_PETSC(MatGetType(A, &t));
    return t;
}

// Copies the values of src into A, whose pattern may differ (an upwind
// side that flipped): A keeps its handle and grows when needed.
void copy_values(Mat src, Mat A)
{
    DECLIB_PETSC(MatSetOption(A, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
    DECLIB_PETSC(MatCopy(src, A, DIFFERENT_NONZERO_PATTERN));
}

// A matrix assembled to be refilled: refilled once at once, so that its
// nonzero state is the one later refills leave (a parallel AIJ matrix
// recomputes it at assembly, while a product or a conversion may leave
// another value) and comparing patterns detects their changes. The refill
// also sets up the caches of nested products.
Mat kept(const LinearOperator& A, MatType type)
{
    Mat M = A.assemble(type);
    try {
        A.assemble_into(M);
    } catch (...) {
        MatDestroy(&M);
        throw;
    }
    return M;
}

// The assembled factors and product of a composition, kept by
// assemble_into() so that refills redo only the numeric phase of the
// product while the factors' sparsity patterns stay the same.
struct ProductCache {
    Mat a = nullptr, b = nullptr, c = nullptr;
    std::uint64_t sa = 0, sb = 0; // pattern signatures of a and b at the symbolic phase
    ProductCache() = default;
    ProductCache(const ProductCache&) = delete;
    ProductCache& operator=(const ProductCache&) = delete;
    ~ProductCache()
    {
        MatDestroy(&a);
        MatDestroy(&b);
        MatDestroy(&c);
    }
};

// The temporary `t` of a composite, kept between applications instead of
// creating a form (and its vectors) every time: a form of `V` in the state
// of a new one, with zero values and no boundary data or exterior values.
Form& fresh(std::unique_ptr<Form>& t, const SpacePtr& V)
{
    if (!t) {
        t = std::make_unique<Form>(V->zeros());
    } else {
        t->clear_data();
        t->fill(0);
    }
    return *t;
}

// ---------------------------------------------------------------- composites

class Compose final : public LinearOperator,
                      public detail::Lowerable,
                      public detail::ReadsExterior,
                      public detail::DerivesExterior,
                      public detail::InjectsData {
public:
    Compose(OpPtr A, OpPtr B) : A_(std::move(A)), B_(std::move(B))
    {
        require_same(*A_->domain(), *B_->range(), "operator composition");
    }
    const SpacePtr& domain() const noexcept override { return B_->domain(); }
    const SpacePtr& range() const noexcept override { return A_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        Form& t = fresh(tmp_, B_->range());
        B_->apply(x, t);
        A_->apply(t, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        Form& t = fresh(tmp_, B_->range());
        A_->apply_transpose(y, t);
        if (!B_->writes_boundary_data() && !B_->writes_exterior_values()) t.clear_data();
        if (!B_->reads_boundary_data() && !B_->reads_exterior_values()) x.clear_data();
        B_->apply_transpose(t, x);
    }
    bool reads_boundary_data() const noexcept override { return B_->reads_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return B_->reads_exterior_values(); }
    bool writes_boundary_data() const noexcept override { return A_->writes_boundary_data(); }
    bool writes_exterior_values() const noexcept override { return A_->writes_exterior_values(); }
    bool has_data_transpose() const noexcept override
    {
        return A_->has_data_transpose() && B_->has_data_transpose();
    }
    OpPtr pairing_adjoint() const override
    {
        if (through_data()) return LinearOperator::pairing_adjoint();
        return B_->pairing_adjoint() * A_->pairing_adjoint();
    }
    bool injects_data() const override
    {
        return detail::injects_data(*A_) ||
               (through_data() && (A_->writes_boundary_data() || A_->writes_exterior_values()));
    }
    Mat assemble(MatType type) const override
    {
        if (through_data()) return LinearOperator::assemble(type);
        if (B_->is_diagonal()) {
            MatHolder a(A_->assemble(type));
            VecHolder d;
            d.v = diagonal_of(*B_, type);
            DECLIB_PETSC(MatDiagonalScale(a.m, nullptr, d.v));
            return a.release();
        }
        if (A_->is_diagonal()) {
            MatHolder b(B_->assemble(type));
            VecHolder d;
            d.v = diagonal_of(*A_, type);
            DECLIB_PETSC(MatDiagonalScale(b.m, d.v, nullptr));
            return b.release();
        }
        MatHolder a(A_->assemble(type)), b(B_->assemble(type)), e(detail::exterior_product(*A_, *B_, type));
        MatHolder c;
        DECLIB_PETSC(MatMatMult(a.m, b.m, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &c.m));
        if (e.m) DECLIB_PETSC(MatAXPY(c.m, 1, e.m, DIFFERENT_NONZERO_PATTERN));
        return convert(c.release(), type);
    }
    void assemble_into(Mat M) const override
    {
        if (!M) throw Error(name() + ": assemble_into needs a matrix");
        if (through_data()) return LinearOperator::assemble_into(M);
        const std::string type_name = type_of(M);
        const MatType type = type_name.c_str();
        if (B_->is_diagonal()) {
            A_->assemble_into(M);
            VecHolder d;
            d.v = diagonal_of(*B_, type);
            DECLIB_PETSC(MatDiagonalScale(M, nullptr, d.v));
            return;
        }
        if (A_->is_diagonal()) {
            B_->assemble_into(M);
            VecHolder d;
            d.v = diagonal_of(*A_, type);
            DECLIB_PETSC(MatDiagonalScale(M, d.v, nullptr));
            return;
        }
        if (MatHolder e(detail::exterior_product(*A_, *B_, type)); e.m) {
            MatHolder whole(assemble(type));
            copy_values(whole.m, M);
            return;
        }
        // Keep the factors and the symbolic phase of the product; redo it
        // only when a factor's sparsity pattern changed.
        if (!cache_) cache_ = std::make_unique<ProductCache>();
        ProductCache& p = *cache_;
        bool symbolic = !p.c;
        if (!p.a) {
            p.a = kept(*A_, type);
            p.b = kept(*B_, type);
        } else {
            A_->assemble_into(p.a);
            B_->assemble_into(p.b);
            symbolic = symbolic || detail::pattern_signature(p.a) != p.sa || detail::pattern_signature(p.b) != p.sb;
        }
        if (symbolic) {
            p.sa = detail::pattern_signature(p.a);
            p.sb = detail::pattern_signature(p.b);
            DECLIB_PETSC(MatDestroy(&p.c));
            DECLIB_PETSC(MatMatMult(p.a, p.b, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &p.c));
            ++symbolic_count_;
        } else {
            DECLIB_PETSC(MatMatMult(p.a, p.b, MAT_REUSE_MATRIX, PETSC_DETERMINE, &p.c));
        }
        copy_values(p.c, M);
    }
    Mat assemble_transpose(MatType type) const override
    {
        if (through_data()) return LinearOperator::assemble_transpose(type);
        // (A B)^T = B^T A^T, from the transposes of the factors.
        MatHolder bt(B_->assemble_transpose(type)), at(A_->assemble_transpose(type)),
            e(detail::exterior_product(*A_, *B_, type));
        MatHolder c;
        DECLIB_PETSC(MatMatMult(bt.m, at.m, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &c.m));
        if (e.m) {
            MatHolder et;
            DECLIB_PETSC(MatTranspose(e.m, MAT_INITIAL_MATRIX, &et.m));
            DECLIB_PETSC(MatAXPY(c.m, 1, et.m, DIFFERENT_NONZERO_PATTERN));
        }
        return convert(c.release(), type);
    }
    // A (B e), and what this product derives for the owned values of its input, (A's exterior values) B.
    Mat exterior_matrix(const detail::StencilOp& S, const FormSpace& from, MatType type) const override
    {
        const auto* b = dynamic_cast<const detail::ReadsExterior*>(B_.get());
        MatHolder e(b ? b->exterior_matrix(S, from, type) : nullptr);
        if (!e.m) return nullptr;
        MatHolder a(A_->assemble(type));
        Mat c;
        DECLIB_PETSC(MatMatMult(a.m, e.m, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &c));
        return convert(c, type);
    }
    Mat through_exterior(const detail::ReadsExterior& after, MatType type) const override
    {
        const auto* a = dynamic_cast<const detail::DerivesExterior*>(A_.get());
        MatHolder e(a ? a->through_exterior(after, type) : nullptr);
        if (!e.m) return nullptr;
        MatHolder b(B_->assemble(type));
        Mat c;
        DECLIB_PETSC(MatMatMult(e.m, b.m, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &c));
        return convert(c, type);
    }
    bool is_diagonal() const noexcept override { return A_->is_diagonal() && B_->is_diagonal(); }
    bool is_identity() const noexcept override { return A_->is_identity() && B_->is_identity(); }
    PetscObjectState cache_key() const override { return A_->cache_key() + B_->cache_key(); }
    std::string name() const override { return "(" + A_->name() + " * " + B_->name() + ")"; }
    // A (B x) of the lowered parts.
    std::optional<Expr> lower(const Coefficients& c, const Expr& x) const override
    {
        auto t = detail::lower_operator(B_, c, x);
        return t ? detail::lower_operator(A_, c, *t) : std::nullopt;
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        auto t = detail::lower_operator_transpose(A_, c, y);
        return t ? detail::lower_operator_transpose(B_, c, *t) : std::nullopt;
    }
    std::size_t symbolic_products() const noexcept override
    {
        return symbolic_count_ + A_->symbolic_products() + B_->symbolic_products();
    }

private:
    // Whether A reads boundary data or exterior values that B derives from the values of its input.
    bool through_data() const
    {
        return (A_->reads_boundary_data() || (A_->reads_exterior_values() && B_->writes_exterior_values())) &&
               detail::injects_data(*B_);
    }

    OpPtr A_, B_;
    mutable std::unique_ptr<ProductCache> cache_;
    mutable std::size_t symbolic_count_ = 0;
    mutable std::unique_ptr<Form> tmp_; // B x, or A^T y
};

// a A + b B
class Combination final : public LinearOperator,
                          public detail::Lowerable,
                          public detail::ReadsExterior,
                          public detail::InjectsData {
public:
    bool injects_data() const override { return detail::injects_data(*A_) || detail::injects_data(*B_); }
    Combination(Scalar a, OpPtr A, Scalar b, OpPtr B) : a_(a), b_(b), A_(std::move(A)), B_(std::move(B))
    {
        require_same(*A_->domain(), *B_->domain(), "operator sum (domains)");
        require_same(*A_->range(), *B_->range(), "operator sum (ranges)");
    }
    const SpacePtr& domain() const noexcept override { return A_->domain(); }
    const SpacePtr& range() const noexcept override { return A_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        A_->apply(x, y);
        // Data of y that A does not write (such as natural data of the result an inverse star reads) stay.
        if (a_ != Scalar(1)) {
            y.scale(a_);
            if (A_->writes_boundary_data() || A_->writes_exterior_values()) y.scale_data(a_);
        }
        if (B_->writes_boundary_data() || B_->writes_exterior_values()) {
            // The data B writes add to those of A.
            Form& t = fresh(tmp_range_, B_->range());
            B_->apply(x, t);
            y.axpy(b_, t).add_data(b_, t);
            return;
        }
        B_->apply_add(x, y, b_);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        x.clear_data();
        A_->apply_transpose(y, x);
        if (a_ != Scalar(1)) x.scale(a_).scale_data(a_);
        Form& t = fresh(tmp_domain_, A_->domain());
        B_->apply_transpose(y, t);
        x.axpy(b_, t).add_data(b_, t);
    }
    bool reads_boundary_data() const noexcept override
    {
        return A_->reads_boundary_data() || B_->reads_boundary_data();
    }
    bool reads_exterior_values() const noexcept override
    {
        return A_->reads_exterior_values() || B_->reads_exterior_values();
    }
    bool writes_boundary_data() const noexcept override
    {
        return A_->writes_boundary_data() || B_->writes_boundary_data();
    }
    bool writes_exterior_values() const noexcept override
    {
        return A_->writes_exterior_values() || B_->writes_exterior_values();
    }
    bool has_data_transpose() const noexcept override
    {
        return A_->has_data_transpose() && B_->has_data_transpose();
    }
    OpPtr pairing_adjoint() const override
    {
        return std::make_shared<const Combination>(a_, A_->pairing_adjoint(), b_, B_->pairing_adjoint());
    }
    Mat assemble(MatType type) const override
    {
        MatHolder a(A_->assemble(type)), b(B_->assemble(type));
        DECLIB_PETSC(MatScale(a.m, a_));
        DECLIB_PETSC(MatAXPY(a.m, b_, b.m, DIFFERENT_NONZERO_PATTERN));
        return a.release();
    }
    void assemble_into(Mat M) const override
    {
        if (!M) throw Error(name() + ": assemble_into needs a matrix");
        A_->assemble_into(M);
        if (a_ != Scalar(1)) DECLIB_PETSC(MatScale(M, a_));
        // Keep the second term's matrix, so that its own products keep
        // their symbolic phase too.
        if (!b_mat_.m)
            b_mat_.m = kept(*B_, type_of(M).c_str());
        else
            B_->assemble_into(b_mat_.m);
        // After a first sum M holds the pattern of the second term: while
        // neither pattern changed since, the sum keeps M's pattern (an
        // unknown pattern would build a new matrix and change it).
        PetscInt64 id;
        DECLIB_PETSC(PetscObjectGetId(reinterpret_cast<PetscObject>(M), &id));
        const bool subset =
            id == target_id_ && detail::pattern_signature(M) == target_state_ && detail::pattern_signature(b_mat_.m) == b_state_;
        DECLIB_PETSC(MatAXPY(M, b_, b_mat_.m, subset ? SUBSET_NONZERO_PATTERN : UNKNOWN_NONZERO_PATTERN));
        target_id_ = id;
        target_state_ = detail::pattern_signature(M);
        b_state_ = detail::pattern_signature(b_mat_.m);
    }
    Mat exterior_matrix(const detail::StencilOp& S, const FormSpace& from, MatType type) const override
    {
        const auto* a = dynamic_cast<const detail::ReadsExterior*>(A_.get());
        const auto* b = dynamic_cast<const detail::ReadsExterior*>(B_.get());
        MatHolder x(a ? a->exterior_matrix(S, from, type) : nullptr), y(b ? b->exterior_matrix(S, from, type) : nullptr);
        if (x.m) DECLIB_PETSC(MatScale(x.m, a_));
        if (y.m && !x.m) {
            DECLIB_PETSC(MatScale(y.m, b_));
            return y.release();
        }
        if (y.m) DECLIB_PETSC(MatAXPY(x.m, b_, y.m, DIFFERENT_NONZERO_PATTERN));
        return x.release();
    }
    bool is_diagonal() const noexcept override { return A_->is_diagonal() && B_->is_diagonal(); }
    PetscObjectState cache_key() const override { return A_->cache_key() + B_->cache_key(); }
    std::size_t symbolic_products() const noexcept override
    {
        return A_->symbolic_products() + B_->symbolic_products();
    }
    std::string name() const override
    {
        return "(" + std::to_string(a_) + " " + A_->name() + " + " + std::to_string(b_) + " " + B_->name() + ")";
    }

    // a A x + b B x of the lowered parts, with the data the parts write.
    std::optional<Expr> lower(const Coefficients& c, const Expr& x) const override
    {
        auto ax = detail::lower_operator(A_, c, x), bx = detail::lower_operator(B_, c, x);
        if (!ax || !bx) return std::nullopt;
        return detail::combination_with_data({a_, b_}, {*ax, *bx});
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        auto ay = detail::lower_operator_transpose(A_, c, y), by = detail::lower_operator_transpose(B_, c, y);
        if (!ay || !by) return std::nullopt;
        return detail::combination_with_data({a_, b_}, {*ay, *by});
    }

private:
    Scalar a_, b_;
    OpPtr A_, B_;
    mutable MatHolder b_mat_;
    mutable PetscInt64 target_id_ = -1;
    mutable std::uint64_t target_state_ = 0, b_state_ = 0; // pattern signatures after the last sum
    mutable std::unique_ptr<Form> tmp_range_, tmp_domain_;  // B x with its data, and B^T y
};

class Scaled final : public LinearOperator,
                     public detail::Lowerable,
                     public detail::ReadsExterior,
                     public detail::InjectsData {
public:
    bool injects_data() const override { return detail::injects_data(*A_); }
    Scaled(Scalar a, OpPtr A) : a_(a), A_(std::move(A)) {}
    const SpacePtr& domain() const noexcept override { return A_->domain(); }
    const SpacePtr& range() const noexcept override { return A_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        A_->apply(x, y);
        y.scale(a_);
        // Only the data A writes (others of y stay, as for every operator that writes none).
        if (A_->writes_boundary_data() || A_->writes_exterior_values()) y.scale_data(a_);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        x.clear_data();
        A_->apply_transpose(y, x);
        x.scale(a_).scale_data(a_);
    }
    bool reads_boundary_data() const noexcept override { return A_->reads_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return A_->reads_exterior_values(); }
    bool writes_boundary_data() const noexcept override { return A_->writes_boundary_data(); }
    bool writes_exterior_values() const noexcept override { return A_->writes_exterior_values(); }
    bool has_data_transpose() const noexcept override { return A_->has_data_transpose(); }
    OpPtr pairing_adjoint() const override { return a_ * A_->pairing_adjoint(); }
    Mat assemble(MatType type) const override
    {
        MatHolder a(A_->assemble(type));
        DECLIB_PETSC(MatScale(a.m, a_));
        return a.release();
    }
    Mat assemble_transpose(MatType type) const override
    {
        MatHolder a(A_->assemble_transpose(type));
        DECLIB_PETSC(MatScale(a.m, a_));
        return a.release();
    }
    void assemble_into(Mat M) const override
    {
        A_->assemble_into(M);
        DECLIB_PETSC(MatScale(M, a_));
    }
    Mat exterior_matrix(const detail::StencilOp& S, const FormSpace& from, MatType type) const override
    {
        const auto* a = dynamic_cast<const detail::ReadsExterior*>(A_.get());
        MatHolder x(a ? a->exterior_matrix(S, from, type) : nullptr);
        if (x.m) DECLIB_PETSC(MatScale(x.m, a_));
        return x.release();
    }
    bool is_diagonal() const noexcept override { return A_->is_diagonal(); }
    bool is_identity() const noexcept override { return a_ == Scalar(1) && A_->is_identity(); }
    PetscObjectState cache_key() const override { return A_->cache_key(); }
    std::size_t symbolic_products() const noexcept override { return A_->symbolic_products(); }
    std::string name() const override { return std::to_string(a_) + " " + A_->name(); }
    std::optional<Expr> lower(const Coefficients& c, const Expr& x) const override
    {
        auto r = detail::lower_operator(A_, c, x);
        return r ? std::optional<Expr>(detail::combination_with_data({a_}, {*r})) : std::nullopt;
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        auto r = detail::lower_operator_transpose(A_, c, y);
        return r ? std::optional<Expr>(detail::combination_with_data({a_}, {*r})) : std::nullopt;
    }

private:
    Scalar a_;
    OpPtr A_;
};

class Identity final : public LinearOperator, public detail::FixedLinear {
public:
    explicit Identity(SpacePtr space) : space_(std::move(space)) {}
    const SpacePtr& domain() const noexcept override { return space_; }
    const SpacePtr& range() const noexcept override { return space_; }
    void apply(const Form& x, Form& y) const override { DECLIB_PETSC(VecCopy(x.global_vec(), y.global_vec())); }
    void apply_transpose(const Form& y, Form& x) const override { apply(y, x); }
    OpPtr pairing_adjoint() const override { return identity(space_->dual_space()); }
    Mat assemble(MatType type) const override
    {
        const Form f = space_->zeros();
        PetscInt lo, hi;
        DECLIB_PETSC(VecGetOwnershipRange(f.global_vec(), &lo, &hi));
        std::vector<PetscInt> idx(static_cast<std::size_t>(hi - lo));
        for (PetscInt i = lo; i < hi; ++i) idx[static_cast<std::size_t>(i - lo)] = i;
        std::vector<PetscScalar> ones(idx.size(), 1);
        Mat A;
        DECLIB_PETSC(MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(f.global_vec())), &A));
        DECLIB_PETSC(MatSetSizes(A, hi - lo, hi - lo, PETSC_DETERMINE, PETSC_DETERMINE));
        DECLIB_PETSC(MatSetType(A, type));
        DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(idx.size()), idx.data(), idx.data()));
        DECLIB_PETSC(MatSetValuesCOO(A, ones.data(), INSERT_VALUES));
        return A;
    }
    Mat assemble_transpose(MatType type) const override { return assemble(type); }
    bool is_diagonal() const noexcept override { return true; }
    bool is_identity() const noexcept override { return true; }
    std::string name() const override { return "I"; }
    bool lower(ir::NodeBuilder& b) const override { return ir::lower_layout_identity(b); }

private:
    SpacePtr space_;
};

class LayoutIdentity final : public LinearOperator, public detail::FixedLinear {
public:
    LayoutIdentity(SpacePtr from, SpacePtr to) : from_(std::move(from)), to_(std::move(to)) {}
    const SpacePtr& domain() const noexcept override { return from_; }
    const SpacePtr& range() const noexcept override { return to_; }
    void apply(const Form& x, Form& y) const override { DECLIB_PETSC(VecCopy(x.global_vec(), y.global_vec())); }
    void apply_transpose(const Form& y, Form& x) const override { apply(y, x); }
    Mat assemble(MatType type) const override
    {
        const Form f = to_->zeros();
        PetscInt lo, hi;
        DECLIB_PETSC(VecGetOwnershipRange(f.global_vec(), &lo, &hi));
        std::vector<PetscInt> idx(static_cast<std::size_t>(hi - lo));
        for (PetscInt i = lo; i < hi; ++i) idx[static_cast<std::size_t>(i - lo)] = i;
        std::vector<PetscScalar> ones(idx.size(), 1);
        Mat A;
        DECLIB_PETSC(MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(f.global_vec())), &A));
        DECLIB_PETSC(MatSetSizes(A, hi - lo, hi - lo, PETSC_DETERMINE, PETSC_DETERMINE));
        DECLIB_PETSC(MatSetType(A, type));
        DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(idx.size()), idx.data(), idx.data()));
        DECLIB_PETSC(MatSetValuesCOO(A, ones.data(), INSERT_VALUES));
        return A;
    }
    Mat assemble_transpose(MatType type) const override { return assemble(type); }
    std::string name() const override { return "layout identity"; }
    bool lower(ir::NodeBuilder& b) const override { return ir::lower_layout_identity(b); }

private:
    SpacePtr from_, to_;
};

// y_{c,r} = sum_k M_{rk} x_{c,k} on every cell; the values of a cell are contiguous (fiber-major per cell).
class FiberMap final : public LinearOperator {
public:
    FiberMap(SpacePtr from, SpacePtr to, std::vector<Scalar> m, int rows, int cols)
        : from_(std::move(from)), to_(std::move(to)), m_(std::move(m)), rows_(rows), cols_(cols)
    {
        const int n = to_->manifold().dimension();
        // Boundary forms have no grid to write statements on: they go through the matrix.
        if (from_->is_boundary() || to_->is_boundary() || ir::strata_of(from_->dm(), n) != ir::strata_of(to_->dm(), n))
            matrix_ = std::shared_ptr<_p_Mat>(matrix(MATAIJ, false), [](Mat A) { MatDestroy(&A); });
    }
    const SpacePtr& domain() const noexcept override { return from_; }
    const SpacePtr& range() const noexcept override { return to_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        if (matrix_)
            DECLIB_PETSC(MatMult(matrix_.get(), x.global_vec(), y.global_vec()));
        else
            apply_statements(x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        if (matrix_)
            DECLIB_PETSC(MatMultTranspose(matrix_.get(), y.global_vec(), x.global_vec()));
        else
            apply_statements_transpose(y, x);
    }
    Mat assemble(MatType type) const override { return matrix(type, false); }
    Mat assemble_transpose(MatType type) const override { return matrix(type, true); }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (matrix_ || b.inputs() != 1) return false;
        ir::Program& p = b.program();
        const ir::Field& out = b.field(b.output());
        if (out.ncomp != rows_ || b.field(b.input(0)).ncomp != cols_) return false;
        for (unsigned axes = 0; axes < 8; ++axes) {
            if (!((out.strata >> axes) & 1u)) continue;
            for (int r = 0; r < rows_; ++r) {
                ir::Ref y = -1;
                for (int k = 0; k < cols_; ++k) {
                    const Scalar e = entry(r, k, false);
                    if (e == Scalar(0)) continue;
                    const ir::Ref c = e == Scalar(1) || e == Scalar(-1) ? p.constant(e) : p.scalar(e);
                    const ir::Ref t = p.multiply(c, p.read(b.input(0), axes, k));
                    y = y < 0 ? t : p.add(y, t);
                }
                b.assign(axes, r, y < 0 ? p.constant(0) : y);
            }
        }
        return true;
    }
    std::string name() const override { return "fiber map"; }

private:
    // M (or M^T): out has `r` values per cell, in has `k`.
    Scalar entry(int r, int k, bool transposed) const
    {
        return transposed ? m_[static_cast<std::size_t>(k * cols_ + r)] : m_[static_cast<std::size_t>(r * cols_ + k)];
    }
    Mat matrix(MatType type, bool transposed) const
    {
        const int ro = transposed ? cols_ : rows_, ri = transposed ? rows_ : cols_;
        const Form fo = (transposed ? from_ : to_)->zeros(), fi = (transposed ? to_ : from_)->zeros();
        PetscInt lo, hi, li, hi_in;
        DECLIB_PETSC(VecGetOwnershipRange(fo.global_vec(), &lo, &hi));
        DECLIB_PETSC(VecGetOwnershipRange(fi.global_vec(), &li, &hi_in));
        const PetscInt cells = (hi - lo) / ro;
        std::vector<PetscInt> I, J;
        std::vector<PetscScalar> V;
        for (PetscInt c = 0; c < cells; ++c)
            for (int r = 0; r < ro; ++r)
                for (int k = 0; k < ri; ++k) {
                    const Scalar e = entry(r, k, transposed);
                    if (e == Scalar(0)) continue;
                    I.push_back(lo + c * ro + r);
                    J.push_back(li + c * ri + k);
                    V.push_back(e);
                }
        Mat A;
        DECLIB_PETSC(MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(fo.global_vec())), &A));
        DECLIB_PETSC(MatSetSizes(A, hi - lo, hi_in - li, PETSC_DETERMINE, PETSC_DETERMINE));
        DECLIB_PETSC(MatSetType(A, type));
        DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(I.size()), I.data(), J.data()));
        DECLIB_PETSC(MatSetValuesCOO(A, V.data(), INSERT_VALUES));
        return A;
    }

    SpacePtr from_, to_;
    std::vector<Scalar> m_;
    int rows_, cols_;
    std::shared_ptr<_p_Mat> matrix_;
};

class Transposed final : public LinearOperator, public detail::Lowerable {
public:
    explicit Transposed(OpPtr A) : A_(std::move(A)) {}
    const SpacePtr& domain() const noexcept override { return A_->range(); }
    const SpacePtr& range() const noexcept override { return A_->domain(); }
    void apply(const Form& x, Form& y) const override
    {
        y.clear_data();
        A_->apply_transpose(x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override { A_->apply(y, x); }
    bool reads_boundary_data() const noexcept override { return A_->writes_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return A_->writes_exterior_values(); }
    bool writes_boundary_data() const noexcept override { return A_->reads_boundary_data(); }
    bool writes_exterior_values() const noexcept override { return A_->reads_exterior_values(); }
    bool has_data_transpose() const noexcept override { return A_->has_data_transpose(); }
    Mat assemble(MatType type) const override { return A_->assemble_transpose(type); }
    Mat assemble_transpose(MatType type) const override { return A_->assemble(type); }
    bool is_diagonal() const noexcept override { return A_->is_diagonal(); }
    bool is_identity() const noexcept override { return A_->is_identity(); }
    PetscObjectState cache_key() const override { return A_->cache_key(); }
    std::string name() const override { return A_->name() + "^T"; }
    std::optional<Expr> lower(const Coefficients& c, const Expr& x) const override
    {
        return detail::lower_operator_transpose(A_, c, x);
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        return detail::lower_operator(A_, c, y);
    }
    // The statements of A transposed in gather form (ir::adjoint_statements()):
    // A lowered with this operator's output as its input and this operator's
    // input as its output. For an A that reads the natural boundary data of
    // its argument (d on dual forms at walls), the transpose also writes its
    // data part, the sums on the cells outside the domain, as
    // apply_transpose() does. The transpose of an A that writes data reads
    // the data part of the covector (detail::lower_data_transpose()).
    bool lower_transpose(ir::NodeBuilder& b) const override { return A_->lower(b); }
    ComposedPtr kernel_chain(bool transpose) const override { return A_->kernel_chain(!transpose); }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 1) return false;
        // (B^T)^T applies B (the adjoints of adjoint graphs).
        if (const auto* t = dynamic_cast<const Transposed*>(A_.get())) return t->A_->lower(b);
        {
            ir::NodeBuilder tb(b.program(), {b.input(0)}, b.output());
            if (A_->lower_transpose(tb)) {
                b.take(tb);
                return true;
            }
        }
        DM dm = ir::grid_of(*range());
        if (!ir::is_stag(dm)) return false;
        // Periodic grids have no data beside the domain.
        if (!ir::is_periodic(dm) && (A_->writes_boundary_data() || A_->writes_exterior_values() ||
                                     ((A_->reads_boundary_data() || A_->reads_exterior_values()) &&
                                      !A_->has_data_transpose())))
            return A_->has_data_transpose() ? detail::lower_data_transpose(*detail::own_node(*A_), 0, b)
                                            : b.refuse("the transpose of data at walls");
        ir::Program& p = b.program();
        const int w = b.input(0);
        // A field of its own for the argument of A where A reads its exterior values: b's output has none before
        // it is written.
        int x = b.output();
        if (!ir::is_periodic(dm) && A_->reads_exterior_values()) {
            x = p.add_temporary(range(), "the argument of " + A_->name());
            p.set_exterior(x, ir::Exterior::Data);
        }
        ir::NodeBuilder fb(p, {x}, w);
        if (!A_->lower(fb)) return b.refuse(fb.why());
        for (const auto& [i, f] : p.exterior_flags())
            if (f == x) return b.refuse("it depends on whether its argument has exterior values");
        if (!fb.reductions().empty()) return b.refuse("reductions over the grid");
        for (const auto& t : fb.statements())
            if (t.region.kind != ir::Region::Kind::Owned) return b.refuse("writes boundary data");
        bool folded = false;
        // Too large to write out: gathered from the partials, which the step stores first (ir::Step::stored).
        ir::GatherLocals g{.max_expanded = ir::max_expanded_nodes};
        const bool store = ir::too_large_to_expand(p, fb.statements(), x, g.max_expanded);
        auto st = ir::adjoint_statements(p, fb.statements(), x, w, b.output(), A_->reads_boundary_data(),
                                         store ? &g : nullptr, &folded);
        std::string why;
        if (store) {
            g.fields.insert(g.fields.end(), g.stored_fields.begin(), g.stored_fields.end());
            g.locals.insert(g.locals.end(), g.stored_locals.begin(), g.stored_locals.end());
            ir::take_out_cotangent(p, w, g.locals, st);
            ir::relay_wide_reads(p, w, g.fields, g.locals, st);
            b.set_direction(w);
            if (!ir::reads_fit(p, g.locals, why)) return b.refuse(why);
            const std::size_t size = ir::size(p, g.locals) + ir::size(p, st);
            if (size > ir::max_stored_nodes)
                return b.refuse(std::to_string(size) + " operations, too many for one kernel");
        }
        if (!ir::reads_fit(p, st, why)) return b.refuse(why);
        // A linear A has derivatives that do not read its input.
        std::vector<ir::Statement> all = st;
        all.insert(all.end(), g.locals.begin(), g.locals.end());
        for (const auto& t : all) {
            bool reads_x = false;
            std::unordered_set<ir::Ref> seen;
            std::function<void(ir::Ref)> walk = [&](ir::Ref r) {
                if (!seen.insert(r).second) return;
                const ir::Node& n = p.node(r);
                if (n.op == ir::Op::Read && p.accesses()[static_cast<std::size_t>(n.index)].field == x) reads_x = true;
                for (ir::Ref c : ir::operands(n))
                    if (c >= 0) walk(c);
            };
            walk(t.value);
            if (reads_x) return b.refuse("its derivative reads its argument");
        }
        b.set_stored(store);
        for (const auto& t : g.locals) b.define_local(t);
        for (const auto& t : st) {
            if (store) b.add(t, t.value);
            else b.add(t);
        }
        if (folded) {
            ir::DataWrite dw;
            dw.fold = true;
            b.set_data_write(std::move(dw));
        }
        return true;
    }

private:
    OpPtr A_;
};

// The node s .* x in `to`, for x in a space of the same layout.
Expr signed_node(const Expr& x, const SpacePtr& to, Vec s)
{
    Form d = to->zeros();
    DECLIB_PETSC(VecCopy(s, d.global_vec()));
    return (*diagonal(std::move(d)))((*layout_identity(x.space(), to))(x));
}

// A^dagger = S_V A^T S_W, with S the sign pattern of each pairing.
class PairingAdjoint final : public LinearOperator, public detail::Lowerable {
public:
    explicit PairingAdjoint(OpPtr A)
        : A_(std::move(A)), domain_(A_->range()->dual_space()), range_(A_->domain()->dual_space())
    {
        sv_.v = TopologicalPairing::signs(*A_->domain());
        sw_.v = TopologicalPairing::signs(*A_->range());
    }
    const SpacePtr& domain() const noexcept override { return domain_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override
    {
        Form t = A_->range()->zeros();
        DECLIB_PETSC(VecPointwiseMult(t.global_vec(), sw_.v, x.global_vec()));
        Form u = A_->domain()->zeros();
        A_->apply_transpose(t, u);
        DECLIB_PETSC(VecPointwiseMult(y.global_vec(), sv_.v, u.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        Form t = A_->domain()->zeros();
        DECLIB_PETSC(VecPointwiseMult(t.global_vec(), sv_.v, y.global_vec()));
        Form u = A_->range()->zeros();
        A_->apply(t, u);
        DECLIB_PETSC(VecPointwiseMult(x.global_vec(), sw_.v, u.global_vec()));
    }
    // A up to the sign of the pairings, <x, y> = (-1)^{k (n - k)} <y, x> for a k-form x.
    OpPtr pairing_adjoint() const override
    {
        const auto odd = [](const FormSpace& V) {
            const int n = V.manifold().dimension() - (V.is_boundary() ? 1 : 0), k = V.type().degree;
            return k * (n - k) % 2 != 0;
        };
        return odd(*A_->domain()) == odd(*A_->range()) ? A_ : Scalar(-1) * A_;
    }
    Mat assemble(MatType type) const override
    {
        Mat t = A_->assemble_transpose(type);
        DECLIB_PETSC(MatDiagonalScale(t, sv_.v, sw_.v));
        return t;
    }
    Mat assemble_transpose(MatType type) const override
    {
        // (S_V A^T S_W)^T = S_W A S_V.
        Mat t = A_->assemble(type);
        DECLIB_PETSC(MatDiagonalScale(t, sw_.v, sv_.v));
        return t;
    }
    bool is_diagonal() const noexcept override { return A_->is_diagonal(); }
    PetscObjectState cache_key() const override { return A_->cache_key(); }
    std::string name() const override { return A_->name() + "^dagger"; }
    // S_V A^T S_W x and its transpose S_W A S_V y, of A's lowered nodes.
    std::optional<Expr> lower(const Coefficients& c, const Expr& x) const override
    {
        auto r = detail::lower_operator_transpose(A_, c, signed_node(x, A_->range(), sw_.v));
        if (!r) return std::nullopt;
        return signed_node(*r, range_, sv_.v);
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        auto r = detail::lower_operator(A_, c, signed_node(y, A_->domain(), sv_.v));
        if (!r) return std::nullopt;
        return signed_node(*r, domain_, sw_.v);
    }

private:
    OpPtr A_;
    SpacePtr domain_, range_;
    VecHolder sv_, sw_;
};

class Inverse final : public LinearOperator {
public:
    Inverse(OpPtr A, KSPOptions options) : A_(std::move(A)), options_(std::move(options))
    {
        if (A_->domain()->global_size() != A_->range()->global_size())
            throw TypeError("inverse: operator " + A_->name() + " is not square");
        if (A_->is_diagonal()) {
            diagonal_ = true;
            return;
        }
        // Matrix-free operator with an assembled preconditioner or an
        // approximate inverse, or the
        // assembled operator; one KSP code path through LinearSolver.
        auto problem = LinearProblem::create(A_, A_->range()->zeros());
        if (options_.preconditioner) problem->set_preconditioner(options_.preconditioner);
        if (options_.approximate_inverse) {
            if (options_.preconditioner || !options_.pc_type.empty())
                throw TypeError("inverse: KSPOptions::approximate_inverse excludes preconditioner and pc_type");
            problem->set_approximate_inverse(options_.approximate_inverse);
        }
        LinearSolverOptions o;
        o.prefix = options_.prefix;
        o.rtol = options_.rtol;
        o.matrix_free = options_.preconditioner || options_.approximate_inverse;
        o.strategy = SolverStrategy::Krylov;
        o.essential_conditions = false;
        // A diagonal preconditioner is applied exactly by Jacobi (an
        // incomplete factorization of a diagonal matrix costs far more).
        if (options_.preconditioner && options_.preconditioner->is_diagonal()) o.pc_type = PCJACOBI;
        if (!options_.pc_type.empty()) o.pc_type = options_.pc_type;
        o.ksp_type = options_.ksp_type;
        solver_ = std::make_unique<LinearSolver>(PetscObjectComm(reinterpret_cast<PetscObject>(A_->domain()->dm())), o);
        solver_->set_problem(std::move(problem));
    }
    const SpacePtr& domain() const noexcept override { return A_->range(); }
    const SpacePtr& range() const noexcept override { return A_->domain(); }
    void apply(const Form& x, Form& y) const override
    {
        if (diagonal_) {
            DECLIB_PETSC(VecPointwiseMult(y.global_vec(), reciprocal(), x.global_vec()));
            return;
        }
        run([&] { (void)solver_->solve(x, y); });
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        if (diagonal_) {
            apply(y, x);
            return;
        }
        run([&] { (void)solver_->solve_transpose(y, x); });
    }
    OpPtr pairing_adjoint() const override { return inverse(A_->pairing_adjoint(), options_); }
    Mat assemble(MatType type) const override
    {
        if (!diagonal_) throw Error("inverse(" + A_->name() + ") is dense and cannot be assembled");
        MatHolder a(A_->assemble(type));
        DECLIB_PETSC(MatZeroEntries(a.m));
        DECLIB_PETSC(MatDiagonalSet(a.m, reciprocal(), INSERT_VALUES));
        return a.release();
    }
    bool is_diagonal() const noexcept override { return A_->is_diagonal(); }
    PetscObjectState cache_key() const override { return A_->cache_key(); }
    std::string name() const override { return "inverse(" + A_->name() + ")"; }
    // The inverse of a diagonal operator with fixed coefficients (cache_key()
    // zero, as the diagonal Hodge star): the reciprocal diagonal times x.
    bool lower(ir::NodeBuilder& b) const override
    {
        if (!diagonal_ || A_->cache_key() != 0) return false;
        return ir::lower_diagonal(b, reciprocal(), "reciprocal diagonal of " + A_->name());
    }

private:
    // The reciprocal diagonal, recomputed when the operator's coefficients
    // change (a Jacobian at a new Newton iterate).
    Vec reciprocal() const
    {
        const PetscObjectState key = A_->cache_key();
        if (!diag_.v || key != key_) {
            VecDestroy(&diag_.v);
            diag_.v = diagonal_of(*A_);
            DECLIB_PETSC(VecReciprocal(diag_.v));
            key_ = key;
        }
        return diag_.v;
    }

    // Divergence errors name the inverse.
    template <class F>
    void run(F&& f) const
    {
        try {
            f();
        } catch (const PetscException&) {
            throw;
        } catch (const Error& e) {
            throw Error("inverse(" + A_->name() + "): " + e.what());
        }
    }

    OpPtr A_;
    KSPOptions options_;
    bool diagonal_ = false;
    mutable VecHolder diag_;
    mutable PetscObjectState key_ = 0;
    std::unique_ptr<LinearSolver> solver_;
};

} // namespace

// ---------------------------------------------------------------- base class

LinearOperator::~LinearOperator() { MatDestroy(&cached_); }

namespace {

// The defaults of the form and multi-form methods call each other; an
// operator that overrides neither would recurse. Each default marks the
// operator while it runs and fails when it is entered again.
thread_local const void* active_space = nullptr;
thread_local const void* active_apply = nullptr;

class Reentry {
public:
    Reentry(const void*& slot, const LinearOperator* op, const char* what) : slot_(slot), prev_(slot)
    {
        if (slot == op)
            throw Error("LinearOperator " + op->name() + ": override " + what + " for forms or for multi-forms");
        slot_ = op;
    }
    ~Reentry() { slot_ = prev_; }
    Reentry(const Reentry&) = delete;
    Reentry& operator=(const Reentry&) = delete;

private:
    const void*& slot_;
    const void* prev_;
};

const SpacePtr& no_space()
{
    static const SpacePtr none;
    return none;
}

void require_one(const LinearOperator& op, const char* what)
{
    if (op.rows() != 1 || op.cols() != 1)
        throw TypeError(std::string("LinearOperator::") + what + ": " + op.name() + " acts on multi-forms of " +
                        std::to_string(op.cols()) + " components; pass multi-forms");
}

MultiForm view(const MultiSpacePtr& W, const Form& x) { return MultiForm::view_of(W, x.global_vec()); }

// A block operator, or an operator that acts on several forms.
bool is_block(const OpPtr& A) { return dynamic_cast<const MultiOperator*>(A.get()) || !A->domain() || !A->range(); }

} // namespace

const SpacePtr& LinearOperator::domain() const
{
    Reentry guard(active_space, this, "domain()");
    const auto& D = domains();
    return D->size() == 1 ? D->component(0) : no_space();
}

const SpacePtr& LinearOperator::range() const
{
    Reentry guard(active_space, this, "range()");
    const auto& R = ranges();
    return R->size() == 1 ? R->component(0) : no_space();
}

const MultiSpacePtr& LinearOperator::domains() const
{
    if (!domains_) {
        Reentry guard(active_space, this, "domains()");
        domains_ = MultiFormSpace::create({domain()});
    }
    return domains_;
}

const MultiSpacePtr& LinearOperator::ranges() const
{
    if (!ranges_) {
        Reentry guard(active_space, this, "ranges()");
        ranges_ = MultiFormSpace::create({range()});
    }
    return ranges_;
}

OpPtr LinearOperator::block(std::size_t i, std::size_t j) const
{
    if (i != 0 || j != 0)
        throw Error(name() + ": no block (" + std::to_string(i) + ", " + std::to_string(j) + ")");
    // Itself, shared when it is owned by a shared pointer.
    if (auto self = weak_from_this().lock()) return self;
    return OpPtr(OpPtr(), this);
}

void LinearOperator::apply(const Form& x, Form& y) const
{
    Reentry guard(active_apply, this, "apply()");
    require_one(*this, "apply");
    MultiForm yv = view(ranges(), y);
    apply(view(domains(), x), yv);
}

void LinearOperator::apply(const MultiForm& x, MultiForm& y) const
{
    Reentry guard(active_apply, this, "apply()");
    require_one(*this, "apply");
    if (!x.space().same_type_as(*domains()) || !y.space().same_type_as(*ranges()))
        throw TypeError(name() + ": multi-forms do not match the domain and range");
    apply(x[0], y[0]);
}

void LinearOperator::apply_transpose(const MultiForm& y, MultiForm& x) const
{
    require_one(*this, "apply_transpose");
    if (!x.space().same_type_as(*domains()) || !y.space().same_type_as(*ranges()))
        throw TypeError(name() + ": multi-forms do not match the domain and range");
    apply_transpose(y[0], x[0]);
}

MultiForm LinearOperator::operator()(const MultiForm& x) const
{
    MultiForm y(ranges());
    apply(x, y);
    return y;
}

void LinearOperator::apply_add(const Form& x, Form& y, Scalar a) const
{
    Form& t = fresh(add_tmp_, range());
    apply(x, t);
    y.axpy(a, t);
}

void LinearOperator::apply_transpose(const Form& y, Form& x) const
{
    x.clear_data();
    DECLIB_PETSC(MatMultTranspose(cached_matrix(), y.global_vec(), x.global_vec()));
}

Form LinearOperator::operator()(const Form& x) const
{
    require_one(*this, "operator()");
    Form y = range()->zeros();
    check_args(x, y);
    apply(x, y);
    return y;
}

OpPtr LinearOperator::pairing_adjoint() const { return std::make_shared<const PairingAdjoint>(shared_from_this()); }

Mat LinearOperator::shell() const
{
    const Form x = domain()->zeros();
    const Form y = range()->zeros();
    PetscInt m, n, M, N;
    DECLIB_PETSC(VecGetLocalSize(y.global_vec(), &m));
    DECLIB_PETSC(VecGetLocalSize(x.global_vec(), &n));
    DECLIB_PETSC(VecGetSize(y.global_vec(), &M));
    DECLIB_PETSC(VecGetSize(x.global_vec(), &N));
    auto* ctx = new ShellContext{shared_from_this()};
    Mat A;
    PetscErrorCode ierr = MatCreateShell(PetscObjectComm(reinterpret_cast<PetscObject>(x.global_vec())), m, n, M, N,
                                         ctx, &A);
    if (ierr) {
        delete ctx;
        detail::throw_petsc(ierr, "MatCreateShell", __FILE__, __LINE__);
    }
    DECLIB_PETSC(MatShellSetContextDestroy(A, shell_destroy));
    DECLIB_PETSC(MatShellSetOperation(A, MATOP_MULT, reinterpret_cast<void (*)(void)>(shell_mult)));
    DECLIB_PETSC(
        MatShellSetOperation(A, MATOP_MULT_TRANSPOSE, reinterpret_cast<void (*)(void)>(shell_mult_transpose)));
    DECLIB_PETSC(MatShellSetVecType(A, VECKOKKOS));
    return A;
}

Mat LinearOperator::assemble(MatType type) const
{
    // Generic fallback: probe the shell column by column. Computing straight
    // into `type` matters: converting an MPIAIJ result to MPIAIJKOKKOS leaves
    // its diagonal block a plain SEQAIJ (PETSc 3.22), which breaks block
    // Jacobi on Kokkos vectors.
    MatHolder s(shell());
    Mat A;
    DECLIB_PETSC(MatComputeOperator(s.m, type, &A));
    return A;
}

void LinearOperator::assemble_into(Mat A) const
{
    if (!A) throw Error(name() + ": assemble_into needs a matrix");
    MatType type;
    DECLIB_PETSC(MatGetType(A, &type));
    MatHolder B(assemble(type));
    PetscInt m, n, M, N;
    DECLIB_PETSC(MatGetSize(A, &m, &n));
    DECLIB_PETSC(MatGetSize(B.m, &M, &N));
    if (m != M || n != N)
        throw Error(name() + ": assemble_into got a " + std::to_string(m) + " x " + std::to_string(n) +
                    " matrix, expected " + std::to_string(M) + " x " + std::to_string(N));
    // The new pattern may differ from the old one (an upwind side that
    // flipped); let the copy add entries instead of failing.
    copy_values(B.m, A);
}

Mat LinearOperator::assemble_transpose(MatType type) const
{
    MatHolder a(assemble(type));
    Mat t;
    DECLIB_PETSC(MatTranspose(a.m, MAT_INITIAL_MATRIX, &t));
    return convert(t, type);
}

std::string LinearOperator::name() const { return "LinearOperator"; }

Mat LinearOperator::cached_matrix() const
{
    const PetscObjectState key = cache_key();
    if (cached_ && key != cached_key_) DECLIB_PETSC(MatDestroy(&cached_));
    if (!cached_) {
        cached_ = assemble(MATAIJKOKKOS);
        cached_key_ = key;
    }
    return cached_;
}

void LinearOperator::check_args(const Form& x, const Form& y) const
{
    if (!x.space().same_type_as(*domain()))
        throw TypeError(name() + ": input is a " + to_string(x.type()) + ", expected a " +
                        to_string(domain()->type()));
    if (!y.space().same_type_as(*range()))
        throw TypeError(name() + ": output is a " + to_string(y.type()) + ", expected a " +
                        to_string(range()->type()));
}

detail::OwnStatements& LinearOperator::own_statements() const
{
    if (!own_statements_) own_statements_ = std::make_shared<detail::OwnStatements>();
    return *own_statements_;
}

void LinearOperator::apply_statements(const Form& x, Form& y) const { own_statements().run(*this, false, x, y); }

void LinearOperator::apply_statements_transpose(const Form& y, Form& x) const
{
    // Statements without a data part leave that of the result as it is.
    if (!reads_boundary_data()) x.clear_data();
    own_statements().run(*this, true, y, x);
}

Mat LinearOperator::assemble_statements(MatType type) const { return own_statements().assemble(*this, type); }

// ---------------------------------------------------------------- algebra

OpPtr operator*(OpPtr A, OpPtr B)
{
    if (!A || !B) throw Error("operator*: null operator");
    if (is_block(A) || is_block(B)) return MultiOperator::from(std::move(A)) * MultiOperator::from(std::move(B));
    return std::make_shared<const Compose>(std::move(A), std::move(B));
}

OpPtr operator+(OpPtr A, OpPtr B)
{
    if (!A || !B) throw Error("operator+: null operator");
    if (is_block(A) || is_block(B)) return MultiOperator::from(std::move(A)) + MultiOperator::from(std::move(B));
    return std::make_shared<const Combination>(Scalar(1), std::move(A), Scalar(1), std::move(B));
}

OpPtr operator-(OpPtr A, OpPtr B)
{
    if (!A || !B) throw Error("operator-: null operator");
    if (is_block(A) || is_block(B)) return MultiOperator::from(std::move(A)) - MultiOperator::from(std::move(B));
    return std::make_shared<const Combination>(Scalar(1), std::move(A), Scalar(-1), std::move(B));
}

OpPtr operator*(Scalar a, OpPtr A)
{
    if (!A) throw Error("operator*: null operator");
    if (is_block(A)) return a * MultiOperator::from(std::move(A));
    return std::make_shared<const Scaled>(a, std::move(A));
}

OpPtr inverse(OpPtr A, KSPOptions options)
{
    if (!A) throw Error("inverse: null operator");
    if (is_block(A)) {
        const MultiOpPtr M = MultiOperator::from(std::move(A));
        if (M->rows() != 1 || M->cols() != 1)
            throw TypeError("inverse: " + M->name() + " is a block operator; solve with a LinearSolver");
        return inverse(M->as_operator(), std::move(options));
    }
    return std::make_shared<const Inverse>(std::move(A), std::move(options));
}

namespace {

class Diagonal final : public LinearOperator {
public:
    explicit Diagonal(Form d) : d_(std::move(d)) {}
    const SpacePtr& domain() const noexcept override { return d_.space_ptr(); }
    const SpacePtr& range() const noexcept override { return d_.space_ptr(); }
    void apply(const Form& x, Form& y) const override
    {
        DECLIB_PETSC(VecPointwiseMult(y.global_vec(), d_.global_vec(), x.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override { apply(y, x); }
    Mat assemble(MatType type) const override { return detail::assemble_diagonal(d_.global_vec(), type); }
    Mat assemble_transpose(MatType type) const override { return assemble(type); }
    bool is_diagonal() const noexcept override { return true; }
    std::string name() const override { return "diag"; }
    // d .* x, d read from the held form when the kernel runs.
    bool lower(ir::NodeBuilder& b) const override { return ir::lower_diagonal(b, d_.global_vec(), "diagonal"); }

private:
    Form d_;
};

} // namespace

namespace detail {

Mat assemble_diagonal(Vec d, MatType type)
{
    PetscInt lo, hi;
    DECLIB_PETSC(VecGetOwnershipRange(d, &lo, &hi));
    std::vector<PetscInt> idx(static_cast<std::size_t>(hi - lo));
    for (PetscInt i = lo; i < hi; ++i) idx[static_cast<std::size_t>(i - lo)] = i;
    std::vector<PetscScalar> vals(idx.size());
    const PetscScalar* a;
    DECLIB_PETSC(VecGetArrayRead(d, &a));
    for (std::size_t i = 0; i < vals.size(); ++i) vals[i] = a[i];
    DECLIB_PETSC(VecRestoreArrayRead(d, &a));
    Mat A;
    DECLIB_PETSC(MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(d)), &A));
    DECLIB_PETSC(MatSetSizes(A, hi - lo, hi - lo, PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(idx.size()), idx.data(), idx.data()));
    DECLIB_PETSC(MatSetValuesCOO(A, vals.data(), INSERT_VALUES));
    return A;
}

} // namespace detail

OpPtr diagonal(Form d) { return std::make_shared<const Diagonal>(std::move(d)); }

OpPtr identity(SpacePtr space)
{
    if (!space) throw Error("identity: null space");
    return std::make_shared<const Identity>(std::move(space));
}

OpPtr layout_identity(SpacePtr from, SpacePtr to)
{
    if (!from || !to) throw Error("layout_identity: null space");
    // Every rank decides alike: a local mismatch on one rank fails on all.
    int differ = from->local_size() != to->local_size() ? 1 : 0;
    {
        const Form f = from->zeros();
        DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &differ, 1, MPI_INT, MPI_MAX,
                                 PetscObjectComm(reinterpret_cast<PetscObject>(f.global_vec()))));
    }
    if (from->global_size() != to->global_size() || differ)
        throw TypeError("layout_identity: a " + to_string(from->type()) + " (" + std::to_string(from->global_size()) +
                        " values, " + std::to_string(from->local_size()) + " here) and a " + to_string(to->type()) +
                        " (" + std::to_string(to->global_size()) + " values, " + std::to_string(to->local_size()) +
                        " here) do not share a layout");
    return std::make_shared<const LayoutIdentity>(std::move(from), std::move(to));
}

OpPtr fiber_map(SpacePtr from, SpacePtr to, std::vector<Scalar> matrix)
{
    if (!from || !to) throw Error("fiber_map: null space");
    const int cols = from->type().bundle.rank(), rows = to->type().bundle.rank();
    if (matrix.size() != static_cast<std::size_t>(rows * cols))
        throw TypeError("fiber_map: a map from fiber rank " + std::to_string(cols) + " to fiber rank " +
                        std::to_string(rows) + " needs " + std::to_string(rows * cols) + " matrix entries, not " +
                        std::to_string(matrix.size()));
    // Every rank decides alike: a local mismatch on one rank fails on all.
    int differ = from->local_size() / static_cast<std::size_t>(cols) != to->local_size() / static_cast<std::size_t>(rows)
                     ? 1
                     : 0;
    {
        const Form f = from->zeros();
        DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &differ, 1, MPI_INT, MPI_MAX,
                                 PetscObjectComm(reinterpret_cast<PetscObject>(f.global_vec()))));
    }
    if (from->global_size() / cols != to->global_size() / rows || differ)
        throw TypeError("fiber_map: a " + to_string(from->type()) + " and a " + to_string(to->type()) +
                        " do not have the same cells");
    return std::make_shared<const FiberMap>(std::move(from), std::move(to), std::move(matrix), rows, cols);
}

OpPtr transpose(OpPtr A)
{
    if (!A) throw Error("transpose: null operator");
    if (is_block(A)) return transpose(MultiOperator::from(std::move(A)));
    return std::make_shared<const Transposed>(std::move(A));
}

bool LinearOperator::lower(ir::NodeBuilder& b) const
{
    if (const OpPtr f = forwarded()) return f->lower(b);
    if (const auto* L = dynamic_cast<const detail::Lowerable*>(this)) return detail::lower_lowerable(*this, *L, b);
    return false;
}

std::shared_ptr<const ComposedOperator> LinearOperator::kernel_chain(bool transpose) const
{
    if (const OpPtr f = forwarded()) return f->kernel_chain(transpose);
    return nullptr;
}

bool LinearOperator::lower_transpose(ir::NodeBuilder& b) const
{
    if (const OpPtr f = forwarded()) return f->lower_transpose(b);
    if (const auto* L = dynamic_cast<const detail::Lowerable*>(this)) return detail::lower_lowerable(*this, *L, b, true);
    return false;
}

} // namespace declib
