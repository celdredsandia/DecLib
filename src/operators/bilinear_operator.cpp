#include "declib/operators/bilinear_operator.hpp"

#include <petscmat.h>
#include <algorithm>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/operators/multi_operator.hpp"
#include "detail/petsc.hpp"

namespace declib {

namespace {

// b -> B(a, b) or a -> B(a, b), with the other argument held by reference.
class FixedArgument final : public LinearOperator {
public:
    FixedArgument(BilinearPtr B, const Form& fixed, bool left) : B_(std::move(B)), fixed_(&fixed), left_(left)
    {
        const SpacePtr& want = left_ ? B_->left() : B_->right();
        if (!fixed.space().same_type_as(*want))
            throw TypeError(B_->name() + ": fixed argument is a " + to_string(fixed.type()) + ", expected a " +
                            to_string(want->type()));
    }
    const SpacePtr& domain() const noexcept override { return left_ ? B_->right() : B_->left(); }
    const SpacePtr& range() const noexcept override { return B_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        if (left_)
            B_->apply(*fixed_, x, y);
        else
            B_->apply(x, *fixed_, y);
    }
    bool reads_boundary_data() const noexcept override { return B_->reads_data(left_ ? 1 : 0); }
    bool reads_exterior_values() const noexcept override { return B_->reads_data(left_ ? 1 : 0); }
    bool writes_boundary_data() const noexcept override { return B_->writes_data(); }
    bool writes_exterior_values() const noexcept override { return B_->writes_data(); }
    std::string name() const override
    {
        return left_ ? B_->name() + "(fixed, .)" : B_->name() + "(., fixed)";
    }

protected:
    PetscObjectState cache_key() const override { return fixed_->state(); }

private:
    BilinearPtr B_;
    const Form* fixed_;
    bool left_;
};

} // namespace

void BilinearOperator::apply_add(const Form& a, const Form& b, Form& c, Scalar s) const
{
    Form t = range()->zeros();
    apply(a, b, t);
    c.axpy(s, t);
}

Form BilinearOperator::operator()(const Form& a, const Form& b) const
{
    if (!a.space().same_type_as(*left()))
        throw TypeError(name() + ": first argument is a " + to_string(a.type()) + ", expected a " +
                        to_string(left()->type()));
    if (!b.space().same_type_as(*right()))
        throw TypeError(name() + ": second argument is a " + to_string(b.type()) + ", expected a " +
                        to_string(right()->type()));
    Form c = range()->zeros();
    apply(a, b, c);
    return c;
}

OpPtr BilinearOperator::fix_left(const Form& a) const
{
    return std::make_shared<const FixedArgument>(shared_from_this(), a, true);
}

OpPtr BilinearOperator::fix_right(const Form& b) const
{
    return std::make_shared<const FixedArgument>(shared_from_this(), b, false);
}

OpPtr BilinearOperator::exact_jacobian_left(const Form& /*a*/, const Form& b) const
{
    if (!is_linear_in_left())
        throw TypeError(name() + "::exact_jacobian_left: not linear in the first argument, and no exact derivative "
                                 "is available");
    return fix_right(b);
}

OpPtr BilinearOperator::exact_jacobian_right(const Form& a, const Form& /*b*/) const
{
    if (!is_linear_in_right())
        throw TypeError(name() + "::exact_jacobian_right: not linear in the second argument, and no exact "
                                 "derivative is available");
    return fix_left(a);
}

OpPtr BilinearOperator::approximate_jacobian_left(const Form& /*a*/, const Form& b) const
{
    return is_linear_in_left() ? fix_right(b) : nullptr;
}

OpPtr BilinearOperator::approximate_jacobian_right(const Form& a, const Form& /*b*/) const
{
    return is_linear_in_right() ? fix_left(a) : nullptr;
}

OpPtr BilinearOperator::piecewise_jacobian_left(const Form& a, const Form& b) const
{
    if (!has_exact_jacobian_left())
        throw TypeError(name() + "::piecewise_jacobian_left: no exact derivative and no derivative of the active "
                                 "branch in the first argument");
    return exact_jacobian_left(a, b);
}

OpPtr BilinearOperator::piecewise_jacobian_right(const Form& a, const Form& b) const
{
    if (!has_exact_jacobian_right())
        throw TypeError(name() + "::piecewise_jacobian_right: no exact derivative and no derivative of the active "
                                 "branch in the second argument");
    return exact_jacobian_right(a, b);
}

DerivativeQuality BilinearOperator::differentiability(int argument, int order) const noexcept
{
    if (argument != 0 && argument != 1) return DerivativeQuality::None;
    if (order <= 0) return DerivativeQuality::Exact;
    if (order == 1)
        return argument == 0 ? quality_of(has_exact_jacobian_left(), has_piecewise_jacobian_left(),
                                          has_approximate_jacobian_left())
                             : quality_of(has_exact_jacobian_right(), has_piecewise_jacobian_right(),
                                          has_approximate_jacobian_right());
    if (is_linear_in_left() && is_linear_in_right()) return DerivativeQuality::Exact;
    if (order > 2 || !has_second_derivative(argument, argument) || !has_second_derivative(0, 1))
        return DerivativeQuality::None;
    const DerivativeQuality q = weakest(differentiability(0, 1), differentiability(1, 1));
    return q == DerivativeQuality::Exact || q == DerivativeQuality::Piecewise ? q : DerivativeQuality::None;
}

bool BilinearOperator::has_second_derivative(int s, int t) const noexcept
{
    return (s == 0 || s == 1) && (t == 0 || t == 1) && is_linear_in_left() && is_linear_in_right();
}

void BilinearOperator::apply_second_derivative(int s, int t, const Form& a, const Form& b, const Form& v,
                                               const Form& u, Form& y) const
{
    if (!has_second_derivative(s, t))
        throw TypeError(name() + "::apply_second_derivative: no second derivative in arguments " + std::to_string(s) +
                        " and " + std::to_string(t));
    (void)a;
    (void)b;
    if (s == t) y.fill(0);
    else if (s == 0) apply(v, u, y);
    else apply(u, v, y);
}

void BilinearOperator::apply_second_derivative_transpose(int s, int t, const Form& a, const Form& b, const Form& v,
                                                         const Form& w, Form& z) const
{
    if (!has_second_derivative(s, t))
        throw TypeError(name() + "::apply_second_derivative_transpose: no second derivative in arguments " +
                        std::to_string(s) + " and " + std::to_string(t));
    (void)a;
    (void)b;
    if (s == t) z.fill(0);
    else if (s == 0) fix_left(v)->apply_transpose(w, z); // u -> B(v, u)
    else fix_right(v)->apply_transpose(w, z);            // u -> B(u, v)
}

namespace {

void check_point(const BilinearOperator& B, const Form& a, const Form& b, const char* what)
{
    if (!a.space().same_type_as(*B.left()))
        throw TypeError(B.name() + "::" + what + ": first argument is a " + to_string(a.type()) + ", expected a " +
                        to_string(B.left()->type()));
    if (!b.space().same_type_as(*B.right()))
        throw TypeError(B.name() + "::" + what + ": second argument is a " + to_string(b.type()) + ", expected a " +
                        to_string(B.right()->type()));
}

MultiOpPtr jacobian_blocks(const BilinearOperator& B, OpPtr da, OpPtr db)
{
    auto domain = MultiFormSpace::create({B.left(), B.right()}, {"left", "right"});
    auto range = MultiFormSpace::create({B.range()});
    return MultiOperator::create({{std::move(da), std::move(db)}}, std::move(domain), std::move(range));
}

} // namespace

MultiOpPtr BilinearOperator::jacobian(const Form& a, const Form& b) const
{
    check_point(*this, a, b, "jacobian");
    if (!has_exact_jacobian_left())
        throw TypeError(name() + "::jacobian: the exact derivative in the first argument is not available; use "
                                 "approximate_jacobian()");
    if (!has_exact_jacobian_right())
        throw TypeError(name() + "::jacobian: the exact derivative in the second argument is not available; use "
                                 "approximate_jacobian()");
    return jacobian_blocks(*this, exact_jacobian_left(a, b), exact_jacobian_right(a, b));
}

MultiOpPtr BilinearOperator::approximate_jacobian(const Form& a, const Form& b) const
{
    check_point(*this, a, b, "approximate_jacobian");
    return jacobian_blocks(*this, approximate_jacobian_left(a, b), approximate_jacobian_right(a, b));
}

MultiOpPtr BilinearOperator::piecewise_jacobian(const Form& a, const Form& b) const
{
    check_point(*this, a, b, "piecewise_jacobian");
    return jacobian_blocks(*this, piecewise_jacobian_left(a, b), piecewise_jacobian_right(a, b));
}

std::string BilinearOperator::name() const { return "BilinearOperator"; }

namespace {

// T(p, w) = B(., p)^T w (first) or B(p, .)^T w (second).
class TransposedBilinear final : public BilinearOperator {
public:
    TransposedBilinear(BilinearPtr B, bool first) : B_(std::move(B)), first_(first) {}
    const SpacePtr& left() const noexcept override { return first_ ? B_->right() : B_->left(); }
    const SpacePtr& right() const noexcept override { return B_->range(); }
    const SpacePtr& range() const noexcept override { return first_ ? B_->left() : B_->right(); }
    void apply(const Form& p, const Form& w, Form& out) const override { fixed(p)->apply_transpose(w, out); }
    // The transpose of a product that reads or writes data reads and writes data.
    bool reads_data(int) const noexcept override { return touches(); }
    bool writes_data() const noexcept override { return touches(); }
    OpPtr fix_left(const Form& p) const override { return transpose(fixed(p)); }
    OpPtr fix_right(const Form& w) const override;
    bool is_linear_in_left() const noexcept override
    {
        return first_ ? B_->is_linear_in_right() : B_->is_linear_in_left();
    }
    bool is_linear_in_right() const noexcept override { return true; }
    std::string name() const override { return B_->name() + (first_ ? "^T(left)" : "^T(right)"); }

    // The operator whose transpose T(p, .) is.
    OpPtr fixed(const Form& p) const { return first_ ? B_->fix_right(p) : B_->fix_left(p); }
    // The operator z -> B(z, .) (first) or B(., z) (second), whose transpose
    // applied to w is the transpose of p -> T(p, w) at z.
    OpPtr other(const Form& z) const { return first_ ? B_->fix_left(z) : B_->fix_right(z); }
    const BilinearPtr& base() const noexcept { return B_; }
    bool first() const noexcept { return first_; }

private:
    bool touches() const noexcept { return B_->reads_data(0) || B_->reads_data(1) || B_->writes_data(); }

    BilinearPtr B_;
    bool first_;
};

// A form of `space` with values in [1, 2]: probes whose products do not cancel.
Form positive_probe(const SpacePtr& space, unsigned long seed)
{
    Form f = space->zeros();
    PetscRandom r;
    DECLIB_PETSC(PetscRandomCreate(PetscObjectComm(reinterpret_cast<PetscObject>(f.global_vec())), &r));
    DECLIB_PETSC(PetscRandomSetInterval(r, 1, 2));
    DECLIB_PETSC(PetscRandomSetSeed(r, seed));
    DECLIB_PETSC(PetscRandomSeed(r));
    DECLIB_PETSC(VecSetRandom(f.global_vec(), r));
    DECLIB_PETSC(PetscRandomDestroy(&r));
    return f;
}

// The matrix of the linear operator `op` whose nonzeros lie in the pattern
// of `pattern` (an AIJ matrix, range x domain): columns that share no row
// get one color (a coloring of P^T P), and each color costs one
// application of op to the sum of its unit vectors, whose result holds the
// entries of those columns exactly.
Mat assemble_in_pattern(const LinearOperator& op, Mat pattern, MatType type)
{
    const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(pattern));
    Form in = op.domain()->zeros(), out = op.range()->zeros();
    PetscInt clo, chi;
    DECLIB_PETSC(VecGetOwnershipRange(in.global_vec(), &clo, &chi));
    // Colors of the owned columns.
    std::vector<int> own_color(static_cast<std::size_t>(chi - clo), 0);
    {
        Mat C;
        DECLIB_PETSC(MatTransposeMatMult(pattern, pattern, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &C));
        MatColoring mc;
        ISColoring iscoloring;
        DECLIB_PETSC(MatColoringCreate(C, &mc));
        DECLIB_PETSC(MatColoringSetDistance(mc, 1));
        DECLIB_PETSC(MatColoringSetType(mc, MATCOLORINGGREEDY));
        DECLIB_PETSC(MatColoringApply(mc, &iscoloring));
        DECLIB_PETSC(MatColoringDestroy(&mc));
        PetscInt nlocal = 0, ncolors = 0;
        const ISColoringValue* colors = nullptr;
        DECLIB_PETSC(ISColoringGetColors(iscoloring, &nlocal, &ncolors, &colors));
        for (PetscInt j = 0; j < std::min<PetscInt>(nlocal, chi - clo); ++j)
            own_color[static_cast<std::size_t>(j)] = static_cast<int>(colors[j]);
        DECLIB_PETSC(ISColoringDestroy(&iscoloring));
        DECLIB_PETSC(MatDestroy(&C));
    }
    int maxc = 0;
    for (int c : own_color) maxc = std::max(maxc, c + 1);
    DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &maxc, 1, MPI_INT, MPI_MAX, comm));

    // The pattern's owned rows, and the colors of every column they reference.
    PetscInt lo, hi, m, n;
    DECLIB_PETSC(MatGetOwnershipRange(pattern, &lo, &hi));
    DECLIB_PETSC(MatGetLocalSize(pattern, &m, &n));
    std::vector<PetscInt> rows, cols;
    for (PetscInt r = lo; r < hi; ++r) {
        PetscInt nc;
        const PetscInt* c;
        DECLIB_PETSC(MatGetRow(pattern, r, &nc, &c, nullptr));
        for (PetscInt k = 0; k < nc; ++k) {
            rows.push_back(r);
            cols.push_back(c[k]);
        }
        DECLIB_PETSC(MatRestoreRow(pattern, r, &nc, &c, nullptr));
    }
    std::vector<int> col_color(cols.size());
    {
        Vec cv, gathered;
        DECLIB_PETSC(VecCreateMPI(comm, chi - clo, PETSC_DETERMINE, &cv));
        PetscScalar* a;
        DECLIB_PETSC(VecGetArray(cv, &a));
        for (std::size_t j = 0; j < own_color.size(); ++j) a[j] = own_color[j];
        DECLIB_PETSC(VecRestoreArray(cv, &a));
        IS is;
        DECLIB_PETSC(ISCreateGeneral(PETSC_COMM_SELF, static_cast<PetscInt>(cols.size()), cols.data(),
                                     PETSC_USE_POINTER, &is));
        DECLIB_PETSC(VecCreateSeq(PETSC_COMM_SELF, static_cast<PetscInt>(cols.size()), &gathered));
        VecScatter sc;
        DECLIB_PETSC(VecScatterCreate(cv, is, gathered, nullptr, &sc));
        DECLIB_PETSC(VecScatterBegin(sc, cv, gathered, INSERT_VALUES, SCATTER_FORWARD));
        DECLIB_PETSC(VecScatterEnd(sc, cv, gathered, INSERT_VALUES, SCATTER_FORWARD));
        const PetscScalar* g;
        DECLIB_PETSC(VecGetArrayRead(gathered, &g));
        for (std::size_t k = 0; k < cols.size(); ++k) col_color[k] = static_cast<int>(PetscRealPart(g[k]));
        DECLIB_PETSC(VecRestoreArrayRead(gathered, &g));
        DECLIB_PETSC(VecScatterDestroy(&sc));
        DECLIB_PETSC(VecDestroy(&gathered));
        DECLIB_PETSC(ISDestroy(&is));
        DECLIB_PETSC(VecDestroy(&cv));
    }

    // One probe per color.
    std::vector<PetscScalar> vals(cols.size(), 0);
    for (int c = 0; c < maxc; ++c) {
        {
            PetscScalar* a;
            DECLIB_PETSC(VecGetArray(in.global_vec(), &a));
            for (std::size_t j = 0; j < own_color.size(); ++j) a[j] = own_color[j] == c ? 1 : 0;
            DECLIB_PETSC(VecRestoreArray(in.global_vec(), &a));
        }
        op.apply(in, out);
        const PetscScalar* y;
        DECLIB_PETSC(VecGetArrayRead(out.global_vec(), &y));
        for (std::size_t k = 0; k < cols.size(); ++k)
            if (col_color[k] == c) vals[k] = y[rows[k] - lo];
        DECLIB_PETSC(VecRestoreArrayRead(out.global_vec(), &y));
    }

    Mat A;
    DECLIB_PETSC(MatCreate(comm, &A));
    DECLIB_PETSC(MatSetSizes(A, m, n, PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(rows.size()), rows.data(), cols.data()));
    DECLIB_PETSC(MatSetValuesCOO(A, vals.data(), INSERT_VALUES));
    return A;
}

// p -> T(p, w), w held by reference.
class TransposedFixedWeight final : public LinearOperator {
public:
    TransposedFixedWeight(std::shared_ptr<const TransposedBilinear> T, const Form& w) : T_(std::move(T)), w_(&w)
    {
        if (!w.space().same_type_as(*T_->right()))
            throw TypeError(T_->name() + ": fixed argument is a " + to_string(w.type()) + ", expected a " +
                            to_string(T_->right()->type()));
    }
    const SpacePtr& domain() const noexcept override { return T_->left(); }
    const SpacePtr& range() const noexcept override { return T_->range(); }
    void apply(const Form& p, Form& y) const override { T_->apply(p, *w_, y); }
    bool reads_boundary_data() const noexcept override { return T_->reads_data(0); }
    bool reads_exterior_values() const noexcept override { return T_->reads_data(0); }
    bool writes_boundary_data() const noexcept override { return T_->writes_data(); }
    bool writes_exterior_values() const noexcept override { return T_->writes_data(); }
    void apply_transpose(const Form& z, Form& x) const override
    {
        if (!T_->is_linear_in_left())
            throw TypeError(T_->name() + "::fix_right: not linear in the first argument, no transpose");
        T_->other(z)->apply_transpose(*w_, x);
    }
    std::string name() const override { return T_->name() + "(., fixed)"; }

    // Entries (i, p) where i and p share a cell of B's range: the pattern of
    // A_i^T A_p, with A_i and A_p the operators of B in the arguments of i
    // and p at positive probes (no cancellation); values by coloring.
    Mat assemble(MatType type) const override
    {
        if (!pattern_) {
            const BilinearPtr& B = T_->base();
            const Form ru = positive_probe(B->left(), 17), rv = positive_probe(B->right(), 29);
            const OpPtr Ai = T_->first() ? B->fix_right(rv) : B->fix_left(ru);
            const OpPtr Ap = T_->first() ? B->fix_left(ru) : B->fix_right(rv);
            Mat mi = Ai->assemble(MATAIJ), mp = Ap->assemble(MATAIJ);
            Mat P;
            const PetscErrorCode ierr = MatTransposeMatMult(mi, mp, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &P);
            MatDestroy(&mi);
            MatDestroy(&mp);
            DECLIB_PETSC(ierr);
            pattern_ = std::shared_ptr<std::remove_pointer_t<Mat>>(P, [](Mat m) { MatDestroy(&m); });
        }
        return assemble_in_pattern(*this, pattern_.get(), type);
    }

protected:
    PetscObjectState cache_key() const override { return w_->state(); }

private:
    std::shared_ptr<const TransposedBilinear> T_;
    const Form* w_;
    mutable std::shared_ptr<std::remove_pointer_t<Mat>> pattern_; // AIJ, values overwritten by each assembly
};

OpPtr TransposedBilinear::fix_right(const Form& w) const
{
    return std::make_shared<const TransposedFixedWeight>(
        std::static_pointer_cast<const TransposedBilinear>(shared_from_this()), w);
}

} // namespace

BilinearPtr transpose_left(BilinearPtr B)
{
    if (!B) throw Error("transpose_left: null operator");
    if (!B->is_linear_in_left())
        throw TypeError("transpose_left: " + B->name() + " is not linear in its first argument");
    return std::make_shared<const TransposedBilinear>(std::move(B), true);
}

BilinearPtr transpose_right(BilinearPtr B)
{
    if (!B) throw Error("transpose_right: null operator");
    if (!B->is_linear_in_right())
        throw TypeError("transpose_right: " + B->name() + " is not linear in its second argument");
    return std::make_shared<const TransposedBilinear>(std::move(B), false);
}

} // namespace declib
