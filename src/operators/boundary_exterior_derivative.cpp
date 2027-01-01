// The exterior derivative and the mean of forms on the boundary.

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/forms/boundary_space.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/trace.hpp"
#include "detail/petsc.hpp"
#include "declib/stag/detail/layout.hpp"
#include "ir/builder.hpp"
#include "stag/stencil.hpp"

namespace declib {

namespace {

// d on the domain space V, as an AIJ matrix: componentwise for any bundle.
Mat domain_d(const SpacePtr& V)
{
    if (V->type().bundle.is_trivial()) return ExteriorDerivative::create(V)->assemble(MATAIJ);
    return CovariantExteriorDerivative::create(V)->assemble(MATAIJ);
}

// The incidence of the primal boundary j-cells, D = tr_{j+1} d_j tr_j^T.
// Every face of a boundary cell is a boundary cell, so this is d restricted
// to the primal complex of the boundary, with the domain's signs.
Mat primal_boundary_d(const DiscreteManifold& M, int j, Orientation o, const Bundle& b)
{
    const SpacePtr Vj = M.space(j, o, b);
    const SpacePtr Vk = M.space(j + 1, o, b);
    Mat Tj = Trace::create(Vj)->assemble(MATAIJ);
    Mat Tk = Trace::create(Vk)->assemble(MATAIJ);
    Mat D = domain_d(Vj);
    Mat E = nullptr, TjT = nullptr, R = nullptr;
    PetscErrorCode ierr = MatMatMult(Tk, D, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &E);
    if (!ierr) ierr = MatTranspose(Tj, MAT_INITIAL_MATRIX, &TjT);
    if (!ierr) ierr = MatMatMult(E, TjT, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &R);
    MatDestroy(&Tj);
    MatDestroy(&Tk);
    MatDestroy(&D);
    MatDestroy(&E);
    MatDestroy(&TjT);
    if (ierr) detail::throw_petsc(ierr, "MatMatMult", __FILE__, __LINE__);
    return R;
}

// The rows of d on the boundary cells of dimension j, j + 1, as those of the primal d (a boundary cell has all its faces
// in the boundary); `transposed`, those of its transpose. f(axes of the row, component, terms): the value of each row.
struct IncidenceTerm {
    unsigned axes = 0;
    ir::Offset offset{0, 0, 0};
    Scalar sign = 0;
};
void lower_incidence(ir::NodeBuilder& b, int j, bool transposed,
                     const std::function<ir::Ref(const std::vector<std::pair<Scalar, ir::Ref>>&)>& f)
{
    const int n = b.dimension();
    const ir::Field& out = b.field(b.output());
    const auto op = detail::exterior_derivative_stencil(n, Complex::Primal, j, 1);
    unsigned axes_of[stag::detail::max_strata] = {};
    for (unsigned axes = 0; axes < (1u << n); ++axes) axes_of[stag::detail::stratum_index(axes, n)] = axes;
    std::map<unsigned, std::vector<IncidenceTerm>> rows;
    for (const auto& row : op.rows)
        for (const auto& t : row.terms) {
            const unsigned src = axes_of[t.src];
            if (transposed) rows[src].push_back({row.dst_axes, {-t.off[0], -t.off[1], -t.off[2]}, t.coef});
            else rows[row.dst_axes].push_back({src, {t.off[0], t.off[1], t.off[2]}, t.coef});
        }
    const int ncomp = out.ncomp; // (adding fields moves `out`)
    const unsigned strata = out.strata;
    for (unsigned axes = 0; axes < 8; ++axes)
        for (int c = 0; c < ((strata >> axes) & 1u ? ncomp : 0); ++c) {
            std::vector<std::pair<Scalar, ir::Ref>> terms;
            for (const IncidenceTerm& t : rows[axes])
                terms.emplace_back(t.sign, b.program().read(b.input(0), t.axes, c, t.offset));
            b.assign(axes, c, f(terms));
        }
}

} // namespace

BoundaryExteriorDerivative::BoundaryExteriorDerivative(SpacePtr domain) : domain_(std::move(domain))
{
    if (!domain_->is_boundary()) domain_ = domain_->boundary_space();
    const FormType& t = domain_->type();
    const DiscreteManifold& M = domain_->manifold();
    const int n = M.dimension();
    if (t.degree >= n - 1)
        throw TypeError("BoundaryExteriorDerivative: the boundary has dimension n-1, so d of a boundary " +
                        to_string(t) + " is zero; no boundary (k+1)-forms exist");
    range_ = M.boundary_space(t.degree + 1, t.orientation, t.bundle);
    if (domain_->cells().complex == Complex::Primal) {
        matrix_ = primal_boundary_d(M, t.degree, t.orientation, t.bundle);
        return;
    }
    // Hosted on the dual complex: the values of a k-form sit on the primal
    // boundary j-cells, j = n-1-k. Summation by parts on the closed boundary,
    // <D a, b> = (-1)^(j+1) <a, d b> for primal j-forms a with the pairing
    // sum_i a_i b_i, gives d = (-1)^(j+1) D^T with j = n-2-k.
    const int j = n - 2 - t.degree;
    Mat D = primal_boundary_d(M, j, opposite(t.orientation), t.bundle);
    const PetscErrorCode ierr = MatTranspose(D, MAT_INITIAL_MATRIX, &matrix_);
    MatDestroy(&D);
    if (ierr) detail::throw_petsc(ierr, "MatTranspose", __FILE__, __LINE__);
    if ((j + 1) % 2) DECLIB_PETSC(MatScale(matrix_, -1));
}

BoundaryExteriorDerivative::~BoundaryExteriorDerivative() { MatDestroy(&matrix_); }

std::shared_ptr<const BoundaryExteriorDerivative> BoundaryExteriorDerivative::create(SpacePtr domain)
{
    if (!domain) throw Error("BoundaryExteriorDerivative::create: null space");
    return std::shared_ptr<const BoundaryExteriorDerivative>(new BoundaryExteriorDerivative(std::move(domain)));
}

const SpacePtr& BoundaryExteriorDerivative::domain() const noexcept { return domain_; }

const SpacePtr& BoundaryExteriorDerivative::range() const noexcept { return range_; }

void BoundaryExteriorDerivative::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMult(matrix_, x.global_vec(), y.global_vec()));
}

void BoundaryExteriorDerivative::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMultTranspose(matrix_, y.global_vec(), x.global_vec()));
}

Mat BoundaryExteriorDerivative::assemble(MatType type) const
{
    Mat A;
    DECLIB_PETSC(MatConvert(matrix_, type, MAT_INITIAL_MATRIX, &A));
    return A;
}

bool BoundaryExteriorDerivative::lower(ir::NodeBuilder& b) const
{
    if (b.inputs() != 1) return false;
    ir::Program& p = b.program();
    // Of a form hosted on the dual complex, (-1)^(j+1) D^T from the cells of dimension j + 1 to those of dimension j.
    const bool primal = domain_->cells().complex == Complex::Primal;
    const int k = domain_->type().degree, j = primal ? k : domain_->manifold().dimension() - 2 - k;
    const Scalar sign = !primal && (j + 1) % 2 ? -1 : 1;
    lower_incidence(b, j, !primal, [&](const auto& terms) {
        ir::Ref sum = p.constant(0);
        for (const auto& [s, x] : terms) sum = p.add(sum, p.multiply(p.constant(sign * s), x));
        return sum;
    });
    return true;
}

std::string BoundaryExteriorDerivative::name() const { return "d_boundary" + std::to_string(domain_->type().degree); }

// ---------------------------------------------------------------- the mean

BoundaryMean::BoundaryMean(SpacePtr domain) : domain_(std::move(domain))
{
    if (!domain_->is_boundary()) domain_ = domain_->boundary_space();
    if (domain_->type().degree != 0)
        throw TypeError("BoundaryMean: expected 0-forms on the boundary, got a space of " + to_string(domain_->type()) +
                        "s");
    const auto d = BoundaryExteriorDerivative::create(domain_);
    range_ = d->range();
    // |d| / 2, its columns times the orientation of the boundary at each point.
    const Form o = domain_->from_function(
        [](std::span<const Real>, std::span<Scalar> v) { std::fill(v.begin(), v.end(), Scalar(1)); });
    matrix_ = d->assemble(MATAIJ);
    {
        Mat A = matrix_;
        PetscInt lo, hi;
        DECLIB_PETSC(MatGetOwnershipRange(A, &lo, &hi));
        std::vector<PetscInt> rows;
        std::vector<std::vector<PetscInt>> cols;
        std::vector<std::vector<PetscScalar>> vals;
        for (PetscInt i = lo; i < hi; ++i) {
            PetscInt n;
            const PetscInt* c;
            const PetscScalar* v;
            DECLIB_PETSC(MatGetRow(A, i, &n, &c, &v));
            rows.push_back(i);
            cols.emplace_back(c, c + n);
            vals.emplace_back(v, v + n);
            DECLIB_PETSC(MatRestoreRow(A, i, &n, &c, &v));
        }
        for (std::size_t i = 0; i < rows.size(); ++i) {
            for (auto& v : vals[i]) v = 0.5 * std::abs(v);
            DECLIB_PETSC(MatSetValues(A, 1, &rows[i], static_cast<PetscInt>(cols[i].size()), cols[i].data(),
                                      vals[i].data(), INSERT_VALUES));
        }
        DECLIB_PETSC(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
        DECLIB_PETSC(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
        DECLIB_PETSC(MatDiagonalScale(A, nullptr, o.global_vec()));
    }
}

BoundaryMean::~BoundaryMean() { MatDestroy(&matrix_); }

std::shared_ptr<const BoundaryMean> BoundaryMean::create(SpacePtr domain)
{
    if (!domain) throw Error("BoundaryMean::create: null space");
    return std::shared_ptr<const BoundaryMean>(new BoundaryMean(std::move(domain)));
}

const SpacePtr& BoundaryMean::domain() const noexcept { return domain_; }

const SpacePtr& BoundaryMean::range() const noexcept { return range_; }

void BoundaryMean::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMult(matrix_, x.global_vec(), y.global_vec()));
}

void BoundaryMean::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMultTranspose(matrix_, y.global_vec(), x.global_vec()));
}

Mat BoundaryMean::assemble(MatType type) const
{
    Mat A;
    DECLIB_PETSC(MatConvert(matrix_, type, MAT_INITIAL_MATRIX, &A));
    return A;
}

bool BoundaryMean::lower(ir::NodeBuilder& b) const
{
    if (b.inputs() != 1) return false;
    ir::Program& p = b.program();
    const bool primal = domain_->cells().complex == Complex::Primal;
    const int n = domain_->manifold().dimension();
    const auto one = [](std::span<const Real>, std::span<Scalar> v) { std::fill(v.begin(), v.end(), Scalar(1)); };
    const int o = p.add_held_form(std::make_shared<const Form>(domain_->from_function(one)), "orientation of the boundary");
    lower_incidence(b, primal ? 0 : n - 2, !primal, [&](const auto& terms) {
        ir::Ref sum = p.constant(0);
        for (const auto& [s, x] : terms) {
            const ir::Access a = p.accesses()[static_cast<std::size_t>(p.node(x).index)];
            sum = p.add(sum, p.multiply(p.multiply(p.constant(0.5 * std::abs(s)), p.read_like(a, o)), x));
        }
        return sum;
    });
    return true;
}

std::string BoundaryMean::name() const { return "boundary mean"; }

} // namespace declib
