// The exterior derivative of forms on the boundary.

#include <string>

#include "declib/core/error.hpp"
#include "declib/forms/boundary_space.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/trace.hpp"
#include "detail/petsc.hpp"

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

std::string BoundaryExteriorDerivative::name() const { return "d_boundary" + std::to_string(domain_->type().degree); }

} // namespace declib
