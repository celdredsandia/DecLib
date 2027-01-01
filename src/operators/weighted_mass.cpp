// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "declib/operators/weighted_mass.hpp"

#include <cmath>
#include <utility>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/coloring.hpp"
#include "detail/petsc.hpp"
#include "operators/collocation_pairing.hpp"
#include "operators/own_statements.hpp"
#include "stag/collocation.hpp"
#include "ir/builder.hpp"
#include "ir/matrix.hpp"
#include "stag/galerkin.hpp"

namespace declib {

namespace {

// A matrix destroyed with its owner.
struct Matrix {
    Mat m = nullptr;
    Matrix() = default;
    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;
    ~Matrix() { MatDestroy(&m); }
    explicit operator bool() const { return m != nullptr; }
};

struct Vector {
    Vec v = nullptr;
    Vector() = default;
    Vector(const Vector&) = delete;
    Vector& operator=(const Vector&) = delete;
    ~Vector() { VecDestroy(&v); }
};

using ReadView = Kokkos::View<const PetscScalar*, MemSpace>;

// The ghosted values of a form for the kernels.
class Ghosted {
public:
    explicit Ghosted(const Form& f) : f_(f) { DECLIB_PETSC(VecGetKokkosView(f_.local_vec(), &view)); }
    ~Ghosted() { (void)VecRestoreKokkosView(f_.local_vec(), &view); }
    Ghosted(const Ghosted&) = delete;
    Ghosted& operator=(const Ghosted&) = delete;
    ReadView view;

private:
    const Form& f_;
};

// out = what `add` sums into a ghosted local vector of its space.
template <class Add>
void gather(Form& out, Add&& add)
{
    DM dm = out.space().dm();
    Vec loc;
    DECLIB_PETSC(DMGetLocalVector(dm, &loc));
    DECLIB_PETSC(VecSet(loc, 0));
    Kokkos::View<PetscScalar*, MemSpace> v;
    DECLIB_PETSC(VecGetKokkosView(loc, &v));
    add(v);
    DECLIB_PETSC(VecRestoreKokkosView(loc, &v));
    DECLIB_PETSC(VecSet(out.global_vec(), 0));
    DECLIB_PETSC(DMLocalToGlobal(dm, loc, ADD_VALUES, out.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &loc));
}

} // namespace

struct WeightedMass::Impl {
    SpacePtr weights, space;
    std::string name;
    // Sums of squares: M[w] = (L G)^T diag(V w) L G, with no G where the
    // squares read the forms directly.
    Matrix G, L, V;
    // The stars whose squares are pairs of cells (diagonal, metric-averaged,
    // discrete geometric): their mass matrix, and as statements (lower())
    // its entries off the diagonal and those of `heat`: with W_a the mean of
    // w over the vertices of cell a,
    //   (M[w] x)_a = sum_b M_ab (W_a + W_b) / 2 x_b + x_a sum_b heat_ab W_b,
    //   heat_ab = |M_ab| sqrt(M_aa / M_bb) / 2 off the diagonal,
    //   heat_aa = M_aa - sum_b heat_ab.
    Matrix pairs;
    mutable bool rows_tried = false;
    mutable std::shared_ptr<const ir::MatrixStencil> off, heat;
    void make_rows() const;
    Vector points, points2, rows, rows2, shares; // work vectors: of L's columns (2) and of its rows (3)
    // The Galerkin star, matrix free.
    MaterialPtr material;
    HodgeOptions options;
    int q = 0;
    detail::GalerkinMassKernel kernel;
    stag::detail::LocalLayout vertices;
    int vertex_slot = 0;
    bool galerkin = false;

    // y = L G x
    void squares(const Form& x, Vec y) const
    {
        Vec g = x.global_vec();
        if (G) {
            DECLIB_PETSC(MatMult(G.m, x.global_vec(), points.v));
            g = points.v;
        }
        DECLIB_PETSC(MatMult(L.m, g, y));
    }
    // x = (L G)^T y
    void squares_transpose(Vec y, Form& x) const
    {
        if (G) {
            DECLIB_PETSC(MatMultTranspose(L.m, y, points2.v));
            DECLIB_PETSC(MatMultTranspose(G.m, points2.v, x.global_vec()));
        } else {
            DECLIB_PETSC(MatMultTranspose(L.m, y, x.global_vec()));
        }
    }
    // L G as one matrix.
    Mat product() const
    {
        Mat F;
        if (G) DECLIB_PETSC(MatMatMult(L.m, G.m, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &F));
        else DECLIB_PETSC(MatDuplicate(L.m, MAT_COPY_VALUES, &F));
        return F;
    }
    // The assembled Galerkin mass matrix, for its pattern.
    Mat galerkin_matrix() const
    {
        const FormType& t = space->type();
        const int n = space->manifold().dimension();
        return detail::galerkin_star(space->dm(), space->dm(), space->manifold().geometry(), Complex::Primal, t.degree, 1, q,
                                     options.effective_order() - 1, material.get(),
                                     detail::material_proxy(t.degree, t.orientation == Orientation::Straight, n, material.get()),
                                     MATAIJ, false);
    }
};

void WeightedMass::Impl::make_rows() const
{
    if (rows_tried) return;
    rows_tried = true;
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(pairs.m));
    Mat H;
    Vector d, r;
    DECLIB_PETSC(MatDuplicate(pairs.m, MAT_COPY_VALUES, &H));
    DECLIB_PETSC(MatCreateVecs(H, &r.v, &d.v));
    DECLIB_PETSC(MatGetDiagonal(H, d.v));
    DECLIB_PETSC(VecSqrtAbs(d.v));
    DECLIB_PETSC(VecCopy(d.v, r.v));
    DECLIB_PETSC(VecReciprocal(r.v));
    DECLIB_PETSC(MatDiagonalScale(H, d.v, r.v));
    PetscInt r0 = 0, r1 = 0;
    DECLIB_PETSC(MatGetOwnershipRange(H, &r0, &r1));
    std::vector<PetscInt> oi, oj, hi, hj;
    std::vector<PetscScalar> ov, hv;
    for (PetscInt i = r0; i < r1; ++i) {
        PetscInt nc = 0;
        const PetscInt* cols = nullptr;
        const PetscScalar *h = nullptr, *m = nullptr;
        DECLIB_PETSC(MatGetRow(H, i, &nc, &cols, &h));
        DECLIB_PETSC(MatGetRow(pairs.m, i, nullptr, nullptr, &m));
        PetscScalar own = 0;
        for (PetscInt e = 0; e < nc; ++e) {
            if (cols[e] == i) {
                own += m[e];
            } else if (PetscRealPart(m[e]) != 0) {
                const Real half = std::abs(PetscRealPart(h[e])) / 2;
                oi.push_back(i);
                oj.push_back(cols[e]);
                ov.push_back(m[e]);
                hi.push_back(i);
                hj.push_back(cols[e]);
                hv.push_back(half);
                own -= half;
            }
        }
        hi.push_back(i);
        hj.push_back(i);
        hv.push_back(own);
        DECLIB_PETSC(MatRestoreRow(pairs.m, i, nullptr, nullptr, &m));
        DECLIB_PETSC(MatRestoreRow(H, i, &nc, &cols, &h));
    }
    MatDestroy(&H);
    DM dm = space->dm();
    const int n = space->manifold().dimension();
    Matrix O, B;
    O.m = detail::coo_matrix(comm, r1 - r0, r1 - r0, oi, oj, ov, MATAIJ);
    B.m = detail::coo_matrix(comm, r1 - r0, r1 - r0, hi, hj, hv, MATAIJ);
    off = ir::MatrixStencil::create(O.m, dm, dm, n, "off-diagonal weights of " + name);
    heat = ir::MatrixStencil::create(B.m, dm, dm, n, "diagonal weights of " + name);
}

bool WeightedMass::lower(ir::NodeBuilder& b) const
{
    const Impl& I = *impl_;
    if (!I.pairs) return b.refuse("the squares of the star are at points that are no cells");
    if (b.inputs() != 2) return false;
    I.make_rows();
    if (!I.off || !I.heat) return b.refuse("a row reaches beyond the ghost layers");
    ir::Program& p = b.program();
    const int w = b.input(0), x = b.input(1), n = b.dimension();
    // The mean of the weight over the vertices of the cell (A, offset).
    const auto mean = [&](unsigned A, const ir::Offset& o) {
        ir::Ref sum = -1;
        int count = 0;
        for (unsigned v = 0; v < (1u << n); ++v) {
            if (v & ~A) continue;
            ir::Offset q = o;
            for (int a = 0; a < n; ++a) q[static_cast<std::size_t>(a)] += static_cast<int>((v >> a) & 1u);
            const ir::Ref t = p.read(w, 0u, 0, q);
            sum = sum < 0 ? t : p.add(sum, t);
            ++count;
        }
        return p.multiply(p.constant(Real(1) / count), sum);
    };
    // sum() leaves a column at offset 0 unguarded, whose vertices can lie
    // beyond the ghost layers where a wall cuts the cell off.
    const auto inside = [&](ir::Ref e, const ir::MatrixStencil::Row& r, const ir::MatrixStencil::Term& t) {
        return t.offset == ir::Offset{0, 0, 0} && t.stratum != r.stratum ? p.guard(e, x, t.stratum, t.offset) : e;
    };
    for (const auto& r : I.heat->rows()) {
        const ir::Ref here = mean(r.stratum, {0, 0, 0});
        const ir::Ref own = I.heat->sum(p, r, x, [&](const auto& t) { return inside(mean(t.stratum, t.offset), r, t); });
        ir::Ref y = p.multiply(own, p.read(x, r.stratum, 0, {0, 0, 0}));
        if (const auto* m = I.off->row(r.stratum, r.component)) {
            const ir::Ref s = I.off->sum(p, *m, x, [&](const auto& t) {
                const ir::Ref both = p.multiply(p.constant(0.5), p.add(here, mean(t.stratum, t.offset)));
                return inside(p.multiply(both, p.read(x, t.stratum, t.component, t.offset)), *m, t);
            });
            if (s >= 0) y = p.add(y, s);
        }
        b.assign(r.stratum, r.component, y);
    }
    return true;
}

namespace {

// The factor `D` in A^T diag(D) B, assembled, for operators with squares.
Mat sandwich(Mat A, Vec D, Mat B, MatType type)
{
    Mat DB, out;
    DECLIB_PETSC(MatDuplicate(B, MAT_COPY_VALUES, &DB));
    DECLIB_PETSC(MatDiagonalScale(DB, D, nullptr));
    DECLIB_PETSC(MatTransposeMatMult(A, DB, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &out));
    MatDestroy(&DB);
    DECLIB_PETSC(MatConvert(out, type, MAT_INPLACE_MATRIX, &out));
    return out;
}

void check_form(const WeightedMass& B, const Form& f, const SpacePtr& want, const char* what)
{
    if (!f.space().same_type_as(*want))
        throw TypeError(B.name() + ": " + what + " is a " + to_string(f.type()) + ", expected a " + to_string(want->type()));
}

} // namespace

// a -> M[w] a (`left`) or w -> M[w] a, the other argument held by reference.
class WeightedMassPart final : public LinearOperator, public detail::Lowerable {
public:
    WeightedMassPart(std::shared_ptr<const WeightedMass> B, const WeightedMass::Impl& I, const Form& fixed, bool left)
        : B_(std::move(B)), I_(I), fixed_(&fixed), left_(left)
    {
        check_form(*B_, fixed, left ? I.weights : I.space, "fixed argument");
    }
    const SpacePtr& domain() const noexcept override { return left_ ? I_.space : I_.weights; }
    const SpacePtr& range() const noexcept override { return I_.space; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        if (left_) B_->apply(*fixed_, x, y);
        else B_->apply(x, *fixed_, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        if (left_) B_->apply(*fixed_, y, x);
        else B_->density(*fixed_, y, x);
    }
    Mat assemble(MatType type) const override
    {
        if (I_.galerkin) {
            Mat M = I_.galerkin_matrix(), out = nullptr;
            if (left_) {
                out = detail::assemble_in_pattern(*this, M, type);
            } else {
                // Forms that share a cell with the weight's vertex: those
                // coupled to a cell at the vertex.
                Mat P = detail::vertex_shares(I_.space->dm(), I_.weights->dm(), I_.space->type().degree), MP;
                DECLIB_PETSC(MatMatMult(M, P, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &MP));
                out = detail::assemble_in_pattern(*this, MP, type);
                MatDestroy(&MP);
                MatDestroy(&P);
            }
            MatDestroy(&M);
            return out;
        }
        Mat F = I_.product(), out;
        if (left_) {
            DECLIB_PETSC(MatMult(I_.V.m, fixed_->global_vec(), I_.shares.v));
            out = sandwich(F, I_.shares.v, F, type);
        } else {
            DECLIB_PETSC(MatMult(F, fixed_->global_vec(), I_.rows.v));
            out = sandwich(F, I_.rows.v, I_.V.m, type);
        }
        MatDestroy(&F);
        return out;
    }
    std::string name() const override { return B_->name() + (left_ ? "(fixed, .)" : "(., fixed)"); }
    using LinearOperator::lower_transpose;
    bool lower(ir::NodeBuilder& b) const override { return detail::lower_fixed(*B_, left_ ? 0 : 1, *fixed_, b); }
    std::optional<Expr> lower(const Coefficients& c, const Expr& x) const override
    {
        return detail::lower_fixed(B_, left_ ? 0 : 1, *fixed_, c, x);
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        return detail::lower_fixed_transpose(B_, left_ ? 0 : 1, *fixed_, c, y);
    }

protected:
    PetscObjectState cache_key() const override { return fixed_->state(); }

private:
    std::shared_ptr<const WeightedMass> B_;
    const WeightedMass::Impl& I_;
    const Form* fixed_;
    bool left_;
};

WeightedMass::WeightedMass(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
WeightedMass::~WeightedMass() = default;

std::shared_ptr<const WeightedMass> WeightedMass::create(SpacePtr space, const HodgeOptions& options, MaterialPtr material)
{
    if (!space) throw Error("WeightedMass: null space");
    const FormType& t = space->type();
    if (space->is_boundary() || space->cells().complex != Complex::Primal || t.bundle.rank() != 1)
        throw TypeError("WeightedMass: needs scalar-valued forms hosted on the primal complex, not a " + to_string(t));
    if (options.scheme == HodgeScheme::HighOrder)
        throw TypeError("WeightedMass: HodgeScheme::HighOrder has no such form; the collocation star has one, and the same "
                        "matrix as HighOrderVariant::Sbp on orthogonal grids");
    auto impl = std::make_unique<Impl>();
    Impl& I = *impl;
    I.space = space;
    I.weights = space->manifold().space(0, t.orientation);
    I.options = options;
    I.options.sparse_from.fill(Complex::Primal);
    I.material = std::move(material);
    DM dm = space->dm(), vdm = I.weights->dm();
    const Geometry& geometry = space->manifold().geometry();
    const int n = space->manifold().dimension();
    if (options.scheme == HodgeScheme::Galerkin) {
        const int p = options.effective_order() - 1;
        I.galerkin = true;
        I.name = "weighted_galerkin" + std::to_string(p + 1);
        I.q = options.quadrature_points > 0 ? options.quadrature_points : detail::galerkin_default_points(geometry, p);
        (void)detail::galerkin_star(dm, dm, geometry, Complex::Primal, t.degree, 1, I.q, p, I.material.get(),
                                    detail::material_proxy(t.degree, t.orientation == Orientation::Straight, n, I.material.get()),
                                    MATAIJKOKKOS, false, nullptr, false, &I.kernel);
        I.vertices = stag::detail::local_layout(vdm);
        I.vertex_slot = stag::detail::slots_of(vdm, n).s[stag::detail::stratum_index(0u, n)][0];
    } else if (options.scheme == HodgeScheme::Collocation) {
        I.name = "weighted_colloc" + std::to_string(options.effective_order());
        const auto ops = detail::collocation_operators(space, space->dual_space(), I.options, I.material.get(),
                                                       detail::CollocationOperators::Mass);
        ops->squares(vdm, &I.G.m, &I.L.m, &I.V.m);
    } else {
        I.name = options.scheme == HodgeScheme::Diagonal         ? "weighted_diagonal"
                 : options.scheme == HodgeScheme::MetricAveraged ? "weighted_ma"
                                                                 : "weighted_dg";
        const auto star = HodgeStar::create(space, I.options, I.material);
        Matrix A, P;
        A.m = (options.scheme == HodgeScheme::Diagonal ? OpPtr(star) : star->mass())->assemble(MATAIJ);
        // The star is the mass matrix times the signs of its rows.
        Vector s;
        DECLIB_PETSC(MatCreateVecs(A.m, nullptr, &s.v));
        DECLIB_PETSC(MatGetDiagonal(A.m, s.v));
        PetscInt nl = 0;
        PetscScalar* a = nullptr;
        DECLIB_PETSC(VecGetLocalSize(s.v, &nl));
        DECLIB_PETSC(VecGetArray(s.v, &a));
        for (PetscInt i = 0; i < nl; ++i) a[i] = PetscRealPart(a[i]) < 0 ? -1 : 1;
        DECLIB_PETSC(VecRestoreArray(s.v, &a));
        DECLIB_PETSC(MatDiagonalScale(A.m, s.v, nullptr));
        P.m = detail::vertex_shares(dm, vdm, t.degree);
        Real worst = 0;
        if (!detail::dominant_squares(A.m, P.m, &I.L.m, &I.V.m, worst))
            throw TypeError("WeightedMass: the mass matrix of " + star->name() +
                            " is not diagonally dominant on this grid (scaled off-diagonal row sum " + std::to_string(worst) +
                            "), so it is no sum of squares with one weight each; the Galerkin star and the collocation star with "
                            "MetricStencil::Split have that form on every grid");
        std::swap(I.pairs.m, A.m);
    }
    if (!I.galerkin) {
        for (Matrix* m : {&I.G, &I.L, &I.V})
            if (*m) DECLIB_PETSC(MatConvert(m->m, MATAIJKOKKOS, MAT_INPLACE_MATRIX, &m->m));
        DECLIB_PETSC(MatCreateVecs(I.L.m, &I.points.v, &I.rows.v));
        DECLIB_PETSC(VecDuplicate(I.points.v, &I.points2.v));
        DECLIB_PETSC(VecDuplicate(I.rows.v, &I.rows2.v));
        DECLIB_PETSC(VecDuplicate(I.rows.v, &I.shares.v));
    }
    I.name += "_mass" + std::to_string(t.degree);
    if (I.material) I.name += "[" + I.material->name() + "]";
    return std::shared_ptr<const WeightedMass>(new WeightedMass(std::move(impl)));
}

const SpacePtr& WeightedMass::left() const noexcept { return impl_->weights; }
const SpacePtr& WeightedMass::right() const noexcept { return impl_->space; }
const SpacePtr& WeightedMass::range() const noexcept { return impl_->space; }
std::string WeightedMass::name() const { return impl_->name; }

void WeightedMass::apply(const Form& w, const Form& a, Form& c) const
{
    const Impl& I = *impl_;
    check_form(*this, w, I.weights, "the weight");
    check_form(*this, a, I.space, "the form");
    check_form(*this, c, I.space, "the result");
    if (I.galerkin) {
        Kokkos::View<Real*, MemSpace> at;
        {
            const Ghosted wl(w);
            at = I.kernel.point_weights(wl.view, I.vertices, I.vertex_slot);
        }
        const Ghosted al(a);
        gather(c, [&](const auto& out) { I.kernel.apply_weighted(at, al.view, out); });
        return;
    }
    I.squares(a, I.rows.v);
    DECLIB_PETSC(MatMult(I.V.m, w.global_vec(), I.shares.v));
    DECLIB_PETSC(VecPointwiseMult(I.rows.v, I.rows.v, I.shares.v));
    I.squares_transpose(I.rows.v, c);
}

void WeightedMass::density(const Form& a, const Form& b, Form& rho) const
{
    const Impl& I = *impl_;
    check_form(*this, a, I.space, "the first form");
    check_form(*this, b, I.space, "the second form");
    check_form(*this, rho, I.weights, "the result");
    if (I.galerkin) {
        const Ghosted al(a);
        if (&a == &b) {
            gather(rho, [&](const auto& out) { I.kernel.density(al.view, al.view, out, I.vertices, I.vertex_slot); });
            return;
        }
        const Ghosted bl(b);
        gather(rho, [&](const auto& out) { I.kernel.density(al.view, bl.view, out, I.vertices, I.vertex_slot); });
        return;
    }
    I.squares(a, I.rows.v);
    I.squares(b, I.rows2.v);
    DECLIB_PETSC(VecPointwiseMult(I.rows.v, I.rows.v, I.rows2.v));
    DECLIB_PETSC(MatMultTranspose(I.V.m, I.rows.v, rho.global_vec()));
}

OpPtr WeightedMass::fix_left(const Form& w) const
{
    return std::make_shared<const WeightedMassPart>(std::static_pointer_cast<const WeightedMass>(shared_from_this()), *impl_, w,
                                                    true);
}

OpPtr WeightedMass::fix_right(const Form& a) const
{
    return std::make_shared<const WeightedMassPart>(std::static_pointer_cast<const WeightedMass>(shared_from_this()), *impl_, a,
                                                    false);
}

} // namespace declib
