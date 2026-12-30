#include "declib/operators/skew.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/derived.hpp"
#include "declib/operators/stencil.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "stag/stencil.hpp"
#include "stag/boundary.hpp"
#include "operators/node_helpers.hpp"

namespace declib {

namespace {

namespace sd = stag::detail;

struct Grid {
    int n = 0;
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    int N[3] = {1, 1, 1};

    [[nodiscard]] bool periodic(int a) const { return a >= n || bt[a] == DM_BOUNDARY_PERIODIC; }
    [[nodiscard]] bool bounded() const
    {
        for (int a = 0; a < n; ++a)
            if (!periodic(a)) return true;
        return false;
    }
    // Last index along a of the cells with axis mask `axes`: they extend along
    // a (N - 1) or sit in the planes 0..N.
    [[nodiscard]] int last(unsigned axes, int a) const { return ((axes >> a) & 1u) ? N[a] - 1 : N[a]; }
};

Grid grid_of(DM dm, int n)
{
    Grid g;
    g.n = n;
    PetscInt N[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &g.bt[0], &g.bt[1], &g.bt[2]));
    DECLIB_PETSC(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
    for (int a = 0; a < 3; ++a) g.N[a] = a < n ? static_cast<int>(N[a]) : 1;
    return g;
}

// Axis masks of the strata of a primal-hosted space.
std::vector<unsigned> primal_strata(const FormSpace& s)
{
    const int n = s.manifold().dimension();
    std::vector<unsigned> out;
    for (unsigned T = 0; T < (1u << n); ++T)
        if (std::popcount(T) == s.type().degree) out.push_back(T);
    return out;
}

// Set the exterior values of w to the values of p extrapolated from inside:
// linearly along the axes a cell does not extend along (from the boundary
// plane and the next one in), constantly along those it does; the cells in
// the boundary planes get their own values. w holds the values of p.
void extrapolate_exterior(const Form& p, Form& w)
{
    const FormSpace& s = p.space();
    const int n = s.manifold().dimension();
    DM dm = s.dm();
    const Grid g = grid_of(dm, n);
    const auto l = sd::local_layout(dm);
    const auto sl = sd::slots_of(dm, n);
    const int ncomp = s.type().bundle.rank();
    const PetscScalar* src;
    Vec pl = p.local_vec();
    DECLIB_PETSC(VecGetArrayRead(pl, &src));
    Vec ext = w.exterior_vec_mut();
    PetscScalar* e;
    DECLIB_PETSC(VecGetArray(ext, &e));
    for (const unsigned axes : primal_strata(s)) {
        const int si = sd::stratum_index(axes, n);
        for (int k = l.g0[2]; k < l.g0[2] + l.gn[2]; ++k)
            for (int j = l.g0[1]; j < l.g0[1] + l.gn[1]; ++j)
                for (int i = l.g0[0]; i < l.g0[0] + l.gn[0]; ++i) {
                    const int idx[3] = {i, j, k};
                    int sp[3][2];
                    Real sw[3][2];
                    int cnt[3];
                    bool relevant = false;
                    for (int a = 0; a < 3; ++a) {
                        cnt[a] = 1;
                        sp[a][0] = idx[a];
                        sw[a][0] = 1;
                        if (g.periodic(a)) continue;
                        const bool extends = (axes >> a) & 1u;
                        const int last = g.last(axes, a);
                        if (!extends && (idx[a] == 0 || idx[a] == last)) relevant = true;
                        if (idx[a] >= 0 && idx[a] <= last) continue;
                        relevant = true;
                        const bool low = idx[a] < 0;
                        const int b = low ? 0 : last, in = low ? 1 : -1;
                        const int m = low ? -idx[a] : idx[a] - last;
                        sp[a][0] = b;
                        if (!extends) {
                            cnt[a] = 2;
                            sw[a][0] = 1 + m;
                            sp[a][1] = b + in;
                            sw[a][1] = -m;
                        }
                    }
                    if (!relevant) continue;
                    bool inside = true;
                    for (int a = 0; a < 3 && inside; ++a)
                        for (int q = 0; q < cnt[a]; ++q)
                            if (sp[a][q] < l.g0[a] || sp[a][q] >= l.g0[a] + l.gn[a]) inside = false;
                    if (!inside) continue; // beyond this rank's ghost region; never read here
                    for (int c = 0; c < ncomp; ++c) {
                        PetscScalar v = 0;
                        for (int q2 = 0; q2 < cnt[2]; ++q2)
                            for (int q1 = 0; q1 < cnt[1]; ++q1)
                                for (int q0 = 0; q0 < cnt[0]; ++q0)
                                    v += sw[0][q0] * sw[1][q1] * sw[2][q2] *
                                         src[l.index(sp[0][q0], sp[1][q1], sp[2][q2], sl.s[si][c])];
                        e[l.index(i, j, k, sl.s[si][c])] = v;
                    }
                }
    }
    DECLIB_PETSC(VecRestoreArray(ext, &e));
    DECLIB_PETSC(VecRestoreArrayRead(pl, &src));
}

// A linear operator given by an assembled matrix.
class MatrixOp final : public LinearOperator {
public:
    MatrixOp(SpacePtr space, Mat A, std::string name) : space_(std::move(space)), A_(A), name_(std::move(name)) {}
    ~MatrixOp() override { MatDestroy(&A_); }
    const SpacePtr& domain() const noexcept override { return space_; }
    const SpacePtr& range() const noexcept override { return space_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMult(A_, x.global_vec(), y.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMultTranspose(A_, y.global_vec(), x.global_vec()));
    }
    Mat assemble(MatType type) const override
    {
        Mat B;
        DECLIB_PETSC(MatConvert(A_, type, MAT_INITIAL_MATRIX, &B));
        return B;
    }
    std::string name() const override { return name_; }

private:
    SpacePtr space_;
    Mat A_;
    std::string name_;
};

// The operator y = f(s, stratum, component) on V, with coefficients.
template <class F>
std::shared_ptr<const StencilOperator> each_value(const SpacePtr& V, std::vector<Form> coefficients, std::string name,
                                                  F f)
{
    std::vector<std::shared_ptr<const Form>> held;
    for (auto& c : coefficients) held.push_back(std::make_shared<const Form>(std::move(c)));
    return StencilOperator::create({V}, V, [f](Stencil& s) {
        for (const unsigned axes : s.range_strata())
            for (int c = 0; c < s.range_components(); ++c) s.assign(axes, f(s, axes, c), c);
    }, std::move(name), std::move(held));
}

// op(x).
Form value(const StencilOperator& op, const Form& x)
{
    Form y = op.range()->zeros();
    op.apply({&x}, y);
    return y;
}

// x on the cells in the boundary planes of the primal-hosted space V, zero elsewhere.
Form on_the_boundary(const SpacePtr& V, const Form& x)
{
    const int n = V->manifold().dimension();
    const Grid g = grid_of(V->dm(), n);
    const auto op = each_value(V, {}, "cells in the boundary", [&g, n](Stencil& s, unsigned axes, int c) {
        StencilValue inside = s.constant(1);
        for (int a = 0; a < n; ++a) {
            if (g.periodic(a) || ((axes >> a) & 1u)) continue;
            std::vector<Scalar> interior(static_cast<std::size_t>(g.N[a]) + 1, 1); // by vertex plane
            interior.front() = interior.back() = 0;
            inside = inside * s.table(a, interior);
        }
        return (1 - inside) * s.read(0, axes, {0, 0, 0}, c);
    });
    return value(*op, x);
}

// a b value by value (the owned values).
Form times(const Form& a, const Form& b)
{
    Form y = a.space_ptr()->zeros();
    DECLIB_PETSC(VecPointwiseMult(y.global_vec(), a.global_vec(), b.global_vec()));
    return y;
}

// The sum of the products of the owned values.
Real dot(const Form& a, const Form& b)
{
    PetscScalar r;
    DECLIB_PETSC(VecDot(a.global_vec(), b.global_vec(), &r));
    return PetscRealPart(r);
}

// The diagonal of a diagonal operator, as a form of its range.
Form diagonal_of(const OpPtr& M)
{
    Form one = M->domain()->zeros();
    one.fill(1);
    Form d = M->range()->zeros();
    M->apply(one, d);
    return d;
}

} // namespace

SkewLieDerivative::SkewLieDerivative(const Form& X, SpacePtr space, std::shared_ptr<const InteriorScheme> scheme,
                                     SkewInflow inflow)
    : space_(std::move(space)), inflow_(inflow), B_(space_->zeros()), inflow_mask_(space_->zeros()),
      diagonal_(space_->zeros())
{
    const FormSpace& s = *space_;
    const int n = s.manifold().dimension();
    if (!scheme->is_linear_in_form())
        throw TypeError("SkewLieDerivative: scheme " + scheme->name() + " is not linear in the form");
    if (!s.type().bundle.is_trivial())
        throw TypeError("SkewLieDerivative: needs a scalar or trivial bundle");
    bounded_ = grid_of(s.dm(), n).bounded();
    if (bounded_ && (s.cells().complex != Complex::Primal || s.type().degree != 0))
        throw TypeError("SkewLieDerivative: on a grid with a non-periodic axis only 0-forms hosted on the primal "
                        "complex are supported, got " + to_string(s.type()));

    const OpPtr A0 = lie_derivative(X, space_, scheme);
    const OpPtr M = mass(space_);
    if (!M->is_diagonal()) throw TypeError("SkewLieDerivative: needs a diagonal Hodge star");
    OpPtr AE = A0;
    if (bounded_) {
        OpPtr K;
        build_closure(X, scheme, A0, K);
        AE = A0 + K;
    }
    const OpPtr S = 0.5 * (AE - inverse(M) * AE->pairing_adjoint() * M);
    if (!bounded_) {
        linear_ = S;
        return;
    }

    // Diagonal forms on the cells in the boundary: B = 2 |M| d with d the diagonal of A_E.
    Form m = space_->zeros();
    layout_identity(M->range(), space_)->apply(diagonal_of(M), m);
    DECLIB_PETSC(VecAbs(m.global_vec()));
    B_ = times(m, diagonal_);
    B_.scale(2);
    inflow_mask_ = value(*each_value(space_, {}, "inflow cells", [](Stencil& s, unsigned axes, int c) {
        return stencil_math::select(s.read(0, axes, {0, 0, 0}, c), s.constant(0), s.constant(1));
    }), diagonal_);
    Form forcing = times(inflow_mask_, diagonal_); // 2 d on the inflow cells
    forcing.scale(2);
    const auto data = [](Stencil& s, unsigned axes, int c) {
        return s.coefficient(0, axes, {0, 0, 0}, c) * s.exterior(0, axes, {0, 0, 0}, c);
    };
    std::vector<Form> c;
    c.push_back(std::move(forcing));
    sat_ = each_value(space_, std::move(c), "SAT inflow data", data);
    c.clear();
    c.push_back(inflow_mask_.copy());
    data_ = each_value(space_, std::move(c), "inflow data", data);
    if (inflow_ == SkewInflow::Sat) {
        Form penalty = diagonal_.copy();
        DECLIB_PETSC(VecAbs(penalty.global_vec()));
        linear_ = S + diagonal(std::move(penalty));
    } else {
        // Zero rows on the inflow cells, which impose_inflow() sets.
        Form keep = space_->zeros();
        keep.fill(1);
        keep.axpy(-1, inflow_mask_);
        Form outflow = times(keep, diagonal_);
        linear_ = diagonal(std::move(keep)) * (S + diagonal(std::move(outflow)));
    }
}

void SkewLieDerivative::build_closure(const Form& X, const std::shared_ptr<const InteriorScheme>& scheme,
                                      const OpPtr& A0, OpPtr& K)
{
    // K = A_E - A_0, the part of the centered L_X that reads the extrapolated
    // exterior values, by probing L_X with the extrapolation of a set of unit
    // vectors at a time: those in the two planes next to the boundary with
    // the same color. Colors repeat every 2R + 1 elements along each axis (R
    // the stencil width, the farthest a row reads), so one column of a color
    // lies within R of any row and the probes do not overlap.
    const FormSpace& s = *space_;
    const int n = s.manifold().dimension();
    DM dm = s.dm();
    const Grid g = grid_of(dm, n);
    const auto l = sd::local_layout(dm);
    const auto sl = sd::slots_of(dm, n);
    const int ncomp = s.type().bundle.rank();
    const int R = s.manifold().topology().stencil_width();
    const int Kc = 2 * R + 1;
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(dm));
    const auto L = LieDerivative::create(X, space_, scheme);

    auto ncolors = [&](int a) {
        if (a >= n) return 1;
        if (!g.periodic(a)) return Kc;
        return Kc + g.N[a] - Kc * (g.N[a] / Kc);
    };
    // On a periodic axis the last partial block gets colors of its own, so
    // equal colors are at least Kc apart across the wrap too.
    auto color = [&](int a, int i) {
        if (a >= n) return 0;
        if (!g.periodic(a)) return i % Kc;
        const int F = Kc * (g.N[a] / Kc);
        return i < F ? i % Kc : Kc + (i - F);
    };

    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    Form p = space_->zeros(), y1 = space_->zeros(), y0 = space_->zeros();
    for (const unsigned axes : primal_strata(s)) {
        const int si = sd::stratum_index(axes, n);
        const sd::Box box = sd::owned_cells(dm, axes);
        auto in_band = [&](const int* q) {
            for (int a = 0; a < n; ++a) {
                if (g.periodic(a)) continue;
                const int last = g.last(axes, a);
                if (q[a] <= 1 || q[a] >= last - 1) return true;
            }
            return false;
        };
        const int nc[3] = {ncolors(0), ncolors(1), ncolors(2)};
        for (int c2 = 0; c2 < nc[2]; ++c2)
            for (int c1 = 0; c1 < nc[1]; ++c1)
                for (int c0 = 0; c0 < nc[0]; ++c0)
                    for (int comp = 0; comp < ncomp; ++comp) {
                        const int col[3] = {c0, c1, c2};
                        Vec pl;
                        DECLIB_PETSC(DMGetLocalVector(dm, &pl));
                        DECLIB_PETSC(VecSet(pl, 0));
                        PetscScalar* pa;
                        DECLIB_PETSC(VecGetArray(pl, &pa));
                        long count = 0;
                        for (int k = box.lo[2]; k < box.hi[2]; ++k)
                            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                                    const int q[3] = {i, j, k};
                                    if (!in_band(q)) continue;
                                    if (color(0, i) != c0 || color(1, j) != c1 || color(2, k) != c2) continue;
                                    pa[l.index(i, j, k, sl.s[si][comp])] = 1;
                                    ++count;
                                }
                        DECLIB_PETSC(VecRestoreArray(pl, &pa));
                        long total = 0;
                        if (MPI_Allreduce(&count, &total, 1, MPI_LONG, MPI_SUM, comm) != MPI_SUCCESS)
                            throw Error("SkewLieDerivative: MPI_Allreduce failed");
                        if (total == 0) {
                            DECLIB_PETSC(DMRestoreLocalVector(dm, &pl));
                            continue;
                        }
                        DECLIB_PETSC(DMLocalToGlobal(dm, pl, INSERT_VALUES, p.global_vec()));
                        DECLIB_PETSC(DMRestoreLocalVector(dm, &pl));
                        Form w = p.copy();
                        extrapolate_exterior(p, w);
                        L->apply(w, y1);
                        L->apply(p, y0); // no exterior values: A_0 p, by the same kernel
                        y1.axpy(-1, y0);
                        const Real tol = 1e-13 * std::max(Real(1), y0.norm_max());
                        Vec yl = y1.local_vec();
                        const PetscScalar* ya;
                        DECLIB_PETSC(VecGetArrayRead(yl, &ya));
                        for (const unsigned raxes : primal_strata(s)) {
                            const int rsi = sd::stratum_index(raxes, n);
                            const sd::Box rbox = sd::owned_cells(dm, raxes);
                            for (int k = rbox.lo[2]; k < rbox.hi[2]; ++k)
                                for (int j = rbox.lo[1]; j < rbox.hi[1]; ++j)
                                    for (int i = rbox.lo[0]; i < rbox.hi[0]; ++i)
                                        for (int rc = 0; rc < ncomp; ++rc) {
                                            const int row = l.index(i, j, k, sl.s[rsi][rc]);
                                            const PetscScalar val = ya[row];
                                            if (!(std::abs(val) > tol)) continue;
                                            // The column of this color within R of the row.
                                            const int r[3] = {i, j, k};
                                            int q[3] = {0, 0, 0};
                                            bool found = true;
                                            for (int a = 0; a < n && found; ++a) {
                                                found = false;
                                                for (int d = -R; d <= R; ++d) {
                                                    const int qa = r[a] + d;
                                                    int gq = qa;
                                                    if (g.periodic(a))
                                                        gq = ((qa % g.N[a]) + g.N[a]) % g.N[a];
                                                    else if (qa < 0 || qa > g.last(axes, a))
                                                        continue;
                                                    if (color(a, gq) != col[a]) continue;
                                                    q[a] = qa;
                                                    found = true;
                                                    break;
                                                }
                                            }
                                            if (!found || !in_band(q))
                                                throw Error("SkewLieDerivative: boundary closure probe found no "
                                                            "column (stencil wider than the topology's?)");
                                            ri.push_back(row);
                                            ci.push_back(l.index(q[0], q[1], q[2], sl.s[si][comp]));
                                            v.push_back(val);
                                        }
                        }
                        DECLIB_PETSC(VecRestoreArrayRead(yl, &ya));
                    }
    }
    (void)A0;
    Mat Km = detail::assemble_coo_local(dm, dm, ri, ci, v, MATAIJ);

    // The diagonal of A_E on the cells in the boundary planes.
    Vec dK, dA;
    DECLIB_PETSC(MatCreateVecs(Km, nullptr, &dK));
    DECLIB_PETSC(MatGetDiagonal(Km, dK));
    {
        Mat A0m = A0->assemble(MATAIJ);
        DECLIB_PETSC(MatCreateVecs(A0m, nullptr, &dA));
        DECLIB_PETSC(MatGetDiagonal(A0m, dA));
        DECLIB_PETSC(MatDestroy(&A0m));
    }
    DECLIB_PETSC(VecAXPY(dA, 1, dK));
    DECLIB_PETSC(VecDestroy(&dK));
    Form dAE = space_->zeros();
    DECLIB_PETSC(VecCopy(dA, dAE.global_vec()));
    DECLIB_PETSC(VecDestroy(&dA));
    diagonal_ = on_the_boundary(space_, dAE);
    K = std::make_shared<const MatrixOp>(space_, Km, "skew_boundary_closure");
}

std::shared_ptr<const SkewLieDerivative> SkewLieDerivative::create(const Form& X, SpacePtr space,
                                                                   std::shared_ptr<const InteriorScheme> scheme,
                                                                   SkewInflow inflow)
{
    if (!space || !scheme) throw Error("SkewLieDerivative: null argument");
    return std::shared_ptr<const SkewLieDerivative>(new SkewLieDerivative(X, std::move(space), std::move(scheme),
                                                                          inflow));
}

const SpacePtr& SkewLieDerivative::domain() const noexcept { return space_; }

const SpacePtr& SkewLieDerivative::range() const noexcept { return space_; }

void SkewLieDerivative::apply(const Form& alpha, Form& y) const
{
    if (!alpha.space().same_type_as(*space_) || !y.space().same_type_as(*space_))
        throw TypeError(name() + ": forms do not match the space " + to_string(space_->type()));
    linear_->apply(alpha, y);
    if (!bounded_ || inflow_ != SkewInflow::Sat || !alpha.has_exterior_values()) return;
    // The SAT forcing M^-1 B_in g = 2 (A_E)_ii g_i on the inflow cells.
    y.axpy(1, value(*sat_, alpha));
}

OpPtr SkewLieDerivative::jacobian(const Form& alpha) const
{
    // The forcing by the inflow data is linear in them: it carries those of a direction.
    if (bounded_ && inflow_ == SkewInflow::Sat && alpha.has_exterior_values())
        return linear_ + sat_->derivative(0, {&alpha});
    return linear_;
}

void SkewLieDerivative::inflow_data(const Form& in, Form& out, bool transpose, bool sat) const
{
    DECLIB_PETSC(VecSet(out.global_vec(), 0));
    out.clear_data();
    if (!bounded_) return;
    const auto& op = sat ? sat_ : data_;
    if (transpose) op->derivative(0, {&B_})->apply_transpose(in, out); // linear: the same at every point
    else if (in.has_exterior_values()) op->apply({&in}, out);
}

void SkewLieDerivative::apply_second_derivative(const Form&, const Form&, const Form&, Form& y) const { y.fill(0); }

void SkewLieDerivative::apply_second_derivative_transpose(const Form&, const Form&, const Form&, Form& z) const
{
    z.fill(0);
}

void SkewLieDerivative::impose_inflow(Form& alpha) const
{
    if (!bounded_) return;
    if (!alpha.space().same_type_as(*space_))
        throw TypeError(name() + ": form does not match the space " + to_string(space_->type()));
    Form g = space_->zeros();
    inflow_data(alpha, g, false, false);
    // The values become the data exactly: zero, then the data. Adding the difference would round.
    alpha.axpy(-1, times(inflow_mask_, alpha));
    alpha.axpy(1, g);
}

Real SkewLieDerivative::boundary_energy_rate(const Form& alpha) const
{
    if (!bounded_) return 0;
    Form g = space_->zeros(); // the data on the inflow cells
    inflow_data(alpha, g, false, false);
    const Form Bg = times(B_, g);
    if (inflow_ == SkewInflow::Sat) {
        Form a = times(B_, alpha), x = alpha.copy();
        DECLIB_PETSC(VecAbs(a.global_vec()));
        DECLIB_PETSC(VecAbs(x.global_vec()));
        return -0.5 * dot(a, x) - dot(Bg, alpha);
    }
    const Form in = times(inflow_mask_, alpha);
    return -0.5 * (dot(times(B_, alpha), alpha) - dot(times(B_, in), in) + dot(Bg, g));
}

std::string SkewLieDerivative::name() const { return "SkewLieDerivative"; }

} // namespace declib
