#include "declib/operators/skew.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/derived.hpp"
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
    : space_(std::move(space)), inflow_(inflow), B_(space_->zeros()), inflow_mask_(space_->zeros())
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

    // Diagonal forms from the boundary cells.
    DM dm = s.dm();
    auto form_of = [&](auto value) {
        Form f = space_->zeros();
        Vec loc;
        DECLIB_PETSC(DMGetLocalVector(dm, &loc));
        DECLIB_PETSC(VecSet(loc, 0));
        PetscScalar* a;
        DECLIB_PETSC(VecGetArray(loc, &a));
        for (const auto& c : cells_) a[c.local] = value(c);
        DECLIB_PETSC(VecRestoreArray(loc, &a));
        DECLIB_PETSC(DMLocalToGlobal(dm, loc, INSERT_VALUES, f.global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(dm, &loc));
        return f;
    };
    B_ = form_of([](const BoundaryCell& c) { return 2 * c.m * c.d; });
    inflow_mask_ = form_of([](const BoundaryCell& c) { return c.in ? Real(1) : Real(0); });
    if (inflow_ == SkewInflow::Sat) {
        linear_ = S + diagonal(form_of([](const BoundaryCell& c) { return std::abs(c.d); }));
    } else {
        // Zero rows on the inflow cells, which impose_inflow() sets.
        Form keep = space_->zeros();
        keep.fill(1);
        keep.axpy(-1, inflow_mask_);
        linear_ = diagonal(std::move(keep)) *
                  (S + diagonal(form_of([](const BoundaryCell& c) { return c.in ? Real(0) : std::max(c.d, Real(0)); })));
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

    // Diagonals of A_E and M on the owned cells in the boundary planes.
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
    const Form mdiag = diagonal_of(mass(space_));
    const FormSpace& ms = mdiag.space();
    const auto ml = sd::local_layout(ms.dm());
    const auto msl = sd::slots_of(ms.dm(), n);
    const PetscScalar *da, *ma;
    Vec dal = dAE.local_vec(), mal = mdiag.local_vec();
    DECLIB_PETSC(VecGetArrayRead(dal, &da));
    DECLIB_PETSC(VecGetArrayRead(mal, &ma));
    for (const unsigned axes : primal_strata(s)) {
        const int si = sd::stratum_index(axes, n);
        const sd::Box box = sd::owned_cells(dm, axes);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const int q[3] = {i, j, k};
                    bool in_boundary = false;
                    for (int a = 0; a < n; ++a)
                        if (!g.periodic(a) && !((axes >> a) & 1u) && (q[a] == 0 || q[a] == g.last(axes, a)))
                            in_boundary = true;
                    if (!in_boundary) continue;
                    for (int c = 0; c < ncomp; ++c) {
                        BoundaryCell bc;
                        bc.local = l.index(i, j, k, sl.s[si][c]);
                        bc.d = da[bc.local];
                        bc.m = std::abs(ma[ml.index(i, j, k, msl.s[si][c])]);
                        bc.in = bc.d < 0;
                        cells_.push_back(bc);
                    }
                }
    }
    DECLIB_PETSC(VecRestoreArrayRead(mal, &ma));
    DECLIB_PETSC(VecRestoreArrayRead(dal, &da));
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
    DM dm = space_->dm();
    Vec loc;
    DECLIB_PETSC(DMGetLocalVector(dm, &loc));
    DECLIB_PETSC(VecSet(loc, 0));
    PetscScalar* a;
    const PetscScalar* e;
    DECLIB_PETSC(VecGetArray(loc, &a));
    DECLIB_PETSC(VecGetArrayRead(alpha.exterior_vec(), &e));
    for (const auto& c : cells_)
        if (c.in) a[c.local] = 2 * c.d * e[c.local];
    DECLIB_PETSC(VecRestoreArrayRead(alpha.exterior_vec(), &e));
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    Form f = space_->zeros();
    DECLIB_PETSC(DMLocalToGlobal(dm, loc, INSERT_VALUES, f.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &loc));
    y.axpy(1, f);
}

namespace {

// The SAT forcing of the inflow data of the direction (SkewLieDerivative::inflow_data()), with its transpose.
class SatData final : public LinearOperator {
public:
    explicit SatData(const SkewLieDerivative& L) : L_(&L) {}
    const SpacePtr& domain() const noexcept override { return L_->domain(); }
    const SpacePtr& range() const noexcept override { return L_->domain(); }
    void apply(const Form& x, Form& y) const override { L_->inflow_data(x, y, false, true); }
    void apply_transpose(const Form& y, Form& x) const override { L_->inflow_data(y, x, true, true); }
    Mat assemble(MatType type) const override { return detail::ZeroMap(domain(), range()).assemble(type); }
    bool reads_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return "SAT inflow data"; }

private:
    const SkewLieDerivative* L_;
};

} // namespace

OpPtr SkewLieDerivative::jacobian(const Form& alpha) const
{
    // The forcing by the inflow data is linear in them: it carries those of a direction.
    if (bounded_ && inflow_ == SkewInflow::Sat && alpha.has_exterior_values())
        return linear_ + std::make_shared<const SatData>(*this);
    return linear_;
}

void SkewLieDerivative::inflow_data(const Form& in, Form& out, bool transpose, bool sat) const
{
    DECLIB_PETSC(VecSet(out.global_vec(), 0));
    out.clear_data();
    if (!bounded_) return;
    DM dm = space_->dm();
    if (!transpose) {
        Vec e = in.exterior_vec();
        if (!e) return;
        Vec loc;
        DECLIB_PETSC(DMGetLocalVector(dm, &loc));
        DECLIB_PETSC(VecSet(loc, 0));
        PetscScalar* a;
        const PetscScalar* ev;
        DECLIB_PETSC(VecGetArray(loc, &a));
        DECLIB_PETSC(VecGetArrayRead(e, &ev));
        for (const auto& c : cells_)
            if (c.in) a[c.local] = (sat ? 2 * c.d : Real(1)) * ev[c.local];
        DECLIB_PETSC(VecRestoreArrayRead(e, &ev));
        DECLIB_PETSC(VecRestoreArray(loc, &a));
        DECLIB_PETSC(DMLocalToGlobal(dm, loc, INSERT_VALUES, out.global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(dm, &loc));
        return;
    }
    Vec e = out.exterior_vec_mut();
    DECLIB_PETSC(VecSet(e, 0));
    PetscScalar* ev;
    const PetscScalar* w;
    Vec wl = in.local_vec();
    DECLIB_PETSC(VecGetArray(e, &ev));
    DECLIB_PETSC(VecGetArrayRead(wl, &w));
    for (const auto& c : cells_)
        if (c.in) ev[c.local] = (sat ? 2 * c.d : Real(1)) * w[c.local];
    DECLIB_PETSC(VecRestoreArrayRead(wl, &w));
    DECLIB_PETSC(VecRestoreArray(e, &ev));
    // The cells are owned here; their copies on other ranks get the value.
    sd::fold_exterior(dm, e);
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
    DM dm = space_->dm();
    Vec loc;
    DECLIB_PETSC(DMGetLocalVector(dm, &loc));
    DECLIB_PETSC(VecCopy(alpha.local_vec(), loc));
    PetscScalar* a;
    const PetscScalar* e = nullptr;
    DECLIB_PETSC(VecGetArray(loc, &a));
    if (alpha.has_exterior_values()) DECLIB_PETSC(VecGetArrayRead(alpha.exterior_vec(), &e));
    for (const auto& c : cells_)
        if (c.in) a[c.local] = e ? e[c.local] : 0;
    if (e) DECLIB_PETSC(VecRestoreArrayRead(alpha.exterior_vec(), &e));
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    DECLIB_PETSC(DMLocalToGlobal(dm, loc, INSERT_VALUES, alpha.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &loc));
}

Real SkewLieDerivative::boundary_energy_rate(const Form& alpha) const
{
    if (!bounded_) return 0;
    const PetscScalar *a, *e = nullptr;
    Vec al = alpha.local_vec();
    DECLIB_PETSC(VecGetArrayRead(al, &a));
    if (alpha.has_exterior_values()) DECLIB_PETSC(VecGetArrayRead(alpha.exterior_vec(), &e));
    Real r = 0;
    for (const auto& c : cells_) {
        const Real B = 2 * c.m * c.d, x = a[c.local], gv = e ? e[c.local] : 0;
        if (inflow_ == SkewInflow::Sat)
            r -= 0.5 * std::abs(B) * x * x + (c.in ? B * gv * x : 0);
        else
            r -= c.in ? 0.5 * B * gv * gv : 0.5 * B * x * x;
    }
    if (e) DECLIB_PETSC(VecRestoreArrayRead(alpha.exterior_vec(), &e));
    DECLIB_PETSC(VecRestoreArrayRead(al, &a));
    Real total = 0;
    if (MPI_Allreduce(&r, &total, 1, MPIU_REAL, MPI_SUM, PetscObjectComm(reinterpret_cast<PetscObject>(space_->dm()))) !=
        MPI_SUCCESS)
        throw Error("SkewLieDerivative: MPI_Allreduce failed");
    return total;
}

std::string SkewLieDerivative::name() const { return "SkewLieDerivative"; }

} // namespace declib
