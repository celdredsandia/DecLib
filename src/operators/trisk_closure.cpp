// The depth upwinding of the TRiSK mass flux (MassFluxRatio) and the wall
// closure of twisted_on_primal (TriskWallClosure).
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/trisk.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "operators/data_sites.hpp"
#include "operators/node_helpers.hpp"
#include "detail/spaces.hpp"
#include "forms/boundary_writer.hpp"
#include "stag/boundary.hpp"
#include "stag/measure_reader.hpp"
#include "stag/stencil.hpp"
#include "stag/trisk.hpp"
#include "stag/trisk_weno.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "ir/matrix.hpp"
#include "ir/num.hpp"

namespace declib {

namespace detail {

using namespace trisk;

namespace {

// The local indices of the cells outside the domain that this rank owns
// (one copy of each), in a ghosted local vector of dm.
std::vector<int> owned_outside(DM dm)
{
    Vec ones, mark;
    DECLIB_PETSC(DMGetLocalVector(dm, &ones));
    DECLIB_PETSC(DMGetLocalVector(dm, &mark));
    DECLIB_PETSC(VecSet(ones, 1));
    DECLIB_PETSC(VecSet(mark, 0));
    stag::detail::outside_canonical(dm, mark, ones);
    std::vector<int> out;
    PetscInt n = 0;
    const PetscScalar* a;
    DECLIB_PETSC(VecGetLocalSize(mark, &n));
    DECLIB_PETSC(VecGetArrayRead(mark, &a));
    for (PetscInt i = 0; i < n; ++i)
        if (PetscRealPart(a[i]) > 0.5) out.push_back(static_cast<int>(i));
    DECLIB_PETSC(VecRestoreArrayRead(mark, &a));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &mark));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &ones));
    return out;
}

// The global number (plus one) of every point of a ghosted local vector of
// dm, zero outside the domain.
std::vector<Real> local_ids(DM dm)
{
    Vec g, loc;
    DECLIB_PETSC(DMGetGlobalVector(dm, &g));
    DECLIB_PETSC(DMGetLocalVector(dm, &loc));
    PetscInt lo = 0, hi = 0;
    DECLIB_PETSC(VecGetOwnershipRange(g, &lo, &hi));
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(g, &a));
    for (PetscInt i = lo; i < hi; ++i) a[i - lo] = static_cast<Real>(i + 1);
    DECLIB_PETSC(VecRestoreArray(g, &a));
    DECLIB_PETSC(VecSet(loc, 0));
    DECLIB_PETSC(DMGlobalToLocal(dm, g, INSERT_VALUES, loc));
    PetscInt n = 0;
    const PetscScalar* r;
    DECLIB_PETSC(VecGetLocalSize(loc, &n));
    DECLIB_PETSC(VecGetArrayRead(loc, &r));
    std::vector<Real> out(static_cast<std::size_t>(n));
    for (PetscInt i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = PetscRealPart(r[i]);
    DECLIB_PETSC(VecRestoreArrayRead(loc, &r));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &loc));
    DECLIB_PETSC(DMRestoreGlobalVector(dm, &g));
    return out;
}

// Whether a probe pair (a = coefficient times a point's number, b = the
// coefficient) names one point: b nonzero and a / b a whole number.
bool decoded(Real a, Real b)
{
    if (b == 0) {
        if (a != 0) throw Error("TriskWallClosure: probe of the closure data failed (internal error)");
        return false;
    }
    const Real id = a / b;
    if (std::abs(id - std::round(id)) > 1e-6 * std::max(Real(1), std::abs(id)) || std::round(id) < 1)
        throw Error("TriskWallClosure: probe of the closure data failed (internal error)");
    return true;
}

void require_form(const Form& f, const FormType& want, const std::string& who, const char* what)
{
    if (!(f.type() == want))
        throw TypeError(who + ": " + what + " is a " + to_string(f.type()) + ", expected a " + to_string(want));
    require_domain_space(f.space(), who.c_str());
    if (f.space().manifold().dimension() != 2)
        throw TypeError(who + ": TRiSK operators need a two-dimensional grid");
}

// A ghosted local copy of a global vector, read-only.
class LocalCopy {
public:
    LocalCopy(DM dm, Vec global) : dm_(dm)
    {
        DECLIB_PETSC(DMGetLocalVector(dm_, &loc_));
        DECLIB_PETSC(DMGlobalToLocal(dm_, global, INSERT_VALUES, loc_));
        DECLIB_PETSC(VecGetArrayRead(loc_, &a_));
    }
    ~LocalCopy()
    {
        VecRestoreArrayRead(loc_, &a_);
        DMRestoreLocalVector(dm_, &loc_);
    }
    LocalCopy(const LocalCopy&) = delete;
    LocalCopy& operator=(const LocalCopy&) = delete;
    PetscScalar operator[](int i) const { return a_[i]; }

private:
    DM dm_;
    Vec loc_ = nullptr;
    const PetscScalar* a_ = nullptr;
};

// A zeroed local vector written into (or added to) a global vector at the end.
class LocalSum {
public:
    explicit LocalSum(DM dm) : dm_(dm)
    {
        DECLIB_PETSC(DMGetLocalVector(dm_, &loc_));
        DECLIB_PETSC(VecSet(loc_, 0));
        DECLIB_PETSC(VecGetArray(loc_, &a_));
    }
    ~LocalSum()
    {
        if (a_) VecRestoreArray(loc_, &a_);
        DMRestoreLocalVector(dm_, &loc_);
    }
    LocalSum(const LocalSum&) = delete;
    LocalSum& operator=(const LocalSum&) = delete;
    PetscScalar& operator[](int i) { return a_[i]; }
    void add_to(Vec global, bool insert = false)
    {
        DECLIB_PETSC(VecRestoreArray(loc_, &a_));
        a_ = nullptr;
        if (!insert) DECLIB_PETSC(VecSet(global, 0));
        DECLIB_PETSC(DMLocalToGlobal(dm_, loc_, insert ? INSERT_VALUES : ADD_VALUES, global));
    }

private:
    DM dm_;
    Vec loc_ = nullptr;
    PetscScalar* a_ = nullptr;
};

} // namespace

// ------------------------------------------------------------------ ratio

// The geometry of the depth reconstruction: per owned twisted edge, the two
// twisted 2-cells next to it with their incidences and the line of cells
// across it; the Phi weights and the cell measures.
class MassFluxRatioCore {
public:
    MassFluxRatioCore(const FormSpace& t2, MassFluxRatioOptions o) : opt_(o)
    {
        const char* who = "MassFluxRatio";
        const DiscreteManifold& M = t2.manifold();
        t2_ = M.space(2, Orientation::Twisted);
        t1_ = M.space(1, Orientation::Twisted);
        s1_ = M.space(1, Orientation::Straight);
        const TriskGrid g(*t1_, opt_.phi.scheme == PhiScheme::Metric || opt_.phi.scheme == PhiScheme::Blended, who);
        mapping2_ = g.mapping2();
        if (opt_.weno_order != 3 && opt_.weno_order != 5)
            throw TypeError(std::string(who) + ": the WENO order must be 3 or 5");
        if (opt_.reconstruction == DepthReconstruction::Weno) {
            PetscInt sw = 0;
            DECLIB_PETSC(DMStagGetStencilWidth(t2_->dm(), &sw));
            const PetscInt need = opt_.weno_order == 5 ? 3 : 2;
            if (sw < need)
                throw TypeError(std::string(who) + ": WENO depths of order " + std::to_string(opt_.weno_order) +
                                " need a topology stencil width of at least " + std::to_string(need) + ", got " +
                                std::to_string(sw));
        }
        const auto phi = trisk_scheme_phi_coo(*t2_, *t1_, opt_.phi, who);
        phi_ = assemble_trisk(t2_->dm(), t1_->dm(), phi, MATAIJKOKKOS);
        measures_ = trisk_cell_measures(*t2_);

        const auto t1lay = stag::detail::local_layout(t1_->dm());
        const auto s1lay = stag::detail::local_layout(s1_->dm());
        const auto t2lay = stag::detail::local_layout(t2_->dm());
        const auto t1slots = stag::detail::slots_of(t1_->dm(), 2);
        const auto s1slots = stag::detail::slots_of(s1_->dm(), 2);
        const auto t2slots = stag::detail::slots_of(t2_->dm(), 2);
        const unsigned cell_axes = mapping2_ ? 0u : 3u;
        const int t2slot = t2slots.s[stag::detail::stratum_index(cell_axes, 2)][0];
        const auto cell_local = [&](const Cell& c) { return t2lay.index(c.i, c.j, 0, t2slot); };
        // A twisted 2-cell cut by a wall (straight_on_primal: the dual cell of a wall vertex).
        const auto cut = [&](const Cell& c) {
            if (!mapping2_) return false;
            return (!g.periodic(0) && (c.i == 0 || c.i == g.N(0))) || (!g.periodic(1) && (c.j == 0 || c.j == g.N(1)));
        };
        const bool weno = opt_.reconstruction == DepthReconstruction::Weno;
        for (unsigned A = 1; A <= 2; ++A) {
            const auto box = stag::detail::owned_cells(t1_->dm(), A);
            const int tslot = t1slots.s[stag::detail::stratum_index(A, 2)][0];
            const int sslot = s1slots.s[stag::detail::stratum_index(A, 2)][0];
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    Edge e;
                    e.cell = Cell{A, i, j};
                    e.tloc = t1lay.index(i, j, 0, tslot);
                    e.sloc = s1lay.index(i, j, 0, sslot);
                    const std::array<Cell, 2> ends = mapping2_ ? edge_vertices(e.cell) : edge_cells(e.cell);
                    const int axis = mapping2_ ? (A == 1u ? 0 : 1) : (A == 1u ? 1 : 0);
                    for (int s = 0; s < 2; ++s) {
                        const Cell& c = ends[static_cast<std::size_t>(s)];
                        if (!g.present(c) || cut(c)) continue;
                        e.inc[static_cast<std::size_t>(s)] = mapping2_ ? dual_incidence(c, e.cell) : primal_incidence(c, e.cell);
                    }
                    for (int m = 0; m < 6; ++m) {
                        if (!weno && m != 2 && m != 3) continue;
                        const Cell& base = m < 3 ? ends[0] : ends[1];
                        Cell c = base;
                        (axis == 0 ? c.i : c.j) += m < 3 ? m - 2 : m - 3;
                        if (g.present(c) && !cut(c)) e.line[static_cast<std::size_t>(m)] = cell_local(c);
                    }
                    edges_.push_back(e);
                }
        }
    }
    ~MassFluxRatioCore()
    {
        MatDestroy(&phi_);
        VecDestroy(&measures_);
    }
    MassFluxRatioCore(const MassFluxRatioCore&) = delete;
    MassFluxRatioCore& operator=(const MassFluxRatioCore&) = delete;

    const SpacePtr& t2() const noexcept { return t2_; }
    const SpacePtr& t1() const noexcept { return t1_; }
    const SpacePtr& s1() const noexcept { return s1_; }
    const MassFluxRatioOptions& options() const noexcept { return opt_; }

    // The ratio and its stencils at (h, F).
    struct State {
        std::vector<Real> r, he;      // per owned edge
        std::vector<bool> fixed;      // r = 1 there (no reconstruction)
        std::vector<std::array<int, 6>> idx;
        std::vector<std::array<Real, 6>> lam;
        std::vector<std::array<Real, 6>> grad; // d hat / d rho on the line (the WENO weights differentiated)
        Vec rt = nullptr, rs = nullptr; // r on twisted and straight 1-forms
        ~State()
        {
            VecDestroy(&rt);
            VecDestroy(&rs);
        }
    };

    void compute(const Form& h, const Form& F, State& st) const
    {
        const std::size_t n = edges_.size();
        st.r.assign(n, 1);
        st.he.assign(n, 1);
        st.fixed.assign(n, true);
        st.idx.assign(n, {-1, -1, -1, -1, -1, -1});
        st.lam.assign(n, {0, 0, 0, 0, 0, 0});
        st.grad.assign(n, {0, 0, 0, 0, 0, 0});
        if (opt_.reconstruction != DepthReconstruction::Centered) {
            Form rho = t2_->zeros();
            DECLIB_PETSC(VecPointwiseDivide(rho.global_vec(), h.global_vec(), measures_));
            Form he = t1_->zeros();
            DECLIB_PETSC(MatMultTranspose(phi_, rho.global_vec(), he.global_vec()));
            const LocalCopy rl(t2_->dm(), rho.global_vec()), hl(t1_->dm(), he.global_vec()),
                Fl(t1_->dm(), F.global_vec());
            for (std::size_t k = 0; k < n; ++k) {
                const Edge& e = edges_[k];
                st.he[k] = PetscRealPart(hl[e.tloc]);
                if (st.he[k] == 0 || e.inc[0] == 0 || e.inc[1] == 0) continue;
                // The upwind cell: incidence +1 for outflow (F >= 0), -1 otherwise.
                const int want = PetscRealPart(Fl[e.tloc]) >= 0 ? 1 : -1;
                const int up = e.inc[0] == want ? 0 : 1;
                std::array<Real, 6> lam{}, grad{};
                std::array<int, 6> idx{-1, -1, -1, -1, -1, -1};
                bool ok = false;
                if (opt_.reconstruction == DepthReconstruction::Upwind) {
                    idx[0] = e.line[static_cast<std::size_t>(up == 0 ? 2 : 3)];
                    lam[0] = 1;
                    grad[0] = 1;
                    ok = idx[0] >= 0;
                } else {
                    // Left-biased along the line when the flux runs towards its upper end.
                    std::array<Real, 6> q{};
                    std::array<bool, 6> have{};
                    for (int m = 0; m < 6; ++m) {
                        const int mm = up == 0 ? m : 5 - m;
                        have[m] = e.line[mm] >= 0;
                        q[m] = have[m] ? PetscRealPart(rl[e.line[mm]]) : 0;
                    }
                    std::array<Real, 6> w{};
                    int order = opt_.weno_order;
                    ok = weno_left(order, q, have, opt_.weno_epsilon, w);
                    if (!ok && order == 5) {
                        order = 3;
                        ok = weno_left(3, q, have, opt_.weno_epsilon, w);
                    }
                    if (ok) {
                        const std::array<Real, 6> g = weno_gradient(order, q, opt_.weno_epsilon);
                        for (int m = 0; m < 6; ++m) {
                            idx[m] = (w[m] != 0 || g[m] != 0) ? e.line[up == 0 ? m : 5 - m] : -1;
                            lam[m] = w[m];
                            grad[m] = g[m];
                        }
                    }
                }
                if (!ok) continue;
                Real hat = 0;
                for (int m = 0; m < 6; ++m)
                    if (idx[m] >= 0) hat += lam[m] * PetscRealPart(rl[idx[m]]);
                st.r[k] = hat / st.he[k];
                st.fixed[k] = false;
                st.idx[k] = idx;
                st.lam[k] = lam;
                st.grad[k] = grad;
            }
        }
        VecDestroy(&st.rt);
        VecDestroy(&st.rs);
        DECLIB_PETSC(DMCreateGlobalVector(t1_->dm(), &st.rt));
        DECLIB_PETSC(DMCreateGlobalVector(s1_->dm(), &st.rs));
        LocalSum lt(t1_->dm()), ls(s1_->dm());
        for (std::size_t k = 0; k < n; ++k) {
            lt[edges_[k].tloc] = st.r[k];
            ls[edges_[k].sloc] = st.r[k];
        }
        lt.add_to(st.rt, true);
        ls.add_to(st.rs, true);
    }

    // y = G (dr/dh dh), dh a global twisted 2-form vector; G and y twisted 1-forms, or straight ones (the
    // gradient factor) with `straight`.
    // With `exact`, the WENO weights differentiated (else frozen).
    void derivative(const State& st, Vec G, Vec dh, Vec y, bool straight = false, bool exact = false) const
    {
        Form drho = t2_->zeros();
        DECLIB_PETSC(VecPointwiseDivide(drho.global_vec(), dh, measures_));
        Form dhe = t1_->zeros();
        DECLIB_PETSC(MatMultTranspose(phi_, drho.global_vec(), dhe.global_vec()));
        DM gdm = straight ? s1_->dm() : t1_->dm();
        const LocalCopy rl(t2_->dm(), drho.global_vec()), hl(t1_->dm(), dhe.global_vec()), Gl(gdm, G);
        LocalSum out(gdm);
        for (std::size_t k = 0; k < edges_.size(); ++k) {
            if (st.fixed[k]) continue;
            Real dhat = 0;
            const auto& lam = exact ? st.grad[k] : st.lam[k];
            for (int m = 0; m < 6; ++m)
                if (st.idx[k][m] >= 0) dhat += lam[m] * PetscRealPart(rl[st.idx[k][m]]);
            const int t = edges_[k].tloc, g = straight ? edges_[k].sloc : t;
            out[g] = Gl[g] * (dhat - st.r[k] * PetscRealPart(hl[t])) / st.he[k];
        }
        out.add_to(y, true);
    }

    // z = (dr/dh)^T (G w), G and w as in derivative().
    void derivative_transpose(const State& st, Vec G, Vec w, Vec z, bool straight = false, bool exact = false) const
    {
        DM gdm = straight ? s1_->dm() : t1_->dm();
        const LocalCopy Gl(gdm, G), wl(gdm, w);
        LocalSum lam(t2_->dm());
        LocalSum ra(t1_->dm());
        for (std::size_t k = 0; k < edges_.size(); ++k) {
            if (st.fixed[k]) continue;
            const int t = edges_[k].tloc, g = straight ? edges_[k].sloc : t;
            const PetscScalar a = Gl[g] * wl[g] / st.he[k];
            const auto& wk = exact ? st.grad[k] : st.lam[k];
            for (int m = 0; m < 6; ++m)
                if (st.idx[k][m] >= 0) lam[st.idx[k][m]] += wk[m] * a;
            ra[t] = st.r[k] * a;
        }
        Form zr = t2_->zeros();
        lam.add_to(zr.global_vec());
        Form rav = t1_->zeros();
        ra.add_to(rav.global_vec(), true);
        Form phir = t2_->zeros();
        DECLIB_PETSC(MatMult(phi_, rav.global_vec(), phir.global_vec()));
        DECLIB_PETSC(VecAXPY(zr.global_vec(), -1, phir.global_vec()));
        DECLIB_PETSC(VecPointwiseDivide(z, zr.global_vec(), measures_));
    }

    // The pieces of the stencil representation (rows on the owned twisted
    // edges; built on first use, collective): the edge depth h_e = Phi^T (h / |c|),
    // the incidences of the two cells, the line of densities h / |c|.
    struct Lowering {
        bool ok = false;
        std::shared_ptr<const ir::MatrixStencil> depth, inc0, inc1;
        std::array<std::shared_ptr<const ir::MatrixStencil>, 6> line;
    };
    const Lowering& lowering() const
    {
        std::call_once(lowered_once_, [&] { build_lowering(); });
        return lowering_;
    }

private:
    void build_lowering() const
    {
        using LR = ir::MatrixStencil::LocalRow;
        using MS = ir::MatrixStencil;
        Lowering L;
        bool ok = true;
        {
            Mat PT = nullptr;
            DECLIB_PETSC(MatTranspose(phi_, MAT_INITIAL_MATRIX, &PT));
            Vec inv = nullptr;
            DECLIB_PETSC(VecDuplicate(measures_, &inv));
            DECLIB_PETSC(VecCopy(measures_, inv));
            DECLIB_PETSC(VecReciprocal(inv));
            DECLIB_PETSC(MatDiagonalScale(PT, nullptr, inv));
            L.depth = MS::create(PT, t1_->dm(), t2_->dm(), 2, "mass-flux-ratio edge depth");
            DECLIB_PETSC(VecDestroy(&inv));
            DECLIB_PETSC(MatDestroy(&PT));
            if (!L.depth) ok = false;
        }
        const LocalCopy ml(t2_->dm(), measures_);
        std::vector<LR> i0, i1;
        std::array<std::vector<LR>, 6> line;
        for (const Edge& e : edges_) {
            LR r;
            r.element[0] = e.cell.i;
            r.element[1] = e.cell.j;
            r.stratum = e.cell.axes;
            LR a = r, b = r;
            a.entries.push_back({e.tloc, static_cast<Scalar>(e.inc[0])});
            b.entries.push_back({e.tloc, static_cast<Scalar>(e.inc[1])});
            i0.push_back(std::move(a));
            i1.push_back(std::move(b));
            for (int m = 0; m < 6; ++m) {
                LR c = r;
                const int cell = e.line[static_cast<std::size_t>(m)];
                if (cell >= 0) c.entries.push_back({cell, Scalar(1) / ml[cell]});
                line[static_cast<std::size_t>(m)].push_back(std::move(c));
            }
        }
        const auto make = [&](const std::vector<LR>& rows, DM col, const char* what) {
            auto S = MS::create_local(rows, t1_->dm(), col, 2, what);
            if (!S) ok = false;
            return S;
        };
        L.inc0 = make(i0, t1_->dm(), "mass-flux-ratio incidences");
        L.inc1 = make(i1, t1_->dm(), "mass-flux-ratio incidences");
        for (int m = 0; m < 6; ++m)
            L.line[static_cast<std::size_t>(m)] = make(line[static_cast<std::size_t>(m)], t2_->dm(), "mass-flux-ratio line");
        L.ok = ok;
        lowering_ = std::move(L);
    }
    mutable std::once_flag lowered_once_;
    mutable Lowering lowering_;

    struct Edge {
        Cell cell;
        int tloc = 0, sloc = 0;
        std::array<int, 2> inc{0, 0};                  // incidences of the two cells (0: absent or cut)
        std::array<int, 6> line{-1, -1, -1, -1, -1, -1}; // cells across the edge; 2, 3 next to it
    };
    MassFluxRatioOptions opt_;
    SpacePtr t2_, t1_, s1_;
    bool mapping2_ = false;
    Mat phi_ = nullptr;
    Vec measures_ = nullptr;
    std::vector<Edge> edges_;
};

using RatioCorePtr = std::shared_ptr<const MassFluxRatioCore>;

// The state of a ratio, recomputed when h or F change.
class MassFluxRatioCache {
public:
    MassFluxRatioCache(RatioCorePtr core, const Form& h, const Form& F) : core_(std::move(core)), h_(&h), F_(&F) {}
    PetscObjectState key() const { return h_->state() + F_->state(); }
    const MassFluxRatioCore::State& get() const
    {
        const PetscObjectState k = key();
        if (!have_ || k != key_) {
            core_->compute(*h_, *F_, st_);
            have_ = true;
            key_ = k;
        }
        return st_;
    }

private:
    RatioCorePtr core_;
    const Form* h_;
    const Form* F_;
    mutable MassFluxRatioCore::State st_;
    mutable bool have_ = false;
    mutable PetscObjectState key_ = 0;
};

namespace {

// r on straight 1-forms (the pairing adjoint of the ratio).
class StraightRatio final : public LinearOperator {
public:
    StraightRatio(RatioCorePtr core, std::shared_ptr<const MassFluxRatioCache> cache)
        : core_(std::move(core)), cache_(std::move(cache))
    {
    }
    const SpacePtr& domain() const noexcept override { return core_->s1(); }
    const SpacePtr& range() const noexcept override { return core_->s1(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(VecPointwiseMult(y.global_vec(), x.global_vec(), cache_->get().rs));
    }
    void apply_transpose(const Form& y, Form& x) const override { apply(y, x); }
    bool is_diagonal() const noexcept override { return true; }
    std::string name() const override { return "mass-flux-ratio (straight)"; }

protected:
    PetscObjectState cache_key() const override { return cache_->key(); }

private:
    RatioCorePtr core_;
    std::shared_ptr<const MassFluxRatioCache> cache_;
};

// dh -> (dr/dh dh) G, G a twisted 1-form or (straight) a straight one.
class RatioMassDerivative final : public LinearOperator {
public:
    RatioMassDerivative(RatioCorePtr core, std::shared_ptr<const MassFluxRatioCache> cache, const Form& G,
                        bool straight, bool exact = false)
        : core_(std::move(core)), cache_(std::move(cache)), G_(&G), straight_(straight), exact_(exact)
    {
    }
    const SpacePtr& domain() const noexcept override { return core_->t2(); }
    const SpacePtr& range() const noexcept override { return straight_ ? core_->s1() : core_->t1(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        core_->derivative(cache_->get(), G_->global_vec(), x.global_vec(), y.global_vec(), straight_, exact_);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        core_->derivative_transpose(cache_->get(), G_->global_vec(), y.global_vec(), x.global_vec(), straight_,
                                    exact_);
    }
    std::string name() const override
    {
        return exact_ ? "mass-flux-ratio mass derivative (exact)" : "mass-flux-ratio mass derivative";
    }

protected:
    PetscObjectState cache_key() const override { return cache_->key() + G_->state(); }

private:
    RatioCorePtr core_;
    std::shared_ptr<const MassFluxRatioCache> cache_;
    const Form* G_;
    bool straight_;
    bool exact_;
};

} // namespace

// ------------------------------------------------------------------ wall closure

class TriskWallClosureCore {
public:
    TriskWallClosureCore(SpacePtr s1, std::vector<BoundaryRegion> open) : s1_(std::move(s1)), open_(std::move(open))
    {
        const char* who = "TriskWallClosure";
        require_domain_space(*s1_, who);
        const FormType want{1, Orientation::Straight, Bundle::scalar()};
        if (!(s1_->type() == want))
            throw TypeError(std::string(who) + ": expected a space of " + to_string(want) + "s, got " +
                            to_string(s1_->type()) + "s");
        const TriskGrid g(*s1_, false, who);
        if (g.mapping2())
            throw TypeError(std::string(who) + ": the wall closure is for GridMapping::twisted_on_primal() "
                                               "(with straight_on_primal the walls take QWallRule)");
        if (g.wall_loops() == 0) throw TypeError(std::string(who) + ": the grid has no walls");
        const OpenFaces faces(g, open_, who);
        const DiscreteManifold& M = s1_->manifold();
        s0_ = M.space(0, Orientation::Straight);
        t0_ = M.space(0, Orientation::Twisted);
        t1_ = M.space(1, Orientation::Twisted);
        d0_ = ExteriorDerivative::create(s0_);
        dbd_ = BoundaryExteriorDerivative::create(s0_->boundary_space());
        bs1_ = s1_->boundary_space();
        if (!dbd_->range()->same_type_as(*bs1_))
            throw Error("TriskWallClosure: boundary spaces do not match (internal error)");
        const auto s1lay = stag::detail::local_layout(s1_->dm());
        const auto s0lay = stag::detail::local_layout(s0_->dm());
        const auto t1lay = stag::detail::local_layout(t1_->dm());
        const auto t0lay = stag::detail::local_layout(t0_->dm());
        const auto s1slots = stag::detail::slots_of(s1_->dm(), 2);
        const auto s0slots = stag::detail::slots_of(s0_->dm(), 2);
        const auto t1slots = stag::detail::slots_of(t1_->dm(), 2);
        const auto t0slots = stag::detail::slots_of(t0_->dm(), 2);
        const int bslot = s0slots.s[stag::detail::stratum_index(3u, 2)][0];
        const int vslot = t0slots.s[stag::detail::stratum_index(0u, 2)][0];
        const Geometry& geo = M.geometry();
        const MeasureReader lengths(geo.measure(t1_->cells()), 2);
        for (unsigned A = 1; A <= 2; ++A) {
            const auto box = stag::detail::owned_cells(s1_->dm(), A);
            const int slot = s1slots.s[stag::detail::stratum_index(A, 2)][0];
            const int tslot = t1slots.s[stag::detail::stratum_index(A, 2)][0];
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const Cell e{A, i, j};
                    if (!g.wall_edge(e)) continue;
                    // The wall-edge midpoint: the dual vertex just outside the wall.
                    const Cell b = A == 1u ? Cell{3u, i, j == 0 ? -1 : g.N(1)} : Cell{3u, i == 0 ? -1 : g.N(0), j};
                    Wall w{s1lay.index(i, j, 0, slot), s0lay.index(b.i, b.j, 0, bslot), 0};
                    // The cell inside, the other end of the wall-crossing edge.
                    const Cell c = A == 1u ? Cell{3u, i, j == 0 ? 0 : g.N(1) - 1} : Cell{3u, i == 0 ? 0 : g.N(0) - 1, j};
                    w.inner = s0lay.index(c.i, c.j, 0, bslot);
                    w.bi = b.i;
                    w.bj = b.j;
                    if (faces.edge(g, e)) {
                        w.open = true;
                        w.flux = t1lay.index(i, j, 0, tslot);
                        const auto cells = edge_cells(e);
                        const Cell& c = g.present(cells[0]) ? cells[0] : cells[1];
                        w.outward = primal_incidence(c, e);
                        const auto ends = edge_vertices(e);
                        for (int k = 0; k < 2; ++k)
                            w.ends[static_cast<std::size_t>(k)] =
                                t0lay.index(ends[static_cast<std::size_t>(k)].i, ends[static_cast<std::size_t>(k)].j, 0,
                                            vslot);
                        const int idx[3] = {i, j, 0};
                        w.length = lengths(A, idx);
                    }
                    walls_.push_back(w);
                }
        }
        any_open_ = faces.any();
        for (int a = 0; a < 2; ++a) {
            N_[a] = g.N(a);
            periodic_[a] = g.periodic(a);
        }
        // The coefficient of each wall value in dB on its wall-crossing edge.
        Form one = s0_->zeros();
        write_walls(one, std::vector<Real>(walls_.size(), 1), false);
        Form d1 = s1_->zeros();
        d0_->apply(one, d1);
        const LocalCopy dl(s1_->dm(), d1.global_vec());
        for (Wall& w : walls_) {
            w.sign = PetscRealPart(dl[w.edge]);
            if (std::abs(w.sign) < 0.5) throw Error("TriskWallClosure: wall value not read (internal error)");
        }
        if (any_open_) {
            // The coefficient of each boundary value of u_b in the vorticity of
            // the dual cell of its boundary vertex: d of a velocity with all
            // boundary values 1 and zero owned values, in the layout of the
            // twisted 0-forms (paired with the straight 2-forms).
            Form u = s1_->zeros();
            Form ones = bs1_->zeros();
            DECLIB_PETSC(VecSet(ones.global_vec(), 1));
            u.set_boundary_values(ones);
            const OpPtr d1op = ExteriorDerivative::create(s1_);
            Form du = d1op->range()->zeros();
            d1op->apply(u, du);
            inc_.emplace(t0_->zeros());
            DECLIB_PETSC(VecCopy(du.global_vec(), inc_->global_vec()));
            const Form trace = inc_->boundary_values();
            PetscInt nb = 0, nt = 0;
            DECLIB_PETSC(VecGetLocalSize(trace.global_vec(), &nt));
            DECLIB_PETSC(VecGetLocalSize(ones.global_vec(), &nb));
            if (nb != nt) throw Error("TriskWallClosure: boundary layouts do not match (internal error)");
        }
    }

    const SpacePtr& s1() const noexcept { return s1_; }
    const SpacePtr& s0() const noexcept { return s0_; }
    const SpacePtr& t0() const noexcept { return t0_; }
    const SpacePtr& t1() const noexcept { return t1_; }
    const SpacePtr& bs1() const noexcept { return bs1_; }
    const std::vector<BoundaryRegion>& open() const noexcept { return open_; }

    void set_wall_bernoulli(const Form& QF, Form& B) const
    {
        // The open values are data: keep them.
        std::vector<Real> bw(walls_.size(), 0);
        {
            Vec loc = B.local_vec();
            const PetscScalar* a;
            DECLIB_PETSC(VecGetArrayRead(loc, &a));
            for (std::size_t k = 0; k < walls_.size(); ++k)
                if (walls_[k].open) bw[k] = PetscRealPart(a[walls_[k].point]);
            DECLIB_PETSC(VecRestoreArrayRead(loc, &a));
        }
        // r = QF + dB with zero wall values; B_w = -r / sign on each closed wall-crossing edge.
        Form b0 = s0_->zeros();
        DECLIB_PETSC(VecCopy(B.global_vec(), b0.global_vec()));
        Form r = s1_->zeros();
        d0_->apply(b0, r);
        DECLIB_PETSC(VecAXPY(r.global_vec(), 1, QF.global_vec()));
        const LocalCopy rl(s1_->dm(), r.global_vec());
        for (std::size_t k = 0; k < walls_.size(); ++k)
            if (!walls_[k].open) bw[k] = -PetscRealPart(rl[walls_[k].edge]) / walls_[k].sign;
        B.clear_boundary_values();
        write_walls(B, bw, false);
    }

    void set_radiation_bernoulli(const Form& F, Real gravity, Real depth, Form& B) const
    {
        const Real c = std::sqrt(gravity * depth);
        const LocalCopy Fl(t1_->dm(), F.global_vec());
        std::vector<Real> bw(walls_.size(), 0);
        for (std::size_t k = 0; k < walls_.size(); ++k) {
            const Wall& w = walls_[k];
            if (!w.open) continue;
            const Real lam = w.length * c / gravity;
            bw[k] = gravity * depth + w.outward * PetscRealPart(Fl[w.flux]) / lam;
        }
        write_walls(B, bw, true);
    }

    void wall_circulation_tendency(const Form& B, Form& ub_t) const
    {
        const Form bb = B.boundary_values();
        dbd_->apply(bb, ub_t);
        ub_t.scale(-1);
    }

    Form core_tendency(const Form& B) const
    {
        Form out = bs1_->zeros();
        wall_circulation_tendency(B, out);
        return out;
    }

    // ub_t -= the PV flux of the open edges: each sends - q_w F_out / 2 into
    // the vorticity of the dual cells of its two end vertices.
    void add_open_circulation(const Form& q, const Form& F, const Form& q_in, Form& ub_t) const
    {
        if (!any_open_) return;
        const LocalCopy Fl(t1_->dm(), F.global_vec()), ql(t0_->dm(), q.global_vec()),
            qil(t0_->dm(), q_in.global_vec());
        LocalSum P(t0_->dm());
        for (const Wall& w : walls_) {
            if (!w.open) continue;
            const PetscScalar Fout = static_cast<Real>(w.outward) * Fl[w.flux];
            const LocalCopy& src = PetscRealPart(Fout) < 0 ? qil : ql;
            const PetscScalar qw = Real(0.5) * (src[w.ends[0]] + src[w.ends[1]]);
            for (int e : w.ends) P[e] += -Real(0.5) * qw * Fout;
        }
        Form p = t0_->zeros();
        P.add_to(p.global_vec());
        add_vertex_values(p, ub_t);
    }

    // ub_t += the trace of p divided by the coefficient of u_b in the
    // vorticity of each boundary vertex (zero off the boundary).
    void add_vertex_values(Form& p, Form& ub_t) const
    {
        {
            PetscScalar* pa;
            const PetscScalar* ia;
            PetscInt n = 0;
            DECLIB_PETSC(VecGetLocalSize(p.global_vec(), &n));
            DECLIB_PETSC(VecGetArray(p.global_vec(), &pa));
            DECLIB_PETSC(VecGetArrayRead(inc_->global_vec(), &ia));
            for (PetscInt i = 0; i < n; ++i) pa[i] = std::abs(ia[i]) > 0.5 ? pa[i] / ia[i] : PetscScalar(0);
            DECLIB_PETSC(VecRestoreArrayRead(inc_->global_vec(), &ia));
            DECLIB_PETSC(VecRestoreArray(p.global_vec(), &pa));
        }
        const Form trace = p.boundary_values();
        DECLIB_PETSC(VecAXPY(ub_t.global_vec(), 1, trace.global_vec()));
    }

    // ---- graph nodes (data_sites.hpp): the closure's natural data as sites.

    // (QF, B) -> B with B_w on every wall: B_c - QF_e / sign on the closed
    // wall-crossing edges, the data of B on the open ones.
    std::shared_ptr<const DataSiteSpec> bernoulli_spec() const
    {
        auto spec = std::make_shared<DataSiteSpec>();
        spec->name = "TriskWallClosure wall Bernoulli";
        spec->inputs = {s1_, s0_};
        spec->range = s0_;
        spec->base = 1;
        spec->keep_data = false;
        spec->reads_data = {false, any_open_};
        for (const Wall& w : walls_) {
            DataSite site;
            site.index = w.point;
            SitePart part;
            if (w.open)
                part.terms.push_back(SiteTerm{1, SiteRead{1, w.point}, {}});
            else {
                part.terms.push_back(SiteTerm{1, SiteRead{1, w.inner}, {}});
                part.terms.push_back(SiteTerm{-1 / w.sign, SiteRead{0, w.edge}, {}});
            }
            site.parts.push_back(std::move(part));
            spec->sites.push_back(std::move(site));
        }
        return spec;
    }

    // (F, B) -> B with the radiation values g H + F_out / lambda on the open walls.
    std::shared_ptr<const DataSiteSpec> radiation_spec(Real gravity, Real depth) const
    {
        auto spec = std::make_shared<DataSiteSpec>();
        spec->name = "TriskWallClosure radiation Bernoulli";
        spec->inputs = {t1_, s0_};
        spec->range = s0_;
        spec->base = 1;
        spec->keep_data = true;
        spec->reads_data = {false, false};
        const Real c = std::sqrt(gravity * depth);
        for (const Wall& w : walls_) {
            if (!w.open) continue;
            DataSite site;
            site.index = w.point;
            site.constant = gravity * depth;
            const Real lam = w.length * c / gravity;
            SitePart part;
            part.terms.push_back(SiteTerm{w.outward / lam, SiteRead{0, w.flux}, {}});
            site.parts.push_back(std::move(part));
            spec->sites.push_back(std::move(site));
        }
        return spec;
    }

    // B (and q, F, q_in with open faces) -> the straight 1-form with zero
    // owned values and the wall circulation tendency as its natural data.
    // Each datum's dependence on the wall values (and the open edges' PV
    // flux on the boundary vertices) is read off wall_circulation_tendency()
    // by probing: the values of one colour of midpoints at a time, once as
    // their numbers and once as ones.
    std::shared_ptr<const DataSiteSpec> tendency_spec() const
    {
        auto spec = std::make_shared<DataSiteSpec>();
        spec->name = any_open_ ? "TriskWallClosure circulation tendency (open faces)"
                               : "TriskWallClosure circulation tendency";
        // Input 0 is the velocity tendency, whose owned values the result keeps.
        spec->range = s1_;
        spec->base = 0;
        spec->keep_data = false;
        if (any_open_) {
            spec->inputs = {s1_, s0_, t0_, t1_, t0_};
            spec->reads_data = {false, true, false, false, false};
        } else {
            spec->inputs = {s1_, s0_};
            spec->reads_data = {false, true};
        }
        DM dm1 = s1_->dm(), dm0 = s0_->dm();
        const std::vector<int> sites = owned_outside(dm1);
        std::vector<std::vector<SitePart>> parts(sites.size());
        std::vector<SitePart> closed(sites.size());
        // The midpoints' numbers and where this rank holds them.
        PetscInt n = static_cast<PetscInt>(walls_.size()), first = 0;
        DECLIB_PETSC(MPI_Exscan(&n, &first, 1, MPIU_INT, MPI_SUM, PetscObjectComm(reinterpret_cast<PetscObject>(dm0))));
        int rank = 0;
        DECLIB_PETSC(MPI_Comm_rank(PetscObjectComm(reinterpret_cast<PetscObject>(dm0)), &rank));
        if (rank == 0) first = 0;
        std::map<long, int> point_of;
        {
            Vec loc;
            DECLIB_PETSC(DMGetLocalVector(dm0, &loc));
            DECLIB_PETSC(VecSet(loc, 0));
            PetscScalar* a;
            DECLIB_PETSC(VecGetArray(loc, &a));
            for (std::size_t k = 0; k < walls_.size(); ++k) a[walls_[k].point] = static_cast<Real>(first + k + 1);
            DECLIB_PETSC(VecRestoreArray(loc, &a));
            stag::detail::exchange_boundary_ghosts(dm0, loc);
            const PetscScalar* r;
            PetscInt m = 0;
            DECLIB_PETSC(VecGetLocalSize(loc, &m));
            DECLIB_PETSC(VecGetArrayRead(loc, &r));
            for (PetscInt i = 0; i < m; ++i) {
                const long id = std::lround(PetscRealPart(r[i]));
                if (id > 0 && PetscRealPart(r[i]) == static_cast<Real>(id)) point_of.emplace(id, static_cast<int>(i));
            }
            DECLIB_PETSC(VecRestoreArrayRead(loc, &r));
            DECLIB_PETSC(DMRestoreLocalVector(dm0, &loc));
        }
        // The response of the data of a straight 1-form to wall values v of the midpoints of colour c.
        const auto respond = [&](const std::vector<Real>& v) {
            Form B = s0_->zeros();
            write_walls(B, v, false);
            Form y = s1_->zeros();
            y.set_boundary_values(core_tendency(B));
            std::vector<Real> out(sites.size());
            const PetscScalar* r;
            Vec loc = y.local_vec();
            DECLIB_PETSC(VecGetArrayRead(loc, &r));
            for (std::size_t k = 0; k < sites.size(); ++k) out[k] = PetscRealPart(r[sites[k]]);
            DECLIB_PETSC(VecRestoreArrayRead(loc, &r));
            return out;
        };
        int colours = 0;
        for (const Wall& w : walls_) colours = std::max(colours, colour(w) + 1);
        int all = 0;
        DECLIB_PETSC(MPI_Allreduce(&colours, &all, 1, MPI_INT, MPI_MAX, PetscObjectComm(reinterpret_cast<PetscObject>(dm0))));
        for (int c = 0; c < all; ++c) {
            std::vector<Real> ids(walls_.size(), 0), ones(walls_.size(), 0);
            for (std::size_t k = 0; k < walls_.size(); ++k)
                if (colour(walls_[k]) == c) {
                    ids[k] = static_cast<Real>(first + k + 1);
                    ones[k] = 1;
                }
            const std::vector<Real> a = respond(ids), b = respond(ones);
            for (std::size_t k = 0; k < sites.size(); ++k)
                if (decoded(a[k], b[k])) {
                    const auto it = point_of.find(std::lround(a[k] / b[k]));
                    if (it == point_of.end())
                        throw Error("TriskWallClosure: wall value beyond the ghost layers (internal error)");
                    closed[k].terms.push_back(SiteTerm{b[k], SiteRead{1, it->second}, {}});
                }
        }
        for (std::size_t k = 0; k < sites.size(); ++k)
            if (!closed[k].terms.empty()) parts[k].push_back(std::move(closed[k]));
        if (any_open_) add_open_parts(sites, parts);
        for (std::size_t k = 0; k < sites.size(); ++k) {
            if (parts[k].empty()) continue;
            DataSite site;
            site.index = sites[k];
            site.parts = std::move(parts[k]);
            spec->sites.push_back(std::move(site));
        }
        return spec;
    }

    // The PV flux of the open edges: each sends -q_w F_out / 2 into the
    // vorticity of its two end vertices (q_w the mean of the ends, of q_in
    // where the flux enters), which the tendency reads through the boundary
    // vertex of each datum (probed: the vertices' numbers, then ones).
    void add_open_parts(const std::vector<int>& sites, std::vector<std::vector<SitePart>>& parts) const
    {
        DM dt0 = t0_->dm(), dt1 = t1_->dm();
        const std::vector<Real> vid = local_ids(dt0), fid = local_ids(dt1);
        const auto respond = [&](bool ids) {
            Form p = t0_->zeros();
            PetscInt lo = 0, hi = 0;
            DECLIB_PETSC(VecGetOwnershipRange(p.global_vec(), &lo, &hi));
            PetscScalar* a;
            DECLIB_PETSC(VecGetArray(p.global_vec(), &a));
            for (PetscInt i = lo; i < hi; ++i) a[i - lo] = ids ? static_cast<Real>(i + 1) : Real(1);
            DECLIB_PETSC(VecRestoreArray(p.global_vec(), &a));
            Form ub = bs1_->zeros();
            add_vertex_values(p, ub);
            Form y = s1_->zeros();
            y.set_boundary_values(ub);
            std::vector<Real> out(sites.size());
            const PetscScalar* r;
            Vec loc = y.local_vec();
            DECLIB_PETSC(VecGetArrayRead(loc, &r));
            for (std::size_t k = 0; k < sites.size(); ++k) out[k] = PetscRealPart(r[sites[k]]);
            DECLIB_PETSC(VecRestoreArrayRead(loc, &r));
            return out;
        };
        const std::vector<Real> a = respond(true), b = respond(false);
        // The open edges this rank sees (owned and one layer of ghosts), once each.
        const TriskGrid g(*s1_, false, "TriskWallClosure");
        const OpenFaces faces(g, open_, "TriskWallClosure");
        const auto t1lay = stag::detail::local_layout(dt1);
        const auto t0lay = stag::detail::local_layout(dt0);
        const auto t1slots = stag::detail::slots_of(dt1, 2);
        const auto t0slots = stag::detail::slots_of(dt0, 2);
        const int vslot = t0slots.s[stag::detail::stratum_index(0u, 2)][0];
        PetscInt gx = 0, gy = 0, gz = 0, gm = 0, gn = 0, gp = 0;
        DECLIB_PETSC(DMStagGetGhostCorners(dt0, &gx, &gy, &gz, &gm, &gn, &gp));
        PetscBool last[3] = {PETSC_FALSE, PETSC_FALSE, PETSC_FALSE};
        DECLIB_PETSC(DMStagGetIsLastRank(dt0, &last[0], &last[1], &last[2]));
        const PetscInt top[2] = {gx + gm + (last[0] && !periodic_[0] ? 1 : 0), gy + gn + (last[1] && !periodic_[1] ? 1 : 0)};
        const auto local = [&](int i, int j) { return i >= gx && i < top[0] && j >= gy && j < top[1]; };
        struct Open {
            int flux, outward;
            std::array<int, 2> ends;
            std::array<long, 2> end_ids;
        };
        std::map<long, Open> edges;
        for (unsigned A = 1; A <= 2; ++A) {
            const int tslot = t1slots.s[stag::detail::stratum_index(A, 2)][0];
            for (int j = static_cast<int>(gy); j < top[1]; ++j)
                for (int i = static_cast<int>(gx); i < top[0]; ++i) {
                    // Domain edges only along the bounded axes.
                    if (!periodic_[0] && (i < 0 || i > N_[0] - (A == 1u ? 1 : 0))) continue;
                    if (!periodic_[1] && (j < 0 || j > N_[1] - (A == 2u ? 1 : 0))) continue;
                    const Cell e{A, i, j};
                    if (!g.wall_edge(e) || !faces.edge(g, e)) continue;
                    const auto ends = edge_vertices(e);
                    if (!local(ends[0].i, ends[0].j) || !local(ends[1].i, ends[1].j)) continue;
                    Open o{};
                    o.flux = t1lay.index(i, j, 0, tslot);
                    const auto cells = edge_cells(e);
                    const Cell& c = g.present(cells[0]) ? cells[0] : cells[1];
                    o.outward = primal_incidence(c, e);
                    for (int k = 0; k < 2; ++k) {
                        const auto ku = static_cast<std::size_t>(k);
                        o.ends[ku] = t0lay.index(ends[ku].i, ends[ku].j, 0, vslot);
                        o.end_ids[ku] = std::lround(vid[static_cast<std::size_t>(o.ends[ku])]);
                    }
                    edges.emplace(std::lround(fid[static_cast<std::size_t>(o.flux)]), o);
                }
        }
        for (std::size_t k = 0; k < sites.size(); ++k) {
            if (!decoded(a[k], b[k])) continue;
            const long v = std::lround(a[k] / b[k]);
            for (const auto& [id, o] : edges) {
                if (o.end_ids[0] != v && o.end_ids[1] != v) continue;
                SitePart part;
                part.cond.push_back(SiteTerm{static_cast<Real>(o.outward), SiteRead{3, o.flux}, {}});
                for (int end : o.ends) {
                    const Real coef = b[k] * Real(-0.25) * o.outward;
                    part.terms.push_back(SiteTerm{coef, SiteRead{3, o.flux}, SiteRead{2, end}});
                    part.alt.push_back(SiteTerm{coef, SiteRead{3, o.flux}, SiteRead{4, end}});
                }
                parts[k].push_back(std::move(part));
            }
        }
    }

private:
    struct Wall {
        int edge = 0;  // wall-crossing edge, straight 1-form local index
        int point = 0; // wall-edge midpoint, straight 0-form local index
        Real sign = 0;
        int inner = 0;      // the cell inside (straight 0-form local index)
        int bi = 0, bj = 0; // the midpoint's cell
        bool open = false;
        int flux = 0;                // open: the flux, twisted 1-form local index
        int outward = 0;             // open: the sign of the outward flux
        std::array<int, 2> ends{};   // open: the end vertices, twisted 0-form local indices
        Real length = 0;             // open: the length of the primal edge
    };

    // Writes the values of a straight 0-form at wall-edge midpoints into its
    // natural data: every wall, or (`open_only`) the open ones.
    void write_walls(Form& f, const std::vector<Real>& v, bool open_only) const
    {
        Vec loc = f.local_vec();
        PetscScalar* a;
        DECLIB_PETSC(VecGetArray(loc, &a));
        for (std::size_t k = 0; k < walls_.size(); ++k)
            if (!open_only || walls_[k].open) a[walls_[k].point] = v[k];
        DECLIB_PETSC(VecRestoreArray(loc, &a));
        FormBoundaryWriter::mark(f);
    }

    // A colour per midpoint such that two midpoints at most one cell apart differ.
    [[nodiscard]] int colour(const Wall& w) const
    {
        const auto c = [&](int i, int a) {
            if (periodic_[a] && i == N_[a] - 1 && N_[a] % 3 == 1) return 3;
            return ((i % 3) + 3) % 3;
        };
        return c(w.bi, 0) + 4 * c(w.bj, 1);
    }

    SpacePtr s1_, s0_, t0_, t1_, bs1_;
    std::array<int, 2> N_{};
    std::array<bool, 2> periodic_{};
    std::vector<BoundaryRegion> open_;
    OpPtr d0_;
    std::shared_ptr<const BoundaryExteriorDerivative> dbd_;
    std::vector<Wall> walls_;
    bool any_open_ = false;
    std::optional<Form> inc_;
};

} // namespace detail

// ------------------------------------------------------------------ MassFluxRatio

MassFluxRatio::MassFluxRatio(std::shared_ptr<const detail::MassFluxRatioCore> core, const Form& h, const Form& F)
    : core_(std::move(core)), cache_(std::make_shared<const detail::MassFluxRatioCache>(core_, h, F)), h_(&h), F_(&F)
{
}

MassFluxRatio::~MassFluxRatio() = default;

std::shared_ptr<const MassFluxRatio> MassFluxRatio::create(const Form& h, const Form& F,
                                                           const MassFluxRatioOptions& options)
{
    const std::string who = "MassFluxRatio";
    detail::require_form(h, FormType{2, Orientation::Twisted, Bundle::scalar()}, who, "mass");
    detail::require_form(F, FormType{1, Orientation::Twisted, Bundle::scalar()}, who, "flux");
    if (&h.space().manifold() != &F.space().manifold())
        throw TypeError(who + ": the mass and the flux live on different grids");
    auto core = std::make_shared<const detail::MassFluxRatioCore>(h.space(), options);
    return std::shared_ptr<const MassFluxRatio>(new MassFluxRatio(std::move(core), h, F));
}

const SpacePtr& MassFluxRatio::domain() const noexcept { return core_->t1(); }
const SpacePtr& MassFluxRatio::range() const noexcept { return core_->t1(); }
const MassFluxRatioOptions& MassFluxRatio::options() const noexcept { return core_->options(); }
PetscObjectState MassFluxRatio::cache_key() const { return h_->state() + F_->state(); }

void MassFluxRatio::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    DECLIB_PETSC(VecPointwiseMult(y.global_vec(), x.global_vec(), cache_->get().rt));
}

void MassFluxRatio::apply_transpose(const Form& y, Form& x) const { apply(y, x); }

void MassFluxRatio::ratio(Form& r) const
{
    if (!r.space().same_type_as(*core_->t1()))
        throw TypeError(name() + ": the ratio is a " + to_string(core_->t1()->type()) + ", got a " +
                        to_string(r.type()));
    DECLIB_PETSC(VecCopy(cache_->get().rt, r.global_vec()));
}

Mat MassFluxRatio::assemble(MatType type) const
{
    Vec rt = cache_->get().rt;
    PetscInt lo, hi;
    DECLIB_PETSC(VecGetOwnershipRange(rt, &lo, &hi));
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    const PetscScalar* a;
    DECLIB_PETSC(VecGetArrayRead(rt, &a));
    for (PetscInt i = lo; i < hi; ++i) {
        ri.push_back(i);
        ci.push_back(i);
        v.push_back(a[i - lo]);
    }
    DECLIB_PETSC(VecRestoreArrayRead(rt, &a));
    return detail::assemble_coo_global(core_->t1()->dm(), core_->t1()->dm(), ri, ci, v, type);
}

OpPtr MassFluxRatio::pairing_adjoint() const
{
    return std::make_shared<const detail::StraightRatio>(core_, cache_);
}

OpPtr MassFluxRatio::mass_derivative(const Form& G) const
{
    const bool straight = G.space().same_type_as(*core_->s1());
    if (!straight && !G.space().same_type_as(*core_->t1()))
        throw TypeError(name() + ": the fixed form is a " + to_string(G.type()) + ", expected a " +
                        to_string(core_->t1()->type()) + " or a " + to_string(core_->s1()->type()));
    return std::make_shared<const detail::RatioMassDerivative>(core_, cache_, G, straight);
}

bool MassFluxRatio::lower(ir::NodeBuilder& b) const
{
    return b.inputs() == 1 && lower_with(b, -1, -1, b.input(0));
}

// r(h, F) G on the twisted (or straight) edges, with
//   r = hat / h_e, h_e = Phi^T (h / |c|), hat the density h / |c| reconstructed
// on the upwind side of F (incidence +1 for F >= 0) along the line of cells
// across the edge: upwind, or WENO5 / WENO3 with its weights in the
// expression; r = 1 where h_e = 0, a cell is missing or cut, or the line runs
// out (the line's weights, 1 / |c| or 0, give the cells that are present).
bool MassFluxRatio::lower_with(ir::NodeBuilder& b, int h, int F, int G) const
{
    const auto& o = core_->options();
    ir::Program& p = b.program();
    if (o.reconstruction == DepthReconstruction::Centered) {
        for (const unsigned A : {1u, 2u}) b.assign(A, 0, p.read(G, A, 0));
        return true;
    }
    const auto& L = core_->lowering();
    if (!L.ok) return false;
    if (h < 0) h = p.add_held_form(std::shared_ptr<const Form>(std::shared_ptr<const Form>(), h_), "mass-flux-ratio mass");
    if (F < 0) F = p.add_held_form(std::shared_ptr<const Form>(std::shared_ptr<const Form>(), F_), "mass-flux-ratio flux");
    using MS = ir::MatrixStencil;
    const auto lin = [&](const MS& S, unsigned A, int f) {
        ir::Ref acc = p.constant(0);
        const MS::Row* r = S.row(A, 0);
        if (!r) return acc;
        for (const auto& t : r->terms)
            acc = p.add(acc, p.multiply(S.weight(p, *r, t), p.read(f, t.stratum, t.component, t.offset)));
        return acc;
    };
    const auto coef = [&](const MS& S, unsigned A) {
        const MS::Row* r = S.row(A, 0);
        return r ? S.weight_at(p, *r, A, 0, ir::Offset{0, 0, 0}) : p.constant(0);
    };
    ir::NumScope scope(p);
    using N = ir::Num;
    const ir::Ref one = p.constant(1);
    for (const auto& row : L.depth->rows()) {
        const unsigned A = row.stratum;
        const ir::Ref he = lin(*L.depth, A, h);
        const ir::Ref i0 = coef(*L.inc0, A), i1 = coef(*L.inc1, A);
        std::array<ir::Ref, 6> val{}, have{};
        for (int m = 0; m < 6; ++m) {
            const MS& P = *L.line[static_cast<std::size_t>(m)];
            const MS::Row* pr = P.row(A, 0);
            if (pr && pr->terms.size() > 1) return false; // one cell per line position
            val[static_cast<std::size_t>(m)] = lin(P, A, h);
            const ir::Ref w = pr && !pr->terms.empty() ? P.weight(p, *pr, pr->terms[0]) : p.constant(0);
            have[static_cast<std::size_t>(m)] = p.select(p.negate(w), p.constant(0), one); // w > 0: present
        }
        // The ratio from the side `up` (0: cell 0 of the edge upwind).
        const auto side = [&](bool up0) {
            std::array<N, 6> x;
            std::array<ir::Ref, 6> ok{};
            for (int m = 0; m < 6; ++m) {
                const auto mm = static_cast<std::size_t>(up0 ? m : 5 - m);
                x[static_cast<std::size_t>(m)] = N::of(val[mm]);
                ok[static_cast<std::size_t>(m)] = have[mm];
            }
            const auto all = [&](int lo, int hi) {
                ir::Ref a = one;
                for (int m = lo; m <= hi; ++m) a = p.multiply(a, ok[static_cast<std::size_t>(m)]);
                return p.subtract(a, p.constant(0.5));
            };
            if (o.reconstruction == DepthReconstruction::Upwind)
                return p.select(all(2, 2), p.divide(x[2].r, he), one);
            ir::Ref r = p.select(all(1, 3), p.divide(detail::trisk::weno_value<N>(3, x, o.weno_epsilon).r, he), one);
            if (o.weno_order == 5)
                r = p.select(all(0, 4), p.divide(detail::trisk::weno_value<N>(5, x, o.weno_epsilon).r, he), r);
            return r;
        };
        // Incidence +1 for outflow (F >= 0), -1 otherwise: cell 0 upwind when its incidence is the wanted one.
        const ir::Ref want = p.select(p.read(F, A, 0), one, p.constant(-1));
        const ir::Ref up = p.select(p.subtract(p.multiply(i0, want), p.constant(0.5)), side(true), side(false));
        const ir::Ref both = p.multiply(i0, i1);
        const ir::Ref r = p.select(p.subtract(p.multiply(both, both), p.constant(0.5)),
                                   p.select(p.negate(p.multiply(he, he)), one, up), one);
        b.assign(A, 0, p.multiply(r, p.read(G, A, 0)));
    }
    std::string why;
    return ir::reads_fit(p, b.statements(), why);
}

OpPtr MassFluxRatio::exact_mass_derivative(const Form& G) const
{
    const bool straight = G.space().same_type_as(*core_->s1());
    if (!straight && !G.space().same_type_as(*core_->t1()))
        throw TypeError(name() + ": the fixed form is a " + to_string(G.type()) + ", expected a " +
                        to_string(core_->t1()->type()) + " or a " + to_string(core_->s1()->type()));
    return std::make_shared<const detail::RatioMassDerivative>(core_, cache_, G, straight, true);
}

namespace {

// (h, F, G) -> r(h, F) G with G a twisted 1-form (the flux) or a straight one (the gradient factor): a
// MassFluxRatio on held forms, refreshed from inputs 0 and 1.
class MassFluxRatioNode final : public NaryOperator {
public:
    MassFluxRatioNode(const SpacePtr& fluxes, const MassFluxRatioOptions& o, MassFluxRatioPart part)
        : recon_(o.reconstruction), part_(part)
    {
        if (!fluxes) throw Error("MassFluxRatio::node: null space");
        const auto& M = fluxes->manifold();
        h_ = std::make_shared<Form>(M.space(2, Orientation::Twisted)->zeros());
        F_ = std::make_shared<Form>(fluxes->zeros());
        R_ = MassFluxRatio::create(*h_, *F_, o);
        P_ = R_->pairing_adjoint();
        held_ = std::make_shared<detail::HeldForms>();
        held_->forms = {h_.get(), F_.get()};
        const SpacePtr& G = part == MassFluxRatioPart::Flux ? R_->domain() : P_->domain();
        in_ = {h_->space_ptr(), F_->space_ptr(), G};
    }
    int num_inputs() const noexcept override { return 3; }
    const SpacePtr& input(int s) const override { return in_.at(static_cast<std::size_t>(s)); }
    const SpacePtr& range() const noexcept override { return in_[2]; }
    std::string name() const override
    {
        return part_ == MassFluxRatioPart::Flux ? "mass-flux-ratio node" : "mass-flux-ratio node (gradient)";
    }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        held_->refresh(x);
        ratio().apply(*x[2], y);
    }
    bool lower(ir::NodeBuilder& b) const override
    {
        return b.inputs() == 3 && R_->lower_with(b, b.input(0), b.input(1), b.input(2));
    }
    // Centered: r = 1.
    bool depends_on(int s) const noexcept override { return s == 2 || recon_ != DepthReconstruction::Centered; }
    bool is_linear_in(int s) const noexcept override { return s == 2 || !depends_on(s); }
    // In h exact for every reconstruction (WENO: the weights differentiated, at fixed upwind sides).
    bool has_exact_derivative(int s) const noexcept override { return s == 0 || is_linear_in(s); }
    // r depends on F through its signs only: zero away from F_e = 0.
    bool has_piecewise_derivative(int s) const noexcept override { return s != 0 || has_exact_derivative(0); }
    // The mass derivative with the WENO weights frozen; the approximation drops F.
    bool has_approximate_derivative(int s) const noexcept override { return s != 1 || !depends_on(1); }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override
    {
        switch (s) {
        case 0:
            if (!depends_on(0)) return std::make_shared<const detail::ZeroMap>(in_[0], in_[2]);
            return at(R_->exact_mass_derivative(*x[2]), x);
        case 1: return std::make_shared<const detail::ZeroMap>(in_[1], in_[2]);
        case 2: return at(part_ == MassFluxRatioPart::Flux ? OpPtr(R_) : P_, x);
        default: break;
        }
        throw Error(name() + ": no input " + std::to_string(s));
    }
    OpPtr piecewise_derivative(int s, const std::vector<const Form*>& x) const override { return derivative(s, x); }
    OpPtr approximate_derivative(int s, const std::vector<const Form*>& x) const override
    {
        if (s == 0 && depends_on(0)) return at(R_->mass_derivative(*x[2]), x);
        if (s == 1 && depends_on(1)) throw TypeError(name() + ": the approximation freezes the flux");
        return derivative(s, x);
    }

    // Pairs with F are zero (signs only); (h, G) is the mass derivative with the direction in G, exact for
    // Upwind; (h, h) is not implemented.
    bool has_second_derivative(int s, int t) const noexcept override
    {
        if (s > t) std::swap(s, t);
        if (!depends_on(s) || !depends_on(t)) return true;
        if (s == 0 && t == 0) return false;
        if (s == 0) return recon_ == DepthReconstruction::Upwind;
        return true;
    }
    void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        check_second(s, t, "apply_second_derivative");
        if (!((s == 0 && t == 2) || (s == 2 && t == 0)) || !depends_on(0)) {
            y.fill(0);
            return;
        }
        // (dr/dh dh) G with dh the direction in h and G the one in G.
        const Form& dh = s == 0 ? v : u;
        const Form& G = s == 0 ? u : v;
        held_->refresh(x);
        R_->mass_derivative(G)->apply(dh, y);
    }
    void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& w, Form& z) const override
    {
        check_second(s, t, "apply_second_derivative_transpose");
        if (!((s == 0 && t == 2) || (s == 2 && t == 0)) || !depends_on(0)) {
            z.fill(0);
            return;
        }
        held_->refresh(x);
        // <w, (dr v) G> = <(dr v) w, G> for v in h; = <(dr)^T (v w), dh> for v in G (a diagonal product).
        if (s == 0) R_->mass_derivative(w)->apply(v, z);
        else R_->mass_derivative(v)->apply_transpose(w, z);
    }

private:
    const LinearOperator& ratio() const { return part_ == MassFluxRatioPart::Flux ? *R_ : *P_; }
    OpPtr at(OpPtr T, const std::vector<const Form*>& x) const
    {
        return std::make_shared<const detail::HeldAtPoint>(std::move(T), held_, std::vector<const Form*>{x[0], x[1]},
                                                           std::vector<const Form*>{x[0], x[1], x[2]});
    }
    void check_second(int s, int t, const char* what) const
    {
        if (s < 0 || t < 0 || s > 2 || t > 2 || !has_second_derivative(s, t))
            throw TypeError(name() + "::" + what + ": no second derivative in inputs " + std::to_string(s) + " and " +
                            std::to_string(t));
    }

    DepthReconstruction recon_;
    MassFluxRatioPart part_;
    std::shared_ptr<Form> h_, F_;
    std::shared_ptr<detail::HeldForms> held_;
    std::shared_ptr<const MassFluxRatio> R_;
    OpPtr P_;
    std::vector<SpacePtr> in_;
};

} // namespace

NaryPtr MassFluxRatio::node(const SpacePtr& fluxes, const MassFluxRatioOptions& options, MassFluxRatioPart part)
{
    return std::make_shared<const MassFluxRatioNode>(fluxes, options, part);
}

// ------------------------------------------------------------------ wall closure

TriskWallClosure::TriskWallClosure(std::shared_ptr<const detail::TriskWallClosureCore> core) : core_(std::move(core)) {}
TriskWallClosure::~TriskWallClosure() = default;

std::shared_ptr<const TriskWallClosure> TriskWallClosure::create(SpacePtr velocity, const OpPtr& star,
                                                                 std::vector<BoundaryRegion> open)
{
    if (!velocity) throw Error("TriskWallClosure: null space");
    if (star && !star->is_diagonal())
        throw TypeError("TriskWallClosure: the no-flux condition needs a diagonal Hodge star (a non-diagonal "
                        "star couples the wall flux to interior velocities)");
    auto core = std::make_shared<const detail::TriskWallClosureCore>(std::move(velocity), std::move(open));
    return std::shared_ptr<const TriskWallClosure>(new TriskWallClosure(std::move(core)));
}

const SpacePtr& TriskWallClosure::velocity_space() const noexcept { return core_->s1(); }
const SpacePtr& TriskWallClosure::bernoulli_space() const noexcept { return core_->s0(); }
const SpacePtr& TriskWallClosure::wall_circulation_space() const noexcept { return core_->bs1(); }
const std::vector<BoundaryRegion>& TriskWallClosure::open() const noexcept { return core_->open(); }

namespace {

void require_closure_form(const Form& f, const SpacePtr& V, const char* what)
{
    if (!f.space().same_type_as(*V))
        throw TypeError(std::string("TriskWallClosure: ") + what + " is a " + to_string(f.type()) + ", expected a " +
                        to_string(V->type()));
}

} // namespace

void TriskWallClosure::set_wall_bernoulli(const Form& QF, Form& B) const
{
    require_closure_form(QF, core_->s1(), "Q F");
    require_closure_form(B, core_->s0(), "B");
    core_->set_wall_bernoulli(QF, B);
}

void TriskWallClosure::set_radiation_bernoulli(const Form& F, Real gravity, Real depth, Form& B) const
{
    require_closure_form(F, core_->t1(), "the flux");
    require_closure_form(B, core_->s0(), "B");
    if (!(gravity > 0) || !(depth > 0))
        throw TypeError("TriskWallClosure: the radiation condition needs a positive gravity and external depth");
    core_->set_radiation_bernoulli(F, gravity, depth, B);
}

void TriskWallClosure::wall_circulation_tendency(const Form& B, Form& ub_t) const
{
    require_closure_form(B, core_->s0(), "B");
    if (!ub_t.space().same_type_as(*core_->bs1()))
        throw TypeError("TriskWallClosure: the tendency is a " + to_string(ub_t.type()) +
                        ", expected a form of the velocity's boundary space");
    core_->wall_circulation_tendency(B, ub_t);
}

Form TriskWallClosure::wall_circulation_tendency(const Form& B) const
{
    Form out = core_->bs1()->zeros();
    wall_circulation_tendency(B, out);
    return out;
}

void TriskWallClosure::wall_circulation_tendency(const Form& B, const Form& q, const Form& F, const Form& q_in,
                                                 Form& ub_t) const
{
    require_closure_form(q, core_->t0(), "q");
    require_closure_form(q_in, core_->t0(), "the inflow q");
    require_closure_form(F, core_->t1(), "the flux");
    wall_circulation_tendency(B, ub_t);
    core_->add_open_circulation(q, F, q_in, ub_t);
}

NaryPtr TriskWallClosure::wall_bernoulli_node() const { return detail::data_site_node(core_->bernoulli_spec()); }

NaryPtr TriskWallClosure::radiation_bernoulli_node(Real gravity, Real depth) const
{
    if (!(gravity > 0) || !(depth > 0))
        throw TypeError("TriskWallClosure::radiation_bernoulli_node: needs a positive gravity and external depth");
    return detail::data_site_node(core_->radiation_spec(gravity, depth));
}

NaryPtr TriskWallClosure::circulation_tendency_node() const
{
    return detail::data_site_node(core_->tendency_spec());
}

Form TriskWallClosure::wall_circulation_tendency(const Form& B, const Form& q, const Form& F, const Form& q_in) const
{
    Form out = core_->bs1()->zeros();
    wall_circulation_tendency(B, q, F, q_in, out);
    return out;
}

} // namespace declib
