// The TRiSK PV flux Q: coefficients on the stencil of W from the edge values
// of the potential vorticity (centred, APVM, WENO), with the wall rules of
// straight_on_primal().
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <mutex>
#include <utility>
#include <vector>


#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/trisk.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include "detail/spaces.hpp"
#include "operators/node_helpers.hpp"
#include "stag/measure_reader.hpp"
#include "stag/stencil.hpp"
#include "stag/trisk.hpp"
#include "stag/trisk_weno.hpp"
#include "stag/boundary.hpp"
#include "forms/boundary_writer.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "ir/matrix.hpp"
#include "ir/num.hpp"

namespace declib {

namespace detail {

using namespace trisk;

namespace {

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
    const PetscScalar* data() const noexcept { return a_; }
    PetscScalar operator[](int i) const { return a_[i]; }

private:
    DM dm_;
    Vec loc_ = nullptr;
    const PetscScalar* a_ = nullptr;
};

// A zeroed local vector that is added into a global vector at the end.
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
    // global = sum of the local contributions (ghost parts added to their owners).
    void add_to(Vec global, bool insert = false)
    {
        DECLIB_PETSC(VecRestoreArray(loc_, &a_));
        a_ = nullptr;
        if (!insert) DECLIB_PETSC(VecSet(global, 0));
        DECLIB_PETSC(DMLocalToGlobal(dm_, loc_, insert ? INSERT_VALUES : ADD_VALUES, global));
    }
    // The contributions on the cells outside the domain as the data part of
    // the covector x (its owned values set apart, by add_to()).
    void data_to(Form& x)
    {
        if (a_) {
            DECLIB_PETSC(VecRestoreArray(loc_, &a_));
            a_ = nullptr;
        }
        x.clear_exterior_values();
        Vec xl = x.local_vec();
        stag::detail::outside_scale(dm_, xl, 0);
        stag::detail::outside_axpy(dm_, xl, 1, loc_);
        FormBoundaryWriter::mark_covector(x);
    }

private:
    DM dm_;
    Vec loc_ = nullptr;
    PetscScalar* a_ = nullptr;
};

void require_form(const Form& f, const SpacePtr& V, const std::string& who, const char* what)
{
    if (!f.space().same_type_as(*V))
        throw TypeError(who + ": " + what + " is a " + to_string(f.type()) + ", expected a " + to_string(V->type()));
}

} // namespace

// The edge values of q as linear weights over the q local vector, one row
// per owned straight edge (CSR).
struct EdgeStencil {
    std::vector<int> start{0};
    std::vector<int> idx;
    std::vector<Real> w;
    void add(int i, Real v)
    {
        idx.push_back(i);
        w.push_back(v);
    }
    void close() { start.push_back(static_cast<int>(idx.size())); }
};

// The velocity across (v) and along (w) each owned straight edge.
struct EdgeVelocity {
    std::vector<Real> v, w;
};

// Whether the edge values have a derivative in the velocity (other than
// zero): not centered, which do not read it, nor WENO by its sign.
bool trisk_q_smooth_in_velocity(const TriskQOptions& o)
{
    return o.edge == QEdgeReconstruction::Apvm ||
           (o.edge == QEdgeReconstruction::Weno && o.weno_upwind == QWenoUpwind::Smooth);
}

class TriskQCore {
public:
    TriskQCore(SpacePtr t1, TriskQOptions o) : t1_(std::move(t1)), opt_(std::move(o))
    {
        const char* who = "TriskQ";
        require_domain_space(*t1_, who);
        const FormType want{1, Orientation::Twisted, Bundle::scalar()};
        if (!(t1_->type() == want))
            throw TypeError(std::string(who) + ": expected a space of " + to_string(want) + "s, got " +
                            to_string(t1_->type()) + "s");
        const TriskGrid g(*t1_, opt_.weights == TriskWeights::Metric, who);
        require_open_supported(*t1_, opt_.open, who);
        const DiscreteManifold& M = t1_->manifold();
        s1_ = M.space(1, Orientation::Straight);
        t0_ = M.space(0, Orientation::Twisted);
        mapping2_ = g.mapping2();
        if (opt_.weno_order != 3 && opt_.weno_order != 5)
            throw TypeError(std::string(who) + ": the WENO order must be 3 or 5");
        if (opt_.centered_order != 2 && opt_.centered_order != 4 && opt_.centered_order != 6)
            throw TypeError(std::string(who) + ": the centered order must be 2, 4 or 6");
        if (opt_.apvm_c < 0) throw TypeError(std::string(who) + ": the APVM constant must not be negative");
        if (needs_velocity()) {
            if (!opt_.velocity)
                throw TypeError(std::string(who) + ": the APVM and WENO edge values need a velocity");
            require_form(*opt_.velocity, s1_, who, "velocity");
            if (!opt_.star) opt_.star = HodgeStar::create(s1_);
            if (!opt_.star->domain()->same_type_as(*s1_) || !opt_.star->range()->same_type_as(*t1_))
                throw TypeError(std::string(who) + ": the Hodge star must map " + to_string(s1_->type()) + "s to " +
                                to_string(t1_->type()) + "s");
        }
        const bool weno = opt_.edge == QEdgeReconstruction::Weno;
        if (weno || long_centered()) {
            PetscInt sw = 0;
            DECLIB_PETSC(DMStagGetStencilWidth(t0_->dm(), &sw));
            const int order = weno ? opt_.weno_order : opt_.centered_order;
            const PetscInt need = weno ? (order + 1) / 2 : order / 2;
            if (sw < need)
                throw TypeError(std::string(who) + (weno ? ": WENO" : ": centered") + " edge values of order " + std::to_string(order) +
                                " need a topology stencil width of at least " + std::to_string(need) + ", got " +
                                std::to_string(sw));
        }
        rule_ = (mapping2_ && g.wall_loops() > 0) ? opt_.wall_rule : QWallRule::Plain;
        nloops_ = g.wall_loops();

        s1lay_ = stag::detail::local_layout(s1_->dm());
        t1lay_ = stag::detail::local_layout(t1_->dm());
        t0lay_ = stag::detail::local_layout(t0_->dm());
        const auto s1slots = stag::detail::slots_of(s1_->dm(), 2);
        const auto t1slots = stag::detail::slots_of(t1_->dm(), 2);
        const auto t0slots = stag::detail::slots_of(t0_->dm(), 2);
        for (unsigned A = 1; A <= 2; ++A) {
            s1slot_[A] = s1slots.s[stag::detail::stratum_index(A, 2)][0];
            t1slot_[A] = t1slots.s[stag::detail::stratum_index(A, 2)][0];
        }
        q_axes_ = mapping2_ ? 3u : 0u;
        // u_e / |e| is the velocity along +e (edges point along the positive
        // axis, dual edges along the complementary one). (W star u)_e / |e| is
        // the velocity rotated onto e: star carries the sign of
        // dx^A ^ dx^(A^c), and the rotation of W runs the other way round
        // when the twisted cells are the dual ones (straight_on_primal).
        for (unsigned A = 1; A <= 2; ++A)
            sign_v_[A] = (mapping2_ ? -1 : 1) * stag::complement_sign(A, 2);
        t0slot_ = t0slots.s[stag::detail::stratum_index(q_axes_, 2)][0];

        build_edges(g);
        build_entries(g);
        // straight_on_primal with open faces: the boundary flux slots, read
        // from the natural data of F with the boundary data of q at the
        // midpoint of the open wall edge as the coefficient.
        const auto slots = trisk_w_slot_entries(*t1_, *s1_, opt_.weights == TriskWeights::Metric, opt_.open);
        const auto lift = trisk_slot_lift(*t1_, *s1_, slots);
        srow_ = lift.row;
        scol_ = lift.col;
        sw_ = lift.w;
        for (const TriskSlotEntry& e : slots) sqb_.push_back(q_local(boundary_cell(g, e.face_edge)));
        slots_ = trisk_has_slots(*t1_, opt_.open);
        reads_q_data_ = find_q_data_reads();
    }
    ~TriskQCore()
    {
        MatDestroy(&W_);
    }
    TriskQCore(const TriskQCore&) = delete;
    TriskQCore& operator=(const TriskQCore&) = delete;

    const SpacePtr& t0() const noexcept { return t0_; }
    const SpacePtr& t1() const noexcept { return t1_; }
    const SpacePtr& s1() const noexcept { return s1_; }
    const TriskQOptions& options() const noexcept { return opt_; }
    bool needs_velocity() const noexcept { return opt_.edge != QEdgeReconstruction::Centered; }
    // Centered edge values on lines of four or six points.
    bool long_centered() const noexcept { return opt_.edge == QEdgeReconstruction::Centered && opt_.centered_order > 2; }
    bool linear_in_q() const noexcept { return opt_.edge != QEdgeReconstruction::Weno; }
    bool smooth_in_velocity() const noexcept { return trisk_q_smooth_in_velocity(opt_); }

    // The state of the velocity (0 without one).
    PetscObjectState velocity_state() const { return needs_velocity() ? opt_.velocity->state() : 0; }

    // The velocities across and along the owned edges.
    EdgeVelocity velocity() const
    {
        EdgeVelocity out;
        if (!needs_velocity()) return out;
        const Form& u = *opt_.velocity;
        Form su = t1_->zeros();
        opt_.star->apply(u, su);
        Form wsu = s1_->zeros();
        DECLIB_PETSC(MatMult(W_, su.global_vec(), wsu.global_vec()));
        const LocalCopy ul(s1_->dm(), u.global_vec()), wl(s1_->dm(), wsu.global_vec());
        out.v.resize(edges_.size());
        out.w.resize(edges_.size());
        for (std::size_t n = 0; n < edges_.size(); ++n) {
            const Edge& e = edges_[n];
            out.v[n] = sign_v_[e.cell.axes] * PetscRealPart(wl[e.sloc]) / e.le;
            out.w[n] = sign_w_[e.cell.axes] * PetscRealPart(ul[e.sloc]) / e.le;
        }
        return out;
    }

    // The edge stencil at the velocity `vel`; WENO weights from `q0` (local
    // q values). With `dvel`, also the derivatives of the edge values of
    // `q0` in (v, w), for APVM and for WENO with QWenoUpwind::Smooth.
    // With `jacobian`, the WENO rows are the derivatives of the edge values
    // in q at q0 (the weights differentiated too) instead of the weights.
    EdgeStencil stencil(const PetscScalar* q0, const EdgeVelocity& vel,
                        std::vector<std::array<Real, 2>>* dvel = nullptr, bool jacobian = false) const
    {
        EdgeStencil S;
        if (dvel) dvel->assign(edges_.size(), {0, 0});
        for (std::size_t n = 0; n < edges_.size(); ++n) {
            const Edge& e = edges_[n];
            const auto centered = [&](Real scale = 1) {
                for (int m = 0; m < e.ncen; ++m) S.add(e.cen[m], scale / e.ncen);
            };
            switch (opt_.edge) {
            case QEdgeReconstruction::Centered:
                for (const auto& [i, c] : e.centre) S.add(i, c);
                break;
            case QEdgeReconstruction::Apvm: {
                centered();
                const Real v = vel.v[n], w = vel.w[n];
                const Real s = std::sqrt(v * v + w * w);
                if (s == 0) break;
                const Real k = opt_.apvm_c * e.le / s;
                // - tau (v d_b q + w d_e q)
                if (e.pencil[2] >= 0 && e.pencil[3] >= 0) {
                    S.add(e.pencil[3], -k * v / e.lb);
                    S.add(e.pencil[2], k * v / e.lb);
                }
                const bool along = !e.endavg[0].empty() && !e.endavg[1].empty();
                if (along)
                    for (int side = 0; side < 2; ++side) {
                        const Real sg = side == 1 ? -1 : 1;
                        const Real per = sg * k * w / e.le / static_cast<Real>(e.endavg[side].size());
                        for (int i : e.endavg[side]) S.add(i, per);
                    }
                if (dvel) {
                    Real G1 = 0, G2 = 0;
                    if (e.pencil[2] >= 0 && e.pencil[3] >= 0)
                        G1 = PetscRealPart(q0[e.pencil[3]] - q0[e.pencil[2]]) / e.lb;
                    if (along) {
                        Real m[2] = {0, 0};
                        for (int side = 0; side < 2; ++side) {
                            for (int i : e.endavg[side]) m[side] += PetscRealPart(q0[i]);
                            m[side] /= static_cast<Real>(e.endavg[side].size());
                        }
                        G2 = (m[1] - m[0]) / e.le;
                    }
                    const Real T = v * G1 + w * G2;
                    const Real c = opt_.apvm_c * e.le;
                    (*dvel)[n] = {-c * (G1 / s - T * v / (s * s * s)), -c * (G2 / s - T * w / (s * s * s))};
                }
                break;
            }
            case QEdgeReconstruction::Weno: {
                const Real v = vel.v[n], w = vel.w[n];
                const bool smooth = opt_.weno_upwind == QWenoUpwind::Smooth;
                if (e.wall || (v == 0 && !smooth)) {
                    centered();
                    break;
                }
                if (!smooth) {
                    weno_side(S, e, q0, v > 0, 1, jacobian, centered);
                    break;
                }
                const Real s = std::sqrt(v * v + w * w);
                const Real c = s == 0 ? 0 : v / s;
                const Real left = weno_side(S, e, q0, true, (1 + c) / 2, jacobian, centered);
                const Real right = weno_side(S, e, q0, false, (1 - c) / 2, jacobian, centered);
                if (dvel && s != 0) {
                    const Real k = (left - right) / 2 * w / (s * s * s);
                    (*dvel)[n] = {k * w, -k * v};
                }
                break;
            }
            }
            S.close();
        }
        return S;
    }

    // qhat (global, straight 1-form layout) = S q (local q values).
    void apply_stencil(const EdgeStencil& S, const PetscScalar* q, Vec qhat) const
    {
        LocalSum out(s1_->dm());
        for (std::size_t n = 0; n < edges_.size(); ++n) {
            PetscScalar acc = 0;
            for (int k = S.start[n]; k < S.start[n + 1]; ++k) acc += S.w[k] * q[S.idx[k]];
            out[edges_[n].sloc] = acc;
        }
        out.add_to(qhat, true);
    }

    // x (+)= S^T g: g global (straight 1-form layout), x global q.
    void apply_stencil_transpose(const EdgeStencil& S, Vec g, Vec x) const
    {
        LocalSum out(t0_->dm());
        stencil_transpose_into(S, g, out);
        out.add_to(x);
    }

    // out += S^T g on the q local layout (cells outside the domain too).
    void stencil_transpose_into(const EdgeStencil& S, Vec g, LocalSum& out) const
    {
        const LocalCopy gl(s1_->dm(), g);
        for (std::size_t n = 0; n < edges_.size(); ++n) {
            const PetscScalar gn = gl[edges_[n].sloc];
            for (int k = S.start[n]; k < S.start[n + 1]; ++k) out[S.idx[k]] += S.w[k] * gn;
        }
    }

    // Whether Q(q) F reads natural data of q (on any rank): edge stencils or
    // wall terms that reach the cells outside the domain, slot coefficients.
    bool reads_q_data() const noexcept { return reads_q_data_; }
    // Whether Q(q) F reads natural data of F (the slot columns).
    bool reads_flux_data() const noexcept { return slots_; }

    // out += the transpose of the terms of p -> Q(p) F that read the natural
    // data of p directly (not through the edge values): the Kelvin wall rule
    // (QWallRule::BoundaryData) and the slot coefficients; y global.
    void data_terms_transpose(Vec y, const Form& F, LocalSum& out) const
    {
        const LocalCopy yl(s1_->dm(), y);
        if (rule_ != QWallRule::Plain && rule_ != QWallRule::LoopMean) {
            const LocalCopy Fl(t1_->dm(), F.global_vec());
            for (const Entry& en : entries_) {
                if (en.kind != 3) continue;
                const PetscScalar t = Real(0.5) * en.w * Fl[en.ct] * yl[edges_[static_cast<std::size_t>(en.row)].sloc];
                out[en.rqb] += t;
                out[en.cqb] += t;
            }
        }
        if (!slots_) return;
        Vec fl = F.local_vec();
        const PetscScalar* fa;
        DECLIB_PETSC(VecGetArrayRead(fl, &fa));
        for (std::size_t k = 0; k < sw_.size(); ++k) out[sqb_[k]] += sw_[k] * fa[scol_[k]] * yl[srow_[k]];
        DECLIB_PETSC(VecRestoreArrayRead(fl, &fa));
    }

    // The data part of the transpose of F -> Q(q) F (the slot columns, with
    // the boundary data of q as coefficients), into the covector x.
    void slots_transpose(const Form& q, const Form& y, Form& x) const
    {
        if (!slots_) {
            x.clear_data();
            return;
        }
        std::vector<PetscScalar> coef(sw_.size());
        Vec ql = q.local_vec();
        const PetscScalar* qa;
        DECLIB_PETSC(VecGetArrayRead(ql, &qa));
        for (std::size_t k = 0; k < sw_.size(); ++k) coef[k] = qa[sqb_[k]];
        DECLIB_PETSC(VecRestoreArrayRead(ql, &qa));
        slot_lift_transpose(srow_, scol_, sw_, y, x, &coef);
    }

    // The values of Q (in the order of its COO entries) for edge values
    // `qhat` (global) and the local q values `q` (boundary data; null: zero).
    std::vector<PetscScalar> values(Vec qhat, const PetscScalar* q) const
    {
        const LocalCopy ql(s1_->dm(), qhat);
        std::vector<PetscScalar> mean(static_cast<std::size_t>(std::max(nloops_, 1)), 0);
        if (rule_ == QWallRule::LoopMean) {
            std::vector<PetscScalar> sum(mean.size(), 0);
            for (const Edge& e : edges_)
                if (e.wall) sum[static_cast<std::size_t>(e.loop)] += ql[e.sloc];
            DECLIB_PETSC(MPI_Allreduce(sum.data(), mean.data(), static_cast<int>(sum.size()), MPIU_SCALAR, MPI_SUM,
                                     comm()));
            for (std::size_t L = 0; L < mean.size(); ++L)
                if (loop_size_[L] > 0) mean[L] /= static_cast<Real>(loop_size_[L]);
        }
        std::vector<PetscScalar> out(entries_.size());
        for (std::size_t k = 0; k < entries_.size(); ++k) {
            const Entry& en = entries_[k];
            const PetscScalar qr = ql[edges_[static_cast<std::size_t>(en.row)].sloc], qc = ql[en.cs];
            PetscScalar c = 0;
            switch (en.kind) {
            case 0:
                c = opt_.scheme == QScheme::EnergyConserving ? Real(0.5) * (qr + qc) : qr;
                break;
            case 1:
                c = qc;
                break;
            case 2:
                c = qr;
                break;
            default:
                if (rule_ == QWallRule::LoopMean)
                    c = mean[static_cast<std::size_t>(en.loop)];
                else
                    c = q ? Real(0.5) * (q[en.rqb] + q[en.cqb]) : PetscScalar(0);
            }
            out[k] = en.w * c;
        }
        return out;
    }

    // g = D^T y: the transpose of qhat -> Q(qhat) F (boundary data zero),
    // y global straight 1-form, F global twisted 1-form, g global straight 1-form layout.
    void coefficient_transpose(Vec y, Vec F, Vec g) const
    {
        const LocalCopy yl(s1_->dm(), y), Fl(t1_->dm(), F);
        LocalSum acc(s1_->dm());
        std::vector<PetscScalar> lsum(static_cast<std::size_t>(std::max(nloops_, 1)), 0);
        for (const Entry& en : entries_) {
            const Edge& r = edges_[static_cast<std::size_t>(en.row)];
            const PetscScalar t = en.w * Fl[en.ct] * yl[r.sloc];
            switch (en.kind) {
            case 0:
                if (opt_.scheme == QScheme::EnergyConserving) {
                    acc[r.sloc] += Real(0.5) * t;
                    acc[en.cs] += Real(0.5) * t;
                } else {
                    acc[r.sloc] += t;
                }
                break;
            case 1:
                acc[en.cs] += t;
                break;
            case 2:
                acc[r.sloc] += t;
                break;
            default:
                if (rule_ == QWallRule::LoopMean) lsum[static_cast<std::size_t>(en.loop)] += t;
            }
        }
        if (rule_ == QWallRule::LoopMean) {
            std::vector<PetscScalar> tot(lsum.size(), 0);
            DECLIB_PETSC(MPI_Allreduce(lsum.data(), tot.data(), static_cast<int>(lsum.size()), MPIU_SCALAR, MPI_SUM,
                                     comm()));
            for (const Edge& e : edges_)
                if (e.wall) acc[e.sloc] += tot[static_cast<std::size_t>(e.loop)] / static_cast<Real>(loop_size_[static_cast<std::size_t>(e.loop)]);
        }
        acc.add_to(g);
    }

    // y = Q F for the values `vals` of Q, without assembling it.
    void multiply(const std::vector<PetscScalar>& vals, Vec F, Vec y) const
    {
        const LocalCopy Fl(t1_->dm(), F);
        std::vector<PetscScalar> row(edges_.size(), 0);
        for (std::size_t k = 0; k < entries_.size(); ++k)
            row[static_cast<std::size_t>(entries_[k].row)] += vals[k] * Fl[entries_[k].ct];
        LocalSum out(s1_->dm());
        for (std::size_t n = 0; n < edges_.size(); ++n) out[edges_[n].sloc] = row[n];
        out.add_to(y, true);
    }

    // A new matrix of Q with `vals`.
    Mat new_matrix(const std::vector<PetscScalar>& vals, MatType type) const
    {
        std::vector<PetscInt> ri = ri_, ci = ci_;
        std::vector<PetscScalar> v = vals;
        return assemble_coo_global(s1_->dm(), t1_->dm(), ri, ci, v, type);
    }
    void set_matrix(Mat A, const std::vector<PetscScalar>& vals) const
    {
        DECLIB_PETSC(MatSetValuesCOO(A, vals.data(), INSERT_VALUES));
    }

    // The values of Q at q (whose local vector also gives the boundary data).
    std::vector<PetscScalar> values_at(const Form& q) const
    {
        const EdgeVelocity vel = velocity();
        Vec ql = q.local_vec();
        const PetscScalar* qa;
        DECLIB_PETSC(VecGetArrayRead(ql, &qa));
        const EdgeStencil S = stencil(qa, vel);
        Form qhat = s1_->zeros();
        apply_stencil(S, qa, qhat.global_vec());
        auto vals = values(qhat.global_vec(), qa);
        DECLIB_PETSC(VecRestoreArrayRead(ql, &qa));
        return vals;
    }

    // y = W v for the derivative in the velocity; z = W^T y.
    void w_apply(Vec x, Vec y) const { DECLIB_PETSC(MatMult(W_, x, y)); }
    void w_apply_transpose(Vec y, Vec x) const { DECLIB_PETSC(MatMultTranspose(W_, y, x)); }

    // The derivatives of the APVM edge values in (v, w) turned into factors
    // on (W star u)_e and u_e.
    std::vector<std::array<Real, 2>> velocity_factors(const std::vector<std::array<Real, 2>>& d) const
    {
        std::vector<std::array<Real, 2>> out(d.size());
        for (std::size_t n = 0; n < d.size(); ++n) {
            const Edge& e = edges_[n];
            out[n] = {d[n][0] * sign_v_[e.cell.axes] / e.le, d[n][1] * sign_w_[e.cell.axes] / e.le};
        }
        return out;
    }

    // y += the slot columns of Q: W_{e, slot} q_b(e) F_slot, from the natural
    // data of F and q (straight_on_primal with open faces; otherwise nothing).
    void add_slots(const Form& q, const Form& F, Vec y) const
    {
        if (!slots_) return; // the same on every rank: the rest is collective
        std::vector<PetscScalar> coef(sw_.size());
        Vec ql = q.local_vec();
        const PetscScalar* qa;
        DECLIB_PETSC(VecGetArrayRead(ql, &qa));
        for (std::size_t k = 0; k < sw_.size(); ++k) coef[k] = qa[sqb_[k]];
        DECLIB_PETSC(VecRestoreArrayRead(ql, &qa));
        add_slot_lift(*s1_, srow_, scol_, sw_, F, y, &coef);
    }

    // Per owned edge: the local index in the straight 1-form layout.
    std::size_t num_edges() const noexcept { return edges_.size(); }
    int edge_local(std::size_t n) const noexcept { return edges_[n].sloc; }

    // The pieces of the stencil representation: the edge values' linear
    // parts and the coefficients of Q split by kind, as stencil rows (rows on
    // the owned straight edges; built on first use, collective).
    struct Lowering {
        bool ok = false;
        std::shared_ptr<const ir::MatrixStencil> cen, g1, gw, vel_v, vel_w, mr, mc, m3, bq;
        std::array<std::shared_ptr<const ir::MatrixStencil>, 6> pen;
    };
    const Lowering& lowering() const
    {
        std::call_once(lowered_once_, [&] { build_lowering(); });
        return lowering_;
    }
    QWallRule rule() const noexcept { return rule_; }
    bool has_slots() const noexcept { return slots_; }

private:
    struct Edge {
        Cell cell;
        int sloc = 0;          // local index, straight 1-form layout
        bool wall = false;     // a wall edge of the Kelvin rule
        int loop = 0;          // its wall loop
        Real le = 1, lb = 1;   // lengths of e and of the twisted edge across it
        std::array<int, 6> pencil{-1, -1, -1, -1, -1, -1}; // q local indices; 2, 3 the ends
        std::array<std::vector<int>, 2> endavg;           // q averaged at the two ends of e
        std::array<int, 2> cen{-1, -1};
        int ncen = 0;
        std::vector<std::pair<int, Real>> centre;          // the weights of QEdgeReconstruction::Centered
        int bq = -1; // q local index of its boundary datum (straight_on_primal wall edges)
    };

    // Adds `scale` times the one-sided WENO value of edge e to the row being
    // built (upwind for v > 0 with `positive`, else for v < 0): its weights at
    // `q0`, or with `jacobian` its derivatives there; centered(scale) where
    // the line is too short. Returns the unscaled value at q0.
    template <class Centered>
    Real weno_side(EdgeStencil& S, const Edge& e, const PetscScalar* q0, bool positive, Real scale, bool jacobian,
                   const Centered& centered) const
    {
        const auto at = [&](int m) { return e.pencil[static_cast<std::size_t>(positive ? m : 5 - m)]; };
        std::array<Real, 6> q{};
        std::array<bool, 6> ok{};
        for (int m = 0; m < 6; ++m) {
            ok[m] = at(m) >= 0;
            q[m] = ok[m] ? PetscRealPart(q0[at(m)]) : 0;
        }
        std::array<Real, 6> lam{};
        int order = opt_.weno_order;
        bool done = weno_left(order, q, ok, opt_.weno_epsilon, lam);
        if (!done && order == 5) {
            order = 3;
            done = weno_left(3, q, ok, opt_.weno_epsilon, lam);
        }
        Real value = 0;
        if (!done) {
            centered(scale);
            for (int m = 0; m < e.ncen; ++m) value += PetscRealPart(q0[e.cen[m]]) / e.ncen;
            return value;
        }
        for (int m = 0; m < 6; ++m) value += lam[m] * q[m];
        if (jacobian) lam = weno_gradient(order, q, opt_.weno_epsilon);
        for (int m = 0; m < 6; ++m)
            if (lam[m] != 0) S.add(at(m), scale * lam[m]);
        return value;
    }
    struct Entry {
        int row = 0;      // index in edges_
        int cs = 0;       // column, local index in the straight 1-form layout
        int ct = 0;       // column, local index in the twisted 1-form layout
        int kind = 0;     // 0 plain, 1 wall row, 2 wall column, 3 both
        int loop = 0;
        int rqb = -1, cqb = -1; // q local indices of the boundary data of row and column
        Real w = 0;
    };

    MPI_Comm comm() const { return PetscObjectComm(reinterpret_cast<PetscObject>(t1_->dm())); }

    int q_local(const Cell& c) const { return t0lay_.index(c.i, c.j, 0, t0slot_); }

    // The q point at cell c of the q stratum, or -1: points in the domain,
    // and (straight_on_primal) the boundary data of a wall-edge midpoint
    // just outside a bounded axis.
    int q_point(const TriskGrid& g, const Cell& c, bool boundary_ok) const
    {
        if (g.present(c)) return q_local(c);
        if (!boundary_ok || !mapping2_) return -1;
        // Exactly one index just outside a bounded axis.
        int outside = 0;
        for (int a = 0; a < 2; ++a) {
            const int i = a == 0 ? c.i : c.j;
            if (g.periodic(a)) continue;
            if (i == -1 || i == g.N(a)) ++outside;
            else if (i < -1 || i > g.N(a)) return -1;
        }
        return outside == 1 ? q_local(c) : -1;
    }

    // The boundary datum cell of wall edge e (straight_on_primal).
    static Cell boundary_cell(const TriskGrid& g, const Cell& e)
    {
        if (e.axes == 1u) return Cell{3u, e.i, e.j == 0 ? -1 : g.N(1)};
        return Cell{3u, e.i == 0 ? -1 : g.N(0), e.j};
    }

    // The centered weights of edge e: the point value at e of the polynomial
    // with the means of the longest line of up to centered_order points in
    // the domain, as Reconstruction::Centered on uniform cells.
    void set_centre(Edge& e, const TriskGrid& g, const std::array<Cell, 2>& ends, int axis) const
    {
        const auto inside = [&](int m) {
            Cell c = m < 3 ? ends[0] : ends[1];
            (axis == 0 ? c.i : c.j) += m < 3 ? m - 2 : m - 3;
            return g.present(c);
        };
        static constexpr Real w4[2] = {Real(7) / 12, Real(-1) / 12};
        static constexpr Real w6[3] = {Real(37) / 60, Real(-8) / 60, Real(1) / 60};
        int half = opt_.centered_order / 2;
        while (half > 1 && !(inside(3 - half) && inside(2 + half))) --half;
        if (half == 1) {
            for (int m = 0; m < e.ncen; ++m) e.centre.emplace_back(e.cen[static_cast<std::size_t>(m)], Real(1) / e.ncen);
            return;
        }
        for (int m = 3 - half; m < 3 + half; ++m) {
            const int k = m < 3 ? 2 - m : m - 3;
            e.centre.emplace_back(e.pencil[static_cast<std::size_t>(m)], half == 3 ? w6[k] : w4[k]);
        }
    }

    void build_edges(const TriskGrid& g)
    {
        const int n = 2;
        const Geometry& geo = t1_->manifold().geometry();
        const MeasureReader ms(geo.measure(s1_->cells()), n), mt(geo.measure(t1_->cells()), n);
        const bool weno = opt_.edge == QEdgeReconstruction::Weno;
        const bool apvm = opt_.edge == QEdgeReconstruction::Apvm;
        for (unsigned A = 1; A <= 2; ++A) {
            const auto box = stag::detail::owned_cells(s1_->dm(), A);
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    Edge e;
                    e.cell = Cell{A, i, j};
                    e.sloc = s1lay_.index(i, j, 0, s1slot_[A]);
                    const int idx[3] = {i, j, 0};
                    e.le = ms(A, idx);
                    e.lb = mt(A, idx);
                    e.wall = mapping2_ && g.wall_edge(e.cell) && g.wall_loops() > 0;
                    if (mapping2_ && g.wall_edge(e.cell)) e.bq = q_local(boundary_cell(g, e.cell));
                    if (e.wall) e.loop = g.wall_loop(e.cell);
                    // The ends of the twisted edge across e and the axis it runs along.
                    std::array<Cell, 2> ends = mapping2_ ? edge_cells(e.cell) : edge_vertices(e.cell);
                    int axis = 0;
                    if (mapping2_)
                        axis = A == 1u ? 1 : 0;
                    else
                        axis = A == 1u ? 0 : 1;
                    // The line of q points through the ends.
                    for (int m = 0; m < 6; ++m) {
                        if (!weno && !long_centered() && m != 2 && m != 3) continue;
                        const Cell& base = m < 3 ? ends[0] : ends[1];
                        const int off = m < 3 ? m - 2 : m - 3;
                        Cell c = base;
                        (axis == 0 ? c.i : c.j) += off;
                        // Beyond a boundary datum there is nothing.
                        bool beyond = false;
                        if (mapping2_ && !g.periodic(axis)) {
                            const int ci = axis == 0 ? c.i : c.j;
                            beyond = ci < -1 || ci > g.N(axis);
                        }
                        e.pencil[static_cast<std::size_t>(m)] = beyond ? -1 : q_point(g, c, true);
                    }
                    // Centred: the ends in the domain.
                    for (const Cell& c : ends)
                        if (g.present(c)) e.cen[static_cast<std::size_t>(e.ncen++)] = q_local(c);
                    if (e.ncen == 0) throw Error("TriskQ: edge without ends (internal error)");
                    if (opt_.edge == QEdgeReconstruction::Centered) set_centre(e, g, ends, axis);
                    // APVM: q averaged at the two ends of e.
                    if (apvm) {
                        if (mapping2_) {
                            // A vertex inside: the cells around it. A vertex on a
                            // wall: the boundary data of the wall edges at it.
                            const auto verts = edge_vertices(e.cell);
                            for (int s = 0; s < 2; ++s) {
                                const Cell& w = verts[static_cast<std::size_t>(s)];
                                auto& list = e.endavg[static_cast<std::size_t>(s)];
                                const Cell around[4] = {Cell{1u, w.i - 1, w.j}, Cell{1u, w.i, w.j},
                                                        Cell{2u, w.i, w.j - 1}, Cell{2u, w.i, w.j}};
                                for (const Cell& a : around)
                                    if (g.present(a) && g.wall_edge(a)) list.push_back(q_local(boundary_cell(g, a)));
                                if (!list.empty()) continue;
                                for (const Cell& c : vertex_cells(w))
                                    if (g.present(c)) list.push_back(q_local(c));
                            }
                        } else {
                            const auto cells = edge_cells(e.cell);
                            if (g.present(cells[0]) && g.present(cells[1]))
                                for (int s = 0; s < 2; ++s)
                                    for (const Cell& v : cell_vertices(cells[static_cast<std::size_t>(s)]))
                                        e.endavg[static_cast<std::size_t>(s)].push_back(q_local(v));
                        }
                    }
                    edges_.push_back(std::move(e));
                }
        }
        // Wall loop sizes.
        loop_size_.assign(static_cast<std::size_t>(std::max(nloops_, 1)), 0);
        std::vector<long> mine(loop_size_.size(), 0);
        for (const Edge& e : edges_)
            if (e.wall) ++mine[static_cast<std::size_t>(e.loop)];
        DECLIB_PETSC(MPI_Allreduce(mine.data(), loop_size_.data(), static_cast<int>(mine.size()), MPI_LONG, MPI_SUM,
                                 comm()));
    }

    void build_entries(const TriskGrid& g)
    {
        const auto w = trisk_w_entries(*t1_, *s1_, opt_.weights == TriskWeights::Metric, opt_.open);
        // Row cell -> index in edges_ (rows come in the same order as edges_).
        std::size_t n = 0;
        for (const TriskWEntry& we : w) {
            while (n < edges_.size() &&
                   !(edges_[n].cell.axes == we.row.axes && edges_[n].cell.i == we.row.i && edges_[n].cell.j == we.row.j))
                ++n;
            if (n == edges_.size()) throw Error("TriskQ: W row not found (internal error)");
            Entry en;
            en.row = static_cast<int>(n);
            en.cs = s1lay_.index(we.col.i, we.col.j, 0, s1slot_[we.col.axes]);
            en.ct = t1lay_.index(we.col.i, we.col.j, 0, t1slot_[we.col.axes]);
            en.w = we.v;
            if (rule_ != QWallRule::Plain) {
                const bool rw = edges_[n].wall;
                const bool cw = g.wall_edge(we.col);
                en.kind = (rw ? 1 : 0) + (cw ? 2 : 0);
                if (en.kind == 3) {
                    en.loop = g.wall_loop(we.row);
                    en.rqb = q_local(boundary_cell(g, we.row));
                    en.cqb = q_local(boundary_cell(g, we.col));
                }
            }
            entries_.push_back(en);
            ri_.push_back(we.ri);
            ci_.push_back(we.ci);
        }
        if (needs_velocity()) {
            std::vector<PetscScalar> v;
            for (const TriskWEntry& we : w) v.push_back(we.v);
            std::vector<PetscInt> ri = ri_, ci = ci_;
            W_ = assemble_coo_global(s1_->dm(), t1_->dm(), ri, ci, v, MATAIJKOKKOS);
        }
    }

    void build_lowering() const
    {
        using LR = ir::MatrixStencil::LocalRow;
        Lowering L;
        const bool ec = opt_.scheme == QScheme::EnergyConserving;
        const auto row_of = [](const Edge& e) {
            LR r;
            r.element[0] = e.cell.i;
            r.element[1] = e.cell.j;
            r.stratum = e.cell.axes;
            return r;
        };
        std::vector<LR> cen, g1, gw, vv, vw, mr, mc, m3, bq;
        std::array<std::vector<LR>, 6> pen;
        for (const Edge& e : edges_) {
            LR c = row_of(e);
            if (e.centre.empty())
                for (int m = 0; m < e.ncen; ++m) c.entries.push_back({e.cen[static_cast<std::size_t>(m)], Real(1) / e.ncen});
            for (const auto& [i, w] : e.centre) c.entries.push_back({i, w});
            cen.push_back(std::move(c));
            if (opt_.edge == QEdgeReconstruction::Apvm) {
                LR a = row_of(e), b = row_of(e);
                if (e.pencil[2] >= 0 && e.pencil[3] >= 0) {
                    a.entries.push_back({e.pencil[3], e.le / e.lb});
                    a.entries.push_back({e.pencil[2], -e.le / e.lb});
                }
                if (!e.endavg[0].empty() && !e.endavg[1].empty())
                    for (int side = 0; side < 2; ++side) {
                        const auto& list = e.endavg[static_cast<std::size_t>(side)];
                        const Real per = (side == 1 ? 1 : -1) / static_cast<Real>(list.size());
                        for (int i : list) b.entries.push_back({i, per});
                    }
                g1.push_back(std::move(a));
                gw.push_back(std::move(b));
            }
            if (opt_.edge == QEdgeReconstruction::Weno)
                for (int m = 0; m < 6; ++m) {
                    LR r = row_of(e);
                    if (!e.wall && e.pencil[static_cast<std::size_t>(m)] >= 0)
                        r.entries.push_back({e.pencil[static_cast<std::size_t>(m)], 1});
                    pen[static_cast<std::size_t>(m)].push_back(std::move(r));
                }
            if (needs_velocity()) {
                LR r = row_of(e);
                r.entries.push_back({e.sloc, sign_w_[e.cell.axes] / e.le});
                vw.push_back(std::move(r));
            }
            LR b = row_of(e);
            if (e.bq >= 0) b.entries.push_back({e.bq, 1});
            bq.push_back(std::move(b));
            vv.push_back(row_of(e));
            mr.push_back(row_of(e));
            mc.push_back(row_of(e));
            m3.push_back(row_of(e));
        }
        for (const Entry& en : entries_) {
            const auto n = static_cast<std::size_t>(en.row);
            const Edge& e = edges_[n];
            if (needs_velocity()) vv[n].entries.push_back({en.ct, en.w * sign_v_[e.cell.axes] / e.le});
            switch (en.kind) {
            case 0:
                mr[n].entries.push_back({en.ct, ec ? Real(0.5) * en.w : en.w});
                if (ec) mc[n].entries.push_back({en.ct, Real(0.5) * en.w});
                break;
            case 1: mc[n].entries.push_back({en.ct, en.w}); break;
            case 2: mr[n].entries.push_back({en.ct, en.w}); break;
            default: m3[n].entries.push_back({en.ct, Real(0.5) * en.w}); break;
            }
        }
        DM s1 = s1_->dm(), t1 = t1_->dm(), t0 = t0_->dm();
        using MS = ir::MatrixStencil;
        bool ok = true;
        const auto make = [&](const std::vector<LR>& rows, DM col, const char* what) {
            auto S = MS::create_local(rows, s1, col, 2, what);
            if (!S) ok = false;
            return S;
        };
        L.cen = make(cen, t0, "trisk-q centered edge weights");
        if (opt_.edge == QEdgeReconstruction::Apvm) {
            L.g1 = make(g1, t0, "trisk-q APVM gradient across");
            L.gw = make(gw, t0, "trisk-q APVM gradient along");
        }
        if (opt_.edge == QEdgeReconstruction::Weno)
            for (int m = 0; m < 6; ++m) L.pen[static_cast<std::size_t>(m)] = make(pen[static_cast<std::size_t>(m)], t0, "trisk-q WENO line");
        if (needs_velocity()) {
            L.vel_v = make(vv, t1, "trisk-q velocity across");
            L.vel_w = make(vw, s1, "trisk-q velocity along");
        }
        L.mr = make(mr, t1, "trisk-q row coefficients");
        L.mc = make(mc, t1, "trisk-q column coefficients");
        L.m3 = make(m3, t1, "trisk-q wall coefficients");
        L.bq = make(bq, t0, "trisk-q boundary data");
        L.ok = ok;
        lowering_ = std::move(L);
    }
    mutable std::once_flag lowered_once_;
    mutable Lowering lowering_;

    SpacePtr t1_, s1_, t0_;
    TriskQOptions opt_;
    bool mapping2_ = false;
    QWallRule rule_ = QWallRule::Plain;
    int nloops_ = 0;
    std::vector<long> loop_size_;
    stag::detail::LocalLayout s1lay_, t1lay_, t0lay_;
    int s1slot_[3] = {0, 0, 0}, t1slot_[3] = {0, 0, 0};
    int t0slot_ = 0;
    unsigned q_axes_ = 0;
    // Signs that turn W star u and u into velocities along +b and +e.
    Real sign_v_[3] = {1, 1, 1}, sign_w_[3] = {1, 1, 1};
    std::vector<Edge> edges_;
    std::vector<Entry> entries_;
    std::vector<PetscInt> ri_, ci_;
    Mat W_ = nullptr;
    // The slot columns (straight_on_primal with open faces).
    std::vector<int> srow_, scol_, sqb_;
    bool reads_q_data_ = false;

    // Marks the cells outside the domain in a q local vector and looks for
    // them among the local indices that apply() reads.
    bool find_q_data_reads() const
    {
        DM dm = t0_->dm();
        Vec m;
        DECLIB_PETSC(DMGetLocalVector(dm, &m));
        DECLIB_PETSC(VecSet(m, 0));
        Vec one;
        DECLIB_PETSC(DMGetLocalVector(dm, &one));
        DECLIB_PETSC(VecSet(one, 1));
        stag::detail::outside_axpy(dm, m, 1, one);
        DECLIB_PETSC(DMRestoreLocalVector(dm, &one));
        const PetscScalar* ma;
        DECLIB_PETSC(VecGetArrayRead(m, &ma));
        const auto out = [&](int i) { return i >= 0 && PetscRealPart(ma[i]) != 0; };
        int found = 0;
        const bool pencils = opt_.edge != QEdgeReconstruction::Centered;
        for (const Edge& e : edges_) {
            for (int c = 0; c < e.ncen; ++c) found |= out(e.cen[static_cast<std::size_t>(c)]);
            if (pencils)
                for (int i : e.pencil) found |= out(i);
            if (opt_.edge == QEdgeReconstruction::Apvm)
                for (const auto& side : e.endavg)
                    for (int i : side) found |= out(i);
        }
        if (rule_ != QWallRule::Plain && rule_ != QWallRule::LoopMean)
            for (const Entry& en : entries_)
                if (en.kind == 3) found |= out(en.rqb) | out(en.cqb);
        for (int i : sqb_) found |= out(i);
        DECLIB_PETSC(VecRestoreArrayRead(m, &ma));
        DECLIB_PETSC(DMRestoreLocalVector(dm, &m));
        DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &found, 1, MPI_INT, MPI_MAX, comm()));
        return found != 0;
    }
    std::vector<Real> sw_;
    bool slots_ = false;
};

namespace {

using QCorePtr = std::shared_ptr<const TriskQCore>;

// F -> Q(q) F, assembled, rebuilt when q or the velocity change.
class FixedQ final : public LinearOperator {
public:
    FixedQ(QCorePtr core, const Form& q) : core_(std::move(core)), q_(&q) {}
    ~FixedQ() override { MatDestroy(&mat_); }
    const SpacePtr& domain() const noexcept override { return core_->t1(); }
    const SpacePtr& range() const noexcept override { return core_->s1(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMult(matrix(), x.global_vec(), y.global_vec()));
        core_->add_slots(*q_, x, y.global_vec());
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMultTranspose(matrix(), y.global_vec(), x.global_vec()));
        core_->slots_transpose(*q_, y, x);
    }
    Mat assemble(MatType type) const override { return core_->new_matrix(core_->values_at(*q_), type); }
    bool reads_boundary_data() const noexcept override { return core_->reads_flux_data(); }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return "trisk-q(fixed, .)"; }

protected:
    PetscObjectState cache_key() const override { return q_->state() + core_->velocity_state(); }

private:
    Mat matrix() const
    {
        const PetscObjectState key = cache_key();
        if (!mat_) {
            mat_ = core_->new_matrix(core_->values_at(*q_), MATAIJKOKKOS);
            key_ = key;
        } else if (key != key_) {
            core_->set_matrix(mat_, core_->values_at(*q_));
            key_ = key;
        }
        return mat_;
    }
    QCorePtr core_;
    const Form* q_;
    mutable Mat mat_ = nullptr;
    mutable PetscObjectState key_ = 0;
};

// p -> Q(p) F with the edge stencil frozen at q0 (WENO weights and upwind
// sides; null q0: a stencil linear in p).
class QInPv final : public LinearOperator {
public:
    // With `exact`, the derivative at q0 (the WENO weights differentiated).
    QInPv(QCorePtr core, const Form& F, const Form* q0, bool exact = false)
        : core_(std::move(core)), F_(&F), q0_(q0), exact_(exact)
    {
    }
    const SpacePtr& domain() const noexcept override { return core_->t0(); }
    const SpacePtr& range() const noexcept override { return core_->s1(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        const EdgeStencil& S = stencil();
        Vec xl = x.local_vec();
        const PetscScalar* xa;
        DECLIB_PETSC(VecGetArrayRead(xl, &xa));
        Form qhat = core_->s1()->zeros();
        core_->apply_stencil(S, xa, qhat.global_vec());
        const auto vals = core_->values(qhat.global_vec(), xa);
        DECLIB_PETSC(VecRestoreArrayRead(xl, &xa));
        core_->multiply(vals, F_->global_vec(), y.global_vec());
        core_->add_slots(x, *F_, y.global_vec());
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        const EdgeStencil& S = stencil();
        Form g = core_->s1()->zeros();
        core_->coefficient_transpose(y.global_vec(), F_->global_vec(), g.global_vec());
        LocalSum out(core_->t0()->dm());
        core_->stencil_transpose_into(S, g.global_vec(), out);
        core_->data_terms_transpose(y.global_vec(), *F_, out);
        out.add_to(x.global_vec());
        if (core_->reads_q_data())
            out.data_to(x);
        else
            x.clear_data();
    }
    bool reads_boundary_data() const noexcept override { return core_->reads_q_data(); }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return exact_ ? "trisk-q jacobian in q" : "trisk-q(., fixed)"; }

protected:
    PetscObjectState cache_key() const override
    {
        return F_->state() + core_->velocity_state() + (q0_ ? q0_->state() : 0);
    }

private:
    // The edge stencil, kept until the velocity or q0 change.
    const EdgeStencil& stencil() const
    {
        const PetscObjectState key = core_->velocity_state() + (q0_ ? q0_->state() : 0);
        if (have_ && key == key_) return S_;
        const EdgeVelocity vel = core_->velocity();
        if (!q0_) {
            S_ = core_->stencil(nullptr, vel);
        } else {
            Vec ql = q0_->local_vec();
            const PetscScalar* qa;
            DECLIB_PETSC(VecGetArrayRead(ql, &qa));
            S_ = core_->stencil(qa, vel, nullptr, exact_);
            DECLIB_PETSC(VecRestoreArrayRead(ql, &qa));
        }
        have_ = true;
        key_ = key;
        return S_;
    }
    QCorePtr core_;
    const Form* F_;
    const Form* q0_;
    bool exact_ = false;
    mutable EdgeStencil S_;
    mutable bool have_ = false;
    mutable PetscObjectState key_ = 0;
};

// du -> d/du (Q(q) F) du for the edge values with a derivative in the velocity.
class QInVelocity final : public LinearOperator {
public:
    QInVelocity(QCorePtr core, const Form& q, const Form& F) : core_(std::move(core)), q_(&q), F_(&F) {}
    const SpacePtr& domain() const noexcept override { return core_->s1(); }
    const SpacePtr& range() const noexcept override { return core_->s1(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        const auto& d = derivatives();
        // dqhat = Bv (W star du) + Bw du, per owned edge.
        Form sdu = core_->t1()->zeros();
        core_->options().star->apply(x, sdu);
        Form wsdu = core_->s1()->zeros();
        core_->w_apply(sdu.global_vec(), wsdu.global_vec());
        Form dq = core_->s1()->zeros();
        {
            const LocalCopy wl(core_->s1()->dm(), wsdu.global_vec()), xl(core_->s1()->dm(), x.global_vec());
            LocalSum out(core_->s1()->dm());
            for (std::size_t n = 0; n < core_->num_edges(); ++n) {
                const int i = core_->edge_local(n);
                out[i] = d[n][0] * wl[i] + d[n][1] * xl[i];
            }
            out.add_to(dq.global_vec(), true);
        }
        const auto vals = core_->values(dq.global_vec(), nullptr);
        core_->multiply(vals, F_->global_vec(), y.global_vec());
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        const auto& d = derivatives();
        Form g = core_->s1()->zeros();
        core_->coefficient_transpose(y.global_vec(), F_->global_vec(), g.global_vec());
        Form gv = core_->s1()->zeros(), gw = core_->s1()->zeros();
        {
            const LocalCopy gl(core_->s1()->dm(), g.global_vec());
            LocalSum ov(core_->s1()->dm()), ow(core_->s1()->dm());
            for (std::size_t n = 0; n < core_->num_edges(); ++n) {
                const int i = core_->edge_local(n);
                ov[i] = d[n][0] * gl[i];
                ow[i] = d[n][1] * gl[i];
            }
            ov.add_to(gv.global_vec(), true);
            ow.add_to(gw.global_vec(), true);
        }
        // du = Bw g + star^T W^T (Bv g)
        Form wt = core_->t1()->zeros();
        core_->w_apply_transpose(gv.global_vec(), wt.global_vec());
        core_->options().star->apply_transpose(wt, x);
        DECLIB_PETSC(VecAXPY(x.global_vec(), 1, gw.global_vec()));
    }
    // Through the Hodge star of the velocity.
    bool reads_boundary_data() const noexcept override { return core_->options().star->reads_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return core_->options().star->reads_exterior_values(); }
    bool has_data_transpose() const noexcept override { return core_->options().star->has_data_transpose(); }
    std::string name() const override { return "trisk-q velocity derivative"; }

protected:
    PetscObjectState cache_key() const override { return q_->state() + F_->state() + core_->velocity_state(); }

private:
    // Per owned edge: d qhat / d (W star u) and d qhat / d u, kept until q
    // or the velocity change.
    const std::vector<std::array<Real, 2>>& derivatives() const
    {
        const PetscObjectState key = q_->state() + core_->velocity_state();
        if (have_ && key == key_) return d_;
        have_ = true;
        key_ = key;
        const EdgeVelocity vel = core_->velocity();
        Vec ql = q_->local_vec();
        const PetscScalar* qa;
        DECLIB_PETSC(VecGetArrayRead(ql, &qa));
        std::vector<std::array<Real, 2>> d;
        (void)core_->stencil(qa, vel, &d);
        DECLIB_PETSC(VecRestoreArrayRead(ql, &qa));
        d_ = core_->velocity_factors(d);
        return d_;
    }
    QCorePtr core_;
    const Form* q_;
    const Form* F_;
    mutable std::vector<std::array<Real, 2>> d_;
    mutable bool have_ = false;
    mutable PetscObjectState key_ = 0;
};

} // namespace

} // namespace detail

TriskQ::TriskQ(std::shared_ptr<const detail::TriskQCore> core) : core_(std::move(core)) {}
TriskQ::~TriskQ() = default;

std::shared_ptr<const TriskQ> TriskQ::create(SpacePtr fluxes, const TriskQOptions& options)
{
    if (!fluxes) throw Error("TriskQ: null space");
    auto core = std::make_shared<const detail::TriskQCore>(std::move(fluxes), options);
    return std::shared_ptr<const TriskQ>(new TriskQ(std::move(core)));
}

const SpacePtr& TriskQ::left() const noexcept { return core_->t0(); }
const SpacePtr& TriskQ::right() const noexcept { return core_->t1(); }
const SpacePtr& TriskQ::range() const noexcept { return core_->s1(); }
const TriskQOptions& TriskQ::options() const noexcept { return core_->options(); }
bool TriskQ::is_linear_in_left() const noexcept { return core_->linear_in_q(); }

bool TriskQ::reads_data(int s) const noexcept { return s == 0 ? core_->reads_q_data() : core_->reads_flux_data(); }

void TriskQ::apply(const Form& a, const Form& b, Form& c) const
{
    detail::require_form(a, left(), name(), "first argument");
    detail::require_form(b, right(), name(), "second argument");
    detail::require_form(c, range(), name(), "output");
    core_->multiply(core_->values_at(a), b.global_vec(), c.global_vec());
    core_->add_slots(a, b, c.global_vec());
}

OpPtr TriskQ::fix_left(const Form& a) const
{
    detail::require_form(a, left(), name(), "fixed argument");
    return std::make_shared<const detail::FixedQ>(core_, a);
}

OpPtr TriskQ::fix_right(const Form& b) const
{
    if (!core_->linear_in_q())
        throw TypeError(name() + ": WENO edge values are not linear in the potential vorticity; use linearization(q, F)");
    detail::require_form(b, right(), name(), "fixed argument");
    return std::make_shared<const detail::QInPv>(core_, b, nullptr);
}

OpPtr TriskQ::linearization(const Form& q, const Form& F) const
{
    detail::require_form(q, left(), name(), "potential vorticity");
    detail::require_form(F, right(), name(), "flux");
    return std::make_shared<const detail::QInPv>(core_, F, core_->linear_in_q() ? nullptr : &q);
}

OpPtr TriskQ::approximate_jacobian_left(const Form& a, const Form& b) const { return linearization(a, b); }

OpPtr TriskQ::exact_jacobian_left(const Form& a, const Form& b) const
{
    detail::require_form(a, left(), name(), "potential vorticity");
    detail::require_form(b, right(), name(), "flux");
    if (core_->linear_in_q()) return fix_right(b);
    return std::make_shared<const detail::QInPv>(core_, b, &a, true);
}

OpPtr TriskQ::velocity_derivative(const Form& q, const Form& F) const
{
    detail::require_form(q, left(), name(), "potential vorticity");
    detail::require_form(F, right(), name(), "flux");
    if (!core_->smooth_in_velocity()) return nullptr;
    return std::make_shared<const detail::QInVelocity>(core_, q, F);
}

namespace {

// Q(q; u) F with the velocity as an input: a TriskQ on a held velocity form, refreshed from input 2.
class TriskQNode final : public NaryOperator {
public:
    TriskQNode(SpacePtr fluxes, TriskQOptions o) : edge_(o.edge), smooth_in_velocity_(detail::trisk_q_smooth_in_velocity(o))
    {
        if (!fluxes) throw Error("TriskQ::node: null space");
        held_ = std::make_shared<detail::HeldForms>();
        if (o.edge != QEdgeReconstruction::Centered) {
            u_ = std::make_shared<Form>(fluxes->manifold().space(1, Orientation::Straight)->zeros());
            o.velocity = u_.get();
            held_->forms = {u_.get()};
        } else {
            o.velocity = nullptr;
        }
        Q_ = TriskQ::create(std::move(fluxes), o);
        in_ = {Q_->left(), Q_->right(), Q_->range()};
    }
    int num_inputs() const noexcept override { return 3; }
    const SpacePtr& input(int s) const override { return in_.at(static_cast<std::size_t>(s)); }
    const SpacePtr& range() const noexcept override { return Q_->range(); }
    // The velocity through its Hodge star.
    bool reads_data(int s) const noexcept override
    {
        if (s < 2) return Q_->reads_data(s);
        const auto& star = Q_->options().star;
        return depends_on(2) && star && (star->reads_boundary_data() || star->reads_exterior_values());
    }
    bool has_data_derivative(int s) const noexcept override
    {
        return s < 2 || !reads_data(2) || Q_->options().star->has_data_transpose();
    }
    std::string name() const override { return "trisk-q node"; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        refresh(x);
        Q_->apply(*x[0], *x[1], y);
    }
    bool lower(ir::NodeBuilder& b) const override { return b.inputs() == 3 && Q_->lower_with(b, b.input(2)); }
    bool depends_on(int s) const noexcept override { return s != 2 || edge_ != QEdgeReconstruction::Centered; }
    bool is_linear_in(int s) const noexcept override
    {
        if (s == 0) return edge_ != QEdgeReconstruction::Weno;
        return s == 1 || !depends_on(s);
    }
    // In q exact for every edge reconstruction (WENO: the weights differentiated, at a fixed velocity).
    bool has_exact_derivative(int s) const noexcept override { return s == 0 || is_linear_in(s); }
    bool has_piecewise_derivative(int) const noexcept override { return true; }
    bool has_approximate_derivative(int s) const noexcept override { return s != 2 || !depends_on(2); }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override
    {
        switch (s) {
        case 0:
            if (!is_linear_in(0)) return at(Q_->exact_jacobian_left(*x[0], *x[1]), x);
            return at(Q_->fix_right(*x[1]), x);
        case 1: return at(Q_->fix_left(*x[0]), x);
        case 2:
            if (smooth_in_velocity_) return at(Q_->velocity_derivative(*x[0], *x[1]), x);
            return std::make_shared<const detail::ZeroMap>(in_[2], Q_->range());
        default: break;
        }
        throw Error(name() + ": no input " + std::to_string(s));
    }
    OpPtr piecewise_derivative(int s, const std::vector<const Form*>& x) const override
    {
        return derivative(s, x);
    }
    OpPtr approximate_derivative(int s, const std::vector<const Form*>& x) const override
    {
        if (s == 0) return at(Q_->linearization(*x[0], *x[1]), x);
        if (s == 2 && depends_on(2)) throw TypeError(name() + ": the approximation freezes the velocity");
        return derivative(s, x);
    }

private:
    void refresh(const std::vector<const Form*>& x) const
    {
        if (u_) held_->refresh({x[2]});
    }
    OpPtr at(OpPtr T, const std::vector<const Form*>& x) const
    {
        if (!u_) return T;
        return std::make_shared<const detail::HeldAtPoint>(std::move(T), held_, std::vector<const Form*>{x[2]},
                                                           std::vector<const Form*>{x[0], x[1], x[2]});
    }

    QEdgeReconstruction edge_;
    bool smooth_in_velocity_;
    std::shared_ptr<Form> u_;
    std::shared_ptr<detail::HeldForms> held_;
    std::shared_ptr<const TriskQ> Q_;
    std::vector<SpacePtr> in_;
};

} // namespace

bool TriskQ::lower(ir::NodeBuilder& b) const
{
    return b.inputs() == 2 && lower_with(b, -1);
}

// Q(q; u) F as statements on the straight edges:
//   y_e = qhat_e (M_r F)_e + sum_t (M_c)_t F_t qhat_t + qb_e (M_3 F)_e + sum_t (M_3)_t F_t qb_t
// with qhat the edge values (centered, APVM, WENO with its weights in the
// expression), the column terms t at their offsets (qhat and the boundary data
// qb of the column edge shifted there), M_3 the wall rule of
// QWallRule::BoundaryData. The loop mean (a reduction per wall loop) and the
// slot columns of open faces stay opaque.
bool TriskQ::lower_with(ir::NodeBuilder& b, int u) const
{
    const detail::TriskQCore& C = *core_;
    if (C.rule() == QWallRule::LoopMean || C.has_slots()) return false;
    const TriskQOptions& o = C.options();
    const bool vel = C.needs_velocity();
    if (vel && u < 0 && !o.velocity) return false;
    const auto& L = C.lowering();
    if (!L.ok) return false;
    ir::Program& p = b.program();
    const int q = b.input(0), F = b.input(1);
    using MS = ir::MatrixStencil;
    // The star of the velocity, per stratum of the fluxes.
    std::map<std::pair<unsigned, int>, ir::Ref> su;
    int uf = -1;
    if (vel) {
        if (u >= 0) {
            uf = u;
        } else {
            // Held by reference, as the operator holds it.
            uf = p.add_held_form(std::shared_ptr<const Form>(std::shared_ptr<const Form>(), o.velocity),
                                 "trisk-q velocity");
        }
        ir::NodeBuilder sb(p, {uf}, b.output());
        if (!o.star->lower(sb) || !sb.reductions().empty()) return false;
        for (const auto& st : sb.statements()) {
            if (st.region.kind != ir::Region::Kind::Owned) return false;
            su[{st.stratum, st.component}] = st.value;
        }
    }
    // sum_t w_t value(t) over the terms of S's row (stratum A), unguarded.
    const auto lin = [&](const MS& S, unsigned A, const std::function<ir::Ref(const MS::Term&)>& value) {
        ir::Ref acc = p.constant(0);
        const MS::Row* r = S.row(A, 0);
        if (!r) return acc;
        for (const auto& t : r->terms) acc = p.add(acc, p.multiply(S.weight(p, *r, t), value(t)));
        return acc;
    };
    const auto read = [&](int f) {
        return [&p, f](const MS::Term& t) { return p.read(f, t.stratum, t.component, t.offset); };
    };
    bool missing = false;
    ir::NumScope scope(p);
    using N = ir::Num;
    std::map<unsigned, ir::Ref> qhat, qb;
    for (const auto& r : L.cen->rows()) {
        const unsigned A = r.stratum;
        const ir::Ref cen = lin(*L.cen, A, read(q));
        qb[A] = lin(*L.bq, A, read(q));
        ir::Ref v = -1, w = -1;
        if (vel) {
            v = lin(*L.vel_v, A, [&](const MS::Term& t) {
                const auto it = su.find({t.stratum, t.component});
                if (it == su.end()) {
                    missing = true;
                    return p.constant(0);
                }
                return ir::shifted(p, it->second, t.offset);
            });
            w = lin(*L.vel_w, A, read(uf));
        }
        ir::Ref h = cen;
        if (o.edge == QEdgeReconstruction::Apvm && o.apvm_c != 0) {
            const ir::Ref g1 = lin(*L.g1, A, read(q)), gw = lin(*L.gw, A, read(q));
            const ir::Ref s2 = p.add(p.multiply(v, v), p.multiply(w, w));
            const ir::Ref k = p.divide(p.constant(o.apvm_c), p.function(PointwiseFunction::Sqrt, s2));
            const ir::Ref apvm = p.subtract(cen, p.multiply(k, p.add(p.multiply(v, g1), p.multiply(w, gw))));
            h = p.select(p.negate(s2), cen, apvm); // s = 0: centered
        } else if (o.edge == QEdgeReconstruction::Weno) {
            std::array<ir::Ref, 6> val{}, ok{};
            for (int m = 0; m < 6; ++m) {
                const MS& P = *L.pen[static_cast<std::size_t>(m)];
                val[static_cast<std::size_t>(m)] = lin(P, A, read(q));
                const MS::Row* pr = P.row(A, 0);
                if (pr && pr->terms.size() > 1) return false; // one point per line position
                ok[static_cast<std::size_t>(m)] =
                    pr && !pr->terms.empty() ? P.weight(p, *pr, pr->terms[0]) : p.constant(0);
            }
            // Left-biased along the line when v > 0, mirrored when v < 0.
            const auto side = [&](bool up) {
                std::array<N, 6> x;
                std::array<ir::Ref, 6> have{};
                for (int m = 0; m < 6; ++m) {
                    const auto mm = static_cast<std::size_t>(up ? m : 5 - m);
                    x[static_cast<std::size_t>(m)] = N::of(val[mm]);
                    have[static_cast<std::size_t>(m)] = ok[mm];
                }
                const auto all = [&](int lo, int hi) {
                    ir::Ref a = p.constant(1);
                    for (int m = lo; m <= hi; ++m) a = p.multiply(a, have[static_cast<std::size_t>(m)]);
                    return p.subtract(a, p.constant(0.5));
                };
                const ir::Ref w3 = detail::trisk::weno_value<N>(3, x, o.weno_epsilon).r;
                ir::Ref out = p.select(all(1, 3), w3, cen);
                if (o.weno_order == 5)
                    out = p.select(all(0, 4), detail::trisk::weno_value<N>(5, x, o.weno_epsilon).r, out);
                return out;
            };
            if (o.weno_upwind == QWenoUpwind::Smooth) {
                // The mean of both sides plus c = v / |(v, w)| times half their difference; c = 0 at rest.
                // On wall edges, which have no line, both sides are the centered value.
                const ir::Ref s2 = p.add(p.multiply(v, v), p.multiply(w, w));
                const ir::Ref c = p.select(p.negate(s2), p.constant(0),
                                           p.divide(v, p.function(PointwiseFunction::Sqrt, s2)));
                const ir::Ref left = side(true), right = side(false), half = p.constant(0.5);
                h = p.add(p.multiply(half, p.add(left, right)),
                          p.multiply(p.multiply(half, c), p.subtract(left, right)));
            } else {
                h = p.select(v, p.select(p.negate(v), cen, side(true)), side(false)); // v = 0: centered
            }
        }
        qhat[A] = h;
    }
    if (missing) return false;
    const auto at = [&](const std::map<unsigned, ir::Ref>& m, const MS::Term& t) {
        const auto it = m.find(t.stratum);
        if (it == m.end()) {
            missing = true;
            return p.constant(0);
        }
        return ir::shifted(p, it->second, t.offset);
    };
    // The edge values as a temporary of the lowering (Step::locals), which
    // the emitter computes once per edge (in a rolling buffer) rather than
    // once per column term that reads it.
    const int th = p.add_temporary(p.field(b.output()).space, "edge values of " + name());
    const auto edge = [&](const MS::Term& t) {
        if (!qhat.count(t.stratum)) {
            missing = true;
            return p.constant(0);
        }
        return p.read(th, t.stratum, 0, t.offset);
    };
    std::vector<ir::Statement> rows;
    std::vector<ir::Ref> local;
    for (const auto& r : L.cen->rows()) {
        const unsigned A = r.stratum;
        const ir::Ref mr = lin(*L.mr, A, read(F));
        const ir::Ref b0 = p.multiply(qb[A], lin(*L.m3, A, read(F)));
        const ir::Ref b1 = lin(*L.m3, A, [&](const MS::Term& t) {
            return p.multiply(p.read(F, t.stratum, t.component, t.offset), at(qb, t));
        });
        ir::Ref y = p.multiply(qhat[A], mr);
        y = p.add(y, lin(*L.mc, A, [&](const MS::Term& t) {
            return p.multiply(p.read(F, t.stratum, t.component, t.offset), at(qhat, t));
        }));
        y = p.add(p.add(y, b0), b1);
        ir::Ref yl = p.multiply(p.read(th, A, 0, {0, 0, 0}), mr);
        yl = p.add(yl, lin(*L.mc, A, [&](const MS::Term& t) {
            return p.multiply(p.read(F, t.stratum, t.component, t.offset), edge(t));
        }));
        yl = p.add(p.add(yl, b0), b1);
        rows.push_back(ir::Statement{b.output(), A, r.component, ir::Region{}, y});
        local.push_back(yl);
    }
    std::string why;
    if (missing || !ir::reads_fit(p, rows, why)) return false;
    for (const auto& [A, h] : qhat) b.define_local(ir::Statement{th, A, 0, ir::Region{}, h});
    for (std::size_t k = 0; k < rows.size(); ++k) b.add(rows[k], local[k]);
    return true;
}

NaryPtr TriskQ::node(SpacePtr fluxes, TriskQOptions options)
{
    return std::make_shared<const TriskQNode>(std::move(fluxes), std::move(options));
}

void TriskQ::edge_values(const Form& q, Form& qe) const
{
    detail::require_form(q, left(), name(), "potential vorticity");
    detail::require_form(qe, range(), name(), "edge values");
    const detail::EdgeVelocity vel = core_->velocity();
    Vec ql = q.local_vec();
    const PetscScalar* qa;
    DECLIB_PETSC(VecGetArrayRead(ql, &qa));
    const detail::EdgeStencil S = core_->stencil(qa, vel);
    core_->apply_stencil(S, qa, qe.global_vec());
    DECLIB_PETSC(VecRestoreArrayRead(ql, &qa));
}

} // namespace declib
