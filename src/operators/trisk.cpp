#include "declib/operators/trisk.hpp"

#include <utility>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/pairing.hpp"
#include "detail/petsc.hpp"
#include "detail/spaces.hpp"
#include "stag/trisk.hpp"

namespace declib {

namespace detail {

namespace {

void require_type(const FormSpace& V, int k, Orientation o, const char* who)
{
    require_domain_space(V, who);
    const FormType want{k, o, Bundle::scalar()};
    if (!(V.type() == want))
        throw TypeError(std::string(who) + ": expected a space of " + to_string(want) + "s, got " +
                        to_string(V.type()) + "s");
    if (V.manifold().dimension() != 2)
        throw TypeError(std::string(who) + ": TRiSK operators need a two-dimensional grid");
}

// A temporary vector with the layout of `like`.
struct TmpVec {
    Vec v = nullptr;
    explicit TmpVec(Vec like) { DECLIB_PETSC(VecDuplicate(like, &v)); }
    ~TmpVec() { VecDestroy(&v); }
    TmpVec(const TmpVec&) = delete;
    TmpVec& operator=(const TmpVec&) = delete;
};

} // namespace

// The weights of Phi and the vectors that go with them: the pairing signs
// s_e of the straight 1-forms and the measures of the twisted 2-cells.
class TriskPhiCore {
public:
    TriskPhiCore(SpacePtr s1, PhiScheme scheme, const char* who) : s1_(std::move(s1)), scheme_(scheme)
    {
        require_type(*s1_, 1, Orientation::Straight, who);
        const DiscreteManifold& M = s1_->manifold();
        t1_ = M.space(1, Orientation::Twisted);
        t2_ = M.space(2, Orientation::Twisted);
        coo_ = trisk_phi_coo(*t2_, *t1_, scheme == PhiScheme::Metric);
        mat_ = assemble_trisk(t2_->dm(), t1_->dm(), coo_, MATAIJKOKKOS);
        signs_ = TopologicalPairing::signs(*s1_);
        measures_ = trisk_cell_measures(*t2_);
    }
    ~TriskPhiCore()
    {
        MatDestroy(&mat_);
        VecDestroy(&signs_);
        VecDestroy(&measures_);
    }
    TriskPhiCore(const TriskPhiCore&) = delete;
    TriskPhiCore& operator=(const TriskPhiCore&) = delete;

    const SpacePtr& s1() const noexcept { return s1_; }
    const SpacePtr& t1() const noexcept { return t1_; }
    const SpacePtr& t2() const noexcept { return t2_; }
    PhiScheme scheme() const noexcept { return scheme_; }
    Vec signs() const noexcept { return signs_; }

    // c (+)= a Phi(s u y), all global vectors.
    void wedge(Vec u, Vec y, Vec c, Scalar a = 1, bool add = false) const
    {
        TmpVec t(signs_);
        DECLIB_PETSC(VecPointwiseMult(t.v, u, y));
        DECLIB_PETSC(VecPointwiseMult(t.v, t.v, signs_));
        if (add) {
            TmpVec r(c);
            DECLIB_PETSC(MatMult(mat_, t.v, r.v));
            DECLIB_PETSC(VecAXPY(c, a, r.v));
        } else {
            DECLIB_PETSC(MatMult(mat_, t.v, c));
            if (a != Scalar(1)) DECLIB_PETSC(VecScale(c, a));
        }
    }
    // out = Phi^T w (edge values).
    void to_edges(Vec w, Vec out) const { DECLIB_PETSC(MatMultTranspose(mat_, w, out)); }
    // out = Phi w (twisted 2-cell values) for edge values w.
    void to_cells(Vec w, Vec out) const { DECLIB_PETSC(MatMult(mat_, w, out)); }
    // he = Phi^T (h / |c|).
    void edge_depth(Vec h, Vec he) const
    {
        TmpVec t(h);
        DECLIB_PETSC(VecPointwiseDivide(t.v, h, measures_));
        DECLIB_PETSC(MatMultTranspose(mat_, t.v, he));
    }
    // out = in / |c| on twisted 2-cells.
    void divide_measures(Vec in, Vec out) const { DECLIB_PETSC(VecPointwiseDivide(out, in, measures_)); }

private:
    SpacePtr s1_, t1_, t2_;
    PhiScheme scheme_;
    TriskCoo coo_;
    Mat mat_ = nullptr;
    Vec signs_ = nullptr;
    Vec measures_ = nullptr;
};

namespace {

using CorePtr = std::shared_ptr<const TriskPhiCore>;

void require_form(const Form& f, const SpacePtr& V, const std::string& who, const char* what)
{
    if (!f.space().same_type_as(*V))
        throw TypeError(who + ": " + what + " is a " + to_string(f.type()) + ", expected a " + to_string(V->type()));
}

OpPtr default_star(const SpacePtr& s1, OpPtr star, const SpacePtr& t1, const char* who)
{
    if (!star) return HodgeStar::create(s1);
    if (!star->domain()->same_type_as(*s1) || !star->range()->same_type_as(*t1))
        throw TypeError(std::string(who) + ": the Hodge star must map " + to_string(s1->type()) + "s to " +
                        to_string(t1->type()) + "s");
    return star;
}

// Phi with one argument fixed: y -> Phi(u, y) (left fixed) or u -> Phi(u, y).
class FixedPhi final : public LinearOperator {
public:
    FixedPhi(CorePtr core, const Form& fixed, bool left) : core_(std::move(core)), fixed_(&fixed), left_(left) {}
    const SpacePtr& domain() const noexcept override { return left_ ? core_->t1() : core_->s1(); }
    const SpacePtr& range() const noexcept override { return core_->t2(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        core_->wedge(fixed_->global_vec(), x.global_vec(), y.global_vec());
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        Vec out = x.global_vec();
        core_->to_edges(y.global_vec(), out);
        DECLIB_PETSC(VecPointwiseMult(out, out, fixed_->global_vec()));
        DECLIB_PETSC(VecPointwiseMult(out, out, core_->signs()));
    }
    std::string name() const override { return left_ ? "trisk-phi(fixed, .)" : "trisk-phi(., fixed)"; }

protected:
    PetscObjectState cache_key() const override { return fixed_->state(); }

private:
    CorePtr core_;
    const Form* fixed_;
    bool left_;
};

// The Jacobian of the kinetic energy at u.
class KineticJacobian final : public LinearOperator {
public:
    KineticJacobian(std::shared_ptr<const KineticEnergy> K, const Form& u) : K_(std::move(K)), u_(&u) {}
    const SpacePtr& domain() const noexcept override { return K_->domain(); }
    const SpacePtr& range() const noexcept override { return K_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        K_->apply_jacobian(*u_, x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override { K_->apply_jacobian_transpose(*u_, y, x); }
    std::string name() const override { return "kinetic-energy jacobian"; }

protected:
    PetscObjectState cache_key() const override { return u_->state(); }

private:
    std::shared_ptr<const KineticEnergy> K_;
    const Form* u_;
};

// The mass flux with the mass fixed (u -> F) or the velocity fixed (h -> F).
class FixedMassFlux final : public LinearOperator {
public:
    FixedMassFlux(std::shared_ptr<const MassFlux> F, CorePtr core, OpPtr star, const Form& fixed, bool left)
        : F_(std::move(F)), core_(std::move(core)), star_(std::move(star)), fixed_(&fixed), left_(left)
    {
    }
    const SpacePtr& domain() const noexcept override { return left_ ? F_->right() : F_->left(); }
    const SpacePtr& range() const noexcept override { return F_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        if (left_)
            F_->apply(*fixed_, x, y);
        else
            F_->apply(x, *fixed_, y);
    }
    void apply_transpose(const Form& w, Form& x) const override
    {
        const SpacePtr& s1 = core_->s1();
        const SpacePtr& t1 = core_->t1();
        if (left_) {
            // A^T w = 1/2 (star^T (he w) + he s star(s w)), he from the fixed mass.
            Form he = t1->zeros();
            core_->edge_depth(fixed_->global_vec(), he.global_vec());
            Form a = t1->zeros();
            DECLIB_PETSC(VecPointwiseMult(a.global_vec(), he.global_vec(), w.global_vec()));
            star_->apply_transpose(a, x);
            Form sw = s1->zeros();
            DECLIB_PETSC(VecPointwiseMult(sw.global_vec(), core_->signs(), w.global_vec()));
            Form ssw = t1->zeros();
            star_->apply(sw, ssw);
            Vec r = ssw.global_vec();
            DECLIB_PETSC(VecPointwiseMult(r, r, he.global_vec()));
            DECLIB_PETSC(VecPointwiseMult(r, r, core_->signs()));
            Vec xv = x.global_vec();
            DECLIB_PETSC(VecAXPY(xv, 1, r));
            DECLIB_PETSC(VecScale(xv, 0.5));
        } else {
            // F = B he with B = 1/2 (D_a + S star^T S D_u), a = star u; the
            // transpose is |c|^-1 Phi B^T w, B^T w = 1/2 (a w + u s star(s w)).
            const Form& u = *fixed_;
            Form a = t1->zeros();
            star_->apply(u, a);
            Form sw = s1->zeros();
            DECLIB_PETSC(VecPointwiseMult(sw.global_vec(), core_->signs(), w.global_vec()));
            Form ssw = t1->zeros();
            star_->apply(sw, ssw);
            Vec bt = ssw.global_vec();
            DECLIB_PETSC(VecPointwiseMult(bt, bt, core_->signs()));
            DECLIB_PETSC(VecPointwiseMult(bt, bt, u.global_vec()));
            TmpVec aw(bt);
            DECLIB_PETSC(VecPointwiseMult(aw.v, a.global_vec(), w.global_vec()));
            DECLIB_PETSC(VecAXPY(bt, 1, aw.v));
            DECLIB_PETSC(VecScale(bt, 0.5));
            Vec xv = x.global_vec();
            core_->to_cells(bt, xv);
            core_->divide_measures(xv, xv);
        }
    }
    std::string name() const override { return left_ ? "mass-flux(fixed, .)" : "mass-flux(., fixed)"; }

protected:
    PetscObjectState cache_key() const override { return fixed_->state(); }

private:
    std::shared_ptr<const MassFlux> F_;
    CorePtr core_;
    OpPtr star_;
    const Form* fixed_;
    bool left_;
};

} // namespace

} // namespace detail

// ---------------------------------------------------------------- R and W

TriskR::TriskR(SpacePtr domain, TriskWeights weights) : domain_(std::move(domain)), weights_(weights)
{
    detail::require_type(*domain_, 2, Orientation::Twisted, "TriskR");
    range_ = domain_->manifold().space(2, Orientation::Straight);
    const auto coo = detail::trisk_r_coo(*domain_, *range_, weights == TriskWeights::Metric);
    mat_ = detail::assemble_trisk(range_->dm(), domain_->dm(), coo, MATAIJKOKKOS);
}

TriskR::~TriskR() { MatDestroy(&mat_); }

std::shared_ptr<const TriskR> TriskR::create(SpacePtr domain, TriskWeights weights)
{
    if (!domain) throw Error("TriskR: null space");
    return std::shared_ptr<const TriskR>(new TriskR(std::move(domain), weights));
}

void TriskR::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMult(mat_, x.global_vec(), y.global_vec()));
}

void TriskR::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMultTranspose(mat_, y.global_vec(), x.global_vec()));
}

Mat TriskR::assemble(MatType type) const
{
    const auto coo = detail::trisk_r_coo(*domain_, *range_, weights_ == TriskWeights::Metric);
    return detail::assemble_trisk(range_->dm(), domain_->dm(), coo, type);
}

TriskW::TriskW(SpacePtr domain, TriskWeights weights) : domain_(std::move(domain)), weights_(weights)
{
    detail::require_type(*domain_, 1, Orientation::Twisted, "TriskW");
    range_ = domain_->manifold().space(1, Orientation::Straight);
    const auto coo = detail::trisk_w_coo(*domain_, *range_, weights == TriskWeights::Metric);
    mat_ = detail::assemble_trisk(range_->dm(), domain_->dm(), coo, MATAIJKOKKOS);
}

TriskW::~TriskW() { MatDestroy(&mat_); }

std::shared_ptr<const TriskW> TriskW::create(SpacePtr domain, TriskWeights weights)
{
    if (!domain) throw Error("TriskW: null space");
    return std::shared_ptr<const TriskW>(new TriskW(std::move(domain), weights));
}

void TriskW::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMult(mat_, x.global_vec(), y.global_vec()));
}

void TriskW::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMultTranspose(mat_, y.global_vec(), x.global_vec()));
}

Mat TriskW::assemble(MatType type) const
{
    const auto coo = detail::trisk_w_coo(*domain_, *range_, weights_ == TriskWeights::Metric);
    return detail::assemble_trisk(range_->dm(), domain_->dm(), coo, type);
}

// ---------------------------------------------------------------- Phi

TriskPhi::TriskPhi(std::shared_ptr<const detail::TriskPhiCore> core) : core_(std::move(core)) {}
TriskPhi::~TriskPhi() = default;

std::shared_ptr<const TriskPhi> TriskPhi::create(SpacePtr left, PhiScheme scheme)
{
    if (!left) throw Error("TriskPhi: null space");
    auto core = std::make_shared<const detail::TriskPhiCore>(std::move(left), scheme, "TriskPhi");
    return std::shared_ptr<const TriskPhi>(new TriskPhi(std::move(core)));
}

const SpacePtr& TriskPhi::left() const noexcept { return core_->s1(); }
const SpacePtr& TriskPhi::right() const noexcept { return core_->t1(); }
const SpacePtr& TriskPhi::range() const noexcept { return core_->t2(); }
PhiScheme TriskPhi::scheme() const noexcept { return core_->scheme(); }

void TriskPhi::apply(const Form& a, const Form& b, Form& c) const
{
    detail::require_form(a, left(), name(), "first argument");
    detail::require_form(b, right(), name(), "second argument");
    detail::require_form(c, range(), name(), "output");
    core_->wedge(a.global_vec(), b.global_vec(), c.global_vec());
}

OpPtr TriskPhi::fix_left(const Form& a) const
{
    detail::require_form(a, left(), name(), "fixed argument");
    return std::make_shared<const detail::FixedPhi>(core_, a, true);
}

OpPtr TriskPhi::fix_right(const Form& b) const
{
    detail::require_form(b, right(), name(), "fixed argument");
    return std::make_shared<const detail::FixedPhi>(core_, b, false);
}

// ---------------------------------------------------------------- kinetic energy

KineticEnergy::KineticEnergy(std::shared_ptr<const detail::TriskPhiCore> core, OpPtr star)
    : core_(std::move(core)), star_(std::move(star))
{
}

std::shared_ptr<const KineticEnergy> KineticEnergy::create(SpacePtr domain, PhiScheme scheme, OpPtr star)
{
    if (!domain) throw Error("KineticEnergy: null space");
    auto core = std::make_shared<const detail::TriskPhiCore>(std::move(domain), scheme, "KineticEnergy");
    star = detail::default_star(core->s1(), std::move(star), core->t1(), "KineticEnergy");
    return std::shared_ptr<const KineticEnergy>(new KineticEnergy(std::move(core), std::move(star)));
}

const SpacePtr& KineticEnergy::domain() const noexcept { return core_->s1(); }
const SpacePtr& KineticEnergy::range() const noexcept { return core_->t2(); }

void KineticEnergy::apply(const Form& x, Form& y) const
{
    detail::require_form(x, domain(), name(), "input");
    detail::require_form(y, range(), name(), "output");
    Form su = core_->t1()->zeros();
    star_->apply(x, su);
    core_->wedge(x.global_vec(), su.global_vec(), y.global_vec(), 0.5);
}

void KineticEnergy::apply_jacobian(const Form& x, const Form& v, Form& y) const
{
    detail::require_form(x, domain(), name(), "point");
    detail::require_form(v, domain(), name(), "direction");
    detail::require_form(y, range(), name(), "output");
    Form sx = core_->t1()->zeros(), sv = core_->t1()->zeros();
    star_->apply(x, sx);
    star_->apply(v, sv);
    core_->wedge(v.global_vec(), sx.global_vec(), y.global_vec(), 0.5);
    core_->wedge(x.global_vec(), sv.global_vec(), y.global_vec(), 0.5, true);
}

void KineticEnergy::apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const
{
    detail::require_form(x, domain(), name(), "point");
    detail::require_form(w, range(), name(), "direction");
    detail::require_form(z, domain(), name(), "output");
    // J^T w = 1/2 (s (star x) Phi^T w + star^T (s x Phi^T w)).
    Form p = core_->t1()->zeros();
    core_->to_edges(w.global_vec(), p.global_vec());
    DECLIB_PETSC(VecPointwiseMult(p.global_vec(), p.global_vec(), core_->signs()));
    Form sx = core_->t1()->zeros();
    star_->apply(x, sx);
    Form q = core_->t1()->zeros();
    DECLIB_PETSC(VecPointwiseMult(q.global_vec(), p.global_vec(), x.global_vec()));
    star_->apply_transpose(q, z);
    Vec zv = z.global_vec();
    detail::TmpVec t(zv);
    DECLIB_PETSC(VecPointwiseMult(t.v, p.global_vec(), sx.global_vec()));
    DECLIB_PETSC(VecAXPY(zv, 1, t.v));
    DECLIB_PETSC(VecScale(zv, 0.5));
}

OpPtr KineticEnergy::jacobian(const Form& x) const
{
    detail::require_form(x, domain(), name(), "point");
    return std::make_shared<const detail::KineticJacobian>(
        std::static_pointer_cast<const KineticEnergy>(shared_from_this()), x);
}

// ---------------------------------------------------------------- mass flux

MassFlux::MassFlux(std::shared_ptr<const detail::TriskPhiCore> core, OpPtr star)
    : core_(std::move(core)), star_(std::move(star))
{
}

std::shared_ptr<const MassFlux> MassFlux::create(SpacePtr velocity, PhiScheme scheme, OpPtr star)
{
    if (!velocity) throw Error("MassFlux: null space");
    auto core = std::make_shared<const detail::TriskPhiCore>(std::move(velocity), scheme, "MassFlux");
    star = detail::default_star(core->s1(), std::move(star), core->t1(), "MassFlux");
    return std::shared_ptr<const MassFlux>(new MassFlux(std::move(core), std::move(star)));
}

const SpacePtr& MassFlux::left() const noexcept { return core_->t2(); }
const SpacePtr& MassFlux::right() const noexcept { return core_->s1(); }
const SpacePtr& MassFlux::range() const noexcept { return core_->t1(); }

void MassFlux::edge_depth(const Form& h, Form& he) const
{
    detail::require_form(h, left(), name(), "mass");
    detail::require_form(he, range(), name(), "edge depth");
    core_->edge_depth(h.global_vec(), he.global_vec());
}

void MassFlux::apply(const Form& a, const Form& b, Form& c) const
{
    detail::require_form(a, left(), name(), "first argument");
    detail::require_form(b, right(), name(), "second argument");
    detail::require_form(c, range(), name(), "output");
    // F = 1/2 (he star u + S star^T S (he u)).
    Form he = core_->t1()->zeros();
    core_->edge_depth(a.global_vec(), he.global_vec());
    star_->apply(b, c);
    Vec cv = c.global_vec();
    DECLIB_PETSC(VecPointwiseMult(cv, cv, he.global_vec()));
    Form t = core_->t1()->zeros();
    DECLIB_PETSC(VecPointwiseMult(t.global_vec(), he.global_vec(), b.global_vec()));
    DECLIB_PETSC(VecPointwiseMult(t.global_vec(), t.global_vec(), core_->signs()));
    Form r = core_->s1()->zeros();
    star_->apply_transpose(t, r);
    Vec rv = r.global_vec();
    DECLIB_PETSC(VecPointwiseMult(rv, rv, core_->signs()));
    DECLIB_PETSC(VecAXPY(cv, 1, rv));
    DECLIB_PETSC(VecScale(cv, 0.5));
}

OpPtr MassFlux::fix_left(const Form& a) const
{
    detail::require_form(a, left(), name(), "fixed argument");
    return std::make_shared<const detail::FixedMassFlux>(
        std::static_pointer_cast<const MassFlux>(shared_from_this()), core_, star_, a, true);
}

OpPtr MassFlux::fix_right(const Form& b) const
{
    detail::require_form(b, right(), name(), "fixed argument");
    return std::make_shared<const detail::FixedMassFlux>(
        std::static_pointer_cast<const MassFlux>(shared_from_this()), core_, star_, b, false);
}

// ---------------------------------------------------------------- PV

Form trisk_cell_measures(const SpacePtr& space)
{
    if (!space) throw Error("trisk_cell_measures: null space");
    const FormType want{2, Orientation::Twisted, Bundle::scalar()};
    if (!(space->type() == want) || space->manifold().dimension() != 2)
        throw TypeError("trisk_cell_measures: expected scalar twisted 2-forms on a two-dimensional grid, got " +
                        to_string(space->type()) + "s");
    detail::require_domain_space(*space, "trisk_cell_measures");
    Form m = space->zeros();
    Vec v = detail::trisk_cell_measures(*space);
    DECLIB_PETSC(VecCopy(v, m.global_vec()));
    DECLIB_PETSC(VecDestroy(&v));
    return m;
}

void trisk_potential_vorticity(const Form& eta, const Form& h, const TriskR& R, Form& q)
{
    const std::string who = "trisk_potential_vorticity";
    detail::require_form(eta, R.range(), who, "absolute vorticity");
    detail::require_form(h, R.domain(), who, "mass");
    const SpacePtr q0 = h.space().manifold().space(0, Orientation::Twisted);
    detail::require_form(q, q0, who, "output");
    Form rh = R.range()->zeros();
    R.apply(h, rh);
    DECLIB_PETSC(VecPointwiseDivide(q.global_vec(), eta.global_vec(), rh.global_vec()));
}

Form trisk_potential_vorticity(const Form& eta, const Form& h, const TriskR& R)
{
    Form q = h.space().manifold().space(0, Orientation::Twisted)->zeros();
    trisk_potential_vorticity(eta, h, R, q);
    return q;
}

} // namespace declib
