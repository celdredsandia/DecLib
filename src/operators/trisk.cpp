#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/trisk.hpp"

#include <cmath>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/pairing.hpp"
#include "detail/petsc.hpp"
#include "detail/spaces.hpp"
#include "stag/trisk.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "ir/matrix.hpp"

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
    TriskPhiCore(SpacePtr s1, const PhiOptions& options, const char* who)
        : s1_(std::move(s1)), scheme_(options.scheme)
    {
        require_type(*s1_, 1, Orientation::Straight, who);
        const DiscreteManifold& M = s1_->manifold();
        t1_ = M.space(1, Orientation::Twisted);
        t2_ = M.space(2, Orientation::Twisted);
        coo_ = trisk_scheme_phi_coo(*t2_, *t1_, options, who);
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

    // The rows of Phi with the pairing signs on its columns, Phi(s u y) =
    // sum_e (phi_{c,e} s_e) u_e y_e, for the stencil representation; null
    // when they do not fit the ghost layers. Collective (built on first use).
    const ir::MatrixStencil* phi_stencil() const
    {
        if (!phi_tried_) {
            phi_tried_ = true;
            Mat P = assemble_trisk(t2_->dm(), t1_->dm(), coo_, MATAIJ);
            DECLIB_PETSC(MatDiagonalScale(P, nullptr, signs_));
            phi_stencil_ = ir::MatrixStencil::create(P, t2_->dm(), t1_->dm(), 2, "Phi weights times pairing signs");
            DECLIB_PETSC(MatDestroy(&P));
        }
        return phi_stencil_.get();
    }
    // The rows of the edge depth he = Phi^T (h / |c|), as phi_stencil().
    const ir::MatrixStencil* depth_stencil() const
    {
        if (!depth_tried_) {
            depth_tried_ = true;
            Mat P = assemble_trisk(t2_->dm(), t1_->dm(), coo_, MATAIJ);
            Mat E = nullptr;
            DECLIB_PETSC(MatTranspose(P, MAT_INITIAL_MATRIX, &E));
            TmpVec inv(measures_);
            DECLIB_PETSC(VecCopy(measures_, inv.v));
            DECLIB_PETSC(VecReciprocal(inv.v));
            DECLIB_PETSC(MatDiagonalScale(E, nullptr, inv.v));
            depth_stencil_ = ir::MatrixStencil::create(E, t1_->dm(), t2_->dm(), 2, "Phi weights over cell measures");
            DECLIB_PETSC(MatDestroy(&E));
            DECLIB_PETSC(MatDestroy(&P));
        }
        return depth_stencil_.get();
    }

private:
    SpacePtr s1_, t1_, t2_;
    PhiScheme scheme_;
    TriskCoo coo_;
    Mat mat_ = nullptr;
    Vec signs_ = nullptr;
    Vec measures_ = nullptr;
    mutable std::shared_ptr<const ir::MatrixStencil> phi_stencil_, depth_stencil_;
    mutable bool phi_tried_ = false, depth_tried_ = false;
};

// The terms w_k K_0(A_k u) of a kinetic energy that sums energies of mapped
// velocities (PhiScheme::Hollingsworth, PhiScheme::Custom). A null map is
// the identity; adjoint is the pairing adjoint of the map.
struct KineticTerms {
    struct Term {
        Real weight;
        OpPtr map;
        OpPtr adjoint;
    };
    std::vector<Term> terms;
};

namespace {

using CorePtr = std::shared_ptr<const TriskPhiCore>;

// The Hollingsworth cross average sigma^-1/2 A_0 sigma^1/2 on straight
// 1-forms (A_0 from trisk_cross_average_coo, sigma the diagonal star).
class CrossAverage final : public LinearOperator {
public:
    CrossAverage(SpacePtr s1, const LinearOperator& star) : s1_(std::move(s1)), coo_(trisk_cross_average_coo(*s1_))
    {
        Mat S = star.assemble(MATAIJKOKKOS);
        DECLIB_PETSC(MatCreateVecs(S, nullptr, &root_));
        DECLIB_PETSC(MatGetDiagonal(S, root_));
        DECLIB_PETSC(MatDestroy(&S));
        DECLIB_PETSC(VecSqrtAbs(root_));
        mat_ = assemble(MATAIJKOKKOS);
    }
    ~CrossAverage() override
    {
        MatDestroy(&mat_);
        VecDestroy(&root_);
    }
    CrossAverage(const CrossAverage&) = delete;
    CrossAverage& operator=(const CrossAverage&) = delete;
    const SpacePtr& domain() const noexcept override { return s1_; }
    const SpacePtr& range() const noexcept override { return s1_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMult(mat_, x.global_vec(), y.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMultTranspose(mat_, y.global_vec(), x.global_vec()));
    }
    Mat assemble(MatType type) const override
    {
        // Built in the target type, then scaled with vectors of that type.
        Mat A = assemble_trisk(s1_->dm(), s1_->dm(), coo_, type);
        Vec l = nullptr, r = nullptr;
        DECLIB_PETSC(MatCreateVecs(A, &r, &l));
        const PetscScalar* root;
        PetscScalar *lv, *rv;
        PetscInt n = 0;
        DECLIB_PETSC(VecGetLocalSize(root_, &n));
        DECLIB_PETSC(VecGetArrayRead(root_, &root));
        DECLIB_PETSC(VecGetArray(l, &lv));
        DECLIB_PETSC(VecGetArray(r, &rv));
        for (PetscInt i = 0; i < n; ++i) {
            rv[i] = root[i];
            lv[i] = 1 / root[i];
        }
        DECLIB_PETSC(VecRestoreArray(r, &rv));
        DECLIB_PETSC(VecRestoreArray(l, &lv));
        DECLIB_PETSC(VecRestoreArrayRead(root_, &root));
        DECLIB_PETSC(MatDiagonalScale(A, l, r));
        VecDestroy(&l);
        VecDestroy(&r);
        return A;
    }
    std::string name() const override { return "hollingsworth-average"; }

private:
    SpacePtr s1_;
    TriskCoo coo_;
    Vec root_ = nullptr; // sqrt |sigma|
    Mat mat_ = nullptr;
};

// The terms of `options`, null for the schemes that are one Phi.
std::shared_ptr<const KineticTerms> kinetic_terms(const PhiOptions& options, const SpacePtr& s1, const OpPtr& star,
                                                  const char* who)
{
    auto out = std::make_shared<KineticTerms>();
    if (options.scheme == PhiScheme::Hollingsworth) {
        if (!star->is_diagonal())
            throw TypeError(std::string(who) + ": PhiScheme::Hollingsworth needs a diagonal Hodge star (its "
                                               "cross average is scaled by the star weights)");
        const Real beta = options.cross_weight;
        if (!(beta >= 0 && beta <= 1))
            throw TypeError(std::string(who) + ": the cross weight of PhiScheme::Hollingsworth must lie in [0, 1], "
                                               "got " +
                            std::to_string(beta));
        OpPtr A = std::make_shared<const CrossAverage>(s1, *star);
        out->terms.push_back({1 - beta, nullptr, nullptr});
        out->terms.push_back({beta, A, A->pairing_adjoint()});
        return out;
    }
    if (options.scheme != PhiScheme::Custom) return nullptr;
    if (options.terms.empty())
        throw TypeError(std::string(who) + ": PhiScheme::Custom needs at least one term");
    for (const auto& t : options.terms) {
        if (!(t.weight >= 0) || !std::isfinite(t.weight))
            throw TypeError(std::string(who) + ": the weights of PhiScheme::Custom must be finite and "
                                               "non-negative, got " +
                            std::to_string(t.weight));
        if (t.map && (!t.map->domain()->same_type_as(*s1) || !t.map->range()->same_type_as(*s1)))
            throw TypeError(std::string(who) + ": the maps of PhiScheme::Custom must map " + to_string(s1->type()) +
                            "s to " + to_string(s1->type()) + "s, got " + to_string(t.map->domain()->type()) +
                            "s to " + to_string(t.map->range()->type()) + "s");
        out->terms.push_back({t.weight, t.map, t.map ? t.map->pairing_adjoint() : nullptr});
    }
    return out;
}

// The velocity of a term: A u, or u itself for the identity.
const Form& mapped(const KineticTerms::Term& t, const Form& u, std::optional<Form>& store)
{
    if (!t.map) return u;
    store.emplace((*t.map)(u));
    return *store;
}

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

// The mass flux sum_k w_k A_k^dagger F_0(h, A_k u) of a sum of kinetic
// energies with one argument fixed; `base` is F_0.
class TermsFixedMassFlux final : public LinearOperator {
public:
    TermsFixedMassFlux(std::shared_ptr<const MassFlux> F, std::shared_ptr<const MassFlux> base,
                       std::shared_ptr<const KineticTerms> terms, const Form& fixed, bool left)
        : F_(std::move(F)), base_(std::move(base)), terms_(std::move(terms)), fixed_(&fixed), left_(left)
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
        // Term k is A^dagger F_0(h, A .) (h fixed) or A^dagger F_0(., A u)
        // (u fixed); its transpose starts with (A^dagger)^T w.
        DECLIB_PETSC(VecZeroEntries(x.global_vec()));
        Form t = domain()->zeros();
        for (const auto& term : terms_->terms) {
            std::optional<Form> wa;
            const Form* wk = &w;
            if (term.adjoint) {
                wa.emplace(range()->zeros());
                term.adjoint->apply_transpose(w, *wa);
                wk = &*wa;
            }
            if (left_) {
                Form r = base_->right()->zeros();
                base_->fix_left(*fixed_)->apply_transpose(*wk, r);
                if (term.map)
                    term.map->apply_transpose(r, t);
                else
                    DECLIB_PETSC(VecCopy(r.global_vec(), t.global_vec()));
            } else {
                std::optional<Form> store;
                const Form& ua = mapped(term, *fixed_, store);
                base_->fix_right(ua)->apply_transpose(*wk, t);
            }
            DECLIB_PETSC(VecAXPY(x.global_vec(), term.weight, t.global_vec()));
        }
    }
    std::string name() const override { return left_ ? "mass-flux(fixed, .)" : "mass-flux(., fixed)"; }

protected:
    PetscObjectState cache_key() const override { return fixed_->state(); }

private:
    std::shared_ptr<const MassFlux> F_, base_;
    std::shared_ptr<const KineticTerms> terms_;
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

TriskW::TriskW(SpacePtr domain, TriskWeights weights, std::vector<BoundaryRegion> open)
    : domain_(std::move(domain)), weights_(weights), open_(std::move(open))
{
    detail::require_type(*domain_, 1, Orientation::Twisted, "TriskW");
    detail::require_open_supported(*domain_, open_, "TriskW");
    range_ = domain_->manifold().space(1, Orientation::Straight);
    const auto coo = detail::trisk_w_coo(*domain_, *range_, weights == TriskWeights::Metric, open_);
    mat_ = detail::assemble_trisk(range_->dm(), domain_->dm(), coo, MATAIJKOKKOS);
    const auto lift = detail::trisk_slot_lift(
        *domain_, *range_, detail::trisk_w_slot_entries(*domain_, *range_, weights == TriskWeights::Metric, open_));
    slot_row_ = lift.row;
    slot_col_ = lift.col;
    slot_w_ = lift.w;
    slots_ = detail::trisk_has_slots(*domain_, open_);
}

TriskW::~TriskW() { MatDestroy(&mat_); }

std::shared_ptr<const TriskW> TriskW::create(SpacePtr domain, TriskWeights weights, std::vector<BoundaryRegion> open)
{
    if (!domain) throw Error("TriskW: null space");
    return std::shared_ptr<const TriskW>(new TriskW(std::move(domain), weights, std::move(open)));
}

void TriskW::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMult(mat_, x.global_vec(), y.global_vec()));
    if (slots_) detail::add_slot_lift(*range_, slot_row_, slot_col_, slot_w_, x, y.global_vec());
}

void TriskW::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMultTranspose(mat_, y.global_vec(), x.global_vec()));
    if (slots_)
        detail::slot_lift_transpose(slot_row_, slot_col_, slot_w_, y, x);
    else
        x.clear_data();
}

Mat TriskW::assemble(MatType type) const
{
    const auto coo = detail::trisk_w_coo(*domain_, *range_, weights_ == TriskWeights::Metric, open_);
    return detail::assemble_trisk(range_->dm(), domain_->dm(), coo, type);
}

// ---------------------------------------------------------------- half cells at boundaries

TriskHalfCellFlux::TriskHalfCellFlux(SpacePtr domain) : domain_(std::move(domain))
{
    detail::require_type(*domain_, 2, Orientation::Twisted, "TriskHalfCellFlux");
    range_ = domain_->manifold().space(1, Orientation::Twisted);
    mat_ = detail::assemble_trisk(range_->dm(), domain_->dm(), detail::trisk_half_cell_coo(*domain_, *range_),
                                  MATAIJKOKKOS);
}

TriskHalfCellFlux::~TriskHalfCellFlux() { MatDestroy(&mat_); }

std::shared_ptr<const TriskHalfCellFlux> TriskHalfCellFlux::create(SpacePtr domain)
{
    if (!domain) throw Error("TriskHalfCellFlux: null space");
    return std::shared_ptr<const TriskHalfCellFlux>(new TriskHalfCellFlux(std::move(domain)));
}

OpPtr TriskHalfCellFlux::correction(SpacePtr fluxes)
{
    if (!fluxes) throw Error("TriskHalfCellFlux: null space");
    detail::require_type(*fluxes, 1, Orientation::Twisted, "TriskHalfCellFlux");
    const OpPtr d = ExteriorDerivative::create(fluxes);
    return identity(fluxes) + create(d->range()) * d;
}

void TriskHalfCellFlux::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMult(mat_, x.global_vec(), y.global_vec()));
}

void TriskHalfCellFlux::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMultTranspose(mat_, y.global_vec(), x.global_vec()));
    x.clear_data();
}

Mat TriskHalfCellFlux::assemble(MatType type) const
{
    return detail::assemble_trisk(range_->dm(), domain_->dm(), detail::trisk_half_cell_coo(*domain_, *range_), type);
}

// ---------------------------------------------------------------- Phi

TriskPhi::TriskPhi(std::shared_ptr<const detail::TriskPhiCore> core) : core_(std::move(core)) {}
TriskPhi::~TriskPhi() = default;

std::shared_ptr<const TriskPhi> TriskPhi::create(SpacePtr left, const PhiOptions& scheme)
{
    if (!left) throw Error("TriskPhi: null space");
    if (scheme.scheme == PhiScheme::Hollingsworth || scheme.scheme == PhiScheme::Custom)
        throw TypeError("TriskPhi: PhiScheme::Hollingsworth and PhiScheme::Custom sum kinetic energies of mapped "
                        "velocities and are not one product; use KineticEnergy and MassFlux");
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

namespace detail {
namespace {

// y (+)= a K_0(x) = a/2 Phi(x, star x).
void kinetic0(const TriskPhiCore& core, const LinearOperator& star, const Form& x, Form& y, Scalar a, bool add)
{
    Form sx = core.t1()->zeros();
    star.apply(x, sx);
    core.wedge(x.global_vec(), sx.global_vec(), y.global_vec(), 0.5 * a, add);
}

// y (+)= a J_0(x) v.
void kinetic0_jacobian(const TriskPhiCore& core, const LinearOperator& star, const Form& x, const Form& v, Form& y,
                       Scalar a, bool add)
{
    Form sx = core.t1()->zeros(), sv = core.t1()->zeros();
    star.apply(x, sx);
    star.apply(v, sv);
    core.wedge(v.global_vec(), sx.global_vec(), y.global_vec(), 0.5 * a, add);
    core.wedge(x.global_vec(), sv.global_vec(), y.global_vec(), 0.5 * a, true);
}

// z = J_0(x)^T w = 1/2 (s (star x) Phi^T w + star^T (s x Phi^T w)).
void kinetic0_jacobian_transpose(const TriskPhiCore& core, const LinearOperator& star, const Form& x, const Form& w,
                                 Form& z)
{
    Form p = core.t1()->zeros();
    core.to_edges(w.global_vec(), p.global_vec());
    DECLIB_PETSC(VecPointwiseMult(p.global_vec(), p.global_vec(), core.signs()));
    Form sx = core.t1()->zeros();
    star.apply(x, sx);
    Form q = core.t1()->zeros();
    DECLIB_PETSC(VecPointwiseMult(q.global_vec(), p.global_vec(), x.global_vec()));
    star.apply_transpose(q, z);
    Vec zv = z.global_vec();
    TmpVec t(zv);
    DECLIB_PETSC(VecPointwiseMult(t.v, p.global_vec(), sx.global_vec()));
    DECLIB_PETSC(VecAXPY(zv, 1, t.v));
    DECLIB_PETSC(VecScale(zv, 0.5));
}

} // namespace
} // namespace detail

KineticEnergy::KineticEnergy(std::shared_ptr<const detail::TriskPhiCore> core, OpPtr star,
                             std::shared_ptr<const detail::KineticTerms> terms)
    : core_(std::move(core)), star_(std::move(star)), terms_(std::move(terms))
{
}

std::shared_ptr<const KineticEnergy> KineticEnergy::create(SpacePtr domain, const PhiOptions& scheme, OpPtr star)
{
    if (!domain) throw Error("KineticEnergy: null space");
    auto core = std::make_shared<const detail::TriskPhiCore>(std::move(domain), scheme, "KineticEnergy");
    star = detail::default_star(core->s1(), std::move(star), core->t1(), "KineticEnergy");
    auto terms = detail::kinetic_terms(scheme, core->s1(), star, "KineticEnergy");
    return std::shared_ptr<const KineticEnergy>(new KineticEnergy(std::move(core), std::move(star), std::move(terms)));
}

const SpacePtr& KineticEnergy::domain() const noexcept { return core_->s1(); }
const SpacePtr& KineticEnergy::range() const noexcept { return core_->t2(); }
PhiScheme KineticEnergy::scheme() const noexcept { return core_->scheme(); }

void KineticEnergy::apply(const Form& x, Form& y) const
{
    detail::require_form(x, domain(), name(), "input");
    detail::require_form(y, range(), name(), "output");
    if (!terms_) {
        detail::kinetic0(*core_, *star_, x, y, 1, false);
        return;
    }
    bool add = false;
    for (const auto& t : terms_->terms) {
        std::optional<Form> store;
        detail::kinetic0(*core_, *star_, detail::mapped(t, x, store), y, t.weight, add);
        add = true;
    }
}

void KineticEnergy::apply_jacobian(const Form& x, const Form& v, Form& y) const
{
    detail::require_form(x, domain(), name(), "point");
    detail::require_form(v, domain(), name(), "direction");
    detail::require_form(y, range(), name(), "output");
    if (!terms_) {
        detail::kinetic0_jacobian(*core_, *star_, x, v, y, 1, false);
        return;
    }
    bool add = false;
    for (const auto& t : terms_->terms) {
        std::optional<Form> xs, vs;
        detail::kinetic0_jacobian(*core_, *star_, detail::mapped(t, x, xs), detail::mapped(t, v, vs), y, t.weight,
                                  add);
        add = true;
    }
}

void KineticEnergy::apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const
{
    detail::require_form(x, domain(), name(), "point");
    detail::require_form(w, range(), name(), "direction");
    detail::require_form(z, domain(), name(), "output");
    if (!terms_) {
        detail::kinetic0_jacobian_transpose(*core_, *star_, x, w, z);
        return;
    }
    // J^T w = sum_k w_k A_k^T J_0(A_k x)^T w.
    DECLIB_PETSC(VecZeroEntries(z.global_vec()));
    Form r = domain()->zeros(), t = domain()->zeros();
    for (const auto& term : terms_->terms) {
        std::optional<Form> xs;
        detail::kinetic0_jacobian_transpose(*core_, *star_, detail::mapped(term, x, xs), w, r);
        if (term.map)
            term.map->apply_transpose(r, t);
        else
            DECLIB_PETSC(VecCopy(r.global_vec(), t.global_vec()));
        DECLIB_PETSC(VecAXPY(z.global_vec(), term.weight, t.global_vec()));
    }
}

DerivativeQuality KineticEnergy::differentiability(int) const noexcept { return DerivativeQuality::Exact; }

void KineticEnergy::apply_second_derivative(const Form& x, const Form& v1, const Form& v2, Form& y) const
{
    detail::require_form(x, domain(), name(), "point");
    apply_jacobian(v2, v1, y);
}

void KineticEnergy::apply_second_derivative_transpose(const Form& x, const Form& v, const Form& w, Form& z) const
{
    detail::require_form(x, domain(), name(), "point");
    apply_jacobian_transpose(v, w, z);
}

OpPtr KineticEnergy::jacobian(const Form& x) const
{
    detail::require_form(x, domain(), name(), "point");
    return std::make_shared<const detail::KineticJacobian>(
        std::static_pointer_cast<const KineticEnergy>(shared_from_this()), x);
}

// ---------------------------------------------------------------- mass flux

MassFlux::MassFlux(std::shared_ptr<const detail::TriskPhiCore> core, OpPtr star,
                   std::shared_ptr<const detail::KineticTerms> terms)
    : core_(std::move(core)), star_(std::move(star)), terms_(std::move(terms))
{
    if (terms_) base_ = std::shared_ptr<const MassFlux>(new MassFlux(core_, star_, nullptr));
}

std::shared_ptr<const MassFlux> MassFlux::create(SpacePtr velocity, const PhiOptions& scheme, OpPtr star)
{
    if (!velocity) throw Error("MassFlux: null space");
    auto core = std::make_shared<const detail::TriskPhiCore>(std::move(velocity), scheme, "MassFlux");
    star = detail::default_star(core->s1(), std::move(star), core->t1(), "MassFlux");
    auto terms = detail::kinetic_terms(scheme, core->s1(), star, "MassFlux");
    return std::shared_ptr<const MassFlux>(new MassFlux(std::move(core), std::move(star), std::move(terms)));
}

const SpacePtr& MassFlux::left() const noexcept { return core_->t2(); }
const SpacePtr& MassFlux::right() const noexcept { return core_->s1(); }
const SpacePtr& MassFlux::range() const noexcept { return core_->t1(); }
PhiScheme MassFlux::scheme() const noexcept { return core_->scheme(); }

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
    if (terms_) {
        // F = sum_k w_k A_k^dagger F_0(h, A_k u).
        DECLIB_PETSC(VecZeroEntries(c.global_vec()));
        Form f = range()->zeros(), g = range()->zeros();
        for (const auto& t : terms_->terms) {
            std::optional<Form> store;
            base_->apply(a, detail::mapped(t, b, store), f);
            const Form* r = &f;
            if (t.adjoint) {
                t.adjoint->apply(f, g);
                r = &g;
            }
            DECLIB_PETSC(VecAXPY(c.global_vec(), t.weight, r->global_vec()));
        }
        return;
    }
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
    auto self = std::static_pointer_cast<const MassFlux>(shared_from_this());
    if (terms_) return std::make_shared<const detail::TermsFixedMassFlux>(self, base_, terms_, a, true);
    return std::make_shared<const detail::FixedMassFlux>(self, core_, star_, a, true);
}

OpPtr MassFlux::fix_right(const Form& b) const
{
    detail::require_form(b, right(), name(), "fixed argument");
    auto self = std::static_pointer_cast<const MassFlux>(shared_from_this());
    if (terms_) return std::make_shared<const detail::TermsFixedMassFlux>(self, base_, terms_, b, false);
    return std::make_shared<const detail::FixedMassFlux>(self, core_, star_, b, false);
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

// ---------------------------------------------------------------- lowerings

namespace detail {
namespace {

// The values of a linear operator's output written for the form x (its
// statements at p by stratum and component), as the operator lowers them;
// false when it has no lowering or writes data parts.
bool lowered_values(const LinearOperator& op, ir::Program& p, int x, int out,
                    std::map<std::pair<unsigned, int>, ir::Ref>& values)
{
    ir::NodeBuilder sb(p, {x}, out);
    if (!op.lower(sb) || !sb.reductions().empty()) return false;
    for (const auto& st : sb.statements()) {
        if (st.region.kind != ir::Region::Kind::Owned) return false;
        values[{st.stratum, st.component}] = st.value;
    }
    return true;
}

// The matrix rows of an assembled TRiSK operator, built on first use.
const ir::MatrixStencil* matrix_stencil(const LinearOperator& op, std::shared_ptr<const ir::MatrixStencil>& cache,
                                        bool& tried, const char* what)
{
    if (!tried) {
        tried = true;
        Mat A = op.assemble(MATAIJ);
        cache = ir::MatrixStencil::create(A, op.range()->dm(), op.domain()->dm(), 2, what);
        DECLIB_PETSC(MatDestroy(&A));
    }
    return cache.get();
}

} // namespace
} // namespace detail

bool TriskR::lower(ir::NodeBuilder& b) const
{
    const auto* S = detail::matrix_stencil(*this, stencil_, lowered_, "R weights");
    return S && S->lower(b);
}

bool TriskW::lower(ir::NodeBuilder& b) const
{
    // The slot columns read the natural data of the fluxes: opaque.
    if (slots_) return false;
    const auto* S = detail::matrix_stencil(*this, stencil_, lowered_, "W weights");
    return S && S->lower(b);
}

bool TriskHalfCellFlux::lower(ir::NodeBuilder& b) const
{
    const auto* S = detail::matrix_stencil(*this, stencil_, lowered_, "half cell weights");
    return S && S->lower(b);
}

bool TriskPhi::lower(ir::NodeBuilder& b) const
{
    if (b.inputs() != 2) return false;
    const auto* P = core_->phi_stencil();
    if (!P) return false;
    ir::Program& p = b.program();
    const int u = b.input(0), y = b.input(1);
    for (const auto& r : P->rows()) {
        const ir::Ref v = P->sum(p, r, u, [&](const ir::MatrixStencil::Term& t) {
            return p.multiply(p.read(u, t.stratum, t.component, t.offset), p.read(y, t.stratum, t.component, t.offset));
        });
        b.assign(r.stratum, r.component, v < 0 ? p.constant(0) : v);
    }
    return true;
}

bool KineticEnergy::lower(ir::NodeBuilder& b) const
{
    // K = 1/2 Phi(s u star u), with the star's rows inlined at each edge.
    if (terms_ || b.inputs() != 1) return false;
    const auto* P = core_->phi_stencil();
    if (!P) return false;
    ir::Program& p = b.program();
    const int u = b.input(0);
    std::map<std::pair<unsigned, int>, ir::Ref> su;
    if (!detail::lowered_values(*star_, p, u, b.output(), su)) return false;
    bool missing = false;
    for (const auto& r : P->rows()) {
        const ir::Ref v = P->sum(p, r, u, [&](const ir::MatrixStencil::Term& t) {
            const auto it = su.find({t.stratum, t.component});
            if (it == su.end()) {
                missing = true;
                return p.constant(0);
            }
            return p.multiply(p.read(u, t.stratum, t.component, t.offset), ir::shifted(p, it->second, t.offset));
        });
        b.assign(r.stratum, r.component, v < 0 ? p.constant(0) : p.multiply(p.constant(0.5), v));
    }
    std::string why;
    return !missing && ir::reads_fit(p, b.statements(), why);
}

bool MassFlux::lower(ir::NodeBuilder& b) const
{
    // With a diagonal star F = he star u, he = Phi^T (h / |c|); other stars
    // need the star's transpose and stay opaque.
    if (terms_ || b.inputs() != 2 || !star_->is_diagonal()) return false;
    const auto* D = core_->depth_stencil();
    if (!D) return false;
    ir::Program& p = b.program();
    const int h = b.input(0), u = b.input(1);
    std::map<std::pair<unsigned, int>, ir::Ref> su;
    if (!detail::lowered_values(*star_, p, u, b.output(), su)) return false;
    for (const auto& r : D->rows()) {
        const ir::Ref he = D->sum(p, r, h, [&](const ir::MatrixStencil::Term& t) {
            return p.read(h, t.stratum, t.component, t.offset);
        });
        const auto it = su.find({r.stratum, r.component});
        if (he < 0) {
            b.assign(r.stratum, r.component, p.constant(0));
            continue;
        }
        if (it == su.end()) return false;
        b.assign(r.stratum, r.component, p.multiply(he, it->second));
    }
    std::string why;
    return ir::reads_fit(p, b.statements(), why);
}

} // namespace declib
