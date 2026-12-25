#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/trisk.hpp"

#include <cmath>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/pairing.hpp"
#include "detail/petsc.hpp"
#include "detail/spaces.hpp"
#include "stag/trisk.hpp"
#include "stag/trisk_grid.hpp"
#include "ir/builder.hpp"
#include "ir/matrix.hpp"
#include "operators/own_statements.hpp"
#include "operators/statement_node.hpp"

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

// The weights of Phi, with the pairing signs s_e of the straight 1-forms and
// the measures of the twisted 2-cells, as the rows that the statements read.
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
        signs_ = TopologicalPairing::signs(*s1_);
        measures_ = trisk_cell_measures(*t2_);
    }
    ~TriskPhiCore()
    {
        VecDestroy(&signs_);
        VecDestroy(&measures_);
    }
    TriskPhiCore(const TriskPhiCore&) = delete;
    TriskPhiCore& operator=(const TriskPhiCore&) = delete;

    const SpacePtr& s1() const noexcept { return s1_; }
    const SpacePtr& t1() const noexcept { return t1_; }
    const SpacePtr& t2() const noexcept { return t2_; }
    PhiScheme scheme() const noexcept { return scheme_; }

    // The rows of Phi with the pairing signs on its columns, Phi(s u y) =
    // sum_e (phi_{c,e} s_e) u_e y_e. Collective (built on first use).
    const ir::MatrixStencil* phi_stencil() const
    {
        if (!phi_stencil_) {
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
        if (!depth_stencil_) {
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
    Vec signs_ = nullptr;
    Vec measures_ = nullptr;
    mutable std::shared_ptr<const ir::MatrixStencil> phi_stencil_, depth_stencil_;
};

// The terms w_k K_0(A_k u) of a kinetic energy (more than one, or with a
// map, for PhiScheme::Hollingsworth and PhiScheme::Custom). A null map is
// the identity; adjoint is the pairing adjoint of the map.
struct KineticTerm {
    Real weight;
    OpPtr map;
    OpPtr adjoint;
};

namespace {

// The matrix rows of an assembled TRiSK operator, built on first use, with
// the entries `outside` in natural-data columns.
const ir::MatrixStencil* matrix_stencil(const LinearOperator& op, std::shared_ptr<const ir::MatrixStencil>& cache,
                                        const char* what,
                                        const std::vector<ir::MatrixStencil::OutsideEntry>& outside = {})
{
    if (!cache) {
        Mat A = op.assemble(MATAIJ);
        cache = ir::MatrixStencil::create(A, op.range()->dm(), op.domain()->dm(), 2, what, outside);
        DECLIB_PETSC(MatDestroy(&A));
        if (!cache) throw Error(op.name() + ": the weights reach beyond the ghost layers (internal error)");
    }
    return cache.get();
}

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
    }
    ~CrossAverage() override { VecDestroy(&root_); }
    CrossAverage(const CrossAverage&) = delete;
    CrossAverage& operator=(const CrossAverage&) = delete;
    const SpacePtr& domain() const noexcept override { return s1_; }
    const SpacePtr& range() const noexcept override { return s1_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        apply_statements(x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        apply_statements_transpose(y, x);
    }
    bool lower(ir::NodeBuilder& b) const override
    {
        return matrix_stencil(*this, stencil_, "weights of the Hollingsworth average")->lower(b);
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
    mutable std::shared_ptr<const ir::MatrixStencil> stencil_;
};

// The terms of `options`: one identity for the schemes that are one Phi.
std::vector<KineticTerm> kinetic_terms(const PhiOptions& options, const SpacePtr& s1, const OpPtr& star,
                                       const char* who)
{
    std::vector<KineticTerm> out;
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
        out.push_back({1 - beta, nullptr, nullptr});
        out.push_back({beta, A, A->pairing_adjoint()});
        return out;
    }
    if (options.scheme != PhiScheme::Custom) return {{1, nullptr, nullptr}};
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
        out.push_back({t.weight, t.map, t.map ? t.map->pairing_adjoint() : nullptr});
    }
    return out;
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

Expr sum_of(std::vector<Expr> parts)
{
    Expr s = parts.front();
    for (std::size_t k = 1; k < parts.size(); ++k) s = s + parts[k];
    return s;
}

// The edge depth h -> he = Phi^T (h / |c|), one value per edge in the layout
// of the twisted 1-forms.
class EdgeDepth final : public LinearOperator {
public:
    explicit EdgeDepth(CorePtr core) : core_(std::move(core)) {}
    const SpacePtr& domain() const noexcept override { return core_->t2(); }
    const SpacePtr& range() const noexcept override { return core_->t1(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        apply_statements(x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        apply_statements_transpose(y, x);
    }
    Mat assemble(MatType type) const override { return assemble_statements(type); }
    bool lower(ir::NodeBuilder& b) const override { return core_->depth_stencil()->lower(b); }
    std::string name() const override { return "edge-depth"; }

private:
    CorePtr core_;
};

// (h, x) -> he x, edge by edge, for x a 1-form of the space `edges`
// (straight or twisted: one value per edge in both).
class DepthTimes final : public BilinearOperator {
public:
    DepthTimes(CorePtr core, SpacePtr edges) : core_(std::move(core)), edges_(std::move(edges)) {}
    const SpacePtr& left() const noexcept override { return core_->t2(); }
    const SpacePtr& right() const noexcept override { return edges_; }
    const SpacePtr& range() const noexcept override { return edges_; }
    void apply(const Form& a, const Form& b, Form& c) const override { apply_statements(a, b, c); }
    OpPtr fix_left(const Form& a) const override
    {
        return with_fixed_argument(shared_from_this(), 0, a, "edge-depth(fixed) times");
    }
    OpPtr fix_right(const Form& b) const override
    {
        return with_fixed_argument(shared_from_this(), 1, b, "edge-depth times fixed");
    }
    std::string name() const override { return "edge-depth times"; }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 2) return false;
        const auto* D = core_->depth_stencil();
        ir::Program& p = b.program();
        const int h = b.input(0), x = b.input(1);
        // An edge has the same place in both layouts.
        for (const auto& r : D->rows()) {
            const ir::Ref he = D->sum(p, r, h, [&](const ir::MatrixStencil::Term& t) {
                return p.read(h, t.stratum, t.component, t.offset);
            });
            b.assign(r.stratum, r.component,
                     he < 0 ? p.constant(0) : p.multiply(he, p.read(x, r.stratum, r.component)));
        }
        return true;
    }

private:
    CorePtr core_;
    SpacePtr edges_;
};

} // namespace

} // namespace detail

// ---------------------------------------------------------------- R and W

TriskR::TriskR(SpacePtr domain, TriskWeights weights) : domain_(std::move(domain)), weights_(weights)
{
    detail::require_type(*domain_, 2, Orientation::Twisted, "TriskR");
    (void)detail::trisk::TriskGrid(*domain_, weights == TriskWeights::Metric, "TriskR"); // checks the geometry
    range_ = domain_->manifold().space(2, Orientation::Straight);
}

std::shared_ptr<const TriskR> TriskR::create(SpacePtr domain, TriskWeights weights)
{
    if (!domain) throw Error("TriskR: null space");
    return std::shared_ptr<const TriskR>(new TriskR(std::move(domain), weights));
}

void TriskR::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    apply_statements(x, y);
}

void TriskR::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    apply_statements_transpose(y, x);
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
    (void)detail::trisk::TriskGrid(*domain_, weights == TriskWeights::Metric, "TriskW"); // checks the geometry
    detail::require_open_supported(*domain_, open_, "TriskW");
    range_ = domain_->manifold().space(1, Orientation::Straight);
    slots_ = detail::trisk_has_slots(*domain_, open_);
}

std::shared_ptr<const TriskW> TriskW::create(SpacePtr domain, TriskWeights weights, std::vector<BoundaryRegion> open)
{
    if (!domain) throw Error("TriskW: null space");
    return std::shared_ptr<const TriskW>(new TriskW(std::move(domain), weights, std::move(open)));
}

void TriskW::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    apply_statements(x, y);
}

void TriskW::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    apply_statements_transpose(y, x);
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
    mat_ = assemble(MATAIJKOKKOS);
    stencil_ = ir::MatrixStencil::create(mat_, range_->dm(), domain_->dm(), 2, "half cell weights");
    if (stencil_) DECLIB_PETSC(MatDestroy(&mat_));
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
    if (!mat_) return apply_statements(x, y);
    DECLIB_PETSC(MatMult(mat_, x.global_vec(), y.global_vec()));
}

void TriskHalfCellFlux::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    if (!mat_) return apply_statements_transpose(y, x);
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
    apply_statements(a, b, c);
}

OpPtr TriskPhi::fix_left(const Form& a) const
{
    detail::require_form(a, left(), name(), "fixed argument");
    return detail::with_fixed_argument(shared_from_this(), 0, a, "trisk-phi(fixed, .)");
}

OpPtr TriskPhi::fix_right(const Form& b) const
{
    detail::require_form(b, right(), name(), "fixed argument");
    return detail::with_fixed_argument(shared_from_this(), 1, b, "trisk-phi(., fixed)");
}

// ---------------------------------------------------------------- kinetic energy

KineticEnergy::KineticEnergy(std::shared_ptr<const detail::TriskPhiCore> core, OpPtr star, PhiScheme scheme,
                             const std::vector<detail::KineticTerm>& terms)
    : domain_(core->s1()), range_(core->t2()), scheme_(scheme), star_(std::move(star))
{
    // K(u) = sum_k w_k/2 Phi(A_k u, star A_k u).
    const auto phi = std::shared_ptr<const TriskPhi>(new TriskPhi(std::move(core)));
    const Expr u = Expr::argument(domain_, "u");
    std::vector<Expr> parts;
    for (const auto& t : terms) {
        const Expr v = t.map ? (*t.map)(u) : u;
        parts.push_back(Scalar(0.5 * t.weight) * (*phi)(v, (*star_)(v)));
    }
    graph_ = ComposedOperator::create(detail::sum_of(std::move(parts)), {u}, name());
}

std::shared_ptr<const KineticEnergy> KineticEnergy::create(SpacePtr domain, const PhiOptions& scheme, OpPtr star)
{
    if (!domain) throw Error("KineticEnergy: null space");
    auto core = std::make_shared<const detail::TriskPhiCore>(std::move(domain), scheme, "KineticEnergy");
    star = detail::default_star(core->s1(), std::move(star), core->t1(), "KineticEnergy");
    const auto terms = detail::kinetic_terms(scheme, core->s1(), star, "KineticEnergy");
    return std::shared_ptr<const KineticEnergy>(new KineticEnergy(std::move(core), std::move(star), scheme.scheme, terms));
}

const SpacePtr& KineticEnergy::domain() const noexcept { return domain_; }
const SpacePtr& KineticEnergy::range() const noexcept { return range_; }
PhiScheme KineticEnergy::scheme() const noexcept { return scheme_; }

void KineticEnergy::apply(const Form& x, Form& y) const
{
    detail::require_form(x, domain(), name(), "input");
    detail::require_form(y, range(), name(), "output");
    graph_->apply(x, y);
}

void KineticEnergy::apply_jacobian(const Form& x, const Form& v, Form& y) const
{
    detail::require_form(x, domain(), name(), "point");
    detail::require_form(v, domain(), name(), "direction");
    detail::require_form(y, range(), name(), "output");
    graph_->apply_jacobian(x, v, y);
}

void KineticEnergy::apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const
{
    detail::require_form(x, domain(), name(), "point");
    detail::require_form(w, range(), name(), "direction");
    detail::require_form(z, domain(), name(), "output");
    graph_->apply_jacobian_transpose(x, w, z);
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
    return detail::graph_argument(graph_, 0, {&x}, true, "d(kinetic-energy)");
}

bool KineticEnergy::lower(ir::NodeBuilder& b) const { return ir::lower_subgraph(b, *graph_); }

// ---------------------------------------------------------------- mass flux

MassFlux::MassFlux(std::shared_ptr<const detail::TriskPhiCore> core, OpPtr star, PhiScheme scheme,
                   const std::vector<detail::KineticTerm>& terms)
    : left_(core->t2()), right_(core->s1()), range_(core->t1()), scheme_(scheme), star_(std::move(star)),
      depth_(std::make_shared<const detail::EdgeDepth>(core))
{
    // F = sum_k w_k A_k^dagger F_0(h, A_k u) with
    // F_0(h, v) = 1/2 (he star v + S star^T S (he v)), S the signs of <v, .>;
    // <star u, v> = -<v, star u> for 1-forms in 2D, so S star^T S is minus the
    // pairing adjoint. For a diagonal star F_0 = he star v.
    const Expr h = Expr::argument(left_, "h"), u = Expr::argument(right_, "u");
    const auto times = std::make_shared<const detail::DepthTimes>(core, range_);
    const auto inside = star_->is_diagonal() ? nullptr : std::make_shared<const detail::DepthTimes>(core, right_);
    const OpPtr adjoint = star_->is_diagonal() ? nullptr : star_->pairing_adjoint();
    std::vector<Expr> parts;
    for (const auto& t : terms) {
        const Expr v = t.map ? (*t.map)(u) : u;
        Expr f = (*times)(h, (*star_)(v));
        if (adjoint) f = Scalar(0.5) * (f - (*adjoint)((*inside)(h, v)));
        if (t.adjoint) f = (*t.adjoint)(f);
        parts.push_back(t.weight == 1 ? f : Scalar(t.weight) * f);
    }
    graph_ = ComposedOperator::create(detail::sum_of(std::move(parts)), {h, u}, name());
}

std::shared_ptr<const MassFlux> MassFlux::create(SpacePtr velocity, const PhiOptions& scheme, OpPtr star)
{
    if (!velocity) throw Error("MassFlux: null space");
    auto core = std::make_shared<const detail::TriskPhiCore>(std::move(velocity), scheme, "MassFlux");
    star = detail::default_star(core->s1(), std::move(star), core->t1(), "MassFlux");
    const auto terms = detail::kinetic_terms(scheme, core->s1(), star, "MassFlux");
    return std::shared_ptr<const MassFlux>(new MassFlux(std::move(core), std::move(star), scheme.scheme, terms));
}

const SpacePtr& MassFlux::left() const noexcept { return left_; }
const SpacePtr& MassFlux::right() const noexcept { return right_; }
const SpacePtr& MassFlux::range() const noexcept { return range_; }
PhiScheme MassFlux::scheme() const noexcept { return scheme_; }

void MassFlux::edge_depth(const Form& h, Form& he) const
{
    detail::require_form(h, left(), name(), "mass");
    detail::require_form(he, range(), name(), "edge depth");
    depth_->apply(h, he);
}

void MassFlux::apply(const Form& a, const Form& b, Form& c) const
{
    detail::require_form(a, left(), name(), "first argument");
    detail::require_form(b, right(), name(), "second argument");
    detail::require_form(c, range(), name(), "output");
    graph_->apply({&a, &b}, c);
}

OpPtr MassFlux::fix_left(const Form& a) const
{
    detail::require_form(a, left(), name(), "fixed argument");
    return detail::graph_argument(graph_, 1, {&a, nullptr}, false, "mass-flux(fixed, .)");
}

OpPtr MassFlux::fix_right(const Form& b) const
{
    detail::require_form(b, right(), name(), "fixed argument");
    return detail::graph_argument(graph_, 0, {nullptr, &b}, false, "mass-flux(., fixed)");
}

bool MassFlux::lower(ir::NodeBuilder& b) const { return b.inputs() == 2 && ir::lower_subgraph(b, *graph_); }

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

bool TriskR::lower(ir::NodeBuilder& b) const
{
    return detail::matrix_stencil(*this, stencil_, "R weights")->lower(b);
}

bool TriskW::lower(ir::NodeBuilder& b) const
{
    if (!stencil_ && slots_) {
        // The slot columns read the natural data of the fluxes.
        const auto lift = detail::trisk_slot_lift(
            *domain_, *range_,
            detail::trisk_w_slot_entries(*domain_, *range_, weights_ == TriskWeights::Metric, open_));
        ISLocalToGlobalMapping map = nullptr;
        DECLIB_PETSC(DMGetLocalToGlobalMapping(range_->dm(), &map));
        std::vector<ir::MatrixStencil::OutsideEntry> outside(lift.w.size());
        for (std::size_t k = 0; k < outside.size(); ++k) {
            const PetscInt l = lift.row[k];
            DECLIB_PETSC(ISLocalToGlobalMappingApply(map, 1, &l, &outside[k].row));
            outside[k].column = lift.col[k];
            outside[k].weight = lift.w[k];
        }
        detail::matrix_stencil(*this, stencil_, "W weights", outside);
    }
    return detail::matrix_stencil(*this, stencil_, "W weights")->lower(b);
}

bool TriskHalfCellFlux::lower(ir::NodeBuilder& b) const
{
    return ir::MatrixStencil::lower(stencil_, b);
}

bool TriskPhi::lower(ir::NodeBuilder& b) const
{
    if (b.inputs() != 2) return false;
    const auto* P = core_->phi_stencil();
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

} // namespace declib
