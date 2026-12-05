#include "declib/operators/derived.hpp"

#include <algorithm>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/essential.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/pairing.hpp"
#include "declib/operators/velocity_gradient.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "stag/interior.hpp"
#include "stag/stencil.hpp"

namespace declib {

namespace {

// d on scalar and trivial bundles, d^nabla on the others.
OpPtr derivative(const SpacePtr& space)
{
    if (space->type().bundle.is_trivial()) return ExteriorDerivative::create(space);
    return CovariantExteriorDerivative::create(space);
}

// The fiber term of L_X on forms valued in the tangent or cotangent bundle,
// in the global Cartesian frame: y_sigma = -G_sigma x_sigma for vectors and
// y_sigma = G_sigma^T x_sigma for covectors, with G_sigma = grad X at the
// center of sigma (G^a_b = d_b X^a). Holds X by reference and reassembles
// when X changes.
class FiberTerm final : public LinearOperator {
public:
    FiberTerm(const Form& X, SpacePtr space)
        : X_(&X), space_(std::move(space)), grad_(VelocityGradient::create(X.space_ptr(), space_)), G_(grad_->range())
    {
        cotangent_ = space_->type().bundle.kind() == BundleKind::Cotangent;
    }
    const SpacePtr& domain() const noexcept override { return space_; }
    const SpacePtr& range() const noexcept override { return space_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMult(cached_matrix(), x.global_vec(), y.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMultTranspose(cached_matrix(), y.global_vec(), x.global_vec()));
    }
    Mat assemble(MatType type) const override
    {
        namespace sd = stag::detail;
        grad_->apply(*X_, G_);
        const int n = space_->manifold().dimension();
        DM vdm = space_->dm(), gdm = G_.space().dm();
        const auto vl = sd::local_layout(vdm), gl = sd::local_layout(gdm);
        const auto vs = sd::slots_of(vdm, n), gs = sd::slots_of(gdm, n);
        const int k = space_->type().degree;
        const int storage = space_->cells().complex == Complex::Primal ? k : n - k;
        const PetscScalar* g = nullptr;
        Vec gloc = G_.local_vec();
        DECLIB_PETSC(VecGetArrayRead(gloc, &g));
        std::vector<PetscInt> ri, ci;
        std::vector<PetscScalar> v;
        for (unsigned T = 0; T < (1u << n); ++T) {
            if (std::popcount(T) != storage) continue;
            const int s = sd::stratum_index(T, n);
            const auto box = sd::owned_cells(vdm, T);
            for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
                for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                    for (int ii = box.lo[0]; ii < box.hi[0]; ++ii)
                        for (int a = 0; a < n; ++a)
                            for (int b = 0; b < n; ++b) {
                                // Vectors: -d_b X^a; covectors: d_a X^b.
                                const int comp = cotangent_ ? b * n + a : a * n + b;
                                const Scalar Gab = g[gl.index(ii, jj, kk, gs.s[s][comp])];
                                ri.push_back(vl.index(ii, jj, kk, vs.s[s][a]));
                                ci.push_back(vl.index(ii, jj, kk, vs.s[s][b]));
                                v.push_back(cotangent_ ? Gab : -Gab);
                            }
        }
        DECLIB_PETSC(VecRestoreArrayRead(gloc, &g));
        return detail::assemble_coo_local(vdm, vdm, ri, ci, v, type);
    }
    std::string name() const override { return cotangent_ ? "-(grad X)^T" : "grad X"; }

protected:
    PetscObjectState cache_key() const override { return X_->state(); }

private:
    const Form* X_;
    SpacePtr space_;
    std::shared_ptr<const VelocityGradient> grad_;
    mutable Form G_;
    bool cotangent_ = false;
};

// The fiber term for @p space, or null when L_X acts componentwise.
// @throws TypeError for bundles without a natural Lie derivative.
OpPtr fiber_term(const Form& X, const SpacePtr& space, const char* who)
{
    switch (space->type().bundle.kind()) {
    case BundleKind::Scalar:
    case BundleKind::Trivial: return nullptr;
    case BundleKind::Tangent:
    case BundleKind::Cotangent: return std::make_shared<const FiberTerm>(X, space);
    case BundleKind::Custom: break;
    }
    throw TypeError(std::string(who) + ": the Lie derivative of forms valued in a custom bundle is not defined; "
                                       "only scalar, trivial, tangent and cotangent bundles have one");
}

} // namespace

OpPtr codifferential(SpacePtr space, const MaterialSet& materials, HodgeScheme scheme)
{
    if (!space) throw Error("codifferential: null space");
    const int n = space->manifold().dimension();
    const int k = space->type().degree;
    if (k < 1) throw TypeError("codifferential: needs a k-form with k >= 1");
    // delta_w = (-1)^(n(k+1)+1) star_{1/w_{k-1}} d star_{w_k}
    const MaterialPtr lower = materials[k - 1];
    const OpPtr s1 = HodgeStar::create(space, scheme, materials[k]);
    const OpPtr d = derivative(s1->range());
    const OpPtr s2 = HodgeStar::create(d->range(), scheme, lower ? lower->reciprocal() : nullptr);
    const Scalar sign = ((n * (k + 1) + 1) % 2 == 0) ? Scalar(1) : Scalar(-1);
    return sign * (s2 * (d * s1));
}

OpPtr codifferential(SpacePtr space, HodgeScheme scheme) { return codifferential(std::move(space), MaterialSet{}, scheme); }

OpPtr hodge_laplacian(SpacePtr space, const MaterialSet& materials, HodgeScheme scheme)
{
    if (!space) throw Error("hodge_laplacian: null space");
    const int n = space->manifold().dimension();
    const int k = space->type().degree;
    OpPtr dd, dd2;
    if (k < n) {
        const OpPtr d = derivative(space);
        dd = codifferential(d->range(), materials, scheme) * d;
    }
    if (k > 0) {
        OpPtr delta = codifferential(space, materials, scheme);
        // Relative complex: delta u is a (k-1)-form that vanishes on the
        // essential faces, so its boundary dofs there are zeroed. Otherwise
        // the zero dual boundary data would impose tr *u = 0 through delta u.
        const auto conditions = space->essential_conditions();
        if (!conditions.empty()) {
            std::vector<BoundaryRegion> regions;
            for (const auto& c : conditions) regions.push_back(c.region);
            delta = boundary_projection(delta->range(), regions) * delta;
        }
        dd2 = derivative(delta->range()) * delta;
    }
    if (dd && dd2) return dd2 + dd;
    return dd ? dd : dd2;
}

OpPtr hodge_laplacian(SpacePtr space, HodgeScheme scheme)
{
    return hodge_laplacian(std::move(space), MaterialSet{}, scheme);
}

OpPtr mass(SpacePtr space, HodgeScheme scheme) { return HodgeStar::create(std::move(space), scheme); }

OpPtr mass(SpacePtr space, const MaterialSet& materials, HodgeScheme scheme)
{
    if (!space) throw Error("mass: null space");
    const int k = space->type().degree;
    return HodgeStar::create(std::move(space), scheme, materials[k]);
}

OpPtr lie_derivative(const Form& X, SpacePtr space, std::shared_ptr<const InteriorScheme> scheme)
{
    if (!space || !scheme) throw Error("lie_derivative: null argument");
    if (!scheme->is_linear_in_form())
        throw TypeError("lie_derivative: with scheme " + scheme->name() +
                        " the Lie derivative is not linear in the form; use LieDerivative");
    const int n = space->manifold().dimension();
    const int k = space->type().degree;
    OpPtr di, id;
    if (k >= 1) {
        // d i_X
        const OpPtr ix = InteriorProduct::create(X.space_ptr(), space, scheme)->fix_left(X);
        di = derivative(ix->range()) * ix;
    }
    if (k < n) {
        // i_X d
        const OpPtr d = derivative(space);
        id = InteriorProduct::create(X.space_ptr(), d->range(), scheme)->fix_left(X) * d;
    }
    const OpPtr f = fiber_term(X, space, "lie_derivative");
    OpPtr L = di && id ? di + id : (di ? di : id);
    return f ? L + f : L;
}

// ----------------------------------------------------------------- LieDerivative

namespace {

// Exterior values of d alpha from those of alpha: d of the de Rham
// projection is the projection of d omega, cell by cell, wherever the
// faces of a cell are in the ghost layers.
void derive_exterior(const Form& alpha, Form& da)
{
    if (!alpha.has_exterior_values()) {
        da.clear_exterior_values();
        return;
    }
    const FormSpace& s = alpha.space();
    const FormType& t = s.type();
    const auto S = detail::exterior_derivative_stencil(s.manifold().dimension(), s.cells().complex, t.degree,
                                                       t.bundle.rank());
    S.apply_ghosted(s.dm(), alpha.exterior_vec(), da.space().dm(), da.exterior_vec_mut());
}

// True if L_X of alpha needs the boundary fluxes of a dual-hosted form: alpha
// is hosted on the dual complex, has inflow data and the grid has a
// non-periodic axis.
// True if @p space is hosted on the dual complex of a grid with a
// non-periodic axis: its boundary cells are cut by the boundary.
bool has_cut_cells(const FormSpace& space)
{
    if (space.cells().complex != Complex::Dual) return false;
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetBoundaryTypes(space.dm(), &bt[0], &bt[1], &bt[2]));
    for (int a = 0; a < space.manifold().dimension(); ++a)
        if (bt[a] != DM_BOUNDARY_PERIODIC) return true;
    return false;
}

bool needs_boundary_fluxes(const Form& alpha)
{
    return alpha.has_exterior_values() && has_cut_cells(alpha.space());
}

// Inflow data on alpha need one ghost layer more than the scheme reads for
// d alpha, and dual-hosted forms three: their boundary fluxes and traces
// extrapolate from three cells beyond the boundary.
void check_exterior(const Form& alpha, const InteriorScheme& scheme, bool needs_derivative, const std::string& who)
{
    if (!alpha.has_exterior_values()) return;
    const FormSpace& s = alpha.space();
    const int w = s.manifold().topology().stencil_width();
    int need = needs_derivative ? scheme.stencil_width() + 1 : 0;
    if (needs_boundary_fluxes(alpha)) need = std::max(need, 3);
    if (w < need)
        throw TypeError(who + ": exterior values need a stencil width of at least " + std::to_string(need) +
                        " (one more than scheme " + scheme.name() +
                        " reads, for the exterior values of d alpha, and 3 for dual-hosted forms); create the "
                        "topology with a wider stencil_width");
}


// The outflow part of the boundary fluxes of a dual-hosted form, t -> y with
// t = i_X alpha (see detail::InteriorKernel::add_boundary_fluxes). Holds X
// by reference and reassembles when it changes.
class BoundaryClosure final : public LinearOperator {
public:
    BoundaryClosure(std::shared_ptr<const detail::InteriorKernel> kernel, const Form& X, SpacePtr t, SpacePtr y,
                    bool trace)
        : kernel_(std::move(kernel)), X_(&X), t_(std::move(t)), y_(std::move(y)), trace_(trace)
    {
    }
    const SpacePtr& domain() const noexcept override { return t_; }
    const SpacePtr& range() const noexcept override { return y_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMult(cached_matrix(), x.global_vec(), y.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMultTranspose(cached_matrix(), y.global_vec(), x.global_vec()));
    }
    Mat assemble(MatType type) const override { return kernel_->assemble_boundary_closure(*X_, trace_, type); }
    std::string name() const override { return trace_ ? "boundary_trace" : "boundary_closure"; }

protected:
    PetscObjectState cache_key() const override { return X_->state(); }

private:
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    const Form* X_;
    SpacePtr t_, y_;
    bool trace_;
};

// d followed by derive_exterior: d alpha with the exterior values of d alpha
// derived from those of alpha. Linear, with d's transpose and matrix
// (exterior values are data, not part of the linear part). @p d may carry
// more linear terms with d's spaces (DualDerivative's Jacobian).
class DerivativeWithExterior final : public LinearOperator {
public:
    explicit DerivativeWithExterior(OpPtr d) : d_(std::move(d)) {}
    const SpacePtr& domain() const noexcept override { return d_->domain(); }
    const SpacePtr& range() const noexcept override { return d_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        d_->apply(x, y);
        derive_exterior(x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override { d_->apply_transpose(y, x); }
    Mat assemble(MatType type) const override { return d_->assemble(type); }
    Mat assemble_transpose(MatType type) const override { return d_->assemble_transpose(type); }
    std::string name() const override { return d_->name(); }

private:
    OpPtr d_;
};

// The nodes of L_X for a dual-hosted form on a grid with a non-periodic
// axis, one per term (DualFluxDivergence, DualInteriorDerivative). With
// inflow data on alpha they add the closure of its cut cells; without, they
// give the plain terms. Whether alpha has inflow data is only known when
// they are applied, so they are nonlinear nodes whose Jacobian is the
// linear part at alpha.

// alpha -> d i_X alpha, plus the boundary fluxes of the cut cells (see
// detail::InteriorKernel::add_boundary_fluxes): the d i_X term in one node,
// since the fluxes need both t = i_X alpha and the inflow data of alpha.
// Holds X by reference.
class DualFluxDivergence final : public NonlinearOperator {
public:
    DualFluxDivergence(const Form& X, SpacePtr space, std::shared_ptr<const InteriorProduct> ik, OpPtr d)
        : X_(&X), space_(std::move(space)), ik_(std::move(ik)), d_(std::move(d)), t_(ik_->range()->zeros()),
          closure_(std::make_shared<const BoundaryClosure>(ik_->kernel(), X, ik_->range(), d_->range(), false))
    {
    }
    const SpacePtr& domain() const noexcept override { return space_; }
    const SpacePtr& range() const noexcept override { return d_->range(); }
    void apply(const Form& alpha, Form& y) const override
    {
        ik_->apply(*X_, alpha, t_);
        d_->apply(t_, y);
        if (needs_boundary_fluxes(alpha)) ik_->kernel()->add_boundary_fluxes(*X_, alpha, t_, y);
    }
    // (d + closure) i_X^(alpha): the reconstruction frozen at alpha.
    OpPtr jacobian(const Form& alpha) const override
    {
        const OpPtr lin = ik_->linearization(*X_, alpha);
        return (needs_boundary_fluxes(alpha) ? d_ + closure_ : d_) * lin;
    }
    bool has_exact_jacobian() const noexcept override { return ik_->scheme().is_linear_in_form(); }
    std::string name() const override { return "d i_X (cut cells)"; }

private:
    const Form* X_;
    SpacePtr space_;
    std::shared_ptr<const InteriorProduct> ik_;
    OpPtr d_;
    mutable Form t_;
    OpPtr closure_;
};

// alpha -> d alpha with its exterior values (DerivativeWithExterior), plus
// the trace of alpha on the pieces of the cut cells in the boundary (see
// detail::InteriorKernel::add_boundary_traces, from the kernel of
// i_X on d alpha). Holds X by reference.
class DualDerivative final : public NonlinearOperator {
public:
    DualDerivative(const Form& X, std::shared_ptr<const detail::InteriorKernel> kernel, OpPtr d)
        : X_(&X), kernel_(std::move(kernel)), d_(std::move(d)),
          trace_(std::make_shared<const BoundaryClosure>(kernel_, X, d_->domain(), d_->range(), true))
    {
    }
    const SpacePtr& domain() const noexcept override { return d_->domain(); }
    const SpacePtr& range() const noexcept override { return d_->range(); }
    void apply(const Form& alpha, Form& y) const override
    {
        d_->apply(alpha, y);
        // y is the node's own form, reused: the traces subtract from its
        // exterior values, so they start from zero.
        if (alpha.has_exterior_values()) DECLIB_PETSC(VecSet(y.exterior_vec_mut(), 0));
        derive_exterior(alpha, y);
        if (needs_boundary_fluxes(alpha)) kernel_->add_boundary_traces(*X_, alpha, y);
    }
    // d (+ the outflow traces), as a DerivativeWithExterior: the tangents it
    // maps carry no stale exterior values into i_X.
    OpPtr jacobian(const Form& alpha) const override
    {
        return std::make_shared<const DerivativeWithExterior>(needs_boundary_fluxes(alpha) ? d_ + trace_ : d_);
    }
    std::string name() const override { return d_->name() + " (cut cells)"; }

private:
    const Form* X_;
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    OpPtr d_;
    OpPtr trace_;
};

// The Jacobian of DualInteriorDerivative at alpha: i_X frozen at
// d alpha (with its exterior values and traces, which set how the cut cells
// are read) after the Jacobian of DualDerivative. Holds X and alpha by
// reference and recomputes d alpha when either changes.
class DualInteriorJacobian final : public LinearOperator {
public:
    DualInteriorJacobian(const Form& X, const Form& alpha, NonlinearPtr dnode,
                         const std::shared_ptr<const InteriorProduct>& ik1)
        : X_(&X), alpha_(&alpha), dnode_(std::move(dnode)), da_(dnode_->range()->zeros())
    {
        op_ = ik1->linearization(X, da_) * dnode_->jacobian(alpha);
    }
    const SpacePtr& domain() const noexcept override { return op_->domain(); }
    const SpacePtr& range() const noexcept override { return op_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        refresh();
        op_->apply(x, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        refresh();
        op_->apply_transpose(y, x);
    }
    Mat assemble(MatType type) const override
    {
        refresh();
        return op_->assemble(type);
    }
    Mat assemble_transpose(MatType type) const override
    {
        refresh();
        return op_->assemble_transpose(type);
    }
    std::string name() const override { return "linearized i_X d (cut cells)"; }

private:
    void refresh() const
    {
        const PetscObjectState s = alpha_->state() + X_->state();
        if (s == seen_) return;
        dnode_->apply(*alpha_, da_);
        seen_ = s;
    }

    const Form* X_;
    const Form* alpha_;
    NonlinearPtr dnode_;
    mutable Form da_;
    mutable PetscObjectState seen_ = -1;
    OpPtr op_;
};

// alpha -> i_X d alpha, with d alpha from DualDerivative: the i_X d term in
// one node, since i_X reads the cut cells of d alpha by its exterior values
// (InteriorProduct::linearization() at d alpha, not fix_left()). Holds X by
// reference.
class DualInteriorDerivative final : public NonlinearOperator {
public:
    DualInteriorDerivative(const Form& X, std::shared_ptr<const InteriorProduct> ik1, NonlinearPtr dnode)
        : X_(&X), ik1_(std::move(ik1)), dnode_(std::move(dnode)), da_(dnode_->range()->zeros())
    {
    }
    const SpacePtr& domain() const noexcept override { return dnode_->domain(); }
    const SpacePtr& range() const noexcept override { return ik1_->range(); }
    void apply(const Form& alpha, Form& y) const override
    {
        dnode_->apply(alpha, da_);
        ik1_->apply(*X_, da_, y);
    }
    OpPtr jacobian(const Form& alpha) const override
    {
        return std::make_shared<const DualInteriorJacobian>(*X_, alpha, dnode_, ik1_);
    }
    bool has_exact_jacobian() const noexcept override { return ik1_->scheme().is_linear_in_form(); }
    std::string name() const override { return "i_X d (cut cells)"; }

private:
    const Form* X_;
    std::shared_ptr<const InteriorProduct> ik1_;
    NonlinearPtr dnode_;
    mutable Form da_;
};

// True if @p space lives on a grid with a non-periodic axis.
bool has_open_axis(const FormSpace& space)
{
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetBoundaryTypes(space.dm(), &bt[0], &bt[1], &bt[2]));
    for (int a = 0; a < space.manifold().dimension(); ++a)
        if (bt[a] != DM_BOUNDARY_PERIODIC) return true;
    return false;
}

// The signs of the topological pairing of @p space, as a form of it.
Form pairing_signs(const SpacePtr& space)
{
    Form f = space->zeros();
    Vec s = TopologicalPairing::signs(*space);
    const PetscErrorCode ierr = VecCopy(s, f.global_vec());
    VecDestroy(&s);
    if (ierr) detail::throw_petsc(ierr, "VecCopy", __FILE__, __LINE__);
    return f;
}

// What the adjoint fiber term and its Jacobian share. With V the space of m,
// W = V* that of u, T that of t = i_w m, D = d : T -> V and A_m the matrix
// of w -> i_w m with the reconstruction frozen (upwind side from u, WENO
// weights from m_ref),
//
//   <K_m w, u>_V = (S_V D A_m w) . u = w . A_m^T c,   c = D^T (S_V u),
//
// so K_m^dagger u = S_W A_m^T c and the fiber term is -S_W A_m^T c. The
// kernel's mixed operator gives m -> A_m^T c, bilinear in (m, c). Holds u
// by reference and recomputes c when it changes.
struct AdjointFiberData {
    AdjointFiberData(const Form& u, SpacePtr space, std::shared_ptr<const InteriorProduct> ik, OpPtr d)
        : u_(&u), space_(std::move(space)), ik_(std::move(ik)), d_(std::move(d)), sv_(pairing_signs(space_)),
          sw_(pairing_signs(u.space_ptr())), su_(space_->zeros()), c_(ik_->range()->zeros()),
          z_(u.space_ptr()->zeros())
    {
    }
    const detail::InteriorKernel& kernel() const { return *ik_->kernel(); }
    const Form& c() const
    {
        const PetscObjectState s = u_->state();
        if (s != seen_) {
            DECLIB_PETSC(VecPointwiseMult(su_.global_vec(), sv_.global_vec(), u_->global_vec()));
            d_->apply_transpose(su_, c_);
            seen_ = s;
        }
        return c_;
    }
    // y = -S_W z_, with y in V (V and W share the layout).
    void finish(Form& y) const
    {
        DECLIB_PETSC(VecPointwiseMult(y.global_vec(), sw_.global_vec(), z_.global_vec()));
        DECLIB_PETSC(VecScale(y.global_vec(), -1));
    }

    const Form* u_;
    SpacePtr space_;
    std::shared_ptr<const InteriorProduct> ik_;
    OpPtr d_;
    Form sv_, sw_;
    mutable Form su_, c_, z_;
    mutable PetscObjectState seen_ = -1;
};

// The Jacobian of AdjointFiber at m_ref: v -> -S_W A_v^T c with the
// reconstruction frozen at (u, m_ref). Holds m_ref by reference.
class AdjointFiberLinear final : public LinearOperator {
public:
    AdjointFiberLinear(std::shared_ptr<const AdjointFiberData> data, const Form& mref)
        : data_(std::move(data)), mref_(&mref)
    {
    }
    const SpacePtr& domain() const noexcept override { return data_->space_; }
    const SpacePtr& range() const noexcept override { return data_->space_; }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        data_->kernel().apply_mixed(*data_->u_, *mref_, x, data_->c(), data_->z_);
        data_->finish(y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        // (-S_W M)^T y = M^T (-S_W y): the kernel's transpose in the form,
        // with -S_W y as the velocity values and the upwind side from u.
        Form t = data_->u_->space_ptr()->zeros();
        DECLIB_PETSC(VecPointwiseMult(t.global_vec(), data_->sw_.global_vec(), y.global_vec()));
        DECLIB_PETSC(VecScale(t.global_vec(), -1));
        data_->kernel().apply_transpose_in_form(t, mref_, data_->c(), x, false, data_->u_);
    }
    Mat assemble(MatType type) const override
    {
        Mat A = data_->kernel().assemble_mixed(*data_->u_, *mref_, data_->c(), type);
        Vec s = nullptr;
        PetscErrorCode ierr = VecDuplicate(data_->sw_.global_vec(), &s);
        if (!ierr) ierr = VecAXPY(s, -1, data_->sw_.global_vec());
        if (!ierr) ierr = MatDiagonalScale(A, s, nullptr);
        VecDestroy(&s);
        if (ierr) {
            MatDestroy(&A);
            detail::throw_petsc(ierr, "MatDiagonalScale", __FILE__, __LINE__);
        }
        return A;
    }
    std::string name() const override { return "-K_m^dagger u (frozen)"; }

private:
    std::shared_ptr<const AdjointFiberData> data_;
    const Form* mref_;
};

// m -> -K_m^dagger u, the fiber term of L_u on covector-valued volume forms
// that makes L_u skew-adjoint (see LieDerivative).
class AdjointFiber final : public NonlinearOperator {
public:
    explicit AdjointFiber(std::shared_ptr<const AdjointFiberData> data) : data_(std::move(data)) {}
    const SpacePtr& domain() const noexcept override { return data_->space_; }
    const SpacePtr& range() const noexcept override { return data_->space_; }
    void apply(const Form& m, Form& y) const override
    {
        data_->kernel().apply_mixed(*data_->u_, m, m, data_->c(), data_->z_);
        data_->finish(y);
    }
    OpPtr jacobian(const Form& m) const override { return std::make_shared<const AdjointFiberLinear>(data_, m); }
    bool has_exact_jacobian() const noexcept override { return data_->ik_->scheme().is_linear_in_form(); }
    std::string name() const override { return "-K_m^dagger u"; }

private:
    std::shared_ptr<const AdjointFiberData> data_;
};

} // namespace

// ------------------------------------------------------- DensityWeightedVelocity

DensityWeightedVelocity::DensityWeightedVelocity(SpacePtr flux_space, SpacePtr density_space)
    : flux_(std::move(flux_space)), density_(std::move(density_space)),
      ip_(InteriorProduct::create(flux_, density_, ExtrusionScheme::centered())),
      E_(flux_->from_vector_field(
          [](std::span<const Real>, std::span<Scalar> o) { std::fill(o.begin(), o.end(), Scalar(1)); },
          FieldKind::NMinusOneForm)),
      one_(density_->from_function([](std::span<const Real>, std::span<Scalar> o) { o[0] = 1; })),
      num_(ip_->range()->zeros()), den_(ip_->range()->zeros())
{
    ip_->apply(E_, one_, den_);
}

std::shared_ptr<const DensityWeightedVelocity> DensityWeightedVelocity::create(SpacePtr flux_space,
                                                                               SpacePtr density_space)
{
    if (!flux_space || !density_space) throw Error("DensityWeightedVelocity: null space");
    const int n = flux_space->manifold().dimension();
    const FormType& ft = flux_space->type();
    const FormType& rt = density_space->type();
    if (ft.degree != n - 1 || ft.orientation != Orientation::Twisted || ft.bundle.kind() != BundleKind::Scalar)
        throw TypeError("DensityWeightedVelocity: the flux must be a twisted scalar (n-1)-form, not " +
                        to_string(ft));
    if (rt.degree != n || rt.orientation != Orientation::Twisted || rt.bundle.kind() != BundleKind::Scalar)
        throw TypeError("DensityWeightedVelocity: the density must be a twisted scalar n-form, not " +
                        to_string(rt));
    if (&flux_space->manifold() != &density_space->manifold())
        throw TypeError("DensityWeightedVelocity: the flux and the density live on different manifolds");
    return std::shared_ptr<const DensityWeightedVelocity>(
        new DensityWeightedVelocity(std::move(flux_space), std::move(density_space)));
}

const SpacePtr& DensityWeightedVelocity::flux_space() const noexcept { return flux_; }

const SpacePtr& DensityWeightedVelocity::density_space() const noexcept { return density_; }

void DensityWeightedVelocity::apply(const Form& F, const Form& rho, Form& X) const
{
    if (!F.space().same_type_as(*flux_) || !X.space().same_type_as(*flux_) || !rho.space().same_type_as(*density_))
        throw TypeError("DensityWeightedVelocity: the forms do not match the spaces");
    // rho_bar on each face is (i_E rho) / (i_E 1): both carry the same
    // measure and orientation sign, which cancel. The centered reconstruction
    // does not depend on the direction of E. A boundary face reads exterior
    // values in both or in neither: without, both see zero outside, and the
    // ratio is the inner density.
    if (rho.has_exterior_values() != one_.has_exterior_values()) {
        if (rho.has_exterior_values())
            one_.set_exterior_values([](std::span<const Real>, std::span<Scalar> o) { o[0] = 1; });
        else
            one_.clear_exterior_values();
        ip_->apply(E_, one_, den_);
    }
    ip_->apply(E_, rho, num_);
    DECLIB_PETSC(VecPointwiseMult(X.global_vec(), F.global_vec(), den_.global_vec()));
    DECLIB_PETSC(VecPointwiseDivide(X.global_vec(), X.global_vec(), num_.global_vec()));
    exterior(F, rho, X);
}

// Exterior values of X from those of F, divided by face densities beyond the
// boundary. Each cell beside a face counts by its part outside the domain
// where it has one (the outer part of a cut cell, or a cell beyond the
// boundary) and by its inner part otherwise, with density rho_c = R_c / M_c
// (R from rho, M from the density 1). rho_bar is their linear interpolation
// to the face, (M_R rho_L + M_L rho_R) / (M_L + M_R), which weights the
// nearer centre more when a part is a half cell; a face with one such cell
// takes its density, and one with none gets X = 0.
void DensityWeightedVelocity::exterior(const Form& F, const Form& rho, Form& X) const
{
    namespace sd = stag::detail;
    if (!F.has_exterior_values()) {
        X.clear_exterior_values();
        return;
    }
    const int n = flux_->manifold().dimension();
    DM fdm = flux_->dm(), rdm = density_->dm();
    const auto fl = sd::local_layout(fdm), rl = sd::local_layout(rdm);
    const auto fs = sd::slots_of(fdm, n), rs = sd::slots_of(rdm, n);
    // The two cells beside each face: the terms of d from fluxes to
    // densities, read backwards.
    struct Side {
        int src;
        int off[3];
    };
    struct FaceRow {
        int dst;
        std::vector<Side> sides;
    };
    std::vector<FaceRow> rows;
    const auto d = detail::exterior_derivative_stencil(n, flux_->cells().complex, n - 1, 1);
    for (const auto& row : d.rows)
        for (const auto& t : row.terms) {
            auto it = std::find_if(rows.begin(), rows.end(), [&](const FaceRow& r) { return r.dst == t.src; });
            if (it == rows.end()) {
                rows.push_back(FaceRow{t.src, {}});
                it = rows.end() - 1;
            }
            it->sides.push_back(Side{row.dst, {-t.off[0], -t.off[1], -t.off[2]}});
        }
    Vec rloc = rho.local_vec(), oloc = one_.local_vec(), xe = X.exterior_vec_mut();
    Vec rext = rho.exterior_vec(), oext = one_.exterior_vec(), fext = F.exterior_vec();
    const PetscScalar *r = nullptr, *o = nullptr, *re = nullptr, *oe = nullptr, *f = nullptr;
    PetscScalar* x = nullptr;
    DECLIB_PETSC(VecGetArrayRead(rloc, &r));
    DECLIB_PETSC(VecGetArrayRead(oloc, &o));
    if (rext) DECLIB_PETSC(VecGetArrayRead(rext, &re));
    if (oext) DECLIB_PETSC(VecGetArrayRead(oext, &oe));
    DECLIB_PETSC(VecGetArrayRead(fext, &f));
    DECLIB_PETSC(VecGetArray(xe, &x));
    auto inside = [&](const int* q) {
        for (int ax = 0; ax < 3; ++ax)
            if (q[ax] < rl.g0[ax] || q[ax] >= rl.g0[ax] + rl.gn[ax]) return false;
        return true;
    };
    for (const auto& row : rows) {
        const int fslot = fs.s[row.dst][0];
        if (fslot < 0) continue;
        for (int k = fl.g0[2]; k < fl.g0[2] + fl.gn[2]; ++k)
            for (int j = fl.g0[1]; j < fl.g0[1] + fl.gn[1]; ++j)
                for (int i = fl.g0[0]; i < fl.g0[0] + fl.gn[0]; ++i) {
                    Scalar M[2] = {0, 0}, D[2] = {0, 0};
                    int found = 0;
                    for (std::size_t sd_ = 0; sd_ < row.sides.size() && sd_ < 2; ++sd_) {
                        const Side& sdd = row.sides[sd_];
                        const int q[3] = {i + sdd.off[0], j + sdd.off[1], k + sdd.off[2]};
                        if (!inside(q) || rs.s[sdd.src][0] < 0) continue;
                        const int idx = rl.index(q[0], q[1], q[2], rs.s[sdd.src][0]);
                        const bool outer = oe && oe[idx] != Scalar(0);
                        const Scalar m = outer ? oe[idx] : o[idx];
                        const Scalar rr = outer ? (re ? re[idx] : Scalar(0)) : r[idx];
                        if (m == Scalar(0)) continue;
                        M[found] = std::abs(m);
                        D[found] = rr / m;
                        ++found;
                    }
                    Scalar rb = 0;
                    if (found == 1) rb = D[0];
                    if (found == 2) rb = (M[1] * D[0] + M[0] * D[1]) / (M[0] + M[1]);
                    const int fi = fl.index(i, j, k, fslot);
                    x[fi] = rb != Scalar(0) ? f[fi] / rb : Scalar(0);
                }
    }
    DECLIB_PETSC(VecRestoreArray(xe, &x));
    DECLIB_PETSC(VecRestoreArrayRead(fext, &f));
    if (oext) DECLIB_PETSC(VecRestoreArrayRead(oext, &oe));
    if (rext) DECLIB_PETSC(VecRestoreArrayRead(rext, &re));
    DECLIB_PETSC(VecRestoreArrayRead(oloc, &o));
    DECLIB_PETSC(VecRestoreArrayRead(rloc, &r));
}

Form DensityWeightedVelocity::operator()(const Form& F, const Form& rho) const
{
    Form X = flux_->zeros();
    apply(F, rho, X);
    return X;
}

// ----------------------------------------------------------------- LieDerivative

LieDerivative::LieDerivative(const Form& X, SpacePtr space, std::shared_ptr<const InteriorScheme> scheme,
                             LieOptions options)
    : X_(&X), options_(options), space_(std::move(space)), scheme_(std::move(scheme))
{
    const int n = space_->manifold().dimension();
    const int k = space_->type().degree;
    // With a density the operator transports by the velocity F / rho_bar,
    // a form of its own that check() refreshes.
    if (options_.density) {
        weight_ = DensityWeightedVelocity::create(X.space_ptr(), options_.density->space_ptr());
        velocity_ = std::make_shared<Form>(X.space_ptr()->zeros());
        refresh_velocity();
    }
    const Form& U = velocity();
    // L_X alpha = d i_X alpha + i_X d alpha (+ fiber term), as a composed
    // operator in alpha with X as a parameter.
    const Expr alpha = Expr::argument(space_, "alpha");
    const Expr x = Expr::parameter(U, "X");
    // Dual-hosted forms on a grid with a non-periodic axis close their cut
    // cells with nodes of their own (DualFluxDivergence, DualDerivative).
    const bool cut = has_cut_cells(*space_);
    Expr L;
    std::shared_ptr<const AdjointFiberData> adjoint;
    if (k >= 1) {
        const auto ik = InteriorProduct::create(U.space_ptr(), space_, scheme_);
        const OpPtr d = derivative(ik->range());
        if (cut)
            L = (*std::make_shared<const DualFluxDivergence>(U, space_, ik, d))(alpha);
        else
            L = (*d)((*ik)(x, alpha));
        if (options_.fiber == LieFiber::Adjoint) adjoint = std::make_shared<const AdjointFiberData>(U, space_, ik, d);
    }
    if (k < n) {
        const OpPtr d = derivative(space_);
        const auto ik1 = InteriorProduct::create(U.space_ptr(), d->range(), scheme_);
        Expr t;
        if (cut)
            t = (*std::make_shared<const DualInteriorDerivative>(
                U, ik1, std::make_shared<const DualDerivative>(U, ik1->kernel(), d)))(alpha);
        else
            t = (*ik1)(x, (*std::make_shared<const DerivativeWithExterior>(d))(alpha));
        L = L ? L + t : t;
        needs_derivative_ = true;
    }
    if (adjoint)
        L = L + (*std::make_shared<const AdjointFiber>(adjoint))(alpha);
    else if (const OpPtr fiber = fiber_term(U, space_, "LieDerivative"))
        L = L + (*fiber)(alpha);
    G_ = ComposedOperator::create(L, {alpha}, name());
}

std::shared_ptr<const LieDerivative> LieDerivative::create(const Form& X, SpacePtr space,
                                                           std::shared_ptr<const InteriorScheme> scheme,
                                                           LieOptions options)
{
    if (!space || !scheme) throw Error("LieDerivative: null argument");
    const int n = space->manifold().dimension();
    if (options.fiber == LieFiber::Adjoint) {
        const FormType& t = space->type();
        if (t.bundle.kind() != BundleKind::Cotangent || t.degree != n || t.orientation != Orientation::Twisted ||
            t.bundle.fiber_orientation() != Orientation::Straight)
            throw TypeError("LieDerivative: the adjoint fiber term needs covector-valued twisted n-forms with "
                            "straight fibers (whose dual space holds the velocity as a straight vector-valued "
                            "0-form), not " +
                            to_string(t));
        if (!X.space().same_type_as(*space->dual_space()))
            throw TypeError("LieDerivative: the adjoint fiber term needs the velocity in the dual space " +
                            to_string(space->dual_space()->type()) + " of the form, not " +
                            to_string(X.space().type()));
        if (has_open_axis(*space)) throw TypeError("LieDerivative: the adjoint fiber term needs a periodic grid");
        if (options.density)
            throw TypeError("LieDerivative: the adjoint fiber term takes a velocity, not a mass flux with a density");
    }
    return std::shared_ptr<const LieDerivative>(new LieDerivative(X, std::move(space), std::move(scheme), options));
}

const LieOptions& LieDerivative::options() const noexcept { return options_; }

const Form& LieDerivative::velocity() const noexcept { return velocity_ ? *velocity_ : *X_; }

void LieDerivative::refresh_velocity() const
{
    if (!weight_) return;
    const PetscObjectState s = X_->state() + options_.density->state();
    if (s == velocity_seen_) return;
    weight_->apply(*X_, *options_.density, *velocity_);
    velocity_seen_ = s;
}

const InteriorScheme& LieDerivative::scheme() const noexcept { return *scheme_; }

const Form& LieDerivative::vector_field() const noexcept { return *X_; }

const SpacePtr& LieDerivative::domain() const noexcept { return space_; }

const SpacePtr& LieDerivative::range() const noexcept { return space_; }

void LieDerivative::check(const Form& alpha) const
{
    refresh_velocity();
    if (!alpha.space().same_type_as(*space_))
        throw TypeError(name() + ": the form does not match the space " + to_string(space_->type()));
    check_exterior(alpha, *scheme_, needs_derivative_, name());
}

void LieDerivative::apply(const Form& alpha, Form& y) const
{
    check(alpha);
    if (!y.space().same_type_as(*space_))
        throw TypeError(name() + ": forms do not match the space " + to_string(space_->type()));
    G_->apply(alpha, y);
}

bool LieDerivative::has_exact_jacobian() const noexcept { return scheme_->is_linear_in_form(); }

Linearization LieDerivative::kind() const noexcept
{
    return has_exact_jacobian() ? Linearization::Exact : Linearization::Approximate;
}

OpPtr LieDerivative::jacobian(const Form& alpha) const
{
    check(alpha);
    return G_->jacobian(alpha, kind());
}

void LieDerivative::apply_jacobian(const Form& alpha, const Form& v, Form& y) const
{
    check(alpha);
    G_->apply_jacobian(alpha, v, y, kind());
}

void LieDerivative::apply_jacobian_transpose(const Form& alpha, const Form& w, Form& z) const
{
    check(alpha);
    G_->apply_jacobian_transpose(alpha, w, z, kind());
}

const ComposedOperator& LieDerivative::composed() const noexcept { return *G_; }

std::string LieDerivative::name() const
{
    std::string s = "L_X(" + scheme_->name();
    if (options_.fiber == LieFiber::Adjoint) s += ", adjoint fiber";
    if (options_.density) s += ", F/rho";
    return s + ")";
}

} // namespace declib
