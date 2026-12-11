#include "declib/operators/interior_product.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "detail/petsc.hpp"
#include "stag/interior.hpp"
#include "detail/spaces.hpp"

namespace declib {

namespace {

int recon_kind(const InteriorScheme& s)
{
    const auto* e = dynamic_cast<const ExtrusionScheme*>(&s);
    if (!e) throw TypeError("interior product: unknown scheme " + s.name());
    // On block stencils the WENO and TENO families run the block levels of
    // their order (the weight rule picks Z or TENO, weight_params()).
    if (e->options().stencil != ExtrusionStencil::Pencil &&
        (e->options().reconstruction == Reconstruction::WENO || e->options().reconstruction == Reconstruction::TENO))
        return e->options().recon.order == 3 ? detail::ReconWeno3 : detail::ReconWeno5;
    switch (e->options().reconstruction) {
    case Reconstruction::Centered: return detail::ReconCentered;
    case Reconstruction::Upwind: return detail::ReconUpwind;
    case Reconstruction::WENO3: return detail::ReconWeno3;
    case Reconstruction::WENO5: return detail::ReconWeno5;
    case Reconstruction::WENO: return detail::ReconWeno;
    case Reconstruction::TENO: return detail::ReconTeno;
    case Reconstruction::AdaptiveOrder: return detail::ReconAdaptive;
    case Reconstruction::Limited: return detail::ReconLimited;
    case Reconstruction::MP5: return detail::ReconMP5;
    case Reconstruction::PPM: return detail::ReconPPM;
    }
    return detail::ReconCentered;
}

// True for the families that read ReconstructionOptions.
bool is_family(Reconstruction r)
{
    return r == Reconstruction::WENO || r == Reconstruction::TENO || r == Reconstruction::AdaptiveOrder;
}

// True for the limited reconstructions (TVD, MP5, PPM).
bool is_limited(Reconstruction r)
{
    return r == Reconstruction::Limited || r == Reconstruction::MP5 || r == Reconstruction::PPM;
}

int slope_limiter(SlopeLimiter l)
{
    switch (l) {
    case SlopeLimiter::Minmod: return detail::SlopeMinmod;
    case SlopeLimiter::VanLeer: return detail::SlopeVanLeer;
    case SlopeLimiter::MonotonizedCentral: return detail::SlopeMC;
    case SlopeLimiter::Koren: return detail::SlopeKoren;
    case SlopeLimiter::Superbee: return detail::SlopeSuperbee;
    }
    return detail::SlopeMC;
}

// The published C_T of TENO by order (order 7: that of order 6).
Real teno_default_cutoff(int order) { return order == 5 ? 1e-5 : order <= 7 ? 1e-7 : 1e-8; }

// The published linear weights gamma_Hi and gamma_Lo of the adaptive-order schemes.
Real ao_default_high(AdaptiveOrderScheme a)
{
    return a == AdaptiveOrderScheme::WenoAO ? 0.85 : a == AdaptiveOrderScheme::CentralWenoZ ? 0.75 : 0.98;
}
Real ao_default_low(AdaptiveOrderScheme a) { return a == AdaptiveOrderScheme::WenoAO ? 0.85 : 0.5; }

detail::WeightParams weight_params(Reconstruction kind, const ReconstructionOptions& r,
                                   IndicatorSpace indicators = IndicatorSpace::Auto,
                                   ExtrusionStencil stencil = ExtrusionStencil::Pencil)
{
    detail::WeightParams w;
    switch (indicators) {
    case IndicatorSpace::Auto: w.indicators = detail::IndicatorAuto; break;
    case IndicatorSpace::Reference: w.indicators = detail::IndicatorReference; break;
    case IndicatorSpace::Physical: w.indicators = detail::IndicatorPhysical; break;
    }
    switch (r.weights) {
    case WenoWeights::JiangShu: w.rule = detail::WeightsJiangShu; break;
    case WenoWeights::Mapped: w.rule = detail::WeightsMapped; break;
    case WenoWeights::Z: w.rule = detail::WeightsZ; break;
    case WenoWeights::ZPlus: w.rule = detail::WeightsZPlus; break;
    case WenoWeights::CentralUpwind: w.rule = detail::WeightsJiangShu; break;
    }
    w.z_power = r.z_power;
    w.zplus_lambda = r.zplus_lambda;
    w.eps_fixed = r.epsilon_scale == EpsilonScale::Fixed ? 1 : 0;
    if (kind == Reconstruction::WENO && r.weights == WenoWeights::CentralUpwind) {
        w.cset = detail::CandCU6;
        w.gam_c = r.gamma_constant > 0 ? r.gamma_constant : Real(20);
        w.gam_q = r.gamma_power > 0 ? r.gamma_power : Real(1);
    }
    if (kind == Reconstruction::TENO) {
        w.cset = r.order == 5   ? detail::CandTeno5
                 : r.order == 6 ? detail::CandTeno6
                 : r.order == 7 ? detail::CandTeno7
                                : detail::CandTeno8;
        w.gam_c = r.gamma_constant > 0 ? r.gamma_constant : Real(1);
        w.gam_q = r.gamma_power > 0 ? r.gamma_power : Real(6);
        w.teno_ct = r.teno_cutoff > 0 ? r.teno_cutoff : teno_default_cutoff(r.order);
        w.teno_smooth = r.teno_cutoff_kind == TenoCutoff::Smooth ? 1 : 0;
        w.teno_s = r.teno_steepness;
        w.teno_adaptive = r.adaptive_cutoff ? 1 : 0;
    }
    if (kind == Reconstruction::AdaptiveOrder) {
        switch (r.adaptive) {
        case AdaptiveOrderScheme::WenoAO: w.ao = detail::AoWenoAO; break;
        case AdaptiveOrderScheme::CentralWenoZ: w.ao = detail::AoCWenoZ; break;
        case AdaptiveOrderScheme::WenoZQ: w.ao = detail::AoWenoZQ; break;
        case AdaptiveOrderScheme::MultiResolution: w.ao = detail::AoMultiResolution; break;
        }
        w.ao_hi = r.linear_weight_high > 0 ? r.linear_weight_high : ao_default_high(r.adaptive);
        w.ao_lo = r.linear_weight_low > 0 ? r.linear_weight_low : ao_default_low(r.adaptive);
    }
    if (stencil != ExtrusionStencil::Pencil && kind == Reconstruction::TENO) {
        // The TENO cutoff over the block candidates: no candidate-set tables.
        w.cset = detail::CandNone;
        w.rule = detail::WeightsTeno;
    }
    w.limiter = slope_limiter(r.limiter);
    w.block_limiter = r.block_limiter == BlockLimiter::Venkatakrishnan    ? detail::BlockLimVenkatakrishnan
                      : r.block_limiter == BlockLimiter::MultiDimensional ? detail::BlockLimMlp
                                                                          : detail::BlockLimBarthJespersen;
    w.mp = is_family(kind) && r.monotonicity_preserving ? 1 : 0;
    w.mp_alpha = r.mp_alpha;
    w.bvd = r.bvd ? 1 : 0;
    w.thinc_beta = r.thinc_beta;
    return w;
}

// A number in a scheme name: %g, with "." kept.
std::string name_number(Real x)
{
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g", double(x));
    return buf;
}

// w = alpha - alpha_ref (the deviation from a reference state): owned
// values, exterior values (those of alpha minus those of the reference) and
// the natural boundary data of alpha.
void deviation_into(const Form& alpha, const Form& ref, Form& w)
{
    if (ref.has_boundary_values())
        throw Error("InteriorProduct: a reference state with natural boundary data is not supported");
    DECLIB_PETSC(VecWAXPY(w.global_vec(), -1, ref.global_vec(), alpha.global_vec()));
    if (alpha.has_exterior_values() || ref.has_exterior_values()) {
        Vec e = w.exterior_vec_mut();
        if (alpha.has_exterior_values())
            DECLIB_PETSC(VecCopy(alpha.exterior_vec(), e));
        else
            DECLIB_PETSC(VecSet(e, 0));
        if (ref.has_exterior_values()) DECLIB_PETSC(VecAXPY(e, -1, ref.exterior_vec()));
    } else {
        w.clear_exterior_values();
    }
    w.copy_boundary_values_from(alpha);
}

// The deviation of a form held by reference from a reference state, as a
// form of its own (stable address), recomputed when either changes.
class Deviation {
public:
    Deviation(const Form& alpha, const Form& ref) : alpha_(&alpha), ref_(&ref), w_(alpha.space_ptr()->zeros()) {}
    // The deviation, brought up to date.
    const Form& get() const
    {
        const PetscObjectState s = alpha_->state() + ref_->state();
        if (s != seen_) {
            deviation_into(*alpha_, *ref_, w_);
            seen_ = s;
        }
        return w_;
    }
    // The form that holds it (not refreshed).
    const Form& form() const noexcept { return w_; }

private:
    const Form* alpha_;
    const Form* ref_;
    mutable Form w_;
    mutable PetscObjectState seen_ = -1;
};

// alpha -> i_X alpha with X fixed (bilinear schemes), or with the
// reconstruction frozen at (X, alpha_ref) (any scheme).
class InFormOp final : public LinearOperator {
public:
    // `layout`, if given, is the form the operator linearizes at: when it has
    // exterior values, cut dual cells are read as whole cells (as with the
    // data, which only shift the result). With `dev` (a reference state),
    // alpha_ref and layout are its deviation form, refreshed before use.
    // With `derivative`, the derivative in the form at alpha_ref instead of
    // the frozen reconstruction (InteriorProduct::derivative_in_form()).
    InFormOp(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const detail::InteriorKernel> kernel,
             const Form& X, const Form* alpha_ref, const Form* layout = nullptr,
             std::shared_ptr<const Deviation> dev = nullptr, bool derivative = false)
        : ip_(std::move(ip)), kernel_(std::move(kernel)), X_(&X), ref_(alpha_ref), layout_(layout),
          dev_(std::move(dev)), derivative_(derivative)
    {
    }
    const SpacePtr& domain() const noexcept override { return ip_->right(); }
    const SpacePtr& range() const noexcept override { return ip_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        sync();
        if (!ref_)
            kernel_->apply(*X_, x, y, true, false, exterior_layout());
        else
            kernel_->apply_frozen(*X_, ref_, x, y, exterior_layout(), derivative_);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        sync();
        kernel_->apply_transpose_in_form(*X_, ref_, y, x, exterior_layout(), nullptr, derivative_);
    }
    Mat assemble(MatType type) const override
    {
        sync();
        return kernel_->assemble_in_form(*X_, ref_, type, exterior_layout(), derivative_);
    }
    std::string name() const override
    {
        return derivative_ ? "derivative of i_X in the form" : ref_ ? "linearized i_X" : "i_X";
    }

protected:
    PetscObjectState cache_key() const override
    {
        sync();
        const Form* car = kernel_->carrier();
        return X_->state() + (ref_ ? ref_->state() : 0) + (layout_ ? layout_->state() : 0) + (car ? car->state() : 0);
    }

private:
    void sync() const
    {
        if (dev_) (void)dev_->get();
    }
    bool exterior_layout() const { return layout_ && layout_->has_exterior_values(); }

    std::shared_ptr<const InteriorProduct> ip_;
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    const Form* X_;
    const Form* ref_;
    const Form* layout_;
    std::shared_ptr<const Deviation> dev_;
    bool derivative_;
};

// X -> i_X alpha with alpha fixed (bilinear schemes).
class InVectorOp final : public LinearOperator {
public:
    InVectorOp(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const detail::InteriorKernel> kernel,
               const Form& alpha)
        : ip_(std::move(ip)), kernel_(std::move(kernel)), alpha_(&alpha)
    {
    }
    const SpacePtr& domain() const noexcept override { return ip_->left(); }
    const SpacePtr& range() const noexcept override { return ip_->range(); }
    void apply(const Form& x, Form& y) const override { kernel_->apply(x, *alpha_, y, false, true); }
    void apply_transpose(const Form& y, Form& x) const override
    {
        kernel_->apply_transpose_in_vector(*alpha_, y, x);
    }
    Mat assemble(MatType type) const override { return kernel_->assemble_in_vector(*alpha_, type); }
    std::string name() const override { return "i_(.) alpha"; }

protected:
    PetscObjectState cache_key() const override { return alpha_->state(); }

private:
    std::shared_ptr<const InteriorProduct> ip_;
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    const Form* alpha_;
};

// X -> i_X alpha with the upwind side and the WENO weights frozen at
// (Xdir, alpha), as an assembled matrix that follows Xdir and alpha.
class FrozenInVectorOp final : public LinearOperator {
public:
    // With `dev` (a reference state), alpha is its deviation form, refreshed before use.
    FrozenInVectorOp(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const detail::InteriorKernel> kernel,
                     const Form& Xdir, const Form& alpha, std::shared_ptr<const Deviation> dev = nullptr)
        : ip_(std::move(ip)), kernel_(std::move(kernel)), Xdir_(&Xdir), alpha_(&alpha), dev_(std::move(dev))
    {
    }
    ~FrozenInVectorOp() override { MatDestroy(&A_); }
    const SpacePtr& domain() const noexcept override { return ip_->left(); }
    const SpacePtr& range() const noexcept override { return ip_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMult(matrix(), x.global_vec(), y.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        DECLIB_PETSC(MatMultTranspose(matrix(), y.global_vec(), x.global_vec()));
    }
    // Assembled in the requested type rather than converted: some PETSc
    // versions cannot multiply a matrix converted to a Kokkos type.
    Mat assemble(MatType type) const override
    {
        if (dev_) (void)dev_->get();
        return kernel_->assemble_in_vector(*alpha_, type, Xdir_);
    }
    std::string name() const override { return "i_(.) alpha (frozen)"; }

private:
    Mat matrix() const
    {
        if (dev_) (void)dev_->get();
        const Form* car = kernel_->carrier();
        const PetscObjectState s = Xdir_->state() + alpha_->state() + (car ? car->state() : 0);
        if (!A_ || s != seen_) {
            MatDestroy(&A_);
            A_ = kernel_->assemble_in_vector(*alpha_, MATAIJKOKKOS, Xdir_);
            seen_ = s;
        }
        return A_;
    }

    std::shared_ptr<const InteriorProduct> ip_;
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    const Form *Xdir_, *alpha_;
    std::shared_ptr<const Deviation> dev_;
    mutable Mat A_ = nullptr;
    mutable PetscObjectState seen_ = -1;
};

void require(const Form& f, const SpacePtr& s, const std::string& who, const char* what)
{
    if (!f.space().same_type_as(*s))
        throw TypeError(who + ": " + what + " is a " + to_string(f.type()) + ", expected a " + to_string(s->type()));
}

} // namespace

// ---------------------------------------------------------------- representation

VectorRepresentation representation_of(const FormType& type, int n)
{
    if (type.orientation == Orientation::Twisted && type.bundle.rank() == 1 && type.degree == n - 1)
        return VectorRepresentation::Flux;
    const BundleKind kind = type.bundle.kind();
    if (type.orientation == Orientation::Straight && type.degree == 0 && type.bundle.rank() == n &&
        (kind == BundleKind::Tangent || kind == BundleKind::Trivial))
        return VectorRepresentation::Vector;
    throw TypeError("the advecting vector field is a twisted scalar (n-1)-form (a flux) or a straight "
                    "vector-valued 0-form, got a " +
                    to_string(type));
}

// ---------------------------------------------------------------- scheme

namespace {

int upwind_switch_kind(UpwindSwitch s)
{
    switch (s) {
    case UpwindSwitch::Tanh: return detail::UpwindTanh;
    case UpwindSwitch::Algebraic: return detail::UpwindAlgebraic;
    case UpwindSwitch::Sign: break;
    }
    return detail::UpwindSign;
}

} // namespace

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::create(Options options)
{
    if (options.weno_epsilon <= 0) throw Error("ExtrusionScheme: weno_epsilon must be positive");
    if (options.velocity_order != 2 && options.velocity_order != 4 && options.velocity_order != 6)
        throw Error("ExtrusionScheme: velocity_order must be 2, 4 or 6");
    if (options.upwind_switch != UpwindSwitch::Sign && !(options.switch_width > 0))
        throw Error("ExtrusionScheme: a smooth upwind switch needs a positive switch_width");
    if (options.bound != FaceBound::None && options.reconstruction == Reconstruction::Centered)
        throw TypeError("ExtrusionScheme: a face bound needs an upwind-biased reconstruction (any but the centered one); "
                        "the centered one cannot keep it");
    if (!(options.bound_kappa >= 1)) throw Error("ExtrusionScheme: bound_kappa must be at least 1");
    if (!(options.ratio_band > 0)) throw Error("ExtrusionScheme: ratio_band must be positive");
    if (!(options.ratio_relaxation >= 0)) throw Error("ExtrusionScheme: ratio_relaxation must not be negative");
    if (is_family(options.reconstruction)) {
        const ReconstructionOptions& r = options.recon;
        const bool weno = options.reconstruction == Reconstruction::WENO;
        const bool teno = options.reconstruction == Reconstruction::TENO;
        const bool ao = options.reconstruction == Reconstruction::AdaptiveOrder;
        const bool cu6 = weno && r.weights == WenoWeights::CentralUpwind;
        const bool cwenoz = ao && r.adaptive == AdaptiveOrderScheme::CentralWenoZ;
        if (weno && r.order != 3 && r.order != 5 && r.order != 6 && r.order != 7)
            throw Error("ExtrusionScheme: the WENO family has orders 3, 5, 6 and 7");
        if (weno && (r.order == 6) != cu6)
            throw Error("ExtrusionScheme: order 6 of the WENO family is WENO-CU6 (WenoWeights::CentralUpwind), "
                        "which has order 6 only");
        if (teno && (r.order < 5 || r.order > 8))
            throw Error("ExtrusionScheme: TENO has orders 5, 6, 7 and 8");
        if (ao && r.order != 5) throw Error("ExtrusionScheme: the adaptive-order family has order 5");
        if (options.stencil != ExtrusionStencil::Pencil) {
            // On blocks: WENO of order 3 or 5 with the Jiang-Shu (published block rule) or Z weights, and TENO
            // of order 5 (the cutoff over the block candidates).
            const bool block_weno = weno && (r.order == 3 || r.order == 5) &&
                                    (r.weights == WenoWeights::JiangShu || r.weights == WenoWeights::Z);
            const bool block_teno = teno && r.order == 5;
            if (!block_weno && !block_teno)
                throw TypeError("ExtrusionScheme: on block stencils the families have WENO of order 3 or 5 with "
                                "WenoWeights::JiangShu or Z, and TENO of order 5");
            if (r.monotonicity_preserving)
                throw TypeError("ExtrusionScheme: the MP clip runs on pencil stencils only");
            if (r.adaptive_cutoff)
                throw TypeError("ExtrusionScheme: the adaptive TENO cutoff runs on pencil stencils only");
        }
        if (!weno && r.weights != WenoWeights::JiangShu)
            throw Error("ExtrusionScheme: TENO and the adaptive-order family have their own weights; leave "
                        "ReconstructionOptions::weights at JiangShu");
        if (!(r.z_power > 0)) throw Error("ExtrusionScheme: z_power must be positive");
        if (r.z_power != 2 && !(weno && r.weights == WenoWeights::Z) && !cwenoz)
            throw Error("ExtrusionScheme: z_power applies to WenoWeights::Z and AdaptiveOrderScheme::CentralWenoZ only");
        if (!(r.zplus_lambda >= 0)) throw Error("ExtrusionScheme: zplus_lambda must not be negative");
        if (r.zplus_lambda != 0 && !(weno && r.weights == WenoWeights::ZPlus))
            throw Error("ExtrusionScheme: zplus_lambda applies to WenoWeights::ZPlus only");
        if (!(r.fixed_epsilon > 0)) throw Error("ExtrusionScheme: fixed_epsilon must be positive");
        if (!(r.gamma_constant >= 0)) throw Error("ExtrusionScheme: gamma_constant must not be negative");
        if (!(r.gamma_power >= 0)) throw Error("ExtrusionScheme: gamma_power must not be negative");
        if ((r.gamma_constant != 0 || r.gamma_power != 0) && ((weno && !cu6) || ao))
            throw Error("ExtrusionScheme: gamma_constant and gamma_power apply to TENO and WENO-CU6 only");
        if (!(r.teno_cutoff >= 0 && r.teno_cutoff < 1)) throw Error("ExtrusionScheme: teno_cutoff must be in [0, 1)");
        if (!(r.teno_steepness > 0)) throw Error("ExtrusionScheme: teno_steepness must be positive");
        if (!teno && (r.teno_cutoff != 0 || r.teno_cutoff_kind != TenoCutoff::Sharp || r.teno_steepness != 4 ||
                      r.adaptive_cutoff))
            throw Error("ExtrusionScheme: the TENO cutoff options apply to Reconstruction::TENO only");
        if (r.teno_steepness != 4 && r.teno_cutoff_kind != TenoCutoff::Smooth)
            throw Error("ExtrusionScheme: teno_steepness applies to TenoCutoff::Smooth only");
        if (r.adaptive_cutoff && r.teno_cutoff != 0)
            throw Error("ExtrusionScheme: an adaptive cutoff sets C_T itself; leave teno_cutoff at 0");
        if (!(r.linear_weight_high >= 0 && r.linear_weight_high < 1))
            throw Error("ExtrusionScheme: linear_weight_high must be in [0, 1)");
        if (!(r.linear_weight_low >= 0 && r.linear_weight_low < 1))
            throw Error("ExtrusionScheme: linear_weight_low must be in [0, 1)");
        if (r.adaptive != AdaptiveOrderScheme::WenoAO && !ao)
            throw Error("ExtrusionScheme: ReconstructionOptions::adaptive applies to Reconstruction::AdaptiveOrder only");
        if (r.linear_weight_high != 0 && (!ao || r.adaptive == AdaptiveOrderScheme::MultiResolution))
            throw Error("ExtrusionScheme: linear_weight_high applies to the adaptive-order schemes with free linear "
                        "weights (WenoAO, CentralWenoZ, WenoZQ)");
        if (r.linear_weight_low != 0 && !(ao && (r.adaptive == AdaptiveOrderScheme::WenoAO || cwenoz)))
            throw Error("ExtrusionScheme: linear_weight_low applies to AdaptiveOrderScheme::WenoAO and CentralWenoZ only");
    }
    {
        const ReconstructionOptions& r = options.recon;
        const Reconstruction k = options.reconstruction;
        if (r.limiter != SlopeLimiter::MonotonizedCentral && k != Reconstruction::Limited)
            throw Error("ExtrusionScheme: ReconstructionOptions::limiter applies to Reconstruction::Limited only");
        if (r.monotonicity_preserving && !is_family(k))
            throw Error("ExtrusionScheme: monotonicity_preserving applies to the WENO, TENO and adaptive-order "
                        "families (Reconstruction::MP5 has it built in)");
        if (!(r.mp_alpha > 0)) throw Error("ExtrusionScheme: mp_alpha must be positive");
        if (r.mp_alpha != 4 && !(k == Reconstruction::MP5 || (is_family(k) && r.monotonicity_preserving)))
            throw Error("ExtrusionScheme: mp_alpha applies to Reconstruction::MP5 and the MP clip only");
        const bool block_limited = k == Reconstruction::Limited && options.stencil == ExtrusionStencil::Block;
        if (is_limited(k) && options.stencil != ExtrusionStencil::Pencil && !block_limited)
            throw TypeError("ExtrusionScheme: MP5 and PPM run on pencil stencils, Reconstruction::Limited on pencils "
                            "and on ExtrusionStencil::Block");
        if (block_limited && r.limiter != SlopeLimiter::MonotonizedCentral)
            throw Error("ExtrusionScheme: ReconstructionOptions::limiter applies to pencils; on blocks "
                        "ReconstructionOptions::block_limiter chooses the limiter");
        if (r.block_limiter != BlockLimiter::BarthJespersen && !block_limited)
            throw Error("ExtrusionScheme: ReconstructionOptions::block_limiter applies to Reconstruction::Limited on "
                        "ExtrusionStencil::Block only");
        if (!(r.venkatakrishnan_k > 0)) throw Error("ExtrusionScheme: venkatakrishnan_k must be positive");
        if (r.venkatakrishnan_k != 1 && !(block_limited && r.block_limiter == BlockLimiter::Venkatakrishnan))
            throw Error("ExtrusionScheme: venkatakrishnan_k applies to BlockLimiter::Venkatakrishnan only");
        if (r.bvd && !(is_family(k) || is_limited(k)))
            throw Error("ExtrusionScheme: bvd applies to the WENO, TENO and adaptive-order families and the limited "
                        "reconstructions");
        if (r.bvd && ((k == Reconstruction::WENO && r.order > 6) || (k == Reconstruction::TENO && r.order > 6)))
            throw Error("ExtrusionScheme: bvd needs a rule that reads at most two cells upwind (WENO up to order 6, "
                        "TENO5, TENO6)");
        if (!(r.thinc_beta > 0)) throw Error("ExtrusionScheme: thinc_beta must be positive");
        if (r.thinc_beta != Real(1.6) && !r.bvd) throw Error("ExtrusionScheme: thinc_beta applies to bvd only");
        if (r.bvd && options.stencil != ExtrusionStencil::Pencil)
            throw TypeError("ExtrusionScheme: bvd runs on pencil stencils only");
    }
    return std::shared_ptr<const ExtrusionScheme>(new ExtrusionScheme(options));
}

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::centered(int velocity_order)
{
    return create({.reconstruction = Reconstruction::Centered, .velocity_order = velocity_order});
}

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::upwind(int velocity_order)
{
    return create({.reconstruction = Reconstruction::Upwind, .velocity_order = velocity_order});
}

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::weno(int order, Real epsilon, int velocity_order)
{
    if (order != 3 && order != 5) throw Error("ExtrusionScheme::weno: order must be 3 or 5");
    return create({order == 3 ? Reconstruction::WENO3 : Reconstruction::WENO5, epsilon, velocity_order});
}

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::weno(int order, WenoWeights weights, Real epsilon,
                                                            int velocity_order)
{
    Options o;
    o.reconstruction = Reconstruction::WENO;
    o.weno_epsilon = epsilon;
    o.velocity_order = velocity_order;
    o.recon.order = order;
    o.recon.weights = weights;
    return create(o);
}

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::teno(int order, TenoCutoff cutoff, Real epsilon,
                                                            int velocity_order)
{
    Options o;
    o.reconstruction = Reconstruction::TENO;
    o.weno_epsilon = epsilon;
    o.velocity_order = velocity_order;
    o.recon.order = order;
    o.recon.teno_cutoff_kind = cutoff;
    return create(o);
}

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::adaptive_order(AdaptiveOrderScheme scheme, Real epsilon,
                                                                      int velocity_order)
{
    Options o;
    o.reconstruction = Reconstruction::AdaptiveOrder;
    o.weno_epsilon = epsilon;
    o.velocity_order = velocity_order;
    o.recon.adaptive = scheme;
    return create(o);
}

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::limited(SlopeLimiter limiter, int velocity_order)
{
    Options o;
    o.reconstruction = Reconstruction::Limited;
    o.velocity_order = velocity_order;
    o.recon.limiter = limiter;
    return create(o);
}

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::mp5(Real alpha, int velocity_order)
{
    Options o;
    o.reconstruction = Reconstruction::MP5;
    o.velocity_order = velocity_order;
    o.recon.mp_alpha = alpha;
    return create(o);
}

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::ppm(int velocity_order)
{
    Options o;
    o.reconstruction = Reconstruction::PPM;
    o.velocity_order = velocity_order;
    return create(o);
}

std::string ExtrusionScheme::name() const
{
    std::string s = "extrusion";
    switch (options_.reconstruction) {
    case Reconstruction::Centered: s += "-centered"; break;
    case Reconstruction::Upwind: s += "-upwind"; break;
    case Reconstruction::WENO3: s += "-weno3"; break;
    case Reconstruction::WENO5: s += "-weno5"; break;
    case Reconstruction::WENO:
        s += "-weno" + std::to_string(options_.recon.order);
        switch (options_.recon.weights) {
        case WenoWeights::JiangShu: s += "-jiang-shu"; break;
        case WenoWeights::Mapped: s += "-mapped"; break;
        case WenoWeights::Z: s += "-z"; break;
        case WenoWeights::ZPlus: s += "-z-plus"; break;
        case WenoWeights::CentralUpwind: s += "-central-upwind"; break;
        }
        if (options_.recon.z_power != 2) s += "-p" + name_number(options_.recon.z_power);
        if (options_.recon.zplus_lambda != 0) s += "-lambda" + name_number(options_.recon.zplus_lambda);
        break;
    case Reconstruction::TENO:
        s += "-teno" + std::to_string(options_.recon.order);
        if (options_.recon.teno_cutoff_kind == TenoCutoff::Smooth) s += "-smooth";
        if (options_.recon.teno_steepness != 4) s += "-s" + name_number(options_.recon.teno_steepness);
        if (options_.recon.adaptive_cutoff) s += "-adaptive";
        if (options_.recon.teno_cutoff != 0) s += "-ct" + name_number(options_.recon.teno_cutoff);
        break;
    case Reconstruction::AdaptiveOrder:
        switch (options_.recon.adaptive) {
        case AdaptiveOrderScheme::WenoAO: s += "-weno-ao5"; break;
        case AdaptiveOrderScheme::CentralWenoZ: s += "-cweno-z5"; break;
        case AdaptiveOrderScheme::WenoZQ: s += "-weno-zq5"; break;
        case AdaptiveOrderScheme::MultiResolution: s += "-mr-weno5"; break;
        }
        if (options_.recon.z_power != 2) s += "-p" + name_number(options_.recon.z_power);
        if (options_.recon.linear_weight_high != 0) s += "-hi" + name_number(options_.recon.linear_weight_high);
        if (options_.recon.linear_weight_low != 0) s += "-lo" + name_number(options_.recon.linear_weight_low);
        break;
    case Reconstruction::Limited:
        if (options_.stencil != ExtrusionStencil::Pencil) {
            switch (options_.recon.block_limiter) {
            case BlockLimiter::BarthJespersen: s += "-limited-barth-jespersen"; break;
            case BlockLimiter::Venkatakrishnan: s += "-limited-venkatakrishnan"; break;
            case BlockLimiter::MultiDimensional: s += "-limited-mlp"; break;
            }
            if (options_.recon.venkatakrishnan_k != 1) s += "-k" + name_number(options_.recon.venkatakrishnan_k);
            break;
        }
        switch (options_.recon.limiter) {
        case SlopeLimiter::Minmod: s += "-limited-minmod"; break;
        case SlopeLimiter::VanLeer: s += "-limited-van-leer"; break;
        case SlopeLimiter::MonotonizedCentral: s += "-limited-mc"; break;
        case SlopeLimiter::Koren: s += "-limited-koren"; break;
        case SlopeLimiter::Superbee: s += "-limited-superbee"; break;
        }
        break;
    case Reconstruction::MP5: s += "-mp5"; break;
    case Reconstruction::PPM: s += "-ppm"; break;
    }
    if (is_family(options_.reconstruction) && options_.recon.monotonicity_preserving) s += "-mp";
    if (options_.recon.mp_alpha != 4) s += "-alpha" + name_number(options_.recon.mp_alpha);
    if (options_.recon.bvd) s += "-bvd";
    if (options_.recon.thinc_beta != Real(1.6)) s += "-beta" + name_number(options_.recon.thinc_beta);
    if (is_family(options_.reconstruction)) {
        if (options_.recon.gamma_constant != 0) s += "-c" + name_number(options_.recon.gamma_constant);
        if (options_.recon.gamma_power != 0) s += "-q" + name_number(options_.recon.gamma_power);
        if (options_.recon.epsilon_scale == EpsilonScale::Fixed)
            s += "-eps" + name_number(options_.recon.fixed_epsilon);
    }
    if (options_.velocity_order != 2) s += "-u" + std::to_string(options_.velocity_order);
    if (options_.reconstruction != Reconstruction::Centered) {
        if (options_.upwind_switch == UpwindSwitch::Tanh) s += "-tanh";
        if (options_.upwind_switch == UpwindSwitch::Algebraic) s += "-algebraic";
    }
    if (options_.bound == FaceBound::Positive) s += "-positive";
    if (options_.ratio_bounds == RatioBounds::Global) s += "-ratio-global";
    if (options_.ratio_bounds == RatioBounds::Relaxed) s += "-ratio-relaxed";
    if (options_.stencil == ExtrusionStencil::Block) s += "-block";
    if (options_.stencil == ExtrusionStencil::Directional) s += "-directional";
    if (options_.stencil == ExtrusionStencil::Sector) s += "-sector";
    if (options_.indicators == IndicatorSpace::Reference) s += "-reference-indicators";
    if (options_.indicators == IndicatorSpace::Physical) s += "-physical-indicators";
    return s;
}

bool ExtrusionScheme::supports(VectorRepresentation, const FormType& form, const GridMapping&) const
{
    return form.degree >= 1;
}

bool ExtrusionScheme::is_bilinear() const noexcept { return options_.reconstruction == Reconstruction::Centered; }

bool ExtrusionScheme::is_linear_in_form() const noexcept
{
    return options_.reconstruction == Reconstruction::Centered || options_.reconstruction == Reconstruction::Upwind;
}

bool ExtrusionScheme::is_differentiable_in_form() const noexcept
{
    const auto& o = options_;
    if (is_linear_in_form()) return true;
    if (o.stencil != ExtrusionStencil::Pencil || o.bound != FaceBound::None) return false;
    if (!is_family(o.reconstruction)) return false; // presets (domain-mean scale) and limiters
    const auto& r = o.recon;
    // The MP clip and the THINC-BVD selection pick branches.
    if (r.epsilon_scale != EpsilonScale::Fixed || r.monotonicity_preserving || r.bvd) return false;
    if (o.reconstruction == Reconstruction::TENO)
        return r.teno_cutoff_kind == TenoCutoff::Smooth && !r.adaptive_cutoff;
    return true;
}

int ExtrusionScheme::stencil_width() const noexcept
{
    int recon = 1;
    if (options_.reconstruction == Reconstruction::WENO3) recon = 2;
    if (options_.reconstruction == Reconstruction::WENO5) recon = 3;
    if (options_.reconstruction == Reconstruction::WENO) recon = (options_.recon.order + 1) / 2;
    if (options_.reconstruction == Reconstruction::WENO && options_.recon.order == 6) recon = 3; // -2..3
    if (options_.reconstruction == Reconstruction::TENO) recon = options_.recon.order >= 7 ? 4 : 3;
    if (options_.reconstruction == Reconstruction::AdaptiveOrder) recon = 3;
    if (options_.reconstruction == Reconstruction::Limited) recon = 2;
    if (options_.reconstruction == Reconstruction::MP5 || options_.reconstruction == Reconstruction::PPM) recon = 3;
    if (is_family(options_.reconstruction) && options_.recon.monotonicity_preserving) recon = std::max(recon, 3);
    if (options_.recon.bvd) recon = std::max(recon, 4); // the neighbours' face values read -3..3
    // Blocks reach the cell beside the target plus 1 (2 for WENO5) along every axis; the one-sided
    // blocks of the directional candidates twice as far.
    if (options_.stencil != ExtrusionStencil::Pencil) {
        // The block level: 2 for WENO5 and the order-5 families, 1 for WENO3 and order 3.
        const Reconstruction k = options_.reconstruction;
        const int L = k == Reconstruction::WENO5 || (is_family(k) && options_.recon.order == 5) ? 2
                      : k == Reconstruction::WENO3 || (is_family(k) && options_.recon.order == 3) ? 1
                                                                                                 : 0;
        if (options_.stencil == ExtrusionStencil::Block) recon = L == 2 ? 3 : 2;
        else recon = L == 2 ? 5 : L == 1 ? 3 : 2;
    }
    // The velocity stencils reach order / 2 cells; above order 2 the product
    // correction also reads them at the neighbouring targets.
    const int velocity = options_.velocity_order / 2 + (options_.velocity_order > 2 ? 1 : 0);
    return std::max(recon, velocity);
}

// ---------------------------------------------------------------- interior product

InteriorProduct::InteriorProduct(SpacePtr vector_space, SpacePtr form_space, std::shared_ptr<const InteriorScheme> scheme,
                                 MixingRatio mixing_ratio, ReferenceState reference)
    : vector_space_(std::move(vector_space)), form_space_(std::move(form_space)), scheme_(std::move(scheme)),
      mixing_ratio_(mixing_ratio), reference_(reference)
{
    const DiscreteManifold& M = form_space_->manifold();
    if (&vector_space_->manifold() != &M) throw TypeError("InteriorProduct: spaces on different manifolds");
    detail::require_domain_space(*vector_space_, "InteriorProduct");
    detail::require_domain_space(*form_space_, "InteriorProduct");
    const int n = M.dimension();
    representation_ = representation_of(vector_space_->type(), n);
    const VectorRepresentation rep = representation_;
    const FormType& t = form_space_->type();
    if (t.degree < 1) throw TypeError("InteriorProduct: needs a k-form with k >= 1, got a " + to_string(t));
    if (!scheme_->supports(rep, t, M.mapping()))
        throw TypeError("InteriorProduct: scheme " + scheme_->name() + " does not support " + to_string(t));
    if (M.topology().stencil_width() < scheme_->stencil_width())
        throw TypeError("InteriorProduct: scheme " + scheme_->name() + " needs a stencil width of at least " +
                        std::to_string(scheme_->stencil_width()) + "; create the topology with a wider stencil_width");
    range_ = M.space(FormType{t.degree - 1, t.orientation, t.bundle});
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    const int velocity = rep == VectorRepresentation::Flux ? detail::VelocityFlux : detail::VelocityVector;
    auto kernel = std::make_shared<detail::InteriorKernel>(detail::make_interior_kernel(
        *vector_space_, *form_space_, *range_, velocity, recon_kind(*scheme_),
        !e ? Real(1)
        : is_family(e->options().reconstruction) && e->options().recon.epsilon_scale == EpsilonScale::Fixed
            ? e->options().recon.fixed_epsilon
        : e->options().reconstruction == Reconstruction::Limited && e->options().stencil != ExtrusionStencil::Pencil
            // Venkatakrishnan's eps^2 = K^3 times the scale of the densities.
            ? std::pow(e->options().recon.venkatakrishnan_k, Real(3))
            : e->options().weno_epsilon,
        e ? e->options().velocity_order : 2, e ? upwind_switch_kind(e->options().upwind_switch) : detail::UpwindSign,
        e ? e->options().switch_width : Real(0),
        !e || e->options().stencil == ExtrusionStencil::Pencil      ? 0
        : e->options().stencil == ExtrusionStencil::Block       ? 1
        : e->options().stencil == ExtrusionStencil::Directional ? 2
                                                                  : 3,
        e ? e->options().recon.order : 0,
        e ? weight_params(e->options().reconstruction, e->options().recon, e->options().indicators,
                          e->options().stencil)
          : detail::WeightParams{}));
    if (e) {
        const ExtrusionOptions& o = e->options();
        detail::IxLimiter lim;
        lim.bound = o.bound == FaceBound::Positive ? detail::BoundPositive : detail::BoundNone;
        lim.kappa = o.bound_kappa;
        switch (o.ratio_bounds) {
        case RatioBounds::Local: lim.ratio = detail::RatioLocal; break;
        case RatioBounds::Global: lim.ratio = detail::RatioGlobal; break;
        case RatioBounds::Relaxed: lim.ratio = detail::RatioRelaxed; break;
        }
        lim.lo = mixing_ratio_.lower;
        lim.hi = mixing_ratio_.upper;
        lim.c = o.ratio_band;
        lim.relax = o.ratio_relaxation;
        lim.carrier = mixing_ratio_.carrier;
        kernel->set_limiter(lim);
    }
    kernel_ = std::move(kernel);
    if (reference_.form) {
        // The reference's face values: the centered reconstruction on pencils, with the scheme's velocity
        // interpolation, so that both parts sum to one set of face values.
        reference_kernel_ = std::make_shared<detail::InteriorKernel>(detail::make_interior_kernel(
            *vector_space_, *form_space_, *range_, velocity, detail::ReconCentered, Real(1),
            e ? e->options().velocity_order : 2, detail::UpwindSign, Real(0), 0, 0, detail::WeightParams{}));
    }
}

std::shared_ptr<const InteriorProduct> InteriorProduct::create(SpacePtr vector_space, SpacePtr form_space,
                                                               std::shared_ptr<const InteriorScheme> scheme)
{
    if (!vector_space || !form_space || !scheme) throw Error("InteriorProduct: null argument");
    return std::shared_ptr<const InteriorProduct>(
        new InteriorProduct(std::move(vector_space), std::move(form_space), std::move(scheme), MixingRatio{}));
}

std::shared_ptr<const InteriorProduct> InteriorProduct::create(SpacePtr vector_space, SpacePtr form_space,
                                                               std::shared_ptr<const InteriorScheme> scheme,
                                                               MixingRatio mixing_ratio)
{
    if (!vector_space || !form_space || !scheme) throw Error("InteriorProduct: null argument");
    if (mixing_ratio.carrier) {
        const FormType& t = form_space->type();
        const int n = form_space->manifold().dimension();
        if (t.degree != n || t.orientation != Orientation::Twisted || t.bundle.kind() != BundleKind::Scalar)
            throw TypeError("InteriorProduct: a mixing ratio needs twisted scalar n-forms, not " + to_string(t));
        bool open = false;
        {
            DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
            DECLIB_PETSC(DMStagGetBoundaryTypes(form_space->dm(), &bt[0], &bt[1], &bt[2]));
            for (int a = 0; a < n; ++a)
                if (bt[a] != DM_BOUNDARY_PERIODIC) open = true;
        }
        if (form_space->cells().complex != Complex::Primal && open)
            throw TypeError("InteriorProduct: a mixing ratio of forms hosted on the dual complex of a grid with a "
                            "non-periodic axis (cut cells) is not supported");
        if (!mixing_ratio.carrier->space().same_type_as(*form_space) ||
            &mixing_ratio.carrier->space().manifold() != &form_space->manifold())
            throw TypeError("InteriorProduct: the carrier of a mixing ratio must be in the space of the form, " +
                            to_string(t));
        const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme.get());
        if (!e || e->options().reconstruction == Reconstruction::Centered)
            throw TypeError("InteriorProduct: a mixing ratio needs an upwind-biased ExtrusionScheme (any but the centered one)");
        if (!(mixing_ratio.lower <= mixing_ratio.upper))
            throw Error("InteriorProduct: the bounds of a mixing ratio must satisfy lower <= upper");
    }
    return std::shared_ptr<const InteriorProduct>(
        new InteriorProduct(std::move(vector_space), std::move(form_space), std::move(scheme), mixing_ratio));
}

std::shared_ptr<const InteriorProduct> InteriorProduct::create(SpacePtr vector_space, SpacePtr form_space,
                                                               std::shared_ptr<const InteriorScheme> scheme,
                                                               ReferenceState reference)
{
    if (!vector_space || !form_space || !scheme) throw Error("InteriorProduct: null argument");
    if (!reference.form) return create(std::move(vector_space), std::move(form_space), std::move(scheme));
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme.get());
    if (!e) throw TypeError("InteriorProduct: a reference state needs an ExtrusionScheme, not " + scheme->name());
    if (e->options().bound != FaceBound::None)
        throw TypeError("InteriorProduct: face bounds with a reference state are not implemented yet");
    if (!reference.form->space().same_type_as(*form_space) ||
        &reference.form->space().manifold() != &form_space->manifold())
        throw TypeError("InteriorProduct: the reference state must be in the space of the form, " +
                        to_string(form_space->type()));
    if (reference.form->has_boundary_values())
        throw TypeError("InteriorProduct: a reference state with natural boundary data is not supported");
    return std::shared_ptr<const InteriorProduct>(new InteriorProduct(
        std::move(vector_space), std::move(form_space), std::move(scheme), MixingRatio{}, reference));
}

const MixingRatio& InteriorProduct::mixing_ratio() const noexcept { return mixing_ratio_; }

const ReferenceState& InteriorProduct::reference() const noexcept { return reference_; }

VectorRepresentation InteriorProduct::representation() const noexcept { return representation_; }

bool InteriorProduct::is_linear_in_left() const noexcept { return scheme_->is_bilinear(); }

bool InteriorProduct::is_linear_in_right() const noexcept
{
    return scheme_->is_linear_in_form() && !reference_.form;
}

OpPtr InteriorProduct::approximate_jacobian_right(const Form& a, const Form& b) const { return linearization(a, b); }

bool InteriorProduct::has_exact_jacobian_right() const noexcept
{
    return scheme_->is_linear_in_form() || (scheme_->is_differentiable_in_form() && !mixing_ratio_.carrier);
}

OpPtr InteriorProduct::exact_jacobian_right(const Form& X, const Form& alpha) const
{
    if (!has_exact_jacobian_right())
        throw TypeError(name() + "::exact_jacobian_right: the scheme is not differentiable in the form; use "
                                 "derivative_in_form() for the derivative of the active branch, or linearization()");
    if (is_linear_in_right()) return fix_left(X);
    return derivative_in_form(X, alpha);
}

OpPtr InteriorProduct::derivative_in_form(const Form& X, const Form& alpha) const
{
    require(X, vector_space_, name(), "vector field");
    require(alpha, form_space_, name(), "form");
    if (scheme_->is_linear_in_form()) return linearization(X, alpha);
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    if (!e || e->options().stencil != ExtrusionStencil::Pencil)
        throw TypeError(name() + "::derivative_in_form: block stencils are not supported yet");
    if (e->options().bound != FaceBound::None)
        throw TypeError(name() + "::derivative_in_form: face bounds are not supported");
    if (mixing_ratio_.carrier) throw TypeError(name() + "::derivative_in_form: mixing ratios are not supported");
    auto self = std::static_pointer_cast<const InteriorProduct>(shared_from_this());
    if (reference_.form) {
        auto dev = std::make_shared<const Deviation>(alpha, *reference_.form);
        const Form* w = &dev->form();
        return std::make_shared<const InFormOp>(self, kernel_, X, w, w, dev, true);
    }
    return std::make_shared<const InFormOp>(self, kernel_, X, &alpha, &alpha, nullptr, true);
}

OpPtr InteriorProduct::approximate_jacobian_left(const Form& X, const Form& alpha) const
{
    if (scheme_->is_bilinear()) return fix_right(alpha);
    require(X, vector_space_, name(), "vector field");
    require(alpha, form_space_, name(), "form");
    auto self = std::static_pointer_cast<const InteriorProduct>(shared_from_this());
    if (!reference_.form) return std::make_shared<const FrozenInVectorOp>(self, kernel_, X, alpha);
    // The frozen reconstruction of the deviation plus the reference's face values.
    auto dev = std::make_shared<const Deviation>(alpha, *reference_.form);
    const OpPtr frozen = std::make_shared<const FrozenInVectorOp>(self, kernel_, X, dev->form(), dev);
    const OpPtr ref = std::make_shared<const InVectorOp>(self, reference_kernel_, *reference_.form);
    return frozen + ref;
}

const InteriorScheme& InteriorProduct::scheme() const noexcept { return *scheme_; }
const SpacePtr& InteriorProduct::left() const noexcept { return vector_space_; }
const SpacePtr& InteriorProduct::right() const noexcept { return form_space_; }
const SpacePtr& InteriorProduct::range() const noexcept { return range_; }

void InteriorProduct::apply(const Form& X, const Form& alpha, Form& out) const
{
    require(X, vector_space_, name(), "vector field");
    require(alpha, form_space_, name(), "form");
    require(out, range_, name(), "output");
    if (!reference_.form) {
        kernel_->apply(X, alpha, out);
        return;
    }
    if (!deviation_) {
        deviation_ = std::make_unique<Form>(form_space_->zeros());
        shift_ = std::make_unique<Form>(range_->zeros());
    }
    deviation_into(alpha, *reference_.form, *deviation_);
    kernel_->apply(X, *deviation_, out);
    reference_kernel_->apply(X, *reference_.form, *shift_);
    out.axpy(1, *shift_);
}

std::string InteriorProduct::name() const
{
    return "InteriorProduct(" + scheme_->name() + (reference_.form ? ", reference" : "") + ")";
}

OpPtr InteriorProduct::fix_left(const Form& X) const
{
    if (!scheme_->is_linear_in_form())
        throw TypeError(name() + ": the scheme is not linear in the form; use linearization(X, alpha)");
    if (reference_.form)
        throw TypeError(name() + ": with a reference state the map is affine in the form; use linearization(X, alpha)");
    require(X, vector_space_, name(), "vector field");
    return std::make_shared<const InFormOp>(std::static_pointer_cast<const InteriorProduct>(shared_from_this()),
                                            kernel_, X, nullptr);
}

OpPtr InteriorProduct::fix_right(const Form& alpha) const
{
    if (!scheme_->is_bilinear()) throw TypeError(name() + ": the scheme is not linear in the vector field");
    require(alpha, form_space_, name(), "form");
    return std::make_shared<const InVectorOp>(std::static_pointer_cast<const InteriorProduct>(shared_from_this()),
                                              kernel_, alpha);
}

OpPtr InteriorProduct::linearization(const Form& X, const Form& alpha) const
{
    require(X, vector_space_, name(), "vector field");
    require(alpha, form_space_, name(), "form");
    auto self = std::static_pointer_cast<const InteriorProduct>(shared_from_this());
    if (reference_.form) {
        auto dev = std::make_shared<const Deviation>(alpha, *reference_.form);
        const Form* w = &dev->form();
        return std::make_shared<const InFormOp>(self, kernel_, X, scheme_->is_linear_in_form() ? nullptr : w, w, dev);
    }
    if (scheme_->is_linear_in_form()) return std::make_shared<const InFormOp>(self, kernel_, X, nullptr, &alpha);
    return std::make_shared<const InFormOp>(self, kernel_, X, &alpha, &alpha);
}

Form InteriorProduct::linearization_lift(const Form& X, const Form& alpha) const
{
    Form out = range_->zeros();
    apply(X, alpha, out);
    Form lin = range_->zeros();
    linearization(X, alpha)->apply(alpha, lin);
    out.axpy(-1, lin);
    return out;
}

std::shared_ptr<const InteriorProductAdjoint> InteriorProduct::adjoint() const
{
    if (!scheme_->is_bilinear())
        throw TypeError(name() + ": the scheme is not bilinear; use linearization(X, alpha)->pairing_adjoint()");
    return std::shared_ptr<const InteriorProductAdjoint>(
        new InteriorProductAdjoint(std::static_pointer_cast<const InteriorProduct>(shared_from_this())));
}

// ---------------------------------------------------------------- adjoint

InteriorProductAdjoint::InteriorProductAdjoint(std::shared_ptr<const InteriorProduct> primal)
    : primal_(std::move(primal)), right_(primal_->range()->dual_space()), range_(primal_->right()->dual_space())
{
}

const InteriorProduct& InteriorProductAdjoint::primal() const noexcept { return *primal_; }
const SpacePtr& InteriorProductAdjoint::left() const noexcept { return primal_->left(); }

const SpacePtr& InteriorProductAdjoint::right() const noexcept { return right_; }

const SpacePtr& InteriorProductAdjoint::range() const noexcept { return range_; }

void InteriorProductAdjoint::apply(const Form& X, const Form& beta, Form& out) const
{
    fix_left(X)->apply(beta, out);
}

OpPtr InteriorProductAdjoint::fix_left(const Form& X) const { return primal_->fix_left(X)->pairing_adjoint(); }

std::string InteriorProductAdjoint::name() const { return primal_->name() + "^dagger"; }

} // namespace declib
