#include "declib/operators/interior_product.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "detail/petsc.hpp"
#include "operators/cut_cell_limits.hpp"
#include "operators/exterior_channel.hpp"
#include "operators/frozen_extrusion.hpp"
#include "ir/builder.hpp"
#include "ir/lower.hpp"
#include "operators/composed_impl.hpp"
#include "operators/extrusion_statements.hpp"
#include "stag/interior.hpp"
#include "detail/spaces.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"

namespace declib {

EpsilonScale resolved_epsilon_scale(Reconstruction reconstruction, const ReconstructionOptions& options,
                                    ExtrusionStencil stencil) noexcept
{
    if (options.epsilon_scale != EpsilonScale::Auto) return options.epsilon_scale;
    // Where the study measured the fixed epsilon best (FINDINGS.md sections 2-4, 7b, 9): the rules that keep
    // their order at critical points with it, on pencils and on the directional and sector candidates.
    if (stencil == ExtrusionStencil::Block || options.order == 3) return EpsilonScale::DomainMean;
    switch (reconstruction) {
    case Reconstruction::WENO:
        return options.weights == WenoWeights::Z || options.weights == WenoWeights::CentralUpwind
                   ? EpsilonScale::Fixed
                   : EpsilonScale::DomainMean;
    case Reconstruction::TENO:
    case Reconstruction::AdaptiveOrder: return EpsilonScale::Fixed;
    default: return EpsilonScale::DomainMean;
    }
}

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
    case SlopeLimiter::MonotonizedCentral: return detail::SlopeMC;
    case SlopeLimiter::Koren: return detail::SlopeKoren;
    case SlopeLimiter::Superbee: return detail::SlopeSuperbee;
    }
    return detail::SlopeMC;
}

// The published C_T of TENO by order.
Real teno_default_cutoff(int order) { return order == 5 ? 1e-5 : order == 6 ? 1e-7 : 1e-8; }

// The published linear weights gamma_Hi and gamma_Lo of the adaptive-order schemes.
Real ao_default_high(AdaptiveOrderScheme a) { return a == AdaptiveOrderScheme::WenoAO ? 0.85 : 0.75; }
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
    // The presets (WENO3, WENO5, the WENO5 fallback of MP5 and PPM) keep Jiang and Shu's weights whatever
    // ReconstructionOptions::weights says; the candidate-set and adaptive-order rules have their own.
    switch (kind == Reconstruction::WENO ? r.weights : WenoWeights::JiangShu) {
    case WenoWeights::JiangShu: w.rule = detail::WeightsJiangShu; break;
    case WenoWeights::Z: w.rule = detail::WeightsZ; break;
    case WenoWeights::ZPlus: w.rule = detail::WeightsZPlus; break;
    case WenoWeights::CentralUpwind: w.rule = detail::WeightsJiangShu; break;
    }
    w.z_power = r.z_power;
    w.zplus_lambda = r.zplus_lambda;
    w.eps_fixed = resolved_epsilon_scale(kind, r, stencil) == EpsilonScale::Fixed ? 1 : 0;
    if (kind == Reconstruction::WENO && r.weights == WenoWeights::CentralUpwind) {
        w.cset = detail::CandCU6;
        w.gam_c = r.gamma_constant > 0 ? r.gamma_constant : Real(20);
        w.gam_q = r.gamma_power > 0 ? r.gamma_power : Real(1);
    }
    if (kind == Reconstruction::TENO) {
        w.cset = r.order == 5 ? detail::CandTeno5 : r.order == 6 ? detail::CandTeno6 : detail::CandTeno8;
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

// True if a mixing ratio has a finite bound.
bool bounded(const MixingRatio& m)
{
    return std::isfinite(double(m.lower)) || std::isfinite(double(m.upper));
}

// The offset sigma_ref rho of a ratio reference, sigma_ref = ref / ref_carrier cell by cell, into o (owned
// values; values of one cell, so their quotient is the quotient of the densities).
void ratio_offset(const Form& ref, const Form& ref_carrier, const Form& carrier, Vec o)
{
    DECLIB_PETSC(VecPointwiseDivide(o, ref.global_vec(), ref_carrier.global_vec()));
    DECLIB_PETSC(VecPointwiseMult(o, o, carrier.global_vec()));
}

// How many of the forms of a deviation from a reference state (deviation_into()) have exterior values. Throws where
// a ratio reference has some of the four and not all, and for a reference with natural data.
int check_exterior_values(const Form& alpha, const Form& ref, const Form* ref_carrier, const Form* carrier)
{
    if (ref.has_boundary_values())
        throw Error("InteriorProduct: a reference state with natural boundary data is not supported");
    int set = int(alpha.has_exterior_values()) + int(ref.has_exterior_values());
    if (!ref_carrier) return set;
    set += int(ref_carrier->has_exterior_values()) + int(carrier->has_exterior_values());
    if (set != 0 && set != 4)
        throw Error("InteriorProduct: with a ratio reference, exterior values (inflow data) are read when the "
                    "form, its carrier, the reference and the reference's carrier all have them");
    return set;
}

// w = alpha - alpha_ref (the deviation from a reference state), or with a ratio reference (ref_carrier and
// carrier set) w = alpha - (alpha_ref / rho_ref) rho: owned values, exterior values (those of alpha minus
// those of the offset) and the natural boundary data of alpha.
void deviation_into(const Form& alpha, const Form& ref, Form& w, const Form* ref_carrier = nullptr,
                    const Form* carrier = nullptr)
{
    const int set = check_exterior_values(alpha, ref, ref_carrier, carrier);
    if (!ref_carrier) {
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
    } else {
        ratio_offset(ref, *ref_carrier, *carrier, w.global_vec());
        DECLIB_PETSC(VecAYPX(w.global_vec(), -1, alpha.global_vec()));
        if (set == 0) {
            w.clear_exterior_values();
        } else {
            // Exterior values are laid out like the ghosted local vector; cells inside the domain hold zeros
            // there, so guard the quotient.
            Vec e = w.exterior_vec_mut();
            const PetscInt m = [&] {
                PetscInt sz = 0;
                DECLIB_PETSC(VecGetLocalSize(e, &sz));
                return sz;
            }();
            const PetscScalar *a = nullptr, *r = nullptr, *rc = nullptr, *c = nullptr;
            PetscScalar* out = nullptr;
            DECLIB_PETSC(VecGetArrayRead(alpha.exterior_vec(), &a));
            DECLIB_PETSC(VecGetArrayRead(ref.exterior_vec(), &r));
            DECLIB_PETSC(VecGetArrayRead(ref_carrier->exterior_vec(), &rc));
            DECLIB_PETSC(VecGetArrayRead(carrier->exterior_vec(), &c));
            DECLIB_PETSC(VecGetArray(e, &out));
            for (PetscInt i = 0; i < m; ++i) out[i] = a[i] - (rc[i] != PetscScalar(0) ? r[i] / rc[i] * c[i] : 0);
            DECLIB_PETSC(VecRestoreArray(e, &out));
            DECLIB_PETSC(VecRestoreArrayRead(carrier->exterior_vec(), &c));
            DECLIB_PETSC(VecRestoreArrayRead(ref_carrier->exterior_vec(), &rc));
            DECLIB_PETSC(VecRestoreArrayRead(ref.exterior_vec(), &r));
            DECLIB_PETSC(VecRestoreArrayRead(alpha.exterior_vec(), &a));
        }
    }
    w.copy_boundary_values_from(alpha);
}

// The deviation of a form held by reference from a reference state, as a
// form of its own (stable address), recomputed when any input changes.
class Deviation {
public:
    Deviation(const Form& alpha, const ReferenceState& ref, const Form* carrier = nullptr)
        : alpha_(&alpha), ref_(ref.form), ref_carrier_(ref.carrier), carrier_(ref.carrier ? carrier : nullptr),
          w_(alpha.space_ptr()->zeros())
    {
    }
    // The deviation, brought up to date.
    const Form& get() const
    {
        PetscObjectState s = alpha_->state() + ref_->state();
        if (ref_carrier_) s += ref_carrier_->state() + carrier_->state();
        if (s != seen_) {
            deviation_into(*alpha_, *ref_, w_, ref_carrier_, carrier_);
            seen_ = s;
        }
        return w_;
    }
    // The form that holds it (not refreshed).
    const Form& form() const noexcept { return w_; }
    // The form it is the deviation of.
    const Form& source() const noexcept { return *alpha_; }

private:
    const Form* alpha_;
    const Form* ref_;
    const Form* ref_carrier_;
    const Form* carrier_;
    mutable Form w_;
    mutable PetscObjectState seen_ = -1;
};

} // namespace

namespace detail {

// The face values of a ratio reference or of supplied faces, one number per face (a form in the range of the
// interior product used as an array), brought up to date on use, for the block kernel at walls (the statements
// compute their own, InteriorProduct::lowered_faces()): the supplied form itself, or for a centered ratio
// reference the quotient of the centered transports of the reference and its carrier by a unit flux. Also the
// unit density (with exterior values) whose transport a supplied offset scales. With `offset_faces` (a limiter
// that reads a centered offset reference) the face densities r_f of the reference: the quotient of its centered
// transport by that of the unit density, both with a unit flux.
class ReferenceFaces {
public:
    ReferenceFaces(const ReferenceState& ref, const SpacePtr& form_space, const SpacePtr& range,
                   bool offset_faces = false, bool geometric = false)
        : ref_(ref)
    {
        if (ref.face == ReferenceFace::Centered && (ref.carrier || offset_faces)) {
            // Any velocity that is nonzero at every face: the quotient cancels it (one direction per face, no
            // product correction).
            const DiscreteManifold& M = form_space->manifold();
            const SpacePtr flux = M.space(FormType{M.dimension() - 1, Orientation::Twisted, Bundle::scalar()});
            ExtrusionOptions o;
            o.centered_order = ref.face_order;
            o.geometric_carrier = geometric;
            transport_ = InteriorProduct::create(flux, form_space, ExtrusionScheme::create(o));
            unit_flux_ = std::make_unique<Form>(flux->zeros());
            unit_flux_->fill(1);
            num_ = std::make_unique<Form>(range->zeros());
            ratio_ = std::make_unique<Form>(range->zeros());
        }
        if ((ref.face == ReferenceFace::Supplied || offset_faces) && !ref.carrier) {
            const FormFunction one = [](std::span<const Real>, std::span<Scalar> v) {
                for (auto& x : v) x = 1;
            };
            unit_ = std::make_unique<Form>(form_space->from_function(one, FieldKind::Components));
            bool open = false;
            {
                DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
                DECLIB_PETSC(DMStagGetBoundaryTypes(form_space->dm(), &bt[0], &bt[1], &bt[2]));
                for (int a = 0; a < form_space->manifold().dimension(); ++a)
                    if (bt[a] != DM_BOUNDARY_PERIODIC) open = true;
            }
            if (open) unit_->set_exterior_values(one, FieldKind::Components);
        }
    }
    // The face values.
    const Form& get() const
    {
        if (!transport_) return *ref_.face_values;
        const PetscObjectState s = ref_.form->state() + (ref_.carrier ? ref_.carrier->state() : 0);
        if (s != seen_) {
            transport_->apply(*unit_flux_, *ref_.form, *num_);
            transport_->apply(*unit_flux_, ref_.carrier ? *ref_.carrier : *unit_, *ratio_);
            DECLIB_PETSC(VecPointwiseDivide(ratio_->global_vec(), num_->global_vec(), ratio_->global_vec()));
            seen_ = s;
        }
        return *ratio_;
    }
    // The unit density of a supplied offset (null otherwise).
    const Form* unit() const noexcept { return unit_.get(); }

private:
    ReferenceState ref_;
    std::shared_ptr<const InteriorProduct> transport_; // centered
    std::unique_ptr<Form> unit_flux_, num_, ratio_, unit_;
    mutable PetscObjectState seen_ = -1;
};

} // namespace detail

namespace {

// y = f (.) A x: an operator scaled face by face by the face values of a reference.
class FaceScaledOp final : public LinearOperator {
public:
    FaceScaledOp(OpPtr inner, std::shared_ptr<const detail::ReferenceFaces> faces)
        : inner_(std::move(inner)), faces_(std::move(faces))
    {
    }
    const SpacePtr& domain() const noexcept override { return inner_->domain(); }
    const SpacePtr& range() const noexcept override { return inner_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        inner_->apply(x, y);
        DECLIB_PETSC(VecPointwiseMult(y.global_vec(), y.global_vec(), faces_->get().global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        Form t = y.copy();
        DECLIB_PETSC(VecPointwiseMult(t.global_vec(), t.global_vec(), faces_->get().global_vec()));
        inner_->apply_transpose(t, x);
    }
    Mat assemble(MatType type) const override
    {
        Mat A = inner_->assemble(type);
        DECLIB_PETSC(MatDiagonalScale(A, faces_->get().global_vec(), nullptr));
        return A;
    }
    PetscObjectState cache_key() const override { return inner_->cache_key() + faces_->get().state(); }
    bool reads_boundary_data() const noexcept override { return inner_->reads_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return inner_->reads_exterior_values(); }
    bool has_data_transpose() const noexcept override { return inner_->has_data_transpose(); }
    std::string name() const override { return "face-scaled " + inner_->name(); }

private:
    OpPtr inner_;
    std::shared_ptr<const detail::ReferenceFaces> faces_;
};

// The carrier of a mixing ratio as input 4 of the frozen extrusion node (when `ip` has one): its coefficient
// expression, or a parameter reading it. False when it has exterior values (the node reads them as data, which a
// lowered node would not follow).
bool add_carrier_of(const InteriorProduct& ip, const detail::Lowerable::Coefficients& c, std::vector<Expr>& in)
{
    const Form* car = ip.mixing_ratio().carrier;
    if (!car) return true;
    if (const Expr* e = detail::coefficient_expr(c, car)) {
        in.push_back(*e);
        return true;
    }
    if (car->has_exterior_values()) return false;
    in.push_back(Expr::parameter(*car));
    return true;
}

// alpha -> i_X alpha with X fixed (bilinear schemes), or with the
// reconstruction frozen at (X, alpha_ref) (any scheme).
class InFormOp final : public LinearOperator, public detail::Lowerable, public detail::ReadsExterior {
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
        if (const auto& E = ip_->statements()) {
            if (exact()) {
                ip_->run_derivative(1, false, X_, at(), x, y);
            } else {
                E->run(Psi::Y, point(nullptr), {{Psi::Beta, &x}}, y);
            }
            y.clear_data();
            return;
        }
        if (!ref_)
            kernel_->apply(*X_, x, y, true, exterior_layout(), exterior_layout());
        else
            kernel_->apply_frozen(*X_, ref_, x, y, exterior_layout(), weights());
        y.clear_data();
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        sync();
        if (const auto& E = ip_->statements()) {
            if (exact()) ip_->run_derivative(1, true, X_, at(), y, x);
            else E->run(Psi::Beta, point(&y), {}, x);
            x.clear_boundary_values();
            return;
        }
        kernel_->apply_transpose_in_form(*X_, ref_, y, x, exterior_layout(), nullptr, weights());
        x.clear_boundary_values();
    }
    Mat assemble(MatType type) const override
    {
        sync();
        if (const auto& E = ip_->statements()) {
            Mat A = exact() ? ip_->assemble_derivative(1, X_, at(), type)
                            : E->assemble(Psi::Y, Psi::Beta, point(nullptr), {}, type);
            return A ? A : LinearOperator::assemble(type);
        }
        return kernel_->assemble_in_form(*X_, ref_, type, exterior_layout(), weights());
    }
    // Of the reconstruction at the form's exterior values, which its face values next to the boundary read.
    Mat exterior_matrix(const detail::StencilOp& S, const FormSpace& from, MatType type) const override
    {
        const auto& E = ip_->statements();
        if (!E || !exterior_layout()) return nullptr;
        sync();
        return exact() ? ip_->assemble_exterior(X_, at(), S, from, type) : E->exterior_matrix(point(nullptr), S, from, type);
    }
    bool reads_exterior_values() const noexcept override { return true; }
    // InteriorProduct::has_data_derivative().
    bool has_data_transpose() const noexcept override { return ip_->has_data_derivative(1); }
    std::string name() const override
    {
        return derivative_ ? "derivative of i_X in the form" : ref_ ? "linearized i_X" : "i_X";
    }
    // The frozen extrusion E(X, alpha_ref; X, w) and its transpose in the form, of the coefficient expressions.
    std::optional<Expr> lower(const Coefficients& c, const Expr& w) const override
    {
        return lowered(c, w, FrozenExtrusionPart::Value);
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        return lowered(c, y, FrozenExtrusionPart::TransposeInForm);
    }

protected:
    PetscObjectState cache_key() const override
    {
        sync();
        const Form* car = kernel_->carrier();
        return X_->state() + (ref_ ? ref_->state() : 0) + (layout_ ? layout_->state() : 0) + (car ? car->state() : 0);
    }

private:
    using Psi = detail::ExtrusionStatements;
    // Whether this is the derivative of i_X alpha in alpha (not a frozen reconstruction of a nonlinear one), and the
    // form that it is taken at.
    bool exact() const noexcept { return derivative_ || !ref_; }
    const Form* at() const noexcept { return dev_ ? &dev_->source() : ref_ ? ref_ : layout_; }
    // The point of the frozen extrusion E(X, alpha_ref; X, .), with a covector in the slot of its values.
    Psi::Point point(const Form* y) const
    {
        return {y, X_, nullptr, X_, ref_, ip_->mixing_ratio().carrier};
    }
    void sync() const
    {
        if (dev_) (void)dev_->get();
    }
    bool exterior_layout() const { return layout_ && layout_->has_exterior_values(); }
    detail::IxWeights weights() const { return {derivative_ ? 1 : 0, nullptr}; }
    std::optional<Expr> lowered(const Coefficients& c, const Expr& x, FrozenExtrusionPart part) const
    {
        if (dev_ || derivative_ || exterior_layout()) return std::nullopt;
        const Expr* eX = detail::coefficient_expr(c, X_);
        const Expr* eref = ref_ ? detail::coefficient_expr(c, ref_) : nullptr;
        if (!eX || (ref_ && !eref)) return std::nullopt;
        NaryPtr E;
        try {
            E = ip_->frozen_extrusion(part);
        } catch (const TypeError&) {
            return std::nullopt; // face bounds on blocks, references, mixing ratios: kept as they are
        }
        // A reconstruction linear in the form reads no weights: any form of the form space stands in (in leaf
        // mode a constant zero form).
        // Exterior values of x are data only in the layout of the form it is linearized at, here one without any.
        Expr omega = eref ? *eref : x;
        if (!eref && detail::leaf_mode()) omega = Expr::constant(ip_->right()->zeros(), "any form");
        if (!omega.space()->same_type_as(*ip_->right())) return std::nullopt;
        std::vector<Expr> in = {*eX, omega, *eX, x};
        if (!add_carrier_of(*ip_, c, in)) return std::nullopt;
        // Linearization::Approximate keeps only the operand (input 3), as frozen_apply() does.
        return (*detail::with_approximate_linear(E, 2u))(in);
    }

    std::shared_ptr<const InteriorProduct> ip_;
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    const Form* X_;
    const Form* ref_;
    const Form* layout_;
    std::shared_ptr<const Deviation> dev_;
    bool derivative_;
};

// X -> i_X alpha with alpha fixed (bilinear schemes).
class InVectorOp final : public LinearOperator, public detail::Lowerable {
public:
    // With `dev` (a reference state), alpha is its deviation form, refreshed before use. With `Xdir` the
    // velocity is sampled on the stencils of the value at Xdir (those with exterior values where it has them),
    // so that the operator is the derivative at Xdir in its owned values.
    InVectorOp(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const detail::InteriorKernel> kernel,
               const Form& alpha, std::shared_ptr<const Deviation> dev = nullptr, const Form* Xdir = nullptr)
        : ip_(std::move(ip)), kernel_(std::move(kernel)), alpha_(&alpha), dev_(std::move(dev)), Xdir_(Xdir)
    {
    }
    const SpacePtr& domain() const noexcept override { return ip_->left(); }
    const SpacePtr& range() const noexcept override { return ip_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        if (ip_->statements()) {
            ip_->run_derivative(0, false, Xdir_, &at(), x, y);
            y.clear_data();
            return;
        }
        sync();
        if (Xdir_) kernel_->apply_in_vector(*alpha_, x, y, Xdir_);
        else kernel_->apply(x, *alpha_, y, false, true);
        y.clear_data();
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        if (ip_->statements()) return ip_->run_derivative(0, true, Xdir_, &at(), y, x);
        sync();
        kernel_->apply_transpose_in_vector(*alpha_, y, x, Xdir_);
    }
    Mat assemble(MatType type) const override
    {
        if (ip_->statements()) return ip_->assemble_derivative(0, Xdir_, &at(), type);
        sync();
        return kernel_->assemble_in_vector(*alpha_, type, Xdir_);
    }
    // The velocity stencils read the natural data of x (the velocity at walls); with Xdir, on the stencils with
    // exterior values where Xdir has them, those of x are data too. The transpose returns both parts.
    bool reads_boundary_data() const noexcept override { return true; }
    bool reads_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return ip_->has_data_derivative(0); }
    std::string name() const override { return "i_(.) alpha"; }
    // The bilinear scheme's frozen extrusion E(s, omega; w, alpha) and its transpose in the velocity: E reads
    // neither the side nor the weights, so s is Xdir (whose exterior values pick the stencils) or zero.
    std::optional<Expr> lower(const Coefficients& c, const Expr& w) const override
    {
        return lowered(c, w, FrozenExtrusionPart::Value);
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        return lowered(c, y, FrozenExtrusionPart::TransposeInVelocity);
    }

protected:
    PetscObjectState cache_key() const override
    {
        sync();
        return alpha_->state() + (Xdir_ ? Xdir_->state() : 0);
    }

private:
    const Form& at() const noexcept { return dev_ ? dev_->source() : *alpha_; }
    void sync() const
    {
        if (dev_) (void)dev_->get();
    }
    std::optional<Expr> lowered(const Coefficients& c, const Expr& x, FrozenExtrusionPart part) const
    {
        if (dev_ || !ip_->scheme().is_bilinear()) return std::nullopt;
        const Expr* ea = detail::coefficient_expr(c, alpha_);
        if (!ea) return std::nullopt;
        Expr s;
        if (Xdir_) {
            const Expr* eX = detail::coefficient_expr(c, Xdir_);
            if (eX)
                s = *eX;
            else if (Xdir_->has_exterior_values())
                return std::nullopt;
        }
        if (!s) s = Expr::constant(ip_->left()->zeros(), "0");
        NaryPtr E;
        try {
            E = ip_->frozen_extrusion(part);
        } catch (const TypeError&) {
            return std::nullopt;
        }
        std::vector<Expr> in = part == FrozenExtrusionPart::Value ? std::vector<Expr>{s, *ea, x, *ea}
                                                                  : std::vector<Expr>{s, *ea, *ea, x};
        if (!add_carrier_of(*ip_, c, in)) return std::nullopt;
        return (*detail::with_approximate_linear(E, part == FrozenExtrusionPart::Value ? 1u : 2u))(in);
    }

    std::shared_ptr<const InteriorProduct> ip_;
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    const Form* alpha_;
    std::shared_ptr<const Deviation> dev_;
    const Form* Xdir_;
};

// The derivative of i_X alpha in X at Xdir, of the active branch: the upwind
// side of the sign switch held, the derivative of a smooth one and those of
// the limiters' clips included; matrix-free, assembled on request, follows
// Xdir and alpha. (On block stencils at walls the derivative of a
// smooth switch at the face itself only, InteriorKernel::assemble_in_vector().)
class FrozenInVectorOp final : public LinearOperator, public detail::Lowerable {
public:
    // With `dev` (a reference state), alpha is its deviation form, refreshed before use.
    FrozenInVectorOp(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const detail::InteriorKernel> kernel,
                     const Form& Xdir, const Form& alpha, std::shared_ptr<const Deviation> dev = nullptr)
        : ip_(std::move(ip)), kernel_(std::move(kernel)), Xdir_(&Xdir), alpha_(&alpha), dev_(std::move(dev))
    {
    }
    const SpacePtr& domain() const noexcept override { return ip_->left(); }
    const SpacePtr& range() const noexcept override { return ip_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        check_args(x, y);
        if (ip_->statements()) {
            ip_->run_derivative(0, false, Xdir_, &at(), x, y);
            y.clear_data();
            return;
        }
        if (dev_) (void)dev_->get();
        kernel_->apply_in_vector(*alpha_, x, y, Xdir_);
        y.clear_data();
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        if (ip_->statements()) return ip_->run_derivative(0, true, Xdir_, &at(), y, x);
        if (dev_) (void)dev_->get();
        kernel_->apply_transpose_in_vector(*alpha_, y, x, Xdir_);
    }
    // Assembled in the requested type rather than converted: some PETSc
    // versions cannot multiply a matrix converted to a Kokkos type.
    Mat assemble(MatType type) const override
    {
        if (ip_->statements()) return ip_->assemble_derivative(0, Xdir_, &at(), type);
        if (dev_) (void)dev_->get();
        return kernel_->assemble_in_vector(*alpha_, type, Xdir_);
    }
    // The natural data of x (the velocity at walls), and on the stencils with exterior values where Xdir has
    // them, those of x are data; the transpose returns both parts.
    bool reads_boundary_data() const noexcept override { return true; }
    bool reads_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return ip_->has_data_derivative(0); }
    std::string name() const override { return "i_(.) alpha (frozen)"; }
    // With the sign switch, E(Xdir, alpha; w, alpha) plus the derivative of the limiters' clips in Xdir, and the
    // transpose in the velocity (a smooth switch adds the derivative of the switch, which the node does not hold).
    std::optional<Expr> lower(const Coefficients& c, const Expr& w) const override
    {
        return lowered(c, w, FrozenExtrusionPart::Value);
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        return lowered(c, y, FrozenExtrusionPart::TransposeInVelocity);
    }

protected:
    PetscObjectState cache_key() const override
    {
        if (dev_) (void)dev_->get();
        const Form* car = kernel_->carrier();
        return Xdir_->state() + alpha_->state() + (car ? car->state() : 0);
    }

private:
    const Form& at() const noexcept { return dev_ ? dev_->source() : *alpha_; }
    std::optional<Expr> lowered(const Coefficients& c, const Expr& x, FrozenExtrusionPart part) const
    {
        if (dev_) return std::nullopt;
        const auto* e = dynamic_cast<const ExtrusionScheme*>(&ip_->scheme());
        if (!e || e->options().upwind_switch != UpwindSwitch::Sign) return std::nullopt;
        const Expr* eX = detail::coefficient_expr(c, Xdir_);
        const Expr* ea = detail::coefficient_expr(c, alpha_);
        if (!eX || !ea) return std::nullopt;
        NaryPtr E;
        try {
            E = ip_->frozen_extrusion(part);
        } catch (const TypeError&) {
            return std::nullopt;
        }
        std::vector<Expr> in = part == FrozenExtrusionPart::Value ? std::vector<Expr>{*eX, *ea, x, *ea}
                                                                  : std::vector<Expr>{*eX, *ea, *ea, x};
        if (!add_carrier_of(*ip_, c, in)) return std::nullopt;
        // Linearization::Approximate keeps only the operand, as frozen_apply() does.
        const Expr held = (*detail::with_approximate_linear(E, part == FrozenExtrusionPart::Value ? 1u : 2u))(in);
        if (!clips_read_the_side(e->options())) return held;
        // The clips of the product correction read the velocity as E's first input: its derivative in it.
        std::vector<Expr> at = {*eX, *ea, *eX, *ea};
        at.insert(at.end(), in.begin() + 4, in.end());
        const NaryPtr V = ip_->frozen_extrusion(FrozenExtrusionPart::Value);
        const auto D = detail::derivative_node((*V)(at).node(), 0, Linearization::Piecewise,
                                               part != FrozenExtrusionPart::Value, false, true);
        at.push_back(x);
        return detail::combination_with_data({1, 1}, {held, (*D->nary)(at)});
    }
    // Whether the frozen extrusion depends on its first input beyond the upwind side.
    bool clips_read_the_side(const ExtrusionScheme::Options& o) const
    {
        const MixingRatio& r = ip_->mixing_ratio();
        return ip_->statements() && o.velocity_order > 2 &&
               (o.bound != FaceBound::None || r.carrier || (r.volume_form && !ip_->linear_in_form()));
    }

    std::shared_ptr<const InteriorProduct> ip_;
    std::shared_ptr<const detail::InteriorKernel> kernel_;
    const Form *Xdir_, *alpha_;
    std::shared_ptr<const Deviation> dev_;
};

// w -> E(X, alpha; w, alpha): the derivative of i_X alpha in the vector field with the reconstruction held, also the
// smooth switch (InteriorProduct::held_jacobian_left()). A partial application of the frozen extrusion node, so it
// lowers to that node in a graph.
class HeldInVectorOp final : public LinearOperator, public detail::Lowerable {
public:
    HeldInVectorOp(std::shared_ptr<const InteriorProduct> ip, const Form& X, const Form& alpha)
        : ip_(std::move(ip)), E_(ip_->frozen_extrusion()),
          Et_(ip_->frozen_extrusion(FrozenExtrusionPart::TransposeInVelocity)), X_(&X), alpha_(&alpha)
    {
    }
    const SpacePtr& domain() const noexcept override { return ip_->left(); }
    const SpacePtr& range() const noexcept override { return ip_->range(); }
    void apply(const Form& w, Form& y) const override
    {
        check_args(w, y);
        E_->apply(at(w, *alpha_), y);
        y.clear_data();
    }
    void apply_transpose(const Form& y, Form& w) const override
    {
        check_args(w, y);
        Et_->apply(at(*alpha_, y), w);
        w.clear_data();
    }
    Mat assemble(MatType type) const override { return E_->derivative(2, at(*X_, *alpha_))->assemble(type); }
    // The node reads the natural data of w (the velocity at walls); its transpose returns the owned part alone.
    bool reads_boundary_data() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return false; }
    std::string name() const override { return "i_(.) alpha (held switch)"; }
    std::optional<Expr> lower(const Coefficients& c, const Expr& w) const override { return lowered(c, w, false); }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        return lowered(c, y, true);
    }

protected:
    PetscObjectState cache_key() const override
    {
        const Form* car = ip_->mixing_ratio().carrier;
        return X_->state() + alpha_->state() + (car ? car->state() : 0);
    }

private:
    // The inputs (X, alpha; a, b) of the node, with a mixing ratio its carrier.
    std::vector<const Form*> at(const Form& a, const Form& b) const
    {
        std::vector<const Form*> in{X_, alpha_, &a, &b};
        if (const Form* car = ip_->mixing_ratio().carrier) in.push_back(car);
        return in;
    }
    std::optional<Expr> lowered(const Coefficients& c, const Expr& x, bool transposed) const
    {
        const Expr* eX = detail::coefficient_expr(c, X_);
        const Expr* ea = detail::coefficient_expr(c, alpha_);
        if (!eX || !ea) return std::nullopt;
        std::vector<Expr> in{*eX, *ea, transposed ? *ea : x, transposed ? x : *ea};
        if (!add_carrier_of(*ip_, c, in)) return std::nullopt;
        // Linearization::Approximate keeps only the operand, as frozen_apply() does.
        return (*detail::with_approximate_linear(transposed ? Et_ : E_, transposed ? 2u : 1u))(in);
    }

    std::shared_ptr<const InteriorProduct> ip_;
    NaryPtr E_, Et_;
    const Form *X_, *alpha_;
};

// The point of the frozen extrusion node at (X, alpha): E(X, alpha; X, alpha), with a mixing ratio its carrier as
// input 4.
std::vector<const Form*> node_point(const Form& X, const Form& alpha, const Form* carrier)
{
    std::vector<const Form*> x = {&X, &alpha, &X, &alpha};
    if (carrier) x.push_back(carrier);
    return x;
}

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
    if (options.centered_order != 2 && options.centered_order != 4 && options.centered_order != 6)
        throw Error("ExtrusionScheme: centered_order must be 2, 4 or 6");
    if (options.centered_order != 2 && options.reconstruction != Reconstruction::Centered)
        throw Error("ExtrusionScheme: centered_order applies to the centered reconstruction only");
    if (options.centered_order != 2 && options.stencil != ExtrusionStencil::Pencil)
        throw TypeError("ExtrusionScheme: centered reconstructions of order 4 and 6 run on pencil stencils only");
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
        if (teno && r.order != 5 && r.order != 6 && r.order != 8)
            throw Error("ExtrusionScheme: TENO has orders 5, 6 and 8");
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
        if (!weno && r.weights != WenoWeights::Z && r.weights != WenoWeights::JiangShu)
            throw Error("ExtrusionScheme: TENO and the adaptive-order family have their own weights; leave "
                        "ReconstructionOptions::weights at its default");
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
        if (r.linear_weight_high != 0 && !ao)
            throw Error("ExtrusionScheme: linear_weight_high applies to Reconstruction::AdaptiveOrder only");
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
        if (r.bvd && is_family(k) && r.order >= 5 && !r.monotonicity_preserving &&
            resolved_epsilon_scale(k, r, options.stencil) == EpsilonScale::DomainMean)
            throw Error("ExtrusionScheme: bvd after a rule of order 5 or 6 needs EpsilonScale::Fixed or the MP clip "
                        "(the THINC values amplify the oscillations the domain-mean epsilon leaves next to "
                        "discontinuities)");
    }
    return std::shared_ptr<const ExtrusionScheme>(new ExtrusionScheme(options));
}

std::shared_ptr<const ExtrusionScheme> ExtrusionScheme::centered(int velocity_order, int order)
{
    return create(
        {.reconstruction = Reconstruction::Centered, .velocity_order = velocity_order, .centered_order = order});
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
    case Reconstruction::Centered:
        s += "-centered";
        if (options_.centered_order != 2) s += std::to_string(options_.centered_order);
        break;
    case Reconstruction::Upwind: s += "-upwind"; break;
    case Reconstruction::WENO3: s += "-weno3"; break;
    case Reconstruction::WENO5: s += "-weno5"; break;
    case Reconstruction::WENO:
        s += "-weno" + std::to_string(options_.recon.order);
        switch (options_.recon.weights) {
        case WenoWeights::JiangShu: s += "-jiang-shu"; break;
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
        }
        if (options_.recon.z_power != 2) s += "-p" + name_number(options_.recon.z_power);
        if (options_.recon.linear_weight_high != 0) s += "-hi" + name_number(options_.recon.linear_weight_high);
        if (options_.recon.linear_weight_low != 0) s += "-lo" + name_number(options_.recon.linear_weight_low);
        break;
    case Reconstruction::Limited:
        if (options_.stencil != ExtrusionStencil::Pencil) {
            s += "-limited-barth-jespersen";
            break;
        }
        switch (options_.recon.limiter) {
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
        // The epsilon appears when it differs from the rule's automatic choice (EpsilonScale::Auto with the
        // default fixed_epsilon), so a scheme has one name however its epsilon was asked for.
        ReconstructionOptions automatic = options_.recon;
        automatic.epsilon_scale = EpsilonScale::Auto;
        const EpsilonScale want = resolved_epsilon_scale(options_.reconstruction, automatic, options_.stencil);
        const EpsilonScale got = resolved_epsilon_scale(options_.reconstruction, options_.recon, options_.stencil);
        if (got == EpsilonScale::Fixed && (want != EpsilonScale::Fixed || options_.recon.fixed_epsilon != Real(1e-40)))
            s += "-eps" + name_number(options_.recon.fixed_epsilon);
        if (got == EpsilonScale::DomainMean && want == EpsilonScale::Fixed) s += "-dm";
    }
    if (options_.velocity_order != 2) s += "-u" + std::to_string(options_.velocity_order);
    if (options_.reconstruction != Reconstruction::Centered) {
        if (options_.upwind_switch == UpwindSwitch::Tanh) s += "-tanh";
        if (options_.upwind_switch == UpwindSwitch::Algebraic) s += "-algebraic";
    }
    if (options_.bound == FaceBound::Positive) s += "-positive";
    if (options_.bound == FaceBound::Monotone) s += "-monotone";
    if (options_.bound == FaceBound::SmoothExtrema) s += "-monotone-smooth";
    if (options_.ratio_bounds == RatioBounds::Global) s += "-ratio-global";
    if (options_.ratio_bounds == RatioBounds::Relaxed) s += "-ratio-relaxed";
    if (options_.ratio_bounds == RatioBounds::SmoothExtrema) s += "-ratio-smooth";
    if (options_.ratio_neighbourhood == RatioNeighbourhood::Axis) s += "-ratio-axis";
    if (options_.ratio_neighbourhood == RatioNeighbourhood::Block) s += "-ratio-block";
    if (options_.stencil == ExtrusionStencil::Block) s += "-block";
    if (options_.stencil == ExtrusionStencil::Directional) s += "-directional";
    if (options_.stencil == ExtrusionStencil::Sector) s += "-sector";
    if (options_.indicators == IndicatorSpace::Reference) s += "-reference-indicators";
    if (options_.indicators == IndicatorSpace::Physical) s += "-physical-indicators";
    if (options_.geometric_carrier) s += "-geometric";
    return s;
}

bool ExtrusionScheme::supports(VectorRepresentation, const FormType& form, const GridMapping&) const
{
    return form.degree >= 1;
}

bool ExtrusionScheme::is_bilinear() const noexcept { return options_.reconstruction == Reconstruction::Centered; }

bool ExtrusionScheme::is_linear_in_form() const noexcept
{
    // The limits of the product correction (velocity orders above 2) read the form.
    const auto& o = options_;
    return o.reconstruction == Reconstruction::Centered ||
           (o.reconstruction == Reconstruction::Upwind && (o.velocity_order == 2 || o.bound == FaceBound::None));
}

bool ExtrusionScheme::is_differentiable_in_form() const noexcept
{
    const auto& o = options_;
    if (is_linear_in_form()) return true;
    if (o.bound != FaceBound::None) return false;
    if (!is_family(o.reconstruction)) return false; // presets (domain-mean scale) and limiters
    const auto& r = o.recon;
    // The MP clip and the THINC-BVD selection pick branches.
    if (resolved_epsilon_scale(o.reconstruction, r, o.stencil) != EpsilonScale::Fixed || r.monotonicity_preserving ||
        r.bvd)
        return false;
    if (o.reconstruction == Reconstruction::TENO)
        return r.teno_cutoff_kind == TenoCutoff::Smooth && !r.adaptive_cutoff;
    return true;
}

int ExtrusionScheme::stencil_width() const noexcept
{
    int recon = 1;
    if (options_.reconstruction == Reconstruction::Centered) recon = options_.centered_order / 2;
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
    if (options_.bound == FaceBound::SmoothExtrema) recon = std::max(recon, 2);          // the edges beyond the face's
    if (options_.ratio_bounds == RatioBounds::SmoothExtrema) recon = std::max(recon, 3); // two cells beyond the face's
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
    walls_ = detail::has_data_cells(*form_space_);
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
    if (e && e->options().bound == FaceBound::SmoothExtrema && (t.degree != 1 || mixing_ratio_.active()))
        throw TypeError("InteriorProduct: FaceBound::SmoothExtrema keeps the smooth extrema of a 0-form f in L_X f = "
                        "i_X df: it needs a 1-form without a mixing ratio, not " + to_string(t));
    // The volume form as the carrier of a mixing ratio takes the path of the geometric carrier.
    const bool geometric = (e && e->options().geometric_carrier) || mixing_ratio_.volume_form;
    const int velocity = rep == VectorRepresentation::Flux ? detail::VelocityFlux : detail::VelocityVector;
    auto kernel = std::make_shared<detail::InteriorKernel>(detail::make_interior_kernel(
        *vector_space_, *form_space_, *range_, velocity, recon_kind(*scheme_),
        !e ? Real(1)
        : is_family(e->options().reconstruction) &&
                resolved_epsilon_scale(e->options().reconstruction, e->options().recon, e->options().stencil) ==
                    EpsilonScale::Fixed
            ? e->options().recon.fixed_epsilon
            : e->options().weno_epsilon,
        e ? e->options().velocity_order : 2, e ? upwind_switch_kind(e->options().upwind_switch) : detail::UpwindSign,
        e ? e->options().switch_width : Real(0),
        !e || e->options().stencil == ExtrusionStencil::Pencil      ? 0
        : e->options().stencil == ExtrusionStencil::Block       ? 1
        : e->options().stencil == ExtrusionStencil::Directional ? 2
                                                                  : 3,
        !e                                                       ? 0
        : e->options().reconstruction == Reconstruction::Centered ? e->options().centered_order
                                                                   : e->options().recon.order,
        e ? weight_params(e->options().reconstruction, e->options().recon, e->options().indicators,
                          e->options().stencil)
          : detail::WeightParams{},
        geometric));
    if (e) {
        const ExtrusionOptions& o = e->options();
        detail::IxLimiter lim;
        // The carrier of a mixing ratio is a density: the bounds of either sign are that of a density there.
        const bool carried = mixing_ratio_.carrier || mixing_ratio_.volume_form;
        switch (o.bound) {
        case FaceBound::None: lim.bound = detail::BoundNone; break;
        case FaceBound::Positive: lim.bound = detail::BoundPositive; break;
        case FaceBound::Monotone: lim.bound = carried ? detail::BoundPositive : detail::BoundMonotone; break;
        case FaceBound::SmoothExtrema: lim.bound = detail::BoundSmooth; break;
        }
        lim.kappa = o.bound_kappa;
        switch (o.ratio_bounds) {
        case RatioBounds::Local: lim.ratio = detail::RatioLocal; break;
        case RatioBounds::Global: lim.ratio = detail::RatioGlobal; break;
        case RatioBounds::Relaxed: lim.ratio = detail::RatioRelaxed; break;
        case RatioBounds::SmoothExtrema: lim.ratio = detail::RatioSmooth; break;
        }
        lim.lo = mixing_ratio_.lower;
        lim.hi = mixing_ratio_.upper;
        switch (o.ratio_neighbourhood) {
        case RatioNeighbourhood::Axis: lim.near = detail::NeighboursAxis; break;
        case RatioNeighbourhood::Star: lim.near = detail::NeighboursStar; break;
        case RatioNeighbourhood::Block: lim.near = detail::NeighboursBlock; break;
        }
        lim.unit = mixing_ratio_.volume_form;
        lim.c = o.ratio_band;
        lim.relax = o.ratio_relaxation;
        // Limiters with a reference read it in the kernel: FaceBound with an offset reference, the bounds of the
        // density itself (the volume form as the carrier), finite bounds of a ratio reference. Otherwise a ratio reference reads the carrier itself (two passes of the plain
        // scheme), not through the limiter.
        limited_reference_ = reference_.form && (reference_.carrier ? bounded(mixing_ratio_)
                                                                    : o.bound != FaceBound::None || mixing_ratio_.volume_form);
        lim.carrier = reference_.carrier && !limited_reference_ ? nullptr : mixing_ratio_.carrier;
        kernel->set_limiter(lim);
    }
    // An offset reference in one pass: the kernel adds the reference's face values (one per face: n-forms) to
    // the reconstruction of the deviation. The face values are densities in the kernel's measures, so on a
    // mapped geometry only with the geometric carrier (physical densities on both sides).
    const bool mapped = stag::reference_geometry(M.geometry()) != nullptr;
    bool cut = false;
    if (form_space_->cells().complex != Complex::Primal) {
        DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
        DECLIB_PETSC(DMStagGetBoundaryTypes(form_space_->dm(), &bt[0], &bt[1], &bt[2]));
        for (int a = 0; a < n; ++a) cut = cut || bt[a] != DM_BOUNDARY_PERIODIC;
    }
    const bool single_pass = e && reference_.form && !reference_.carrier && reference_.single_pass &&
                             e->options().stencil == ExtrusionStencil::Pencil && t.degree == n &&
                             t.bundle.kind() == BundleKind::Scalar && !cut && (!mapped || geometric) &&
                             // Supplied faces scale the transport of the unit density face by face, after the
                             // product correction of velocity orders above 2: keep that composition.
                             (reference_.face == ReferenceFace::Centered || e->options().velocity_order == 2);
    kernel_reference_ = limited_reference_ || single_pass;
    if (kernel_reference_) {
        // (Below degree n the kernel takes the face values itself: a target has one along each of its axes.)
        if (t.degree == n)
            faces_ = std::make_shared<const detail::ReferenceFaces>(reference_, form_space_, range_, !reference_.carrier,
                                                                    geometric);
        detail::IxReference r;
        r.kind = reference_.carrier ? detail::RefRatio : detail::RefOffset;
        r.form = reference_.form;
        r.carrier = reference_.carrier;
        if (faces_) r.faces = [f = faces_]() -> const Form& { return f->get(); };
        kernel->set_reference(std::move(r));
        kernel_ = std::move(kernel);
        return;
    }
    kernel_ = std::move(kernel);
    if (reference_.form && !reference_.carrier) {
        // The reference's face values: the centered reconstruction on pencils, with the scheme's velocity
        // interpolation, so that both parts sum to one set of face values (with supplied faces, the transport
        // of the unit density, scaled by them).
        ExtrusionOptions o;
        o.centered_order = reference_.face_order;
        o.velocity_order = e ? e->options().velocity_order : 2;
        o.geometric_carrier = geometric;
        reference_product_ = create(vector_space_, form_space_, ExtrusionScheme::create(o));
    }
    if (reference_.form && (reference_.carrier || reference_.face == ReferenceFace::Supplied))
        faces_ = std::make_shared<const detail::ReferenceFaces>(reference_, form_space_, range_, false, geometric);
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
    if (mixing_ratio.carrier && mixing_ratio.volume_form)
        throw TypeError("InteriorProduct: a mixing ratio has one carrier: a form (MixingRatio::carrier) or the volume "
                        "form (MixingRatio::volume())");
    if (mixing_ratio.active()) {
        const FormType& t = form_space->type();
        const int n = form_space->manifold().dimension();
        if (t.degree != n || t.orientation != Orientation::Twisted || t.bundle.kind() != BundleKind::Scalar)
            throw TypeError("InteriorProduct: a mixing ratio needs twisted scalar n-forms, not " + to_string(t));
        if (mixing_ratio.carrier && (!mixing_ratio.carrier->space().same_type_as(*form_space) ||
                                     &mixing_ratio.carrier->space().manifold() != &form_space->manifold()))
            throw TypeError("InteriorProduct: the carrier of a mixing ratio must be in the space of the form, " +
                            to_string(t));
        const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme.get());
        if (!e || e->options().reconstruction == Reconstruction::Centered)
            throw TypeError("InteriorProduct: a mixing ratio needs an upwind-biased ExtrusionScheme (any but the centered one)");
        if (!(mixing_ratio.lower <= mixing_ratio.upper))
            throw Error("InteriorProduct: the bounds of a mixing ratio must satisfy lower <= upper");
        if (detail::has_cut_cells(*form_space)) {
            const FormType& x = vector_space->type();
            if (x.degree != n - 1 || x.orientation != Orientation::Twisted || x.bundle.kind() != BundleKind::Scalar)
                throw TypeError("InteriorProduct: a mixing ratio of forms hosted on the dual complex of a grid with a "
                                "non-periodic axis (cut cells) needs the vector field as a flux, a twisted scalar "
                                "(n-1)-form, not " + to_string(x));
            // The plain product, for its spaces and its scheme, and the graph that gives the values.
            std::shared_ptr<InteriorProduct> ik(
                new InteriorProduct(std::move(vector_space), std::move(form_space), std::move(scheme), MixingRatio{}));
            ik->mixing_ratio_ = mixing_ratio;
            ik->limit_cut_cells();
            return ik;
        }
    }
    return std::shared_ptr<const InteriorProduct>(
        new InteriorProduct(std::move(vector_space), std::move(form_space), std::move(scheme), mixing_ratio));
}

Expr InteriorProduct::limited_flux(const Expr& X, const Expr& alpha, const Expr& carrier) const
{
    const auto walls = detail::wall_fluxes(form_space_, *scheme_);
    const bool picard = !scheme_->is_linear_in_form();
    if (!mixing_ratio_.active() && detail::positive_with_reference(*scheme_, reference_))
        return detail::positive_fluxes(X, alpha, scheme_, walls, picard, reference_).flux;
    return detail::ratio_limited_fluxes(X, alpha, carrier, mixing_ratio_, scheme_, walls, picard, reference_).flux;
}

void InteriorProduct::limit_cut_cells()
{
    const Expr X = Expr::argument(vector_space_, "X"), alpha = Expr::argument(form_space_, "alpha");
    const Expr mu = mixing_ratio_.carrier ? Expr::parameter(*mixing_ratio_.carrier, "carrier") : Expr();
    limited_ = ComposedOperator::create(limited_flux(X, alpha, mu), {X, alpha}, name());
}

OpPtr InteriorProduct::limited_jacobian(int s, const Form& X, const Form& alpha, Linearization kind) const
{
    require(X, vector_space_, name(), "vector field");
    require(alpha, form_space_, name(), "form");
    return limited_->jacobian({&X, &alpha}, s, kind);
}

std::shared_ptr<const InteriorProduct> InteriorProduct::create(SpacePtr vector_space, SpacePtr form_space,
                                                               std::shared_ptr<const InteriorScheme> scheme,
                                                               ReferenceState reference)
{
    if (reference.form && reference.carrier)
        throw TypeError("InteriorProduct: a ratio reference (ReferenceState::carrier) needs a MixingRatio; use the "
                        "overload with both");
    return create(std::move(vector_space), std::move(form_space), std::move(scheme), MixingRatio{}, reference);
}

std::shared_ptr<const InteriorProduct> InteriorProduct::create(SpacePtr vector_space, SpacePtr form_space,
                                                               std::shared_ptr<const InteriorScheme> scheme,
                                                               MixingRatio mixing_ratio, ReferenceState reference)
{
    return build(std::move(vector_space), std::move(form_space), std::move(scheme), mixing_ratio, reference, true);
}

std::shared_ptr<const InteriorProduct>
InteriorProduct::create_for_derivative(SpacePtr vector_space, SpacePtr form_space,
                                       std::shared_ptr<const InteriorScheme> scheme, ReferenceState reference)
{
    return build(std::move(vector_space), std::move(form_space), std::move(scheme), MixingRatio{}, reference, false);
}

std::shared_ptr<const InteriorProduct> InteriorProduct::build(SpacePtr vector_space, SpacePtr form_space,
                                                              std::shared_ptr<const InteriorScheme> scheme,
                                                              MixingRatio mixing_ratio, ReferenceState reference,
                                                              bool limit_walls)
{
    if (!vector_space || !form_space || !scheme) throw Error("InteriorProduct: null argument");
    if (!reference.form)
        return create(std::move(vector_space), std::move(form_space), std::move(scheme), mixing_ratio);
    if (mixing_ratio.volume_form && (mixing_ratio.carrier || reference.carrier))
        throw TypeError("InteriorProduct: the volume form as the carrier of a mixing ratio (MixingRatio::volume()) "
                        "bounds the density itself: it takes an offset reference (no ReferenceState::carrier) and no "
                        "MixingRatio::carrier");
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme.get());
    if (!e) throw TypeError("InteriorProduct: a reference state needs an ExtrusionScheme, not " + scheme->name());
    const auto in_space = [&](const Form& f) {
        return f.space().same_type_as(*form_space) && &f.space().manifold() == &form_space->manifold();
    };
    if (!in_space(*reference.form))
        throw TypeError("InteriorProduct: the reference state must be in the space of the form, " +
                        to_string(form_space->type()));
    if (reference.form->has_boundary_values())
        throw TypeError("InteriorProduct: a reference state with natural boundary data is not supported");
    const FormType& t = form_space->type();
    const int n = form_space->manifold().dimension();
    bool open = false;
    {
        DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
        DECLIB_PETSC(DMStagGetBoundaryTypes(form_space->dm(), &bt[0], &bt[1], &bt[2]));
        for (int a = 0; a < n; ++a)
            if (bt[a] != DM_BOUNDARY_PERIODIC) open = true;
    }
    const bool cut = form_space->cells().complex != Complex::Primal && open;
    if (mixing_ratio.volume_form) {
        if (t.degree != n || t.orientation != Orientation::Twisted || t.bundle.kind() != BundleKind::Scalar)
            throw TypeError("InteriorProduct: a mixing ratio needs twisted scalar n-forms, not " + to_string(t));
        if (e->options().reconstruction == Reconstruction::Centered)
            throw TypeError("InteriorProduct: a mixing ratio needs an upwind-biased ExtrusionScheme (any but the centered one)");
        if (!(mixing_ratio.lower <= mixing_ratio.upper))
            throw Error("InteriorProduct: the bounds of a mixing ratio must satisfy lower <= upper");
    } else if (reference.carrier) {
        if (!mixing_ratio.carrier)
            throw TypeError("InteriorProduct: a ratio reference (ReferenceState::carrier) needs a MixingRatio");
        if (!in_space(*reference.carrier))
            throw TypeError("InteriorProduct: the carrier of a ratio reference must be in the space of the form, " +
                            to_string(t));
        if (reference.carrier->has_boundary_values())
            throw TypeError("InteriorProduct: a reference carrier with natural boundary data is not supported");
        if (bounded(mixing_ratio)) {
            if (e->options().reconstruction == Reconstruction::Centered)
                throw TypeError("InteriorProduct: bounds of a ratio reference need an upwind-biased reconstruction "
                                "(any but the centered one)");
            if (!(mixing_ratio.lower <= mixing_ratio.upper))
                throw Error("InteriorProduct: the bounds of a mixing ratio must satisfy lower <= upper");
        } else if (e->options().bound != FaceBound::None) {
            throw TypeError("InteriorProduct: with a ratio reference a FaceBound bounds the carrier's face values, "
                            "which only matters with bounds of the ratio; set MixingRatio::lower or upper (lower = 0 "
                            "keeps the form nonnegative) or leave the FaceBound out");
        }
        // The checks of a mixing ratio other than its scheme (any ExtrusionScheme here, the centered one too).
        if (t.degree != n || t.orientation != Orientation::Twisted || t.bundle.kind() != BundleKind::Scalar)
            throw TypeError("InteriorProduct: a mixing ratio needs twisted scalar n-forms, not " + to_string(t));
        if (!in_space(*mixing_ratio.carrier))
            throw TypeError("InteriorProduct: the carrier of a mixing ratio must be in the space of the form, " +
                            to_string(t));
    } else if (mixing_ratio.carrier) {
        throw TypeError("InteriorProduct: a mixing ratio with an offset reference is not supported; set "
                        "ReferenceState::carrier for a ratio reference");
    } else if (e->options().bound != FaceBound::None && t.degree < n && open && reference.face_order != 2 &&
               e->options().stencil != ExtrusionStencil::Pencil) {
        throw TypeError("InteriorProduct: a FaceBound with a reference state on block stencils of a grid with a "
                        "non-periodic axis takes centered reference faces of order 2 on forms below degree n, not " +
                        std::to_string(reference.face_order));
    }
    // The volume form as the carrier takes the path of the geometric carrier.
    const bool geometric = e->options().geometric_carrier || mixing_ratio.volume_form;
    if (!reference.carrier && e->options().bound != FaceBound::None && t.degree == n && !geometric &&
        stag::reference_geometry(form_space->manifold().geometry()))
        throw TypeError("InteriorProduct: a FaceBound with an offset reference on a mapped geometry bounds physical "
                        "densities; it needs ExtrusionOptions::geometric_carrier");
    // Nonnegative densities and bounded ratios in cells cut by walls: the limited flux as a graph, whose fluxes through
    // the walls are bounded too. Other forms have no such fluxes; the kernel bounds their face values.
    const bool density = t.degree == n && t.orientation == Orientation::Twisted && t.bundle.kind() == BundleKind::Scalar;
    const bool limited_in_cut_cells =
        limit_walls && cut && density &&
        (reference.carrier ? bounded(mixing_ratio) : mixing_ratio.volume_form || e->options().bound == FaceBound::Positive);
    if (limited_in_cut_cells) {
        const FormType& x = vector_space->type();
        if (x.degree != n - 1 || x.orientation != Orientation::Twisted || x.bundle.kind() != BundleKind::Scalar)
            throw TypeError("InteriorProduct: limiters with a reference state on densities in cells cut by walls (forms "
                            "hosted on the dual complex of a grid with a non-periodic axis) need the vector field as a "
                            "flux, a twisted scalar (n-1)-form, not " + to_string(x));
    }
    if (reference.face == ReferenceFace::Supplied) {
        if (t.degree != n)
            throw TypeError("InteriorProduct: supplied reference face values are for n-forms only, not " +
                            to_string(t) + "; use ReferenceFace::Centered");
        if (!reference.face_values)
            throw TypeError("InteriorProduct: ReferenceFace::Supplied needs ReferenceState::face_values");
        const SpacePtr range = form_space->manifold().space(FormType{t.degree - 1, t.orientation, t.bundle});
        if (!reference.face_values->space().same_type_as(*range) ||
            &reference.face_values->space().manifold() != &form_space->manifold())
            throw TypeError("InteriorProduct: the supplied face values must be in the range space, " +
                            to_string(range->type()));
        if (!reference.carrier && stag::reference_geometry(form_space->manifold().geometry()) && !geometric)
            throw TypeError("InteriorProduct: supplied face values of an offset reference on a mapped geometry are "
                            "physical face densities; they need ExtrusionOptions::geometric_carrier");
    } else if (reference.face_values) {
        throw TypeError("InteriorProduct: face values are read with ReferenceFace::Supplied only");
    }
    if (reference.face_order != 2 && reference.face_order != 4 && reference.face_order != 6)
        throw TypeError("InteriorProduct: the reference face order must be 2, 4 or 6");
    if (reference.face_order != 2 && reference.face == ReferenceFace::Supplied)
        throw TypeError("InteriorProduct: ReferenceState::face_order applies to ReferenceFace::Centered only");
    if (form_space->manifold().topology().stencil_width() < reference.face_order / 2)
        throw TypeError("InteriorProduct: centered reference faces of order " + std::to_string(reference.face_order) +
                        " need a stencil width of at least " + std::to_string(reference.face_order / 2) +
                        "; create the topology with a wider stencil_width");
    if (limited_in_cut_cells) {
        // As without a reference: the plain product, and the graph that gives the values.
        std::shared_ptr<InteriorProduct> ik(
            new InteriorProduct(std::move(vector_space), std::move(form_space), std::move(scheme), MixingRatio{}));
        ik->mixing_ratio_ = mixing_ratio;
        ik->reference_ = reference;
        ik->limit_cut_cells();
        return ik;
    }
    return std::shared_ptr<const InteriorProduct>(new InteriorProduct(
        std::move(vector_space), std::move(form_space), std::move(scheme), mixing_ratio, reference));
}

const MixingRatio& InteriorProduct::mixing_ratio() const noexcept { return mixing_ratio_; }

const ReferenceState& InteriorProduct::reference() const noexcept { return reference_; }

VectorRepresentation InteriorProduct::representation() const noexcept { return representation_; }

// The upwind face values are linear in the form, but for the limits of their product correction and with a reference.
bool InteriorProduct::linear_in_form() const noexcept
{
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    if (kernel_ && e && e->options().reconstruction == Reconstruction::Upwind) return !kernel_->limits_faces();
    return scheme_->is_linear_in_form();
}

bool InteriorProduct::is_linear_in_left() const noexcept { return scheme_->is_bilinear(); }

bool InteriorProduct::is_linear_in_right() const noexcept
{
    return linear_in_form() && !reference_.form && !limited_;
}

OpPtr InteriorProduct::approximate_jacobian_right(const Form& a, const Form& b) const { return linearization(a, b); }

bool InteriorProduct::has_exact_jacobian_right() const noexcept
{
    // A limiter that reads the reference limits the upwind reconstruction too.
    if (limited_reference_ || limited_) return false;
    // A mixing ratio limits the face ratio; with an unbounded ratio reference the deviation is reconstructed
    // on its own (the carrier's part does not depend on the form).
    return linear_in_form() ||
           (scheme_->is_differentiable_in_form() && (!limits_ratio() || reference_.carrier)) ||
           epsilon_chain();
}

bool InteriorProduct::has_dense_jacobian_right() const noexcept
{
    if (limited_) return limited_->has_dense_jacobian();
    return epsilon_chain() || (statements() && reads_domain_mean());
}

namespace {

// True if the weights of the scheme are smooth in the form with the epsilon held fixed: the WENO3 and WENO5
// presets (Jiang and Shu weights) and the family without the MP clip, THINC-BVD or a face bound (TENO with the
// smooth cutoff and no adaptive one).
bool smooth_with_fixed_epsilon(const ExtrusionOptions& o)
{
    if (o.bound != FaceBound::None) return false;
    if (o.reconstruction == Reconstruction::WENO3 || o.reconstruction == Reconstruction::WENO5) return true;
    if (!is_family(o.reconstruction)) return false;
    const auto& r = o.recon;
    if (r.monotonicity_preserving || r.bvd) return false;
    if (o.reconstruction == Reconstruction::TENO)
        return r.teno_cutoff_kind == TenoCutoff::Smooth && !r.adaptive_cutoff;
    return true;
}

} // namespace

bool InteriorProduct::epsilon_chain() const noexcept
{
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    if (!e || !smooth_with_fixed_epsilon(e->options()) || !reads_domain_mean()) return false;
    return statements() && !limited_reference_ && (!limits_ratio() || reference_.carrier);
}

bool InteriorProduct::reads_domain_mean() const noexcept
{
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    if (!e || linear_in_form()) return false;
    const auto& o = e->options();
    return (kernel_ ? kernel_->reads_epsilon() : o.reconstruction != Reconstruction::Limited) &&
           resolved_epsilon_scale(o.reconstruction, o.recon, o.stencil) == EpsilonScale::DomainMean;
}

OpPtr InteriorProduct::exact_jacobian_right(const Form& X, const Form& alpha) const
{
    if (!has_exact_jacobian_right())
        throw TypeError(name() + "::exact_jacobian_right: the scheme is not differentiable in the form; use "
                                 "derivative_in_form() for the derivative of the active branch, or linearization()");
    // linearization(), not fix_left(): it reads cut dual cells as alpha's exterior values set them.
    if (is_linear_in_right()) return linearization(X, alpha);
    return derivative_in_form(X, alpha);
}

OpPtr InteriorProduct::derivative_in_form(const Form& X, const Form& alpha) const
{
    require(X, vector_space_, name(), "vector field");
    require(alpha, form_space_, name(), "form");
    if (limited_) return limited_jacobian(1, X, alpha, Linearization::Piecewise);
    // (A limiter that reads the reference limits the upwind reconstruction too.)
    if (linear_in_form() && !limited_reference_) return linearization(X, alpha);
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    if (!e) throw TypeError(name() + "::derivative_in_form: needs an extrusion scheme");
    auto self = std::static_pointer_cast<const InteriorProduct>(shared_from_this());
    if (statements()) return std::make_shared<const InFormOp>(self, kernel_, X, &alpha, &alpha, nullptr, true);
    if (block_bound() && reference_.form)
        throw TypeError(name() + "::derivative_in_form: face bounds on block stencils need no reference state");
    if (limited_reference_ && mixing_ratio_.active())
        throw TypeError(name() + "::derivative_in_form: limited ratios with a reference state are not supported on block "
                                 "stencils next to walls");
    if ((limits_ratio() && !reference_.carrier) || block_bound()) {
        // The frozen extrusion node of the limiter (with the carrier of a mixing ratio): the derivatives in the
        // weights and in the form.
        const NaryPtr E = frozen_extrusion();
        if (!E->has_piecewise_derivative(1))
            throw TypeError(name() + "::derivative_in_form: no derivative of the limiter (an epsilon scaled by the "
                                     "domain mean of the data)");
        const auto x = node_point(X, alpha, mixing_ratio_.carrier);
        return E->piecewise_derivative(1, x) + E->derivative(3, x);
    }
    if (reference_.form) {
        auto dev = std::make_shared<const Deviation>(alpha, reference_, mixing_ratio_.carrier);
        const Form* w = &dev->form();
        return std::make_shared<const InFormOp>(self, kernel_, X, w, w, dev, true);
    }
    return std::make_shared<const InFormOp>(self, kernel_, X, &alpha, &alpha, nullptr, true);
}

NaryPtr InteriorProduct::frozen_extrusion(FrozenExtrusionPart part) const
{
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    if (!e) throw TypeError(name() + "::frozen_extrusion: needs an extrusion scheme");
    if (reference_.form) throw TypeError(name() + "::frozen_extrusion: reference states are not supported");
    if (limited_)
        throw TypeError(name() + "::frozen_extrusion: a mixing ratio on cells that walls cut is not supported");
    return extrusion_node(part);
}

NaryPtr InteriorProduct::extrusion_node(FrozenExtrusionPart part) const
{
    const ExtrusionOptions& o = dynamic_cast<const ExtrusionScheme&>(*scheme_).options();
    // The statements carry the chain rule through an epsilon scaled by the domain mean of the data; the block
    // kernel at walls holds it fixed, which is not the derivative of any branch.
    const bool reads_epsilon = o.reconstruction != Reconstruction::Limited && o.reconstruction != Reconstruction::Upwind;
    const bool domain_mean =
        reads_epsilon && resolved_epsilon_scale(o.reconstruction, o.recon, o.stencil) == EpsilonScale::DomainMean;
    const bool bound = o.bound != FaceBound::None && !scheme_->is_bilinear();
    if (limits_ratio() || block_bound()) {
        // The limiters (a mixing ratio, the carrier as input 4; a face bound on block stencils), whose
        // derivatives in s (the clips of the product correction, under the sign switch), omega and the carrier
        // are those of the active branch.
        detail::FrozenExtrusionTraits t;
        t.side_piecewise = statements() || o.upwind_switch == UpwindSwitch::Sign;
        t.weights_piecewise = statements() || !domain_mean;
        t.epsilon_chain = statements() && domain_mean;
        return detail::make_limited_extrusion(std::static_pointer_cast<const InteriorProduct>(shared_from_this()),
                                              kernel_, part, t, mixing_ratio_.carrier != nullptr);
    }
    detail::FrozenExtrusionTraits t;
    t.reads_side = !scheme_->is_bilinear();
    // (A limiter that reads the reference limits the upwind reconstruction too.)
    t.reads_weights = !linear_in_form() || limited_reference_;
    // The sign switch picks a side (zero is the active-branch derivative), except where a face bound's clip of the
    // product correction reads the side velocities; the block kernel at walls has no derivative of a smooth
    // switch.
    t.side_piecewise = o.upwind_switch == UpwindSwitch::Sign || statements();
    t.side_exact = o.upwind_switch != UpwindSwitch::Sign && statements() && !bound;
    t.side_clip = bound && t.side_piecewise;
    t.epsilon_chain = statements() && domain_mean;
    t.weights_exact = !limited_reference_ && (scheme_->is_differentiable_in_form() || epsilon_chain());
    t.weights_piecewise = statements() || !domain_mean;
    return detail::make_frozen_extrusion(std::static_pointer_cast<const InteriorProduct>(shared_from_this()), kernel_,
                                         part, t);
}

Expr InteriorProduct::transpose_in_velocity(const Expr& X, const Expr& alpha, const Expr& c, bool approximate) const
{
    // The approximation keeps the part linear in the form (input 2).
    const auto transposed = [&](const InteriorProduct& ip, const Expr& a) {
        std::vector<Expr> in{X, a, a, c};
        if (ip.mixing_ratio_.carrier) in.push_back(Expr::parameter(*ip.mixing_ratio_.carrier, "carrier"));
        const Expr t = (*detail::with_approximate_linear(ip.extrusion_node(FrozenExtrusionPart::TransposeInVelocity), 1u))(in);
        return approximate ? t.linearized(Linearization::Approximate) : t;
    };
    if (!dynamic_cast<const ExtrusionScheme*>(scheme_.get()))
        throw TypeError(name() + ": the transpose in the vector field needs an extrusion scheme");
    if (limited_ || reference_.carrier)
        throw TypeError(name() + ": no transpose in the vector field with a ratio reference or limits in cut cells");
    if (!reference_.form) return transposed(*this, alpha);
    const Expr ref = Expr::parameter(*reference_.form, "reference");
    const Expr deviation = detail::combination_with_data({1, -1}, {alpha, ref});
    if (kernel_reference_) {
        if (!statements())
            throw TypeError(name() + ": no transpose in the vector field on block stencils next to walls with a "
                                     "limiter that reads a reference state");
        return transposed(*this, deviation);
    }
    // The deviation's part and the reference's: its centered transport, or that of the unit density times the
    // supplied face values.
    const auto plain = create(vector_space_, form_space_, scheme_);
    const NaryPtr E = reference_product_->extrusion_node(FrozenExtrusionPart::TransposeInVelocity);
    Expr held = ref, covector = c;
    if (faces_) {
        auto unit = std::make_shared<Form>(faces_->unit()->copy());
        held = Expr::parameter(std::shared_ptr<const Form>(std::move(unit)), "unit density");
        covector = valuewise::multiply(c, Expr::parameter(*reference_.face_values, "face values"));
    }
    return transposed(*plain, deviation) + (*E)({X, held, held, covector});
}

Expr InteriorProduct::with_carrier(const Expr& X, const Expr& alpha, const Expr& carrier) const
{
    if (!mixing_ratio_.carrier) throw TypeError(name() + "::with_carrier: needs a mixing ratio whose carrier is a form");
    if (limited_ && reference_.form) throw TypeError(name() + "::with_carrier: reference states are not supported");
    if (limited_) return limited_flux(X, alpha, carrier);
    return (*frozen_extrusion())({X, alpha, X, alpha, carrier});
}

namespace {

// The inputs of the frozen extrusion node E(s, omega; w, beta) that argument a of i_X alpha = E(X, alpha; X,
// alpha) fills: X in s and w, alpha in omega and beta.
constexpr int filled_inputs[2][2] = {{0, 2}, {1, 3}};

// The node reads no exterior values of w and beta: the second derivatives in pairs with X are those of the
// interior product only where X and alpha carry none.
void require_no_data(const Form& X, const Form& alpha, const char* what)
{
    if (X.has_exterior_values() || alpha.has_exterior_values())
        throw TypeError(std::string("interior product::") + what +
                        ": second derivatives in the vector field need forms without exterior values");
}

} // namespace

bool InteriorProduct::has_second_derivative(int s, int t) const noexcept
{
    if (s < 0 || s > 1 || t < 0 || t > 1) return false;
    if (limited_) {
        const DerivativeQuality q = limited_->derivative_quality(2);
        return q == DerivativeQuality::Exact || q == DerivativeQuality::Piecewise;
    }
    if (scheme_->is_bilinear() && !reference_.form) return BilinearOperator::has_second_derivative(s, t);
    if (statements()) return true;
    try {
        const NaryPtr E = frozen_extrusion();
        for (int i : filled_inputs[s])
            for (int j : filled_inputs[t])
                if (!E->has_second_derivative(i, j)) return false;
        return true;
    } catch (...) {
        return false; // face bounds, reference states, mixing ratios
    }
}

void InteriorProduct::apply_second_derivative(int s, int t, const Form& X, const Form& alpha, const Form& v,
                                              const Form& u, Form& y) const
{
    if (!has_second_derivative(s, t))
        throw TypeError(name() + "::apply_second_derivative: no second derivative in arguments " + std::to_string(s) +
                        " and " + std::to_string(t));
    if (limited_) {
        const Form no_x = vector_space_->zeros(), no_a = form_space_->zeros();
        const auto along = [&](int i, const Form& f) {
            return i == 0 ? std::vector<const Form*>{&f, &no_a} : std::vector<const Form*>{&no_x, &f};
        };
        limited_->apply_second_derivative({&X, &alpha}, along(s, v), along(t, u), std::vector<Form*>{&y}, Linearization::Piecewise);
        y.clear_data();
        return;
    }
    if (scheme_->is_bilinear() && !reference_.form) {
        BilinearOperator::apply_second_derivative(s, t, X, alpha, v, u, y);
        return;
    }
    if (statements()) {
        run_second_derivative(s, t, false, X, alpha, v, u, y);
        y.clear_data();
        return;
    }
    if (s == 1 && t == 1 && !limits_ratio() && !block_bound()) {
        // The Hessian of the face densities in alpha (with its exterior values) applied to v, as weights for u.
        if (is_linear_in_right()) y.fill(0);
        else kernel_->apply_frozen(X, &alpha, u, y, alpha.has_exterior_values(), {6, nullptr, &v});
        return;
    }
    require_no_data(X, alpha, "apply_second_derivative");
    const NaryPtr E = frozen_extrusion();
    const std::vector<const Form*> x = node_point(X, alpha, mixing_ratio_.carrier);
    y.fill(0);
    Form term = range()->zeros();
    for (int i : filled_inputs[s])
        for (int j : filled_inputs[t]) {
            if (!E->depends_on(i) || !E->depends_on(j) || (i == j && i >= 2)) continue;
            E->apply_second_derivative(i, j, x, v, u, term);
            y.axpy(1, term);
        }
}

void InteriorProduct::apply_second_derivative_transpose(int s, int t, const Form& X, const Form& alpha,
                                                        const Form& v, const Form& w, Form& z) const
{
    if (!has_second_derivative(s, t))
        throw TypeError(name() + "::apply_second_derivative_transpose: no second derivative in arguments " +
                        std::to_string(s) + " and " + std::to_string(t));
    if (limited_) {
        const Form no_x = vector_space_->zeros(), no_a = form_space_->zeros();
        const std::vector<const Form*> along = s == 0 ? std::vector<const Form*>{&v, &no_a} : std::vector<const Form*>{&no_x, &v};
        limited_->apply_second_derivative_transpose({&X, &alpha}, along, std::vector<const Form*>{&w},
                                                    t == 0 ? std::vector<Form*>{&z, nullptr} : std::vector<Form*>{nullptr, &z},
                                                    Linearization::Piecewise);
        return;
    }
    if (scheme_->is_bilinear() && !reference_.form) {
        BilinearOperator::apply_second_derivative_transpose(s, t, X, alpha, v, w, z);
        return;
    }
    if (statements()) {
        run_second_derivative(s, t, true, X, alpha, v, w, z);
        return;
    }
    if (s == 1 && t == 1 && !limits_ratio() && !block_bound()) {
        if (is_linear_in_right()) z.fill(0);
        else kernel_->apply_transpose_in_form(X, &alpha, w, z, alpha.has_exterior_values(), nullptr, {6, nullptr, &v});
        return;
    }
    require_no_data(X, alpha, "apply_second_derivative_transpose");
    const NaryPtr E = frozen_extrusion();
    const std::vector<const Form*> x = node_point(X, alpha, mixing_ratio_.carrier);
    z.fill(0);
    Form term = (t == 0 ? left() : right())->zeros();
    for (int i : filled_inputs[s])
        for (int j : filled_inputs[t]) {
            if (!E->depends_on(i) || !E->depends_on(j) || (i == j && i >= 2)) continue;
            E->apply_second_derivative_transpose(i, j, x, v, w, term);
            z.axpy(1, term);
        }
}

// True if a mixing ratio limits the face values. With the volume form as the carrier the upwind reconstruction is
// the plain one (its face ratios need no limiter), but for a product correction.
bool InteriorProduct::limits_ratio() const noexcept
{
    return mixing_ratio_.carrier || (mixing_ratio_.volume_form && !linear_in_form());
}

bool InteriorProduct::block_bound() const noexcept
{
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    return e && !scheme_->is_bilinear() && e->options().bound != FaceBound::None &&
           e->options().stencil != ExtrusionStencil::Pencil;
}

// True if the frozen extrusion node of a limiter (a mixing ratio, or a face bound on block stencils; without a
// reference state) has the derivative of the active branch in input s.
bool InteriorProduct::limited_derivative(int s) const noexcept
{
    if (reference_.form || !(limits_ratio() || block_bound())) return false;
    try {
        return frozen_extrusion()->has_piecewise_derivative(s);
    } catch (...) {
        return false;
    }
}

bool InteriorProduct::has_piecewise_jacobian_right() const noexcept
{
    if (limited_) return true;
    if (has_exact_jacobian_right() || statements()) return true;
    if ((limits_ratio() && !reference_.carrier) || block_bound()) return limited_derivative(1);
    if (limited_reference_ && mixing_ratio_.active()) return false;
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    // The block kernel at walls holds an epsilon scaled by the domain mean of the data fixed: not the derivative
    // of any branch.
    return e && !reads_domain_mean();
}

OpPtr InteriorProduct::piecewise_jacobian_right(const Form& X, const Form& alpha) const
{
    if (has_exact_jacobian_right()) return exact_jacobian_right(X, alpha);
    if (!has_piecewise_jacobian_right())
        throw TypeError(name() + "::piecewise_jacobian_right: block stencils next to walls have no derivative of the "
                                 "active branch with a limiter that reads a reference state or an epsilon scaled by "
                                 "the domain mean of the data");
    return derivative_in_form(X, alpha);
}

bool InteriorProduct::has_exact_jacobian_left() const noexcept
{
    if (limited_) return false;
    if (scheme_->is_bilinear()) return true;
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    if (!e) return false;
    const auto& o = e->options();
    return statements() && o.upwind_switch != UpwindSwitch::Sign && o.bound == FaceBound::None && !limits_ratio();
}

OpPtr InteriorProduct::exact_jacobian_left(const Form& X, const Form& alpha) const
{
    if (scheme_->is_bilinear()) return fix_right_at(alpha, &X);
    if (!has_exact_jacobian_left())
        throw TypeError(name() + "::exact_jacobian_left: the derivative in the vector field is exact only for "
                                 "bilinear schemes and smooth upwind switches (no face bound or mixing ratio, and "
                                 "no block stencils next to walls); use piecewise_jacobian_left() or "
                                 "approximate_jacobian_left()");
    return approximate_jacobian_left(X, alpha);
}

bool InteriorProduct::has_piecewise_jacobian_left() const noexcept
{
    if (limited_) return true;
    if (has_exact_jacobian_left() || statements()) return true;
    // A mixing ratio: the frozen extrusion node's derivatives in s (the clips of the product correction under the
    // sign switch) and w.
    if (limits_ratio() || block_bound()) return limited_derivative(0);
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    if (!e) return false;
    return !reference_.form && e->options().upwind_switch == UpwindSwitch::Sign;
}

OpPtr InteriorProduct::piecewise_jacobian_left(const Form& X, const Form& alpha) const
{
    if (limited_) return limited_jacobian(0, X, alpha, Linearization::Piecewise);
    if (has_exact_jacobian_left()) return exact_jacobian_left(X, alpha);
    if (!has_piecewise_jacobian_left())
        throw TypeError(name() + "::piecewise_jacobian_left: on block stencils next to walls the derivative in "
                                 "the vector field is only approximate with a smooth switch or a reference state");
    if (!statements() && (limits_ratio() || block_bound())) {
        const NaryPtr E = frozen_extrusion();
        const auto x = node_point(X, alpha, mixing_ratio_.carrier);
        return E->piecewise_derivative(0, x) + E->derivative(2, x);
    }
    return approximate_jacobian_left(X, alpha);
}

OpPtr InteriorProduct::approximate_jacobian_left(const Form& X, const Form& alpha) const
{
    if (limited_) return limited_jacobian(0, X, alpha, Linearization::Approximate);
    if (scheme_->is_bilinear()) return fix_right_at(alpha, &X);
    require(X, vector_space_, name(), "vector field");
    require(alpha, form_space_, name(), "form");
    auto self = std::static_pointer_cast<const InteriorProduct>(shared_from_this());
    if (!reference_.form || statements()) return std::make_shared<const FrozenInVectorOp>(self, kernel_, X, alpha);
    // The frozen reconstruction of the deviation plus the reference's part: the centered transport of the
    // reference, the supplied face values times that of the unit density, or the face ratio times the
    // carrier's frozen transport. With a limiter that reads the reference the frozen face values hold both.
    auto dev = std::make_shared<const Deviation>(alpha, reference_, mixing_ratio_.carrier);
    const OpPtr frozen = std::make_shared<const FrozenInVectorOp>(self, kernel_, X, dev->form(), dev);
    if (kernel_reference_) return frozen;
    OpPtr ref;
    if (reference_.carrier)
        ref = std::make_shared<const FaceScaledOp>(
            std::make_shared<const FrozenInVectorOp>(self, kernel_, X, *mixing_ratio_.carrier), faces_);
    else if (faces_)
        ref = std::make_shared<const FaceScaledOp>(
            reference_product_->fix_right_at(*faces_->unit(), &X), faces_);
    else
        ref = reference_product_->fix_right_at(*reference_.form, &X);
    return frozen + ref;
}

OpPtr InteriorProduct::held_jacobian_left(const Form& X, const Form& alpha) const
{
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme_.get());
    if (scheme_->is_bilinear() || !e || e->options().upwind_switch == UpwindSwitch::Sign)
        return approximate_jacobian_left(X, alpha);
    if (limited_)
        throw TypeError(name() + "::held_jacobian_left: a mixing ratio on cells that walls cut needs UpwindSwitch::Sign");
    require(X, vector_space_, name(), "vector field");
    require(alpha, form_space_, name(), "form");
    return std::make_shared<const HeldInVectorOp>(
        std::static_pointer_cast<const InteriorProduct>(shared_from_this()), X, alpha);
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
    if (limited_) {
        limited_->apply({&X, &alpha}, out);
        out.clear_data();
        return;
    }
    if (!statements() && !kernel_->on_blocks()) throw Error(name() + ": no statements: " + no_statements_);
    if (statements()) {
        if (reference_.form)
            check_exterior_values(alpha, *reference_.form, reference_.carrier, mixing_ratio_.carrier);
        apply_statements(X, alpha, out);
        out.clear_data();
        return;
    }
    if (!reference_.form) {
        kernel_->apply(X, alpha, out);
        return;
    }
    if (!deviation_) {
        deviation_ = std::make_unique<Form>(form_space_->zeros());
        shift_ = std::make_unique<Form>(range_->zeros());
    }
    deviation_into(alpha, *reference_.form, *deviation_, reference_.carrier, mixing_ratio_.carrier);
    kernel_->apply(X, *deviation_, out);
    if (kernel_reference_) return;
    if (reference_.carrier)
        kernel_->apply(X, *mixing_ratio_.carrier, *shift_);
    else
        reference_product_->apply(X, faces_ ? *faces_->unit() : *reference_.form, *shift_);
    if (faces_) DECLIB_PETSC(VecPointwiseMult(shift_->global_vec(), shift_->global_vec(), faces_->get().global_vec()));
    out.axpy(1, *shift_);
}

const std::shared_ptr<const detail::ExtrusionStatements>& InteriorProduct::statements() const noexcept
{
    // The values are those of the graph limited_, not of the kernel.
    if (!statements_known_ && limited_) statements_known_ = true;
    if (!statements_known_) {
        statements_known_ = true;
        try {
            auto E = std::make_shared<const detail::ExtrusionStatements>(
                *this, kernel_, limits_ratio() && mixing_ratio_.carrier != nullptr, lowered_faces());
            if (E->lowers(no_statements_)) statements_ = std::move(E);
        } catch (const std::exception& err) {
            no_statements_ = err.what();
        }
        if (!statements_) kernel_->explain_missing_statements(name() + ": no statements: " + no_statements_);
    }
    return statements_;
}

void InteriorProduct::run_derivative(int s, bool transpose, const Form* X, const Form* alpha, const Form& v,
                                     Form& y) const
{
    using Part = detail::OwnStatements::Part;
    if (transpose && !reads_data(s)) y.clear_data();
    own_statements().run([this] { return detail::own_node(*this); }, transpose ? Part::Adjoint : Part::Tangent, s,
                         Linearization::Piecewise, {X, alpha, &v}, y);
}

Mat InteriorProduct::assemble_derivative(int s, const Form* X, const Form* alpha, MatType type) const
{
    const auto node = [this] { return detail::own_node(*this); };
    std::string why;
    if (!own_statements().has_matrix(node, s, Linearization::Piecewise, why)) return nullptr;
    return own_statements().assemble(node, s, Linearization::Piecewise, {X, alpha}, type);
}

Mat InteriorProduct::assemble_exterior(const Form* X, const Form* alpha, const detail::StencilOp& S,
                                       const FormSpace& from, MatType type) const
{
    if (!exterior_matrix_)
        exterior_matrix_ = std::make_shared<const detail::ExteriorMatrix>(
            *detail::derivative_node(detail::own_node(*this), 1, Linearization::Piecewise, false), 2, S, from);
    return exterior_matrix_->assemble({X, alpha, nullptr}, type);
}

void InteriorProduct::run_second_derivative(int s, int t, bool transpose, const Form& X, const Form& alpha,
                                            const Form& v, const Form& u, Form& y) const
{
    using Part = detail::OwnStatements::Part;
    if (transpose && !reads_data(t)) y.clear_data();
    auto& own = tangent_statements_[static_cast<std::size_t>(s)];
    if (!own) own = std::make_shared<detail::OwnStatements>();
    own->run([this, s] { return detail::derivative_node(detail::own_node(*this), s, Linearization::Piecewise, false); },
             transpose ? Part::Adjoint : Part::Tangent, t, Linearization::Piecewise, {&X, &alpha, &v, &u}, y);
}

bool InteriorProduct::stores_adjoint_partials(int s) const
{
    (void)s;
    return kernel_->weighted_blocks();
}

// The face values of ReferenceFaces: supplied, or the centered ones of the reference over those of its carrier (a
// ratio reference) or of the unit density (an offset one; below degree n the centered ones as they are, on the
// reference grid like the kernel's densities), computed in the statements.
detail::IxLowerFaces InteriorProduct::lowered_faces() const
{
    detail::IxLowerFaces f;
    if (!reference_.form) return f;
    if (reference_.face == ReferenceFace::Supplied) {
        f.supplied = reference_.face_values;
        return f;
    }
    f.num = reference_.form;
    f.den = reference_.carrier ? reference_.carrier : (faces_ ? faces_->unit() : nullptr);
    f.order = reference_.face_order;
    return f;
}

bool InteriorProduct::lower(ir::NodeBuilder& b) const
{
    if (!kernel_) return false;
    std::string why;
    if (limited_) return ir::lower_subgraph(b, *limited_, &why) || b.refuse(why);
    if (!reference_.form) return kernel_->lower(b, why) || b.refuse(why);
    // With a reference state, the passes of apply(): the kernel on the deviation (which reads the reference
    // and its face values in one pass), plus the reference's part where the kernel does not add it.
    detail::IxLowering L;
    detail::IxLowerDensity dev;
    if (reference_.carrier) {
        dev.ratio_num = reference_.form;
        dev.ratio_den = reference_.carrier;
        dev.ratio_mul = mixing_ratio_.carrier;
    } else {
        dev.minus = reference_.form;
    }
    L.faces = lowered_faces();
    L.passes.push_back(detail::IxLowerPass{kernel_.get(), dev, false});
    if (!kernel_reference_) {
        if (reference_.carrier) {
            // The face ratios times the transport of the carrier.
            L.passes.push_back(detail::IxLowerPass{kernel_.get(), detail::IxLowerDensity{mixing_ratio_.carrier}, true});
        } else if (faces_) {
            // Supplied faces times the transport of the unit density.
            L.passes.push_back(
                detail::IxLowerPass{reference_product_->kernel_.get(), detail::IxLowerDensity{faces_->unit()}, true});
        } else {
            // The reference's centered transport.
            L.passes.push_back(
                detail::IxLowerPass{reference_product_->kernel_.get(), detail::IxLowerDensity{reference_.form}, false});
        }
    }
    return detail::InteriorKernel::lower_passes(b, L, why) || b.refuse(why);
}

std::string InteriorProduct::name() const
{
    std::string s = "InteriorProduct(" + scheme_->name();
    if (mixing_ratio_.carrier) s += ", mixing ratio";
    if (mixing_ratio_.volume_form) s += ", volume carrier";
    if (reference_.form) s += reference_.carrier ? ", ratio reference" : ", reference";
    if (reference_.form && reference_.face == ReferenceFace::Supplied) s += " (supplied faces)";
    if (reference_.form && reference_.face_order != 2) s += " (faces of order " + std::to_string(reference_.face_order) + ")";
    return s + ")";
}

OpPtr InteriorProduct::fix_left(const Form& X) const
{
    if (!linear_in_form() || limited_)
        throw TypeError(name() + ": the scheme is not linear in the form; use linearization(X, alpha)");
    if (reference_.form)
        throw TypeError(name() + ": with a reference state the map is affine in the form; use linearization(X, alpha)");
    require(X, vector_space_, name(), "vector field");
    return std::make_shared<const InFormOp>(std::static_pointer_cast<const InteriorProduct>(shared_from_this()),
                                            kernel_, X, nullptr);
}

OpPtr InteriorProduct::fix_right(const Form& alpha) const { return fix_right_at(alpha, nullptr); }

OpPtr InteriorProduct::fix_right_at(const Form& alpha, const Form* X) const
{
    if (!scheme_->is_bilinear()) throw TypeError(name() + ": the scheme is not linear in the vector field");
    require(alpha, form_space_, name(), "form");
    // At a vector field with exterior values: the velocity on the stencils that read them (those of the
    // direction are data), as apply() samples it.
    const Form* at = X && X->has_exterior_values() ? X : nullptr;
    auto self = std::static_pointer_cast<const InteriorProduct>(shared_from_this());
    if (statements()) return std::make_shared<const InVectorOp>(self, kernel_, alpha, nullptr, at);
    if (kernel_reference_) {
        // The kernel adds the reference's face values to those of the deviation.
        auto dev = std::make_shared<const Deviation>(alpha, reference_, mixing_ratio_.carrier);
        return std::make_shared<const InVectorOp>(self, kernel_, dev->form(), dev, at);
    }
    if (!reference_.form) return std::make_shared<const InVectorOp>(self, kernel_, alpha, nullptr, at);
    if (!faces_) {
        // The deviation's part plus the reference's centered transport (with its own face order).
        auto dev = std::make_shared<const Deviation>(alpha, reference_, mixing_ratio_.carrier);
        return std::make_shared<const InVectorOp>(self, kernel_, dev->form(), dev, at) +
               reference_product_->fix_right_at(*reference_.form, at);
    }
    // The centered scheme with a ratio reference or supplied faces: the deviation's part plus the face values
    // times the transport of the carrier (ratio) or of the unit density (supplied offset).
    auto dev = std::make_shared<const Deviation>(alpha, reference_, mixing_ratio_.carrier);
    const OpPtr w = std::make_shared<const InVectorOp>(self, kernel_, dev->form(), dev, at);
    const OpPtr ref = std::make_shared<const FaceScaledOp>(
        reference_.carrier
            ? OpPtr(std::make_shared<const InVectorOp>(self, kernel_, *mixing_ratio_.carrier, nullptr, at))
            : reference_product_->fix_right_at(*faces_->unit(), at),
        faces_);
    return w + ref;
}

bool InteriorProduct::has_data_derivative(int) const noexcept
{
    if (limited_) return limited_->has_data_derivative();
    // The block kernel at walls reads owned values only.
    return dynamic_cast<const ExtrusionScheme*>(scheme_.get()) && statements();
}

OpPtr InteriorProduct::linearization(const Form& X, const Form& alpha) const
{
    require(X, vector_space_, name(), "vector field");
    require(alpha, form_space_, name(), "form");
    if (limited_) return limited_jacobian(1, X, alpha, Linearization::Approximate);
    auto self = std::static_pointer_cast<const InteriorProduct>(shared_from_this());
    if (reference_.form) {
        auto dev = std::make_shared<const Deviation>(alpha, reference_, mixing_ratio_.carrier);
        const Form* w = &dev->form();
        // A limiter that reads the reference makes even the upwind reconstruction nonlinear. A kernel that reads
        // it adds its face values in a plain apply, so the linear part is the frozen one there too.
        const bool linear = linear_in_form() && !kernel_reference_;
        return std::make_shared<const InFormOp>(self, kernel_, X, linear ? nullptr : w, w, dev);
    }
    if (linear_in_form()) return std::make_shared<const InFormOp>(self, kernel_, X, nullptr, &alpha);
    return std::make_shared<const InFormOp>(self, kernel_, X, &alpha, &alpha);
}

Form InteriorProduct::linearization_lift(const Form& X, const Form& alpha) const
{
    Form out = range_->zeros();
    apply(X, alpha, out);
    Form lin = range_->zeros();
    // The linear part in the owned values: the operator reads the exterior values of its input as data.
    Form a = alpha.copy();
    a.clear_data();
    linearization(X, alpha)->apply(a, lin);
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
