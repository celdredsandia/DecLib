// The frozen extrusion node E(s, omega; w, beta) of an interior product and its two transposes, with their
// derivatives in every input (see InteriorProduct::frozen_extrusion()).

#include "operators/frozen_extrusion.hpp"
#include "operators/node_helpers.hpp"

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <petscmat.h>

#include "declib/core/error.hpp"
#include "detail/coloring.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "operators/extrusion_statements.hpp"
#include "stag/interior.hpp"

namespace declib::detail {

namespace {

using Inputs = std::vector<const Form*>;

// The statements of a part of the frozen extrusion node E(s, omega; w, beta; rho) (InteriorKernel::lower_passes()
// with the inputs (s, w, omega, beta) apart, and a mixing ratio's carrier rho as input 4 if `carrier`). The
// transposes are the gather-form adjoints of the value in its linear input, as Transposed::lower() forms them: the
// value lowered with the transpose's output field in the place of that input and its covector input as output.
// Not the transposes of nonlinear block weights, whose gather form recomputes the blocks of every face that
// reads a cell (megabytes of code).
bool lower_frozen_part(const InteriorKernel& k, FrozenExtrusionPart part, ir::NodeBuilder& b, bool carrier = false)
{
    if (b.inputs() != (carrier ? 5 : 4)) return false;
    std::string why;
    IxLowering L;
    L.passes.push_back(IxLowerPass{&k, {}, false});
    L.inputs = IxLowerInputs{0, 2, 1, 3, carrier ? 4 : -1};
    if (part == FrozenExtrusionPart::Value) return InteriorKernel::lower_passes(b, L, why) || b.refuse(why);
    if (k.weighted_blocks()) return b.refuse("the adjoints of nonlinear block weights are too large");
    if (!k.periodic()) return b.refuse("the transposes at walls are not lowered yet");
    ir::Program& p = b.program();
    const int x = b.output(), y = b.input(3);
    // TransposeInVelocity: inputs (s, omega, beta, y), the vector field w in the output's place;
    // TransposeInForm: inputs (s, omega, w, y), the form beta in the output's place.
    const bool velocity = part == FrozenExtrusionPart::TransposeInVelocity;
    std::vector<int> in = {b.input(0), b.input(1), velocity ? x : b.input(2), velocity ? b.input(2) : x};
    if (carrier) in.push_back(b.input(4));
    ir::NodeBuilder fb(p, in, y);
    if (!InteriorKernel::lower_passes(fb, L, why)) return b.refuse(why);
    const auto st = ir::adjoint_statements(p, fb.statements(), x, y, x);
    if (ir::size(p, st) > ir::max_derivative_nodes) return b.refuse("the adjoint has too many nodes");
    if (!ir::reads_fit(p, st, why)) return b.refuse(why);
    for (const auto& r : fb.reductions()) b.reduce(r);
    for (const auto& t : st) b.add(t);
    return true;
}

// A derivative of the node at a point it holds by reference: its action, transpose and (where the kernel has
// one) assembled matrix as functions of the point.
class AtPoint final : public LinearOperator {
public:
    using Map = std::function<void(const Inputs&, const Form&, Form&)>;
    using Assemble = std::function<Mat(const Inputs&, MatType)>;
    using Pattern = std::function<std::shared_ptr<_p_Mat>()>;
    AtPoint(SpacePtr d, SpacePtr r, Inputs x, Map apply, Map transpose, Assemble assemble, Assemble assemble_t,
            std::string name, Pattern pattern = {})
        : d_(std::move(d)), r_(std::move(r)), x_(std::move(x)), apply_(std::move(apply)),
          transpose_(std::move(transpose)), assemble_(std::move(assemble)), assemble_t_(std::move(assemble_t)),
          name_(std::move(name)), pattern_(std::move(pattern))
    {
    }
    const SpacePtr& domain() const noexcept override { return d_; }
    const SpacePtr& range() const noexcept override { return r_; }
    void apply(const Form& x, Form& y) const override { apply_(x_, x, y); }
    void apply_transpose(const Form& y, Form& x) const override { transpose_(x_, y, x); }
    Mat assemble(MatType type) const override
    {
        if (assemble_)
            if (Mat A = assemble_(x_, type)) return A;
        if (assemble_t_) {
            Mat t = assemble_t_(x_, type), A;
            DECLIB_PETSC(MatTranspose(t, MAT_INITIAL_MATRIX, &A));
            MatDestroy(&t);
            return A;
        }
        // By coloring in the node's dependency pattern (one application per color), checked on a probe; else
        // column by column.
        if (pattern_) {
            if (const auto P = pattern_()) {
                Mat M = assemble_in_pattern(*this, P.get(), type);
                if (acts_as(*this, M)) return M;
                MatDestroy(&M);
            }
        }
        return LinearOperator::assemble(type);
    }
    Mat assemble_transpose(MatType type) const override
    {
        if (assemble_t_) return assemble_t_(x_, type);
        return LinearOperator::assemble_transpose(type);
    }
    PetscObjectState cache_key() const override
    {
        PetscObjectState k = 0;
        for (const Form* f : x_) k += f->state();
        return k;
    }
    std::string name() const override { return name_; }

private:
    SpacePtr d_, r_;
    Inputs x_;
    Map apply_, transpose_;
    Assemble assemble_, assemble_t_;
    std::string name_;
    Pattern pattern_;
};

// The dependency patterns of the frozen extrusion nodes of one interior product i_X alpha, for assembling the
// derivatives the kernel has no matrix for by coloring: the rows of its range read the vector field (Pv) and
// the form (Pf) on the stencils of either upwind side, and every derivative of a part reads its inputs and
// writes its output through those rows (Psi = <y, E> is a sum over them). The pattern of a map from an input
// of kind `in` to an output of kind `out` is P_out^T P_in, with P_range the identity. Structural only: formed
// once, at positive probes with both signs of the velocity.
enum class Kind { Vector, Form, Range };

class Patterns {
public:
    using MatPtr = std::shared_ptr<_p_Mat>;
    Patterns(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const InteriorKernel> k)
        : ip_(std::move(ip)), k_(std::move(k))
    {
    }
    // The pattern of the map from `in` to `out` (out x in), or null where the kernel cannot form it.
    MatPtr map(Kind in, Kind out) const
    {
        const auto key = static_cast<std::size_t>(3 * static_cast<int>(in) + static_cast<int>(out));
        if (tried_[key]) return maps_[key];
        tried_[key] = true;
        try {
            if (out == Kind::Range) {
                maps_[key] = range_on(in);
            } else {
                const MatPtr po = range_on(out);
                if (!po) return nullptr;
                Mat P = nullptr;
                if (in == Kind::Range) {
                    DECLIB_PETSC(MatTranspose(po.get(), MAT_INITIAL_MATRIX, &P));
                } else {
                    const MatPtr pi = range_on(in);
                    if (!pi) return nullptr;
                    DECLIB_PETSC(MatTransposeMatMult(po.get(), pi.get(), MAT_INITIAL_MATRIX, PETSC_DEFAULT, &P));
                }
                maps_[key] = own(P);
            }
        } catch (const std::exception&) {
            maps_[key] = nullptr;
        }
        return maps_[key];
    }

private:
    static MatPtr own(Mat M)
    {
        return MatPtr(M, [](Mat m) { MatDestroy(&m); });
    }
    // Pv or Pf (range x input), the union of both upwind sides; the identity is never needed as a factor.
    MatPtr range_on(Kind k) const
    {
        if (k == Kind::Range) return nullptr;
        const auto i = static_cast<std::size_t>(k);
        if (tried_on_[i]) return on_[i];
        tried_on_[i] = true;
        const Form a = positive_probe(ip_->right(), 41), xp = positive_probe(ip_->left(), 43);
        Form xm = xp.copy();
        xm.scale(-1);
        Mat A = nullptr, B = nullptr;
        if (k == Kind::Vector) {
            A = k_->assemble_in_vector(a, MATAIJ, &xp);
            B = k_->assemble_in_vector(a, MATAIJ, &xm);
        } else {
            A = k_->assemble_in_form(xp, &a, MATAIJ, false, {}, &xp);
            B = k_->assemble_in_form(xp, &a, MATAIJ, false, {}, &xm);
        }
        PetscErrorCode ierr = MatAXPY(A, 2, B, DIFFERENT_NONZERO_PATTERN);
        MatDestroy(&B);
        // The cells off the pencils that the bounds of a mixing ratio read.
        if (!ierr && k == Kind::Form)
            if (Mat N = k_->neighbour_pattern(MATAIJ)) {
                ierr = MatAXPY(A, 1, N, DIFFERENT_NONZERO_PATTERN);
                MatDestroy(&N);
            }
        if (ierr) {
            MatDestroy(&A);
            DECLIB_PETSC(ierr);
        }
        on_[i] = own(A);
        return on_[i];
    }

    std::shared_ptr<const InteriorProduct> ip_;
    std::shared_ptr<const InteriorKernel> k_;
    mutable std::array<MatPtr, 9> maps_;
    mutable std::array<bool, 9> tried_{};
    mutable std::array<MatPtr, 2> on_;
    mutable std::array<bool, 2> tried_on_{};
};

// Input indices: 0 the side s, 1 the weights omega, 2 and 3 the two linear inputs a and b of the part:
//   Value                E(s, omega; w, beta)        (a, b) = (w, beta)  in the range
//   TransposeInVelocity  A(beta)^T y                 (a, b) = (beta, y)  in the vector space
//   TransposeInForm      (beta -> E(.; w, beta))^T y (a, b) = (w, y)     in the form space
// The three kernel operations, with Xdir = s and alpha_ref = omega:
//   F(w, beta; m)  = E with the weights m        (range)
//   Tb(w, y; m)    = its transpose in beta       (form space)
//   Tw(beta, y; m) = its transpose in w          (vector space)
// m is 0 (the weights), or the derivative of the weights contracted with a form (IxWeights 2) or applied to
// one (IxWeights 3).
class FrozenExtrusion final : public NaryOperator {
public:
    FrozenExtrusion(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const InteriorKernel> k,
                    FrozenExtrusionPart part, FrozenExtrusionTraits traits,
                    std::shared_ptr<const Patterns> patterns = nullptr)
        : ip_(std::move(ip)), k_(std::move(k)), part_(part), t_(traits),
          pat_(patterns ? std::move(patterns) : std::make_shared<const Patterns>(ip_, k_))
    {
        const SpacePtr &V = ip_->left(), &F = ip_->right(), &R = ip_->range();
        switch (part_) {
        case FrozenExtrusionPart::Value: in_ = {V, F, V, F}, out_ = R; break;
        case FrozenExtrusionPart::TransposeInVelocity: in_ = {V, F, F, R}, out_ = V; break;
        case FrozenExtrusionPart::TransposeInForm: in_ = {V, F, V, R}, out_ = F; break;
        }
    }

    int num_inputs() const noexcept override { return 4; }
    const SpacePtr& input(int s) const override { return in_.at(static_cast<std::size_t>(s)); }
    const SpacePtr& range() const noexcept override { return out_; }
    std::string name() const override
    {
        switch (part_) {
        case FrozenExtrusionPart::Value: return "frozen extrusion";
        case FrozenExtrusionPart::TransposeInVelocity: return "frozen extrusion^T (velocity)";
        case FrozenExtrusionPart::TransposeInForm: return "frozen extrusion^T (form)";
        }
        return "frozen extrusion";
    }

    void apply(const Inputs& x, Form& y) const override
    {
        switch (part_) {
        case FrozenExtrusionPart::Value: F(x, *x[2], *x[3], {}, y); break;
        case FrozenExtrusionPart::TransposeInVelocity: Tw(x, *x[2], *x[3], {}, y); break;
        case FrozenExtrusionPart::TransposeInForm: Tb(x, *x[2], *x[3], {}, y); break;
        }
    }

    bool is_linear_in(int s) const noexcept override { return s >= 2 || !depends_on(s); }
    bool depends_on(int s) const noexcept override
    {
        if (s == 0) return t_.reads_side;
        if (s == 1) return t_.reads_weights;
        return true;
    }
    // Exterior values: those of s set the side and the velocity stencils, those of omega the weights and the
    // layout of the cells; those of the linear inputs are data there (w's on the stencils of s, beta's in the
    // layout of omega), and the transposes write the exterior part of their covector. The derivatives carry them
    // where the interior product's do (pencils without a mixing ratio, reference state or face bound). On a
    // periodic grid there are none.
    bool reads_data(int s) const noexcept override
    {
        return !k_->periodic() && !(part_ != FrozenExtrusionPart::Value && s == 3) && (s >= 2 || depends_on(s));
    }
    bool writes_data() const noexcept override { return !k_->periodic() && part_ != FrozenExtrusionPart::Value; }
    bool has_data_derivative(int) const noexcept override { return ip_->has_data_derivative(0); }
    bool has_exact_derivative(int s) const noexcept override
    {
        if (s == 0) return !t_.reads_side || t_.side_exact;
        if (s == 1) return !t_.reads_weights || t_.weights_exact;
        return true;
    }
    bool has_piecewise_derivative(int s) const noexcept override
    {
        if (s == 0) return !t_.reads_side || t_.side_exact || t_.side_piecewise;
        if (s == 1) return !t_.reads_weights || t_.weights_exact || t_.weights_piecewise;
        return true;
    }
    // The approximation freezes the side and the weights (a Picard linearization), as the linearizations of
    // the interior product do.
    bool has_approximate_derivative(int s) const noexcept override
    {
        if (s >= 2) return (t_.approximate_linear >> (s - 2)) & 1u;
        return !depends_on(s);
    }

    // The statements of the part (lower_frozen_part()).
    bool lower(ir::NodeBuilder& b) const override { return lower_frozen_part(*k_, part_, b); }
    bool lowers_adjoint(int) const override { return !k_->weighted_blocks(); }
    // The derivatives of the transposes of a face bound are too large to compile: they stay the node's.
    bool lowers_derivative(int) const override
    {
        return part_ == FrozenExtrusionPart::Value || !k_->limits_faces();
    }
    OpPtr derivative(int s, const Inputs& x) const override
    {
        if (s == 0) {
            if (t_.reads_side && side_active()) return side_derivative(x);
            if (t_.reads_side && !t_.side_piecewise)
                throw TypeError(name() + ": no derivative in the upwind side (a smooth switch on a block stencil or "
                                         "with a face bound)");
            return std::make_shared<const ZeroMap>(in_[0], out_);
        }
        if (s == 1) {
            if (!t_.reads_weights) return std::make_shared<const ZeroMap>(in_[1], out_);
            if (!t_.weights_exact && !t_.weights_piecewise)
                throw TypeError(name() + ": no derivative in the reconstruction weights (block stencils, an "
                                         "epsilon scaled by the domain mean of the data)");
            return weight_derivative(x);
        }
        return linear_derivative(s, x);
    }

    OpPtr piecewise_derivative(int s, const Inputs& x) const override
    {
        if (!has_piecewise_derivative(s))
            throw TypeError(name() + ": no derivative of the active branch in input " + std::to_string(s));
        return derivative(s, x);
    }

    OpPtr approximate_derivative(int s, const Inputs& x) const override
    {
        if (s < 2 && depends_on(s)) throw TypeError(name() + ": the approximation freezes input " + std::to_string(s));
        return derivative(s, x);
    }

    bool has_second_derivative(int s, int t) const noexcept override
    {
        if (s > t) std::swap(s, t);
        if (!depends_on(s) || !depends_on(t)) return true;
        const bool weights = t_.weights_exact || t_.weights_piecewise;
        // Zero with the sign switch (the side is piecewise constant) unless a face bound's clip reads s; with a
        // smooth switch or the clip the second derivative of the switch or the clip in (s, s), the derivative of
        // the weights in (s, omega), and bilinear in the linear inputs.
        if (s == 0) return (t_.side_piecewise && !t_.side_clip) || (side_active() && (t != 1 || weights));
        // (omega, omega): the second derivative of the weights; (omega, linear input): the first.
        if (s == 1) return weights;
        return true; // (2, 3): bilinear; (2, 2), (3, 3): zero
    }

    void apply_second_derivative(int s, int t, const Inputs& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        check_second(s, t, "apply_second_derivative");
        if (!depends_on(s) || !depends_on(t) || (s == t && s >= 2) || (s == 0 && t == 0 && !side_active())) {
            y.fill(0);
            return;
        }
        const Form &a = *x[2], &b = *x[3];
        if (s == 1 && t == 1) {
            // The second derivative of the weights along (v, u), M5: d2lam[v, u].
            const IxWeights m{5, &u, &v};
            switch (part_) {
            case FrozenExtrusionPart::Value: F(x, a, b, m, y); break;
            case FrozenExtrusionPart::TransposeInVelocity: Tw(x, a, b, m, y); break;
            case FrozenExtrusionPart::TransposeInForm: Tb(x, a, b, m, y); break;
            }
            return;
        }
        if (s == 0 && t == 0) {
            // theta'' Du[v] Du[u] (lam_left - lam_right).
            second_side(x, a, b, v, {SideSecond::InSide, &u, nullptr}, y);
            return;
        }
        if ((s == 0 && t == 1) || (s == 1 && t == 0)) {
            if (!side_active()) {
                y.fill(0);
                return;
            }
            // theta' Du[sd] (dlam_left - dlam_right)[o].
            const Form& sd = s == 0 ? v : u;
            const Form& o = s == 0 ? u : v;
            second_side(x, a, b, sd, {SideSecond::AlongWeights, nullptr, &o}, y);
            return;
        }
        if (s == 0 || t == 0) {
            if (!side_active()) {
                y.fill(0);
                return;
            }
            // sd the direction in s, l in the linear input r.
            const Form& sd = s == 0 ? v : u;
            const Form& l = s == 0 ? u : v;
            const int r = s == 0 ? t : s;
            switch (part_) {
            case FrozenExtrusionPart::Value:
                if (r == 2) side(x, Side::Forward, &l, &b, nullptr, &sd, y);
                else side(x, Side::Forward, &a, &l, nullptr, &sd, y);
                break;
            case FrozenExtrusionPart::TransposeInVelocity:
                if (r == 2) side(x, Side::TransposeVelocity, nullptr, &l, &b, &sd, y);
                else side(x, Side::TransposeVelocity, nullptr, &a, &l, &sd, y);
                break;
            case FrozenExtrusionPart::TransposeInForm:
                if (r == 2) side(x, Side::TransposeForm, &l, nullptr, &b, &sd, y);
                else side(x, Side::TransposeForm, &a, nullptr, &l, &sd, y);
                break;
            }
            return;
        }
        if (s >= 2 && t >= 2) {
            NaryOperator::apply_second_derivative(s, t, x, v, u, y);
            return;
        }
        // One of them is omega: o the direction in omega, l in the linear input r.
        const bool first = s == 1;
        const Form& o = first ? v : u;
        const Form& l = first ? u : v;
        const int r = first ? t : s;
        switch (part_) {
        case FrozenExtrusionPart::Value:
            // E = F(w, beta): d_omega d_beta = F(w, o; M2 l); d_omega d_w = F(l, o; M2 beta).
            if (r == 3) F(x, a, o, {2, &l}, y);
            else F(x, l, o, {2, &b}, y);
            break;
        case FrozenExtrusionPart::TransposeInVelocity:
            // Z = Tw(beta, y): d_omega d_y = Tw(o, l; M2 beta); d_omega d_beta = Tw(o, y; M2 l).
            if (r == 3) Tw(x, o, l, {2, &a}, y);
            else Tw(x, o, b, {2, &l}, y);
            break;
        case FrozenExtrusionPart::TransposeInForm:
            // B = Tb(w, y): d_omega d_y = Tb(w, l; M3 o); d_omega d_w = Tb(l, y; M3 o).
            if (r == 3) Tb(x, a, l, {3, &o}, y);
            else Tb(x, l, b, {3, &o}, y);
            break;
        }
    }

    void apply_second_derivative_transpose(int s, int t, const Inputs& x, const Form& v, const Form& w,
                                           Form& z) const override
    {
        check_second(s, t, "apply_second_derivative_transpose");
        if (!depends_on(s) || !depends_on(t) || (s == t && s >= 2) || (s == 0 && t == 0 && !side_active())) {
            z.fill(0);
            return;
        }
        if (s == 1 && t == 1) {
            // z = (D_omega D_omega X[v, .])^T w, M4: (d2lam[v, .])^T contracted with the form the weights act on.
            const Form &a = *x[2], &b = *x[3];
            switch (part_) {
            case FrozenExtrusionPart::Value: Tb(x, a, w, {4, &b, &v}, z); break;       // F(a, d; M4(b, v))
            case FrozenExtrusionPart::TransposeInVelocity: Tb(x, w, b, {4, &a, &v}, z); break; // <w, Tw(a, b; M5(d, v))>
            case FrozenExtrusionPart::TransposeInForm: Tb(x, a, b, {4, &w, &v}, z); break;     // <w, Tb(a, b; M5(d, v))>
            }
            return;
        }
        if (s == 0 && t == 0) {
            // The transpose into s of theta'' Du[v] Du[.]: the side transpose with Du[v] as a further factor.
            sides_transpose(x, w, {SideSecond::InSide, &v, nullptr}, z);
            return;
        }
        if (s == 1 && t == 0) {
            if (!side_active()) {
                z.fill(0);
                return;
            }
            // v in omega, z in s.
            sides_transpose(x, w, {SideSecond::AlongWeights, nullptr, &v}, z);
            return;
        }
        if (s == 0 && t == 1) {
            if (!side_active()) {
                z.fill(0);
                return;
            }
            // v in s, z in omega: the transpose into the form space with the weight derivative contracted with
            // the form the weights act on.
            const Form &a = *x[2], &b = *x[3];
            switch (part_) {
            case FrozenExtrusionPart::Value:
                side(x, Side::TransposeForm, &a, nullptr, &w, &v, z, {SideSecond::ContractedWeights, nullptr, &b});
                break;
            case FrozenExtrusionPart::TransposeInVelocity: // <w, Tw(a, b)> = <b, F(w, a)>
                side(x, Side::TransposeForm, &w, nullptr, &b, &v, z, {SideSecond::ContractedWeights, nullptr, &a});
                break;
            case FrozenExtrusionPart::TransposeInForm: // <w, Tb(a, b)> = <b, F(a, w)>
                side(x, Side::TransposeForm, &a, nullptr, &b, &v, z, {SideSecond::ContractedWeights, nullptr, &w});
                break;
            }
            return;
        }
        if (s == 0 || t == 0) {
            if (!side_active()) {
                z.fill(0);
                return;
            }
            // Fwd(w, beta, sd), S(w, beta, y), W(beta, y, sd) and B(w, y, sd) the four modes of the kernel: v is
            // the direction in input s, z the transpose in input t.
            const Form &a = *x[2], &b = *x[3];
            switch (part_) {
            case FrozenExtrusionPart::Value: // Fwd(w, beta, sd)
                if (s == 0 && t == 2) side(x, Side::TransposeVelocity, nullptr, &b, &w, &v, z);
                else if (s == 2 && t == 0) side(x, Side::TransposeSide, &v, &b, &w, nullptr, z);
                else if (s == 0 && t == 3) side(x, Side::TransposeForm, &a, nullptr, &w, &v, z);
                else side(x, Side::TransposeSide, &a, &v, &w, nullptr, z);
                break;
            case FrozenExtrusionPart::TransposeInVelocity: // W(beta, y, sd)
                if (s == 0 && t == 2) side(x, Side::TransposeForm, &w, nullptr, &b, &v, z);
                else if (s == 2 && t == 0) side(x, Side::TransposeSide, &w, &v, &b, nullptr, z);
                else if (s == 0 && t == 3) side(x, Side::Forward, &w, &a, nullptr, &v, z);
                else side(x, Side::TransposeSide, &w, &a, &v, nullptr, z);
                break;
            case FrozenExtrusionPart::TransposeInForm: // B(w, y, sd)
                if (s == 0 && t == 2) side(x, Side::TransposeVelocity, nullptr, &w, &b, &v, z);
                else if (s == 2 && t == 0) side(x, Side::TransposeSide, &v, &w, &b, nullptr, z);
                else if (s == 0 && t == 3) side(x, Side::Forward, &a, &w, nullptr, &v, z);
                else side(x, Side::TransposeSide, &a, &w, &v, nullptr, z);
                break;
            }
            return;
        }
        if (s >= 2 && t >= 2) {
            NaryOperator::apply_second_derivative_transpose(s, t, x, v, w, z);
            return;
        }
        const Form &a = *x[2], &b = *x[3];
        switch (part_) {
        case FrozenExtrusionPart::Value:
            if (s == 1 && t == 3) Tb(x, a, w, {3, &v}, z);       // u in beta: F(w, v; M2 u) = F(w, u; M3 v)
            else if (s == 3 && t == 1) Tb(x, a, w, {2, &v}, z);  // u in omega: F(w, u; M2 v)
            else if (s == 1 && t == 2) Tw(x, v, w, {2, &b}, z);  // u in w: F(u, v; M2 beta)
            else Tb(x, v, w, {2, &b}, z);                        // (2, 1), u in omega: F(v, u; M2 beta)
            break;
        case FrozenExtrusionPart::TransposeInVelocity:
            if (s == 1 && t == 3) F(x, w, v, {2, &a}, z);        // u in y: Tw(v, u; M2 beta)
            else if (s == 3 && t == 1) Tb(x, w, v, {2, &a}, z);  // u in omega: Tw(u, v; M2 beta)
            else if (s == 1 && t == 2) Tb(x, w, b, {3, &v}, z);  // u in beta: Tw(u, y; M3 v)
            else Tb(x, w, b, {2, &v}, z);                        // (2, 1), u in omega: Tw(u, y; M2 v)
            break;
        case FrozenExtrusionPart::TransposeInForm:
            if (s == 1 && t == 3) F(x, a, w, {3, &v}, z);        // u in y: Tb(w, u; M3 v)
            else if (s == 3 && t == 1) Tb(x, a, v, {2, &w}, z);  // u in omega: Tb(w, v; M3 u)
            else if (s == 1 && t == 2) Tw(x, w, b, {3, &v}, z);  // u in w: Tb(u, y; M3 v)
            else Tb(x, v, b, {2, &w}, z);                        // (2, 1), u in omega: Tb(v, y; M3 u)
            break;
        }
    }

private:
    // The kernel's derivative in s runs: a smooth switch, or the clip of a face bound under the sign switch.
    bool side_active() const noexcept { return t_.side_exact || t_.side_clip; }
    using Side = InteriorKernel::Side;
    using SideSecond = InteriorKernel::SideSecond;
    // The derivative in s of the kernel operations at the point x (InteriorKernel::apply_side_derivative()).
    void side(const Inputs& x, Side mode, const Form* w, const Form* beta, const Form* y, const Form* sdot,
              Form& out, SideSecond second = {}) const
    {
        k_->apply_side_derivative(mode, *x[0], *x[1], w, beta, y, sdot, out, second);
    }
    // A second derivative with one direction sd in s (the other in `second`), of the part at x with its linear
    // inputs (a, b).
    void second_side(const Inputs& x, const Form& a, const Form& b, const Form& sd, SideSecond second,
                     Form& y) const
    {
        switch (part_) {
        case FrozenExtrusionPart::Value: side(x, Side::Forward, &a, &b, nullptr, &sd, y, second); break;
        case FrozenExtrusionPart::TransposeInVelocity:
            side(x, Side::TransposeVelocity, nullptr, &a, &b, &sd, y, second);
            break;
        case FrozenExtrusionPart::TransposeInForm: side(x, Side::TransposeForm, &a, nullptr, &b, &sd, y, second); break;
        }
    }
    // The transpose into s of a second derivative whose other direction is in `second`, for the covector w of
    // the part's output: <w, part(a, b)> = <y, F(w', beta')> rewritten as the value's side transpose.
    void sides_transpose(const Inputs& x, const Form& w, SideSecond second, Form& z) const
    {
        const Form &a = *x[2], &b = *x[3];
        switch (part_) {
        case FrozenExtrusionPart::Value: side(x, Side::TransposeSide, &a, &b, &w, nullptr, z, second); break;
        case FrozenExtrusionPart::TransposeInVelocity: // <w, Tw(a, b)> = <b, F(w, a)>
            side(x, Side::TransposeSide, &w, &a, &b, nullptr, z, second);
            break;
        case FrozenExtrusionPart::TransposeInForm: // <w, Tb(a, b)> = <b, F(a, w)>
            side(x, Side::TransposeSide, &a, &w, &b, nullptr, z, second);
            break;
        }
    }

    // The kernel operations at the point x (s = x[0], omega = x[1]).
    void F(const Inputs& x, const Form& w, const Form& beta, IxWeights m, Form& y) const
    {
        k_->apply_frozen(w, x[1], beta, y, false, m, x[0]);
    }
    void Tb(const Inputs& x, const Form& w, const Form& y, IxWeights m, Form& out) const
    {
        k_->apply_transpose_in_form(w, x[1], y, out, false, x[0], m);
    }
    void Tw(const Inputs& x, const Form& beta, const Form& y, IxWeights m, Form& out) const
    {
        k_->apply_mixed(*x[0], *x[1], beta, y, out, false, m);
    }

    void check_second(int s, int t, const char* what) const
    {
        if (s < 0 || t < 0 || s > 3 || t > 3 || !has_second_derivative(s, t))
            throw TypeError(name() + "::" + what + ": no second derivative in inputs " + std::to_string(s) + " and " +
                            std::to_string(t));
    }

    OpPtr make(int s, Inputs x, AtPoint::Map apply, AtPoint::Map transpose, AtPoint::Assemble assemble = {},
               AtPoint::Assemble assemble_t = {}) const
    {
        return std::make_shared<const AtPoint>(in_[static_cast<std::size_t>(s)], out_, std::move(x), std::move(apply),
                                               std::move(transpose), std::move(assemble), std::move(assemble_t),
                                               "d " + name() + " / d input " + std::to_string(s),
                                               pattern(s));
    }

    // The derivative in the linear input s = 2 or 3: the node with the other inputs fixed.
    OpPtr linear_derivative(int s, const Inputs& x) const
    {
        auto self = std::static_pointer_cast<const FrozenExtrusion>(shared_from_this());
        switch (part_) {
        case FrozenExtrusionPart::Value:
            if (s == 2)
                return make(
                    s, x, [self](const Inputs& p, const Form& d, Form& y) { self->F(p, d, *p[3], {}, y); },
                    [self](const Inputs& p, const Form& c, Form& z) { self->Tw(p, *p[3], c, {}, z); });
            return make(
                s, x, [self](const Inputs& p, const Form& d, Form& y) { self->F(p, *p[2], d, {}, y); },
                [self](const Inputs& p, const Form& c, Form& z) { self->Tb(p, *p[2], c, {}, z); },
                [self](const Inputs& p, MatType type) {
                    return self->k_->assemble_in_form(*p[2], p[1], type, false, {}, p[0]);
                });
        case FrozenExtrusionPart::TransposeInVelocity:
            if (s == 2)
                return make(
                    s, x, [self](const Inputs& p, const Form& d, Form& y) { self->Tw(p, d, *p[3], {}, y); },
                    [self](const Inputs& p, const Form& c, Form& z) { self->Tb(p, c, *p[3], {}, z); },
                    [self](const Inputs& p, MatType type) {
                        return self->k_->assemble_mixed(*p[0], *p[1], *p[3], type);
                    });
            return make(
                s, x, [self](const Inputs& p, const Form& d, Form& y) { self->Tw(p, *p[2], d, {}, y); },
                [self](const Inputs& p, const Form& c, Form& z) { self->F(p, c, *p[2], {}, z); });
        case FrozenExtrusionPart::TransposeInForm:
            if (s == 2)
                return make(
                    s, x, [self](const Inputs& p, const Form& d, Form& y) { self->Tb(p, d, *p[3], {}, y); },
                    [self](const Inputs& p, const Form& c, Form& z) { self->Tw(p, c, *p[3], {}, z); }, {},
                    [self](const Inputs& p, MatType type) {
                        return self->k_->assemble_mixed(*p[0], *p[1], *p[3], type);
                    });
            return make(
                s, x, [self](const Inputs& p, const Form& d, Form& y) { self->Tb(p, *p[2], d, {}, y); },
                [self](const Inputs& p, const Form& c, Form& z) { self->F(p, *p[2], c, {}, z); }, {},
                [self](const Inputs& p, MatType type) {
                    return self->k_->assemble_in_form(*p[2], p[1], type, false, {}, p[0]);
                });
        }
        throw Error(name() + ": unknown part");
    }

    // The derivative in the side s under a smooth switch or a face bound's clip: Fwd(w, beta, d) for the value,
    // W(beta, y, d) and B(w, y, d) for the transposes, with transposes S(w, beta, c), S(c, beta, y) and
    // S(w, c, y).
    OpPtr side_derivative(const Inputs& x) const
    {
        auto self = std::static_pointer_cast<const FrozenExtrusion>(shared_from_this());
        switch (part_) {
        case FrozenExtrusionPart::Value:
            return make(
                0, x,
                [self](const Inputs& p, const Form& d, Form& y) {
                    self->side(p, Side::Forward, p[2], p[3], nullptr, &d, y);
                },
                [self](const Inputs& p, const Form& c, Form& z) {
                    self->side(p, Side::TransposeSide, p[2], p[3], &c, nullptr, z);
                });
        case FrozenExtrusionPart::TransposeInVelocity:
            return make(
                0, x,
                [self](const Inputs& p, const Form& d, Form& y) {
                    self->side(p, Side::TransposeVelocity, nullptr, p[2], p[3], &d, y);
                },
                [self](const Inputs& p, const Form& c, Form& z) {
                    self->side(p, Side::TransposeSide, &c, p[2], p[3], nullptr, z);
                });
        case FrozenExtrusionPart::TransposeInForm:
            return make(
                0, x,
                [self](const Inputs& p, const Form& d, Form& y) {
                    self->side(p, Side::TransposeForm, p[2], nullptr, p[3], &d, y);
                },
                [self](const Inputs& p, const Form& c, Form& z) {
                    self->side(p, Side::TransposeSide, p[2], &c, p[3], nullptr, z);
                });
        }
        throw Error(name() + ": unknown part");
    }

    // The derivative in the weights omega.
    OpPtr weight_derivative(const Inputs& x) const
    {
        auto self = std::static_pointer_cast<const FrozenExtrusion>(shared_from_this());
        switch (part_) {
        case FrozenExtrusionPart::Value:
            // F(w, d; M2 beta), transpose Tb(w, c; M2 beta).
            return make(
                1, x, [self](const Inputs& p, const Form& d, Form& y) { self->F(p, *p[2], d, {2, p[3]}, y); },
                [self](const Inputs& p, const Form& c, Form& z) { self->Tb(p, *p[2], c, {2, p[3]}, z); },
                [self](const Inputs& p, MatType type) {
                    return self->k_->assemble_in_form(*p[2], p[1], type, false, {2, p[3]}, p[0]);
                });
        case FrozenExtrusionPart::TransposeInVelocity:
            // Tw(d, y; M2 beta), transpose Tb(c, y; M2 beta).
            return make(
                1, x, [self](const Inputs& p, const Form& d, Form& y) { self->Tw(p, d, *p[3], {2, p[2]}, y); },
                [self](const Inputs& p, const Form& c, Form& z) { self->Tb(p, c, *p[3], {2, p[2]}, z); },
                [self](const Inputs& p, MatType type) {
                    return self->k_->assemble_mixed(*p[0], *p[1], *p[3], type, {2, p[2]});
                });
        case FrozenExtrusionPart::TransposeInForm:
            // Tb(w, y; M3 d), transpose Tb(w, y; M2 c).
            return make(
                1, x, [self](const Inputs& p, const Form& d, Form& y) { self->Tb(p, *p[2], *p[3], {3, &d}, y); },
                [self](const Inputs& p, const Form& c, Form& z) { self->Tb(p, *p[2], *p[3], {2, &c}, z); });
        }
        throw Error(name() + ": unknown part");
    }

public:
    std::shared_ptr<const FrozenExtrusion> with_mask(unsigned mask) const
    {
        FrozenExtrusionTraits t = t_;
        t.approximate_linear = mask;
        return std::make_shared<const FrozenExtrusion>(ip_, k_, part_, t, pat_);
    }

private:
    // The dependency pattern of the derivative in input s (see Patterns).
    AtPoint::Pattern pattern(int s) const
    {
        static constexpr Kind V = Kind::Vector, F = Kind::Form, R = Kind::Range;
        static constexpr std::array<std::array<Kind, 4>, 3> in = {{{V, F, V, F}, {V, F, F, R}, {V, F, V, R}}};
        static constexpr std::array<Kind, 3> out = {R, V, F};
        const auto p = static_cast<std::size_t>(part_);
        const Kind ki = in[p][static_cast<std::size_t>(s)], ko = out[p];
        return [pat = pat_, ki, ko] { return pat->map(ki, ko); };
    }

    std::shared_ptr<const InteriorProduct> ip_;
    std::shared_ptr<const InteriorKernel> k_;
    FrozenExtrusionPart part_;
    FrozenExtrusionTraits t_;
    std::shared_ptr<const Patterns> pat_;
    std::vector<SpacePtr> in_;
    SpacePtr out_;
};

// The frozen extrusion E(s, omega; w, beta; rho) of an interior product with a limiter whose derivatives the kernel
// gives through InteriorKernel::apply_limited_derivative(): a mixing ratio, with the carrier rho as input 4, or
// with four inputs one whose carrier is the volume form, or a face bound on block stencils. Every derivative is a gradient of a derivative of the scalar Psi(y, w, beta; s, omega, rho) = <y, E>
// (InteriorKernel::apply_limited_derivative()): the part's output is the gradient in its slot (y for the value, w
// for the transpose in the velocity, beta for the transpose in the form), its linear inputs fill the other two
// linear slots. The value and the derivatives in the linear inputs run the kernel's own applications, with the
// carrier rho (InteriorKernel::with_carrier()) if there is one.
class MixingExtrusion final : public NaryOperator {
public:
    using Spec = InteriorKernel::LimitedSpec;
    enum Slot : int { Y = 0, W = 1, B = 2, S = 3, O = 4, R = 5 };

    MixingExtrusion(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const InteriorKernel> k,
                    FrozenExtrusionPart part, FrozenExtrusionTraits traits, bool carrier,
                    std::shared_ptr<const Patterns> patterns = nullptr)
        : ip_(std::move(ip)), k_(std::move(k)), part_(part), t_(traits), carrier_(carrier),
          pat_(patterns ? std::move(patterns) : std::make_shared<const Patterns>(ip_, k_))
    {
        const SpacePtr &V = ip_->left(), &F = ip_->right(), &Rg = ip_->range();
        switch (part_) {
        case FrozenExtrusionPart::Value: in_ = {V, F, V, F, F}, out_ = Rg, slots_ = {S, O, W, B, R}, out_slot_ = Y; break;
        case FrozenExtrusionPart::TransposeInVelocity:
            in_ = {V, F, F, Rg, F}, out_ = V, slots_ = {S, O, B, Y, R}, out_slot_ = W;
            break;
        case FrozenExtrusionPart::TransposeInForm:
            in_ = {V, F, V, Rg, F}, out_ = F, slots_ = {S, O, W, Y, R}, out_slot_ = B;
            break;
        }
        if (!carrier_) in_.pop_back();
    }

    int num_inputs() const noexcept override { return carrier_ ? 5 : 4; }
    const SpacePtr& input(int s) const override { return in_.at(static_cast<std::size_t>(s)); }
    const SpacePtr& range() const noexcept override { return out_; }
    std::string name() const override
    {
        switch (part_) {
        case FrozenExtrusionPart::Value: return std::string("frozen extrusion (") + what() + ")";
        case FrozenExtrusionPart::TransposeInVelocity: return std::string("frozen extrusion^T (velocity, ") + what() + ")";
        case FrozenExtrusionPart::TransposeInForm: return std::string("frozen extrusion^T (form, ") + what() + ")";
        }
        return std::string("frozen extrusion (") + what() + ")";
    }

    void apply(const Inputs& x, Form& y) const override { run(x, out_slot_, linear(x), {}, y); }

    bool is_linear_in(int s) const noexcept override { return s == 2 || s == 3; }
    bool depends_on(int) const noexcept override { return true; }
    // It reads the exterior values of s, omega and the carrier (and of the linear inputs in the value), and its
    // derivatives do not carry them (a mixing ratio or a face bound on block stencils). On a periodic grid there
    // are none.
    bool reads_data(int s) const noexcept override
    {
        return !k_->periodic() && !(part_ != FrozenExtrusionPart::Value && s == 3);
    }
    bool writes_data() const noexcept override { return !k_->periodic() && part_ != FrozenExtrusionPart::Value; }
    bool has_exact_derivative(int s) const noexcept override { return s == 2 || s == 3; }
    bool has_piecewise_derivative(int s) const noexcept override { return available(s); }
    // The statements of the part (lower_frozen_part()): the limiters' coefficients from s, omega and the carrier,
    // applied to w and beta.
    bool lower(ir::NodeBuilder& b) const override { return lower_frozen_part(*k_, part_, b, carrier_); }
    // The gather adjoints of a mixing ratio in s, omega and a stored carrier (its clips) are too large to compile
    // (60 MB of code in 2D): they stay the node's; those in the linear inputs are lowered. With the volume form
    // as the carrier there is no second reconstruction, and those in s and omega are lowered too.
    bool lowers_adjoint(int s) const override
    {
        return !k_->weighted_blocks() && (!carrier_ || is_linear_in(s));
    }
    // The derivatives of the transposes (gather adjoints of the limiters) are too large to compile: they stay
    // the node's.
    bool lowers_derivative(int) const override { return part_ == FrozenExtrusionPart::Value; }
    // The approximation freezes the side, the weights and the carrier (a Picard linearization).
    bool has_approximate_derivative(int s) const noexcept override
    {
        if (s == 2 || s == 3) return (t_.approximate_linear >> (s - 2)) & 1u;
        return false;
    }

    OpPtr derivative(int s, const Inputs& x) const override
    {
        if (s < 0 || s >= num_inputs()) throw TypeError(name() + ": no input " + std::to_string(s));
        if (!available(s))
            throw TypeError(name() + ": no derivative in input " + std::to_string(s) +
                            (s == 0 ? " (the upwind side needs the sign switch)"
                                    : " (an epsilon scaled by the domain mean of the data)"));
        auto self = std::static_pointer_cast<const MixingExtrusion>(shared_from_this());
        const int sl = slots_[static_cast<std::size_t>(s)];
        AtPoint::Map apply = [self, sl](const Inputs& p, const Form& d, Form& y) {
            Lin l = self->linear(p);
            std::vector<Dir> dirs;
            if (sl <= B) l[sl] = &d;
            else dirs.push_back({sl, &d});
            self->run(p, self->out_slot_, l, dirs, y);
        };
        AtPoint::Map transpose = [self, sl](const Inputs& p, const Form& c, Form& z) {
            Lin l = self->linear(p);
            l[self->out_slot_] = &c;
            self->run(p, sl, l, {}, z);
        };
        static constexpr Kind V = Kind::Vector, F = Kind::Form, R = Kind::Range;
        static constexpr std::array<std::array<Kind, 5>, 3> kin = {{{V, F, V, F, F}, {V, F, F, R, F}, {V, F, V, R, F}}};
        static constexpr std::array<Kind, 3> kout = {R, V, F};
        const auto p = static_cast<std::size_t>(part_);
        const Kind ki = kin[p][static_cast<std::size_t>(s)], ko = kout[p];
        return std::make_shared<const AtPoint>(in_[static_cast<std::size_t>(s)], out_, x, std::move(apply),
                                               std::move(transpose), AtPoint::Assemble{}, AtPoint::Assemble{},
                                               "d " + name() + " / d input " + std::to_string(s),
                                               [pat = pat_, ki, ko] { return pat->map(ki, ko); });
    }

    OpPtr piecewise_derivative(int s, const Inputs& x) const override { return derivative(s, x); }

    OpPtr approximate_derivative(int s, const Inputs& x) const override
    {
        if (s != 2 && s != 3) throw TypeError(name() + ": the approximation freezes input " + std::to_string(s));
        return derivative(s, x);
    }

    bool has_second_derivative(int s, int t) const noexcept override
    {
        if (s < 0 || t < 0 || s >= num_inputs() || t >= num_inputs()) return false;
        return available(s) && available(t);
    }

    void apply_second_derivative(int s, int t, const Inputs& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        check_second(s, t, "apply_second_derivative");
        const int ss = slots_[static_cast<std::size_t>(s)], st = slots_[static_cast<std::size_t>(t)];
        if (s == t && ss <= B) {
            y.fill(0);
            return;
        }
        Lin l = linear(x);
        std::vector<Dir> dirs;
        for (const auto& [sl, f] : {std::pair<int, const Form*>{ss, &v}, std::pair<int, const Form*>{st, &u}}) {
            if (sl <= B) l[sl] = f;
            else dirs.push_back({sl, f});
        }
        run(x, out_slot_, l, dirs, y);
    }

    void apply_second_derivative_transpose(int s, int t, const Inputs& x, const Form& v, const Form& w,
                                           Form& z) const override
    {
        check_second(s, t, "apply_second_derivative_transpose");
        const int ss = slots_[static_cast<std::size_t>(s)], st = slots_[static_cast<std::size_t>(t)];
        if (s == t && ss <= B) {
            z.fill(0);
            return;
        }
        // z = grad_t D_s Psi[v] with the part's output slot holding w.
        Lin l = linear(x);
        l[out_slot_] = &w;
        std::vector<Dir> dirs;
        if (ss <= B) l[ss] = &v;
        else dirs.push_back({ss, &v});
        run(x, st, l, dirs, z);
    }

    std::shared_ptr<const MixingExtrusion> with_mask(unsigned mask) const
    {
        FrozenExtrusionTraits t = t_;
        t.approximate_linear = mask;
        return std::make_shared<const MixingExtrusion>(ip_, k_, part_, t, carrier_, pat_);
    }

private:
    using Lin = std::array<const Form*, 3>; // the linear slots y, w, beta
    struct Dir {
        int slot;
        const Form* f;
    };

    const char* what() const noexcept
    {
        return carrier_ ? "mixing ratio" : k_->volume_carrier() ? "volume carrier" : "face bound";
    }

    // Input s has a derivative (exact in the linear inputs, of the active branch in the others).
    bool available(int s) const noexcept
    {
        if (s < 0 || s >= num_inputs()) return false;
        if (s == 2 || s == 3) return true;
        if (s == 0) return t_.side_piecewise;
        return t_.weights_piecewise; // omega and the carrier
    }

    // The linear slots the part's linear inputs fill.
    Lin linear(const Inputs& x) const
    {
        Lin l = {nullptr, nullptr, nullptr};
        l[slots_[2]] = x[2];
        l[slots_[3]] = x[3];
        return l;
    }

    // The gradient in slot `out` of the derivative of Psi along `dirs`, with the linear slots from l. Without
    // directions and with a linear output, the kernel's own application with the carrier x[4] (if any).
    void run(const Inputs& x, int out, const Lin& l, const std::vector<Dir>& dirs, Form& z) const
    {
        const Form &s = *x[0], &omega = *x[1];
        const Form* rho = carrier_ ? x[4] : nullptr;
        if (dirs.empty() && out <= B) {
            const InteriorKernel k = carrier_ ? k_->with_carrier(rho) : *k_;
            switch (out) {
            case Y: k.apply_frozen(*l[W], &omega, *l[B], z, false, {}, &s); return;
            case W: k.apply_mixed(s, omega, *l[B], *l[Y], z); return;
            default: k.apply_transpose_in_form(*l[W], &omega, *l[Y], z, false, &s); return;
            }
        }
        Spec sp;
        sp.out = out;
        sp.y = l[Y];
        sp.w = l[W];
        sp.beta = l[B];
        sp.ndir = static_cast<int>(dirs.size());
        for (std::size_t k = 0; k < dirs.size(); ++k) {
            sp.dslot[k] = dirs[k].slot;
            sp.dir[k] = dirs[k].f;
        }
        k_->apply_limited_derivative(s, omega, rho, sp, z);
    }

    void check_second(int s, int t, const char* what) const
    {
        if (!has_second_derivative(s, t))
            throw TypeError(name() + "::" + what + ": no second derivative in inputs " + std::to_string(s) + " and " +
                            std::to_string(t));
    }

    std::shared_ptr<const InteriorProduct> ip_;
    std::shared_ptr<const InteriorKernel> k_;
    FrozenExtrusionPart part_;
    FrozenExtrusionTraits t_;
    std::vector<SpacePtr> in_;
    SpacePtr out_;
    std::array<int, 5> slots_{};
    int out_slot_ = Y;
    bool carrier_ = true;
    std::shared_ptr<const Patterns> pat_;
};

// The frozen extrusion node by its statements (ExtrusionStatements): its value and every derivative the program of
// one step. Each part is the gradient of Psi = <y, E(s, omega; w, beta; rho)> in the slot of its output (y for the
// value, w and beta for the transposes); a derivative of it is a gradient of a derivative of Psi, its transpose
// another. FrozenExtrusionTraits say which of them are derivatives everywhere, of the active branch, or refused.
class StatementExtrusion final : public NaryOperator {
public:
    using Psi = ExtrusionStatements;

    StatementExtrusion(const InteriorProduct& ip, std::shared_ptr<const Psi> psi, FrozenExtrusionPart part,
                       FrozenExtrusionTraits traits, bool carrier, bool periodic, const char* what)
        : psi_(std::move(psi)), part_(part), t_(traits), carrier_(carrier), periodic_(periodic), what_(what)
    {
        const SpacePtr &V = ip.left(), &F = ip.right(), &R = ip.range();
        switch (part_) {
        case FrozenExtrusionPart::Value:
            in_ = {V, F, V, F}, out_ = R, slots_ = {Psi::Side, Psi::Weights, Psi::W, Psi::Beta}, out_slot_ = Psi::Y;
            break;
        case FrozenExtrusionPart::TransposeInVelocity:
            in_ = {V, F, F, R}, out_ = V, slots_ = {Psi::Side, Psi::Weights, Psi::Beta, Psi::Y}, out_slot_ = Psi::W;
            break;
        case FrozenExtrusionPart::TransposeInForm:
            in_ = {V, F, V, R}, out_ = F, slots_ = {Psi::Side, Psi::Weights, Psi::W, Psi::Y}, out_slot_ = Psi::Beta;
            break;
        }
        if (carrier_) {
            in_.push_back(F);
            slots_.push_back(Psi::Carrier);
        }
    }

    int num_inputs() const noexcept override { return static_cast<int>(in_.size()); }
    const SpacePtr& input(int s) const override { return in_.at(static_cast<std::size_t>(s)); }
    const SpacePtr& range() const noexcept override { return out_; }
    std::string name() const override
    {
        const std::string w = what_;
        switch (part_) {
        case FrozenExtrusionPart::Value: return "frozen extrusion" + (w.empty() ? w : " (" + w + ")");
        case FrozenExtrusionPart::TransposeInVelocity:
            return "frozen extrusion^T (velocity" + (w.empty() ? w : ", " + w) + ")";
        case FrozenExtrusionPart::TransposeInForm:
            return "frozen extrusion^T (form" + (w.empty() ? w : ", " + w) + ")";
        }
        return "frozen extrusion";
    }

    void apply(const Inputs& x, Form& y) const override { psi_->run(out_slot_, point(x), {}, y); }
    bool lower(ir::NodeBuilder& b) const override { return psi_->lower(out_slot_, b); }

    bool is_linear_in(int s) const noexcept override { return s == 2 || s == 3 || !depends_on(s); }
    bool depends_on(int s) const noexcept override
    {
        if (s == 0) return t_.reads_side;
        if (s == 1) return t_.reads_weights;
        return true;
    }
    // Exterior values: those of s set the velocity stencils and, with those of omega and rho, the coefficients;
    // those of the linear inputs are data there (w's on the stencils of s, beta's in the layout of omega), and
    // the transposes write the exterior part of their covector. On a periodic grid there are none.
    bool reads_data(int s) const noexcept override
    {
        return !periodic_ && !(part_ != FrozenExtrusionPart::Value && s == 3) &&
               (s == 2 || s == 3 || depends_on(s));
    }
    bool writes_data() const noexcept override { return !periodic_ && part_ != FrozenExtrusionPart::Value; }
    bool has_data_derivative(int) const noexcept override { return true; }
    bool has_exact_derivative(int s) const noexcept override
    {
        if (s == 0) return !t_.reads_side || t_.side_exact;
        if (s == 1) return !t_.reads_weights || t_.weights_exact;
        return s < 4;
    }
    bool has_piecewise_derivative(int s) const noexcept override
    {
        if (s == 0) return has_exact_derivative(0) || t_.side_piecewise;
        if (s == 1) return has_exact_derivative(1) || t_.weights_piecewise;
        return s < 4 || t_.weights_piecewise;
    }
    // The approximation freezes the side, the weights and the carrier (a Picard linearization), as the
    // linearizations of the interior product do.
    bool has_approximate_derivative(int s) const noexcept override
    {
        if (s == 2 || s == 3) return (t_.approximate_linear >> (s - 2)) & 1u;
        return !depends_on(s);
    }
    // An epsilon scaled by the domain mean couples every degree of freedom.
    bool has_dense_derivative(int s) const noexcept override { return s == 1 && depends_on(1) && t_.epsilon_chain; }

    OpPtr derivative(int s, const Inputs& x) const override
    {
        if (s < 0 || s >= num_inputs()) throw TypeError(name() + ": no input " + std::to_string(s));
        if (!has_piecewise_derivative(s))
            throw TypeError(name() + (s == 0 ? ": no derivative in the upwind side (a smooth switch on a block stencil "
                                               "or with a limiter)"
                                             : ": no derivative in input " + std::to_string(s) +
                                                   " (an epsilon scaled by the domain mean of the data)"));
        if (zero(s)) return std::make_shared<const ZeroMap>(in_[static_cast<std::size_t>(s)], out_);
        auto self = std::static_pointer_cast<const StatementExtrusion>(shared_from_this());
        const int sl = slots_[static_cast<std::size_t>(s)], out = out_slot_;
        return std::make_shared<const AtPoint>(
            in_[static_cast<std::size_t>(s)], out_, x,
            [self, sl, out](const Inputs& p, const Form& d, Form& y) {
                self->psi_->run(out, self->point(p), {{sl, &d}}, y);
            },
            [self, sl, out](const Inputs& p, const Form& c, Form& z) {
                Psi::Point at = self->point(p);
                at[static_cast<std::size_t>(out)] = &c;
                self->psi_->run(sl, at, {}, z);
            },
            [self, sl, out](const Inputs& p, MatType type) { return self->matrix(out, sl, p, type); },
            AtPoint::Assemble{}, "d " + name() + " / d input " + std::to_string(s));
    }
    OpPtr piecewise_derivative(int s, const Inputs& x) const override { return derivative(s, x); }
    OpPtr approximate_derivative(int s, const Inputs& x) const override
    {
        if (s != 2 && s != 3 && depends_on(s))
            throw TypeError(name() + ": the approximation freezes input " + std::to_string(s));
        return derivative(s, x);
    }

    bool has_second_derivative(int s, int t) const noexcept override
    {
        if (s < 0 || t < 0 || s >= num_inputs() || t >= num_inputs()) return false;
        if (s > t) std::swap(s, t);
        if (!depends_on(s) || !depends_on(t)) return true;
        return (zero(s) && has_piecewise_derivative(s)) || (has_piecewise_derivative(s) && has_piecewise_derivative(t));
    }
    void apply_second_derivative(int s, int t, const Inputs& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        check_second(s, t, "apply_second_derivative");
        if (zero(s) || zero(t) || (s == t && (s == 2 || s == 3))) {
            y.fill(0);
            return;
        }
        psi_->run(out_slot_, point(x), {{slot(s), &v}, {slot(t), &u}}, y);
    }
    void apply_second_derivative_transpose(int s, int t, const Inputs& x, const Form& v, const Form& w,
                                           Form& z) const override
    {
        check_second(s, t, "apply_second_derivative_transpose");
        if (zero(s) || zero(t) || (s == t && (s == 2 || s == 3))) {
            z.fill(0);
            return;
        }
        // The gradient in slot t of the derivative of Psi along v, with w in the slot of the output.
        Psi::Point at = point(x);
        at[static_cast<std::size_t>(out_slot_)] = &w;
        psi_->run(slot(t), at, {{slot(s), &v}}, z);
    }

    std::shared_ptr<const StatementExtrusion> with_mask(unsigned mask) const
    {
        auto c = std::make_shared<StatementExtrusion>(*this);
        c->t_.approximate_linear = mask;
        return c;
    }

private:
    int slot(int s) const { return slots_[static_cast<std::size_t>(s)]; }
    // The derivative in input s is zero: it reads nothing of it, or only picks a branch by its sign.
    bool zero(int s) const noexcept
    {
        return !depends_on(s) || (s == 0 && !t_.side_exact && !t_.side_clip && t_.side_piecewise);
    }
    Psi::Point point(const Inputs& x) const
    {
        Psi::Point p{};
        for (std::size_t s = 0; s < slots_.size(); ++s) p[static_cast<std::size_t>(slots_[s])] = x[s];
        return p;
    }
    // The matrix of the gradient in slot `out` differentiated in slot `in`, or that of the reverse transposed
    // where a gather form gives none; null without either.
    Mat matrix(int out, int in, const Inputs& x, MatType type) const
    {
        Psi::Point at = point(x);
        if (Mat A = psi_->assemble(out, in, at, {}, type)) return A;
        if (in > Psi::Beta) return nullptr;
        Mat t = psi_->assemble(in, out, at, {}, type), A = nullptr;
        if (!t) return nullptr;
        DECLIB_PETSC(MatTranspose(t, MAT_INITIAL_MATRIX, &A));
        MatDestroy(&t);
        return A;
    }
    void check_second(int s, int t, const char* what) const
    {
        if (!has_second_derivative(s, t))
            throw TypeError(name() + "::" + what + ": no second derivative in inputs " + std::to_string(s) + " and " +
                            std::to_string(t));
    }

    std::shared_ptr<const Psi> psi_;
    FrozenExtrusionPart part_;
    FrozenExtrusionTraits t_;
    bool carrier_, periodic_;
    std::string what_; // the limiter, for the name
    std::vector<SpacePtr> in_;
    SpacePtr out_;
    std::vector<int> slots_; // of Psi, by input
    int out_slot_ = Psi::Y;
};

// The Euclidean pairing of the owned values.
Scalar owned_dot(const Form& a, const Form& b)
{
    Scalar d = 0;
    DECLIB_PETSC(VecDot(a.global_vec(), b.global_vec(), &d));
    return d;
}

// y <- W y (entrywise, owned values).
void mask_in_place(const Form& W, Form& y) { DECLIB_PETSC(VecPointwiseMult(y.global_vec(), y.global_vec(), W.global_vec())); }

// The frozen extrusion E with the chain rule through an epsilon scaled by the domain mean of omega (input 1),
// around the node `inner` whose derivatives hold the epsilon fixed (EpsilonChain). Each E_k, the part of E that
// reads eps_k, is E with the mask M_k on the output (the value) or on what fills input 3 (the transposes, linear
// in it); sums over k with coefficients c_k are one evaluation with the mask sum_k c_k M_k.
class EpsilonChainExtrusion final : public NaryOperator {
public:
    EpsilonChainExtrusion(NaryPtr inner, std::shared_ptr<const EpsilonChain> chain, FrozenExtrusionPart part)
        : inner_(std::move(inner)), chain_(std::move(chain)), part_(part)
    {
    }
    const NaryPtr& inner() const noexcept { return inner_; }
    const std::shared_ptr<const EpsilonChain>& chain() const noexcept { return chain_; }
    FrozenExtrusionPart part() const noexcept { return part_; }

    int num_inputs() const noexcept override { return inner_->num_inputs(); }
    const SpacePtr& input(int s) const override { return inner_->input(s); }
    const SpacePtr& range() const noexcept override { return inner_->range(); }
    std::string name() const override { return inner_->name(); }
    void apply(const Inputs& x, Form& y) const override { inner_->apply(x, y); }
    bool is_linear_in(int s) const noexcept override { return inner_->is_linear_in(s); }
    // The statements of the inner node: the reduction of the domain-mean epsilon is part of them, so their
    // derivatives carry its chain rule.
    bool lower(ir::NodeBuilder& b) const override { return inner_->lower(b); }
    bool lowers_adjoint(int s) const override { return inner_->lowers_adjoint(s); }
    bool lowers_derivative(int s) const override { return inner_->lowers_derivative(s); }
    bool depends_on(int s) const noexcept override { return inner_->depends_on(s); }
    bool reads_data(int s) const noexcept override { return inner_->reads_data(s); }
    bool writes_data() const noexcept override { return inner_->writes_data(); }
    bool has_data_derivative(int s) const noexcept override { return inner_->has_data_derivative(s); }
    bool has_exact_derivative(int s) const noexcept override { return inner_->has_exact_derivative(s); }
    bool has_piecewise_derivative(int s) const noexcept override { return inner_->has_piecewise_derivative(s); }
    bool has_approximate_derivative(int s) const noexcept override { return inner_->has_approximate_derivative(s); }
    // The chain term sum_k A_k eps_k' couples every degree of freedom.
    bool has_dense_derivative(int s) const noexcept override { return s == 1 && depends_on(1); }
    bool has_second_derivative(int s, int t) const noexcept override { return inner_->has_second_derivative(s, t); }

    OpPtr derivative(int s, const Inputs& x) const override
    {
        const OpPtr base = inner_->derivative(s, x);
        if (s != 1) return base;
        auto self = std::static_pointer_cast<const EpsilonChainExtrusion>(shared_from_this());
        // sum_k A_k eps_k'[o], A_k = -E_k,omega[omega] / (2 eps_k), and its transpose sum_k <A_k, c> grad eps_k.
        auto chain_op = std::make_shared<const AtPoint>(
            input(1), range(), x,
            [self](const Inputs& p, const Form& o, Form& y) {
                const std::vector<Real> e = self->chain_->values(*p[1]), d = self->chain_->pairs(*p[1], o);
                std::vector<Real> c(e.size());
                for (std::size_t k = 0; k < e.size(); ++k) c[k] = -d[k] / (2 * e[k]);
                self->first(c, p, *p[1], y);
            },
            [self](const Inputs& p, const Form& cov, Form& z) {
                const std::vector<Real> e = self->chain_->values(*p[1]);
                z.fill(0);
                Form t = self->range()->zeros(), g = self->input(1)->zeros();
                for (std::size_t k = 0; k < e.size(); ++k) {
                    self->first(unit(e.size(), k), p, *p[1], t);
                    self->chain_->gradient(*p[1], k, g);
                    z.axpy(-owned_dot(t, cov) / (2 * e[k]), g);
                }
            },
            AtPoint::Assemble{}, AtPoint::Assemble{}, "d " + name() + " / d epsilon(omega)");
        return base + OpPtr(chain_op);
    }
    OpPtr piecewise_derivative(int s, const Inputs& x) const override
    {
        if (s == 1 && !has_exact_derivative(1) && !has_piecewise_derivative(1))
            throw TypeError(name() + ": no derivative of the active branch in input 1");
        return s == 1 ? derivative(1, x) : inner_->piecewise_derivative(s, x);
    }
    OpPtr approximate_derivative(int s, const Inputs& x) const override { return inner_->approximate_derivative(s, x); }

    void apply_second_derivative(int s, int t, const Inputs& x, const Form& v, const Form& u, Form& y) const override
    {
        inner_->apply_second_derivative(s, t, x, v, u, y);
        if ((s != 1 && t != 1) || !depends_on(1)) return;
        const Form& w = *x[1];
        const std::vector<Real> e = chain_->values(w);
        const std::size_t K = e.size();
        Form t1 = range()->zeros();
        std::vector<Real> c(K);
        if (s == 1 && t == 1) {
            const std::vector<Real> dv = chain_->pairs(w, v), du = chain_->pairs(w, u), dd = chain_->pairs(v, u);
            // sum_k d_k(u) C_k[v] + d_k(v) C_k[u], C_k[o] = -(E_k,w[o] + E_k,ww[w, o]) / (2 e_k).
            for (std::size_t k = 0; k < K; ++k) c[k] = -du[k] / (2 * e[k]);
            first(c, x, v, t1), y.axpy(1, t1);
            second(c, 1, 1, x, w, v, t1), y.axpy(1, t1);
            for (std::size_t k = 0; k < K; ++k) c[k] = -dv[k] / (2 * e[k]);
            first(c, x, u, t1), y.axpy(1, t1);
            second(c, 1, 1, x, w, u, t1), y.axpy(1, t1);
            // sum_k d_k(v) d_k(u) D_k + A_k eps_k''[v, u], D_k = (3 E_k,w[w] + E_k,ww[w, w]) / (4 e_k^2),
            // A_k = -E_k,w[w] / (2 e_k).
            for (std::size_t k = 0; k < K; ++k) c[k] = 3 * dv[k] * du[k] / (4 * e[k] * e[k]) - dd[k] / (2 * e[k]);
            first(c, x, w, t1), y.axpy(1, t1);
            for (std::size_t k = 0; k < K; ++k) c[k] = dv[k] * du[k] / (4 * e[k] * e[k]);
            second(c, 1, 1, x, w, w, t1), y.axpy(1, t1);
            return;
        }
        // One direction o in omega, l in input r: sum_k B_k[l] d_k(o), B_k[l] = -E_k,wr[w, l] / (2 e_k).
        const Form& o = s == 1 ? v : u;
        const Form& l = s == 1 ? u : v;
        const int r = s == 1 ? t : s;
        if (!depends_on(r)) return;
        const std::vector<Real> d = chain_->pairs(w, o);
        for (std::size_t k = 0; k < K; ++k) c[k] = -d[k] / (2 * e[k]);
        second(c, 1, r, x, w, l, t1);
        y.axpy(1, t1);
    }

    void apply_second_derivative_transpose(int s, int t, const Inputs& x, const Form& v, const Form& w,
                                           Form& z) const override
    {
        inner_->apply_second_derivative_transpose(s, t, x, v, w, z);
        if ((s != 1 && t != 1) || !depends_on(1)) return;
        const Form& om = *x[1];
        const std::vector<Real> e = chain_->values(om);
        const std::size_t K = e.size();
        Form t1 = range()->zeros(), g = input(1)->zeros();
        std::vector<Real> c(K);
        if (s == 1 && t == 1) {
            const std::vector<Real> dv = chain_->pairs(om, v);
            // sum_k d_k(v) C_k^T w.
            for (std::size_t k = 0; k < K; ++k) c[k] = -dv[k] / (2 * e[k]);
            Form zt = input(1)->zeros();
            first_transpose(c, x, w, zt), z.axpy(1, zt);
            second_transpose(c, 1, 1, x, om, w, zt), z.axpy(1, zt);
            // sum_k (<C_k[v], w> + <D_k, w> d_k(v)) grad eps_k + <A_k, w> grad_u eps_k''[v, u].
            for (std::size_t k = 0; k < K; ++k) {
                const std::vector<Real> uk = unit(K, k);
                first(uk, x, om, t1);
                const Scalar p = owned_dot(t1, w);
                second(uk, 1, 1, x, om, om, t1);
                const Scalar q = owned_dot(t1, w);
                first(uk, x, v, t1);
                const Scalar rr = owned_dot(t1, w);
                second(uk, 1, 1, x, om, v, t1);
                const Scalar ss = owned_dot(t1, w);
                chain_->gradient(om, k, g);
                z.axpy(-(rr + ss) / (2 * e[k]) + (3 * p + q) * dv[k] / (4 * e[k] * e[k]), g);
                chain_->gradient(v, k, g);
                z.axpy(-p / (2 * e[k]), g);
            }
            return;
        }
        if (s == 1) {
            // v in omega, z in input t: sum_k d_k(v) B_k^T w.
            if (!depends_on(t)) return;
            const std::vector<Real> dv = chain_->pairs(om, v);
            for (std::size_t k = 0; k < K; ++k) c[k] = -dv[k] / (2 * e[k]);
            Form zt = input(t)->zeros();
            second_transpose(c, 1, t, x, om, w, zt);
            z.axpy(1, zt);
            return;
        }
        // v in input s, z in omega: sum_k <B_k[v], w> grad eps_k.
        if (!depends_on(s)) return;
        for (std::size_t k = 0; k < K; ++k) {
            second(unit(K, k), 1, s, x, om, v, t1);
            chain_->gradient(om, k, g);
            z.axpy(-owned_dot(t1, w) / (2 * e[k]), g);
        }
    }

    std::shared_ptr<const EpsilonChainExtrusion> with_inner(NaryPtr inner) const
    {
        return std::make_shared<const EpsilonChainExtrusion>(std::move(inner), chain_, part_);
    }

private:
    static std::vector<Real> unit(std::size_t n, std::size_t k)
    {
        std::vector<Real> u(n, Real(0));
        u[k] = 1;
        return u;
    }
    bool value() const noexcept { return part_ == FrozenExtrusionPart::Value; }
    // x with input 3 masked by W (the transposes).
    static Inputs masked_point(const Form& W, const Inputs& x, Form& tmp)
    {
        tmp = x[3]->copy();
        tmp.clear_data();
        mask_in_place(W, tmp);
        Inputs m = x;
        m[3] = &tmp;
        return m;
    }
    // sum_k c_k E_k,omega[o].
    void first(const std::vector<Real>& c, const Inputs& x, const Form& o, Form& y) const
    {
        Form W = chain_->space()->zeros();
        chain_->combine(c, W);
        if (value()) {
            inner_->derivative(1, x)->apply(o, y);
            y.clear_data();
            mask_in_place(W, y);
            return;
        }
        Form tmp = chain_->space()->zeros();
        inner_->derivative(1, masked_point(W, x, tmp))->apply(o, y);
    }
    // Its transpose: the covector cov of the output, into omega.
    void first_transpose(const std::vector<Real>& c, const Inputs& x, const Form& cov, Form& z) const
    {
        Form W = chain_->space()->zeros();
        chain_->combine(c, W);
        if (value()) {
            Form cm = cov.copy();
            cm.clear_data();
            mask_in_place(W, cm);
            inner_->derivative(1, x)->apply_transpose(cm, z);
            return;
        }
        Form tmp = chain_->space()->zeros();
        inner_->derivative(1, masked_point(W, x, tmp))->apply_transpose(cov, z);
    }
    // sum_k c_k (E_k)_st[a, b].
    void second(const std::vector<Real>& c, int s, int t, const Inputs& x, const Form& a, const Form& b,
                Form& y) const
    {
        Form W = chain_->space()->zeros();
        chain_->combine(c, W);
        if (value()) {
            inner_->apply_second_derivative(s, t, x, a, b, y);
            y.clear_data();
            mask_in_place(W, y);
            return;
        }
        Form tmp = chain_->space()->zeros();
        if (s == 3 || t == 3) {
            tmp = (s == 3 ? a : b).copy();
            tmp.clear_data();
            mask_in_place(W, tmp);
            inner_->apply_second_derivative(s, t, x, s == 3 ? tmp : a, t == 3 ? tmp : b, y);
            return;
        }
        inner_->apply_second_derivative(s, t, masked_point(W, x, tmp), a, b, y);
    }
    // sum_k c_k of the transposed second derivative: a in input s, the covector cov, z in input t.
    void second_transpose(const std::vector<Real>& c, int s, int t, const Inputs& x, const Form& a,
                          const Form& cov, Form& z) const
    {
        Form W = chain_->space()->zeros();
        chain_->combine(c, W);
        if (value()) {
            Form cm = cov.copy();
            cm.clear_data();
            mask_in_place(W, cm);
            inner_->apply_second_derivative_transpose(s, t, x, a, cm, z);
            return;
        }
        Form tmp = chain_->space()->zeros();
        if (s == 3) {
            tmp = a.copy();
            tmp.clear_data();
            mask_in_place(W, tmp);
            inner_->apply_second_derivative_transpose(s, t, x, tmp, cov, z);
            return;
        }
        if (t == 3) {
            inner_->apply_second_derivative_transpose(s, t, x, a, cov, z);
            z.clear_data();
            mask_in_place(W, z);
            return;
        }
        inner_->apply_second_derivative_transpose(s, t, masked_point(W, x, tmp), a, cov, z);
    }

    NaryPtr inner_;
    std::shared_ptr<const EpsilonChain> chain_;
    FrozenExtrusionPart part_;
};

} // namespace

EpsilonChain::EpsilonChain(std::shared_ptr<const InteriorKernel> kernel, const SpacePtr& range)
    : kernel_(std::move(kernel)), space_(range)
{
    const int nc = kernel_->components();
    for (int b = 0; b < 3; ++b)
        for (int c = 0; c < nc; ++c) {
            Form m = range->zeros();
            kernel_->epsilon_mask(b, c, m);
            PetscReal mx = 0;
            DECLIB_PETSC(VecNorm(m.global_vec(), NORM_INFINITY, &mx));
            if (mx == 0) continue;
            keys_.emplace_back(b, c);
            masks_.push_back(std::move(m));
        }
}

std::vector<Real> EpsilonChain::values(const Form& omega) const
{
    InteriorKernel::EpsilonTable t{};
    kernel_->epsilon_values(omega, t);
    std::vector<Real> e;
    for (const auto& [b, c] : keys_) e.push_back(t[b][c]);
    return e;
}

std::vector<Real> EpsilonChain::pairs(const Form& a, const Form& v) const
{
    InteriorKernel::EpsilonTable t{};
    kernel_->epsilon_pairs(a, v, t);
    std::vector<Real> d;
    for (const auto& [b, c] : keys_) d.push_back(t[b][c]);
    return d;
}

void EpsilonChain::gradient(const Form& a, std::size_t k, Form& out) const
{
    kernel_->epsilon_gradient(a, keys_.at(k).first, keys_.at(k).second, out);
}

void EpsilonChain::combine(const std::vector<Real>& c, Form& out) const
{
    out.fill(0);
    for (std::size_t k = 0; k < keys_.size(); ++k)
        if (c[k] != 0) out.axpy(c[k], masks_[k]);
}

NaryPtr with_approximate_linear(const NaryPtr& E, unsigned mask)
{
    if (const auto* e = dynamic_cast<const StatementExtrusion*>(E.get())) return e->with_mask(mask);
    if (const auto* m = dynamic_cast<const MixingExtrusion*>(E.get())) return m->with_mask(mask);
    if (const auto* c = dynamic_cast<const EpsilonChainExtrusion*>(E.get()))
        return c->with_inner(with_approximate_linear(c->inner(), mask));
    const auto* f = dynamic_cast<const FrozenExtrusion*>(E.get());
    if (!f) throw Error("with_approximate_linear: not a frozen extrusion node");
    return f->with_mask(mask);
}

NaryPtr make_limited_extrusion(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const InteriorKernel> kernel,
                               FrozenExtrusionPart part, FrozenExtrusionTraits traits, bool carrier)
{
    if (const auto& psi = ip->statements()) {
        traits.side_clip = true;
        return std::make_shared<const StatementExtrusion>(*ip, psi, part, traits, carrier, kernel->periodic(),
                                                          carrier                    ? "mixing ratio"
                                                          : kernel->volume_carrier() ? "volume carrier"
                                                                                     : "face bound");
    }
    return std::make_shared<const MixingExtrusion>(std::move(ip), std::move(kernel), part, traits, carrier);
}

NaryPtr make_frozen_extrusion(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const InteriorKernel> kernel,
                              FrozenExtrusionPart part, FrozenExtrusionTraits traits)
{
    if (const auto& psi = ip->statements())
        return std::make_shared<const StatementExtrusion>(*ip, psi, part, traits, false, kernel->periodic(), "");
    if (!traits.epsilon_chain)
        return std::make_shared<const FrozenExtrusion>(std::move(ip), std::move(kernel), part, traits);
    auto chain = std::make_shared<const EpsilonChain>(kernel, ip->range());
    NaryPtr inner = std::make_shared<const FrozenExtrusion>(std::move(ip), std::move(kernel), part, traits);
    return std::make_shared<const EpsilonChainExtrusion>(std::move(inner), std::move(chain), part);
}

} // namespace declib::detail
