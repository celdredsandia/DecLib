// The frozen extrusion node E(s, omega; w, beta) of an interior product and its two transposes, with their
// derivatives in every input (see InteriorProduct::frozen_extrusion()).

#include "operators/frozen_extrusion.hpp"

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <petscmat.h>

#include "declib/core/error.hpp"
#include "detail/petsc.hpp"
#include "stag/interior.hpp"

namespace declib::detail {

namespace {

using Inputs = std::vector<const Form*>;

// The zero operator between two spaces.
class ZeroMap final : public LinearOperator {
public:
    ZeroMap(SpacePtr d, SpacePtr r) : d_(std::move(d)), r_(std::move(r)) {}
    const SpacePtr& domain() const noexcept override { return d_; }
    const SpacePtr& range() const noexcept override { return r_; }
    void apply(const Form&, Form& y) const override { y.fill(0); }
    void apply_transpose(const Form&, Form& x) const override { x.fill(0); }
    Mat assemble(MatType type) const override
    {
        const Form x = d_->zeros(), y = r_->zeros();
        PetscInt m, n;
        DECLIB_PETSC(VecGetLocalSize(y.global_vec(), &m));
        DECLIB_PETSC(VecGetLocalSize(x.global_vec(), &n));
        Mat A;
        DECLIB_PETSC(MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(x.global_vec())), &A));
        DECLIB_PETSC(MatSetSizes(A, m, n, PETSC_DETERMINE, PETSC_DETERMINE));
        DECLIB_PETSC(MatSetType(A, type));
        DECLIB_PETSC(MatSetPreallocationCOO(A, 0, nullptr, nullptr));
        DECLIB_PETSC(MatSetValuesCOO(A, nullptr, INSERT_VALUES));
        return A;
    }
    Mat assemble_transpose(MatType type) const override { return ZeroMap(r_, d_).assemble(type); }
    std::string name() const override { return "0"; }

private:
    SpacePtr d_, r_;
};

// A derivative of the node at a point it holds by reference: its action, transpose and (where the kernel has
// one) assembled matrix as functions of the point.
class AtPoint final : public LinearOperator {
public:
    using Map = std::function<void(const Inputs&, const Form&, Form&)>;
    using Assemble = std::function<Mat(const Inputs&, MatType)>;
    AtPoint(SpacePtr d, SpacePtr r, Inputs x, Map apply, Map transpose, Assemble assemble, Assemble assemble_t,
            std::string name)
        : d_(std::move(d)), r_(std::move(r)), x_(std::move(x)), apply_(std::move(apply)),
          transpose_(std::move(transpose)), assemble_(std::move(assemble)), assemble_t_(std::move(assemble_t)),
          name_(std::move(name))
    {
    }
    const SpacePtr& domain() const noexcept override { return d_; }
    const SpacePtr& range() const noexcept override { return r_; }
    void apply(const Form& x, Form& y) const override { apply_(x_, x, y); }
    void apply_transpose(const Form& y, Form& x) const override { transpose_(x_, y, x); }
    Mat assemble(MatType type) const override
    {
        if (assemble_) return assemble_(x_, type);
        if (assemble_t_) {
            Mat t = assemble_t_(x_, type), A;
            DECLIB_PETSC(MatTranspose(t, MAT_INITIAL_MATRIX, &A));
            MatDestroy(&t);
            return A;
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
                    FrozenExtrusionPart part, FrozenExtrusionTraits traits)
        : ip_(std::move(ip)), k_(std::move(k)), part_(part), t_(traits)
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
    bool has_exact_derivative(int s) const noexcept override
    {
        if (s == 0) return !t_.reads_side;
        if (s == 1) return !t_.reads_weights || t_.weights_exact;
        return true;
    }
    bool has_piecewise_derivative(int s) const noexcept override
    {
        if (s == 0) return !t_.reads_side || t_.side_piecewise;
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

    OpPtr derivative(int s, const Inputs& x) const override
    {
        if (s == 0) {
            if (t_.reads_side && !t_.side_piecewise)
                throw TypeError(name() + ": no derivative in the upwind side (a smooth switch or a block stencil)");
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
        if (s == 0) return t_.side_piecewise; // zero: the side is piecewise constant
        if (s == 1) {
            if (t == 1) return false; // the second derivative of the weights (not yet)
            return t_.weights_exact || t_.weights_piecewise;
        }
        return true; // (2, 3): bilinear; (2, 2), (3, 3): zero
    }

    void apply_second_derivative(int s, int t, const Inputs& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        check_second(s, t, "apply_second_derivative");
        if (!depends_on(s) || !depends_on(t) || s == 0 || t == 0 || s == t) {
            y.fill(0);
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
        const Form &a = *x[2], &b = *x[3];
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
        if (!depends_on(s) || !depends_on(t) || s == 0 || t == 0 || s == t) {
            z.fill(0);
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
                                               "d " + name() + " / d input " + std::to_string(s));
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
        return std::make_shared<const FrozenExtrusion>(ip_, k_, part_, t);
    }

private:
    std::shared_ptr<const InteriorProduct> ip_;
    std::shared_ptr<const InteriorKernel> k_;
    FrozenExtrusionPart part_;
    FrozenExtrusionTraits t_;
    std::vector<SpacePtr> in_;
    SpacePtr out_;
};

} // namespace

NaryPtr with_approximate_linear(const NaryPtr& E, unsigned mask)
{
    const auto* f = dynamic_cast<const FrozenExtrusion*>(E.get());
    if (!f) throw Error("with_approximate_linear: not a frozen extrusion node");
    return f->with_mask(mask);
}

NaryPtr make_frozen_extrusion(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const InteriorKernel> kernel,
                              FrozenExtrusionPart part, FrozenExtrusionTraits traits)
{
    return std::make_shared<const FrozenExtrusion>(std::move(ip), std::move(kernel), part, traits);
}

} // namespace declib::detail
