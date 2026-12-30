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

// A derivative of the node at a point it holds by reference: its action, transpose and (where the kernel has
// one) assembled matrix as functions of the point.
class AtPoint final : public LinearOperator {
public:
    using Map = std::function<void(const Inputs&, const Form&, Form&)>;
    using Assemble = std::function<Mat(const Inputs&, MatType)>;
    using Pattern = std::function<std::shared_ptr<_p_Mat>()>;
    // `data`: apply() writes the data part of its result too (NaryOperator::writes_data() of the node).
    AtPoint(SpacePtr d, SpacePtr r, Inputs x, Map apply, Map transpose, Assemble assemble, Assemble assemble_t,
            std::string name, bool data, Pattern pattern = {})
        : d_(std::move(d)), r_(std::move(r)), x_(std::move(x)), apply_(std::move(apply)),
          transpose_(std::move(transpose)), assemble_(std::move(assemble)), assemble_t_(std::move(assemble_t)),
          name_(std::move(name)), data_(data), pattern_(std::move(pattern))
    {
    }
    ~AtPoint() override { MatDestroy(&probed_); }
    AtPoint(const AtPoint&) = delete;
    AtPoint& operator=(const AtPoint&) = delete;
    const SpacePtr& domain() const noexcept override { return d_; }
    const SpacePtr& range() const noexcept override { return r_; }
    void apply(const Form& x, Form& y) const override { apply_(x_, x, y); }
    bool writes_boundary_data() const noexcept override { return data_; }
    bool writes_exterior_values() const noexcept override { return data_; }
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
        // From applications, tens to hundreds of them: kept while the point stays as it is.
        const PetscObjectState key = cache_key();
        std::string t = type; // a matrix's own type names its number of ranks ("seqaij"), a request need not
        if (t.rfind("seq", 0) == 0 || t.rfind("mpi", 0) == 0) t.erase(0, 3);
        if (!probed_ || key != probed_key_ || t != type_) {
            MatDestroy(&probed_);
            probed_ = probe(type);
            probed_key_ = key;
            type_ = t;
        }
        Mat A;
        DECLIB_PETSC(MatDuplicate(probed_, MAT_COPY_VALUES, &A));
        return A;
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
    // By coloring in the node's dependency pattern (one application per color), checked on a probe; else column by
    // column.
    Mat probe(MatType type) const
    {
        if (pattern_) {
            if (const auto P = pattern_()) {
                Mat M = assemble_in_pattern(*this, P.get(), type);
                if (acts_as(*this, M)) return M;
                MatDestroy(&M);
            }
        }
        return LinearOperator::assemble(type);
    }

    SpacePtr d_, r_;
    Inputs x_;
    Map apply_, transpose_;
    Assemble assemble_, assemble_t_;
    std::string name_;
    bool data_;
    Pattern pattern_;
    mutable Mat probed_ = nullptr; // of probe(), at the point's state probed_key_, in type_
    mutable PetscObjectState probed_key_ = 0;
    mutable std::string type_;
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

    OpPtr derivative(int s, const Inputs& x) const override
    {
        if (s == 0) {
            if (t_.reads_side && !t_.side_piecewise)
                throw TypeError(name() + ": no derivative in the upwind side (a smooth switch on a block stencil "
                                         "next to walls)");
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
        // Zero with the sign switch (the side is piecewise constant).
        if (s == 0) return t_.side_piecewise;
        // (omega, omega): the second derivative of the weights; (omega, linear input): the first.
        if (s == 1) return weights;
        return true; // (2, 3): bilinear; (2, 2), (3, 3): zero
    }

    void apply_second_derivative(int s, int t, const Inputs& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        check_second(s, t, "apply_second_derivative");
        if (!depends_on(s) || !depends_on(t) || (s == t && s >= 2) || s == 0 || t == 0) {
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
        if (!depends_on(s) || !depends_on(t) || (s == t && s >= 2) || s == 0 || t == 0) {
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
                                               "d " + name() + " / d input " + std::to_string(s), writes_data(),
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
                                               "d " + name() + " / d input " + std::to_string(s), writes_data(),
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

    bool is_linear_in(int s) const noexcept override
    {
        if (s == 2 || s == 3) return !(t_.affine && slot(s) == Psi::Beta);
        return !depends_on(s);
    }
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
            [self, sl, out](const Inputs& p, MatType type) {
                return self->psi_->assemble(out, sl, self->point(p), {}, type);
            },
            AtPoint::Assemble{}, "d " + name() + " / d input " + std::to_string(s), writes_data(),
            has_dense_derivative(s) ? AtPoint::Pattern{}
                                    : AtPoint::Pattern{[self, sl, out, x] {
                                          return self->psi_->pattern(out, sl, self->point(x));
                                      }});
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

} // namespace

NaryPtr with_approximate_linear(const NaryPtr& E, unsigned mask)
{
    if (const auto* e = dynamic_cast<const StatementExtrusion*>(E.get())) return e->with_mask(mask);
    if (const auto* m = dynamic_cast<const MixingExtrusion*>(E.get())) return m->with_mask(mask);
    const auto* f = dynamic_cast<const FrozenExtrusion*>(E.get());
    if (!f) throw Error("with_approximate_linear: not a frozen extrusion node");
    return f->with_mask(mask);
}

NaryPtr make_limited_extrusion(std::shared_ptr<const InteriorProduct> ip, std::shared_ptr<const InteriorKernel> kernel,
                               FrozenExtrusionPart part, FrozenExtrusionTraits traits, bool carrier)
{
    if (const auto& psi = ip->statements()) {
        traits.side_clip = true;
        traits.affine = kernel->reads_reference();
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
    if (const auto& psi = ip->statements()) {
        traits.affine = kernel->reads_reference();
        return std::make_shared<const StatementExtrusion>(*ip, psi, part, traits, false, kernel->periodic(), "");
    }
    return std::make_shared<const FrozenExtrusion>(std::move(ip), std::move(kernel), part, traits);
}

} // namespace declib::detail
