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

// A derivative of the node at a point it holds by reference: its action, transpose and (where its
// statements give one) assembled matrix as functions of the point.
class AtPoint final : public LinearOperator {
public:
    using Map = std::function<void(const Inputs&, const Form&, Form&)>;
    using Assemble = std::function<Mat(const Inputs&, MatType)>;
    using Pattern = std::function<std::shared_ptr<_p_Mat>()>;
    // `data`: apply() writes the data part of its result too (NaryOperator::writes_data() of the node).
    AtPoint(SpacePtr d, SpacePtr r, Inputs x, Map apply, Map transpose, Assemble assemble, std::string name,
            bool data, Pattern pattern = {})
        : d_(std::move(d)), r_(std::move(r)), x_(std::move(x)), apply_(std::move(apply)),
          transpose_(std::move(transpose)), assemble_(std::move(assemble)), name_(std::move(name)), data_(data), pattern_(std::move(pattern))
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
        if (Mat A = assemble_(x_, type)) return A;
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
    Assemble assemble_;
    std::string name_;
    bool data_;
    Pattern pattern_;
    mutable Mat probed_ = nullptr; // of probe(), at the point's state probed_key_, in type_
    mutable PetscObjectState probed_key_ = 0;
    mutable std::string type_;
};

// Input indices: 0 the side s, 1 the weights omega, 2 and 3 the two linear inputs a and b of the part:
//   Value                E(s, omega; w, beta)        (a, b) = (w, beta)  in the range
//   TransposeInVelocity  A(beta)^T y                 (a, b) = (beta, y)  in the vector space
//   TransposeInForm      (beta -> E(.; w, beta))^T y (a, b) = (w, y)     in the form space
// and 4 the carrier rho of a mixing ratio.
//
// The frozen extrusion node by its statements (ExtrusionStatements): its value and every derivative the program of
// one step. Each part is the gradient of Psi = <y, E(s, omega; w, beta; rho)> in the slot of its output (y for the
// value, w and beta for the transposes); a derivative of it is a gradient of a derivative of Psi, its transpose
// another. FrozenExtrusionTraits say which of them are derivatives everywhere, the others are those of the active branch.
class StatementExtrusion final : public NaryOperator {
public:
    using Psi = ExtrusionStatements;

    StatementExtrusion(const InteriorProduct& ip, std::shared_ptr<const Psi> psi, FrozenExtrusionPart part,
                       FrozenExtrusionTraits traits, bool carrier, bool periodic, const char* limiter)
        : psi_(std::move(psi)), part_(part), t_(traits), carrier_(carrier), periodic_(periodic), what_(limiter)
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
    bool has_piecewise_derivative(int) const noexcept override { return true; }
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
            "d " + name() + " / d input " + std::to_string(s), writes_data(),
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
        return s >= 0 && t >= 0 && s < num_inputs() && t < num_inputs();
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
        return !depends_on(s) || (s == 0 && !t_.side_exact && !t_.side_clip);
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
    const auto* e = dynamic_cast<const StatementExtrusion*>(E.get());
    if (!e) throw Error("with_approximate_linear: not a frozen extrusion node");
    return e->with_mask(mask);
}

NaryPtr make_frozen_extrusion(const InteriorProduct& ip, FrozenExtrusionPart part, FrozenExtrusionTraits traits,
                              const char* limiter)
{
    traits.affine = ip.kernel()->reads_reference();
    return std::make_shared<const StatementExtrusion>(ip, ip.statements(), part, traits,
                                                      ip.mixing_ratio().carrier != nullptr, ip.kernel()->periodic(), limiter);
}

} // namespace declib::detail
