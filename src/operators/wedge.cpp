#include "declib/operators/wedge.hpp"

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "stag/cup.hpp"
#include "detail/spaces.hpp"

namespace declib {

namespace {

std::vector<detail::FiberTerm> fiber_terms(FiberProduct::Kind kind, int ra, int rb)
{
    std::vector<detail::FiberTerm> t;
    switch (kind) {
    case FiberProduct::Kind::Scalar: t.push_back({0, 0, 0, 1}); break;
    case FiberProduct::Kind::Scale:
        for (int c = 0; c < rb; ++c) t.push_back({c, 0, c, 1});
        break;
    case FiberProduct::Kind::Dot:
        for (int c = 0; c < ra; ++c) t.push_back({0, c, c, 1});
        break;
    case FiberProduct::Kind::Cross:
        for (int i = 0; i < 3; ++i) {
            const int j = (i + 1) % 3, k = (i + 2) % 3;
            t.push_back({i, j, k, 1});
            t.push_back({i, k, j, -1});
        }
        break;
    }
    return t;
}

// b -> a ^ b or a -> a ^ b, assembled from the stencil.
class FixedWedge final : public LinearOperator {
public:
    FixedWedge(std::shared_ptr<const Wedge> w, std::shared_ptr<const detail::CupKernel> kernel, const Form& fixed,
               bool left)
        : w_(std::move(w)), kernel_(std::move(kernel)), fixed_(&fixed), left_(left)
    {
    }
    const SpacePtr& domain() const noexcept override { return left_ ? w_->right() : w_->left(); }
    const SpacePtr& range() const noexcept override { return w_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        if (left_)
            kernel_->apply(*fixed_, x, y);
        else
            kernel_->apply(x, *fixed_, y);
    }
    void apply_transpose(const Form& y, Form& x) const override { kernel_->apply_transpose(*fixed_, left_, y, x); }
    Mat assemble(MatType type) const override { return kernel_->assemble(*fixed_, left_, type); }
    bool reads_boundary_data() const noexcept override { return w_->reads_data(left_ ? 1 : 0); }
    bool writes_boundary_data() const noexcept override { return w_->writes_data(); }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return left_ ? "(a ^ .)" : "(. ^ b)"; }

protected:
    PetscObjectState cache_key() const override { return fixed_->state(); }

private:
    std::shared_ptr<const Wedge> w_;
    std::shared_ptr<const detail::CupKernel> kernel_;
    const Form* fixed_;
    bool left_;
};

void require(const Form& f, const SpacePtr& s, const std::string& who, const char* what)
{
    if (!f.space().same_type_as(*s))
        throw TypeError(who + ": " + what + " is a " + to_string(f.type()) + ", expected a " + to_string(s->type()));
}

} // namespace

// ---------------------------------------------------------------- schemes

std::shared_ptr<const CupProduct> CupProduct::create(Variant variant, BoundaryValues boundary)
{
    return std::shared_ptr<const CupProduct>(new CupProduct(variant, boundary));
}

std::string CupProduct::name() const { return variant_ == Variant::Plain ? "cup" : "cup-symmetrized"; }

bool CupProduct::supports(const FormType& left, const FormType& right, const GridMapping&) const
{
    return left.orientation == Orientation::Straight && right.orientation == Orientation::Straight;
}

std::shared_ptr<const AdjointCup> AdjointCup::create(CupProduct::Variant variant, BoundaryValues boundary)
{
    return std::shared_ptr<const AdjointCup>(new AdjointCup(variant, boundary));
}

std::string AdjointCup::name() const
{
    return variant_ == CupProduct::Variant::Plain ? "adjoint-cup-plain" : "adjoint-cup";
}

bool AdjointCup::supports(const FormType& left, const FormType& right, const GridMapping&) const
{
    return left.orientation != right.orientation;
}

std::shared_ptr<const WhitneyCup> WhitneyCup::create(BoundaryValues boundary)
{
    return std::shared_ptr<const WhitneyCup>(new WhitneyCup(boundary));
}

std::string WhitneyCup::name() const { return "whitney-cup"; }

bool WhitneyCup::supports(const FormType& left, const FormType& right, const GridMapping&) const
{
    return left.orientation == Orientation::Twisted && right.orientation == Orientation::Twisted;
}

// ---------------------------------------------------------------- fibers

FiberProduct::FiberProduct(Kind kind) noexcept : kind_(kind) {}
FiberProduct FiberProduct::scalar() noexcept { return FiberProduct(Kind::Scalar); }
FiberProduct FiberProduct::dot() noexcept { return FiberProduct(Kind::Dot); }
FiberProduct FiberProduct::cross() noexcept { return FiberProduct(Kind::Cross); }
FiberProduct FiberProduct::scale() noexcept { return FiberProduct(Kind::Scale); }

Bundle FiberProduct::result(const Bundle& left, const Bundle& right) const
{
    switch (kind_) {
    case Kind::Scalar:
        if (left.rank() != 1 || right.rank() != 1) throw TypeError("FiberProduct::scalar needs scalar forms");
        return Bundle::scalar();
    case Kind::Scale:
        if (left.rank() != 1) throw TypeError("FiberProduct::scale needs a scalar left argument");
        return right;
    case Kind::Dot:
        if (left.rank() != right.rank()) throw TypeError("FiberProduct::dot needs fibers of equal rank");
        return Bundle::scalar();
    case Kind::Cross:
        if (left.rank() != 3 || right.rank() != 3) throw TypeError("FiberProduct::cross needs rank-3 fibers");
        return left.kind() == right.kind() ? left : Bundle::trivial(3);
    }
    return Bundle::scalar();
}

// ---------------------------------------------------------------- wedge

Wedge::Wedge(SpacePtr left, SpacePtr right, std::shared_ptr<const WedgeScheme> scheme, FiberProduct fiber)
    : left_(std::move(left)), right_(std::move(right)), scheme_(std::move(scheme)), fiber_(fiber)
{
    const DiscreteManifold& M = left_->manifold();
    if (&right_->manifold() != &M) throw TypeError("Wedge: spaces on different manifolds");
    detail::require_domain_space(*left_, "Wedge");
    detail::require_domain_space(*right_, "Wedge");
    const FormType& a = left_->type();
    const FormType& b = right_->type();
    if (a.degree + b.degree > M.dimension())
        throw TypeError("Wedge: degree " + std::to_string(a.degree + b.degree) + " exceeds the dimension");
    if (!scheme_->supports(a, b, M.mapping()))
        throw TypeError("Wedge: scheme " + scheme_->name() + " does not support " + to_string(a) + " ^ " +
                        to_string(b));
    const Bundle rb = fiber_.result(a.bundle, b.bundle);
    range_ = M.space(FormType{a.degree + b.degree, product_orientation(a.orientation, b.orientation), rb});
    const auto terms = fiber_terms(fiber_.kind(), a.bundle.rank(), b.bundle.rank());
    const bool trace = scheme_->boundary_values() == BoundaryValues::Trace;
    if (const auto* cup = dynamic_cast<const CupProduct*>(scheme_.get()))
        kernel_ = std::make_shared<const detail::CupKernel>(detail::make_cup_kernel(
            *left_, *right_, *range_, cup->variant() == CupProduct::Variant::Symmetrized, terms, trace));
    else if (const auto* adj = dynamic_cast<const AdjointCup*>(scheme_.get()))
        kernel_ = std::make_shared<const detail::CupKernel>(detail::make_adjoint_cup_kernel(
            *left_, *right_, *range_, adj->variant() == CupProduct::Variant::Symmetrized, terms, trace));
    else if (dynamic_cast<const WhitneyCup*>(scheme_.get()))
        kernel_ = std::make_shared<const detail::CupKernel>(
            detail::make_whitney_cup_kernel(*left_, *right_, *range_, terms, trace));
    else
        throw TypeError("Wedge: unknown scheme " + scheme_->name());
}

std::shared_ptr<const Wedge> Wedge::create(SpacePtr left, SpacePtr right, std::shared_ptr<const WedgeScheme> scheme,
                                           FiberProduct fiber)
{
    if (!left || !right || !scheme) throw Error("Wedge: null argument");
    return std::shared_ptr<const Wedge>(new Wedge(std::move(left), std::move(right), std::move(scheme), fiber));
}

const WedgeScheme& Wedge::scheme() const noexcept { return *scheme_; }
const SpacePtr& Wedge::left() const noexcept { return left_; }
const SpacePtr& Wedge::right() const noexcept { return right_; }
const SpacePtr& Wedge::range() const noexcept { return range_; }

void Wedge::apply(const Form& a, const Form& b, Form& c) const
{
    require(a, left_, name(), "first argument");
    require(b, right_, name(), "second argument");
    require(c, range_, name(), "output");
    kernel_->apply(a, b, c);
}

OpPtr Wedge::fix_left(const Form& a) const
{
    require(a, left_, name(), "fixed argument");
    return std::make_shared<const FixedWedge>(std::static_pointer_cast<const Wedge>(shared_from_this()), kernel_, a,
                                              true);
}

OpPtr Wedge::fix_right(const Form& b) const
{
    require(b, right_, name(), "fixed argument");
    return std::make_shared<const FixedWedge>(std::static_pointer_cast<const Wedge>(shared_from_this()), kernel_, b,
                                              false);
}

std::string Wedge::name() const { return "Wedge(" + scheme_->name() + ")"; }

bool Wedge::reads_data(int s) const noexcept { return kernel_->reads_outside(s == 0); }

bool Wedge::writes_data() const noexcept { return kernel_->writes_boundary(); }

bool Wedge::lower(ir::NodeBuilder& b) const { return kernel_->lower(b); }

} // namespace declib
