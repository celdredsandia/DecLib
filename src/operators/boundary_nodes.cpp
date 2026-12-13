#include "declib/operators/boundary_nodes.hpp"

#include <string>
#include <utility>

#include "declib/core/error.hpp"
#include "declib/operators/essential.hpp"
#include "detail/petsc.hpp"

namespace declib {

namespace {

// x with data taken from a second input: the exterior values of a form of
// the same type, or the natural data of a form of the boundary space.
class WithData final : public NaryOperator {
public:
    enum class What { Exterior, Natural };

    WithData(SpacePtr x, SpacePtr data, What what) : what_(what)
    {
        in_ = {std::move(x), std::move(data)};
    }
    int num_inputs() const noexcept override { return 2; }
    const SpacePtr& input(int s) const override { return in_.at(static_cast<std::size_t>(s)); }
    const SpacePtr& range() const noexcept override { return in_[0]; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        const Form& a = *x[0];
        const Form& d = *x[1];
        DECLIB_PETSC(VecCopy(a.global_vec(), y.global_vec()));
        if (what_ == What::Exterior) {
            y.copy_boundary_values_from(a);
            y.set_exterior_values(d);
        } else {
            y.set_exterior_values(a);
            y.set_boundary_values(d);
        }
    }
    bool is_linear_in(int s) const noexcept override { return s == 0; }
    bool has_exact_derivative(int s) const noexcept override { return s == 0; }
    bool has_approximate_derivative(int s) const noexcept override { return s == 0; }
    OpPtr derivative(int s, const std::vector<const Form*>&) const override
    {
        if (s == 0) return identity(in_[0]);
        throw TypeError(name() + ": boundary data have no derivative");
    }
    std::string name() const override
    {
        return what_ == What::Exterior ? "with_exterior_values" : "with_boundary_values";
    }

private:
    What what_;
    std::vector<SpacePtr> in_;
};

// x with the natural data its space declares.
class WithNatural final : public NaryOperator {
public:
    explicit WithNatural(SpacePtr x) : x_(std::move(x)) {}
    int num_inputs() const noexcept override { return 1; }
    const SpacePtr& input(int) const override { return x_; }
    const SpacePtr& range() const noexcept override { return x_; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        DECLIB_PETSC(VecCopy(x[0]->global_vec(), y.global_vec()));
        y.set_exterior_values(*x[0]);
        y.clear_boundary_values();
        set_natural_values(*x_, y);
    }
    bool is_linear() const noexcept override { return true; }
    bool is_linear_in(int) const noexcept override { return true; }
    OpPtr derivative(int, const std::vector<const Form*>&) const override { return identity(x_); }
    std::string name() const override { return "with_natural_values"; }

private:
    SpacePtr x_;
};

// The strong inflow condition of a SkewLieDerivative.
class InflowImposition final : public NonlinearOperator {
public:
    explicit InflowImposition(std::shared_ptr<const SkewLieDerivative> L) : L_(std::move(L))
    {
        Form keep = L_->domain()->zeros();
        keep.fill(1);
        keep.axpy(-1, L_->inflow_cells());
        J_ = diagonal(std::move(keep));
    }
    const SpacePtr& domain() const override { return L_->domain(); }
    const SpacePtr& range() const override { return L_->domain(); }
    void apply(const Form& x, Form& y) const override
    {
        DECLIB_PETSC(VecCopy(x.global_vec(), y.global_vec()));
        y.copy_boundary_values_from(x);
        y.set_exterior_values(x);
        L_->impose_inflow(y);
    }
    OpPtr jacobian(const Form&) const override { return J_; }
    // Affine: the inflow data are the exterior values of the input.
    bool has_second_derivative() const noexcept override { return true; }
    void apply_second_derivative(const Form&, const Form&, const Form&, Form& y) const override { y.fill(0); }
    void apply_second_derivative_transpose(const Form&, const Form&, const Form&, Form& z) const override
    {
        z.fill(0);
    }
    using NonlinearOperator::apply_second_derivative;
    using NonlinearOperator::apply_second_derivative_transpose;
    std::string name() const override { return "impose_inflow(" + L_->name() + ")"; }

private:
    std::shared_ptr<const SkewLieDerivative> L_;
    OpPtr J_;
};

void require(const Expr& x, const char* who)
{
    if (!x) throw TypeError(std::string(who) + ": empty expression");
}

std::vector<BoundaryRegion> essential_regions(const FormSpace& V, const char* who)
{
    std::vector<BoundaryRegion> regions;
    for (const EssentialCondition& c : V.essential_conditions()) regions.push_back(c.region);
    if (regions.empty())
        throw TypeError(std::string(who) + ": the space " + to_string(V.type()) + " has no essential conditions");
    return regions;
}

} // namespace

Expr with_exterior_values(const Expr& x, const Expr& data)
{
    require(x, "with_exterior_values");
    require(data, "with_exterior_values");
    if (!data.space()->same_type_as(*x.space()))
        throw TypeError("with_exterior_values: " + data.name() + " is a " + to_string(data.space()->type()) +
                        ", not a " + to_string(x.space()->type()));
    return (*std::make_shared<const WithData>(x.space(), data.space(), WithData::What::Exterior))({x, data});
}

Expr with_boundary_values(const Expr& x, const Expr& g)
{
    require(x, "with_boundary_values");
    require(g, "with_boundary_values");
    const SpacePtr& V = x.space();
    if (V->is_boundary() || V->cells().complex == Complex::Primal)
        throw TypeError("with_boundary_values: " + x.name() + " (a " + to_string(V->type()) +
                        ") is hosted on the primal complex and takes essential values (with_essential_values())");
    const SpacePtr B = V->boundary_space();
    if (!g.space()->same_type_as(*B))
        throw TypeError("with_boundary_values: " + g.name() + " is a " + to_string(g.space()->type()) +
                        ", not a form of the boundary space of " + x.name());
    return (*std::make_shared<const WithData>(V, g.space(), WithData::What::Natural))({x, g});
}

Expr with_natural_values(const Expr& x)
{
    require(x, "with_natural_values");
    if (!has_natural_values(*x.space()))
        throw TypeError("with_natural_values: the space of " + x.name() + " (a " + to_string(x.space()->type()) +
                        ") declares no natural data");
    return (*std::make_shared<const WithNatural>(x.space()))({x});
}

Expr with_essential_values(const Expr& x, const Expr& g, const std::vector<BoundaryRegion>& regions)
{
    require(x, "with_essential_values");
    require(g, "with_essential_values");
    if (!g.space()->same_type_as(*x.space()))
        throw TypeError("with_essential_values: " + g.name() + " is a " + to_string(g.space()->type()) + ", not a " +
                        to_string(x.space()->type()));
    const OpPtr P = boundary_projection(x.space(), regions);
    // P x + (I - P) g = P (x - g) + g.
    return (*P)(x - g) + g;
}

Expr with_essential_values(const Expr& x, const Expr& g)
{
    require(x, "with_essential_values");
    return with_essential_values(x, g, essential_regions(*x.space(), "with_essential_values"));
}

Expr with_essential_values(const Expr& x)
{
    require(x, "with_essential_values");
    const auto regions = essential_regions(*x.space(), "with_essential_values");
    Form g = x.space()->zeros();
    set_essential_values(*x.space(), g);
    return with_essential_values(x, Expr::constant(std::move(g), "essential values"), regions);
}

Expr impose_inflow(std::shared_ptr<const SkewLieDerivative> L, const Expr& alpha)
{
    require(alpha, "impose_inflow");
    if (!L) throw TypeError("impose_inflow: null operator");
    if (!alpha.space()->same_type_as(*L->domain()))
        throw TypeError("impose_inflow: " + alpha.name() + " is not in the domain of " + L->name());
    return (*std::make_shared<const InflowImposition>(std::move(L)))(alpha);
}

} // namespace declib
