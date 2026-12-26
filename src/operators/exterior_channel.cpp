#include "operators/exterior_channel.hpp"

#include <array>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/detail/layout.hpp"
#include "ir/assemble.hpp"
#include "ir/builder.hpp"
#include "operators/composed_impl.hpp"

namespace declib::detail {

namespace {

// beta -> e(beta): zero inside the domain, and as exterior values what the rows S give from the cells of beta inside.
class ExteriorRows final : public LinearOperator {
public:
    ExteriorRows(StencilOp S, SpacePtr from, SpacePtr to) : S_(std::move(S)), from_(std::move(from)), to_(std::move(to)) {}
    const SpacePtr& domain() const noexcept override { return from_; }
    const SpacePtr& range() const noexcept override { return to_; }
    void apply(const Form&, Form&) const override { throw Error(name() + ": evaluated by its statements only"); }
    void apply_transpose(const Form&, Form&) const override
    {
        throw Error(name() + ": evaluated by its statements only");
    }
    bool writes_exterior_values() const noexcept override { return true; }
    std::string name() const override { return "exterior values from the boundary"; }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (!ir::lower_zero(b)) return false;
        ir::Program& p = b.program();
        const int n = from_->manifold().dimension(), x = b.input(0);
        std::array<unsigned, 8> axes_of{};
        for (unsigned m = 0; m < (1u << n); ++m) axes_of[static_cast<std::size_t>(stag::detail::stratum_index(m, n))] = m;
        for (const auto& row : S_.rows)
            for (int c = 0; c < S_.ncomp; ++c) {
                ir::Ref v = p.constant(0);
                for (const auto& t : row.terms) {
                    const unsigned src = axes_of[static_cast<std::size_t>(t.src)];
                    const ir::Offset o{t.off[0], t.off[1], t.off[2]};
                    v = p.add(v, p.multiply(p.constant(t.coef), p.guard(p.read(x, src, c, o), x, src, o)));
                }
                for (const auto& t : row.terms)
                    v = p.guard(v, x, axes_of[static_cast<std::size_t>(t.src)], {t.off[0], t.off[1], t.off[2]},
                                ir::guard_ghosted);
                b.assign_exterior(row.dst_axes, c, v);
            }
        return true;
    }

private:
    StencilOp S_;
    SpacePtr from_, to_;
};

} // namespace

ExteriorMatrix::ExteriorMatrix(const ExprNode& n, int s, const StencilOp& S, const FormSpace& from)
{
    const Expr beta = Expr::argument(from.shared_from_this(), "beta");
    std::vector<Expr> args;
    ExprNode m = n;
    for (std::size_t q = 0; q < n.inputs.size(); ++q) {
        const SpacePtr& V = n.inputs[q]->space;
        in_.push_back(V);
        if (static_cast<int>(q) == s) {
            m.inputs[q] = (*std::make_shared<const ExteriorRows>(S, from.shared_from_this(), V))(beta).node();
            continue;
        }
        args.push_back(Expr::argument(V, "x" + std::to_string(q)));
        m.inputs[q] = args.back().node();
    }
    in_[static_cast<std::size_t>(s)] = from.shared_from_this();
    args.insert(args.begin() + s, beta);
    const auto G = ComposedOperator::create(Expr(std::make_shared<const ExprNode>(std::move(m))), args,
                                            n.name + " from the boundary", ComposedOptions{Evaluation::PerNode});
    std::string why;
    J_ = ir::GeneratedJacobian::build(*G, 0, s, why, true, true);
    if (!J_) J_ = ir::GeneratedJacobian::build(*G, 0, s, why, false, true);
    if (!J_) throw Error(n.name + ": its statements give no matrix of the exterior values: " + why);
}

Mat ExteriorMatrix::assemble(const std::vector<const Form*>& x, MatType type) const
{
    std::vector<const Form*> at = x;
    std::vector<std::unique_ptr<Form>> zeros;
    for (std::size_t q = 0; q < in_.size(); ++q) {
        if (q < at.size() && at[q]) continue;
        zeros.push_back(std::make_unique<Form>(in_[q]->zeros()));
        if (q < at.size()) at[q] = zeros.back().get();
        else at.push_back(zeros.back().get());
    }
    return J_->assemble(at, type, false);
}

} // namespace declib::detail
