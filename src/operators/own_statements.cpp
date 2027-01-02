#include "operators/own_statements.hpp"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "declib/core/error.hpp"
#include "declib/operators/bilinear_operator.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/linear_operator.hpp"
#include "ir/assemble.hpp"
#include "ir/compile.hpp"
#include "ir/evaluate.hpp"
#include "ir/lower.hpp"
#include "ir/builder.hpp"
#include "operators/composed_impl.hpp"

namespace declib::detail {

namespace {

ir::Program program_of(const LinearOperator& op, bool transpose)
{
    std::string why;
    std::optional<ir::Program> p = ir::lower_operator(op, transpose, &why);
    if (!p)
        throw Error(op.name() + ": " + (transpose ? "its transpose" : "it") +
                    " has no statements in the stencil representation" + (why.empty() ? why : " (" + why + ")"));
    return std::move(*p);
}

ir::Program program_of(const std::shared_ptr<const ExprNode>& n, OwnStatements::Part part, int s, Linearization rule,
                       bool keep_partials = false)
{
    using Part = OwnStatements::Part;
    std::string why;
    std::optional<ir::Program> p =
        ir::lower_call(part == Part::Value ? *n : *derivative_node(n, s, rule, part == Part::Adjoint, true), &why,
                       keep_partials);
    if (!p)
        throw Error(n->name + ": " +
                    (part == Part::Value ? std::string("it")
                                         : std::string(part == Part::Tangent ? "the derivative" : "the adjoint") +
                                               " in argument " + std::to_string(s)) +
                    " has no statements in the stencil representation" + (why.empty() ? why : " (" + why + ")"));
    return std::move(*p);
}

std::shared_ptr<const ExprNode> argument(const SpacePtr& V, const std::string& name)
{
    ExprNode a;
    a.kind = NodeKind::Argument;
    a.space = V;
    a.name = name;
    return std::make_shared<const ExprNode>(std::move(a));
}

// x with zero forms in place of the null ones (arguments that nothing reads).
std::vector<const Form*> filled(const ir::Program& p, const std::vector<const Form*>& x,
                                std::vector<std::unique_ptr<Form>>& zeros)
{
    std::vector<const Form*> r = x;
    for (const ir::Field& f : p.fields()) {
        if (f.role != ir::Role::Argument || r.at(static_cast<std::size_t>(f.argument))) continue;
        zeros.push_back(std::make_unique<Form>(f.space->zeros()));
        r[static_cast<std::size_t>(f.argument)] = zeros.back().get();
    }
    return r;
}

} // namespace

struct OwnStatements::Run {
    std::shared_ptr<const ir::CompiledProgram> kernels; // not grouped(): the host evaluator runs its program
    std::map<int, std::unique_ptr<Form>> zeros; // by node: arguments given as null that the kernel opens
};

OwnStatements::OwnStatements() = default;
OwnStatements::~OwnStatements() = default;

void OwnStatements::run(const Key& k, const MakeProgram& program, const std::vector<const Form*>& x, Form& y)
{
    std::unique_ptr<Run>& r = runs_[k];
    if (!r) {
        auto run = std::make_unique<Run>();
        const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(y.space().dm()));
        // A derivative stores its partials, for the next application at the same state.
        const bool keep = ir::keeps_partials();
        run->kernels = ir::compile(program(keep), comm);
        if (keep && run->kernels->program.steps().front().stored && !run->kernels->grouped())
            run->kernels = ir::compile(program(false), comm);
        r = std::move(run);
    }
    if (r->kernels->grouped()) {
        // By node: the arguments, the operator.
        std::vector<Form*> own(x.size() + 1, nullptr);
        own.back() = &y;
        std::vector<const Form*> in = x;
        for (const auto& [f, reach] : r->kernels->plan.groups.front().reads) {
            const ir::Field& fd = r->kernels->program.field(f);
            if (fd.role != ir::Role::Argument || in.at(static_cast<std::size_t>(fd.node))) continue;
            auto& zero = r->zeros[fd.node];
            if (!zero) zero = std::make_unique<Form>(fd.space->zeros());
            in[static_cast<std::size_t>(fd.node)] = zero.get();
        }
        r->kernels->run_group(0, in, own);
        return;
    }
    std::vector<std::unique_ptr<Form>> zeros;
    const ir::Program& p = r->kernels->program;
    ir::evaluate(p, filled(p, x, zeros), {&y});
    if (r->kernels->too_long) ir::count_launch_left_out();
}

void OwnStatements::run(const LinearOperator& op, bool transpose, const Form& x, Form& y)
{
    run({transpose ? Part::Adjoint : Part::Value, 0, Linearization::Exact}, [&](bool) { return program_of(op, transpose); },
        {&x}, y);
}

void OwnStatements::run(const MakeNode& node, Part part, int s, Linearization rule,
                        const std::vector<const Form*>& x, Form& y)
{
    if (part == Part::Value) {
        s = 0;
        rule = Linearization::Exact;
    }
    run({part, s, rule}, [&](bool keep) { return program_of(node(), part, s, rule, keep); }, x, y);
}

bool OwnStatements::compiled(Part part, int s, Linearization rule) const
{
    const auto it = runs_.find({part, s, rule});
    return it != runs_.end() && it->second && it->second->kernels->grouped();
}

Mat OwnStatements::assemble(const LinearOperator& op, MatType type)
{
    auto& matrix = matrices_[{Part::Value, 0, Linearization::Exact}];
    if (!matrix) {
        std::string why;
        matrix = ir::GeneratedJacobian::build(program_of(op, false), 0, why, false);
        if (!matrix) throw Error(op.name() + ": its statements give no matrix: " + why);
    }
    const Form x = op.domain()->zeros(); // read by no entry: A is linear
    return matrix->assemble({&x}, type, false);
}

bool OwnStatements::has_matrix(const MakeNode& node, int s, Linearization rule, std::string& why)
{
    const auto [it, fresh] = matrices_.try_emplace({Part::Tangent, s, rule});
    auto& matrix = it->second;
    if (fresh) {
        // The matrix of a node's statements, differentiated in argument s;
        // the host evaluator where the fill kernel cannot be built.
        const auto n = node();
        matrix = ir::GeneratedJacobian::build(program_of(n, Part::Value, s, rule), s, why, true);
        if (!matrix) matrix = ir::GeneratedJacobian::build(program_of(n, Part::Value, s, rule), s, why, false);
    }
    return matrix != nullptr;
}

Mat OwnStatements::assemble(const MakeNode& node, int s, Linearization rule, const std::vector<const Form*>& x,
                            MatType type)
{
    std::string why;
    if (!has_matrix(node, s, rule, why)) throw Error(node()->name + ": its statements give no matrix: " + why);
    const auto& matrix = matrices_[{Part::Tangent, s, rule}];
    std::vector<const Form*> at = x;
    std::unique_ptr<Form> zero;
    for (std::size_t q = 0; q < at.size(); ++q)
        if (!at[q]) {
            zero = std::make_unique<Form>(node()->inputs[q]->space->zeros());
            at[q] = zero.get();
        }
    return matrix->assemble(at, type, false);
}

namespace {

class FixedArgument final : public LinearOperator, public Lowerable {
public:
    FixedArgument(BilinearPtr B, int s, const Form& fixed, std::string name, std::function<bool(const Form&)> writes)
        : B_(std::move(B)), s_(s), fixed_(&fixed), name_(std::move(name)), writes_(std::move(writes))
    {
    }
    const SpacePtr& domain() const noexcept override { return s_ == 0 ? B_->right() : B_->left(); }
    const SpacePtr& range() const noexcept override { return B_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        if (s_ == 0)
            B_->apply(*fixed_, x, y);
        else
            B_->apply(x, *fixed_, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        check_args(x, y);
        B_->apply_statements_transpose(1 - s_, left(), right(), y, x, !writes_ || writes_(*fixed_));
    }
    Mat assemble(MatType type) const override { return B_->assemble_statements(1 - s_, left(), right(), type); }
    bool reads_boundary_data() const noexcept override { return B_->reads_data(1 - s_); }
    bool writes_boundary_data() const noexcept override { return B_->writes_data(); }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return name_; }
    using LinearOperator::lower_transpose;
    bool lower(ir::NodeBuilder& b) const override { return lower_fixed(*B_, s_, *fixed_, b); }
    std::optional<Expr> lower(const Coefficients& c, const Expr& x) const override
    {
        return lower_fixed(B_, s_, *fixed_, c, x);
    }
    std::optional<Expr> lower_transpose(const Coefficients& c, const Expr& y) const override
    {
        return lower_fixed_transpose(B_, s_, *fixed_, c, y);
    }

protected:
    PetscObjectState cache_key() const override { return fixed_->state(); }

private:
    const Form* left() const noexcept { return s_ == 0 ? fixed_ : nullptr; }
    const Form* right() const noexcept { return s_ == 0 ? nullptr : fixed_; }

    BilinearPtr B_;
    int s_;
    const Form* fixed_;
    std::string name_;
    std::function<bool(const Form&)> writes_;
};

} // namespace

bool lower_fixed(const BilinearOperator& B, int s, const Form& fixed, ir::NodeBuilder& b)
{
    if (b.inputs() != 1) return false;
    const int f = b.program().add_held_form(std::shared_ptr<const Form>(std::shared_ptr<const Form>(), &fixed),
                                            "the fixed argument", false);
    ir::NodeBuilder whole(b.program(), s == 0 ? std::vector<int>{f, b.input(0)} : std::vector<int>{b.input(0), f},
                          b.output());
    if (!B.lower(whole)) return false;
    b.take(whole);
    return true;
}

std::optional<Expr> lower_fixed(const BilinearPtr& B, int s, const Form& fixed, const Lowerable::Coefficients& c,
                                const Expr& x)
{
    const Expr* f = coefficient_expr(c, &fixed);
    if (!f) return std::nullopt;
    return s == 0 ? (*B)(*f, x) : (*B)(x, *f);
}

std::optional<Expr> lower_fixed_transpose(const BilinearPtr& B, int s, const Form& fixed,
                                          const Lowerable::Coefficients& c, const Expr& y)
{
    // The transposed bilinear operators give no data parts.
    if (B->reads_data(1 - s) || B->writes_data()) return std::nullopt;
    const Expr* f = coefficient_expr(c, &fixed);
    if (!f) return std::nullopt;
    return (*(s == 0 ? transpose_right(B) : transpose_left(B)))(*f, y);
}

OpPtr with_fixed_argument(BilinearPtr B, int s, const Form& fixed, std::string name,
                          std::function<bool(const Form&)> writes)
{
    return std::make_shared<const FixedArgument>(std::move(B), s, fixed, std::move(name), std::move(writes));
}

std::shared_ptr<const ExprNode> own_node(const LinearOperator& op)
{
    ExprNode n;
    n.kind = NodeKind::Linear;
    n.linear = OpPtr(OpPtr(), &op);
    n.space = op.range();
    n.inputs = {argument(op.domain(), "x")};
    n.name = op.name();
    return std::make_shared<const ExprNode>(std::move(n));
}

std::shared_ptr<const ExprNode> own_node(const BilinearOperator& op)
{
    ExprNode n;
    n.kind = NodeKind::Bilinear;
    n.bilinear = BilinearPtr(BilinearPtr(), &op);
    n.space = op.range();
    n.inputs = {argument(op.left(), "a"), argument(op.right(), "b")};
    n.name = op.name();
    return std::make_shared<const ExprNode>(std::move(n));
}

std::shared_ptr<const ExprNode> own_node(const NonlinearOperator& op)
{
    ExprNode n;
    n.kind = NodeKind::Nonlinear;
    n.nonlinear = NonlinearPtr(NonlinearPtr(), &op);
    n.space = op.range();
    n.inputs = {argument(op.domain(), "x")};
    n.name = op.name();
    return std::make_shared<const ExprNode>(std::move(n));
}

std::shared_ptr<const ExprNode> own_node(const NaryOperator& op)
{
    ExprNode n;
    n.kind = NodeKind::Nary;
    n.nary = NaryPtr(NaryPtr(), &op);
    n.space = op.range();
    for (int s = 0; s < op.num_inputs(); ++s) n.inputs.push_back(argument(op.input(s), "x" + std::to_string(s)));
    n.name = op.name();
    return std::make_shared<const ExprNode>(std::move(n));
}

bool lower_data_transpose(const ExprNode& node, int s, ir::NodeBuilder& b)
{
    const auto n = std::make_shared<const ExprNode>(node);
    const auto adjoint = derivative_node(n, s, Linearization::Exact, true);
    std::vector<int> inputs;
    for (int r = 0; r + 1 < b.inputs(); ++r) inputs.push_back(b.input(r));
    // The point in input s, whose values nothing reads. It has data: a field without them would read as zero beyond the
    // walls, and the derivative in them be lost.
    const SpacePtr& V = node.inputs[static_cast<std::size_t>(s)]->space;
    const int point = b.program().add_temporary(V, "the argument of " + node.name);
    b.program().set_exterior(point, ir::Exterior::Data);
    inputs.insert(inputs.begin() + s, point);
    inputs.push_back(b.input(b.inputs() - 1));
    ir::NodeBuilder a(b.program(), inputs, b.output());
    if (!adjoint->nary->lower(a)) return b.refuse(a.why().empty() ? node.name + " has no adjoint statements" : a.why());
    b.take(a);
    return true;
}

} // namespace declib::detail
