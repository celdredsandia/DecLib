#include "operators/own_statements.hpp"

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/operators/linear_operator.hpp"
#include "ir/assemble.hpp"
#include "ir/compile.hpp"
#include "ir/evaluate.hpp"
#include "ir/lower.hpp"

namespace declib::detail {

namespace {

ir::Program program_of(const LinearOperator& op, bool transpose)
{
    std::optional<ir::Program> p = ir::lower_operator(op, transpose);
    if (!p)
        throw Error(op.name() + ": " + (transpose ? "its transpose" : "it") +
                    " has no statements in the stencil representation");
    return std::move(*p);
}

} // namespace

struct OwnStatements::Run {
    std::shared_ptr<const ir::CompiledProgram> kernels; // null: the host evaluator runs `host`
    std::optional<ir::Program> host;
};

OwnStatements::OwnStatements() = default;
OwnStatements::~OwnStatements() = default;

void OwnStatements::run(const LinearOperator& op, bool transpose, const Form& x, Form& y)
{
    std::unique_ptr<Run>& r = runs_[transpose ? 1 : 0];
    if (!r) {
        auto run = std::make_unique<Run>();
        const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(op.range()->dm()));
        auto cp = ir::compile(program_of(op, transpose), comm);
        if (cp->grouped())
            run->kernels = std::move(cp);
        else
            run->host.emplace(program_of(op, transpose));
        r = std::move(run);
    }
    if (r->kernels)
        r->kernels->run_group(0, {&x, nullptr}, {nullptr, &y}); // by node: the argument, the operator
    else
        ir::evaluate(*r->host, {&x}, {&y});
}

bool OwnStatements::compiled(bool transpose) const
{
    const auto& r = runs_[transpose ? 1 : 0];
    return r && r->kernels;
}

Mat OwnStatements::assemble(const LinearOperator& op, MatType type)
{
    if (!matrix_) {
        std::string why;
        matrix_ = ir::GeneratedJacobian::build(program_of(op, false), why, false);
        if (!matrix_) throw Error(op.name() + ": its statements give no matrix: " + why);
    }
    const Form x = op.domain()->zeros(); // read by no entry: A is linear
    return matrix_->assemble({&x}, type, false);
}

} // namespace declib::detail
