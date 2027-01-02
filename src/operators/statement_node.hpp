// Internal: graph nodes of several inputs that are nothing but their
// statements (lower()), and the maps that a graph gives in one of its
// arguments. An operator with a lowering in pieces is a small graph of
// such nodes.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "declib/operators/composed.hpp"
#include "operators/own_statements.hpp"

namespace declib::detail {

// A node whose value, derivatives and matrices all come from lower(). It
// writes no exterior values, and natural boundary data only where
// writes_data() says so. The flags of the inputs are the same on every rank.
class StatementNode : public NaryOperator {
public:
    struct Input {
        SpacePtr space;
        bool linear = false; // linear in this input with the others fixed
        bool exact = true;   // differentiable everywhere; otherwise by branch
        bool data = false;   // reads its natural boundary data
        bool read = true;    // false: the values do not depend on it
        bool flat = false;   // read by its sign only: the derivative by branch is zero
    };
    StatementNode(std::vector<Input> inputs, SpacePtr range, std::string name);

    int num_inputs() const noexcept override { return static_cast<int>(inputs_.size()); }
    const SpacePtr& input(int s) const override { return in(s).space; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const std::vector<const Form*>& x, Form& y) const override;
    bool is_linear_in(int s) const noexcept override { return in(s).linear || !in(s).read; }
    bool is_linear() const noexcept override { return inputs_.size() == 1 && in(0).linear; }
    bool depends_on(int s) const noexcept override { return in(s).read; }
    bool has_exact_derivative(int s) const noexcept override 
    {
        return is_linear_in(s) || (in(s).exact && !in(s).flat);
    }
    bool has_piecewise_derivative(int) const noexcept override { return true; }
    bool has_approximate_derivative(int) const noexcept override { return true; }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override;
    OpPtr piecewise_derivative(int s, const std::vector<const Form*>& x) const override { return derivative(s, x); }
    // Those of a node that is smooth in the arguments (twice_differentiable()), from the statements of the
    // derivative; else those of a multilinear node.
    bool has_second_derivative(int s, int t) const noexcept override;
    void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u,
                                 Form& y) const override;
    void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& w, Form& z) const override;
    bool reads_data(int s) const noexcept override { return in(s).data; }
    bool has_data_derivative(int) const noexcept override { return true; }
    std::string name() const override { return name_; }
    bool lower(ir::NodeBuilder& b) const override = 0;

protected:
    // Whether the values are a smooth function of all the arguments.
    virtual bool twice_differentiable() const noexcept { return false; }

private:
    friend class StatementDerivative;
    const Input& in(int s) const noexcept { return inputs_[static_cast<std::size_t>(s)]; }

    std::vector<Input> inputs_;
    SpacePtr range_;
    void second(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u, Form& y,
                bool transpose) const;

    std::string name_;
    mutable OwnStatements own_;
    mutable std::map<int, std::unique_ptr<OwnStatements>> tangents_; // of the derivative, by input
};

// The map of argument s of the graph G (one output) with the other arguments
// at `point` (held by reference; entry s, and any argument that the map does
// not read, may be null): x -> G(.., x, ..) where G is linear in it, or its
// derivative at point[s] with `derivative`. Its transpose is G's reverse
// sweep and its matrix G's assembled Jacobian.
OpPtr graph_argument(ComposedPtr G, int s, std::vector<const Form*> point, bool derivative, std::string name,
                     Linearization rule = Linearization::Exact);

// That map of output i of a graph as a graph of its own, one argument, for
// the lowering of the operators that hold a graph and a point.
ComposedPtr argument_graph(const ComposedOperator& G, std::size_t i, int s, const std::vector<const Form*>& point,
                           bool derivative, Linearization rule, const std::string& name);

} // namespace declib::detail
