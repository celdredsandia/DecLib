// Internal: what an operator's lower() writes its statements with.
#pragma once

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "ir/program.hpp"

namespace declib {
class ComposedOperator;
} // namespace declib

namespace declib::detail {
struct StencilOp;
} // namespace declib::detail

namespace declib::ir {

// The lowering of one graph node: the fields of its inputs and of its
// output, the scalar DAG of the program, and the statements collected so
// far. The statements join the program only when the operator's lower()
// returns true.
class NodeBuilder {
public:
    NodeBuilder(Program& p, std::vector<int> inputs, int output)
        : program_(p), inputs_(std::move(inputs)), output_(output)
    {
    }

    [[nodiscard]] Program& program() noexcept { return program_; }
    [[nodiscard]] int dimension() const noexcept { return program_.dimension(); }
    [[nodiscard]] int inputs() const noexcept { return static_cast<int>(inputs_.size()); }
    [[nodiscard]] int input(int s) const { return inputs_.at(static_cast<std::size_t>(s)); }
    // One more input: a field that the operator holds itself.
    void add_input(int field) { inputs_.push_back(field); }
    [[nodiscard]] int output() const noexcept { return output_; }
    [[nodiscard]] const Field& field(int f) const { return program_.field(f); }

    // output[stratum, component](p) = value over the owned cells; of an output on the boundary, over its cells in
    // the walls, and zero elsewhere.
    void assign(unsigned stratum, int component, Ref value)
    {
        statements_.push_back(Statement{output_, stratum, component, Region{}, in_place(stratum, value)});
    }

    // output[stratum, component](p) = value on the cells outside the domain
    // (its data part, Region::Kind::Outside; a form on the boundary has none).
    void assign_outside(unsigned stratum, int component, Ref value)
    {
        if (on_boundary(field(output_))) return;
        statements_.push_back(Statement{output_, stratum, component, Region{Region::Kind::Outside}, value});
    }

    // The exterior values of the output: output[stratum, component](p) =
    // value on every cell of the ghosted box (Region::Kind::Exterior; reads
    // at offset 0, or under a guard_ghosted guard). They are kept when the value is nonzero with the
    // exterior values it reads zero, or one of the fields it reads them
    // from has some (ir::exterior_write()).
    void assign_exterior(unsigned stratum, int component, Ref value)
    {
        if (on_boundary(field(output_))) return;
        statements_.push_back(Statement{output_, stratum, component, Region{Region::Kind::Exterior}, value});
    }

    // The output has exterior values exactly when `field` does, whatever
    // else the statements that write them read.
    void keep_exterior_with(int field) { exterior_with_ = field; }
    [[nodiscard]] int exterior_with() const noexcept { return exterior_with_; }

    // A statement as it is (its region included; of an output on the boundary, as assign() writes it).
    void add(const Statement& s)
    {
        if (on_boundary(field(output_)) && s.region.kind != Region::Kind::Owned) return; // it has no data
        statements_.push_back(Statement{output_, s.stratum, s.component, s.region, in_place(s.stratum, s.value)});
    }

    // A statement as it is, with its value in terms of the temporaries
    // that define_local() defines (Step::local_values).
    void add(const Statement& s, Ref local_value)
    {
        const std::size_t before = statements_.size();
        add(s);
        if (statements_.size() > before) local_values_[before] = local_value >= 0 ? in_place(s.stratum, local_value) : local_value;
    }

    [[nodiscard]] const std::vector<Statement>& statements() const noexcept { return statements_; }

    // A statement of a temporary inside the lowering (Step::locals).
    void define_local(const Statement& s) { locals_.push_back(s); }
    [[nodiscard]] const std::vector<Statement>& locals() const noexcept { return locals_; }
    // By statement, its value in terms of the temporaries (-1 where it has
    // none); empty when no statement has one.
    [[nodiscard]] std::vector<Ref> local_values() const
    {
        if (local_values_.empty()) return {};
        std::vector<Ref> v(statements_.size(), -1);
        for (const auto& [i, r] : local_values_)
            if (i < v.size()) v[i] = r;
        return v;
    }

    // The temporaries computed into storage first (Step::stored).
    void set_stored(bool s) { stored_ = s; }
    [[nodiscard]] bool stored() const noexcept { return stored_; }

    // The input that changes from one application at a state to the next (Step::direction).
    void set_direction(int field) { direction_ = field; }
    [[nodiscard]] int direction() const noexcept { return direction_; }

    // Asks a derivative for the form that applies again fast at one state: its partials stored, where that pays
    // (Program::steps() then have Step::stored).
    void set_keeps_partials(bool k) { keeps_partials_ = k; }
    [[nodiscard]] bool keeps_partials() const noexcept { return keeps_partials_; }

    // Whether the statements are written to be transposed: a value that many reads go into and that a few others are
    // functions of is a temporary then, at its point, for the adjoint to store its derivative in. Evaluated, such a
    // value costs a store, a load and a kernel of its own in the source.
    void set_for_adjoint(bool a) { for_adjoint_ = a; }
    [[nodiscard]] bool for_adjoint() const noexcept { return for_adjoint_; }

    // The reads beyond the ghost layers at a wall are in branches that are not taken there, since the lowering
    // picks its stencil by the distance to the walls: they may be clamped (clamped_at_walls()), in the node's
    // derivatives too.
    void set_clamps_at_walls() { clamps_ = true; }
    [[nodiscard]] bool clamps_at_walls() const noexcept { return clamps_; }

    // A reduction computed before the statements (Reduction).
    void reduce(Reduction r) { reductions_.push_back(std::move(r)); }
    [[nodiscard]] const std::vector<Reduction>& reductions() const noexcept { return reductions_; }
    // The value of term `term` of reduction `k` in terms of stored temporaries (Reduction::stored_terms).
    void store_term(std::size_t k, std::size_t term, Ref value)
    {
        Reduction& r = reductions_.at(k);
        r.stored_terms.resize(r.terms.size(), -1);
        r.stored_terms.at(term) = value;
    }

    // All that `from` collected for the same output.
    // `value` maps the values of the statements and temporaries (as they are when empty).
    void take(const NodeBuilder& from, const std::function<Ref(Ref)>& value = {})
    {
        const auto mapped = [&](Statement t) {
            if (value) t.value = value(t.value);
            return t;
        };
        const std::vector<Ref> values = from.local_values();
        for (std::size_t k = 0; k < from.statements().size(); ++k) {
            if (k < values.size() && values[k] >= 0)
                add(mapped(from.statements()[k]), value ? value(values[k]) : values[k]);
            else add(mapped(from.statements()[k]));
        }
        for (const auto& t : from.locals()) define_local(mapped(t));
        for (const auto& r : from.reductions()) reduce(r);
        set_stored(from.stored());
        set_direction(from.direction());
        clamps_ = clamps_ || from.clamps_;
        set_data_write(from.data_write());
        keep_exterior_with(from.exterior_with());
    }

    // How the outside statements write the data part (DataWrite; gather
    // form unless set).
    void set_data_write(DataWrite w) { data_write_ = std::move(w); }
    [[nodiscard]] const DataWrite& data_write() const noexcept { return data_write_; }

    // Why the operator has no statements here (Step::why); returns false, what lower() then returns.
    bool refuse(std::string why)
    {
        why_ = std::move(why);
        return false;
    }
    [[nodiscard]] const std::string& why() const noexcept { return why_; }

private:
    // The value of a statement over the owned cells: of an output on the boundary, zero away from the walls. (Its other
    // statements would write data, which such a form has none of.)
    Ref in_place(unsigned stratum, Ref value)
    {
        return on_boundary(field(output_)) ? program_.at_walls(value, output_, stratum) : value;
    }

    Program& program_;
    int exterior_with_ = -1;
    std::vector<int> inputs_;
    int output_;
    std::vector<Statement> statements_;
    std::vector<Reduction> reductions_;
    DataWrite data_write_;
    std::vector<Statement> locals_;
    std::map<std::size_t, Ref> local_values_;
    bool stored_ = false;
    int direction_ = -1;
    bool keeps_partials_ = false;
    bool for_adjoint_ = false;
    bool clamps_ = false;
    std::string why_;
};

// The rows of a stencil engine operator (d, the diagonal Hodge star):
// output[dst, c](p) = scale[dst](p) * sum_t coef_t input0[src_t, c](p + off_t),
// with the scale vector (when there is one) as a coefficient field
// described by `scale_what`.
bool lower_stencil(NodeBuilder& b, const detail::StencilOp& op, const std::string& scale_what = {});

// output = diagonal * input0 on every value, with `diagonal` a global
// vector on the output's DMStag (a coefficient field described by `what`).
bool lower_diagonal(NodeBuilder& b, Vec diagonal, const std::string& what);
// The same on the boundary: `diagonal` a global vector of the boundary space `space`, one entry per value.
bool lower_boundary_diagonal(NodeBuilder& b, const SpacePtr& space, Vec diagonal, const std::string& what);
// y = x between two spaces of the same layout (the same DMStag): every value of the output read from the input
// at the same stratum and component.
bool lower_layout_identity(NodeBuilder& b);
// y = 0.
bool lower_zero(NodeBuilder& b);

// The statements of an operator that evaluates the graph G (one output, its
// arguments the node's inputs in order) as one step: every node of G lowered
// into a value of its own (Program::add_temporary()), G's parameters read
// as coefficient fields (the forms they hold, followed as they change), and
// the output's statements written with the temporaries inlined
// (inline_values()), the nodes' reductions likewise. False (the reason in
// `why`, when given) when a node of G is opaque or off the grid, when one
// other than the output writes boundary data or one writes exterior values,
// or when the inlined reads go beyond the ghost layers.
bool lower_subgraph(NodeBuilder& b, const ComposedOperator& G, std::string* why = nullptr);

// output = sum_s a[s] input_s on every value, with the data: the natural
// boundary data of the inputs that may carry them summed on the cells
// outside the domain (Region::Kind::Outside, kept when one of them has
// some), and their exterior values summed (Region::Kind::Exterior).
bool lower_data_sum(NodeBuilder& b, const std::vector<Scalar>& a);

// The data of input `x` (natural boundary data with `natural`, exterior
// values with `exterior`) passed to the output as they are: Outside and
// Exterior statements that copy them. Not for an output of another layout.
void pass_data(NodeBuilder& b, int x, bool natural, bool exterior);

// Whether the statements on Region::Kind::Exterior of a step are pointwise
// (every read and guard at offset 0) or cut off at the ghosted box
// (guard_ghosted; `beside` is set then), with `always` set when
// one of them (or of those on Region::Kind::ExteriorBoundary) may be
// nonzero with the exterior values it reads zero, and `triggers` the fields
// it reads exterior values of, or one of them alone when the values are
// zero without its: the output keeps its exterior values when `always` or a
// trigger has some.
bool exterior_write(Program& p, const Step& s, bool& always, std::vector<int>& triggers, bool& beside);

// output = m f(input0 / m) on every value, with f the built-in function
// `builtin` (a PointwiseFunction, or -2 for the power with `exponent`) and
// m the cell measures `measures` (a global vector on the output's DMStag;
// null for m = 1).
bool lower_unary(NodeBuilder& b, int builtin, Scalar exponent, Vec measures);

// output = m g(input0 / m, input1 / m) on every value, as lower_unary().
bool lower_binary(NodeBuilder& b, PointwiseBinary op, Vec measures);

} // namespace declib::ir
