// Internal helpers of the graph nodes that wrap operators: forms an operator holds by reference, refreshed
// from the inputs of a node (frozen_apply(), TriskQ::node(), MassFluxRatio::node()), and the zero map.
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "declib/operators/composed.hpp"

namespace declib::detail {

// The forms an operator reads by reference, shared by a node and its derivatives.
struct HeldForms {
    std::vector<Form*> forms;

    // Copy x[i] into forms[i] (x holds at least one form per held form), skipping those that already hold
    // it: the copy is remembered by the input's PETSc id and state and the form's state after the copy, so
    // an operator and its derivatives on the same forms copy once per evaluation, operators that cache work
    // on the state of their forms keep it, and a form written by anyone else is copied again. The ranks
    // decide together.
    void refresh(const std::vector<const Form*>& x) const;
};

// The zero operator between two spaces (assembled as an empty matrix).
class ZeroMap final : public LinearOperator {
public:
    ZeroMap(SpacePtr d, SpacePtr r) : d_(std::move(d)), r_(std::move(r)) {}
    const SpacePtr& domain() const noexcept override { return d_; }
    const SpacePtr& range() const noexcept override { return r_; }
    void apply(const Form&, Form& y) const override { y.fill(0); }
    void apply_transpose(const Form&, Form& x) const override { x.fill(0); }
    Mat assemble(MatType type) const override;
    Mat assemble_transpose(MatType type) const override { return ZeroMap(r_, d_).assemble(type); }
    std::string name() const override { return "0"; }
    bool lower(ir::NodeBuilder& b) const override;

private:
    SpacePtr d_, r_;
};

// T at the point x (held by reference), refreshing the held forms from x before every use.
class HeldAtPoint final : public LinearOperator {
public:
    // `sources` holds the forms the held forms are copied from (aligned with them); `point` the forms whose
    // states the cache key adds.
    HeldAtPoint(OpPtr T, std::shared_ptr<const HeldForms> held, std::vector<const Form*> sources,
                std::vector<const Form*> point, std::string name = {});
    const SpacePtr& domain() const noexcept override { return T_->domain(); }
    const SpacePtr& range() const noexcept override { return T_->range(); }
    void apply(const Form& x, Form& y) const override;
    void apply_transpose(const Form& y, Form& x) const override;
    Mat assemble(MatType type) const override;
    Mat assemble_transpose(MatType type) const override;
    bool is_diagonal() const noexcept override { return T_->is_diagonal(); }
    bool reads_boundary_data() const noexcept override { return T_->reads_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return T_->reads_exterior_values(); }
    bool writes_boundary_data() const noexcept override { return T_->writes_boundary_data(); }
    bool writes_exterior_values() const noexcept override { return T_->writes_exterior_values(); }
    bool has_data_transpose() const noexcept override { return T_->has_data_transpose(); }
    std::string name() const override { return name_; }
    // T's key plus the states of the point.
    PetscObjectState cache_key() const override;

private:
    OpPtr T_;
    std::shared_ptr<const HeldForms> held_;
    std::vector<const Form*> sources_, point_;
    std::string name_;
};

} // namespace declib::detail
