#include "declib/operators/boundary_nodes.hpp"

#include <array>
#include <string>
#include <utility>

#include "declib/core/error.hpp"
#include "declib/operators/essential.hpp"
#include "declib/operators/trace.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_space_data.hpp"
#include "ir/builder.hpp"
#include "stag/boundary.hpp"

namespace declib {

namespace {

// ---- statements (src/ir/builder.hpp): the owned values and the data, copied or set.

// Calls f(stratum, component) for every value of the output.
template <class F>
void each_value(const ir::NodeBuilder& b, F&& f)
{
    const ir::Field& out = b.field(b.output());
    for (unsigned axes = 0; axes < 8; ++axes)
        if ((out.strata >> axes) & 1u)
            for (int c = 0; c < out.ncomp; ++c) f(axes, c);
}

// Whether the output and field x store their values alike (one layout on the grid).
bool same_layout(const ir::NodeBuilder& b, int x)
{
    const ir::Field &out = b.field(b.output()), &in = b.field(x);
    return out.strata != 0 && in.strata == out.strata && in.ncomp == out.ncomp && in.dm == out.dm;
}

// output = x on the owned values (x < 0: zero).
void owned_copy(ir::NodeBuilder& b, int x)
{
    ir::Program& p = b.program();
    each_value(b, [&](unsigned axes, int c) { b.assign(axes, c, x < 0 ? p.constant(0) : p.read(x, axes, c)); });
}

// Natural boundary data on the face sites, read from the held form z (or
// zero), the cells where walls meet derived from the faces and the owned
// values (FormBoundaryWriter::mark()), as Form::set_boundary_values() does.
void natural_faces(ir::NodeBuilder& b, const std::shared_ptr<const Form>& z, const std::string& what)
{
    ir::Program& p = b.program();
    const int f = z ? p.add_held_form(z, what) : -1;
    each_value(b, [&](unsigned axes, int c) { b.assign_outside(axes, c, f < 0 ? p.constant(0) : p.read(f, axes, c)); });
    ir::DataWrite w;
    w.faces = true;
    w.always = true;
    b.set_data_write(std::move(w));
}

std::array<bool, 3> walls_across(DM dm)
{
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
    return {bt[0] != DM_BOUNDARY_PERIODIC, bt[1] != DM_BOUNDARY_PERIODIC, bt[2] != DM_BOUNDARY_PERIODIC};
}

// The share of each piece of a boundary dual cell in the value of the cell, with its orientation: the natural data of
// the boundary form that is 1 everywhere.
std::shared_ptr<const Form> piece_shares(const SpacePtr& V)
{
    Form one = V->boundary_space()->zeros();
    one.fill(1);
    auto share = std::make_shared<Form>(V->zeros());
    share->set_boundary_values(one);
    return share;
}

// Natural boundary data on the face sites, the values of the form g on the boundary (field `g`) shared among the
// pieces of each dual cell, as natural_faces() writes those of a held form (Form::set_boundary_values(g)).
void natural_faces_of(ir::NodeBuilder& b, const SpacePtr& V, int g)
{
    ir::Program& p = b.program();
    const int w = p.add_held_form(piece_shares(V), "shares of the boundary pieces");
    DM dm = b.field(b.output()).dm;
    const auto walls = walls_across(dm);
    each_value(b, [&](unsigned axes, int c) {
        // Beyond a wall across axis a, next to the boundary cell without that axis.
        ir::Ref v = p.constant(0);
        for (int a = 0; a < b.dimension(); ++a) {
            if (!((axes >> a) & 1u) || !walls[static_cast<std::size_t>(a)]) continue;
            const unsigned cell = axes & ~(1u << a);
            for (const int step : {1, 0}) { // from beyond the low wall, and the high wall
                ir::Offset at{0, 0, 0};
                at[static_cast<std::size_t>(a)] = step;
                v = p.add(v, p.guard(p.read(g, cell, c, at), g, cell, at));
            }
        }
        v = p.multiply(p.read(w, axes, c), v);
        b.assign_outside(axes, c, v);
    });
    ir::DataWrite dw;
    dw.faces = true;
    dw.always = true;
    b.set_data_write(std::move(dw));
}

// output = by boundary cell, the sum over the pieces of its dual cell beyond the walls it lies in of the natural data of
// field x there, times the orientation of the piece, or times the data of field `weight` when there is one.
void sum_of_pieces(ir::NodeBuilder& b, int x, int weight)
{
    ir::Program& p = b.program();
    const int n = b.dimension();
    DM dm = b.field(b.output()).dm;
    const auto walls = walls_across(dm);
    each_value(b, [&](unsigned axes, int c) {
        ir::Ref sum = p.constant(0);
        for (int a = 0; a < n; ++a) {
            if (((axes >> a) & 1u) || !walls[static_cast<std::size_t>(a)]) continue;
            for (const bool high : {false, true}) {
                ir::Offset at{0, 0, 0};
                at[static_cast<std::size_t>(a)] = high ? 0 : -1;
                const unsigned dual = axes | (1u << a);
                const ir::Ref w = weight < 0 ? p.constant(stag::detail::boundary_piece_sign(axes, a, high, n))
                                             : p.read(weight, dual, c, at);
                sum = p.add(sum, p.guard(p.multiply(w, p.read(x, dual, c, at)), x, dual, at, ir::guard_outside));
            }
        }
        b.assign(axes, c, sum);
    });
}

// The zero matrix from `cols` to `rows`.
Mat zero_matrix(const FormSpace& rows, const FormSpace& cols, MatType type)
{
    const Form x = cols.zeros(), y = rows.zeros();
    PetscInt m, n;
    DECLIB_PETSC(VecGetLocalSize(y.global_vec(), &m));
    DECLIB_PETSC(VecGetLocalSize(x.global_vec(), &n));
    Mat A;
    DECLIB_PETSC(MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(x.global_vec())), &A));
    DECLIB_PETSC(MatSetSizes(A, m, n, PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetPreallocationCOO(A, 0, nullptr, nullptr));
    DECLIB_PETSC(MatSetValuesCOO(A, nullptr, INSERT_VALUES));
    return A;
}

// x -> x with its exterior values and without natural data, the cells
// where walls meet derived from its owned values (the natural data of
// with_boundary_values(x, 0) and with_natural_values(): the derivative of
// those nodes in x).
class KeepWithoutNatural final : public LinearOperator {
public:
    explicit KeepWithoutNatural(SpacePtr V) : V_(std::move(V)), corners_(detail::has_derived_corners(*V_)) {}
    const SpacePtr& domain() const noexcept override { return V_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const Form& x, Form& y) const override
    {
        DECLIB_PETSC(VecCopy(x.global_vec(), y.global_vec()));
        y.clear_boundary_values();
        y.set_exterior_values(x);
        if (corners_) y.set_boundary_values(V_->boundary_space()->zeros());
    }
    void apply_transpose(const Form& w, Form& x) const override
    {
        DECLIB_PETSC(VecCopy(w.global_vec(), x.global_vec()));
        x.clear_boundary_values();
        x.set_exterior_values(w);
        if (corners_) detail::natural_data_transpose(w, &x, nullptr);
    }
    bool reads_exterior_values() const noexcept override { return true; }
    bool writes_boundary_data() const noexcept override { return corners_; }
    bool writes_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    Mat assemble(MatType type) const override { return identity(V_)->assemble(type); }
    std::string name() const override { return "keep (no natural data)"; }
    // The owned values and exterior values copied; zero natural data (their corners derived).
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 1 || !same_layout(b, b.input(0))) return false;
        owned_copy(b, b.input(0));
        ir::pass_data(b, b.input(0), false, true);
        if (corners_) natural_faces(b, nullptr, "");
        return true;
    }
    // The transpose of the derived corners sums them into the faces (natural_data_transpose()): not lowered.
    bool lower_transpose(ir::NodeBuilder& b) const override { return !corners_ && lower(b); }

private:
    SpacePtr V_;
    bool corners_;
};

// g -> the form with zero owned values and the natural data g (Form::set_boundary_values()).
class NaturalLift final : public LinearOperator {
public:
    explicit NaturalLift(SpacePtr V) : V_(std::move(V)), B_(V_->boundary_space()) {}
    const SpacePtr& domain() const noexcept override { return B_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const Form& g, Form& y) const override
    {
        y.fill(0);
        y.clear_data();
        y.set_boundary_values(g);
    }
    void apply_transpose(const Form& w, Form& g) const override { detail::natural_data_transpose(w, nullptr, &g); }
    bool writes_boundary_data() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    Mat assemble(MatType type) const override { return zero_matrix(*V_, *B_, type); }
    std::string name() const override { return "natural data lift"; }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 1) return false;
        owned_copy(b, -1);
        natural_faces_of(b, V_, b.input(0));
        return true;
    }
    // The transpose of the derived corners is not lowered (natural_data_transpose()).
    bool lower_transpose(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 1 || detail::has_derived_corners(*V_)) return false;
        sum_of_pieces(b, b.input(0), b.program().add_held_form(piece_shares(V_), "shares of the boundary pieces"));
        return true;
    }

private:
    SpacePtr V_, B_;
};

// x (hosted on the dual complex) -> its natural data as a form of the boundary space (Form::boundary_values()).
class NaturalValues final : public LinearOperator {
public:
    explicit NaturalValues(SpacePtr V) : V_(std::move(V)), B_(V_->boundary_space()) {}
    const SpacePtr& domain() const noexcept override { return V_; }
    const SpacePtr& range() const noexcept override { return B_; }
    void apply(const Form& x, Form& g) const override
    {
        DECLIB_PETSC(VecCopy(x.boundary_values().global_vec(), g.global_vec()));
    }
    void apply_transpose(const Form& g, Form& x) const override { detail::natural_values_transpose(g, x); }
    bool reads_boundary_data() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    Mat assemble(MatType type) const override { return zero_matrix(*B_, *V_, type); }
    std::string name() const override { return "natural data"; }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 1) return false;
        sum_of_pieces(b, b.input(0), -1);
        return true;
    }

private:
    SpacePtr V_, B_;
};

// x -> x with its natural data and without exterior values (with_exterior_values(x, 0) in x).
class KeepWithoutExterior final : public LinearOperator {
public:
    explicit KeepWithoutExterior(SpacePtr V) : V_(std::move(V)) {}
    const SpacePtr& domain() const noexcept override { return V_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const Form& x, Form& y) const override
    {
        DECLIB_PETSC(VecCopy(x.global_vec(), y.global_vec()));
        y.clear_data();
        y.add_data(1, x);
        y.clear_exterior_values();
    }
    void apply_transpose(const Form& w, Form& x) const override { apply(w, x); }
    bool reads_boundary_data() const noexcept override { return true; }
    bool writes_boundary_data() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    Mat assemble(MatType type) const override { return identity(V_)->assemble(type); }
    std::string name() const override { return "keep (no exterior values)"; }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 1 || !same_layout(b, b.input(0))) return false;
        owned_copy(b, b.input(0));
        ir::pass_data(b, b.input(0), true, false);
        return true;
    }
    bool lower_transpose(ir::NodeBuilder& b) const override { return lower(b); }

private:
    SpacePtr V_;
};

// d -> the form with zero owned values and the exterior values of d.
class ExteriorLift final : public LinearOperator {
public:
    explicit ExteriorLift(SpacePtr V) : V_(std::move(V)) {}
    const SpacePtr& domain() const noexcept override { return V_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const Form& d, Form& y) const override
    {
        y.fill(0);
        y.clear_data();
        y.set_exterior_values(d);
    }
    void apply_transpose(const Form& w, Form& d) const override { apply(w, d); }
    bool reads_exterior_values() const noexcept override { return true; }
    bool writes_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    Mat assemble(MatType type) const override { return zero_matrix(*V_, *V_, type); }
    std::string name() const override { return "exterior values lift"; }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 1 || !same_layout(b, b.input(0))) return false;
        owned_copy(b, -1);
        ir::pass_data(b, b.input(0), false, true);
        return true;
    }
    bool lower_transpose(ir::NodeBuilder& b) const override { return lower(b); }

private:
    SpacePtr V_;
};

// x with data taken from a second input: the exterior values of a form of
// the same type, or the natural data of a form of the boundary space. Linear
// in both inputs together, the data included.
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
    bool is_linear_in(int) const noexcept override { return true; }
    bool is_linear() const noexcept override { return true; }
    OpPtr derivative(int s, const std::vector<const Form*>&) const override
    {
        if (what_ == What::Exterior)
            return s == 0 ? OpPtr(std::make_shared<const KeepWithoutExterior>(in_[0]))
                          : OpPtr(std::make_shared<const ExteriorLift>(in_[0]));
        return s == 0 ? OpPtr(std::make_shared<const KeepWithoutNatural>(in_[0]))
                      : OpPtr(std::make_shared<const NaturalLift>(in_[0]));
    }
    // The data of x pass (natural data, or exterior values); input 1 gives the others.
    bool reads_data(int s) const noexcept override { return s == 0 || what_ == What::Exterior; }
    bool writes_data() const noexcept override { return true; }
    bool has_data_derivative(int) const noexcept override { return true; }
    bool injects_data(int s) const noexcept override { return s == 1; }
    std::string name() const override
    {
        return what_ == What::Exterior ? "with_exterior_values" : "with_boundary_values";
    }
    // with_exterior_values: x with its natural data and the exterior values
    // of d. with_boundary_values: x with its exterior values and the natural
    // data of g; for a g that is a constant of the graph its data are
    // computed once, into a held form.
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 2 || !same_layout(b, b.input(0))) return false;
        const int x = b.input(0), d = b.input(1);
        if (what_ == What::Exterior) {
            if (!same_layout(b, d)) return false;
            owned_copy(b, x);
            ir::pass_data(b, x, true, false);
            ir::pass_data(b, d, false, true);
            return true;
        }
        const ir::Field& g = b.field(d);
        if (g.role != ir::Role::Parameter || !g.fixed || !g.form) {
            owned_copy(b, x);
            ir::pass_data(b, x, false, true);
            natural_faces_of(b, in_[0], d);
            return true;
        }
        auto z = std::make_shared<Form>(in_[0]->zeros());
        z->set_boundary_values(*g.form);
        owned_copy(b, x);
        ir::pass_data(b, x, false, true);
        natural_faces(b, std::move(z), "natural data of " + g.name);
        return true;
    }

private:
    What what_;
    std::vector<SpacePtr> in_;
};

// x with the natural data its space declares: affine in x.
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
    bool is_affine() const noexcept override { return true; }
    OpPtr derivative(int, const std::vector<const Form*>&) const override
    {
        return std::make_shared<const KeepWithoutNatural>(x_);
    }
    // Affine: the second derivative is zero.
    bool has_second_derivative(int, int) const noexcept override { return true; }
    void apply_second_derivative(int, int, const std::vector<const Form*>&, const Form&, const Form&,
                                 Form& y) const override
    {
        y.fill(0);
        y.clear_data();
    }
    void apply_second_derivative_transpose(int, int, const std::vector<const Form*>&, const Form&, const Form&,
                                           Form& z) const override
    {
        z.fill(0);
        z.clear_data();
    }
    bool reads_data(int) const noexcept override { return true; }
    bool writes_data() const noexcept override { return true; }
    bool has_data_derivative(int) const noexcept override { return true; }
    std::string name() const override { return "with_natural_values"; }
    // x with its exterior values and the natural data its space declares
    // (computed once into a held form, its corners derived from x).
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 1 || !same_layout(b, b.input(0))) return false;
        auto z = std::make_shared<Form>(x_->zeros());
        set_natural_values(*x_, *z);
        owned_copy(b, b.input(0));
        ir::pass_data(b, b.input(0), false, true);
        natural_faces(b, std::move(z), "natural data of the space");
        return true;
    }

private:
    SpacePtr x_;
};

// The strong inflow condition (SkewLieDerivative::impose_inflow()): x off
// the inflow cells, its exterior values on them, its data passed on.
bool lower_inflow(ir::NodeBuilder& b, const SkewLieDerivative& L)
{
    if (b.inputs() != 1 || !same_layout(b, b.input(0))) return false;
    ir::Program& p = b.program();
    const int x = b.input(0);
    const Form& cells = L.inflow_cells();
    const int m = cells.global_vec() ? p.add_coefficient(cells.global_vec(), b.field(x).dm, false, "inflow cells") : -1;
    each_value(b, [&](unsigned axes, int c) {
        const ir::Ref v = p.read(x, axes, c);
        if (m < 0) {
            b.assign(axes, c, v);
            return;
        }
        const ir::Ref in = p.subtract(p.read(m, axes, c), p.constant(0.5));
        b.assign(axes, c, p.select(in, p.read_exterior(x, axes, c), v));
    });
    ir::pass_data(b, x, true, true);
    return true;
}

// The Jacobian of the strong inflow condition: the owned values off the inflow cells, the inflow data of the
// direction on them, and its data passed on (the condition is affine in the form and its data together).
class InflowJacobian final : public LinearOperator {
public:
    InflowJacobian(std::shared_ptr<const SkewLieDerivative> L, OpPtr keep) : L_(std::move(L)), keep_(std::move(keep))
    {
    }
    const SpacePtr& domain() const noexcept override { return L_->domain(); }
    const SpacePtr& range() const noexcept override { return L_->domain(); }
    void apply(const Form& x, Form& y) const override
    {
        keep_->apply(x, y);
        Form t = range()->zeros();
        L_->inflow_data(x, t, false, false);
        y.axpy(1, t);
        y.clear_data();
        y.add_data(1, x);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        keep_->apply_transpose(y, x);
        Form t = domain()->zeros();
        L_->inflow_data(y, t, true, false);
        x.clear_data();
        x.add_data(1, y);
        x.add_data(1, t);
    }
    Mat assemble(MatType type) const override { return keep_->assemble(type); }
    bool reads_boundary_data() const noexcept override { return true; }
    bool reads_exterior_values() const noexcept override { return true; }
    bool writes_boundary_data() const noexcept override { return true; }
    bool writes_exterior_values() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    std::string name() const override { return "d impose_inflow"; }
    // As the condition itself (it is affine): the inflow cells take the exterior values.
    bool lower(ir::NodeBuilder& b) const override { return lower_inflow(b, *L_); }
    // y off the inflow cells; the data of y, and y on the inflow cells added to the exterior values.
    bool lower_transpose(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != 1 || !same_layout(b, b.input(0)) || !L_->inflow_cells().global_vec()) return false;
        ir::Program& p = b.program();
        const int y = b.input(0);
        const int m = p.add_coefficient(L_->inflow_cells().global_vec(), b.field(y).dm, false, "inflow cells");
        each_value(b, [&](unsigned axes, int c) {
            const ir::Ref in = p.subtract(p.read(m, axes, c), p.constant(0.5));
            b.assign(axes, c, p.select(in, p.constant(0), p.read(y, axes, c)));
            // On every copy of the inflow cells (inside the domain).
            const ir::Ref t = p.guard(p.multiply(p.read(m, axes, c), p.read(y, axes, c)), y, axes, {0, 0, 0});
            b.assign_exterior(axes, c, p.add(p.read_exterior(y, axes, c), t));
        });
        ir::pass_data(b, y, true, false);
        return true;
    }

private:
    std::shared_ptr<const SkewLieDerivative> L_;
    OpPtr keep_;
};

// The strong inflow condition of a SkewLieDerivative.
class InflowImposition final : public NonlinearOperator {
public:
    explicit InflowImposition(std::shared_ptr<const SkewLieDerivative> L) : L_(std::move(L))
    {
        Form keep = L_->domain()->zeros();
        keep.fill(1);
        keep.axpy(-1, L_->inflow_cells());
        J_ = std::make_shared<const InflowJacobian>(L_, diagonal(std::move(keep)));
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
    // Reads the inflow data (exterior values) and passes the data on; the Jacobian carries them.
    bool reads_data() const noexcept override { return true; }
    bool writes_data() const noexcept override { return true; }
    bool has_data_derivative() const noexcept override { return true; }
    std::string name() const override { return "impose_inflow(" + L_->name() + ")"; }
    bool lower(ir::NodeBuilder& b) const override { return lower_inflow(b, *L_); }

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

Expr boundary_values(const Expr& x)
{
    const SpacePtr& V = x.space();
    if (V->is_boundary()) throw TypeError("boundary_values: the form is already on the boundary");
    if (V->is_global()) throw TypeError("boundary_values: a form of a global space has no boundary");
    if (V->cells().complex == Complex::Primal) return (*Trace::create(V))(x);
    return (*std::make_shared<const NaturalValues>(V))(x);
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

std::shared_ptr<Form> essential_data(const SpacePtr& space)
{
    if (!space) throw TypeError("essential_data: null space");
    (void)essential_regions(*space, "essential_data");
    auto g = std::make_shared<Form>(space->zeros());
    set_essential_values(*space, *g);
    return g;
}

Expr constrained_residual(const NonlinearPtr& G, const Expr& x, const Expr& g, const std::vector<BoundaryRegion>& regions)
{
    require(x, "constrained_residual");
    require(g, "constrained_residual");
    if (!G) throw TypeError("constrained_residual: null operator");
    const SpacePtr& V = x.space();
    if (!G->domain()->same_type_as(*V) || !G->range()->same_type_as(*V))
        throw TypeError("constrained_residual: " + G->name() + " must map a " + to_string(V->type()) +
                        " to a form of the same type");
    if (!g.space()->same_type_as(*V))
        throw TypeError("constrained_residual: " + g.name() + " is a " + to_string(g.space()->type()) + ", not a " +
                        to_string(V->type()));
    const OpPtr P = boundary_projection(V, regions);
    const Expr r = (*G)(with_essential_values(x, g, regions));
    // P r + (I - P)(x - g) = P (r - x + g) + x - g.
    const Expr xg = x - g;
    return (*P)(r - xg) + xg;
}

Expr constrained_residual(const NonlinearPtr& G, const Expr& x, const Expr& g)
{
    require(x, "constrained_residual");
    return constrained_residual(G, x, g, essential_regions(*x.space(), "constrained_residual"));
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
