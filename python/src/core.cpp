// pybind11 bindings: the private extension declib._core. The public Python
// API lives in the pure-Python package declib, which wraps these classes.
// PETSc objects cross the boundary as petsc4py objects.

#include <petsc4py/petsc4py.h>
#include <pybind11/functional.h>
#include <array>
#include <limits>
#include <optional>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "declib/declib.hpp"

namespace py = pybind11;
using namespace declib;

namespace {

// ---------------------------------------------------------------- petsc4py

py::object wrap(Vec v) { return py::reinterpret_steal<py::object>(PyPetscVec_New(v)); }
py::object wrap(DM dm) { return py::reinterpret_steal<py::object>(PyPetscDM_New(dm)); }

// Takes over the caller's reference.
py::object wrap_owned(Mat m)
{
    py::object o = py::reinterpret_steal<py::object>(PyPetscMat_New(m));
    MatDestroy(&m);
    return o;
}

py::object wrap_owned(IS is)
{
    py::object o = py::reinterpret_steal<py::object>(PyPetscIS_New(is));
    ISDestroy(&is);
    return o;
}

Mat as_mat(const py::object& o)
{
    Mat m = PyPetscMat_Get(o.ptr());
    if (!m) throw py::error_already_set();
    return m;
}

MPI_Comm as_comm(const py::object& comm)
{
    if (comm.is_none()) return PETSC_COMM_WORLD;
    // petsc4py communicators through their Fortran handle (no mpi4py needed), mpi4py ones through py2f().
    py::object f = py::hasattr(comm, "fortran") ? comm.attr("fortran") : comm.attr("py2f")();
    return MPI_Comm_f2c(f.cast<MPI_Fint>());
}

// ---------------------------------------------------------------- enums

Orientation orientation(const std::string& s)
{
    if (s == "straight") return Orientation::Straight;
    if (s == "twisted") return Orientation::Twisted;
    throw py::value_error("unknown orientation " + s);
}

Complex complex_of(const std::string& s)
{
    if (s == "primal") return Complex::Primal;
    if (s == "dual") return Complex::Dual;
    throw py::value_error("unknown complex " + s);
}

HodgeScheme scheme(const std::string& s)
{
    if (s == "diagonal") return HodgeScheme::Diagonal;
    if (s == "galerkin") return HodgeScheme::Galerkin;
    if (s == "discrete_geometric") return HodgeScheme::DiscreteGeometric;
    if (s == "metric_averaged") return HodgeScheme::MetricAveraged;
    if (s == "high_order") return HodgeScheme::HighOrder;
    if (s == "collocation") return HodgeScheme::Collocation;
    throw py::value_error("unknown Hodge scheme " + s);
}

// HodgeOptions from the dict built by declib.operators.HodgeOptions._to_core().
HodgeOptions hodge_options(const py::dict& d)
{
    HodgeOptions o(scheme(d["scheme"].cast<std::string>()));
    o.order = d["order"].cast<int>();
    const auto v = d["variant"].cast<std::string>();
    if (v == "pam")
        o.variant = HighOrderVariant::Pam;
    else if (v == "full")
        o.variant = HighOrderVariant::Full;
    else if (v == "sbp")
        o.variant = HighOrderVariant::Sbp;
    else
        throw py::value_error("unknown high-order variant " + v);
    const auto from = d["sparse_from"].cast<std::vector<std::optional<std::string>>>();
    for (std::size_t i = 0; i < from.size() && i < o.sparse_from.size(); ++i)
        if (from[i]) o.sparse_from[i] = complex_of(*from[i]);
    if (d.contains("galerkin_variant")) {
        const auto g = d["galerkin_variant"].cast<std::string>();
        if (g == "mass")
            o.galerkin_variant = GalerkinVariant::Mass;
        else if (g == "cross_paired")
            o.galerkin_variant = GalerkinVariant::CrossPaired;
        else
            throw py::value_error("unknown Galerkin variant " + g);
    }
    if (d.contains("collocation_variant")) {
        const auto c = d["collocation_variant"].cast<std::string>();
        if (c == "cross_paired")
            o.collocation_variant = CollocationVariant::CrossPaired;
        else if (c == "mass")
            o.collocation_variant = CollocationVariant::Mass;
        else
            throw py::value_error("unknown collocation variant " + c);
    }
    if (d.contains("metric_stencil")) {
        const auto c = d["metric_stencil"].cast<std::string>();
        if (c == "averaged")
            o.metric_stencil = MetricStencil::Averaged;
        else if (c == "collocated")
            o.metric_stencil = MetricStencil::Collocated;
        else if (c == "split")
            o.metric_stencil = MetricStencil::Split;
        else
            throw py::value_error("unknown metric stencil " + c);
    }
    if (d.contains("quadrature_points")) o.quadrature_points = d["quadrature_points"].cast<int>();
    if (d.contains("matrix_free")) o.matrix_free = d["matrix_free"].cast<bool>();
    if (d.contains("inverse_rtol")) o.inverse_solver.rtol = d["inverse_rtol"].cast<Real>();
    if (d.contains("inverse_prefix")) o.inverse_solver.prefix = d["inverse_prefix"].cast<std::string>();
    return o;
}

stag::Boundary boundary(const std::string& s)
{
    if (s == "periodic") return stag::Boundary::Periodic;
    if (s == "ghosted") return stag::Boundary::Ghosted;
    if (s == "none") return stag::Boundary::None;
    throw py::value_error("unknown boundary type " + s);
}

Bundle bundle(const std::string& kind, int rank, const std::string& fiber)
{
    if (kind == "scalar") return Bundle::scalar();
    if (kind == "trivial") return Bundle::trivial(rank);
    if (kind == "tangent") return Bundle::tangent(rank);
    if (kind == "cotangent") return Bundle::cotangent(rank, orientation(fiber));
    throw py::value_error("unsupported bundle kind " + kind);
}

// Axis layouts by name: "uniform_primal", "uniform_dual", "shifted_dual", "shifted_both".
stag::AxisLayout axis_layout(const std::string& s)
{
    if (s == "uniform_primal") return stag::AxisLayout::UniformPrimal;
    if (s == "uniform_dual") return stag::AxisLayout::UniformDual;
    if (s == "shifted_dual") return stag::AxisLayout::ShiftedDual;
    if (s == "shifted_both") return stag::AxisLayout::ShiftedBoth;
    throw py::value_error("unknown axis layout: " + s);
}

const char* layout_name(stag::AxisLayout l)
{
    switch (l) {
    case stag::AxisLayout::UniformDual:
        return "uniform_dual";
    case stag::AxisLayout::ShiftedDual:
        return "shifted_dual";
    case stag::AxisLayout::ShiftedBoth:
        return "shifted_both";
    default:
        return "uniform_primal";
    }
}

CellSet cellset(const std::string& c, int k) { return CellSet{complex_of(c), k}; }

// ---------------------------------------------------------------- handles

struct PyTopology {
    std::shared_ptr<const Topology> p;
};

struct PyGeometry {
    std::shared_ptr<const Geometry> p;
};

struct PyManifold {
    std::shared_ptr<const DiscreteManifold> p;
};

struct PySpace {
    SpacePtr p;
};

struct PyForm {
    std::shared_ptr<Form> p;
};

struct PyOp {
    OpPtr p;
};

struct PyBilinear {
    std::shared_ptr<const BilinearOperator> p;
    std::shared_ptr<Form> carrier;   // the carrier of a mixing-ratio interior product, or null
    std::shared_ptr<Form> reference; // the reference state of an interior product, or null
    std::shared_ptr<Form> reference_carrier; // the carrier of a ratio reference, or null
    std::shared_ptr<Form> face_values;       // supplied reference face values, or null
};

struct PyCheckpoint {
    std::shared_ptr<CheckpointFile> p;
};

struct PyMaterial {
    MaterialPtr p;
};

struct PyMaterialStar {
    std::shared_ptr<const MaterialHodgeStar> p;
};

struct PyStencilOp {
    std::shared_ptr<const StencilOperator> p;
    std::vector<std::shared_ptr<Form>> coefficients;
};

struct PyFluxLimiter {
    std::shared_ptr<const FluxLimiter> p;
};

struct PyDonorCellFlux {
    std::shared_ptr<const DonorCellFlux> p;
};

struct PyLimitedFlux {
    std::shared_ptr<const LimitedFlux> p;
};

struct PyRatioLimitedFlux {
    std::shared_ptr<const RatioLimitedFlux> p;
};

struct PyLimitedRate {
    std::shared_ptr<const LimitedRate> p;
};

struct PyWallFlux {
    std::shared_ptr<const WallFlux> p;
};

struct PyLie {
    std::shared_ptr<const LieDerivative> p;
    std::shared_ptr<Form> X;
    std::shared_ptr<Form> density; // or null
    std::shared_ptr<Form> carrier; // the carrier of a mixing ratio, or null
    std::shared_ptr<Form> reference; // the reference state, or null
    std::shared_ptr<Form> reference_carrier; // the carrier of a ratio reference, or null
    std::shared_ptr<Form> face_values;       // supplied reference face values, or null
    std::shared_ptr<Form> time_step;         // of the flux or rate limiter, or null
};

struct PyDensityWeight {
    std::shared_ptr<const DensityWeightedVelocity> p;
};

struct PyPointwise {
    std::shared_ptr<const PointwiseMap> p;
};

struct PyPointwiseBinary {
    std::shared_ptr<const PointwiseBinaryMap> p;
};

struct PyExpr {
    Expr e;
};

struct PyComposed {
    ComposedPtr p;
};

struct PyScalarExpr {
    ScalarExpr s;
};

struct PyFunctional {
    ComposedFunctionalPtr p;
};

struct PyNonlinear {
    NonlinearPtr p;
};

// The skew-symmetric Lie derivative; keeps X alive.
struct PySkew {
    std::shared_ptr<const SkewLieDerivative> p;
    std::shared_ptr<Form> X;
};

struct PyMultiSpace {
    MultiSpacePtr p;
};

struct PyMultiForm {
    std::shared_ptr<MultiForm> p;
};

struct PyMultiOp {
    MultiOpPtr p;
};

struct PyNullSpace {
    NullSpace n;
};

struct PyProblem {
    LinearProblemPtr p;
};

struct PySolver {
    std::shared_ptr<LinearSolver> s;
};

struct PyEigenProblem {
    EigenProblemPtr p;
};

struct PyEigenSolver {
    std::shared_ptr<EigenSolver> s;
};

struct PyNlProblem {
    NonlinearProblemPtr p;
};

struct PyNlSolver {
    std::shared_ptr<NonlinearSolver> s;
};

JacobianMode jacobian_mode(const std::string& s)
{
    static const std::map<std::string, JacobianMode> names = {
        {"auto", JacobianMode::Auto},
        {"exact", JacobianMode::Exact},
        {"exact_matrix_free", JacobianMode::ExactMatrixFree},
        {"finite_difference", JacobianMode::FiniteDifference},
        {"approximate", JacobianMode::Approximate},
        {"piecewise", JacobianMode::Piecewise}};
    const auto it = names.find(s);
    if (it == names.end()) throw py::value_error("unknown Jacobian mode " + s);
    return it->second;
}

std::string jacobian_mode_name(JacobianMode m)
{
    switch (m) {
    case JacobianMode::Auto: return "auto";
    case JacobianMode::Exact: return "exact";
    case JacobianMode::ExactMatrixFree: return "exact_matrix_free";
    case JacobianMode::FiniteDifference: return "finite_difference";
    case JacobianMode::Approximate: return "approximate";
    case JacobianMode::Piecewise: return "piecewise";
    }
    return "auto";
}

py::dict nonlinear_result(const NonlinearSolveResult& r)
{
    py::dict d;
    d["converged"] = r.converged;
    d["reason"] = r.reason;
    d["iterations"] = r.iterations;
    d["linear_iterations"] = r.linear_iterations;
    d["residual_norm"] = r.residual_norm;
    d["rejected_steps"] = r.rejected_steps;
    return d;
}

py::dict eigen_result(const EigenResult& r)
{
    py::dict d;
    d["eigenvalues"] = r.eigenvalues;
    d["imaginary"] = r.imaginary;
    d["size"] = r.size;
    d["solver_size"] = r.solver_size;
    d["converged"] = r.converged;
    d["iterations"] = r.iterations;
    d["attempts"] = r.attempts;
    d["mixed"] = r.mixed;
    return d;
}

py::dict solve_result(const SolveResult& r)
{
    py::dict d;
    d["converged"] = r.converged;
    d["reason"] = r.reason;
    d["iterations"] = r.iterations;
    d["residual_norm"] = r.residual_norm;
    d["used_ksp"] = r.used_ksp;
    return d;
}

PointwiseFunction pointwise_function(const std::string& s)
{
    static const std::map<std::string, PointwiseFunction> names = {
        {"exp", PointwiseFunction::Exp},   {"log", PointwiseFunction::Log},   {"sqrt", PointwiseFunction::Sqrt},
        {"sin", PointwiseFunction::Sin},   {"cos", PointwiseFunction::Cos},   {"tan", PointwiseFunction::Tan},
        {"asin", PointwiseFunction::Asin}, {"acos", PointwiseFunction::Acos}, {"atan", PointwiseFunction::Atan},
        {"sinh", PointwiseFunction::Sinh}, {"cosh", PointwiseFunction::Cosh}, {"tanh", PointwiseFunction::Tanh},
        {"abs", PointwiseFunction::Abs},   {"sign", PointwiseFunction::Sign}, {"step", PointwiseFunction::Step}};
    const auto it = names.find(s);
    if (it == names.end()) throw py::value_error("unknown pointwise function '" + s + "'");
    return it->second;
}

PointwiseBinary pointwise_binary(const std::string& s)
{
    static const std::map<std::string, PointwiseBinary> names = {
        {"add", PointwiseBinary::Add},     {"subtract", PointwiseBinary::Subtract},
        {"multiply", PointwiseBinary::Multiply}, {"divide", PointwiseBinary::Divide},
        {"pow", PointwiseBinary::Power},   {"atan2", PointwiseBinary::Atan2},
        {"min", PointwiseBinary::Min},     {"max", PointwiseBinary::Max}};
    const auto it = names.find(s);
    if (it == names.end()) throw py::value_error("unknown pointwise operation '" + s + "'");
    return it->second;
}

PyForm new_form(Form f) { return PyForm{std::make_shared<Form>(std::move(f))}; }

// An operator that keeps alive the forms it holds by reference (fix_left,
// fix_right, linearization, lie_derivative), so Python may drop them.
class KeepAlive final : public LinearOperator {
public:
    KeepAlive(OpPtr op, std::vector<std::shared_ptr<Form>> keep) : op_(std::move(op)), keep_(std::move(keep)) {}
    const SpacePtr& domain() const noexcept override { return op_->domain(); }
    const SpacePtr& range() const noexcept override { return op_->range(); }
    void apply(const Form& x, Form& y) const override { op_->apply(x, y); }
    void apply_add(const Form& x, Form& y, Scalar a) const override { op_->apply_add(x, y, a); }
    void apply_transpose(const Form& y, Form& x) const override { op_->apply_transpose(y, x); }
    OpPtr pairing_adjoint() const override { return std::make_shared<const KeepAlive>(op_->pairing_adjoint(), keep_); }
    Mat assemble(MatType type) const override { return op_->assemble(type); }
    void assemble_into(Mat A) const override { op_->assemble_into(A); }
    Mat assemble_transpose(MatType type) const override { return op_->assemble_transpose(type); }
    bool is_diagonal() const noexcept override { return op_->is_diagonal(); }
    bool is_identity() const noexcept override { return op_->is_identity(); }
    bool reads_boundary_data() const noexcept override { return op_->reads_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return op_->reads_exterior_values(); }
    bool writes_boundary_data() const noexcept override { return op_->writes_boundary_data(); }
    bool writes_exterior_values() const noexcept override { return op_->writes_exterior_values(); }
    bool has_data_transpose() const noexcept override { return op_->has_data_transpose(); }
    PetscObjectState cache_key() const override { return op_->cache_key(); }
    OpPtr forwarded() const override { return op_; }
    std::string name() const override { return op_->name(); }

private:
    OpPtr op_;
    std::vector<std::shared_ptr<Form>> keep_;
};

PyOp keep(OpPtr op, std::vector<std::shared_ptr<Form>> forms)
{
    return PyOp{std::make_shared<const KeepAlive>(std::move(op), std::move(forms))};
}

// A block operator that keeps alive the forms it holds by reference
// (Jacobians at a point). Every block keeps them too, so blocks taken out
// of it stay valid; actions forward to the wrapped operator, which may use
// faster sweeps than the blocks.
class KeepAliveMulti final : public MultiOperator {
public:
    KeepAliveMulti(MultiOpPtr op, std::vector<std::shared_ptr<Form>> keep)
        : MultiOperator(wrap_blocks(*op, keep), op->domains(), op->ranges()), op_(std::move(op)), keep_(std::move(keep))
    {
    }
    void apply(const MultiForm& x, MultiForm& y) const override { op_->apply(x, y); }
    void apply_transpose(const MultiForm& y, MultiForm& x) const override { op_->apply_transpose(y, x); }
    std::string name() const override { return op_->name(); }

private:
    static std::vector<std::vector<OpPtr>> wrap_blocks(const MultiOperator& A, const std::vector<std::shared_ptr<Form>>& keep)
    {
        std::vector<std::vector<OpPtr>> b(A.rows(), std::vector<OpPtr>(A.cols()));
        for (std::size_t i = 0; i < A.rows(); ++i)
            for (std::size_t j = 0; j < A.cols(); ++j)
                if (A.block(i, j)) b[i][j] = std::make_shared<const KeepAlive>(A.block(i, j), keep);
        return b;
    }
    MultiOpPtr op_;
    std::vector<std::shared_ptr<Form>> keep_;
};

PyMultiOp keep(MultiOpPtr op, std::vector<std::shared_ptr<Form>> forms)
{
    return PyMultiOp{std::make_shared<const KeepAliveMulti>(std::move(op), std::move(forms))};
}

// A handle that keeps the whole multi-form alive.
std::shared_ptr<Form> multi_ref(const PyMultiForm& x) { return {x.p, &x.p->component(0)}; }

std::vector<std::vector<OpPtr>> op_blocks(const std::vector<std::vector<std::optional<PyOp>>>& blocks)
{
    std::vector<std::vector<OpPtr>> b;
    for (const auto& row : blocks) {
        b.emplace_back();
        for (const auto& A : row) b.back().push_back(A ? A->p : nullptr);
    }
    return b;
}

Linearization linearization(const std::string& s)
{
    if (s == "exact") return Linearization::Exact;
    if (s == "approximate") return Linearization::Approximate;
    if (s == "frozen") return Linearization::Frozen;
    if (s == "piecewise") return Linearization::Piecewise;
    throw py::value_error("unknown linearization " + s);
}

using ScheduleList = std::vector<std::pair<PyExpr, std::string>>;

// "" leaves the choice to the -declib_kernels option.
ComposedOptions composed_options(const std::string& evaluation, std::array<int, 2> row_tile = {1, 1},
                                 const ScheduleList& schedule = {})
{
    ComposedOptions o;
    o.row_tile = row_tile;
    for (const auto& [x, s] : schedule) {
        Schedule v;
        if (s == "auto")
            v = Schedule::Auto;
        else if (s == "inline")
            v = Schedule::Inline;
        else if (s == "materialize")
            v = Schedule::Materialize;
        else if (s == "buffer")
            v = Schedule::Buffer;
        else
            throw py::value_error("unknown schedule " + s + " (auto, inline, materialize or buffer)");
        o.schedule.emplace_back(x.e, v);
    }
    if (evaluation == "pernode")
        o.evaluation = Evaluation::PerNode;
    else if (evaluation == "compiled")
        o.evaluation = Evaluation::Compiled;
    else if (!evaluation.empty())
        throw py::value_error("unknown evaluation " + evaluation + " (pernode or compiled)");
    return o;
}

std::string quality_name(DerivativeQuality q) { return to_string(q); }

std::string structure_name(Structure s)
{
    switch (s) {
    case Structure::Constant: return "constant";
    case Structure::Linear: return "linear";
    case Structure::Affine: return "affine";
    case Structure::Bilinear: return "bilinear";
    case Structure::Nonlinear: return "nonlinear";
    }
    return "nonlinear";
}

Structure structure_value(const std::string& s)
{
    if (s == "constant") return Structure::Constant;
    if (s == "linear") return Structure::Linear;
    if (s == "affine") return Structure::Affine;
    if (s == "bilinear") return Structure::Bilinear;
    if (s == "nonlinear") return Structure::Nonlinear;
    throw py::value_error("unknown structure " + s);
}

std::vector<const Form*> form_ptrs(const std::vector<PyForm>& x)
{
    std::vector<const Form*> r;
    for (const auto& f : x) r.push_back(f.p.get());
    return r;
}

std::vector<std::shared_ptr<Form>> form_refs(const std::vector<PyForm>& x)
{
    std::vector<std::shared_ptr<Form>> r;
    for (const auto& f : x) r.push_back(f.p);
    return r;
}

// A linear operator that keeps a Python object alive (a Python Jacobian
// whose handle may be rebuilt at every access).
class KeepPython final : public LinearOperator {
public:
    KeepPython(OpPtr op, py::object keep) : op_(std::move(op)), keep_(std::move(keep)) {}
    ~KeepPython() override
    {
        py::gil_scoped_acquire gil;
        keep_ = py::object();
    }
    const SpacePtr& domain() const noexcept override { return op_->domain(); }
    const SpacePtr& range() const noexcept override { return op_->range(); }
    void apply(const Form& x, Form& y) const override { op_->apply(x, y); }
    void apply_transpose(const Form& y, Form& x) const override { op_->apply_transpose(y, x); }
    Mat assemble(MatType type) const override { return op_->assemble(type); }
    void assemble_into(Mat A) const override { op_->assemble_into(A); }
    Mat assemble_transpose(MatType type) const override { return op_->assemble_transpose(type); }
    bool is_diagonal() const noexcept override { return op_->is_diagonal(); }
    std::size_t symbolic_products() const noexcept override { return op_->symbolic_products(); }
    bool reads_boundary_data() const noexcept override { return op_->reads_boundary_data(); }
    bool reads_exterior_values() const noexcept override { return op_->reads_exterior_values(); }
    bool writes_boundary_data() const noexcept override { return op_->writes_boundary_data(); }
    bool writes_exterior_values() const noexcept override { return op_->writes_exterior_values(); }
    bool has_data_transpose() const noexcept override { return op_->has_data_transpose(); }
    std::string name() const override { return op_->name(); }
    PetscObjectState cache_key() const override { return op_->cache_key(); }
    OpPtr forwarded() const override { return op_; }

private:
    OpPtr op_;
    py::object keep_;
};

// A Python Form borrowing f (valid while f is), in the Python space `space`.
py::object borrow_form(const Form& f, const py::object& space)
{
    static py::object form_class = py::module_::import("declib.forms").attr("Form");
    PyForm h{std::shared_ptr<Form>(const_cast<Form*>(&f), [](Form*) {})};
    return form_class.attr("_from_impl")(space, py::cast(h));
}

// A LinearOperator implemented in Python (a declib.LinearOperator subclass
// without a C++ handle), called back for its action and transpose.
class PythonLinear final : public LinearOperator {
public:
    explicit PythonLinear(py::object op) : op_(std::move(op))
    {
        domain_ = op_.attr("domain").attr("_impl").cast<PySpace>().p;
        range_ = op_.attr("range").attr("_impl").cast<PySpace>().p;
    }
    ~PythonLinear() override
    {
        py::gil_scoped_acquire gil;
        op_ = py::object();
    }
    const SpacePtr& domain() const noexcept override { return domain_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override
    {
        op_.attr("apply")(borrow_form(x, op_.attr("domain")), borrow_form(y, op_.attr("range")));
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        op_.attr("apply_transpose")(borrow_form(y, op_.attr("range")), borrow_form(x, op_.attr("domain")));
    }
    std::string name() const override
    {
        return py::str(py::getattr(op_, "name", py::type::of(op_).attr("__name__"))).cast<std::string>();
    }

private:
    py::object op_;
    SpacePtr domain_, range_;
};

// The C++ operator of a Python LinearOperator: its handle, kept with the
// Python object, or a callback adapter when it has none.
OpPtr python_linear(const py::object& J)
{
    const py::object impl = py::getattr(J, "_impl", py::none());
    if (!impl.is_none()) return std::make_shared<const KeepPython>(impl.cast<PyOp>().p, J);
    return std::make_shared<const PythonLinear>(J);
}

// A Python callable held by a C++ callback: called and released with the GIL.
struct PyCallable {
    py::object f;
    explicit PyCallable(py::object g) : f(std::move(g)) {}
    PyCallable(const PyCallable&) = delete;
    PyCallable& operator=(const PyCallable&) = delete;
    ~PyCallable()
    {
        py::gil_scoped_acquire gil;
        f = py::object();
    }
};

// A Python operator (a MultiOperator handle, a LinearOperator or a Python
// subclass) as a block operator between W and R.
MultiOpPtr python_multi(const py::object& r, const MultiSpacePtr& W, const MultiSpacePtr& R)
{
    if (py::isinstance<PyMultiOp>(r)) return r.cast<PyMultiOp>().p;
    if (r.is_none()) return nullptr;
    return MultiOperator::create({{python_linear(r)}}, W, R);
}

// A NonlinearOperator implemented in Python (a declib.NonlinearOperator
// subclass), so that it can be a node of a composed operator. Forms cross
// as Python Forms that borrow the C++ forms.
class PythonNonlinear final : public NonlinearOperator {
public:
    PythonNonlinear(py::object op, SpacePtr domain, SpacePtr range)
        : op_(std::move(op)), domain_(std::move(domain)), range_(std::move(range))
    {
    }
    ~PythonNonlinear() override
    {
        py::gil_scoped_acquire gil;
        op_ = py::object();
    }
    const SpacePtr& domain() const noexcept override { return domain_; }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override { op_.attr("apply")(in(x), out(y)); }
    OpPtr jacobian(const Form& x) const override { return linear(op_.attr("jacobian")(in(x))); }
    bool has_exact_jacobian() const noexcept override
    {
        try {
            return op_.attr("has_exact_jacobian").cast<bool>();
        } catch (...) {
            return true;
        }
    }
    bool has_dense_jacobian() const noexcept override
    {
        try {
            return py::hasattr(op_, "has_dense_jacobian") && op_.attr("has_dense_jacobian").cast<bool>();
        } catch (...) {
            return false;
        }
    }
    OpPtr approximate_jacobian(const Form& x) const override
    {
        return linear(op_.attr("approximate_jacobian")(in(x)));
    }
    void apply_jacobian(const Form& x, const Form& v, Form& y) const override
    {
        op_.attr("apply_jacobian")(in(x), in(v), out(y));
    }
    void apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const override
    {
        op_.attr("apply_jacobian_transpose")(in(x), in(w), out(z));
    }
    // Second derivatives: the Python properties and methods (declib.NonlinearOperator gives the
    // defaults: none, or zero for linear and affine structures).
    bool has_second_derivative() const noexcept override
    {
        py::gil_scoped_acquire gil;
        try {
            return op_.attr("has_second_derivative").cast<bool>();
        } catch (...) {
            return false;
        }
    }
    void apply_second_derivative(const Form& x, const Form& v1, const Form& v2, Form& y) const override
    {
        op_.attr("apply_second_derivative")(in(x), in(v1), in(v2), out(y));
    }
    void apply_second_derivative_transpose(const Form& x, const Form& v, const Form& w, Form& z) const override
    {
        op_.attr("apply_second_derivative_transpose")(in(x), in(v), borrow_form(w, op_.attr("range")),
                                                      borrow_form(z, op_.attr("domain")));
    }
    using NonlinearOperator::apply_second_derivative;
    using NonlinearOperator::apply_second_derivative_transpose;
    std::string name() const override
    {
        return py::str(py::getattr(op_, "name", py::type::of(op_).attr("__name__"))).cast<std::string>();
    }

private:
    py::object in(const Form& f) const { return borrow_form(f, op_.attr("domain")); }
    py::object out(Form& f) const { return borrow_form(f, op_.attr("range")); }
    static OpPtr linear(const py::object& J) { return python_linear(J); }

    py::object op_;
    SpacePtr domain_, range_;
};

// An NaryOperator implemented in Python (a declib.composed.NaryOperator subclass), so that it can
// be a node of a composed operator. Inputs cross as lists of Python Forms that borrow the C++
// forms. Without Python second-derivative methods (custom_second false), the C++ defaults apply.
class PythonNary final : public NaryOperator {
public:
    PythonNary(py::object op, std::vector<SpacePtr> inputs, SpacePtr range, bool custom_second)
        : op_(std::move(op)), inputs_(std::move(inputs)), range_(std::move(range)), custom_second_(custom_second)
    {
    }
    ~PythonNary() override
    {
        py::gil_scoped_acquire gil;
        op_ = py::object();
    }
    int num_inputs() const noexcept override { return static_cast<int>(inputs_.size()); }
    const SpacePtr& input(int s) const override { return inputs_.at(static_cast<std::size_t>(s)); }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        py::gil_scoped_acquire gil;
        op_.attr("apply")(ins(x), out(y));
    }
    bool is_linear_in(int s) const noexcept override { return flag("is_linear_in", s, false); }
    bool is_linear() const noexcept override
    {
        py::gil_scoped_acquire gil;
        try {
            return op_.attr("is_linear").cast<bool>();
        } catch (...) {
            return false;
        }
    }
    bool depends_on(int s) const noexcept override { return flag("depends_on", s, true); }
    bool has_exact_derivative(int s) const noexcept override { return flag("has_exact_derivative", s, true); }
    bool has_approximate_derivative(int s) const noexcept override
    {
        return flag("has_approximate_derivative", s, true);
    }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override
    {
        py::gil_scoped_acquire gil;
        return python_linear(op_.attr("derivative")(s, ins(x)));
    }
    OpPtr approximate_derivative(int s, const std::vector<const Form*>& x) const override
    {
        py::gil_scoped_acquire gil;
        return python_linear(op_.attr("approximate_derivative")(s, ins(x)));
    }
    bool has_second_derivative(int s, int t) const noexcept override
    {
        if (!custom_second_) return NaryOperator::has_second_derivative(s, t);
        py::gil_scoped_acquire gil;
        try {
            return op_.attr("has_second_derivative")(s, t).cast<bool>();
        } catch (...) {
            return false;
        }
    }
    void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        if (!custom_second_) return NaryOperator::apply_second_derivative(s, t, x, v, u, y);
        py::gil_scoped_acquire gil;
        op_.attr("apply_second_derivative")(s, t, ins(x), in(v, s), in(u, t), out(y));
    }
    void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& w, Form& z) const override
    {
        if (!custom_second_) return NaryOperator::apply_second_derivative_transpose(s, t, x, v, w, z);
        py::gil_scoped_acquire gil;
        op_.attr("apply_second_derivative_transpose")(s, t, ins(x), in(v, s), out(const_cast<Form&>(w)),
                                                      in(z, t));
    }
    std::string name() const override
    {
        py::gil_scoped_acquire gil;
        return py::str(py::getattr(op_, "name", py::type::of(op_).attr("__name__"))).cast<std::string>();
    }

private:
    py::object in(const Form& f, int s) const
    {
        return borrow_form(f, op_.attr("inputs")[py::int_(s)]);
    }
    py::list ins(const std::vector<const Form*>& x) const
    {
        py::list l;
        for (std::size_t s = 0; s < x.size(); ++s) l.append(in(*x[s], static_cast<int>(s)));
        return l;
    }
    py::object out(Form& f) const { return borrow_form(f, op_.attr("range")); }
    bool flag(const char* method, int s, bool fallback) const noexcept
    {
        py::gil_scoped_acquire gil;
        try {
            return op_.attr(method)(s).cast<bool>();
        } catch (...) {
            return fallback;
        }
    }

    py::object op_;
    std::vector<SpacePtr> inputs_;
    SpacePtr range_;
    bool custom_second_;
};

std::vector<PyExpr> expressions(const std::vector<Expr>& es)
{
    std::vector<PyExpr> out;
    for (const Expr& e : es) out.push_back(PyExpr{e});
    return out;
}

FluxCarrier flux_carrier(const std::optional<PyExpr>& flux, const std::optional<PyExpr>& density)
{
    return {flux ? flux->e : Expr(), density ? density->e : Expr()};
}

std::pair<PyExpr, PyExpr> fluxes_tuple(const LimitedFluxes& f) { return {PyExpr{f.flux}, PyExpr{f.walls}}; }

RatioBounds ratio_bounds(const std::string& bounds)
{
    if (bounds == "local") return RatioBounds::Local;
    if (bounds == "global") return RatioBounds::Global;
    if (bounds == "relaxed") return RatioBounds::Relaxed;
    if (bounds == "smooth") return RatioBounds::SmoothExtrema;
    throw py::value_error("unknown ratio bounds " + bounds);
}

RatioNeighbourhood ratio_neighbourhood(const std::string& near)
{
    if (near == "axis") return RatioNeighbourhood::Axis;
    if (near == "star") return RatioNeighbourhood::Star;
    if (near == "block") return RatioNeighbourhood::Block;
    throw py::value_error("unknown ratio neighbourhood " + near);
}

// The options of the bound of a TRiSK edge value: (bound, kappa, ratio bounds, neighbourhood, band, relaxation,
// lower, upper).
using PyEdgeBound = std::tuple<std::string, Real, std::string, std::string, Real, Real, Real, Real>;
EdgeBoundOptions edge_bound(const PyEdgeBound& t)
{
    EdgeBoundOptions o;
    const std::string& b = std::get<0>(t);
    if (b == "none") o.bound = EdgeBound::None;
    else if (b == "positive") o.bound = EdgeBound::Positive;
    else if (b == "local") o.bound = EdgeBound::Local;
    else throw TypeError("unknown edge bound '" + b + "'");
    o.kappa = std::get<1>(t);
    o.ratio_bounds = ratio_bounds(std::get<2>(t));
    o.neighbourhood = ratio_neighbourhood(std::get<3>(t));
    std::tie(o.band, o.relaxation, o.lower, o.upper) =
        std::tuple(std::get<4>(t), std::get<5>(t), std::get<6>(t), std::get<7>(t));
    return o;
}

std::shared_ptr<const InteriorScheme> interior_scheme(const std::string& s, Real eps, int velocity_order,
                                                      const std::string& sw = "sign", Real width = 0,
                                                      const std::string& bound = "none", Real kappa = 2,
                                                      const std::string& ratio = "local", Real band = 1,
                                                      Real relaxation = 0.5, const std::string& stencil = "pencil",
                                                      bool geometric = false)
{
    ExtrusionScheme::Options o;
    o.geometric_carrier = geometric;
    if (bound == "none") o.bound = FaceBound::None;
    else if (bound == "positive") o.bound = FaceBound::Positive;
    else if (bound == "monotone") o.bound = FaceBound::Monotone;
    else if (bound == "monotone-smooth") o.bound = FaceBound::SmoothExtrema;
    else throw py::value_error("unknown face bound " + bound);
    o.bound_kappa = kappa;
    // "<bounds>[/<neighbourhood>]".
    const auto cut = ratio.find('/');
    const std::string bounds = ratio.substr(0, cut), near = cut == std::string::npos ? "star" : ratio.substr(cut + 1);
    o.ratio_bounds = ratio_bounds(bounds);
    o.ratio_neighbourhood = ratio_neighbourhood(near);
    o.ratio_band = band;
    o.ratio_relaxation = relaxation;
    o.weno_epsilon = eps;
    o.velocity_order = velocity_order;
    if (s == "centered" || s == "centered4" || s == "centered6") {
        o.reconstruction = Reconstruction::Centered;
        if (s != "centered") o.centered_order = s.back() - '0';
    }
    else if (s == "upwind") o.reconstruction = Reconstruction::Upwind;
    else if (s == "weno3") o.reconstruction = Reconstruction::WENO3;
    else if (s == "weno5") o.reconstruction = Reconstruction::WENO5;
    else if (s.rfind("weno:", 0) == 0 || s.rfind("teno:", 0) == 0 || s.rfind("ao:", 0) == 0) {
        // "weno:<order>:<weights>[:<option>...]" (the WENO family), "teno:<order>[:<option>...]" or
        // "ao:<scheme>[:<option>...]" (the adaptive-order family: weno_ao, cweno_z), options p=, lambda=, c=, q=,
        // ct=, s=, smooth, adaptive, hi=, lo=, mp, alpha=, bvd, beta=, eps= (EpsilonScale::Fixed) and dm
        // (EpsilonScale::DomainMean); without eps= or dm, EpsilonScale::Auto.
        std::vector<std::string> parts;
        for (std::size_t at = 0, next; at <= s.size(); at = next + 1) {
            next = s.find(':', at);
            if (next == std::string::npos) next = s.size();
            parts.push_back(s.substr(at, next - at));
        }
        const bool teno = parts[0] == "teno", ao = parts[0] == "ao";
        if (parts.size() < (teno || ao ? 2u : 3u)) throw py::value_error("bad reconstruction family spec " + s);
        o.reconstruction = teno ? Reconstruction::TENO : ao ? Reconstruction::AdaptiveOrder : Reconstruction::WENO;
        std::size_t first = 2;
        if (ao) {
            const std::string& a = parts[1];
            if (a == "weno_ao") o.recon.adaptive = AdaptiveOrderScheme::WenoAO;
            else if (a == "cweno_z") o.recon.adaptive = AdaptiveOrderScheme::CentralWenoZ;
            else throw py::value_error("unknown adaptive-order scheme " + a);
        }
        else o.recon.order = std::stoi(parts[1]);
        if (!teno && !ao) {
            first = 3;
            const std::string& w = parts[2];
            if (w == "jiang_shu") o.recon.weights = WenoWeights::JiangShu;
            else if (w == "z") o.recon.weights = WenoWeights::Z;
            else if (w == "z_plus") o.recon.weights = WenoWeights::ZPlus;
            else if (w == "central_upwind") o.recon.weights = WenoWeights::CentralUpwind;
            else throw py::value_error("unknown WENO weight rule " + w);
        }
        for (std::size_t i = first; i < parts.size(); ++i) {
            const auto eq = parts[i].find('=');
            const std::string key = parts[i].substr(0, eq);
            const Real value = eq == std::string::npos ? 0 : std::stod(parts[i].substr(eq + 1));
            if (key == "p") o.recon.z_power = value;
            else if (key == "lambda") o.recon.zplus_lambda = value;
            else if (key == "c") o.recon.gamma_constant = value;
            else if (key == "q") o.recon.gamma_power = value;
            else if (key == "ct") o.recon.teno_cutoff = value;
            else if (key == "s") o.recon.teno_steepness = value;
            else if (key == "smooth") o.recon.teno_cutoff_kind = TenoCutoff::Smooth;
            else if (key == "adaptive") o.recon.adaptive_cutoff = true;
            else if (key == "hi") o.recon.linear_weight_high = value;
            else if (key == "lo") o.recon.linear_weight_low = value;
            else if (key == "mp") o.recon.monotonicity_preserving = true;
            else if (key == "alpha") o.recon.mp_alpha = value;
            else if (key == "bvd") o.recon.bvd = true;
            else if (key == "beta") o.recon.thinc_beta = value;
            else if (key == "eps") {
                o.recon.epsilon_scale = EpsilonScale::Fixed;
                o.recon.fixed_epsilon = value;
            }
            else if (key == "dm") o.recon.epsilon_scale = EpsilonScale::DomainMean;
            else throw py::value_error("unknown reconstruction family option " + parts[i]);
        }
    }
    else if (s.rfind("limited:", 0) == 0 || s == "mp5" || s.rfind("mp5:", 0) == 0 || s == "ppm" || s.rfind("ppm:", 0) == 0) {
        // "limited:<limiter>" (mc, koren, superbee; on blocks barth_jespersen), "mp5[:alpha=<alpha>]" or "ppm",
        // each with ":bvd" and ":beta=<beta>".
        std::vector<std::string> parts;
        for (std::size_t at = 0, next; at <= s.size(); at = next + 1) {
            next = s.find(':', at);
            if (next == std::string::npos) next = s.size();
            parts.push_back(s.substr(at, next - at));
        }
        std::size_t first = 1;
        if (parts[0] == "limited") {
            first = 2;
            if (parts.size() < 2) throw py::value_error("bad limited reconstruction spec " + s);
            const std::string& l = parts[1];
            o.reconstruction = Reconstruction::Limited;
            if (l == "mc") o.recon.limiter = SlopeLimiter::MonotonizedCentral;
            else if (l == "koren") o.recon.limiter = SlopeLimiter::Koren;
            else if (l == "superbee") o.recon.limiter = SlopeLimiter::Superbee;
            else if (l == "barth_jespersen") o.recon.block_limiter = BlockLimiter::BarthJespersen;
            else throw py::value_error("unknown slope limiter " + l);
        }
        else o.reconstruction = parts[0] == "mp5" ? Reconstruction::MP5 : Reconstruction::PPM;
        for (std::size_t i = first; i < parts.size(); ++i) {
            if (parts[i].rfind("alpha=", 0) == 0) o.recon.mp_alpha = std::stod(parts[i].substr(6));
            else if (parts[i] == "bvd") o.recon.bvd = true;
            else if (parts[i].rfind("beta=", 0) == 0) o.recon.thinc_beta = std::stod(parts[i].substr(5));
            else throw py::value_error("unknown limited reconstruction option " + parts[i]);
        }
    }
    else throw py::value_error("unknown reconstruction " + s);
    if (sw == "sign") o.upwind_switch = UpwindSwitch::Sign;
    else if (sw == "tanh") o.upwind_switch = UpwindSwitch::Tanh;
    else if (sw == "algebraic") o.upwind_switch = UpwindSwitch::Algebraic;
    else throw py::value_error("unknown upwind switch " + sw);
    o.switch_width = width;
    // "<stencil>[/<indicator space>]"
    const auto slash = stencil.find('/');
    const std::string st = stencil.substr(0, slash);
    const std::string ind = slash == std::string::npos ? "auto" : stencil.substr(slash + 1);
    if (st == "pencil") o.stencil = ExtrusionStencil::Pencil;
    else if (st == "block") o.stencil = ExtrusionStencil::Block;
    else if (st == "directional") o.stencil = ExtrusionStencil::Directional;
    else if (st == "sector") o.stencil = ExtrusionStencil::Sector;
    else throw py::value_error("unknown extrusion stencil " + st);
    if (ind == "auto") o.indicators = IndicatorSpace::Auto;
    else if (ind == "reference") o.indicators = IndicatorSpace::Reference;
    else if (ind == "physical") o.indicators = IndicatorSpace::Physical;
    else throw py::value_error("unknown indicator space " + ind);
    return ExtrusionScheme::create(o);
}

LieFiber lie_fiber(const std::string& s)
{
    if (s == "gradient") return LieFiber::Gradient;
    if (s == "adjoint") return LieFiber::Adjoint;
    throw py::value_error("unknown fiber term " + s + " (gradient or adjoint)");
}

// "" means "infer from the space" where a caller allows it.
std::optional<FieldKind> field_kind(const std::string& s)
{
    if (s.empty()) return std::nullopt;
    if (s == "components") return FieldKind::Components;
    if (s == "one_form") return FieldKind::OneForm;
    if (s == "n_minus_one_form") return FieldKind::NMinusOneForm;
    throw py::value_error("unknown field kind " + s);
}

FieldKind field_kind_or_components(const std::string& s) { return field_kind(s).value_or(FieldKind::Components); }

FiberProduct fiber_product(const std::string& s)
{
    if (s == "scalar") return FiberProduct::scalar();
    if (s == "scale") return FiberProduct::scale();
    if (s == "dot") return FiberProduct::dot();
    if (s == "cross") return FiberProduct::cross();
    throw py::value_error("unknown fiber product " + s);
}

const InteriorProduct& as_interior(const PyBilinear& B)
{
    const auto* ip = dynamic_cast<const InteriorProduct*>(B.p.get());
    if (!ip) throw TypeError(B.p->name() + " is not an interior product");
    return *ip;
}

PyTopology make_stag_topology(const std::vector<PetscInt>& cells, const std::vector<std::string>& bnd,
                              int stencil_width, const py::object& comm)
{
    const auto build = [&]<int Dim>() -> PyTopology {
        typename stag::Topology<Dim>::Options o;
        for (int a = 0; a < Dim; ++a) {
            o.cells[a] = cells[a];
            o.boundary[a] = boundary(bnd[a]);
        }
        o.stencil_width = stencil_width;
        return {stag::Topology<Dim>::create(as_comm(comm), o)};
    };
    if (cells.size() != bnd.size()) throw py::value_error("need one boundary type per axis");
    switch (cells.size()) {
    case 1: return build.template operator()<1>();
    case 2: return build.template operator()<2>();
    case 3: return build.template operator()<3>();
    default: throw py::value_error("StagTopology supports 1 to 3 dimensions");
    }
}

PyGeometry make_rectilinear_geometry(const PyTopology& t, const std::vector<Real>& lengths,
                                     const std::vector<Real>& origin, const std::vector<std::string>& layout)
{
    const auto build = [&]<int Dim>() -> PyGeometry {
        auto topo = std::dynamic_pointer_cast<const stag::Topology<Dim>>(t.p);
        if (!topo) throw TypeError("RectilinearGeometry needs a structured topology");
        typename stag::RectilinearGeometry<Dim>::Options o;
        for (int a = 0; a < Dim; ++a) {
            o.lengths[a] = lengths.at(a);
            o.origin[a] = origin.at(a);
            o.layout[a] = axis_layout(layout.at(a));
        }
        return {stag::RectilinearGeometry<Dim>::create(topo, o)};
    };
    switch (t.p->dimension()) {
    case 1: return build.template operator()<1>();
    case 2: return build.template operator()<2>();
    default: return build.template operator()<3>();
    }
}

// A batched MapFunction calling f(points) with a (P, n) float array; f
// returns P * out values (any shape). None gives an empty function.
MapFunction py_map_function(const py::object& f, int n, int out_per_point, const char* what)
{
    if (f.is_none()) return {};
    return [f, n, out_per_point, what](std::span<const Real> in, std::span<Real> out) {
        py::gil_scoped_acquire gil;
        const auto P = static_cast<py::ssize_t>(in.size() / static_cast<std::size_t>(n));
        py::array_t<Real> a({P, static_cast<py::ssize_t>(n)});
        std::copy(in.begin(), in.end(), a.mutable_data());
        py::object r = f(a);
        auto arr = py::array_t<Real, py::array::c_style | py::array::forcecast>::ensure(r);
        if (!arr || static_cast<std::size_t>(arr.size()) != out.size())
            throw TypeError(std::string(what) + " must return " + std::to_string(out_per_point) +
                            " values per point (" + std::to_string(out.size()) + " in all)");
        std::copy(arr.data(), arr.data() + arr.size(), out.begin());
    };
}

DualPlacement placement_of(const std::string& s)
{
    if (s == "reference_centre") return DualPlacement::ReferenceCentre;
    if (s == "barycentric") return DualPlacement::Barycentric;
    throw py::value_error("dual placement must be 'reference_centre' or 'barycentric', not '" + s + "'");
}

// A separable AnalyticGeometry from one scalar callable per axis (and optional derivatives).
PyGeometry make_separable_geometry(const PyTopology& t, const std::vector<py::object>& maps,
                                   const std::vector<py::object>& derivatives, const std::vector<Real>& lengths,
                                   const std::vector<Real>& origin, const std::vector<std::string>& layout,
                                   const std::string& placement)
{
    const int n = t.p->dimension();
    if (static_cast<int>(maps.size()) != n) throw py::value_error("separable: give one function per axis");
    if (!derivatives.empty() && static_cast<int>(derivatives.size()) != n)
        throw py::value_error("separable: give one derivative per axis, or none");
    const auto scalar = [](py::object f) -> std::function<Real(Real)> {
        if (f.is_none()) return {};
        auto keep = std::make_shared<py::object>(std::move(f));
        return [keep](Real x) {
            py::gil_scoped_acquire gil;
            return (*keep)(x).cast<Real>();
        };
    };
    const auto build = [&]<int Dim>() -> PyGeometry {
        auto topo = std::dynamic_pointer_cast<const stag::Topology<Dim>>(t.p);
        if (!topo) throw TypeError("AnalyticGeometry needs a structured topology");
        std::array<typename stag::AnalyticGeometry<Dim>::AxisMap, Dim> axes;
        for (int a = 0; a < Dim; ++a) {
            axes[a].f = scalar(maps[static_cast<std::size_t>(a)]);
            if (!derivatives.empty()) axes[a].derivative = scalar(derivatives[static_cast<std::size_t>(a)]);
        }
        typename stag::AnalyticGeometry<Dim>::Options o;
        o.dual_placement = placement_of(placement);
        for (int a = 0; a < Dim; ++a) {
            o.lengths[a] = lengths.at(a);
            o.origin[a] = origin.at(a);
            o.layout[a] = axis_layout(layout.at(a));
        }
        return {stag::AnalyticGeometry<Dim>::separable(topo, axes, o)};
    };
    switch (n) {
    case 1: return build.template operator()<1>();
    case 2: return build.template operator()<2>();
    default: return build.template operator()<3>();
    }
}

PyGeometry make_analytic_geometry(const PyTopology& t, const py::object& map, const py::object& jacobian,
                                  const std::vector<Real>& lengths, const std::vector<Real>& origin,
                                  const std::vector<std::string>& layout, bool orthogonal, const std::string& placement,
                                  int checkpoint_degree)
{
    const int n = t.p->dimension();
    const auto build = [&]<int Dim>() -> PyGeometry {
        auto topo = std::dynamic_pointer_cast<const stag::Topology<Dim>>(t.p);
        if (!topo) throw TypeError("AnalyticGeometry needs a structured topology");
        typename stag::AnalyticGeometry<Dim>::Options o;
        o.map = py_map_function(map, Dim, Dim, "the map");
        o.jacobian = py_map_function(jacobian, Dim, Dim * Dim, "the Jacobian");
        o.orthogonal = orthogonal;
        o.checkpoint_degree = checkpoint_degree;
        o.dual_placement = placement_of(placement);
        for (int a = 0; a < Dim; ++a) {
            o.lengths[a] = lengths.at(a);
            o.origin[a] = origin.at(a);
            o.layout[a] = axis_layout(layout.at(a));
        }
        return {stag::AnalyticGeometry<Dim>::create(topo, o)};
    };
    switch (n) {
    case 1: return build.template operator()<1>();
    case 2: return build.template operator()<2>();
    default: return build.template operator()<3>();
    }
}

// A PolynomialGeometry from flat nodes (x fastest) or from a map.
PyGeometry make_polynomial_geometry(const PyTopology& t, const py::object& nodes, const py::object& map, int degree,
                                    const std::vector<Real>& lengths, const std::vector<Real>& origin,
                                    const std::vector<std::string>& layout, const std::string& placement)
{
    const int n = t.p->dimension();
    const auto build = [&]<int Dim>() -> PyGeometry {
        auto topo = std::dynamic_pointer_cast<const stag::Topology<Dim>>(t.p);
        if (!topo) throw TypeError("PolynomialGeometry needs a structured topology");
        typename stag::PolynomialGeometry<Dim>::Options o;
        o.degree = degree;
        o.dual_placement = placement_of(placement);
        for (int a = 0; a < Dim; ++a) {
            o.lengths[a] = lengths.at(a);
            o.origin[a] = origin.at(a);
            o.layout[a] = axis_layout(layout.at(a));
        }
        if (!map.is_none()) return {stag::PolynomialGeometry<Dim>::interpolate(topo, py_map_function(map, Dim, Dim, "the map"), o)};
        auto arr = py::array_t<Real, py::array::c_style | py::array::forcecast>::ensure(nodes);
        if (!arr) throw py::value_error("nodes must be an array of floats");
        return {stag::PolynomialGeometry<Dim>::create(topo, std::span<const Real>(arr.data(), static_cast<std::size_t>(arr.size())), o)};
    };
    switch (n) {
    case 1: return build.template operator()<1>();
    case 2: return build.template operator()<2>();
    default: return build.template operator()<3>();
    }
}

// Reference node positions per axis of a polynomial geometry that would be built with these options.
py::list polynomial_reference_nodes(const PyTopology& t, int degree, const std::vector<Real>& lengths,
                                    const std::vector<Real>& origin, const std::vector<std::string>& layout)
{
    py::list out;
    const int n = t.p->dimension();
    const auto get = [&]<int Dim>() {
        const auto* s = dynamic_cast<const stag::Topology<Dim>*>(t.p.get());
        if (!s) throw TypeError("reference nodes need a structured topology");
        for (int a = 0; a < Dim; ++a) {
            const stag::AxisGrid g =
                stag::AxisGrid::make(static_cast<int>(s->options().cells[a]), s->periodic(a), axis_layout(layout.at(a)),
                                     origin.at(a), lengths.at(a) == 0 ? Real(1) : lengths.at(a));
            out.append(py::array_t<Real>(py::cast(stag::PolynomialGeometry<Dim>::reference_nodes(g, degree))));
        }
    };
    switch (n) {
    case 1: get.template operator()<1>(); break;
    case 2: get.template operator()<2>(); break;
    default: get.template operator()<3>(); break;
    }
    return out;
}

const MappedGeometry& mapped_of(const PyGeometry& g)
{
    const auto* m = dynamic_cast<const MappedGeometry*>(g.p.get());
    if (!m) throw TypeError("the geometry is not a mapped geometry");
    return *m;
}

// Evaluate the map (jac = false) or its Jacobian at the rows of xi, shape (P, n).
py::array_t<Real> eval_map(const PyGeometry& g, py::array_t<Real, py::array::c_style | py::array::forcecast> xi, bool jac,
                           bool grid = false)
{
    const MappedGeometry& m = mapped_of(g);
    const int n = g.p->topology().dimension();
    if (xi.size() % n != 0) throw py::value_error("need n reference coordinates per point");
    const py::ssize_t P = xi.size() / n;
    std::vector<py::ssize_t> shape = {P, n};
    if (jac) shape.push_back(n);
    py::array_t<Real> out(shape);
    std::span<const Real> in(xi.data(), static_cast<std::size_t>(xi.size()));
    std::span<Real> o(out.mutable_data(), static_cast<std::size_t>(out.size()));
    if (grid) stag::grid_jacobian(m, in, o);
    else if (jac) m.jacobian(in, o);
    else m.map(in, o);
    return out;
}

// Reference lengths, origin, axis layouts, whether a Jacobian was
// given (analytic only) and periodic shifts of a structured mapped geometry.
py::tuple mapped_extent(const PyGeometry& g)
{
    const auto get = [&]<int Dim>(const stag::GridMappedGeometry<Dim>* u) -> py::tuple {
        py::list lengths, origin, layouts, shifts;
        for (int a = 0; a < Dim; ++a) {
            lengths.append(u->length(a));
            origin.append(u->origin(a));
            layouts.append(layout_name(u->layout(a)));
            const auto s = u->period_shift(a);
            shifts.append(std::vector<Real>(s.begin(), s.end()));
        }
        const auto* an = dynamic_cast<const stag::AnalyticGeometry<Dim>*>(u);
        return py::make_tuple(lengths, origin, layouts, an && an->has_jacobian(), shifts,
                              an ? an->checkpoint_degree() : 0);
    };
    if (auto* u = dynamic_cast<const stag::GridMappedGeometry<1>*>(g.p.get())) return get(u);
    if (auto* u = dynamic_cast<const stag::GridMappedGeometry<2>*>(g.p.get())) return get(u);
    if (auto* u = dynamic_cast<const stag::GridMappedGeometry<3>*>(g.p.get())) return get(u);
    throw TypeError("mapped_extent() needs a structured mapped geometry");
}

// Degree, node array (shape (n_x[, n_y[, n_z]], n), ij order) and reference
// node positions per axis of a polynomial geometry.
py::tuple polynomial_info(const PyGeometry& g)
{
    const auto get = [&]<int Dim>(const stag::PolynomialGeometry<Dim>* u) -> py::tuple {
        std::vector<py::ssize_t> shape;
        for (int a = Dim - 1; a >= 0; --a) shape.push_back(u->node_counts()[a]);
        shape.push_back(Dim);
        py::array_t<Real> zyx(shape);
        std::copy(u->nodes().begin(), u->nodes().end(), zyx.mutable_data());
        std::vector<py::ssize_t> perm;
        for (int a = Dim - 1; a >= 0; --a) perm.push_back(a);
        perm.push_back(Dim);
        py::object ij = py::module_::import("numpy").attr("ascontiguousarray")(zyx.attr("transpose")(py::cast(perm)));
        py::list ref;
        for (int a = 0; a < Dim; ++a) ref.append(py::array_t<Real>(py::cast(u->reference_nodes(a))));
        return py::make_tuple(u->degree(), ij, ref);
    };
    if (auto* u = dynamic_cast<const stag::PolynomialGeometry<1>*>(g.p.get())) return get(u);
    if (auto* u = dynamic_cast<const stag::PolynomialGeometry<2>*>(g.p.get())) return get(u);
    if (auto* u = dynamic_cast<const stag::PolynomialGeometry<3>*>(g.p.get())) return get(u);
    throw TypeError("polynomial_info() needs a PolynomialGeometry");
}

// "rectilinear", "analytic", "polynomial" or "other".
std::string geometry_kind(const PyGeometry& g)
{
    if (stag::axis_grids(*g.p)) return "rectilinear";
    const auto* m = g.p.get();
    if (dynamic_cast<const stag::PolynomialGeometry<1>*>(m) || dynamic_cast<const stag::PolynomialGeometry<2>*>(m) ||
        dynamic_cast<const stag::PolynomialGeometry<3>*>(m))
        return "polynomial";
    if (dynamic_cast<const stag::AnalyticGeometry<1>*>(m) || dynamic_cast<const stag::AnalyticGeometry<2>*>(m) ||
        dynamic_cast<const stag::AnalyticGeometry<3>*>(m))
        return "analytic";
    return "other";
}

Real spacing(const PyGeometry& g, int axis)
{
    if (const auto axes = stag::axis_grids(*g.p)) {
        if (axis < 0 || axis >= g.p->topology().dimension()) throw py::index_error("axis out of range");
        return (*axes)[axis].h;
    }
    throw TypeError("spacing() needs a RectilinearGeometry");
}

// Cells and periodicity of a structured topology, for declib.post.
py::tuple stag_shape(const PyTopology& t)
{
    const auto get = [&]<int Dim>() -> py::tuple {
        const auto* s = dynamic_cast<const stag::Topology<Dim>*>(t.p.get());
        if (!s) throw TypeError("cells() needs a structured topology");
        py::list cells, periodic;
        for (int a = 0; a < Dim; ++a) {
            cells.append(s->options().cells[a]);
            periodic.append(s->periodic(a));
        }
        return py::make_tuple(cells, periodic);
    };
    switch (t.p->dimension()) {
    case 1: return get.template operator()<1>();
    case 2: return get.template operator()<2>();
    default: return get.template operator()<3>();
    }
}

// Lengths, origin and axis layouts of a rectilinear geometry.
py::tuple rectilinear_extent(const PyGeometry& g)
{
    const auto get = [&]<int Dim>(const stag::RectilinearGeometry<Dim>* u) -> py::tuple {
        py::list lengths, origin, layouts;
        for (int a = 0; a < Dim; ++a) {
            lengths.append(u->length(a));
            origin.append(u->origin(a));
            layouts.append(layout_name(u->layout(a)));
        }
        return py::make_tuple(lengths, origin, layouts);
    };
    if (auto* u = dynamic_cast<const stag::RectilinearGeometry<1>*>(g.p.get())) return get(u);
    if (auto* u = dynamic_cast<const stag::RectilinearGeometry<2>*>(g.p.get())) return get(u);
    if (auto* u = dynamic_cast<const stag::RectilinearGeometry<3>*>(g.p.get())) return get(u);
    throw TypeError("lengths() needs a RectilinearGeometry");
}

// omega(*x) returns a float or a sequence of components.
CoefficientFunction coefficient_function(py::object f)
{
    return [f](std::span<const Real> x, std::span<Real> out) {
        py::gil_scoped_acquire gil;
        py::tuple args(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) args[i] = py::float_(x[i]);
        py::object r = f(*args);
        if (py::isinstance<py::float_>(r) || py::isinstance<py::int_>(r)) {
            if (out.size() != 1) throw TypeError("coefficient returned one value, expected " + std::to_string(out.size()));
            out[0] = r.cast<Real>();
            return;
        }
        const auto v = r.cast<std::vector<Real>>();
        if (v.size() != out.size())
            throw TypeError("coefficient returned " + std::to_string(v.size()) + " values, expected " +
                            std::to_string(out.size()));
        std::copy(v.begin(), v.end(), out.begin());
    };
}

Material::Options material_options(const std::string& average, const std::string& reading, int order,
                                   const std::string& series)
{
    Material::Options o;
    if (series == "straight")
        o.series = MaterialSeries::Straight;
    else if (series == "twisted")
        o.series = MaterialSeries::Twisted;
    else
        throw TypeError("material series must be 'straight' or 'twisted', not '" + series + "'");
    o.average = coefficient_average_from_string(average);
    o.reading = field_kind_or_components(reading);
    o.quadrature = Quadrature{order};
    return o;
}

MaterialSet material_set(const std::map<int, PyMaterial>& m)
{
    MaterialSet w;
    for (const auto& [j, mat] : m) w.set(j, mat.p);
    return w;
}

FormFunction form_function(py::object omega)
{
    return [omega](std::span<const Real> x, std::span<Scalar> out) {
        py::gil_scoped_acquire gil;
        py::tuple args(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) args[i] = py::float_(x[i]);
        py::object r = omega(*args);
        if (py::isinstance<py::float_>(r) || py::isinstance<py::int_>(r)) {
            if (out.size() != 1) throw TypeError("form function returned one value, expected " +
                                                 std::to_string(out.size()));
            out[0] = r.cast<Scalar>();
            return;
        }
        const auto v = r.cast<std::vector<Scalar>>();
        if (v.size() != out.size())
            throw TypeError("form function returned " + std::to_string(v.size()) + " values, expected " +
                            std::to_string(out.size()));
        std::copy(v.begin(), v.end(), out.begin());
    };
}

std::vector<EssentialCondition> conditions(const py::list& items)
{
    std::vector<EssentialCondition> out;
    for (const auto& item : items) {
        auto t = item.cast<py::tuple>();
        EssentialCondition c;
        c.region = t[0].cast<BoundaryRegion>();
        if (py::isinstance<PyForm>(t[1]))
            c = EssentialCondition::from_boundary_form(c.region, *t[1].cast<PyForm>().p);
        else if (!t[1].is_none())
            c.value = form_function(py::reinterpret_borrow<py::object>(t[1]));
        if (t.size() > 2) c.kind = field_kind_or_components(t[2].cast<std::string>());
        if (t.size() > 4 && !t[3].is_none()) {
            c.codifferential_value = form_function(py::reinterpret_borrow<py::object>(t[3]));
            c.codifferential_kind = field_kind_or_components(t[4].cast<std::string>());
        }
        out.push_back(std::move(c));
    }
    return out;
}

// (region, star_value, star_kind, star_derivative_value, star_derivative_kind,
//  value, kind, codifferential_value, codifferential_kind) tuples.
std::vector<NaturalCondition> natural_conditions(const py::list& items)
{
    std::vector<NaturalCondition> out;
    for (const auto& item : items) {
        auto t = item.cast<py::tuple>();
        NaturalCondition c;
        c.region = t[0].cast<BoundaryRegion>();
        const auto read = [&](std::size_t i, std::optional<FormFunction>& f, FieldKind& kind) {
            if (!t[i].is_none()) f = form_function(py::reinterpret_borrow<py::object>(t[i]));
            kind = field_kind_or_components(t[i + 1].cast<std::string>());
        };
        read(1, c.star_value, c.star_kind);
        read(3, c.star_derivative_value, c.star_derivative_kind);
        read(5, c.value, c.kind);
        read(7, c.codifferential_value, c.codifferential_kind);
        out.push_back(std::move(c));
    }
    return out;
}

// The WENO weights of the face values of TriskQ, MassFluxRatio and FaceValue.
WenoWeights edge_weno_weights(const std::string& w)
{
    if (w == "jiang_shu") return WenoWeights::JiangShu;
    if (w == "z") return WenoWeights::Z;
    throw TypeError("the WENO weights must be jiang_shu or z, got '" + w + "'");
}

} // namespace

PYBIND11_MODULE(_core, m)
{
    m.doc() = "Compiled core of DecLib++ (private; use the declib package).";
    if (import_petsc4py() < 0) throw py::error_already_set();

    // Translators run most recent first, so the base class goes first.
    py::register_exception<declib::Error>(m, "Error", PyExc_RuntimeError);
    py::register_exception<declib::PetscException>(m, "PetscError", PyExc_RuntimeError);
    py::register_exception<declib::TypeError>(m, "TypeError", PyExc_TypeError);

    py::class_<PyTopology>(m, "Topology")
        .def("dimension", [](const PyTopology& t) { return t.p->dimension(); })
        .def("num_owned", [](const PyTopology& t, const std::string& c, int k) { return t.p->num_owned(cellset(c, k)); })
        .def("num_global", [](const PyTopology& t, const std::string& c, int k) { return t.p->num_global(cellset(c, k)); })
        .def("incidence", [](const PyTopology& t, const std::string& c, int k) {
            return wrap_owned(t.p->incidence(cellset(c, k)));
        })
        .def("stag_shape", &stag_shape);
    m.def("StagTopology", &make_stag_topology, py::arg("cells"), py::arg("boundary"), py::arg("stencil_width"), py::arg("comm") = py::none());

    py::class_<PyGeometry>(m, "Geometry")
        .def("dual_placement", [](const PyGeometry& g) {
            switch (g.p->dual_placement()) {
            case DualPlacement::Circumcentric: return "circumcentric";
            case DualPlacement::Barycentric: return "barycentric";
            default: return "reference_centre";
            }
        })
        .def("is_orthogonal", [](const PyGeometry& g) { return g.p->is_orthogonal(); })
        .def("spacing", &spacing)
        .def("rectilinear_extent", &rectilinear_extent)
        .def("mapped_extent", &mapped_extent)
        .def("polynomial_info", &polynomial_info)
        .def("kind", &geometry_kind)
        .def("map_points", [](const PyGeometry& g, py::array_t<Real, py::array::c_style | py::array::forcecast> xi) {
            return eval_map(g, std::move(xi), false);
        })
        .def("jacobian_points", [](const PyGeometry& g, py::array_t<Real, py::array::c_style | py::array::forcecast> xi) {
            return eval_map(g, std::move(xi), true);
        })
        .def("separable_planes", [](const PyGeometry& g) -> py::object {
            // The vertex planes of a separable AnalyticGeometry, or None.
            const auto get = [&]<int Dim>(const stag::AnalyticGeometry<Dim>* an) -> py::object {
                if (!an || !an->is_separable()) return py::none();
                py::list planes;
                for (int a = 0; a < Dim; ++a) planes.append(an->vertex_planes(a));
                return planes;
            };
            if (auto* a = dynamic_cast<const stag::AnalyticGeometry<1>*>(g.p.get())) return get(a);
            if (auto* a = dynamic_cast<const stag::AnalyticGeometry<2>*>(g.p.get())) return get(a);
            if (auto* a = dynamic_cast<const stag::AnalyticGeometry<3>*>(g.p.get())) return get(a);
            return py::none();
        })
        .def("grid_jacobian_points", [](const PyGeometry& g, py::array_t<Real, py::array::c_style | py::array::forcecast> xi) {
            return eval_map(g, std::move(xi), true, true);
        })
        .def("reference_geometry", [](const PyGeometry& g) {
            const Geometry* r = stag::reference_geometry(*g.p);
            if (!r) throw TypeError("reference_geometry() needs a structured mapped geometry");
            // Shares ownership with the mapped geometry, which keeps it.
            return PyGeometry{std::shared_ptr<const Geometry>(g.p, r)};
        });
    m.def("RectilinearGeometry", &make_rectilinear_geometry);
    m.def("AnalyticGeometry", &make_analytic_geometry);
    m.def("SeparableGeometry", &make_separable_geometry);
    m.def("PolynomialGeometry", &make_polynomial_geometry);
    m.def("polynomial_reference_nodes", &polynomial_reference_nodes);

    py::class_<BoundaryRegion>(m, "BoundaryRegion")
        .def_static("all", &BoundaryRegion::all)
        .def_static("face", [](int axis, bool high) { return BoundaryRegion::face(axis, high ? Side::High : Side::Low); });

    py::class_<PyManifold>(m, "DiscreteManifold")
        .def(py::init([](const PyTopology& t, const PyGeometry& g, bool straight_on_primal) {
            return PyManifold{DiscreteManifold::create(t.p, g.p,
                                                       straight_on_primal ? GridMapping::straight_on_primal()
                                                                          : GridMapping::twisted_on_primal())};
        }))
        .def("space", [](const PyManifold& M, int k, const std::string& o, const std::string& kind, int rank,
                         const std::string& fiber) {
            return PySpace{M.p->space(k, orientation(o), bundle(kind, rank, fiber))};
        })
        .def("boundary_space", [](const PyManifold& M, int k, const std::string& o, const std::string& kind, int rank,
                                  const std::string& fiber) {
            return PySpace{M.p->boundary_space(k, orientation(o), bundle(kind, rank, fiber))};
        })
        // (is_trivial, is_flat) of the connection for a bundle, or None.
        .def("connection", [](const PyManifold& M, const std::string& kind, int rank,
                              const std::string& fiber) -> py::object {
            const auto c = M.p->connection(bundle(kind, rank, fiber));
            if (!c) return py::none();
            return py::make_tuple(c->is_trivial(), c->is_flat());
        });

    py::class_<PySpace>(m, "FormSpace")
        .def("dm", [](const PySpace& s) { return wrap(s.p->dm()); })
        .def("global_size", [](const PySpace& s) { return s.p->global_size(); })
        .def("local_size", [](const PySpace& s) { return s.p->local_size(); })
        .def("complex", [](const PySpace& s) { return s.p->cells().complex == Complex::Primal ? "primal" : "dual"; })
        .def("is_boundary", [](const PySpace& s) { return s.p->is_boundary(); })
        .def("is_global", [](const PySpace& s) { return s.p->is_global(); })
        .def("create_form", [](const PySpace& s) { return PyForm{std::make_shared<Form>(s.p)}; })
        .def("view_of", [](const PySpace& s, const py::object& v) {
            Vec vec = PyPetscVec_Get(v.ptr());
            if (!vec) throw py::error_already_set();
            return PyForm{std::make_shared<Form>(Form::view_of(s.p, vec))};
        })
        .def("de_rham", [](const PySpace& s, py::object omega, PyForm& f, int order) {
            s.p->manifold().geometry().de_rham(form_function(std::move(omega)), *f.p, Quadrature{order});
        })
        .def("from_function", [](const PySpace& s, py::object omega, int order, const std::string& kind) {
            return PyForm{std::make_shared<Form>(
                s.p->from_function(form_function(std::move(omega)), field_kind_or_components(kind), Quadrature{order}))};
        })
        .def("from_vector_field", [](const PySpace& s, py::object u, int order, const std::string& kind) {
            const auto k = field_kind(kind);
            const FormFunction f = form_function(std::move(u));
            return PyForm{std::make_shared<Form>(k ? s.p->from_vector_field(f, *k, Quadrature{order})
                                                   : s.p->from_vector_field(f, Quadrature{order}))};
        })
        .def("with_essential", [](const PySpace& s, const py::list& c) { return PySpace{s.p->with_essential(conditions(c))}; })
        .def("num_essential", [](const PySpace& s) { return s.p->essential_conditions().size(); })
        .def("with_natural", [](const PySpace& s, const py::list& c) {
            return PySpace{s.p->with_natural(natural_conditions(c))};
        })
        .def("num_natural", [](const PySpace& s) { return s.p->natural_conditions().size(); })
        .def("boundary_indices", [](const PySpace& s, const BoundaryRegion& r) { return wrap_owned(s.p->boundary_indices(r)); });

    py::class_<PyForm>(m, "Form")
        .def("global_vec", [](const PyForm& f) { return wrap(f.p->global_vec()); })
        .def("axpy", [](PyForm& f, Scalar a, const PyForm& x) { f.p->axpy(a, *x.p); })
        .def("scale", [](PyForm& f, Scalar a) { f.p->scale(a); })
        .def("fill", [](PyForm& f, Scalar a) { f.p->fill(a); })
        .def("copy_from", [](PyForm& f, const PyForm& x) {
            if (!x.p->space().same_type_as(f.p->space())) throw TypeError("copy between forms of different types");
            VecCopy(x.p->global_vec(), f.p->global_vec());
        })
        .def("copy", [](const PyForm& f) { return PyForm{std::make_shared<Form>(f.p->copy())}; })
        .def("set_boundary_values", [](PyForm& f, const BoundaryRegion& r, py::object omega, int order,
                                       const std::string& kind) {
            f.p->set_boundary_values(r, form_function(std::move(omega)), field_kind_or_components(kind),
                                     Quadrature{order});
        })
        .def("set_boundary_values_scheme", [](PyForm& f, const BoundaryRegion& r, py::object omega, int order,
                                              const std::string& kind, const py::dict& sch) {
            f.p->set_boundary_values(r, form_function(std::move(omega)), field_kind_or_components(kind),
                                     hodge_options(sch), Quadrature{order});
        })
        .def("set_boundary_values_from", [](PyForm& f, const PyForm& g) { f.p->set_boundary_values(*g.p); })
        .def("boundary_values", [](const PyForm& f) { return PyForm{std::make_shared<Form>(f.p->boundary_values())}; })
        .def("clear_boundary_values", [](PyForm& f) { f.p->clear_boundary_values(); })
        .def("has_boundary_values", [](const PyForm& f) { return f.p->has_boundary_values(); })
        .def("boundary_lift", [](const PyForm& f) { return PyForm{std::make_shared<Form>(f.p->boundary_lift())}; })
        .def("copy_boundary_values_from", [](PyForm& f, const PyForm& g) { f.p->copy_boundary_values_from(*g.p); })
        .def("set_exterior_values", [](PyForm& f, py::object omega, int order, const std::string& kind) {
            f.p->set_exterior_values(form_function(std::move(omega)), field_kind_or_components(kind), Quadrature{order});
        })
        .def("set_exterior_values_from", [](PyForm& f, const PyForm& g) { f.p->set_exterior_values(*g.p); })
        .def("clear_exterior_values", [](PyForm& f) { f.p->clear_exterior_values(); })
        .def("has_exterior_values", [](const PyForm& f) { return f.p->has_exterior_values(); })
        .def("has_data", [](const PyForm& f) { return f.p->has_data(); })
        .def("clear_data", [](PyForm& f) { f.p->clear_data(); })
        .def("add_data", [](PyForm& f, Scalar a, const PyForm& x) { f.p->add_data(a, *x.p); })
        .def("scale_data", [](PyForm& f, Scalar a) { f.p->scale_data(a); })
        .def("data_dot", [](const PyForm& f, const PyForm& w) { return f.p->data_dot(*w.p); })
        .def("norm2", [](const PyForm& f) { return f.p->norm2(); })
        .def("norm_max", [](const PyForm& f) { return f.p->norm_max(); });

    py::class_<PyOp>(m, "LinearOperator")
        .def("apply", [](const PyOp& A, const PyForm& x, PyForm& y) { A.p->apply(*x.p, *y.p); })
        .def("apply_transpose", [](const PyOp& A, const PyForm& y, PyForm& x) { A.p->apply_transpose(*y.p, *x.p); })
        .def("pairing_adjoint", [](const PyOp& A) { return PyOp{A.p->pairing_adjoint()}; })
        .def("shell", [](const PyOp& A) { return wrap_owned(A.p->shell()); })
        .def("assemble", [](const PyOp& A, const std::string& type) { return wrap_owned(A.p->assemble(type.c_str())); },
             py::arg("type") = std::string(MATAIJKOKKOS))
        .def("assemble_transpose",
             [](const PyOp& A, const std::string& type) { return wrap_owned(A.p->assemble_transpose(type.c_str())); },
             py::arg("type") = std::string(MATAIJKOKKOS))
        .def("assemble_into", [](const PyOp& A, const py::object& M) { A.p->assemble_into(as_mat(M)); })
        .def("symbolic_products", [](const PyOp& A) { return A.p->symbolic_products(); })
        .def("is_diagonal", [](const PyOp& A) { return A.p->is_diagonal(); })
        .def("is_identity", [](const PyOp& A) { return A.p->is_identity(); })
        .def("reads_boundary_data", [](const PyOp& A) { return A.p->reads_boundary_data(); })
        .def("reads_exterior_values", [](const PyOp& A) { return A.p->reads_exterior_values(); })
        .def("writes_boundary_data", [](const PyOp& A) { return A.p->writes_boundary_data(); })
        .def("writes_exterior_values", [](const PyOp& A) { return A.p->writes_exterior_values(); })
        .def("has_data_transpose", [](const PyOp& A) { return A.p->has_data_transpose(); })
        .def("name", [](const PyOp& A) { return A.p->name(); });

    m.def("compose", [](const PyOp& A, const PyOp& B) { return PyOp{A.p * B.p}; });
    m.def("add", [](const PyOp& A, const PyOp& B) { return PyOp{A.p + B.p}; });
    m.def("subtract", [](const PyOp& A, const PyOp& B) { return PyOp{A.p - B.p}; });
    m.def("scale", [](Scalar a, const PyOp& A) { return PyOp{a * A.p}; });
    m.def("transpose", [](const PyOp& A) { return PyOp{transpose(A.p)}; });
    m.def("identity", [](const PySpace& s) { return PyOp{identity(s.p)}; });
    m.def("layout_identity", [](const PySpace& from, const PySpace& to) { return PyOp{layout_identity(from.p, to.p)}; });
    m.def("fiber_map", [](const PySpace& from, const PySpace& to, std::vector<Scalar> matrix) {
        return PyOp{fiber_map(from.p, to.p, std::move(matrix))};
    });
    m.def("inverse", [](const PyOp& A, Real rtol, const std::string& prefix) {
        return PyOp{inverse(A.p, KSPOptions{prefix, rtol, nullptr})};
    });
    m.def("ExteriorDerivative", [](const PySpace& s) { return PyOp{ExteriorDerivative::create(s.p)}; });
    m.def("CovariantExteriorDerivative",
          [](const PySpace& s) { return PyOp{CovariantExteriorDerivative::create(s.p)}; });
    m.def(
        "HodgeStar",
        [](const PySpace& s, const py::dict& sch, std::optional<PyMaterial> w) {
            return PyOp{HodgeStar::create(s.p, hodge_options(sch), w ? w->p : nullptr)};
        },
        py::arg("space"), py::arg("scheme"), py::arg("material") = py::none());
    m.def(
        "WeightedMass",
        [](const PySpace& s, const py::dict& sch, std::optional<PyMaterial> w) {
            return PyBilinear{WeightedMass::create(s.p, hodge_options(sch), w ? w->p : nullptr)};
        },
        py::arg("space"), py::arg("scheme"), py::arg("material") = py::none());
    m.def(
        "star_reduction",
        [](const PySpace& s, py::object omega, const std::string& kind, const py::dict& sch, int order) {
            return PyForm{std::make_shared<Form>(
                star_reduction(s.p, form_function(std::move(omega)), field_kind_or_components(kind), hodge_options(sch),
                               Quadrature{order}))};
        },
        py::arg("space"), py::arg("omega"), py::arg("kind"), py::arg("scheme"), py::arg("order") = 4);
    m.def(
        "natural_load",
        [](const PySpace& s, const BoundaryRegion& r, py::object omega, const std::string& kind, const py::dict& sch,
           int order) {
            return PyForm{std::make_shared<Form>(natural_load(s.p, r, form_function(std::move(omega)),
                                                              field_kind_or_components(kind), hodge_options(sch),
                                                              Quadrature{order}))};
        },
        py::arg("space"), py::arg("region"), py::arg("omega"), py::arg("kind"), py::arg("scheme"),
        py::arg("order") = 4);
    m.def("hodge_star_mass", [](const PyOp& s) {
        const auto h = std::dynamic_pointer_cast<const HodgeStar>(s.p);
        if (!h) throw py::type_error("hodge_star_mass: not a HodgeStar");
        // True when mass() maps the domain of the star (the sparse direction,
        // or the metric side of a cross-paired star).
        const OpPtr ms = h->mass();
        return py::make_tuple(PyOp{ms}, ms->domain()->cells().complex == h->domain()->cells().complex);
    });
    m.def("hodge_star_mass_approximate_inverse",
          [](const PyOp& s, const std::vector<BoundaryRegion>& essential) -> py::tuple {
              const auto h = std::dynamic_pointer_cast<const HodgeStar>(s.p);
              if (!h) throw py::type_error("hodge_star_mass_approximate_inverse: not a HodgeStar");
              const OpPtr B = h->mass_approximate_inverse(essential);
              if (!B) return py::make_tuple(py::none(), false);
              // True when it maps back to the domain of the star.
              return py::make_tuple(PyOp{B}, B->range()->cells().complex == h->domain()->cells().complex);
          });
    m.def("hodge_star_cross_pairing", [](const PyOp& s) {
        const auto h = std::dynamic_pointer_cast<const HodgeStar>(s.p);
        if (!h) throw py::type_error("hodge_star_cross_pairing: not a HodgeStar");
        return PyOp{h->cross_pairing()};
    });
    m.def("hodge_star_is_sparse", [](const PyOp& s) {
        const auto h = std::dynamic_pointer_cast<const HodgeStar>(s.p);
        if (!h) throw py::type_error("hodge_star_is_sparse: not a HodgeStar");
        return h->is_sparse();
    });
    m.def(
        "codifferential",
        [](const PySpace& s, const py::dict& sch, const std::map<int, PyMaterial>& w) {
            return PyOp{codifferential(s.p, material_set(w), hodge_options(sch))};
        },
        py::arg("space"), py::arg("scheme"), py::arg("materials") = std::map<int, PyMaterial>{});
    m.def(
        "hodge_laplacian",
        [](const PySpace& s, const py::dict& sch, const std::map<int, PyMaterial>& w) {
            return PyOp{hodge_laplacian(s.p, material_set(w), hodge_options(sch))};
        },
        py::arg("space"), py::arg("scheme"), py::arg("materials") = std::map<int, PyMaterial>{});
    m.def("expr_codifferential", [](const PyExpr& u, const py::dict& sch, const std::map<int, PyMaterial>& w) {
        return PyExpr{codifferential(u.e, material_set(w), hodge_options(sch))};
    });
    m.def("expr_hodge_laplacian", [](const PyExpr& u, const py::dict& sch, const std::map<int, PyMaterial>& w) {
        return PyExpr{hodge_laplacian(u.e, material_set(w), hodge_options(sch))};
    });
    m.def("expr_hodge_laplacian_terms", [](const PyExpr& u, const py::dict& sch, const std::map<int, PyMaterial>& w) {
        const auto t = hodge_laplacian_terms(u.e, material_set(w), hodge_options(sch));
        const auto wrap_expr = [](const Expr& e) -> py::object { return e ? py::cast(PyExpr{e}) : py::none(); };
        return py::make_tuple(wrap_expr(t.codifferential), wrap_expr(t.derivative_of_codifferential),
                              wrap_expr(t.codifferential_of_derivative));
    });
    m.def("set_natural_values", [](const PySpace& s, PyForm& x) { set_natural_values(*s.p, *x.p); });
    m.def(
        "mass",
        [](const PySpace& s, const py::dict& sch, const std::map<int, PyMaterial>& w) {
            return PyOp{mass(s.p, material_set(w), hodge_options(sch))};
        },
        py::arg("space"), py::arg("scheme"), py::arg("materials") = std::map<int, PyMaterial>{});
    py::class_<PyMaterial>(m, "Material")
        .def("components", [](const PyMaterial& w) { return w.p->components(); })
        .def("is_full_tensor", [](const PyMaterial& w) { return w.p->is_full_tensor(); })
        .def("matrix",
             [](const PyMaterial& w, const std::vector<Real>& x) {
                 const int n = w.p->geometry().topology().dimension();
                 std::vector<Real> K(static_cast<std::size_t>(n * n));
                 w.p->matrix_at(x, K);
                 return K;
             })
        .def("is_piecewise_constant", [](const PyMaterial& w) { return w.p->is_piecewise_constant(); })
        .def("is_reciprocal", [](const PyMaterial& w) { return w.p->is_reciprocal(); })
        .def("average", [](const PyMaterial& w) { return to_string(w.p->average()); })
        .def("name", [](const PyMaterial& w) { return w.p->name(); })
        .def("reciprocal", [](const PyMaterial& w) { return PyMaterial{w.p->reciprocal()}; })
        .def("evaluate", [](const PyMaterial& w, const std::vector<Real>& x) {
            std::vector<Real> v(static_cast<std::size_t>(w.p->components()));
            w.p->evaluate(x, v);
            return v;
        })
        .def("cell_values", [](const PyMaterial& w, const PyManifold& M) {
            return PyForm{std::make_shared<Form>(w.p->cell_values(*M.p))};
        });
    m.def("material_constant", [](const PyGeometry& g, Real c) { return PyMaterial{Material::constant(g.p, c)}; });
    m.def("material_from_function", [](const PyGeometry& g, py::object f, int comps, const std::string& avg,
                                       const std::string& reading, int order, const std::string& series) {
        return PyMaterial{Material::from_function(g.p, coefficient_function(std::move(f)), comps,
                                                  material_options(avg, reading, order, series))};
    });
    m.def("material_from_cells", [](const PyGeometry& g, py::object f, int comps, const std::string& avg,
                                    const std::string& reading, int order, const std::string& series) {
        return PyMaterial{Material::from_cells(g.p, coefficient_function(std::move(f)), comps,
                                               material_options(avg, reading, order, series))};
    });
    m.def("material_from_form", [](const PyGeometry& g, const PyForm& f, const std::string& avg,
                                   const std::string& reading, int order, const std::string& series) {
        return PyMaterial{Material::from_form(g.p, *f.p, material_options(avg, reading, order, series))};
    });
    m.def("material_from_checkpoint", [](const PyGeometry& g, PyCheckpoint& file, const std::string& name,
                                         const std::string& avg, const std::string& reading, int order, const std::string& series) {
        return PyMaterial{Material::from_checkpoint(g.p, *file.p, name, material_options(avg, reading, order, series))};
    });
    m.def("global_space", [](const PyManifold& M, int k) { return PySpace{GlobalSpace::create(M.p, k)}; });
    m.def("global_space_form", [](const PySpace& s, const std::vector<Scalar>& v) {
        const auto* G = dynamic_cast<const GlobalSpace*>(s.p.get());
        if (!G) throw TypeError("global_space_form: not a GlobalSpace");
        return new_form(G->form(v));
    });
    m.def("global_space_values", [](const PySpace& s, const PyForm& f) {
        const auto* G = dynamic_cast<const GlobalSpace*>(s.p.get());
        if (!G) throw TypeError("global_space_values: not a GlobalSpace");
        return G->values(*f.p);
    });
    m.def("material_hodge_star", [](const PySpace& V, const PySpace& C, const std::string& avg, const std::string& reading,
                                    int order, const std::string& series, const py::dict& sch, bool reciprocal,
                                    bool as_mass) {
        const auto o = material_options(avg, reading, order, series);
        return PyMaterialStar{as_mass ? material_mass(V.p, C.p, o, hodge_options(sch), reciprocal)
                                      : MaterialHodgeStar::create(V.p, C.p, o, hodge_options(sch), reciprocal)};
    });
    py::class_<PyMaterialStar>(m, "MaterialHodgeStar")
        .def("apply", [](const PyMaterialStar& S, const PyForm& c, const PyForm& x, PyForm& y) {
            S.p->apply({c.p.get(), x.p.get()}, *y.p);
        })
        .def("weights", [](const PyMaterialStar& S, const PyForm& c) { return new_form(S.p->weights(*c.p)); })
        .def("derivative", [](const PyMaterialStar& S, int s, const PyForm& c, const PyForm& x) {
            return keep(S.p->derivative(s, {c.p.get(), x.p.get()}), {c.p, x.p});
        })
        .def("is_linear_in", [](const PyMaterialStar& S, int s) { return S.p->is_linear_in(s); })
        .def("apply_second_derivative", [](const PyMaterialStar& S, int s, int t, const PyForm& c, const PyForm& x,
                                           const PyForm& v, const PyForm& u, PyForm& y) {
            S.p->apply_second_derivative(s, t, {c.p.get(), x.p.get()}, *v.p, *u.p, *y.p);
        })
        .def("apply_second_derivative_transpose", [](const PyMaterialStar& S, int s, int t, const PyForm& c,
                                                     const PyForm& x, const PyForm& v, const PyForm& w, PyForm& z) {
            S.p->apply_second_derivative_transpose(s, t, {c.p.get(), x.p.get()}, *v.p, *w.p, *z.p);
        })
        .def("node", [](const PyMaterialStar& S, const PyExpr& c, const PyExpr& x) {
            return PyExpr{(*S.p)({c.e, x.e})};
        })
        .def("name", [](const PyMaterialStar& S) { return S.p->name(); });
    // StencilOperator: the definition is a Python callable of a Stencil, run when the operator is created and
    // each time a graph that holds it is lowered (under the GIL).
    py::class_<StencilValue>(m, "StencilValue")
        .def("__add__", [](const StencilValue& a, const StencilValue& b) { return a + b; })
        .def("__add__", [](const StencilValue& a, Scalar c) { return a + c; })
        .def("__radd__", [](const StencilValue& a, Scalar c) { return c + a; })
        .def("__sub__", [](const StencilValue& a, const StencilValue& b) { return a - b; })
        .def("__sub__", [](const StencilValue& a, Scalar c) { return a - c; })
        .def("__rsub__", [](const StencilValue& a, Scalar c) { return c - a; })
        .def("__mul__", [](const StencilValue& a, const StencilValue& b) { return a * b; })
        .def("__mul__", [](const StencilValue& a, Scalar c) { return a * c; })
        .def("__rmul__", [](const StencilValue& a, Scalar c) { return c * a; })
        .def("__truediv__", [](const StencilValue& a, const StencilValue& b) { return a / b; })
        .def("__truediv__", [](const StencilValue& a, Scalar c) { return a / c; })
        .def("__rtruediv__", [](const StencilValue& a, Scalar c) { return c / a; })
        .def("__neg__", [](const StencilValue& a) { return -a; })
        .def("__pow__", [](const StencilValue& a, const StencilValue& b) { return stencil_math::pow(a, b); })
        .def("__pow__", [](const StencilValue& a, Scalar c) { return stencil_math::pow(a, c); })
        .def("__abs__", [](const StencilValue& a) { return stencil_math::abs(a); });
    m.def("stencil_function", [](const std::string& f, const StencilValue& a) {
        static const std::map<std::string, PointwiseFunction> fs = {
            {"exp", PointwiseFunction::Exp},   {"log", PointwiseFunction::Log},   {"sqrt", PointwiseFunction::Sqrt},
            {"sin", PointwiseFunction::Sin},   {"cos", PointwiseFunction::Cos},   {"tan", PointwiseFunction::Tan},
            {"tanh", PointwiseFunction::Tanh}, {"abs", PointwiseFunction::Abs},   {"sign", PointwiseFunction::Sign},
            {"step", PointwiseFunction::Step}, {"atan", PointwiseFunction::Atan}, {"sinh", PointwiseFunction::Sinh},
            {"cosh", PointwiseFunction::Cosh}};
        const auto it = fs.find(f);
        if (it == fs.end()) throw py::value_error("unknown stencil function " + f);
        return stencil_math::function_of(it->second, a);
    });
    m.def("stencil_min", [](const StencilValue& a, const StencilValue& b) { return stencil_math::min(a, b); });
    m.def("stencil_max", [](const StencilValue& a, const StencilValue& b) { return stencil_math::max(a, b); });
    m.def("stencil_select", [](const StencilValue& c, const StencilValue& a, const StencilValue& b) {
        return stencil_math::select(c, a, b);
    });
    m.def("stencil_where_defined",
          [](const StencilValue& c, const StencilValue& a) { return stencil_math::where_defined(c, a); });
    py::class_<Stencil>(m, "Stencil")
        .def("dimension", &Stencil::dimension)
        .def("num_inputs", &Stencil::num_inputs)
        .def("num_coefficients", &Stencil::num_coefficients)
        .def("strata", &Stencil::strata)
        .def("range_strata", &Stencil::range_strata)
        .def("coefficient_strata", &Stencil::coefficient_strata)
        .def("components", &Stencil::components)
        .def("range_components", &Stencil::range_components)
        .def("read",
             [](Stencil& s, int i, unsigned stratum, std::array<int, 3> offset, int component, bool natural) {
                 return s.read(i, stratum, offset, component, natural ? Beyond::NaturalData : Beyond::Zero);
             })
        .def("coefficient",
             [](Stencil& s, int k, unsigned stratum, std::array<int, 3> offset, int component, bool natural) {
                 return s.coefficient(k, stratum, offset, component, natural ? Beyond::NaturalData : Beyond::Zero);
             })
        .def("exterior", &Stencil::exterior)
        .def("coefficient_exterior", &Stencil::coefficient_exterior)
        .def("has_exterior", &Stencil::has_exterior)
        .def("constant", &Stencil::constant)
        .def("table", &Stencil::table)
        .def("combine", &Stencil::combine)
        .def("grid_sum", &Stencil::grid_sum)
        .def("grid_max", &Stencil::grid_max)
        .def("grid_min", &Stencil::grid_min)
        .def("write_data", [](Stencil& s, int axis, bool high, unsigned stratum, const StencilValue& v, int component) {
            s.write_data(axis, high ? Side::High : Side::Low, stratum, v, component);
        })
        .def("assign", &Stencil::assign);
    m.def("stencil_operator", [](const std::vector<PySpace>& inputs, const PySpace& range, py::function definition,
                                 const std::string& name, const std::vector<PyForm>& coefficients,
                                 const std::string& evaluation) {
        std::vector<SpacePtr> in;
        for (const auto& s : inputs) in.push_back(s.p);
        std::vector<std::shared_ptr<const Form>> cs;
        std::vector<std::shared_ptr<Form>> keep_cs;
        for (const auto& c : coefficients) {
            cs.push_back(c.p);
            keep_cs.push_back(c.p);
        }
        // The callable is released under the GIL, wherever the operator dies.
        std::shared_ptr<py::function> f(new py::function(std::move(definition)), [](py::function* g) {
            py::gil_scoped_acquire gil;
            delete g;
        });
        auto def = [f](Stencil& s) {
            py::gil_scoped_acquire gil;
            (*f)(py::cast(&s, py::return_value_policy::reference));
        };
        return PyStencilOp{StencilOperator::create(std::move(in), range.p, def, name, std::move(cs),
                                                   composed_options(evaluation)),
                           std::move(keep_cs)};
    });
    py::class_<PyStencilOp>(m, "StencilOperator")
        .def("apply", [](const PyStencilOp& S, const std::vector<PyForm>& x, PyForm& y) {
            std::vector<const Form*> xs;
            for (const auto& f : x) xs.push_back(f.p.get());
            S.p->apply(xs, *y.p);
        })
        .def("derivative", [](const PyStencilOp& S, int s, const std::vector<PyForm>& x) {
            std::vector<const Form*> xs;
            std::vector<std::shared_ptr<Form>> hold;
            for (const auto& f : x) {
                xs.push_back(f.p.get());
                hold.push_back(f.p);
            }
            return keep(S.p->derivative(s, xs), hold);
        })
        .def("apply_second_derivative", [](const PyStencilOp& S, int s, int t, const std::vector<PyForm>& x,
                                           const PyForm& v, const PyForm& u, PyForm& y) {
            std::vector<const Form*> xs;
            for (const auto& f : x) xs.push_back(f.p.get());
            S.p->apply_second_derivative(s, t, xs, *v.p, *u.p, *y.p);
        })
        .def("apply_second_derivative_transpose", [](const PyStencilOp& S, int s, int t, const std::vector<PyForm>& x,
                                                     const PyForm& v, const PyForm& w, PyForm& z) {
            std::vector<const Form*> xs;
            for (const auto& f : x) xs.push_back(f.p.get());
            S.p->apply_second_derivative_transpose(s, t, xs, *v.p, *w.p, *z.p);
        })
        .def("is_linear_in", [](const PyStencilOp& S, int s) { return S.p->is_linear_in(s); })
        .def("is_linear", [](const PyStencilOp& S) { return S.p->is_linear(); })
        .def("is_affine", [](const PyStencilOp& S) { return S.p->is_affine(); })
        .def("depends_on", [](const PyStencilOp& S, int s) { return S.p->depends_on(s); })
        .def("has_exact_derivative", [](const PyStencilOp& S, int s) { return S.p->has_exact_derivative(s); })
        .def("has_dense_derivative", [](const PyStencilOp& S, int s) { return S.p->has_dense_derivative(s); })
        .def("reads_data", [](const PyStencilOp& S, int s) { return S.p->reads_data(s); })
        .def("writes_data", [](const PyStencilOp& S) { return S.p->writes_data(); })
        .def("evaluation", [](const PyStencilOp& S) {
            return std::string(S.p->evaluation() == Evaluation::Compiled ? "compiled" : "pernode");
        })
        .def("node", [](const PyStencilOp& S, const std::vector<PyExpr>& x) {
            std::vector<Expr> es;
            for (const auto& e : x) es.push_back(e.e);
            return PyExpr{(*S.p)(es)};
        })
        .def("name", [](const PyStencilOp& S) { return S.p->name(); });
    m.def("face_value", [](const PySpace& density, const std::string& reconstruction, int weno_order, double weno_epsilon,
                           const std::string& weno_weights, double teno_epsilon, double teno_cutoff, bool smooth_cutoff,
                           double teno_steepness, const std::string& slope_limiter, bool inflow) {
        FaceValueOptions o;
        if (reconstruction == "centered") o.reconstruction = FaceReconstruction::Centered;
        else if (reconstruction == "upwind") o.reconstruction = FaceReconstruction::Upwind;
        else if (reconstruction == "weno") o.reconstruction = FaceReconstruction::Weno;
        else if (reconstruction == "teno") o.reconstruction = FaceReconstruction::Teno;
        else if (reconstruction == "limited") o.reconstruction = FaceReconstruction::Limited;
        else throw py::value_error("unknown face reconstruction " + reconstruction);
        o.weno_order = weno_order;
        o.weno_epsilon = weno_epsilon;
        o.weno_weights = edge_weno_weights(weno_weights);
        o.teno_epsilon = teno_epsilon;
        o.teno_cutoff = teno_cutoff;
        o.teno_cutoff_kind = smooth_cutoff ? TenoCutoff::Smooth : TenoCutoff::Sharp;
        o.teno_steepness = teno_steepness;
        if (slope_limiter == "mc") o.slope_limiter = SlopeLimiter::MonotonizedCentral;
        else if (slope_limiter == "koren") o.slope_limiter = SlopeLimiter::Koren;
        else if (slope_limiter == "superbee") o.slope_limiter = SlopeLimiter::Superbee;
        else throw py::value_error("unknown slope limiter " + slope_limiter);
        o.inflow = inflow;
        return PyStencilOp{FaceValue::create(density.p, o), {}};
    });
    m.def("neighbour_extremum", [](const PySpace& density, bool maximum, bool inflow) {
        return PyStencilOp{NeighbourExtremum::create(density.p, maximum ? Extremum::Maximum : Extremum::Minimum, inflow), {}};
    });
    py::class_<PyFluxLimiter>(m, "FluxLimiter")
        .def(py::init([](const PySpace& density) { return PyFluxLimiter{FluxLimiter::create(density.p)}; }))
        .def("fluxes", [](const PyFluxLimiter& L) { return PySpace{L.p->fluxes()}; })
        .def("factors", [](const PyFluxLimiter& L, const PyForm& state, const std::optional<PyForm>& lower,
                           const std::optional<PyForm>& upper, const PyForm& A, PyForm& theta) {
            L.p->factors(*state.p, lower ? lower->p.get() : nullptr, upper ? upper->p.get() : nullptr, *A.p, *theta.p);
        })
        .def("factors_node", [](const PyFluxLimiter& L, const PyExpr& state, const std::optional<PyExpr>& lower,
                                const std::optional<PyExpr>& upper, const PyExpr& A, const std::optional<PyExpr>& largest) {
            return PyExpr{L.p->factors(state.e, lower ? lower->e : Expr(), upper ? upper->e : Expr(), A.e,
                                       largest ? largest->e : Expr())};
        })
        .def("limit_nodes", [](const PyFluxLimiter& L, const PyExpr& state, const std::optional<PyExpr>& lower,
                               const std::optional<PyExpr>& upper, const PyExpr& A, const std::optional<PyExpr>& losses,
                               const std::optional<PyExpr>& gains, const std::optional<PyExpr>& largest) {
            const auto of = [](const std::optional<PyExpr>& e) { return e ? e->e : Expr(); };
            const LimitedExchange r = L.p->limit(state.e, of(lower), of(upper), A.e, {of(losses), of(gains)}, of(largest));
            std::vector<std::optional<PyExpr>> out;
            for (const Expr& e : {r.flux, r.losses, r.gains, r.theta, r.loss_factors, r.gain_factors})
                out.push_back(e ? std::optional<PyExpr>(PyExpr{e}) : std::nullopt);
            return out;
        })
        .def("outflow", [](const PyFluxLimiter& L, const PyForm& F, PyForm& out) { L.p->outflow(*F.p, *out.p); });
    py::class_<PyDonorCellFlux>(m, "DonorCellFlux")
        .def(py::init([](const PySpace& density, int substeps) { return PyDonorCellFlux{DonorCellFlux::create(density.p, substeps)}; }))
        .def("node", [](const PyDonorCellFlux& D, const PyExpr& alpha, const PyScalarExpr& dt, const PyExpr& flux,
                        const std::optional<PyExpr>& carrier) {
            return PyExpr{(*D.p)(alpha.e, dt.s, {flux.e, carrier ? carrier->e : Expr()})};
        })
        .def("face_value_node", [](const PyDonorCellFlux& D, const PyExpr& alpha, const PyScalarExpr& dt, const PyExpr& flux,
                                   const std::optional<PyExpr>& carrier) {
            return PyExpr{D.p->face_value(alpha.e, dt.s, {flux.e, carrier ? carrier->e : Expr()})};
        })
        .def("substeps_needed", [](const PyDonorCellFlux& D, const PyForm& flux, double dt, const std::optional<PyForm>& carrier) {
            return D.p->substeps_needed(*flux.p, dt, carrier ? carrier->p.get() : nullptr);
        });
    py::class_<PyLimitedFlux>(m, "LimitedFlux")
        .def(py::init([](const PySpace& density, const std::string& bounds, const std::string& near, double relaxation,
                         double lower, double upper, bool low_order_range, int passes, bool prelimit,
                         const std::string& evaluation) {
            LimitedFluxOptions o;
            o.passes = passes;
            o.prelimit = prelimit;
            o.bounds = ratio_bounds(bounds);
            o.neighbourhood = ratio_neighbourhood(near);
            o.relaxation = relaxation;
            o.lower = lower;
            o.upper = upper;
            o.low_order_range = low_order_range;
            return PyLimitedFlux{LimitedFlux::create(density.p, o, composed_options(evaluation))};
        }))
        .def("node", [](const PyLimitedFlux& L, const PyExpr& alpha, const PyExpr& low, const PyExpr& high,
                        const PyScalarExpr& dt, const std::optional<PyExpr>& flux, const std::optional<PyExpr>& carrier) {
            return PyExpr{(*L.p)(alpha.e, low.e, high.e, dt.s, {flux ? flux->e : Expr(), carrier ? carrier->e : Expr()})};
        })
        .def("blend_node", [](const PyLimitedFlux& L, const PyExpr& alpha, const PyExpr& low, const PyExpr& high,
                              const PyScalarExpr& dt, const std::optional<PyExpr>& flux, const std::optional<PyExpr>& carrier) {
            return PyExpr{L.p->blend(alpha.e, low.e, high.e, dt.s, {flux ? flux->e : Expr(), carrier ? carrier->e : Expr()})};
        })
        .def("node_reference", [](const PyLimitedFlux& L, const PyExpr& alpha, const PyExpr& low, const PyExpr& high,
                                  const PyScalarExpr& dt, const std::optional<PyExpr>& flux,
                                  const std::optional<PyExpr>& carrier, const PyExpr& reference,
                                  const PyExpr& reference_flux) {
            return PyExpr{(*L.p)(alpha.e, low.e, high.e, dt.s, flux_carrier(flux, carrier),
                                 FluxReference{reference.e, reference_flux.e})};
        })
        .def("blend_node_reference", [](const PyLimitedFlux& L, const PyExpr& alpha, const PyExpr& low,
                                        const PyExpr& high, const PyScalarExpr& dt, const std::optional<PyExpr>& flux,
                                        const std::optional<PyExpr>& carrier, const PyExpr& reference,
                                        const PyExpr& reference_flux) {
            return PyExpr{L.p->blend(alpha.e, low.e, high.e, dt.s, flux_carrier(flux, carrier),
                                     FluxReference{reference.e, reference_flux.e})};
        })
        .def("node_walls_reference", [](const PyLimitedFlux& L, const PyExpr& alpha, const PyExpr& low, const PyExpr& high,
                                        const PyScalarExpr& dt, const std::optional<PyExpr>& flux,
                                        const std::optional<PyExpr>& carrier, const WallFluxes& walls, const PyExpr& reference,
                                        const PyExpr& reference_flux, const WallFluxes& reference_walls) {
            return fluxes_tuple((*L.p)(alpha.e, low.e, high.e, dt.s, flux_carrier(flux, carrier), walls,
                                       FluxReference{reference.e, reference_flux.e, reference_walls}));
        })
        .def("blend_node_walls_reference",
             [](const PyLimitedFlux& L, const PyExpr& alpha, const PyExpr& low, const PyExpr& high, const PyScalarExpr& dt,
                const std::optional<PyExpr>& flux, const std::optional<PyExpr>& carrier, const WallFluxes& walls,
                const PyExpr& reference, const PyExpr& reference_flux, const WallFluxes& reference_walls) {
            return fluxes_tuple(L.p->blend(alpha.e, low.e, high.e, dt.s, flux_carrier(flux, carrier), walls,
                                           FluxReference{reference.e, reference_flux.e, reference_walls}));
        })
        .def("apply", [](const PyLimitedFlux& L, const PyForm& alpha, const PyForm& low, const PyForm& high, double dt,
                         const std::optional<PyForm>& flux, const std::optional<PyForm>& carrier, PyForm& out) {
            if (flux) L.p->apply(*alpha.p, *low.p, *high.p, dt, *flux->p, carrier ? carrier->p.get() : nullptr, *out.p);
            else L.p->apply(*alpha.p, *low.p, *high.p, dt, *out.p);
        })
        .def("blend", [](const PyLimitedFlux& L, const PyForm& alpha, const PyForm& low, const PyForm& high, double dt,
                         const std::optional<PyForm>& flux, const std::optional<PyForm>& carrier, PyForm& theta) {
            if (flux) L.p->blend(*alpha.p, *low.p, *high.p, dt, *flux->p, carrier ? carrier->p.get() : nullptr, *theta.p);
            else L.p->blend(*alpha.p, *low.p, *high.p, dt, *theta.p);
        })
        .def("node_walls", [](const PyLimitedFlux& L, const PyExpr& alpha, const PyExpr& low, const PyExpr& high,
                              const PyScalarExpr& dt, const std::optional<PyExpr>& flux, const std::optional<PyExpr>& carrier,
                              const WallFluxes& walls) {
            return fluxes_tuple((*L.p)(alpha.e, low.e, high.e, dt.s, flux_carrier(flux, carrier), walls));
        })
        .def("blend_node_walls", [](const PyLimitedFlux& L, const PyExpr& alpha, const PyExpr& low, const PyExpr& high,
                                    const PyScalarExpr& dt, const std::optional<PyExpr>& flux,
                                    const std::optional<PyExpr>& carrier, const WallFluxes& walls) {
            return fluxes_tuple(L.p->blend(alpha.e, low.e, high.e, dt.s, flux_carrier(flux, carrier), walls));
        });
    py::class_<PyLimitedRate>(m, "LimitedRate")
        .def(py::init([](const PySpace& functions, const std::string& bounds, const std::string& near, double relaxation,
                         double lower, double upper, const std::string& evaluation) {
            LimitedRateOptions o;
            o.bounds = ratio_bounds(bounds);
            o.neighbourhood = ratio_neighbourhood(near);
            o.relaxation = relaxation;
            o.lower = lower;
            o.upper = upper;
            return PyLimitedRate{LimitedRate::create(functions.p, o, composed_options(evaluation))};
        }))
        .def("factors", [](const PyLimitedRate& L, const PyExpr& f, const PyExpr& rate, const PyScalarExpr& dt,
                           const std::optional<PyExpr>& least, const std::optional<PyExpr>& most) {
            return PyExpr{L.p->factors(f.e, rate.e, dt.s, least ? least->e : Expr(), most ? most->e : Expr())};
        })
        .def("node", [](const PyLimitedRate& L, const PyExpr& f, const PyExpr& rate, const PyScalarExpr& dt,
                        const std::optional<PyExpr>& least, const std::optional<PyExpr>& most,
                        const std::optional<PyExpr>& reference, const std::optional<PyExpr>& reference_rate) {
            const auto of = [](const std::optional<PyExpr>& e) { return e ? e->e : Expr(); };
            return PyExpr{(*L.p)(f.e, rate.e, dt.s, RateSurroundings{of(least), of(most), of(reference), of(reference_rate)})};
        })
        .def("apply", [](const PyLimitedRate& L, const PyForm& f, const PyForm& rate, double dt, PyForm& out) {
            L.p->apply(*f.p, *rate.p, dt, *out.p);
        });
    py::class_<PyRatioLimitedFlux>(m, "RatioLimitedFlux")
        .def(py::init([](const PySpace& density, const std::string& bounds, const std::string& near, double band,
                         double relaxation, double lower, double upper) {
            RatioLimitedFluxOptions o;
            o.bounds = ratio_bounds(bounds);
            o.neighbourhood = ratio_neighbourhood(near);
            o.band = band;
            o.relaxation = relaxation;
            o.lower = lower;
            o.upper = upper;
            return PyRatioLimitedFlux{RatioLimitedFlux::create(density.p, o)};
        }))
        .def("node", [](const PyRatioLimitedFlux& L, const PyExpr& alpha, const PyExpr& high,
                        const std::optional<PyExpr>& flux, const std::optional<PyExpr>& carrier) {
            return PyExpr{(*L.p)(alpha.e, high.e, flux_carrier(flux, carrier))};
        })
        .def("node_walls", [](const PyRatioLimitedFlux& L, const PyExpr& alpha, const PyExpr& high,
                              const std::optional<PyExpr>& flux, const std::optional<PyExpr>& carrier, const WallFluxes& walls) {
            return fluxes_tuple((*L.p)(alpha.e, high.e, flux_carrier(flux, carrier), walls));
        });
    py::class_<WallFluxes>(m, "WallFluxes")
        .def("axes", [](const WallFluxes& w) { return w.axes; })
        .def("high", [](const WallFluxes& w) { return expressions(w.high); })
        .def("carrier", [](const WallFluxes& w) { return expressions(w.carrier); });
    py::class_<PyWallFlux>(m, "WallFlux")
        .def(py::init([](const PySpace& density, int outflow_points) {
            return PyWallFlux{WallFlux::create(density.p, outflow_points)};
        }))
        .def("axes", [](const PyWallFlux& W) { return W.p->axes(); })
        .def("node", [](const PyWallFlux& W, const PyExpr& X, const PyExpr& alpha, const PyExpr& t) {
            return expressions((*W.p)(X.e, alpha.e, t.e));
        })
        .def("volume", [](const PyWallFlux& W, const PyExpr& X, const PyExpr& alpha) {
            return expressions(W.p->volume(X.e, alpha.e));
        })
        .def("fluxes", [](const PyWallFlux& W, const PyExpr& X, const PyExpr& alpha, const PyExpr& t,
                          const std::optional<PyExpr>& carrier, const std::optional<PyExpr>& flux) {
            return carrier ? W.p->fluxes(X.e, alpha.e, t.e, carrier->e, flux->e) : W.p->fluxes(X.e, alpha.e, t.e);
        })
        .def("reference", [](const PyWallFlux& W, const PyExpr& X, const PyExpr& alpha, const PyExpr& reference,
                             const PyExpr& reference_flux, const WallFluxes& walls) {
            return W.p->reference(X.e, alpha.e, FluxReference{reference.e, reference_flux.e}, walls).walls;
        });
    m.def("apply_essential", [](const PySpace& s, const py::object& A, PyForm& x, PyForm& b) {
        apply_essential(*s.p, as_mat(A), *x.p, *b.p);
    });
    m.def("boundary_projection", [](const PySpace& s, const std::vector<BoundaryRegion>& regions) {
        return PyOp{boundary_projection(s.p, regions)};
    });

    py::class_<PyBilinear>(m, "BilinearOperator")
        .def("apply", [](const PyBilinear& B, const PyForm& a, const PyForm& b, PyForm& c) { B.p->apply(*a.p, *b.p, *c.p); })
        .def("fix_left", [](const PyBilinear& B, const PyForm& a) {
            return keep(B.p->fix_left(*a.p), {a.p, B.carrier, B.reference, B.reference_carrier, B.face_values});
        })
        .def("fix_right", [](const PyBilinear& B, const PyForm& b) {
            return keep(B.p->fix_right(*b.p), {b.p, B.carrier, B.reference, B.reference_carrier, B.face_values});
        })
        .def("linearization", [](const PyBilinear& B, const PyForm& X, const PyForm& a) {
            return keep(as_interior(B).linearization(*X.p, *a.p),
                        {X.p, a.p, B.carrier, B.reference, B.reference_carrier, B.face_values});
        })
        .def("derivative_in_form", [](const PyBilinear& B, const PyForm& X, const PyForm& a) {
            return keep(as_interior(B).derivative_in_form(*X.p, *a.p), {X.p, a.p, B.carrier, B.reference});
        })
        .def("frozen_extrusion", [](const PyBilinear& B, const std::string& part, const PyExpr& s, const PyExpr& omega,
                                    const PyExpr& a, const PyExpr& b, const PyExpr* carrier) {
            static const std::map<std::string, FrozenExtrusionPart> parts = {
                {"value", FrozenExtrusionPart::Value},
                {"transpose_in_velocity", FrozenExtrusionPart::TransposeInVelocity},
                {"transpose_in_form", FrozenExtrusionPart::TransposeInForm}};
            const auto it = parts.find(part);
            if (it == parts.end()) throw TypeError("frozen_extrusion: unknown part '" + part + "'");
            const NaryPtr E = as_interior(B).frozen_extrusion(it->second);
            if ((E->num_inputs() == 5) != (carrier != nullptr))
                throw TypeError(E->num_inputs() == 5 ? "frozen_extrusion: a mixing ratio needs the carrier"
                                                     : "frozen_extrusion: a carrier needs a mixing ratio");
            if (carrier) return PyExpr{(*E)({s.e, omega.e, a.e, b.e, carrier->e})};
            return PyExpr{(*E)({s.e, omega.e, a.e, b.e})};
        })
        .def("with_carrier", [](const PyBilinear& B, const PyExpr& X, const PyExpr& alpha, const PyExpr& carrier) {
            return PyExpr{as_interior(B).with_carrier(X.e, alpha.e, carrier.e)};
        })
        .def("linearization_lift", [](const PyBilinear& B, const PyForm& X, const PyForm& a) {
            return new_form(as_interior(B).linearization_lift(*X.p, *a.p));
        })
        .def("adjoint", [](const PyBilinear& B) { return PyBilinear{as_interior(B).adjoint()}; })
        .def("transpose_left", [](const PyBilinear& B) {
            return PyBilinear{transpose_left(B.p), B.carrier, B.reference, B.reference_carrier, B.face_values};
        })
        .def("transpose_right", [](const PyBilinear& B) {
            return PyBilinear{transpose_right(B.p), B.carrier, B.reference, B.reference_carrier, B.face_values};
        })
        .def("is_linear_in_left", [](const PyBilinear& B) { return B.p->is_linear_in_left(); })
        .def("is_linear_in_right", [](const PyBilinear& B) { return B.p->is_linear_in_right(); })
        .def("differentiability", [](const PyBilinear& B, int argument, int order) {
            return quality_name(B.p->differentiability(argument, order));
        })
        .def("has_exact_jacobian_left", [](const PyBilinear& B) { return B.p->has_exact_jacobian_left(); })
        .def("has_exact_jacobian_right", [](const PyBilinear& B) { return B.p->has_exact_jacobian_right(); })
        .def("has_dense_jacobian_left", [](const PyBilinear& B) { return B.p->has_dense_jacobian_left(); })
        .def("has_dense_jacobian_right", [](const PyBilinear& B) { return B.p->has_dense_jacobian_right(); })
        .def("has_second_derivative", [](const PyBilinear& B, int s, int t) { return B.p->has_second_derivative(s, t); })
        .def("apply_second_derivative",
             [](const PyBilinear& B, int s, int t, const PyForm& a, const PyForm& b, const PyForm& v, const PyForm& u,
                PyForm& y) { B.p->apply_second_derivative(s, t, *a.p, *b.p, *v.p, *u.p, *y.p); })
        .def("apply_second_derivative_transpose",
             [](const PyBilinear& B, int s, int t, const PyForm& a, const PyForm& b, const PyForm& v, const PyForm& w,
                PyForm& z) { B.p->apply_second_derivative_transpose(s, t, *a.p, *b.p, *v.p, *w.p, *z.p); })
        .def("has_piecewise_jacobian_left", [](const PyBilinear& B) { return B.p->has_piecewise_jacobian_left(); })
        .def("has_piecewise_jacobian_right", [](const PyBilinear& B) { return B.p->has_piecewise_jacobian_right(); })
        .def("piecewise_jacobian_left", [](const PyBilinear& B, const PyForm& a, const PyForm& b) {
            return keep(B.p->piecewise_jacobian_left(*a.p, *b.p),
                        {a.p, b.p, B.carrier, B.reference, B.reference_carrier, B.face_values});
        })
        .def("piecewise_jacobian_right", [](const PyBilinear& B, const PyForm& a, const PyForm& b) {
            return keep(B.p->piecewise_jacobian_right(*a.p, *b.p),
                        {a.p, b.p, B.carrier, B.reference, B.reference_carrier, B.face_values});
        })
        .def("name", [](const PyBilinear& B) { return B.p->name(); });

    m.def(
        "InteriorProduct",
        [](const PySpace& X, const PySpace& V, const std::string& recon, Real eps, int vorder, const std::string& sw, Real width, const std::string& bound, Real kappa, const std::string& ratio, Real band, Real relax,
           const std::string& stencil, bool geometric, const PyForm* carrier, Real lower, Real upper, const PyForm* reference,
           const PyForm* reference_carrier, const PyForm* face_values, int face_order, bool single_pass, bool volume) {
            const auto scheme = interior_scheme(recon, eps, vorder, sw, width, bound, kappa, ratio, band, relax, stencil, geometric);
            const auto ptr = [](const PyForm* f) { return f ? f->p : std::shared_ptr<Form>(); };
            ReferenceState rs;
            rs.form = reference ? reference->p.get() : nullptr;
            rs.carrier = reference_carrier ? reference_carrier->p.get() : nullptr;
            rs.face_values = face_values ? face_values->p.get() : nullptr;
            rs.face = face_values ? ReferenceFace::Supplied : ReferenceFace::Centered;
            rs.face_order = face_order;
            rs.single_pass = single_pass;
            if (!reference && (reference_carrier || face_values || face_order != 2))
                throw TypeError("InteriorProduct: reference_carrier, reference_face_values and reference_face_order need a reference");
            const MixingRatio mr{carrier ? carrier->p.get() : nullptr, lower, upper, volume};
            return PyBilinear{InteriorProduct::create(X.p, V.p, scheme, mr, rs), ptr(carrier), ptr(reference),
                              ptr(reference_carrier), ptr(face_values)};
        },
        py::arg("X"), py::arg("V"), py::arg("recon"), py::arg("eps"), py::arg("vorder"), py::arg("sw"),
        py::arg("width"), py::arg("bound"), py::arg("kappa"), py::arg("ratio"), py::arg("band"), py::arg("relax"),
        py::arg("stencil"), py::arg("geometric"), py::arg("carrier") = nullptr, py::arg("lower") = -std::numeric_limits<Real>::infinity(),
        py::arg("upper") = std::numeric_limits<Real>::infinity(), py::arg("reference") = nullptr,
        py::arg("reference_carrier") = nullptr, py::arg("face_values") = nullptr, py::arg("face_order") = 2,
        py::arg("single_pass") = true, py::arg("volume") = false);
    m.def("interior_representation", [](const PyBilinear& B) {
        return as_interior(B).representation() == VectorRepresentation::Flux ? "flux" : "vector";
    });
    // scheme: "cup", "adjoint-cup" or "whitney-cup"; boundary: "trace" or "none".
    m.def("Wedge", [](const PySpace& a, const PySpace& b, const std::string& scheme, bool symmetrized,
                      const std::string& boundary, const std::string& fiber) {
        const auto v = symmetrized ? CupProduct::Variant::Symmetrized : CupProduct::Variant::Plain;
        BoundaryValues bv;
        if (boundary == "trace")
            bv = BoundaryValues::Trace;
        else if (boundary == "none")
            bv = BoundaryValues::None;
        else
            throw TypeError("unknown boundary values policy '" + boundary + "'");
        std::shared_ptr<const WedgeScheme> s;
        if (scheme == "cup")
            s = CupProduct::create(v, bv);
        else if (scheme == "adjoint-cup")
            s = AdjointCup::create(v, bv);
        else if (scheme == "whitney-cup")
            s = WhitneyCup::create(bv);
        else
            throw TypeError("unknown wedge scheme '" + scheme + "'");
        return PyBilinear{Wedge::create(a.p, b.p, s, fiber_product(fiber))};
    });
    // TRiSK operators (2D); weights and Phi schemes "combinatorial" or "metric".
    auto trisk_weights = [](const std::string& w) {
        if (w == "combinatorial") return TriskWeights::Combinatorial;
        if (w == "metric") return TriskWeights::Metric;
        throw TypeError("unknown TRiSK weights '" + w + "'");
    };
    // Phi schemes: "combinatorial", "metric", "blended", "hollingsworth" or
    // "custom" with its blend and the terms as (weight, operator or None).
    auto phi_scheme = [](const std::string& p, Real blend = 0.75, const py::object& terms = py::none(),
                         Real cross_weight = 0.25) {
        PhiOptions o;
        if (p == "combinatorial")
            o.scheme = PhiScheme::Combinatorial;
        else if (p == "metric")
            o.scheme = PhiScheme::Metric;
        else if (p == "blended")
            o.scheme = PhiScheme::Blended;
        else if (p == "hollingsworth")
            o.scheme = PhiScheme::Hollingsworth;
        else if (p == "custom")
            o.scheme = PhiScheme::Custom;
        else
            throw TypeError("unknown Phi scheme '" + p + "'");
        o.blend = blend;
        o.cross_weight = cross_weight;
        if (!terms.is_none())
            for (const auto& item : terms.cast<py::list>()) {
                const auto t = item.cast<py::tuple>();
                KineticEnergyTerm term;
                term.weight = t[0].cast<Real>();
                if (!t[1].is_none()) term.map = t[1].cast<const PyOp&>().p;
                o.terms.push_back(term);
            }
        return o;
    };
    m.def("TriskR", [trisk_weights](const PySpace& s, const std::string& w) {
        return PyOp{TriskR::create(s.p, trisk_weights(w))};
    });
    m.def(
        "TriskW",
        [trisk_weights](const PySpace& s, const std::string& w, const std::vector<BoundaryRegion>& open) {
            return PyOp{TriskW::create(s.p, trisk_weights(w), open)};
        },
        py::arg("space"), py::arg("weights"), py::arg("open") = std::vector<BoundaryRegion>{});
    m.def("TriskHalfCellFlux", [](const PySpace& s) { return PyOp{TriskHalfCellFlux::create(s.p)}; });
    m.def("TriskHalfCellFlux_correction", [](const PySpace& s) { return PyOp{TriskHalfCellFlux::correction(s.p)}; });
    m.def(
        "TriskPhi",
        [phi_scheme](const PySpace& s, const std::string& p, Real blend) {
            return PyBilinear{TriskPhi::create(s.p, phi_scheme(p, blend))};
        },
        py::arg("space"), py::arg("scheme"), py::arg("blend") = 0.75);
    m.def(
        "KineticEnergy",
        [phi_scheme](const PySpace& s, const std::string& p, const PyOp* star, Real blend, const py::object& terms,
                     Real cross_weight) {
            return PyNonlinear{KineticEnergy::create(s.p, phi_scheme(p, blend, terms, cross_weight), star ? star->p : nullptr)};
        },
        py::arg("space"), py::arg("scheme"), py::arg("star") = nullptr, py::arg("blend") = 0.75,
        py::arg("terms") = py::none(), py::arg("cross_weight") = 0.25);
    m.def(
        "MassFlux",
        [phi_scheme](const PySpace& s, const std::string& p, const PyOp* star, Real blend, const py::object& terms,
                     Real cross_weight) {
            return PyBilinear{MassFlux::create(s.p, phi_scheme(p, blend, terms, cross_weight), star ? star->p : nullptr)};
        },
        py::arg("space"), py::arg("scheme"), py::arg("star") = nullptr, py::arg("blend") = 0.75,
        py::arg("terms") = py::none(), py::arg("cross_weight") = 0.25);
    // TriskQ; keeps the velocity and the flux of the upwind sides alive (the carrier slot of PyBilinear).
    m.def(
        "TriskQ",
        [trisk_weights](const PySpace& s, const std::string& scheme, const std::string& rule, const std::string& edge,
                        const std::string& w, const PyForm* velocity, const PyOp* star, Real apvm_c, int weno_order,
                        Real weno_epsilon, const std::vector<BoundaryRegion>& open, const std::string& upwind,
                        int centered_order, const PyEdgeBound& bound, const PyForm* flux,
                        const std::string& weno_weights, Real depth_ratio, const PyForm* mass) {
            TriskQOptions o;
            o.centered_order = centered_order;
            if (scheme == "energy-conserving")
                o.scheme = QScheme::EnergyConserving;
            else if (scheme == "accurate")
                o.scheme = QScheme::Accurate;
            else
                throw TypeError("unknown Q scheme '" + scheme + "'");
            if (rule == "boundary-data")
                o.wall_rule = QWallRule::BoundaryData;
            else if (rule == "loop-mean")
                o.wall_rule = QWallRule::LoopMean;
            else if (rule == "plain")
                o.wall_rule = QWallRule::Plain;
            else
                throw TypeError("unknown Q wall rule '" + rule + "'");
            if (edge == "centered")
                o.edge = QEdgeReconstruction::Centered;
            else if (edge == "apvm")
                o.edge = QEdgeReconstruction::Apvm;
            else if (edge == "weno")
                o.edge = QEdgeReconstruction::Weno;
            else
                throw TypeError("unknown Q edge reconstruction '" + edge + "'");
            if (upwind == "sign")
                o.weno_upwind = QWenoUpwind::Sign;
            else if (upwind == "smooth")
                o.weno_upwind = QWenoUpwind::Smooth;
            else
                throw TypeError("unknown Q WENO upwinding '" + upwind + "'");
            o.weights = trisk_weights(w);
            o.velocity = velocity ? velocity->p.get() : nullptr;
            o.star = star ? star->p : nullptr;
            o.apvm_c = apvm_c;
            o.weno_order = weno_order;
            o.weno_epsilon = weno_epsilon;
            o.weno_weights = edge_weno_weights(weno_weights);
            o.open = open;
            o.bound = edge_bound(bound);
            o.flux = flux ? flux->p.get() : nullptr;
            o.depth_ratio = depth_ratio;
            o.mass = mass ? mass->p.get() : nullptr;
            using Held = std::array<std::shared_ptr<Form>, 3>;
            const auto held = std::make_shared<Held>(
                Held{velocity ? velocity->p : nullptr, flux ? flux->p : nullptr, mass ? mass->p : nullptr});
            Form* any = velocity ? velocity->p.get() : flux ? flux->p.get() : mass ? mass->p.get() : nullptr;
            return PyBilinear{TriskQ::create(s.p, o), any ? std::shared_ptr<Form>(held, any) : nullptr};
        },
        py::arg("space"), py::arg("scheme"), py::arg("wall_rule"), py::arg("edge"), py::arg("weights"),
        py::arg("velocity") = nullptr, py::arg("star") = nullptr, py::arg("apvm_c") = 0.5, py::arg("weno_order") = 5,
        py::arg("weno_epsilon") = 1e-6, py::arg("open") = std::vector<BoundaryRegion>{},
        py::arg("weno_upwind") = "sign", py::arg("centered_order") = 2, py::arg("bound"), py::arg("flux") = nullptr,
        py::arg("weno_weights") = "jiang_shu", py::arg("depth_ratio") = 0.0, py::arg("mass") = nullptr);
    auto as_trisk_q = [](const PyBilinear& B) -> const TriskQ& {
        const auto* q = dynamic_cast<const TriskQ*>(B.p.get());
        if (!q) throw TypeError(B.p->name() + " is not a TriskQ");
        return *q;
    };
    m.def("trisk_q_edge_values", [as_trisk_q](const PyBilinear& B, const PyForm& q, PyForm& qe) {
        as_trisk_q(B).edge_values(*q.p, *qe.p);
    });
    m.def("trisk_q_linearization", [as_trisk_q](const PyBilinear& B, const PyForm& q, const PyForm& F) {
        return keep(as_trisk_q(B).linearization(*q.p, *F.p), {q.p, F.p, B.carrier});
    });
    m.def("trisk_q_exact_jacobian_left", [as_trisk_q](const PyBilinear& B, const PyForm& q, const PyForm& F) {
        return keep(as_trisk_q(B).exact_jacobian_left(*q.p, *F.p), {q.p, F.p, B.carrier});
    });
    m.def("trisk_q_piecewise_jacobian_left", [as_trisk_q](const PyBilinear& B, const PyForm& q, const PyForm& F) {
        return keep(as_trisk_q(B).piecewise_jacobian_left(*q.p, *F.p), {q.p, F.p, B.carrier});
    });
    m.def("trisk_q_velocity_derivative",
          [as_trisk_q](const PyBilinear& B, const PyForm& q, const PyForm& F) -> std::optional<PyOp> {
              OpPtr d = as_trisk_q(B).velocity_derivative(*q.p, *F.p);
              if (!d) return std::nullopt;
              return keep(std::move(d), {q.p, F.p, B.carrier});
          });
    m.def("trisk_q_mass_derivative",
          [as_trisk_q](const PyBilinear& B, const PyForm& q, const PyForm& F) -> std::optional<PyOp> {
              OpPtr d = as_trisk_q(B).mass_derivative(*q.p, *F.p);
              if (!d) return std::nullopt;
              return keep(std::move(d), {q.p, F.p, B.carrier});
          });
    m.def("trisk_q_node",
          [as_trisk_q](const PyBilinear& B, const PyExpr& q, const PyExpr& F, const PyExpr& u, const PyExpr* h) {
              const TriskQ& Q = as_trisk_q(B);
              std::vector<Expr> x{q.e, F.e, u.e};
              if (h) x.push_back(h->e);
              return PyExpr{(*TriskQ::node(Q.right(), Q.options()))(x)};
          });
    m.def("mass_flux_edge_depth", [](const PyBilinear& F, const PyForm& h, PyForm& he) {
        dynamic_cast<const MassFlux&>(*F.p).edge_depth(*h.p, *he.p);
    });
    m.def("trisk_cell_measures", [](const PySpace& s, PyForm& out) {
        const Form mm = trisk_cell_measures(s.p);
        VecCopy(mm.global_vec(), out.p->global_vec());
    });
    // The mass flux ratio; the handle keeps h and F alive (held by reference).
    struct PyRatio {
        std::shared_ptr<const MassFluxRatio> p;
        std::shared_ptr<Form> h, F;
    };
    py::class_<PyRatio>(m, "MassFluxRatioHandle")
        .def("op", [](const PyRatio& r) { return keep(r.p, {r.h, r.F}); })
        .def("pairing_adjoint", [](const PyRatio& r) { return keep(r.p->pairing_adjoint(), {r.h, r.F}); })
        .def("ratio", [](const PyRatio& r, PyForm& out) { r.p->ratio(*out.p); })
        .def("mass_derivative",
             [](const PyRatio& r, const PyForm& G) { return keep(r.p->mass_derivative(*G.p), {r.h, r.F, G.p}); })
        .def("exact_mass_derivative", [](const PyRatio& r, const PyForm& G) {
            return keep(r.p->exact_mass_derivative(*G.p), {r.h, r.F, G.p});
        });
    m.def("MassFluxRatio", [phi_scheme](const PyForm& h, const PyForm& F, const std::string& rec, const std::string& phi,
                                        int weno_order, Real weno_epsilon, Real blend, const PyEdgeBound& bound,
                                        const std::string& weno_weights) {
        MassFluxRatioOptions o;
        if (rec == "centered")
            o.reconstruction = DepthReconstruction::Centered;
        else if (rec == "upwind")
            o.reconstruction = DepthReconstruction::Upwind;
        else if (rec == "weno")
            o.reconstruction = DepthReconstruction::Weno;
        else
            throw TypeError("unknown depth reconstruction '" + rec + "'");
        o.phi = phi_scheme(phi, blend);
        o.weno_order = weno_order;
        o.weno_epsilon = weno_epsilon;
        o.weno_weights = edge_weno_weights(weno_weights);
        o.bound = edge_bound(bound);
        return PyRatio{MassFluxRatio::create(*h.p, *F.p, o), h.p, F.p};
    });
    m.def("mass_flux_ratio_node", [phi_scheme](const PyExpr& h, const PyExpr& F, const PyExpr& G,
                                               const std::string& rec, const std::string& phi, int weno_order,
                                               Real weno_epsilon, Real blend, const std::string& part,
                                               const PyEdgeBound& bound, const std::string& weno_weights) {
        MassFluxRatioOptions o;
        if (rec == "centered")
            o.reconstruction = DepthReconstruction::Centered;
        else if (rec == "upwind")
            o.reconstruction = DepthReconstruction::Upwind;
        else if (rec == "weno")
            o.reconstruction = DepthReconstruction::Weno;
        else
            throw TypeError("unknown depth reconstruction '" + rec + "'");
        o.phi = phi_scheme(phi, blend);
        o.weno_order = weno_order;
        o.weno_epsilon = weno_epsilon;
        o.weno_weights = edge_weno_weights(weno_weights);
        o.bound = edge_bound(bound);
        MassFluxRatioPart p;
        if (part == "flux")
            p = MassFluxRatioPart::Flux;
        else if (part == "gradient")
            p = MassFluxRatioPart::Gradient;
        else
            throw TypeError("unknown mass flux ratio part '" + part + "'");
        return PyExpr{(*MassFluxRatio::node(F.e.space(), o, p))({h.e, F.e, G.e})};
    });
    struct PyWallClosure {
        std::shared_ptr<const TriskWallClosure> p;
    };
    py::class_<PyWallClosure>(m, "TriskWallClosure")
        .def(py::init([](const PySpace& s, const PyOp* star, const std::vector<BoundaryRegion>& open) {
                 return PyWallClosure{TriskWallClosure::create(s.p, star ? star->p : nullptr, open)};
             }),
             py::arg("velocity"), py::arg("star") = nullptr, py::arg("open") = std::vector<BoundaryRegion>{})
        .def("set_wall_bernoulli", [](const PyWallClosure& c, const PyForm& QF, PyForm& B) {
            c.p->set_wall_bernoulli(*QF.p, *B.p);
        })
        .def("set_radiation_bernoulli", [](const PyWallClosure& c, const PyForm& F, Real g, Real H, PyForm& B) {
            c.p->set_radiation_bernoulli(*F.p, g, H, *B.p);
        })
        .def(
            "wall_circulation_tendency",
            [](const PyWallClosure& c, const PyForm& B, PyForm& out, const PyForm* q, const PyForm* F,
               const PyForm* q_in) {
                if (!q && !F && !q_in) {
                    c.p->wall_circulation_tendency(*B.p, *out.p);
                    return;
                }
                if (!q || !F || !q_in)
                    throw TypeError("TriskWallClosure: the open-edge PV flux needs q, F and q_in together");
                c.p->wall_circulation_tendency(*B.p, *q->p, *F->p, *q_in->p, *out.p);
            },
            py::arg("B"), py::arg("out"), py::arg("q") = nullptr, py::arg("F") = nullptr, py::arg("q_in") = nullptr)
        .def("wall_bernoulli_node", [](const PyWallClosure& c, const PyExpr& QF, const PyExpr& B) {
            return PyExpr{(*c.p->wall_bernoulli_node())({QF.e, B.e})};
        })
        .def("radiation_bernoulli_node", [](const PyWallClosure& c, const PyExpr& F, const PyExpr& B, Real g,
                                            Real H) { return PyExpr{(*c.p->radiation_bernoulli_node(g, H))({F.e, B.e})}; })
        .def(
            "circulation_tendency_node",
            [](const PyWallClosure& c, const PyExpr& ut, const PyExpr& B, const PyExpr* q, const PyExpr* F,
               const PyExpr* q_in) {
                const NaryPtr N = c.p->circulation_tendency_node();
                if (N->num_inputs() == 2) {
                    if (q || F || q_in) throw TypeError("TriskWallClosure: without open faces the tendency reads B only");
                    return PyExpr{(*N)({ut.e, B.e})};
                }
                if (!q || !F || !q_in)
                    throw TypeError("TriskWallClosure: with open faces the tendency needs q, F and q_in");
                return PyExpr{(*N)({ut.e, B.e, q->e, F->e, q_in->e})};
            },
            py::arg("ut"), py::arg("B"), py::arg("q") = nullptr, py::arg("F") = nullptr, py::arg("q_in") = nullptr);
    struct PyOpenBoundary {
        std::shared_ptr<const TriskOpenBoundary> p;
    };
    py::class_<PyOpenBoundary>(m, "TriskOpenBoundary")
        .def(py::init([trisk_weights](const PySpace& s, const std::vector<BoundaryRegion>& open,
                                      const std::string& weights) {
                 return PyOpenBoundary{TriskOpenBoundary::create(s.p, open, trisk_weights(weights))};
             }),
             py::arg("fluxes"), py::arg("open"), py::arg("weights") = std::string("metric"))
        .def("set_open_pv", [](const PyOpenBoundary& c, const PyForm& F, const PyForm& q_in, PyForm& q) {
            c.p->set_open_pv(*F.p, *q_in.p, *q.p);
        })
        .def("set_radiation_flux", [](const PyOpenBoundary& c, const PyForm& B, const PyForm& q, Real g, Real H,
                                      PyForm& F) { c.p->set_radiation_flux(*B.p, *q.p, g, H, *F.p); })
        .def("outward_flux", [](const PyOpenBoundary& c, const PyForm& F) { return c.p->outward_flux(*F.p); })
        .def("energy_flux", [](const PyOpenBoundary& c, const PyForm& B, const PyForm& q, const PyForm& F) {
            return c.p->energy_flux(*B.p, *q.p, *F.p);
        })
        .def("pv_flux", [](const PyOpenBoundary& c, const PyForm& q, const PyForm& F) {
            return c.p->pv_flux(*q.p, *F.p);
        })
        .def("open_pv_node", [](const PyOpenBoundary& c, const PyExpr& F, const PyExpr& q_in, const PyExpr& q) {
            return PyExpr{(*c.p->open_pv_node())({F.e, q_in.e, q.e})};
        })
        .def("radiation_flux_node", [](const PyOpenBoundary& c, const PyExpr& B, const PyExpr& q, const PyExpr& F,
                                       Real g, Real H) {
            return PyExpr{(*c.p->radiation_flux_node(g, H))({B.e, q.e, F.e})};
        })
        .def("slot_flux_node", [](const PyOpenBoundary& c, const std::vector<PyExpr>& in) {
            std::vector<Expr> x;
            for (const PyExpr& e : in) x.push_back(e.e);
            return PyExpr{(*c.p->slot_flux_node())(x)};
        });
    m.def("trisk_potential_vorticity", [](const PyForm& eta, const PyForm& h, const PyOp& R, PyForm& q) {
        const auto* r = dynamic_cast<const TriskR*>(R.p.get());
        if (!r) throw TypeError("trisk_potential_vorticity: R must be a TriskR");
        trisk_potential_vorticity(*eta.p, *h.p, *r, *q.p);
    });
    m.def("lie_derivative", [](const PyForm& X, const PySpace& V, const std::string& recon, Real eps, int vorder,
                               const std::string& sw, Real width, const std::string& bound, Real kappa, const std::string& ratio, Real band, Real relax,
                               const std::string& stencil, bool geometric) {
        return keep(lie_derivative(*X.p, V.p, interior_scheme(recon, eps, vorder, sw, width, bound, kappa, ratio, band, relax, stencil, geometric)), {X.p});
    });
    // The Lie derivative for any scheme; keeps X (and the density) alive, and each Jacobian keeps X and alpha.
    py::class_<PyLie>(m, "LieDerivative")
        .def(py::init([](const PyForm& X, const PySpace& V, const std::string& recon, Real eps, int vorder,
                         const std::string& sw, Real width, const std::string& bound, Real kappa, const std::string& ratio, Real band, Real relax, const std::string& stencil,
                         bool geometric, const std::string& fiber,
                         const PyForm* density, bool advected, int order, const PyForm* carrier, Real lower,
                         Real upper, const PyForm* reference, const PyForm* reference_carrier,
                         const PyForm* face_values, int face_order, bool single_pass, bool volume,
                         const PyLimitedFlux* flux_limiter, const PyForm* time_step, bool moving_volume, int gradient_order,
                         const PyLimitedRate* rate_limiter) {
            LieOptions o;
            o.gradient_order = gradient_order;
            if (flux_limiter) o.flux_limiter = flux_limiter->p;
            if (rate_limiter) o.rate_limiter = rate_limiter->p;
            std::shared_ptr<Form> dt = time_step ? time_step->p : nullptr;
            o.time_step = dt.get();
            o.moving_volume = moving_volume;
            o.fiber = lie_fiber(fiber);
            std::shared_ptr<Form> rho = density ? density->p : nullptr;
            o.density = rho.get();
            o.advected_density = advected;
            o.density_order = order;
            std::shared_ptr<Form> car = carrier ? carrier->p : nullptr;
            o.mixing_ratio = MixingRatio{car.get(), lower, upper, volume};
            std::shared_ptr<Form> ref = reference ? reference->p : nullptr;
            o.reference.form = ref.get();
            std::shared_ptr<Form> rcar = reference_carrier ? reference_carrier->p : nullptr;
            std::shared_ptr<Form> faces = face_values ? face_values->p : nullptr;
            if (!ref && (rcar || faces || face_order != 2))
                throw TypeError("LieDerivative: reference_carrier, reference_face_values and reference_face_order need a reference");
            o.reference.carrier = rcar.get();
            o.reference.face_values = faces.get();
            o.reference.face = faces ? ReferenceFace::Supplied : ReferenceFace::Centered;
            o.reference.face_order = face_order;
            o.reference.single_pass = single_pass;
            return PyLie{LieDerivative::create(*X.p, V.p, interior_scheme(recon, eps, vorder, sw, width, bound, kappa, ratio, band, relax, stencil, geometric), o), X.p,
                         rho, car, ref, rcar, faces, dt};
        }),
             py::arg("X"), py::arg("V"), py::arg("recon"), py::arg("eps"), py::arg("vorder"), py::arg("sw"),
             py::arg("width"), py::arg("bound"), py::arg("kappa"), py::arg("ratio"), py::arg("band"),
             py::arg("relax"), py::arg("stencil"), py::arg("geometric"), py::arg("fiber"), py::arg("density") = nullptr, py::arg("advected") = false,
             py::arg("order") = 2, py::arg("carrier") = nullptr,
             py::arg("lower") = -std::numeric_limits<Real>::infinity(),
             py::arg("upper") = std::numeric_limits<Real>::infinity(), py::arg("reference") = nullptr,
             py::arg("reference_carrier") = nullptr, py::arg("face_values") = nullptr, py::arg("face_order") = 2,
             py::arg("single_pass") = true, py::arg("volume") = false, py::arg("flux_limiter") = nullptr,
             py::arg("time_step") = nullptr, py::arg("moving_volume") = true, py::arg("gradient_order") = 2,
             py::arg("rate_limiter") = nullptr)
        .def("velocity", [](const PyLie& L) { return new_form(L.p->velocity().copy()); })
        .def("apply", [](const PyLie& L, const PyForm& a, PyForm& y) { L.p->apply(*a.p, *y.p); })
        .def("jacobian", [](const PyLie& L, const PyForm& a) { return keep(L.p->jacobian(*a.p), {L.X, a.p, L.carrier, L.reference, L.reference_carrier, L.face_values, L.time_step}); })
        .def("approximate_jacobian",
             [](const PyLie& L, const PyForm& a) { return keep(L.p->approximate_jacobian(*a.p), {L.X, a.p, L.carrier, L.reference, L.reference_carrier, L.face_values, L.time_step}); })
        .def("vector_field_jacobian",
             [](const PyLie& L, const PyForm& a, bool held) {
                 return keep(L.p->vector_field_jacobian(*a.p, held ? SwitchDerivative::Held : SwitchDerivative::Included),
                             {L.X, a.p, L.carrier, L.reference, L.reference_carrier, L.face_values, L.time_step});
             },
             py::arg("alpha"), py::arg("hold_switch") = false)
        .def("has_exact_jacobian", [](const PyLie& L) { return L.p->has_exact_jacobian(); })
        .def("has_dense_jacobian", [](const PyLie& L) { return L.p->has_dense_jacobian(); })
        .def("has_piecewise_jacobian", [](const PyLie& L) { return L.p->has_piecewise_jacobian(); })
        .def("piecewise_jacobian", [](const PyLie& L, const PyForm& a) {
            return keep(L.p->piecewise_jacobian(*a.p), {L.X, a.p, L.carrier, L.reference, L.reference_carrier, L.face_values, L.time_step});
        })
        .def("differentiability", [](const PyLie& L, int order) { return quality_name(L.p->differentiability(order)); })
        .def("apply_jacobian", [](const PyLie& L, const PyForm& a, const PyForm& v, PyForm& y) {
            L.p->apply_jacobian(*a.p, *v.p, *y.p);
        })
        .def("apply_jacobian_transpose", [](const PyLie& L, const PyForm& a, const PyForm& w, PyForm& z) {
            L.p->apply_jacobian_transpose(*a.p, *w.p, *z.p);
        })
        .def("has_second_derivative", [](const PyLie& L) { return L.p->has_second_derivative(); })
        .def("apply_second_derivative", [](const PyLie& L, const PyForm& a, const PyForm& v1, const PyForm& v2,
                                           PyForm& y) { L.p->apply_second_derivative(*a.p, *v1.p, *v2.p, *y.p); })
        .def("apply_second_derivative_transpose", [](const PyLie& L, const PyForm& a, const PyForm& v, const PyForm& w,
                                                     PyForm& z) {
            L.p->apply_second_derivative_transpose(*a.p, *v.p, *w.p, *z.p);
        })
        .def("name", [](const PyLie& L) { return L.p->name(); });

    // The skew-symmetric split form of the centered Lie derivative (SBP-SAT or strong inflow).
    py::class_<PySkew>(m, "SkewLieDerivative")
        .def(py::init([](const PyForm& X, const PySpace& V, const std::string& recon, Real eps, int vorder,
                         const std::string& sw, Real width, const std::string& bound, Real kappa,
                         const std::string& ratio, Real band, Real relax, const std::string& stencil, bool geometric,
                         const std::string& inflow) {
                 SkewInflow in;
                 if (inflow == "sat") in = SkewInflow::Sat;
                 else if (inflow == "strong") in = SkewInflow::Strong;
                 else throw py::value_error("unknown inflow treatment " + inflow);
                 return PySkew{SkewLieDerivative::create(*X.p, V.p,
                                                         interior_scheme(recon, eps, vorder, sw, width, bound, kappa,
                                                                         ratio, band, relax, stencil, geometric),
                                                         in),
                               X.p};
             }),
             py::arg("X"), py::arg("V"), py::arg("recon"), py::arg("eps"), py::arg("vorder"), py::arg("sw"),
             py::arg("width"), py::arg("bound"), py::arg("kappa"), py::arg("ratio"), py::arg("band"),
             py::arg("relax"), py::arg("stencil"), py::arg("geometric"), py::arg("inflow") = "sat")
        .def("as_nonlinear", [](const PySkew& L) { return PyNonlinear{L.p}; })
        .def("linear", [](const PySkew& L) { return PyOp{L.p->linear()}; })
        .def("inflow", [](const PySkew& L) { return std::string(L.p->inflow() == SkewInflow::Sat ? "sat" : "strong"); })
        .def("bounded", [](const PySkew& L) { return L.p->bounded(); })
        .def("boundary_form", [](const PySkew& L) { return new_form(L.p->boundary_form().copy()); })
        .def("inflow_cells", [](const PySkew& L) { return new_form(L.p->inflow_cells().copy()); })
        .def("impose_inflow", [](const PySkew& L, PyForm& a) { L.p->impose_inflow(*a.p); })
        .def("boundary_energy_rate", [](const PySkew& L, const PyForm& a) { return L.p->boundary_energy_rate(*a.p); });

    py::class_<PyDensityWeight>(m, "DensityWeightedVelocity")
        .def(py::init([](const PySpace& F, const PySpace& rho, int order) {
                 return PyDensityWeight{DensityWeightedVelocity::create(F.p, rho.p, order)};
             }),
             py::arg("F"), py::arg("rho"), py::arg("order") = 2)
        .def("order", [](const PyDensityWeight& w) { return w.p->order(); })
        .def("apply", [](const PyDensityWeight& w, const PyForm& F, const PyForm& rho, PyForm& X) {
            w.p->apply(*F.p, *rho.p, *X.p);
        })
        .def("jacobian", [](const PyDensityWeight& w, const PyForm& F, const PyForm& rho) {
            return keep(w.p->jacobian(*F.p, *rho.p), {F.p, rho.p});
        })
        .def("node", [](const PyDensityWeight& w, const PyExpr& F, const PyExpr& rho) {
            return PyExpr{(*w.p)(F.e, rho.e)};
        });

    // Pointwise algebra.
    m.def("diagonal", [](const PyForm& d) { return PyOp{diagonal(d.p->copy())}; });
    m.def("cell_measures", [](const PySpace& V) { return new_form(pointwise::cell_measures(V.p)); });
    m.def("pointwise_constant", [](const PySpace& V, Scalar c) { return new_form(pointwise::constant(V.p, c)); });
    m.def("valuewise_constant", [](const PySpace& V, Scalar c) { return new_form(valuewise::constant(V.p, c)); });
    m.def("form_add", [](const PyForm& x, const PyForm& y) { return new_form(*x.p + *y.p); });
    m.def("form_subtract", [](const PyForm& x, const PyForm& y) { return new_form(*x.p - *y.p); });
    m.def("form_scale", [](Scalar a, const PyForm& x) { return new_form(a * *x.p); });
    m.def("form_add_scalar", [](const PyForm& x, Scalar c) { return new_form(*x.p + c); });
    py::class_<PyPointwise>(m, "PointwiseMap")
        .def(py::init([](const PySpace& V, const std::string& f) {
            return PyPointwise{PointwiseMap::create(V.p, pointwise_function(f))};
        }))
        .def_static("power", [](const PySpace& V, Real p) { return PyPointwise{PointwiseMap::power(V.p, p)}; })
        .def_static("on_values", [](const PySpace& V, const std::string& f) {
            return PyPointwise{PointwiseMap::on_values(V.p, pointwise_function(f))};
        })
        .def_static("power_on_values", [](const PySpace& V, Real p) {
            return PyPointwise{PointwiseMap::power_on_values(V.p, p)};
        })
        .def("is_on_values", [](const PyPointwise& F) { return F.p->is_on_values(); })
        .def("differentiability", [](const PyPointwise& F, int order) { return quality_name(F.p->differentiability(order)); })
        .def("apply", [](const PyPointwise& F, const PyForm& x, PyForm& y) { F.p->apply(*x.p, *y.p); })
        .def("jacobian", [](const PyPointwise& F, const PyForm& x) { return keep(F.p->jacobian(*x.p), {x.p}); })
        .def("apply_jacobian", [](const PyPointwise& F, const PyForm& x, const PyForm& v, PyForm& y) {
            F.p->apply_jacobian(*x.p, *v.p, *y.p);
        })
        .def("apply_jacobian_transpose", [](const PyPointwise& F, const PyForm& x, const PyForm& w, PyForm& z) {
            F.p->apply_jacobian_transpose(*x.p, *w.p, *z.p);
        })
        .def("derivative", [](const PyPointwise& F, const PyForm& x, PyForm& d) { F.p->derivative(*x.p, *d.p); })
        .def("has_second_derivative", [](const PyPointwise& F) { return F.p->has_second_derivative(); })
        .def("apply_second_derivative", [](const PyPointwise& F, const PyForm& x, const PyForm& v1, const PyForm& v2,
                                           PyForm& y) { F.p->apply_second_derivative(*x.p, *v1.p, *v2.p, *y.p); })
        .def("apply_second_derivative_transpose", [](const PyPointwise& F, const PyForm& x, const PyForm& v,
                                                     const PyForm& w, PyForm& z) {
            F.p->apply_second_derivative_transpose(*x.p, *v.p, *w.p, *z.p);
        })
        .def("name", [](const PyPointwise& F) { return F.p->name(); });
    py::class_<PyPointwiseBinary>(m, "PointwiseBinaryMap")
        .def(py::init([](const PySpace& V, const std::string& op) {
            return PyPointwiseBinary{PointwiseBinaryMap::create(V.p, pointwise_binary(op))};
        }))
        .def_static("on_values", [](const PySpace& V, const std::string& op) {
            return PyPointwiseBinary{PointwiseBinaryMap::on_values(V.p, pointwise_binary(op))};
        })
        .def("is_on_values", [](const PyPointwiseBinary& G) { return G.p->is_on_values(); })
        .def("apply", [](const PyPointwiseBinary& G, const PyForm& x, const PyForm& y, PyForm& z) {
            G.p->apply(*x.p, *y.p, *z.p);
        })
        .def("jacobian", [](const PyPointwiseBinary& G, int arg, const PyForm& x, const PyForm& y) {
            return keep(G.p->jacobian(arg, *x.p, *y.p), {x.p, y.p});
        })
        .def("derivative", [](const PyPointwiseBinary& G, int arg, const PyForm& x, const PyForm& y, PyForm& d) {
            G.p->derivative(arg, *x.p, *y.p, *d.p);
        })
        .def("name", [](const PyPointwiseBinary& G) { return G.p->name(); });

    // Operator expressions and composed operators.
    py::class_<PyExpr>(m, "Expr")
        .def_static("argument", [](const PySpace& s, const std::string& name) { return PyExpr{Expr::argument(s.p, name)}; })
        .def_static("parameter", [](const PyForm& f, const std::string& name) {
            return PyExpr{Expr::parameter(std::shared_ptr<const Form>(f.p), name)};
        })
        .def_static("constant", [](const PyForm& f, const std::string& name) { return PyExpr{Expr::constant(f.p->copy(), name)}; })
        .def_static("linear", [](const PyOp& A, const PyExpr& x) { return PyExpr{(*A.p)(x.e)}; })
        .def_static("bilinear", [](const PyBilinear& B, const PyExpr& a, const PyExpr& b) { return PyExpr{(*B.p)(a.e, b.e)}; })
        .def_static("nonlinear", [](const PyPointwise& F, const PyExpr& x) { return PyExpr{(*F.p)(x.e)}; })
        // The Python Expr keeps the LieDerivative (and so X) alive.
        .def_static("nonlinear", [](const PyLie& F, const PyExpr& x) { return PyExpr{(*F.p)(x.e)}; })
        .def_static("nonlinear", [](const PyNonlinear& F, const PyExpr& x) { return PyExpr{(*F.p)(x.e)}; })
        .def_static("python_linear", [](const py::object& op, const PyExpr& x) { return PyExpr{(*python_linear(op))(x.e)}; })
        .def_static("python_nonlinear", [](const py::object& op, const PySpace& d, const PySpace& r, const PyExpr& x) {
            const auto F = std::make_shared<const PythonNonlinear>(op, d.p, r.p);
            return PyExpr{(*F)(x.e)};
        })
        .def_static("python_nary", [](const py::object& op, const std::vector<PySpace>& inputs, const PySpace& r,
                                      bool custom_second, const std::vector<PyExpr>& x) {
            std::vector<SpacePtr> in;
            for (const auto& V : inputs) in.push_back(V.p);
            const auto G = std::make_shared<const PythonNary>(op, std::move(in), r.p, custom_second);
            std::vector<Expr> e;
            for (const auto& xi : x) e.push_back(xi.e);
            return PyExpr{(*G)(e)};
        })
        .def_static("combination", [](const std::vector<Scalar>& c, const std::vector<PyExpr>& x) {
            if (c.size() != x.size() || x.empty()) throw py::value_error("one coefficient per expression expected");
            Expr r = c[0] * x[0].e;
            for (std::size_t i = 1; i < x.size(); ++i) r = r + c[i] * x[i].e;
            return PyExpr{r};
        })
        .def_static("add_scalar", [](const PyExpr& x, Scalar c) { return PyExpr{x.e + c}; })
        .def_static("multiply", [](const PyExpr& x, const PyExpr& y) { return PyExpr{x.e * y.e}; })
        .def_static("divide", [](const PyExpr& x, const PyExpr& y) { return PyExpr{x.e / y.e}; })
        .def_static("divide_scalar", [](Scalar c, const PyExpr& x) { return PyExpr{c / x.e}; })
        .def_static("unary", [](const std::string& f, const PyExpr& x) {
            return PyExpr{(*PointwiseMap::create(x.e.space(), pointwise_function(f)))(x.e)};
        })
        .def_static("power", [](const PyExpr& x, Real p) { return PyExpr{pointwise::pow(x.e, p)}; })
        .def_static("binary", [](const std::string& op, const PyExpr& x, const PyExpr& y) {
            switch (pointwise_binary(op)) {
            case PointwiseBinary::Power: return PyExpr{pointwise::pow(x.e, y.e)};
            case PointwiseBinary::Atan2: return PyExpr{pointwise::atan2(x.e, y.e)};
            case PointwiseBinary::Min: return PyExpr{pointwise::min(x.e, y.e)};
            case PointwiseBinary::Max: return PyExpr{pointwise::max(x.e, y.e)};
            case PointwiseBinary::Multiply: return PyExpr{x.e * y.e};
            case PointwiseBinary::Divide: return PyExpr{x.e / y.e};
            case PointwiseBinary::Add: return PyExpr{x.e + y.e};
            case PointwiseBinary::Subtract: return PyExpr{x.e - y.e};
            }
            throw py::value_error("unknown operation " + op);
        })
        .def_static("valuewise_unary", [](const std::string& f, const PyExpr& x) {
            return PyExpr{(*PointwiseMap::on_values(x.e.space(), pointwise_function(f)))(x.e)};
        })
        .def_static("valuewise_power", [](const PyExpr& x, Real p) { return PyExpr{valuewise::pow(x.e, p)}; })
        .def_static("valuewise_binary", [](const std::string& op, const PyExpr& x, const PyExpr& y) {
            switch (pointwise_binary(op)) {
            case PointwiseBinary::Power: return PyExpr{valuewise::pow(x.e, y.e)};
            case PointwiseBinary::Atan2: return PyExpr{valuewise::atan2(x.e, y.e)};
            case PointwiseBinary::Min: return PyExpr{valuewise::min(x.e, y.e)};
            case PointwiseBinary::Max: return PyExpr{valuewise::max(x.e, y.e)};
            case PointwiseBinary::Multiply: return PyExpr{valuewise::multiply(x.e, y.e)};
            case PointwiseBinary::Divide: return PyExpr{valuewise::divide(x.e, y.e)};
            case PointwiseBinary::Add: return PyExpr{x.e + y.e};
            case PointwiseBinary::Subtract: return PyExpr{x.e - y.e};
            }
            throw py::value_error("unknown operation " + op);
        })
        .def("linearized", [](const PyExpr& x, const std::string& rule) { return PyExpr{x.e.linearized(linearization(rule))}; })
        .def("name", [](const PyExpr& x) { return x.e.name(); })
        .def("is_argument", [](const PyExpr& x) { return x.e.is_argument(); });

    py::class_<PyComposed>(m, "ComposedOperator")
        .def(py::init([](const PyExpr& out, const std::vector<PyExpr>& args, const std::string& name,
                         const std::string& evaluation, std::array<int, 2> row_tile, const ScheduleList& schedule) {
            std::vector<Expr> a;
            for (const auto& x : args) a.push_back(x.e);
            return PyComposed{
                ComposedOperator::create(out.e, a, name, composed_options(evaluation, row_tile, schedule))};
        }), py::arg("output"), py::arg("arguments"), py::arg("name"), py::arg("evaluation"), py::arg("row_tile"),
            py::arg("schedule") = ScheduleList{})
        .def("evaluation", [](const PyComposed& G) {
            return std::string(G.p->evaluation() == Evaluation::Compiled ? "compiled" : "pernode");
        })
        .def("explain", [](const PyComposed& G) { return G.p->explain(); })
        .def("num_arguments", [](const PyComposed& G) { return G.p->num_arguments(); })
        .def("apply", [](const PyComposed& G, const std::vector<PyForm>& x, PyForm& y) { G.p->apply(form_ptrs(x), *y.p); })
        .def("jacobian", [](const PyComposed& G, const std::vector<PyForm>& x, int j, const std::string& kind) {
            return keep(G.p->jacobian(form_ptrs(x), j, linearization(kind)), form_refs(x));
        })
        .def("apply_jacobian", [](const PyComposed& G, const PyForm& x, const PyForm& v, PyForm& y, const std::string& kind) {
            G.p->apply_jacobian(*x.p, *v.p, *y.p, linearization(kind));
        })
        .def("apply_jacobian_transpose", [](const PyComposed& G, const std::vector<PyForm>& x, const PyForm& w,
                                            const std::vector<std::optional<PyForm>>& z, const std::string& kind) {
            std::vector<Form*> zp;
            for (const auto& f : z) zp.push_back(f ? f->p.get() : nullptr);
            G.p->apply_jacobian_transpose(form_ptrs(x), *w.p, zp, linearization(kind));
        })
        .def("structure", [](const PyComposed& G) { return structure_name(G.p->structure()); })
        .def("num_nodes", [](const PyComposed& G) { return G.p->num_nodes(); })
        .def("has_exact_jacobian", [](const PyComposed& G) { return G.p->has_exact_jacobian(); })
        .def("has_dense_jacobian", [](const PyComposed& G) { return G.p->has_dense_jacobian(); })
        .def("derivative_quality", [](const PyComposed& G, int order) { return quality_name(G.p->derivative_quality(order)); })
        .def("derived_operator", [](const PyComposed& G, int which, const std::vector<PyExpr>& leaves, const std::string& kind) {
            std::vector<Expr> l;
            for (const auto& x : leaves) l.push_back(x.e);
            const Linearization k = linearization(kind);
            return PyComposed{which == 0   ? G.p->tangent_operator(l, k)
                              : which == 1 ? G.p->adjoint_operator(l, k)
                                           : G.p->second_order_adjoint_operator(l, k)};
        })
        .def("check_adjoint", [](const PyComposed& G, const PyMultiForm& x, const PyMultiForm& v, const PyMultiForm& w,
                                 const std::string& kind) { return check_adjoint(*G.p, *x.p, *v.p, *w.p, linearization(kind)); })
        .def("check_second_derivative", [](const PyComposed& G, const PyMultiForm& x, const PyMultiForm& v,
                                           const PyMultiForm& u, const PyMultiForm& w, Real h0, int n,
                                           const std::string& kind) {
            const auto r = check_second_derivative(*G.p, *x.p, *v.p, *u.p, *w.p, h0, n, linearization(kind));
            return py::make_tuple(r.remainders, r.symmetry);
        })
        .def("as_linear", [](const PyComposed& G) { return PyOp{G.p->as_linear()}; })
        .def("as_bilinear", [](const PyComposed& G) { return PyBilinear{G.p->as_bilinear()}; })
        .def("as_nonlinear", [](const PyComposed& G) { return PyNonlinear{G.p->as_nonlinear()}; })
        .def("check_jacobian", [](const PyComposed& G, const PyForm& x, const PyForm& v, Real h0, int n, const std::string& kind) {
            return G.p->check_jacobian(*x.p, *v.p, h0, n, linearization(kind));
        })
        .def("num_outputs", [](const PyComposed& G) { return G.p->num_outputs(); })
        .def("domains", [](const PyComposed& G) { return PyMultiSpace{G.p->domains()}; })
        .def("ranges", [](const PyComposed& G) { return PyMultiSpace{G.p->ranges()}; })
        .def("apply_multi", [](const PyComposed& G, const PyMultiForm& x, PyMultiForm& y) { G.p->apply(*x.p, *y.p); })
        .def("jacobian_multi", [](const PyComposed& G, const PyMultiForm& x, const std::string& kind) {
            return keep(G.p->jacobian(*x.p, linearization(kind)), {multi_ref(x)});
        })
        .def("apply_jacobian_multi", [](const PyComposed& G, const PyMultiForm& x, const PyMultiForm& v, PyMultiForm& y,
                                        const std::string& kind) { G.p->apply_jacobian(*x.p, *v.p, *y.p, linearization(kind)); })
        .def("apply_jacobian_transpose_multi", [](const PyComposed& G, const PyMultiForm& x, const PyMultiForm& w,
                                                  PyMultiForm& z, const std::string& kind) {
            G.p->apply_jacobian_transpose(*x.p, *w.p, *z.p, linearization(kind));
        })
        .def("apply_second_derivative", [](const PyComposed& G, const PyMultiForm& x, const PyMultiForm& v1,
                                           const PyMultiForm& v2, PyMultiForm& y, const std::string& kind) {
            G.p->apply_second_derivative(*x.p, *v1.p, *v2.p, *y.p, linearization(kind));
        })
        .def("apply_second_derivative_transpose", [](const PyComposed& G, const PyMultiForm& x, const PyMultiForm& v,
                                                     const PyMultiForm& w, PyMultiForm& z, const std::string& kind) {
            G.p->apply_second_derivative_transpose(*x.p, *v.p, *w.p, *z.p, linearization(kind));
        })
        .def("apply_second_derivative_form", [](const PyComposed& G, const PyForm& x, const PyForm& v1, const PyForm& v2,
                                                PyForm& y, const std::string& kind) {
            G.p->apply_second_derivative(*x.p, *v1.p, *v2.p, *y.p, linearization(kind));
        })
        .def("apply_second_derivative_transpose_form", [](const PyComposed& G, const PyForm& x, const PyForm& v,
                                                          const PyForm& w, PyForm& z, const std::string& kind) {
            G.p->apply_second_derivative_transpose(*x.p, *v.p, *w.p, *z.p, linearization(kind));
        })
        .def("as_multi_linear", [](const PyComposed& G) { return PyMultiOp{G.p->as_multi_linear()}; })
        .def("name", [](const PyComposed& G) { return G.p->name(); });

    py::class_<PyNonlinear>(m, "NonlinearOperator")
        .def("apply", [](const PyNonlinear& F, const PyForm& x, PyForm& y) { F.p->apply(*x.p, *y.p); })
        .def("jacobian", [](const PyNonlinear& F, const PyForm& x) { return keep(F.p->jacobian(*x.p), {x.p}); })
        .def("approximate_jacobian", [](const PyNonlinear& F, const PyForm& x) {
            return keep(F.p->approximate_jacobian(*x.p), {x.p});
        })
        .def("has_exact_jacobian", [](const PyNonlinear& F) { return F.p->has_exact_jacobian(); })
        .def("has_dense_jacobian", [](const PyNonlinear& F) { return F.p->has_dense_jacobian(); })
        .def("has_piecewise_jacobian", [](const PyNonlinear& F) { return F.p->has_piecewise_jacobian(); })
        .def("piecewise_jacobian", [](const PyNonlinear& F, const PyForm& x) {
            return keep(F.p->piecewise_jacobian(*x.p), {x.p});
        })
        .def("differentiability", [](const PyNonlinear& F, int order) { return quality_name(F.p->differentiability(order)); })
        .def("apply_jacobian", [](const PyNonlinear& F, const PyForm& x, const PyForm& v, PyForm& y) {
            F.p->apply_jacobian(*x.p, *v.p, *y.p);
        })
        .def("apply_jacobian_transpose", [](const PyNonlinear& F, const PyForm& x, const PyForm& w, PyForm& z) {
            F.p->apply_jacobian_transpose(*x.p, *w.p, *z.p);
        })
        .def("name", [](const PyNonlinear& F) { return F.p->name(); })
        // Operators given by Python callables, on forms or on multi-forms: apply(x, y) writes y;
        // jacobian(x) and approximate(x) return a linearization holding x by reference. The
        // forms and multi-forms passed are borrowed handles.
        .def_static("from_functions", [](const PySpace& D, const PySpace& R, const py::object& apply,
                                         const py::object& jacobian, const py::object& approximate,
                                         const std::string& structure, const std::string& name) {
            auto borrow = [](const Form& x) { return PyForm{std::shared_ptr<Form>(const_cast<Form*>(&x), [](Form*) {})}; };
            auto fa = std::make_shared<PyCallable>(apply);
            NonlinearOperator::FormFunction a = [fa, borrow](const Form& x, Form& y) {
                py::gil_scoped_acquire gil;
                fa->f(borrow(x), borrow(y));
            };
            auto lin = [&](const py::object& f) -> NonlinearOperator::FormJacobian {
                if (f.is_none()) return {};
                auto fj = std::make_shared<PyCallable>(f);
                return [fj, borrow](const Form& x) -> OpPtr {
                    py::gil_scoped_acquire gil;
                    return python_linear(fj->f(borrow(x)));
                };
            };
            return PyNonlinear{NonlinearOperator::from_functions(D.p, R.p, std::move(a), lin(jacobian),
                                                                 lin(approximate), structure_value(structure), name)};
        })
        .def_static("from_multi_functions", [](const PyMultiSpace& D, const PyMultiSpace& R, const py::object& apply,
                                               const py::object& jacobian, const py::object& approximate,
                                               const std::string& structure, const std::string& name) {
            auto borrow = [](const MultiForm& x) {
                return PyMultiForm{std::shared_ptr<MultiForm>(const_cast<MultiForm*>(&x), [](MultiForm*) {})};
            };
            auto fa = std::make_shared<PyCallable>(apply);
            NonlinearOperator::MultiFormFunction a = [fa, borrow](const MultiForm& x, MultiForm& y) {
                py::gil_scoped_acquire gil;
                fa->f(borrow(x), borrow(y));
            };
            auto lin = [&](const py::object& f) -> NonlinearOperator::MultiFormJacobian {
                if (f.is_none()) return {};
                auto fj = std::make_shared<PyCallable>(f);
                return [fj, borrow, W = D.p, Rg = R.p](const MultiForm& x) -> MultiOpPtr {
                    py::gil_scoped_acquire gil;
                    return python_multi(fj->f(borrow(x)), W, Rg);
                };
            };
            return PyNonlinear{NonlinearOperator::from_functions(D.p, R.p, std::move(a), lin(jacobian),
                                                                 lin(approximate), structure_value(structure), name)};
        })
        .def_static("from_composed", [](const PyComposed& G) { return PyNonlinear{NonlinearOperator::from_composed(G.p)}; })
        .def("domain", [](const PyNonlinear& F) -> py::object {
            const auto& V = F.p->domain();
            return V ? py::cast(PySpace{V}) : py::none();
        })
        .def("range", [](const PyNonlinear& F) -> py::object {
            const auto& V = F.p->range();
            return V ? py::cast(PySpace{V}) : py::none();
        })
        .def("domains", [](const PyNonlinear& F) { return PyMultiSpace{F.p->domains()}; })
        .def("ranges", [](const PyNonlinear& F) { return PyMultiSpace{F.p->ranges()}; })
        .def("apply_multi", [](const PyNonlinear& F, const PyMultiForm& x, PyMultiForm& y) { F.p->apply(*x.p, *y.p); })
        .def("jacobian_multi", [](const PyNonlinear& F, const PyMultiForm& x, const std::string& kind) {
            return keep(kind == "exact" ? F.p->jacobian(*x.p) : F.p->approximate_jacobian(*x.p), {multi_ref(x)});
        })
        .def("apply_jacobian_multi", [](const PyNonlinear& F, const PyMultiForm& x, const PyMultiForm& v, PyMultiForm& y) {
            F.p->apply_jacobian(*x.p, *v.p, *y.p);
        })
        .def("apply_jacobian_transpose_multi", [](const PyNonlinear& F, const PyMultiForm& x, const PyMultiForm& w,
                                                  PyMultiForm& z) { F.p->apply_jacobian_transpose(*x.p, *w.p, *z.p); })
        .def("has_approximate_jacobian", [](const PyNonlinear& F) { return F.p->has_approximate_jacobian(); })
        .def("structure", [](const PyNonlinear& F) { return structure_name(F.p->structure()); })
        .def("check_jacobian", [](const PyNonlinear& F, const PyForm& x, const PyForm& v, Real h0, int n) {
            return F.p->check_jacobian(*x.p, *v.p, h0, n);
        })
        .def("check_jacobian_multi", [](const PyNonlinear& F, const PyMultiForm& x, const PyMultiForm& v, Real h0, int n,
                                        const std::string& kind) {
            return F.p->check_jacobian(*x.p, *v.p, h0, n, linearization(kind));
        })
        .def("has_second_derivative", [](const PyNonlinear& F) { return F.p->has_second_derivative(); })
        .def("apply_second_derivative", [](const PyNonlinear& F, const PyForm& x, const PyForm& v1, const PyForm& v2,
                                           PyForm& y) { F.p->apply_second_derivative(*x.p, *v1.p, *v2.p, *y.p); })
        .def("apply_second_derivative_transpose", [](const PyNonlinear& F, const PyForm& x, const PyForm& v,
                                                     const PyForm& w, PyForm& z) {
            F.p->apply_second_derivative_transpose(*x.p, *v.p, *w.p, *z.p);
        })
        .def("apply_second_derivative_multi", [](const PyNonlinear& F, const PyMultiForm& x, const PyMultiForm& v1,
                                                 const PyMultiForm& v2, PyMultiForm& y) {
            F.p->apply_second_derivative(*x.p, *v1.p, *v2.p, *y.p);
        })
        .def("apply_second_derivative_transpose_multi", [](const PyNonlinear& F, const PyMultiForm& x,
                                                           const PyMultiForm& v, const PyMultiForm& w, PyMultiForm& z) {
            F.p->apply_second_derivative_transpose(*x.p, *v.p, *w.p, *z.p);
        })
        .def("check_second_derivative", [](const PyNonlinear& F, const PyForm& x, const PyForm& v, const PyForm& u,
                                           const PyForm& w, Real h0, int n, const std::string& kind) {
            const auto r = check_second_derivative(*F.p, *x.p, *v.p, *u.p, *w.p, h0, n, linearization(kind));
            return py::make_tuple(r.remainders, r.symmetry);
        })
        .def("check_second_derivative_multi", [](const PyNonlinear& F, const PyMultiForm& x, const PyMultiForm& v,
                                                 const PyMultiForm& u, const PyMultiForm& w, Real h0, int n,
                                                 const std::string& kind) {
            const auto r = check_second_derivative(*F.p, *x.p, *v.p, *u.p, *w.p, h0, n, linearization(kind));
            return py::make_tuple(r.remainders, r.symmetry);
        })
        // A declib.NonlinearOperator subclass implemented in Python as a C++ operator (for the checks).
        .def_static("from_python", [](const py::object& op, const PySpace& d, const PySpace& r) {
            return PyNonlinear{std::make_shared<const PythonNonlinear>(op, d.p, r.p)};
        });

    // Multi-form spaces, multi-forms and block operators.
    py::class_<PyMultiSpace>(m, "MultiFormSpace")
        .def(py::init([](const std::vector<PySpace>& spaces, const std::vector<std::string>& names) {
            std::vector<SpacePtr> c;
            for (const auto& s : spaces) c.push_back(s.p);
            return PyMultiSpace{MultiFormSpace::create(std::move(c), names)};
        }))
        .def("size", [](const PyMultiSpace& W) { return W.p->size(); })
        .def("name", [](const PyMultiSpace& W, std::size_t i) { return W.p->name(i); })
        .def("index", [](const PyMultiSpace& W, const std::string& n) { return W.p->index(n); })
        .def("global_size", [](const PyMultiSpace& W) { return W.p->global_size(); })
        .def("local_size", [](const PyMultiSpace& W) { return W.p->local_size(); })
        .def("first_index", [](const PyMultiSpace& W) { return W.p->first_index(); })
        .def("local_offset", [](const PyMultiSpace& W, std::size_t i) { return W.p->local_offset(i); })
        .def("global_is", [](const PyMultiSpace& W, std::size_t i) { return wrap_owned(W.p->global_is(i)); })
        .def("essential_is", [](const PyMultiSpace& W) { return wrap_owned(W.p->essential_is()); })
        .def("monolithic_index", [](const PyMultiSpace& W, std::size_t i, PetscInt g) { return W.p->monolithic_index(i, g); })
        .def("same_type_as", [](const PyMultiSpace& W, const PyMultiSpace& V) { return W.p->same_type_as(*V.p); })
        .def("dual_space", [](const PyMultiSpace& W) { return PyMultiSpace{W.p->dual_space()}; })
        .def("create_multi_form", [](const PyMultiSpace& W) { return PyMultiForm{std::make_shared<MultiForm>(W.p)}; })
        .def("view_of", [](const PyMultiSpace& W, const py::object& v) {
            Vec vec = PyPetscVec_Get(v.ptr());
            if (!vec) throw py::error_already_set();
            return PyMultiForm{std::make_shared<MultiForm>(MultiForm::view_of(W.p, vec))};
        });

    py::class_<PyMultiForm>(m, "MultiForm")
        .def("global_vec", [](const PyMultiForm& x) { return wrap(x.p->global_vec()); })
        .def("component", [](const PyMultiForm& x, std::size_t i) {
            (void)x.p->space().component(i);
            return PyForm{std::shared_ptr<Form>(x.p, &x.p->component(i))};
        })
        .def("set_component", [](PyMultiForm& x, std::size_t i, const PyForm& f) { x.p->component(i) = f.p->copy(); })
        .def("copy", [](const PyMultiForm& x) { return PyMultiForm{std::make_shared<MultiForm>(x.p->copy())}; })
        .def("copy_from", [](PyMultiForm& x, const PyMultiForm& y) {
            if (!y.p->space().same_type_as(x.p->space())) throw TypeError("copy between multi-forms of different types");
            VecCopy(y.p->global_vec(), x.p->global_vec());
        })
        .def("axpy", [](PyMultiForm& x, Scalar a, const PyMultiForm& y) { x.p->axpy(a, *y.p); })
        .def("scale", [](PyMultiForm& x, Scalar a) { x.p->scale(a); })
        .def("fill", [](PyMultiForm& x, Scalar a) { x.p->fill(a); })
        .def("dot", [](const PyMultiForm& x, const PyMultiForm& y) { return x.p->dot(*y.p); })
        .def("norm2", [](const PyMultiForm& x) { return x.p->norm2(); })
        .def("norm_max", [](const PyMultiForm& x) { return x.p->norm_max(); });

    py::class_<PyMultiOp>(m, "MultiOperator")
        .def(py::init([](const std::vector<std::vector<std::optional<PyOp>>>& blocks, std::optional<PyMultiSpace> domain,
                         std::optional<PyMultiSpace> range) {
            return PyMultiOp{MultiOperator::create(op_blocks(blocks), domain ? domain->p : nullptr, range ? range->p : nullptr)};
        }), py::arg("blocks"), py::arg("domain") = py::none(), py::arg("range") = py::none())
        .def("domains", [](const PyMultiOp& A) { return PyMultiSpace{A.p->domains()}; })
        .def("ranges", [](const PyMultiOp& A) { return PyMultiSpace{A.p->ranges()}; })
        .def("rows", [](const PyMultiOp& A) { return A.p->rows(); })
        .def("cols", [](const PyMultiOp& A) { return A.p->cols(); })
        .def("block", [](const PyMultiOp& A, std::size_t i, std::size_t j) -> std::optional<PyOp> {
            const OpPtr& b = A.p->block(i, j);
            if (!b) return std::nullopt;
            return PyOp{b};
        })
        .def("apply", [](const PyMultiOp& A, const PyMultiForm& x, PyMultiForm& y) { A.p->apply(*x.p, *y.p); })
        .def("apply_transpose", [](const PyMultiOp& A, const PyMultiForm& y, PyMultiForm& x) { A.p->apply_transpose(*y.p, *x.p); })
        .def("pairing_adjoint", [](const PyMultiOp& A) { return PyMultiOp{MultiOperator::from(A.p->pairing_adjoint())}; })
        .def("shell", [](const PyMultiOp& A) { return wrap_owned(A.p->shell()); })
        .def("assemble", [](const PyMultiOp& A, const std::string& type) { return wrap_owned(A.p->assemble(type.c_str())); },
             py::arg("type") = std::string(MATNEST))
        .def("assemble_transpose",
             [](const PyMultiOp& A, const std::string& type) { return wrap_owned(A.p->assemble_transpose(type.c_str())); },
             py::arg("type") = std::string(MATNEST))
        .def("assemble_into", [](const PyMultiOp& A, const py::object& M) { A.p->assemble_into(as_mat(M)); })
        .def("is_diagonal", [](const PyMultiOp& A) { return A.p->is_diagonal(); })
        .def("is_identity", [](const PyMultiOp& A) { return A.p->is_identity(); })
        .def("as_operator", [](const PyMultiOp& A) { return PyOp{A.p->as_operator()}; })
        .def("symbolic_products", [](const PyMultiOp& A) { return A.p->symbolic_products(); })
        .def("name", [](const PyMultiOp& A) { return A.p->name(); });
    m.def("multi_compose", [](const PyMultiOp& A, const PyMultiOp& B) { return PyMultiOp{A.p * B.p}; });
    m.def("multi_add", [](const PyMultiOp& A, const PyMultiOp& B) { return PyMultiOp{A.p + B.p}; });
    m.def("multi_subtract", [](const PyMultiOp& A, const PyMultiOp& B) { return PyMultiOp{A.p - B.p}; });
    m.def("multi_scale", [](Scalar a, const PyMultiOp& A) { return PyMultiOp{a * A.p}; });
    m.def("multi_transpose", [](const PyMultiOp& A) { return PyMultiOp{transpose(A.p)}; });
    m.def("multi_identity", [](const PyMultiSpace& W) { return PyMultiOp{identity(W.p)}; });
    m.def("block_diag", [](const std::vector<PyOp>& ops) {
        std::vector<OpPtr> b;
        for (const auto& A : ops) b.push_back(A.p);
        return PyMultiOp{block_diag(std::move(b))};
    });
    m.def("multi_apply_essential", [](const PyMultiSpace& W, const py::object& A, PyMultiForm& x, PyMultiForm& b) {
        apply_essential(*W.p, as_mat(A), *x.p, *b.p);
    });
    m.def("bilinear_jacobian", [](const PyBilinear& B, const PyForm& a, const PyForm& b, bool approximate) {
        return keep(approximate ? B.p->approximate_jacobian(*a.p, *b.p) : B.p->jacobian(*a.p, *b.p), {a.p, b.p, B.carrier});
    });
    m.def("composed_multi", [](const std::vector<PyExpr>& outs, const std::vector<PyExpr>& args, const std::string& name,
                               const std::string& evaluation, std::array<int, 2> row_tile, const ScheduleList& schedule) {
        std::vector<Expr> o, a;
        for (const auto& x : outs) o.push_back(x.e);
        for (const auto& x : args) a.push_back(x.e);
        return PyComposed{ComposedOperator::create(o, a, name, composed_options(evaluation, row_tile, schedule))};
    }, py::arg("outputs"), py::arg("arguments"), py::arg("name"), py::arg("evaluation"), py::arg("row_tile"),
       py::arg("schedule") = ScheduleList{});

    // Derivative graphs.
    m.def("expr_derivative_quality", [](const std::vector<PyExpr>& outs, const std::vector<PyExpr>& leaves, int order) {
        std::vector<Expr> o, l;
        for (const auto& x : outs) o.push_back(x.e);
        for (const auto& x : leaves) l.push_back(x.e);
        return quality_name(derivative_quality(o, l, order));
    });
    m.def("check_adjoint_linear", [](const PyOp& A, const PyForm& v, const PyForm& w) { return check_adjoint(*A.p, *v.p, *w.p); });
    m.def("check_adjoint_multi", [](const PyMultiOp& A, const PyMultiForm& v, const PyMultiForm& w) {
        return check_adjoint(*A.p, *v.p, *w.p);
    });
    // Boundary data as nodes.
    m.def("expr_with_exterior_values", [](const PyExpr& x, const PyExpr& d) { return PyExpr{with_exterior_values(x.e, d.e)}; });
    m.def("expr_with_boundary_values", [](const PyExpr& x, const PyExpr& g) { return PyExpr{with_boundary_values(x.e, g.e)}; });
    m.def("expr_boundary_values", [](const PyExpr& x) { return PyExpr{boundary_values(x.e)}; });
    m.def("expr_impose_inflow", [](const PySkew& L, const PyExpr& a) { return PyExpr{impose_inflow(L.p, a.e)}; });
    // T applied to w, with the coefficient forms T holds by reference set from expressions before every use.
    m.def("expr_frozen_apply", [](const py::object& T, const std::vector<std::pair<PyForm, PyExpr>>& coefficients,
                                  const PyExpr& w, const std::string& name) {
        std::vector<std::pair<Form*, Expr>> c;
        for (const auto& [f, e] : coefficients) c.emplace_back(f.p.get(), e.e);
        return PyExpr{frozen_apply(python_linear(T), c, w.e, name)};
    });
    m.def("expr_with_natural_values", [](const PyExpr& x) { return PyExpr{with_natural_values(x.e)}; });
    m.def("essential_data", [](const PySpace& s) { return PyForm{essential_data(s.p)}; });
    m.def("expr_with_essential_values", [](const PyExpr& x, const py::object& g, const py::object& regions) {
        if (g.is_none()) return PyExpr{with_essential_values(x.e)};
        const Expr& ge = g.cast<const PyExpr&>().e;
        if (regions.is_none()) return PyExpr{with_essential_values(x.e, ge)};
        return PyExpr{with_essential_values(x.e, ge, regions.cast<std::vector<BoundaryRegion>>())};
    });
    m.def("expr_tangent", [](const std::vector<PyExpr>& outs, const std::vector<PyExpr>& leaves,
                             const std::vector<PyExpr>& dirs, const std::string& kind) {
        if (leaves.size() != dirs.size()) throw py::value_error("one direction per leaf expected");
        std::vector<Expr> o;
        std::vector<std::pair<Expr, Expr>> d;
        for (const auto& x : outs) o.push_back(x.e);
        for (std::size_t i = 0; i < leaves.size(); ++i) d.emplace_back(leaves[i].e, dirs[i].e);
        std::vector<PyExpr> r;
        for (auto& e : tangent(o, d, linearization(kind))) r.push_back(PyExpr{std::move(e)});
        return r;
    });
    m.def("expr_adjoint", [](const std::vector<PyExpr>& outs, const std::vector<std::optional<PyExpr>>& weights,
                             const std::vector<PyExpr>& leaves, const std::string& kind) {
        std::vector<Expr> o, w, l;
        for (const auto& x : outs) o.push_back(x.e);
        for (const auto& x : weights) w.push_back(x ? x->e : Expr());
        for (const auto& x : leaves) l.push_back(x.e);
        std::vector<PyExpr> r;
        for (auto& e : adjoint(o, w, l, linearization(kind))) r.push_back(PyExpr{std::move(e)});
        return r;
    });

    // Scalar expressions and composed functionals.
    py::class_<PyScalarExpr>(m, "ScalarExpr")
        .def_static("constant", [](Scalar c) { return PyScalarExpr{ScalarExpr(c)}; })
        .def_static("pair", [](const PyExpr& a, const PyExpr& b) { return PyScalarExpr{pair(a.e, b.e)}; })
        .def_static("inner", [](const PyExpr& a, const PyExpr& b, const py::dict& sch) {
            return PyScalarExpr{inner(a.e, b.e, hodge_options(sch))};
        })
        .def_static("integral", [](const PyExpr& a, const py::dict& sch) { return PyScalarExpr{integral(a.e, hodge_options(sch))}; })
        .def_static("boundary_pair", [](const PyExpr& a, const PyExpr& b) { return PyScalarExpr{boundary_pair(a.e, b.e)}; })
        .def_static("boundary_inner", [](const PyExpr& a, const PyExpr& b, const py::dict& sch) {
            return PyScalarExpr{boundary_inner(a.e, b.e, hodge_options(sch))};
        })
        .def_static("sum_of", [](const PyExpr& a) { return PyScalarExpr{sum_of(a.e)}; })
        .def_static("component", [](const PyExpr& c, int j) { return PyScalarExpr{component(c.e, j)}; })
        .def_static("max_of", [](const PyExpr& a) { return PyScalarExpr{max_of(a.e)}; })
        .def_static("min_of", [](const PyExpr& a) { return PyScalarExpr{min_of(a.e)}; })
        .def_static("combination", [](const std::vector<Scalar>& c, const std::vector<PyScalarExpr>& x, Scalar offset) {
            if (c.size() != x.size() || x.empty()) throw py::value_error("one coefficient per expression expected");
            ScalarExpr r = c[0] * x[0].s;
            for (std::size_t i = 1; i < x.size(); ++i) r = r + c[i] * x[i].s;
            return PyScalarExpr{offset == Scalar(0) ? r : r + offset};
        })
        .def_static("binary", [](const std::string& op, const PyScalarExpr& x, const PyScalarExpr& y) {
            if (op == "multiply") return PyScalarExpr{x.s * y.s};
            if (op == "divide") return PyScalarExpr{x.s / y.s};
            if (op == "max") return PyScalarExpr{scalar::max(x.s, y.s)};
            if (op == "min") return PyScalarExpr{scalar::min(x.s, y.s)};
            throw py::value_error("unknown scalar operation " + op);
        })
        .def_static("unary", [](const std::string& f, const PyScalarExpr& x, Real p) {
            if (f == "exp") return PyScalarExpr{scalar::exp(x.s)};
            if (f == "log") return PyScalarExpr{scalar::log(x.s)};
            if (f == "sqrt") return PyScalarExpr{scalar::sqrt(x.s)};
            if (f == "abs") return PyScalarExpr{scalar::abs(x.s)};
            if (f == "tanh") return PyScalarExpr{scalar::tanh(x.s)};
            if (f == "pow") return PyScalarExpr{scalar::pow(x.s, p)};
            throw py::value_error("unknown scalar function " + f);
        })
        .def_static("scale", [](const PyScalarExpr& a, const PyExpr& x) { return PyExpr{a.s * x.e}; })
        .def("name", [](const PyScalarExpr& x) { return x.s.name(); })
        .def("is_constant", [](const PyScalarExpr& x) { return x.s.is_constant(); });

    py::class_<PyFunctional>(m, "ComposedFunctional")
        .def(py::init([](const PyScalarExpr& e, const std::vector<PyExpr>& args, const std::string& name,
                         const std::string& evaluation) {
            std::vector<Expr> a;
            for (const auto& x : args) a.push_back(x.e);
            return PyFunctional{ComposedFunctional::create(e.s, a, name, composed_options(evaluation))};
        }))
        .def("num_arguments", [](const PyFunctional& F) { return F.p->num_arguments(); })
        .def("domains", [](const PyFunctional& F) { return PyMultiSpace{F.p->domains()}; })
        .def("value", [](const PyFunctional& F, const std::vector<PyForm>& x) { return F.p->value(form_ptrs(x)); })
        .def("value_multi", [](const PyFunctional& F, const PyMultiForm& x) { return F.p->value(*x.p); })
        .def("value_and_gradient",
             [](const PyFunctional& F, const std::vector<PyForm>& x, const std::vector<std::optional<PyForm>>& g,
                const std::string& kind) {
                 std::vector<Form*> gp;
                 for (const auto& f : g) gp.push_back(f ? f->p.get() : nullptr);
                 return F.p->value_and_gradient(form_ptrs(x), gp, linearization(kind));
             })
        .def("value_and_gradient_multi",
             [](const PyFunctional& F, const PyMultiForm& x, PyMultiForm& g, const std::string& kind) {
                 return F.p->value_and_gradient(*x.p, *g.p, linearization(kind));
             })
        .def("covector",
             [](const PyFunctional& F, const std::vector<PyForm>& x, const std::vector<std::optional<PyForm>>& c,
                const std::string& kind) {
                 std::vector<Form*> cp;
                 for (const auto& f : c) cp.push_back(f ? f->p.get() : nullptr);
                 return F.p->covector(form_ptrs(x), cp, linearization(kind));
             })
        .def("hessian_action",
             [](const PyFunctional& F, const std::vector<PyForm>& x, const std::vector<PyForm>& v,
                const std::vector<std::optional<PyForm>>& h, const std::string& kind) {
                 std::vector<Form*> hp;
                 for (const auto& f : h) hp.push_back(f ? f->p.get() : nullptr);
                 F.p->hessian_action(form_ptrs(x), form_ptrs(v), hp, linearization(kind));
             })
        .def("hessian_action_multi",
             [](const PyFunctional& F, const PyMultiForm& x, const PyMultiForm& v, PyMultiForm& h,
                const std::string& kind) { F.p->hessian_action(*x.p, *v.p, *h.p, linearization(kind)); })
        .def("hessian_covector",
             [](const PyFunctional& F, const std::vector<PyForm>& x, const std::vector<PyForm>& v,
                const std::vector<std::optional<PyForm>>& c, const std::string& kind) {
                 std::vector<Form*> cp;
                 for (const auto& f : c) cp.push_back(f ? f->p.get() : nullptr);
                 F.p->hessian_covector(form_ptrs(x), form_ptrs(v), cp, linearization(kind));
             })
        .def("has_exact_gradient", [](const PyFunctional& F) { return F.p->has_exact_gradient(); })
        .def("derivative_quality",
             [](const PyFunctional& F, int order) { return quality_name(F.p->derivative_quality(order)); })
        .def("covector_expression",
             [](const PyFunctional& F, int j, const std::string& kind) {
                 return PyExpr{F.p->covector_expression(j, linearization(kind))};
             })
        .def("gradient_expression",
             [](const PyFunctional& F, int j, const std::string& kind) {
                 return PyExpr{F.p->gradient_expression(j, linearization(kind))};
             })
        .def("check_gradient", [](const PyFunctional& F, const PyForm& x, const PyForm& v, Real h0,
                                  int n) { return F.p->check_gradient(*x.p, *v.p, h0, n); })
        .def("check_gradient_multi", [](const PyFunctional& F, const PyMultiForm& x, const PyMultiForm& v, Real h0,
                                        int n) { return F.p->check_gradient(*x.p, *v.p, h0, n); })
        .def("name", [](const PyFunctional& F) { return F.p->name(); });

    // Linear problems and solvers.
    py::class_<PyNullSpace>(m, "NullSpace")
        .def(py::init([] { return PyNullSpace{}; }))
        .def_static("constants", [](const PySpace& s) { return PyNullSpace{NullSpace::constants(s.p)}; })
        .def_static("constants_multi",
                    [](const PyMultiSpace& W, std::size_t i) { return PyNullSpace{NullSpace::constants(W.p, i)}; })
        .def_static("from_forms", [](const std::vector<PyForm>& f) { return PyNullSpace{NullSpace::from_forms(form_ptrs(f))}; })
        .def_static("from_multi_forms", [](const std::vector<PyMultiForm>& f) {
            std::vector<const MultiForm*> x;
            for (const auto& g : f) x.push_back(g.p.get());
            return PyNullSpace{NullSpace::from_forms(x)};
        })
        .def("size", [](const PyNullSpace& N) { return N.n.size(); })
        .def("space", [](const PyNullSpace& N) -> std::optional<PyMultiSpace> {
            if (!N.n.space()) return std::nullopt;
            return PyMultiSpace{N.n.space()};
        })
        .def("vectors", [](const PyNullSpace& N) {
            std::vector<PyMultiForm> v;
            for (const auto& x : N.n.vectors()) v.push_back(PyMultiForm{x});
            return v;
        });

    m.def("python_operator", [](const py::object& op) { return PyOp{python_linear(op)}; });

    py::class_<PyProblem>(m, "LinearProblem")
        .def_static("from_operator", [](const PyOp& A, const PyForm& b) { return PyProblem{LinearProblem::create(A.p, *b.p)}; })
        .def_static("from_multi", [](const PyMultiOp& A, const PyMultiForm& b) {
            return PyProblem{LinearProblem::create(A.p, *b.p)};
        })
        .def_static("from_composed", [](const PyComposed& G, const PyMultiForm& b) {
            return PyProblem{LinearProblem::create(G.p, *b.p)};
        })
        .def_static("from_composed_single", [](const PyComposed& G, const PyForm& b) {
            return PyProblem{LinearProblem::create(G.p, *b.p)};
        })
        .def_static("from_nonlinear", [](const PyNonlinear& G, const PyMultiForm& b) {
            return PyProblem{LinearProblem::create(G.p, *b.p)};
        })
        .def_static("from_nonlinear_single", [](const PyNonlinear& G, const PyForm& b) {
            return PyProblem{LinearProblem::create(G.p, *b.p)};
        })
        .def_static("identity", [](const PySpace& s) { return PyProblem{LinearProblem::identity(s.p)}; })
        .def_static("identity_multi", [](const PyMultiSpace& W) { return PyProblem{LinearProblem::identity(W.p)}; })
        .def("rhs", [](const PyProblem& P) { return PyMultiForm{std::shared_ptr<MultiForm>(P.p, &P.p->rhs())}; })
        .def("domain", [](const PyProblem& P) { return PyMultiSpace{P.p->domain()}; })
        .def("range", [](const PyProblem& P) { return PyMultiSpace{P.p->range()}; })
        .def("is_single", [](const PyProblem& P) { return P.p->is_single(); })
        .def("is_identity_problem", [](const PyProblem& P) { return P.p->is_identity_problem(); })
        .def("op", [](const PyProblem& P) -> std::optional<PyMultiOp> {
            if (!P.p->op()) return std::nullopt;
            return PyMultiOp{P.p->op()};
        })
        .def("set_preconditioner", [](PyProblem& P, const PyOp& A) { P.p->set_preconditioner(A.p); })
        .def("set_preconditioner_multi", [](PyProblem& P, const PyMultiOp& A) { P.p->set_preconditioner(A.p); })
        .def("set_approximate_inverse",
             [](PyProblem& P, const std::optional<PyOp>& B) { P.p->set_approximate_inverse(B ? B->p : nullptr); })
        .def("set_null_space", [](PyProblem& P, const PyNullSpace& N, const PyNullSpace& T) { P.p->set_null_space(N.n, T.n); })
        .def("set_schur_preconditioner", [](PyProblem& P, const PyOp& S) { P.p->set_schur_preconditioner(S.p); });

    py::class_<PySolver>(m, "LinearSolver")
        .def(py::init([](const py::object& comm, const std::string& prefix, Real rtol, Real atol, PetscInt max_it,
                         bool matrix_free, const std::string& strategy, bool throw_on_divergence,
                         bool initial_guess_nonzero, bool essential_conditions, const std::string& mat_type,
                         const std::vector<std::vector<std::string>>& field_splits) {
            LinearSolverOptions o;
            o.field_splits = field_splits;
            o.prefix = prefix;
            o.rtol = rtol;
            o.atol = atol;
            o.max_it = max_it;
            o.matrix_free = matrix_free;
            if (strategy == "auto") o.strategy = SolverStrategy::Auto;
            else if (strategy == "krylov") o.strategy = SolverStrategy::Krylov;
            else throw py::value_error("unknown solver strategy " + strategy);
            o.throw_on_divergence = throw_on_divergence;
            o.initial_guess_nonzero = initial_guess_nonzero;
            o.essential_conditions = essential_conditions;
            o.mat_type = mat_type;
            return PySolver{std::make_shared<LinearSolver>(as_comm(comm), o)};
        }))
        .def("set_problem", [](PySolver& S, const PyProblem& P) { S.s->set_problem(P.p); })
        .def("ksp", [](const PySolver& S) -> py::object {
            KSP ksp = S.s->ksp();
            if (!ksp) return py::none();
            return py::reinterpret_steal<py::object>(PyPetscKSP_New(ksp));
        })
        .def("solve", [](PySolver& S, PyForm& x) { return solve_result(S.s->solve(*x.p)); })
        .def("solve_multi", [](PySolver& S, PyMultiForm& x) { return solve_result(S.s->solve(*x.p)); })
        .def("solve_rhs", [](PySolver& S, const PyForm& b, PyForm& x) { return solve_result(S.s->solve(*b.p, *x.p)); })
        .def("solve_rhs_multi",
             [](PySolver& S, const PyMultiForm& b, PyMultiForm& x) { return solve_result(S.s->solve(*b.p, *x.p)); })
        .def("solve_transpose",
             [](PySolver& S, const PyForm& b, PyForm& x) { return solve_result(S.s->solve_transpose(*b.p, *x.p)); })
        .def("solve_transpose_multi", [](PySolver& S, const PyMultiForm& b, PyMultiForm& x) {
            return solve_result(S.s->solve_transpose(*b.p, *x.p));
        });
    m.def("schur_complement", [](const PyMultiOp& A) { return PyOp{schur_complement(A.p)}; });

    py::class_<PyEigenProblem>(m, "EigenProblem")
        .def_static("create",
                    [](const PyOp& A, std::optional<PyOp> B, bool hermitian) {
                        return PyEigenProblem{EigenProblem::create(
                            A.p, B ? B->p : OpPtr{},
                            hermitian ? EigenProblemType::Hermitian : EigenProblemType::NonHermitian)};
                    })
        .def_static("create_multi",
                    [](const PyMultiOp& A, std::optional<PyMultiOp> B, bool hermitian) {
                        return PyEigenProblem{EigenProblem::create(
                            A.p, B ? OpPtr(B->p) : OpPtr{},
                            hermitian ? EigenProblemType::Hermitian : EigenProblemType::NonHermitian)};
                    })
        .def("hermitian", [](const PyEigenProblem& P) { return P.p->hermitian(); })
        .def("is_single", [](const PyEigenProblem& P) { return P.p->is_single(); })
        .def("is_mixed", [](const PyEigenProblem& P) { return P.p->is_mixed(); })
        .def("constraint_components", [](const PyEigenProblem& P) { return P.p->constraint_components(); })
        .def("space", [](const PyEigenProblem& P) { return PyMultiSpace{P.p->space()}; });

    py::class_<PyEigenSolver>(m, "EigenSolver")
        .def(py::init([](const py::object& comm, PetscInt count, Real target, const std::string& prefix, Real tol,
                         PetscInt max_it, bool complete_eigenspaces, bool check_multiplicity, int max_attempts,
                         Real multiplicity_tol, bool check_symmetry, bool throw_if_not_converged,
                         bool essential_conditions, const std::string& which, PetscInt dense_size, Real time) {
            EigenSolverOptions o;
            o.count = count;
            o.target = target;
            o.prefix = prefix;
            o.tol = tol;
            o.max_it = max_it;
            o.complete_eigenspaces = complete_eigenspaces;
            o.check_multiplicity = check_multiplicity;
            o.max_attempts = max_attempts;
            o.multiplicity_tol = multiplicity_tol;
            o.check_symmetry = check_symmetry;
            o.throw_if_not_converged = throw_if_not_converged;
            o.essential_conditions = essential_conditions;
            if (which == "largest-real") o.which = EigenWhich::LargestReal;
            else if (which != "nearest-target")
                throw py::value_error("EigenSolver: which is 'nearest-target' or 'largest-real', not '" + which + "'");
            o.dense_size = dense_size;
            o.time = time;
            return PyEigenSolver{std::make_shared<EigenSolver>(as_comm(comm), o)};
        }))
        .def_static("available", &EigenSolver::available)
        .def("set_problem", [](PyEigenSolver& S, const PyEigenProblem& P) { S.s->set_problem(P.p); })
        .def("solve", [](PyEigenSolver& S) { return eigen_result(S.s->solve()); })
        .def("result", [](const PyEigenSolver& S) { return eigen_result(S.s->result()); })
        .def("eigenvector",
             [](const PyEigenSolver& S, std::size_t i, PyForm& re, std::optional<PyForm> im) {
                 S.s->eigenvector(i, *re.p, im ? im->p.get() : nullptr);
             })
        .def("eigenvector_multi",
             [](const PyEigenSolver& S, std::size_t i, PyMultiForm& re, std::optional<PyMultiForm> im) {
                 S.s->eigenvector(i, *re.p, im ? im->p.get() : nullptr);
             });

    py::class_<PyNlProblem>(m, "NonlinearProblem")
        .def_static("from_composed", [](const PyComposed& F, const PyMultiForm& b) {
            return PyNlProblem{NonlinearProblem::create(F.p, *b.p)};
        })
        .def_static("from_composed_single", [](const PyComposed& F, const PyForm& b) {
            return PyNlProblem{NonlinearProblem::create(F.p, *b.p)};
        })
        .def_static("from_nonlinear", [](const PyNonlinear& F, const PyMultiForm& b) {
            return PyNlProblem{NonlinearProblem::create(F.p, *b.p)};
        })
        .def_static("from_nonlinear_single", [](const PyNonlinear& F, const PyForm& b) {
            return PyNlProblem{NonlinearProblem::create(F.p, *b.p)};
        })
        .def("rhs", [](const PyNlProblem& P) { return PyMultiForm{std::shared_ptr<MultiForm>(P.p, &P.p->rhs())}; })
        .def("domain", [](const PyNlProblem& P) { return PyMultiSpace{P.p->domain()}; })
        .def("range", [](const PyNlProblem& P) { return PyMultiSpace{P.p->range()}; })
        .def("set_coefficients", [](PyNlProblem& P, Scalar sigma, Scalar tau) { P.p->set_coefficients(sigma, tau); })
        .def("sigma", [](const PyNlProblem& P) { return P.p->sigma(); })
        .def("tau", [](const PyNlProblem& P) { return P.p->tau(); })
        .def("set_shift_operator", [](PyNlProblem& P, std::optional<PyOp> S) { P.p->set_shift_operator(S ? S->p : OpPtr{}); })
        .def("set_shift_operator_multi", [](PyNlProblem& P, const PyMultiOp& S) { P.p->set_shift_operator(S.p); })
        .def("set_jacobian", [](PyNlProblem& P, const std::string& mode) { P.p->set_jacobian(jacobian_mode(mode)); })
        .def("jacobian_mode", [](const PyNlProblem& P) { return jacobian_mode_name(P.p->jacobian_mode()); })
        .def("resolved_jacobian_mode", [](const PyNlProblem& P) { return jacobian_mode_name(P.p->resolved_jacobian_mode()); })
        .def("set_preconditioner", [](PyNlProblem& P, std::optional<PyOp> A) { P.p->set_preconditioner(A ? A->p : OpPtr{}); })
        .def("set_preconditioner_multi", [](PyNlProblem& P, const PyMultiOp& A) { P.p->set_preconditioner(A.p); })
        .def("set_null_space", [](PyNlProblem& P, const PyNullSpace& N, const PyNullSpace& T) { P.p->set_null_space(N.n, T.n); })
        // build(x: MultiForm handle) returns a MultiOperator handle or a LinearOperator.
        .def("set_preconditioner_builder", [](PyNlProblem& P, const py::object& build) {
            if (build.is_none()) {
                P.p->set_preconditioner_builder(NonlinearProblem::PreconditionerBuilder{});
                return;
            }
            auto f = std::make_shared<PyCallable>(build);
            P.p->set_preconditioner_builder(
                [f, W = P.p->domain(), R = P.p->range()](const MultiForm& x) -> MultiOpPtr {
                    py::gil_scoped_acquire gil;
                    // The solver's point, held by reference like a Jacobian's.
                    std::shared_ptr<MultiForm> px(const_cast<MultiForm*>(&x), [](MultiForm*) {});
                    return python_multi(f->f(PyMultiForm{px}), W, R);
                });
        })
        // build(J: MultiOperator handle) returns a LinearOperator.
        .def("set_schur_preconditioner", [](PyNlProblem& P, const py::object& build) {
            if (build.is_none()) {
                P.p->set_schur_preconditioner(NonlinearProblem::SchurBuilder{});
                return;
            }
            auto f = std::make_shared<PyCallable>(build);
            P.p->set_schur_preconditioner([f](const MultiOpPtr& J) -> OpPtr {
                py::gil_scoped_acquire gil;
                const py::object r = f->f(PyMultiOp{J});
                return r.is_none() ? OpPtr{} : python_linear(r);
            });
        })
        .def("residual", [](const PyNlProblem& P, const PyMultiForm& x, PyMultiForm& r) { P.p->residual(*x.p, *r.p); })
        .def("jacobian", [](const PyNlProblem& P, const PyMultiForm& x, const std::string& kind) {
            return keep(P.p->jacobian(*x.p, linearization(kind)), {multi_ref(x)});
        });

    py::class_<PyNlSolver>(m, "NonlinearSolver")
        .def(py::init([](const py::object& comm, const std::string& prefix, Real rtol, Real atol, Real stol, PetscInt max_it,
                         Real linear_rtol, bool throw_on_divergence, bool essential_conditions, const std::string& mat_type,
                         const std::vector<std::vector<std::string>>& field_splits, int anderson_depth,
                         Real anderson_damping, int anderson_delay, bool anderson_finish, const py::object& anderson_weights,
                         const py::object& anderson_admissible) {
            NonlinearSolverOptions o;
            o.field_splits = field_splits;
            o.anderson.depth = anderson_depth;
            o.anderson.damping = anderson_damping;
            o.anderson.delay = anderson_delay;
            o.anderson.finish_with_update = anderson_finish;
            if (!anderson_weights.is_none()) o.anderson.weights = anderson_weights.cast<const PyMultiForm&>().p;
            if (!anderson_admissible.is_none()) {
                auto f = std::make_shared<PyCallable>(anderson_admissible);
                o.anderson.admissible = [f](const MultiForm& x) {
                    py::gil_scoped_acquire gil;
                    auto view = std::make_shared<MultiForm>(MultiForm::view_of(x.space_ptr(), x.global_vec()));
                    return f->f(PyMultiForm{view}).cast<bool>();
                };
            }
            o.prefix = prefix;
            o.rtol = rtol;
            o.atol = atol;
            o.stol = stol;
            o.max_it = max_it;
            o.linear_rtol = linear_rtol;
            o.throw_on_divergence = throw_on_divergence;
            o.essential_conditions = essential_conditions;
            o.mat_type = mat_type;
            return PyNlSolver{std::make_shared<NonlinearSolver>(as_comm(comm), o)};
        }))
        .def(
            "set_problem",
            [](PyNlSolver& S, const PyNlProblem& P, py::object point) {
                if (point.is_none()) S.s->set_problem(P.p);
                else if (py::isinstance<PyMultiForm>(point)) S.s->set_problem(P.p, *point.cast<PyMultiForm&>().p);
                else S.s->set_problem(P.p, *point.cast<PyForm&>().p);
            },
            py::arg("problem"), py::arg("point") = py::none(),
            "Set the problem; the first Jacobian matrices are assembled at point (a Form or MultiForm of the "
            "domain), or at zero when it is None.")
        .def("snes", [](const PyNlSolver& S) -> py::object {
            SNES snes = S.s->snes();
            if (!snes) return py::none();
            return py::reinterpret_steal<py::object>(PyPetscSNES_New(snes));
        })
        .def("ksp", [](const PyNlSolver& S) -> py::object {
            KSP ksp = S.s->ksp();
            if (!ksp) return py::none();
            return py::reinterpret_steal<py::object>(PyPetscKSP_New(ksp));
        })
        .def("solve", [](PyNlSolver& S, PyForm& x) { return nonlinear_result(S.s->solve(*x.p)); })
        .def("solve_multi", [](PyNlSolver& S, PyMultiForm& x) { return nonlinear_result(S.s->solve(*x.p)); });

    py::class_<TopologicalPairing, std::shared_ptr<TopologicalPairing>>(m, "TopologicalPairing")
        .def(py::init([](const PySpace& s) { return std::const_pointer_cast<TopologicalPairing>(TopologicalPairing::create(s.p)); }))
        .def("pair", [](const TopologicalPairing& P, const PyForm& a, const PyForm& b) { return P(*a.p, *b.p); });
    py::class_<CrossPairing, std::shared_ptr<CrossPairing>>(m, "CrossPairing")
        .def(py::init([](const PySpace& s, int order) {
            return std::const_pointer_cast<CrossPairing>(CrossPairing::create(s.p, order));
        }))
        .def(py::init([](const PySpace& s, const py::dict& options) {
            return std::const_pointer_cast<CrossPairing>(CrossPairing::create(s.p, hodge_options(options)));
        }))
        .def("pair", [](const CrossPairing& P, const PyForm& a, const PyForm& b) { return P(*a.p, *b.p); })
        .def("matrix", [](const CrossPairing& P) { return PyOp{P.matrix()}; });
    py::class_<InnerProduct, std::shared_ptr<InnerProduct>>(m, "InnerProduct")
        .def(py::init([](const PySpace& s, const py::dict& sch) {
            return std::const_pointer_cast<InnerProduct>(InnerProduct::create(s.p, hodge_options(sch)));
        }))
        .def("inner", [](const InnerProduct& I, const PyForm& a, const PyForm& b) { return I(*a.p, *b.p); })
        .def("mass", [](const InnerProduct& I) { return PyOp{I.mass()}; })
        .def("riesz", [](const InnerProduct& I, const PyForm& c) { return new_form(I.riesz(*c.p)); })
        .def("riesz_into", [](const InnerProduct& I, const PyForm& c, PyForm& r) { I.riesz(*c.p, *r.p); });
    py::class_<BoundaryTopologicalPairing, std::shared_ptr<BoundaryTopologicalPairing>>(m, "BoundaryTopologicalPairing")
        .def(py::init([](const PySpace& s) {
            return std::const_pointer_cast<BoundaryTopologicalPairing>(BoundaryTopologicalPairing::create(s.p));
        }))
        .def("pair", [](const BoundaryTopologicalPairing& P, const PyForm& a, const PyForm& b) { return P(*a.p, *b.p); });
    py::class_<BoundaryInnerProduct, std::shared_ptr<BoundaryInnerProduct>>(m, "BoundaryInnerProduct")
        .def(py::init([](const PySpace& s, const py::dict& sch) {
            return std::const_pointer_cast<BoundaryInnerProduct>(BoundaryInnerProduct::create(s.p, hodge_options(sch)));
        }))
        .def("inner", [](const BoundaryInnerProduct& I, const PyForm& a, const PyForm& b) { return I(*a.p, *b.p); })
        .def("mass", [](const BoundaryInnerProduct& I) { return PyOp{I.mass()}; });
    m.def("BoundaryHodgeStar", [](const PySpace& s, const py::dict& sch) {
        return PyOp{BoundaryHodgeStar::create(s.p, hodge_options(sch))};
    });
    m.def("Trace", [](const PySpace& s) { return PyOp{Trace::create(s.p)}; });
    m.def("BoundaryExteriorDerivative", [](const PySpace& s) { return PyOp{BoundaryExteriorDerivative::create(s.p)}; });
    m.def("BoundaryMean", [](const PySpace& s) { return PyOp{BoundaryMean::create(s.p)}; });

    m.def(
        "ProxyReconstruction",
        [](const PySpace& s, const std::string& kind, const std::string& at, int order) {
            if (at != "cells" && at != "vertices") throw py::value_error("unknown proxy location " + at);
            return PyOp{ProxyReconstruction::create(s.p, field_kind_or_components(kind),
                                                    at == "cells" ? ProxyLocation::Cells : ProxyLocation::Vertices,
                                                    order)};
        },
        py::arg("domain"), py::arg("kind"), py::arg("at"), py::arg("order") = 2);

    m.def("VelocityGradient", [](const PySpace& xs, const PySpace& target, int order) {
        return PyOp{VelocityGradient::create(xs.p, target.p, order)};
    }, py::arg("xs"), py::arg("target"), py::arg("order") = 2);

    py::class_<PyCheckpoint>(m, "CheckpointFile")
        .def_static("available", &CheckpointFile::available)
        .def(py::init([](const std::string& path, const std::string& mode, const py::object& comm) {
            FileMode fm;
            if (mode == "r") fm = FileMode::Read;
            else if (mode == "w") fm = FileMode::Write;
            else if (mode == "a") fm = FileMode::Append;
            else throw py::value_error("mode must be 'r', 'w' or 'a', got '" + mode + "'");
            return PyCheckpoint{CheckpointFile::open(as_comm(comm), path, fm)};
        }))
        .def("close", [](PyCheckpoint& f) { f.p->close(); })
        .def("is_open", [](const PyCheckpoint& f) { return f.p->is_open(); })
        .def("path", [](const PyCheckpoint& f) { return f.p->path(); })
        .def("save_manifold", [](PyCheckpoint& f, const PyManifold& M, const std::string& name) { f.p->save(*M.p, name); })
        // (topology, geometry, manifold, straight_on_primal) handles of the loaded mesh.
        .def("load_manifold", [](PyCheckpoint& f, const std::string& name, const std::vector<PetscInt>& ranks,
                                 const py::object& map, const py::object& jacobian) {
            std::shared_ptr<const DiscreteManifold> M;
            if (map.is_none()) {
                M = f.p->load_manifold(name, ranks);
            } else {
                const int n = static_cast<int>(f.p->mesh_dimension(name));
                M = f.p->load_manifold(name, py_map_function(map, n, n, "the map"),
                                       py_map_function(jacobian, n, n * n, "the Jacobian"), ranks);
            }
            return py::make_tuple(PyTopology{M->topology().shared_from_this()},
                                  PyGeometry{M->geometry().shared_from_this()}, PyManifold{M},
                                  M->mapping() == GridMapping::straight_on_primal());
        }, py::arg("name"), py::arg("ranks"), py::arg("map") = py::none(), py::arg("jacobian") = py::none())
        .def("mesh_geometry", [](const PyCheckpoint& f, const std::string& name) { return f.p->mesh_geometry(name); })
        .def("mesh_dimension", [](const PyCheckpoint& f, const std::string& name) { return f.p->mesh_dimension(name); })
        .def("save_form", [](PyCheckpoint& f, const PyForm& u, const std::string& name, std::optional<Real> time) {
            if (time) f.p->save(*u.p, name, *time);
            else f.p->save(*u.p, name);
        })
        .def("begin_step", [](PyCheckpoint& f, Real t) { f.p->begin_step(t); })
        .def("end_step", [](PyCheckpoint& f) { f.p->end_step(); })
        .def("load", [](PyCheckpoint& f, const PySpace& s, const std::string& name, std::optional<int> step) {
            return PyForm{std::make_shared<Form>(f.p->load(s.p, name, step))};
        })
        .def("load_at_time", [](PyCheckpoint& f, const PySpace& s, const std::string& name, Real t) {
            return PyForm{std::make_shared<Form>(f.p->load_at_time(s.p, name, t))};
        })
        .def("truncate", [](PyCheckpoint& f, const std::string& name, int steps) { f.p->truncate(name, steps); })
        .def("manifolds", [](const PyCheckpoint& f) { return f.p->manifolds(); })
        .def("forms", [](const PyCheckpoint& f) { return f.p->forms(); })
        // (degree, orientation, bundle kind, bundle rank, fiber orientation).
        .def("form_type", [](const PyCheckpoint& f, const std::string& name) {
            const FormType t = f.p->form_type(name);
            const auto o = [](Orientation x) { return x == Orientation::Straight ? "straight" : "twisted"; };
            static const char* kinds[] = {"scalar", "trivial", "tangent", "cotangent", "custom"};
            return py::make_tuple(t.degree, o(t.orientation), kinds[static_cast<int>(t.bundle.kind())], t.bundle.rank(),
                                  o(t.bundle.fiber_orientation()));
        })
        .def("is_boundary_form", [](const PyCheckpoint& f, const std::string& name) { return f.p->is_boundary_form(name); })
        .def("mesh_of", [](const PyCheckpoint& f, const std::string& name) { return f.p->mesh_of(name); })
        .def("steps", [](const PyCheckpoint& f, const std::string& name) { return f.p->steps(name); })
        .def("times", [](const PyCheckpoint& f, const std::string& name) { return f.p->times(name); })
        .def("write_xdmf", [](const PyCheckpoint& f, const std::string& path) { f.p->write_xdmf(path); });
}
