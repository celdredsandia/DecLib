#include <petscvec_kokkos.hpp>

#include "declib/operators/pointwise.hpp"

#include <utility>

#include "declib/core/error.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/hodge_star.hpp"
#include "detail/diagonal.hpp"
#include "detail/petsc.hpp"

namespace declib {

// ---------------------------------------------------------------- arrays

namespace detail {

PointwiseArrays::PointwiseArrays(Vec m, Vec x, Vec y, Vec out) : vm_(m), vx_(x), vy_(y), vout_(out)
{
    DECLIB_PETSC(VecGetLocalSize(out, &size));
    // The output may be one of the inputs: it is then opened once, read-write.
    DECLIB_PETSC(VecGetKokkosView(out, &kout_));
    this->out = kout_.data();
    if (m && m != out) {
        DECLIB_PETSC(VecGetKokkosView(m, &km_));
        this->m = km_.data();
    } else if (m) {
        this->m = this->out;
    }
    if (x && x != out) {
        DECLIB_PETSC(VecGetKokkosView(x, &kx_));
        this->x = kx_.data();
    } else if (x) {
        this->x = this->out;
    }
    if (y && y != out) {
        DECLIB_PETSC(VecGetKokkosView(y, &ky_));
        this->y = ky_.data();
    } else if (y) {
        this->y = this->out;
    }
}

PointwiseArrays::~PointwiseArrays()
{
    if (vy_ && vy_ != vout_) VecRestoreKokkosView(vy_, &ky_);
    if (vx_ && vx_ != vout_) VecRestoreKokkosView(vx_, &kx_);
    if (vm_ && vm_ != vout_) VecRestoreKokkosView(vm_, &km_);
    VecRestoreKokkosView(vout_, &kout_);
}

} // namespace detail

namespace {

// ---------------------------------------------------------------- built-in functions

#define DECLIB_UNARY(NAME, VALUE, DERIV)                                            \
    struct NAME##F {                                                               \
        KOKKOS_INLINE_FUNCTION Scalar operator()(Scalar x) const { return VALUE; } \
    };                                                                             \
    struct NAME##D {                                                               \
        KOKKOS_INLINE_FUNCTION Scalar operator()(Scalar x) const { return DERIV; } \
    };

DECLIB_UNARY(Exp, Kokkos::exp(x), Kokkos::exp(x))
DECLIB_UNARY(Log, Kokkos::log(x), Scalar(1) / x)
DECLIB_UNARY(Sqrt, Kokkos::sqrt(x), Scalar(0.5) / Kokkos::sqrt(x))
DECLIB_UNARY(Sin, Kokkos::sin(x), Kokkos::cos(x))
DECLIB_UNARY(Cos, Kokkos::cos(x), -Kokkos::sin(x))
DECLIB_UNARY(Tan, Kokkos::tan(x), Scalar(1) + Kokkos::tan(x) * Kokkos::tan(x))
DECLIB_UNARY(Asin, Kokkos::asin(x), Scalar(1) / Kokkos::sqrt(Scalar(1) - x * x))
DECLIB_UNARY(Acos, Kokkos::acos(x), Scalar(-1) / Kokkos::sqrt(Scalar(1) - x * x))
DECLIB_UNARY(Atan, Kokkos::atan(x), Scalar(1) / (Scalar(1) + x * x))
DECLIB_UNARY(Sinh, Kokkos::sinh(x), Kokkos::cosh(x))
DECLIB_UNARY(Cosh, Kokkos::cosh(x), Kokkos::sinh(x))
DECLIB_UNARY(Tanh, Kokkos::tanh(x), Scalar(1) - Kokkos::tanh(x) * Kokkos::tanh(x))
DECLIB_UNARY(Abs, Kokkos::abs(x), x >= Scalar(0) ? Scalar(1) : Scalar(-1))

#undef DECLIB_UNARY

struct PowF {
    Scalar p;
    KOKKOS_INLINE_FUNCTION Scalar operator()(Scalar x) const { return Kokkos::pow(x, p); }
};
struct PowD {
    Scalar p;
    KOKKOS_INLINE_FUNCTION Scalar operator()(Scalar x) const { return p * Kokkos::pow(x, p - Scalar(1)); }
};

#define DECLIB_BINARY(NAME, VALUE, DA, DB)                                                  \
    struct NAME##G_ {                                                                       \
        KOKKOS_INLINE_FUNCTION Scalar operator()(Scalar a, Scalar b) const { return VALUE; } \
    };                                                                                      \
    struct NAME##A_ {                                                                       \
        KOKKOS_INLINE_FUNCTION Scalar operator()(Scalar a, Scalar b) const { return DA; }    \
    };                                                                                      \
    struct NAME##B_ {                                                                       \
        KOKKOS_INLINE_FUNCTION Scalar operator()(Scalar a, Scalar b) const { return DB; }    \
    };

DECLIB_BINARY(Add, a + b, ((void)a, (void)b, Scalar(1)), ((void)a, (void)b, Scalar(1)))
DECLIB_BINARY(Sub, a - b, ((void)a, (void)b, Scalar(1)), ((void)a, (void)b, Scalar(-1)))
DECLIB_BINARY(Mul, a * b, ((void)a, b), ((void)b, a))
DECLIB_BINARY(Div, a / b, ((void)a, Scalar(1) / b), -a / (b * b))
DECLIB_BINARY(Pow, Kokkos::pow(a, b), b * Kokkos::pow(a, b - Scalar(1)),
              a == Scalar(0) ? Scalar(0) : Kokkos::pow(a, b) * Kokkos::log(a))
DECLIB_BINARY(Atan2, Kokkos::atan2(a, b), b / (a * a + b * b), -a / (a * a + b * b))
DECLIB_BINARY(Min, a <= b ? a : b, a <= b ? Scalar(1) : Scalar(0), a <= b ? Scalar(0) : Scalar(1))
DECLIB_BINARY(Max, a >= b ? a : b, a >= b ? Scalar(1) : Scalar(0), a >= b ? Scalar(0) : Scalar(1))

#undef DECLIB_BINARY

template <class F, class DF>
std::shared_ptr<const detail::PointwiseKernel> unary(F f = {}, DF df = {})
{
    return std::make_shared<const detail::UnaryKernel<F, DF>>(f, df);
}

template <class G, class GA, class GB>
std::shared_ptr<const detail::PointwiseBinaryKernel> binary()
{
    return std::make_shared<const detail::BinaryKernel<G, GA, GB>>(G{}, GA{}, GB{});
}

const char* function_name(PointwiseFunction f)
{
    switch (f) {
    case PointwiseFunction::Exp: return "exp";
    case PointwiseFunction::Log: return "log";
    case PointwiseFunction::Sqrt: return "sqrt";
    case PointwiseFunction::Sin: return "sin";
    case PointwiseFunction::Cos: return "cos";
    case PointwiseFunction::Tan: return "tan";
    case PointwiseFunction::Asin: return "asin";
    case PointwiseFunction::Acos: return "acos";
    case PointwiseFunction::Atan: return "atan";
    case PointwiseFunction::Sinh: return "sinh";
    case PointwiseFunction::Cosh: return "cosh";
    case PointwiseFunction::Tanh: return "tanh";
    case PointwiseFunction::Abs: return "abs";
    }
    return "pointwise";
}

const char* binary_name(PointwiseBinary op)
{
    switch (op) {
    case PointwiseBinary::Add: return "add";
    case PointwiseBinary::Subtract: return "subtract";
    case PointwiseBinary::Multiply: return "multiply";
    case PointwiseBinary::Divide: return "divide";
    case PointwiseBinary::Power: return "pow";
    case PointwiseBinary::Atan2: return "atan2";
    case PointwiseBinary::Min: return "min";
    case PointwiseBinary::Max: return "max";
    }
    return "pointwise";
}

// Checks that pointwise values make sense on V and returns its measures
// (null for 0-forms).
std::shared_ptr<const Form> measures_for(const SpacePtr& V, const std::string& who)
{
    if (!V) throw Error(who + ": null space");
    if (V->is_boundary()) throw TypeError(who + ": acts on forms of the domain, got a space on the boundary");
    const int k = V->type().degree;
    const int n = V->manifold().dimension();
    if (k != 0 && k != n)
        throw TypeError(who + ": pointwise values need 0-forms or " + std::to_string(n) + "-forms, got a " +
                        to_string(V->type()) + "; products of other degrees are wedge products");
    if (k == 0) return nullptr;
    return std::make_shared<const Form>(pointwise::cell_measures(V));
}

void require_space(const SpacePtr& V, const Form& f, const std::string& who, const char* what)
{
    if (!f.space().same_type_as(*V))
        throw TypeError(who + ": " + what + " is a " + to_string(f.type()) + ", expected a " + to_string(V->type()));
}

// ---------------------------------------------------------------- Jacobians

// diag(f'(x)), recomputed when x changes.
class UnaryJacobian final : public LinearOperator {
public:
    UnaryJacobian(std::shared_ptr<const PointwiseMap> F, const Form& x)
        : F_(std::move(F)), x_(&x), d_(F_->domain()->zeros())
    {
    }
    const SpacePtr& domain() const noexcept override { return F_->domain(); }
    const SpacePtr& range() const noexcept override { return F_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        refresh();
        DECLIB_PETSC(VecPointwiseMult(y.global_vec(), d_.global_vec(), x.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override { apply(y, x); }
    Mat assemble(MatType type) const override
    {
        refresh();
        return detail::assemble_diagonal(d_.global_vec(), type);
    }
    Mat assemble_transpose(MatType type) const override { return assemble(type); }
    bool is_diagonal() const noexcept override { return true; }
    std::string name() const override { return "D" + F_->name(); }

protected:
    PetscObjectState cache_key() const override { return x_->state(); }

private:
    void refresh() const
    {
        const PetscObjectState s = x_->state();
        if (fresh_ && s == state_) return;
        F_->derivative(*x_, d_);
        state_ = s;
        fresh_ = true;
    }
    std::shared_ptr<const PointwiseMap> F_;
    const Form* x_;
    mutable Form d_;
    mutable PetscObjectState state_ = 0;
    mutable bool fresh_ = false;
};

// diag(g_a(x, y)) or diag(g_b(x, y)), recomputed when x or y changes.
class BinaryJacobian final : public LinearOperator {
public:
    BinaryJacobian(std::shared_ptr<const PointwiseBinaryMap> G, int argument, const Form& x, const Form& y)
        : G_(std::move(G)), argument_(argument), x_(&x), y_(&y), d_(G_->space()->zeros())
    {
    }
    const SpacePtr& domain() const noexcept override { return G_->space(); }
    const SpacePtr& range() const noexcept override { return G_->space(); }
    void apply(const Form& x, Form& y) const override
    {
        refresh();
        DECLIB_PETSC(VecPointwiseMult(y.global_vec(), d_.global_vec(), x.global_vec()));
    }
    void apply_transpose(const Form& y, Form& x) const override { apply(y, x); }
    Mat assemble(MatType type) const override
    {
        refresh();
        return detail::assemble_diagonal(d_.global_vec(), type);
    }
    Mat assemble_transpose(MatType type) const override { return assemble(type); }
    bool is_diagonal() const noexcept override { return true; }
    std::string name() const override { return "D" + std::to_string(argument_) + " " + G_->name(); }

protected:
    PetscObjectState cache_key() const override { return x_->state() + y_->state(); }

private:
    void refresh() const
    {
        const PetscObjectState sx = x_->state(), sy = y_->state();
        if (fresh_ && sx == sx_ && sy == sy_) return;
        G_->derivative(argument_, *x_, *y_, d_);
        sx_ = sx;
        sy_ = sy;
        fresh_ = true;
    }
    std::shared_ptr<const PointwiseBinaryMap> G_;
    int argument_;
    const Form* x_;
    const Form* y_;
    mutable Form d_;
    mutable PetscObjectState sx_ = 0, sy_ = 0;
    mutable bool fresh_ = false;
};

Vec measure_vec(const std::shared_ptr<const Form>& m) { return m ? m->global_vec() : nullptr; }

} // namespace

// ---------------------------------------------------------------- PointwiseMap

PointwiseMap::PointwiseMap(SpacePtr space, std::shared_ptr<const detail::PointwiseKernel> kernel, std::string name)
    : space_(std::move(space)), kernel_(std::move(kernel)), name_(std::move(name))
{
    measures_ = measures_for(space_, "PointwiseMap(" + name_ + ")");
}

std::shared_ptr<const PointwiseMap> PointwiseMap::from_kernel(SpacePtr space,
                                                              std::shared_ptr<const detail::PointwiseKernel> kernel,
                                                              std::string name)
{
    if (!kernel) throw Error("PointwiseMap::create: null kernel");
    return std::shared_ptr<const PointwiseMap>(new PointwiseMap(std::move(space), std::move(kernel), std::move(name)));
}

std::shared_ptr<const PointwiseMap> PointwiseMap::create(SpacePtr space, PointwiseFunction f)
{
    std::shared_ptr<const detail::PointwiseKernel> k;
    switch (f) {
    case PointwiseFunction::Exp: k = unary<ExpF, ExpD>(); break;
    case PointwiseFunction::Log: k = unary<LogF, LogD>(); break;
    case PointwiseFunction::Sqrt: k = unary<SqrtF, SqrtD>(); break;
    case PointwiseFunction::Sin: k = unary<SinF, SinD>(); break;
    case PointwiseFunction::Cos: k = unary<CosF, CosD>(); break;
    case PointwiseFunction::Tan: k = unary<TanF, TanD>(); break;
    case PointwiseFunction::Asin: k = unary<AsinF, AsinD>(); break;
    case PointwiseFunction::Acos: k = unary<AcosF, AcosD>(); break;
    case PointwiseFunction::Atan: k = unary<AtanF, AtanD>(); break;
    case PointwiseFunction::Sinh: k = unary<SinhF, SinhD>(); break;
    case PointwiseFunction::Cosh: k = unary<CoshF, CoshD>(); break;
    case PointwiseFunction::Tanh: k = unary<TanhF, TanhD>(); break;
    case PointwiseFunction::Abs: k = unary<AbsF, AbsD>(); break;
    }
    if (!k) throw Error("PointwiseMap::create: unknown function");
    return from_kernel(std::move(space), std::move(k), function_name(f));
}

std::shared_ptr<const PointwiseMap> PointwiseMap::power(SpacePtr space, Real p)
{
    return from_kernel(std::move(space), unary<PowF, PowD>(PowF{p}, PowD{p}), "pow(" + std::to_string(p) + ")");
}

void PointwiseMap::apply(const Form& x, Form& y) const
{
    require_space(space_, x, name_, "input");
    require_space(space_, y, name_, "output");
    kernel_->run(measure_vec(measures_), x.global_vec(), y.global_vec(), false);
}

void PointwiseMap::derivative(const Form& x, Form& d) const
{
    require_space(space_, x, name_, "input");
    require_space(space_, d, name_, "output");
    kernel_->run(measure_vec(measures_), x.global_vec(), d.global_vec(), true);
}

OpPtr PointwiseMap::jacobian(const Form& x) const
{
    require_space(space_, x, name_, "input");
    return std::make_shared<const UnaryJacobian>(
        std::static_pointer_cast<const PointwiseMap>(shared_from_this()), x);
}

void PointwiseMap::apply_jacobian(const Form& x, const Form& v, Form& y) const
{
    require_space(space_, v, name_, "direction");
    Form d = space_->zeros();
    derivative(x, d);
    require_space(space_, y, name_, "output");
    DECLIB_PETSC(VecPointwiseMult(y.global_vec(), d.global_vec(), v.global_vec()));
}

void PointwiseMap::apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const
{
    apply_jacobian(x, w, z);
}

// ---------------------------------------------------------------- PointwiseBinaryMap

PointwiseBinaryMap::PointwiseBinaryMap(SpacePtr space, std::shared_ptr<const detail::PointwiseBinaryKernel> kernel,
                                       std::string name)
    : space_(std::move(space)), kernel_(std::move(kernel)), name_(std::move(name))
{
    measures_ = measures_for(space_, "PointwiseBinaryMap(" + name_ + ")");
}

std::shared_ptr<const PointwiseBinaryMap>
PointwiseBinaryMap::from_kernel(SpacePtr space, std::shared_ptr<const detail::PointwiseBinaryKernel> kernel,
                                std::string name)
{
    if (!kernel) throw Error("PointwiseBinaryMap::create: null kernel");
    return std::shared_ptr<const PointwiseBinaryMap>(
        new PointwiseBinaryMap(std::move(space), std::move(kernel), std::move(name)));
}

std::shared_ptr<const PointwiseBinaryMap> PointwiseBinaryMap::create(SpacePtr space, PointwiseBinary op)
{
    std::shared_ptr<const detail::PointwiseBinaryKernel> k;
    switch (op) {
    case PointwiseBinary::Add: k = binary<AddG_, AddA_, AddB_>(); break;
    case PointwiseBinary::Subtract: k = binary<SubG_, SubA_, SubB_>(); break;
    case PointwiseBinary::Multiply: k = binary<MulG_, MulA_, MulB_>(); break;
    case PointwiseBinary::Divide: k = binary<DivG_, DivA_, DivB_>(); break;
    case PointwiseBinary::Power: k = binary<PowG_, PowA_, PowB_>(); break;
    case PointwiseBinary::Atan2: k = binary<Atan2G_, Atan2A_, Atan2B_>(); break;
    case PointwiseBinary::Min: k = binary<MinG_, MinA_, MinB_>(); break;
    case PointwiseBinary::Max: k = binary<MaxG_, MaxA_, MaxB_>(); break;
    }
    if (!k) throw Error("PointwiseBinaryMap::create: unknown operation");
    return from_kernel(std::move(space), std::move(k), binary_name(op));
}

void PointwiseBinaryMap::check(const Form& f, const char* what) const { require_space(space_, f, name_, what); }

void PointwiseBinaryMap::apply(const Form& x, const Form& y, Form& z) const
{
    check(x, "first argument");
    check(y, "second argument");
    check(z, "output");
    kernel_->run(measure_vec(measures_), x.global_vec(), y.global_vec(), z.global_vec(), 0);
}

Form PointwiseBinaryMap::operator()(const Form& x, const Form& y) const
{
    Form z = space_->zeros();
    apply(x, y, z);
    return z;
}

void PointwiseBinaryMap::derivative(int argument, const Form& x, const Form& y, Form& d) const
{
    if (argument != 0 && argument != 1) throw Error(name_ + ": argument must be 0 or 1");
    check(x, "first argument");
    check(y, "second argument");
    check(d, "output");
    kernel_->run(measure_vec(measures_), x.global_vec(), y.global_vec(), d.global_vec(), argument + 1);
}

OpPtr PointwiseBinaryMap::jacobian(int argument, const Form& x, const Form& y) const
{
    if (argument != 0 && argument != 1) throw Error(name_ + ": argument must be 0 or 1");
    check(x, "first argument");
    check(y, "second argument");
    return std::make_shared<const BinaryJacobian>(shared_from_this(), argument, x, y);
}

// ---------------------------------------------------------------- free functions

namespace pointwise {

Form cell_measures(SpacePtr space)
{
    if (!space) throw Error("cell_measures: null space");
    if (space->is_boundary()) throw TypeError("cell_measures: acts on forms of the domain");
    const int k = space->type().degree;
    const int n = space->manifold().dimension();
    if (k == 0) {
        Form one = space->zeros();
        one.fill(1);
        return one;
    }
    if (k != n)
        throw TypeError("cell_measures: needs a 0-form or an " + std::to_string(n) + "-form space, got a " +
                        to_string(space->type()));
    // star_n maps the n-form to the 0-form on the partner vertices, and
    // star_0 back: (star_0 1)_i = |sigma_i| / |partner vertex| = |sigma_i|.
    const auto partner = HodgeStar::create(space)->range();
    const auto star0 = HodgeStar::create(partner);
    Form one = partner->zeros();
    one.fill(1);
    Form m = space->zeros();
    star0->apply(one, m);
    return m;
}

Form constant(SpacePtr space, Scalar c)
{
    Form m = cell_measures(std::move(space));
    m.scale(c);
    return m;
}

namespace {

Form unary_of(const Form& x, PointwiseFunction f) { return (*PointwiseMap::create(x.space_ptr(), f))(x); }

Form binary_of(const Form& x, const Form& y, PointwiseBinary op)
{
    return (*PointwiseBinaryMap::create(x.space_ptr(), op))(x, y);
}

} // namespace

Form exp(const Form& x) { return unary_of(x, PointwiseFunction::Exp); }
Form log(const Form& x) { return unary_of(x, PointwiseFunction::Log); }
Form sqrt(const Form& x) { return unary_of(x, PointwiseFunction::Sqrt); }
Form sin(const Form& x) { return unary_of(x, PointwiseFunction::Sin); }
Form cos(const Form& x) { return unary_of(x, PointwiseFunction::Cos); }
Form tan(const Form& x) { return unary_of(x, PointwiseFunction::Tan); }
Form asin(const Form& x) { return unary_of(x, PointwiseFunction::Asin); }
Form acos(const Form& x) { return unary_of(x, PointwiseFunction::Acos); }
Form atan(const Form& x) { return unary_of(x, PointwiseFunction::Atan); }
Form sinh(const Form& x) { return unary_of(x, PointwiseFunction::Sinh); }
Form cosh(const Form& x) { return unary_of(x, PointwiseFunction::Cosh); }
Form tanh(const Form& x) { return unary_of(x, PointwiseFunction::Tanh); }
Form abs(const Form& x) { return unary_of(x, PointwiseFunction::Abs); }

Form pow(const Form& x, Real p) { return (*PointwiseMap::power(x.space_ptr(), p))(x); }
Form pow(const Form& x, const Form& y) { return binary_of(x, y, PointwiseBinary::Power); }
Form pow(Scalar c, const Form& y) { return binary_of(constant(y.space_ptr(), c), y, PointwiseBinary::Power); }
Form atan2(const Form& y, const Form& x) { return binary_of(y, x, PointwiseBinary::Atan2); }
Form min(const Form& x, const Form& y) { return binary_of(x, y, PointwiseBinary::Min); }
Form min(const Form& x, Scalar c) { return binary_of(x, constant(x.space_ptr(), c), PointwiseBinary::Min); }
Form max(const Form& x, const Form& y) { return binary_of(x, y, PointwiseBinary::Max); }
Form max(const Form& x, Scalar c) { return binary_of(x, constant(x.space_ptr(), c), PointwiseBinary::Max); }

} // namespace pointwise

// ---------------------------------------------------------------- arithmetic

namespace {

// A new form of x's space holding x's owned values only.
Form values_of(const Form& x)
{
    Form y = x.space_ptr()->zeros();
    DECLIB_PETSC(VecCopy(x.global_vec(), y.global_vec()));
    return y;
}

} // namespace

Form operator+(const Form& x, const Form& y)
{
    if (!y.space().same_type_as(x.space()))
        throw TypeError("form sum: " + to_string(x.type()) + " + " + to_string(y.type()));
    Form z = values_of(x);
    z.axpy(1, y);
    return z;
}

Form operator-(const Form& x, const Form& y)
{
    if (!y.space().same_type_as(x.space()))
        throw TypeError("form difference: " + to_string(x.type()) + " - " + to_string(y.type()));
    Form z = values_of(x);
    z.axpy(-1, y);
    return z;
}

Form operator-(const Form& x) { return Scalar(-1) * x; }

Form operator*(Scalar a, const Form& x)
{
    Form z = values_of(x);
    z.scale(a);
    return z;
}

Form operator*(const Form& x, Scalar a) { return a * x; }

Form operator/(const Form& x, Scalar a) { return (Scalar(1) / a) * x; }

Form operator*(const Form& x, const Form& y)
{
    return (*PointwiseBinaryMap::create(x.space_ptr(), PointwiseBinary::Multiply))(x, y);
}

Form operator/(const Form& x, const Form& y)
{
    return (*PointwiseBinaryMap::create(x.space_ptr(), PointwiseBinary::Divide))(x, y);
}

Form operator+(const Form& x, Scalar c)
{
    // constant() rejects the degrees that have no pointwise values.
    Form z = pointwise::constant(x.space_ptr(), c);
    z.axpy(1, x);
    return z;
}

Form operator+(Scalar c, const Form& x) { return x + c; }

Form operator-(const Form& x, Scalar c) { return x + (-c); }

Form operator-(Scalar c, const Form& x) { return (-x) + c; }

Form operator/(Scalar c, const Form& x)
{
    return (*PointwiseBinaryMap::create(x.space_ptr(), PointwiseBinary::Divide))(pointwise::constant(x.space_ptr(), c),
                                                                                x);
}

} // namespace declib
