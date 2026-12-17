/**
 * @file pointwise.hpp
 * @brief Pointwise algebra and special functions on 0-forms and n-forms, and
 *        value-wise ones on forms of any degree.
 */
#pragma once

#include <memory>
#include <string>
#include <vector>
#include <utility>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/nonlinear_operator.hpp"

namespace declib {

/**
 * @brief Built-in functions of one argument for PointwiseMap.
 *
 * Domain errors are not checked: the logarithm of a negative value, for
 * example, gives NaN as in `std::log`. Abs is not differentiable at 0 and
 * uses the derivative from the right there (1). Sign and Step are the
 * derivatives of Abs and of \f$\max(x, 0)\f$, with the same choice at 0;
 * their own derivative is 0 (the derivative of the branch they take).
 */
enum class PointwiseFunction {
    Exp,  ///< \f$e^x\f$.
    Log,  ///< Natural logarithm.
    Sqrt, ///< \f$\sqrt{x}\f$.
    Sin,  ///< \f$\sin x\f$.
    Cos,  ///< \f$\cos x\f$.
    Tan,  ///< \f$\tan x\f$.
    Asin, ///< \f$\arcsin x\f$.
    Acos, ///< \f$\arccos x\f$.
    Atan, ///< \f$\arctan x\f$.
    Sinh, ///< \f$\sinh x\f$.
    Cosh, ///< \f$\cosh x\f$.
    Tanh, ///< \f$\tanh x\f$.
    Abs,  ///< \f$|x|\f$.
    Sign, ///< \f$\operatorname{sign} x\f$: 1 for \f$x \ge 0\f$, -1 otherwise.
    Step  ///< The step \f$H(x)\f$: 1 for \f$x \ge 0\f$, 0 otherwise.
};

/**
 * @brief Built-in operations of two arguments for PointwiseBinaryMap.
 *
 * Min and Max are not differentiable where the arguments are equal; there
 * the derivative goes to the first argument. Power is \f$a^b\f$; its
 * derivative with respect to \f$b\f$ is taken as 0 where \f$a = 0\f$.
 */
enum class PointwiseBinary {
    Add,      ///< \f$a + b\f$.
    Subtract, ///< \f$a - b\f$.
    Multiply, ///< \f$a b\f$.
    Divide,   ///< \f$a / b\f$.
    Power,    ///< \f$a^b\f$.
    Atan2,    ///< \f$\operatorname{atan2}(a, b)\f$, the angle of the point \f$(b, a)\f$.
    Min,      ///< \f$\min(a, b)\f$.
    Max       ///< \f$\max(a, b)\f$.
};

/// @cond INTERNAL
namespace detail {

// Device pointers to the owned values of up to three inputs and an output,
// held for the lifetime of the object. Any input may be null; the output
// may be one of the inputs.
class PointwiseArrays {
public:
    PointwiseArrays(Vec m, Vec x, Vec y, Vec out);
    ~PointwiseArrays();
    PointwiseArrays(const PointwiseArrays&) = delete;
    PointwiseArrays& operator=(const PointwiseArrays&) = delete;

    const Scalar* m = nullptr;
    const Scalar* x = nullptr;
    const Scalar* y = nullptr;
    Scalar* out = nullptr;
    PetscInt size = 0;

private:
    Vec vm_, vx_, vy_, vout_;
    Kokkos::View<const Scalar*, MemSpace> km_, kx_, ky_;
    Kokkos::View<Scalar*, MemSpace> kout_;
};

// The evaluation of a pointwise map: out = m f(x / m) (value) or
// out = f'(x / m) (derivative), m = 1 where null.
class PointwiseKernel {
public:
    virtual ~PointwiseKernel() = default;
    virtual void run(Vec m, Vec x, Vec out, bool derivative) const = 0;
};

// The same for two arguments: which = 0 for the value m g(x/m, y/m),
// 1 and 2 for the partial derivatives g_a and g_b at (x/m, y/m).
class PointwiseBinaryKernel {
public:
    virtual ~PointwiseBinaryKernel() = default;
    virtual void run(Vec m, Vec x, Vec y, Vec out, int which) const = 0;
};

template <class F, class DF>
void pointwise_unary_loop(const PointwiseArrays& a, F f, DF df, bool derivative)
{
    const Scalar* m = a.m;
    const Scalar* x = a.x;
    Scalar* out = a.out;
    const Kokkos::RangePolicy<ExecSpace> policy(0, a.size);
    if (derivative)
        Kokkos::parallel_for(
            "declib::pointwise_derivative", policy, KOKKOS_LAMBDA(PetscInt i) {
                const Scalar s = m ? m[i] : Scalar(1);
                out[i] = df(x[i] / s);
            });
    else
        Kokkos::parallel_for(
            "declib::pointwise", policy, KOKKOS_LAMBDA(PetscInt i) {
                const Scalar s = m ? m[i] : Scalar(1);
                out[i] = s * f(x[i] / s);
            });
    Kokkos::fence();
}

template <class G, class GA, class GB>
void pointwise_binary_loop(const PointwiseArrays& a, G g, GA ga, GB gb, int which)
{
    const Scalar* m = a.m;
    const Scalar* x = a.x;
    const Scalar* y = a.y;
    Scalar* out = a.out;
    const Kokkos::RangePolicy<ExecSpace> policy(0, a.size);
    if (which == 0)
        Kokkos::parallel_for(
            "declib::pointwise_binary", policy, KOKKOS_LAMBDA(PetscInt i) {
                const Scalar s = m ? m[i] : Scalar(1);
                out[i] = s * g(x[i] / s, y[i] / s);
            });
    else if (which == 1)
        Kokkos::parallel_for(
            "declib::pointwise_binary_da", policy, KOKKOS_LAMBDA(PetscInt i) {
                const Scalar s = m ? m[i] : Scalar(1);
                out[i] = ga(x[i] / s, y[i] / s);
            });
    else
        Kokkos::parallel_for(
            "declib::pointwise_binary_db", policy, KOKKOS_LAMBDA(PetscInt i) {
                const Scalar s = m ? m[i] : Scalar(1);
                out[i] = gb(x[i] / s, y[i] / s);
            });
    Kokkos::fence();
}

template <class F, class DF>
class UnaryKernel final : public PointwiseKernel {
public:
    UnaryKernel(F f, DF df) : f_(std::move(f)), df_(std::move(df)) {}
    void run(Vec m, Vec x, Vec out, bool derivative) const override
    {
        const PointwiseArrays a(m, x, nullptr, out);
        pointwise_unary_loop(a, f_, df_, derivative);
    }

private:
    F f_;
    DF df_;
};

template <class G, class GA, class GB>
class BinaryKernel final : public PointwiseBinaryKernel {
public:
    BinaryKernel(G g, GA ga, GB gb) : g_(std::move(g)), ga_(std::move(ga)), gb_(std::move(gb)) {}
    void run(Vec m, Vec x, Vec y, Vec out, int which) const override
    {
        const PointwiseArrays a(m, x, y, out);
        pointwise_binary_loop(a, g_, ga_, gb_, which);
    }

private:
    G g_;
    GA ga_;
    GB gb_;
};

/// One instruction of a fused chain of pointwise operations (see FusedKernel).
struct FusedInstruction {
    enum Op : int {
        Leaf,     ///< r[dst] = x_code / m
        Unary,    ///< r[dst] = f_code(r[a]) (PointwiseFunction)
        Power,    ///< r[dst] = r[a]^c
        Binary,   ///< r[dst] = g_code(r[a], r[b]) (PointwiseBinary)
        Scale,    ///< r[dst] = c r[a]
        AddScaled ///< r[dst] = r[dst] + c r[a]
    };
    int op = Leaf;
    int code = 0;
    int dst = 0, a = 0, b = 0;
    Scalar c = 0;
};

inline constexpr int fused_max_leaves = 8;
inline constexpr int fused_max_instructions = 48;
inline constexpr int fused_max_registers = 16;

// A chain of built-in pointwise operations and linear combinations
// evaluated by one kernel: out = m t(x_0 / m, ..., x_{L-1} / m), and the
// diagonal partial derivatives d t / d x_k by forward-mode differentiation.
// A chain of linear combinations only is evaluated on the coefficients
// (m = 1): the same values, exactly the unfused sums, on every geometry.
class FusedKernel {
public:
    // on_values: the chain acts on the values (m = 1) on any space, see
    // PointwiseMap::on_values().
    FusedKernel(SpacePtr space, std::vector<FusedInstruction> tape, int leaves, int registers, int result,
                std::string name, bool on_values = false);
    // which < 0: the value; which = k: the derivative with respect to leaf k.
    void run(const std::vector<Vec>& leaves, Vec out, int which) const;
    [[nodiscard]] int leaves() const noexcept { return leaves_; }
    [[nodiscard]] const SpacePtr& space() const noexcept { return space_; }
    [[nodiscard]] const std::vector<FusedInstruction>& tape() const noexcept { return tape_; }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    [[nodiscard]] int result() const noexcept { return result_; }
    [[nodiscard]] bool on_values() const noexcept { return on_values_; }

private:
    SpacePtr space_;
    Vec measures_ = nullptr; // kept by space_; null for 0-forms
    bool on_values_ = false;
    std::vector<FusedInstruction> tape_;
    int leaves_, registers_, result_;
    std::string name_;
};

} // namespace detail
/// @endcond

/**
 * @brief A function applied to every value of a 0-form or every density of
 *        an n-form: \f$F(x)_i = f(x_i)\f$ or \f$F(x)_i = |\sigma_i|\, f(x_i / |\sigma_i|)\f$.
 *
 * A pointwise value is meaningful only where a cochain value is a point
 * value or a density. On 0-forms (primal or dual) \f$f\f$ acts on the
 * values; on \f$n\f$-forms it acts on the densities \f$x_i / |\sigma_i|\f$
 * (cell_measures()) and the result is multiplied back by \f$|\sigma_i|\f$,
 * so that the de Rham map of a constant \f$c\f$ goes to that of \f$f(c)\f$
 * on both. Vector-valued forms act componentwise. Other degrees and
 * boundary spaces throw TypeError.
 *
 * The domain and the range are the same space. The map acts on the owned
 * values only: the output has no natural boundary data and no exterior
 * values, and the input's are ignored.
 *
 * **Jacobian.** The diagonal operator \f$\operatorname{diag}(f'(x_i /
 * |\sigma_i|))\f$ (the density scaling cancels): exact, `is_diagonal()`, its
 * own transpose, and assembled as a diagonal matrix. jacobian() holds @p x
 * by reference and follows later changes of it.
 *
 * **Own functions.** create(space, f, df, name) takes any pair of functors
 * callable in Kokkos kernels (`KOKKOS_LAMBDA` or a struct with a
 * `KOKKOS_INLINE_FUNCTION` call operator), the function and its derivative.
 *
 * **Value-wise maps.** on_values() and power_on_values() make the map
 * \f$F(x)_i = f(x_i)\f$ on the coefficients of a form of any degree, on
 * the domain or on a boundary: no cell measures, no degree check. A
 * coefficient of a k-form for \f$0 < k < n\f$ is an integral over a
 * k-cell, not a point value, so such a map is not a function of the
 * represented field: it is the algebra of a scheme that weights its
 * cochains one value at a time (a temperature averaged to edges, a
 * conductivity per face), written as operators so that the scheme can be
 * a graph (Expr). The functions of the ``valuewise`` namespace build them.
 *
 * @code
 * auto F = PointwiseMap::create(V, PointwiseFunction::Exp);
 * Form y = (*F)(x);                  // exp of the values (or densities) of x
 * auto G = PointwiseMap::create(V,
 *     KOKKOS_LAMBDA(Scalar u) { return u * u * u; },
 *     KOKKOS_LAMBDA(Scalar u) { return 3 * u * u; }, "cube");
 * @endcode
 */
class PointwiseMap final : public NonlinearOperator {
public:
    /// @brief A built-in function on @p space.
    [[nodiscard]] static std::shared_ptr<const PointwiseMap> create(SpacePtr space, PointwiseFunction f);

    /// @brief \f$x \mapsto x^p\f$ on @p space; its derivative is \f$p x^{p-1}\f$.
    [[nodiscard]] static std::shared_ptr<const PointwiseMap> power(SpacePtr space, Real p);

    /// @brief The built-in function @p f of the values of a form of any degree: \f$F(x)_i = f(x_i)\f$.
    [[nodiscard]] static std::shared_ptr<const PointwiseMap> on_values(SpacePtr space, PointwiseFunction f);

    /// @brief \f$x_i \mapsto x_i^p\f$ on the values of a form of any degree.
    [[nodiscard]] static std::shared_ptr<const PointwiseMap> power_on_values(SpacePtr space, Real p);

    /**
     * @brief The function @p f, with derivative @p df, on @p space.
     *
     * Both take and return a Scalar and must be callable in Kokkos kernels.
     */
    template <class F, class DF>
    [[nodiscard]] static std::shared_ptr<const PointwiseMap> create(SpacePtr space, F f, DF df,
                                                                    std::string name = "pointwise")
    {
        return from_kernel(std::move(space),
                           std::make_shared<const detail::UnaryKernel<F, DF>>(std::move(f), std::move(df)),
                           std::move(name));
    }

    /**
     * @brief The function @p f, with derivative @p df, of the values of a form of any degree:
     *        \f$F(x)_i = f(x_i)\f$ (as on_values() of a built-in function).
     *
     * Both must be callable in Kokkos kernels. In a composed operator the
     * derivative of this node is exact, but the derivative of that derivative
     * is not known: give f'' with the overload below for exact Jacobians of
     * gradients.
     */
    template <class F, class DF>
    [[nodiscard]] static std::shared_ptr<const PointwiseMap> on_values(SpacePtr space, F f, DF df,
                                                                       std::string name = "pointwise")
    {
        return from_kernel(std::move(space),
                           std::make_shared<const detail::UnaryKernel<F, DF>>(std::move(f), std::move(df)),
                           std::move(name), true);
    }

    /**
     * @brief The same with the second derivative @p d2f: the derivative of
     *        the node is then the value-wise map (f', f''), so composed
     *        operators differentiate the node twice exactly.
     */
    template <class F, class DF, class D2F>
    [[nodiscard]] static std::shared_ptr<const PointwiseMap> on_values(SpacePtr space, F f, DF df, D2F d2f,
                                                                       std::string name)
    {
        auto derivative = from_kernel(space, std::make_shared<const detail::UnaryKernel<DF, D2F>>(df, std::move(d2f)),
                                      name + "'", true);
        return from_kernel(std::move(space),
                           std::make_shared<const detail::UnaryKernel<F, DF>>(std::move(f), std::move(df)),
                           std::move(name), true, std::move(derivative));
    }

    /// @cond INTERNAL
    [[nodiscard]] static std::shared_ptr<const PointwiseMap>
    from_kernel(SpacePtr space, std::shared_ptr<const detail::PointwiseKernel> kernel, std::string name,
                bool on_values = false, std::shared_ptr<const PointwiseMap> derivative = nullptr);
    /// @endcond

    /// @brief The value-wise map of f' given with f'' (the second on_values() overload), else null.
    [[nodiscard]] const std::shared_ptr<const PointwiseMap>& derivative_map() const noexcept { return derivative_; }

    [[nodiscard]] const SpacePtr& domain() const noexcept override { return space_; }
    [[nodiscard]] const SpacePtr& range() const noexcept override { return space_; }
    void apply(const Form& x, Form& y) const override;

    /// @brief The diagonal Jacobian at @p x (held by reference).
    [[nodiscard]] OpPtr jacobian(const Form& x) const override;

    /// @brief \f$y = \operatorname{diag}(f') v\f$ without building an operator.
    void apply_jacobian(const Form& x, const Form& v, Form& y) const override;

    /// @brief \f$z = \operatorname{diag}(f') w\f$, the Jacobian being symmetric.
    void apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const override;

    /**
     * @brief The quality of the derivatives of order @p order.
     *
     * Every order of PointwiseFunction::Abs, PointwiseFunction::Sign and
     * PointwiseFunction::Step is DerivativeQuality::Piecewise (the
     * derivatives of the branch they take: sign, then 0). The other
     * built-in functions and power() are DerivativeQuality::Exact at every
     * order: their derivatives are again built-in maps. A custom map is
     * exact at order 1 and has the quality of order - 1 of
     * derivative_map() above, DerivativeQuality::None without one.
     */
    [[nodiscard]] DerivativeQuality differentiability(int order = 1) const noexcept override;

    /// @brief True when differentiability() of order 2 is DerivativeQuality::Exact or DerivativeQuality::Piecewise.
    [[nodiscard]] bool has_second_derivative() const noexcept override;

    /**
     * @brief \f$y = f''(x)\, v_1 v_2\f$ (densities on \f$n\f$-forms), from the
     *        derivative expressions of the map (see tangent()).
     * @throws TypeError when has_second_derivative() is false.
     */
    void apply_second_derivative(const Form& x, const Form& v1, const Form& v2, Form& y) const override;

    /// @brief \f$z = f''(x)\, v w\f$, the second derivative being symmetric.
    void apply_second_derivative_transpose(const Form& x, const Form& v, const Form& w, Form& z) const override;

    /**
     * @brief The diagonal of the Jacobian at @p x: \f$d_i = f'(x_i)\f$ or
     *        \f$f'(x_i / |\sigma_i|)\f$, written into @p d (a form of the same space).
     */
    void derivative(const Form& x, Form& d) const;

    [[nodiscard]] std::string name() const override { return name_; }

    /// @brief True for a value-wise map (on_values(), power_on_values()): no cell measures, any degree.
    [[nodiscard]] bool is_on_values() const noexcept { return values_; }

    /// @cond INTERNAL
    // The built-in function (PointwiseFunction), -2 for power(), -1 for a
    // custom functor; composed operators fuse built-in maps into one kernel.
    [[nodiscard]] int builtin() const noexcept { return builtin_; }
    [[nodiscard]] Real exponent() const noexcept { return exponent_; }
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    PointwiseMap(SpacePtr space, std::shared_ptr<const detail::PointwiseKernel> kernel, std::string name,
                 bool on_values);

    int builtin_ = -1;
    bool values_ = false;
    Real exponent_ = 0;
    SpacePtr space_;
    Vec measures_ = nullptr; // kept by space_; null for 0-forms
    std::shared_ptr<const detail::PointwiseKernel> kernel_;
    std::string name_;
    std::shared_ptr<const PointwiseMap> derivative_;
    mutable std::shared_ptr<const ComposedOperator> graph_; // x -> f(x), for the second derivatives
};

/**
 * @brief An operation of two forms of the same space, applied pointwise:
 *        \f$z_i = g(x_i, y_i)\f$ on 0-forms,
 *        \f$z_i = |\sigma_i|\, g(x_i / |\sigma_i|, y_i / |\sigma_i|)\f$ on n-forms.
 *
 * The forms it accepts, and the treatment of boundary data, are those of
 * PointwiseMap; on_values() makes the value-wise operation
 * \f$z_i = g(x_i, y_i)\f$ on forms of any degree. jacobian(argument, x, y) is the diagonal partial derivative
 * with respect to one argument (\f$g_a\f$ or \f$g_b\f$ at the values or
 * densities); both are exact. They hold @p x and @p y by reference.
 */
class PointwiseBinaryMap : public std::enable_shared_from_this<PointwiseBinaryMap> {
public:
    /// @brief A built-in operation on @p space.
    [[nodiscard]] static std::shared_ptr<const PointwiseBinaryMap> create(SpacePtr space, PointwiseBinary op);

    /// @brief The built-in operation @p op of the values of forms of any degree: \f$z_i = g(x_i, y_i)\f$.
    [[nodiscard]] static std::shared_ptr<const PointwiseBinaryMap> on_values(SpacePtr space, PointwiseBinary op);

    /**
     * @brief The operation @p g, with partial derivatives @p ga and @p gb, on @p space.
     *
     * All three take two Scalars, return a Scalar and must be callable in
     * Kokkos kernels.
     */
    template <class G, class GA, class GB>
    [[nodiscard]] static std::shared_ptr<const PointwiseBinaryMap> create(SpacePtr space, G g, GA ga, GB gb,
                                                                          std::string name = "pointwise")
    {
        return from_kernel(std::move(space),
                           std::make_shared<const detail::BinaryKernel<G, GA, GB>>(std::move(g), std::move(ga),
                                                                                   std::move(gb)),
                           std::move(name));
    }

    /// @cond INTERNAL
    [[nodiscard]] static std::shared_ptr<const PointwiseBinaryMap>
    from_kernel(SpacePtr space, std::shared_ptr<const detail::PointwiseBinaryKernel> kernel, std::string name,
                bool on_values = false);
    /// @endcond

    /// @brief The space of both arguments and of the result.
    [[nodiscard]] const SpacePtr& space() const noexcept { return space_; }

    /// @brief \f$z = g(x, y)\f$. @p z may be @p x or @p y.
    void apply(const Form& x, const Form& y, Form& z) const;

    /// @brief \f$g(x, y)\f$ as a new form.
    [[nodiscard]] Form operator()(const Form& x, const Form& y) const;

    /**
     * @brief The partial derivative with respect to argument @p argument
     *        (0 for \f$x\f$, 1 for \f$y\f$) at \f$(x, y)\f$, a diagonal operator.
     */
    [[nodiscard]] OpPtr jacobian(int argument, const Form& x, const Form& y) const;

    /// @brief The diagonal of jacobian(argument, x, y), written into @p d.
    void derivative(int argument, const Form& x, const Form& y, Form& d) const;

    /// @brief Name used in error messages.
    [[nodiscard]] const std::string& name() const noexcept { return name_; }

    /// @brief True for a value-wise operation (on_values()).
    [[nodiscard]] bool is_on_values() const noexcept { return values_; }

private:
    PointwiseBinaryMap(SpacePtr space, std::shared_ptr<const detail::PointwiseBinaryKernel> kernel,
                       std::string name, bool on_values);
    void check(const Form& f, const char* what) const;

    SpacePtr space_;
    Vec measures_ = nullptr; // kept by space_; null for 0-forms
    bool values_ = false;
    std::shared_ptr<const detail::PointwiseBinaryKernel> kernel_;
    std::string name_;
};

/**
 * @brief Pointwise functions of forms.
 *
 * Each function returns a new form of the space of its argument; see
 * PointwiseMap for the forms they accept (0-forms and n-forms) and how
 * n-forms are read as densities. A Scalar argument stands for the de Rham
 * map of that constant (see constant()).
 */
namespace pointwise {

/// @brief The measure \f$|\sigma_i|\f$ of the cell of every value of an n-form (1 for a 0-form).
[[nodiscard]] Form cell_measures(SpacePtr space);

/// @brief The de Rham map of the constant @p c: \f$c\f$ on a 0-form, \f$c\,|\sigma_i|\f$ on an n-form.
[[nodiscard]] Form constant(SpacePtr space, Scalar c);

[[nodiscard]] Form exp(const Form& x);  ///< \f$e^x\f$.
[[nodiscard]] Form log(const Form& x);  ///< Natural logarithm.
[[nodiscard]] Form sqrt(const Form& x); ///< Square root.
[[nodiscard]] Form sin(const Form& x);  ///< Sine.
[[nodiscard]] Form cos(const Form& x);  ///< Cosine.
[[nodiscard]] Form tan(const Form& x);  ///< Tangent.
[[nodiscard]] Form asin(const Form& x); ///< Arcsine.
[[nodiscard]] Form acos(const Form& x); ///< Arccosine.
[[nodiscard]] Form atan(const Form& x); ///< Arctangent.
[[nodiscard]] Form sinh(const Form& x); ///< Hyperbolic sine.
[[nodiscard]] Form cosh(const Form& x); ///< Hyperbolic cosine.
[[nodiscard]] Form tanh(const Form& x); ///< Hyperbolic tangent.
[[nodiscard]] Form abs(const Form& x);  ///< Absolute value.
[[nodiscard]] Form sign(const Form& x); ///< Sign (1 at 0), see PointwiseFunction::Sign.
[[nodiscard]] Form step(const Form& x); ///< Step (1 at 0), see PointwiseFunction::Step.

[[nodiscard]] Form pow(const Form& x, Real p);        ///< \f$x^p\f$.
[[nodiscard]] Form pow(const Form& x, const Form& y); ///< \f$x^y\f$.
[[nodiscard]] Form pow(Scalar c, const Form& y);      ///< \f$c^y\f$.
[[nodiscard]] Form atan2(const Form& y, const Form& x); ///< \f$\operatorname{atan2}(y, x)\f$.
[[nodiscard]] Form min(const Form& x, const Form& y); ///< Pointwise minimum.
[[nodiscard]] Form min(const Form& x, Scalar c);      ///< Pointwise minimum with a constant.
[[nodiscard]] Form max(const Form& x, const Form& y); ///< Pointwise maximum.
[[nodiscard]] Form max(const Form& x, Scalar c);      ///< Pointwise maximum with a constant.

} // namespace pointwise

/**
 * @brief Value-wise functions of forms of any degree.
 *
 * Each function acts on the coefficients one at a time, \f$y_i = f(x_i)\f$
 * or \f$z_i = g(x_i, y_i)\f$, and returns a new form of the space of its
 * (first) argument, of any degree, on the domain or on a boundary: see
 * PointwiseMap::on_values(). On 0-forms they agree with the ``pointwise``
 * functions; on n-forms they do not (those act on densities). The Expr
 * overloads build graph nodes (see Expr).
 */
namespace valuewise {

/// @brief The form with the value @p c in every coefficient (ones() scaled by @p c).
[[nodiscard]] Form constant(SpacePtr space, Scalar c);

[[nodiscard]] Form exp(const Form& x);  ///< \f$e^{x_i}\f$.
[[nodiscard]] Form log(const Form& x);  ///< \f$\log x_i\f$.
[[nodiscard]] Form sqrt(const Form& x); ///< \f$\sqrt{x_i}\f$.
[[nodiscard]] Form sin(const Form& x);  ///< \f$\sin x_i\f$.
[[nodiscard]] Form cos(const Form& x);  ///< \f$\cos x_i\f$.
[[nodiscard]] Form tan(const Form& x);  ///< \f$\tan x_i\f$.
[[nodiscard]] Form asin(const Form& x); ///< \f$\arcsin x_i\f$.
[[nodiscard]] Form acos(const Form& x); ///< \f$\arccos x_i\f$.
[[nodiscard]] Form atan(const Form& x); ///< \f$\arctan x_i\f$.
[[nodiscard]] Form sinh(const Form& x); ///< \f$\sinh x_i\f$.
[[nodiscard]] Form cosh(const Form& x); ///< \f$\cosh x_i\f$.
[[nodiscard]] Form tanh(const Form& x); ///< \f$\tanh x_i\f$.
[[nodiscard]] Form abs(const Form& x);  ///< \f$|x_i|\f$.
[[nodiscard]] Form sign(const Form& x); ///< \f$\operatorname{sign} x_i\f$ (1 at 0).
[[nodiscard]] Form step(const Form& x); ///< \f$H(x_i)\f$ (1 at 0).

[[nodiscard]] Form pow(const Form& x, Real p);              ///< \f$x_i^p\f$.
[[nodiscard]] Form pow(const Form& x, const Form& y);       ///< \f$x_i^{y_i}\f$.
[[nodiscard]] Form multiply(const Form& x, const Form& y);  ///< \f$x_i y_i\f$.
[[nodiscard]] Form divide(const Form& x, const Form& y);    ///< \f$x_i / y_i\f$.
[[nodiscard]] Form divide(Scalar c, const Form& x);         ///< \f$c / x_i\f$.
[[nodiscard]] Form atan2(const Form& y, const Form& x);     ///< \f$\operatorname{atan2}(y_i, x_i)\f$.
[[nodiscard]] Form min(const Form& x, const Form& y);       ///< \f$\min(x_i, y_i)\f$.
[[nodiscard]] Form min(const Form& x, Scalar c);            ///< \f$\min(x_i, c)\f$.
[[nodiscard]] Form max(const Form& x, const Form& y);       ///< \f$\max(x_i, y_i)\f$.
[[nodiscard]] Form max(const Form& x, Scalar c);            ///< \f$\max(x_i, c)\f$.
[[nodiscard]] Form plus(const Form& x, Scalar c);           ///< \f$x_i + c\f$.

} // namespace valuewise

// Arithmetic on forms. Sums, differences, negation and multiples by a
// scalar are the vector operations of cochains and accept forms of any
// degree (of the same type for sums). Products and quotients of two forms,
// and sums with a scalar, are pointwise (PointwiseBinaryMap): they accept
// 0-forms and n-forms only, and a scalar stands for the de Rham map of that
// constant. Each operator returns a new form without boundary data.

/// @brief \f$x + y\f$, the cochain sum (any degree, same type).
[[nodiscard]] Form operator+(const Form& x, const Form& y);
/// @brief \f$x - y\f$, the cochain difference (any degree, same type).
[[nodiscard]] Form operator-(const Form& x, const Form& y);
/// @brief \f$-x\f$ (any degree).
[[nodiscard]] Form operator-(const Form& x);
/// @brief \f$a x\f$ (any degree).
[[nodiscard]] Form operator*(Scalar a, const Form& x);
/// @brief \f$a x\f$ (any degree).
[[nodiscard]] Form operator*(const Form& x, Scalar a);
/// @brief \f$x / a\f$ (any degree).
[[nodiscard]] Form operator/(const Form& x, Scalar a);
/// @brief The pointwise product (0-forms and n-forms; see PointwiseBinaryMap).
[[nodiscard]] Form operator*(const Form& x, const Form& y);
/// @brief The pointwise quotient (0-forms and n-forms; see PointwiseBinaryMap).
[[nodiscard]] Form operator/(const Form& x, const Form& y);
/**
 * @brief \f$x + c\f$ pointwise: adds @p c to the values of a 0-form and to
 *        the densities of an n-form (other degrees throw TypeError).
 */
[[nodiscard]] Form operator+(const Form& x, Scalar c);
/// @brief \f$c + x\f$ pointwise, as operator+(const Form&, Scalar).
[[nodiscard]] Form operator+(Scalar c, const Form& x);
/// @brief \f$x - c\f$ pointwise, as operator+(const Form&, Scalar).
[[nodiscard]] Form operator-(const Form& x, Scalar c);
/// @brief \f$c - x\f$ pointwise, as operator+(const Form&, Scalar).
[[nodiscard]] Form operator-(Scalar c, const Form& x);
/// @brief \f$c / x\f$ pointwise (0-forms and n-forms).
[[nodiscard]] Form operator/(Scalar c, const Form& x);

} // namespace declib
