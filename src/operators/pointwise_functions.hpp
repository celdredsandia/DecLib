// Internal: the built-in functions of PointwiseMap and PointwiseBinaryMap
// with their derivatives, shared by the pointwise kernels, the fused chains
// and the evaluator of the stencil representation (src/ir/), so that all of
// them compute the same values.
#pragma once

#include <Kokkos_Core.hpp>

#include "declib/core/types.hpp"
#include "declib/operators/pointwise.hpp"

namespace declib::detail::pointwise_functions {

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
DECLIB_UNARY(Sign, x >= Scalar(0) ? Scalar(1) : Scalar(-1), ((void)x, Scalar(0)))
DECLIB_UNARY(Step, x >= Scalar(0) ? Scalar(1) : Scalar(0), ((void)x, Scalar(0)))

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

// f(x) and f'(x) of the built-in function with code `code` (a PointwiseFunction).
KOKKOS_INLINE_FUNCTION void unary_eval(int code, Scalar x, Scalar& f, Scalar& df)
{
    switch (code) {
#define DECLIB_CASE(NAME)                                          \
    case static_cast<int>(PointwiseFunction::NAME):                \
        f = NAME##F{}(x);                                          \
        df = NAME##D{}(x);                                         \
        break;
        DECLIB_CASE(Exp)
        DECLIB_CASE(Log)
        DECLIB_CASE(Sqrt)
        DECLIB_CASE(Sin)
        DECLIB_CASE(Cos)
        DECLIB_CASE(Tan)
        DECLIB_CASE(Asin)
        DECLIB_CASE(Acos)
        DECLIB_CASE(Atan)
        DECLIB_CASE(Sinh)
        DECLIB_CASE(Cosh)
        DECLIB_CASE(Tanh)
        DECLIB_CASE(Abs)
        DECLIB_CASE(Sign)
        DECLIB_CASE(Step)
#undef DECLIB_CASE
    default: f = df = Scalar(0); break;
    }
}

KOKKOS_INLINE_FUNCTION void binary_eval(int code, Scalar a, Scalar b, Scalar& g, Scalar& ga, Scalar& gb)
{
    switch (code) {
#define DECLIB_CASE(ENUM, NAME)                                    \
    case static_cast<int>(PointwiseBinary::ENUM):                  \
        g = NAME##G_{}(a, b);                                      \
        ga = NAME##A_{}(a, b);                                     \
        gb = NAME##B_{}(a, b);                                     \
        break;
        DECLIB_CASE(Add, Add)
        DECLIB_CASE(Subtract, Sub)
        DECLIB_CASE(Multiply, Mul)
        DECLIB_CASE(Divide, Div)
        DECLIB_CASE(Power, Pow)
        DECLIB_CASE(Atan2, Atan2)
        DECLIB_CASE(Min, Min)
        DECLIB_CASE(Max, Max)
#undef DECLIB_CASE
    default: g = ga = gb = Scalar(0); break;
    }
}

} // namespace declib::detail::pointwise_functions
