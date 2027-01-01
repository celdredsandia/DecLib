/**
 * @file kernel_function.hpp
 * @brief A PointFunction from one template over the number type, which generated kernels contain as code.
 */
#pragma once

#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/kernel/call.hpp"
#include "declib/operators/point_function.hpp"

/// @cond
namespace declib_detail {
// Outside declib: GCC leaves out the namespaces around the function from the names it writes.
template <class K>
constexpr const char* signature()
{
    return __PRETTY_FUNCTION__;
}
} // namespace declib_detail
/// @endcond

namespace declib {

/**
 * @brief Numbers that the code of a KernelFunction reads: a tabulated curve.
 *
 * The object of the function holds a pointer to them, host() in the one that the host runs and device() in the one that
 * kernels get (the same address on host backends). Copies share the numbers.
 */
class KernelTable {
public:
    explicit KernelTable(const std::vector<Scalar>& values);
    [[nodiscard]] const Scalar* host() const noexcept;
    [[nodiscard]] const Scalar* device() const noexcept;
    [[nodiscard]] int size() const noexcept;

private:
    struct Data;
    std::shared_ptr<const Data> data_;
};

/// @brief The name of @p K in C++, as generated kernels write it. @p K must be in a named namespace.
template <class K>
[[nodiscard]] std::string kernel_type_name()
{
    // "... [with K = <name>]" (GCC), "... [K = <name>]" (Clang).
    const std::string s = declib_detail::signature<K>();
    const auto from = s.find("K = ") + 4;
    int depth = 0;
    auto to = from;
    for (; to < s.size(); ++to) {
        if (depth == 0 && (s[to] == ';' || s[to] == ']')) break;
        if (s[to] == '<' || s[to] == '(' || s[to] == '[') ++depth;
        if (s[to] == '>' || s[to] == ')' || s[to] == ']') --depth;
    }
    return s.substr(from, to - from);
}

/// @brief What a KernelFunction needs beside its object.
struct KernelFunctionOptions {
    std::vector<KernelHeader> headers; ///< PointCode::headers; without any the function has no code and is called
    std::string type;                  ///< PointCode::type, by default kernel_type_name()
    bool iterates = false;             ///< PointCode::iterates
    bool piecewise = false;            ///< PointFunction::piecewise()
    /// The message for the error that the code returned at the inputs @p x; by default its number.
    std::function<std::string(int error, const Scalar* x)> message;
    std::vector<KernelTable> tables; ///< the tables the object points into, kept as long as the function
};

/**
 * @brief The function of the type @p K (see PointCode), with exact first and second derivatives from dual numbers.
 *
 * @code
 * // pressure.hpp, embedded with declib_embed_kernel_headers()
 * struct Pressure {
 *     static constexpr int inputs = 2, outputs = 1;
 *     declib::Real gamma;
 *     template <class S>
 *     DECLIB_KERNEL_FUNCTION int operator()(const S* in, S* out) const
 *     {
 *         if (!(value(in[0]) > 0)) return 1;
 *         out[0] = (gamma - 1) * in[0] * in[1];
 *         return 0;
 *     }
 * };
 * @endcode
 *
 * A type whose operator takes `const Real* in, Real* out` only has values only: its derivatives throw.
 */
template <class K>
class KernelFunction final : public PointFunction {
    static_assert(std::is_trivially_copyable_v<K>, "the object is copied byte by byte into generated kernels");
    static_assert(K::inputs > 0 && K::outputs > 0);

public:
    KernelFunction(std::string name, const K& k, KernelFunctionOptions options)
        : KernelFunction(std::move(name), k, k, std::move(options))
    {
    }
    /// @brief With another object for the kernels: the one whose pointers are to KernelTable::device().
    KernelFunction(std::string name, const K& host, const K& device, KernelFunctionOptions options)
        : name_(std::move(name)), k_(host), options_(std::move(options))
    {
        code_.headers = options_.headers;
        code_.type = options_.type.empty() ? kernel_type_name<K>() : options_.type;
        code_.iterates = options_.iterates;
        code_.object.resize(sizeof(K));
        std::memcpy(code_.object.data(), &device, sizeof(K));
    }

    [[nodiscard]] int num_inputs() const noexcept override { return K::inputs; }
    [[nodiscard]] int num_outputs() const noexcept override { return K::outputs; }
    [[nodiscard]] std::string name() const override { return name_; }
    [[nodiscard]] bool piecewise() const noexcept override { return options_.piecewise; }
    [[nodiscard]] const PointCode* code() const noexcept override
    {
        return code_.headers.empty() ? nullptr : &code_;
    }

    void value(const Scalar* x, Scalar* y) const override { run<kernel::Mode::Value>(x, y); }
    void derivative(const Scalar* x, const Scalar* v, Scalar* y) const override
    {
        Scalar in[2 * K::inputs];
        for (int i = 0; i < K::inputs; ++i) {
            in[i] = x[i];
            in[K::inputs + i] = v[i];
        }
        run<kernel::Mode::Derivative>(in, y);
    }
    void second_derivative(const Scalar* x, const Scalar* v, const Scalar* w, Scalar* y) const override
    {
        Scalar in[3 * K::inputs];
        for (int i = 0; i < K::inputs; ++i) {
            in[i] = x[i];
            in[K::inputs + i] = v[i];
            in[2 * K::inputs + i] = w[i];
        }
        run<kernel::Mode::Second>(in, y);
    }
    void jacobian(const Scalar* x, Scalar* J) const override { run<kernel::Mode::Jacobian>(x, J); }
    void second_derivatives(const Scalar* x, const Scalar* v, Scalar* H) const override
    {
        Scalar in[2 * K::inputs];
        for (int i = 0; i < K::inputs; ++i) {
            in[i] = x[i];
            in[K::inputs + i] = v[i];
        }
        run<kernel::Mode::Hessian>(in, H);
    }

private:
    template <kernel::Mode mode>
    void run(const Scalar* x, Scalar* y) const
    {
        const int error = kernel::call<mode>(k_, x, y);
        if (error == 0) return;
        if (error == kernel::no_derivatives) throw Error(name_ + ": a function without derivatives");
        throw Error(options_.message ? options_.message(error, x) : "error " + std::to_string(error));
    }

    std::string name_;
    K k_;
    KernelFunctionOptions options_;
    PointCode code_;
};

} // namespace declib
