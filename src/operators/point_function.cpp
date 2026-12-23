#include "declib/operators/point_function.hpp"

#include <vector>

namespace declib {

void PointFunction::jacobian(const Scalar* x, Scalar* J) const
{
    const int n = num_inputs(), m = num_outputs();
    std::vector<Scalar> e(static_cast<std::size_t>(n), 0), y(static_cast<std::size_t>(m));
    for (int i = 0; i < n; ++i) {
        e[static_cast<std::size_t>(i)] = 1;
        derivative(x, e.data(), y.data());
        for (int o = 0; o < m; ++o) J[o * n + i] = y[static_cast<std::size_t>(o)];
        e[static_cast<std::size_t>(i)] = 0;
    }
}

void PointFunction::second_derivatives(const Scalar* x, const Scalar* v, Scalar* H) const
{
    const int n = num_inputs(), m = num_outputs();
    std::vector<Scalar> e(static_cast<std::size_t>(n), 0), y(static_cast<std::size_t>(m));
    for (int i = 0; i < n; ++i) {
        e[static_cast<std::size_t>(i)] = 1;
        second_derivative(x, v, e.data(), y.data());
        for (int o = 0; o < m; ++o) H[o * n + i] = y[static_cast<std::size_t>(o)];
        e[static_cast<std::size_t>(i)] = 0;
    }
}

} // namespace declib
