#include "declib/operators/point_function.hpp"

#include <vector>

#include "declib/operators/kernel_function.hpp"
#include "detail/petsc.hpp"

namespace declib {

struct KernelTable::Data {
    Kokkos::View<Scalar*, Kokkos::HostSpace> host;
    Kokkos::View<Scalar*, MemSpace> device;
};

KernelTable::KernelTable(const std::vector<Scalar>& values)
{
    DECLIB_PETSC(PetscKokkosInitializeCheck());
    auto d = std::make_shared<Data>();
    d->host = Kokkos::View<Scalar*, Kokkos::HostSpace>("declib::table", values.size());
    for (std::size_t i = 0; i < values.size(); ++i) d->host(i) = values[i];
    d->device = Kokkos::create_mirror_view_and_copy(MemSpace(), d->host);
    data_ = std::move(d);
}

const Scalar* KernelTable::host() const noexcept { return data_->host.data(); }
const Scalar* KernelTable::device() const noexcept { return data_->device.data(); }
int KernelTable::size() const noexcept { return static_cast<int>(data_->host.extent(0)); }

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
