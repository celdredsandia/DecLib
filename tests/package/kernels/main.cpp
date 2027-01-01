// A program with a compiled composed operator, for the test
// declib_package_kernels (run_kernels.cmake). Run as `kernels_demo collect`
// it only evaluates (with DECLIB_KERNEL_COLLECT set, the operator writes the
// source of its kernels); run as `kernels_demo linked` it also requires that
// the kernels were linked into the program ahead of time. Either way the
// compiled evaluation must match the node-by-node one. The cube is a function
// of this program, whose code the kernels contain.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include <declib/declib.hpp>

#include "consumer_kernels.hpp"
#include "cube.hpp"

int main(int argc, char** argv)
{
    PetscCall(PetscInitialize(&argc, &argv, nullptr, nullptr));
    int status = 0;
    {
        using namespace declib;
        const bool linked = argc > 1 && std::strcmp(argv[1], "linked") == 0;
        auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, {.cells = {16, 12}});
        auto geom = stag::RectilinearGeometry<2>::create(topo, {.lengths = {1.0, 0.75}});
        auto M = DiscreteManifold::create(topo, geom);
        auto V0 = M->space(0, Orientation::Straight);
        auto V1 = M->space(1, Orientation::Straight);
        auto tV1 = M->space(1, Orientation::Twisted);
        OpPtr d0 = ExteriorDerivative::create(V0);
        OpPtr s1 = HodgeStar::create(V1);
        OpPtr d1 = ExteriorDerivative::create(tV1);
        OpPtr s0 = HodgeStar::create(V0);
        OpPtr s0i = inverse(s0);
        const Expr u = Expr::argument(V0, "u");
        const Expr lap = (*s0i)((*d1)((*s1)((*d0)(u))));
        KernelFunctionOptions options;
        options.headers = {consumer::cube_header()};
        const auto cube = std::make_shared<const KernelFunction<consumer_kernels::Cube>>("cube", consumer_kernels::Cube{1.0}, options);
        const auto cubes = StencilOperator::create({V0}, V0, [cube](Stencil& s) {
            s.assign(0, s.call(cube, {s.read(0, 0)})[0]);
        }, "cube of the values");
        const Expr out = lap + (*cubes)({u});
        auto C = ComposedOperator::create(out, {u}, "demo", ComposedOptions{Evaluation::Compiled});
        auto R = ComposedOperator::create(out, {u}, "demo", ComposedOptions{Evaluation::PerNode});
        const Form x = V0->from_function([](std::span<const Real> p, std::span<Scalar> v) {
            v[0] = std::sin(6.0 * p[0]) * std::cos(5.0 * p[1]) + 0.25;
        });
        Form yc = (*C)(x), yr = (*R)(x);
        const Real scale = yr.norm_max();
        yc.axpy(-1, yr);
        const std::string e = C->explain();
        PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s\nmax difference %.3e (scale %.3e)\n", e.c_str(),
                              static_cast<double>(yc.norm_max()), static_cast<double>(scale)));
        if (!(yc.norm_max() <= 1e-12 * scale)) {
            PetscCall(PetscPrintf(PETSC_COMM_WORLD, "FAIL: compiled and node-by-node evaluations differ\n"));
            status = 1;
        }
        if (linked && e.find(", linked (declib_linked_") == std::string::npos) {
            PetscCall(PetscPrintf(PETSC_COMM_WORLD, "FAIL: the kernels were not linked into the program\n"));
            status = 1;
        }
    }
    PetscCall(PetscFinalize());
    return status;
}
