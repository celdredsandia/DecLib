// A function that hands over its code, in a project outside DecLib++ (CMakeLists.txt).
#include <memory>

#include <declib/declib.hpp>

#include "consumer_kernels.hpp"
#include "kernels/cube.hpp"

std::shared_ptr<const declib::PointFunction> consumer_function()
{
    declib::KernelFunctionOptions o;
    o.headers = {consumer::cube_header()};
    return std::make_shared<const declib::KernelFunction<consumer_kernels::Cube>>("cube", consumer_kernels::Cube{1.0}, o);
}
