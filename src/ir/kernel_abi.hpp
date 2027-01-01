// Internal: the interface between the library and generated kernels
// (src/ir/emit.cpp writes the same declarations into every generated
// translation unit; declib_kernel_abi() of a shared object, and the version
// a linked program registers with, return kernel_abi_version, which the
// loader checks).
#pragma once

#include "declib/core/types.hpp"

namespace declib::ir {

inline constexpr int kernel_abi_version = 9;

extern "C" {

// The ghosted local values of a field read by a step (the slots and entries
// per element are constants of the generated code), and its exterior values
// in the same layout (Form::exterior_vec(); zeros when the form has none).
struct DeclibIn {
    const Scalar* x;
    int g0[3]; // first ghosted element per axis
    int gn[3]; // ghosted elements per axis
    const Scalar* e;
};

// The owned part of the global vector a step writes (stag::detail::OwnedLayout),
// and, for a field with a data part (statements over Region::Outside), its
// ghosted local values: the cells outside the domain are written there
// (data is null otherwise); for a field whose step writes exterior values
// (statements over Region::Exterior), its exterior values in the same layout
// (ext is null otherwise, and when they are cleared).
struct DeclibOut {
    Scalar* y;
    int lo[3];
    int n[3];
    int dofs[8];
    int row[2];
    int plane;
    Scalar* data;
    int g0[3];
    int gn[3];
    Scalar* ext;
};

// A half-open box of element indices.
struct DeclibBox {
    int lo[3];
    int hi[3];
};

// A one-dimensional table of the program (ir::Table): `width` values per
// element index along its axis, in the memory space of the default
// execution space.
struct DeclibTable {
    const Scalar* v;
    int count;
    int width;
    int periodic;
};

// A function of the program that kernels call at a point (ir::HostCalls):
// `mode` is an ir::CallMode, x its arguments and y its values. The functions
// of a program are the array that `v` of one more entry after its tables
// points to, so that the arguments of the kernels of every other program
// (and with them their cached code) are the same with and without functions.
//
// A function that hands over its code (PointFunction::code()) runs from the
// object of its type at `object` (host memory: the kernel copies it before
// its loops). On a device the first point at which the code fails sets
// failed[0] to its mode + 1 and copies its arguments to `at`; kernels on the
// host call f there.
struct DeclibFunction {
    void (*f)(const void* context, int mode, const Scalar* x, Scalar* y);
    const void* context;
    const void* object;
    int* failed;
    Scalar* at;
};

struct DeclibArgs {
    const DeclibIn* in;    // by field of the program (unread fields: null pointers)
    const DeclibOut* out;  // by output slot of the kernel (the fields it writes, in order)
    const DeclibBox* box;  // by statement of the kernel: its owned cells (outside and exterior statements: the
                           // ghosted box)
    const Scalar* scalars; // the run-time scalars of the program
    const DeclibTable* tables; // the tables of the program
    int N[3];              // elements of the grid per axis (the walls of non-periodic axes)
    int tile[2];           // host row loops: rows per tile along the second axis, planes along the third
    // Kernels on the host run their parallel loops through these functions of
    // the library (null on device backends, whose kernels use Kokkos): the
    // body gets ranges that cover [0, n), one per thread; reduce combines the
    // results of the ranges (op 0: sum, 1: maximum, 2: minimum) with the
    // identity as every range's start.
    void (*loop)(long n, void (*body)(const void* f, long begin, long end), const void* f);
    void (*reduce)(long n, int op, void (*body)(const void* f, long begin, long end, Scalar* r), const void* f, Scalar* r);
};

// The argument of a fill kernel (an assembled matrix): the values of the
// COO entries, row after row of the program's fill, at the points of each
// row's box (a.box, by row) in k, j, i order, the terms of a point
// together; base[r] is the first value of row r.
struct DeclibFill {
    DeclibArgs a;
    Scalar* v;
    const long* base;
};

// The argument of a reduce kernel (a step with reductions, Reduction): the
// local part of reduction `which` of the step, over its terms' boxes
// (a.box, by term), into result[0] (host memory). Declared in the
// generated source only when it has reduce kernels.
struct DeclibReduce {
    DeclibArgs a;
    Scalar* result;
    int which;
};

// A kernel; its argument is a const DeclibArgs* (a const DeclibFill* for the
// fill kernel, a const DeclibReduce* for a reduce kernel).
using DeclibStep = void (*)(const void*);

} // extern "C"

} // namespace declib::ir
