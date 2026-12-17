// Internal: the interface between the library and generated kernels
// (src/ir/emit.cpp writes the same declarations into every generated
// translation unit; declib_kernel_abi() returns kernel_abi_version, which
// the loader checks).
#pragma once

#include "declib/core/types.hpp"

namespace declib::ir {

inline constexpr int kernel_abi_version = 3;

extern "C" {

// The ghosted local values of a field read by a step (the slots and entries
// per element are constants of the generated code).
struct DeclibIn {
    const Scalar* x;
    int g0[3]; // first ghosted element per axis
    int gn[3]; // ghosted elements per axis
};

// The owned part of the global vector a step writes (stag::detail::OwnedLayout).
struct DeclibOut {
    Scalar* y;
    int lo[3];
    int n[3];
    int dofs[8];
    int row[2];
    int plane;
};

// A half-open box of element indices.
struct DeclibBox {
    int lo[3];
    int hi[3];
};

struct DeclibArgs {
    const DeclibIn* in;    // by field of the program (unread fields: null pointers)
    const DeclibOut* out;  // by output slot of the kernel (the fields it writes, in order)
    const DeclibBox* box;  // by statement of the kernel: its owned cells
    const Scalar* scalars; // the run-time scalars of the program
    int N[3];              // elements of the grid per axis (the walls of non-periodic axes)
    int tile[2];           // host row loops: rows per tile along the second axis, planes along the third
};

using DeclibStep = void (*)(const DeclibArgs*);

} // extern "C"

} // namespace declib::ir
