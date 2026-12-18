// Internal: derivatives of statements of the stencil representation (plan
// plans/TODO-stencil-dsl.md, section H): tangents by forward mode on the
// scalar DAG, adjoints in gather form.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "ir/program.hpp"

namespace declib::ir {

// The tangent of expression r: the sum over its reads a of dr/da times
// dot(a), with dot() the tangent of a read (-1 for a read whose tangent is
// zero). Returns -1 when the tangent is zero. The rules are those of the
// node-by-node derivatives (pointwise_derivative() and local_term() in
// src/operators/composed.cpp); stop_gradient() has tangent zero. Run-time
// scalars have tangent scalar_dot(index) (-1 for zero; all zero if unset):
// those that reductions compute.
Ref tangent(Program& p, Ref r, const std::function<Ref(const Access&)>& dot,
            const std::function<Ref(int)>& scalar_dot = {});

// Expression r with every read and guard moved by offset o: its value at p
// is the value of r at p + o.
Ref shifted(Program& p, Ref r, const Offset& o);

// Whether the guard of a value of `stratum` at p + o is true for every point
// p that a statement on `reader` writes (no condition needed).
bool always_inside(int dim, unsigned stratum, unsigned reader, const Offset& o);

// The tangent statements of `forward` (statements of one step): the
// statement for (stratum, component) of the output writes
// tangent(value) into field `out`, with dot() the tangents of the reads.
std::vector<Statement> tangent_statements(Program& p, const std::vector<Statement>& forward, int out,
                                          const std::function<Ref(const Access&)>& dot,
                                          const std::function<Ref(int)>& scalar_dot = {});

// The adjoint statements of `forward` with respect to field `wrt`, in
// gather form: for every value (tau, d) of `wrt`,
//
//   out[tau, d](p) = sum over the statements (sigma, c) and their reads
//                    a = wrt[tau, d](q + o) of
//                    inside(sigma, -o) (de/da)(p - o) * cot[sigma, c](p - o),
//
// the transpose of the step's derivative with respect to `wrt` on the
// values it writes (the points q = p - o its statements write). `cot` is a
// field on the grid of the forward output. Values of `wrt` that no
// statement reads get zero.
//
// With `outside`, the same sums are also written on the cells of `wrt`
// outside the domain (Region::Kind::Outside, every term guarded): the data
// part of the covector, for a forward step that reads the natural boundary
// data of `wrt`. Each copy of a cell outside the domain gets its full sum
// (gather form), so the data part needs no fold over the ranks.
std::vector<Statement> adjoint_statements(Program& p, const std::vector<Statement>& forward, int wrt, int cot, int out,
                                          bool outside = false);

// The same with the cotangent of statement st at the offset m given by
// cot(st, m) (an expression at the point p, the value at p + m), and the
// points p + m that st writes checked on the grid of its own field: for
// reduction terms, whose cotangent is a run-time scalar.
std::vector<Statement> adjoint_statements(Program& p, const std::vector<Statement>& forward, int wrt, int out,
                                          const std::function<Ref(const Statement&, const Offset&)>& cot);

// Whether the reads of `statements` stay within the ghost layers of the
// fields they read: |offset| <= the stencil width between ranks and across
// periodic axes, and at walls for the reads outside guards (a guarded read
// beyond a wall is not made: the generated kernels clamp it). Otherwise
// false, with the reason in `why`.
bool reads_fit(const Program& p, const std::vector<Statement>& statements, std::string& why);

} // namespace declib::ir
