// Internal: derivatives of statements of the stencil representation (plan
// plans/TODO-stencil-dsl.md, section H): tangents by forward mode on the
// scalar DAG, adjoints in gather form.
#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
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
// depends, where given, says whether a node of r can have a nonzero tangent;
// the nodes for which it is false are not visited (see ReadSets).
Ref tangent(Program& p, Ref r, const std::function<Ref(const Access&)>& dot,
            const std::function<Ref(int)>& scalar_dot = {}, const std::function<bool(Ref)>& depends = {});

// The reads a with wanted(a) in the expression r, in a fixed order, and which
// of them each node of r depends on. The derivatives of a value in each of
// its reads then only visit the nodes on the paths to that read, not the
// whole expression once per read.
class ReadSets {
public:
    ReadSets(const Program& p, Ref r, const std::function<bool(const Access&)>& wanted);

    const std::vector<Access>& reads() const { return reads_; }
    // The partial derivative of r in reads()[q] (-1 if it is zero).
    Ref partial(Program& p, std::size_t q) const;
    // The number of values that partial() differentiates for all the reads together: a value counts once for each read
    // that it depends on.
    [[nodiscard]] std::size_t size_apart() const;

private:
    Ref root_;
    std::vector<Access> reads_;
    std::unordered_map<Ref, std::vector<std::uint64_t>> sets_; // a bit per read
};

// Reverse mode: seed times the partial derivative of expression r in each
// of its reads a with wanted(a), by read, every value of r and of the
// adjoints shared (one sweep for all the reads, at a few times the cost of
// r, where tangent() costs about r per read). Reads with a zero derivative
// are left out. The rules are those of tangent().
std::map<Access, Ref> gradient(Program& p, Ref r, Ref seed, const std::function<bool(const Access&)>& wanted);

// What each node became, for callers that rewrite several expressions the same way: what these have in common is
// rewritten once. One for each way (the arguments of the function other than r).
using ShiftMemo = std::map<Offset, RefMemo>;

// Expression r with every read and guard moved by offset o: its value at p
// is the value of r at p + o.
Ref shifted(Program& p, Ref r, const Offset& o, ShiftMemo* memo = nullptr);

// Expression r with every read of field `from` a read of field `to` (same
// stratum, component, offset and exterior flag).
Ref renamed(Program& p, Ref r, int from, int to, RefMemo* memo = nullptr);

// Expression r with every read a replaced by read(a) (a read of a's field
// as it is where read() returns -1).
Ref substituted(Program& p, Ref r, const std::function<Ref(const Access&)>& read, RefMemo* memo = nullptr);

// The same, with the run-time scalars replaced by scalar(x) too, and the operand of a guard by guarded(guard, operand)
// where that is not -1. Both reads and scalars: x itself where nothing changes.
Ref rewritten(Program& p, Ref r, const std::function<Ref(const Access&)>& read, const std::function<Ref(Ref)>& scalar,
              const std::function<Ref(const GuardSpec&, Ref)>& guarded, RefMemo& memo);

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
// (gather form), so the data part needs no fold over the ranks; except
// when a term reaches its forward point along two axes or more (the wall
// columns of a tensor-product basis), which from the far cells of the
// ghosted box lies beyond the ghost layers: then the terms are gathered
// over the forward points the rank owns (guard_owned) and `folded` is set,
// and the copies must be summed over the ranks afterwards (DataWrite::fold);
// with `folded` set on entry the terms are gathered so in any case.
//
// A forward statement outside the domain (natural data that the step writes)
// adds to both parts from the points p - o beyond a wall (guard_outside).
//
// With `locals`, the same sums are also written with temporaries
// (Program::add_temporary(), on the space of `cot`, one group): temporary j
// at a point q of a forward statement's stratum and component is the
// partial derivative of that statement in its j-th read of `wrt` times the
// cotangent, both at q, and the covector at p sums the temporaries at the
// points p + m that read them. The partials of one point then share their
// work (a reconstruction's weights and their derivatives): a host kernel
// can compute them once per point into buffers (ir::buffered_locals())
// instead of once per value that reads them, and a step whose reads
// reach beyond the ghost layers can compute them into storage first
// (Step::stored). Only for forward statements in the domain, and when some
// read is at an offset; else locals->fields stays empty. The covector's
// exterior values and its data part keep their expanded values, but for a
// step that stores the temporaries `stored_values` has them in terms of
// these and, for the exterior values, of `stored_locals`, the partials in
// the exterior reads.
struct GatherLocals {
    std::vector<int> fields;       // the temporaries
    std::vector<Statement> locals; // their statements
    std::vector<Ref> values;       // by returned statement: its value in terms of them (-1: none)
    std::vector<Ref> stored_values; // the same for those that read them only from storage (data, exterior values)
    std::vector<int> stored_fields; // the temporaries that only those values read
    std::vector<Statement> stored_locals; // their statements
    // In: the most operations of the expanded values. With more, and when all of them can read temporaries, the
    // returned statements have their values in terms of these only, and `expanded` is false: the values at every
    // point m written out are over ten million operations for the block stencils between walls in 3D, while the
    // temporaries take tens of thousands.
    std::size_t max_expanded = std::numeric_limits<std::size_t>::max();
    bool expanded = true;
    // In: temporaries also where every value is read at the point alone. Computed on the spot they save nothing;
    // stored they do, when the derivative is applied again at the same state.
    bool at_point = false;
};
// The value of max_expanded for the operators' own derivatives: more than any kernel takes, half a gigabyte.
inline constexpr std::size_t max_expanded_nodes = 4000000;

// Whether the gather form of the statements would have more than `most` operations and can do with its temporaries
// alone: every statement in the domain, some read beside the point.
bool too_large_to_expand(Program& p, const std::vector<Statement>& forward, int wrt, std::size_t most);

std::vector<Statement> adjoint_statements(Program& p, const std::vector<Statement>& forward, int wrt, int cot, int out,
                                          bool outside = false, GatherLocals* locals = nullptr,
                                          bool* folded = nullptr);

// Exterior values (Access::exterior, Region::Kind::Exterior): a read of the
// exterior values of `wrt` adds to the exterior values of the covector (a
// statement of `out` on Region::Kind::Exterior), and an exterior statement
// of the forward step reads those of `cot`. Only for reads of exterior
// values at offset 0 (adjoint_fits()).
//
// The same with the cotangent of statement st at the offset m given by
// cot(st, m) (an expression at the point p, the value at p + m), and the
// points p + m that st writes checked on the grid of its own field: for
// reduction terms, whose cotangent is a run-time scalar.
std::vector<Statement> adjoint_statements(Program& p, const std::vector<Statement>& forward, int wrt, int out,
                                          const std::function<Ref(const Statement&, const Offset&)>& cot);

// The same with the points p + m checked on the grid of `guard_field`, and
// the partials times the cotangent as temporaries on its space (GatherLocals):
// for the statements of a step's temporaries (Step::locals), whose
// cotangent is the adjoint of the temporary. With `sum_exterior` what adds to the exterior values goes to
// Region::Kind::ExteriorBoundary also where every read of them is at the point: it can then be added to other parts of
// the covector there.
std::vector<Statement> adjoint_statements(Program& p, const std::vector<Statement>& forward, int wrt, int out,
                                          const std::function<Ref(const Statement&, const Offset&)>& cot,
                                          int guard_field, GatherLocals* locals, bool outside = false,
                                          bool* folded = nullptr, bool sum_exterior = false);

// For a step that stores its temporaries (Step::stored): the partials in `locals` without the cotangent `cot` they are
// multiplied by, which the statements `gathered` and the other temporaries multiply them by instead, at the point they
// read them at. The partials then depend on the state alone, and stay in storage from one application at it to the next.
// Temporaries that read the cotangent beside the point or adjoints of other temporaries keep it.
void take_out_cotangent(Program& p, int cot, std::vector<Statement>& locals, std::vector<Statement>& gathered);

// The same for a term of a reduction that is linear in the cotangent (the adjoint of a sum over the grid that the node's
// values are scaled by): its partial as one more temporary, added to `fields` and `locals`, or on a stratum and
// component that one of `more`, the temporaries of earlier terms, does not have yet. Returns the term in terms of it, or
// -1 for a term of another form.
Ref store_reduced_term(Program& p, int cot, const Statement& term, std::vector<int>& more, std::vector<int>& fields,
                       std::vector<Statement>& locals);

// The tangent statements `direct` of `forward` along `dir`, the direction of the reads of `wrt`, in terms of the partials
// of `forward`: temporaries on `space` (Program::add_temporary()) that depend on the state alone, one by read, which a
// step stores (Step::stored) and keeps from one application at a state to the next. A statement multiplies them by the
// direction at the points it reads; short partials are written out. The scalars `active` are the reductions that
// depend on `wrt`, with the tangents scalar_dot(). The exterior values of the direction, seldom there, are multiplied by
// partials computed on the spot. Nothing where storing saves little.
struct StoredTangent {
    std::vector<int> fields;       // the temporaries
    std::vector<Statement> locals; // their statements
    std::vector<Ref> values;       // by statement: its value in terms of them (-1: the direct one)
};
std::optional<StoredTangent> stored_tangent(Program& p, const std::vector<Statement>& forward,
                                            const std::vector<Statement>& direct, int wrt, int dir, const SpacePtr& space,
                                            const std::vector<int>& active, const std::function<Ref(int)>& scalar_dot);

// Whether statements of a derivative compute enough at each point for their partials to be worth storing.
bool worth_storing(const Program& p, const std::vector<Statement>& statements);

// For a step that stores its temporaries (Step::stored): the reads in `gathered` of the temporaries `fields` and of the
// cotangent `cot` beyond the ghost layers (one-sided stencils at walls are longer than those of the interior) made of
// further temporaries, copies of these shifted towards the reader (stored after them, stored_passes()). `locals`: the
// statements of the temporaries.
void relay_wide_reads(Program& p, int cot, std::vector<int>& fields, std::vector<Statement>& locals,
                      std::vector<Statement>& gathered);

// Whether adjoint_statements() can transpose `forward` in `wrt`: every read
// of the exterior values of `wrt` is at offset 0 (the covector's exterior
// values are written on the whole ghosted box, from the cotangent there),
// and, unless `beside`, so is every read of `wrt` by a statement outside the
// domain (a data part written from that of `wrt`). `beside` allows other
// reads there, for forward steps that write every cell outside the domain
// of the ghosted box, or the face sites (DataWrite without fold, owned and
// layers).
bool adjoint_fits(const Program& p, const std::vector<Statement>& forward, int wrt, bool beside = false);

// Whether the reads of `statements` stay within the ghost layers of the
// fields they read: |offset| <= the stencil width between ranks and across
// periodic axes, and at walls for the reads outside guards (a guarded read
// beyond a wall is not made: the generated kernels clamp it). Otherwise
// false, with the reason in `why`.
bool reads_fit(const Program& p, const std::vector<Statement>& statements, std::string& why);

// Whether offset o along some non-periodic axis reaches beyond the ghost layers of the field, and the cells along an axis
// of the ranks at its two ends, the fewer of them: a read that far from a cell next to a wall stays on the wall's rank
// where they have as many.
bool beyond_ghosts(const Field& f, const Offset& o);
// The same from a point of the domain on `stratum` behind a high wall, whose last vertex lies next to the ghost layers.
bool beyond_last_ghosts(const Field& f, unsigned stratum, const Offset& o);
int wall_cells(DM dm, int axis);

// Expression r, the value of a statement on `stratum`, with the reads that
// reach beyond the ghost layers at a wall (from the last point) clamped
// (guard_clamped): where a select picks them they are inside.
Ref clamped_at_walls(Program& p, Ref r, unsigned stratum, RefMemo* memo = nullptr);

// The number of distinct nodes of the scalar DAG that `statements` compute.
std::size_t size(const Program& p, const std::vector<Statement>& statements);

// The most nodes a derivative step's statements may have and still lower.
// A gather-form adjoint recomputes the forward expression at every point
// that reads a value, and for the widest extrusions in 3D (WENO-Z5 with
// sixth-order velocities) that is over half a million nodes per step,
// whose kernel takes over ten minutes to compile. Such a step computes its
// partials into storage first (Step::stored, ir::GatherLocals).
inline constexpr std::size_t max_derivative_nodes = 150000;

// The most nodes that the statements of an adjoint outside the domain (the data part of the covector) may have where
// its partials could be stored instead. They are written out with everything they read, also where the rows in the
// domain read partials from buffers, so on the few cells beyond the walls they can cost more than the whole domain
// (WENO5 with fourth-order velocities in 2D: 90,000 operations a cell). Above it the step stores its partials, and
// these statements gather from them too.
inline constexpr std::size_t max_outside_nodes = 10000;

// The most nodes of the partials that a step stores and of the gathers from
// them, and of a step without partials to store. The operators whose own
// statements these are have no other kernel,
// and the count grows with the components of the fibers (188,000 for WENO5
// on vector-valued 1-forms on cut cells in 3D, a rare case that compiles in
// a few minutes; for the bounds of a mixing ratio over the block of a cell
// in 3D between walls, with velocities of order 4, 600,000 for the
// derivative and 1,200,000 for the second one), so this limit is wide.
inline constexpr std::size_t max_stored_nodes = 2000000;

} // namespace declib::ir
