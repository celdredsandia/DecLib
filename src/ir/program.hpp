// Internal: the stencil representation of composed operators (plan
// plans/TODO-stencil-dsl.md, section E).
//
// A Program is a lowered ComposedOperator graph: fields (the values that
// are read and written), a hash-consed DAG of scalar expressions whose
// leaves are accesses `field[stratum, component](p + offset)`, run-time
// scalars and constants, and one step per graph node. A lowered step is a
// set of simultaneous statements `field[stratum, component](p) = expression`
// over a region of element indices p; an opaque step calls the node's
// operator as the node-by-node evaluation does. Every program prints to a
// stable text form (print()).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <petscdm.h>
#include <petscvec.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/point_function.hpp"
#include "declib/operators/pointwise.hpp"

namespace declib {

class ComposedOperator;

namespace detail {
struct ExprNode;
} // namespace detail

namespace ir {

/// A node of the scalar DAG, by its index in Program::nodes().
using Ref = int;

// An element offset along the three (padded) axes.
using Offset = std::array<int, 3>;

// The nodes that a walk over an expression has visited.
class RefSet {
public:
    // Adds node r; false if it was there.
    bool insert(Ref r)
    {
        const auto at = static_cast<std::size_t>(r), page = at / page_bits, word = at % page_bits / 64;
        const std::uint64_t bit = std::uint64_t{1} << (at % 64);
        if (page >= pages_.size()) pages_.resize(std::max(page + 1, 2 * pages_.size()));
        auto& words = pages_[page];
        if (!words) words = std::make_unique<Page>();
        if ((*words)[word] & bit) return false;
        (*words)[word] |= bit;
        return true;
    }

private:
    // Pages are allocated when a node falls into them: many of these sets hold a few nodes of a large program.
    static constexpr std::size_t page_bits = 4096;
    using Page = std::array<std::uint64_t, page_bits / 64>;
    std::vector<std::unique_ptr<Page>> pages_;
};

// A hash of a tuple, pair or array of integers, for the tables that every node of an expression goes through.
struct KeyHash {
    static void add(std::size_t& h, std::uint64_t v)
    {
        h ^= static_cast<std::size_t>(v * 0x9e3779b97f4a7c15u) + 0x9e3779b97f4a7c15u + (h << 6) + (h >> 2);
    }
    template <class T>
    static void add_key(std::size_t& h, const T& t)
    {
        if constexpr (std::is_integral_v<T>) add(h, static_cast<std::uint64_t>(t));
        else std::apply([&](const auto&... x) { (add_key(h, x), ...); }, t);
    }
    template <class T>
    std::size_t operator()(const T& t) const
    {
        std::size_t h = 0;
        if constexpr (requires { t.key(); }) add_key(h, t.key());
        else add_key(h, t);
        return h;
    }
};

// Node to node (what a rewrite of an expression made of its nodes), with
// open addressing: 12 to 24 bytes per entry, where a std::unordered_map
// takes about 50. The largest gather forms rewrite over ten million nodes.
class RefMemo {
public:
    // What r maps to, or -1.
    [[nodiscard]] Ref find(Ref r) const
    {
        if (slots_.empty()) return -1;
        for (std::size_t i = start(r);; i = (i + 1) & (slots_.size() - 1)) {
            if (slots_[i].first == r) return slots_[i].second;
            if (slots_[i].first < 0) return -1;
        }
    }
    void set(Ref r, Ref to)
    {
        if (3 * (count_ + 1) > 2 * slots_.size()) {
            std::vector<std::pair<Ref, Ref>> old(std::max<std::size_t>(16, 2 * slots_.size()), {-1, -1});
            old.swap(slots_);
            count_ = 0;
            for (const auto& [k, v] : old)
                if (k >= 0) set(k, v);
        }
        std::size_t i = start(r);
        while (slots_[i].first >= 0 && slots_[i].first != r) i = (i + 1) & (slots_.size() - 1);
        if (slots_[i].first < 0) ++count_;
        slots_[i] = {r, to};
    }

private:
    [[nodiscard]] std::size_t start(Ref r) const
    {
        const std::uint64_t h = static_cast<std::uint64_t>(r) * 0x9e3779b97f4a7c15u;
        return static_cast<std::size_t>(h >> 32) & (slots_.size() - 1);
    }
    std::vector<std::pair<Ref, Ref>> slots_; // a power of two; first < 0: free
    std::size_t count_ = 0;
};

// What a field holds.
enum class Role {
    Argument,    // an argument of the operator
    Parameter,   // a parameter or constant of the graph
    Coefficient, // values the operators carry (cell measures, measure ratios, ...)
    Value        // the value of a node of the graph
};

// What a read outside the domain returns (on the cells beyond a
// non-periodic boundary): zero, or the data the form stores there (natural
// boundary data, in the ghosted local vector).
enum class Exterior { Zero, Data };

struct Field {
    std::string name; // short name in printed programs: a0, q1, c2, t5
    Role role = Role::Value;
    Exterior exterior = Exterior::Zero;
    std::string what;           // description: the type of the form, or what a coefficient is
    SpacePtr space;             // the form's space (null for coefficients)
    // The DMStag of the values. The values of a form on the boundary are those of a field on the primal cells of the
    // domain here, zero away from the boundary; the form itself holds the boundary values only
    // (forms/boundary_grid.hpp), and the evaluators convert where they read and write it.
    DM dm = nullptr;
    int ncomp = 1;              // fiber components
    unsigned strata = 0;        // bit `axes` set for every stratum (axis mask) that carries values
    int argument = -1;          // Argument: its number
    int node = -1;              // Parameter and Value: the graph node
    const Form* form = nullptr; // Parameter: the form (held by the graph)
    bool fixed = false;         // Parameter: a constant the graph owns (Expr::constant(); nothing changes it)
    Vec vec = nullptr;          // Coefficient: the values (a reference is held)
    bool local = false;         // Coefficient: vec is a ghosted local vector (else a global one)
    bool written_outside = false; // Value: its step writes its data (Region::Kind::Outside), no exterior values
    // Value written outside (DataWrite): natural boundary data written on the
    // face sites, the ghost copies and corners completed as
    // FormBoundaryWriter::mark() does; kept only when `outside_always` or a
    // field of `outside_triggers` (read by the step) carries natural data.
    bool outside_faces = false;
    bool outside_fold = false; // DataWrite::fold
    bool outside_owned = false; // DataWrite::owned
    int outside_layers = 0;     // DataWrite::layers
    bool outside_always = false;
    std::vector<int> outside_triggers;
    // Value written on Region::Kind::Exterior: its exterior values, kept only
    // when `exterior_always` or a field of `exterior_triggers` (read by the
    // step) has exterior values (else they are cleared, as the node-by-node
    // kernels copy them only from a form that has them).
    bool written_exterior = false;
    // Some of those statements read beside their point: the value of the
    // rank that owns a cell goes to its copies (stag::detail::share_exterior()).
    bool exterior_beside = false;
    // Temporary (Program::add_temporary()): temporaries with the same group
    // (>= 0) are computed at the same points from shared work, and a host
    // kernel that buffers them fills them together.
    int local_group = -1;
    bool exterior_always = false;
    std::vector<int> exterior_triggers;
};

// Whether f holds a form on the boundary.
bool on_boundary(const Field& f);

// The DMStag of the fields that hold forms of `space` (Field::dm).
DM grid_of(const FormSpace& space);

// Whether the exterior values of field f may be nonzero: arguments, the
// parameters that may have them, the values of opaque steps, and the
// values written on Region::Kind::Exterior. The others read zero there.
bool may_have_exterior_values(const Field& f);

// A value at an offset from the element p: field[stratum, component](p + offset),
// or with `exterior` the field's exterior values there (Form::exterior_vec(),
// zero when the form has none).
struct Access {
    int field = 0;
    unsigned stratum = 0; // axis mask of the stratum
    int component = 0;
    Offset offset{0, 0, 0};
    bool exterior = false;
    auto key() const { return std::tie(field, stratum, component, offset, exterior); }
    bool operator<(const Access& o) const { return key() < o.key(); }
    bool operator==(const Access& o) const { return key() == o.key(); }
};

enum class Op : std::uint8_t {
    Constant,    // value
    Scalar,      // run-time scalar `index`
    Read,        // access `index`
    Negate,      // -a
    Add,         // a + b
    Subtract,    // a - b
    Multiply,    // a * b
    Divide,      // a / b
    Function,    // PointwiseFunction `index` of a
    Power,       // a^value, a constant exponent
    Binary,      // PointwiseBinary `index` (Power, Atan2, Min, Max) of a and b
    Guard,       // a where the point p + offset of guard `index` lies in the domain of its stratum, else 0
    StopGradient, // a, with derivative zero (the Approximate and Frozen rules)
    Table,       // entry `index` of Program::table_accesses(): a coefficient of a one-dimensional table
    Select,      // a where the condition (the node `index`) is >= 0, else b; only the branch taken is
                 // evaluated, and the derivative is that of the branch (the condition is piecewise constant)
    Pack,        // the values of pack `index` (Program::pack_values()), the operand of Dot nodes; not a
                 // scalar itself
    Dot,         // sum_q M(r, q) a_q over the values a_q of the Pack a, with M row r of a matrix table
                 // (Program::dots()): the loop node, a bounded loop over a table of coefficients
    Call,        // the values of the function call `index` (Program::calls()) with the values of the Pack a as
                 // arguments, the operand of Entry nodes; not a scalar itself
    Entry        // value `index` of the Call a
};

// The condition of a Guard: the point p + offset is one of the elements of
// `stratum` that a statement on that stratum writes (indices 0 to N - 1
// along the axes the stratum extends along, 0 to N along the others) on
// every non-periodic axis of the DMStag of `field`. Adjoint statements in
// gather form read the forward statement's partial derivatives and
// cotangent at p + offset, which must be a point the forward statement
// wrote.
// GuardSpec::axes bit: the point must be owned by the rank (rather than in the domain), as in the gather
// form of exterior values at the boundary (Region::Kind::ExteriorBoundary), whose copies are summed over the
// ranks afterwards.
inline constexpr unsigned guard_owned = 8u;
// GuardSpec::axes bit: the point must also lie in the rank's ghosted box (of the field the guard names).
// For a read that reaches beyond the ghost layers with a weight that is zero wherever the point is outside
// the box (the wide closure rows at walls, whose columns the lowering checked against the ranks' boxes),
// and for reads of statements outside the domain. A statement in the domain with such reads has no gather-form
// adjoint.
inline constexpr unsigned guard_ghosted = 16u;
// GuardSpec::axes bit: the opposite, the point must lie outside the domain (beyond the wall of some
// non-periodic axis), where a statement on Region::Kind::Outside writes. With guard_owned, next to the cells
// that the rank owns and in its ghosted box: the nearest point of the domain is owned, so one rank counts
// every such point. In the gather form of those statements.
inline constexpr unsigned guard_outside = 32u;

// GuardSpec::axes bit, alone: no condition, but the loads below are clamped to the ghosted box. For reads that a
// select picks only where they are in it (the statements of the wall classes of an extrusion, whose branches are
// all computed at every point): their values elsewhere do not count.
inline constexpr unsigned guard_clamped = 64u;

struct GuardSpec {
    int field = 0;
    unsigned stratum = 0;
    Offset offset{0, 0, 0};
    unsigned axes = 7; // the axes checked (bit a); the others are left free; or guard_owned, guard_ghosted, guard_outside
    auto key() const { return std::tie(field, stratum, offset, axes); }
    bool operator<(const GuardSpec& o) const { return key() < o.key(); }
    bool operator==(const GuardSpec& o) const { return key() == o.key(); }
};

// A one-dimensional table of coefficients along a grid axis (per-axis
// factors of tensor-product stencils, closures by distance to a wall,
// quadrature weights of nonuniform axes): `width` values for each global
// element index 0 to count - 1 along `axis`. On a periodic axis indices
// wrap modulo `count`; elsewhere an index outside the table reads 0.
// A matrix table (`matrix`) holds the coefficients of Dot nodes instead:
// `count` rows of `width` values, independent of the point.
struct Table {
    std::string name; // short name in printed programs: T0, T1
    std::string what; // description
    int axis = 0;
    int width = 1;
    int count = 0;
    bool periodic = false;
    bool matrix = false;
    std::vector<Scalar> values; // values[index * width + slot]
};

// The entry `slot` of `table` at the element index of the point along the
// table's axis plus `shift`.
struct TableAccess {
    int table = 0;
    int slot = 0;
    int shift = 0;
    auto key() const { return std::tie(table, slot, shift); }
    bool operator<(const TableAccess& o) const { return key() < o.key(); }
    bool operator==(const TableAccess& o) const { return key() == o.key(); }
};

struct Node {
    Op op = Op::Constant;
    Ref a = -1, b = -1;
    int index = 0;
    Scalar value = 0;
    // Pack: its values (the program's storage of pack `index`, which stays
    // where it is as packs are added).
    const Ref* list = nullptr;
    int count = 0;
};

// The operands of a node, for range-for (-1 where a node has fewer than
// three and no list): a, b and the condition of a Select, or the values of a Pack.
class Operands {
public:
    explicit Operands(const Node& n)
        : small_{n.a, n.b, n.op == Op::Select ? static_cast<Ref>(n.index) : Ref(-1)}, list_(n.list), count_(n.count)
    {
    }
    [[nodiscard]] const Ref* begin() const noexcept { return list_ ? list_ : small_.data(); }
    [[nodiscard]] const Ref* end() const noexcept { return list_ ? list_ + count_ : small_.data() + 3; }

private:
    std::array<Ref, 3> small_;
    const Ref* list_;
    int count_;
};
inline Operands operands(const Node& n) { return Operands(n); }

// A row of a matrix table (Table::matrix) that a Dot node reads.
struct DotRow {
    int table = 0;
    int row = 0;
    bool operator<(const DotRow& o) const { return std::tie(table, row) < std::tie(o.table, o.row); }
};

// What a Call node computes with a PointFunction f of n inputs and m outputs.
enum class CallMode {
    Value,      // f(x): arguments x, m values
    Derivative, // f'(x) v: arguments x, v, m values
    Jacobian,   // df_o/dx_i: arguments x, m n values (o n + i)
    Second,     // f''(x)[v, w]: arguments x, v, w, m values
    Hessian     // f''_o(x)[v, e_i]: arguments x, v, m n values (o n + i)
};

struct CallSpec {
    int function = 0; // Program::functions()
    CallMode mode = CallMode::Value;
    bool operator<(const CallSpec& o) const { return std::tie(function, mode) < std::tie(o.function, o.mode); }
};

// How many arguments and values a call has, and its values y at the arguments x.
struct CallShape {
    int arguments = 0;
    int values = 0;
};
CallShape call_shape(const PointFunction& f, CallMode mode);
void evaluate_call(const PointFunction& f, CallMode mode, const Scalar* x, Scalar* y);

// A box of element indices relative to the rank's part of the grid.
struct Region {
    enum class Kind {
        Owned,  // the cells of the stratum this rank owns (with the extra plane at the high wall of a
                // non-periodic axis for the strata that do not extend along it)
        Outside, // the cells of the stratum in the rank's ghosted box that lie outside the domain (beyond
                 // the wall of a non-periodic axis): the data part of a value, written into the ghosted
                 // local vector (natural boundary data, or the data part of a covector)
        Exterior, // every cell of the stratum in the rank's ghosted box, written into the value's exterior
                  // values (Form::exterior_vec(): meaningful outside the domain and on the cells in a
                  // boundary plane); the reads of such a statement are at offset 0 (pointwise), or cut off
                  // at the ghosted box (guard_ghosted): then each copy of a cell gets the value that the
                  // rank next to it computes (Field::exterior_beside)
        ExteriorBoundary // the cells of the stratum in the rank's ghosted box outside the domain or in a
                         // boundary plane, written into the value's exterior values (zero elsewhere): the
                         // exterior part of a covector whose forward statements read exterior values beside
                         // their point, in gather form over the points the rank owns (guard_owned); the copies
                         // of each cell are then summed over the ranks (stag::detail::fold_exterior())
    };
    Kind kind = Kind::Owned;
};

// How a step writes the data part of its value (its statements on
// Region::Kind::Outside). By default each cell outside the domain gets its
// full value (gather form; the data part of a covector) on the rank whose
// cells it is next to, and the copies on other ranks and periodic images
// get that value (stag::detail::share_outside()). With `faces`, the values are natural boundary data
// on the face sites (one layer beyond one wall); afterwards the ghost
// copies are exchanged and the corner cells derived from the faces
// (FormBoundaryWriter::mark()). The data are kept only when `always` or
// one of the fields in `triggers` carries natural boundary data (else they
// are cleared), as the node-by-node kernels do; in gather form also when
// there are no triggers.
struct DataWrite {
    bool faces = false;
    // Gather form over the forward points the rank owns (guard_owned): the
    // copies of each cell outside the domain are then summed over the ranks
    // (stag::detail::fold_outside()).
    bool fold = false;
    // With `fold`: only the outside cells next to the rank's own cells are
    // computed, as without it (not the ghost copies, whose reads may lie
    // beyond the ghost layers), and the copies then get the owner's value.
    bool owned = false;
    // Of the cells beyond a wall only those of the first `layers` layers are
    // computed (0: all of the ghosted box); the others hold no data.
    int layers = 0;
    bool always = false;
    std::vector<int> triggers;
};

// field[stratum, component](p) = value for p in region.
struct Statement {
    int field = 0;
    unsigned stratum = 0;
    int component = 0;
    Region region;
    Ref value = -1;
};

// A global reduction that a step computes before its statements, into the
// run-time scalar `scalar` (which the statements, and later steps, read):
// the sum, maximum or minimum over the ranks of the values of its terms,
// each term over the owned cells of its stratum of its field (the term's
// `field` gives the box, it is not written); or (Component) entry `index`
// of the form of the GlobalSpace field `field`, every value on every rank.
enum class Reduce { Sum, Max, Min, Component };
struct Reduction {
    Reduce op = Reduce::Sum;
    int scalar = 0;
    std::vector<Statement> terms;
    int field = -1; // Component: the GlobalSpace field
    int index = 0;  // Component: the entry
    // By term, its value in terms of the temporaries that the step stores (Step::stored; -1 or empty: it reads none).
    // Such a reduction, and those after it, are computed once these are stored.
    std::vector<Ref> stored_terms;
};

// The value of entry `slot` of table `t` at element index `i` along its
// axis (wrapped on a periodic axis, 0 outside the table elsewhere).
inline Scalar table_value(const Table& t, int slot, long i)
{
    if (t.count <= 0) return 0;
    if (t.periodic) i = ((i % t.count) + t.count) % t.count;
    else if (i < 0 || i >= t.count) return 0;
    return t.values[static_cast<std::size_t>(i * t.width + slot)];
}

// One entry of a row of an assembled matrix: the column is the value
// `column` (an access of the column field, relative to the row's point),
// the value the expression `coef` at the row's point.
struct FillTerm {
    Access column;
    Ref coef = -1;
};

// The rows of an assembled matrix for the values (stratum, component) of
// the row field over its owned cells: one entry per term at every point.
struct FillRow {
    unsigned stratum = 0;
    int component = 0;
    std::vector<FillTerm> terms;
};

// The evaluation of one node of the graph.
// How the value of a step is used by the steps of its group that read it
// (section G.2): Auto leaves it to the cost model (plan_groups), Inline
// recomputes it at every offset it is read at, as long as the ghost layers
// allow, Materialize writes it and starts a new group at its first reader,
// and Buffer computes it once per point into a rolling buffer of the loops
// that read it (on host backends; inlined on device backends).
// ComposedOptions::schedule sets them by graph node.
enum class Schedule : std::uint8_t { Auto, Inline, Materialize, Buffer };

struct Step {
    int node = 0;            // the graph node
    std::string name;        // the node's name
    bool lowered = false;    // statements, or an opaque call of the node's operator
    std::string why;         // of an opaque step: why the operator has no statements, where it says so
    int output = 0;          // the field written
    std::vector<int> inputs; // the fields of the node's inputs
    std::vector<Statement> statements;
    std::vector<Reduction> reductions; // computed before the statements
    std::shared_ptr<const detail::ExprNode> source; // the node (opaque steps evaluate it)
    // Values inside the node's lowering (ir::lower_subgraph()): statements
    // that write temporaries (Program::add_temporary(), owned values only),
    // and by statement the value written in terms of them (-1 where a
    // statement has none; empty when no statement has). `statements` holds
    // the same values with the temporaries inlined, which every consumer
    // but the emitter reads; the emitter computes a temporary once per point
    // and offset, or in a buffer (Schedule::Buffer).
    std::vector<Statement> locals;
    std::vector<Ref> local_values;
    // The temporaries are computed into storage first, by a kernel of their
    // own (declib_partials_<step>), with their ghost layers exchanged, and
    // the statements read them there: for a gather-form adjoint whose
    // expanded statements reach beyond the ghost layers of the fields they
    // read (ir::GatherLocals). `statements` holds the expanded values all
    // the same, for the consumers that read the whole expression (they
    // check its reach: generated assembly refuses such a step), unless
    // these are too large to write out (GatherLocals::max_expanded): then
    // the values in terms of the temporaries.
    bool stored = false;
    // Of a stored derivative: the field of its direction, which changes from one application at a state to the next
    // (-1: none). The temporaries that do not depend on it stay in storage between these (stored_passes()).
    int direction = -1;
    // The statements read beyond the ghost layers next to walls only (NodeBuilder::set_clamps_at_walls()): what is
    // derived from their expanded values, a matrix, may clamp its reads as well.
    bool clamps = false;
};

// The value that the kernels compute for term t of reduction r of step s (Reduction::stored_terms).
Ref term_value(const Step& s, const Reduction& r, std::size_t t);
// The number of reductions of step s that are computed before its temporaries are stored.
std::size_t reductions_first(const Step& s);

// Temporaries of a step that are stored together before its statements run (stored_passes(), group.hpp).
struct StoredPass {
    enum : unsigned { Owned = 1, Outside = 2, Exterior = 4 };
    std::vector<Statement> statements;
    // The values of the output that need them: Owned, or else those of the outside cells (Region::Kind::Outside), the
    // exterior values or both.
    unsigned serves = Owned;
    bool varies = false; // they depend on the direction of the derivative (Step::direction)
};

class Program {
public:
    Program(std::string name, int dim) : name_(std::move(name)), dim_(dim) {}
    ~Program();
    Program(Program&&) noexcept;
    Program& operator=(Program&&) noexcept;
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;

    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    [[nodiscard]] int dimension() const noexcept { return dim_; }

    // ---- fields
    // A field of a form space (argument, parameter or node value).
    int add_form_field(Role role, const SpacePtr& space, int argument, int node, std::string what);
    // A value of a node inside another node's lowering (ir::lower_subgraph()):
    // a Value field no step writes, named u0, u1, ..., with node -2, -3, ...
    // (never a node of the graph). Its reads are inlined; only guards keep it.
    // With group >= 0, its Field::local_group (Program::new_local_group()).
    int add_temporary(const SpacePtr& space, std::string what, int group = -1);
    // A new group of temporaries (Field::local_group).
    int new_local_group() { return local_groups_++; }
    // A form a node's lowering holds (a Parameter field with node -1, fixed):
    // its values, natural boundary data and exterior values read like those
    // of a parameter of the graph (natural data the lowering computed once,
    // with_natural_values()). The program keeps the form alive. With `fixed`
    // false its exterior values may come and go between evaluations: the
    // lowering reads them and their flag (exterior_flag()).
    int add_held_form(std::shared_ptr<const Form> form, std::string what, bool fixed = true);
    // A coefficient field: `v` (a global or ghosted local vector on `dm`),
    // one per vector: the same vector gives the same field.
    int add_coefficient(Vec v, DM dm, bool local, std::string what);
    [[nodiscard]] const std::vector<Field>& fields() const noexcept { return fields_; }
    [[nodiscard]] const Field& field(int f) const { return fields_.at(static_cast<std::size_t>(f)); }
    void set_exterior(int f, Exterior e) { fields_.at(static_cast<std::size_t>(f)).exterior = e; }
    // Marks a Value field whose step writes statements on Region::Kind::Outside: its data are natural
    // boundary data only (no exterior values), computed by the program.
    void set_written_outside(int f, const DataWrite& w = {})
    {
        Field& fd = fields_.at(static_cast<std::size_t>(f));
        fd.exterior = Exterior::Data;
        fd.written_outside = true;
        fd.outside_faces = w.faces;
        fd.outside_fold = w.fold;
        fd.outside_owned = w.owned;
        fd.outside_layers = w.layers;
        fd.outside_always = w.always;
        fd.outside_triggers = w.triggers;
    }
    // Marks a Value field whose step writes statements on Region::Kind::Exterior (ExteriorWrite).
    void set_written_exterior(int f, bool always, std::vector<int> triggers, bool beside = false)
    {
        Field& fd = fields_.at(static_cast<std::size_t>(f));
        fd.written_exterior = true;
        fd.exterior_always = always;
        fd.exterior_triggers = std::move(triggers);
        fd.exterior_beside = beside;
    }
    void set_parameter_form(int f, const Form* form, bool fixed = false)
    {
        fields_.at(static_cast<std::size_t>(f)).form = form;
        fields_.at(static_cast<std::size_t>(f)).fixed = fixed;
    }

    // ---- scalar DAG (hash-consed, with the simplifications that are exact
    // in floating point: 1 x = x, (-1) x = -x, a + (-b) = a - b, ...)
    Ref constant(Scalar c);
    Ref scalar(Scalar value); // a new run-time scalar with this value
    // A new run-time scalar that a reduction computes (Reduction::scalar is
    // node(r).index); it reads 0 until then.
    Ref reduced_scalar() { return scalar(0); }
    // 1 where the form bound to `field` has exterior values, else 0: a
    // run-time scalar that launches set from their inputs (exterior_flags()),
    // the constant where may_have_exterior_values() decides it.
    Ref exterior_flag(int field);
    Ref read(int field, unsigned stratum, int component, Offset offset = {0, 0, 0});
    // The exterior values of the field there (Access::exterior); the constant
    // 0 for a field whose exterior values are zero (may_have_exterior_values()).
    Ref read_exterior(int field, unsigned stratum, int component, Offset offset = {0, 0, 0});
    // read() or read_exterior() as `a` says, at a.offset plus `shift`, from field `field`.
    Ref read_like(const Access& a, int field, const Offset& shift = {0, 0, 0});
    Ref negate(Ref a);
    Ref add(Ref a, Ref b);
    Ref subtract(Ref a, Ref b);
    Ref multiply(Ref a, Ref b);
    Ref divide(Ref a, Ref b);
    Ref function(PointwiseFunction f, Ref a);
    Ref power(Ref a, Scalar exponent);
    Ref binary(PointwiseBinary op, Ref a, Ref b);
    // a where p + offset is in the domain of `stratum` of `field`'s grid
    // along the axes in `axes` (GuardSpec), else 0.
    Ref guard(Ref a, int field, unsigned stratum, Offset offset, unsigned axes = 7);
    // a where the point is a cell of `stratum` in a boundary plane of `field`'s grid (a cell of the boundary), else 0.
    Ref at_walls(Ref a, int field, unsigned stratum);
    // a, whose derivative is zero.
    Ref stop_gradient(Ref a);
    // cond >= 0 ? a : b (Op::Select).
    Ref select(Ref cond, Ref a, Ref b);
    // A table along `axis` (Table); the same values give the same table.
    int add_table(int axis, int width, bool periodic, std::vector<Scalar> values, std::string what);
    // Entry `slot` of table `t` at the point's index along its axis plus `shift`.
    Ref table(int t, int slot, int shift = 0);
    // A matrix table (Table::matrix) of `rows` rows of `cols` coefficients
    // (row-major); the same values give the same table.
    int add_matrix(int rows, int cols, std::vector<Scalar> values, std::string what);
    // The values as one Pack node (the same values give the same node).
    Ref pack(const std::vector<Ref>& values);
    // The values of a call of `f` (kept by the program) with the arguments
    // `args`, of which mode says how many there are.
    std::vector<Ref> call(const std::shared_ptr<const PointFunction>& f, CallMode mode, const std::vector<Ref>& args);
    // The same with a function of the program.
    std::vector<Ref> call(int function, CallMode mode, const std::vector<Ref>& args);
    // sum_q M(row, q) values_q for the Pack `values` (Op::Dot), M the matrix
    // table `matrix`: a constant where every value is, a * x + c where one
    // value with a nonzero coefficient is not.
    Ref dot(int matrix, int row, Ref values);
    // The same over a list of values (a Pack of them).
    Ref dot(int matrix, int row, const std::vector<Ref>& values) { return dot(matrix, row, pack(values)); }

    [[nodiscard]] const std::vector<Node>& nodes() const noexcept { return nodes_; }
    [[nodiscard]] const Node& node(Ref r) const { return nodes_.at(static_cast<std::size_t>(r)); }
    [[nodiscard]] const std::vector<Access>& accesses() const noexcept { return accesses_; }
    [[nodiscard]] const std::vector<Scalar>& scalars() const noexcept { return scalars_; }
    // The scalars of exterior_flag(): (scalar index, field).
    [[nodiscard]] const std::vector<std::pair<int, int>>& exterior_flags() const noexcept { return exterior_flags_; }
    // Coefficients that hold one value on every point of a stratum and
    // component (cell measures on uniform grids): their reads are run-time
    // scalar `scalar` instead, so kernels load nothing per point and divide
    // by them once (compile() finds them; the launches refresh the value when
    // the coefficient changes). Keys (field, stratum, component).
    using UniformKey = std::tuple<int, unsigned, int>;
    void set_uniform(int field, unsigned stratum, int component, int scalar);
    void set_scalar(int scalar, Scalar value) { scalars_.at(static_cast<std::size_t>(scalar)) = value; }
    // The scalar of a uniform coefficient, -1 if it is not one.
    [[nodiscard]] int uniform_scalar(int field, unsigned stratum, int component) const;
    [[nodiscard]] const std::map<UniformKey, int>& uniforms() const noexcept { return uniforms_; }
    [[nodiscard]] const std::vector<GuardSpec>& guards() const noexcept { return guards_; }
    [[nodiscard]] const std::vector<Table>& tables() const noexcept { return tables_; }
    [[nodiscard]] const std::vector<std::shared_ptr<const PointFunction>>& functions() const noexcept
    {
        return functions_;
    }
    [[nodiscard]] const std::vector<CallSpec>& calls() const noexcept { return calls_; }
    [[nodiscard]] const std::vector<TableAccess>& table_accesses() const noexcept { return table_accesses_; }
    [[nodiscard]] const std::vector<DotRow>& dots() const noexcept { return dots_; }
    // The values of the Pack node r.
    [[nodiscard]] std::vector<Ref> pack_values(Ref r) const
    {
        const Node& n = node(r);
        return std::vector<Ref>(n.list, n.list + n.count);
    }

    // ---- steps and outputs
    void add_step(Step s);
    [[nodiscard]] const std::vector<Step>& steps() const noexcept { return steps_; }
    // The steps in another order: `order` lists their indices, each once, every
    // step after those whose values it reads.
    void order_steps(const std::vector<int>& order);
    // Step i with other statements for the same values, and with the fields that say whether its value has a data part
    // and exterior values (Field::outside_triggers, exterior_triggers) given by `out`. (member_data.hpp)
    void replace_step(std::size_t i, Step s, Field out);
    void add_output(int field) { outputs_.push_back(field); }
    [[nodiscard]] const std::vector<int>& outputs() const noexcept { return outputs_; }

    // ---- the matrix a fill kernel assembles (src/ir/assemble.hpp): rows on
    // the values of `row_field`, columns on those of the fields the terms read.
    void set_fill(int row_field, std::vector<FillRow> rows);
    [[nodiscard]] int fill_field() const noexcept { return fill_field_; }
    [[nodiscard]] const std::vector<FillRow>& fill() const noexcept { return fill_; }
    // Drops the steps and outputs (a program of a fill alone).
    void clear_steps()
    {
        steps_.clear();
        outputs_.clear();
        passes_.clear();
    }
    // The passes of step s's stored temporaries (stored_passes(), group.hpp), found once and dropped with any change
    // of the steps.
    const std::vector<StoredPass>& passes_of(int s) const;
    // Frees the nodes. The fields, the accesses, and the points and regions of the statements and of passes_of() stay;
    // what remains names no value (CompiledProgram::release_expressions()).
    void release_expressions();

    // ---- schedule overrides, by graph node (Schedule::Auto when not set)
    void set_schedule(int node, Schedule s)
    {
        if (s == Schedule::Auto)
            schedule_.erase(node);
        else
            schedule_[node] = s;
    }
    [[nodiscard]] Schedule schedule(int node) const
    {
        auto it = schedule_.find(node);
        return it == schedule_.end() ? Schedule::Auto : it->second;
    }
    [[nodiscard]] const std::map<int, Schedule>& schedules() const noexcept { return schedule_; }

    // Drops the nodes that no step uses (the terms that derivatives and rewrites left behind, most of them) and the
    // tables that find equal nodes. Refs change; their order does not. For a program that is complete.
    // With `share_divisions`, quotients with one denominator b become products with one reciprocal 1 / b, and those
    // by a number products with its reciprocal: a division takes as long as several products. Values change by
    // round-off. `also`: steps kept outside the program (replace_step()), whose Refs change with it.
    void compact(bool share_divisions = false, const std::vector<Step*>& also = {});

    // Keeps `p` alive as long as the program (the operators the steps refer to).
    void hold(std::shared_ptr<const void> p) { held_.push_back(std::move(p)); }

    // Number of lowered and opaque steps.
    [[nodiscard]] int lowered_steps() const;
    [[nodiscard]] int opaque_steps() const;

    // The stable text form.
    [[nodiscard]] std::string print() const;

    // The text of expression r, with the names in `lets` for the nodes bound to them.
    // With a limit, at most that many nodes are spelled out and the rest
    // prints as "..." (comments in generated code: an unnamed DAG prints as a
    // tree, exponentially long for the deep expressions of the extrusion).
    [[nodiscard]] std::string print(Ref r, const std::map<Ref, std::string>& lets = {},
                                    std::size_t limit = 0) const;

private:
    Ref intern(Node n);
    Ref access(int field, unsigned stratum, int component, Offset offset, bool exterior);

    std::string name_;
    int dim_;
    int local_groups_ = 0;
    std::vector<Field> fields_;
    std::vector<Node> nodes_;
    // The nodes that intern() finds again: a hash table with open addressing of a power of two slots (-1: free) that
    // compares with the nodes themselves, as an expression can have more than ten million of them.
    std::vector<Ref> index_;
    std::size_t indexed_ = 0;
    std::vector<Access> accesses_;
    std::unordered_map<Access, int, KeyHash> access_index_;
    std::vector<GuardSpec> guards_;
    std::unordered_map<GuardSpec, int, KeyHash> guard_index_;
    std::vector<Scalar> scalars_;
    std::vector<std::pair<int, int>> exterior_flags_;
    std::map<UniformKey, int> uniforms_;
    std::vector<Table> tables_;
    std::vector<TableAccess> table_accesses_;
    std::unordered_map<TableAccess, int, KeyHash> table_access_index_;
    std::vector<std::vector<Ref>> packs_; // moving the outer vector keeps each pack's values where they are
    std::map<std::vector<Ref>, int> pack_index_;
    std::vector<DotRow> dots_;
    std::map<DotRow, int> dot_index_;
    std::vector<std::shared_ptr<const PointFunction>> functions_;
    std::vector<CallSpec> calls_;
    std::map<CallSpec, int> call_index_;
    std::vector<Step> steps_;
    mutable std::map<int, std::vector<StoredPass>> passes_; // by step: passes_of()
    std::vector<int> outputs_;
    int fill_field_ = -1;
    std::vector<FillRow> fill_;
    std::map<int, Schedule> schedule_;
    std::vector<std::shared_ptr<const void>> held_;
};

// True for a DMStag.
bool is_stag(DM dm);

// Whether dm is a structured grid that is periodic along every axis.
bool is_periodic(DM dm);

// Whether element p of `stratum` lies outside the domain: beyond a wall of
// a non-periodic axis (index below 0 or above N - 1 along the axes the
// stratum extends along, above N along the others). N: elements per axis.
bool outside_domain(int dim, const std::array<PetscInt, 3>& N, const std::array<bool, 3>& periodic, unsigned stratum,
                    const std::array<int, 3>& p);
// Whether p lies outside the domain or in a boundary plane (index 0 or N along a non-periodic axis the
// stratum does not extend along): the cells of Region::Kind::ExteriorBoundary.
bool at_boundary(int dim, const std::array<PetscInt, 3>& N, const std::array<bool, 3>& periodic, unsigned stratum,
                 const std::array<int, 3>& p);

// The stratum masks (axes) of a DMStag of dimension `dim` that carry values.
unsigned strata_of(DM dm, int dim);

// The name of a stratum: v for vertices, otherwise its axes (x, xy, xyz, ...).
std::string stratum_name(unsigned axes);

} // namespace ir
} // namespace declib
