#include "ir/program.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <charconv>
#include <cstring>
#include <functional>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>

#include "declib/core/error.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_grid.hpp"
#include "ir/group.hpp"
#include <petscdmstag.h>

namespace declib::ir {

namespace {

std::uint64_t bits(Scalar v)
{
    double d = static_cast<double>(PetscRealPart(v));
    std::uint64_t u;
    std::memcpy(&u, &d, sizeof u);
    return u;
}

// The shortest text that reads back as v.
std::string number(Scalar v)
{
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof buf, static_cast<double>(PetscRealPart(v)));
    return std::string(buf, r.ptr);
}

const char* function_text(int f)
{
    switch (static_cast<PointwiseFunction>(f)) {
    case PointwiseFunction::Exp: return "exp";
    case PointwiseFunction::Log: return "log";
    case PointwiseFunction::Sqrt: return "sqrt";
    case PointwiseFunction::Sin: return "sin";
    case PointwiseFunction::Cos: return "cos";
    case PointwiseFunction::Tan: return "tan";
    case PointwiseFunction::Asin: return "asin";
    case PointwiseFunction::Acos: return "acos";
    case PointwiseFunction::Atan: return "atan";
    case PointwiseFunction::Sinh: return "sinh";
    case PointwiseFunction::Cosh: return "cosh";
    case PointwiseFunction::Tanh: return "tanh";
    case PointwiseFunction::Abs: return "abs";
    case PointwiseFunction::Sign: return "sign";
    case PointwiseFunction::Step: return "step";
    }
    return "?";
}

const char* binary_text(int op)
{
    switch (static_cast<PointwiseBinary>(op)) {
    case PointwiseBinary::Add: return "add";
    case PointwiseBinary::Subtract: return "subtract";
    case PointwiseBinary::Multiply: return "multiply";
    case PointwiseBinary::Divide: return "divide";
    case PointwiseBinary::Power: return "pow";
    case PointwiseBinary::Atan2: return "atan2";
    case PointwiseBinary::Min: return "min";
    case PointwiseBinary::Max: return "max";
    }
    return "?";
}

const char* role_text(Role r)
{
    switch (r) {
    case Role::Argument: return "argument";
    case Role::Parameter: return "parameter";
    case Role::Coefficient: return "coefficient";
    case Role::Value: return "value";
    }
    return "?";
}

std::string offset_text(const Offset& o)
{
    std::string s = "p";
    static const char axis[3] = {'x', 'y', 'z'};
    for (int a = 0; a < 3; ++a) {
        if (o[static_cast<std::size_t>(a)] == 0) continue;
        const int v = o[static_cast<std::size_t>(a)];
        s += v > 0 ? '+' : '-';
        if (std::abs(v) != 1) s += std::to_string(std::abs(v));
        s += axis[a];
    }
    return s;
}

bool is_atom(Op op) { return op == Op::Constant || op == Op::Scalar || op == Op::Read || op == Op::Table; }

// Binding strength of the printed form of a node.
int precedence(const Node& n)
{
    switch (n.op) {
    case Op::Add:
    case Op::Subtract: return 1;
    case Op::Multiply:
    case Op::Divide: return 2;
    case Op::Negate: return 3;
    case Op::Constant: return PetscRealPart(n.value) < 0 ? 3 : 4;
    default: return 4;
    }
}

} // namespace

bool outside_domain(int dim, const std::array<PetscInt, 3>& N, const std::array<bool, 3>& periodic, unsigned stratum,
                    const std::array<int, 3>& p)
{
    for (int a = 0; a < dim; ++a) {
        const auto ua = static_cast<std::size_t>(a);
        if (periodic[ua]) continue;
        const int top = static_cast<int>(N[ua]) - (((stratum >> a) & 1u) ? 1 : 0);
        if (p[ua] < 0 || p[ua] > top) return true;
    }
    return false;
}

bool at_boundary(int dim, const std::array<PetscInt, 3>& N, const std::array<bool, 3>& periodic, unsigned stratum,
                 const std::array<int, 3>& p)
{
    for (int a = 0; a < dim; ++a) {
        const auto ua = static_cast<std::size_t>(a);
        if (periodic[ua]) continue;
        const bool along = ((stratum >> a) & 1u) != 0;
        const int n = static_cast<int>(N[ua]);
        if (along ? (p[ua] < 0 || p[ua] > n - 1) : (p[ua] <= 0 || p[ua] >= n)) return true;
    }
    return false;
}

bool is_stag(DM dm)
{
    if (!dm) return false;
    PetscBool stag = PETSC_FALSE;
    DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(dm), DMSTAG, &stag));
    return stag == PETSC_TRUE;
}

bool is_periodic(DM dm)
{
    if (!is_stag(dm)) return false;
    DMBoundaryType along[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    PetscInt n = 0;
    DECLIB_PETSC(DMGetDimension(dm, &n));
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &along[0], n > 1 ? &along[1] : nullptr, n > 2 ? &along[2] : nullptr));
    return std::all_of(along, along + 3, [](DMBoundaryType t) { return t == DM_BOUNDARY_PERIODIC; });
}

unsigned strata_of(DM dm, int dim)
{
    const auto slots = stag::detail::slots_of(dm, dim);
    unsigned m = 0;
    for (unsigned axes = 0; axes < (1u << dim); ++axes)
        if (slots.s[stag::detail::stratum_index(axes, dim)][0] >= 0) m |= 1u << axes;
    return m;
}

std::string stratum_name(unsigned axes)
{
    if (axes == 0) return "v";
    std::string s;
    static const char axis[3] = {'x', 'y', 'z'};
    for (int a = 0; a < 3; ++a)
        if ((axes >> a) & 1u) s += axis[a];
    return s;
}

Program::~Program()
{
    for (auto& f : fields_)
        if (f.vec) VecDestroy(&f.vec);
}

Program::Program(Program&&) noexcept = default;

Program& Program::operator=(Program&& o) noexcept
{
    if (this != &o) {
        for (auto& f : fields_)
            if (f.vec) VecDestroy(&f.vec);
        name_ = std::move(o.name_);
        dim_ = o.dim_;
        fields_ = std::move(o.fields_);
        nodes_ = std::move(o.nodes_);
        index_ = std::move(o.index_);
        indexed_ = std::exchange(o.indexed_, 0);
        accesses_ = std::move(o.accesses_);
        access_index_ = std::move(o.access_index_);
        guards_ = std::move(o.guards_);
        guard_index_ = std::move(o.guard_index_);
        scalars_ = std::move(o.scalars_);
        exterior_flags_ = std::move(o.exterior_flags_);
        uniforms_ = std::move(o.uniforms_);
        tables_ = std::move(o.tables_);
        table_accesses_ = std::move(o.table_accesses_);
        table_access_index_ = std::move(o.table_access_index_);
        packs_ = std::move(o.packs_);
        pack_index_ = std::move(o.pack_index_);
        dots_ = std::move(o.dots_);
        dot_index_ = std::move(o.dot_index_);
        steps_ = std::move(o.steps_);
        passes_ = std::move(o.passes_);
        outputs_ = std::move(o.outputs_);
        fill_field_ = o.fill_field_;
        fill_ = std::move(o.fill_);
        schedule_ = std::move(o.schedule_);
        held_ = std::move(o.held_);
        o.fields_.clear();
    }
    return *this;
}

int Program::add_form_field(Role role, const SpacePtr& space, int argument, int node, std::string what)
{
    Field f;
    f.role = role;
    f.space = space;
    f.dm = grid_of(*space);
    f.ncomp = space->type().bundle.rank();
    // Forms of other spaces (global scalars) are only read and written by opaque steps.
    PetscInt dmdim = -1;
    if (is_stag(f.dm)) DECLIB_PETSC(DMGetDimension(f.dm, &dmdim));
    if (dmdim == dim_) f.strata = strata_of(f.dm, dim_);
    f.argument = argument;
    f.node = node;
    f.exterior = role == Role::Value || space->is_boundary() ? Exterior::Zero : Exterior::Data;
    f.what = std::move(what);
    int count = 0;
    for (const auto& g : fields_)
        if (g.role == role) ++count;
    switch (role) {
    case Role::Argument: f.name = "a" + std::to_string(argument); break;
    case Role::Parameter: f.name = "q" + std::to_string(count); break;
    case Role::Value: f.name = "t" + std::to_string(node); break;
    case Role::Coefficient: throw Error("ir::Program: coefficients are added with add_coefficient()");
    }
    fields_.push_back(std::move(f));
    return static_cast<int>(fields_.size()) - 1;
}

int Program::add_temporary(const SpacePtr& space, std::string what, int group)
{
    int count = 0;
    for (const auto& g : fields_)
        if (g.role == Role::Value && g.node <= -2) ++count;
    const int f = add_form_field(Role::Value, space, -1, -2 - count, std::move(what));
    fields_[static_cast<std::size_t>(f)].name = "u" + std::to_string(count);
    fields_[static_cast<std::size_t>(f)].local_group = group;
    return f;
}

int Program::add_held_form(std::shared_ptr<const Form> form, std::string what, bool fixed)
{
    for (std::size_t i = 0; i < fields_.size(); ++i)
        if (fields_[i].role == Role::Parameter && fields_[i].node == -1 && fields_[i].form == form.get())
            return static_cast<int>(i);
    const int f = add_form_field(Role::Parameter, form->space_ptr(), -1, -1, std::move(what));
    set_parameter_form(f, form.get(), fixed);
    hold(std::move(form));
    return f;
}

int Program::add_coefficient(Vec v, DM dm, bool local, std::string what)
{
    for (std::size_t i = 0; i < fields_.size(); ++i)
        if (fields_[i].role == Role::Coefficient && fields_[i].vec == v) return static_cast<int>(i);
    Field f;
    f.role = Role::Coefficient;
    f.exterior = Exterior::Zero;
    f.dm = dm;
    PetscInt dof[4] = {0, 0, 0, 0};
    DECLIB_PETSC(DMStagGetDOF(dm, &dof[0], &dof[1], &dof[2], &dof[3]));
    f.ncomp = 1;
    for (PetscInt d : dof) f.ncomp = std::max(f.ncomp, static_cast<int>(d));
    f.strata = strata_of(dm, dim_);
    f.local = local;
    f.what = std::move(what);
    DECLIB_PETSC(PetscObjectReference(reinterpret_cast<PetscObject>(v)));
    f.vec = v;
    int count = 0;
    for (const auto& g : fields_)
        if (g.role == Role::Coefficient) ++count;
    f.name = "c" + std::to_string(count);
    fields_.push_back(std::move(f));
    return static_cast<int>(fields_.size()) - 1;
}

Ref Program::intern(Node n)
{
    const auto key = [](const Node& m) { return std::make_tuple(static_cast<int>(m.op), m.a, m.b, m.index, bits(m.value)); };
    // The slot of a node with this key, or the free one for it.
    const auto slot = [&](const auto& k) {
        const std::uint64_t h = static_cast<std::uint64_t>(KeyHash{}(k)) * 0x9e3779b97f4a7c15u;
        std::size_t i = static_cast<std::size_t>(h >> 32) & (index_.size() - 1);
        while (index_[i] >= 0 && key(nodes_[static_cast<std::size_t>(index_[i])]) != k) i = (i + 1) & (index_.size() - 1);
        return i;
    };
    if (3 * (indexed_ + 1) > 2 * index_.size()) {
        std::vector<Ref> old(std::max<std::size_t>(64, 2 * index_.size()), -1);
        old.swap(index_);
        for (Ref r : old)
            if (r >= 0) index_[slot(key(nodes_[static_cast<std::size_t>(r)]))] = r;
    }
    const std::size_t at = slot(key(n));
    if (index_[at] >= 0) return index_[at];
    nodes_.push_back(n);
    ++indexed_;
    return index_[at] = static_cast<Ref>(nodes_.size()) - 1;
}

Ref Program::constant(Scalar c) { return intern(Node{Op::Constant, -1, -1, 0, c}); }

Ref Program::scalar(Scalar value)
{
    scalars_.push_back(value);
    return intern(Node{Op::Scalar, -1, -1, static_cast<int>(scalars_.size()) - 1, 0});
}

bool on_boundary(const Field& f) { return f.space && f.space->is_boundary(); }

DM grid_of(const FormSpace& space)
{
    return space.is_boundary() ? detail::boundary_grid_space(space)->dm() : space.dm();
}

bool may_have_exterior_values(const Field& f)
{
    if (on_boundary(f)) return false;
    switch (f.role) {
    case Role::Argument: return true;
    case Role::Parameter: return !f.fixed || !f.form || f.form->has_exterior_values();
    case Role::Value: return f.written_exterior || (f.exterior == Exterior::Data && !f.written_outside);
    case Role::Coefficient: return false;
    }
    return false;
}

void Program::set_uniform(int field, unsigned stratum, int component, int scalar)
{
    uniforms_[{field, stratum, component}] = scalar;
}

int Program::uniform_scalar(int field, unsigned stratum, int component) const
{
    const auto u = uniforms_.find({field, stratum, component});
    return u == uniforms_.end() ? -1 : u->second;
}

Ref Program::exterior_flag(int field)
{
    const Field& f = this->field(field);
    if (!may_have_exterior_values(f)) return constant(0);
    if (f.role == Role::Parameter && f.fixed && f.form) return constant(f.form->has_exterior_values() ? 1 : 0);
    for (const auto& [s, g] : exterior_flags_)
        if (g == field) return intern(Node{Op::Scalar, -1, -1, s, 0});
    const Ref r = scalar(0);
    exterior_flags_.emplace_back(node(r).index, field);
    return r;
}

Ref Program::read_exterior(int field, unsigned stratum, int component, Offset offset)
{
    if (!may_have_exterior_values(this->field(field))) return constant(0);
    return access(field, stratum, component, offset, true);
}

Ref Program::access(int field, unsigned stratum, int component, Offset offset, bool exterior)
{
    const Field& f = this->field(field);
    if (!((f.strata >> stratum) & 1u))
        throw Error("ir::Program: field " + f.name + " has no values on stratum " + stratum_name(stratum));
    if (component < 0 || component >= f.ncomp)
        throw Error("ir::Program: field " + f.name + " has no component " + std::to_string(component));
    for (int a = dim_; a < 3; ++a)
        if (offset[static_cast<std::size_t>(a)] != 0) throw Error("ir::Program: offset along a missing axis");
    const Access acc{field, stratum, component, offset, exterior};
    auto it = access_index_.find(acc);
    int k;
    if (it == access_index_.end()) {
        accesses_.push_back(acc);
        k = static_cast<int>(accesses_.size()) - 1;
        access_index_.emplace(acc, k);
    } else {
        k = it->second;
    }
    return intern(Node{Op::Read, -1, -1, k, 0});
}

Ref Program::read_like(const Access& a, int field, const Offset& shift)
{
    Offset o;
    for (std::size_t ax = 0; ax < 3; ++ax) o[ax] = a.offset[ax] + shift[ax];
    return a.exterior ? read_exterior(field, a.stratum, a.component, o) : read(field, a.stratum, a.component, o);
}

Ref Program::read(int field, unsigned stratum, int component, Offset offset)
{
    return access(field, stratum, component, offset, false);
}

void Program::compact(bool share_divisions, const std::vector<Step*>& also)
{
    passes_.clear();
    index_ = {}; // (Gigabytes of nodes are not copied with their index still there.)
    indexed_ = 0;
    pack_index_.clear();
    std::vector<Ref*> roots;
    const auto add = [&](Ref& r) {
        if (r >= 0) roots.push_back(&r);
    };
    const auto add_step = [&](Step& s) {
        for (auto* statements : {&s.statements, &s.locals})
            for (auto& t : *statements) add(t.value);
        for (auto& r : s.reductions)
            for (auto& t : r.terms) add(t.value);
        for (auto& r : s.reductions)
            for (Ref& t : r.stored_terms) add(t);
        for (auto& r : s.local_values) add(r);
    };
    for (auto& s : steps_) add_step(s);
    for (Step* s : also) add_step(*s);
    for (auto& row : fill_)
        for (auto& t : row.terms) add(t.coef);
    RefSet used;
    std::vector<Ref> stack;
    for (const Ref* r : roots)
        if (used.insert(*r)) stack.push_back(*r);
    std::vector<Ref> to(nodes_.size(), -1); // 0: used; then the new Ref
    while (!stack.empty()) {
        const Ref r = stack.back();
        stack.pop_back();
        to[static_cast<std::size_t>(r)] = 0;
        for (Ref c : operands(nodes_[static_cast<std::size_t>(r)]))
            if (c >= 0 && used.insert(c)) stack.push_back(c);
    }
    // The values that a condition depends on, through the temporaries of the steps too.
    std::vector<bool> decides(share_divisions ? nodes_.size() : 0, false);
    if (share_divisions) {
        std::map<int, std::vector<Ref>> locals; // values by temporary
        const auto locals_of = [&](const Step& s) {
            for (const auto& t : s.locals) locals[t.field].push_back(t.value);
        };
        for (const auto& s : steps_) locals_of(s);
        for (const Step* s : also) locals_of(*s);
        const auto push = [&](Ref r) {
            if (r < 0 || decides[static_cast<std::size_t>(r)]) return;
            decides[static_cast<std::size_t>(r)] = true;
            stack.push_back(r);
        };
        for (std::size_t r = 0; r < nodes_.size(); ++r) {
            if (to[r] != 0) continue;
            const Node& n = nodes_[r];
            if (n.op == Op::Select) push(n.index);
            // The jumps of Step and Sign, the derivatives of a minimum, a maximum and an absolute value.
            if (n.op == Op::Function && (n.index == static_cast<int>(PointwiseFunction::Step) ||
                                         n.index == static_cast<int>(PointwiseFunction::Sign)))
                push(n.a);
        }
        while (!stack.empty()) {
            const Node& n = nodes_[static_cast<std::size_t>(stack.back())];
            stack.pop_back();
            for (Ref c : operands(n)) push(c);
            if (n.op != Op::Read) continue;
            if (const auto it = locals.find(accesses_[static_cast<std::size_t>(n.index)].field); it != locals.end())
                for (Ref c : it->second) push(c);
        }
    }
    const auto shares = [&](std::size_t r) {
        return share_divisions && nodes_[r].op == Op::Divide && !decides[r];
    };
    // By denominator: how many quotients have it.
    std::vector<int> quotients(share_divisions ? nodes_.size() : 0, 0);
    for (std::size_t r = 0; r < quotients.size(); ++r)
        if (to[r] == 0 && shares(r)) ++quotients[static_cast<std::size_t>(nodes_[r].b)];
    std::vector<Node> kept;
    kept.reserve(static_cast<std::size_t>(std::count_if(to.begin(), to.end(), [](Ref r) { return r == 0; })));
    std::unordered_map<Ref, Ref> reciprocals; // by denominator, both in `kept`
    const auto moved = [&](Ref r) { return r >= 0 ? to[static_cast<std::size_t>(r)] : r; };
    for (std::size_t r = 0; r < nodes_.size(); ++r) {
        if (to[r] < 0) continue;
        // (Operands come before the nodes that use them.)
        Node n = nodes_[r];
        n.a = moved(n.a);
        n.b = moved(n.b);
        if (n.op == Op::Select) n.index = moved(n.index);
        if (n.op == Op::Pack)
            for (Ref& c : packs_[static_cast<std::size_t>(n.index)]) c = moved(c); // where n.list points
        if (shares(r)) {
            const Node& d = kept[static_cast<std::size_t>(n.b)];
            const bool number = d.op == Op::Constant && std::isnormal(PetscRealPart(Scalar(1) / d.value));
            const bool reciprocal = kept[static_cast<std::size_t>(n.a)].op == Op::Constant && kept[static_cast<std::size_t>(n.a)].value == Scalar(1);
            if (number || quotients[static_cast<std::size_t>(nodes_[r].b)] > 1) {
                const auto [at, fresh] = reciprocals.try_emplace(n.b, static_cast<Ref>(kept.size()));
                if (fresh && number) {
                    kept.push_back(Node{Op::Constant, -1, -1, 0, Scalar(1) / d.value});
                } else if (fresh) {
                    // (The number 1 of every reciprocal is a node of its own: nothing is computed for it.)
                    kept.push_back(Node{Op::Constant, -1, -1, 0, Scalar(1)});
                    at->second = static_cast<Ref>(kept.size());
                    kept.push_back(Node{Op::Divide, at->second - 1, n.b, 0, 0});
                }
                if (reciprocal) {
                    to[r] = at->second;
                    continue;
                }
                n.op = Op::Multiply;
                n.b = at->second;
            }
        }
        to[r] = static_cast<Ref>(kept.size());
        kept.push_back(n);
    }
    kept.shrink_to_fit();
    nodes_ = std::move(kept);
    for (Ref* r : roots) *r = moved(*r);
}

void Program::release_expressions()
{
    nodes_ = {};
    index_ = {};
    indexed_ = 0;
    packs_ = {};
    pack_index_.clear();
}

Ref Program::negate(Ref a)
{
    const Node& n = node(a);
    if (n.op == Op::Constant) return constant(-n.value);
    if (n.op == Op::Negate) return n.a;
    return intern(Node{Op::Negate, a, -1, 0, 0});
}

Ref Program::add(Ref a, Ref b)
{
    if (node(b).op == Op::Negate) return subtract(a, node(b).a);
    if (node(a).op == Op::Negate) return subtract(b, node(a).a);
    if (a > b) std::swap(a, b);
    return intern(Node{Op::Add, a, b, 0, 0});
}

Ref Program::subtract(Ref a, Ref b)
{
    if (node(b).op == Op::Negate) return add(a, node(b).a);
    return intern(Node{Op::Subtract, a, b, 0, 0});
}

Ref Program::multiply(Ref a, Ref b)
{
    auto is = [&](Ref r, Scalar c) { return node(r).op == Op::Constant && node(r).value == c; };
    if (is(a, 1)) return b;
    if (is(b, 1)) return a;
    if (is(a, -1)) return negate(b);
    if (is(b, -1)) return negate(a);
    if (a > b) std::swap(a, b);
    return intern(Node{Op::Multiply, a, b, 0, 0});
}

Ref Program::divide(Ref a, Ref b)
{
    if (node(b).op == Op::Constant && node(b).value == Scalar(1)) return a;
    return intern(Node{Op::Divide, a, b, 0, 0});
}

Ref Program::function(PointwiseFunction f, Ref a) { return intern(Node{Op::Function, a, -1, static_cast<int>(f), 0}); }

Ref Program::power(Ref a, Scalar exponent) { return intern(Node{Op::Power, a, -1, 0, exponent}); }

Ref Program::guard(Ref a, int field, unsigned stratum, Offset offset, unsigned axes)
{
    // Only the axes of the grid count (ownership and the ghosted box are checked along every axis).
    const unsigned owned = axes & guard_owned, ghosted = axes & guard_ghosted, outside = axes & guard_outside;
    const unsigned clamped = axes & guard_clamped;
    axes &= (1u << dim_) - 1u;
    if (axes == 0 && !owned && !ghosted && !outside && !clamped) return a;
    if (owned || outside) axes = (1u << dim_) - 1u;
    const GuardSpec g{field, stratum, offset, (axes == (1u << dim_) - 1u ? 7u : axes) | owned | ghosted | outside | clamped};
    auto it = guard_index_.find(g);
    if (it == guard_index_.end()) {
        guards_.push_back(g);
        it = guard_index_.emplace(g, static_cast<int>(guards_.size()) - 1).first;
    }
    return intern(Node{Op::Guard, a, -1, it->second, 0});
}

Ref Program::at_walls(Ref a, int field, unsigned stratum)
{
    DM dm = this->field(field).dm;
    PetscInt N[3] = {1, 1, 1};
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
    std::vector<Ref> conditions; // from the first axis on
    for (int ax = 0; ax < dim_; ++ax) {
        if (((stratum >> ax) & 1u) || bt[ax] == DM_BOUNDARY_PERIODIC) continue;
        std::vector<Scalar> ends(static_cast<std::size_t>(N[ax]) + 1, 0);
        ends.front() = ends.back() = 1;
        conditions.push_back(subtract(table(add_table(ax, 1, false, std::move(ends), "1 at the walls"), 0), constant(0.5)));
    }
    // Zero away from the walls already?
    Ref rest = a;
    std::size_t k = 0;
    for (; k < conditions.size() && node(rest).op == Op::Select && node(rest).index == conditions[k]; ++k) rest = node(rest).b;
    if (k == conditions.size() && rest == constant(0)) return a;
    Ref r = constant(0);
    for (std::size_t c = conditions.size(); c-- > 0;) r = select(conditions[c], a, r);
    return r;
}

int Program::add_table(int axis, int width, bool periodic, std::vector<Scalar> values, std::string what)
{
    if (axis < 0 || axis >= dim_) throw Error("ir::Program: a table along a missing axis");
    if (width < 1 || values.size() % static_cast<std::size_t>(width) != 0)
        throw Error("ir::Program: a table's values are not a whole number of rows");
    for (std::size_t t = 0; t < tables_.size(); ++t) {
        const Table& o = tables_[t];
        if (!o.matrix && o.axis == axis && o.width == width && o.periodic == periodic && o.values == values)
            return static_cast<int>(t);
    }
    Table t;
    t.name = "T" + std::to_string(tables_.size());
    t.what = std::move(what);
    t.axis = axis;
    t.width = width;
    t.count = static_cast<int>(values.size() / static_cast<std::size_t>(width));
    t.periodic = periodic;
    t.values = std::move(values);
    tables_.push_back(std::move(t));
    return static_cast<int>(tables_.size()) - 1;
}

Ref Program::table(int t, int slot, int shift)
{
    const Table& tb = tables_.at(static_cast<std::size_t>(t));
    if (slot < 0 || slot >= tb.width) throw Error("ir::Program: table " + tb.name + " has no slot " + std::to_string(slot));
    const TableAccess acc{t, slot, shift};
    auto it = table_access_index_.find(acc);
    if (it == table_access_index_.end()) {
        table_accesses_.push_back(acc);
        it = table_access_index_.emplace(acc, static_cast<int>(table_accesses_.size()) - 1).first;
    }
    return intern(Node{Op::Table, -1, -1, it->second, 0});
}

int Program::add_matrix(int rows, int cols, std::vector<Scalar> values, std::string what)
{
    if (rows < 1 || cols < 1 || values.size() != static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols))
        throw Error("ir::Program: a matrix table's values are not rows x columns");
    for (std::size_t t = 0; t < tables_.size(); ++t) {
        const Table& o = tables_[t];
        if (o.matrix && o.width == cols && o.values == values) return static_cast<int>(t);
    }
    Table t;
    t.name = "T" + std::to_string(tables_.size());
    t.what = std::move(what);
    t.width = cols;
    t.count = rows;
    t.matrix = true;
    t.values = std::move(values);
    tables_.push_back(std::move(t));
    return static_cast<int>(tables_.size()) - 1;
}

Ref Program::pack(const std::vector<Ref>& values)
{
    auto it = pack_index_.find(values);
    if (it == pack_index_.end()) {
        packs_.push_back(values);
        it = pack_index_.emplace(values, static_cast<int>(packs_.size()) - 1).first;
    }
    const auto& v = packs_[static_cast<std::size_t>(it->second)];
    Node n{Op::Pack, -1, -1, it->second, 0};
    n.list = v.data();
    n.count = static_cast<int>(v.size());
    return intern(n);
}

Ref Program::dot(int matrix, int row, Ref values)
{
    const Table& t = tables_.at(static_cast<std::size_t>(matrix));
    const Node& pk = node(values);
    if (!t.matrix || pk.op != Op::Pack || pk.count != t.width || row < 0 || row >= t.count)
        throw Error("ir::Program: a dot of a pack and a matrix row that do not match");
    const Scalar* m = t.values.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(t.width);
    // The constant part, and the values with a nonzero coefficient that are not constants.
    Scalar c = 0;
    int free = 0;
    Ref x = -1;
    Scalar w = 0;
    for (int q = 0; q < pk.count; ++q) {
        if (m[q] == Scalar(0)) continue;
        const Node& e = node(pk.list[q]);
        if (e.op == Op::Constant) {
            c += m[q] * e.value;
        } else if (free++ == 0) {
            x = pk.list[q];
            w = m[q];
        }
    }
    if (free == 0) return constant(c);
    if (free == 1) {
        const Ref wx = multiply(constant(w), x);
        return c == Scalar(0) ? wx : add(wx, constant(c));
    }
    const DotRow dr{matrix, row};
    auto it = dot_index_.find(dr);
    if (it == dot_index_.end()) {
        dots_.push_back(dr);
        it = dot_index_.emplace(dr, static_cast<int>(dots_.size()) - 1).first;
    }
    return intern(Node{Op::Dot, values, -1, it->second, 0});
}

std::vector<Ref> Program::call(const std::shared_ptr<const PointFunction>& f, CallMode mode,
                               const std::vector<Ref>& args)
{
    int k = 0;
    while (k < static_cast<int>(functions_.size()) && functions_[static_cast<std::size_t>(k)] != f) ++k;
    if (k == static_cast<int>(functions_.size())) functions_.push_back(f);
    return call(k, mode, args);
}

std::vector<Ref> Program::call(int function, CallMode mode, const std::vector<Ref>& args)
{
    const PointFunction& f = *functions_.at(static_cast<std::size_t>(function));
    const CallShape shape = call_shape(f, mode);
    if (static_cast<int>(args.size()) != shape.arguments)
        throw Error("ir::Program: a call of " + f.name() + " with " + std::to_string(args.size()) +
                    " arguments, not " + std::to_string(shape.arguments));
    const CallSpec cs{function, mode};
    auto it = call_index_.find(cs);
    if (it == call_index_.end()) {
        calls_.push_back(cs);
        it = call_index_.emplace(cs, static_cast<int>(calls_.size()) - 1).first;
    }
    const Ref c = intern(Node{Op::Call, pack(args), -1, it->second, 0});
    std::vector<Ref> y;
    for (int e = 0; e < shape.values; ++e) y.push_back(intern(Node{Op::Entry, c, -1, e, 0}));
    return y;
}

CallShape call_shape(const PointFunction& f, CallMode mode)
{
    const int n = f.num_inputs(), m = f.num_outputs();
    switch (mode) {
    case CallMode::Value: return {n, m};
    case CallMode::Derivative: return {2 * n, m};
    case CallMode::Jacobian: return {n, m * n};
    case CallMode::Second: return {3 * n, m};
    case CallMode::Hessian: return {2 * n, m * n};
    }
    return {};
}

void evaluate_call(const PointFunction& f, CallMode mode, const Scalar* x, Scalar* y)
{
    const int n = f.num_inputs();
    switch (mode) {
    case CallMode::Value: f.value(x, y); break;
    case CallMode::Derivative: f.derivative(x, x + n, y); break;
    case CallMode::Jacobian: f.jacobian(x, y); break;
    case CallMode::Second: f.second_derivative(x, x + n, x + 2 * n, y); break;
    case CallMode::Hessian: f.second_derivatives(x, x + n, y); break;
    }
}

Ref Program::stop_gradient(Ref a)
{
    if (node(a).op == Op::Constant || node(a).op == Op::StopGradient) return a;
    return intern(Node{Op::StopGradient, a, -1, 0, 0});
}

Ref Program::select(Ref cond, Ref a, Ref b)
{
    if (a == b) return a;
    const Node& c = node(cond);
    if (c.op == Op::Constant) return PetscRealPart(c.value) >= 0 ? a : b;
    return intern(Node{Op::Select, a, b, cond, 0});
}

Ref Program::binary(PointwiseBinary op, Ref a, Ref b)
{
    switch (op) {
    case PointwiseBinary::Add: return add(a, b);
    case PointwiseBinary::Subtract: return subtract(a, b);
    case PointwiseBinary::Multiply: return multiply(a, b);
    case PointwiseBinary::Divide: return divide(a, b);
    default: return intern(Node{Op::Binary, a, b, static_cast<int>(op), 0});
    }
}

void Program::add_step(Step s)
{
    // Single assignment: each value of the output once per step and region,
    // and never read by the step itself.
    std::set<std::tuple<unsigned, int, int>> written;
    for (const auto& st : s.statements) {
        if (st.field != s.output) throw Error("ir::Program: a statement of step " + s.name + " writes another field");
        const Field& f = field(st.field);
        if (!((f.strata >> st.stratum) & 1u) || st.component < 0 || st.component >= f.ncomp)
            throw Error("ir::Program: step " + s.name + " writes a value its field does not have (" + f.name + "[" +
                        stratum_name(st.stratum) + ":" + std::to_string(st.component) + "], " + f.what + ")");
        if (!written.emplace(st.stratum, st.component, static_cast<int>(st.region.kind)).second)
            throw Error("ir::Program: step " + s.name + " writes " + f.name + "[" + stratum_name(st.stratum) +
                        "] twice");
    }
    steps_.push_back(std::move(s));
    passes_.clear();
}

Ref term_value(const Step& s, const Reduction& r, std::size_t t)
{
    return s.stored && t < r.stored_terms.size() && r.stored_terms[t] >= 0 ? r.stored_terms[t] : r.terms[t].value;
}

std::size_t reductions_first(const Step& s)
{
    std::size_t n = 0;
    while (n < s.reductions.size() &&
           (!s.stored || std::all_of(s.reductions[n].stored_terms.begin(), s.reductions[n].stored_terms.end(),
                                     [](Ref r) { return r < 0; })))
        ++n;
    return n;
}

const std::vector<StoredPass>& Program::passes_of(int s) const
{
    const auto [it, fresh] = passes_.try_emplace(s);
    if (fresh) it->second = stored_passes(*this, steps_.at(static_cast<std::size_t>(s)));
    return it->second;
}

void Program::replace_step(std::size_t i, Step s, Field out)
{
    Step& old = steps_.at(i);
    if (s.output != old.output) throw Error("ir::Program: a step replaced by one of another output");
    fields_.at(static_cast<std::size_t>(s.output)) = std::move(out);
    old = std::move(s);
    passes_.clear();
}

void Program::order_steps(const std::vector<int>& order)
{
    std::set<int> unwritten; // the values no step has written yet
    for (const auto& s : steps_) unwritten.insert(s.output);
    std::vector<bool> placed(steps_.size(), false);
    if (order.size() != steps_.size()) throw Error("ir::Program: an order of the steps that does not list each once");
    for (int s : order) {
        const auto i = static_cast<std::size_t>(s);
        if (s < 0 || i >= steps_.size() || placed[i])
            throw Error("ir::Program: an order of the steps that does not list each once");
        placed[i] = true;
        for (int f : steps_[i].inputs)
            if (unwritten.count(f))
                throw Error("ir::Program: step " + steps_[i].name + " ordered before the step that writes " + field(f).name);
        unwritten.erase(steps_[i].output);
    }
    std::vector<Step> steps;
    steps.reserve(steps_.size());
    for (int s : order) steps.push_back(std::move(steps_[static_cast<std::size_t>(s)]));
    steps_ = std::move(steps);
    passes_.clear();
}

void Program::set_fill(int row_field, std::vector<FillRow> rows)
{
    const Field& f = field(row_field);
    for (const auto& r : rows) {
        if (!((f.strata >> r.stratum) & 1u) || r.component < 0 || r.component >= f.ncomp)
            throw Error("ir::Program: a fill row on a value " + f.name + " does not have");
        for (const auto& t : r.terms) (void)read(t.column.field, t.column.stratum, t.column.component, t.column.offset);
    }
    fill_field_ = row_field;
    fill_ = std::move(rows);
}

int Program::lowered_steps() const
{
    int n = 0;
    for (const auto& s : steps_) n += s.lowered ? 1 : 0;
    return n;
}

int Program::opaque_steps() const { return static_cast<int>(steps_.size()) - lowered_steps(); }

std::string Program::print(Ref r, const std::map<Ref, std::string>& lets, std::size_t limit) const
{
    std::size_t spelled = 0;
    std::function<std::string(Ref, int)> text = [&](Ref k, int outer) -> std::string {
        if (auto it = lets.find(k); it != lets.end()) return it->second;
        if (limit && spelled++ >= limit) return "...";
        const Node& n = node(k);
        std::string s;
        switch (n.op) {
        case Op::Constant: s = number(n.value); break;
        case Op::Scalar: s = "s" + std::to_string(n.index); break;
        case Op::Read: {
            const Access& a = accesses_[static_cast<std::size_t>(n.index)];
            const Field& f = field(a.field);
            s = (a.exterior ? "ext " : "") + f.name + "[" + stratum_name(a.stratum);
            if (f.ncomp > 1) s += ":" + std::to_string(a.component);
            s += "](" + offset_text(a.offset) + ")";
            break;
        }
        case Op::Negate: s = "-" + text(n.a, 3); break;
        case Op::Add: s = text(n.a, 1) + " + " + text(n.b, 1); break;
        case Op::Subtract: s = text(n.a, 1) + " - " + text(n.b, 2); break;
        case Op::Multiply: s = text(n.a, 2) + " * " + text(n.b, 2); break;
        case Op::Divide: s = text(n.a, 2) + " / " + text(n.b, 3); break;
        case Op::Function: s = std::string(function_text(n.index)) + "(" + text(n.a, 0) + ")"; break;
        case Op::Power: s = "pow(" + text(n.a, 0) + ", " + number(n.value) + ")"; break;
        case Op::Binary: s = std::string(binary_text(n.index)) + "(" + text(n.a, 0) + ", " + text(n.b, 0) + ")"; break;
        case Op::Guard: {
            const GuardSpec& g = guards_[static_cast<std::size_t>(n.index)];
            if (g.axes & guard_clamped) {
                s = "clamped(" + text(n.a, 0) + ")";
                break;
            }
            std::string which;
            if ((g.axes & 7u) != 7u && (g.axes & 7u) != 0u)
                for (int ax = 0; ax < 3; ++ax)
                    if ((g.axes >> ax) & 1u) which += "xyz"[ax];
            s = std::string((g.axes & guard_outside) ? ((g.axes & guard_owned) ? "outside_owned" : "outside")
                            : (g.axes & guard_owned)     ? "owned"
                            : !(g.axes & guard_ghosted) ? "inside"
                            : (g.axes & 7u)             ? "inside_ghosted"
                                                        : "ghosted") + (which.empty() ? std::string() : "_" + which) +
                "(" + field(g.field).name + "[" + stratum_name(g.stratum) + "](" + offset_text(g.offset) + "), " +
                text(n.a, 0) + ")";
            break;
        }
        case Op::StopGradient: s = "stop_gradient(" + text(n.a, 0) + ")"; break;
        case Op::Select:
            s = "select(" + text(n.index, 0) + " >= 0, " + text(n.a, 0) + ", " + text(n.b, 0) + ")";
            break;
        case Op::Table: {
            const TableAccess& a = table_accesses_[static_cast<std::size_t>(n.index)];
            const Table& t = tables_[static_cast<std::size_t>(a.table)];
            Offset o{0, 0, 0};
            o[static_cast<std::size_t>(t.axis)] = a.shift;
            s = t.name + "[" + std::to_string(a.slot) + "](" + offset_text(o) + ")";
            break;
        }
        case Op::Pack: {
            s = "[";
            for (int q = 0; q < n.count; ++q) s += (q ? ", " : "") + text(n.list[q], 0);
            s += "]";
            break;
        }
        case Op::Dot: {
            const DotRow& d = dots_[static_cast<std::size_t>(n.index)];
            s = "dot(" + tables_[static_cast<std::size_t>(d.table)].name + "[" + std::to_string(d.row) + "], " +
                text(n.a, 0) + ")";
            break;
        }
        case Op::Call: {
            static const char* const what[5] = {"", "derivative ", "jacobian ", "second derivative ", "hessian "};
            const CallSpec& c = calls_[static_cast<std::size_t>(n.index)];
            s = what[static_cast<int>(c.mode)] + functions_[static_cast<std::size_t>(c.function)]->name() + text(n.a, 0);
            break;
        }
        case Op::Entry: s = "(" + text(n.a, 0) + ")[" + std::to_string(n.index) + "]"; break;
        }
        return precedence(n) < outer ? "(" + s + ")" : s;
    };
    return text(r, 0);
}

std::string Program::print() const
{
    std::ostringstream o;
    o << "program " << name_ << ", dimension " << dim_ << "\n";
    o << "fields\n";
    for (const auto& f : fields_) {
        o << "  " << f.name << ": " << role_text(f.role);
        if (f.role == Role::Argument) o << " " << f.argument;
        if (f.role == Role::Value && f.node <= -2) o << " inlined";
        else if (f.role == Role::Value || f.role == Role::Parameter) o << " of node " << f.node;
        if (!f.what.empty()) o << ", " << f.what;
        if (!is_stag(f.dm)) {
            o << " (read as run-time scalars)\n";
            continue;
        }
        o << ", strata";
        for (unsigned axes = 0; axes < 8; ++axes)
            if ((f.strata >> axes) & 1u) o << " " << stratum_name(axes);
        if (f.ncomp > 1) o << ", " << f.ncomp << " components";
        if (f.role != Role::Coefficient)
            o << ", outside the domain: " << (f.exterior == Exterior::Data ? "data" : "zero");
        if (f.written_exterior) o << ", exterior values written";
        o << "\n";
    }
    if (!scalars_.empty()) {
        o << "scalars\n";
        for (std::size_t s = 0; s < scalars_.size(); ++s) {
            o << "  s" << s << " = ";
            int flag = -1;
            for (const auto& [i, f] : exterior_flags_)
                if (static_cast<std::size_t>(i) == s) flag = f;
            std::string uniform;
            for (const auto& [k, i] : uniforms_)
                if (static_cast<std::size_t>(i) == s) {
                    const Field& f = fields_[static_cast<std::size_t>(std::get<0>(k))];
                    uniform = f.name + "[" + stratum_name(std::get<1>(k)) +
                              (f.ncomp > 1 ? ":" + std::to_string(std::get<2>(k)) : std::string()) + "]";
                }
            if (flag >= 0) o << "1 if " << fields_[static_cast<std::size_t>(flag)].name << " has exterior values, else 0\n";
            else if (!uniform.empty()) o << "the value of " << uniform << " at every point (uniform), " << number(scalars_[s]) << "\n";
            else o << number(scalars_[s]) << "\n";
        }
    }
    if (!tables_.empty()) {
        o << "tables\n";
        static const char* axis = "xyz";
        for (const auto& t : tables_) {
            if (t.matrix)
                o << "  " << t.name << ": matrix, " << t.count << " rows of " << t.width;
            else
                o << "  " << t.name << ": along " << axis[t.axis] << ", " << t.width << " per index, " << t.count
                  << " indices" << (t.periodic ? " (periodic)" : "");
            if (!t.what.empty()) o << ", " << t.what;
            o << "\n";
        }
    }
    o << "steps\n";
    for (const auto& s : steps_) {
        o << "  node " << s.node << " (" << s.name << "): " << field(s.output).name << " = ";
        o << (s.lowered ? "statements" : "opaque") << " of";
        for (int f : s.inputs) o << " " << field(f).name;
        if (!s.why.empty()) o << " (" << s.why << ")";
        o << "\n";
        if (!s.lowered) continue;
        // Nodes used more than once in the step (not leaves) are bound to names.
        std::unordered_map<Ref, int> uses;
        std::vector<Ref> order;
        RefSet seen;
        std::function<void(Ref)> walk = [&](Ref k) {
            if (!seen.insert(k)) return;
            for (Ref c : operands(node(k))) {
                if (c < 0) continue;
                ++uses[c];
                walk(c);
            }
            order.push_back(k);
        };
        for (const auto& st : s.statements) walk(st.value);
        for (const auto& r : s.reductions)
            for (const auto& t : r.terms) walk(t.value);
        std::map<Ref, std::string> lets;
        for (Ref k : order) {
            if (is_atom(node(k).op) || uses[k] < 2) continue;
            const std::string name = "e" + std::to_string(lets.size());
            o << "    let " << name << " = " << print(k, lets) << "\n";
            lets.emplace(k, name);
        }
        static const char* reduce_name[] = {"sum", "max", "min", "component"};
        for (const auto& r : s.reductions) {
            o << "    s" << r.scalar << " = " << reduce_name[static_cast<int>(r.op)];
            if (r.op == Reduce::Component) {
                o << " " << r.index << " of " << field(r.field).name << "\n";
                continue;
            }
            o << " over the ranks of\n";
            for (const auto& t : r.terms) {
                const Field& f = field(t.field);
                o << "      " << print(t.value, lets) << "   for p in owned(" << f.name << "[" << stratum_name(t.stratum);
                if (f.ncomp > 1) o << ":" << t.component;
                o << "])\n";
            }
        }
        for (const auto& st : s.statements) {
            const Field& f = field(st.field);
            o << "    " << f.name << "[" << stratum_name(st.stratum);
            if (f.ncomp > 1) o << ":" << st.component;
            o << "](p) = " << print(st.value, lets)
              << (st.region.kind == Region::Kind::Outside    ? "   for p outside the domain\n"
                  : st.region.kind == Region::Kind::Exterior ? "   exterior values, for p in the ghosted box\n"
                  : st.region.kind == Region::Kind::ExteriorBoundary ? "   exterior values, for p outside the domain\n"
                                                             : "   for p in owned\n");
        }
    }
    o << "outputs";
    for (int f : outputs_) o << " " << field(f).name;
    o << "\n";
    for (const auto& [node, sc] : schedule_)
        o << "schedule node " << node << ": " << (sc == Schedule::Inline        ? "inline"
                                                          : sc == Schedule::Buffer ? "buffer"
                                                                                   : "materialize") << "\n";
    if (fill_field_ >= 0) {
        o << "matrix\n";
        const Field& f = field(fill_field_);
        for (const auto& r : fill_) {
            o << "  row " << f.name << "[" << stratum_name(r.stratum);
            if (f.ncomp > 1) o << ":" << r.component;
            o << "](p), for p in owned\n";
            for (const auto& t : r.terms) {
                const Field& c = field(t.column.field);
                o << "    column " << c.name << "[" << stratum_name(t.column.stratum);
                if (c.ncomp > 1) o << ":" << t.column.component;
                o << "](" << offset_text(t.column.offset) << "): " << print(t.coef) << "\n";
            }
        }
    }
    return o.str();
}

} // namespace declib::ir
