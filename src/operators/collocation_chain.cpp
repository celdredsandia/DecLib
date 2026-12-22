#include "operators/collocation_chain.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <petscdmstag.h>

#include "declib/core/error.hpp"
#include "declib/forms/form.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_writer.hpp"
#include "ir/builder.hpp"
#include "stag/boundary.hpp"

namespace declib::detail {

namespace {

namespace sd = stag::detail;
using ir::Offset;
using ir::Ref;

// A factor of the chain: a node that exists as statements only (a chain
// whose nodes do not all have kernels is not used, kernel_chain()).
class ChainNode final : public NaryOperator {
public:
    using Lower = std::function<void(ir::NodeBuilder&)>;
    ChainNode(std::vector<SpacePtr> inputs, SpacePtr range, std::string name, Lower lower)
        : inputs_(std::move(inputs)), range_(std::move(range)), name_(std::move(name)), lower_(std::move(lower))
    {
    }
    int num_inputs() const noexcept override { return static_cast<int>(inputs_.size()); }
    const SpacePtr& input(int s) const override { return inputs_.at(static_cast<std::size_t>(s)); }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const std::vector<const Form*>&, Form&) const override
    {
        throw Error(name_ + ": a factor of a chain of kernels runs as a generated kernel only");
    }
    bool is_linear_in(int) const noexcept override { return true; }
    bool is_linear() const noexcept override { return true; }
    OpPtr derivative(int, const std::vector<const Form*>&) const override
    {
        throw TypeError(name_ + ": a factor of a chain of kernels is not differentiated");
    }
    bool reads_data(int) const noexcept override { return true; }
    bool writes_data() const noexcept override { return true; }
    std::string name() const override { return name_; }
    bool lower(ir::NodeBuilder& b) const override
    {
        lower_(b);
        return true;
    }

private:
    std::vector<SpacePtr> inputs_;
    SpacePtr range_;
    std::string name_;
    Lower lower_;
};

// One-dimensional weights between the values along an axis, by element
// index: a point of the construction is the element it sits at (the walls
// of a bounded axis at -1 and N), a vertex and an edge their own.
struct AxisMap {
    int axis = 0;
    int N = 1;
    bool periodic = true;
    struct Weight {
        int row, col;
        Real w;
    };
    std::vector<Weight> weights;
    std::string what;

    [[nodiscard]] AxisMap transposed() const
    {
        AxisMap t = *this;
        for (auto& e : t.weights) std::swap(e.row, e.col);
        t.what += ", transposed";
        return t;
    }
    [[nodiscard]] int offset(const Weight& e) const
    {
        int o = e.col - e.row;
        if (periodic) {
            o = ((o % N) + N) % N;
            if (2 * o >= N) o -= N;
        }
        return o;
    }
};

// The table of an AxisMap: a row for every element index -1 to N (0 to
// N - 1 on a periodic axis), the weights by offset from `lo`.
struct AxisTable {
    int id = -1;
    int lo = 0, width = 0, shift = 0;
    std::vector<bool> used; // offsets with a nonzero weight somewhere
    std::vector<bool> zeros; // offsets with a zero weight somewhere (rows without weights left out)
    std::vector<Scalar> row; // a periodic axis with the same weights everywhere: the weights (no table)
};

AxisTable add_table(ir::Program& p, const AxisMap& m)
{
    AxisTable t;
    int hi = -(1 << 30);
    t.lo = 1 << 30;
    for (const auto& e : m.weights) {
        t.lo = std::min(t.lo, m.offset(e));
        hi = std::max(hi, m.offset(e));
    }
    t.width = hi - t.lo + 1;
    t.shift = m.periodic ? 0 : 1;
    const int rows = m.periodic ? m.N : m.N + 2;
    std::vector<Scalar> v(static_cast<std::size_t>(rows) * static_cast<std::size_t>(t.width), 0);
    t.used.assign(static_cast<std::size_t>(t.width), false);
    for (const auto& e : m.weights) {
        const auto q = static_cast<std::size_t>(m.offset(e) - t.lo);
        v[static_cast<std::size_t>(e.row + t.shift) * static_cast<std::size_t>(t.width) + q] += e.w;
        t.used[q] = true;
    }
    t.zeros.assign(static_cast<std::size_t>(t.width), false);
    for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
        const auto at = v.begin() + static_cast<std::ptrdiff_t>(r * static_cast<std::size_t>(t.width));
        if (std::all_of(at, at + t.width, [](Scalar x) { return x == Scalar(0); })) continue;
        for (int q = 0; q < t.width; ++q) t.zeros[static_cast<std::size_t>(q)] = t.zeros[static_cast<std::size_t>(q)] || at[q] == Scalar(0);
    }
    const auto w = static_cast<std::ptrdiff_t>(t.width);
    bool same = m.periodic;
    for (std::ptrdiff_t r = 1; same && r < rows; ++r) same = std::equal(v.begin(), v.begin() + w, v.begin() + r * w);
    if (same)
        t.row.assign(v.begin(), v.begin() + w);
    else
        t.id = p.add_table(m.axis, t.width, m.periodic, std::move(v), m.what);
    return t;
}

// Its entry at offset lo + q, for the point shifted by `shift`.
Ref weight(ir::Program& p, const AxisTable& t, int q, int shift = 0)
{
    return t.row.empty() ? p.table(t.id, q, t.shift + shift) : p.constant(t.row[static_cast<std::size_t>(q)]);
}

// The maps of one axis. Primal side names: S edge integrals to the values
// at the points, St the dual ones to the values at the vertices, `points`
// and `vertices` the interpolations to the points and to the vertices, Hc
// and Hn the norms. `Sint`: the rows of S off the walls.
struct AxisMaps {
    AxisMap S, Sint, St, points, vertices, Hc, Hn;
    bool periodic = true;
    Real h = 1;
    Real lo = 1, hi = 1, ilo = 1, ihi = 1;
    int terms = 0, iterms = 0;
};

AxisMaps axis_maps(const CollocationAxis& g, int axis)
{
    AxisMaps m;
    m.periodic = g.periodic;
    m.h = g.h;
    m.lo = g.lo;
    m.hi = g.hi;
    m.terms = g.terms;
    m.ilo = g.ilo;
    m.ihi = g.ihi;
    m.iterms = g.iterms;
    const int s = g.periodic ? 0 : 1; // the element of point j is j - s
    const std::string along = std::string(" along ") + "xyz"[axis];
    auto map = [&](const CollocationAxis::Rows& R, int row_shift, int col_shift, const std::string& what) {
        AxisMap a{axis, g.N, g.periodic, {}, what + along};
        for (std::size_t r = 0; r < R.size(); ++r)
            for (const auto& [c, w] : R[r]) a.weights.push_back({static_cast<int>(r) - row_shift, c - col_shift, w});
        return a;
    };
    m.S = map(g.S, s, 0, "edge integrals to point values");
    m.Sint = m.S;
    m.Sint.what = "edge integrals to centre values" + along;
    std::erase_if(m.Sint.weights, [&](const AxisMap::Weight& e) { return e.row < 0 || e.row >= g.N; });
    m.St = map(g.St, 0, 0, "dual edge integrals to vertex values");
    m.points = map(g.Ixc, s, 0, "vertex values to points");
    m.vertices = map(g.Icx, 0, s, "point values to vertices");
    auto norm = [&](const std::vector<Real>& v, int shift, const std::string& what) {
        AxisMap a{axis, g.N, g.periodic, {}, what + along};
        for (std::size_t r = 0; r < v.size(); ++r)
            a.weights.push_back({static_cast<int>(r) - shift, static_cast<int>(r) - shift, v[r]});
        return a;
    };
    m.Hc = norm(g.hc, s, "norm at the points");
    m.Hn = norm(g.hn, 0, "norm at the vertices");
    return m;
}

// Whether the rows of `m` the rank computes (its own elements, and the
// wall points next to them) read inside its ghosted box.
bool fits(DM dm, const AxisMap& m)
{
    PetscInt x[3] = {0, 0, 0}, w[3] = {1, 1, 1}, g[3] = {0, 0, 0}, gw[3] = {1, 1, 1}, sw = 0;
    DECLIB_PETSC(DMStagGetCorners(dm, &x[0], &x[1], &x[2], &w[0], &w[1], &w[2], nullptr, nullptr, nullptr));
    DECLIB_PETSC(DMStagGetGhostCorners(dm, &g[0], &g[1], &g[2], &gw[0], &gw[1], &gw[2]));
    DECLIB_PETSC(DMStagGetStencilWidth(dm, &sw));
    const int a = m.axis;
    const auto lo = static_cast<int>(x[a]), hi = static_cast<int>(x[a] + w[a]);
    for (const auto& e : m.weights) {
        const int o = m.offset(e);
        if (m.periodic) {
            if (std::abs(o) > sw) return false;
            continue;
        }
        const bool mine = (e.row >= lo && e.row < hi) || (e.row < 0 && lo == 0) || (e.row >= m.N && hi == m.N);
        if (mine && (e.row + o < g[a] || e.row + o >= g[a] + gw[a])) return false;
    }
    return true;
}

// Values at the points of the construction (kappa, s) as a form with
// natural data at the wall points; values that are the same at every point
// of a stratum are constants.
class PointValues {
public:
    PointValues(SpacePtr space, int ncomp) : space_(std::move(space)), ncomp_(ncomp), form_(std::make_shared<Form>(space_->zeros()))
    {
    }
    // `value(A, i)`: the ncomp values at the i-th point of `points(A)`.
    using Points = std::vector<std::array<int, 3>>; // elements
    void fill(const std::vector<unsigned>& strata, const std::vector<Points>& points,
              const std::function<const Real*(std::size_t, std::size_t)>& value)
    {
        DM dm = space_->dm();
        PetscInt d = 0;
        DECLIB_PETSC(DMGetDimension(dm, &d));
        const int n = static_cast<int>(d);
        const auto l = sd::local_layout(dm);
        const auto slots = sd::slots_of(dm, n);
        Vec tmp;
        DECLIB_PETSC(DMGetLocalVector(dm, &tmp));
        DECLIB_PETSC(VecSet(tmp, 0));
        std::vector<Real> range(2 * strata.size() * static_cast<std::size_t>(ncomp_), std::numeric_limits<Real>::infinity());
        PetscScalar* v;
        std::vector<std::pair<int, Scalar>> wall;
        DECLIB_PETSC(VecGetArray(tmp, &v));
        for (std::size_t s = 0; s < strata.size(); ++s) {
            const unsigned A = strata[s];
            const auto own = sd::owned_cells(dm, A);
            for (std::size_t i = 0; i < points[s].size(); ++i) {
                const auto& e = points[s][i];
                const Real* k = value(s, i);
                bool in = true;
                for (int a = 0; a < n; ++a) in = in && e[static_cast<std::size_t>(a)] >= own.lo[a] && e[static_cast<std::size_t>(a)] < own.hi[a];
                for (int c = 0; c < ncomp_; ++c) {
                    const int at = l.index(e[0], e[1], e[2], slots.s[sd::stratum_index(A, n)][c]);
                    if (in)
                        v[at] = k[c];
                    else
                        wall.emplace_back(at, k[c]);
                    Real* r = &range[2 * (s * static_cast<std::size_t>(ncomp_) + static_cast<std::size_t>(c))];
                    r[0] = std::min(r[0], k[c]);
                    r[1] = std::min(r[1], -k[c]);
                }
            }
        }
        DECLIB_PETSC(VecRestoreArray(tmp, &v));
        MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(dm));
        DECLIB_PETSC(MPIU_Allreduce(MPI_IN_PLACE, range.data(), static_cast<PetscMPIInt>(range.size()), MPIU_REAL, MPIU_MIN,
                                    comm));
        DECLIB_PETSC(DMLocalToGlobal(dm, tmp, INSERT_VALUES, form_->global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(dm, &tmp));
        Vec loc = form_->local_vec();
        DECLIB_PETSC(VecGetArray(loc, &v));
        for (const auto& [at, w] : wall) v[at] = w;
        DECLIB_PETSC(VecRestoreArray(loc, &v));
        // Every copy of a wall point gets the value of its owner.
        sd::fold_outside(dm, loc);
        FormBoundaryWriter::mark_gathered(*form_);
        constant_.assign(8 * static_cast<std::size_t>(ncomp_), std::nullopt);
        varies_ = false;
        for (std::size_t s = 0; s < strata.size(); ++s)
            for (int c = 0; c < ncomp_; ++c) {
                const Real* r = &range[2 * (s * static_cast<std::size_t>(ncomp_) + static_cast<std::size_t>(c))];
                if (r[0] == -r[1])
                    constant_[strata[s] * static_cast<std::size_t>(ncomp_) + static_cast<std::size_t>(c)] = r[0];
                else
                    varies_ = true;
            }
    }
    // The field of the form in a program (-1: every value is a constant).
    [[nodiscard]] int field(ir::Program& p, const std::string& what) const
    {
        return varies_ ? p.add_held_form(form_, what) : -1;
    }
    // The value of a stratum and component where it is the same everywhere.
    [[nodiscard]] const std::optional<Real>& constant(unsigned A, int c) const
    {
        return constant_[A * static_cast<std::size_t>(ncomp_) + static_cast<std::size_t>(c)];
    }

private:
    SpacePtr space_;
    int ncomp_;
    std::shared_ptr<Form> form_;
    std::vector<std::optional<Real>> constant_;
    bool varies_ = false;
};

// What the nodes of a chain share.
struct Context {
    int n = 1, ncomp = 1, m = 1;
    bool bounded = false; // some axis has walls
    bool cross = false;
    MetricStencil stencil = MetricStencil::Averaged;
    std::array<AxisMaps, 3> ax;
    std::vector<unsigned> masks;
    std::shared_ptr<PointValues> kappa; // m x m values with cross terms, else kappa_AA alone
    std::shared_ptr<PointValues> split; // s_A (Split with cross terms)
    [[nodiscard]] int component(unsigned A) const
    {
        return static_cast<int>(std::find(masks.begin(), masks.end(), A) - masks.begin());
    }
};

// A factor of a tensor product: a map along its axis with its table.
struct Factor {
    const AxisMap* map;
    AxisTable table;
};

class Writer {
public:
    // The values written are those at every point of the construction, the
    // walls as data (`points`), or those of the cells alone.
    Writer(ir::NodeBuilder& b, const Context& c, bool points) : b(b), p(b.program()), c(c), data_(points && c.bounded)
    {
        if (data_) {
            ir::DataWrite w;
            w.fold = true;
            w.owned = true;
            w.layers = 1;
            b.set_data_write(std::move(w));
        }
    }

    [[nodiscard]] Factor factor(const AxisMap& m) { return Factor{&m, add_table(p, m)}; }

    // A number that depends on the grid (a power of h, a metric factor), as
    // a run-time scalar, so that the code does not depend on the resolution.
    [[nodiscard]] Ref number(Real v)
    {
        if (v == 0) return p.constant(0);
        const auto it = numbers_.find(v);
        return it != numbers_.end() ? it->second : numbers_.emplace(v, p.scalar(v)).first->second;
    }

    // The values of `v` at the points, `field` its field (PointValues::field()).
    [[nodiscard]] Ref read(const PointValues& v, int field, unsigned A, int comp, const Offset& o)
    {
        const auto& k = v.constant(A, comp);
        return k ? number(*k) : p.read(field, A, comp, o);
    }

    // sum_o prod_f table_f[o_f] leaf(o).
    [[nodiscard]] Ref gather(const std::vector<Factor>& fs, const std::function<Ref(const Offset&)>& leaf)
    {
        Offset o{0, 0, 0};
        std::function<Ref(std::size_t)> level = [&](std::size_t l) -> Ref {
            if (l == fs.size()) return leaf(o);
            const Factor& f = fs[l];
            const auto a = static_cast<std::size_t>(f.map->axis);
            Ref s = -1;
            for (int q = 0; q < f.table.width; ++q) {
                if (!f.table.used[static_cast<std::size_t>(q)]) continue;
                o[a] = f.table.lo + q;
                Ref t = weight(p, f.table, q);
                const Ref v = p.multiply(t, level(l + 1));
                // Most weights of a wide closure row are zero elsewhere: no terms are computed for those.
                t = f.table.zeros[static_cast<std::size_t>(q)] ? p.select(p.negate(p.multiply(t, t)), p.constant(0), v) : v;
                s = s < 0 ? t : p.add(s, t);
            }
            o[a] = 0;
            return s;
        };
        return level(0);
    }

    // `value`, which reads field f at the points of stratum B + o. The
    // columns of a closure row whose weights are zero elsewhere may lie
    // beyond the ghosted box: there the read is zero. `cells`: f holds no
    // values at the walls (a primal form), so they are zero too.
    [[nodiscard]] Ref at(Ref value, int f, unsigned B, const Offset& o, bool cells = false)
    {
        if (!c.bounded || (o == Offset{0, 0, 0} && !cells)) return value;
        return p.guard(value, f, B, o, ir::guard_ghosted | (cells ? 7u : 0u));
    }

    // scale * H_A * value (H only with `norm`).
    [[nodiscard]] Ref scaled(unsigned A, Ref value, Real scale, bool norm)
    {
        if (value < 0) return p.constant(0);
        if (norm)
            for (int a = 0; a < c.n; ++a) {
                const AxisMaps& g = c.ax[static_cast<std::size_t>(a)];
                scale *= g.h;
                if (g.periodic) continue; // H = 1
                const AxisTable t = add_table(p, ((A >> a) & 1u) ? g.Hc : g.Hn);
                value = p.multiply(weight(p, t, 0), value);
            }
        return p.multiply(number(scale), value);
    }

    // output[A, comp] = value at the cells, and at the wall points along A.
    void write(unsigned A, int comp, Ref value)
    {
        b.assign(A, comp, value);
        if (!data_) return;
        // Of the cells outside the domain only the wall points hold values.
        for (int a = 0; a < c.n; ++a) {
            const AxisMaps& g = c.ax[static_cast<std::size_t>(a)];
            if (g.periodic) continue;
            const int N = g.S.N;
            const bool in = (A >> a) & 1u;
            std::vector<Scalar> v(static_cast<std::size_t>(N + 2), 1);
            if (!in) v[0] = 0; // vertices 0 to N
            const int t = p.add_table(a, 1, false, std::move(v), in ? "points" : "vertices");
            value = p.multiply(p.table(t, 0, 1), value);
        }
        b.assign_outside(A, comp, value);
    }

    ir::NodeBuilder& b;
    ir::Program& p;
    const Context& c;

private:
    bool data_;
    std::map<Real, Ref> numbers_;
};

using ContextPtr = std::shared_ptr<const Context>;

Expr node(SpacePtr range, std::string name, const std::vector<Expr>& in, ChainNode::Lower lower)
{
    std::vector<SpacePtr> spaces;
    for (const auto& e : in) spaces.push_back(e.space());
    return (*std::make_shared<const ChainNode>(std::move(spaces), std::move(range), std::move(name), std::move(lower)))(in);
}

// The tensor product of S / h along the axes of A (primal side) or of
// S~ / h along the others (dual side), with a sign per stratum; or its
// transpose. `points_in`, `points_out`: the input (the output) holds values
// at the walls. `norm`: times H.
Expr point_values(const ContextPtr& ctx, const Expr& x, const SpacePtr& range, bool dual, bool transpose, bool points_in,
                  bool points_out, bool signs, bool norm = false)
{
    return node(range, transpose ? "point values, transposed" : "point values", {x}, [=](ir::NodeBuilder& b) {
        const Context& c = *ctx;
        Writer w(b, c, points_out);
        const int f = b.input(0);
        for (const unsigned A : c.masks) {
            Real scale = signs ? stag::complement_sign(A, c.n) : Real(1);
            std::vector<Factor> fs;
            std::vector<AxisMap> maps;
            for (int a = 0; a < c.n; ++a) {
                if (((A >> a) & 1u) == (dual ? 1u : 0u)) continue;
                const AxisMaps& g = c.ax[static_cast<std::size_t>(a)];
                const AxisMap& m = dual ? g.St : g.S;
                maps.push_back(transpose ? m.transposed() : m);
                scale /= g.h;
            }
            for (const auto& m : maps) fs.push_back(w.factor(m));
            for (int q = 0; q < c.ncomp; ++q) {
                const Ref v = w.gather(fs, [&](const Offset& o) { return w.at(w.p.read(f, A, q, o), f, A, o); });
                w.write(A, q, w.scaled(A, v, scale, norm));
            }
        }
    });
}

// scale_A T g (H: scale_A H_A T g), or the transpose T^T (H scale g).
Expr metric(const ContextPtr& ctx, const Expr& g, const SpacePtr& range, const SpacePtr& points, bool transpose,
            bool points_in, bool points_out, std::array<Real, 8> scale, bool norm)
{
    const Context& c0 = *ctx;
    // The interpolation from the points of B to those of A: along the axis
    // A spans and B does not (vertices to points) and the one B spans and A
    // does not (points to vertices).
    auto interpolation = [](const Context& c, unsigned A, unsigned B) {
        const auto& gp = c.ax[static_cast<std::size_t>(std::countr_zero(A & ~B))];
        const auto& gr = c.ax[static_cast<std::size_t>(std::countr_zero(B & ~A))];
        return std::array<const AxisMap*, 2>{&gp.points, &gr.vertices};
    };
    // Its factors in the row of A, or (reverse) of its transpose, from A in the row of B.
    auto factors = [interpolation](Writer& w, unsigned row, unsigned col, bool reverse, std::vector<AxisMap>& keep) {
        const auto m = reverse ? interpolation(w.c, col, row) : interpolation(w.c, row, col);
        keep.clear();
        for (const AxisMap* a : m) keep.push_back(reverse ? a->transposed() : *a);
        std::vector<Factor> fs;
        for (const auto& a : keep) fs.push_back(w.factor(a));
        return fs;
    };
    // The input at p + o: with its factor in front when transposed.
    auto input = [=](Writer& w, int f, unsigned B, int q, const Offset& o) {
        Ref v = w.p.read(f, B, q, o);
        if (!transpose) return v;
        Real s = scale[B];
        if (norm)
            for (int a = 0; a < w.c.n; ++a) {
                const AxisMaps& ga = w.c.ax[static_cast<std::size_t>(a)];
                s *= ga.h;
                if (ga.periodic) continue;
                const AxisTable t = add_table(w.p, ((B >> a) & 1u) ? ga.Hc : ga.Hn);
                v = w.p.multiply(weight(w.p, t, 0, o[static_cast<std::size_t>(a)]), v);
            }
        return w.p.multiply(w.number(s), v);
    };
    auto output = [=](Writer& w, unsigned A, Ref v) {
        return transpose ? (v < 0 ? w.p.constant(0) : v) : w.scaled(A, v, scale[A], norm);
    };
    if (!c0.cross || c0.stencil == MetricStencil::Averaged)
        return node(range, transpose ? "metric, transposed" : "metric", {g}, [=](ir::NodeBuilder& b) {
            const Context& c = *ctx;
            Writer w(b, c, points_out);
            ir::Program& p = w.p;
            const int f = b.input(0), k = c.kappa->field(p, "kappa at the points");
            std::vector<AxisMap> keep;
            for (const unsigned A : c.masks) {
                const int ia = c.component(A);
                for (int q = 0; q < c.ncomp; ++q) {
                    const Offset here{0, 0, 0};
                    // (kappa_AA alone without cross terms.)
                    Ref v = p.multiply(w.read(*c.kappa, k, A, c.cross ? ia * c.m + ia : 0, here),
                                       w.at(input(w, f, A, q, here), f, A, here, !points_in));
                    if (c.cross)
                        for (const unsigned B : c.masks) {
                            if (B == A) continue;
                            const int ib = c.component(B);
                            const auto fs = factors(w, A, B, transpose, keep);
                            const Ref ka = w.read(*c.kappa, k, A, ia * c.m + ib, here);
                            const Ref t = w.gather(fs, [&](const Offset& o) {
                                const Ref kb = w.read(*c.kappa, k, B, ia * c.m + ib, o);
                                return w.at(p.multiply(p.add(ka, kb), input(w, f, B, q, o)), f, B, o);
                            });
                            v = p.add(v, p.multiply(p.constant(Real(0.5)), t));
                        }
                    w.write(A, q, output(w, A, v));
                }
            }
        });
    // Collocated and Split: every component at the points of each, times
    // kappa there, and back; the own part s / m of Split beside it.
    const SpacePtr all = points->manifold().space(points->type().degree, points->type().orientation,
                                                  Bundle::trivial(c0.m * c0.ncomp));
    const Expr u = node(all, "components at each point", {g}, [=](ir::NodeBuilder& b) {
        const Context& c = *ctx;
        Writer w(b, c, true);
        const int f = b.input(0);
        std::vector<AxisMap> keep;
        for (const unsigned C : c.masks)
            for (const unsigned B : c.masks) {
                std::vector<Factor> fs;
                // Transposed: the points of B give to C through E'^T.
                if (B != C) fs = factors(w, C, B, transpose, keep);
                for (int q = 0; q < c.ncomp; ++q)
                    w.write(C, c.component(B) * c.ncomp + q, w.gather(fs, [&](const Offset& o) {
                        return w.at(input(w, f, B, q, o), f, B, o);
                    }));
            }
    });
    const Expr v = node(all, "metric", {u}, [=](ir::NodeBuilder& b) {
        const Context& c = *ctx;
        Writer w(b, c, true);
        ir::Program& p = w.p;
        const int f = b.input(0), k = c.kappa->field(p, "kappa at the points");
        const Offset here{0, 0, 0};
        for (const unsigned C : c.masks)
            for (int a = 0; a < c.m; ++a)
                for (int q = 0; q < c.ncomp; ++q) {
                    Ref s = -1;
                    for (int e = 0; e < c.m; ++e) {
                        const Ref t = p.multiply(w.read(*c.kappa, k, C, a * c.m + e, here),
                                                 p.read(f, C, e * c.ncomp + q, here));
                        s = s < 0 ? t : p.add(s, t);
                    }
                    w.write(C, a * c.ncomp + q, p.multiply(p.constant(Real(1) / static_cast<Real>(c.m)), s));
                }
    });
    return node(range, "components from each point", {v, g}, [=](ir::NodeBuilder& b) {
        const Context& c = *ctx;
        Writer w(b, c, points_out);
        ir::Program& p = w.p;
        const int f = b.input(0), own = b.input(1);
        const int s = c.split ? c.split->field(p, "diagonal part of kappa at the points") : -1;
        std::vector<AxisMap> keep;
        const Offset here{0, 0, 0};
        for (const unsigned A : c.masks) {
            const int ia = c.component(A);
            for (int q = 0; q < c.ncomp; ++q) {
                Ref r = -1;
                for (const unsigned C : c.masks) {
                    std::vector<Factor> fs;
                    if (C != A) fs = factors(w, A, C, transpose, keep);
                    const Ref t = w.gather(fs, [&](const Offset& o) {
                        return w.at(p.read(f, C, ia * c.ncomp + q, o), f, C, o);
                    });
                    r = r < 0 ? t : p.add(r, t);
                }
                if (c.split) {
                    const Ref d = p.multiply(p.constant(Real(1) / static_cast<Real>(c.m)), w.read(*c.split, s, A, 0, here));
                    r = p.add(r, p.multiply(d, w.at(input(w, own, A, q, here), own, A, here, !points_in)));
                }
                w.write(A, q, output(w, A, r));
            }
        }
    });
}

// The Chebyshev iterations of CollocationOperators for the solves along the
// axes of each stratum (S~ along those it does not span; dual side: S_int
// along those it spans), one node per sweep: from the terms s_{i-1}, s_i
// and the right-hand side v,
//
//   s_{i+1} = s_i + a_i (s_i - s_{i-1}) + b_i (v - S s_i),   s_1 = v / theta.
//
// The first solves of all strata run together, then the second ones.
Expr sweeps(const ContextPtr& ctx, Expr v, bool dual, bool transpose, bool points)
{
    struct Solve {
        std::shared_ptr<const AxisMap> S; // null: nothing to solve in this round
        Real theta = 1;
        std::vector<Real> a, b;
    };
    const Context& c0 = *ctx;
    std::array<std::vector<Solve>, 8> solves;
    std::size_t rounds = 0;
    for (const unsigned A : c0.masks) {
        auto& s = solves[A];
        for (int a = 0; a < c0.n; ++a) {
            if (((A >> a) & 1u) != (dual ? 1u : 0u)) continue;
            const AxisMaps& g = c0.ax[static_cast<std::size_t>(a)];
            Solve q;
            const AxisMap& m = dual ? g.Sint : g.St;
            q.S = std::make_shared<const AxisMap>(transpose ? m.transposed() : m);
            const Real lo = dual ? g.ilo : g.lo, hi = dual ? g.ihi : g.hi;
            const int terms = dual ? g.iterms : g.terms;
            const Real theta = Real(0.5) * (hi + lo), delta = Real(0.5) * (hi - lo), sigma = theta / delta;
            q.theta = theta;
            Real rho = 1 / sigma;
            for (int i = 1; i < terms; ++i) {
                const Real next = 1 / (2 * sigma - rho);
                q.a.push_back(next * rho);
                q.b.push_back(2 * next / delta);
                rho = next;
            }
            s.push_back(std::move(q));
        }
        rounds = std::max(rounds, s.size());
    }
    for (std::size_t r = 0; r < rounds; ++r) {
        std::map<unsigned, Solve> now;
        std::size_t count = 1;
        for (const unsigned A : c0.masks) {
            now[A] = r < solves[A].size() ? solves[A][r] : Solve{};
            count = std::max(count, now[A].a.size());
        }
        Expr s, before; // s_i, s_{i-1}
        for (std::size_t i = 0; i < count; ++i) {
            // Inputs: v; then s_i (i > 0) and s_{i-1} (i > 1).
            std::vector<Expr> in{v};
            if (i > 0) in.push_back(s);
            if (i > 1) in.push_back(before);
            const Expr next = node(v.space(), "Chebyshev sweep " + std::to_string(i + 1), in, [=](ir::NodeBuilder& b) {
                const Context& c = *ctx;
                Writer w(b, c, points);
                ir::Program& p = w.p;
                const Offset here{0, 0, 0};
                for (const unsigned A : c.masks) {
                    const Solve& q = now.at(A);
                    const Real t = 1 / q.theta;
                    for (int e = 0; e < c.ncomp; ++e) {
                        const Ref rhs = p.read(b.input(0), A, e, here);
                        const Ref si = i > 0 ? p.read(b.input(1), A, e, here) : p.multiply(p.constant(t), rhs);
                        if (i >= q.a.size()) { // the iteration has ended, or there is none
                            w.write(A, e, !q.S && i == 0 ? rhs : si);
                            continue;
                        }
                        const Ref sb = i > 1    ? p.read(b.input(2), A, e, here)
                                       : i == 1 ? p.multiply(p.constant(t), rhs)
                                                : p.constant(0);
                        const int f = b.input(i > 0 ? 1 : 0);
                        Ref Ss = w.gather({w.factor(*q.S)}, [&](const Offset& o) {
                            return w.at(p.read(f, A, e, o), f, A, o);
                        });
                        if (i == 0) Ss = p.multiply(p.constant(t), Ss);
                        Ref y = p.multiply(p.constant(1 + q.a[i]), si);
                        if (i > 0) y = p.subtract(y, p.multiply(p.constant(q.a[i]), sb));
                        w.write(A, e, p.add(y, p.multiply(p.constant(q.b[i]), p.subtract(rhs, Ss))));
                    }
                }
            });
            before = s;
            s = next;
        }
        v = s;
    }
    return v;
}

} // namespace

ComposedPtr collocation_chain(const SpacePtr& primal, const SpacePtr& dual, const CollocationOperators& ops,
                              CollocationMap map, bool transpose, std::string name)
{
    auto ctx = std::make_shared<Context>();
    Context& c = *ctx;
    c.n = primal->manifold().dimension();
    c.ncomp = ops.components();
    c.masks = ops.strata();
    c.m = static_cast<int>(c.masks.size());
    const bool pairing = map == CollocationMap::Pairing;
    c.cross = ops.cross() && !pairing;
    c.stencil = ops.stencil();
    const bool ds = ops.side() == Complex::Dual;
    const bool mass = map == CollocationMap::Mass;
    const bool collocated = c.cross && c.stencil != MetricStencil::Averaged;
    if ((collocated && c.m * c.ncomp > sd::max_components) || (c.cross && c.m * c.m > sd::max_components)) return nullptr;
    DM dm = dual->dm();
    int ok = 1;
    for (int a = 0; a < c.n; ++a) {
        AxisMaps& g = c.ax[static_cast<std::size_t>(a)];
        g = axis_maps(ops.axes()[static_cast<std::size_t>(a)], a);
        c.bounded = c.bounded || !g.periodic;
        if (pairing) {
            ok = ok && fits(dm, transpose ? g.St : g.S) && fits(dm, transpose ? g.S.transposed() : g.St.transposed()) ? 1 : 0;
            continue;
        }
        std::vector<AxisMap> used{ds ? g.St : g.S};
        if (transpose || mass) used.push_back(used.front().transposed());
        if (!mass) used.push_back(transpose ? (ds ? g.Sint : g.St).transposed() : (ds ? g.Sint : g.St));
        if (c.cross)
            for (const AxisMap* m : {&g.points, &g.vertices}) used.push_back(transpose ? m->transposed() : *m);
        for (const auto& m : used) ok = ok && fits(dm, m) ? 1 : 0;
    }
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(dm));
    DECLIB_PETSC(MPIU_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm));
    if (!ok) return nullptr;

    const ContextPtr cc = ctx;
    if (pairing) {
        // P^T = G^T H prod_b S~_b / h_b (b the axes the cells do not span),
        // P = prod_b S~_b^T / h_b H G, without the wall points.
        const Expr x = Expr::argument(transpose ? dual : primal, "x");
        const Expr t = point_values(cc, x, dual, transpose, false, false, false, false, true);
        const Expr y = point_values(cc, t, transpose ? primal : dual, !transpose, true, false, false, false);
        ComposedOptions o;
        o.evaluation = Evaluation::Compiled;
        return ComposedOperator::create(y, {x}, std::move(name), o);
    }

    // kappa at the points this rank owns: its cells, and the walls next to them.
    {
        std::vector<PointValues::Points> points(c.masks.size());
        std::vector<unsigned> strata;
        std::vector<int> numbers;
        std::vector<std::size_t> first{0};
        PetscInt N[3] = {1, 1, 1};
        DECLIB_PETSC(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
        for (std::size_t s = 0; s < c.masks.size(); ++s) {
            const unsigned A = c.masks[s];
            auto box = sd::owned_cells(dm, A);
            bool empty = false;
            for (int a = 0; a < c.n; ++a) empty = empty || box.lo[a] >= box.hi[a];
            for (int a = 0; a < c.n; ++a)
                if (!c.ax[static_cast<std::size_t>(a)].periodic && ((A >> a) & 1u)) {
                    if (box.lo[a] == 0) --box.lo[a];
                    if (box.hi[a] == N[a]) ++box.hi[a];
                }
            if (!empty)
                for (int k = box.lo[2]; k < box.hi[2]; ++k)
                    for (int j = box.lo[1]; j < box.hi[1]; ++j)
                        for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                            const int e[3] = {i, j, k};
                            points[s].push_back({i, j, k});
                            strata.push_back(A);
                            for (int a = 0; a < 3; ++a)
                                numbers.push_back(a < c.n && ((A >> a) & 1u) &&
                                                          !c.ax[static_cast<std::size_t>(a)].periodic
                                                      ? e[a] + 1
                                                      : e[a]);
                        }
            first.push_back(strata.size());
        }
        std::vector<Real> kappa, split;
        ops.point_metric(strata, numbers, kappa, split);
        const auto mm = static_cast<std::size_t>(c.m) * static_cast<std::size_t>(c.m);
        auto space = [&](int rank) {
            return dual->manifold().space(dual->type().degree, dual->type().orientation, Bundle::trivial(rank));
        };
        const int nk = c.cross ? c.m * c.m : 1;
        c.kappa = std::make_shared<PointValues>(space(nk), nk);
        c.kappa->fill(c.masks, points, [&](std::size_t s, std::size_t i) {
            return &kappa[(first[s] + i) * mm + (c.cross ? 0 : s * static_cast<std::size_t>(c.m) + s)];
        });
        if (c.cross && c.stencil == MetricStencil::Split) {
            c.split = std::make_shared<PointValues>(space(1), 1);
            c.split->fill(c.masks, points, [&](std::size_t s, std::size_t i) {
                return &split[(first[s] + i) * static_cast<std::size_t>(c.m) + s];
            });
        }
    }

    // The constants of a stratum: of the Mass star the sign of the row
    // (both sides; -1^{k(n-k)} on the dual one), of the cross-paired one its
    // sign and the h of the solves.
    const int k = primal->type().degree;
    const Real sigma = (k * (c.n - k)) % 2 ? -1 : 1;
    std::array<Real, 8> scale{1, 1, 1, 1, 1, 1, 1, 1};
    if (!mass)
        for (const unsigned A : c.masks) {
            Real s = ds ? sigma : stag::complement_sign(A, c.n);
            for (int a = 0; a < c.n; ++a)
                if (((A >> a) & 1u) == (ds ? 1u : 0u)) s *= c.ax[static_cast<std::size_t>(a)].h;
            scale[A] = s;
        }
    else if (ds)
        scale.fill(sigma);
    const SpacePtr& from = ds ? dual : primal;
    const SpacePtr& to = ds ? primal : dual;
    const Expr x = Expr::argument(transpose ? to : from, "x");
    Expr y;
    if (!ds && mass && !transpose) {
        // s G^T H T G x.
        const Expr g = point_values(cc, x, dual, false, false, false, true, false);
        const Expr t = metric(cc, g, dual, dual, false, true, true, scale, true);
        y = point_values(cc, t, dual, false, true, true, false, true);
    } else if (!ds && mass) {
        // M s y, M symmetric.
        const Expr g = point_values(cc, x, dual, false, false, false, true, true);
        const Expr t = metric(cc, g, dual, dual, false, true, true, scale, true);
        y = point_values(cc, t, primal, false, true, true, false, false);
    } else if (!ds && !transpose) {
        const Expr g = point_values(cc, x, dual, false, false, false, true, false);
        y = sweeps(cc, metric(cc, g, dual, dual, false, true, true, scale, false), false, false, true);
    } else if (!ds) {
        const Expr v = sweeps(cc, x, false, true, true);
        const Expr t = metric(cc, v, dual, dual, true, true, true, scale, false);
        y = point_values(cc, t, primal, false, true, true, false, false);
    } else if (mass && !transpose) {
        // sigma s G~^T E^T H T~ (G~ y, natural data included); the signs s of
        // the rows and of G~^T cancel.
        const Expr g = point_values(cc, x, dual, true, false, true, true, true);
        const Expr t = metric(cc, g, primal, dual, false, true, false, scale, true);
        y = point_values(cc, t, primal, true, true, false, false, false);
    } else if (mass) {
        const Expr g = point_values(cc, x, primal, true, false, false, false, false);
        const Expr t = metric(cc, g, dual, dual, true, false, true, scale, true);
        y = point_values(cc, t, dual, true, true, true, true, true);
    } else if (!transpose) {
        const Expr g = point_values(cc, x, dual, true, false, true, true, true);
        y = sweeps(cc, metric(cc, g, primal, dual, false, true, false, scale, false), true, false, false);
    } else {
        const Expr v = sweeps(cc, x, true, true, false);
        const Expr t = metric(cc, v, dual, dual, true, false, true, scale, false);
        y = point_values(cc, t, dual, true, true, true, true, true);
    }
    ComposedOptions o;
    o.evaluation = Evaluation::Compiled;
    return ComposedOperator::create(y, {x}, std::move(name), o);
}

} // namespace declib::detail
