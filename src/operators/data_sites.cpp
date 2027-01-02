#include "operators/data_sites.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <numeric>
#include <tuple>
#include <utility>

#include "declib/core/error.hpp"
#include "declib/operators/linear_operator.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_space_data.hpp"
#include "forms/boundary_writer.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/detail/layout.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "operators/statement_node.hpp"
#include "stag/boundary.hpp"

namespace declib::detail {

namespace {

// The sites as statements that hold on every cell outside the domain: the products of values that some site (of any rank)
// has a term of, by where the values are relative to the site, with the coefficients of each product as a field.
struct SiteStatements {
    struct Read {
        int slot = 0;
        unsigned stratum = 0;
        int component = 0;
        std::array<int, 3> offset{0, 0, 0};
        bool outside = false; // natural boundary data
        auto key() const { return std::tie(slot, stratum, component, offset, outside); }
        bool operator<(const Read& o) const { return key() < o.key(); }
    };
    using Product = std::vector<Read>; // of no value, one or two
    // Products and the number of their coefficient field.
    using Sum = std::vector<std::pair<Product, int>>;
    struct Part {
        Sum terms, cond, alt; // as in SitePart
    };
    std::map<std::pair<unsigned, int>, std::vector<Part>> sums; // by stratum and component of the site
    std::vector<std::shared_ptr<const Form>> coefficients;      // their data parts
    int off_sites = -1; // the field that is 1 on the cells outside the domain without a site; -1: there are no sites

    explicit SiteStatements(const DataSiteSpec& spec)
        : range_(spec.range), dim_(spec.range->manifold().dimension()), gathered_(spec.gathered)
    {
        const Layout out(range_->dm(), dim_);
        std::vector<Layout> in;
        for (const auto& V : spec.inputs) in.emplace_back(V->dm(), dim_);
        Found found;
        for (const DataSite& site : spec.sites) {
            const Place at = out.place(site.index);
            const auto product = [&](const SiteTerm& t) {
                Product m;
                for (const SiteRead& r : {t.a, t.b}) {
                    if (r.slot < 0) continue;
                    const Place q = in[static_cast<std::size_t>(r.slot)].place(r.index);
                    m.push_back({r.slot, q.stratum, q.component, out.offset(at, q), q.outside});
                }
                std::sort(m.begin(), m.end());
                return m;
            };
            const auto add = [&](const std::pair<int, Product>& part, int list, const std::vector<SiteTerm>& terms) {
                Coefficients& c = found[{at.stratum, at.component, part.first, part.second, list}];
                for (const SiteTerm& t : terms) c[product(t)][site.index] += t.coef;
            };
            const std::pair<int, Product> always{0, {}};
            if (site.constant != 0) found[{at.stratum, at.component, 0, {}, 0}][Product{}][site.index] = site.constant;
            std::map<Product, int> conditions;
            for (const SitePart& part : site.parts) {
                if (part.cond.empty()) {
                    add(always, 0, part.terms);
                    continue;
                }
                Product reads;
                for (const SiteTerm& t : part.cond) {
                    const Product m = product(t);
                    reads.insert(reads.end(), m.begin(), m.end());
                }
                std::sort(reads.begin(), reads.end());
                const std::pair<int, Product> at_condition{++conditions[reads], reads};
                add(at_condition, 0, part.terms);
                add(at_condition, 1, part.cond);
                add(at_condition, 2, part.alt);
            }
        }
        // The same products on every rank.
        share(found);
        std::vector<std::vector<std::pair<int, Real>>> values; // of each coefficient field: at the sites
        std::map<std::pair<unsigned, int>, int> used;          // by stratum and component: the fields taken
        const Key* last = nullptr;
        for (const auto& [key, products] : found) {
            const std::pair<unsigned, int> at_site{key.stratum, key.component};
            auto& parts = sums[at_site];
            if (parts.empty()) parts.emplace_back();
            if (key.part != 0 && !(last && last->same_part(key))) parts.emplace_back();
            last = &key;
            Part& part = parts.back();
            Sum& sum = key.list == 0 ? part.terms : key.list == 1 ? part.cond : part.alt;
            for (const auto& [m, at] : products) {
                const int k = used[at_site]++;
                sum.emplace_back(m, k);
                if (values.size() <= static_cast<std::size_t>(k)) values.resize(static_cast<std::size_t>(k) + 1);
                values[static_cast<std::size_t>(k)].insert(values[static_cast<std::size_t>(k)].end(), at.begin(), at.end());
            }
        }
        for (const auto& v : values) coefficients.push_back(field(0, v));
        std::vector<std::pair<int, Real>> none;
        for (const DataSite& site : spec.sites) none.emplace_back(site.index, 0);
        if (!values.empty()) {
            off_sites = static_cast<int>(coefficients.size());
            coefficients.push_back(field(1, none));
        }
    }

private:
    // A list of terms: the site's stratum and component, the part (0: the unconditional ones; else by the values that
    // its condition reads, so that a statement has no condition of one site with the terms of another, and the number
    // among the site's parts with these), and which of the part's lists.
    struct Key {
        unsigned stratum = 0;
        int component = 0;
        int part = 0;
        Product condition;
        int list = 0;
        auto key() const { return std::tie(stratum, component, part, condition, list); }
        bool operator<(const Key& o) const { return key() < o.key(); }
        bool same_part(const Key& o) const
        {
            return stratum == o.stratum && component == o.component && part == o.part && !(condition < o.condition) &&
                   !(o.condition < condition);
        }
    };
    // Its products, with their coefficient at each site of this rank.
    using Coefficients = std::map<Product, std::map<int, Real>>;
    using Found = std::map<Key, Coefficients>;

    struct Place {
        unsigned stratum = 0;
        int component = 0;
        std::array<int, 3> p{0, 0, 0};
        bool outside = false;
    };
    // Where an entry of a ghosted local vector sits.
    struct Layout {
        Layout(DM dm, int n) : dim(n), l(stag::detail::local_layout(dm))
        {
            const auto slots = stag::detail::slots_of(dm, dim);
            for (unsigned axes = 0; axes < (1u << dim); ++axes)
                for (int c = 0; c < stag::detail::max_components; ++c)
                    if (const int s = slots.s[stag::detail::stratum_index(axes, dim)][c]; s >= 0) of_slot[s] = {axes, c};
            DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
            DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
            DECLIB_PETSC(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
            for (int a = 0; a < 3; ++a) wall[a] = bt[a] != DM_BOUNDARY_PERIODIC;
        }
        [[nodiscard]] Place place(int index) const
        {
            Place r;
            const int cell = index / static_cast<int>(l.epe);
            std::tie(r.stratum, r.component) = of_slot.at(index % static_cast<int>(l.epe));
            r.p = {static_cast<int>(cell % l.gn[0] + l.g0[0]), static_cast<int>(cell / l.gn[0] % l.gn[1] + l.g0[1]),
                   static_cast<int>(cell / l.gn[0] / l.gn[1] + l.g0[2])};
            for (int a = 0; a < dim; ++a) {
                const int top = static_cast<int>(N[a]) - ((r.stratum >> a) & 1u ? 1 : 0), at = r.p[static_cast<std::size_t>(a)];
                r.outside = r.outside || (wall[a] && (at < 0 || at > top));
            }
            return r;
        }
        // Where q is seen from p: the nearest of its copies along a periodic axis (the site may name another one).
        [[nodiscard]] std::array<int, 3> offset(const Place& p, const Place& q) const
        {
            std::array<int, 3> d{0, 0, 0};
            for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) {
                const int n = static_cast<int>(N[a]);
                d[a] = q.p[a] - p.p[a];
                if (wall[a]) continue;
                while (2 * d[a] > n) d[a] -= n;
                while (2 * d[a] < -n) d[a] += n;
            }
            return d;
        }
        int dim;
        stag::detail::LocalLayout l;
        std::map<int, std::pair<unsigned, int>> of_slot;
        PetscInt N[3] = {1, 1, 1};
        bool wall[3] = {false, false, false};
    };

    // The form whose natural data are `rest` but for those at the entries `v` (its corner cells are not read).
    std::shared_ptr<const Form> field(Real rest, const std::vector<std::pair<int, Real>>& v) const
    {
        auto f = std::make_shared<Form>(range_->zeros());
        Vec loc = f->local_vec();
        if (rest != 0) {
            Vec all;
            DECLIB_PETSC(DMGetLocalVector(range_->dm(), &all));
            DECLIB_PETSC(VecSet(all, rest));
            stag::detail::outside_axpy(range_->dm(), loc, 1, all);
            DECLIB_PETSC(VecSet(all, 0));
            DECLIB_PETSC(DMRestoreLocalVector(range_->dm(), &all));
        }
        DM dm = range_->dm();
        if (gathered_) {
            Vec t;
            DECLIB_PETSC(DMGetLocalVector(dm, &t));
            DECLIB_PETSC(VecSet(t, 0));
            PetscScalar* a;
            DECLIB_PETSC(VecGetArray(t, &a));
            for (const auto& [i, x] : v) a[i] += x;
            DECLIB_PETSC(VecRestoreArray(t, &a));
            DECLIB_PETSC(DMLocalToGlobal(dm, t, ADD_VALUES, f->global_vec()));
            stag::detail::fold_outside(dm, t);
            loc = f->local_vec(); // with the owned values
            stag::detail::outside_axpy(dm, loc, 1, t);
            DECLIB_PETSC(VecSet(t, 0));
            DECLIB_PETSC(DMRestoreLocalVector(dm, &t));
            FormBoundaryWriter::mark_gathered(*f);
            return f;
        }
        PetscScalar* a;
        DECLIB_PETSC(VecGetArray(loc, &a));
        for (const auto& [i, x] : v) a[i] = x;
        DECLIB_PETSC(VecRestoreArray(loc, &a));
        stag::detail::share_outside(dm, loc);
        FormBoundaryWriter::mark_gathered(*f);
        return f;
    }

    // Adds to `found` the products that other ranks have.
    void share(Found& found) const
    {
        std::vector<int> mine;
        const auto put = [&](const Product& m) {
            mine.push_back(static_cast<int>(m.size()));
            for (const Read& r : m)
                mine.insert(mine.end(), {r.slot, static_cast<int>(r.stratum), r.component, r.offset[0], r.offset[1],
                                         r.offset[2], r.outside ? 1 : 0});
        };
        for (const auto& [key, products] : found)
            for (const auto& [m, at] : products) {
                mine.insert(mine.end(), {static_cast<int>(key.stratum), key.component, key.part, key.list});
                put(key.condition);
                put(m);
            }
        const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(range_->dm()));
        int ranks = 1, n = static_cast<int>(mine.size());
        MPI_Comm_size(comm, &ranks);
        std::vector<int> sizes(static_cast<std::size_t>(ranks)), first(static_cast<std::size_t>(ranks) + 1, 0);
        MPI_Allgather(&n, 1, MPI_INT, sizes.data(), 1, MPI_INT, comm);
        std::partial_sum(sizes.begin(), sizes.end(), first.begin() + 1);
        std::vector<int> all(static_cast<std::size_t>(first.back()));
        MPI_Allgatherv(mine.data(), n, MPI_INT, all.data(), sizes.data(), first.data(), MPI_INT, comm);
        std::size_t i = 0;
        const auto get = [&] {
            Product m(static_cast<std::size_t>(all[i++]));
            for (Read& r : m) {
                r = {all[i], static_cast<unsigned>(all[i + 1]), all[i + 2], {all[i + 3], all[i + 4], all[i + 5]}, all[i + 6] != 0};
                i += 7;
            }
            return m;
        };
        while (i < all.size()) {
            Key key{static_cast<unsigned>(all[i]), all[i + 1], all[i + 2], {}, all[i + 3]};
            i += 4;
            key.condition = get();
            (void)found[key][get()];
        }
    }

    SpacePtr range_;
    int dim_;
    bool gathered_;
};

// Whether a cell outside the domain may read past the ghosted box at this offset. `outside`: a read of data. The sum
// over all sites' terms reads them at every such cell, also one layer beyond the other walls.
bool beyond_ghost_layers(const FormSpace& V, const std::array<int, 3>& offset, bool outside)
{
    PetscInt w = 0;
    DMBoundaryType wall[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetStencilWidth(V.dm(), &w));
    DECLIB_PETSC(DMStagGetBoundaryTypes(V.dm(), &wall[0], &wall[1], &wall[2]));
    for (std::size_t a = 0; a < 3; ++a) {
        const int o = std::abs(offset[a]);
        if (o > w || (outside && o > 0 && wall[a] != DM_BOUNDARY_PERIODIC && o + 1 > w)) return true;
    }
    return false;
}

// What the sites of every rank read (each rank lists only its own sites).
struct SiteReads {
    std::vector<bool> cond, value, any; // by input: in a condition, in a value, at all or as the base
    bool affine = true, linear = true;

    explicit SiteReads(const DataSiteSpec& spec)
    {
        const auto n = spec.inputs.size();
        // flags[0..n): in a condition; [n..2n): in a value; [2n]: not affine; [2n+1]: not linear.
        std::vector<int> flags(2 * n + 2, 0), all(2 * n + 2, 0);
        const auto mark = [&](const std::vector<SiteTerm>& terms, std::size_t first) {
            for (const SiteTerm& t : terms)
                for (const SiteRead& r : {t.a, t.b})
                    if (r.slot >= 0) flags[first + static_cast<std::size_t>(r.slot)] = 1;
        };
        for (const DataSite& site : spec.sites) {
            if (site.constant != 0) flags[2 * n + 1] = 1;
            for (const SitePart& part : site.parts) {
                if (!part.cond.empty()) flags[2 * n] = flags[2 * n + 1] = 1;
                mark(part.cond, 0);
                for (const auto* list : {&part.terms, &part.alt}) {
                    mark(*list, n);
                    for (const SiteTerm& t : *list)
                        if (t.b.slot >= 0) flags[2 * n] = flags[2 * n + 1] = 1;
                }
            }
        }
        DECLIB_PETSC(MPI_Allreduce(flags.data(), all.data(), static_cast<int>(flags.size()), MPI_INT, MPI_MAX,
                                   PetscObjectComm(reinterpret_cast<PetscObject>(spec.range->dm()))));
        for (std::size_t s = 0; s < n; ++s) {
            cond.push_back(all[s] != 0);
            value.push_back(all[n + s] != 0 || static_cast<int>(s) == spec.base);
            any.push_back(cond.back() || value.back());
        }
        affine = all[2 * n] == 0;
        linear = all[2 * n + 1] == 0;
    }
};

class DataSiteNode final : public StatementNode {
public:
    explicit DataSiteNode(std::shared_ptr<const DataSiteSpec> spec) : DataSiteNode(spec, SiteReads(*spec)) {}
    bool is_linear_in(int) const noexcept override { return linear_; }
    bool is_linear() const noexcept override { return linear_; }
    bool is_affine() const noexcept override { return affine_; }
    bool writes_data() const noexcept override { return true; }
    bool injects_data(int s) const noexcept override { return depends_on(s); }
    // The values of the base, and on the cells outside the domain the sum over all sites' terms, each with a coefficient
    // that is zero at the sites without it (SiteStatements).
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != num_inputs()) return false;
        ir::Program& p = b.program();
        const auto& t = tables();
        const auto read = [&](const SiteStatements::Read& r) {
            const int f = b.input(r.slot);
            const ir::Offset at{r.offset[0], r.offset[1], r.offset[2]};
            ir::Ref v = p.read(f, r.stratum, r.component, at);
            // Further from the cell than the ghost layers reach, between ranks and at walls: the value is in the ghosted
            // box of the ranks that have the site, and elsewhere its coefficient is zero.
            if (beyond_ghost_layers(*input(r.slot), r.offset, r.outside))
                v = p.guard(p.guard(v, f, r.stratum, {0, 0, 0}, ir::guard_clamped), f, r.stratum, at, ir::guard_ghosted);
            return p.guard(v, f, r.stratum, at, r.outside ? ir::guard_outside : 7u);
        };
        std::vector<int> fields;
        for (const auto& form : t.coefficients) fields.push_back(p.add_held_form(form, "coefficients of " + spec_->name));
        const ir::Field out = b.field(b.output());
        for (unsigned axes = 0; axes < 8; ++axes)
            for (int c = 0; c < ((out.strata >> axes) & 1u ? out.ncomp : 0); ++c) {
                const int base = spec_->base;
                b.assign(axes, c, base < 0 ? p.constant(0) : p.read(b.input(base), axes, c));
                const auto coefficient = [&](int k) { return p.read(fields[static_cast<std::size_t>(k)], axes, c); };
                ir::Ref v = p.constant(0);
                if (const auto it = t.sums.find({axes, c}); it != t.sums.end()) {
                    const auto sum = [&](const std::vector<std::pair<SiteStatements::Product, int>>& terms) {
                        ir::Ref s = p.constant(0);
                        for (const auto& [m, k] : terms) {
                            ir::Ref x = coefficient(k);
                            for (const auto& r : m) x = p.multiply(x, read(r));
                            s = p.add(s, x);
                        }
                        return s;
                    };
                    for (const auto& part : it->second)
                        v = p.add(v, part.cond.empty() ? sum(part.terms) : p.select(sum(part.cond), sum(part.terms), sum(part.alt)));
                }
                if (base >= 0 && spec_->keep_data)
                    v = p.add(v, t.off_sites < 0 ? p.read(b.input(base), axes, c)
                                                 : p.multiply(coefficient(t.off_sites), p.read(b.input(base), axes, c)));
                b.assign_outside(axes, c, v);
            }
        ir::DataWrite w;
        w.faces = true;
        w.always = true;
        b.set_data_write(std::move(w));
        return true;
    }

protected:
    bool twice_differentiable() const noexcept override { return true; }

private:
    DataSiteNode(const std::shared_ptr<const DataSiteSpec>& spec, const SiteReads& reads)
        : StatementNode(inputs(*spec, reads), spec->range, spec->name), spec_(spec), affine_(reads.affine), linear_(reads.linear)
    {
    }
    // An input that picks the branch has the derivative of the active branch in it.
    static std::vector<Input> inputs(const DataSiteSpec& spec, const SiteReads& reads)
    {
        std::vector<Input> in;
        for (std::size_t s = 0; s < spec.inputs.size(); ++s)
            in.push_back({spec.inputs[s], reads.linear, !reads.cond[s],
                          spec.reads_data[s] || (static_cast<int>(s) == spec.base && spec.keep_data), reads.any[s],
                          !reads.value[s]});
        return in;
    }
    const SiteStatements& tables() const
    {
        if (!tables_) tables_ = std::make_shared<const SiteStatements>(*spec_);
        return *tables_;
    }
    mutable std::shared_ptr<const SiteStatements> tables_;
    std::shared_ptr<const DataSiteSpec> spec_;
    bool affine_, linear_;
};

} // namespace

NaryPtr data_site_node(std::shared_ptr<const DataSiteSpec> spec)
{
    if (!spec || !spec->range || spec->reads_data.size() != spec->inputs.size())
        throw Error("data_site_node: incomplete specification (internal error)");
    return std::make_shared<const DataSiteNode>(std::move(spec));
}

void replace_data(const NaryOperator& node, const std::vector<const Form*>& x, Form& y)
{
    Form r = node.range()->zeros();
    node.apply(x, r);
    y.clear_data();
    y.copy_boundary_values_from(r);
}

namespace {

// The entries (row, column, coefficient) of a map of the values of a form of V, by row.
DataSiteSpec corner_spec(const SpacePtr& V, const std::vector<stag::detail::CornerEntry>& entries, bool gathered)
{
    DataSiteSpec spec;
    spec.name = "the corners";
    spec.inputs = {V};
    spec.range = V;
    spec.reads_data = {true};
    spec.gathered = gathered;
    std::map<PetscInt, DataSite> sites;
    for (const auto& e : entries) {
        DataSite& site = sites[e.row];
        site.index = static_cast<int>(e.row);
        if (site.parts.empty()) site.parts.emplace_back();
        site.parts[0].terms.push_back({e.coef, {0, static_cast<int>(e.column)}, {}});
    }
    for (auto& kv : sites) spec.sites.push_back(std::move(kv.second));
    return spec;
}

Vec corner_measure(const SpacePtr& V)
{
    return V->manifold().geometry().measure(CellSet{Complex::Dual, V->type().degree + 1}).local_vec();
}

} // namespace

CornerValues corner_values(ir::Program& p, const SpacePtr& V)
{
    const SiteStatements t(corner_spec(V, stag::detail::corner_ghosts(V->dm(), V->type().degree, corner_measure(V)), false));
    CornerValues c;
    std::vector<int> fields;
    for (const auto& f : t.coefficients) fields.push_back(p.add_held_form(f, "corner shares"));
    if (t.off_sites >= 0) c.keep = fields[static_cast<std::size_t>(t.off_sites)];
    for (const auto& [at, parts] : t.sums)
        for (const auto& [m, k] : parts.at(0).terms) {
            const SiteStatements::Read& r = m.at(0);
            c.terms[at].push_back({fields.at(static_cast<std::size_t>(k)), r.stratum, r.component,
                                   {r.offset[0], r.offset[1], r.offset[2]}, r.outside});
        }
    return c;
}

std::function<ir::Ref(const ir::Access&)> corner_covector(ir::Program& p, const SpacePtr& V, int v, bool& fits)
{
    const SiteStatements t(
        corner_spec(V, stag::detail::corner_ghosts_transpose(V->dm(), V->type().degree, corner_measure(V)), true));
    std::vector<int> fields;
    for (std::size_t i = 0; i + 1 < t.coefficients.size(); ++i) // without that of the cells that are no sites
        fields.push_back(p.add_held_form(t.coefficients[i], "corner shares"));
    return [&p, v, fields, sums = t.sums, &fits](const ir::Access& a) -> ir::Ref {
        const auto it = sums.find({a.stratum, a.component});
        if (a.exterior || it == sums.end()) return -1;
        ir::Ref sum = p.read(v, a.stratum, a.component, a.offset);
        for (const auto& [m, c] : it->second.at(0).terms) {
            const SiteStatements::Read& r = m.at(0);
            ir::Offset at = a.offset;
            for (std::size_t x = 0; x < 3; ++x) at[x] += r.offset[x];
            ir::Ref w = p.multiply(p.read(fields.at(static_cast<std::size_t>(c)), a.stratum, a.component, a.offset),
                                   p.read(v, r.stratum, r.component, at));
            // A cell where walls meet that lies beyond the ghost layers here is one of the ghost layers of its walls'
            // rank; where there is none (its share is zero), the read may lie outside them.
            w = p.guard(w, v, r.stratum, at, ir::guard_ghosted);
            if (ir::beyond_ghosts(p.field(v), at))
                for (int x = 0; x < p.dimension(); ++x)
                    fits = fits && std::abs(at[static_cast<std::size_t>(x)]) <= ir::wall_cells(p.field(v).dm, x);
            sum = p.add(sum, p.guard(w, v, r.stratum, at, ir::guard_outside));
        }
        return sum;
    };
}

} // namespace declib::detail
