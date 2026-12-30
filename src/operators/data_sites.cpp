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
#include "stag/boundary.hpp"

namespace declib::detail {

namespace {

// Read access to the ghosted local vectors of the inputs (owned, ghost and
// outside values).
class Reads {
public:
    explicit Reads(const std::vector<const Form*>& x) : vec_(x.size(), nullptr), a_(x.size(), nullptr)
    {
        for (std::size_t s = 0; s < x.size(); ++s)
            if (x[s]) {
                vec_[s] = x[s]->local_vec();
                DECLIB_PETSC(VecGetArrayRead(vec_[s], &a_[s]));
            }
    }
    ~Reads()
    {
        for (std::size_t s = 0; s < vec_.size(); ++s)
            if (a_[s]) VecRestoreArrayRead(vec_[s], &a_[s]);
    }
    Reads(const Reads&) = delete;
    Reads& operator=(const Reads&) = delete;
    [[nodiscard]] Real operator()(const SiteRead& r) const
    {
        return PetscRealPart(a_.at(static_cast<std::size_t>(r.slot))[r.index]);
    }

private:
    std::vector<Vec> vec_;
    std::vector<const PetscScalar*> a_;
};

// A zeroed local vector of dm whose owned contributions are added into a
// global vector and whose outside contributions become the data part of a
// covector.
class Accumulator {
public:
    explicit Accumulator(DM dm) : dm_(dm)
    {
        DECLIB_PETSC(DMGetLocalVector(dm_, &loc_));
        DECLIB_PETSC(VecSet(loc_, 0));
    }
    ~Accumulator()
    {
        if (a_) VecRestoreArray(loc_, &a_);
        DMRestoreLocalVector(dm_, &loc_);
    }
    Accumulator(const Accumulator&) = delete;
    Accumulator& operator=(const Accumulator&) = delete;
    [[nodiscard]] Vec vec()
    {
        release();
        return loc_;
    }
    PetscScalar& operator[](int i)
    {
        if (!a_) DECLIB_PETSC(VecGetArray(loc_, &a_));
        return a_[i];
    }
    // x = owned contributions (added to what x holds), its data part = the outside contributions.
    void finish(Form& x)
    {
        release();
        DECLIB_PETSC(DMLocalToGlobal(dm_, loc_, ADD_VALUES, x.global_vec()));
        x.clear_data();
        Vec xl = x.local_vec();
        stag::detail::outside_scale(dm_, xl, 0);
        stag::detail::outside_axpy(dm_, xl, 1, loc_);
        FormBoundaryWriter::mark_covector(x);
    }

private:
    void release()
    {
        if (a_) {
            DECLIB_PETSC(VecRestoreArray(loc_, &a_));
            a_ = nullptr;
        }
    }
    DM dm_;
    Vec loc_ = nullptr;
    PetscScalar* a_ = nullptr;
};

// The terms of the branch that a part takes at x.
const std::vector<SiteTerm>& active(const SitePart& part, const Reads& x)
{
    if (part.cond.empty()) return part.terms;
    Real c = 0;
    for (const SiteTerm& t : part.cond) c += t.coef * x(t.a) * (t.b.slot >= 0 ? x(t.b) : Real(1));
    return c < 0 ? part.alt : part.terms;
}

// Calls f(term) for every term of the active branches of site.
template <class F>
void each_active(const DataSite& site, const Reads& x, F&& f)
{
    for (const SitePart& part : site.parts)
        for (const SiteTerm& t : active(part, x)) f(t);
}

// Writes the site values into the natural data of y (on top of what y
// holds), completes the ghost copies and marks the data (corners derived).
void write_sites(const DataSiteSpec& spec, const std::vector<Real>& v, Form& y)
{
    Vec loc = y.local_vec();
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(loc, &a));
    for (std::size_t k = 0; k < spec.sites.size(); ++k) a[spec.sites[k].index] = v[k];
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    stag::detail::share_outside(spec.range->dm(), loc);
    FormBoundaryWriter::mark(y);
}

// The covector w as the transpose of the writer reads it (corners passed back to the faces).
class WrittenCovector {
public:
    explicit WrittenCovector(const Form& w) : dm_(w.space().dm())
    {
        DECLIB_PETSC(DMGetLocalVector(dm_, &loc_));
        written_data_covector(w, loc_);
        DECLIB_PETSC(VecGetArrayRead(loc_, &a_));
    }
    ~WrittenCovector()
    {
        if (a_) VecRestoreArrayRead(loc_, &a_);
        DMRestoreLocalVector(dm_, &loc_);
    }
    WrittenCovector(const WrittenCovector&) = delete;
    WrittenCovector& operator=(const WrittenCovector&) = delete;
    [[nodiscard]] Real operator[](int i) const { return PetscRealPart(a_[i]); }
    [[nodiscard]] Vec vec() const { return loc_; }

private:
    DM dm_;
    Vec loc_ = nullptr;
    const PetscScalar* a_ = nullptr;
};

Mat zero_matrix(const FormSpace& rows, const FormSpace& cols, MatType type)
{
    const Form x = cols.zeros(), y = rows.zeros();
    PetscInt m, n;
    DECLIB_PETSC(VecGetLocalSize(y.global_vec(), &m));
    DECLIB_PETSC(VecGetLocalSize(x.global_vec(), &n));
    Mat A;
    DECLIB_PETSC(MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(x.global_vec())), &A));
    DECLIB_PETSC(MatSetSizes(A, m, n, PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetPreallocationCOO(A, 0, nullptr, nullptr));
    DECLIB_PETSC(MatSetValuesCOO(A, nullptr, INSERT_VALUES));
    return A;
}

// The derivative of the node in input s at x: the owned values (and kept
// data) of the direction when s is the base, and the sites' derivatives.
class DataSiteDerivative final : public LinearOperator {
public:
    DataSiteDerivative(std::shared_ptr<const DataSiteSpec> spec, int s, std::vector<const Form*> x)
        : spec_(std::move(spec)), s_(s), x_(std::move(x))
    {
    }
    const SpacePtr& domain() const noexcept override { return spec_->inputs[static_cast<std::size_t>(s_)]; }
    const SpacePtr& range() const noexcept override { return spec_->range; }
    void apply(const Form& d, Form& y) const override
    {
        const bool base = s_ == spec_->base;
        if (base) {
            DECLIB_PETSC(VecCopy(d.global_vec(), y.global_vec()));
            y.clear_data();
            if (spec_->keep_data) y.copy_boundary_values_from(d);
        } else {
            y.fill(0);
            y.clear_data();
        }
        std::vector<Real> v(spec_->sites.size(), 0);
        {
            const Reads x(x_);
            std::vector<const Form*> dv(x_.size(), nullptr);
            dv[static_cast<std::size_t>(s_)] = &d;
            const Reads dx(dv);
            for (std::size_t k = 0; k < v.size(); ++k)
                each_active(spec_->sites[k], x, [&](const SiteTerm& t) {
                    const Real fb = t.b.slot >= 0 ? x(t.b) : Real(1);
                    if (t.a.slot == s_) v[k] += t.coef * dx(t.a) * fb;
                    if (t.b.slot == s_) v[k] += t.coef * x(t.a) * dx(t.b);
                });
        }
        write_sites(*spec_, v, y);
    }
    void apply_transpose(const Form& w, Form& xbar) const override
    {
        const bool base = s_ == spec_->base;
        DM dm = domain()->dm();
        Accumulator acc(dm);
        {
            const WrittenCovector wc(w);
            if (base && spec_->keep_data) {
                // The kept data pass back, except at the sites the writer overwrote.
                stag::detail::outside_canonical(dm, acc.vec(), wc.vec());
                for (const DataSite& site : spec_->sites) acc[site.index] = 0;
            }
            const Reads x(x_);
            for (const DataSite& site : spec_->sites) {
                const Real wk = wc[site.index];
                if (wk == 0) continue;
                each_active(site, x, [&](const SiteTerm& t) {
                    if (t.a.slot == s_) acc[t.a.index] += t.coef * (t.b.slot >= 0 ? x(t.b) : Real(1)) * wk;
                    if (t.b.slot == s_) acc[t.b.index] += t.coef * x(t.a) * wk;
                });
            }
        }
        if (base) {
            DECLIB_PETSC(VecCopy(w.global_vec(), xbar.global_vec()));
            if (has_derived_corners(*spec_->range)) {
                Form owned = xbar.space().zeros();
                natural_data_transpose(w, &owned, nullptr);
                DECLIB_PETSC(VecAXPY(xbar.global_vec(), 1, owned.global_vec()));
            }
        } else {
            DECLIB_PETSC(VecSet(xbar.global_vec(), 0));
        }
        acc.finish(xbar);
    }
    bool reads_boundary_data() const noexcept override
    {
        return spec_->reads_data[static_cast<std::size_t>(s_)] || (s_ == spec_->base && spec_->keep_data);
    }
    bool writes_boundary_data() const noexcept override { return true; }
    bool has_data_transpose() const noexcept override { return true; }
    Mat assemble(MatType type) const override
    {
        if (s_ == spec_->base) return identity(spec_->range)->assemble(type);
        return zero_matrix(*spec_->range, *domain(), type);
    }
    PetscObjectState cache_key() const override
    {
        PetscObjectState k = 0;
        for (const Form* f : x_)
            if (f) k += f->state();
        return k;
    }
    std::string name() const override { return "d" + std::to_string(s_) + " " + spec_->name; }

private:
    std::shared_ptr<const DataSiteSpec> spec_;
    int s_;
    std::vector<const Form*> x_;
};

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
        // By stratum and component, part (0: the unconditional ones) and list: the products and their coefficient at
        // each site of this rank.
        using Coefficients = std::map<Product, std::map<int, Real>>;
        std::map<std::array<int, 4>, Coefficients> found;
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
            const auto add = [&](int part, int list, const std::vector<SiteTerm>& terms) {
                Coefficients& c = found[{static_cast<int>(at.stratum), at.component, part, list}];
                for (const SiteTerm& t : terms) c[product(t)][site.index] += t.coef;
            };
            if (site.constant != 0) found[{static_cast<int>(at.stratum), at.component, 0, 0}][Product{}][site.index] = site.constant;
            int conditional = 0;
            for (const SitePart& part : site.parts) {
                if (part.cond.empty()) {
                    add(0, 0, part.terms);
                    continue;
                }
                ++conditional;
                add(conditional, 0, part.terms);
                add(conditional, 1, part.cond);
                add(conditional, 2, part.alt);
            }
        }
        // The same products on every rank.
        share(found);
        std::vector<std::vector<std::pair<int, Real>>> values; // of each coefficient field: at the sites
        std::map<std::pair<int, int>, int> used;               // by stratum and component: the fields taken
        for (const auto& [key, products] : found) {
            auto& parts = sums[{static_cast<unsigned>(key[0]), key[1]}];
            if (parts.size() <= static_cast<std::size_t>(key[2])) parts.resize(static_cast<std::size_t>(key[2]) + 1);
            Part& part = parts[static_cast<std::size_t>(key[2])];
            Sum& sum = key[3] == 0 ? part.terms : key[3] == 1 ? part.cond : part.alt;
            for (const auto& [m, at] : products) {
                const int k = used[{key[0], key[1]}]++;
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
    void share(std::map<std::array<int, 4>, std::map<Product, std::map<int, Real>>>& found) const
    {
        std::vector<int> mine;
        for (const auto& [key, products] : found)
            for (const auto& [m, at] : products) {
                mine.insert(mine.end(), key.begin(), key.end());
                mine.push_back(static_cast<int>(m.size()));
                for (const Read& r : m)
                    mine.insert(mine.end(), {r.slot, static_cast<int>(r.stratum), r.component, r.offset[0], r.offset[1],
                                             r.offset[2], r.outside ? 1 : 0});
            }
        const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(range_->dm()));
        int ranks = 1, n = static_cast<int>(mine.size());
        MPI_Comm_size(comm, &ranks);
        std::vector<int> sizes(static_cast<std::size_t>(ranks)), first(static_cast<std::size_t>(ranks) + 1, 0);
        MPI_Allgather(&n, 1, MPI_INT, sizes.data(), 1, MPI_INT, comm);
        std::partial_sum(sizes.begin(), sizes.end(), first.begin() + 1);
        std::vector<int> all(static_cast<std::size_t>(first.back()));
        MPI_Allgatherv(mine.data(), n, MPI_INT, all.data(), sizes.data(), first.data(), MPI_INT, comm);
        for (std::size_t i = 0; i < all.size();) {
            std::array<int, 4> key{all[i], all[i + 1], all[i + 2], all[i + 3]};
            Product m(static_cast<std::size_t>(all[i + 4]));
            i += 5;
            for (Read& r : m) {
                r = {all[i], static_cast<unsigned>(all[i + 1]), all[i + 2], {all[i + 3], all[i + 4], all[i + 5]}, all[i + 6] != 0};
                i += 7;
            }
            (void)found[key][m];
        }
    }

    SpacePtr range_;
    int dim_;
    bool gathered_;
};

class DataSiteNode final : public NaryOperator {
public:
    // The structure (which inputs pick branches or are read, linearity) is
    // that of the sites of every rank: each rank lists only its own sites.
    explicit DataSiteNode(std::shared_ptr<const DataSiteSpec> spec) : spec_(std::move(spec))
    {
        const auto n = spec_->inputs.size();
        // flags[0..n): picks a branch; [n..2n): read; [2n]: not affine; [2n+1]: not linear.
        std::vector<int> flags(2 * n + 2, 0);
        for (const DataSite& site : spec_->sites) {
            if (site.constant != 0) flags[2 * n + 1] = 1;
            for (const SitePart& part : site.parts) {
                if (!part.cond.empty()) flags[2 * n] = flags[2 * n + 1] = 1;
                for (const auto* list : {&part.terms, &part.alt, &part.cond})
                    for (const SiteTerm& t : *list) {
                        if (t.b.slot >= 0) flags[2 * n] = flags[2 * n + 1] = 1;
                        for (const SiteRead& r : {t.a, t.b})
                            if (r.slot >= 0) flags[n + static_cast<std::size_t>(r.slot)] = 1;
                    }
                for (const SiteTerm& t : part.cond)
                    for (const SiteRead& r : {t.a, t.b})
                        if (r.slot >= 0) flags[static_cast<std::size_t>(r.slot)] = 1;
            }
        }
        std::vector<int> all(flags.size(), 0);
        DECLIB_PETSC(MPI_Allreduce(flags.data(), all.data(), static_cast<int>(flags.size()), MPI_INT, MPI_MAX,
                                   PetscObjectComm(reinterpret_cast<PetscObject>(spec_->range->dm()))));
        for (std::size_t s = 0; s < n; ++s) {
            cond_.push_back(all[s] != 0);
            read_.push_back(all[n + s] != 0 || static_cast<int>(s) == spec_->base);
        }
        affine_ = all[2 * n] == 0;
        linear_ = all[2 * n + 1] == 0;
    }
    int num_inputs() const noexcept override { return static_cast<int>(spec_->inputs.size()); }
    const SpacePtr& input(int s) const override { return spec_->inputs.at(static_cast<std::size_t>(s)); }
    const SpacePtr& range() const noexcept override { return spec_->range; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        const std::vector<Real> v = data_site_values(*spec_, x);
        if (spec_->base >= 0) {
            const Form& b = *x[static_cast<std::size_t>(spec_->base)];
            DECLIB_PETSC(VecCopy(b.global_vec(), y.global_vec()));
            y.clear_data();
            if (spec_->keep_data) y.copy_boundary_values_from(b);
        } else {
            y.fill(0);
            y.clear_data();
        }
        write_sites(*spec_, v, y);
    }
    bool is_linear_in(int) const noexcept override { return linear_; }
    bool is_linear() const noexcept override { return linear_; }
    bool is_affine() const noexcept override { return affine_; }
    bool depends_on(int s) const noexcept override { return read_[idx(s)]; }
    // An input that picks the branch has the derivative of the active branch (zero) in it.
    bool has_exact_derivative(int s) const noexcept override { return !cond_[idx(s)]; }
    bool has_piecewise_derivative(int) const noexcept override { return true; }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override
    {
        return std::make_shared<const DataSiteDerivative>(spec_, s, x);
    }
    OpPtr piecewise_derivative(int s, const std::vector<const Form*>& x) const override { return derivative(s, x); }
    bool has_second_derivative(int, int) const noexcept override { return true; }
    void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        std::vector<Real> out(spec_->sites.size(), 0);
        {
            const Reads xr(x);
            std::vector<const Form*> vs(x.size(), nullptr), us(x.size(), nullptr);
            vs[idx(s)] = &v;
            us[idx(t)] = &u;
            const Reads vr(vs), ur(us);
            for (std::size_t k = 0; k < out.size(); ++k)
                each_active(spec_->sites[k], xr, [&](const SiteTerm& m) {
                    if (m.b.slot < 0) return;
                    if (m.a.slot == s && m.b.slot == t) out[k] += m.coef * vr(m.a) * ur(m.b);
                    if (m.a.slot == t && m.b.slot == s) out[k] += m.coef * ur(m.a) * vr(m.b);
                });
        }
        y.fill(0);
        y.clear_data();
        write_sites(*spec_, out, y);
    }
    void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& w, Form& z) const override
    {
        Accumulator acc(input(t)->dm());
        {
            const WrittenCovector wc(w);
            const Reads xr(x);
            std::vector<const Form*> vs(x.size(), nullptr);
            vs[idx(s)] = &v;
            const Reads vr(vs);
            for (const DataSite& site : spec_->sites) {
                const Real wk = wc[site.index];
                if (wk == 0) continue;
                each_active(site, xr, [&](const SiteTerm& m) {
                    if (m.b.slot < 0) return;
                    if (m.a.slot == s && m.b.slot == t) acc[m.b.index] += m.coef * vr(m.a) * wk;
                    if (m.a.slot == t && m.b.slot == s) acc[m.a.index] += m.coef * vr(m.b) * wk;
                });
            }
        }
        DECLIB_PETSC(VecSet(z.global_vec(), 0));
        acc.finish(z);
    }
    bool reads_data(int s) const noexcept override
    {
        return spec_->reads_data[idx(s)] || (s == spec_->base && spec_->keep_data);
    }
    bool writes_data() const noexcept override { return true; }
    bool has_data_derivative(int) const noexcept override { return true; }
    bool injects_data(int s) const noexcept override { return depends_on(s); }
    std::string name() const override { return spec_->name; }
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
            return p.guard(p.read(f, r.stratum, r.component, at), f, r.stratum, at, r.outside ? ir::guard_outside : 7u);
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

private:
    const SiteStatements& tables() const
    {
        if (!tables_) tables_ = std::make_shared<const SiteStatements>(*spec_);
        return *tables_;
    }
    mutable std::shared_ptr<const SiteStatements> tables_;
    [[nodiscard]] static std::size_t idx(int s) { return static_cast<std::size_t>(s); }
    std::shared_ptr<const DataSiteSpec> spec_;
    std::vector<bool> cond_, read_;
    bool affine_ = true, linear_ = true;
};

} // namespace

std::vector<Real> data_site_values(const DataSiteSpec& spec, const std::vector<const Form*>& x)
{
    std::vector<Real> v(spec.sites.size(), 0);
    const Reads r(x);
    for (std::size_t k = 0; k < v.size(); ++k) {
        const DataSite& site = spec.sites[k];
        v[k] = site.constant;
        each_active(site, r, [&](const SiteTerm& t) { v[k] += t.coef * r(t.a) * (t.b.slot >= 0 ? r(t.b) : Real(1)); });
    }
    return v;
}

NaryPtr data_site_node(std::shared_ptr<const DataSiteSpec> spec)
{
    if (!spec || !spec->range || spec->reads_data.size() != spec->inputs.size())
        throw Error("data_site_node: incomplete specification (internal error)");
    return std::make_shared<const DataSiteNode>(std::move(spec));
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
            const ir::Ref w = p.multiply(p.read(fields.at(static_cast<std::size_t>(c)), a.stratum, a.component, a.offset),
                                         p.read(v, r.stratum, r.component, at));
            // Where there is no such cell (its share is zero) the read may lie beyond the ghosted box.
            fits = fits && !ir::beyond_ghosts(p.field(v), at);
            sum = p.add(sum, p.guard(p.guard(w, v, r.stratum, at, ir::guard_ghosted), v, r.stratum, at, ir::guard_outside));
        }
        return sum;
    };
}

} // namespace declib::detail
