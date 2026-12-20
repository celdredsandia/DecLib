#include "operators/data_sites.hpp"

#include <utility>

#include "declib/core/error.hpp"
#include "declib/operators/linear_operator.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_space_data.hpp"
#include "forms/boundary_writer.hpp"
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
    stag::detail::exchange_boundary_ghosts(spec.range->dm(), loc);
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

private:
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

} // namespace declib::detail
