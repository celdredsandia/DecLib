#include <petscvec_kokkos.hpp>

#include "declib/operators/material_star.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/form_space.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "stag/reference_grid.hpp"
#include "stag/stencil.hpp"

namespace declib {

namespace detail {

// The diamond rules of the pairs this rank owns (see stag/diamond_average.hpp, whose averages they
// reproduce): per pair, the local indices of its cell in the range (one per component) and its samples,
// each with its weight (quadrature weight times the volume factor of the map), its outer index along the
// series axes (Layered) and the terms (local index into the coefficient, interpolation weight) of the
// coefficient's value there.
struct MaterialPairRules {
    CoefficientAverage average = CoefficientAverage::Layered;
    bool center = false;     // Point average of an interpolated coefficient: one sample, its value
    bool reciprocal = false; // 1 / average
    std::vector<int> row_off{0};
    std::vector<PetscInt> rows;
    std::vector<int> sample_off{0};
    std::vector<Real> weight;
    std::vector<int> outer;
    std::vector<int> term_off{0};
    std::vector<PetscInt> term_idx;
    std::vector<Real> term_phi;
    // Distinct coefficient indices per pair (the inputs of its weight).
    std::vector<int> dof_off{0};
    std::vector<PetscInt> dofs;

    [[nodiscard]] int pairs() const { return static_cast<int>(row_off.size()) - 1; }
};

} // namespace detail

namespace {

using detail::MaterialPairRules;

// Forward-mode number: a value and one directional derivative (nested for second derivatives).
template <class T>
struct Fwd {
    T v{};
    T d{};
    Fwd() = default;
    Fwd(Real x) : v(x) {} // NOLINT: constants mix in
    Fwd(T a, T b) : v(a), d(b) {}
    friend Fwd operator+(const Fwd& a, const Fwd& b) { return {a.v + b.v, a.d + b.d}; }
    friend Fwd operator-(const Fwd& a, const Fwd& b) { return {a.v - b.v, a.d - b.d}; }
    friend Fwd operator*(const Fwd& a, const Fwd& b) { return {a.v * b.v, a.d * b.v + a.v * b.d}; }
    friend Fwd operator/(const Fwd& a, const Fwd& b)
    {
        const T q = a.v / b.v;
        return {q, (a.d - q * b.d) / b.v};
    }
    Fwd& operator+=(const Fwd& b) { return *this = *this + b; }
};

Real value_of(Real x) { return x; }
template <class T>
Real value_of(const Fwd<T>& x)
{
    return value_of(x.v);
}

// The weight of pair p from the coefficient values val(local index) (a Num each).
template <class Num, class Val>
Num pair_weight(const MaterialPairRules& R, int p, const Val& val, bool check)
{
    const int s0 = R.sample_off[p], s1 = R.sample_off[p + 1];
    if (s0 == s1) return Num(1);
    auto sample = [&](int q) {
        Num v(0.0);
        for (int t = R.term_off[q]; t < R.term_off[q + 1]; ++t) v += Num(R.term_phi[t]) * val(R.term_idx[t]);
        if (check) {
            const Real x = value_of(v);
            if (!(x > 0) || !std::isfinite(x))
                throw Error("MaterialHodgeStar: the coefficient must be positive and finite, got " +
                            std::to_string(x));
        }
        return v;
    };
    Num result(0.0);
    if (R.center) {
        result = sample(s0);
    } else {
        Num sum_w(0.0), sum_wv(0.0), sum_wiv(0.0), out_w(0.0), out_wiv(0.0);
        int q = s0;
        while (q < s1) {
            const int o = R.outer[q];
            Num in_w(0.0), in_wv(0.0);
            for (; q < s1 && R.outer[q] == o; ++q) {
                const Num w(R.weight[q]);
                const Num v = sample(q);
                sum_w += w;
                sum_wv += w * v;
                if (R.average == CoefficientAverage::Harmonic) sum_wiv += w / v;
                in_w += w;
                in_wv += w * v;
            }
            if (R.average == CoefficientAverage::Layered) {
                out_w += in_w;
                out_wiv += in_w * in_w / in_wv;
            }
        }
        switch (R.average) {
        case CoefficientAverage::Point:
        case CoefficientAverage::Arithmetic: result = sum_wv / sum_w; break;
        case CoefficientAverage::Harmonic: result = sum_w / sum_wiv; break;
        case CoefficientAverage::Layered: result = out_w / out_wiv; break;
        }
    }
    if (R.reciprocal) result = Num(1.0) / result;
    return result;
}

// The derivatives g[q - s0] = dW_p / dv_q of the weight of pair p in its sample values v_q (each linear in the
// coefficient: v_q = sum_t phi_t c_(idx_t)), in one pass: the gradient of W_p in the coefficient is then
// sum_q g_q phi_t at idx_t. With Num a forward number along v, the derivatives of g along v give the gradient
// of dW_p[v].
template <class Num, class Val>
void pair_sample_gradient(const MaterialPairRules& R, int p, const Val& val, bool check, std::vector<Num>& g)
{
    const int s0 = R.sample_off[p], s1 = R.sample_off[p + 1];
    g.assign(static_cast<std::size_t>(s1 - s0), Num(0.0));
    if (s0 == s1) return;
    std::vector<Num> v(static_cast<std::size_t>(s1 - s0), Num(0.0));
    for (int q = s0; q < s1; ++q) {
        Num x(0.0);
        for (int t = R.term_off[q]; t < R.term_off[q + 1]; ++t) x += Num(R.term_phi[t]) * val(R.term_idx[t]);
        if (check) {
            const Real a = value_of(x);
            if (!(a > 0) || !std::isfinite(a))
                throw Error("MaterialHodgeStar: the coefficient must be positive and finite, got " +
                            std::to_string(a));
        }
        v[q - s0] = x;
    }
    Num W(0.0);
    if (R.center) {
        W = v[0];
        g[0] = Num(1.0);
    } else {
        Num sum_w(0.0), sum_wv(0.0), sum_wiv(0.0);
        for (int q = s0; q < s1; ++q) {
            const Num w(R.weight[q]);
            sum_w += w;
            sum_wv += w * v[q - s0];
            if (R.average == CoefficientAverage::Harmonic) sum_wiv += w / v[q - s0];
        }
        switch (R.average) {
        case CoefficientAverage::Point:
        case CoefficientAverage::Arithmetic:
            // W = sum w v / sum w.
            W = sum_wv / sum_w;
            for (int q = s0; q < s1; ++q) g[q - s0] = Num(R.weight[q]) / sum_w;
            break;
        case CoefficientAverage::Harmonic:
            // W = sum w / sum (w / v): dW/dv_q = W^2 w_q / (v_q^2 sum w).
            W = sum_w / sum_wiv;
            for (int q = s0; q < s1; ++q)
                g[q - s0] = W * W * Num(R.weight[q]) / (v[q - s0] * v[q - s0] * sum_w);
            break;
        case CoefficientAverage::Layered: {
            // W = sum w / sum_o (w_o^2 / (w v)_o) over the outer groups o: dW/dv_q = W^2 w_o^2 w_q / (sum w (w v)_o^2).
            Num out_wiv(0.0);
            std::vector<Num> in_w, in_wv;
            for (int q = s0; q < s1;) {
                const int o = R.outer[q];
                Num a(0.0), b(0.0);
                for (; q < s1 && R.outer[q] == o; ++q) {
                    a += Num(R.weight[q]);
                    b += Num(R.weight[q]) * v[q - s0];
                }
                in_w.push_back(a);
                in_wv.push_back(b);
                out_wiv += a * a / b;
            }
            W = sum_w / out_wiv;
            std::size_t k = 0;
            for (int q = s0; q < s1; ++k) {
                const int o = R.outer[q];
                const Num f = W * W * in_w[k] * in_w[k] / (sum_w * in_wv[k] * in_wv[k]);
                for (; q < s1 && R.outer[q] == o; ++q) g[q - s0] = f * Num(R.weight[q]);
            }
            break;
        }
        }
    }
    if (R.reciprocal) {
        // d(1/W) = -dW / W^2.
        const Num f = Num(0.0) - Num(1.0) / (W * W);
        for (auto& x : g) x = f * x;
    }
}

// --- Building the rules -------------------------------------------------------------------------------

template <int Dim>
std::shared_ptr<const MaterialPairRules> build_rules(const FormSpace& range, const FormSpace& coefficient,
                                                     const MaterialOptions& options, int ks, Complex straight_host,
                                                     bool reciprocal)
{
    const Geometry& G = range.manifold().geometry();
    std::array<stag::AxisGrid, Dim> axes;
    const MappedGeometry* mapped = nullptr;
    if (const auto* r = dynamic_cast<const stag::RectilinearGeometry<Dim>*>(&G)) {
        for (int a = 0; a < Dim; ++a) axes[a] = r->axis(a);
    } else if (const auto* m = dynamic_cast<const stag::GridMappedGeometry<Dim>*>(&G)) {
        if (!m->is_orthogonal())
            throw TypeError("MaterialHodgeStar: the diagonal Hodge star takes materials only on orthogonal maps");
        for (int a = 0; a < Dim; ++a) axes[a] = m->reference_axis(a);
        mapped = m;
    } else {
        throw TypeError("MaterialHodgeStar: needs a rectilinear or grid-mapped geometry");
    }
    const auto* rs = dynamic_cast<const stag::FormSpace<Dim>*>(&range);
    const auto* cs = dynamic_cast<const stag::FormSpace<Dim>*>(&coefficient);
    if (!rs || !cs) throw TypeError("MaterialHodgeStar: needs structured spaces");
    const bool pwc = coefficient.cells().complex == Complex::Dual;
    const int ncomp = coefficient.type().bundle.rank();

    auto R = std::make_shared<MaterialPairRules>();
    R->average = options.average;
    R->center = options.average == CoefficientAverage::Point && !pwc;
    R->reciprocal = reciprocal;

    const int npts = pwc ? 1 : std::max(1, (options.quadrature.order + 2) / 2);
    std::vector<double> qx, qw;
    stag::detail::gauss_legendre(npts, qx, qw);

    DM rdm = range.dm(), cdm = coefficient.dm();
    const auto rl = stag::detail::local_layout(rdm);
    const auto rslots = stag::detail::slots_of(rdm, Dim);
    const auto cl = stag::detail::local_layout(cdm);
    const auto cslots = stag::detail::slots_of(cdm, Dim);
    const unsigned c_axes = cs->strata()[0].axes;
    const int c_si = stag::detail::stratum_index(c_axes, Dim);
    const int rrank = range.type().bundle.rank();

    struct AxisPoint {
        double x;
        double w;
        int cell;
    };

    for (const auto& s : rs->strata()) {
        const int rsi = stag::detail::stratum_index(s.axes, Dim);
        const unsigned straight_axes =
            straight_host == Complex::Primal ? s.axes : stag::complement(s.axes, Dim);
        const unsigned along =
            options.series == MaterialSeries::Straight ? straight_axes : stag::complement(straight_axes, Dim);
        int comp = 0;
        if (ncomp > 1) {
            const unsigned m =
                options.reading == FieldKind::OneForm ? straight_axes : stag::complement(straight_axes, Dim);
            if (std::popcount(m) != 1)
                throw TypeError("MaterialHodgeStar: a tensor coefficient read as " +
                                std::string(options.reading == FieldKind::OneForm ? "a 1-form" : "an (n-1)-form") +
                                " does not apply to the diagonal star on these cells (degree " + std::to_string(ks) +
                                "); use a scalar coefficient");
            comp = std::countr_zero(m);
        }
        // The terms of the coefficient's value at reference point xi in cell `cell` (per axis).
        auto add_terms = [&](const double* xi, const int* cell) {
            if (pwc) {
                R->term_idx.push_back(cl.index(cell[0], Dim > 1 ? cell[1] : 0, Dim > 2 ? cell[2] : 0,
                                               cslots.s[c_si][comp]));
                R->term_phi.push_back(1);
                return;
            }
            double sx[3] = {0, 0, 0};
            for (int ax = 0; ax < Dim; ++ax) {
                const double lo = axes[ax].vertex(cell[ax]), hi = axes[ax].vertex(cell[ax] + 1);
                sx[ax] = std::clamp((xi[ax] - lo) / (hi - lo), 0.0, 1.0);
            }
            for (int q = 0; q < (1 << Dim); ++q) {
                double w = 1;
                int v[3] = {0, 0, 0};
                for (int ax = 0; ax < Dim; ++ax) {
                    const int b = (q >> ax) & 1;
                    w *= b ? sx[ax] : 1 - sx[ax];
                    v[ax] = cell[ax] + b;
                }
                if (w == 0) continue;
                R->term_idx.push_back(cl.index(v[0], v[1], v[2], cslots.s[c_si][comp]));
                R->term_phi.push_back(w);
            }
        };
        auto volume_factor = [&](const double* xi) {
            if (!mapped) return 1.0;
            Real r[3] = {0, 0, 0}, J[9];
            for (int ax = 0; ax < Dim; ++ax) {
                double x = xi[ax];
                if (axes[ax].periodic) {
                    double t = std::fmod(x - axes[ax].origin, axes[ax].length);
                    if (t < 0) t += axes[ax].length;
                    x = axes[ax].origin + t;
                }
                r[ax] = x;
            }
            mapped->jacobian(std::span<const Real>(r, Dim), std::span<Real>(J, Dim * Dim));
            Real det;
            if (Dim == 1) det = J[0];
            else if (Dim == 2) det = J[0] * J[3] - J[1] * J[2];
            else
                det = J[0] * (J[4] * J[8] - J[5] * J[7]) - J[1] * (J[3] * J[8] - J[5] * J[6]) +
                      J[2] * (J[3] * J[7] - J[4] * J[6]);
            return static_cast<double>(std::abs(det));
        };

        const auto box = stag::detail::owned_cells(rdm, s.axes);
        std::array<std::vector<AxisPoint>, 3> pts;
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const int idx[3] = {i, j, k};
                    for (int c = 0; c < rrank; ++c) R->rows.push_back(rl.index(i, j, k, rslots.s[rsi][c]));
                    R->row_off.push_back(static_cast<int>(R->rows.size()));
                    bool empty = false;
                    double centre[3] = {0, 0, 0};
                    int centre_cell[3] = {0, 0, 0};
                    for (int ax = 0; ax < Dim; ++ax) {
                        const stag::AxisGrid& ag = axes[ax];
                        const double xi = ag.vertex(idx[ax]);
                        const int N = ag.N;
                        auto& p = pts[ax];
                        p.clear();
                        auto add = [&](double lo, double hi, int cell) {
                            for (int q = 0; q < npts; ++q) p.push_back({lo + qx[q] * (hi - lo), qw[q] * (hi - lo), cell});
                        };
                        if ((s.axes >> ax) & 1u) {
                            const double xn = ag.vertex(idx[ax] + 1);
                            centre[ax] = 0.5 * (xi + xn);
                            centre_cell[ax] = idx[ax];
                            if (!ag.periodic && (idx[ax] < 0 || idx[ax] >= N)) empty = true;
                            else add(xi, xn, idx[ax]);
                        } else {
                            centre[ax] = xi;
                            // The vertex: the left end of cell idx, or the right end of the last cell.
                            centre_cell[ax] = (!ag.periodic && idx[ax] >= N) ? N - 1 : idx[ax];
                            const bool per = ag.periodic;
                            if (per || (idx[ax] >= 1 && idx[ax] <= N)) add(ag.centre(idx[ax] - 1), xi, idx[ax] - 1);
                            if (per || (idx[ax] >= 0 && idx[ax] <= N - 1)) add(xi, ag.centre(idx[ax]), idx[ax]);
                            if (p.empty()) empty = true;
                        }
                    }
                    if (!empty) {
                        if (R->center) {
                            R->weight.push_back(1);
                            R->outer.push_back(0);
                            add_terms(centre, centre_cell);
                            R->term_off.push_back(static_cast<int>(R->term_idx.size()));
                        } else {
                            int no = 1, ni = 1;
                            for (int ax = 0; ax < Dim; ++ax)
                                ((along >> ax) & 1u ? no : ni) *= static_cast<int>(pts[ax].size());
                            for (int o = 0; o < no; ++o)
                                for (int in = 0; in < ni; ++in) {
                                    double x[3] = {0, 0, 0}, w = 1;
                                    int cell[3] = {0, 0, 0};
                                    int ro = o, ri = in;
                                    for (int ax = 0; ax < Dim; ++ax) {
                                        const int m = static_cast<int>(pts[ax].size());
                                        int& r = (along >> ax) & 1u ? ro : ri;
                                        const AxisPoint& ap = pts[ax][r % m];
                                        r /= m;
                                        x[ax] = ap.x;
                                        w *= ap.w;
                                        cell[ax] = ap.cell;
                                    }
                                    R->weight.push_back(w * volume_factor(x));
                                    R->outer.push_back(o);
                                    add_terms(x, cell);
                                    R->term_off.push_back(static_cast<int>(R->term_idx.size()));
                                }
                        }
                    }
                    R->sample_off.push_back(static_cast<int>(R->weight.size()));
                    const int p = R->pairs() - 1;
                    std::vector<PetscInt> d(R->term_idx.begin() + R->term_off[R->sample_off[p]],
                                            R->term_idx.begin() + R->term_off[R->sample_off[p + 1]]);
                    std::sort(d.begin(), d.end());
                    d.erase(std::unique(d.begin(), d.end()), d.end());
                    R->dofs.insert(R->dofs.end(), d.begin(), d.end());
                    R->dof_off.push_back(static_cast<int>(R->dofs.size()));
                }
    }
    return R;
}

// --- Host access ------------------------------------------------------------------------------------------

// Read access to the ghosted local values of a form.
struct LocalRead {
    Vec v;
    const PetscScalar* a = nullptr;
    explicit LocalRead(const Form& f) : v(f.local_vec()) { DECLIB_PETSC(VecGetArrayRead(v, &a)); }
    ~LocalRead() { VecRestoreArrayRead(v, &a); }
    LocalRead(const LocalRead&) = delete;
    LocalRead& operator=(const LocalRead&) = delete;
};

// A zeroed local vector of `dm` written on the host and moved into `out` (INSERT for owned rows, ADD for
// covectors summed over ghosts).
struct LocalWrite {
    DM dm;
    Vec v = nullptr;
    PetscScalar* a = nullptr;
    explicit LocalWrite(DM d) : dm(d)
    {
        DECLIB_PETSC(DMGetLocalVector(dm, &v));
        DECLIB_PETSC(VecSet(v, 0));
        DECLIB_PETSC(VecGetArray(v, &a));
    }
    void finish(Form& out, InsertMode mode)
    {
        DECLIB_PETSC(VecRestoreArray(v, &a));
        a = nullptr;
        Vec g = out.global_vec();
        DECLIB_PETSC(VecSet(g, 0));
        DECLIB_PETSC(DMLocalToGlobal(dm, v, mode, g));
        out.clear_data();
        DECLIB_PETSC(DMRestoreLocalVector(dm, &v));
        v = nullptr;
    }
    ~LocalWrite()
    {
        if (a) VecRestoreArray(v, &a);
        if (v) DMRestoreLocalVector(dm, &v);
    }
    LocalWrite(const LocalWrite&) = delete;
    LocalWrite& operator=(const LocalWrite&) = delete;
};

bool needs_check(const MaterialPairRules& R)
{
    return R.reciprocal || R.average == CoefficientAverage::Harmonic || R.average == CoefficientAverage::Layered;
}

// W_p(c) for every pair.
std::vector<Real> weights_at(const MaterialPairRules& R, const Form& c)
{
    LocalRead cr(c);
    std::vector<Real> W(static_cast<std::size_t>(R.pairs()));
    const bool check = needs_check(R);
    for (int p = 0; p < R.pairs(); ++p)
        W[p] = pair_weight<Real>(R, p, [&](PetscInt i) { return Real(PetscRealPart(cr.a[i])); }, check);
    return W;
}

// dW_p[dc] at c.
std::vector<Real> weight_directional(const MaterialPairRules& R, const Form& c, const Form& dc)
{
    LocalRead cr(c), dr(dc);
    std::vector<Real> D(static_cast<std::size_t>(R.pairs()));
    const bool check = needs_check(R);
    using N1 = Fwd<Real>;
    for (int p = 0; p < R.pairs(); ++p)
        D[p] = pair_weight<N1>(
                   R, p, [&](PetscInt i) { return N1(PetscRealPart(cr.a[i]), PetscRealPart(dr.a[i])); }, check)
                   .d;
    return D;
}

// d^2 W_p[v, u] at c.
std::vector<Real> weight_second(const MaterialPairRules& R, const Form& c, const Form& v, const Form& u)
{
    LocalRead cr(c), vr(v), ur(u);
    std::vector<Real> D(static_cast<std::size_t>(R.pairs()));
    const bool check = needs_check(R);
    using N1 = Fwd<Real>;
    using N2 = Fwd<N1>;
    for (int p = 0; p < R.pairs(); ++p)
        D[p] = pair_weight<N2>(
                   R, p,
                   [&](PetscInt i) {
                       return N2(N1(PetscRealPart(cr.a[i]), PetscRealPart(ur.a[i])), N1(PetscRealPart(vr.a[i]), 0));
                   },
                   check)
                   .d.d;
    return D;
}

// out += sum_p s_p grad_c W_p (with `v`: grad_c of dW_p[v]) into the local array `out` of the coefficient.
void weight_gradient(const MaterialPairRules& R, const Form& c, const Form* v, const std::vector<Real>& s,
                     PetscScalar* out)
{
    LocalRead cr(c);
    std::unique_ptr<LocalRead> vr;
    if (v) vr = std::make_unique<LocalRead>(*v);
    const bool check = needs_check(R);
    using N1 = Fwd<Real>;
    std::vector<Real> g;
    std::vector<N1> gd;
    for (int p = 0; p < R.pairs(); ++p) {
        if (s[p] == 0) continue;
        if (!v) {
            pair_sample_gradient<Real>(R, p, [&](PetscInt i) { return Real(PetscRealPart(cr.a[i])); }, check, g);
        } else {
            pair_sample_gradient<N1>(
                R, p, [&](PetscInt i) { return N1(PetscRealPart(cr.a[i]), PetscRealPart(vr->a[i])); }, check, gd);
            g.resize(gd.size());
            for (std::size_t q = 0; q < gd.size(); ++q) g[q] = gd[q].d;
        }
        const int s0 = R.sample_off[p];
        for (int q = s0; q < R.sample_off[p + 1]; ++q)
            for (int t = R.term_off[q]; t < R.term_off[q + 1]; ++t)
                out[R.term_idx[t]] += s[p] * g[q - s0] * R.term_phi[t];
    }
}

// y = scale ⊙ z (per pair, every component), into y.
void scale_rows(const MaterialPairRules& R, const std::vector<Real>& scale, const Form& z, Form& y)
{
    LocalRead zr(z);
    LocalWrite yw(y.space().dm());
    for (int p = 0; p < R.pairs(); ++p)
        for (int r = R.row_off[p]; r < R.row_off[p + 1]; ++r) yw.a[R.rows[r]] = scale[p] * zr.a[R.rows[r]];
    yw.finish(y, INSERT_VALUES);
}

// s_p = sum over the components of the pair of a b.
std::vector<Real> row_dots(const MaterialPairRules& R, const Form& a, const Form& b)
{
    LocalRead ar(a), br(b);
    std::vector<Real> s(static_cast<std::size_t>(R.pairs()), 0);
    for (int p = 0; p < R.pairs(); ++p)
        for (int r = R.row_off[p]; r < R.row_off[p + 1]; ++r)
            s[p] += PetscRealPart(ar.a[R.rows[r]] * br.a[R.rows[r]]);
    return s;
}

// --- Derivative operators -------------------------------------------------------------------------------

using StarPtr = std::shared_ptr<const MaterialHodgeStar>;

// The derivative in x at c: star_{w(c)}.
class InForm final : public LinearOperator {
public:
    InForm(StarPtr S, std::shared_ptr<const MaterialPairRules> R, const Form& c)
        : S_(std::move(S)), R_(std::move(R)), c_(&c)
    {
    }
    const SpacePtr& domain() const noexcept override { return S_->input(1); }
    const SpacePtr& range() const noexcept override { return S_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        Form z = range()->zeros();
        S_->base()->apply(x, z);
        scale_rows(*R_, weights_at(*R_, *c_), z, y);
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        Form t = range()->zeros();
        scale_rows(*R_, weights_at(*R_, *c_), y, t);
        S_->base()->apply_transpose(t, x);
        x.clear_data();
    }
    Mat assemble(MatType type) const override
    {
        Mat A = S_->base()->assemble(type);
        Form w = S_->weights(*c_);
        DECLIB_PETSC(MatDiagonalScale(A, w.global_vec(), nullptr));
        return A;
    }
    bool is_diagonal() const noexcept override { return S_->base()->is_diagonal(); }
    std::string name() const override { return S_->name() + " in the form"; }

protected:
    PetscObjectState cache_key() const override { return c_->state(); }

private:
    StarPtr S_;
    std::shared_ptr<const MaterialPairRules> R_;
    const Form* c_;
};

// The derivative in c at (c, x): dc -> (star x) ⊙ dW[dc].
class InCoefficient final : public LinearOperator {
public:
    InCoefficient(StarPtr S, std::shared_ptr<const MaterialPairRules> R, const Form& c, const Form& x)
        : S_(std::move(S)), R_(std::move(R)), c_(&c), x_(&x)
    {
    }
    const SpacePtr& domain() const noexcept override { return S_->input(0); }
    const SpacePtr& range() const noexcept override { return S_->range(); }
    void apply(const Form& dc, Form& y) const override
    {
        Form z = range()->zeros();
        S_->base()->apply(*x_, z);
        scale_rows(*R_, weight_directional(*R_, *c_, dc), z, y);
    }
    void apply_transpose(const Form& y, Form& dc) const override
    {
        Form z = range()->zeros();
        S_->base()->apply(*x_, z);
        LocalWrite out(domain()->dm());
        weight_gradient(*R_, *c_, nullptr, row_dots(*R_, y, z), out.a);
        out.finish(dc, ADD_VALUES);
    }
    Mat assemble(MatType type) const override
    {
        Form z = range()->zeros();
        S_->base()->apply(*x_, z);
        LocalRead cr(*c_), zr(z);
        std::vector<PetscInt> ri, ci;
        std::vector<PetscScalar> v;
        const auto& R = *R_;
        const bool check = needs_check(R);
        using N1 = Fwd<Real>;
        for (int p = 0; p < R.pairs(); ++p)
            for (int t = R.dof_off[p]; t < R.dof_off[p + 1]; ++t) {
                const PetscInt j = R.dofs[t];
                const Real g =
                    pair_weight<N1>(
                        R, p, [&](PetscInt i) { return N1(PetscRealPart(cr.a[i]), i == j ? 1.0 : 0.0); }, check)
                        .d;
                for (int r = R.row_off[p]; r < R.row_off[p + 1]; ++r) {
                    ri.push_back(R.rows[r]);
                    ci.push_back(j);
                    v.push_back(g * zr.a[R.rows[r]]);
                }
            }
        return detail::assemble_coo_local(range()->dm(), domain()->dm(), ri, ci, v, type);
    }
    std::string name() const override { return S_->name() + " in the coefficient"; }

protected:
    PetscObjectState cache_key() const override { return c_->state() + x_->state(); }

private:
    StarPtr S_;
    std::shared_ptr<const MaterialPairRules> R_;
    const Form* c_;
    const Form* x_;
};

} // namespace

// --- Lowering (the stencil representation, src/ir/) --------------------------------------------------------

// The weight of the pairs of each stratum of `range` as an expression of the coefficient (field c of the
// program), from the same samples as build_rules(): per axis, the sample points of the pair's cell (a cell
// axis of the stratum) or of the two half cells next to its vertex (a vertex axis), with their quadrature
// weights and interpolation coordinates as tables indexed by the element index; the samples are their
// tensor products. A half cell beyond a wall is guarded (its samples count nothing, as the rules leave them
// out). Rectilinear geometries only (no volume factor of a map). Per range stratum: the weight.
template <int Dim>
bool lower_weights(ir::Program& p, int c, int guard_field, const FormSpace& range, const FormSpace& coefficient,
                   const MaterialOptions& options, Complex straight_host, bool reciprocal,
                   std::map<unsigned, ir::Ref>& weight)
{
    const auto* geo = dynamic_cast<const stag::RectilinearGeometry<Dim>*>(&range.manifold().geometry());
    const auto* rs = dynamic_cast<const stag::FormSpace<Dim>*>(&range);
    if (!geo || !rs) return false;
    std::array<stag::AxisGrid, Dim> axes;
    for (int a = 0; a < Dim; ++a) axes[a] = geo->axis(a);
    const bool pwc = coefficient.cells().complex == Complex::Dual;
    const int ncomp = coefficient.type().bundle.rank();
    const bool center = options.average == CoefficientAverage::Point && !pwc;
    const int npts = pwc ? 1 : std::max(1, (options.quadrature.order + 2) / 2);
    std::vector<double> qx, qw;
    stag::detail::gauss_legendre(npts, qx, qw);
    const unsigned all = (1u << Dim) - 1u;
    static const char* axis_name = "xyz";

    // One sample point along an axis: its cell offset, weight and interpolation coordinate (tables), and
    // the guard offset of its half cell (0 or -1; none on a cell axis).
    struct AxisSlot {
        int cell = 0;
        ir::Ref w = -1, sx = -1;
        bool guarded = false;
    };
    for (const auto& s : rs->strata()) {
        const unsigned straight_axes = straight_host == Complex::Primal ? s.axes : stag::complement(s.axes, Dim);
        const unsigned along =
            options.series == MaterialSeries::Straight ? straight_axes : stag::complement(straight_axes, Dim);
        int comp = 0;
        if (ncomp > 1) {
            const unsigned m =
                options.reading == FieldKind::OneForm ? straight_axes : stag::complement(straight_axes, Dim);
            if (std::popcount(m) != 1) return false;
            comp = std::countr_zero(m);
        }
        std::array<std::vector<AxisSlot>, Dim> slots;
        for (int ax = 0; ax < Dim; ++ax) {
            const stag::AxisGrid& ag = axes[ax];
            const int N = ag.N;
            const bool cell_axis = (s.axes >> ax) & 1u;
            const int count = cell_axis || ag.periodic ? N : N + 1;
            if (center) {
                // The centre of the pair's cell: its vertex on a vertex axis (the coefficient there, exactly),
                // the middle of the cell on a cell axis.
                AxisSlot sl;
                if (cell_axis) {
                    std::vector<Scalar> sx(static_cast<std::size_t>(count));
                    for (int i = 0; i < count; ++i) {
                        const double lo = ag.vertex(i), hi = ag.vertex(i + 1);
                        sx[static_cast<std::size_t>(i)] = std::clamp((0.5 * (lo + hi) - lo) / (hi - lo), 0.0, 1.0);
                    }
                    sl.sx = p.table(p.add_table(ax, 1, ag.periodic, std::move(sx),
                                                std::string("material centre along ") + axis_name[ax]),
                                    0);
                }
                slots[static_cast<std::size_t>(ax)].push_back(sl);
                continue;
            }
            // Slots: the npts points of the cell, or of the left then the right half cell.
            const int halves = cell_axis ? 1 : 2;
            const int width = halves * npts;
            std::vector<Scalar> w(static_cast<std::size_t>(count * width), 0), sx(w.size(), 0);
            for (int i = 0; i < count; ++i)
                for (int h = 0; h < halves; ++h) {
                    double lo, hi;
                    int cell;
                    if (cell_axis) {
                        lo = ag.vertex(i);
                        hi = ag.vertex(i + 1);
                        cell = i;
                    } else if (h == 0) {
                        if (!(ag.periodic || (i >= 1 && i <= N))) continue;
                        lo = ag.centre(i - 1);
                        hi = ag.vertex(i);
                        cell = i - 1;
                    } else {
                        if (!(ag.periodic || (i >= 0 && i <= N - 1))) continue;
                        lo = ag.vertex(i);
                        hi = ag.centre(i);
                        cell = i;
                    }
                    for (int q = 0; q < npts; ++q) {
                        const double x = lo + qx[static_cast<std::size_t>(q)] * (hi - lo);
                        const auto at = static_cast<std::size_t>(i * width + h * npts + q);
                        w[at] = qw[static_cast<std::size_t>(q)] * (hi - lo);
                        const double vlo = ag.vertex(cell), vhi = ag.vertex(cell + 1);
                        sx[at] = std::clamp((x - vlo) / (vhi - vlo), 0.0, 1.0);
                    }
                }
            const int tw = p.add_table(ax, width, ag.periodic, std::move(w),
                                       std::string("material sample weights along ") + axis_name[ax]);
            const int ts = pwc ? -1
                               : p.add_table(ax, width, ag.periodic, std::move(sx),
                                             std::string("material sample coordinates along ") + axis_name[ax]);
            for (int h = 0; h < halves; ++h)
                for (int q = 0; q < npts; ++q) {
                    AxisSlot sl;
                    sl.cell = cell_axis ? 0 : h - 1;
                    sl.guarded = !cell_axis;
                    sl.w = p.table(tw, h * npts + q);
                    if (ts >= 0) sl.sx = p.table(ts, h * npts + q);
                    slots[static_cast<std::size_t>(ax)].push_back(sl);
                }
        }
        // e where every guarded half cell of the axes in `mask` at the slots `at` lies in the domain.
        auto guarded = [&](ir::Ref e, const std::array<int, Dim>& at, unsigned mask) {
            for (int ax = 0; ax < Dim; ++ax) {
                const AxisSlot& sl = slots[static_cast<std::size_t>(ax)][static_cast<std::size_t>(at[ax])];
                if (!((mask >> ax) & 1u) || !sl.guarded) continue;
                ir::Offset o{0, 0, 0};
                o[static_cast<std::size_t>(ax)] = sl.cell;
                e = p.guard(e, guard_field, 1u << ax, o, 1u << ax);
            }
            return e;
        };
        // The coefficient's value at the sample `at`.
        auto value = [&](const std::array<int, Dim>& at) {
            ir::Offset cell{0, 0, 0};
            for (int ax = 0; ax < Dim; ++ax)
                cell[static_cast<std::size_t>(ax)] = slots[static_cast<std::size_t>(ax)][static_cast<std::size_t>(at[ax])].cell;
            if (pwc) return p.read(c, all, comp, cell);
            ir::Ref v = -1;
            for (unsigned b = 0; b < (1u << Dim); ++b) {
                ir::Ref phi = -1;
                ir::Offset o = cell;
                bool zero = false;
                for (int ax = 0; ax < Dim; ++ax) {
                    const AxisSlot& sl = slots[static_cast<std::size_t>(ax)][static_cast<std::size_t>(at[ax])];
                    const bool hi = (b >> ax) & 1u;
                    ir::Ref f;
                    if (sl.sx < 0) { // a vertex axis of the centre: the vertex itself
                        if (hi) zero = true;
                        f = p.constant(1);
                    } else {
                        f = hi ? sl.sx : p.subtract(p.constant(1), sl.sx);
                    }
                    if (hi) ++o[static_cast<std::size_t>(ax)];
                    phi = phi < 0 ? f : p.multiply(phi, f);
                }
                if (zero) continue;
                const ir::Ref t = p.multiply(phi, p.read(c, 0, comp, o));
                v = v < 0 ? t : p.add(v, t);
            }
            return v;
        };
        ir::Ref result;
        if (center) {
            result = value(std::array<int, Dim>{});
        } else {
            // The samples, outer (along) slots first, each with its weight.
            std::array<int, Dim> size{};
            for (int ax = 0; ax < Dim; ++ax) size[ax] = static_cast<int>(slots[static_cast<std::size_t>(ax)].size());
            const unsigned inner = all & ~along;
            ir::Ref sum_w = -1, sum_wv = -1, sum_wiv = -1, out_w = -1, out_wiv = -1;
            auto acc = [&](ir::Ref& a, ir::Ref t) { a = a < 0 ? t : p.add(a, t); };
            std::function<void(int, bool, std::array<int, Dim>&, const std::function<void(std::array<int, Dim>&)>&)>
                each = [&](int ax, bool outer, std::array<int, Dim>& at,
                           const std::function<void(std::array<int, Dim>&)>& f) {
                    if (ax < 0) {
                        f(at);
                        return;
                    }
                    if (((along >> ax) & 1u) != (outer ? 1u : 0u)) {
                        each(ax - 1, outer, at, f);
                        return;
                    }
                    for (int q = 0; q < size[ax]; ++q) {
                        at[ax] = q;
                        each(ax - 1, outer, at, f);
                    }
                };
            std::array<int, Dim> at{};
            each(Dim - 1, true, at, [&](std::array<int, Dim>& ao) {
                ir::Ref in_w = -1, in_wv = -1;
                each(Dim - 1, false, ao, [&](std::array<int, Dim>& ai) {
                    ir::Ref w = -1;
                    for (int ax = 0; ax < Dim; ++ax) {
                        const ir::Ref f = slots[static_cast<std::size_t>(ax)][static_cast<std::size_t>(ai[ax])].w;
                        w = w < 0 ? f : p.multiply(w, f);
                    }
                    const ir::Ref v = value(ai);
                    const ir::Ref wv = p.multiply(w, v);
                    acc(sum_w, guarded(w, ai, all));
                    acc(sum_wv, guarded(wv, ai, all));
                    if (options.average == CoefficientAverage::Harmonic) acc(sum_wiv, guarded(p.divide(w, v), ai, all));
                    acc(in_w, guarded(w, ai, inner));
                    acc(in_wv, guarded(wv, ai, inner));
                });
                if (options.average == CoefficientAverage::Layered) {
                    acc(out_w, guarded(in_w, ao, along));
                    acc(out_wiv, guarded(p.divide(p.multiply(in_w, in_w), in_wv), ao, along));
                }
            });
            switch (options.average) {
            case CoefficientAverage::Point:
            case CoefficientAverage::Arithmetic: result = p.divide(sum_wv, sum_w); break;
            case CoefficientAverage::Harmonic: result = p.divide(sum_w, sum_wiv); break;
            case CoefficientAverage::Layered: result = p.divide(out_w, out_wiv); break;
            default: return false;
            }
        }
        if (reciprocal) result = p.divide(p.constant(1), result);
        weight[s.axes] = result;
    }
    return true;
}

// --- MaterialHodgeStar ----------------------------------------------------------------------------------

MaterialHodgeStar::MaterialHodgeStar(SpacePtr domain, SpacePtr coefficient, MaterialOptions options,
                                     std::shared_ptr<const HodgeStar> base, bool reciprocal)
    : domain_(std::move(domain)), coefficient_(std::move(coefficient)), options_(options), base_(std::move(base)),
      reciprocal_(reciprocal)
{
    const FormType& t = domain_->type();
    const int n = domain_->manifold().dimension();
    const Complex from = domain_->cells().complex;
    const int ks = from == Complex::Primal ? t.degree : n - t.degree;
    const Complex straight_host = t.orientation == Orientation::Straight ? from : opposite(from);
    switch (n) {
    case 1: rules_ = build_rules<1>(*base_->range(), *coefficient_, options_, ks, straight_host, reciprocal_); break;
    case 2: rules_ = build_rules<2>(*base_->range(), *coefficient_, options_, ks, straight_host, reciprocal_); break;
    case 3: rules_ = build_rules<3>(*base_->range(), *coefficient_, options_, ks, straight_host, reciprocal_); break;
    default: throw TypeError("MaterialHodgeStar: dimension 1 to 3");
    }
}

MaterialHodgeStar::~MaterialHodgeStar() = default;

namespace {

std::shared_ptr<const MaterialHodgeStar> checked(const SpacePtr& domain, const SpacePtr& coefficient,
                                                 const HodgeOptions& scheme, const std::shared_ptr<const HodgeStar>& base,
                                                 const char* who)
{
    if (!domain || !coefficient) throw Error(std::string(who) + ": null space");
    if (scheme.scheme != HodgeScheme::Diagonal || !base->is_diagonal())
        throw TypeError(std::string(who) + ": a material coefficient as an input needs HodgeScheme::Diagonal");
    const int n = domain->manifold().dimension();
    const FormType& c = coefficient->type();
    if (&coefficient->manifold() != &domain->manifold())
        throw TypeError(std::string(who) + ": the coefficient must live on the mesh of the star");
    if (c.degree != 0 || (c.bundle.rank() != 1 && c.bundle.rank() != n) ||
        (c.bundle.rank() > 1 && c.bundle.kind() != BundleKind::Trivial) ||
        (c.bundle.rank() == 1 && c.bundle.kind() != BundleKind::Scalar))
        throw TypeError(std::string(who) + ": the coefficient is a scalar 0-form, or one valued in a trivial bundle of "
                                           "rank n (a diagonal tensor); got " +
                        to_string(c));
    return nullptr;
}

} // namespace

std::shared_ptr<const MaterialHodgeStar> MaterialHodgeStar::create(SpacePtr domain, SpacePtr coefficient,
                                                                   MaterialOptions options, HodgeOptions scheme,
                                                                   bool reciprocal)
{
    if (!domain) throw Error("MaterialHodgeStar::create: null space");
    auto base = HodgeStar::create(domain, scheme);
    (void)checked(domain, coefficient, scheme, base, "MaterialHodgeStar::create");
    return std::shared_ptr<const MaterialHodgeStar>(
        new MaterialHodgeStar(std::move(domain), std::move(coefficient), options, std::move(base), reciprocal));
}

std::shared_ptr<const MaterialHodgeStar> material_mass(SpacePtr space, SpacePtr coefficient, MaterialOptions options,
                                                       HodgeOptions scheme, bool reciprocal)
{
    if (!space) throw Error("material_mass: null space");
    auto base = detail::mass_star(space, scheme, nullptr, "material_mass");
    (void)checked(space, coefficient, scheme, base, "material_mass");
    return std::shared_ptr<const MaterialHodgeStar>(
        new MaterialHodgeStar(std::move(space), std::move(coefficient), options, std::move(base), reciprocal));
}

const SpacePtr& MaterialHodgeStar::input(int s) const
{
    if (s == 0) return coefficient_;
    if (s == 1) return domain_;
    throw Error("MaterialHodgeStar: input 0 or 1");
}

const SpacePtr& MaterialHodgeStar::range() const noexcept { return base_->range(); }

void MaterialHodgeStar::apply(const std::vector<const Form*>& x, Form& y) const
{
    if (x.size() != 2) throw TypeError(name() + ": two inputs (coefficient, form)");
    Form z = range()->zeros();
    base_->apply(*x[1], z);
    scale_rows(*rules_, weights_at(*rules_, *x[0]), z, y);
}

bool MaterialHodgeStar::lower(ir::NodeBuilder& b) const
{
    if (b.inputs() != 2) return false;
    // The rows of the star without a material, written for the form (input 1).
    ir::NodeBuilder base(b.program(), {b.input(1)}, b.output());
    if (!base_->lower(base) || !base.reductions().empty()) return false;
    for (const auto& st : base.statements())
        if (st.region.kind != ir::Region::Kind::Owned) return false;
    const FormType& t = domain_->type();
    const Complex from = domain_->cells().complex;
    const Complex straight_host = t.orientation == Orientation::Straight ? from : opposite(from);
    std::map<unsigned, ir::Ref> weight;
    bool ok = false;
    switch (b.dimension()) {
    case 1: ok = lower_weights<1>(b.program(), b.input(0), b.output(), *base_->range(), *coefficient_, options_, straight_host, reciprocal_, weight); break;
    case 2: ok = lower_weights<2>(b.program(), b.input(0), b.output(), *base_->range(), *coefficient_, options_, straight_host, reciprocal_, weight); break;
    case 3: ok = lower_weights<3>(b.program(), b.input(0), b.output(), *base_->range(), *coefficient_, options_, straight_host, reciprocal_, weight); break;
    default: break;
    }
    if (!ok) return false;
    for (const auto& st : base.statements()) {
        const auto it = weight.find(st.stratum);
        if (it == weight.end()) return false;
        b.assign(st.stratum, st.component, b.program().multiply(it->second, st.value));
    }
    return true;
}

bool MaterialHodgeStar::is_linear_in(int s) const noexcept
{
    if (s == 1) return true;
    return !reciprocal_ &&
           (options_.average == CoefficientAverage::Arithmetic || options_.average == CoefficientAverage::Point);
}

OpPtr MaterialHodgeStar::derivative(int s, const std::vector<const Form*>& x) const
{
    auto self = std::static_pointer_cast<const MaterialHodgeStar>(shared_from_this());
    if (s == 1) return std::make_shared<const InForm>(self, rules_, *x[0]);
    if (s == 0) return std::make_shared<const InCoefficient>(self, rules_, *x[0], *x[1]);
    throw Error(name() + ": input 0 or 1");
}

bool MaterialHodgeStar::has_second_derivative(int, int) const noexcept { return true; }

void MaterialHodgeStar::apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                                const Form& u, Form& y) const
{
    const auto& R = *rules_;
    if (s == 1 && t == 1) {
        y.fill(0);
        return;
    }
    Form z = range()->zeros();
    if (s == 0 && t == 0) {
        base_->apply(*x[1], z);
        scale_rows(R, weight_second(R, *x[0], v, u), z, y);
    } else if (s == 0) {
        base_->apply(u, z);
        scale_rows(R, weight_directional(R, *x[0], v), z, y);
    } else {
        base_->apply(v, z);
        scale_rows(R, weight_directional(R, *x[0], u), z, y);
    }
}

void MaterialHodgeStar::apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x,
                                                          const Form& v, const Form& w, Form& z) const
{
    const auto& R = *rules_;
    if (s == 1 && t == 1) {
        z.fill(0);
        return;
    }
    Form q = range()->zeros();
    if (t == 1) {
        // s = 0: <w, star(u) dW[v]> = <star^T (w dW[v]), u>.
        scale_rows(R, weight_directional(R, *x[0], v), w, q);
        base_->apply_transpose(q, z);
        z.clear_data();
        return;
    }
    LocalWrite out(coefficient_->dm());
    if (s == 0) {
        base_->apply(*x[1], q);
        weight_gradient(R, *x[0], &v, row_dots(R, w, q), out.a);
    } else {
        base_->apply(v, q);
        weight_gradient(R, *x[0], nullptr, row_dots(R, w, q), out.a);
    }
    out.finish(z, ADD_VALUES);
}

std::string MaterialHodgeStar::name() const
{
    std::string w = reciprocal_ ? "1/w" : "w";
    return base_->name() + "_" + w + "(c)[" + to_string(options_.average) + "]";
}

Form MaterialHodgeStar::weights(const Form& c) const
{
    Form one = range()->zeros();
    {
        LocalWrite ow(range()->dm());
        const auto W = weights_at(*rules_, c);
        for (int p = 0; p < rules_->pairs(); ++p)
            for (int r = rules_->row_off[p]; r < rules_->row_off[p + 1]; ++r) ow.a[rules_->rows[r]] = W[p];
        ow.finish(one, INSERT_VALUES);
    }
    return one;
}

} // namespace declib
