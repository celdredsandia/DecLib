// DensityWeightedVelocity: X = F / rho_bar as statements of the stencil
// representation, in one graph node or (order 4, mapped geometries and
// non-periodic axes) a few.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/derived.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/interior_product.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "ir/num.hpp"
#include "operators/statement_node.hpp"
#include "stag/moments.hpp"
#include "stag/stencil.hpp"

namespace declib {

namespace {

using ir::Num;
using ir::Offset;

// A structured mapped geometry: the fourth-order face density works on its reference grid.
bool is_mapped(const FormSpace& s) { return !stag::axis_grids(s.manifold().geometry()).has_value(); }

// The faces with normal b: their stratum, and the cell on their low side
// (the one on their high side is one further along b).
struct Faces {
    unsigned stratum = 0;
    int b = 0;
    Offset low{0, 0, 0};
};

// What the face densities read from the grid.
struct FaceGrid {
    int n = 1;
    std::array<int, 3> N{1, 1, 1};
    std::array<bool, 3> periodic{true, true, true};
    int width = 0;         // ghost layers
    unsigned cells = 0;    // the stratum of the densities
    std::vector<Faces> faces;

    bool open() const { return !(periodic[0] && periodic[1] && periodic[2]); }
};

FaceGrid face_grid(const FormSpace& flux, const FormSpace& density)
{
    FaceGrid g;
    g.n = flux.manifold().dimension();
    DM dm = density.dm();
    PetscInt N[3] = {1, 1, 1}, w = 0;
    DECLIB_PETSC(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
    DECLIB_PETSC(DMStagGetStencilWidth(dm, &w));
    g.width = static_cast<int>(w);
    for (int a = 0; a < g.n; ++a) {
        g.N[static_cast<std::size_t>(a)] = static_cast<int>(N[a]);
        g.periodic[static_cast<std::size_t>(a)] = bt[a] == DM_BOUNDARY_PERIODIC;
    }
    // The two cells beside each face: the terms of d from fluxes to densities, read backwards.
    const auto axes_of = [&](int index) {
        for (unsigned m = 0; m < (1u << g.n); ++m)
            if (stag::detail::stratum_index(m, g.n) == index) return m;
        return 0u;
    };
    std::vector<int> seen;
    for (const auto& row : detail::exterior_derivative_stencil(g.n, flux.cells().complex, g.n - 1, 1).rows) {
        g.cells = row.dst_axes;
        for (const auto& t : row.terms) {
            const Offset off{-t.off[0], -t.off[1], -t.off[2]};
            const unsigned s = axes_of(t.src);
            auto it = std::find_if(g.faces.begin(), g.faces.end(), [&](const Faces& f) { return f.stratum == s; });
            if (it == g.faces.end()) {
                g.faces.push_back(Faces{s, 0, off});
                continue;
            }
            for (std::size_t a = 0; a < 3; ++a)
                if (off[a] != it->low[a]) {
                    it->b = static_cast<int>(a);
                    it->low[a] = std::min(it->low[a], off[a]);
                }
        }
    }
    return g;
}

Offset plus(Offset o, int a, int step)
{
    o[static_cast<std::size_t>(a)] += step;
    return o;
}

// `from_exterior` >= 0 (a form has exterior values) ? a : b.
Num either(const Num& flag, const Num& a, const Num& b)
{
    if (flag.is(1)) return a;
    if (flag.is(0)) return b;
    return select(flag - Num(0.5), a, b);
}

// The averages over the faces of order 4, and X from them.
//
// The weights depend on the place of a face along its normal, and on its
// place along the other axes, through what lies within the domain and,
// where the density has exterior values, the ghost layers beyond it; they
// are tables along the axes.
//
// On a grid with a non-periodic axis and a density without exterior values
// not in one step, so that none reads beyond three ghost layers. The windows
// next to the boundary are one-sided, and on a mapped geometry they read
// averages over reference cells that take differences of their own: these
// are computed first (reference_density()). The window of the last face
// along a non-periodic axis reaches a cell further from it than any other
// does from its face: its average is computed first too, at the face before
// (last_window()).
class FourthOrder {
public:
    // The fields of the flux F, the density rho, the density 1, reference_density() and last_window(), -1 where
    // there is none. `cut`: the reads are cut off at the rank's ghosted box (for exterior values, computed in all
    // of it).
    struct Fields {
        int F = -1, rho = -1, one = -1, averages = -1, last = -1;
    };
    FourthOrder(ir::Program& p, const FaceGrid& g, const FormSpace& density, const Fields& f, bool cut)
        : p_(p), g_(g), F_(f.F), rho_(f.rho), one_(f.one), averages_(f.averages), last_(f.last),
          ext_F_(!g.open() || f.F < 0 ? Num(0) : cut ? Num(1) : Num::of(p.exterior_flag(f.F))),
          ext_rho_(!g.open() ? Num(0) : cut ? Num(1) : Num::of(p.exterior_flag(f.rho))), cut_(cut),
          mapped_(is_mapped(density))
    {
        const Geometry& G = density.manifold().geometry();
        const auto axes = mapped_ ? stag::reference_axis_grids(G) : stag::axis_grids(G);
        for (std::size_t a = 0; a < 3; ++a) ax_[a] = (*axes)[a];
    }

    // X at the face p + o, zero where no density is defined.
    Num velocity(const Faces& f)
    {
        const Offset o{0, 0, 0};
        const Num rb = face_density(f, o);
        const Num safe = cut_ ? select(-abs(rb), Num(1), rb) : rb;
        Num C(0);
        for (int c = 0; c < g_.n; ++c) {
            if (c == f.b) continue;
            Num sum(0);
            const auto part = [&](bool beyond) {
                // Delta_c rho_bar / div and Delta_c F / rho_bar.
                Num dr(0), dq(0);
                for (int s = -2; s <= 2; ++s) {
                    const Num delta = difference(c, s, beyond, false), eps = difference(c, s, beyond, true);
                    if (delta.is(0) && eps.is(0)) continue;
                    const Offset q = plus(o, c, s);
                    const Num r = s == 0 ? safe : face_density(f, q);
                    const Num rs = s == 0 || !wall(c) ? r : select(-abs(r), Num(1), r);
                    dr = dr + delta * r;
                    dq = dq + eps * (flux(f, q) / rs);
                }
                return dr * dq;
            };
            if (!wall(c)) sum = part(false);
            else sum = either(ext_F_, either(ext_rho_, part(true), part(false)), part(false));
            C = C + sum;
        }
        const Num X = (flux(f, o) - C) / safe;
        return cut_ ? select(-abs(rb), Num(0), X) : X;
    }

    // The average over the reference cell p on a mapped geometry, without exterior values.
    Num reference_density() { return corrected({0, 0, 0}, false); }

    // At the last face but one along the normal: the average over the last one from the four cells before it,
    // where face_weight() leaves it out.
    Num last_window(const Faces& f)
    {
        const auto b = static_cast<std::size_t>(f.b);
        Num v(0);
        for (int k = -3; k <= 0; ++k) {
            const Num w = along(f.b, "averages over the last face", [&](int q) {
                return q == g_.N[b] - 1 && one_sided(f, q + 1) ? window_weight(f, q + 1, k, false) : 0;
            });
            if (w.is(0)) continue;
            Offset cell = f.low;
            cell[b] += k + 1;
            v = v + w * density(cell, false);
        }
        return v;
    }

private:
    bool wall(int a) const { return !g_.periodic[static_cast<std::size_t>(a)]; }
    // The indices along a wall axis whose cells can hold values: those of the domain, with `beyond` the ghost
    // layers too.
    bool usable(int a, int q, bool beyond) const
    {
        const int N = g_.N[static_cast<std::size_t>(a)], w = beyond ? g_.width : 0;
        return !wall(a) || (q >= -w && q < N + w);
    }

    // value(q) for the index q of the point along axis a: a constant on a periodic axis (whose cells are
    // uniform) and where they are all equal.
    Num along(int a, const char* what, const std::function<Real(int)>& value)
    {
        if (!wall(a)) return Num(Scalar(value(0)));
        const int N = g_.N[static_cast<std::size_t>(a)], w = g_.width;
        std::vector<Scalar> v;
        // The points that a statement writes: in the domain, or (cut_) the ghost layers too.
        for (int q = -w; q <= N + w; ++q) v.push_back(Scalar(value(cut_ ? q : std::clamp(q, 0, N))));
        if (std::all_of(v.begin(), v.end(), [&](Scalar x) { return x == v.front(); })) return Num(v.front());
        return Num::of(p_.table(p_.add_table(a, 1, false, std::move(v), std::string(what) + " along " + "xyz"[a]), 0, w));
    }

    // A value read at the point `o` of `stratum` of the field f: inside the domain, or the exterior value.
    Num inside(const Num& v, int f, unsigned stratum, const Offset& o)
    {
        if (v.constant()) return v;
        if (!g_.open()) return v;
        return Num::of(p_.guard(v.r, f, stratum, o, (cut_ ? ir::guard_ghosted : 0u) | 7u));
    }
    // Data: the derivatives hold it fixed.
    Num outside(const Num& v, int f, unsigned stratum, const Offset& o)
    {
        if (v.constant()) return v;
        ir::Ref r = p_.guard(p_.stop_gradient(v.r), f, stratum, o, ir::guard_outside);
        if (cut_) r = p_.guard(r, f, stratum, o, ir::guard_ghosted);
        return Num::of(r);
    }

    // The flux through the face p + o.
    Num flux(const Faces& f, const Offset& o)
    {
        const Num in = Num::of(p_.read(F_, f.stratum, 0, o));
        if (!g_.open() || (!cut_ && o == Offset{0, 0, 0})) return in;
        return inside(in, F_, f.stratum, o) +
               ext_F_ * outside(Num::of(p_.read_exterior(F_, f.stratum, 0, o)), F_, f.stratum, o);
    }

    // R / M of the cell p + o: the average of rho over the physical cell.
    Num ratio(const Offset& o, bool beyond)
    {
        const Num in = inside(Num::of(p_.read(rho_, g_.cells, 0, o)) / Num::of(p_.read(one_, g_.cells, 0, o)), rho_,
                              g_.cells, o);
        if (!beyond) return in;
        return in + outside(Num::of(p_.read_exterior(rho_, g_.cells, 0, o)) /
                                Num::of(p_.read_exterior(one_, g_.cells, 0, o)),
                            rho_, g_.cells, o);
    }
    // The average <J> of the Jacobian determinant over the reference cell p + o.
    Num jacobian(const Offset& o, bool beyond)
    {
        Num ref(1);
        for (int a = 0; a < g_.n; ++a) {
            const auto& G = ax_[static_cast<std::size_t>(a)];
            const int s = o[static_cast<std::size_t>(a)];
            ref = ref * along(a, "one over the reference widths",
                              [&](int q) { return 1 / (G.vertex(q + s + 1) - G.vertex(q + s)); });
        }
        Num M = inside(Num::of(p_.read(one_, g_.cells, 0, o)), one_, g_.cells, o);
        if (beyond) M = M + outside(Num::of(p_.read_exterior(one_, g_.cells, 0, o)), one_, g_.cells, o);
        return M * ref;
    }

    // The derivative along c at the centre of the cell q (its place along c)
    // from the averages of three cells, centred, else one-sided: the weight
    // of the cell q + s, times width^2 / 12 with `scaled`.
    Real centre_weight(int c, int q, int s, bool beyond, bool scaled) const
    {
        const auto& G = ax_[static_cast<std::size_t>(c)];
        if (!usable(c, q, beyond)) return 0;
        for (int start : {-1, 0, -2}) {
            if (!usable(c, q + start, beyond) || !usable(c, q + start + 2, beyond)) continue;
            Real lo[3], hi[3], w[3];
            for (int t = 0; t < 3; ++t) {
                lo[t] = G.vertex(q + start + t);
                hi[t] = G.vertex(q + start + t + 1);
            }
            const Real width = G.vertex(q + 1) - G.vertex(q), xm = G.vertex(q) + Real(0.5) * width;
            if (!stag::detail::moment_weights(3, lo, hi, xm, xm, 1, w)) return 0;
            const int t = s - start;
            return t < 0 || t > 2 ? 0 : w[t] * (scaled ? width * width / 12 : 1);
        }
        return 0;
    }

    // The density of the cell p + o that the windows read: R / M on a rectilinear geometry, the average over the
    // reference cell on a mapped one.
    Num density(const Offset& o, bool beyond)
    {
        if (!mapped_) return ratio(o, beyond);
        if (beyond || averages_ < 0) return corrected(o, beyond);
        return inside(Num::of(p_.read(averages_, g_.cells, 0, o)), averages_, g_.cells, o);
    }

    // On a mapped geometry the windows interpolate along the reference grid, so they
    // need the averages of the physical density rho over reference cells:
    // R / M is <rho J> / <J> of reference averages, and
    // <rho J> = <rho> <J> + sum_c w_c^2 / 12 d_c rho d_c J + O(h^4) along
    // each axis c of width w_c, so
    //   <rho> = R / M - sum_c w_c^2 / 12 d_c rho d_c <J> / <J>.
    Num corrected(const Offset& o, bool beyond)
    {
        Num v = ratio(o, beyond);
        for (int c = 0; c < g_.n; ++c) {
            Num dJ(0), dr(0);
            const int at = o[static_cast<std::size_t>(c)];
            for (int s = -2; s <= 2; ++s) {
                const auto weight = [&](bool scaled) {
                    return along(c, "derivatives at the cells' centres",
                                 [&](int q) { return centre_weight(c, q + at, s, beyond, scaled); });
                };
                const Num w = weight(false);
                if (w.is(0)) continue;
                dJ = dJ + weight(true) * jacobian(plus(o, c, s), beyond);
                dr = dr + w * ratio(plus(o, c, s), beyond);
            }
            Num J = jacobian(o, beyond);
            if (wall(c) || cut_) J = select(-abs(J), Num(1), J);
            v = v - dJ / J * dr;
        }
        return v;
    }

    // The weight of the cell k along b (0 the low neighbour) in the average
    // over the face q: four cells along b, centred if they are usable, else
    // shifted towards the side that has them, else the two cells beside the
    // face, else the one that is usable.
    Real window_weight(const Faces& f, int q, int k, bool beyond) const
    {
        static constexpr int order[5] = {2, 1, 3, 0, 4};
        // The average over a face from the averages over four cells of equal width, the face m cells from the
        // low end of the four.
        static constexpr Real weights[5][4] = {
            {25, -23, 13, -3}, {3, 13, -5, 1}, {-1, 7, 7, -1}, {1, -5, 13, 3}, {-3, 13, -23, 25}};
        const int b = f.b, low = q + f.low[static_cast<std::size_t>(b)];
        const auto& G = ax_[static_cast<std::size_t>(b)];
        // The weights at the cells' positions: next to the boundary uniform dual cells leave others than uniform.
        const auto positional = [&](int start, int cnt, Real fallback) {
            if (!G.irregular()) return fallback;
            Real lo[4], hi[4], w[4];
            for (int m = 0; m < cnt; ++m) {
                lo[m] = G.vertex(low + start + m);
                hi[m] = G.vertex(low + start + m + 1);
            }
            const Real x = G.vertex(low + 1);
            return stag::detail::moment_weights(cnt, lo, hi, x, x, 0, w) ? w[k - start] : fallback;
        };
        for (int m : order) {
            const int start = 1 - m;
            if (!usable(b, low + start, beyond) || !usable(b, low + start + 3, beyond)) continue;
            return k < start || k > start + 3 ? 0 : positional(start, 4, weights[m][k - start] / 12);
        }
        const bool lo = usable(b, low, beyond), hi = usable(b, low + 1, beyond);
        if (k != 0 && k != 1) return 0;
        if (lo && hi) return positional(0, 2, 0.5);
        return (k == 0 ? lo : hi) ? 1 : 0;
    }

    // Whether the window of the face q, without exterior values, is the one of last_window().
    bool one_sided(const Faces& f, int q) const
    {
        const auto b = static_cast<std::size_t>(f.b);
        return wall(f.b) && q == g_.N[b] && window_weight(f, q, -3, false) != 0;
    }
    Real face_weight(const Faces& f, int q, int k, bool beyond) const
    {
        return !beyond && one_sided(f, q) ? 0 : window_weight(f, q, k, beyond);
    }

    Num face_density(const Faces& f, const Offset& o)
    {
        const auto window = [&](bool beyond) {
            Num v(0);
            const int at = o[static_cast<std::size_t>(f.b)];
            for (int k = -3; k <= 4; ++k) {
                const Num w = along(f.b, "face averages", [&](int q) { return face_weight(f, q + at, k, beyond); });
                if (w.is(0)) continue;
                Offset cell = o;
                for (std::size_t a = 0; a < 3; ++a) cell[a] += f.low[a];
                v = v + w * density(plus(cell, f.b, k), beyond);
            }
            if (beyond || last_ < 0) return v;
            const Num w = along(f.b, "the last face", [&](int q) { return one_sided(f, q + at) ? 1 : 0; });
            const Offset before = plus(o, f.b, -1);
            if (!w.is(0)) v = v + w * inside(Num::of(p_.read(last_, f.stratum, 0, before)), last_, f.stratum, before);
            return v;
        };
        return g_.open() ? either(ext_rho_, window(true), window(false)) : window(false);
    }

    // The difference of the neighbouring faces along the tangent axis c: the
    // weight of the face p + s, of rho_bar over its divisor or of
    // F / rho_bar (`eps`). C = sum_c w_c^2 / 12 rho' (q / w_c)' w_c over the
    // face of width w_c (q = F / rho_bar holds the face's measure): with
    // uniform cells Delta = 2 w_c f', so Delta rho Delta q / 48. With
    // uniform dual cells, delta = w_c times the weights of the derivative at
    // the face's centre from the faces' averages, and eps = delta scaled by
    // the ratio of the face's width to theirs.
    Num difference(int c, int s, bool beyond, bool eps)
    {
        const auto& G = ax_[static_cast<std::size_t>(c)];
        return along(c, eps ? "differences of the fluxes" : "differences of the face densities", [&](int q) -> Real {
            const auto have = [&](int t) { return usable(c, q + t, beyond); };
            int cnt = 0, steps[3] = {0, 0, 0};
            Real delta[3] = {0, 0, 0};
            if (!have(0)) return 0;
            if (have(-1) && have(1)) {
                cnt = 2;
                steps[0] = 1, steps[1] = -1;
                delta[0] = 1, delta[1] = -1;
            } else if (have(1) && have(2)) {
                cnt = 3;
                steps[1] = 1, steps[2] = 2;
                delta[0] = -3, delta[1] = 4, delta[2] = -1;
            } else if (have(-1) && have(-2)) {
                cnt = 3;
                steps[1] = -1, steps[2] = -2;
                delta[0] = 3, delta[1] = -4, delta[2] = 1;
            } else {
                return 0;
            }
            for (int t = 0; t < cnt; ++t) {
                if (steps[t] != s) continue;
                if (!G.irregular()) return eps ? delta[t] : delta[t] / 48;
                Real lo[3], hi[3], w[3];
                for (int m = 0; m < cnt; ++m) {
                    lo[m] = G.vertex(q + steps[m]);
                    hi[m] = G.vertex(q + steps[m] + 1);
                }
                const Real x0 = G.vertex(q), x1 = G.vertex(q + 1), xm = Real(0.5) * (x0 + x1);
                stag::detail::moment_weights(cnt, lo, hi, xm, xm, 1, w);
                const Real d = w[t] * (x1 - x0);
                return eps ? d * (x1 - x0) / (hi[t] - lo[t]) : d / 12;
            }
            return 0;
        });
    }

    ir::Program& p_;
    const FaceGrid& g_;
    int F_, rho_, one_, averages_, last_;
    Num ext_F_, ext_rho_;
    bool cut_, mapped_;
    std::array<stag::AxisGrid, 3> ax_;
};

// X = F den / num: den the centered i_E of the density 1, read with its
// exterior values where rho has them. A boundary face reads exterior values
// in both or in neither; without them both see zero outside, and the ratio
// is the inner density.
class CenteredFaceVelocity final : public detail::StatementNode {
public:
    CenteredFaceVelocity(const SpacePtr& flux, const SpacePtr& faces, const SpacePtr& density,
                         std::shared_ptr<const Form> plain, std::shared_ptr<const Form> with_exterior)
        : StatementNode({{flux, true}, {faces}, {density, false, true, false, with_exterior != nullptr, true}}, flux,
                        "F / rho_bar"),
          plain_(std::move(plain)), with_exterior_(std::move(with_exterior))
    {
    }
    bool lower(ir::NodeBuilder& b) const override
    {
        ir::Program& p = b.program();
        const ir::NumScope scope(p);
        const int one = p.add_held_form(plain_, "i_E 1 (centered)");
        const int ext = with_exterior_ ? p.add_held_form(with_exterior_, "i_E 1 with exterior values") : -1;
        for (unsigned T = 0; T < 8; ++T) {
            if (!((b.field(b.output()).strata >> T) & 1u)) continue;
            Num den = Num::of(p.read(one, T, 0));
            if (ext >= 0) den = either(Num::of(p.exterior_flag(b.input(2))), Num::of(p.read(ext, T, 0)), den);
            // Zero where the density is.
            const Num num = Num::of(p.read(b.input(1), T, 0)), none = -abs(num);
            const Num X = select(none, Num(0),
                                 Num::of(p.read(b.input(0), T, 0)) * den / select(none, Num(1), num));
            b.assign(T, 0, X.r);
        }
        return true;
    }

private:
    std::shared_ptr<const Form> plain_, with_exterior_;
};

// X = F / rho_bar with the face density of order 2: the owned values.
class FaceVelocity2 final : public detail::StatementNode {
public:
    FaceVelocity2(const SpacePtr& flux, const SpacePtr& density, const std::shared_ptr<const Form>& one)
        : StatementNode({{flux, true}, {density}}, flux, "F / rho_bar")
    {
        const auto ip = InteriorProduct::create(flux, density, ExtrusionScheme::centered());
        const Form E = flux->from_vector_field(
            [](std::span<const Real>, std::span<Scalar> o) { std::fill(o.begin(), o.end(), Scalar(1)); },
            FieldKind::NMinusOneForm);
        const auto over_one = [&](bool exterior) {
            Form x = one->copy();
            if (!exterior) x.clear_exterior_values();
            auto r = std::make_shared<Form>(ip->range()->zeros());
            ip->apply(E, x, *r);
            return r;
        };
        const Expr F = Expr::argument(flux, "F"), rho = Expr::argument(density, "rho");
        const auto X = std::make_shared<const CenteredFaceVelocity>(
            flux, ip->range(), density, over_one(false), one->has_exterior_values() ? over_one(true) : nullptr);
        graph_ = ComposedOperator::create((*X)({F, (*ip)(Expr::constant(E.copy(), "E"), rho), rho}), {F, rho}, name());
    }
    bool lower(ir::NodeBuilder& b) const override
    {
        ir::Program& p = b.program();
        std::string why;
        ir::NodeBuilder sub(p, {b.input(0), b.input(1)}, b.output());
        if (!ir::lower_subgraph(sub, *graph_, &why)) return b.refuse(why);
        // The derivatives hold the exterior values of rho fixed.
        for (const ir::Statement& t : sub.statements())
            b.assign(t.stratum, t.component, ir::substituted(p, t.value, [&](const ir::Access& a) {
                return a.exterior ? p.stop_gradient(p.read_like(a, a.field)) : ir::Ref(-1);
            }));
        return true;
    }

protected:
    bool twice_differentiable() const noexcept override { return true; }

private:
    ComposedPtr graph_;
};

// What the steps of the face density of order 4 share.
struct FourthOrderSetup {
    FaceGrid grid;
    SpacePtr flux, density;
    std::shared_ptr<const Form> one; // the density 1, with exterior values on a grid with a non-periodic axis
    bool mapped = false;
};
using SetupPtr = std::shared_ptr<const FourthOrderSetup>;

// FourthOrder::reference_density() of rho.
class ReferenceDensity final : public detail::StatementNode {
public:
    explicit ReferenceDensity(SetupPtr s)
        : StatementNode({{s->density, true}}, s->density, "reference averages"), s_(std::move(s))
    {
    }
    bool lower(ir::NodeBuilder& b) const override
    {
        ir::Program& p = b.program();
        const ir::NumScope scope(p);
        FourthOrder d(p, s_->grid, *s_->density, {-1, b.input(0), p.add_held_form(s_->one, "the density 1"), -1, -1},
                      false);
        b.assign(s_->grid.cells, 0, ir::clamped_at_walls(p, d.reference_density().r, s_->grid.cells));
        return true;
    }

private:
    SetupPtr s_;
};

// FourthOrder::last_window() of rho, or of its reference_density() on a mapped geometry.
class LastWindow final : public detail::StatementNode {
public:
    explicit LastWindow(SetupPtr s)
        : StatementNode({{s->density, true}}, s->flux, "last face's density"), s_(std::move(s))
    {
    }
    bool lower(ir::NodeBuilder& b) const override
    {
        ir::Program& p = b.program();
        const ir::NumScope scope(p);
        const int d = b.input(0), one = p.add_held_form(s_->one, "the density 1");
        FourthOrder w(p, s_->grid, *s_->density, {-1, d, one, s_->mapped ? d : -1, -1}, false);
        for (const Faces& f : s_->grid.faces)
            b.assign(f.stratum, 0, ir::clamped_at_walls(p, w.last_window(f).r, f.stratum));
        return true;
    }

private:
    SetupPtr s_;
};

// X = F / rho_bar of the flux, the density and, on a grid with a
// non-periodic axis, last_window() and (mapped) reference_density(): the
// owned values.
class FaceVelocity4 final : public detail::StatementNode {
public:
    explicit FaceVelocity4(SetupPtr s) : StatementNode(inputs(*s), s->flux, "F / rho_bar"), s_(std::move(s)) {}
    bool lower(ir::NodeBuilder& b) const override
    {
        ir::Program& p = b.program();
        const ir::NumScope scope(p);
        FourthOrder X(p, s_->grid, *s_->density, fields(b), false);
        for (const Faces& f : s_->grid.faces)
            b.assign(f.stratum, 0, ir::clamped_at_walls(p, X.velocity(f).r, f.stratum));
        return true;
    }
    // Zero without exterior values of the density.
    void lower_exterior(ir::NodeBuilder& b) const
    {
        ir::Program& p = b.program();
        const ir::NumScope scope(p);
        const Num ext_rho = Num::of(p.exterior_flag(b.input(1)));
        FourthOrder X(p, s_->grid, *s_->density, fields(b), true);
        for (const Faces& f : s_->grid.faces)
            b.assign_exterior(f.stratum, 0,
                              p.guard((ext_rho * X.velocity(f)).r, b.input(0), f.stratum, {0, 0, 0}, ir::guard_outside));
    }

protected:
    bool twice_differentiable() const noexcept override { return true; }

private:
    static std::vector<Input> inputs(const FourthOrderSetup& s)
    {
        std::vector<Input> in{{s.flux, true}, {s.density}};
        if (s.grid.open()) in.push_back({s.flux});
        if (s.grid.open() && s.mapped) in.push_back({s.density});
        return in;
    }
    FourthOrder::Fields fields(ir::NodeBuilder& b) const
    {
        const bool open = s_->grid.open();
        return {b.input(0), b.input(1), b.program().add_held_form(s_->one, "the density 1"),
                open && s_->mapped ? b.input(3) : -1, open ? b.input(2) : -1};
    }
    SetupPtr s_;
};

// Exterior values of X from those of F, divided by face densities beyond
// the boundary. Each cell beside a face counts by its part outside the
// domain where it has one (the outer part of a cut cell, or a cell
// beyond the boundary) and by its inner part otherwise, with density
// rho_c = R_c / M_c (R from rho, M from the density 1). rho_bar is their
// linear interpolation to the face, (M_R rho_L + M_L rho_R) / (M_L + M_R),
// which weights the nearer centre more when a part is a half cell; a
// face with one such cell takes its density, and one with none gets
// X = 0. Without exterior values of rho only the inner parts count.
Num exterior_velocity(ir::Program& p, const FaceGrid& g, const Faces& f, int F, int rho, int one)
{
    const Num zero(0), unit(1), ext_rho = Num::of(p.exterior_flag(rho));
    const auto nonzero = [&](const Num& x) { return select(-abs(x), zero, unit); };
    Num M[2], D[2], has[2];
    for (int s = 0; s < 2; ++s) {
        const Offset o = plus(f.low, f.b, s);
        const auto cell = [&](ir::Ref r) { return Num::of(p.guard(r, rho, g.cells, o, ir::guard_ghosted)); };
        const Num me = ext_rho * cell(p.read_exterior(one, g.cells, 0, o)), outer = nonzero(me);
        const Num m = either(outer, me, cell(p.read(one, g.cells, 0, o)));
        const Num r = either(outer, cell(p.read_exterior(rho, g.cells, 0, o)), cell(p.read(rho, g.cells, 0, o)));
        has[s] = nonzero(m);
        M[s] = abs(m);
        D[s] = r / either(has[s], m, unit);
    }
    const Num both = (M[1] * D[0] + M[0] * D[1]) / either(has[0], M[0] + M[1], unit);
    const Num rb = either(has[0], either(has[1], both, D[0]), either(has[1], D[1], zero));
    const Num ok = nonzero(rb);
    return either(ok, Num::of(p.read_exterior(F, f.stratum, 0)) / either(ok, rb, unit), zero);
}

// A node with exterior values made by statements of their own from the data
// of its inputs. The data are constants of the derivatives, which are those
// of the owned values.
class WithExterior final : public NaryOperator {
public:
    using Lower = std::function<void(ir::NodeBuilder&)>;
    WithExterior(std::shared_ptr<const detail::StatementNode> owned, Lower exterior)
        : owned_(std::move(owned)), exterior_(std::move(exterior))
    {
    }
    int num_inputs() const noexcept override { return owned_->num_inputs(); }
    const SpacePtr& input(int s) const override { return owned_->input(s); }
    const SpacePtr& range() const noexcept override { return owned_->range(); }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        own_.run([this] { return detail::own_node(*this); }, detail::OwnStatements::Part::Value, 0,
                 Linearization::Exact, x, y);
    }
    bool is_linear_in(int s) const noexcept override { return owned_->is_linear_in(s); }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override { return owned_->derivative(s, x); }
    bool has_second_derivative(int s, int t) const noexcept override { return owned_->has_second_derivative(s, t); }
    void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        owned_->apply_second_derivative(s, t, x, v, u, y);
    }
    void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& w, Form& z) const override
    {
        owned_->apply_second_derivative_transpose(s, t, x, v, w, z);
    }
    bool reads_data(int) const noexcept override { return true; }
    bool writes_data() const noexcept override { return true; }
    std::string name() const override { return owned_->name(); }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (!owned_->lower(b)) return false;
        exterior_(b);
        return true;
    }

private:
    std::shared_ptr<const detail::StatementNode> owned_;
    Lower exterior_;
    mutable detail::OwnStatements own_;
};

} // namespace

DensityWeightedVelocity::DensityWeightedVelocity(SpacePtr flux_space, SpacePtr density_space, int order)
    : flux_(std::move(flux_space)), density_(std::move(density_space)), order_(order)
{
    auto s = std::make_shared<FourthOrderSetup>();
    s->grid = face_grid(*flux_, *density_);
    s->flux = flux_;
    s->density = density_;
    s->mapped = is_mapped(*density_);
    const bool open = s->grid.open();
    const auto unit = [](std::span<const Real>, std::span<Scalar> o) { o[0] = 1; };
    Form one = density_->from_function(unit);
    if (open) one.set_exterior_values(unit);
    s->one = std::make_shared<const Form>(std::move(one));
    if (order_ == 2) {
        const auto X = std::make_shared<const FaceVelocity2>(flux_, density_, s->one);
        node_ = X;
        if (open)
            node_ = std::make_shared<const WithExterior>(X, [s](ir::NodeBuilder& b) {
                ir::Program& p = b.program();
                const ir::NumScope scope(p);
                const int one = p.add_held_form(s->one, "the density 1");
                b.keep_exterior_with(b.input(0));
                for (const Faces& f : s->grid.faces)
                    b.assign_exterior(f.stratum, 0, exterior_velocity(p, s->grid, f, b.input(0), b.input(1), one).r);
            });
    } else {
        const auto X = std::make_shared<const FaceVelocity4>(s);
        node_ = X;
        if (open) {
            if (s->mapped) averages_ = std::make_shared<const ReferenceDensity>(s);
            last_ = std::make_shared<const LastWindow>(s);
            node_ = std::make_shared<const WithExterior>(X, [X](ir::NodeBuilder& b) {
                b.keep_exterior_with(b.input(0));
                X->lower_exterior(b);
            });
        }
    }
    const Expr F = Expr::argument(flux_, "F"), rho = Expr::argument(density_, "rho");
    graph_ = ComposedOperator::create((*this)(F, rho), {F, rho}, "F / rho_bar");
}

std::shared_ptr<const DensityWeightedVelocity> DensityWeightedVelocity::create(SpacePtr flux_space,
                                                                               SpacePtr density_space, int order)
{
    if (!flux_space || !density_space) throw Error("DensityWeightedVelocity: null space");
    const int n = flux_space->manifold().dimension();
    const FormType& ft = flux_space->type();
    const FormType& rt = density_space->type();
    if (ft.degree != n - 1 || ft.orientation != Orientation::Twisted || ft.bundle.kind() != BundleKind::Scalar)
        throw TypeError("DensityWeightedVelocity: the flux must be a twisted scalar (n-1)-form, not " +
                        to_string(ft));
    if (rt.degree != n || rt.orientation != Orientation::Twisted || rt.bundle.kind() != BundleKind::Scalar)
        throw TypeError("DensityWeightedVelocity: the density must be a twisted scalar n-form, not " +
                        to_string(rt));
    if (&flux_space->manifold() != &density_space->manifold())
        throw TypeError("DensityWeightedVelocity: the flux and the density live on different manifolds");
    if (order != 2 && order != 4)
        throw TypeError("DensityWeightedVelocity: the order of the face density must be 2 or 4, not " +
                        std::to_string(order));
    if (order == 4) {
        const bool mapped = is_mapped(*density_space);
        if (mapped && !stag::reference_axis_grids(density_space->manifold().geometry()).has_value())
            throw TypeError("DensityWeightedVelocity: the fourth-order face density needs a rectilinear or a "
                            "structured mapped geometry");
        const FaceGrid g = face_grid(*flux_space, *density_space);
        const int need = mapped ? 3 : 2;
        if (g.width < need)
            throw TypeError("DensityWeightedVelocity: the fourth-order face density needs a topology stencil "
                            "width of at least " +
                            std::to_string(need) + (mapped ? " on a mapped geometry" : "") + ", not " +
                            std::to_string(g.width));
        if (g.open() && density_space->cells().complex != Complex::Primal)
            throw TypeError("DensityWeightedVelocity: on a grid with a non-periodic axis the fourth-order face "
                            "density needs a density hosted on the primal complex (whole cells)");
    }
    return std::shared_ptr<const DensityWeightedVelocity>(
        new DensityWeightedVelocity(std::move(flux_space), std::move(density_space), order));
}

int DensityWeightedVelocity::order() const noexcept { return order_; }

const SpacePtr& DensityWeightedVelocity::flux_space() const noexcept { return flux_; }

const SpacePtr& DensityWeightedVelocity::density_space() const noexcept { return density_; }

void DensityWeightedVelocity::apply(const Form& F, const Form& rho, Form& X) const
{
    if (!F.space().same_type_as(*flux_) || !X.space().same_type_as(*flux_) || !rho.space().same_type_as(*density_))
        throw TypeError("DensityWeightedVelocity: the forms do not match the spaces");
    graph_->apply({&F, &rho}, X);
}

OpPtr DensityWeightedVelocity::jacobian(const Form& F, const Form& rho) const
{
    if (!F.space().same_type_as(*flux_) || !rho.space().same_type_as(*density_))
        throw TypeError("DensityWeightedVelocity: the forms do not match the spaces");
    return detail::graph_argument(graph_, 1, {&F, &rho}, true, "d(F / rho_bar) / drho");
}

Form DensityWeightedVelocity::operator()(const Form& F, const Form& rho) const
{
    Form X = flux_->zeros();
    apply(F, rho, X);
    return X;
}

Expr DensityWeightedVelocity::operator()(const Expr& F, const Expr& rho) const
{
    if (!F || !rho) throw Error("DensityWeightedVelocity: null expression");
    if (!F.space()->same_type_as(*flux_))
        throw TypeError("DensityWeightedVelocity: the flux is a " + to_string(F.space()->type()) + ", expected a " +
                        to_string(flux_->type()));
    if (!rho.space()->same_type_as(*density_))
        throw TypeError("DensityWeightedVelocity: the density is a " + to_string(rho.space()->type()) +
                        ", expected a " + to_string(density_->type()));
    if (!last_) return (*node_)({F, rho});
    if (!averages_) return (*node_)({F, rho, (*last_)({rho})});
    const Expr r = (*averages_)({rho});
    return (*node_)({F, rho, (*last_)({r}), r});
}

} // namespace declib
