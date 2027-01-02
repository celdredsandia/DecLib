// The fluxes of densities through the walls that cut their dual cells, as stencil statements.
#include "declib/operators/wall_flux.hpp"

#include <algorithm>
#include <optional>
#include <string>

#include <petscdmstag.h>

#include "declib/geometry/geometry.hpp"
#include "declib/operators/closed_walls.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "operators/limiter_cells.hpp"
#include "stag/moments.hpp"

namespace declib {

namespace {

namespace sm = stencil_math;
using detail::Cells;
using stag::AxisGrid;
using Table = std::vector<Scalar>;

// Weights of the point value at the wall xw from the averages over [lo, hi] (point values where they are equal).
template <std::size_t K>
std::array<Scalar, K> at_wall(const std::array<Real, K>& lo, const std::array<Real, K>& hi, Real xw)
{
    std::array<Real, K> w{};
    if (!stag::detail::moment_weights(static_cast<int>(K), lo.data(), hi.data(), xw, xw, 0, w.data()))
        throw Error("WallFlux: no extrapolation to the wall from the cells beside it");
    std::array<Scalar, K> s{};
    std::copy(w.begin(), w.end(), s.begin());
    return s;
}

// What the statements read off a bounded axis: the weights of the values beside each of its two walls (side 0 low, 1
// high), and by the vertex planes 0 to N where the walls are.
struct WallAxis {
    AxisGrid grid;
    std::array<std::array<Scalar, 2>, 2> velocity; // of the velocity at the two nearest faces
    std::array<std::array<Scalar, 3>, 2> outflow;  // of the flux at the nearest faces
    std::array<std::array<Scalar, 3>, 2> half;     // of the exterior values: the outer part of the cut cell, two cells
    std::array<std::array<Scalar, 3>, 2> whole;    // of the exterior values of the three cells beyond the cut cell
    std::array<Table, 2> here;                     // 1 at the wall
    Table part;                                    // 1/2 at both walls, else 1
    // Along a wall across another axis: the density in the part of a cell inside this axis, from the exterior values
    // of that cell and the next one inward.
    Table own, up, down;

    WallAxis(const AxisGrid& G, int points, int width_of_ghosts) : grid(G)
    {
        const int N = G.N;
        const auto entries = static_cast<std::size_t>(N) + 1;
        const auto cell = [&](int j, Real& lo, Real& hi) { stag::detail::cell_extent(G, j, true, true, true, lo, hi); };
        const auto width = [&](int j) {
            Real lo = 0, hi = 0;
            cell(j, lo, hi);
            return hi - lo;
        };
        part.assign(entries, 1);
        up.assign(entries, 0);
        down.assign(entries, 0);
        for (int j = 0; j <= N; ++j) own.push_back(1 / width(j));
        for (int side : {0, 1}) {
            const auto s = static_cast<std::size_t>(side);
            const int in = side == 0 ? 1 : -1, cut = side == 0 ? 0 : N, face = side == 0 ? 0 : N - 1;
            const Real xw = side == 0 ? G.origin : G.origin + G.length;
            here[s].assign(entries, 0);
            here[s][static_cast<std::size_t>(cut)] = 1;
            part[static_cast<std::size_t>(cut)] = 0.5;
            const std::array<Real, 2> near{G.centre(face), G.centre(face + in)};
            velocity[s] = at_wall(near, near, xw);
            if (points == 2) {
                outflow[s] = {velocity[s][0], velocity[s][1], 0};
            } else {
                const std::array<Real, 3> x{near[0], near[1], G.centre(face + 2 * in)};
                outflow[s] = at_wall(x, x, xw);
            }
            std::array<Real, 3> lo{}, hi{};
            for (int q = 0; q < 3; ++q) cell(cut - in * (q + 1), lo[static_cast<std::size_t>(q)], hi[static_cast<std::size_t>(q)]);
            // The ghost layers of a rank hold one cell less beyond the high wall, whose vertex plane is one of theirs.
            if (side == 1 && width_of_ghosts < 4) {
                const auto two = at_wall(std::array<Real, 2>{lo[0], lo[1]}, std::array<Real, 2>{hi[0], hi[1]}, xw);
                whole[s] = {two[0], two[1], 0};
            } else {
                whole[s] = at_wall(lo, hi, xw);
            }
            for (std::size_t q = 0; q < 3; ++q) whole[s][q] /= hi[q] - lo[q];
            for (std::size_t q : {2u, 1u}) {
                lo[q] = lo[q - 1];
                hi[q] = hi[q - 1];
            }
            cell(cut, lo[0], hi[0]);
            (side == 0 ? hi : lo)[0] = xw;
            half[s] = at_wall(lo, hi, xw);
            for (std::size_t q = 0; q < 3; ++q) half[s][q] /= hi[q] - lo[q];
            // A quarter cell or so inside the whole cell's centre.
            Real wl = 0, wh = 0, il = 0, ih = 0, nl = 0, nh = 0;
            cell(cut, wl, wh);
            stag::detail::cell_extent(G, cut, true, true, false, il, ih);
            cell(cut + in, nl, nh);
            const Real centre = (wl + wh) / 2, next = ((il + ih) / 2 - centre) / ((nl + nh) / 2 - centre);
            own[static_cast<std::size_t>(cut)] = (1 - next) / (wh - wl);
            (side == 0 ? up : down)[static_cast<std::size_t>(cut)] = next / (nh - nl);
        }
    }
};

std::array<int, 3> along(int b, int k) { return Cells::along(b, k); }

} // namespace

WallFlux::WallFlux(SpacePtr density, int points, const ClosedWalls* closed) : density_(std::move(density))
{
    const std::string who = "WallFlux";
    const Cells c(density_, who);
    if (c.primal)
        throw TypeError(who + ": the densities are on the primal cells, which no wall cuts; the faces in the walls are "
                              "values of their fluxes");
    if (points != 2 && points != 3) throw TypeError(who + ": the outflow is extrapolated from 2 or 3 faces");
    flux_space_ = detail::fluxes_of(density_);
    // On a mapped geometry the axes of the reference grid, and densities per physical volume there.
    const Geometry& geometry = density_->manifold().geometry();
    auto grids = stag::axis_grids(geometry);
    const bool mapped = !grids.has_value();
    if (mapped) grids = stag::reference_axis_grids(geometry);
    if (!grids) throw TypeError(who + ": needs a rectilinear or structured mapped geometry");
    PetscInt width = 0;
    DECLIB_PETSC(DMStagGetStencilWidth(density_->dm(), &width));
    if (width < 3) throw TypeError(who + ": needs a topology stencil width of at least 3, got " + std::to_string(width));
    std::vector<std::shared_ptr<const WallAxis>> walls(3);
    for (int a = 0; a < c.n; ++a) {
        const AxisGrid& G = (*grids)[static_cast<std::size_t>(a)];
        if (G.periodic) continue;
        if (G.N < 3) throw TypeError(who + ": needs three cells along each bounded axis");
        axes_.push_back(a);
        walls[static_cast<std::size_t>(a)] = std::make_shared<const WallAxis>(G, points, static_cast<int>(width));
    }
    if (axes_.empty()) throw TypeError(who + ": the grid has no walls");
    const std::vector<int> axes = axes_;

    // The density of the exterior values of input 0 at the wall across b, on the pieces of the cut cells.
    const auto outside = [c, walls, axes, grids, mapped](int b) {
        return [=](Stencil& s) {
            const WallAxis& W = *walls[static_cast<std::size_t>(b)];
            // The exterior value at an offset, times the reference over the physical volume on a mapped geometry.
            const auto content = [&](const std::array<int, 3>& at) {
                const StencilValue v = s.exterior(0, c.cell(), at);
                return mapped ? v * s.coefficient_exterior(0, c.cell(), at) : v;
            };
            // Over the extent of the cells along the axes a other than b; cut there too, the density in the part inside.
            StencilValue widths = s.constant(1), cut = s.constant(0);
            std::vector<int> others;
            for (int a = 0; a < c.n; ++a) {
                if (a == b) continue;
                const auto& A = walls[static_cast<std::size_t>(a)];
                if (!A) {
                    widths *= s.constant(1 / (*grids)[static_cast<std::size_t>(a)].h);
                    continue;
                }
                others.push_back(a);
                widths *= s.table(a, A->own);
                cut += s.table(a, A->here[0]) + s.table(a, A->here[1]);
            }
            const auto side = [&](std::size_t k) {
                const int out = k == 0 ? -1 : 1;
                StencilValue straight = s.constant(0), corner = s.constant(0);
                for (int q = 0; q < 3; ++q) {
                    straight += W.half[k][static_cast<std::size_t>(q)] * content(along(b, out * q));
                    if (W.whole[k][static_cast<std::size_t>(q)] == 0) continue;
                    // The cell beyond and, along each axis that cuts it, the next one inward.
                    int terms = 1;
                    for (std::size_t j = 0; j < others.size(); ++j) terms *= 3;
                    StencilValue v = s.constant(0);
                    for (int t = 0; t < terms; ++t) {
                        std::array<int, 3> at = along(b, out * (q + 1));
                        StencilValue w = s.constant(1);
                        int code = t;
                        for (int a : others) {
                            const WallAxis& A = *walls[static_cast<std::size_t>(a)];
                            const int step = code % 3; // 0 the cell itself, 1 the next one up, 2 the next one down
                            code /= 3;
                            at[static_cast<std::size_t>(a)] += step == 0 ? 0 : step == 1 ? 1 : -1;
                            w *= s.table(a, step == 0 ? A.own : step == 1 ? A.up : A.down);
                        }
                        v += t == 0 ? w * content(at) : sm::select(w - 1e-300, w * content(at), s.constant(0));
                    }
                    corner += W.whole[k][static_cast<std::size_t>(q)] * v;
                }
                StencilValue periodic = s.constant(1);
                for (int a = 0; a < c.n; ++a)
                    if (a != b && !walls[static_cast<std::size_t>(a)])
                        periodic *= s.constant(1 / (*grids)[static_cast<std::size_t>(a)].h);
                if (others.empty()) return widths * straight;
                return sm::select(cut - 0.5, periodic * corner, widths * straight);
            };
            s.assign(c.cell(), sm::select(s.table(b, W.here[0]) - 0.5, side(0),
                                          sm::select(s.table(b, W.here[1]) - 0.5, side(1), s.constant(0))));
        };
    };

    // The flux out of the cut cells across b: of the density from (X, its density outside, its flux t, itself), or of
    // the volume from (X, a density with exterior values where the walls are open).
    // Nothing through the walls that the coefficient marks, if there is one.
    const auto passing = [c, walls, axes, closed = closed != nullptr](int b, bool volume) {
        return [=](Stencil& s) {
            const WallAxis& W = *walls[static_cast<std::size_t>(b)];
            const int like = volume ? 1 : 3;
            const auto side = [&](std::size_t k) {
                // Out of the domain along b, in the sign of the fluxes; the faces from the wall inward.
                const Scalar out = (k == 0 ? -1.0 : 1.0) * c.sign(b);
                const auto face = [&](int q) { return along(b, k == 0 ? q : -1 - q); };
                // The velocity over the part of a face inside: with exterior values the mean over the whole face.
                const auto X = [&](int q) {
                    const StencilValue inner = s.read(0, c.face(b), face(q));
                    StencilValue parts = s.constant(1);
                    bool may_be_cut = false;
                    for (int a : axes)
                        if (a != b) {
                            parts *= s.table(a, walls[static_cast<std::size_t>(a)]->part);
                            may_be_cut = true;
                        }
                    if (!may_be_cut) return inner;
                    return sm::select(s.has_exterior(0) - 0.5, parts * (inner + s.exterior(0, c.face(b), face(q))), inner);
                };
                const StencilValue U = out * (W.velocity[k][0] * X(0) + W.velocity[k][1] * X(1));
                StencilValue leaving = s.constant(0);
                for (int q = 0; q < 3; ++q)
                    if (const Scalar w = W.outflow[k][static_cast<std::size_t>(q)]; w != 0)
                        leaving += (out * w) * (volume ? X(q) : s.read(2, c.face(b), face(q)));
                return sm::select(-U, volume ? U : U * s.read(1, c.cell()), leaving);
            };
            const StencilValue zero = s.constant(0);
            const StencilValue open = sm::select(s.has_exterior(like) - 0.5,
                                                 sm::select(s.table(b, W.here[0]) - 0.5, side(0),
                                                            sm::select(s.table(b, W.here[1]) - 0.5, side(1), zero)),
                                                 zero);
            s.assign(c.cell(), closed ? sm::select(s.coefficient_exterior(0, c.cell()) - 0.5, zero, open) : open);
        };
    };
    std::vector<std::shared_ptr<const Form>> to_reference;
    if (mapped) to_reference.push_back(detail::exterior_reference_volumes(density_));
    for (int b : axes_) {
        const std::string at = " across axis " + std::to_string(b);
        std::vector<std::shared_ptr<const Form>> marks;
        if (closed) marks.push_back(closed->marks(density_, b));
        outside_.push_back(StencilOperator::create({density_}, density_, outside(b), "density outside the wall" + at, to_reference));
        flux_.push_back(StencilOperator::create({flux_space_, density_, flux_space_, density_}, density_, passing(b, false),
                                                "wall flux" + at, marks));
        volume_.push_back(StencilOperator::create({flux_space_, density_}, density_, passing(b, true), "wall volume flux" + at, marks));
    }

    // The volumes of the cut cells' parts outside, as owned values.
    Form one = density_->zeros();
    one.set_exterior_values([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, FieldKind::Components);
    auto volumes = std::make_shared<Form>(density_->zeros());
    StencilOperator::create({density_}, density_, [c](Stencil& s) { s.assign(c.cell(), s.exterior(0, c.cell())); },
                            "outer parts", {}, ComposedOptions{Evaluation::PerNode})
        ->apply({&one}, *volumes);
    for (std::size_t k = 1; k <= axes_.size(); ++k) {
        const auto where_entering = [c, k](Stencil& s, int first, const StencilValue& v) {
            StencilValue r = s.constant(0);
            for (std::size_t j = 0; j < k; ++j) r = sm::select(s.read(first + static_cast<int>(j), c.cell()), r, v);
            return r;
        };
        std::vector<SpacePtr> in(k, density_);
        entering_volume_.push_back(StencilOperator::create(
            in, density_, [c, where_entering](Stencil& s) { s.assign(c.cell(), where_entering(s, 0, s.coefficient(0, c.cell()))); },
            "entering volume", {volumes}));
        in.push_back(density_);
        entering_.push_back(StencilOperator::create(
            in, density_, [c, where_entering](Stencil& s) { s.assign(c.cell(), where_entering(s, 1, s.exterior(0, c.cell()))); },
            "entering density"));
    }
}

std::shared_ptr<const WallFlux> WallFlux::create(const SpacePtr& density, int outflow_points,
                                                 const std::shared_ptr<const ClosedWalls>& closed)
{
    return std::shared_ptr<const WallFlux>(new WallFlux(density, outflow_points, closed.get()));
}

std::vector<Expr> WallFlux::through(const Expr& X, const Expr& alpha, const Expr& t, const Expr& open) const
{
    std::vector<Expr> W;
    for (std::size_t k = 0; k < axes_.size(); ++k) W.push_back((*flux_[k])({X, (*outside_[k])({alpha}), t, open}));
    return W;
}

std::vector<Expr> WallFlux::operator()(const Expr& X, const Expr& alpha, const Expr& t) const
{
    return through(X, alpha, t, alpha);
}

std::vector<Expr> WallFlux::volume(const Expr& X, const Expr& alpha) const
{
    std::vector<Expr> W;
    for (const auto& op : volume_) W.push_back((*op)({X, alpha}));
    return W;
}

Expr WallFlux::entering(const Expr& alpha, const std::vector<Expr>& carrier) const
{
    if (carrier.empty() || carrier.size() > entering_.size())
        throw TypeError("WallFlux: needs one to " + std::to_string(entering_.size()) + " fluxes of the carrier");
    std::vector<Expr> x{alpha};
    x.insert(x.end(), carrier.begin(), carrier.end());
    return (*entering_[carrier.size() - 1])(x);
}

Expr WallFlux::entering_volume(const std::vector<Expr>& carrier) const
{
    if (carrier.empty() || carrier.size() > entering_volume_.size())
        throw TypeError("WallFlux: needs one to " + std::to_string(entering_volume_.size()) + " fluxes of the carrier");
    return (*entering_volume_[carrier.size() - 1])(carrier);
}

WallFluxes WallFlux::fluxes(const Expr& X, const Expr& alpha, const Expr& t) const { return fluxes(X, alpha, t, Expr(), Expr()); }

WallFluxes WallFlux::fluxes(const Expr& X, const Expr& alpha, const Expr& t, const Expr& mu, const Expr& G) const
{
    if (static_cast<bool>(mu) != static_cast<bool>(G)) throw TypeError("WallFlux: a carrier needs its density and its flux");
    WallFluxes w;
    w.axes = axes_;
    w.high = (*this)(X, alpha, t);
    w.carrier = mu ? (*this)(X, mu, G) : volume(X, alpha);
    const auto enter = [&](const std::vector<Expr>& across) {
        w.entering.push_back(entering(alpha, across));
        w.entering_carrier.push_back(mu ? entering(mu, across) : entering_volume(across));
    };
    for (const Expr& across : w.carrier) enter({across});
    if (axes_.size() > 1) enter(w.carrier);
    return w;
}

FluxReference WallFlux::reference(const Expr& X, const Expr& alpha, FluxReference reference, const WallFluxes& walls) const
{
    if (!reference.density || !reference.flux) throw TypeError("WallFlux: a reference state needs its density and its flux");
    if (walls.axes != axes_ || walls.carrier.size() != axes_.size())
        throw TypeError("WallFlux: the fluxes through the walls are not those of this operator");
    WallFluxes w = walls;
    w.high = through(X, reference.density, reference.flux, alpha);
    w.entering.clear();
    for (const Expr& across : w.carrier) w.entering.push_back(entering(reference.density, {across}));
    if (axes_.size() > 1) w.entering.push_back(entering(reference.density, w.carrier));
    reference.walls = std::move(w);
    return reference;
}

} // namespace declib
