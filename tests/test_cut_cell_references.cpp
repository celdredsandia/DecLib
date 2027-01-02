// Reference states on the dual cells that walls cut: the Lie derivative of forms with one, the bounds of a ratio reference,
// nonnegative densities, the flux limiter with the range of the deviation, and the interior product alone.
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "cut_cells_common.hpp"
#include "operator_contract.hpp"

#include "declib/operators/checks.hpp"
#include "declib/operators/derived.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/flux_limiter.hpp"
#include "declib/operators/pointwise.hpp"
#include "declib/operators/wall_flux.hpp"
#include "ir/lower.hpp"
#include "operators/cut_cell_limits.hpp"
#include "operators/frozen_extrusion.hpp"

using namespace declib;
using namespace test::cut_cells;
using test::AxisLayout;

namespace {

constexpr Real infinity = std::numeric_limits<Real>::infinity();

std::vector<Grid> all_grids()
{
    std::vector<Grid> g = grids();
    for (const Grid& m : mapped_grids()) g.push_back(m);
    return g;
}

Real distance(const Form& a, const Form& b) { return minus(a, b).norm_max(); }

// The distance of transport through WallFlux from that of the extrusion's kernel. Where walls meet on the irregular layouts
// the kernel interpolates the velocity of a cut face from its neighbours and WallFlux takes the face's own.
Real distance(const Grid& g, const Form& a, const Form& b)
{
    if (g.n == 1 || g.channel || g.layout == AxisLayout::UniformPrimal) return distance(a, b);
    return valuewise::multiply(minus(a, b), one_wall(a.space_ptr())).norm_max();
}

// a + c b, exterior values included where b has them.
Form plus(const Form& a, Real c, const Form& b)
{
    Form y = a.copy();
    y.axpy(c, b);
    if (b.has_exterior_values()) y.add_data(c, b);
    return y;
}

// A steep profile along the first axis, which every grid bounds.
FormFunction profile(Real shift = 0)
{
    return [shift](std::span<const Real> x, std::span<Scalar> v) { v[0] = 0.2 + 3 * std::exp(-2 * x[0]) + shift; };
}

// The bounds of `scheme` for the ratios, cut below.
RatioLimitedFluxOptions ratio_bounds_of(Real lower)
{
    RatioLimitedFluxOptions r;
    r.neighbourhood = RatioNeighbourhood::Axis;
    r.lower = lower;
    return r;
}

// A random flow over a grid, the profile as the reference, and a density that differs from it a little: by a random part
// inside and a uniform one outside.
struct Stratified {
    Problem p;
    Form ref;

    explicit Stratified(const Grid& g, bool open = true, int width = 3) : p(setup(g, false, twisted_dual(), width)), ref(p.V->from_function(profile(), FieldKind::Components))
    {
        Form a = ref.copy();
        Form inside = p.volume.copy();
        inside.clear_data();
        a.axpy(1, valuewise::multiply(shifted(test::random_form(p.V), 0, 0.02), inside));
        if (open) {
            ref.set_exterior_values(profile(), FieldKind::Components);
            a.set_exterior_values(profile(0.05), FieldKind::Components);
        } else {
            p.rho.clear_exterior_values();
        }
        p.alpha = std::move(a);
    }
};

LieOptions with_reference(const ReferenceState& r)
{
    LieOptions o;
    o.reference = r;
    return o;
}

std::shared_ptr<const InteriorScheme> positive(Reconstruction r, bool mapped, Real kappa = 2)
{
    ExtrusionOptions o = dynamic_cast<const ExtrusionScheme&>(*scheme(r, RatioNeighbourhood::Axis, RatioBounds::Local, mapped)).options();
    o.bound = FaceBound::Positive;
    o.bound_kappa = kappa;
    return ExtrusionScheme::create(o);
}

// The scheme `s` with a velocity interpolation of order q.
std::shared_ptr<const InteriorScheme> of_velocity_order(const std::shared_ptr<const InteriorScheme>& s, int q)
{
    ExtrusionOptions o = dynamic_cast<const ExtrusionScheme&>(*s).options();
    o.velocity_order = q;
    return ExtrusionScheme::create(o);
}

// The centered face values of f over those of g: the transports by a unit flux.
Form centered_quotient(const SpacePtr& W, const Form& f, const Form& g, bool geometric)
{
    const Form one = valuewise::constant(W, 1);
    const auto ik = InteriorProduct::create(W, f.space_ptr(), scheme(Reconstruction::Centered, RatioNeighbourhood::Axis, RatioBounds::Local, geometric));
    return valuewise::divide((*ik)(one, f), (*ik)(one, g));
}

// d F and what the density a passes through the walls with the flux F inside.
Form closed_transport(const Form& X, const Form& a, const Form& F)
{
    Form L = (*ExteriorDerivative::create(F.space_ptr()))(F);
    const Expr x = Expr::argument(X.space_ptr(), "X");
    for (const Expr& w : (*WallFlux::create(a.space_ptr()))(x, Expr::parameter(a, "a"), Expr::parameter(F, "F"))) {
        Form y = a.space().zeros();
        ComposedOperator::create(w, {x})->apply(X, y);
        L.axpy(1, y);
    }
    return L;
}

// Densities with nearly empty cells beside full ones: a carrier whose bound acts.
Form patchy(const Problem& p)
{
    return valuewise::multiply(valuewise::max(shifted(test::random_form(p.V), 0.2, 1), 0.01), p.volume);
}

} // namespace

TEST(CutCellReferences, TheCenteredSchemeNeedsNoReference)
{
    // The centered faces of a deviation and of the reference add up to those of the form, for forms of every degree, with
    // inflow data and without: the traces at outflow walls and the cells' outer parts included.
    for (const Grid& g : all_grids())
        for (int k = 0; k <= g.n; ++k)
            for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                const auto M = manifold(g);
                const auto V = M->space(k, o), W = M->space(g.n - 1, Orientation::Twisted);
                if (V->cells().complex != Complex::Dual) continue;
                const Form X = test::random_form(W);
                Form a = test::random_form(V), ref = test::random_form(V);
                for (bool open : {false, true}) {
                    SCOPED_TRACE(describe(g) + " k=" + std::to_string(k) + (open ? " open" : " closed"));
                    if (open) {
                        test::detail::give_exterior_values(a, 0.3);
                        test::detail::give_exterior_values(ref, 1.1);
                    }
                    const auto s = scheme(Reconstruction::Centered);
                    const Form want = (*LieDerivative::create(X, V, s))(a);
                    const auto L = LieDerivative::create(X, V, s, with_reference({&ref}));
                    EXPECT_LT(distance((*L)(a), want), 1e-11 * want.norm_max());
                    // It follows the reference.
                    ref.scale(2);
                    if (open) test::detail::give_exterior_values(ref, 0.7);
                    EXPECT_LT(distance((*L)(a), want), 1e-11 * want.norm_max());
                }
            }
}

TEST(CutCellReferences, AReferenceStateMovesWithItsCenteredFaces)
{
    // At the reference state an upwind-biased scheme gives the centered transport, through the walls too.
    for (const Grid& g : all_grids())
        for (int k = 0; k <= g.n; ++k)
            for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                const auto M = manifold(g, 4);
                const auto V = M->space(k, o), W = M->space(g.n - 1, Orientation::Twisted);
                if (V->cells().complex != Complex::Dual) continue;
                Form X = test::random_form(W);
                Form ref = test::random_form(V);
                for (bool open : {false, true}) {
                    SCOPED_TRACE(describe(g) + " k=" + std::to_string(k) + (open ? " open" : " closed"));
                    if (open) test::detail::give_exterior_values(ref, 1.1);
                    const auto L = LieDerivative::create(X, V, scheme(Reconstruction::WENO), with_reference({&ref}));
                    const auto centered = LieDerivative::create(X, V, scheme(Reconstruction::Centered));
                    for (int pass : {0, 1}) {
                        const Form want = (*centered)(ref);
                        EXPECT_LT(distance((*L)(ref), want), 1e-11 * want.norm_max());
                        if (pass > 0) break;
                        // It follows the flow, whose outflow walls have the traces.
                        X.scale(0.3);
                        X.axpy(1, test::random_form(W));
                    }
                }
            }
}

TEST(CutCellReferences, ARatioReferenceMovesWithItsCarrier)
{
    // (c rho_ref, rho_ref) as the reference: c times the transport of the carrier at alpha = c rho, for any carrier. With
    // finite bounds too.
    for (const Grid& g : all_grids())
        for (bool open : {false, true}) {
            SCOPED_TRACE(describe(g) + (open ? " open" : " closed"));
            const Problem p = setup(g, true);
            Form rho = p.rho.copy(), rref = plus(p.volume, 0.5, p.rho), ref = rref.copy(), a = rho.copy(), b = p.alpha.copy();
            ref.scale(0.8);
            a.scale(0.8);
            if (open) {
                const auto times = [](const Form& from, Form& f) {
                    f.clear_exterior_values();
                    f.add_data(0.8, from);
                };
                times(rref, ref);
                times(rho, a);
            } else {
                for (Form* f : {&rho, &rref, &ref, &a, &b}) f->clear_exterior_values();
            }
            const auto s = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped);
            Form want = (*LieDerivative::create(p.X, p.V, s))(rho);
            want.scale(0.8);
            LieOptions o = with_reference({&ref, ReferenceFace::Centered, &rref});
            for (Real lower : {-infinity, 0.1}) {
                o.mixing_ratio = MixingRatio{&rho, lower};
                EXPECT_LT(distance(g, (*LieDerivative::create(p.X, p.V, s, o))(a), want), 1e-11 * want.norm_max()) << lower;
            }
            // Without bounds the centered scheme needs no reference.
            const auto centered = scheme(Reconstruction::Centered);
            const Form plain = (*LieDerivative::create(p.X, p.V, centered))(b);
            o.mixing_ratio = MixingRatio{&rho};
            o.reference.carrier = &rho;
            EXPECT_LT(distance((*LieDerivative::create(p.X, p.V, centered, o))(b), plain), 1e-11 * plain.norm_max());
        }
}

TEST(CutCellReferences, BoundsOfARatioReference)
{
    // Ratios keep their range as without a reference; with wide global bounds the reference state moves as without any.
    // Not every random flow leaves the range without bounds: each case draws until one does.
    for (const Grid& g : all_grids())
        for (bool open : {false, true}) {
            SCOPED_TRACE(describe(g) + (open ? " open" : " closed"));
            Real unlimited = 0;
            for (int draw = 0; draw < 6 && unlimited <= 1e-3; ++draw) {
                Problem p = setup(g, true);
                Form rref = plus(p.volume, 0.5, p.rho);
                Form sigma = shifted(test::random_form(p.V), 1, 0.3), bare = rref.copy();
                bare.clear_data();
                Form ref = valuewise::multiply(sigma, bare);
                if (open) ref.set_exterior_values(wave(1.1, 0.1), FieldKind::Components);
                else
                    for (Form* f : {&p.alpha, &p.rho, &rref}) f->clear_exterior_values();
                const auto local = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped),
                           global = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Global, g.mapped);
                const Carrier c = carry(p, true, local);
                LieOptions o = with_reference({&ref, ReferenceFace::Centered, &rref});
                o.mixing_ratio = MixingRatio{&p.rho};
                const auto plain = LieDerivative::create(p.X, p.V, local, o);
                o.mixing_ratio.lower = 0;
                const Real dt = 0.5 / c.outflow;
                EXPECT_LT(violation_of_step(p, c, *LieDerivative::create(p.X, p.V, local, o), dt), 1e-12);
                unlimited = violation_of_step(p, c, *plain, dt);
                // The state sigma_ref rho, inside: outside the data are those of the reference and its carrier.
                Form rest = valuewise::multiply(valuewise::divide(ref, rref), p.rho);
                if (open) {
                    p.rho.clear_exterior_values();
                    p.rho.add_data(1, rref);
                    rest.clear_data();
                    rest.add_data(1, ref);
                }
                const Form want = (*plain)(rest);
                o.mixing_ratio.lower = -100; // outflow is extrapolated: no bound of the ratios holds it without a step
                EXPECT_LT(distance(g, (*LieDerivative::create(p.X, p.V, global, o))(rest), want), 1e-11 * want.norm_max());
            }
            EXPECT_GT(unlimited, 1e-3);
        }
}

TEST(CutCellReferences, LocalBoundsOfTheWholeDensity)
{
    // The volume form as the carrier: the whole density keeps the range of its neighbours, however far the reference is from
    // it. With wide global bounds the product is that of the reference state alone.
    for (const Grid& g : all_grids())
        for (bool open : {false, true}) {
            SCOPED_TRACE(describe(g) + (open ? " open" : " closed"));
            Real unlimited = 0;
            for (int draw = 0; draw < 6 && unlimited <= 1e-3; ++draw) {
                Problem p = setup(g, false);
                Form ref = p.V->from_function(profile(), FieldKind::Components);
                if (open) ref.set_exterior_values(profile(), FieldKind::Components);
                else
                    for (Form* f : {&p.alpha, &p.rho}) f->clear_exterior_values();
                const auto local = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped),
                           global = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Global, g.mapped);
                const Carrier c = carry(p, false, local);
                LieOptions o = with_reference({&ref});
                const auto plain = LieDerivative::create(p.X, p.V, local, o);
                const Real dt = 0.5 / c.outflow;
                o.mixing_ratio = MixingRatio::volume();
                EXPECT_LT(violation_of_step(p, c, *LieDerivative::create(p.X, p.V, local, o), dt), 1e-12);
                unlimited = violation_of_step(p, c, *plain, dt);
                // (Wide: on irregular layouts the product interpolates the velocity of a cut face, which the volume's flux
                // does not, so that the ratio of the two fluxes is large where the face's own velocity is small.)
                o.mixing_ratio = MixingRatio::volume(-1e9, 1e9);
                const Form want = (*plain)(p.alpha);
                EXPECT_LT(distance(g, (*LieDerivative::create(p.X, p.V, global, o))(p.alpha), want), 1e-11 * want.norm_max());
            }
            EXPECT_GT(unlimited, 1e-3);
        }
}

TEST(CutCellReferences, DensitiesStayNonnegative)
{
    // FaceBound::Positive on the total density: a step that takes no more than 1/kappa of a cell leaves nothing negative,
    // however far the reference is from the density. Where the bound does not act nothing changes.
    for (const Grid& g : all_grids())
        for (bool open : {false, true}) {
            SCOPED_TRACE(describe(g) + (open ? " open" : " closed"));
            Stratified s(g, open);
            const auto weno = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped);
            const Form smooth = s.p.W->from_vector_field([](std::span<const Real> x, std::span<Scalar> v) {
                for (std::size_t b = 0; b < v.size(); ++b) v[b] = 1 + 0.2 * std::sin(x[0] + 2 * Real(b));
            }, FieldKind::NMinusOneForm);
            const Form want = (*LieDerivative::create(smooth, s.p.V, weno, with_reference({&s.ref})))(s.p.alpha);
            const auto same = LieDerivative::create(smooth, s.p.V, positive(Reconstruction::WENO, g.mapped, 50), with_reference({&s.ref}));
            EXPECT_LT(distance(g, (*same)(s.p.alpha), want), 1e-11 * want.norm_max());

            // Densities with cells that are nearly empty.
            Form a = valuewise::multiply(s.p.alpha, valuewise::max(shifted(test::random_form(s.p.V), 0, 1), shifted(s.ref, 1e-6, 0)));
            if (open) a.set_exterior_values(wave(0.01, 0.01), FieldKind::Components);
            const Problem q{s.p.V, s.p.W, s.p.volume.copy(), s.p.rho.copy(), s.p.X.copy(), a.copy()};
            // By the velocity of the extrusion, which interpolates on irregular layouts: the flux of the volume.
            const Real dt = 0.5 / carry(q, true, weno).outflow;
            for (Reconstruction r : {Reconstruction::WENO, Reconstruction::Upwind}) {
                const auto bounded = LieDerivative::create(s.p.X, s.p.V, positive(r, g.mapped), with_reference({&s.ref}));
                EXPECT_GT(minimum(minus(a, shifted((*bounded)(a), 0, dt))), -1e-14);
            }
            const auto plain = LieDerivative::create(s.p.X, s.p.V, weno, with_reference({&s.ref}));
            EXPECT_LT(minimum(minus(a, shifted((*plain)(a), 0, dt))), -1e-6);
        }
}

TEST(CutCellReferences, TheFluxLimiterLeavesTheReferenceState)
{
    // At the reference state the limited transport is the plain one with that reference, to the last digits, through open
    // walls too; without the reference the limiter clips the profile.
    for (const Grid& g : all_grids())
        for (bool open : {false, true})
            for (Reconstruction r : {Reconstruction::WENO, Reconstruction::Centered, Reconstruction::Upwind}) {
                SCOPED_TRACE(describe(g) + (open ? " open" : " closed") + " " + scheme(r)->name());
                const Stratified s(g, open);
                const auto e = scheme(r, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped);
                const auto limiter = LimitedFlux::create(s.p.V);
                const Form step = limiter->steps()->form(std::vector<Scalar>{0.01});
                LieOptions o = with_reference({&s.ref});
                const Form plain = (*LieDerivative::create(s.p.X, s.p.V, e, o))(s.ref);
                o.flux_limiter = limiter;
                o.time_step = &step;
                EXPECT_LT(distance(g, (*LieDerivative::create(s.p.X, s.p.V, e, o))(s.ref), plain), 1e-13 * plain.norm_max());
                if (g.n == 1) continue; // a uniform flow moves the profile within its range
                o.reference = {};
                EXPECT_GT(distance((*LieDerivative::create(s.p.X, s.p.V, e, o))(s.ref), plain), 1e-4 * plain.norm_max());
            }
}

TEST(CutCellReferences, DeviationsKeepTheirRange)
{
    // The deviation after the step, from the reference moved by its own fluxes, stays in the range of the deviations of the
    // cell, its neighbours and what enters, up to nearly the full Courant number.
    for (const Grid& g : all_grids())
        for (bool open : {false, true}) {
            SCOPED_TRACE(describe(g) + (open ? " open" : " closed"));
            const Stratified s(g, open);
            const Problem dev{s.p.V, s.p.W, s.p.volume.copy(), s.p.rho.copy(), s.p.X.copy(), plus(s.p.alpha, -1, s.ref)};
            const auto weno = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped);
            const Carrier c = carry(dev, false, weno);
            const Real dt = 0.95 / c.outflow;
            const auto limiter = LimitedFlux::create(s.p.V);
            const Form step = limiter->steps()->form(std::vector<Scalar>{dt});
            LieOptions o = with_reference({&s.ref});
            const auto plain = LieDerivative::create(s.p.X, s.p.V, weno, o);
            o.flux_limiter = limiter;
            o.time_step = &step;
            const auto L = LieDerivative::create(s.p.X, s.p.V, weno, o);
            Form mu = s.p.volume.copy();
            mu.clear_data();
            mu.axpy(-dt, c.change);
            const auto worst = [&](const LieDerivative& op) {
                Form after = minus(s.p.alpha, s.ref);
                after.axpy(-dt, minus(op(s.p.alpha), (*L)(s.ref)));
                return violation(dev, after, mu, entering_ratio(dev, c.across));
            };
            EXPECT_LT(worst(*L), 1e-11);
            EXPECT_GT(worst(*plain), 1e-4);
        }
}

TEST(CutCellReferences, AUniformReferenceChangesNothing)
{
    // The range of the deviation from a uniform density is that of the density, shifted: the same limited fluxes, with
    // bounds of the whole density too.
    for (const Grid& g : all_grids()) {
        SCOPED_TRACE(describe(g));
        const Problem p = setup(g, false);
        const auto weno = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped);
        // On irregular layouts the extrusion interpolates the velocity: the flux of a uniform density is another one.
        const Form flux = (*InteriorProduct::create(p.W, p.V, weno))(p.X, p.volume);
        EXPECT_EQ(distance(flux, p.X) < 1e-12, g.n == 1 || g.layout == AxisLayout::UniformPrimal);
        if (distance(flux, p.X) > 1e-12) continue;
        for (Real lower : {-infinity, Real(0.7)}) {
            LimitedFluxOptions b;
            b.lower = lower;
            b.upper = std::isfinite(lower) ? 1.4 : infinity;
            LieOptions o;
            o.flux_limiter = LimitedFlux::create(p.V, b);
            const Form step = o.flux_limiter->steps()->form(std::vector<Scalar>{0.9 / carry(p, false, weno).outflow});
            o.time_step = &step;
            const Form want = (*LieDerivative::create(p.X, p.V, weno, o))(p.alpha);
            o.reference = {&p.volume};
            EXPECT_LT(distance((*LieDerivative::create(p.X, p.V, weno, o))(p.alpha), want), 1e-10 * want.norm_max());
        }
        // The ratios to the volume, a form or the volume form.
        LieOptions o;
        o.mixing_ratio = MixingRatio::volume(0.1);
        const Form want = (*LieDerivative::create(p.X, p.V, weno, o))(p.alpha);
        o.mixing_ratio = MixingRatio{&p.volume, 0.1};
        o.reference = {&p.volume, ReferenceFace::Centered, &p.volume};
        EXPECT_LT(distance((*LieDerivative::create(p.X, p.V, weno, o))(p.alpha), want), 1e-10 * want.norm_max());
    }
}

namespace {

// The operators of a density with a reference state on cut cells: the reference alone, the bounds of a ratio reference, a
// nonnegative total density, and the flux limiter.
// FaceValues is an offset reference with supplied faces, Carrier a ratio reference whose carrier has a FaceBound, and
// Faces both that and supplied ratios, with a velocity of order four.
// Volume has local bounds of the whole density, the volume form its carrier.
enum class Kind { Plain, Ratio, Positive, Step, Volume, FaceValues, Carrier, Faces };
constexpr Kind kinds[] = {Kind::Plain, Kind::Ratio, Kind::Positive, Kind::Step, Kind::Volume};

struct Transport {
    Stratified s;
    Form rref; // the carrier of the ratio reference
    Form faces;
    std::shared_ptr<const LimitedFlux> limiter;
    Form step;
    std::shared_ptr<const InteriorScheme> scheme_of;
    LieOptions options;

    Transport(const Grid& g, Kind k, bool open = true, int width = 4)
        : s(g, open, width), rref(s.p.volume.copy()), faces(s.p.W->zeros()), limiter(LimitedFlux::create(s.p.V)), step(limiter->steps()->zeros()),
          scheme_of(scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped))
    {
        options.reference = {&s.ref};
        if (k == Kind::Positive || k == Kind::Volume) {
            if (k == Kind::Positive) scheme_of = positive(Reconstruction::WENO, g.mapped);
            else options.mixing_ratio = MixingRatio::volume(0);
            // Some of the cells are nearly empty.
            const Form a = valuewise::multiply(s.p.alpha, valuewise::max(shifted(test::random_form(s.p.V), 0, 1), shifted(s.ref, 0.01, 0)));
            VecCopy(a.global_vec(), s.p.alpha.global_vec());
        } else if (k == Kind::Ratio) {
            rref.scale(1.3);
            if (!open) rref.clear_exterior_values();
            options.reference = {&s.ref, ReferenceFace::Centered, &rref};
            options.mixing_ratio = MixingRatio{&s.p.rho, 0.0};
        } else if (k == Kind::Carrier || k == Kind::Faces) {
            scheme_of = of_velocity_order(positive(Reconstruction::WENO, g.mapped, 1.5), k == Kind::Faces ? 4 : 2);
            const Form rho = patchy(s.p), a = valuewise::multiply(s.p.alpha, rho);
            VecCopy(rho.global_vec(), s.p.rho.global_vec());
            VecCopy(a.global_vec(), s.p.alpha.global_vec());
            if (!open) rref.clear_exterior_values();
            options.reference = {&s.ref, ReferenceFace::Centered, &rref};
            options.mixing_ratio = MixingRatio{&s.p.rho, 0.0};
        } else if (k == Kind::Step) {
            step = limiter->steps()->form(std::vector<Scalar>{0.8 / carry(s.p, false, scheme(Reconstruction::WENO)).outflow});
            options.flux_limiter = limiter;
            options.time_step = &step;
        }
        if (k == Kind::FaceValues || k == Kind::Faces) {
            faces = shifted(test::random_form(s.p.W), 1, 0.3);
            options.reference.face = ReferenceFace::Supplied;
            options.reference.face_values = &faces;
        }
    }
    Transport(const Transport&) = delete;
    [[nodiscard]] std::shared_ptr<const LieDerivative> lie() const { return LieDerivative::create(s.p.X, s.p.V, scheme_of, options); }
    [[nodiscard]] std::shared_ptr<const InteriorProduct> product() const
    {
        return InteriorProduct::create(s.p.W, s.p.V, scheme_of, options.mixing_ratio, options.reference);
    }
};

// Steps short enough that no clip switches on the way, and the round-off of an operator's value that goes with them.
constexpr Real first_step = 4e-9, round_off = 1e-11;

// The owned values of a density alone.
Form content_of(const Form& f)
{
    Form g = f.copy();
    g.clear_data();
    return g;
}

// A Taylor test of the active branch at @p a in the owned and, with @p data, the exterior values together; the direction
// in proportion to @p content where cells are nearly empty.
void expect_taylor(const NonlinearOperator& L, const Form& a, bool data, const Form* content = nullptr)
{
    Form v = test::random_form(a.space_ptr());
    if (content) v = valuewise::multiply(v, content_of(*content));
    if (data) v.set_exterior_values(wave(0.3, 0.9), FieldKind::Components);
    const Form Jv = (*L.piecewise_jacobian(a))(v), y0 = L(a);
    std::vector<Real> r;
    Real h = first_step;
    for (int k = 0; k < 4; ++k, h /= 2) {
        Form e = minus(L(plus(a, h, v)), y0);
        e.axpy(-h, Jv);
        r.push_back(e.norm2());
    }
    test::detail::expect_quadratic(r, round_off * y0.norm2(), "Taylor");
}

} // namespace

TEST(CutCellReferences, DerivativesInTheForm)
{
    for (const Grid& g : {Grid{1, AxisLayout::UniformPrimal, false}, Grid{1, AxisLayout::UniformDual, false, true},
                          Grid{2, AxisLayout::UniformPrimal, true}})
        for (Kind k : kinds) {
            Transport t(g, k);
            // Smooth weights over the steps of the test, whose directions are contents of order one.
            if (k == Kind::Plain) t.s.p.alpha.axpy(1, test::random_form(t.s.p.V));
            const auto L = t.lie();
            const std::string what = describe(g) + " " + L->name();
            SCOPED_TRACE(what);
            EXPECT_EQ(L->has_exact_jacobian(), k == Kind::Plain);
            EXPECT_TRUE(L->has_piecewise_jacobian());
            EXPECT_TRUE(L->has_second_derivative());
            EXPECT_TRUE(L->has_data_derivative());
            test::check_nonlinear_contract(*L, t.s.p.alpha, what);
            expect_taylor(*L, t.s.p.alpha, true);
        }
}

TEST(CutCellReferences, DerivativesWithSuppliedFacesAndBoundedCarriers)
{
    for (const Grid& g : {Grid{1, AxisLayout::UniformPrimal, false}, Grid{1, AxisLayout::UniformDual, false, true},
                          Grid{2, AxisLayout::UniformPrimal, true}})
        for (Kind k : {Kind::FaceValues, Kind::Carrier, Kind::Faces}) {
            Transport t(g, k);
            if (k == Kind::FaceValues) t.s.p.alpha.axpy(1, test::random_form(t.s.p.V));
            const auto L = t.lie();
            const std::string what = describe(g) + " " + L->name();
            SCOPED_TRACE(what);
            EXPECT_EQ(L->has_exact_jacobian(), k == Kind::FaceValues);
            EXPECT_TRUE(L->has_piecewise_jacobian());
            EXPECT_TRUE(L->has_second_derivative());
            EXPECT_TRUE(L->has_data_derivative());
            test::check_nonlinear_contract(*L, t.s.p.alpha, what);
            expect_taylor(*L, t.s.p.alpha, true, &t.s.p.rho);
            if (k != Kind::FaceValues) {
                const OpPtr J = L->vector_field_jacobian(t.s.p.alpha);
                const Form y = (*L)(t.s.p.alpha);
                EXPECT_LT(distance((*J)(t.s.p.X), y), 1e-11 * y.norm_max());
                test::check_linear_contract(J, "vector field Jacobian");
            }
            const auto ik = t.product();
            EXPECT_TRUE(ik->has_piecewise_jacobian_right());
            EXPECT_TRUE(ik->has_piecewise_jacobian_left());
            test::check_bilinear_contract(ik, t.s.p.X, t.s.p.alpha, "product " + what);
        }
}

TEST(CutCellReferences, TheCarriersBoundInEveryInput)
{
    // The velocity, the density and the carrier, whose bound acts, as arguments with exterior values. The products with the
    // reference hold the carrier of their mixing ratio.
    for (const Grid& g : {Grid{1, AxisLayout::UniformPrimal, false}, Grid{2, AxisLayout::UniformPrimal, false}})
        for (Kind kind : {Kind::Carrier, Kind::Faces}) {
            SCOPED_TRACE(describe(g) + (kind == Kind::Faces ? " supplied" : " centered"));
            const Transport t(g, kind);
            const Problem& p = t.s.p;
            const Expr X = Expr::argument(p.W, "X"), a = Expr::argument(p.V, "alpha"), mu = Expr::argument(p.V, "rho");
            const LimitedFluxes f = detail::ratio_limited_fluxes(X, a, mu, t.options.mixing_ratio, t.scheme_of,
                                                                 WallFlux::create(p.V), false, t.options.reference);
            const auto op = ComposedOperator::create((*ExteriorDerivative::create(p.W))(f.flux) + f.walls, {X, a, mu}, "transport");
            EXPECT_EQ(ir::lower(*op, false).opaque_steps(), 0) << op->explain();
            MultiForm x(op->domains()), v(op->domains()), y(op->ranges()), Jv(op->ranges());
            x[0] = p.X.copy();
            test::detail::give_exterior_values(x[0], 0.4);
            x[1] = p.alpha.copy();
            x[2] = p.rho.copy();
            for (std::size_t i = 0; i < 3; ++i) {
                v[i] = test::random_form(op->domains()->component(i));
                if (i > 0) v[i] = valuewise::multiply(v[i], content_of(x[2]));
                test::detail::give_exterior_values(v[i], 0.5 + 0.3 * i);
            }
            op->apply(x, y);
            op->jacobian(x, Linearization::Piecewise)->apply(v, Jv);
            std::vector<Real> q;
            Real h = first_step;
            for (int k = 0; k < 4; ++k, h /= 2) {
                MultiForm z = x.copy(), e(op->ranges());
                for (std::size_t i = 0; i < 3; ++i) z[i] = moved(x[i], h, v[i]);
                op->apply(z, e);
                e.axpy(-1, y);
                e.axpy(-h, Jv);
                q.push_back(e.norm2());
            }
            test::detail::expect_quadratic(q, round_off * y.norm2(), "Taylor");
        }
}

TEST(CutCellReferences, DerivativesOfLowerDegrees)
{
    for (const Grid& g : {Grid{1, AxisLayout::UniformPrimal, false}, Grid{2, AxisLayout::UniformPrimal, false},
                          Grid{2, AxisLayout::UniformPrimal, true, true}})
        for (int k = 0; k < g.n; ++k)
            for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
                const auto M = manifold(g, 4);
                const auto V = M->space(k, o);
                if (V->cells().complex != Complex::Dual) continue;
                const Form X = test::random_form(M->space(g.n - 1, Orientation::Twisted));
                Form ref = test::random_form(V), a = test::random_form(V);
                test::detail::give_exterior_values(ref, 1.1);
                test::detail::give_exterior_values(a, 0.4);
                const auto L = LieDerivative::create(X, V, scheme(Reconstruction::WENO), with_reference({&ref}));
                SCOPED_TRACE(describe(g) + " k=" + std::to_string(k));
                EXPECT_TRUE(L->has_exact_jacobian());
                test::check_nonlinear_contract(*L, a, L->name());
                expect_taylor(*L, a, false);
            }
}

TEST(CutCellReferences, DerivativeInTheVectorField)
{
    for (const Grid& g : {Grid{1, AxisLayout::UniformPrimal, false}, Grid{2, AxisLayout::UniformDual, true},
                          Grid{2, AxisLayout::UniformPrimal, false, true}})
        for (Kind k : {Kind::Ratio, Kind::Positive, Kind::Step, Kind::Volume}) {
            const Transport t(g, k);
            const auto L = t.lie();
            SCOPED_TRACE(describe(g) + " " + L->name());
            const OpPtr J = L->vector_field_jacobian(t.s.p.alpha);
            // Of degree one in X with the reconstruction held.
            const Form y = (*L)(t.s.p.alpha);
            EXPECT_LT(distance((*J)(t.s.p.X), y), 1e-11 * y.norm_max());
            test::check_linear_contract(J, "vector field Jacobian");
        }
}

TEST(CutCellReferences, EveryInputOfTheGraph)
{
    // The density, the velocity, the reference and the step as arguments, the forms with exterior values: the derivative of
    // the active branch and its adjoint.
    for (const Grid& g : {Grid{1, AxisLayout::UniformPrimal, false}, Grid{2, AxisLayout::UniformPrimal, false}})
        for (bool carried : {false, true}) {
            SCOPED_TRACE(describe(g) + (carried ? " moving volume" : ""));
            const Transport t(g, Kind::Step);
            const Problem& p = t.s.p;
            const auto weno = InteriorProduct::create(p.W, p.V, scheme(Reconstruction::WENO)),
                       centered = InteriorProduct::create(p.W, p.V, scheme(Reconstruction::Centered));
            const auto walls = WallFlux::create(p.V);
            const Expr a = Expr::argument(p.V, "alpha"), X = Expr::argument(p.W, "X"), r = Expr::argument(p.V, "ref"),
                       dt = Expr::argument(t.limiter->steps(), "dt");
            const Expr F = (*weno)(X, detail::combination_with_data({1, -1}, {a, r})) + (*centered)(X, r);
            const WallFluxes w = walls->fluxes(X, a, F);
            const FluxReference reference = walls->reference(X, a, {r, (*centered)(X, r)}, w);
            const Expr volume = Expr::parameter(p.volume, "volume");
            const Expr low = reference.flux + valuewise::multiply(X, (*FaceValue::create(p.V))({valuewise::divide(a - r, volume), X}));
            const LimitedFluxes f = (*t.limiter)(a, low, F, component(dt, 0), carried ? FluxCarrier{X, {}} : FluxCarrier{}, w, reference);
            const auto op = ComposedOperator::create((*ExteriorDerivative::create(p.W))(f.flux) + f.walls, {a, X, r, dt}, "transport");
            EXPECT_EQ(ir::lower(*op, false).opaque_steps(), 0) << op->explain();
            Form x_of = p.X.copy();
            test::detail::give_exterior_values(x_of, 0.4);
            MultiForm x(op->domains()), v(op->domains()), u(op->ranges()), y(op->ranges());
            x[0] = p.alpha.copy();
            x[1] = x_of.copy();
            x[2] = t.s.ref.copy();
            x[3] = t.step.copy();
            for (std::size_t i = 0; i < 3; ++i) {
                v[i] = test::random_form(op->domains()->component(i));
                test::detail::give_exterior_values(v[i], 0.5 + 0.3 * i);
            }
            v[3] = t.step.copy();
            u[0] = test::random_form(p.V);
            op->apply(x, y);
            const auto J = op->jacobian(x, Linearization::Piecewise);
            MultiForm Jv(op->ranges()), Jt(op->domains());
            J->apply(v, Jv);
            std::vector<Real> q;
            Real h = first_step;
            for (int k = 0; k < 4; ++k, h /= 2) {
                MultiForm z = x.copy(), e(op->ranges());
                for (std::size_t i = 0; i < 4; ++i) z[i] = moved(x[i], h, v[i]);
                op->apply(z, e);
                e.axpy(-1, y);
                e.axpy(-h, Jv);
                q.push_back(e.norm2());
            }
            test::detail::expect_quadratic(q, round_off * y.norm2(), "Taylor");
            J->apply_transpose(u, Jt);
            const Real left = test::dot(Jv[0], u[0]);
            Real right = 0, size = std::abs(left);
            for (std::size_t i = 0; i < 4; ++i) {
                const Real part = i < 3 ? test::detail::full_dot(v[i], Jt[i]) : test::dot(v[i], Jt[i]);
                right += part;
                size += std::abs(part);
            }
            EXPECT_NEAR(left, right, 1e-11 * size);
        }
}

TEST(CutCellReferences, TheIntervalsAreThoseOfTheExtrusion)
{
    // On whole cells the clip of the flux of the unlimited product with a reference is what the kernel of the extrusion
    // gives with a limiter that reads the reference, for the ratios and for nonnegative densities.
    for (int n : {1, 2, 3}) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const auto M = test::make_manifold(n, n == 1 ? 16 : 8, true, twisted_dual(), 1, PETSC_COMM_WORLD, 3);
        const auto V = M->space(n, Orientation::Twisted), W = M->space(n - 1, Orientation::Twisted);
        const Form volume = V->from_function(wave(1, 0), FieldKind::Components), X = test::random_form(W);
        const auto density = [&](Real c, Real s) { return valuewise::multiply(shifted(test::random_form(V), c, s), volume); };
        const Form rho = density(1, 0.3), rref = density(1, 0.3), ref = density(1, 0.4), a = density(0.5, 0.5);
        const Expr x = Expr::parameter(X, "X"), y = Expr::argument(V, "a");
        const auto weno = scheme(Reconstruction::WENO);
        const auto value = [&](const Expr& e) {
            Form F = W->zeros();
            ComposedOperator::create(e, {y})->apply(a, F);
            return F;
        };
        const ReferenceState ratio{&ref, ReferenceFace::Centered, &rref};
        const Expr F = (*InteriorProduct::create(W, V, weno, MixingRatio{&rho}, ratio))(x, y),
                   G = (*InteriorProduct::create(W, V, weno))(x, Expr::parameter(rho, "rho"));
        RatioLimitedFluxOptions r = ratio_bounds_of(0.0);
        const Form want = (*InteriorProduct::create(W, V, weno, MixingRatio{&rho, 0.0}, ratio))(X, a);
        EXPECT_LT(distance(value((*RatioLimitedFlux::create(V, r))(y, F, {G, Expr::parameter(rho, "rho")})), want), 1e-12 * want.norm_max());
        EXPECT_GT(distance(value(F), want), 1e-3 * want.norm_max());

        const Real kappa = 1.5;
        r.bounds = RatioBounds::Global;
        r.band = kappa - 1;
        const Expr H = (*InteriorProduct::create(W, V, weno, ReferenceState{&ref}))(x, y);
        const Form kept = (*InteriorProduct::create(W, V, positive(Reconstruction::WENO, false, kappa), ReferenceState{&ref}))(X, a);
        EXPECT_LT(distance(value((*RatioLimitedFlux::create(V, r))(y, H, {x, {}})), kept), 1e-12 * kept.norm_max());
        EXPECT_GT(distance(value(H), kept), 1e-3 * kept.norm_max());
    }
}

TEST(CutCellReferences, SuppliedFacesOfTheCenteredScheme)
{
    // The centered face values, supplied, give the operator that takes them itself: alone and under every limit (in 3D
    // alone and with a bounded carrier).
    for (const Grid& g : all_grids())
        for (bool open : {false, true}) {
            SCOPED_TRACE(describe(g) + (open ? " open" : " closed"));
            const Stratified s(g, open);
            const auto& [V, W, volume, rho, X, alpha] = s.p;
            const Form faces = centered_quotient(W, s.ref, volume, true);
            Form rref = plus(volume, 0.5, rho);
            if (!open) rref.clear_exterior_values();
            const Form ratios = centered_quotient(W, s.ref, rref, g.mapped);
            const auto weno = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped);
            const auto same = [&](const std::shared_ptr<const InteriorScheme>& e, LieOptions o, const Form& values) {
                const Form want = (*LieDerivative::create(X, V, e, o))(alpha);
                o.reference.face = ReferenceFace::Supplied;
                o.reference.face_values = &values;
                EXPECT_LT(distance((*LieDerivative::create(X, V, e, o))(alpha), want), 1e-11 * want.norm_max()) << e->name();
            };
            LieOptions o = with_reference({&s.ref});
            same(weno, o, faces);
            const LieOptions ratio = with_reference({&s.ref, ReferenceFace::Centered, &rref});
            if (g.n == 3) {
                o = ratio;
                o.mixing_ratio = MixingRatio{&rho, 0};
                same(positive(Reconstruction::WENO, g.mapped), o, ratios);
                continue;
            }
            same(positive(Reconstruction::WENO, g.mapped), o, faces);
            const auto limiter = LimitedFlux::create(V);
            const Form step = limiter->steps()->form(std::vector<Scalar>{0.02});
            o.flux_limiter = limiter;
            o.time_step = &step;
            same(weno, o, faces);
            o = ratio;
            for (Real lower : {-infinity, Real(0)}) {
                o.mixing_ratio = MixingRatio{&rho, lower};
                same(weno, o, ratios);
                same(of_velocity_order(weno, 4), o, ratios);
            }
            same(positive(Reconstruction::WENO, g.mapped), o, ratios);
            same(of_velocity_order(positive(Reconstruction::WENO, g.mapped), 4), o, ratios);
        }
}

TEST(CutCellReferences, TheReferenceMovesWithItsSuppliedFaces)
{
    // Whatever the face values are: at the reference the flux is each of them times the volume that crosses the face, or
    // the flux of the carrier, with the closure at the walls that goes with it.
    for (const Grid& g : all_grids())
        for (bool open : {false, true}) {
            SCOPED_TRACE(describe(g) + (open ? " open" : " closed"));
            const Stratified s(g, open);
            const auto& [V, W, volume, rho, X, alpha] = s.p;
            const Form faces = shifted(test::random_form(W), 1, 0.4);
            const auto weno = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped),
                       centered = scheme(Reconstruction::Centered, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped);
            LieOptions o = with_reference({&s.ref, ReferenceFace::Supplied, nullptr, &faces});
            const Form crossing = (*InteriorProduct::create(W, V, centered))(X, volume);
            Form want = closed_transport(X, s.ref, valuewise::multiply(faces, crossing));
            EXPECT_LT(distance(g, (*LieDerivative::create(X, V, weno, o))(s.ref), want), 1e-11 * want.norm_max());
            const auto limiter = LimitedFlux::create(V);
            const Form step = limiter->steps()->form(std::vector<Scalar>{0.02});
            o.flux_limiter = limiter;
            o.time_step = &step;
            EXPECT_LT(distance(g, (*LieDerivative::create(X, V, weno, o))(s.ref), want), 1e-11 * want.norm_max());

            // The reference ratio of a carrier other than the one that moves.
            Form rref = plus(volume, 0.5, rho);
            if (!open) rref.clear_exterior_values();
            Form carrier = patchy(s.p), rest = valuewise::multiply(valuewise::divide(s.ref, rref), carrier);
            if (open) {
                carrier.clear_data();
                carrier.add_data(1, rref);
                rest.clear_data();
                rest.add_data(1, s.ref);
            }
            const auto global = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Global, g.mapped);
            for (bool bounded : {false, true})
                for (int q : {2, 4}) {
                    ExtrusionOptions e = dynamic_cast<const ExtrusionScheme&>(*global).options();
                    e.velocity_order = q;
                    if (bounded) e.bound = FaceBound::Positive;
                    const auto sch = ExtrusionScheme::create(e);
                    o = with_reference({&s.ref, ReferenceFace::Supplied, &rref, &faces});
                    // Out of reach: a lower bound m also keeps a ratio r from leaving with more than 2 r - m, and an
                    // extrapolated outflow of the carrier near zero makes that ratio large.
                    o.mixing_ratio = MixingRatio{&carrier, bounded ? Real(-1e12) : -infinity};
                    want = closed_transport(X, rest, valuewise::multiply(faces, (*InteriorProduct::create(W, V, sch))(X, carrier)));
                    EXPECT_LT(distance(g, (*LieDerivative::create(X, V, sch, o))(rest), want), 1e-11 * want.norm_max()) << bounded << q;
                }
        }
}

TEST(CutCellReferences, TheCarriersBoundIsThatOfTheExtrusion)
{
    // On whole cells, with a carrier that has nearly empty ones: the ratio of the kernel, whose carrier FaceBound::Positive
    // bounds, for centered and supplied face ratios.
    for (int n : {1, 2, 3}) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const auto M = test::make_manifold(n, n == 1 ? 16 : 8, true, twisted_dual(), 1, PETSC_COMM_WORLD, 3);
        const auto V = M->space(n, Orientation::Twisted), W = M->space(n - 1, Orientation::Twisted);
        const Form volume = V->from_function(wave(1, 0), FieldKind::Components), X = test::random_form(W);
        const Problem p{V, W, volume.copy(), volume.copy(), X.copy(), volume.copy()};
        const Form rho = patchy(p), rref = valuewise::multiply(shifted(test::random_form(V), 1, 0.3), volume),
                   ref = valuewise::multiply(shifted(test::random_form(V), 1, 0.4), volume),
                   a = valuewise::multiply(shifted(test::random_form(V), 0.5, 0.5), rho),
                   faces = shifted(test::random_form(W), 1, 0.3);
        const Expr x = Expr::parameter(X, "X"), y = Expr::argument(V, "a"), mu = Expr::parameter(rho, "rho");
        const auto bounded = positive(Reconstruction::WENO, false, 1.5), weno = scheme(Reconstruction::WENO);
        const Form G = (*InteriorProduct::create(W, V, weno))(X, rho);
        EXPECT_GT(distance((*InteriorProduct::create(W, V, bounded))(X, rho), G), 1e-2 * G.norm_max());
        for (bool supplied : {false, true}) {
            const ReferenceState r{&ref, supplied ? ReferenceFace::Supplied : ReferenceFace::Centered, &rref, supplied ? &faces : nullptr};
            const MixingRatio m{&rho, 0.0};
            const Form want = (*InteriorProduct::create(W, V, bounded, m, r))(X, a);
            const Expr F = detail::ratio_limited_fluxes(x, y, mu, m, bounded, nullptr, false, r).flux;
            Form got = W->zeros();
            ComposedOperator::create(F, {y})->apply(a, got);
            EXPECT_LT(distance(got, want), 1e-12 * want.norm_max()) << supplied;
        }
    }
}

TEST(CutCellReferences, BoundedCarriersKeepTheRatiosInTheirRange)
{
    // The carrier's face values stay nonnegative beside nearly empty cells, and the ratios to it in their range.
    for (const Grid& g : all_grids())
        for (bool open : {false, true}) {
            SCOPED_TRACE(describe(g) + (open ? " open" : " closed"));
            Real unlimited = 0;
            for (int draw = 0; draw < 6 && unlimited <= 1e-3; ++draw) {
                Problem p = setup(g, true);
                Form rref = plus(p.volume, 0.5, p.rho), rho = patchy(p), ref = valuewise::multiply(shifted(test::random_form(p.V), 1, 0.3), p.volume);
                rho.clear_data();
                Form alpha = valuewise::multiply(shifted(test::random_form(p.V), 1, 0.5), rho);
                if (open) {
                    ref.clear_data();
                    ref.set_exterior_values(wave(1.1, 0.1), FieldKind::Components);
                    rho.set_exterior_values(wave(1, 0.2), FieldKind::Components);
                    alpha.set_exterior_values(wave(1, 0.8), FieldKind::Components);
                } else {
                    for (Form* f : {&rref, &ref}) f->clear_exterior_values();
                }
                p.rho = std::move(rho);
                p.alpha = std::move(alpha);
                const auto bounded = positive(Reconstruction::WENO, g.mapped);
                const Carrier c = carry(p, true, bounded);
                const Real dt = 0.5 / c.outflow;
                LieOptions o = with_reference({&ref, ReferenceFace::Centered, &rref});
                o.mixing_ratio = MixingRatio{&p.rho, 0.0};
                EXPECT_LT(violation_of_step(p, c, *LieDerivative::create(p.X, p.V, bounded, o), dt), 1e-11);
                o.mixing_ratio.lower = -infinity;
                unlimited = violation_of_step(p, c, *LieDerivative::create(p.X, p.V, scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped), o), dt);
            }
            EXPECT_GT(unlimited, 1e-3);
        }
}

TEST(CutCellReferences, LimitersAreStencilStatements)
{
    // The transport and its tangent are generated loops throughout.
    for (int n : {1, 2, 3})
        for (Kind k : {Kind::Ratio, Kind::Positive, Kind::Step, Kind::Volume, Kind::Carrier, Kind::Faces}) {
            const Transport t({n, AxisLayout::UniformPrimal, false}, k, true, 3);
            const auto L = t.lie();
            SCOPED_TRACE(std::to_string(n) + "D " + L->name());
            EXPECT_EQ(ir::lower(L->composed(), false).opaque_steps(), 0) << L->composed().explain();
            if (n == 3) continue; // derivative graphs of 3D limiters are long
            const auto tangent = L->composed().tangent_operator({}, Linearization::Piecewise);
            EXPECT_EQ(ir::lower(*tangent, false).opaque_steps(), 0) << tangent->explain();
        }
}

TEST(CutCellReferences, InteriorProductsGiveTheFluxesInside)
{
    // With closed walls the derivative of the limited flux is L_X alpha; open walls add what passes them.
    for (const Grid& g : all_grids())
        for (Kind k : {Kind::Ratio, Kind::Positive, Kind::Volume, Kind::Carrier, Kind::Faces})
            for (bool open : {false, true}) {
                const Transport t(g, k, open, 3);
                const auto ik = t.product();
                SCOPED_TRACE(describe(g) + (open ? " open " : " closed ") + ik->name());
                const Form L = (*t.lie())(t.s.p.alpha), D = (*ExteriorDerivative::create(t.s.p.W))((*ik)(t.s.p.X, t.s.p.alpha));
                if (open) EXPECT_GT(distance(L, D), 1e-3 * L.norm_max());
                else EXPECT_LT(distance(L, D), 1e-11 * L.norm_max());
            }
}

TEST(CutCellReferences, InteriorProductDerivatives)
{
    for (const Grid& g : {Grid{1, AxisLayout::UniformPrimal, false}, Grid{2, AxisLayout::UniformPrimal, true, true}})
        for (Kind k : {Kind::Ratio, Kind::Positive, Kind::Volume}) {
            const Transport t(g, k);
            const auto ik = t.product();
            SCOPED_TRACE(describe(g) + " " + ik->name());
            EXPECT_NE(ik->name().find("reference"), std::string::npos);
            EXPECT_FALSE(ik->is_linear_in_right());
            EXPECT_FALSE(ik->has_exact_jacobian_right());
            EXPECT_TRUE(ik->has_piecewise_jacobian_right());
            EXPECT_TRUE(ik->has_piecewise_jacobian_left());
            EXPECT_THROW((void)ik->fix_left(t.s.p.X), TypeError);
            EXPECT_THROW((void)ik->frozen_extrusion(), TypeError);
            if (k == Kind::Ratio) // its carrier is held
                EXPECT_THROW((void)ik->with_carrier(Expr::argument(t.s.p.W, "X"), Expr::argument(t.s.p.V, "a"), Expr::argument(t.s.p.V, "m")), TypeError);
            test::check_bilinear_contract(ik, t.s.p.X, t.s.p.alpha, "limited product with a reference");
        }
}

TEST(CutCellReferences, Refusals)
{
    const Transport t({2, AxisLayout::UniformPrimal, false}, Kind::Step);
    const Problem& p = t.s.p;
    const auto refuse = [&](const std::shared_ptr<const InteriorScheme>& s, const LieOptions& o) {
        EXPECT_THROW((void)LieDerivative::create(p.X, p.V, s, o), TypeError);
        EXPECT_THROW((void)InteriorProduct::create(p.W, p.V, s, o.mixing_ratio, o.reference), TypeError);
    };
    const auto weno = scheme(Reconstruction::WENO);
    ExtrusionOptions bounded = dynamic_cast<const ExtrusionScheme&>(*weno).options();
    LieOptions o = with_reference({&t.s.ref});
    bounded.bound = FaceBound::SmoothExtrema; // (Monotone: tests/test_zero_form_bounds.cpp)
    refuse(ExtrusionScheme::create(bounded), o);
    o.mixing_ratio = MixingRatio::volume(0.0);
    EXPECT_NO_THROW((void)LieDerivative::create(p.X, p.V, weno, o));
    o.reference.carrier = &t.rref; // the volume form bounds the density itself
    refuse(weno, o);
    o.reference.carrier = nullptr;
    o.mixing_ratio = MixingRatio{&p.rho, 0.0};
    refuse(weno, o); // needs a ratio reference
    o.reference.carrier = &t.rref;
    bounded.bound = FaceBound::Positive;
    EXPECT_NO_THROW((void)LieDerivative::create(p.X, p.V, ExtrusionScheme::create(bounded), o));
    o.mixing_ratio.lower = -infinity;
    refuse(ExtrusionScheme::create(bounded), o); // the carrier's bound goes with bounds of the ratio
    refuse(weno, with_reference({&t.s.ref, ReferenceFace::Supplied})); // no face values
    o.mixing_ratio.lower = 0;
    const auto vectors = p.V->manifold().space(0, Orientation::Straight, Bundle::tangent(2));
    EXPECT_THROW((void)InteriorProduct::create(vectors, p.V, weno, o.mixing_ratio, o.reference), TypeError);

    // The limiter: the reference with its walls exactly where the density has them.
    const Expr a = Expr::argument(p.V, "alpha"), X = Expr::argument(p.W, "X"), F = Expr::argument(p.W, "F"),
               dt = Expr::argument(t.limiter->steps(), "dt");
    const auto walls = WallFlux::create(p.V);
    const WallFluxes w = walls->fluxes(X, a, F);
    const FluxReference bare{a, F}, whole = walls->reference(X, a, bare, w);
    EXPECT_THROW((void)(*t.limiter)(a, F, F, component(dt, 0), FluxCarrier{}, w, bare), TypeError);
    EXPECT_THROW((void)(*t.limiter)(a, F, F, component(dt, 0), FluxCarrier{}, whole), TypeError);
    EXPECT_NO_THROW((void)(*t.limiter)(a, F, F, component(dt, 0), FluxCarrier{}, w, whole));
    EXPECT_THROW((void)walls->reference(X, a, {a, {}}, w), TypeError);
    EXPECT_THROW((void)walls->reference(X, a, bare, WallFluxes{}), TypeError);
}
