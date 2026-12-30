// Block stencils of the extrusion interior product (ExtrusionStencil::Block):
// the least-squares tables, the orders on periodic grids, walls with inflow
// data and mapped geometries, the frozen linearizations and the errors.
#include <random>

#include "mapped_common.hpp"
#include "stag/block_tables.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};
using Rep = VectorRepresentation;
const Rep reps[] = {Rep::Flux, Rep::Vector};

// The orientation of the forms on the primal complex under m.
Orientation primal(const GridMapping& m)
{
    return m == GridMapping::straight_on_primal() ? Orientation::Straight : Orientation::Twisted;
}

std::shared_ptr<const ExtrusionScheme> block(Reconstruction r, int velocity_order = 2,
                                              ExtrusionStencil stencil = ExtrusionStencil::Block)
{
    ExtrusionScheme::Options o;
    o.reconstruction = r;
    o.velocity_order = velocity_order;
    o.stencil = stencil;
    return ExtrusionScheme::create(o);
}

SpacePtr vector_space(const std::shared_ptr<const DiscreteManifold>& M, Rep r)
{
    const int n = M->dimension();
    return r == Rep::Flux ? M->space(n - 1, Orientation::Twisted)
                          : M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
}

Form velocity(const SpacePtr& XS, const test::VectorField& U, Rep r)
{
    const int n = XS->manifold().dimension();
    return XS->from_vector_field(test::vector_of(U, n), r == Rep::Flux ? FieldKind::NMinusOneForm : FieldKind::Components,
                                 {6});
}

// Relative max-norm error of i_X alpha (or, with lie, of L_X alpha through
// LieDerivative) on M against the de Rham maps of the exact fields. On a
// grid with walls the exterior values of X and alpha hold the exact fields.
Real error(const std::shared_ptr<const DiscreteManifold>& M, int k, Rep rep,
           const std::shared_ptr<const ExtrusionScheme>& s, bool lie, bool walls)
{
    const int n = M->dimension();
    const auto U = test::smooth_velocity();
    const test::TrigForm w{n, k};
    const auto XS = vector_space(M, rep);
    const auto V = M->space(k, Orientation::Straight);
    Form X = velocity(XS, U, rep);
    Form a = test::from_components(V, w.value(), {6});
    if (walls) {
        X.set_exterior_values(test::vector_of(U, n),
                              rep == Rep::Flux ? FieldKind::NMinusOneForm : FieldKind::Components, {6});
        a.set_exterior_values(w.value(), test::components_kind(*V), {6});
    }
    if (!lie) {
        const auto ip = InteriorProduct::create(XS, V, s);
        const Form got = (*ip)(X, a);
        const Form want = test::from_components(ip->range(), test::interior_of(U, w.value(), n, k), {6});
        return test::diff_max(got, want) / want.norm_max();
    }
    Form got = V->zeros();
    LieDerivative::create(X, V, s)->apply(a, got);
    Form want = V->zeros();
    if (k >= 1) {
        const auto ip = InteriorProduct::create(XS, V, s);
        const Form t = test::from_components(ip->range(), test::interior_of(U, w.value(), n, k), {6});
        want.axpy(1, (*ExteriorDerivative::create(ip->range()))(t));
    }
    if (k < n) want.axpy(1, test::from_components(V, test::interior_of(U, w.derivative(), n, k + 1), {6}));
    return test::diff_max(got, want) / want.norm_max();
}

} // namespace

// The coefficients of the block polynomial of level l from its cell data (axis 0 fastest over the offsets s_a - l ..
// s_a + l), through the fits along each axis (AxisFit) as the statements of the blocks add them up: the projection
// onto the products of total degree <= 2l, corrected to match the cell C, in the monomials t.exps.
std::vector<Real> block_fit(const detail::BlockTables& t, unsigned mask, int l, const int* s, const std::vector<Real>& data)
{
    const int w = 2 * l + 1, D = 2 * l;
    int size = 1, centre = 0;
    std::vector<detail::AxisFit> fit;
    for (int a = 0, f = 1; a < t.n; ++a, f *= w) {
        fit.push_back(detail::make_axis_fit(l, s[a], (mask >> a) & 1u));
        size *= w;
        centre += (l - s[a]) * f;
    }
    auto at = [&](int q, int a) {
        for (int b = 0; b < a; ++b) q /= w;
        return static_cast<std::size_t>(q % w);
    };
    std::vector<Real> u(static_cast<std::size_t>(size), 0), phi(u);
    Real uC = 0, norm = 0;
    for (int i = 0; i < size; ++i) {
        int degree = 0;
        for (int a = 0; a < t.n; ++a) degree += static_cast<int>(at(i, a));
        if (degree > D) continue;
        Real c = 1, sum = 0;
        for (int a = 0; a < t.n; ++a) c *= fit[a].centre[at(i, a)];
        for (int q = 0; q < size; ++q) {
            Real p = data[q];
            for (int a = 0; a < t.n; ++a) p *= fit[a].at[at(i, a) * w + at(q, a)];
            sum += p;
        }
        u[i] = sum;
        phi[i] = c;
        uC += c * sum;
        norm += c * c;
    }
    for (int i = 0; i < size; ++i) u[i] += phi[i] * (data[centre] - uC) / norm;
    std::vector<Real> c(static_cast<std::size_t>(t.ncoef[l]), 0);
    for (int m = 0; m < t.ncoef[l]; ++m)
        for (int i = 0; i < size; ++i) {
            Real p = u[i];
            for (int a = 0; a < t.n; ++a) p *= fit[a].monomial[static_cast<std::size_t>(t.exps[m][a] * w) + at(i, a)];
            c[m] += p;
        }
    return c;
}

TEST(BlockTables, OneDimensionalWeightsAreTheClassicalOnes)
{
    // Face value at x = 1/2 of the cell averages: (-1, 5, 2) / 6 and (2, -13, 47, 27, -3) / 60.
    const auto t = detail::make_block_tables(1, 2);
    const int s0[1] = {0};
    const Real want3[3] = {-1.0 / 6, 5.0 / 6, 2.0 / 6};
    const Real want5[5] = {2.0 / 60, -13.0 / 60, 47.0 / 60, 27.0 / 60, -3.0 / 60};
    for (int l = 1; l <= 2; ++l)
        for (int q = 0; q < 2 * l + 1; ++q) {
            std::vector<Real> unit(static_cast<std::size_t>(2 * l + 1), 0);
            unit[q] = 1;
            const auto c = block_fit(t, 1u, l, s0, unit);
            Real f = 0;
            for (int i = 0; i < t.ncoef[l]; ++i) f += std::pow(0.5, t.exps[i][0]) * c[i];
            EXPECT_NEAR(f, l == 1 ? want3[q] : want5[q], 1e-13) << "level " << l << " cell " << q;
        }
}

TEST(BlockTables, ReproducePolynomialsOnShiftedBlocks)
{
    // The least-squares fit recovers every polynomial of its degree from
    // its cell data, for every averaged mask and every wall shift.
    std::mt19937 gen(7);
    std::uniform_real_distribution<Real> u(-1, 1);
    for (int n = 1; n <= 3; ++n) {
        const auto t = detail::make_block_tables(n, 2);
        for (unsigned mask = 0; mask < (1u << n); ++mask)
            for (int l = 1; l <= 2; ++l) {
                const int w = 2 * l + 1;
                int cells = 1;
                for (int a = 0; a < n; ++a) cells *= w;
                for (int trial = 0; trial < 6; ++trial) {
                    int s[3] = {0, 0, 0};
                    for (int a = 0; a < n; ++a) s[a] = static_cast<int>(gen() % w) - l;
                    std::vector<Real> c(t.ncoef[l]);
                    for (auto& x : c) x = u(gen);
                    // Cell data of the polynomial: exact averages along the masked axes.
                    std::vector<Real> data(cells);
                    for (int q = 0; q < cells; ++q) {
                        int o[3] = {0, 0, 0}, rest = q;
                        for (int a = 0; a < n; ++a) {
                            o[a] = s[a] - l + rest % w;
                            rest /= w;
                        }
                        Real v = 0;
                        for (int i = 0; i < t.ncoef[l]; ++i) {
                            Real m = 1;
                            for (int a = 0; a < n; ++a) {
                                const int e = t.exps[i][a];
                                m *= ((mask >> a) & 1u)
                                         ? (std::pow(o[a] + 0.5, e + 1) - std::pow(o[a] - 0.5, e + 1)) / (e + 1)
                                         : std::pow(Real(o[a]), e);
                            }
                            v += c[i] * m;
                        }
                        data[q] = v;
                    }
                    const auto got = block_fit(t, mask, l, s, data);
                    for (int i = 0; i < t.ncoef[l]; ++i)
                        EXPECT_NEAR(got[i], c[i], 1e-10) << n << "D mask " << mask << " level " << l;
                }
            }
    }
}

TEST(BlockTables, IndicatorMatricesAreSemidefinite)
{
    std::mt19937 gen(3);
    std::uniform_real_distribution<Real> u(-1, 1);
    for (int n = 1; n <= 3; ++n) {
        const auto t = detail::make_block_tables(n, 2);
        for (int l = 1; l <= 2; ++l) {
            const int m = t.ncoef[l];
            const Real* H = t.indicator[l].data();
            // beta(x_0) = int 1 = 1; constants are smooth.
            EXPECT_NEAR(H[1 * m + 1], 1, 1e-14);
            EXPECT_NEAR(H[0], 0, 1e-14);
            for (int trial = 0; trial < 5; ++trial) {
                std::vector<Real> p(m);
                for (auto& x : p) x = u(gen);
                Real b = 0;
                for (int i = 0; i < m; ++i)
                    for (int j = 0; j < m; ++j) b += p[i] * H[i * m + j] * p[j];
                EXPECT_GE(b, -1e-12);
            }
        }
    }
}

TEST(BlockStencils, ConvergeOnPeriodicGrids)
{
    // Velocity order 6 lets the reconstruction set the order: centered
    // (q_2 from both sides) and WENO3 third order or better, WENO5 fifth
    // (4.4-4.5 from 12 to 24 cells in 3D, still approaching).
    struct Case {
        Reconstruction r;
        Real min_rate;
    };
    const Case cases[] = {{Reconstruction::Centered, 2.7}, {Reconstruction::Upwind, 0.9},
                          {Reconstruction::WENO3, 2.6}, {Reconstruction::WENO5, 4.5}};
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : cases)
            for (Rep rep : reps)
                for (int k = 1; k <= n; ++k) {
                    if (n == 3 && rep == Rep::Vector) continue;
                    const auto s = block(c.r, 6);
                    const PetscInt N = n == 1 ? 32 : n == 2 ? 16 : 12;
                    Real e[2];
                    for (int g = 0; g < 2; ++g) {
                        const auto M = test::make_manifold(n, N << g, true, GridMapping::straight_on_primal(), 1,
                                                           PETSC_COMM_WORLD, s->stencil_width());
                        e[g] = error(M, k, rep, s, false, false);
                    }
                    const Real min_rate = n == 3 && c.r == Reconstruction::WENO5 ? Real(4.2) : c.min_rate;
                    EXPECT_GT(std::log2(e[0] / e[1]), min_rate)
                        << n << "D k=" << k << " " << s->name() << " errors " << e[0] << " " << e[1];
                }
}

TEST(BlockStencils, InflowDataAtWalls)
{
    // Open box with uniform primal cells: the blocks read the exterior
    // values upstream of each face (inflow data) and shift inward
    // elsewhere. The Lie derivative stays above third order in 2D for WENO5
    // (the pencils reach about 2 here).
    for (int k = 0; k <= 2; ++k)
        for (Rep rep : reps) {
            const auto s = block(Reconstruction::WENO5, 6);
            Real e[2];
            for (int g = 0; g < 2; ++g) {
                const auto M = test::make_box_manifold(2, {PetscInt(32) << g, PetscInt(32) << g, 1}, {1, 1, 1},
                                                       {false, false, false}, GridMapping::straight_on_primal(),
                                                       s->stencil_width() + 1);
                e[g] = error(M, k, rep, s, true, true);
            }
            EXPECT_GT(std::log2(e[0] / e[1]), 2.5) << "k=" << k << " errors " << e[0] << " " << e[1];
        }
}

TEST(BlockStencils, MappedGeometries)
{
    // On the sine-perturbed map and its cubic CG interpolant the blocks run
    // on the reference grid like the pencils: WENO5 above fourth order (3.9 from 16 to 32 cells).
    namespace mp = test::mapped;
    const mp::Perturbed P{2, Real(0.1)};
    for (bool poly : {false, true})
        for (int k = 1; k <= 2; ++k) {
            const auto s = block(Reconstruction::WENO5, 6);
            Real e[2];
            for (int g = 0; g < 2; ++g) {
                const PetscInt N = PetscInt(32) << g;
                const auto M = poly ? mp::polynomial_manifold(2, {true, true, true}, P.map(), [](auto& o) { o.degree = 3; },
                                                              {N, N, N}, GridMapping::straight_on_primal(), s->stencil_width())
                                    : mp::analytic_manifold(2, {true, true, true}, [&](auto& o) {
                                          o.map = P.map();
                                          o.jacobian = P.jacobian();
                                      }, {N, N, N}, GridMapping::straight_on_primal(), s->stencil_width());
                e[g] = error(M, k, Rep::Flux, s, false, false);
            }
            EXPECT_GT(std::log2(e[0] / e[1]), 4.0) << (poly ? "polynomial" : "analytic") << " k=" << k << " errors "
                                                    << e[0] << " " << e[1];
        }
}

TEST(BlockStencils, FrozenLinearizationReproducesApply)
{
    // A(alpha) alpha = i_X alpha with the weights frozen at alpha, and the
    // centered and upwind blocks are linear in the form.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (Reconstruction r : {Reconstruction::Centered, Reconstruction::Upwind, Reconstruction::WENO3,
                                     Reconstruction::WENO5})
                for (ExtrusionStencil st : {ExtrusionStencil::Block, ExtrusionStencil::Directional}) {
                if (st == ExtrusionStencil::Directional && (n == 3 || r != Reconstruction::WENO5)) continue;
                const auto s = block(r, 4, st);
                // Directional WENO5 reads 5 cells deep: at least 5 cells per rank on 4 ranks.
                const PetscInt N = st == ExtrusionStencil::Directional ? (n == 1 ? 24 : 12) : (n == 1 ? 12 : 6);
                const auto M = test::make_manifold(n, N, periodic, GridMapping::straight_on_primal(), 1,
                                                   PETSC_COMM_WORLD, s->stencil_width());
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const Form X = test::random_form(XS);
                for (int k = 1; k <= n; ++k) {
                    const auto V = M->space(k, Orientation::Straight);
                    const Form a = test::random_form(V);
                    const auto ip = InteriorProduct::create(XS, V, s);
                    const Form want = (*ip)(X, a);
                    const Form got = (*ip->linearization(X, a))(a);
                    EXPECT_LT(test::diff_max(got, want), 1e-11 * (1 + want.norm_max()))
                        << n << "D k=" << k << (periodic ? " periodic " : " bounded ") << s->name();
                }
                }
}

TEST(BlockStencils, DirectionalConverges)
{
    // The Dumbser-Kaeser candidates: the central block dominates on smooth
    // data, so the orders are those of the central polynomial.
    struct Case {
        Reconstruction r;
        Real min_rate;
    };
    for (const Case c : {Case{Reconstruction::WENO3, 2.6}, Case{Reconstruction::WENO5, 4.5}})
        for (int n = 1; n <= 2; ++n)
            for (int k = 1; k <= n; ++k) {
                const auto s = block(c.r, 6, ExtrusionStencil::Directional);
                const PetscInt N = n == 1 ? 32 : 16;
                Real e[2];
                for (int g = 0; g < 2; ++g) {
                    const auto M = test::make_manifold(n, N << g, true, GridMapping::straight_on_primal(), 1,
                                                       PETSC_COMM_WORLD, s->stencil_width());
                    e[g] = error(M, k, Rep::Flux, s, false, false);
                }
                EXPECT_GT(std::log2(e[0] / e[1]), c.min_rate)
                    << n << "D k=" << k << " " << s->name() << " errors " << e[0] << " " << e[1];
            }
    // Walls with inflow data.
    const auto s = block(Reconstruction::WENO5, 6, ExtrusionStencil::Directional);
    for (int k = 0; k <= 2; ++k) {
        Real e[2];
        for (int g = 0; g < 2; ++g) {
            const auto M = test::make_box_manifold(2, {PetscInt(32) << g, PetscInt(32) << g, 1}, {1, 1, 1},
                                                   {false, false, false}, GridMapping::straight_on_primal(),
                                                   s->stencil_width() + 1);
            e[g] = error(M, k, Rep::Flux, s, true, true);
        }
        EXPECT_GT(std::log2(e[0] / e[1]), 2.5) << "walls k=" << k << " errors " << e[0] << " " << e[1];
    }
}

TEST(BlockStencils, BoundedNearDiscontinuities)
{
    // A square of ones on zero, swept by a constant velocity: the WENO face
    // values stay close to [0, 1] (the upwind ones are exactly in it), for
    // pencils, blocks and directional blocks.
    for (ExtrusionStencil st : {ExtrusionStencil::Pencil, ExtrusionStencil::Block, ExtrusionStencil::Directional})
        for (Reconstruction r : {Reconstruction::WENO3, Reconstruction::WENO5}) {
            const auto s = block(r, 2, st);
            const auto M = test::make_manifold(2, 32, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                                               s->stencil_width());
            const auto XS = M->space(1, Orientation::Twisted);
            const Form X = XS->from_vector_field(
                [](std::span<const Real>, std::span<Real> v) {
                    v[0] = 1;
                    v[1] = 0.5;
                },
                FieldKind::NMinusOneForm, {2});
            const auto V = M->space(2, Orientation::Straight);
            const Form a = V->from_function(
                [](std::span<const Real> x, std::span<Real> v) {
                    v[0] = (x[0] > 0.3 && x[0] < 0.7 && x[1] > 0.25 && x[1] < 0.65) ? 1 : 0;
                },
                FieldKind::Components, {2});
            const Form up = (*InteriorProduct::create(XS, V, ExtrusionScheme::upwind()))(X, a);
            const Form got = (*InteriorProduct::create(XS, V, s))(X, a);
            const Real top = up.norm_max();
            EXPECT_LT(got.norm_max(), Real(1.1) * top) << s->name();
            PetscReal lo;
            VecMin(got.global_vec(), nullptr, &lo);
            PetscReal ulo;
            VecMin(up.global_vec(), nullptr, &ulo);
            EXPECT_GT(lo, ulo - Real(0.1) * top) << s->name();
        }
}

TEST(BlockStencils, Validation)
{
    ExtrusionScheme::Options o;
    o.stencil = ExtrusionStencil::Block;
    o.reconstruction = Reconstruction::WENO5;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno5-block");
    EXPECT_EQ(ExtrusionScheme::create(o)->stencil_width(), 3);
    o.reconstruction = Reconstruction::WENO3;
    EXPECT_EQ(ExtrusionScheme::create(o)->stencil_width(), 2);
    o.stencil = ExtrusionStencil::Directional;
    EXPECT_EQ(ExtrusionScheme::create(o)->stencil_width(), 3);
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno3-directional");
    o.reconstruction = Reconstruction::WENO5;
    EXPECT_EQ(ExtrusionScheme::create(o)->stencil_width(), 5);
    o.reconstruction = Reconstruction::WENO3;
    o.stencil = ExtrusionStencil::Block;
    // Face bounds and smooth switches build on blocks.
    o.bound = FaceBound::Positive;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno3-positive-block");
    o.bound = FaceBound::None;
    o.upwind_switch = UpwindSwitch::Tanh;
    o.switch_width = 1;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno3-tanh-block");
    o.upwind_switch = UpwindSwitch::Sign;
    const auto s = ExtrusionScheme::create(o);
    for (const auto& m : mappings) {
        // Dual-hosted forms on a grid with walls, irregular layouts, too few cells.
        const auto M = test::make_manifold(2, 6, false, m, 1, PETSC_COMM_WORLD, 3);
        const auto XS = M->space(1, Orientation::Twisted);
        for (Orientation or_ : {Orientation::Straight, Orientation::Twisted}) {
            const auto V = M->space(1, or_);
            if (V->cells().complex == Complex::Dual)
                EXPECT_THROW((void)InteriorProduct::create(XS, V, s), TypeError);
            else
                EXPECT_NO_THROW((void)InteriorProduct::create(XS, V, s));
        }
        for (auto layout : {test::AxisLayout::UniformDual, test::AxisLayout::ShiftedBoth}) {
            const auto Mi = test::make_manifold(2, 8, false, m, 1, PETSC_COMM_WORLD, 3, layout);
            EXPECT_THROW((void)InteriorProduct::create(Mi->space(1, Orientation::Twisted), Mi->space(1, primal(m)), s),
                         TypeError);
        }
    }
    const auto small = test::make_manifold(1, 4, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_SELF, 3);
    o.reconstruction = Reconstruction::WENO5;
    EXPECT_THROW((void)InteriorProduct::create(small->space(0, Orientation::Twisted),
                                               small->space(1, Orientation::Straight), ExtrusionScheme::create(o)),
                 TypeError);
    // Mixing ratios.
    const auto M = test::make_manifold(2, 6, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto V = M->space(2, Orientation::Twisted);
    const Form rho = V->zeros();
    EXPECT_NO_THROW((void)InteriorProduct::create(M->space(1, Orientation::Twisted), V, s, MixingRatio{&rho}));
}
