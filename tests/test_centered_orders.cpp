// Centered reconstructions of order 4 and 6 (ExtrusionOptions::centered_order):
// the face weights on uniform cells, the order on smooth periodic data and
// with walls (every bounded layout), bilinearity, and validation.
#include "common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

// i_X alpha against the de Rham map of the exact interior product, relative to its max norm.
Real interior_error(int n, int k, PetscInt N, bool periodic, test::AxisLayout layout, int order)
{
    const auto M =
        test::make_manifold(n, N, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 4, layout);
    const auto XS = M->space(n - 1, Orientation::Twisted);
    const test::VectorField U = test::smooth_velocity();
    Form X = XS->from_vector_field(test::vector_of(U, n), FieldKind::NMinusOneForm, {6});
    if (!periodic) X.set_exterior_values(test::vector_of(U, n), FieldKind::NMinusOneForm, {6});
    const auto V = M->space(k, Orientation::Straight);
    const test::TrigForm w{n, k};
    Form a = test::from_components(V, w.value(), {6});
    if (!periodic) a.set_exterior_values(w.value(), test::components_kind(*V), {6});
    const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::centered(order, order));
    const Form got = (*ip)(X, a);
    const Form want = test::from_components(ip->range(), test::interior_of(U, w.value(), n, k), {6});
    return test::diff_max(got, want) / want.norm_max();
}

} // namespace

TEST(CenteredOrders, UniformWeights)
{
    // 1D periodic, unit velocity: the face value of a cell-average
    // sequence is (-1, 7, 7, -1) / 12 and (1, -8, 37, 37, -8, 1) / 60 of it.
    const PetscInt N = 16;
    const auto M = test::make_manifold(1, N, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto XS = M->space(0, Orientation::Twisted);
    const auto V = M->space(1, Orientation::Straight);
    const test::VectorField u = [](std::span<const Real>, Real* v) { v[0] = 1; };
    const Form X = XS->from_vector_field(test::vector_of(u, 1), FieldKind::NMinusOneForm);
    const Form a = test::random_form(V);
    // Gather the global vectors on every rank (cell i holds h a_i, face i lies left of cell i).
    auto gather = [](const Form& f) {
        Vec all;
        VecScatter sc;
        VecScatterCreateToAll(f.global_vec(), &sc, &all);
        VecScatterBegin(sc, f.global_vec(), all, INSERT_VALUES, SCATTER_FORWARD);
        VecScatterEnd(sc, f.global_vec(), all, INSERT_VALUES, SCATTER_FORWARD);
        PetscInt n;
        VecGetSize(all, &n);
        const PetscScalar* p;
        VecGetArrayRead(all, &p);
        std::vector<Real> v(p, p + n);
        VecRestoreArrayRead(all, &p);
        VecScatterDestroy(&sc);
        VecDestroy(&all);
        return v;
    };
    const std::vector<Real> c = gather(a);
    const Real h = 1.0 / N;
    for (int order : {4, 6}) {
        const std::vector<Real> f = gather((*InteriorProduct::create(XS, V, ExtrusionScheme::centered(2, order)))(X, a));
        const std::vector<Real> w4 = {-1.0 / 12, 7.0 / 12, 7.0 / 12, -1.0 / 12};
        const std::vector<Real> w6 = {1.0 / 60, -8.0 / 60, 37.0 / 60, 37.0 / 60, -8.0 / 60, 1.0 / 60};
        const std::vector<Real>& wt = order == 4 ? w4 : w6;
        const int r = order / 2;
        Real err = 0;
        for (PetscInt i = 0; i < N; ++i) {
            // Face i lies between cells i - 1 and i: the stencil starts r cells left of it.
            Real want = 0;
            for (int q = 0; q < order; ++q) want += wt[q] * c[(i - r + q + N) % N] / h;
            err = std::max(err, std::abs(f[i] - want));
        }
        EXPECT_LT(err, 1e-12) << "order " << order;
    }
}

TEST(CenteredOrders, ConvergePeriodic)
{
    // Smooth periodic data, 1D and 2D, every degree k >= 1, with the
    // velocity interpolation of the same order.
    for (int n = 1; n <= 2; ++n)
        for (int k = 1; k <= n; ++k)
            for (int order : {4, 6}) {
                const PetscInt N0 = n == 1 ? 32 : 16;
                const Real e0 = interior_error(n, k, N0, true, test::AxisLayout::UniformPrimal, order);
                const Real e1 = interior_error(n, k, 2 * N0, true, test::AxisLayout::UniformPrimal, order);
                const Real rate = std::log2(e0 / e1);
                PetscPrintf(PETSC_COMM_WORLD, "centered%d periodic %dD k=%d: %.3e %.3e rate %.2f\n", order, n, k,
                            double(e0), double(e1), double(rate));
                EXPECT_GT(rate, order - 0.4) << n << "D k=" << k << " order " << order << ": " << e0 << " -> " << e1;
            }
}

TEST(CenteredOrders, ConvergeWithWalls)
{
    // Every bounded layout: within two cells of a wall the order drops to
    // the average of two cells, so the max-norm rate there is at least that
    // of order 2 (with exterior data), and above it inside.
    for (test::AxisLayout layout : test::bounded_layouts)
        for (int order : {4, 6}) {
            const Real e0 = interior_error(1, 1, 32, false, layout, order);
            const Real e1 = interior_error(1, 1, 64, false, layout, order);
            const Real rate = std::log2(e0 / e1);
            PetscPrintf(PETSC_COMM_WORLD, "centered%d walls %s: %.3e %.3e rate %.2f\n", order,
                        test::layout_label(layout).c_str(), double(e0), double(e1), double(rate));
            EXPECT_GT(rate, 1.8) << test::layout_label(layout) << " order " << order << ": " << e0 << " -> " << e1;
        }
}

TEST(CenteredOrders, Validation)
{
    const auto c4 = ExtrusionScheme::centered(2, 4), c6 = ExtrusionScheme::centered(6, 6);
    EXPECT_EQ(c4->name(), "extrusion-centered4");
    EXPECT_EQ(c6->name(), "extrusion-centered6-u6");
    EXPECT_EQ(ExtrusionScheme::centered()->name(), "extrusion-centered");
    EXPECT_EQ(c4->stencil_width(), 2);
    EXPECT_EQ(ExtrusionScheme::centered(2, 6)->stencil_width(), 3);
    EXPECT_EQ(c6->stencil_width(), 4); // the velocity interpolation of order 6 and its product correction
    EXPECT_TRUE(c4->is_bilinear());
    EXPECT_THROW(ExtrusionScheme::centered(2, 3), Error);
    ExtrusionScheme::Options o;
    o.reconstruction = Reconstruction::WENO5;
    o.centered_order = 4;
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.reconstruction = Reconstruction::Centered;
    o.stencil = ExtrusionStencil::Block;
    EXPECT_THROW(ExtrusionScheme::create(o), TypeError);
    // The topology must hold the stencil.
    const auto M = test::make_manifold(1, 16, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 2);
    const auto XS = M->space(0, Orientation::Twisted);
    const auto V = M->space(1, Orientation::Straight);
    EXPECT_NO_THROW((void)InteriorProduct::create(XS, V, c4));
    EXPECT_THROW((void)InteriorProduct::create(XS, V, ExtrusionScheme::centered(2, 6)), TypeError);
}
