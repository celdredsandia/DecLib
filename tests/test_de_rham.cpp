// The de Rham map of vector fields: 1-forms integrate the tangent component
// along edges, (n-1)-forms the normal component across faces, with the
// normal fixed by the outer orientation (nu ^ t = vol).
#include "common.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

// A constant vector field.
FormFunction constant(std::array<Real, 3> F)
{
    return [F](std::span<const Real> x, std::span<Scalar> o) {
        for (std::size_t b = 0; b < x.size(); ++b) o[b] = F[b];
    };
}

struct Stats {
    Real min, max, sum;
};

Stats stats(const Form& f)
{
    Stats s{};
    VecMin(f.global_vec(), nullptr, &s.min);
    VecMax(f.global_vec(), nullptr, &s.max);
    VecSum(f.global_vec(), &s.sum);
    return s;
}

} // namespace

TEST(DeRham, TangentAndNormalOfConstantFieldsIn2D)
{
    // On the periodic unit square with N cells, every edge (primal or dual)
    // has length h = 1/N. A 1-form integrates u . t: an x-edge holds u_x h,
    // a y-edge u_y h. A 1-form read as an (n-1)-form integrates u . nu with
    // nu the tangent turned clockwise: an x-edge holds -u_y h, a y-edge u_x h.
    const PetscInt N = 6;
    const Real h = 1.0 / N;
    for (const auto& m : mappings)
        for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
            const auto M = test::make_manifold(2, N, true, m);
            const auto V = M->space(1, o);
            const std::string what = std::string(test::mapping_name(m)) + " " + to_string(V->type());

            // u = (0, 1): tangent on y-edges only, normal -1 on x-edges only.
            const Stats t = stats(V->from_vector_field(constant({0, 1, 0}), FieldKind::OneForm));
            EXPECT_NEAR(t.min, 0, 1e-14) << what;
            EXPECT_NEAR(t.max, h, 1e-14) << what;
            EXPECT_NEAR(t.sum, N * N * h, 1e-12) << what;
            const Stats f = stats(V->from_vector_field(constant({0, 1, 0}), FieldKind::NMinusOneForm));
            EXPECT_NEAR(f.min, -h, 1e-14) << what;
            EXPECT_NEAR(f.max, 0, 1e-14) << what;
            EXPECT_NEAR(f.sum, -N * N * h, 1e-12) << what;

            // u = (1, 0): normal +1 on y-edges only.
            const Stats g = stats(V->from_vector_field(constant({1, 0, 0}), FieldKind::NMinusOneForm));
            EXPECT_NEAR(g.min, 0, 1e-14) << what;
            EXPECT_NEAR(g.max, h, 1e-14) << what;
        }
}

TEST(DeRham, NormalIsTheTangentTurnedClockwise)
{
    // u . nu = u . (R t) = (R^T u) . t with R the clockwise rotation, so the
    // flux of u equals the circulation of u turned counter-clockwise,
    // (-u_y, u_x), exactly, on both complexes and both orientations.
    const auto U = test::smooth_velocity();
    for (const auto& m : mappings)
        for (Orientation o : {Orientation::Straight, Orientation::Twisted})
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(2, 7, periodic, m);
                const auto V = M->space(1, o);
                const Form flux = V->from_vector_field(test::vector_of(U, 2), FieldKind::NMinusOneForm, {6});
                const Form circ = V->from_vector_field(
                    test::vector_of(
                        [U](std::span<const Real> x, Real* v) {
                            Real u[3];
                            U(x, u);
                            v[0] = -u[1];
                            v[1] = u[0];
                        },
                        2),
                    FieldKind::OneForm, {6});
                EXPECT_LT(test::diff_max(flux, circ), 1e-13)
                    << test::mapping_name(m) << " " << to_string(V->type()) << (periodic ? " periodic" : " bounded");
                // The (n-1)-form reading agrees with the dx-coefficients of i_u vol.
                const Form coeffs = V->from_function(test::flux_of(U, 2), FieldKind::OneForm, {6});
                EXPECT_LT(test::diff_max(flux, coeffs), 1e-13);
            }
}

TEST(DeRham, NormalsOfFacesIn3D)
{
    // Faces have area h^2; their normals follow the right-hand rule from the
    // sorted axes: xy-faces +z, xz-faces -y, yz-faces +x.
    const PetscInt N = 4;
    const Real a = 1.0 / (N * N);
    for (const auto& m : mappings)
        for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
            const auto M = test::make_manifold(3, N, true, m);
            const auto V = M->space(2, o);
            const Stats y = stats(V->from_vector_field(constant({0, 1, 0})));
            EXPECT_NEAR(y.min, -a, 1e-14);
            EXPECT_NEAR(y.max, 0, 1e-14);
            for (const auto& F : {std::array<Real, 3>{1, 0, 0}, std::array<Real, 3>{0, 0, 1}}) {
                const Stats s = stats(V->from_vector_field(constant(F)));
                EXPECT_NEAR(s.min, 0, 1e-14);
                EXPECT_NEAR(s.max, a, 1e-14);
            }
            // In 3D the inferred readings are 1-forms for degree 1, (n-1)-forms for degree 2.
            const auto U = test::smooth_velocity();
            EXPECT_LT(test::diff_max(V->from_vector_field(test::vector_of(U, 3), {6}),
                                     V->from_function(test::flux_of(U, 3), {6})),
                      1e-13);
            const auto V1 = M->space(1, o);
            EXPECT_LT(test::diff_max(V1->from_vector_field(test::vector_of(U, 3), {6}),
                                     V1->from_function(test::vector_of(U, 3), {6})),
                      1e-13);
        }
}

TEST(DeRham, VectorZeroForms)
{
    const auto M = test::make_manifold(2, 5, true);
    const auto V = M->space(FormType{0, Orientation::Straight, Bundle::tangent(2)});
    const auto U = test::smooth_velocity();
    EXPECT_LT(test::diff_max(V->from_vector_field(test::vector_of(U, 2)), V->from_function(test::vector_of(U, 2))),
              1e-14);
    EXPECT_THROW((void)V->from_vector_field(test::vector_of(U, 2), FieldKind::OneForm), TypeError);
}

TEST(DeRham, TwoDimensionalOneFormsMustSayWhichReading)
{
    const auto M = test::make_manifold(2, 4, false);
    const auto u = constant({1, 2, 0});
    for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
        const auto V = M->space(1, o);
        EXPECT_THROW((void)V->from_function(u), TypeError);
        EXPECT_THROW((void)V->from_function(u, FieldKind::Components), TypeError);
        EXPECT_THROW((void)V->from_vector_field(u), TypeError);
        EXPECT_THROW((void)V->from_vector_field(u, FieldKind::Components), TypeError);
        EXPECT_NO_THROW((void)V->from_function(u, FieldKind::OneForm));
        EXPECT_NO_THROW((void)V->from_function(u, FieldKind::NMinusOneForm));
    }
    // Essential conditions of a primal-hosted 1-form.
    const auto S = M->space(1, Orientation::Straight);
    EXPECT_THROW((void)S->with_essential({EssentialCondition{BoundaryRegion::all(), u}}), TypeError);
    EXPECT_NO_THROW((void)S->with_essential({EssentialCondition{BoundaryRegion::all(), u, FieldKind::NMinusOneForm}}));
    // Natural boundary data of a dual-hosted 1-form.
    Form a = M->space(1, Orientation::Twisted)->zeros();
    EXPECT_THROW(a.set_boundary_values(BoundaryRegion::all(), u), TypeError);
    EXPECT_NO_THROW(a.set_boundary_values(BoundaryRegion::all(), u, FieldKind::NMinusOneForm));
}

TEST(DeRham, ReadingsMustFitTheDegree)
{
    const auto M = test::make_manifold(3, 4, true);
    const auto u = constant({1, 2, 3});
    EXPECT_THROW((void)M->space(2, Orientation::Twisted)->from_function(u, FieldKind::OneForm), TypeError);
    EXPECT_THROW((void)M->space(1, Orientation::Straight)->from_function(u, FieldKind::NMinusOneForm), TypeError);
    EXPECT_THROW((void)M->space(0, Orientation::Straight)->from_vector_field(u), TypeError);
    EXPECT_THROW((void)M->space(3, Orientation::Straight)->from_vector_field(u), TypeError);
    // Components is fine away from 2D 1-forms.
    EXPECT_NO_THROW((void)M->space(1, Orientation::Straight)->from_function(u, FieldKind::Components));
}
