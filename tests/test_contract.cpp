// Every operator of the library against the capability contract of
// operator_contract.hpp: action, adjoint action, assembly, adjoint assembly,
// Jacobian and Jacobian adjoint.
#include "operator_contract.hpp"

using namespace declib;
using test::check_linear_contract;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};
const Orientation orientations[] = {Orientation::Straight, Orientation::Twisted};

Orientation primal_of(const GridMapping& m)
{
    return m == GridMapping::straight_on_primal() ? Orientation::Straight : Orientation::Twisted;
}

std::string label(int n, const GridMapping& m, bool periodic, const std::string& what)
{
    return std::to_string(n) + "D " + test::mapping_name(m) + (periodic ? " periodic " : " bounded ") + what;
}

std::string kname(const char* op, int k, Orientation o)
{
    return std::string(op) + std::to_string(k) + (o == Orientation::Straight ? " straight" : " twisted");
}

} // namespace

TEST(Contract, LinearOperators)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                for (int k = 0; k <= n; ++k)
                    for (Orientation o : orientations) {
                        const auto V = M->space(k, o);
                        const auto L = [&](const char* op) { return label(n, m, periodic, kname(op, k, o)); };
                        if (k < n) check_linear_contract(ExteriorDerivative::create(V), L("d"));
                        check_linear_contract(HodgeStar::create(V), L("star"));
                        check_linear_contract(mass(V), L("mass"));
                        check_linear_contract(hodge_laplacian(V), L("hodge_laplacian"));
                        if (k > 0) check_linear_contract(codifferential(V), L("codifferential"));
                        check_linear_contract(identity(V), L("identity"));
                        // The algebra.
                        const OpPtr S = HodgeStar::create(V);
                        const OpPtr Sd = HodgeStar::create(S->range());
                        check_linear_contract(Sd * S, L("star star"));
                        check_linear_contract(2.5 * S, L("scaled star"));
                        check_linear_contract(transpose(S), L("transpose star"));
                        check_linear_contract(S->pairing_adjoint(), L("star dagger"));
                        check_linear_contract(inverse(S), L("diagonal inverse"));
                        if (k < n) {
                            const OpPtr D = ExteriorDerivative::create(V);
                            check_linear_contract(D + D, L("d + d"));
                            check_linear_contract(D - 0.5 * D, L("d - d/2"));
                            check_linear_contract(transpose(D), L("transpose d"));
                            check_linear_contract(D->pairing_adjoint(), L("d dagger"));
                        }
                    }
                // Covariant d on a tangent bundle.
                for (int k = 0; k < n; ++k) {
                    const auto V = M->space(FormType{k, Orientation::Straight, Bundle::tangent(n)});
                    check_linear_contract(CovariantExteriorDerivative::create(V),
                                          label(n, m, periodic, "covariant d" + std::to_string(k)));
                }
                // Krylov inverse: matrix-free only.
                const auto V0 = M->space(0, primal_of(m));
                check_linear_contract(inverse(hodge_laplacian(V0) + identity(V0), {.rtol = 1e-13}),
                                      label(n, m, periodic, "Krylov inverse"),
                                      {.tol = 1e-8, .pairing = false, .assembled = false});
            }
}

TEST(Contract, BoundaryOperators)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings) {
            const auto M = test::make_manifold(n, 4, false, m);
            for (int k = 0; k < n; ++k) {
                const auto L = [&](const std::string& op) { return label(n, m, false, op + std::to_string(k)); };
                const auto V = M->space(k, primal_of(m));
                check_linear_contract(Trace::create(V), L("trace"));
                check_linear_contract(boundary_projection(V, {BoundaryRegion::face(0, Side::Low)}), L("projection"));
                for (Orientation o : orientations) {
                    const auto B = M->boundary_space(k, o);
                    check_linear_contract(BoundaryHodgeStar::create(B), L("boundary star"));
                    if (k <= n - 2) check_linear_contract(BoundaryExteriorDerivative::create(B), L("boundary d"));
                }
            }
        }
}

TEST(Contract, ProxyReconstruction)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                for (Orientation o : orientations) {
                    const auto L = [&](const std::string& op) { return label(n, m, periodic, op); };
                    // Proxies live in spaces without a pairing partner of the same layout.
                    const test::ContractOptions opt{.pairing = false};
                    check_linear_contract(ProxyReconstruction::create(M->space(0, o), FieldKind::Components), L("proxy 0"), opt);
                    check_linear_contract(ProxyReconstruction::create(M->space(1, o), FieldKind::OneForm), L("proxy 1"), opt);
                    check_linear_contract(ProxyReconstruction::create(M->space(1, o), FieldKind::OneForm, ProxyLocation::Vertices),
                                          L("proxy 1 vertices"), opt);
                }
            }
}

TEST(Contract, WedgeProducts)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, 4, periodic);
            for (int k = 0; k <= n; ++k)
                for (int l = 0; k + l <= n; ++l)
                    for (auto v : {CupProduct::Variant::Plain, CupProduct::Variant::Symmetrized}) {
                        const auto Vk = M->space(k, Orientation::Straight);
                        const auto Vl = M->space(l, Orientation::Straight);
                        const auto w = Wedge::create(Vk, Vl, CupProduct::create(v));
                        const Form a = test::random_form(Vk);
                        const Form b = test::random_form(Vl);
                        const std::string what = label(n, GridMapping::straight_on_primal(), periodic,
                                                       "wedge " + std::to_string(k) + "," + std::to_string(l));
                        check_linear_contract(w->fix_left(a), what + " fix_left");
                        check_linear_contract(w->fix_right(b), what + " fix_right");
                    }
        }
}

TEST(Contract, InteriorProducts)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                // At least 3 cells per rank on 4 ranks.
                const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 3);
                for (bool flux : {true, false}) {
                    const auto XS = flux ? M->space(n - 1, Orientation::Twisted)
                                         : M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
                    const Form X = test::random_form(XS);
                    for (int k = 1; k <= n; ++k)
                        for (Orientation o : orientations) {
                            const auto V = M->space(k, o);
                            const Form a = test::random_form(V);
                            const std::string base =
                                label(n, m, periodic, (flux ? "flux " : "vector ") + kname("i_X on ", k, o));
                            for (int vo : {2, 4}) {
                                const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::centered(vo));
                                check_linear_contract(ip->fix_left(X), base + " centered fix_left");
                                check_linear_contract(ip->fix_right(a), base + " centered fix_right");
                                const auto up = InteriorProduct::create(XS, V, ExtrusionScheme::upwind(vo));
                                check_linear_contract(up->fix_left(X), base + " upwind fix_left");
                            }
                            for (int order : {3, 5}) {
                                const auto weno = InteriorProduct::create(XS, V, ExtrusionScheme::weno(order));
                                check_linear_contract(weno->linearization(X, a),
                                                      base + " weno" + std::to_string(order) + " linearization");
                            }
                        }
                }
            }
}

TEST(Contract, NonlinearOperators)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 3);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const Form X = test::random_form(XS);
                for (int k = 0; k <= n; ++k)
                    for (auto scheme : {ExtrusionScheme::centered(), ExtrusionScheme::upwind(), ExtrusionScheme::weno(5)}) {
                        const auto V = M->space(k, Orientation::Straight);
                        const auto L = LieDerivative::create(X, V, scheme);
                        const Form a = test::random_form(V);
                        test::check_nonlinear_contract(*L, a, label(n, m, periodic, "Lie derivative k=" + std::to_string(k) + " " + scheme->name()));
                        EXPECT_EQ(L->has_exact_jacobian(), scheme->is_linear_in_form());
                    }
            }
}

TEST(Contract, MatrixFreeTransposesNeedNoAssembly)
{
    // The frozen wedge and interior product operators transpose without
    // assembling: their cached matrix stays empty, so a form change that
    // would make it stale is never seen by apply_transpose().
    const auto M = test::make_manifold(2, 6, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(1, Orientation::Straight);
    Form X = test::random_form(XS);
    const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::upwind());
    const OpPtr A = ip->fix_left(X);
    const Form w = test::random_form(A->range());
    Form z1 = V->zeros();
    A->apply_transpose(w, z1);
    X.scale(-1); // flips every upwind side
    Form z2 = V->zeros();
    A->apply_transpose(w, z2);
    Mat Am = A->assemble();
    Form z3 = V->zeros();
    MatMultTranspose(Am, w.global_vec(), z3.global_vec());
    EXPECT_LT(test::diff_max(z2, z3), 1e-12);
    EXPECT_GT(test::diff_max(z1, z2), 1e-3);
    MatDestroy(&Am);
}

TEST(Contract, AssembleIntoFollowsTheFrozenForm)
{
    const auto M = test::make_manifold(2, 6, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(1, Orientation::Straight);
    Form X = test::random_form(XS);
    const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::upwind());
    const OpPtr A = ExteriorDerivative::create(ip->range()) * ip->fix_left(X);
    Mat J = A->assemble();
    X.scale(-2); // new values and a different upwind pattern
    A->assemble_into(J);
    Mat fresh = A->assemble();
    EXPECT_LT(test::mat_diff_norm(J, fresh), 1e-12 * std::max<Real>(1, test::detail::mat_norm(fresh)));
    MatDestroy(&fresh);
    MatDestroy(&J);
}

TEST(Contract, IsIdentity)
{
    const auto M = test::make_manifold(2, 4, true);
    const auto V = M->space(1, Orientation::Straight);
    const OpPtr I = identity(V);
    EXPECT_TRUE(I->is_identity());
    EXPECT_TRUE((I * I)->is_identity());
    EXPECT_TRUE((1.0 * I)->is_identity());
    EXPECT_TRUE(transpose(I)->is_identity());
    EXPECT_FALSE((2.0 * I)->is_identity());
    EXPECT_FALSE(HodgeStar::create(V)->is_identity());
    EXPECT_FALSE(mass(V)->is_identity());
}

TEST(Forms, CopyBoundaryValuesFrom)
{
    for (int n = 1; n <= 3; ++n) {
        const auto M = test::make_manifold(n, 4, false);
        // Dual-hosted forms carry natural boundary data.
        const auto V = M->space(0, Orientation::Twisted);
        Form src = test::random_form(V);
        src.set_boundary_values(BoundaryRegion::face(0, Side::Low), [](auto x, auto v) {
            for (auto& c : v) c = 1 + x[0];
        });
        Form dst = test::random_form(V);
        const Form owned = dst.copy();
        dst.copy_boundary_values_from(src);
        EXPECT_TRUE(dst.has_boundary_values());
        EXPECT_EQ(test::diff_max(dst, owned), 0) << n << "D: owned values kept";
        EXPECT_EQ(test::diff_max(dst.boundary_values(), src.boundary_values()), 0) << n << "D: boundary data copied";
        // A view of a PETSc vector gets the data too, so operators see it.
        const OpPtr D = ExteriorDerivative::create(V);
        Form view = Form::view_of(V, dst.global_vec());
        EXPECT_FALSE(view.has_boundary_values());
        view.copy_boundary_values_from(src);
        EXPECT_LT(test::diff_max((*D)(view), (*D)(dst)), 1e-14) << n << "D";
        // No data on the source clears it.
        dst.copy_boundary_values_from(V->zeros());
        EXPECT_FALSE(dst.has_boundary_values());
        EXPECT_THROW(dst.copy_boundary_values_from(M->space(0, Orientation::Straight)->zeros()), TypeError);
    }
}
