#include "common.hpp"
#include "operator_contract.hpp"

#include "declib/stag/detail/layout.hpp"

using namespace declib;

namespace {

void expect_agree(const OpPtr& A, const char* what)
{
    const Form x = test::random_form(A->domain());
    const Form y = (*A)(x);
    Form ya = A->range()->zeros(), ys = A->range()->zeros();
    Mat M = A->assemble(), S = A->shell();
    MatMult(M, x.global_vec(), ya.global_vec());
    MatMult(S, x.global_vec(), ys.global_vec());
    const Real scale = std::max<Real>(1, y.norm_max());
    EXPECT_LT(test::diff_max(y, ya), 1e-12 * scale) << what;
    EXPECT_LT(test::diff_max(y, ys), 1e-12 * scale) << what;

    // Euclidean transpose: <A x, z> = <x, A^T z>.
    const Form z = test::random_form(A->range());
    Form t = A->domain()->zeros();
    A->apply_transpose(z, t);
    EXPECT_NEAR(test::dot(y, z), test::dot(x, t), 1e-10 * scale * x.norm2() * z.norm2()) << what;
    MatDestroy(&M);
    MatDestroy(&S);
}

} // namespace

TEST(Operators, CompositesAgree)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                for (int k = 0; k <= n; ++k) {
                    const auto V = M->space(k, Orientation::Straight);
                    expect_agree(hodge_laplacian(V), "hodge_laplacian");
                    if (k > 0) expect_agree(codifferential(V), "codifferential");
                }
            }
}

TEST(Operators, BoundaryProjection)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
            const auto M = test::make_manifold(n, 4, false, m);
            const Orientation primal = m == GridMapping::straight_on_primal() ? Orientation::Straight : Orientation::Twisted;
            for (int k = 0; k <= n; ++k) {
                const auto V = M->space(k, primal);
                const std::vector<BoundaryRegion> low{BoundaryRegion::face(0, Side::Low)};
                const OpPtr P = boundary_projection(V, low);
                EXPECT_TRUE(P->is_diagonal());
                expect_agree(P, "boundary_projection");
                // P^2 = P, P is zero exactly on the boundary dofs and the identity elsewhere.
                const Form x = test::random_form(V);
                const Form px = (*P)(x);
                EXPECT_LT(test::diff_max((*P)(px), px), 1e-15);
                Form t = x.copy();
                t.axpy(-1, px);
                IS is = V->boundary_indices(low[0]);
                PetscInt nb;
                ISGetSize(is, &nb);
                Form mask = V->zeros();
                VecISSet(mask.global_vec(), is, 1);
                ISDestroy(&is);
                Form outside = t.copy();
                VecPointwiseMult(outside.global_vec(), outside.global_vec(), mask.global_vec());
                EXPECT_LT(test::diff_max(outside, t), 1e-15) << "P changes a dof off the boundary";
                EXPECT_EQ(nb == 0, t.norm_max() == 0);
                expect_agree(boundary_projection(V, {}), "boundary_projection (no regions)");
                // With essential conditions the Hodge Laplacian composes the projection.
                const auto Ve = V->with_essential({EssentialCondition{BoundaryRegion::all(), {}}});
                expect_agree(hodge_laplacian(Ve), "hodge_laplacian (essential)");
            }
            EXPECT_THROW((void)boundary_projection(M->space(0, opposite(primal)), {BoundaryRegion::all()}), TypeError);
        }
}

TEST(Operators, Algebra)
{
    const auto M = test::make_manifold(2, 5, false);
    const auto V = M->space(1, Orientation::Straight);
    const OpPtr L = hodge_laplacian(V);
    const OpPtr I = identity(V);
    const Form x = test::random_form(V);

    Form lhs = (*(L + I))(x);
    Form rhs = (*L)(x);
    rhs.axpy(1, x);
    EXPECT_LT(test::diff_max(lhs, rhs), 1e-12);

    lhs = (*(L - 2.0 * I))(x);
    rhs = (*L)(x);
    rhs.axpy(-2, x);
    EXPECT_LT(test::diff_max(lhs, rhs), 1e-12);

    expect_agree(L + I, "sum");
    expect_agree(3.0 * L, "scaled");
    expect_agree(transpose(L), "transpose");
    expect_agree(I, "identity");

    const OpPtr d = ExteriorDerivative::create(M->space(0, Orientation::Straight));
    EXPECT_THROW((void)(d * d), TypeError);
    EXPECT_THROW((void)(L + d), TypeError);
}

TEST(Operators, KrylovInverse)
{
    const auto M = test::make_manifold(2, 8, false);
    const auto V = M->space(1, Orientation::Straight);
    const OpPtr A = hodge_laplacian(V) + identity(V);
    const OpPtr Ainv = inverse(A, KSPOptions{"", 1e-12, nullptr});
    const Form b = test::random_form(V);
    const Form x = (*Ainv)(b);
    EXPECT_LT(test::diff_max((*A)(x), b), 1e-8 * b.norm_max());

    // Matrix-free operator with an assembled preconditioner.
    const OpPtr Ainv2 = inverse(A, KSPOptions{"", 1e-12, A});
    EXPECT_LT(test::diff_max((*Ainv2)(b), x), 1e-8 * x.norm_max());
    EXPECT_THROW((void)Ainv->assemble(), Error);
}

TEST(Operators, GenericPairingAdjoint)
{
    for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
        const auto M = test::make_manifold(2, 4, false, m);
        const auto V = M->space(1, Orientation::Straight);
        const OpPtr A = hodge_laplacian(V);
        const OpPtr Ad = A->pairing_adjoint();
        const auto P = TopologicalPairing::create(V);
        const Form x = test::random_form(V);
        const Form b = test::random_form(P->right());
        EXPECT_NEAR((*P)((*A)(x), b), (*P)(x, (*Ad)(b)), 1e-9 * (*A)(x).norm2() * b.norm2());
    }
}

// The same problem on one rank and distributed gives the same numbers.
TEST(Operators, IndependentOfDecomposition)
{
    for (int n = 2; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto Mw = test::make_manifold(n, 6, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD);
            const auto Ms = test::make_manifold(n, 6, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_SELF);
            for (int k = 0; k <= n; ++k) {
                const test::TrigForm w{n, k};
                Real norms[2];
                int i = 0;
                for (const auto& M : {Mw, Ms}) {
                    const auto V = M->space(k, Orientation::Straight);
                    const Form x = test::from_components(V, w.value());
                    norms[i++] = (*hodge_laplacian(V))(x).norm2();
                }
                EXPECT_NEAR(norms[0], norms[1], 1e-12 * norms[1]) << "n=" << n << " k=" << k;
            }
        }
}



TEST(Operators, OwnedLayoutMatchesTheGlobalVector)
{
    // The stencil kernels write the owned part of a global vector directly:
    // the position that OwnedLayout and owned_slots() give every owned cell
    // is the one of DMStag's local-to-global mapping, and every owned entry
    // is the position of one cell.
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                for (int k = 0; k <= n; ++k)
                    for (auto o : {Orientation::Straight, Orientation::Twisted})
                        for (const Bundle& bundle : {Bundle::scalar(), Bundle::trivial(2)}) {
                            const auto V = M->space(k, o, bundle);
                            DM dm = V->dm();
                            const Form f = V->zeros();
                            PetscInt start, end;
                            VecGetOwnershipRange(f.global_vec(), &start, &end);
                            ISLocalToGlobalMapping map;
                            DMGetLocalToGlobalMapping(dm, &map);
                            const auto ll = stag::detail::local_layout(dm);
                            const auto ol = stag::detail::owned_layout(dm);
                            const auto slots = stag::detail::slots_of(dm, n);
                            std::vector<int> hits(static_cast<std::size_t>(end - start), 0);
                            PetscInt wrong = 0;
                            for (unsigned axes = 0; axes < (1u << n); ++axes) {
                                const int si = stag::detail::stratum_index(axes, n);
                                if (slots.s[si][0] < 0) continue;
                                const auto os = stag::detail::owned_slots(dm, n, si);
                                const auto box = stag::detail::owned_cells(dm, axes);
                                for (int c = 0; c < bundle.rank(); ++c)
                                    for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
                                        for (int j = box.lo[1]; j < box.hi[1]; ++j)
                                            for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                                                PetscInt l = ll.index(i, j, kk, slots.s[si][c]), g = -1;
                                                ISLocalToGlobalMappingApply(map, 1, &l, &g);
                                                const int slot = os.s[ol.extra(i, j, kk)][c];
                                                const PetscInt mine = start + ol.element(i, j, kk) + slot;
                                                if (slot < 0 || mine != g || mine < start || mine >= end) {
                                                    ++wrong;
                                                    continue;
                                                }
                                                ++hits[static_cast<std::size_t>(mine - start)];
                                            }
                            }
                            EXPECT_EQ(wrong, 0) << "n " << n << ", k " << k << ", " << (periodic ? "periodic" : "bounded");
                            EXPECT_TRUE(std::all_of(hits.begin(), hits.end(), [](int h) { return h == 1; }))
                                << "n " << n << ", k " << k << ", " << (periodic ? "periodic" : "bounded");
                        }
            }
}

TEST(Operators, CompositesStartEveryApplicationFromNewTemporaries)
{
    // Compositions and sums keep their temporaries between applications. An
    // application must not depend on the ones before it: no values, natural
    // data or exterior values of an earlier argument or covector stay in a
    // temporary. An operator that was used gives what a new one gives.
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                for (int k = 0; k <= n; ++k)
                    for (auto o : {Orientation::Straight, Orientation::Twisted}) {
                        const auto V = M->space(k, o);
                        std::vector<std::function<OpPtr()>> makers{[&] { return hodge_laplacian(V); }};
                        if (k > 0) makers.push_back([&] { return codifferential(V); });
                        if (k < n)
                            makers.push_back([&] {
                                const OpPtr d = ExteriorDerivative::create(V);
                                return Scalar(2) * (codifferential(d->range()) * d) + Scalar(0.5) * identity(V);
                            });
                        for (const auto& make : makers) {
                            const OpPtr used = make(), fresh = make();
                            Form x1 = test::random_form(used->domain()), w1 = test::random_form(used->range());
                            test::detail::give_natural_data(x1, Real(0.3));
                            test::detail::give_natural_data(w1, Real(1.1));
                            if (used->reads_exterior_values()) test::detail::give_exterior_values(x1, Real(0.7));
                            Form y = used->range()->zeros(), z = used->domain()->zeros();
                            used->apply(x1, y);
                            used->apply_transpose(w1, z);
                            for (bool data : {false, true}) {
                                Form x2 = test::random_form(used->domain()), w2 = test::random_form(used->range());
                                if (data) {
                                    test::detail::give_natural_data(x2, Real(2.3));
                                    test::detail::give_natural_data(w2, Real(0.4));
                                }
                                Form ya = used->range()->zeros(), yb = used->range()->zeros();
                                used->apply(x2, ya);
                                fresh->apply(x2, yb);
                                EXPECT_LT(test::detail::full_norm(test::detail::full_diff(ya, yb)), 1e-13 * (1 + test::detail::full_norm(yb)))
                                    << used->name() << ", n " << n << ", k " << k;
                                Form za = used->domain()->zeros(), zb = used->domain()->zeros();
                                used->apply_transpose(w2, za);
                                fresh->apply_transpose(w2, zb);
                                EXPECT_LT(test::detail::full_norm(test::detail::full_diff(za, zb)), 1e-13 * (1 + test::detail::full_norm(zb)))
                                    << used->name() << " (transpose), n " << n << ", k " << k;
                            }
                        }
                    }
            }
}
