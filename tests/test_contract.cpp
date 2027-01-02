// Every operator of the library against the capability contract of
// operator_contract.hpp: action, adjoint action, assembly, adjoint assembly,
// Jacobian and Jacobian adjoint.
#include "mapped_common.hpp"
#include "operator_contract.hpp"
#include "recon_spec.hpp"
#include "stag/collocation_tables.hpp"
#include "stag/hodge_sbp_tables.hpp"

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
            for (const auto& [periodic, layout] : test::grid_kinds) {
                const auto M = test::make_manifold(n, 4, periodic, m, 1, PETSC_COMM_WORLD, 1, layout);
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
                    if (k == 0 && n >= 2) check_linear_contract(BoundaryMean::create(B), L("boundary mean"));
                }
            }
        }
}

TEST(Contract, ProxyReconstruction)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                const auto M = test::make_manifold(n, 4, periodic, m, 1, PETSC_COMM_WORLD, 1, layout);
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
    // The MGD reconstruction of order 4 (stencils past the ghost layers).
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const PetscInt N = n == 1 ? std::max(5, 2 * size) : 6;
                const auto M = test::make_manifold(n, N, periodic, m);
                for (Orientation o : orientations) {
                    const auto L = [&](const std::string& op) { return label(n, m, periodic, op); };
                    const test::ContractOptions opt{.pairing = false};
                    check_linear_contract(ProxyReconstruction::create(M->space(0, o), FieldKind::Components,
                                                                      ProxyLocation::Cells, 4),
                                          L("proxy4 0"), opt);
                    check_linear_contract(ProxyReconstruction::create(M->space(1, o), FieldKind::OneForm,
                                                                      ProxyLocation::Vertices, 4),
                                          L("proxy4 1 vertices"), opt);
                }
            }
}

TEST(Contract, WedgeProducts)
{
    // Straight forms on the primal complex, and on the dual one, where the
    // product reads and writes natural boundary data at walls.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                const auto M = test::make_manifold(n, 4, periodic, m, 1, PETSC_COMM_WORLD, 1, layout);
                for (int k = 0; k <= n; ++k)
                    for (int l = 0; k + l <= n; ++l)
                        for (auto v : {CupProduct::Variant::Plain, CupProduct::Variant::Symmetrized}) {
                            const auto Vk = M->space(k, Orientation::Straight);
                            const auto Vl = M->space(l, Orientation::Straight);
                            const auto w = Wedge::create(Vk, Vl, CupProduct::create(v));
                            const Form a = test::random_form(Vk);
                            const Form b = test::random_form(Vl);
                            const std::string what =
                                label(n, m, periodic, "wedge " + std::to_string(k) + "," + std::to_string(l));
                            test::check_bilinear_contract(w, a, b, what);
                            test::check_multi_contract(w->jacobian(a, b), what + " Jacobian");
                        }
            }
}

TEST(Contract, AdjointCupProducts)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                const auto M = test::make_manifold(n, 4, periodic, m, 1, PETSC_COMM_WORLD, 1, layout);
                for (int k = 0; k <= n; ++k)
                    for (int l = 0; k + l <= n; ++l)
                        for (bool twisted_first : {false, true}) {
                            auto Vk = M->space(k, Orientation::Straight);
                            auto Vl = M->space(l, Orientation::Twisted);
                            if (twisted_first) std::swap(Vk, Vl);
                            const auto w = Wedge::create(Vk, Vl, AdjointCup::create());
                            const Form a = test::random_form(Vk);
                            const Form b = test::random_form(Vl);
                            const std::string what =
                                label(n, m, periodic,
                                      std::string(twisted_first ? "twisted ^ straight " : "straight ^ twisted ") +
                                          std::to_string(k) + "," + std::to_string(l));
                            test::check_bilinear_contract(w, a, b, what);
                            test::check_multi_contract(w->jacobian(a, b), what + " Jacobian");
                        }
            }
}

TEST(Contract, WhitneyCupProducts)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                const auto M = test::make_manifold(n, 4, periodic, m, 1, PETSC_COMM_WORLD, 1, layout);
                for (int k = 0; k <= n; ++k)
                    for (int l = 0; k + l <= n; ++l) {
                        const auto Vk = M->space(k, Orientation::Twisted);
                        const auto Vl = M->space(l, Orientation::Twisted);
                        const auto w = Wedge::create(Vk, Vl, WhitneyCup::create());
                        const Form a = test::random_form(Vk);
                        const Form b = test::random_form(Vl);
                        const std::string what =
                            label(n, m, periodic, "whitney cup " + std::to_string(k) + "," + std::to_string(l));
                        test::check_bilinear_contract(w, a, b, what);
                        test::check_multi_contract(w->jacobian(a, b), what + " Jacobian");
                    }
            }
}

TEST(Contract, TriskOperators)
{
    for (const auto& m : mappings)
        for (const auto& [periodic, layout] : test::grid_kinds) {
            const auto M = test::make_manifold(2, 8, periodic, m, 1, PETSC_COMM_WORLD, 1, layout);
            const auto S1 = M->space(1, Orientation::Straight);
            const auto T1 = M->space(1, Orientation::Twisted);
            const auto T2 = M->space(2, Orientation::Twisted);
            for (TriskWeights w : {TriskWeights::Combinatorial, TriskWeights::Metric}) {
                const std::string ws = w == TriskWeights::Metric ? " metric" : " combinatorial";
                check_linear_contract(TriskR::create(T2, w), label(2, m, periodic, "trisk R" + ws));
                check_linear_contract(TriskW::create(T1, w), label(2, m, periodic, "trisk W" + ws));
                // Open faces on a bounded grid (both mappings; with
                // straight_on_primal the slot columns act on natural data only).
                if (!periodic)
                    check_linear_contract(TriskW::create(T1, w, {BoundaryRegion::face(0, Side::High)}),
                                          label(2, m, periodic, "trisk W open" + ws));
            }
            if (m == GridMapping::straight_on_primal()) {
                check_linear_contract(TriskHalfCellFlux::create(T2), label(2, m, periodic, "trisk half cells"));
                check_linear_contract(TriskHalfCellFlux::correction(T1), label(2, m, periodic, "trisk half cell correction"));
            }
            const Form u = test::random_form(S1);
            const Form y = test::random_form(T1);
            const Form h = test::random_form(T2);
            // Custom: a non-symmetric map W star next to the identity.
            PhiOptions custom(PhiScheme::Custom);
            custom.terms = {{0.5, nullptr}, {0.25, TriskW::create(T1) * HodgeStar::create(S1)}};
            const std::pair<PhiOptions, std::string> schemes[] = {{PhiScheme::Combinatorial, " combinatorial"},
                                                                  {PhiScheme::Metric, " metric"},
                                                                  {PhiScheme::Blended, " blended"},
                                                                  {PhiScheme::Hollingsworth, " hollingsworth"},
                                                                  {custom, " custom"}};
            for (const auto& [p, ps] : schemes) {
                const bool product = p.scheme != PhiScheme::Hollingsworth && p.scheme != PhiScheme::Custom;
                if (product) {
                    const auto Phi = TriskPhi::create(S1, p);
                    test::check_bilinear_contract(Phi, u, y, label(2, m, periodic, "trisk Phi" + ps));
                }
                for (bool galerkin : {false, true}) {
                    if (galerkin && p.scheme == PhiScheme::Hollingsworth) continue; // needs the diagonal star
                    const OpPtr star = galerkin ? OpPtr(HodgeStar::create(S1, HodgeOptions::galerkin())) : nullptr;
                    const std::string what = ps + (galerkin ? " galerkin star" : "");
                    test::check_nonlinear_contract(*KineticEnergy::create(S1, p, star), u,
                                                   label(2, m, periodic, "kinetic energy" + what));
                    const auto F = MassFlux::create(S1, p, star);
                    test::check_bilinear_contract(F, h, u, label(2, m, periodic, "mass flux" + what));
                    test::check_multi_contract(F->jacobian(h, u), label(2, m, periodic, "mass flux Jacobian" + what));
                }
            }
            // Q: stencil width 3 for WENO5.
            const auto M3 = test::make_manifold(2, 12, periodic, m, 1, PETSC_COMM_WORLD, 3, layout);
            const auto S1q = M3->space(1, Orientation::Straight);
            const auto T1q = M3->space(1, Orientation::Twisted);
            const auto T0q = M3->space(0, Orientation::Twisted);
            const Form vel = test::random_form(S1q);
            const Form q = test::random_form(T0q);
            const Form Fq = test::random_form(T1q);
            for (QWallRule r : {QWallRule::BoundaryData, QWallRule::LoopMean, QWallRule::Plain})
                for (QEdgeReconstruction e :
                     {QEdgeReconstruction::Centered, QEdgeReconstruction::Apvm, QEdgeReconstruction::Weno}) {
                    // Every edge reconstruction with the default rule, every rule with Centered.
                    if (r != QWallRule::BoundaryData && e != QEdgeReconstruction::Centered) continue;
                    TriskQOptions o;
                    o.wall_rule = r;
                    o.edge = e;
                    o.velocity = &vel;
                    const std::string what = std::string(r == QWallRule::BoundaryData ? " boundary-data"
                                                         : r == QWallRule::LoopMean   ? " loop-mean"
                                                                                       : " plain") +
                                             (e == QEdgeReconstruction::Centered ? " centered"
                                              : e == QEdgeReconstruction::Apvm   ? " apvm"
                                                                                 : " weno");
                    const auto Q = TriskQ::create(T1q, o);
                    test::check_bilinear_contract(Q, q, Fq, label(2, m, periodic, "trisk Q" + what));
                    check_linear_contract(Q->linearization(q, Fq), label(2, m, periodic, "trisk Q linearization" + what));
                    if (e != QEdgeReconstruction::Centered) {
                        TriskQOptions os = o;
                        os.weno_upwind = QWenoUpwind::Smooth;
                        check_linear_contract(TriskQ::create(T1q, os)->velocity_derivative(q, Fq),
                                              label(2, m, periodic, "trisk Q velocity derivative" + what));
                    }
                    if (e == QEdgeReconstruction::Weno)
                        check_linear_contract(Q->exact_jacobian_left(q, Fq),
                                              label(2, m, periodic, "trisk Q exact Jacobian in q" + what));
                    if (e != QEdgeReconstruction::Apvm)
                        test::check_multi_contract(Q->jacobian(q, Fq), label(2, m, periodic, "trisk Q Jacobian" + what));
                    if (e != QEdgeReconstruction::Centered)
                        test::check_multi_contract(Q->approximate_jacobian(q, Fq),
                                                   label(2, m, periodic, "trisk Q approximate Jacobian" + what));
                    // Open faces on a bounded grid (both mappings).
                    if (!periodic && r == QWallRule::BoundaryData) {
                        o.open = {BoundaryRegion::all()};
                        const auto Qo = TriskQ::create(T1q, o);
                        // The slot coefficients are the boundary data of q.
                        Form qb = q.copy();
                        test::detail::give_natural_data(qb, 0.4);
                        check_linear_contract(Qo->fix_left(qb), label(2, m, periodic, "trisk Q open fix_left" + what));
                        check_linear_contract(Qo->linearization(q, Fq),
                                              label(2, m, periodic, "trisk Q open linearization" + what));
                    }
                }
            // The mass flux ratio (depth upwinding) and its mass derivative.
            const auto T2q = M3->space(2, Orientation::Twisted);
            Form hq = trisk_cell_measures(T2q);
            {
                Form noise = test::random_form(T2q);
                VecPointwiseMult(noise.global_vec(), noise.global_vec(), hq.global_vec());
                hq.axpy(0.2, noise);
            }
            const Form Gq = test::random_form(T1q);
            for (DepthReconstruction rec :
                 {DepthReconstruction::Centered, DepthReconstruction::Upwind, DepthReconstruction::Weno}) {
                const std::string what = rec == DepthReconstruction::Centered ? " centered"
                                         : rec == DepthReconstruction::Upwind ? " upwind"
                                                                              : " weno";
                MassFluxRatioOptions o;
                o.reconstruction = rec;
                const auto r = MassFluxRatio::create(hq, Fq, o);
                check_linear_contract(r, label(2, m, periodic, "mass flux ratio" + what));
                check_linear_contract(r->pairing_adjoint(), label(2, m, periodic, "mass flux ratio (straight)" + what));
                check_linear_contract(r->mass_derivative(Gq), label(2, m, periodic, "mass flux ratio mass derivative" + what));
                const Form Gs = test::random_form(S1q);
                check_linear_contract(r->mass_derivative(Gs),
                                      label(2, m, periodic, "mass flux ratio mass derivative (straight)" + what));
                check_linear_contract(r->exact_mass_derivative(Gq),
                                      label(2, m, periodic, "mass flux ratio exact mass derivative" + what));
                check_linear_contract(r->exact_mass_derivative(Gs),
                                      label(2, m, periodic, "mass flux ratio exact mass derivative (straight)" + what));
                // The graph node, both parts: its derivatives in every input (the mass derivative with the WENO
                // weights differentiated).
                for (MassFluxRatioPart part : {MassFluxRatioPart::Flux, MassFluxRatioPart::Gradient}) {
                    const auto N = MassFluxRatio::node(T1q, o, part);
                    const std::vector<const Form*> x = {&hq, &Fq, part == MassFluxRatioPart::Flux ? &Gq : &Gs};
                    for (int k = 0; k < 3; ++k)
                        check_linear_contract(N->has_piecewise_derivative(k) ? N->piecewise_derivative(k, x)
                                                                             : N->approximate_derivative(k, x),
                                              label(2, m, periodic,
                                                    "mass flux ratio node" + what +
                                                        (part == MassFluxRatioPart::Flux ? " flux" : " gradient") +
                                                        " input " + std::to_string(k)));
                    test::check_second_derivatives(*N, x, label(2, m, periodic, "mass flux ratio node" + what));
                }
            }
            // The graph node of Q with the velocity as an input: its derivatives in every input (WENO edge
            // values: the exact derivative in q, the weights differentiated).
            for (QEdgeReconstruction e :
                 {QEdgeReconstruction::Centered, QEdgeReconstruction::Apvm, QEdgeReconstruction::Weno}) {
                TriskQOptions o;
                o.edge = e;
                const auto N = TriskQ::node(T1q, o);
                const std::vector<const Form*> x = {&q, &Fq, &vel};
                for (int k = 0; k < 3; ++k)
                    check_linear_contract(N->has_piecewise_derivative(k) ? N->piecewise_derivative(k, x)
                                                                         : N->approximate_derivative(k, x),
                                          label(2, m, periodic,
                                                std::string("trisk Q node") +
                                                    (e == QEdgeReconstruction::Centered ? " centered"
                                                     : e == QEdgeReconstruction::Apvm   ? " apvm"
                                                                                        : " weno") +
                                                    " input " + std::to_string(k)));
                test::check_second_derivatives(*N, x, label(2, m, periodic, "trisk Q node"));
            }
        }
}

TEST(Contract, TriskEdgeBounds)
{
    // MassFluxRatio and TriskQ with a bound of their edge values: the partial applications, the derivatives of the
    // nodes in every input (those of the active branch and those with the limiters frozen) and the second ones.
    for (const auto& m : mappings)
        for (const bool periodic : {true, false}) {
            const auto M = test::make_manifold(2, 12, periodic, m, 1, PETSC_COMM_WORLD, 3);
            const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
            const auto T0 = M->space(0, Orientation::Twisted), T2 = M->space(2, Orientation::Twisted);
            const Form q = test::random_form(T0), F = test::random_form(T1), vel = test::random_form(S1);
            const Form Gt = test::random_form(T1), Gs = test::random_form(S1);
            Form h = test::random_form(T2);
            VecAbs(h.global_vec());
            VecShift(h.global_vec(), 0.05);
            const auto nodes = [&](const NaryOperator& N, const std::vector<const Form*>& x, const std::string& what) {
                for (int k = 0; k < 3; ++k) {
                    check_linear_contract(N.piecewise_derivative(k, x), label(2, m, periodic, what + " input " + std::to_string(k)));
                    if (N.has_approximate_derivative(k))
                        check_linear_contract(N.approximate_derivative(k, x),
                                              label(2, m, periodic, what + " frozen, input " + std::to_string(k)));
                }
                test::check_second_derivatives(N, x, label(2, m, periodic, what));
            };
            EdgeBoundOptions local = EdgeBound::Local;
            local.neighbourhood = RatioNeighbourhood::Star;
            for (const EdgeBoundOptions& b : {EdgeBoundOptions(EdgeBound::Positive), local}) {
                const std::string what = b.bound == EdgeBound::Positive ? " positive" : " local";
                MassFluxRatioOptions r;
                r.reconstruction = DepthReconstruction::Weno;
                r.weno_order = 3; // smaller kernels; order 5 is in TriskBounds
                r.bound = b;
                const auto R = MassFluxRatio::create(h, F, r);
                check_linear_contract(R, label(2, m, periodic, "bounded mass flux ratio" + what));
                check_linear_contract(R->pairing_adjoint(), label(2, m, periodic, "bounded mass flux ratio (straight)" + what));
                nodes(*MassFluxRatio::node(T1, r, MassFluxRatioPart::Flux), {&h, &F, &Gt}, "bounded ratio node flux" + what);
                nodes(*MassFluxRatio::node(T1, r, MassFluxRatioPart::Gradient), {&h, &F, &Gs},
                      "bounded ratio node gradient" + what);
                TriskQOptions o;
                o.bound = b;
                o.flux = &F;
                o.velocity = &vel;
                o.weno_order = 3;
                for (QEdgeReconstruction e : {QEdgeReconstruction::Centered, QEdgeReconstruction::Weno}) {
                    o.edge = e;
                    o.weno_upwind = QWenoUpwind::Smooth;
                    const std::string which = what + (e == QEdgeReconstruction::Weno ? " weno" : " centered");
                    const auto Q = TriskQ::create(T1, o);
                    test::check_bilinear_contract(Q, q, F, label(2, m, periodic, "bounded trisk Q" + which));
                    check_linear_contract(Q->linearization(q, F), label(2, m, periodic, "bounded Q linearization" + which));
                    nodes(*TriskQ::node(T1, o), {&q, &F, &vel}, "bounded Q node" + which);
                }
            }
        }
}

TEST(Contract, TriskDepthCap)
{
    // TriskQ with its coefficients capped by the depth, on a layer whose depth varies by a factor of 1000: as
    // TriskEdgeBounds, for every wall rule, and the derivatives in the mass.
    for (const auto& m : mappings)
        for (const bool periodic : {true, false}) {
            const auto M = test::make_manifold(2, 12, periodic, m, 1, PETSC_COMM_WORLD, 3);
            const auto S1 = M->space(1, Orientation::Straight), T1 = M->space(1, Orientation::Twisted);
            const auto T0 = M->space(0, Orientation::Twisted), T2 = M->space(2, Orientation::Twisted);
            const Form q = test::random_form(T0), F = test::random_form(T1), vel = test::random_form(S1);
            Form h = test::random_form(T2);
            VecAbs(h.global_vec());
            VecPow(h.global_vec(), 4);
            VecShift(h.global_vec(), 1e-3);
            for (const QWallRule rule : {QWallRule::BoundaryData, QWallRule::LoopMean, QWallRule::Plain}) {
                if (periodic && rule != QWallRule::Plain) continue;
                for (const QEdgeReconstruction e : {QEdgeReconstruction::Centered, QEdgeReconstruction::Weno}) {
                    TriskQOptions o;
                    o.wall_rule = rule;
                    o.edge = e;
                    o.weno_order = 3;
                    o.weno_upwind = QWenoUpwind::Smooth;
                    o.velocity = &vel;
                    o.flux = &F;
                    o.mass = &h;
                    o.depth_ratio = 2;
                    if (rule == QWallRule::Plain && e == QEdgeReconstruction::Centered) o.bound = EdgeBound::Local;
                    const std::string what = " rule " + std::to_string(static_cast<int>(rule)) +
                                             (e == QEdgeReconstruction::Weno ? " weno" : " centered");
                    const auto Q = TriskQ::create(T1, o);
                    test::check_bilinear_contract(Q, q, F, label(2, m, periodic, "capped trisk Q" + what));
                    check_linear_contract(Q->linearization(q, F), label(2, m, periodic, "capped Q linearization" + what));
                    check_linear_contract(Q->mass_derivative(q, F), label(2, m, periodic, "capped Q mass derivative" + what));
                    const auto N = TriskQ::node(T1, o);
                    const std::vector<const Form*> x = {&q, &F, &vel, &h};
                    for (int k = 0; k < 4; ++k) {
                        check_linear_contract(N->piecewise_derivative(k, x),
                                              label(2, m, periodic, "capped Q node" + what + " input " + std::to_string(k)));
                        if (N->has_approximate_derivative(k))
                            check_linear_contract(N->approximate_derivative(k, x),
                                                  label(2, m, periodic, "capped Q node" + what + " frozen, input " + std::to_string(k)));
                    }
                    test::check_second_derivatives(*N, x, label(2, m, periodic, "capped Q node" + what));
                }
            }
        }
}

TEST(Contract, TriskClosureNodes)
{
    // The closures as graph nodes, with a closed box and with an open face: the derivatives in every input.
    for (const auto& m : mappings)
        for (const auto& [periodic, layout] : test::grid_kinds) {
            if (periodic) continue;
            const auto M = test::make_manifold(2, 8, periodic, m, 1, PETSC_COMM_WORLD, 1, layout);
            const auto S0 = M->space(0, Orientation::Straight);
            const auto S1 = M->space(1, Orientation::Straight);
            const auto T0 = M->space(0, Orientation::Twisted);
            const auto T1 = M->space(1, Orientation::Twisted);
            const Form u = test::random_form(S1), y = test::random_form(T1), B = test::random_form(S0);
            const Form qc = test::random_form(T0), qin = test::random_form(T0);
            const auto check_node = [&](const NaryPtr& N, const std::vector<const Form*>& x, const std::string& w) {
                for (int k = 0; k < N->num_inputs(); ++k)
                    check_linear_contract(N->has_piecewise_derivative(k) ? N->piecewise_derivative(k, x)
                                                                         : N->approximate_derivative(k, x),
                                          label(2, m, periodic, w + " input " + std::to_string(k)));
            };
            for (bool open : {false, true}) {
                std::vector<BoundaryRegion> faces;
                if (open) faces.push_back(BoundaryRegion::face(0, Side::High));
                const std::string os = open ? " open" : " closed";
                if (m == GridMapping::twisted_on_primal()) {
                    const auto c = TriskWallClosure::create(S1, nullptr, faces);
                    check_node(c->wall_bernoulli_node(), {&u, &B}, "wall Bernoulli node" + os);
                    check_node(c->radiation_bernoulli_node(1.3, 0.9), {&y, &B}, "radiation Bernoulli node" + os);
                    const auto Nt = c->circulation_tendency_node();
                    if (open)
                        check_node(Nt, {&u, &B, &qc, &y, &qin}, "circulation tendency node" + os);
                    else
                        check_node(Nt, {&u, &B}, "circulation tendency node" + os);
                } else if (open) {
                    const auto ob = TriskOpenBoundary::create(T1, faces);
                    check_node(ob->open_pv_node(), {&y, &qin, &qc}, "open PV node");
                    check_node(ob->radiation_flux_node(1.3, 0.9), {&B, &qc, &y}, "radiation flux node");
                }
            }
        }
}

// A test of `check(n, select)` for each number of dimensions n and, from 2D on, each kind of grid: the sweeps that
// compile the most kernels, hours as one test with a cold kernel cache. `select(periodic, layout)` picks the grids.
#define DECLIB_CONTRACT_PER_GRID(Name, check)                                                                          \
    TEST(Contract, Name##1D) { check(1, [](bool, stag::AxisLayout) { return true; }); }                                \
    DECLIB_CONTRACT_ON_GRIDS(Name##2D, check, 2)                                                                       \
    DECLIB_CONTRACT_ON_GRIDS(Name##3D, check, 3)
#define DECLIB_CONTRACT_ON_GRIDS(Name, check, n)                                                                       \
    TEST(Contract, Name##Periodic) { check(n, [](bool periodic, stag::AxisLayout) { return periodic; }); }             \
    DECLIB_CONTRACT_BOUNDED(Name, check, n, UniformPrimal)                                                             \
    DECLIB_CONTRACT_BOUNDED(Name, check, n, UniformDual)                                                               \
    DECLIB_CONTRACT_BOUNDED(Name, check, n, ShiftedDual)                                                               \
    DECLIB_CONTRACT_BOUNDED(Name, check, n, ShiftedBoth)
#define DECLIB_CONTRACT_BOUNDED(Name, check, n, kind)                                                                  \
    TEST(Contract, Name##Bounded##kind)                                                                                \
    {                                                                                                                  \
        check(n, [](bool periodic, stag::AxisLayout l) { return !periodic && l == stag::AxisLayout::kind; });          \
    }

namespace {
// `part`: one of the four pairs of a mapping and a kind of velocity (flux or vector field), or all of them (-1).
template <class Select>
void check_interior_products(int n, Select select, int part = -1)
{
    int pair = 0;
    for (const auto& m : mappings)
        for (const auto& [periodic, layout] : test::grid_kinds) {
            if (!select(periodic, layout)) continue;
            // At least 3 cells per rank on 4 ranks.
            const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 3, layout);
            for (bool flux : {true, false}) {
                if (part >= 0 && part != pair++) continue;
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
                            test::check_bilinear_contract(ip, X, a, base + " centered");
                            const auto up = InteriorProduct::create(XS, V, ExtrusionScheme::upwind(vo));
                            test::check_bilinear_contract(up, X, a, base + " upwind");
                        }
                        // Centered reconstructions of order 4 and 6 (velocity order 4: a stencil width of 3).
                        for (int co : {4, 6}) {
                            const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::centered(4, co));
                            test::check_bilinear_contract(ip, X, a, base + " centered" + std::to_string(co));
                        }
                        for (int order : {3, 5}) {
                            const auto weno = InteriorProduct::create(XS, V, ExtrusionScheme::weno(order));
                            check_linear_contract(weno->linearization(X, a),
                                                  base + " weno" + std::to_string(order) + " linearization");
                            // The Z-type weights have kinks that larger random steps straddle.
                            test::ContractOptions tz;
                            tz.taylor_step = 1e-4;
                            test::check_bilinear_contract(weno, X, a, base + " weno" + std::to_string(order), tz);
                        }
                        // A smooth upwind switch: the exact derivative in X (the switch at every target of
                        // the product correction of velocity order 4).
                        for (const char* spec : {"upwind", "weno:5:z:eps=1e-2"}) {
                            ExtrusionScheme::Options so;
                            test::apply_recon_spec(spec, so);
                            so.upwind_switch = UpwindSwitch::Tanh;
                            so.switch_width = 0.5;
                            so.velocity_order = 4;
                            test::ContractOptions tz;
                            tz.taylor_step = 1e-4;
                            test::check_bilinear_contract(InteriorProduct::create(XS, V, ExtrusionScheme::create(so)),
                                                          X, a, base + " tanh " + spec, tz);
                        }
                    }
            }
        }
}
} // namespace

TEST(Contract, InteriorProducts1D)
{
    check_interior_products(1, [](bool, stag::AxisLayout) { return true; });
}
DECLIB_CONTRACT_ON_GRIDS(InteriorProducts2D, check_interior_products, 2)
TEST(Contract, InteriorProducts3DPeriodic)
{
    check_interior_products(3, [](bool periodic, stag::AxisLayout) { return periodic; });
}
// Between walls in 3D: an hour for each pair of a mapping and a kind of velocity.
#define DECLIB_CONTRACT_INTERIOR_PRODUCTS(kind, part)                                                                  \
    TEST(Contract, InteriorProducts3DBounded##kind##_##part)                                                           \
    {                                                                                                                  \
        check_interior_products(                                                                                       \
            3, [](bool periodic, stag::AxisLayout l) { return !periodic && l == stag::AxisLayout::kind; }, part);      \
    }
#define DECLIB_CONTRACT_INTERIOR_PRODUCTS_BOUNDED(part)                                                                \
    DECLIB_CONTRACT_INTERIOR_PRODUCTS(UniformPrimal, part)                                                             \
    DECLIB_CONTRACT_INTERIOR_PRODUCTS(UniformDual, part)                                                               \
    DECLIB_CONTRACT_INTERIOR_PRODUCTS(ShiftedDual, part)                                                               \
    DECLIB_CONTRACT_INTERIOR_PRODUCTS(ShiftedBoth, part)
DECLIB_CONTRACT_INTERIOR_PRODUCTS_BOUNDED(0)
DECLIB_CONTRACT_INTERIOR_PRODUCTS_BOUNDED(1)
DECLIB_CONTRACT_INTERIOR_PRODUCTS_BOUNDED(2)
DECLIB_CONTRACT_INTERIOR_PRODUCTS_BOUNDED(3)

TEST(Contract, BlockInteriorProducts)
{
    // ExtrusionStencil::Block: the frozen and linear operators and the Lie
    // derivative, periodic and with walls (forms hosted on the primal
    // complex there), rectilinear and curved.
    auto with_block = [](Reconstruction r, int vo) {
        ExtrusionScheme::Options o;
        o.reconstruction = r;
        o.velocity_order = vo;
        o.stencil = ExtrusionStencil::Block;
        return ExtrusionScheme::create(o);
    };
    namespace mp = test::mapped;
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (int geom = 0; geom < 3; ++geom) {
                if (geom > 0 && n == 1) continue;
                const bool periodic = geom != 1;
                // Next to walls the block kernel is still hand written.
                const test::ContractOptions c0{.kernels = periodic};
                std::shared_ptr<const DiscreteManifold> M;
                if (geom < 2)
                    M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 3);
                else
                    M = mp::analytic_manifold(n, {true, true, true}, [&](auto& o) {
                        const mp::Perturbed P{n, Real(0.1)};
                        o.map = P.map();
                        o.jacobian = P.jacobian();
                    }, {6, 6, 6}, m, 3);
                for (bool flux : {true, false}) {
                    const auto XS = flux ? M->space(n - 1, Orientation::Twisted)
                                         : M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
                    const Form X = test::random_form(XS);
                    for (int k = 1; k <= n; ++k)
                        for (Orientation o : orientations) {
                            const auto V = M->space(k, o);
                            if (!periodic && V->cells().complex == Complex::Dual) continue;
                            const Form a = test::random_form(V);
                            const std::string base = std::string(geom == 2 ? "curved " : "") + "block " +
                                                     label(n, m, periodic, (flux ? "flux " : "vector ") +
                                                                               kname("i_X on ", k, o));
                            const auto c = InteriorProduct::create(XS, V, with_block(Reconstruction::Centered, 4));
                            test::check_bilinear_contract(c, X, a, base + " centered", c0);
                            test::check_bilinear_contract(InteriorProduct::create(XS, V, with_block(Reconstruction::Upwind, 2)),
                                                          X, a, base + " upwind", c0);
                            for (Reconstruction r : {Reconstruction::WENO3, Reconstruction::WENO5})
                                check_linear_contract(InteriorProduct::create(XS, V, with_block(r, 4))->linearization(X, a),
                                                      base + " weno linearization", c0);
                        }
                    if (flux)
                        for (int k = 0; k <= n; ++k) {
                            const auto V = M->space(k, primal_of(m));
                            // Small steps for the Taylor tests: the block rule's tau has kinks where two of its
                            // indicators cross.
                            test::check_nonlinear_contract(
                                *LieDerivative::create(X, V, with_block(Reconstruction::WENO5, 2)), test::random_form(V),
                                "block " + label(n, m, periodic, "Lie derivative k=" + std::to_string(k)),
                                {.kernels = periodic, .taylor_step = 1e-4});
                        }
                }
            }
}

TEST(Contract, DirectionalInteriorProducts)
{
    // ExtrusionStencil::Directional (WENO3 and WENO5, frozen weights) and its
    // Lie derivative in 2D, periodic and with walls. The one-sided blocks
    // reach 5 cells, so 10 cells per axis keep 5 per rank on 4 ranks.
    auto with_dir = [](Reconstruction r) {
        ExtrusionScheme::Options o;
        o.reconstruction = r;
        o.stencil = ExtrusionStencil::Directional;
        return ExtrusionScheme::create(o);
    };
    const int n = 2;
    for (const auto& m : mappings)
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, 10, periodic, m, 1, PETSC_COMM_WORLD, 5);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const Form X = test::random_form(XS);
            for (int k = 1; k <= n; ++k)
                for (Orientation o : orientations) {
                    const auto V = M->space(k, o);
                    if (!periodic && V->cells().complex == Complex::Dual) continue;
                    const Form a = test::random_form(V);
                    for (Reconstruction r : {Reconstruction::WENO3, Reconstruction::WENO5})
                        check_linear_contract(InteriorProduct::create(XS, V, with_dir(r))->linearization(X, a),
                                              "directional " + label(n, m, periodic, kname("i_X on ", k, o)) + " " +
                                                  with_dir(r)->name(),
                                              {.kernels = periodic}); // hand written next to walls
                }
            const auto V = M->space(1, primal_of(m));
            test::check_nonlinear_contract(*LieDerivative::create(X, V, with_dir(Reconstruction::WENO5)),
                                           test::random_form(V),
                                           "directional " + label(n, m, periodic, "Lie derivative k=1"), {.kernels = periodic});
        }
}

TEST(Contract, NonlinearOperators)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 3, layout);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const Form X = test::random_form(XS);
                for (int k = 0; k <= n; ++k)
                    for (auto scheme : {ExtrusionScheme::centered(), ExtrusionScheme::upwind(), ExtrusionScheme::weno(5)}) {
                        const auto V = M->space(k, Orientation::Straight);
                        const auto L = LieDerivative::create(X, V, scheme);
                        const Form a = test::random_form(V);
                        test::check_nonlinear_contract(*L, a, label(n, m, periodic, "Lie derivative k=" + std::to_string(k) + " " + scheme->name()));
                        // WENO5 (the preset): exact through the chain rule of its domain-mean epsilon.
                        EXPECT_TRUE(L->has_exact_jacobian()) << "n=" << n << " k=" << k;
                    }
            }
}

TEST(Contract, BoundedZeroForms)
{
    // The face bounds of 0-forms: L_X f = i_X d f on both complexes, and the frozen linearization and the
    // derivatives of the active branch of i_X on the 1-forms d f.
    for (int n = 1; n <= 3; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds)
            for (const auto& mapping : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, mapping, 1, PETSC_COMM_WORLD, 3, layout);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const auto V = M->space(0, Orientation::Straight);
                const Form X = test::random_form(XS), f = test::random_form(V);
                const Form a = ExteriorDerivative::create(V)->operator()(f);
                for (const FaceBound bound : {FaceBound::Monotone, FaceBound::SmoothExtrema}) {
                    ExtrusionScheme::Options o;
                    test::apply_recon_spec("weno:5:jiang_shu:eps=1e-2", o);
                    o.velocity_order = n == 1 ? 2 : 4;
                    o.bound = bound;
                    const auto scheme = ExtrusionScheme::create(o);
                    const std::string base = label(n, mapping, periodic, scheme->name());
                    const auto ip = InteriorProduct::create(XS, a.space_ptr(), scheme);
                    check_linear_contract(ip->linearization(X, a), base + " linearization");
                    if (n < 3) {
                        check_linear_contract(ip->piecewise_jacobian_right(X, a), base + " derivative in the 1-form");
                        check_linear_contract(ip->piecewise_jacobian_left(X, a), base + " derivative in X");
                    }
                    test::check_nonlinear_contract(*LieDerivative::create(X, V, scheme), f, base + " Lie derivative");
                }
            }
}

// A density s with the volume form as its carrier, and with rho: the linearization, the derivatives of the active
// branch and the Lie derivative.
void check_ratio_bounds(const Form& X, const Form& rho, const Form& s,
                        const std::shared_ptr<const ExtrusionScheme>& scheme, const std::string& base,
                        const test::ContractOptions& c)
{
    const auto V = s.space_ptr();
    const auto iv = InteriorProduct::create(X.space_ptr(), V, scheme, MixingRatio::volume(0));
    check_linear_contract(iv->linearization(X, s), base + " volume-carrier linearization", c);
    if (V->manifold().dimension() < 3) {
        check_linear_contract(iv->piecewise_jacobian_right(X, s),
                              base + " volume-carrier derivative in alpha", c);
        check_linear_contract(iv->piecewise_jacobian_left(X, s),
                              base + " volume-carrier derivative in X", c);
        check_linear_contract(
            InteriorProduct::create(X.space_ptr(), V, scheme, MixingRatio{&rho})->linearization(X, s),
            base + " mixing-ratio linearization", c);
    }
    LieOptions lo;
    lo.mixing_ratio = MixingRatio::volume(0);
    test::check_nonlinear_contract(*LieDerivative::create(X, V, scheme, lo), s,
                                   base + " volume-carrier Lie derivative", c);
}

// FaceBound and MixingRatio limiters: the frozen linearizations and the
// Lie derivative of twisted n-forms, on positive data and a carrier, with
// the limited product correction of velocity order 4 in 2D and 3D. In
// dimension n, on the grids that `wanted` picks.
template <class Wanted>
void check_limited_transport(int n, Wanted wanted)
{
    for (const auto& [periodic, layout] : test::grid_kinds) {
        if (!wanted(periodic, layout)) continue;
        const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, GridMapping::twisted_on_primal(), 1,
                                           PETSC_COMM_WORLD, 3, layout);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto V = M->space(n, Orientation::Twisted);
        const Form X = test::random_form(XS);
        Form rho = test::random_form(V), a = test::random_form(V);
        VecShift(rho.global_vec(), 2);
        for (int vo : {2, 4})
            for (auto rb : {RatioBounds::Local, RatioBounds::Global, RatioBounds::Relaxed}) {
                if (n == 1 && vo > 2) continue; // no product correction in 1D
                ExtrusionScheme::Options o;
                o.reconstruction = Reconstruction::WENO5;
                o.bound = FaceBound::Positive;
                o.ratio_bounds = rb;
                o.ratio_neighbourhood = RatioNeighbourhood::Axis; // the block below, the star in LocalBoundsOverTheStar
                o.velocity_order = vo;
                const auto scheme = ExtrusionScheme::create(o);
                const std::string base = label(n, GridMapping::twisted_on_primal(), periodic, scheme->name());
                const MixingRatio mr{&rho, -0.5, 0.5};
                check_linear_contract(InteriorProduct::create(XS, V, scheme)->linearization(X, rho),
                                      base + " positive linearization");
                if (rb == RatioBounds::Local) {
                    // The derivatives of the active branch of the face bound in both arguments.
                    ExtrusionScheme::Options ox;
                    test::apply_recon_spec("weno:5:jiang_shu:eps=1e-2", ox);
                    ox.bound = FaceBound::Positive;
                    ox.velocity_order = vo;
                    const auto ipx = InteriorProduct::create(XS, V, ExtrusionScheme::create(ox));
                    check_linear_contract(ipx->piecewise_jacobian_right(X, rho), base + " positive derivative in alpha");
                    check_linear_contract(ipx->piecewise_jacobian_left(X, rho), base + " positive derivative in X");
                }
                check_linear_contract(InteriorProduct::create(XS, V, scheme, mr)->linearization(X, a),
                                      base + " mixing-ratio linearization");
                test::check_nonlinear_contract(*LieDerivative::create(X, V, scheme), rho, base + " Lie derivative");
                LieOptions lo;
                lo.mixing_ratio = mr;
                test::check_nonlinear_contract(*LieDerivative::create(X, V, scheme, lo), a,
                                               base + " mixing-ratio Lie derivative");
            }
        // The bounds over the block of a cell, with the carrier stored and with the volume form as the carrier
        // (the derivatives of the active branch too).
        ExtrusionScheme::Options o;
        test::apply_recon_spec("weno:5:jiang_shu:eps=1e-2", o);
        o.velocity_order = n == 1 ? 2 : 4;
        o.ratio_neighbourhood = RatioNeighbourhood::Block;
        // A smooth density with a little noise: on rough data every face value is clipped, and the operator
        // piecewise linear (second derivatives of round-off only).
        Form s = test::from_components(V, [](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = 1;
            for (const Real y : x) v[0] += 0.3 * std::sin(2 * test::pi * y);
        });
        s.axpy(1e-2 * std::pow(Real(1) / (n == 1 ? 12 : 6), n), test::random_form(V));
        struct Limit {
            ExtrusionStencil st;
            RatioBounds rb;
        };
        for (const auto& [st, rb] : {Limit{ExtrusionStencil::Pencil, RatioBounds::Local},
                                     Limit{ExtrusionStencil::Block, RatioBounds::Local},
                                     Limit{ExtrusionStencil::Pencil, RatioBounds::SmoothExtrema}}) {
            if (st == ExtrusionStencil::Block && layout != stag::AxisLayout::UniformPrimal) continue;
            o.stencil = st;
            o.ratio_bounds = rb;
            o.ratio_relaxation = rb == RatioBounds::SmoothExtrema ? 0.2 : 0.5; // little: the widened bounds clip
            // Block stencils are hand written next to walls.
            const test::ContractOptions c{.kernels = periodic || st == ExtrusionStencil::Pencil};
            const auto scheme = ExtrusionScheme::create(o);
            const std::string base = label(n, GridMapping::twisted_on_primal(), periodic, scheme->name());
            check_ratio_bounds(X, rho, s, scheme, base, c);
        }
    }
}

TEST(Contract, LimitedTransport)
{
    for (int n = 1; n <= 2; ++n) check_limited_transport(n, [](bool, stag::AxisLayout) { return true; });
}

TEST(Contract, LocalBoundsOverTheStar)
{
    // The default neighbourhood of the bounds, on data that a few faces clip (as in LimitedTransport).
    for (int n = 1; n <= 3; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds) {
            if (n == 3 && !periodic) continue;
            const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, GridMapping::twisted_on_primal(), 1,
                                               PETSC_COMM_WORLD, 3, layout);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const auto V = M->space(n, Orientation::Twisted);
            const Form X = test::random_form(XS);
            Form rho = test::random_form(V);
            VecShift(rho.global_vec(), 2);
            ExtrusionScheme::Options o;
            test::apply_recon_spec("weno:5:jiang_shu:eps=1e-2", o);
            o.velocity_order = n == 1 ? 2 : 4;
            ASSERT_EQ(o.ratio_neighbourhood, RatioNeighbourhood::Star);
            Form s = test::from_components(V, [](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = 1;
                for (const Real y : x) v[0] += 0.3 * std::sin(2 * test::pi * y);
            });
            s.axpy(1e-2 * std::pow(Real(1) / (n == 1 ? 12 : 6), n), test::random_form(V));
            const auto scheme = ExtrusionScheme::create(o);
            check_ratio_bounds(X, rho, s, scheme, label(n, GridMapping::twisted_on_primal(), periodic, scheme->name()), {});
        }
}

TEST(Contract, ReferenceStates)
{
    // Interior products and Lie derivatives whose reconstruction reads the
    // deviation from a reference state (ReferenceState): the linear part, the
    // derivative in the vector field and the Lie derivative's Jacobians.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 3);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const Form X = test::random_form(XS);
                for (int k = 0; k <= n; ++k) {
                    const auto V = M->space(k, primal_of(m));
                    const Form ref = test::random_form(V), a = test::random_form(V);
                    for (auto scheme : {ExtrusionScheme::upwind(), ExtrusionScheme::weno(5)}) {
                        const std::string base = label(n, m, periodic, "k=" + std::to_string(k) + " " + scheme->name());
                        if (k >= 1) {
                            const auto ip = InteriorProduct::create(XS, V, scheme, ReferenceState{&ref});
                            check_linear_contract(ip->linearization(X, a), base + " reference linearization");
                            check_linear_contract(ip->approximate_jacobian_left(X, a), base + " reference derivative in X");
                        }
                        LieOptions lo;
                        lo.reference.form = &ref;
                        test::check_nonlinear_contract(*LieDerivative::create(X, V, scheme, lo), a,
                                                       base + " reference Lie derivative");
                    }
                    // Centered reference faces of order 4 (offset reference).
                    LieOptions lo;
                    lo.reference.form = &ref;
                    lo.reference.face_order = 4;
                    test::check_nonlinear_contract(*LieDerivative::create(X, V, ExtrusionScheme::weno(5, 1, 4), lo), a,
                                                   label(n, m, periodic, "k=" + std::to_string(k)) +
                                                       " reference faces of order 4 Lie derivative");
                }
                // Ratio references and supplied faces on twisted scalar n-forms without cut cells.
                const auto T = M->space(n, Orientation::Twisted);
                if (!periodic && T->cells().complex != Complex::Primal) continue;
                Form rho = test::random_form(T), ref_rho = test::random_form(T);
                VecShift(rho.global_vec(), 2);
                VecShift(ref_rho.global_vec(), 2);
                const Form ref = test::random_form(T), a = test::random_form(T), faces = test::random_form(XS);
                for (auto scheme : {ExtrusionScheme::centered(), ExtrusionScheme::weno(5)})
                    for (bool supplied : {false, true}) {
                        const std::string base = label(n, m, periodic, scheme->name() + (supplied ? " supplied" : ""));
                        const ReferenceState rs{&ref, supplied ? ReferenceFace::Supplied : ReferenceFace::Centered,
                                                &ref_rho, supplied ? &faces : nullptr};
                        const auto ip = InteriorProduct::create(XS, T, scheme, MixingRatio{&rho}, rs);
                        check_linear_contract(ip->linearization(X, a), base + " ratio reference linearization");
                        check_linear_contract(ip->approximate_jacobian_left(X, a),
                                              base + " ratio reference derivative in X");
                        LieOptions lo;
                        lo.mixing_ratio = MixingRatio{&rho};
                        lo.reference = rs;
                        test::check_nonlinear_contract(*LieDerivative::create(X, T, scheme, lo), a,
                                                       base + " ratio reference Lie derivative");
                        if (!supplied) {
                            ReferenceState r6 = rs;
                            r6.face_order = 6;
                            check_linear_contract(InteriorProduct::create(XS, T, scheme, MixingRatio{&rho}, r6)
                                                      ->linearization(X, a),
                                                  base + " ratio reference faces of order 6 linearization");
                            continue;
                        }
                        const auto io = InteriorProduct::create(
                            XS, T, scheme, ReferenceState{&ref, ReferenceFace::Supplied, nullptr, &faces});
                        check_linear_contract(io->approximate_jacobian_left(X, a), base + " supplied offset derivative in X");
                    }
                // Limiters with a reference: FaceBound with an offset reference (centered and supplied faces), bounds of a
                // ratio reference, the upwind reconstruction too.
                for (auto r : {Reconstruction::Upwind, Reconstruction::WENO5}) {
                    ExtrusionScheme::Options o;
                    o.reconstruction = r;
                    o.bound = FaceBound::Positive;
                    o.ratio_bounds = RatioBounds::Relaxed;
                    o.velocity_order = n == 1 ? 2 : 4;
                    const auto scheme = ExtrusionScheme::create(o);
                    for (bool supplied : {false, true}) {
                        const std::string base =
                            label(n, m, periodic, scheme->name() + (supplied ? " supplied" : "") + " limited");
                        const ReferenceState off{&ref, supplied ? ReferenceFace::Supplied : ReferenceFace::Centered,
                                                 nullptr, supplied ? &faces : nullptr};
                        const auto ip = InteriorProduct::create(XS, T, scheme, off);
                        check_linear_contract(ip->linearization(X, a), base + " offset linearization");
                        check_linear_contract(ip->approximate_jacobian_left(X, a), base + " offset derivative in X");
                        LieOptions lo;
                        lo.reference = off;
                        test::check_nonlinear_contract(*LieDerivative::create(X, T, scheme, lo), a,
                                                       base + " offset Lie derivative");
                        const ReferenceState rs{&ref, off.face, &ref_rho, off.face_values};
                        const MixingRatio mr{&rho, -1.0, 3.0};
                        const auto iq = InteriorProduct::create(XS, T, scheme, mr, rs);
                        check_linear_contract(iq->linearization(X, a), base + " ratio linearization");
                        check_linear_contract(iq->approximate_jacobian_left(X, a), base + " ratio derivative in X");
                        LieOptions lr;
                        lr.mixing_ratio = mr;
                        lr.reference = rs;
                        test::check_nonlinear_contract(*LieDerivative::create(X, T, scheme, lr), a,
                                                       base + " ratio Lie derivative");
                    }
                }
            }
}

TEST(Contract, InflowData)
{
    // Exterior values make the interior product and the Lie derivative
    // affine; their linear operators and Jacobians are the linear part,
    // with the reconstruction frozen at the reference form's exterior data.
    // Forms hosted on either complex: dual-hosted ones add the boundary
    // closure of their cut cells.
    const auto U = test::smooth_velocity();
    for (int n = 1; n <= 2; ++n)
        for (Orientation o : orientations)
            for (bool dual : {false, true}) {
                const GridMapping m = (o == Orientation::Straight) != dual ? GridMapping::straight_on_primal()
                                                                           : GridMapping::twisted_on_primal();
                const auto M = test::make_manifold(n, n == 1 ? 16 : 8, false, m, 1, PETSC_COMM_WORLD, 4);
                for (bool flux : {true, false}) {
                    const auto XS = flux ? M->space(n - 1, Orientation::Twisted)
                                         : M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
                    const FieldKind kind = flux ? FieldKind::NMinusOneForm : FieldKind::Components;
                    Form X = test::random_form(XS);
                    X.set_exterior_values(test::vector_of(U, n), kind, {4});
                    for (int k = 1; k <= n; ++k) {
                        const auto V = M->space(k, o);
                        const test::TrigForm w{n, k};
                        Form a = test::random_form(V);
                        a.set_exterior_values(w.value(), test::components_kind(*V), {4});
                        const std::string base =
                            label(n, m, false, std::string("inflow ") + (flux ? "flux " : "vector ") + kname("i_X on ", k, o));
                        const auto c = InteriorProduct::create(XS, V, ExtrusionScheme::centered());
                        check_linear_contract(c->fix_left(X), base + " centered fix_left");
                        check_linear_contract(c->fix_right(a), base + " centered fix_right");
                        check_linear_contract(InteriorProduct::create(XS, V, ExtrusionScheme::upwind())->fix_left(X),
                                              base + " upwind fix_left");
                        check_linear_contract(InteriorProduct::create(XS, V, ExtrusionScheme::weno(5))->linearization(X, a),
                                              base + " weno5 linearization");
                    }
                    if (!flux) continue;
                    for (int k = 0; k <= n; ++k) {
                        const auto V = M->space(k, o);
                        const test::TrigForm w{n, k};
                        Form a = test::random_form(V);
                        a.set_exterior_values(w.value(), test::components_kind(*V), {4});
                        for (auto scheme : {ExtrusionScheme::upwind(), ExtrusionScheme::weno(5)})
                            test::check_nonlinear_contract(*LieDerivative::create(X, V, scheme), a,
                                                           label(n, m, false, "inflow Lie derivative k=" +
                                                                                  std::to_string(k) + " " + scheme->name()));
                    }
                }
            }
}

TEST(Contract, MaterialOperators)
{
    // Material Hodge stars and the weighted mass, codifferential and Hodge
    // Laplacian.
    const CoefficientFunction coef = [](std::span<const Real> x, std::span<Real> v) {
        Real s = 2;
        for (std::size_t a = 0; a < x.size(); ++a) s += 0.5 * std::sin(2 * test::pi * x[a] + 0.3 * a);
        v[0] = s;
    };
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                const auto M = test::make_manifold(n, 4, periodic, m, 1, PETSC_COMM_WORLD, 1, layout);
                const auto w = Material::from_function(M->geometry_ptr(), coef, 1, {});
                MaterialSet ws;
                for (int j = 0; j <= n; ++j) ws.set(j, w);
                for (int k = 0; k <= n; ++k)
                    for (Orientation o : orientations) {
                        const auto V = M->space(k, o);
                        const auto L = [&](const char* op) { return label(n, m, periodic, kname(op, k, o)); };
                        const OpPtr S = HodgeStar::create(V, HodgeScheme::Diagonal, w);
                        check_linear_contract(S, L("material star"));
                        check_linear_contract(HodgeStar::create(S->range(), HodgeScheme::Diagonal, w->reciprocal()),
                                              L("reciprocal material star after"));
                        check_linear_contract(mass(V, ws), L("weighted mass"));
                        check_linear_contract(hodge_laplacian(V, ws), L("weighted hodge_laplacian"));
                        if (k > 0) check_linear_contract(codifferential(V, ws), L("weighted codifferential"));
                    }
            }
}

TEST(Contract, MaterialStarNode)
{
    // The derivatives of the material star node (c, x) -> star_{w(c)} x in the coefficient and in the form,
    // for a coefficient on either complex and the linear and nonlinear averages.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                const auto M = test::make_manifold(n, 4, periodic, m, 1, PETSC_COMM_WORLD, 1, layout);
                for (Orientation co : orientations) {
                    const auto C = M->space(0, co);
                    Form c = test::random_form(C);
                    VecScale(c.global_vec(), 0.5);
                    VecShift(c.global_vec(), 1);
                    for (auto avg : {CoefficientAverage::Arithmetic, CoefficientAverage::Layered}) {
                        MaterialOptions opt;
                        opt.average = avg;
                        for (int k = 0; k <= n; ++k)
                            for (Orientation o : orientations) {
                                const auto V = M->space(k, o);
                                const auto S = MaterialHodgeStar::create(V, C, opt);
                                const Form x = test::random_form(V);
                                const std::string w = label(n, m, periodic, kname("material star node", k, o)) +
                                                      std::string(C->cells().complex == Complex::Dual ? " coefficient on cells " : " coefficient on vertices ") +
                                                      to_string(avg);
                                check_linear_contract(S->derivative(0, {&c, &x}), w + " in c");
                                check_linear_contract(S->derivative(1, {&c, &x}), w + " in x");
                            }
                    }
                }
            }
}

TEST(Contract, StencilOperatorNode)
{
    // The derivatives of a stencil operator (x, q) -> y_m = x_m(+e0) x_m + exp(q) x_m(-e0) - sin(q(+e_last)) on
    // every stratum m of a k-form x, with q a 0-form (on vertices or cells), in both inputs: the transposes
    // and assembly derived from its statements (host evaluator of the statements).
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                for (int k = 0; k <= n; ++k)
                    for (Orientation o : orientations) {
                        const auto V = M->space(k, o);
                        const auto Q = M->space(0, o == Orientation::Straight ? Orientation::Twisted : Orientation::Straight);
                        const auto S = StencilOperator::create(
                            {V, Q}, V,
                            [](Stencil& s) {
                                const int n = s.dimension();
                                const unsigned q0 = s.strata(1).front();
                                std::array<int, 3> e0{1, 0, 0}, m0{-1, 0, 0}, el{0, 0, 0};
                                el[static_cast<std::size_t>(n - 1)] = 1;
                                for (unsigned st : s.range_strata())
                                    s.assign(st, s.read(0, st, e0) * s.read(0, st) +
                                                     stencil_math::exp(s.read(1, q0)) * s.read(0, st, m0) - stencil_math::sin(s.read(1, q0, el)));
                            },
                            "stencil node", {}, ComposedOptions{Evaluation::PerNode});
                        const Form x = test::random_form(V), q = test::random_form(Q);
                        const std::string w = label(n, m, periodic, kname("stencil node", k, o));
                        check_linear_contract(S->derivative(0, {&x, &q}), w + " in x");
                        check_linear_contract(S->derivative(1, {&x, &q}), w + " in q");
                    }
            }
}

TEST(Contract, StencilOperatorWithDataNode)
{
    // The derivatives of a stencil operator (x, g) -> x + exp(x) g that writes natural boundary data of its result,
    // from the values next to the wall and from the data of g, in both inputs; and the Jacobian of d of it, whose
    // matrix holds the values that pass through those data.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                for (int k = 0; k < n; ++k)
                    for (Orientation o : orientations) {
                        const auto V = M->space(k, o);
                        if (V->cells().complex != Complex::Dual) continue;
                        const auto S = StencilOperator::create(
                            {V, V}, V,
                            [](Stencil& s) {
                                for (unsigned st : s.range_strata()) {
                                    s.assign(st, s.read(0, st) + stencil_math::exp(s.read(0, st)) * s.read(1, st));
                                    for (int a = 0; a < s.dimension(); ++a)
                                        for (Side side : {Side::Low, Side::High}) {
                                            if (!((st >> a) & 1u)) continue;
                                            std::array<int, 3> in{0, 0, 0};
                                            in[static_cast<std::size_t>(a)] = side == Side::Low ? 1 : -1;
                                            const auto x = s.read(0, st, in);
                                            s.write_data(a, side, st, x * x * s.read(1, st, {0, 0, 0}, 0, Beyond::NaturalData) + x);
                                        }
                                }
                            },
                            "stencil node with data", {}, ComposedOptions{Evaluation::PerNode});
                        const Form x = test::random_form(V);
                        Form g = test::random_form(V);
                        test::detail::give_natural_data(g, 0.4);
                        const std::string w = label(n, m, periodic, kname("stencil node with data", k, o));
                        check_linear_contract(S->derivative(0, {&x, &g}), w + " in x");
                        check_linear_contract(S->derivative(1, {&x, &g}), w + " in g");
                        const Expr X = Expr::argument(V, "x");
                        const auto G = ComposedOperator::create((*ExteriorDerivative::create(V))((*S)({X, Expr::parameter(g)})),
                                                                {X}, "d of it", ComposedOptions{Evaluation::PerNode});
                        check_linear_contract(G->jacobian(x), w + ", d of it");
                    }
            }
}

TEST(Contract, GlobalSpaceLeaves)
{
    // The Jacobian of a graph in numbers of a GlobalSpace and a field: a block operator with a column of
    // numbers (action, transposes, shell and assembly).
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, 4, periodic, m);
                const auto V = M->space(1, Orientation::Straight);
                const auto G = GlobalSpace::create(M, 2);
                const Expr c = Expr::argument(G, "c"), u = Expr::argument(V, "u");
                const Expr y = (component(c, 0) * component(c, 1)) * u + scalar::exp(component(c, 1)) * u;
                const auto Gop = ComposedOperator::create({y}, {c, u}, "c u");
                MultiForm x(Gop->domains());
                x[0] = G->form(std::vector<Scalar>{0.4, -0.2});
                x[1] = test::random_form(V);
                test::check_multi_contract(Gop->jacobian(x), label(n, m, periodic, "global space leaves"));
            }
}

TEST(Contract, LimitedFluxNode)
{
    // The limited flux and its factors: the Jacobian of the active branch in the density, both fluxes, the time
    // step and the carrier with its flux, and the one that holds the factors, as block operators (action, transposes, shell and assembly).
    for (int n = 1; n <= 3; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds)
            for (const auto& m : mappings) {
                const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 2, layout);
                const auto V = M->space(n, Orientation::Twisted);
                for (const RatioBounds bounds : {RatioBounds::Local, RatioBounds::Relaxed, RatioBounds::SmoothExtrema}) {
                    if (n == 3 && bounds != RatioBounds::Local) continue;
                    LimitedFluxOptions o;
                    o.bounds = bounds;
                    o.neighbourhood = n == 2 ? RatioNeighbourhood::Block : RatioNeighbourhood::Star;
                    o.low_order_range = bounds == RatioBounds::Relaxed;
                    const auto L = LimitedFlux::create(V, o, ComposedOptions{Evaluation::PerNode});
                    for (const FluxCarrierKind kind : {FluxCarrierKind::None, FluxCarrierKind::Volume, FluxCarrierKind::Density}) {
                        if (n == 3 && kind == FluxCarrierKind::Volume) continue;
                        const ComposedPtr G = L->flux_operator(kind);
                        MultiForm x(G->domains());
                        for (std::size_t i = 0; i < x.size(); ++i)
                            if (i != 3) x[i] = test::random_form(x[i].space_ptr());
                        x[3] = L->steps()->form(std::vector<Scalar>{0.3});
                        if (kind == FluxCarrierKind::Density) VecShift(x[5].global_vec(), 2);
                        const std::string what = label(n, m, periodic, "limited flux " + std::to_string(static_cast<int>(bounds)) +
                                                                           ", carrier " + std::to_string(static_cast<int>(kind)));
                        test::check_multi_contract(G->jacobian(x, Linearization::Piecewise), what);
                        test::check_multi_contract(G->jacobian(x, Linearization::Approximate), what + " frozen");
                        test::check_multi_contract(L->blend_operator(kind)->jacobian(x, Linearization::Piecewise), what + " blend");
                    }
                }
            }
}

TEST(Contract, SharedBudgetNode)
{
    // Fluxes and cell sources with one budget, behind a donor-cell flux of two substeps: the Jacobian of the active branch
    // in everything the step is made of, and the one that holds the factors.
    for (int n = 1; n <= 3; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds)
            for (const auto& m : mappings) {
                const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 2, layout);
                const auto V = M->space(n, Orientation::Twisted), W = M->space(n - 1, Orientation::Twisted);
                const auto steps = GlobalSpace::create(M, 1);
                const auto d = ExteriorDerivative::create(W);
                const Expr a = Expr::argument(V, "a"), mu = Expr::argument(V, "mu"), G = Expr::argument(W, "G"), H = Expr::argument(W, "H"),
                           L = Expr::argument(V, "L"), S = Expr::argument(V, "S"), t = Expr::argument(steps, "dt");
                const ScalarExpr dt = component(t, 0);
                const Expr low = (*DonorCellFlux::create(V, 2))(a, dt, {G, mu}), state = a - dt * (*d)(low);
                const auto r = FluxLimiter::create(V)->limit(state, 0.1 * mu, 1.5 * mu, dt * (H - low), {dt * L, dt * S});
                const auto op = ComposedOperator::create(std::vector<Expr>{state - (*d)(r.flux) - r.losses + r.gains, r.losses},
                                                         {a, mu, G, H, L, S, t}, "shared budget", ComposedOptions{Evaluation::PerNode});
                MultiForm x(op->domains());
                for (std::size_t i = 0; i < 6; ++i) x[i] = test::random_form(x[i].space_ptr());
                VecShift(x[1].global_vec(), 3);
                x[6] = steps->form(std::vector<Scalar>{0.3});
                const std::string what = label(n, m, periodic, "shared budget");
                test::check_multi_contract(op->jacobian(x, Linearization::Piecewise), what);
                test::check_multi_contract(op->jacobian(x, Linearization::Approximate), what + " frozen");
            }
}

TEST(Contract, DensityVelocityNode)
{
    // The Jacobian of X = F / rho_bar as a node of (F, rho), for both orders of the face density.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, n == 1 ? 12 : n == 3 ? 6 : 8, periodic, m, 1, PETSC_COMM_WORLD, 3);
                const auto FS = M->space(n - 1, Orientation::Twisted);
                const auto RS = M->space(n, Orientation::Twisted);
                for (int order : {2, 4}) {
                    if (order == 4 && !periodic && RS->cells().complex != Complex::Primal) continue;
                    const auto w = DensityWeightedVelocity::create(FS, RS, order);
                    const Expr F = Expr::argument(FS, "F"), rho = Expr::argument(RS, "rho");
                    const auto G = ComposedOperator::create({(*w)(F, rho)}, {F, rho}, "F / rho_bar");
                    MultiForm x(G->domains());
                    x[0] = test::random_form(FS);
                    x[1] = test::random_form(RS);
                    VecShift(x[1].global_vec(), 4);
                    test::check_multi_contract(G->jacobian(x),
                                               label(n, m, periodic, "F / rho_bar order " + std::to_string(order)));
                }
            }
}

TEST(Contract, LoweredLieLinearizations)
{
    // The Jacobian of frozen_apply() of LieDerivative::vector_field_jacobian() for momentum with the
    // velocity-gradient fiber (the contraction node) and a density, in (X, alpha, w).
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (bool periodic : {true, false}) {
                if (!periodic && m == GridMapping::straight_on_primal()) continue; // densities on cut cells
                const auto M = test::make_manifold(n, n == 1 ? 12 : n == 3 ? 6 : 8, periodic, m, 1, PETSC_COMM_WORLD, 3);
                const auto V = M->space(FormType{n, Orientation::Twisted, Bundle::cotangent(n, Orientation::Straight)});
                const auto U = V->dual_space();
                for (const SpacePtr& S : {V, M->space(n, Orientation::Twisted)}) {
                    Form Xc = U->zeros(), ac = S->zeros();
                    const OpPtr T = LieDerivative::create(Xc, S, ExtrusionScheme::upwind())->vector_field_jacobian(ac);
                    const Expr X = Expr::argument(U, "X"), a = Expr::argument(S, "alpha"), w = Expr::argument(U, "w");
                    const auto G = ComposedOperator::create({frozen_apply(T, {{&Xc, X}, {&ac, a}}, w)}, {X, a, w},
                                                            "lowered");
                    MultiForm x(G->domains());
                    x[0] = test::random_form(U);
                    VecShift(x[0].global_vec(), 2);
                    x[1] = test::random_form(S);
                    x[2] = test::random_form(U);
                    test::check_multi_contract(G->jacobian(x, Linearization::Piecewise),
                                               label(n, m, periodic,
                                                     std::string("lowered vector_field_jacobian ") +
                                                         (S->type().bundle.kind() == BundleKind::Scalar ? "density"
                                                                                                        : "momentum")));
                }
            }
}

TEST(Contract, HighOrderHodgeStars)
{
    // Both directions of every high-order pair (the sparse stencil and its
    // inverse, a Krylov solve that cannot be assembled), and the
    // codifferential and Hodge Laplacian built from them, on periodic and
    // bounded grids of every layout (closures on the shifted ones).
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                // The wall closures of the shifted layouts need 12 cells at order 6.
                const PetscInt N = !periodic && test::is_shifted(layout) ? 12 : 8;
                const auto M = test::make_manifold(n, N, periodic, m, 1, PETSC_COMM_WORLD, 2, layout);
                for (int order : {4, 6})
                    for (auto v : {HighOrderVariant::Pam, HighOrderVariant::Full}) {
                        const HodgeOptions h = HodgeOptions::high_order(order, v);
                        const std::string opt =
                            " order " + std::to_string(order) + (v == HighOrderVariant::Pam ? " pam" : " full");
                        for (int k = 0; k <= n; ++k)
                            for (Orientation o : orientations) {
                                const auto V = M->space(k, o);
                                const auto L = [&](const char* op) {
                                    return label(n, m, periodic, kname(op, k, o) + opt);
                                };
                                const auto S = HodgeStar::create(V, h);
                                test::ContractOptions c;
                                c.assembled = S->is_sparse();
                                c.tol = S->is_sparse() ? 1e-11 : 1e-8;
                                check_linear_contract(S, L("high-order star"), c);
                                test::ContractOptions solve;
                                solve.assembled = false;
                                solve.tol = 1e-8;
                                check_linear_contract(hodge_laplacian(V, h), L("high-order hodge_laplacian"), solve);
                                if (k > 0)
                                    check_linear_contract(codifferential(V, h), L("high-order codifferential"), solve);
                            }
                    }
            }
}

TEST(Contract, SbpHodgeStars)
{
    // The SBP variant: the sparse primal-sourced star, the dual-sourced
    // direction (a solve, or the reciprocal diagonal on primal vertices),
    // and the codifferential and Hodge Laplacian built from them, on
    // periodic grids and bounded grids of both uniform layouts.
    using test::AxisLayout;
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] :
                 {std::pair{true, AxisLayout::UniformPrimal}, std::pair{false, AxisLayout::UniformPrimal},
                  std::pair{false, AxisLayout::UniformDual}})
                for (int order : {4, 6}) {
                    // 3D at order 6 only on the periodic grid: the bounded 3D stars are
                    // covered by SbpHodgeStar.Identities, and their assembly is costly here.
                    if (n == 3 && order == 6 && !periodic) continue;
                    const detail::SbpTable t = detail::sbp_table(layout, order);
                    const int w = periodic ? order - 2 : t.radius;
                    // Room for the wall blocks, and for the stencil width on 4 ranks.
                    std::array<PetscInt, 3> cells{};
                    for (int a = 0; a < 3; ++a) cells[a] = std::max(periodic ? 0 : t.min_cells, (a == 0 ? 4 : 2) * w);
                    const std::array<bool, 3> per{periodic, periodic, periodic};
                    const auto M = test::make_box_manifold(n, cells, {1, 1, 1}, per, m, w, {layout, layout, layout});
                    const HodgeOptions h = HodgeOptions::high_order(order, HighOrderVariant::Sbp);
                    const std::string opt = " sbp order " + std::to_string(order) +
                                            (layout == AxisLayout::UniformDual ? " uniform dual" : "");
                    for (int k = 0; k <= n; ++k)
                        for (Orientation o : orientations) {
                            const auto V = M->space(k, o);
                            const auto L = [&](const char* op) { return label(n, m, periodic, kname(op, k, o) + opt); };
                            const auto S = HodgeStar::create(V, h);
                            test::ContractOptions c;
                            c.assembled = S->is_sparse();
                            c.tol = S->is_sparse() ? 1e-11 : 1e-8;
                            check_linear_contract(S, L("sbp star"), c);
                            if (n == 3) continue; // the composed operators: 1D and 2D
                            test::ContractOptions solve;
                            solve.assembled = false;
                            solve.tol = 1e-8;
                            check_linear_contract(hodge_laplacian(V, h), L("sbp hodge_laplacian"), solve);
                            if (k > 0) check_linear_contract(codifferential(V, h), L("sbp codifferential"), solve);
                        }
                    if (periodic) continue;
                    // The boundary stars: sparse from primal-hosted forms (assembled),
                    // the CG inverse from dual-hosted ones (matrix free).
                    for (int k = 0; k < n; ++k)
                        for (Orientation o : orientations) {
                            const auto S = BoundaryHodgeStar::create(M->boundary_space(k, o), h);
                            const bool dense = S->domain()->cells().complex == Complex::Dual;
                            test::ContractOptions c;
                            c.assembled = !dense;
                            c.tol = dense ? 1e-8 : 1e-11;
                            check_linear_contract(S, label(n, m, periodic, kname("sbp boundary star", k, o) + opt), c);
                        }
                }
}

namespace {

// The contract of a cell-matrix Hodge star scheme (Galerkin or discrete
// geometric) in dimensions 1 to `max_dim`; `name` prefixes the operator
// labels.
void check_cell_scheme_contract(const HodgeOptions& h, const std::string& name, int max_dim = 3)
{
    const auto coef = [](std::span<const Real> x, std::span<Real> v) {
        Real s = 2;
        for (std::size_t a = 0; a < x.size(); ++a) s += 0.5 * std::sin(2 * test::pi * x[a] + 0.3 * a);
        v[0] = s;
    };
    for (int n = 1; n <= max_dim; ++n)
        for (const auto& m : mappings)
            for (int g = 0; g <= static_cast<int>(std::size(test::grid_kinds)); ++g) {
                const bool mapped = g == static_cast<int>(std::size(test::grid_kinds)); // the last one: a mapped grid
                const bool periodic = mapped || test::grid_kinds[g].periodic;
                std::shared_ptr<const DiscreteManifold> M;
                if (mapped) {
                    const test::mapped::Perturbed pm{n, 0.06};
                    M = test::mapped::analytic_manifold(n, {true, true, true}, [&](auto& o) {
                        o.map = pm.map();
                        o.jacobian = pm.jacobian();
                    }, {4, 4, 4}, m);
                } else {
                    M = test::make_manifold(n, 4, periodic, m, 1, PETSC_COMM_WORLD, 1, test::grid_kinds[g].layout);
                }
                const auto w = Material::from_function(M->geometry_ptr(), coef, 1, {});
                const std::string where = mapped ? " mapped" : "";
                // The rows of the higher orders reach further than the one ghost layer of these grids (so that every
                // rank count fits): their stars multiply by the matrix.
                const bool kernels = h.effective_order() <= 2;
                for (int k = 0; k <= n; ++k)
                    for (Orientation o : orientations) {
                        const auto V = M->space(k, o);
                        const auto L = [&](const char* op) { return label(n, m, periodic, kname(op, k, o) + where); };
                        for (const MaterialPtr& mat : {MaterialPtr{}, MaterialPtr{w}}) {
                            const auto S = HodgeStar::create(V, h, mat);
                            test::ContractOptions c;
                            c.assembled = S->is_sparse();
                            c.tol = S->is_sparse() ? 1e-11 : 1e-8;
                            c.kernels = kernels;
                            check_linear_contract(S, L((name + (mat ? " material star" : " star")).c_str()), c);
                        }
                        test::ContractOptions solve;
                        solve.assembled = false;
                        solve.tol = 1e-8;
                        check_linear_contract(hodge_laplacian(V, h), L((name + " hodge_laplacian").c_str()), solve);
                        if (k > 0) check_linear_contract(codifferential(V, h), L((name + " codifferential").c_str()), solve);
                    }
                const auto T = M->space(FormType{0, primal_of(m), Bundle::tangent(n)});
                const auto S = HodgeStar::create(T, h);
                test::ContractOptions c;
                c.assembled = S->is_sparse();
                c.kernels = kernels;
                check_linear_contract(S, label(n, m, periodic, "tangent-valued " + name + " star" + where), c);
            }
}

} // namespace

TEST(Contract, GalerkinHodgeStars)
{
    // Both directions of every Galerkin pair (the assembled mass matrix and
    // its inverse, a Krylov solve that cannot be assembled), with and
    // without a material, the codifferential and Hodge Laplacian built from
    // them, and a bundle-valued star, on rectilinear grids of every kind
    // and on a non-orthogonal analytic map.
    check_cell_scheme_contract(HodgeScheme::Galerkin, "galerkin");
}

TEST(Contract, MgdHodgeStars)
{
    // The same for the Galerkin star of the order-4 MGD basis, in 1D and 2D
    // (3D runs the same code path through the Whitney basis above).
    check_cell_scheme_contract(HodgeOptions::mgd(4), "mgd4", 2);
}

TEST(Contract, MgdCrossPairedHodgeStars)
{
    // The cross-paired MGD star (a solve in each direction, not assemblable)
    // and the operators built from it, in 1D and 2D, and its cross pairing
    // P (assembled) on every grid kind.
    check_cell_scheme_contract(HodgeOptions::mgd(4, GalerkinVariant::CrossPaired), "mgd4 cross", 2);
    for (int n = 1; n <= 2; ++n)
        for (const auto& m : mappings)
            for (const auto& kind : test::grid_kinds) {
                const auto M = test::make_manifold(n, 4, kind.periodic, m, 1, PETSC_COMM_WORLD, 1, kind.layout);
                for (int k = 0; k <= n; ++k) {
                    const auto S = std::dynamic_pointer_cast<const HodgeStar>(
                        HodgeStar::create(M->space(k, Orientation::Straight),
                                          HodgeOptions::mgd(4, GalerkinVariant::CrossPaired)));
                    check_linear_contract(S->cross_pairing(),
                                          label(n, m, kind.periodic, kname("mgd4 cross_pairing", k, Orientation::Straight)));
                }
            }
}

TEST(Contract, MatrixFreeGalerkinHodgeStars)
{
    // The matrix-free Galerkin star (HodgeOptions::matrix_free): both
    // directions (the kernel and its CG inverse), with and without a
    // material, on bounded and periodic boxes and a periodic analytic map,
    // Whitney and MGD order 4 (3D Whitney only, for cost). The ghost layers
    // are order + 1 wide, so every rank holds that many cells per axis.
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    const auto coef = [](std::span<const Real> x, std::span<Real> v) { v[0] = 2 + 0.5 * std::sin(2 * test::pi * x[0]); };
    for (int order : {2, 4})
        for (int n = 1; n <= 3; ++n)
            for (const auto& m : mappings)
                for (int geo = 0; geo < 3; ++geo) {
                    if (n == 3 && (order == 4 || geo == 2)) continue;
                    const int sw = order + 1;
                    const PetscInt N = std::max<PetscInt>(order + 2, (n == 1 ? size : (size > 1 ? 2 : 1)) * sw);
                    const bool periodic = geo != 1;
                    std::shared_ptr<const DiscreteManifold> M;
                    if (geo < 2)
                        M = test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, {periodic, periodic, periodic}, m, sw);
                    else
                        M = test::mapped::analytic_manifold(n, {true, true, true}, [&](auto& o) {
                            const test::mapped::Perturbed pm{n, 0.06};
                            o.map = pm.map();
                            o.jacobian = pm.jacobian();
                        }, {N, N, N}, m, sw);
                    HodgeOptions h = HodgeOptions::galerkin(0, order);
                    h.matrix_free = true;
                    const auto w = Material::from_function(M->geometry_ptr(), coef, 1, {});
                    const std::string name = "galerkin" + std::to_string(order) + " matrix_free" +
                                             (geo == 2 ? " mapped" : "");
                    for (int k = 0; k <= n; ++k)
                        for (Orientation o : orientations)
                            for (const MaterialPtr& mat : {MaterialPtr{}, MaterialPtr{w}}) {
                                const auto S = HodgeStar::create(M->space(k, o), h, mat);
                                test::ContractOptions c;
                                c.assembled = S->is_sparse();
                                c.tol = S->is_sparse() ? 1e-11 : 1e-8;
                                check_linear_contract(
                                    S, label(n, m, periodic, kname((name + (mat ? " material star" : " star")).c_str(), k, o)), c);
                            }
                }
}

TEST(Contract, DualSourcedHodgeStars)
{
    // The sparse stars from dual forms (HodgeOptions::sparse_from Dual) on
    // bounded boxes, where wall columns read the natural data of the
    // argument: Galerkin of orders 2 and 4 (MGD), assembled and matrix-free,
    // discrete geometric, metric-averaged, and the cross-paired MGD star with
    // the metric on the dual side (its Mass star reads the data). The
    // contract checks the transposes with the data parts.
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    const auto coef = [](std::span<const Real> x, std::span<Real> v) { v[0] = 2 + 0.5 * std::sin(2 * test::pi * x[0]); };
    struct Case {
        const char* name;
        HodgeOptions h;
        int max_dim;
    };
    HodgeOptions mf2 = HodgeOptions::galerkin(0, 2), mf4 = HodgeOptions::galerkin(0, 4);
    mf2.matrix_free = mf4.matrix_free = true;
    const Case cases[] = {{"galerkin", HodgeOptions(HodgeScheme::Galerkin), 3},
                          {"mgd4", HodgeOptions::mgd(4), 2},
                          {"galerkin2 matrix_free", mf2, 2},
                          {"galerkin4 matrix_free", mf4, 2},
                          {"dg", HodgeOptions(HodgeScheme::DiscreteGeometric), 2},
                          {"ma", HodgeOptions(HodgeScheme::MetricAveraged), 2},
                          {"mgd4 cross", HodgeOptions::mgd(4, GalerkinVariant::CrossPaired), 2}};
    for (const auto& cs : cases)
        for (int n = 1; n <= cs.max_dim; ++n)
            for (const auto& m : mappings) {
                const int sw = cs.h.effective_order() + 1;
                const PetscInt N = std::max<PetscInt>(6, (n == 1 ? size : (size > 1 ? 2 : 1)) * sw);
                const auto M = test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, {false, false, false}, m, sw);
                HodgeOptions h = cs.h;
                for (int ks = 0; ks <= n; ++ks) h.sparse_from[static_cast<std::size_t>(ks)] = Complex::Dual;
                const auto w = Material::from_function(M->geometry_ptr(), coef, 1, {});
                for (int k = 0; k <= n; ++k)
                    for (Orientation o : orientations) {
                        const auto V = M->space(k, o);
                        if (V->cells().complex != Complex::Dual) continue;
                        for (const MaterialPtr& mat : {MaterialPtr{}, MaterialPtr{w}}) {
                            const auto S = HodgeStar::create(V, h, mat);
                            test::ContractOptions c;
                            c.assembled = S->is_sparse();
                            c.tol = S->is_sparse() ? 1e-11 : 1e-8;
                            check_linear_contract(
                                S, label(n, m, false, kname((std::string(cs.name) + (mat ? " material star" : " star")).c_str(), k, o)), c);
                        }
                    }
            }
}

TEST(Contract, CollocationHodgeStars)
{
    // The collocation star on periodic grids and with walls (rectilinear and
    // a non-orthogonal analytic map), orders 4 and 6: the Mass variant (the
    // assembled mass matrix and its inverse, a Krylov solve) and the
    // cross-paired one (the polynomial pairing solve or the Krylov solve,
    // neither assemblable), with and without a scalar material, the
    // codifferential and Hodge Laplacian built from them, a bundle-valued
    // star and the cross pairing (assembled). 3D at order 4, the stars only.
    // Then the other metric stencils with tensor materials.
    const auto coef = [](std::span<const Real> x, std::span<Real> v) {
        Real s = 2;
        for (std::size_t a = 0; a < x.size(); ++a) s += 0.5 * std::sin(2 * test::pi * x[a] + 0.3 * a);
        v[0] = s;
    };
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (int order : {4, 6})
                for (bool mapped : {false, true}) {
                    if (n == 3 && (order == 6 || m != GridMapping::straight_on_primal())) continue;
                    // Room for the stencil width on every rank.
                    const int sw = order / 2 - 1;
                    const PetscInt N = std::max<PetscInt>(order, (n == 1 ? size : std::min(size, 2)) * sw);
                    std::shared_ptr<const DiscreteManifold> M;
                    if (mapped) {
                        const test::mapped::Perturbed pm{n, 0.06};
                        M = test::mapped::analytic_manifold(n, {true, true, true}, [&](auto& o) {
                            o.map = pm.map();
                            o.jacobian = pm.jacobian();
                        }, {N, N, N}, m, sw);
                    } else {
                        M = test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, {true, true, true}, m, sw);
                    }
                    const auto w = Material::from_function(M->geometry_ptr(), coef, 1, {});
                    for (auto v : {CollocationVariant::Mass, CollocationVariant::CrossPaired}) {
                        const HodgeOptions h = HodgeOptions::collocation(order, v);
                        const std::string name = std::string("collocation") + std::to_string(order) +
                                                 (v == CollocationVariant::Mass ? " mass" : " cross") +
                                                 (mapped ? " mapped" : "");
                        for (int k = 0; k <= n; ++k)
                            for (Orientation o : orientations) {
                                const auto V = M->space(k, o);
                                const auto L = [&](const char* op) { return label(n, m, true, kname(op, k, o) + " " + name); };
                                for (const MaterialPtr& mat : {MaterialPtr{}, MaterialPtr{w}}) {
                                    const auto S = HodgeStar::create(V, h, mat);
                                    test::ContractOptions c;
                                    c.assembled = S->is_sparse();
                                    c.tol = S->is_sparse() ? 1e-11 : 1e-8;
                                    check_linear_contract(S, L(mat ? "material star" : "star"), c);
                                }
                                if (n == 3) continue;
                                test::ContractOptions solve;
                                solve.assembled = false;
                                solve.tol = 1e-8;
                                check_linear_contract(hodge_laplacian(V, h), L("hodge_laplacian"), solve);
                                if (k > 0) check_linear_contract(codifferential(V, h), L("codifferential"), solve);
                                if (v == CollocationVariant::CrossPaired && V->cells().complex == Complex::Primal)
                                    check_linear_contract(HodgeStar::create(V, h)->cross_pairing(), L("cross_pairing"));
                            }
                        const auto T = M->space(FormType{0, primal_of(m), Bundle::tangent(n)});
                        const auto S = HodgeStar::create(T, h);
                        test::ContractOptions c;
                        c.assembled = S->is_sparse();
                        c.tol = S->is_sparse() ? 1e-11 : 1e-8;
                        check_linear_contract(S, label(n, m, true, "tangent-valued star " + name), c);
                    }
                }
    // With walls on every axis (1D and 2D): the rectilinear box with the
    // UniformDual layout and the perturbed unit square with UniformPrimal,
    // at the smallest cell counts of the tables.
    for (int n = 1; n <= 2; ++n)
        for (const auto& m : mappings)
            for (int order : {4, 6})
                for (bool mapped : {false, true}) {
                    const auto layout = mapped ? stag::AxisLayout::UniformPrimal : stag::AxisLayout::UniformDual;
                    const PetscInt N = std::max<PetscInt>(detail::collocation_walls(layout, order).min_cells,
                                                          n == 1 ? size : std::min(size, 2));
                    std::shared_ptr<const DiscreteManifold> M;
                    if (mapped) {
                        const test::mapped::Perturbed pm{n, 0.04};
                        M = test::mapped::analytic_manifold(n, {false, false, false}, [&](auto& o) {
                            o.map = pm.map();
                            o.jacobian = pm.jacobian();
                        }, {N, N, N}, m, 1);
                    } else {
                        M = test::make_box_manifold(n, {N, N + 1, N}, {1.3, 0.8, 1}, {false, false, false}, m, 1,
                                                    {layout, layout, layout});
                    }
                    for (auto v : {CollocationVariant::Mass, CollocationVariant::CrossPaired}) {
                        const HodgeOptions h = HodgeOptions::collocation(order, v);
                        const std::string name = std::string("walled collocation") + std::to_string(order) +
                                                 (v == CollocationVariant::Mass ? " mass" : " cross") +
                                                 (mapped ? " mapped" : "");
                        for (int k = 0; k <= n; ++k)
                            for (Orientation o : orientations) {
                                const auto V = M->space(k, o);
                                const auto L = [&](const char* op) { return label(n, m, false, kname(op, k, o) + " " + name); };
                                const auto S = HodgeStar::create(V, h);
                                test::ContractOptions c;
                                c.assembled = S->is_sparse();
                                c.tol = S->is_sparse() ? 1e-11 : 1e-8;
                                check_linear_contract(S, L("star"), c);
                                test::ContractOptions solve;
                                solve.assembled = false;
                                solve.tol = 1e-8;
                                check_linear_contract(hodge_laplacian(V, h), L("hodge_laplacian"), solve);
                                if (v == CollocationVariant::CrossPaired && V->cells().complex == Complex::Primal)
                                    check_linear_contract(HodgeStar::create(V, h)->cross_pairing(), L("cross_pairing"));
                                // The boundary star (both hosts), 2D.
                                if (n == 2 && k < n) {
                                    const auto Bs = BoundaryHodgeStar::create(V->boundary_space(), h);
                                    test::ContractOptions bc;
                                    bc.assembled = V->cells().complex == Complex::Primal;
                                    bc.tol = bc.assembled ? 1e-11 : 1e-8;
                                    check_linear_contract(Bs, L("boundary star"), bc);
                                }
                            }
                    }
                }
    // The Collocated and Split metric stencils on the perturbed periodic map
    // (2D at orders 4 and 6, 3D at order 4), both variants: the stars, with a
    // smooth full tensor on 1-forms (or 2-forms in 3D, the flux reading), and
    // the Hodge Laplacian (2D).
    for (int n = 2; n <= 3; ++n)
        for (int order : {4, 6}) {
            if (n == 3 && order == 6) continue;
            const auto& m = GridMapping::straight_on_primal();
            const int sw = order / 2 - 1;
            const PetscInt N = std::max<PetscInt>(order, std::min(size, 2) * sw);
            const test::mapped::Perturbed pm{n, 0.06};
            const auto M = test::mapped::analytic_manifold(n, {true, true, true}, [&](auto& o) {
                o.map = pm.map();
                o.jacobian = pm.jacobian();
            }, {N, N, N}, m, sw);
            const int nt = n * (n + 1) / 2;
            const auto tensor = [n](std::span<const Real> x, std::span<Real> v) {
                const Real s = 0.3 * std::sin(2 * test::pi * x[0]);
                std::size_t c = 0;
                for (int a = 0; a < n; ++a)
                    for (int b = a; b < n; ++b) v[c++] = a == b ? 2 + s + 0.2 * a : 0.1 * (a + b) * std::cos(2 * test::pi * x[1]);
            };
            for (auto st : {MetricStencil::Collocated, MetricStencil::Split})
                for (auto v : {CollocationVariant::Mass, CollocationVariant::CrossPaired}) {
                    const HodgeOptions h = HodgeOptions::collocation(order, v, st);
                    const std::string name = std::string("collocation") + std::to_string(order) +
                                             (st == MetricStencil::Collocated ? " collocated" : " split") +
                                             (v == CollocationVariant::Mass ? " mass" : " cross");
                    for (int k = 0; k <= n; ++k)
                        for (Orientation o : orientations) {
                            const auto V = M->space(k, o);
                            const auto L = [&](const char* op) { return label(n, m, true, kname(op, k, o) + " " + name); };
                            const auto S = HodgeStar::create(V, h);
                            test::ContractOptions c;
                            c.assembled = S->is_sparse();
                            c.tol = S->is_sparse() ? 1e-11 : 1e-8;
                            check_linear_contract(S, L("star"), c);
                            const int ds = o == Orientation::Straight ? k : n - k;
                            if (ds == n - 1 && n - 1 >= 1) {
                                MaterialOptions mo;
                                mo.reading = FieldKind::NMinusOneForm;
                                const auto K = Material::from_function(M->geometry_ptr(), tensor, nt, mo);
                                const auto SK = HodgeStar::create(V, h, K);
                                c.assembled = SK->is_sparse();
                                check_linear_contract(SK, L("tensor star"), c);
                            }
                            if (n == 3) continue;
                            test::ContractOptions solve;
                            solve.assembled = false;
                            solve.tol = 1e-8;
                            check_linear_contract(hodge_laplacian(V, h), L("hodge_laplacian"), solve);
                        }
                }
        }
}

TEST(Contract, DualSideCollocationHodgeStars)
{
    // The collocation star with the metric on the dual side of every pair
    // (sparse_from = Complex::Dual), orders 4 and 6, both variants, on the
    // perturbed periodic map (1D to 3D, 3D at order 4, the stars only) and
    // on the perturbed box with walls (1D and 2D, both layouts): the stars
    // with and without a scalar material, the codifferential and Hodge
    // Laplacian built from them and the cross pairing.
    const auto coef = [](std::span<const Real> x, std::span<Real> v) {
        Real s = 2;
        for (std::size_t a = 0; a < x.size(); ++a) s += 0.5 * std::sin(2 * test::pi * x[a] + 0.3 * a);
        v[0] = s;
    };
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    for (bool walls : {false, true})
        for (int n = 1; n <= 3; ++n)
            for (const auto& m : mappings)
                for (int order : {4, 6}) {
                    if (n == 3 && (walls || order == 6 || m != GridMapping::straight_on_primal())) continue;
                    const auto layout = order == 4 ? stag::AxisLayout::UniformPrimal : stag::AxisLayout::UniformDual;
                    const int sw = walls ? 1 : order / 2 - 1;
                    const PetscInt split = n == 1 ? size : std::min(size, 2);
                    const PetscInt N = walls ? std::max<PetscInt>(detail::collocation_walls(layout, order).min_cells, split)
                                             : std::max<PetscInt>(order, split * sw);
                    const test::mapped::Perturbed pm{n, walls ? 0.04 : 0.06};
                    const auto M = test::mapped::analytic_manifold(n, {!walls, !walls, !walls}, [&](auto& o) {
                        o.map = pm.map();
                        o.jacobian = pm.jacobian();
                        for (auto& l : o.layout) l = layout;
                    }, {N, N, N}, m, sw);
                    const auto w = Material::from_function(M->geometry_ptr(), coef, 1, {});
                    for (auto v : {CollocationVariant::Mass, CollocationVariant::CrossPaired}) {
                        HodgeOptions h = HodgeOptions::collocation(order, v);
                        for (auto& s : h.sparse_from) s = Complex::Dual;
                        const std::string name = std::string("dual-side collocation") + std::to_string(order) +
                                                 (v == CollocationVariant::Mass ? " mass" : " cross");
                        for (int k = 0; k <= n; ++k)
                            for (Orientation o : orientations) {
                                const auto V = M->space(k, o);
                                const auto L = [&](const char* op) {
                                    return label(n, m, !walls, kname(op, k, o) + " " + name);
                                };
                                for (const MaterialPtr& mat : {MaterialPtr{}, MaterialPtr{w}}) {
                                    const auto S = HodgeStar::create(V, h, mat);
                                    test::ContractOptions c;
                                    c.assembled = S->is_sparse();
                                    c.tol = S->is_sparse() ? 1e-11 : 1e-8;
                                    check_linear_contract(S, L(mat ? "material star" : "star"), c);
                                }
                                if (n == 3) continue;
                                test::ContractOptions solve;
                                solve.assembled = false;
                                solve.tol = 1e-8;
                                check_linear_contract(hodge_laplacian(V, h), L("hodge_laplacian"), solve);
                                if (k > 0) check_linear_contract(codifferential(V, h), L("codifferential"), solve);
                                if (v == CollocationVariant::CrossPaired && V->cells().complex == Complex::Dual)
                                    check_linear_contract(HodgeStar::create(V, h)->cross_pairing(), L("cross_pairing"));
                            }
                    }
                }
}

TEST(Contract, DiscreteGeometricHodgeStars)
{
    // The same for the discrete geometric star.
    check_cell_scheme_contract(HodgeScheme::DiscreteGeometric, "dg");
}

TEST(Contract, MetricAveragedHodgeStars)
{
    // The same for the metric-averaged star, with the metric on the primal
    // side (the default) and on the dual side of every pair.
    check_cell_scheme_contract(HodgeScheme::MetricAveraged, "ma");
    HodgeOptions dual(HodgeScheme::MetricAveraged);
    for (auto& s : dual.sparse_from) s = Complex::Dual;
    check_cell_scheme_contract(dual, "ma dual-side");
}

TEST(Contract, CurvedBoundaryHodgeStars)
{
    // The boundary stars of the cell schemes on a sheared box (planar,
    // non-orthogonal faces), every degree and host: the sparse direction
    // assembled, the inverse direction matrix free. The MGD Galerkin stars
    // (orders 4 and 6) on 8 cells per axis.
    const Real A[3][3] = {{1.0, 0.3, -0.2}, {0.1, 0.9, 0.25}, {-0.15, 0.2, 1.1}};
    const HodgeOptions schemes[] = {HodgeOptions(HodgeScheme::Galerkin), HodgeOptions(HodgeScheme::DiscreteGeometric),
                                    HodgeOptions(HodgeScheme::MetricAveraged), HodgeOptions::mgd(4),
                                    HodgeOptions::mgd(6)};
    for (int n = 2; n <= 3; ++n)
        for (const HodgeOptions& scheme : schemes) {
            const PetscInt N = scheme.effective_order() > 2 ? 8 : 4;
            const auto M = test::mapped::analytic_manifold(n, {false, false, false}, [&](auto& o) {
                o.map = test::mapped::per_point(n, [n, &A](const Real* xi, Real* x) {
                    for (int a = 0; a < n; ++a) {
                        x[a] = 0;
                        for (int b = 0; b < n; ++b) x[a] += A[a][b] * xi[b];
                    }
                }, n);
            }, {N, N, N});
            for (int k = 0; k < n; ++k)
                for (Orientation o : orientations) {
                    const auto S = BoundaryHodgeStar::create(M->boundary_space(k, o), scheme);
                    const bool dense = !S->is_diagonal() && S->domain()->cells().complex == Complex::Dual;
                    test::ContractOptions c;
                    c.assembled = !dense;
                    c.tol = dense ? 1e-8 : 1e-11;
                    check_linear_contract(S, label(n, GridMapping::straight_on_primal(), false,
                                                   kname(("boundary star " + S->name()).c_str(), k, o)),
                                          c);
                }
        }
}

TEST(Contract, CurvilinearInteriorProducts)
{
    // The extrusion on a curved map (reference grid, J^{-1} velocities, det J
    // fluxes): every capability of the interior product, the Lie derivative
    // and the velocity gradient, periodic and with walls, both velocity
    // representations.
    namespace mp = test::mapped;
    for (int n = 2; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (const auto& m : mappings) {
                const auto M = periodic ? mp::analytic_manifold(n, {true, true, true}, [&](auto& o) {
                    const mp::Perturbed P{n, Real(0.1)};
                    o.map = P.map();
                    o.jacobian = P.jacobian();
                }, {6, 6, 6}, m, 3)
                                        : mp::analytic_manifold(n, {false, false, false}, [&](auto& o) {
                                              mp::annulus(n, o);
                                              o.map = mp::polar(n);
                                          }, {8, 8, 8}, m, 4); // width 4 on each of 2 ranks along an axis
                for (bool flux : {true, false}) {
                    const auto XS = flux ? M->space(n - 1, Orientation::Twisted)
                                         : M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
                    Form X = test::random_form(XS);
                    for (int k = 1; k <= n; ++k)
                        for (Orientation o : orientations) {
                            const auto V = M->space(k, o);
                            const Form a = test::random_form(V);
                            const std::string base = "curved " + label(n, m, periodic,
                                                                       (flux ? "flux " : "vector ") +
                                                                           kname("i_X on ", k, o));
                            const auto c = InteriorProduct::create(XS, V, ExtrusionScheme::centered(4));
                            check_linear_contract(c->fix_left(X), base + " centered fix_left");
                            check_linear_contract(c->fix_right(a), base + " centered fix_right");
                            check_linear_contract(InteriorProduct::create(XS, V, ExtrusionScheme::weno(5))
                                                      ->linearization(X, a),
                                                  base + " weno5 linearization");
                        }
                    if (flux)
                        for (int k = 0; k <= n; ++k) {
                            const auto V = M->space(k, Orientation::Straight);
                            test::check_nonlinear_contract(*LieDerivative::create(X, V, ExtrusionScheme::weno(3)),
                                                           test::random_form(V),
                                                           "curved " + label(n, m, periodic,
                                                                             "Lie derivative k=" + std::to_string(k)));
                        }
                    // The velocity gradient (reference differences, chain rule
                    // with J^{-1}) and the gradient fiber term it feeds.
                    const std::string rep = flux ? "flux " : "vector ";
                    for (int k = 0; k <= n; ++k)
                        for (Orientation o : orientations)
                            check_linear_contract(VelocityGradient::create(XS, M->space(k, o)),
                                                  "curved " + label(n, m, periodic,
                                                                    rep + kname("velocity gradient to ", k, o)));
                    const auto TV = M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
                    test::check_nonlinear_contract(*LieDerivative::create(X, TV, ExtrusionScheme::centered()),
                                                   test::random_form(TV),
                                                   "curved " + label(n, m, periodic, rep + "bundle Lie derivative"));
                }
            }
}

TEST(Contract, GeometricCarrier)
{
    // ExtrusionOptions::geometric_carrier on curved maps (physical densities, physical fluxes): the frozen and
    // linear interior products of scalar twisted n-forms, the derivative in X, the Lie derivative, and an
    // offset reference with supplied faces and the positive bound, periodic and on a terrain-following box with
    // walls, both velocity representations.
    namespace mp = test::mapped;
    auto geo = [](std::shared_ptr<const ExtrusionScheme> s, FaceBound bound = FaceBound::None) {
        auto o = s->options();
        o.geometric_carrier = true;
        o.bound = bound;
        return ExtrusionScheme::create(o);
    };
    for (int n = 2; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (const auto& m : mappings) {
                std::array<bool, 3> per{true, true, true};
                if (!periodic) per[std::size_t(n - 1)] = false;
                const auto M = mp::analytic_manifold(n, per, [&](auto& o) {
                    if (periodic) {
                        const mp::Perturbed P{n, Real(0.1)};
                        o.map = P.map();
                        o.jacobian = P.jacobian();
                    } else {
                        const mp::Terrain T{n};
                        o.map = T.map();
                        o.jacobian = T.jacobian();
                    }
                }, {6, 6, 6}, m, 3);
                const auto V = M->space(n, Orientation::Twisted);
                if (!periodic && V->cells().complex == Complex::Dual) continue;
                for (bool flux : {true, false}) {
                    const auto XS = flux ? M->space(n - 1, Orientation::Twisted)
                                         : M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
                    const Form X = test::random_form(XS), a = test::random_form(V);
                    const std::string base =
                        "geometric " + label(n, m, periodic, std::string(flux ? "flux " : "vector ") + "i_X on n-forms");
                    const auto c = InteriorProduct::create(XS, V, geo(ExtrusionScheme::centered(4)));
                    check_linear_contract(c->fix_left(X), base + " centered fix_left");
                    check_linear_contract(c->fix_right(a), base + " centered fix_right");
                    const auto w = InteriorProduct::create(XS, V, geo(ExtrusionScheme::weno(5)));
                    check_linear_contract(w->linearization(X, a), base + " weno5 linearization");
                    check_linear_contract(w->approximate_jacobian_left(X, a), base + " weno5 derivative in X");
                    Form ref = test::random_form(V);
                    VecShift(ref.global_vec(), 3);
                    Form faces = w->range()->zeros();
                    faces.fill(1.5);
                    const auto sup = InteriorProduct::create(XS, V, geo(ExtrusionScheme::weno(5), FaceBound::Positive),
                                                             ReferenceState{&ref, ReferenceFace::Supplied, nullptr, &faces});
                    check_linear_contract(sup->linearization(X, a), base + " positive supplied reference linearization");
                    if (flux)
                        test::check_nonlinear_contract(*LieDerivative::create(X, V, geo(ExtrusionScheme::weno(3))), a,
                                                       base + " Lie derivative");
                }
            }
}

namespace {
// The velocity gradient and Lie derivatives of tangent- and cotangent-valued
// forms in n dimensions, on the grid kinds that pass `select`. Split into
// several tests: compiled with a cold kernel cache (the weekly CI run), the
// whole sweep took over three hours as one test (the 3D bounded grids build
// kernels of 2-3 MB of source), holding its CTest shard past the job's time
// limit.
template <class Select>
void check_bundle_operators(int n, Select select)
{
    for (const auto& [periodic, layout] : test::grid_kinds) {
        if (!select(periodic, layout)) continue;
        const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, GridMapping::straight_on_primal(), 1,
                                           PETSC_COMM_WORLD, 3, layout);
        for (bool flux : {true, false}) {
            const auto XS = flux ? M->space(n - 1, Orientation::Twisted)
                                 : M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
            const Form X = test::random_form(XS);
            const std::string rep = flux ? "flux " : "vector ";
            for (int k = 0; k <= n; ++k)
                for (Orientation o : orientations)
                    check_linear_contract(VelocityGradient::create(XS, M->space(k, o)),
                                          label(n, GridMapping::straight_on_primal(), periodic,
                                                rep + kname("velocity gradient to ", k, o)));
            for (const auto& bundle : {Bundle::tangent(n), Bundle::cotangent(n, Orientation::Twisted)})
                for (int k = 0; k <= n; ++k)
                    for (auto scheme : {ExtrusionScheme::centered(), ExtrusionScheme::weno(5)}) {
                        const auto V = M->space(FormType{k, Orientation::Straight, bundle});
                        const Form a = test::random_form(V);
                        test::check_nonlinear_contract(
                            *LieDerivative::create(X, V, scheme), a,
                            label(n, GridMapping::straight_on_primal(), periodic,
                                  rep + "bundle Lie derivative k=" + std::to_string(k) + " " + scheme->name()));
                    }
        }
    }
}
} // namespace

TEST(Contract, BundleOperators1D)
{
    check_bundle_operators(1, [](bool, stag::AxisLayout) { return true; });
}

TEST(Contract, BundleOperators2DPeriodic)
{
    check_bundle_operators(2, [](bool periodic, stag::AxisLayout) { return periodic; });
}

TEST(Contract, BundleOperators2DBounded)
{
    check_bundle_operators(2, [](bool periodic, stag::AxisLayout) { return !periodic; });
}

TEST(Contract, BundleOperators3DPeriodic)
{
    check_bundle_operators(3, [](bool periodic, stag::AxisLayout) { return periodic; });
}

TEST(Contract, BundleOperators3DBoundedUniformPrimal)
{
    check_bundle_operators(3, [](bool periodic, stag::AxisLayout l) { return !periodic && l == stag::AxisLayout::UniformPrimal; });
}

TEST(Contract, BundleOperators3DBoundedUniformDual)
{
    check_bundle_operators(3, [](bool periodic, stag::AxisLayout l) { return !periodic && l == stag::AxisLayout::UniformDual; });
}

TEST(Contract, BundleOperators3DBoundedShiftedDual)
{
    check_bundle_operators(3, [](bool periodic, stag::AxisLayout l) { return !periodic && l == stag::AxisLayout::ShiftedDual; });
}

TEST(Contract, BundleOperators3DBoundedShiftedBoth)
{
    check_bundle_operators(3, [](bool periodic, stag::AxisLayout l) { return !periodic && l == stag::AxisLayout::ShiftedBoth; });
}

TEST(Contract, PointwiseOperators)
{
    // Pointwise maps, the partial derivatives of pointwise binary
    // operations and diagonal operators, on unit cells (L = N) so that
    // random directions keep the densities in range.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                const auto M = test::make_manifold(n, 4, periodic, m, 4, PETSC_COMM_WORLD, 1, layout);
                for (int k : {0, n})
                    for (Orientation o : orientations) {
                        const auto V = M->space(k, o);
                        const auto L = [&](const char* op) { return label(n, m, periodic, kname(op, k, o)); };
                        Form x = test::random_form(V);
                        // Densities in [0.75, 1.25].
                        VecScale(x.global_vec(), 0.25);
                        VecShift(x.global_vec(), 1);
                        VecPointwiseMult(x.global_vec(), x.global_vec(), pointwise::cell_measures(V).global_vec());
                        test::check_nonlinear_contract(*PointwiseMap::create(V, PointwiseFunction::Log), x, L("log"));
                        // Half and corner cells of bounded dual grids have measures down to 1/8, where a
                        // unit direction is a large relative step for the curvature of x^-1.5.
                        test::ContractOptions small;
                        small.taylor_step = 1e-3;
                        test::check_nonlinear_contract(*PointwiseMap::power(V, -1.5), x, L("pow"), small);
                        const auto G = PointwiseBinaryMap::create(V, PointwiseBinary::Divide);
                        const Form y = pointwise::exp(x);
                        check_linear_contract(G->jacobian(0, x, y), L("divide partial 0"));
                        check_linear_contract(G->jacobian(1, x, y), L("divide partial 1"));
                        check_linear_contract(diagonal(y.copy()), L("diagonal"));
                    }
            }
}

namespace {
template <class Select>
void check_frozen_extrusion_node(int n, Select select)
{
    // The derivatives of the frozen extrusion node E(s, omega; w, beta) and of its two transposes in every
    // input, at velocities away from zero: linear operators with matrix-free transposes and assembly.
    for (const auto& m : mappings)
        for (const auto& [periodic, layout] : test::grid_kinds) {
            if (!select(periodic, layout)) continue;
            const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 3, layout);
            const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
            Form X = test::random_form(XS);
            VecScale(X.global_vec(), 0.25);
            VecShift(X.global_vec(), 1);
            const Form w = test::random_form(XS), a = test::random_form(V), b = test::random_form(V);
            Form rho = test::random_form(V);
            VecScale(rho.global_vec(), 0.25);
            VecShift(rho.global_vec(), 1);
            for (const char* spec : {"upwind", "weno:5:jiang_shu:eps=1e-2", "weno5", "tanh:weno:5:z:eps=1e-2",
                                     "positive:weno:5:jiang_shu:eps=1e-2", "mixing:weno:5:jiang_shu:eps=1e-2",
                                     "volume:weno:5:jiang_shu:eps=1e-2",
                                     "block:positive:weno:3:jiang_shu:eps=1e-2"}) {
                // "weno5": the domain-mean epsilon, with its chain rule in omega; "tanh:": a smooth switch,
                // with a derivative in the side; "positive:": a face bound at
                // velocity order 4, whose clip of the product correction reads the side; "mixing:": a
                // mixing ratio with the carrier's face bound at velocity order 4, the carrier as input 4;
                // "volume:": the volume form as the carrier, with the bounds over the block of a cell;
                // "block:": on block stencils (the limiter's node), 1D and 2D on the primal complex with
                // uniform primal cells.
                std::string sp = spec;
                const bool block = sp.rfind("block:", 0) == 0;
                if (block && (n == 3 || V->cells().complex != Complex::Primal || layout != stag::AxisLayout::UniformPrimal))
                    continue;
                if (block) sp = sp.substr(6);
                const bool smooth = sp.rfind("tanh:", 0) == 0, positive = sp.rfind("positive:", 0) == 0;
                const bool mixing = sp.rfind("mixing:", 0) == 0, volume = sp.rfind("volume:", 0) == 0;
                // 3D: FrozenExtrusion.FaceBounds and FrozenExtrusion.MixingRatios (the cost of assembly). No
                // mixing ratio on cut cells.
                if ((positive || mixing || volume) && n == 3) continue;
                if ((mixing || volume) && !periodic && V->cells().complex != Complex::Primal) continue;
                if (smooth) sp = sp.substr(5);
                if (positive) sp = sp.substr(9);
                if (mixing || volume) sp = sp.substr(7);
                ExtrusionScheme::Options o;
                test::apply_recon_spec(sp, o);
                if (smooth) {
                    o.upwind_switch = UpwindSwitch::Tanh;
                    o.switch_width = 0.5;
                    o.velocity_order = 4;
                }
                if (block) o.stencil = ExtrusionStencil::Block;
                if (positive || mixing) {
                    o.bound = FaceBound::Positive;
                    o.bound_kappa = 1.2;
                    o.velocity_order = 4;
                }
                if (mixing) o.ratio_neighbourhood = RatioNeighbourhood::Axis;
                if (volume) {
                    o.velocity_order = 4;
                    o.ratio_neighbourhood = RatioNeighbourhood::Block;
                }
                const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::create(o),
                                                        mixing   ? MixingRatio{&rho}
                                                        : volume ? MixingRatio::volume()
                                                                 : MixingRatio{});
                const Form y = test::random_form(ip->range());
                std::vector<const Form*> at[3] = {{&X, &a, &w, &b}, {&X, &a, &b, &y}, {&X, &a, &w, &y}};
                if (mixing)
                    for (auto& x : at) x.push_back(&rho);
                const FrozenExtrusionPart parts[3] = {FrozenExtrusionPart::Value,
                                                      FrozenExtrusionPart::TransposeInVelocity,
                                                      FrozenExtrusionPart::TransposeInForm};
                for (int p = 0; p < 3; ++p) {
                    const auto E = ip->frozen_extrusion(parts[p]);
                    for (int k = 0; k < E->num_inputs(); ++k)
                        check_linear_contract(E->piecewise_derivative(k, at[p]),
                                              label(n, m, periodic,
                                                    std::string("frozen extrusion ") + spec + " part " +
                                                        std::to_string(p) + " input " + std::to_string(k)),
                                              {.kernels = periodic || !block}); // blocks at walls: hand-written
                }
            }
        }
}
} // namespace

DECLIB_CONTRACT_PER_GRID(FrozenExtrusionNode, check_frozen_extrusion_node)

TEST(Contract, ComposedOperators)
{
    // Composed operators as linear, bilinear and nonlinear operators, the
    // partial derivatives of an operator of two arguments, and the block
    // Jacobians of operators with several outputs.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 3, layout);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const Form Xf = test::random_form(XS);
                const Expr X = Expr::parameter(Xf, "X"), Xa = Expr::argument(XS, "X");
                const auto L = [&](const std::string& what) { return label(n, m, periodic, "composed " + what); };
                for (int k = 1; k <= n; ++k)
                    for (Orientation o : orientations) {
                        const auto V = M->space(k, o);
                        const Form af = test::random_form(V);
                        const Expr a = Expr::argument(V, "a");
                        const auto up = InteriorProduct::create(XS, V, ExtrusionScheme::upwind());
                        const auto ce = InteriorProduct::create(XS, V, ExtrusionScheme::centered());
                        const auto d = ExteriorDerivative::create(up->range());
                        const auto lin = ComposedOperator::create((*d)((*up)(X, a)) + 2.0 * a, {a});
                        check_linear_contract(lin->as_linear(), L(kname("d i_X + 2 on ", k, o)));
                        // Not bilinear: the a/2 term does not depend on X.
                        const auto bil = ComposedOperator::create((*d)((*ce)(Xa, a)) - a * 0.5, {Xa, a});
                        EXPECT_EQ(bil->structure(), Structure::Nonlinear);
                        const auto bi = ComposedOperator::create((*d)((*ce)(Xa, a)), {Xa, a})->as_bilinear();
                        test::check_bilinear_contract(bi, Xf, af, L(kname("d i_X on ", k, o)));
                        const std::vector<const Form*> x{&Xf, &af};
                        check_linear_contract(bil->jacobian(x, 0), L(kname("d i_X - a/2 partial X on ", k, o)));
                        check_linear_contract(bil->jacobian(x, 1), L(kname("d i_X - a/2 partial a on ", k, o)));
                        const auto we = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5));
                        const auto nl = ComposedOperator::create((*d)((*we)(X, a)) + a, {a})->as_nonlinear();
                        test::check_nonlinear_contract(*nl, af, L(kname("d i_X(weno) + 1 on ", k, o)));
                        // Block operators: Jacobians of several outputs, linear
                        // operators of several outputs and bilinear Jacobians.
                        const auto two = ComposedOperator::create({(*d)((*ce)(Xa, a)) - a * 0.5, (*ce)(Xa, a)}, {Xa, a});
                        MultiForm xm(two->domains());
                        xm[0] = Xf.copy();
                        xm[1] = af.copy();
                        test::check_multi_contract(two->jacobian(xm), L(kname("two-output Jacobian on ", k, o)));
                        test::check_multi_contract(ComposedOperator::create({(*up)(X, a), 2.0 * a}, {a})->as_multi_linear(),
                                                   L(kname("two-output linear on ", k, o)));
                        test::check_multi_contract(ce->jacobian(Xf, af), L(kname("i_X Jacobian on ", k, o)));
                        test::check_multi_contract(we->approximate_jacobian(Xf, af),
                                                   L(kname("i_X(weno) approximate Jacobian on ", k, o)));
                    }
                // Pointwise nodes and wedges with shared nodes, on 0-forms.
                const auto V0 = M->space(0, Orientation::Straight);
                const auto w00 = Wedge::create(V0, V0, CupProduct::create());
                Form x = test::random_form(V0);
                VecScale(x.global_vec(), 0.25);
                VecShift(x.global_vec(), 1);
                const Expr f = Expr::argument(V0, "f");
                const Expr ff = (*w00)(f, f);
                const auto G = ComposedOperator::create(pointwise::log(ff) * f + ff / f, {f});
                test::check_nonlinear_contract(*G->as_nonlinear(), x, L("pointwise and wedge"));
                // Derivative graphs: tangent against adjoint, and the second-order adjoint.
                {
                    SCOPED_TRACE(L("pointwise and wedge derivative graphs"));
                    const Form v = test::random_form(V0), u = test::random_form(V0), w = test::random_form(V0);
                    EXPECT_EQ(G->derivative_quality(2), DerivativeQuality::Exact);
                    EXPECT_LT(check_adjoint(*G, x, v, w), 1e-12);
                    const auto r = check_second_derivative(*G, x, v, u, w, 1e-2, 6);
                    EXPECT_LT(r.symmetry, 1e-12);
                    int quadratic = 0;
                    for (std::size_t i = 1; i < r.remainders.size(); ++i)
                        if (r.remainders[i - 1] / r.remainders[i] > 3.5) ++quadratic;
                    EXPECT_GE(quadratic, 4);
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

TEST(Contract, SkewAndAdjointTransport)
{
    // The skew-symmetric Lie derivative (its linear part, affine with inflow
    // data) and the pairing adjoint of the interior product.
    for (int n = 1; n <= 2; ++n)
        for (const auto& m : mappings)
            for (const bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 3);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const Form X = test::random_form(XS);
                const auto V = M->space(0, primal_of(m));
                for (const SkewInflow inflow : {SkewInflow::Sat, SkewInflow::Strong}) {
                    const auto L = SkewLieDerivative::create(X, V, ExtrusionScheme::centered(), inflow);
                    test::check_nonlinear_contract(*L, test::random_form(V), label(n, m, periodic, L->name()));
                }
                for (int k = 1; k <= n; ++k)
                    for (const Orientation o : orientations) {
                        const auto ip = InteriorProduct::create(XS, M->space(k, o), ExtrusionScheme::centered(4));
                        check_linear_contract(ip->adjoint()->fix_left(X),
                                              label(n, m, periodic, kname("i_X adjoint on ", k, o)));
                    }
            }
}

// The largest derivatives of the library (hundreds of thousands of operations): a test per grid, a quarter of an hour
// each on one rank.
TEST(Contract, LimitedTransport3DPeriodic)
{
    check_limited_transport(3, [](bool periodic, stag::AxisLayout) { return periodic; });
}

TEST(Contract, LimitedTransport3DBoundedUniformPrimal)
{
    check_limited_transport(3, [](bool periodic, stag::AxisLayout l) { return !periodic && l == stag::AxisLayout::UniformPrimal; });
}

TEST(Contract, LimitedTransport3DBoundedUniformDual)
{
    check_limited_transport(3, [](bool periodic, stag::AxisLayout l) { return !periodic && l == stag::AxisLayout::UniformDual; });
}

TEST(Contract, LimitedTransport3DBoundedShiftedDual)
{
    check_limited_transport(3, [](bool periodic, stag::AxisLayout l) { return !periodic && l == stag::AxisLayout::ShiftedDual; });
}

TEST(Contract, LimitedTransport3DBoundedShiftedBoth)
{
    check_limited_transport(3, [](bool periodic, stag::AxisLayout l) { return !periodic && l == stag::AxisLayout::ShiftedBoth; });
}
