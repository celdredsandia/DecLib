// Cost of derivatives relative to the evaluation.
//
// Three parts, chosen with -part (ops, transposes, tendency, newton or all):
//
//   ops        One composed operator per library operator. For each: the time
//              of an evaluation, and of the tangent, adjoint and second-order
//              adjoint operators (ComposedOperator::tangent_operator() etc.)
//              and of the Jacobian-vector and vector-Jacobian sweeps
//              (apply_jacobian(), apply_jacobian_transpose()) as multiples of
//              it; the time to build the three derivative operators (with
//              their first application); and the assembly of the Jacobian
//              and of the Jacobian of the adjoint graph, as multiples of an
//              evaluation, with the Jacobian assembly also in milliseconds.
//              With -evaluation both (the default) every graph gets one row
//              per evaluation: node by node ("node") and with generated
//              kernels ("comp", ComposedOptions{Evaluation::Compiled}); the
//              multiples are of that row's own evaluation. A compiled row's
//              build time includes compiling the derivative operators'
//              kernels unless the kernel cache already holds them.
//   transposes The partial applications of the bilinear operators and of
//              their partial transposes (transpose_left()): application and
//              assembly. The transposes assemble by coloring.
//   tendency   The same as ops for shallow-water tendencies: in vector-invariant
//              form, h_t = -d i_X h, u_t = -i_X d u - d(K + g *h), with
//              X = *u and K = *(u ^ X) / 2 (2D), with centered, WENO5-Z or TENO5 mass
//              fluxes; and the TRiSK form with the potential vorticity q as an
//              input, h_t = -d(r F), u_t = -(Q(q) F + r dB), F the energy-consistent
//              mass flux, B = *(K + g h), APVM edge values and the WENO5 ratio r.
//   startup    For the graphs of ops and tendency: the time to the first
//              result, building the graph and applying it once, node by node
//              and compiled, then the time of one evaluation of each and the
//              number of evaluations after which compiling has paid for
//              itself; the same for the tangent and adjoint operators (built
//              from the graph and applied once, then one application of
//              each). With a kernel cache that does not hold the kernels yet
//              (DECLIB_KERNEL_CACHE set to an empty directory) the compiled
//              times include compiling; run twice to see them with the
//              cache warm. Not part of all.
//   newton     One implicit Euler step of h_t + d i_X h = 0 (X fixed, CFL 2)
//              for piecewise-smooth reconstructions: Picard
//              (JacobianMode::Approximate), Jacobian-free Newton-Krylov with
//              the Picard preconditioner (FiniteDifference) and Newton with
//              the active-branch Jacobian (Piecewise); iterations and time,
//              with PETSc's default line search. The linear solves are GMRES
//              preconditioned by LU (MUMPS) unless -pc_type is set.
//
// Options:
//
//   -dim 2          dimension (2 or 3; the tendency is 2D only)
//   -N 64           cells per axis
//   -reps 10        applications per timing (the mean is reported)
//   -part all       ops | transposes | tendency | newton | startup | all
//   -evaluation both  pernode | compiled | both (ops, tendency)
//   -only <text>    ops: only the graphs whose name contains <text>
//   -blocks         also time the assembly of every block of the Jacobian of
//                   the adjoint graph (ops, tendency)
//   -explain        ops, tendency: print ComposedOperator::explain() of the graph and of its
//                   adjoint operator before each compiled row
//   -skip_node_assembly  ops, tendency: no assembly columns in the node-by-node rows
//                   (nodes without an assembly path assemble column by
//                   column through MatComputeOperator: minutes on 128^2)
//
// Run with OMP_NUM_THREADS set as wanted; times are wall-clock means, in
// milliseconds, on the periodic unit box.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <petscsnes.h>

#include <declib/declib.hpp>

using namespace declib;

namespace {

int get_int(const char* name, int def)
{
    PetscInt v = def;
    PetscOptionsGetInt(nullptr, nullptr, name, &v, nullptr);
    return static_cast<int>(v);
}

std::string get_string(const char* name, const char* def)
{
    char buf[64];
    PetscBool set = PETSC_FALSE;
    PetscOptionsGetString(nullptr, nullptr, name, buf, sizeof(buf), &set);
    return set ? std::string(buf) : std::string(def);
}

template <int Dim>
std::shared_ptr<const DiscreteManifold> box(PetscInt N, bool walls)
{
    typename stag::Topology<Dim>::Options o;
    o.cells.fill(N);
    // At walls six ghost layers: the gather-form adjoints read twice the forward reach.
    o.stencil_width = walls ? 6 : 3;
    o.boundary.fill(walls ? stag::Boundary::Ghosted : stag::Boundary::Periodic);
    auto topo = stag::Topology<Dim>::create(PETSC_COMM_WORLD, o);
    // At walls the twisted n-forms on the primal cells (the extrusion lowers primal-hosted densities there).
    return DiscreteManifold::create(topo, stag::RectilinearGeometry<Dim>::create(topo, {}),
                                    walls ? GridMapping::twisted_on_primal() : GridMapping::straight_on_primal());
}

std::shared_ptr<const DiscreteManifold> make_box(int dim, PetscInt N, bool walls = false)
{
    return dim == 3 ? box<3>(N, walls) : box<2>(N, walls);
}

// Uniform random values in [lo, hi].
void randomize(Vec v, Real lo, Real hi, unsigned long seed)
{
    PetscRandom r;
    PetscRandomCreate(PetscObjectComm(reinterpret_cast<PetscObject>(v)), &r);
    PetscRandomSetInterval(r, lo, hi);
    PetscRandomSetSeed(r, seed);
    PetscRandomSeed(r);
    VecSetRandom(v, r);
    PetscRandomDestroy(&r);
}

MultiForm random_multi(const MultiSpacePtr& S, unsigned long seed, Real lo = 0.5, Real hi = 1.5)
{
    MultiForm x(S);
    randomize(x.global_vec(), lo, hi, seed);
    return x;
}

// Mean wall-clock time of f in milliseconds over reps calls, after one call to warm up.
double time_ms(const std::function<void()>& f, int reps)
{
    f();
    MPI_Barrier(PETSC_COMM_WORLD);
    const double t0 = MPI_Wtime();
    for (int i = 0; i < reps; ++i) f();
    MPI_Barrier(PETSC_COMM_WORLD);
    return 1e3 * (MPI_Wtime() - t0) / reps;
}

// Wall-clock time of one call of f, in milliseconds.
double once_ms(const std::function<void()>& f)
{
    MPI_Barrier(PETSC_COMM_WORLD);
    const double t0 = MPI_Wtime();
    f();
    MPI_Barrier(PETSC_COMM_WORLD);
    return 1e3 * (MPI_Wtime() - t0);
}

Linearization kind_for(DerivativeQuality q)
{
    if (q == DerivativeQuality::Exact) return Linearization::Exact;
    if (q == DerivativeQuality::Piecewise) return Linearization::Piecewise;
    return Linearization::Approximate;
}

const char* quality_name(DerivativeQuality q)
{
    switch (q) {
    case DerivativeQuality::Exact: return "exact";
    case DerivativeQuality::Piecewise: return "piecewise";
    case DerivativeQuality::Approximate: return "approx";
    case DerivativeQuality::None: return "none";
    }
    return "?";
}

// The evaluations to time, from -evaluation.
std::vector<Evaluation> evaluations()
{
    const std::string e = get_string("-evaluation", "both");
    if (e == "pernode") return {Evaluation::PerNode};
    if (e == "compiled") return {Evaluation::Compiled};
    return {Evaluation::PerNode, Evaluation::Compiled};
}

ComposedOptions with(Evaluation e)
{
    ComposedOptions o;
    o.evaluation = e;
    return o;
}

void print_header()
{
    PetscPrintf(PETSC_COMM_WORLD, "%-34s %-4s %-9s %-9s %9s %7s %7s %7s %7s %7s %9s %8s %9s %8s\n", "graph", "eval",
                "order 1", "order 2", "apply ms", "tan", "adj", "soa", "jvp", "vjp", "build ms", "asm J", "asm J ms",
                "asm adjJ");
}

bool startup_mode = false;

void print_startup_header()
{
    PetscPrintf(PETSC_COMM_WORLD, "%-34s %10s %10s %9s %9s %7s %9s %10s %10s %9s %9s %9s\n", "graph", "first node",
                "first comp", "eval node", "eval comp", "ratio", "break-even", "deriv node", "deriv comp", "tan+adj n",
                "tan+adj c", "break-even");
}

// Applications after which the compiled path has paid for its first result: (first_c - first_n) / (t_n - t_c).
std::string break_even(double first_n, double first_c, double t_n, double t_c)
{
    if (first_c <= first_n) return "0";
    if (t_c >= t_n) return "never";
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.0f", std::ceil((first_c - first_n) / (t_n - t_c)));
    return buf;
}

// One row of the startup part: times in ms of the first result and of one application, node by node and
// compiled, for the graph and for its tangent and adjoint operators.
void startup_row(const std::string& name, const std::function<ComposedPtr(const ComposedOptions&)>& make, int reps)
{
    struct Times {
        double first = 0, eval = 0, dfirst = 0, deval = 0;
        bool derivatives = false;
    };
    auto measure = [&](Evaluation e) {
        Times r;
        ComposedPtr G;
        std::optional<MultiForm> x, y;
        r.first = once_ms([&] {
            G = make(with(e));
            x.emplace(random_multi(G->domains(), 11));
            y.emplace(G->ranges());
            G->apply(*x, *y);
        });
        r.eval = time_ms([&] { G->apply(*x, *y); }, reps);
        const DerivativeQuality q1 = G->derivative_quality(1);
        if (q1 == DerivativeQuality::None) return r;
        r.derivatives = true;
        const Linearization k1 = kind_for(q1);
        ComposedPtr T, A;
        std::optional<MultiForm> xt, yt, xa, ya;
        r.dfirst = once_ms([&] {
            T = G->tangent_operator({}, k1);
            A = G->adjoint_operator({}, k1);
            xt.emplace(random_multi(T->domains(), 12));
            yt.emplace(T->ranges());
            xa.emplace(random_multi(A->domains(), 13));
            ya.emplace(A->ranges());
            T->apply(*xt, *yt);
            A->apply(*xa, *ya);
        });
        r.deval = time_ms([&] {
            T->apply(*xt, *yt);
            A->apply(*xa, *ya);
        }, reps);
        return r;
    };
    const Times n = measure(Evaluation::PerNode), c = measure(Evaluation::Compiled);
    PetscPrintf(PETSC_COMM_WORLD, "%-34s %10.1f %10.1f %9.3f %9.3f %7.2f %9s ", name.c_str(), n.first, c.first, n.eval,
                c.eval, n.eval / c.eval, break_even(n.first, c.first, n.eval, c.eval).c_str());
    if (n.derivatives && c.derivatives)
        PetscPrintf(PETSC_COMM_WORLD, "%10.1f %10.1f %9.3f %9.3f %9s\n", n.dfirst, c.dfirst, n.deval, c.deval,
                    break_even(n.dfirst, c.dfirst, n.deval, c.deval).c_str());
    else
        PetscPrintf(PETSC_COMM_WORLD, "%10s\n", "no derivative");
}

// One row: the evaluation time and the derivative costs as multiples of it
// (without the assembled Jacobians when `assemble` is false: dense ones).
void graph_row(const std::string& name, const ComposedPtr& G, int reps, bool assemble = true)
{
    const DerivativeQuality q1 = G->derivative_quality(1), q2 = G->derivative_quality(2);
    if (q1 == DerivativeQuality::None) {
        PetscPrintf(PETSC_COMM_WORLD, "%-34s no derivative\n", name.c_str());
        return;
    }
    const Linearization k1 = kind_for(q1), k2 = kind_for(q2);
    const MultiForm x = random_multi(G->domains(), 11);
    MultiForm y(G->ranges());
    const double t = time_ms([&] { G->apply(x, y); }, reps);

    ComposedPtr T, A, S;
    const double build = once_ms([&] {
        T = G->tangent_operator({}, k1);
        A = G->adjoint_operator({}, k1);
        if (q2 != DerivativeQuality::None) S = G->second_order_adjoint_operator({}, k2);
    });
    const MultiForm xt = random_multi(T->domains(), 12), xa = random_multi(A->domains(), 13);
    MultiForm yt(T->ranges()), ya(A->ranges());
    double first = once_ms([&] {
        T->apply(xt, yt);
        A->apply(xa, ya);
    });
    const double tt = time_ms([&] { T->apply(xt, yt); }, reps);
    const double ta = time_ms([&] { A->apply(xa, ya); }, reps);
    double ts = -1;
    if (S) {
        const MultiForm xs = random_multi(S->domains(), 14);
        MultiForm ys(S->ranges());
        first += once_ms([&] { S->apply(xs, ys); });
        ts = time_ms([&] { S->apply(xs, ys); }, reps);
    }
    const MultiForm v = random_multi(G->domains(), 15), w = random_multi(G->ranges(), 16);
    MultiForm jv(G->ranges()), jw(G->domains());
    const double tj = time_ms([&] { G->apply_jacobian(x, v, jv, k1); }, reps);
    const double tv = time_ms([&] { G->apply_jacobian_transpose(x, w, jw, k1); }, reps);

    // Assembled Jacobians (one assembly each, after a first one that builds the patterns).
    auto assemble_time = [&](const ComposedOperator& H, const MultiForm& at, Linearization k) {
        const MultiOpPtr J = H.jacobian(at, k);
        Mat m = J->assemble(MATAIJ);
        MatDestroy(&m);
        return once_ms([&] {
            Mat m2 = J->assemble(MATAIJ);
            MatDestroy(&m2);
        });
    };
    const double aj = assemble ? assemble_time(*G, x, k1) : -1;
    double aa = -1;
    if (S && assemble) aa = assemble_time(*A, xa, k2);
    PetscBool blocks = PETSC_FALSE;
    PetscOptionsHasName(nullptr, nullptr, "-blocks", &blocks);
    if (S && blocks) {
        const MultiOpPtr J = A->jacobian(xa, k2);
        for (std::size_t i = 0; i < J->ranges()->size(); ++i)
            for (std::size_t j = 0; j < J->domains()->size(); ++j) {
                const OpPtr b = J->block(i, j);
                if (!b) continue;
                const double tb = once_ms([&] {
                    Mat m = b->assemble(MATAIJ);
                    MatDestroy(&m);
                });
                PetscPrintf(PETSC_COMM_WORLD, "   block (%zu, %zu) %s: %.1f ms\n", i, j, b->name().c_str(), tb);
            }
    }
    const bool compiled = G->evaluation() == Evaluation::Compiled;
    PetscBool explain = PETSC_FALSE;
    PetscOptionsHasName(nullptr, nullptr, "-explain", &explain);
    if (explain && compiled)
        PetscPrintf(PETSC_COMM_WORLD, "%s\nadjoint operator:\n%s\n", G->explain().c_str(), A->explain().c_str());
    PetscPrintf(PETSC_COMM_WORLD, "%-34s %-4s %-9s %-9s %9.3f %7.2f %7.2f ", name.c_str(), compiled ? "comp" : "node",
                quality_name(q1), quality_name(q2), t, tt / t, ta / t);
    if (ts >= 0)
        PetscPrintf(PETSC_COMM_WORLD, "%7.2f ", ts / t);
    else
        PetscPrintf(PETSC_COMM_WORLD, "%7s ", "-");
    PetscPrintf(PETSC_COMM_WORLD, "%7.2f %7.2f %9.1f ", tj / t, tv / t, build + first);
    if (aj >= 0)
        PetscPrintf(PETSC_COMM_WORLD, "%8.1f %9.2f ", aj / t, aj);
    else
        PetscPrintf(PETSC_COMM_WORLD, "%8s %9s ", "-", "-");
    if (aa >= 0)
        PetscPrintf(PETSC_COMM_WORLD, "%8.1f\n", aa / t);
    else
        PetscPrintf(PETSC_COMM_WORLD, "%8s\n", "-");
}

struct Spaces {
    std::shared_ptr<const DiscreteManifold> M;
    int n;
    SpacePtr S0, S1, Sn1, Sn, T1, Tn1, Tn;
    explicit Spaces(std::shared_ptr<const DiscreteManifold> m) : M(std::move(m)), n(M->dimension())
    {
        S0 = M->space(0, Orientation::Straight);
        S1 = M->space(1, Orientation::Straight);
        Sn1 = M->space(n - 1, Orientation::Straight);
        Sn = M->space(n, Orientation::Straight);
        T1 = M->space(1, Orientation::Twisted);
        Tn1 = M->space(n - 1, Orientation::Twisted);
        Tn = M->space(n, Orientation::Twisted);
    }
};

void run_ops(const Spaces& s, int reps, PetscInt N)
{
    if (startup_mode) {
        PetscPrintf(PETSC_COMM_WORLD, "\nOperators: time to the first result and break-even (ms)\n");
        print_startup_header();
    } else {
        PetscPrintf(PETSC_COMM_WORLD, "\nOperators (times of derivatives as multiples of one evaluation)\n");
        print_header();
    }
    // -only <text>: the rows whose name contains it.
    const std::string only = get_string("-only", "");
    auto row = [&](const std::string& name, const std::function<ComposedPtr(const ComposedOptions&)>& make,
                   bool assemble = true) {
        if (!only.empty() && name.find(only) == std::string::npos) return;
        PetscBool skip = PETSC_FALSE;
        PetscOptionsHasName(nullptr, nullptr, "-skip_node_assembly", &skip);
        if (startup_mode) {
            try {
                startup_row(name, make, reps);
            } catch (const TypeError& err) {
                PetscPrintf(PETSC_COMM_WORLD, "%-34s skipped: %s\n", name.c_str(), err.what());
            }
            return;
        }
        for (const Evaluation e : evaluations()) try {
                graph_row(name, make(with(e)), reps, assemble && !(skip && e == Evaluation::PerNode));
            } catch (const TypeError& err) {
                PetscPrintf(PETSC_COMM_WORLD, "%-34s skipped: %s\n", name.c_str(), err.what());
            }
    };
    const Expr a = Expr::argument(s.S1, "a");
    row("d (1-forms)", [&](const ComposedOptions& o) {
        return ComposedOperator::create((*ExteriorDerivative::create(s.S1))(a), {a}, "composed", o);
    });
    row("star (diagonal, 1-forms)", [&](const ComposedOptions& o) {
        return ComposedOperator::create((*HodgeStar::create(s.S1))(a), {a}, "composed", o);
    });
    row("star (high-order Full 4, 1-forms)", [&](const ComposedOptions& o) {
        const auto S = HodgeStar::create(s.S1, HodgeOptions::high_order(4, HighOrderVariant::Full));
        return ComposedOperator::create((*S)(a), {a}, "composed", o);
    });
    row("material star (c, x)", [&](const ComposedOptions& o) {
        const Expr c = Expr::argument(s.S0, "c");
        MaterialOptions mo;
        mo.average = CoefficientAverage::Harmonic;
        const auto N = MaterialHodgeStar::create(s.S1, s.S0, mo);
        return ComposedOperator::create((*N)({c, a}), {c, a}, "composed", o);
    });
    row("exp(p) * q (pointwise, 0-forms)", [&](const ComposedOptions& o) {
        const Expr p = Expr::argument(s.S0, "p"), q = Expr::argument(s.S0, "q");
        return ComposedOperator::create(pointwise::exp(p) * q, {p, q}, "composed", o);
    });
    // Graphs of operators that lower (d, the diagonal star, pointwise maps): every node runs in generated kernels.
    const Expr u0 = Expr::argument(s.S0, "u");
    auto laplacian = [&]() {
        const OpPtr d0 = ExteriorDerivative::create(s.S0), s1 = HodgeStar::create(d0->range());
        const OpPtr dn = ExteriorDerivative::create(s1->range()), s0 = inverse(HodgeStar::create(s.S0));
        return (*s0)((*dn)((*s1)((*d0)(u0))));
    };
    row("Laplacian (0-forms)",
        [&](const ComposedOptions& o) { return ComposedOperator::create(laplacian(), {u0}, "composed", o); });
    row("Laplacian + u^3 + exp(u) u", [&](const ComposedOptions& o) {
        return ComposedOperator::create(laplacian() + pointwise::pow(u0, 3) + pointwise::exp(u0) * u0, {u0}, "composed",
                                        o);
    });
    const Expr b1 = Expr::argument(s.S1, "b"), t1 = Expr::argument(s.Tn1, "t");
    row("cup (1 ^ 1)", [&](const ComposedOptions& o) {
        return ComposedOperator::create((*Wedge::create(s.S1, s.S1, CupProduct::create()))(a, b1), {a, b1}, "composed",
                                        o);
    });
    row("cup (a ^ a)", [&](const ComposedOptions& o) {
        return ComposedOperator::create((*Wedge::create(s.S1, s.S1, CupProduct::create()))(a, a), {a}, "composed", o);
    });
    row("adjoint cup (1 ^ n-1~)", [&](const ComposedOptions& o) {
        return ComposedOperator::create((*Wedge::create(s.S1, s.Tn1, AdjointCup::create()))(a, t1), {a, t1}, "composed",
                                        o);
    });
    row("Whitney cup (1~ ^ n-1~)", [&](const ComposedOptions& o) {
        const Expr u1 = Expr::argument(s.T1, "u");
        return ComposedOperator::create((*Wedge::create(s.T1, s.Tn1, WhitneyCup::create()))(u1, t1), {u1, t1},
                                        "composed", o);
    });
    // TRiSK operators (2D): matrix rows with the weights as constants or coefficient fields.
    row("TRiSK W (metric)", [&](const ComposedOptions& o) {
        const Expr F = Expr::argument(s.T1, "F");
        return ComposedOperator::create((*TriskW::create(s.T1, TriskWeights::Metric))(F), {F}, "composed", o);
    });
    row("kinetic energy (TRiSK, metric)", [&](const ComposedOptions& o) {
        return ComposedOperator::create((*KineticEnergy::create(s.S1, PhiScheme::Metric))(a), {a}, "composed", o);
    });
    row("mass flux (TRiSK, metric)", [&](const ComposedOptions& o) {
        const Expr hh = Expr::argument(s.Tn, "h");
        return ComposedOperator::create((*MassFlux::create(s.S1, PhiScheme::Metric))(hh, a), {hh, a}, "composed", o);
    });
    // The PV flux and the depth upwinding (nodes with the velocity, the mass and the flux as inputs).
    auto pv_flux = [&](QEdgeReconstruction edge, const ComposedOptions& o) {
        const Expr q = Expr::argument(s.M->space(0, Orientation::Twisted), "q"), F = Expr::argument(s.T1, "F");
        TriskQOptions qo;
        qo.edge = edge;
        return ComposedOperator::create((*TriskQ::node(s.T1, qo))({q, F, a}), {q, F, a}, "composed", o);
    };
    row("PV flux Q (TRiSK, APVM)", [&](const ComposedOptions& o) { return pv_flux(QEdgeReconstruction::Apvm, o); });
    row("PV flux Q (TRiSK, WENO5)", [&](const ComposedOptions& o) { return pv_flux(QEdgeReconstruction::Weno, o); });
    row("mass-flux ratio (TRiSK, WENO5)", [&](const ComposedOptions& o) {
        const Expr hh = Expr::argument(s.Tn, "h"), F = Expr::argument(s.T1, "F"), G = Expr::argument(s.T1, "G");
        MassFluxRatioOptions mo;
        mo.reconstruction = DepthReconstruction::Weno;
        return ComposedOperator::create((*MassFluxRatio::node(s.T1, mo))({hh, F, G}), {hh, F, G}, "composed", o);
    });
    // A form scaled by reductions (sums over the ranks before the statements).
    row("<a, b> / sqrt((a, a) + 1) x", [&](const ComposedOptions& o) {
        const Expr bd = Expr::argument(s.S1->dual_space(), "b"), x = Expr::argument(s.S1, "x");
        return ComposedOperator::create(pair(a, bd) / scalar::sqrt(inner(a, a) + 1.0) * x, {a, bd, x}, "composed",
                                        o);
    }, false); // its Jacobian is dense (a rank-one part per scalar)
    const Expr X = Expr::argument(s.Tn1, "X"), h = Expr::argument(s.Tn, "h");
    auto ip = [&](const std::shared_ptr<const ExtrusionScheme>& sch, const ComposedOptions& o) {
        return ComposedOperator::create((*InteriorProduct::create(s.Tn1, s.Tn, sch))(X, h), {X, h}, "composed", o);
    };
    row("i_X h centered", [&](const ComposedOptions& o) { return ip(ExtrusionScheme::centered(), o); });
    row("i_X h centered4", [&](const ComposedOptions& o) { return ip(ExtrusionScheme::centered(4, 4), o); });
    row("i_X h upwind", [&](const ComposedOptions& o) { return ip(ExtrusionScheme::upwind(), o); });
    row("i_X h WENO5-Z", [&](const ComposedOptions& o) { return ip(ExtrusionScheme::weno(5, WenoWeights::Z), o); });
    row("i_X h TENO5", [&](const ComposedOptions& o) { return ip(ExtrusionScheme::teno(5), o); });
    row("i_X h limited (MC)", [&](const ComposedOptions& o) { return ip(ExtrusionScheme::limited(), o); });
    row("i_X h MP5", [&](const ComposedOptions& o) { return ip(ExtrusionScheme::mp5(), o); });
    row("i_X h PPM", [&](const ComposedOptions& o) { return ip(ExtrusionScheme::ppm(), o); });
    // The face bound and the mixing ratio (a carrier of density 1.2): their clips are branches too.
    ExtrusionOptions bo;
    bo.reconstruction = Reconstruction::WENO;
    bo.recon.order = 5;
    bo.recon.weights = WenoWeights::Z;
    bo.recon.epsilon_scale = EpsilonScale::Fixed;
    bo.bound = FaceBound::Positive;
    Form carrier = pointwise::cell_measures(s.Tn);
    carrier.scale(1.2);
    row("i_X h WENO5-Z positive", [&](const ComposedOptions& o) { return ip(ExtrusionScheme::create(bo), o); });
    row("i_X h mixing ratio (WENO5-Z positive)", [&](const ComposedOptions& o) {
        const auto I = InteriorProduct::create(s.Tn1, s.Tn, ExtrusionScheme::create(bo), MixingRatio{&carrier, 0.0, 2.0});
        return ComposedOperator::create((*I)(X, h), {X, h}, "composed", o);
    });
    // An offset reference (density 1.2) in one pass: the deviation and the centered face values of the
    // reference as expressions of the held form.
    row("i_X h offset reference (WENO5-Z)", [&](const ComposedOptions& o) {
        ExtrusionOptions wo = bo;
        wo.bound = FaceBound::None;
        const auto I = InteriorProduct::create(s.Tn1, s.Tn, ExtrusionScheme::create(wo), ReferenceState{&carrier});
        return ComposedOperator::create((*I)(X, h), {X, h}, "composed", o);
    });
    // Block stencils (the loop node: Dot nodes over the blocks' least-squares maps and indicator matrices).
    row("i_X h block WENO5-Z", [&](const ComposedOptions& o) {
        ExtrusionOptions wo = bo;
        wo.bound = FaceBound::None;
        wo.stencil = ExtrusionStencil::Block;
        return ip(ExtrusionScheme::create(wo), o);
    });
    // Limiters on blocks: Barth and Jespersen's limited linear blocks with the face bound, and the mixing ratio.
    row("i_X h block limited positive", [&](const ComposedOptions& o) {
        ExtrusionOptions lo;
        lo.reconstruction = Reconstruction::Limited;
        lo.stencil = ExtrusionStencil::Block;
        lo.bound = FaceBound::Positive;
        return ip(ExtrusionScheme::create(lo), o);
    });
    row("i_X h block mixing ratio (WENO5-Z positive)", [&](const ComposedOptions& o) {
        ExtrusionOptions wo = bo;
        wo.stencil = ExtrusionStencil::Block;
        const MixingRatio mr{&carrier, 0.0, 2.0};
        const auto I = InteriorProduct::create(s.Tn1, s.Tn, ExtrusionScheme::create(wo), mr);
        return ComposedOperator::create((*I)(X, h), {X, h}, "composed", o);
    });
    row("i_X h directional WENO3", [&](const ComposedOptions& o) {
        ExtrusionOptions wo;
        wo.reconstruction = Reconstruction::WENO3;
        wo.stencil = ExtrusionStencil::Directional;
        return ip(ExtrusionScheme::create(wo), o);
    });
    // The frozen extrusion node E(s, omega; w, beta) (Picard linearizations): frozen_apply() of an interior
    // product's linearization lowers to it, its coefficients X and h inputs of the graph (with the face bound
    // too, the node itself).
    Form Xc = s.Tn1->zeros(), hc = s.Tn->zeros();
    const Expr bb = Expr::argument(s.Tn, "b");
    row("frozen_apply linearization (WENO5-Z)", [&](const ComposedOptions& o) {
        ExtrusionOptions wo = bo;
        wo.bound = FaceBound::None;
        const auto I = InteriorProduct::create(s.Tn1, s.Tn, ExtrusionScheme::create(wo));
        const Expr e = frozen_apply(I->linearization(Xc, hc), {{&Xc, X}, {&hc, h}}, bb);
        return ComposedOperator::create(e, {X, h, bb}, "composed", o);
    });
    row("frozen extrusion (WENO5-Z positive)", [&](const ComposedOptions& o) {
        const auto I = std::static_pointer_cast<const InteriorProduct>(
            InteriorProduct::create(s.Tn1, s.Tn, ExtrusionScheme::create(bo)));
        const Expr w = Expr::argument(s.Tn1, "w");
        return ComposedOperator::create((*I->frozen_extrusion())({X, h, w, bb}), {X, h, w, bb}, "composed", o);
    });
    row("d i_X h WENO5-Z (X fixed)", [&](const ComposedOptions& o) {
        Form Xf = s.Tn1->zeros();
        randomize(Xf.global_vec(), -1, 1, 21);
        auto held = std::make_shared<const Form>(std::move(Xf));
        const auto I = InteriorProduct::create(s.Tn1, s.Tn, ExtrusionScheme::weno(5, WenoWeights::Z));
        return ComposedOperator::create((*ExteriorDerivative::create(I->range()))((*I)(Expr::parameter(held), h)), {h},
                                        "composed", o);
    });
    // Lie derivatives (the vector field held): their graphs inlined into one step.
    Form Xl = s.Tn1->zeros();
    randomize(Xl.global_vec(), -1, 1, 22);
    ExtrusionOptions lo = bo;
    lo.bound = FaceBound::None;
    row("Lie derivative of h (WENO5-Z)", [&](const ComposedOptions& o) {
        const auto L = LieDerivative::create(Xl, s.Tn, ExtrusionScheme::create(lo));
        return ComposedOperator::create((*L)(h), {h}, "composed", o);
    });
    row("Lie derivative of a 1-form (WENO5-Z)", [&](const ComposedOptions& o) {
        const auto L = LieDerivative::create(Xl, s.S1, ExtrusionScheme::create(lo));
        return ComposedOperator::create((*L)(a), {a}, "composed", o);
    });
    row("skew Lie derivative (0-forms)", [&](const ComposedOptions& o) {
        const Expr z = Expr::argument(s.S0, "z");
        const auto S = SkewLieDerivative::create(Xl, s.S0, ExtrusionScheme::centered());
        return ComposedOperator::create((*S)(z), {z}, "composed", o);
    });
    // The extrusion on a box with walls on every axis (twisted n-forms on the primal cells).
    const Spaces w(make_box(s.n, N, true));
    const Expr Xw = Expr::argument(w.Tn1, "X"), hw = Expr::argument(w.Tn, "h");
    auto ipw = [&](const std::shared_ptr<const ExtrusionScheme>& sch, const ComposedOptions& o) {
        return ComposedOperator::create((*InteriorProduct::create(w.Tn1, w.Tn, sch))(Xw, hw), {Xw, hw}, "composed", o);
    };
    row("i_X h WENO5-Z (walls)", [&](const ComposedOptions& o) { return ipw(ExtrusionScheme::weno(5, WenoWeights::Z), o); });
    row("i_X h limited (MC, walls)", [&](const ComposedOptions& o) { return ipw(ExtrusionScheme::limited(), o); });
}

void run_transposes(const Spaces& s, int reps)
{
    PetscPrintf(PETSC_COMM_WORLD, "\nPartial applications of bilinear operators and their partial transposes\n");
    PetscPrintf(PETSC_COMM_WORLD, "%-26s %10s %10s %10s %10s %10s %10s\n", "operator", "B ms", "Bfix ms", "BfixT ms",
                "T ms", "asm Bfix", "asm T");
    auto row = [&](const std::string& name, const BilinearPtr& B) {
        Form a = B->left()->zeros(), b = B->right()->zeros(), c = B->range()->zeros();
        randomize(a.global_vec(), 0.5, 1.5, 31);
        randomize(b.global_vec(), 0.5, 1.5, 32);
        randomize(c.global_vec(), 0.5, 1.5, 33);
        Form out = B->range()->zeros(), za = B->left()->zeros();
        const double tb = time_ms([&] { B->apply(a, b, out); }, reps);
        const OpPtr F = B->fix_right(b); // a -> B(a, b)
        const double tf = time_ms([&] { F->apply(a, out); }, reps);
        const double tft = time_ms([&] { F->apply_transpose(c, za); }, reps);
        // The partial transpose b -> B(., b)^T c, as an operator of b with c fixed.
        const OpPtr T = transpose_left(B)->fix_right(c);
        const double tt = time_ms([&] { T->apply(b, za); }, reps);
        auto asm_time = [&](const LinearOperator& op) {
            Mat m = op.assemble(MATAIJ);
            MatDestroy(&m);
            return once_ms([&] {
                Mat m2 = op.assemble(MATAIJ);
                MatDestroy(&m2);
            });
        };
        const double af = asm_time(*F), at = asm_time(*T);
        PetscPrintf(PETSC_COMM_WORLD, "%-26s %10.3f %10.3f %10.3f %10.3f %10.2f %10.2f\n", name.c_str(), tb, tf, tft,
                    tt, af, at);
    };
    auto guarded = [&](const std::string& name, const std::function<BilinearPtr()>& make) {
        try {
            row(name, make());
        } catch (const TypeError& e) {
            PetscPrintf(PETSC_COMM_WORLD, "%-26s skipped: %s\n", name.c_str(), e.what());
        }
    };
    guarded("cup (1 ^ 1)", [&] { return Wedge::create(s.S1, s.S1, CupProduct::create()); });
    guarded("cup (0 ^ n)", [&] { return Wedge::create(s.S0, s.Sn, CupProduct::create()); });
    guarded("adjoint cup (1 ^ n-1~)", [&] { return Wedge::create(s.S1, s.Tn1, AdjointCup::create()); });
    guarded("Whitney cup (1~ ^ n-1~)", [&] { return Wedge::create(s.T1, s.Tn1, WhitneyCup::create()); });
    guarded("i_X centered (X, h)", [&] { return InteriorProduct::create(s.Tn1, s.Tn, ExtrusionScheme::centered()); });
    guarded("i_X centered4 (X, h)",
            [&] { return InteriorProduct::create(s.Tn1, s.Tn, ExtrusionScheme::centered(4, 4)); });
    guarded("i_X centered (X, 1-form)",
            [&] { return InteriorProduct::create(s.Tn1, s.S1, ExtrusionScheme::centered()); });
}

// h_t = -d i_X h, u_t = -i_X d u - d(K + g *h), X = *u, K = *(u ^ X) / 2.
ComposedPtr swe_tendency(const Spaces& s, const std::shared_ptr<const ExtrusionScheme>& mass,
                         const ComposedOptions& options)
{
    const Real g = 10;
    const Expr h = Expr::argument(s.Tn, "h"), u = Expr::argument(s.S1, "u");
    const OpPtr star_u = HodgeStar::create(s.S1), star_h = HodgeStar::create(s.Tn);
    const Expr X = (*star_u)(u);
    const auto im = InteriorProduct::create(s.Tn1, s.Tn, mass);
    const OpPtr dm = ExteriorDerivative::create(im->range());
    const OpPtr d1 = ExteriorDerivative::create(s.S1);
    const auto iv = InteriorProduct::create(s.Tn1, d1->range(), ExtrusionScheme::centered());
    const auto ke = Wedge::create(s.S1, s.Tn1, AdjointCup::create());
    const OpPtr star_k = HodgeStar::create(ke->range());
    const OpPtr d0 = ExteriorDerivative::create(star_k->range());
    const Expr B = 0.5 * (*star_k)((*ke)(u, X)) + g * (*star_h)(h);
    const Expr ht = -1.0 * (*dm)((*im)(X, h));
    const Expr ut = -1.0 * (*iv)(X, (*d1)(u)) - (*d0)(B);
    return ComposedOperator::create({ht, ut}, {h, u}, "swe", options);
}

// The TRiSK shallow-water tendency (periodic) with the potential vorticity q given:
// F = MF(h, u), B = *(K(u) + g h), h_t = -dT(r F), u_t = -(Q(q) F + r dB), r the WENO5 mass flux ratio.
ComposedPtr trisk_tendency(const Spaces& s, const ComposedOptions& options)
{
    const Real g = 10;
    const auto T0 = s.M->space(0, Orientation::Twisted);
    const Expr h = Expr::argument(s.Tn, "h"), u = Expr::argument(s.S1, "u"), q = Expr::argument(T0, "q");
    const auto MF = MassFlux::create(s.S1, PhiScheme::Metric);
    const auto K = KineticEnergy::create(s.S1, PhiScheme::Metric);
    const OpPtr star = HodgeStar::create(s.Tn);
    const OpPtr d0 = ExteriorDerivative::create(star->range());
    const OpPtr dT = ExteriorDerivative::create(s.T1);
    MassFluxRatioOptions ro;
    ro.reconstruction = DepthReconstruction::Weno;
    TriskQOptions qo;
    qo.edge = QEdgeReconstruction::Apvm;
    const Expr F = (*MF)(h, u);
    const Expr B = (*star)((*K)(u) + g * h);
    const Expr ht = -1.0 * (*dT)((*MassFluxRatio::node(s.T1, ro))({h, F, F}));
    const Expr rdB = (*MassFluxRatio::node(s.T1, ro, MassFluxRatioPart::Gradient))({h, F, (*d0)(B)});
    const Expr ut = -1.0 * ((*TriskQ::node(s.T1, qo))({q, F, u}) + rdB);
    return ComposedOperator::create({ht, ut}, {h, u, q}, "trisk swe", options);
}

void run_tendency(const Spaces& s, int reps)
{
    if (s.n != 2) {
        PetscPrintf(PETSC_COMM_WORLD, "\nShallow-water tendency: 2D only\n");
        return;
    }
    const std::pair<std::string, std::function<ComposedPtr(const ComposedOptions&)>> graphs[] = {
        {"swe, centered mass flux", [&](const ComposedOptions& o) { return swe_tendency(s, ExtrusionScheme::centered(), o); }},
        {"swe, WENO5-Z mass flux",
         [&](const ComposedOptions& o) { return swe_tendency(s, ExtrusionScheme::weno(5, WenoWeights::Z), o); }},
        {"swe, TENO5 mass flux", [&](const ComposedOptions& o) { return swe_tendency(s, ExtrusionScheme::teno(5), o); }},
        {"TRiSK swe, APVM q, WENO5 r", [&](const ComposedOptions& o) { return trisk_tendency(s, o); }}};
    if (startup_mode) {
        PetscPrintf(PETSC_COMM_WORLD, "\nShallow-water tendencies: time to the first result and break-even (ms)\n");
        print_startup_header();
        for (const auto& [name, make] : graphs) startup_row(name, make, reps);
        return;
    }
    PetscPrintf(PETSC_COMM_WORLD, "\nShallow-water tendencies (vector-invariant with X = *u, and TRiSK)\n");
    print_header();
    PetscBool skip = PETSC_FALSE;
    PetscOptionsHasName(nullptr, nullptr, "-skip_node_assembly", &skip);
    for (const Evaluation e : evaluations())
        for (const auto& [name, make] : graphs)
            graph_row(name, make(with(e)), reps, !(skip && e == Evaluation::PerNode));
}

void run_newton(const Spaces& s)
{
    PetscPrintf(PETSC_COMM_WORLD, "\nImplicit Euler step of h_t + d i_X h = 0 (CFL 2), solved to rtol 1e-10\n");
    PetscPrintf(PETSC_COMM_WORLD, "%-18s %-9s %-18s %5s %7s %10s %9s\n", "reconstruction", "order 1", "Jacobian", "its",
                "lin its", "time ms", "residual");
    const int N = static_cast<int>(std::lround(std::pow(static_cast<double>(s.Tn->global_size()), 1.0 / s.n)));
    // A uniform diagonal velocity with a smooth perturbation.
    const Form Xf = s.Tn1->from_function(
        [&](auto x, auto v) {
            v[0] = 1 + 0.2 * std::sin(2 * M_PI * x[1]);
            for (std::size_t c = 1; c < v.size(); ++c) v[c] = 0.5;
        },
        FieldKind::NMinusOneForm);
    // A smooth background with a steep pulse (fronts about two cells wide at N = 64).
    const Form h0 = s.Tn->from_function([&](auto x, auto v) {
        Real pulse = 1, wave = 1;
        for (int a = 0; a < s.n; ++a) {
            pulse *= 0.5 * (1 + std::tanh((0.2 - std::abs(x[a] - 0.5)) / 0.03));
            wave *= std::sin(2 * M_PI * x[a]);
        }
        v[0] = 1 + 0.2 * wave + 0.5 * pulse;
    });
    const Real dt = 2.0 / N;
    auto held = std::make_shared<const Form>(Xf.copy());
    struct Case {
        const char* name;
        std::shared_ptr<const ExtrusionScheme> scheme;
    };
    const Case cases[] = {{"upwind", ExtrusionScheme::upwind()},
                          {"WENO5-Z", ExtrusionScheme::weno(5, WenoWeights::Z)},
                          {"TENO5", ExtrusionScheme::teno(5)},
                          {"limited (MC)", ExtrusionScheme::limited()},
                          {"MP5", ExtrusionScheme::mp5()}};
    for (const Case& c : cases) {
        const auto I = InteriorProduct::create(s.Tn1, s.Tn, c.scheme);
        const Expr h = Expr::argument(s.Tn, "h");
        // The flux node linearizes with its approximate rule (frozen weights: Picard) in approximate Jacobians.
        const Expr flux = (*I)(Expr::parameter(held), h).linearized(Linearization::Approximate);
        const auto L = ComposedOperator::create((*ExteriorDerivative::create(I->range()))(flux), {h}, "advection");
        const DerivativeQuality q = L->derivative_quality(1);
        const std::pair<const char*, JacobianMode> modes[] = {{"Picard", JacobianMode::Approximate},
                                                              {"JFNK (Picard PC)", JacobianMode::FiniteDifference},
                                                              {"Newton (piecewise)", JacobianMode::Piecewise}};
        for (const auto& [mname, mode] : modes) {
            if (mode == JacobianMode::Piecewise && q != DerivativeQuality::Exact && q != DerivativeQuality::Piecewise)
                continue;
            auto P = NonlinearProblem::create(L, h0);
            P->set_coefficients(1, dt);
            P->set_jacobian(mode);
            NonlinearSolverOptions o;
            o.rtol = 1e-10;
            o.stol = 1e-14;
            o.max_it = 100;
            o.throw_on_divergence = false;
            o.mat_type = MATAIJ;
            NonlinearSolver solver(PETSC_COMM_WORLD, o);
            solver.set_problem(P, h0);
            Form x = h0.copy();
            NonlinearSolveResult r;
            const double t = once_ms([&] { r = solver.solve(x); });
            PetscPrintf(PETSC_COMM_WORLD, "%-18s %-9s %-18s %5d %7d %10.1f %9.1e%s\n", c.name, quality_name(q), mname,
                        static_cast<int>(r.iterations), static_cast<int>(r.linear_iterations), t, r.residual_norm,
                        r.converged ? "" : (std::string("  ") + SNESConvergedReasons[r.reason]).c_str());
        }
    }
}

} // namespace

int main(int argc, char** argv)
{
    if (PetscInitialize(&argc, &argv, nullptr, nullptr)) return 1;
    {
        const int dim = get_int("-dim", 2), N = get_int("-N", 64), reps = get_int("-reps", 10);
        const std::string part = get_string("-part", "all");
        PetscMPIInt size;
        MPI_Comm_size(PETSC_COMM_WORLD, &size);
        // Newton steps: GMRES preconditioned by a direct solve of the assembled matrix (AIJ, MUMPS: the limiters'
        // Jacobians need pivoting, which PETSc's own LU does not do), unless set otherwise.
        PetscBool set = PETSC_FALSE;
        PetscOptionsHasName(nullptr, nullptr, "-pc_type", &set);
        if (!set && (part == "newton" || part == "all")) {
            PetscOptionsSetValue(nullptr, "-pc_type", "lu");
            PetscOptionsSetValue(nullptr, "-pc_factor_mat_solver_type", "mumps");
        }
        PetscPrintf(PETSC_COMM_WORLD, "derivative benchmark: %dD, N = %d, %d ranks, %d reps\n", dim, N, size, reps);
        const Spaces s(make_box(dim, N));
        if (part == "ops" || part == "all") run_ops(s, reps, N);
        if (part == "transposes" || part == "all") run_transposes(s, reps);
        if (part == "tendency" || part == "all") run_tendency(s, reps);
        if (part == "newton" || part == "all") run_newton(s);
        if (part == "startup") {
            startup_mode = true;
            run_ops(s, reps, N);
            run_tendency(s, reps);
        }
    }
    PetscFinalize();
    return 0;
}
