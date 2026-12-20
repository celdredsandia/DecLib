// The schedule of compiled evaluation (section G.2 of
// plans/TODO-stencil-dsl.md): for graphs where a node's value is read at
// several offsets by the next node, the time of one evaluation with the
// value inlined (recomputed at each offset), materialized (written, its
// ghost layers exchanged, read back by a second kernel), buffered (computed
// once per point into a rolling buffer of the reading loop; host backends)
// and with the cost model's choice (ComposedOptions::schedule), with the
// groups each makes. The rows calibrate ir::materialize_cost and
// ir::buffer_overhead / ir::buffer_cost and check that the cost model picks
// the faster schedule.
//
// Options:
//   -dim 2|3   the dimension (default 2)
//   -N n       cells per axis (default 512 in 2D, 64 in 3D)
//   -reps r    evaluations per timing (default 20)
//   -only text the rows whose name contains it
//
// Run with OMP_NUM_THREADS set as wanted; times are wall-clock means, in
// milliseconds, on the periodic unit box (four ghost layers, so that the
// interior product's values can be inlined into d).
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include <petscsys.h>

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
std::shared_ptr<const DiscreteManifold> box(PetscInt N)
{
    typename stag::Topology<Dim>::Options o;
    o.cells.fill(N);
    o.stencil_width = 4;
    o.boundary.fill(stag::Boundary::Periodic);
    auto topo = stag::Topology<Dim>::create(PETSC_COMM_WORLD, o);
    return DiscreteManifold::create(topo, stag::RectilinearGeometry<Dim>::create(topo, {}),
                                    GridMapping::straight_on_primal());
}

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

// Mean wall-clock time of f in milliseconds over reps calls, after two calls to warm up.
double time_ms(const std::function<void()>& f, int reps)
{
    f();
    f();
    MPI_Barrier(PETSC_COMM_WORLD);
    const double t0 = MPI_Wtime();
    for (int i = 0; i < reps; ++i) f();
    MPI_Barrier(PETSC_COMM_WORLD);
    return 1e3 * (MPI_Wtime() - t0) / reps;
}

// The number of groups and the cost model's reason for the first split, from explain().
std::pair<int, std::string> groups_of(const ComposedOperator& G)
{
    const std::string e = G.explain();
    int n = 0;
    if (auto p = e.find("groups: "); p != std::string::npos) n = std::stoi(e.substr(p + 8));
    std::string why;
    if (auto p = e.find("starts a new group: "); p != std::string::npos)
        why = e.substr(p + 20, e.find('\n', p) - p - 20);
    return {n, why};
}

struct Row {
    std::string name;
    Expr inner;                 // the node whose schedule is varied
    std::function<Expr()> make; // the output (built from `inner`)
    std::vector<Expr> args;
    std::vector<Form*> x;
};

void run(const Row& r, int reps)
{
    struct Variant {
        const char* name;
        Schedule s;
    };
    const Variant variants[] = {{"inline", Schedule::Inline},
                                {"materialize", Schedule::Materialize},
                                {"buffer", Schedule::Buffer},
                                {"auto", Schedule::Auto}};
    double t[4] = {0, 0, 0, 0};
    std::pair<int, std::string> g[4];
    for (int k = 0; k < 4; ++k) {
        ComposedOptions o;
        o.evaluation = Evaluation::Compiled;
        if (variants[k].s != Schedule::Auto) o.schedule.emplace_back(r.inner, variants[k].s);
        const auto G = ComposedOperator::create(r.make(), r.args, r.name, o);
        std::vector<const Form*> x(r.x.begin(), r.x.end());
        Form y = G->range()->zeros();
        G->apply(x, y);
        t[k] = time_ms([&] { G->apply(x, y); }, reps);
        g[k] = groups_of(*G);
        PetscBool show = PETSC_FALSE;
        PetscOptionsHasName(nullptr, nullptr, "-explain", &show);
        if (show) PetscPrintf(PETSC_COMM_WORLD, "%s: %s\n%s\n", r.name.c_str(), variants[k].name, G->explain().c_str());
    }
    const double best = std::min({t[0], t[1], t[2]});
    PetscPrintf(PETSC_COMM_WORLD, "%-40s %9.3f %9.3f %9.3f %9.3f %6.2f  %s\n", r.name.c_str(), t[0], t[1], t[2], t[3],
                t[3] / best, g[3].second.c_str());
}

} // namespace

int main(int argc, char** argv)
{
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    {
        const int dim = get_int("-dim", 2);
        const PetscInt N = get_int("-N", dim == 3 ? 64 : 512);
        const int reps = get_int("-reps", 20);
        const std::string only = get_string("-only", "");
        const auto M = dim == 3 ? box<3>(N) : box<2>(N);
        const SpacePtr S0 = M->space(0, Orientation::Straight);
        const SpacePtr Tn1 = M->space(dim - 1, Orientation::Twisted);
        const SpacePtr Tn = M->space(dim, Orientation::Twisted);
        const OpPtr d0 = ExteriorDerivative::create(S0), s1 = HodgeStar::create(d0->range());
        const OpPtr dn = ExteriorDerivative::create(s1->range()), s0 = inverse(HodgeStar::create(S0));
        auto L = [&](const Expr& v) { return (*s0)((*dn)((*s1)((*d0)(v)))); };

        Form u = S0->zeros();
        randomize(u.global_vec(), 0.5, 1.5, 1);
        Form h = Tn->zeros();
        randomize(h.global_vec(), 0.5, 1.5, 2);
        Form X = Tn1->zeros();
        randomize(X.global_vec(), -1.0, 1.0, 3);
        const Expr ue = Expr::argument(S0, "u"), he = Expr::argument(Tn, "h"), Xe = Expr::argument(Tn1, "X");

        std::vector<Row> rows;
        {
            const Expr du = (*d0)(ue);
            rows.push_back({"star d u inside the Laplacian (linear)", du, [&, du] { return (*s0)((*dn)((*s1)(du))); },
                            {ue}, {&u}});
        }
        {
            const Expr e = pointwise::exp(ue);
            rows.push_back({"exp(u) inside the Laplacian", e, [&, e] { return L(e); }, {ue}, {&u}});
        }
        {
            const Expr e = pointwise::sin(ue) * pointwise::exp(ue) / (1.0 + ue * ue);
            rows.push_back({"sin(u) exp(u) / (1 + u^2) in the Laplacian", e, [&, e] { return L(e); }, {ue}, {&u}});
        }
        {
            const Expr e = L(ue);
            rows.push_back({"Laplacian of the Laplacian", e, [&, e] { return L(e); }, {ue}, {&u}});
        }
        {
            const Expr e = L(pointwise::exp(ue));
            rows.push_back({"Laplacian of the Laplacian of exp(u)", e, [&, e] { return L(e); }, {ue}, {&u}});
        }
        const std::pair<const char*, std::shared_ptr<const ExtrusionScheme>> schemes[] = {
            {"centered", ExtrusionScheme::centered()},
            {"upwind", ExtrusionScheme::upwind()},
            {"limited (MC)", ExtrusionScheme::limited()},
            {"WENO3-Z", ExtrusionScheme::weno(3, WenoWeights::Z)}};
        for (const auto& [sname, sch] : schemes) {
            const auto I = InteriorProduct::create(Tn1, Tn, sch);
            const auto dI = ExteriorDerivative::create(I->range());
            const Expr flux = (*I)(Xe, he);
            rows.push_back({std::string("d of the flux, ") + sname, flux, [dI, flux] { return (*dI)(flux); },
                            {Xe, he}, {&X, &h}});
        }

        PetscPrintf(PETSC_COMM_WORLD, "Schedule of compiled evaluation, %dD, N = %d, ms per evaluation\n", dim,
                    static_cast<int>(N));
        PetscPrintf(PETSC_COMM_WORLD, "%-40s %9s %9s %9s %9s %6s  %s\n", "graph (varied node)", "inline", "material.",
                    "buffer", "auto", "/best", "why the cost model splits");
        for (const auto& r : rows) {
            if (!only.empty() && r.name.find(only) == std::string::npos) continue;
            try {
                run(r, reps);
            } catch (const std::exception& e) {
                PetscPrintf(PETSC_COMM_WORLD, "%-40s skipped: %s\n", r.name.c_str(), e.what());
            }
        }
    }
    PetscFinalize();
    return 0;
}
