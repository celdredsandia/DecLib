// Saving and loading meshes and forms with CheckpointFile, and the DMStag to
// DMDA layout it writes.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include <petscdmda.h>
#include <petscdmstag.h>

#include "common.hpp"
#include "io/stag_dmda.hpp"

using namespace declib;

namespace {

int world_size()
{
    int s;
    MPI_Comm_size(PETSC_COMM_WORLD, &s);
    return s;
}

int world_rank()
{
    int r;
    MPI_Comm_rank(PETSC_COMM_WORLD, &r);
    return r;
}

// A file name unique to the test and the number of ranks, removed at scope exit.
struct TempFile {
    std::string path;
    explicit TempFile(const std::string& name) : path("declib_ckpt_" + name + "_np" + std::to_string(world_size()) + ".h5") {}
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    ~TempFile()
    {
        MPI_Barrier(PETSC_COMM_WORLD);
        if (world_rank() == 0) std::remove(path.c_str());
    }
};

#define REQUIRE_HDF5()                                                          \
    do {                                                                        \
        if (!CheckpointFile::available()) GTEST_SKIP() << "built without HDF5"; \
    } while (0)

std::shared_ptr<const DiscreteManifold> manifold(int n, PetscInt N, bool periodic, GridMapping m, MPI_Comm comm)
{
    return test::make_manifold(n, N, periodic, m, 1.0, comm);
}

// Every form type on a manifold (scalar and rank-2 trivial bundles).
std::vector<FormType> all_types(int n)
{
    std::vector<FormType> out;
    for (int k = 0; k <= n; ++k)
        for (Orientation o : {Orientation::Straight, Orientation::Twisted})
            for (int r : {1, 2}) out.push_back({k, o, r == 1 ? Bundle::scalar() : Bundle::trivial(r)});
    return out;
}

std::string type_name(const FormType& t)
{
    return "k" + std::to_string(t.degree) + (t.orientation == Orientation::Straight ? "s" : "t") + "r" +
           std::to_string(t.bundle.rank());
}

FormFunction field(int seed)
{
    return [seed](std::span<const Real> x, std::span<Scalar> out) {
        for (std::size_t I = 0; I < out.size(); ++I) {
            Real v = 0.2 * seed + 0.9 * static_cast<Real>(I);
            for (std::size_t a = 0; a < x.size(); ++a) v += (1.7 + 0.5 * a) * x[a];
            out[I] = std::sin(4 * v);
        }
    };
}

// Max-norm of the difference of two coefficient vectors of the same layout,
// for forms on different (but equal) manifolds.
Real vdiff(const Form& a, const Form& b)
{
    Vec d;
    VecDuplicate(a.global_vec(), &d);
    VecWAXPY(d, -1, b.global_vec(), a.global_vec());
    Real r;
    VecNorm(d, NORM_INFINITY, &r);
    VecDestroy(&d);
    return r;
}

Form smooth_form(const SpacePtr& V, int seed) { return V->from_function(field(seed), test::components_kind(*V), {2}); }

} // namespace

TEST(Checkpoint, StratumDmdaMatchesPetscSplit)
{
    for (int n : {1, 2, 3})
        for (bool periodic : {false, true}) {
            auto M = test::make_manifold(n, 5, periodic);
            for (int k = 0; k <= n; ++k) {
                auto V = M->space(k, Orientation::Straight, Bundle::trivial(2));
                Form f = test::random_form(V);
                DM stag = V->dm();
                for (unsigned axes = 0; axes < (1u << n); ++axes) {
                    if (std::popcount(axes) != k) continue;
                    DM da = io::detail::create_stratum_dmda(stag, axes, n, 2);
                    Vec dv;
                    DMCreateGlobalVector(da, &dv);
                    io::detail::stag_to_dmda(stag, f.local_vec(), axes, n, da, dv);
                    DM pda;
                    Vec pv;
                    DMStagVecSplitToDMDA(stag, f.global_vec(), stag::detail::location_of(axes, n), -2, &pda, &pv);
                    PetscInt s1, s2, l1, l2;
                    VecGetSize(dv, &s1);
                    VecGetSize(pv, &s2);
                    VecGetLocalSize(dv, &l1);
                    VecGetLocalSize(pv, &l2);
                    ASSERT_EQ(s1, s2);
                    ASSERT_EQ(l1, l2);
                    // Equal except on the repeated periodic plane, which PETSc leaves zero
                    // and which here repeats plane 0.
                    PetscInt xs[3] = {0, 0, 0}, xm[3] = {1, 1, 1}, Mg[3] = {1, 1, 1};
                    DMDAGetCorners(da, &xs[0], &xs[1], &xs[2], &xm[0], &xm[1], &xm[2]);
                    DMDAGetInfo(da, nullptr, &Mg[0], &Mg[1], &Mg[2], nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr);
                    const PetscScalar *a, *b;
                    VecGetArrayRead(dv, &a);
                    VecGetArrayRead(pv, &b);
                    PetscInt idx = 0;
                    Real maxdiff = 0;
                    for (PetscInt kk = xs[2]; kk < xs[2] + xm[2]; ++kk)
                        for (PetscInt jj = xs[1]; jj < xs[1] + xm[1]; ++jj)
                            for (PetscInt ii = xs[0]; ii < xs[0] + xm[0]; ++ii)
                                for (int c = 0; c < 2; ++c, ++idx) {
                                    const PetscInt p[3] = {ii, jj, kk};
                                    bool repeated = false;
                                    for (int ax = 0; ax < n; ++ax)
                                        if (periodic && !((axes >> ax) & 1u) && p[ax] == Mg[ax] - 1) repeated = true;
                                    if (!repeated) maxdiff = std::max(maxdiff, std::abs(a[idx] - b[idx]));
                                }
                    VecRestoreArrayRead(dv, &a);
                    VecRestoreArrayRead(pv, &b);
                    EXPECT_EQ(maxdiff, 0) << "n=" << n << " k=" << k << " axes=" << axes << " periodic=" << periodic;
                    // And back.
                    Vec loc;
                    DMGetLocalVector(stag, &loc);
                    VecSet(loc, 0);
                    io::detail::dmda_to_stag(da, dv, stag, axes, n, loc);
                    DMRestoreLocalVector(stag, &loc);
                    VecDestroy(&pv);
                    DMDestroy(&pda);
                    VecDestroy(&dv);
                    DMDestroy(&da);
                }
            }
        }
}

TEST(Checkpoint, TopologyOwnershipRanges)
{
    const int size = world_size();
    stag::Topology<2>::Options o;
    o.cells = {10, 6};
    o.boundary = {stag::Boundary::Ghosted, stag::Boundary::Periodic};
    o.ranks = {size, 1};
    for (int i = 0; i < size; ++i) o.ownership[0].push_back(i + 1);
    o.ownership[0].back() += 10 - size * (size + 1) / 2;
    auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, o);
    const auto own = topo->ownership_ranges();
    EXPECT_EQ(own[0], o.ownership[0]);
    EXPECT_EQ(own[1], std::vector<PetscInt>{6});
    o.ownership[0].back() += 1;
    EXPECT_THROW(stag::Topology<2>::create(PETSC_COMM_WORLD, o), Error);
}

TEST(Checkpoint, UnavailableWithoutHdf5Throws)
{
    if (CheckpointFile::available()) GTEST_SKIP() << "built with HDF5";
    EXPECT_THROW(CheckpointFile::open(PETSC_COMM_WORLD, "x.h5", FileMode::Write), Error);
}

TEST(Checkpoint, EveryFormTypeRoundTripsExactly)
{
    REQUIRE_HDF5();
    for (int n : {1, 2, 3})
        for (bool periodic : {true, false})
            for (const GridMapping& m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                TempFile tmp("types" + std::to_string(n) + (periodic ? "p" : "g") +
                             (m == GridMapping::straight_on_primal() ? "s" : "t"));
                auto M = manifold(n, n == 3 ? 4 : 7, periodic, m, PETSC_COMM_WORLD);
                std::vector<std::pair<std::string, Form>> saved;
                {
                    auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Write);
                    f->save(*M, "mesh");
                    for (const auto& t : all_types(n)) {
                        Form u = test::random_form(M->space(t));
                        f->save(u, type_name(t));
                        saved.emplace_back(type_name(t), std::move(u));
                    }
                }
                auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Read);
                EXPECT_EQ(f->manifolds(), std::vector<std::string>{"mesh"});
                EXPECT_EQ(f->forms().size(), saved.size());
                auto M2 = f->load_manifold("mesh");
                for (const auto& [name, u] : saved) {
                    const FormType t = f->form_type(name);
                    EXPECT_EQ(t, u.type());
                    EXPECT_EQ(f->mesh_of(name), "mesh");
                    EXPECT_EQ(f->steps(name), 0);
                    Form v = f->load(M2->space(t), name);
                    VecAXPY(v.global_vec(), -1, u.global_vec());
                    EXPECT_EQ(v.norm_max(), 0) << name << " n=" << n << " periodic=" << periodic;
                }
            }
}

TEST(Checkpoint, SavedDecompositionIsReused)
{
    REQUIRE_HDF5();
    TempFile tmp("layout");
    const int size = world_size();
    stag::Topology<2>::Options o;
    o.cells = {11, 5};
    o.boundary = {stag::Boundary::Ghosted, stag::Boundary::Ghosted};
    for (int i = 0; i < size; ++i) o.ownership[0].push_back(i + 1);
    o.ownership[0].back() += 11 - size * (size + 1) / 2;
    auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, o);
    auto M = DiscreteManifold::create(topo, stag::RectilinearGeometry<2>::create(topo, {.lengths = {2.0, 1.0}, .origin = {-1, 0}}));
    {
        auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Write);
        f->save(*M, "box");
        f->save(*M, "box"); // the same mesh again is allowed
    }
    auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Read);
    auto M2 = f->load_manifold("box");
    const auto* t2 = dynamic_cast<const stag::Topology<2>*>(&M2->topology());
    ASSERT_NE(t2, nullptr);
    EXPECT_EQ(t2->ownership_ranges()[0], o.ownership[0]);
    EXPECT_EQ(t2->options().boundary[0], stag::Boundary::Ghosted);
    const auto* g2 = dynamic_cast<const stag::RectilinearGeometry<2>*>(&M2->geometry());
    ASSERT_NE(g2, nullptr);
    EXPECT_DOUBLE_EQ(g2->length(0), 2.0);
    EXPECT_DOUBLE_EQ(g2->origin(0), -1.0);
    // An explicit rank layout overrides the saved one.
    auto M3 = f->load_manifold("box", {1, size});
    const auto* t3 = dynamic_cast<const stag::Topology<2>*>(&M3->topology());
    EXPECT_EQ(t3->ownership_ranges()[0].size(), 1u);
}

TEST(Checkpoint, FilesDoNotDependOnTheRankCount)
{
    REQUIRE_HDF5();
    // Saved on all ranks, loaded on rank 0 alone, and the other way around.
    TempFile a("ranks_a"), b("ranks_b");
    for (bool periodic : {true, false}) {
        auto M = manifold(3, 6, periodic, GridMapping::straight_on_primal(), PETSC_COMM_WORLD);
        {
            auto f = CheckpointFile::open(PETSC_COMM_WORLD, a.path, FileMode::Write);
            f->save(*M, "mesh");
            for (int k = 0; k <= 3; ++k) f->save(smooth_form(M->space(k, Orientation::Twisted), k), "w" + std::to_string(k));
        }
        if (world_rank() == 0) {
            auto f = CheckpointFile::open(PETSC_COMM_SELF, a.path, FileMode::Read);
            auto M1 = f->load_manifold("mesh");
            EXPECT_EQ(M1->topology().num_global({Complex::Primal, 1}), M->topology().num_global({Complex::Primal, 1}));
            for (int k = 0; k <= 3; ++k) {
                auto V = M1->space(k, Orientation::Twisted);
                Form v = f->load(V, "w" + std::to_string(k));
                EXPECT_EQ(vdiff(v, smooth_form(V, k)), 0) << "k=" << k;
            }
            auto g = CheckpointFile::open(PETSC_COMM_SELF, b.path, FileMode::Write);
            g->save(*M1, "mesh");
            for (int k = 0; k <= 3; ++k) g->save(smooth_form(M1->space(k, Orientation::Straight), 10 + k), "s" + std::to_string(k));
        }
        MPI_Barrier(PETSC_COMM_WORLD);
        auto f = CheckpointFile::open(PETSC_COMM_WORLD, b.path, FileMode::Read);
        auto M2 = f->load_manifold("mesh");
        for (int k = 0; k <= 3; ++k) {
            auto V = M2->space(k, Orientation::Straight);
            EXPECT_EQ(vdiff(f->load(V, "s" + std::to_string(k)), smooth_form(V, 10 + k)), 0);
        }
    }
}

TEST(Checkpoint, TimeSeriesAppendAndTruncate)
{
    REQUIRE_HDF5();
    TempFile tmp("series");
    auto M = manifold(2, 8, false, GridMapping::straight_on_primal(), PETSC_COMM_WORLD);
    auto V0 = M->space(0, Orientation::Straight);
    auto V1 = M->space(1, Orientation::Twisted, Bundle::trivial(2));
    Form u0 = smooth_form(V0, 1), w0 = test::random_form(V1);
    const auto at = [](const Form& base, int s) {
        Form f = base.copy();
        f.scale(1.0 + s);
        return f;
    };
    {
        auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Write);
        f->save(*M, "mesh");
        for (int s = 0; s < 10; ++s) {
            f->begin_step(0.1 * s);
            f->save(at(u0, s), "u");
            f->save(at(w0, s), "w");
            f->end_step();
        }
        EXPECT_THROW(f->save(u0, "u"), Error);                 // a time series needs a time
        EXPECT_THROW(f->save(at(w0, 0), "u", 1.0), TypeError); // another type
    }
    {
        auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Append);
        auto M2 = f->load_manifold("mesh");
        Form last = f->load(M2->space(0, Orientation::Straight), "u");
        EXPECT_EQ(vdiff(last, at(u0, 9)), 0);
        for (int s = 10; s < 15; ++s) {
            f->save(at(u0, s), "u", 0.1 * s);
            f->save(at(w0, s), "w", 0.1 * s);
        }
    }
    auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Read);
    EXPECT_EQ(f->steps("u"), 15);
    EXPECT_EQ(f->steps("w"), 15);
    const auto t = f->times("u");
    ASSERT_EQ(t.size(), 15u);
    for (int s = 0; s < 15; ++s) EXPECT_DOUBLE_EQ(t[static_cast<std::size_t>(s)], 0.1 * s);
    for (int s : {0, 9, 14}) {
        EXPECT_EQ(vdiff(f->load(V0, "u", s), at(u0, s)), 0) << s;
        EXPECT_EQ(vdiff(f->load(V1, "w", s), at(w0, s)), 0) << s;
    }
    EXPECT_EQ(vdiff(f->load(V0, "u", -1), at(u0, 14)), 0);
    EXPECT_EQ(vdiff(f->load_at_time(V0, "u", 0.7), at(u0, 7)), 0);
    EXPECT_THROW(f->load_at_time(V0, "u", 0.75), Error);
    EXPECT_THROW(f->load(V0, "u", 15), Error);
    EXPECT_THROW(f->load(V0, "u", -16), Error);
    EXPECT_THROW(f->save(u0, "v"), Error); // read only
    f->close();
    EXPECT_FALSE(f->is_open());

    // Restart from step 9: keep 10 steps and continue.
    {
        auto g = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Append);
        g->truncate("u", 10);
        EXPECT_EQ(g->steps("u"), 10);
        EXPECT_EQ(g->times("u").size(), 10u);
        g->save(at(u0, 20), "u", 1.0);
        EXPECT_EQ(g->steps("u"), 11);
        EXPECT_EQ(vdiff(g->load(V0, "u", 10), at(u0, 20)), 0);
        EXPECT_EQ(vdiff(g->load(V0, "u", 9), at(u0, 9)), 0);
    }
}

TEST(Checkpoint, MismatchesAreReported)
{
    REQUIRE_HDF5();
    TempFile tmp("errors");
    auto M = manifold(2, 6, true, GridMapping::straight_on_primal(), PETSC_COMM_WORLD);
    auto other = manifold(2, 8, true, GridMapping::straight_on_primal(), PETSC_COMM_WORLD);
    auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Write);
    Form u = test::random_form(M->space(1, Orientation::Straight));
    EXPECT_THROW(f->save(u, "u"), Error); // mesh not saved yet
    f->save(*M, "mesh");
    EXPECT_THROW(f->save(*other, "mesh"), Error);
    f->save(u, "u");
    EXPECT_THROW(f->save(u, "u"), Error);
    EXPECT_THROW(f->save(u, "a/b"), Error);
    EXPECT_THROW((void)f->load(M->space(1, Orientation::Twisted), "u"), TypeError);
    EXPECT_THROW((void)f->load(other->space(1, Orientation::Straight), "u"), TypeError);
    EXPECT_THROW((void)f->load(M->space(1, Orientation::Straight), "u", 0), Error);
    EXPECT_THROW((void)f->load(M->space(1, Orientation::Straight), "nothing"), Error);
    EXPECT_THROW(f->truncate("u", 1), Error);
    EXPECT_THROW(f->end_step(), Error);
    // An equal manifold built separately finds the saved mesh by its parameters.
    auto same = manifold(2, 6, true, GridMapping::straight_on_primal(), PETSC_COMM_WORLD);
    f->save(test::random_form(same->space(0, Orientation::Straight)), "p");
    EXPECT_EQ(f->mesh_of("p"), "mesh");
}

TEST(Checkpoint, BoundarySpacesAndNaturalBoundaryData)
{
    REQUIRE_HDF5();
    TempFile tmp("boundary");
    for (int n : {2, 3}) {
        auto M = manifold(n, 5, false, GridMapping::straight_on_primal(), PETSC_COMM_WORLD);
        auto Bp = M->boundary_space(1, Orientation::Straight);
        auto Bd = M->boundary_space(n - 1, Orientation::Twisted, Bundle::trivial(2));
        auto Vd = M->space(n - 1, Orientation::Twisted);
        Form gp = test::random_form(Bp), gd = test::random_form(Bd);
        Form wd = test::random_form(Vd);
        wd.set_boundary_values(BoundaryRegion::all(), field(3), test::components_kind(*Vd), {4});
        {
            auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Write);
            f->save(*M, "mesh");
            f->save(gp, "gp");
            f->save(gd, "gd", 0.0);
            f->save(gd, "gd", 1.0);
            f->save(wd, "wd");
        }
        auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Read);
        EXPECT_TRUE(f->is_boundary_form("gp"));
        EXPECT_FALSE(f->is_boundary_form("wd"));
        auto M2 = f->load_manifold("mesh");
        EXPECT_EQ(vdiff(f->load(M2->boundary_space(1, Orientation::Straight), "gp"), gp), 0);
        EXPECT_EQ(vdiff(f->load(M2->boundary_space(n - 1, Orientation::Twisted, Bundle::trivial(2)), "gd", 1), gd), 0);
        EXPECT_THROW((void)f->load(M2->space(1, Orientation::Straight), "gp"), TypeError);
        Form w2 = f->load(M2->space(n - 1, Orientation::Twisted), "wd");
        EXPECT_TRUE(w2.has_boundary_values());
        EXPECT_EQ(vdiff(w2, wd), 0);
        EXPECT_LT(vdiff(w2.boundary_values(), wd.boundary_values()), 1e-14);
        // On rank 0 alone (norms of the parallel forms computed collectively first).
        const Real gp_norm = gp.norm2(), wd_norm = wd.boundary_values().norm2();
        if (world_rank() == 0) {
            auto g = CheckpointFile::open(PETSC_COMM_SELF, tmp.path, FileMode::Read);
            auto M1 = g->load_manifold("mesh");
            Form a = g->load(M1->boundary_space(1, Orientation::Straight), "gp");
            Form b = g->load(M1->space(n - 1, Orientation::Twisted), "wd");
            // Compare norms: the layouts differ from the parallel ones.
            EXPECT_NEAR(a.norm2(), gp_norm, 1e-12);
            EXPECT_NEAR(b.boundary_values().norm2(), wd_norm, 1e-12);
        }
        MPI_Barrier(PETSC_COMM_WORLD);
    }
}

TEST(Checkpoint, ProxiesAndXdmf)
{
    REQUIRE_HDF5();
    TempFile tmp("xdmf");
    const std::string xdmf = "declib_ckpt_xdmf_np" + std::to_string(world_size()) + ".xmf";
    auto M = manifold(2, 6, true, GridMapping::straight_on_primal(), PETSC_COMM_WORLD);
    auto V1 = M->space(1, Orientation::Straight);
    Form u = smooth_form(V1, 2);
    {
        auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Write);
        f->save(*M, "mesh");
        for (int s = 0; s < 3; ++s) {
            f->begin_step(0.5 * s);
            f->save(u, "u");
            f->save(reconstruct_proxy(u, FieldKind::OneForm), "u_cells");
            f->save(reconstruct_proxy(u, FieldKind::OneForm, ProxyLocation::Vertices), "u_vertices");
            f->end_step();
        }
        f->save(smooth_form(M->space(0, Orientation::Straight), 4), "p");
        f->write_xdmf(xdmf);
        Form back = f->load(M->space(0, Orientation::Twisted, Bundle::trivial(2)), "u_cells", 2);
        EXPECT_EQ(vdiff(back, reconstruct_proxy(u, FieldKind::OneForm)), 0);
    }
    if (world_rank() == 0) {
        std::ifstream in(xdmf);
        std::stringstream ss;
        ss << in.rdbuf();
        const std::string s = ss.str();
        EXPECT_NE(s.find("CollectionType=\"Temporal\""), std::string::npos);
        EXPECT_NE(s.find("2DCoRectMesh\" Dimensions=\"7 7\""), std::string::npos);
        EXPECT_NE(s.find("Name=\"u_cells_0\""), std::string::npos);
        EXPECT_NE(s.find("Name=\"u_vertices_1\""), std::string::npos);
        EXPECT_NE(s.find("Name=\"p\""), std::string::npos);
        EXPECT_EQ(s.find("Name=\"u\""), std::string::npos); // 1-forms are left out
        EXPECT_NE(s.find("<Time Value=\"1\"/>"), std::string::npos);
        EXPECT_NE(s.find(tmp.path + ":/forms/u_cells/element"), std::string::npos);
        std::remove(xdmf.c_str());
    }
}

// With uniform dual cells on a bounded axis the vertex planes are listed per
// axis (a rectilinear XDMF mesh), and the layout survives a round trip.
TEST(Checkpoint, DualUniformLayout)
{
    REQUIRE_HDF5();
    TempFile tmp("dualuniform");
    const std::string xdmf = "declib_ckpt_dualuniform_np" + std::to_string(world_size()) + ".xmf";
    const auto M = test::make_box_manifold(
        2, {4, 6, 1}, {1.0, 0.5, 1.0}, {false, true, true}, GridMapping::straight_on_primal(), 1,
        {test::AxisLayout::UniformDual, test::AxisLayout::UniformDual, test::AxisLayout::UniformPrimal});
    Form p = smooth_form(M->space(0, Orientation::Straight), 4);
    {
        auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Write);
        f->save(*M, "mesh");
        f->save(p, "p");
        f->write_xdmf(xdmf);
    }
    {
        auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Read);
        EXPECT_EQ(vdiff(f->load(M->space(0, Orientation::Straight), "p"), p), 0);
        // A primal-uniform mesh of the same size is a different mesh.
        const auto Mp = test::make_box_manifold(2, {4, 6, 1}, {1.0, 0.5, 1.0}, {false, true, true});
        EXPECT_THROW((void)f->load(Mp->space(0, Orientation::Straight), "p"), Error);
    }
    if (world_rank() == 0) {
        std::ifstream in(xdmf);
        std::stringstream ss;
        ss << in.rdbuf();
        const std::string s = ss.str();
        EXPECT_NE(s.find("2DRectMesh\" Dimensions=\"7 5\""), std::string::npos) << s;
        EXPECT_NE(s.find("GeometryType=\"VXVY\""), std::string::npos);
        // x: h = 1/5, walls at 0 and 1, interior vertices at (i + 1/2) h.
        EXPECT_NE(s.find(">0 0.30000000000000004 0.5 0.70000000000000007 1<"), std::string::npos) << s;
        EXPECT_NE(s.find("Name=\"p\""), std::string::npos);
        std::remove(xdmf.c_str());
    }
}

// The shifted layouts survive a round trip too, and are written as a
// rectilinear XDMF mesh with the moved vertex planes.
TEST(Checkpoint, ShiftedLayouts)
{
    REQUIRE_HDF5();
    TempFile tmp("shifted");
    const std::string xdmf = "declib_ckpt_shifted_np" + std::to_string(world_size()) + ".xmf";
    using test::AxisLayout;
    const auto M =
        test::make_box_manifold(2, {6, 8, 1}, {1.0, 0.5, 1.0}, {false, false, true}, GridMapping::straight_on_primal(),
                                1, {AxisLayout::ShiftedDual, AxisLayout::ShiftedBoth, AxisLayout::UniformPrimal});
    Form p = smooth_form(M->space(0, Orientation::Straight), 4);
    Form q = smooth_form(M->space(0, Orientation::Twisted), 5);
    {
        auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Write);
        f->save(*M, "mesh");
        f->save(p, "p");
        f->save(q, "q");
        f->write_xdmf(xdmf);
    }
    {
        auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Read);
        EXPECT_EQ(vdiff(f->load(M->space(0, Orientation::Straight), "p"), p), 0);
        EXPECT_EQ(vdiff(f->load(M->space(0, Orientation::Twisted), "q"), q), 0);
        // The same cells with other layouts are a different mesh.
        for (const auto& other :
             {std::array{AxisLayout::ShiftedBoth, AxisLayout::ShiftedBoth, AxisLayout::UniformPrimal},
              std::array{AxisLayout::ShiftedDual, AxisLayout::UniformPrimal, AxisLayout::UniformPrimal}}) {
            const auto Mo = test::make_box_manifold(2, {6, 8, 1}, {1.0, 0.5, 1.0}, {false, false, true},
                                                    GridMapping::straight_on_primal(), 1, other);
            EXPECT_THROW((void)f->load(Mo->space(0, Orientation::Straight), "p"), Error);
        }
    }
    if (world_rank() == 0) {
        std::ifstream in(xdmf);
        std::stringstream ss;
        ss << in.rdbuf();
        const std::string s = ss.str();
        EXPECT_NE(s.find("2DRectMesh\" Dimensions=\"9 7\""), std::string::npos) << s;
        // x: h = 1/6, primal vertices unmoved on the shifted-dual layout.
        EXPECT_NE(s.find(">0 0.16666666666666666 0.33333333333333331 0.5 "), std::string::npos) << s;
        std::remove(xdmf.c_str());
    }
}

// A separable analytic map writes its vertex planes and becomes a
// rectilinear XDMF mesh through them; it reloads as any analytic mesh (the
// degree-2 interpolant without the map), with its forms.
TEST(Checkpoint, SeparableMap)
{
    REQUIRE_HDF5();
    TempFile tmp("separable");
    const std::string xdmf = "declib_ckpt_separable_np" + std::to_string(world_size()) + ".xmf";
    typename stag::Topology<2>::Options to;
    to.cells = {4, 6};
    to.boundary = {stag::Boundary::Ghosted, stag::Boundary::Periodic};
    auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, to);
    std::array<stag::AnalyticGeometry<2>::AxisMap, 2> axes;
    axes[0].f = [](Real t) { return t * t + t; };
    axes[1].f = [](Real t) { return 0.5 * t; };
    const auto M = DiscreteManifold::create(topo, stag::AnalyticGeometry<2>::separable(topo, axes),
                                            GridMapping::straight_on_primal());
    Form p = smooth_form(M->space(0, Orientation::Straight), 4);
    {
        auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Write);
        f->save(*M, "mesh");
        f->save(p, "p");
        f->write_xdmf(xdmf);
    }
    {
        auto f = CheckpointFile::open(PETSC_COMM_WORLD, tmp.path, FileMode::Read);
        EXPECT_EQ(vdiff(f->load(M->space(0, Orientation::Straight), "p"), p), 0);
        const auto M2 = f->load_manifold("mesh");
        EXPECT_FALSE(M2->geometry().is_orthogonal()); // the CG interpolant
        EXPECT_EQ(vdiff(f->load(M2->space(0, Orientation::Straight), "p"), p), 0);
    }
    if (world_rank() == 0) {
        std::ifstream in(xdmf);
        std::stringstream ss;
        ss << in.rdbuf();
        const std::string s = ss.str();
        EXPECT_NE(s.find("2DRectMesh\" Dimensions=\"7 5\""), std::string::npos) << s;
        // x = t^2 + t at t = 0, 1/4, 1/2, 3/4, 1.
        EXPECT_NE(s.find(">0 0.3125 0.75 1.3125 2<"), std::string::npos) << s;
        EXPECT_NE(s.find(">0 0.083333333333333"), std::string::npos) << s; // y = t / 2, t = i / 6
        std::remove(xdmf.c_str());
    }
}
