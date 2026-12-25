#include "declib/operators/velocity_gradient.hpp"

#include <array>
#include <bit>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/interior_product.hpp"
#include "declib/operators/proxy.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "stag/small_matrix.hpp"
#include "stag/moments.hpp"
#include "detail/petsc.hpp"
#include "detail/spaces.hpp"
#include "stag/stencil.hpp"
#include "ir/builder.hpp"
#include "ir/matrix.hpp"

namespace declib {

namespace {

namespace sd = stag::detail;

// The axis grids the differences are taken on: the grid of a rectilinear
// geometry, or the reference grid of a structured mapped geometry.
std::array<stag::AxisGrid, 3> grids_of(const Geometry& g)
{
    if (const auto axes = stag::axis_grids(g)) return *axes;
    if (const auto axes = stag::reference_axis_grids(g)) return *axes;
    throw TypeError("VelocityGradient: only rectilinear and structured mapped geometries are supported");
}

struct Term {
    int p;
    Real w;
};

} // namespace

VelocityGradient::VelocityGradient(SpacePtr vector_space, SpacePtr target)
    : domain_(std::move(vector_space))
{
    detail::require_domain_space(*domain_, "VelocityGradient");
    detail::require_domain_space(*target, "VelocityGradient");
    const DiscreteManifold& M = target->manifold();
    if (&domain_->manifold() != &M) throw TypeError("VelocityGradient: spaces on different manifolds");
    if (M.topology().backend() != Backend::Stag) throw TypeError("VelocityGradient: only structured grids are supported");
    const int n = M.dimension();
    const VectorRepresentation rep = representation_of(domain_->type(), n);
    const std::array<stag::AxisGrid, 3> G = grids_of(M.geometry());
    Real h[3] = {1, 1, 1};
    for (int a = 0; a < n; ++a) h[a] = G[a].h;

    // X at the primal cell centers: n components, component a at slot a.
    const auto P = ProxyReconstruction::create(
        domain_, rep == VectorRepresentation::Flux ? FieldKind::NMinusOneForm : FieldKind::Components, ProxyLocation::Cells);
    const FormType& t = target->type();
    range_ = M.space(FormType{t.degree, t.orientation, n == 1 ? Bundle::scalar() : Bundle::trivial(n * n)});

    DM pdm = P->range()->dm(), ydm = range_->dm();
    PetscInt N[3] = {1, 1, 1};
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetGlobalSizes(ydm, &N[0], &N[1], &N[2]));
    DECLIB_PETSC(DMStagGetBoundaryTypes(ydm, &bt[0], &bt[1], &bt[2]));
    bool bounded[3] = {false, false, false};
    for (int a = 0; a < n; ++a) {
        bounded[a] = bt[a] != DM_BOUNDARY_PERIODIC;
        if (bounded[a] && N[a] < 3)
            throw TypeError("VelocityGradient: a non-periodic axis needs at least 3 cells for its one-sided stencils");
    }
    const auto pl = sd::local_layout(pdm), yl = sd::local_layout(ydm);
    const auto ps = sd::slots_of(pdm, n), ys = sd::slots_of(ydm, n);
    const unsigned all = (1u << n) - 1;
    const int pstratum = sd::stratum_index(all, n);
    const int storage = range_->cells().complex == Complex::Primal ? t.degree : n - t.degree;

    // On a mapped geometry the differences give d_xi_b X^a (X in Cartesian
    // components, from the Piola proxy); the chain rule turns them into
    // d_c X^a = sum_b d_xi_b X^a (J^{-1})_{bc}, J at the target's reference centre.
    const auto* mapped = dynamic_cast<const MappedGeometry*>(&M.geometry());
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    for (unsigned T = 0; T <= all; ++T) {
        if (std::popcount(T) != storage) continue;
        // Element i of stratum T is centered at i_a + 1/2 along the axes in T
        // (on the line of cell centers i_a) and at i_a along the others
        // (between the cell centers i_a - 1 and i_a). Primal and dual cells
        // stored there share that center.
        const int ystratum = sd::stratum_index(T, n);
        const auto box = sd::owned_cells(ydm, T);
        for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
            for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                for (int ii = box.lo[0]; ii < box.hi[0]; ++ii) {
                    const int tgt[3] = {ii, jj, kk};
                    Real jinv[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
                    if (mapped) {
                        std::vector<Real> xi(static_cast<std::size_t>(n)), J(static_cast<std::size_t>(n * n));
                        for (int c = 0; c < n; ++c) xi[c] = (T >> c) & 1u ? G[c].centre(tgt[c]) : G[c].vertex(tgt[c]);
                        stag::grid_jacobian(*mapped, xi, J);
                        if (!sd::inverse_jacobian(J.data(), n, jinv, mapped->is_orthogonal()))
                            throw Error("VelocityGradient: singular Jacobian of the map");
                    }
                    for (int b = 0; b < n; ++b) {
                        std::vector<Term> terms[3];
                        for (int c = 0; c < 3; ++c) {
                            const int e = tgt[c];
                            const bool on = (T >> c) & 1u;
                            // On a non-periodic axis the centered stencils
                            // would read past the last cell center at the
                            // first and last targets; there they become the
                            // one-sided stencils through the three nearest
                            // centers (exact for quadratics).
                            const bool lo = bounded[c] && e == 0;
                            const bool hi = bounded[c] && (on ? e == N[c] - 1 : e == N[c]);
                            const int m = c < n ? static_cast<int>(N[c]) : 1;
                            const Real ih = 1 / h[c];
                            if (c >= n) terms[c] = {{0, 1}};
                            else if (c == b && on && lo) terms[c] = {{0, -1.5 * ih}, {1, 2 * ih}, {2, -0.5 * ih}};
                            else if (c == b && on && hi)
                                terms[c] = {{m - 1, 1.5 * ih}, {m - 2, -2 * ih}, {m - 3, 0.5 * ih}};
                            else if (c == b && on) terms[c] = {{e + 1, 0.5 * ih}, {e - 1, -0.5 * ih}};
                            else if (c == b && lo) terms[c] = {{0, -2 * ih}, {1, 3 * ih}, {2, -ih}};
                            else if (c == b && hi) terms[c] = {{m - 1, 2 * ih}, {m - 2, -3 * ih}, {m - 3, ih}};
                            else if (c == b) terms[c] = {{e, ih}, {e - 1, -ih}};
                            else if (on) terms[c] = {{e, 1}};
                            else if (lo) terms[c] = {{0, 1.5}, {1, -0.5}};
                            else if (hi) terms[c] = {{m - 1, 1.5}, {m - 2, -0.5}};
                            else terms[c] = {{e - 1, 0.5}, {e, 0.5}};
                            // On irregular axes (uniform dual cells, shifted layouts) the same stencils, with the
                            // weights of the polynomial through the dual vertices
                            // at their positions, at the target's position.
                            if (c < n && G[c].irregular() && terms[c].size() > 1) {
                                const Real x = on ? G[c].centre(e) : G[c].vertex(e);
                                Real pos[3], w[3];
                                const int cnt = static_cast<int>(terms[c].size());
                                for (int q = 0; q < cnt; ++q) pos[q] = G[c].centre(terms[c][q].p);
                                sd::moment_weights(cnt, pos, pos, x, x, c == b ? 1 : 0, w);
                                for (int q = 0; q < cnt; ++q) terms[c][q].w = w[q];
                            }
                            for (const auto& tm : terms[c])
                                if (c < n && (tm.p < pl.g0[c] || tm.p >= pl.g0[c] + pl.gn[c]))
                                    throw TypeError("VelocityGradient: each rank needs at least 2 cells along a "
                                                    "non-periodic axis, for the one-sided stencils at its boundary");
                        }
                        for (const auto& tz : terms[2])
                            for (const auto& ty : terms[1])
                                for (const auto& tx : terms[0]) {
                                    const Real w = tx.w * ty.w * tz.w;
                                    for (int a = 0; a < n; ++a)
                                        for (int c = 0; c < n; ++c) {
                                            if (!mapped && c != b) continue;
                                            const Real wc = mapped ? w * jinv[b * n + c] : w;
                                            if (wc == Real(0)) continue;
                                            ri.push_back(yl.index(ii, jj, kk, ys.s[ystratum][a * n + c]));
                                            ci.push_back(pl.index(tx.p, ty.p, tz.p, ps.s[pstratum][a]));
                                            vals.push_back(wc);
                                        }
                                }
                    }
                }
    }
    Mat D = detail::assemble_coo_local(ydm, pdm, ri, ci, vals, MATAIJKOKKOS);
    Mat Pm = P->assemble(MATAIJKOKKOS);
    DECLIB_PETSC(MatMatMult(D, Pm, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &A_));
    MatDestroy(&Pm);
    MatDestroy(&D);
}

VelocityGradient::~VelocityGradient() { MatDestroy(&A_); }

std::shared_ptr<const VelocityGradient> VelocityGradient::create(SpacePtr vector_space, SpacePtr target)
{
    if (!vector_space || !target) throw Error("VelocityGradient::create: null space");
    return std::shared_ptr<const VelocityGradient>(new VelocityGradient(std::move(vector_space), std::move(target)));
}

void VelocityGradient::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMult(A_, x.global_vec(), y.global_vec()));
}

void VelocityGradient::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMultTranspose(A_, y.global_vec(), x.global_vec()));
}

const ir::MatrixStencil* VelocityGradient::stencil() const
{
    std::call_once(stencil_once_, [&] {
        Mat A = assemble(MATAIJ);
        stencil_ = ir::MatrixStencil::create(A, range_->dm(), domain_->dm(), range_->manifold().dimension(),
                                             "velocity gradient weights");
        DECLIB_PETSC(MatDestroy(&A));
        // On curved grids in 3D with walls a row has hundreds of weights, each a field of its own: a kernel of
        // megabytes that takes up to hours to compile and reads as much memory as the matrix. Graphs keep the matrix.
        constexpr std::size_t longest = 128;
        if (stencil_)
            for (const auto& r : stencil_->rows())
                if (r.terms.size() > longest) {
                    stencil_.reset();
                    break;
                }
    });
    return stencil_.get();
}

bool VelocityGradient::lower(ir::NodeBuilder& b) const
{
    const ir::MatrixStencil* S = stencil();
    return S ? S->lower(b) : b.refuse(name() + ": rows of hundreds of weights, kept as a matrix");
}

Mat VelocityGradient::assemble(MatType type) const
{
    Mat B;
    DECLIB_PETSC(MatConvert(A_, type, MAT_INITIAL_MATRIX, &B));
    return B;
}

} // namespace declib
