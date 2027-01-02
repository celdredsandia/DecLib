#include "declib/operators/velocity_gradient.hpp"

#include <array>
#include <algorithm>
#include <bit>
#include <cmath>
#include <optional>
#include <span>
#include <string>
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

VelocityGradient::VelocityGradient(SpacePtr vector_space, SpacePtr target, int order)
    : domain_(std::move(vector_space)), order_(order)
{
    if (order != 2 && order != 4) throw TypeError("VelocityGradient: the order is 2 or 4, got " + std::to_string(order));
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

    const FormType& t = target->type();
    range_ = M.space(FormType{t.degree, t.orientation, n == 1 ? Bundle::scalar() : Bundle::trivial(n * n)});
    if (order == 4) {
        assemble_fourth_order(*target);
        return;
    }
    // X at the primal cell centers: n components, component a at slot a.
    const auto P = ProxyReconstruction::create(
        domain_, rep == VectorRepresentation::Flux ? FieldKind::NMinusOneForm : FieldKind::Components, ProxyLocation::Cells);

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

namespace {

// Where the values of a family of cells lie along one axis: at the centres of the primal cells (index 0 to N - 1) or
// around its vertices (0 to N), as averages over the cells of their complex or as point values.
struct Along {
    bool centred, extends, dual;
    void extent(const stag::AxisGrid& G, int i, Real& lo, Real& hi) const { sd::cell_extent(G, i, extends, dual, false, lo, hi); }
};

Along along_axis(unsigned stratum, int axis, Complex complex)
{
    const bool bit = ((stratum >> axis) & 1u) != 0, dual = complex == Complex::Dual;
    return {bit, dual ? !bit : bit, dual};
}

// The values `from` that give a function (deriv false) or its derivative at index i of `to`: as an average over that
// cell where it extends, or, with `at`, at that point.
std::vector<Term> fourth_order(const stag::AxisGrid& G, const Along& from, const Along& to, int i, bool deriv, const Real* at)
{
    Real tlo = 0, thi = 0;
    to.extent(G, i, tlo, thi);
    if (at) tlo = thi = *at;
    const bool on = from.centred == to.centred;
    if (on && !deriv && !at && from.extends == to.extends && from.dual == to.dual) return {{i, 1}};
    if (on && !deriv && !from.extends && tlo == thi) {
        Real lo = 0, hi = 0;
        from.extent(G, i, lo, hi);
        if (lo == tlo) return {{i, 1}};
    }
    // Centred on the target: three values for a function read between averages and points, else four or five.
    int cnt = !on ? 4 : deriv || at ? 5 : 3;
    int first = on ? i - cnt / 2 : from.centred ? i - 2 : i - 1;
    if (!G.periodic) {
        const int last = G.N - (from.centred ? 1 : 0);
        if (first < 0 || first + cnt - 1 > last) {
            // One-sided, a difference takes a point more to keep the order.
            const bool low = first < 0;
            cnt = deriv ? 5 : 4;
            first = low ? 0 : last - cnt + 1;
        }
    }
    Real lo[sd::max_moment_points], hi[sd::max_moment_points], w[sd::max_moment_points], v[sd::max_moment_points];
    for (int q = 0; q < cnt; ++q) from.extent(G, first + q, lo[q], hi[q]);
    bool ok = true;
    if (!deriv) {
        ok = sd::moment_weights(cnt, lo, hi, tlo, thi, 0, w);
    } else if (tlo == thi) {
        ok = sd::moment_weights(cnt, lo, hi, tlo, thi, 1, w);
    } else {
        // The average of a derivative is the difference of the values at the ends.
        ok = sd::moment_weights(cnt, lo, hi, thi, thi, 0, w) && sd::moment_weights(cnt, lo, hi, tlo, tlo, 0, v);
        for (int q = 0; q < cnt; ++q) w[q] = (w[q] - v[q]) / (thi - tlo);
    }
    if (!ok) throw Error("VelocityGradient: the positions of the values do not determine the gradient");
    std::vector<Term> terms;
    for (int q = 0; q < cnt; ++q)
        if (std::abs(w[q]) > 1e-14 * (deriv ? 1 / G.h : Real(1))) terms.push_back({first + q, w[q]});
    return terms;
}

// J / det J of the map at the reference point xi (P[0]) and its derivative along each reference axis (P[1 + b]), from the
// values at five points half a cell apart, inside the walls.
void piola(const MappedGeometry& map, int n, const std::array<stag::AxisGrid, 3>& G, const Real* xi, Real (*P)[9])
{
    constexpr int points = 5;
    const std::size_t N = static_cast<std::size_t>(n);
    std::vector<Real> at, J((1 + N * points) * N * N);
    Real pos[3][points];
    at.insert(at.end(), xi, xi + n);
    for (int b = 0; b < n; ++b) {
        Real first = xi[b] - G[b].h;
        if (!G[b].periodic) first = std::clamp(first, G[b].vertex(0), G[b].vertex(G[b].N) - 2 * G[b].h);
        for (int q = 0; q < points; ++q) {
            pos[b][q] = first + Real(0.5) * q * G[b].h;
            at.insert(at.end(), xi, xi + n);
            at[at.size() - N + static_cast<std::size_t>(b)] = pos[b][q];
        }
    }
    stag::grid_jacobian(map, at, J);
    const unsigned all = (1u << n) - 1u;
    const auto value = [&](std::size_t p, int e) { return J[p * N * N + static_cast<std::size_t>(e)] / sd::minor_det(&J[p * N * N], n, all, all); };
    for (int e = 0; e < n * n; ++e) P[0][e] = value(0, e);
    for (int b = 0; b < n; ++b) {
        Real w[points];
        sd::moment_weights(points, pos[b], pos[b], xi[b], xi[b], 1, w);
        for (int e = 0; e < n * n; ++e)
            for (int q = 0; q < points; ++q) P[1 + b][e] += w[q] * value(static_cast<std::size_t>(1 + b * points + q), e);
    }
}

} // namespace

// The rows act on X itself: no proxy at the cell centres in between, whose averages are second order.
void VelocityGradient::assemble_fourth_order(const FormSpace& target)
{
    const DiscreteManifold& M = target.manifold();
    const int n = M.dimension();
    const std::string who = "VelocityGradient of order 4";
    const bool flux = representation_of(domain_->type(), n) == VectorRepresentation::Flux;
    const auto* mapped = dynamic_cast<const MappedGeometry*>(&M.geometry());
    const std::array<stag::AxisGrid, 3> G = grids_of(M.geometry());
    for (int a = 0; a < n; ++a)
        if (G[a].N < 5) throw TypeError(who + ": needs at least 5 cells along each axis");
    DM xdm = domain_->dm(), ydm = range_->dm();
    const auto xl = sd::local_layout(xdm), yl = sd::local_layout(ydm);
    const auto xs = sd::slots_of(xdm, n), ys = sd::slots_of(ydm, n);
    PetscInt width = 0;
    DECLIB_PETSC(DMStagGetStencilWidth(xdm, &width));
    if (width < 2) throw TypeError(who + ": needs a topology stencil width of at least 2");
    const unsigned all = (1u << n) - 1;
    const Complex xc = domain_->cells().complex, yc = range_->cells().complex;
    const int storage = yc == Complex::Primal ? target.type().degree : n - target.type().degree;

    // A flux is divided by the measure of its face, with the sign of the unit velocity's flux through it: on a mapped
    // geometry that of the reference face, which leaves the average over it of det J times the reference velocity.
    std::optional<Form> unit;
    const PetscScalar* measure = nullptr;
    if (flux) {
        unit.emplace(domain_->zeros());
        const Geometry& measured = mapped ? *stag::reference_geometry(M.geometry()) : M.geometry();
        measured.de_rham(components_of([n](std::span<const Real>, std::span<Scalar> v) { std::fill_n(v.begin(), n, Scalar(1)); },
                                       n == 1 ? FieldKind::Components : FieldKind::NMinusOneForm, domain_->type(), n),
                         *unit);
        DECLIB_PETSC(VecGetArrayRead(unit->local_vec(), &measure));
    }
    // The values of component a: their stratum and slot.
    const auto stratum_of = [&](int a) {
        if (!flux) return xc == Complex::Primal ? 0u : all;
        return xc == Complex::Primal ? all ^ (1u << a) : 1u << a;
    };
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    const int gauss = mapped ? 2 : 1;
    for (unsigned T = 0; T <= all; ++T) {
        if (std::popcount(T) != storage) continue;
        const int ystratum = sd::stratum_index(T, n);
        std::array<Along, 3> to{};
        for (int c = 0; c < n; ++c) to[c] = along_axis(T, c, yc);
        const auto box = sd::owned_cells(ydm, T);
        for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
            for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                for (int ii = box.lo[0]; ii < box.hi[0]; ++ii) {
                    const int tgt[3] = {ii, jj, kk};
                    // On a mapped geometry the points of a Gauss rule on the reference cell, else the cell itself.
                    int points[3] = {1, 1, 1};
                    for (int c = 0; c < n; ++c) points[c] = to[c].extends ? gauss : 1;
                    for (int q = 0; q < points[0] * points[1] * points[2]; ++q) {
                        const int at[3] = {q % points[0], q / points[0] % points[1], q / (points[0] * points[1])};
                        Real xi[3] = {0, 0, 0}, jinv[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, share = 1;
                        if (mapped) {
                            for (int c = 0; c < n; ++c) {
                                Real lo = 0, hi = 0;
                                to[c].extent(G[c], tgt[c], lo, hi);
                                xi[c] = Real(0.5) * (lo + hi);
                                if (points[c] == 2) {
                                    xi[c] += (at[c] ? 1 : -1) * Real(0.5) * (hi - lo) * Real(0.57735026918962576451);
                                    share *= Real(0.5);
                                }
                            }
                            std::vector<Real> J(static_cast<std::size_t>(n * n));
                            stag::grid_jacobian(*mapped, std::span<const Real>(xi, static_cast<std::size_t>(n)), J);
                            if (!sd::inverse_jacobian(J.data(), n, jinv, mapped->is_orthogonal()))
                                throw Error("VelocityGradient: singular Jacobian of the map");
                        }
                        // X = (J / det J) q with the reference flux density q: P is J / det J at the point, then its
                        // derivative along each reference axis, and grad X = P grad q + (grad P) q.
                        Real P[4][9] = {};
                        if (mapped && flux) piola(*mapped, n, G, xi, P);
                        // The weight w of the value at `col` of component a, in row (i, c) for every c.
                        const auto add = [&](PetscInt col, int i, int b, Scalar w) {
                            for (int c = 0; c < n; ++c) {
                                if (!mapped && c != b) continue;
                                const Scalar wc = mapped ? w * jinv[b * n + c] : w;
                                if (wc == Scalar(0)) continue;
                                ri.push_back(yl.index(ii, jj, kk, ys.s[ystratum][i * n + c]));
                                ci.push_back(col);
                                vals.push_back(wc);
                            }
                        };
                        for (int a = 0; a < n; ++a) {
                            const unsigned S = stratum_of(a);
                            const int slot = xs.s[sd::stratum_index(S, n)][flux ? 0 : a];
                            // b == n: the values of q themselves, for (grad P) q.
                            for (int b = 0; b < (mapped && flux ? n + 1 : n); ++b) {
                                std::vector<Term> terms[3];
                                for (int c = 0; c < 3; ++c) {
                                    if (c >= n) {
                                        terms[c] = {{0, 1}};
                                        continue;
                                    }
                                    terms[c] = fourth_order(G[c], along_axis(S, c, xc), to[c], tgt[c], c == b, mapped ? &xi[c] : nullptr);
                                    for (const auto& t : terms[c])
                                        if (t.p < xl.g0[c] || t.p >= xl.g0[c] + xl.gn[c])
                                            throw TypeError(who + ": a rank has too few cells for the stencils beside a wall");
                                }
                                for (const auto& tz : terms[2])
                                    for (const auto& ty : terms[1])
                                        for (const auto& tx : terms[0]) {
                                            const PetscInt col = xl.index(tx.p, ty.p, tz.p, slot);
                                            const Scalar w = share * tx.w * ty.w * tz.w / (flux ? measure[col] : Scalar(1));
                                            if (!(mapped && flux)) {
                                                add(col, a, b, w);
                                                continue;
                                            }
                                            for (int i = 0; i < n; ++i) {
                                                if (b < n) add(col, i, b, w * P[0][i * n + a]);
                                                else
                                                    for (int e = 0; e < n; ++e) add(col, i, e, w * P[1 + e][i * n + a]);
                                            }
                                        }
                            }
                        }
                    }
                }
    }
    if (flux) DECLIB_PETSC(VecRestoreArrayRead(unit->local_vec(), &measure));
    A_ = detail::assemble_coo_local(ydm, xdm, ri, ci, vals, MATAIJKOKKOS);
}

VelocityGradient::~VelocityGradient() { MatDestroy(&A_); }

std::shared_ptr<const VelocityGradient> VelocityGradient::create(SpacePtr vector_space, SpacePtr target, int order)
{
    if (!vector_space || !target) throw Error("VelocityGradient::create: null space");
    return std::shared_ptr<const VelocityGradient>(new VelocityGradient(std::move(vector_space), std::move(target), order));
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
