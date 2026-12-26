#include "stag/trisk.hpp"

#include <array>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <tuple>

#include "declib/core/error.hpp"
#include "declib/forms/form.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "stag/global_index.hpp"
#include "stag/trisk_grid.hpp"
#include "stag/measure_reader.hpp"
#include "stag/reference_grid.hpp"
#include "stag/stencil.hpp"
#include "stag/boundary.hpp"
#include "forms/boundary_writer.hpp"

namespace declib::detail {

using namespace trisk;

TriskCoo trisk_r_coo(const FormSpace& t2, const FormSpace& s2, bool metric)
{
    require_scalar(t2, "TriskR");
    const TriskGrid g(t2, metric, "TriskR");
    const stag::detail::GlobalIndex rg(s2.dm()), cg(t2.dm());
    TriskCoo out;
    const unsigned rows = g.mapping2() ? 3u : 0u;
    const auto box = stag::detail::owned_cells(s2.dm(), rows);
    for (int j = box.lo[1]; j < box.hi[1]; ++j)
        for (int i = box.lo[0]; i < box.hi[0]; ++i) {
            const Cell r{rows, i, j};
            const PetscInt ri = global(rg, g, r);
            if (g.mapping2()) {
                // Primal cell r takes from the dual cells of its vertices.
                for (const Cell& w : cell_vertices(r)) {
                    Real total = 0;
                    for (const Cell& c : vertex_cells(w))
                        if (g.present(c)) total += g.kite(c, w);
                    out.ri.push_back(ri);
                    out.ci.push_back(global(cg, g, w));
                    out.v.push_back(g.kite(r, w) / total);
                }
            } else {
                // The dual cell of vertex r takes from the primal cells around it.
                for (const Cell& c : vertex_cells(r)) {
                    if (!g.present(c)) continue;
                    Real total = 0;
                    for (const Cell& w : cell_vertices(c)) total += g.kite(c, w);
                    out.ri.push_back(ri);
                    out.ci.push_back(global(cg, g, c));
                    out.v.push_back(g.kite(c, r) / total);
                }
            }
        }
    return out;
}

std::vector<TriskWEntry> trisk_w_entries(const FormSpace& t1, const FormSpace& s1, bool metric,
                                         const std::vector<BoundaryRegion>& open_regions)
{
    require_scalar(t1, "TriskW");
    const TriskGrid g(t1, metric, "TriskW");
    const OpenFaces open(g, open_regions, "TriskW");
    const stag::detail::GlobalIndex rg(s1.dm()), cg(t1.dm());
    std::vector<TriskWEntry> out;
    for (unsigned A = 1; A <= 2; ++A) {
        const auto box = stag::detail::owned_cells(s1.dm(), A);
        for (int j = box.lo[1]; j < box.hi[1]; ++j)
            for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                const Cell a{A, i, j};
                const PetscInt ri = global(rg, g, a);
                // The twisted 2-cells with a among their spokes.
                const std::array<Cell, 2> cells =
                    g.mapping2() ? edge_vertices(a) : edge_cells(a);
                for (const Cell& c : cells) {
                    if (!g.present(c)) continue;
                    const TwistedCell t = twisted_cell(g, c);
                    int ka = -1;
                    for (int k = 0; k < 4; ++k)
                        if (g.same(t.spokes[k], a)) ka = k;
                    if (ka < 0) throw Error("TriskW: spoke not found (internal error)");
                    std::array<Real, 4> R{};
                    for (int k = 0; k < 4; ++k) R[k] = r_weight(g, t, k);
                    for (int b = 0; b < 4; ++b) {
                        if (b == ka) continue;
                        const Cell& e = t.spokes[b];
                        // Fluxes: dofs in the domain; under mapping I none through
                        // walls, except open ones.
                        if (!g.present(e)) continue;
                        if (!g.mapping2() && g.wall_edge(e) && !open.edge(g, e)) continue;
                        const Real v = w_column(t, R, b)[ka];
                        if (v == 0) continue;
                        out.push_back(TriskWEntry{a, e, ri, global(cg, g, e), v});
                    }
                }
            }
    }
    return out;
}

TriskCoo trisk_w_coo(const FormSpace& t1, const FormSpace& s1, bool metric, const std::vector<BoundaryRegion>& open)
{
    TriskCoo out;
    for (const TriskWEntry& e : trisk_w_entries(t1, s1, metric, open)) {
        out.ri.push_back(e.ri);
        out.ci.push_back(e.ci);
        out.v.push_back(e.v);
    }
    return out;
}

TriskCoo trisk_phi_coo(const FormSpace& t2, const FormSpace& edges, bool metric)
{
    require_scalar(t2, "Phi");
    const TriskGrid g(t2, metric, "Phi");
    const stag::detail::GlobalIndex rg(t2.dm()), cg(edges.dm());
    TriskCoo out;
    const unsigned rows = g.mapping2() ? 0u : 3u;
    const auto box = stag::detail::owned_cells(t2.dm(), rows);
    for (int j = box.lo[1]; j < box.hi[1]; ++j)
        for (int i = box.lo[0]; i < box.hi[0]; ++i) {
            const Cell c{rows, i, j};
            const PetscInt ri = global(rg, g, c);
            const TwistedCell t = twisted_cell(g, c);
            for (const Cell& e : t.spokes) {
                if (!g.present(e)) continue;
                const auto ends = edge_vertices(e);
                const auto sides = edge_cells(e);
                Real mine = 0, total = 0;
                if (g.mapping2()) {
                    // Diamond of e split between the dual cells of its two ends.
                    for (const Cell& w : ends) {
                        Real piece = 0;
                        for (const Cell& s : sides)
                            if (g.present(s)) piece += g.kite(s, w);
                        total += piece;
                        if (g.same(w, c)) mine = piece;
                    }
                } else {
                    // Diamond of e split between the primal cells on its two sides.
                    for (const Cell& s : sides) {
                        if (!g.present(s)) continue;
                        const Real piece = g.kite(s, ends[0]) + g.kite(s, ends[1]);
                        total += piece;
                        if (g.same(s, c)) mine = piece;
                    }
                }
                out.ri.push_back(ri);
                out.ci.push_back(global(cg, g, e));
                out.v.push_back(mine / total);
            }
        }
    return out;
}

TriskCoo trisk_blended_phi_coo(const FormSpace& t2, const FormSpace& edges, Real alpha)
{
    require_scalar(t2, "Phi");
    TriskCoo out = trisk_phi_coo(t2, edges, false);
    for (auto& v : out.v) v *= alpha;
    const TriskGrid g(t2, true, "Phi");
    const stag::detail::GlobalIndex rg(t2.dm()), cg(edges.dm());
    const unsigned rows = g.mapping2() ? 0u : 3u;
    const auto box = stag::detail::owned_cells(t2.dm(), rows);
    // The straight 2-cells overlapping twisted cell c with their kites
    // |v ∩ c|, the measure |v| (sum of its kites) and their edges with the
    // combinatorial weights 1 / (number of straight 2-cells of the edge).
    for (int j = box.lo[1]; j < box.hi[1]; ++j)
        for (int i = box.lo[0]; i < box.hi[0]; ++i) {
            const Cell c{rows, i, j};
            const PetscInt ri = global(rg, g, c);
            auto add_cell = [&](Real share, const std::array<Cell, 4>& es, bool primal_cell) {
                for (const Cell& e : es) {
                    if (!g.present(e)) continue;
                    int count = 0;
                    if (primal_cell) {
                        for (const Cell& x : edge_cells(e)) count += g.present(x) ? 1 : 0;
                    } else {
                        for (const Cell& x : edge_vertices(e)) count += g.present(x) ? 1 : 0;
                    }
                    out.ri.push_back(ri);
                    out.ci.push_back(global(cg, g, e));
                    out.v.push_back((1 - alpha) * share / count);
                }
            };
            if (g.mapping2()) {
                // c is the dual cell of vertex c; the straight cells are the primal cells around it.
                for (const Cell& v : vertex_cells(c)) {
                    if (!g.present(v)) continue;
                    Real area = 0;
                    for (const Cell& w : cell_vertices(v)) area += g.kite(v, w);
                    const std::array<Cell, 4> es = {Cell{1u, v.i, v.j}, Cell{1u, v.i, v.j + 1}, Cell{2u, v.i, v.j},
                                                    Cell{2u, v.i + 1, v.j}};
                    add_cell(g.kite(v, c) / area, es, true);
                }
            } else {
                // c is a primal cell; the straight cells are the dual cells of its vertices.
                for (const Cell& w : cell_vertices(c)) {
                    Real area = 0;
                    for (const Cell& x : vertex_cells(w))
                        if (g.present(x)) area += g.kite(x, w);
                    const std::array<Cell, 4> es = {Cell{1u, w.i, w.j}, Cell{1u, w.i - 1, w.j}, Cell{2u, w.i, w.j},
                                                    Cell{2u, w.i, w.j - 1}};
                    add_cell(g.kite(c, w) / area, es, false);
                }
            }
        }
    return out;
}

void require_phi_blend(const PhiOptions& o, const char* who)
{
    if (o.scheme == PhiScheme::Blended && !(o.blend >= 0 && o.blend <= 1))
        throw TypeError(std::string(who) + ": the blend of PhiScheme::Blended must lie in [0, 1], got " +
                        std::to_string(o.blend));
}

TriskCoo trisk_scheme_phi_coo(const FormSpace& t2, const FormSpace& edges, const PhiOptions& o, const char* who)
{
    switch (o.scheme) {
    case PhiScheme::Metric:
        return trisk_phi_coo(t2, edges, true);
    case PhiScheme::Blended:
        require_phi_blend(o, who);
        return trisk_blended_phi_coo(t2, edges, o.blend);
    default:
        return trisk_phi_coo(t2, edges, false);
    }
}

TriskCoo trisk_half_cell_coo(const FormSpace& t2, const FormSpace& t1)
{
    const char* who = "TriskHalfCellFlux";
    require_scalar(t1, who);
    const TriskGrid g(t1, false, who);
    if (!g.mapping2())
        throw TypeError(std::string(who) + ": needs GridMapping::straight_on_primal(); the twisted cells of "
                                           "twisted_on_primal() are not cut by the boundary");
    constexpr int depth = 3; // edges on the line inward that a boundary cell reaches
    for (int a = 0; a < 2; ++a)
        if (!g.periodic(a) && g.N(a) < depth)
            throw TypeError(std::string(who) + ": needs at least " + std::to_string(depth) +
                            " cells along an axis with boundaries, got " + std::to_string(g.N(a)));
    // With the lengths l_n of these edges, the pairing adjoint replaces the
    // value of the first one by l_1 times the linear extrapolation of the
    // densities of the next two: -1, (1 + r) l_1 / l_2, -r l_1 / l_3.
    const auto weight = [&](int a, bool high, int n) {
        const auto len = [&](int m) { return g.edge_length(a, high ? g.N(a) - 1 - m : m); };
        if (n == 0) return Real(-1);
        const Real r = (len(0) + len(1)) / (len(1) + len(2));
        return n == 1 ? (1 + r) * len(0) / len(1) : -r * len(0) / len(2);
    };
    const stag::detail::GlobalIndex ri(t1.dm()), ci(t2.dm());
    TriskCoo out;
    for (unsigned A = 1; A <= 2; ++A) {
        const int a = A == 1u ? 0 : 1;
        const auto box = stag::detail::owned_cells(t1.dm(), A);
        for (int j = box.lo[1]; j < box.hi[1]; ++j)
            for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                const Cell e{A, i, j};
                const int x = a == 0 ? i : j;
                for (bool high : {false, true}) {
                    // The boundary cell v at this end of the line of e, and the number of edges between them.
                    const int n = high ? g.N(a) - 1 - x : x;
                    const bool near = !g.periodic(a) && n < depth;
                    Cell v{0u, i, j};
                    (a == 0 ? v.i : v.j) = near ? (high ? g.N(a) : 0) : x;
                    Real w = 0;
                    if (near) {
                        // D_T[first edge of the line, v]
                        const TwistedCell t = twisted_cell(g, v);
                        int dt = 0;
                        for (int k = 0; k < 4; ++k)
                            if (t.spokes[k].axes == A && g.present(t.spokes[k])) dt = t.dt[k];
                        if (dt == 0) throw Error(std::string(who) + ": edge not found (internal error)");
                        w = weight(a, high, n) * dt;
                    }
                    out.ri.push_back(global(ri, g, e));
                    out.ci.push_back(global(ci, g, v));
                    out.v.push_back(w);
                }
            }
    }
    return out;
}

TriskCoo trisk_cross_average_coo(const FormSpace& s1)
{
    require_scalar(s1, "Hollingsworth");
    const TriskGrid g(s1, false, "Hollingsworth");
    const stag::detail::GlobalIndex gi(s1.dm());
    TriskCoo out;
    for (unsigned A = 1; A <= 2; ++A) {
        // The edge's velocity runs along axis a; its neighbours sit one row
        // away along the other axis.
        const int a = g.mapping2() ? (A == 1u ? 0 : 1) : (A == 1u ? 1 : 0);
        const int b = 1 - a;
        const auto box = stag::detail::owned_cells(s1.dm(), A);
        for (int j = box.lo[1]; j < box.hi[1]; ++j)
            for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                const Cell e{A, i, j};
                const PetscInt ri = global(gi, g, e);
                for (int d : {-1, 1}) {
                    Cell n = e;
                    (b == 0 ? n.i : n.j) += d;
                    out.ri.push_back(ri);
                    out.ci.push_back(g.present(n) ? global(gi, g, n) : ri);
                    out.v.push_back(0.5);
                }
            }
    }
    return out;
}

Vec trisk_cell_measures(const FormSpace& v2)
{
    const int n = v2.manifold().dimension();
    const CellSet cells = v2.cells();
    const MeasureReader m(v2.manifold().geometry().measure(cells), n);
    DM dm = v2.dm();
    const unsigned axes = cells.complex == Complex::Primal ? 3u : 0u;
    const auto layout = stag::detail::local_layout(dm);
    const auto slots = stag::detail::slots_of(dm, n);
    const int si = stag::detail::stratum_index(axes, n);
    Vec loc, out;
    DECLIB_PETSC(DMCreateLocalVector(dm, &loc));
    DECLIB_PETSC(VecSet(loc, 1));
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(loc, &a));
    const auto box = stag::detail::owned_cells(dm, axes);
    for (int j = box.lo[1]; j < box.hi[1]; ++j)
        for (int i = box.lo[0]; i < box.hi[0]; ++i) {
            const int idx[3] = {i, j, 0};
            a[layout.index(i, j, 0, slots.s[si][0])] = m(axes, idx);
        }
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    DECLIB_PETSC(DMCreateGlobalVector(dm, &out));
    DECLIB_PETSC(DMLocalToGlobal(dm, loc, INSERT_VALUES, out));
    DECLIB_PETSC(VecDestroy(&loc));
    return out;
}

void require_open_supported(const FormSpace& V, const std::vector<BoundaryRegion>& open, const char* who)
{
    if (open.empty()) return;
    const TriskGrid g(V, false, who);
    (void)OpenFaces(g, open, who);
}

std::vector<TriskSlotEntry> trisk_w_slot_entries(const FormSpace& t1, const FormSpace& s1, bool metric,
                                                 const std::vector<BoundaryRegion>& open_regions, bool by_vertex)
{
    std::vector<TriskSlotEntry> out;
    if (open_regions.empty()) return out;
    const TriskGrid g(t1, metric, "TriskW");
    const OpenFaces open(g, open_regions, "TriskW");
    if (!g.mapping2() || !open.any()) return out;
    // The outward spoke of a vertex on face (axis, side) (spokes: +x, +y, -x, -y).
    const auto outward_spoke = [](int axis, int side) { return axis == 0 ? (side == 1 ? 0 : 2) : (side == 1 ? 1 : 3); };
    // The entries of the slot of spoke b of the twisted cell t (the vertex
    // t.cell on open face (axis, side)): the wall edges next to b, one per
    // inner cell between them. At a corner of the box the one inner cell has
    // the wall edges of both faces around it, and they share its weight
    // equally: any share keeps PV compatibility there, and this one makes W of
    // a uniform flow across the open face exact on both.
    const auto entries_of_slot = [&](const TwistedCell& t, int b, int axis, int side, const auto& take) {
        const bool corner = !g.present(t.spokes[(b + 1) % 4]) || !g.present(t.spokes[(b + 3) % 4]);
        for (int d : {1, 3}) {
            const int ka = (b + d) % 4; // the wall edge of the face
            if (!g.present(t.spokes[ka])) continue;
            const int c = d == 1 ? ka : (b + 2) % 4; // the inner cell between ka and the spoke opposite to b
            if (!g.present(t.corners[c])) throw Error("TriskW: wall edge without an inner cell (internal error)");
            const Real r = r_weight(g, t, c);
            const auto add = [&](int k, Real share) {
                TriskSlotEntry e;
                e.row = t.spokes[k];
                e.face_edge = t.spokes[ka];
                e.slot = t.spokes[b];
                e.vertex = t.cell;
                e.axis = axis;
                e.side = side;
                e.outward = t.dt[b];
                e.inc = t.ds[c][k == c ? 0 : 1];
                if (e.inc == 0) throw Error("TriskW: wall edge without an inner cell (internal error)");
                e.r = share * r;
                e.v = e.outward * e.r / e.inc;
                if (take(e)) out.push_back(e);
            };
            add(ka, corner ? 0.5 : 1);
            if (corner) add((b + 2) % 4, 0.5);
        }
    };
    const auto slots_of_vertex = [&](const Cell& v, const auto& take) {
        const TwistedCell t = twisted_cell(g, v);
        for (int axis = 0; axis < 2; ++axis)
            for (int side = 0; side < 2; ++side)
                if (open.face(axis, side) && (axis == 0 ? v.i : v.j) == (side == 1 ? g.N(axis) : 0))
                    entries_of_slot(t, outward_spoke(axis, side), axis, side, take);
    };
    if (!by_vertex) {
        for (unsigned A = 1; A <= 2; ++A) {
            const auto box = stag::detail::owned_cells(s1.dm(), A);
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const Cell a{A, i, j};
                    if (!g.wall_edge(a)) continue;
                    for (const Cell& v : edge_vertices(a))
                        slots_of_vertex(v, [&](const TriskSlotEntry& e) { return g.same(e.row, a); });
                }
        }
        return out;
    }
    // By owned boundary vertex: every slot of the vertex with all its rows.
    const auto box = stag::detail::owned_cells(t1.dm(), 0u);
    for (int j = box.lo[1]; j < box.hi[1]; ++j)
        for (int i = box.lo[0]; i < box.hi[0]; ++i)
            slots_of_vertex(Cell{0u, i, j}, [](const TriskSlotEntry&) { return true; });
    return out;
}

bool trisk_has_slots(const FormSpace& t1, const std::vector<BoundaryRegion>& open)
{
    if (open.empty()) return false;
    const TriskGrid g(t1, false, "TriskW");
    return g.mapping2() && OpenFaces(g, open, "TriskW").any();
}

TriskSlotLift trisk_slot_lift(const FormSpace& t1, const FormSpace& s1, const std::vector<TriskSlotEntry>& entries)
{
    TriskSlotLift out;
    if (entries.empty()) return out;
    const auto slay = stag::detail::local_layout(s1.dm());
    const auto tlay = stag::detail::local_layout(t1.dm());
    const auto ss = stag::detail::slots_of(s1.dm(), 2);
    const auto ts = stag::detail::slots_of(t1.dm(), 2);
    for (const TriskSlotEntry& e : entries) {
        out.row.push_back(slay.index(e.row.i, e.row.j, 0, ss.s[stag::detail::stratum_index(e.row.axes, 2)][0]));
        out.col.push_back(tlay.index(e.slot.i, e.slot.j, 0, ts.s[stag::detail::stratum_index(e.slot.axes, 2)][0]));
        out.w.push_back(e.v);
    }
    return out;
}

void add_slot_lift(const FormSpace& s1, const std::vector<int>& row, const std::vector<int>& col,
                   const std::vector<Real>& w, const Form& x, Vec y, const std::vector<PetscScalar>* coef)
{
    DM dm = s1.dm();
    Vec loc;
    DECLIB_PETSC(DMGetLocalVector(dm, &loc));
    DECLIB_PETSC(VecSet(loc, 0));
    PetscScalar* a;
    const PetscScalar* xa;
    Vec xl = x.local_vec();
    DECLIB_PETSC(VecGetArray(loc, &a));
    DECLIB_PETSC(VecGetArrayRead(xl, &xa));
    for (std::size_t k = 0; k < w.size(); ++k)
        a[row[k]] += w[k] * (coef ? (*coef)[k] : PetscScalar(1)) * xa[col[k]];
    DECLIB_PETSC(VecRestoreArrayRead(xl, &xa));
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    DECLIB_PETSC(DMLocalToGlobal(dm, loc, ADD_VALUES, y));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &loc));
}

void slot_lift_transpose(const std::vector<int>& row, const std::vector<int>& col, const std::vector<Real>& w,
                         const Form& y, Form& x, const std::vector<PetscScalar>* coef)
{
    x.clear_exterior_values();
    Vec xl = x.local_vec();
    stag::detail::outside_scale(x.space().dm(), xl, 0);
    PetscScalar* a;
    const PetscScalar* ya;
    Vec yl = y.local_vec();
    DECLIB_PETSC(VecGetArray(xl, &a));
    DECLIB_PETSC(VecGetArrayRead(yl, &ya));
    // Each entry on one rank (its row is owned there): the fold sums the copies.
    for (std::size_t k = 0; k < w.size(); ++k)
        a[col[k]] += w[k] * (coef ? (*coef)[k] : PetscScalar(1)) * ya[row[k]];
    DECLIB_PETSC(VecRestoreArrayRead(yl, &ya));
    DECLIB_PETSC(VecRestoreArray(xl, &a));
    FormBoundaryWriter::mark_covector(x);
}

Mat assemble_trisk(DM ydm, DM xdm, const TriskCoo& coo, MatType type)
{
    std::vector<PetscInt> ri = coo.ri, ci = coo.ci;
    std::vector<PetscScalar> v = coo.v;
    return assemble_coo_global(ydm, xdm, ri, ci, v, type);
}

} // namespace declib::detail
