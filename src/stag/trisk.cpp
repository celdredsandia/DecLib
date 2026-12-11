#include "stag/trisk.hpp"

#include <array>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <tuple>

#include "declib/core/error.hpp"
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

std::vector<TriskWEntry> trisk_w_entries(const FormSpace& t1, const FormSpace& s1, bool metric)
{
    require_scalar(t1, "TriskW");
    const TriskGrid g(t1, metric, "TriskW");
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
                        // Fluxes: dofs in the domain; under mapping I none through walls.
                        if (!g.present(e)) continue;
                        if (!g.mapping2() && g.wall_edge(e)) continue;
                        const Real v = w_column(t, R, b)[ka];
                        if (v == 0) continue;
                        out.push_back(TriskWEntry{a, e, ri, global(cg, g, e), v});
                    }
                }
            }
    }
    return out;
}

TriskCoo trisk_w_coo(const FormSpace& t1, const FormSpace& s1, bool metric)
{
    TriskCoo out;
    for (const TriskWEntry& e : trisk_w_entries(t1, s1, metric)) {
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

Mat assemble_trisk(DM ydm, DM xdm, const TriskCoo& coo, MatType type)
{
    std::vector<PetscInt> ri = coo.ri, ci = coo.ci;
    std::vector<PetscScalar> v = coo.v;
    return assemble_coo_global(ydm, xdm, ri, ci, v, type);
}

} // namespace declib::detail
