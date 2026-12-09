#include "declib/io/checkpoint.hpp"

#include "declib/core/error.hpp"

#ifdef DECLIB_HAVE_HDF5

#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#include <petscviewerhdf5.h>

#include "declib/declib.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_space_data.hpp"
#include "io/hdf5_util.hpp"
#include "io/stag_dmda.hpp"

namespace declib {

namespace {

namespace h = io::detail;

constexpr long long format_version = 2;
const char* const axis_letters = "xyz";

// ------------------------------------------------------------ names

std::string stratum_name(unsigned axes, int dim)
{
    const int k = std::popcount(axes);
    if (k == 0) return "vertex";
    if (k == dim) return "element";
    std::string s = k == 1 ? "edge_" : "face_";
    for (int a = 0; a < dim; ++a)
        if ((axes >> a) & 1u) s += axis_letters[a];
    return s;
}

std::string to_str(Orientation o) { return o == Orientation::Straight ? "straight" : "twisted"; }
std::string to_str(Complex c) { return c == Complex::Primal ? "primal" : "dual"; }

Orientation orientation_of(const std::string& s)
{
    if (s == "straight") return Orientation::Straight;
    if (s == "twisted") return Orientation::Twisted;
    throw Error("checkpoint file: unknown orientation " + s);
}

std::string to_str(BundleKind k)
{
    switch (k) {
    case BundleKind::Scalar: return "scalar";
    case BundleKind::Trivial: return "trivial";
    case BundleKind::Tangent: return "tangent";
    case BundleKind::Cotangent: return "cotangent";
    case BundleKind::Custom: return "custom";
    }
    return "custom";
}

std::string to_str(stag::Boundary b)
{
    switch (b) {
    case stag::Boundary::Periodic: return "periodic";
    case stag::Boundary::Ghosted: return "ghosted";
    case stag::Boundary::None: return "none";
    }
    return "none";
}

stag::Boundary boundary_of(const std::string& s)
{
    if (s == "periodic") return stag::Boundary::Periodic;
    if (s == "ghosted") return stag::Boundary::Ghosted;
    if (s == "none") return stag::Boundary::None;
    throw Error("checkpoint file: unknown boundary type " + s);
}

std::vector<std::string> split(const std::string& s, char sep)
{
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep)) out.push_back(item);
    return out;
}

// ------------------------------------------------------------ meshes

struct MeshInfo {
    int dim = 0;
    long long cells[3] = {1, 1, 1};
    stag::Boundary boundary[3] = {stag::Boundary::Periodic, stag::Boundary::Periodic, stag::Boundary::Periodic};
    long long stencil_width = 1;
    Real lengths[3] = {1, 1, 1};
    Real origin[3] = {0, 0, 0};
    stag::AxisLayout layout[3] = {stag::AxisLayout::UniformPrimal, stag::AxisLayout::UniformPrimal,
                                  stag::AxisLayout::UniformPrimal};
    bool straight_on_primal = true;
    std::string geometry =
        "rectilinear"; // or "analytic", "polynomial": lengths, origin, layout describe the reference grid
    bool orthogonal = false;              // mapped: declared orthogonal map
    Real checksum = 0;                    // mapped: fingerprint of the map (sum of weighted point images)
    bool barycentric = false;             // mapped: barycentric dual placement
    int degree = 0;                       // polynomial: degree of the coordinates; analytic: checkpoint degree
    bool separable = false;               // analytic: separable map x_a = f_a(xi_a)
    std::vector<Real> planes[3];          // separable: physical coordinates of the vertex planes

    [[nodiscard]] bool mapped() const { return geometry == "analytic" || geometry == "polynomial"; }
    // A <g>/nodes dataset: always for a polynomial mesh, for an analytic one saved above degree 2.
    [[nodiscard]] bool has_nodes() const { return geometry == "polynomial" || (geometry == "analytic" && degree > 2); }
    // Degree of the polynomial geometry a mesh is rebuilt as without its map.
    [[nodiscard]] int node_degree() const { return geometry == "polynomial" || degree > 2 ? degree : 2; }
    std::vector<long long> ranks;
    std::vector<long long> ownership[3];

    [[nodiscard]] bool periodic(int a) const { return boundary[a] == stag::Boundary::Periodic; }

    // The axis grid of axis a, as RectilinearGeometry builds it.
    [[nodiscard]] stag::AxisGrid axis(int a) const
    {
        return stag::AxisGrid::make(static_cast<int>(cells[a]), periodic(a), layout[a], origin[a], lengths[a]);
    }

    // True if some axis has positions off the uniform primal grid.
    [[nodiscard]] bool irregular() const
    {
        for (int a = 0; a < dim; ++a)
            if (axis(a).irregular()) return true;
        return false;
    }
};

// Per-axis value of the mesh attribute "uniform": "primal" and "dual" (the
// uniform layouts, as format version 2 has always written them),
// "shifted_dual" and "shifted_both".
const char* layout_name(stag::AxisLayout l)
{
    switch (l) {
    case stag::AxisLayout::UniformDual:
        return "dual";
    case stag::AxisLayout::ShiftedDual:
        return "shifted_dual";
    case stag::AxisLayout::ShiftedBoth:
        return "shifted_both";
    default:
        return "primal";
    }
}

stag::AxisLayout layout_of(const std::string& c, const std::string& g)
{
    if (c == "primal") return stag::AxisLayout::UniformPrimal;
    if (c == "dual") return stag::AxisLayout::UniformDual;
    if (c == "shifted_dual") return stag::AxisLayout::ShiftedDual;
    if (c == "shifted_both") return stag::AxisLayout::ShiftedBoth;
    throw Error("checkpoint file: unknown axis layout \"" + c + "\" in " + g + " (written by a newer DecLib++?)");
}

bool same_real(Real a, Real b) { return std::abs(a - b) <= 1e-12 * std::max<Real>({Real(1), std::abs(a), std::abs(b)}); }

bool same_mesh(const MeshInfo& a, const MeshInfo& b)
{
    if (a.dim != b.dim || a.stencil_width != b.stencil_width ||
        a.straight_on_primal != b.straight_on_primal || a.geometry != b.geometry)
        return false;
    if (a.mapped() &&
        (a.orthogonal != b.orthogonal || a.barycentric != b.barycentric || a.degree != b.degree ||
         std::abs(a.checksum - b.checksum) > 1e-10 * std::max<Real>({Real(1), std::abs(a.checksum), std::abs(b.checksum)})))
        return false;
    for (int i = 0; i < a.dim; ++i)
        if (a.cells[i] != b.cells[i] || a.boundary[i] != b.boundary[i] || !same_real(a.lengths[i], b.lengths[i]) ||
            !same_real(a.origin[i], b.origin[i]) || a.layout[i] != b.layout[i])
            return false;
    return true;
}

// A fingerprint of an analytic map: a weighted sum, over the owned primal
// n-cells, of the images of their reference centres and low corners. The
// weights depend on the axis and on the global cell index (so the sum does
// not depend on the decomposition, and symmetric perturbations do not cancel).
template <int Dim>
Real map_checksum(const stag::Topology<Dim>& topo, const stag::GridMappedGeometry<Dim>& g)
{
    PetscInt start[3] = {0, 0, 0}, count[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetCorners(topo.base_dm(), &start[0], &start[1], &start[2], &count[0], &count[1], &count[2],
                                  nullptr, nullptr, nullptr));
    std::vector<Real> xi, wt;
    for (PetscInt k = start[2]; k < start[2] + (Dim > 2 ? count[2] : 1); ++k)
        for (PetscInt j = start[1]; j < start[1] + (Dim > 1 ? count[1] : 1); ++j)
            for (PetscInt i = start[0]; i < start[0] + count[0]; ++i) {
                const PetscInt idx[3] = {i, j, k};
                unsigned long long id = 0;
                for (int a = Dim - 1; a >= 0; --a)
                    id = id * static_cast<unsigned long long>(topo.options().cells[a]) + static_cast<unsigned long long>(idx[a]);
                const Real w = 1 + static_cast<Real>((id * 2654435761ULL) % 1000ULL) / 1000;
                for (int a = 0; a < Dim; ++a) xi.push_back(g.reference_axis(a).centre(static_cast<int>(idx[a])));
                for (int a = 0; a < Dim; ++a) xi.push_back(g.reference_axis(a).vertex(static_cast<int>(idx[a])));
                for (int r = 0; r < 2 * Dim; ++r) wt.push_back(w * static_cast<Real>(r % Dim + 1));
            }
    std::vector<Real> x(xi.size());
    g.map(xi, x);
    Real sum = 0;
    for (std::size_t p = 0; p < x.size(); ++p) sum += wt[p] * x[p];
    DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPIU_REAL, MPI_SUM, topo.comm()));
    return sum;
}

template <int Dim>
bool fill_info(const DiscreteManifold& M, MeshInfo& info)
{
    const auto* topo = dynamic_cast<const stag::Topology<Dim>*>(&M.topology());
    if (!topo) return false;
    const auto* geom = dynamic_cast<const stag::RectilinearGeometry<Dim>*>(&M.geometry());
    const auto* mapped = dynamic_cast<const stag::GridMappedGeometry<Dim>*>(&M.geometry());
    if (!geom && !mapped)
        throw TypeError("CheckpointFile: only meshes with a RectilinearGeometry, AnalyticGeometry or "
                        "PolynomialGeometry can be saved; other geometries are not implemented yet");
    const auto& o = topo->options();
    info.dim = Dim;
    const auto own = topo->ownership_ranges();
    if (mapped) {
        const auto* poly = dynamic_cast<const stag::PolynomialGeometry<Dim>*>(mapped);
        const auto* an = dynamic_cast<const stag::AnalyticGeometry<Dim>*>(mapped);
        info.geometry = poly ? "polynomial" : "analytic";
        info.degree = poly ? poly->degree() : an ? an->checkpoint_degree() : 2;
        info.orthogonal = mapped->is_orthogonal() && Dim > 1;
        info.barycentric = mapped->dual_placement() == DualPlacement::Barycentric;
        info.checksum = map_checksum<Dim>(*topo, *mapped);
        if (const auto* an = dynamic_cast<const stag::AnalyticGeometry<Dim>*>(mapped); an && an->is_separable()) {
            info.separable = true;
            for (int a = 0; a < Dim; ++a) info.planes[a] = an->vertex_planes(a);
        }
    }
    for (int a = 0; a < Dim; ++a) {
        info.cells[a] = o.cells[a];
        info.boundary[a] = o.boundary[a];
        info.lengths[a] = geom ? geom->length(a) : mapped->length(a);
        info.origin[a] = geom ? geom->origin(a) : mapped->origin(a);
        info.layout[a] = geom ? geom->layout(a) : mapped->layout(a);
        info.ranks.push_back(static_cast<long long>(own[a].size()));
        info.ownership[a].assign(own[a].begin(), own[a].end());
    }
    info.stencil_width = topo->stencil_width();
    info.straight_on_primal = M.mapping() == GridMapping::straight_on_primal();
    return true;
}

MeshInfo info_of(const DiscreteManifold& M)
{
    MeshInfo info;
    if (fill_info<1>(M, info) || fill_info<2>(M, info) || fill_info<3>(M, info)) return info;
    throw TypeError("CheckpointFile: only structured (DMStag) meshes can be saved");
}

void write_mesh(PetscViewer v, const std::string& g, const MeshInfo& m)
{
    h::write_attr(v, g, "backend", std::string("stag"));
    h::write_attr(v, g, "dim", static_cast<long long>(m.dim));
    h::write_array_attr(v, g, "cells", std::span<const long long>(m.cells, static_cast<std::size_t>(m.dim)));
    std::string b;
    for (int a = 0; a < m.dim; ++a) b += (a ? "," : "") + to_str(m.boundary[a]);
    h::write_attr(v, g, "boundary", b);
    h::write_attr(v, g, "dual_boundary", std::string("extended")); // the only dual closure; kept for the layout
    h::write_attr(v, g, "stencil_width", m.stencil_width);
    h::write_attr(v, g, "mapping", std::string(m.straight_on_primal ? "straight_on_primal" : "twisted_on_primal"));
    h::write_attr(v, g, "geometry", m.geometry);
    if (m.mapped()) {
        h::write_attr(v, g, "orthogonal", static_cast<long long>(m.orthogonal ? 1 : 0));
        h::write_attr(v, g, "map_checksum", m.checksum);
        h::write_attr(v, g, "dual_placement", std::string(m.barycentric ? "barycentric" : "reference_centre"));
        if (m.separable) {
            h::write_attr(v, g, "separable", static_cast<long long>(1));
            for (int a = 0; a < m.dim; ++a)
                h::write_array_attr(v, g, std::string("vertex_planes_") + axis_letters[a], std::span<const Real>(m.planes[a]));
        }
    }
    if (m.has_nodes()) h::write_attr(v, g, "degree", static_cast<long long>(m.degree));
    h::write_array_attr(v, g, "lengths", std::span<const Real>(m.lengths, static_cast<std::size_t>(m.dim)));
    std::string u;
    for (int a = 0; a < m.dim; ++a) u += std::string(a ? "," : "") + layout_name(m.layout[a]);
    h::write_attr(v, g, "uniform", u);
    h::write_array_attr(v, g, "origin", std::span<const Real>(m.origin, static_cast<std::size_t>(m.dim)));
    h::write_array_attr(v, g, "ranks", std::span<const long long>(m.ranks));
    for (int a = 0; a < m.dim; ++a)
        h::write_array_attr(v, g, std::string("ownership_") + axis_letters[a], std::span<const long long>(m.ownership[a]));
}

MeshInfo read_mesh(PetscViewer v, const std::string& g)
{
    if (!h::has_group(v, g)) throw Error("checkpoint file: no mesh " + g);
    MeshInfo m;
    if (h::read_string_attr(v, g, "backend") != "stag") throw Error("checkpoint file: unsupported backend in " + g);
    // Format version 1 wrote "uniform": a rectilinear geometry with uniform primal cells.
    const std::string geometry = h::read_string_attr(v, g, "geometry");
    if (geometry != "uniform" && geometry != "rectilinear" && geometry != "analytic" && geometry != "polynomial")
        throw Error("checkpoint file: unsupported geometry in " + g);
    m.geometry = geometry == "uniform" ? std::string("rectilinear") : geometry;
    if (m.mapped()) {
        m.orthogonal = h::read_int_attr(v, g, "orthogonal") != 0;
        m.checksum = h::read_real_attr(v, g, "map_checksum");
        if (h::has_attr(v, g, "dual_placement")) {
            const std::string dp = h::read_string_attr(v, g, "dual_placement");
            if (dp != "barycentric" && dp != "reference_centre") throw Error("checkpoint file: bad dual placement in " + g);
            m.barycentric = dp == "barycentric";
        }
        if (h::has_attr(v, g, "separable") && h::read_int_attr(v, g, "separable") != 0) {
            m.separable = true;
            for (int a = 0; a < 3; ++a) {
                const std::string name = std::string("vertex_planes_") + axis_letters[a];
                if (h::has_attr(v, g, name)) m.planes[a] = h::read_real_array_attr(v, g, name);
            }
        }
    }
    if (m.geometry == "polynomial") {
        m.degree = static_cast<int>(h::read_int_attr(v, g, "degree"));
        if (m.degree < 1 || m.degree > 5) throw Error("checkpoint file: bad coordinate degree in " + g);
    } else if (m.geometry == "analytic") {
        // Saved above degree 2: the nodes of the interpolant of that degree are stored too.
        m.degree = h::has_attr(v, g, "degree") ? static_cast<int>(h::read_int_attr(v, g, "degree")) : 2;
        if (m.degree < 2 || m.degree > 5) throw Error("checkpoint file: bad checkpoint degree in " + g);
    }
    m.dim = static_cast<int>(h::read_int_attr(v, g, "dim"));
    if (m.dim < 1 || m.dim > 3) throw Error("checkpoint file: bad dimension in " + g);
    const auto cells = h::read_int_array_attr(v, g, "cells");
    const auto lengths = h::read_real_array_attr(v, g, "lengths");
    const auto origin = h::read_real_array_attr(v, g, "origin");
    const auto bnd = split(h::read_string_attr(v, g, "boundary"), ',');
    if (cells.size() != static_cast<std::size_t>(m.dim) || lengths.size() != cells.size() ||
        origin.size() != cells.size() || bnd.size() != cells.size())
        throw Error("checkpoint file: inconsistent mesh attributes in " + g);
    for (int a = 0; a < m.dim; ++a) {
        m.cells[a] = cells[static_cast<std::size_t>(a)];
        m.lengths[a] = lengths[static_cast<std::size_t>(a)];
        m.origin[a] = origin[static_cast<std::size_t>(a)];
        m.boundary[a] = boundary_of(bnd[static_cast<std::size_t>(a)]);
    }
    if (geometry != "uniform") {
        const auto uni = split(h::read_string_attr(v, g, "uniform"), ',');
        if (uni.size() != cells.size()) throw Error("checkpoint file: inconsistent mesh attributes in " + g);
        for (int a = 0; a < m.dim; ++a) {
            const std::string& c = uni[static_cast<std::size_t>(a)];
            m.layout[a] = layout_of(c, g);
        }
    }
    if (h::read_string_attr(v, g, "dual_boundary") != "extended")
        throw Error("checkpoint file: unsupported dual boundary in " + g);
    m.stencil_width = h::read_int_attr(v, g, "stencil_width");
    m.straight_on_primal = h::read_string_attr(v, g, "mapping") == "straight_on_primal";
    if (h::has_attr(v, g, "ranks")) m.ranks = h::read_int_array_attr(v, g, "ranks");
    for (int a = 0; a < m.dim; ++a) {
        const std::string n = std::string("ownership_") + axis_letters[a];
        if (h::has_attr(v, g, n)) m.ownership[a] = h::read_int_array_attr(v, g, n);
    }
    return m;
}

// `nodes`: for a mesh rebuilt without its map, the node grid of its
// polynomial geometry (degree m.node_degree()).
template <int Dim>
std::shared_ptr<const DiscreteManifold> build_manifold(MPI_Comm comm, const MeshInfo& m, bool reuse_layout,
                                                       const std::vector<PetscInt>& ranks, const MapFunction& map,
                                                       const MapFunction& jacobian, const std::vector<Real>& nodes)
{
    typename stag::Topology<Dim>::Options o;
    for (int a = 0; a < Dim; ++a) {
        o.cells[a] = static_cast<PetscInt>(m.cells[a]);
        o.boundary[a] = m.boundary[a];
        if (!ranks.empty()) o.ranks[a] = ranks[static_cast<std::size_t>(a)];
        else if (reuse_layout) o.ownership[a].assign(m.ownership[a].begin(), m.ownership[a].end());
    }
    o.stencil_width = static_cast<int>(m.stencil_width);
    auto topo = stag::Topology<Dim>::create(comm, o);
    const GridMapping mapping =
        m.straight_on_primal ? GridMapping::straight_on_primal() : GridMapping::twisted_on_primal();
    if (m.mapped() && !map) {
        typename stag::PolynomialGeometry<Dim>::Options po;
        po.degree = m.node_degree();
        // CG coordinates are never orthogonal (only analytic maps are).
        po.dual_placement = m.barycentric ? DualPlacement::Barycentric : DualPlacement::ReferenceCentre;
        for (int a = 0; a < Dim; ++a) {
            po.lengths[a] = m.lengths[a];
            po.origin[a] = m.origin[a];
            po.layout[a] = m.layout[a];
        }
        return DiscreteManifold::create(topo, stag::PolynomialGeometry<Dim>::create(topo, nodes, po), mapping);
    }
    if (m.geometry == "analytic") {
        typename stag::AnalyticGeometry<Dim>::Options ao;
        ao.map = map;
        ao.jacobian = jacobian;
        ao.orthogonal = m.orthogonal;
        ao.dual_placement = m.barycentric ? DualPlacement::Barycentric : DualPlacement::ReferenceCentre;
        ao.checkpoint_degree = m.degree;
        for (int a = 0; a < Dim; ++a) {
            ao.lengths[a] = m.lengths[a];
            ao.origin[a] = m.origin[a];
            ao.layout[a] = m.layout[a];
        }
        auto ag = stag::AnalyticGeometry<Dim>::create(topo, ao);
        const Real c = map_checksum<Dim>(*topo, *ag);
        if (std::abs(c - m.checksum) > 1e-10 * std::max<Real>({Real(1), std::abs(c), std::abs(m.checksum)}))
            throw Error("CheckpointFile::load_manifold: the map does not reproduce the saved mesh");
        return DiscreteManifold::create(topo, ag, mapping);
    }
    typename stag::RectilinearGeometry<Dim>::Options go;
    for (int a = 0; a < Dim; ++a) {
        go.lengths[a] = m.lengths[a];
        go.origin[a] = m.origin[a];
        go.layout[a] = m.layout[a];
    }
    auto geom = stag::RectilinearGeometry<Dim>::create(topo, go);
    return DiscreteManifold::create(topo, geom,
                                    m.straight_on_primal ? GridMapping::straight_on_primal()
                                                         : GridMapping::twisted_on_primal());
}

// ------------------------------------------------------------ form types

Bundle bundle_of(const std::string& kind, int rank, Orientation fiber, int n)
{
    if (kind == "scalar") return Bundle::scalar();
    if (kind == "trivial") return Bundle::trivial(rank);
    if (kind == "tangent") return Bundle::tangent(n);
    if (kind == "cotangent") return Bundle::cotangent(n, fiber);
    throw Error("checkpoint file: forms valued in a custom bundle cannot be described from the file");
}

// Strata (axis masks) carrying the values of a domain space.
std::vector<unsigned> value_strata(const FormSpace& space)
{
    const int n = space.manifold().dimension();
    const int k = space.type().degree;
    const int sd = space.cells().complex == Complex::Primal ? k : n - k;
    std::vector<unsigned> out;
    for (unsigned axes = 0; axes < (1u << n); ++axes)
        if (std::popcount(axes) == sd) out.push_back(axes);
    return out;
}

// ------------------------------------------------------------ boundary order

// Decomposition-independent order of the values of a boundary space: each
// value's primal boundary cell gets a key (stratum, i, j, k); the natural
// position is the key's rank among all keys.
struct BoundaryOrder {
    std::vector<PetscInt> pos;        // natural position of each local value cell
    std::vector<long long> sorted;    // all keys, sorted
    long long extent[3] = {1, 1, 1};  // N + 1 per axis (1 beyond the dimension)
    int r = 1;

    [[nodiscard]] PetscInt size() const { return static_cast<PetscInt>(sorted.size()); }
};

BoundaryOrder boundary_order(const FormSpace& space)
{
    const auto& d = detail::boundary_data(space);
    BoundaryOrder o;
    o.r = d.r;
    PetscInt N[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetGlobalSizes(d.domain->dm(), &N[0], &N[1], &N[2]));
    for (int a = 0; a < d.n; ++a) o.extent[a] = N[a] + 1;
    std::vector<long long> keys(d.cells());
    for (std::size_t c = 0; c < d.cells(); ++c) {
        const auto& b = d.pairs[static_cast<std::size_t>(d.cell_pair[c])];
        keys[c] = ((static_cast<long long>(b.axes) * o.extent[2] + b.p[2]) * o.extent[1] + b.p[1]) * o.extent[0] + b.p[0];
    }
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(d.domain->dm()));
    int size;
    MPI_Comm_size(comm, &size);
    int nloc = static_cast<int>(keys.size());
    std::vector<int> counts(static_cast<std::size_t>(size)), displs(static_cast<std::size_t>(size), 0);
    MPI_Allgather(&nloc, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    for (int i = 1; i < size; ++i) displs[static_cast<std::size_t>(i)] = displs[static_cast<std::size_t>(i - 1)] + counts[static_cast<std::size_t>(i - 1)];
    o.sorted.resize(static_cast<std::size_t>(displs.back() + counts.back()));
    MPI_Allgatherv(keys.data(), nloc, MPI_LONG_LONG, o.sorted.data(), counts.data(), displs.data(), MPI_LONG_LONG, comm);
    std::sort(o.sorted.begin(), o.sorted.end());
    o.pos.resize(keys.size());
    for (std::size_t c = 0; c < keys.size(); ++c)
        o.pos[c] = static_cast<PetscInt>(std::lower_bound(o.sorted.begin(), o.sorted.end(), keys[c]) - o.sorted.begin());
    return o;
}

// Rows (axes, i, j, k) of the sorted keys.
std::vector<long long> boundary_cells(const BoundaryOrder& o)
{
    std::vector<long long> rows;
    rows.reserve(o.sorted.size() * 4);
    for (long long key : o.sorted) {
        const long long i = key % o.extent[0];
        key /= o.extent[0];
        const long long j = key % o.extent[1];
        key /= o.extent[1];
        const long long k = key % o.extent[2];
        key /= o.extent[2];
        rows.insert(rows.end(), {key, i, j, k});
    }
    return rows;
}

// A natural vector of the boundary values and the scatter from the boundary space.
struct NaturalBoundary {
    Vec nat = nullptr;
    VecScatter scatter = nullptr;
    NaturalBoundary(const BoundaryOrder& o, Vec bvec)
    {
        MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(bvec));
        DECLIB_PETSC(VecCreate(comm, &nat));
        DECLIB_PETSC(VecSetSizes(nat, PETSC_DECIDE, o.size() * o.r));
        DECLIB_PETSC(VecSetBlockSize(nat, o.r));
        DECLIB_PETSC(VecSetType(nat, VECSTANDARD));
        PetscInt lo, hi;
        DECLIB_PETSC(VecGetOwnershipRange(bvec, &lo, &hi));
        std::vector<PetscInt> to;
        to.reserve(o.pos.size() * static_cast<std::size_t>(o.r));
        for (PetscInt p : o.pos)
            for (int j = 0; j < o.r; ++j) to.push_back(p * o.r + j);
        if (static_cast<PetscInt>(to.size()) != hi - lo) throw Error("CheckpointFile: boundary layout mismatch");
        IS isf, ist;
        DECLIB_PETSC(ISCreateStride(PETSC_COMM_SELF, hi - lo, lo, 1, &isf));
        DECLIB_PETSC(ISCreateGeneral(PETSC_COMM_SELF, static_cast<PetscInt>(to.size()), to.data(), PETSC_COPY_VALUES, &ist));
        DECLIB_PETSC(VecScatterCreate(bvec, isf, nat, ist, &scatter));
        ISDestroy(&isf);
        ISDestroy(&ist);
    }
    NaturalBoundary(const NaturalBoundary&) = delete;
    NaturalBoundary& operator=(const NaturalBoundary&) = delete;
    ~NaturalBoundary()
    {
        VecScatterDestroy(&scatter);
        VecDestroy(&nat);
    }
};

// Pop pushed groups and timestepping on scope exit.
struct GroupScope {
    PetscViewer v;
    GroupScope(PetscViewer viewer, const std::string& g) : v(viewer) { DECLIB_PETSC(PetscViewerHDF5PushGroup(v, g.c_str())); }
    GroupScope(const GroupScope&) = delete;
    GroupScope& operator=(const GroupScope&) = delete;
    ~GroupScope() { PetscViewerHDF5PopGroup(v); }
};

struct TimestepScope {
    PetscViewer v = nullptr;
    TimestepScope(PetscViewer viewer, std::optional<int> step)
    {
        if (!step) return;
        v = viewer;
        DECLIB_PETSC(PetscViewerHDF5PushTimestepping(v));
        DECLIB_PETSC(PetscViewerHDF5SetTimestep(v, *step));
    }
    TimestepScope(const TimestepScope&) = delete;
    TimestepScope& operator=(const TimestepScope&) = delete;
    ~TimestepScope()
    {
        if (v) PetscViewerHDF5PopTimestepping(v);
    }
};

std::string form_group(const std::string& name) { return "/forms/" + name; }
std::string mesh_group(const std::string& name) { return "/meshes/" + name; }

void check_name(const std::string& name)
{
    if (name.empty() || name.find('/') != std::string::npos || name == "." || name == "..")
        throw Error("CheckpointFile: names must be non-empty and contain no '/', got '" + name + "'");
}

} // namespace

// ============================================================ Impl

struct CheckpointFile::Impl {
    MPI_Comm comm = MPI_COMM_NULL;
    std::string path;
    FileMode mode = FileMode::Read;
    PetscViewer viewer = nullptr;
    std::optional<Real> step_time;

    struct Known {
        const DiscreteManifold* ptr;
        std::weak_ptr<const DiscreteManifold> alive;
        std::string name;
    };
    std::vector<Known> known;

    struct CachedDA {
        DM stag;
        unsigned axes;
        PetscInt dof;
        DM da;
    };
    std::vector<CachedDA> das;

    ~Impl() { release(); }

    void release()
    {
        for (auto& c : das) {
            DMDestroy(&c.da);
            DMDestroy(&c.stag);
        }
        das.clear();
        if (viewer) PetscViewerDestroy(&viewer);
    }

    void require_open() const
    {
        if (!viewer) throw Error("CheckpointFile: the file is closed");
    }

    void require_writable() const
    {
        require_open();
        if (mode == FileMode::Read) throw Error("CheckpointFile: " + path + " is open for reading only");
    }

    DM dmda(DM stag, unsigned axes, int dim, PetscInt dof)
    {
        for (const auto& c : das)
            if (c.stag == stag && c.axes == axes && c.dof == dof) return c.da;
        DECLIB_PETSC(PetscObjectReference(reinterpret_cast<PetscObject>(stag)));
        das.push_back({stag, axes, dof, io::detail::create_stratum_dmda(stag, axes, dim, dof)});
        return das.back().da;
    }

    void remember(const DiscreteManifold& M, const std::string& name)
    {
        for (auto& k : known)
            if (k.ptr == &M && !k.alive.expired()) {
                k.name = name;
                return;
            }
        known.push_back({&M, M.shared_from_this(), name});
    }

    // The saved mesh of a manifold: one saved or loaded through this file, or an equal one.
    std::string mesh_name(const DiscreteManifold& M)
    {
        for (const auto& k : known)
            if (k.ptr == &M && !k.alive.expired()) return k.name;
        const MeshInfo info = info_of(M);
        for (const auto& name : h::child_groups(viewer, "/meshes"))
            if (same_mesh(info, read_mesh(viewer, mesh_group(name)))) {
                remember(M, name);
                return name;
            }
        throw Error("CheckpointFile: the form's mesh is not in " + path + "; save it first with save(M, name)");
    }

    int steps(const std::string& g) const
    {
        if (!h::read_int_attr(viewer, g, "time_dependent")) return 0;
        if (!h::has_dataset(viewer, g + "/time")) return 0;
        return static_cast<int>(h::dataset_dims(viewer, g + "/time").at(0));
    }

    void write_boundary(const Form& b, const std::string& g, const std::string& values, const std::string& cells,
                        bool first)
    {
        const BoundaryOrder o = boundary_order(b.space());
        if (o.size() == 0) return;
        if (first) {
            const auto rows = boundary_cells(o);
            h::write_int_dataset(viewer, g + "/" + cells, o.size(), 4, rows);
        }
        NaturalBoundary nb(o, b.global_vec());
        DECLIB_PETSC(VecScatterBegin(nb.scatter, b.global_vec(), nb.nat, INSERT_VALUES, SCATTER_FORWARD));
        DECLIB_PETSC(VecScatterEnd(nb.scatter, b.global_vec(), nb.nat, INSERT_VALUES, SCATTER_FORWARD));
        DECLIB_PETSC(PetscObjectSetName(reinterpret_cast<PetscObject>(nb.nat), values.c_str()));
        GroupScope gs(viewer, g);
        DECLIB_PETSC(VecView(nb.nat, viewer));
    }

    void read_boundary(Form& b, const std::string& g, const std::string& values)
    {
        const BoundaryOrder o = boundary_order(b.space());
        if (o.size() == 0) return;
        NaturalBoundary nb(o, b.global_vec());
        DECLIB_PETSC(PetscObjectSetName(reinterpret_cast<PetscObject>(nb.nat), values.c_str()));
        {
            GroupScope gs(viewer, g);
            DECLIB_PETSC(VecLoad(nb.nat, viewer));
        }
        Vec bv = b.global_vec();
        DECLIB_PETSC(VecScatterBegin(nb.scatter, nb.nat, bv, INSERT_VALUES, SCATTER_REVERSE));
        DECLIB_PETSC(VecScatterEnd(nb.scatter, nb.nat, bv, INSERT_VALUES, SCATTER_REVERSE));
    }

    // The images of the reference midpoints of every primal cell (the nodes
    // of a degree-2 Lagrange interpolant of the map), one dataset per stratum
    // in <g>/coordinates, in the layout of form datasets; on a periodic axis
    // the last plane is the image of plane N, not a copy of plane 0.
    template <int Dim>
    bool write_coordinates(const DiscreteManifold& M, const std::string& g)
    {
        const auto* ag = dynamic_cast<const stag::GridMappedGeometry<Dim>*>(&M.geometry());
        const auto* topo = dynamic_cast<const stag::Topology<Dim>*>(&M.topology());
        if (!ag || !topo) return false;
        for (unsigned axes = 0; axes < (1u << Dim); ++axes) {
            DM da = io::detail::create_stratum_dmda(topo->base_dm(), axes, Dim, Dim);
            Vec dv;
            DECLIB_PETSC(DMCreateGlobalVector(da, &dv));
            PetscInt c0[3] = {0, 0, 0}, cn[3] = {1, 1, 1};
            DECLIB_PETSC(DMDAGetCorners(da, &c0[0], &c0[1], &c0[2], &cn[0], &cn[1], &cn[2]));
            std::vector<Real> xi;
            for (PetscInt k = c0[2]; k < c0[2] + cn[2]; ++k)
                for (PetscInt j = c0[1]; j < c0[1] + cn[1]; ++j)
                    for (PetscInt i = c0[0]; i < c0[0] + cn[0]; ++i) {
                        const PetscInt idx[3] = {i, j, k};
                        for (int a = 0; a < Dim; ++a) {
                            const stag::AxisGrid& r = ag->reference_axis(a);
                            const int e = static_cast<int>(idx[a]);
                            xi.push_back((axes >> a) & 1u ? Real(0.5) * (r.vertex(e) + r.vertex(e + 1)) : r.vertex(e));
                        }
                    }
            std::vector<Real> x(xi.size());
            ag->map(xi, x);
            PetscScalar* p;
            DECLIB_PETSC(VecGetArray(dv, &p));
            std::copy(x.begin(), x.end(), p);
            DECLIB_PETSC(VecRestoreArray(dv, &p));
            DECLIB_PETSC(PetscObjectSetName(reinterpret_cast<PetscObject>(dv), stratum_name(axes, Dim).c_str()));
            {
                GroupScope gs(viewer, g + "/coordinates");
                DECLIB_PETSC(VecView(dv, viewer));
            }
            DECLIB_PETSC(VecDestroy(&dv));
            DECLIB_PETSC(DMDestroy(&da));
        }
        return true;
    }

    // All entries of a DMDA global vector on every rank, in natural order.
    std::vector<Real> gather_natural(DM da, Vec global)
    {
        Vec nat, all;
        DECLIB_PETSC(DMDACreateNaturalVector(da, &nat));
        DECLIB_PETSC(DMDAGlobalToNaturalBegin(da, global, INSERT_VALUES, nat));
        DECLIB_PETSC(DMDAGlobalToNaturalEnd(da, global, INSERT_VALUES, nat));
        VecScatter sc;
        DECLIB_PETSC(VecScatterCreateToAll(nat, &sc, &all));
        DECLIB_PETSC(VecScatterBegin(sc, nat, all, INSERT_VALUES, SCATTER_FORWARD));
        DECLIB_PETSC(VecScatterEnd(sc, nat, all, INSERT_VALUES, SCATTER_FORWARD));
        PetscInt n;
        DECLIB_PETSC(VecGetSize(all, &n));
        const PetscScalar* p;
        DECLIB_PETSC(VecGetArrayRead(all, &p));
        std::vector<Real> out(p, p + n);
        DECLIB_PETSC(VecRestoreArrayRead(all, &p));
        DECLIB_PETSC(VecScatterDestroy(&sc));
        DECLIB_PETSC(VecDestroy(&all));
        DECLIB_PETSC(VecDestroy(&nat));
        return out;
    }

    // A DMDA over a node grid of counts[a] points per axis with n dofs.
    DM node_dmda(const std::vector<PetscInt>& counts, int n)
    {
        DM da = nullptr;
        const int dim = static_cast<int>(counts.size());
        if (dim == 1) {
            DECLIB_PETSC(DMDACreate1d(comm, DM_BOUNDARY_NONE, counts[0], n, 0, nullptr, &da));
        } else if (dim == 2) {
            DECLIB_PETSC(DMDACreate2d(comm, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DMDA_STENCIL_BOX, counts[0], counts[1],
                                      PETSC_DECIDE, PETSC_DECIDE, n, 0, nullptr, nullptr, &da));
        } else {
            DECLIB_PETSC(DMDACreate3d(comm, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DMDA_STENCIL_BOX,
                                      counts[0], counts[1], counts[2], PETSC_DECIDE, PETSC_DECIDE, PETSC_DECIDE, n, 0,
                                      nullptr, nullptr, nullptr, &da));
        }
        DECLIB_PETSC(DMSetUp(da));
        return da;
    }

    // The node grid of a polynomial geometry, dataset <g>/nodes of shape (nz,
    // ny, nx, n); for an analytic geometry with a checkpoint degree above 2,
    // the nodes of its interpolant of that degree (images of the reference
    // nodes, each rank mapping the nodes it owns in the node DMDA).
    template <int Dim>
    bool write_nodes(const DiscreteManifold& M, const std::string& g)
    {
        const auto* pg = dynamic_cast<const stag::PolynomialGeometry<Dim>*>(&M.geometry());
        const auto* ag = dynamic_cast<const stag::AnalyticGeometry<Dim>*>(&M.geometry());
        if (ag) return write_analytic_nodes<Dim>(*ag, g);
        if (!pg) return false;
        std::vector<PetscInt> counts(pg->node_counts().begin(), pg->node_counts().end());
        DM da = node_dmda(counts, Dim);
        Vec dv;
        DECLIB_PETSC(DMCreateGlobalVector(da, &dv));
        PetscInt c0[3] = {0, 0, 0}, cn[3] = {1, 1, 1};
        DECLIB_PETSC(DMDAGetCorners(da, &c0[0], &c0[1], &c0[2], &cn[0], &cn[1], &cn[2]));
        const PetscInt nx = counts[0], ny = Dim > 1 ? counts[1] : 1;
        PetscScalar* p;
        DECLIB_PETSC(VecGetArray(dv, &p));
        std::size_t q = 0;
        for (PetscInt k = c0[2]; k < c0[2] + cn[2]; ++k)
            for (PetscInt j = c0[1]; j < c0[1] + cn[1]; ++j)
                for (PetscInt i = c0[0]; i < c0[0] + cn[0]; ++i) {
                    const std::size_t id = (static_cast<std::size_t>(k) * ny + j) * nx + i;
                    for (int c = 0; c < Dim; ++c) p[q++] = pg->nodes()[id * Dim + c];
                }
        DECLIB_PETSC(VecRestoreArray(dv, &p));
        DECLIB_PETSC(PetscObjectSetName(reinterpret_cast<PetscObject>(dv), "nodes"));
        {
            GroupScope gs(viewer, g);
            DECLIB_PETSC(VecView(dv, viewer));
        }
        DECLIB_PETSC(VecDestroy(&dv));
        DECLIB_PETSC(DMDestroy(&da));
        return true;
    }

    template <int Dim>
    bool write_analytic_nodes(const stag::AnalyticGeometry<Dim>& ag, const std::string& g)
    {
        const int deg = ag.checkpoint_degree();
        if (deg <= 2) return true;
        std::array<std::vector<Real>, 3> r{std::vector<Real>{0}, std::vector<Real>{0}, std::vector<Real>{0}};
        std::vector<PetscInt> counts;
        for (int a = 0; a < Dim; ++a) {
            r[a] = stag::PolynomialGeometry<Dim>::reference_nodes(ag.reference_axis(a), deg);
            counts.push_back(static_cast<PetscInt>(r[a].size()));
        }
        DM da = node_dmda(counts, Dim);
        Vec dv;
        DECLIB_PETSC(DMCreateGlobalVector(da, &dv));
        PetscInt c0[3] = {0, 0, 0}, cn[3] = {1, 1, 1};
        DECLIB_PETSC(DMDAGetCorners(da, &c0[0], &c0[1], &c0[2], &cn[0], &cn[1], &cn[2]));
        std::vector<Real> xi;
        xi.reserve(static_cast<std::size_t>(cn[0] * cn[1] * cn[2]) * Dim);
        for (PetscInt k = c0[2]; k < c0[2] + cn[2]; ++k)
            for (PetscInt j = c0[1]; j < c0[1] + cn[1]; ++j)
                for (PetscInt i = c0[0]; i < c0[0] + cn[0]; ++i) {
                    const PetscInt e[3] = {i, j, k};
                    for (int a = 0; a < Dim; ++a) xi.push_back(r[a][static_cast<std::size_t>(e[a])]);
                }
        std::vector<Real> x(xi.size());
        if (!xi.empty()) ag.map(xi, x);
        PetscScalar* p;
        DECLIB_PETSC(VecGetArray(dv, &p));
        for (std::size_t q = 0; q < x.size(); ++q) p[q] = x[q];
        DECLIB_PETSC(VecRestoreArray(dv, &p));
        DECLIB_PETSC(PetscObjectSetName(reinterpret_cast<PetscObject>(dv), "nodes"));
        {
            GroupScope gs(viewer, g);
            DECLIB_PETSC(VecView(dv, viewer));
        }
        DECLIB_PETSC(VecDestroy(&dv));
        DECLIB_PETSC(DMDestroy(&da));
        return true;
    }

    // The node grid of a saved mapped mesh, on every rank: <g>/nodes for a
    // polynomial mesh or an analytic mesh saved above degree 2, otherwise
    // the degree-2 nodes assembled from the coordinate strata of an
    // analytic mesh.
    std::vector<Real> read_nodes(const MeshInfo& m, const std::string& g)
    {
        std::vector<PetscInt> counts;
        const int p = m.node_degree();
        for (int a = 0; a < m.dim; ++a) counts.push_back(static_cast<PetscInt>(p * m.cells[a] + 1));
        if (m.has_nodes()) {
            if (!h::has_dataset(viewer, g + "/nodes")) throw Error("checkpoint file: missing dataset " + g + "/nodes");
            DM da = node_dmda(counts, m.dim);
            Vec dv;
            DECLIB_PETSC(DMCreateGlobalVector(da, &dv));
            DECLIB_PETSC(PetscObjectSetName(reinterpret_cast<PetscObject>(dv), "nodes"));
            {
                GroupScope gs(viewer, g);
                DECLIB_PETSC(VecLoad(dv, viewer));
            }
            auto out = gather_natural(da, dv);
            DECLIB_PETSC(VecDestroy(&dv));
            DECLIB_PETSC(DMDestroy(&da));
            return out;
        }
        // Analytic: stratum (axes) entry e along axis a is node 2 e + (1 if the stratum spans a).
        std::size_t total = 1;
        for (PetscInt c : counts) total *= static_cast<std::size_t>(c);
        std::vector<Real> nodes(total * m.dim, 0);
        for (unsigned axes = 0; axes < (1u << m.dim); ++axes) {
            const std::string ds = g + "/coordinates/" + stratum_name(axes, m.dim);
            if (!h::has_dataset(viewer, ds)) throw Error("checkpoint file: missing dataset " + ds);
            std::vector<PetscInt> sc;
            for (int a = 0; a < m.dim; ++a) sc.push_back(static_cast<PetscInt>(m.cells[a] + ((axes >> a) & 1u ? 0 : 1)));
            DM da = node_dmda(sc, m.dim);
            Vec dv;
            DECLIB_PETSC(DMCreateGlobalVector(da, &dv));
            DECLIB_PETSC(PetscObjectSetName(reinterpret_cast<PetscObject>(dv), stratum_name(axes, m.dim).c_str()));
            {
                GroupScope gs(viewer, g + "/coordinates");
                DECLIB_PETSC(VecLoad(dv, viewer));
            }
            const auto vals = gather_natural(da, dv);
            DECLIB_PETSC(VecDestroy(&dv));
            DECLIB_PETSC(DMDestroy(&da));
            const PetscInt sx = sc[0], sy = m.dim > 1 ? sc[1] : 1, sz = m.dim > 2 ? sc[2] : 1;
            for (PetscInt k = 0; k < sz; ++k)
                for (PetscInt j = 0; j < sy; ++j)
                    for (PetscInt i = 0; i < sx; ++i) {
                        const PetscInt e[3] = {i, j, k};
                        std::size_t id = 0;
                        for (int a = m.dim - 1; a >= 0; --a)
                            id = id * static_cast<std::size_t>(counts[static_cast<std::size_t>(a)]) +
                                 static_cast<std::size_t>(2 * e[a] + ((axes >> a) & 1u ? 1 : 0));
                        const std::size_t src = (static_cast<std::size_t>(k) * sy + j) * sx + i;
                        for (int c = 0; c < m.dim; ++c) nodes[id * m.dim + c] = vals[src * m.dim + c];
                    }
        }
        return nodes;
    }

    // True if M was saved or loaded through this file as mesh `name`.
    bool known_as(const DiscreteManifold& M, const std::string& name) const
    {
        for (const auto& k : known)
            if (k.ptr == &M && !k.alive.expired() && k.name == name) return true;
        return false;
    }

    void write_domain(const Form& f, const std::string& g)
    {
        const int n = f.space().manifold().dimension();
        const PetscInt r = f.type().bundle.rank();
        DM stag = f.space().dm();
        Vec loc = f.local_vec();
        for (unsigned axes : value_strata(f.space())) {
            DM da = dmda(stag, axes, n, r);
            Vec dv;
            DECLIB_PETSC(DMGetGlobalVector(da, &dv));
            io::detail::stag_to_dmda(stag, loc, axes, n, da, dv);
            DECLIB_PETSC(PetscObjectSetName(reinterpret_cast<PetscObject>(dv), stratum_name(axes, n).c_str()));
            {
                GroupScope gs(viewer, g);
                DECLIB_PETSC(VecView(dv, viewer));
            }
            DECLIB_PETSC(DMRestoreGlobalVector(da, &dv));
        }
    }

    void read_domain(Form& out, const std::string& g)
    {
        const int n = out.space().manifold().dimension();
        const PetscInt r = out.type().bundle.rank();
        DM stag = out.space().dm();
        Vec loc;
        DECLIB_PETSC(DMGetLocalVector(stag, &loc));
        DECLIB_PETSC(VecSet(loc, 0));
        for (unsigned axes : value_strata(out.space())) {
            const std::string ds = stratum_name(axes, n);
            if (!h::has_dataset(viewer, g + "/" + ds)) throw Error("checkpoint file: missing dataset " + g + "/" + ds);
            DM da = dmda(stag, axes, n, r);
            Vec dv;
            DECLIB_PETSC(DMGetGlobalVector(da, &dv));
            DECLIB_PETSC(PetscObjectSetName(reinterpret_cast<PetscObject>(dv), ds.c_str()));
            {
                GroupScope gs(viewer, g);
                DECLIB_PETSC(VecLoad(dv, viewer));
            }
            io::detail::dmda_to_stag(da, dv, stag, axes, n, loc);
            DECLIB_PETSC(DMRestoreGlobalVector(da, &dv));
        }
        DECLIB_PETSC(DMLocalToGlobal(stag, loc, INSERT_VALUES, out.global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(stag, &loc));
    }

    void write_time(const std::string& g, Real time)
    {
        PetscMPIInt rank;
        MPI_Comm_rank(comm, &rank);
        Vec t;
        DECLIB_PETSC(VecCreateMPI(comm, rank == 0 ? 1 : 0, 1, &t));
        if (rank == 0) DECLIB_PETSC(VecSetValue(t, 0, time, INSERT_VALUES));
        DECLIB_PETSC(VecAssemblyBegin(t));
        DECLIB_PETSC(VecAssemblyEnd(t));
        DECLIB_PETSC(PetscObjectSetName(reinterpret_cast<PetscObject>(t), "time"));
        {
            GroupScope gs(viewer, g);
            DECLIB_PETSC(VecView(t, viewer));
        }
        VecDestroy(&t);
    }

    void save_form(const Form& f, const std::string& name, std::optional<Real> time)
    {
        require_writable();
        check_name(name);
        const FormSpace& space = f.space();
        if (space.manifold().topology().backend() != Backend::Stag)
            throw TypeError("CheckpointFile: only forms on structured grids can be saved");
        const std::string g = form_group(name);
        const std::string mesh = mesh_name(space.manifold());
        const bool boundary = space.is_boundary();
        const FormType& t = f.type();
        if (t.bundle.kind() == BundleKind::Custom) throw TypeError("CheckpointFile: forms valued in a custom bundle cannot be saved");
        const bool exists = h::has_group(viewer, g);
        bool natural = false;
        if (exists) {
            if (!time) throw Error("CheckpointFile: a form named '" + name + "' is already in " + path);
            if (!h::read_int_attr(viewer, g, "time_dependent"))
                throw Error("CheckpointFile: '" + name + "' was saved without a time and cannot become a time series");
            if (h::read_string_attr(viewer, g, "mesh") != mesh || !same_type(g, t, boundary, space.manifold().dimension()))
                throw TypeError("CheckpointFile: '" + name + "' holds forms of another type or mesh");
            natural = h::read_int_attr(viewer, g, "natural_boundary_data") != 0;
        } else {
            natural = !boundary && space.cells().complex == Complex::Dual && f.has_boundary_values();
            h::write_attr(viewer, g, "mesh", mesh);
            h::write_attr(viewer, g, "degree", static_cast<long long>(t.degree));
            h::write_attr(viewer, g, "orientation", to_str(t.orientation));
            h::write_attr(viewer, g, "complex", to_str(space.cells().complex));
            h::write_attr(viewer, g, "bundle_kind", to_str(t.bundle.kind()));
            h::write_attr(viewer, g, "bundle_rank", static_cast<long long>(t.bundle.rank()));
            h::write_attr(viewer, g, "fiber_orientation", to_str(t.bundle.fiber_orientation()));
            h::write_attr(viewer, g, "boundary_space", static_cast<long long>(boundary));
            h::write_attr(viewer, g, "time_dependent", static_cast<long long>(time.has_value()));
            h::write_attr(viewer, g, "natural_boundary_data", static_cast<long long>(natural));
        }
        const std::optional<int> step = time ? std::optional<int>(steps(g)) : std::nullopt;
        TimestepScope ts(viewer, step);
        if (boundary) {
            write_boundary(f, g, "values", "cells", !exists);
        } else {
            write_domain(f, g);
            if (natural) write_boundary(f.boundary_values(), g, "natural_boundary_data", "natural_boundary_cells", !exists);
        }
        if (time) write_time(g, *time);
    }

    bool same_type(const std::string& g, const FormType& t, bool boundary, int n) const
    {
        if (h::read_int_attr(viewer, g, "boundary_space") != static_cast<long long>(boundary)) return false;
        if (h::read_int_attr(viewer, g, "degree") != t.degree) return false;
        if (orientation_of(h::read_string_attr(viewer, g, "orientation")) != t.orientation) return false;
        if (h::read_string_attr(viewer, g, "bundle_kind") != to_str(t.bundle.kind())) return false;
        if (h::read_int_attr(viewer, g, "bundle_rank") != t.bundle.rank()) return false;
        if (orientation_of(h::read_string_attr(viewer, g, "fiber_orientation")) != t.bundle.fiber_orientation())
            return false;
        (void)n;
        return true;
    }

    void load_form(Form& out, const std::string& name, std::optional<int> step)
    {
        require_open();
        const std::string g = form_group(name);
        if (!h::has_group(viewer, g)) throw Error("CheckpointFile: no form named '" + name + "' in " + path);
        const FormSpace& space = out.space();
        const int n = space.manifold().dimension();
        if (!same_type(g, out.type(), space.is_boundary(), n))
            throw TypeError("CheckpointFile: '" + name + "' is not a " + std::string(space.is_boundary() ? "boundary " : "") +
                            to_string(out.type()));
        const std::string mesh = h::read_string_attr(viewer, g, "mesh");
        const MeshInfo saved = read_mesh(viewer, mesh_group(mesh));
        if (!known_as(space.manifold(), mesh) && !same_mesh(saved, info_of(space.manifold())))
            throw TypeError("CheckpointFile: '" + name + "' was saved on a different mesh");
        std::optional<int> s;
        if (h::read_int_attr(viewer, g, "time_dependent")) {
            const int ns = steps(g);
            int k = step.value_or(-1);
            if (k < 0) k += ns;
            if (k < 0 || k >= ns)
                throw Error("CheckpointFile: step " + std::to_string(step.value_or(-1)) + " out of range for '" + name +
                            "' with " + std::to_string(ns) + " steps");
            s = k;
        } else if (step) {
            throw Error("CheckpointFile: '" + name + "' was saved without a time and has no steps");
        }
        TimestepScope ts(viewer, s);
        if (space.is_boundary()) {
            DECLIB_PETSC(VecSet(out.global_vec(), 0));
            read_boundary(out, g, "values");
            return;
        }
        read_domain(out, g);
        if (h::read_int_attr(viewer, g, "natural_boundary_data")) {
            Form b(space.boundary_space());
            read_boundary(b, g, "natural_boundary_data");
            out.set_boundary_values(b);
        } else if (out.has_boundary_values()) {
            out.clear_boundary_values();
        }
    }
};

// ============================================================ CheckpointFile

bool CheckpointFile::available() noexcept { return true; }

CheckpointFile::CheckpointFile(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

CheckpointFile::~CheckpointFile() = default;

std::shared_ptr<CheckpointFile> CheckpointFile::open(MPI_Comm comm, const std::string& path, FileMode mode)
{
    auto impl = std::make_unique<Impl>();
    impl->comm = comm;
    impl->path = path;
    impl->mode = mode;
    const PetscFileMode pm = mode == FileMode::Read ? FILE_MODE_READ : mode == FileMode::Write ? FILE_MODE_WRITE : FILE_MODE_APPEND;
    DECLIB_PETSC(PetscViewerHDF5Open(comm, path.c_str(), pm, &impl->viewer));
    PetscViewer v = impl->viewer;
    if (mode == FileMode::Read) {
        if (h::has_attr(v, "/", "declib_format_version") && h::read_int_attr(v, "/", "declib_format_version") > format_version)
            throw Error("CheckpointFile: " + path + " was written by a newer DecLib++ (format version " +
                        std::to_string(h::read_int_attr(v, "/", "declib_format_version")) + ")");
    } else if (!h::has_attr(v, "/", "declib_format_version")) {
        h::write_attr(v, "/", "declib_format_version", format_version);
        h::write_attr(v, "/", "declib_version", std::string(declib::version));
    }
    return std::shared_ptr<CheckpointFile>(new CheckpointFile(std::move(impl)));
}

void CheckpointFile::close()
{
    if (impl_->viewer) DECLIB_PETSC(PetscViewerFlush(impl_->viewer));
    impl_->release();
}

bool CheckpointFile::is_open() const noexcept { return impl_->viewer != nullptr; }
const std::string& CheckpointFile::path() const noexcept { return impl_->path; }
FileMode CheckpointFile::mode() const noexcept { return impl_->mode; }
MPI_Comm CheckpointFile::comm() const noexcept { return impl_->comm; }
PetscViewer CheckpointFile::viewer() const noexcept { return impl_->viewer; }

void CheckpointFile::save(const DiscreteManifold& M, const std::string& name)
{
    impl_->require_writable();
    check_name(name);
    const MeshInfo info = info_of(M);
    const std::string g = mesh_group(name);
    if (h::has_group(impl_->viewer, g)) {
        if (!same_mesh(info, read_mesh(impl_->viewer, g)))
            throw Error("CheckpointFile: a different mesh is already saved as '" + name + "' in " + impl_->path);
    } else {
        write_mesh(impl_->viewer, g, info);
        if (info.mapped())
            (void)(impl_->write_coordinates<1>(M, g) || impl_->write_coordinates<2>(M, g) ||
                   impl_->write_coordinates<3>(M, g));
        if (info.has_nodes())
            (void)(impl_->write_nodes<1>(M, g) || impl_->write_nodes<2>(M, g) || impl_->write_nodes<3>(M, g));
    }
    impl_->remember(M, name);
}

std::shared_ptr<const DiscreteManifold> CheckpointFile::load_manifold(const std::string& name, std::vector<PetscInt> ranks)
{
    return load_manifold(name, MapFunction{}, MapFunction{}, std::move(ranks));
}

std::shared_ptr<const DiscreteManifold> CheckpointFile::load_manifold(const std::string& name, const MapFunction& map,
                                                                      const MapFunction& jacobian,
                                                                      std::vector<PetscInt> ranks)
{
    impl_->require_open();
    const MeshInfo m = read_mesh(impl_->viewer, mesh_group(name));
    if (m.geometry != "analytic" && map)
        throw TypeError("CheckpointFile::load_manifold: mesh '" + name + "' has a " + m.geometry +
                        " geometry and takes no map");
    if (!map && jacobian) throw TypeError("CheckpointFile::load_manifold: a Jacobian needs its map");
    const std::vector<Real> nodes = m.mapped() && !map ? impl_->read_nodes(m, mesh_group(name)) : std::vector<Real>{};
    if (!ranks.empty() && ranks.size() != static_cast<std::size_t>(m.dim))
        throw Error("CheckpointFile::load_manifold: need one rank count per axis");
    int size;
    MPI_Comm_size(impl_->comm, &size);
    long long saved = 1;
    bool have_layout = m.ranks.size() == static_cast<std::size_t>(m.dim);
    for (int a = 0; a < m.dim && have_layout; ++a) {
        saved *= m.ranks[static_cast<std::size_t>(a)];
        have_layout = m.ownership[a].size() == static_cast<std::size_t>(m.ranks[static_cast<std::size_t>(a)]);
    }
    const bool reuse = ranks.empty() && have_layout && saved == size;
    std::shared_ptr<const DiscreteManifold> M;
    switch (m.dim) {
    case 1: M = build_manifold<1>(impl_->comm, m, reuse, ranks, map, jacobian, nodes); break;
    case 2: M = build_manifold<2>(impl_->comm, m, reuse, ranks, map, jacobian, nodes); break;
    default: M = build_manifold<3>(impl_->comm, m, reuse, ranks, map, jacobian, nodes); break;
    }
    impl_->remember(*M, name);
    return M;
}

void CheckpointFile::save(const Form& f, const std::string& name)
{
    impl_->save_form(f, name, impl_->step_time);
}

void CheckpointFile::save(const Form& f, const std::string& name, Real time) { impl_->save_form(f, name, time); }

void CheckpointFile::begin_step(Real time)
{
    impl_->require_writable();
    if (impl_->step_time) throw Error("CheckpointFile::begin_step: a step is already open");
    impl_->step_time = time;
}

void CheckpointFile::end_step()
{
    if (!impl_->step_time) throw Error("CheckpointFile::end_step: no step is open");
    impl_->step_time.reset();
}

Form CheckpointFile::load(const SpacePtr& space, const std::string& name, std::optional<int> step)
{
    if (!space) throw Error("CheckpointFile::load: null space");
    Form out(space);
    impl_->load_form(out, name, step);
    return out;
}

void CheckpointFile::load(Form& out, const std::string& name, std::optional<int> step) { impl_->load_form(out, name, step); }

Form CheckpointFile::load_at_time(const SpacePtr& space, const std::string& name, Real time)
{
    const auto t = times(name);
    if (t.empty()) throw Error("CheckpointFile::load_at_time: '" + name + "' is not a time series");
    std::size_t best = 0;
    for (std::size_t i = 1; i < t.size(); ++i)
        if (std::abs(t[i] - time) < std::abs(t[best] - time)) best = i;
    if (std::abs(t[best] - time) > 1e-8 * std::max<Real>(1, std::abs(time)))
        throw Error("CheckpointFile::load_at_time: '" + name + "' has no step at time " + std::to_string(time));
    return load(space, name, static_cast<int>(best));
}

void CheckpointFile::truncate(const std::string& name, int steps)
{
    impl_->require_writable();
    const std::string g = form_group(name);
    if (!h::has_group(impl_->viewer, g)) throw Error("CheckpointFile: no form named '" + name + "'");
    const int ns = impl_->steps(g);
    if (!h::read_int_attr(impl_->viewer, g, "time_dependent"))
        throw Error("CheckpointFile::truncate: '" + name + "' is not a time series");
    if (steps < 1 || steps > ns)
        throw Error("CheckpointFile::truncate: keep between 1 and " + std::to_string(ns) + " steps");
    if (steps == ns) return;
    for (const auto& ds : h::child_datasets(impl_->viewer, g))
        if (ds != "cells" && ds != "natural_boundary_cells") h::set_first_extent(impl_->viewer, g + "/" + ds, steps);
}

std::vector<std::string> CheckpointFile::manifolds() const
{
    impl_->require_open();
    return h::child_groups(impl_->viewer, "/meshes");
}

int CheckpointFile::mesh_dimension(const std::string& name) const
{
    impl_->require_open();
    return read_mesh(impl_->viewer, mesh_group(name)).dim;
}

std::string CheckpointFile::mesh_geometry(const std::string& name) const
{
    impl_->require_open();
    return read_mesh(impl_->viewer, mesh_group(name)).geometry;
}

std::vector<std::string> CheckpointFile::forms() const
{
    impl_->require_open();
    return h::child_groups(impl_->viewer, "/forms");
}

FormType CheckpointFile::form_type(const std::string& name) const
{
    impl_->require_open();
    const std::string g = form_group(name);
    if (!h::has_group(impl_->viewer, g)) throw Error("CheckpointFile: no form named '" + name + "'");
    PetscViewer v = impl_->viewer;
    const MeshInfo m = read_mesh(v, mesh_group(h::read_string_attr(v, g, "mesh")));
    FormType t;
    t.degree = static_cast<int>(h::read_int_attr(v, g, "degree"));
    t.orientation = orientation_of(h::read_string_attr(v, g, "orientation"));
    t.bundle = bundle_of(h::read_string_attr(v, g, "bundle_kind"), static_cast<int>(h::read_int_attr(v, g, "bundle_rank")),
                         orientation_of(h::read_string_attr(v, g, "fiber_orientation")), m.dim);
    return t;
}

bool CheckpointFile::is_boundary_form(const std::string& name) const
{
    impl_->require_open();
    const std::string g = form_group(name);
    if (!h::has_group(impl_->viewer, g)) throw Error("CheckpointFile: no form named '" + name + "'");
    return h::read_int_attr(impl_->viewer, g, "boundary_space") != 0;
}

std::string CheckpointFile::mesh_of(const std::string& name) const
{
    impl_->require_open();
    const std::string g = form_group(name);
    if (!h::has_group(impl_->viewer, g)) throw Error("CheckpointFile: no form named '" + name + "'");
    return h::read_string_attr(impl_->viewer, g, "mesh");
}

int CheckpointFile::steps(const std::string& name) const
{
    impl_->require_open();
    const std::string g = form_group(name);
    if (!h::has_group(impl_->viewer, g)) throw Error("CheckpointFile: no form named '" + name + "'");
    return impl_->steps(g);
}

std::vector<Real> CheckpointFile::times(const std::string& name) const
{
    if (steps(name) == 0) return {};
    return h::read_real_dataset(impl_->viewer, form_group(name) + "/time");
}

// ------------------------------------------------------------ XDMF

void CheckpointFile::write_xdmf(const std::string& xdmf_path) const
{
    impl_->require_open();
    PetscViewer v = impl_->viewer;
    DECLIB_PETSC(PetscViewerFlush(v));
    namespace fs = std::filesystem;
    std::string h5 = fs::absolute(impl_->path).lexically_normal().string();
    {
        const fs::path dir = fs::absolute(xdmf_path).parent_path();
        const fs::path rel = fs::absolute(impl_->path).lexically_normal().lexically_relative(dir.lexically_normal());
        if (!rel.empty()) h5 = rel.string();
    }

    struct Attr {
        std::string name;
        bool node = true;
        int r = 1;
        std::string dataset;
        std::vector<Real> times; // empty for a form saved once
    };
    std::ostringstream x;
    x << "<?xml version=\"1.0\" ?>\n<!DOCTYPE Xdmf SYSTEM \"Xdmf.dtd\" []>\n<Xdmf Version=\"3.0\">\n  <Domain>\n";
    for (const auto& mesh : manifolds()) {
        const MeshInfo m = read_mesh(v, mesh_group(mesh));
        if (m.dim < 2) continue;
        std::vector<Attr> attrs;
        for (const auto& name : forms()) {
            const std::string g = form_group(name);
            if (h::read_string_attr(v, g, "mesh") != mesh || h::read_int_attr(v, g, "boundary_space")) continue;
            const int k = static_cast<int>(h::read_int_attr(v, g, "degree"));
            const bool primal = h::read_string_attr(v, g, "complex") == "primal";
            const int sd = primal ? k : m.dim - k;
            if (sd != 0 && sd != m.dim) continue;
            Attr a;
            a.name = name;
            a.node = sd == 0;
            a.r = static_cast<int>(h::read_int_attr(v, g, "bundle_rank"));
            a.dataset = g + "/" + (a.node ? "vertex" : "element");
            a.times = times(name);
            attrs.push_back(std::move(a));
        }
        // Points per axis, z first.
        std::vector<long long> pts;
        for (int a = m.dim - 1; a >= 0; --a) pts.push_back(m.cells[a] + 1);
        const auto join = [](const std::vector<long long>& d) {
            std::string s;
            for (std::size_t i = 0; i < d.size(); ++i) s += (i ? " " : "") + std::to_string(d[i]);
            return s;
        };
        const auto grid = [&](std::ostringstream& o, const std::string& indent, std::optional<Real> t,
                              const std::string& gname) {
            o << indent << "<Grid Name=\"" << gname << "\" GridType=\"Uniform\">\n";
            if (t) o << indent << "  <Time Value=\"" << std::setprecision(17) << *t << "\"/>\n";
            if (m.separable) {
                // A separable map: a rectilinear mesh through its vertex planes (x first).
                o << indent << "  <Topology TopologyType=\"" << m.dim << "DRectMesh\" Dimensions=\"" << join(pts) << "\"/>\n";
                o << indent << "  <Geometry GeometryType=\"" << (m.dim == 3 ? "VXVYVZ" : "VXVY") << "\">\n";
                for (int a = 0; a < m.dim; ++a) {
                    o << indent << "    <DataItem Dimensions=\"" << m.planes[a].size()
                      << "\" NumberType=\"Float\" Precision=\"8\" Format=\"XML\">";
                    for (std::size_t i = 0; i < m.planes[a].size(); ++i)
                        o << std::setprecision(17) << m.planes[a][i] << (i + 1 < m.planes[a].size() ? " " : "");
                    o << "</DataItem>\n";
                }
                o << indent << "  </Geometry>\n";
            }
            else if (m.mapped()) {
                // Curvilinear: the saved vertex images (x first in each point).
                std::vector<long long> cd = pts;
                cd.push_back(m.dim);
                o << indent << "  <Topology TopologyType=\"" << m.dim << "DSMesh\" Dimensions=\"" << join(pts) << "\"/>\n";
                o << indent << "  <Geometry GeometryType=\"" << (m.dim == 3 ? "XYZ" : "XY") << "\">\n";
                o << indent << "    <DataItem Dimensions=\"" << join(cd)
                  << "\" NumberType=\"Float\" Precision=\"8\" Format=\"HDF\">" << h5 << ":" << mesh_group(mesh)
                  << "/coordinates/vertex</DataItem>\n";
                o << indent << "  </Geometry>\n";
            }
            else if (m.irregular()) {
                // Irregular boundary cells: list the vertex planes of every axis (x first).
                o << indent << "  <Topology TopologyType=\"" << m.dim << "DRectMesh\" Dimensions=\"" << join(pts) << "\"/>\n";
                o << indent << "  <Geometry GeometryType=\"" << (m.dim == 3 ? "VXVYVZ" : "VXVY") << "\">\n";
                for (int a = 0; a < m.dim; ++a) {
                    const stag::AxisGrid ag = m.axis(a);
                    o << indent << "    <DataItem Dimensions=\"" << ag.N + 1
                      << "\" NumberType=\"Float\" Precision=\"8\" Format=\"XML\">";
                    for (int i = 0; i <= ag.N; ++i) o << std::setprecision(17) << ag.vertex(i) << (i < ag.N ? " " : "");
                    o << "</DataItem>\n";
                }
                o << indent << "  </Geometry>\n";
            }
            else {
                o << indent << "  <Topology TopologyType=\"" << m.dim << "DCoRectMesh\" Dimensions=\"" << join(pts) << "\"/>\n";
                o << indent << "  <Geometry GeometryType=\"" << (m.dim == 3 ? "ORIGIN_DXDYDZ" : "ORIGIN_DXDY") << "\">\n";
                o << indent << "    <DataItem Dimensions=\"" << m.dim << "\" NumberType=\"Float\" Precision=\"8\" Format=\"XML\">";
                for (int a = m.dim - 1; a >= 0; --a) o << std::setprecision(17) << m.origin[a] << (a ? " " : "");
                o << "</DataItem>\n";
                o << indent << "    <DataItem Dimensions=\"" << m.dim << "\" NumberType=\"Float\" Precision=\"8\" Format=\"XML\">";
                for (int a = m.dim - 1; a >= 0; --a)
                    o << std::setprecision(17) << m.lengths[a] / static_cast<Real>(m.cells[a]) << (a ? " " : "");
                o << "</DataItem>\n" << indent << "  </Geometry>\n";
            }
            for (const auto& a : attrs) {
                long long step = -1;
                if (!a.times.empty()) {
                    if (!t) continue;
                    for (std::size_t s = 0; s < a.times.size(); ++s)
                        if (std::abs(a.times[s] - *t) <= 1e-8 * std::max<Real>(1, std::abs(*t))) step = static_cast<long long>(s);
                    if (step < 0) continue;
                }
                std::vector<long long> shape;
                for (int ax = m.dim - 1; ax >= 0; --ax) shape.push_back(a.node ? m.cells[ax] + 1 : m.cells[ax]);
                std::vector<long long> full = shape;
                if (a.r > 1) full.push_back(a.r);
                std::vector<long long> file = full;
                if (step >= 0) file.insert(file.begin(), static_cast<long long>(a.times.size()));
                const bool vector = a.r == 3;
                const int nattr = (a.r == 1 || vector) ? 1 : a.r;
                for (int c = 0; c < nattr; ++c) {
                    const std::string an = nattr == 1 ? a.name : a.name + "_" + std::to_string(c);
                    std::vector<long long> out = shape;
                    if (vector) out.push_back(3);
                    std::vector<long long> start(file.size(), 0), stride(file.size(), 1), count = file;
                    if (step >= 0) {
                        start[0] = step;
                        count[0] = 1;
                    }
                    if (a.r > 1 && !vector) {
                        start.back() = c;
                        count.back() = 1;
                    }
                    o << indent << "  <Attribute Name=\"" << an << "\" AttributeType=\"" << (vector ? "Vector" : "Scalar")
                      << "\" Center=\"" << (a.node ? "Node" : "Cell") << "\">\n";
                    const bool slab = step >= 0 || (a.r > 1 && !vector);
                    const std::string ref = h5 + ":" + a.dataset;
                    if (!slab) {
                        o << indent << "    <DataItem Dimensions=\"" << join(file)
                          << "\" NumberType=\"Float\" Precision=\"8\" Format=\"HDF\">" << ref << "</DataItem>\n";
                    } else {
                        o << indent << "    <DataItem ItemType=\"HyperSlab\" Dimensions=\"" << join(out) << "\" Type=\"HyperSlab\">\n";
                        o << indent << "      <DataItem Dimensions=\"3 " << file.size() << "\" Format=\"XML\">" << join(start)
                          << " " << join(stride) << " " << join(count) << "</DataItem>\n";
                        o << indent << "      <DataItem Dimensions=\"" << join(file)
                          << "\" NumberType=\"Float\" Precision=\"8\" Format=\"HDF\">" << ref << "</DataItem>\n";
                        o << indent << "    </DataItem>\n";
                    }
                    o << indent << "  </Attribute>\n";
                }
            }
            o << indent << "</Grid>\n";
        };
        // The time series with the most steps sets the times of the collection.
        const Attr* master = nullptr;
        for (const auto& a : attrs)
            if (!a.times.empty() && (!master || a.times.size() > master->times.size())) master = &a;
        if (!master) {
            grid(x, "    ", std::nullopt, mesh);
        } else {
            x << "    <Grid Name=\"" << mesh << "\" GridType=\"Collection\" CollectionType=\"Temporal\">\n";
            for (std::size_t s = 0; s < master->times.size(); ++s)
                grid(x, "      ", master->times[s], mesh + "_" + std::to_string(s));
            x << "    </Grid>\n";
        }
    }
    x << "  </Domain>\n</Xdmf>\n";
    PetscMPIInt rank;
    MPI_Comm_rank(impl_->comm, &rank);
    int ok = 1;
    if (rank == 0) {
        std::ofstream f(xdmf_path);
        f << x.str();
        ok = f.good() ? 1 : 0;
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, impl_->comm);
    if (!ok) throw Error("CheckpointFile::write_xdmf: cannot write " + xdmf_path);
}

} // namespace declib

#else // !DECLIB_HAVE_HDF5

namespace declib {

namespace {
[[noreturn]] void no_hdf5() { throw Error("CheckpointFile: DecLib++ was built without HDF5 (PETSc needs --download-hdf5)"); }
} // namespace

struct CheckpointFile::Impl {};

bool CheckpointFile::available() noexcept { return false; }
CheckpointFile::CheckpointFile(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CheckpointFile::~CheckpointFile() = default;
std::shared_ptr<CheckpointFile> CheckpointFile::open(MPI_Comm, const std::string&, FileMode) { no_hdf5(); }
void CheckpointFile::close() {}
bool CheckpointFile::is_open() const noexcept { return false; }
const std::string& CheckpointFile::path() const noexcept
{
    static const std::string empty;
    return empty;
}
FileMode CheckpointFile::mode() const noexcept { return FileMode::Read; }
MPI_Comm CheckpointFile::comm() const noexcept { return MPI_COMM_NULL; }
PetscViewer CheckpointFile::viewer() const noexcept { return nullptr; }
void CheckpointFile::save(const DiscreteManifold&, const std::string&) { no_hdf5(); }
std::shared_ptr<const DiscreteManifold> CheckpointFile::load_manifold(const std::string&, std::vector<PetscInt>) { no_hdf5(); }
std::shared_ptr<const DiscreteManifold> CheckpointFile::load_manifold(const std::string&, const MapFunction&,
                                                                      const MapFunction&, std::vector<PetscInt>)
{
    no_hdf5();
}
void CheckpointFile::save(const Form&, const std::string&) { no_hdf5(); }
void CheckpointFile::save(const Form&, const std::string&, Real) { no_hdf5(); }
void CheckpointFile::begin_step(Real) { no_hdf5(); }
void CheckpointFile::end_step() { no_hdf5(); }
Form CheckpointFile::load(const SpacePtr&, const std::string&, std::optional<int>) { no_hdf5(); }
void CheckpointFile::load(Form&, const std::string&, std::optional<int>) { no_hdf5(); }
Form CheckpointFile::load_at_time(const SpacePtr&, const std::string&, Real) { no_hdf5(); }
void CheckpointFile::truncate(const std::string&, int) { no_hdf5(); }
std::vector<std::string> CheckpointFile::manifolds() const { no_hdf5(); }
int CheckpointFile::mesh_dimension(const std::string&) const { no_hdf5(); }
std::string CheckpointFile::mesh_geometry(const std::string&) const { no_hdf5(); }
std::vector<std::string> CheckpointFile::forms() const { no_hdf5(); }
FormType CheckpointFile::form_type(const std::string&) const { no_hdf5(); }
bool CheckpointFile::is_boundary_form(const std::string&) const { no_hdf5(); }
std::string CheckpointFile::mesh_of(const std::string&) const { no_hdf5(); }
int CheckpointFile::steps(const std::string&) const { no_hdf5(); }
std::vector<Real> CheckpointFile::times(const std::string&) const { no_hdf5(); }
void CheckpointFile::write_xdmf(const std::string&) const { no_hdf5(); }

} // namespace declib

#endif
