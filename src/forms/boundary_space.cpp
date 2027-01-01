// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "declib/forms/boundary_space.hpp"

#include <map>
#include <string>
#include <tuple>

#include <petscdmshell.h>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_space_data.hpp"
#include "forms/boundary_writer.hpp"
#include "stag/boundary.hpp"
#include "stag/hodge_high_order.hpp"
#include "stag/hodge_sbp_tables.hpp"
#include "stag/pull_back.hpp"
#include "stag/reference_grid.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"

namespace declib {

namespace {

namespace sd = stag::detail;

DM dm_of(Vec v)
{
    DM dm;
    DECLIB_PETSC(VecGetDM(v, &dm));
    return dm;
}

// Read-only host view of a ghosted local vector with the layout of its DMStag.
struct HostLocal {
    Vec v;
    const PetscScalar* a = nullptr;
    sd::LocalLayout l;
    sd::Slots s{};
    int n;

    HostLocal(Vec local, DM dm, int dim) : v(local), n(dim)
    {
        l = sd::local_layout(dm);
        s = sd::slots_of(dm, dim);
        DECLIB_PETSC(VecGetArrayRead(v, &a));
    }
    ~HostLocal() { VecRestoreArrayRead(v, &a); }
    HostLocal(const HostLocal&) = delete;
    HostLocal& operator=(const HostLocal&) = delete;

    [[nodiscard]] Scalar at(const int* idx, unsigned axes, int c) const
    {
        return a[l.index(idx[0], idx[1], idx[2], s.s[sd::stratum_index(axes, n)][c])];
    }
};

// Local index in a DMStag of component c of the cell spanning `axes` at `idx`.
PetscInt local_index(const sd::LocalLayout& l, const sd::Slots& s, const int* idx, unsigned axes, int c, int n)
{
    return l.index(idx[0], idx[1], idx[2], s.s[sd::stratum_index(axes, n)][c]);
}

unsigned dual_axes(const sd::BoundaryPair& b) { return b.axes | (1u << b.nb); }

} // namespace

// ------------------------------------------------------------------ the space

BoundaryFormSpace::BoundaryFormSpace(std::shared_ptr<const DiscreteManifold> manifold, FormType type)
    : FormSpace(std::move(manifold), std::move(type)), data_(std::make_unique<Data>())
{
    const DiscreteManifold& M = this->manifold();
    Data& d = *data_;
    d.n = M.dimension();
    const int k = this->type().degree;
    if (k < 0 || k >= d.n)
        throw TypeError("boundary_space: the boundary has dimension n-1, so it holds forms of degree 0 to n-1, got a " +
                        to_string(this->type()));
    if (M.topology().backend() != Backend::Stag) throw Error("boundary_space: only structured grids are supported");
    d.domain = M.space(this->type());
    d.primal = cells().complex == Complex::Primal;
    d.kc = d.primal ? k : d.n - 1 - k;
    d.r = this->type().bundle.rank();
    d.grid = d.primal ? d.domain : M.space(d.kc, opposite(this->type().orientation), this->type().bundle);
    d.pairs = sd::boundary_pairs(d.domain->dm(), d.n, d.kc);

    // One value cell per primal boundary cell, in order of first appearance.
    std::map<std::tuple<unsigned, int, int, int>, int> cell_of;
    d.pair_cell.reserve(d.pairs.size());
    for (std::size_t i = 0; i < d.pairs.size(); ++i) {
        const auto& b = d.pairs[i];
        const auto key = std::make_tuple(b.axes, b.p[0], b.p[1], b.p[2]);
        auto [it, inserted] = cell_of.emplace(key, static_cast<int>(d.cell_pair.size()));
        if (inserted) d.cell_pair.push_back(static_cast<int>(i));
        d.pair_cell.push_back(it->second);
    }

    // Measures: the primal boundary cells and the boundary dual pieces, whose
    // measure field on the dual complex holds their part in the boundary.
    const Geometry& G = M.geometry();
    Vec pm = G.measure(CellSet{Complex::Primal, d.kc}).local_vec();
    Vec dm = G.measure(CellSet{Complex::Dual, d.n - 1 - d.kc}).local_vec();
    {
        const HostLocal P(pm, dm_of(pm), d.n), D(dm, dm_of(dm), d.n);
        d.primal_measure.assign(d.cells(), 0);
        d.dual_measure.assign(d.cells(), 0);
        d.piece_measure.resize(d.pairs.size());
        for (std::size_t i = 0; i < d.pairs.size(); ++i) {
            const auto& b = d.pairs[i];
            const auto c = static_cast<std::size_t>(d.pair_cell[i]);
            d.primal_measure[c] = P.at(b.p, b.axes, 0);
            d.piece_measure[i] = D.at(b.q, dual_axes(b), 0);
            d.dual_measure[c] += d.piece_measure[i];
        }
    }

    // A DMShell whose local and global vectors hold the same values.
    const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(d.domain->dm()));
    const PetscInt nl = d.local_size();
    Vec g, l;
    DECLIB_PETSC(VecCreate(comm, &g));
    DECLIB_PETSC(VecSetSizes(g, nl, PETSC_DETERMINE));
    DECLIB_PETSC(VecSetType(g, VECKOKKOS));
    DECLIB_PETSC(VecCreate(PETSC_COMM_SELF, &l));
    DECLIB_PETSC(VecSetSizes(l, nl, nl));
    DECLIB_PETSC(VecSetType(l, VECKOKKOS));
    PetscInt lo, hi;
    DECLIB_PETSC(VecGetOwnershipRange(g, &lo, &hi));
    d.offset = lo;
    IS gis, lis;
    DECLIB_PETSC(ISCreateStride(PETSC_COMM_SELF, nl, lo, 1, &gis));
    DECLIB_PETSC(ISCreateStride(PETSC_COMM_SELF, nl, 0, 1, &lis));
    VecScatter gtol, ltog;
    DECLIB_PETSC(VecScatterCreate(g, gis, l, lis, &gtol));
    DECLIB_PETSC(VecScatterCreate(l, lis, g, gis, &ltog));
    DECLIB_PETSC(DMShellCreate(comm, &d.dm));
    DECLIB_PETSC(DMShellSetGlobalVector(d.dm, g));
    DECLIB_PETSC(DMShellSetLocalVector(d.dm, l));
    DECLIB_PETSC(DMShellSetGlobalToLocalVecScatter(d.dm, gtol));
    DECLIB_PETSC(DMShellSetLocalToGlobalVecScatter(d.dm, ltog));
    DECLIB_PETSC(VecScatterDestroy(&gtol));
    DECLIB_PETSC(VecScatterDestroy(&ltog));
    DECLIB_PETSC(ISDestroy(&gis));
    DECLIB_PETSC(ISDestroy(&lis));
    DECLIB_PETSC(VecDestroy(&l));

    DECLIB_PETSC(VecDuplicate(g, &d.primal_vec));
    DECLIB_PETSC(VecDuplicate(g, &d.dual_vec));
    DECLIB_PETSC(VecDestroy(&g));
    PetscScalar *a, *b;
    DECLIB_PETSC(VecGetArray(d.primal_vec, &a));
    DECLIB_PETSC(VecGetArray(d.dual_vec, &b));
    for (std::size_t c = 0; c < d.cells(); ++c)
        for (int j = 0; j < d.r; ++j) {
            a[c * static_cast<std::size_t>(d.r) + static_cast<std::size_t>(j)] = d.primal_measure[c];
            b[c * static_cast<std::size_t>(d.r) + static_cast<std::size_t>(j)] = d.dual_measure[c];
        }
    DECLIB_PETSC(VecRestoreArray(d.primal_vec, &a));
    DECLIB_PETSC(VecRestoreArray(d.dual_vec, &b));
}

BoundaryFormSpace::~BoundaryFormSpace()
{
    VecDestroy(&data_->primal_vec);
    VecDestroy(&data_->dual_vec);
    DMDestroy(&data_->dm);
}

const SpacePtr& BoundaryFormSpace::domain_space() const noexcept { return data_->domain; }

int BoundaryFormSpace::cell_dimension() const noexcept { return data_->kc; }

Vec BoundaryFormSpace::primal_measures() const noexcept { return data_->primal_vec; }

Vec BoundaryFormSpace::dual_measures() const noexcept { return data_->dual_vec; }

DM BoundaryFormSpace::dm() const noexcept { return data_->dm; }

std::size_t BoundaryFormSpace::local_size() const { return static_cast<std::size_t>(data_->local_size()); }

PetscInt BoundaryFormSpace::global_size() const
{
    PetscInt n;
    DECLIB_PETSC(VecGetSize(data_->primal_vec, &n));
    return n;
}

IS BoundaryFormSpace::boundary_indices(const BoundaryRegion&) const
{
    throw TypeError("BoundaryFormSpace: a boundary space has no boundary");
}

SpacePtr BoundaryFormSpace::clone_with(std::vector<EssentialCondition>, std::vector<NaturalCondition>) const
{
    throw TypeError("BoundaryFormSpace: boundary spaces take no boundary conditions");
}

void BoundaryFormSpace::validate_region(const BoundaryRegion&) const
{
    throw TypeError("BoundaryFormSpace: boundary spaces take no boundary conditions");
}

void BoundaryFormSpace::de_rham(const FormFunction& components, Form& out, Quadrature quad) const
{
    const Data& d = *data_;
    Form f(d.domain);
    if (d.primal) {
        // The trace of the de Rham map: integrals over primal boundary cells.
        manifold().geometry().de_rham(components, f, quad);
    } else {
        // Integrals over the boundary dual pieces, gathered per cell.
        (void)f.local_vec();
        manifold().geometry().de_rham_boundary(components, BoundaryRegion::all(), f, quad);
    }
    Form g = f.boundary_values();
    DECLIB_PETSC(VecCopy(g.global_vec(), out.global_vec()));
}

// --------------------------------------------------------------------- helpers

namespace detail {

const BoundaryFormSpace::Data& boundary_data(const FormSpace& space)
{
    const auto* b = dynamic_cast<const BoundaryFormSpace*>(&space);
    if (!b) throw TypeError("expected a boundary space, got a space of the domain");
    return b->data();
}

void trace_into(const Form& x, Form& y)
{
    const auto& d = boundary_data(y.space());
    const HostLocal xv(x.local_vec(), x.space().dm(), d.n);
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(y.global_vec(), &a));
    for (std::size_t c = 0; c < d.cells(); ++c) {
        const auto& b = d.pairs[static_cast<std::size_t>(d.cell_pair[c])];
        for (int j = 0; j < d.r; ++j) a[c * static_cast<std::size_t>(d.r) + static_cast<std::size_t>(j)] = xv.at(b.p, b.axes, j);
    }
    DECLIB_PETSC(VecRestoreArray(y.global_vec(), &a));
}

void extend_into(const Form& y, Form& x)
{
    const auto& d = boundary_data(y.space());
    DM xdm = x.space().dm();
    const auto l = sd::local_layout(xdm);
    const auto s = sd::slots_of(xdm, d.n);
    Vec loc;
    DECLIB_PETSC(DMGetLocalVector(xdm, &loc));
    DECLIB_PETSC(VecSet(loc, 0));
    PetscScalar* a;
    const PetscScalar* v;
    DECLIB_PETSC(VecGetArray(loc, &a));
    DECLIB_PETSC(VecGetArrayRead(y.global_vec(), &v));
    for (std::size_t c = 0; c < d.cells(); ++c) {
        const auto& b = d.pairs[static_cast<std::size_t>(d.cell_pair[c])];
        for (int j = 0; j < d.r; ++j)
            a[local_index(l, s, b.p, b.axes, j, d.n)] = v[c * static_cast<std::size_t>(d.r) + static_cast<std::size_t>(j)];
    }
    DECLIB_PETSC(VecRestoreArrayRead(y.global_vec(), &v));
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    DECLIB_PETSC(DMLocalToGlobal(xdm, loc, INSERT_VALUES, x.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(xdm, &loc));
}

std::vector<PetscInt> trace_columns(const BoundaryFormSpace::Data& d) { return value_columns(d, d.domain->dm()); }

std::vector<PetscInt> value_columns(const BoundaryFormSpace::Data& d, DM xdm)
{
    const auto l = sd::local_layout(xdm);
    const auto s = sd::slots_of(xdm, d.n);
    std::vector<PetscInt> cols;
    cols.reserve(static_cast<std::size_t>(d.local_size()));
    for (std::size_t c = 0; c < d.cells(); ++c) {
        const auto& b = d.pairs[static_cast<std::size_t>(d.cell_pair[c])];
        for (int j = 0; j < d.r; ++j) cols.push_back(local_index(l, s, b.p, b.axes, j, d.n));
    }
    ISLocalToGlobalMapping l2g;
    DECLIB_PETSC(DMGetLocalToGlobalMapping(xdm, &l2g));
    DECLIB_PETSC(ISLocalToGlobalMappingApply(l2g, static_cast<PetscInt>(cols.size()), cols.data(), cols.data()));
    return cols;
}

Mat diagonal_matrix(const FormSpace& rows, Vec diag, MatType type)
{
    PetscInt lo, hi;
    DECLIB_PETSC(VecGetOwnershipRange(diag, &lo, &hi));
    std::vector<PetscInt> idx(static_cast<std::size_t>(hi - lo));
    for (PetscInt i = lo; i < hi; ++i) idx[static_cast<std::size_t>(i - lo)] = i;
    const PetscScalar* v;
    DECLIB_PETSC(VecGetArrayRead(diag, &v));
    std::vector<PetscScalar> vals(v, v + (hi - lo));
    DECLIB_PETSC(VecRestoreArrayRead(diag, &v));
    Mat A;
    DECLIB_PETSC(MatCreate(PetscObjectComm(reinterpret_cast<PetscObject>(rows.dm())), &A));
    DECLIB_PETSC(MatSetSizes(A, hi - lo, hi - lo, PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(idx.size()), idx.data(), idx.data()));
    DECLIB_PETSC(MatSetValuesCOO(A, vals.data(), INSERT_VALUES));
    return A;
}

void written_data_covector(const Form& w, Vec out)
{
    const FormSpace& V = w.space();
    DM dm = V.dm();
    Vec t, g;
    DECLIB_PETSC(DMGetLocalVector(dm, &t));
    DECLIB_PETSC(VecSet(t, 0));
    if (w.has_boundary_values()) {
        // Each cell once: the copies of other ranks and periodic images start at zero.
        sd::outside_canonical(dm, t, w.local_vec());
        if (has_derived_corners(V)) {
            const int k = V.type().degree;
            sd::fill_corner_ghosts_transpose(
                dm, t, k, V.manifold().geometry().measure(CellSet{Complex::Dual, k + 1}).local_vec());
        }
        sd::fold_outside(dm, t);
    }
    DECLIB_PETSC(DMGetGlobalVector(dm, &g));
    DECLIB_PETSC(VecCopy(w.global_vec(), g));
    DECLIB_PETSC(DMLocalToGlobal(dm, t, ADD_VALUES, g));
    DECLIB_PETSC(VecSet(out, 0));
    DECLIB_PETSC(DMGlobalToLocal(dm, g, INSERT_VALUES, out));
    sd::outside_scale(dm, out, 0);
    sd::outside_axpy(dm, out, 1, t);
    DECLIB_PETSC(DMRestoreGlobalVector(dm, &g));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &t));
}

Form written_data_form(const Form& w)
{
    DM dm = w.space().dm();
    Vec out;
    DECLIB_PETSC(DMGetLocalVector(dm, &out));
    written_data_covector(w, out);
    Form v = w.space_ptr()->zeros();
    DECLIB_PETSC(DMLocalToGlobal(dm, out, INSERT_VALUES, v.global_vec()));
    Vec l = v.local_vec();
    sd::outside_scale(dm, l, 0);
    sd::outside_axpy(dm, l, 1, out);
    FormBoundaryWriter::mark_gathered(v);
    DECLIB_PETSC(DMRestoreLocalVector(dm, &out));
    return v;
}

Form without_data(const Form& w)
{
    Form v = w.space_ptr()->zeros();
    DECLIB_PETSC(VecCopy(w.global_vec(), v.global_vec()));
    return v;
}

bool has_derived_corners(const FormSpace& V)
{
    if (V.is_boundary() || V.cells().complex != Complex::Dual) return false;
    const int n = V.manifold().dimension();
    if (V.type().degree > n - 2) return false;
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetBoundaryTypes(V.dm(), &bt[0], &bt[1], &bt[2]));
    int walls = 0;
    for (int a = 0; a < n; ++a) walls += bt[a] != DM_BOUNDARY_PERIODIC;
    return walls >= 2;
}

void natural_data_transpose(const Form& w, Form* xbar, Form* gbar)
{
    const FormSpace& V = w.space();
    DM dm = V.dm();
    Vec t;
    DECLIB_PETSC(DMGetLocalVector(dm, &t));
    DECLIB_PETSC(VecSet(t, 0));
    if (w.has_boundary_values()) {
        // Each cell once: the copies of other ranks and periodic images start at zero.
        sd::outside_canonical(dm, t, w.local_vec());
        if (has_derived_corners(V)) {
            const int k = V.type().degree;
            sd::fill_corner_ghosts_transpose(
                dm, t, k, V.manifold().geometry().measure(CellSet{Complex::Dual, k + 1}).local_vec());
        }
        sd::fold_outside(dm, t);
    }
    if (xbar) {
        Vec gl;
        DECLIB_PETSC(DMGetGlobalVector(dm, &gl));
        DECLIB_PETSC(VecSet(gl, 0));
        DECLIB_PETSC(DMLocalToGlobal(dm, t, ADD_VALUES, gl));
        DECLIB_PETSC(VecAXPY(xbar->global_vec(), 1, gl));
        DECLIB_PETSC(DMRestoreGlobalVector(dm, &gl));
    }
    if (gbar) {
        const auto& d = boundary_data(gbar->space());
        const auto lay = sd::local_layout(dm);
        const auto sl = sd::slots_of(dm, d.n);
        gbar->fill(0);
        PetscScalar* a;
        const PetscScalar* v;
        DECLIB_PETSC(VecGetArray(gbar->global_vec(), &a));
        DECLIB_PETSC(VecGetArrayRead(t, &v));
        for (std::size_t i = 0; i < d.pairs.size(); ++i) {
            const auto& b = d.pairs[i];
            const auto c = static_cast<std::size_t>(d.pair_cell[i]);
            const Real wt = d.dual_measure[c] > 0 ? d.piece_measure[i] / d.dual_measure[c] : 0;
            for (int j = 0; j < d.r; ++j)
                a[c * static_cast<std::size_t>(d.r) + static_cast<std::size_t>(j)] +=
                    b.sign * wt * v[local_index(lay, sl, b.q, dual_axes(b), j, d.n)];
        }
        DECLIB_PETSC(VecRestoreArrayRead(t, &v));
        DECLIB_PETSC(VecRestoreArray(gbar->global_vec(), &a));
    }
    // Pooled local vectors go back with zero cells outside the domain (homogeneous natural data).
    DECLIB_PETSC(VecSet(t, 0));
    DECLIB_PETSC(DMRestoreLocalVector(dm, &t));
}

void natural_values_transpose(const Form& g, Form& x)
{
    const auto& d = boundary_data(g.space());
    x.fill(0);
    x.clear_data();
    Vec l = x.local_vec();
    DM dm = x.space().dm();
    const auto lay = sd::local_layout(dm);
    const auto s = sd::slots_of(dm, d.n);
    PetscScalar* a;
    const PetscScalar* v;
    DECLIB_PETSC(VecGetArray(l, &a));
    DECLIB_PETSC(VecGetArrayRead(g.global_vec(), &v));
    for (std::size_t i = 0; i < d.pairs.size(); ++i) {
        const auto& b = d.pairs[i];
        const auto c = static_cast<std::size_t>(d.pair_cell[i]);
        for (int j = 0; j < d.r; ++j)
            a[local_index(lay, s, b.q, dual_axes(b), j, d.n)] +=
                b.sign * v[c * static_cast<std::size_t>(d.r) + static_cast<std::size_t>(j)];
    }
    DECLIB_PETSC(VecRestoreArrayRead(g.global_vec(), &v));
    DECLIB_PETSC(VecRestoreArray(l, &a));
    FormBoundaryWriter::mark_covector(x);
}

} // namespace detail

// ---------------------------------------------------------- forms on the boundary

Form Form::boundary_values() const
{
    if (space_->is_boundary()) throw TypeError("Form::boundary_values: the form is already on the boundary");
    if (space_->is_global()) throw TypeError("Form::boundary_values: a form of a global space has no boundary");
    const SpacePtr B = space_->boundary_space();
    const auto& d = detail::boundary_data(*B);
    Form g(B);
    if (d.primal) {
        detail::trace_into(*this, g);
        return g;
    }
    // g_sigma = sum_F s_{sigma,F} beta_{sigma'_F}
    const HostLocal xv(local_vec(), space_->dm(), d.n);
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(g.global_vec(), &a));
    for (std::size_t i = 0; i < d.pairs.size(); ++i) {
        const auto& b = d.pairs[i];
        const auto c = static_cast<std::size_t>(d.pair_cell[i]);
        for (int j = 0; j < d.r; ++j)
            a[c * static_cast<std::size_t>(d.r) + static_cast<std::size_t>(j)] += b.sign * xv.at(b.q, dual_axes(b), j);
    }
    DECLIB_PETSC(VecRestoreArray(g.global_vec(), &a));
    return g;
}

void Form::set_boundary_values(const Form& g)
{
    if (space_->is_boundary() || space_->cells().complex != Complex::Dual)
        throw TypeError("Form::set_boundary_values: forms hosted on the primal complex take essential "
                        "conditions (FormSpace::with_essential), not natural boundary data");
    const SpacePtr B = space_->boundary_space();
    if (!g.space().same_type_as(*B))
        throw TypeError("Form::set_boundary_values: the boundary values must be a form of space().boundary_space(), "
                        "got a " + to_string(g.type()) + (g.space().is_boundary() ? " on the boundary" : " on the domain"));
    const auto& d = detail::boundary_data(*B);
    Vec l = local_vec();
    DM dm = space_->dm();
    const auto lay = sd::local_layout(dm);
    const auto s = sd::slots_of(dm, d.n);
    PetscScalar* a;
    const PetscScalar* v;
    DECLIB_PETSC(VecGetArray(l, &a));
    DECLIB_PETSC(VecGetArrayRead(g.global_vec(), &v));
    for (std::size_t i = 0; i < d.pairs.size(); ++i) {
        const auto& b = d.pairs[i];
        const auto c = static_cast<std::size_t>(d.pair_cell[i]);
        const Real w = d.dual_measure[c] > 0 ? d.piece_measure[i] / d.dual_measure[c] : 0;
        for (int j = 0; j < d.r; ++j)
            a[local_index(lay, s, b.q, dual_axes(b), j, d.n)] =
                b.sign * w * v[c * static_cast<std::size_t>(d.r) + static_cast<std::size_t>(j)];
    }
    DECLIB_PETSC(VecRestoreArrayRead(g.global_vec(), &v));
    DECLIB_PETSC(VecRestoreArray(l, &a));
    mark_boundary_values_set();
}

void Form::set_boundary_values(const BoundaryRegion& region, const FormFunction& omega, FieldKind kind,
                               const HodgeOptions& options, Quadrature quad)
{
    if (options.scheme == HodgeScheme::Collocation) {
        // De Rham data, also on the cells beyond two or more walls, which
        // the collocation star reads.
        set_boundary_values(region, omega, kind, quad);
        const FormFunction components =
            components_of(omega, kind, space_->type(), space_->manifold().dimension());
        space_->manifold().geometry().de_rham_boundary_corners(components, region, *this, quad);
        mark_boundary_values_set(true);
        return;
    }
    const bool sbp = options.scheme == HodgeScheme::HighOrder && options.variant == HighOrderVariant::Sbp &&
                     !options.is_diagonal();
    if (!sbp) {
        set_boundary_values(region, omega, kind, quad);
        return;
    }
    if (space_->is_boundary() || space_->cells().complex != Complex::Dual)
        throw TypeError("Form::set_boundary_values: forms hosted on the primal complex take essential "
                        "conditions (FormSpace::with_essential), not natural boundary data");
    const DiscreteManifold& M = space_->manifold();
    const int n = M.dimension();
    const bool mapped = !stag::axis_grids(M.geometry());
    const auto axes = mapped ? stag::reference_axis_grids(M.geometry()) : stag::axis_grids(M.geometry());
    if (!axes || (mapped && !M.geometry().is_orthogonal()))
        throw TypeError("Form::set_boundary_values: the SBP high-order star needs a rectilinear geometry or an "
                        "orthogonal map");
    const auto& G = *axes;
    const int order = options.effective_order();
    for (int a = 0; a < n; ++a) {
        const stag::AxisGrid& g = G[a];
        if (g.periodic) continue;
        if (g.layout != stag::AxisLayout::UniformPrimal && g.layout != stag::AxisLayout::UniformDual)
            throw TypeError("Form::set_boundary_values: the SBP high-order star needs the UniformPrimal or "
                            "UniformDual layout on non-periodic axes");
        if (g.N < detail::sbp_table(g.layout, order).min_cells)
            throw TypeError("Form::set_boundary_values: too few cells along a non-periodic axis for the SBP "
                            "high-order star of order " + std::to_string(order));
    }
    const int deg = space_->type().degree;
    // On a map: the reference components of the pull-back (the dual cell
    // integral is the reference cell integral of the pull-back, so the Sbp
    // weights of the reference grid apply with no metric factor).
    const FormFunction physical = components_of(omega, kind, space_->type(), n);
    const FormFunction components =
        mapped ? sd::pull_back(physical, dynamic_cast<const MappedGeometry&>(M.geometry()), n, deg,
                               space_->type().bundle.rank())
               : physical;

    // The pieces in the region and their orientations: the de Rham map of the
    // form whose every component is 1 is +-|sigma'_F| there and zero elsewhere.
    // On a map: on the reference grid (the pull-back keeps the orientations,
    // a constant physical field does not keep the signs).
    Form unit = mapped ? sd::reference_space(*space_)->zeros() : space_->zeros();
    unit.set_boundary_values(
        region, [](std::span<const Real>, std::span<Scalar> v) { std::fill(v.begin(), v.end(), Scalar(1)); },
        deg == 1 && n == 2 ? FieldKind::OneForm : FieldKind::Components);

    const SpacePtr B = space_->boundary_space();
    const auto& d = detail::boundary_data(*B);
    const int r = d.r;
    // Per tangential axis: the point reduction S^T Hc along the axes the
    // primal boundary cell spans, the vertex factor Hn h along the others.
    std::array<detail::SbpPointFactor, 3> pf;
    std::array<detail::SbpFactor, 3> fv;
    for (int a = 0; a < n; ++a) {
        pf[static_cast<std::size_t>(a)] = detail::sbp_point_factor(G[a], order);
        fv[static_cast<std::size_t>(a)] = detail::sbp_factor(G[a], order, false);
    }
    const int nbasis = sd::num_basis(n, deg);

    (void)local_vec();
    Vec l = local_vec();
    DM dm = space_->dm();
    const auto lay = sd::local_layout(dm);
    const auto s = sd::slots_of(dm, n);
    const auto ulay = sd::local_layout(unit.space().dm());
    const auto us = sd::slots_of(unit.space().dm(), n);
    PetscScalar* a;
    const PetscScalar* u;
    DECLIB_PETSC(VecGetArray(l, &a));
    DECLIB_PETSC(VecGetArrayRead(unit.local_vec(), &u));
    std::vector<Scalar> acc(static_cast<std::size_t>(r)), vals(static_cast<std::size_t>(nbasis * r));
    std::vector<Real> x(static_cast<std::size_t>(n));
    for (const auto& b : d.pairs) {
        const Real unit_value = u[local_index(ulay, us, b.q, dual_axes(b), 0, n)];
        if (unit_value == 0) continue; // not in the region
        const Real eps = unit_value > 0 ? 1 : -1;
        const unsigned all = (1u << n) - 1u;
        const unsigned piece_axes = all & ~(b.axes | (1u << b.nb));
        const int comp = sd::basis_index(piece_axes, n);
        std::array<std::vector<std::pair<Real, Scalar>>, 3> lists;
        for (int ax = 0; ax < n; ++ax) {
            const auto ua = static_cast<std::size_t>(ax);
            if (ax == b.nb)
                lists[ua] = {{G[ax].vertex(b.p[ax]), Scalar(1)}};
            else if ((b.axes >> ax) & 1u)
                lists[ua] = pf[ua].points[static_cast<std::size_t>(b.p[ax])];
            else
                lists[ua] = {{G[ax].vertex(b.p[ax]), fv[ua].w[static_cast<std::size_t>(b.p[ax])]}};
        }
        std::fill(acc.begin(), acc.end(), Scalar(0));
        const std::size_t n0 = lists[0].size(), n1 = n > 1 ? lists[1].size() : 1, n2 = n > 2 ? lists[2].size() : 1;
        for (std::size_t q2 = 0; q2 < n2; ++q2)
            for (std::size_t q1 = 0; q1 < n1; ++q1)
                for (std::size_t q0 = 0; q0 < n0; ++q0) {
                    const std::size_t q[3] = {q0, q1, q2};
                    Scalar w = 1;
                    for (int ax = 0; ax < n; ++ax) {
                        const auto& e = lists[static_cast<std::size_t>(ax)][q[ax]];
                        x[static_cast<std::size_t>(ax)] = e.first;
                        w *= e.second;
                    }
                    std::fill(vals.begin(), vals.end(), Scalar(0));
                    components(std::span<const Real>(x), std::span<Scalar>(vals));
                    for (int c = 0; c < r; ++c)
                        acc[static_cast<std::size_t>(c)] += w * vals[static_cast<std::size_t>(comp * r + c)];
                }
        for (int c = 0; c < r; ++c) a[local_index(lay, s, b.q, dual_axes(b), c, n)] = eps * acc[static_cast<std::size_t>(c)];
    }
    DECLIB_PETSC(VecRestoreArrayRead(unit.local_vec(), &u));
    DECLIB_PETSC(VecRestoreArray(l, &a));
    mark_boundary_values_set();
}

} // namespace declib
