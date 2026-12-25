#include "ir/matrix.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <tuple>
#include <unordered_map>

#include <petscdmstag.h>

#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"

namespace declib::ir {

namespace {

// A position of the ghosted local layout: element, stratum and component.
struct Position {
    int e[3] = {0, 0, 0};
    unsigned stratum = 0;
    int component = 0;
};

// The stratum and component of every slot of `dm`.
std::vector<std::pair<unsigned, int>> slot_map(DM dm, int dim)
{
    std::vector<std::pair<unsigned, int>> m;
    const auto sl = stag::detail::slots_of(dm, dim);
    for (unsigned axes = 0; axes < (1u << dim); ++axes)
        for (int c = 0; c < stag::detail::max_components; ++c) {
            const int s = sl.s[stag::detail::stratum_index(axes, dim)][c];
            if (s < 0) continue;
            if (s >= static_cast<int>(m.size())) m.resize(static_cast<std::size_t>(s) + 1, {0u, -1});
            m[static_cast<std::size_t>(s)] = {axes, c};
        }
    return m;
}

Position position_of(const stag::detail::LocalLayout& l, const std::vector<std::pair<unsigned, int>>& slots, int local)
{
    Position p;
    const int slot = local % l.epe;
    int e = local / l.epe;
    p.e[0] = l.g0[0] + e % l.gn[0];
    e /= l.gn[0];
    p.e[1] = l.g0[1] + e % l.gn[1];
    p.e[2] = l.g0[2] + e / l.gn[1];
    if (slot < static_cast<int>(slots.size())) {
        p.stratum = slots[static_cast<std::size_t>(slot)].first;
        p.component = slots[static_cast<std::size_t>(slot)].second;
    } else {
        p.component = -1;
    }
    return p;
}

// A term of a row: (column stratum, component, offset).
using Key = std::tuple<unsigned, int, int, int, int>;
// A row: (stratum, component).
using RowKey = std::pair<unsigned, int>;

struct Entry {
    Key key;
    Scalar v;
    bool data = false; // the column is a cell outside the domain (natural data)
};
struct OwnedRow {
    Position at;
    std::vector<Entry> entries;
};

} // namespace

struct MatrixStencil::Built {
    std::vector<OwnedRow> owned;
};

std::shared_ptr<const MatrixStencil> MatrixStencil::create(Mat A, DM row_dm, DM col_dm, int dim, std::string what)
{
    return create(A, row_dm, col_dm, dim, std::move(what), {});
}

std::shared_ptr<const MatrixStencil> MatrixStencil::create(Mat A, DM row_dm, DM col_dm, int dim, std::string what,
                                                           const std::vector<OutsideEntry>& outside)
{
    namespace sd = stag::detail;
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(A));
    PetscInt rdim = 0, cdim = 0;
    DECLIB_PETSC(DMGetDimension(row_dm, &rdim));
    DECLIB_PETSC(DMGetDimension(col_dm, &cdim));
    if (rdim != dim || cdim != dim) return nullptr;
    PetscInt sw = 0;
    DECLIB_PETSC(DMStagGetStencilWidth(col_dm, &sw));

    // Every local index of the columns by its global index.
    const auto cl = sd::local_layout(col_dm), rl = sd::local_layout(row_dm);
    const auto cslots = slot_map(col_dm, dim), rslots = slot_map(row_dm, dim);
    ISLocalToGlobalMapping cmap = nullptr, rmap = nullptr;
    DECLIB_PETSC(DMGetLocalToGlobalMapping(col_dm, &cmap));
    DECLIB_PETSC(DMGetLocalToGlobalMapping(row_dm, &rmap));
    const PetscInt *cg = nullptr, *rg = nullptr;
    PetscInt nc = 0, nr = 0;
    DECLIB_PETSC(ISLocalToGlobalMappingGetSize(cmap, &nc));
    DECLIB_PETSC(ISLocalToGlobalMappingGetSize(rmap, &nr));
    DECLIB_PETSC(ISLocalToGlobalMappingGetIndices(cmap, &cg));
    DECLIB_PETSC(ISLocalToGlobalMappingGetIndices(rmap, &rg));
    std::unordered_map<PetscInt, std::vector<int>> copies;
    for (PetscInt l = 0; l < nc; ++l)
        if (cg[l] >= 0) copies[cg[l]].push_back(static_cast<int>(l));

    // The owned rows: their positions and entries (column positions and weights).
    Built built;
    std::vector<OwnedRow>& owned = built.owned;
    std::unordered_map<PetscInt, std::size_t> row_of; // owned row by its global index
    bool fits = true;
    Mat B = nullptr;
    DECLIB_PETSC(MatConvert(A, MATAIJ, MAT_INITIAL_MATRIX, &B));
    PetscInt r0 = 0, r1 = 0;
    DECLIB_PETSC(MatGetOwnershipRange(B, &r0, &r1));
    for (unsigned axes = 0; axes < (1u << dim); ++axes) {
        const sd::Box box = sd::owned_cells(row_dm, axes);
        const auto sl = sd::slots_of(row_dm, dim);
        for (int c = 0; c < sd::max_components; ++c) {
            const int slot = sl.s[sd::stratum_index(axes, dim)][c];
            if (slot < 0) continue;
            for (int k = box.lo[2]; k < box.hi[2]; ++k)
                for (int j = box.lo[1]; j < box.hi[1]; ++j)
                    for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                        const int local = rl.index(i, j, k, slot);
                        if (local >= nr) continue;
                        const PetscInt g = rg[local];
                        if (g < r0 || g >= r1) continue;
                        OwnedRow row;
                        row.at.e[0] = i;
                        row.at.e[1] = j;
                        row.at.e[2] = k;
                        row.at.stratum = axes;
                        row.at.component = c;
                        PetscInt ncols = 0;
                        const PetscInt* cols = nullptr;
                        const PetscScalar* vals = nullptr;
                        DECLIB_PETSC(MatGetRow(B, g, &ncols, &cols, &vals));
                        for (PetscInt t = 0; t < ncols; ++t) {
                            if (vals[t] == Scalar(0)) continue;
                            const auto it = copies.find(cols[t]);
                            if (it == copies.end()) {
                                fits = false;
                                continue;
                            }
                            // The nearest copy of the column.
                            int best = -1, dist = std::numeric_limits<int>::max();
                            Position bp;
                            for (int l : it->second) {
                                const Position q = position_of(cl, cslots, l);
                                int d = 0;
                                for (int a = 0; a < 3; ++a) d += std::abs(q.e[a] - row.at.e[a]);
                                if (d < dist) {
                                    dist = d;
                                    best = l;
                                    bp = q;
                                }
                            }
                            int off[3] = {0, 0, 0};
                            for (int a = 0; a < 3; ++a) {
                                off[a] = bp.e[a] - row.at.e[a];
                                if (std::abs(off[a]) > sw) fits = false;
                            }
                            if (best < 0 || bp.component < 0) {
                                fits = false;
                                continue;
                            }
                            row.entries.push_back(
                                Entry{Key{bp.stratum, bp.component, off[0], off[1], off[2]}, vals[t]});
                        }
                        DECLIB_PETSC(MatRestoreRow(B, g, &ncols, &cols, &vals));
                        row_of[g] = owned.size();
                        owned.push_back(std::move(row));
                    }
        }
    }

    // The entries of natural-data columns, sent to the owners of their rows
    // with the columns' positions (unwrapped there along periodic axes).
    int size = 1;
    MPI_Comm_size(comm, &size);
    int any = outside.empty() ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, comm);
    if (any) {
        const PetscInt* ranges = nullptr;
        DECLIB_PETSC(MatGetOwnershipRanges(B, &ranges));
        std::vector<std::vector<long long>> send(static_cast<std::size_t>(size));
        std::vector<std::vector<double>> sendw(static_cast<std::size_t>(size));
        for (const OutsideEntry& e : outside) {
            if (e.weight == Scalar(0)) continue;
            const Position q = position_of(cl, cslots, e.column);
            if (q.component < 0 || e.row < ranges[0] || e.row >= ranges[size]) {
                fits = false;
                continue;
            }
            const auto owner =
                static_cast<std::size_t>(std::upper_bound(ranges, ranges + size + 1, e.row) - ranges - 1);
            send[owner].insert(send[owner].end(), {static_cast<long long>(e.row), static_cast<long long>(q.stratum),
                                                   q.component, q.e[0], q.e[1], q.e[2]});
            sendw[owner].push_back(static_cast<double>(e.weight));
        }
        std::vector<int> scount(static_cast<std::size_t>(size)), rcount(static_cast<std::size_t>(size));
        for (int r = 0; r < size; ++r) scount[static_cast<std::size_t>(r)] = static_cast<int>(sendw[static_cast<std::size_t>(r)].size());
        MPI_Alltoall(scount.data(), 1, MPI_INT, rcount.data(), 1, MPI_INT, comm);
        std::vector<int> sd6(static_cast<std::size_t>(size)), rd6(static_cast<std::size_t>(size)),
            sc6(static_cast<std::size_t>(size)), rc6(static_cast<std::size_t>(size)), sd1(static_cast<std::size_t>(size)),
            rd1(static_cast<std::size_t>(size));
        std::vector<long long> sbuf;
        std::vector<double> swbuf;
        int rtotal = 0;
        for (int r = 0; r < size; ++r) {
            const auto ri = static_cast<std::size_t>(r);
            sd1[ri] = static_cast<int>(swbuf.size());
            sd6[ri] = static_cast<int>(sbuf.size());
            sc6[ri] = 6 * scount[ri];
            sbuf.insert(sbuf.end(), send[ri].begin(), send[ri].end());
            swbuf.insert(swbuf.end(), sendw[ri].begin(), sendw[ri].end());
            rd1[ri] = rtotal;
            rd6[ri] = 6 * rtotal;
            rc6[ri] = 6 * rcount[ri];
            rtotal += rcount[ri];
        }
        std::vector<long long> rbuf(static_cast<std::size_t>(6 * rtotal));
        std::vector<double> rwbuf(static_cast<std::size_t>(rtotal));
        MPI_Alltoallv(sbuf.data(), sc6.data(), sd6.data(), MPI_LONG_LONG, rbuf.data(), rc6.data(), rd6.data(),
                      MPI_LONG_LONG, comm);
        MPI_Alltoallv(swbuf.data(), scount.data(), sd1.data(), MPI_DOUBLE, rwbuf.data(), rcount.data(), rd1.data(),
                      MPI_DOUBLE, comm);
        PetscInt N[3] = {1, 1, 1};
        DMBoundaryType bt[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
        DECLIB_PETSC(DMStagGetGlobalSizes(col_dm, &N[0], &N[1], &N[2]));
        DECLIB_PETSC(DMStagGetBoundaryTypes(col_dm, &bt[0], &bt[1], &bt[2]));
        for (int t = 0; t < rtotal; ++t) {
            const long long* v = &rbuf[static_cast<std::size_t>(6 * t)];
            const auto it = row_of.find(static_cast<PetscInt>(v[0]));
            if (it == row_of.end()) {
                fits = false;
                continue;
            }
            OwnedRow& row = owned[it->second];
            int off[3] = {0, 0, 0};
            for (int a = 0; a < 3; ++a) {
                off[a] = static_cast<int>(v[3 + a]) - row.at.e[a];
                if (a < dim && bt[a] == DM_BOUNDARY_PERIODIC) {
                    const int n = static_cast<int>(N[a]);
                    while (2 * off[a] > n) off[a] -= n;
                    while (2 * off[a] < -n) off[a] += n;
                }
                if (std::abs(off[a]) > sw) fits = false;
            }
            row.entries.push_back(Entry{Key{static_cast<unsigned>(v[1]), static_cast<int>(v[2]), off[0], off[1], off[2]},
                                        static_cast<Scalar>(rwbuf[static_cast<std::size_t>(t)]), true});
        }
    }
    DECLIB_PETSC(MatDestroy(&B));
    DECLIB_PETSC(ISLocalToGlobalMappingRestoreIndices(cmap, &cg));
    DECLIB_PETSC(ISLocalToGlobalMappingRestoreIndices(rmap, &rg));
    int ok = fits ? 1 : 0, all = 0;
    MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_MIN, comm);
    if (!all) return nullptr;
    return build(built, row_dm, dim, comm, std::move(what));
}

std::shared_ptr<const MatrixStencil> MatrixStencil::create_local(const std::vector<LocalRow>& rows, DM row_dm,
                                                                 DM col_dm, int dim, std::string what)
{
    namespace sd = stag::detail;
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(row_dm));
    PetscInt rdim = 0, cdim = 0;
    DECLIB_PETSC(DMGetDimension(row_dm, &rdim));
    DECLIB_PETSC(DMGetDimension(col_dm, &cdim));
    if (rdim != dim || cdim != dim) return nullptr;
    PetscInt sw = 0;
    DECLIB_PETSC(DMStagGetStencilWidth(col_dm, &sw));
    const auto cl = sd::local_layout(col_dm);
    const auto cslots = slot_map(col_dm, dim);
    PetscInt N[3] = {1, 1, 1};
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetGlobalSizes(col_dm, &N[0], &N[1], &N[2]));
    DECLIB_PETSC(DMStagGetBoundaryTypes(col_dm, &bt[0], &bt[1], &bt[2]));
    // Whether a position lies beyond a wall: its value there is natural data.
    const auto outside = [&](const Position& q) {
        for (int a = 0; a < dim; ++a) {
            const PetscInt last = (q.stratum >> a) & 1u ? N[a] - 1 : N[a];
            if (bt[a] != DM_BOUNDARY_PERIODIC && (q.e[a] < 0 || q.e[a] > last)) return true;
        }
        return false;
    };
    Built built;
    bool fits = true;
    for (const LocalRow& r : rows) {
        OwnedRow row;
        for (int a = 0; a < 3; ++a) row.at.e[a] = r.element[a];
        row.at.stratum = r.stratum;
        row.at.component = r.component;
        for (const LocalEntry& e : r.entries) {
            if (e.weight == Scalar(0)) continue;
            const Position q = position_of(cl, cslots, e.column);
            if (q.component < 0) {
                fits = false;
                continue;
            }
            int off[3] = {0, 0, 0};
            for (int a = 0; a < 3; ++a) {
                off[a] = q.e[a] - r.element[a];
                if (std::abs(off[a]) > sw) fits = false;
            }
            row.entries.push_back(
                Entry{Key{q.stratum, q.component, off[0], off[1], off[2]}, e.weight, outside(q)});
        }
        built.owned.push_back(std::move(row));
    }
    int ok = fits ? 1 : 0, all = 0;
    MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_MIN, comm);
    if (!all) return nullptr;
    return build(built, row_dm, dim, comm, std::move(what));
}

std::shared_ptr<const MatrixStencil> MatrixStencil::build(Built& built, DM row_dm, int dim, MPI_Comm comm,
                                                          std::string what)
{
    namespace sd = stag::detail;
    const std::vector<OwnedRow>& owned = built.owned;
    // The terms of every row kind, the same on every rank.
    std::map<RowKey, std::map<Key, int>> terms;
    {
        std::vector<int> mine;
        for (const auto& r : owned)
            for (const auto& e : r.entries) {
                const auto& [s, c, o0, o1, o2] = e.key;
                mine.insert(mine.end(), {static_cast<int>(r.at.stratum), r.at.component, static_cast<int>(s), c,
                                         o0, o1, o2, e.data ? 1 : 0});
            }
        int size = 0;
        MPI_Comm_size(comm, &size);
        int n = static_cast<int>(mine.size());
        std::vector<int> counts(static_cast<std::size_t>(size)), displs(static_cast<std::size_t>(size), 0);
        MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
        for (int r = 1; r < size; ++r)
            displs[static_cast<std::size_t>(r)] = displs[static_cast<std::size_t>(r - 1)] + counts[static_cast<std::size_t>(r - 1)];
        std::vector<int> every(static_cast<std::size_t>(displs.back() + counts.back()));
        MPI_Allgatherv(mine.data(), n, MPI_INT, every.data(), counts.data(), displs.data(), MPI_INT, comm);
        for (std::size_t t = 0; t + 8 <= every.size(); t += 8)
            terms[RowKey{static_cast<unsigned>(every[t]), every[t + 1]}][Key{static_cast<unsigned>(every[t + 2]),
                                                                             every[t + 3], every[t + 4], every[t + 5],
                                                                             every[t + 6]}] |= every[t + 7];
    }
    // Every row kind of the row DM has a row (without terms it writes zero).
    for (unsigned axes = 0; axes < (1u << dim); ++axes) {
        const auto sl = sd::slots_of(row_dm, dim);
        for (int c = 0; c < sd::max_components; ++c)
            if (sl.s[sd::stratum_index(axes, dim)][c] >= 0) terms[RowKey{axes, c}];
    }

    // The range of each weight over the rows: constant or a coefficient.
    std::vector<RowKey> kinds;
    std::vector<Key> keys;
    std::vector<double> lo, hi;
    std::map<std::pair<RowKey, Key>, std::size_t> index;
    for (const auto& [rk, ks] : terms)
        for (const auto& [k, unused] : ks) {
            (void)unused;
            index[{rk, k}] = keys.size();
            kinds.push_back(rk);
            keys.push_back(k);
            lo.push_back(std::numeric_limits<double>::max());
            hi.push_back(-std::numeric_limits<double>::max());
        }
    std::map<RowKey, std::vector<std::size_t>> of_kind;
    for (std::size_t t = 0; t < keys.size(); ++t) of_kind[kinds[t]].push_back(t);
    std::vector<double> value(keys.size(), 0);
    for (const auto& r : owned) {
        const RowKey rk{r.at.stratum, r.at.component};
        for (std::size_t t : of_kind[rk]) value[t] = 0;
        for (const auto& e : r.entries) value[index.at({rk, e.key})] += static_cast<double>(e.v);
        for (std::size_t t : of_kind[rk]) {
            lo[t] = std::min(lo[t], value[t]);
            hi[t] = std::max(hi[t], value[t]);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, lo.data(), static_cast<int>(lo.size()), MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(MPI_IN_PLACE, hi.data(), static_cast<int>(hi.size()), MPI_DOUBLE, MPI_MAX, comm);

    auto out = std::shared_ptr<MatrixStencil>(new MatrixStencil());
    out->what_ = std::move(what);
    // Components of the coefficient field per stratum dimension.
    PetscInt dof[4] = {0, 0, 0, 0};
    std::map<RowKey, int> next;
    std::vector<int> slot_of(keys.size(), -1);
    for (std::size_t t = 0; t < keys.size(); ++t) {
        const double scale = std::max(std::abs(lo[t]), std::abs(hi[t]));
        if (lo[t] > hi[t]) continue; // no rows of this kind anywhere
        if (hi[t] - lo[t] <= 1e-14 * scale) continue;
        // Row kinds of one stratum share the components of its dimension.
        const unsigned s = kinds[t].first;
        int& n = next[RowKey{s, 0}];
        slot_of[t] = n++;
        const int d = __builtin_popcount(s);
        dof[d] = std::max<PetscInt>(dof[d], n);
    }
    for (const auto& [rk, ks] : terms) {
        Row row;
        row.stratum = rk.first;
        row.component = rk.second;
        for (const auto& [k, data] : ks) {
            const std::size_t t = index.at({rk, k});
            Term term;
            term.data = data != 0;
            term.stratum = std::get<0>(k);
            term.component = std::get<1>(k);
            term.offset = Offset{std::get<2>(k), std::get<3>(k), std::get<4>(k)};
            term.slot = slot_of[t];
            term.constant = lo[t] <= hi[t] ? static_cast<Scalar>(lo[t]) : Scalar(0);
            if (term.slot < 0 && term.constant == Scalar(0)) continue;
            row.terms.push_back(term);
        }
        out->rows_.push_back(std::move(row));
    }
    if (dof[0] + dof[1] + dof[2] + dof[3] == 0) return out;

    // The coefficient fields: the weights that vary, at the owned rows, then
    // their ghost values.
    const PetscInt most = *std::max_element(dof, dof + 4);
    const int nfields = static_cast<int>((most + per_field - 1) / per_field);
    std::vector<Vec> locals;
    std::vector<PetscScalar*> kv;
    std::vector<sd::LocalLayout> kl;
    std::vector<sd::Slots> kslots;
    for (int f = 0; f < nfields; ++f) {
        PetscInt fd[4];
        for (int d = 0; d < 4; ++d)
            fd[d] = std::clamp<PetscInt>(dof[d] - static_cast<PetscInt>(f) * per_field, 0, per_field);
        DM cdm = nullptr;
        DECLIB_PETSC(DMStagCreateCompatibleDMStag(row_dm, fd[0], fd[1], fd[2], fd[3], &cdm));
        DECLIB_PETSC(DMSetUp(cdm));
        Vec local = nullptr;
        DECLIB_PETSC(DMCreateLocalVector(cdm, &local));
        DECLIB_PETSC(VecSet(local, 0));
        out->coef_dm_.push_back(cdm);
        locals.push_back(local);
        kl.push_back(sd::local_layout(cdm));
        kslots.push_back(sd::slots_of(cdm, dim));
        kv.push_back(nullptr);
        DECLIB_PETSC(VecGetArray(local, &kv.back()));
    }
    for (const auto& r : owned) {
        const RowKey rk{r.at.stratum, r.at.component};
        for (std::size_t t : of_kind[rk]) value[t] = 0;
        for (const auto& e : r.entries) value[index.at({rk, e.key})] += static_cast<double>(e.v);
        for (std::size_t t : of_kind[rk])
            if (slot_of[t] >= 0) {
                const auto f = static_cast<std::size_t>(slot_of[t] / per_field);
                const int s = kslots[f].s[sd::stratum_index(r.at.stratum, dim)][slot_of[t] % per_field];
                kv[f][kl[f].index(r.at.e[0], r.at.e[1], r.at.e[2], s)] = static_cast<PetscScalar>(value[t]);
            }
    }
    for (int f = 0; f < nfields; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        DECLIB_PETSC(VecRestoreArray(locals[fi], &kv[fi]));
        Vec global = nullptr;
        DECLIB_PETSC(DMCreateGlobalVector(out->coef_dm_[fi], &global));
        DECLIB_PETSC(DMLocalToGlobal(out->coef_dm_[fi], locals[fi], INSERT_VALUES, global));
        DECLIB_PETSC(DMGlobalToLocal(out->coef_dm_[fi], global, INSERT_VALUES, locals[fi]));
        DECLIB_PETSC(VecDestroy(&global));
        out->coef_.push_back(locals[fi]);
    }
    return out;
}

MatrixStencil::~MatrixStencil()
{
    for (Vec& v : coef_) VecDestroy(&v);
    for (DM& d : coef_dm_) DMDestroy(&d);
}

Ref MatrixStencil::weight(Program& p, const Row& r, const Term& t) const
{
    if (t.slot < 0) return p.constant(t.constant);
    const auto k = static_cast<std::size_t>(t.slot / per_field);
    const int f = p.add_coefficient(coef_[k], coef_dm_[k], true, what_);
    return p.read(f, r.stratum, t.slot % per_field);
}

Ref MatrixStencil::weight_at(Program& p, const Row& r, unsigned stratum, int component, const Offset& o) const
{
    for (const auto& t : r.terms)
        if (t.stratum == stratum && t.component == component && t.offset == o) return weight(p, r, t);
    return p.constant(0);
}

const MatrixStencil::Row* MatrixStencil::row(unsigned stratum, int component) const
{
    for (const auto& r : rows_)
        if (r.stratum == stratum && r.component == component) return &r;
    return nullptr;
}

Ref MatrixStencil::sum(Program& p, const Row& r, int guard_field, const std::function<Ref(const Term&)>& value) const
{
    Ref acc = -1;
    for (const auto& t : r.terms) {
        Ref e = p.multiply(weight(p, r, t), value(t));
        if (t.offset != Offset{0, 0, 0} && !t.data) e = p.guard(e, guard_field, t.stratum, t.offset);
        acc = acc < 0 ? e : p.add(acc, e);
    }
    return acc;
}

bool MatrixStencil::lower(const std::shared_ptr<const MatrixStencil>& rows, NodeBuilder& b)
{
    return rows ? rows->lower(b) : b.refuse("a row of its matrix reaches beyond the ghost layers");
}

bool MatrixStencil::lower(NodeBuilder& b) const
{
    if (b.inputs() != 1) return false;
    Program& p = b.program();
    const int x = b.input(0);
    for (const auto& r : rows_) {
        const Ref v = sum(p, r, x, [&](const Term& t) { return p.read(x, t.stratum, t.component, t.offset); });
        b.assign(r.stratum, r.component, v < 0 ? p.constant(0) : v);
    }
    return true;
}

} // namespace declib::ir

#include "ir/num.hpp"

namespace declib::ir {
thread_local Program* Num::prog = nullptr;
} // namespace declib::ir
