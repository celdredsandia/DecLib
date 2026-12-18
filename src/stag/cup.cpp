// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/cup.hpp"

#include <algorithm>
#include <bit>
#include <map>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include "stag/stencil.hpp"
#include "forms/boundary_writer.hpp"
#include "stag/boundary.hpp"
#include "forms/boundary_space_data.hpp"
#include "ir/builder.hpp"

namespace declib::detail {

namespace {

// Sign of dx^A ^ dx^B = sign dx^(A|B) for disjoint A, B.
int shuffle_sign(unsigned A, unsigned B)
{
    int inv = 0;
    for (int b = 0; b < 32; ++b)
        if ((B >> b) & 1u) inv += std::popcount(A >> (b + 1));
    return inv % 2 == 0 ? 1 : -1;
}

unsigned storage_of(unsigned F, Complex complex, int n) { return complex == Complex::Primal ? F : stag::complement(F, n); }

} // namespace

CupKernel::CupKernel(int ncomp_out, std::vector<CupRow> rows, DM adm, DM bdm, DM cdm, std::vector<CupRow> boundary_rows,
                     bool boundary_reads_a, bool boundary_reads_b, bool boundary_always)
    : ncomp_(ncomp_out), rows_(std::move(rows)), brows_(std::move(boundary_rows)), adm_(adm), bdm_(bdm), cdm_(cdm),
      al_(stag::detail::local_layout(adm)), bl_(stag::detail::local_layout(bdm)), cl_(stag::detail::local_layout(cdm)),
      breads_a_(boundary_reads_a), breads_b_(boundary_reads_b), balways_(boundary_always)
{
    // Kokkos starts with the first PETSc Kokkos object; make sure it is up.
    DECLIB_PETSC(PetscKokkosInitializeCheck());
    for (auto* rs : {&rows_, &brows_})
        for (auto& r : *rs) {
            r.dterms = Kokkos::View<CupTerm*, MemSpace>("declib::cup_terms", r.terms.size());
            auto h = Kokkos::create_mirror_view(r.dterms);
            for (std::size_t t = 0; t < r.terms.size(); ++t) h(t) = r.terms[t];
            Kokkos::deep_copy(r.dterms, h);
        }

    // Which arguments the terms read outside the domain: per axis, the cells
    // a term reads from a row's box (within its bounds) form an interval;
    // it leaves the domain on a non-periodic axis past the last index of
    // the stratum of the slot it reads.
    PetscInt dim = 0;
    DECLIB_PETSC(DMGetDimension(cdm_, &dim));
    const int n = static_cast<int>(dim);
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    PetscInt N[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetBoundaryTypes(cdm_, &bt[0], &bt[1], &bt[2]));
    DECLIB_PETSC(DMStagGetGlobalSizes(cdm_, &N[0], &N[1], &N[2]));
    auto axes_of_slots = [&](DM dm) {
        // The storage axes of the stratum of every slot.
        std::vector<int> axes(64, -1);
        const auto sl = stag::detail::slots_of(dm, n);
        for (unsigned m = 0; m < (1u << n); ++m)
            for (int c = 0; c < stag::detail::max_components; ++c) {
                const int s = sl.s[stag::detail::stratum_index(m, n)][c];
                if (s < 0) continue;
                if (s >= static_cast<int>(axes.size())) axes.resize(static_cast<std::size_t>(s) + 1, -1);
                axes[static_cast<std::size_t>(s)] = static_cast<int>(m);
            }
        return axes;
    };
    const auto aax = axes_of_slots(adm_), bax = axes_of_slots(bdm_);
    auto leaves = [&](const CupRow& r, const CupTerm& T, int slot, const int* off, const std::vector<int>& ax) {
        const unsigned st = static_cast<unsigned>(ax[static_cast<std::size_t>(slot)]);
        int lo[3], hi[3];
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::max(r.box.lo[a], T.lo[a]);
            hi[a] = std::min(r.box.hi[a] - 1, T.hi[a]);
            if (lo[a] > hi[a]) return false; // the term reads nothing from this box
        }
        for (int a = 0; a < n; ++a) {
            if (bt[a] == DM_BOUNDARY_PERIODIC) continue;
            const int last = static_cast<int>(N[a]) - 1 + (((st >> a) & 1u) ? 0 : 1);
            if (lo[a] + off[a] < 0 || hi[a] + off[a] > last) return true;
        }
        return false;
    };
    int out[2] = {0, 0};
    for (const auto* rs : {&rows_, &brows_})
        for (const auto& r : *rs) {
            if (r.box.size() == 0) continue;
            for (const auto& T : r.terms) {
                out[0] |= leaves(r, T, T.a_slot, T.a_off, aax) ? 1 : 0;
                out[1] |= leaves(r, T, T.b_slot, T.b_off, bax) ? 1 : 0;
            }
        }
    DECLIB_PETSC(MPI_Allreduce(MPI_IN_PLACE, out, 2, MPI_INT, MPI_MAX, PetscObjectComm(reinterpret_cast<PetscObject>(cdm_))));
    outside_a_ = out[0] != 0;
    outside_b_ = out[1] != 0;
}

void CupKernel::run(const std::vector<CupRow>& rows, Vec aloc, Vec bloc, Vec cloc) const
{
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    ConstView av, bv;
    View cv;
    DECLIB_PETSC(VecGetKokkosView(aloc, &av));
    DECLIB_PETSC(VecGetKokkosView(bloc, &bv));
    DECLIB_PETSC(VecGetKokkosView(cloc, &cv));
    const auto al = al_, bl = bl_, cl = cl_;
    const int nc = ncomp_;
    for (const auto& r : rows) {
        const auto& box = r.box;
        if (box.size() == 0) continue;
        // Rows on extended boundary cells start at index -1; some Kokkos
        // versions reject negative bounds, so iterate from zero and shift.
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy(
            {0, 0, 0}, {box.hi[0] - box.lo[0], box.hi[1] - box.lo[1], box.hi[2] - box.lo[2]});
        const int s0 = box.lo[0], s1 = box.lo[1], s2 = box.lo[2];
        const auto terms = r.dterms;
        const int nt = static_cast<int>(r.terms.size());
        struct Slots {
            int s[stag::detail::max_components];
        } os;
        for (int q = 0; q < stag::detail::max_components; ++q) os.s[q] = r.out_slot[q];
        Kokkos::parallel_for(
            "declib::cup", policy, KOKKOS_LAMBDA(int i0, int j0, int k0) {
                const int i = i0 + s0, j = j0 + s1, k = k0 + s2;
                Scalar acc[stag::detail::max_components] = {};
                for (int t = 0; t < nt; ++t) {
                    const CupTerm& T = terms(t);
                    if (!T.active(i, j, k)) continue;
                    acc[T.out] += T.coef * av(al.index(i + T.a_off[0], j + T.a_off[1], k + T.a_off[2], T.a_slot)) *
                                  bv(bl.index(i + T.b_off[0], j + T.b_off[1], k + T.b_off[2], T.b_slot));
                }
                for (int q = 0; q < nc; ++q) cv(cl.index(i, j, k, os.s[q])) = acc[q];
            });
    }
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosView(aloc, &av));
    DECLIB_PETSC(VecRestoreKokkosView(bloc, &bv));
    DECLIB_PETSC(VecRestoreKokkosView(cloc, &cv));
}

void CupKernel::apply(const Form& a, const Form& b, Form& c) const
{
    Vec aloc = a.local_vec();
    Vec bloc = b.local_vec();
    // Both passes read the arguments before anything is written to c, which
    // may be one of them.
    Vec cloc, bnd = nullptr;
    DECLIB_PETSC(DMGetLocalVector(cdm_, &cloc));
    DECLIB_PETSC(VecSet(cloc, 0));
    run(rows_, aloc, bloc, cloc);
    const bool boundary = !brows_.empty() && (balways_ || (breads_a_ && a.has_boundary_values()) ||
                                              (breads_b_ && b.has_boundary_values()));
    if (boundary) {
        DECLIB_PETSC(DMGetLocalVector(cdm_, &bnd));
        DECLIB_PETSC(VecSet(bnd, 0));
        run(brows_, aloc, bloc, bnd);
    }
    DECLIB_PETSC(DMLocalToGlobal(cdm_, cloc, INSERT_VALUES, c.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(cdm_, &cloc));
    if (brows_.empty()) return;
    c.clear_boundary_values();
    if (!boundary) return;
    // bnd is zero except on the extended boundary cells, where c is now zero.
    DECLIB_PETSC(VecAXPY(c.local_vec(), 1, bnd));
    DECLIB_PETSC(DMRestoreLocalVector(cdm_, &bnd));
    FormBoundaryWriter::mark(c);
}

Mat CupKernel::assemble(const Form& fixed, bool fixed_is_a, MatType type) const
{
    Vec floc = fixed.local_vec();
    const PetscScalar* f;
    DECLIB_PETSC(VecGetArrayRead(floc, &f));
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    for (const auto& r : rows_) {
        const auto& box = r.box;
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i)
                    for (const auto& T : r.terms) {
                        if (!T.active(i, j, k)) continue;
                        const int ia = al_.index(i + T.a_off[0], j + T.a_off[1], k + T.a_off[2], T.a_slot);
                        const int ib = bl_.index(i + T.b_off[0], j + T.b_off[1], k + T.b_off[2], T.b_slot);
                        ri.push_back(cl_.index(i, j, k, r.out_slot[T.out]));
                        ci.push_back(fixed_is_a ? ib : ia);
                        v.push_back(T.coef * f[fixed_is_a ? ia : ib]);
                    }
    }
    DECLIB_PETSC(VecRestoreArrayRead(floc, &f));
    return assemble_coo_local(cdm_, fixed_is_a ? bdm_ : adm_, ri, ci, v, type);
}

void CupKernel::run_transpose(const std::vector<CupRow>& rows, Vec floc, bool fixed_is_a, Vec yloc, Vec xloc) const
{
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    ConstView fv, yv;
    View xv;
    DECLIB_PETSC(VecGetKokkosView(floc, &fv));
    DECLIB_PETSC(VecGetKokkosView(yloc, &yv));
    DECLIB_PETSC(VecGetKokkosView(xloc, &xv));
    const auto al = al_, bl = bl_, cl = cl_;
    const bool fa = fixed_is_a;
    for (const auto& r : rows) {
        const auto& box = r.box;
        if (box.size() == 0) continue;
        // Rows on extended boundary cells start at index -1; some Kokkos
        // versions reject negative bounds, so iterate from zero and shift.
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy(
            {0, 0, 0}, {box.hi[0] - box.lo[0], box.hi[1] - box.lo[1], box.hi[2] - box.lo[2]});
        const int s0 = box.lo[0], s1 = box.lo[1], s2 = box.lo[2];
        const auto terms = r.dterms;
        const int nt = static_cast<int>(r.terms.size());
        struct Slots {
            int s[stag::detail::max_components];
        } os;
        for (int q = 0; q < stag::detail::max_components; ++q) os.s[q] = r.out_slot[q];
        Kokkos::parallel_for(
            "declib::cup_transpose", policy, KOKKOS_LAMBDA(int i0, int j0, int k0) {
                const int i = i0 + s0, j = j0 + s1, k = k0 + s2;
                for (int t = 0; t < nt; ++t) {
                    const CupTerm& T = terms(t);
                    if (!T.active(i, j, k)) continue;
                    const int ia = al.index(i + T.a_off[0], j + T.a_off[1], k + T.a_off[2], T.a_slot);
                    const int ib = bl.index(i + T.b_off[0], j + T.b_off[1], k + T.b_off[2], T.b_slot);
                    const Scalar yc = yv(cl.index(i, j, k, os.s[T.out]));
                    if (fa)
                        Kokkos::atomic_add(&xv(ib), T.coef * fv(ia) * yc);
                    else
                        Kokkos::atomic_add(&xv(ia), T.coef * fv(ib) * yc);
                }
            });
    }
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosView(floc, &fv));
    DECLIB_PETSC(VecRestoreKokkosView(yloc, &yv));
    DECLIB_PETSC(VecRestoreKokkosView(xloc, &xv));
}

void CupKernel::apply_transpose(const Form& fixed, bool fixed_is_a, const Form& y, Form& x) const
{
    DM xdm = fixed_is_a ? bdm_ : adm_;
    Vec floc = fixed.local_vec();
    Vec xloc;
    DECLIB_PETSC(DMGetLocalVector(xdm, &xloc));
    DECLIB_PETSC(VecSet(xloc, 0));
    // apply() writes natural data of the result when the boundary rows run:
    // always, or for data of the free argument (the transpose is that of the
    // map on arguments with data), or of the fixed one. It derives the
    // corner cells from the faces and owned values (FormBoundaryWriter::mark()),
    // so the covector reaches the rows through the transpose of that fill.
    const bool reads_free = fixed_is_a ? breads_b_ : breads_a_;
    const bool reads_fixed = fixed_is_a ? breads_a_ : breads_b_;
    const bool writes = !brows_.empty() && (balways_ || reads_free || (reads_fixed && fixed.has_boundary_values()));
    if (writes && y.has_boundary_values()) {
        Vec yloc;
        DECLIB_PETSC(DMGetLocalVector(cdm_, &yloc));
        written_data_covector(y, yloc);
        run_transpose(rows_, floc, fixed_is_a, yloc, xloc);
        run_transpose(brows_, floc, fixed_is_a, yloc, xloc);
        DECLIB_PETSC(DMRestoreLocalVector(cdm_, &yloc));
    } else {
        run_transpose(rows_, floc, fixed_is_a, y.local_vec(), xloc);
    }
    DECLIB_PETSC(VecSet(x.global_vec(), 0));
    DECLIB_PETSC(DMLocalToGlobal(xdm, xloc, ADD_VALUES, x.global_vec()));
    if (reads_outside(!fixed_is_a)) {
        // What the cells outside the domain of x received: the data part.
        x.clear_exterior_values();
        Vec xl = x.local_vec();
        stag::detail::outside_scale(xdm, xl, 0);
        stag::detail::outside_axpy(xdm, xl, 1, xloc);
        FormBoundaryWriter::mark_covector(x);
    } else {
        x.clear_data();
    }
    DECLIB_PETSC(DMRestoreLocalVector(xdm, &xloc));
}

namespace {

// Global cell counts and periodicity of the topology of `dm`.
struct GridInfo {
    int n = 0;
    int N[3] = {1, 1, 1};
    bool periodic[3] = {true, true, true};
};

GridInfo grid_info(DM dm, int n)
{
    GridInfo g;
    g.n = n;
    PetscInt N[3] = {1, 1, 1};
    DMBoundaryType bt[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
    DECLIB_PETSC(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
    for (int a = 0; a < n; ++a) {
        g.N[a] = static_cast<int>(N[a]);
        g.periodic[a] = bt[a] == DM_BOUNDARY_PERIODIC;
    }
    return g;
}

// The extended dual boundary cells on side `high` of the face normal to
// `nb` that are paired with owned primal cells spanning `primal_axes`
// (nb not among them): the primal cells in the face plane, moved one layer
// out on the low side.
stag::detail::Box face_sites(DM dm, const GridInfo& g, unsigned primal_axes, int nb, bool high)
{
    auto box = stag::detail::owned_cells(dm, primal_axes);
    const int plane = high ? g.N[nb] : 0;
    if (plane < box.lo[nb] || plane >= box.hi[nb]) {
        box.hi[nb] = box.lo[nb]; // empty
        return box;
    }
    box.lo[nb] = high ? plane : -1;
    box.hi[nb] = box.lo[nb] + 1;
    return box;
}

// The cup product terms of one output cell spanning S (cells of the
// complex `host`) and one split A | B = S: the offsets of the face of a
// (spanning A) and of b (spanning B), and the weight of the term.
struct CupSplit {
    unsigned A, B;
    int a_off[3], b_off[3];
    Scalar weight;
};

std::vector<CupSplit> cup_splits(unsigned S, int k, int n, Complex host, bool symmetrized)
{
    const int lo = host == Complex::Primal ? 0 : -1;
    const int hi = lo + 1;
    std::vector<CupSplit> out;
    for (unsigned A = 0; A < (1u << n); ++A) {
        if ((A & ~S) || std::popcount(A) != k) continue;
        const unsigned B = S & ~A;
        const int sgn = shuffle_sign(A, B);
        // Plain: a on the face spanning A at the low end of B, b on the face
        // spanning B at the high end of A. Symmetrized adds the opposite
        // corners.
        const int nvar = symmetrized ? 2 : 1;
        for (int var = 0; var < nvar; ++var) {
            CupSplit c{A, B, {0, 0, 0}, {0, 0, 0}, Scalar(sgn) / Scalar(nvar)};
            const int aoff = var == 0 ? lo : hi;
            const int boff = var == 0 ? hi : lo;
            for (int ax = 0; ax < n; ++ax) {
                if ((B >> ax) & 1u) c.a_off[ax] = aoff;
                if ((A >> ax) & 1u) c.b_off[ax] = boff;
            }
            out.push_back(c);
        }
    }
    return out;
}

// Inclusive index range along `ax` of the cells stored on the stratum
// `storage` inside the domain.
int last_index(const GridInfo& g, unsigned storage, int ax) { return g.N[ax] - 1 + (((storage >> ax) & 1u) ? 0 : 1); }

// Sign of the raw boundary pairing of a primal cell spanning P in the face
// normal to nb (up to the side, which cancels in ratios); see boundary_pairs.
Scalar boundary_pair_sign(unsigned P, int nb, int n)
{
    return Scalar(((std::popcount(P) % 2) ? -1 : 1) * stag::complement_sign(P, n) *
                  stag::boundary_sign(stag::complement(P, n), nb));
}

// Integral over [0, 1] of the 1D hats at the ends p and q.
Scalar hat_product(int p, int q) { return p == q ? Scalar(1) / 3 : Scalar(1) / 6; }

// One term of a Whitney product row: a~ on the cell spanning A and b~ on the
// cell spanning B, at offsets from the output cell, with weight w, active
// for output indices in [lo, hi].
struct WhitneyTerm {
    unsigned A, B;
    int a_off[3], b_off[3];
    Scalar w;
    int lo[3], hi[3];
};

// The terms of int W(a~) ^ W(b~) ^ W(delta_t) summed over the top cells Q
// of the T complex (cells of `thost`) that contain the T cell t spanning C
// (degree of a~: k). Only the axes in `axes` take part (all of them, or
// those of a face). Every axis is spanned by exactly one of the three
// forms: that form gives its cochain value, the other two their 1D hats.
std::vector<WhitneyTerm> whitney_terms(unsigned C, int k, unsigned axes, int n, Complex thost, const GridInfo& g)
{
    const int tlo = thost == Complex::Primal ? 0 : -1, thi = tlo + 1;
    const unsigned U = axes & ~C; // axes spanned by a~ or b~
    std::vector<WhitneyTerm> out;
    auto bit = [](unsigned m, int j) { return int((m >> j) & 1u); };
    for (unsigned pc = 0; pc < (1u << n); ++pc) {
        if (pc & ~U) continue; // t at the low (0) or high (1) end of Q along the axes of U
        int qoff[3] = {0, 0, 0}, lo[3], hi[3];
        for (int j = 0; j < 3; ++j) {
            lo[j] = -cup_unbounded;
            hi[j] = cup_unbounded;
            if (j >= n || !bit(U, j)) continue;
            qoff[j] = -(bit(pc, j) ? thi : tlo);
            if (!g.periodic[j]) { // Q inside the domain
                const int elo = 0, ehi = g.N[j] - (thost == Complex::Primal ? 1 : 0);
                lo[j] = elo - qoff[j];
                hi[j] = ehi - qoff[j];
            }
        }
        for (unsigned A = 0; A < (1u << n); ++A) {
            if ((A & ~U) || std::popcount(A) != k) continue;
            const unsigned B = U & ~A;
            const Scalar sgn = Scalar(shuffle_sign(A, B) * shuffle_sign(A | B, C));
            const unsigned fa = B | C, fb = A | C; // axes where a~ (b~) is a hat
            for (unsigned pa = 0; pa < (1u << n); ++pa) {
                if (pa & ~fa) continue;
                for (unsigned pb = 0; pb < (1u << n); ++pb) {
                    if (pb & ~fb) continue;
                    WhitneyTerm t{A, B, {0, 0, 0}, {0, 0, 0}, sgn, {}, {}};
                    for (int j = 0; j < n; ++j) {
                        if (!bit(axes, j)) continue;
                        if (bit(C, j))
                            t.w *= hat_product(bit(pa, j), bit(pb, j));
                        else if (bit(A, j))
                            t.w *= hat_product(bit(pb, j), bit(pc, j));
                        else
                            t.w *= hat_product(bit(pa, j), bit(pc, j));
                        t.a_off[j] = qoff[j] + (bit(A, j) ? 0 : (bit(pa, j) ? thi : tlo));
                        t.b_off[j] = qoff[j] + (bit(B, j) ? 0 : (bit(pb, j) ? thi : tlo));
                    }
                    for (int j = 0; j < 3; ++j) {
                        t.lo[j] = lo[j];
                        t.hi[j] = hi[j];
                    }
                    // Merge with an earlier term on the same cells and masks.
                    bool merged = false;
                    for (auto& u : out)
                        if (u.A == t.A && u.B == t.B && std::equal(u.a_off, u.a_off + 3, t.a_off) &&
                            std::equal(u.b_off, u.b_off + 3, t.b_off) && std::equal(u.lo, u.lo + 3, t.lo) &&
                            std::equal(u.hi, u.hi + 3, t.hi)) {
                            u.w += t.w;
                            merged = true;
                            break;
                        }
                    if (!merged) out.push_back(t);
                }
            }
        }
    }
    return out;
}

} // namespace

CupKernel make_cup_kernel(const FormSpace& a, const FormSpace& b, const FormSpace& c, bool symmetrized,
                          const std::vector<FiberTerm>& fiber, bool trace)
{
    const int n = a.manifold().dimension();
    const Complex host = a.cells().complex;
    if (b.cells().complex != host) throw TypeError("cup product: both forms must live on the same complex");
    const int k = a.type().degree, l = b.type().degree;
    const auto as = stag::detail::slots_of(a.dm(), n);
    const auto bs = stag::detail::slots_of(b.dm(), n);
    const auto cs = stag::detail::slots_of(c.dm(), n);
    const GridInfo g = grid_info(c.dm(), n);
    std::vector<CupRow> rows, brows;
    for (unsigned S = 0; S < (1u << n); ++S) {
        if (std::popcount(S) != k + l) continue;
        CupRow row;
        row.dst_axes = storage_of(S, host, n);
        row.box = stag::detail::owned_cells(c.dm(), row.dst_axes);
        const int sc = stag::detail::stratum_index(row.dst_axes, n);
        for (int q = 0; q < c.type().bundle.rank(); ++q) row.out_slot[q] = cs.s[sc][q];
        for (const auto& sp : cup_splits(S, k, n, host, symmetrized)) {
            const int sa = stag::detail::stratum_index(storage_of(sp.A, host, n), n);
            const int sb = stag::detail::stratum_index(storage_of(sp.B, host, n), n);
            for (const auto& ft : fiber) {
                CupTerm t;
                t.out = ft.out;
                t.a_slot = as.s[sa][ft.ca];
                t.b_slot = bs.s[sb][ft.cb];
                for (int ax = 0; ax < 3; ++ax) {
                    t.a_off[ax] = sp.a_off[ax];
                    t.b_off[ax] = sp.b_off[ax];
                }
                t.coef = sp.weight * ft.f;
                row.terms.push_back(t);
            }
        }
        // On the dual complex, the same formula on the extended boundary
        // cells (spanning S inside a face normal to nb, nb not in S) reads
        // only boundary data of the arguments.
        if (trace && host == Complex::Dual)
            for (int nb = 0; nb < n; ++nb) {
                if (g.periodic[nb] || ((S >> nb) & 1u)) continue;
                for (bool high : {false, true}) {
                    CupRow br = row;
                    br.box = face_sites(c.dm(), g, row.dst_axes & ~(1u << nb), nb, high);
                    br.site_axis = nb;
                    br.site_high = high;
                    brows.push_back(std::move(br));
                }
            }
        rows.push_back(std::move(row));
    }
    return CupKernel(c.type().bundle.rank(), std::move(rows), a.dm(), b.dm(), c.dm(), std::move(brows), true, true);
}

CupKernel make_adjoint_cup_kernel(const FormSpace& left, const FormSpace& right, const FormSpace& c,
                                  bool symmetrized, const std::vector<FiberTerm>& fiber, bool trace)
{
    const int n = left.manifold().dimension();
    const bool swap = left.type().orientation != Orientation::Straight;
    const FormSpace& b = swap ? right : left;   // straight
    const FormSpace& ct = swap ? left : right;  // twisted
    if (b.type().orientation != Orientation::Straight || ct.type().orientation != Orientation::Twisted)
        throw TypeError("adjoint cup product: needs one straight and one twisted form");
    const Complex host = b.cells().complex; // hosts straight forms, the cup and its test forms
    if (ct.cells().complex == host) throw TypeError("adjoint cup product: the forms must live on different complexes");
    const int k = b.type().degree, l = ct.type().degree;
    const int m = n - k - l; // degree of the straight test forms a in <a, b ^ c~> = <a cup b, c~>
    const Scalar order_sign = (swap && (k * l) % 2) ? -1 : 1;
    const auto bs = stag::detail::slots_of(b.dm(), n);
    const auto ts = stag::detail::slots_of(ct.dm(), n);
    const auto cs = stag::detail::slots_of(c.dm(), n);
    const GridInfo g = grid_info(c.dm(), n);
    if (!symmetrized)
        for (int a = 0; a < n; ++a)
            if (!g.periodic[a])
                throw TypeError("adjoint cup product: the plain variant needs periodic axes (its rows next to walls "
                                "are not consistent); use the symmetrized variant");

    // One term reading b at `boff` (slot sb) and c~ at `toff` (slot st).
    auto add_terms = [&](CupRow& row, int sb, int st, const int* boff, const int* toff, Scalar w, const int* lo,
                         const int* hi) {
        for (const auto& ft : fiber) {
            CupTerm t;
            t.out = ft.out;
            const int cl = ft.ca, cr = ft.cb; // components of the left and right arguments
            t.a_slot = swap ? ts.s[st][cl] : bs.s[sb][cl];
            t.b_slot = swap ? bs.s[sb][cr] : ts.s[st][cr];
            for (int ax = 0; ax < 3; ++ax) {
                t.a_off[ax] = swap ? toff[ax] : boff[ax];
                t.b_off[ax] = swap ? boff[ax] : toff[ax];
                t.lo[ax] = lo[ax];
                t.hi[ax] = hi[ax];
            }
            t.coef = order_sign * w * ft.f;
            row.terms.push_back(t);
        }
    };
    auto new_row = [&](unsigned storage, stag::detail::Box box) {
        CupRow row;
        row.dst_axes = storage;
        row.box = box;
        const int sc = stag::detail::stratum_index(storage, n);
        for (int q = 0; q < c.type().bundle.rank(); ++q) row.out_slot[q] = cs.s[sc][q];
        return row;
    };

    // Owned cells: the result on the twisted partner of a test cell tau
    // (spanning A) collects every cup term a(tau) b(...) on a cell sigma =
    // tau - a_off of the domain, times c~(sigma) and the ratio of pairing
    // signs.
    std::vector<CupRow> rows;
    for (unsigned A = 0; A < (1u << n); ++A) {
        if (std::popcount(A) != m) continue;
        const unsigned dst = storage_of(A, host, n);
        CupRow row = new_row(dst, stag::detail::owned_cells(c.dm(), dst));
        for (unsigned S = 0; S < (1u << n); ++S) {
            if ((A & ~S) || std::popcount(S) != m + k) continue;
            const unsigned sst = storage_of(S, host, n);
            const Scalar ratio = Scalar(stag::complement_sign(S, n) * stag::complement_sign(A, n));
            for (const auto& sp : cup_splits(S, m, n, host, symmetrized)) {
                if (sp.A != A) continue;
                int boff[3] = {0, 0, 0}, toff[3] = {0, 0, 0}, lo[3], hi[3];
                for (int ax = 0; ax < 3; ++ax) {
                    boff[ax] = sp.b_off[ax] - sp.a_off[ax];
                    toff[ax] = -sp.a_off[ax];
                    lo[ax] = -cup_unbounded;
                    hi[ax] = cup_unbounded;
                    if (ax < n && !g.periodic[ax]) {
                        lo[ax] = sp.a_off[ax];
                        hi[ax] = last_index(g, sst, ax) + sp.a_off[ax];
                    }
                }
                add_terms(row, stag::detail::stratum_index(storage_of(sp.B, host, n), n),
                          stag::detail::stratum_index(sst, n), boff, toff, sp.weight * ratio, lo, hi);
            }
        }
        rows.push_back(std::move(row));
    }

    // Extended dual boundary cells of a result on the dual complex: the same
    // construction in each face, with the boundary pairing of traces,
    // <tr a, b ^ c~>_F = <tr a cup tr b, c~>_F, reading the natural boundary
    // data of c~ on the extended cells of the face.
    std::vector<CupRow> brows;
    if (trace && host == Complex::Primal && m >= 1)
        for (int nb = 0; nb < n; ++nb) {
            if (g.periodic[nb]) continue;
            const unsigned bit = 1u << nb;
            for (bool high : {false, true})
                for (unsigned A = 0; A < (1u << n); ++A) {
                    if ((A & bit) || std::popcount(A) != m - 1) continue;
                    CupRow row = new_row(A | bit, face_sites(c.dm(), g, A, nb, high));
                    row.site_axis = nb;
                    row.site_high = high;
                    for (unsigned S = 0; S < (1u << n); ++S) {
                        if ((S & bit) || (A & ~S) || std::popcount(S) != m - 1 + k) continue;
                        const Scalar ratio = boundary_pair_sign(S, nb, n) * boundary_pair_sign(A, nb, n);
                        for (const auto& sp : cup_splits(S, m - 1, n, host, symmetrized)) {
                            if (sp.A != A) continue;
                            int boff[3] = {0, 0, 0}, toff[3] = {0, 0, 0}, lo[3], hi[3];
                            for (int ax = 0; ax < 3; ++ax) {
                                boff[ax] = sp.b_off[ax] - sp.a_off[ax];
                                toff[ax] = -sp.a_off[ax];
                                lo[ax] = -cup_unbounded;
                                hi[ax] = cup_unbounded;
                                if (ax < n && ax != nb && !g.periodic[ax]) {
                                    lo[ax] = sp.a_off[ax];
                                    hi[ax] = last_index(g, S, ax) + sp.a_off[ax];
                                }
                            }
                            // b is a primal cell in the face plane, one layer
                            // in from the extended cell on the low side.
                            if (!high) boff[nb] += 1;
                            add_terms(row, stag::detail::stratum_index(sp.B, n), stag::detail::stratum_index(S | bit, n),
                                      boff, toff, sp.weight * ratio, lo, hi);
                        }
                    }
                    brows.push_back(std::move(row));
                }
        }
    return CupKernel(c.type().bundle.rank(), std::move(rows), left.dm(), right.dm(), c.dm(), std::move(brows), swap,
                     !swap);
}

CupKernel make_whitney_cup_kernel(const FormSpace& a, const FormSpace& b, const FormSpace& c,
                                  const std::vector<FiberTerm>& fiber, bool trace)
{
    const int n = a.manifold().dimension();
    if (a.type().orientation != Orientation::Twisted || b.type().orientation != Orientation::Twisted)
        throw TypeError("Whitney cup product: both forms must be twisted");
    const Complex thost = a.cells().complex; // hosts twisted forms
    if (b.cells().complex != thost) throw TypeError("Whitney cup product: both forms must live on the same complex");
    const Complex shost = thost == Complex::Primal ? Complex::Dual : Complex::Primal;
    const int k = a.type().degree, l = b.type().degree, m = n - k - l;
    const auto as = stag::detail::slots_of(a.dm(), n);
    const auto bs = stag::detail::slots_of(b.dm(), n);
    const auto cs = stag::detail::slots_of(c.dm(), n);
    const GridInfo g = grid_info(c.dm(), n);
    const unsigned all = (1u << n) - 1u;

    auto make_row = [&](unsigned storage, stag::detail::Box box, const std::vector<WhitneyTerm>& wt, Scalar sign,
                        int nb, int nboff) {
        CupRow row;
        row.dst_axes = storage;
        row.box = box;
        if (nb >= 0) {
            row.site_axis = nb;
            row.site_high = nboff == 0;
        }
        const int sc = stag::detail::stratum_index(storage, n);
        for (int q = 0; q < c.type().bundle.rank(); ++q) row.out_slot[q] = cs.s[sc][q];
        for (const auto& w : wt) {
            const int sa = stag::detail::stratum_index(storage_of(w.A, thost, n), n);
            const int sb = stag::detail::stratum_index(storage_of(w.B, thost, n), n);
            for (const auto& ft : fiber) {
                CupTerm t;
                t.out = ft.out;
                t.a_slot = as.s[sa][ft.ca];
                t.b_slot = bs.s[sb][ft.cb];
                for (int j = 0; j < 3; ++j) {
                    t.a_off[j] = w.a_off[j];
                    t.b_off[j] = w.b_off[j];
                    t.lo[j] = w.lo[j];
                    t.hi[j] = w.hi[j];
                }
                if (nb >= 0) t.a_off[nb] = t.b_off[nb] = nboff;
                t.coef = sign * w.w * ft.f;
                row.terms.push_back(t);
            }
        }
        return row;
    };

    // The result on the S cell spanning F = C^c is paired with the T cell t
    // spanning C at the same storage and index: (a~ ^ b~)(s) = s_F tau(a~, b~, delta_t).
    std::vector<CupRow> rows;
    for (unsigned C = 0; C <= all; ++C) {
        if (std::popcount(C) != m) continue;
        const unsigned F = stag::complement(C, n);
        const unsigned dst = storage_of(F, shost, n);
        rows.push_back(make_row(dst, stag::detail::owned_cells(c.dm(), dst), whitney_terms(C, k, all, n, thost, g),
                                Scalar(stag::complement_sign(F, n)), -1, 0));
    }

    // Extended dual boundary cells of a result on the dual complex: the same
    // construction in each face, from the traces of the arguments (their
    // values on the primal cells of the face).
    std::vector<CupRow> brows;
    if (trace && shost == Complex::Dual && m >= 1) {
        // Sign: the face analogue of the pairing sign, times the graded
        // sign of pairing the result (degree k + l) with the face cell P.
        const Scalar grade = ((k + l) * (m - 1)) % 2 ? -1 : 1;
        for (int nb = 0; nb < n; ++nb) {
            if (g.periodic[nb]) continue;
            const unsigned bitnb = 1u << nb, face = all & ~bitnb;
            for (bool high : {false, true})
                for (unsigned P = 0; P <= face; ++P) {
                    if ((P & ~face) || std::popcount(P) != m - 1) continue;
                    const Scalar sign = grade * Scalar(shuffle_sign(P, face & ~P));
                    brows.push_back(make_row(P | bitnb, face_sites(c.dm(), g, P, nb, high),
                                             whitney_terms(P, k, face, n, thost, g), sign, nb, high ? 0 : 1));
                }
        }
    }
    const bool boundary = !brows.empty();
    return CupKernel(c.type().bundle.rank(), std::move(rows), a.dm(), b.dm(), c.dm(), std::move(brows), false, false,
                     boundary);
}

bool CupKernel::lower(ir::NodeBuilder& b) const
{
    if (b.inputs() != 2) return false;
    ir::Program& p = b.program();
    const int n = p.dimension();
    const int fa = b.input(0), fb = b.input(1), out = b.output();
    const ir::Field& of = b.field(out);
    PetscInt N[3] = {1, 1, 1};
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetGlobalSizes(cdm_, &N[0], &N[1], &N[2]));
    DECLIB_PETSC(DMStagGetBoundaryTypes(cdm_, &bt[0], &bt[1], &bt[2]));
    // The stratum and component of every slot of a and b.
    auto slot_map = [&](DM dm) {
        std::vector<std::pair<unsigned, int>> m;
        const auto sl = stag::detail::slots_of(dm, n);
        for (unsigned axes = 0; axes < (1u << n); ++axes)
            for (int c = 0; c < stag::detail::max_components; ++c) {
                const int s = sl.s[stag::detail::stratum_index(axes, n)][c];
                if (s < 0) continue;
                if (s >= static_cast<int>(m.size())) m.resize(static_cast<std::size_t>(s) + 1, {0u, -1});
                m[static_cast<std::size_t>(s)] = {axes, c};
            }
        return m;
    };
    const auto am = slot_map(adm_), bm = slot_map(bdm_);
    auto offset = [](const int* o) { return ir::Offset{o[0], o[1], o[2]}; };
    // A term's range, [lo, hi] along an axis, as a guard: lo = -o and
    // hi = N - h - o (o an offset, h = 0 or 1 by the stratum) is "p + o in
    // the domain of a stratum", the same for every grid size.
    auto range_guard = [&](ir::Ref e, const CupTerm& T, ir::Ref& g) {
        unsigned axes = 0, stratum = 0;
        ir::Offset off{0, 0, 0};
        for (int ax = 0; ax < 3; ++ax) {
            const bool lo = T.lo[ax] != -cup_unbounded, hi = T.hi[ax] != cup_unbounded;
            if (!lo && !hi) continue;
            if (ax >= n || bt[ax] == DM_BOUNDARY_PERIODIC || !lo || !hi) return false;
            const int h = static_cast<int>(N[ax]) + T.lo[ax] - T.hi[ax];
            if (h != 0 && h != 1) return false;
            axes |= 1u << ax;
            if (h) stratum |= 1u << ax;
            off[static_cast<std::size_t>(ax)] = -T.lo[ax];
        }
        g = axes ? p.guard(e, out, stratum, off, axes) : e;
        return true;
    };
    // The sum of a row's terms on component q (-1 if none), as run() sums them.
    auto row_value = [&](const CupRow& r, int q, ir::Ref& acc) {
        acc = -1;
        for (const auto& T : r.terms) {
            if (T.out != q) continue;
            if (T.a_slot >= static_cast<int>(am.size()) || T.b_slot >= static_cast<int>(bm.size())) return false;
            const auto [sa, ca] = am[static_cast<std::size_t>(T.a_slot)];
            const auto [sb, cb] = bm[static_cast<std::size_t>(T.b_slot)];
            if (ca < 0 || cb < 0) return false;
            ir::Ref t = p.multiply(p.multiply(p.constant(T.coef), p.read(fa, sa, ca, offset(T.a_off))),
                                   p.read(fb, sb, cb, offset(T.b_off)));
            if (!range_guard(t, T, t)) return false;
            acc = acc < 0 ? t : p.add(acc, t);
        }
        return true;
    };
    std::vector<ir::Statement> owned;
    for (const auto& r : rows_)
        for (int q = 0; q < ncomp_; ++q) {
            ir::Ref acc;
            if (!row_value(r, q, acc)) return false;
            owned.push_back(ir::Statement{out, r.dst_axes, q, {}, acc < 0 ? p.constant(0) : acc});
        }
    // Rows on extended boundary cells: the cells one layer beyond the wall
    // normal to site_axis (inside the domain along the other axes), on the
    // side of the row.
    std::map<std::pair<unsigned, int>, ir::Ref> outside;
    for (const auto& r : brows_) {
        const int nb = r.site_axis;
        if (nb < 0 || !((r.dst_axes >> nb) & 1u)) return false;
        const unsigned bit = 1u << nb, all = (1u << n) - 1u;
        ir::Offset step{0, 0, 0};
        step[static_cast<std::size_t>(nb)] = r.site_high ? -1 : 1;
        for (int q = 0; q < ncomp_; ++q) {
            ir::Ref acc;
            if (!row_value(r, q, acc)) return false;
            if (acc < 0) continue;
            acc = p.guard(p.guard(acc, out, r.dst_axes, {0, 0, 0}, all & ~bit), out, r.dst_axes, step, bit);
            ir::Ref& s = outside.try_emplace({r.dst_axes, q}, -1).first->second;
            s = s < 0 ? acc : p.add(s, acc);
        }
    }
    for (const auto& st : owned) b.assign(st.stratum, st.component, st.value);
    if (!brows_.empty()) {
        for (unsigned axes = 0; axes < (1u << n); ++axes)
            if ((of.strata >> axes) & 1u)
                for (int q = 0; q < of.ncomp; ++q) {
                    auto it = outside.find({axes, q});
                    b.assign_outside(axes, q, it == outside.end() ? p.constant(0) : it->second);
                }
        ir::DataWrite w;
        w.faces = true;
        w.always = balways_;
        if (breads_a_) w.triggers.push_back(fa);
        if (breads_b_) w.triggers.push_back(fb);
        b.set_data_write(std::move(w));
    }
    return true;
}

} // namespace declib::detail
