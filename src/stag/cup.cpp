// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/cup.hpp"

#include <bit>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include "stag/stencil.hpp"
#include "forms/boundary_writer.hpp"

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
                     bool boundary_reads_a, bool boundary_reads_b)
    : ncomp_(ncomp_out), rows_(std::move(rows)), brows_(std::move(boundary_rows)), adm_(adm), bdm_(bdm), cdm_(cdm),
      al_(stag::detail::local_layout(adm)), bl_(stag::detail::local_layout(bdm)), cl_(stag::detail::local_layout(cdm)),
      breads_a_(boundary_reads_a), breads_b_(boundary_reads_b)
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
    const bool boundary = !brows_.empty() && ((breads_a_ && a.has_boundary_values()) ||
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

void CupKernel::apply_transpose(const Form& fixed, bool fixed_is_a, const Form& y, Form& x) const
{
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    DM xdm = fixed_is_a ? bdm_ : adm_;
    Vec floc = fixed.local_vec();
    Vec yloc = y.local_vec();
    Vec xloc;
    DECLIB_PETSC(DMGetLocalVector(xdm, &xloc));
    DECLIB_PETSC(VecSet(xloc, 0));
    ConstView fv, yv;
    View xv;
    DECLIB_PETSC(VecGetKokkosView(floc, &fv));
    DECLIB_PETSC(VecGetKokkosView(yloc, &yv));
    DECLIB_PETSC(VecGetKokkosView(xloc, &xv));
    const auto al = al_, bl = bl_, cl = cl_;
    const bool fa = fixed_is_a;
    for (const auto& r : rows_) {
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
    DECLIB_PETSC(VecSet(x.global_vec(), 0));
    DECLIB_PETSC(DMLocalToGlobal(xdm, xloc, ADD_VALUES, x.global_vec()));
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

} // namespace declib::detail
