// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/cup.hpp"

#include <bit>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include "stag/stencil.hpp"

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

CupKernel::CupKernel(int ncomp_out, std::vector<CupRow> rows, DM adm, DM bdm, DM cdm)
    : ncomp_(ncomp_out), rows_(std::move(rows)), adm_(adm), bdm_(bdm), cdm_(cdm),
      al_(stag::detail::local_layout(adm)), bl_(stag::detail::local_layout(bdm)), cl_(stag::detail::local_layout(cdm))
{
    // Kokkos starts with the first PETSc Kokkos object; make sure it is up.
    DECLIB_PETSC(PetscKokkosInitializeCheck());
    for (auto& r : rows_) {
        r.dterms = Kokkos::View<CupTerm*, MemSpace>("declib::cup_terms", r.terms.size());
        auto h = Kokkos::create_mirror_view(r.dterms);
        for (std::size_t t = 0; t < r.terms.size(); ++t) h(t) = r.terms[t];
        Kokkos::deep_copy(r.dterms, h);
    }
}

void CupKernel::apply(const Form& a, const Form& b, Form& c) const
{
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    Vec aloc = a.local_vec();
    Vec bloc = b.local_vec();
    Vec cloc;
    DECLIB_PETSC(DMGetLocalVector(cdm_, &cloc));
    DECLIB_PETSC(VecSet(cloc, 0));
    ConstView av, bv;
    View cv;
    DECLIB_PETSC(VecGetKokkosView(aloc, &av));
    DECLIB_PETSC(VecGetKokkosView(bloc, &bv));
    DECLIB_PETSC(VecGetKokkosView(cloc, &cv));
    const auto al = al_, bl = bl_, cl = cl_;
    const int nc = ncomp_;
    for (const auto& r : rows_) {
        const auto box = stag::detail::owned_cells(cdm_, r.dst_axes);
        if (box.size() == 0) continue;
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        const auto terms = r.dterms;
        const int nt = static_cast<int>(r.terms.size());
        struct Slots {
            int s[stag::detail::max_components];
        } os;
        for (int q = 0; q < stag::detail::max_components; ++q) os.s[q] = r.out_slot[q];
        Kokkos::parallel_for(
            "declib::cup", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                Scalar acc[stag::detail::max_components] = {};
                for (int t = 0; t < nt; ++t) {
                    const CupTerm& T = terms(t);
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
    DECLIB_PETSC(DMLocalToGlobal(cdm_, cloc, INSERT_VALUES, c.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(cdm_, &cloc));
}

Mat CupKernel::assemble(const Form& fixed, bool fixed_is_a, MatType type) const
{
    Vec floc = fixed.local_vec();
    const PetscScalar* f;
    DECLIB_PETSC(VecGetArrayRead(floc, &f));
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    for (const auto& r : rows_) {
        const auto box = stag::detail::owned_cells(cdm_, r.dst_axes);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i)
                    for (const auto& T : r.terms) {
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
        const auto box = stag::detail::owned_cells(cdm_, r.dst_axes);
        if (box.size() == 0) continue;
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        const auto terms = r.dterms;
        const int nt = static_cast<int>(r.terms.size());
        struct Slots {
            int s[stag::detail::max_components];
        } os;
        for (int q = 0; q < stag::detail::max_components; ++q) os.s[q] = r.out_slot[q];
        Kokkos::parallel_for(
            "declib::cup_transpose", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                for (int t = 0; t < nt; ++t) {
                    const CupTerm& T = terms(t);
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

CupKernel make_cup_kernel(const FormSpace& a, const FormSpace& b, const FormSpace& c, bool symmetrized,
                          const std::vector<FiberTerm>& fiber)
{
    const int n = a.manifold().dimension();
    const Complex host = a.cells().complex;
    if (b.cells().complex != host) throw TypeError("cup product: both forms must live on the same complex");
    const int k = a.type().degree, l = b.type().degree;
    const auto as = stag::detail::slots_of(a.dm(), n);
    const auto bs = stag::detail::slots_of(b.dm(), n);
    const auto cs = stag::detail::slots_of(c.dm(), n);
    // Offsets of the low and high faces of a cell along an axis it spans:
    // primal cells span [i, i+1], dual cells [i-1/2, i+1/2] around index i.
    const int lo = host == Complex::Primal ? 0 : -1;
    const int hi = lo + 1;
    std::vector<CupRow> rows;
    for (unsigned S = 0; S < (1u << n); ++S) {
        if (std::popcount(S) != k + l) continue;
        CupRow row;
        row.dst_axes = storage_of(S, host, n);
        const int sc = stag::detail::stratum_index(row.dst_axes, n);
        for (int q = 0; q < c.type().bundle.rank(); ++q) row.out_slot[q] = cs.s[sc][q];
        for (unsigned A = 0; A < (1u << n); ++A) {
            if ((A & ~S) || std::popcount(A) != k) continue;
            const unsigned B = S & ~A;
            const int sgn = shuffle_sign(A, B);
            const int sa = stag::detail::stratum_index(storage_of(A, host, n), n);
            const int sb = stag::detail::stratum_index(storage_of(B, host, n), n);
            // Plain: a on the face spanning A at the low end of B, b on the
            // face spanning B at the high end of A. Symmetrized adds the
            // opposite corners.
            const int nvar = symmetrized ? 2 : 1;
            for (int var = 0; var < nvar; ++var) {
                const int aoff = var == 0 ? lo : hi;
                const int boff = var == 0 ? hi : lo;
                for (const auto& ft : fiber) {
                    CupTerm t;
                    t.out = ft.out;
                    t.a_slot = as.s[sa][ft.ca];
                    t.b_slot = bs.s[sb][ft.cb];
                    for (int ax = 0; ax < n; ++ax) {
                        if ((B >> ax) & 1u) t.a_off[ax] = aoff;
                        if ((A >> ax) & 1u) t.b_off[ax] = boff;
                    }
                    t.coef = Scalar(sgn) * ft.f / Scalar(nvar);
                    row.terms.push_back(t);
                }
            }
        }
        rows.push_back(std::move(row));
    }
    return CupKernel(c.type().bundle.rank(), std::move(rows), a.dm(), b.dm(), c.dm());
}

} // namespace declib::detail
