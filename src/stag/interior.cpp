// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/interior.hpp"

#include <bit>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/topology.hpp"
#include "detail/petsc.hpp"
#include "stag/cell_field.hpp"
#include "stag/stencil.hpp"

namespace declib::detail {

namespace {

using stag::detail::LocalLayout;

// Values gathered for one target cell, component and direction.
struct IxCell {
    Scalar w = 0;                // sign times |T|
    Scalar u = 0;                // velocity component u^b at T
    int nx = 0;
    int xidx[ix_max_vel] = {};   // local indices into X (-1: outside the ghosted box)
    Scalar xc[ix_max_vel] = {};  // u = sum xc * X[xidx]
    int aidx[ix_slots] = {};     // local indices into alpha (-1: outside the ghosted box)
    Scalar ainv[ix_slots] = {};  // 1 / |T + b|
    Scalar v[ix_slots] = {};     // densities alpha / |T + b|
    unsigned valid = 0;          // bit m: slot m is a full cell inside the domain
};

KOKKOS_INLINE_FUNCTION bool in_box(const LocalLayout& l, const int* idx)
{
    for (int a = 0; a < 3; ++a)
        if (idx[a] < l.g0[a] || idx[a] >= l.g0[a] + l.gn[a]) return false;
    return true;
}

KOKKOS_INLINE_FUNCTION void gather(const IxGrid& g, const IxGroup& grp, const IxDir& d, int c, int i, int j, int k,
                                   const Scalar* X, const Scalar* A, const Scalar* mx, const Scalar* ma,
                                   const Scalar* mt, IxCell& cell)
{
    cell.w = d.sign * mt[g.mtl.index(i, j, k, grp.mt_slot)];
    cell.u = 0;
    cell.nx = d.nx;
    for (int p = 0; p < d.nx; ++p) {
        const int jdx[3] = {i + d.xoff[p][0], j + d.xoff[p][1], k + d.xoff[p][2]};
        if (!in_box(g.xl, jdx)) {
            cell.xidx[p] = -1;
            cell.xc[p] = 0;
            continue;
        }
        cell.xidx[p] = g.xl.index(jdx[0], jdx[1], jdx[2], d.x_slot);
        cell.xc[p] = d.xw[p] / mx[g.mxl.index(jdx[0], jdx[1], jdx[2], d.mx_slot)];
        if (X) cell.u += cell.xc[p] * X[cell.xidx[p]];
    }
    cell.valid = 0;
    const int nb = g.N[d.b];
    for (int m = 0; m < ix_slots; ++m) {
        int jdx[3] = {i, j, k};
        jdx[d.b] += d.left_off + m - 2;
        if (!in_box(g.al, jdx)) {
            cell.aidx[m] = -1;
            cell.ainv[m] = 0;
            cell.v[m] = 0;
            continue;
        }
        cell.aidx[m] = g.al.index(jdx[0], jdx[1], jdx[2], d.a_slot[c]);
        cell.ainv[m] = Scalar(1) / ma[g.mal.index(jdx[0], jdx[1], jdx[2], d.ma_slot)];
        cell.v[m] = A ? A[cell.aidx[m]] * cell.ainv[m] : Scalar(0);
        const int jb = jdx[d.b];
        const bool full = g.periodic[d.b] || (d.alpha_dual ? (jb >= 1 && jb <= nb - 1) : (jb >= 0 && jb <= nb - 1));
        if (full) cell.valid |= 1u << m;
    }
}

// Reconstruction weights lam (over the six slots) of the density at the face
// between slots 2 and 3, upwind with respect to u.
KOKKOS_INLINE_FUNCTION void recon(int kind, Real eps, const Scalar* v, unsigned valid, Scalar u, Scalar* lam)
{
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    if (kind == ReconCentered) {
        lam[2] = lam[3] = Scalar(0.5);
        return;
    }
    const bool right = u < 0;
    // Slot of the cell at offset j from the upwind cell, counted downwind.
    auto S = [right](int j) { return right ? 3 - j : 2 + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0; };
    if (kind == ReconWeno5 && ok(-2) && ok(-1) && ok(0) && ok(1) && ok(2)) {
        // Jiang and Shu (1996).
        const Scalar a = v[S(-2)], b = v[S(-1)], c = v[S(0)], d = v[S(1)], e = v[S(2)];
        const Scalar b0 = Scalar(13) / 12 * (a - 2 * b + c) * (a - 2 * b + c) + Scalar(0.25) * (a - 4 * b + 3 * c) * (a - 4 * b + 3 * c);
        const Scalar b1 = Scalar(13) / 12 * (b - 2 * c + d) * (b - 2 * c + d) + Scalar(0.25) * (b - d) * (b - d);
        const Scalar b2 = Scalar(13) / 12 * (c - 2 * d + e) * (c - 2 * d + e) + Scalar(0.25) * (3 * c - 4 * d + e) * (3 * c - 4 * d + e);
        const Scalar a0 = Scalar(0.1) / ((eps + b0) * (eps + b0));
        const Scalar a1 = Scalar(0.6) / ((eps + b1) * (eps + b1));
        const Scalar a2 = Scalar(0.3) / ((eps + b2) * (eps + b2));
        const Scalar s = a0 + a1 + a2;
        const Scalar w0 = a0 / s, w1 = a1 / s, w2 = a2 / s;
        lam[S(-2)] = w0 * Scalar(2) / 6;
        lam[S(-1)] = w0 * Scalar(-7) / 6 + w1 * Scalar(-1) / 6;
        lam[S(0)] = w0 * Scalar(11) / 6 + w1 * Scalar(5) / 6 + w2 * Scalar(2) / 6;
        lam[S(1)] = w1 * Scalar(2) / 6 + w2 * Scalar(5) / 6;
        lam[S(2)] = w2 * Scalar(-1) / 6;
        return;
    }
    if (kind >= ReconWeno3 && ok(-1) && ok(0) && ok(1)) {
        const Scalar b = v[S(-1)], c = v[S(0)], d = v[S(1)];
        const Scalar b0 = (c - b) * (c - b);
        const Scalar b1 = (d - c) * (d - c);
        const Scalar a0 = (Scalar(1) / 3) / ((eps + b0) * (eps + b0));
        const Scalar a1 = (Scalar(2) / 3) / ((eps + b1) * (eps + b1));
        const Scalar w0 = a0 / (a0 + a1), w1 = a1 / (a0 + a1);
        lam[S(-1)] = -w0 / 2;
        lam[S(0)] = Scalar(1.5) * w0 + w1 / 2;
        lam[S(1)] = w1 / 2;
        return;
    }
    lam[S(0)] = 1;
}

stag::detail::Box owned_box(DM dm, unsigned axes) { return stag::detail::owned_cells(dm, axes); }

struct TopologyInfo {
    int N[3] = {1, 1, 1};
    int periodic[3] = {1, 1, 1};
    int width = 1;
};

template <int Dim>
bool topology_info(const declib::Topology& t, TopologyInfo& info)
{
    const auto* st = dynamic_cast<const stag::Topology<Dim>*>(&t);
    if (!st) return false;
    for (int a = 0; a < Dim; ++a) {
        info.N[a] = static_cast<int>(st->options().cells[a]);
        info.periodic[a] = st->periodic(a) ? 1 : 0;
    }
    info.width = st->stencil_width();
    return true;
}

const stag::detail::StagCellField& stag_field(const CellField& f)
{
    const auto* s = dynamic_cast<const stag::detail::StagCellField*>(&f);
    if (!s) throw TypeError("interior product: geometry is not a structured-grid geometry");
    return *s;
}

// Storage mask of the cell with form axes F on `complex`.
unsigned storage_of(unsigned F, Complex complex, int n) { return complex == Complex::Primal ? F : stag::complement(F, n); }

} // namespace

InteriorKernel::InteriorKernel(IxGrid grid, std::vector<IxGroup> groups, DM xdm, DM adm, DM tdm, Vec mx, Vec ma,
                               Vec mt)
    : grid_(grid), groups_(std::move(groups)), xdm_(xdm), adm_(adm), tdm_(tdm), mx_(mx), ma_(ma), mt_(mt)
{
}

void InteriorKernel::apply(const Form& X, const Form& alpha, Form& out) const
{
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    ConstView x, a, mx, ma, mt;
    View y;
    Vec xloc = X.local_vec();
    Vec aloc = alpha.local_vec();
    Vec yloc;
    DECLIB_PETSC(DMGetLocalVector(tdm_, &yloc));
    DECLIB_PETSC(VecSet(yloc, 0));
    DECLIB_PETSC(VecGetKokkosView(xloc, &x));
    DECLIB_PETSC(VecGetKokkosView(aloc, &a));
    DECLIB_PETSC(VecGetKokkosView(mx_, &mx));
    DECLIB_PETSC(VecGetKokkosView(ma_, &ma));
    DECLIB_PETSC(VecGetKokkosView(mt_, &mt));
    DECLIB_PETSC(VecGetKokkosView(yloc, &y));
    const IxGrid g = grid_;
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        if (box.size() == 0) continue;
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        const IxGroup gr = grp;
        Kokkos::parallel_for(
            "declib::interior_product", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                for (int c = 0; c < g.ncomp; ++c) {
                    Scalar acc = 0;
                    for (int dd = 0; dd < gr.ndir; ++dd) {
                        IxCell cell;
                        gather(g, gr, gr.dirs[dd], c, i, j, k, x.data(), a.data(), mx.data(), ma.data(), mt.data(),
                               cell);
                        Scalar lam[ix_slots];
                        recon(g.kind, g.eps, cell.v, cell.valid, cell.u, lam);
                        Scalar ah = 0;
                        for (int m = 0; m < ix_slots; ++m) ah += lam[m] * cell.v[m];
                        acc += cell.w * cell.u * ah;
                    }
                    y(g.tl.index(i, j, k, gr.out_slot[c])) = acc;
                }
            });
    }
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosView(xloc, &x));
    DECLIB_PETSC(VecRestoreKokkosView(aloc, &a));
    DECLIB_PETSC(VecRestoreKokkosView(mx_, &mx));
    DECLIB_PETSC(VecRestoreKokkosView(ma_, &ma));
    DECLIB_PETSC(VecRestoreKokkosView(mt_, &mt));
    DECLIB_PETSC(VecRestoreKokkosView(yloc, &y));
    DECLIB_PETSC(DMLocalToGlobal(tdm_, yloc, INSERT_VALUES, out.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(tdm_, &yloc));
}

namespace {

// Host access to ghosted local vectors for assembly.
struct HostArrays {
    const PetscScalar *x = nullptr, *a = nullptr, *mx = nullptr, *ma = nullptr, *mt = nullptr;
    Vec vx = nullptr, va = nullptr, vmx, vma, vmt;
    HostArrays(Vec x_, Vec a_, Vec mx_, Vec ma_, Vec mt_) : vx(x_), va(a_), vmx(mx_), vma(ma_), vmt(mt_)
    {
        if (vx) DECLIB_PETSC(VecGetArrayRead(vx, &x));
        if (va) DECLIB_PETSC(VecGetArrayRead(va, &a));
        DECLIB_PETSC(VecGetArrayRead(vmx, &mx));
        DECLIB_PETSC(VecGetArrayRead(vma, &ma));
        DECLIB_PETSC(VecGetArrayRead(vmt, &mt));
    }
    ~HostArrays()
    {
        if (vx) VecRestoreArrayRead(vx, &x);
        if (va) VecRestoreArrayRead(va, &a);
        VecRestoreArrayRead(vmx, &mx);
        VecRestoreArrayRead(vma, &ma);
        VecRestoreArrayRead(vmt, &mt);
    }
    HostArrays(const HostArrays&) = delete;
    HostArrays& operator=(const HostArrays&) = delete;
};

} // namespace

Mat InteriorKernel::assemble_in_form(const Form& X, const Form* alpha_ref, MatType type) const
{
    if (grid_.kind != ReconCentered && !alpha_ref)
        throw Error("interior product: a nonlinear reconstruction needs a reference form to linearize at");
    HostArrays h(X.local_vec(), alpha_ref ? alpha_ref->local_vec() : nullptr, mx_, ma_, mt_);
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i)
                    for (int c = 0; c < grid_.ncomp; ++c) {
                        const int row = grid_.tl.index(i, j, k, grp.out_slot[c]);
                        for (int dd = 0; dd < grp.ndir; ++dd) {
                            IxCell cell;
                            gather(grid_, grp, grp.dirs[dd], c, i, j, k, h.x, h.a, h.mx, h.ma, h.mt, cell);
                            Scalar lam[ix_slots];
                            recon(grid_.kind, grid_.eps, cell.v, cell.valid, cell.u, lam);
                            for (int m = 0; m < ix_slots; ++m) {
                                if (lam[m] == Scalar(0) || cell.aidx[m] < 0) continue;
                                ri.push_back(row);
                                ci.push_back(cell.aidx[m]);
                                v.push_back(cell.w * cell.u * lam[m] * cell.ainv[m]);
                            }
                        }
                    }
    }
    return assemble_coo_local(tdm_, adm_, ri, ci, v, type);
}

Mat InteriorKernel::assemble_in_vector(const Form& alpha, MatType type) const
{
    if (grid_.kind != ReconCentered)
        throw TypeError("interior product: only the centered reconstruction is linear in the vector field");
    HostArrays h(nullptr, alpha.local_vec(), mx_, ma_, mt_);
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i)
                    for (int c = 0; c < grid_.ncomp; ++c) {
                        const int row = grid_.tl.index(i, j, k, grp.out_slot[c]);
                        for (int dd = 0; dd < grp.ndir; ++dd) {
                            IxCell cell;
                            gather(grid_, grp, grp.dirs[dd], c, i, j, k, nullptr, h.a, h.mx, h.ma, h.mt, cell);
                            const Scalar ah = Scalar(0.5) * (cell.v[2] + cell.v[3]);
                            for (int p = 0; p < cell.nx; ++p) {
                                if (cell.xidx[p] < 0) continue;
                                ri.push_back(row);
                                ci.push_back(cell.xidx[p]);
                                v.push_back(cell.w * cell.xc[p] * ah);
                            }
                        }
                    }
    }
    return assemble_coo_local(tdm_, xdm_, ri, ci, v, type);
}

InteriorKernel make_interior_kernel(const FormSpace& xspace, const FormSpace& aspace, const FormSpace& tspace,
                                    bool flux, int kind, Real eps)
{
    const DiscreteManifold& M = aspace.manifold();
    const int n = M.dimension();
    TopologyInfo info;
    if (!topology_info<1>(M.topology(), info) && !topology_info<2>(M.topology(), info) &&
        !topology_info<3>(M.topology(), info))
        throw TypeError("interior product: needs a structured grid");
    if (xspace.type().bundle.rank() != 1) throw TypeError("interior product: the vector field must be scalar-valued");
    const int ncomp = aspace.type().bundle.rank();

    const Complex ac = aspace.cells().complex;
    const Complex xc = xspace.cells().complex;
    const int k = aspace.type().degree;
    const Geometry& geom = M.geometry();
    const auto& fx = stag_field(geom.measure(xspace.cells()));
    const auto& fa = stag_field(geom.measure(aspace.cells()));
    const auto& ft = stag_field(geom.measure(tspace.cells()));

    IxGrid g;
    g.n = n;
    g.ncomp = ncomp;
    g.kind = kind;
    g.eps = eps;
    for (int a = 0; a < 3; ++a) {
        g.N[a] = info.N[a];
        g.periodic[a] = info.periodic[a];
    }
    g.xl = stag::detail::local_layout(xspace.dm());
    g.al = stag::detail::local_layout(aspace.dm());
    g.tl = stag::detail::local_layout(tspace.dm());
    g.mxl = stag::detail::local_layout(fx.dm());
    g.mal = stag::detail::local_layout(fa.dm());
    g.mtl = stag::detail::local_layout(ft.dm());
    const auto xs = stag::detail::slots_of(xspace.dm(), n);
    const auto as = stag::detail::slots_of(aspace.dm(), n);
    const auto ts = stag::detail::slots_of(tspace.dm(), n);
    const auto mxs = stag::detail::slots_of(fx.dm(), n);
    const auto mas = stag::detail::slots_of(fa.dm(), n);
    const auto mts = stag::detail::slots_of(ft.dm(), n);

    std::vector<IxGroup> groups;
    for (unsigned FT = 0; FT < (1u << n); ++FT) {
        if (std::popcount(FT) != k - 1) continue;
        IxGroup grp;
        const unsigned MT = storage_of(FT, ac, n);
        const int st = stag::detail::stratum_index(MT, n);
        grp.dst_axes = MT;
        for (int c = 0; c < ncomp; ++c) grp.out_slot[c] = ts.s[st][c];
        grp.mt_slot = mts.s[st][0];
        for (int b = 0; b < n; ++b) {
            if ((FT >> b) & 1u) continue;
            IxDir& d = grp.dirs[grp.ndir++];
            const unsigned FS = FT | (1u << b);
            const unsigned MS = storage_of(FS, ac, n);
            const int ss = stag::detail::stratum_index(MS, n);
            d.b = b;
            d.sign = Scalar(stag::boundary_sign(FS, b));
            for (int c = 0; c < ncomp; ++c) d.a_slot[c] = as.s[ss][c];
            d.ma_slot = mas.s[ss][0];
            // Centres sit at half-integer positions along the axes of their
            // storage mask. T is between its two neighbours along b.
            d.left_off = ((MT >> b) & 1u) ? 0 : -1;
            d.alpha_dual = ac == Complex::Dual ? 1 : 0;
            // Velocity component u^b, averaged to the centre of T.
            const unsigned FX = flux ? stag::complement(1u << b, n) : (1u << b);
            const unsigned MX = storage_of(FX, xc, n);
            const int sx = stag::detail::stratum_index(MX, n);
            d.x_slot = xs.s[sx][0];
            d.mx_slot = mxs.s[sx][0];
            // i_{e_b} vol = (-1)^b dx^{b^c}, so u^b = (-1)^b flux / area.
            const Scalar rep_sign = flux ? Scalar((b % 2 == 0) ? 1 : -1) : Scalar(1);
            int opts[3][2], nopt[3];
            for (int a = 0; a < 3; ++a) {
                nopt[a] = 1;
                opts[a][0] = 0;
                if (a >= n) continue;
                const bool tx = (MT >> a) & 1u, xx = (MX >> a) & 1u;
                if (tx == xx) continue;
                nopt[a] = 2;
                opts[a][0] = tx ? 0 : -1;
                opts[a][1] = opts[a][0] + 1;
            }
            const int total = nopt[0] * nopt[1] * nopt[2];
            for (int p0 = 0; p0 < nopt[0]; ++p0)
                for (int p1 = 0; p1 < nopt[1]; ++p1)
                    for (int p2 = 0; p2 < nopt[2]; ++p2) {
                        const int p = d.nx++;
                        d.xoff[p][0] = opts[0][p0];
                        d.xoff[p][1] = opts[1][p1];
                        d.xoff[p][2] = opts[2][p2];
                        d.xw[p] = rep_sign / Scalar(total);
                    }
        }
        groups.push_back(grp);
    }
    return InteriorKernel(g, std::move(groups), xspace.dm(), aspace.dm(), tspace.dm(), fx.local_vec(),
                          fa.local_vec(), ft.local_vec());
}

} // namespace declib::detail
