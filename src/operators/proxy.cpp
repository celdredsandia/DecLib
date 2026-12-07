#include "declib/operators/proxy.hpp"

#include <array>
#include <bit>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/topology.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "stag/moments.hpp"
#include "detail/petsc.hpp"
#include "detail/spaces.hpp"
#include "stag/stencil.hpp"

namespace declib {

namespace {

namespace sd = stag::detail;

int binomial(int n, int k)
{
    int b = 1;
    for (int i = 0; i < k; ++i) b = b * (n - i) / (i + 1);
    return b;
}

// Position of the axis set `axes` among the sets of its size in lexicographic order.
int basis_index(unsigned axes, int n)
{
    const int k = std::popcount(axes);
    int idx = 0;
    for (unsigned m = 0; m < axes && m < (1u << n); ++m)
        if (std::popcount(m) == k) ++idx;
    return idx;
}

std::array<stag::AxisGrid, 3> grids_of(const Geometry& g)
{
    if (const auto axes = stag::axis_grids(g)) return *axes;
    throw TypeError("ProxyReconstruction: only rectilinear geometries are supported; others are not implemented yet");
}

struct Term {
    int p;
    Real w;
};

} // namespace

ProxyReconstruction::ProxyReconstruction(SpacePtr domain, FieldKind kind, ProxyLocation at)
    : domain_(std::move(domain)), kind_(kind), at_(at)
{
    detail::require_domain_space(*domain_, "ProxyReconstruction");
    const DiscreteManifold& M = domain_->manifold();
    if (M.topology().backend() != Backend::Stag)
        throw TypeError("ProxyReconstruction: only structured grids are supported");
    const int n = M.dimension();
    const FormType& t = domain_->type();
    const int k = t.degree;
    switch (kind) {
    case FieldKind::Components:
        if (n == 2 && k == 1)
            throw TypeError("ProxyReconstruction: a 1-form in 2D is read either as a 1-form (FieldKind::OneForm) or "
                            "as an (n-1)-form (FieldKind::NMinusOneForm); say which");
        m_ = binomial(n, k);
        break;
    case FieldKind::OneForm:
        if (k != 1) throw TypeError("ProxyReconstruction: FieldKind::OneForm needs a 1-form, got a " + to_string(t));
        m_ = n;
        break;
    case FieldKind::NMinusOneForm:
        if (k != n - 1)
            throw TypeError("ProxyReconstruction: FieldKind::NMinusOneForm needs an (n-1)-form, got a " + to_string(t));
        m_ = n;
        break;
    }
    const int r = t.bundle.rank();
    const Complex target = at == ProxyLocation::Cells ? Complex::Dual : Complex::Primal;
    const Orientation o = M.mapping().host(Orientation::Straight) == target ? Orientation::Straight : Orientation::Twisted;
    range_ = M.space(0, o, m_ * r == 1 ? Bundle::scalar() : Bundle::trivial(m_ * r));

    const std::array<stag::AxisGrid, 3> G = grids_of(M.geometry());
    DM xdm = domain_->dm(), ydm = range_->dm();
    PetscInt N[3] = {1, 1, 1};
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetGlobalSizes(xdm, &N[0], &N[1], &N[2]));
    DECLIB_PETSC(DMStagGetBoundaryTypes(xdm, &bt[0], &bt[1], &bt[2]));
    const auto xl = sd::local_layout(xdm), yl = sd::local_layout(ydm);
    const auto xs = sd::slots_of(xdm, n), ys = sd::slots_of(ydm, n);
    const unsigned all = (1u << n) - 1;
    const unsigned taxes = at == ProxyLocation::Cells ? all : 0u;
    const int ystratum = sd::stratum_index(taxes, n);
    const auto box = sd::owned_cells(ydm, taxes);
    const bool primal = domain_->cells().complex == Complex::Primal;
    const int storage = primal ? k : n - k;

    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    for (unsigned T = 0; T <= all; ++T) {
        if (std::popcount(T) != storage) continue;
        const unsigned A = primal ? T : stag::complement(T, n); // axes the integration cell spans
        int comp = 0;
        Real sign = 1;
        if (kind == FieldKind::NMinusOneForm) {
            comp = std::countr_zero(stag::complement(A, n));
            sign = comp % 2 == 0 ? 1 : -1;
        } else {
            comp = basis_index(A, n); // the axis itself for OneForm
        }
        const int xstratum = sd::stratum_index(T, n);
        for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
            for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                for (int ii = box.lo[0]; ii < box.hi[0]; ++ii) {
                    const int tgt[3] = {ii, jj, kk};
                    std::vector<Term> terms[3];
                    for (int a = 0; a < 3; ++a) {
                        if (a >= n) {
                            terms[a] = {{0, 1}};
                            continue;
                        }
                        // Along a the target sits at a dual vertex (cells) or a
                        // primal vertex; the source cells at the midpoints of
                        // their parts inside the domain (or at their points if
                        // they do not extend along a). One collocated source,
                        // or linear interpolation between the two around the
                        // target (exact for affine fields): the one source
                        // inside at a boundary vertex.
                        const bool spans = (T >> a) & 1u;
                        const bool extends = (A >> a) & 1u;
                        const int e = tgt[a];
                        const bool open = bt[a] != DM_BOUNDARY_PERIODIC;
                        int p0 = e, p1 = e;
                        if (at == ProxyLocation::Cells) {
                            if (!spans) p1 = e + 1;
                            else if (open && G[a].dual_uniform() && (e == 0 || e == N[a] - 1) && N[a] > 1)
                                p1 = e == 0 ? 1 : e - 1; // the dual vertex lies h from the boundary, off the centre
                        } else if (spans) {
                            p0 = e - 1;
                            if (open && e == 0) p0 = 0;
                            if (open && e == N[a]) p1 = e - 1;
                        }
                        if (p0 == p1) {
                            terms[a] = {{p0, 1}};
                            continue;
                        }
                        const Real x = at == ProxyLocation::Cells ? G[a].centre(e) : G[a].vertex(e);
                        Real lo0, hi0, lo1, hi1;
                        sd::cell_extent(G[a], p0, extends, !primal, false, lo0, hi0);
                        sd::cell_extent(G[a], p1, extends, !primal, false, lo1, hi1);
                        const Real m0 = Real(0.5) * (lo0 + hi0), m1 = Real(0.5) * (lo1 + hi1);
                        const Real w1 = (x - m0) / (m1 - m0);
                        terms[a] = {{p0, 1 - w1}, {p1, w1}};
                    }
                    for (const auto& tz : terms[2])
                        for (const auto& ty : terms[1])
                            for (const auto& tx : terms[0]) {
                                const int p[3] = {tx.p, ty.p, tz.p};
                                Real measure = 1;
                                for (int a = 0; a < n; ++a) {
                                    if (!((A >> a) & 1u)) continue;
                                    Real lo, hi;
                                    sd::cell_extent(G[a], p[a], true, !primal, false, lo, hi);
                                    measure *= hi - lo;
                                }
                                const Real coef = sign * tx.w * ty.w * tz.w / measure;
                                for (int c = 0; c < r; ++c) {
                                    ri.push_back(yl.index(tgt[0], tgt[1], tgt[2], ys.s[ystratum][comp * r + c]));
                                    ci.push_back(xl.index(p[0], p[1], p[2], xs.s[xstratum][c]));
                                    vals.push_back(coef);
                                }
                            }
                }
    }
    A_ = detail::assemble_coo_local(ydm, xdm, ri, ci, vals, MATAIJKOKKOS);
}

ProxyReconstruction::~ProxyReconstruction() { MatDestroy(&A_); }

std::shared_ptr<const ProxyReconstruction> ProxyReconstruction::create(SpacePtr domain, FieldKind kind, ProxyLocation at)
{
    if (!domain) throw Error("ProxyReconstruction::create: null space");
    return std::shared_ptr<const ProxyReconstruction>(new ProxyReconstruction(std::move(domain), kind, at));
}

void ProxyReconstruction::apply(const Form& x, Form& y) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMult(A_, x.global_vec(), y.global_vec()));
}

void ProxyReconstruction::apply_transpose(const Form& y, Form& x) const
{
    check_args(x, y);
    DECLIB_PETSC(MatMultTranspose(A_, y.global_vec(), x.global_vec()));
}

Mat ProxyReconstruction::assemble(MatType type) const
{
    Mat B;
    DECLIB_PETSC(MatConvert(A_, type, MAT_INITIAL_MATRIX, &B));
    return B;
}

std::string ProxyReconstruction::name() const
{
    return std::string("proxy_") + (at_ == ProxyLocation::Cells ? "cells" : "vertices");
}

Form reconstruct_proxy(const Form& f, FieldKind kind, ProxyLocation at)
{
    const auto R = ProxyReconstruction::create(f.space_ptr(), kind, at);
    Form y(R->range());
    R->apply(f, y);
    return y;
}

} // namespace declib
