#include "declib/operators/proxy.hpp"

#include <bit>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/topology.hpp"
#include "declib/stag/uniform_geometry.hpp"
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

Real spacing_of(const Geometry& g, int axis)
{
    if (const auto* u = dynamic_cast<const stag::UniformGeometry<1>*>(&g)) return u->spacing(axis);
    if (const auto* u = dynamic_cast<const stag::UniformGeometry<2>*>(&g)) return u->spacing(axis);
    if (const auto* u = dynamic_cast<const stag::UniformGeometry<3>*>(&g)) return u->spacing(axis);
    throw TypeError("ProxyReconstruction: only uniform geometries are supported; others are not implemented yet");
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

    Real h[3] = {1, 1, 1};
    for (int a = 0; a < n; ++a) h[a] = spacing_of(M.geometry(), a);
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
                        const bool spans = (T >> a) & 1u;
                        const int e = tgt[a];
                        if (at == ProxyLocation::Cells) {
                            if (spans) terms[a] = {{e, 1}};
                            // A dual cell cut in half by a non-periodic
                            // boundary has its center a quarter cell from
                            // it, not half: weight it so the result is
                            // still exact for affine fields.
                            else if (!primal && bt[a] != DM_BOUNDARY_PERIODIC && e == 0)
                                terms[a] = {{0, Real(2) / 3}, {1, Real(1) / 3}};
                            else if (!primal && bt[a] != DM_BOUNDARY_PERIODIC && e == N[a] - 1)
                                terms[a] = {{e, Real(1) / 3}, {e + 1, Real(2) / 3}};
                            else terms[a] = {{e, 0.5}, {e + 1, 0.5}};
                        } else if (!spans) {
                            terms[a] = {{e, 1}};
                        } else if (bt[a] != DM_BOUNDARY_PERIODIC && e == 0) {
                            terms[a] = {{0, 1}};
                        } else if (bt[a] != DM_BOUNDARY_PERIODIC && e == N[a]) {
                            terms[a] = {{e - 1, 1}};
                        } else {
                            terms[a] = {{e - 1, 0.5}, {e, 0.5}};
                        }
                    }
                    for (const auto& tz : terms[2])
                        for (const auto& ty : terms[1])
                            for (const auto& tx : terms[0]) {
                                const int p[3] = {tx.p, ty.p, tz.p};
                                Real measure = 1;
                                for (int a = 0; a < n; ++a) {
                                    if (!((A >> a) & 1u)) continue;
                                    Real len = h[a];
                                    if (!primal && bt[a] != DM_BOUNDARY_PERIODIC && (p[a] == 0 || p[a] == N[a])) len *= 0.5;
                                    measure *= len;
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
