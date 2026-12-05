// Internal: the cubical cup product on structured grids.
#pragma once

#include <vector>

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/stag/detail/layout.hpp"

namespace declib::detail {

// c(out_comp) += coef * a(a_slot, cell + a_off) * b(b_slot, cell + b_off)
struct CupTerm {
    int out = 0;
    int a_slot = 0;
    int a_off[3] = {0, 0, 0};
    int b_slot = 0;
    int b_off[3] = {0, 0, 0};
    Scalar coef = 0;
};

struct CupRow {
    unsigned dst_axes = 0;
    int out_slot[stag::detail::max_components] = {};
    std::vector<CupTerm> terms;
    Kokkos::View<CupTerm*, MemSpace> dterms;
};

// One fiber product term: out component += f * a component * b component.
struct FiberTerm {
    int out, ca, cb;
    Scalar f;
};

class CupKernel {
public:
    CupKernel(int ncomp_out, std::vector<CupRow> rows, DM adm, DM bdm, DM cdm);

    void apply(const Form& a, const Form& b, Form& c) const;

    // Matrix of the argument that is not fixed.
    Mat assemble(const Form& fixed, bool fixed_is_a, MatType type) const;

    // Matrix-free transpose of that matrix: x = A^T y.
    void apply_transpose(const Form& fixed, bool fixed_is_a, const Form& y, Form& x) const;

private:
    int ncomp_;
    std::vector<CupRow> rows_;
    DM adm_, bdm_, cdm_;
    stag::detail::LocalLayout al_, bl_, cl_;
};

// Cup product of straight k- and l-forms hosted on `host`; `symmetrized`
// averages with the opposite-corner product.
CupKernel make_cup_kernel(const FormSpace& a, const FormSpace& b, const FormSpace& c, bool symmetrized,
                          const std::vector<FiberTerm>& fiber);

} // namespace declib::detail
