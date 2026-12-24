// Internal: the cubical cup product on structured grids.
#pragma once

#include <vector>

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/stag/detail/layout.hpp"

namespace declib::ir {
class NodeBuilder;
} // namespace declib::ir

namespace declib::detail {

// c(out_comp) += coef * a(a_slot, cell + a_off) * b(b_slot, cell + b_off),
// for output cells with lo <= cell <= hi (inclusive, per axis).
inline constexpr int cup_unbounded = 1 << 29;
struct CupTerm {
    int out = 0;
    int a_slot = 0;
    int a_off[3] = {0, 0, 0};
    int b_slot = 0;
    int b_off[3] = {0, 0, 0};
    Scalar coef = 0;
    int lo[3] = {-cup_unbounded, -cup_unbounded, -cup_unbounded};
    int hi[3] = {cup_unbounded, cup_unbounded, cup_unbounded};
};

// The terms of one output stratum, evaluated on the cells of `box`.
struct CupRow {
    unsigned dst_axes = 0;
    int out_slot[stag::detail::max_components] = {};
    std::vector<CupTerm> terms;
    stag::detail::Box box;
    // Rows on extended boundary cells: the axis normal to their face and
    // the side (the box is one layer beyond that wall, empty off it).
    int site_axis = -1;
    bool site_high = false;
};

// One fiber product term: out component += f * a component * b component.
struct FiberTerm {
    int out, ca, cb;
    Scalar f;
};

// The rows of a cup product, which lower() writes as statements (a Wedge runs
// them, detail::OwnStatements): rows on owned cells (written to the output's owned values) and, if any,
// rows on extended dual boundary cells (written to the output's natural
// boundary data). The boundary rows read only boundary data of the
// arguments flagged in `boundary_reads_a` / `boundary_reads_b`; when none of
// those has boundary data, the output's boundary data are cleared. With
// `boundary_always` the boundary rows read owned values of the arguments
// and always run.
class CupStencil {
public:
    CupStencil(int ncomp_out, std::vector<CupRow> rows, DM adm, DM bdm, DM cdm,
              std::vector<CupRow> boundary_rows = {}, bool boundary_reads_a = false,
              bool boundary_reads_b = false, bool boundary_always = false);

    // Whether the product writes the output's boundary data.
    [[nodiscard]] bool writes_boundary() const noexcept { return !brows_.empty(); }

    // Whether it reads cells outside the domain (natural boundary data)
    // of argument a (or b), on any rank.
    [[nodiscard]] bool reads_outside(bool a) const noexcept { return a ? outside_a_ : outside_b_; }

    // Whether the map of the argument that is not fixed writes them: always,
    // or for data of the free argument (the map is that on arguments with
    // data), or of the fixed one.
    [[nodiscard]] bool writes_boundary(const Form& fixed, bool fixed_is_a) const;

    // The statements of the product for the stencil representation (inputs a
    // and b): the rows on owned cells, each term guarded where its range
    // ends at a wall, and the rows on extended boundary cells as
    // statements outside the domain (ir::DataWrite with faces). False when
    // a term's range is not relative to the walls.
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const;

private:
    int ncomp_;
    std::vector<CupRow> rows_, brows_;
    DM adm_, bdm_, cdm_;
    bool breads_a_ = false, breads_b_ = false, balways_ = false;
    bool outside_a_ = false, outside_b_ = false;
};

// Cup product of straight k- and l-forms; `symmetrized` averages with the
// opposite-corner product. With `trace` and forms on the dual complex, the
// result gets boundary data on the extended dual boundary cells.
CupStencil make_cup(const FormSpace& a, const FormSpace& b, const FormSpace& c, bool symmetrized,
                          const std::vector<FiberTerm>& fiber, bool trace = false);

// Product of a straight and a twisted form (in either order) as the pairing
// adjoint of the cup product: <x, b ^ c~> = <x cup b, c~>. With `trace` and
// a result on the dual complex, the result gets boundary data from the
// boundary pairing of traces.
CupStencil make_adjoint_cup(const FormSpace& left, const FormSpace& right, const FormSpace& c,
                                  bool symmetrized, const std::vector<FiberTerm>& fiber, bool trace);

// Product of two twisted forms from Whitney triple forms:
// <a~ ^ b~, c~> = sum over top cells Q of int_Q W(a~) ^ W(b~) ^ W(c~), the
// result a straight form. With `trace` and a result on the dual complex,
// the result gets boundary data from the same construction in each face.
CupStencil make_whitney_cup(const FormSpace& a, const FormSpace& b, const FormSpace& c,
                                  const std::vector<FiberTerm>& fiber, bool trace);

} // namespace declib::detail
