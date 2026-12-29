#pragma once

// Graph nodes that write natural boundary data at listed sites (the TRiSK
// closures): the result is an input copied (or zero) with the data at each
// site a polynomial of degree at most two in values of the inputs read at
// local indices, optionally picked between two branches by the sign of a
// linear combination of input values (the upwind side of a closure).

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "declib/operators/composed.hpp"
#include "ir/program.hpp"

namespace declib::detail {

// A value of input `slot` at local index `index` of its ghosted local vector
// (owned and ghost values, natural boundary data outside the domain).
struct SiteRead {
    int slot = -1;
    int index = 0;
};

// coef * a, or coef * a * b when b.slot >= 0.
struct SiteTerm {
    Real coef = 0;
    SiteRead a;
    SiteRead b;
};

// A sum of terms; when `cond` is not empty and sum(cond) < 0, the sum of
// `alt` instead.
struct SitePart {
    std::vector<SiteTerm> terms;
    std::vector<SiteTerm> cond;
    std::vector<SiteTerm> alt;
};

// The natural datum of the result at `index` (a cell outside the domain
// that this rank owns): constant + the sum of the parts.
struct DataSite {
    int index = 0;
    Real constant = 0;
    std::vector<SitePart> parts;
};

struct DataSiteSpec {
    std::string name;
    std::vector<SpacePtr> inputs;
    SpacePtr range;
    // The input whose owned values the result copies (-1: zero owned values),
    // and whether its natural data are kept off the sites (else cleared).
    int base = -1;
    bool keep_data = true;
    // The inputs whose natural data the sites read.
    std::vector<bool> reads_data;
    std::vector<DataSite> sites;
    // The sites are cells of the domain too, and may be copies of cells that other ranks own: the coefficients of the
    // copies are summed.
    bool gathered = false;
};

// The node of `spec` (exact derivatives in every input the conditions do
// not read; the derivative of the active branch, zero, in those), with
// second derivatives, transposes that carry the data parts, and derived
// corners as Form::set_boundary_values() writes them.
[[nodiscard]] NaryPtr data_site_node(std::shared_ptr<const DataSiteSpec> spec);

// The values of the sites of `spec` at `x` (one per site, in order).
[[nodiscard]] std::vector<Real> data_site_values(const DataSiteSpec& spec, const std::vector<const Form*>& x);

// The covector in field v (of the space V, whose natural data have derived corners) as written_data_covector() gives
// it, by read of v: the value there and what the cells where walls meet pass back to it, read next to it. -1 for the
// strata that receive nothing. Collective.
// `fits` becomes false where such a cell can lie beyond the ghost layers.
[[nodiscard]] std::function<ir::Ref(const ir::Access&)> corner_covector(ir::Program& p, const SpacePtr& V, int v, bool& fits);

// The natural data of a form of V as Form::set_boundary_values() completes them, by stratum and component of a cell
// outside the domain: the value on the face sites and zero on the cells where walls meet (keep times it), and what these
// are made of, the values of the form next to them (share times each).
struct CornerValues {
    struct Term {
        int share = 0; // a field of coefficients
        unsigned stratum = 0;
        int component = 0;
        ir::Offset offset{0, 0, 0};
        bool outside = false;
    };
    int keep = -1; // a field of ones and zeros; -1: there are no such cells
    std::map<std::pair<unsigned, int>, std::vector<Term>> terms;
};
[[nodiscard]] CornerValues corner_values(ir::Program& p, const SpacePtr& V);

} // namespace declib::detail
