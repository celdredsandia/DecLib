// Open boundaries of the TRiSK shallow water equations under
// straight_on_primal() (TriskOpenBoundary): the boundary flux slots (natural
// data of the fluxes), the boundary Bernoulli value, the inflow potential
// vorticity and the radiation condition.
#include <array>
#include <cmath>
#include <utility>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/trisk.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include "detail/spaces.hpp"
#include "forms/boundary_writer.hpp"
#include "operators/data_sites.hpp"
#include "stag/boundary.hpp"
#include "stag/measure_reader.hpp"
#include "stag/trisk.hpp"

namespace declib {

namespace detail {

using namespace trisk;

namespace {

// Read access to the ghosted local vector of a form (natural data included).
class LocalRead {
public:
    explicit LocalRead(const Form& f) : v_(f.local_vec()) { DECLIB_PETSC(VecGetArrayRead(v_, &a_)); }
    ~LocalRead() { VecRestoreArrayRead(v_, &a_); }
    LocalRead(const LocalRead&) = delete;
    LocalRead& operator=(const LocalRead&) = delete;
    Real operator[](int i) const { return PetscRealPart(a_[i]); }

private:
    Vec v_;
    const PetscScalar* a_ = nullptr;
};

void require_type(const Form& f, const SpacePtr& V, const char* who, const char* what)
{
    if (!f.space().same_type_as(*V))
        throw TypeError(std::string(who) + ": " + what + " is a " + to_string(f.type()) + ", expected a " +
                        to_string(V->type()));
    if (&f.space().manifold() != &V->manifold())
        throw TypeError(std::string(who) + ": " + what + " lives on another grid");
}

} // namespace

class TriskOpenBoundaryCore {
public:
    TriskOpenBoundaryCore(SpacePtr t1, std::vector<BoundaryRegion> open, TriskWeights weights)
        : t1_(std::move(t1)), open_(std::move(open))
    {
        const char* who = "TriskOpenBoundary";
        require_domain_space(*t1_, who);
        const FormType want{1, Orientation::Twisted, Bundle::scalar()};
        if (!(t1_->type() == want))
            throw TypeError(std::string(who) + ": expected a space of " + to_string(want) + "s, got " +
                            to_string(t1_->type()) + "s");
        const TriskGrid g(*t1_, weights == TriskWeights::Metric, who);
        if (!g.mapping2())
            throw TypeError(std::string(who) + ": needs GridMapping::straight_on_primal(); with "
                                               "twisted_on_primal() use TriskWallClosure");
        faces_ = OpenFaces(g, open_, who);
        const OpenFaces& faces = faces_;
        const DiscreteManifold& M = t1_->manifold();
        s1_ = M.space(1, Orientation::Straight);
        t0_ = M.space(0, Orientation::Twisted);
        s0_ = M.space(0, Orientation::Straight);

        const auto tlay = stag::detail::local_layout(t1_->dm());
        const auto qlay = stag::detail::local_layout(t0_->dm());
        const auto blay = stag::detail::local_layout(s0_->dm());
        const auto ts = stag::detail::slots_of(t1_->dm(), 2);
        const auto qs = stag::detail::slots_of(t0_->dm(), 2);
        const auto bs = stag::detail::slots_of(s0_->dm(), 2);
        const auto tslot = [&](const Cell& c) {
            return tlay.index(c.i, c.j, 0, ts.s[stag::detail::stratum_index(c.axes, 2)][0]);
        };
        const int qslot = qs.s[stag::detail::stratum_index(3u, 2)][0];
        const int bslot = bs.s[stag::detail::stratum_index(0u, 2)][0];
        const MeasureReader lengths(M.geometry().measure(s1_->cells()), 2);

        // The slots of the owned boundary vertices, with their rows.
        for (const TriskSlotEntry& e :
             trisk_w_slot_entries(*t1_, *s1_, weights == TriskWeights::Metric, open_, true)) {
            const int f = tslot(e.slot);
            if (slots_.empty() || slots_.back().flux != f) {
                Slot s;
                s.flux = f;
                s.face = 0;
                for (int k = 0; k < 2 * e.axis + e.side; ++k) s.face += faces.face(k / 2, k % 2);
                // The extended boundary dual edges of the vertex: one per face it lies on.
                const TwistedCell t = twisted_cell(g, e.vertex);
                for (int k = 0; k < 4; ++k)
                    if (!g.present(t.spokes[k])) s.around.push_back({tslot(t.spokes[k]), t.dt[k]});
                s.outward = e.outward;
                s.vertex = blay.index(e.vertex.i, e.vertex.j, 0, bslot);
                slots_.push_back(s);
            }
            Slot& s = slots_.back();
            Row r;
            r.flux = tslot(e.row);
            const Cell b = datum(g, e.face_edge);
            r.datum = qlay.index(b.i, b.j, 0, qslot);
            r.r = e.r;
            r.inc = e.inc;
            r.sign = stag::complement_sign(e.row.axes, 2);
            s.rows.push_back(r);
            if (!g.same(e.row, e.face_edge)) continue; // the edge of the other face at a corner
            const int idx[3] = {e.row.i, e.row.j, 0};
            s.length += 0.5 * lengths(e.row.axes, idx);
        }

        // The open wall edges whose boundary datum this rank owns (the owner of
        // the cell next to it, as stag::detail::exchange_boundary_ghosts reads
        // them), with that cell and the slots at their two ends.
        const auto cells = stag::detail::owned_cells(t0_->dm(), 3u);
        for (int j = cells.lo[1]; j < cells.hi[1]; ++j)
            for (int i = cells.lo[0]; i < cells.hi[0]; ++i)
                for (int axis = 0; axis < 2; ++axis)
                    for (int side = 0; side < 2; ++side) {
                        if (!faces.face(axis, side)) continue;
                        const int x = axis == 0 ? i : j;
                        if (x != (side == 1 ? g.N(axis) - 1 : 0)) continue;
                        // The wall edge of cell (i, j) in this face.
                        const Cell e = axis == 0 ? Cell{2u, side == 1 ? i + 1 : i, j}
                                                 : Cell{1u, i, side == 1 ? j + 1 : j};
                        Edge w;
                        w.cell = qlay.index(i, j, 0, qslot);
                        const Cell b = datum(g, e);
                        w.datum = qlay.index(b.i, b.j, 0, qslot);
                        int n = 0;
                        for (const Cell& v : edge_vertices(e)) {
                            // The slot of v in this face: the edge leaving v outward.
                            Cell out = v;
                            out.axes = axis == 0 ? 1u : 2u;
                            if (side == 0) (axis == 0 ? out.i : out.j) -= 1;
                            w.ends[static_cast<std::size_t>(n)] = tslot(out);
                            ++n;
                        }
                        // D_T of the slot at v: the same for both ends.
                        const TwistedCell t = twisted_cell(g, edge_vertices(e)[0]);
                        const int bk = axis == 0 ? (side == 1 ? 0 : 2) : (side == 1 ? 1 : 3);
                        w.outward = t.dt[bk];
                        edges_.push_back(w);
                    }
    }

    const SpacePtr& t1() const noexcept { return t1_; }
    const SpacePtr& t0() const noexcept { return t0_; }
    const SpacePtr& s0() const noexcept { return s0_; }
    const std::vector<BoundaryRegion>& open() const noexcept { return open_; }

    void set_open_pv(const Form& F, const Form& q_in, Form& q) const
    {
        std::vector<Real> vals(edges_.size());
        {
            const LocalRead fl(F), il(q_in), ql(q);
            for (std::size_t k = 0; k < edges_.size(); ++k) {
                const Edge& w = edges_[k];
                const Real out = w.outward * (fl[w.ends[0]] + fl[w.ends[1]]);
                vals[k] = out < 0 ? il[w.datum] : ql[w.cell];
            }
        }
        Vec loc = q.local_vec();
        PetscScalar* a;
        DECLIB_PETSC(VecGetArray(loc, &a));
        for (std::size_t k = 0; k < edges_.size(); ++k) a[edges_[k].datum] = vals[k];
        DECLIB_PETSC(VecRestoreArray(loc, &a));
        stag::detail::exchange_boundary_ghosts(t0_->dm(), loc);
        FormBoundaryWriter::mark(q);
    }

    void set_radiation_flux(const Form& B, const Form& q, Real gravity, Real depth, Form& F) const
    {
        const Real c = std::sqrt(gravity * depth);
        std::vector<Real> vals(slots_.size());
        {
            const LocalRead bl(B), ql(q), fl(F);
            for (std::size_t k = 0; k < slots_.size(); ++k) {
                const Slot& s = slots_[k];
                const Real lam = s.length * c / gravity;
                vals[k] = s.outward * lam * (bstar(s, bl, ql, fl) - gravity * depth);
            }
        }
        Vec loc = F.local_vec();
        PetscScalar* a;
        DECLIB_PETSC(VecGetArray(loc, &a));
        for (std::size_t k = 0; k < slots_.size(); ++k) a[slots_[k].flux] = vals[k];
        DECLIB_PETSC(VecRestoreArray(loc, &a));
        stag::detail::exchange_boundary_ghosts(t1_->dm(), loc);
        FormBoundaryWriter::mark(F);
    }

    Real outward_flux(const Form& F) const
    {
        Real sum = 0;
        {
            const LocalRead fl(F);
            for (const Slot& s : slots_) sum += s.outward * fl[s.flux];
        }
        return allsum(sum);
    }

    Real energy_flux(const Form& B, const Form& q, const Form& F) const
    {
        Real sum = 0;
        {
            const LocalRead bl(B), ql(q), fl(F);
            for (const Slot& s : slots_) sum += s.outward * fl[s.flux] * bstar(s, bl, ql, fl);
        }
        return allsum(sum);
    }

    Real pv_flux(const Form& q, const Form& F) const
    {
        Real sum = 0;
        {
            const LocalRead ql(q), fl(F);
            for (const Slot& s : slots_) {
                Real qb = 0;
                for (const Row& r : s.rows) qb += r.r * ql[r.datum];
                sum += s.outward * fl[s.flux] * qb;
            }
        }
        return allsum(sum);
    }

    // ---- graph nodes (data_sites.hpp).

    // (F, q_in, q) -> q with the boundary data of the open wall edges: q_in's
    // datum where the flux enters, the cell's value where it leaves.
    std::shared_ptr<const DataSiteSpec> open_pv_spec() const
    {
        auto spec = std::make_shared<DataSiteSpec>();
        spec->name = "TriskOpenBoundary open PV";
        spec->inputs = {t1_, t0_, t0_};
        spec->range = t0_;
        spec->base = 2;
        spec->keep_data = true;
        spec->reads_data = {true, true, false};
        for (const Edge& w : edges_) {
            DataSite site;
            site.index = w.datum;
            SitePart part;
            part.cond.push_back(SiteTerm{static_cast<Real>(w.outward), SiteRead{0, w.ends[0]}, {}});
            part.cond.push_back(SiteTerm{static_cast<Real>(w.outward), SiteRead{0, w.ends[1]}, {}});
            part.terms.push_back(SiteTerm{1, SiteRead{2, w.cell}, {}});
            part.alt.push_back(SiteTerm{1, SiteRead{1, w.datum}, {}});
            site.parts.push_back(std::move(part));
            spec->sites.push_back(std::move(site));
        }
        return spec;
    }

    // (B, q, F) -> F with the radiation slot fluxes lambda_b (B*_b - g H).
    std::shared_ptr<const DataSiteSpec> radiation_spec(Real gravity, Real depth) const
    {
        auto spec = std::make_shared<DataSiteSpec>();
        spec->name = "TriskOpenBoundary radiation flux";
        spec->inputs = {s0_, t0_, t1_};
        spec->range = t1_;
        spec->base = 2;
        spec->keep_data = true;
        spec->reads_data = {false, true, false};
        const Real c = std::sqrt(gravity * depth);
        for (const Slot& sl : slots_) {
            DataSite site;
            site.index = sl.flux;
            const Real f = sl.outward * sl.length * c / gravity;
            site.constant = -f * gravity * depth;
            SitePart part;
            part.terms.push_back(SiteTerm{f, SiteRead{0, sl.vertex}, {}});
            for (const Row& r : sl.rows)
                part.terms.push_back(SiteTerm{f * r.sign * r.r / r.inc, SiteRead{1, r.datum}, SiteRead{2, r.flux}});
            site.parts.push_back(std::move(part));
            spec->sites.push_back(std::move(site));
        }
        return spec;
    }

    // (F, one flux per open face) -> F whose slot (v, f) holds all of what the
    // flux of face f takes out of the cell of v; no other natural data.
    std::shared_ptr<const DataSiteSpec> slot_flux_spec() const
    {
        auto spec = std::make_shared<DataSiteSpec>();
        spec->name = "TriskOpenBoundary slot flux";
        spec->range = t1_;
        spec->inputs = {t1_};
        spec->base = 0;
        spec->keep_data = false;
        spec->reads_data = {false};
        for (int a = 0; a < 2; ++a)
            for (int side = 0; side < 2; ++side)
                if (faces_.face(a, side)) {
                    spec->inputs.push_back(t1_);
                    spec->reads_data.push_back(true);
                }
        for (const Slot& sl : slots_) {
            DataSite site;
            site.index = sl.flux;
            SitePart part;
            for (const auto& [index, outward] : sl.around)
                part.terms.push_back(SiteTerm{static_cast<Real>(sl.outward * outward), SiteRead{1 + sl.face, index}, {}});
            site.parts.push_back(std::move(part));
            spec->sites.push_back(std::move(site));
        }
        return spec;
    }

private:
    struct Row {
        int flux = 0;  // the wall edge, twisted 1-form local index
        int datum = 0; // the boundary datum of q at its midpoint
        Real r = 0;    // R[c(e), v], shared by the two wall edges at a corner
        int inc = 1;   // D_S[c(e), e]
        int sign = 1;  // the sign of the topological pairing on e
    };
    struct Slot {
        int flux = 0;    // the slot, twisted 1-form local index (natural data)
        int outward = 1; // the outward flux is outward * data
        int vertex = 0;  // the vertex, straight 0-form local index
        Real length = 0; // |b|
        std::vector<Row> rows;
        int face = 0;                            // the place of its face among the open ones
        std::vector<std::pair<int, int>> around; // the slots of the vertex in all its faces, D_T
    };
    struct Edge {
        int cell = 0, datum = 0;  // q local indices: the cell next to it, its boundary datum
        std::array<int, 2> ends{}; // the slots at its two ends (twisted 1-form local indices)
        int outward = 1;
    };

    // The boundary datum cell of wall edge e (the q point just outside).
    static Cell datum(const TriskGrid& g, const Cell& e)
    {
        if (e.axes == 1u) return Cell{3u, e.i, e.j == 0 ? -1 : g.N(1)};
        return Cell{3u, e.i == 0 ? -1 : g.N(0), e.j};
    }

    // B*_b = B_v + sum_e s_e (R / D_S) q_e F_e: the work of the slot column
    // of Q against F in the topological pairing, per unit outward flux.
    static Real bstar(const Slot& s, const LocalRead& bl, const LocalRead& ql, const LocalRead& fl)
    {
        Real x = bl[s.vertex];
        for (const Row& r : s.rows) x += r.sign * r.r / r.inc * ql[r.datum] * fl[r.flux];
        return x;
    }

    Real allsum(Real v) const
    {
        Real out = 0;
        DECLIB_PETSC(MPI_Allreduce(&v, &out, 1, MPIU_REAL, MPI_SUM,
                                   PetscObjectComm(reinterpret_cast<PetscObject>(t1_->dm()))));
        return out;
    }

    SpacePtr t1_, s1_, t0_, s0_;
    std::vector<BoundaryRegion> open_;
    OpenFaces faces_;
    std::vector<Slot> slots_;
    std::vector<Edge> edges_;
};

} // namespace detail

TriskOpenBoundary::TriskOpenBoundary(std::shared_ptr<const detail::TriskOpenBoundaryCore> core)
    : core_(std::move(core))
{
}

TriskOpenBoundary::~TriskOpenBoundary() = default;

std::shared_ptr<const TriskOpenBoundary> TriskOpenBoundary::create(SpacePtr fluxes, std::vector<BoundaryRegion> open,
                                                                   TriskWeights weights)
{
    if (!fluxes) throw Error("TriskOpenBoundary: null space");
    auto core = std::make_shared<const detail::TriskOpenBoundaryCore>(std::move(fluxes), std::move(open), weights);
    return std::shared_ptr<const TriskOpenBoundary>(new TriskOpenBoundary(std::move(core)));
}

const SpacePtr& TriskOpenBoundary::flux_space() const noexcept { return core_->t1(); }
const SpacePtr& TriskOpenBoundary::pv_space() const noexcept { return core_->t0(); }
const SpacePtr& TriskOpenBoundary::bernoulli_space() const noexcept { return core_->s0(); }
const std::vector<BoundaryRegion>& TriskOpenBoundary::open() const noexcept { return core_->open(); }

void TriskOpenBoundary::set_open_pv(const Form& F, const Form& q_in, Form& q) const
{
    const char* who = "TriskOpenBoundary::set_open_pv";
    detail::require_type(F, core_->t1(), who, "flux");
    detail::require_type(q_in, core_->t0(), who, "inflow potential vorticity");
    detail::require_type(q, core_->t0(), who, "potential vorticity");
    core_->set_open_pv(F, q_in, q);
}

void TriskOpenBoundary::set_radiation_flux(const Form& B, const Form& q, Real gravity, Real depth, Form& F) const
{
    const char* who = "TriskOpenBoundary::set_radiation_flux";
    detail::require_type(B, core_->s0(), who, "Bernoulli function");
    detail::require_type(q, core_->t0(), who, "potential vorticity");
    detail::require_type(F, core_->t1(), who, "flux");
    if (!(gravity > 0) || !(depth > 0))
        throw TypeError(std::string(who) + ": gravity and depth must be positive");
    core_->set_radiation_flux(B, q, gravity, depth, F);
}

NaryPtr TriskOpenBoundary::open_pv_node() const { return detail::data_site_node(core_->open_pv_spec()); }

NaryPtr TriskOpenBoundary::radiation_flux_node(Real gravity, Real depth) const
{
    if (!(gravity > 0) || !(depth > 0))
        throw TypeError("TriskOpenBoundary::radiation_flux_node: needs a positive gravity and external depth");
    return detail::data_site_node(core_->radiation_spec(gravity, depth));
}

NaryPtr TriskOpenBoundary::slot_flux_node() const { return detail::data_site_node(core_->slot_flux_spec()); }

Real TriskOpenBoundary::outward_flux(const Form& F) const
{
    detail::require_type(F, core_->t1(), "TriskOpenBoundary::outward_flux", "flux");
    return core_->outward_flux(F);
}

Real TriskOpenBoundary::energy_flux(const Form& B, const Form& q, const Form& F) const
{
    const char* who = "TriskOpenBoundary::energy_flux";
    detail::require_type(B, core_->s0(), who, "Bernoulli function");
    detail::require_type(q, core_->t0(), who, "potential vorticity");
    detail::require_type(F, core_->t1(), who, "flux");
    return core_->energy_flux(B, q, F);
}

Real TriskOpenBoundary::pv_flux(const Form& q, const Form& F) const
{
    const char* who = "TriskOpenBoundary::pv_flux";
    detail::require_type(q, core_->t0(), who, "potential vorticity");
    detail::require_type(F, core_->t1(), who, "flux");
    return core_->pv_flux(q, F);
}

} // namespace declib
