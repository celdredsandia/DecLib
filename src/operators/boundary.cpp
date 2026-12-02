// The Hodge star, topological pairing and inner product of the boundary.

#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/pairing.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "stag/boundary.hpp"

namespace declib {

namespace {

namespace sd = stag::detail;

DM dm_of(Vec v)
{
    DM dm;
    DECLIB_PETSC(VecGetDM(v, &dm));
    return dm;
}

// Checks shared by the boundary operators on a space of k-forms.
void check_boundary_space(const FormSpace& V, const char* who)
{
    const DiscreteManifold& M = V.manifold();
    if (V.type().degree >= M.dimension())
        throw TypeError(std::string(who) + ": n-forms have no trace on the boundary");
    if (M.topology().backend() != Backend::Stag) throw Error(std::string(who) + ": only structured grids are supported");
    if (M.topology().dual_boundary() != DualBoundary::Extended)
        throw TypeError(std::string(who) + ": needs DualBoundary::Extended, whose boundary dual cells hold the boundary values");
}

// The boundary partner of a space of k-forms: degree n-1-k, opposite orientation.
SpacePtr partner(const FormSpace& V, Bundle bundle)
{
    const DiscreteManifold& M = V.manifold();
    return M.space(M.dimension() - 1 - V.type().degree, opposite(V.type().orientation), bundle);
}

// Measures of the primal boundary k-cells and of their boundary dual partners
// (codimension 1), as host arrays indexed by the layouts of their fields.
struct Measures {
    Vec primal = nullptr, dual = nullptr;
    const PetscScalar* p = nullptr;
    const PetscScalar* d = nullptr;
    sd::LocalLayout pl, dl;
    sd::Slots ps{}, ds{};

    Measures(const Geometry& G, int n, int k)
    {
        primal = G.measure(CellSet{Complex::Primal, k}).local_vec();
        dual = G.measure(CellSet{Complex::Dual, n - 1 - k}).local_vec();
        pl = sd::local_layout(dm_of(primal));
        dl = sd::local_layout(dm_of(dual));
        ps = sd::slots_of(dm_of(primal), n);
        ds = sd::slots_of(dm_of(dual), n);
        DECLIB_PETSC(VecGetArrayRead(primal, &p));
        DECLIB_PETSC(VecGetArrayRead(dual, &d));
    }
    ~Measures()
    {
        VecRestoreArrayRead(primal, &p);
        VecRestoreArrayRead(dual, &d);
    }
    Measures(const Measures&) = delete;
    Measures& operator=(const Measures&) = delete;

    Real of_primal(const sd::BoundaryPair& b, int n) const
    {
        return p[pl.index(b.p[0], b.p[1], b.p[2], ps.s[sd::stratum_index(b.axes, n)][0])];
    }
    Real of_dual(const sd::BoundaryPair& b, int n) const
    {
        return d[dl.index(b.q[0], b.q[1], b.q[2], ds.s[sd::stratum_index(b.axes | (1u << b.nb), n)][0])];
    }
};

// Read-only host view of a form's ghosted local values with its layout.
struct HostValues {
    Vec v;
    const PetscScalar* a = nullptr;
    sd::LocalLayout l;
    sd::Slots s{};

    HostValues(const Form& f, int n) : v(f.local_vec())
    {
        l = sd::local_layout(f.space().dm());
        s = sd::slots_of(f.space().dm(), n);
        DECLIB_PETSC(VecGetArrayRead(v, &a));
    }
    ~HostValues() { VecRestoreArrayRead(v, &a); }
    HostValues(const HostValues&) = delete;
    HostValues& operator=(const HostValues&) = delete;

    Scalar at(const int* idx, unsigned axes, int c, int n) const
    {
        return a[l.index(idx[0], idx[1], idx[2], s.s[sd::stratum_index(axes, n)][c])];
    }
};

Scalar allreduce(Scalar local, MPI_Comm comm)
{
    Scalar global = 0;
    MPI_Allreduce(&local, &global, 1, MPIU_SCALAR, MPIU_SUM, comm);
    return global;
}

MPI_Comm comm_of(const FormSpace& V) { return PetscObjectComm(reinterpret_cast<PetscObject>(V.dm())); }

} // namespace

// --------------------------------------------------------------- boundary star

BoundaryHodgeStar::BoundaryHodgeStar(SpacePtr domain, HodgeScheme scheme) : domain_(std::move(domain))
{
    check_boundary_space(*domain_, "BoundaryHodgeStar");
    if (scheme != HodgeScheme::Diagonal) throw TypeError("BoundaryHodgeStar: only the Diagonal scheme is implemented so far");
    if (!domain_->manifold().geometry().is_orthogonal())
        throw TypeError("BoundaryHodgeStar: the Diagonal scheme needs an orthogonal geometry");
    range_ = partner(*domain_, domain_->type().bundle);
}

std::shared_ptr<const BoundaryHodgeStar> BoundaryHodgeStar::create(SpacePtr domain, HodgeScheme scheme)
{
    if (!domain) throw Error("BoundaryHodgeStar::create: null space");
    return std::shared_ptr<const BoundaryHodgeStar>(new BoundaryHodgeStar(std::move(domain), scheme));
}

const SpacePtr& BoundaryHodgeStar::domain() const noexcept { return domain_; }

const SpacePtr& BoundaryHodgeStar::range() const noexcept { return range_; }

void BoundaryHodgeStar::apply(const Form& x, Form& y) const
{
    if (!x.space().same_type_as(*domain_) || !y.space().same_type_as(*range_))
        throw TypeError("BoundaryHodgeStar: forms do not match the domain and range");
    const DiscreteManifold& M = domain_->manifold();
    const int n = M.dimension();
    const int r = domain_->type().bundle.rank();
    const bool from_primal = domain_->cells().complex == Complex::Primal;
    // Cells are counted from the primal side: k is the primal boundary cell dimension.
    const int k = from_primal ? domain_->type().degree : range_->type().degree;
    const Measures meas(M.geometry(), n, k);
    const auto pairs = sd::boundary_pairs(domain_->dm(), n, k);

    if (from_primal) {
        // Boundary data of y on every face: s |sigma'_F| / |sigma| x_sigma.
        const HostValues xv(x, n);
        Vec yl = y.local_vec();
        const auto l = sd::local_layout(range_->dm());
        const auto s = sd::slots_of(range_->dm(), n);
        PetscScalar* a;
        DECLIB_PETSC(VecGetArray(yl, &a));
        for (const auto& b : pairs) {
            const Scalar f = b.sign * meas.of_dual(b, n) / meas.of_primal(b, n);
            const int si = sd::stratum_index(b.axes | (1u << b.nb), n);
            for (int c = 0; c < r; ++c) a[l.index(b.q[0], b.q[1], b.q[2], s.s[si][c])] = f * xv.at(b.p, b.axes, c, n);
        }
        DECLIB_PETSC(VecRestoreArray(yl, &a));
        y.mark_boundary_values_set();
        return;
    }

    // Values of y on primal boundary cells: the partners of each cell are
    // gathered, sum_F s x_F, divided by sum_F |sigma'_F|, times |sigma|.
    const Scalar swap = ((k * (n - 1 - k)) % 2) ? -1 : 1;
    const HostValues xv(x, n);
    DM ydm = range_->dm();
    const auto l = sd::local_layout(ydm);
    const auto s = sd::slots_of(ydm, n);
    Vec loc;
    DECLIB_PETSC(DMGetLocalVector(ydm, &loc));
    DECLIB_PETSC(VecSet(loc, 0));
    PetscInt size;
    DECLIB_PETSC(VecGetLocalSize(loc, &size));
    std::vector<Real> total(static_cast<std::size_t>(size), 0);
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(loc, &a));
    for (const auto& b : pairs) {
        const int si = sd::stratum_index(b.axes, n);
        const int dsi = b.axes | (1u << b.nb);
        for (int c = 0; c < r; ++c)
            a[l.index(b.p[0], b.p[1], b.p[2], s.s[si][c])] += b.sign * xv.at(b.q, dsi, c, n);
        total[static_cast<std::size_t>(l.index(b.p[0], b.p[1], b.p[2], s.s[si][0]))] += meas.of_dual(b, n);
    }
    for (const auto& b : pairs) {
        const int si = sd::stratum_index(b.axes, n);
        const Real t = total[static_cast<std::size_t>(l.index(b.p[0], b.p[1], b.p[2], s.s[si][0]))];
        if (t == 0) continue; // already scaled
        const Real f = meas.of_primal(b, n) / t;
        for (int c = 0; c < r; ++c) a[l.index(b.p[0], b.p[1], b.p[2], s.s[si][c])] *= swap * f;
        total[static_cast<std::size_t>(l.index(b.p[0], b.p[1], b.p[2], s.s[si][0]))] = 0;
    }
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    DECLIB_PETSC(VecSet(y.global_vec(), 0));
    DECLIB_PETSC(DMLocalToGlobal(ydm, loc, INSERT_VALUES, y.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(ydm, &loc));
}

Form BoundaryHodgeStar::operator()(const Form& x) const
{
    Form y(range_);
    apply(x, y);
    return y;
}

// ------------------------------------------------------------ boundary pairing

BoundaryTopologicalPairing::BoundaryTopologicalPairing(SpacePtr space) : left_(std::move(space))
{
    check_boundary_space(*left_, "BoundaryTopologicalPairing");
    right_ = partner(*left_, left_->type().bundle.dual());
}

std::shared_ptr<const BoundaryTopologicalPairing> BoundaryTopologicalPairing::create(SpacePtr space)
{
    if (!space) throw Error("BoundaryTopologicalPairing::create: null space");
    return std::shared_ptr<const BoundaryTopologicalPairing>(new BoundaryTopologicalPairing(std::move(space)));
}

const SpacePtr& BoundaryTopologicalPairing::left() const noexcept { return left_; }

const SpacePtr& BoundaryTopologicalPairing::right() const noexcept { return right_; }

Scalar BoundaryTopologicalPairing::operator()(const Form& alpha, const Form& beta) const
{
    if (!alpha.space().same_type_as(*left_) || !beta.space().same_type_as(*right_))
        throw TypeError("BoundaryTopologicalPairing: forms do not match the paired spaces");
    const int n = left_->manifold().dimension();
    const int r = left_->type().bundle.rank();
    const bool left_primal = left_->cells().complex == Complex::Primal;
    const Form& p = left_primal ? alpha : beta; // trace
    const Form& d = left_primal ? beta : alpha; // boundary data
    const int k = p.type().degree;
    const Scalar swap = left_primal || ((k * (n - 1 - k)) % 2 == 0) ? 1 : -1;
    const HostValues pv(p, n), dv(d, n);
    Scalar sum = 0;
    for (const auto& b : sd::boundary_pairs(left_->dm(), n, k))
        for (int c = 0; c < r; ++c)
            sum += b.sign * pv.at(b.p, b.axes, c, n) * dv.at(b.q, b.axes | (1u << b.nb), c, n);
    return swap * allreduce(sum, comm_of(*left_));
}

// ------------------------------------------------------ boundary inner product

BoundaryInnerProduct::BoundaryInnerProduct(SpacePtr space, HodgeScheme scheme) : space_(std::move(space))
{
    star_ = BoundaryHodgeStar::create(space_, scheme);
    pairing_ = BoundaryTopologicalPairing::create(space_);
}

std::shared_ptr<const BoundaryInnerProduct> BoundaryInnerProduct::create(SpacePtr space, HodgeScheme scheme)
{
    if (!space) throw Error("BoundaryInnerProduct::create: null space");
    return std::shared_ptr<const BoundaryInnerProduct>(new BoundaryInnerProduct(std::move(space), scheme));
}

const SpacePtr& BoundaryInnerProduct::space() const noexcept { return space_; }

Scalar BoundaryInnerProduct::operator()(const Form& alpha, const Form& beta) const
{
    if (!alpha.space().same_type_as(*space_) || !beta.space().same_type_as(*space_))
        throw TypeError("BoundaryInnerProduct: forms do not match the space");
    // <alpha, star beta>; the fiber is contracted with the Euclidean metric, so
    // the star's range (same bundle) is read in place of the dual bundle.
    const Form sb = (*star_)(beta);
    const int n = space_->manifold().dimension();
    const int r = space_->type().bundle.rank();
    const bool primal = space_->cells().complex == Complex::Primal;
    const Form& p = primal ? alpha : sb;
    const Form& d = primal ? sb : alpha;
    const int k = p.type().degree;
    const Scalar swap = primal || ((k * (n - 1 - k)) % 2 == 0) ? 1 : -1;
    const HostValues pv(p, n), dv(d, n);
    Scalar sum = 0;
    for (const auto& b : sd::boundary_pairs(space_->dm(), n, k))
        for (int c = 0; c < r; ++c)
            sum += b.sign * pv.at(b.p, b.axes, c, n) * dv.at(b.q, b.axes | (1u << b.nb), c, n);
    return swap * allreduce(sum, comm_of(*space_));
}

} // namespace declib
