// Internal: the collocation Hodge star (HodgeScheme::Collocation) on
// structured grids: the mass matrix by quadrature at the staggered points,
// the cross-paired star between cell integrals and its cross pairing, on
// periodic and bounded axes.
#pragma once

#include <array>
#include <memory>
#include <utility>
#include <vector>

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/geometry/material.hpp"
#include "declib/operators/hodge_star.hpp"
#include "stag/galerkin.hpp"

namespace declib::detail {

// Throws TypeError unless the collocation star of `order` can be built on
// `geometry` with the layout of `dm`: orders 4 and 6, a rectilinear or
// structured mapped geometry with reference-centre dual vertices, every
// periodic axis with at least `order` cells and every bounded axis with the
// UniformPrimal or UniformDual layout and at least the number of cells of
// its wall tables (collocation_tables.hpp: 10 at order 4, 14 and 19 at
// order 6). Materials of every kind are accepted (a tensor whose reading
// does not apply throws in material_proxy()).
void check_collocation(DM dm, const Geometry& geometry, int order);

// The one-dimensional operators of an axis, in wall units: S (edge
// integrals to the values at the points), S~ (dual edge integrals to the
// values at the vertices), the interpolations between vertices and points,
// the norms and the Chebyshev iteration for S~. On a bounded axis the
// points are the low wall, the N cell centres and the high wall (point j
// sits at the extended cell j - 1); on a periodic axis the N cell centres.
struct CollocationAxis {
    using Rows = std::vector<std::vector<std::pair<int, Real>>>;
    int N = 1;
    bool periodic = true;
    Real h = 1;
    int np = 1; // points
    int nv = 1; // vertices
    std::vector<Real> xp, xv;
    std::vector<Real> hc, hn;
    Rows S;   // per point: (edge, weight)
    Rows St;  // per vertex: (vertex, weight)
    Rows Ixc; // per point: (vertex, weight)
    Rows Icx; // per vertex: (point, weight)
    Real lo = 1, hi = 1;
    int terms = 0;
    Real ilo = 1, ihi = 1; // the Chebyshev iteration for S_int (the rows of S at the cell centres)
    int iterms = 0;
    [[nodiscard]] int point_cell(int j) const { return periodic ? j : j - 1; }
    [[nodiscard]] bool wall(int j) const { return !periodic && (j == 0 || j == np - 1); }
};

// The pieces of the collocation star between primal k-forms (dofs in the
// layout of `xdm`) and the dual (n-k)-forms on the dual cells of the same
// primal strata (layout of `ydm`), with `ncomp` fiber components.
//
// For cells spanning the axes A the construction runs on the points of the
// cells: along an axis of A the points of S (the cell centres and, on a
// bounded axis, the two walls), along the others the vertices. With the
// one-dimensional operators of collocation_tables.hpp and the Sbp tables
// (S from edge integrals to point values, its dual factor S~ from dual edge
// integrals to vertex values, the norms Hc and Hn, on a periodic axis S =
// S~ = D and Hc = Hn = 1):
//
//   G  = prod_{a in A} S_a / h_a          cochain to point values
//   T                                      the metric point stencil (below)
//   H  = prod_{a in A} Hc_a h_a  prod_{b not in A} Hn_b h_b
//   M  = G^T H T G                         mass matrix
//   star = prod_{b not in A} h_b S~_b^{-1}  T G      (cross-paired)
//   P^T  = G^T H prod_{b not in A} S~_b / h_b         so that P^T star = M.
//
// T holds kappa_AB = sqrt(g) det(g^{-1}[A, B]) (with the material inside:
// a scalar multiplies it, a tensor acts on the proxy `proxy`, see
// metric_kappa()), read at the points through grid_jacobian(). With E_A
// bringing every component to the points of component A (its own untouched,
// the others by the interpolation I between vertices and points along the
// two axes in which the components differ) and m the number of components:
//
//   Averaged    T_AA = kappa_AA at the component's own points,
//               T_AB = (kappa_AB(x_A) I + I kappa_AB(x_B)) / 2;
//   Collocated  T = (1/m) sum_A E_A^T kappa(x_A) E_A   (in the H-adjoint);
//   Split       T = diag(s)/m + (1/m) sum_A E_A^T kappa_r(x_A) E_A, with
//               s_A = 1/(kappa^{-1})_AA and kappa_r = kappa - diag(s)/m.
//
// H T is symmetric because the interpolations are adjoint in the norms
// (Hc Ixc = (Hn Icx)^T); the last two are positive definite on every valid
// map (kappa_r is positive semidefinite since kappa^{-1} <= m diag(kappa^{-1})).
//
// The points of S on the walls are the extended dual boundary cells of the
// dual form: the cross-paired star writes its values there as the natural
// boundary data of its result, and the points on the edges and corners of
// the box into the cells beyond those walls of the local vector; P^T reads
// the same values.
//
// With the metric on the dual side (`side` Complex::Dual) the same points
// carry the dual construction: kappa~ = kappa^{-1} pointwise (the compound of
// g is the inverse of the compound of g^{-1}) in the stencil T~ (Averaged only
// for now), and with E^T keeping the points off the walls along A and S_int =
// E^T S its square block on them,
//
//   G~ = prod_{b not in A} S~_b / h_b  J    dual cochain to point values (J:
//                                            the sign s of the stratum)
//   M~ = G~^T E^T (H T~) E G~               dual mass matrix (here G is G~)
//   star~ = (-1)^{k(n-k)} prod_{a in A} h_a S_int,a^{-1} E^T T~ G~
//
// so that P star~ = (-1)^{k(n-k)} s M~ in the cross pairing P of the primal
// side with its wall rows left out. The wall points of G~ along A carry the
// natural data of the dual form, which T~ reads through its cross terms
// (mass_boundary() for M~). The solves with S_int are fixed Chebyshev
// polynomials (interior_* of collocation_tables.hpp).
//
// G, T and the S~ pieces are assembled with global COO indices, rows owned
// by this rank, and held as Kokkos matrices; M = G^T (H T) G and R = T G
// are applied factored (one product each), never assembled except by
// mass(). The positivity check runs on the factored M (diagonal dominance
// of |G|^T |H T| |G|, else a Lanczos estimate). Collective.
// Throws TypeError as check_collocation(), and when M of the Averaged
// stencil with cross terms fails the positivity check of the metric-averaged
// star.
class CollocationOperators {
public:
    // MassOnly (or the Mass bit): the factored mass matrix; Forward: the
    // forward cross-paired star; Pairing: the cross pairing.
    enum Parts : unsigned { MassOnly = 0, Forward = 1, Pairing = 2, Mass = 4 };
    // Whether these operators hold every part of `parts`.
    [[nodiscard]] bool has(unsigned parts) const noexcept
    {
        const unsigned want = parts == MassOnly ? Mass : parts;
        return (parts_ & want) == want;
    }

    // `side` Complex::Dual builds the star with the metric on the dual side
    // (below): then `xdm` is the layout of the dual forms (the source of the
    // sparse star), `ydm` that of the primal k-forms, `material` the
    // material of the primal-side reading (its kappa is inverted), and
    // `parts` holds Mass and Forward only.
    CollocationOperators(DM xdm, DM ydm, const Geometry& geometry, int k, int ncomp, int order, MetricStencil stencil,
                         const Material* material, GalerkinProxy proxy, unsigned parts,
                         Complex side = Complex::Primal);
    ~CollocationOperators();
    CollocationOperators(const CollocationOperators&) = delete;
    CollocationOperators& operator=(const CollocationOperators&) = delete;

    // The mass-form star: s M (rows in the layout of ydm, columns of xdm,
    // s = complement_sign of the cell axes, the sign of the diagonal star),
    // or the symmetric M without `row_signs`, assembled by MatPtAP on each
    // call. The caller owns it.
    [[nodiscard]] Mat mass(MatType type, bool row_signs) const;
    // y = s M x (or M x, or the transpose M s y), factored: G, then H T, then
    // G^T, without assembling M (2 to 25 times faster in 3D, the most for
    // 2-forms at order 6). x and y global vectors of xdm / ydm.
    void mass_apply(Vec x, Vec y, bool row_signs, bool transpose) const;
    // The diagonal of s M (or M) into d (a global vector).
    void mass_diagonal(Vec d, bool row_signs) const;

    // The mass matrix as a sum of squares at places of the grid
    // (primal side, one component, Parts::Mass): M = (L G)^T (L G), with a
    // row of L per square, and `V` (rows of L, columns the 0-forms of
    // `vdm` on the primal vertices) the share of each vertex in the place
    // of a square: nonnegative rows that sum to one. Without cross terms a
    // square is a point. Collocated and Split have the squares of the
    // factored kappa (kappa_r) at each point; Averaged those of
    // dominant_squares(), which needs H T to be diagonally dominant.
    // The caller owns the three matrices. Collective.
    void squares(DM vdm, Mat* G, Mat* L, Mat* V) const;

    // y = s star x (Parts::Forward): x and y global vectors; the values on
    // the extended dual boundary cells are added to the ghosted local vector
    // `ylocal` of y (no ghost exchange; zero there before) unless it is null.
    void forward(Vec x, Vec y, Vec ylocal) const;
    // x = (s star)^T y: the owned values of y (global) and, unless `ylocal`
    // is null, the data of y on the extended dual boundary cells that this
    // rank writes in forward() (its ghosted local vector).
    void forward_transpose(Vec y, Vec ylocal, Vec x) const;

    // The cross pairing P (Parts::Pairing), rows in the layout of ydm and
    // columns of xdm: (P x)_i pairs with the dual cochain value y_i. The
    // caller owns it.
    [[nodiscard]] Mat pairing(MatType type) const;
    // P^T, rows in the layout of xdm and columns of ydm.
    [[nodiscard]] Mat pairing_transpose(MatType type) const;
    // The wall columns of P^T: P^T y gains these entries applied to the
    // ghosted local vector of y (rows: global indices of the layout of xdm).
    [[nodiscard]] const GalerkinBoundary& pairing_boundary() const noexcept { return boundary_; }

    // Metric on the dual side: x = star~ y (Parts::Forward), from the dual
    // forms y (global vector; `ylocal` its ghosted local vector with the
    // natural data, or null for zero data) to the primal k-forms x.
    void dual_forward(Vec y, Vec ylocal, Vec x) const;
    // The transpose of its linear part, y = (star~)^T x, and, unless
    // `ylocal` is null, the transpose of its data part added to the cells
    // outside the domain of `ylocal` (each rank its own wall points).
    void dual_forward_transpose(Vec x, Vec y, Vec ylocal) const;
    // Metric on the dual side: the data part of the mass matrix, L, with
    // M~ y + L g the pairing P star~ y up to the row signs (g the natural
    // data of y; rows: global indices of the layout of xdm, columns: the
    // ghosted local vector of the dual forms).
    [[nodiscard]] const GalerkinBoundary& mass_boundary() const noexcept { return lift_; }
    // Whether the dual-side star reads natural data (cross terms of T~ next
    // to a bounded axis).
    [[nodiscard]] bool dual_reads_data() const noexcept { return dual_reads_; }
    // The row signs of the Mass star (s on the primal side, (-1)^{k(n-k)} s
    // on the dual side) into d (a global vector).
    void row_signs(Vec d) const;
    [[nodiscard]] Complex side() const noexcept { return side_; }

    // What the generated kernels are written from
    // (src/operators/collocation_chain.hpp): the one-dimensional operators
    // of each axis, the strata A of k-cells in the order of the components
    // of kappa, the fiber components, the metric stencil, and whether T
    // couples the components.
    [[nodiscard]] const std::array<CollocationAxis, 3>& axes() const noexcept;
    [[nodiscard]] const std::vector<unsigned>& strata() const noexcept;
    [[nodiscard]] int components() const noexcept;
    [[nodiscard]] MetricStencil stencil() const noexcept;
    [[nodiscard]] bool cross() const noexcept;
    // kappa (kappa~ on the dual side; kappa_r for Split with cross terms,
    // whose s goes to `s`) at the points given by their strata and three
    // point or vertex numbers each.
    void point_metric(const std::vector<unsigned>& strata, const std::vector<int>& points, std::vector<Real>& kappa,
                      std::vector<Real>& s) const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
    unsigned parts_ = 0;
    Complex side_ = Complex::Primal;
    bool dual_reads_ = false;
    Mat pairing_ = nullptr;
    GalerkinBoundary boundary_;
    GalerkinBoundary lift_;
};

// A matrix from its entries (global rows and columns; repeated ones add up);
// PETSc may reorder `ri`, `ci`. Collective.
Mat coo_matrix(MPI_Comm comm, PetscInt rows, PetscInt cols, std::vector<PetscInt>& ri, std::vector<PetscInt>& ci,
               std::vector<PetscScalar>& v, MatType type);

// A symmetric matrix C (AIJ) as a sum of squares, C = L^T L, when
// D^{-1/2} C D^{-1/2} (D its diagonal) is diagonally dominant: one square
// |s| (g_a + sgn(s) g_b)^2 of the scaled unknowns per pair and what is left
// of the diagonal. `P` holds the share of each vertex in the place of an
// unknown (rows: unknowns); a pair takes the mean of its two (V, as in
// CollocationOperators::squares()). Returns false, with nothing built,
// where C is not dominant; `worst` is the largest scaled off-diagonal row
// sum. The caller owns L and V. Collective.
bool dominant_squares(Mat C, Mat P, Mat* L, Mat* V, Real& worst);

// The share of each primal vertex in the k-cells of `dm` (primal, one
// component): the mean of the vertices of a cell. Rows in the layout of
// `dm`, columns in that of the 0-forms of `vdm`.
Mat vertex_shares(DM dm, DM vdm, int k);

// The assembled mass-form collocation star s M of CollocationOperators
// (or M without `row_signs`).
Mat collocation_star(DM xdm, DM ydm, const Geometry& geometry, int k, int ncomp, int order, MetricStencil stencil,
                     const Material* material, GalerkinProxy proxy, MatType type, bool row_signs = true);

// The mass matrix of the collocation star on one boundary face (normal
// axis nb, low or high wall) for primal boundary kc-cells: the
// (n-1)-dimensional construction on the face grid with the surface metric,
// kappa = sqrt(det g_F) det(g_F^{-1})_AB of the tangential axes, read at the
// face points through grid_jacobian(), and the metric stencil `stencil`.
// The cells of the face are numbered locally (`cells`: axes and index in
// the domain grid) and `rows` holds M_F row by row. The whole face is built
// on every rank that calls it.
struct FaceCell {
    unsigned axes = 0;
    int p[3] = {0, 0, 0};
};
struct FaceMass {
    std::vector<FaceCell> cells;
    std::vector<std::vector<std::pair<int, Real>>> rows;
};
FaceMass collocation_face_mass(const Geometry& geometry, int nb, bool high, int kc, int order, MetricStencil stencil);

} // namespace declib::detail
