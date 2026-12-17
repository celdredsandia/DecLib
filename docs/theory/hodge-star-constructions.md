# Hodge stars between primal and dual grids

A discrete Hodge star maps cochains on one grid to cochains on the other.
This page sets out the ways to build one from a basis on each grid, when
those ways give the same matrix, and why a star of order higher than two
cannot be sparse, symmetric and a map between cell integrals all at once on
a curvilinear or bounded grid. It then places each star of DecLib++ in
that picture and ends with how the stars are used in practice. The stars themselves are described in
{doc}`../user-guide/linear-operators`.

## Setting

Take the primal $k$-cells $\sigma_i$ and the dual $(n-k)$-cells
$\tilde\sigma_i$ that cross them, one for one. Four maps connect forms and
cochains:

- the **reduction** (de Rham map) $R$ sends a $k$-form to its integrals
  over the primal cells, $(R\alpha)_i = \int_{\sigma_i} \alpha$, and
  $\tilde R$ does the same for $(n-k)$-forms on the dual cells;
- the **reconstruction** $I$ sends a cochain to a form,
  $I c = \sum_j c_j W_j$, with basis forms that satisfy
  $\int_{\sigma_i} W_j = \delta_{ij}$, so that $R I = 1$. The dual grid has
  its own reconstruction $\tilde I c = \sum_j c_j \tilde W_j$ with
  $\tilde R \tilde I = 1$.

This is the framework of Kreeft, Palha and Gerritsma (2011), and Bochev
and Hyman (2006) use the same two maps. Two matrices follow from the
bases:

```{math}
M_{ij} = \int W_i \wedge \star W_j = (W_i, W_j)_{L^2},
\qquad
P_{ij} = \int \tilde W_i \wedge W_j .
```

The mass matrix $M$ is symmetric positive definite and carries the metric.
The cross pairing $P$ needs no metric at all. The pairing signs of
{ref}`orientation-conventions`, which the library stores as a diagonal
factor, are left out on this page.

## Three stars from one pair of bases

**Reduction star.** Reconstruct on the primal grid, apply the continuum
star, integrate over the dual cells:

```{math}
S_R = \tilde R \star I, \qquad (S_R)_{ij} = \int_{\tilde\sigma_i} \star W_j .
```

It needs only the primal basis. Its values are cell integrals on both
grids, and it is as sparse as the basis is local. Nothing makes it
symmetric.

**Projection star.** Ask instead for the dual cochain whose reconstruction
agrees with $\star I c$ when both are integrated against every primal basis
form:

```{math}
\int W_i \wedge \tilde I (S_P c) = \int W_i \wedge \star I c
\quad \text{for all } i
\qquad\Longleftrightarrow\qquad
P^T S_P = M, \quad S_P = P^{-T} M .
```

Its values are again cell integrals on both grids, and it is symmetric in
the cross pairing: $b^T P^T S_P c = b^T M c$. Applying it takes a solve
with $P$, and $P^{-1}$ is dense even when $P$ is sparse. Testing against
the dual basis in $L^2$ instead gives the other projection star,
$\tilde M^{-1} P$ with $\tilde M$ the mass matrix of the dual basis, in
which the dual grid carries the metric.

**Mass star.** Use the mass matrix itself, $S_M = M$. It is sparse for a
local basis and symmetric positive definite in the cell-by-cell pairing
$b^T S_M c$. Its values are not integrals over dual cells. They are the
basis-weighted integrals $\int W_i \wedge \star\alpha$, which agree with
$\int_{\tilde\sigma_i} \star\alpha$ only to second order, whatever the
order of the basis.

The mass star and the projection star describe the same $(n-k)$-form in two
bases of the dual space. The forms $W^*_j = \sum_l \tilde W_l (P^{-T})_{lj}$
are biorthogonal to the primal basis, $\int W_i \wedge W^*_j = \delta_{ij}$,
and

```{math}
\sum_j (S_M c)_j\, W^*_j = \sum_l (S_P c)_l\, \tilde W_l ,
\qquad S_P = P^{-T} S_M .
```

So the choice between them is a choice of what the dual numbers mean:
coefficients of the biorthogonal basis, with a sparse star, or integrals
over dual cells, with a solve. Both describe the same projection of
$\star I c$ onto the span of the $\tilde W_j$, not $\star I c$ itself
(see {ref}`exact-commuting-bases` for a biorthogonal basis that holds
$\star I c$ exactly).

## Exact commuting

The reduction star and the projection star coincide when the star of every
primal basis form lies in the dual space, that is when there is a matrix
$S$ with

```{math}
\star I = \tilde I S .
```

Applying $\tilde R$ gives $S = S_R$, and integrating against $W_i$ gives
$P^T S = M$, so $S = S_P$. If the same holds from the dual grid to the primal
one, with a matrix $\tilde S$, then
$\star\star I = \star \tilde I S = I \tilde S S$, so
$\tilde S S = (-1)^{k(n-k)}$: the two discrete stars are exact inverses up
to sign.

The chain collocation method of Rufat et al. (2014) is this case. Its stars are
defined as $\tilde R \star I$ with global trigonometric bases on periodic
grids and Chebyshev bases on bounded ones, and the dual basis is built from
the primal one so that the two stars are exact inverses. The price is that
the bases are global, so the stars are dense (they are applied with fast
Fourier transforms).

## Weak commuting

With local bases the relation $\star I = \tilde I S$ generally has no
solution, and the projection star imposes it weakly, against the primal
basis forms. This is how the primal-dual finite element scheme of
Thuburn and Cotter (2015) passes between its primal and dual spaces: the dual degrees of
freedom are integrals over dual cells and edges, and a dual field is
defined by agreeing with the primal one against every primal test function.
The reduction star and the projection star then differ by the projection
error, which is of the order of the bases.

For a compactly supported high-order basis on a curvilinear grid, such as
splines or the Galerkin difference functions of Banks and Hagstrom
(2016), exact
commuting fails for two reasons: the metric of the map sits inside
$\star W_j$, and the dual basis has its breakpoints at the dual vertices,
not at the primal ones. Treating the whole grid as one element of a
spectral method gives the right picture: there are no element boundaries,
and $P^{-1}$ couples every cell as the dense star of a spectral element
couples every node in it. Two things are easier than in a spectral
element. $M$ and $P$ are banded. And because $P$ is metric-free, on a
tensor-product grid each of its blocks (one per set of axes spanned by the
cells) is a Kronecker product of one-dimensional banded matrices, so the
solve reduces to banded solves along each axis.

**What weak commuting keeps, and what it loses.** Exact commuting is four
relations: both reconstructions commute with $d$
($d I = I d$, $\tilde d \tilde I = \tilde I \tilde d$), and both commute with
the star ($\star I = \tilde I S$, $\star \tilde I = I \tilde S$). Together
they give, for free, that the reduction star equals the projection star,
that $S R \alpha = \tilde R \star \alpha$ exactly for every discrete form
$\alpha = I c$, that the star built from the dual side is the exact inverse
of the one built from the primal side, and that testing against the dual
basis gives the same star as testing against the primal one. The last
statement is a relation between the two mass matrices: the projection star
$P^{-T} M$, with the primal grid carrying the metric, equals the projection
star $\tilde M^{-1} P$, with the dual grid carrying it, which up to the
pairing signs reads

```{math}
M = P^T \tilde M^{-1} P ,
```

that is, the Gram matrix of the primal basis is the Gram matrix of the dual
basis carried over by the cross pairing. A cross-paired star (the MGD and
collocation `CrossPaired` variants below) keeps the following exactly:

- weak commuting, $P^T S = M$: the residual $\star I c - \tilde I S c$ is
  orthogonal to every primal basis form;
- symmetry and positivity in the cross pairing, $b^T P^T S c = b^T M c$;
- commuting with $d$ on both grids, so that the pairing satisfies
  $P_k^T \tilde d = \pm d^T P_{k+1}^T$ (at walls up to the wall values of
  the dual form, which are natural data) and the codifferential is exactly
  $M_{k-1}^{-1} d^T M_k$;
- $\star\star = (-1)^{k(n-k)}$, but by construction: the star in the other
  direction is defined as the inverse, not built from the dual basis.

It keeps the rest only to the order of the bases: $P^T \tilde M^{-1} P$
differs from $M$, so the projection stars with the primal and with the
dual grid carrying the metric are two different matrices;
$S R (I c) - \tilde R \star (I c)$ is not zero even for a discrete form;
and the reduction star differs from the projection star by the projection
error. The causes are those above: the breakpoints of the dual basis sit
at the dual vertices, so $\star W_j$ leaves the dual space even on a
uniform periodic grid (already for the Whitney forms); on a map the metric
$\sqrt g\, g^{-1}$ inside $\star W_j$ is not piecewise polynomial at all;
at walls the interpolants are one-sided and the dual basis includes the
functions of the extended boundary cells. The collocation star adds its
quadrature: it has no explicit reconstruction (the deconvolution to point
values plays that part), $M$ samples the metric at points, and the cross
terms of the metric go through midpoint interpolation, each exact only on
polynomials of the degree of the stencils. On a uniform affine grid $M$
and $P$ commute and the star is symmetric in both pairings, but
$\star I = \tilde I S$ still fails.

(exact-commuting-bases)=
### Bases that commute exactly

Exact commuting in both directions needs the star to carry the primal
complex onto a complex: $\star V_k$ must be the dual space of degree
$n - k$, and the dual spaces must be closed under $d$. The second condition
says that the codifferential $\delta = \pm \star d \star$ maps $V_k$ into
$V_{k-1}$. Piecewise polynomials and splines do not satisfy it once the
metric varies, so no choice of local basis fixes all of the above. The
known constructions each give up one property.

- **Chain collocation** (Rufat et al., 2014). On a flat periodic domain
  the trigonometric spaces are closed under $d$ and under the star, the
  dual basis is the staggered copy of the primal one, and every relation
  holds exactly, with cell integrals on both grids; the bounded version
  builds a Chebyshev dual basis to the same end. It fixes the breakpoints
  and the walls, at the price of global bases and dense stars. It does not
  fix the metric: on a curved map $\star W_j$ is a trigonometric polynomial
  times $\sqrt g\, g^{-1}$, outside the space, and commuting is weak again
  (to spectral accuracy).
- **Algebraic dual polynomials** (Jain et al., 2021). Take as the dual
  space the star of the primal one, with the biorthogonal basis
  $\hat W_j = \sum_l \star W_l\, (M^{-1})_{lj}$, so that
  $\int W_i \wedge \hat W_j = \delta_{ij}$. Then
  $\star I c = \sum_l c_l \star W_l = \sum_j (M c)_j \hat W_j$ exactly, on
  every map and up to every wall: the star is the sparse mass matrix and
  commutes exactly in both directions, the other direction being
  $\pm M^{-1}$. The dual derivative is $d^T$, exact as a matrix. Two
  things are given up. The dual numbers are the basis-weighted integrals
  $\int W_i \wedge \star\alpha$, not integrals over dual cells, so there is
  no geometric dual grid behind them and they agree with dual cell
  integrals only to second order (the mass star row of the table below).
  And the dual space, which depends on the metric, is not closed under
  $d$, so the dual reconstruction commutes with $d$ only weakly: $d^T$
  represents the $L^2$ adjoint of $d$, not the derivative of
  $\sum_j b_j \hat W_j$. This is the `Mass` variant of the MGD and
  collocation stars read in this basis: it differs from the biorthogonal
  basis $W^*_j$ of the previous section, which lies in the span of the
  $\tilde W_j$ and represents only the projection of $\star I c$.
- **Eigenform bases.** On any compact Riemannian manifold the Hodge
  Laplacian commutes with $d$, $\delta$ and $\star$, so a space spanned by
  its eigenforms, taken in families that $d$ and $\delta$ map into each
  other (a coexact eigenform of degree $k$ together with its derivative in
  degree $k + 1$), is closed under all three. If such families can be
  picked with the numbers of cells as dimensions, and the reduction is
  invertible on them, all four relations hold exactly on a curved map,
  with cell integrals on both grids. This is chain collocation with the
  metric included, in principle. It needs the eigenforms of the map
  itself, a harder problem than the one the star is meant to help solve,
  and it is the most global of the three.

So exact commuting with local bases forces dual numbers that are not cell
integrals (the algebraic dual), and keeping cell integrals on both grids
forces global bases that see the metric (eigenforms) or a flat geometry
(chain collocation). This is the same choice as in the table of the next
section, seen from the side of the reconstructions: the cross-paired stars
keep cell integrals and local bases, and commute weakly.

## Symmetry and the limit of second order

A star $S$ is symmetric in the cell-by-cell pairing when
$b^T S c = c^T S b$, the property that makes the discrete inner product
symmetric and the codifferential the adjoint of $d$. Suppose such a star
also maps cell integrals to cell integrals, with residual
$r(u) = S R u - \tilde R \star u$. Then for any two forms

```{math}
R v \cdot r(u) - R u \cdot r(v) = B(u, v) - B(v, u),
\qquad
B(v, u) = \sum_i \int_{\sigma_i} v \int_{\tilde\sigma_i} \star u .
```

The right-hand side depends on the cells alone. So the residual of a
symmetric star can be no smaller than the asymmetry of the pairing of
exact cell integrals.

On a uniform periodic grid $B$ is exactly symmetric. On a smooth map it is
not. In one dimension, with $x = \Phi(s)$, uniform spacing $h$ in $s$,
primal vertices at $\Phi(s_i)$ and dual vertices at $\Phi(s_{i+1/2})$,

```{math}
B(v, u) - B(u, v) = \pm \frac{h^2}{24} \int \Phi''(s)\,
\big(v\, \partial_s u - u\, \partial_s v\big)\, ds + O(h^4),
```

where $u$ and $v$ stand for the coefficient functions, with the upper sign for $k = 0$ (vertex values against dual cell integrals)
and the lower for $k = 1$ (primal cell integrals against dual vertex
values). The asymmetry is spread over the whole domain, not confined to a
layer. Walls give a term of the same order from the cut cells. A mapped
grid stretched along one axis reduces to this case, so the same holds in
every dimension.

Moving the vertices does not remove it. Shifting the dual vertices by
$\beta h^2 \Phi''/\Phi'$ in $s$ relative to the primal ones multiplies the
leading term by $1 + 24\beta$ for $k = 0$ and by $1 - 24\beta$ for $k = 1$.
One degree can be made symmetric to fourth order, never both.

A star can therefore have two of these three properties above second
order, on a curvilinear or bounded grid:

```{list-table}
:header-rows: 1
:widths: 28 24 24 24

* -
  - sparse
  - symmetric
  - cell integrals on both grids
* - reduction star $S_R$
  - yes
  - no
  - yes
* - projection star $S_P$
  - no (a solve with $P$)
  - yes, in the pairing $P$
  - yes
* - mass star $S_M$
  - yes
  - yes
  - no (basis-weighted integrals)
```

## Staggered finite differences at a wall

Staggered finite difference operators fit the same picture once the exact
$d$ is factored out of them. A difference operator that annihilates
constants is a reconstruction applied after a difference. In one dimension,
a derivative from the vertices to the cell centres is $D = S\,d$, where $d$
takes differences along the primal edges and $S$ maps edge integrals to
point values at the cell centres. The centres are the dual vertices, so $S$
is a star from primal 1-cochains to dual 0-cochains. In the same way a
derivative from the centres and the two wall points to the vertices is
$G = \tilde S\, \tilde d$, with $\tilde d$ the differences along the dual
edges, the half dual cells at the walls included, and $\tilde S$ a star
from dual 1-cochains to primal 0-cochains.

The two operators are tied by a discrete integration by parts with
diagonal weights, $H_c$ at the centres and $H_v$ at the vertices ($Q$ and
$P$ in the mimetic literature):

```{math}
(D v)^T H_c\, f + v^T H_v\, (G f) = f^T B_\partial\, v .
```

Away from walls on a uniform grid every family uses the same centred
stencils, which are symmetric because the pairing of cell integrals is.
The families differ in the rows next to a wall, where the limit of the
previous section forces a choice.

**Summation by parts.** Staggered summation-by-parts operators
(O'Reilly et al., 2017) require $B_\partial$ to be the exact boundary
operator, $f^T B_\partial v = v_N f_N - v_0 f_0$. Then $G$ is the adjoint
of $D$, and the star that appears in the Laplacian is $S^T H_c S$: a mass
star evaluated by quadrature, in the third row of the table. It is sparse
and symmetric, and the discrete Gauss theorem is exact. In exchange the
norm weights replace the measures of the dual cells, and the rows next to
a wall have half the order of the interior.

**Castillo–Grone.** The mimetic operators of Castillo and Grone (2003),
and those of Corbino and Castillo (2020), which have no free parameters,
keep the order of the interior in every row instead. Their $S$ and
$\tilde S$ are reduction stars, in the first row of the table: local
polynomial reconstructions, one-sided next to a wall, that map cell
integrals to point values to the full order. They are not symmetric, so
$D$ and $G$ cannot be exact adjoints. The weights are chosen to confine
the defect to the walls, and it appears as a boundary operator that is no
longer the exact one. At second order, where $D$ is the two-point
difference, the wall row of $G$ is $(-8/3,\ 3,\ -1/3)/h$ and
$H_v = h\,\mathrm{diag}(3/8,\ 9/8,\ 1,\ \dots,\ 1,\ 9/8,\ 3/8)$,

```{math}
f^T B_\partial\, v = v_N f_N - v_0 f_0
+ \tfrac18 (v_1 - v_0)(f_{3/2} - f_{1/2})
- \tfrac18 (v_N - v_{N-1})(f_{N-1/2} - f_{N-3/2}) .
```

The extra terms are of second order, and the column sums of $B_\partial$
are those of the exact operator, so the total of $D v$ is still
$v_N - v_0$. This is the extended Gauss theorem of the mimetic literature:
global conservation is exact, and integration by parts against a
non-constant $f$ holds to the order of the scheme. The discrete Laplacian
$D G$ is not self-adjoint in the weighted inner products. On curvilinear grids the same operators and weights
are scaled by Jacobian factors, and the identity keeps this form
(Boada et al., 2024).

For comparison, the diagonal star is the closure with the dual cell
measures $h\,(1/2,\ 1,\ \dots,\ 1,\ 1/2)$ as $H_v$ and the wall row
$2\,(f_{1/2} - f_0)/h$: integration by parts is exact and the wall row is
first order. The wall closures of the high-order star in DecLib++ make
the first choice, symmetry, with the cell measures of the layout in place
of free norm weights.

## The stars of DecLib++

The table places every star of the library in the picture above. The last
column is the convergence order of the Poisson problem for 0-forms on a
bounded grid, which compares the stars on the same footing whatever their
dual cochains hold.

```{list-table}
:header-rows: 1
:widths: 22 16 10 14 18 20

* - Star
  - Construction
  - Sparse
  - Symmetric in
  - Dual side holds
  - Order on bounded grids
* - Diagonal
  - all three, lowest order
  - yes
  - cell pairing
  - cell integrals
  - 2
* - Galerkin, order 2 (Whitney)
  - mass
  - yes
  - cell pairing
  - basis-weighted integrals
  - 2
* - Discrete geometric, metric-averaged
  - geometric
  - yes
  - cell pairing
  - cell integrals
  - 2
* - High order, `Pam` and `Full`
  - reduction
  - yes
  - cell pairing
  - cell integrals
  - 2; 3 on the shifted layouts with Dirichlet data
* - High order, `Sbp`
  - mass, by quadrature
  - yes
  - cell pairing
  - norm-weighted values
  - 3 at order 4, 4 at order 6 (0-forms)
* - Galerkin, orders 4 and 6, `Mass`
  - mass
  - yes
  - cell pairing
  - basis-weighted integrals
  - 4 and 6
* - Collocation, `Mass`
  - mass, by quadrature
  - yes
  - cell pairing
  - pairing-weighted values
  - 4 and 6 for primal-hosted problems (walls: 2 and 3 in the max norm, Neumann 0-forms 3 and 4)
* - Collocation, `CrossPaired`
  - projection, by quadrature
  - no
  - cross pairing
  - cell integrals
  - 4 and 6 on both complexes (walls: 2 and 3 in the max norm)
* - Galerkin, `CrossPaired`
  - projection
  - no
  - cross pairing
  - cell integrals
  - 4 and 6 (dual-hosted; metric side through the mass system)
```

For every scheme with a sparse star, only one star of each primal-dual pair is the sparse matrix.
The other is its exact inverse up to sign, applied by a solve, so that
$\star\star = (-1)^{k(n-k)}$ holds as it does under exact commuting.

### Second-order stars

At second order the three properties are compatible, and the limit above
does not bind.

- The **diagonal star** is what all three constructions reduce to at
  lowest order on an orthogonal grid, with one-point quadrature.
- The **Galerkin star** ({ref}`galerkin-hodge-star`) is the mass star of
  the lowest-order Whitney forms. Its values are basis-weighted integrals,
  which is consistent with its second order.
- The **discrete geometric** and **metric-averaged** stars
  ({ref}`discrete-geometric-hodge-star`, {ref}`metric-averaged-hodge-star`)
  are other symmetric, sparse, second-order stars.

### The high-order star on rectilinear grids

The **high-order star** ({ref}`high-order-hodge-stars`, variant `Full`)
follows the reduction construction on a rectilinear grid: point values
reconstructed from the source cell integrals by a local stencil, then
integrated over the target cell by another. On a periodic axis the pairing
is exactly symmetric and so is the star, at order 4 or 6. At a wall the
library keeps the symmetry and gives up the order in the rows next to it,
as the limit requires: first order with the truncated stencil, second with
the closure blocks of the shifted layouts.

On a uniform grid the deconvolution stencils of the high-order star are the reduction star of
the mimetic Galerkin difference (MGD) basis. Take the Galerkin difference
nodal functions $\phi_j$ of degree 3 or 5 (Banks and Hagstrom, 2016) and
the edge functions that histopolate, $e_j = -\sum_{l \le j} \phi_l'$. The
values of the edge functions at the dual vertices $c_i$ are

```{math}
h\, e_j(c_i) = D^{(4)}_{i-j} \ \text{(degree 3)}, \qquad
h\, e_j(c_i) = D^{(6)}_{i-j} \ \text{(degree 5)},
```

the stencils $\tfrac{1}{24}[-1,\ 26,\ -1]$ and
$\tfrac{1}{1920}[9,\ -116,\ 2134,\ -116,\ 9]$ of
{ref}`high-order-hodge-stars`. So reconstructing with the MGD basis and
integrating over the dual cells gives the Hodge stars of PAM: the `Pam`
variant for $n$-forms, and the factor of both variants along each axis of
the source cell. They are also the interior weights of the mimetic
difference operators described above: $D^{(4)}$ applied after a
difference is the staggered stencil $\tfrac{1}{24}[1,\ -27,\ 27,\ -1]$, and
$D^{(6)}$ gives $\tfrac{1}{1920}[-9,\ 125,\ -2250,\ 2250,\ -125,\ 9]$.

Along the other axes, where the source is a point and the target cell has
an extent, the three differ. The MGD reduction star integrates the nodal
functions over the dual cell, which at degree 3 gives
$\tfrac{1}{384}[-7,\ 44,\ 310,\ 44,\ -7]$. `Full` uses the shorter
$C^{(4)} = \tfrac{1}{24}[1,\ 22,\ 1]$, of the same order, and `Pam` uses
the value at the centre.

**The uniform limit of the collocation stars.** On a uniform periodic
Cartesian grid every star of this page is a tensor product of
one-dimensional circulant factors, one along each axis the source cell
spans and one along each of the others, times the ratio of the measures.
With the collocation stars of {ref}`using-the-stars`, $M = \prod_{a \in Q}
D_a^2$ and $P = \prod_a D_a$ up to the measures, so:

| star | along the source axes | along the other axes |
|---|---|---|
| collocation `CrossPaired`, $P^{-T} M$ | $D$ | $D^{-1}$ |
| `Full` | $D$ | $C$ |
| `Pam` | $D$ | $1$ |
| collocation `Mass` (`Sbp`) | $D^2$ | $1$ |

So `Full` is the uniform limit of the collocation cross-paired star with
the exact point-to-integral map $D^{-1}$ replaced by its sparse truncation
$C$. With $\theta = 2 - 2\cos\xi$ the symbols are
$1 - \theta/24 + \theta^2/576 - \dots$ and $1 - \theta/24$, so the two
agree to fourth order (on a smooth periodic function the difference falls
by 15.3 and 15.8 per halving of $h$). For $n$-forms there are no other
axes and the two are the same matrix. `Sbp` is the collocation mass star,
walls included. `Pam` sits between the two collocation stars: the
cross-paired factor along the source axes, the mass factor along the
others, so it equals the cross-paired star for $n$-forms and the
(diagonal) mass star for 0-forms. Neither MGD star has these limits: their
factor along the other axes integrates the nodal functions, and the
cross-paired MGD star differs from its reduction star by the projection
error even on a uniform grid. At walls the families separate: `Pam` and
`Full` truncate or use the closure blocks of the shifted layouts, the
collocation stars use the summation-by-parts tables.

### The summation-by-parts variant

The variant `Sbp` of the high-order star (see the user guide, "Summation-by-parts
high-order stars") takes the other route at a wall, the summation-by-parts closure described above, on
rectilinear grids with the uniform primal or uniform dual
layout. Along each axis it has two factors:

- on an axis the primal cell does not span, the diagonal node norm $H_v$,
  whose weights next to a wall replace the dual cell lengths (about
  $h\,(0.37,\ 1.18,\ 0.95,\ 1.01,\ 1.00)$ at order 4 on the uniform
  primal layout, the least stiff of the admissible blocks);
- on an axis the primal cell spans, $A = S^T H_c S$, with $S$ the
  reconstruction from edge integrals to point values. In the interior $S$
  is the deconvolution stencil above divided by $h$, so $A$ is that
  stencil applied twice.

The star is the tensor product of the factors, symmetric positive definite
by construction, and the discrete Gauss theorem holds with the exact
boundary term. The gradient and divergence it builds are of order 2 next to
a wall at interior order 4, and of order 3 at interior order 6. The
Poisson problem for 0-forms then converges at orders 3 and 4, with
Dirichlet and with Neumann data, in one, two and three dimensions. The
1-form Hodge Laplacian with nonzero wall data converges at orders 2 and 3.

What it gives up is the third property, more visibly than a Galerkin star
does. Applied to exact cell integrals, the star matches the integrals over
the dual cells to second order in the interior and to first order next to
a wall; at the wall vertex the weight is about $0.37\,h$ where the half
dual cell measures $h/2$. Its dual cochains are norm-weighted values. Along
an axis the primal cell spans, the natural reading is $S^T H_c$ applied to
point values of the Hodge dual (the point norm on cell centres and walls),
not $A$ applied to its edge integrals: the two differ by
$S^T H_c (S I - P)$, with $I$ the edge integrals and $P$ the point values,
and $S I - P$ is the truncation error of the reconstruction, largest next
to a wall. Primal cochains stay cell integrals, so
the variant suits problems posed on the primal grid. A dual-hosted 0-form
problem set up with the de Rham map of the dual grid is first order; with
$A$ applied to edge integrals it is of order 2 and 3; with the point
reduction (`star_reduction`) it is of order 3 and 4.

On an orthogonal map, $J = R\,\mathrm{diag}(L)$, the construction carries
over on the reference grid: the Lamé coefficients enter as diagonal weights
between the two $S$ factors,
$\prod_{a \in T} H_{c,a}/(h_a L_a) \prod_{a \notin T} H_{v,a}\, h_a L_a$ at
the points of the stencil, so the star stays symmetric positive definite
with no check on the map, and its dual cochains are norm-weighted values of
the pull-back. It stays in the corner of the mass star in the table above,
and the Poisson problem on an annulus keeps orders 3 and 4. A deconvolution
star with a varying metric weight is a reduction star: its symmetric part,
or the split $w^{1/2} D D w^{1/2}$, falls to second order already on a
stretched one-dimensional grid, which is why `Pam` and `Full` stay
rectilinear. On a map that is not orthogonal the off-diagonal metric terms
couple components that live at different points, and the factored form
above no longer holds; the collocation star below is the construction
there, with its metric stencils joining those components, and its `Mass`
variant equals this star wherever both apply.

### The collocation stars

The scheme `Collocation` (see the user guide, "Collocation Hodge star")
reads the summation-by-parts star as a quadrature and adds the pairing
that goes with it. In the periodic interior the edge factor is
$A = D^T D / h$ with $D$ the deconvolution, so the star of primal
$k$-cells spanning the axes $Q$ is

$$M = G^T H\,T\,G, \qquad G = \prod_{a \in Q} D_a / h_a ,$$

the point values of the components, multiplied by the coefficients
$\kappa = \sqrt g\,(g^{-1})^{(k)}$ of the continuum star at the staggered
points of the cells, and summed with the weights $H = \prod_a h_a$. This
is the mass star of a quadrature, and on a map that is not orthogonal the
only new ingredient is the cross terms of $\kappa$, which join components
that live at different points. The library interpolates them with the
midpoint stencils and averages the two orderings of "multiply" and
"interpolate" (`MetricStencil::Averaged`), which keeps $T$ symmetric, with
the positivity check of the metric-averaged star, whose high-order form
this is.

**The cross-paired reading.** The mass star is $M = P^T S$ with
$P = \prod_a D_a$ the deconvolution along every axis and
$S = P^{-T} M$. Reading $S$ from the right: deconvolve the cell integral
along the cell's own axes, apply the continuum star at the point, and
integrate over the dual cell along the other axes (the inverse of a
deconvolution turns point values into cell integrals). So $S$ maps cell
integrals to cell integrals at the order of the stencils, on every smooth
map, and it is symmetric positive definite in the pairing $P$:
"deconvolve both cochains to the common point and multiply", a quadrature
of $\int \alpha \wedge \tilde\beta$ that is metric free. This is the
projection star of the table (`CrossPaired`), and $M$ is its mass star
(`Mass`), whose dual cochains are $P^T$ applied to dual cell integrals:
the norm-weighted values of the `Sbp` variant. The pairing commutes with
the exterior derivatives, so the codifferential of the stars between cell
integrals is exactly $M_{k-1}^{-1} d^T M_k$, the adjoint of $d$ in the mass
matrices.

$P^{-1}$ needs no linear solver on periodic axes: the symbol of $D$ lies
in $[1, 7/6]$ at order 4 and $[1, 149/120]$ at order 6, and a fixed
Chebyshev polynomial in $D$ of 12 or 13 terms is $D^{-1}$ to round-off.

**Where it sits.** It satisfies the limit of second order the same way the
cross-paired MGD star does: the star between cell integrals is not sparse
and is symmetric in the cross pairing, not in the cell-by-cell pairing. On
a uniform affine grid (a constant shear) $M$ and $P$ commute and the star
is symmetric in both; the obstacle is the variation of the metric, not the
skewness. Against the MGD stars it trades the Gram matrix (positive on
every map with no check) for point evaluations of the metric, with no
quadrature over cells and a pairing whose inverse is a fixed polynomial.
Measured on a skewed periodic map: orders 4 and 6 for the star in both
directions, the Hodge Laplacian of every degree on both complexes and the
Maxwell eigenvalues in two dimensions.

**Walls.** With walls $D$ becomes the map $S$ of the summation-by-parts
tables along the axes the cell spans (its points include the two walls,
weighted by the norm $H_c$), the vertex norm $H_n$ enters $H$ along the
others, and the dual cells along those axes use the dual map $\tilde S$:
$P^T = \prod_{a \in Q} S_a^T H_{c,a} \prod_{b \notin Q} H_{n,b}\tilde S_b$.
The midpoint interpolations get wall rows adjoint in the norms,
$H_c I_{xc} = (H_n I_{cx})^T$, which keeps $H\,T$ symmetric. The values of
the star at the wall points have no dual cell: they are the natural
boundary data of the result, on the extended boundary cells and on the
cells beyond two or more walls, and the pairing reads them. With them the
star stays symmetric in its pairing and $\star\star = \pm 1$ from the
primal side, and the summation-by-parts identity of the tables,
$H_n \tilde S \Delta + d^T S^T H_c = e_N e_{N+1}^T - e_0 e_0^T$, makes the
pairing commute with $d$ up to the wall values of the dual form. The wall
rows are those of the closures, order 2 and 3, and the polynomial inverse of
$\tilde S$ still exists, with 25 to 34 terms.

**Metric stencils.** The cross terms can be joined in three ways, all
symmetric in $H$:

- `Averaged`: $T_{AB} = \tfrac12\left(\kappa_{AB}(x_A)\, I_{AB} +
  I_{AB}\, \kappa_{AB}(x_B)\right)$, the two orderings of multiply and
  interpolate averaged. Smallest, exact without cross terms, positive under
  the check of the metric-averaged star (which fails only on grid lines
  meeting at less than about 20 degrees on coarse grids).
- `Collocated`: $H T = \tfrac1m \sum_A E_A^T H_A \kappa(x_A) E_A$, all $m$
  components interpolated to the points of each one and multiplied by the
  full $\kappa$ there. Positive semidefinite on every valid map by
  construction, with no check, but the interpolations damp: on a
  Cartesian grid its smallest eigenvalue is $1/m$ of the diagonal one, and
  its errors are about twice those of `Averaged`.
- `Split`: $\kappa = \mathrm{diag}(s)/m + \kappa_r$ with
  $s_A = 1/(\kappa^{-1})_{AA}$; the diagonal part stays at its own points
  and only the remainder $\kappa_r$, positive semidefinite because
  $\kappa^{-1} \le m\,\mathrm{diag}(\kappa^{-1})$, is collocated. Positive
  by construction and as accurate as `Averaged`, at three times the
  entries per row.

A material tensor $K$ enters $\kappa$ in the proxy of the form
($J^{-1} K J^{-T} \det J$ for 1-forms, $J^T K J/\det J$ for fluxes), and a
full tensor turns on the cross terms on every geometry, rectilinear
included.

**Boundary star.** The codimension-1 version applies the same
construction to each boundary face with the surface metric
$g_F = J_F^T J_F$: $M_\partial = \sum_F G_F^T H_F T_F G_F$, sparse and
symmetric positive definite from the primal side, equal to the `Sbp`
boundary star without cross terms. The perimeter and the boundary energy
of smooth fields on curved sides converge at orders 4.4 to 6.8.

**Next to the MGD stars.** Measured on the same perturbed periodic map
(`DISABLED_CompareWithMgd` in `tests/test_collocation_metric.cpp`, 2D
straight 1-forms, star applied to the de Rham map, max norm relative error
at 32 cells and rate from 16; one rank, Release build):

```{list-table}
:header-rows: 1
:widths: 28 18 14 14 13 13

* - Star
  - Error, rate
  - Entries per row of $M$
  - Build (s)
  - One forward apply (ms)
  - Positive
* - Collocation `Averaged`, order 4
  - 1.70e-4, 3.86
  - 41
  - 0.015
  - 0.2
  - with check
* - Collocation `Split`, order 4
  - 1.60e-4, 3.86
  - 113
  - 0.12
  - 0.4
  - always
* - MGD `CrossPaired`, order 4
  - 1.35e-4, 3.84
  - 71
  - 0.039
  - 0.5
  - always
* - Collocation `Averaged`, order 6
  - 8.82e-6, 5.67
  - 109
  - 0.051
  - 0.3
  - with check
* - Collocation `Split`, order 6
  - 7.47e-6, 5.77
  - 309
  - 0.66
  - 0.6
  - always
* - MGD `CrossPaired`, order 6
  - 6.23e-6, 5.60
  - 199
  - 0.16
  - 1.5
  - always
```

The MGD star is about 20 to 30 percent more accurate at the same order,
from integrating the metric over the cells; the collocation star with the
averaged stencil is the cheapest to build and to apply, and the split
stencil buys positivity with no check at the cost of a wider matrix.

**Metric on the dual side.** Nothing in the construction prefers the
primal complex: the dual cochain of component $A$ becomes point values by
$\tilde G = \prod_{b \notin A} \tilde S_b / h_b$, the point stencil reads
$\tilde\kappa = \kappa^{-1}$, and the cell integrals of the primal side
come back through the interior rows of $S$,

$$
\tilde\star = (-1)^{k(n-k)} \prod_{a \in A} h_a S_{\mathrm{int},a}^{-1}\,E^T \tilde T \tilde G,
\qquad \tilde M = \tilde G^T (H \tilde T) \tilde G,
\qquad P\,\tilde\star = \tilde s\,\tilde M ,
$$

with $E^T$ keeping the points off the walls and $P$ the cross pairing
restricted to its interior rows. $S_{\mathrm{int}}$ is square, well
conditioned and inverted by a fixed Chebyshev polynomial, so the explicit
direction now starts from the dual complex
(`HodgeOptions::sparse_from` per pair). The weak-commuting identities of
the primal side carry over: $\tilde\star$ is symmetric positive definite
in the cross pairing and the two layouts of a linear model are related by
the same exact change of variables. Without cross terms the two sides
coincide; with them they agree to the order. At a wall one thing changes.
The summation-by-parts norm $H_c$ gives the wall points weight, and the
adjointness of $d$ and $\tilde d$ in the pairing,
$\langle d\alpha, \tilde\beta \rangle_P = (-1)^{k+1} \langle \alpha, \tilde d\tilde\beta \rangle_P$
plus a boundary term, needs the full pairing, while $\tilde\star$ is
symmetric only through its interior rows. A scheme with one pair on each
side (Maxwell below with $\tilde h$ from the primal side and $e$ from the
dual side) is then energy-exact on periodic grids but not with walls at
orders 4 and 6. At order 2 the wall weight is zero and the energy is exact:
the metric-averaged star with `sparse_from = Dual` gives such a scheme,
sparse in both applied directions.
Tables with $H_{c,0} = 0$ exist at orders 4 and 6 (all but `UniformDual`
6) and restore the energy with a symmetric rule for the tangential field at
perfectly conducting walls, but the eigenvalues then converge at first
order, against 2.6 to 2.9 without them; the study is in
`tools/studies/cross-paired-collocation/FINDINGS.md`, section 7.

### The mimetic Galerkin difference stars

The Galerkin star at orders 4 and 6 replaces the
Whitney forms by the mimetic Galerkin difference (MGD) basis of Eldred and
Le Roux (2018, 2019), on rectilinear and mapped grids.

**The basis.** In one dimension the nodal functions $\phi_j$ are the
Galerkin difference functions of odd degree $p = 1, 3, 5$ (Banks and
Hagstrom, 2016): on each cell, the Lagrange interpolant through the
nearest $p + 1$ nodes. The edge functions are $e_j = -\sum_{l \le j}
\phi_l'$. They histopolate, and the derivative of a nodal reconstruction
is the edge reconstruction of the differences, so $d$ commutes with the
reconstruction. In more dimensions the basis $k$-forms are tensor products,
with edge functions along the axes a cell spans and nodal functions along
the others, pulled back by the map of the geometry. Their degrees of
freedom are the cochains the library stores, and $p = 1$ gives the Whitney
forms. Next to a wall the interpolant uses the $p + 1$ nodes nearest the
wall, all inside the domain, so there are no ghost degrees of freedom and
polynomials of degree $p$ are still reproduced.

**The mass variant** (`Mass`, the default) is the mass star of this basis.
A mass matrix is a Gram matrix, so it is symmetric positive definite at
every wall and on every map, with no closure to design, and the method is
the finite element method of the MGD complex: order $p + 1$ up to the
walls. As for every mass star, the side the star maps to holds
basis-weighted integrals $\int W_i \wedge \star\alpha$, which differ from
integrals over the dual cells at second order. That matters only where
such a value is read as a cell integral. Data for that side are the star
of the de Rham map on the other side.

**The cross-paired variant** (`CrossPaired`) is the projection star, with
an MGD basis on each grid. With the primal grid carrying the metric it is
$P^{-T} M$, and with the dual grid carrying it $\tilde M^{-1} P$, up to the
pairing signs. Both grids hold cell integrals, to order $p + 1$ or better
away from walls (order 4 in the rows next to a wall at orders 4 and 6, as
measured in the library's tests), so de Rham data and every operator that reads
cochains as integrals work on both sides. It is symmetric positive definite in the cross pairing on every
grid. In the cell-by-cell pairing it is symmetric only on uniform periodic
grids and at $p = 1$: next to a wall its relative asymmetry in a
one-dimensional study is 0.26 at order 4 and 0.37 at order 6, as the limit
of second order requires. Neither direction is sparse. One takes a solve
with $P$, which is metric-free and a tensor product of one-dimensional
cross matrices with condition number about 2, and the other a solve with
the mass matrix. At a wall the dual basis includes the functions of the
extended boundary cells, which read natural boundary data.

**The reduction star** of the MGD basis is the third possibility: sparse,
with cell integrals on both grids to order $p + 1$, and equal to the
deconvolution stencils above in the uniform interior. It is not symmetric
at walls or on mapped grids, and by the limit of second order no
correction can make it so, which is why the library does not offer it.

(using-the-stars)=
## Using the stars

The mass star $M$ (`Mass`) and the cross-paired star $S = P^{-T} M$
(`CrossPaired`, MGD or collocation) give the same cochains on the side
they map from. They differ in what their results on the other side mean.
The cross-paired star returns integrals over dual cells, to the order of
the bases. The mass star returns covectors: the basis-weighted integrals
$\int W_i \wedge \star\alpha$, which are load vectors and functional
derivatives, made to be paired with something and not read as values. The
two are one pairing solve apart, and $P^{-1}$ is cheap: a fixed Chebyshev
polynomial for the collocation stars, banded Kronecker solves for MGD.
This section writes out three models in matrix form with both stars and
shows where the difference matters. The pairing signs the library stores
are folded into the matrices, and the terms of the natural data of the
dual form at walls are left out except where noted.

### Two identities

- $C^k$ holds primal $k$-cochains (cell integrals). $\tilde C^{n-k}$ holds dual $(n-k)$-cochains (dual-cell integrals), indexed by the primal $k$-cells they cross.
- $d_k : C^k \to C^{k+1}$ is the primal derivative. $\tilde d$ is the dual derivative. Both are topological (incidence matrices), and as matrices $\tilde d = \pm d^T$.
- $M_k$ is the mass star (sparse, SPD). It maps $C^k$ to covectors on $C^k$, whose numbers are basis-weighted integrals $\int W_i \wedge \star\alpha$.
- $P_k$ is the cross pairing: metric-free and sparse, with a cheap inverse (a fixed Chebyshev polynomial for collocation, Kronecker banded solves for MGD). The pairing of $a \in C^k$ with $\tilde b \in \tilde C^{n-k}$ is $\langle a, \tilde b\rangle = a^T P_k^T \tilde b$.
- The cross-paired star is $S_k = P_k^{-T} M_k : C^k \to \tilde C^{n-k}$, and its inverse is $S_k^{-1} = M_k^{-1} P_k^T$.

**Identity 1 (the pairing commutes with $d$).**

$$P_k^T\,\tilde d = \tilde d\,P_{k+1}^T, \qquad\text{equivalently}\qquad P_k^T \tilde d = -\,d_k^T P_{k+1}^T$$

The signs are chosen so that this is discrete integration by parts. At walls there is an extra term from the natural data of the dual form.

**Identity 2 (change of variables).** For any dual cochain $\tilde y \in \tilde C^{n-k}$, set $y_M = P_k^T \tilde y$ (its *weighted* numbers). By Identity 1, $\tilde d$ commutes with this change of variables, and $S_k$ becomes $M_k$:

$$\tilde y = S_k a \iff y_M = M_k a, \qquad \tilde y' = \tilde d \tilde y \iff y'_M = \tilde d\, y_M .$$

So **any model built only from $d$, $\tilde d$, stars and pairings is the same model in both formulations**. The cross-paired version holds dual-cell integrals $\tilde y$, and the mass version holds the weighted numbers $y_M = P^T\tilde y$. Exactly two things break the equivalence:

1. **Data given on dual cells.** A dual de Rham map $\tilde R f$ is right for $\tilde y$. For $y_M$ the right data is $P^T \tilde R f$ (or the load vector $\int W_i\wedge\star f$). Feeding $\tilde R f$ to the mass form is an $O(h^2)$ inconsistency on maps and at walls. On uniform grids at orders 4 and 6 it is also $O(h^2)$, because $P$ is a deconvolution $1 + O(h^2)$.
2. **Nonlinear pointwise operations on dual quantities**: products, ratios, reconstructions, limiters, upwinding. These must act on the true values $\tilde y = P^{-T} y_M$. Applied to $y_M$, they are inconsistent at $O(h^2)$ everywhere, uniform periodic grids included, because $f(Dy) \ne D f(y)$ for $D = 1 + O(h^2\partial^2)$.

In practice, then: use $M$ wherever only linear operations and pairings touch the result, and apply $P^{-T}$ (that is, use $S$) right before any nonlinear pointwise operation or any comparison with dual-cell data. Getting back to primal cochains instead takes $M^{-1}$, a CG solve, which is the finite element route.

### Hodge Laplacian

#### Primal-hosted problems

This is the mixed form with $\sigma = \delta u \in C^{k-1}$ and $\delta = M_{k-1}^{-1} d_{k-1}^T M_k$, which is exact with both stars:

$$
\begin{bmatrix} M_{k-1} & -\,d_{k-1}^T M_k \\ M_k\, d_{k-1} & d_k^T M_{k+1} d_k \end{bmatrix}
\begin{bmatrix} \sigma \\ u \end{bmatrix}
=
\begin{bmatrix} 0 \\ b \end{bmatrix},
\qquad b = M_k R f \ \text{ or } \ b_i = \int W_i \wedge \star f .
$$

Only mass matrices appear, so the two stars give **identical** solutions: this is the finite element method of the MGD (or quadrature) complex. With the cross-paired star, $b$ may also be given from dual data as $b = P_k^T \tilde R(\star f)$. Essential conditions are constrained rows. Natural conditions come from the boundary data columns.

For $k = 0$ the first row is absent:

$$d_0^T M_1 d_0\, u = b .$$

#### Dual-hosted problems

This case needs the cross-paired star, or equivalently the conversion of the data. The dual Laplacian is conjugate to the primal one, $\tilde\Delta = S_k\, \Delta_k\, S_k^{-1}$. Hence

$$\tilde u = S_k u, \qquad \text{where } u \text{ solves the primal system with } b = P_k^T \tilde f .$$

**Finite-volume example ($n$-form Poisson, potential $\phi \in C^0$, charge $\tilde\rho \in \tilde C^n$).** Conservation per dual cell reads

$$\tilde d\, \big(P_1^{-T} M_1\, d_0 \phi\big) = \tilde\rho .$$

Multiplying by $P_0^T$ and using Identity 1:

$$\boxed{\,d_0^T M_1 d_0\,\phi = -\,P_0^T \tilde\rho\,}$$

This is the same stiffness matrix as finite elements, with the right-hand side $P_0^T\tilde\rho$. The flux $\tilde F = P_1^{-T} M_1 d_0\phi$ is a true dual-face integral, so local conservation $\tilde d \tilde F = \tilde \rho$ holds exactly per dual cell. Using the mass star with $\tilde\rho$ in place of $P_0^T\tilde\rho$ is the first-order variant that the theory page warns about.

### Maxwell

#### Primal layout with the mass star

The fields are $e \in C^1$ and $b \in C^2$; $\varepsilon$ and $1/\mu$ enter as materials in the mass matrices:

$$
\begin{bmatrix} M_1^{\varepsilon} & 0 \\ 0 & I \end{bmatrix}
\frac{d}{dt}\begin{bmatrix} e \\ b \end{bmatrix}
=
\begin{bmatrix} 0 & d_1^T M_2^{1/\mu} \\ -\,d_1 & 0 \end{bmatrix}
\begin{bmatrix} e \\ b \end{bmatrix}
-
\begin{bmatrix} j_M \\ 0 \end{bmatrix}.
$$

- The energy $\mathcal E = \tfrac12 e^T M_1^\varepsilon e + \tfrac12 b^T M_2^{1/\mu} b$ obeys $\dot{\mathcal E} = -e^T j_M$ exactly.
- Gauss's law holds weakly, $d_0^T M_1^\varepsilon e = \rho_M$. It is preserved if $\dot\rho_M + d_0^T j_M = 0$.
- The sources are weighted: $j_M = \int W_i\wedge\star J$ or $M_1 R J$, and the same for $\rho_M$.
- Each step costs one CG solve with $M_1^\varepsilon$.

#### Staggered layout with the cross-paired star

Store $b \in C^2$ and $\tilde D \in \tilde C^{n-1}$, the flux through dual faces (in 3D, $\tilde C^2$). The constitutive maps are

$$e = (S_1^{\varepsilon})^{-1}\tilde D = (M_1^{\varepsilon})^{-1} P_1^T \tilde D, \qquad \tilde h = S_2^{1/\mu} b = P_2^{-T} M_2^{1/\mu} b,$$

and the equations are

$$
\dot b = -\,d_1\,(M_1^{\varepsilon})^{-1} P_1^T\,\tilde D,
\qquad
\dot{\tilde D} = \tilde d\; P_2^{-T} M_2^{1/\mu}\, b \;-\; \tilde J .
$$

- Multiplying the second equation by $P_1^T$ (Identity 2, with $P_1^T\tilde D = M_1^\varepsilon e$) gives exactly the primal layout above with $j_M = P_1^T \tilde J$. So $(e, b)$ follow the same trajectory in both layouts. Only the reading of $\tilde D$ and the form of the data differ.
- Gauss's law $\tilde d \tilde D = \tilde\rho$ holds exactly, with $\tilde\rho$ the true charge in each dual cell. It is preserved if $\dot{\tilde\rho} + \tilde d \tilde J = 0$ with $\tilde J$ the true dual-face currents.
- The energy is the same, $\mathcal E = \tfrac12 e^T P_1^T \tilde D + \tfrac12 b^T P_2^T \tilde h$.
- Each step costs one CG solve with $M_1^\varepsilon$ plus two cheap pairing applications/solves. The primal-to-dual direction ($\tilde h$) needs only $M$ and $P^{-T}$. Neither layout gives an explicit high-order scheme without a solve.
- With the collocation star and the metric of the pair of 1-cells on the dual side (`sparse_from[1] = Complex::Dual`), $e = \tilde\star_1 \tilde D$ is explicit too, and a step needs no Krylov solve. Periodic, the energy $\tfrac12 \tilde D^T \tilde M_1 \tilde D + \tfrac12 b^T M_2 b$ is exact; with walls at orders 4 and 6 it is not (see "Metric on the dual side" above). At order 2 the metric-averaged star does the same and keeps the energy exact with perfectly conducting walls ($E = 0$ on the wall edges, $\tilde D$ removed on their dual cells).

### Thermal shallow water, curl form, Lie-derivative transport (2D)

This uses the layout `straight_on_primal`:

- $u \in C^1$: circulations on primal edges, with vorticity $\zeta = d_1 u \in C^2$.
- $h, S \in \tilde C^2$: mass and buoyancy mass ($S = h s$) in dual cells.
- $F \in \tilde C^1$: mass flux through dual edges.
- $\Phi, \Psi \in C^0$: Bernoulli functions at primal vertices.
- $q \in C^2$: potential vorticity.

#### Energy

$$
H(u, h, S) = \tfrac12\, u^T M_1[\hat h]\, u + \tfrac12\, h^T N S,
\qquad \hat h = S_0^{-1} h = M_0^{-1} P_0^T h,
\qquad N = P_0 M_0^{-1} P_0^T .
$$

- $M_1[\hat h]$ is the 1-form star with $\hat h$ as its material (`MaterialHodgeStar`). Its exact derivative with respect to $\hat h$ comes from the differentiability work.
- $N$ is the symmetric quadrature of $\int h\,S$ for two densities.
- For the collocation star, $M_0 = H\sqrt g$ is diagonal, so $\hat h$ and $N$ need no solve. For MGD, $M_0$ is a mass solve.

#### Functional derivatives

$$
\nabla_u H = M_1[\hat h] u = P_1^T F
\;\Rightarrow\; \boxed{F = P_1^{-T} M_1[\hat h]\, u} \;(= S_1[\hat h] u),
$$

$$
\nabla_h H = P_0\,\Phi,\quad \nabla_S H = P_0\,\Psi
\;\Rightarrow\;
\Phi = M_0^{-1}\big(k(u,\hat h) + \tfrac12 P_0^T S\big),\quad
\Psi = \tfrac12\, M_0^{-1} P_0^T h ,
$$

with $k = \tfrac12 \nabla_{\hat h}\big(u^T M_1[\hat h] u\big)$, the kinetic-energy vector at the vertices.

#### Diagnostics

- $q$: $\;(R\,h) \circ q = d_1 u + f$, with $R : \tilde C^2 \to C^2$ the $n$-form averaging of TRiSK or its high-order version.
- $s_e$: face values of $s = S/h$ on the dual edges, from the extrusion with WENO or upwinding, driven by $F$.

#### Equations

$$
\begin{aligned}
\dot u &= -\,d_0 \Phi \;-\; P_1^{-1}\Big[\,A(q)\, F \;+\; \operatorname{diag}(s_e)\, P_1\, d_0 \Psi\,\Big], \\
\dot h &= -\,\tilde d\, F, \\
\dot S &= -\,\tilde d\,\big(s_e \circ F\big).
\end{aligned}
$$

Here $A(q)$ is the PV operator (TRiSK $Q$ with its edge reconstructions), required to be antisymmetric in the plain index pairing: $F^T A F = 0$.

#### Exact properties

Write $\dot H = F^T P_1 \dot u + \dot h^T P_0 \Phi + \dot S^T P_0 \Psi$. Then:

- **Bernoulli terms.** $-F^T P_1 d_0\Phi - (\tilde dF)^T P_0\Phi = 0$, by Identity 1.
- **PV term.** $-F^T P_1 P_1^{-1} A F = -F^T A F = 0$.
- **Thermal terms.** $-(s_e\circ F)^T P_1 d_0\Psi - (\tilde d(s_e\circ F))^T P_0 \Psi = 0$, by Identity 1, because the *same* $s_e$ appears in $\dot u$ and $\dot S$.

So **energy is conserved exactly**, whatever the reconstruction of $s_e$ or $q$ (the WENO or upwind choice does not enter the cancellation). Total mass $\mathbf 1^T h$ and buoyancy mass $\mathbf 1^T S$ are exact, since $\tilde d$ is topological.

The pairing shows up in only two places:

1. **The edge products are conjugated by it:** $P_1^{-1}\operatorname{diag}(s_e)P_1$ and $P_1^{-1}A$. With the topological pairing ($P = I$, second order) these reduce to the familiar TRiSK forms.
2. **The flux is a pairing solve away from the mass star:** $F = P_1^{-T}(\cdots)$.

Every product ($s_e\circ F$, $A(q)F$, $(Rh)\circ q$) and the WENO or upwind reconstruction acts on true dual-cell integrals ($F$, $h$, $S$), so the transport keeps order $p+1$.

#### The same model with the mass star

By Identity 2 the linear skeleton maps to $h_M = P_0^T h$, $S_M = P_0^T S$ and $F_M = P_1^T F = M_1[\hat h] u$:

$$\dot h_M = -\tilde d F_M, \qquad \dot u = -d_0\Phi - P_1^{-1}[\cdots] .$$

But $q$ (via $R h$), $s = S/h$, $s_e$, and the products $s_e\circ F$ and $A(q)F$ need $h = P_0^{-T}h_M$ and $F = P_1^{-T}F_M$. So the conversions happen anyway, and the formulation *is* the cross-paired one written in other variables.

The genuinely different option is to use $F_M$, $h_M$ and $S_M$ directly as if they were integrals (pure mass star, $P$ replaced by $I$ everywhere). It keeps exact energy and mass, because $P = I$ satisfies both identities trivially. It is a consistent second-order scheme, but it caps transport and the PV and thermal products at second order, on uniform grids too. The other mass-star alternative is full compatible finite elements: products by Galerkin projection, with a CG solve with $M_1$ for every flux.

#### A one-dimensional check

The cap is easy to see in one dimension. A density is transported by a
given velocity, $\dot S = -\tilde d\,(s_e \circ F)$, on a periodic grid
with and without a smooth map ($x = s + 0.15 \sin(2\pi s)/2\pi$), with
the face values $s_e$ from centred fourth-order or linear fifth-order
upwind reconstructions. Feeding the reconstruction the true point values
of the flux (the output of the cross-paired star) gives the order of the
reconstruction. Feeding it the numbers of the mass star at order 4
($F_M = D F$, $D = [-1, 26, -1]/24$) gives second order, mapped or not:

```{list-table}
:header-rows: 1

* - Reconstruction, grid
  - Flux from the cross-paired star
  - Flux from the mass star
* - centred order 4, mapped
  - 3.97, 3.99
  - 2.22, 2.01
* - upwind order 5, mapped
  - 4.92, 4.95
  - 1.88, 1.98
* - centred order 4, uniform
  - 3.92, 3.99
  - 2.74, 2.09
* - upwind order 5, uniform
  - 4.87, 4.96
  - 1.63, 1.95
```

The columns give the rates of the maximum error between $N = 64, 128$ and
$256$ cells, against a reference solution on 4096 cells
(`tools/studies/using-stars/transport1d.py`).

#### The primal-dual finite elements of Thuburn and Cotter

The primal-dual mimetic finite element scheme of Thuburn and Cotter (2015)
for the shallow water equations on the sphere is the projection star at
lowest order on polygonal meshes. Both meshes carry compound lowest-order
spaces, P1–RT0–P0 (discontinuous) on the primal cells and P1–N0–P0 on the
dual cells, each $n$-gon split into $2n$ triangles. The degrees of freedom
are cochains on both meshes: cell integrals, normal fluxes across primal
edges and circulations along dual edges, vertex values. The maps between
the two spaces are their equations (51)–(53),

$$L\,\Phi = I\,\hat\Phi, \qquad M\,U = H\,\hat U, \qquad N\,\Xi = J\,\hat\Xi,$$

with $L$, $M$, $N$ the primal mass matrices and $I$, $H$, $J$ the overlap
matrices of a primal and a dual basis: a dual field is defined by agreeing
with the primal one against every primal test function, which is
$P^T S = M$ above, with their overlap matrices in the role of $P^T$. The
paper calls these maps the discrete Hodge stars. It uses the same rule for
the other quantities that move between the meshes: the dual mass
$\bar\phi$ agrees with the primal one against the vertex test functions,
and the dual mass flux solves $H \hat F^\perp = -W F$ with $W$ the
antisymmetric TRiSK-type operator built from the averaging $R$.

The scheme uses the cochain reading where this section says it is needed.
Mass is advected on the primal mesh and potential vorticity,
$\pi = (f + \hat\xi)/\bar\phi$ in the dual cells, on the dual mesh,
both by a forward-in-time finite-volume scheme that reads the fluxes as
integrals over edges. It differs from the system above in three ways.

- Energy conservation is proved for the linearized equations only. The
  nonlinear scheme is not written as a bracket in the cross pairing, and
  the paper attributes the loss of available energy mainly to the advection
  scheme.
- The inverses of the overlap and mass matrices are applied with a few
  Jacobi iterations (10 once per time step, 2 inside each Newton
  iteration), so the stars are applied approximately, and the paper traces
  its small energy errors in part to this.
- The spaces are of lowest order, and the measured errors of the Laplacian
  and Coriolis operators converge at first order in the maximum norm on
  its meshes. On unstructured meshes $P$ has no tensor structure, so its
  inverse is neither a Kronecker product of one-dimensional solves nor a
  fixed polynomial.

The cross-paired MGD and collocation stars are the high-order counterpart
of this construction on structured and mapped grids.

### Which solves a scheme needs

Beyond second order on a mapped or bounded grid, a symmetric star cannot
be sparse in both directions of a primal-dual pair (the limit of second
order), so every pair has a direction that is a solve. The two kinds of
solve differ in cost:

- $P^{-1}$ is metric-free and well conditioned (condition number about 2
  to 4): a fixed Chebyshev polynomial for the collocation stars (12 or 13
  terms on periodic axes, 25 to 34 with walls) and banded solves along each
  axis for MGD. It needs no Krylov iterations and no global reductions, so
  it behaves like a wide explicit stencil.
- $M^{-1}$ carries the metric and is a conjugate gradient solve. Mass
  matrices are well conditioned, but the iteration count depends on the map
  and the material.

A pair has a cheap direction and an expensive one, and which is which is
set per pair by the side that carries the metric (`HodgeOptions::sparse_from`):

| star | from the side carrying the metric | to it |
|---|---|---|
| `Mass` | sparse $M$ | CG with $M$ |
| `CrossPaired` | sparse $M$, then $P^{-T}$ (or $P^{-1}$) | CG with $M$ |
| `Pam`, `Full` (uniform) | sparse stencil | a solve with the stencil |
| collocation, metric on the dual side | point values $\tilde G$, the stencil $\tilde T$, then $S_{\mathrm{int}}^{-1}$ (a fixed polynomial) | CG with $\tilde M$ |
| collocation, 0-forms | diagonal $M_0 = H\sqrt g$ | $M_0^{-1} P_0^T$: diagonal times sparse |

The MGD and collocation stars accept either side for each pair; `Sbp`
carries the metric on the primal side only. The 0-form stars of the
collocation and `Sbp` stars are diagonal, so both directions of the 0-form
pair are cheap.

**Choosing the directions.** A model applies only a few stars, each in one
direction. If the side carrying the metric is chosen per pair so that every
direction the model applies is the cheap one, a time step needs sparse
products and pairing solves only, with no metric-dependent solve. The
inverse directions still exist, and the theory needs them: they give
$\star\star = (-1)^{k(n-k)}$ and make the codifferential the adjoint of
$d$. But the model never applies them. This works with the cross-paired
stars, not with the mass stars alone. When two pairs carry the metric on
different sides, the weighted numbers of one do not match the weighting
the other expects, and the change between them is a pairing solve. That
pairing solve is exactly what the cross-paired star contains. Mass stars
with the metric on a single side lead instead to the finite element route,
with $M^{-1}$ in the time step.

**Maxwell in three dimensions** applies straight 2-forms to twisted
1-forms ($b \mapsto \tilde h$) and twisted 2-forms to straight 1-forms
($\tilde D \mapsto e$). With the MGD cross-paired stars, the metric is put
on the primal side for the 2-form pair and on the dual side for the 1-form
pair:

$$
\dot b = -\,d_1\,P_1^{-1} \tilde M_1\, \tilde D,
\qquad
\dot{\tilde D} = \tilde d\, P_2^{-T} M_2\, b - \tilde J,
$$

with $\tilde M_1$ the mass matrix of the dual 2-form basis. The energy
$\tfrac12 \tilde D^T \tilde M_1 \tilde D + \tfrac12 b^T M_2 b$ is
conserved exactly, by Identity 1. Gauss's law $\tilde d \tilde D =
\tilde\rho$ holds with true dual-cell charges, and each step applies two
sparse mass matrices and two pairing solves. The collocation stars do the
same with point stencils: $h = \star b$ from the primal side and
$e = \tilde\star \tilde D$ from the dual side are both explicit (point
values, the metric stencil and fixed Chebyshev polynomials), and leapfrog
conserves its discrete energy to round-off on periodic grids. The cost of a
step against the metric on the primal side for both pairs (where $e$ is a
CG solve with $M_1$), one core, optimized build,
`examples/collocation_maxwell.cpp`:

| grid, order | dual side for the 1-form pair | primal side (CG with $M_1$, Jacobi) |
|---|---|---|
| $12^3$, order 4 | 0.001 s | 0.004 s |
| $16^3$, order 4 | 0.003 s | 0.011 s |
| $24^3$, order 4 | 0.011 s | 0.038 s |
| $16^3$, order 6 | 0.007 s | 0.026 s |

The errors are the same within 30 percent (the dual side's slightly
smaller there). With walls the collocation star loses the energy balance at
orders 4 and 6 (its wall rows are symmetric only through the interior rows
of the pairing, see "Metric on the dual side"); at order 2 the
metric-averaged star with the metric on the dual side keeps it.

**TRiSK-type shallow water in two dimensions** applies twisted 2-forms to
straight 0-forms ($h \mapsto \hat h$, and the Bernoulli functions) and
straight 1-forms to twisted 1-forms ($u \mapsto F$), plus the kinetic
energy. With the collocation stars, $\hat h = M_0^{-1} P_0^T h$ is
diagonal times sparse, $F = P_1^{-T} M_1[\hat h]\, u$ is sparse followed by
a pairing solve, and the Bernoulli functions and the conjugated edge
products of the system above need only $M_0^{-1}$ (diagonal) and $P^{-1}$.
So that system runs with no metric-dependent solve. With the MGD stars,
the 0-form pair carries its metric on the dual side instead.

**The one explicit corner.** The diagonal 0-form stars allow high order
with no solve at all, for problems whose only inverted star is the 0-form
one, for example $\ddot\phi = -M_0^{-1} d_0^T M_1 d_0\, \phi$. This is what
curvilinear summation-by-parts wave codes do. The price is the mass-star
reading of the dual side and the lower rates at walls (3 and 4). It does
not extend to 1-form problems such as Maxwell, whose 1-form mass matrices
are not diagonal. Sparse reduction stars would be explicit on maps too, but
they are not symmetric.

**Which star where.** For time-dependent models whose stars are applied in
one direction each:

- Uniform periodic grids: `Pam` or `Full`. All three properties hold, and
  the default sparse directions (source cells spanning more axes) are the
  ones Maxwell (straight 2 to twisted 1, twisted 2 to straight 1) and
  TRiSK-type models (twisted 2 to straight 0, straight 1 to twisted 1)
  apply, so a step is sparse stencils only.
- Uniform grids with walls: every symmetric choice loses order in the wall
  rows (`Pam` and `Full` 2, or 3 on the shifted layouts with Dirichlet
  data; `Sbp` and collocation 3 and 4 for 0-forms, 2 and 3 in the maximum
  norm for 1-forms), so the choice follows the degree the model's accuracy
  depends on.
- Stretched and mapped grids: the collocation cross-paired star for
  two-dimensional TRiSK-type models (no metric-dependent solve, the
  cheapest high-order star to build and apply, errors 20 to 30 percent
  above MGD). Where a pair needs the metric on the dual side, such as the
  1-form pair of Maxwell in three dimensions, the collocation star on
  periodic axes (explicit both ways a step needs, 3.5 to 4 times faster per
  step than a CG solve with $M_1$), and the MGD cross-paired star with
  walls.
  `Pam` and `Full` fall to second order on stretched grids and throw on
  maps.

### Summary

| | linear parts (d, stars, pairings) | dual-cell data | nonlinear pointwise ops on dual quantities | extra cost of cross-paired |
|---|---|---|---|---|
| Hodge Laplacian, primal-hosted | identical | not used, or $P^T\tilde R f$ | none | none |
| Hodge Laplacian, dual-hosted | identical after $b = P^T\tilde f$ | needs $P^T$ | none | one $P$ application |
| Maxwell | identical $(e,b)$ trajectory | charges and currents on dual cells need $P^T$ | none | $P$ solves per step (cheap) |
| TSWE + Lie-derivative transport | identical skeleton | as above | **flux, PV, $s_e$, products need true values** | $P^{-T}$ on $F$, $P_1^{-1}$ on edge products |

**Rule:** use the mass star for everything linear, and pay one cheap pairing solve at the boundary between the linear skeleton and the nonlinear pointwise operations. Energy, mass and Casimir identities are exact either way. The choice of star only decides whether the nonlinear terms see true integrals (order $p+1$) or weighted numbers (order 2).

## References

- J. W. Banks and T. Hagstrom, On Galerkin difference methods, *J. Comput.
  Phys.* 313 (2016).
- P. B. Bochev and J. M. Hyman, Principles of mimetic discretizations of
  differential operators, in *Compatible Spatial Discretizations*, IMA
  Volumes in Mathematics and its Applications 142, Springer (2006).
- A. Boada, J. Corbino, M. Dumett and J. Castillo, Curvilinear high-order
  mimetic differences that satisfy conservation laws,
  [arXiv:2407.01443](https://arxiv.org/abs/2407.01443) (2024).
- J. E. Castillo and R. D. Grone, A matrix analysis approach to
  higher-order approximations for divergence and gradient satisfying a
  global conservation law, *SIAM J. Matrix Anal. Appl.* 25 (2003).
- J. Corbino and J. E. Castillo, High-order mimetic finite-difference
  operators satisfying the extended Gauss divergence theorem, *J. Comput.
  Appl. Math.* 364 (2020).
- C. Eldred and D. Y. Le Roux, Dispersion analysis of compatible Galerkin
  schemes for the 1D shallow water model, *J. Comput. Phys.* (2018),
  [doi:10.1016/j.jcp.2018.06.007](https://doi.org/10.1016/j.jcp.2018.06.007).
- C. Eldred and D. Y. Le Roux, Dispersion analysis of compatible Galerkin
  schemes on quadrilaterals for shallow water models, *J. Comput. Phys.*
  (2019).
- V. Jain, Y. Zhang, A. Palha and M. Gerritsma, Construction and
  application of algebraic dual polynomial representations for finite
  element methods on quadrilateral and hexahedral meshes, *Comput. Math.
  Appl.* 95 (2021).
- J. Kreeft, A. Palha and M. Gerritsma, Mimetic framework on curvilinear
  quadrilaterals of arbitrary order, [arXiv:1111.4304](https://arxiv.org/abs/1111.4304) (2011).
- O. O'Reilly, T. Lundquist, E. M. Dunham and J. Nordström, Energy stable
  and high-order-accurate finite difference methods on staggered grids,
  *J. Comput. Phys.* 346 (2017).
- D. Rufat, G. Mason, P. Mullen and M. Desbrun, The chain collocation
  method: a spectrally accurate calculus of forms, *J. Comput. Phys.* 257
  (2014).
- J. Thuburn and C. J. Cotter, A primal-dual mimetic finite element scheme
  for the rotating shallow water equations on polygonal spherical meshes,
  *J. Comput. Phys.* 290 (2015).
