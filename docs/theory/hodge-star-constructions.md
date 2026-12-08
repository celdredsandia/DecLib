# Hodge stars between primal and dual grids

A discrete Hodge star maps cochains on one grid to cochains on the other.
This page sets out the ways to build one from a basis on each grid, when
those ways give the same matrix, and why a star of order higher than two
cannot be sparse, symmetric and a map between cell integrals all at once on
a curvilinear or bounded grid. It ends with where each star of DecLib++
sits. The stars themselves are described in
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
P_{ij} = \int W_i \wedge \tilde W_j .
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
P\, S_P = M, \quad S_P = P^{-1} M .
```

Its values are again cell integrals on both grids, and it is symmetric in
the cross pairing: $b^T P S_P c = b^T M c$. Applying it takes a solve with
$P$, and $P^{-1}$ is dense even when $P$ is sparse.

**Mass star.** Use the mass matrix itself, $S_M = M$. It is sparse for a
local basis and symmetric positive definite in the cell-by-cell pairing
$b^T S_M c$. Its values are not integrals over dual cells. They are the
basis-weighted integrals $\int W_i \wedge \star\alpha$, which agree with
$\int_{\tilde\sigma_i} \star\alpha$ only to second order, whatever the
order of the basis.

The mass star and the projection star describe the same $(n-k)$-form in two
bases of the dual space. The forms $W^*_j = \sum_l \tilde W_l (P^{-1})_{lj}$
are biorthogonal to the primal basis, $\int W_i \wedge W^*_j = \delta_{ij}$
(the algebraic dual basis of Jain et al., 2021), and

```{math}
\sum_j (S_M c)_j\, W^*_j = \sum_l (S_P c)_l\, \tilde W_l ,
\qquad S_P = P^{-1} S_M .
```

So the choice between them is a choice of what the dual numbers mean:
coefficients of the biorthogonal basis, with a sparse star, or integrals
over dual cells, with a solve.

## Exact commuting

The reduction star and the projection star coincide when the star of every
primal basis form lies in the dual space, that is when there is a matrix
$S$ with

```{math}
\star I = \tilde I S .
```

Applying $\tilde R$ gives $S = S_R$, and integrating against $W_i$ gives
$P S = M$, so $S = S_P$. If the same holds from the dual grid to the primal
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

Staggered summation-by-parts operators (O'Reilly et al., 2017) belong to
the third row. A staggered difference operator factors as a reconstruction $G$ after the
exact $d$, and its diagonal norm $H$ then gives the star $G^T H G$: a mass
star evaluated by quadrature, whose norm weights replace the measures of
the dual cells.

## The stars of DecLib++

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
- The **high-order star** ({ref}`high-order-hodge-stars`, variant `Full`)
  follows the reduction construction on a rectilinear grid: point values
  reconstructed from the source cell integrals by a local stencil, then
  integrated over the target cell by another. On a periodic axis the pairing is exactly symmetric and so
  is the star, at order 4 or 6. At a wall the library keeps the symmetry
  and gives up the order in the rows next to it, as the limit requires:
  first order with the truncated stencil, second with the closure blocks
  of the shifted layouts.

For every scheme, only one star of each primal-dual pair is the sparse
matrix. The other is its exact inverse up to sign, applied by a solve, so
that $\star\star = (-1)^{k(n-k)}$ holds as it does under exact commuting.
DecLib++ has no projection star and no high-order star on curvilinear
grids.

## References

- J. W. Banks and T. Hagstrom, On Galerkin difference methods, *J. Comput.
  Phys.* 313 (2016).
- P. B. Bochev and J. M. Hyman, Principles of mimetic discretizations of
  differential operators, in *Compatible Spatial Discretizations*, IMA
  Volumes in Mathematics and its Applications 142, Springer (2006).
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
