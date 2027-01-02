# Bound-preserving limiting

Transport moves the values of a field around and makes no new ones: a
mixing ratio stays between the smallest and the largest it had nearby. An
accurate flux does not know that and overshoots at fronts. This page says
which discrete quantities obey such a bound, proves the bounds of the
library's limiters, and compares what they cost and how accurate they are.
How to use them is in {doc}`../user-guide/products` (sections
"Bound-preserving limiters", "Bounds inside a time step" and "Choosing a
limiter").

## What can be bounded

A local bound is the discrete form of a maximum principle, so it exists
only where the continuous transport has one.

- **The ratio of two densities.** If the twisted $n$-forms $\alpha$ and
  $\mu$ are moved by one mass flux $G$, that is
  $\partial_t \mu + dG = 0$ and $\partial_t \alpha + d(\sigma G) = 0$ with
  $\sigma = \alpha / \mu$, then $\sigma$ is constant along the flow,
  whatever the divergence of the velocity. A tracer carried by a mass is of
  this kind, and so is the specific entropy.
- **A density.** Its own values grow where the flow compresses. What is
  constant along the flow is its ratio to the volume that moves with the fluid, so the
  carrier $\mu$ is the volume form and $G$ the volume flux of the
  velocity. If the flux has no divergence, the volume of a cell does not change
  and the density itself is bounded.
- **A 0-form.** $\partial_t f + i_X df = 0$ has a maximum principle for
  every velocity and needs no carrier.
- **The potential vorticity of a TRiSK scheme**, $q = \eta / (R\tilde h)$,
  is a ratio whose carrier is the mass $R\tilde h$ of the dual cells.
- **Forms of degree $1 \le k < n$ and bundle-valued forms** (velocities,
  circulations, momenta) have no maximum principle and no such bound.

Cells are numbered $i, j$ below. $\alpha_i$ and $\mu_i > 0$ are the cell
integrals, $\sigma_i = \alpha_i / \mu_i$, and $\Phi_f \ge 0$ is what the
carrier moves through the face $f$ in a step $\Delta t$, from the *upwind*
cell to the *downwind* one. A forward Euler step with the face ratios
$\hat\sigma_f$ is

```{math}
:label: bounds-step
\alpha_i' = \alpha_i - \sum_{f\,\text{out}} \Phi_f \hat\sigma_f
                     + \sum_{f\,\text{in}} \Phi_f \hat\sigma_f, \qquad
\mu_i' = \mu_i - O_i + I_i, \qquad
O_i = \sum_{f\,\text{out}} \Phi_f, \quad I_i = \sum_{f\,\text{in}} \Phi_f .
```

A bound that holds for every forward Euler step of a size up to
$\Delta t$ also holds for a strong-stability-preserving Runge–Kutta method, whose
stages are convex combinations of such steps. All statements here are about
one forward Euler step.

With the upwind values $\hat\sigma_f = \sigma_{\text{up}(f)}$ the step
{eq}`bounds-step` is
$\alpha_i' = \sigma_i (\mu_i - O_i) + \sum_{\text{in}} \Phi_f \sigma_{j(f)}$.
If no cell gives away more than it holds, $O_i \le \mu_i$, every weight is
nonnegative and they add up to $\mu_i'$: the new ratio is a mean of the
old ones of the cell and of those it receives from. This is the *full* upwind CFL
condition. Both limiters below start from this scheme.

## The interval limiter: no time step in the operator

`MixingRatio`, `RatioLimitedFlux` and `EdgeBoundOptions` clip each face
ratio into an interval around the upwind value. Give each cell bounds $[m_i, M_i]$ that
contain $\sigma_i$, and let $c > 0$ (`ratio_band`).

**Lemma 1.** Suppose that for every face with upwind cell $i$ and downwind
cell $j$

```{math}
:label: bounds-interval
m_j \le \hat\sigma_f \le M_j
\qquad\text{and}\qquad
\sigma_i - c\,(M_i - \sigma_i) \le \hat\sigma_f \le \sigma_i + c\,(\sigma_i - m_i) .
```

Then $m_i \le \sigma_i' \le M_i$ in every cell with
$(1 + c)\, O_i \le \mu_i$ and $\mu_i' > 0$.

*Proof.* In {eq}`bounds-step` write $\hat\sigma_f = \sigma_i + (\hat\sigma_f - \sigma_i)$ on
the outflow faces, use the second condition there and the first on the inflow faces:

```{math}
\begin{aligned}
\alpha_i' &\ge \sigma_i (\mu_i - O_i) - c\,(\sigma_i - m_i)\, O_i + m_i I_i \\
          &= m_i\,(\mu_i - O_i + I_i) + (\sigma_i - m_i)\,\bigl(\mu_i - (1 + c)\, O_i\bigr)
           \ \ge\ m_i\, \mu_i' .
\end{aligned}
```

The upper bound is the same with the signs turned. $\square$

Several things follow from what the proof does *not* use.

- **The bounds can come from any cells.** $M_i$ and $m_i$ enter only as
  numbers. The interval must contain the upwind value, or there would be
  nothing to blend toward, so $m_j \le \sigma_i \le M_j$: the
  neighbourhood of a cell has to hold the cells it receives from, which are
  among those that share a face with it. The smallest such neighbourhood that does not
  depend on the flow is the *star* of $2n + 1$ cells, `RatioNeighbourhood::Star`, the default. The *block* of
  $3^n$ cells admits more and bounds less.
- **Bounds by axis are stricter and prove no more.** With
  `RatioNeighbourhood::Axis` a face across the axis $b$ takes $m_i^b, M_i^b$ from the
  cell and its two neighbours along $b$. Those are inside the star's, so {eq}`bounds-interval`
  holds with the star's bounds and Lemma 1 gives the range of the star. Nothing
  better holds, because the cell also receives across the other axes. The narrower interval
  only clips more.
- **The bounds may be widened**, as `Relaxed` and `SmoothExtrema` do: the result
  is the widened range.
- **Compression is allowed for.** $\mu_i'$ is the new carrier. For the volume form it is
  $|c_i| - \Delta t\, (dF)_i$ with the volume flux $F$, and the lemma bounds
  $\alpha_i' / \mu_i'$.

**The time step.** For the volume form $\Phi_f = \Delta t\, |u_f|\, |f|$, and the
condition is $(1 + c)\, C_i \le 1$ with the upwind Courant number
$C_i = \Delta t \sum_{\text{out}} |u_f|\, |f| / |c_i|$. A stored carrier has face values
$\hat\rho_f$ of its own. If they are kept in $[0, \kappa \rho_i]$ with
$\rho_i = \mu_i / |c_i|$ (`FaceBound::Positive`), then $O_i \le \kappa\, C_i\, \mu_i$ and
$(1 + c)\, \kappa\, C_i \le 1$ is enough. Positivity itself is the lemma for the
volume form with $m = 0$ and $M = \infty$, where the export condition is
$0 \le \hat\rho_f \le (1 + c)\,\rho_i$ and $\kappa = 1 + c$.

**The factor $1 + c$ is sharp.** Take a cell whose outflow faces all carry the largest
ratio that {eq}`bounds-interval` allows, $\sigma_i + c\,(\sigma_i - m_i)$, and whose
inflow all has the ratio $m_i$. The inequalities in the proof are then equalities, and $\sigma_i' < m_i$
as soon as $(1 + c)\, O_i > \mu_i$. A limiter that looks at one face at a time has to
allow for this case. A small $c$ admits longer steps and less of the accurate flux: $c \to 0$ is
the upwind scheme. The bound can also be made to follow the Courant number,
$c_i = \mu_i / O_i - 1$ (Thuburn, 1996), and holds up to $C_i = 1$ then, but the
limiter turns into the upwind scheme as $C_i$ goes to 1. In a trial with the shapes below the
error at 0.9 was almost twice that at 0.45, so the library does not have it.

**Implicit steps.** The limiter knows no time step, so it can also be used in an implicit method, a
steady state or a model that integrates in time in its own way. A backward Euler step
$\alpha_i' + \sum_{\text{out}} \Phi_f \hat\sigma_f' - \sum_{\text{in}} \Phi_f \hat\sigma_f' = \alpha_i$, with the
face ratios of the new state and $\mu_i' + O_i - I_i = \mu_i > 0$, makes no new extrema for *any* $\Delta t$. Let
$\sigma_i'$ be the largest ratio of the new state in the neighbourhood of $i$. Then $M_i = \sigma_i'$, and
{eq}`bounds-interval` gives $\hat\sigma_f' \ge \sigma_i'$ on the outflow faces and $\hat\sigma_f' \le \sigma_i'$ on the
inflow faces, so that

```{math}
\alpha_i \ge \sigma_i'\, (\mu_i' + O_i - I_i) = \sigma_i'\, \mu_i ,
\qquad\text{that is}\qquad \sigma_i' \le \sigma_i .
```

A new maximum lies below the cell's old value, and the ratios stay between the smallest and the largest of all. This is
a statement about the solution of the implicit equation. The iteration that finds it has to converge, and Newton's
method can stall at the kinks of the clips.

**Relation to monolithic convex limiting.** Kuzmin (2020) writes the low-order scheme with
the graph viscosity $d_{ij}$ and bar states $\bar u_{ij}$, and limits the antidiffusive flux
$f_{ij}$ into cell $i$ so that $m_i \le \bar u_{ij} + f_{ij} / (2 d_{ij}) \le M_i$. For
linear advection with the upwind flux $2 d_{ij}\Delta t = \Phi_f$, and the bar state is the upwind value. On an inflow
face $f_{ij} / 2 d_{ij} = \hat\sigma_f - \sigma_{\text{up}}$, and the constraint is the
first condition of {eq}`bounds-interval`. On an outflow face $f_{ij}$ has the other sign, the constraint reads
$2 \sigma_i - \hat\sigma_f \in [m_i, M_i]$, and that is the second one with $c = 1$. So the interval
limiter with $c = 1$ is convex limiting on top of the upwind flux, the carrier is treated by
sequential limiting (Dobrev et al., 2018), and the time step is that of the
convex limiter.

**The product correction.** At velocity orders 4 and 6 the flux through a face has a part $P_f$ that
is no multiple of a face value. The proof needs only the ratio of the whole flux to the carrier's, so
the limiter acts on the effective value $\hat\sigma_f + P_f / G_f$.

## The flux limiter: the time step inside the operator

`LimitedFlux` (Zalesak, 1979, with a carrier) looks at the sum of what enters and leaves a cell.
Let $F^L$ be a low-order flux and $F^H$ an accurate one, both integrated over the step,
$\alpha^L = \alpha - d F^L$ and $A = F^H - F^L$. With $P_i^-$ the sum of
the parts of $A$ that leave the cell $i$ and $P_i^+$ of those that enter it,

```{math}
R_i^- = \min\Bigl(1,\ \frac{\alpha_i^L - m_i \mu_i'}{P_i^-}\Bigr), \quad
R_i^+ = \min\Bigl(1,\ \frac{M_i \mu_i' - \alpha_i^L}{P_i^+}\Bigr), \quad
\theta_f = \min\bigl(R^-_{\text{giver}},\ R^+_{\text{receiver}}\bigr),
```

where the giver and the receiver are those of $A_f$, and $F = F^L + \theta \odot A$.

**Lemma 2.** If $m_i \mu_i' \le \alpha_i^L \le M_i \mu_i'$, then
$m_i \mu_i' \le \alpha_i' \le M_i \mu_i'$ for $\alpha' = \alpha - dF$.

*Proof.* The factors lie in $[0, 1]$. What leaves the cell in $\theta \odot A$ is at most $R_i^- P_i^-$, and what enters it is not negative, so
$\alpha_i' \ge \alpha_i^L - R_i^- P_i^- \ge m_i \mu_i'$. The upper bound is the same with
what enters. $\square$

The bound is now as good as the low-order step. With the upwind flux
$F^L_f = \sigma_{\text{up}} G_f$ the low-order step keeps the star's range while
$O_i \le \mu_i$: the **full** upwind CFL number, for the price of knowing the
time step. The cell's budget replaces the worst case of each face, so the limiter also clips less.

The room close to the full CFL number is another matter. On a line at $C = 1$ the upwind step is a shift,
$\sigma_i^L = \sigma_{i-1}$, which is an end of the range of monotone data before the step. No correction in
its direction is allowed, and the scheme falls back to upwind. Zalesak's own bounds add the low-order values to the range
(`low_order_range`). The new values then lie in the range of the neighbours' neighbours, and still between
the smallest and the largest of all.

$\hat\sigma_f = \sigma_{\text{up}} + \theta_f (\sigma^H_f - \sigma_{\text{up}})$ is again a face value. A model
that moves $\alpha$ with it and uses the pairing adjoint of the same map in its momentum equation conserves
energy for every $\theta$, as it does for every reconstruction (the balance condition in
{doc}`well-balanced-reconstruction` starts from the same pair).

## 0-forms

The Lie derivative $L_X f = i_X df$ takes at a vertex $v$, for each axis $b$, a slope $\hat g_b$ that the
extrusion reconstructs from the slopes $g_e = (df)_e / |e|$ of the edges along $b$. With $g_u$ the
slope of the upwind edge, `FaceBound::Monotone` keeps $\hat g_b = r_b\, g_u$ with $r_b \in [0, \kappa]$.

**Lemma 3.** If $\kappa\, \Delta t \sum_b |u^b| / h_b \le 1$, then $f_v'$ lies in the range of $f$ over $v$ and its
upwind neighbours.

*Proof.* The upwind edge joins $v$ to its upwind neighbour $w_b$, so $u^b g_u = |u^b|\, (f_v - f_{w_b}) / h_b$ and

```{math}
f_v' = \Bigl(1 - \Delta t \sum_b \frac{|u^b|\, r_b}{h_b}\Bigr) f_v
       + \Delta t \sum_b \frac{|u^b|\, r_b}{h_b}\, f_{w_b} ,
```

a convex combination. $\square$

Nothing is asked of the divergence of $X$, and $h_b$ and $u^b$ can be those of the reference grid of a mapped
geometry. The bound works axis by axis and knows only the upwind neighbour of each, which is why it
costs more accuracy than that of a density.

**The whole rate, with the time step.** No conservation law ties the value at $v$ to what its neighbours do, so the rate
$R = L_X f$ can be limited as a whole. With $[m, M]$ the range of $f$ over $v$ and all its neighbours, `LimitedRate` takes the point of
$[-(M - f_v), f_v - m] / \Delta t$ nearest to $R$, which is $\theta R$ with $\theta \in [0, 1]$ since the interval contains 0.

**Lemma 4.** $f_v - \Delta t\, \theta R \in [m, M]$ for every $R$ and $\Delta t$, and no smaller change of $R$ has this property. The
upwind rate, and every rate that `FaceBound::Monotone` with $\kappa = 1$ lets through, has $\theta = 1$ if
$\Delta t \sum_b |u^b| / h_b \le 1$.

*Proof.* The first part is the definition of the interval. The second is Lemma 3 with $\kappa = 1$. $\square$

An accurate rate with the order of the reconstruction is thus changed only where its own Euler step would leave the range, at
extrema and next to jumps.

## Smooth extrema

A strict bound clips every maximum: the cell averages next to a peak are lower than the
face values there. The clipped scheme converges at order 2.4 in $L_1$ and 1.6 in the maximum norm, whatever the
reconstruction. The bounds have to be widened by an amount of order $h^2$, but only there.

**How much is needed.** Take $\sigma(x) = -\tfrac{s}{2} (x - x_0)^2$ on cells of width 1, whose second difference is $-s$, and the
cell average $\sigma_0 = -s\,(x_0^2 / 2 + 1/24)$ of the cell $[-\tfrac12, \tfrac12]$, the largest one for $|x_0| \le \tfrac12$. The
value at its face $x = \tfrac12$ is

```{math}
\sigma(\tfrac12) = \sigma_0 - s\,\bigl(\tfrac{1}{12} - \tfrac{x_0}{2}\bigr) .
```

If the cell exports through that face, {eq}`bounds-interval` asks for $c\,(M_0 - \sigma_0) \ge s\,(\tfrac1{12} - \tfrac{x_0}2)$. The worst case is a peak
at the other face, $x_0 = -\tfrac12$: a widening $r s$ of $M_0$ has to have $r \ge 1/(3c)$. If the peak sits on the face,
$x_0 = \tfrac12$, the value exceeds both averages by $s/6$, so the import condition asks for $r \ge 1/6$, which is the weaker one for
$c \le 2$. The default $c = 1$, $r = \tfrac12$ (`ratio_relaxation`) satisfies both. For a 0-form the derivative
of $f = -\tfrac{s}{2}(x - x_0)^2$ at the vertex 0 is $s x_0$ and the upwind slope $s\,(\tfrac12 + x_0)$; at $x_0 = -\tfrac12$ the
second vanishes and the first is $-s/2$, and an interval widened by $\kappa\, r s$ holds it from $r \ge 1/(2\kappa)$ on.
The study measures both thresholds: at 0.25 and 0.2 the order is lost, at 0.34 and 0.26 it is there.

**Where to widen.** At a jump the second difference is the jump itself. `Relaxed`, which widens everywhere, therefore
bounds nothing at a front except by its global bounds. A curvature of one sign (the test of Suresh and Huynh, 1997) is not enough in 2D, since
features two or three cells wide have one too, and they grow. `SmoothExtrema` asks for two things: the data are not monotone over
five cells, and the curvature is *steady*, no second difference being twice another. With the smallest and the largest of three
second differences, $d_{\min}$ and $d_{\max}$, and $S$ the smaller of the largest rise and the largest fall among the five cells,

```{math}
M_i \to M_i + r \min\bigl(S,\ (d_{\min} - 2 d_{\max})^+\bigr), \qquad
m_i \to m_i - r \min\bigl(S,\ (2 d_{\min} - d_{\max})^+\bigr) .
```

On a parabola this is $r$ times its second difference, on monotone data and at a front it is zero. It is continuous in the data, so the limiter
stays differentiable away from kinks. The bound that is kept is the widened one: a single step can leave the strict range at an extremum that looks resolved.

## TRiSK operators

`MassFluxRatio` turns the mass flux $\tilde F_e = h_e V_e$ into $r \odot \tilde F$ with $r_e = \hat h_e / h_e$, that is into $\hat h_e V_e$: a face value of the
thickness times the volume flux $V_e = \tilde F_e / h_e$. Lemma 1 for the volume form applies as it stands. The same $r$
multiplies the gradient of the Bernoulli function in the momentum equation, so energy is conserved whatever the bound does.

With `QScheme::Accurate` the vorticity equation is $\partial_t \eta = -d\,(\hat q \odot W\tilde F)$ up to the sign convention, and applying $R$ to the
continuity equation gives $\partial_t (R\tilde h) = -d\,W\tilde F$ with the same convention: potential vorticity compatibility says that the dual mass moves with the flux
$W\tilde F$. So $q$ is the ratio of the first lemma with $\mu = R\tilde h$ and $\Phi_e = \Delta t\, |(W\tilde F)_e|$. With
`QScheme::EnergyConserving` the coefficient of $W_{e,e'}$ is the mean of two edge values. The flux of $\eta$ through an edge is then no face value times
the flux of $R\tilde h$, and nothing follows for $q$.

## What each limiter guarantees

$C$ is the part of its volume (or of its carrier) that a cell gives away in a forward Euler step.

| Limiter | Bounded quantity | Range | Time step |
|---|---|---|---|
| `FaceBound::Positive` | density | $\ge 0$ | $\kappa C \le 1$ |
| `MixingRatio::volume()` | density over moving volume | star, block, or global | $(1 + c)\, C \le 1$ |
| `MixingRatio` with a carrier | ratio | star, block, or global | $(1 + c)\, \kappa C \le 1$ |
| `LimitedFlux` | density over moving volume, or ratio | star or block | $C \le 1$ |
| `LimitedFlux`, `low_order_range` | the same | neighbours of neighbours | $C \le 1$ |
| `FaceBound::Monotone` | 0-form | vertex and upwind neighbours | $\kappa\, \Delta t \sum_b \lvert u^b\rvert / h_b \le 1$ |
| `LimitedRate` | 0-form | star or block | any |
| `EdgeBound::Positive` | thickness | $\ge 0$ | $\kappa C \le 1$ |
| `EdgeBound::Local` | thickness over moving volume; $q$ with `Accurate` | star or block | $(1 + c)\, C \le 1$ |

`Relaxed` and `SmoothExtrema` widen the range, and `lower` and `upper` cut it. For the global bounds alone the interval's second condition uses them
too, so the time step is the same.

## What they cost

Errors of WENO5 at velocity order 2 with SSP-RK3 (relative $L_1$, $100^2$ cells): the slotted cylinder, cone and hump of LeVeque
after one rotation and in the time-reversing deformation, half the full CFL number unless it is given, and the order on
smooth data in $L_1$ and in the maximum norm.

| Densities | Rotation | Deformation | Order |
|---|---|---|---|
| no limiter | 0.177 | 0.208 | 5.0, 5.0 |
| `Local`, `Axis` | 0.229 | 0.271 | 2.4, 1.6 |
| `Local`, `Star` | 0.204 | 0.246 | 2.4, 1.6 |
| `Local`, `Block` | 0.195 | 0.238 | 2.4, 1.6 |
| `SmoothExtrema`, `Star` | 0.187 | 0.235 | 5.0, 5.0 |
| `LimitedFlux` | 0.183 | 0.219 | 2.5, 1.7 |
| `LimitedFlux`, 0.99 of the full CFL number | 0.185 | 0.300 | |
| `LimitedFlux`, `low_order_range`, 0.99 | 0.185 | 0.231 | |

| Other fields, rotation | no limiter | strict, `Axis` | strict, `Star` | `SmoothExtrema`, `Star` |
|---|---|---|---|---|
| 0-form, `FaceBound` | 0.264 | 0.358 | | 0.310 |
| 0-form, `LimitedRate` | 0.264 | | 0.283 | 0.271 |
| thickness of `MassFluxRatio` | 0.196 | 0.251 | 0.224 | 0.206 |
| potential vorticity of `TriskQ` | 0.205 | 0.265 | 0.236 | 0.219 |

`Star` proves what `Axis` proves and is more accurate in every case, which is why it is the default. `Block` is a little more
accurate still, and its guarantee is a wider range. One evaluation of $L_X \alpha$ costs, relative to the unlimited scheme
(compiled kernels, WENO5-Z):

| | 2D | 3D |
|---|---|---|
| `FaceBound::Positive` | 1.1 | 1.1 |
| `Global` in [0, 1] | 2.2 | 2.3 |
| `Local`, `Axis` | 2.2 | 2.3 |
| `Local`, `Star` | 2.6 | 3.0 |
| `Local`, `Block` | 3.0 | 8.6 |
| `SmoothExtrema`, `Star` | 3.9 | 4.3 |
| `LimitedFlux` | 3.1 | 3.7 |
| `LimitedFlux`, `SmoothExtrema` | 4.1 | 5.1 |
| `LimitedFlux`, `low_order_range` | 3.6 | 4.4 |
| 0-form, `Monotone` | 1.0 | 0.9 |
| 0-form, `SmoothExtrema` | 1.6 | 1.5 |

The study (`tools/studies/local-bounds/`, `FINDINGS.md`) has the other cases: a tracer on a varying mass, block stencils, the 3D deformation, more than one
pass of the flux limiter, and its results up to the full CFL number.

## Literature

- S. T. Zalesak, *Fully multidimensional flux-corrected transport
  algorithms for fluids*, J. Comput. Phys. 31 (1979): the flux limiter.
- J. Thuburn, *Multidimensional flux-limited advection schemes*, J. Comput.
  Phys. 123 (1996): bounds of an outflow that follow the Courant number.
- C. Schär and P. K. Smolarkiewicz, *A synchronous and iterative
  flux-correction formalism for coupled transport equations*, J. Comput.
  Phys. 128 (1996): more passes, and tracers limited with their mass.
- A. Suresh and H. T. Huynh, J. Comput. Phys. 136 (1997): the curvature
  measure of the monotonicity-preserving schemes.
- X. Zhang and C.-W. Shu, J. Comput. Phys. 229 (2010): global bounds by
  scaling a reconstruction toward the cell average.
- W. C. Skamarock and A. Gassmann, Mon. Wea. Rev. 139 (2011): flux
  correction for transport on C-grids.
- P. H. Lauritzen and J. Thuburn, Q. J. R. Meteorol. Soc. 138 (2012): the
  mixing diagnostics of the study.
- V. Dobrev, Tz. Kolev, D. Kuzmin, R. Rieben and V. Tomov, *Sequential
  limiting in continuous and discontinuous Galerkin methods for the Euler
  equations*, J. Comput. Phys. 356 (2018): a carrier first, then the ratios.
- J.-L. Guermond, M. Nazarov, B. Popov and I. Tomas, SIAM J. Sci. Comput. 40
  (2018): convex limiting and relaxed bounds.
- D. Kuzmin, *Monolithic convex limiting for continuous finite element
  discretizations of hyperbolic conservation laws*, Comput. Methods Appl.
  Mech. Engrg. 361 (2020): the interval limiter for general systems.
