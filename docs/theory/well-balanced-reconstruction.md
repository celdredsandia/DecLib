# Well-balanced reconstruction

A model with gravity or bathymetry has rest states: a lake with a flat
surface, an atmosphere in hydrostatic balance. A scheme is well balanced
if it keeps such a state at rest to round-off and resolves small
perturbations of it with errors set by the perturbation, not by the
background. This page derives where the extrusion reconstruction enters
a rest state of a DEC model, which rest states are balanced with any
reconstruction, and what a reference state adds. The interface is
described in {doc}`../user-guide/products` (section "Reference states").

## The balance condition

Take a model with densities $D_i$ (twisted $n$-forms: mass or depth,
entropy or buoyancy density, tracers) and the 0-forms
$B_i = \delta H / \delta D_i$ computed from the cell values through a
Hodge star. In the momentum (Lie–Poisson) form and in the velocity form

```{math}
\begin{aligned}
\partial_t D_i + d\,(D_{i,f}\, u_f) &= 0, \\
\partial_t m + (\text{advection of } m) + \textstyle\sum_i D_{i,f}\, dB_i &= 0
  &&\text{(momentum form)}, \\
\partial_t u + (\text{rotational term}) + \textstyle\sum_i s_{i,f}\, dB_i &= 0
  &&\text{(velocity form, } s_{i,f} = D_{i,f} / \rho_f),
\end{aligned}
```

with $D_{i,f}$ the face value of $D_i$ that the interior product
reconstructs. Energy conservation asks for the same face values in the
transport and in the momentum equation: the second is the pairing adjoint
of the first with the reconstruction frozen
(`InteriorProduct::approximate_jacobian_left` and its pairing adjoint).
At rest every flux vanishes, and the state is steady exactly when, on
every face,

```{math}
\sum_i D_{i,f}\, (dB_i)_f = 0. \qquad (*)
```

That is the only place a reconstruction enters a rest state. Two things
decide whether $(*)$ holds: the face values, and whether the cell values
are an equilibrium of the discrete model at all.

## The cells must be a discrete equilibrium

$(*)$ is a condition on cell values through the $B_i$ the model computes.
With a diagonal star $B_i$ is a function of the cell means, so a lake at
rest needs $\star h + b$ constant with the model's own $b$. The de Rham map
(cell integrals) of a continuous lake, next to $b$ sampled at the cell
centres, misses that by $O(h^2)$, for every reconstruction, the centered
one included. A reconstruction that reads only the cells cannot repair a
state that is not a discrete equilibrium. Three ways to get one:

1. where the equilibrium is a pointwise relation between the $B_i$ (lakes,
   isothermal and isentropic states), set the cell-centre values and apply
   the star from 0-forms, $h = \star(h_0 - b)$;
2. keep the given cells and supply the face values $(*)$ asks for (the
   secant $-(dB_\rho)_f / (dB_S)_f$ for a two-density model);
3. keep centered face values and move the cells into discrete balance by
   solving $(*)$ on the model's own residual.

All three are the model's job, since $(*)$ contains its Hamiltonian.

## What is balanced without a reference

For cells that are a discrete equilibrium:

- **One density** (shallow water, $B = g(\star h + b) + K$): $(*)$ is
  $dB = 0$, with no reconstruction in it. Every such lake is steady to
  round-off for every rule and any bathymetry, steps included. (Collocated
  finite volume schemes need hydrostatic reconstruction here because their
  dissipation follows the wave speeds; the extrusion upwinds by $u$, which
  vanishes.)
- **Every $dB_i = 0$** (isothermal rest states).
- **Uniform ratios** (isentropic states; thermal lakes with uniform
  buoyancy): the rules reproduce constants and the weights are scale
  invariant, so $S_f = s_0 h_f$ to round-off and $(*)$ reduces to a
  difference of 0-forms.
- **Uniform products, centered only**: the centered face values obey a
  discrete product rule, $\bar h\, dS + \bar S\, dh = d(hS)$, which keeps a
  thermal lake with flat bottom and $h^2 s$ constant. Upwind-biased and
  nonlinear rules lose it.

Not balanced: rest states where a ratio and its conjugate $B$ both vary
(stratified atmospheres, buoyancy following the bottom), where $(*)$ fixes
a face ratio no consistent reconstruction hits, with a second-order
residual whatever the order of the rule; perturbations of a rough
background, where the smoothness indicators see the background; and
moving equilibria (moving water, geostrophic balance), which involve the
kinetic energy and potential vorticity operators as well.

## Reconstructing the deviation from a reference

A reference $\alpha_{\mathrm{ref}}$ in the space of $\alpha$ has cell
densities $r_m$ and a single-valued face value $r_f$. For any rule with
weights $\lambda(v)$ the face value becomes

```{math}
w_m = v_m - r_m, \qquad \hat a_f = r_f + \sum_m \lambda_m(w)\, w_m ,
```

with the weights (and the WENO epsilon scale) computed from the deviation.
Without limiters this is two interior products,

```{math}
i_X \alpha = i_X^{\mathrm{rule}}(\alpha - \alpha_{\mathrm{ref}})
  + i_X^{\mathrm{centered}}\, \alpha_{\mathrm{ref}} .
```

Then:

1. **Exact:** $\alpha = \alpha_{\mathrm{ref}} + c\,\mu$ ($\mu$ of constant
   density, $c$ any number) gets $\hat a_f = r_f + c$ from either upwind
   side, so one stored state balances a one-parameter family (every level
   of a lake with $\alpha_{\mathrm{ref}} = \star(H_0 - b)$);
2. **Single valued:** at the reference the face values are $r_f$ whatever
   the upwind side, and with scale-invariant weights a perturbation of
   size $\delta$ moves them by exactly $\delta$ times the response to the
   unit perturbation;
3. **Perturbation accurate:** the nonlinear weights see only $w$, so a
   smooth perturbation of a rough reference is reconstructed at the
   design order of the rule.

The structure the extrusion keeps for any face value
($d L_X = L_X d$, conservation of $n$-forms, $L_X f = i_X df$) is kept.
The map $\alpha \mapsto i_X \alpha$ is affine: its linear part is the
rule's reconstruction with the weights frozen at the deviation, and the
constant part a lift, as for boundary data.

A stored reference balances that state and its affine family. In the form
of $(*)$ the isothermal and isentropic families are balanced without any
reference, which is why a stored reference is enough for rest states.

## Ratio references and the secant face ratio

For two densities $h$ and $S = s h$, $(*)$ reads
$h_f\,(dB_h + s_f\, dB_S) = 0$ with $s_f = S_f / h_f$: the face ratio must
be the secant $s_f = -dB_h / dB_S$ of the state on every face where
$dB_S 
e 0$, and $h_f$ is free. A reference in ratio form fixes exactly
that. With $\sigma_{\mathrm{ref}} = S_{\mathrm{ref}} / h_{\mathrm{ref}}$ cell
by cell, a face ratio $\sigma_{\mathrm{ref},f}$ and the live carrier $h$,

```{math}
w_m = S_m - \sigma_{\mathrm{ref},m}\, h_m, \qquad
i_X S = \sigma_{\mathrm{ref},f}\, i_X^{\mathrm{rule}} h + i_X^{\mathrm{rule}} w ,
```

so the face ratio is $s_f = \sigma_{\mathrm{ref},f} + \hat w_f / \hat h_f$.
At the reference ratio $w = 0$, $s_f = \sigma_{\mathrm{ref},f}$ whatever
$\hat h_f$ (the upwind side and the weights of the rule), and every
$S = (\sigma_{\mathrm{ref}} + c) h$ has $s_f = \sigma_{\mathrm{ref},f} + c$
for scale-invariant weights. The face ratio itself is a choice:

- the quotient of the centered face densities,
  $ar S_f / ar h_f$. For a flat-bottom lake with $h^2 s = C$ it is
  $C / (h_L h_R)$, which is the secant of $B_h = S/2$, $B_S = h/2$; for
  stratified states it is a second-order approximation of the secant;
- the secant itself, supplied as data. Computed from the state's own
  $B$, it makes that state a discrete equilibrium whatever its cells
  (the second construction of the section on discrete equilibria), and by
  the mean value theorem it is a second-order face value of the ratio.

Bounds of the ratio stay bounds of the ratio itself, since the deviation
obeys no maximum principle; with a reference they are not applied yet.

## The approaches in the literature

- **Reconstructing an equilibrium variable** ($h + b$ instead of $h$:
  Audusse, Bouchut, Bristeau, Klein and Perthame, SIAM J. Sci. Comput.
  2004; Kurganov and Petrova, Commun. Math. Sci. 2007; Xing and Shu, JCP
  2005 and 2006; Noelle, Pankratz, Puppo and Natvig, JCP 2006): here an
  offset reference $\alpha_{\mathrm{ref}} = \star(H_0 - b)$.
- **Source terms with the weights of the flux** (Xing and Shu, JCP 2005):
  here the pairing adjoint of the frozen reconstruction.
- **Deviation from a stored equilibrium** (Botta, Klein, Langenberg and
  Lützenkirchen, JCP 2004; Berberich, Chandrashekar and Klingenberg,
  Comput. Fluids 2021; the reference states of atmospheric models): any
  equilibrium, any dimension and grid, no equation of state in the
  scheme. This is the mechanism above.
- **Local equilibrium reconstruction** (Käppeli and Mishra, JCP 2014;
  Chandrashekar and Klingenberg, SIAM J. Sci. Comput. 2015; Li and Xing,
  JCP 2016; Grosheintz-Laval and Käppeli, JCP 2019; Castro and Parés,
  J. Sci. Comput. 2020): the member of an equilibrium family through each
  cell's data is subtracted. It balances a family without a stored state
  but needs the model's equation of state inside the reconstruction.
- **Discretely well balanced** schemes (Berberich, Käppeli, Chandrashekar
  and Klingenberg, Commun. Comput. Phys. 2021) balance a discrete
  approximation of the equilibrium, as in the second and third ways of
  setting cells above.
- **Moving water and geostrophic equilibria** (Noelle, Xing and Shu, JCP
  2007; Chertock, Dudzinski, Kurganov and Lukáčová-Medvid'ová, Numer.
  Math. 2018; Kurganov, Liu and Zeitlin, JCP 2020) are not covered.

## What the study recommends

The measured comparison of every option (one-density and stratified rest
states, references in motion, shores, bounded ratios, mapped grids, block
stencils, implicit time stepping and cost) and the recommendations by
situation are in the user guide, section "Choosing a reference" of
{doc}`../user-guide/products`, and in `FINDINGS.md` of
`tools/studies/well-balanced-weno/`.
