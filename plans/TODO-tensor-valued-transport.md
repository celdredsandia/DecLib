# Plan: transport of tensor-valued forms

This file is a plan, not documentation. It says what DecLib++ can
transport today when a form takes values in a bundle, what the transport
of tensor-valued forms on `R^n` needs (the covariant and the ordinary Lie
derivative), which structures of the tensors of continuum mechanics a
discrete transport can keep and how (symmetry, frame indifference,
positive definiteness, the sign of the determinant of the deformation
gradient, involutions), the design that adds them, how it is tested and
documented, the order of work, and the questions to decide (section P).
The matching item of `TODO.md` is narrowed as steps land; the file stays
in `plans/` as a record when the work is done.

Scope, as requested (Chris, 2026-12-24): extend the transport operators
to bundle-valued forms, specifically tensor-valued forms on `R^n`, with
both the covariant and the ordinary Lie derivative, and with limiters or
methods that keep features such as the positivity of the deformation
gradient and the other structures of the tensors of continuum mechanics.

**Status: proposed, not decided.** Section P lists 20 questions, each with
a suggested default. No step starts before Chris has answered them.

**Requirement for every step** (Chris, 2026-12-23, for the limiting plan;
taken over here): every new operator and option uses the stencil
language (written as statements, or lowered to it) and is fully
differentiable in all its inputs. A step that cannot meet this for some
case says which one and why, and adds it to `TODO.md`.

The statements marked "measured" come from a small offline study written
for this plan (NumPy, not library code). Its scripts and output are in the
project files folder, `tensor-transport-study/` (not in the repository):

- `tt2d.py`: a periodic unit square, discretely divergence-free face
  fluxes from a stream function, WENO5-Z pencil face values with the fixed
  tiny epsilon, SSPRK3. Case A moves a symmetric tensor by its components
  in solid-body rotation (100 x 100, one revolution). Cases B and C move
  `b = F F^T`, the deformation gradient `F` and the labels `X^A` in
  LeVeque's time-reversing deformation flow, which returns every field to
  its start at time `T`;
- `fiber0d.py`: one time step of the fiber term alone, at a point.

The numbers are those of the study's scheme, not of the library; step 3
repeats them with the library's study driver.

Contents

- A. What exists now
- B. The continuous picture
- C. Analysis, with measurements
- D. What is missing
- E. Design: tensor bundles and fiber algebra
- F. Design: the two Lie derivatives
- G. Design: shared weights and invariant limiters
- H. Design: convex-set limiting
- I. Design: the fiber action
- J. Design: the deformation gradient
- K. Walls, cut cells, block stencils, mapped grids
- L. Linearization, derivatives, adjoints and the stencil language
- M. Interface
- N. Tests, study and documentation
- O. Order of work
- P. Questions
- Q. Not in this plan
- R. References

---

## A. What exists now

| Piece | What it does for bundle-valued forms | Limits |
|---|---|---|
| `Bundle` | `scalar()`, `trivial(r)`, `tangent(n)`, `cotangent(n, fiber orientation)`, `Custom`; `dual()` swaps tangent and cotangent | No tensor bundle. At most 9 fiber components per cell (`stag::detail::max_components`) |
| `TrivialConnection`, `CovariantExteriorDerivative` | Fibers are stored in the global Cartesian frame, so transport between cells is the identity and `d^nabla` is `d` on each component, on every geometry | Any other connection throws |
| `HodgeStar`, pairings, `Wedge` | Componentwise; `FiberProduct` has `scalar`, `dot`, `cross`, `scale` | No general contraction of fibers |
| `InteriorProduct` (extrusion) | Componentwise. The nonlinear weights (WENO, TENO, limiters) and their epsilons are computed for each fiber component on its own | The components are reconstructed independently |
| `LieDerivative` | Scalar and trivial bundles: componentwise. Tangent and cotangent: adds the fiber term `-(grad X) T` or `(grad X)^T omega`, with `grad X` at the cell centre from `VelocityGradient`. `LieFiber::Adjoint` builds the fiber term of a momentum density as a pairing adjoint, so that `<L_u m, u> = 0` | One fiber leg only. The fiber term is second order. The componentwise operator on a tangent bundle (the covariant Lie derivative) has no name: it needs a retyped space |
| `VelocityGradient` | `d_b X^a` at the cell centres of any space, values in `Bundle::trivial(n^2)` | Second order |
| `FaceBound`, `MixingRatio`, `RatioBounds`, `FluxLimiter` | Bounds of scalars: positivity, local ranges of a ratio, of a plain density and of a 0-form | `MixingRatio` and `FluxLimiter` take twisted scalar `n`-forms only. `plans/TODO-local-bounds-limiting.md` leaves bundle-valued forms out (its B.5 and O): "no maximum principle, so no local bound" |
| `PointwiseMap`, `PointFunction`, `StencilOperator` | Functions of the values at a point, with derivatives; statements see the fiber components of each input | No small-matrix functions (determinant, inverse, eigenvalues, exponential) |

Other facts the design leans on:

- Every limiter of the extrusion blends a face value toward the upwind
  cell with one factor `theta_f`, frozen with the reconstruction weights,
  so every linearization stays linear with an exact matrix-free adjoint.
- `d L_X = L_X d` holds to round-off for every scheme, because both terms
  of Cartan's formula use the same interior product.
- Time stepping lives in user libraries. One operator takes a time step
  so far, `FluxLimiter`, as a scalar form in a `GlobalSpace`.
- Step 8 of the stencil plan (in review) deletes the hand-written pencil
  kernels of `src/stag/interior.cpp`: operators run their own lowered
  statements. New work is written as statements only.

## B. The continuous picture

### B.1 Tensor-valued forms and their legs

A tensor-valued `k`-form on a domain of `R^n` assigns to each `k`-cell a
tensor. Its indices come in two kinds, and the choice of kind for each
index is the main design decision for any quantity:

- **form legs**: the `k` antisymmetric indices the form is integrated
  over. Transport acts on them through Cartan's formula, and `d` commutes
  with it exactly;
- **fiber legs**: the indices of the value. Each is a tangent leg (a
  vector index), a cotangent leg (a covector index) or a label leg (an
  index of a trivial bundle `R^r`, such as a material coordinate, that the
  flow does not touch).

In the global Cartesian frame a fiber with legs `l_1 ... l_m` is an array
of `prod dim(l_i)` numbers, and the connection is trivial: comparing
fibers at two cells needs no transport.

### B.2 Two Lie derivatives

For a vector field `X`, with `G = grad X` (`G^a_b = d_b X^a`):

- **Covariant Lie derivative.**
  `L^nabla_X T = d^nabla i_X T + i_X d^nabla T`: Cartan's formula with
  the covariant exterior derivative. It moves the form legs with the flow
  and carries the fiber along by parallel transport. With the trivial
  connection it is the scalar Lie derivative of each Cartesian component.
  On a 0-form it is the material derivative `X . grad T` of each
  component. On an `n`-form it is the flux form `d^nabla (i_X T)`, which
  conserves the integral of each Cartesian component: this is the
  transport term of the momentum equation in conservation form. It
  commutes with `d^nabla` because the connection is flat.
- **Ordinary Lie derivative.** The flow also drags the fiber: the tangent
  map of the flow acts on every tangent and cotangent leg,
  `L_X T = L^nabla_X T - rho_*(G) T`, where `rho_*(G)` acts on a tangent
  leg as `+G` and on a cotangent leg as `-G^T`, and not at all on a label
  leg:

  ```
  (L_X T)^{a..}_{b..} = L^nabla_X T^{a..}_{b..} - G^a_c T^{c..}_{b..} - ... + G^c_b T^{a..}_{c..} + ...
  ```

  For one leg this is what `LieDerivative` does today. The fiber term is
  pointwise and algebraic. Its exact flow over a time `tau` with `G`
  frozen is the group action `T -> rho(exp(tau G)) T`: for a tensor with
  two tangent legs the congruence `E T E^T`, `E = exp(tau G)`.

Both are needed. The momentum density of a fluid obeys
`d_t m + L^nabla_u m = d^nabla sigma` in conservation form and
`d_t m + L_u m = ...` in the Lie-Poisson form; a conformation tensor obeys
`d_t c + L_u c = ` relaxation; a stress in the frame of a rigid rotation
obeys neither (B.3).

### B.3 The objective rates are one family

The rates of continuum mechanics differ only in the generator that acts
on the fiber, `A(G) = W + a D` with `D` and `W` the symmetric and the
skew part of `G`:

| Rate | Generator on a tangent leg | In this language |
|---|---|---|
| Material derivative | none | covariant Lie derivative |
| Upper convected (Oldroyd) | `G` (`a = 1`) | ordinary Lie derivative, tangent legs |
| Lower convected (Cotter-Rivlin) | `-G^T` (`a = -1`) | ordinary Lie derivative, cotangent legs |
| Jaumann (corotational) | `W` (`a = 0`) | a rotation of the fiber: keeps every eigenvalue |
| Gordon-Schowalter, Johnson-Segalman | `W + a D` | between them |
| Truesdell | `G`, on the density | ordinary Lie derivative of the tensor-valued `n`-form (the divergence term is the form's own) |

So one fiber term with a selectable generator covers them, and the
Truesdell rate needs no option: it is what a twisted `n`-form with two
tangent legs gets.

### B.4 Where the tensors of continuum mechanics live

| Quantity | Natural type | Equation | Structure |
|---|---|---|---|
| Velocity `u` | tangent-valued straight 0-form | | exists |
| Momentum density `m` | cotangent-valued twisted `n`-form | both Lie derivatives | exists |
| Stress, momentum flux | cotangent-valued twisted `(n-1)`-form; its divergence is `d^nabla` | | symmetry of the stress |
| Velocity gradient | `d^nabla u`, tangent-valued straight 1-form | | |
| Labels `X^A` (the reference map) | label-valued straight 0-form | `d_t X + i_u dX = 0` | a diffeomorphism |
| Inverse deformation gradient `g^A = dX^A` (the distortion or cobasis) | label-valued straight 1-form | `d_t g + L_u g = 0`, Cartan only | `dg = 0`; `det g > 0`; `rho = rho_0 det g` |
| Cofactors `rho F_A` (the conservative deformation gradient) | label-valued twisted `(n-1)`-form, `rho_0` times the wedge of the other labels | `d_t B + L_u B = 0`, Cartan only | closed |
| Deformation gradient `F^a_A` as a value | tangent x label, straight 0-form | `d_t F + L_u F = 0`, ordinary on the tangent leg | `det F > 0` |
| Left Cauchy-Green `b = F F^T`, conformation tensor | two tangent legs, symmetric; a 0-form, or the density `rho b` as a twisted `n`-form | upper convected | positive definite; `det b = (rho_0 / rho)^2` |
| Strain metric `c = sum_A g^A x g^A`, Almansi strain | two cotangent legs, symmetric | lower convected | positive definite; derived from `g` |
| Deviatoric stress (hypoelastic, plastic) | two legs, symmetric, traceless | a rate of B.3 | `|s| <= sqrt(2/3) Y` (inside the yield surface) |
| Reynolds stress, pressure tensor of a moment closure | two tangent legs, symmetric, twisted `n`-form | covariant or ordinary | positive definite (realizable) |
| Q-tensor of a liquid crystal | symmetric, traceless | corotational | eigenvalues in `(-1/3, 2/3)` |
| Director, rotation field | unit vector; `SO(n)` | corotational | on a sphere or a group |

The deformation gradient appears four times. Three of its forms have only
label legs in the fiber: their transport is Cartan's formula on scalar
components, which the library has, and their involutions (`dg = 0`,
`dB = 0`) hold to round-off for every scheme. The minors of `g` are the
wedge products of the label 1-forms, in degrees 1, 2, ..., `n`: the
triple (`F`, cofactor, determinant) of polyconvex elasticity is a piece
of the de Rham complex of the labels.

### B.5 The structures, by kind

1. **Linear constraints**: symmetry, skew symmetry, zero trace. A
   subspace of the fiber.
2. **Frame indifference**: a constant rotation `Q` of the fiber frame
   commutes with the scheme, `S(rho(Q) T) = rho(Q) S(T)`.
3. **Convex sets**: positive (semi)definite tensors; eigenvalues in an
   interval; a bounded trace; a bounded deviatoric norm (a yield
   surface); a determinant floor of a positive definite tensor
   (`det^{1/n}` is concave on the cone, by Minkowski's inequality).
4. **Sets that are not convex**: `det F > 0`, `det F = 1`, rotations, unit
   vectors; an upper bound of the determinant of a positive definite
   tensor.
5. **Involutions**: `dg = 0`, `dB = 0`.
6. **Conservation** of the Cartesian components of a tensor density
   (covariant Lie derivative only: the ordinary one does not conserve
   them in the continuum either).
7. **Compatibility** between transported quantities: `rho = rho_0 det g`,
   `b = F F^T`, a tensor per unit mass moved by the mass flux.
8. **Duality**: `<L_w T, S> = <w, T diamond S>`, the terms of Lie-Poisson
   brackets with an advected tensor.

## C. Analysis, with measurements

### C.1 Shared weights give kinds 1 and 2 for free

A reconstructed face value is `T_f = sum_j lam_j T_j` over the cells of
the stencil. If the weights `lam_j` are the same numbers for every fiber
component, the face value commutes with every linear map of the fiber:
linear constraints are kept exactly, and the scheme is frame indifferent
as soon as the weights are computed from invariants. The sum over the
components of the smoothness indicators (and of the epsilon scales) is the
indicator of the Frobenius norm, which is invariant under rotations of
every leg. Today each component has its own weights, so neither holds
(the trace of a traceless tensor is not kept by three separately weighted
diagonal components).

Measured, case A (background `1e-3` times the identity, a slotted cylinder
with eigenvalues 1 and 0.05 at 30 degrees, a smooth hump whose principal
axis turns; the equivariance column is the largest difference between the
result for the data turned by a fixed 30 degrees and the turned result):

| Scheme | L1 error | Smallest eigenvalue | Largest | Leaves the local eigenvalue range by | Equivariance |
|---|---|---|---|---|---|
| Upwind | 1.190 | `1.000e-3` | 1.000 | round-off | `1e-15` |
| WENO5-Z, weights per component (today) | 0.2408 | `-7.4e-2` | 1.055 | `1.7e-2` | `2.6e-2` |
| WENO5-Z, shared weights | 0.2397 | `-7.4e-2` | 1.055 | `1.7e-2` | `2e-9` |
| Shared weights, limited to the positive cone (C.2) | 0.2442 | `6.4e-5` | 1.053 | `1.6e-2` | `1e-9` |
| Shared weights, limited to the local eigenvalue range | 0.3016 | `1.000e-3` | 1.000 | `1e-12` | `4e-4` |

Shared weights cost nothing in accuracy here and are cheaper (one set of
weights instead of one per component). In case B they are also more
accurate, because the components of a tensor that turns are not smooth
one by one: at 100 x 100 and `T = 2` the error of `b` at the final time
is `1.9e-4` with shared weights against `2.2e-3` per component, and the
determinant, which is 1 exactly, stays in `[0.995, 1.006]` against
`[0.899, 1.071]`.

The equivariance of the weights is `2e-9` and not round-off because the
tiny epsilon amplifies round-off where the data are flat. The eigenvalue
range limiter is invariant in exact arithmetic, but its factor jumps at
states on the apex of their set (C.3), which amplifies round-off to
`4e-4`.

### C.2 Convex sets: the lemma of the limiting plan holds as it stands

The lemma of `plans/TODO-local-bounds-limiting.md`, C.1, uses nothing but
convexity. Let `sigma` be a tensor per unit of a scalar carrier (a tensor
density over a mass density, or over the volume form), `Phi_f >= 0` the
carrier's flux through face `f` times `dt`, `m_i` the carrier's mass, and
`K_i` a closed convex set that contains `sigma_i`. If every face `f` with
upwind cell `i` and downwind cell `j` has

```
sigma_f in K_j                                           (import)
sigma_i - (sigma_f - sigma_i) / c in K_i                 (export)
```

then `sigma_i' in K_i` whenever `(1 + c) sum_out Phi_f <= m_i`. Proof:

```
m_i' sigma_i' = (m_i - (1 + c) sum_out Phi) sigma_i
              + c sum_out Phi (sigma_i - (sigma_f - sigma_i) / c)
              + sum_in Phi sigma_f ,
```

three kinds of terms with non-negative weights that sum to the new carrier
mass `m_i'`, each a point of `K_i`. With `K_i` an interval this is the
scalar lemma. The time step condition is the scalar one.

For 0-forms in the advective form (the limiting plan's C.7): write the
update as `f_v' = f_v - sum_b c_b d_b` with `c_b = dt |u^b| / h_b` and
`d_b` the reconstructed difference toward the upwind neighbour `w_b`
(`d_b = f_v - f_{w_b}` for upwind). If `f_v - d_b / kappa in K_v` for
every axis, with `K_v` convex and containing `f_v` and its upwind
neighbours, then `f_v' in K_v` whenever `kappa sum_b c_b <= 1`, because
`f_v' = (1 - kappa sum_b c_b) f_v + sum_b kappa c_b (f_v - d_b / kappa)`.
With an interval this is `FaceBound::Monotone`.

In both cases the limiter is the one the library has: blend toward the
upwind value, `sigma_f <- sigma_u + theta (sigma_f - sigma_u)`, with the
largest `theta` in `[0, 1]` that meets the conditions. `theta = 0` always
does. The sets that matter:

- the positive cone with a floor, `lam_min(sigma) >= eps`;
- a global eigenvalue interval;
- the **local eigenvalue range** (Lohmann, 2017 and 2019): eigenvalues
  between the smallest and the largest eigenvalue found in the
  neighbourhood. It is the frame-indifferent replacement of the local
  range of a scalar, with the neighbourhoods of the limiting plan (`Axis`,
  `Star`, `Block`);
- a ball `|dev sigma| <= R` with a radius field (a yield surface), an
  interval of the trace, a determinant floor on the cone.

Measured (the table of C.1, and case B below): the cone limiter keeps
every eigenvalue positive at an L1 cost of 2%; the local eigenvalue range
is kept to `1e-12` in every forward Euler stage at a cost of 26%, the
tensor counterpart of the 37% a strict local bound costs a scalar in the
limiting plan. The relaxations of that plan (smooth extrema) are the
natural next thing to measure on the eigenvalue bounds.

### C.3 Finding theta

`theta` is the first point where the segment from `sigma_u` to `sigma_f`
(and its mirror image for the export condition) leaves the set. For an
eigenvalue bound that is the first root of
`det(A + theta D)`, `A = sigma_u - lo I`: a quadratic in 2D, a cubic in
3D, in closed form. A cheaper sufficient bound is Weyl's inequality,
`theta <= (lam_min(sigma_u) - lo) / max(-lam_min(D), 0)`. For a ball it
is a quadratic, for a trace a linear function.

Two findings of the study:

- the root has to be computed in the form that does not cancel
  (`2 c_0 / (s - b)` on one sign of `b`, `(b + s) / (-2 a)` on the other);
  the textbook formula let a face value through that left the range by
  0.15;
- one factor for all components is discontinuous where `sigma_u` sits on
  the apex of the set (an isotropic tensor at the bound, the zero tensor
  for the cone): a difference inside the cone passes whole, one just
  outside is cut to zero. Lohmann's second family (limit each eigenvalue
  in the spectral decomposition) avoids it at the cost of an
  eigen-decomposition per face. Step 4 measures both.

### C.4 The fiber term and the time step

The exact flow of the fiber term maps the positive cone to itself
(a congruence), keeps symmetry, rank and signature, and multiplies the
determinant by `exp(2 tau tr G)`. An explicit step does not:
`T + tau (G T + T G^T) = (I + tau G) T (I + tau G)^T - tau^2 G T G^T`.

Measured (`fiber0d.py`: the largest ratio of smallest to largest
eigenvalue of `T` for which one step with `tau = dt |G|` leaves the cone,
over random `G` and frames, in 2D and 3D alike):

| `tau` | Forward Euler | SSPRK3 | `(I + tau G) T (I + tau G)^T` | Cayley | Exponential |
|---|---|---|---|---|---|
| 0.5 | `3e-1` | `1e-2` | never | never | never |
| 0.2 | `3e-2` | `3e-4` | never | never | never |
| 0.1 | `1e-2` | `1e-5` | never | never | never |
| 0.05 | `1e-3` | `1e-6` | never | never | never |

So a forward Euler stage loses the cone for condition numbers above about
`1 / tau^2` and SSPRK3 above about `1 / tau^4`. At transport Courant
numbers `tau` is `C h / l` with `l` the length scale of the velocity:
0.01 to 0.1. Conformation tensors at high Weissenberg number and thin
filaments of `b` have condition numbers of `1e4` to `1e8`, so the
explicit fiber term is safe for mild anisotropy and fails for strong
anisotropy (the cause of the high Weissenberg number problem), and no
limiter of the transport term can repair it. In case B at 64 x 64 the
condition number reaches `5e4` and the explicit term happened to survive;
the limit above says by how little.

The remedy is to apply the fiber term as the group action it is,
`T -> rho(E) T` with `E` the exponential, the Cayley map or `I + tau G`
of the velocity gradient. Then each stage of a split step is a convex
combination (C.2) followed by a map of the cone to itself. The
exponential also gives `det E = exp(tau tr G)` exactly, so an
incompressible flow keeps the determinant; the Cayley map turns a spin
into an exact rotation.

### C.5 Determinants: what is convex and what is not

- On positive definite tensors a determinant floor is a convex
  constraint. Measured, case B: upwind keeps `det b >= 1` to every digit
  printed.
- An upper bound is not, and convex averaging inflates the determinant
  (the swelling effect known from diffusion tensor imaging). Measured,
  case B at 64 x 64: upwind reaches `det b = 290` at `T = 4` and `2e4` at
  `T = 6`, where the exact value is 1. Reconstructing the logarithm of the
  tensor (Arsigny et al., 2006) keeps the determinant of unimodular data
  and gives positive definite face values for any weights, convex or
  not; it does not conserve the tensor and still needs the export
  condition. A candidate for step 4.
- `det F > 0` is not a convex set. The mean of the two unit-determinant
  shears `I + g e_x e_y^T` and `I + g e_y e_x^T` has determinant
  `1 - g^2 / 4`. So no scheme built from convex combinations of the
  values of `F` keeps it, first-order upwind included.
- The determinant is affine along rank-one lines,
  `det(A + s a n^T) = det A (1 + s n . A^{-1} a)`, and the jump of a
  compatible `F` across a surface is rank one. Convex combinations along
  one direction are therefore safe for compatible data; combinations
  across several directions are not.
- In 1D the determinant of `g = dX` is `g` itself, a density, and its
  positivity under `L_u g = d (i_u g)` is `FaceBound::Positive`, which the
  library has.

### C.6 The deformation gradient, three ways, measured

Case B and C at 64 x 64, where the flow stretches material lines by 10
(`T = 4`) and 15 (`T = 6`) at half time, to filaments thinner than a
cell. Every exact determinant is 1.

`b = F F^T` (two tangent legs, upper convected), smallest eigenvalue and
range of the determinant over the run:

| Scheme | `T = 4`: eigenvalue, determinant, error at `T` | `T = 6` |
|---|---|---|
| Upwind | `1.6e-2`, `[1.00, 290]`, 32 | `7.8e-3`, `[1.00, 2e4]`, 285 |
| WENO5-Z per component | `-4.7`, `[-15, 20]`, 1.09 | `-28`, `[-141, 254]`, 11.0 |
| Shared weights | `-2.0e-2`, `[-0.27, 3.1]`, 0.17 | `-4.2`, `[-9.3, 16.8]`, 0.87 |
| Shared weights, positive cone | `1.1e-2`, `[0.51, 4.3]`, 0.23 | `7.1e-3`, `[0.44, 23.8]`, 2.9 |

(the exact smallest eigenvalue is `1.0e-2` and `4.3e-3`). The cone
limiter is the only high-order row that stays positive definite, and it
does so at the exact value's size.

`F` as a value against the labels (range of `det F`, or of the label
Jacobian, the signed area of the image of each cell; cells with a
non-positive value in brackets):

| Scheme | `T = 4` | `T = 6` |
|---|---|---|
| `F`, upwind | `[0.35, 1.82]` | `[0.014, 2.58]` |
| `F`, WENO5-Z per component | `[0.973, 1.119]` | `[0.759, 1.680]` |
| `F`, shared weights | `[0.975, 1.116]` | `[0.756, 1.635]` |
| Labels, upwind | `[-0.21, 2.54]` (264) | `[-0.47, 3.57]` (716) |
| Labels, WENO5-Z | `[0.822, 1.156]` | `[0.321, 1.746]` |
| Labels, WENO5-Z, `FaceBound::Monotone` on `dX` | `[0.40, 1.85]` | `[-0.78, 3.49]` (144) |

At 100 x 100 and `T = 2`, where the flow is resolved, every row is
positive (labels with WENO5-Z: `[0.993, 1.008]`).

What the tables say:

1. **No direct representation of `F` carries a guarantee in 2D or 3D.**
   `F` as a value came through, down to 0.014 for upwind, with nothing
   behind it (C.5). The labels are exactly curl free, but a diffusive or
   limited scheme folds the under-resolved map: differencing the labels
   amplifies their error by `1 / h`. A scalar bound on `dX` does not help;
   it is the wrong structure outside 1D.
2. **The representation with a proof is `b`**: the positive cone is
   convex, so the limiter of C.2 and the congruence of C.4 keep `b`
   positive definite, hence `det b > 0`. For an isotropic material the
   stress depends on `F` only through `b`, so `b` is all that is needed.
3. **The density carries the determinant.** `rho = rho_0 / det F` is a
   twisted `n`-form whose positivity the library proves already. The
   determinant of `b` should be tied to it rather than trusted
   (measured drift: a factor 4 to 24 with the cone limiter in these
   under-resolved runs).
4. For an anisotropic material that needs `F` itself, a positive
   determinant can be built from two transported quantities: the stretch
   `V = b^{1/2}` from item 2 and the rotation nearest to a transported `F`
   (or to the inverse of `dX`), which exists unless that `F` is singular.
   `F = V R` then has `F F^T = b` and `det F > 0` by construction. A
   proposal for step 6, to be measured.

### C.7 Involutions and minors

`g = dX` and the cofactor forms are closed to round-off under every
scheme, because `d L = L d`. A fiber leg has no such identity, and the
ordinary Lie derivative of a tangent-valued form does not commute with
`d^nabla` in the continuum either (the commutator is the second
derivative of `X`), so nothing is lost there.

The minors do not transport consistently: with the cup product `u`,
`L(dX^1 u dX^2)` is not `L dX^1 u dX^2 + dX^1 u L dX^2` for a limited
scheme. So the label Jacobian computed by cup products and a transported
mass density are two different discrete objects. The first is positive
exactly when no cell is folded; the second always.

## D. What is missing

1. **Tensor bundles.** A fiber with several legs, with tangent, cotangent
   and label legs mixed, and with a declared symmetry.
2. **The covariant Lie derivative** as a named operator on every bundle,
   and **the ordinary Lie derivative** on fibers with more than one leg,
   with the generator of B.3.
3. **Shared weights**, so that reconstructions keep linear constraints
   and frame indifference (C.1).
4. **Bounds of tensors**: the convex sets of C.2 for tensor densities
   with a carrier, for plain tensor densities and for 0-forms.
5. **The fiber term as a group action** with a time step (C.4).
6. **Fiber algebra**: contractions, determinant, inverse, eigenvalues,
   square root, logarithm, exponential and polar factor of small
   matrices, as differentiable statements. The limiters, the group action
   and every model closure (a stress from `b`) need them.
7. **The deformation gradient**: a documented route with a guarantee
   (C.6), the conversions between its representations, and the tie of
   the determinant to the density.
8. **Accuracy of the fiber term**: second order today (`TODO.md`, "full
   WENO order for every degree").
9. **Documentation**: nothing in the user guide says which Lie
   derivative each quantity of continuum mechanics takes, on which legs,
   or which structure each scheme keeps.

## E. Design: tensor bundles and fiber algebra

### E.1 `Bundle::tensor`

`Bundle::tensor(n, legs, symmetry)` with `legs` a list of
`Leg::Tangent`, `Leg::Cotangent` and `Leg::label(r)`, and
`FiberSymmetry` one of `None`, `Symmetric`, `Skew`,
`SymmetricTraceless` over a pair of like legs. Components are stored row
major in the global Cartesian frame (the order `VelocityGradient` uses).
`Bundle::tangent(n)` and `cotangent(n)` are the one-leg cases and stay as
they are; `dual()` dualizes each leg; the fiber orientation stays one
flag for the whole fiber.

- **Storage.** Full storage (`n^2` numbers for two legs), with the
  symmetry as a declared invariant: `from_function` checks it, operators
  that keep it say so in their range type, and the sets of C.2 require
  it. With shared weights and equivariant fiber terms the symmetric
  subspace is kept bit for bit, because symmetric partners see identical
  data. Reduced storage (6 numbers for a symmetric tensor in 3D) would
  put multiplicities into every pairing, adjoint and invariant sum; it is
  a later optimization (`TODO.md`).
- **Size.** Two legs in 3D are 9 components, the present
  `max_components`. More legs need a larger limit (question 4).
- **Metric on the fiber.** The frame is Cartesian, so raising or lowering
  an index does not change the components. A `retype` map between spaces
  that differ only in the variance of a leg is the identity on values; it
  exists so that the two Lie derivatives of the result differ as they
  should.
- The de Rham map, `ProxyReconstruction`, checkpoints and XDMF write
  tensor fibers as components; `declib.post` gains eigenvalue and
  invariant fields of symmetric tensors.

### E.2 Fiber algebra

Written once as `Num`-templated small-matrix helpers and exposed three
ways (statements of the stencil language, nodes of expression graphs,
Python):

- `FiberProduct::contract(spec)`: any contraction of the legs of two
  fibers (`"ab,bc->ac"`, `"ab,ab->"`), which replaces the four fixed
  products; used by `Wedge` and by a new pointwise product;
- linear maps: transpose, symmetric and skew part, trace, deviator;
- `det`, `inverse` and `cofactor` for `n <= 3` (closed form, rational);
- eigenvalues of symmetric 2 x 2 and 3 x 3 matrices (closed form;
  piecewise smooth at crossings), `lam_min`, `lam_max`;
- functions of symmetric positive definite matrices: square root,
  logarithm, exponential, powers, through the eigen-decomposition with
  divided differences for the derivatives, so that equal eigenvalues are
  not a singularity;
- the exponential of a general matrix by scaling and squaring with a
  fixed Taylor degree (branch free, smooth), and the Cayley map;
- the polar decomposition (closed form in 2D; in 3D a `PointFunction` on
  the host unless a statement form is found).

## F. Design: the two Lie derivatives

- **Covariant.** `LieFiber::Covariant` (no fiber term) on every bundle,
  and the free function `covariant_lie_derivative(X, space, scheme)`. It
  is `d^nabla i_X + i_X d^nabla` built with the manifold's connection, so
  a later non-trivial connection changes its interior without changing
  its interface. Identities: equal to the scalar operator on each
  component; `d^nabla L^nabla = L^nabla d^nabla`; each Cartesian component
  of an `n`-form conserved.
- **Ordinary.** `LieFiber::Gradient` (today's default) on any tensor
  bundle: one term per tangent or cotangent leg, none for a label leg.
  The statements contract the rows of `VelocityGradient` with the leg, as
  `FiberTerm::lower()` does for one leg.
- **Generator.** `LieOptions::convection`, the number `a` of B.3: 1 by
  default (the Lie derivative), 0 for the corotational rate, anything
  between. It replaces `G` by `W + a D` in the fiber term.
- **The derivative in the vector field** (`vector_field_jacobian()`) and
  its pairing adjoint extend to every fiber term, so the diamond terms of
  B.5(8) exist for advected tensors. `LieFiber::Adjoint` stays what it
  is, the momentum density's own construction.
- **Accuracy.** The fiber term at orders 4 and 6: `VelocityGradient` with
  the stencils of the velocity interpolation of that order, and for cell
  averages the product correction
  `<G T> = <G><T> + sum_c (h_c^2 / 12) d_c G d_c T` that the velocity
  product already uses. Closes the `TODO.md` item.
- **Hosting.** Nothing new: a tensor-valued form of any degree and
  orientation lives where a scalar form of that type lives.

## G. Design: shared weights and invariant limiters

`ExtrusionOptions::fiber_coupling`:

- `Independent` (today): weights per component;
- `Shared`: one set of weights per face, from the sum over the fiber
  components of the smoothness indicators and of the epsilon scales.

`Shared` covers every family whose nonlinearity is a set of weights:
WENO with all its weight rules, TENO (the cutoff acts on the shared
measure), the adaptive-order schemes, on pencils, blocks and directional
stencils. For the slope-limited family the ratio of consecutive slopes
becomes the invariant `r = <D_u, D_c> / <D_c, D_c>` (Frobenius inner
products) and the limiter function acts on it. MP5, PPM and THINC-BVD
bound each face value against scalar neighbours and have no invariant
form; they stay componentwise and the docs say that they are not frame
indifferent (question 15).

The default stays `Independent` until the conclusions, as the earlier
plans did with their defaults; step 8 proposes `Shared` for tangent,
cotangent and tensor bundles and `Independent` for trivial bundles,
whose components may be unrelated scalars (question 7).

## H. Design: convex-set limiting

One descriptor, `FiberSet`, names the set:

| `FiberSet` | Set | Needs |
|---|---|---|
| `positive(floor)` | `lam_min >= floor` | symmetric, two like legs |
| `eigenvalues(lo, hi)` | a global interval | same |
| `local_eigenvalues()` | the neighbourhood's eigenvalue range, with `RatioNeighbourhood` | same |
| `deviator(radius)` | `|dev sigma| <= R`, `R` a number or a scalar form | two legs |
| `trace(lo, hi)` | an interval of the trace | two like legs |
| `determinant_floor(d)` | `det >= d` on the cone, `d` a number or a scalar form | symmetric |
| `norm(radius)` | `|sigma| <= R`: any fiber, vectors included | |

Sets combine by intersection. It enters in the three places the scalar
bounds do:

- `MixingRatio` with a tensor-valued ratio: a tensor density over a
  stored scalar carrier, or over the volume form
  (`MixingRatio::volume()`), on twisted tensor-valued `n`-forms. The
  carrier, its face bound, the band and the time step condition are the
  scalar ones;
- 0-forms: `ExtrusionOptions::fiber_set` with `FaceBound::Monotone`,
  which applies the second lemma of C.2 to the vertex values;
- `FluxLimiter`: the flux-sum limiter with a time step, with the line
  search of convex limiting (Guermond, Popov and Tomas) in place of the
  scalar ratios, to reach the full CFL number. It needs step 4 of the
  limiting plan.

`theta` comes from the closed-form roots of C.3; the sufficient bound and
the spectral limiter are measured against it in step 4, as are the
relaxations for smooth extrema and the logarithmic reconstruction of
C.5. All of them are frozen with the weights, like the scalar factors.

No bound is offered for forms of degree `1 <= k < n`: the lemmas need a
cell mass or a point value.

## I. Design: the fiber action

`FiberAction`: `(X, T, tau) -> rho(E(tau A(G))) T`, with `G` from
`VelocityGradient` at the cells of `T`, `A` the generator of B.3, `tau` a
scalar form in a `GlobalSpace` (as for `FluxLimiter`), and `E` one of

- `Exponential` (default): the exact flow for a frozen gradient; keeps the
  cone, and the determinant of an incompressible flow;
- `Cayley`: rational; an exact rotation for the corotational rate;
- `Euler`: `I + tau A`; first order, still a congruence.

It acts on each tangent leg with `E` and on each cotangent leg with the
inverse transpose, and is a node of expression graphs, differentiable in
`X`, `T` and `tau`. The user guide gives the split steps it is meant for
(half action, limited covariant transport, half action) and states what
each proves: with a `FiberSet` that the action maps to itself (the cone,
a determinant floor in an incompressible flow, any isotropic set for the
corotational rate) every stage stays in the set under the transport's
time step condition. The rate form of the fiber term stays for implicit
steppers and brackets.

## J. Design: the deformation gradient

No new transport operator; a documented choice of representation with
the helpers each needs:

1. **Isotropic materials: `b`** as a symmetric two-leg 0-form or the
   density `rho b`, with `FiberSet::positive`, the fiber action, and
   `DeterminantTie`: the pointwise map `b -> b (J^2 / det b)^{1/n}` with
   `J = rho_0 / rho` from the transported density, a relaxation rate
   between 0 (off) and 1 (exact tie).
2. **Involutions first: the labels.** `X^A` as a label-valued 0-form,
   `g = dX`, minors by cup products, `rho_0 det g` as a diagnostic,
   `F = g^{-1}` at cell centres through the proxy. Curl free to
   round-off; no determinant guarantee beyond 1D (C.6).
3. **Anisotropic materials: `F = V R`**, the proposal of C.6(4), as a
   helper `DeformationGradient` that takes `b` and a transported `F` or
   the labels. Its accuracy and its behaviour where the transported `F`
   degenerates are measured in step 6 before it is offered.
4. `F` as a plain two-leg value stays possible (the ordinary Lie
   derivative with a label leg), documented as carrying no guarantee.

## K. Walls, cut cells, block stencils, mapped grids

- **Mapped grids.** The fiber frame is the global Cartesian one, so the
  reconstruction in index space, the geometric carrier and the limiters
  act on Cartesian components as they do on a scalar. Nothing new.
- **Walls and inflow.** Exterior values are per component already. The
  sets read them as neighbours on the inflow side, as the scalar bounds
  do.
- **Cut cells and block stencils.** Each new option starts where its
  scalar counterpart works and inherits its restrictions; step 8 lists
  what is left in `TODO.md`.

## L. Linearization, derivatives, adjoints and the stencil language

- **Frozen linearization.** Shared weights and every `theta` are frozen
  with the reconstruction, so the linearizations stay linear, their
  adjoints exact and matrix free, and `linearization(T)` applied to `T`
  gives the operator.
- **Derivatives.** Shared indicators are sums of the smooth indicators
  the families have: the exact Jacobian exists wherever the scalar one
  does and couples the fiber components at each stencil point. The roots
  of C.3 are built from square roots, divisions, `min`, `max` and
  `select`: piecewise smooth, `DerivativeQuality::Piecewise`, like the
  scalar bounds. Eigenvalues are piecewise smooth; functions of positive
  definite matrices are smooth through the divided-difference form.
- **One definition.** The small-matrix helpers serve the kernels, the
  dual-number derivatives and the lowering alike. `FiberAction` and
  `DeterminantTie` are written as statements. A helper that needs an
  iteration (the 3D polar factor) is a `PointFunction` and says so.
- **Checks.** Each new public operator gets its line in
  `cmake/operator-tests.txt` and its entries in `tests/test_contract.cpp`
  where step 8 of the stencil plan has introduced them.

## M. Interface

C++ (names are proposals):

```cpp
// E: tensor bundles.
auto B2 = Bundle::tensor(n, {Leg::Tangent, Leg::Tangent}, FiberSymmetry::Symmetric); // b, a conformation tensor
auto Fb = Bundle::tensor(n, {Leg::Tangent, Leg::label(n)});                          // F^a_A
auto V  = M->space(FormType{0, Orientation::Straight, B2});
auto Vn = M->space(FormType{n, Orientation::Twisted, B2});                           // the density rho b

// G: shared weights.
ExtrusionOptions o;
o.reconstruction = Reconstruction::WENO;
o.fiber_coupling = FiberCoupling::Shared;

// F: the two Lie derivatives.
LieOptions lo;
lo.fiber = LieFiber::Covariant;                      // d_nabla i_X + i_X d_nabla
auto Lc = LieDerivative::create(u, V, ExtrusionScheme::create(o), lo);
lo.fiber = LieFiber::Gradient;                       // ordinary: one term per tangent or cotangent leg
lo.convection = 1.0;                                 // 1 Lie (upper convected here), 0 corotational
auto Lo = LieDerivative::create(u, V, ExtrusionScheme::create(o), lo);

// H: a tensor per unit mass kept positive definite and in its local eigenvalue range.
MixingRatio r(rho);                                  // or MixingRatio::volume()
r.fiber_set = FiberSet::positive(1e-12) & FiberSet::local_eigenvalues();
lo.fiber = LieFiber::Covariant;
lo.mixing_ratio = r;
auto Lb = LieDerivative::create(mass_flux, Vn, ExtrusionScheme::create(o), lo);

// I: the fiber term as a group action over tau (a GlobalSpace scalar, held by reference).
auto A  = FiberAction::create(u.space_ptr(), V, &tau, FiberMap::Exponential);
Form b1 = (*A)(u, b0);

// J: tie the determinant of b to the density.
auto tie = DeterminantTie::create(V, rho0, 1.0);
```

Python mirrors it: `dl.Bundle.tensor(n, [dl.Leg.TANGENT, dl.Leg.TANGENT],
symmetry=dl.FiberSymmetry.SYMMETRIC)`, `fiber="covariant"`,
`convection=`, `fiber_coupling=dl.FiberCoupling.SHARED`,
`dl.FiberSet.positive(...)`, `dl.FiberAction(...)`.

Errors (`TypeError`, at construction): a set that needs a symmetric
two-leg fiber on another bundle; a tensor mixing ratio on forms that are
not twisted `n`-forms; `convection` other than 1 with
`LieFiber::Adjoint`; a fiber with more components than the layout holds;
what step 8 has not lifted yet.

## N. Tests, study and documentation

**Tests**, looped over dimensions 1 to 3, both mappings, periodic and
bounded grids, 1, 2 and 4 ranks:

- bundles: round trips of the de Rham map and the proxy, `dual()`,
  pairings as full contractions, checkpoints;
- covariant Lie derivative: equal to the scalar operator component by
  component; commutes with `d^nabla` to round-off; conserves every
  Cartesian component of an `n`-form;
- ordinary Lie derivative: `tr(L_X T) = L_X(tr T)` to round-off for a
  mixed two-leg tensor with shared weights (the two fiber terms cancel);
  symmetric stays symmetric, skew stays skew, traceless stays traceless;
  `L_X` of the identity metric is `G + G^T` and vanishes for a rotation;
  exact for affine `X` on polynomial data of the scheme's degree; the
  one-leg results unchanged;
- shared weights: equivariance under fixed rotations of the fiber
  (to the measured tolerance), under the grid's own symmetries
  (to round-off), and invariance of the weights when the fiber is
  retyped;
- sets: every forward Euler stage of SSPRK3 at the stated time step keeps
  the set (cone, eigenvalue ranges, ball, trace, determinant floor), for
  a stored carrier, the volume carrier and 0-forms; unclipped faces
  unchanged; conservation to round-off; a uniform tensor kept exactly;
  the scalar bounds recovered for a one-component fiber;
- fiber action: the group law, `E(-tau) E(tau) = I`; cone, symmetry and
  the determinant factor `exp(2 tau tr G)` kept; `(action - identity) /
  tau` converges to the fiber term; the split step's order in time;
- fiber algebra: each function against its definition, Taylor tests of
  first and second derivatives, equal eigenvalues included;
- deformation: `dg = 0` to round-off; `F = V R` has `F F^T = b` and
  `det F > 0`; `DeterminantTie` gives `det b = J^2`;
- frozen linearization consistency, `check_adjoint`, Taylor tests away
  from kinks, the contract tests for every new operator and option, the
  same numbers compiled and through the host evaluator, Python tests on 1
  and 4 ranks.

**Study** (`tools/studies/tensor-transport/`, `FINDINGS.md`): the modes of
`tests/extrusion_study.cpp` with tensor data (the rotation and the
time-reversing deformation in 2D, the 3D swirl, a curvilinear case); the
tables of section C repeated with the library; the candidates of C.3 and
C.5 and the relaxations; cost per application of shared against
independent weights and of each set.

**Documentation**, per `AGENTS.md`, in the pull request of each step:

- `products.rst`: "Tensor-valued forms" (legs, the two Lie derivatives,
  the generator, shared weights), "Bounds of tensors" beside the scalar
  bounds, with the table of what each set proves and under which time
  step, "The fiber action", and "Choosing a representation" for the
  deformation gradient;
- `linear-operators.rst` and `structured-grids.rst`: tensor bundles,
  their layout and the fiber algebra;
- a theory page `docs/theory/tensor-valued-transport.md`: sections B and
  C with their proofs and measured tables;
- Doxygen and NumPy docstrings for every new name, the test files in
  `docs/developer/testing.rst`, `README.md` and `TODO.md`;
- two examples run as tests: a conformation tensor in a deformational
  flow with a relaxation term, every bound checked, and the kinematics of
  a solid (`b`, the labels and the density in the time-reversing flow).

## O. Order of work

One pull request per step, each on its own new branch from `main`, on
Chris's go. Steps 3 and 5 are independent of each other once step 2 is
in; step 7 waits for step 4 of the limiting plan.

1. **Tensor bundles and fiber algebra** (E): `Bundle::tensor`, layouts,
   de Rham map, proxy, checkpoints, `d^nabla`, stars, pairings and
   `FiberProduct::contract` on them; the small-matrix helpers as
   statements and graph nodes.
2. **The two Lie derivatives** (F): `LieFiber::Covariant`, the ordinary
   Lie derivative on every leg, `convection`, the derivative in the
   vector field and its adjoint, the fiber term at orders 4 and 6.
3. **Shared weights** (G) for every family, and the study driver with
   tensor data; `FINDINGS.md` sections 1 and 2.
4. **Convex sets** (H): `FiberSet` on tensor mixing ratios (stored and
   volume carrier) and on 0-forms; the candidates of C.3 and C.5 measured
   and one of each kept.
5. **The fiber action** (I), with the split steps documented and tested.
6. **The deformation gradient** (J): `DeterminantTie`, the label helpers,
   the measurement of `F = V R`, the two examples.
7. **The flux-sum limiter for tensors** (H, third item).
8. **Conclusions**: defaults (`fiber_coupling`), restrictions lifted or
   listed, the cost table, "Choosing a representation" and "Choosing a
   set", the theory page completed, `TODO.md` narrowed, this file marked
   finished and kept.

## P. Questions

Each has a suggested default after *Default*.

1. **Scope.** All of: tensor bundles, both Lie derivatives, shared
   weights, convex sets, the fiber action, the deformation gradient
   helpers, the flux-sum limiter? *Default: all, in the order of section
   O.*
2. **When to start.** After step 8 of the stencil plan has merged (it
   deletes the kernels this work would otherwise touch), with step 7 here
   after step 4 of the limiting plan? *Default: yes.*
3. **Storage of symmetric tensors.** Full storage with a declared
   symmetry, reduced storage later? *Default: yes.*
4. **Number of legs.** Two at most for now (9 components in 3D), or raise
   `max_components` to 27 for three? *Default: two.*
5. **Label legs.** `Leg::label(r)` inside a tensor bundle, so that
   two-point tensors such as `F^a_A` are one fiber? *Default: yes.*
6. **Naming the covariant Lie derivative.** `LieFiber::Covariant` plus
   the free function `covariant_lie_derivative()`, or a class of its
   own? *Default: the enum value and the function.*
7. **Other objective rates.** `LieOptions::convection` (corotational and
   the family between)? *Default: yes.*
8. **Default coupling.** `Shared` for tangent, cotangent and tensor
   bundles from step 8 on (this changes the numbers of GEMINA-DEC's
   momentum transport with WENO), `Independent` for trivial bundles?
   *Default: yes.*
9. **Which sets.** The seven of section H; the convex hull of the
   neighbours (Luttwak and Falcovitz) left out as too costly? *Default:
   yes.*
10. **Vectors.** `FiberSet::norm` gives vector-valued densities a bound
    too (a momentum per unit mass in a ball). In scope, or tensors only?
    *Default: in scope, since it is the same code.*
11. **A time step in `FiberAction`.** As for `FluxLimiter`: a
    `GlobalSpace` scalar in a library operator, time stepping itself
    still in user libraries? *Default: yes.*
12. **The deformation gradient.** The recommendation of section J (`b`
    for isotropic materials, labels where the involution matters,
    `F = V R` for anisotropic ones, plain `F` without a guarantee)?
    *Default: yes, with `F = V R` offered only if step 6 measures it
    well.*
13. **Evolved minors.** The cofactors and the determinant as forms of
    their own, as in polyconvex first-order elasticity: helpers, or left
    to the user (each is a scalar transport the library has)? *Default:
    left to the user, documented.*
14. **Logarithmic and square-root formulations.** The matrix functions
    are in step 1; the reformulated evolution equations
    (log-conformation) stay in user libraries? *Default: yes.*
15. **MP5, PPM and THINC-BVD on tensors.** Allowed componentwise and
    documented as not frame indifferent, or refused with shared
    coupling? *Default: allowed.*
16. **Smooth extrema.** Measure the relaxations of the limiting plan on
    the eigenvalue bounds in step 4 and add one if it works? *Default:
    yes.*
17. **Group-valued fields.** Rotations and unit vectors (geodesic or
    projected limiting): out? *Default: out, noted in `TODO.md`.*
18. **Connections.** Only the trivial connection of `R^n`; the covariant
    operator is built against `Connection` so that others can follow?
    *Default: yes.*
19. **Examples.** The two kinematic examples of section N, with models
    (Oldroyd-B, hyperelastic solids, GPR) left to GEMINA-DEC? *Default:
    yes.*
20. **GEMINA-DEC.** A separate plan there after step 5? *Default: yes.*

## Q. Not in this plan

- Connections other than the trivial one; curved surfaces; unstructured
  grids.
- Sets that are not convex, beyond the constructions of section J.
- Forms of degree `1 <= k < n` with a bound.
- The compatibility of a symmetric strain as a field of its own
  (Saint-Venant, the elasticity complex): strains here come from `g` or
  `F`.
- Constitutive models, return mapping onto a yield surface, relaxation
  sources: user libraries. `FiberSet::deviator` keeps a transported
  stress inside a given surface; it is not a plasticity model.
- Time integrators; a posteriori detection and recomputation of steps.

## R. References

- Mullen, McKenzie, Pavlov, Durant, Tong, Kanso, Marsden and Desbrun,
  Found. Comput. Math. (2011): discrete Lie advection of differential
  forms.
- Kanso, Arroyo, Tong, Yavari, Marsden and Desbrun, Z. Angew. Math. Phys.
  (2007): stress as a covector-valued form.
- Gilbert and Vanneste, J. Nonlinear Sci. (2023): momentum flux and
  stress as form-valued forms.
- Berwick-Evans, Hirani and Schubel, arXiv:2104.10277; Braune, Tong,
  Gay-Balmaz and Desbrun, arXiv:2406.05383: discrete bundle-valued forms
  and the discrete covariant exterior derivative.
- Angoshtari, Faghih Shojaei and Yavari, Comput. Methods Appl. Mech.
  Engrg. (2017): the deformation gradient as a vector-valued 1-form.
- Lohmann, J. Comput. Phys. (2017) and ESAIM Math. Model. Numer. Anal.
  (2019): limiters that keep the eigenvalue range of symmetric tensors.
- Luttwak and Falcovitz, Int. J. Numer. Methods Fluids (2011); Zeng and
  Scovazzi, J. Comput. Phys. (2014); Hajduk, Kuzmin and Aizinger, J.
  Comput. Phys. (2019): frame-invariant limiters of vectors.
- Klima, Kucharik, Velechovsky and Shashkov, Comput. Math. Appl. (2019):
  remap of a deviatoric stress that keeps its second invariant.
- Zhang and Shu, J. Comput. Phys. (2010); Guermond, Popov and Tomas,
  Comput. Methods Appl. Mech. Engrg. (2019); Kuzmin, Comput. Methods Appl.
  Mech. Engrg. (2020): convex-combination arguments and convex limiting.
- Meena, Kumar and Chandrashekar, J. Comput. Phys. (2017): a positive
  definite pressure tensor in the ten-moment equations.
- Wu and Shu, SIAM Rev. (2023): geometric quasilinearization.
- Fattal and Kupferman, J. Non-Newtonian Fluid Mech. (2004); Vaithianathan
  and Collins, J. Comput. Phys. (2003); Lee and Xu, Comput. Methods Appl.
  Mech. Engrg. (2006); Balci, Thomases, Renardy and Doering, J.
  Non-Newtonian Fluid Mech. (2011): positive definite conformation
  tensors (logarithm, Cholesky factor, Lie-derivative form, square root).
- Arsigny, Fillard, Pennec and Ayache, Magn. Reson. Med. (2006):
  log-Euclidean means and the swelling of Euclidean ones.
- Miller and Colella, J. Comput. Phys. (2001): Eulerian solid mechanics
  with the determinant tied to the density.
- Kamrin, Rycroft and Nave, J. Mech. Phys. Solids (2012); Jain, Kamrin
  and Mani, J. Comput. Phys. (2019): the reference map.
- Godunov and Romenski (2003); Peshkov and Romenski, Contin. Mech.
  Thermodyn. (2016); Boscheri, Dumbser, Ioriatti, Peshkov and Romenski,
  J. Comput. Phys. (2021); Boscheri, Dumbser, Loubere and Maire,
  arXiv:2506.03081: the distortion field, curl-free schemes and the
  determinant constraint.
- Bonet, Gil, Lee, Aguirre and Ortigosa, Comput. Methods Appl. Mech.
  Engrg. (2015): the deformation gradient, its cofactor and its
  determinant as conserved variables.
