Testing
=======

C++ tests run with CTest (``ctest --test-dir build -j 4``) and Python tests with
``pytest python/tests`` (also registered with CTest when the bindings are
built). ``-j 4`` runs independent CTest entries side by side on four cores;
each entry's ``PROCESSORS`` property is the number of cores it takes (its MPI
ranks, or the pytest-xdist workers), so a 4-rank entry runs alone.

C++ tests
---------

The suite in ``tests/`` uses GoogleTest with a driver that initializes PETSc
and fails the run if any rank fails. Each GoogleTest suite is its own CTest
entry on 1, 2 and 4 MPI ranks, ``declib_tests_np<N>/<Suite>`` (labels
``unit`` and ``np<N>``), which runs the executable with
``--gtest_filter=<Suite>.*`` in its own working directory under
``build/tests/suites/``. ``tests/cmake/MpiGTestSuites.cmake`` lists the
suites after every link of ``declib_tests`` (``--gtest_list_tests``) and
writes the entries, so a new suite needs no CMake change. The longest
suites are split into GoogleTest shards (``SHARDS Contract=92 ...`` in
``tests/CMakeLists.txt``): ``Contract`` becomes
``declib_tests_np<N>/Contract/1of92`` to ``92of92``, each running every 92nd
test of the suite, so one test each (``GTEST_TOTAL_SHARDS``, ``GTEST_SHARD_INDEX``). Shard a
suite there when one of its entries runs for many minutes. ``ctest -L np4``
runs one rank count, ``ctest -R '/HodgeStar$'`` one suite on every rank
count, ``ctest -R '/Contract/'`` all shards of a suite. Pass ``-DDECLIB_MPIEXEC_PREFLAGS=--oversubscribe`` on machines with
fewer cores, and with OpenMPI add ``--bind-to none`` when running
``ctest -j``: by default every ``mpiexec`` binds its ranks to the first
cores, so entries running side by side would share them.

``no-host-loops`` (label ``lint``)
   ``cmake/check_host_loops.cmake`` counts the lines of the library that
   loop over the entries of a field by hand (``Kokkos::parallel_*``,
   ``VecGetArray`` and its variants, ``VecGetKokkosView``) outside
   ``src/ir/`` and compares them with ``cmake/host-loop-allowlist.txt``,
   which gives each file's number, category and reason. Write an operator as
   statements (:doc:`stencil-representation`) rather than add to the
   ``kernel`` entries; a loop that goes away leaves the list too, since the
   numbers must match exactly.
``operators-have-contract-tests`` (label ``lint``)
   ``cmake/check_operator_tests.cmake``: every public operator class has a
   line in ``cmake/operator-tests.txt`` with its contract test.
``kernel-headers/<namespace>`` (label ``lint``)
   ``declib_embed_kernel_headers(... CHECK)`` compiles each header whose text
   goes into generated kernels without exceptions, run-time types and the
   standard library, so that nothing in it is missing on a device.
``-DDECLIB_KERNEL_TARGET=device``
   A CMake option that writes the kernels as for a device, on the CPU:
   ``MDRangePolicy`` loops and ``KOKKOS_LAMBDA`` bodies, with the code of point
   functions in them. The suites ``Kernels`` and ``StencilOperator`` run in such a build and
   find what the generator gets wrong for devices without having one; what only a
   device compiler rejects, they do not find.
``test_contract.cpp`` and ``operator_contract.hpp``
   The capability contract: ``check_linear_contract`` compares the action
   with the ``MATSHELL`` and the assembled matrix, the matrix-free transpose
   with :math:`\langle A x, w \rangle = \langle x, A^T w \rangle`, the
   shell and the assembled transposes, ``assemble_transpose`` with the
   transpose of ``assemble``, ``transpose(A)``, ``assemble_into``, and the
   pairing adjoint and its own transpose, and the data contract (an
   operator whose result changes with the natural data or exterior values
   of its argument, or that writes data, says so, and where it has a
   transpose with the data parts the dot test includes them), and that the
   operator and its transpose run generated kernels: either ``apply()``
   starts one (``ir::kernel_launches()``), or the operator has statements as
   a node of a graph, whose values (host evaluator) agree with ``apply()``
   with the data parts. ``reason_without_kernel()`` lists the exceptions
   with a reason each: solves, forms on the boundary, lists of boundary
   sites and the opt-in matrix-free mass matrix;
   ``check_nonlinear_contract`` adds
   the Jacobian and approximate Jacobian, ``apply_jacobian``,
   ``apply_jacobian_transpose``, ``check_adjoint``, the declared
   differentiability against the Jacobians on offer (and the contract of the
   active-branch Jacobian), a Taylor test of exact Jacobians, and the second
   derivatives: ``check_second_derivative`` (symmetry against
   ``apply_second_derivative``, and Taylor remainders where they are exact)
   for an operator that declares them,
   a refusal for one that does not;
   ``check_bilinear_contract`` checks a bilinear or partly nonlinear operator
   at a point: both partial operators where it is linear, their agreement
   with the action and with ``transpose_left`` and ``transpose_right``, and in
   an argument it is nonlinear in the exact (with a Taylor test),
   active-branch and approximate Jacobians and the declared
   differentiability, and where it declares second derivatives their
   symmetry, their second-order adjoints and (with exact first derivatives)
   a Taylor test of the first derivative;
   ``check_second_derivatives`` does the same for every pair of inputs of a
   graph node (the TRiSK flux in potential vorticity, mass flux and velocity,
   the mass-flux ratio). A test that asks for the node-by-node evaluation
   says so (``ContractOptions::kernels``). The contract runs
   over every operator: d, stars, mass, Laplacians, codifferentials, the
   algebra, covariant d, Krylov inverses, the matrix-free Galerkin star,
   the sparse stars from dual forms (``sparse_from`` Dual: Galerkin and MGD,
   assembled and matrix-free, discrete geometric, metric-averaged and the
   cross-paired MGD star, whose wall columns read natural data),
   trace, projections, boundary stars and d, proxies, both cup products (of
   straight forms on either complex), the straight × twisted products
   (either order) and the Whitney product of twisted forms frozen on either
   side, the TRiSK R and W (both weights), Phi and the mass flux frozen on
   either side and the kinetic energy (diagonal and Galerkin stars), the
   TRiSK Q frozen on the flux, linearized in the potential vorticity, its
   exact Jacobian in the potential vorticity (the WENO weights
   differentiated), its APVM velocity derivative and its approximate
   Jacobian for every edge reconstruction and wall rule, the derivatives of the graph nodes
   ``TriskQ::node()`` and ``MassFluxRatio::node()`` (both parts) in every
   input, the mass derivative and the exact mass derivative (twisted and
   straight forms), the derivatives of the TRiSK closure nodes in every
   input (``Contract.TriskClosureNodes``: closed boxes and an open face,
   every bounded layout), every interior
   product scheme frozen on either side and linearized, the exact velocity
   Jacobian under a tanh switch (upwind and WENO5-Z at velocity order 4), the limited
   (positive and mixing-ratio) linearizations, the active-branch derivatives
   of the face bound in both arguments, the frozen extrusion node with a face
   bound at velocity order 4 (its clip reads the side) and with a mixing ratio
   (the carrier as its fifth input; 1D and 2D), the volume form as the
   carrier with the bounds over the block of a cell (its linearizations,
   active-branch derivatives, node and Lie derivative), the block-stencil schemes
   (periodic, with walls and on a curved map), the interior products and
   Lie derivatives with a reference state, and the Lie
   derivative for every scheme and limiter, in 1D–3D, both mappings, both orientations,
   periodic and bounded grids. It also checks that the frozen interior
   product transposes without its cached matrix, that ``assemble_into``
   follows a changed upwind pattern, ``is_identity``, and
   ``Form::copy_boundary_values_from``. It also covers material Hodge stars,
   both directions of the Galerkin (Whitney, and MGD of order 4 in 1D and
   2D), discrete geometric and metric-averaged
   stars (with and without a material, on
   rectilinear grids of every kind and a non-orthogonal analytic map, and
   bundle-valued) with their codifferentials and Hodge Laplacians, the
   ``Sbp`` high-order stars (orders 4 and 6, periodic and both uniform
   layouts, 1D–3D) with their codifferentials and Hodge Laplacians and,
   on the bounded grids, their boundary stars (every degree and host), and
   the weighted mass, codifferential and Hodge Laplacian, the boundary stars
   of the Galerkin, discrete geometric and metric-averaged schemes on a
   sheared box (sparse direction assembled, inverse matrix free), the velocity
   gradient, Lie derivatives of tangent- and cotangent-valued forms, and
   interior products and Lie derivatives with exterior values (inflow
   data) on open grids, interior products, Lie derivatives (also of vector
   0-forms) and the velocity gradient on a curved periodic map and the
   polar annulus (both velocity representations),
   pointwise maps, the partial derivatives of
   pointwise binary operations and diagonal operators, and composed
   operators (as linear, bilinear and nonlinear operators, partial
   derivatives of two arguments, approximate WENO Jacobians, pointwise and
   wedge nodes with shared subexpressions), the derivatives of the frozen
   extrusion node and of its two transposes in each input (upwind and
   WENO), and block operators:
   ``check_multi_contract`` checks a ``MultiOperator``'s transpose by
   :math:`\langle A x, w \rangle = \langle x, A^T w \rangle`, its shell,
   ``MATNEST`` and monolithic assembly, ``assemble_transpose`` and
   ``assemble_into`` of both, and its pairing adjoint, for the Jacobians of
   composed operators with two outputs, linear composed operators with two
   outputs, and the Jacobians of the wedge and the centered interior
   product and the approximate Jacobian of the WENO one. Add every new
   operator here.
``test_topology.cpp``
   Cell counts with and without periodicity, strata order and ``DMStag``
   locations, incidence matrices against :math:`d` on both complexes: its
   matrix, its values and its transpose, which run its statements.
``test_forms.cpp``
   Vector operations, ghost refresh and ``commit_local``, ``FormView``
   indexing, the de Rham map of constants, boundary indices and the
   validation of essential conditions.
``test_de_rham.cpp``
   The de Rham map of vector fields: tangential and normal values of
   constant fields on 2D edges and 3D faces (an x-edge's normal is
   :math:`-y`, an xz-face's :math:`-y`), the flux of :math:`u` against the
   circulation of :math:`u` turned counterclockwise, inferred readings of
   ``from_vector_field``, and the errors for degree-1 forms in 2D without a
   ``FieldKind`` (``from_function``, essential conditions, natural boundary
   data), on both mappings and both orientations.
``test_exterior_derivative.cpp``
   :math:`d \circ d = 0`, agreement of ``apply``, ``assemble`` and
   ``shell``, :math:`d R = R d` (Stokes), and the structured pairing adjoint
   against the generic one, for :math:`n = 1, 2, 3`, all degrees, both
   mappings, both orientations, periodic and bounded grids.
``test_boundary_operators.cpp``
   Boundary form spaces, the trace, and the pairings, stars and inner
   products of the domain and the boundary: sizes, types, caching and
   partners of boundary spaces; the trace's ``apply``, ``assemble``,
   ``shell``, zero-extension transpose and pairing adjoint, and
   :math:`\operatorname{tr} R = R_\partial \operatorname{tr}`; the round trip
   of natural boundary data through a boundary form and the de Rham map of
   dual-hosted boundary spaces; exact summation by parts with the boundary
   pairing (1D–3D, all degrees, both mappings, random forms and boundary
   data); the boundary pairing as the outward flux; the boundary star as a
   diagonal operator (``apply``, ``assemble`` and ``shell`` agree, exact
   inverse, :math:`\star_\partial\star_\partial = \pm 1`, positivity, pairing
   adjoint); codimension-1 measures (the boundary area and tangential
   traces); symmetry and positivity of both inner products; and validation
   (periodic grids, :math:`n`-forms, domain
   operators rejecting boundary spaces). The boundary exterior derivative:
   :math:`d_\partial d_\partial = 0`, :math:`\operatorname{tr} d = d_\partial
   \operatorname{tr}`, ``apply``/``assemble``/transpose agreement, Stokes on
   the boundary cells (:math:`d_\partial R = R\, d` for primal- and
   dual-hosted boundary spaces, 2D and 3D, both mappings) and summation by
   parts on the closed boundary. The boundary mean: 1 for constants and the
   product rule with the boundary derivative. Essential conditions given as a boundary
   form produce the same constrained system as the function they come from,
   on the whole boundary and on one face.
``test_covariant.cpp``
   Connections and the covariant exterior derivative: the trivial
   connection for every bundle with a global frame, attached connections,
   :math:`d^\nabla \circ d^\nabla = 0`, :math:`d^\nabla` equal to the
   componentwise :math:`d` (through ``apply``, ``assemble`` and ``shell``),
   :math:`d^\nabla R = R\, d^\nabla` for vector-valued forms, the exact
   pairing adjoint on the dual bundle, independence from the geometry, and
   the Hodge Laplacian of vector-valued forms, for tangent, cotangent and
   trivial bundles on both mappings and both orientations.
``test_hodge_star.cpp``
   :math:`\star\star = (-1)^{k(n-k)}`, positivity of
   :math:`\langle a, \star a \rangle`, half cells at the boundary. For the
   high-order stars on anisotropic periodic, bounded (every layout) and
   mixed grids: :math:`\star\star = \pm 1`
   through the inverse for both choices of the sparse direction, symmetry
   and positivity in the pairing, the codifferential as the exact adjoint
   of :math:`d`, assembled and transposed actions, PAM's :math:`H_1` and
   :math:`H_2` entries, convergence of the star of the de Rham map at
   orders 4 and 6 and of the Hodge Laplacian on periodic grids, the
   measured wall rates of the truncated star and the second-order Poisson
   problem on bounded grids of the uniform layouts, the closure tables
   against the geometry of their layout (exact for linears, symmetric, wall
   vertex decoupled), the closure rates on the shifted layouts (interior
   order 4 or 6, wall rows second order, wall vertex rows first order) and
   their third-order Poisson problem, and the ``TypeError`` cases (stencil
   width, too few cells on a shifted axis).
   For the ``Sbp`` variant (``SbpHodgeStar.*``): the generated tables
   (symmetric positive definite edge factor, positive vertex weights, the
   summation-by-parts identity :math:`d^T A\, d\, u = -H_n u'' + B u'` with
   :math:`B = \operatorname{diag}(-1, 0, \dots, 0, 1)` for :math:`u = x^m`, exactly, for degrees up to half the order
   on every row and up to the order on interior rows), the one-dimensional factors (vertex weights summing to
   the length, wall weight :math:`H_{n,0}h`), :math:`\star\star = \pm 1`,
   which directions are sparse (every primal-sourced star and the inverse
   of the diagonal vertex star), symmetry and positivity, the adjoint
   codifferential on periodic, bounded and mixed grids of both uniform
   layouts, and the ``TypeError`` cases (shifted layouts, a dual sparse
   direction, too few cells, a narrow stencil).
``test_galerkin_star.cpp``
   The Galerkin Hodge star on rectilinear grids (periodic, bounded with
   uniform dual cells) and mapped geometries (a periodic analytic sine
   perturbation, its bounded CG2 interpolant with barycentric duals, a polar
   annulus): it builds where the diagonal star refuses;
   :math:`\star\star = \pm 1` through the inverse, symmetry and positivity
   in the pairing, and the codifferential as the exact adjoint of
   :math:`d`, for both choices of the sparse direction, both mappings and
   orientations and every degree; assembled (two matrix types) and
   transposed actions; the inverse direction with another Krylov method
   than its default CG; the :math:`[1, 4, 1]/6` rows on uniform grids;
   convergence of the star of the de Rham map on curved maps (second order
   periodic, first order next to walls in the max norm) and second-order
   Poisson problems (primal-hosted Dirichlet, dual-hosted natural) with
   :math:`\star_0 L = -\tilde d \star_1 d` checked on the way; a constant
   diagonal tensor reproducing a linear change of variables in both
   readings (also with the order-4 MGD basis), constant scalars and
   reciprocals; and piecewise-constant
   materials (the exact 1D nodal mass matrix, identities in 2D and 3D,
   tensor errors). ``mapped_common.hpp`` holds the maps and manifold
   builders it shares with ``test_mapped_geometry.cpp`` and
   ``test_discrete_geometric_star.cpp``.
``test_mgd_star.cpp``
   The Galerkin stars of the mimetic Galerkin difference basis (orders 4
   and 6): the per-axis basis tables on every layout and both complexes
   (partition of unity, interpolation, polynomial reproduction, histopolation,
   the Whitney functions at :math:`p = 1`, storage of the wall nodes); the
   global indices against the DMStag local-to-global mapping; the options
   and their ``TypeError`` cases; :math:`\star\star = \pm 1`, symmetry and
   positivity, assembly and transpose and the codifferential's adjointness
   for both sparse directions on rectilinear (every layout) and mapped
   grids; the natural data a dual-sourced star reads (affine, linear part
   assembled, the inverse with the result's data); the 1D star against
   basis-weighted integrals computed from the tables; and Poisson rates of
   order 4 and 6 at walls (primal-hosted Dirichlet, dual-hosted natural
   data) on every bounded layout and on maps (an analytic map, its CG3
   interpolant at order 4 and its CG5 interpolant at order 6, the annulus).
   ``mgd_common.hpp`` holds the geometries and the manufactured solution it
   shares with ``test_mgd_cross.cpp``.
``test_mgd_cross.cpp``
   The cross-paired MGD star (``GalerkinVariant::CrossPaired``) of orders
   2, 4 and 6 with the metric on either side: the 1D star of the de Rham
   map against the de Rham map of the star on every layout (cell integrals
   on both complexes, with natural data of argument or result);
   :math:`\star\star = \pm 1`, the cross pairing turning the star into
   the Galerkin mass matrix (symmetric, positive), ``mass()`` against the
   ``Mass`` star, transpose, ``assemble()`` refused, ``cross_pairing()``
   assembled against applied, the codifferential's adjointness and the
   inner product refused on the side without the metric, in 1D to 3D on
   rectilinear and mapped grids; ``CrossPairing`` commuting with
   :math:`d`; dual-hosted Poisson rates on the bounded layouts and maps;
   and the block form of the metric-side Poisson operator equal to the
   finite element system of the mass matrices.
``test_mgd_fast_paths.cpp``
   The fast paths of the Galerkin stars: the Kronecker-product rows on
   rectilinear grids against the cell loop (orders 2, 4, 6, 1D to 3D,
   periodic and bounded); the exact tensor-product solves against the
   Krylov solves (1D to 3D) and the 1D band factor solves; the solves on
   grids split between ranks against the Kronecker matrix assembled with
   global indices (random banded factors, periodic and bounded, unequal
   cell counts); the scaled tensor-product preconditioner of mapped grids and
   materials against CG with Jacobi, its symmetry, and its iteration counts
   with and without essential walls (box and annulus); whether the solves need messages; and the matrix-free star (``HodgeOptions::matrix_free``) against
   the assembled one (forward, transpose, ``assemble()`` and the inverse,
   orders 2, 4 and 6, both hosts, every degree, rectilinear boxes, a
   periodic map and the annulus with a material), with its ``TypeError``
   cases (ghost layers too narrow, other schemes).
``test_mgd_boundary.cpp``
   The boundary star of the Galerkin scheme in the MGD basis: the degree-1
   basis against the Whitney boundary star entry by entry (2D and 3D, every
   degree); symmetric, positive, ``apply`` equal to ``assemble``, the
   transpose and :math:`\star_\partial\star_\partial = \pm 1` at orders 4
   and 6 on a bent map with walls and a box periodic along one axis; the
   perimeter (exact) and the boundary energy of a smooth function on
   curved sides and the face energies of the unit cube in every degree
   converging at order 4 and 6; and the ``TypeError`` cases.
``test_collocation_boundary.cpp``
   The boundary star of the collocation scheme: equal to the ``Sbp``
   boundary star entry by entry without cross terms (rectilinear grids and
   orthogonal maps with walls, both uniform layouts, orders 4 and 6, 2D and
   3D, every degree); on a bent map with walls, for every metric stencil,
   symmetric, ``apply`` equal to ``assemble``, positive,
   the transpose, and :math:`\star_\partial\star_\partial = \pm 1`; the
   perimeter and the boundary energy of a smooth function converging to
   their Gauss quadratures at the order (both layouts, orders 4 and 6).
``test_collocation_metric.cpp``
   The metric stencils and tensor materials of the collocation star:
   ``MetricStencil::Collocated`` and ``MetricStencil::Split`` with
   :math:`\star\star = \pm 1`, the transpose, the cross pairing turning the
   star into the mass matrix (symmetric, positive), ``mass()`` against the
   ``Mass`` star and a matrix different from ``Averaged`` with two or more
   components, on the perturbed map with periodic axes and with walls (1D–3D,
   both mappings and orientations); positive mass matrices (Lanczos estimate)
   and :math:`\star\star = \pm 1` on the strong shear where ``Averaged`` is
   refused; the rates of all three stencils for 2D 1-forms in both directions
   (periodic at the order, walls at 2 and 3) and of :math:`(\Delta + 1)u = f`;
   every stencil and both variants with the pulled-back tensor of an affine
   map equal to the star of its image (periodic and walls, both orientations
   and readings); smooth full and diagonal tensors at the order; the factored
   mass matrix (``mass_apply``, its transpose, with and without the row signs,
   and its diagonal) equal to the assembled one for every stencil and degree,
   periodic and with walls. Every check runs with the metric on either side
   of the pairs (``sparse_from`` ``Primal`` and ``Dual``). A disabled
   test (``CollocationMetric.DISABLED_Rates3D``, run with
   ``--gtest_also_run_disabled_tests``) prints the 3D rates of the docs, and
   another (``CollocationMetric.DISABLED_CompareWithMgd``) the comparison
   with the MGD cross-paired star on the theory page (error, rate, entries
   per row, build and apply times).
``test_collocation_dual.cpp``
   The collocation star with the metric on the dual side
   (``HodgeOptions::sparse_from`` ``Complex::Dual``): both variants, periodic and with walls (both uniform
   layouts), rectilinear and on the perturbed map, 1D–3D, both mappings
   and orientations: the stars of the two directions inverse to each other
   in both orders, the transposes, the cross pairing turning the
   dual-sourced star into ``mass()`` (symmetric, positive), ``mass()``
   against the ``Mass`` star, the inner product of dual-hosted forms,
   ``cross_pairing()`` assembled against applied and the codifferential's
   adjointness; convergence of the star to cell integrals in both
   directions (orders 4 and 6 periodic, 2 and 3 with walls, from primal
   forms with the natural data of the result); equality with the
   primal-side star without cross terms and agreement at the order with
   them (1D–3D); the Hodge Laplacian on both complexes; scalar materials
   (constant scaling, the reciprocal pair inverse, symmetry and positivity);
   which stars read natural data (only with cross terms); Neumann
   problems with walls on primal-hosted forms (rates 3/4 and 2/3); and
   Maxwell with :math:`H = \star B` from the primal side and
   :math:`E = \tilde\star D` from the dual side on periodic perturbed maps
   (2D at orders 4 and 6, 3D at order 4): leapfrog's discrete energy in the
   cross pairing conserved to round-off, no ``KSPSolve`` during the steps
   (counted with PETSc's log, which also sees the CG solve of the
   primal-side star), and the standing wave at the order.
``test_collocation_star.cpp``
   The collocation star (``HodgeScheme::Collocation``) of orders 4 and 6 on
   periodic grids and with walls: the option defaults and names; the type
   errors (orders, a tensor material on 0-forms,
   the shifted layouts, too few cells on periodic and
   bounded axes (10, 14, 19), barycentric dual vertices, ``assemble()`` of the cross-paired star, ``CrossPairing`` with
   other options, the boundary star on a short axis); the ``Mass`` variant equal to
   ``HighOrderVariant::Sbp`` entry by entry on rectilinear grids and on an
   orthogonal periodic map (1D–3D, both mappings and orientations, every
   degree); for both variants :math:`\star\star = \pm 1` and the
   transpose, and for the cross-paired one the cross pairing turning the
   star into the mass matrix (symmetric, positive, with independently
   seeded random forms), ``mass()`` against the ``Mass`` star, the inner
   product (refused on dual-hosted spaces), ``cross_pairing()`` assembled
   against applied, the codifferential as the adjoint of :math:`d` and
   equal to the nested :math:`\star^{-1} \tilde d \star`, on rectilinear,
   orthogonal, skewed analytic and CG 3 grids; ``CrossPairing`` commuting
   with :math:`d` and different from the cell-by-cell pairing; symmetry in
   the cell-by-cell pairing on a uniform affine grid and not on a curved
   one; the positivity check of ``MetricStencil::Averaged`` (a mild shear
   builds, a strong one throws for the middle degrees, the Galerkin star
   builds there); scalar materials (constant, smooth, piecewise constant,
   the reciprocal as inverse, a smooth one at the order); convergence on
   the skewed periodic map of the star against the de Rham map in both
   directions (1D–3D), on CG 3 and CG 1 interpolants (the order, and 2), of
   the Hodge Laplacian of every degree and of :math:`(\Delta + 1)u = f`
   solved matrix free, with the cross-paired stars at the order on both
   complexes and the ``Mass`` variant at the order on primal-hosted forms
   and 2 on dual-hosted ones. With walls: the shipped wall tables (positive
   norms; interpolations adjoint in the norms with a norm-weighted block of
   norm 1; polynomial degrees of :math:`S`, :math:`\tilde S` and both
   interpolations, ``order - 1`` inside and ``order / 2 - 1`` at the walls;
   the summation-by-parts identity of the pairing; the Chebyshev
   polynomial of :math:`\tilde S` and its transpose reaching round-off);
   ``Mass`` equal to ``Sbp`` on rectilinear boxes and an orthogonal map
   that keeps the walls, both layouts; the identities above on rectilinear
   boxes and the perturbed unit cube (1D–3D), with the natural data the
   star writes on faces, edges and corners, :math:`\star\star = \pm 1`
   from the primal side and the same pairing from the dual side; the
   pairing commuting with :math:`d` for dual forms without natural data;
   the rates of the star in both directions and of its natural data (2 and
   3); the corner data of ``set_boundary_values(..., options)`` against
   zero corners; Neumann Helmholtz problems of 0-forms (3 and 4) and
   1-forms (2 and 3) in 1D and 2D. The Python tests add the Maxwell
   eigenvalues of :math:`d^T M_2 d\,u = \lambda M_1 u` in 2D at the
   order, a bounded box and a 1D rate with walls.
``test_discrete_geometric_star.cpp``
   The discrete geometric Hodge star: it builds on non-orthogonal maps; the
   patch test (a uniform field's de Rham map is mapped exactly to the de
   Rham map of its dual) on random-vertex, CG2, sheared and plane-family
   grids, periodic and bounded, every degree, both mappings and both
   sparse directions, with the expected exceptions (3D face type on
   non-planar faces); the uniform-grid rows (:math:`[1, 6, 1]/8` in 2D,
   the 3D edge and face rows, identity at degrees 0 and :math:`n`);
   :math:`\star\star = \pm 1` through the inverse, symmetry and
   positivity in the pairing, the codifferential as the exact adjoint of
   :math:`d`; assembled and transposed actions; convergence of the star of
   the de Rham map on curved maps and second-order Poisson problems; a
   constant diagonal tensor reproducing a linear change of variables and
   piecewise-constant materials.
``test_metric_averaged_star.cpp``
   The metric-averaged Hodge star: it builds on non-orthogonal maps; the
   positivity check (accepted on the curved test maps, where the 3D
   diagonal dominance bound fails and the eigenvalue estimate decides, and
   on a shear; a nearly degenerate shear throws ``TypeError``); exactness
   for uniform fields on sheared grids, periodic and bounded, every degree
   and both mappings (errors on CG2 cells printed); equality with the
   diagonal star on orthogonal geometries (every rectilinear layout and the
   polar annulus, both directions); :math:`\star\star = \pm 1` through
   the inverse, symmetry and positivity in the pairing, the codifferential
   as the exact adjoint of :math:`d`; assembled and transposed actions;
   convergence of the star of the de Rham map on curved maps and
   second-order Poisson problems; a constant diagonal tensor reproducing a
   linear change of variables and piecewise-constant materials. With the
   metric on the dual side (``sparse_from = Dual``): the positivity check
   on a periodic shear, where the two sides are refused at different
   skew (2D, and both pairs in 3D); the Hodge Laplacian of every degree on
   both complexes; Maxwell with one pair on each side and perfectly
   conducting walls conserving energy to round-off (2D and 3D).
``test_tensor_material.cpp``
   Full symmetric tensor materials: component counts (``n(n+1)/2``, others
   throw ``TypeError``), ``Material::matrix`` for scalars, diagonal and full
   tensors and their reciprocals (the matrix inverse), indefinite and
   non-finite tensors refused; the diagonal star and ``pair_weights``
   refuse full tensors that are not diagonal along the grid lines, 0-form stars refuse them for every scheme; on the
   reference box the pulled-back tensor reproduces the star of a sheared
   box to round-off for the Galerkin, discrete geometric and
   metric-averaged stars (periodic and bounded, 2D and 3D, both
   orientations and readings, both directions); a piecewise-constant full
   tensor saved with ``cell_values`` and read back from a checkpoint gives
   the same star, which differs from the star of its diagonal part.
``test_curved_boundary_star.cpp``
   Boundary Hodge stars of the Galerkin, discrete geometric and
   metric-averaged schemes on a sheared box and on a curved non-orthogonal
   map: symmetric positive inner products equal to the pairing with the
   star, :math:`\star_\partial\star_\partial = (-1)^{k(n-1-k)}` through the
   CG inverse, the star as an isometry, symmetric assembled sparse stars
   that agree with their action and a refused assembly of the inverse;
   which cases are sparse, and the Diagonal and high-order schemes refused
   on non-orthogonal grids; exact inner products of constants and uniform
   1-forms on affine faces; the metric-averaged boundary star equal to the
   diagonal one and the Galerkin 0-form rows summing to it on rectilinear
   grids; second-order convergence of boundary inner products on curved
   faces (rates printed), and of the diagonal boundary star on the polar
   annulus with the extended dual cells measured in the boundary.
``test_reconstructions.cpp``
   The reconstruction framework of the extrusion interior product
   (:cpp:struct:`declib::ReconstructionOptions`): the WENO family with
   Jiang–Shu weights gives the WENO3 and WENO5 numbers to round-off (apply,
   frozen linearization and its transpose, Lie derivative) in 1D–3D, on
   both mappings and orientations, every degree and every grid kind
   (periodic and the four bounded layouts, with inflow data), with a smooth
   switch and velocity order 4, a face bound, and mixing ratios; every
   weight rule (Jiang–Shu, Z, Z+, with the domain-mean or a fixed
   epsilon) reproduces quadratics (order 5) and linear forms (order 3) with
   inflow data on every bounded layout in 1D–3D, is scale invariant with
   the domain-mean epsilon, and converges at order on periodic data; the
   linear and nonlinear operator contracts of the linearizations and Lie
   derivatives of every rule; names, stencil widths, and the errors for
   unsupported orders, parameters, block stencils and narrow halos; the
   defaults (Z weights, ``EpsilonScale::Auto``):
   :cpp:func:`declib::resolved_epsilon_scale` for every family, order and
   stencil, names that show the epsilon only where it differs from the
   automatic one, the automatic scale giving bit-identical results to the
   scale it stands for, the presets keeping Jiang and Shu's weights, and
   THINC-BVD refused after an order-5 or order-6 rule on the domain-mean
   epsilon without the MP clip.
``test_teno.cpp``
   TENO5, TENO6, TENO8 (sharp, smooth and adaptive cutoffs) and WENO-CU6:
   they reproduce quadratics with inflow data on every bounded layout in
   1D–3D, are scale invariant with the domain-mean epsilon, and converge at
   order 5, 6 and 6 on periodic data with velocity order 6; the sixth-order
   product correction takes a 3D top-degree form to sixth order with WENO-CU6
   at velocity order 6 and beats the fourth-order product; the linear and
   nonlinear operator contracts of their linearizations and Lie
   derivatives, and of the centered scheme at velocity order 6; names,
   stencil widths, and the errors for unsupported orders and options.
``test_well_balanced.cpp``
   Reference states of the extrusion reconstructions
   (:cpp:struct:`declib::ReferenceState`): a null reference changes nothing;
   at :math:`\alpha_{\mathrm{ref}} + c\mu` every rule (upwind, WENO3, WENO5,
   WENO5-Z, TENO6, block WENO5) gives the centered interior product, with
   inflow data of the same family, in 1D–3D on both mappings and
   orientations and every grid kind; the response to a perturbation
   :math:`\delta p` is :math:`\delta` times that to :math:`p`; a smooth
   deviation over a random reference converges at orders 3 and 5;
   linearization plus lift equals the action, the derivative in the vector
   field applied to it gives the action, and both keep the linear contract;
   the Lie derivative at the reference is the centered one, with
   :math:`d L = L d`, :math:`L f = i\, df` and conservation; its Jacobian is
   the linear part (exact for centered and upwind), follows a changed
   reference and keeps the nonlinear contract; and the construction errors.
   Ratio references and supplied faces: :math:`(\sigma_{\mathrm{ref}} + c)\rho`
   is transported as :math:`\sigma_{\mathrm{ref},f} + c` times the scheme's
   flux of the carrier (every rule, 1D–3D, with inflow data; blocks at
   :math:`c = 0`); supplied face values equal to the centered ones give the
   centered-face operator, and arbitrary ones scale the transport of the
   unit density or of the carrier; linearization plus lift, the derivative
   in the vector field, a changed reference and carrier, the contracts, the
   Lie derivative as :math:`d\, i_X` with conservation; the construction
   errors; and GEMINA-DEC's three thermal lakes at rest in the collocated
   Lie–Poisson form, balanced to round-off with the documented reference
   (and not without it). Centered reference faces of order 2, 4 and 6
   (``ReferenceState::face_order``): a WENO5 deviation moving over a smooth
   offset or ratio reference converges at 2, 4.5 and 5 (rates printed), and
   the construction errors (unsupported orders, narrow halos, an order with
   supplied faces).
``test_reference_limiters.cpp``
   Limiters with a reference state: where the limiter does not act (a deep
   lake, wide global ratio bounds) the limited operator equals the
   composition of the unlimited reference to round-off, at velocity orders
   2 and 4 (product correction included); a wave running toward a dry
   island keeps a nonnegative depth over SSP-RK3 runs in 1D and 2D with
   ``FaceBound::Positive`` and the reference :math:`-b` (upwind, WENO3,
   WENO5), and goes negative without the bound; the face depths of a lake at
   rest are :math:`\eta - b_f` where the stencil is wet and zero behind dry
   cells (hydrostatic reconstruction); a bounded ratio reference keeps the
   carrier nonnegative and the ratio in its bounds on a near-vacuum carrier
   under every ``RatioBounds`` (the unbounded one does not); a ratio
   reference at rest stays exact under every ``RatioBounds`` for a monotone
   reference ratio away from walls, under global bounds only at extrema
   (local and relaxed differences printed); the frozen linearizations
   (derivative in the vector field reproducing the action, its exact
   transpose, linearization plus lift, assembly and transposes); and the
   construction errors (degrees other than :math:`n`, cut cells).
   ``test_contract.cpp`` (``Contract.ReferenceStates``) holds the operator
   contracts of these limiters, with centered and supplied faces.
``test_block_reference_limiters.cpp``
   The same limiters on block stencils (MR-WENO3/5, the limited linear
   block and upwind on ``Block``, WENO5 on ``Directional`` and ``Sector``,
   2D): the composition where they do not act (velocity orders 2 and 4),
   nonnegative depths around a dry island with the bound (negative without),
   ratio bounds kept on a near-vacuum carrier under every ``RatioBounds``
   (left without), a ratio reference at rest kept under global bounds, and
   the frozen linearizations on a bounded grid.
``test_mapped_references.cpp``
   The geometric carrier (``ExtrusionOptions::geometric_carrier``) and
   reference states on mapped grids: on rectilinear grids the carrier
   changes no bit; on a perturbed periodic map, its degree-1 interpolant and
   a terrain-following box with walls (1D to 3D, both grid mappings) a
   uniform density under a divergence-free flux :math:`d\psi` is steady to
   round-off for nine rules with and without the positive bound (the
   reference path loses it); a vector velocity carries the physical flux;
   supplied, centered and limited offset references at
   :math:`\alpha_{\mathrm{ref}} + c` give :math:`(r_f + c)` times the
   physical flux; a stable atmosphere at rest over a mountain on the
   terrain-following grid is balanced to round-off by secant faces with and
   without the carrier (not without them); and the construction errors.
   ``test_contract.cpp`` (``Contract.GeometricCarrier``) holds the operator
   contracts with the carrier.
``test_reference_jacobians.cpp``
   Offset references in one kernel pass (``ReferenceState::single_pass``)
   against the two-pass composition: ``apply``, the linearization and its
   lift and transpose, the derivative in :math:`X` (matrix-free, transposed
   and assembled), ``fix_right`` and the exact Jacobian agree to
   :math:`10^{-12}` for nine rules, velocity orders 2 and 4, centered faces
   of order 2 and 4 and supplied faces, forms of every degree in 1D to 3D on
   periodic and bounded grids (both grid mappings and orientations; the
   combinations outside the single pass use the composition on both sides),
   and on a perturbed and a terrain-following map with the geometric
   carrier, flux and vector velocities. Exact Jacobians with a reference
   against Richardson-extrapolated central differences (offset references
   in one and two passes, supplied faces, ratio references with an
   unbounded mixing ratio, mapped grids), the Lie derivative's Taylor test
   with offset references of degree 1 and 2 and a ratio reference, and the
   limiters that read a reference: no exact Jacobian, and the derivative of
   the active branch against central differences.
``test_centered_orders.cpp``
   Centered reconstructions of order 4 and 6
   (``ExtrusionOptions::centered_order``): the face weights
   :math:`(-1, 7, 7, -1)/12` and :math:`(1, -8, 37, 37, -8, 1)/60` on a
   periodic grid, rates of 4 and 6 on smooth periodic data in 1D and 2D for
   every degree (printed), at least second order with walls on every
   bounded layout (printed), names, stencil widths and the construction
   errors (other orders, other reconstructions, block stencils, narrow
   halos). Their frozen operators are in ``Contract.InteriorProducts*``.
``test_adaptive_order.cpp``
   The adaptive-order family (WENO-AO(5,3), CWENO-Z) and WENO7 with every
   weight rule: they reproduce the polynomials of their candidates
   (quadratics, cubics) with inflow data on every bounded layout in 1D–3D,
   are scale invariant with the domain-mean epsilon, the order-5 schemes
   converge at 5 and the order-7 ones at 6 on periodic data with velocity
   order 6 (WENO7 at 7 with a constant velocity); the multi-resolution
   indicators of block stencils keep order 5 on 1D 0-forms; the linear and nonlinear operator
   contracts of their linearizations and Lie derivatives; names, stencil
   widths, and the errors for unsupported orders and options (TENO7 and
   foreign weights included).
``test_slope_limiters.cpp``
   The limited reconstructions on pencils (the TVD limited linear
   reconstruction with the monotonized central, Koren and superbee
   limiters, MP5, PPM, and the MP clip after the WENO, TENO and
   adaptive-order families): they reproduce lines with inflow data on every
   bounded layout in 1D–3D (one-sided slopes at walls, the WENO5 fallback
   of MP5 and PPM), converge at 2 (TVD, 2-norm), 5 (MP5, MP clip), 6 (TENO6
   with the clip) and 4 (PPM) on periodic data, keep the cell averages of an
   advected step in range to round-off (TVD) or within a bound per scheme
   (MP5, PPM, MP clip), keep positivity and mixing-ratio bounds under
   SSP-RK3 with ``FaceBound::Positive`` and ``MixingRatio``; the frozen
   linearization applied to the form gives the operator; the linear and
   nonlinear operator contracts on every grid kind; names, stencil widths
   and the errors for unsupported options and stencils.
``test_bvd.cpp``
   THINC-BVD after the WENO, TENO, adaptive-order and limited
   reconstructions: lines stay exact with inflow data on every bounded
   layout in 1D–3D (THINC is never picked where the rule is exact, the
   rule stands next to walls and on irregular cells), the base orders hold
   on smooth periodic data (3, 5, 6, 2 in the 2-norm, 4), an advected step
   is sharper than with the base alone with the overshoot bound of each
   base, positivity and mixing-ratio bounds hold under SSP-RK3, the frozen
   linearization reproduces the operator (also on steps, where THINC is
   picked), the linear and nonlinear contracts on every grid kind, names,
   stencil widths and the errors for unsupported rules, stencils and
   halos.
``test_block_stencils.cpp``
   Block stencils of the extrusion interior product
   (:cpp:enumerator:`declib::ExtrusionStencil::Block`): the least-squares
   tables give the classical one-dimensional weights
   :math:`(-1, 5, 2)/6` and :math:`(2, -13, 47, 27, -3)/60`, reproduce every
   polynomial of their degree on shifted blocks for every averaged mask in
   1D–3D, and have positive semidefinite smoothness matrices; orders on
   periodic grids in 1D–3D for every reconstruction (centered and WENO3
   above 2.6, WENO5 above 4.5, 4.2 in 3D); the Lie derivative on an open
   box with inflow data (WENO5 above 2.5); WENO5 above fourth order on the
   perturbed map and its cubic interpolant; the frozen linearization
   reproducing the action; the directional candidates
   (:cpp:enumerator:`declib::ExtrusionStencil::Directional`) at the orders
   of the blocks, and every stencil keeping face values near the range of
   the upwind values for a square advected diagonally; and the
   ``TypeError`` cases (the face bounds and smooth switches build).
``test_volume_carrier.cpp``
   Local bounds of densities: the volume form as the carrier of a mixing
   ratio (``MixingRatio::volume()``) and the neighbourhoods of the ratio
   bounds (``RatioNeighbourhood``). Random densities and rough fluxes of
   both signs, every Euler stage of SSPRK3 at the largest time step of the
   bound: the density over the transported volume stays in the range of the
   star or the block of the cell to round-off, on pencils (WENO5, PPM,
   upwind) and blocks (WENO5, directional and sector WENO3), in 1D to 3D,
   periodic and with walls and inflow data, on a perturbed periodic map and
   a terrain-following grid, where the unlimited schemes leave it; the same
   for a stored carrier, also with a ratio reference; with
   ``RatioBounds::SmoothExtrema`` the range widened by the second
   differences that the test computes itself, the strict range on monotone
   data and where the grid does not resolve the data, nothing clipped at
   resolved extrema (and something with ``Local``), and the assembled
   Jacobian with the wider stencil; a uniform density
   steady under a divergence-free flux; the volume form equal to a stored
   carrier that holds the cell volumes; without bounds the scheme's own
   reconstruction (mapped: that of the geometric carrier); covariance under
   scaling and shift, conservation, equal neighbourhoods in 1D, names,
   defaults and the ``TypeError`` cases. A converged backward Euler step at 2 and
   6 times the CFL number makes no new extrema, and does without a limiter.
``test_zero_form_bounds.cpp``
   Local bounds of 0-forms in :math:`L_X f = i_X df`
   (``FaceBound::Monotone`` and ``SmoothExtrema``): random 0-forms and
   velocities (fluxes and vector fields), every Euler stage at the largest
   time step of the bound: each value stays in the range of the vertex and
   its neighbours to round-off, on pencils and blocks, both complexes, in
   1D to 3D, periodic and with walls and inflow data (whose edges count in
   the time step), with velocities that turn between an outflow wall and the
   first vertex inside, and on perturbed and terrain-following grids, where
   the unlimited schemes leave it. ``SmoothExtrema``: the range widened at
   resolved extrema only, nothing clipped there (and something with
   ``Monotone``). Covariance under scaling and shifts, :math:`d L_X f = L_X
   df`, ``Monotone`` equal to ``Positive`` on densities of one sign, names
   and the ``TypeError`` cases. With a reference state (``ReferenceBounds``):
   the same range under every stage; a reference that the grid resolves
   transported as the centered scheme does; a zero reference equal to none and
   the face values in the interval of the total density, on forms of every
   degree; the derivatives of the active branch in the form and the vector
   field.
``test_adjoint_fiber_reference.cpp``
   The adjoint fiber term with a reference state (centered faces of order 2
   and 4, supplied faces, face bounds, blocks): :math:`\langle L_u m, u
   \rangle = 0` to round-off in 1D to 3D, the skew part of the transport from
   ``vector_field_jacobian``, the centered operator at :math:`m =
   m_{\mathrm{ref}}`, second-order distance to the velocity-gradient term, the
   nonlinear contract and the derivatives in every input.
``test_block_limiters.cpp``
   Face bounds, mixing ratios and smooth upwind switches on the block and
   directional stencils: SSPRK3 runs of a 2D near-vacuum step keep the
   densities nonnegative with ``FaceBound::Positive`` (velocity orders 2,
   4 and 6) and the entropy bounds of a carried ratio with every
   ``RatioBounds``, where the unlimited blocks break them; a uniform ratio
   transported exactly (local and relaxed bounds; global bounds on the
   directional stencil, the multi-resolution weights not being scale
   invariant, which a test records); the unclipped mixing ratio equal to
   the form's own reconstruction; the carrier transported as its own
   mixing ratio getting the carrier's fluxes next to vacuum (pencils,
   blocks, directional; velocity orders 2 and 4); the frozen linearizations in the form and
   the vector field against the action, their matrices and transposes; and
   smooth switches keeping the orders (WENO3 above 2.6, WENO5 above 4.4 for
   a velocity changing sign), smooth in the velocity at :math:`u = 0`, with
   their linearizations and the Lie derivative's contracts.
``test_block_weights.cpp``
   Weight rules on the block stencils (``Block``, ``Directional`` and
   ``Sector``): names, stencil widths and the rules that throw (Z+
   weights, orders other than 3 and 5, TENO above order 5, the MP clip,
   the adaptive cutoff, the adaptive-order family); the Jiang-Shu family
   equal to the WENO3 and WENO5 presets; Z and TENO above order 4.4 on
   periodic grids in 1D and 2D (WENO3-Z above 2.6) and above 2.5 for the
   Lie derivative on an open box with inflow data; homogeneity of degree 1
   in the form with the fixed epsilon (factors :math:`10^{-6}` to
   :math:`10^5`); a uniform ratio under global ratio bounds near vacuum;
   the frozen linearizations against the action in 1D to 3D, periodic and
   bounded, with the contracts of the linearizations and of the Lie
   derivative; face values near the upwind range for a square; and the
   sector candidates converging in 3D.
``test_limited_blocks.cpp``
   The limited linear reconstruction on blocks
   (:cpp:enum:`declib::BlockLimiter`: Barth-Jespersen): names and validation (no directional or sector candidates, no MP5
   or PPM on blocks, the pencil and block limiter options each on their own
   stencil); linear data reproduced on open boxes with inflow data in 1D
   to 3D; second order on smooth data (above 1.8 in the 2-norm, 1D and 2D);
   face values of a square inside the upwind range in 2D and 3D; homogeneity of degree 1
   and a uniform ratio under global ratio bounds near vacuum; the frozen
   linearizations against the action in 1D to 3D, periodic and bounded,
   velocity orders 2 and 4, with the contracts of the linearizations and of
   the Lie derivative.
``test_exact_jacobians.cpp``
   Exact Jacobians of the extrusion reconstructions in the form
   (:cpp:func:`declib::InteriorProduct::derivative_in_form`): which schemes
   are differentiable
   (:cpp:func:`declib::InteriorScheme::is_differentiable_in_form`); the
   derivative of every differentiable pencil rule against
   Richardson-extrapolated central differences (to :math:`10^{-7}`) in 1D to
   3D, periodic and bounded with irregular wall cells, straight and twisted
   forms of every degree, velocity orders 2 to 6, smooth upwind switches and
   a reference state; Euler's identity :math:`J(\alpha)\alpha = i_X\alpha`
   for the scale-invariant rules, also the piecewise-smooth ones (derivative
   of the active branch); the contract of the composed Lie derivative with
   its Taylor test (Jiang-Shu weights of orders 3 and 5, whose derivative
   has no kinks), periodic and bounded; and the errors (face bounds, mixing ratios).
``test_exact_jacobians_blocks.cpp``
   Exact Jacobians on block stencils (``Block``, ``Directional``,
   ``Sector``): which block schemes are differentiable (the block limiters
   are not); the derivative of every differentiable block rule (multi-resolution
   WENO3/WENO5 with Jiang-Shu and Z weights, smooth TENO5) against
   Richardson-extrapolated central differences (to :math:`10^{-7}`) in 1D to
   3D, periodic and bounded; velocity order 4 (product terms), smooth upwind
   switches and inflow data; physical indicators on a smooth map (the
   epsilon floor differentiated); the Barth-Jespersen limiter against
   central differences (active branch);
   Euler's identity :math:`J(\alpha)\alpha = i_X\alpha` for the
   scale-invariant rules, sharp TENO and the limiters; the derivative's
   operator contract and the composed Lie derivative's Taylor test
   (directional Jiang-Shu weights); and the errors.
``test_indicator_space.cpp``
   :cpp:enum:`declib::IndicatorSpace` on mapped geometries: names and the
   default (physical indicators on degree-1 vertex grids only, the
   reference ones on analytic maps, no effect on rectilinear grids, for
   pencil, block and directional stencils); physical indicators keeping the
   orders on the smooth perturbed map (WENO5 above 4 on every stencil,
   TENO6 within 0.1 of the reference indicators); the frozen
   linearizations reproducing the action and their contracts, periodic and
   with walls, for WENO5, WENO5-Z with the MP clip, TENO6 and the block
   stencils, and the Lie derivative's contract; on a jittered vertex grid
   the weights of the physical indicators staying nearer the linear ones
   (less than half the distance of the reference indicators'); a uniform
   physical state on a degree-2 map getting the linear weights (WENO5,
   WENO5-Z and TENO6 with a fixed tiny epsilon, block, directional; within
   1e-9); and the limited, MP5 and PPM reconstructions reading the
   reference densities whatever the indicator space; and with the
   geometric carrier the same values for every indicator space (the
   densities are physical already, and are not scaled twice).
``test_curvilinear_extrusion.cpp``
   The extrusion interior product and the Lie derivative on structured
   mapped geometries (run on the reference grid): the identity map gives
   the numbers of :cpp:class:`declib::stag::RectilinearGeometry` for every
   reconstruction and an anisotropic scaling map for the linear ones,
   periodic and with walls, both mappings and velocity representations;
   uniform fields on a sheared periodic grid are advected exactly by every
   reconstruction and velocity order (the :math:`J^{-1}` conversion of
   vector velocities and the :math:`\det J` of fluxes); convergence on the
   perturbed periodic map and the polar annulus with inflow data (centered
   second order, WENO5 with fourth-order velocities above 2.7), on the
   cylinder in 3D, and of the Lie derivative on the annulus; the total of
   :math:`L_X \rho` vanishing on a periodic curved grid; and the adjoint
   fiber term doing no work on the velocity. Convergence on the degree-1
   (vertex) interpolant of the perturbed map, both mappings and
   representations (centered above 1.6, WENO5 with fourth-order velocities
   above 2.7), through the grid Jacobian. The velocity gradient on mapped
   geometries: exact for affine fields on a sheared grid with walls
   (every target space, both mappings and representations), second order on
   the perturbed periodic map (and on its degree-1 interpolant) and above
   1.4 (the walls) on the annulus, and
   :math:`L_X Y = [X, Y]` for vector 0-forms (exact for affine :math:`X` and
   constant :math:`Y` with every reconstruction, converging on the
   annulus). The fourth-order face density of
   :cpp:class:`declib::DensityWeightedVelocity` on mapped geometries
   (fourth order on the perturbed map and the annulus, rates printed), its
   Jacobian against a Taylor expansion, and the stencil width of 3 it
   needs there.
``test_geometry.cpp``
   :cpp:class:`declib::stag::RectilinearGeometry` on anisotropic grids
   (different spacing along each axis), periodic, bounded and mixed, with
   every axis layout (uniform primal, uniform dual, shifted dual, shifted
   both) and mixes: every cell
   measure is the product of its widths (checked against the layout formulas)
   and each family tiles the domain, coordinates, ghost mirroring and axis
   grids, the ``layout`` option (ignored on periodic axes, at least 6 cells
   for the shifted layouts), the interpolant, Stokes' theorem, the star identities, the
   operators that read cell positions building on uniform dual cells,
   and second-order convergence of the Hodge Laplacian (periodic, every
   degree) and of the Poisson problem (bounded, every layout), on both
   mappings.
``test_mapped_geometry.cpp``
   :cpp:class:`declib::stag::AnalyticGeometry`: the identity map reproduces
   :cpp:class:`declib::stag::RectilinearGeometry` (measures, coordinates,
   de Rham maps, on every layout), :math:`d` commutes with the de Rham map
   on a curved periodic grid, the measures of every degree tile a polar
   annulus (exact areas and arc lengths) and a perturbed periodic square,
   the finite-difference Jacobian, the interpolant inverts the map, the
   diagonal star on an orthogonal stretched map (:math:`\star\star = \pm 1`)
   and the ``TypeError`` cases on a non-orthogonal one (the Galerkin star is
   tested in ``test_galerkin_star.cpp``), rejection of
   orientation-reversing, non shift-periodic and falsely orthogonal maps,
   and the checkpoint round trip with the map check and the XDMF output
   (reloading without the map gives the degree-2
   :cpp:class:`declib::stag::PolynomialGeometry`, or the degree-5 one, much
   closer to the map, after saving with ``checkpoint_degree`` 5; bad
   checkpoint degrees are rejected).
   For :cpp:class:`declib::stag::PolynomialGeometry` and
   :cpp:struct:`declib::stag::VertexGeometry`: CG coordinates of the
   identity reproduce the rectilinear geometry (degrees 1–5, every layout,
   polynomial forms integrated exactly); degree :math:`p` reproduces maps
   that are polynomials of degree :math:`p` (map, Jacobian, measures); the
   grid Jacobian is the Jacobian on analytic maps, exact for the cubic maps
   of the degree-3 interpolant, and converges above order 4.5 at the
   vertices of degree-1 interpolants (periodic and with walls), and keeps
   the orientation at the walls of meshes with irregular vertices;
   :math:`d` commutes with the de Rham map in 1D–3D for both dual placements;
   barycentric dual cells equal the rectilinear ones on the identity and tile
   a curved periodic grid; a closed annulus (zero shift across the seam) has
   the exact polygonal area for a vertex grid, Stokes across the seam, and
   area converging to :math:`3\pi` from the polar map; bad degrees, node
   counts, seams and orientations are rejected; and checkpoints save the
   nodes and placement and reload them identically. ``MappedProxy.PiolaMaps``
   checks that ``ProxyReconstruction`` returns a constant field exactly on a
   non-orthogonal affine map for every reading and location, and converges
   on a curved CG grid.
``test_orthogonal_maps.cpp``
   Orthogonal mapped grids: the identity map declared orthogonal gives the
   diamond averages and material stars of
   :cpp:class:`declib::stag::RectilinearGeometry` (every average, degree,
   orientation, layout; piecewise-constant materials); on a rotated and
   scaled box the diagonal tensor components act along the grid lines and
   all four schemes agree with the rectilinear box, a full tensor diagonal
   in the grid frame equals its diagonal, a skew one throws; CG
   interpolants of orthogonal maps are not orthogonal and
   ``VertexGeometry`` refuses a declared orthogonality; Poisson with a
   variable scalar material and with the radial–azimuthal tensor converges
   at second order on the annulus (2D) and the cylindrical shell (3D) with
   the diagonal and Galerkin stars, and on stretched boxes; the closed-form
   metric (interior product, velocity gradient, Piola proxies) equals the
   general path to round-off; separable maps (exact measures against the
   general map and the finite-difference variant, tiling, exact
   perimeters, the diagonal boundary star, vertex planes, invalid axis
   maps).
``test_orthogonal_high_order.cpp``
   The ``Sbp`` high-order star on orthogonal maps: on the identity map
   declared orthogonal the domain star (1D–3D, periodic and both bounded
   layouts, both mappings and orientations, every degree), the boundary
   star, ``star_reduction`` and the natural data equal the rectilinear
   ones; on the quarter annulus and the cylindrical shell
   :math:`\star\star = \pm 1`, symmetry, positivity and assembly against
   application for the domain and boundary stars, and
   :math:`\langle 1, \star 1\rangle_\partial` equal to the exact boundary
   measure; Poisson rates on the annulus for primal-hosted Dirichlet and
   Neumann data and dual-hosted data from ``star_reduction`` (above 2.7 or
   2.3 at order 4, 3.6 at order 6); ``Pam`` and ``Full`` throw on mapped
   geometries, ``Sbp`` on maps that are not orthogonal and on polynomial
   geometries.
``test_material.cpp``
   The material Hodge star and the weighted operators: unit and constant
   materials against the plain star, :math:`\star_{1/w}\star_w = \pm 1`
   and :math:`\star_w\star_w = \pm\bar w^2` for every average, degree,
   orientation and mapping, second-order diamond averages, the series and
   parallel values of layered piecewise-constant media, diagonal tensors in
   both readings, symmetry of :math:`M_w L_w`, constant-weight scaling, the
   weighted star conjugation, exact 1D two-layer solutions, second-order
   convergence of a smooth weighted Laplacian, and coefficients read from
   0-forms and checkpoint files (on the same and on coarser meshes).
``test_global_space.cpp``
   Scalar parameters as forms (``GlobalSpace``): the layout on every rank
   (values owned by rank 0, the local vector with every value on every
   rank), multi-forms that mix fields and numbers, the Euclidean pairing and
   inner product, refusals of geometry and of the operators of the complex;
   tangents (Taylor), adjoints, second-order adjoints and the Jacobian's
   block-operator contract of graphs that read numbers through
   ``component()``, in dimensions 1 to 3 with both mappings, periodic and
   bounded; gradients and Hessian covectors of functionals of numbers and
   fields; second derivatives of every pair of scalar-times-form nodes.
``test_material_star.cpp``
   The material star with its coefficient as an input
   (``MaterialHodgeStar``): agreement with the star of
   ``Material::from_form`` of the same coefficient for every average, both
   hostings of the coefficient, scalar and diagonal tensor coefficients in
   both readings, reciprocals, every degree, orientation and mapping, on
   rectilinear grids of every layout and orthogonal mapped grids (and the
   same refusals of tensor stars); the derivatives in both inputs against
   the operator contract; Taylor, adjoint and second-order adjoint tests of
   the node in a graph; for every pair of inputs the dot-product test of the
   second derivative against its transpose, its symmetry and a central
   difference of the first derivative; ``material_mass`` against the
   weighted mass; refusals (other schemes, coefficient types and meshes,
   non-orthogonal maps, non-positive coefficients under a harmonic average).
``test_pointwise.cpp``
   Pointwise algebra: cell measures summing to the domain volume (half and
   quarter dual cells included) and constants as de Rham maps; every
   built-in function and operation, the arithmetic operators and the
   scalar mixes against the scalar function applied to 0-form values and
   n-form densities, for 0-forms and n-forms of both orientations, a
   tangent-valued 0-form, 1D–3D, both mappings, periodic and bounded grids;
   the identities :math:`e^{\log x} = x`, :math:`\sin^2 + \cos^2 = 1`,
   :math:`x \cdot (1/x) = 1`; outputs aliasing an argument; user Kokkos
   functors; Jacobians (the contract and Taylor test for every function,
   following later changes of :math:`x`, partial derivatives of every binary
   operation against central differences); ``diagonal()``; and type errors
   for other degrees, boundary spaces and mismatched types.
``test_valuewise.cpp``
   Value-wise maps: every function and operation against the scalar
   function of the coefficients on every degree 0–n, 1D–3D, both
   orientations, agreeing with the pointwise maps on 0-forms; the nonlinear
   operator contract of the maps and the partial derivatives of binary
   ones; fused chains on 1- and 2-forms against unfused ones (values,
   Jacobian blocks, multi-operator contract), bilinear structure of
   products, linear chains of those degrees left unfused; n-form
   expressions mixing pointwise and value-wise chains; tangent and
   adjoint graphs (and tangents of tangents) of every function against
   the composed sweeps, with Taylor tests; type errors. The layout
   identity between dual faces and primal edges (exact copy, linear
   contract both ways, as a node, mismatched layouts refused). Bilinear
   transposes of a wedge in either argument (the coefficient identity
   :math:`\langle T(b, w), a\rangle = \langle w, B(a, b)\rangle`, the contract of their
   fixed-argument operators, :math:`L(x)^T D L(x) a` as a graph with its
   tangent and adjoint graphs) and the refusal of an operator that is not
   linear in the transposed argument. Fiber maps in 2D and 3D (the sum,
   copy and rotation of momentum components against the coefficients, the
   copy as the sum's transpose, the linear contract, a kinetic energy
   graph, wrong sizes and cells refused). ``frozen_apply`` of an interior
   product's derivative in the vector field and of its pairing adjoint on
   the same held forms (against the operators built at the point, following
   new coefficients, no exact Jacobian, the approximate one in the applied
   argument), and following fresh views of one work vector and of another
   vector as a nonlinear solver hands them over (on several ranks too).
``test_composed.cpp``
   Operator expressions and composed operators: application against the
   hand composition; the structure analysis (constant, linear, affine,
   bilinear, nonlinear, and the interior product schemes); ``as_linear``
   against ``lie_derivative`` (action, matrix, ``assemble_into`` after the
   parameter changes) in 1D–3D on periodic and bounded grids;
   ``as_bilinear`` against ``fix_left``/``fix_right``; Taylor tests of exact
   Jacobians with shared nodes, wedges, pointwise nodes and a vector-field
   argument; the approximate WENO Jacobian equal to
   ``InteriorProduct::linearization``; frozen nodes; partial derivatives of
   two arguments, one reverse sweep for both, zero partials and Jacobians
   following the point; the Lie derivative's Jacobian against its terms and
   :math:`d L_X = L_X d`; fused chains of linear combinations of 0- and
   2-forms on an annulus against the sums one vector at a time; the assembled
   Jacobian of a graph whose every value is read several times, sixteen
   levels deep, against the matrix-free one; and the type errors.
``test_composed_functional.cpp``
   Scalar expressions and composed functionals: ``pair``, ``inner``,
   ``integral`` (of 0- and :math:`n`-forms), ``sum_of``, ``max_of`` and
   ``min_of`` against the pairings and coefficient sums on periodic and
   bounded grids (extended dual cells left out); for every degree and
   orientation in 1D–3D with both grid mappings, periodic and bounded, the
   gradient of :math:`\tfrac12 (u, u)` against :math:`M u`, a Taylor test, and
   the integral of the de Rham map of 1 against the volume; Taylor tests of gradients
   through exterior derivatives, pointwise chains and scalar functions; the
   gradient of :math:`\tfrac12 (u, u)` against :math:`M u` and against the
   coefficient covector; several arguments with shared leaves, null gradient
   entries and unread arguments; unit subgradients of extrema; frozen nodes
   with ``Linearization::Approximate``; constant functionals and type errors;
   and the pointer interfaces of composed operators with several outputs
   (``apply``, ``apply_jacobian_transpose``, ``apply_and_pullback``).
``test_ir.cpp``
   The stencil representation (:doc:`stencil-representation`): the
   builder (shared expressions, the exact simplifications, reads checked
   against the field's strata and axes, the printed form of expressions);
   the lowered programs of composed operators, run by the host evaluator,
   against the node-by-node evaluation to :math:`10^{-12}` (data parts
   included) with the number of opaque steps asserted: d, ⋆ d, d on the
   other complex with natural boundary data (and a check that the data
   change the result) and :math:`\star d \star d u + u^3` for every degree
   and orientation in 1D–3D with both grid mappings, periodic and bounded
   with every axis layout, on grids with unequal axes; covariant
   derivatives of fiber-rank-2 forms; fused chains, shared pointwise nodes
   and every built-in binary on 0- and :math:`n`-forms; value-wise maps on
   every degree; an opaque node (a test operator with no lowering) between
   lowered nodes, a parameter, and an argument as an output. Cup products
   of every kind (straight with straight, the adjoint cup in either order,
   the Whitney cup) on every pair of degrees and both fiber products, in
   1D–3D on every grid kind with both mappings, with no opaque step.
   High-order stars applied forward (Pam, Full, Sbp; orders 4 and 6; either
   sparse direction) on every degree and orientation, periodic and bounded
   with every axis layout, and material stars (coefficient on cells or
   vertices, scalar or a diagonal tensor, every average, both series of the
   layered one, reciprocals) on rectilinear grids of every kind, with no
   opaque step. Sparse metric stars
   (``IR.MetricStarsMatchTheNodeByNodeEvaluation``): the Galerkin (order
   2), discrete geometric and metric-averaged stars on a perturbed
   periodic map, a CG2 map with walls and barycentric duals and an annulus
   in 1D–3D, and the MGD stars of orders 4 and 6 (periodic, bounded and a
   perturbed bounded map, 1D and 2D), on every degree and orientation in
   both sparse directions, with no opaque step, and their adjoint graphs
   with no opaque step (the data parts of the MGD transposes from dual
   forms at walls, folded over the ranks, included). Collocation stars
   (``IR.CollocationStarsMatchTheirChainsOfStencils``): the chains of the
   Mass and cross-paired stars of orders 4 and 6 and of their transposes
   against their matrices, values and natural data, the metric on either
   side, periodic and walled grids of both layouts, rectilinear and mapped,
   the three metric stencils and vector-valued forms, in 1D and 2D, and on
   mapped grids in 3D (order 4). Cross pairings
   (``IR.CrossPairingsMatchTheirMatrices``): those of the MGD bases (rows)
   and of the collocation star (a chain) with their transposes, every
   degree, periodic and with walls. TRiSK operators (R and W with both weights, Phi, the
   kinetic energy and the mass flux with the combinatorial, metric and
   blended schemes) on periodic, walled and mapped 2D grids with both
   mappings, and the density-weighted velocity, with no opaque step. The
   TRiSK PV flux
   (every scheme and edge reconstruction, operator and node, every wall
   rule) and the mass flux ratio (every
   depth reconstruction, operator and node, both parts) on periodic,
   channel and box grids with both mappings. Forms scaled by
   pairs, inner products, integrals, sums, maxima, minima, the numbers of a
   GlobalSpace and their arithmetic, for every degree and orientation in
   1D–3D on grids of every kind, with no opaque step. Extrusion interior
   products with 25 pencil schemes (centered of orders 2–6, upwind, WENO3,
   WENO5, the JS, Z and Z+ weights at orders 3–7, WENO-CU6, TENO 5, 6 and 8
   with sharp and smooth cutoffs, WENO-AO, CWENO-Z, the tanh and algebraic
   switches, a two-component fiber; the MC, Koren and Superbee limiters,
   MP5 (with a tanh switch too), PPM, WENO-Z5 with the MP clip and with
   THINC-BVD, MC with BVD and
   a tanh switch; the positivity bound with WENO5, MC, MP5 and a tanh switch at
   velocity orders 2 and 4) on periodic grids in 1D–3D, every
   degree and orientation, with no opaque step; MP5 and its tangent on random
   densities and densities with ties, periodic and between walls. Mixing ratios: WENO5, MC,
   WENO-Z5 with a tanh switch and upwind, every ``RatioBounds``, with and
   without the positivity bound, at velocity orders 2 and 4, a carrier with
   a few empty cells, in 1D–3D with no opaque step; the volume form as the
   carrier and every ``RatioNeighbourhood``, on pencils, blocks and
   directional stencils, with ratio references, and on mapped grids
   (perturbed, and terrain-following with walls and inflow data).
   The bounds of 0-forms: ``FaceBound::Monotone`` and ``SmoothExtrema`` on
   pencils, blocks, mapped grids and next to walls, with their tangents and
   adjoints; and the Lie derivatives of every scheme by a flux on a
   perturbed periodic map, with no opaque step.
   Reference states:
   offset references in one pass (centered faces of orders 2 and 4,
   supplied faces), in two passes, with the positivity bound (WENO5, MC),
   on 1-forms, and ratio references (centered and supplied faces, bounded
   with local and relaxed bounds), in 1D–3D with no opaque step. Block
   stencils: Block (centered, upwind, WENO3, WENO5, WENO-Z5 with a fixed
   epsilon, TENO5, WENO5 with a tanh switch), Directional (WENO3, WENO5,
   WENO-Z5, TENO5 with the smooth cutoff) and Sector (WENO5, TENO5), in
   1D–3D (one directional scheme in 3D), with matrix tables read by dots and
   no opaque step. Limiters on blocks: Barth and Jespersen's limited linear
   block (sign and algebraic switches, on 1-forms too), the positivity bound
   on it (with a :math:`\kappa`) and on Block WENO5, WENO-Z5 with a tanh
   switch and Sector WENO3, on signed and positive data, offset references
   in one and two passes (centered and supplied faces, with the bound); and
   mixing ratios on blocks (Block WENO5, WENO-Z5 with the bound, relaxed
   bounds and a tanh switch, the bounded limited block, Directional WENO3
   with global bounds and an algebraic switch, ratio references with and
   without the bound), in 1D–3D with no opaque step. Extrusions at walls:
   every pencil scheme and limiter on primal-hosted forms (twisted
   :math:`n`-forms or straight 1-forms, both mappings) on a 1D box, 2D
   boxes with one and two walls and a 3D box with two (WENO5, WENO-Z5, MC
   and the bound in 3D), with and without exterior values of the vector
   field and of the density, with no opaque step, the faces' wall classes
   and the exterior flag in the printed program. The frozen extrusion
   node :math:`E(s, \omega; w, \beta)` and its transposes in :math:`w` and
   :math:`\beta`, with four different inputs (the side, the weights, the
   velocity samples and the data): centered, upwind, WENO5 with the
   domain-mean epsilon, WENO-Z5, TENO5, WENO-CU6 and a tanh switch, the
   slope limiter, MP5, PPM, the MP clip and BVD, the face bound on pencils
   and blocks, mixing ratios on pencils and blocks with the carrier as the
   node's fifth input (another form than the interior product's carrier),
   Block, Directional, Sector and the limited linear block, in 1D–3D,
   with the transposes of weighted blocks as the only opaque steps.
   ``LieDerivative`` inlined into one step (centered, upwind, WENO5,
   WENO-Z5, TENO5, MC, MP5): densities with a flux and a velocity, 0- and
   1-forms, momentum densities with the gradient and the adjoint fiber
   terms, vector 0-forms, mixing ratios and offset references, in 1D–3D,
   with a density-weighted velocity the only opaque node; the linear
   ``lie_derivative()`` and ``SkewLieDerivative`` of every degree through
   the expansion of their terms. The
   loop node itself: printing, folding over constants,
   tangents (a unit seed folds to the table's coefficient), shifts and
   evaluation against the sum it stands for. The tangent and gather-form adjoint
   statements (``src/ir/derivative.hpp``) of one expression of two
   arguments with every built-in function and binary operation, on 0- and
   :math:`n`-forms in 1D–3D, periodic and bounded, against the
   node-by-node tangent and adjoint operators; guards (zero beyond the
   wall on the vertices of a bounded grid, compared value by value) and
   stop-gradients (printed form, zero tangent). Transposes at walls: the
   transpose of d for every degree and orientation in 1D–3D on bounded
   grids of every layout with both mappings, with no opaque step, its data
   part written by statements outside the domain exactly when d reads
   natural data (and not zero), and the adjoint graph of
   :math:`u u + d^T w`. Boundary data nodes on bounded grids in 1D–3D with
   both mappings, every degree and orientation, with no opaque step:
   ``with_exterior_values`` (with data and without, its exterior statements
   printed) with its tangent and adjoint graphs, ``with_natural_values``
   alone and under d, ``with_boundary_values`` with constant data (a
   parameter as data stays the one opaque step), and ``impose_inflow`` with
   its tangent and adjoint graphs, its Jacobian and the Jacobian's
   transpose. Four printed programs (one with reductions) are golden files in
   ``tests/golden/ir/`` (``DECLIB_UPDATE_GOLDEN=1`` rewrites them).
``test_kernels.cpp``
   Generated kernels (``Evaluation::Compiled``) against node-by-node
   evaluation of the same graph to :math:`10^{-12}`, with every value of
   the output written (outputs start at a sentinel) and the number of
   steps with kernels asserted, so that a program cannot silently fall
   back: one program per grid with d, ⋆ d with a scalar combination and
   :math:`\star d \star d u + u^3` for every degree on both complexes,
   fused chains, binaries and value-wise maps on :math:`n`-forms, in 1D–3D
   with both grid mappings, periodic and bounded (shifted dual in 2D), with
   natural data, evaluated twice with other values; covariant derivatives
   of fiber-rank-2 forms, an opaque node between kernels, a parameter
   whose values change between evaluations and an argument as an output;
   the default and the ``-declib_kernels`` option, kernels compiled into an
   empty cache and then loaded by a second operator, and a failing
   compiler (``DECLIB_KERNEL_CXX=false``) that falls back on every rank
   with the same message and unchanged results. Groups of nodes in one
   kernel: :math:`L(Lu) + u^3` and :math:`Lu` as outputs, with
   :math:`L = \star^{-1} d \star d` on 0-forms of either complex, in 1D–3D,
   periodic and bounded, with one and two ghost layers and the inner
   :math:`L` inlined (``ComposedOptions::schedule``): the number of
   groups is asserted (two with one layer, with the halo message in
   ``explain()``; one with two), the inlined values beyond the walls are
   zero as in the node-by-node evaluation, and in 2D the Jacobian action
   (whose forward sweep runs the per-node kernels) agrees too. The
   schedule (``Kernels.ScheduleInlinesOrMaterializesByCostOrOverride``,
   1D–3D, periodic and bounded): the Laplacian stays one group and splits
   when :math:`d u` is materialized on request; the cost model buffers
   :math:`e^u` in :math:`\Delta e^u` on host backends (one group, the
   buffered value in ``explain()``) and splits it on device backends, with
   its reason, it splits with :math:`e^u` materialized on request and is
   one group with its chain inlined on request; every schedule agrees with
   the node-by-node evaluation; a schedule naming an expression outside the
   graph throws ``TypeError``. Rolling buffers
   (``Kernels.BuffersMatchTheNodeByNodeEvaluation``, 1D–3D, periodic and
   with walls): d of a WENO3-Z flux with the flux buffered on request and
   with the cost model, :math:`\Delta e^u` with :math:`e^u` buffered, and
   with :math:`\star d e^u` buffered as well (a buffer filled from another
   buffer, one group): the values agree with the node-by-node evaluation,
   zero beyond the walls, and ``explain()`` lists the buffers on host
   backends and none on device backends. The Lie derivative composites and
   the TRiSK PV flux, whose temporaries are buffered by the cost model, are
   checked by their own tests below. Gather adjoints with their partials
   as temporaries (``Kernels.GatherAdjointsBufferOrStoreTheirPartials``,
   1D–3D, WENO5-Z interior products periodic with three and six ghost
   layers and with walls): the compiled adjoint agrees with the
   node-by-node one, its partials stored first with three ghost layers
   (``explain()`` lists ``stores``) and buffered together on host backends
   with six; ``IR.LargeTransposesStayInTermsOfTheirPartials`` checks the form that very large ones take,
   ``IR.StoredPartialsMatchTheNodeByNodeAdjoint`` checks the
   host evaluation of a stored step,
   ``IR.WideStencilsAtWallsFitTheGhostLayers`` the one-sided stencils that
   are longer than the ghost layers (their adjoints store the partials in
   two passes; 1D and 2D, velocity orders 2 and 4),
   ``IR.TransposesAtWallsMatchTheNodeByNodeEvaluation`` the inflow cells of
   the adjoint of :math:`i_X \alpha` beside a rank boundary (summed over the
   ranks where the velocity samples reach across it), and
   ``Kernels.AdjointsOfUntakenBranchesStayFinite`` the compiled adjoint of the TRiSK PV
   flux with APVM edge values in a walled box, where the branch not taken
   divides by a zero velocity norm. What a transpose stores
   (``Kernels.TransposesAtWallsKeepToTheirClass``,
   ``Kernels.StoredPartialsStayWhileTheStateDoes``,
   ``Kernels.TransposedSecondDerivativesStoreTheirOwnPartials``): the
   partials that only exterior values need are not computed without them, a
   second application at one state starts the gather alone, and after every
   change of an input (its values, its exterior values, another form in its
   place) the result is that of an operator built afresh. Derivatives that
   store their partials (``Kernels.DerivativesStoreTheirPartials``,
   ``Kernels.RepeatedDerivativesReuseTheirPartials``): the WENO5-Z
   derivatives in both inputs, with ``-declib_keep_partials`` true and false, against
   the node-by-node ones in 1D to 3D, as the state, the direction and their
   exterior values change; and the number of kernels started shows that only
   the first application at a state stores, for a graph and for an
   operator's own linearization. ``PETSC_OPTIONS="-declib_keep_partials false"``
   runs any suite with the direct derivatives. The transposed second derivative
   of a transport with a ratio reference between walls
   (``Kernels.PartialsBeyondWallsStayFinite``): the partials beyond the walls
   are zero, and stay so next to a ratio that is 0 / 0 there. Interior boxes at walls
   (``Kernels.WallStatementsSplitOffAnInteriorBox``, 2D with walls on both
   axes and 3D with walls on two, WENO5-Z and MC interior products with and
   without exterior values, and d of their fluxes): the values agree with
   the node-by-node evaluation on grids large enough to have both interior
   and wall points on 1, 2 and 4 ranks, and the generated source has the
   interior body on host backends. Uniform coefficients
   (``Kernels.UniformCoefficientsBecomeRunTimeScalars``): the diagonal
   stars of 1- and 2-forms on every grid kind and the fourth-order centered
   extrusion agree with the node-by-node evaluation, ``explain()`` lists
   uniform scalars on periodic grids and none for the 1-form star on the
   shifted layouts; a coefficient scaled after the kernels were generated
   scales the result, and one that is no longer uniform makes the launch
   throw. The helpers' norms with the data parts
   (``full_norm``) return NaN for a NaN value rather than clipping it to
   zero. The block extrusion tests now expect
   the adjoints of weighted blocks to compile with stored partials, the
   TRiSK mass-flux ratio test differentiates
   ``MassFluxRatio(h, F, F)``, and the PV flux and Lie derivative tests
   check the tangents and adjoints taken through the nodes' temporaries.
   An opaque node that reads none of a group's
   values runs before it without ending it, one that reads them ends it
   (``Kernels.GroupsRunPastOpaqueNodesThatReadNoneOfTheirValues``). The
   per-node kernels compile only when an evaluation that keeps every value
   needs them (``Kernels.NodeKernelsCompileWhenALinearizationNeedsThem``:
   ``explain()`` before and after an approximate Jacobian product). Linked
   kernels: an operator collects its source (``DECLIB_KERNEL_COLLECT``);
   its kernels, registered under the collected name, are then used by a new
   operator with no compiler and an empty cache, and a registration with
   another interface version is ignored. Derivative operators: the
   tangent, adjoint and second-order adjoint operators of a compiled
   :math:`\star^{-1} d \star d u + u^3 + e^u u` and a value-wise product of
   :math:`d u`, in 1D–3D, periodic and bounded (both grid mappings in 2D),
   against the node-by-node ones (data parts included), with every step
   compiled, at walls too (the transposes of d on dual forms write their
   data parts, the sums with data lower); ``apply_jacobian`` and
   ``apply_jacobian_transpose`` of the compiled operator run the compiled
   tangent and adjoint operators and agree. Walls and boundary data:
   :math:`d^T w`, :math:`d^T w + u u` and :math:`d\,d^T w` for every degree
   and orientation in 1D–3D on bounded grids, plus, on primal-hosted forms,
   ``with_essential_values()`` and the essential-boundary projection of a
   value-wise map, every step a kernel and the data parts equal to the
   node-by-node ones; the boundary data nodes in 2D on both complexes
   (``with_exterior_values`` in sums, ``with_natural_values`` and constant
   ``with_boundary_values`` under d, with data and without, the tangent and
   adjoint operators) and ``impose_inflow`` with its tangent, adjoint and the
   generated assembly of its Jacobian, the exterior values written by the
   kernels. Cup and fiber products: every kind on every pair of
   degrees in 1D–3D, periodic and bounded (both grid mappings in 2D),
   every step a kernel, with the natural data they write at walls; the
   operator B of the benchmark, :math:`\star^{-1} d \star ((u u + 1)
   \smile d u)`, with its tangent and adjoint operators compiled where
   its cups touch no data and its Jacobian assembled by a generated
   kernel. High-order stars: every variant on every degree and orientation
   in 1D–3D, periodic and bounded (shifted dual in 2D), and
   :math:`\star^{-1} d \star_h d u + u^3` with a high-order
   :math:`\star_h` (Full variant), its tangent and adjoint operators, the matrix of its
   linear part and its Jacobian. Sparse metric stars
   (``Kernels.MetricStarsRunGeneratedKernels``): the Galerkin, discrete
   geometric, metric-averaged and MGD (order 4, from dual forms at walls)
   stars on a perturbed 2D map, periodic and with walls, every degree and
   orientation with their adjoint graph, and :math:`d \star_1 d u +
   \star_0 u^3` with the metric stars: its tangent and adjoint operators,
   the matrix of its linear part and its Jacobian. Collocation stars
   (``Kernels.CollocationStarsRunChainsOfKernels``): the Mass and the
   cross-paired star of order 4 on a perturbed 2D map, periodic and with
   walls, the metric on either side and the ``Split`` stencil, each run as
   a chain of generated kernels in a graph and in its adjoint graph,
   values and natural data; on the host in 3D with walls the graph applies
   the matrices instead, and ``-declib_chains`` overrides the choice
   (``Kernels.CollocationStarsKeepTheirMatricesIn3DWithWalls``). Inverse stars
   (``Kernels.InverseStarsAreSolvesOfTheGeneratedMatrices``): a
   ``LinearSolver`` solve with the generated matrix of the Galerkin and MGD
   stars equals their inverse. Material stars: every average and its
   reciprocal on cells and vertices in 2D and 3D, the tangent and adjoint
   operators in both inputs, the Jacobian in the coefficient and the matrix
   in the form. TRiSK operators: R, W, Phi, the kinetic energy and the mass
   flux (metric weights), periodic and in a box with both grid mappings,
   every step a kernel; the shallow water terms :math:`W F(h, u)` and
   :math:`K(u) + \mathrm{Phi}(u, F(h, u))` with their tangent and adjoint
   operators compiled, the Jacobians of :math:`K` and of
   :math:`u \mapsto F(h_0, u)` and the matrices of R and W assembled by
   generated kernels. The TRiSK PV flux node (APVM and WENO edge values with
   both upwindings,
   energy-conserving and plain coefficients) and the mass flux ratio node
   (upwind and WENO depths, both parts), periodic and in a box with both
   mappings: forward, tangent and adjoint operators with every step a
   kernel, and the Jacobians in the potential vorticity and in the mass
   assembled by generated kernels. Scalings by reductions in 1D–3D, periodic and
   bounded (reduce kernels summed over the ranks), and their tangent and
   adjoint operators with every step compiled; the tangent of a maximum of
   the differentiated form stays the node's own. A covector whose last group
   runs reductions of a value no statement of the group reads (that value
   stays alive until the group's kernel runs). Extrusions on periodic
   pencils in 1D and 2D (WENO5 with the domain-mean epsilon and with a
   tanh switch, WENO-Z5 and TENO6 with a fixed epsilon, CWENO-Z, centered
   of order 4, the MC and Superbee limiters, MP5, PPM, WENO-Z5 with the MP
   clip and with THINC-BVD, WENO-Z5 with the positivity bound, MC with the
   bound and a tanh switch) and in 3D (WENO5, MC): every step a kernel, the tangent and adjoint operators
   compiled and matching the node's piecewise derivatives (MP5 and PPM
   included) (five ghost
   layers, which the widest gather adjoints read; in 3D the adjoint of
   WENO-Z5 with sixth-order velocities is over the size limit and stays the
   node's own, checked on its program), and the Jacobian in the
   form assembled by a generated kernel where the epsilon is fixed.
   Mixing ratios in 1D and 2D (WENO-Z5 with the bound and local ratio
   bounds, MC with relaxed bounds, WENO5 with global bounds and the
   carrier's domain-mean epsilon): every step a kernel, the tangent and
   adjoint operators, and the generated Jacobian in the form; the same in 2D
   for the volume form as the carrier with the bounds over the star or the block of a cell
   (WENO-Z5, the limited block; also on a perturbed periodic map) and for the
   star with a stored carrier (MC). Reference
   states in 1D and 2D (offset in one and two passes, supplied faces, with
   the bound; ratio, unbounded and bounded): the same checks.
   Block stencils in 1D–3D (Block WENO5, WENO-Z5, TENO5, WENO3 and
   centered, Directional WENO5, Sector TENO5; in 3D Block WENO5): every
   step a kernel; on Block stencils with a fixed epsilon the tangent
   operators and the generated Jacobian in the form, and the adjoint
   operators with the nonlinear weights' adjoints the node's own (the
   centered blocks' compiled). Limiters on blocks in 1D–3D (the limited
   linear block, also with the bound; Block WENO-Z5 with the bound, an
   offset reference and a mixing ratio; the limited block, Directional
   WENO3 and a ratio reference with a mixing ratio; in 3D the limited
   block): every step a kernel; where the node's derivative is of the
   active branch the tangent operators, the adjoint operators (compiled for
   the limited linear blocks) and the generated Jacobian in the form.
   The frozen extrusion node and its transposes in one graph (WENO5 with
   the domain-mean epsilon, WENO-Z5 with the bound and with a mixing ratio
   whose carrier is an input, the slope limiter, the bounded limited block
   with and without a mixing ratio, Block WENO-Z5): every step a kernel;
   the tangent and adjoint operators of the graph (of the value alone with
   limiters at the faces; the adjoints of weighted blocks and of a mixing
   ratio in its nonlinear inputs the node's own), the generated assembly of
   the value in :math:`\beta` (node by node with the domain-mean epsilon,
   a reduction), and ``frozen_apply()`` of an interior product's
   linearization, velocity Jacobian and pairing adjoint lowered through
   the node with no opaque step.
   Lie derivatives as one kernel inside an explicit step
   :math:`\alpha - \Delta t\, L_X \alpha` (a density with WENO-Z5, a 1-form
   with the domain-mean epsilon, a momentum density with the adjoint fiber
   term, a vector 0-form with the gradient fiber term): the tangent and
   adjoint operators where the node's derivative is exact or of the active
   branch, the generated Jacobian (node by node with the domain-mean
   epsilon), ``frozen_apply()`` of the velocity Jacobian with no opaque
   step, and ``SkewLieDerivative`` of every degree with its generated
   assembly.
   Extrusions at walls (WENO5 with the domain-mean epsilon, WENO-Z5 with a
   fixed epsilon, MC, MP5, WENO-Z5 with the bound) on 2D boxes with one and
   two walls, both mappings, with and without exterior values: every step a
   kernel; where the node's derivative is exact or of the active branch the
   tangent and adjoint operators (the adjoint's exterior part at the
   boundary, summed over the ranks) and the generated Jacobian in the form.
   Generated assembly: the matrices and transposes of :math:`Lu + 2u`
   (``as_linear()``), of :math:`(La)\,b` with either argument frozen, of the
   Jacobian of :math:`Lu + u^3 + e^u u` and of the Jacobian of its adjoint
   graph, in 1D–3D, periodic and bounded (both grid mappings in 2D),
   against the products of the node-by-node assembly, with the generated
   path asserted through ``ir::generated_assemblies()``, at walls too; a refill at a new
   point writes the values in place, and a matrix of another pattern takes
   the general refill. Functionals: the value, gradient and Hessian action
   of a compiled :math:`\tfrac12 (F(u), F(u))` against the node-by-node
   functional in 1D–3D, periodic and bounded, with the gradient's compiled
   adjoint operator asserted. Each
   distinct program compiles once (a few seconds); CTest points ``DECLIB_KERNEL_CACHE`` at
   ``tests/kernel-cache`` in the build tree, so later runs and the 2- and
   4-rank runs load them. Composed operators compile by default; CTest sets
   ``PETSC_OPTIONS=-declib_kernels pernode`` for the C++ suites and pytest
   so that only the graphs that ask for compiled evaluation, and the single
   operators that run by their statements, compile (set
   it too when running the suites by hand). Configure with
   ``-DDECLIB_TEST_KERNELS=compiled`` to run the suites with the default
   instead, as CI does (`Continuous integration`_). ``OwnStatements``
   (``Kernels.OperatorsRunTheirOwnStatements``): d, the covariant d, the
   diagonal and the fourth-order star by their generated kernels, by the
   host evaluator (a compiler that fails) and by their matrix, with the
   transposes and natural data; an operator without statements throws.
   ``Kernels.ProductsRunTheirOwnStatements``: the same for the three cup
   products in 1D and 2D with walls, with the transposes in both arguments
   and the matrices. ``Kernels.TriskOperatorsRunTheirOwnStatements``: R, W,
   Phi, the kinetic energies, the mass fluxes, every edge scheme and wall
   rule of the PV flux Q and the mass flux ratio (with the diagonal and the
   Galerkin star in the velocity), periodic and with walls: the matrices of
   the operators and of their partial applications against the action, the
   transposes against the matrices, and the centered Q against a loop
   written in the test from the entries of d and W. The
   examples run with the default.
``test_stencil_operator.cpp``
   ``StencilOperator``: d written as statements against
   ``ExteriorDerivative`` (action, assembly, contract of the derivative) on
   0-forms in 1D–3D and 1-forms in 2D, periodic and bounded with every
   layout, by the host evaluator and by generated kernels; reads beyond a
   wall are zero (with natural data on the form) and wrap on periodic axes;
   a nonlinear operator of two inputs and a coefficient, generated kernels
   against the host evaluator for the action, both derivatives and their
   transposes and every second derivative, a changed coefficient followed;
   the matrices of both derivatives and of their transposes, assembled from
   the statements by a generated kernel and by the host evaluator (counted),
   against the matrix-free action on every column (walls, several reads of a
   row on one column, rows on edges);
   the nonlinear contract (Taylor tests, second derivatives) of its graphs
   in each input; linearity, affinity, dependence and piecewise inputs read
   off the statements (a part without the unknown makes an operator affine,
   not linear, in a graph too), and the active-branch Jacobian of an upwind flux in
   its velocity; the operator inside a composed graph with d, compiled
   against node by node (value, Jacobian, transpose); refusals. A
   ``PointFunction`` (the real root of a cubic by Newton's method) against
   the same root written as statements (Cardano's formula): values, both
   derivatives, transposes, second derivatives and assembled Jacobians, by
   the host evaluator and by generated kernels, which call it or contain its code
   (``KernelFunction``, with a table); a function that throws, or whose code returns an error, at
   one point throws its message on every rank; a function of positive
   arguments is not called beyond a wall when its values are recomputed,
   buffered or stored in a graph (values, Jacobian, transpose);
   d on the dual complex written with reads of the natural boundary data
   against ``ExteriorDerivative`` (action and transpose with data, matrix)
   and the data contract of a nonlinear operator of the same reads;
   natural boundary data of the result in 1D-3D with every layout: an operator
   that copies those of an input against ``Form::copy_boundary_values_from()``
   (the elements beyond two walls included), one that computes them from the
   values next to the wall and from the data of an input, its derivatives and
   second derivatives by differences and against their transposes with data,
   and a graph and a product whose :math:`d` reads them, with their matrices;
   exterior values beyond walls; a table along an axis and linear
   combinations against values written out by hand; sums over the grid (a
   deviation scaled by the standard deviation, a sum of a value that holds
   another sum) with the contract of the first two derivatives, and extrema,
   which have none;
   three outputs that use one call make it once per point (counted), also
   where each is read at two points, which ends its group;
   ``where_defined()`` keeps the derivatives exact and gives NaN outside the
   domain.
   ``test_contract.cpp`` (``Contract.StencilOperatorNode``) holds the
   contract of its derivatives on every degree, orientation and mapping, and
   ``Contract.StencilOperatorWithDataNode`` that of one that writes natural
   boundary data, alone and before :math:`d`.
``test_flux_limiter.cpp``
   ``FaceValue``, ``NeighbourExtremum`` and ``FluxLimiter`` in 1D-3D on
   periodic and bounded grids with both mappings: constants, the donor cell
   against the outflow of each cell, the signs of the exterior derivative,
   the orders of WENO3 and WENO5 in both directions, WENO5 on unequal cells, face values next to
   walls that read nothing beyond them, the neighbours each extremum sees;
   a step with a random high-order ratio, nearly empty cells and an outflow
   of 0.9 of the mass stays within local bounds and above zero to round-off
   while the unlimited one does not, factors never above those given, 1
   where nothing needs limiting, conservation; the contract of the
   derivative of ``FaceValue``; refusals.
``test_face_values.cpp``
   ``FaceValue`` next to walls and by the schemes that bound it: the orders of WENO3, WENO5, TENO5 (sharp and smooth cutoff)
   and the limited slopes in both directions on a line with walls, on whole cells and on cells that the walls cut, equal and
   unequal, by the number of cells upwind of the face; TENO is the linear scheme on smooth data and makes no new extremum at a
   jump; limited slopes stay between the two cells beside the face in 1D-3D. What flows in: the ratio of the exterior values on
   the faces where the flux enters and nowhere else, in ``NeighbourExtremum`` and in steps of ``DonorCellFlux`` with one and
   three substeps, which keep a constant ratio and the range with what enters. Derivatives in the values, the density, the
   carrier and their exterior values against central differences; compiled kernels; refusals.
``test_limited_flux.cpp``
   ``LimitedFlux`` in 1D-3D with both mappings, periodic and between walls: at
   the full Courant number of the upwind flux a step with a random high-order
   flux stays in the range of each cell's neighbours to round-off, for every rule of
   bounds, against a range written out over the neighbours; the same on
   perturbed and terrain-following grids; a run of SSP Runge-Kutta steps with a
   discontinuity; uniform densities, conservation, fluxes that need no
   limiting, factors unchanged under shifts and scales of the density, smooth
   extrema that only the strict bounds clip; the factors as a graph node
   against ``FluxLimiter::factors()``; Taylor, dot-product and second-derivative
   tests in the density, both fluxes and the time step; the linearization with
   the factors held; refusals. With a carrier: mixing ratios within the range of their
   neighbours at the full Courant number of random mass fluxes that compress, for a
   mass and for the volume, uniform ratios, a flow without divergence against the operator
   without a carrier, cells without mass, a run of mass and tracer in one graph
   down to a millionth of the mass, the derivatives in the carrier and
   its flux. Further passes against the passes written out, and the prelimiter
   against Zalesak's rule cell by cell. ``test_contract.cpp``
   (``Contract.LimitedFluxNode``) holds the contract of its Jacobians,
   ``test_kernels.cpp`` (``Kernels.LimitedFluxesRunGeneratedKernels``) compares its
   generated kernels, tangents and adjoints with the node-by-node evaluation.
``test_shared_budget.cpp``
   ``FluxLimiter::limit()`` and ``DonorCellFlux`` in 1D-3D with both mappings, periodic and between walls: steps with cell sources
   up to a million times what is there stay between two bounds, with empty cells; the shares of a line written out; the factors
   without sources against ``FluxLimiter::factors()``; cloud and vapour that exchange a limited loss keep their sum; Taylor,
   dot-product and second-derivative tests in every input; derivatives of the size of the number of faces with
   contents, fluxes and sources down to 1e-60 and zero; the substeps written out, ratios in their range at 3.4 times the full Courant
   number where one substep fails, uniform ratios; a long step of substeps, a random high-order
   flux and a source in one graph; refusals. ``Contract.SharedBudgetNode`` holds the contract of the Jacobians,
   ``Kernels.SharedBudgetsRunGeneratedKernels`` the generated kernels, tangents and adjoints.
``test_rate_limiter.cpp``
   ``LimitedRate`` and ``LieOptions::rate_limiter`` for 0-forms in 1D-3D on both complexes, periodic and with walls: any rate
   against the clip to the range of the neighbours written out, with and without bounds of all values; the stages of WENO5
   and centered transport at 0.99 and 3 times the full Courant number; data beyond walls count where the flow enters and not where
   it leaves; upwind rates and resolved waves are not clipped; mapped grids; references that move whole and deviations that keep their range; the contract of the
   Jacobians, central differences, the derivative in the vector field, all inputs of the graph; refusals.
``test_lie_flux_limiter.cpp``
   ``LieOptions::flux_limiter`` in 1D-3D with both mappings: steps at 0.95 of the
   full Courant number of random flows that compress stay in the range for WENO5, a
   centered flux, velocity order 6, block and sector stencils; mapped grids with and without
   walls; inflow data, whose values count in the bounds of the cells they enter; reference states that move as without
   a limiter, and deviations from them that keep their range; smooth data get the operator of the scheme, unlimited; the graph
   written out with ``LimitedFlux``; the contract of the Jacobians, a Taylor test, the
   derivative in the vector field and its pairing adjoint, all inputs of the graph; refusals.
``test_wall_flux.cpp``
   Densities on dual cells cut by walls, in 1D-3D, uniform and irregular layouts, mapped grids, open and
   closed walls: ``WallFlux`` closes the cells as the unlimited ``LieDerivative`` does;
   ``RatioLimitedFlux`` without walls against the extrusion with a ``MixingRatio``, for every
   rule of bounds and every neighbourhood; Euler steps with random fluxes that leave and enter keep the
   ratios to a mass and to the moving volume in the range of the cell, its neighbours and the
   exterior values, with the interval limiter and with the time step, as graphs and through
   ``LieDerivative``; densities that jump, entering and leaving through walls in runs of SSP Runge-Kutta
   steps; uniform ratios stay uniform; a stretched map against the stretched grid, and wide bounds that change nothing;
   interior products with a mixing ratio against the fluxes inside of the Lie derivative; the contract of the Jacobians and Taylor tests
   in the density with its exterior values, the vector field, the carrier and the time step; the
   derivatives of the 0-forms whose traces on outflow walls are limited.
``test_graph_derivatives.cpp``
   Derivative graphs: the composed operators of ``tangent`` and ``adjoint``
   against ``apply_jacobian`` and ``apply_jacobian_transpose`` for every node
   kind (built-in functions, arithmetic, binary pointwise operations, wedge
   products, interior products, shared nodes) in 1D–3D with both grid
   mappings, periodic and bounded; adjoints with respect to parameters, leaves
   that are not read and type errors; WENO and frozen nodes with
   ``Linearization::Approximate``; Taylor tests of the Jacobians of tangent
   and adjoint graphs of exact nodes, and approximate-only Jacobians through
   Jacobian nodes; the Hessian of a functional (the Jacobian of its covector
   expression) symmetric and passing the Taylor test; gradient expressions of
   every scalar node against ``gradient``; scalars scaling forms (values,
   contract, Taylor test, structure); a user ``NaryOperator`` (structure,
   contract, sweeps, type errors); and the colored assembly of every block of
   the Jacobian of an adjoint graph (cups, :math:`e^p q`, interior products
   centered, WENO5-Z and TENO5, the material star) against the matrix of its
   action, at two points, in 1D–3D with both mappings, periodic and bounded.
``test_differentiability.cpp``
   Differentiability: ``weakest`` and ``quality_of``; the qualities of
   pointwise maps, of linear, multilinear, smooth and kinked graphs to orders
   1–3 (only paths from the leaves count) and of functionals; the qualities
   of interior products in each argument (upwind side, smooth switches, block
   stencils with and without walls, face bounds, domain-mean epsilon); the active-branch Jacobians
   of sharp TENO, the MC limiter, MP5 and PPM in the form and of the upwind
   side in the velocity (velocity orders 2 and 4) against Taylor tests at
   smooth data, in 1D–3D, periodic and bounded, and as graph nodes
   (``Exact`` refuses them, ``Piecewise`` agrees with them, ``check_adjoint``);
   the Lie derivative's piecewise Jacobian (contract, Taylor test,
   ``check_adjoint`` per kind, equal to the exact one for smooth schemes);
   the tangent, adjoint and second-order adjoint operators of a graph
   with two outputs and a parameter against the sweeps, ``check_adjoint``,
   ``check_second_derivative`` (Taylor remainders, symmetry), the weight
   direction and a central difference in the parameter; and second
   derivatives: of every pointwise node (``abs``, ``min``, ``max`` with the
   piecewise kind, ``atan2`` and powers of two forms exact, on 0-, 1- and
   :math:`n`-forms, densities and values), of user ``NonlinearOperator``
   and ``NaryOperator`` nodes with and without second-derivative methods,
   of Lie derivatives and composed-graph operators as nodes, against
   ``check_second_derivative`` and the transposes; and Hessian actions of
   functionals against central differences of the gradient, with their
   Riesz representatives.
``test_frozen_extrusion.cpp``
   The frozen extrusion node of ``InteriorProduct::frozen_extrusion()``: its
   value against the interior product, ``linearization()`` and
   ``approximate_jacobian_left()``, and its two transposes against the value
   (centered of orders 2 and 4, upwind, WENO, sharp TENO, MC limiter, the
   WENO5 preset); the declared qualities and refusals; the first derivative
   in each input of each node against Taylor remainders, its transpose and
   its assembled matrix, and the second derivatives of every pair (the
   second derivative of the weights in :math:`(\omega, \omega)`) against
   Taylor remainders of the first derivative and their transposes (the sharp
   TENO cutoff and the limiter in 1D and 2D only: their branches switch
   within 1e-7 of most points of 3D grids); the node in composed operators
   (Taylor test with ``Piecewise``, ``check_adjoint``, ``Exact`` refused,
   ``Approximate`` dropping the side and the weights,
   ``check_second_derivative`` with the upwind and WENO reconstructions); the
   second derivatives of the interior product in every pair of arguments
   through the node (sign and smooth switches, velocity orders 2 and 4,
   against Taylor remainders of its first derivatives, their transposes, the
   declared qualities, the pairs with the form at forms with exterior values,
   and a graph of both arguments); with an epsilon scaled by the domain mean (the WENO3
   and WENO5 presets, Jiang-Shu and Z weights of orders 3 and 5, the smooth
   TENO5 cutoff; 1D-3D, periodic and bounded, both mappings), the chain rule
   through it: the qualities, the first derivative in :math:`\omega` and the
   second derivatives of every pair with :math:`\omega` of each part against
   Taylor remainders and their transposes, and the interior product's exact
   Jacobian in the form and second derivatives in :math:`(X, \alpha)` and
   :math:`(\alpha, \alpha)` (these checks fail with the epsilon held fixed);
   the same derivatives in :math:`\omega` where an output reads several such
   epsilons (1-forms in 2D) and where the rule branches (the MP clip, and MP5
   and PPM next to walls, whose fallback reads the epsilon),
   and the block stencils next to walls that keep it fixed; the same on block, directional and sector stencils
   (WENO3 and WENO5 with Jiang-Shu weights on every stencil; on the
   multi-resolution blocks also the smooth and sharp TENO cutoffs and the
   Barth-Jespersen block limiter; not the Z weights, whose
   :math:`\tau` has kinks that random data put within the steps; 1D to 3D,
   periodic and bounded, forms on
   the primal complex, the sign switch), with the velocity derivative of the
   active side; and
   ``frozen_apply`` of ``linearization()``, ``approximate_jacobian_left()``
   and a pairing adjoint lowered to the node (the same values, derivatives
   in the coefficients, ``Approximate`` keeping them frozen), and of the
   derivative in the velocity of limited products of velocity order 4, whose
   clips read the velocity (face bounds and mixing ratios in 2D: the values
   of the operator and of its transpose, and their derivatives in the
   coefficients against the interior product's second derivatives); and with the
   tanh and algebraic switches the derivative in the side of each node at
   velocities that change sign, at velocity orders 2, 4 and 6 (Taylor
   remainders, transposes, the second derivatives in every pair: the second
   derivative of the switch in the side, the weights in the side and the
   form),
   whose sum with the derivative in the velocity is the interior product's
   exact velocity Jacobian. In 1D–3D, periodic and bounded, both grid
   mappings. With ``FaceBound::Positive`` (pencils, the sign switch, kappa
   1.2, WENO3 and WENO5 with Jiang-Shu weights, velocity orders 2 and 4, on
   a square wave near zero where the positivity limiter and the clip of the
   product correction act): the first and second derivatives of each node in
   every input and pair, the side included (Taylor remainders from steps of
   1e-6, transposes, second-order adjoints), the derivative in the side not
   zero where the clip runs, the interior product's Jacobians and second
   derivatives through the node, and with an offset reference that the bound
   reads its first derivatives in both arguments (not on cut cells). With a
   ``MixingRatio`` (pencils, WENO5 with Jiang-Shu weights, with and without
   the carrier's face bound, velocity orders 2 and 4; 3D at order 4 on two
   grids; not on cut cells; a carrier square wave between 0.2 and 1.2 and a
   ratio square wave between 0.1 and 0.9 with jumps elsewhere, so that the
   carrier's bound and the clip of the face ratio act): the node with the
   carrier as its fifth input against the interior product, the first and
   second derivatives of each node in every input and pair (Taylor
   remainders from steps of 1e-6, 1e-8 in 3D, with a round-off floor of
   1e-9 of the values: the derivatives divide by the carrier's face values;
   transposes, second-order adjoints), the derivative in the carrier not
   zero, the interior product's Jacobians and second derivatives through the
   node, and ``with_carrier()`` in a graph of the three arguments (its value,
   Taylor test in 1D and 2D, against the node's derivatives in 3D,
   ``check_adjoint``). A carrier much closer to zero turns small steps of the
   form into large steps of the ratio, which cross the kinks of the ratio
   interval at every step size. The bounds of 0-forms
   (``FrozenExtrusion.LocalBoundsOfZeroForms``: ``Monotone`` and
   ``SmoothExtrema`` on :math:`i_X df`, ``Monotone`` on densities of both
   signs; pencils, blocks and directional stencils, 1D to 3D, both
   complexes, periodic, bounded and mapped): the same derivatives in every
   input and pair. The face bound, the mixing ratio and both
   together on block stencils (WENO3 and WENO5 with Jiang-Shu weights, 1D
   to 3D; directional and sector stencils with WENO3 in 2D; periodic and
   bounded, forms on the primal complex; velocity orders 2 and 4, 3D at
   order 4 on one periodic grid): the limiter acting, the node (four inputs
   with the face bound alone, five with the carrier) against the interior
   product, the first and second derivatives of each node in every input and
   pair as on pencils, the derivative in the side not zero where the clip
   runs, and the interior product's Jacobians and second derivatives through
   the node. The ratio bounds over the star and the block of a cell
   (``RatioNeighbourhood``) and the volume form as the carrier (four
   inputs): the same checks on pencils (WENO5, the MC limiter), blocks,
   directional and sector stencils, with local, relaxed and smooth-extrema
   bounds (on data whose extrema are widened), 1D to 3D,
   periodic, bounded and on a perturbed periodic map, where the neighbours
   off the axis act.
``test_lie_lowering.cpp``
   ``frozen_apply`` of ``LieDerivative::vector_field_jacobian()`` for
   densities with a velocity and a flux, 0- and 1-forms, momentum with each
   fiber term and vector 0-forms (centered, upwind, WENO5 with a fixed
   epsilon and sharp TENO5; 1D and 2D, upwind in 3D; periodic with both
   mappings, bounded with the twisted one, forms on cut cells skipped), with
   its transpose and pairing adjoint in one graph: the values against the
   operator at the point, the declared quality (exact for the centered
   scheme, piecewise otherwise), Taylor remainders, ``check_adjoint`` and
   ``check_second_derivative`` in every argument (not for the sharp cutoff).
   The composites of a bounded Lie–Poisson bracket (:math:`d P K`, its skew
   part, the gradient fiber with the closed transport), a tracer with a
   mixing ratio whose carrier is a coefficient, and an operator without its
   form's expression staying frozen (``Approximate``).
``test_density_velocity_node.cpp``
   ``DensityWeightedVelocity`` as a node of :math:`(F, \rho)`: its value
   against ``apply()`` (exterior values included), the derivative in
   :math:`\rho` against ``jacobian()``, ``DerivativeQuality::Exact`` at
   orders 1 and 2, Taylor remainders in both arguments, ``check_adjoint`` and
   ``check_second_derivative``, for face densities of order 2 and 4 in 1D–3D,
   both mappings, periodic and bounded grids of every axis layout (the
   irregular ones take the positional weights), with and without exterior
   values; the types refused. ``CurvilinearFaceDensity.NodeDerivativesAreExact``
   in ``test_curvilinear_extrusion.cpp`` does the same on curved maps, and
   ``Contract.DensityVelocityNode`` and ``Contract.LoweredLieLinearizations``
   check the Jacobians of both nodes against the contract.
``test_velocity_derivative.cpp``
   The derivative of the interior product in the vector field under smooth
   upwind switches (``exact_jacobian_left()``: the switch at every target of
   the product correction): Taylor remainders, the matrix-free transpose and
   the assembled matrix against the action, for upwind, WENO5-Z and the MC
   limiter at velocity orders 2, 4 and 6, with and without exterior values
   of the velocity, in 1D–3D, periodic and bounded, both grid mappings; and
   the TRiSK graph nodes ``TriskQ::node()`` (centered, APVM and WENO edge
   values, with both upwindings) and ``MassFluxRatio::node()`` (centered, upwind and WENO depths,
   flux and gradient parts): their values against the operators they wrap,
   the qualities (exact in the potential vorticity and the mass for every
   reconstruction), the derivatives in every input against Taylor remainders
   and their transposes, the exact derivatives against
   ``exact_jacobian_left()`` and ``exact_mass_derivative()``, the
   approximate ones (frozen WENO weights) against ``linearization()`` and
   ``mass_derivative()``, second derivatives, and
   ``check_adjoint`` of a graph, on 2D periodic and bounded grids, both
   mappings.
``test_boundary_nodes.cpp``
   Boundary data as graph nodes: ``with_exterior_values`` feeding an upwind
   Lie derivative (values against the operator applied to a form with the
   data, Jacobian the operator's, contract, and no exact Jacobian when the
   data depend on an argument, which the Lie derivative has no derivative
   in) in 1D–3D; ``with_boundary_values`` and
   ``with_natural_values`` feeding the dual exterior derivative for every
   degree, 1D–3D and both mappings (values, affine structure, contract,
   zero second derivative); ``with_essential_values`` against :math:`P x + (I - P) g` and
   ``set_essential_values`` (block contract of the Jacobian); strong inflow
   as a node against ``impose_inflow`` with its ``diag(1 - m)`` derivative;
   ``boundary_pair`` and ``boundary_inner`` against the boundary pairings in
   2D and 3D with gradient Taylor tests; and a ``NaryOperator`` linear in all
   inputs (structure, second derivatives); type errors throughout.
``test_data_parts.cpp``
   Data parts of tangents and covectors: the Form data algebra
   (``add_data``, ``scale_data``, ``data_dot``, ``clear_data``); the
   transpose of the dual exterior derivative with the data part (dot test
   including natural data and corners); ``with_boundary_values`` with the
   data ``g`` as a leaf (Jacobian sweeps against ``tangent()`` and
   ``adjoint()`` graphs and the linear part, dot test with the covector of
   ``g`` in the boundary space, Taylor remainders in ``g``);
   ``boundary_values`` as its inverse (and as the trace of primal-hosted
   forms), with the dot test of its transpose; directions with
   natural data summed over two paths; ``with_exterior_values`` with the
   data as a leaf; ``with_natural_values`` as an affine node; the
   ``TypeError`` (exact) and frozen data (approximate) when an interior
   product on block stencils next to walls reads data that depend on a leaf; and ``constrained_residual``
   against the residual of ``NonlinearSolver`` (zero at its solution, equal
   at constrained iterates, ``x - g`` off the constraint, adjoint in the
   essential data) with ``essential_data``. Every degree hosted on the dual
   complex, 1D–3D, walls on all axes and walls with a periodic axis, both
   mappings; run on 1, 2 and 4 ranks. The natural data as a leaf through
   the operators that read or write them (sweeps against the ``tangent()``
   and ``adjoint()`` graphs, the dot test with the data parts of the output,
   Taylor in the data): the MGD stars from dual forms (Mass and
   cross-paired), the straight and adjoint cups (results with natural data
   and derived corners), ``TriskQ`` (wall rule, slot coefficients, slot
   fluxes) and ``TriskW`` with open faces; and the derivative and adjoint
   of ``d`` after the forward collocation star, which writes the data that
   ``d`` reads. The exterior values in transport, on grids with walls in 1D
   and 2D, both mappings (tangent and adjoint graphs dual with the data
   parts, the output depending on the data, Taylor remainders): the
   interior product with the inflow data of the form as a leaf (upwind,
   centered, WENO3, WENO5), in the vector field with its natural data and
   exterior values (both orientations of the form), the Lie derivative of
   densities (cut-cell inflow pieces), the frozen extrusion node with every
   input and its data a leaf (value and both transposes, smooth switch),
   the SAT and strong inflow of the skew-symmetric Lie derivative and
   ``impose_inflow``, the Hessian of the interior product in the inflow
   data (second-order Taylor), a reference state, a mixing ratio and a face
   bound (the active branch), the Lie derivatives of the forms of lower
   degree on both complexes (:math:`i_X d` with the trace of the inflow
   data on the cut cells; upwind, WENO5), the bounds of 0-forms with their
   inflow data, and the ``TypeError`` of block stencils next to walls.
``test_multi.cpp``
   Multi-form spaces and block operators: components as zero-copy views of
   the monolithic vector (writes in both directions, cached norms and ghost
   values, assignment into a component, ``global_is`` sub-vectors), index
   sets that partition the vector, space errors; the block operator
   contract for the mixed Hodge Laplacian, its transpose and normal operator
   in 1D–3D, both mappings and orientations, periodic and bounded grids;
   block algebra (products, sums, identity, ``block_diag``, 1x1 operators,
   zero rows); essential conditions on one component of a block diagonal
   system against the single-space result, and nest against monolithic
   elimination of a coupled system; composed operators with several
   outputs (each output against the single-output operator, null blocks,
   blocks against the single-output partials, one forward and one reverse
   sweep against the blocks, a Taylor test, Jacobians following the point,
   approximate WENO Jacobians, ``as_multi_linear`` against the block
   algebra in 1D–3D); ``BilinearOperator::jacobian`` and
   ``approximate_jacobian`` for wedges and interior products; and
   ``LinearOperator`` and ``MultiOperator`` as one kind: an operator on
   forms on one-component multi-forms and as its own only block, a
   one-by-one block operator on forms through an ``OpPtr``, a block
   operator with no single domain, ``MultiOperator::from``, mixed sums and
   products through the ``OpPtr`` algebra, the inverse of a one-by-one
   block operator, and the shape errors.
``test_natural_conditions.cpp``
   Boundary data of the Hodge Laplacian declared on spaces: validation of
   ``with_natural`` and of ``EssentialCondition::codifferential_value``
   (fields that do not fit the complex or the degree, overlapping regions,
   periodic axes); the affine Hodge Laplacian of an expression has the
   assembled ``hodge_laplacian(space)`` as its linear part and the data as
   its constant part (1D–3D, both orientations, with and without
   materials); its codifferential terms match boundary data set by hand on
   the intermediate forms; ``LinearSolver`` writes the declared data into
   the solution; and solutions with nonzero data for all four traces
   converge at the expected rates (second order in :math:`L^2` and max norms
   on the primal complex, :math:`3/2` and 1 for the half cells of the dual
   complex), with and without materials.
``test_natural_load.cpp``
   ``natural_load`` for eight stars: wall integrals of constant forms, exact on
   uniform grids, and the area of a domain with curved walls by Stokes' theorem;
   :math:`(d^T M_{j+1} d + M_j) u = M_j f + \text{load}` for every degree with
   natural data on all or half of the faces, in 1D and 2D on uniform, stretched,
   wavy and curved grids and in 3D up to order 4, with the rates of the largest
   error (first order for 1-forms with the second-order stars in 3D, next to the
   edges of the box); the sum over the faces, twisted forms and refused arguments.
``test_sbp_star.cpp``
   The boundary star, natural data, dual reduction and accuracy of the
   ``Sbp`` variant: boundary :math:`\star\star = \pm 1`, symmetry and
   positivity, assembly against application and :math:`\langle 1, \star
   1\rangle_\partial` equal to the boundary measure (1D–3D, both mappings
   and orientations, both uniform layouts and a mixed grid, orders 4 and
   6), and its ``TypeError`` cases; ``set_boundary_values`` with options
   (the de Rham map for other schemes and in 1D, face totals of a constant
   equal to the de Rham map's, only the faces of the region);
   ``star_reduction`` (the star of the de Rham map for the diagonal star,
   and agreement with it for linear fields for ``Sbp``); and measured rates
   on two grids: primal-hosted 0-form Poisson with Dirichlet and Neumann
   data (above 2.7 at order 4, 3.6 at order 6), the 2D 1-form Hodge
   Laplacian with nonzero essential or natural data on every face (above
   1.8 and 2.6), and dual-hosted 0-form Poisson with ``star_reduction``
   data (above 2.3 and 3.6; below 1.5 with de Rham data). Grids are raised
   to hold the stencil width on every rank. ``sep_form.hpp`` holds the
   separable test fields shared with ``test_natural_conditions.cpp``, and
   ``sbp_solve.hpp`` the Hodge Laplacian solves with boundary data shared
   with ``test_orthogonal_high_order.cpp``.
``test_solvers.cpp``
   Linear problems and solvers: essential conditions hold exactly and the
   equations hold elsewhere (Poisson in 1D–3D, both mappings, assembled and
   matrix-free with a preconditioner operator, a second solve after a
   right-hand side change); natural boundary data at second order; the
   periodic Poisson problem with a constant null space and a transpose null
   space (an inconsistent right-hand side still converges); the mixed
   Poisson problem with ``PCFIELDSPLIT`` and the exact Schur complement
   (one outer iteration, agreement with the eliminated system and with a
   monolithic solve) in 1D–3D and both mappings; identity and diagonal
   problems solved without a ``KSP``; the matrix following a frozen form;
   linear and affine composed operators; divergence and type errors; and
   a block operator passed as an ``OpPtr`` (equal to the ``MultiOpPtr``
   solve) and a one-by-one block operator with a form right-hand side and
   preconditioner (equal to the plain solve), with the shape errors.
``test_end_to_end_gradients.cpp``
   Gradients of small end-to-end problems against central differences of
   the whole solve: the steady problem :math:`-\nabla \cdot (c \nabla u) +
   u^3 = f` (``MaterialHodgeStar`` for the coefficient) in 1D and 2D,
   periodic and bounded, solved by Newton's method with its adjoint from
   ``LinearSolver::solve_transpose`` on the converged Jacobian, with
   controls in the coefficient and (bounded) in the essential data
   (``with_essential_values`` with the data as a leaf); and explicit and
   implicit (backward Euler) time loops of the same equation with adjoint
   sweeps, in the coefficient and the initial state, checked against each
   other (their difference falls by two when the step halves). The implicit
   loop repeats transposed solves after refills of a Kokkos matrix.
``test_eigen_solver.cpp``
   Eigenvalue problems (skipped without SLEPc, except the checks of the
   problems): exact discrete spectra of the 0-form Laplacian
   :math:`(d^T W_1 d, W_0)` with zero boundary values in 1D–3D (twofold and
   threefold eigenvalues completed), on the periodic square (asking for two
   gives the zero mode and all four copies of the next eigenvalue) and with
   free ends in 1D; every pair's residual, :math:`B`-orthonormality and zero
   essential values; the non-symmetric standard problem
   :math:`W_0^{-1} d^T W_1 d` (refused as Hermitian, same spectrum as
   non-Hermitian); complex eigenvalues :math:`\pm i` of
   :math:`[0, G; -G, 0]` with the residual of the complex eigenvector; the
   mixed pencil of 2-forms in 2D (essential flux and periodic) against the
   exact spectrum and the primal pencil, with the flux part of the mixed
   eigenvectors; a target inside the spectrum; a symmetric matrix with entries at
   round-off size on one side of the diagonal only passes the symmetry check, a
   row scaled by :math:`1 + 10^{-6}` does not; and the errors (non-square
   :math:`A`, :math:`B` on other spaces or all null, more pairs than values).
   Nonlinear problems and solvers: Newton for :math:`-\Delta u + u^3 = f`
   with essential conditions converges quadratically (residual history) in
   the exact, matrix-free exact and finite-difference modes, 1D–3D, both
   mappings, with the prescribed values held exactly; a backward Euler step
   of WENO5 advection, where Jacobian-free Newton–Krylov needs fewer
   iterations than Picard and both reach the same solution; implicit
   midpoint advection through a shifted linear operator, equal to the
   linear step to round-off and energy conserving; natural boundary data
   at second order and equal to the linear solve; a coupled two-component
   system with ``PCFIELDSPLIT``; null spaces; a diagonal shift operator
   with a fixed preconditioner operator in three modes; divergence and
   type errors; Newton with ``JacobianMode::Piecewise`` on backward Euler
   steps of WENO5-Z and limited advection in 1D and 2D (the Picard solution,
   fewer steps than Picard for WENO5-Z, a direct solve whose Jacobian
   changes its sparsity between steps taking the GMRES steps, the refusal of
   WENO-JS with the MP clip on blocks next to walls, whose domain-mean
   epsilon is held fixed); and refills that change a matrix's
   sparsity (flipped upwind sides): products equal to fresh assemblies, for
   AIJ and Kokkos matrices, and repeated direct linear solves (redundant LU)
   that stay exact.
``test_operators.cpp``
   Composite operators (codifferential, Hodge Laplacian, sums, transposes,
   the boundary projection) against their assembled matrices and
   transposes, Krylov inverses, and
   results that do not depend on the MPI decomposition. The positions that
   the stencil kernels write in the owned part of a global vector
   (``OwnedLayout``) against DMStag's local-to-global mapping, for every
   degree, orientation and fiber rank on periodic and bounded grids; and
   composites that were applied before (with natural data and exterior
   values on their arguments) against new ones: the temporaries they keep
   carry nothing from one application to the next.
``test_convergence.cpp``
   Acceptance tests for the linear operators: second-order consistency of the Hodge
   Laplacian for every degree in 1D–3D on both mappings, and second-order
   convergence of Poisson solves with essential conditions (primal) and
   extended dual boundary cells (dual), and of Hodge Laplacian solves for
   primal-hosted :math:`k`-forms, :math:`k \ge 1`, with essential conditions
   on every face or on the low faces. Rates are printed in the log.

``test_limiter.cpp``
   Bound-preserving limiters of the extrusion interior product: option
   checks and scheme names; positivity of densities and the ratio bounds of
   a mixing-ratio transport (local, global and relaxed) over SSPRK3 runs of
   a near-vacuum step in 1D and 2D, against plain WENO5, which breaks them;
   exact transport of a uniform ratio; the frozen linearizations in the
   form and the vector field against ``apply``, their assembled matrices and
   their adjoints (1D–3D, velocity order 4 in 2D and 3D); on smooth data,
   that global, relaxed or smooth-extrema ratio bounds leave the
   reconstruction unchanged while local bounds clip it, and that an unclipped mixing ratio gives the
   form's own reconstruction (velocity orders 2, 4, 6); and the bounds with
   the limited product correction of velocity orders 4 and 6 in 2D and 3D.

``test_interior.cpp``
   The extrusion interior product: convergence for every reconstruction
   (rates 2, 1, 3 and 5 for centered, upwind, WENO3 and WENO5 with a constant
   field, and 3 and 5 for WENO with a varying field and velocity order 6),
   twisted flux and straight vector 0-form fields, both mappings, rejection
   of every other vector field type, the exact pairing
   adjoint, fixed-argument operators against ``apply``, cached matrices that
   follow a changed frozen form, WENO linearizations, the upwind product as
   a linear operator that follows the sign of :math:`X`, and Lie
   derivatives: :math:`d L_X = L_X d` exactly for every reconstruction,
   ``LieDerivative`` against ``lie_derivative`` for centered and upwind, the
   WENO Picard Jacobian (reproduces :math:`L_X \alpha`, follows changes of
   :math:`\alpha`, ``apply``, ``assemble`` and ``shell`` agree, exact pairing
   adjoint), and rates on 0-forms (1 for upwind, 2 for the others). The
   identities run on periodic grids and on bounded grids with every axis
   layout (``test::grid_kinds``; the shifted layouts get at least 6 cells).
``test_inflow.cpp``
   Exterior values (inflow data) on open grids: the de Rham map outside the
   domain (cells beyond, outer halves of cut dual cells, boundary planes),
   copies and clearing; the interior product with exterior values of
   :math:`X` and :math:`\alpha` converging as on periodic grids; the Lie
   derivative of a form entering and leaving the box consistent up to the
   boundary for every reconstruction, and not without the data; affinity
   (the linear operator and the Jacobian are the linear part); dual-hosted
   forms closed by boundary fluxes (rates for every reconstruction, the
   Jacobian is the linear part, the densities telescope to the boundary
   flux, and operators and Jacobians that follow the form when it gets
   inflow data and the velocity when it changes); narrow stencils
   rejected. The rates are checked on every axis
   layout, with the thresholds of the cells that are irregular at the wall
   on each (half dual cells, :math:`3h/2` primal cells, or the moved
   vertices of the shifted layouts).
``test_lie_bundles.cpp``
   Bundle-valued Lie derivatives: trivial bundles match the scalar
   :math:`L_X` per component for every reconstruction, :math:`L_X Y = [X, Y]`
   exactly for affine :math:`X`, :math:`L_X\, df = d L_X f` at second order
   on covector-valued 0-forms, Jacobians and the linear operator agree on
   tangent and cotangent bundles, and the velocity gradient is exact for
   affine fields (on bounded grids with every layout) and second order for
   smooth ones. The fiber term of ``gradient_order = 4`` converges at order 4
   against exact integrals (periodic and mapped grids, every degree; 2.5 or
   more in the mean square with walls), with exact derivatives, and refuses
   grids that are too small and fluxes on mapped grids.
``test_wedge.cpp``
   The cup product: exact Leibniz rule, associativity of the plain variant,
   graded commutativity of the symmetrized one, convergence rates (1 and 2),
   fiber products, fixed-argument assembly, and an exact bilinear Taylor
   remainder.
``test_adjoint_cup.cpp``
   Products of straight and twisted forms (``AdjointCup``) on periodic, box
   and channel grids in 1D–3D with both mappings: the Frobenius identity with
   the cup, graded commutativity of the twisted-first product (boundary data
   included), the exact Leibniz rule with random boundary data on the
   arguments (boundary data of derivatives from the boundary derivative),
   associativity of the plain variant with the plain cup, convergence rates
   for every degree pair in 2D, fixed-argument assembly, the
   ``BoundaryValues`` policy and validation (the plain variant throws on grids
   with walls). Also the Leibniz rule of the cup
   product on the dual complex with its trace boundary values, on every
   bounded layout in 2D and 3D with random boundary data (box edges and
   vertices included).
``test_whitney_cup.cpp``
   Products of two twisted forms (``WhitneyCup``) on periodic, box and
   channel grids in 1D–3D with both mappings: the exact Leibniz rule with
   random boundary data on the arguments (also on every bounded layout in 2D
   and 3D), graded commutativity (boundary data included), the Frobenius
   identity, the cochain map :math:`\tilde x \mapsto \tilde 1 \wedge \tilde x`
   (commutes with d; the TRiSK R and C-grid average weights in 2D),
   convergence rates for every degree pair in 2D, fixed-argument assembly,
   the ``BoundaryValues`` policy and validation.
``test_weighted_mass.cpp``
   Mass matrices with a weight at every vertex (``WeightedMass``) for every
   star, on uniform and wavy grids, periodic and with walls, in 1D–3D: the
   weight 1 gives the star's mass matrix, symmetry, a density that is the
   transpose in the weight, sums to the mass matrix and is nonnegative,
   materials and twisted forms, the operator contract, tangent and adjoint
   sweeps in a graph against central differences, second-order convergence to
   the weighted integral, and the grids and stars it refuses.
``test_trisk.cpp``
   TRiSK operators in 2D with both mappings, on periodic grids, box and
   channel grids with every wall layout, a stretched box, a perturbed
   periodic map and an annulus sector: R keeps mass and (metric weights)
   spreads cell areas to cell areas, metric and combinatorial R agree with
   dual vertices at the cell centres, PV compatibility
   :math:`d_S W \tilde F = R\, d_T \tilde F` and antisymmetry of W,
   combinatorial R and W against :math:`\tilde 1 \wedge` of
   ``WhitneyCup``, combinatorial Phi against ``AdjointCup``, Phi integrating
   to the pairing, the kinetic energy (non-negative, its sum, exact
   Jacobian), the mass flux as the derivative of the kinetic energy for the
   diagonal and Galerkin stars, constant depths, the PV helper and
   validation, for the combinatorial, metric and blended Phi.
   ``TriskHalfCellFlux``: with P the correction in the half cells, P\ :sup:`†` W P is exact
   for flows along a wall that are uniform or, on uniform cells, linear in
   the distance from it (W is off by half in the rows beside it),
   antisymmetric, has the vorticity tendency of W P (that of W but for four
   cells at the wall), and P keeps fluxes without divergence and the total
   mass.
``test_trisk_q.cpp``
   The TRiSK PV flux Q on the same grids (stencil width 3): every scheme,
   wall rule and edge reconstruction gives :math:`Q(1) = W` and keeps
   constant edge values, the energy-conserving coefficients are
   antisymmetric in the pairing (the accurate ones are not), the total
   circulation with ``straight_on_primal`` walls is exact under the
   boundary-data rule (constant data per wall loop) and the loop mean, and
   not under the plain coefficients; centred and APVM edge values are exact
   for linear data and a uniform flow, centred ones of order 4 and 6 have
   these rates on a periodic grid, stay linear and antisymmetric with walls,
   WENO3 / WENO5 edge values converge at order 2 / 5 (max norm) with either upwinding, and on cells whose widths
   vary by a factor of 2.2, as do the centered ones of order 4 and 6; the line formula reproduces polynomials on
   random widths and a point value at its end; the smooth upwinding has
   its weights (cosine of the flow direction, whatever the scale of the
   velocity) and does not react to round-off across the flow, fix_left, fix_right and linearization agree
   with the action (also after the fixed form changes), the velocity
   derivative (APVM, WENO with the smooth upwinding) against finite
   differences, and validation.
``test_trisk_closure.cpp``
   The upwinded mass flux, the ``twisted_on_primal`` wall closure and the
   shallow water equations built from the TRiSK operators, on the grids of
   ``test_trisk_q.cpp``: the centred ratio is 1 and every rule keeps a
   uniform density, upwind takes the density the flux comes from (three
   density levels, both flow directions), the ratio converges to 1 at order
   1 (upwind) / 2 (WENO), the straight ratio is its pairing adjoint, the
   assembled diagonal matches, the mass derivative agrees with its
   transpose and with finite differences (upwind); the shallow water
   tendencies conserve energy and mass for every wall rule and depth
   reconstruction, keep the total circulation (not under the plain wall
   rule) and the wall-crossing velocities at zero, and keep
   :math:`\tilde q = 1` (``d u_t = R h_t`` on half and quarter cells); the
   closure's wall Bernoulli values cancel :math:`Q\tilde F + dB` on the
   wall-crossing edges only, and validation.
``test_trisk_bounds.cpp``
   The bounds of the edge thickness and the edge potential vorticity, on the
   grids of ``test_trisk_q.cpp`` with random data and at the largest time step
   of each bound: the thickness stays nonnegative, dry cells included, and in its
   local bounds when the volume flux has no divergence; the potential
   vorticity of ``QScheme::Accurate`` stays in its local bounds for every
   edge reconstruction. Each test also checks that the step leaves the
   bounds without the limiter. Smooth data are left alone, Q stays
   antisymmetric and linear in the flux, constants give W; the derivatives
   of the active branch pass Taylor and transpose tests, and validation.
   ``test_trisk_closure.cpp`` checks energy and mass with the bounds,
   ``test_contract.cpp`` the nodes and ``test_kernels.cpp`` the generated kernels.
``test_trisk_open.cpp``
   Open boundaries with ``twisted_on_primal`` on a channel open at both
   ends, a box open on one face, a box with an open corner, a box open
   everywhere, a periodic channel open at both ends and a stretched box
   with an open corner: W and Q are antisymmetric on interior and open
   edges together; the shallow water tendencies change mass, energy and
   total circulation only by the boundary fluxes (Bernoulli port data and
   PV flux of the open edges; linear PV on uniform boxes, constant PV and
   inflow data elsewhere), keep :math:`\tilde q = 1` with inflow data 1,
   and the radiation condition makes the available energy decrease by
   exactly :math:`\sum (F^{out})^2/\lambda`; validation (labels, periodic
   faces, bad gravity or depth, kept open data). ``TriskOpenStraight``
   does the same for ``straight_on_primal`` with the slot fluxes of
   ``TriskOpenBoundary``: W keeps PV compatibility with the slot fluxes
   (and is the closed W without them), ``Q(1) = W`` also through
   ``fix_left`` and ``fix_right``, mass, energy and total circulation
   (loop mean) change exactly by ``outward_flux``, ``energy_flux`` and
   ``pv_flux``, :math:`\tilde q = 1` stays 1, the radiation fluxes
   dissipate the available energy with inflow PV from ``set_open_pv``,
   uniform flows through and along the faces are exact on every edge, with
   ``TriskHalfCellFlux`` and the slots of ``slot_flux_node`` from boundary
   forms, corners included, and validation. ``TriskClosureNodes`` checks the closures as graph
   nodes on the same grids (closed boxes, open faces and corners, both
   mappings): their values and data match the closure functions, their
   derivatives match central differences in the owned values and the data
   of every input, their transposes pass the dot-product test with data
   parts, their second derivatives (and transposes) match differences of
   the first, and the shallow water graphs built on them
   (the circulation tendency on ``d0(B_r) + QF``, whose value carries the
   wall data, the open PV and
   radiation flux feeding ``-dT1`` and Q) pass a tangent/adjoint test that
   pairs the data parts,
   and the matrices of the first graph match its action (what d reads of the walls' data included).
``test_trisk_kinetic.cpp``
   The TRiSK kinetic energies against the Hollingsworth instability, on
   periodic, box, channel and stretched grids and a perturbed periodic map
   (Galerkin star there), both mappings: the blended energy is linear in
   its blend (1 gives the combinatorial one), a uniform flow on a uniform
   grid has :math:`K = \tfrac12 |U|^2 |c|` for every scheme, the
   Hollingsworth cross average runs across the flow (a mode
   :math:`\cos(2\pi y / 4\Delta)\,dx` keeps :math:`1-\beta` of its energy)
   and its energy norm has the symbol :math:`1-\beta+\beta\cos^2 k\Delta`,
   Custom is the weighted sum of mapped energies; every scheme is
   non-negative and quadratic with an exact Jacobian and transpose, its
   mass flux is the derivative of the kinetic energy (diagonal and Galerkin
   stars) with consistent fixed-argument transposes, a constant depth
   gives :math:`h_0 \star u` for a uniform flow, and validation. The linear
   stability check is in ``python/tests/test_declib.py``
   (``test_trisk_hollingsworth_stability``: dense Jacobian of the
   linearized height-coordinate equations; the combinatorial energy grows,
   cross weight 1/4 is neutral to round-off, HKRB's 1/3 and the blended
   energy only slow the growth).
``test_boundary.cpp``
   Natural boundary data: Stokes with boundary terms on every dual cell in
   1D–3D, independent faces, copies and ghost exchanges, the boundary lift,
   and second-order Poisson solves with inhomogeneous dual Dirichlet data.
``test_nonlinear.cpp``
   Newton for a C++ ``NonlinearOperator`` through ``NonlinearProblem``,
   backward Euler steps that change the problem's right-hand side and
   coefficients between solves (and a new step size, which rebuilds the
   Jacobian), the problem's Jacobian and type checks (shift operators,
   preconditioner spaces), a Taylor test of the Jacobian, and functional
   gradients. Operators on forms and multi-forms: operators on forms
   acting on one-component multi-forms (and a multi-form problem built from
   one), operators from functions on forms (with and without a Jacobian, and
   as a linear problem), one-component multi-form operators acting on forms,
   an operator that overrides no action (an error, not a recursion);
   operators from functions on multi-forms: Newton with the exact Jacobian
   in 1D–3D (the same iterations as the composed operator), Jacobian-free
   Newton–Krylov preconditioned with a Picard operator and with no
   linearization (``PCNONE``), a shifted stage equation, linear problems
   from linear and affine maps, Taylor remainders (second order for the
   derivative, first for Picard), and the type errors. The safeguarded
   Anderson iteration: a slowly contracting fixed-point map in 1D–3D that
   200 plain steps do not solve and Anderson(5) does, uniform weights that
   change nothing, a step check that rejects every mix (the plain iterates
   exactly, each rejection counted), a bounding check, the final plain step,
   and invalid options.
``test_advection.cpp``
   Acceptance tests for the bilinear operators: the split advection operator is skew in the
   energy inner product, implicit midpoint conserves energy to round-off on
   both mappings, periodic and bounded, in 2D and 3D, translation converges
   at second order, and WENO5 advects a step without oscillations.

``test_proxy.cpp``
   Proxy reconstruction: the range (a 0-form at cell centers or vertices,
   with the right fiber rank), rejected readings, exact values for constant
   fields everywhere (1D–3D, every degree and reading, both orientations,
   periodic and bounded, scalar and rank-2 fibers), second-order
   convergence on periodic grids and at least first order with boundaries
   (every layout), exact cell values for multilinear fields with boundaries
   (every layout), and ``apply``, ``assemble``, ``reconstruct_proxy`` and the transpose
   agreeing. The ``MgdProxy`` tests cover orders 4 and 6 (MGD basis):
   polynomials of degree ``order - 2`` reproduced exactly on every bounded
   layout (1D to 3D, every degree, cells and vertices), the convergence
   rates (the full order on periodic grids, :math:`p + 1` for 0-forms and
   :math:`p` otherwise next to walls), assembly and transpose, and the
   ``TypeError`` cases.
``test_checkpoint.cpp``
   ``CheckpointFile`` (skipped when DecLib++ is built without HDF5): the
   stratum DMDAs against ``DMStagVecSplitToDMDA`` (same layout and values,
   the repeated periodic plane aside) and the copy back; saved
   decompositions through ``Topology::Options::ownership``; bit-for-bit
   round trips of every form type (1D–3D, all degrees, both orientations
   and mappings, scalar and rank-2 fibers, periodic and bounded); files
   written on all ranks loaded on one and the other way round; time series
   with ``begin_step``, append mode, ``load_at_time``, negative steps and
   ``truncate``; boundary spaces and natural boundary data; proxies saved
   per step and the XDMF file; round trips of the uniform dual and shifted
   layouts (a mesh with other layouts is a different mesh) and their
   rectilinear XDMF meshes, and a separable map's vertex planes and
   rectilinear XDMF mesh; and the errors for mismatched types, meshes,
   names and steps.

``interior_convergence.cpp``
   Not a test: ``build/tests/declib_interior_convergence`` prints the error
   and rate of :math:`i_X \alpha` and :math:`L_X \alpha` for every
   dimension, degree, vector representation, reconstruction and velocity
   order. Arguments select the dimensions, mapping, grids, the
   reconstructions (a comma-separated list of specs from
   ``tests/recon_spec.hpp``: ``centered``, ``upwind``, ``weno3``,
   ``weno5`` or ``weno:<order>:<weights>``, each optionally with
   ``@<eps>``), the WENO :math:`\epsilon` coefficient, the grid kind (periodic, or an open box
   with inflow data and one of the four axis layouts),
   anisotropic box lengths, the geometry (rectilinear, the perturbed
   periodic map as an analytic or a degree-1, 2 or 3 polynomial geometry,
   or the polar annulus with inflow data) and the stencil (pencil or
   block).

``extrusion_study.cpp``
   Not a test: ``build/tests/declib_extrusion_study`` compares
   reconstructions on 1D periodic grids, with its own SSP-RK3 loop:
   face-value errors and rates at critical points (Henrick, Aslam and
   Powers), the approximate dispersion relation (Pirozzoli), and the
   Jiang–Shu combination (L1 and max errors, over- and undershoot, total
   variation increase, profiles), 2D and 3D transport, curvilinear grids,
   implicit time stepping, and the cost of one application and of the
   Jacobians (mode ``cost``). ``tools/studies/extrusion-reconstructions/``
   holds the scripts that run it with ``declib_interior_convergence`` on an
   optimized build, the results, the figures and ``FINDINGS.md``;
   ``tools/studies/local-bounds/`` the same for the bounds of a density or a
   ratio, and of a 0-form (spec tokens ``vol``, ``star``, ``smooth``,
   ``zero``, ``mono``, ``peaks`` and others, listed at the top of the file;
   mode ``smooth`` for the rates on smooth data), with ``trisk_bounds.py`` for the
   edge values of the TRiSK operators.

``well_balanced_study.cpp``
   Not a test: ``build/tests/declib_well_balanced_study`` runs shallow water
   in the velocity form over a bump, a step and a rough bottom (1D and 2D,
   its own SSP-RK3 loop) with every reconstruction, without and with a
   reference state: lakes at rest from centre values and from the de Rham
   map, smooth and top-hat pulses against a fine grid, and the cost of the
   reference; thermal shallow water (GEMINA-DEC's lakes in a 1D velocity form
   and in the 2D collocated Lie–Poisson form, a surface pulse) and
   hydrostatic columns of an ideal gas, with the plain scheme, a mixing
   ratio, and ratio references with centered and secant faces; and linear
   transport of a smooth density over a stored reference with centered
   reference faces of order 2, 4 and 6 against the exact solution.
   ``tools/studies/well-balanced-weno/`` holds the scripts, the results and
   ``FINDINGS.md``.

``package/``
   Not GoogleTest: the CTest tests ``declib_package_install`` and
   ``declib_package_build`` run ``package/run_consumer.cmake``, which
   configures, builds and runs ``examples/quickstart.cpp`` as a separate
   CMake project that calls ``find_package(DecLib)``, once against a copy
   installed with ``cmake --install`` and once against the build tree. It
   clears ``PKG_CONFIG_PATH`` and ``Kokkos_DIR`` first, so the package
   configuration must find PETSc and Kokkos on its own. The project also
   embeds a kernel header of its own (``declib_embed_kernel_headers()``) and
   builds a ``KernelFunction`` from it.
   ``declib_package_kernels`` runs ``package/kernels/run_kernels.cmake``:
   it builds ``package/kernels`` against the build tree, runs it with a
   compiler that always fails and ``DECLIB_KERNEL_COLLECT`` (the operator
   evaluates node by node and collects its kernels, and so do d and the
   star, which run statements of their own), adds the collected
   sources with ``declib_add_kernels()``, builds again and runs with the
   failing compiler and an empty cache: the kernels must come linked, with
   nothing compiled, and agree with node-by-node evaluation. One of its nodes
   calls a function of the program, whose code the kernels contain. Run them
   alone with
   ``ctest -L package``.

Python tests
------------

CTest runs the pytest suite twice. ``python_tests`` runs it on four
pytest-xdist workers (``-n 4``; serially when ``pytest-xdist`` is not
installed at configure time). ``python_tests_np4`` runs it under
``mpiexec -n 4``: every test runs on every rank, collectively, so the
bindings are tested on distributed forms. Every test passes on any number
of ranks; none is skipped in parallel. ``python/tests/conftest.py`` makes
rank 0 the reporter (another rank prints only its own failures, prefixed
with its rank) and gives every rank the same ``tmp_path`` (for collective
HDF5 files). Run it locally with ``mpiexec -n 4 python -m pytest python/tests``.

A test that runs on several ranks follows a few rules, with helpers in
``python/tests/parallel.py``:

- compare whole vectors and matrices, not a rank's own part:
  ``gather(form)`` returns the whole vector and ``dense(mat)`` the whole
  matrix on every rank (or use collective ``Vec`` operations such as
  ``dot``, ``norm`` and ``pointwiseMult``); data built from positions uses
  ``owned_range(form)``, and ``add_at(vec, i, value)`` changes one global
  entry collectively;
- every rank must reach the same assertions: an assertion that fails on
  one rank only leaves the others waiting in the next collective call;
- grids need at least one stencil width of cells per rank on four ranks
  (1D: four widths; 2D and 3D: two widths on two of the axes). Checks of
  tiny grids or of errors use ``serial_topology(...)``, a grid on
  ``PETSc.COMM_SELF``;
- one rank edits a shared file (``if RANK == 0:`` then ``COMM.barrier()``);
- the global ``DMStag`` ordering depends on the partition: compare
  arrays in natural order through a checkpoint file and
  :mod:`declib.post`, as ``test_post_mapped_meshes`` does;
- random data from ``random_form`` differs with the number of ranks; a
  test whose thresholds depend on the data (iteration counts) builds it
  from positions with ``from_function`` instead.

``python/tests/test_declib.py`` covers the same invariants through the
Python interface, plus petsc4py interop and a Poisson solve with
``petsc4py.PETSc.KSP``. Its checkpoint tests (round trips, time series,
append and truncate) are skipped without HDF5; the file layout test also
needs ``h5py`` and is skipped without it. For mapped geometries it checks
the bindings of :class:`~declib.geometry.AnalyticGeometry`,
:class:`~declib.geometry.PolynomialGeometry` (from nodes and from a map,
reference nodes, both placements, Stokes on an annulus across its seam) and
:func:`~declib.geometry.VertexGeometry`, checkpoint reloads with and
without the map, Piola proxies of constant fields, and
``test_post_mapped_meshes``: :mod:`declib.post` reads a polynomial and an
analytic mesh, its NumPy map and Jacobian equal the library's (across the
seam and beyond the walls), measures tile the annulus, ``post.proxy`` equals
the C++ ``ProxyReconstruction`` on the curved grid, and the 2D plots draw it.
``test_sbp_hodge_star`` checks the ``SBP`` high-order variant through the
bindings: :math:`\star\star = \pm 1`, ``HodgeStar.is_sparse``, the adjoint
codifferential, and the ``TypeError`` cases;
``test_sbp_boundary_star_and_data`` its boundary star (symmetric, assembled,
:math:`\star\star = \pm 1`, the perimeter), ``star_reduction`` and
``set_boundary_values`` with a scheme.

``python/tests/test_contract.py`` checks the capability contract through the
Python interface (transposes, ``assemble_transpose``, ``assemble_into``,
pairing adjoints, ``is_identity``, the Jacobian products of the Lie
derivative and of a Python subclass of ``NonlinearOperator``, pointwise
Jacobians, diagonal operators, and
``copy_boundary_values_from``).

``python/tests/test_composed.py`` checks expressions and composed operators
through the Python interface: application, structure, ``as_linear`` against
``lie_derivative``, ``as_bilinear`` and partial derivatives with one reverse
sweep, exact and approximate Jacobians (Taylor tests, ``check_jacobian``),
frozen nodes, and Lie derivatives, Python callables and Python subclasses of
``LinearOperator`` and ``NonlinearOperator`` as nodes, and compiled
evaluation (``evaluation="compiled"``) against node-by-node evaluation with
``explain()`` (this also checks that generated kernels load into the Python
process, that d, the star and the wedge built in Python are lowered, the
``row_tile`` option, the ``schedule`` option (the cost model's choice for
:math:`e^u` in :math:`\Delta e^u`, buffered or materialized, the chain
inlined on request, a value materialized or buffered on request, unknown
schedules and expressions outside the graph refused), the
collection of kernels for linking, the compiled
derivative operators and Jacobian products, the transpose of d on a
dual-hosted form at walls with its data part, the adjoint cup of a
twisted and a straight form at walls, whose natural data follow those of
its twisted argument, the generated assembly of a
Jacobian and its transpose against the node-by-node matrices, the
gradient and Hessian action of a compiled functional, and the limited,
bounded, mixing-ratio, reference-state and block extrusions, the
limiters on blocks, the frozen extrusion node, the Lie derivatives
(also with the adjoint fiber term, and the skew form) and the extrusion at
walls with exterior values, with their tangents, the TRiSK PV flux
with WENO edge values and the mass flux ratio with WENO depths, with
their tangent and adjoint operators, and the sparse Galerkin, discrete
geometric, metric-averaged and MGD stars with their adjoint graph, and the
collocation stars at walls, which run as chains of kernels, with theirs).

``python/tests/test_differentiability.py`` checks derivative qualities of
graphs, pointwise maps, functionals, interior products and Lie
derivatives, the frozen extrusion node (value, derivative in the form,
the two transposes), the ``Piecewise`` kind (Taylor test, Jacobians as nodes,
``check_adjoint``), the derivative operators with ``check_adjoint`` and
``check_second_derivative``, second derivatives of pointwise nodes, of
Python ``NonlinearOperator`` subclasses and of Python ``NaryOperator``
nodes (with their own and with the default second derivatives), the
TRiSK graph nodes (and Taylor tests of the exact WENO derivatives in the
potential vorticity and the mass), the TRiSK closure nodes (values against
the closure functions, ``check_adjoint`` of graphs built on them), and Hessian actions with Riesz
representatives through the Python interface.

``python/tests/test_skew.py`` checks :class:`~declib.operators.SkewLieDerivative`
through the Python interface: on periodic grids it is
:math:`\tfrac12 (A - M^{-1} A^\dagger M)` for every degree in 1D–3D and an
:class:`~declib.composed.Expr` node equal to its linear part; on open boxes
the boundary form sums to zero with the extreme values :math:`\pm |X|
h^{n-1}`, the energy rate of ``SAT`` is ``boundary_energy_rate`` to
round-off for a constant and a rotating velocity, and the strong condition
holds the inflow vertices at the data (in place and as the
:func:`~declib.composed.impose_inflow` node). It also checks
:func:`~declib.composed.frozen_apply`: the node follows its coefficients
and forms written outside the graph, has no exact derivative in them, and
lowers the linearization of an interior product to the same values.

``python/tests/test_data_leaves.py`` mirrors the C++ ``DataParts`` tests:
natural data as a leaf (``with_boundary_values``) of the sparse MGD stars,
the cross-paired collocation star followed by d, the straight and adjoint
cups in 2D and 3D and the TRiSK ``Q`` and ``W`` (walls and open faces), and
inflow data as a leaf (``with_exterior_values``) of the interior product
(upwind, centered, WENO5), the Lie derivative of densities and
``SkewLieDerivative`` with ``SAT`` and strong inflow. Each check compares the
tangent and adjoint graphs with the data parts, requires the output to read
the data, and runs a Taylor test; a mixing ratio, whose derivative does not
reach the inflow data, is refused.

``python/tests/test_lie_lowering.py`` checks ``frozen_apply`` of
``LieDerivative.vector_field_jacobian`` (both fibers, periodic and bounded:
values, the piecewise quality, ``check_adjoint`` and
``check_second_derivative``), an operator that stays frozen, and
``DensityWeightedVelocity`` applied to expressions (orders 2 and 4: values,
exact qualities, ``check_adjoint`` and ``check_second_derivative``).

``python/tests/test_composed_functional.py`` checks scalar expressions and
composed functionals through the Python interface: the leaves against the
pairings, Taylor tests and the gradient of :math:`\tfrac12 (u, u)`,
covectors, several arguments on multi-forms, constants, type errors, and
parameters kept alive by the functional; tangent and adjoint graphs
against the sweeps; gradient and covector expressions; scalars scaling
forms.

``python/tests/test_limiter.py`` checks the bound-preserving limiters
through the Python interface: scheme names and option errors, forward Euler
steps that keep positivity and the ratio bounds for every ``RatioBounds``,
exact transport of a uniform ratio, and the contract of the frozen
linearization and of the mixing-ratio Lie derivative; with ``volume=True``
the range of the neighbours kept in 1D and 2D for every
``RatioNeighbourhood``, smooth extrema left alone by
``RatioBounds.SMOOTH_EXTREMA`` and clipped by the strict bounds, a uniform
density steady, the derivative of the
active branch against finite differences, and the option errors; and for
0-forms with ``FaceBound.MONOTONE`` and ``FaceBound.SMOOTH_EXTREMA`` the
range kept, extrema clipped by the first only, the derivatives in the form
and the flux, and a graph with no opaque step.

``python/tests/test_well_balanced.py`` checks reference states through the
Python interface: the offset family is exact for upwind, WENO3 and WENO5,
linearization plus ``linearization_lift`` equals the action, the Lie
derivative at the reference is the centered one, its Jacobian is affine or
keeps the nonlinear contract, and the construction errors; ratio references
(the ratio family, supplied faces equal to centered ones, the Lie
derivative) and supplied offset faces; centered reconstructions of order
4 and 6 (names, stencil widths, contract, rates) and reference faces of
order 4 and 6.

``python/tests/test_exact_jacobians.py`` checks the exact Jacobians through
the Python interface: ``is_differentiable_in_form`` of the schemes,
``derivative_in_form`` against extrapolated central differences in 1D and
2D, periodic and bounded, on pencils and the three block stencils, its
difference from the Picard linearization, the errors (face bounds) and the
active-branch derivative of the limited blocks, and the contract (with the Taylor test) of Lie derivatives with
fixed-epsilon WENO5, whose ``approximate_jacobian`` stays Picard.

``python/tests/test_multi.py`` checks multi-form spaces, multi-forms and
block operators through the Python interface: component views and
assignment, the block operator contract (shell, ``MATNEST`` and monolithic
assembly, transposes, pairing adjoint) in 1D–3D, block algebra,
``block_diag`` and ``identity``, essential conditions on a mixed system,
composed operators with several outputs (blocks, sweeps, Taylor test,
``as_multi_linear``), bilinear Jacobians, ``LinearOperator`` and
``MultiOperator`` as one kind (operators on forms on one-component
multi-forms, one-by-one block operators on forms, mixed sums and products,
blocks and inverses of one-by-one block operators, shape errors) and
problems that take either kind with a form or a multi-form right-hand side.

``python/tests/test_eigen.py`` checks ``EigenProblem`` and ``EigenSolver``
(skipped without SLEPc): the pencil :math:`(\star_0 \Delta, \star_0)` and the
standard non-Hermitian problem :math:`\Delta` on the periodic square give the
exact lowest eigenvalues with all copies, complex eigenvalues come back as
complex numbers with both parts of the eigenvector, and mixed pencils and
errors are detected.

``python/tests/test_solvers.py`` checks linear problems and solvers through
the Python interface: Poisson with essential conditions at second order, the
periodic Poisson problem with null spaces, ``NullSpace`` errors, identity and
diagonal problems without a ``KSP``, the mixed Poisson field split with the
exact Schur complement, a Python ``LinearOperator`` solved matrix-free, an
affine composed operator and divergence reporting; and nonlinear problems:
Newton with a Python ``NonlinearOperator`` and backward Euler steps, a
composed problem with essential conditions in every Jacobian mode, WENO5
advection (Jacobian-free Newton–Krylov against Picard, and Newton with the
``"piecewise"`` mode for WENO5-Z), a coupled block
system with a field split, and divergence reporting; and
``NonlinearOperator.from_functions`` on multi-forms (exact Jacobian, Picard
preconditioner, no linearization with ``PCNONE``) and on forms, and an
affine one as a linear problem.

``python/tests/test_pointwise.py`` checks the pointwise functions, the
``Form`` arithmetic operators, Jacobians (Taylor test, central differences
for binary operations), Python callables evaluated on the host,
``diagonal`` and the type errors through the Python interface.

``python/tests/test_valuewise.py`` checks the value-wise functions on every
degree, value-wise maps and their Jacobians, graphs of value-wise nodes
(with floats and forms mixed in), ``layout_identity``, ``fiber_map`` and
``transpose_left``/``transpose_right`` through the Python interface.

``python/tests/test_material.py`` checks the material star, the weighted
operators and coefficients read from checkpoints through the Python
interface.

``python/tests/test_global_space.py`` checks ``GlobalSpace`` forms,
``component()`` and the derivatives of graphs and functionals in the numbers
through the Python interface.

``python/tests/test_material_star.py`` checks ``MaterialHodgeStar`` and
``material_mass`` against the material star, their derivatives against the
contract and in graphs, and tensor coefficients and refusals through the
Python interface.

``python/tests/test_stencil_operator.py`` checks ``StencilOperator`` and
the decorator ``stencil_operator`` from Python: d as a stencil against
``ExteriorDerivative`` (host and compiled), a nonlinear operator with a
coefficient (derivatives against the contract, adjoint and second
derivatives in a graph, the node's second derivatives against their
transposes), selects and piecewise inputs, ``where_defined``, natural
boundary data read and written, exterior values, tables, combinations and sums over the grid
against known values, refusals, and an exception of the definition passed through.

``python/tests/test_limiters.py`` checks ``FluxLimiter``, ``LimitedFlux``,
``FaceValue`` and ``NeighbourExtremum`` from Python: a limited step within the
values of its neighbours, face values of every scheme and of what flows in through walls, factors and limited fluxes as functions
and as nodes of graphs, a tracer limited with its mass flux, the Lie derivative with a
flux limiter, a long step of fluxes and a source with one budget, the derivative in the time step,
``RatioLimitedFlux`` against the interior product with a carrier, cells cut by open walls (``WallFlux``)
with both limiters, refusals.

``python/tests/test_post.py`` covers :mod:`declib.post`. It writes files
with the compiled extension and reads them back with h5py in 1D–3D, on both
grid mappings, both orientations, every degree, scalar and rank-2 fibers,
and periodic, bounded and mixed grids: linear forms on the primal complex
and constant forms on either complex have the expected densities at the
expected coordinates (this pins the stratum names, axis order, trimming and
measures); ``post.proxy`` equals the C++ ``ProxyReconstruction`` for every
reading and location, on every axis layout; positions, measures,
densities and proxies on the uniform dual and shifted layouts against
independent formulas; the per-axis layout attribute (``shifted_dual``,
``shifted_both``) at format version 2 and an unknown layout reported by
both readers; time series read by step, slice, list and time, and
lazily, agree; boundary-space forms and natural boundary data load;
``norms`` of constant forms give the domain volume (``l2``, ``l1``, ``max``, ``integral``); ``restrict`` of a fine
de Rham map equals the coarse one; unknown format versions are refused; and
``declib.post`` imports in a subprocess where the compiled extension and
petsc4py are blocked. The file needs HDF5 and ``h5py`` and is skipped
without them. The CTest ``example_plot_checkpoint_py`` runs
``examples/plot_checkpoint.py`` on the file ``examples/checkpoint.py``
wrote (a CTest fixture orders the two). CI also installs ``python/`` with
``pip`` into a clean venv, without petsc4py or the compiled extension, and
reads that file with ``declib.post`` there.

``python/tests/test_post_plots.py`` covers the plots of :mod:`declib.post`
with matplotlib's Agg backend and pyvista off screen, checking what is drawn
rather than pixels. For meshes in 1D–3D, periodic, bounded and mixed: the
number of cells of each complex and kind (one dual cell per primal cell,
extended boundary dual cells paired with primal boundary cells, corner
cells in two faces, storage slots at -1 or N), that dual :math:`n`-cells
tile the domain, that quadrature weights sum to the cell measures (also on
curved meshes built from NumPy nodes, where segments and faces are drawn as
polylines and patches), that
tangents and normals follow ``orientation.py``, that ``plot_mesh`` draws
exactly those cells for each ``which`` and ``part`` with the dual dashed in
the overlay, and that its arrows and labels are the expected ones. For
fields: ``plot_1d`` lines and stairs carry the values and densities on the
right points and cells (periodic closure, half dual cells), the 2D colour
plots hold the densities of the right cells, quiver arrows equal
``post.proxy`` for both readings and locations, the 3D grids carry the
values as point or cell data, glyphs have the right magnitudes, every
pyvista dataset stays filled after the function returns and after an
in-place update, and each function refuses the forms it does not plot. For
animations: the default plot for each dimension and form, the number of
frames written to GIF in 1D–3D for all steps, a slice and a list of steps,
global colour limits covering every step, given limits and titles, and the
errors for bad limits, formats, empty step lists and missing 3D output. It
needs matplotlib (and pyvista for the 3D tests) and is skipped without them.

Continuous integration
----------------------

The ``CI`` workflow builds PETSc with Kokkos (OpenMP backend), HDF5 and
petsc4py, caches the installation, then builds DecLib++ with the bindings
(``-DDECLIB_ENABLE_HDF5=ON``) and runs CTest. GPU backends are not tested in CI yet.

The test suites run with compiled evaluation, the library's default
(``-DDECLIB_TEST_KERNELS=compiled``), so every graph the tests build goes
through the generated kernels and is checked against the tests' references.
32 jobs share them, each on its own runner: each builds DecLib++ and runs
the 1-, 2- and 4-rank entries of the same suites (``tools/ctest-part.py``,
``ctest -j 4``; the runners GitHub gives private repositories have two cores), and the 2- and 4-rank entries
of a suite wait for its 1-rank entry (``DEPENDS``) and find the kernels it
compiled in the build's kernel cache. The tests compile kernels with ``-O0``
(``DECLIB_TEST_KERNEL_OPTIMIZATION``): their grids are small, and it takes a
third of the time of ``-O1`` and up to a tenth of the library's ``-O3``. The
longest sources, derivatives of 3D reconstructions with smooth switches, have
17 MB. The tests would run what has more than 20 MB
(``DECLIB_TEST_KERNEL_SOURCE``, the PETSc option
``-declib_kernels_max_source``) with the host evaluator, which reads the same
statements. The full sweeps with no kernels restored take about 40
runner-hours, two thirds of it in the ``Contract`` suite; that happens in the
first run after a change to what every kernel contains (``src/ir/emit.cpp``,
the compiler). Restored kernels cut a job to about 40 % of that. A run on ``main`` finishes also when
``main`` moves on meanwhile, so that the branches find its kernels.
A test whose fixture another test requires also runs in that
test's job. Each job caches its
``build/Testing/Temporary/CTestCostData.txt`` between runs so that CTest
starts the slowest entries first. Each job also caches the generated kernels
the tests compiled (``build/tests/kernel-cache`` and
``build/python/kernel-cache``, the kernel caches CTest points
``DECLIB_KERNEL_CACHE`` at; a local build keeps them between runs the same
way): it restores the last run's (its branch's, else ``main``'s), marks them
unused (``tools/prune-kernel-cache.sh mark``), and after the tests, also after
a failure or a timeout, drops the ones no test loaded (``prune``: loading a
kernel moves its access time), strips the new ones, and saves them when the
run compiled any and ran the reduced sweeps (below). The index of the cache, which finds the kernels of a program without
writing their source, is kept the same way (:doc:`stencil-representation`): with the
kernels of the last run most of the time went to those sources. The cache key holds the
kernel mode, the part, and a digest of the compiler version, and a kernel's file name hashes its source with the
compiler, flags and libraries, so a restored kernel is the one the tests
would build. CTest passes the library's default kernel flags without
``-march=native``, so kernels built on one runner run on any other; flags with
``native`` add the host's instruction set to the hash
(``KernelBuild::target``). ``Kernels.OptimizedKernelsFoldConstantsAndVectorize``
runs one flux and its adjoint with the default flags, optimization and
instruction set included. Run one part locally the same way. CTest prints a test's output only
when it fails, and each CTest entry runs many tests (``declib_tests_np*/<Suite>``
a GoogleTest suite, ``python_tests`` and ``python_tests_np4`` the whole
pytest suite). After CTest, the ``Test summaries`` step runs
``tools/test-summary.sh build``, which prints from
``build/Testing/Temporary/LastTest.log`` how many tests each entry ran,
passed, skipped or failed, with the names of skipped tests and pytest's skip
reasons (``-rs``). Run it locally after ``ctest`` the same way.

Reduced sweeps: the contract checks (``check_linear_contract()`` and the other checkers
of ``operator_contract.hpp``) and the loops of the longest sweeps in
``test_frozen_extrusion.cpp`` and ``test_reference_jacobians.cpp``
(``DECLIB_SWEEP_COMBINATION()``) ask ``test::sweep_sample()``
(``tests/sweep.hpp``) whether the next combination runs. With
``DECLIB_TEST_SWEEP=reduced`` (CMake ``-DDECLIB_TEST_SWEEP=reduced``,
default ``full``) every 7th combination of each test runs, counted from
its first, which always runs; a whole number ``m`` runs every ``m``-th.
The count restarts at every test (``tests/main.cpp``) and is the same on
every rank, and a check called by another check runs whenever its caller
does. 7 shares no factor with the lengths of the nested loops (2 to 6), so
every value of every loop variable still comes up, though not every
combination. A new sweep with a loop of 7 or 14 values should pick another
stride. Put ``DECLIB_SWEEP_COMBINATION()`` after the ``continue``\ s that
filter a loop, so that it samples only combinations that run.

The CI runs pushes to a pull request and to ``main`` with the reduced
sweeps, and the full sweeps every night on ``main``, in the weekly runs,
when a pull request is marked ready for review, on every run of a pull
request labelled ``full-tests`` (add the label before merging a change
that a reduced run may not cover), and when started by hand. Only reduced
runs save their kernels: a part's kernels then take about a seventh of the
space of a full run's, so ``main``'s and those of a few pull requests fit
in the 10 GB that all the caches of a repository share, where one full set
(about 12 GB) does not; a full run starts with the reduced run's kernels.
Draft pull requests, and pull requests that change only ``docs/``,
``plans/`` or Markdown files, run no tests (the ``Docs`` workflow still
builds the docs).

The ``CI (weekly)`` workflow (``.github/workflows/weekly.yml``) runs the
suites on ``main`` every Sunday in the two ways the usual run does not. Its
``cold`` jobs start with an empty kernel cache, so every kernel is generated
and compiled again, with the library's own ``-O3``, and
``-DDECLIB_TEST_KERNEL_INDEX=verify``: where the index of the kernel cache finds
kernels, their source is written all the same and has to be the one the index
names. Its ``pernode`` jobs configure with
``-DDECLIB_TEST_KERNELS=pernode``: composed operators run node by node, one
kernel per operator. Both call the ``CI`` workflow and keep their CTest
timings apart; both can be started by hand (``workflow_dispatch``).
