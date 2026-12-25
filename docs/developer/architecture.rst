Architecture
============

This page records the class design and the decisions behind it. The headers
under ``include/declib`` are the authoritative interface; this page explains
how they fit together.

The full `design document <../declibpp-design.html>`_ that preceded the
implementation is kept in the repository as ``docs/design/declibpp-design.html``.
It gives the reasoning behind each class in more depth, with notes on where
the implementation departed from it.

Layers
------

Each layer depends only on the layers below it.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Layer
     - Contents
   * - Python
     - pybind11 module ``declib._core`` plus the pure-Python ``declib`` package;
       ``declib.post`` reads checkpoint files with h5py and NumPy only and
       does not need the extension
   * - Solvers
     - :cpp:class:`declib::LinearProblem` (what to solve: operator,
       right-hand side, preconditioner operator, null spaces) and
       :cpp:class:`declib::LinearSolver` (how: one ``KSP``, ``MATNEST`` and
       ``PCFIELDSPLIT`` for block systems, no ``KSP`` for identity and
       diagonal problems); :cpp:class:`declib::NonlinearProblem` and
       :cpp:class:`declib::NonlinearSolver` (one ``SNES``, Jacobian modes)
   * - Operators
     - :cpp:class:`declib::LinearOperator`, :cpp:class:`declib::BilinearOperator`,
       :cpp:class:`declib::NonlinearOperator`, :cpp:class:`declib::Functional`,
       the concrete DEC operators, :cpp:class:`declib::ComposedOperator`
       (graphs of :cpp:class:`declib::Expr` nodes over all of them),
       :cpp:class:`declib::StencilOperator` (operators written as statements
       of the stencil representation, their derivatives derived),
       :cpp:class:`declib::FluxLimiter`, :cpp:class:`declib::DonorCellFlux` and :cpp:class:`declib::LimitedFlux`
       (bounds of densities moved by face fluxes, on stencil operators) and
       block operators (:cpp:class:`declib::MultiOperator`)
   * - Forms
     - :cpp:struct:`declib::FormType`, :cpp:class:`declib::Bundle`,
       :cpp:class:`declib::FormSpace`, :cpp:class:`declib::Form`, and their
       products :cpp:class:`declib::MultiFormSpace` and
       :cpp:class:`declib::MultiForm` (components are views of one
       monolithic vector)
   * - Discrete manifold
     - :cpp:class:`declib::DiscreteManifold` = :cpp:class:`declib::Topology` +
       :cpp:class:`declib::GridMapping` + :cpp:class:`declib::Geometry`;
       geometries are rectilinear (:cpp:class:`declib::stag::RectilinearGeometry`)
       or mapped (:cpp:class:`declib::MappedGeometry`, the image of a
       rectilinear reference grid; on structured grids
       :cpp:class:`declib::stag::GridMappedGeometry` holds the reference grid,
       measures, de Rham maps and barycentric duals, and
       :cpp:class:`declib::stag::AnalyticGeometry` and
       :cpp:class:`declib::stag::PolynomialGeometry` supply the map)
   * - Backends
     - ``declib::stag`` (``DMStag``, stencil kernels) now; ``declib::plex`` later
   * - External
     - PETSc, Kokkos, MPI

Principles
----------

* Topology, grid mapping and geometry are separate objects. Metric-free
  operators (:math:`d`, the duality pairing) read no geometry, so their exact
  identities cannot be broken by a geometry change.
* A form's location follows from its type through the mapping and is never
  stored separately.
* Virtual dispatch happens per operator application. Kernels are Kokkos
  functors templated on the dimension, with no virtual calls on device.
* Every linear operator is also a PETSc ``Mat`` (shell or assembled), so
  ``KSP``, ``SNES`` and ``TS`` work unchanged.
* Gradients of functionals and pairing adjoints live in the dual space
  (:cpp:func:`declib::FormSpace::dual_space`), which keeps brackets built from
  :math:`d`, :math:`\star`, :math:`\wedge`, :math:`i_X` and
  :math:`i_X^\dagger` antisymmetric by construction.

Decisions
---------

These were settled on 23 October 2026.

Runtime form types
   Degree and orientation are runtime values in :cpp:struct:`declib::FormType`,
   checked when an operator is built. The spatial dimension stays a template
   parameter in the structured backend.

Extended dual boundary
   On non-periodic grids the dual complex is always closed by extended dual
   cells lying in the boundary.

Boundary conditions
   Essential conditions are constrained dofs on the form space
   (:cpp:struct:`declib::EssentialCondition`); natural conditions enter through
   the extended dual boundary cells
   (:cpp:func:`declib::Form::set_boundary_values`).

Wedge and interior product schemes
   Deferred. :cpp:class:`declib::Wedge` and :cpp:class:`declib::InteriorProduct`
   take a :cpp:class:`declib::WedgeScheme` or :cpp:class:`declib::InteriorScheme`
   as a required argument, with no default.

Bindings
   pybind11.

Scalar type
   :cpp:type:`declib::Scalar` is ``PetscScalar``; only real PETSc builds are
   supported.

Invariants
----------

Each class lists the identities it guarantees in its reference
documentation, and the test suite is built from those lists:
:math:`\partial\partial = 0`, :math:`d \circ d = 0`, exact Stokes,
:math:`\star\star = (-1)^{k(n-k)}` for the diagonal star, exact adjointness of
:math:`i_X` and :math:`i_X^\dagger`, agreement of ``apply``, ``shell`` and
``assemble``, and independence of results from the MPI decomposition.

Status and remaining work
-------------------------

Everything described in the user guide is implemented and tested on CPU
(OpenMP). Interfaces that are declared but not implemented, such as
connections with non-identity transport, throw
when they are built. The list of remaining work, with the test that marks
each item done, is kept in
`TODO.md <https://github.com/celdredsandia/declib/blob/main/TODO.md>`_ at the
root of the repository.