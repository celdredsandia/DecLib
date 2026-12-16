Core concepts
=============

DecLib++ separates a discretization into a few independent pieces. Each
piece is a class in C++ and in Python.

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Concept
     - C++ / Python
     - Role
   * - Topology
     - :cpp:class:`declib::Topology` / :py:class:`declib.topology.Topology`
     - Oriented cell complex, its dual, incidence and parallel layout
   * - Grid mapping
     - :cpp:class:`declib::GridMapping` / :py:class:`declib.mapping.GridMapping`
     - Which complex hosts straight forms and which hosts twisted forms
   * - Geometry
     - :cpp:class:`declib::Geometry` / :py:class:`declib.geometry.Geometry`
     - Coordinates, dual vertex placement, cell measures
   * - Discrete manifold
     - :cpp:class:`declib::DiscreteManifold` / :py:class:`declib.manifold.DiscreteManifold`
     - The three above combined; factory for form spaces
   * - Forms
     - :cpp:class:`declib::FormSpace`, :cpp:class:`declib::Form`
     - Discrete differential forms, scalar or vector-bundle valued
   * - Operators
     - :cpp:class:`declib::LinearOperator`, :cpp:class:`declib::BilinearOperator`,
       :cpp:class:`declib::NonlinearOperator`, :cpp:class:`declib::Functional`
     - :math:`d`, :math:`\star`, :math:`\wedge`, :math:`i_X`, :math:`i_X^\dagger` and compositions

Topology and the dual complex
-----------------------------

A topology is a cell complex of dimension :math:`n`: vertices (:math:`k=0`),
edges, faces and volumes, each with an inner orientation. Every primal
:math:`k`-cell is crossed by one dual :math:`(n-k)`-cell, which carries the
outer orientation induced by it. Dual cells are always indexed by the primal
cell they cross.

On a non-periodic grid, the dual complex is closed by extended dual cells on
the boundary itself, so the discrete Stokes theorem holds on the dual complex
including boundary terms.

Straight and twisted forms
--------------------------

A straight (inner oriented) :math:`k`-form is integrated over cells with an
inner orientation; a twisted (outer oriented) :math:`k`-form over cells with
an outer orientation. The :cpp:class:`declib::GridMapping` decides where each
lives:

.. list-table::
   :header-rows: 1

   * - Form (:math:`n = 2`)
     - ``straight_on_primal``
     - ``twisted_on_primal``
   * - straight 0-form
     - primal vertices
     - dual vertices
   * - straight 1-form
     - primal edges
     - dual edges
   * - twisted 1-form
     - dual edges
     - primal edges
   * - twisted 2-form
     - dual cells
     - primal cells

Under either mapping a straight :math:`k`-form and a twisted
:math:`(n-k)`-form sit on the same primal cells, so a diagonal Hodge star is a
pointwise scaling.

Forms
-----

A :cpp:struct:`declib::FormType` is a degree, an orientation and a
:cpp:class:`declib::Bundle` (the fiber). Form types are runtime values:
operators check them once, when they are built.

A :math:`k`-form is stored as a cochain, one fiber value per cell, through the
de Rham map

.. math::

   R(\omega)_\sigma = \int_\sigma \omega .

:cpp:func:`declib::FormSpace::from_function` takes :math:`\omega` by its
components. A vector field :math:`u` can be stored as a 1-form (line
integrals of its tangent component) or an :math:`(n-1)`-form (fluxes of its
normal component) with :cpp:func:`declib::FormSpace::from_vector_field`. In
2D both are forms on edges, so a degree-1 form there must name its reading
with :cpp:enum:`declib::FieldKind`; see :ref:`vector-fields-on-cells`.

Vector-bundle valued forms store :math:`r` values per cell, in a frame
attached to the cell. Operators that compare fibers at different cells go
through a :cpp:class:`declib::Connection`. Every geometry is a domain of
:math:`\mathbb{R}^n` and bundle-valued forms use the global Cartesian frame,
so the connection is trivial and the covariant exterior derivative acts
componentwise; see :ref:`covariant-exterior-derivative`.

Multi-form spaces
-----------------

Mixed problems have several unknowns, for instance a pressure 0-form and a
velocity 1-form. A :cpp:class:`declib::MultiFormSpace` is the product
:math:`W = V_0 \times V_1 \times \dots` of form spaces of one manifold, with
optional component names (``"0"``, ``"1"``, ... by default). Its elements,
:cpp:class:`declib::MultiForm`, keep all components in one monolithic PETSc
vector in ``DMComposite`` ordering: on each rank the owned values of
component 0, then those of component 1, and so on. Each component is a
:cpp:class:`declib::Form` that views its slices of that vector without
copying, so operators of single forms act on the components directly and
KSP and SNES see one vector. Assigning a form to a component copies it in.

.. figure:: figures/multi-form-layout.svg
   :alt: The monolithic vector of a two-component multi-form on two ranks, the component views and the blocks of a block operator.

   A multi-form space with a 0-form component :math:`p` and a 1-form
   component :math:`u` on two ranks: the monolithic vector, the component
   views into it, and a block operator assembled as ``MATNEST``.

Linear maps between multi-form spaces are block operators,
:cpp:class:`declib::MultiOperator`, whose block :math:`(i, j)` is a linear
operator from component :math:`j` to component :math:`i`. A block operator
is a :cpp:class:`declib::LinearOperator`, and any linear operator acts on
one-component multi-forms (see :ref:`one-kind-of-linear-operator`). They assemble as
``MATNEST`` (the default, what ``PCFIELDSPLIT`` wants) or as one monolithic
matrix. :cpp:func:`declib::MultiFormSpace::global_is` gives the index set
of each component, for field splits. The Jacobians of operators with several
arguments or outputs and of bilinear operators are block operators (see
:doc:`linear-operators` and :doc:`products`).

**Numbers.** A :cpp:class:`declib::GlobalSpace` holds :math:`k` real numbers
(physical constants, rates, controls) as a form: a vector of global size
:math:`k` that rank 0 owns, whose local vector has every value on every
rank. It joins multi-form spaces with field spaces, so a set of unknowns or
controls that mixes fields and numbers is one PETSc vector, and its forms
are arguments and parameters of expression graphs (see :doc:`differentiation`).
It is its own dual space: numbers pair with their covectors by the dot
product. It has no cells, so boundary spaces, boundary conditions,
``from_function()`` and the operators of the complex refuse it.

.. code-block:: cpp

   auto G = GlobalSpace::create(M, 2);                 // two numbers
   Form c = G->form(std::vector<Scalar>{0.7, 1.2});
   auto W = MultiFormSpace::create({M->space(1, Orientation::Straight), G}, {"u", "c"});

.. code-block:: python

   G = dl.GlobalSpace(M, 2)
   c = G.form([0.7, 1.2])
   print(G.values(c))                                  # on every rank

Operators
---------

Exterior derivative
   :math:`d_k = \partial_{k+1}^{T}` on the primal complex, so the discrete
   Stokes theorem is exact and :math:`d \circ d = 0`. Metric-free. On
   bundle-valued forms, the covariant exterior derivative :math:`d^\nabla`.
   See :doc:`linear-operators`.

Hodge star
   Maps :math:`k`-forms to :math:`(n-k)`-forms of the opposite orientation and
   carries the metric. See :doc:`linear-operators`.

Duality pairing and inner product
   :math:`\langle \alpha, \beta \rangle`, the discrete
   :math:`\int_M \alpha \wedge \beta` between a :math:`k`-form and a form of
   the complementary type, is metric-free. The inner product
   :math:`(\alpha, \beta) = \langle \alpha, \star\beta \rangle` adds the
   metric. On grids with boundaries the boundary has its own pairing, Hodge
   star and inner product, between primal boundary cells and the extended
   dual cells in the boundary. See :doc:`pairings`.

Wedge and interior product
   Bilinear operators: the cubical cup product of straight forms, and the
   extrusion interior product with centered, upwind and WENO
   reconstructions. The interior product's pairing adjoint
   :math:`i_X^\dagger` satisfies
   :math:`\langle i_X \alpha, \beta \rangle = \langle \alpha, i_X^\dagger \beta \rangle`
   exactly. See :doc:`products`.

Derived operators
   :math:`\delta = (-1)^{n(k+1)+1} \star d \star`,
   :math:`\Delta = d\delta + \delta d`, the mass matrix and the Lie derivative
   :math:`L_X = d\, i_X + i_X\, d`. See :doc:`linear-operators` and
   :doc:`products`.

Boundary conditions
-------------------

Essential conditions are constrained degrees of freedom on a form space
(:cpp:struct:`declib::EssentialCondition`). Natural conditions are values on
the extended dual boundary cells (:cpp:func:`declib::Form::set_boundary_values`).
See :doc:`boundary-conditions`. Forms on the boundary itself, traces of
primal-hosted forms and natural boundary data of dual-hosted ones, live in
boundary form spaces (:cpp:class:`declib::BoundaryFormSpace`, see
:ref:`boundary-pairings`).
