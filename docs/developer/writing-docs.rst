Writing documentation
=====================

How the docs are built
----------------------

.. code-block:: text

   include/declib/*.hpp ──Doxygen──▶ XML ──Breathe/Exhale──┐
                                                           ├──▶ Sphinx HTML
   python/declib/*.py ──autodoc/autosummary───────────────┘

* ``docs/Doxyfile`` controls what Doxygen extracts. Only XML is generated.
* ``docs/conf.py`` runs Doxygen, then Exhale writes ``docs/api/cpp/``
  (generated, not committed) and autosummary writes ``docs/api/generated/``.

Building locally
----------------

.. code-block:: bash

   pip install -r docs/requirements.txt   # also needs doxygen and graphviz
   make -C docs html                      # output in docs/_build/html
   make -C docs strict                    # what CI runs: warnings are errors

or through CMake:

.. code-block:: bash

   cmake -S . -B build -DDECLIB_BUILD_DOCS=ON
   cmake --build build --target docs

C++ comment style
-----------------

Use Javadoc-style ``/** ... */`` blocks with ``@brief``, ``@param``,
``@tparam``, ``@return``, and ``\f$ ... \f$`` for inline maths:

.. code-block:: cpp

   /**
    * @brief Apply the discrete exterior derivative \f$d_k\f$.
    * @tparam K    Degree of the input cochain.
    * @param omega Input \f$k\f$-cochain.
    * @return The \f$(k+1)\f$-cochain \f$d\omega\f$.
    */

Put implementation details in a ``detail`` namespace: the Doxyfile excludes
it from the reference.

Python docstring style
----------------------

Use `NumPy-style docstrings <https://numpydoc.readthedocs.io/en/latest/format.html>`_,
and cross-reference the C++ counterpart with ``:cpp:class:`` or
``:cpp:func:``.

Figures
-------

User-guide diagrams are SVG files in ``docs/user-guide/figures``, generated
by ``make_figures.py`` in the same folder (standard library only). Edit the
script and rerun it rather than editing the SVG files by hand, and commit
both. The orientation glyphs are computed from the rules of
``declib/stag/orientation.hpp``, so keep the two in step. Give every figure
an ``:alt:`` text that states what it shows. The SVG files have a white
background so that they stay legible in the dark theme.
