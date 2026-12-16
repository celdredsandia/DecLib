"""Helpers that keep a test the same on one MPI rank and on many.

Every rank runs every test (see ``conftest.py``), so a test that looks at
numbers must look at the whole vector or matrix, not at the rank's own part:

- :func:`gather` returns a whole ``Vec`` (or a ``Form``'s vector) on every rank;
- :func:`dense` returns a whole matrix as a dense NumPy array on every rank;
- :func:`owned_range` gives the rank's global index range, to build data from
  global positions instead of local ones;
- :func:`add_at` adds to one global entry from any rank (collective);
- :data:`SELF` and :func:`serial_topology` build grids that live on one rank,
  for checks of tiny grids or of errors that every rank must raise alike.
"""

import numpy as np
from petsc4py import PETSc

import declib as dl

COMM = PETSc.COMM_WORLD
SELF = PETSc.COMM_SELF
SIZE, RANK = COMM.getSize(), COMM.getRank()


def _vec(x):
    return x.vec if hasattr(x, "vec") else x


def gather(x):
    """The whole vector of ``x`` (a ``Form`` or ``PETSc.Vec``) as a NumPy array on every rank."""
    v = _vec(x)
    if v.getComm().getSize() == 1:
        return v.getArray().copy()
    scatter, full = PETSc.Scatter.toAll(v)
    scatter.scatter(v, full, PETSc.InsertMode.INSERT, PETSc.ScatterMode.FORWARD)
    out = full.getArray().copy()
    scatter.destroy()
    full.destroy()
    return out


def dense(A):
    """The whole matrix ``A`` (assembled ``PETSc.Mat``) as a dense NumPy array on every rank."""
    rows, cols = A.getSize()
    if A.getComm().getSize() == 1:
        return np.array(A.getValues(range(rows), range(cols)))
    isr = PETSc.IS().createStride(rows, 0, 1, comm=SELF)
    isc = PETSc.IS().createStride(cols, 0, 1, comm=SELF)
    (sub,) = A.createSubMatrices(isr, iscols=isc)
    out = np.array(sub.getValues(range(rows), range(cols)))
    for o in (sub, isr, isc):
        o.destroy()
    return out


def owned_range(x):
    """``range`` of the global indices this rank owns in ``x`` (a ``Form`` or ``PETSc.Vec``)."""
    return range(*_vec(x).getOwnershipRange())


def add_at(x, i, value):
    """Add ``value`` to global entry ``i`` of ``x`` (collective: every rank calls it)."""
    v = _vec(x)
    if RANK == 0:
        v.setValue(i, value, addv=PETSc.InsertMode.ADD_VALUES)
    v.assemble()


def serial_topology(cells, **kw):
    """A ``StagTopology`` on this rank alone (``PETSc.COMM_SELF``)."""
    return dl.StagTopology(cells, comm=SELF, **kw)
