"""pytest under MPI: ``mpiexec -n 4 python -m pytest python/tests`` runs every test on every rank.

Every test is collective (each rank builds the same grids and operators, so PETSc
distributes them). On more than one rank:

- only rank 0 reports; a failure on any rank fails ``mpiexec``;
- tests marked ``serial`` are skipped (they compare raw local arrays, need more cells
  per rank than their grids have, or call functions that are not collective);
- ``tmp_path`` is one directory shared by all ranks (collective HDF5 files), under
  ``$DECLIB_PYTEST_MPI_TMP`` or ``./pytest-mpi-tmp``.
"""

import os
import re
import shutil
from pathlib import Path

import pytest
from petsc4py import PETSc

COMM = PETSc.COMM_WORLD
SIZE, RANK = COMM.getSize(), COMM.getRank()


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "serial: runs on one MPI rank only (skipped under mpiexec with more than one rank)")


@pytest.hookimpl(trylast=True)
def pytest_sessionstart(session):
    if SIZE > 1 and RANK > 0:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            session.config.pluginmanager.unregister(reporter)


def pytest_collection_modifyitems(config, items):
    if SIZE == 1:
        return
    skip = pytest.mark.skip(reason=f"serial test, not run on {SIZE} ranks")
    for item in items:
        if item.get_closest_marker("serial") is not None:
            item.add_marker(skip)


if SIZE > 1:

    @pytest.fixture
    def tmp_path(request):
        """One directory for the test, the same on every rank."""
        base = Path(os.environ.get("DECLIB_PYTEST_MPI_TMP", "pytest-mpi-tmp")).absolute()
        path = base / re.sub(r"[^A-Za-z0-9_.-]", "_", request.node.nodeid)[-120:]
        if RANK == 0:
            shutil.rmtree(path, ignore_errors=True)
            path.mkdir(parents=True)
        COMM.barrier()
        yield path
        COMM.barrier()
