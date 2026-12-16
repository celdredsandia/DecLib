"""pytest under MPI: ``mpiexec -n 4 python -m pytest python/tests`` runs every test on every rank.

Every test is collective (each rank builds the same grids and operators, so PETSc
distributes them) and must pass on any number of ranks: look at whole vectors
through the helpers of ``parallel.py``, not at a rank's own part. On more than
one rank:

- rank 0 reports; any other rank prints its own failures, and a failure on any
  rank fails ``mpiexec``;
- ``tmp_path`` is one directory shared by all ranks (collective HDF5 files), under
  ``$DECLIB_PYTEST_MPI_TMP`` or ``./pytest-mpi-tmp``.
"""

import os
import re
import shutil
import sys
from pathlib import Path

import pytest
from petsc4py import PETSc

COMM = PETSc.COMM_WORLD
SIZE, RANK = COMM.getSize(), COMM.getRank()


@pytest.hookimpl(trylast=True)
def pytest_sessionstart(session):
    if SIZE > 1 and RANK > 0:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            session.config.pluginmanager.unregister(reporter)


def pytest_runtest_logreport(report):
    """Rank 0 reports; any other rank prints only its own failures, so they are not lost."""
    if SIZE > 1 and RANK > 0 and report.failed:
        sys.stderr.write(f"\n[rank {RANK}] FAILED {report.nodeid} ({report.when})\n{report.longreprtext}\n")
        sys.stderr.flush()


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
