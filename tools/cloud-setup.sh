#!/usr/bin/env bash
# Set up a fresh Ubuntu 24.04 container (for example a Claude Code cloud
# session) for DecLib++ development: system packages, a Python venv in
# /opt/venv, and the prebuilt PETSc + Kokkos + petsc4py (with SLEPc, MUMPS,
# ScaLAPACK, METIS/ParMETIS, hypre and HDF5) from the `petsc-cache` release in
# /opt/petsc (built by .github/workflows/petsc-cache.yml).
# Idempotent; run as root.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
url=https://github.com/celdredsandia/DecLib/releases/download/petsc-cache/petsc-kokkos-openmp-py3.13-ubuntu24.04-x86_64.tar.gz

apt-get update -qq
apt-get install -y -qq --no-install-recommends libopenmpi-dev openmpi-bin gfortran liblapack-dev libblas-dev \
    libgtest-dev ninja-build cmake pkg-config python3-venv doxygen graphviz \
    ffmpeg libegl1 libosmesa6 >/dev/null

py=$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
[ "$py" = 3.13 ] || echo "warning: python3 is $py; the cached petsc4py is built for 3.13" >&2
[ -x /opt/venv/bin/python ] || python3 -m venv /opt/venv
/opt/venv/bin/pip install -q numpy pybind11 pytest pytest-xdist
/opt/venv/bin/pip install -q -r "$(dirname "$0")/../python/requirements-post.txt"

# Replace an older cache that predates SLEPc and the other extra packages.
if [ -f /opt/petsc/declib-petsc-cache.txt ] && ! grep -q '^slepc=' /opt/petsc/declib-petsc-cache.txt; then
    echo "replacing an older PETSc cache without SLEPc" >&2
    rm -rf /opt/petsc
fi
if [ ! -f /opt/petsc/declib-petsc-cache.txt ]; then
    curl -fsSL --retry 4 "$url" | tar -xz -C /
fi
cat /opt/petsc/declib-petsc-cache.txt
