"""Post-processing of checkpoint files: loading, analysis and plotting.

``declib.post`` reads the HDF5 files written by :class:`declib.io.CheckpointFile`
with h5py and NumPy only, so it works without MPI, PETSc or the compiled
extension. Plotting functions import matplotlib (1D and 2D) or pyvista (3D)
when they are called.

Loading and analysis:

- :func:`load_form`, :func:`load_mesh`, :func:`list_forms`,
  :func:`load_boundary_form`, :func:`open_series` read files into
  :class:`FormData` and :class:`MeshData`;
- :func:`density`, :func:`proxy`, :func:`vector_field`, :func:`magnitude`
  turn cochains into point values;
- :func:`norms`, :func:`difference`, :func:`restrict`, :func:`time_series`
  compare and summarise them.

Plotting:

- :func:`plot_mesh` draws the primal and dual complexes, their interior
  and boundary cells, quadrature points, tangents, normals and labels;
  :func:`mesh_entities` gives the same geometry as arrays.
"""

from declib.post.fields import (
    density,
    difference,
    magnitude,
    norms,
    proxy,
    restrict,
    time_series,
    vector_components,
    vector_field,
)
from declib.post.cells import mesh_entities
from declib.post.hdf5 import (
    BoundaryData,
    FormData,
    MeshData,
    Series,
    list_forms,
    load_boundary_form,
    load_form,
    load_mesh,
    open_series,
)
from declib.post.mesh import plot_mesh

__all__ = [
    "BoundaryData",
    "FormData",
    "MeshData",
    "Series",
    "density",
    "difference",
    "list_forms",
    "load_boundary_form",
    "load_form",
    "load_mesh",
    "magnitude",
    "mesh_entities",
    "norms",
    "open_series",
    "plot_mesh",
    "proxy",
    "restrict",
    "time_series",
    "vector_components",
    "vector_field",
]
