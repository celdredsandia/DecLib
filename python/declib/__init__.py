"""DecLib++: discrete exterior calculus on Kokkos and PETSc.

The Python package mirrors the C++ classes one to one. The compiled
extension ``declib._core`` is built with pybind11; PETSc objects cross the
boundary as :mod:`petsc4py` objects.

Examples
--------
>>> import declib as dl
>>> topo = dl.StagTopology(cells=(64, 64))
>>> geom = dl.UniformGeometry(topo, lengths=(1.0, 1.0))
>>> M = dl.DiscreteManifold(topo, geom)
>>> V0 = M.space(0, dl.Orientation.STRAIGHT)
>>> d0 = dl.ExteriorDerivative(V0)
>>> d0.range.type.degree
1
"""

from declib.core import Complex, Orientation
from declib.forms import (
    BoundaryRegion,
    Bundle,
    BundleKind,
    EssentialCondition,
    FieldKind,
    Form,
    FormSpace,
    FormType,
    Side,
)
from declib.geometry import DualPlacement, UniformGeometry
from declib.io import CheckpointFile
from declib.manifold import Connection, DiscreteManifold
from declib.mapping import GridMapping
from declib.operators import (
    BilinearOperator,
    BoundaryExteriorDerivative,
    BoundaryHodgeStar,
    BoundaryInnerProduct,
    BoundaryTopologicalPairing,
    CovariantExteriorDerivative,
    CupProduct,
    ExteriorDerivative,
    ExtrusionScheme,
    FiberProduct,
    Functional,
    HodgeScheme,
    HodgeStar,
    InnerProduct,
    InteriorProduct,
    LieDerivative,
    LinearOperator,
    NonlinearOperator,
    SnesResidual,
    ProxyLocation,
    ProxyReconstruction,
    TopologicalPairing,
    Trace,
    Reconstruction,
    VectorRepresentation,
    Wedge,
    apply_essential,
    boundary_projection,
    codifferential,
    hodge_laplacian,
    identity,
    inverse,
    lie_derivative,
    mass,
    reconstruct_proxy,
)
from declib.topology import Boundary, CellSet, StagTopology

__version__ = "0.1.0"

__all__ = [
    "BilinearOperator",
    "Boundary",
    "BoundaryExteriorDerivative",
    "BoundaryHodgeStar",
    "BoundaryInnerProduct",
    "BoundaryTopologicalPairing",
    "BoundaryRegion",
    "Bundle",
    "BundleKind",
    "CellSet",
    "CheckpointFile",
    "Connection",
    "CovariantExteriorDerivative",
    "CupProduct",
    "Complex",
    "DiscreteManifold",
    "DualPlacement",
    "EssentialCondition",
    "FieldKind",
    "ExteriorDerivative",
    "ExtrusionScheme",
    "FiberProduct",
    "Form",
    "FormSpace",
    "FormType",
    "Functional",
    "GridMapping",
    "HodgeScheme",
    "HodgeStar",
    "InnerProduct",
    "InteriorProduct",
    "LieDerivative",
    "LinearOperator",
    "NonlinearOperator",
    "SnesResidual",
    "Orientation",
    "ProxyLocation",
    "ProxyReconstruction",
    "TopologicalPairing",
    "Trace",
    "Reconstruction",
    "VectorRepresentation",
    "Side",
    "StagTopology",
    "UniformGeometry",
    "Wedge",
    "apply_essential",
    "boundary_projection",
    "codifferential",
    "hodge_laplacian",
    "identity",
    "inverse",
    "lie_derivative",
    "mass",
    "reconstruct_proxy",
]
