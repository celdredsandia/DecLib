"""DecLib++: discrete exterior calculus on Kokkos and PETSc.

The Python package mirrors the C++ classes one to one. The compiled
extension ``declib._core`` is built with pybind11; PETSc objects cross the
boundary as :mod:`petsc4py` objects.

Examples
--------
>>> import declib as dl
>>> topo = dl.StagTopology(cells=(64, 64))
>>> geom = dl.RectilinearGeometry(topo, lengths=(1.0, 1.0))
>>> M = dl.DiscreteManifold(topo, geom)
>>> V0 = M.space(0, dl.Orientation.STRAIGHT)
>>> d0 = dl.ExteriorDerivative(V0)
>>> d0.range.type.degree
1
"""

# The compiled extension needs PETSc and petsc4py. Without them the package
# still imports, so that declib.post (h5py and NumPy only) works on machines
# without PETSc; the classes below then raise the original ImportError.
try:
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
        MultiForm,
        MultiFormSpace,
        NaturalCondition,
        Side,
    )
    from declib.geometry import (
        AnalyticGeometry,
        AxisLayout,
        DualPlacement,
        MappedGeometry,
        PolynomialGeometry,
        RectilinearGeometry,
        VertexGeometry,
    )
    from declib.material import CoefficientAverage, Material, MaterialSeries
    from declib.io import CheckpointFile
    from declib.manifold import Connection, DiscreteManifold
    from declib.mapping import GridMapping
    from declib.operators import (
        AdjointCup,
        BilinearOperator,
        BoundaryExteriorDerivative,
        BoundaryHodgeStar,
        BoundaryInnerProduct,
        BoundaryTopologicalPairing,
        BoundaryValues,
        CovariantExteriorDerivative,
        CrossPairing,
        CupProduct,
        DensityWeightedVelocity,
        ExteriorDerivative,
        ExtrusionScheme,
        FaceBound,
        FiberProduct,
        CollocationVariant,
        Functional,
        GalerkinVariant,
        HighOrderVariant,
        HodgeOptions,
        HodgeScheme,
        HodgeStar,
        InnerProduct,
        InteriorProduct,
        LieDerivative,
        LinearOperator,
        MetricStencil,
        MultiOperator,
        NonlinearOperator,
        ProxyLocation,
        ProxyReconstruction,
        VelocityGradient,
        TopologicalPairing,
        Trace,
        RatioBounds,
        Reconstruction,
        ReconstructionOptions,
        WenoWeights,
        EpsilonScale,
        TenoCutoff,
        AdaptiveOrderScheme,
        SlopeLimiter,
        UpwindSwitch,
        ExtrusionStencil,
        VectorRepresentation,
        Wedge,
        WhitneyCup,
        TriskR,
        TriskW,
        TriskWeights,
        TriskPhi,
        PhiScheme,
        KineticEnergy,
        MassFlux,
        QScheme,
        QWallRule,
        QEdgeReconstruction,
        TriskQ,
        trisk_potential_vorticity,
        apply_essential,
        block_diag,
        boundary_projection,
        codifferential,
        diagonal,
        hodge_laplacian,
        hodge_laplacian_terms,
        HodgeLaplacianTerms,
        set_natural_values,
        identity,
        inverse,
        lie_derivative,
        mass,
        reconstruct_proxy,
        star_reduction,
    )
    from declib.topology import Boundary, CellSet, StagTopology
    from declib import pointwise, solvers
    from declib.composed import ComposedOperator, Expr, Linearization, Structure
    from declib.pointwise import PointwiseBinaryMap, PointwiseMap
    from declib.solvers import (
        JacobianMode,
        LinearProblem,
        LinearSolver,
        NonlinearProblem,
        NonlinearSolveResult,
        NonlinearSolver,
        NullSpace,
        SolveResult,
        SolverStrategy,
        schur_complement,
    )
except ImportError as _err:
    if _err.name and _err.name.startswith("declib.") and _err.name != "declib._core":
        raise  # a broken module of the package itself, not a missing dependency
    _import_error = _err

    def __getattr__(name: str):
        if name not in __all__:  # lets `from declib import post` import the submodule
            raise AttributeError(f"module 'declib' has no attribute {name!r}")
        raise ImportError(
            f"declib.{name} needs the compiled extension declib._core and petsc4py "
            f"({_import_error}); only declib.post works without them"
        ) from _import_error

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
    "AdjointCup",
    "BoundaryValues",
    "CrossPairing",
    "WhitneyCup",
    "TriskR",
    "TriskW",
    "TriskWeights",
    "TriskPhi",
    "PhiScheme",
    "KineticEnergy",
    "MassFlux",
    "QScheme",
    "QWallRule",
    "QEdgeReconstruction",
    "TriskQ",
    "trisk_potential_vorticity",
    "CupProduct",
    "AxisLayout",
    "Complex",
    "DiscreteManifold",
    "DualPlacement",
    "EssentialCondition",
    "FieldKind",
    "CoefficientAverage",
    "ComposedOperator",
    "MaterialSeries",
    "Material",
    "MultiForm",
    "MultiFormSpace",
    "NaturalCondition",
    "HodgeLaplacianTerms",
    "MultiOperator",
    "Expr",
    "ExteriorDerivative",
    "ExtrusionScheme",
    "FaceBound",
    "FiberProduct",
    "Form",
    "FormSpace",
    "FormType",
    "Functional",
    "DensityWeightedVelocity",
    "GridMapping",
    "CollocationVariant",
    "GalerkinVariant",
    "HighOrderVariant",
    "HodgeOptions",
    "HodgeScheme",
    "HodgeStar",
    "InnerProduct",
    "InteriorProduct",
    "JacobianMode",
    "LieDerivative",
    "Linearization",
    "LinearOperator",
    "LinearProblem",
    "LinearSolver",
    "MetricStencil",
    "NonlinearOperator",
    "NonlinearProblem",
    "NonlinearSolveResult",
    "NonlinearSolver",
    "NullSpace",
    "Orientation",
    "PointwiseBinaryMap",
    "PointwiseMap",
    "ProxyLocation",
    "ProxyReconstruction",
    "VelocityGradient",
    "TopologicalPairing",
    "Trace",
    "RatioBounds",
    "Reconstruction",
    "ReconstructionOptions",
    "WenoWeights",
    "EpsilonScale",
    "TenoCutoff",
    "AdaptiveOrderScheme",
    "SlopeLimiter",
    "UpwindSwitch",
    "ExtrusionStencil",
    "VectorRepresentation",
    "Side",
    "SolveResult",
    "SolverStrategy",
    "StagTopology",
    "Structure",
    "RectilinearGeometry",
    "AnalyticGeometry",
    "MappedGeometry",
    "PolynomialGeometry",
    "VertexGeometry",
    "Wedge",
    "apply_essential",
    "block_diag",
    "boundary_projection",
    "codifferential",
    "diagonal",
    "hodge_laplacian",
    "hodge_laplacian_terms",
    "set_natural_values",
    "identity",
    "inverse",
    "lie_derivative",
    "mass",
    "pointwise",
    "reconstruct_proxy",
    "schur_complement",
    "solvers",
    "star_reduction",
]
