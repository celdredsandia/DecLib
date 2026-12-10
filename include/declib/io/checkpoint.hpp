/**
 * @file checkpoint.hpp
 * @brief Saving and loading meshes and forms in HDF5 files.
 */
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <petscviewer.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/manifold/discrete_manifold.hpp"

namespace declib {

/// @brief How CheckpointFile::open() opens a file.
enum class FileMode {
    Read,  ///< Read an existing file.
    Write, ///< Create a new file, replacing any file at the path.
    Append ///< Open an existing file for reading and writing (created if missing); time series continue.
};

/**
 * @brief An HDF5 file holding meshes and forms, read and written through
 *        PETSc's HDF5 viewer (`PETSCVIEWERHDF5`).
 *
 * A file holds named meshes (discrete manifolds) and named forms, each form
 * on one of the meshes in the file. A form is saved either once or as a time
 * series: save(const Form&, const std::string&, Real) appends one step with
 * its time, and load() reads any step back. Files do not depend on the
 * number of MPI ranks: a file written on 4 ranks loads on 1 and the other
 * way around.
 *
 * @code
 * auto file = declib::CheckpointFile::open(PETSC_COMM_WORLD, "run.h5", declib::FileMode::Write);
 * file->save(*M, "mesh");
 * for (int step = 0; step < nsteps; ++step) {
 *     // ... advance u ...
 *     file->save(u, "u", t);
 * }
 * file->close();
 *
 * auto in = declib::CheckpointFile::open(PETSC_COMM_WORLD, "run.h5", declib::FileMode::Read);
 * auto M2 = in->load_manifold("mesh");
 * declib::Form u_last = in->load(M2->space(0, declib::Orientation::Straight), "u");  // last step
 * @endcode
 *
 * **File layout.** Version 2 of the layout:
 * - `/` carries the attributes `declib_format_version` (2) and `declib_version`.
 * - `/meshes/<mesh>` is a group whose attributes describe the mesh:
 *   `backend` ("stag"), `dim`, `cells`, `boundary` (one of "periodic",
 *   "ghosted", "none" per axis, comma separated), `dual_boundary`
 *   (always "extended"), `stencil_width`, `mapping`
 *   ("straight_on_primal" or "twisted_on_primal"), `geometry`
 *   ("rectilinear", "analytic" or "polynomial"), `lengths`, `origin`, `uniform` (the
 *   stag::AxisLayout of each axis, "primal", "dual", "shifted_dual" or "shifted_both", comma
 *   separated; a value this version does not know is reported as written by a newer version; for a
 *   mapped geometry they describe its reference grid), and the decomposition that wrote it, `ranks` and
 *   `ownership_x`, `ownership_y`, `ownership_z` (elements per rank).
 * - A mesh with a mapped geometry (stag::AnalyticGeometry or
 *   stag::PolynomialGeometry) also has the attributes `orthogonal` (1 for
 *   a map declared orthogonal), `map_checksum` (a fingerprint of the map,
 *   checked when the map is passed to load_manifold()) and
 *   `dual_placement` ("reference_centre" or "barycentric"), and a
 *   subgroup `coordinates` with one dataset per stratum, named like form
 *   datasets, holding the physical coordinates of the image of the
 *   reference midpoint of every primal cell (vertices, edge and face
 *   midpoints, element centres: the nodes of the degree-2 Lagrange
 *   interpolant of the map), with \f$n\f$ components. Along a periodic
 *   axis the last plane of these datasets is the image of plane \f$N\f$,
 *   shifted by the period, not a copy of plane 0. A polynomial mesh adds
 *   the attribute `degree` and the dataset `nodes` of shape
 *   \f$(n_z, n_y, n_x, n)\f$ with its node grid (stag::PolynomialGeometry).
 *   A separable analytic map (stag::AnalyticGeometry::separable()) adds
 *   the attribute `separable` (1) and `vertex_planes_x`, `vertex_planes_y`,
 *   `vertex_planes_z`, the physical coordinates of its vertex planes. It
 *   reloads as any analytic mesh (the map passed to load_manifold() is not
 *   known to be separable).
 *   An analytic mesh saved with stag::AnalyticGeometry::Options::checkpoint_degree
 *   above 2 adds the same `degree` attribute and `nodes` dataset, holding
 *   the nodes of its interpolant of that degree. An analytic map is not
 *   saved: load_manifold() rebuilds the mesh with the map passed again, or
 *   without it as the polynomial geometry of the saved `nodes` (or, at
 *   checkpoint degree 2, of degree 2 through the saved coordinates).
 * - `/forms/<form>` is a group with the attributes `mesh`, `degree`,
 *   `orientation`, `complex`, `bundle_kind`, `bundle_rank`,
 *   `fiber_orientation`, `boundary_space` (1 for a BoundaryFormSpace),
 *   `time_dependent` and `natural_boundary_data`, and one dataset per
 *   stratum that holds values: `vertex`, `edge_x`, `edge_y`, `edge_z`,
 *   `face_xy`, `face_xz`, `face_yz` or `element`, named after the primal
 *   cells that store them (a form hosted on the dual complex is stored on
 *   the primal cells its dual cells cross). A time series adds a leading
 *   step dimension to every dataset and a `time` dataset of shape (steps, 1).
 *
 * **Datasets** are written with PETSc's DMDA HDF5 `VecView`, in natural
 * (lexicographic) order with shape (Nz, Ny, Nx[, r]) in C order (z slowest);
 * the trailing dimension is the fiber rank \f$r\f$ and appears only when
 * \f$r > 1\f$. Along every axis the stratum does not extend along, the
 * extent is \f$N+1\f$ (the cells sit on the \f$N+1\f$ planes
 * \f$x_0, \dots, x_N\f$). On a non-periodic axis all of them are cells. On
 * a periodic axis plane \f$N\f$ is plane 0 again: the dataset repeats
 * plane 0 there, as in a closed periodic array, and load() ignores it.
 * This repeated plane is a known limitation of the layout, kept because it
 * lets PETSc's DMDA viewer do all the I/O; readers outside DecLib++ must
 * drop it.
 *
 * **Boundary spaces** (BoundaryFormSpace) store one value per primal
 * boundary cell, in a dataset `values` of shape (cells[, r]) sorted by the
 * cells listed in the integer dataset `cells` (columns: stratum axis mask,
 * i, j, k). The natural boundary data of a form hosted on the dual complex
 * (Form::boundary_values()) is saved the same way, under `natural_boundary_data`
 * and `natural_boundary_cells`, when the form has boundary values at its
 * first save.
 *
 * Essential conditions belong to spaces and are not saved: a form saved
 * from a space with conditions loads into a space with or without them.
 * Connections are trivial, so a rectilinear mesh is fully described by
 * the attributes above, and a polynomial mesh by its nodes.
 *
 * Files of version 1 load too: their meshes have `geometry` "uniform" and
 * no `uniform` attribute, and load as rectilinear geometries with uniform
 * primal cells.
 *
 * Every member function is collective on the file's communicator.
 *
 * Available only when DecLib++ is built against a PETSc configured with
 * HDF5 (see available()); otherwise open() throws.
 */
class CheckpointFile {
public:
    /// @brief True if DecLib++ was built with HDF5 support.
    [[nodiscard]] static bool available() noexcept;

    /**
     * @brief Open @p path on @p comm.
     * @throws Error if DecLib++ was built without HDF5, or the file cannot be opened.
     */
    [[nodiscard]] static std::shared_ptr<CheckpointFile> open(MPI_Comm comm, const std::string& path, FileMode mode);

    ~CheckpointFile();
    CheckpointFile(const CheckpointFile&) = delete;
    CheckpointFile& operator=(const CheckpointFile&) = delete;

    /// @brief Flush and close the file; later calls other than close() throw.
    void close();

    /// @brief True until close().
    [[nodiscard]] bool is_open() const noexcept;

    /// @brief The path passed to open().
    [[nodiscard]] const std::string& path() const noexcept;

    /// @brief The mode passed to open().
    [[nodiscard]] FileMode mode() const noexcept;

    /// @brief The communicator the file was opened on.
    [[nodiscard]] MPI_Comm comm() const noexcept;

    /**
     * @brief Save the mesh of @p M as @p name.
     *
     * Saving a mesh again under the same name is allowed when it is the
     * same mesh (as after a restart in FileMode::Append), and does nothing.
     * @throws Error if a different mesh is saved under @p name.
     * @throws TypeError for a manifold that is not a structured grid with a
     *         rectilinear, analytic or polynomial geometry.
     */
    void save(const DiscreteManifold& M, const std::string& name);

    /**
     * @brief Rebuild the mesh saved as @p name on the file's communicator.
     *
     * When the communicator has as many ranks as the run that saved the
     * mesh, the saved decomposition is reused; otherwise PETSc chooses one.
     * Forms saved on that mesh load into its spaces.
     *
     * A polynomial mesh comes back as the same stag::PolynomialGeometry. An
     * analytic mesh, whose map is not saved, comes back as the
     * stag::PolynomialGeometry of its checkpoint degree
     * (stag::AnalyticGeometry::Options::checkpoint_degree, 2 by default:
     * through its saved coordinates), the CG interpolant of the map, not
     * declared orthogonal; pass the map
     * to the other overload to get the stag::AnalyticGeometry back.
     *
     * @param name  Mesh name.
     * @param ranks Ranks per axis, overriding both; empty to choose as above.
     */
    [[nodiscard]] std::shared_ptr<const DiscreteManifold> load_manifold(const std::string& name,
                                                                        std::vector<PetscInt> ranks = {});

    /**
     * @brief Rebuild a mesh with an analytic geometry saved as @p name.
     *
     * The map is not saved, so it is passed again; the rebuilt geometry is a
     * stag::AnalyticGeometry with the saved reference grid and @p map.
     *
     * @param name     Mesh name.
     * @param map      The map \f$\Phi\f$ (see stag::AnalyticGeometry::Options::map).
     * @param jacobian Its Jacobian, or empty for finite differences.
     * @param ranks    Ranks per axis, as in load_manifold(const std::string&, std::vector<PetscInt>).
     * @throws TypeError if the mesh is not analytic.
     * @throws Error if @p map does not reproduce the saved mesh (its checksum differs).
     */
    [[nodiscard]] std::shared_ptr<const DiscreteManifold> load_manifold(const std::string& name, const MapFunction& map,
                                                                        const MapFunction& jacobian = {},
                                                                        std::vector<PetscInt> ranks = {});

    /**
     * @brief Save @p f once, as @p name.
     *
     * Its manifold must have been saved to (or loaded from) this file, or be
     * equal to a mesh saved in it. Inside begin_step() / end_step() this
     * appends a step at the step's time instead.
     * @throws Error if @p name exists, or the form's mesh is not in the file.
     */
    void save(const Form& f, const std::string& name);

    /**
     * @brief Append @p f as the next step of the time series @p name, at @p time.
     *
     * The first call creates the series. Later calls must pass forms of the
     * same type on the same mesh.
     * @throws Error if @p name was saved without a time, or with another type.
     */
    void save(const Form& f, const std::string& name, Real time);

    /**
     * @brief Start a step at @p time: until end_step(), save(f, name) appends
     *        each form at this time, so several forms share their steps.
     */
    void begin_step(Real time);

    /// @brief End the step opened by begin_step().
    void end_step();

    /**
     * @brief Load the form @p name into a new form of @p space.
     *
     * @param space Space of the same FormType (and boundary or domain kind)
     *              as the saved form, on a mesh equal to the saved one.
     * @param name  Form name.
     * @param step  Step of a time series; negative values count from the
     *              end (-1 is the last). Defaults to the last step. Must be
     *              empty for a form saved without a time.
     * @throws TypeError if @p space does not match the saved form.
     * @throws Error if @p step is out of range.
     */
    [[nodiscard]] Form load(const SpacePtr& space, const std::string& name, std::optional<int> step = {});

    /// @brief Load into @p out, as load(out.space_ptr(), name, step).
    void load(Form& out, const std::string& name, std::optional<int> step = {});

    /**
     * @brief Load the step of the time series @p name whose time is @p time.
     * @throws Error if no step is within a relative tolerance of \f$10^{-8}\f$.
     */
    [[nodiscard]] Form load_at_time(const SpacePtr& space, const std::string& name, Real time);

    /**
     * @brief Keep only the first @p steps steps of the time series @p name,
     *        for a restart from an earlier step.
     */
    void truncate(const std::string& name, int steps);

    /// @brief Names of the saved meshes, sorted.
    [[nodiscard]] std::vector<std::string> manifolds() const;

    /**
     * @brief Dimension of the saved mesh @p name.
     * @throws Error if there is no such mesh.
     */
    [[nodiscard]] int mesh_dimension(const std::string& name) const;

    /**
     * @brief Geometry kind of the saved mesh @p name: "rectilinear" (also for
     *        format version 1 files), "analytic" or "polynomial".
     * @throws Error if there is no such mesh.
     */
    [[nodiscard]] std::string mesh_geometry(const std::string& name) const;

    /// @brief Names of the saved forms, sorted.
    [[nodiscard]] std::vector<std::string> forms() const;

    /// @brief FormType of the saved form @p name.
    [[nodiscard]] FormType form_type(const std::string& name) const;

    /// @brief True if @p name was saved from a BoundaryFormSpace.
    [[nodiscard]] bool is_boundary_form(const std::string& name) const;

    /// @brief Name of the mesh of the saved form @p name.
    [[nodiscard]] std::string mesh_of(const std::string& name) const;

    /// @brief Number of steps of the time series @p name; 0 for a form saved without a time.
    [[nodiscard]] int steps(const std::string& name) const;

    /// @brief Times of the steps of @p name; empty for a form saved without a time.
    [[nodiscard]] std::vector<Real> times(const std::string& name) const;

    /**
     * @brief Write an XDMF file at @p path describing this file's meshes and
     *        plottable forms, for ParaView and VisIt.
     *
     * Each 2D or 3D rectilinear mesh becomes a co-rectilinear grid
     * (`2DCoRectMesh` or `3DCoRectMesh`; a rectilinear grid through its
     * vertex planes, `2DRectMesh` or `3DRectMesh`, with irregular layouts or
     * a separable map), a mapped mesh a curvilinear grid through its saved
     * vertex images (`2DSMesh` or `3DSMesh`), with a temporal collection
     * when any of its forms is a time series. Forms stored on vertices (node data) or elements (cell
     * data) become attributes: 0-forms, \f$n\f$-forms and the proxies of
     * ProxyReconstruction. A fiber of rank 3 is written as a vector, other
     * ranks as one scalar per component (`name_0`, `name_1`, ...). Forms of
     * degree \f$0 < k < n\f$ are left out: reconstruct their proxies first.
     * The XDMF file references the datasets of this file by path, without
     * copying them. Writes nothing for 1D meshes.
     */
    void write_xdmf(const std::string& path) const;

    /// @brief The underlying PETSc HDF5 viewer, for extra datasets or attributes.
    [[nodiscard]] PetscViewer viewer() const noexcept;

    /// @cond INTERNAL
    struct Impl;
    /// @endcond

private:
    explicit CheckpointFile(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace declib
