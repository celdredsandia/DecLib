// Internal: small helpers over PETSc's HDF5 viewer, and the few HDF5 C calls
// PETSc does not wrap (array attributes, group listings, dataset extents).
// Every function is collective on the viewer's communicator and must be
// called with the same arguments on every rank. Compiled only with HDF5.
#pragma once

#include <span>
#include <string>
#include <vector>

#include <petscviewer.h>

#include "declib/core/types.hpp"

namespace declib::io::detail {

// Scalar and string attributes of the group or dataset at `path` (created
// as a group if it does not exist when writing).
void write_attr(PetscViewer v, const std::string& path, const std::string& name, long long value);
void write_attr(PetscViewer v, const std::string& path, const std::string& name, Real value);
void write_attr(PetscViewer v, const std::string& path, const std::string& name, const std::string& value);
[[nodiscard]] bool has_attr(PetscViewer v, const std::string& path, const std::string& name);
[[nodiscard]] long long read_int_attr(PetscViewer v, const std::string& path, const std::string& name);
[[nodiscard]] Real read_real_attr(PetscViewer v, const std::string& path, const std::string& name);
[[nodiscard]] std::string read_string_attr(PetscViewer v, const std::string& path, const std::string& name);

// One-dimensional array attributes.
void write_array_attr(PetscViewer v, const std::string& path, const std::string& name, std::span<const long long> values);
void write_array_attr(PetscViewer v, const std::string& path, const std::string& name, std::span<const Real> values);
[[nodiscard]] std::vector<long long> read_int_array_attr(PetscViewer v, const std::string& path, const std::string& name);
[[nodiscard]] std::vector<Real> read_real_array_attr(PetscViewer v, const std::string& path, const std::string& name);

[[nodiscard]] bool has_group(PetscViewer v, const std::string& path);
[[nodiscard]] bool has_dataset(PetscViewer v, const std::string& path);

// Names of the child groups (or datasets) of the group at `path`, sorted.
[[nodiscard]] std::vector<std::string> child_groups(PetscViewer v, const std::string& path);
[[nodiscard]] std::vector<std::string> child_datasets(PetscViewer v, const std::string& path);

// Current extent of the dataset at `path`.
[[nodiscard]] std::vector<long long> dataset_dims(PetscViewer v, const std::string& path);

// Shrink the first (time step) dimension of the dataset at `path` to `n`.
void set_first_extent(PetscViewer v, const std::string& path, long long n);

// Every value of a floating-point dataset, read on every rank.
[[nodiscard]] std::vector<Real> read_real_dataset(PetscViewer v, const std::string& path);

// Write a rows x cols integer dataset (created collectively, data from rank 0).
void write_int_dataset(PetscViewer v, const std::string& path, long long rows, long long cols,
                       std::span<const long long> data);

} // namespace declib::io::detail
