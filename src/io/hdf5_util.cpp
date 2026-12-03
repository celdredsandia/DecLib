#ifdef DECLIB_HAVE_HDF5

#include "io/hdf5_util.hpp"

#include <algorithm>

#include <petscviewerhdf5.h>

#include "detail/petsc.hpp"

namespace declib::io::detail {

namespace {

hid_t check(hid_t id, const char* what, const std::string& path)
{
    if (id < 0) throw Error(std::string("HDF5: ") + what + " failed for " + path);
    return id;
}

void check(herr_t e, const char* what, const std::string& path, int)
{
    if (e < 0) throw Error(std::string("HDF5: ") + what + " failed for " + path);
}

hid_t file_of(PetscViewer v)
{
    hid_t f;
    DECLIB_PETSC(PetscViewerHDF5GetFileId(v, &f));
    return f;
}

// An open HDF5 object, closed on scope exit.
struct Object {
    hid_t id = -1;
    explicit Object(hid_t i) : id(i) {}
    Object(const Object&) = delete;
    Object& operator=(const Object&) = delete;
    ~Object()
    {
        if (id >= 0) H5Oclose(id);
    }
};

struct Space {
    hid_t id = -1;
    explicit Space(hid_t i) : id(i) {}
    Space(const Space&) = delete;
    Space& operator=(const Space&) = delete;
    ~Space()
    {
        if (id >= 0) H5Sclose(id);
    }
};

void delete_attr_if_present(PetscViewer v, const std::string& path, const std::string& name)
{
    if (!has_attr(v, path, name)) return;
    Object obj(check(H5Oopen(file_of(v), path.c_str(), H5P_DEFAULT), "H5Oopen", path));
    check(H5Adelete(obj.id, name.c_str()), "H5Adelete", path + "@" + name, 0);
}

void ensure_object(PetscViewer v, const std::string& path)
{
    if (!has_group(v, path) && !has_dataset(v, path)) DECLIB_PETSC(PetscViewerHDF5WriteGroup(v, path.c_str()));
}

template <class T>
void write_array(PetscViewer v, const std::string& path, const std::string& name, std::span<const T> values,
                 hid_t type)
{
    ensure_object(v, path);
    delete_attr_if_present(v, path, name);
    Object obj(check(H5Oopen(file_of(v), path.c_str(), H5P_DEFAULT), "H5Oopen", path));
    const hsize_t n = values.size();
    Space space(check(n ? H5Screate_simple(1, &n, nullptr) : H5Screate(H5S_NULL), "H5Screate", path));
    const hid_t a = check(H5Acreate2(obj.id, name.c_str(), type, space.id, H5P_DEFAULT, H5P_DEFAULT), "H5Acreate2",
                          path + "@" + name);
    if (n) check(H5Awrite(a, type, values.data()), "H5Awrite", path + "@" + name, 0);
    H5Aclose(a);
}

template <class T>
std::vector<T> read_array(PetscViewer v, const std::string& path, const std::string& name, hid_t type)
{
    if (!has_attr(v, path, name)) throw Error("checkpoint file: missing attribute " + path + "@" + name);
    Object obj(check(H5Oopen(file_of(v), path.c_str(), H5P_DEFAULT), "H5Oopen", path));
    const hid_t a = check(H5Aopen(obj.id, name.c_str(), H5P_DEFAULT), "H5Aopen", path + "@" + name);
    Space space(check(H5Aget_space(a), "H5Aget_space", path));
    const hssize_t n = H5Sget_simple_extent_npoints(space.id);
    std::vector<T> out(static_cast<std::size_t>(std::max<hssize_t>(n, 0)));
    if (!out.empty()) check(H5Aread(a, type, out.data()), "H5Aread", path + "@" + name, 0);
    H5Aclose(a);
    return out;
}

std::vector<std::string> children(PetscViewer v, const std::string& path, H5I_type_t want)
{
    std::vector<std::string> out;
    if (!has_group(v, path)) return out;
    const hid_t g = check(H5Gopen2(file_of(v), path.c_str(), H5P_DEFAULT), "H5Gopen2", path);
    H5G_info_t info;
    check(H5Gget_info(g, &info), "H5Gget_info", path, 0);
    for (hsize_t i = 0; i < info.nlinks; ++i) {
        const ssize_t len = H5Lget_name_by_idx(g, ".", H5_INDEX_NAME, H5_ITER_INC, i, nullptr, 0, H5P_DEFAULT);
        if (len < 0) continue;
        std::string name(static_cast<std::size_t>(len), '\0');
        H5Lget_name_by_idx(g, ".", H5_INDEX_NAME, H5_ITER_INC, i, name.data(), static_cast<std::size_t>(len) + 1,
                           H5P_DEFAULT);
        const hid_t o = H5Oopen(g, name.c_str(), H5P_DEFAULT);
        if (o < 0) continue;
        if (H5Iget_type(o) == want) out.push_back(name);
        H5Oclose(o);
    }
    H5Gclose(g);
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace

void write_attr(PetscViewer v, const std::string& path, const std::string& name, long long value)
{
    ensure_object(v, path);
    delete_attr_if_present(v, path, name);
    Object obj(check(H5Oopen(file_of(v), path.c_str(), H5P_DEFAULT), "H5Oopen", path));
    Space space(check(H5Screate(H5S_SCALAR), "H5Screate", path));
    const hid_t a = check(H5Acreate2(obj.id, name.c_str(), H5T_NATIVE_LLONG, space.id, H5P_DEFAULT, H5P_DEFAULT),
                          "H5Acreate2", path + "@" + name);
    check(H5Awrite(a, H5T_NATIVE_LLONG, &value), "H5Awrite", path + "@" + name, 0);
    H5Aclose(a);
}

void write_attr(PetscViewer v, const std::string& path, const std::string& name, Real value)
{
    ensure_object(v, path);
    delete_attr_if_present(v, path, name);
    DECLIB_PETSC(PetscViewerHDF5WriteAttribute(v, path.c_str(), name.c_str(), PETSC_REAL, &value));
}

void write_attr(PetscViewer v, const std::string& path, const std::string& name, const std::string& value)
{
    ensure_object(v, path);
    // PETSc reopens an existing attribute with its old string length, so drop it first.
    delete_attr_if_present(v, path, name);
    DECLIB_PETSC(PetscViewerHDF5WriteAttribute(v, path.c_str(), name.c_str(), PETSC_STRING, value.c_str()));
}

bool has_attr(PetscViewer v, const std::string& path, const std::string& name)
{
    PetscBool has;
    DECLIB_PETSC(PetscViewerHDF5HasAttribute(v, path.c_str(), name.c_str(), &has));
    return has;
}

long long read_int_attr(PetscViewer v, const std::string& path, const std::string& name)
{
    if (!has_attr(v, path, name)) throw Error("checkpoint file: missing attribute " + path + "@" + name);
    Object obj(check(H5Oopen(file_of(v), path.c_str(), H5P_DEFAULT), "H5Oopen", path));
    const hid_t a = check(H5Aopen(obj.id, name.c_str(), H5P_DEFAULT), "H5Aopen", path + "@" + name);
    long long value = 0;
    check(H5Aread(a, H5T_NATIVE_LLONG, &value), "H5Aread", path + "@" + name, 0);
    H5Aclose(a);
    return value;
}

Real read_real_attr(PetscViewer v, const std::string& path, const std::string& name)
{
    if (!has_attr(v, path, name)) throw Error("checkpoint file: missing attribute " + path + "@" + name);
    Real value = 0;
    DECLIB_PETSC(PetscViewerHDF5ReadAttribute(v, path.c_str(), name.c_str(), PETSC_REAL, nullptr, &value));
    return value;
}

std::string read_string_attr(PetscViewer v, const std::string& path, const std::string& name)
{
    if (!has_attr(v, path, name)) throw Error("checkpoint file: missing attribute " + path + "@" + name);
    char* s = nullptr;
    DECLIB_PETSC(PetscViewerHDF5ReadAttribute(v, path.c_str(), name.c_str(), PETSC_STRING, nullptr, &s));
    std::string out(s ? s : "");
    PetscFree(s);
    return out;
}

void write_array_attr(PetscViewer v, const std::string& path, const std::string& name, std::span<const long long> values)
{
    write_array(v, path, name, values, H5T_NATIVE_LLONG);
}

void write_array_attr(PetscViewer v, const std::string& path, const std::string& name, std::span<const Real> values)
{
    write_array(v, path, name, values, H5T_NATIVE_DOUBLE);
}

std::vector<long long> read_int_array_attr(PetscViewer v, const std::string& path, const std::string& name)
{
    return read_array<long long>(v, path, name, H5T_NATIVE_LLONG);
}

std::vector<Real> read_real_array_attr(PetscViewer v, const std::string& path, const std::string& name)
{
    return read_array<Real>(v, path, name, H5T_NATIVE_DOUBLE);
}

bool has_group(PetscViewer v, const std::string& path)
{
    PetscBool has;
    DECLIB_PETSC(PetscViewerHDF5HasGroup(v, path.c_str(), &has));
    return has;
}

bool has_dataset(PetscViewer v, const std::string& path)
{
    PetscBool has;
    DECLIB_PETSC(PetscViewerHDF5HasDataset(v, path.c_str(), &has));
    return has;
}

std::vector<std::string> child_groups(PetscViewer v, const std::string& path) { return children(v, path, H5I_GROUP); }

std::vector<std::string> child_datasets(PetscViewer v, const std::string& path)
{
    return children(v, path, H5I_DATASET);
}

std::vector<long long> dataset_dims(PetscViewer v, const std::string& path)
{
    const hid_t d = check(H5Dopen2(file_of(v), path.c_str(), H5P_DEFAULT), "H5Dopen2", path);
    Space space(check(H5Dget_space(d), "H5Dget_space", path));
    const int nd = H5Sget_simple_extent_ndims(space.id);
    std::vector<hsize_t> dims(static_cast<std::size_t>(std::max(nd, 0)));
    if (nd > 0) H5Sget_simple_extent_dims(space.id, dims.data(), nullptr);
    H5Dclose(d);
    return {dims.begin(), dims.end()};
}

void set_first_extent(PetscViewer v, const std::string& path, long long n)
{
    const hid_t d = check(H5Dopen2(file_of(v), path.c_str(), H5P_DEFAULT), "H5Dopen2", path);
    Space space(check(H5Dget_space(d), "H5Dget_space", path));
    const int nd = H5Sget_simple_extent_ndims(space.id);
    std::vector<hsize_t> dims(static_cast<std::size_t>(std::max(nd, 1)));
    H5Sget_simple_extent_dims(space.id, dims.data(), nullptr);
    dims[0] = static_cast<hsize_t>(n);
    check(H5Dset_extent(d, dims.data()), "H5Dset_extent", path, 0);
    H5Dclose(d);
}

std::vector<Real> read_real_dataset(PetscViewer v, const std::string& path)
{
    const hid_t d = check(H5Dopen2(file_of(v), path.c_str(), H5P_DEFAULT), "H5Dopen2", path);
    Space space(check(H5Dget_space(d), "H5Dget_space", path));
    std::vector<Real> out(static_cast<std::size_t>(std::max<hssize_t>(H5Sget_simple_extent_npoints(space.id), 0)));
    if (!out.empty()) check(H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()), "H5Dread", path, 0);
    H5Dclose(d);
    return out;
}

void write_int_dataset(PetscViewer v, const std::string& path, long long rows, long long cols,
                       std::span<const long long> data)
{
    const auto slash = path.find_last_of('/');
    const std::string parent = slash == 0 ? "/" : path.substr(0, slash);
    if (!has_group(v, parent)) DECLIB_PETSC(PetscViewerHDF5WriteGroup(v, parent.c_str()));
    const hsize_t dims[2] = {static_cast<hsize_t>(rows), static_cast<hsize_t>(cols)};
    Space space(check(H5Screate_simple(2, dims, nullptr), "H5Screate_simple", path));
    const hid_t d = check(H5Dcreate2(file_of(v), path.c_str(), H5T_NATIVE_LLONG, space.id, H5P_DEFAULT, H5P_DEFAULT,
                                     H5P_DEFAULT),
                          "H5Dcreate2", path);
    PetscMPIInt rank;
    MPI_Comm_rank(PetscObjectComm(reinterpret_cast<PetscObject>(v)), &rank);
    if (rank == 0 && rows * cols > 0)
        check(H5Dwrite(d, H5T_NATIVE_LLONG, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data()), "H5Dwrite", path, 0);
    H5Dclose(d);
}

} // namespace declib::io::detail

#endif // DECLIB_HAVE_HDF5
