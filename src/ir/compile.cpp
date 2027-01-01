// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "forms/boundary_grid.hpp"
#include "forms/boundary_writer.hpp"
#include "ir/compile.hpp"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <thread>

#include <petsc/private/petscimpl.h> // PetscObjectStateGet
#include <petscdmstag.h>

#include "declib/core/error.hpp"
#include "declib/core/linked_kernels.hpp"
#include "declib/stag/detail/layout.hpp"
#include "stag/boundary.hpp"
#include "detail/petsc.hpp"
#include "ir/build_config.hpp"
#include "ir/emit.hpp"
#include "ir/evaluate.hpp"
#include "ir/fingerprint.hpp"
#include "ir/kernel_target.hpp"

namespace declib::ir {

namespace fs = std::filesystem;

namespace {

// Defined below, with compile().
std::pair<Scalar, Scalar> value_range(const Field& fd, int dim, unsigned stratum, int comp, MPI_Comm comm);
bool uniform_range(const std::pair<Scalar, Scalar>& r);

std::uint64_t fnv1a(const std::string& s)
{
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

std::string hex(std::uint64_t v)
{
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(v));
    return buf;
}

// Shared objects loaded in this process, by key; never unloaded (kernels
// may run until the process ends).
std::mutex loaded_mutex;
std::map<std::string, void*>& loaded()
{
    static std::map<std::string, void*> m;
    return m;
}

// Kernels linked into the application ahead of time (registered by the
// static initializers of collected sources, see declib/core/linked_kernels.hpp).
struct LinkedProgram {
    int abi = 0;
    std::map<std::string, DeclibStep> kernels;
};
std::mutex linked_mutex;
std::map<std::string, LinkedProgram>& linked()
{
    static std::map<std::string, LinkedProgram> m;
    return m;
}

// The directory collected kernels are written to ("" if none):
// $DECLIB_KERNEL_COLLECT, else the PETSc option -declib_kernels_collect.
std::string collect_dir()
{
    if (const char* d = std::getenv("DECLIB_KERNEL_COLLECT"); d && *d) return d;
    char buf[PETSC_MAX_PATH_LEN] = "";
    PetscBool set = PETSC_FALSE;
    DECLIB_PETSC(PetscOptionsGetString(nullptr, nullptr, "-declib_kernels_collect", buf, sizeof buf, &set));
    return set ? std::string(buf) : std::string();
}

// The longest source, in bytes, that is compiled at run time: the PETSc option -declib_kernels_max_source (0: any; by
// default 100 MB, beyond which a compiler takes tens of gigabytes). Longer ones have no kernel, and the host evaluator
// or the node-by-node evaluation takes their place.
std::size_t max_source()
{
    PetscInt n = 100000000;
    DECLIB_PETSC(PetscOptionsGetInt(nullptr, nullptr, "-declib_kernels_max_source", &n, nullptr));
    return n > 0 ? static_cast<std::size_t>(n) : 0;
}

// What the index of the kernel cache is used for (-declib_kernels_index): off, on, or `verify`, which writes the source
// all the same and throws where the index names another kernel.
enum class IndexUse { Off, On, Verify };
IndexUse index_use()
{
    const char* const names[] = {"off", "on", "verify"};
    PetscInt n = static_cast<PetscInt>(IndexUse::On);
    PetscBool set = PETSC_FALSE;
    DECLIB_PETSC(PetscOptionsGetEList(nullptr, nullptr, "-declib_kernels_index", names, 3, &n, &set));
    return static_cast<IndexUse>(n);
}

// Writes `text` to `path` (under a temporary name, then renamed). Returns an
// empty string on success, else what failed.
std::string write_file(const fs::path& path, const std::string& text)
{
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    if (ec) return "cannot create " + path.parent_path().string() + ": " + ec.message();
    const fs::path tmp = path.string() + "." + std::to_string(::getpid()) + ".tmp";
    {
        std::ofstream out(tmp);
        out << text;
        if (!out) return "cannot write " + tmp.string();
    }
    fs::rename(tmp, path, ec);
    if (ec) return "cannot write " + path.string() + ": " + ec.message();
    return {};
}

// The same unless `path` exists.
std::string write_once(const fs::path& path, const std::string& text)
{
    std::error_code ec;
    return fs::exists(path, ec) ? std::string() : write_file(path, text);
}

// The loops of kernels on the host (DeclibArgs::loop and reduce): Kokkos runs
// one iteration per thread, each a range of the indices, as its static
// schedule divides them.
using HostSpace = Kokkos::DefaultHostExecutionSpace;

struct Ranges {
    long n = 0, parts = 1;
    explicit Ranges(long count) : n(count), parts(std::min<long>(count, HostSpace().concurrency())) {}
    [[nodiscard]] long begin(long part) const { return part * (n / parts) + std::min(part, n % parts); }
    [[nodiscard]] Kokkos::RangePolicy<HostSpace, Kokkos::IndexType<long>> policy() const { return {0, parts}; }
};

void host_loop(long n, void (*body)(const void* f, long begin, long end), const void* f)
{
    if (n <= 0) return;
    const Ranges r(n);
    Kokkos::parallel_for("declib::generated", r.policy(), [=](long t) { body(f, r.begin(t), r.begin(t + 1)); });
    Kokkos::fence();
}

void host_reduce(long n, int op, void (*body)(const void* f, long begin, long end, Scalar* r), const void* f,
                 Scalar* result)
{
    if (n <= 0) return;
    const Ranges r(n);
    const auto run = [=](long t, Scalar& acc) { body(f, r.begin(t), r.begin(t + 1), &acc); };
    if (op == 0)
        Kokkos::parallel_reduce("declib::reduce", r.policy(), run, Kokkos::Sum<Scalar>(*result));
    else if (op == 1)
        Kokkos::parallel_reduce("declib::reduce", r.policy(), run, Kokkos::Max<Scalar>(*result));
    else
        Kokkos::parallel_reduce("declib::reduce", r.policy(), run, Kokkos::Min<Scalar>(*result));
}

// The flags that make the compiler use a precompiled Kokkos header ("" for
// kernels on the host, which do not include it, or when
// it cannot: DECLIB_KERNEL_PCH=0, or the compiler failed to build one, which
// is remembered). The header is built once per compiler and flags, in the
// cache directory.
std::string pch_flags(const KernelBuild& kb, const std::string& dir)
{
    if (host_kernels) return {};
    if (const char* e = std::getenv("DECLIB_KERNEL_PCH"); e && std::string(e) == "0") return {};
    const fs::path pdir = fs::path(dir) / ("pch-" + hex(fnv1a(kb.identity())));
    const fs::path header = pdir / "declib_kokkos.hpp";
    const fs::path gch = pdir / "declib_kokkos.hpp.gch";
    const fs::path failed = pdir / "failed";
    std::error_code ec;
    if (fs::exists(failed, ec)) return {};
    if (!fs::exists(gch, ec)) {
        if (!write_once(header, "#include <Kokkos_Core.hpp>\n").empty()) return {};
        const fs::path tmp = pdir / ("declib_kokkos." + std::to_string(::getpid()) + ".gch");
        const std::string cmd = kb.compiler + " " + kb.flags + " -x c++-header -c '" + header.string() + "' -o '" +
                                tmp.string() + "' > '" + (pdir / "pch.log").string() + "' 2>&1";
        if (std::system(cmd.c_str()) != 0) {
            fs::remove(tmp, ec);
            write_once(failed, cmd + "\n");
            return {};
        }
        fs::rename(tmp, gch, ec);
        if (ec) return {};
    }
    return "-include '" + header.string() + "'";
}

std::atomic<long> rejected{0}; // rejected_kernels()

std::atomic<long> found_by_index{0}; // indexed_kernels()

// Compiles `source` into the shared object `target` (written under a
// temporary name and renamed, so that concurrent processes never load a
// partial file), `parts` files of it at the same time (Emitted::parts).
// Returns an empty string on success, else what failed.
std::string build(const std::string& source, int parts, const std::string& dir, const std::string& name,
                  const fs::path& target, double& seconds)
{
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return "cannot create the kernel cache " + dir + ": " + ec.message();
    const std::string tag = name + "." + std::to_string(::getpid());
    const fs::path src = fs::path(dir) / (name + ".cpp");
    const fs::path tmp_src = fs::path(dir) / (tag + ".cpp");
    const fs::path tmp_so = fs::path(dir) / (tag + ".so");
    const fs::path log = fs::path(dir) / (name + ".log");
    {
        std::ofstream out(tmp_src);
        out << source;
        if (!out) return "cannot write " + tmp_src.string();
    }
    const KernelBuild kb = kernel_build();
    const auto t0 = std::chrono::steady_clock::now();
    const std::string pch = pch_flags(kb, dir);
    const std::string compile = kb.compiler + " " + kb.flags + (pch.empty() ? "" : " " + pch);
    std::string cmd = compile + " -o '" + tmp_so.string() + "' '" + tmp_src.string() + "' " + kb.libs + " > '" +
                      log.string() + "' 2>&1";
    int rc = 0;
    if (parts > 1) {
        // One compiler for each part, as many at a time as there are cores, then the linker.
        std::vector<std::string> objects;
        std::string all;
        for (int q = 1; q <= parts; ++q) {
            objects.push_back((fs::path(dir) / (tag + "." + std::to_string(q) + ".o")).string());
            all += " '" + objects.back() + "'";
        }
        std::vector<int> codes(objects.size(), 0);
        std::atomic<std::size_t> next{0};
        const auto work = [&] {
            for (std::size_t q = next++; q < objects.size(); q = next++)
                codes[q] = std::system((compile + " -c -DDECLIB_PART=" + std::to_string(q + 1) + " -o '" + objects[q] +
                                        "' '" + tmp_src.string() + "' > '" + objects[q] + ".log' 2>&1")
                                           .c_str());
        };
        std::vector<std::thread> workers;
        const auto cores = std::max<std::size_t>(std::thread::hardware_concurrency(), 1);
        while (workers.size() + 1 < std::min(objects.size(), cores)) workers.emplace_back(work);
        work();
        for (auto& w : workers) w.join();
        std::ofstream messages(log);
        for (const auto& o : objects) {
            if (std::ifstream part(o + ".log"); part.peek() != std::ifstream::traits_type::eof()) messages << part.rdbuf();
            fs::remove(o + ".log", ec);
        }
        messages.close();
        for (int code : codes) rc = rc != 0 ? rc : code;
        if (rc == 0) {
            cmd = kb.compiler + " " + kb.flags + " -o '" + tmp_so.string() + "'" + all + " " + kb.libs + " >> '" +
                  log.string() + "' 2>&1";
            rc = std::system(cmd.c_str());
        }
        for (const auto& o : objects) fs::remove(o, ec);
    } else {
        rc = std::system(cmd.c_str());
    }
    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (rc != 0) {
        fs::remove(tmp_so, ec);
        fs::rename(tmp_src, src, ec);
        std::ifstream messages(log);
        for (std::string line; std::getline(messages, line);)
            if (line.find("error:") != std::string::npos) {
                ++rejected;
                break;
            }
        return "compilation failed (" + cmd + "); see " + log.string();
    }
    fs::rename(tmp_src, src, ec);
    fs::rename(tmp_so, target, ec);
    if (ec) return "cannot move the kernel to " + target.string() + ": " + ec.message();
    return {};
}

// Sets the kernel `name` of cp (declib_step_<s>, declib_group_<g>,
// declib_reduce_<s> or declib_fill) to f. False for another name.
bool assign_kernel(CompiledProgram& cp, const std::string& name, DeclibStep f)
{
    auto number = [&](const char* prefix, std::size_t& n) {
        const std::string pre(prefix);
        if (name.compare(0, pre.size(), pre) != 0) return false;
        n = static_cast<std::size_t>(std::stoul(name.substr(pre.size())));
        return true;
    };
    std::size_t n = 0;
    if (number("declib_step_", n) && n < cp.kernel.size())
        cp.kernel[n] = f;
    else if (number("declib_group_", n) && n < cp.group_kernel.size())
        cp.group_kernel[n] = f;
    else if (number("declib_reduce_", n) && n < cp.reduce_kernel.size())
        cp.reduce_kernel[n] = f;
    else if (number("declib_partials_", n) && n < cp.partials_kernel.size()) {
        // declib_partials_<step>, declib_partials_<step>_<pass>
        const std::size_t at = name.find('_', std::string("declib_partials_").size());
        const std::size_t q = at == std::string::npos ? 0 : static_cast<std::size_t>(std::stoul(name.substr(at + 1)));
        auto& passes = cp.partials_kernel[n];
        if (passes.size() <= q) passes.resize(q + 1, nullptr);
        passes[q] = f;
    }
    else if (name == "declib_fill")
        cp.fill_kernel = f;
    else
        return false;
    return true;
}

// Loads `path` (or finds it loaded) and the kernels `names` from it.
std::string load(const std::string& key, const fs::path& path, CompiledProgram& cp,
                 const std::vector<std::string>& names)
{
    void* h = nullptr;
    {
        std::lock_guard<std::mutex> lock(loaded_mutex);
        if (auto it = loaded().find(key); it != loaded().end()) h = it->second;
    }
    if (!h) {
        // The generated code shares the Kokkos libraries the process has loaded.
        h = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            const char* err = ::dlerror();
            return std::string("cannot load ") + path.string() + ": " + (err ? err : "unknown error");
        }
        using Abi = int (*)();
        auto abi = reinterpret_cast<Abi>(::dlsym(h, "declib_kernel_abi"));
        if (!abi || abi() != kernel_abi_version)
            return "the kernel " + path.string() + " has another interface version";
        std::lock_guard<std::mutex> lock(loaded_mutex);
        loaded().emplace(key, h);
    }
    for (const auto& k : names) {
        const std::string sym = k + "_entry";
        auto f = reinterpret_cast<DeclibStep>(::dlsym(h, sym.c_str()));
        if (!f) return "the kernel " + path.string() + " has no " + sym;
        if (!assign_kernel(cp, k, f)) return "unexpected kernel " + k;
    }
    return {};
}

// The error of the lowest rank that has one (empty if none has), on every rank.
std::string first_error(const std::string& err, MPI_Comm comm)
{
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    int root = err.empty() ? size : rank;
    MPI_Allreduce(MPI_IN_PLACE, &root, 1, MPI_INT, MPI_MIN, comm);
    if (root == size) return {};
    std::string msg = rank == root ? err : std::string();
    int n = static_cast<int>(msg.size());
    MPI_Bcast(&n, 1, MPI_INT, root, comm);
    msg.resize(static_cast<std::size_t>(n));
    MPI_Bcast(msg.data(), n, MPI_CHAR, root, comm);
    if (root != 0) msg = "rank " + std::to_string(root) + ": " + msg;
    return msg;
}

} // namespace

const char* to_string(Origin o)
{
    switch (o) {
    case Origin::Linked: return "linked";
    case Origin::Loaded: return "loaded";
    case Origin::Cache: return "cache";
    case Origin::Compiled: return "compiled";
    case Origin::Fallback: return "node by node";
    }
    return "?";
}

namespace {
// The instruction set the compiler targets with `flags` on this host: a
// digest of its predefined macros (__AVX2__, __AVX512F__, ...), which works
// for GCC and Clang alike; /proc/cpuinfo's flags when the compiler does not
// answer. Computed once per compiler and flags.
std::string host_target(const std::string& compiler, const std::string& flags)
{
    static std::mutex mutex;
    static std::map<std::string, std::string> known;
    const std::string what = compiler + " " + flags;
    std::lock_guard<std::mutex> lock(mutex);
    if (auto it = known.find(what); it != known.end()) return it->second;
    std::string macros;
    if (FILE* f = ::popen((what + " -E -dM -x c++ /dev/null 2>/dev/null").c_str(), "r")) {
        char buf[4096];
        std::size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) macros.append(buf, n);
        if (::pclose(f) != 0) macros.clear();
    }
    if (macros.empty()) {
        std::ifstream cpu("/proc/cpuinfo");
        for (std::string line; std::getline(cpu, line);)
            if (line.rfind("flags", 0) == 0 || line.rfind("Features", 0) == 0 || line.rfind("model name", 0) == 0)
                macros += line + "\n";
    }
    // Neither: one key per process, so nothing built here is reused.
    if (macros.empty()) macros = "unknown " + std::to_string(::getpid());
    return known[what] = "native target " + hex(fnv1a(macros));
}
} // namespace

std::string KernelBuild::identity() const
{
    return compiler + " " + flags + (target.empty() ? "" : " " + target);
}

KernelBuild kernel_build()
{
    KernelBuild b;
    b.compiler = DECLIB_KERNEL_CXX;
    b.flags = DECLIB_KERNEL_FLAGS;
    b.libs = DECLIB_KERNEL_LIBS;
    b.available = DECLIB_KERNEL_AVAILABLE != 0;
    if (const char* c = std::getenv("DECLIB_KERNEL_CXX"); c && *c) b.compiler = c;
    if (const char* f = std::getenv("DECLIB_KERNEL_FLAGS"); f && *f) b.flags = f;
    if (const char* l = std::getenv("DECLIB_KERNEL_LIBS")) b.libs = l;
    if (b.flags.find("native") != std::string::npos) b.target = host_target(b.compiler, b.flags);
    return b;
}

std::string kernel_cache_dir()
{
    if (const char* d = std::getenv("DECLIB_KERNEL_CACHE"); d && *d) return d;
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) return (fs::path(x) / "declib" / "kernels").string();
    if (const char* h = std::getenv("HOME"); h && *h) return (fs::path(h) / ".cache" / "declib" / "kernels").string();
    std::error_code ec;
    return (fs::temp_directory_path(ec) / ("declib-kernels-" + std::to_string(::getuid()))).string();
}

CompiledProgram::~CompiledProgram()
{
    for (Vec& v : local)
        if (v) VecDestroy(&v);
    for (auto& [dm, v] : zero_exterior_)
        if (v) VecDestroy(&v);
    for (auto& [f, s] : spread_) VecDestroy(&s.vec);
}

Vec CompiledProgram::local_of(int f, const Form& x) const
{
    const Field& fd = program.field(f);
    if (!on_boundary(fd)) return x.local_vec();
    Spread& s = spread_[f];
    PetscObjectId id = 0;
    PetscObjectState state = 0;
    DECLIB_PETSC(PetscObjectGetId(reinterpret_cast<PetscObject>(x.global_vec()), &id));
    DECLIB_PETSC(PetscObjectStateGet(reinterpret_cast<PetscObject>(x.global_vec()), &state));
    if (s.vec && s.id == id && s.state == state) return s.vec;
    if (!s.vec) {
        DECLIB_PETSC(DMCreateLocalVector(fd.dm, &s.vec));
        DECLIB_PETSC(VecSet(s.vec, 0));
    }
    detail::spread_boundary(*fd.space, x.global_vec(), s.vec);
    s.id = id;
    s.state = state;
    return s.vec;
}

bool CompiledProgram::exterior_read(int f) const
{
    if (exterior_read_.empty()) {
        exterior_read_.assign(program.fields().size(), 0);
        for (const auto& a : program.accesses())
            if (a.exterior) exterior_read_[static_cast<std::size_t>(a.field)] = 1;
    }
    return exterior_read_[static_cast<std::size_t>(f)] != 0;
}

Vec CompiledProgram::zero_exterior(DM dm) const
{
    Vec& v = zero_exterior_[dm];
    if (!v) {
        DECLIB_PETSC(DMCreateLocalVector(dm, &v));
        DECLIB_PETSC(VecSet(v, 0));
    }
    return v;
}

int CompiledProgram::kernels() const
{
    if (origin == Origin::Fallback) return 0;
    int n = 0;
    for (bool k : lowered) n += k ? 1 : 0;
    return n;
}

namespace {

using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
using View = Kokkos::View<PetscScalar*, MemSpace>;

} // namespace

namespace {
std::atomic<long> launches{0};
std::atomic<long> left_out{0};
} // namespace

long kernel_launches() noexcept { return launches; }

long launches_left_out() noexcept { return left_out; }

void count_launch_left_out() noexcept { ++left_out; }

long rejected_kernels() noexcept { return rejected; }

long indexed_kernels() noexcept { return found_by_index; }

namespace {

// The form of field f: one of `inputs`, or one the lowerings hold (Program::add_held_form()). Null: neither.
const Form* form_among(const Program& p, const std::vector<std::pair<int, const Form*>>& inputs, int f)
{
    for (const auto& [g, x] : inputs)
        if (g == f) return x;
    const Field& fd = p.field(f);
    return fd.role == Role::Parameter && fd.node == -1 ? fd.form : nullptr;
}

} // namespace

void CompiledProgram::launch(DeclibStep fn, const std::vector<std::pair<int, const Form*>>& inputs,
                             const std::vector<std::pair<int, Form*>>& outs,
                             const std::vector<const Statement*>& statements, Scalar* fill_values,
                             const long* fill_base, Scalar* reduce_result, int reduce_which, const Separate* alone) const
{
    ++launches;
    const auto& fields = program.fields();
    std::vector<DeclibIn> in(fields.size(), DeclibIn{nullptr, {0, 0, 0}, {1, 1, 1}, nullptr});
    std::vector<std::pair<Vec, ConstView>> views;
    auto view_of = [&](Vec v) -> const Scalar* {
        for (const auto& pv : views)
            if (pv.first == v) return pv.second.data();
        ConstView view;
        DECLIB_PETSC(VecGetKokkosView(v, &view));
        views.emplace_back(v, view);
        return view.data();
    };
    auto open = [&](int f, Vec v, Vec e = nullptr) {
        DeclibIn& d = in[static_cast<std::size_t>(f)];
        if (d.x || !is_stag(fields[static_cast<std::size_t>(f)].dm)) return;
        d.x = view_of(v);
        if (exterior_read(f)) d.e = view_of(e ? e : zero_exterior(fields[static_cast<std::size_t>(f)].dm));
        const auto l = stag::detail::local_layout(fields[static_cast<std::size_t>(f)].dm);
        for (int a = 0; a < 3; ++a) {
            d.g0[a] = l.g0[a];
            d.gn[a] = l.gn[a];
        }
    };
    for (const auto& [f, l] : guard_boxes) {
        DeclibIn& d = in[static_cast<std::size_t>(f)];
        std::copy(l.first.begin(), l.first.end(), d.g0);
        std::copy(l.second.begin(), l.second.end(), d.gn);
    }
    for (const auto& [f, x] : inputs)
        if (is_stag(fields[static_cast<std::size_t>(f)].dm)) open(f, local_of(f, *x), x->exterior_vec());
    // Forms the lowerings hold (Program::add_held_form()).
    for (std::size_t f = 0; f < fields.size(); ++f)
        if (fields[f].role == Role::Parameter && fields[f].node == -1 && fields[f].form)
            open(static_cast<int>(f), local_of(static_cast<int>(f), *fields[f].form), fields[f].form->exterior_vec());
    for (std::size_t f = 0; f < fields.size(); ++f) {
        if (fields[f].role != Role::Coefficient) continue;
        if (uniform_state[f] != -1) {
            // A uniform coefficient that changed: its scalars again (it must stay uniform).
            PetscObjectState now = 0;
            DECLIB_PETSC(PetscObjectStateGet(reinterpret_cast<PetscObject>(fields[f].vec), &now));
            if (now != uniform_state[f]) {
                for (const auto& [k, i] : program.uniforms()) {
                    if (std::get<0>(k) != static_cast<int>(f)) continue;
                    const auto r = value_range(fields[f], program.dimension(), std::get<1>(k), std::get<2>(k), comm);
                    if (!uniform_range(r))
                        throw Error("ir::compile: coefficient " + fields[f].name + " (" + fields[f].what +
                                    ") was uniform when the kernels were generated and no longer is; build the "
                                    "operator again");
                    scalars[static_cast<std::size_t>(i)] = r.second;
                }
                uniform_state[f] = now;
            }
        }
        if (!fields[f].local) {
            // Refresh the ghosted copy when the coefficient changed since.
            PetscObjectState now = 0;
            DECLIB_PETSC(PetscObjectStateGet(reinterpret_cast<PetscObject>(fields[f].vec), &now));
            if (now != state[f]) {
                DECLIB_PETSC(DMGlobalToLocal(fields[f].dm, fields[f].vec, INSERT_VALUES, local[f]));
                state[f] = now;
            }
        }
        open(static_cast<int>(f), fields[f].local ? fields[f].vec : local[f]);
    }
    DeclibArgs a{};
    a.in = in.data();
    std::vector<DeclibOut> out(outs.size());
    std::vector<View> yv(outs.size());
    // Outputs with a data part: their cells outside the domain are written
    // into the ghosted local vector (an owned-value scatter leaves them).
    // Opened before the global vectors (refreshing the local vector reads them).
    const auto input_of = [&](int f) { return form_among(program, inputs, f); };
    const auto field_of = [&](int f) -> const Field& {
        return alone && alone->output == f ? alone->out : fields[static_cast<std::size_t>(f)];
    };
    std::vector<View> dv(outs.size());
    std::vector<Vec> dvec(outs.size(), nullptr);
    for (std::size_t o = 0; o < outs.size(); ++o) {
        const Field& fd = field_of(outs[o].first);
        out[o].data = nullptr;
        if (!fd.written_outside) continue;
        if (!keeps_data_part(fd, input_of)) {
            outs[o].second->clear_data();
            continue;
        }
        dvec[o] = detail::FormBoundaryWriter::cleared(*outs[o].second);
        DECLIB_PETSC(VecGetKokkosView(dvec[o], &dv[o]));
        out[o].data = dv[o].data();
        const auto l = stag::detail::local_layout(fd.dm);
        for (int i = 0; i < 3; ++i) {
            out[o].g0[i] = l.g0[i];
            out[o].gn[i] = l.gn[i];
        }
    }
    // Outputs with exterior values: written into the form's exterior values,
    // or cleared when none of the forms they are copied from has any.
    std::vector<View> ev(outs.size());
    std::vector<Vec> evec(outs.size(), nullptr);
    for (std::size_t o = 0; o < outs.size(); ++o) {
        const Field& fd = field_of(outs[o].first);
        out[o].ext = nullptr;
        if (!fd.written_exterior) continue;
        if (!keeps_exterior(fd, input_of)) {
            outs[o].second->clear_exterior_values();
            continue;
        }
        evec[o] = outs[o].second->exterior_vec_mut();
        // Statements at the boundary alone leave the other exterior values zero.
        for (const Statement* st : statements)
            if (st->field == outs[o].first && st->region.kind == Region::Kind::ExteriorBoundary) {
                DECLIB_PETSC(VecZeroEntries(evec[o]));
                break;
            }
        DECLIB_PETSC(VecGetKokkosView(evec[o], &ev[o]));
        out[o].ext = ev[o].data();
        if (!dvec[o]) {
            const auto l = stag::detail::local_layout(fd.dm);
            for (int i = 0; i < 3; ++i) {
                out[o].g0[i] = l.g0[i];
                out[o].gn[i] = l.gn[i];
            }
        }
    }
    std::vector<Vec> yvec(outs.size(), nullptr); // their global values; those of a form on the boundary on the grid
    for (std::size_t o = 0; o < outs.size(); ++o) {
        const Field& fd = fields[static_cast<std::size_t>(outs[o].first)];
        DM dm = fd.dm;
        if (on_boundary(fd)) DECLIB_PETSC(DMGetGlobalVector(dm, &yvec[o]));
        else yvec[o] = outs[o].second->global_vec();
        const auto ol = stag::detail::owned_layout(dm);
        for (int i = 0; i < 3; ++i) {
            out[o].lo[i] = ol.lo[i];
            out[o].n[i] = ol.n[i];
        }
        for (int m = 0; m < 8; ++m) out[o].dofs[m] = ol.dofs[m];
        out[o].row[0] = ol.row[0];
        out[o].row[1] = ol.row[1];
        out[o].plane = ol.plane;
        DECLIB_PETSC(VecGetKokkosViewWrite(yvec[o], &yv[o]));
        out[o].y = yv[o].data();
    }
    a.out = out.data();
    std::vector<DeclibBox> boxes;
    auto add_box = [&](DM dm, unsigned stratum) {
        const auto b = stag::detail::owned_cells(dm, stratum);
        DeclibBox db{};
        for (int i = 0; i < 3; ++i) {
            db.lo[i] = b.lo[i];
            db.hi[i] = b.hi[i];
        }
        boxes.push_back(db);
    };
    for (const Statement* st : statements) {
        DM dm = fields[static_cast<std::size_t>(st->field)].dm;
        if (st->region.kind == Region::Kind::Exterior || st->region.kind == Region::Kind::ExteriorBoundary) {
            const auto l = stag::detail::local_layout(dm);
            DeclibBox db{};
            for (int i = 0; i < 3; ++i) {
                db.lo[i] = static_cast<int>(l.g0[i]);
                db.hi[i] = static_cast<int>(l.g0[i] + l.gn[i]);
            }
            boxes.push_back(db);
        } else if (st->region.kind == Region::Kind::Outside) {
            const auto b = outside_box(fields[static_cast<std::size_t>(st->field)]);
            DeclibBox db{};
            for (int i = 0; i < 3; ++i) {
                db.lo[i] = b.lo[i];
                db.hi[i] = b.hi[i];
            }
            boxes.push_back(db);
        } else {
            add_box(dm, st->stratum);
        }
    }
    if (fill_values)
        for (const auto& r : program.fill())
            add_box(fields[static_cast<std::size_t>(program.fill_field())].dm, r.stratum);
    a.box = boxes.data();
    // The exterior flags of the inputs (Program::exterior_flag()).
    for (const auto& [s, f] : program.exterior_flags())
        for (const auto& [g, x] : inputs)
            if (g == f) scalars[static_cast<std::size_t>(s)] = x->has_exterior_values() ? Scalar(1) : Scalar(0);
    // Those of the forms the lowerings hold.
    for (const auto& [s, f] : program.exterior_flags()) {
        const Field& fd = fields[static_cast<std::size_t>(f)];
        if (fd.role == Role::Parameter && fd.node == -1 && fd.form)
            scalars[static_cast<std::size_t>(s)] = fd.form->has_exterior_values() ? Scalar(1) : Scalar(0);
    }
    a.scalars = scalars.data();
    a.tables = tables.data();
    a.tile[0] = tile[0];
    a.tile[1] = tile[1];
    if (host_kernels) {
        a.loop = host_loop;
        a.reduce = host_reduce;
    }
    {
        PetscInt N[3] = {1, 1, 1};
        const int nf = fill_values ? program.fill_field() : outs.empty() ? statements.front()->field : outs.front().first;
        DM dm = fields[static_cast<std::size_t>(nf)].dm;
        DECLIB_PETSC(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
        for (int i = 0; i < 3; ++i) a.N[i] = static_cast<int>(N[i]);
    }
    if (fill_values) {
        const DeclibFill f{a, fill_values, fill_base};
        fn(&f);
    } else if (reduce_result) {
        const DeclibReduce r{a, reduce_result, reduce_which};
        fn(&r);
    } else {
        fn(&a);
    }
    for (std::size_t o = 0; o < outs.size(); ++o) {
        if (dvec[o]) {
            DECLIB_PETSC(VecRestoreKokkosView(dvec[o], &dv[o]));
        }
        if (evec[o]) {
            DECLIB_PETSC(VecRestoreKokkosView(evec[o], &ev[o]));
            if (fields[static_cast<std::size_t>(outs[o].first)].exterior_beside)
                stag::detail::share_exterior(fields[static_cast<std::size_t>(outs[o].first)].dm, evec[o]);
            // Exterior values at the boundary in gather form over the owned points: the copies summed.
            for (const Statement* st : statements)
                if (st->field == outs[o].first && st->region.kind == Region::Kind::ExteriorBoundary) {
                    stag::detail::fold_exterior(fields[static_cast<std::size_t>(outs[o].first)].dm, evec[o]);
                    break;
                }
        }
        DECLIB_PETSC(VecRestoreKokkosViewWrite(yvec[o], &yv[o]));
        const Field& fd = fields[static_cast<std::size_t>(outs[o].first)];
        if (on_boundary(fd)) {
            detail::gather_boundary(*fd.space, yvec[o], outs[o].second->global_vec());
            DECLIB_PETSC(DMRestoreGlobalVector(fd.dm, &yvec[o]));
        }
    }
    for (auto& pv : views) DECLIB_PETSC(VecRestoreKokkosView(pv.first, &pv.second));
    views.clear();
    for (std::size_t o = 0; o < outs.size(); ++o) {
        if (!dvec[o]) continue;
        // Gather form: every copy of an outside cell holds its full value (no
        // fold), or with DataWrite::fold the sum over the owned forward points
        // (the copies summed here); faces: ghost copies and corners completed
        // (ir::finish_data_part).
        if (fields[static_cast<std::size_t>(outs[o].first)].outside_fold)
            stag::detail::fold_outside(fields[static_cast<std::size_t>(outs[o].first)].dm, dvec[o]);
        finish_data_part(field_of(outs[o].first), *outs[o].second, input_of);
    }
    calls.check(comm);
}

CompiledProgram::Reads CompiledProgram::reads_of(const std::vector<Statement>& statements) const
{
    Reads r;
    std::map<int, int> field_of; // the scalars that launch() sets from fields
    for (const auto& [s, f] : program.exterior_flags()) field_of[s] = f;
    for (const auto& [k, s] : program.uniforms()) field_of[s] = std::get<0>(k);
    RefSet seen;
    std::vector<Ref> next;
    for (const auto& t : statements) next.push_back(t.value);
    while (!next.empty()) {
        const Ref x = next.back();
        next.pop_back();
        if (x < 0 || !seen.insert(x)) continue;
        const Node& n = program.node(x);
        if (n.op == Op::Read) r.fields.insert(program.accesses()[static_cast<std::size_t>(n.index)].field);
        if (n.op == Op::Scalar) {
            if (const auto it = field_of.find(n.index); it != field_of.end()) r.fields.insert(it->second);
            else r.scalars.insert(n.index);
        }
        r.calls = r.calls || n.op == Op::Call;
        for (Ref c : operands(n)) next.push_back(c);
    }
    return r;
}

CompiledProgram::Reads CompiledProgram::reads_of(const Step& s, const Reduction& r) const
{
    std::vector<Statement> values = r.terms;
    for (std::size_t t = 0; t < values.size(); ++t) values[t].value = term_value(s, r, t);
    return reads_of(values);
}

CompiledProgram::Reads CompiledProgram::reads_of(const Step& s) const
{
    std::vector<Statement> all = s.statements;
    all.insert(all.end(), s.locals.begin(), s.locals.end());
    for (const auto& q : s.reductions) all.insert(all.end(), q.terms.begin(), q.terms.end());
    Reads r = reads_of(all);
    for (const auto& q : s.reductions) {
        r.scalars.erase(q.scalar);
        if (q.op == Reduce::Component) r.fields.insert(q.field);
    }
    std::erase_if(r.fields, [&](int g) { return program.field(g).node <= -2; });
    return r;
}

void CompiledProgram::release_expressions()
{
    for (std::size_t i = 0; i < program.steps().size(); ++i) {
        const Step& st = program.steps()[i];
        const int s = static_cast<int>(i);
        if (!st.lowered) continue;
        step_reads_.try_emplace(s, reads_of(st));
        for (std::size_t ri = 0; ri < st.reductions.size(); ++ri)
            if (st.reductions[ri].op != Reduce::Component)
                reduced_at_.try_emplace({s, ri}, reads_of(st, st.reductions[ri]), Revision{});
        if (!st.stored) continue;
        const auto& passes = program.passes_of(s);
        for (std::size_t q = 0; q < passes.size(); ++q)
            stored_at_.try_emplace({s, q}, reads_of(passes[q].statements), Revision{});
    }
    steps_tried = true; // ensure_step_kernels() has nothing left to write them from
    program.release_expressions();
}

CompiledProgram::Revision CompiledProgram::revision(const Reads& reads,
                                                    const std::vector<std::pair<int, const Form*>>& inputs,
                                                    const FormOf& value_of) const
{
    Revision out{1}; // not empty: values that read nothing (a count of the points) are computed once too
    const auto add_vec = [&](Vec v) {
        PetscObjectId id = 0;
        PetscObjectState state = 0;
        DECLIB_PETSC(PetscObjectGetId(reinterpret_cast<PetscObject>(v), &id));
        DECLIB_PETSC(PetscObjectStateGet(reinterpret_cast<PetscObject>(v), &state));
        out.push_back(static_cast<std::uint64_t>(id));
        out.push_back(static_cast<std::uint64_t>(state));
    };
    const auto add_form = [&](const Form& x) {
        add_vec(x.global_vec());
        out.push_back(static_cast<std::uint64_t>(x.state())); // with its boundary data and exterior values
        out.push_back((x.has_boundary_values() ? 1u : 0u) | (x.has_exterior_values() ? 2u : 0u));
    };
    std::set<int> fields, scalars;
    const std::function<void(const Reads&)> visit = [&](const Reads& r) {
        scalars.insert(r.scalars.begin(), r.scalars.end());
        if (r.calls) out.push_back(++launch_with_calls_);
        for (int f : r.fields) {
            if (!fields.insert(f).second) continue;
            const Field& fd = program.field(f);
            if (fd.role == Role::Coefficient) {
                add_vec(fd.vec);
                continue;
            }
            const int s = value_of && fd.role == Role::Value && fd.node >= 0
                              ? step_of_node[static_cast<std::size_t>(fd.node)]
                              : -1;
            if (s >= 0 && program.steps()[static_cast<std::size_t>(s)].lowered) {
                // Computed by an earlier step: what its statements and reductions read.
                const auto [it, fresh] = step_reads_.try_emplace(s);
                if (fresh) it->second = reads_of(program.steps()[static_cast<std::size_t>(s)]);
                visit(it->second);
                continue;
            }
            const Form* x = form_among(program, inputs, f);
            if (!x) {
                const auto it = stored_.find(f);
                x = it != stored_.end() ? it->second.get() : value_of && fd.node >= 0 ? value_of(f) : nullptr;
            }
            if (x) add_form(*x);
            else out.push_back(static_cast<std::uint64_t>(f));
        }
    };
    visit(reads);
    for (int k : scalars) out.push_back(std::bit_cast<std::uint64_t>(static_cast<double>(PetscRealPart(this->scalars[static_cast<std::size_t>(k)]))));
    return out;
}

void CompiledProgram::reduce(int s, const std::vector<std::pair<int, const Form*>>& inputs, const FormOf& value_of,
                             bool stored) const
{
    const Step& st = program.steps()[static_cast<std::size_t>(s)];
    if (st.reductions.empty()) return;
    const auto& fields = program.fields();
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(fields[static_cast<std::size_t>(st.output)].dm));
    const std::size_t first = reductions_first(st);
    for (std::size_t ri = stored ? first : 0; ri < (stored ? st.reductions.size() : first); ++ri) {
        const Reduction& r = st.reductions[ri];
        Scalar v = 0;
        if (static_cast<std::size_t>(s) < same_reduction.size() && same_reduction[static_cast<std::size_t>(s)][ri].first >= 0) {
            // Computed by an earlier step of this evaluation.
            const auto [s2, r2] = same_reduction[static_cast<std::size_t>(s)][ri];
            const Reduction& o = program.steps()[static_cast<std::size_t>(s2)].reductions[static_cast<std::size_t>(r2)];
            scalars[static_cast<std::size_t>(r.scalar)] = scalars[static_cast<std::size_t>(o.scalar)];
            continue;
        }
        if (r.op == Reduce::Component) {
            // Every rank holds every entry of a GlobalSpace form.
            const Form* x = nullptr;
            for (const auto& [f, form] : inputs)
                if (f == r.field) x = form;
            if (!x) throw Error("ir::CompiledProgram: the reductions of " + st.name + " read a field they do not take");
            const PetscScalar* a = nullptr;
            DECLIB_PETSC(VecGetArrayRead(x->local_vec(), &a));
            v = a[r.index];
            DECLIB_PETSC(VecRestoreArrayRead(x->local_vec(), &a));
        } else {
            const auto [kept, fresh] = reduced_at_.try_emplace({s, ri});
            auto& [reads, at] = kept->second;
            if (fresh) reads = reads_of(st, r);
            Revision now = revision(reads, inputs, value_of);
            if (now == at) continue; // `scalars` has it
            at = std::move(now);
            std::vector<const Statement*> terms;
            for (const auto& t : r.terms) terms.push_back(&t);
            if (terms.empty()) {
                v = r.op == Reduce::Sum   ? Scalar(0)
                    : r.op == Reduce::Max ? -std::numeric_limits<Scalar>::infinity()
                                          : std::numeric_limits<Scalar>::infinity();
            } else {
                launch(reduce_kernel[static_cast<std::size_t>(s)], inputs, {}, terms, nullptr, nullptr, &v,
                       static_cast<int>(ri));
            }
            MPI_Op op = r.op == Reduce::Sum ? MPI_SUM : r.op == Reduce::Max ? MPI_MAX : MPI_MIN;
            MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPIU_SCALAR, op, comm);
        }
        scalars[static_cast<std::size_t>(r.scalar)] = v;
    }
}

void CompiledProgram::share_reductions()
{
    const auto& steps = program.steps();
    const auto& fields = program.fields();
    same_reduction.assign(steps.size(), {});
    auto same = [&](const Reduction& a, const Reduction& b) {
        if (a.op != b.op || a.op == Reduce::Component || a.terms.size() != b.terms.size()) return false;
        for (std::size_t t = 0; t < a.terms.size(); ++t) {
            const Statement &x = a.terms[t], &y = b.terms[t];
            // The same expression over the same points.
            if (x.value != y.value || x.stratum != y.stratum || x.component != y.component ||
                x.region.kind != y.region.kind ||
                fields[static_cast<std::size_t>(x.field)].dm != fields[static_cast<std::size_t>(y.field)].dm)
                return false;
        }
        return true;
    };
    for (std::size_t s = 0; s < steps.size(); ++s) {
        same_reduction[s].assign(steps[s].reductions.size(), {-1, -1});
        if (s >= lowered.size() || !lowered[s]) continue;
        for (std::size_t ri = 0; ri < steps[s].reductions.size(); ++ri)
            for (std::size_t s2 = 0; s2 < s && same_reduction[s][ri].first < 0; ++s2) {
                // Only steps with kernels compute their reductions (the others run node by node).
                if (!lowered[s2]) continue;
                for (std::size_t r2 = 0; r2 < steps[s2].reductions.size(); ++r2)
                    if (same_reduction[s2][r2].first < 0 && same(steps[s].reductions[ri], steps[s2].reductions[r2])) {
                        same_reduction[s][ri] = {static_cast<int>(s2), static_cast<int>(r2)};
                        break;
                    }
            }
    }
}

void CompiledProgram::store_temporaries(int s, std::vector<std::pair<int, const Form*>>& inputs,
                                        const FormOf& value_of, const Separate* alone) const
{
    const Step& st = alone ? alone->step : program.steps()[static_cast<std::size_t>(s)];
    if (!st.stored) return;
    const auto& passes = alone ? alone->passes : program.passes_of(s);
    const auto& kernels = alone ? alone->partials : partials_kernel[static_cast<std::size_t>(s)];
    auto& storage = alone ? stored_alone_ : stored_;
    // The temporaries that serve only exterior values or outside cells are left out when the output keeps none:
    // launch() then leaves out the statements that read them.
    const Field& out = alone ? alone->out : program.field(st.output);
    const auto input_of = [&](int f) { return form_among(program, inputs, f); };
    const unsigned kept = StoredPass::Owned |
                          (out.written_outside && keeps_data_part(out, input_of) ? StoredPass::Outside : 0u) |
                          (out.written_exterior && keeps_exterior(out, input_of) ? StoredPass::Exterior : 0u);
    for (std::size_t q = 0; q < passes.size(); ++q) {
        if (!(passes[q].serves & kept)) continue;
        const DeclibStep fn = q < kernels.size() ? kernels[q] : nullptr;
        if (!fn) throw Error("ir::CompiledProgram: no kernel for the values node " + std::to_string(st.node) + " (" +
                             st.name + ") stores first");
        // In the order of the kernel's output slots (emit()).
        std::vector<std::pair<int, Form*>> outs;
        std::vector<const Statement*> sts;
        for (const auto& t : passes[q].statements) {
            sts.push_back(&t);
            if (std::find_if(outs.begin(), outs.end(), [&](const auto& o) { return o.first == t.field; }) != outs.end())
                continue;
            auto& form = storage[t.field];
            if (!form) {
                form = std::make_unique<Form>(program.field(t.field).space);
                DECLIB_PETSC(VecZeroEntries(form->global_vec())); // the kernels leave out zeros away from walls
            }
            outs.emplace_back(t.field, form.get());
        }
        const auto [entry, fresh] = (alone ? stored_alone_at_ : stored_at_).try_emplace({s, q});
        auto& [reads, at] = entry->second;
        if (fresh) reads = reads_of(passes[q].statements);
        if (Revision now = revision(reads, inputs, value_of); now != at) {
            launch(fn, inputs, outs, sts);
            at = std::move(now);
        }
        for (const auto& [f, form] : outs) inputs.emplace_back(f, form);
    }
}

bool CompiledProgram::run(int node, const std::vector<const Form*>& x, Form& y) const
{
    if (node < 0 || static_cast<std::size_t>(node) >= step_of_node.size()) return false;
    const int s = step_of_node[static_cast<std::size_t>(node)];
    if (s < 0 || !kernel[static_cast<std::size_t>(s)]) return false;
    const auto single = separate.find(s);
    const Separate* alone = single == separate.end() ? nullptr : &single->second;
    const Step& st = alone ? alone->step : program.steps()[static_cast<std::size_t>(s)];
    std::vector<std::pair<int, const Form*>> inputs;
    for (std::size_t c = 0; c < st.inputs.size(); ++c) inputs.emplace_back(st.inputs[c], x[c]);
    std::vector<const Statement*> sts;
    for (const auto& t : st.statements) sts.push_back(&t);
    reduce(s, inputs, nullptr, false);
    store_temporaries(s, inputs, nullptr, alone);
    reduce(s, inputs, nullptr, true);
    launch(kernel[static_cast<std::size_t>(s)], inputs, {{st.output, &y}}, sts, nullptr, nullptr, nullptr, 0, alone);
    return true;
}

void CompiledProgram::run_group(int g, const std::vector<const Form*>& val, const std::vector<Form*>& own) const
{
    const Group& G = plan.groups[static_cast<std::size_t>(g)];
    const auto& fields = program.fields();
    const FormOf value_of = [&](int f) { return val[static_cast<std::size_t>(fields[static_cast<std::size_t>(f)].node)]; };
    std::vector<std::pair<int, const Form*>> inputs;
    for (const auto& [f, r] : G.reads) {
        const Field& fd = fields[static_cast<std::size_t>(f)];
        if (fd.role == Role::Coefficient || fd.node == -1) continue; // opened by launch()
        if (fd.node <= -2) continue;                                   // stored temporaries: store_temporaries()
        inputs.emplace_back(f, val[static_cast<std::size_t>(fd.node)]);
    }
    std::vector<std::pair<int, Form*>> outs;
    for (int f : G.writes)
        outs.emplace_back(f, own[static_cast<std::size_t>(fields[static_cast<std::size_t>(f)].node)]);
    std::vector<const Statement*> sts;
    for (int s : G.steps) {
        const Step& st = program.steps()[static_cast<std::size_t>(s)];
        if (std::find(G.writes.begin(), G.writes.end(), st.output) != G.writes.end())
            for (const auto& t : st.statements) sts.push_back(&t);
        std::vector<std::pair<int, const Form*>> rin;
        // The reductions of all steps run before the kernel: they read no value of the group (plan_groups). An
        // argument that nothing reads may be null (OwnStatements).
        if (!st.reductions.empty())
            for (int f : st.inputs) {
                const bool member = std::any_of(G.steps.begin(), G.steps.end(), [&](int m) {
                    return program.steps()[static_cast<std::size_t>(m)].output == f;
                });
                const Form* x = val[static_cast<std::size_t>(fields[static_cast<std::size_t>(f)].node)];
                if (x && !member) rin.emplace_back(f, x);
            }
        reduce(s, rin, value_of, false);
        const auto graph_inputs = static_cast<std::ptrdiff_t>(inputs.size());
        store_temporaries(s, inputs, value_of);
        rin.insert(rin.end(), inputs.begin() + graph_inputs, inputs.end());
        reduce(s, rin, value_of, true);
    }
    // Nothing reads the values of a step whose data the steps after it compute themselves (MemberData).
    if (outs.empty()) return;
    launch(group_kernel[static_cast<std::size_t>(g)], inputs, outs, sts);
}

bool CompiledProgram::run_fill(const std::vector<std::pair<int, const Form*>>& inputs, Scalar* values,
                               const std::vector<long>& base) const
{
    if (!fill_kernel) return false;
    // The reductions the entries read (GeneratedJacobian::build()).
    for (std::size_t s = 0; s < program.steps().size(); ++s) reduce(static_cast<int>(s), inputs, nullptr, false);
    launch(fill_kernel, inputs, {}, {}, values, base.data());
    return true;
}

namespace {

// Where a translation unit's kernels came from.
struct Obtained {
    Origin origin = Origin::Fallback;
    std::string key;       // the cache key, or the linked key
    bool too_long = false; // no kernels: longer than -declib_kernels_max_source
    std::string message;   // the error (Fallback), or where the kernels are
    std::string collected; // where the source was collected for linking ("" if not)
    double seconds = 0;    // time spent compiling (rank 0)
};

// Sets the kernels `names` in cp from those linked into the application under `key`. False if a rank lacks one.
// Collective on `comm`.
bool find_linked(const std::string& key, const std::vector<std::string>& names, CompiledProgram& cp, MPI_Comm comm)
{
    int found = 1;
    std::vector<DeclibStep> fn;
    {
        std::lock_guard<std::mutex> lock(linked_mutex);
        auto it = linked().find(key);
        found = it != linked().end() && it->second.abi == kernel_abi_version;
        for (std::size_t k = 0; found && k < names.size(); ++k) {
            auto f = it->second.kernels.find(names[k]);
            found = f != it->second.kernels.end() && f->second;
            if (found) fn.push_back(f->second);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &found, 1, MPI_INT, MPI_MIN, comm);
    for (std::size_t k = 0; found && k < names.size(); ++k) assign_kernel(cp, names[k], fn[k]);
    return found;
}

// How kernels are built, for the cache key and the index.
std::string build_text(const KernelBuild& kb)
{
    return kb.identity() + " " + kb.libs + " abi " + std::to_string(kernel_abi_version);
}

// The cache key of a source.
std::string kernel_key(const std::string& source, const KernelBuild& kb)
{
    return hex(fnv1a(source + "\n// " + build_text(kb)));
}

// Whether the kernel `key` is loaded in this process.
bool is_loaded(const std::string& key)
{
    std::lock_guard<std::mutex> lock(loaded_mutex);
    return loaded().count(key) > 0;
}

// The kernels of the unit `e`, set in cp (assign_kernel): written for
// linking when collecting, then found linked into the application, loaded,
// in the cache, or compiled (rank 0 of `comm`, or each rank whose file
// system does not see rank 0's file). Collective on `comm`; every rank gets
// the same result. On a failure the kernels of the unit stay null.
Obtained obtain(const Emitted& e, CompiledProgram& cp, MPI_Comm comm)
{
    Obtained o;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    // Collection for linking ahead of time: rank 0 writes the source, also
    // when it cannot compile it.
    if (const std::string cdir = collect_dir(); !cdir.empty()) {
        std::string err;
        const fs::path cpath = fs::path(cdir) / (e.linked_key + ".cpp");
        if (rank == 0) err = write_once(cpath, e.linked_source);
        err = first_error(err, comm);
        o.collected = err.empty() ? cpath.string() : "not collected: " + err;
    }
    // Kernels linked into the application come first.
    if (find_linked(e.linked_key, e.kernels, cp, comm)) {
        o.origin = Origin::Linked;
        o.key = e.linked_key;
        o.message = e.linked_key;
        return o;
    }
    const KernelBuild kb = kernel_build();
    if (!kb.available) {
        o.message = "run-time compilation for a device needs Kokkos as a shared library";
        return o;
    }
    o.key = kernel_key(e.source, kb);
    const std::string name = "declib_" + o.key;
    const std::string dir = kernel_cache_dir();
    const fs::path path = fs::path(dir) / (name + ".so");
    const bool here = is_loaded(o.key);
    // Rank 0 compiles what the cache does not have; the others wait.
    int origin = static_cast<int>(here ? Origin::Loaded : Origin::Cache);
    std::string err;
    if (rank == 0 && !here && !fs::exists(path)) {
        err = build(e.source, e.parts, dir, name, path, o.seconds);
        origin = static_cast<int>(Origin::Compiled);
    }
    MPI_Bcast(&origin, 1, MPI_INT, 0, comm);
    MPI_Bcast(&o.seconds, 1, MPI_DOUBLE, 0, comm);
    err = first_error(err, comm);
    if (err.empty()) {
        // A rank that does not see rank 0's file (no shared file system) builds its own.
        std::string mine;
        if (!here && !fs::exists(path)) {
            double sec = 0;
            mine = build(e.source, e.parts, dir, name, path, sec);
        }
        if (mine.empty()) mine = load(o.key, path, cp, e.kernels);
        err = first_error(mine, comm);
    }
    if (!err.empty()) {
        for (const auto& k : e.kernels) assign_kernel(cp, k, nullptr);
        o.origin = Origin::Fallback;
        o.message = err;
        return o;
    }
    o.origin = static_cast<Origin>(origin);
    o.message = path.string();
    return o;
}

// What the index of the kernel cache says about a program: the kernels that its source gave.
struct IndexEntry {
    bool too_long = false; // a source longer than -declib_kernels_max_source: no kernels
    std::string key;       // the cache key
    std::string linked_key;
    std::vector<std::string> kernels;

    [[nodiscard]] std::string text() const
    {
        std::ostringstream out;
        if (too_long) out << "too_long";
        else out << key << " " << linked_key;
        for (const auto& k : kernels) out << " " << k;
        out << " end\n";
        return out.str();
    }
    // False if `text` is not that of an entry (a file that was cut off).
    bool read(const std::string& text)
    {
        std::istringstream in(text);
        std::vector<std::string> words;
        for (std::string w; in >> w;) words.push_back(w);
        if (words.empty() || words.back() != "end") return false;
        words.pop_back();
        too_long = words == std::vector<std::string>{"too_long"};
        if (too_long) return true;
        if (words.size() < 3) return false;
        key = words[0];
        linked_key = words[1];
        kernels.assign(words.begin() + 2, words.end());
        return true;
    }
};

// The entries read and written by this process, by file name (rank 0's are used).
std::mutex index_mutex;
std::map<std::string, std::string>& index_entries()
{
    static std::map<std::string, std::string> m;
    return m;
}

// The name of p's entry, "index_<fingerprint>", or "" where the ranks do not have the same program. Collective.
std::string index_name(const Program& p, EmitPart part, std::size_t most, MPI_Comm comm)
{
    const Fingerprint f = fingerprint(p, part, most, build_text(kernel_build()));
    std::uint64_t range[4] = {f[0], f[1], ~f[0], ~f[1]};
    MPI_Allreduce(MPI_IN_PLACE, range, 4, MPI_UINT64_T, MPI_MIN, comm);
    if (range[0] != ~range[2] || range[1] != ~range[3]) return {};
    return "index_" + hex(f[0]) + hex(f[1]);
}

// The kernels of the entry `name`, set in cp, without their source: linked into the application, loaded or in the
// cache on every rank. Nothing if there is no entry or a rank does not find them. Collective on `comm`.
std::optional<Obtained> find_indexed(const std::string& name, CompiledProgram& cp, std::size_t most, IndexEntry& entry,
                                     MPI_Comm comm)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const fs::path dir = kernel_cache_dir();
    std::string text;
    if (rank == 0) {
        std::lock_guard<std::mutex> lock(index_mutex);
        if (const auto it = index_entries().find(name); it != index_entries().end()) {
            text = it->second;
        } else if (std::ifstream in(dir / (name + ".txt")); in) {
            std::stringstream all;
            all << in.rdbuf();
            text = all.str();
        }
    }
    int n = static_cast<int>(text.size());
    MPI_Bcast(&n, 1, MPI_INT, 0, comm);
    text.resize(static_cast<std::size_t>(n));
    MPI_Bcast(text.data(), n, MPI_CHAR, 0, comm);
    if (!entry.read(text)) return std::nullopt;
    if (rank == 0) {
        std::lock_guard<std::mutex> lock(index_mutex);
        index_entries()[name] = text;
    }
    Obtained o;
    if (entry.too_long) {
        o.too_long = true;
        o.message = "a source of more than " + std::to_string(most) + " bytes (-declib_kernels_max_source)";
        return o;
    }
    if (find_linked(entry.linked_key, entry.kernels, cp, comm)) {
        o.origin = Origin::Linked;
        o.key = entry.linked_key;
        o.message = entry.linked_key;
        ++found_by_index;
        return o;
    }
    const fs::path path = dir / ("declib_" + entry.key + ".so");
    std::error_code ec;
    int origin = static_cast<int>(is_loaded(entry.key) ? Origin::Loaded : Origin::Cache);
    int found = kernel_build().available && (origin == static_cast<int>(Origin::Loaded) || fs::exists(path, ec));
    MPI_Allreduce(MPI_IN_PLACE, &found, 1, MPI_INT, MPI_MIN, comm);
    if (!found) return std::nullopt;
    MPI_Bcast(&origin, 1, MPI_INT, 0, comm);
    if (!first_error(load(entry.key, path, cp, entry.kernels), comm).empty()) {
        for (const auto& k : entry.kernels) assign_kernel(cp, k, nullptr);
        return std::nullopt;
    }
    o.origin = static_cast<Origin>(origin);
    o.key = entry.key;
    o.message = path.string();
    ++found_by_index;
    return o;
}

// The kernels of cp's program for `part`, set in cp. By the index of the kernel cache where it has them; else the source
// is written, obtain() finds or builds its kernels, and the index gets an entry. Collective on `comm`.
Obtained obtain_kernels(CompiledProgram& cp, EmitPart part, MPI_Comm comm)
{
    const Program& p = cp.program;
    const std::size_t most = max_source();
    // Collecting for linking ahead of time takes the source.
    const IndexUse use = collect_dir().empty() ? index_use() : IndexUse::Off;
    const std::string name = use == IndexUse::Off ? std::string() : index_name(p, part, most, comm);
    IndexEntry entry;
    const auto indexed = name.empty() ? std::nullopt : find_indexed(name, cp, most, entry, comm);
    if (indexed && use == IndexUse::On) return *indexed;
    const Emitted e = emit(p, part, most);
    Obtained o;
    o.too_long = e.too_long || (most > 0 && e.source.size() > most);
    if (o.too_long) o.message = "a source of more than " + std::to_string(most) + " bytes (-declib_kernels_max_source)";
    else o = obtain(e, cp, comm);
    IndexEntry now{o.too_long, {}, {}, {}};
    if (!o.too_long) now = {false, kernel_key(e.source, kernel_build()), e.linked_key, e.kernels};
    if (indexed && now.text() != entry.text())
        throw Error("ir::compile: the index of the kernel cache names other kernels for " + p.name() + " (" + name +
                    "): ir::fingerprint() leaves out something that the source depends on");
    if (name.empty() || (!o.too_long && o.origin == Origin::Fallback)) return o;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank != 0) return o;
    {
        std::lock_guard<std::mutex> lock(index_mutex);
        index_entries()[name] = now.text();
    }
    // Where the cache cannot be written, the next process writes the source again.
    (void)write_file(fs::path(kernel_cache_dir()) / (name + ".txt"), now.text());
    return o;
}

} // namespace

namespace {

// The smallest and largest value of a coefficient on every point of a
// stratum and component, over every rank (empty range: lo > hi).
std::pair<Scalar, Scalar> value_range(const Field& fd, int dim, unsigned stratum, int comp, MPI_Comm comm)
{
    Vec v = fd.vec;
    Vec tmp = nullptr;
    if (!fd.local) {
        DECLIB_PETSC(DMGetLocalVector(fd.dm, &tmp));
        DECLIB_PETSC(DMGlobalToLocal(fd.dm, fd.vec, INSERT_VALUES, tmp));
        v = tmp;
    }
    const auto l = stag::detail::local_layout(fd.dm);
    const int slot = stag::detail::slots_of(fd.dm, dim).s[stag::detail::stratum_index(stratum, dim)][comp];
    PetscInt st[3] = {0, 0, 0}, n[3] = {1, 1, 1}, ex[3] = {0, 0, 0};
    DECLIB_PETSC(DMStagGetCorners(fd.dm, &st[0], &st[1], &st[2], &n[0], &n[1], &n[2], &ex[0], &ex[1], &ex[2]));
    int lo[3] = {0, 0, 0}, hi[3] = {1, 1, 1};
    for (int a = 0; a < dim; ++a) {
        lo[a] = static_cast<int>(st[a]);
        // A stratum that does not extend along the axis has points on the
        // high wall too (the extra element of the last rank).
        hi[a] = static_cast<int>(st[a] + n[a] + (((stratum >> a) & 1u) ? 0 : ex[a]));
    }
    Scalar mn = std::numeric_limits<Scalar>::max(), mx = std::numeric_limits<Scalar>::lowest();
    const PetscScalar* x = nullptr;
    DECLIB_PETSC(VecGetArrayRead(v, &x));
    if (slot >= 0)
        for (int k = lo[2]; k < hi[2]; ++k)
            for (int j = lo[1]; j < hi[1]; ++j)
                for (int i = lo[0]; i < hi[0]; ++i) {
                    const Scalar y =
                        x[(((k - l.g0[2]) * l.gn[1] + (j - l.g0[1])) * l.gn[0] + (i - l.g0[0])) * l.epe + slot];
                    mn = std::min(mn, y);
                    mx = std::max(mx, y);
                }
    DECLIB_PETSC(VecRestoreArrayRead(v, &x));
    if (tmp) DECLIB_PETSC(DMRestoreLocalVector(fd.dm, &tmp));
    Scalar r[2] = {-mn, mx};
    MPI_Allreduce(MPI_IN_PLACE, r, 2, MPIU_SCALAR, MPI_MAX, comm);
    return {-r[0], r[1]};
}

// One value up to round-off (the measures of a uniform grid, computed from
// coordinates, differ by a few units in the last place).
bool uniform_range(const std::pair<Scalar, Scalar>& r)
{
    return r.first <= r.second &&
           r.second - r.first <= 8 * std::numeric_limits<Scalar>::epsilon() * std::max(std::abs(r.first), std::abs(r.second));
}

// Coefficients uniform on a stratum and component become run-time scalars
// (Program::set_uniform(), G.4).
void find_uniform_coefficients(Program& p, MPI_Comm comm)
{
    for (std::size_t f = 0; f < p.fields().size(); ++f) {
        const Field fd = p.fields()[f];
        if (fd.role != Role::Coefficient || !fd.vec || !fd.dm || fd.strata == 0) continue;
        for (unsigned s = 0; s < 8; ++s) {
            if (!((fd.strata >> s) & 1u)) continue;
            for (int c = 0; c < fd.ncomp; ++c) {
                const auto r = value_range(fd, p.dimension(), s, c, comm);
                if (!uniform_range(r)) continue;
                const Ref x = p.scalar(r.second);
                p.set_uniform(static_cast<int>(f), s, c, p.node(x).index);
            }
        }
    }
}

} // namespace

std::shared_ptr<CompiledProgram> compile(Program p, MPI_Comm comm)
{
    find_uniform_coefficients(p, comm);
    const bool moved = gather_calls(p);
    auto separate = join_member_data(p);
    auto cp = std::make_shared<CompiledProgram>(std::move(p));
    for (auto& [s, x] : separate) cp->separate[s] = {x.first.output, std::move(x.first), std::move(x.second), {}, {}};
    const Program& prog = cp->program;
    const std::size_t nsteps = prog.steps().size();
    cp->comm = comm;
    cp->kernel.assign(nsteps, nullptr);
    cp->reduce_kernel.assign(nsteps, nullptr);
    cp->partials_kernel.assign(nsteps, {});
    cp->scalars = prog.scalars();
    cp->uniform_state.assign(prog.fields().size(), -1);
    for (const GuardSpec& g : prog.guards()) {
        const Field& f = prog.fields()[static_cast<std::size_t>(g.field)];
        if (!(g.axes & (guard_ghosted | guard_outside)) || cp->guard_boxes.contains(g.field) || !is_stag(f.dm)) continue;
        const auto l = stag::detail::local_layout(f.dm);
        auto& [first, size] = cp->guard_boxes[g.field];
        for (std::size_t a = 0; a < 3; ++a) {
            first[a] = static_cast<int>(l.g0[a]);
            size[a] = static_cast<int>(l.gn[a]);
        }
    }
    for (const auto& [k, i] : prog.uniforms()) {
        const Field& fd = prog.fields()[static_cast<std::size_t>(std::get<0>(k))];
        DECLIB_PETSC(PetscObjectStateGet(reinterpret_cast<PetscObject>(fd.vec),
                                         &cp->uniform_state[static_cast<std::size_t>(std::get<0>(k))]));
    }
    int maxnode = -1;
    for (const auto& s : prog.steps()) maxnode = std::max(maxnode, s.node);
    for (const auto& f : prog.fields()) maxnode = std::max(maxnode, f.node);
    cp->step_of_node.assign(static_cast<std::size_t>(maxnode + 1), -1);
    for (std::size_t s = 0; s < nsteps; ++s)
        cp->step_of_node[static_cast<std::size_t>(prog.steps()[s].node)] = static_cast<int>(s);
    if (moved)
        for (const auto& s : prog.steps()) cp->node_order.push_back(s.node);
    // Before emit(), which takes as much memory again: a second derivative leaves gigabytes behind.
    std::vector<Step*> also;
    for (auto& [s, x] : cp->separate) also.push_back(&x.step);
    cp->program.compact(true, also);
    const Emitted e = outline(prog, EmitPart::Evaluation);
    cp->reason = e.reasons;
    cp->lowered = e.compiled;
    cp->share_reductions();
    cp->plan = e.plan;
    cp->group_kernel.assign(cp->plan.groups.size(), nullptr);
    cp->group_of_node.assign(cp->step_of_node.size(), -1);
    cp->last_node.assign(cp->plan.groups.size(), -1);
    for (std::size_t g = 0; g < cp->plan.groups.size(); ++g)
        for (int s : cp->plan.groups[g].steps) {
            const int node = prog.steps()[static_cast<std::size_t>(s)].node;
            cp->group_of_node[static_cast<std::size_t>(node)] = static_cast<int>(g);
            cp->last_node[g] = node;
        }
    bool any = e.fill;
    for (bool c : e.compiled) any = any || c;
    if (!any) {
        cp->message = "no step has a kernel";
        return cp;
    }
    // The tables, copied to the memory of the default execution space.
    {
        auto memory = std::make_shared<std::vector<View>>();
        for (const auto& t : prog.tables()) {
            View v("declib::ir::table", t.values.size());
            auto h = Kokkos::create_mirror_view(v);
            for (std::size_t i = 0; i < t.values.size(); ++i) h(i) = t.values[i];
            Kokkos::deep_copy(v, h);
            memory->push_back(v);
            cp->tables.push_back(DeclibTable{v.data(), t.count, t.width, t.periodic ? 1 : 0});
        }
        if (!cp->calls.empty()) // DeclibFunction
            cp->tables.push_back(DeclibTable{reinterpret_cast<const Scalar*>(cp->calls.table()), 0, 0, 0});
        cp->table_memory = memory;
    }
    // Ghosted copies of the coefficients given as global vectors.
    cp->local.assign(prog.fields().size(), nullptr);
    cp->state.assign(prog.fields().size(), -1);
    for (std::size_t f = 0; f < prog.fields().size(); ++f) {
        const Field& fd = prog.fields()[f];
        if (fd.role != Role::Coefficient || fd.local) continue;
        DECLIB_PETSC(DMCreateLocalVector(fd.dm, &cp->local[f]));
        DECLIB_PETSC(VecSet(cp->local[f], 0));
    }
    const Obtained o = obtain_kernels(*cp, EmitPart::Evaluation, comm);
    cp->origin = o.origin;
    cp->too_long = o.too_long;
    cp->key = o.key;
    cp->message = o.message;
    cp->collected = o.collected;
    cp->seconds = o.seconds;
    return cp;
}

void CompiledProgram::ensure_step_kernels()
{
    if (steps_tried) return;
    steps_tried = true;
    if (origin == Origin::Fallback) return;
    bool any = false;
    for (bool c : lowered) any = any || c;
    if (!any) return;
    // Each step by itself, as the node's operator gives it.
    std::map<int, Separate> joined;
    for (const auto& [s, x] : separate) {
        const auto i = static_cast<std::size_t>(s);
        joined[s] = {x.output, program.steps()[i], program.field(x.output), {}, std::move(partials_kernel[i])};
        partials_kernel[i].clear();
        program.replace_step(i, x.step, x.out);
    }
    const Obtained o = obtain_kernels(*this, EmitPart::Steps, comm);
    for (auto& [s, x] : separate) {
        if (x.step.stored) x.passes = program.passes_of(s);
        // While the expressions are there (release_expressions()).
        for (std::size_t q = 0; q < x.passes.size(); ++q)
            stored_alone_at_.try_emplace({s, q}, reads_of(x.passes[q].statements), Revision{});
        x.partials = std::move(partials_kernel[static_cast<std::size_t>(s)]);
    }
    for (auto& [s, x] : joined) {
        const auto i = static_cast<std::size_t>(s);
        partials_kernel[i] = std::move(x.partials);
        program.replace_step(i, std::move(x.step), std::move(x.out));
    }
    step_origin = o.origin;
    step_message = o.message;
    step_seconds = o.seconds;
}

} // namespace declib::ir

bool declib::register_linked_kernels(const char* key, int abi, const LinkedKernel* kernels, int count) noexcept
{
    try {
        std::lock_guard<std::mutex> lock(ir::linked_mutex);
        auto& p = ir::linked()[key];
        p.abi = abi;
        for (int k = 0; k < count; ++k) p.kernels[kernels[k].name] = kernels[k].function;
    } catch (...) {
        // Registration runs before main(): an exception there would end the program.
    }
    return true;
}
