#include "ir/emit.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#include "declib/core/error.hpp"
#include "declib/stag/detail/layout.hpp"
#include "ir/formulas.hpp"
#include "ir/group.hpp"
#include "ir/member_data.hpp"
#include "declib_kernel_headers.hpp"
#include "ir/kernel_abi.hpp"
#include "ir/kernel_target.hpp"
#include "ir/known.hpp"

namespace declib::ir {

namespace {

// A floating-point literal that reads back exactly.
std::string literal(Scalar v)
{
    const double x = static_cast<double>(PetscRealPart(v));
    // The infinite bounds of an interval (the global bounds of a mixing ratio by default).
    if (std::isinf(x)) return x > 0 ? "Scalar(__builtin_huge_val())" : "Scalar(-__builtin_huge_val())";
    if (std::isnan(x)) return "Scalar(__builtin_nan(\"\"))";
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof buf, x);
    std::string s(buf, r.ptr);
    if (s.find_first_of(".eE") == std::string::npos) s += ".0"; // not an integer literal
    return "Scalar(" + s + ")";
}

// Whether the kernels run on the host. Their loops then go through the
// library (DeclibArgs::loop, declib_for() below) and the source includes no
// Kokkos header, which would take most of the time of compiling a kernel of
// ordinary size (1.5 to 2 s; without it, a few tenths).

// The start of a parallel loop over [0, count), whose body follows and ends
// with "});". `index` declares the loop's variable.
std::string loop_begin(const std::string& count, const std::string& index)
{
    if (host_kernels) return "declib_for(a, " + count + ", [=](" + index + ") {\n";
    const std::string type = index.substr(0, index.find(' '));
    return "Kokkos::parallel_for(\"declib::generated\", Kokkos::RangePolicy<Exec, Kokkos::IndexType<" + type +
           ">>(0, " + count + "), KOKKOS_LAMBDA(" + index + ") {\n";
}

// The source `src` of kernels for the host, the loops of each kernel capturing by reference if it declares many inputs
// (the temporaries that a wide stencil stored: over a hundred). declib_for() copies what a loop captures so that the
// compiler sees through it, which it must to vectorize the loop; with so many of them it spends most of its time on
// the copies (12 s against 4 s for 160).
std::string few_captures(std::string src)
{
    if (!host_kernels) return src;
    constexpr int most = 32;
    const std::string kernel = "\nvoid declib_", input = "const DeclibIn f", copies = ", [=](", refers = ", [&](";
    for (std::size_t at = src.find(kernel); at != std::string::npos;) {
        const std::size_t next = src.find(kernel, at + 1); // (the text keeps its length)
        int n = 0;
        for (std::size_t i = src.find(input, at); i < next && i != std::string::npos; i = src.find(input, i + 1)) ++n;
        for (std::size_t i = src.find(copies, at); n > most && i < next && i != std::string::npos; i = src.find(copies, i))
            src.replace(i, copies.size(), refers);
        at = next;
    }
    return src;
}

// The source `src` of kernels for the host with the loops whose code is too long to optimize in functions of their own
// (DECLIB_LONG): beyond longest_optimized values the time of -O2 and -O3 grows much faster than the code (the transposed
// WENO5 derivative on a 3D grid with cut cells, loops of 20,000 values: 400 s against 80) and buys nothing measurable
// in code that is one branch after another. Functions in a loop (rows, fills of buffers) count for themselves: the mark
// also holds for the functions inside, whose interior boxes would no longer vectorize.
std::string long_loops(const std::string& src)
{
    if (!host_kernels) return src;
    const std::string value = "const Scalar v", body = ") {\n", row = "const auto row", fill = "auto fill_";
    const auto loop = [&](std::size_t from) {
        for (std::size_t at = src.find("declib_", from); at != std::string::npos; at = src.find("declib_", at + 1))
            if (src.compare(at, 11, "declib_for(") == 0 || src.compare(at, 14, "declib_reduce(") == 0) return at;
        return src.size();
    };
    std::string r;
    std::size_t done = 0;
    for (std::size_t at = loop(0), next = 0; at < src.size(); at = next) {
        next = loop(at + 1);
        const std::string_view text(src.data(), next);
        int n = 0;
        for (std::size_t from = at; from < next;) {
            const std::size_t apart = text.find(long_function, from);
            const std::size_t local = std::min(text.find(row, from), text.find(fill, from));
            const std::size_t skip = std::min({apart, local, next});
            for (std::size_t v = text.find(value, from); v < skip; v = text.find(value, v + 1)) ++n;
            if (skip == next) break;
            if (skip == local) {
                const std::size_t line = src.rfind('\n', local);
                from = std::min(src.find(src.substr(line, local - line) + "};", local), next);
            } else {
                from = std::min(src.find(long_function_end, skip), next);
            }
        }
        if (const std::size_t b = src.find(body, at); n > longest_optimized && b < next) {
            r.append(src, done, b + 2 - done);
            r += "DECLIB_LONG ";
            done = b + 2;
        }
    }
    return r.append(src, done);
}

// Whether the kernels contain the code of a function (PointFunction::code()) instead of a call.
bool contains_code(const PointFunction& f)
{
    const PointCode* c = f.code();
    return c && !(host_kernels && c->iterates);
}

// The code of the functions of p that its kernels contain, and what calls it: declib_point<mode>(). An error (the number
// the code returns) goes to the library: on the host by a call of the function, which throws there; from a device by the
// arguments of the first point that failed (HostCalls::check()).
std::string function_code(const Program& p)
{
    std::vector<KernelHeader> headers{kernel_text::config_header(), kernel_text::dual_header(), kernel_text::call_header()};
    std::string types;
    for (std::size_t f = 0; f < p.functions().size(); ++f) {
        if (!contains_code(*p.functions()[f])) continue;
        const PointCode& c = *p.functions()[f]->code();
        for (const KernelHeader& h : c.headers) {
            const auto same = std::find_if(headers.begin(), headers.end(), [&](const auto& x) { return x.name == h.name; });
            if (same == headers.end())
                headers.push_back(h);
            else if (same->text != h.text)
                throw Error(p.functions()[f]->name() + ": another function of the graph has other code named " + h.name);
        }
        const std::string type = "Code" + std::to_string(f);
        types += "using " + type + " = " + c.type + ";\nstatic_assert(sizeof(" + type + ") == " + std::to_string(c.object.size()) +
                 ", \"the object of a point function\");\n";
    }
    if (types.empty()) return {};
    std::string r;
    if (!host_kernels)
        r += "\n#undef DECLIB_KERNEL_FUNCTION\n#define DECLIB_KERNEL_FUNCTION KOKKOS_INLINE_FUNCTION\n"
             "#undef DECLIB_KERNEL_MATH\n#define DECLIB_KERNEL_MATH Kokkos\n";
    r += "\nnamespace declib {\nusing Real = Scalar;\nusing Scalar = Real;\n} // namespace declib\n";
    for (const KernelHeader& h : headers) r += "\n// " + h.name + "\n" + h.text;
    r += "\n" + types;
    r += host_kernels ? R"code(
template <int mode, class K>
inline void declib_point(const DeclibFunction& h, const K& k, const Scalar* x, Scalar* y, int, int)
{
    if (__builtin_expect(declib::kernel::call<static_cast<declib::kernel::Mode>(mode)>(k, x, y) != 0, 0))
        h.f(h.context, mode, x, y);
}
)code"
                      : R"code(
template <int mode, class K>
KOKKOS_INLINE_FUNCTION void declib_point(const DeclibFunction& h, const K& k, const Scalar* x, Scalar* y, int nx, int ny)
{
    if (declib::kernel::call<static_cast<declib::kernel::Mode>(mode)>(k, x, y) == 0) return;
    for (int i = 0; i < ny; ++i) y[i] = Kokkos::Experimental::quiet_NaN_v<Scalar>;
    if (Kokkos::atomic_compare_exchange(h.failed, 0, mode + 1) == 0)
        for (int i = 0; i < nx; ++i) h.at[i] = x[i];
}
)code";
    return r;
}

// The functions of p at the start of a kernel.
void write_functions(std::ostringstream& src, const Program& p)
{
    for (std::size_t f = 0; f < p.functions().size(); ++f) {
        src << "    const DeclibFunction call" << f << " = reinterpret_cast<const DeclibFunction*>(a.tables["
            << p.tables().size() << "].v)[" << f << "];\n    (void)call" << f << ";\n";
        if (contains_code(*p.functions()[f]))
            src << "    const Code" << f << " code" << f << " = *static_cast<const Code" << f << "*>(call" << f
                << ".object);\n    (void)code" << f << ";\n";
    }
}

// The start of a call of the function `name` of <cmath>.
std::string math(const std::string& name)
{
    if (!host_kernels) return "Kokkos::" + name + "(";
    return "__builtin_" + (name == "abs" ? std::string("fabs") : name) + (sizeof(Scalar) == sizeof(double) ? "(" : "f(");
}

// The built-in functions as pointwise_functions.hpp defines them.
std::string function_code(int code, const std::string& x)
{
    switch (static_cast<PointwiseFunction>(code)) {
    case PointwiseFunction::Exp: return math("exp") + x + ")";
    case PointwiseFunction::Log: return math("log") + x + ")";
    case PointwiseFunction::Sqrt: return math("sqrt") + x + ")";
    case PointwiseFunction::Sin: return math("sin") + x + ")";
    case PointwiseFunction::Cos: return math("cos") + x + ")";
    case PointwiseFunction::Tan: return math("tan") + x + ")";
    case PointwiseFunction::Asin: return math("asin") + x + ")";
    case PointwiseFunction::Acos: return math("acos") + x + ")";
    case PointwiseFunction::Atan: return math("atan") + x + ")";
    case PointwiseFunction::Sinh: return math("sinh") + x + ")";
    case PointwiseFunction::Cosh: return math("cosh") + x + ")";
    case PointwiseFunction::Tanh: return math("tanh") + x + ")";
    case PointwiseFunction::Abs: return math("abs") + x + ")";
    case PointwiseFunction::Sign: return "(" + x + " >= Scalar(0) ? Scalar(1) : Scalar(-1))";
    case PointwiseFunction::Step: return "(" + x + " >= Scalar(0) ? Scalar(1) : Scalar(0))";
    }
    throw Error("ir::emit: unknown pointwise function");
}

std::string binary_code(int code, const std::string& a, const std::string& b)
{
    switch (static_cast<PointwiseBinary>(code)) {
    case PointwiseBinary::Add: return a + " + " + b;
    case PointwiseBinary::Subtract: return a + " - " + b;
    case PointwiseBinary::Multiply: return a + " * " + b;
    case PointwiseBinary::Divide: return a + " / " + b;
    case PointwiseBinary::Power: return math("pow") + a + ", " + b + ")";
    case PointwiseBinary::Atan2: return math("atan2") + a + ", " + b + ")";
    case PointwiseBinary::Min: return "(" + a + " <= " + b + " ? " + a + " : " + b + ")";
    case PointwiseBinary::Max: return "(" + a + " >= " + b + " ? " + a + " : " + b + ")";
    }
    throw Error("ir::emit: unknown pointwise binary");
}

// The value of an operation on the values x: of a node of that `op`, `index` and `value`. Of a Guard, x[1] is its
// condition; of a Select, the operands are the condition and the values of the branches.
std::string operation_code(Op op, int index, Scalar value, const std::array<std::string, 3>& x)
{
    switch (op) {
    case Op::Guard: return x[1] + " ? " + x[0] + " : Scalar(0)";
    case Op::Select: return x[0] + " >= Scalar(0) ? " + x[1] + " : " + x[2];
    case Op::Negate: return "-" + x[0];
    case Op::Add: return x[0] + " + " + x[1];
    case Op::Subtract: return x[0] + " - " + x[1];
    case Op::Multiply: return x[0] + " * " + x[1];
    case Op::Divide: return x[0] + " / " + x[1];
    case Op::Function: return function_code(index, x[0]);
    case Op::Binary: return binary_code(index, x[0], x[1]);
    case Op::Power: {
        // Small whole exponents as products (libm's pow costs as much as
        // an exp; a few products differ from it by round-off only).
        if (value == std::floor(value) && std::abs(value) >= 2 && std::abs(value) <= 4) {
            std::string m = x[0];
            for (int r = 1; r < static_cast<int>(std::abs(value)); ++r) m += " * " + x[0];
            return value > 0 ? m : "Scalar(1) / (" + m + ")";
        }
        return math("pow") + x[0] + ", " + literal(value) + ")";
    }
    default: throw Error("ir::emit: unexpected operation");
    }
}

// The start of every translation unit of kernels.
const char* head = R"(// Generated by DecLib++ (src/ir/emit.cpp): kernels of a lowered composed operator.
)";

// The start of the body: the interface (src/ir/kernel_abi.hpp) and helpers.
// The body goes into a namespace of its own, so that the kernels of many
// programs can be linked into one application.
const char* prologue = R"(
using Scalar = SCALAR_TYPE;
EXEC_SPACE
// Kernel interface version ABI_VERSION.
struct DeclibIn {
    const Scalar* x;
    int g0[3];
    int gn[3];
    const Scalar* e;
};

struct DeclibOut {
    Scalar* y;
    int lo[3];
    int n[3];
    int dofs[8];
    int row[2];
    int plane;
    Scalar* data;
    int g0[3];
    int gn[3];
    Scalar* ext;
};

struct DeclibBox {
    int lo[3];
    int hi[3];
};

struct DeclibTable {
    const Scalar* v;
    int count;
    int width;
    int periodic;
};

struct DeclibArgs {
    const DeclibIn* in;
    const DeclibOut* out;
    const DeclibBox* box;
    const Scalar* scalars;
    const DeclibTable* tables;
    int N[3];
    int tile[2];
    void (*loop)(long n, void (*body)(const void* f, long begin, long end), const void* f);
    void (*reduce)(long n, int op, void (*body)(const void* f, long begin, long end, Scalar* r), const void* f, Scalar* r);
};

struct DeclibFill {
    DeclibArgs a;
    Scalar* v;
    const long* base;
};

DECLIB_INLINE int declib_min(int a, int b) { return a < b ? a : b; }
DECLIB_INLINE int declib_max(int a, int b) { return a > b ? a : b; }

template <bool Periodic>
DECLIB_INLINE Scalar declib_table(const DeclibTable& t, int i, int slot)
{
    if (Periodic) { // no index is further out than the ghost layers, which are no wider than the grid
        i += i < 0 ? t.count : 0;
        i -= i >= t.count ? t.count : 0;
    } else if (i < 0 || i >= t.count) {
        return Scalar(0);
    }
    return t.v[i * t.width + slot];
}

DECLIB_INLINE unsigned declib_extra(const DeclibOut& o, int i, int j, int k)
{
    return (i - o.lo[0] == o.n[0] ? 1u : 0u) | (j - o.lo[1] == o.n[1] ? 2u : 0u) | (k - o.lo[2] == o.n[2] ? 4u : 0u);
}

DECLIB_INLINE int declib_element(const DeclibOut& o, int i, int j, int k)
{
    const unsigned my = j - o.lo[1] == o.n[1] ? 2u : 0u;
    const unsigned mz = k - o.lo[2] == o.n[2] ? 4u : 0u;
    return (k - o.lo[2]) * o.plane + (j - o.lo[1]) * o.row[mz >> 2] + (i - o.lo[0]) * o.dofs[my | mz];
}
)";

// The loops of host kernels: the library runs them (DeclibArgs::loop), each
// thread a range of the indices. The function object is copied, so that no
// write of the loop can change what it holds. DECLIB_INDEPENDENT goes before
// the loops over the elements of a row: each iteration writes elements of its
// own, and no kernel writes what it reads, which the compiler cannot see and
// would have to check at run time to vectorize (GCC gives up on more than a
// few arrays).
const char* host_loops = R"code(
#ifndef DECLIB_INDEPENDENT
#if defined(__clang__)
#define DECLIB_INDEPENDENT _Pragma("clang loop vectorize(assume_safety)")
#elif defined(__GNUC__)
#define DECLIB_INDEPENDENT _Pragma("GCC ivdep")
#else
#define DECLIB_INDEPENDENT
#endif
#if defined(__GNUC__) && !defined(__clang__) && defined(__OPTIMIZE__)
#define DECLIB_LONG __attribute__((noinline, optimize("O1")))
#define DECLIB_CALLS __attribute__((noinline, optimize("O2")))
#else
#define DECLIB_LONG __attribute__((noinline))
#define DECLIB_CALLS __attribute__((noinline))
#endif
#endif
#ifndef DECLIB_FORMULA
#define DECLIB_FORMULA static __attribute__((noinline))
#endif

template <class F>
inline void declib_for(const DeclibArgs& a, long n, const F& f)
{
    a.loop(n, [](const void* c, long begin, long end) {
        const F g = *static_cast<const F*>(c);
        for (long t = begin; t < end; ++t) g(t);
    }, &f);
}
)code";

// The same for reductions (op: 0 sum, 1 maximum, 2 minimum); in programs with reductions only.
const char* host_reduce = R"(
template <class F>
inline void declib_reduce(const DeclibArgs& a, long n, int op, Scalar& result, const F& f)
{
    a.reduce(n, op, [](const void* c, long begin, long end, Scalar* r) {
        const F g = *static_cast<const F*>(c);
        Scalar acc = *r;
        for (long t = begin; t < end; ++t) g(t, acc);
        *r = acc;
    }, &f, &result);
}
)";

std::string hash_text(const std::string& s)
{
    std::uint64_t h = 1469598103934665603ull; // FNV-1a
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

void replace_all(std::string& s, const std::string& what, const std::string& with)
{
    for (std::size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + with.size()))
        s.replace(p, what.size(), with);
}

// The formulas that the bodies of a source share (formulas.hpp). The source is written twice where there may be some:
// first to collect what every body computes, then with calls of the formulas found. Both times the same bodies are made
// in the same order, which numbers them.
class Formulas {
public:
    // Bodies shorter than this are left alone, and those shorter than `loop` if they are the main loop of a
    // statement: a call keeps a loop from vectorizing.
    static constexpr int shortest = 200, loop = longest_optimized;

    // What an operation adds to a source at least, also where most of them are in formulas (24 bytes in the shortest
    // of the test suites). Tells a source that will be too long before the search for formulas, which takes seconds
    // for a million operations.
    static constexpr std::size_t bytes = 20;

    explicit Formulas(bool any) : any_(any), collecting_(any) {}
    // Whether the source may have formulas.
    [[nodiscard]] bool any() const { return any_; }
    [[nodiscard]] bool collecting() const { return collecting_; }
    // While collecting: whether the text is not needed any more.
    [[nodiscard]] bool silent() const { return collecting_ && written_ > (1u << 20); }
    void wrote(std::size_t bytes) { written_ += bytes; }

    // The number of an operation: equal ones have the same.
    int number(Op op, int index, Scalar value)
    {
        const auto [at, fresh] = numbers_.try_emplace({static_cast<int>(op), index, value}, static_cast<int>(operations_.size()));
        if (fresh) operations_.push_back({op, index, value});
        return at->second;
    }

    // The number of the next body, and its graph while collecting.
    int next() { return next_++; }
    void collect(FormulaGraph&& g, int operations)
    {
        // (Bodies that compute the same are written once: share_kernels().)
        if (bodies_.insert(g.hash()).second) collected_ += static_cast<std::size_t>(operations);
        graphs_.push_back(std::move(g));
        operations_of_.push_back(operations);
        few_points_.push_back(false);
    }
    // The operations of the different bodies collected so far.
    [[nodiscard]] std::size_t collected() const { return collected_; }
    // Body b runs at few points only.
    void few_points(int b)
    {
        if (collecting_ && b >= 0) few_points_[static_cast<std::size_t>(b)] = true;
    }
    // The calls in body b.
    [[nodiscard]] const std::vector<FormulaCall>& calls(int b) const
    {
        static const std::vector<FormulaCall> none;
        return calls_.empty() ? none : calls_.at(static_cast<std::size_t>(b));
    }

    // Ends the collection. False if the text written meanwhile stands.
    bool find()
    {
        bool any = false;
        for (std::size_t b = 0; b < graphs_.size(); ++b) {
            if (operations_of_[b] >= (few_points_[b] ? shortest : loop))
                any = true;
            else
                graphs_[b] = FormulaGraph{};
        }
        if (any) formulas_ = find_formulas(graphs_, calls_);
        calls_.resize(graphs_.size());
        const bool again = silent() || !formulas_.empty();
        graphs_ = {};
        collecting_ = false;
        next_ = 0;
        return again;
    }

    // The formulas as functions.
    [[nodiscard]] std::string code() const
    {
        std::ostringstream src;
        if (formulas_.empty()) return {};
        std::vector<int> uses(formulas_.size(), 0);
        for (const auto& body : calls_)
            for (const auto& c : body) ++uses[static_cast<std::size_t>(c.formula)];
        src << "\n// Formulas that the kernels use several times.\n";
        for (std::size_t f = 0; f < formulas_.size(); ++f) write(src, static_cast<int>(f), uses[f]);
        return src.str();
    }
    static std::string name(int formula) { return "g" + std::to_string(formula); }

private:
    struct Operation {
        Op op;
        int index;
        Scalar value;
    };
    using Path = std::vector<std::pair<int, int>>; // (select, branch) from the outside in

    void write(std::ostringstream& src, int f, int uses) const
    {
        const Formula& F = formulas_[static_cast<std::size_t>(f)];
        const std::size_t n = F.values.size();
        const auto of = [&](std::size_t v) -> const Operation& { return operations_[static_cast<std::size_t>(F.values[v].op)]; };
        // Where each value is computed: the longest common prefix of the paths of its uses, as in Body::analyse().
        std::vector<Path> path(n);
        std::vector<char> placed(n, 0);
        for (int r : F.results) placed[static_cast<std::size_t>(r)] = 1;
        for (std::size_t v = n; v-- > 0;)
            for (std::size_t c = 0; c < F.values[v].from.size(); ++c) {
                const int x = F.values[v].from[c];
                if (x < 0) continue;
                Path at = path[v];
                if (of(v).op == Op::Select && c > 0) at.emplace_back(static_cast<int>(v), static_cast<int>(c) - 1);
                Path& to = path[static_cast<std::size_t>(x)];
                if (!placed[static_cast<std::size_t>(x)]) {
                    placed[static_cast<std::size_t>(x)] = 1;
                    to = std::move(at);
                    continue;
                }
                std::size_t m = 0;
                while (m < to.size() && m < at.size() && to[m] == at[m]) ++m;
                to.resize(m);
            }
        std::map<Path, std::vector<std::size_t>> blocks;
        for (std::size_t v = 0; v < n; ++v) blocks[path[v]].push_back(v);
        const auto operand = [&](int x) -> std::string {
            if (x >= 0) return "v" + std::to_string(x);
            if (-1 - x < F.inputs) return "x" + std::to_string(-1 - x);
            return literal(operations_[static_cast<std::size_t>(F.literals[static_cast<std::size_t>(-1 - x - F.inputs)])].value);
        };
        const bool one = F.results.size() == 1;
        src << "\n// " << n << " values, used " << uses << " times\n";
        src << "DECLIB_FORMULA " << (one ? "Scalar " : "void ") << name(f) << "(";
        for (int q = 0; q < F.inputs; ++q) src << (q ? ", " : "") << "const Scalar x" << q;
        src << (one ? ")" : F.inputs ? ", Scalar* const __restrict y)" : "Scalar* const __restrict y)") << "\n{\n";
        std::function<void(const Path&, const std::string&)> block = [&](const Path& at, const std::string& indent) {
            const auto found = blocks.find(at);
            if (found == blocks.end()) return;
            for (std::size_t v : found->second) {
                std::array<std::string, 3> x;
                const auto& from = F.values[v].from;
                for (std::size_t c = 0; c < from.size(); ++c) x[c] = operand(from[c]);
                const Operation& o = of(v);
                const std::string to = "v" + std::to_string(v);
                Path first = at, second = at;
                first.emplace_back(static_cast<int>(v), 0);
                second.emplace_back(static_cast<int>(v), 1);
                if (o.op == Op::Select && (blocks.count(first) || blocks.count(second))) {
                    const std::string in = indent.size() < 32 ? indent + "    " : indent;
                    src << indent << "Scalar " << to << ";\n" << indent << "if (" << x[0] << " >= Scalar(0)) {\n";
                    block(first, in);
                    src << in << to << " = " << x[1] << ";\n" << indent << "} else {\n";
                    block(second, in);
                    src << in << to << " = " << x[2] << ";\n" << indent << "}\n";
                    continue;
                }
                if (o.op == Op::Guard) x[1] = "(" + x[1] + " != Scalar(0))"; // (a condition comes as a number)
                src << indent << "const Scalar " << to << " = " << operation_code(o.op, o.index, o.value, x) << ";\n";
            }
        };
        block({}, "    ");
        if (one) src << "    return v" << F.results.front() << ";\n";
        for (std::size_t q = 0; !one && q < F.results.size(); ++q) src << "    y[" << q << "] = v" << F.results[q] << ";\n";
        src << "}\n";
    }

    bool any_, collecting_;
    int next_ = 0;
    std::size_t written_ = 0;
    std::map<std::tuple<int, int, Scalar>, int> numbers_;
    std::vector<Operation> operations_;
    std::vector<FormulaGraph> graphs_;
    std::unordered_set<std::uint64_t> bodies_; // the different graphs
    std::size_t collected_ = 0;
    std::vector<int> operations_of_;
    std::vector<char> few_points_;
    std::vector<Formula> formulas_;
    std::vector<std::vector<FormulaCall>> calls_;
};

// What the code of one statement needs to know about the program.
struct Layouts {
    std::vector<int> epe;                      // entries per element, by field
    std::vector<stag::detail::Slots> slots;    // slots, by field
    std::vector<std::array<bool, 3>> periodic; // by field
    std::vector<int> width;                    // ghost layers, by field
    std::size_t most = 0;                      // the longest kernel, in bytes (0: any)
    Formulas* formulas = nullptr;
};

// Thrown when a kernel grows longer than Layouts::most.
struct TooLong {};

void check_length(std::ostringstream& src, const Layouts& l)
{
    if (l.formulas->collecting()) return; // (the text may get much shorter)
    if (l.most > 0 && static_cast<std::size_t>(src.tellp()) > l.most) throw TooLong{};
}

// The values recomputed where they are read, by field and (stratum, component).
using Values = std::map<int, std::map<std::pair<unsigned, int>, Ref>>;

// A value computed into a buffer (section G.2, choice 3): (field, stratum, component).
using BufferKey = std::tuple<int, unsigned, int>;

// A buffer of a host row loop, as the code names it: `name` holds the value
// on a box around the tile, with name_i0 / name_ni the first element and
// the length along the first axis, name_j0 / name_nj those along the second
// (in 3D), and a ring of mask + 1 rows (2D) or planes (3D) along the last
// axis, filled one row or plane ahead of the loop (a rolling buffer).
struct BufferUse {
    std::string name;
    unsigned mask = 0;
};

std::string plus(const char* v, int off)
{
    return std::string(v) + (off > 0 ? " + " + std::to_string(off) : off < 0 ? " - " + std::to_string(-off) : "");
}

// The entry of buffer b at the point (i, j, k) + t.
std::string buffer_entry(const BufferUse& b, int dim, const Offset& t)
{
    const std::string i = "(" + plus("i", t[0]) + " - " + b.name + "_i0)";
    if (dim == 1) return b.name + "[" + i + "]";
    if (dim == 2)
        return b.name + "[((" + plus("j", t[1]) + ") & " + std::to_string(b.mask) + ") * " + b.name + "_ni + " + i +
               "]";
    return b.name + "[(((" + plus("k", t[2]) + ") & " + std::to_string(b.mask) + ") * " + b.name + "_nj + (" +
           plus("j", t[1]) + " - " + b.name + "_j0)) * " + b.name + "_ni + " + i + "]";
}

// The code that computes the value of a statement at the point (i, j, k)
// of its box, with the values of `inlined` fields recomputed from their
// statements at the offsets they are read at (zero beyond a wall, as the
// node-by-node evaluation reads them). Every value is a local computed once
// per (expression, offset). A select runs only the branch taken: each value
// is computed in the innermost branch that holds every use of it (before the
// select if both branches or anything outside use it), so shared values are
// never computed twice.
class Body {
public:
    Body(const Program& p, const Layouts& l, const Values& inlined, unsigned reader, std::string indent,
         bool anywhere = false, const std::map<BufferKey, BufferUse>* buffers = nullptr)
        : p_(p), l_(l), inlined_(inlined), reader_(reader), indent_(std::move(indent)), anywhere_(anywhere),
          buffers_(buffers)
    {
    }


    // The condition that the point (i, j, k) of `stratum` of field f is in
    // the domain (both bounds when the point may be anywhere).
    [[nodiscard]] std::string domain_guard(int f, unsigned stratum) const { return inside(f, stratum, Offset{0, 0, 0}); }

    // The values of the roots are used only where `guard` holds ("": everywhere).
    void used_where(const std::string& guard) { root_guard_ = guard; }

    // The names of the values of the roots, their code in code(). (Once per
    // body in programs that call functions: the conditions of the calls are
    // those of the uses known here.)
    std::vector<std::string> values(const std::vector<Ref>& roots)
    {
        std::vector<int> ids;
        for (Ref r : roots) ids.push_back(discover(Key{r, 0, 0, 0}));
        analyse(ids);
        join_selects(ids);
        analyse(ids);
        flatten_selects(ids);
        share(ids);
        if (l_.formulas->silent()) {
            for (int id = first_new_; id < static_cast<int>(nodes_.size()); ++id)
                if (Item& it = nodes_[static_cast<std::size_t>(id)]; it.name.empty()) it.name = "v";
        } else {
            for (int id = first_new_; id < static_cast<int>(nodes_.size()); ++id) {
                const Item& it = nodes_[static_cast<std::size_t>(id)];
                if (it.have_path && it.name.empty() && (it.call < 0 || it.path == calls_[static_cast<std::size_t>(it.call)].path))
                    by_path_[it.path].push_back(id);
            }
            emit_block(Path{}, indent_);
            l_.formulas->wrote(static_cast<std::size_t>(code_.tellp()));
        }
        first_new_ = static_cast<int>(nodes_.size());
        by_path_.clear();
        std::vector<std::string> v;
        for (int id : ids) v.push_back(nodes_[static_cast<std::size_t>(id)].name);
        return v;
    }
    std::string value(Ref r, const Offset& shift)
    {
        (void)shift;
        return values({r}).front();
    }

    [[nodiscard]] std::string code() const { return code_.str(); }
    // The body runs at few points only (beside an interior box, outside the domain): it may call formulas.
    void few_points() const { l_.formulas->few_points(number_); }
    // Whether the code is so long that optimizing it takes minutes (long_function), or calls formulas, which keeps its
    // loop from vectorizing.
    [[nodiscard]] bool is_long() const { return count_ > longest_optimized || !calls_.empty(); }
    // The number of values the code computes.
    [[nodiscard]] int count() const { return count_; }
    // The attributes of the function such code is in.
    [[nodiscard]] std::string attributes() const
    {
        return calls_.empty() || count_ > 3 * longest_optimized ? "DECLIB_LONG {" : "DECLIB_CALLS {";
    }

    // Entries of the tables in `fixed` (by table: one row of its width) are
    // the row's constants instead of reads (the interior box of a statement,
    // where the wall tables hold their interior values).
    // (NaN: the entry is read; from the constants c<table>_<slot> of the
    // row when the table is in `uniform`, whose rows are all the same in
    // the interior box.)
    void fix_tables(const std::map<int, std::vector<Scalar>>* fixed, const std::set<int>* uniform)
    {
        fixed_ = fixed;
        uniform_ = uniform;
    }
    // The body runs only where these conditions are decided so.
    void assume(const Known* known) { known_ = known; }
    // The tables read so far, with the shift of the index of each read.
    [[nodiscard]] const std::set<std::pair<int, int>>& table_reads() const { return table_reads_; }
    // Deep in the domain: every point the body reads is inside it, so the
    // conditions of the walls hold and loads need no clamping; the body
    // records instead how far from each wall the point must be
    // (wall_distance()): i >= low[a] and i <= N[a] - high[a].
    void deep_interior() { deep_ = true; }
    struct WallDistance {
        std::array<int, 3> low{-(1 << 30), -(1 << 30), -(1 << 30)}, high{-(1 << 30), -(1 << 30), -(1 << 30)};
        bool any = false;          // some condition was dropped
        bool owned_guard = false;  // a guard of ownership or of the ghosted box was read (deep_interior() does not apply)
        // The offsets, along each axis with walls, of the loads that the general body clamps to the ghosted box,
        // by field. The interior box stays where they are inside it: far from the walls, beside the points of
        // another rank, a stencil that is wider next to walls reaches past the ghost layers (with weights 0), and
        // so may a body that is evaluated beside the points a rank owns.
        std::map<int, std::array<std::pair<int, int>, 3>> loads;
    };
    [[nodiscard]] const WallDistance& wall_distance() const { return wall_; }

private:
    using Key = std::tuple<Ref, int, int, int>;
    using Path = std::vector<std::pair<int, int>>; // (select, branch) from the outside in
    enum class Kind { Literal, Alias, Load, Value, Select };
    // Alternatives, each a set of conditions that hold together; none: no use
    // known yet; an empty alternative: everywhere.
    using Conditions = std::set<std::set<std::string>>;
    static void add_condition(Conditions& to, const std::set<std::string>& c)
    {
        for (const auto& o : to)
            if (std::includes(c.begin(), c.end(), o.begin(), o.end())) return; // o holds wherever c does
        for (auto it = to.begin(); it != to.end();)
            it = std::includes(it->begin(), it->end(), c.begin(), c.end()) ? to.erase(it) : std::next(it);
        to.insert(c);
    }
    struct Item {
        Key key;
        Kind kind = Kind::Value;
        std::vector<int> children;  // Select: condition, then, else
        std::array<bool, 2> flat{false, false}; // Select: the branch is computed whatever the condition
        std::vector<bool> edge_guard; // the edge to each child enters a value that is zero beyond a wall
        std::string guard;          // Read of an inlined value or Guard: the condition (empty: none)
        const BufferUse* buffer = nullptr; // Load: of a buffered value (zero beyond a wall already)
        bool guarded = false;       // some path to it passes such a guard (its loads are clamped)
        bool have_path = false;
        Path path;                  // where it is computed
        Conditions where;           // where its value is used (only in programs that call functions)
        std::string name;
        int call = -1;              // computed by this call of a formula (calls_)
        bool known = false;         // a Literal whose value is `number`
        Scalar number = 0;
    };

    // A call of a formula: its arguments (items, or the text of a condition) and the items it computes.
    struct CallOf {
        int formula = 0;
        Path path;
        std::vector<std::pair<int, std::string>> inputs;
        std::vector<int> results; // -1: not used here
        bool written = false;
    };

    // Whether two items are the same value: the operation (or what is read), and the items it works on.
    using Identity = std::tuple<int, long, int, int, int, Scalar>;

    // Adds an item, or finds the one of the same identity (added by this call of values()).
    int add(Item&& it, const Identity* same = nullptr)
    {
        if (same) {
            const auto [at, fresh] = same_.try_emplace(*same, static_cast<int>(nodes_.size()));
            if (!fresh && at->second >= first_new_) return at->second;
            at->second = static_cast<int>(nodes_.size());
        }
        nodes_.push_back(std::move(it));
        return static_cast<int>(nodes_.size()) - 1;
    }
    int add_literal(const Key& k, const std::string& name)
    {
        const Identity same{-1, number_of(names_, name), 0, 0, 0, Scalar(0)};
        Item it;
        it.key = k;
        it.kind = Kind::Literal;
        it.name = name;
        return add(std::move(it), &same);
    }
    int add_number(const Key& k, Scalar v)
    {
        const int id = add_literal(k, literal(v));
        nodes_[static_cast<std::size_t>(id)].known = true;
        nodes_[static_cast<std::size_t>(id)].number = v;
        return id;
    }
    template <class T>
    static long number_of(std::map<T, long>& known, const T& what)
    {
        return known.try_emplace(what, static_cast<long>(known.size())).first->second;
    }

    // The item that the operation of node n on the items a and b amounts to without computing anything: one of
    // them, or a number (-1: none). Every rule gives the value the operation would, except that a zero weight in the
    // interior box gives zero whatever it is multiplied with or divided by (zero()).
    int folded(const Key& k, const Node& n, int a, int b)
    {
        const Item x = a >= 0 ? nodes_[static_cast<std::size_t>(a)] : Item{};
        const Item y = b >= 0 ? nodes_[static_cast<std::size_t>(b)] : Item{};
        const auto is = [](const Item& i, Scalar c) { return i.known && i.number == c; };
        const bool both = x.known && y.known;
        switch (n.op) {
        case Op::Negate: return x.known ? add_number(k, -x.number) : -1;
        case Op::Add:
            if (both) return add_number(k, x.number + y.number);
            return is(x, 0) ? b : is(y, 0) ? a : -1;
        case Op::Subtract:
            if (both) return add_number(k, x.number - y.number);
            return is(y, 0) ? a : -1;
        case Op::Multiply:
            if (both) return add_number(k, x.number * y.number);
            if (fixed_ && (is(x, 0) || is(y, 0))) return add_number(k, 0);
            return is(x, 1) ? b : is(y, 1) ? a : -1;
        case Op::Divide:
            if (both && y.number != Scalar(0)) return add_number(k, x.number / y.number);
            if (fixed_ && is(x, 0)) return add_number(k, 0);
            return is(y, 1) ? a : -1;
        default: return -1;
        }
    }

    // The branch of a masked product, select(-(w * w), 0, w * v) (no terms where the weight w is zero), in the
    // interior box, where the table of w is fixed: -1 the first, 1 the second, 0 not known.
    int masked(const Node& n) const
    {
        const Node& c = p_.node(static_cast<Ref>(n.index));
        if (!fixed_ || c.op != Op::Negate) return 0;
        const Node& s = p_.node(c.a);
        if (s.op != Op::Multiply || s.a != s.b || p_.node(s.a).op != Op::Table) return 0;
        const TableAccess& a = p_.table_accesses()[static_cast<std::size_t>(p_.node(s.a).index)];
        const auto f = fixed_->find(a.table);
        if (f == fixed_->end()) return 0;
        return f->second[static_cast<std::size_t>(a.slot)] == Scalar(0) ? -1 : 1;
    }

    // Whether the value is zero in the interior box because of entries of the tables of fix_tables() that are
    // zero there.
    bool zero(Ref r)
    {
        if (auto it = zero_.find(r); it != zero_.end()) return it->second;
        const Node& n = p_.node(r);
        bool z = false;
        switch (n.op) {
        case Op::Table: {
            const TableAccess& a = p_.table_accesses()[static_cast<std::size_t>(n.index)];
            const auto f = fixed_->find(a.table);
            z = f != fixed_->end() && f->second[static_cast<std::size_t>(a.slot)] == Scalar(0);
            break;
        }
        case Op::Multiply: z = zero(n.a) || zero(n.b); break;
        case Op::Add:
        case Op::Subtract: z = zero(n.a) && zero(n.b); break;
        case Op::Constant: z = n.value == Scalar(0); break;
        case Op::Select:
            if (const int m = masked(n); m != 0) z = zero(m < 0 ? n.a : n.b);
            break;
        case Op::Negate:
        case Op::Guard: z = zero(n.a); break;
        default: break;
        }
        zero_[r] = z;
        return z;
    }

    [[nodiscard]] bool is_zero(int id) const
    {
        const Item& i = nodes_[static_cast<std::size_t>(id)];
        return i.known && i.number == Scalar(0);
    }

    static Offset shift_of(const Key& k) { return Offset{std::get<1>(k), std::get<2>(k), std::get<3>(k)}; }

    // How many operations the value of an item takes, those it shares counted each time (at most 100: also what a
    // condition should not compute before it has to, a call of a function).
    int length(int id)
    {
        if (static_cast<std::size_t>(id) < length_.size() && length_[static_cast<std::size_t>(id)] >= 0)
            return length_[static_cast<std::size_t>(id)];
        const Item& it = nodes_[static_cast<std::size_t>(id)];
        const Op op = p_.node(std::get<0>(it.key)).op;
        int n = it.kind == Kind::Literal || it.kind == Kind::Load ? 0 : op == Op::Call || op == Op::Pack ? 100 : 1;
        for (std::size_t c = 0; c < it.children.size() && n < 100; ++c) n += length(it.children[c]);
        if (length_.size() < nodes_.size()) length_.resize(nodes_.size(), -1);
        return length_[static_cast<std::size_t>(id)] = std::min(n, 100);
    }

    // Whether block a is block b or one around it.
    static bool above(const Path& a, const Path& b)
    {
        return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
    }

    // The item of c >= 0 ? a : b in block `path`. Where one side is a number and the other a select with the same
    // number on one side, the two become one with a condition for both (join_selects()).
    int select(const Key& k, int c, int a, int b, const Path& path)
    {
        constexpr int short_condition = 12; // evaluated even where the outer condition decides
        for (;;) {
            if (a == b) return a;
            if (const Item& on = nodes_[static_cast<std::size_t>(c)]; on.known) return on.number >= Scalar(0) ? a : b;
            const bool left = nodes_[static_cast<std::size_t>(b)].known;
            const int same = left ? b : a, inner = left ? a : b;
            const Item& in = nodes_[static_cast<std::size_t>(inner)];
            if (!nodes_[static_cast<std::size_t>(same)].known || in.kind != Kind::Select) break;
            const int d = in.children[0], x = in.children[1], y = in.children[2];
            if (x != same && y != same) break;
            if (!above(nodes_[static_cast<std::size_t>(d)].path, path) && length(d) > short_condition) break;
            const bool on = y == same; // the inner value is not the number where d >= 0
            // Where the condition for both can be known: where both are.
            const Path at = std::max(nodes_[static_cast<std::size_t>(c)].path, nodes_[static_cast<std::size_t>(d)].path,
                                     [](const Path& p, const Path& q) { return p.size() < q.size(); });
            const auto number = [&](Scalar v) { return add_number(k, v); };
            if (left)
                c = on ? select(k, c, d, number(-1), at) : select(k, d, number(-1), c, at); // c and d, or c and not d
            else if (on)
                c = select(k, c, number(-1), d, at); // not c, and d
            else
                c = select(k, c, number(1), d, at); // c or d
            const int rest = on ? x : y;
            a = left || on ? rest : same;
            b = left || on ? same : rest;
        }
        Item it;
        it.key = k;
        it.kind = Kind::Select;
        it.children = {c, a, b};
        it.edge_guard = {false, false, false};
        it.path = path;
        const Identity same{static_cast<int>(Op::Select), 0, c, a, b, Scalar(0)};
        return add(std::move(it), &same);
    }

    // Writes the items again with each chain of selects that end in the same number as one select. Such chains tell the
    // classes of a wall apart, or skip the products with a zero weight, for every partial derivative of a stencil: they
    // were most of the code beside walls. A condition moves in front of another only if it is computed there anyway, or
    // is short.
    void join_selects(std::vector<int>& roots)
    {
        if (first_new_ > 0) return;
        std::vector<Item> old = std::move(nodes_);
        nodes_.clear();
        same_.clear();
        length_.clear();
        std::vector<int> now(old.size(), -1);
        for (std::size_t id = 0; id < old.size(); ++id) {
            Item& it = old[id];
            if (!it.have_path && it.kind != Kind::Literal) continue;
            for (int& c : it.children) c = now[static_cast<std::size_t>(c)];
            if (it.kind == Kind::Select) {
                now[id] = select(it.key, it.children[0], it.children[1], it.children[2], it.path);
                continue;
            }
            if (it.known) {
                now[id] = add_number(it.key, it.number);
                continue;
            }
            now[id] = add(std::move(it));
        }
        for (Item& it : nodes_) {
            it.have_path = it.guarded = false;
            it.path.clear();
            it.where.clear();
        }
        for (int& r : roots) r = now[static_cast<std::size_t>(r)];
        for (auto& [key, id] : index_) id = now[static_cast<std::size_t>(id)];
        std::erase_if(index_, [](const auto& known) { return known.second < 0; });
    }

    // Branches with a few additions and products in them are computed whatever the condition, which takes less code and
    // time than a branch around them.
    void flatten_selects(const std::vector<int>& roots)
    {
        constexpr int most = 4;
        std::map<Path, int> work; // of each branch
        for (int id = first_new_; id < static_cast<int>(nodes_.size()); ++id) {
            const Item& it = nodes_[static_cast<std::size_t>(id)];
            if (!it.have_path || it.path.empty() || it.kind == Kind::Literal || it.kind == Kind::Alias) continue;
            const Op op = p_.node(std::get<0>(it.key)).op;
            const bool simple = it.kind == Kind::Select || op == Op::Add || op == Op::Subtract || op == Op::Multiply ||
                                op == Op::Negate || op == Op::Guard;
            work[it.path] += simple ? 1 : most + 1;
        }
        bool any = false;
        // (Inner branches come after the outer ones that hold them.)
        for (auto it = work.rbegin(); it != work.rend(); ++it) {
            if (it->second <= most) {
                nodes_[static_cast<std::size_t>(it->first.back().first)].flat[static_cast<std::size_t>(it->first.back().second)] = any = true;
            }
            if (it->first.size() > 1)
                if (const auto outer = work.find(Path(it->first.begin(), it->first.end() - 1)); outer != work.end())
                    outer->second += it->second;
        }
        if (!any) return;
        for (std::size_t id = static_cast<std::size_t>(first_new_); id < nodes_.size(); ++id) {
            Item& it = nodes_[id];
            it.have_path = it.guarded = false;
            it.path.clear();
            it.where.clear();
        }
        analyse(roots);
    }

    // Builds the item of k and of everything it reads (post-order: children first).
    int discover(const Key& k)
    {
        if (auto it = index_.find(k); it != index_.end()) return it->second;
        const auto [r, s0, s1, s2] = k;
        const Offset shift{s0, s1, s2};
        const Node n = p_.node(r);
        const auto found = [&](int id) {
            index_.emplace(k, id);
            return id;
        };
        Item it;
        it.key = k;
        auto child = [&](Ref c, const Offset& o, bool guard_edge) {
            const int id = discover(Key{c, o[0], o[1], o[2]});
            it.children.push_back(id);
            it.edge_guard.push_back(guard_edge);
            return id;
        };
        const auto at = [&](Ref c, const Offset& o) { return discover(Key{c, o[0], o[1], o[2]}); };
        // The identity of the item among those of its operation, `what` naming what it reads or computes.
        long what = n.index;
        int op = static_cast<int>(n.op);
        // Terms with a weight that is zero in the interior rows drop out.
        const bool drop = fixed_ && zero(r);
        const bool left = !drop && fixed_ && n.op == Op::Add && zero(n.a);
        const bool right = !drop && fixed_ && (n.op == Op::Add || n.op == Op::Subtract) && zero(n.b);
        const int branch = !drop && n.op == Op::Select ? masked(n) : 0;
        if (drop) return found(add_number(k, 0));
        if (left || right || branch != 0) return found(at(left || branch > 0 ? n.b : n.a, shift));
        switch (n.op) {
        case Op::Constant:
            return found(add_number(k, n.value));
        case Op::Scalar:
            return found(add_literal(k, "s" + std::to_string(n.index)));
        case Op::Read: {
            const Access& a = p_.accesses()[static_cast<std::size_t>(n.index)];
            if (const int u = a.exterior ? -1 : p_.uniform_scalar(a.field, a.stratum, a.component); u >= 0) {
                // A uniform coefficient: its run-time scalar (G.4).
                return found(add_literal(k, "s" + std::to_string(u)));
            }
            Offset t;
            for (std::size_t ax = 0; ax < 3; ++ax) t[ax] = shift[ax] + a.offset[ax];
            what = number_of(loads_, Access{a.field, a.stratum, a.component, t, a.exterior});
            if (auto m = inlined_.find(a.field); m != inlined_.end() && !a.exterior && buffers_) {
                if (auto b = buffers_->find(BufferKey{a.field, a.stratum, a.component}); b != buffers_->end()) {
                    it.kind = Kind::Load;
                    it.buffer = &b->second;
                    break;
                }
            }
            if (auto m = inlined_.find(a.field); m != inlined_.end() && !a.exterior) {
                // Beyond a wall the value is zero; it is computed anyway (no
                // branch), from loads clamped to the ghosted box.
                const Ref value = m->second.at({a.stratum, a.component});
                it.guard = inside(a.field, a.stratum, t);
                if (it.guard.empty()) return found(at(value, t));
                if (const int c = child(value, t, true); is_zero(c)) return found(c);
                op = static_cast<int>(Op::Guard);
                what = number_of(names_, it.guard);
            } else {
                it.kind = Kind::Load;
            }
            break;
        }
        case Op::Guard: {
            // Zero where p + offset is beyond a wall; computed anyway (no
            // branch), from loads clamped to the ghosted box.
            const GuardSpec& g = p_.guards()[static_cast<std::size_t>(n.index)];
            if (g.axes & guard_clamped) {
                if (deep_) loads_below(n.a, shift);
                it.kind = Kind::Alias;
                if (const int c = child(n.a, shift, true); nodes_[static_cast<std::size_t>(c)].kind == Kind::Literal)
                    return found(c);
                break;
            }
            Offset t;
            for (std::size_t ax = 0; ax < 3; ++ax) t[ax] = shift[ax] + g.offset[ax];
            it.guard = inside(g.field, g.stratum, t, g.axes);
            if (it.guard.empty()) return found(at(n.a, shift));
            if (const int c = child(n.a, shift, true); is_zero(c)) return found(c);
            what = number_of(names_, it.guard);
            break;
        }
        case Op::StopGradient: return found(at(n.a, shift));
        case Op::Select: {
            // (The branch not taken is not even visited: its loads and conditions do not count.)
            if (const int d = known_ && shift == Offset{0, 0, 0} ? known_->decided(static_cast<Ref>(n.index)) : -1; d >= 0)
                return found(at(d ? n.a : n.b, shift));
            const int c = at(static_cast<Ref>(n.index), shift);
            if (nodes_[static_cast<std::size_t>(c)].known)
                return found(at(PetscRealPart(nodes_[static_cast<std::size_t>(c)].number) >= 0 ? n.a : n.b, shift));
            const int first = at(n.a, shift), second = at(n.b, shift);
            if (first == second) return found(first);
            it.kind = Kind::Select;
            it.children = {c, first, second};
            it.edge_guard = {false, false, false};
            what = 0;
            break;
        }
        case Op::Table: {
            const TableAccess& a = p_.table_accesses()[static_cast<std::size_t>(n.index)];
            const auto ax = static_cast<std::size_t>(p_.tables()[static_cast<std::size_t>(a.table)].axis);
            table_reads_.insert({a.table, a.shift + shift[ax]});
            if (fixed_)
                if (auto f = fixed_->find(a.table); f != fixed_->end()) {
                    const Scalar v = f->second[static_cast<std::size_t>(a.slot)];
                    const bool known = !std::isnan(PetscRealPart(v));
                    if (known) return found(add_number(k, v));
                    if (uniform_->count(a.table))
                        return found(add_literal(k, "c" + std::to_string(a.table) + "_" + std::to_string(a.slot)));
                }
            what = number_of(entries_, std::array<int, 3>{a.table, a.slot, a.shift + shift[ax]});
            break;
        }
        case Op::Pack:
            for (int q = 0; q < n.count; ++q) child(n.list[q], shift, false);
            break;
        default:
            if (n.a >= 0) child(n.a, shift, false);
            if (n.b >= 0) child(n.b, shift, false);
            break;
        }
        const auto operand = [&](std::size_t c) { return c < it.children.size() ? it.children[c] : -1; };
        if (it.kind == Kind::Value && n.op != Op::Read && n.op != Op::Guard)
            if (const int id = folded(k, n, operand(0), operand(1)); id >= 0) return found(id);
        // Equal values are computed once: the same operation on the same items (in either order where that does not
        // matter), whatever expressions and offsets they come from.
        Identity same{op, what, operand(0), operand(1), operand(2), n.op == Op::Power ? n.value : Scalar(0)};
        if ((n.op == Op::Add || n.op == Op::Multiply) && std::get<2>(same) > std::get<3>(same))
            std::swap(std::get<2>(same), std::get<3>(same));
        const bool shared = it.kind != Kind::Alias && n.op != Op::Call && n.op != Op::Pack;
        if (shared)
            if (const auto known = same_.find(same); known != same_.end() && known->second >= first_new_)
                return found(known->second);
        // Each of these is a line of the body: a body that will be too long is given up before its items, ten times
        // as large as their lines, are all there.
        constexpr std::size_t shortest_line = 32;
        // (With formulas the lines are fewer.)
        if (it.kind != Kind::Alias && n.op != Op::Entry && l_.most > 0 && ++lines_ > l_.most / (l_.formulas->any() ? Formulas::bytes : shortest_line))
            throw TooLong{};
        return found(add(std::move(it), shared ? &same : nullptr));
    }

    // Where each item is computed (the longest common prefix of the paths of
    // its uses) and whether its loads are clamped, parents before children.
    void analyse(const std::vector<int>& roots)
    {
        const bool calls = !p_.functions().empty();
        for (int r : roots) {
            Item& it = nodes_[static_cast<std::size_t>(r)];
            if (!it.name.empty() && it.kind != Kind::Literal) continue; // already emitted
            it.path.clear();
            it.have_path = true;
            if (calls) add_condition(it.where, root_guard_.empty() ? std::set<std::string>{} : std::set{root_guard_});
        }
        // Items are numbered children first, so a reverse sweep visits parents first.
        for (int id = static_cast<int>(nodes_.size()) - 1; id >= first_new_; --id) {
            const Item& it = nodes_[static_cast<std::size_t>(id)];
            if (!it.have_path) continue;
            for (std::size_t c = 0; c < it.children.size(); ++c) {
                Path cand = it.path;
                if (it.kind == Kind::Select && c > 0 && !it.flat[c - 1]) cand.emplace_back(id, static_cast<int>(c) - 1);
                Item& ch = nodes_[static_cast<std::size_t>(it.children[c])];
                ch.guarded = ch.guarded || it.guarded || it.edge_guard[c];
                if (calls)
                    for (std::set<std::string> w : it.where) {
                        if (it.edge_guard[c]) w.insert(it.guard);
                        add_condition(ch.where, w);
                    }
                if (!ch.name.empty()) continue; // emitted by an earlier call: visible everywhere
                if (!ch.have_path) {
                    ch.path = std::move(cand);
                    ch.have_path = true;
                } else {
                    std::size_t m = 0;
                    while (m < ch.path.size() && m < cand.size() && ch.path[m] == cand[m]) ++m;
                    ch.path.resize(m);
                }
            }
        }
    }

    // The item whose value item id has: what an alias stands for.
    [[nodiscard]] int resolved(int id) const
    {
        while (nodes_[static_cast<std::size_t>(id)].kind == Kind::Alias) id = nodes_[static_cast<std::size_t>(id)].children[0];
        return id;
    }

    // Formulas::collect() with the new items as a graph; or the calls that take their place.
    void share(const std::vector<int>& roots)
    {
        Formulas& F = *l_.formulas;
        number_ = F.next();
        const auto n = static_cast<int>(nodes_.size());
        if (!F.collecting() && F.calls(number_).empty()) return;
        FormulaGraph g;
        std::vector<int> value_of(static_cast<std::size_t>(n), -1); // of each item, its value in the graph
        std::vector<int> item_of;                                   // of each value, its item (-1: a condition)
        std::map<int, std::string> conditions;                      // by value
        std::map<std::string, int> value_of_condition;
        std::map<Path, int> blocks{{Path{}, 0}};
        const std::function<int(const Path&)> block = [&](const Path& p) {
            if (const auto at = blocks.find(p); at != blocks.end()) return at->second;
            const int parent = block(Path(p.begin(), p.end() - 1));
            g.around.push_back(parent);
            return blocks[p] = static_cast<int>(g.around.size()) - 1;
        };
        using V = FormulaGraph::Kind;
        const auto add = [&](V kind, int op, const std::vector<int>& from, int path, int item) {
            item_of.push_back(item);
            return g.add(kind, op, from, path);
        };
        int operations = 0;
        const std::function<int(int)> value = [&](int id) {
            int& v = value_of[static_cast<std::size_t>(id)];
            if (v >= 0) return v;
            // An item that is no operation of this graph: a number, or the value of an earlier call of values().
            const Item& it = nodes_[static_cast<std::size_t>(id)];
            return v = it.known ? add(V::Literal, F.number(Op::Constant, 0, it.number), {}, 0, id) : add(V::Input, 0, {}, 0, id);
        };
        for (int id = first_new_; id < n; ++id) {
            const Item& it = nodes_[static_cast<std::size_t>(id)];
            if (!it.have_path || !it.name.empty() || it.kind == Kind::Alias) continue;
            const Node& node = p_.node(std::get<0>(it.key));
            const int path = block(it.path);
            std::vector<int> from;
            V kind = V::Operation;
            int op = 0;
            if (it.kind == Kind::Load || node.op == Op::Table) {
                kind = V::Input;
            } else {
                for (int c : it.children) from.push_back(value(resolved(c)));
                if (node.op == Op::Call || node.op == Op::Entry || node.op == Op::Pack || node.op == Op::Dot) {
                    kind = V::Other;
                } else if (it.kind != Kind::Select && (node.op == Op::Guard || node.op == Op::Read)) {
                    const auto [at, fresh] = value_of_condition.try_emplace(it.guard, -1);
                    if (fresh) {
                        at->second = add(V::Input, 0, {}, 0, -1);
                        conditions.emplace(at->second, it.guard);
                    }
                    from.push_back(at->second);
                    op = F.number(Op::Guard, 0, 0);
                } else {
                    const bool indexed = node.op == Op::Function || node.op == Op::Binary;
                    op = F.number(node.op, indexed ? node.index : 0, node.op == Op::Power ? node.value : Scalar(0));
                }
                ++operations;
            }
            value_of[static_cast<std::size_t>(id)] = add(kind, op, from, path, id);
        }
        for (int r : roots) g.used[static_cast<std::size_t>(value(resolved(r)))] = 1;
        if (F.collecting()) {
            // (A C++ function is called only where its value is used, which moving code around does not respect.)
            const bool none = operations < Formulas::shortest || !p_.functions().empty();
            F.collect(none ? FormulaGraph{} : std::move(g), operations);
            if (l_.most > 0 && F.collected() > l_.most / Formulas::bytes) throw TooLong{};
            return;
        }
        std::vector<const Path*> path_of(blocks.size());
        for (const auto& [p, b] : blocks) path_of[static_cast<std::size_t>(b)] = &p;
        calls_.clear();
        for (const FormulaCall& c : F.calls(number_)) {
            CallOf C;
            C.formula = c.formula;
            C.path = *path_of[static_cast<std::size_t>(c.path)];
            for (int v : c.values) nodes_[static_cast<std::size_t>(item_of[static_cast<std::size_t>(v)])].call = static_cast<int>(calls_.size());
            for (int v : c.results) C.results.push_back(v < 0 ? -1 : item_of[static_cast<std::size_t>(v)]);
            for (int v : c.inputs) {
                const int id = item_of[static_cast<std::size_t>(v)];
                C.inputs.emplace_back(id, id < 0 ? conditions.at(v) : std::string());
            }
            calls_.push_back(std::move(C));
        }
        for (std::size_t c = 0; c < calls_.size(); ++c)
            for (std::size_t q = 0; q < calls_[c].inputs.size(); ++q)
                if (const int id = calls_[c].inputs[q].first; id >= 0) before(id, Path(calls_[c].path));
    }

    // Moves what item id needs out of the blocks that do not hold `path`: a call there reads its value, which before
    // only a branch did. (Its loads are clamped: the condition of the branch may have kept them in the ghosted box.)
    void before(int id, const Path& path)
    {
        const auto common = [](const Path& a, const Path& b) {
            std::size_t m = 0;
            while (m < a.size() && m < b.size() && a[m] == b[m]) ++m;
            return m;
        };
        std::vector<std::pair<int, Path>> todo{{id, path}};
        // What item n, now computed in the block at, reads is computed there or around it.
        const auto operands = [&](int n) {
            const Item& it = nodes_[static_cast<std::size_t>(n)];
            for (std::size_t c = 0; c < it.children.size(); ++c) {
                Path at = it.path;
                if (it.kind == Kind::Select && c > 0 && !it.flat[c - 1]) at.emplace_back(n, static_cast<int>(c) - 1);
                todo.emplace_back(it.children[c], std::move(at));
            }
        };
        while (!todo.empty()) {
            const auto [n, at] = std::move(todo.back());
            todo.pop_back();
            Item& it = nodes_[static_cast<std::size_t>(n)];
            if (it.call >= 0) {
                CallOf& c = calls_[static_cast<std::size_t>(it.call)];
                const std::size_t m = common(c.path, at);
                if (m == c.path.size()) continue;
                c.path.resize(m);
                it.path = c.path;
                for (const auto& input : c.inputs)
                    if (input.first >= 0) todo.emplace_back(input.first, c.path);
                continue;
            }
            const std::size_t m = common(it.path, at);
            if (!it.name.empty() || m == it.path.size()) continue;
            const Path old = it.path;
            it.path.resize(m);
            it.guarded = true;
            operands(n);
            if (it.kind != Kind::Select || (it.flat[0] && it.flat[1])) continue;
            // The blocks of its branches move with it.
            const auto move = [&](Path& p) {
                if (p.size() <= old.size() || p[old.size()].first != n) return false;
                p.erase(p.begin() + static_cast<std::ptrdiff_t>(m), p.begin() + static_cast<std::ptrdiff_t>(old.size()));
                return true;
            };
            for (int q = first_new_; q < n; ++q) {
                Item& inner = nodes_[static_cast<std::size_t>(q)];
                if (!move(inner.path)) continue;
                inner.guarded = true;
                if (inner.call < 0) operands(q);
            }
            for (CallOf& c : calls_)
                if (move(c.path))
                    for (const auto& input : c.inputs)
                        if (input.first >= 0) todo.emplace_back(input.first, c.path);
        }
    }

    // Emits the items computed in the block `path` (children first), then
    // recurses into the branches of its selects.
    void emit_block(const Path& path, const std::string& indent)
    {
        const auto found = by_path_.find(path);
        if (found == by_path_.end()) return;
        const std::vector<int> ids = found->second;
        for (int id : ids) {
            check_length(code_, l_);
            emit_item(id, indent);
        }
    }

    // The name of the value of item id, which is computed now if it is not yet: before the others of its block, when
    // a call needs it.
    const std::string& named(int id, const std::string& indent)
    {
        if (nodes_[static_cast<std::size_t>(id)].name.empty()) emit_item(id, indent);
        return nodes_[static_cast<std::size_t>(id)].name;
    }

    // Emits what item id stands for if it belongs to the block of at most `depth` selects.
    void emit_outside(int id, std::size_t depth, const std::string& indent)
    {
        id = resolved(id);
        const Item& it = nodes_[static_cast<std::size_t>(id)];
        const std::size_t at = it.call >= 0 ? calls_[static_cast<std::size_t>(it.call)].path.size() : it.path.size();
        if (it.name.empty() && at <= depth) emit_item(id, indent);
    }

    // Emits what the block `path` and those in it read from the blocks of at most `depth` selects.
    void emit_around(const Path& path, std::size_t depth, const std::string& indent)
    {
        const auto found = by_path_.find(path);
        if (found == by_path_.end()) return;
        const auto read = [&](int c) { emit_outside(c, depth, indent); };
        for (int id : found->second) {
            const Item& it = nodes_[static_cast<std::size_t>(id)];
            if (it.call >= 0) {
                for (const auto& input : calls_[static_cast<std::size_t>(it.call)].inputs)
                    if (input.first >= 0) read(input.first);
                continue;
            }
            for (int c : it.children) read(c);
            if (it.kind != Kind::Select) continue;
            Path first = path, second = path;
            first.emplace_back(id, 0);
            second.emplace_back(id, 1);
            emit_around(first, depth, indent);
            emit_around(second, depth, indent);
        }
    }

    void emit_call(const CallOf& c, const std::string& indent)
    {
        std::string arguments;
        for (const auto& [id, condition] : c.inputs)
            arguments += (arguments.empty() ? "" : ", ") + (id < 0 ? "Scalar(" + condition + ")" : named(id, indent));
        const std::string v = "v" + std::to_string(count_++);
        if (c.results.size() == 1) {
            code_ << indent << "const Scalar " << v << " = " << Formulas::name(c.formula) << "(" << arguments << ");\n";
            nodes_[static_cast<std::size_t>(c.results.front())].name = v;
            return;
        }
        code_ << indent << "Scalar " << v << "[" << c.results.size() << "];\n";
        code_ << indent << Formulas::name(c.formula) << "(" << arguments << (arguments.empty() ? "" : ", ") << v << ");\n";
        for (std::size_t q = 0; q < c.results.size(); ++q)
            if (c.results[q] >= 0) nodes_[static_cast<std::size_t>(c.results[q])].name = v + "[" + std::to_string(q) + "]";
    }

    void emit_item(int id, const std::string& indent)
    {
        Item& it = nodes_[static_cast<std::size_t>(id)];
        if (!it.name.empty()) return;
        if (it.call >= 0) {
            CallOf& c = calls_[static_cast<std::size_t>(it.call)];
            if (!c.written) {
                c.written = true;
                emit_call(c, indent);
            }
            return; // (a value that only the formula itself uses gets no name)
        }
        const Node& n = p_.node(std::get<0>(it.key));
        const auto name_of = [&](std::size_t c) { return named(it.children[c], indent); };
        if (it.kind == Kind::Alias) {
            it.name = name_of(0);
            return;
        }
        if (it.kind == Kind::Select) {
            const std::string condition = name_of(0);
            const std::string v = "v" + std::to_string(count_++);
            Path first = it.path, second = it.path;
            first.emplace_back(id, 0);
            second.emplace_back(id, 1);
            if (!by_path_.count(first) && !by_path_.count(second)) { // nothing to compute in the branches
                const std::string e = operation_code(Op::Select, 0, 0, {condition, name_of(1), name_of(2)});
                code_ << indent << "const Scalar " << v << " = " << e << ";\n";
                it.name = v;
                return;
            }
            if (!calls_.empty()) {
                // A call may need this value before others of its block, which the branches read.
                emit_around(first, it.path.size(), indent);
                emit_around(second, it.path.size(), indent);
                emit_outside(it.children[1], it.path.size(), indent);
                emit_outside(it.children[2], it.path.size(), indent);
            }
            code_ << indent << "Scalar " << v << ";\n";
            code_ << indent << "if (" << condition << " >= Scalar(0)) {\n";
            for (std::size_t side = 0; side < 2; ++side) {
                emit_block(side == 0 ? first : second, indent.size() < 32 ? indent + "    " : indent);
                const std::string branch = name_of(side + 1);
                code_ << indent << "    " << v << " = " << branch << ";\n";
                code_ << indent << (side == 0 ? "} else {\n" : "}\n");
            }
            it.name = v;
            return;
        }
        std::vector<std::string> from;
        for (std::size_t c = 0; c < it.children.size(); ++c) from.push_back(name_of(c));
        if (n.op == Op::Entry) {
            ++count_;
            it.name = from[0] + "[" + std::to_string(n.index) + "]";
            return;
        }
        const std::string v = "v" + std::to_string(count_++);
        it.name = v;
        if (n.op == Op::Call) {
            // The values of the call into a local array, which the Entry nodes read.
            const CallSpec& c = p_.calls()[static_cast<std::size_t>(n.index)];
            const PointFunction& f = *p_.functions()[static_cast<std::size_t>(c.function)];
            const std::string h = "call" + std::to_string(c.function);
            // Not beyond a wall, where the arguments are no values of the
            // fields and nothing uses the result.
            std::string where;
            for (const auto& all : it.where) {
                std::string w;
                for (const auto& g : all) w += (w.empty() ? "" : " && ") + g;
                if (w.empty()) {
                    where.clear();
                    break;
                }
                where += (where.empty() ? "(" : " || (") + w + ")";
            }
            code_ << indent << "Scalar " << v << "[" << call_shape(f, c.mode).values << "]"
                  << (where.empty() ? "" : " = {}") << ";\n";
            code_ << indent << (where.empty() ? "" : "if (" + where + ") ");
            if (contains_code(f))
                code_ << "declib_point<" << static_cast<int>(c.mode) << ">(" << h << ", code" << c.function << ", " << from[0]
                      << ", " << v << ", " << call_shape(f, c.mode).arguments << ", " << call_shape(f, c.mode).values << ");\n";
            else
                code_ << h << ".f(" << h << ".context, " << static_cast<int>(c.mode) << ", " << from[0] << ", " << v << ");\n";
            return;
        }
        if (n.op == Op::Pack) {
            // A local array of the values, which the Dot nodes loop over.
            code_ << indent << "const Scalar " << v << "[" << from.size() << "] = {";
            for (std::size_t q = 0; q < from.size(); ++q) code_ << (q ? ", " : "") << from[q];
            code_ << "};\n";
            return;
        }
        std::string e;
        if (it.kind == Kind::Load) {
            const Access& a = p_.accesses()[static_cast<std::size_t>(n.index)];
            Offset t;
            const Offset shift = shift_of(it.key);
            for (std::size_t ax = 0; ax < 3; ++ax) t[ax] = shift[ax] + a.offset[ax];
            e = it.buffer ? buffer_entry(*it.buffer, p_.dimension(), t) : load(a, t, it.guarded || anywhere_);
        } else if (n.op == Op::Read || n.op == Op::Guard) {
            e = operation_code(Op::Guard, 0, 0, {from[0], "(" + it.guard + ")", ""});
        } else if (n.op == Op::Dot) {
            const DotRow& d = p_.dots()[static_cast<std::size_t>(n.index)];
            const int w = p_.tables()[static_cast<std::size_t>(d.table)].width;
            e = "declib_dot(T" + std::to_string(d.table) + ".v + " + std::to_string(d.row * w) + ", " + from[0] + ", " +
                std::to_string(w) + ")";
        } else if (n.op == Op::Table) {
            static const char* idx[3] = {"i", "j", "k"};
            const TableAccess& a = p_.table_accesses()[static_cast<std::size_t>(n.index)];
            const auto ax = static_cast<std::size_t>(p_.tables()[static_cast<std::size_t>(a.table)].axis);
            const Table& tb = p_.tables()[static_cast<std::size_t>(a.table)];
            const std::string T = "T" + std::to_string(a.table);
            const std::string at = plus(idx[ax], a.shift + shift_of(it.key)[ax]);
            if (fixed_ && fixed_->count(a.table) && !tb.periodic) // in the interior run: an index of the table
                e = T + ".v[(" + at + ") * " + std::to_string(tb.width) + " + " + std::to_string(a.slot) + "]";
            else
                e = std::string("declib_table<") + (tb.periodic ? "true" : "false") + ">(" + T + ", " + at + ", " +
                    std::to_string(a.slot) + ")";
        } else {
            from.resize(3);
            e = operation_code(n.op, n.index, n.value, {from[0], from[1], from[2]});
        }
        code_ << indent << "const Scalar " << v << " = " << e << ";\n";
    }

    // The distances from the walls (wall_) at which the loads of x, shifted by t, need no clamping.
    void loads_below(Ref x, const Offset& t) const
    {
        if (!below_.insert({x, t}).second) return;
        const Node& n = p_.node(x);
        if (n.op == Op::Read) {
            const Access& a = p_.accesses()[static_cast<std::size_t>(n.index)];
            const auto f = static_cast<std::size_t>(a.field);
            for (std::size_t ax = 0; ax < static_cast<std::size_t>(p_.dimension()); ++ax) {
                if (l_.periodic[f][ax]) continue;
                const int off = t[ax] + a.offset[ax], w = l_.width[f];
                wall_.low[ax] = std::max(wall_.low[ax], -off - w);
                wall_.high[ax] = std::max(wall_.high[ax], off + 1 - w);
                wall_.any = wall_.any || -off > w || off + 1 > w;
            }
        }
        for (Ref c : operands(n))
            if (c >= 0) loads_below(c, t);
    }

    std::string load(const Access& a, const Offset& t, bool clamp) const
    {
        static const char* idx[3] = {"i", "j", "k"};
        const std::string f = "f" + std::to_string(a.field);
        std::string c[3];
        for (int ax = 0; ax < 3; ++ax) {
            const int off = t[static_cast<std::size_t>(ax)];
            c[ax] = std::string("(") + idx[ax] +
                    (off > 0   ? " + " + std::to_string(off)
                     : off < 0 ? " - " + std::to_string(-off)
                               : "") +
                    " - " + f + ".g0[" + std::to_string(ax) + "])";
            const bool wall = clamp && ax < p_.dimension() &&
                              !l_.periodic[static_cast<std::size_t>(a.field)][static_cast<std::size_t>(ax)];
            if (wall && deep_) {
                auto at = wall_.loads.try_emplace(a.field, std::array<std::pair<int, int>, 3>{}).first;
                auto& [low, high] = at->second[static_cast<std::size_t>(ax)];
                low = std::min(low, off);
                high = std::max(high, off);
            }
            if (wall && !deep_)
                c[ax] = "declib_min(declib_max(" + c[ax] + ", 0), " + f + ".gn[" + std::to_string(ax) + "] - 1)";
        }
        const int dim = p_.dimension();
        const int slot =
            l_.slots[static_cast<std::size_t>(a.field)].s[stag::detail::stratum_index(a.stratum, dim)][a.component];
        return f + (a.exterior ? ".e" : ".x") + "[((" + c[2] + " * " + f + ".gn[1] + " + c[1] + ") * " + f +
               ".gn[0] + " + c[0] + ") * " +
               std::to_string(l_.epe[static_cast<std::size_t>(a.field)]) + " + " + std::to_string(slot) + "]";
    }

    // The condition that the point p + t of `stratum` of field f is in the
    // domain, on the non-periodic axes where it can be outside ("" if it
    // cannot be).
    std::string inside(int f, unsigned stratum, const Offset& t, unsigned axes = 7) const
    {
        static const char* idx[3] = {"i", "j", "k"};
        const auto& per = l_.periodic[static_cast<std::size_t>(f)];
        std::string g;
        auto add = [&](const std::string& c) { g += (g.empty() ? "" : " && ") + c; };
        if (axes & guard_outside) {
            // Beyond a wall (never far from the walls); with guard_owned, next to the cells the rank owns.
            const bool owned = axes & guard_owned;
            if (owned) wall_.owned_guard = true;
            std::string own;
            for (int ax = 0; ax < p_.dimension(); ++ax) {
                const std::size_t ua = static_cast<std::size_t>(ax);
                const int off = t[ua];
                const int hi = (stratum >> ax) & 1u ? 1 : 0, reader = (reader_ >> ax) & 1u ? 1 : 0;
                const std::string a = std::to_string(ax), pos = plus(idx[ax], off);
                const std::string first = "o.lo[" + a + "]", end = first + " + o.n[" + a + "]", N = "a.N[" + a + "]";
                const std::string below = pos + " < 0", above = pos + " > " + N + (hi ? " - 1" : "");
                const std::string g0 = "f" + std::to_string(f) + ".g0[" + a + "]";
                const std::string gn = "f" + std::to_string(f) + ".gn[" + a + "]";
                std::string mine = "(" + pos + " >= " + first + " && " + pos + " < " + end + ")";
                if (!per[ua]) {
                    const bool low = anywhere_ || off < 0, high = anywhere_ || off - reader > -hi;
                    if (deep_) {
                        if (low) wall_.low[ua] = std::max(wall_.low[ua], -off);
                        if (high) wall_.high[ua] = std::max(wall_.high[ua], off + hi);
                        wall_.any = wall_.any || low || high;
                    } else {
                        if (low) g += (g.empty() ? "" : " || ") + below;
                        if (high) g += (g.empty() ? "" : " || ") + above;
                    }
                    mine = "(" + below + " ? " + first + " == 0 && " + pos + " >= " + g0 + " : " + pos + " >= " + N +
                           " ? " + end + " == " + N + " && " + pos + " < " + g0 + " + " + gn + " : " + mine + ")";
                }
                own += " && " + mine;
            }
            if (g.empty()) return "false";
            return owned ? "(" + g + ")" + own : "(" + g + ")";
        }
        if (axes & guard_owned) {
            wall_.owned_guard = true;
            // Owned by the rank: in its element range [o.lo, o.lo + o.n) of the statement's output (the grids of
            // one topology share it), or in the plane at the high wall of a stratum that does not extend along
            // the axis, which the last rank owns.
            for (int ax = 0; ax < p_.dimension(); ++ax) {
                const std::size_t ua = static_cast<std::size_t>(ax);
                const int off = t[ua];
                const std::string pos = std::string(idx[ax]) + (off > 0   ? " + " + std::to_string(off)
                                                                : off < 0 ? " - " + std::to_string(-off)
                                                                          : "");
                const std::string a = std::to_string(ax);
                add(pos + " >= o.lo[" + a + "]");
                if (!per[ua] && !((stratum >> ax) & 1u))
                    add("(" + pos + " < o.lo[" + a + "] + o.n[" + a + "] || (" + pos + " == a.N[" + a + "] && o.lo[" +
                        a + "] + o.n[" + a + "] == a.N[" + a + "]))");
                else
                    add(pos + " < o.lo[" + a + "] + o.n[" + a + "]");
            }
            return g;
        }
        if (axes & guard_ghosted) {
            // In the ghosted box of f, where the ghost layers do not already hold the point.
            for (int ax = 0; ax < p_.dimension(); ++ax) {
                const int off = t[static_cast<std::size_t>(ax)], w = l_.width[static_cast<std::size_t>(f)];
                // (The last vertex the rank owns at the upper wall has one ghost layer less above it.)
                const int above = w - (((reader_ >> ax) & 1u) ? 0 : 1);
                if (off == 0 || (!anywhere_ && off >= -w && off <= above)) continue;
                const std::string a = std::to_string(ax), b = "f" + std::to_string(f);
                const std::string pos = plus(idx[ax], off);
                if (anywhere_ || off < 0) add(pos + " >= " + b + ".g0[" + a + "]");
                if (anywhere_ || off > 0) add(pos + " < " + b + ".g0[" + a + "] + " + b + ".gn[" + a + "]");
                wall_.owned_guard = true;
            }
        }
        for (int ax = 0; ax < p_.dimension(); ++ax) {
            const std::size_t ua = static_cast<std::size_t>(ax);
            if (per[ua] || !((axes >> ax) & 1u)) continue;
            const int off = t[ua];
            const int hi = (stratum >> ax) & 1u ? 1 : 0;     // valid up to N - hi
            const int reader = (reader_ >> ax) & 1u ? 1 : 0; // the box goes up to N - reader
            const std::string pos = std::string(idx[ax]) + (off > 0   ? " + " + std::to_string(off)
                                                            : off < 0 ? " - " + std::to_string(-off)
                                                                      : "");
            const bool low = anywhere_ || off < 0, high = anywhere_ || off - reader > -hi;
            if (deep_) {
                if (low) wall_.low[ua] = std::max(wall_.low[ua], -off);
                if (high) wall_.high[ua] = std::max(wall_.high[ua], off + hi);
                wall_.any = wall_.any || low || high;
                continue;
            }
            if (low) add(pos + " >= 0");
            if (high) add(pos + " <= a.N[" + std::to_string(ax) + "]" + (hi ? " - 1" : ""));
        }
        return g;
    }

    const Program& p_;
    const Known* known_ = nullptr;
    const std::map<int, std::vector<Scalar>>* fixed_ = nullptr;
    const std::set<int>* uniform_ = nullptr;
    std::unordered_map<Ref, bool> zero_; // zero()
    std::set<std::pair<int, int>> table_reads_;
    bool deep_ = false;
    mutable WallDistance wall_;
    mutable std::unordered_set<std::pair<Ref, Offset>, KeyHash> below_; // what loads_below() has visited
    const Layouts& l_;
    const Values& inlined_;
    unsigned reader_;
    std::string indent_;
    std::string root_guard_; // used_where()
    bool anywhere_; // the point (i, j, k) itself may be outside the domain: every load clamped, both bounds checked
    const std::map<BufferKey, BufferUse>* buffers_; // inlined values read from buffers (null: none)
    std::vector<Item> nodes_;
    std::vector<int> length_; // length()
    std::unordered_map<Key, int, KeyHash> index_;
    std::map<Identity, int> same_; // the items by what they compute
    // The numbers of what identities name: loads, entries of tables (table, slot, shift), literals and conditions.
    std::map<Access, long> loads_;
    std::map<std::array<int, 3>, long> entries_;
    std::map<std::string, long> names_;
    std::map<Path, std::vector<int>> by_path_;
    std::vector<CallOf> calls_;
    int number_ = -1; // among the bodies of the source (Formulas)
    int first_new_ = 0;
    int count_ = 0;
    std::size_t lines_ = 0; // of the items so far, at least
    std::ostringstream code_;
};

// A box of offsets from the point a loop writes, on every axis lo <= t <= hi.
struct OffsetBox {
    Offset lo{0, 0, 0};
    Offset hi{0, 0, 0};
    bool any = false;
    void add(const Offset& a, const Offset& b)
    {
        for (std::size_t ax = 0; ax < 3; ++ax) {
            lo[ax] = any ? std::min(lo[ax], a[ax]) : a[ax];
            hi[ax] = any ? std::max(hi[ax], b[ax]) : b[ax];
        }
        any = true;
    }
};

// The buffered values that expression `root` reads, not through another
// buffered value (inlined values in between recomputed at their offsets),
// with the offsets it reads them at.
std::map<BufferKey, OffsetBox> buffered_reads(const Program& p, Ref root, const Values& inlined,
                                              const std::set<int>& buffered)
{
    std::map<BufferKey, OffsetBox> out;
    std::map<Offset, RefSet> seen;
    std::function<void(Ref, const Offset&, RefSet&)> walk = [&](Ref r, const Offset& s, RefSet& done) {
        if (!done.insert(r)) return;
        const Node& n = p.node(r);
        if (n.op == Op::Read) {
            const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
            const auto m = inlined.find(a.field);
            if (m == inlined.end() || a.exterior) return;
            Offset t;
            for (std::size_t ax = 0; ax < 3; ++ax) t[ax] = s[ax] + a.offset[ax];
            if (buffered.count(a.field))
                out[BufferKey{a.field, a.stratum, a.component}].add(t, t);
            else
                walk(m->second.at({a.stratum, a.component}), t, seen[t]);
            return;
        }
        for (Ref c : operands(n))
            if (c >= 0) walk(c, s, done);
    };
    walk(root, Offset{0, 0, 0}, seen[Offset{0, 0, 0}]);
    return out;
}

// A set of buffers filled together, at the same points by one fill loop:
// on one stratum, the components of one field, or of the fields of one
// group of temporaries (Field::local_group), so the values they share (the
// weights of a reconstruction and their derivatives in every value it
// reads) are computed once. (group, field, stratum): (-1, f, stratum) or
// (group, -1, stratum).
using BufferGroup = std::tuple<int, int, unsigned>;

BufferGroup buffer_group(const Program& p, const BufferKey& k)
{
    const int g = p.field(std::get<0>(k)).local_group;
    return g >= 0 ? BufferGroup{g, -1, std::get<1>(k)} : BufferGroup{-1, std::get<0>(k), std::get<1>(k)};
}

// The buffers of one loop nest, by group: in the order they are filled
// (each after the groups it reads), each on the box of offsets the readers
// of any of its buffers need.
struct BufferPlan {
    std::vector<BufferGroup> order;
    std::map<BufferGroup, std::vector<BufferKey>> members;
    std::map<BufferGroup, OffsetBox> box;
};

BufferPlan plan_buffers(const Program& p, const std::vector<Ref>& roots, const Values& inlined,
                        const std::set<int>& buffered)
{
    BufferPlan plan;
    if (buffered.empty()) return plan;
    const auto group = [&](const BufferKey& k) { return buffer_group(p, k); };
    const auto value = [&](const BufferKey& k) {
        return inlined.at(std::get<0>(k)).at({std::get<1>(k), std::get<2>(k)});
    };
    std::map<BufferGroup, std::set<BufferKey>> members;
    std::map<BufferGroup, OffsetBox> top;
    std::vector<BufferKey> work;
    for (Ref root : roots)
        for (const auto& [k, b] : buffered_reads(p, root, inlined, buffered)) {
            top[group(k)].add(b.lo, b.hi);
            if (members[group(k)].insert(k).second) work.push_back(k);
        }
    // Every buffer read, also through other buffers.
    while (!work.empty()) {
        const BufferKey k = work.back();
        work.pop_back();
        for (const auto& kv : buffered_reads(p, value(k), inlined, buffered))
            if (members[group(kv.first)].insert(kv.first).second) work.push_back(kv.first);
    }
    // What each group reads: the union over its buffers (each filled at every point of the group's box).
    std::map<BufferGroup, std::map<BufferGroup, OffsetBox>> deps;
    std::function<void(const BufferGroup&)> visit = [&](const BufferGroup& g) {
        if (deps.count(g)) return;
        std::map<BufferGroup, OffsetBox> d;
        for (const BufferKey& k : members.at(g))
            for (const auto& [k2, b] : buffered_reads(p, value(k), inlined, buffered)) d[group(k2)].add(b.lo, b.hi);
        deps[g] = d;
        for (const auto& kv : d) visit(kv.first);
        plan.order.push_back(g); // after what it reads
    };
    for (const auto& kv : top) visit(kv.first);
    plan.box = top;
    // Readers before what they read: each box is final before it widens the boxes of the groups it reads.
    for (auto it = plan.order.rbegin(); it != plan.order.rend(); ++it) {
        const OffsetBox b = plan.box.at(*it);
        for (const auto& [g2, d] : deps.at(*it)) {
            Offset lo, hi;
            for (std::size_t ax = 0; ax < 3; ++ax) {
                lo[ax] = b.lo[ax] + d.lo[ax];
                hi[ax] = b.hi[ax] + d.hi[ax];
            }
            plan.box[g2].add(lo, hi);
        }
    }
    for (const auto& [g, ks] : members) plan.members[g] = std::vector<BufferKey>(ks.begin(), ks.end());
    return plan;
}

// The owned statements `owned` (indices into statements) of a kernel, in
// sets that one loop computes together: statements of one stratum that use
// values of the same call of a PointFunction (computed once per point for all
// of them), and every other statement alone.
std::vector<std::vector<std::size_t>> share_calls(const Program& p, const std::vector<const Statement*>& statements,
                                                  const std::vector<Ref>& roots, const std::vector<std::size_t>& owned,
                                                  const Values& inlined)
{
    std::vector<std::vector<std::size_t>> sets;
    if (p.functions().empty()) {
        for (std::size_t t : owned) sets.push_back({t});
        return sets;
    }
    std::map<std::pair<unsigned, Ref>, std::size_t> set_of; // of each stratum and call
    for (std::size_t t : owned) {
        const unsigned stratum = statements[t]->stratum;
        std::set<Ref> calls;
        RefSet seen;
        std::vector<Ref> stack{roots[t]};
        while (!stack.empty()) {
            const Ref r = stack.back();
            stack.pop_back();
            if (r < 0 || !seen.insert(r)) continue;
            const Node& n = p.node(r);
            if (n.op == Op::Call) calls.insert(r);
            if (n.op == Op::Read) {
                const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
                if (auto m = inlined.find(a.field); m != inlined.end() && !a.exterior)
                    stack.push_back(m->second.at({a.stratum, a.component}));
            }
            for (Ref c : operands(n)) stack.push_back(c);
        }
        const std::size_t mine = sets.size();
        sets.push_back({t});
        for (Ref c : calls) {
            const auto [it, first] = set_of.emplace(std::pair{stratum, c}, mine);
            if (first || it->second == mine) continue;
            // Joined with the set of an earlier statement: all of that set moves here.
            const std::size_t other = it->second;
            sets[mine].insert(sets[mine].end(), sets[other].begin(), sets[other].end());
            sets[other].clear();
            for (auto& [key, set] : set_of)
                if (set == other) set = mine;
        }
    }
    std::erase_if(sets, [](const auto& x) { return x.empty(); });
    for (auto& x : sets) std::sort(x.begin(), x.end());
    std::sort(sets.begin(), sets.end());
    return sets;
}

// The field whose ghosted box a guard compares with, else -1. A kernel declares its box also when it reads no value
// of the field: the output itself, or a temporary whose expression replaces the read.
int ghosted_box(const Program& p, const Node& n)
{
    if (n.op != Op::Guard) return -1;
    const GuardSpec& g = p.guards()[static_cast<std::size_t>(n.index)];
    return g.axes & (guard_ghosted | guard_outside) ? g.field : -1;
}

// The interior row of each table that has one: the row of the longest run
// of equal rows, when its entries are small integers (the classes of the
// wall faces, unit weights away from walls). Compiled into the interior box
// of a statement as constants (region splitting, G.6), so they must not
// depend on the resolution: tables of measures or weights of nonuniform
// axes keep their reads. Of such a table only the zeros of the interior
// rows are compiled in (the columns of the wide closure rows at walls; the
// longest run of rows with the same zeros), which drops their terms: the
// other entries of its row are NaN, and are read.
//
// Tables whose rows are the same over most of a bounded axis (`uniform`: the
// weights of difference and interpolation stencils) are read there once, at
// launch, whatever their values.
std::map<int, std::vector<Scalar>> interior_rows(const Program& p, std::set<int>& uniform)
{
    std::map<int, std::vector<Scalar>> rows;
    for (std::size_t t = 0; t < p.tables().size(); ++t) {
        const Table& T = p.tables()[t];
        if (T.matrix || T.count < 1 || T.width < 1) continue;
        const auto w = static_cast<std::size_t>(T.width);
        auto same = [&](int a, int b) {
            return std::equal(T.values.begin() + static_cast<long>(a * w),
                              T.values.begin() + static_cast<long>((a + 1) * w), T.values.begin() + static_cast<long>(b * w));
        };
        int best = 0, best_len = 0;
        for (int a = 0; a < T.count;) {
            int b = a + 1;
            while (b < T.count && same(a, b)) ++b;
            if (b - a > best_len) {
                best = a;
                best_len = b - a;
            }
            a = b;
        }
        bool small = true;
        for (std::size_t q = 0; q < w; ++q) {
            const Scalar v = T.values[static_cast<std::size_t>(best) * w + q];
            small = small && std::abs(v) <= Scalar(1 << 20) && std::floor(v) == v;
        }
        if (small) {
            rows.emplace(static_cast<int>(t), std::vector<Scalar>(T.values.begin() + static_cast<long>(best * w),
                                                                 T.values.begin() + static_cast<long>((best + 1) * w)));
            continue;
        }
        const int equal = best, equal_len = best_len;
        auto zero = [&](int a, std::size_t q) { return T.values[static_cast<std::size_t>(a) * w + q] == Scalar(0); };
        auto same_zeros = [&](int a, int b) {
            for (std::size_t q = 0; q < w; ++q)
                if (zero(a, q) != zero(b, q)) return false;
            return true;
        };
        best = best_len = 0;
        for (int a = 0; a < T.count;) {
            int b = a + 1;
            while (b < T.count && same_zeros(a, b)) ++b;
            if (b - a > best_len) {
                best = a;
                best_len = b - a;
            }
            a = b;
        }
        if (!T.periodic && 2 * equal_len > T.count) {
            uniform.insert(static_cast<int>(t));
            best = equal;
        }
        std::vector<Scalar> row(w, std::numeric_limits<Real>::quiet_NaN());
        bool any = false;
        for (std::size_t q = 0; q < w; ++q)
            if (zero(best, q)) {
                row[q] = 0;
                any = true;
            }
        if (any || uniform.count(static_cast<int>(t))) rows.emplace(static_cast<int>(t), std::move(row));
    }
    return rows;
}

// The interior box of a body on a host backend (region splitting, G.6): where
// every wall table the body reads holds its interior row and every point it
// reads is in the domain, a second body has those rows as constants and
// neither the selects on the wall classes nor clamped loads. The box is found
// at launch: its bounds are <name>0lo, <name>0hi, <name>1lo, ... (the runs
// depend on the resolution, the code does not).
struct InteriorBox {
    std::string name;
    std::map<int, std::vector<Scalar>> fixed; // the interior row of each table read that has one
    std::set<std::pair<int, int>> reads;      // the tables the general body reads, with the shifts of their indices
    std::unique_ptr<Body> body;               // null: the general body has nothing to gain
    std::vector<std::string> values;
};

// That of `general`, the body of `roots` made by make(). `f` >= 0: the values
// are used only where the point is in the domain of that field's stratum.
std::unique_ptr<InteriorBox> interior_box(const std::set<std::pair<int, int>>& reads,
                                          const std::function<std::unique_ptr<Body>()>& make,
                                          const std::vector<Ref>& roots, const std::string& name,
                                          const std::map<int, std::vector<Scalar>>& rows,
                                          const std::set<int>& uniform_rows, int f = -1, unsigned stratum = 0)
{
    auto box = std::make_unique<InteriorBox>();
    box->name = name;
    box->reads = reads; // (the interior body leaves out the terms its fixed rows drop)
    for (const auto& [tb, off] : box->reads)
        if (auto r = rows.find(tb); r != rows.end()) box->fixed.emplace(tb, r->second);
    // Deep in the domain the conditions of the walls hold too, unless the
    // body reads guards of ownership.
    for (const bool deep : {true, false}) {
        if (!deep && f >= 0) return box; // (its own condition would stay)
        box->body = make();
        if (!box->fixed.empty()) box->body->fix_tables(&box->fixed, &uniform_rows);
        if (deep) box->body->deep_interior();
        if (deep && f >= 0) (void)box->body->domain_guard(f, stratum); // recorded in wall_distance()
        box->values = box->body->values(roots);
        if (!deep || !box->body->wall_distance().owned_guard) break;
        box->body.reset();
    }
    if (box->body && box->fixed.empty() && !box->body->wall_distance().any) box->body.reset();
    return box;
}
std::unique_ptr<InteriorBox> interior_box(const Body& general, const std::function<std::unique_ptr<Body>()>& make,
                                          const std::vector<Ref>& roots, const std::string& name,
                                          const std::map<int, std::vector<Scalar>>& rows,
                                          const std::set<int>& uniform_rows, int f = -1, unsigned stratum = 0)
{
    auto box = interior_box(general.table_reads(), make, roots, name, rows, uniform_rows, f, stratum);
    if (box->body) general.few_points();
    return box;
}

// The body of `roots` for the points beside an interior box, by class (classes_of()): each class has a loop of its own
// over the elements of a row that are next to each other, without the formulas of the other classes. Along a wall
// these are whole rows, which vectorize as the interior does.
struct ClassLoops {
    ClassTree tree; // empty: one body for all classes is as good
    std::vector<std::unique_ptr<Body>> bodies;
    std::vector<std::vector<std::string>> values;
    std::unique_ptr<Body> conditions;
    std::map<Ref, std::string> name_of;
    std::set<std::pair<int, int>> reads; // the tables they all read
};

ClassLoops class_loops(const Program& p, const std::vector<Ref>& roots, const std::function<std::unique_ptr<Body>()>& make)
{
    ClassLoops c;
    c.tree = classes_of(p, roots);
    if (c.tree.nodes.empty()) return c;
    std::vector<Ref> subjects;
    for (const auto& n : c.tree.nodes)
        if (n.subject >= 0) subjects.push_back(n.subject);
    c.conditions = make();
    const std::vector<std::string> names = c.conditions->values(subjects);
    for (std::size_t q = 0; q < subjects.size(); ++q) c.name_of[subjects[q]] = names[q];
    c.reads = c.conditions->table_reads();
    for (const Known& k : c.tree.cases) {
        c.bodies.push_back(make());
        c.bodies.back()->assume(&k);
        c.values.push_back(c.bodies.back()->values(roots));
        c.reads.insert(c.bodies.back()->table_reads().begin(), c.bodies.back()->table_reads().end());
    }
    return c;
}

// Those loops over begin <= i < end; store(values) writes the values at element i.
void write_class_loops(std::ostringstream& src, const std::string& indent, const ClassLoops& c, const std::string& begin,
                       const std::string& end, const std::function<void(const std::vector<std::string>&)>& store)
{
    src << indent << "const auto class_of = [=](int i) -> int {\n" << indent << "    (void)i;\n" << c.conditions->code();
    const std::function<std::string(int)> number = [&](int at) -> std::string {
        const ClassTree::Node& n = c.tree.nodes[static_cast<std::size_t>(at)];
        if (n.subject < 0) return std::to_string(n.which);
        std::string r;
        for (std::size_t q = 0; q + 1 < n.next.size(); ++q)
            r += "(" + c.name_of.at(n.subject) + " == " + literal(n.next[q].first) + " ? " + number(n.next[q].second) + " : ";
        return r + number(n.next.back().second) + std::string(n.next.size() - 1, ')');
    };
    src << indent << "    return " << number(0) << ";\n" << indent << "};\n";
    src << indent << "for (int next = " << begin << "; next < " << end << ";) {\n";
    src << indent << "const int from = next, wall_class = class_of(from);\n";
    src << indent << "for (++next; next < " << end << " && class_of(next) == wall_class;) ++next;\n";
    src << indent << "const int to = next;\n";
    for (std::size_t q = 0; q < c.bodies.size(); ++q) {
        const Body& body = *c.bodies[q];
        src << indent << (q ? "else " : "") << "if (wall_class == " << q << ") {\n";
        // (A function each: together they are too long to optimize.)
        src << indent << "[=]() " << (body.is_long() ? body.attributes() : "__attribute__((noinline)) {") << long_function << "\n";
        src << indent << "DECLIB_INDEPENDENT\n" << indent << "for (int i = from; i < to; ++i) {\n";
        src << body.code();
        store(c.values[q]);
        src << indent << "}\n";
        src << indent << "}();" << long_function_end << "\n" << indent << "}\n";
    }
    src << indent << "}\n";
}

// The bounds of an interior box, and the entries of the uniform tables it
// reads (C<table>_<slot>, once for all boxes of a scope: `constants`).
void write_interior_bounds(std::ostringstream& src, const Program& p, const InteriorBox& box,
                           const std::set<int>& uniform_rows, std::set<int>& constants)
{
    const std::string& I = box.name;
    const Body::WallDistance& wd = box.body->wall_distance();
    src << "            int ";
    for (int ax = 0; ax < 3; ++ax)
        src << (ax ? ", " : "") << I << ax << "lo = -(1 << 30), " << I << ax << "hi = 1 << 30";
    src << ";\n";
    for (int ax = 0; ax < p.dimension() && wd.any; ++ax) {
        const auto ua = static_cast<std::size_t>(ax);
        const std::string lo = I + std::to_string(ax) + "lo", hi = I + std::to_string(ax) + "hi";
        if (wd.low[ua] > -(1 << 30))
            src << "            " << lo << " = declib_max(" << lo << ", " << wd.low[ua] << "); // conditions of the walls\n";
        if (wd.high[ua] > -(1 << 30))
            src << "            " << hi << " = declib_min(" << hi << ", a.N[" << ax << "] - (" << wd.high[ua] << ") + 1);\n";
        for (const auto& [f, reach] : wd.loads) {
            const auto& [low, high] = reach[ua];
            const std::string g0 = "f" + std::to_string(f) + ".g0[" + std::to_string(ax) + "]";
            src << "            " << lo << " = declib_max(" << lo << ", " << g0 << " - (" << low << ")); " << hi
                << " = declib_min(" << hi << ", " << g0 << " + f" << f << ".gn[" << ax << "] - (" << high << "));\n";
        }
    }
    for (const auto& [tb, r] : box.fixed) {
        if (!uniform_rows.count(tb) || !constants.insert(tb).second) continue;
        for (std::size_t q = 0; q < r.size(); ++q)
            if (std::isnan(PetscRealPart(r[q])))
                src << "            Scalar C" << tb << "_" << q << " = 0;\n            (void)C" << tb << "_" << q << ";\n";
    }
    for (const auto& [tb, off] : box.reads) {
        if (!box.fixed.count(tb)) continue;
        const bool same = uniform_rows.count(tb) > 0;
        const std::string T = "T" + std::to_string(tb);
        const std::string ax = I + std::to_string(p.tables()[static_cast<std::size_t>(tb)].axis);
        const std::vector<Scalar>& r = box.fixed.at(tb);
        src << "            { // interior run of T" << tb << ", read at shift " << off << "\n";
        src << "                const Scalar R[" << r.size() << "] = {";
        for (std::size_t q = 0; q < r.size(); ++q) src << (q ? ", " : "") << literal(r[q]);
        src << "};\n";
        src << "                int rl = 0, rh = 0;\n";
        src << "                declib_run(" << T << ", R, " << (same ? "true" : "false") << ", rl, rh);\n";
        if (same)
            for (std::size_t q = 0; q < r.size(); ++q)
                if (std::isnan(PetscRealPart(r[q])))
                    src << "                if (rh > rl) C" << tb << "_" << q << " = " << T << ".v[declib_max(rl, 0) * "
                        << r.size() << " + " << q << "];\n";
        src << "                " << ax << "lo = declib_max(" << ax << "lo, rl - (" << off << ")); " << ax << "hi = declib_min("
            << ax << "hi, rh - (" << off << "));\n";
        src << "            }\n";
    }
}

// In a row: a0 <= i < a1, the part of begin <= i < end in the interior box
// (empty: a0 = a1 = end), and copies of the entries of the uniform tables
// (locals of the row, so that no write through its pointers can change them).
void write_interior_row(std::ostringstream& src, const std::string& indent, const InteriorBox& box,
                        const std::set<int>& uniform_rows, const std::string& begin, const std::string& end)
{
    const std::string& I = box.name;
    src << indent << "int a0 = " << end << ", a1 = " << end << ";\n";
    src << indent << "if (j >= " << I << "1lo && j < " << I << "1hi && k >= " << I << "2lo && k < " << I << "2hi) {\n";
    src << indent << "    a0 = declib_max(" << begin << ", declib_min(" << I << "0lo, " << end << "));\n";
    src << indent << "    a1 = declib_max(a0, declib_min(" << I << "0hi, " << end << "));\n";
    src << indent << "}\n";
    for (const auto& [tb, r] : box.fixed) {
        if (!uniform_rows.count(tb)) continue;
        for (std::size_t q = 0; q < r.size(); ++q) {
            if (!std::isnan(PetscRealPart(r[q]))) continue;
            const std::string c = std::to_string(tb) + "_" + std::to_string(q);
            src << indent << "const Scalar c" << c << " = C" << c << ";\n" << indent << "(void)c" << c << ";\n";
        }
    }
}

// The loops over the elements begin <= i < end of a row that are outside its
// interior box a0 <= i < a1 (write_interior_row()): below it, then above it.
// (The caller closes two braces.)
void write_loop_beside(std::ostringstream& src, const std::string& indent, const std::string& begin, const std::string& end)
{
    src << indent << "for (int side = 0; side < 2; ++side) { // below and above the interior box\n";
    src << indent << "const int first = side ? a1 : " << begin << ", last = side ? " << end << " : a0;\n";
    src << indent << "DECLIB_INDEPENDENT\n";
    src << indent << "for (int i = first; i < last; ++i) {\n";
}

// The owned statements `owned` (indices into statements) of a kernel in
// one loop nest on a host backend: tiles of rows over the union of their
// boxes, the buffers of `bp` filled one row (2D) or plane (3D) ahead of the
// rows that read them (a ring along the last axis, a box around the tile
// along the others), and in each row the elements of each statement whose
// box holds the row.
void write_buffered_nest(std::ostringstream& src, const Program& p, const Layouts& l,
                         const std::vector<const Statement*>& statements, const std::vector<Ref>& roots,
                         const std::vector<std::size_t>& owned, const std::map<int, int>& slot_of,
                         const Values& inlined, const BufferPlan& bp, const std::map<int, std::vector<Scalar>>& rows,
                         const std::set<int>& uniform_rows, bool* runs)
{
    const int dim = p.dimension();
    std::map<BufferKey, BufferUse> uses;
    std::map<BufferKey, int> number;
    for (const auto& g : bp.order) {
        const OffsetBox& b = bp.box.at(g);
        unsigned ring = 1;
        if (dim >= 2) {
            const auto r = static_cast<std::size_t>(dim - 1);
            while (ring < static_cast<unsigned>(b.hi[r] - b.lo[r] + 1)) ring *= 2;
        }
        for (const BufferKey& k : bp.members.at(g)) {
            BufferUse u;
            u.name = "b" + std::to_string(number.size());
            u.mask = ring - 1;
            number[k] = static_cast<int>(number.size());
            uses[k] = u;
        }
    }
    src << "    { // one loop nest, with buffers:";
    for (std::size_t t : owned) {
        const Statement& st = *statements[t];
        const Field& out = p.field(st.field);
        src << " " << out.name << "[" << stratum_name(st.stratum);
        if (out.ncomp > 1) src << ":" << st.component;
        src << "]";
    }
    src << "\n";
    for (std::size_t q = 0; q < owned.size(); ++q) {
        const std::size_t t = owned[q];
        const Statement& st = *statements[t];
        const Field& out = p.field(st.field);
        const auto os = stag::detail::owned_slots(out.dm, dim, stag::detail::stratum_index(st.stratum, dim));
        src << "        // " << q << ": " << out.name << "[" << stratum_name(st.stratum);
        if (out.ncomp > 1) src << ":" << st.component;
        src << "](p) = " << p.print(st.value, {}, 48) << "\n";
        src << "        constexpr int OS" << q << "[8] = {";
        for (int m = 0; m < 8; ++m) src << (m ? ", " : "") << os.s[m][st.component];
        src << "};\n";
        src << "        const DeclibOut o" << q << " = a.out[" << slot_of.at(st.field) << "];\n";
        src << "        const DeclibBox b" << q << "x = a.box[" << t << "];\n";
    }
    // The union of the boxes that hold elements.
    src << "        int lo0 = 1 << 30, lo1 = 1 << 30, lo2 = 1 << 30, hi0 = -(1 << 30), hi1 = -(1 << 30), hi2 = -(1 << 30);\n";
    for (std::size_t q = 0; q < owned.size(); ++q) {
        const std::string b = "b" + std::to_string(q) + "x";
        src << "        if (" << b << ".hi[0] > " << b << ".lo[0] && " << b << ".hi[1] > " << b << ".lo[1] && " << b
            << ".hi[2] > " << b << ".lo[2]) {\n";
        for (int ax = 0; ax < 3; ++ax) {
            const std::string a = std::to_string(ax);
            src << "            lo" << a << " = declib_min(lo" << a << ", " << b << ".lo[" << a << "]); hi" << a
                << " = declib_max(hi" << a << ", " << b << ".hi[" << a << "]);\n";
        }
        src << "        }\n";
    }
    src << "        const int ni = hi0 - lo0, nj = hi1 - lo1, nk = hi2 - lo2;\n";
    src << "        if (ni > 0 && nj > 0 && nk > 0) {\n";
    // The bodies of the buffers and of the rows, each with its interior box.
    struct Code {
        std::unique_ptr<Body> body;
        std::vector<std::string> values;
        std::unique_ptr<InteriorBox> inner;
    };
    std::set<int> constants;
    // A second body this long would take minutes to compile.
    auto fits = [](const Body& b) { return b.code().size() < 200000; };
    auto bounds = [&](Code& c) {
        if (c.inner && c.inner->body && !fits(*c.inner->body)) c.inner.reset();
        if (!c.inner || !c.inner->body) return;
        if (runs && !c.inner->fixed.empty()) *runs = true;
        write_interior_bounds(src, p, *c.inner, uniform_rows, constants);
    };
    std::map<BufferGroup, Code> fills;
    for (const auto& g : bp.order) {
        const unsigned bstratum = std::get<2>(g);
        const std::vector<BufferKey>& ks = bp.members.at(g);
        const int bf = std::get<0>(ks.front()); // a field of the group: they share their grid
        std::vector<Ref> values;
        for (const BufferKey& k : ks) values.push_back(inlined.at(std::get<0>(k)).at({bstratum, std::get<2>(k)}));
        const auto make = [&] {
            return std::make_unique<Body>(p, l, inlined, bstratum, "                        ", true, &uses);
        };
        Code c;
        c.body = make();
        // Zero beyond a wall, as an inlined value; computed anyway from loads clamped to the ghosted box.
        c.body->used_where(c.body->domain_guard(bf, bstratum));
        c.values = c.body->values(values);
        c.inner = interior_box(*c.body, make, values, "I" + uses.at(ks.front()).name + "_", rows, uniform_rows, bf,
                               bstratum);
        bounds(c);
        fills.emplace(g, std::move(c));
    }
    const auto sets = share_calls(p, statements, roots, owned, inlined);
    std::vector<Code> row_codes(sets.size());
    for (std::size_t s = 0; s < sets.size(); ++s) {
        const unsigned stratum = statements[sets[s].front()]->stratum;
        std::vector<Ref> values;
        for (std::size_t t : sets[s]) values.push_back(roots[t]);
        const auto make = [&] {
            return std::make_unique<Body>(p, l, inlined, stratum, "                    ", false, &uses);
        };
        Code& c = row_codes[s];
        c.body = make();
        c.values = c.body->values(values);
        if (sets[s].size() > 1) continue;
        c.inner = interior_box(*c.body, make, values, "I" + std::to_string(s) + "_", rows, uniform_rows);
        bounds(c);
    }
    // Tiles of at least 32 rows (2D) or 8 rows times 16 planes (3D): the
    // rows or planes of the ring that lie beyond the tile are computed by
    // both tiles.
    const char* min_tj = dim == 1 ? "1" : dim == 2 ? "32" : "8";
    const char* min_tk = dim < 3 ? "1" : "16";
    src << "            const int tj = declib_max(a.tile[0], " << min_tj << "), tk = declib_max(a.tile[1], " << min_tk
        << ");\n";
    src << "            const int ntj = (nj + tj - 1) / tj, ntk = (nk + tk - 1) / tk;\n";
    src << "            " << loop_begin("ntj * ntk", "int t");
    src << "                const int j0 = lo1 + (t % ntj) * tj, k0 = lo2 + (t / ntj) * tk;\n";
    src << "                const int j1 = j0 + tj < lo1 + nj ? j0 + tj : lo1 + nj;\n";
    src << "                const int k1 = k0 + tk < lo2 + nk ? k0 + tk : lo2 + nk;\n";
    std::string fill_ahead, prefill;
    for (const auto& g : bp.order) {
        const OffsetBox& b = bp.box.at(g);
        const unsigned bstratum = std::get<2>(g);
        const std::vector<BufferKey>& ks = bp.members.at(g);
        const int bf = std::get<0>(ks.front()); // a field of the group: they share their grid
        // The group's buffers share their extents: those of the first one.
        const std::string& n = uses.at(ks.front()).name;
        src << "                //";
        for (const BufferKey& k : ks) {
            const Field& kf = p.field(std::get<0>(k));
            src << " " << kf.name << "[" << stratum_name(bstratum);
            if (kf.ncomp > 1) src << ":" << std::get<2>(k);
            src << "]";
        }
        src << " into";
        for (const BufferKey& k : ks) src << " " << uses.at(k).name;
        src << ", at offsets";
        for (int ax = 0; ax < dim; ++ax)
            src << (ax ? " x " : " ") << "[" << b.lo[static_cast<std::size_t>(ax)] << ", "
                << b.hi[static_cast<std::size_t>(ax)] << "]";
        src << "\n";
        src << "                const int " << n << "_i0 = " << plus("lo0", b.lo[0]) << ", " << n
            << "_ni = " << plus("ni", b.hi[0] - b.lo[0]) << ";\n";
        std::string size = std::to_string(uses.at(ks.front()).mask + 1) + "L * " + n + "_ni";
        if (dim == 3) {
            src << "                const int " << n << "_j0 = " << plus("j0", b.lo[1]) << ", " << n
                << "_nj = " << plus("j1 - j0", b.hi[1] - b.lo[1]) << ";\n";
            size += " * " + n + "_nj";
        }
        for (const BufferKey& k : ks) {
            const BufferUse& u = uses.at(k);
            if (u.name != n) {
                src << "                const int " << u.name << "_i0 = " << n << "_i0, " << u.name << "_ni = " << n
                    << "_ni;\n";
                if (dim == 3)
                    src << "                const int " << u.name << "_j0 = " << n << "_j0, " << u.name << "_nj = " << n
                        << "_nj;\n";
            }
            src << "                Scalar* const " << u.name << " = declib_buffer(" << number.at(k) << ", " << size
                << ");\n";
        }
        // One copy of the loop (the compiler would otherwise vectorize one per call).
        const Code& fill = fills.at(g);
        const std::string guard = fill.body->domain_guard(bf, bstratum);
        // (long: optimized less, the points beside an interior box in a function of their own)
        const bool split = fill.inner && fill.inner->body, beside_long = split && fill.body->is_long();
        const std::string attributes = (split ? fill.inner->body.get() : fill.body.get())->count() > longest_optimized
                                           ? "DECLIB_LONG {"
                                           : "__attribute__((noinline)) {";
        if (dim == 3) {
            src << "                auto fill_" << n << " = [&](const int k) " << attributes << "\n";
            src << "                    for (int j = " << n << "_j0; j < " << n << "_j0 + " << n << "_nj; ++j) {\n";
        } else {
            src << "                auto fill_" << n << " = [&](const int j, const int k) " << attributes << "\n";
            src << "                    (void)j; (void)k;\n                    {\n";
        }
        src << "                    const int i0 = " << n << "_i0, i1 = " << n << "_i0 + " << n << "_ni;\n";
        if (fill.body->wall_distance().owned_guard) src << "                    const DeclibOut o = o0;\n";
        const auto store = [&](const std::vector<std::string>& v, const std::string& where) {
            for (std::size_t q = 0; q < ks.size(); ++q) {
                src << "                        " << buffer_entry(uses.at(ks[q]), dim, Offset{0, 0, 0}) << " = ";
                if (where.empty())
                    src << v[q] << ";\n";
                else
                    src << "(" << where << ") ? " << v[q] << " : Scalar(0);\n";
            }
        };
        if (split) {
            write_interior_row(src, "                    ", *fill.inner, uniform_rows, "i0", "i1");
            src << "                    DECLIB_INDEPENDENT\n                    for (int i = a0; i < a1; ++i) { // interior box\n";
            src << fill.inner->body->code();
            store(fill.inner->values, "");
            src << "                    }\n";
        }
        if (beside_long)
            src << "                    if (a0 > i0 || a1 < i1) [&]() " << fill.body->attributes() << long_function << "\n";
        if (split)
            write_loop_beside(src, "                    ", "i0", "i1");
        else
            src << "                    DECLIB_INDEPENDENT\n                    for (int i = i0; i < i1; ++i) {\n";
        src << fill.body->code();
        store(fill.values, guard);
        src << "                    }\n";
        if (split) src << "                    }\n";
        if (beside_long) src << "                    }();" << long_function_end << "\n";
        src << "                    }\n";
        src << "                };\n";
        if (dim == 3) {
            prefill += "                for (int q = " + plus("k0", b.lo[2]) + "; q < " + plus("k0", b.hi[2]) +
                       "; ++q) fill_" + n + "(q);\n";
            fill_ahead += "                fill_" + n + "(" + plus("k", b.hi[2]) + ");\n";
        } else if (dim == 2) {
            prefill += "                for (int q = " + plus("j0", b.lo[1]) + "; q < " + plus("j0", b.hi[1]) +
                       "; ++q) fill_" + n + "(q, k);\n";
            fill_ahead += "                fill_" + n + "(" + plus("j", b.hi[1]) + ", k);\n";
        } else {
            fill_ahead += "                fill_" + n + "(j, k);\n";
        }
    }
    const auto uniform_stride = [&](const Field& out) {
        const auto ol = stag::detail::owned_layout(out.dm);
        for (int m = 1; m < 8; ++m)
            if (ol.dofs[m] != ol.dofs[0]) return std::string("ys");
        return std::to_string(ol.dofs[0]);
    };
    // The elements first <= i < last of a row of each statement, to y with stride ys: one copy of the code for the row
    // and the element on the extra layer, a function whose y the compiler may take to overlap nothing.
    for (std::size_t c = 0; c < sets.size(); ++c) {
        if (sets[c].size() > 1) continue;
        const Code& code = row_codes[c];
        const std::size_t t = sets[c].front();
        const auto q = std::find(owned.begin(), owned.end(), t) - owned.begin();
        const bool apart = code.inner && code.inner->body && code.body->is_long();
        src << "                const auto row" << q
            << " = [=](const int j, const int k, const int first, const int last, Scalar* const __restrict y, const int ys) "
            << (apart ? code.body->attributes() + long_function : "__attribute__((noinline)) {") << "\n";
        src << "                    (void)j; (void)k; (void)ys;\n";
        src << "                    const DeclibOut o = o" << q << ";\n                    (void)o;\n";
        src << "                    DECLIB_INDEPENDENT\n";
        src << "                    for (int i = first; i < last; ++i) {\n";
        src << code.body->code();
        src << "                    y[(i - first) * " << uniform_stride(p.field(statements[t]->field))
            << "] = " << code.values.front() << ";\n";
        src << "                    }\n";
        src << "                };" << (apart ? long_function_end : "") << "\n";
    }
    if (dim == 3) {
        src << prefill;
        src << "                for (int k = k0; k < k1; ++k) {\n";
        src << fill_ahead;
        src << "                for (int j = j0; j < j1; ++j) {\n";
    } else {
        src << "                for (int k = k0; k < k1; ++k) {\n";
        src << prefill;
        src << "                for (int j = j0; j < j1; ++j) {\n";
        src << fill_ahead;
    }
    // The interior boxes of many statements: each in a function, if they are long together (long_loops).
    int interior = 0;
    for (const Code& code : row_codes)
        if (code.inner && code.inner->body) interior += code.inner->body->count();
    const bool interior_apart = interior > longest_optimized;
    for (std::size_t c = 0; c < sets.size(); ++c) {
        const std::vector<std::size_t>& set = sets[c];
        const Body& row = *row_codes[c].body;
        const std::vector<std::string>& v = row_codes[c].values;
        const InteriorBox* const inner = row_codes[c].inner.get();
        const std::size_t t = set.front();
        const std::size_t q = static_cast<std::size_t>(std::find(owned.begin(), owned.end(), t) - owned.begin());
        const Statement& st = *statements[t];
        const Field& out = p.field(st.field);
        const std::string qs = std::to_string(q), b = "b" + qs + "x", o = "o" + qs;
        if (set.size() > 1) {
            src << "                if (j >= " << b << ".lo[1] && j < " << b << ".hi[1] && k >= " << b << ".lo[2] && k < "
                << b << ".hi[2])\n";
            src << "                for (int i = " << b << ".lo[0]; i < " << b << ".hi[0]; ++i) { // " << set.size()
                << " statements that share calls\n";
            src << row.code();
            for (std::size_t s = 0; s < set.size(); ++s) {
                const std::string n =
                    std::to_string(std::find(owned.begin(), owned.end(), set[s]) - owned.begin());
                src << "                    o" << n << ".y[declib_element(o" << n << ", i, j, k) + OS" << n
                    << "[declib_extra(o" << n << ", i, j, k)]] = " << v[s] << ";\n";
            }
            src << "                }\n";
            continue;
        }
        // A row of the owned part of the global vector: constant stride,
        // except the element on the extra layer of the first axis.
        const std::string stride = uniform_stride(out), call = "row" + qs + "(j, k, ";
        src << "                if (j >= " << b << ".lo[1] && j < " << b << ".hi[1] && k >= " << b << ".lo[2] && k < "
            << b << ".hi[2] && " << b << ".hi[0] > " << b << ".lo[0]) { // " << qs << "\n";
        src << "                const int l0 = " << b << ".lo[0], li = " << b << ".hi[0] - l0;\n";
        src << "                const int nreg = l0 + li > " << o << ".lo[0] + " << o << ".n[0] ? li - 1 : li;\n";
        src << "                const unsigned m = declib_extra(" << o << ", l0, j, k);\n";
        src << "                const int ys = " << (stride == "ys" ? o + ".dofs[m]" : stride) << ";\n";
        src << "                Scalar* const yr = " << o << ".y + declib_element(" << o << ", l0, j, k) + OS" << qs
            << "[m];\n";
        if (inner && inner->body) {
            write_interior_row(src, "                ", *inner, uniform_rows, "l0", "l0 + nreg");
            if (interior_apart)
                src << "                const auto row" << qs << "_interior = [=](Scalar* const __restrict yr) "
                    << (inner->body->count() > longest_optimized ? "DECLIB_LONG {" : "__attribute__((noinline)) {") << "\n";
            src << "                DECLIB_INDEPENDENT\n                for (int i = a0; i < a1; ++i) { // interior box\n";
            src << inner->body->code();
            src << "                    yr[(i - l0) * " << stride << "] = " << inner->values.front() << ";\n";
            src << "                }\n";
            if (interior_apart)
                src << "                };\n                if (a1 > a0) row" << qs << "_interior(yr);\n";
            src << "                if (a0 > l0) " << call << "l0, a0, yr, ys);\n";
            src << "                if (a1 < l0 + nreg) " << call << "a1, l0 + nreg, yr + (a1 - l0) * ys, ys);\n";
        } else {
            src << "                " << call << "l0, l0 + nreg, yr, ys);\n";
        }
        src << "                if (nreg < li) " << call << "l0 + nreg, l0 + li, " << o << ".y + declib_element(" << o
            << ", l0 + nreg, j, k) + OS" << qs << "[m | 1u], ys);\n";
        src << "                }\n";
    }
    src << "                }\n";
    src << "                }\n";
    src << "            });\n";
    src << "        }\n";
    src << "    }\n";
}

// The kernel of the stored temporaries of a step (Step::stored): their
// statements `locals`, each written to output slot slot_of[field]; the
// statements of one stratum and component (temporaries of one group: one
// grid, one box) in one loop over the cells, their values computed together
// so the work they share is done once per point (in several loops where
// there are many of them), and on a host backend away from walls with the
// statements of the interior.
void write_partials_kernel(std::ostringstream& src, const Program& p, const Layouts& l, const std::string& fn,
                           const std::string& comment, const std::vector<Statement>& locals,
                           const std::map<int, int>& slot_of, bool* runs)
{
    const int dim = p.dimension();
    std::set<int> uniform_rows;
    const std::map<int, std::vector<Scalar>> rows = interior_rows(p, uniform_rows);
    const Values none;
    std::set<int> fields, scalars;
    RefSet seen;
    std::function<void(Ref)> walk = [&](Ref r) {
        if (!seen.insert(r)) return;
        const Node& n = p.node(r);
        if (n.op == Op::Read) {
            const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
            if (const int u = a.exterior ? -1 : p.uniform_scalar(a.field, a.stratum, a.component); u >= 0)
                scalars.insert(u);
            else
                fields.insert(a.field);
        }
        if (n.op == Op::Scalar) scalars.insert(n.index);
        if (const int f = ghosted_box(p, n); f >= 0) fields.insert(f);
        for (Ref c : operands(n))
            if (c >= 0) walk(c);
    };
    for (const auto& t : locals) walk(t.value);
    src << "\n// " << comment << "\n";
    src << "void " << fn << "(const void* args)\n{\n";
    src << "    const DeclibArgs a = *static_cast<const DeclibArgs*>(args);\n";
    for (int f : fields) src << "    const DeclibIn f" << f << " = a.in[" << f << "];\n";
    for (int k : scalars) src << "    const Scalar s" << k << " = a.scalars[" << k << "];\n";
    for (std::size_t t = 0; t < p.tables().size(); ++t)
        src << "    const DeclibTable T" << t << " = a.tables[" << t << "];\n    (void)T" << t << ";\n";
    write_functions(src, p);
    // The statements by (stratum, component), in their order.
    std::map<std::pair<unsigned, int>, std::vector<std::size_t>> by;
    for (std::size_t t = 0; t < locals.size(); ++t) by[{locals[t].stratum, locals[t].component}].push_back(t);
    // One loop for each, but several where there are many: the compile time grows faster than the code of a loop
    // (158 temporaries of a one-sided stencil at walls: 45 s in one loop, 15 s in five).
    constexpr std::size_t most = 48, split = 32;
    std::vector<std::pair<std::pair<unsigned, int>, std::vector<std::size_t>>> loops;
    for (const auto& [key, ts] : by) {
        const std::size_t n = ts.size() <= most ? 1 : (ts.size() + split - 1) / split;
        for (std::size_t q = 0; q < n; ++q)
            loops.emplace_back(key, std::vector<std::size_t>(
                                        ts.begin() + static_cast<std::ptrdiff_t>(q * ts.size() / n),
                                        ts.begin() + static_cast<std::ptrdiff_t>((q + 1) * ts.size() / n)));
    }
    for (const auto& [key, ts] : loops) {
        check_length(src, l);
        const Field& first = p.field(locals[ts.front()].field);
        const auto os = stag::detail::owned_slots(first.dm, dim, stag::detail::stratum_index(key.first, dim));
        src << "    { //";
        for (std::size_t t : ts) src << " " << p.field(locals[t].field).name;
        src << " [" << stratum_name(key.first);
        if (first.ncomp > 1) src << ":" << key.second;
        src << "]\n";
        src << "        constexpr int OS[8] = {";
        for (int m = 0; m < 8; ++m) src << (m ? ", " : "") << os.s[m][key.second];
        src << "};\n";
        // (One grid, one layout: the others are their pointers, which keeps what the loop captures small.)
        src << "        const DeclibOut o0 = a.out[" << slot_of.at(locals[ts.front()].field) << "];\n";
        for (std::size_t q = 0; q < ts.size(); ++q)
            src << "        Scalar* const y" << q << " = a.out[" << slot_of.at(locals[ts[q]].field) << "].y;\n";
        src << "        const DeclibBox b = a.box[" << ts.front() << "];\n";
        src << "        if (b.hi[0] > b.lo[0] && b.hi[1] > b.lo[1] && b.hi[2] > b.lo[2]) {\n";
        std::vector<Ref> roots;
        for (std::size_t t : ts) roots.push_back(locals[t].value);
        const auto make = [&] { return std::make_unique<Body>(p, l, none, key.first, "                "); };
        constexpr bool host = host_kernels;
        const ClassLoops classes = host ? class_loops(p, roots, make) : ClassLoops{};
        const bool by_class = !classes.bodies.empty();
        const std::unique_ptr<Body> cell = by_class ? nullptr : make();
        const std::vector<std::string> v = by_class ? std::vector<std::string>{} : cell->values(roots);
        const std::string zero = literal(Scalar(0));
        const auto all_zero = [&](const std::vector<std::string>& values) {
            return std::all_of(values.begin(), values.end(), [&](const std::string& x) { return x == zero; });
        };
        const auto store = [&](const std::vector<std::string>& values, bool leave_zeros = false) {
            src << "                const int e = declib_element(o0, i, j, k) + OS[declib_extra(o0, i, j, k)];\n";
            for (std::size_t q = 0; q < ts.size(); ++q)
                if (!leave_zeros || values[q] != zero) src << "                y" << q << "[e] = " << values[q] << ";\n";
        };
        bool split_off = false, apart = false;
        if (host) {
            // Rows along the first axis, one per iteration (on host the reverse sweeps' branches keep the
            // three-dimensional range policy from vectorizing; rows measured faster).
            const auto inner = by_class ? interior_box(classes.reads, make, roots, "I", rows, uniform_rows)
                                        : interior_box(*cell, make, roots, "I", rows, uniform_rows);
            split_off = inner->body != nullptr;
            if (split_off) {
                std::set<int> constants;
                if (!inner->fixed.empty()) *runs = true;
                write_interior_bounds(src, p, *inner, uniform_rows, constants);
            }
            src << "            const int nj = b.hi[1] - b.lo[1];\n";
            src << "            " << loop_begin("nj * (b.hi[2] - b.lo[2])", "int t");
            src << "                const int j = b.lo[1] + t % nj, k = b.lo[2] + t / nj;\n";
            if (split_off) {
                write_interior_row(src, "                ", *inner, uniform_rows, "b.lo[0]", "b.hi[0]");
                // (Zeros stay there from when the storage was made: store_temporaries(). The partials in the
                // exterior values are zero away from the walls.)
                if (!all_zero(inner->values)) {
                    src << "                DECLIB_INDEPENDENT\n                for (int i = a0; i < a1; ++i) { // interior box\n";
                    src << inner->body->code();
                    store(inner->values, true);
                    src << "                }\n";
                }
            }
            if (by_class && split_off)
                for (const auto& body : classes.bodies) body->few_points();
            if (by_class) {
                if (split_off) src << "                for (int side = 0; side < 2; ++side) { // below and above the interior box\n"
                                   << "                const int first = side ? a1 : b.lo[0], last = side ? b.hi[0] : a0;\n";
                write_class_loops(src, "                ", classes, split_off ? "first" : "b.lo[0]", split_off ? "last" : "b.hi[0]",
                                  [&](const std::vector<std::string>& values) { store(values); });
                src << (split_off ? "                }\n" : "") << "            });\n        }\n    }\n";
                continue;
            }
            apart = split_off && cell->is_long();
            if (apart) src << "                [=]() " << cell->attributes() << long_function << "\n";
            if (split_off)
                write_loop_beside(src, "                ", "b.lo[0]", "b.hi[0]");
            else
                src << "                DECLIB_INDEPENDENT\n                for (int i = b.lo[0]; i < b.hi[0]; ++i) {\n";
        } else {
            src << "            Kokkos::parallel_for(\"declib::generated\", Kokkos::MDRangePolicy<Exec, "
                   "Kokkos::Rank<3>>({b.lo[0], b.lo[1], b.lo[2]}, {b.hi[0], b.hi[1], b.hi[2]}), KOKKOS_LAMBDA(int "
                   "i, int j, int k) {\n";
        }
        src << cell->code();
        store(v);
        if (host) src << "                }\n";
        if (split_off) src << "                }\n";
        if (apart) src << "                }();" << long_function_end << "\n";
        src << "            });\n";
        src << "        }\n";
        src << "    }\n";
    }
    if (!host_kernels) src << "    Kokkos::fence();\n";
    src << "}\n";
}

// The owned statements `set` (of one stratum, indices into statements) in
// one loop over the rows of their box, on a host backend: what they share is
// computed once per point.
void write_joined_loop(std::ostringstream& src, const Program& p, const Layouts& l,
                       const std::vector<const Statement*>& statements, const std::vector<Ref>& roots,
                       const std::vector<std::size_t>& set, const std::map<int, int>& slot_of, const Values& inlined)
{
    const int dim = p.dimension();
    const Statement& first = *statements[set.front()];
    src << "    { // " << set.size() << " statements that share calls\n";
    std::vector<Ref> values;
    for (std::size_t s = 0; s < set.size(); ++s) {
        const Statement& st = *statements[set[s]];
        const Field& out = p.field(st.field);
        const auto os = stag::detail::owned_slots(out.dm, dim, stag::detail::stratum_index(st.stratum, dim));
        src << "        // " << out.name << "[" << stratum_name(st.stratum);
        if (out.ncomp > 1) src << ":" << st.component;
        src << "](p) = " << p.print(st.value, {}, 48) << "\n";
        src << "        constexpr int OS" << s << "[8] = {";
        for (int m = 0; m < 8; ++m) src << (m ? ", " : "") << os.s[m][st.component];
        src << "};\n";
        src << "        const DeclibOut o" << s << " = a.out[" << slot_of.at(st.field) << "];\n";
        values.push_back(roots[set[s]]);
    }
    Body row(p, l, inlined, first.stratum, "                    ");
    const std::vector<std::string> v = row.values(values);
    src << "        const DeclibOut o = o0;\n        (void)o;\n";
    src << "        const DeclibBox b = a.box[" << set.front() << "];\n";
    src << "        const int nj = b.hi[1] - b.lo[1], nk = b.hi[2] - b.lo[2];\n";
    src << "        if (b.hi[0] > b.lo[0] && nj > 0 && nk > 0)\n";
    src << "            " << loop_begin("nj * nk", "int t");
    src << "                const int j = b.lo[1] + t % nj, k = b.lo[2] + t / nj;\n";
    src << "                DECLIB_INDEPENDENT\n                for (int i = b.lo[0]; i < b.hi[0]; ++i) {\n";
    src << row.code();
    for (std::size_t s = 0; s < set.size(); ++s)
        src << "                    o" << s << ".y[declib_element(o" << s << ", i, j, k) + OS" << s << "[declib_extra(o" << s
            << ", i, j, k)]] = " << v[s] << ";\n";
    src << "                }\n";
    src << "            });\n";
    src << "    }\n";
}

// One kernel: the given statements (their values `roots`, in terms of the
// steps' temporaries where they have them), each written to output slot
// `slot_of[field]`, in loops over the boxes a.box[0], a.box[1], ...; the
// values of `buffered` fields (inlined ones) computed into rolling buffers
// on host backends. Returns whether a loop uses a buffer.
bool write_kernel(std::ostringstream& src, const Program& p, const Layouts& l, const std::string& fn,
                  const std::string& comment, const std::vector<const Statement*>& statements,
                  const std::vector<Ref>& roots, const std::map<int, int>& slot_of, const Values& inlined,
                  const std::set<int>& buffered, bool* runs = nullptr)
{
    bool used_buffers = false;
    std::set<int> uniform_rows;
    const std::map<int, std::vector<Scalar>> rows = interior_rows(p, uniform_rows);
    constexpr bool host = host_kernels;
    const int dim = p.dimension();
    // Fields and scalars read.
    std::set<int> fields, scalars;
    RefSet seen;
    std::function<void(Ref)> walk = [&](Ref r) {
        if (!seen.insert(r)) return;
        const Node& n = p.node(r);
        if (n.op == Op::Read) {
            const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
            if (auto m = inlined.find(a.field); m != inlined.end() && !a.exterior)
                walk(m->second.at({a.stratum, a.component}));
            else if (const int u = a.exterior ? -1 : p.uniform_scalar(a.field, a.stratum, a.component); u >= 0)
                scalars.insert(u);
            else
                fields.insert(a.field);
        }
        if (n.op == Op::Scalar) scalars.insert(n.index);
        if (const int f = ghosted_box(p, n); f >= 0) fields.insert(f);
        for (Ref c : operands(n))
            if (c >= 0) walk(c);
    };
    for (Ref r : roots) walk(r);
    src << "\n// " << comment << "\n";
    src << "void " << fn << "(const void* args)\n{\n";
    src << "    const DeclibArgs a = *static_cast<const DeclibArgs*>(args);\n";
    for (int f : fields) src << "    const DeclibIn f" << f << " = a.in[" << f << "];\n";
    for (int k : scalars) src << "    const Scalar s" << k << " = a.scalars[" << k << "];\n";
    for (std::size_t t = 0; t < p.tables().size(); ++t)
        src << "    const DeclibTable T" << t << " = a.tables[" << t << "];\n    (void)T" << t << ";\n";
    write_functions(src, p);
    // With buffers (host backends), the owned statements run in one loop
    // nest that fills the buffers once for all of them.
    std::vector<std::size_t> owned;
    for (std::size_t t = 0; t < statements.size(); ++t)
        if (statements[t]->region.kind == Region::Kind::Owned) owned.push_back(t);
    bool shared = false;
    if (host && !buffered.empty()) {
        std::vector<Ref> owned_roots;
        for (std::size_t t : owned) owned_roots.push_back(roots[t]);
        const BufferPlan bp = plan_buffers(p, owned_roots, inlined, buffered);
        if (!bp.order.empty()) {
            write_buffered_nest(src, p, l, statements, roots, owned, slot_of, inlined, bp, rows, uniform_rows, runs);
            shared = true;
            used_buffers = true;
        }
    }
    // Without buffers, the statements that share calls run in one loop per set.
    std::set<std::size_t> written;
    if (host && !shared)
        for (const auto& set : share_calls(p, statements, roots, owned, inlined))
            if (set.size() > 1) {
                write_joined_loop(src, p, l, statements, roots, set, slot_of, inlined);
                written.insert(set.begin(), set.end());
            }
    for (std::size_t t = 0; t < statements.size(); ++t) {
        check_length(src, l);
        const Statement& st = *statements[t];
        const Field& out = p.field(st.field);
        if ((shared && st.region.kind == Region::Kind::Owned) || written.count(t)) continue;
        if (st.region.kind == Region::Kind::Exterior) {
            // The exterior values: every cell of a.box[t] (the ghosted box),
            // written into o.ext (null when they are cleared).
            const auto uf = static_cast<std::size_t>(st.field);
            const int slot = l.slots[uf].s[stag::detail::stratum_index(st.stratum, dim)][st.component];
            src << "    { // exterior " << out.name << "[" << stratum_name(st.stratum);
            if (out.ncomp > 1) src << ":" << st.component;
            src << "](p) = " << p.print(st.value, {}, 48) << "\n";
            src << "        const DeclibOut o = a.out[" << slot_of.at(st.field) << "];\n";
            src << "        const DeclibBox b = a.box[" << t << "];\n";
            src << "        const int lo0 = b.lo[0], lo1 = b.lo[1], lo2 = b.lo[2];\n";
            src << "        const int ni = b.hi[0] - lo0, nj = b.hi[1] - lo1, nk = b.hi[2] - lo2;\n";
            src << "        if (ni > 0 && nj > 0 && nk > 0 && o.ext)\n";
            src << "            " << loop_begin("static_cast<long>(ni) * nj * nk", "long q");
            src << "                const int i = lo0 + static_cast<int>(q % ni);\n";
            src << "                const int j = lo1 + static_cast<int>((q / ni) % nj);\n";
            src << "                const int k = lo2 + static_cast<int>(q / (static_cast<long>(ni) * nj));\n";
            Body cell(p, l, inlined, st.stratum, "                ", true);
            const std::string v = cell.value(roots[t], Offset{0, 0, 0});
            cell.few_points();
            src << cell.code();
            src << "                o.ext[(((k - o.g0[2]) * o.gn[1] + (j - o.g0[1])) * o.gn[0] + (i - o.g0[0])) * "
                << l.epe[uf] << " + " << slot << "] = " << v << ";\n";
            src << "            });\n";
            src << "    }\n";
            continue;
        }
        if (st.region.kind == Region::Kind::Outside || st.region.kind == Region::Kind::ExteriorBoundary) {
            // The data part: the cells of a.box[t] (ir::outside_box) outside
            // the domain, written into the ghosted local values o.data; or
            // the exterior values o.ext at the boundary, those cells and the
            // boundary planes of a.box[t] (the ghosted box).
            const bool ext = st.region.kind == Region::Kind::ExteriorBoundary;
            const char* target = ext ? "o.ext" : "o.data";
            const auto uf = static_cast<std::size_t>(st.field);
            const int slot = l.slots[uf].s[stag::detail::stratum_index(st.stratum, dim)][st.component];
            std::string outside;
            static const char* idx[3] = {"i", "j", "k"};
            for (int ax = 0; ax < dim; ++ax) {
                if (l.periodic[uf][static_cast<std::size_t>(ax)]) continue;
                const bool hi = (st.stratum >> ax) & 1u;
                if (ext && !hi) {
                    outside += std::string(outside.empty() ? "" : " || ") + idx[ax] + " <= 0 || " + idx[ax] +
                               " >= a.N[" + std::to_string(ax) + "]";
                    continue;
                }
                outside += std::string(outside.empty() ? "" : " || ") + idx[ax] + " < 0 || " + idx[ax] + " > a.N[" +
                           std::to_string(ax) + "]" + (hi ? " - 1" : "");
            }
            src << "    { // " << out.name << "[" << stratum_name(st.stratum);
            if (out.ncomp > 1) src << ":" << st.component;
            src << "](p " << (ext ? "at the boundary, exterior values" : "outside the domain") << ") = "
                << p.print(st.value, {}, 48) << "\n";
            src << "        const DeclibOut o = a.out[" << slot_of.at(st.field) << "];\n";
            src << "        const DeclibBox b = a.box[" << t << "];\n";
            src << "        const int lo0 = b.lo[0], lo1 = b.lo[1], lo2 = b.lo[2];\n";
            src << "        const int ni = b.hi[0] - lo0, nj = b.hi[1] - lo1, nk = b.hi[2] - lo2;\n";
            if (outside.empty()) {
                src << "        (void)o; (void)ni; (void)nj; (void)nk;\n    }\n";
                continue;
            }
            src << "        if (ni > 0 && nj > 0 && nk > 0 && " << target << ")\n";
            if (host) {
                // By rows: of those inside the domain along the other axes
                // only the ends beyond the walls of the first.
                std::string beside, from = "lo0", to = "lo0 + ni";
                for (int ax = 0; ax < dim; ++ax) {
                    if (l.periodic[uf][static_cast<std::size_t>(ax)]) continue;
                    const bool hi = (st.stratum >> ax) & 1u;
                    const std::string first = ext && !hi ? "1" : "0";
                    const std::string last = "a.N[" + std::to_string(ax) + "]" + (hi || ext ? " - 1" : "");
                    if (ax == 0) {
                        from = first;
                        to = last + " + 1";
                    } else {
                        beside += std::string(beside.empty() ? "" : " && ") + idx[ax] + " >= " + first + " && " + idx[ax] +
                                  " <= " + last;
                    }
                }
                src << "            " << loop_begin("nj * nk", "int row");
                src << "                const int j = lo1 + row % nj, k = lo2 + row / nj;\n";
                src << "                const bool in = " << (beside.empty() ? "true" : beside) << ";\n";
                src << "                const int in0 = in ? " << from << " : lo0 + ni, in1 = in ? " << to << " : lo0 + ni;\n";
                src << "                for (int i = lo0; i < lo0 + ni; ++i) {\n";
                src << "                if (i >= in0 && i < in1) { i = in1 - 1; continue; }\n";
            } else {
                src << "            " << loop_begin("static_cast<long>(ni) * nj * nk", "long q");
                src << "                const int i = lo0 + static_cast<int>(q % ni);\n";
                src << "                const int j = lo1 + static_cast<int>((q / ni) % nj);\n";
                src << "                const int k = lo2 + static_cast<int>(q / (static_cast<long>(ni) * nj));\n";
                src << "                if (!(" << outside << ")) return;\n";
            }
            Body cell(p, l, inlined, st.stratum, "                ", true);
            const std::string v = cell.value(roots[t], Offset{0, 0, 0});
            cell.few_points();
            src << cell.code();
            src << "                " << target
                << "[(((k - o.g0[2]) * o.gn[1] + (j - o.g0[1])) * o.gn[0] + (i - o.g0[0])) * " << l.epe[uf] << " + "
                << slot << "] = " << v << ";\n";
            if (host) src << "                }\n";
            src << "            });\n";
            src << "    }\n";
            continue;
        }
        const auto os = stag::detail::owned_slots(out.dm, dim, stag::detail::stratum_index(st.stratum, dim));
        src << "    { // " << out.name << "[" << stratum_name(st.stratum);
        if (out.ncomp > 1) src << ":" << st.component;
        src << "](p) = " << p.print(st.value, {}, 48) << "\n";
        src << "        constexpr int OS[8] = {";
        for (int m = 0; m < 8; ++m) src << (m ? ", " : "") << os.s[m][st.component];
        src << "};\n";
        src << "        const DeclibOut o = a.out[" << slot_of.at(st.field) << "];\n";
        src << "        const DeclibBox b = a.box[" << t << "];\n";
        src << "        const int lo0 = b.lo[0], lo1 = b.lo[1], lo2 = b.lo[2];\n";
        src << "        const int ni = b.hi[0] - lo0, nj = b.hi[1] - lo1, nk = b.hi[2] - lo2;\n";
        src << "        if (ni > 0 && nj > 0 && nk > 0) {\n";
        if (host) {
            // A row of the owned part of the global vector: constant stride,
            // except the element on the extra layer of the first axis.
            Body row(p, l, inlined, st.stratum, "                    ");
            const std::string v = row.value(roots[t], Offset{0, 0, 0});
            // Strides of the owned layout: a constant of the code when every
            // kind of element has as many values (one for most forms).
            const auto ol = stag::detail::owned_layout(out.dm);
            bool uniform = true;
            for (int m = 1; m < 8; ++m) uniform = uniform && ol.dofs[m] == ol.dofs[0];
            src << "            const int nreg = lo0 + ni > o.lo[0] + o.n[0] ? ni - 1 : ni;\n";
            const auto inner = interior_box(
                row, [&] { return std::make_unique<Body>(p, l, inlined, st.stratum, "                    "); },
                {roots[t]}, "I", rows, uniform_rows);
            const bool split = inner->body != nullptr;
            if (split) {
                if (runs && !inner->fixed.empty()) *runs = true;
                std::set<int> constants;
                write_interior_bounds(src, p, *inner, uniform_rows, constants);
            }
            // Tiles of rows (a.tile[0] rows along the second axis times
            // a.tile[1] planes along the third), one per parallel iteration.
            src << "            const int tj = a.tile[0] > 0 ? a.tile[0] : 1, tk = a.tile[1] > 0 ? a.tile[1] : 1;\n";
            src << "            const int ntj = (nj + tj - 1) / tj, ntk = (nk + tk - 1) / tk;\n";
            src << "            " << loop_begin("ntj * ntk", "int t");
            src << "                const int j0 = lo1 + (t % ntj) * tj, k0 = lo2 + (t / ntj) * tk;\n";
            src << "                const int j1 = j0 + tj < lo1 + nj ? j0 + tj : lo1 + nj;\n";
            src << "                const int k1 = k0 + tk < lo2 + nk ? k0 + tk : lo2 + nk;\n";
            // The elements first <= i < last of a row, to y with stride ys: one
            // copy of the code for the row and the element on the extra layer, a
            // function of its own whose y the compiler may take to overlap
            // nothing (what the function object holds included).
            const std::string stride = uniform ? std::to_string(ol.dofs[0]) : "ys";
            src << "                const auto row = [=](const int j, const int k, const int first, const int last, "
                   "Scalar* const __restrict y, const int ys) "
                << (split && row.is_long() ? row.attributes() + long_function : "__attribute__((noinline)) {") << "\n";
            src << "                    (void)j; (void)k; (void)ys;\n";
            src << "                    DECLIB_INDEPENDENT\n";
            src << "                    for (int i = first; i < last; ++i) {\n";
            src << row.code();
            src << "                    y[(i - first) * " << stride << "] = " << v << ";\n";
            src << "                    }\n";
            src << "                };" << (split && row.is_long() ? long_function_end : "") << "\n";
            src << "                for (int k = k0; k < k1; ++k)\n";
            src << "                for (int j = j0; j < j1; ++j) {\n";
            src << "                const unsigned m = declib_extra(o, lo0, j, k);\n";
            src << "                const int ys = " << (uniform ? stride : "o.dofs[m]") << ";\n";
            src << "                Scalar* const yr = o.y + declib_element(o, lo0, j, k) + OS[m];\n";
            if (!split) {
                src << "                row(j, k, lo0, lo0 + nreg, yr, ys);\n";
            } else {
                write_interior_row(src, "                ", *inner, uniform_rows, "lo0", "lo0 + nreg");
                src << "                DECLIB_INDEPENDENT\n";
                src << "                for (int i = a0; i < a1; ++i) { // interior box\n";
                src << inner->body->code();
                src << "                    yr[(i - lo0) * " << stride << "] = " << inner->values.front() << ";\n";
                src << "                }\n";
                src << "                if (a0 > lo0) row(j, k, lo0, a0, yr, ys);\n";
                src << "                if (a1 < lo0 + nreg) row(j, k, a1, lo0 + nreg, yr + (a1 - lo0) * ys, ys);\n";
            }
            src << "                if (nreg < ni) row(j, k, lo0 + nreg, lo0 + ni, o.y + declib_element(o, lo0 + nreg, j, k) + OS[m | 1u], ys);\n";
            src << "                }\n";
            src << "            });\n";
        } else {
            Body cell(p, l, inlined, st.stratum, "                ");
            const std::string v = cell.value(roots[t], Offset{0, 0, 0});
            src << "            Kokkos::parallel_for(\"declib::generated\", Kokkos::MDRangePolicy<Exec, "
                   "Kokkos::Rank<3>>({lo0, lo1, lo2}, {b.hi[0], b.hi[1], b.hi[2]}), KOKKOS_LAMBDA(int i, int j, "
                   "int k) {\n";
            src << cell.code();
            src << "                o.y[declib_element(o, i, j, k) + OS[declib_extra(o, i, j, k)]] = " << v << ";\n";
            src << "            });\n";
        }
        src << "        }\n";
        src << "    }\n";
    }
    if (!host_kernels) src << "    Kokkos::fence();\n";
    src << "}\n";
    return used_buffers;
}

// Kernels whose code is the same but for the fields they read and for
// constants (the sweeps of an iteration, the stages of a repeated
// expression) compiled once: a function of those, called by each of them.
// `pieces`: the text of each kernel. The text of the others stays as it is.
// Returns the pieces of the new text, each without the others.
std::vector<std::string> share_kernels(const std::vector<std::string>& pieces)
{
    if (pieces.size() == 1) return pieces; // cutting a text takes ten times its memory
    // The text cut at the numbers of the fields and at the constants, comments left out.
    struct Cut {
        std::string name;                // of the kernel
        std::string text;                // the marks '\1' (a field), '\2' (a constant), '\3' (the name)
        std::vector<int> fields;         // at each mark, by order of appearance
        std::vector<int> order;          // the field of each number
        std::vector<std::string> values; // at each mark
    };
    auto cut = [](const std::string& s) {
        Cut c;
        const auto word = [](char ch) { return std::isalnum(static_cast<unsigned char>(ch)) || ch == '_'; };
        auto field = [&](std::size_t at, std::size_t end) {
            const int f = std::stoi(s.substr(at, end - at));
            auto it = std::find(c.order.begin(), c.order.end(), f);
            c.fields.push_back(static_cast<int>(it - c.order.begin()));
            if (it == c.order.end()) c.order.push_back(f);
            c.text += '\1';
        };
        const std::string in = "a.in[", number = "Scalar(", head = "void declib_";
        for (std::size_t i = 0; i < s.size();) {
            const bool start = i == 0 || !word(s[i - 1]);
            if (s.compare(i, 2, "//") == 0) {
                while (i < s.size() && s[i] != '\n') ++i;
            } else if (start && c.name.empty() && s.compare(i, head.size(), head) == 0) {
                const std::size_t e = s.find('(', i);
                c.name = s.substr(i + 5, e - i - 5);
                c.text += "void \3";
                i = e;
            } else if (start && s.compare(i, in.size(), in) == 0) {
                const std::size_t e = s.find(']', i);
                c.text += in;
                field(i + in.size(), e);
                i = e;
            } else if (start && s[i] == 'f' && i + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[i + 1]))) {
                std::size_t e = i + 1;
                while (e < s.size() && std::isdigit(static_cast<unsigned char>(s[e]))) ++e;
                c.text += 'f';
                field(i + 1, e);
                i = e;
            } else if (start && s.compare(i, number.size(), number) == 0 &&
                       (std::isdigit(static_cast<unsigned char>(s[i + number.size()])) || s[i + number.size()] == '-')) {
                const std::size_t e = s.find(')', i) + 1;
                c.values.push_back(s.substr(i, e - i));
                c.text += '\2';
                i = e;
            } else {
                c.text += s[i++];
            }
        }
        return c;
    };
    std::map<std::string, std::vector<std::size_t>> same;
    std::vector<Cut> cuts;
    for (const auto& s : pieces) {
        cuts.push_back(cut(s));
        std::string key = cuts.back().text;
        for (int f : cuts.back().fields) key += ' ' + std::to_string(f);
        same[key].push_back(cuts.size() - 1);
    }
    std::vector<std::string> texts;
    int shared = 0;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        std::string key = cuts[i].text;
        for (int f : cuts[i].fields) key += ' ' + std::to_string(f);
        const auto& group = same.at(key);
        if (group.size() == 1) {
            texts.push_back(pieces[i]);
            continue;
        }
        if (group.front() != i) continue; // written with the first
        const Cut& c = cuts[i];
        // The constants that differ are arguments, each value once.
        std::map<std::vector<std::string>, int> arguments;
        std::vector<std::string> value(c.values.size());
        for (std::size_t q = 0; q < value.size(); ++q) {
            std::vector<std::string> v;
            for (std::size_t k : group) v.push_back(cuts[k].values[q]);
            if (std::all_of(v.begin(), v.end(), [&](const std::string& x) { return x == v.front(); }))
                value[q] = v.front();
            else
                value[q] = "L" + std::to_string(arguments.emplace(v, static_cast<int>(arguments.size())).first->second);
        }
        const std::string fn = "declib_shared_" + std::to_string(shared++);
        std::string body;
        std::size_t nf = 0, nv = 0;
        for (std::size_t q = 0; q < c.text.size(); ++q) {
            const char ch = c.text[q];
            if (ch == '\1') {
                const std::string f = std::to_string(c.fields[nf++]);
                body += body.ends_with("a.in[") ? "F[" + f + "]" : f;
            } else if (ch == '\2') {
                body += value[nv++];
            } else if (ch == '\3') {
                body += fn;
            } else {
                body += ch;
            }
        }
        const std::string from = "(const void* args)\n{\n    const DeclibArgs a = *static_cast<const DeclibArgs*>(args);\n";
        const std::size_t at = body.find(from);
        if (at == std::string::npos) throw Error("ir::emit: a kernel does not begin as expected");
        std::string to = "(const DeclibArgs a, const int* F, const Scalar* L)\n{\n    (void)F;\n    (void)L;\n";
        // (Copied again in the loops: locals of theirs, which no write can change.)
        std::string locals;
        for (std::size_t q = 0; q < arguments.size(); ++q) {
            const std::string n = std::to_string(q);
            to += "    const Scalar M" + n + " = L[" + n + "], L" + n + " = M" + n + ";\n    (void)L" + n + ";\n";
            locals += "                const Scalar L" + n + " = M" + n + ";\n                (void)L" + n + ";\n";
        }
        body.replace(at, from.size(), to);
        const std::string lambda = host_kernels ? "[=](" : "KOKKOS_LAMBDA(";
        for (std::size_t q = body.find(lambda); q != std::string::npos; q = body.find(lambda, q)) {
            q = body.find("{\n", q) + 2;
            body.insert(q, locals);
        }
        std::string r = "\n// the code of";
        for (std::size_t k : group) r += " " + cuts[k].name;
        r += body;
        for (std::size_t g = 0; g < group.size(); ++g) {
            const Cut& k = cuts[group[g]];
            const std::string& s = pieces[group[g]];
            const std::size_t line = s.find("//");
            r += "\n" + (line == std::string::npos ? std::string() : s.substr(line, s.find('\n', line) - line + 1));
            r += "void " + k.name + "(const void* args)\n{\n    static const int F[] = {";
            for (int f : k.order) r += std::to_string(f) + ", ";
            r += "-1};\n    static const Scalar L[] = {";
            std::vector<std::string> v(arguments.size());
            for (const auto& [values, q] : arguments) v[static_cast<std::size_t>(q)] = values[g];
            for (const auto& x : v) r += x + ", ";
            r += "Scalar(0)};\n    " + fn + "(*static_cast<const DeclibArgs*>(args), F, L);\n}\n";
        }
        texts.push_back(std::move(r));
    }
    return texts;
}

// The files that a long source is cut into, each compiled on its own at the same time as the others: what stands
// between `#if` and `#endif` is only in the file DECLIB_PART. (In one file, which has no DECLIB_PART, are all of them.)
struct Files {
    static constexpr std::size_t shortest = 500'000; // of a file, in characters
    static constexpr int most = 4;
    int parts = 1;
    std::map<std::string, int> part;                        // of each kernel and piece
    std::map<std::string, std::vector<std::string>> pieces; // of the kernels that are cut: they run one after the other

    static std::string only(int q) { return "\n#if !DECLIB_PART || DECLIB_PART == " + std::to_string(q) + "\n"; }
};

// A long kernel as several, each some of its loops: the text of a kernel is the names it reads, then one block for
// each statement. The kernel itself when it is something else.
std::vector<std::string> cut_kernel(const std::string& text, Files& files)
{
    const std::string head = "\nvoid declib_", from = "(const void* args)\n{\n", end = "\n}\n", open = "\n    {", close = "\n    }";
    const std::size_t at = text.find(head), names = text.find(from, at);
    if (text.size() < Files::shortest || at == std::string::npos || names == std::string::npos ||
        text.find(head, at + 1) != std::string::npos || !text.ends_with(end))
        return {text};
    const std::string name = text.substr(at + 6, names - at - 6);
    const std::size_t begin = names + from.size();
    std::size_t block = text.find(open, begin);
    if (block == std::string::npos) return {text};
    const std::string reads = text.substr(begin, block + 1 - begin);
    std::vector<std::string> bodies(1);
    while (block + end.size() < text.size()) {
        // (Nothing else stands at the depth of the blocks.)
        if (text.compare(block, open.size(), open) != 0) return {text};
        std::size_t last = text.find(close, block);
        if (last == std::string::npos) return {text};
        last = text.find('\n', last + 1);
        if (bodies.back().size() > Files::shortest / 2) bodies.emplace_back();
        bodies.back() += text.substr(block + 1, last - block);
        block = last;
    }
    if (bodies.size() == 1) return {text};
    std::vector<std::string> r;
    std::string all = "\n#if !DECLIB_PART\nvoid " + name + from;
    for (const auto& b : bodies) {
        const std::string piece = name + "_" + std::to_string(r.size()) + "_loops";
        r.push_back((r.empty() ? text.substr(0, at) : std::string()) + "\nvoid " + piece + from + reads + b + "}\n");
        files.pieces[name].push_back(piece);
        all += "    " + piece + "(args);\n";
    }
    r.push_back(all + "}\n#endif\n");
    return r;
}

// Divides kernels (their texts) among files of about the same length.
std::string cut_kernels(const std::vector<std::string>& kernels, Files& files)
{
    std::size_t all = 0, longest = Files::shortest;
    for (const auto& t : kernels) all += t.size();
    std::vector<std::string> texts;
    std::string last; // what calls the pieces
    for (const auto& t : kernels) {
        if (!host_kernels || all <= Files::shortest) {
            texts.push_back(t);
            continue;
        }
        std::vector<std::string> cut = cut_kernel(t, files);
        if (cut.size() > 1) {
            last += cut.back();
            cut.pop_back();
        }
        texts.insert(texts.end(), std::make_move_iterator(cut.begin()), std::make_move_iterator(cut.end()));
    }
    for (const auto& t : texts) longest = std::max(longest, t.size());
    if (host_kernels) files.parts = std::clamp(static_cast<int>((all + longest - 1) / longest), 1, Files::most);
    std::vector<std::size_t> order(texts.size()), length(static_cast<std::size_t>(files.parts), 0);
    std::vector<std::string> of(length.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    if (files.parts > 1)
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return texts[a].size() > texts[b].size(); });
    for (std::size_t k : order) {
        const auto q = static_cast<std::size_t>(std::min_element(length.begin(), length.end()) - length.begin());
        length[q] += texts[k].size();
        of[q] += texts[k];
        const std::string start = "\nvoid declib_";
        for (std::size_t at = texts[k].find(start); at != std::string::npos; at = texts[k].find(start, at + 1))
            files.part[texts[k].substr(at + 6, texts[k].find('(', at) - at - 6)] = static_cast<int>(q) + 1;
    }
    if (files.parts == 1) return of.front() + last;
    std::string text;
    for (std::size_t q = 0; q < of.size(); ++q) text += Files::only(static_cast<int>(q) + 1) + of[q] + "#endif\n";
    return text + last;
}

// The fill kernel: the value of every term of every row of the program's
// fill at the points of the row's box, into f.v (kernel_abi.hpp, DeclibFill).
void write_fill_kernel(std::ostringstream& src, const Program& p, const Layouts& l)
{
    const std::map<int, std::map<std::pair<unsigned, int>, Ref>> none;
    std::set<int> fields, scalars;
    RefSet seen;
    std::function<void(Ref)> walk = [&](Ref r) {
        if (!seen.insert(r)) return;
        const Node& n = p.node(r);
        if (n.op == Op::Read) {
            const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
            if (const int u = a.exterior ? -1 : p.uniform_scalar(a.field, a.stratum, a.component); u >= 0)
                scalars.insert(u);
            else
                fields.insert(a.field);
        }
        if (n.op == Op::Scalar) scalars.insert(n.index);
        if (const int f = ghosted_box(p, n); f >= 0) fields.insert(f);
        for (Ref c : operands(n))
            if (c >= 0) walk(c);
    };
    for (const auto& r : p.fill())
        for (const auto& t : r.terms) walk(t.coef);
    const Field& rf = p.field(p.fill_field());
    src << "\n// the matrix: rows of " << rf.name << "\n";
    src << "void declib_fill(const void* args)\n{\n";
    src << "    const DeclibFill fa = *static_cast<const DeclibFill*>(args);\n";
    src << "    const DeclibArgs a = fa.a;\n";
    for (int f : fields) src << "    const DeclibIn f" << f << " = a.in[" << f << "];\n";
    for (int k : scalars) src << "    const Scalar s" << k << " = a.scalars[" << k << "];\n";
    for (std::size_t t = 0; t < p.tables().size(); ++t)
        src << "    const DeclibTable T" << t << " = a.tables[" << t << "];\n    (void)T" << t << ";\n";
    write_functions(src, p);
    src << "    Scalar* const values = fa.v;\n";
    for (std::size_t t = 0; t < p.fill().size(); ++t) {
        const FillRow& r = p.fill()[t];
        const std::size_t K = r.terms.size();
        src << "    { // row " << rf.name << "[" << stratum_name(r.stratum);
        if (rf.ncomp > 1) src << ":" << r.component;
        src << "], " << K << " terms\n";
        src << "        const DeclibBox b = a.box[" << t << "];\n";
        src << "        const long base = fa.base[" << t << "];\n";
        src << "        const int lo0 = b.lo[0], lo1 = b.lo[1], lo2 = b.lo[2];\n";
        src << "        const int ni = b.hi[0] - lo0, nj = b.hi[1] - lo1, nk = b.hi[2] - lo2;\n";
        if (K == 0) {
            src << "        (void)base;\n    }\n";
            continue;
        }
        src << "        if (ni > 0 && nj > 0 && nk > 0)\n";
        src << "            " << loop_begin("static_cast<long>(ni) * nj * nk", "long q");
        src << "                const int i = lo0 + static_cast<int>(q % ni);\n";
        src << "                const int j = lo1 + static_cast<int>((q / ni) % nj);\n";
        src << "                const int k = lo2 + static_cast<int>(q / (static_cast<long>(ni) * nj));\n";
        src << "                (void)i; (void)j; (void)k;\n";
        Body body(p, l, none, r.stratum, "                ");
        std::vector<Ref> roots;
        for (const auto& term : r.terms) roots.push_back(term.coef);
        const std::vector<std::string> v = body.values(roots);
        body.few_points(); // (few beside what inserting them into the matrix takes)
        src << body.code();
        src << "                Scalar* const e = values + base + q * " << K << ";\n";
        for (std::size_t k = 0; k < K; ++k) src << "                e[" << k << "] = " << v[k] << ";\n";
        src << "            });\n";
        src << "    }\n";
        check_length(src, l);
    }
    if (!host_kernels) src << "    Kokkos::fence();\n";
    src << "}\n";
}

// The reduce kernel of step si: the local part of reduction `which` of the
// step (the sum, maximum or minimum of the values of its terms over their
// boxes a.box[0], a.box[1], ...) into result[0] (kernel_abi.hpp, DeclibReduce).
// `runs` is set if a loop looks for the runs of its tables (declib_run()).
void write_reduce_kernel(std::ostringstream& src, const Program& p, const Layouts& l, const Step& s,
                         const std::string& fn, bool* runs)
{
    constexpr bool host = host_kernels;
    const std::map<int, std::map<std::pair<unsigned, int>, Ref>> none;
    std::set<int> uniform_rows;
    const std::map<int, std::vector<Scalar>> rows = interior_rows(p, uniform_rows);
    std::set<int> fields, scalars;
    RefSet seen;
    std::function<void(Ref)> walk = [&](Ref r) {
        if (!seen.insert(r)) return;
        const Node& n = p.node(r);
        if (n.op == Op::Read) {
            const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
            if (const int u = a.exterior ? -1 : p.uniform_scalar(a.field, a.stratum, a.component); u >= 0)
                scalars.insert(u);
            else
                fields.insert(a.field);
        }
        if (n.op == Op::Scalar) scalars.insert(n.index);
        if (const int f = ghosted_box(p, n); f >= 0) fields.insert(f);
        for (Ref c : operands(n))
            if (c >= 0) walk(c);
    };
    for (const auto& r : s.reductions)
        for (std::size_t t = 0; t < r.terms.size(); ++t) walk(term_value(s, r, t));
    src << "\n// reductions of node " << s.node << " (" << s.name << ")\n";
    src << "void " << fn << "(const void* args)\n{\n";
    src << "    const DeclibReduce ra = *static_cast<const DeclibReduce*>(args);\n";
    src << "    const DeclibArgs a = ra.a;\n";
    for (int f : fields) src << "    const DeclibIn f" << f << " = a.in[" << f << "];\n";
    for (int k : scalars) src << "    const Scalar s" << k << " = a.scalars[" << k << "];\n";
    for (std::size_t t = 0; t < p.tables().size(); ++t)
        src << "    const DeclibTable T" << t << " = a.tables[" << t << "];\n    (void)T" << t << ";\n";
    write_functions(src, p);
    src << "    switch (ra.which) {\n";
    for (std::size_t ri = 0; ri < s.reductions.size(); ++ri) {
        const Reduction& r = s.reductions[ri];
        if (r.op == Reduce::Component) continue;
        const char* reducer = r.op == Reduce::Sum ? "Sum" : r.op == Reduce::Max ? "Max" : "Min";
        const std::string identity = r.op == Reduce::Sum   ? "Scalar(0)"
                                     : r.op == Reduce::Max ? literal(std::numeric_limits<Scalar>::lowest())
                                                           : literal(std::numeric_limits<Scalar>::max());
        src << "    case " << ri << ": { // s" << r.scalar << "\n";
        src << "        Scalar total = " << identity << ";\n";
        for (std::size_t t = 0; t < r.terms.size(); ++t) {
            Statement st = r.terms[t];
            st.value = term_value(s, r, t);
            src << "        { // " << p.print(st.value, {}, 48) << " for p in owned(" << p.field(st.field).name << "["
                << stratum_name(st.stratum) << "])\n";
            src << "            const DeclibBox b = a.box[" << t << "];\n";
            src << "            const int lo0 = b.lo[0], lo1 = b.lo[1], lo2 = b.lo[2];\n";
            src << "            const int ni = b.hi[0] - lo0, nj = b.hi[1] - lo1, nk = b.hi[2] - lo2;\n";
            src << "            Scalar part = " << identity << ";\n";
            // Host backends: one parallel iteration per grid row, the
            // elements of the row in an inner loop (no division per element).
            // Device backends: one per cell.
            const std::string ind = host ? "                        " : "                    ";
            const char* cmp = r.op == Reduce::Max ? ">" : "<";
            const auto accumulate = [&](const std::string& in, const std::string& into, const std::string& v) {
                if (r.op == Reduce::Sum)
                    src << in << into << " += " << v << ";\n";
                else
                    src << in << "{ const Scalar w = " << v << "; if (w " << cmp << " " << into << ") " << into << " = w; }\n";
            };
            const auto make = [&] { return std::make_unique<Body>(p, l, none, st.stratum, ind); };
            const std::unique_ptr<Body> body = make();
            const std::string v = body->value(st.value, Offset{0, 0, 0});
            if (host) {
                const auto inner = interior_box(*body, make, {st.value}, "I", rows, uniform_rows);
                const bool split = inner->body != nullptr;
                if (split) {
                    if (!inner->fixed.empty()) *runs = true;
                    std::set<int> constants;
                    write_interior_bounds(src, p, *inner, uniform_rows, constants);
                }
                src << "            if (ni > 0 && nj > 0 && nk > 0)\n";
                src << "                declib_reduce(a, nj * nk, "
                    << (r.op == Reduce::Sum ? 0 : r.op == Reduce::Max ? 1 : 2) << ", part, [=](int t, Scalar& acc) {\n";
                src << "                    const int j = lo1 + t % nj, k = lo2 + t / nj;\n";
                src << "                    (void)j; (void)k;\n";
                const std::string simd = std::string("#pragma omp simd reduction(") +
                                         (r.op == Reduce::Sum ? "+" : r.op == Reduce::Max ? "max" : "min") + " : ";
                // The row's own accumulator (a local, not the reducer's reference).
                src << "                    Scalar racc = " << identity << ";\n";
                if (split) {
                    write_interior_row(src, "                    ", *inner, uniform_rows, "lo0", "lo0 + ni");
                    src << simd << "racc)\n                    for (int i = a0; i < a1; ++i) { // interior box\n";
                    src << inner->body->code();
                    accumulate(ind, "racc", inner->values.front());
                    src << "                    }\n";
                    // The rest of the row in a function of its own.
                    src << "                    if (a0 > lo0 || a1 < lo0 + ni) {\n";
                    src << "                    Scalar rest = " << identity << ";\n                    [=](Scalar& into) "
                        << (body->is_long() ? body->attributes() + long_function : "__attribute__((noinline)) {") << "\n";
                    src << "                    Scalar rs = " << identity << ";\n";
                    src << "                    for (int side = 0; side < 2; ++side) { // below and above the interior box\n";
                    src << "                    const int first = side ? a1 : lo0, last = side ? lo0 + ni : a0;\n";
                    src << simd << "rs)\n                    for (int i = first; i < last; ++i) {\n";
                    src << body->code();
                    accumulate(ind, "rs", v);
                    src << "                    }\n                    }\n                    into = rs;\n";
                    src << "                    }(rest);" << (body->is_long() ? long_function_end : "") << "\n";
                    accumulate("                    ", "racc", "rest");
                    src << "                    }\n";
                } else {
                    src << simd << "racc)\n                    for (int i = lo0; i < lo0 + ni; ++i) {\n";
                    src << body->code();
                    accumulate(ind, "racc", v);
                    src << "                    }\n";
                }
                accumulate("                    ", "acc", "racc");
                src << "                });\n";
            } else {
                src << "            if (ni > 0 && nj > 0 && nk > 0)\n";
                src << "                Kokkos::parallel_reduce(\"declib::reduce\", Kokkos::MDRangePolicy<Exec, "
                       "Kokkos::Rank<3>>({lo0, lo1, lo2}, {b.hi[0], b.hi[1], b.hi[2]}), KOKKOS_LAMBDA(int i, int j, "
                       "int k, Scalar& acc) {\n";
                src << ind << "(void)i; (void)j; (void)k;\n";
                src << body->code();
                accumulate(ind, "acc", v);
                src << "                }, Kokkos::" << reducer << "<Scalar>(part));\n";
            }
            if (r.op == Reduce::Sum)
                src << "            total += part;\n";
            else
                src << "            if (part " << (r.op == Reduce::Max ? ">" : "<") << " total) total = part;\n";
            src << "        }\n";
        }
        src << "        ra.result[0] = total;\n";
        src << "        break;\n";
        src << "    }\n";
    }
    src << "    default: break;\n";
    src << "    }\n";
    src << "}\n";
}

} // namespace

// Whether a step calls a PointFunction whose code the kernels do not contain.
[[maybe_unused]] bool calls_functions(const Program& p, const Step& s)
{
    std::vector<char> seen(p.nodes().size(), 0);
    std::vector<Ref> stack;
    for (const auto& st : s.statements) stack.push_back(st.value);
    for (const auto& r : s.reductions)
        for (const auto& t : r.terms) stack.push_back(t.value);
    while (!stack.empty()) {
        const Ref r = stack.back();
        stack.pop_back();
        if (r < 0 || seen[static_cast<std::size_t>(r)]) continue;
        seen[static_cast<std::size_t>(r)] = 1;
        const Node& n = p.node(r);
        if (n.op == Op::Call &&
            !contains_code(*p.functions()[static_cast<std::size_t>(p.calls()[static_cast<std::size_t>(n.index)].function)]))
            return true;
        for (Ref c : operands(n)) stack.push_back(c);
    }
    return false;
}

std::string no_kernel(const Program& p, const Step& s)
{
    if (!s.lowered) return "opaque";
    const Field& out = p.field(s.output);
    if (!is_stag(out.dm)) return "output not on the grid";
    if constexpr (!host_kernels)
        if (calls_functions(p, s)) return "calls a function without code, which runs on the host only";
    std::set<std::pair<unsigned, int>> written;
    for (const auto& st : s.statements) written.emplace(st.stratum, st.component);
    for (unsigned axes = 0; axes < 8; ++axes)
        if ((out.strata >> axes) & 1u)
            for (int c = 0; c < out.ncomp; ++c)
                if (!written.count({axes, c})) return "does not write every value of its output";
    return {};
}

std::map<int, std::pair<Step, Field>> join_member_data(Program& p)
{
    std::map<int, std::pair<Step, Field>> before;
    MemberData data(p);
    if (!data.any()) return before;
    std::vector<bool> compiled;
    for (const auto& s : p.steps()) compiled.push_back(no_kernel(p, s).empty());
    data.drop_unread(compiled);
    (void)plan_groups(p, compiled, host_kernels, &data);
    return data.take_joined();
}

Emitted outline(const Program& p, EmitPart part)
{
    Emitted e;
    for (const auto& s : p.steps()) {
        const std::string why = no_kernel(p, s);
        e.compiled.push_back(why.empty());
        e.reasons.push_back(why);
    }
    e.plan = plan_groups(p, e.compiled, host_kernels);
    e.fill = part == EmitPart::Evaluation && p.fill_field() >= 0;
    return e;
}

namespace {

// Writes the source of e, with the formulas found so far. False if it has to be written again with those that this
// time found.
bool emit(Emitted& e, const Program& p, EmitPart part, std::size_t most, Formulas& formulas)
{
    e = outline(p, part);
    constexpr bool host = host_kernels;
    const int dim = p.dimension();
    std::string pro = prologue;
    replace_all(pro, "SCALAR_TYPE", sizeof(Scalar) == sizeof(double) ? "double" : "float");
    replace_all(pro, "ABI_VERSION", std::to_string(kernel_abi_version));
    replace_all(pro, "EXEC_SPACE", host_kernels ? "" : "using Exec = Kokkos::DefaultExecutionSpace;\n");
    replace_all(pro, "DECLIB_INLINE", host_kernels ? "inline" : "KOKKOS_INLINE_FUNCTION");
    if (!p.functions().empty()) {
        // Only in programs that call functions (the text, and the cached
        // kernels, of the others stays as it was).
        replace_all(pro, "struct DeclibArgs {\n",
                    "struct DeclibFunction {\n    void (*f)(const void* context, int mode, const Scalar* x, Scalar* y);\n"
                    "    const void* context;\n    const void* object;\n    int* failed;\n    Scalar* at;\n};\n\nstruct DeclibArgs {\n");
        pro += function_code(p);
    }
    std::ostringstream src;
    src << pro;
    if (host_kernels) src << host_loops;
    // The loop of Dot nodes, only in programs with matrix tables (the text,
    // and the cached kernels, of the others stays as it was).
    bool matrices = false;
    for (const auto& t : p.tables()) matrices = matrices || t.matrix;
    if (matrices)
        // Not inlined: unrolled into kernels of thousands of dots, the loops
        // took compile times from seconds to over ten minutes (2D directional
        // WENO5 blocks: 18 s against more than 600 s).
        src << "\nstatic " << (host_kernels ? "" : "KOKKOS_FUNCTION ")
            << "__attribute__((noinline)) Scalar declib_dot(const Scalar* m, const Scalar* x, "
               "int n)\n{\n    Scalar s = 0;\n    for (int q = 0; q < n; ++q) s += m[q] * x[q];\n    return s;\n}\n";
    Layouts l;
    l.most = most;
    l.formulas = &formulas;
    l.epe.assign(p.fields().size(), 0);
    l.slots.resize(p.fields().size());
    l.periodic.assign(p.fields().size(), {true, true, true});
    l.width.assign(p.fields().size(), 0);
    for (std::size_t f = 0; f < p.fields().size(); ++f) {
        const Field& fd = p.field(static_cast<int>(f));
        if (!is_stag(fd.dm) || fd.strata == 0) continue;
        l.epe[f] = stag::detail::local_layout(fd.dm).epe;
        l.slots[f] = stag::detail::slots_of(fd.dm, dim);
        l.periodic[f] = periodic_axes(fd.dm);
        l.width[f] = stencil_width(fd);
    }
    // The kernels go after the helpers they use, which only the programs
    // that need them get (the text, and the cached kernels, of the others
    // stays as it was).
    std::ostringstream ksrc;
    std::vector<std::string> pieces; // the kernels of steps and groups, for share_kernels()
    auto end_piece = [&] {
        if (ksrc.tellp() <= 0) return;
        check_length(ksrc, l);
        pieces.push_back(long_loops(few_captures(ksrc.str())));
        ksrc.str({});
    };
    bool buffers = false, runs = false;
    // A step's temporaries (Step::locals), inlined, and its statements in terms of them.
    auto add_locals = [](const Step& st, Values& inlined) {
        if (st.stored) return; // read from storage
        for (const auto& t : st.locals)
            if (t.region.kind == Region::Kind::Owned) inlined[t.field][{t.stratum, t.component}] = t.value;
    };
    auto root_of = [](const Step& st, std::size_t k) {
        return k < st.local_values.size() && st.local_values[k] >= 0 ? st.local_values[k] : st.statements[k].value;
    };
    // The kernel of a step's stored temporaries (Step::stored), before the step's.
    auto write_partials = [&](std::size_t si) {
        const Step& s = p.steps()[si];
        const auto passes = stored_passes(p, s);
        for (std::size_t q = 0; q < passes.size(); ++q) {
            std::map<int, int> slot_of;
            for (const auto& t : passes[q].statements) slot_of.emplace(t.field, static_cast<int>(slot_of.size()));
            e.kernels.push_back("declib_partials_" + std::to_string(si) + (q ? "_" + std::to_string(q) : ""));
            write_partials_kernel(ksrc, p, l, e.kernels.back(),
                                  "node " + std::to_string(s.node) + " (" + s.name + "): values stored " +
                                      (q ? "after these" : "first"),
                                  passes[q].statements, slot_of, &runs);
            end_piece();
        }
    };
    // One kernel per step: for evaluations that keep every node's value
    // (the linearizations read them).
    for (std::size_t si = 0; part == EmitPart::Steps && si < p.steps().size(); ++si) {
        if (!e.compiled[si]) continue;
        const Step& s = p.steps()[si];
        std::vector<const Statement*> sts;
        std::vector<Ref> roots;
        for (std::size_t k = 0; k < s.statements.size(); ++k) {
            sts.push_back(&s.statements[k]);
            roots.push_back(root_of(s, k));
        }
        Values inlined;
        add_locals(s, inlined);
        if (s.stored) write_partials(si);
        const std::vector<int> b = buffered_locals(p, s, host);
        e.kernels.push_back("declib_step_" + std::to_string(si));
        buffers = write_kernel(ksrc, p, l, e.kernels.back(),
                               "node " + std::to_string(s.node) + " (" + s.name + "): " + p.field(s.output).name, sts,
                               roots, {{s.output, 0}}, inlined, std::set<int>(b.begin(), b.end()), &runs) ||
                  buffers;
        end_piece();
    }
    // One kernel per group: the inlined values recomputed (or buffered), the written ones stored.
    for (std::size_t g = 0; part == EmitPart::Evaluation && g < e.plan.groups.size(); ++g) {
        const Group& G = e.plan.groups[g];
        Values inlined;
        std::map<int, int> slot_of;
        for (std::size_t w = 0; w < G.writes.size(); ++w) slot_of[G.writes[w]] = static_cast<int>(w);
        for (int s : G.steps) {
            const Step& st = p.steps()[static_cast<std::size_t>(s)];
            add_locals(st, inlined);
            if (std::find(G.inlined.begin(), G.inlined.end(), st.output) != G.inlined.end())
                for (std::size_t k = 0; k < st.statements.size(); ++k) {
                    const Statement& t = st.statements[k];
                    if (t.region.kind == Region::Kind::Owned)
                        inlined[st.output][{t.stratum, t.component}] = root_of(st, k);
                }
        }
        for (int s : G.steps)
            if (p.steps()[static_cast<std::size_t>(s)].stored) write_partials(static_cast<std::size_t>(s));
        std::vector<const Statement*> sts;
        std::vector<Ref> roots;
        std::string comment = "group " + std::to_string(g) + ": nodes";
        for (int s : G.steps) {
            const Step& st = p.steps()[static_cast<std::size_t>(s)];
            comment += " " + std::to_string(st.node);
            if (slot_of.count(st.output))
                for (std::size_t k = 0; k < st.statements.size(); ++k) {
                    sts.push_back(&st.statements[k]);
                    roots.push_back(root_of(st, k));
                }
        }
        e.kernels.push_back("declib_group_" + std::to_string(g));
        buffers = write_kernel(ksrc, p, l, e.kernels.back(), comment, sts, roots, slot_of, inlined,
                               std::set<int>(G.buffered.begin(), G.buffered.end()), &runs) ||
                  buffers;
        end_piece();
    }
    // One reduce kernel per compiled step with reductions over cells.
    std::string reduce_abi;
    std::vector<std::string> reduces;
    e.reduces.assign(p.steps().size(), false);
    for (std::size_t si = 0; part == EmitPart::Evaluation && si < p.steps().size(); ++si) {
        if (!e.compiled[si]) continue;
        const Step& s = p.steps()[si];
        bool cells = false;
        for (const auto& r : s.reductions) cells = cells || r.op != Reduce::Component;
        if (!cells) continue;
        if (!e.reduce_abi) {
            // Only in programs with reductions: the text (and the cached
            // kernels) of the others stays as it was.
            reduce_abi = "\nstruct DeclibReduce {\n    DeclibArgs a;\n    Scalar* result;\n    int which;\n};\n";
            if (host_kernels) reduce_abi += host_reduce;
            e.reduce_abi = true;
        }
        e.reduces[si] = true;
        e.kernels.push_back("declib_reduce_" + std::to_string(si));
        write_reduce_kernel(ksrc, p, l, s, e.kernels.back(), &runs);
        check_length(ksrc, l);
        reduces.push_back(long_loops(ksrc.str()));
        ksrc.str({});
    }
    if (buffers)
        // Per thread of the host backend, one growing array per buffer of a loop nest.
        src << "\nstatic Scalar* declib_buffer(int which, long n)\n{\n"
               "    thread_local std::vector<std::vector<Scalar>> b;\n"
               "    if (static_cast<int>(b.size()) <= which) b.resize(static_cast<std::size_t>(which) + 1);\n"
               "    auto& v = b[static_cast<std::size_t>(which)];\n"
               "    if (static_cast<long>(v.size()) < n) v.resize(static_cast<std::size_t>(n));\n"
               "    return v.data();\n}\n";
    if (runs)
        // The longest run of rows of a table equal to `row` (where that is
        // not NaN; `same`: and to each other), [lo, hi) (all indices for a
        // periodic table that holds it everywhere).
        src << "\nstatic void declib_run(const DeclibTable& t, const Scalar* row, bool same, int& lo, int& hi)\n{\n"
               "    auto eq = [&](int i, int first) {\n"
               "        for (int q = 0; q < t.width; ++q) {\n"
               "            if (row[q] == row[q] && t.v[i * t.width + q] != row[q]) return false;\n"
               "            if (same && t.v[i * t.width + q] != t.v[first * t.width + q]) return false;\n"
               "        }\n"
               "        return true;\n"
               "    };\n"
               "    lo = 0;\n    hi = 0;\n"
               "    for (int a = 0; a < t.count;) {\n"
               "        if (!eq(a, a)) {\n            ++a;\n            continue;\n        }\n"
               "        int b = a + 1;\n"
               "        while (b < t.count && eq(b, a)) ++b;\n"
               "        if (b - a > hi - lo) {\n            lo = a;\n            hi = b;\n        }\n"
               "        a = b;\n"
               "    }\n"
               "    if (t.periodic && lo == 0 && hi == t.count) {\n        lo = -(1 << 30);\n        hi = 1 << 30;\n    }\n"
               "}\n";
    if (part == EmitPart::Evaluation && p.fill_field() >= 0) {
        write_fill_kernel(ksrc, p, l);
        e.kernels.push_back("declib_fill");
    }
    if (formulas.collecting() && formulas.find()) return false;
    pieces = share_kernels(pieces);
    pieces.insert(pieces.end(), std::make_move_iterator(reduces.begin()), std::make_move_iterator(reduces.end()));
    if (ksrc.tellp() > 0) pieces.push_back(long_loops(ksrc.str()));
    Files files;
    src << formulas.code() << reduce_abi << cut_kernels(pieces, files);
    e.parts = files.parts;
    const std::string body = src.str();
    e.linked_key = "declib_linked_" + hash_text(body);
    // Compiled at run time: the body in an unnamed namespace, with C entry
    // points that the loader looks up by name.
    std::string includes = host_kernels ? "" : "#include <Kokkos_Core.hpp>\n";
    if (host_kernels && buffers) includes = "#include <vector>\n"; // declib_buffer()
    if (host_kernels && std::any_of(p.functions().begin(), p.functions().end(), [](const auto& f) { return contains_code(*f); }))
        includes = "#include <cmath>\n" + includes;
    std::ostringstream rt;
    rt << head << includes << "\nnamespace {\n" << body << "\n} // namespace\n\nextern \"C\" {\n\n";
    const std::string end = e.parts > 1 ? "#endif\n" : "";
    const auto entry = [&](const std::string& k) { return "void " + k + "_entry(const void* args)"; };
    for (const auto& [k, loops] : files.pieces)
        for (const auto& q : loops) rt << "__attribute__((visibility(\"hidden\"))) " << entry(q) << ";\n";
    for (int q = 1; q <= e.parts; ++q) {
        if (e.parts > 1) rt << Files::only(q);
        if (q == 1) rt << "int declib_kernel_abi() { return " << kernel_abi_version << "; }\n";
        for (const auto& k : e.kernels) {
            if (const auto cut = files.pieces.find(k); cut != files.pieces.end()) {
                if (q == 1) {
                    rt << entry(k) << "\n{\n";
                    for (const auto& piece : cut->second) rt << "    " << piece << "_entry(args);\n";
                    rt << "}\n";
                }
                for (const auto& piece : cut->second)
                    if (files.part.at(piece) == q) rt << entry(piece) << " { " << piece << "(args); }\n";
            } else if (files.part.at(k) == q) {
                rt << entry(k) << " { " << k << "(args); }\n";
            }
        }
        rt << end;
    }
    rt << "\n} // extern \"C\"\n";
    e.source = rt.str();
    // Linked into an application ahead of time: the body in a namespace named
    // by its key, registered with the library when the application starts.
    std::ostringstream ln;
    ln << head << includes << "#include <declib/core/linked_kernels.hpp>\n\n// Collected by DecLib++ for declib_add_kernels() "
       << "(see the CMake package); do not edit.\nnamespace " << e.linked_key << " {\n"
       << body << "\nconst ::declib::LinkedKernel kernels[] = {\n";
    for (const auto& k : e.kernels) ln << "    {\"" << k << "\", &" << k << "},\n";
    ln << "};\n\n[[maybe_unused]] const bool registered = ::declib::register_linked_kernels(\"" << e.linked_key << "\", "
       << kernel_abi_version << ", kernels, " << e.kernels.size() << ");\n\n} // namespace " << e.linked_key << "\n";
    e.linked_source = ln.str();
    return true;
}

} // namespace

Emitted emit(const Program& p, EmitPart part, std::size_t most)
{
    Emitted e;
    try {
        Formulas formulas(host_kernels);
        if (!emit(e, p, part, most, formulas)) emit(e, p, part, most, formulas);
    } catch (const TooLong&) {
        e.too_long = true;
        e.kernels.clear();
    }
    return e;
}

} // namespace declib::ir
