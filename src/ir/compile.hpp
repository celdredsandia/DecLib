// Internal: compiling, caching and loading the kernels of a program, and
// running them.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <mpi.h>

#include "declib/forms/form.hpp"
#include "ir/group.hpp"
#include "ir/host_calls.hpp"
#include "ir/kernel_abi.hpp"
#include "ir/program.hpp"

namespace declib::ir {

// Where the kernels of a compiled program came from.
enum class Origin {
    Linked,   // linked into the application ahead of time (declib/core/linked_kernels.hpp)
    Loaded,   // already loaded in this process
    Cache,    // the kernel cache on disk
    Compiled, // compiled now
    Fallback  // none: compilation is not available or failed, the steps run node by node
};

const char* to_string(Origin o);

// A program with the kernels of its steps.
class CompiledProgram {
public:
    explicit CompiledProgram(Program p) : program(std::move(p)), calls(program) {}
    ~CompiledProgram();
    CompiledProgram(const CompiledProgram&) = delete;
    CompiledProgram& operator=(const CompiledProgram&) = delete;

    Program program;
    HostCalls calls;                 // the functions the kernels call
    MPI_Comm comm = MPI_COMM_NULL;   // where the kernels were compiled (collective calls)
    std::vector<bool> lowered;       // by step: it has a kernel (run() needs ensure_step_kernels())
    std::vector<DeclibStep> kernel;  // by step (null: runs node by node, or not compiled yet)
    std::vector<std::string> reason; // by step: why it has no kernel
    std::vector<int> step_of_node;   // the step of each graph node, -1 for arguments and parameters
    // The nodes of the steps in the order in which evaluation with group kernels visits them, if
    // gather_calls() moved a step. Empty: the order of the graph.
    std::vector<int> node_order;
    Origin origin = Origin::Fallback;
    std::string key;                             // the cache key (hash of the source and the build)
    std::string message;                         // why there are no kernels (Fallback), or where they are
    bool too_long = false;                       // there are none: longer than -declib_kernels_max_source
    std::string collected;                       // where the source was collected for linking ("" if not)
    double seconds = 0;                          // time spent compiling (rank 0)
    std::vector<Vec> local;                      // ghosted local values of global coefficient fields (by field)
    mutable std::vector<PetscObjectState> state; // the state of each global coefficient when `local` was filled
    // The state of each coefficient with uniform strata (Program::uniforms())
    // when their scalars were last set (-1: none).
    mutable std::vector<PetscObjectState> uniform_state;
    // The ghosted boxes (first point and size) of the fields that guards compare with, read by a kernel or not.
    std::map<int, std::pair<std::array<int, 3>, std::array<int, 3>>> guard_boxes;
    std::vector<DeclibTable> tables;             // the program's tables, their values in table_memory
    std::shared_ptr<const void> table_memory;    // the tables' values in the default execution space's memory

    GroupPlan plan;                       // the groups of the steps with kernels
    std::vector<DeclibStep> group_kernel; // by group (all null on fallback)
    std::vector<int> group_of_node;       // by graph node: its group, -1 if none
    std::vector<int> last_node;           // by group: the graph node of its last step
    std::array<int, 2> tile{1, 1};        // host row loops: rows and planes per tile (ComposedOptions::row_tile)
    DeclibStep fill_kernel = nullptr;     // the program's fill (null if it has none, or on fallback)
    std::vector<DeclibStep> reduce_kernel; // by step: its reduce kernel (null if none)
    std::vector<std::vector<DeclibStep>> partials_kernel; // by step: those of its stored temporaries (stored_passes())
    // By step and reduction: an earlier step's reduction of the same terms
    // over the same points ({step, reduction}; {-1, -1} if none), whose
    // value it takes instead of computing it again (the derivative nodes
    // recompute their node's reductions, which the node's step computed).
    std::vector<std::vector<std::pair<int, int>>> same_reduction;
    mutable std::vector<Scalar> scalars;   // the run-time scalars, those of reductions as last computed

    // The kernels of the steps (one per lowered step, for the evaluations
    // that keep every node's value): compiled, found in the cache or linked
    // the first time an evaluation needs them, not with the group kernels
    // that evaluation runs. Collective on `comm`. On a failure the steps run
    // node by node (step_message says why).
    void ensure_step_kernels();
    // The steps that read no data of the values computed with them (join_member_data()), as they are by themselves:
    // what their kernels of their own compute, from the values of the node's inputs alone.
    struct Separate {
        int output = -1;
        Step step;
        Field out;
        // Its own stored temporaries: it may write exterior values or outside cells that the step joined with the
        // others leaves out, and then stores more.
        std::vector<StoredPass> passes;
        std::vector<DeclibStep> partials; // their kernels, by pass
    };
    std::map<int, Separate> separate; // by step
    bool steps_tried = false;
    Origin step_origin = Origin::Fallback;
    std::string step_message;
    double step_seconds = 0;

    // Runs the kernel of node `node` on the values x of its inputs into y.
    // False if the node has no kernel (or ensure_step_kernels() has not run).
    bool run(int node, const std::vector<const Form*>& x, Form& y) const;

    // Runs the kernel of group g: reads the values `val` (by graph node) of
    // the fields it reads, and writes the fields it writes into `own` (by
    // graph node).
    void run_group(int g, const std::vector<const Form*>& val, const std::vector<Form*>& own) const;

    // Runs the fill kernel: reads the forms `inputs` (by field) and the
    // coefficients, writes the values of the COO entries into `values`
    // (a pointer in the memory space of the default execution space), row r
    // of the fill from base[r]. False if there is no fill kernel.
    bool run_fill(const std::vector<std::pair<int, const Form*>>& inputs, Scalar* values,
                  const std::vector<long>& base) const;

    // Fills same_reduction (after `lowered`).
    void share_reductions();

    // Frees the expressions of `program`, hundreds of megabytes for a second derivative in 3D: for an owner that runs
    // the group or fill kernels it has and nothing else. Afterwards the program does not print and the host evaluator
    // does not run it, and there are no kernels of single steps.
    void release_expressions();

    // Whether evaluation runs group kernels.
    [[nodiscard]] bool grouped() const { return !group_kernel.empty() && group_kernel.front() != nullptr; }

    // The number of steps with kernels (Fallback: none).
    [[nodiscard]] int kernels() const;

private:
    // Whether a statement reads the exterior values of field f (Access::exterior).
    bool exterior_read(int f) const;
    // A ghosted local vector of zeros on dm: the exterior values of a form that has none.
    Vec zero_exterior(DM dm) const;
    // The ghosted local values of the form x that field f reads: its own, or those of a form on the boundary spread
    // over the grid (on_boundary()), kept until x changes.
    Vec local_of(int f, const Form& x) const;
    struct Spread {
        Vec vec = nullptr;
        PetscObjectId id = 0; // of the form's values, and their state
        PetscObjectState state = -1;
    };
    mutable std::map<int, Spread> spread_; // by field
    mutable std::vector<char> exterior_read_;
    mutable std::map<DM, Vec> zero_exterior_;

    // The form of a field that a graph node writes or stands for, in the current evaluation.
    using FormOf = std::function<const Form*(int field)>;

    // Runs the kernels of the stored temporaries of step s (Step::stored)
    // on `inputs` and adds their storage (forms of their spaces, kept from
    // one evaluation to the next) to `inputs`. Nothing for other steps.
    // Temporaries that nothing they are computed from has changed for since
    // they were stored stay as they are (Revision): the partials of a
    // transpose applied again at one state. value_of: as for revision().
    // alone: for the kernel of the step by itself, where that differs.
    void store_temporaries(int s, std::vector<std::pair<int, const Form*>>& inputs, const FormOf& value_of,
                           const Separate* alone = nullptr) const;
    mutable std::map<int, std::unique_ptr<Form>> stored_;
    mutable std::map<int, std::unique_ptr<Form>> stored_alone_; // those of the steps in `separate`

    // Computes the reductions of step s (its inputs: the forms `inputs`, by
    // field) into `scalars`: the reduce kernel on each rank, then a
    // reduction over the ranks. Collective. Not again while what they read
    // stays the same. `stored`: those that come after the step's stored
    // temporaries, or else those before (reductions_first()).
    void reduce(int s, const std::vector<std::pair<int, const Form*>>& inputs, const FormOf& value_of,
                bool stored) const;

    // What some expressions are computed from: the identities and states
    // (PetscObjectState) of the vectors, and the values of the scalars. Equal
    // revisions give equal values. The states change alike on all ranks, as
    // the ghost exchanges of forms need too (Form::local_vec()).
    using Revision = std::vector<std::uint64_t>;
    // The fields and scalars that expressions read (Reads).
    struct Reads {
        std::set<int> fields, scalars;
        bool calls = false; // a PointFunction too, which may depend on anything: no two revisions are equal
    };
    Reads reads_of(const std::vector<Statement>& statements) const;
    Reads reads_of(const Step& s, const Reduction& r) const;
    Reads reads_of(const Step& s) const; // what its statements and reductions are computed from
    // The revision of `reads`, given the forms `inputs` of an evaluation. A
    // field that an earlier step computes counts as what it is computed from
    // where value_of gives the forms of the graph's nodes (evaluation
    // computes these values again every time), otherwise by its own state.
    Revision revision(const Reads& reads, const std::vector<std::pair<int, const Form*>>& inputs,
                      const FormOf& value_of) const;
    mutable std::map<std::pair<int, std::size_t>, std::pair<Reads, Revision>> stored_at_;  // by step and pass
    mutable std::map<std::pair<int, std::size_t>, std::pair<Reads, Revision>> stored_alone_at_; // those of `separate`
    mutable std::map<std::pair<int, std::size_t>, std::pair<Reads, Revision>> reduced_at_; // by step and reduction
    mutable std::uint64_t launch_with_calls_ = 0;
    mutable std::map<int, Reads> step_reads_;                                              // by step

    void launch(DeclibStep fn, const std::vector<std::pair<int, const Form*>>& inputs,
                const std::vector<std::pair<int, Form*>>& outs, const std::vector<const Statement*>& statements,
                Scalar* fill_values = nullptr, const long* fill_base = nullptr, Scalar* reduce_result = nullptr,
                int reduce_which = 0, const Separate* alone = nullptr) const;
};

// How many times this process has started a generated kernel (the tests
// check with it that operators run generated code, not something else).
long kernel_launches() noexcept;

// How many times an operator's own statements ran on the host evaluator only
// because their source is longer than -declib_kernels_max_source allows.
long launches_left_out() noexcept;
void count_launch_left_out() noexcept;

// How many generated sources the compiler of this process has refused as
// wrong code (not a missing compiler). The operators then still work, on the
// host evaluator, so the test driver fails the test that such a kernel is of.
long rejected_kernels() noexcept;

// How many times this process found the kernels of a program by the index of the kernel cache, without writing their
// source (obtain_kernels(), src/ir/compile.cpp).
long indexed_kernels() noexcept;

// The build used for run-time compilation: the compiler, its flags and the
// libraries linked after the source (DECLIB_KERNEL_CXX, DECLIB_KERNEL_FLAGS
// and DECLIB_KERNEL_LIBS override the configured ones).
struct KernelBuild {
    std::string compiler;
    std::string flags;
    std::string libs;
    bool available = true; // false for a device backend with Kokkos as a static library (kernels could not share it)
    // The instruction set of this host when the flags ask for it (contain
    // "native", e.g. -march=native): a digest of the macros the compiler
    // predefines with these flags. Empty otherwise, where the code does not
    // depend on the CPU. Part of the cache keys, so a kernel built for one
    // CPU is never loaded on another.
    std::string target;
    // compiler, flags and target: what decides the code built from a source.
    std::string identity() const;
};
KernelBuild kernel_build();

// The kernel cache: $DECLIB_KERNEL_CACHE, else $XDG_CACHE_HOME/declib/kernels,
// else $HOME/.cache/declib/kernels, else a directory under the temporary directory.
std::string kernel_cache_dir();

// Emits the kernels that evaluation runs (EmitPart::Evaluation: the group
// kernels, reduce kernels and the fill; the per-step kernels come later,
// CompiledProgram::ensure_step_kernels()) of `p` (and writes their source
// for linking ahead of time into $DECLIB_KERNEL_COLLECT or
// -declib_kernels_collect), then finds
// them linked into the application, or compiles (rank 0 of `comm`, or each
// rank whose file system does not see rank 0's file) or finds in the cache,
// and loads them. Collective on `comm`. Every rank gets the same origin; on any
// failure all fall back to node-by-node evaluation and `message` says why.
std::shared_ptr<CompiledProgram> compile(Program p, MPI_Comm comm);

} // namespace declib::ir
