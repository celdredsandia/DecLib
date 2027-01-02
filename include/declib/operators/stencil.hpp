#pragma once
/**
 * @file
 * @brief StencilOperator: an operator defined by statements on the grid,
 *        with its derivatives, transposes and second derivatives derived.
 */

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "declib/forms/boundary_condition.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/point_function.hpp"
#include "declib/operators/pointwise.hpp"

namespace declib {

/// @cond INTERNAL
namespace ir {
class NodeBuilder;
}
/// @endcond

class Stencil;
class StencilDerivative;

/**
 * @brief A value of a stencil statement: a scalar expression of the values
 *        a Stencil reads, at one point of the grid.
 *
 * Built with Stencil::read(), Stencil::coefficient() and
 * Stencil::constant(), and combined with the arithmetic operators and the
 * functions of namespace %declib::stencil_math; a value belongs to the Stencil
 * that made it.
 */
class StencilValue {
public:
    StencilValue() = default;

    /// @brief The node of the scalar DAG (internal).
    [[nodiscard]] int ref() const noexcept { return ref_; }
    /// @brief The Stencil the value belongs to.
    [[nodiscard]] Stencil* stencil() const noexcept { return st_; }

    StencilValue operator-() const;
    friend StencilValue operator+(const StencilValue& a, const StencilValue& b);
    friend StencilValue operator-(const StencilValue& a, const StencilValue& b);
    friend StencilValue operator*(const StencilValue& a, const StencilValue& b);
    friend StencilValue operator/(const StencilValue& a, const StencilValue& b);
    friend StencilValue operator+(const StencilValue& a, Scalar c);
    friend StencilValue operator+(Scalar c, const StencilValue& a);
    friend StencilValue operator-(const StencilValue& a, Scalar c);
    friend StencilValue operator-(Scalar c, const StencilValue& a);
    friend StencilValue operator*(const StencilValue& a, Scalar c);
    friend StencilValue operator*(Scalar c, const StencilValue& a);
    friend StencilValue operator/(const StencilValue& a, Scalar c);
    friend StencilValue operator/(Scalar c, const StencilValue& a);
    StencilValue& operator+=(const StencilValue& b) { return *this = *this + b; }
    StencilValue& operator-=(const StencilValue& b) { return *this = *this - b; }
    StencilValue& operator*=(const StencilValue& b) { return *this = *this * b; }

private:
    friend class Stencil;
    StencilValue(Stencil* st, int ref) : st_(st), ref_(ref) {}
    Stencil* st_ = nullptr;
    int ref_ = -1;
};

/// @brief Functions of stencil values (StencilValue).
namespace stencil_math {
/// @brief The built-in function @p f of @p a.
[[nodiscard]] StencilValue function_of(PointwiseFunction f, const StencilValue& a);
[[nodiscard]] StencilValue exp(const StencilValue& a);   ///< \f$e^a\f$.
[[nodiscard]] StencilValue log(const StencilValue& a);   ///< \f$\log a\f$.
[[nodiscard]] StencilValue sqrt(const StencilValue& a);  ///< \f$\sqrt a\f$.
[[nodiscard]] StencilValue sin(const StencilValue& a);   ///< \f$\sin a\f$.
[[nodiscard]] StencilValue cos(const StencilValue& a);   ///< \f$\cos a\f$.
[[nodiscard]] StencilValue tanh(const StencilValue& a);  ///< \f$\tanh a\f$.
[[nodiscard]] StencilValue abs(const StencilValue& a);   ///< \f$|a|\f$ (piecewise derivative).
/// @brief \f$a^p\f$ for a constant exponent.
[[nodiscard]] StencilValue pow(const StencilValue& a, Scalar p);
[[nodiscard]] StencilValue pow(const StencilValue& a, const StencilValue& b); ///< \f$a^b\f$.
[[nodiscard]] StencilValue min(const StencilValue& a, const StencilValue& b); ///< \f$\min(a, b)\f$ (piecewise derivative).
[[nodiscard]] StencilValue max(const StencilValue& a, const StencilValue& b); ///< \f$\max(a, b)\f$ (piecewise derivative).
/**
 * @brief @p a where @p condition is \f$\ge 0\f$, else @p b.
 *
 * Only the branch taken is evaluated; the derivative is the derivative of
 * that branch (the condition counts as piecewise constant), so an operator
 * whose condition depends on an input has a piecewise derivative in it.
 */
[[nodiscard]] StencilValue select(const StencilValue& condition, const StencilValue& a, const StencilValue& b);
/**
 * @brief @p a where @p condition is \f$\ge 0\f$, NaN elsewhere: the domain of definition of @p a (a positive
 *        temperature, a convex entropy).
 *
 * @p a is computed only inside the domain. This is not a branch: derivatives stay exact.
 */
[[nodiscard]] StencilValue where_defined(const StencilValue& condition, const StencilValue& a);
} // namespace stencil_math

/// @brief What a read beyond a wall gives (Stencil::read()).
enum class Beyond {
    Zero,       ///< Zero.
    NaturalData ///< The natural boundary data of the form there (zero when it carries none).
};

/**
 * @brief The statements of a StencilOperator while they are written: what
 *        its definition reads and assigns.
 *
 * Values live on the elements of the grid's DMStag. Each stratum of a
 * space is an axis mask (bit \f$a\f$ set when its cells extend along axis
 * \f$a\f$: in 2D, 0 the vertices, 1 the edges along \f$x\f$, 2 those along
 * \f$y\f$, 3 the faces); strata() lists those a space carries. An offset
 * moves by whole elements along the axes, so the element at offset
 * \f$(1, 0, 0)\f$ of an \f$x\f$-edge is the next \f$x\f$-edge along
 * \f$x\f$, and the vertex at offset \f$(0, 0, 0)\f$ of an \f$x\f$-edge is
 * its low end. Reads beyond a wall are zero, or the form's natural
 * boundary data with Beyond::NaturalData; exterior() reads its exterior
 * values; periodic axes wrap.
 *
 * The definition assigns the value of every stratum (and component) of
 * the range at each element it owns; a stratum it does not assign is zero.
 * With write_data() the result carries natural boundary data as well.
 */
class Stencil {
public:
    /// @cond INTERNAL
    Stencil(ir::NodeBuilder& b, const std::vector<std::shared_ptr<const Form>>& coefficients);
    /// @endcond
    Stencil(const Stencil&) = delete;
    Stencil& operator=(const Stencil&) = delete;

    /// @brief The grid's dimension.
    [[nodiscard]] int dimension() const;
    /// @brief The number of inputs.
    [[nodiscard]] int num_inputs() const;
    /// @brief The number of coefficients (StencilOperator::create()).
    [[nodiscard]] int num_coefficients() const noexcept { return static_cast<int>(coefficients_.size()); }
    /// @brief The strata that input @p s carries values on (axis masks), ascending.
    [[nodiscard]] std::vector<unsigned> strata(int s) const;
    /// @brief The strata of the range.
    [[nodiscard]] std::vector<unsigned> range_strata() const;
    /// @brief The strata of coefficient @p k.
    [[nodiscard]] std::vector<unsigned> coefficient_strata(int k) const;
    /// @brief The fiber components of input @p s (1 for a scalar form).
    [[nodiscard]] int components(int s) const;
    /// @brief The fiber components of the range.
    [[nodiscard]] int range_components() const;

    /**
     * @brief The value of input @p s on @p stratum at the element at
     *        @p offset from the point (component @p component); beyond a
     *        wall what @p beyond says.
     *
     * With Beyond::NaturalData the operator reads the natural boundary
     * data of the input, and its derivatives in that input carry them (the
     * transposes write the data part of the covector).
     * @throws TypeError for an input, stratum or component the input does not have.
     */
    [[nodiscard]] StencilValue read(int s, unsigned stratum, std::array<int, 3> offset = {0, 0, 0},
                                    int component = 0, Beyond beyond = Beyond::Zero);
    /// @brief The value of coefficient @p k, as read().
    [[nodiscard]] StencilValue coefficient(int k, unsigned stratum, std::array<int, 3> offset = {0, 0, 0},
                                           int component = 0, Beyond beyond = Beyond::Zero);
    /**
     * @brief The exterior value of input @p s there (Form::set_exterior_values()): meaningful beyond a wall and
     *        on the elements in a boundary plane, zero where the form has none.
     */
    [[nodiscard]] StencilValue exterior(int s, unsigned stratum, std::array<int, 3> offset = {0, 0, 0},
                                        int component = 0);
    /// @brief The exterior value of coefficient @p k there, as exterior().
    [[nodiscard]] StencilValue coefficient_exterior(int k, unsigned stratum, std::array<int, 3> offset = {0, 0, 0},
                                                    int component = 0);
    /// @brief 1 when input @p s carries exterior values, else 0 (for select(): shift it by a half).
    [[nodiscard]] StencilValue has_exterior(int s);
    /// @brief A constant.
    [[nodiscard]] StencilValue constant(Scalar c);
    /**
     * @brief The entry of @p values at the point's global element index along @p axis plus @p shift: coefficients
     *        that vary along one axis only (widths, quadrature weights, closures by distance to a wall).
     *
     * @p values has one entry per element of the axis, or, at walls, one more for the last vertex plane; every
     * rank gives all of them. Indices wrap on a periodic axis; beyond the entries the value is zero.
     * @throws TypeError for an axis the grid does not have or another number of entries.
     */
    [[nodiscard]] StencilValue table(int axis, const std::vector<Scalar>& values, int shift = 0);
    /**
     * @brief The linear combinations \f$\sum_q M_{r q} v_q\f$ of the values @p v, one for each row of @p M.
     *
     * The generated code holds the products as a loop over a table of coefficients, so a wide combination (a
     * polynomial fitted to a block of cells, quadrature) stays short to compile.
     * @throws TypeError for a row that does not have one entry per value.
     */
    [[nodiscard]] std::vector<StencilValue> combine(const std::vector<std::vector<Scalar>>& M,
                                                    const std::vector<StencilValue>& v);
    /// @brief A term of a reduction: a value at every element of a stratum.
    using Term = std::pair<unsigned, StencilValue>;
    /**
     * @brief The sum over the whole grid of the values @p terms, each at every element of its stratum: a number
     *        that the statements, and later sums, use like a constant.
     *
     * Derivatives are exact: a value that depends on an input through a sum has a dense Jacobian in it
     * (NaryOperator::has_dense_derivative()), applied matrix-free like the others.
     * @throws TypeError when no input, coefficient or range has values on a stratum of @p terms, or a term reads
     *         natural boundary data or exterior values.
     */
    [[nodiscard]] StencilValue grid_sum(const std::vector<Term>& terms);
    /// @brief The maximum, as grid_sum(). The operator has no derivative in an input that @p terms depend on.
    [[nodiscard]] StencilValue grid_max(const std::vector<Term>& terms);
    /// @brief The minimum, as grid_max().
    [[nodiscard]] StencilValue grid_min(const std::vector<Term>& terms);
    /**
     * @brief The values of the function @p f at the arguments @p args: code that the generated loops call at every
     *        point, for what statements cannot express (PointFunction).
     * @throws TypeError when @p args are not PointFunction::num_inputs() values of this Stencil.
     */
    [[nodiscard]] std::vector<StencilValue> call(const std::shared_ptr<const PointFunction>& f,
                                                 const std::vector<StencilValue>& args);

    /**
     * @brief The range's value on @p stratum (component @p component) at
     *        every element: @p value.
     * @throws TypeError for a stratum or component the range does not have,
     *         a value of another Stencil, or a second assignment of the same
     *         stratum and component.
     */
    void assign(unsigned stratum, const StencilValue& value, int component = 0);

    /**
     * @brief The natural boundary data of the result at the wall on side @p side of axis @p axis: @p value on the
     *        elements of @p stratum just beyond that wall.
     *
     * The point is the element beyond the wall, index \f$-1\f$ along @p axis on the low side and \f$N\f$ on the
     * high side, so the element next to it in the domain is at offset \f$+1\f$ (low) or \f$-1\f$ (high) along
     * @p axis, and Beyond::NaturalData reads the data of an input at offset 0. @p value is what Beyond::NaturalData
     * gives for the result there: its integral over the cell in the wall. The result carries data as soon as
     * the definition writes some; walls (and strata) it does not name get zero, and the elements beyond two walls
     * are derived from the others, as Form::set_boundary_values() does. On a periodic axis there is no wall: the
     * call does nothing.
     *
     * The derivatives carry the data: those of the result, and in their transposes the data part of the covector.
     * @throws TypeError for a range without natural boundary data (hosted on the primal complex), a stratum or
     *         component it does not have or one that does not extend along @p axis, a value of another Stencil or
     *         one that reads exterior values, or a second value for the same elements.
     */
    void write_data(int axis, Side side, unsigned stratum, const StencilValue& value, int component = 0);

    /// @cond INTERNAL
    [[nodiscard]] ir::NodeBuilder& builder() noexcept { return b_; }
    [[nodiscard]] StencilValue wrap(int ref) { return StencilValue(this, ref); }
    // Statements left unassigned are written zero.
    void finish();
    /// @endcond

private:
    void check(const StencilValue& v, const char* what) const;
    StencilValue reduce(int op, const std::vector<Term>& terms);
    int coefficient_field(int k);
    ir::NodeBuilder& b_;
    const std::vector<std::shared_ptr<const Form>>& coefficients_;
    std::vector<int> coefficient_fields_; // added on first use, -1 before
    std::vector<std::pair<unsigned, int>> assigned_;
    struct Data {
        int axis, side;
        unsigned stratum;
        int component, value;
    };
    std::vector<Data> data_;
};

/**
 * @brief An operator \f$y = G(x_0, \dots, x_{k-1})\f$ written as
 *        statements: the value of each stratum of \f$y\f$ at each element as
 *        a scalar expression of the inputs' values at nearby elements and
 *        of coefficient forms.
 *
 * The definition is a function of a Stencil that reads the inputs and
 * assigns the range, for example the 1D Laplacian of a 0-form,
 *
 * @code
 * auto L = StencilOperator::create({V0}, V0, [](Stencil& s) {
 *     s.assign(0, s.read(0, 0, {1, 0, 0}) - 2.0 * s.read(0, 0) + s.read(0, 0, {-1, 0, 0}));
 * });
 * @endcode
 *
 * The operator is a NaryOperator: it joins graphs of composed operators,
 * where it lowers to the stencil representation and fuses with the nodes
 * around it. Everything else is derived from the statements: its action
 * is a generated kernel (or the host evaluator of the representation when
 * no kernel can be built), its derivatives in each input are the
 * statement-level tangents with gather-form transposes, its second
 * derivatives are the tangents of those, and Jacobians assemble through
 * the generated assembly. Derivatives are exact, except in an input that
 * a stencil_math::select() condition, stencil_math::abs(), stencil_math::min(), stencil_math::max() or a
 * PointFunction that says it is piecewise depends on, where they are
 * the derivative of the active branch (Linearization::Piecewise); there
 * are none in an input that a Stencil::grid_max() or Stencil::grid_min()
 * over the grid depends on.
 * Linearity in each input is read off the statements.
 *
 * The definition runs once when the operator is created (to check it and
 * read its structure) and again each time a graph that holds the operator
 * is lowered; it must write the same statements every time.
 */
class StencilOperator final : public NaryOperator {
public:
    /// @brief The definition: writes the statements into a Stencil.
    using Definition = std::function<void(Stencil&)>;

    /**
     * @brief The operator from @p inputs to @p range that @p definition writes.
     * @param inputs The spaces of the inputs (forms on the mesh of @p range).
     * @param range The space of the result.
     * @param definition Writes the statements.
     * @param name Shown in errors and in explain().
     * @param coefficients Forms the statements read with Stencil::coefficient(), held by the operator
     *        (on the same mesh); their current values are read at each application.
     * @param options How its graphs evaluate (ComposedOptions::evaluation; unset: the process default):
     *        Evaluation::Compiled runs generated kernels, Evaluation::PerNode the host evaluator of
     *        the statements.
     * @throws TypeError for inputs on another mesh, or a definition that fails or assigns a stratum the
     *         range does not have.
     */
    [[nodiscard]] static std::shared_ptr<const StencilOperator>
    create(std::vector<SpacePtr> inputs, SpacePtr range, Definition definition, std::string name = "stencil",
           std::vector<std::shared_ptr<const Form>> coefficients = {}, ComposedOptions options = {});

    ~StencilOperator() override;

    [[nodiscard]] int num_inputs() const noexcept override { return static_cast<int>(inputs_.size()); }
    [[nodiscard]] const SpacePtr& input(int s) const override;
    [[nodiscard]] const SpacePtr& range() const noexcept override { return range_; }
    void apply(const std::vector<const Form*>& x, Form& y) const override;
    [[nodiscard]] bool is_linear_in(int s) const noexcept override;
    [[nodiscard]] bool is_linear() const noexcept override;
    [[nodiscard]] bool is_affine() const noexcept override;
    [[nodiscard]] bool depends_on(int s) const noexcept override;
    [[nodiscard]] bool has_exact_derivative(int s) const noexcept override;
    [[nodiscard]] bool has_piecewise_derivative(int s) const noexcept override;
    /// @brief The derivative in input @p s at @p x (following @p x), with a matrix-free transpose.
    [[nodiscard]] OpPtr derivative(int s, const std::vector<const Form*>& x) const override;
    [[nodiscard]] OpPtr piecewise_derivative(int s, const std::vector<const Form*>& x) const override;
    [[nodiscard]] bool has_approximate_derivative(int s) const noexcept override;
    /// @brief True for an input that a Stencil::grid_sum() depends on.
    [[nodiscard]] bool has_dense_derivative(int s) const noexcept override;
    /// @brief True for an input whose natural boundary data or exterior values the statements read.
    [[nodiscard]] bool reads_data(int s) const noexcept override;
    /// @brief True when the statements write natural boundary data of the result (Stencil::write_data()).
    [[nodiscard]] bool writes_data() const noexcept override { return writes_data_; }
    /// @brief True for the inputs that the data of the result depend on.
    [[nodiscard]] bool injects_data(int s) const noexcept override;
    /// @brief True: the derivatives and their transposes carry the data the statements read and write.
    [[nodiscard]] bool has_data_derivative(int s) const noexcept override;
    /// @brief True for every pair of inputs with derivatives.
    [[nodiscard]] bool has_second_derivative(int s, int t) const noexcept override;
    void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u,
                                 Form& y) const override;
    void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& w, Form& z) const override;
    [[nodiscard]] std::string name() const override { return name_; }

    /// @brief The coefficient forms.
    [[nodiscard]] const std::vector<std::shared_ptr<const Form>>& coefficients() const noexcept
    {
        return coefficients_;
    }

    /// @brief The evaluation of its graphs (Evaluation::Compiled or Evaluation::PerNode).
    [[nodiscard]] Evaluation evaluation() const noexcept;

    /// @cond INTERNAL
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    struct Graphs;
    [[nodiscard]] const Graphs& graphs() const noexcept { return *graphs_; }
    /// @endcond

private:
    StencilOperator(std::vector<SpacePtr> inputs, SpacePtr range, Definition definition, std::string name,
                    std::vector<std::shared_ptr<const Form>> coefficients);
    void analyze(ComposedOptions options);

    std::vector<SpacePtr> inputs_;
    SpacePtr range_;
    Definition definition_;
    std::string name_;
    std::vector<std::shared_ptr<const Form>> coefficients_;
    friend class StencilDerivative;
    std::vector<char> depends_, linear_, exact_, extremum_, dense_, natural_, exterior_, injects_;
    bool linear_all_ = false, affine_all_ = false, writes_data_ = false;
    std::unique_ptr<Graphs> graphs_;
};

} // namespace declib
