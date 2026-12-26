#include "operators/extrusion_statements.hpp"

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "ir/lower.hpp"
#include "operators/composed_impl.hpp"

namespace declib::detail {

namespace {

// The statements of E(s, omega, w, beta[, rho]), nothing else: its
// derivatives come from them.
class ExtrusionValue final : public NaryOperator {
public:
    ExtrusionValue(const InteriorProduct& ip, std::shared_ptr<const InteriorKernel> kernel, bool carrier,
                   IxLowerFaces faces, bool affine)
        : in_{ip.left(), ip.right(), ip.left(), ip.right()}, range_(ip.range()), kernel_(std::move(kernel)),
          faces_(faces), carrier_(carrier), affine_(affine)
    {
        if (carrier_) in_.push_back(ip.right());
    }
    int num_inputs() const noexcept override { return static_cast<int>(in_.size()); }
    const SpacePtr& input(int s) const override { return in_.at(static_cast<std::size_t>(s)); }
    const SpacePtr& range() const noexcept override { return range_; }
    void apply(const std::vector<const Form*>&, Form&) const override
    {
        throw Error(name() + ": evaluated by its statements only");
    }
    OpPtr derivative(int, const std::vector<const Form*>&) const override
    {
        throw Error(name() + ": differentiated by its statements only");
    }
    bool is_linear_in(int s) const noexcept override { return s == 2 || (s == 3 && !affine_); }
    bool has_exact_derivative(int s) const noexcept override { return is_linear_in(s); }
    bool has_piecewise_derivative(int) const noexcept override { return true; }
    // The exterior values of every input, at walls.
    bool reads_data(int) const noexcept override { return !kernel_->periodic(); }
    bool has_data_derivative(int) const noexcept override { return true; }
    // As InteriorProduct::stores_adjoint_partials().
    bool stores_adjoint_partials(int) const override { return kernel_->weighted_blocks(); }
    std::string name() const override { return "frozen extrusion"; }
    bool lower(ir::NodeBuilder& b) const override
    {
        if (b.inputs() != num_inputs()) return false;
        IxLowering L;
        L.passes.push_back(IxLowerPass{kernel_.get(), {}, false});
        L.faces = faces_;
        L.inputs = IxLowerInputs{0, 2, 1, 3, carrier_ ? 4 : -1};
        std::string why;
        return InteriorKernel::lower_passes(b, L, why) || b.refuse(why);
    }

private:
    std::vector<SpacePtr> in_;
    SpacePtr range_;
    std::shared_ptr<const InteriorKernel> kernel_;
    IxLowerFaces faces_;
    bool carrier_, affine_;
};

// The inputs of ExtrusionValue by slot (Y: none).
int input_of(int slot)
{
    static constexpr int at[] = {-1, 2, 3, 0, 1, 4};
    return at[slot];
}

} // namespace

ExtrusionStatements::ExtrusionStatements(const InteriorProduct& ip, std::shared_ptr<const InteriorKernel> kernel,
                                         bool carrier, IxLowerFaces faces)
    : carrier_(carrier), affine_(kernel->reads_reference())
{
    value_ = std::make_shared<const ExtrusionValue>(ip, std::move(kernel), carrier, faces, affine_);
}

bool ExtrusionStatements::lowers(std::string& why) const
{
    const NaryOperator& E = *value_;
    ir::Program p(E.name(), E.range()->manifold().dimension());
    std::vector<int> in;
    for (int s = 0; s < E.num_inputs(); ++s) in.push_back(p.add_form_field(ir::Role::Argument, E.input(s), s, s, ""));
    ir::NodeBuilder b(p, in, p.add_form_field(ir::Role::Value, E.range(), -1, E.num_inputs(), ""));
    if (E.lower(b)) return true;
    why = b.why();
    return false;
}

ExtrusionStatements::Map& ExtrusionStatements::map(int out, const std::vector<int>& slots) const
{
    auto& m = maps_[{out, slots}];
    if (!m) {
        m = std::make_unique<Map>();
        m->node = [this, out, slots] {
            auto n = own_node(*value_);
            for (int s : slots) n = derivative_node(n, input_of(s), Linearization::Piecewise, false);
            if (out != Y) n = derivative_node(n, input_of(out), Linearization::Piecewise, true, true);
            return n;
        };
    }
    return *m;
}

std::vector<const Form*> ExtrusionStatements::inputs(int out, const Point& x, const std::vector<Direction>& along) const
{
    std::vector<const Form*> in = {x[Side], x[Weights], x[W], x[Beta]};
    if (carrier_) in.push_back(x[Carrier]);
    for (const auto& [slot, form] : along) in.push_back(form);
    if (out != Y) in.push_back(x[Y]);
    return in;
}

std::vector<int> ExtrusionStatements::place(Point& x, std::vector<Direction>& along) const
{
    std::vector<Direction> rest;
    std::vector<int> slots;
    for (const auto& [slot, form] : along) {
        if (slot < Beta || (slot == Beta && !affine_)) {
            x[static_cast<std::size_t>(slot)] = form;
            continue;
        }
        rest.emplace_back(slot, form);
        slots.push_back(slot);
    }
    along = std::move(rest);
    return slots;
}

void ExtrusionStatements::run(int out, Point x, const std::vector<Direction>& along, Form& z) const
{
    std::vector<Direction> dirs = along;
    Map& m = map(out, place(x, dirs));
    m.own.run(m.node, OwnStatements::Part::Value, 0, Linearization::Exact, inputs(out, x, dirs), z);
}

Mat ExtrusionStatements::assemble(int out, int in, const Point& x, const std::vector<Direction>& along,
                                  MatType type) const
{
    return matrix(out, in, x, along, type, false);
}

std::shared_ptr<_p_Mat> ExtrusionStatements::pattern(int out, int in, const Point& x) const
{
    if (out == Y || in == Y) return nullptr;
    const auto [it, fresh] = patterns_.try_emplace({out, in});
    if (!fresh) return it->second;
    const auto of = [&](int slot) {
        return std::shared_ptr<_p_Mat>(assemble(Y, slot, x, {}, MATAIJ), [](Mat m) { MatDestroy(&m); });
    };
    const auto a = of(out), b = in == out ? a : of(in);
    if (!a || !b) return nullptr;
    Mat P = nullptr;
    DECLIB_PETSC(MatTransposeMatMult(a.get(), b.get(), MAT_INITIAL_MATRIX, PETSC_DEFAULT, &P));
    it->second.reset(P, [](Mat m) { MatDestroy(&m); });
    return it->second;
}

Mat ExtrusionStatements::matrix(int out, int in, Point x, const std::vector<Direction>& along, MatType type,
                                bool reversed) const
{
    std::vector<Direction> dirs = along;
    Map& m = map(out, place(x, dirs));
    const int s = in == Y ? value_->num_inputs() + static_cast<int>(dirs.size()) : input_of(in);
    std::string why;
    if (!m.own.has_matrix(m.node, s, Linearization::Piecewise, why)) {
        // The same entries, by the gradient in slot `in` differentiated in slot `out`.
        if (reversed || in > Beta) return nullptr;
        Mat t = matrix(in, out, x, along, type, true), A = nullptr;
        if (!t) return nullptr;
        DECLIB_PETSC(MatTranspose(t, MAT_INITIAL_MATRIX, &A));
        MatDestroy(&t);
        return A;
    }
    return m.own.assemble(m.node, s, Linearization::Piecewise, inputs(out, x, dirs), type);
}

Mat ExtrusionStatements::exterior_matrix(const Point& x, const StencilOp& S, const FormSpace& from,
                                         MatType type) const
{
    // Along a direction in beta, in which E is affine.
    const int beta = input_of(Beta);
    if (!exterior_)
        exterior_ = std::make_shared<const ExteriorMatrix>(
            *derivative_node(own_node(*value_), beta, Linearization::Piecewise, false), value_->num_inputs(), S, from);
    std::vector<const Form*> in = inputs(Y, x, {});
    in.push_back(nullptr);
    return exterior_->assemble(in, type);
}

bool ExtrusionStatements::lower(int out, ir::NodeBuilder& b) const
{
    if (b.inputs() != value_->num_inputs()) return false;
    if (out == Y) return value_->lower(b);
    ir::Program& p = b.program();
    // The slot of the output is read by nothing: a stand-in, with exterior values as a form may have them.
    const int t = p.add_temporary(value_->input(input_of(out)), "the linear input that the output takes the place of");
    if (value_->reads_data(0)) p.set_exterior(t, ir::Exterior::Data);
    std::vector<int> in = {b.input(0), b.input(1), out == W ? t : b.input(2), out == W ? b.input(2) : t};
    if (carrier_) in.push_back(b.input(4));
    in.push_back(b.input(3));
    ir::NodeBuilder d(p, std::move(in), b.output());
    const auto n = derivative_node(own_node(*value_), input_of(out), Linearization::Piecewise, true, true);
    if (!ir::lower_node(d, *n)) return b.refuse(d.why());
    // The partials of a linear statement do not depend on its input: a read of the stand-in that is left in them is
    // part of a term without effect (the product rule's, times zero), and no form stands behind it.
    b.take(d, [&](ir::Ref r) {
        return ir::substituted(p, r, [&](const ir::Access& a) { return a.field == t ? p.constant(0) : ir::Ref(-1); });
    });
    return true;
}

} // namespace declib::detail
