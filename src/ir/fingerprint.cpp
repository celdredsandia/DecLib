#include "ir/fingerprint.hpp"

#include <bit>
#include <type_traits>

#include "declib/stag/detail/layout.hpp"
#include "ir/emitter_digest.hpp"
#include "ir/kernel_target.hpp"

namespace declib::ir {

namespace {

// Two 64-bit words, mixed as MurmurHash3 (x64, 128 bits) does.
class Hash {
public:
    void word(std::uint64_t w)
    {
        constexpr std::uint64_t c1 = 0x87c37b91114253d5ull, c2 = 0x4cf5ad432745937full;
        std::uint64_t& h = half_ ? b_ : a_;
        const std::uint64_t other = half_ ? a_ : b_;
        h ^= std::rotl(w * (half_ ? c2 : c1), half_ ? 33 : 31) * (half_ ? c1 : c2);
        h = (std::rotl(h, half_ ? 31 : 27) + other) * 5 + (half_ ? 0x38495ab5u : 0x52dce729u);
        half_ = !half_;
        ++count_;
    }
    template <class T>
        requires(std::is_integral_v<T> || std::is_enum_v<T>)
    void add(T x)
    {
        word(static_cast<std::uint64_t>(x));
    }
    void add(double x) { word(std::bit_cast<std::uint64_t>(x)); }
    void add(float x) { add(static_cast<double>(x)); }
    void add(const std::string& s)
    {
        add(s.size());
        std::uint64_t w = 0;
        int n = 0;
        for (unsigned char c : s) {
            w = w << 8 | c;
            if (++n == 8) {
                word(w);
                w = 0;
                n = 0;
            }
        }
        if (n) word(w);
    }
    template <class T>
    void add(const std::vector<T>& v)
    {
        add(v.size());
        for (const auto& x : v) add(x);
    }
    void add(const Offset& o)
    {
        for (int x : o) add(x);
    }
    void add(const Statement& s)
    {
        add(s.field);
        add(s.stratum);
        add(s.component);
        add(s.region.kind);
        add(s.value);
    }
    void add(const Access& a)
    {
        add(a.field);
        add(a.stratum);
        add(a.component);
        add(a.offset);
        add(a.exterior);
    }
    template <class... T>
    void all(const T&... x)
    {
        (add(x), ...);
    }
    [[nodiscard]] Fingerprint value()
    {
        const auto last = [](std::uint64_t k) {
            k = (k ^ k >> 33) * 0xff51afd7ed558ccdull;
            k = (k ^ k >> 33) * 0xc4ceb9fe1a85ec53ull;
            return k ^ k >> 33;
        };
        std::uint64_t a = a_ ^ count_, b = b_ ^ count_;
        a += b;
        b += a;
        a = last(a);
        b = last(b);
        a += b;
        return {a, a + b};
    }

private:
    std::uint64_t a_ = 0x9368e53c2f6af274ull, b_ = 0x586dcd208f7cd3fdull, count_ = 0;
    bool half_ = false;
};

// What the emitter reads of the grid of a field: the same on every rank and at every resolution.
void add_layout(Hash& h, const Field& f, int dim)
{
    h.add(is_stag(f.dm));
    if (!is_stag(f.dm)) return;
    h.add(stag::detail::local_layout(f.dm).epe);
    const auto slots = stag::detail::slots_of(f.dm, dim);
    for (const auto& s : slots.s)
        for (int x : s) h.add(x);
    for (unsigned axes = 0; axes < 8; ++axes) {
        if ((f.strata >> axes & 1u) == 0) continue;
        const auto owned = stag::detail::owned_slots(f.dm, dim, stag::detail::stratum_index(axes, dim));
        for (const auto& s : owned.s)
            for (int x : s) h.add(x);
    }
    for (int x : stag::detail::owned_layout(f.dm).dofs) h.add(x);
    for (bool x : periodic_axes(f.dm)) h.add(x);
    h.add(stencil_width(f));
}

} // namespace

Fingerprint fingerprint(const Program& p, EmitPart part, std::size_t most, const std::string& build)
{
    Hash h;
    h.all(std::string(DECLIB_EMITTER_DIGEST), build, part, most, sizeof(Scalar),
          host_kernels, p.dimension());
    h.add(p.fields().size());
    for (const Field& f : p.fields()) {
        h.all(f.name, f.role, f.exterior, f.what, f.ncomp, f.strata, f.argument, f.node, f.fixed, f.local,
              f.written_outside, f.outside_faces, f.outside_fold, f.outside_owned, f.outside_layers, f.outside_always,
              f.outside_triggers, f.written_exterior, f.exterior_beside, f.local_group, f.exterior_always,
              f.exterior_triggers, may_have_exterior_values(f));
        add_layout(h, f, p.dimension());
    }
    h.add(p.nodes().size());
    for (const Node& n : p.nodes()) {
        h.word(static_cast<std::uint64_t>(n.op) << 32 | static_cast<std::uint32_t>(n.index));
        h.word(static_cast<std::uint64_t>(static_cast<std::uint32_t>(n.a)) << 32 | static_cast<std::uint32_t>(n.b));
        h.add(n.value);
        h.add(n.count);
        for (int q = 0; q < n.count; ++q) h.add(n.list[q]);
    }
    h.add(p.accesses());
    h.add(p.guards().size());
    for (const GuardSpec& g : p.guards()) h.all(g.field, g.stratum, g.offset, g.axes);
    h.add(p.scalars().size());
    h.add(p.exterior_flags().size());
    for (const auto& [s, f] : p.exterior_flags()) h.all(s, f);
    h.add(p.uniforms().size());
    for (const auto& [k, s] : p.uniforms()) h.all(std::get<0>(k), std::get<1>(k), std::get<2>(k), s);
    h.add(p.tables().size());
    for (const Table& t : p.tables()) h.all(t.name, t.what, t.axis, t.width, t.count, t.periodic, t.matrix, t.values);
    h.add(p.table_accesses().size());
    for (const TableAccess& t : p.table_accesses()) h.all(t.table, t.slot, t.shift);
    h.add(p.dots().size());
    for (const DotRow& d : p.dots()) h.all(d.table, d.row);
    h.add(p.functions().size());
    for (const auto& f : p.functions()) {
        h.all(f->name(), f->num_inputs(), f->num_outputs(), f->code() != nullptr);
        if (const PointCode* c = f->code()) {
            h.all(c->type, c->object.size(), c->iterates, c->headers.size());
            for (const KernelHeader& x : c->headers) h.all(x.name, x.text);
        }
    }
    h.add(p.calls().size());
    for (const CallSpec& c : p.calls()) h.all(c.function, c.mode);
    h.add(p.steps().size());
    for (const Step& s : p.steps()) {
        h.all(s.node, s.name, s.lowered, s.output, s.inputs, s.statements, s.locals, s.local_values, s.stored,
              s.direction, s.reductions.size());
        for (const Reduction& r : s.reductions) h.all(r.op, r.scalar, r.terms, r.field, r.index, r.stored_terms);
    }
    h.add(p.outputs());
    h.all(p.fill_field(), p.fill().size());
    for (const FillRow& r : p.fill()) {
        h.all(r.stratum, r.component, r.terms.size());
        for (const FillTerm& t : r.terms) h.all(t.column, t.coef);
    }
    h.add(p.schedules().size());
    for (const auto& [n, s] : p.schedules()) h.all(n, s);
    return h.value();
}

} // namespace declib::ir
