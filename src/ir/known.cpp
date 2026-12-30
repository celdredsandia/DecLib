#include "ir/known.hpp"

#include <algorithm>
#include <cmath>

namespace declib::ir {

Ref Known::subject(Ref c) const
{
    const Node& n = p_->node(c);
    switch (n.op) {
    case Op::Negate: return subject(n.a);
    case Op::Add:
    case Op::Subtract:
    case Op::Multiply:
        if (p_->node(n.a).op == Op::Constant) return subject(n.b);
        return p_->node(n.b).op == Op::Constant ? subject(n.a) : Ref(-1);
    case Op::Scalar:
    case Op::Table: return values_of(c).empty() ? Ref(-1) : c;
    default: return -1;
    }
}

int Known::decided(Ref c) const
{
    const Ref x = subject(c);
    if (x < 0) return -1;
    bool yes = false, no = false;
    for (const Scalar v : values_of(x)) (holds(c, x, v) ? yes : no) = true;
    return yes && no ? -1 : yes ? 1 : 0;
}

Known Known::where(Ref c, bool holding) const
{
    Known k = *this;
    const Ref x = subject(c);
    std::vector<Scalar> left;
    for (const Scalar v : values_of(x))
        if (holds(c, x, v) == holding) left.push_back(v);
    k.values_[x] = std::move(left);
    return k;
}

Known Known::where(Ref x, Scalar v) const
{
    Known k = *this;
    k.values_[x] = {v};
    return k;
}

Scalar Known::interior_value(Ref x) const
{
    const Node& n = p_->node(x);
    if (n.op != Op::Table) return 0;
    const TableAccess& a = p_->table_accesses()[static_cast<std::size_t>(n.index)];
    const Table& t = p_->tables()[static_cast<std::size_t>(a.table)];
    const auto entry = [&](int i) {
        return t.values[static_cast<std::size_t>(i) * static_cast<std::size_t>(t.width) + static_cast<std::size_t>(a.slot)];
    };
    Scalar best = 0;
    for (int i = 0, longest = 0; i < t.count;) {
        int end = i + 1;
        while (end < t.count && entry(end) == entry(i)) ++end;
        if (end - i > longest) {
            longest = end - i;
            best = entry(i);
        }
        i = end;
    }
    return best;
}

Scalar Known::value(Ref r, Ref x, Scalar v) const
{
    if (r == x) return v;
    const Node& n = p_->node(r);
    switch (n.op) {
    case Op::Negate: return -value(n.a, x, v);
    case Op::Add: return value(n.a, x, v) + value(n.b, x, v);
    case Op::Subtract: return value(n.a, x, v) - value(n.b, x, v);
    case Op::Multiply: return value(n.a, x, v) * value(n.b, x, v);
    default: return n.value;
    }
}

const std::vector<Scalar>& Known::values_of(Ref x) const
{
    if (const auto it = values_.find(x); it != values_.end()) return it->second;
    std::vector<Scalar>& found = values_[x];
    const Node& n = p_->node(x);
    if (n.op == Op::Scalar) {
        for (const auto& [s, f] : p_->exterior_flags())
            if (s == n.index) found = {0, 1};
        return found;
    }
    constexpr std::size_t most = 32;
    const TableAccess& a = p_->table_accesses()[static_cast<std::size_t>(n.index)];
    const Table& t = p_->tables()[static_cast<std::size_t>(a.table)];
    for (int i = 0; i < t.count; ++i) {
        const Scalar v = t.values[static_cast<std::size_t>(i) * static_cast<std::size_t>(t.width) +
                                  static_cast<std::size_t>(a.slot)];
        const bool whole = std::abs(v) <= Real(1 << 20) && Scalar(std::floor(PetscRealPart(v))) == v;
        if (std::find(found.begin(), found.end(), v) == found.end()) found.push_back(v);
        if (!whole || found.size() > most) {
            found.clear();
            return found;
        }
    }
    return found;
}

namespace {

// Calls visit(r) for the expressions that `roots` compute, from the roots on, without the branches known not to be
// taken, until it returns false.
void walk(const Program& p, const std::vector<Ref>& roots, const Known* known, const std::function<bool(Ref)>& visit)
{
    RefSet seen;
    std::vector<Ref> next;
    const auto add = [&](Ref r) {
        while (r >= 0 && known && p.node(r).op == Op::Select) {
            const int d = known->decided(p.node(r).index);
            if (d < 0) break;
            r = d ? p.node(r).a : p.node(r).b;
        }
        if (r >= 0 && seen.insert(r)) next.push_back(r);
    };
    for (Ref r : roots) add(r);
    for (std::size_t k = 0; k < next.size(); ++k) {
        if (!visit(next[k])) return;
        for (Ref c : operands(p.node(next[k]))) add(c);
    }
}

} // namespace

Ref find_condition(const Program& p, const std::vector<Ref>& roots, const std::function<bool(Ref)>& which,
                   const Known* known)
{
    Ref found = -1;
    walk(p, roots, known, [&](Ref r) {
        const Node& n = p.node(r);
        if (n.op == Op::Select && which(n.index)) found = n.index;
        return found < 0;
    });
    return found;
}

bool vanishes(const Program& p, Ref r, const Known& known, const std::function<bool(const Access&)>& zero)
{
    RefMemo memo; // 1: zero, 0: maybe not
    const std::function<bool(Ref)> walk = [&](Ref x) -> bool {
        if (const Ref v = memo.find(x); v >= 0) return v == 1;
        const Node& n = p.node(x);
        bool is = false;
        switch (n.op) {
        case Op::Constant: is = n.value == Scalar(0); break;
        case Op::Read: is = zero(p.accesses()[static_cast<std::size_t>(n.index)]); break;
        case Op::Scalar: {
            const auto& v = known.values_of(x);
            is = v.size() == 1 && v.front() == Scalar(0);
            break;
        }
        case Op::Negate:
        case Op::Guard:
        case Op::StopGradient:
        case Op::Dot:
        case Op::Divide: is = walk(n.a); break;
        case Op::Add:
        case Op::Subtract: is = walk(n.a) && walk(n.b); break;
        case Op::Multiply: is = walk(n.a) || walk(n.b); break;
        case Op::Power: is = PetscRealPart(n.value) > 0 && walk(n.a); break;
        case Op::Select:
            if (const int d = known.decided(n.index); d >= 0) is = walk(d ? n.a : n.b);
            else is = walk(n.a) && walk(n.b);
            break;
        case Op::Pack: is = std::all_of(n.list, n.list + n.count, walk); break;
        default: break;
        }
        memo.set(x, is ? 1 : 0);
        return is;
    };
    return walk(r);
}

ClassTree classes_of(const Program& p, const std::vector<Ref>& roots)
{
    constexpr std::size_t shortest = 200, longest = 400000; // operations: too few to matter, too many to try
    constexpr std::size_t most = 16;                        // values of an entry
    const auto size = [&](const Known& k) {
        std::size_t n = 0;
        walk(p, roots, &k, [&](Ref) { return ++n <= longest; });
        return n;
    };
    ClassTree tree;
    // The node of what is known in k, where the roots have n operations.
    const std::function<int(const Known&, std::size_t, bool)> split = [&](const Known& k, std::size_t n, bool further) {
        const int at = static_cast<int>(tree.nodes.size());
        tree.nodes.emplace_back();
        std::vector<Ref> subjects;
        if (further && n >= shortest)
            find_condition(p, roots, [&](Ref c) {
                const Ref x = k.subject(c);
                if (x >= 0 && k.decided(c) < 0 && std::find(subjects.begin(), subjects.end(), x) == subjects.end())
                    subjects.push_back(x);
                return false;
            }, &k);
        Ref best = -1;
        std::vector<std::size_t> sizes; // by value of the best
        std::size_t of_best = 0;
        // (A flag first: it is the same on the whole grid.)
        std::stable_partition(subjects.begin(), subjects.end(), [&](Ref x) { return k.is_flag(x); });
        for (Ref x : subjects) {
            if (best >= 0 && k.is_flag(best) && 4 * of_best <= 3 * n) break;
            const std::vector<Scalar> values = k.values_of(x);
            if (values.size() > most) continue;
            std::vector<std::size_t> left;
            std::size_t sum = 0;
            for (const Scalar v : values) sum += left.emplace_back(size(k.where(x, v)));
            sum /= values.size();
            if (best >= 0 && sum >= of_best) continue;
            best = x;
            of_best = sum;
            sizes = left;
        }
        if (best < 0 || 4 * of_best > 3 * n) {
            tree.nodes[static_cast<std::size_t>(at)].which = static_cast<int>(tree.cases.size());
            tree.cases.push_back(k);
            return at;
        }
        const std::vector<Scalar> values = k.values_of(best);
        const Scalar interior = k.interior_value(best);
        std::vector<std::pair<Scalar, int>> next;
        for (std::size_t q = 0; q < values.size(); ++q)
            next.emplace_back(values[q], split(k.where(best, values[q]), sizes[q], k.is_flag(best) || values[q] == interior));
        tree.nodes[static_cast<std::size_t>(at)].subject = best;
        tree.nodes[static_cast<std::size_t>(at)].next = std::move(next);
        return at;
    };
    const Known nothing(p);
    const std::size_t n = size(nothing);
    if (n > longest) return {};
    split(nothing, n, true);
    if (tree.cases.size() < 2) return {};
    return tree;
}

} // namespace declib::ir
