#include "ir/formulas.hpp"

#include <algorithm>
#include <array>
#include <unordered_map>

namespace declib::ir {

namespace {

using Hash = std::uint64_t;

Hash mix(Hash a, Hash b)
{
    a ^= b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2);
    a *= 0xff51afd7ed558ccdull;
    return a ^ (a >> 33);
}

constexpr int most_inputs = 48;   // arguments of a formula
constexpr int most_lines = 800;   // lines of a formula
constexpr int fewest_lines = 8;   // a shorter formula is not worth a call

// The length of the code of n copies of a group of s lines, each copy written out or a call: what the search makes
// small (the arguments of the calls count only when it is done, or no pair of single values would ever merge).
long cost(long s, long n) { return n <= 0 ? 0 : std::min(n * s, s + n); }

using Kind = FormulaGraph::Kind;

class Search {
public:
    explicit Search(const std::vector<FormulaGraph>& graphs) : graphs_(graphs)
    {
        // One graph of all.
        int n = 0;
        for (const auto& g : graphs) {
            base_.push_back(n);
            path_base_.push_back(static_cast<int>(around_.size()));
            for (int b : g.around) around_.push_back(b < 0 ? b : b + path_base_.back());
            n += g.size();
        }
        base_.push_back(n);
        const auto un = static_cast<std::size_t>(n);
        kind_.reserve(un);
        op_.reserve(un);
        first_.reserve(un + 1);
        first_.push_back(0);
        for (std::size_t g = 0; g < graphs.size(); ++g) {
            const FormulaGraph& G = graphs[g];
            for (int v = 0; v < G.size(); ++v) {
                const auto uv = static_cast<std::size_t>(v);
                kind_.push_back(G.kind[uv]);
                op_.push_back(G.op[uv]);
                path_.push_back(G.path[uv] + path_base_[g]);
                used_.push_back(G.used[uv]);
                for (int q = G.first[uv]; q < G.first[uv + 1]; ++q) from_.push_back(G.from[static_cast<std::size_t>(q)] + base_[g]);
                first_.push_back(static_cast<int>(from_.size()));
            }
        }
        // The users of each value, each once.
        std::vector<int> count(un + 1, 0);
        const auto each_use = [&](const auto& f) {
            for (int v = 0; v < n; ++v)
                for (int q = begin(v); q < end(v); ++q) {
                    const int c = from_[static_cast<std::size_t>(q)];
                    if (std::find(from_.begin() + begin(v), from_.begin() + q, c) == from_.begin() + q) f(c, v);
                }
        };
        each_use([&](int c, int) { ++count[static_cast<std::size_t>(c) + 1]; });
        for (std::size_t v = 0; v < un; ++v) count[v + 1] += count[v];
        user_first_ = count;
        users_.resize(static_cast<std::size_t>(count[un]));
        each_use([&](int c, int v) { users_[static_cast<std::size_t>(count[static_cast<std::size_t>(c)]++)] = v; });
        down_.assign(un, 0);
        shape_.assign(un, 0);
        whole_.assign(un, 0);
        group_of_.assign(un, -1);
        for (int v = 0; v < n; ++v) {
            const Kind k = kind_[static_cast<std::size_t>(v)];
            if (k == Kind::Literal || k == Kind::Input) continue;
            Group G;
            G.values = {v};
            G.path = path_[static_cast<std::size_t>(v)];
            G.fixed = k == Kind::Other;
            group_of_[static_cast<std::size_t>(v)] = static_cast<int>(groups_.size());
            rank_.push_back(static_cast<long>(groups_.size()));
            groups_.push_back(std::move(G));
        }
        group_count_ = std::max<std::size_t>(groups_.size(), 1);
        visited_.assign(groups_.size(), 0);
        for (int g = 0; g < static_cast<int>(groups_.size()); ++g) {
            // A select whose branches compute something is not merged before it can take in all of them.
            const int v = groups_[static_cast<std::size_t>(g)].values.front();
            for (int q = begin(v); q < end(v); ++q)
                if (deeper(from_[static_cast<std::size_t>(q)], v)) {
                    groups_[static_cast<std::size_t>(g)].open = true;
                    groups_[static_cast<std::size_t>(g)].lines = 6; // with the braces
                }
            classify(g);
        }
    }

    void run()
    {
        while (round()) {
        }
    }

    std::vector<Formula> formulas(std::vector<std::vector<FormulaCall>>& calls)
    {
        // The groups by what they compute, written out in an order that does not depend on where they stand.
        std::map<std::vector<int>, std::vector<int>> same;
        std::vector<std::vector<int>> order(groups_.size()), inputs(groups_.size());
        std::vector<int> number_of(kind_.size(), -1);
        std::unordered_map<Hash, int> many;
        for (const Group& G : groups_)
            if (usable(G)) ++many[G.shape];
        for (std::size_t g = 0; g < groups_.size(); ++g) {
            const Group& G = groups_[g];
            if (!usable(G) || many.at(G.shape) < 2) continue;
            hash(static_cast<int>(g));
            std::vector<int>& o = order[g];
            o = G.values;
            std::sort(o.begin(), o.end(), [&](int a, int b) {
                const Hash x = whole_[static_cast<std::size_t>(a)], y = whole_[static_cast<std::size_t>(b)];
                return x != y ? x < y : a < b;
            });
            for (std::size_t q = 0; q < o.size(); ++q) number_of[static_cast<std::size_t>(o[q])] = static_cast<int>(q);
            std::vector<int> text;
            std::vector<int>& in = inputs[g];
            for (int v : o) {
                text.push_back(op_[static_cast<std::size_t>(v)]);
                for (int q = begin(v); q < end(v); ++q) {
                    const int c = from_[static_cast<std::size_t>(q)];
                    if (inside(c, static_cast<int>(g))) {
                        text.push_back(number_of[static_cast<std::size_t>(c)]);
                    } else if (kind_[static_cast<std::size_t>(c)] == Kind::Literal) {
                        text.push_back(-1);
                        text.push_back(op_[static_cast<std::size_t>(c)]);
                    } else {
                        const auto at = std::find(in.begin(), in.end(), c);
                        text.push_back(-2 - static_cast<int>(at - in.begin()));
                        if (at == in.end()) in.push_back(c);
                    }
                }
            }
            same[std::move(text)].push_back(static_cast<int>(g));
        }
        std::vector<Formula> out;
        calls.assign(graphs_.size(), {});
        for (const auto& [text, copies] : same) {
            const auto s = groups_[static_cast<std::size_t>(copies.front())].values.size();
            const auto lines = static_cast<double>(groups_[static_cast<std::size_t>(copies.front())].lines);
            // The values that some copy hands to the rest of its body.
            std::vector<char> result(s, 0);
            for (int g : copies)
                for (std::size_t q = 0; q < s; ++q)
                    if (seen_outside(order[static_cast<std::size_t>(g)][q], g)) result[q] = 1;
            const auto results = static_cast<std::size_t>(std::count(result.begin(), result.end(), 1));
            const auto n = copies.size();
            const double call = 1 + argument() * static_cast<double>(inputs[static_cast<std::size_t>(copies.front())].size() + results);
            if (n < 2 || lines < 32 * argument() || lines + call * static_cast<double>(n) >= lines * static_cast<double>(n)) continue;
            // The formula, from the first copy: its values in the order of the body.
            const int g0 = copies.front();
            const auto& o0 = order[static_cast<std::size_t>(g0)];
            const auto& in0 = inputs[static_cast<std::size_t>(g0)];
            std::vector<int> position(s);
            for (std::size_t q = 0; q < s; ++q) position[q] = static_cast<int>(q);
            std::sort(position.begin(), position.end(), [&](int a, int b) { return o0[static_cast<std::size_t>(a)] < o0[static_cast<std::size_t>(b)]; });
            for (std::size_t q = 0; q < s; ++q) number_of[static_cast<std::size_t>(o0[static_cast<std::size_t>(position[q])])] = static_cast<int>(q);
            Formula F;
            F.inputs = static_cast<int>(in0.size());
            for (int at : position) {
                const int v = o0[static_cast<std::size_t>(at)];
                Formula::Value V;
                V.op = op_[static_cast<std::size_t>(v)];
                for (int q = begin(v); q < end(v); ++q) {
                    const int c = from_[static_cast<std::size_t>(q)];
                    if (inside(c, g0)) {
                        V.from.push_back(number_of[static_cast<std::size_t>(c)]);
                    } else if (kind_[static_cast<std::size_t>(c)] == Kind::Literal) {
                        const int what = op_[static_cast<std::size_t>(c)];
                        const auto l = std::find(F.literals.begin(), F.literals.end(), what);
                        V.from.push_back(-1 - F.inputs - static_cast<int>(l - F.literals.begin()));
                        if (l == F.literals.end()) F.literals.push_back(what);
                    } else {
                        V.from.push_back(-1 - static_cast<int>(std::find(in0.begin(), in0.end(), c) - in0.begin()));
                    }
                }
                if (result[static_cast<std::size_t>(at)]) F.results.push_back(static_cast<int>(F.values.size()));
                F.values.push_back(std::move(V));
            }
            for (int g : copies) {
                const Group& G = groups_[static_cast<std::size_t>(g)];
                const auto body = static_cast<std::size_t>(std::upper_bound(base_.begin(), base_.end(), G.values.front()) - base_.begin()) - 1;
                const auto local = [&](int v) { return v - base_[body]; };
                FormulaCall C;
                C.formula = static_cast<int>(out.size());
                C.path = G.path - path_base_[body];
                for (int c : inputs[static_cast<std::size_t>(g)]) C.inputs.push_back(local(c));
                for (int at : position) {
                    const int v = order[static_cast<std::size_t>(g)][static_cast<std::size_t>(at)];
                    C.values.push_back(local(v));
                    if (result[static_cast<std::size_t>(at)]) C.results.push_back(seen_outside(v, g) ? local(v) : -1);
                }
                calls[body].push_back(std::move(C));
            }
            out.push_back(std::move(F));
        }
        return out;
    }

private:
    struct Group {
        std::vector<int> values; // ascending
        int lines = 1;           // of code
        int path = 0;            // the block that computes it
        int kind = -1;           // which groups are the same (classes_)
        Hash shape = 0;
        bool alive = true;
        bool fixed = false;      // never merged
        bool open = false;       // a select whose branches are not part of the group yet
    };
    struct Class {
        int lines = 0;
        int inputs = 0;
        int count = 0;
    };

    // What an argument or a result of a call has to save, in lines of code. A call costs time where it runs, and what
    // the time to compile gains by it depends on how much there is: from 1/4 (its share of a line) in large sources,
    // whose size counts, to 6 times that in short ones, which keep only the calls of long formulas.
    [[nodiscard]] double argument() const { return std::clamp(30000. / static_cast<double>(group_count_), 0.25, 1.5); }

    [[nodiscard]] int begin(int v) const { return first_[static_cast<std::size_t>(v)]; }
    [[nodiscard]] int end(int v) const { return first_[static_cast<std::size_t>(v) + 1]; }
    [[nodiscard]] bool inside(int v, int g) const { return group_of_[static_cast<std::size_t>(v)] == g; }
    template <class F>
    void each_user(int v, const F& f) const
    {
        for (int q = user_first_[static_cast<std::size_t>(v)]; q < user_first_[static_cast<std::size_t>(v) + 1]; ++q)
            f(users_[static_cast<std::size_t>(q)]);
    }
    static bool usable(const Group& G)
    {
        return G.alive && !G.fixed && !G.open && G.lines >= fewest_lines;
    }
    bool seen_outside(int v, int g) const
    {
        if (used_[static_cast<std::size_t>(v)]) return true;
        bool r = false;
        each_user(v, [&](int u) { r = r || !inside(u, g); });
        return r;
    }
    // Whether c is computed in a branch below the block of v (what is only read may be read there).
    [[nodiscard]] bool deeper(int c, int v) const
    {
        const Kind k = kind_[static_cast<std::size_t>(c)];
        if (k == Kind::Literal || k == Kind::Input) return false;
        return !above(path_[static_cast<std::size_t>(c)], path_[static_cast<std::size_t>(v)]);
    }
    // Whether block a is block b or one around it.
    [[nodiscard]] bool above(int a, int b) const
    {
        while (b > a) b = around_[static_cast<std::size_t>(b)]; // (a block has a larger number than those around it)
        return a == b;
    }

    // Hashes of the values of group g that do not depend on where the group stands: whole_, of all that the value is
    // made from and all that is made from it, within the group. Returns that of the group, with its number of inputs.
    Hash hash(int g, int* n_inputs = nullptr)
    {
        const std::vector<int>& m = groups_[static_cast<std::size_t>(g)].values;
        for (int v : m) {
            Hash h = mix(17, static_cast<Hash>(op_[static_cast<std::size_t>(v)]));
            for (int q = begin(v); q < end(v); ++q) h = mix(h, piece(from_[static_cast<std::size_t>(q)], g, down_, 3));
            down_[static_cast<std::size_t>(v)] = h;
        }
        // What an input is: where the group uses it.
        inputs_.clear();
        for (int v : m)
            for (int q = begin(v); q < end(v); ++q) {
                const int c = from_[static_cast<std::size_t>(q)];
                if (!inside(c, g) && kind_[static_cast<std::size_t>(c)] != Kind::Literal)
                    inputs_[c] += mix(mix(down_[static_cast<std::size_t>(v)], static_cast<Hash>(q - begin(v))), 99);
            }
        if (n_inputs) *n_inputs = static_cast<int>(inputs_.size());
        for (int v : m) {
            Hash h = mix(19, static_cast<Hash>(op_[static_cast<std::size_t>(v)]));
            for (int q = begin(v); q < end(v); ++q) {
                const int c = from_[static_cast<std::size_t>(q)];
                const auto in = inputs_.find(c);
                h = mix(h, piece(c, g, shape_, in == inputs_.end() ? 0 : in->second));
            }
            shape_[static_cast<std::size_t>(v)] = h;
            whole_[static_cast<std::size_t>(v)] = 0;
        }
        Hash all = 0;
        for (std::size_t i = m.size(); i-- > 0;) {
            const int v = m[i];
            Hash& w = whole_[static_cast<std::size_t>(v)];
            w = mix(shape_[static_cast<std::size_t>(v)], w);
            all += mix(w, 7);
            for (int q = begin(v); q < end(v); ++q)
                if (const int c = from_[static_cast<std::size_t>(q)]; inside(c, g))
                    whole_[static_cast<std::size_t>(c)] += mix(w, static_cast<Hash>(q - begin(v)));
        }
        return mix(all, m.size());
    }
    [[nodiscard]] Hash piece(int c, int g, const std::vector<Hash>& of, Hash input) const
    {
        if (inside(c, g)) return of[static_cast<std::size_t>(c)];
        if (kind_[static_cast<std::size_t>(c)] == Kind::Literal) return mix(5, static_cast<Hash>(op_[static_cast<std::size_t>(c)]));
        return input;
    }

    void classify(int g)
    {
        Group& G = groups_[static_cast<std::size_t>(g)];
        std::sort(G.values.begin(), G.values.end());
        int n = 0;
        G.shape = hash(g, &n);
        const auto [at, fresh] = class_of_.try_emplace(mix(G.shape, (G.open ? 2 : 0) + (G.fixed ? 1 : 0)), static_cast<int>(classes_.size()));
        if (fresh) classes_.push_back(Class{G.lines, n, 0});
        G.kind = at->second;
        ++classes_[static_cast<std::size_t>(G.kind)].count;
    }

    // Groups `parts` that may be merged into group `into`, which reads all of them.
    struct Pair {
        int into = 0;
        std::array<int, 2> parts{-1, -1};
        Hash type = 0;
        long gain = 0;
    };

    // The merges that the groups allow now.
    std::vector<Pair> pairs()
    {
        std::vector<Pair> r;
        std::map<int, Hash> reads; // the groups that g reads, and how
        for (int g = 0; g < static_cast<int>(groups_.size()); ++g) {
            const Group& G = groups_[static_cast<std::size_t>(g)];
            if (!G.alive || G.fixed) continue;
            reads.clear();
            for (int v : G.values)
                for (int q = begin(v); q < end(v); ++q) {
                    const int c = from_[static_cast<std::size_t>(q)];
                    const int a = group_of_[static_cast<std::size_t>(c)];
                    if (a >= 0 && a != g)
                        reads[a] += mix(mix(whole_[static_cast<std::size_t>(c)], whole_[static_cast<std::size_t>(v)]),
                                        static_cast<Hash>(q - begin(v)));
                }
            const auto type = [&](Hash h, int a) { return mix(h, static_cast<Hash>(groups_[static_cast<std::size_t>(a)].kind)); };
            if (!G.open) {
                for (const auto& [a, how] : reads) {
                    const Group& A = groups_[static_cast<std::size_t>(a)];
                    if (A.fixed || A.open || A.path != G.path) continue;
                    Pair p;
                    p.into = g;
                    p.parts[0] = a;
                    p.type = mix(type(how, a), static_cast<Hash>(G.kind));
                    r.push_back(p);
                }
                continue;
            }
            // All that the branches compute, each in one group that needs nothing else of its branch.
            Pair p;
            p.into = g;
            std::size_t n = 0;
            Hash how = 0;
            bool ready = true;
            for (const auto& [a, h] : reads) {
                const Group& A = groups_[static_cast<std::size_t>(a)];
                if (above(A.path, G.path)) continue;
                if (A.fixed || A.open || n == 2 || !needs_only(a, G.path)) {
                    ready = false;
                    break;
                }
                p.parts[n++] = a;
                how += type(h, a);
            }
            if (!ready || n == 0) continue;
            p.type = mix(how, static_cast<Hash>(G.kind));
            r.push_back(p);
        }
        return r;
    }
    // Whether everything group a reads is known in block `path`.
    [[nodiscard]] bool needs_only(int a, int path) const
    {
        for (int v : groups_[static_cast<std::size_t>(a)].values)
            for (int q = begin(v); q < end(v); ++q) {
                const int c = from_[static_cast<std::size_t>(q)];
                if (inside(c, a)) continue;
                const Kind k = kind_[static_cast<std::size_t>(c)];
                if (k == Kind::Literal || k == Kind::Input) continue;
                if (!above(path_[static_cast<std::size_t>(c)], path)) return false;
            }
        return true;
    }

    // By how much n merges like p change the length of the code (negative: shorter).
    [[nodiscard]] long change(const Pair& p, long n) const
    {
        std::array<int, 3> kind{groups_[static_cast<std::size_t>(p.into)].kind, -1, -1};
        long all = 0, d = 0;
        for (std::size_t q = 0; q < 2; ++q)
            if (p.parts[q] >= 0) kind[q + 1] = groups_[static_cast<std::size_t>(p.parts[q])].kind;
        int inputs = 0;
        for (std::size_t q = 0; q < 3; ++q) {
            if (kind[q] < 0) continue;
            const Class& c = classes_[static_cast<std::size_t>(kind[q])];
            all += c.lines;
            inputs += c.inputs;
            const auto times = std::count(kind.begin(), kind.end(), kind[q]);
            if (times > 1) n = std::min(n, c.count / static_cast<long>(times));
        }
        if (n < 2 || inputs > most_inputs + 6 || all > most_lines) return 0;
        for (std::size_t q = 0; q < 3; ++q) {
            if (kind[q] < 0 || std::find(kind.begin(), kind.begin() + static_cast<long>(q), kind[q]) != kind.begin() + static_cast<long>(q)) continue;
            const Class& c = classes_[static_cast<std::size_t>(kind[q])];
            const auto times = std::count(kind.begin(), kind.end(), kind[q]);
            d += cost(c.lines, c.count - n * static_cast<long>(times)) - cost(c.lines, c.count);
        }
        return d + cost(all, n);
    }

    // The groups after group a (those that need it) and before group b (those it needs) that stand between the two in
    // the order of the groups (rank_). False if one of them is both, so that a and b cannot be merged, or if there are
    // more than `most`, when finding out is not worth it.
    bool around(int a, int b, std::vector<int>& after, std::vector<int>& before, std::size_t most = 1000)
    {
        const long low = rank_[static_cast<std::size_t>(a)], high = rank_[static_cast<std::size_t>(b)];
        ++visit_;
        after.clear();
        before.clear();
        bool both = false;
        const auto users = [&](int g) {
            for (int v : groups_[static_cast<std::size_t>(g)].values)
                each_user(v, [&](int u) {
                    const int w = group_of_[static_cast<std::size_t>(u)];
                    if (w == b) both = both || g != a;
                    if (w != g && rank_[static_cast<std::size_t>(w)] < high && fresh(w)) after.push_back(w);
                });
        };
        users(a);
        for (std::size_t q = 0; q < after.size() && !both && after.size() <= most; ++q) users(after[q]);
        if (both || after.size() > most) return false;
        const auto needed = [&](int g) {
            for (int v : groups_[static_cast<std::size_t>(g)].values)
                for (int q = begin(v); q < end(v); ++q) {
                    const int w = group_of_[static_cast<std::size_t>(from_[static_cast<std::size_t>(q)])];
                    if (w >= 0 && w != g && rank_[static_cast<std::size_t>(w)] > low && fresh(w)) before.push_back(w);
                }
        };
        needed(b);
        for (std::size_t q = 0; q < before.size() && before.size() <= most; ++q) needed(before[q]);
        return before.size() <= most;
    }

    // Whether this visit sees group g for the first time.
    bool fresh(int g)
    {
        int& last = visited_[static_cast<std::size_t>(g)];
        const bool r = last != visit_;
        last = visit_;
        return r;
    }

    // Merges group a into group b, which reads it. The order of the groups stays one in which each comes after those it
    // needs: `before`, then b, then `after` share the places that they and a have now.
    void merge(int a, int b, std::vector<int>& after, std::vector<int>& before)
    {
        const auto by_rank = [&](int x, int y) { return rank_[static_cast<std::size_t>(x)] < rank_[static_cast<std::size_t>(y)]; };
        std::sort(after.begin(), after.end(), by_rank);
        std::sort(before.begin(), before.end(), by_rank);
        std::vector<int> all = before;
        all.push_back(b);
        all.insert(all.end(), after.begin(), after.end());
        std::vector<long> places{rank_[static_cast<std::size_t>(a)]};
        for (int g : all) places.push_back(rank_[static_cast<std::size_t>(g)]);
        std::sort(places.begin(), places.end());
        for (std::size_t q = 0; q < all.size(); ++q) rank_[static_cast<std::size_t>(all[q])] = places[q + 1];
        Group& A = groups_[static_cast<std::size_t>(a)];
        Group& B = groups_[static_cast<std::size_t>(b)];
        for (int v : A.values) group_of_[static_cast<std::size_t>(v)] = b;
        B.values.insert(B.values.end(), A.values.begin(), A.values.end());
        A.values = {};
        B.lines += A.lines;
        A.alive = false;
    }

    bool round()
    {
        std::vector<Pair> all = pairs();
        std::unordered_map<Hash, int> times;
        for (const Pair& p : all) ++times[p.type];
        std::unordered_map<Hash, long> gain;
        for (Pair& p : all) {
            const auto [at, fresh] = gain.try_emplace(p.type, 0);
            if (fresh) at->second = times.at(p.type) < 2 ? 0 : change(p, times.at(p.type));
            p.gain = at->second;
        }
        std::erase_if(all, [](const Pair& p) { return p.gain >= 0; });
        std::sort(all.begin(), all.end(), [](const Pair& x, const Pair& y) {
            return std::tie(x.gain, x.type, x.into, x.parts) < std::tie(y.gain, y.type, y.into, y.parts);
        });
        std::vector<char> taken(groups_.size(), 0);
        std::vector<int> changed, after, before;
        for (const Pair& p : all) {
            bool ok = !taken[static_cast<std::size_t>(p.into)];
            for (int a : p.parts) ok = ok && (a < 0 || !taken[static_cast<std::size_t>(a)]);
            for (int a : p.parts) ok = ok && (a < 0 || around(a, p.into, after, before));
            if (!ok) continue;
            Group& G = groups_[static_cast<std::size_t>(p.into)];
            taken[static_cast<std::size_t>(p.into)] = 1;
            --classes_[static_cast<std::size_t>(G.kind)].count;
            for (int a : p.parts) {
                if (a < 0) continue;
                taken[static_cast<std::size_t>(a)] = 1;
                --classes_[static_cast<std::size_t>(groups_[static_cast<std::size_t>(a)].kind)].count;
                (void)around(a, p.into, after, before, groups_.size()); // (the first part may have moved others)
                merge(a, p.into, after, before);
            }
            std::sort(G.values.begin(), G.values.end());
            G.open = false;
            changed.push_back(p.into);
        }
        for (int g : changed) classify(g);
        return !changed.empty();
    }

    const std::vector<FormulaGraph>& graphs_;
    std::vector<int> base_, path_base_; // of the graphs in the one of all
    std::vector<int> around_;
    std::vector<Kind> kind_;
    std::vector<int> op_, first_, from_, path_, user_first_, users_;
    std::vector<char> used_;
    std::vector<int> group_of_;
    std::vector<Group> groups_;
    std::size_t group_count_ = 1; // at the start: how many values there are to compute
    std::vector<Class> classes_;
    std::unordered_map<Hash, int> class_of_;
    std::vector<Hash> down_, shape_, whole_; // hash()
    std::unordered_map<int, Hash> inputs_;   // hash()
    std::vector<int> visited_;               // around(): the last visit that saw a group
    int visit_ = 0;
    std::vector<long> rank_;                 // of the groups, in an order in which each comes after those it needs
};

} // namespace

std::uint64_t FormulaGraph::hash() const
{
    Hash h = kind.size();
    for (std::size_t v = 0; v < kind.size(); ++v) {
        h = mix(h, mix(static_cast<Hash>(op[v]), static_cast<Hash>(path[v])));
        for (int q = first[v]; q < first[v + 1]; ++q) h = mix(h, static_cast<Hash>(from[static_cast<std::size_t>(q)]));
    }
    return h;
}

std::vector<Formula> find_formulas(const std::vector<FormulaGraph>& graphs, std::vector<std::vector<FormulaCall>>& calls)
{
    Search s(graphs);
    s.run();
    return s.formulas(calls);
}

} // namespace declib::ir
