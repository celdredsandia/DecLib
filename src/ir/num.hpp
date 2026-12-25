// Internal: a number type over the expressions of a Program, so that
// templated arithmetic (reconstruction formulas written for Real and for
// forward-mode duals) builds the same formula as an expression. Constants
// fold; the program is set for a scope by NumScope.
#pragma once

#include <cmath>

#include "ir/program.hpp"

namespace declib::ir {

struct Num {
    static thread_local Program* prog;
    Ref r = -1;
    Num() : r(prog->constant(0)) {}
    Num(Scalar c) : r(prog->constant(c)) {} // NOLINT: implicit, so that constants mix in
    Num(int c) : r(prog->constant(static_cast<Scalar>(c))) {} // NOLINT
    static Num of(Ref x)
    {
        Num n(0);
        n.r = x;
        return n;
    }
    [[nodiscard]] bool constant() const { return prog->node(r).op == Op::Constant; }
    [[nodiscard]] Scalar value() const { return prog->node(r).value; }
    [[nodiscard]] bool is(Scalar c) const { return constant() && value() == c; }
    friend Num operator+(const Num& a, const Num& b)
    {
        if (a.constant() && b.constant()) return Num(a.value() + b.value());
        if (a.is(0)) return b;
        if (b.is(0)) return a;
        return of(prog->add(a.r, b.r));
    }
    friend Num operator-(const Num& a, const Num& b)
    {
        if (a.constant() && b.constant()) return Num(a.value() - b.value());
        if (b.is(0)) return a;
        if (a.is(0)) return of(prog->negate(b.r));
        return of(prog->subtract(a.r, b.r));
    }
    friend Num operator*(const Num& a, const Num& b)
    {
        if (a.constant() && b.constant()) return Num(a.value() * b.value());
        if (a.is(0) || b.is(0)) return Num(0);
        if (a.is(1)) return b;
        if (b.is(1)) return a;
        return of(prog->multiply(a.r, b.r));
    }
    friend Num operator/(const Num& a, const Num& b)
    {
        if (a.constant() && b.constant()) return Num(a.value() / b.value());
        if (a.is(0)) return Num(0);
        if (b.is(1)) return a;
        return of(prog->divide(a.r, b.r));
    }
    friend Num operator-(const Num& a) { return a.constant() ? Num(-a.value()) : of(prog->negate(a.r)); }
    // c >= 0 ? a : b.
    friend Num select(const Num& c, const Num& a, const Num& b)
    {
        if (c.constant()) return c.value() >= 0 ? a : b;
        return a.r == b.r ? a : of(prog->select(c.r, a.r, b.r));
    }
    friend Num abs(const Num& a)
    {
        return a.constant() ? Num(std::abs(a.value())) : of(prog->function(PointwiseFunction::Abs, a.r));
    }
};

// Sets Num::prog for a scope (restoring the previous one).
class NumScope {
public:
    explicit NumScope(Program& p) : saved_(Num::prog) { Num::prog = &p; }
    ~NumScope() { Num::prog = saved_; }
    NumScope(const NumScope&) = delete;
    NumScope& operator=(const NumScope&) = delete;

private:
    Program* saved_;
};

} // namespace declib::ir
