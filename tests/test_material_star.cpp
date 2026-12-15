// The material Hodge star with its coefficient as an input, MaterialHodgeStar (c, x) -> star_{w(c)} x:
// agreement with the star of Material::from_form() of the same coefficient, derivatives in both inputs
// (contract, Taylor and adjoint tests), second derivatives of every pair, material_mass() and refusals.
#include "mapped_common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};
const Orientation orientations[] = {Orientation::Straight, Orientation::Twisted};
const CoefficientAverage averages[] = {CoefficientAverage::Point, CoefficientAverage::Arithmetic,
                                       CoefficientAverage::Harmonic, CoefficientAverage::Layered};
const Complex hosts[] = {Complex::Dual, Complex::Primal};

// The space of a coefficient hosted on `host`, scalar or of rank `comps`.
SpacePtr coefficient_space(const DiscreteManifold& M, Complex host, int comps)
{
    for (Orientation o : orientations) {
        const auto V = M.space(FormType{0, o, comps == 1 ? Bundle::scalar() : Bundle::trivial(comps)});
        if (V->cells().complex == host) return V;
    }
    throw std::logic_error("no 0-form space on that complex");
}

// A positive coefficient: values in [0.5, 1.5].
Form positive(const SpacePtr& V)
{
    Form c = test::random_form(V);
    VecScale(c.global_vec(), 0.5);
    VecShift(c.global_vec(), 1);
    return c;
}

// x_a = xi_a + eps sin(2 pi xi_a): an orthogonal map of the unit box.
MapFunction stretched(int n, Real eps)
{
    return test::mapped::per_point(n, [n, eps](const Real* xi, Real* x) {
        for (int a = 0; a < n; ++a) x[a] = xi[a] + eps * (1 + 0.3 * a) * std::sin(2 * test::pi * xi[a]);
    }, n);
}

std::shared_ptr<const DiscreteManifold> mapped(int n, bool periodic, const GridMapping& m, bool orthogonal = true)
{
    const std::array<bool, 3> per = {periodic, periodic, periodic};
    return test::mapped::analytic_manifold(n, per, [&](auto& o) {
        o.map = stretched(n, 0.05);
        o.orthogonal = orthogonal;
    }, {4, 5, 4}, m);
}

struct Grid {
    std::shared_ptr<const DiscreteManifold> M;
    std::string where;
};

// Rectilinear grids of every kind, and orthogonal mapped grids (periodic and bounded).
std::vector<Grid> grids(int n, const GridMapping& m, bool all_layouts = true)
{
    std::vector<Grid> g;
    for (const auto& [periodic, layout] : test::grid_kinds) {
        if (!all_layouts && layout != test::AxisLayout::UniformPrimal) continue;
        g.push_back({test::make_manifold(n, n == 1 ? 6 : 4, periodic, m, 1.3, PETSC_COMM_WORLD, 1, layout),
                     std::to_string(n) + "D " + test::mapping_name(m) + " " + test::grid_label(periodic, layout)});
    }
    for (bool periodic : {true, false})
        g.push_back({mapped(n, periodic, m),
                     std::to_string(n) + "D " + test::mapping_name(m) + (periodic ? " mapped periodic" : " mapped bounded")});
    return g;
}

std::string what(const Grid& g, int k, Orientation o, CoefficientAverage avg, Complex host, int comps, bool recip)
{
    return g.where + " k=" + std::to_string(k) + (o == Orientation::Straight ? " straight " : " twisted ") +
           to_string(avg) + (host == Complex::Dual ? " cells" : " vertices") + " comps=" + std::to_string(comps) +
           (recip ? " reciprocal" : "");
}

// The star of Material::from_form() of c, or nullptr where it throws TypeError.
OpPtr reference_star(const SpacePtr& V, const Form& c, const MaterialOptions& opt, bool recip)
{
    try {
        auto w = Material::from_form(V->manifold().geometry_ptr(), c, opt);
        if (recip) w = w->reciprocal();
        const OpPtr S = HodgeStar::create(V, HodgeScheme::Diagonal, w);
        // pair_weights() is evaluated on first use.
        (void)(*S)(V->zeros());
        return S;
    } catch (const TypeError&) {
        return nullptr;
    }
}

std::shared_ptr<const MaterialHodgeStar> node_or_null(const SpacePtr& V, const SpacePtr& C, const MaterialOptions& opt,
                                                     bool recip)
{
    try {
        return MaterialHodgeStar::create(V, C, opt, {}, recip);
    } catch (const TypeError&) {
        return nullptr;
    }
}

Real nrm(const Form& a) { return std::sqrt(test::dot(a, a)); }

// Taylor remainders |G(x + h v) - G(x) - h DG(x) v| for h = h0 2^-i.
std::vector<Real> taylor(const ComposedOperator& G, const MultiForm& x, const MultiForm& v, Real h0)
{
    MultiForm g0(G.ranges()), dv(G.ranges());
    G.apply(x, g0);
    G.apply_jacobian(x, v, dv, Linearization::Exact);
    std::vector<Real> r;
    for (int i = 0; i < 6; ++i) {
        const Real h = h0 * std::ldexp(1.0, -i);
        MultiForm p = x.copy();
        p.axpy(h, v);
        MultiForm g(G.ranges());
        G.apply(p, g);
        g.axpy(-1, g0);
        g.axpy(-h, dv);
        r.push_back(g.norm_max());
    }
    return r;
}

} // namespace

// The node computes the star of Material::from_form() of its coefficient, for every average, both
// hostings of the coefficient, scalar and diagonal tensor coefficients (both readings), reciprocals, both
// orientations and mappings, every degree, rectilinear grids of every layout and orthogonal mapped grids;
// and refuses exactly the tensor stars Material::from_form() refuses.
TEST(MaterialStar, AgreesWithTheMaterialStar)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& g : grids(n, m))
                for (Complex host : hosts)
                    for (int comps : {1, n}) {
                        if (comps > 1 && n == 1) continue;
                        const auto C = coefficient_space(*g.M, host, comps);
                        const Form c = positive(C);
                        for (auto avg : averages)
                            for (FieldKind reading : {FieldKind::OneForm, FieldKind::NMinusOneForm}) {
                                if (comps == 1 && reading != FieldKind::OneForm) continue;
                                MaterialOptions opt;
                                opt.average = avg;
                                opt.reading = reading;
                                for (bool recip : {false, true})
                                    for (Orientation o : orientations)
                                        for (int k = 0; k <= n; ++k) {
                                            const auto V = g.M->space(k, o);
                                            const std::string w = what(g, k, o, avg, host, comps, recip);
                                            const auto S = node_or_null(V, C, opt, recip);
                                            const auto Ref = reference_star(V, c, opt, recip);
                                            ASSERT_EQ(S == nullptr, Ref == nullptr) << w;
                                            if (!S) continue;
                                            const Form x = test::random_form(V);
                                            Form y = S->range()->zeros();
                                            S->apply({&c, &x}, y);
                                            const Form yr = (*Ref)(x);
                                            EXPECT_LT(test::diff_max(y, yr), 1e-13 * (1 + yr.norm_max())) << w;
                                            if (k == 0 && o == Orientation::Straight) {
                                                // weights() = star_w 1 / star 1.
                                                Form one = V->zeros();
                                                one.fill(1);
                                                Form a = (*Ref)(one);
                                                const Form b = (*S->base())(one);
                                                VecPointwiseDivide(a.global_vec(), a.global_vec(), b.global_vec());
                                                EXPECT_LT(test::diff_max(S->weights(c), a), 1e-13) << w;
                                            }
                                        }
                            }
                    }
}

// The derivatives in the coefficient and in the form satisfy the operator contract (action, matrix-free
// transpose, pairing adjoint, assembly and assembled transpose).
TEST(MaterialStar, DerivativesContract)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& g : grids(n, m, false))
                for (Complex host : hosts)
                    for (auto avg : {CoefficientAverage::Arithmetic, CoefficientAverage::Layered})
                        for (bool recip : {false, true})
                            for (Orientation o : orientations)
                                for (int k = 0; k <= n; ++k) {
                                    const auto C = coefficient_space(*g.M, host, 1);
                                    MaterialOptions opt;
                                    opt.average = avg;
                                    const auto V = g.M->space(k, o);
                                    const auto S = MaterialHodgeStar::create(V, C, opt, {}, recip);
                                    const Form c = positive(C), x = test::random_form(V);
                                    const std::string w = what(g, k, o, avg, host, 1, recip);
                                    test::check_linear_contract(S->derivative(0, {&c, &x}), w + " in c");
                                    test::check_linear_contract(S->derivative(1, {&c, &x}), w + " in x");
                                }
}

// Taylor and adjoint tests of the node in a composed operator, in both inputs at once, and the second
// derivatives of every pair (Taylor test of the second-order adjoint, symmetry, and the dot-product test
// of apply_second_derivative() against its transpose); a tensor coefficient on degree-1 forms too.
TEST(MaterialStar, FirstAndSecondDerivatives)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& g : grids(n, m, false))
                for (Complex host : hosts)
                    for (auto avg : averages)
                        for (bool recip : {false, true})
                            for (int comps : {1, n})
                                for (int k = 0; k <= n; ++k) {
                                    if (comps > 1 && (n == 1 || k != 1)) continue;
                                    const Orientation o = Orientation::Straight;
                                    const auto C = coefficient_space(*g.M, host, comps);
                                    MaterialOptions opt;
                                    opt.average = avg;
                                    const auto V = g.M->space(k, o);
                                    const auto S = MaterialHodgeStar::create(V, C, opt, {}, recip);
                                    const std::string w = what(g, k, o, avg, host, comps, recip);
                                    SCOPED_TRACE(w);
                                    const bool linear = !recip && (avg == CoefficientAverage::Point ||
                                                                   avg == CoefficientAverage::Arithmetic);
                                    EXPECT_EQ(S->is_linear_in(0), linear);
                                    EXPECT_TRUE(S->is_linear_in(1));
                                    const Expr ec = Expr::argument(C, "c"), ex = Expr::argument(V, "x");
                                    const auto G = ComposedOperator::create({(*S)({ec, ex})}, {ec, ex}, "star_c");
                                    MultiForm x(G->domains()), v(G->domains()), u(G->domains()), wt(G->ranges());
                                    x[0] = positive(C);
                                    x[1] = test::random_form(V);
                                    for (int j = 0; j < 2; ++j) {
                                        v[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
                                        u[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
                                    }
                                    VecScale(v[0].global_vec(), 0.25);
                                    VecScale(u[0].global_vec(), 0.25);
                                    wt[0] = test::random_form(G->range(0));
                                    EXPECT_EQ(G->derivative_quality(), DerivativeQuality::Exact);
                                    test::detail::expect_quadratic(taylor(*G, x, v, 1e-2), 1e-12, "Taylor");
                                    EXPECT_LT(check_adjoint(*G, x, v, wt), 1e-12);
                                    const auto r = check_second_derivative(*G, x, v, u, wt, 1e-2, 6);
                                    test::detail::expect_quadratic(r.remainders, 1e-12, "second derivative");
                                    EXPECT_LT(r.symmetry, 1e-12);
                                    // Every pair of the node: the dot-product test of the second derivative
                                    // against its transpose, symmetry in the pair, and a central difference of
                                    // the derivative in t along input s.
                                    const std::vector<const Form*> at = {&x[0], &x[1]};
                                    for (int s = 0; s < 2; ++s)
                                        for (int t = 0; t < 2; ++t) {
                                            const std::string pair = "pair (" + std::to_string(s) + "," +
                                                                     std::to_string(t) + ")";
                                            ASSERT_TRUE(S->has_second_derivative(s, t)) << pair;
                                            const Form& vs = v[static_cast<std::size_t>(s)];
                                            const Form& ut = u[static_cast<std::size_t>(t)];
                                            Form d2 = S->range()->zeros(), d2s = S->range()->zeros();
                                            S->apply_second_derivative(s, t, at, vs, ut, d2);
                                            S->apply_second_derivative(t, s, at, ut, vs, d2s);
                                            EXPECT_LT(test::diff_max(d2, d2s), 1e-13 * (1 + d2.norm_max())) << pair;
                                            Form z = S->input(t)->zeros();
                                            S->apply_second_derivative_transpose(s, t, at, vs, wt[0], z);
                                            const Real lhs = test::dot(wt[0], d2), rhs = test::dot(z, ut);
                                            EXPECT_LT(std::abs(lhs - rhs),
                                                      1e-12 * (1 + nrm(wt[0]) * nrm(d2) + nrm(z) * nrm(ut)))
                                                << pair;
                                            const Real h = 1e-4;
                                            Form xp = x[static_cast<std::size_t>(s)].copy(),
                                                 xm = x[static_cast<std::size_t>(s)].copy();
                                            xp.axpy(h, vs);
                                            xm.axpy(-h, vs);
                                            std::vector<const Form*> ap = at, am = at;
                                            ap[static_cast<std::size_t>(s)] = &xp;
                                            am[static_cast<std::size_t>(s)] = &xm;
                                            Form fd = (*S->derivative(t, ap))(ut);
                                            fd.axpy(-1, (*S->derivative(t, am))(ut));
                                            fd.scale(1 / (2 * h));
                                            EXPECT_LT(test::diff_max(fd, d2), 1e-6 * (1 + d2.norm_max())) << pair;
                                        }
                                }
}

// material_mass() is the weighted mass of Material::from_form() of the coefficient.
TEST(MaterialStar, MaterialMass)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& g : grids(n, m, false))
                for (Orientation o : orientations)
                    for (int k = 0; k <= n; ++k) {
                        const auto C = coefficient_space(*g.M, Complex::Dual, 1);
                        const Form c = positive(C);
                        const auto V = g.M->space(k, o);
                        const auto Mc = material_mass(V, C);
                        MaterialSet ws;
                        const auto w = Material::from_form(g.M->geometry_ptr(), c);
                        for (int j = 0; j <= n; ++j) ws.set(j, w);
                        const Form x = test::random_form(V);
                        Form y = Mc->range()->zeros();
                        Mc->apply({&c, &x}, y);
                        const Form yr = (*mass(V, ws))(x);
                        EXPECT_LT(test::diff_max(y, yr), 1e-13 * (1 + yr.norm_max())) << g.where << " k=" << k;
                    }
}

TEST(MaterialStar, Refusals)
{
    const auto M = test::make_manifold(2, 4, false);
    const auto V = M->space(1, Orientation::Straight);
    const auto C = coefficient_space(*M, Complex::Dual, 1);
    // Another scheme.
    HodgeOptions ho;
    ho.scheme = HodgeScheme::HighOrder;
    ho.order = 4;
    EXPECT_THROW((void)MaterialHodgeStar::create(V, C, {}, ho), TypeError);
    // A coefficient of another degree, of a full tensor, on another mesh.
    EXPECT_THROW((void)MaterialHodgeStar::create(V, M->space(1, Orientation::Twisted)), TypeError);
    EXPECT_THROW((void)MaterialHodgeStar::create(V, coefficient_space(*M, Complex::Dual, 3)), TypeError);
    const auto M2 = test::make_manifold(2, 4, false);
    EXPECT_THROW((void)MaterialHodgeStar::create(V, coefficient_space(*M2, Complex::Dual, 1)), TypeError);
    // A tensor coefficient on 0-forms.
    EXPECT_THROW((void)MaterialHodgeStar::create(M->space(0, Orientation::Straight), coefficient_space(*M, Complex::Dual, 2)),
                 TypeError);
    // A non-orthogonal map.
    const auto Mn = mapped(2, true, GridMapping::straight_on_primal(), false);
    EXPECT_THROW((void)MaterialHodgeStar::create(Mn->space(1, Orientation::Straight), coefficient_space(*Mn, Complex::Dual, 1)),
                 TypeError);
    // A non-positive coefficient under a harmonic average.
    MaterialOptions opt;
    opt.average = CoefficientAverage::Harmonic;
    const auto S = MaterialHodgeStar::create(V, C, opt);
    Form c = positive(C);
    VecScale(c.global_vec(), -1);
    const Form x = test::random_form(V);
    Form y = S->range()->zeros();
    EXPECT_ANY_THROW(S->apply({&c, &x}, y));
}
