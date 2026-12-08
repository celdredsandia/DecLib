#include "declib/geometry/material.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/io/checkpoint.hpp"
#include "declib/manifold/discrete_manifold.hpp"

namespace declib {

std::string to_string(CoefficientAverage a)
{
    switch (a) {
    case CoefficientAverage::Point: return "point";
    case CoefficientAverage::Arithmetic: return "arithmetic";
    case CoefficientAverage::Harmonic: return "harmonic";
    case CoefficientAverage::Layered: return "layered";
    }
    return "?";
}

std::string to_string(MaterialSeries s) { return s == MaterialSeries::Straight ? "straight" : "twisted"; }

CoefficientAverage coefficient_average_from_string(const std::string& name)
{
    for (auto a : {CoefficientAverage::Point, CoefficientAverage::Arithmetic, CoefficientAverage::Harmonic,
                   CoefficientAverage::Layered})
        if (to_string(a) == name) return a;
    throw Error("unknown coefficient average '" + name + "' (point, arithmetic, harmonic or layered)");
}

std::unique_ptr<CellField> Geometry::pair_average(const Material&, int, Complex) const
{
    throw TypeError("this geometry does not support material coefficients");
}

Material::Material(std::shared_ptr<const Geometry> geometry, CoefficientFunction f, int components,
                   bool piecewise_constant, const Options& options, bool reciprocal)
    : geometry_(std::move(geometry)), f_(std::move(f)), components_(components),
      piecewise_constant_(piecewise_constant), options_(options), reciprocal_(reciprocal)
{
    if (!geometry_) throw Error("Material: null geometry");
    if (!f_) throw Error("Material: null coefficient function");
    const int n = geometry_->topology().dimension();
    full_ = n >= 2 && components_ == full_tensor_components(n);
    if (components_ != 1 && components_ != n && !full_)
        throw TypeError("Material: a coefficient has 1 component (scalar), n = " + std::to_string(n) +
                        " (diagonal tensor) or n(n+1)/2 = " + std::to_string(full_tensor_components(n)) +
                        " (full symmetric tensor), not " + std::to_string(components_));
    if (options_.reading != FieldKind::OneForm && options_.reading != FieldKind::NMinusOneForm)
        throw TypeError("Material: the tensor reading is FieldKind::OneForm or FieldKind::NMinusOneForm");
}

std::shared_ptr<const Material> Material::constant(std::shared_ptr<const Geometry> geometry, Real value)
{
    if (!(value > 0) || !std::isfinite(value)) throw Error("Material::constant: the value must be positive");
    auto f = [value](std::span<const Real>, std::span<Real> v) { v[0] = value; };
    return std::shared_ptr<const Material>(new Material(std::move(geometry), f, 1, true, Options{}, false));
}

std::shared_ptr<const Material> Material::from_function(std::shared_ptr<const Geometry> geometry,
                                                        CoefficientFunction f, int components, const Options& options)
{
    return std::shared_ptr<const Material>(
        new Material(std::move(geometry), std::move(f), components, false, options, false));
}

std::shared_ptr<const Material> Material::from_cells(std::shared_ptr<const Geometry> geometry, CoefficientFunction f,
                                                     int components, const Options& options)
{
    return std::shared_ptr<const Material>(
        new Material(std::move(geometry), std::move(f), components, true, options, false));
}

std::function<void(std::span<const Real>, std::span<Real>)> Geometry::interpolant(const Form&) const
{
    throw TypeError("this geometry cannot interpolate forms");
}

std::shared_ptr<const Material> Material::from_form(std::shared_ptr<const Geometry> geometry, const Form& values,
                                                    const Options& options)
{
    if (!geometry) throw Error("Material::from_form: null geometry");
    const FormType& t = values.type();
    const int n = geometry->topology().dimension();
    const int r = t.bundle.rank();
    if (t.degree != 0) throw TypeError("Material::from_form: the coefficient must be a 0-form");
    if (values.space().manifold().dimension() != n)
        throw TypeError("Material::from_form: the coefficient lives in another dimension");
    if (r != 1 && r != n && !(n >= 2 && r == full_tensor_components(n)))
        throw TypeError("Material::from_form: a coefficient has 1, n or n(n+1)/2 components");
    auto f = values.space().manifold().geometry().interpolant(values);
    const bool cells = values.space().cells().complex == Complex::Dual;
    return std::shared_ptr<const Material>(new Material(std::move(geometry), std::move(f), r, cells, options, false));
}

std::shared_ptr<const Material> Material::from_checkpoint(std::shared_ptr<const Geometry> geometry,
                                                          CheckpointFile& file, const std::string& name,
                                                          const Options& options)
{
    const auto M = file.load_manifold(file.mesh_of(name));
    const Form values = file.load(M->space(file.form_type(name)), name);
    return from_form(std::move(geometry), values, options);
}

Form Material::cell_values(const DiscreteManifold& M) const
{
    if (&M.geometry() != geometry_.get()) throw TypeError("Material::cell_values: another geometry");
    const int n = M.dimension();
    const Orientation o = M.mapping().host(Orientation::Straight) == Complex::Dual ? Orientation::Straight
                                                                                    : Orientation::Twisted;
    (void)n;
    const auto V = M.space(0, o, components_ == 1 ? Bundle::scalar() : Bundle::trivial(components_));
    const int r = components_;
    const CoefficientFunction f = f_;
    return V->from_function([f, r](std::span<const Real> x, std::span<Scalar> v) {
        std::vector<Real> w(static_cast<std::size_t>(r));
        f(x, std::span<Real>(w));
        for (int c = 0; c < r; ++c) v[c] = w[c];
    });
}

std::shared_ptr<const Material> Material::reciprocal() const
{
    std::lock_guard lock(mutex_);
    if (!reciprocal_cache_)
        reciprocal_cache_ = std::shared_ptr<const Material>(
            new Material(geometry_, f_, components_, piecewise_constant_, options_, !reciprocal_));
    return reciprocal_cache_;
}

void Material::matrix(std::span<const Real> values, std::span<Real> K) const
{
    const int n = geometry_->topology().dimension();
    if (static_cast<int>(values.size()) < components_ || static_cast<int>(K.size()) < n * n)
        throw Error("Material::matrix: wrong buffer sizes");
    for (int c = 0; c < components_; ++c)
        if (!std::isfinite(values[c]))
            throw Error("Material: the coefficient must be finite, got " + std::to_string(values[c]));
    std::fill(K.begin(), K.begin() + n * n, Real(0));
    if (!full_) {
        for (int a = 0; a < n; ++a) {
            const Real w = values[components_ == 1 ? 0 : a];
            if (!(w > 0))
                throw Error("Material: the coefficient must be positive and finite, got " + std::to_string(w));
            K[a * n + a] = reciprocal_ ? 1 / w : w;
        }
        return;
    }
    int c = 0;
    for (int a = 0; a < n; ++a)
        for (int b = a; b < n; ++b) {
            K[a * n + b] = values[c];
            K[b * n + a] = values[c];
            ++c;
        }
    // Positive definite: Cholesky without square roots (leading pivots > 0).
    Real L[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < n * n; ++i) L[i] = K[i];
    for (int j = 0; j < n; ++j) {
        if (!(L[j * n + j] > 0))
            throw Error("Material: a full tensor coefficient must be symmetric positive definite");
        for (int i = j + 1; i < n; ++i) {
            const Real f = L[i * n + j] / L[j * n + j];
            for (int m = j; m < n; ++m) L[i * n + m] -= f * L[j * n + m];
        }
    }
    if (!reciprocal_) return;
    // Inverse by cofactors (n = 2, 3).
    Real inv[9];
    if (n == 2) {
        const Real det = K[0] * K[3] - K[1] * K[2];
        inv[0] = K[3] / det;
        inv[1] = -K[1] / det;
        inv[2] = -K[2] / det;
        inv[3] = K[0] / det;
    } else {
        auto at = [&](int i, int j) { return K[i * 3 + j]; };
        Real cof[9];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                const int i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
                cof[i * 3 + j] = at(i1, j1) * at(i2, j2) - at(i1, j2) * at(i2, j1);
            }
        const Real det = K[0] * cof[0] + K[1] * cof[1] + K[2] * cof[2];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) inv[i * 3 + j] = cof[j * 3 + i] / det;
    }
    for (int i = 0; i < n * n; ++i) K[i] = inv[i];
}

void Material::matrix_at(std::span<const Real> x, std::span<Real> K) const
{
    std::array<Real, 6> v{};
    f_(x, std::span<Real>(v.data(), static_cast<std::size_t>(components_)));
    matrix(std::span<const Real>(v.data(), static_cast<std::size_t>(components_)), K);
}

const CellField& Material::pair_weights(int ks, Complex straight_host) const
{
    if (full_)
        throw TypeError("Material: a full tensor coefficient couples the axes and has no pair weights; use the "
                        "Galerkin, discrete geometric or metric-averaged Hodge star (HodgeScheme)");
    std::lock_guard lock(mutex_);
    const auto key = std::make_pair(ks, static_cast<int>(straight_host));
    if (auto it = weights_.find(key); it != weights_.end()) return *it->second;
    auto field = geometry_->pair_average(*this, ks, straight_host);
    const CellField& ref = *field;
    weights_.emplace(key, std::move(field));
    return ref;
}

std::string Material::name() const
{
    std::string s = reciprocal_ ? "1/w" : "w";
    if (full_) s += "_fulltensor";
    else if (is_tensor()) s += "_tensor";
    s += "[" + to_string(options_.average);
    if (options_.average == CoefficientAverage::Layered && options_.series == MaterialSeries::Twisted) s += ",twisted";
    return s + "]";
}

} // namespace declib
