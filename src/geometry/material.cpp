#include "declib/geometry/material.hpp"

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
    if (components_ != 1 && components_ != n)
        throw TypeError("Material: a coefficient has 1 component (scalar) or n = " + std::to_string(n) +
                        " (diagonal tensor), not " + std::to_string(components_));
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
    if (r != 1 && r != n) throw TypeError("Material::from_form: a coefficient has 1 or n components");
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
    const auto V = M.space(0, o, components_ == 1 ? Bundle::scalar() : Bundle::trivial(n));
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

const CellField& Material::pair_weights(int ks, Complex straight_host) const
{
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
    if (is_tensor()) s += "_tensor";
    s += "[" + to_string(options_.average);
    if (options_.average == CoefficientAverage::Layered && options_.series == MaterialSeries::Twisted) s += ",twisted";
    return s + "]";
}

} // namespace declib
