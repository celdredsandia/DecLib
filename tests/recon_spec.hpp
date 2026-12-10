// Reconstruction specs of the study drivers (interior_convergence,
// extrusion_study): "centered", "upwind", "weno3", "weno5" (the presets) or
// "weno:<order>:<weights>[:p=<p>][:lambda=<lambda>][:eps=<epsilon>]" (the
// WENO family; weights jiang_shu, mapped, z, z_plus; eps= selects
// EpsilonScale::Fixed), as in the Python binding, optionally followed by "@<eps>" for the WENO epsilon
// coefficient (ExtrusionOptions::weno_epsilon, e.g. "weno5@0.1"). A
// comma-separated list gives several.
#pragma once

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <declib/declib.hpp>

namespace declib::test {

// Sets the reconstruction of @p o from @p spec.
inline void apply_recon_spec(std::string spec, declib::ExtrusionScheme::Options& o)
{
    using declib::Reconstruction;
    if (const auto at = spec.find('@'); at != std::string::npos) {
        o.weno_epsilon = std::stod(spec.substr(at + 1));
        spec = spec.substr(0, at);
    }
    if (spec == "centered") o.reconstruction = Reconstruction::Centered;
    else if (spec == "upwind") o.reconstruction = Reconstruction::Upwind;
    else if (spec == "weno3") o.reconstruction = Reconstruction::WENO3;
    else if (spec == "weno5") o.reconstruction = Reconstruction::WENO5;
    else if (spec.rfind("weno:", 0) == 0) {
        std::vector<std::string> parts;
        for (std::size_t at = 0, next; at <= spec.size(); at = next + 1) {
            next = spec.find(':', at);
            if (next == std::string::npos) next = spec.size();
            parts.push_back(spec.substr(at, next - at));
        }
        o.reconstruction = Reconstruction::WENO;
        o.recon.order = std::stoi(parts.at(1));
        const std::string w = parts.size() > 2 ? parts[2] : "jiang_shu";
        if (w == "jiang_shu") o.recon.weights = declib::WenoWeights::JiangShu;
        else if (w == "mapped") o.recon.weights = declib::WenoWeights::Mapped;
        else if (w == "z") o.recon.weights = declib::WenoWeights::Z;
        else if (w == "z_plus") o.recon.weights = declib::WenoWeights::ZPlus;
        else throw std::invalid_argument("unknown WENO weight rule " + w);
        for (std::size_t i = 3; i < parts.size(); ++i) {
            const auto eq = parts[i].find('=');
            const std::string key = parts[i].substr(0, eq);
            const double value = eq == std::string::npos ? 0 : std::stod(parts[i].substr(eq + 1));
            if (key == "p") o.recon.z_power = value;
            else if (key == "lambda") o.recon.zplus_lambda = value;
            else if (key == "eps") {
                o.recon.epsilon_scale = declib::EpsilonScale::Fixed;
                o.recon.fixed_epsilon = value;
            }
            else throw std::invalid_argument("unknown WENO family option " + parts[i]);
        }
    }
    else throw std::invalid_argument("unknown reconstruction " + spec);
}

// The specs of a comma-separated list.
inline std::vector<std::string> split_specs(const std::string& list)
{
    std::vector<std::string> out;
    std::stringstream ss(list);
    for (std::string s; std::getline(ss, s, ',');)
        if (!s.empty()) out.push_back(s);
    return out;
}

} // namespace declib::test
