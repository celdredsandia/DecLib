// Reconstruction specs of the study drivers (interior_convergence,
// extrusion_study): "centered", "upwind", "weno3", "weno5" (the presets) or
// "weno:<order>:<weights>" (the WENO family; weights "jiang_shu"), as in
// the Python binding, optionally followed by "@<eps>" for the WENO epsilon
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
        const auto colon = spec.find(':', 5);
        o.reconstruction = Reconstruction::WENO;
        o.recon.order = std::stoi(spec.substr(5, colon == std::string::npos ? std::string::npos : colon - 5));
        const std::string w = colon == std::string::npos ? "jiang_shu" : spec.substr(colon + 1);
        if (w == "jiang_shu") o.recon.weights = declib::WenoWeights::JiangShu;
        else throw std::invalid_argument("unknown WENO weight rule " + w);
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
