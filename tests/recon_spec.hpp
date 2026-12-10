// Reconstruction specs of the study drivers (interior_convergence,
// extrusion_study): "centered", "upwind", "weno3", "weno5" (the presets),
// "weno:<order>:<weights>[:<option>...]" (the WENO family; weights
// jiang_shu, mapped, z, z_plus, central_upwind) or
// "teno:<order>[:<option>...]" (TENO) or "ao:<scheme>[:<option>...]" (the
// adaptive-order family: weno_ao, cweno_z, weno_zq, multi_resolution), with
// the options p=<p>, lambda=<lambda>, c=<C>, q=<q>, ct=<C_T>, s=<steepness>,
// smooth, adaptive, hi=<gamma_Hi>, lo=<gamma_Lo> and eps=<epsilon>
// (EpsilonScale::Fixed), as in the Python binding,
// optionally followed by "@<eps>" for the WENO epsilon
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
    else if (spec.rfind("weno:", 0) == 0 || spec.rfind("teno:", 0) == 0 || spec.rfind("ao:", 0) == 0) {
        std::vector<std::string> parts;
        for (std::size_t at = 0, next; at <= spec.size(); at = next + 1) {
            next = spec.find(':', at);
            if (next == std::string::npos) next = spec.size();
            parts.push_back(spec.substr(at, next - at));
        }
        const bool teno = parts[0] == "teno", ao = parts[0] == "ao";
        o.reconstruction = teno ? Reconstruction::TENO : ao ? Reconstruction::AdaptiveOrder : Reconstruction::WENO;
        std::size_t first = 2;
        if (ao) {
            const std::string& a = parts.at(1);
            if (a == "weno_ao") o.recon.adaptive = declib::AdaptiveOrderScheme::WenoAO;
            else if (a == "cweno_z") o.recon.adaptive = declib::AdaptiveOrderScheme::CentralWenoZ;
            else if (a == "weno_zq") o.recon.adaptive = declib::AdaptiveOrderScheme::WenoZQ;
            else if (a == "multi_resolution") o.recon.adaptive = declib::AdaptiveOrderScheme::MultiResolution;
            else throw std::invalid_argument("unknown adaptive-order scheme " + a);
        }
        else o.recon.order = std::stoi(parts.at(1));
        if (!teno && !ao) {
            first = 3;
            const std::string w = parts.size() > 2 ? parts[2] : "jiang_shu";
            if (w == "jiang_shu") o.recon.weights = declib::WenoWeights::JiangShu;
            else if (w == "mapped") o.recon.weights = declib::WenoWeights::Mapped;
            else if (w == "z") o.recon.weights = declib::WenoWeights::Z;
            else if (w == "z_plus") o.recon.weights = declib::WenoWeights::ZPlus;
            else if (w == "central_upwind") o.recon.weights = declib::WenoWeights::CentralUpwind;
            else throw std::invalid_argument("unknown WENO weight rule " + w);
        }
        for (std::size_t i = first; i < parts.size(); ++i) {
            const auto eq = parts[i].find('=');
            const std::string key = parts[i].substr(0, eq);
            const double value = eq == std::string::npos ? 0 : std::stod(parts[i].substr(eq + 1));
            if (key == "p") o.recon.z_power = value;
            else if (key == "lambda") o.recon.zplus_lambda = value;
            else if (key == "c") o.recon.gamma_constant = value;
            else if (key == "q") o.recon.gamma_power = value;
            else if (key == "ct") o.recon.teno_cutoff = value;
            else if (key == "s") o.recon.teno_steepness = value;
            else if (key == "smooth") o.recon.teno_cutoff_kind = declib::TenoCutoff::Smooth;
            else if (key == "adaptive") o.recon.adaptive_cutoff = true;
            else if (key == "hi") o.recon.linear_weight_high = value;
            else if (key == "lo") o.recon.linear_weight_low = value;
            else if (key == "eps") {
                o.recon.epsilon_scale = declib::EpsilonScale::Fixed;
                o.recon.fixed_epsilon = value;
            }
            else throw std::invalid_argument("unknown reconstruction option " + parts[i]);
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
