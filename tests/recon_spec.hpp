// Reconstruction specs of the study drivers (interior_convergence,
// extrusion_study): "centered" ("centered4", "centered6" for orders 4 and
// 6), "upwind", "weno3", "weno5" (the presets),
// "weno:<order>:<weights>[:<option>...]" (the WENO family; weights
// jiang_shu, mapped, z, z_plus, central_upwind) or
// "teno:<order>[:<option>...]" (TENO) or "ao:<scheme>[:<option>...]" (the
// adaptive-order family: weno_ao, cweno_z, weno_zq, multi_resolution), with
// the options p=<p>, lambda=<lambda>, c=<C>, q=<q>, ct=<C_T>, s=<steepness>,
// smooth, adaptive, hi=<gamma_Hi>, lo=<gamma_Lo>, mp (the MP clip),
// alpha=<alpha>, eps=<epsilon> (EpsilonScale::Fixed), bvd (THINC-BVD) and
// beta=<beta> (the THINC steepness), or the limited reconstructions
// "limited:<limiter>" (minmod, van_leer, mc, koren, superbee; on blocks
// barth_jespersen, venkatakrishnan[:k=<K>], mlp), "mp5[:alpha=<alpha>]" and
// "ppm" (each also with :bvd and :beta=<beta>), as in the Python binding,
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
    if (spec == "centered" || spec == "centered4" || spec == "centered6") {
        o.reconstruction = Reconstruction::Centered;
        if (spec != "centered") o.centered_order = spec.back() - '0';
    }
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
            else if (key == "mp") o.recon.monotonicity_preserving = true;
            else if (key == "alpha") o.recon.mp_alpha = value;
            else if (key == "bvd") o.recon.bvd = true;
            else if (key == "beta") o.recon.thinc_beta = value;
            else if (key == "eps") {
                o.recon.epsilon_scale = declib::EpsilonScale::Fixed;
                o.recon.fixed_epsilon = value;
            }
            else throw std::invalid_argument("unknown reconstruction option " + parts[i]);
        }
    }
    else if (spec.rfind("limited:", 0) == 0 || spec == "mp5" || spec.rfind("mp5:", 0) == 0 || spec == "ppm" || spec.rfind("ppm:", 0) == 0) {
        // "limited:<limiter>" (minmod, van_leer, mc, koren, superbee; the block limiters barth_jespersen,
        // venkatakrishnan[:k=<K>], mlp), "mp5[:alpha=<alpha>]" or "ppm", each with ":bvd" and ":beta=<beta>".
        std::vector<std::string> parts;
        for (std::size_t at = 0, next; at <= spec.size(); at = next + 1) {
            next = spec.find(':', at);
            if (next == std::string::npos) next = spec.size();
            parts.push_back(spec.substr(at, next - at));
        }
        std::size_t first = 1;
        if (parts[0] == "limited") {
            first = 2;
            if (parts.size() < 2) throw std::invalid_argument("bad limited reconstruction spec " + spec);
            const std::string& l = parts[1];
            o.reconstruction = Reconstruction::Limited;
            if (l == "minmod") o.recon.limiter = declib::SlopeLimiter::Minmod;
            else if (l == "van_leer") o.recon.limiter = declib::SlopeLimiter::VanLeer;
            else if (l == "mc") o.recon.limiter = declib::SlopeLimiter::MonotonizedCentral;
            else if (l == "koren") o.recon.limiter = declib::SlopeLimiter::Koren;
            else if (l == "superbee") o.recon.limiter = declib::SlopeLimiter::Superbee;
            else if (l == "barth_jespersen") o.recon.block_limiter = declib::BlockLimiter::BarthJespersen;
            else if (l == "venkatakrishnan") o.recon.block_limiter = declib::BlockLimiter::Venkatakrishnan;
            else if (l == "mlp") o.recon.block_limiter = declib::BlockLimiter::MultiDimensional;
            else throw std::invalid_argument("unknown slope limiter " + l);
        }
        else o.reconstruction = parts[0] == "mp5" ? Reconstruction::MP5 : Reconstruction::PPM;
        for (std::size_t i = first; i < parts.size(); ++i) {
            if (parts[i].rfind("alpha=", 0) == 0) o.recon.mp_alpha = std::stod(parts[i].substr(6));
            else if (parts[i].rfind("k=", 0) == 0) o.recon.venkatakrishnan_k = std::stod(parts[i].substr(2));
            else if (parts[i] == "bvd") o.recon.bvd = true;
            else if (parts[i].rfind("beta=", 0) == 0) o.recon.thinc_beta = std::stod(parts[i].substr(5));
            else throw std::invalid_argument("unknown limited reconstruction option " + parts[i]);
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
