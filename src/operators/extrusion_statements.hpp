// Internal: the frozen extrusion E(s, omega; w, beta[; rho]) of an interior
// product (InteriorProduct::frozen_extrusion()) and all its derivatives by
// its statements.
#pragma once

#include <array>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "declib/operators/interior_product.hpp"
#include "operators/exterior_channel.hpp"
#include "operators/own_statements.hpp"
#include "stag/interior.hpp"

namespace declib::detail {

// The scalar
//   Psi(y, w, beta; s, omega, rho) = <y, E(s, omega; w, beta; rho)>,
// E = i_w beta with the upwind side from s, the weights from omega and the
// carrier rho of a mixing ratio, is linear in y, w and beta. Every value,
// transpose and derivative of E is a gradient of a derivative of Psi: that
// in y is E, that in w and in beta its two transposes, and a derivative of
// any of them along a form in slot k is the gradient of the derivative of
// Psi along that form. Here each is the program of one step that the
// tangents and the gather-form adjoint of E's statements give
// (InteriorKernel::lower_passes(), ir/derivative.hpp), run by its generated
// kernels (OwnStatements). In the nonlinear slots the derivatives are those
// of the active branch, with the chain rule through an epsilon scaled by
// the domain mean of omega.
class ExtrusionStatements {
public:
    enum Slot : int { Y = 0, W = 1, Beta = 2, Side = 3, Weights = 4, Carrier = 5 };
    using Point = std::array<const Form*, 6>; // by slot; null where nothing reads it
    using Direction = std::pair<int, const Form*>; // the slot and the form

    // `carrier`: rho is an input (else the kernel's own carrier, if any, is
    // held). `faces`: the face values of the reference state that the kernel
    // reads, if any; omega and beta are then deviations from it, and E and
    // Psi are affine in beta.
    ExtrusionStatements(const InteriorProduct& ip, std::shared_ptr<const InteriorKernel> kernel, bool carrier,
                        IxLowerFaces faces);

    // Whether E has statements; `why` says why not.
    [[nodiscard]] bool lowers(std::string& why) const;

    // z = the gradient in slot `out` of the derivative of Psi at x along
    // the directions `along` (at most two, in any slots but `out` Y). A
    // direction in a slot that E is linear in takes that slot's place in x.
    void run(int out, Point x, const std::vector<Direction>& along, Form& z) const;
    // The matrix of the derivative of that gradient in slot `in`. Null when
    // its statements give none (GeneratedJacobian): a dense derivative, a
    // gather form that reaches too far.
    [[nodiscard]] Mat assemble(int out, int in, const Point& x, const std::vector<Direction>& along,
                               MatType type) const;
    // The pattern of assemble(out, in), for assembly by coloring where that is null (assemble_in_pattern()): Psi is
    // a sum over the rows of E, so the entries lie in that of (dE/d out)^T dE/d in. Null when `out` or `in` is Y,
    // or E's statements give no matrix in one of them. Of the statements' reads only, thus formed once.
    [[nodiscard]] std::shared_ptr<_p_Mat> pattern(int out, int in, const Point& x) const;
    // The matrix of what E takes at x from exterior values of beta that the rows S give from the cells of a form of
    // `from` in the boundary (ReadsExterior::exterior_matrix()).
    [[nodiscard]] Mat exterior_matrix(const Point& x, const StencilOp& S, const FormSpace& from, MatType type) const;
    // The statements of the gradient of Psi in slot `out` (0 to 2), for a
    // node whose inputs are the fields side, weights, the two linear slots
    // but `out` in the order Y last, and the carrier.
    bool lower(int out, ir::NodeBuilder& b) const;

private:
    using Key = std::pair<int, std::vector<int>>; // out, the slots of the directions
    struct Map {
        OwnStatements own;
        OwnStatements::MakeNode node;
    };
    Map& map(int out, const std::vector<int>& slots) const;
    // assemble(); `reversed` when it is asked for the transpose of another call's matrix.
    Mat matrix(int out, int in, Point x, const std::vector<Direction>& along, MatType type, bool reversed) const;
    // The inputs of the map's node at x.
    std::vector<const Form*> inputs(int out, const Point& x, const std::vector<Direction>& along) const;

    // The directions in the slots that E is linear in into x; the slots of the others.
    std::vector<int> place(Point& x, std::vector<Direction>& along) const;

    std::shared_ptr<const NaryOperator> value_; // E(s, omega, w, beta[, rho])
    bool carrier_, affine_;
    mutable std::map<Key, std::unique_ptr<Map>> maps_;
    mutable std::shared_ptr<const ExteriorMatrix> exterior_;
    mutable std::map<std::pair<int, int>, std::shared_ptr<_p_Mat>> patterns_; // by out, in
};

} // namespace declib::detail
