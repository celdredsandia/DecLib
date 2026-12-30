// Internal: tables of the multi-dimensional block reconstructions of the
// extrusion interior product (ExtrusionStencil::Block).
//
// Around a cell C of some orientation, a block of level l is the (2l+1)^n
// cells of the same orientation at index offsets s_a - l .. s_a + l along
// every axis a (s the shift that keeps the block off the walls). The data
// are averages over unit intervals along the axes the cells extend along
// ("averaged" axes) and point values along the others. The candidate of
// level l is the polynomial of total degree 2l in the index coordinates
// around the centre of C that matches the datum of C exactly and the other
// cells in the least-squares sense (AxisFit). The matrices of the smoothness
// indicators of Zhu and Shu,
//
//   beta(p) = sum_{1 <= |alpha| <= 2l} int_{[-1/2, 1/2]^n} (D^alpha p)^2.
#pragma once

#include <vector>

#include "declib/core/types.hpp"

namespace declib::detail {

inline constexpr int ix_block_coef = 35; // coefficients of degree 4 in three dimensions

struct BlockTables {
    int n = 0;
    int L = 0;                         // widest level: 1 (3^n blocks) or 2 (5^n blocks)
    int ncoef[3] = {1, 0, 0};          // coefficients of the polynomial of level l (degree 2l)
    signed char exps[ix_block_coef][3] = {}; // the monomials, ordered by total degree
    std::vector<Scalar> indicator[3]; // of level l: the ncoef[l] x ncoef[l] matrix of beta, row by row
};

// The tables for dimension n up to level L.
BlockTables make_block_tables(int n, int L);

// The polynomials of degree <= 2L along one axis, orthonormal over the 2L + 1 cells at the offsets s - L .. s + L from
// the cell C (over their averages, or their values where not `averaged`). The least-squares polynomial of total degree
// 2L on a block is a sum of their products, so its coefficients are sums over the block that go axis by axis.
struct AxisFit {
    int L = 0;
    std::vector<Scalar> at;       // [i * (2L + 1) + q]: polynomial i on cell q
    std::vector<Scalar> centre;   // [i]: polynomial i on C
    std::vector<Scalar> monomial; // [m * (2L + 1) + i]: the coefficient of x^m in polynomial i, zero for m > i
};
AxisFit make_axis_fit(int L, int s, bool averaged);

} // namespace declib::detail
