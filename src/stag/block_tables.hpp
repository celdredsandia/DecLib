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
// cells in the least-squares sense. These tables hold, for every averaged
// mask, level and shift, the matrix from the cell data to the coefficients,
// and the matrices of the smoothness indicators of Zhu and Shu,
//
//   beta(p) = sum_{1 <= |alpha| <= 2l} int_{[-1/2, 1/2]^n} (D^alpha p)^2.
#pragma once

#include <vector>

#include "declib/core/types.hpp"

namespace declib::detail {

// Cells of the widest plan: the central 5^3 block with the eight sector
// blocks shifted by +-2 along every axis (the 9^3 cube), from both sides of
// a face for a smooth upwind switch (9 x 9 x 10 = 810).
inline constexpr int ix_block_cells = 810;
inline constexpr int ix_block_coef = 35;   // coefficients of degree 4 in three dimensions
inline constexpr int ix_block_codes = 125; // shift codes: sum_a (s_a + 2) 5^a

struct BlockTables {
    int n = 0;
    int L = 0;                         // widest level: 1 (3^n blocks) or 2 (5^n blocks)
    int ncoef[3] = {1, 0, 0};          // coefficients of the polynomial of level l (degree 2l)
    int ncell[3] = {1, 0, 0};          // cells of the block of level l
    signed char exps[ix_block_coef][3] = {}; // the monomials, ordered by total degree
    // offsets[(mask * 3 + l) * ix_block_codes + code]: start in data of the
    // ncoef[l] x ncell[l] row-major map of level l, or -1. Cells are ordered
    // with axis 0 fastest over the offsets s_a - l .. s_a + l.
    std::vector<int> offsets;
    int h_off[3] = {-1, -1, -1};       // start in data of the ncoef[l] x ncoef[l] indicator matrix of level l
    std::vector<Scalar> data;
};

// Tables for dimension n up to level L, for the averaged masks with bit m of
// `masks` set; along periodic axes only the shift 0 is tabulated.
BlockTables make_block_tables(int n, int L, unsigned masks, const int* periodic);

// The code of the shift s (per axis, in -2..2).
inline int block_code(const int* s, int n)
{
    int code = 0, f = 1;
    for (int a = 0; a < n; ++a, f *= 5) code += (s[a] + 2) * f;
    return code;
}

} // namespace declib::detail
