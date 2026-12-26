// Internal: a sparse matrix between two DMStag layouts written as stencil rows
// (plan plans/TODO-stencil-dsl.md, step 4d): the TRiSK operators R, W and Phi
// are assembled on the host, and their rows become statements with the
// weights as hoisted coefficients.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <petscdm.h>
#include <petscmat.h>

#include "ir/program.hpp"

namespace declib::ir {

class NodeBuilder;

// The rows of a matrix A from the values of `col_dm` to those of `row_dm`
// (DMStags of the same grid):
//
//   y[s, c](p) = sum_t w_t(p) x[s_t, c_t](p + o_t),
//
// one row per stratum s and component c of `row_dm`, its terms the distinct
// (s_t, c_t, o_t) of the entries of A in those rows on every rank, with o_t
// the offset of the column from the row (the nearest copy in the ghosted
// local layout, so periodic columns are unwrapped). A weight that is the same
// at every row of the stratum on every rank is a constant; the others are
// read from a coefficient field (a ghosted local vector on a DMStag with one
// component per such term), whose ghost values the gather-form adjoints read.
// Terms whose column may lie beyond a wall are guarded.
class MatrixStencil {
public:
    struct Term {
        unsigned stratum = 0; // of the column
        int component = 0;
        Offset offset{0, 0, 0};
        Scalar constant = 0; // the weight, when slot < 0
        int slot = -1;       // its component in the coefficient field, or -1
        // The column is, at some rows, a cell outside the domain whose
        // natural boundary data the row reads: the term is read unguarded
        // (beyond a wall the read gives the data the form stores there).
        bool data = false;
    };
    struct Row {
        unsigned stratum = 0;
        int component = 0;
        std::vector<Term> terms;
    };

    // Null when a column lies beyond the ghost layers of its row, or the DMs
    // are not DMStags of dimension `dim`. Collective on the matrix.
    static std::shared_ptr<const MatrixStencil> create(Mat A, DM row_dm, DM col_dm, int dim, std::string what);

    // An entry whose column is a cell outside the domain (natural boundary
    // data at a wall): the global index of its row in row_dm (owned by any
    // rank) and the local index of the column in this rank's ghosted layout
    // of col_dm.
    struct OutsideEntry {
        PetscInt row = 0;
        int column = 0;
        Scalar weight = 0;
    };
    // The rows of A plus the entries `outside` (each sent to the rank that
    // owns its row), whose terms read natural data (Term::data). Null as
    // create(). Collective.
    static std::shared_ptr<const MatrixStencil> create(Mat A, DM row_dm, DM col_dm, int dim, std::string what,
                                                       const std::vector<OutsideEntry>& outside);

    // A row given by its owned position and its entries as local indices of
    // the columns' ghosted layout (cells outside the domain included: their
    // terms read the natural data there).
    struct LocalEntry {
        int column = 0; // local index in the ghosted layout of col_dm
        Scalar weight = 0;
    };
    struct LocalRow {
        int element[3] = {0, 0, 0};
        unsigned stratum = 0;
        int component = 0;
        std::vector<LocalEntry> entries;
    };
    // The same from rows built on the host (owned rows of `row_dm`, any
    // subset; rows not given have no terms). Null as create(). Collective.
    static std::shared_ptr<const MatrixStencil> create_local(const std::vector<LocalRow>& rows, DM row_dm, DM col_dm,
                                                             int dim, std::string what);

    // The weight of the term of row r at (stratum, component, offset) of the
    // columns, or the constant 0 when the row has no such term.
    [[nodiscard]] Ref weight_at(Program& p, const Row& r, unsigned stratum, int component, const Offset& o) const;
    // The row of (stratum, component), or null.
    [[nodiscard]] const Row* row(unsigned stratum, int component) const;
    ~MatrixStencil();
    MatrixStencil(const MatrixStencil&) = delete;
    MatrixStencil& operator=(const MatrixStencil&) = delete;

    [[nodiscard]] const std::vector<Row>& rows() const noexcept { return rows_; }

    // The weight of term t of a row as an expression (a constant or a read of
    // the coefficient field at the row).
    [[nodiscard]] Ref weight(Program& p, const Row& r, const Term& t) const;

    // sum_t w_t value(t) over the terms of row r, each term guarded by the
    // column of `guard_field` (a field on the grid of the columns) when its
    // offset is not zero and it reads no natural data (Term::data); -1 when
    // the row has no terms.
    [[nodiscard]] Ref sum(Program& p, const Row& r, int guard_field,
                          const std::function<Ref(const Term&)>& value) const;

    // The linear map: output = A input0. False when the builder's fields do
    // not fit.
    [[nodiscard]] bool lower(NodeBuilder& b) const;
    // The same with the result of create(): refuses, with the reason, when it is null.
    [[nodiscard]] static bool lower(const std::shared_ptr<const MatrixStencil>& rows, NodeBuilder& b);

private:
    MatrixStencil() = default;
    struct Built;
    static std::shared_ptr<const MatrixStencil> build(Built& b, DM row_dm, int dim, MPI_Comm comm, std::string what);
    std::vector<Row> rows_;
    std::string what_;
    // The coefficient fields: ghosted local vectors, at most `per_field`
    // components each (slot s is component s % per_field of field s / per_field).
    static constexpr int per_field = 8;
    std::vector<DM> coef_dm_;
    std::vector<Vec> coef_;
};

} // namespace declib::ir
