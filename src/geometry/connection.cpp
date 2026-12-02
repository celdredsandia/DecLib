#include "declib/geometry/connection.hpp"

#include "declib/core/error.hpp"

namespace declib {

namespace {

// Identity transport: nothing is stored.
class IdentityTransport final : public TransportField {
public:
    IdentityTransport(CellSet cells, int rank) noexcept : cells_(cells), rank_(rank) {}

    [[nodiscard]] CellSet cells() const noexcept override { return cells_; }
    [[nodiscard]] int rank() const noexcept override { return rank_; }
    [[nodiscard]] bool is_identity() const noexcept override { return true; }
    [[nodiscard]] Vec local_vec() const noexcept override { return nullptr; }

private:
    CellSet cells_;
    int rank_;
};

} // namespace

std::shared_ptr<const TrivialConnection> TrivialConnection::create(Bundle bundle)
{
    if (bundle.kind() == BundleKind::Custom)
        throw TypeError("TrivialConnection: a custom bundle has no global frame; attach its own Connection");
    return std::shared_ptr<const TrivialConnection>(new TrivialConnection(bundle));
}

std::shared_ptr<const TransportField> TrivialConnection::transport(CellSet k_cells) const
{
    return std::make_shared<const IdentityTransport>(k_cells, bundle_.rank());
}

} // namespace declib
