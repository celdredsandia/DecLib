// Energy-conserving advection of a scalar on the unit square.
//
// The velocity is the divergence-free flux X = d psi of a streamfunction.
// With K = i_X d and the mass matrix M (the Hodge star), the split form
//
//     q_t = -1/2 (K q - M^{-1} K^dagger M q)
//
// is skew in the energy inner product, so implicit midpoint conserves
// E = 1/2 <q, M q> to round-off. K^dagger is the exact pairing adjoint.
#include <cmath>
#include <cstdio>

#include <declib/declib.hpp>

using namespace declib;

int main(int argc, char** argv)
{
    if (PetscInitialize(&argc, &argv, nullptr, nullptr)) return 1;
    {
        auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, {.cells = {32, 32}});
        auto geom = stag::UniformGeometry<2>::create(topo, {.lengths = {1.0, 1.0}});
        auto M = DiscreteManifold::create(topo, geom);

        // Divergence-free flux from a streamfunction (a twisted 0-form).
        auto P = M->space(0, Orientation::Twisted);
        Form psi = P->from_function([](auto x, auto v) {
            v[0] = std::sin(2 * M_PI * x[0]) * std::sin(2 * M_PI * x[1]) / (2 * M_PI);
        });
        OpPtr dP = ExteriorDerivative::create(P);
        Form X = (*dP)(psi);

        // The skew advection operator on straight 0-forms.
        auto V = M->space(0, Orientation::Straight);
        OpPtr d = ExteriorDerivative::create(V);
        auto ip = InteriorProduct::create(X.space_ptr(), d->range(), ExtrusionScheme::centered());
        OpPtr K = ip->fix_left(X) * d;
        OpPtr Mass = mass(V);
        OpPtr A = 0.5 * (K - inverse(Mass) * K->pairing_adjoint() * Mass);

        // Implicit midpoint.
        const Real dt = 0.01;
        OpPtr I = identity(V);
        OpPtr step = inverse(I + (0.5 * dt) * A, {.rtol = 1e-14});
        OpPtr rhs = I - (0.5 * dt) * A;

        Form q = V->from_function([](auto x, auto v) {
            v[0] = std::exp(-((x[0] - 0.3) * (x[0] - 0.3) + (x[1] - 0.5) * (x[1] - 0.5)) / 0.01);
        });
        auto energy = [&](const Form& f) { return 0.5 * (*TopologicalPairing::create(V))(f, (*Mass)(f)); };
        const Real e0 = energy(q);
        for (int n = 0; n < 50; ++n) step->apply((*rhs)(q), q);
        const Real drift = std::abs(energy(q) - e0) / e0;
        PetscPrintf(PETSC_COMM_WORLD, "relative energy change after 50 steps: %.2e\n", drift);
        if (drift > 1e-11) {
            PetscPrintf(PETSC_COMM_WORLD, "energy not conserved\n");
            PetscFinalize();
            return 1;
        }
    }
    PetscFinalize();
    return 0;
}
