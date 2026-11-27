// Forward pass of the conserved-variable subgrid energy flux model
// (models/conserved/Q_model.py, PredictQ) with Kokkos, on any backend.
//
// Input u0 (5, nz, ny, nx): rho, m_x, m_y, m_z, E.  The network inputs are built here as in
// Q_model.features (model_ops.hpp): the 20 of conserved.features and, for a model trained with
// them (24 inputs), ln k_max and grad ln k_max.  The network (or the magnitude and direction networks of
// one file) returns z = (z_m, a_x, a_y, a_z), then
//   q = rho k_max^{3/2} exp(z_m) a / |a|,   k_max = (E - m^2 / 2 rho) / rho   (q_vector).
//
// Test: loads data/q/{weights,reference}.bin written by export_weights.py q and compares to
// the JAX output on a cached frame.  Build/run: ./build_and_run.sh
#include "model_ops.hpp"

static int run() {
    using namespace sn;
    const std::string dir = std::string(FP_DATA_DIR) + "q/";
    const char *rep = std::getenv("SN_REPEAT");  // timed repeats
    const int N_REPEAT = rep ? std::atoi(rep) : 20;
    Model m = load_model(dir + "weights.bin");
    describe(m);
    const bool kmax = check_q(m);

    std::ifstream f(dir + "reference.bin", std::ios::binary);
    if (!f) throw std::runtime_error("cannot open reference.bin");
    std::vector<int32_t> dims;
    read_vec(f, dims, 3);
    const int nz = dims[0], ny = dims[1], nx = dims[2];
    const size_t ncell = (size_t)nz * ny * nx;
    std::vector<Real> u_h, z_ref, q_ref;
    read_vec(f, u_h, N_U * ncell);
    read_vec(f, z_ref, 4 * ncell);
    read_vec(f, q_ref, 3 * ncell);

    Vec u = from_host("u0", u_h), feat("feat", (size_t)m.n_in * ncell);
    Work work = make_work(m, nz, ny, nx);
    Vec z("z", 4 * ncell), q("q", 3 * ncell);
    auto pass = [&]() {
        features(u, feat, nz, ny, nx, kmax);
        forward(m, feat, work, z);
        q_from_z(z, u, q, ncell);
    };
    pass();
    Kokkos::fence();
    Kokkos::Timer timer;
    for (int r = 0; r < N_REPEAT; ++r) pass();
    Kokkos::fence();
    std::printf("grid %dx%dx%d: %.3f ms per forward pass (mean of %d)\n", nz, ny, nx,
                1e3 * timer.seconds() / N_REPEAT, N_REPEAT);

    // z absolutely; q relative to |q| of its cell (|q| spans ~8 decades, components pass
    // through 0)
    bool ok = true;
    compare(to_host(z), z_ref, "z", 1e-3, ok);
    std::vector<Real> q_h = to_host(q);
    double r = 0;
    for (size_t i = 0; i < ncell; ++i) {
        double mag = 0, d = 0;
        for (int c = 0; c < 3; ++c) {
            const double a = q_ref[c * ncell + i], b = q_h[c * ncell + i];
            mag += a * a;
            d += (a - b) * (a - b);
        }
        if (mag > 0) r = std::max(r, std::sqrt(d / mag));
    }
    std::printf("%-8s max |q_kokkos - q_jax| / |q_jax| per cell = %.3e\n", "q", r);
    if (!(r < 1e-3)) ok = false;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char *argv[]) { return sn::main_wrapper(argc, argv, run); }
