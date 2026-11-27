// Forward pass of the conserved-variable subgrid momentum flux model
// (models/conserved/rvv_model.py, PredictKsg + PredictR) with Kokkos, on any backend.
//
// Input u0 (5, nz, ny, nx): rho, m_x, m_y, m_z, E.  The 20 network inputs are built here as in
// conserved.features (model_ops.hpp).  Two networks on the same inputs:
//   f network (ksg_weights.bin, <subgrid>/weights_ksg):  z_0 -> f = sigmoid(z_0), k_sg = f k_max
//   S network (weights.bin,     <subgrid>/weights_r):    z_1..z_5 -> A -> S = e^A / Tr e^A
// and R_ij = 2 rho k_sg S_ij.
//
// Test: loads data/r/{weights,ksg_weights,reference}.bin written by export_weights.py r and
// compares to the JAX output on a cached frame.  Build/run: ./build_and_run.sh
#include "model_ops.hpp"

static int run() {
    using namespace sn;
    const std::string dir = std::string(FP_DATA_DIR) + "r/";
    const char *rep = std::getenv("SN_REPEAT");  // timed repeats
    const int N_REPEAT = rep ? std::atoi(rep) : 20;
    Model ms = load_model(dir + "weights.bin"), mf = load_model(dir + "ksg_weights.bin");
    describe(ms);
    describe(mf);
    const int first = check_r(ms);
    check_ksg(mf);

    std::ifstream f(dir + "reference.bin", std::ios::binary);
    if (!f) throw std::runtime_error("cannot open reference.bin");
    std::vector<int32_t> dims;
    read_vec(f, dims, 3);
    const int nz = dims[0], ny = dims[1], nx = dims[2];
    const size_t ncell = (size_t)nz * ny * nx;
    std::vector<Real> u_h, z_ref, S_ref, f_ref, k_ref, R_ref;
    read_vec(f, u_h, N_U * ncell);
    read_vec(f, z_ref, 5 * ncell);
    read_vec(f, S_ref, 6 * ncell);
    read_vec(f, f_ref, ncell);
    read_vec(f, k_ref, ncell);
    read_vec(f, R_ref, 6 * ncell);

    Vec u = from_host("u0", u_h), feat("feat", N_FEAT * ncell);
    Work ws = make_work(ms, nz, ny, nx), wf = make_work(mf, nz, ny, nx);
    Vec zs("zs", (size_t)ms.n_out * ncell), z0("z0", ncell), fv("f", ncell), ksg("ksg", ncell);
    Vec S("S", 6 * ncell), R("R", 6 * ncell);
    auto pass = [&]() {
        features(u, feat, nz, ny, nx);
        forward(mf, feat, wf, z0);
        ksg_from_z(z0, u, fv, ksg, ncell);
        forward(ms, feat, ws, zs);
        shape_from_z(zs, S, ncell, first);
        Kokkos::parallel_for(
            "R", Kokkos::RangePolicy<>(0, ncell), KOKKOS_LAMBDA(const size_t i) {
                for (int c = 0; c < 6; ++c) R(c * ncell + i) = 2 * u(i) * ksg(i) * S(c * ncell + i);
            });
    };
    pass();
    Kokkos::fence();
    Kokkos::Timer timer;
    for (int r = 0; r < N_REPEAT; ++r) pass();
    Kokkos::fence();
    std::printf("grid %dx%dx%d: %.3f ms per forward pass of both networks (mean of %d)\n", nz, ny,
                nx, 1e3 * timer.seconds() / N_REPEAT, N_REPEAT);

    bool ok = true;
    std::vector<Real> zs_h = to_host(zs), z_h(zs_h.begin() + first * ncell, zs_h.end());
    compare(z_h, z_ref, "z1..z5", 1e-3, ok);
    compare(to_host(S), S_ref, "S", 1e-4, ok);
    // f and k_sg span decades: relative.  R relative to the largest |R| of its cell, since its
    // off-diagonal components pass through 0.
    auto rel = [&](const std::vector<Real> &a, const std::vector<Real> &b, const char *name) {
        double r = 0;
        for (size_t i = 0; i < a.size(); ++i) r = std::max(r, std::fabs((double)a[i] / b[i] - 1));
        std::printf("%-8s max |kokkos / jax - 1| = %.3e\n", name, r);
        if (!(r < 1e-3)) ok = false;
    };
    rel(to_host(fv), f_ref, "f");
    rel(to_host(ksg), k_ref, "k_sg");
    std::vector<Real> R_h = to_host(R);
    double r = 0;
    for (size_t i = 0; i < ncell; ++i) {
        double scale = 0;
        for (int c = 0; c < 3; ++c) scale = std::max(scale, (double)std::fabs(R_ref[c * ncell + i]));
        for (int c = 0; c < 6; ++c)
            r = std::max(r, std::fabs((double)R_h[c * ncell + i] - R_ref[c * ncell + i]) / scale);
    }
    std::printf("%-8s max |kokkos - jax| / max_i |R_ii| per cell = %.3e\n", "R", r);
    if (!(r < 1e-3)) ok = false;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char *argv[]) { return sn::main_wrapper(argc, argv, run); }
