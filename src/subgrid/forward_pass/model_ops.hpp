// Model-specific GPU pre- and post-processing around the stencil networks of stencil_net.hpp,
// for the conserved-variable models (models/conserved/).  Every model reads only the coarse
// conserved state u0 = (rho, m_x, m_y, m_z, E) (IDN, IM1..IM3, IEN), the passive scalar left out:
//   features:  the 20 network inputs of conserved.features from u0
//   ksg_from_z: f = sigmoid(z_0) and k_sg = f k_max, k_max = (E - m^2 / 2 rho) / rho
//              (ksg_model, PredictKsg)
//   cooling_inputs: the cooling model's inputs, the features, the gate and, for a model
//              trained with --ksg-model, log10 f and log10 (1 - f) of the k_sg network
//   shape_tensor, shape_from_z: the shape tensor S = e^A / Tr e^A of R from z_1..z_5
//              (rvv_tensor_model.shape_tensor) and the eigen-decomposition of A
//              (models/conserved/rvv_model.py, PredictR)
//   q_vector, q_from_z: the Galilean-invariant subgrid energy flux q from (z_m, a)
//              (models/conserved/Q_model.py, PredictQ)
#pragma once

#include "stencil_net.hpp"

namespace sn {

constexpr int N_U = 5;      // u0 channels: rho, m_x, m_y, m_z, E
constexpr int N_FEAT = 20;  // conserved.channels
constexpr int N_KSG_IN = 2;  // cooling_model.KSG_CHANNELS: log10 f, log10 (1 - f)
constexpr int N_COOL_IN = N_FEAT + 1;                 // features + gate
constexpr int N_COOL_IN_KSG = N_COOL_IN + N_KSG_IN;  // ... + the k_sg channels
constexpr int N_Q_IN = N_FEAT + 4;  // Q_model.channels: features + ln k_max, grad ln k_max

// The 20 network inputs of one cell, in the order of conserved.channels:
//   0 log10 rho, 1-3 m, 4 log10 E,
//   5-7 grad log10 rho, 8-10 grad log10 E (d/dx d/dy d/dz),
//   11-16 Sm_ij = (d_j m_i + d_i m_j) / 2 (xx yy zz xy xz yz), 17-19 curl m,
// gradients as central differences in units of a cell.
// u(c, a, s): channel c of u0 (rho, m_x, m_y, m_z, E) at the cell (s = 0) or at its neighbour
//             s = -1, +1 along axis a (0 = x, 1 = y, 2 = z); the caller applies the boundaries.
// put(c, v):  stores input c.
// Used by features() below and by AthenaK (subgrid_predict_ksg.cpp), so both see one formula.
template <class U, class Put>
KOKKOS_INLINE_FUNCTION void cell_features(const U &u, const Put &put) {
    // the state channel c of conserved.features: logs of rho and E
    auto q = [&](int c, int a, int s) -> Real {
        const Real v = u(c, a, s);
        return (c == 0 || c == 4) ? Kokkos::log10(v) : v;
    };
    auto d = [&](int c, int a) -> Real { return 0.5f * (q(c, a, 1) - q(c, a, -1)); };
    for (int c = 0; c < N_U; ++c) put(c, q(c, 0, 0));
    for (int a = 0; a < 3; ++a) {
        put(5 + a, d(0, a));
        put(8 + a, d(4, a));
    }
    Real dm[3][3];  // dm[i][j] = d_j m_i
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) dm[i][j] = d(1 + i, j);
    const int pi[6] = {0, 1, 2, 0, 0, 1}, pj[6] = {0, 1, 2, 1, 2, 2};
    for (int p = 0; p < 6; ++p) put(11 + p, 0.5f * (dm[pi[p]][pj[p]] + dm[pj[p]][pi[p]]));
    put(17, dm[2][1] - dm[1][2]);
    put(18, dm[0][2] - dm[2][0]);
    put(19, dm[1][0] - dm[0][1]);
}

// The 4 inputs the q model adds after the 20 features (Q_model.features), channels 20..23:
//   20 ln k_max, 21-23 grad ln k_max (d/dx d/dy d/dz, central differences in units of a cell),
// k_max = (E - m^2 / 2 rho) / rho of u0 at each cell (floored at 1e-30 before the log, as in
// training).  u and put as for cell_features, so the same boundaries apply.
// Used by features() below and by AthenaK (subgrid_net.cpp), so both see one formula.
template <class U, class Put>
KOKKOS_INLINE_FUNCTION void cell_kmax_features(const U &u, const Put &put) {
    auto ln_k = [&](int a, int s) -> Real {
        const Real rho = u(0, a, s), mx = u(1, a, s), my = u(2, a, s), mz = u(3, a, s);
        const Real k = (u(4, a, s) - 0.5f * (mx * mx + my * my + mz * mz) / rho) / rho;
        return Kokkos::log(Kokkos::fmax(k, Real(1e-30)));
    };
    put(N_FEAT, ln_k(0, 0));
    for (int a = 0; a < 3; ++a) put(N_FEAT + 1 + a, 0.5f * (ln_k(a, 1) - ln_k(a, -1)));
}

// u0 (5, nz, ny, nx) -> feat channels 0..19 of (n_chan, nz, ny, nx), n_chan >= 20 (cell_features)
// with the boundaries of stencil.pad: periodic in z and x, edge-copied in y (so a one-sided
// half difference at the y ends).  With kmax, also channels 20..23 (cell_kmax_features, the q
// model's inputs; n_chan >= 24).  Other channels >= 20 (the cooling model's gate) are left to
// the caller.
inline void features(const Vec &u, Vec &feat, int nz, int ny, int nx, bool kmax = false) {
    const size_t ncell = (size_t)nz * ny * nx;
    Kokkos::parallel_for(
        "features", Kokkos::RangePolicy<>(0, ncell), KOKKOS_LAMBDA(const size_t cell) {
            const int ix = cell % nx, iy = (cell / nx) % ny, iz = cell / ((size_t)nx * ny);
            auto u_at = [&](int c, int a, int s) -> Real {
                int x = ix, y = iy, z = iz;
                if (a == 0) x = (ix + s + nx) % nx;
                if (a == 1) y = Kokkos::clamp(iy + s, 0, ny - 1);
                if (a == 2) z = (iz + s + nz) % nz;
                return u((size_t)c * ncell + ((size_t)z * ny + y) * nx + x);
            };
            auto put = [&](int c, Real v) { feat((size_t)c * ncell + cell) = v; };
            cell_features(u_at, put);
            if (kmax) cell_kmax_features(u_at, put);
        });
}

// k_max = (E - m^2 / 2 rho) / rho, the unresolved energy per unit mass (conserved.k_max)
KOKKOS_INLINE_FUNCTION Real k_max(const Vec &u, size_t ncell, size_t i) {
    const Real rho = u(i), mx = u(ncell + i), my = u(2 * ncell + i), mz = u(3 * ncell + i),
               E = u(4 * ncell + i);
    return (E - 0.5f * (mx * mx + my * my + mz * mz) / rho) / rho;
}

// f = sigmoid(z_0) = k_sg / k_max and k_sg (ncell each) from the raw output z (>= ncell) and u0.
inline void ksg_from_z(const Vec &z, const Vec &u, Vec &f, Vec &ksg, size_t ncell) {
    Kokkos::parallel_for(
        "ksg", Kokkos::RangePolicy<>(0, ncell), KOKKOS_LAMBDA(const size_t i) {
            f(i) = sigmoid(z(i));
            ksg(i) = f(i) * k_max(u, ncell, i);
        });
}

// softplus(x) = ln(1 + e^x), without overflow for any x
KOKKOS_INLINE_FUNCTION Real softplus(Real x) {
    return Kokkos::fmax(x, Real(0)) + Kokkos::log1p(Kokkos::exp(-Kokkos::fabs(x)));
}

// The k_sg inputs of the cooling model (cooling_model.ksg_input) from the k_sg network's raw
// output z0 (ncell): log10 f into feat channel dst and log10 (1 - f) into dst + 1, f =
// sigmoid(z0), as -softplus(-z0) / ln 10 and -softplus(z0) / ln 10 (finite for any z0).
inline void ksg_channels(const Vec &z0, Vec &feat, int dst, size_t ncell) {
    Kokkos::parallel_for(
        "ksg_channels", Kokkos::RangePolicy<>(0, ncell), KOKKOS_LAMBDA(const size_t i) {
            const Real inv_ln10 = 0.43429448f, z = z0(i);
            feat((size_t)dst * ncell + i) = -softplus(-z) * inv_ln10;
            feat((size_t)(dst + 1) * ncell + i) = -softplus(z) * inv_ln10;
        });
}

// The shape tensor of R from the five raw outputs z_1..z_5 of one cell
// (rvv_tensor_model.shape_tensor):
//   A = sum_k z_k E^(k) (orthonormal symmetric traceless basis),  S = e^A / Tr e^A,
// S in PAIRS order (xx yy zz xy xz yz), with the eigen-decomposition A = V diag(l) V^T
// (column k of V the eigenvector of l[k]), stored by PredictR.  e^A is taken
// through the eigen-decomposition shifted by the largest eigenvalue, so it cannot overflow
// (the shift cancels in the ratio).  In float: double is 1/64 rate on consumer GPUs, and a
// symmetric 3x3 Jacobi solve converges to float precision anyway.
// Used by shape_from_z below and by AthenaK (subgrid_predict_r.cpp), so both see one formula.
KOKKOS_INLINE_FUNCTION void shape_tensor(const Real z[5], Real S[6], Real l[3],
                                         Real V[3][3]) {
    const Real r2 = 0.70710678f, r6 = 0.40824829f;
    // A = sum z_k E^(k), the basis of rvv_tensor_model.BASIS
    Real A[3][3] = {{r2 * z[0] + r6 * z[1], r2 * z[2], r2 * z[3]},
                    {r2 * z[2], -r2 * z[0] + r6 * z[1], r2 * z[4]},
                    {r2 * z[3], r2 * z[4], -2 * r6 * z[1]}};
    // symmetric eigen-decomposition by cyclic Jacobi: A = V diag(l) V^T
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) V[a][b] = (a == b) ? Real(1) : Real(0);
    const int P[3] = {0, 0, 1}, Q[3] = {1, 2, 2};
    for (int sweep = 0; sweep < 6; ++sweep) {
        for (int r = 0; r < 3; ++r) {
            const int p = P[r], q = Q[r];
            if (Kokkos::fabs(A[p][q]) < 1e-30f) continue;
            const Real th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
            const Real t = (th >= 0 ? Real(1) : Real(-1)) /
                           (Kokkos::fabs(th) + Kokkos::sqrt(th * th + 1));
            const Real c = 1 / Kokkos::sqrt(t * t + 1), s = t * c;
            for (int k = 0; k < 3; ++k) {  // A <- A J
                const Real akp = A[k][p], akq = A[k][q];
                A[k][p] = c * akp - s * akq;
                A[k][q] = s * akp + c * akq;
            }
            for (int k = 0; k < 3; ++k) {  // A <- J^T A
                const Real apk = A[p][k], aqk = A[q][k];
                A[p][k] = c * apk - s * aqk;
                A[q][k] = s * apk + c * aqk;
            }
            for (int k = 0; k < 3; ++k) {  // V <- V J
                const Real vkp = V[k][p], vkq = V[k][q];
                V[k][p] = c * vkp - s * vkq;
                V[k][q] = s * vkp + c * vkq;
            }
        }
    }
    l[0] = A[0][0], l[1] = A[1][1], l[2] = A[2][2];
    const Real lmax = Kokkos::fmax(l[0], Kokkos::fmax(l[1], l[2]));
    Real e[3], tr = 0;
    for (int k = 0; k < 3; ++k) { e[k] = Kokkos::exp(l[k] - lmax); tr += e[k]; }
    const int pi[6] = {0, 1, 2, 0, 0, 1}, pj[6] = {0, 1, 2, 1, 2, 2};
    for (int c = 0; c < 6; ++c) {
        Real s = 0;
        for (int k = 0; k < 3; ++k) s += V[pi[c]][k] * e[k] * V[pj[c]][k];
        S[c] = s / tr;
    }
}

// S (6, ncell) from the raw outputs z_1..z_5 in channels first..first+4 of z (first = 1 for a
// model whose channel 0 is z_0, 0 for the S network alone).
inline void shape_from_z(const Vec &z, Vec &S, size_t ncell, int first = 1) {
    Kokkos::parallel_for(
        "shape", Kokkos::RangePolicy<>(0, ncell), KOKKOS_LAMBDA(const size_t i) {
            Real zi[5], Si[6], l[3], V[3][3];
            for (int k = 0; k < 5; ++k) zi[k] = z((size_t)(first + k) * ncell + i);
            shape_tensor(zi, Si, l, V);
            for (int c = 0; c < 6; ++c) S(c * ncell + i) = Si[c];
        });
}

// Check that m is an R shape model: the 20 features in, z_1..z_5 out (the S network alone), or
// z_0..z_5 (f and S networks of one file, z_0 unused).  Returns the channel of z_1.
inline int check_r(const Model &m) {
    if (m.n_in != N_FEAT) throw std::runtime_error("R model must have 20 input channels");
    if (m.n_out != 5 && m.n_out != 6)
        throw std::runtime_error("R model must have 5 (z_1..z_5) or 6 (z_0..z_5) outputs");
    return m.n_out - 5;
}

// Copy channel src of x into channel dst of feat (the cooling model's gate: x = u0 + gate,
// channel 5, into feat channel 20).
inline void copy_channel(const Vec &x, int src, Vec &feat, int dst, size_t ncell) {
    Kokkos::parallel_for(
        "copy_channel", Kokkos::RangePolicy<>(0, ncell), KOKKOS_LAMBDA(const size_t i) {
            feat((size_t)dst * ncell + i) = x((size_t)src * ncell + i);
        });
}

// The cooling model's network inputs feat (N_COOL_IN or N_COOL_IN_KSG, ncell) from x = u0 plus
// the gate (6, ncell): the 20 features, the gate in channel 20 and, if ksg is given (a model
// trained with --ksg-model), the k_sg network ksg run on the same 20 features (its own
// workspace ksg_work, raw output z0 (ncell)) and its log10 f, log10 (1 - f) in channels 21, 22.
// The k_sg network reads only the first N_FEAT channels of feat (stencil_net pad), so it shares
// the buffer.  In AthenaK the gate is gate_forward's prediction (p > 0.5).
inline void cooling_inputs(const Vec &x, Vec &feat, int nz, int ny, int nx,
                           const Model *ksg = nullptr, Work *ksg_work = nullptr,
                           Vec *z0 = nullptr) {
    const size_t ncell = (size_t)nz * ny * nx;
    features(x, feat, nz, ny, nx);
    copy_channel(x, N_U, feat, N_FEAT, ncell);
    if (ksg) {
        forward(*ksg, feat, *ksg_work, *z0);
        ksg_channels(*z0, feat, N_COOL_IN, ncell);
    }
}

// Check that m is a cooling model and return whether it takes the k_sg channels.
inline bool cooling_takes_ksg(const Model &m) {
    if (m.n_in != N_COOL_IN && m.n_in != N_COOL_IN_KSG)
        throw std::runtime_error("cooling model has " + std::to_string(m.n_in) + " inputs, not " +
                                 std::to_string(N_COOL_IN) + " or " + std::to_string(N_COOL_IN_KSG));
    if (m.n_out != 1) throw std::runtime_error("cooling model must have n_out = 1");
    return m.n_in == N_COOL_IN_KSG;
}

// The Galilean-invariant subgrid energy flux q of one cell from the four raw outputs
// z = (z_m, a_x, a_y, a_z) of the q model (models/conserved/Q_model.py predict):
//   |q| = rho k_max^{3/2} exp(z_m),   q / |q| = a / |a|,
// rho and k_max = (E - m^2 / 2 rho) / rho of the same cell.  |a| is floored as in training
// (Q_model.direction), so a = 0 gives q = 0, not nan; k_max < 0 (a floored cell) gives q = 0.
// T is the precision of the result (AthenaK's Real; float in the standalone test); the
// direction is taken in float, as the network computes.
// Used by q_from_z below and by AthenaK (subgrid_predict_q.cpp), so both see one formula.
template <class T>
KOKKOS_INLINE_FUNCTION void q_vector(const Real z[4], T rho, T k_max, T q[3]) {
    const T k = Kokkos::fmax(k_max, T(0));
    const T mag = rho * k * Kokkos::sqrt(k) * Kokkos::exp(static_cast<T>(z[0]));
    const Real norm = Kokkos::fmax(Kokkos::sqrt(z[1] * z[1] + z[2] * z[2] + z[3] * z[3]),
                                   Real(1e-12));
    for (int c = 0; c < 3; ++c) q[c] = mag * static_cast<T>(z[1 + c] / norm);
}

// q (3, ncell) from the raw outputs z (4, ncell) and u0 (5, ncell).
inline void q_from_z(const Vec &z, const Vec &u, Vec &q, size_t ncell) {
    Kokkos::parallel_for(
        "q", Kokkos::RangePolicy<>(0, ncell), KOKKOS_LAMBDA(const size_t i) {
            Real zi[4], qi[3];
            for (int c = 0; c < 4; ++c) zi[c] = z((size_t)c * ncell + i);
            const Real rho = u(i), E = u(4 * ncell + i);
            Real m2 = 0;
            for (int c = 1; c <= 3; ++c) m2 += u(c * ncell + i) * u(c * ncell + i);
            q_vector(zi, rho, (E - 0.5f * m2 / rho) / rho, qi);
            for (int c = 0; c < 3; ++c) q((size_t)c * ncell + i) = qi[c];
        });
}

// Check that m is a q model: the 20 features (and, for a model trained with them, ln k_max and
// grad ln k_max: 24 inputs) in, (z_m, a_x, a_y, a_z) out (one network, or the magnitude network
// then the direction network of one file).  Returns whether it takes the k_max inputs.
inline bool check_q(const Model &m) {
    if (m.n_in != N_FEAT && m.n_in != N_Q_IN)
        throw std::runtime_error("q model must have 20 or 24 input channels");
    if (m.n_out != 4) throw std::runtime_error("q model must have 4 outputs (z_m, a_x, a_y, a_z)");
    return m.n_in == N_Q_IN;
}

// Check that m is a k_sg model (20 inputs, 1 output).
inline void check_ksg(const Model &m) {
    if (m.n_in != N_FEAT) throw std::runtime_error("k_sg model must have 20 input channels");
    if (m.n_out != 1) throw std::runtime_error("k_sg model must have n_out = 1");
}

}  // namespace sn
