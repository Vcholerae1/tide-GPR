/*
 * Maxwell wave equation propagator (CUDA implementation)
 *
 * This file contains the CUDA implementation of the 2D TM Maxwell equations
 * propagator with complete Adjoint State Method (ASM) support for gradient
 * computation.
 *
 * TM mode fields: Ey (electric), Hx, Hz (magnetic)
 *
 * Coefficient-gradient imaging for Maxwell TM equations:
 * ======================================================
 * Forward equations (discrete):
 *   E_y^{n+1} = C_a * E_y^n + C_b * (D_x[H_z] - D_z[H_x])
 *   H_x^{n+1/2} = H_x^{n-1/2} - C_q * D_z^h[E_y]
 *   H_z^{n+1/2} = H_z^{n-1/2} + C_q * D_x^h[E_y]
 *
 * Backward propagation applies the exact discrete transpose in reverse phase
 * order and images stored forward fields against lambda_Ey.
 *
 * Model gradients:
 *   ∂J/∂C_a = Σ_n E_y^n * λ_Ey^{n+1}
 *   ∂J/∂C_b = Σ_n curl_H^n * λ_Ey^{n+1}
 *
 * Gradient accumulation strategy:
 *   - Use per-shot gradient arrays (grad_ca_shot, grad_cb_shot)
 *   - Each shot writes to its own memory region (no race condition)
 *   - Use combine_grad kernel to sum across shots at the end
 */

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cuda_bf16.h>
#include <math.h>
#include <stdio.h>
#include <type_traits>
#include "common_gpu.h"
#include "storage_utils.h"
#include "native/native_abi.h"

#ifndef TIDE_DEVICE
#define TIDE_DEVICE cuda
#endif

// CPU storage pipelining: Number of ping-pong buffers for async D2H/H2D copies
// Increasing this reduces synchronization stalls between compute and copy
#ifndef NUM_BUFFERS
#define NUM_BUFFERS 3
#endif

#define CAT_I(name, accuracy, dtype, device)                                   \
  maxwell_tm_##accuracy##_##dtype##_##name##_##device
#define CAT(name, accuracy, dtype, device) CAT_I(name, accuracy, dtype, device)
#define FUNC(name) CAT(name, TIDE_STENCIL, TIDE_DTYPE, TIDE_DEVICE)

#include "maxwell_tm_core.cuh"

namespace {

template <typename T>
TIDE_HOST_DEVICE T tide_max(T a, T b) {
  return a > b ? a : b;
}

template <typename T>
TIDE_HOST_DEVICE T tide_min(T a, T b) {
  return a < b ? a : b;
}

struct TMDeviceConfig {
  double rdy;
  double rdx;
  int64_t n_shots;
  int64_t ny;
  int64_t nx;
  int64_t shot_numel;
  int64_t n_sources_per_shot;
  int64_t n_receivers_per_shot;
  int64_t pml_y0;
  int64_t pml_y1;
  int64_t pml_x0;
  int64_t pml_x1;
  bool ca_batched;
  bool cb_batched;
  bool cq_batched;
};

// Add source to field
template <typename T>
__global__ void add_sources_ey(T *__restrict const ey,
                               T const *__restrict const f,
                               int64_t const *__restrict const sources_i,
                               TMDeviceConfig const config) {
  int64_t source_idx =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t shot_idx =
      (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  if (source_idx < config.n_sources_per_shot &&
      shot_idx < config.n_shots) {
    int64_t k = shot_idx * config.n_sources_per_shot + source_idx;
    int64_t const src = sources_i[k];
    if (0 <= src) {
      ey[shot_idx * config.shot_numel + src] += f[k];
    }
  }
}

// Add adjoint source at receiver locations (for backward pass)
template <typename T>
__global__ void
add_adjoint_sources_ey(T *__restrict const ey,
                       T const *__restrict const f,
                       int64_t const *__restrict const receivers_i,
                       TMDeviceConfig const config) {
  int64_t receiver_idx =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t shot_idx =
      (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  if (receiver_idx < config.n_receivers_per_shot &&
      shot_idx < config.n_shots) {
    int64_t k = shot_idx * config.n_receivers_per_shot + receiver_idx;
    int64_t const rec = receivers_i[k];
    if (0 <= rec) {
      ey[shot_idx * config.shot_numel + rec] += f[k];
    }
  }
}

// Record field at receiver locations
template <typename T>
__global__ void record_receivers_ey(
    T *__restrict const r, T const *__restrict const ey,
    int64_t const *__restrict receivers_i, TMDeviceConfig const config) {
  int64_t receiver_idx =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t shot_idx =
      (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  if (receiver_idx < config.n_receivers_per_shot &&
      shot_idx < config.n_shots) {
    int64_t k = shot_idx * config.n_receivers_per_shot + receiver_idx;
    int64_t const rec = receivers_i[k];
    if (0 <= rec) {
      r[k] = ey[shot_idx * config.shot_numel + rec];
    }
  }
}

// Record adjoint field at source locations (for backward pass - source
// gradient)
template <typename T>
__global__ void
record_adjoint_at_sources(T *__restrict const grad_f,
                          T const *__restrict const lambda_ey,
                          int64_t const *__restrict sources_i,
                          TMDeviceConfig const config) {
  int64_t source_idx =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t shot_idx =
      (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  if (source_idx < config.n_sources_per_shot &&
      shot_idx < config.n_shots) {
    int64_t k = shot_idx * config.n_sources_per_shot + source_idx;
    int64_t const src = sources_i[k];
    if (0 <= src) {
      grad_f[k] = lambda_ey[shot_idx * config.shot_numel + src];
    }
  }
}

} // namespace

#undef FUNC
#define FUNC(name) CAT(name, TIDE_STENCIL, TIDE_DTYPE, cuda)

#include "maxwell_tm_cuda_instantiations.inc"
