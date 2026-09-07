#undef DIFFY1
#undef DIFFX1
#undef DIFFYH1
#undef DIFFXH1
#undef DIFFY1_ADJ
#undef DIFFX1_ADJ
#undef DIFFYH1_ADJ
#undef DIFFXH1_ADJ

#ifdef STAGGERED_GRID_H
#undef STAGGERED_GRID_H
#endif
#include <vector>
#include "staggered_grid.h"

namespace FUNC(Inst) {
using tide_field_t = TIDE_DTYPE;
using tide_scalar_t = tide_field_t;
constexpr bool kFieldIsHalf = false;
constexpr int kFdPad = ::tide::StencilTraits<TIDE_STENCIL>::FD_PAD;
constexpr TIDE_DTYPE kEp0 = (TIDE_DTYPE)8.8541878128e-12;
constexpr TIDE_DTYPE kMu0 = (TIDE_DTYPE)1.2566370614359173e-6;
#ifndef TIDE_TM_BLOCK_X
#define TIDE_TM_BLOCK_X 32
#endif
#ifndef TIDE_TM_BLOCK_Y
#define TIDE_TM_BLOCK_Y 8
#endif

namespace {

static inline cudaStream_t resolve_cuda_stream(void *const stream_handle) {
  return stream_handle != nullptr ? reinterpret_cast<cudaStream_t>(stream_handle)
                                  : static_cast<cudaStream_t>(0);
}

__device__ __forceinline__ TIDE_DTYPE step_ratio_to_field(
    int64_t const step_ratio_val) {
  return static_cast<TIDE_DTYPE>(static_cast<tide_scalar_t>(step_ratio_val));
}

__device__ __forceinline__ TIDE_DTYPE ldg_coeff(
    TIDE_DTYPE const *__restrict const coeff, bool const coeff_batched,
    int64_t const shot_index, int64_t const grid_index) {
  return __ldg(coeff + (coeff_batched ? shot_index : grid_index));
}

static inline bool read_env_flag(char const *name) {
  char const *value = std::getenv(name);
  return value != nullptr && value[0] != '\0' && value[0] != '0';
}

struct BoundaryLaunchLayout {
  int64_t domain_x_begin;
  int64_t domain_x_end;
  int64_t domain_y_begin;
  int64_t domain_y_end;
  int64_t interior_x_begin;
  int64_t interior_x_end;
  int64_t interior_y_begin;
  int64_t interior_y_end;
  int64_t domain_width;
  int64_t top_count;
  int64_t bottom_count;
  int64_t left_count;
  int64_t right_count;
  int64_t left_width;
  int64_t right_width;
  int64_t total_count;
};

__host__ __forceinline__ BoundaryLaunchLayout make_boundary_launch_layout(
    int64_t const domain_y_begin, int64_t const domain_y_end,
    int64_t const domain_x_begin, int64_t const domain_x_end,
    int64_t interior_y_begin, int64_t interior_y_end,
    int64_t interior_x_begin, int64_t interior_x_end,
    bool const has_interior) {
  BoundaryLaunchLayout layout{};
  layout.domain_x_begin = domain_x_begin;
  layout.domain_x_end = domain_x_end;
  layout.domain_y_begin = domain_y_begin;
  layout.domain_y_end = domain_y_end;
  layout.domain_width = domain_x_end - domain_x_begin;

  if (layout.domain_width <= 0 || domain_y_end <= domain_y_begin) {
    return layout;
  }

  if (!has_interior) {
    layout.interior_x_begin = domain_x_begin;
    layout.interior_x_end = domain_x_begin;
    layout.interior_y_begin = domain_y_end;
    layout.interior_y_end = domain_y_end;
    layout.top_count = (domain_y_end - domain_y_begin) * layout.domain_width;
    layout.total_count = layout.top_count;
    return layout;
  }

  interior_x_begin = tide_max<int64_t>(interior_x_begin, domain_x_begin);
  interior_x_end = tide_min<int64_t>(interior_x_end, domain_x_end);
  interior_y_begin = tide_max<int64_t>(interior_y_begin, domain_y_begin);
  interior_y_end = tide_min<int64_t>(interior_y_end, domain_y_end);
  interior_x_end = tide_max<int64_t>(interior_x_end, interior_x_begin);
  interior_y_end = tide_max<int64_t>(interior_y_end, interior_y_begin);

  layout.interior_x_begin = interior_x_begin;
  layout.interior_x_end = interior_x_end;
  layout.interior_y_begin = interior_y_begin;
  layout.interior_y_end = interior_y_end;

  int64_t const top_rows = interior_y_begin - domain_y_begin;
  int64_t const bottom_rows = domain_y_end - interior_y_end;
  int64_t const mid_rows = interior_y_end - interior_y_begin;
  layout.left_width = interior_x_begin - domain_x_begin;
  layout.right_width = domain_x_end - interior_x_end;
  layout.top_count = top_rows * layout.domain_width;
  layout.bottom_count = bottom_rows * layout.domain_width;
  layout.left_count = mid_rows * layout.left_width;
  layout.right_count = mid_rows * layout.right_width;
  layout.total_count =
      layout.top_count + layout.bottom_count + layout.left_count +
      layout.right_count;
  return layout;
}

__device__ __forceinline__ bool decode_boundary_point(
    BoundaryLaunchLayout const &layout, int64_t boundary_index, int64_t &y,
    int64_t &x) {
  if (boundary_index < 0 || boundary_index >= layout.total_count ||
      layout.domain_width <= 0) {
    return false;
  }

  int64_t idx = boundary_index;
  if (idx < layout.top_count) {
    y = layout.domain_y_begin + idx / layout.domain_width;
    x = layout.domain_x_begin + idx % layout.domain_width;
    return true;
  }
  idx -= layout.top_count;

  if (idx < layout.bottom_count) {
    y = layout.interior_y_end + idx / layout.domain_width;
    x = layout.domain_x_begin + idx % layout.domain_width;
    return true;
  }
  idx -= layout.bottom_count;

  if (layout.left_width > 0 && idx < layout.left_count) {
    y = layout.interior_y_begin + idx / layout.left_width;
    x = layout.domain_x_begin + idx % layout.left_width;
    return true;
  }
  idx -= layout.left_count;

  if (layout.right_width > 0 && idx < layout.right_count) {
    y = layout.interior_y_begin + idx / layout.right_width;
    x = layout.interior_x_end + idx % layout.right_width;
    return true;
  }
  return false;
}

static inline TMDeviceConfig make_tm_device_config(
    tide_scalar_t const rdy_h, tide_scalar_t const rdx_h,
    int64_t const n_shots_h, int64_t const ny_h, int64_t const nx_h,
    int64_t const shot_numel_h, int64_t const n_sources_per_shot_h,
    int64_t const n_receivers_per_shot_h, int64_t const pml_y0_h,
    int64_t const pml_x0_h, int64_t const pml_y1_h,
    int64_t const pml_x1_h, bool const ca_batched_h,
    bool const cb_batched_h, bool const cq_batched_h) {
  TMDeviceConfig config{};
  config.rdy = static_cast<double>(rdy_h);
  config.rdx = static_cast<double>(rdx_h);
  config.n_shots = n_shots_h;
  config.ny = ny_h;
  config.nx = nx_h;
  config.shot_numel = shot_numel_h;
  config.n_sources_per_shot = n_sources_per_shot_h;
  config.n_receivers_per_shot = n_receivers_per_shot_h;
  config.pml_y0 = pml_y0_h;
  config.pml_y1 = pml_y1_h;
  config.pml_x0 = pml_x0_h;
  config.pml_x1 = pml_x1_h;
  config.ca_batched = ca_batched_h;
  config.cb_batched = cb_batched_h;
  config.cq_batched = cq_batched_h;
  return config;
}
#define TM_BIND_DEVICE_SHAPE()                                                \
  int64_t const n_shots = config.n_shots;                                    \
  int64_t const ny = config.ny;                                              \
  int64_t const nx = config.nx;                                              \
  int64_t const shot_numel = config.shot_numel

#define TM_BIND_DEVICE_GRID()                                                 \
  TM_BIND_DEVICE_SHAPE();                                                     \
  double const rdy = config.rdy;                                              \
  double const rdx = config.rdx;                                              \
  int64_t const pml_y0 = config.pml_y0;                                      \
  int64_t const pml_y1 = config.pml_y1;                                      \
  int64_t const pml_x0 = config.pml_x0;                                      \
  int64_t const pml_x1 = config.pml_x1;                                      \
  bool const ca_batched = config.ca_batched;                                 \
  bool const cb_batched = config.cb_batched;                                 \
  bool const cq_batched = config.cq_batched


struct TMForwardLaunchConfig {
  dim3 dimBlock;
  dim3 dimGrid;
  dim3 dimBlockSources;
  dim3 dimGridSources;
  dim3 dimBlockReceivers;
  dim3 dimGridReceivers;
};

static inline unsigned int to_dim_u32(int64_t value) {
  return static_cast<unsigned int>(value > 0 ? value : 1);
}

static inline TMForwardLaunchConfig make_tm_forward_launch_config(
    int64_t const n_shots_h, int64_t const ny_h, int64_t const nx_h,
    int64_t const n_sources_per_shot_h, int64_t const n_receivers_per_shot_h) {
  TMForwardLaunchConfig cfg{};
  cfg.dimBlock = dim3(TIDE_TM_BLOCK_X, TIDE_TM_BLOCK_Y, 1);

  int64_t const gridx =
      (nx_h - 2 * kFdPad + 2 + cfg.dimBlock.x - 1) / cfg.dimBlock.x;
  int64_t const gridy =
      (ny_h - 2 * kFdPad + 2 + cfg.dimBlock.y - 1) / cfg.dimBlock.y;
  cfg.dimGrid =
      dim3(to_dim_u32(gridx), to_dim_u32(gridy), to_dim_u32(n_shots_h));

  cfg.dimBlockSources = dim3(32, 1, 1);
  cfg.dimGridSources =
      dim3(to_dim_u32((n_sources_per_shot_h + cfg.dimBlockSources.x - 1) /
                      cfg.dimBlockSources.x),
           to_dim_u32(n_shots_h), 1);

  cfg.dimBlockReceivers = dim3(32, 1, 1);
  cfg.dimGridReceivers =
      dim3(to_dim_u32((n_receivers_per_shot_h + cfg.dimBlockReceivers.x - 1) /
                      cfg.dimBlockReceivers.x),
           to_dim_u32(n_shots_h), 1);
  return cfg;
}

static inline size_t storage_offset_bytes(
    int64_t const step_idx, size_t const bytes_per_step_store) {
  return (size_t)step_idx * bytes_per_step_store;
}


// Forward kernel: Update H fields (Hx and Hz) using unsplit path.
__global__ __launch_bounds__(256) void forward_kernel_h(
    TIDE_DTYPE const *__restrict const cq,
    TIDE_DTYPE const *__restrict const ey, TIDE_DTYPE *__restrict const hx,
    TIDE_DTYPE *__restrict const hz, TIDE_DTYPE *__restrict const m_ey_x,
    TIDE_DTYPE *__restrict const m_ey_z, TIDE_DTYPE const *__restrict const ay,
    TIDE_DTYPE const *__restrict const ayh,
    TIDE_DTYPE const *__restrict const ax,
    TIDE_DTYPE const *__restrict const axh,
    TIDE_DTYPE const *__restrict const by,
    TIDE_DTYPE const *__restrict const byh,
    TIDE_DTYPE const *__restrict const bx,
    TIDE_DTYPE const *__restrict const bxh,
    TIDE_DTYPE const *__restrict const ky,
    TIDE_DTYPE const *__restrict const kyh,
    TIDE_DTYPE const *__restrict const kx,
    TIDE_DTYPE const *__restrict const kxh, TMDeviceConfig const config) {
  TM_BIND_DEVICE_GRID();
  int64_t x = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y = (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,   ax,    axh,        by,     byh,    bx,
      bxh,     ky,    kyh,   kx,         kxh,    static_cast<TIDE_DTYPE>(rdy),
      static_cast<TIDE_DTYPE>(rdx),
      n_shots, ny,    nx,    shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  false, false, cq_batched};
  ::tide::forward_kernel_h_core<TIDE_DTYPE, TIDE_STENCIL>(
      params, cq, ey, hx, hz, m_ey_x, m_ey_z, y, x, shot_idx);
}

// Forward kernel: Update E field (Ey) using unsplit path.
__global__ __launch_bounds__(256) void forward_kernel_e(
    TIDE_DTYPE const *__restrict const ca,
    TIDE_DTYPE const *__restrict const cb,
    TIDE_DTYPE const *__restrict const hx,
    TIDE_DTYPE const *__restrict const hz, TIDE_DTYPE *__restrict const ey,
    TIDE_DTYPE *__restrict const m_hx_z, TIDE_DTYPE *__restrict const m_hz_x,
    TIDE_DTYPE const *__restrict const ay,
    TIDE_DTYPE const *__restrict const ayh,
    TIDE_DTYPE const *__restrict const ax,
    TIDE_DTYPE const *__restrict const axh,
    TIDE_DTYPE const *__restrict const by,
    TIDE_DTYPE const *__restrict const byh,
    TIDE_DTYPE const *__restrict const bx,
    TIDE_DTYPE const *__restrict const bxh,
    TIDE_DTYPE const *__restrict const ky,
    TIDE_DTYPE const *__restrict const kyh,
    TIDE_DTYPE const *__restrict const kx,
    TIDE_DTYPE const *__restrict const kxh, TMDeviceConfig const config) {
  TM_BIND_DEVICE_GRID();
  int64_t x = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y = (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,
      static_cast<TIDE_DTYPE>(rdy), static_cast<TIDE_DTYPE>(rdx),
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  ca_batched, cb_batched, false};
  ::tide::forward_kernel_e_core<TIDE_DTYPE, TIDE_STENCIL>(
      params, ca, cb, hx, hz, ey, m_hx_z, m_hz_x, y, x, shot_idx);
}

__global__ __launch_bounds__(256) void forward_kernel_e_debye(
    TIDE_DTYPE const *__restrict const ca,
    TIDE_DTYPE const *__restrict const cb,
    TIDE_DTYPE const *__restrict const hx,
    TIDE_DTYPE const *__restrict const hz, TIDE_DTYPE *__restrict const ey,
    TIDE_DTYPE *__restrict const m_hx_z, TIDE_DTYPE *__restrict const m_hz_x,
    TIDE_DTYPE *__restrict const ey_prev,
    TIDE_DTYPE const *__restrict const debye_cp,
    TIDE_DTYPE *__restrict const polarization, int64_t const n_poles_h,
    TIDE_DTYPE const *__restrict const ay,
    TIDE_DTYPE const *__restrict const ayh,
    TIDE_DTYPE const *__restrict const ax,
    TIDE_DTYPE const *__restrict const axh,
    TIDE_DTYPE const *__restrict const by,
    TIDE_DTYPE const *__restrict const byh,
    TIDE_DTYPE const *__restrict const bx,
    TIDE_DTYPE const *__restrict const bxh,
    TIDE_DTYPE const *__restrict const ky,
    TIDE_DTYPE const *__restrict const kyh,
    TIDE_DTYPE const *__restrict const kx,
    TIDE_DTYPE const *__restrict const kxh, TMDeviceConfig const config) {
  TM_BIND_DEVICE_GRID();
  int64_t x = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y = (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  int const FD_PAD = ::tide::StencilTraits<TIDE_STENCIL>::FD_PAD;
  if (y < FD_PAD || x < FD_PAD || y >= ny - FD_PAD + 1 || x >= nx - FD_PAD + 1 ||
      shot_idx >= n_shots) {
    return;
  }
  int64_t const j = y * nx + x;
  int64_t const i = shot_idx * shot_numel + j;
  ey_prev[i] = ey[i];

  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,
      static_cast<TIDE_DTYPE>(rdy), static_cast<TIDE_DTYPE>(rdx),
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  ca_batched, cb_batched, false};
  ::tide::forward_kernel_e_core<TIDE_DTYPE, TIDE_STENCIL>(
      params, ca, cb, hx, hz, ey, m_hx_z, m_hz_x, y, x, shot_idx);

  TIDE_DTYPE pol_term = 0;
  for (int64_t pole = 0; pole < n_poles_h; ++pole) {
    int64_t const coeff_idx = pole * shot_numel + j;
    int64_t const pol_idx = (shot_idx * n_poles_h + pole) * shot_numel + j;
    pol_term += debye_cp[coeff_idx] * polarization[pol_idx];
  }
  ey[i] += pol_term;
}

__global__ __launch_bounds__(256) void update_polarization_debye(
    TIDE_DTYPE const *__restrict const ey_prev,
    TIDE_DTYPE const *__restrict const ey,
    TIDE_DTYPE const *__restrict const debye_a,
    TIDE_DTYPE const *__restrict const debye_b,
    TIDE_DTYPE *__restrict const polarization, int64_t const n_poles_h,
    TMDeviceConfig const config) {
  TM_BIND_DEVICE_SHAPE();
  int64_t x = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y = (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  if (x >= nx || y >= ny || shot_idx >= n_shots) {
    return;
  }
  int64_t const j = y * nx + x;
  int64_t const field_idx = shot_idx * shot_numel + j;
  TIDE_DTYPE const e_sum = ey[field_idx] + ey_prev[field_idx];
  for (int64_t pole = 0; pole < n_poles_h; ++pole) {
    int64_t const coeff_idx = pole * shot_numel + j;
    int64_t const pol_idx = (shot_idx * n_poles_h + pole) * shot_numel + j;
    polarization[pol_idx] =
        debye_a[coeff_idx] * polarization[pol_idx] +
        debye_b[coeff_idx] * e_sum;
  }
}

// Forward kernel with snapshot storage (fp32/fp64 store).
__global__ __launch_bounds__(256) void forward_kernel_e_with_storage(
    TIDE_DTYPE const *__restrict const ca,
    TIDE_DTYPE const *__restrict const cb,
    TIDE_DTYPE const *__restrict const hx,
    TIDE_DTYPE const *__restrict const hz, TIDE_DTYPE *__restrict const ey,
    TIDE_DTYPE *__restrict const m_hx_z, TIDE_DTYPE *__restrict const m_hz_x,
    TIDE_DTYPE *__restrict const ey_store, TIDE_DTYPE *__restrict const curl_h_store,
    TIDE_DTYPE const *__restrict const ay,
    TIDE_DTYPE const *__restrict const ayh,
    TIDE_DTYPE const *__restrict const ax,
    TIDE_DTYPE const *__restrict const axh,
    TIDE_DTYPE const *__restrict const by,
    TIDE_DTYPE const *__restrict const byh,
    TIDE_DTYPE const *__restrict const bx,
    TIDE_DTYPE const *__restrict const bxh,
    TIDE_DTYPE const *__restrict const ky,
    TIDE_DTYPE const *__restrict const kyh,
    TIDE_DTYPE const *__restrict const kx,
    TIDE_DTYPE const *__restrict const kxh, bool const ca_requires_grad,
    bool const cb_requires_grad, TMDeviceConfig const config) {
  TM_BIND_DEVICE_GRID();
  int64_t x = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y = (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,
      static_cast<TIDE_DTYPE>(rdy), static_cast<TIDE_DTYPE>(rdx),
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  ca_batched, cb_batched, false};
  ::tide::forward_kernel_e_with_storage_core<TIDE_DTYPE, TIDE_DTYPE, TIDE_STENCIL>(
      params, ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ey_store, curl_h_store,
      ca_requires_grad, cb_requires_grad, true, y, x, shot_idx);
}

// Forward kernel with snapshot storage (bf16 store).
__global__ __launch_bounds__(256) void forward_kernel_e_with_storage_bf16(
    TIDE_DTYPE const *__restrict const ca,
    TIDE_DTYPE const *__restrict const cb,
    TIDE_DTYPE const *__restrict const hx,
    TIDE_DTYPE const *__restrict const hz, TIDE_DTYPE *__restrict const ey,
    TIDE_DTYPE *__restrict const m_hx_z, TIDE_DTYPE *__restrict const m_hz_x,
    __nv_bfloat16 *__restrict const ey_store,
    __nv_bfloat16 *__restrict const curl_h_store,
    TIDE_DTYPE const *__restrict const ay,
    TIDE_DTYPE const *__restrict const ayh,
    TIDE_DTYPE const *__restrict const ax,
    TIDE_DTYPE const *__restrict const axh,
    TIDE_DTYPE const *__restrict const by,
    TIDE_DTYPE const *__restrict const byh,
    TIDE_DTYPE const *__restrict const bx,
    TIDE_DTYPE const *__restrict const bxh,
    TIDE_DTYPE const *__restrict const ky,
    TIDE_DTYPE const *__restrict const kyh,
    TIDE_DTYPE const *__restrict const kx,
    TIDE_DTYPE const *__restrict const kxh, bool const ca_requires_grad,
    bool const cb_requires_grad, TMDeviceConfig const config) {
  TM_BIND_DEVICE_GRID();
  int64_t x = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y = (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,
      static_cast<TIDE_DTYPE>(rdy), static_cast<TIDE_DTYPE>(rdx),
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  ca_batched, cb_batched, false};
  ::tide::forward_kernel_e_with_storage_core<TIDE_DTYPE, __nv_bfloat16,
                                           TIDE_STENCIL>(
      params, ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ey_store, curl_h_store,
      ca_requires_grad, cb_requires_grad, true, y, x, shot_idx);
}

__global__ __launch_bounds__(256) void born_forward_kernel_e_with_storage(
    TIDE_DTYPE const *__restrict const ca,
    TIDE_DTYPE const *__restrict const cb,
    TIDE_DTYPE const *__restrict const dca,
    TIDE_DTYPE const *__restrict const dcb,
    TIDE_DTYPE const *__restrict const hx,
    TIDE_DTYPE const *__restrict const hz, TIDE_DTYPE *__restrict const ey,
    TIDE_DTYPE *__restrict const m_hx_z, TIDE_DTYPE *__restrict const m_hz_x,
    TIDE_DTYPE const *__restrict const dhx,
    TIDE_DTYPE const *__restrict const dhz, TIDE_DTYPE *__restrict const dey,
    TIDE_DTYPE *__restrict const dm_hx_z, TIDE_DTYPE *__restrict const dm_hz_x,
    TIDE_DTYPE *__restrict const ey_store,
    TIDE_DTYPE *__restrict const curl_h_store,
    TIDE_DTYPE *__restrict const dey_store,
    TIDE_DTYPE *__restrict const dcurl_h_store,
    TIDE_DTYPE const *__restrict const ay,
    TIDE_DTYPE const *__restrict const ayh,
    TIDE_DTYPE const *__restrict const ax,
    TIDE_DTYPE const *__restrict const axh,
    TIDE_DTYPE const *__restrict const by,
    TIDE_DTYPE const *__restrict const byh,
    TIDE_DTYPE const *__restrict const bx,
    TIDE_DTYPE const *__restrict const bxh,
    TIDE_DTYPE const *__restrict const ky,
    TIDE_DTYPE const *__restrict const kyh,
    TIDE_DTYPE const *__restrict const kx,
    TIDE_DTYPE const *__restrict const kxh, bool const ca_requires_grad,
    bool const cb_requires_grad, TMDeviceConfig const config) {
  TM_BIND_DEVICE_GRID();
  int64_t x = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y = (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,
      static_cast<TIDE_DTYPE>(rdy), static_cast<TIDE_DTYPE>(rdx),
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  ca_batched, cb_batched, false};
  ::tide::forward_kernel_e_born_with_storage_core<TIDE_DTYPE, TIDE_DTYPE,
                                                  TIDE_STENCIL>(
      params, ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz, dey,
      dm_hx_z, dm_hz_x, ey_store, curl_h_store, dey_store, dcurl_h_store,
      ca_requires_grad,
      cb_requires_grad, y, x, shot_idx);
}

__global__ __launch_bounds__(256) void born_forward_kernel_e_with_storage_bf16(
    TIDE_DTYPE const *__restrict const ca,
    TIDE_DTYPE const *__restrict const cb,
    TIDE_DTYPE const *__restrict const dca,
    TIDE_DTYPE const *__restrict const dcb,
    TIDE_DTYPE const *__restrict const hx,
    TIDE_DTYPE const *__restrict const hz, TIDE_DTYPE *__restrict const ey,
    TIDE_DTYPE *__restrict const m_hx_z, TIDE_DTYPE *__restrict const m_hz_x,
    TIDE_DTYPE const *__restrict const dhx,
    TIDE_DTYPE const *__restrict const dhz, TIDE_DTYPE *__restrict const dey,
    TIDE_DTYPE *__restrict const dm_hx_z, TIDE_DTYPE *__restrict const dm_hz_x,
    __nv_bfloat16 *__restrict const ey_store,
    __nv_bfloat16 *__restrict const curl_h_store,
    __nv_bfloat16 *__restrict const dey_store,
    __nv_bfloat16 *__restrict const dcurl_h_store,
    TIDE_DTYPE const *__restrict const ay,
    TIDE_DTYPE const *__restrict const ayh,
    TIDE_DTYPE const *__restrict const ax,
    TIDE_DTYPE const *__restrict const axh,
    TIDE_DTYPE const *__restrict const by,
    TIDE_DTYPE const *__restrict const byh,
    TIDE_DTYPE const *__restrict const bx,
    TIDE_DTYPE const *__restrict const bxh,
    TIDE_DTYPE const *__restrict const ky,
    TIDE_DTYPE const *__restrict const kyh,
    TIDE_DTYPE const *__restrict const kx,
    TIDE_DTYPE const *__restrict const kxh, bool const ca_requires_grad,
    bool const cb_requires_grad, TMDeviceConfig const config) {
  TM_BIND_DEVICE_GRID();
  int64_t x = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y = (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,
      static_cast<TIDE_DTYPE>(rdy), static_cast<TIDE_DTYPE>(rdx),
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  ca_batched, cb_batched, false};
  ::tide::forward_kernel_e_born_with_storage_core<TIDE_DTYPE, __nv_bfloat16,
                                                  TIDE_STENCIL>(
      params, ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz, dey,
      dm_hx_z, dm_hz_x, ey_store, curl_h_store, dey_store, dcurl_h_store,
      ca_requires_grad,
      cb_requires_grad, y, x, shot_idx);
}

template <typename StoreT>
__global__ __launch_bounds__(256)
void born_tangent_kernel_e_from_snapshots(
    TIDE_DTYPE const *__restrict const ca,
    TIDE_DTYPE const *__restrict const cb,
    TIDE_DTYPE const *__restrict const dca,
    TIDE_DTYPE const *__restrict const dcb,
    TIDE_DTYPE const *__restrict const dhx,
    TIDE_DTYPE const *__restrict const dhz, TIDE_DTYPE *__restrict const dey,
    TIDE_DTYPE *__restrict const dm_hx_z, TIDE_DTYPE *__restrict const dm_hz_x,
    StoreT const *__restrict const ey_store,
    StoreT const *__restrict const curl_h_store,
    StoreT *__restrict const dey_store,
    StoreT *__restrict const dcurl_h_store,
    TIDE_DTYPE const *__restrict const ay,
    TIDE_DTYPE const *__restrict const ayh,
    TIDE_DTYPE const *__restrict const ax,
    TIDE_DTYPE const *__restrict const axh,
    TIDE_DTYPE const *__restrict const by,
    TIDE_DTYPE const *__restrict const byh,
    TIDE_DTYPE const *__restrict const bx,
    TIDE_DTYPE const *__restrict const bxh,
    TIDE_DTYPE const *__restrict const ky,
    TIDE_DTYPE const *__restrict const kyh,
    TIDE_DTYPE const *__restrict const kx,
    TIDE_DTYPE const *__restrict const kxh,
    int64_t const background_n_shots, TMDeviceConfig const config) {
  TM_BIND_DEVICE_GRID();
  int64_t x = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y = (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  int64_t const background_shot_idx =
      background_n_shots == n_shots ? shot_idx
                                    : shot_idx % background_n_shots;
  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,
      static_cast<TIDE_DTYPE>(rdy), static_cast<TIDE_DTYPE>(rdx),
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  ca_batched, cb_batched, false};
  ::tide::forward_kernel_e_born_from_snapshots_core<
      TIDE_DTYPE, StoreT, TIDE_STENCIL>(
      params, ca, cb, dca, dcb, dhx, dhz, dey, dm_hx_z, dm_hz_x, ey_store,
      curl_h_store, dey_store, dcurl_h_store, background_shot_idx, y, x,
      shot_idx);
}

template <typename StoreT>
__global__ __launch_bounds__(256) void born_background_prepare_direct_kernel(
    TIDE_DTYPE const *__restrict const dca,
    TIDE_DTYPE const *__restrict const dcb,
    TIDE_DTYPE const *__restrict const lambda_sc_ey,
    StoreT const *__restrict const dey_store,
    StoreT const *__restrict const dcurl_h_store,
    TIDE_DTYPE *__restrict const grad_ca_shot,
    TIDE_DTYPE *__restrict const grad_cb_shot,
    TIDE_DTYPE *__restrict const eta_source_old,
    TIDE_DTYPE *__restrict const work_x, TIDE_DTYPE *__restrict const work_z,
    TIDE_DTYPE *__restrict const m_eta_hz_x,
    TIDE_DTYPE *__restrict const m_eta_hx_z,
    TIDE_DTYPE const *__restrict const ay,
    TIDE_DTYPE const *__restrict const ayh,
    TIDE_DTYPE const *__restrict const ax,
    TIDE_DTYPE const *__restrict const axh,
    TIDE_DTYPE const *__restrict const by,
    TIDE_DTYPE const *__restrict const byh,
    TIDE_DTYPE const *__restrict const bx,
    TIDE_DTYPE const *__restrict const bxh,
    TIDE_DTYPE const *__restrict const ky,
    TIDE_DTYPE const *__restrict const kyh,
    TIDE_DTYPE const *__restrict const kx,
    TIDE_DTYPE const *__restrict const kxh, int64_t const step_ratio_val,
    TMDeviceConfig const config) {
  TM_BIND_DEVICE_GRID();
  int64_t x = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y = (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,         ax,         axh,        by,      byh,
      bx,      bxh,         ky,         kyh,        kx,      kxh,
      static_cast<TIDE_DTYPE>(rdy), static_cast<TIDE_DTYPE>(rdx),
      n_shots, ny,          nx,         shot_numel, pml_y0,  pml_y1,
      pml_x0,  pml_x1,      ca_batched, cb_batched, cq_batched};
  ::tide::born_background_prepare_direct_core<TIDE_DTYPE, StoreT, TIDE_STENCIL>(
      params, dca, dcb, lambda_sc_ey, dey_store, dcurl_h_store,
      grad_ca_shot, grad_cb_shot, eta_source_old, work_x, work_z,
      m_eta_hz_x, m_eta_hx_z, step_ratio_val, y, x, shot_idx);
}

__global__ __launch_bounds__(256) void born_backward_apply_e_to_h_kernel(
    TIDE_DTYPE const *__restrict const work_x,
    TIDE_DTYPE const *__restrict const work_z,
    TIDE_DTYPE *__restrict const lambda_hx,
    TIDE_DTYPE *__restrict const lambda_hz,
    TIDE_DTYPE const *__restrict const ay,
    TIDE_DTYPE const *__restrict const ayh,
    TIDE_DTYPE const *__restrict const ax,
    TIDE_DTYPE const *__restrict const axh,
    TIDE_DTYPE const *__restrict const by,
    TIDE_DTYPE const *__restrict const byh,
    TIDE_DTYPE const *__restrict const bx,
    TIDE_DTYPE const *__restrict const bxh,
    TIDE_DTYPE const *__restrict const ky,
    TIDE_DTYPE const *__restrict const kyh,
    TIDE_DTYPE const *__restrict const kx,
    TIDE_DTYPE const *__restrict const kxh, TMDeviceConfig const config) {
  TM_BIND_DEVICE_GRID();
  int64_t x = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y = (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,
      static_cast<TIDE_DTYPE>(rdy), static_cast<TIDE_DTYPE>(rdx),
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  false,      false,      false};
  ::tide::born_backward_apply_e_to_h_core<TIDE_DTYPE, TIDE_STENCIL>(
      params, work_x, work_z, lambda_hx, lambda_hz, y, x, shot_idx);
}

// Combine per-shot gradients into final gradient (sum across shots)
__global__ void combine_grad(TIDE_DTYPE *__restrict const grad,
                             TIDE_DTYPE const *__restrict const grad_shot,
                             TMDeviceConfig const config) {
  TM_BIND_DEVICE_SHAPE();
  int64_t x =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x + kFdPad;
  int64_t y =
      (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y + kFdPad;
  // coeff_grad writes the full model domain [kFdPad, ny-kFdPad] x
  // [kFdPad, nx-kFdPad] (including the outermost PML row/column), so the
  // reduce must cover the same cells; the previous guards dropped x = nx-kFdPad
  // and y = ny-kFdPad.
  if (y < ny - kFdPad + 1 && x < nx - kFdPad + 1) {
    int64_t j = y * nx + x;
    int64_t const stride = shot_numel;
    TIDE_DTYPE sum = 0;
#pragma unroll 4
    for (int64_t shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
      sum += grad_shot[shot_idx * stride + j];
    }
    grad[j] += sum;
  }
}

__global__ void add_inplace(TIDE_DTYPE *__restrict const dest,
                            TIDE_DTYPE const *__restrict const src,
                            TMDeviceConfig const config) {
  TM_BIND_DEVICE_SHAPE();
  int64_t x =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y =
      (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  if (shot_idx < n_shots && y < ny && x < nx) {
    int64_t const i = shot_idx * shot_numel + y * nx + x;
    dest[i] += src[i];
  }
}

__global__ void add_inplace_and_zero(TIDE_DTYPE *__restrict const dest,
                                     TIDE_DTYPE *__restrict const src,
                                     TMDeviceConfig const config) {
  TM_BIND_DEVICE_SHAPE();
  int64_t x =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y =
      (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  if (shot_idx < n_shots && y < ny && x < nx) {
    int64_t const i = shot_idx * shot_numel + y * nx + x;
    dest[i] += src[i];
    src[i] = static_cast<TIDE_DTYPE>(0);
  }
}

template <typename StoreT>
__global__ __launch_bounds__(256) void store_adjoint_snapshot_kernel(
    TIDE_DTYPE const *__restrict const source,
    StoreT *__restrict const destination, TMDeviceConfig const config) {
  TM_BIND_DEVICE_SHAPE();
  int64_t const x =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t const y =
      (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t const shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  if (shot_idx < n_shots && y < ny && x < nx) {
    int64_t const i = shot_idx * shot_numel + y * nx + x;
    destination[i] =
        ::tide::encode_snapshot<StoreT, TIDE_DTYPE>(source[i]);
  }
}

template <typename StoreT>
__global__ __launch_bounds__(256) void load_adjoint_snapshot_kernel(
    StoreT const *__restrict const source,
    TIDE_DTYPE *__restrict const destination,
    int64_t const source_n_shots, TMDeviceConfig const config) {
  TM_BIND_DEVICE_SHAPE();
  int64_t const x =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t const y =
      (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t const shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  if (shot_idx < n_shots && y < ny && x < nx) {
    int64_t const i = shot_idx * shot_numel + y * nx + x;
    int64_t const source_shot_idx =
        source_n_shots == n_shots ? shot_idx : shot_idx % source_n_shots;
    int64_t const source_i = source_shot_idx * shot_numel + y * nx + x;
    destination[i] =
        ::tide::decode_snapshot<StoreT, TIDE_DTYPE>(source[source_i]);
  }
}

template <typename StoreT, bool GradCa, bool GradCb, bool MapStoreShots>
__global__ void coeff_grad_kernel(
    TIDE_DTYPE const *__restrict const lambda_ey,
    StoreT const *__restrict const ey_store,
    StoreT const *__restrict const curl_h_store,
    TIDE_DTYPE *__restrict const grad_ca_shot,
    TIDE_DTYPE *__restrict const grad_cb_shot, int64_t const step_ratio_val,
    int64_t const store_n_shots, TMDeviceConfig const config) {
  TM_BIND_DEVICE_SHAPE();
  int64_t x =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t y =
      (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  if (shot_idx >= n_shots || y < kFdPad || x < kFdPad ||
      y >= ny - kFdPad + 1 || x >= nx - kFdPad + 1) {
    return;
  }

  int64_t const j = y * nx + x;
  int64_t const i = shot_idx * shot_numel + j;
  int64_t store_i = i;
  if constexpr (MapStoreShots) {
    store_i = (shot_idx % store_n_shots) * shot_numel + j;
  }
  TIDE_DTYPE const lambda_val = lambda_ey[i];
  TIDE_DTYPE const step_scale = step_ratio_to_field(step_ratio_val);
  if constexpr (GradCa) {
    TIDE_DTYPE const ey_n =
        tide::decode_snapshot<StoreT, TIDE_DTYPE>(ey_store[store_i]);
    grad_ca_shot[i] += lambda_val * ey_n * step_scale;
  }
  if constexpr (GradCb) {
    TIDE_DTYPE const curl_h_n =
        tide::decode_snapshot<StoreT, TIDE_DTYPE>(curl_h_store[store_i]);
    grad_cb_shot[i] += lambda_val * curl_h_n * step_scale;
  }
}

template <typename StoreT>
static inline void launch_coeff_grad_kernel(
    TMForwardLaunchConfig const &launch_cfg, cudaStream_t const stream,
    TMDeviceConfig const config,
    TIDE_DTYPE const *__restrict const lambda_ey,
    StoreT const *__restrict const ey_store,
    StoreT const *__restrict const curl_h_store,
    TIDE_DTYPE *__restrict const grad_ca_shot,
    TIDE_DTYPE *__restrict const grad_cb_shot, bool const ca_requires_grad,
    bool const cb_requires_grad, int64_t const step_ratio_val,
    int64_t const store_n_shots, bool const map_store_shots = false) {
  if (ca_requires_grad && cb_requires_grad) {
    if (map_store_shots) {
      coeff_grad_kernel<StoreT, true, true, true>
          <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream>>>(
              lambda_ey, ey_store, curl_h_store, grad_ca_shot, grad_cb_shot,
              step_ratio_val, store_n_shots, config);
    } else {
      coeff_grad_kernel<StoreT, true, true, false>
          <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream>>>(
              lambda_ey, ey_store, curl_h_store, grad_ca_shot, grad_cb_shot,
              step_ratio_val, store_n_shots, config);
    }
  } else if (ca_requires_grad) {
    if (map_store_shots) {
      coeff_grad_kernel<StoreT, true, false, true>
          <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream>>>(
              lambda_ey, ey_store, nullptr, grad_ca_shot, grad_cb_shot,
              step_ratio_val, store_n_shots, config);
    } else {
      coeff_grad_kernel<StoreT, true, false, false>
          <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream>>>(
              lambda_ey, ey_store, nullptr, grad_ca_shot, grad_cb_shot,
              step_ratio_val, store_n_shots, config);
    }
  } else if (cb_requires_grad) {
    if (map_store_shots) {
      coeff_grad_kernel<StoreT, false, true, true>
          <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream>>>(
              lambda_ey, nullptr, curl_h_store, grad_ca_shot, grad_cb_shot,
              step_ratio_val, store_n_shots, config);
    } else {
      coeff_grad_kernel<StoreT, false, true, false>
          <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream>>>(
              lambda_ey, nullptr, curl_h_store, grad_ca_shot, grad_cb_shot,
              step_ratio_val, store_n_shots, config);
    }
  }
}

template <typename StoreT, bool MapStoreShots>
__global__ void physical_grad_kernel(
    TIDE_DTYPE const *__restrict const lambda_ey,
    StoreT const *__restrict const delta_ey_store,
    StoreT const *__restrict const mean_ey_store,
    TIDE_DTYPE const *__restrict const cb,
    TIDE_DTYPE *__restrict const grad_epsilon_shot,
    TIDE_DTYPE *__restrict const grad_sigma_shot,
    bool const epsilon_requires_grad, bool const sigma_requires_grad,
    bool const cb_batched, TIDE_DTYPE const dt, int64_t const step_ratio_val,
    int64_t const store_n_shots, TMDeviceConfig const config) {
  TM_BIND_DEVICE_SHAPE();
  (void)cb;
  (void)cb_batched;
  int64_t const x =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  int64_t const y =
      (int64_t)blockIdx.y * (int64_t)blockDim.y + (int64_t)threadIdx.y;
  int64_t const shot_idx =
      (int64_t)blockIdx.z * (int64_t)blockDim.z + (int64_t)threadIdx.z;
  if (shot_idx >= n_shots || y < kFdPad || x < kFdPad ||
      y >= ny - kFdPad + 1 || x >= nx - kFdPad + 1) {
    return;
  }
  int64_t const j = y * nx + x;
  int64_t const i = shot_idx * shot_numel + j;
  int64_t store_i = i;
  if constexpr (MapStoreShots) {
    store_i = (shot_idx % store_n_shots) * shot_numel + j;
  }
  TIDE_DTYPE const lambda_value = lambda_ey[i];
  TIDE_DTYPE const step_scale = step_ratio_to_field(step_ratio_val);
  if (epsilon_requires_grad) {
    TIDE_DTYPE const weighted_delta_ey =
        tide::decode_snapshot<StoreT, TIDE_DTYPE>(
            delta_ey_store[store_i]);
    grad_epsilon_shot[i] -=
        lambda_value * kEp0 / dt * weighted_delta_ey * step_scale;
  }
  if (sigma_requires_grad) {
    TIDE_DTYPE const weighted_mean_ey =
        tide::decode_snapshot<StoreT, TIDE_DTYPE>(
            mean_ey_store[store_i]);
    grad_sigma_shot[i] -=
        lambda_value * weighted_mean_ey * step_scale;
  }
}

template <typename StoreT>
static inline void launch_physical_grad_kernel(
    TMForwardLaunchConfig const &launch_cfg, cudaStream_t const stream,
    TMDeviceConfig const config,
    TIDE_DTYPE const *__restrict const lambda_ey,
    StoreT const *__restrict const delta_ey_store,
    StoreT const *__restrict const mean_ey_store,
    TIDE_DTYPE const *__restrict const cb,
    TIDE_DTYPE *__restrict const grad_epsilon_shot,
    TIDE_DTYPE *__restrict const grad_sigma_shot,
    bool const epsilon_requires_grad, bool const sigma_requires_grad,
    bool const cb_batched, TIDE_DTYPE const dt, int64_t const step_ratio_val,
    int64_t const store_n_shots, bool const map_store_shots = false) {
  if (map_store_shots) {
    physical_grad_kernel<StoreT, true>
        <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream>>>(
            lambda_ey, delta_ey_store, mean_ey_store, cb,
            grad_epsilon_shot, grad_sigma_shot, epsilon_requires_grad,
            sigma_requires_grad, cb_batched, dt, step_ratio_val, store_n_shots,
            config);
  } else {
    physical_grad_kernel<StoreT, false>
        <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream>>>(
            lambda_ey, delta_ey_store, mean_ey_store, cb,
            grad_epsilon_shot, grad_sigma_shot, epsilon_requires_grad,
            sigma_requires_grad, cb_batched, dt, step_ratio_val, store_n_shots,
            config);
  }
}

// ---------------------------------------------------------------------------
// Exact adjoint (transpose) kernels for the unsplit TM2D time step.
//
// The forward step runs the H-update then the E-update:
//   H:  hx[i] -= cq[i]*dey_dz ;  hz[i] += cq[i]*dey_dx
//   E:  ey[i]  = ca[i]*ey[i] + cb[i]*(dhz_dx - dhx_dz)
// with C-PML stretched derivatives (memory variables m_*).
//
// The backward step applies the transpose in reverse order: first the
// E-adjoint (scatters cb-weighted lambda_ey into lambda_hx/lambda_hz and the
// memory adjoints), then the H-adjoint (scatters cq-weighted lambda_hx/
// lambda_hz into lambda_ey).  Each C-PML memory recursion couples time steps
// (m(t) = b*m(t-1) + a*raw(t)), so its transpose is the backward recurrence
// lam_m(t) = lam_used(t) + b*lam_m(t+1) carried through the reverse time loop;
// the m_lambda_* fields are advanced by the dedicated *_mem_adj kernels and
// read by the scatter kernels, never evolved with the forward recursion.
//
// Both kernels use a gather form (every thread writes only its own cell), so
// they are race-free.  The `gate*` flags reproduce the exact scatter domain of
// the forward kernels, including their inner half-cell guards.  The previous
// implementation reused the forward kernels on the adjoint fields, which is
// only a valid transpose when ca/cb/cq are spatially constant and the PML
// memory variables are inactive; with spatially varying coefficients the
// E-adjoint/H-adjoint coefficient indexing (cb[j] vs cb[j+1], cq vs cb) and
// the memory transposition were wrong.
// ---------------------------------------------------------------------------

// Fused adjoints for one E or H phase. The current C-PML adjoint memories are
// immutable for the duration of the kernel, while the next memories are
// written to a disjoint ping-pong buffer. Raw accessors reconstruct a
// neighbour's next memory value from the immutable current state, avoiding the
// grid-wide race that an in-place fusion would create.
struct FusedRawXAcc {
  TIDE_DTYPE const *cb, *lambda_ey, *m_hz_x, *ax, *bx, *kx;
  int ny, nx, pml_x0, pml_x1;
  bool cb_batched;
  __device__ __forceinline__ TIDE_DTYPE operator()(int64_t base, int y,
                                                   int x) const {
    if (y < kFdPad || y >= ny - kFdPad + 1 || x < kFdPad ||
        x >= nx - kFdPad + 1) {
      return static_cast<TIDE_DTYPE>(0);
    }
    int64_t const j = y * nx + x;
    int64_t const i = base + j;
    TIDE_DTYPE const q = (cb_batched ? cb[i] : cb[j]) * lambda_ey[i];
    if (x >= pml_x0 && x < pml_x1) {
      return q;
    }
    TIDE_DTYPE const m_next = bx[x] * m_hz_x[i] + q;
    return ax[x] * m_next + q / kx[x];
  }
};

struct FusedRawYAcc {
  TIDE_DTYPE const *cb, *lambda_ey, *m_hx_z, *ay, *by, *ky;
  int ny, nx, pml_y0, pml_y1;
  bool cb_batched;
  __device__ __forceinline__ TIDE_DTYPE operator()(int64_t base, int y,
                                                   int x) const {
    if (y < kFdPad || y >= ny - kFdPad + 1 || x < kFdPad ||
        x >= nx - kFdPad + 1) {
      return static_cast<TIDE_DTYPE>(0);
    }
    int64_t const j = y * nx + x;
    int64_t const i = base + j;
    TIDE_DTYPE const q = (cb_batched ? cb[i] : cb[j]) * lambda_ey[i];
    if (y >= pml_y0 && y < pml_y1) {
      return -q;
    }
    TIDE_DTYPE const m_next = by[y] * m_hx_z[i] - q;
    return ay[y] * m_next - q / ky[y];
  }
};

__device__ __forceinline__ void apply_backward_e_adj_cell(
    TIDE_DTYPE const *const cb, TIDE_DTYPE const *const lambda_ey,
    TIDE_DTYPE *const lambda_hx, TIDE_DTYPE *const lambda_hz,
    TIDE_DTYPE const *const m_lambda_hx_z,
    TIDE_DTYPE const *const m_lambda_hz_x,
    TIDE_DTYPE *const m_lambda_hx_z_next,
    TIDE_DTYPE *const m_lambda_hz_x_next, TIDE_DTYPE const *const ay,
    TIDE_DTYPE const *const by, TIDE_DTYPE const *const ax,
    TIDE_DTYPE const *const bx, TIDE_DTYPE const *const ky,
    TIDE_DTYPE const *const kx, int64_t const shot_idx, int64_t const y,
    int64_t const x, TMDeviceConfig const config) {
  TM_BIND_DEVICE_GRID();
  int64_t const j = y * nx + x;
  int64_t const i = shot_idx * shot_numel + j;
  TIDE_DTYPE const q = (cb_batched ? cb[i] : cb[j]) * lambda_ey[i];
  bool const pml_x = x < pml_x0 || x >= pml_x1;
  bool const pml_y = y < pml_y0 || y >= pml_y1;
  m_lambda_hz_x_next[i] =
      pml_x ? bx[x] * m_lambda_hz_x[i] + q : static_cast<TIDE_DTYPE>(0);
  m_lambda_hx_z_next[i] =
      pml_y ? by[y] * m_lambda_hx_z[i] - q : static_cast<TIDE_DTYPE>(0);
  FusedRawXAcc raw_x{cb, lambda_ey, m_lambda_hz_x, ax, bx, kx,
                    (int)ny, (int)nx, (int)pml_x0, (int)pml_x1, cb_batched};
  FusedRawYAcc raw_y{cb, lambda_ey, m_lambda_hx_z, ay, by, ky,
                    (int)ny, (int)nx, (int)pml_y0, (int)pml_y1, cb_batched};
  ::tide::ConstAccessor ones;
  lambda_hz[i] += ::tide::DiffAdjoint<TIDE_STENCIL>::diff_x1_adj(
      raw_x, ones, shot_idx * shot_numel, (int)y, (int)x, (int)nx,
      static_cast<TIDE_DTYPE>(rdx));
  lambda_hx[i] += ::tide::DiffAdjoint<TIDE_STENCIL>::diff_y1_adj(
      raw_y, ones, shot_idx * shot_numel, (int)y, (int)x, (int)nx,
      static_cast<TIDE_DTYPE>(rdy));
}

__global__ __launch_bounds__(256) void backward_kernel_e_adj_fused(
    TIDE_DTYPE const *cb, TIDE_DTYPE const *lambda_ey,
    TIDE_DTYPE *lambda_hx, TIDE_DTYPE *lambda_hz,
    TIDE_DTYPE const *m_lambda_hx_z, TIDE_DTYPE const *m_lambda_hz_x,
    TIDE_DTYPE *m_lambda_hx_z_next, TIDE_DTYPE *m_lambda_hz_x_next,
    TIDE_DTYPE const *ay, TIDE_DTYPE const *by, TIDE_DTYPE const *ax,
    TIDE_DTYPE const *bx, TIDE_DTYPE const *ky, TIDE_DTYPE const *kx,
    TMDeviceConfig const config) {
  TM_BIND_DEVICE_SHAPE();
  int64_t const x =
      (int64_t)blockIdx.x * blockDim.x + (int64_t)threadIdx.x;
  int64_t const y =
      (int64_t)blockIdx.y * blockDim.y + (int64_t)threadIdx.y;
  int64_t const shot_idx =
      (int64_t)blockIdx.z * blockDim.z + (int64_t)threadIdx.z;
  if (shot_idx >= n_shots || y < kFdPad || x < kFdPad ||
      y >= ny - kFdPad + 1 || x >= nx - kFdPad + 1) {
    return;
  }
  apply_backward_e_adj_cell(
      cb, lambda_ey, lambda_hx, lambda_hz, m_lambda_hx_z, m_lambda_hz_x,
      m_lambda_hx_z_next, m_lambda_hz_x_next, ay, by, ax, bx, ky, kx,
      shot_idx, y, x, config);
}

__global__ __launch_bounds__(256) void backward_kernel_e_adj_fused_dual(
    TIDE_DTYPE const *cb, TIDE_DTYPE const *lambda_ey,
    TIDE_DTYPE *lambda_hx, TIDE_DTYPE *lambda_hz,
    TIDE_DTYPE const *m_lambda_hx_z, TIDE_DTYPE const *m_lambda_hz_x,
    TIDE_DTYPE *m_lambda_hx_z_next, TIDE_DTYPE *m_lambda_hz_x_next,
    TIDE_DTYPE const *eta_ey, TIDE_DTYPE *eta_hx, TIDE_DTYPE *eta_hz,
    TIDE_DTYPE const *m_eta_hx_z, TIDE_DTYPE const *m_eta_hz_x,
    TIDE_DTYPE *m_eta_hx_z_next, TIDE_DTYPE *m_eta_hz_x_next,
    TIDE_DTYPE const *ay, TIDE_DTYPE const *by, TIDE_DTYPE const *ax,
    TIDE_DTYPE const *bx, TIDE_DTYPE const *ky, TIDE_DTYPE const *kx,
    TMDeviceConfig const config) {
  TM_BIND_DEVICE_SHAPE();
  int64_t const x =
      (int64_t)blockIdx.x * blockDim.x + (int64_t)threadIdx.x;
  int64_t const y =
      (int64_t)blockIdx.y * blockDim.y + (int64_t)threadIdx.y;
  int64_t const shot_idx =
      (int64_t)blockIdx.z * blockDim.z + (int64_t)threadIdx.z;
  if (shot_idx >= n_shots || y < kFdPad || x < kFdPad ||
      y >= ny - kFdPad + 1 || x >= nx - kFdPad + 1) {
    return;
  }
  apply_backward_e_adj_cell(
      cb, lambda_ey, lambda_hx, lambda_hz, m_lambda_hx_z, m_lambda_hz_x,
      m_lambda_hx_z_next, m_lambda_hz_x_next, ay, by, ax, bx, ky, kx,
      shot_idx, y, x, config);
  apply_backward_e_adj_cell(
      cb, eta_ey, eta_hx, eta_hz, m_eta_hx_z, m_eta_hz_x,
      m_eta_hx_z_next, m_eta_hz_x_next, ay, by, ax, bx, ky, kx, shot_idx, y,
      x, config);
}

struct FusedRawEyZAcc {
  TIDE_DTYPE const *cq, *lambda_hx, *m_ey_z, *ayh, *byh, *kyh;
  int ny, nx, pml_y0, pml_y1h;
  bool cq_batched;
  __device__ __forceinline__ TIDE_DTYPE operator()(int64_t base, int y,
                                                   int x) const {
    if (y < kFdPad || y >= ny - kFdPad || x < kFdPad ||
        x >= nx - kFdPad + 1) {
      return static_cast<TIDE_DTYPE>(0);
    }
    int64_t const j = y * nx + x;
    int64_t const i = base + j;
    TIDE_DTYPE const adj = -(cq_batched ? cq[i] : cq[j]) * lambda_hx[i];
    if (y >= pml_y0 && y < pml_y1h) {
      return adj;
    }
    TIDE_DTYPE const m_next = byh[y] * m_ey_z[i] + adj;
    return ayh[y] * m_next + adj / kyh[y];
  }
};

struct FusedRawEyXAcc {
  TIDE_DTYPE const *cq, *lambda_hz, *m_ey_x, *axh, *bxh, *kxh;
  int ny, nx, pml_x0, pml_x1h;
  bool cq_batched;
  __device__ __forceinline__ TIDE_DTYPE operator()(int64_t base, int y,
                                                   int x) const {
    if (y < kFdPad || y >= ny - kFdPad + 1 || x < kFdPad ||
        x >= nx - kFdPad) {
      return static_cast<TIDE_DTYPE>(0);
    }
    int64_t const j = y * nx + x;
    int64_t const i = base + j;
    TIDE_DTYPE const adj = (cq_batched ? cq[i] : cq[j]) * lambda_hz[i];
    if (x >= pml_x0 && x < pml_x1h) {
      return adj;
    }
    TIDE_DTYPE const m_next = bxh[x] * m_ey_x[i] + adj;
    return axh[x] * m_next + adj / kxh[x];
  }
};

__device__ __forceinline__ void apply_backward_h_adj_cell(
    TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cq,
    TIDE_DTYPE const *const lambda_hx, TIDE_DTYPE const *const lambda_hz,
    TIDE_DTYPE *const lambda_ey, TIDE_DTYPE const *const m_lambda_ey_x,
    TIDE_DTYPE const *const m_lambda_ey_z,
    TIDE_DTYPE *const m_lambda_ey_x_next,
    TIDE_DTYPE *const m_lambda_ey_z_next, TIDE_DTYPE const *const ayh,
    TIDE_DTYPE const *const byh, TIDE_DTYPE const *const axh,
    TIDE_DTYPE const *const bxh, TIDE_DTYPE const *const kyh,
    TIDE_DTYPE const *const kxh, int64_t const shot_idx, int64_t const y,
    int64_t const x, TMDeviceConfig const config) {
  TM_BIND_DEVICE_GRID();
  int64_t const j = y * nx + x;
  int64_t const i = shot_idx * shot_numel + j;
  TIDE_DTYPE const cq_val = cq_batched ? cq[i] : cq[j];
  int const pml_y1h = pml_y1 > pml_y0 ? (int)pml_y1 - 1 : (int)pml_y0;
  int const pml_x1h = pml_x1 > pml_x0 ? (int)pml_x1 - 1 : (int)pml_x0;
  bool const pml_y = y < pml_y0 || y >= pml_y1h;
  bool const pml_x = x < pml_x0 || x >= pml_x1h;
  TIDE_DTYPE const adj_y = -cq_val * lambda_hx[i];
  TIDE_DTYPE const adj_x = cq_val * lambda_hz[i];
  m_lambda_ey_z_next[i] =
      y < ny - kFdPad && pml_y
          ? byh[y] * m_lambda_ey_z[i] + adj_y
          : static_cast<TIDE_DTYPE>(0);
  m_lambda_ey_x_next[i] =
      x < nx - kFdPad && pml_x
          ? bxh[x] * m_lambda_ey_x[i] + adj_x
          : static_cast<TIDE_DTYPE>(0);
  TIDE_DTYPE const ca_val = ca_batched ? ca[i] : ca[j];
  lambda_ey[i] = ca_val * lambda_ey[i];
  FusedRawEyZAcc raw_eyz{cq, lambda_hx, m_lambda_ey_z, ayh, byh, kyh,
                        (int)ny, (int)nx, (int)pml_y0, pml_y1h, cq_batched};
  FusedRawEyXAcc raw_eyx{cq, lambda_hz, m_lambda_ey_x, axh, bxh, kxh,
                        (int)ny, (int)nx, (int)pml_x0, pml_x1h, cq_batched};
  ::tide::ConstAccessor ones;
  lambda_ey[i] += ::tide::DiffAdjoint<TIDE_STENCIL>::diff_yh1_adj(
                      raw_eyz, ones, shot_idx * shot_numel, (int)y, (int)x,
                      (int)nx, static_cast<TIDE_DTYPE>(rdy)) +
                  ::tide::DiffAdjoint<TIDE_STENCIL>::diff_xh1_adj(
                      raw_eyx, ones, shot_idx * shot_numel, (int)y, (int)x,
                      (int)nx, static_cast<TIDE_DTYPE>(rdx));
}

__global__ __launch_bounds__(256) void backward_kernel_h_adj_fused(
    TIDE_DTYPE const *ca, TIDE_DTYPE const *cq, TIDE_DTYPE const *lambda_hx,
    TIDE_DTYPE const *lambda_hz, TIDE_DTYPE *lambda_ey,
    TIDE_DTYPE const *m_lambda_ey_x, TIDE_DTYPE const *m_lambda_ey_z,
    TIDE_DTYPE *m_lambda_ey_x_next, TIDE_DTYPE *m_lambda_ey_z_next,
    TIDE_DTYPE const *ayh, TIDE_DTYPE const *byh, TIDE_DTYPE const *axh,
    TIDE_DTYPE const *bxh, TIDE_DTYPE const *kyh, TIDE_DTYPE const *kxh,
    TMDeviceConfig const config) {
  TM_BIND_DEVICE_SHAPE();
  int64_t const x =
      (int64_t)blockIdx.x * blockDim.x + (int64_t)threadIdx.x;
  int64_t const y =
      (int64_t)blockIdx.y * blockDim.y + (int64_t)threadIdx.y;
  int64_t const shot_idx =
      (int64_t)blockIdx.z * blockDim.z + (int64_t)threadIdx.z;
  if (shot_idx >= n_shots || y < kFdPad || x < kFdPad ||
      y >= ny - kFdPad + 1 || x >= nx - kFdPad + 1) {
    return;
  }
  apply_backward_h_adj_cell(
      ca, cq, lambda_hx, lambda_hz, lambda_ey, m_lambda_ey_x,
      m_lambda_ey_z, m_lambda_ey_x_next, m_lambda_ey_z_next, ayh, byh, axh,
      bxh, kyh, kxh, shot_idx, y, x, config);
}

__global__ __launch_bounds__(256) void backward_kernel_h_adj_fused_dual(
    TIDE_DTYPE const *ca, TIDE_DTYPE const *cq, TIDE_DTYPE const *lambda_hx,
    TIDE_DTYPE const *lambda_hz, TIDE_DTYPE *lambda_ey,
    TIDE_DTYPE const *m_lambda_ey_x, TIDE_DTYPE const *m_lambda_ey_z,
    TIDE_DTYPE *m_lambda_ey_x_next, TIDE_DTYPE *m_lambda_ey_z_next,
    TIDE_DTYPE const *eta_hx, TIDE_DTYPE const *eta_hz, TIDE_DTYPE *eta_ey,
    TIDE_DTYPE const *m_eta_ey_x, TIDE_DTYPE const *m_eta_ey_z,
    TIDE_DTYPE *m_eta_ey_x_next, TIDE_DTYPE *m_eta_ey_z_next,
    TIDE_DTYPE const *ayh, TIDE_DTYPE const *byh, TIDE_DTYPE const *axh,
    TIDE_DTYPE const *bxh, TIDE_DTYPE const *kyh, TIDE_DTYPE const *kxh,
    TMDeviceConfig const config) {
  TM_BIND_DEVICE_SHAPE();
  int64_t const x =
      (int64_t)blockIdx.x * blockDim.x + (int64_t)threadIdx.x;
  int64_t const y =
      (int64_t)blockIdx.y * blockDim.y + (int64_t)threadIdx.y;
  int64_t const shot_idx =
      (int64_t)blockIdx.z * blockDim.z + (int64_t)threadIdx.z;
  if (shot_idx >= n_shots || y < kFdPad || x < kFdPad ||
      y >= ny - kFdPad + 1 || x >= nx - kFdPad + 1) {
    return;
  }
  apply_backward_h_adj_cell(
      ca, cq, lambda_hx, lambda_hz, lambda_ey, m_lambda_ey_x,
      m_lambda_ey_z, m_lambda_ey_x_next, m_lambda_ey_z_next, ayh, byh, axh,
      bxh, kyh, kxh, shot_idx, y, x, config);
  apply_backward_h_adj_cell(
      ca, cq, eta_hx, eta_hz, eta_ey, m_eta_ey_x, m_eta_ey_z,
      m_eta_ey_x_next, m_eta_ey_z_next, ayh, byh, axh, bxh, kyh, kxh,
      shot_idx, y, x, config);
}

static inline void swap_adjoint_memory(TIDE_DTYPE *&current,
                                       TIDE_DTYPE *&next) {
  TIDE_DTYPE *const tmp = current;
  current = next;
  next = tmp;
}

static inline void launch_backward_step_fused(
    TMForwardLaunchConfig const &launch_cfg, cudaStream_t const stream,
    TMDeviceConfig const config,
    TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
    TIDE_DTYPE const *const cq, TIDE_DTYPE *const lambda_ey,
    TIDE_DTYPE *const lambda_hx, TIDE_DTYPE *const lambda_hz,
    TIDE_DTYPE *&m_ey_x, TIDE_DTYPE *&m_ey_z, TIDE_DTYPE *&m_hx_z,
    TIDE_DTYPE *&m_hz_x, TIDE_DTYPE *&next_m_ey_x,
    TIDE_DTYPE *&next_m_ey_z, TIDE_DTYPE *&next_m_hx_z,
    TIDE_DTYPE *&next_m_hz_x, TIDE_DTYPE const *const ay,
    TIDE_DTYPE const *const by, TIDE_DTYPE const *const ayh,
    TIDE_DTYPE const *const byh, TIDE_DTYPE const *const ax,
    TIDE_DTYPE const *const bx, TIDE_DTYPE const *const axh,
    TIDE_DTYPE const *const bxh, TIDE_DTYPE const *const ky,
    TIDE_DTYPE const *const kyh, TIDE_DTYPE const *const kx,
    TIDE_DTYPE const *const kxh) {
  backward_kernel_e_adj_fused<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                                stream>>>(
      cb, lambda_ey, lambda_hx, lambda_hz, m_hx_z, m_hz_x, next_m_hx_z,
      next_m_hz_x, ay, by, ax, bx, ky, kx, config);
  swap_adjoint_memory(m_hx_z, next_m_hx_z);
  swap_adjoint_memory(m_hz_x, next_m_hz_x);
  backward_kernel_h_adj_fused<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                                stream>>>(
      ca, cq, lambda_hx, lambda_hz, lambda_ey, m_ey_x, m_ey_z, next_m_ey_x,
      next_m_ey_z, ayh, byh, axh, bxh, kyh, kxh, config);
  swap_adjoint_memory(m_ey_x, next_m_ey_x);
  swap_adjoint_memory(m_ey_z, next_m_ey_z);
}

static inline void copy_adjoint_memory_if_needed(
    cudaStream_t const stream, size_t const bytes,
    TIDE_DTYPE *const original_m_ey_x, TIDE_DTYPE *const original_m_ey_z,
    TIDE_DTYPE *const original_m_hx_z, TIDE_DTYPE *const original_m_hz_x,
    TIDE_DTYPE const *const current_m_ey_x,
    TIDE_DTYPE const *const current_m_ey_z,
    TIDE_DTYPE const *const current_m_hx_z,
    TIDE_DTYPE const *const current_m_hz_x) {
  TIDE_DTYPE *const originals[] = {original_m_ey_x, original_m_ey_z,
                                   original_m_hx_z, original_m_hz_x};
  TIDE_DTYPE const *const currents[] = {current_m_ey_x, current_m_ey_z,
                                        current_m_hx_z, current_m_hz_x};
  for (int i = 0; i < 4; ++i) {
    if (originals[i] != currents[i]) {
      tide::cuda_check_or_abort(
          cudaMemcpyAsync(originals[i], currents[i], bytes,
                          cudaMemcpyDeviceToDevice, stream),
          __FILE__, __LINE__);
    }
  }
}

template <typename T>
__device__ __forceinline__ void atomic_add_material(T *address, T value) {
  atomicAdd(address, value);
}

__global__ void prepare_material_kernel(
    TIDE_DTYPE const *__restrict const epsilon,
    TIDE_DTYPE const *__restrict const sigma,
    TIDE_DTYPE const *__restrict const mu,
    TIDE_DTYPE *__restrict const ca, TIDE_DTYPE *__restrict const cb,
    TIDE_DTYPE *__restrict const cq, TIDE_DTYPE const dt,
    int64_t const numel) {
  int64_t const i =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  if (i >= numel) {
    return;
  }
  TIDE_DTYPE const epsilon_abs = kEp0 * epsilon[i];
  TIDE_DTYPE const denominator =
      epsilon_abs + (TIDE_DTYPE)0.5 * sigma[i] * dt;
  ca[i] = (epsilon_abs - (TIDE_DTYPE)0.5 * sigma[i] * dt) / denominator;
  cb[i] = dt / denominator;
  cq[i] = dt / (kMu0 * mu[i]);
}

__global__ void prepare_born_material_kernel(
    TIDE_DTYPE const *__restrict const epsilon,
    TIDE_DTYPE const *__restrict const sigma,
    TIDE_DTYPE const *__restrict const mu,
    TIDE_DTYPE const *__restrict const depsilon,
    TIDE_DTYPE const *__restrict const dsigma,
    TIDE_DTYPE *__restrict const ca, TIDE_DTYPE *__restrict const cb,
    TIDE_DTYPE *__restrict const cq, TIDE_DTYPE *__restrict const dca,
    TIDE_DTYPE *__restrict const dcb, TIDE_DTYPE const dt,
    int64_t const numel) {
  int64_t const i =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  if (i >= numel) {
    return;
  }
  TIDE_DTYPE const epsilon_abs = kEp0 * epsilon[i];
  TIDE_DTYPE const denominator =
      epsilon_abs + (TIDE_DTYPE)0.5 * sigma[i] * dt;
  TIDE_DTYPE const ca_value =
      (epsilon_abs - (TIDE_DTYPE)0.5 * sigma[i] * dt) / denominator;
  TIDE_DTYPE const cb_value = dt / denominator;
  ca[i] = ca_value;
  cb[i] = cb_value;
  cq[i] = dt / (kMu0 * mu[i]);
  TIDE_DTYPE const cb_sq = cb_value * cb_value;
  dca[i] = ((TIDE_DTYPE)1 - ca_value) * cb_value / dt * kEp0 *
               depsilon[i] -
           (TIDE_DTYPE)0.5 * ((TIDE_DTYPE)1 + ca_value) * cb_value *
               dsigma[i];
  dcb[i] = -cb_sq / dt * kEp0 * depsilon[i] -
           (TIDE_DTYPE)0.5 * cb_sq * dsigma[i];
}

__global__ void prepare_source_kernel(
    TIDE_DTYPE const *__restrict const source,
    TIDE_DTYPE const *__restrict const cb,
    int64_t const *__restrict const sources_i,
    TIDE_DTYPE *__restrict const f, TIDE_DTYPE const source_coeff,
    int64_t const sample_count, int64_t const n_shots_h,
    int64_t const n_sources_h, int64_t const model_numel,
    bool const cb_batched_h) {
  int64_t const i =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  if (i >= sample_count) {
    return;
  }
  int64_t const shot = (i / n_sources_h) % n_shots_h;
  int64_t const source_idx = i % n_sources_h;
  int64_t const model_idx = sources_i[shot * n_sources_h + source_idx];
  if (model_idx < 0 || model_idx >= model_numel) {
    f[i] = (TIDE_DTYPE)0;
    return;
  }
  int64_t const cb_idx = (cb_batched_h ? shot * model_numel : 0) + model_idx;
  f[i] = source[i] * cb[cb_idx] * source_coeff;
}

__global__ void source_vjp_kernel(
    TIDE_DTYPE const *__restrict const source,
    TIDE_DTYPE const *__restrict const cb,
    int64_t const *__restrict const sources_i,
    TIDE_DTYPE const *__restrict const grad_f,
    TIDE_DTYPE *__restrict const grad_source,
    TIDE_DTYPE *__restrict const grad_epsilon,
    TIDE_DTYPE *__restrict const grad_sigma,
    TIDE_DTYPE const source_coeff, TIDE_DTYPE const dt,
    int64_t const sample_count, int64_t const n_shots_h,
    int64_t const n_sources_h, int64_t const model_numel,
    bool const cb_batched_h, bool const epsilon_requires_grad,
    bool const sigma_requires_grad) {
  int64_t const i =
      (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
  if (i >= sample_count) {
    return;
  }
  int64_t const shot = (i / n_sources_h) % n_shots_h;
  int64_t const source_idx = i % n_sources_h;
  int64_t const model_idx = sources_i[shot * n_sources_h + source_idx];
  if (model_idx < 0 || model_idx >= model_numel) {
    if (grad_source != nullptr) {
      grad_source[i] = (TIDE_DTYPE)0;
    }
    return;
  }
  int64_t const output_idx =
      (cb_batched_h ? shot * model_numel : 0) + model_idx;
  TIDE_DTYPE const cb_value = cb[output_idx];
  TIDE_DTYPE const adjoint = grad_f[i];
  if (grad_source != nullptr) {
    grad_source[i] = adjoint * cb_value * source_coeff;
  }
  TIDE_DTYPE const common =
      adjoint * source[i] * source_coeff * cb_value * cb_value;
  if (epsilon_requires_grad && grad_epsilon != nullptr) {
    atomic_add_material(grad_epsilon + output_idx, -common * kEp0 / dt);
  }
  if (sigma_requires_grad && grad_sigma != nullptr) {
    atomic_add_material(
        grad_sigma + output_idx, -(TIDE_DTYPE)0.5 * common);
  }
}


} // namespace

extern "C" void FUNC(prepare_material)(
    TIDE_DTYPE const *const epsilon, TIDE_DTYPE const *const sigma,
    TIDE_DTYPE const *const mu, TIDE_DTYPE *const ca, TIDE_DTYPE *const cb,
    TIDE_DTYPE *const cq, TIDE_DTYPE const dt, int64_t const numel,
    int64_t const device, void *const compute_stream_handle) {
  cudaSetDevice((int)device);
  cudaStream_t const stream_compute = resolve_cuda_stream(compute_stream_handle);
  int const threads = 256;
  int64_t const blocks = (numel + threads - 1) / threads;
  prepare_material_kernel<<<(unsigned)blocks, threads, 0, stream_compute>>>(
      epsilon, sigma, mu, ca, cb, cq, dt, numel);
  tide::cuda_check_or_abort(cudaGetLastError(), __FILE__, __LINE__);
}

extern "C" void FUNC(prepare_born_material)(
    TIDE_DTYPE const *const epsilon, TIDE_DTYPE const *const sigma,
    TIDE_DTYPE const *const mu, TIDE_DTYPE const *const depsilon,
    TIDE_DTYPE const *const dsigma, TIDE_DTYPE *const ca,
    TIDE_DTYPE *const cb, TIDE_DTYPE *const cq, TIDE_DTYPE *const dca,
    TIDE_DTYPE *const dcb, TIDE_DTYPE const dt, int64_t const numel,
    int64_t const device, void *const compute_stream_handle) {
  cudaSetDevice((int)device);
  cudaStream_t const stream_compute = resolve_cuda_stream(compute_stream_handle);
  int const threads = 256;
  int64_t const blocks = (numel + threads - 1) / threads;
  prepare_born_material_kernel<<<(unsigned)blocks, threads, 0, stream_compute>>>(
      epsilon, sigma, mu, depsilon, dsigma, ca, cb, cq, dca, dcb, dt, numel);
  tide::cuda_check_or_abort(cudaGetLastError(), __FILE__, __LINE__);
}


extern "C" void FUNC(prepare_source)(
    TIDE_DTYPE const *const source, TIDE_DTYPE const *const cb,
    int64_t const *const sources_i, TIDE_DTYPE *const f,
    TIDE_DTYPE const source_coeff, int64_t const nt,
    int64_t const n_shots_h, int64_t const n_sources_h,
    int64_t const model_numel, bool const cb_batched_h, int64_t const device,
    void *const compute_stream_handle) {
  cudaSetDevice((int)device);
  cudaStream_t const stream_compute = resolve_cuda_stream(compute_stream_handle);
  int64_t const sample_count = nt * n_shots_h * n_sources_h;
  int const threads = 256;
  int64_t const blocks = (sample_count + threads - 1) / threads;
  prepare_source_kernel<<<(unsigned)blocks, threads, 0, stream_compute>>>(
      source, cb, sources_i, f, source_coeff, sample_count, n_shots_h,
      n_sources_h, model_numel, cb_batched_h);
  tide::cuda_check_or_abort(cudaGetLastError(), __FILE__, __LINE__);
}

extern "C" void FUNC(source_vjp)(
    TIDE_DTYPE const *const source, TIDE_DTYPE const *const cb,
    int64_t const *const sources_i, TIDE_DTYPE const *const grad_f,
    TIDE_DTYPE *const grad_source, TIDE_DTYPE *const grad_epsilon,
    TIDE_DTYPE *const grad_sigma, TIDE_DTYPE const source_coeff,
    TIDE_DTYPE const dt, int64_t const nt, int64_t const n_shots_h,
    int64_t const n_sources_h, int64_t const model_numel,
    bool const cb_batched_h, bool const epsilon_requires_grad,
    bool const sigma_requires_grad, int64_t const device,
    void *const compute_stream_handle) {
  cudaSetDevice((int)device);
  cudaStream_t const stream_compute = resolve_cuda_stream(compute_stream_handle);
  int64_t const sample_count = nt * n_shots_h * n_sources_h;
  int const threads = 256;
  int64_t const blocks = (sample_count + threads - 1) / threads;
  source_vjp_kernel<<<(unsigned)blocks, threads, 0, stream_compute>>>(
      source, cb, sources_i, grad_f, grad_source, grad_epsilon, grad_sigma,
      source_coeff, dt, sample_count, n_shots_h, n_sources_h, model_numel,
      cb_batched_h, epsilon_requires_grad, sigma_requires_grad);
  tide::cuda_check_or_abort(cudaGetLastError(), __FILE__, __LINE__);
}

// Forward propagation function
static void FUNC(forward_no_storage)(
    TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
    TIDE_DTYPE const *const cq, TIDE_DTYPE const *const f, TIDE_DTYPE *const ey,
    TIDE_DTYPE *const hx, TIDE_DTYPE *const hz, TIDE_DTYPE *const m_ey_x,
    TIDE_DTYPE *const m_ey_z, TIDE_DTYPE *const m_hx_z,
    TIDE_DTYPE *const m_hz_x, TIDE_DTYPE const *const debye_a,
    TIDE_DTYPE const *const debye_b, TIDE_DTYPE const *const debye_cp,
    TIDE_DTYPE *const polarization, TIDE_DTYPE *const ey_prev,
    TIDE_DTYPE *const r, int64_t const n_poles_h, TIDE_DTYPE const *const ay,
    TIDE_DTYPE const *const by, TIDE_DTYPE const *const ayh,
    TIDE_DTYPE const *const byh, TIDE_DTYPE const *const ax,
    TIDE_DTYPE const *const bx, TIDE_DTYPE const *const axh,
    TIDE_DTYPE const *const bxh, TIDE_DTYPE const *const ky,
    TIDE_DTYPE const *const kyh, TIDE_DTYPE const *const kx,
    TIDE_DTYPE const *const kxh, int64_t const *const sources_i,
    int64_t const *const receivers_i, tide_scalar_t const rdy_h,
    tide_scalar_t const rdx_h, tide_scalar_t const dt_h, int64_t const nt,
    int64_t const n_shots_h, int64_t const ny_h, int64_t const nx_h,
    int64_t const n_sources_per_shot_h, int64_t const n_receivers_per_shot_h,
    int64_t const step_ratio_h, bool const has_dispersion, bool const ca_batched_h,
    bool const cb_batched_h, bool const cq_batched_h, int64_t const start_t,
    int64_t const pml_y0_h, int64_t const pml_x0_h, int64_t const pml_y1_h,
    int64_t const pml_x1_h, int64_t const n_threads, int64_t const device,
    void *const compute_stream_handle) {

  cudaSetDevice(device);
  (void)dt_h;
  (void)step_ratio_h;
  (void)n_threads;
  cudaStream_t const stream_compute =
      resolve_cuda_stream(compute_stream_handle);

  int64_t const shot_numel_h = ny_h * nx_h;
  TMDeviceConfig const device_config = make_tm_device_config(
      rdy_h, rdx_h, n_shots_h, ny_h, nx_h, shot_numel_h,
      n_sources_per_shot_h, n_receivers_per_shot_h, pml_y0_h, pml_x0_h,
      pml_y1_h, pml_x1_h, ca_batched_h, cb_batched_h, cq_batched_h);

  TMForwardLaunchConfig const launch_cfg = make_tm_forward_launch_config(
      n_shots_h, ny_h, nx_h, n_sources_per_shot_h, n_receivers_per_shot_h);

  auto run_step = [&](int64_t t) {
    {
      forward_kernel_h<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                         stream_compute>>>(
          cq, ey, hx, hz, m_ey_x, m_ey_z, ay, ayh, ax, axh, by, byh, bx, bxh,
          ky, kyh, kx, kxh, device_config);
    }
    if (has_dispersion) {
      forward_kernel_e_debye<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                               stream_compute>>>(
          ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ey_prev, debye_cp, polarization,
          n_poles_h, ay, ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx, kxh,
          device_config);
    }
    else {
      forward_kernel_e<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                         stream_compute>>>(
          ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ay, ayh, ax, axh, by, byh, bx,
          bxh, ky, kyh, kx, kxh, device_config);
    }

    if (n_sources_per_shot_h > 0) {
      add_sources_ey<<<launch_cfg.dimGridSources, launch_cfg.dimBlockSources, 0,
                       stream_compute>>>(
          ey, f + t * n_shots_h * n_sources_per_shot_h, sources_i,
          device_config);
    }

    if (has_dispersion) {
      update_polarization_debye<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                                  stream_compute>>>(
          ey_prev, ey, debye_a, debye_b, polarization, n_poles_h,
          device_config);
    }

    if (n_receivers_per_shot_h > 0) {
      record_receivers_ey<<<launch_cfg.dimGridReceivers,
                            launch_cfg.dimBlockReceivers, 0,
                            stream_compute>>>(
          r + t * n_shots_h * n_receivers_per_shot_h, ey, receivers_i,
          device_config);
    }
  };

  for (int64_t t = start_t; t < start_t + nt; ++t) {
    run_step(t);
  }

  tide::cuda_check_or_abort(cudaPeekAtLastError(), __FILE__, __LINE__);
}


extern "C" void FUNC(forward)(
    TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
    TIDE_DTYPE const *const cq, TIDE_DTYPE const *const f, TIDE_DTYPE *const ey,
    TIDE_DTYPE *const hx, TIDE_DTYPE *const hz, TIDE_DTYPE *const m_ey_x,
    TIDE_DTYPE *const m_ey_z, TIDE_DTYPE *const m_hx_z,
    TIDE_DTYPE *const m_hz_x, TIDE_DTYPE const *const debye_a,
    TIDE_DTYPE const *const debye_b, TIDE_DTYPE const *const debye_cp,
    TIDE_DTYPE *const polarization, TIDE_DTYPE *const ey_prev,
    TIDE_DTYPE *const r, int64_t const n_poles_h, TIDE_DTYPE const *const ay,
    TIDE_DTYPE const *const by, TIDE_DTYPE const *const ayh,
    TIDE_DTYPE const *const byh, TIDE_DTYPE const *const ax,
    TIDE_DTYPE const *const bx, TIDE_DTYPE const *const axh,
    TIDE_DTYPE const *const bxh, TIDE_DTYPE const *const ky,
    TIDE_DTYPE const *const kyh, TIDE_DTYPE const *const kx,
    TIDE_DTYPE const *const kxh, int64_t const *const sources_i,
    int64_t const *const receivers_i, tide_scalar_t const rdy_h,
    tide_scalar_t const rdx_h, tide_scalar_t const dt_h, int64_t const nt,
    int64_t const n_shots_h, int64_t const ny_h, int64_t const nx_h,
    int64_t const n_sources_per_shot_h, int64_t const n_receivers_per_shot_h,
    int64_t const step_ratio_h, bool const has_dispersion,
    bool const ca_batched_h, bool const cb_batched_h, bool const cq_batched_h,
    int64_t const start_t, int64_t const pml_y0_h, int64_t const pml_x0_h,
    int64_t const pml_y1_h, int64_t const pml_x1_h, int64_t const n_threads,
    int64_t const device, void *const compute_stream_handle,
    TideForwardStorage const *const storage) {
  if (storage == nullptr) {
    FUNC(forward_no_storage)(
        ca, cb, cq, f, ey, hx, hz, m_ey_x, m_ey_z, m_hx_z, m_hz_x,
        debye_a, debye_b, debye_cp, polarization, ey_prev, r, n_poles_h,
        ay, by, ayh, byh, ax, bx, axh, bxh, ky, kyh, kx, kxh,
        sources_i, receivers_i, rdy_h, rdx_h, dt_h, nt, n_shots_h, ny_h, nx_h,
        n_sources_per_shot_h, n_receivers_per_shot_h, step_ratio_h,
        has_dispersion, ca_batched_h, cb_batched_h, cq_batched_h, start_t,
        pml_y0_h, pml_x0_h, pml_y1_h, pml_x1_h, n_threads, device,
        compute_stream_handle);
    return;
  }
  if (has_dispersion) {
    fprintf(stderr, "TM2D dispersion with snapshot storage is unsupported\n");
    abort();
  }
  void *const ey_store_1 = storage->slots[0].store_1;
  void *const ey_store_3 = storage->slots[0].store_3;
  char const *const *const ey_filenames = storage->slots[0].filenames;
  void *const curl_store_1 = storage->slots[1].store_1;
  void *const curl_store_3 = storage->slots[1].store_3;
  char const *const *const curl_filenames = storage->slots[1].filenames;
  int64_t const storage_mode_h = storage->mode;
  int64_t const storage_format_h = storage->format;
  int64_t const shot_bytes_uncomp_h = storage->shot_bytes_uncomp;
  bool const ca_requires_grad = storage->ca_requires_grad;
  bool const cb_requires_grad = storage->cb_requires_grad;
  void *const storage_stream_handle = storage->stream;

  cudaSetDevice(device);
  (void)n_threads;
  cudaStream_t const stream_compute =
      resolve_cuda_stream(compute_stream_handle);

  int64_t const shot_numel_h = ny_h * nx_h;
  size_t const bytes_per_step_store =
      (size_t)shot_bytes_uncomp_h * (size_t)n_shots_h;
  bool const storage_bf16_h =
      (!kFieldIsHalf) && (storage_format_h == STORAGE_FORMAT_BF16);
  TMDeviceConfig const device_config = make_tm_device_config(
      rdy_h, rdx_h, n_shots_h, ny_h, nx_h, shot_numel_h,
      n_sources_per_shot_h, n_receivers_per_shot_h, pml_y0_h, pml_x0_h,
      pml_y1_h, pml_x1_h, ca_batched_h, cb_batched_h, cq_batched_h);

  TMForwardLaunchConfig const launch_cfg = make_tm_forward_launch_config(
      n_shots_h, ny_h, nx_h, n_sources_per_shot_h, n_receivers_per_shot_h);



  auto run_step = [&](int64_t t) {
    bool const store_step = ((t % step_ratio_h) == 0);
    bool const store_ey = store_step && ca_requires_grad;
    bool const store_curl = store_step && cb_requires_grad;
    bool const want_store = store_ey || store_curl;

    forward_kernel_h<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                       stream_compute>>>(
        cq, ey, hx, hz, m_ey_x, m_ey_z, ay, ayh, ax, axh, by, byh, bx, bxh, ky,
        kyh, kx, kxh, device_config);
    if (want_store) {
      int64_t const step_idx = t / step_ratio_h;
      size_t const store1_offset =
          storage_offset_bytes(step_idx, bytes_per_step_store);

      void *__restrict const ey_store_1_t =
          (uint8_t *)ey_store_1 + store1_offset;

      void *__restrict const curl_store_1_t =
          (uint8_t *)curl_store_1 + store1_offset;

      if (storage_bf16_h) {
        forward_kernel_e_with_storage_bf16<<<launch_cfg.dimGrid,
                                             launch_cfg.dimBlock, 0,
                                             stream_compute>>>(
            ca, cb, hx, hz, ey, m_hx_z, m_hz_x,
            store_ey ? (__nv_bfloat16 *)ey_store_1_t : nullptr,
            store_curl ? (__nv_bfloat16 *)curl_store_1_t : nullptr, ay, ayh, ax,
            axh, by, byh, bx, bxh, ky, kyh, kx, kxh, store_ey, store_curl,
            device_config);
      } else {
        forward_kernel_e_with_storage<<<launch_cfg.dimGrid,
                                        launch_cfg.dimBlock, 0,
                                        stream_compute>>>(
            ca, cb, hx, hz, ey, m_hx_z, m_hz_x,
            store_ey ? (TIDE_DTYPE *)ey_store_1_t : nullptr,
            store_curl ? (TIDE_DTYPE *)curl_store_1_t : nullptr, ay, ayh, ax,
            axh, by, byh, bx, bxh, ky, kyh, kx, kxh, store_ey, store_curl,
            device_config);
      }

    } else {
      forward_kernel_e<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                         stream_compute>>>(
          ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ay, ayh, ax, axh, by, byh, bx,
          bxh, ky, kyh, kx, kxh, device_config);
    }

    if (n_sources_per_shot_h > 0) {
      add_sources_ey<<<launch_cfg.dimGridSources, launch_cfg.dimBlockSources, 0,
                       stream_compute>>>(
          ey, f + t * n_shots_h * n_sources_per_shot_h, sources_i,
          device_config);
    }

    if (n_receivers_per_shot_h > 0) {
      record_receivers_ey<<<launch_cfg.dimGridReceivers,
                            launch_cfg.dimBlockReceivers, 0,
                            stream_compute>>>(
          r + t * n_shots_h * n_receivers_per_shot_h, ey, receivers_i,
          device_config);
    }
  };

  for (int64_t t = start_t; t < start_t + nt; ++t) {
    run_step(t);
  }


  tide::cuda_check_or_abort(cudaPeekAtLastError(), __FILE__, __LINE__);
}

extern "C" void FUNC(born_forward)(
    TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
    TIDE_DTYPE const *const cq, TIDE_DTYPE const *const dca,
    TIDE_DTYPE const *const dcb, TIDE_DTYPE const *const f0,
    TIDE_DTYPE const *const df, TIDE_DTYPE *const ey, TIDE_DTYPE *const hx,
    TIDE_DTYPE *const hz, TIDE_DTYPE *const m_ey_x, TIDE_DTYPE *const m_ey_z,
    TIDE_DTYPE *const m_hx_z, TIDE_DTYPE *const m_hz_x, TIDE_DTYPE *const dey,
    TIDE_DTYPE *const dhx, TIDE_DTYPE *const dhz, TIDE_DTYPE *const dm_ey_x,
    TIDE_DTYPE *const dm_ey_z, TIDE_DTYPE *const dm_hx_z,
    TIDE_DTYPE *const dm_hz_x, TIDE_DTYPE *const r,
    TIDE_DTYPE *const background_r,
    TIDE_DTYPE const *const ay, TIDE_DTYPE const *const by,
    TIDE_DTYPE const *const ayh, TIDE_DTYPE const *const byh,
    TIDE_DTYPE const *const ax, TIDE_DTYPE const *const bx,
    TIDE_DTYPE const *const axh, TIDE_DTYPE const *const bxh,
    TIDE_DTYPE const *const ky, TIDE_DTYPE const *const kyh,
    TIDE_DTYPE const *const kx, TIDE_DTYPE const *const kxh,
    int64_t const *const sources_i, int64_t const *const receivers_i,
    tide_scalar_t const rdy_h, tide_scalar_t const rdx_h,
    tide_scalar_t const dt_h, int64_t const nt, int64_t const n_shots_h,
    int64_t const ny_h, int64_t const nx_h, int64_t const n_sources_per_shot_h,
    int64_t const n_receivers_per_shot_h, int64_t const step_ratio_h,
    bool const ca_batched_h, bool const cb_batched_h, bool const cq_batched_h,
    int64_t const start_t, int64_t const pml_y0_h, int64_t const pml_x0_h,
    int64_t const pml_y1_h, int64_t const pml_x1_h, int64_t const n_threads,
    int64_t const device, void *const compute_stream_handle) {

  cudaSetDevice(device);
  (void)dt_h;
  (void)step_ratio_h;
  (void)n_threads;
  cudaStream_t const stream_compute =
      resolve_cuda_stream(compute_stream_handle);

  int64_t const shot_numel_h = ny_h * nx_h;
  TMDeviceConfig const device_config = make_tm_device_config(
      rdy_h, rdx_h, n_shots_h, ny_h, nx_h, shot_numel_h,
      n_sources_per_shot_h, n_receivers_per_shot_h, pml_y0_h, pml_x0_h,
      pml_y1_h, pml_x1_h, ca_batched_h, cb_batched_h, cq_batched_h);

  TMForwardLaunchConfig const launch_cfg = make_tm_forward_launch_config(
      n_shots_h, ny_h, nx_h, n_sources_per_shot_h, n_receivers_per_shot_h);

  auto run_step = [&](int64_t t) {
    forward_kernel_h<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                       stream_compute>>>(
        cq, ey, hx, hz, m_ey_x, m_ey_z, ay, ayh, ax, axh, by, byh, bx, bxh, ky,
        kyh, kx, kxh, device_config);
    forward_kernel_h<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                       stream_compute>>>(
        cq, dey, dhx, dhz, dm_ey_x, dm_ey_z, ay, ayh, ax, axh, by, byh, bx, bxh,
        ky, kyh, kx, kxh, device_config);
    born_forward_kernel_e_with_storage<<<launch_cfg.dimGrid, launch_cfg.dimBlock,
                                         0, stream_compute>>>(
        ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz, dey, dm_hx_z,
        dm_hz_x, nullptr, nullptr, nullptr, nullptr, ay, ayh, ax, axh, by, byh,
        bx, bxh, ky, kyh, kx, kxh, false, false, device_config);

    if (n_sources_per_shot_h > 0) {
      add_sources_ey<<<launch_cfg.dimGridSources, launch_cfg.dimBlockSources, 0,
                       stream_compute>>>(
          ey, f0 + t * n_shots_h * n_sources_per_shot_h, sources_i,
          device_config);
      add_sources_ey<<<launch_cfg.dimGridSources, launch_cfg.dimBlockSources, 0,
                       stream_compute>>>(
          dey, df + t * n_shots_h * n_sources_per_shot_h, sources_i,
          device_config);
    }

    if (n_receivers_per_shot_h > 0) {
      record_receivers_ey<<<launch_cfg.dimGridReceivers,
                            launch_cfg.dimBlockReceivers, 0,
                            stream_compute>>>(
          r + t * n_shots_h * n_receivers_per_shot_h, dey, receivers_i,
          device_config);
      if (background_r != nullptr) {
        record_receivers_ey<<<launch_cfg.dimGridReceivers,
                              launch_cfg.dimBlockReceivers, 0,
                              stream_compute>>>(
            background_r + t * n_shots_h * n_receivers_per_shot_h, ey,
            receivers_i, device_config);
      }
    }
  };

  for (int64_t t = start_t; t < start_t + nt; ++t) {
    run_step(t);
  }

  tide::cuda_check_or_abort(cudaPeekAtLastError(), __FILE__, __LINE__);
}

extern "C" void FUNC(born_forward_with_storage)(
    TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
    TIDE_DTYPE const *const cq, TIDE_DTYPE const *const dca,
    TIDE_DTYPE const *const dcb, TIDE_DTYPE const *const f0,
    TIDE_DTYPE const *const df, TIDE_DTYPE *const ey, TIDE_DTYPE *const hx,
    TIDE_DTYPE *const hz, TIDE_DTYPE *const m_ey_x, TIDE_DTYPE *const m_ey_z,
    TIDE_DTYPE *const m_hx_z, TIDE_DTYPE *const m_hz_x, TIDE_DTYPE *const dey,
    TIDE_DTYPE *const dhx, TIDE_DTYPE *const dhz, TIDE_DTYPE *const dm_ey_x,
    TIDE_DTYPE *const dm_ey_z, TIDE_DTYPE *const dm_hx_z,
    TIDE_DTYPE *const dm_hz_x, TIDE_DTYPE *const r,
    TIDE_DTYPE *const background_r, void *const ey_store_1,
    void *const ey_store_3, char const *const *const ey_filenames,
    void *const curl_store_1, void *const curl_store_3,
    char const *const *const curl_filenames, void *const dey_store,
    void *const dcurl_store, TIDE_DTYPE const *const ay,
    TIDE_DTYPE const *const by, TIDE_DTYPE const *const ayh,
    TIDE_DTYPE const *const byh, TIDE_DTYPE const *const ax,
    TIDE_DTYPE const *const bx, TIDE_DTYPE const *const axh,
    TIDE_DTYPE const *const bxh, TIDE_DTYPE const *const ky,
    TIDE_DTYPE const *const kyh, TIDE_DTYPE const *const kx,
    TIDE_DTYPE const *const kxh, int64_t const *const sources_i,
    int64_t const *const receivers_i, tide_scalar_t const rdy_h,
    tide_scalar_t const rdx_h, tide_scalar_t const dt_h, int64_t const nt,
    int64_t const n_shots_h, int64_t const ny_h, int64_t const nx_h,
    int64_t const n_sources_per_shot_h, int64_t const n_receivers_per_shot_h,
    int64_t const step_ratio_h, int64_t const storage_mode_h,
    int64_t const storage_format_h,
    int64_t const shot_bytes_uncomp_h, bool const ca_requires_grad,
    bool const cb_requires_grad, bool const ca_batched_h,
    bool const cb_batched_h, bool const cq_batched_h, int64_t const start_t,
    int64_t const pml_y0_h, int64_t const pml_x0_h, int64_t const pml_y1_h,
    int64_t const pml_x1_h, int64_t const n_threads, int64_t const device,
    void *const compute_stream_handle, void *const storage_stream_handle) {

  cudaSetDevice(device);
  (void)dt_h;
  (void)n_threads;
  cudaStream_t const stream_compute =
      resolve_cuda_stream(compute_stream_handle);

  int64_t const shot_numel_h = ny_h * nx_h;
  size_t const bytes_per_step_store =
      (size_t)shot_bytes_uncomp_h * (size_t)n_shots_h;
  bool const storage_bf16_h =
      (!kFieldIsHalf) && (storage_format_h == STORAGE_FORMAT_BF16);
  TMDeviceConfig const device_config = make_tm_device_config(
      rdy_h, rdx_h, n_shots_h, ny_h, nx_h, shot_numel_h,
      n_sources_per_shot_h, n_receivers_per_shot_h, pml_y0_h, pml_x0_h,
      pml_y1_h, pml_x1_h, ca_batched_h, cb_batched_h, cq_batched_h);

  TMForwardLaunchConfig const launch_cfg = make_tm_forward_launch_config(
      n_shots_h, ny_h, nx_h, n_sources_per_shot_h, n_receivers_per_shot_h);



  auto run_step = [&](int64_t t) {
    bool const store_step = ((t % step_ratio_h) == 0);
    bool const store_ey = store_step && ca_requires_grad;
    bool const store_curl = store_step && cb_requires_grad;
    bool const want_store = store_ey || store_curl;

    forward_kernel_h<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                       stream_compute>>>(
        cq, ey, hx, hz, m_ey_x, m_ey_z, ay, ayh, ax, axh, by, byh, bx, bxh, ky,
        kyh, kx, kxh, device_config);
    forward_kernel_h<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                       stream_compute>>>(
        cq, dey, dhx, dhz, dm_ey_x, dm_ey_z, ay, ayh, ax, axh, by, byh, bx, bxh,
        ky, kyh, kx, kxh, device_config);

    if (want_store) {
      int64_t const step_idx = t / step_ratio_h;
      size_t const store1_offset =
          storage_offset_bytes(step_idx, bytes_per_step_store);
      size_t const direct_store_offset =
          (size_t)step_idx * bytes_per_step_store;

      void *__restrict const ey_store_1_t =
          (uint8_t *)ey_store_1 + store1_offset;
      void *__restrict const curl_store_1_t =
          (uint8_t *)curl_store_1 + store1_offset;
      void *__restrict const dey_store_t =
          dey_store != nullptr
              ? (uint8_t *)dey_store + direct_store_offset
              : nullptr;
      void *__restrict const dcurl_store_t =
          dcurl_store != nullptr
              ? (uint8_t *)dcurl_store + direct_store_offset
              : nullptr;

      if (storage_bf16_h) {
        born_forward_kernel_e_with_storage_bf16<<<launch_cfg.dimGrid,
                                                  launch_cfg.dimBlock, 0,
                                                  stream_compute>>>(
            ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz, dey,
            dm_hx_z, dm_hz_x, store_ey ? (__nv_bfloat16 *)ey_store_1_t : nullptr,
            store_curl ? (__nv_bfloat16 *)curl_store_1_t : nullptr,
            (__nv_bfloat16 *)dey_store_t, (__nv_bfloat16 *)dcurl_store_t, ay,
            ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx, kxh, store_ey,
            store_curl, device_config);
      } else {
        born_forward_kernel_e_with_storage<<<launch_cfg.dimGrid,
                                             launch_cfg.dimBlock, 0,
                                             stream_compute>>>(
            ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz, dey,
            dm_hx_z, dm_hz_x, store_ey ? (TIDE_DTYPE *)ey_store_1_t : nullptr,
            store_curl ? (TIDE_DTYPE *)curl_store_1_t : nullptr,
            (TIDE_DTYPE *)dey_store_t, (TIDE_DTYPE *)dcurl_store_t, ay, ayh, ax,
            axh, by, byh, bx, bxh, ky, kyh, kx, kxh, store_ey, store_curl,
            device_config);
      }

    } else {
      born_forward_kernel_e_with_storage<<<launch_cfg.dimGrid,
                                           launch_cfg.dimBlock, 0,
                                           stream_compute>>>(
          ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz, dey,
          dm_hx_z, dm_hz_x, nullptr, nullptr, nullptr, nullptr, ay, ayh, ax,
          axh, by, byh, bx, bxh, ky, kyh, kx, kxh, false, false,
          device_config);
    }

    if (n_sources_per_shot_h > 0) {
      add_sources_ey<<<launch_cfg.dimGridSources, launch_cfg.dimBlockSources, 0,
                       stream_compute>>>(
          ey, f0 + t * n_shots_h * n_sources_per_shot_h, sources_i,
          device_config);
      add_sources_ey<<<launch_cfg.dimGridSources, launch_cfg.dimBlockSources, 0,
                       stream_compute>>>(
          dey, df + t * n_shots_h * n_sources_per_shot_h, sources_i,
          device_config);
    }

    if (n_receivers_per_shot_h > 0) {
      record_receivers_ey<<<launch_cfg.dimGridReceivers,
                            launch_cfg.dimBlockReceivers, 0,
                            stream_compute>>>(
          r + t * n_shots_h * n_receivers_per_shot_h, dey, receivers_i,
          device_config);
      if (background_r != nullptr) {
        record_receivers_ey<<<launch_cfg.dimGridReceivers,
                              launch_cfg.dimBlockReceivers, 0,
                              stream_compute>>>(
            background_r + t * n_shots_h * n_receivers_per_shot_h, ey,
            receivers_i, device_config);
      }
    }
  };

  for (int64_t t = start_t; t < start_t + nt; ++t) {
    run_step(t);
  }


  tide::cuda_check_or_abort(cudaPeekAtLastError(), __FILE__, __LINE__);
}

extern "C" void FUNC(born_tangent_forward_with_storage)(
    TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
    TIDE_DTYPE const *const cq, TIDE_DTYPE const *const dca,
    TIDE_DTYPE const *const dcb, TIDE_DTYPE const *const df,
    TIDE_DTYPE *const dey, TIDE_DTYPE *const dhx, TIDE_DTYPE *const dhz,
    TIDE_DTYPE *const dm_ey_x, TIDE_DTYPE *const dm_ey_z,
    TIDE_DTYPE *const dm_hx_z, TIDE_DTYPE *const dm_hz_x,
    TIDE_DTYPE *const r, void const *const ey_store,
    void const *const curl_store, void *const dey_store,
    void *const dcurl_store, TIDE_DTYPE const *const ay,
    TIDE_DTYPE const *const by, TIDE_DTYPE const *const ayh,
    TIDE_DTYPE const *const byh, TIDE_DTYPE const *const ax,
    TIDE_DTYPE const *const bx, TIDE_DTYPE const *const axh,
    TIDE_DTYPE const *const bxh, TIDE_DTYPE const *const ky,
    TIDE_DTYPE const *const kyh, TIDE_DTYPE const *const kx,
    TIDE_DTYPE const *const kxh, int64_t const *const sources_i,
    int64_t const *const receivers_i, tide_scalar_t const rdy_h,
    tide_scalar_t const rdx_h, tide_scalar_t const dt_h, int64_t const nt,
    int64_t const n_shots_h, int64_t const ny_h, int64_t const nx_h,
    int64_t const n_sources_per_shot_h, int64_t const n_receivers_per_shot_h,
    int64_t const step_ratio_h, int64_t const storage_format_h,
    int64_t const background_n_shots_h,
    bool const ca_batched_h, bool const cb_batched_h,
    bool const cq_batched_h, int64_t const start_t, int64_t const pml_y0_h,
    int64_t const pml_x0_h, int64_t const pml_y1_h,
    int64_t const pml_x1_h, int64_t const n_threads, int64_t const device,
    void *const compute_stream_handle) {

  cudaSetDevice(device);
  (void)dt_h;
  (void)n_threads;
  if (step_ratio_h != 1) {
    std::fprintf(
        stderr,
        "born_tangent_forward_with_storage requires step_ratio=1.\n");
    std::abort();
  }
  cudaStream_t const stream_compute =
      resolve_cuda_stream(compute_stream_handle);
  int64_t const shot_numel_h = ny_h * nx_h;
  int64_t const store_size = n_shots_h * shot_numel_h;
  int64_t const background_store_size =
      background_n_shots_h * shot_numel_h;
  bool const storage_bf16_h =
      (!kFieldIsHalf) && (storage_format_h == STORAGE_FORMAT_BF16);

  TMDeviceConfig const device_config = make_tm_device_config(
      rdy_h, rdx_h, n_shots_h, ny_h, nx_h, shot_numel_h,
      n_sources_per_shot_h, n_receivers_per_shot_h, pml_y0_h, pml_x0_h,
      pml_y1_h, pml_x1_h, ca_batched_h, cb_batched_h, cq_batched_h);
  TMForwardLaunchConfig const launch_cfg = make_tm_forward_launch_config(
      n_shots_h, ny_h, nx_h, n_sources_per_shot_h, n_receivers_per_shot_h);

  for (int64_t t = start_t; t < start_t + nt; ++t) {
    forward_kernel_h<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                       stream_compute>>>(
        cq, dey, dhx, dhz, dm_ey_x, dm_ey_z, ay, ayh, ax, axh, by, byh, bx,
        bxh, ky, kyh, kx, kxh, device_config);
    int64_t const store_idx = t;
    if (storage_bf16_h) {
      __nv_bfloat16 *const dey_store_t =
          dey_store != nullptr
              ? (__nv_bfloat16 *)dey_store + store_idx * store_size
              : nullptr;
      __nv_bfloat16 *const dcurl_store_t =
          dcurl_store != nullptr
              ? (__nv_bfloat16 *)dcurl_store + store_idx * store_size
              : nullptr;
      born_tangent_kernel_e_from_snapshots<__nv_bfloat16>
          <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
              ca, cb, dca, dcb, dhx, dhz, dey, dm_hx_z, dm_hz_x,
              (const __nv_bfloat16 *)ey_store +
                  store_idx * background_store_size,
              (const __nv_bfloat16 *)curl_store +
                  store_idx * background_store_size,
              dey_store_t, dcurl_store_t, ay, ayh, ax, axh, by, byh, bx, bxh,
              ky, kyh, kx, kxh, background_n_shots_h, device_config);
    } else {
      TIDE_DTYPE *const dey_store_t =
          dey_store != nullptr
              ? (TIDE_DTYPE *)dey_store + store_idx * store_size
              : nullptr;
      TIDE_DTYPE *const dcurl_store_t =
          dcurl_store != nullptr
              ? (TIDE_DTYPE *)dcurl_store + store_idx * store_size
              : nullptr;
      born_tangent_kernel_e_from_snapshots<TIDE_DTYPE>
          <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
              ca, cb, dca, dcb, dhx, dhz, dey, dm_hx_z, dm_hz_x,
              (const TIDE_DTYPE *)ey_store +
                  store_idx * background_store_size,
              (const TIDE_DTYPE *)curl_store +
                  store_idx * background_store_size,
              dey_store_t, dcurl_store_t, ay, ayh, ax, axh, by, byh, bx, bxh,
              ky, kyh, kx, kxh, background_n_shots_h, device_config);
    }
    if (n_sources_per_shot_h > 0) {
      add_sources_ey<<<launch_cfg.dimGridSources, launch_cfg.dimBlockSources, 0,
                       stream_compute>>>(
          dey, df + t * n_shots_h * n_sources_per_shot_h, sources_i,
          device_config);
    }
    if (n_receivers_per_shot_h > 0) {
      record_receivers_ey<<<launch_cfg.dimGridReceivers,
                            launch_cfg.dimBlockReceivers, 0,
                            stream_compute>>>(
          r + t * n_shots_h * n_receivers_per_shot_h, dey, receivers_i,
          device_config);
    }
  }
  tide::cuda_check_or_abort(cudaPeekAtLastError(), __FILE__, __LINE__);
}

extern "C" void FUNC(born_backward)(
    TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
    TIDE_DTYPE const *const cq, TIDE_DTYPE const *const grad_r,
    TIDE_DTYPE *const lambda_ey, TIDE_DTYPE *const lambda_hx,
    TIDE_DTYPE *const lambda_hz, TIDE_DTYPE *const m_lambda_ey_x,
    TIDE_DTYPE *const m_lambda_ey_z, TIDE_DTYPE *const m_lambda_hx_z,
    TIDE_DTYPE *const m_lambda_hz_x, void *const ey_store_1,
    void *const ey_store_3, char const *const *const ey_filenames,
    void *const curl_store_1, void *const curl_store_3,
    char const *const *const curl_filenames, TIDE_DTYPE *const grad_f,
    TIDE_DTYPE *const grad_ca, TIDE_DTYPE *const grad_cb,
    TIDE_DTYPE *const grad_ca_shot, TIDE_DTYPE *const grad_cb_shot,
    TIDE_DTYPE *const work_x, TIDE_DTYPE *const work_z,
    TIDE_DTYPE const *const ay, TIDE_DTYPE const *const by,
    TIDE_DTYPE const *const ayh, TIDE_DTYPE const *const byh,
    TIDE_DTYPE const *const ax, TIDE_DTYPE const *const bx,
    TIDE_DTYPE const *const axh, TIDE_DTYPE const *const bxh,
    TIDE_DTYPE const *const ky, TIDE_DTYPE const *const kyh,
    TIDE_DTYPE const *const kx, TIDE_DTYPE const *const kxh,
    int64_t const *const sources_i, int64_t const *const receivers_i,
    tide_scalar_t const rdy_h, tide_scalar_t const rdx_h,
    tide_scalar_t const dt_h, int64_t const nt, int64_t const n_shots_h,
    int64_t const ny_h, int64_t const nx_h, int64_t const n_sources_per_shot_h,
    int64_t const n_receivers_per_shot_h, int64_t const step_ratio_h,
    int64_t const storage_mode_h, int64_t const storage_format_h,
    int64_t const shot_bytes_uncomp_h,
    bool const ca_requires_grad, bool const cb_requires_grad,
    bool const ca_batched_h, bool const cb_batched_h, bool const cq_batched_h,
    int64_t const start_t, int64_t const pml_y0_h, int64_t const pml_x0_h,
    int64_t const pml_y1_h, int64_t const pml_x1_h, int64_t const n_threads,
    int64_t const device, void *const compute_stream_handle,
    void *const storage_stream_handle) {

  cudaSetDevice(device);
  (void)dt_h;
  (void)n_threads;
  (void)work_x;
  (void)work_z;
  cudaStream_t const stream_compute =
      resolve_cuda_stream(compute_stream_handle);

  int64_t const shot_numel_h = ny_h * nx_h;
  size_t const bytes_per_step_store =
      (size_t)shot_bytes_uncomp_h * (size_t)n_shots_h;
  bool const storage_bf16_h =
      (!kFieldIsHalf) && (storage_format_h == STORAGE_FORMAT_BF16);
  TMDeviceConfig const device_config = make_tm_device_config(
      rdy_h, rdx_h, n_shots_h, ny_h, nx_h, shot_numel_h,
      n_sources_per_shot_h, n_receivers_per_shot_h, pml_y0_h, pml_x0_h,
      pml_y1_h, pml_x1_h, ca_batched_h, cb_batched_h, cq_batched_h);

  TMForwardLaunchConfig const launch_cfg = make_tm_forward_launch_config(
      n_shots_h, ny_h, nx_h, n_sources_per_shot_h, n_receivers_per_shot_h);

  if (ca_requires_grad && !ca_batched_h) {
    tide::cuda_check_or_abort(
        cudaMemsetAsync(grad_ca_shot, 0,
                        (size_t)n_shots_h * (size_t)shot_numel_h *
                            sizeof(TIDE_DTYPE),
                        stream_compute),
        __FILE__, __LINE__);
  }
  if (cb_requires_grad && !cb_batched_h) {
    tide::cuda_check_or_abort(
        cudaMemsetAsync(grad_cb_shot, 0,
                        (size_t)n_shots_h * (size_t)shot_numel_h *
                            sizeof(TIDE_DTYPE),
                        stream_compute),
        __FILE__, __LINE__);
  }



  for (int64_t t = start_t - 1; t >= start_t - nt; --t) {

    int64_t const store_idx = t / step_ratio_h;
    bool const do_grad = (t % step_ratio_h) == 0;
    bool const grad_ey = do_grad && ca_requires_grad;
    bool const grad_curl = do_grad && cb_requires_grad;
    bool const want_load = grad_ey || grad_curl;

    size_t const store1_offset =
        storage_offset_bytes(store_idx, bytes_per_step_store);

    void *__restrict const ey_store_1_t = (uint8_t *)ey_store_1 + store1_offset;
    void *__restrict const curl_store_1_t =
        (uint8_t *)curl_store_1 + store1_offset;


    forward_kernel_h<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                       stream_compute>>>(
        cq, lambda_ey, lambda_hx, lambda_hz, m_lambda_ey_x, m_lambda_ey_z, ay,
        ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx, kxh, device_config);
    forward_kernel_e<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                       stream_compute>>>(
        ca, cb, lambda_hx, lambda_hz, lambda_ey, m_lambda_hx_z,
        m_lambda_hz_x, ay, ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx, kxh,
        device_config);

    if (n_receivers_per_shot_h > 0) {
      add_adjoint_sources_ey<<<launch_cfg.dimGridReceivers,
                               launch_cfg.dimBlockReceivers, 0,
                               stream_compute>>>(
          lambda_ey, grad_r + t * n_shots_h * n_receivers_per_shot_h,
          receivers_i, device_config);
    }
    if (n_sources_per_shot_h > 0) {
      record_adjoint_at_sources<<<launch_cfg.dimGridSources,
                                  launch_cfg.dimBlockSources, 0,
                                  stream_compute>>>(
          grad_f + t * n_shots_h * n_sources_per_shot_h, lambda_ey, sources_i,
          device_config);
    }


    if (grad_ey || grad_curl) {
      if (storage_bf16_h) {
        launch_coeff_grad_kernel<__nv_bfloat16>(
            launch_cfg, stream_compute, device_config, lambda_ey,
            grad_ey ? (__nv_bfloat16 const *)ey_store_1_t : nullptr,
            grad_curl ? (__nv_bfloat16 const *)curl_store_1_t : nullptr,
            grad_ca_shot, grad_cb_shot, grad_ey, grad_curl, step_ratio_h,
            n_shots_h);
      } else {
        launch_coeff_grad_kernel<TIDE_DTYPE>(
            launch_cfg, stream_compute, device_config, lambda_ey,
            grad_ey ? (TIDE_DTYPE const *)ey_store_1_t : nullptr,
            grad_curl ? (TIDE_DTYPE const *)curl_store_1_t : nullptr,
            grad_ca_shot, grad_cb_shot, grad_ey, grad_curl, step_ratio_h,
            n_shots_h);
      }
    }


  }


  dim3 dimBlock_combine(32, 32, 1);
  dim3 dimGrid_combine(
      (nx_h - 2 * kFdPad + dimBlock_combine.x - 1) / dimBlock_combine.x,
      (ny_h - 2 * kFdPad + dimBlock_combine.y - 1) / dimBlock_combine.y, 1);
  if (ca_requires_grad) {
    if (!ca_batched_h) {
      combine_grad<<<dimGrid_combine, dimBlock_combine, 0, stream_compute>>>(
          grad_ca, grad_ca_shot, device_config);
    } else {
      add_inplace<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
          grad_ca, grad_ca_shot, device_config);
    }
  }
  if (cb_requires_grad) {
    if (!cb_batched_h) {
      combine_grad<<<dimGrid_combine, dimBlock_combine, 0, stream_compute>>>(
          grad_cb, grad_cb_shot, device_config);
    } else {
      add_inplace<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
          grad_cb, grad_cb_shot, device_config);
    }
  }

  tide::cuda_check_or_abort(cudaPeekAtLastError(), __FILE__, __LINE__);
}

extern "C" void FUNC(background_vjp_reuse)(
    TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
    TIDE_DTYPE const *const cq, TIDE_DTYPE const *const grad_r,
    TIDE_DTYPE *const lambda_ey, TIDE_DTYPE *const lambda_hx,
    TIDE_DTYPE *const lambda_hz, TIDE_DTYPE *const m_lambda_ey_x,
    TIDE_DTYPE *const m_lambda_ey_z, TIDE_DTYPE *const m_lambda_hx_z,
    TIDE_DTYPE *const m_lambda_hz_x,
    TIDE_DTYPE *const adjoint_memory_scratch, void *const ey_store_1,
    void *const ey_store_3, char const *const *const ey_filenames,
    void *const curl_store_1, void *const curl_store_3,
    char const *const *const curl_filenames, TIDE_DTYPE *const grad_f,
    TIDE_DTYPE *const grad_ca, TIDE_DTYPE *const grad_cb,
    TIDE_DTYPE
        *const grad_ca_shot, // [n_shots, ny, nx] - per-shot gradient workspace
    TIDE_DTYPE
        *const grad_cb_shot, // [n_shots, ny, nx] - per-shot gradient workspace
    TIDE_DTYPE const *const ay, TIDE_DTYPE const *const by,
    TIDE_DTYPE const *const ayh, TIDE_DTYPE const *const byh,
    TIDE_DTYPE const *const ax, TIDE_DTYPE const *const bx,
    TIDE_DTYPE const *const axh, TIDE_DTYPE const *const bxh,
    TIDE_DTYPE const *const ky, TIDE_DTYPE const *const kyh,
    TIDE_DTYPE const *const kx, TIDE_DTYPE const *const kxh,
    int64_t const *const sources_i, int64_t const *const receivers_i,
    tide_scalar_t const rdy_h, tide_scalar_t const rdx_h,
    tide_scalar_t const dt_h,
    int64_t const nt, int64_t const n_shots_h, int64_t const ny_h,
    int64_t const nx_h, int64_t const n_sources_per_shot_h,
    int64_t const n_receivers_per_shot_h, int64_t const step_ratio_h,
    int64_t const storage_mode_h, int64_t const storage_format_h,
    int64_t const shot_bytes_uncomp_h,
    int64_t const background_n_shots_h,
    bool const ca_requires_grad, bool const cb_requires_grad,
    bool const physical_snapshots, bool const ca_batched_h,
    bool const cb_batched_h, bool const cq_batched_h,
    int64_t const start_t, int64_t const pml_y0_h, int64_t const pml_x0_h,
    int64_t const pml_y1_h, int64_t const pml_x1_h, int64_t const n_threads,
    int64_t const device, void *const compute_stream_handle,
    void *const storage_stream_handle) {

  cudaSetDevice(device);
  (void)dt_h;
  (void)n_threads;
  cudaStream_t const stream_compute =
      resolve_cuda_stream(compute_stream_handle);

  int64_t const shot_numel_h = ny_h * nx_h;
  if (background_n_shots_h <= 0 || n_shots_h % background_n_shots_h != 0) {
    fprintf(stderr,
            "TM2D backward requires execution shots to be a positive multiple "
            "of background shots.\n");
    abort();
  }
  size_t const bytes_per_step_store =
      (size_t)shot_bytes_uncomp_h * (size_t)background_n_shots_h;
  bool const storage_bf16_h =
      (!kFieldIsHalf) && (storage_format_h == STORAGE_FORMAT_BF16);
  TMDeviceConfig const device_config = make_tm_device_config(
      rdy_h, rdx_h, n_shots_h, ny_h, nx_h, shot_numel_h,
      n_sources_per_shot_h, n_receivers_per_shot_h, pml_y0_h, pml_x0_h,
      pml_y1_h, pml_x1_h, ca_batched_h, cb_batched_h, cq_batched_h);

  TMForwardLaunchConfig const launch_cfg = make_tm_forward_launch_config(
      n_shots_h, ny_h, nx_h, n_sources_per_shot_h, n_receivers_per_shot_h);
  size_t const adjoint_state_numel = (size_t)n_shots_h * shot_numel_h;
  size_t const adjoint_state_bytes =
      adjoint_state_numel * sizeof(TIDE_DTYPE);
  TIDE_DTYPE *current_m_ey_x = m_lambda_ey_x;
  TIDE_DTYPE *current_m_ey_z = m_lambda_ey_z;
  TIDE_DTYPE *current_m_hx_z = m_lambda_hx_z;
  TIDE_DTYPE *current_m_hz_x = m_lambda_hz_x;
  TIDE_DTYPE *next_m_ey_x = adjoint_memory_scratch;
  TIDE_DTYPE *next_m_ey_z = adjoint_memory_scratch + adjoint_state_numel;
  TIDE_DTYPE *next_m_hx_z = adjoint_memory_scratch + 2 * adjoint_state_numel;
  TIDE_DTYPE *next_m_hz_x = adjoint_memory_scratch + 3 * adjoint_state_numel;
  tide::cuda_check_or_abort(
      cudaMemsetAsync(adjoint_memory_scratch, 0, 4 * adjoint_state_bytes,
                      stream_compute),
      __FILE__, __LINE__);



  // Time reversed loop
  for (int64_t t = start_t - 1; t >= start_t - nt; --t) {

    int64_t const store_idx = t / step_ratio_h;
    bool const do_grad = (t % step_ratio_h) == 0;
    bool const grad_ey = do_grad && ca_requires_grad;
    bool const grad_curl = do_grad && cb_requires_grad;
    bool const want_load = grad_ey || grad_curl;

    size_t const store1_offset =
        storage_offset_bytes(store_idx, bytes_per_step_store);

    void *__restrict const ey_store_1_t = (uint8_t *)ey_store_1 + store1_offset;

    void *__restrict const curl_store_1_t =
        (uint8_t *)curl_store_1 + store1_offset;


    launch_backward_step_fused(
        launch_cfg, stream_compute, device_config, ca, cb, cq, lambda_ey,
        lambda_hx, lambda_hz, current_m_ey_x, current_m_ey_z, current_m_hx_z,
        current_m_hz_x, next_m_ey_x, next_m_ey_z, next_m_hx_z, next_m_hz_x,
        ay, by, ayh, byh, ax, bx, axh, bxh, ky, kyh, kx, kxh);

    if (n_receivers_per_shot_h > 0) {
      add_adjoint_sources_ey<<<launch_cfg.dimGridReceivers,
                               launch_cfg.dimBlockReceivers, 0,
                               stream_compute>>>(
          lambda_ey, grad_r + t * n_shots_h * n_receivers_per_shot_h,
          receivers_i, device_config);
    }

    if (n_sources_per_shot_h > 0) {
      record_adjoint_at_sources<<<launch_cfg.dimGridSources,
                                  launch_cfg.dimBlockSources, 0,
                                  stream_compute>>>(
          grad_f + t * n_shots_h * n_sources_per_shot_h, lambda_ey, sources_i,
          device_config);
    }


    if (grad_ey || grad_curl) {
      bool const map_store_shots = background_n_shots_h != n_shots_h;
      if (storage_bf16_h) {
        if (physical_snapshots) {
          launch_physical_grad_kernel<__nv_bfloat16>(
              launch_cfg, stream_compute, device_config, lambda_ey,
              grad_ey ? (__nv_bfloat16 const *)ey_store_1_t : nullptr,
              grad_curl ? (__nv_bfloat16 const *)curl_store_1_t : nullptr, cb,
              grad_ca_shot, grad_cb_shot, grad_ey, grad_curl, cb_batched_h,
              (TIDE_DTYPE)dt_h, step_ratio_h, background_n_shots_h,
              map_store_shots);
        } else {
          launch_coeff_grad_kernel<__nv_bfloat16>(
              launch_cfg, stream_compute, device_config, lambda_ey,
              grad_ey ? (__nv_bfloat16 const *)ey_store_1_t : nullptr,
              grad_curl ? (__nv_bfloat16 const *)curl_store_1_t : nullptr,
              grad_ca_shot, grad_cb_shot, grad_ey, grad_curl, step_ratio_h,
              background_n_shots_h, map_store_shots);
        }
      } else if (physical_snapshots) {
        launch_physical_grad_kernel<TIDE_DTYPE>(
            launch_cfg, stream_compute, device_config, lambda_ey,
            grad_ey ? (TIDE_DTYPE const *)ey_store_1_t : nullptr,
            grad_curl ? (TIDE_DTYPE const *)curl_store_1_t : nullptr, cb,
            grad_ca_shot, grad_cb_shot, grad_ey, grad_curl, cb_batched_h,
            (TIDE_DTYPE)dt_h, step_ratio_h, background_n_shots_h,
            map_store_shots);
      } else {
        launch_coeff_grad_kernel<TIDE_DTYPE>(
            launch_cfg, stream_compute, device_config, lambda_ey,
            grad_ey ? (TIDE_DTYPE const *)ey_store_1_t : nullptr,
            grad_curl ? (TIDE_DTYPE const *)curl_store_1_t : nullptr,
            grad_ca_shot, grad_cb_shot, grad_ey, grad_curl, step_ratio_h,
            background_n_shots_h, map_store_shots);
      }
    }



  }
  copy_adjoint_memory_if_needed(
      stream_compute, adjoint_state_bytes, m_lambda_ey_x, m_lambda_ey_z,
      m_lambda_hx_z, m_lambda_hz_x, current_m_ey_x, current_m_ey_z,
      current_m_hx_z, current_m_hz_x);

  // Combine per-shot gradients (only if not batched - batched case keeps
  // per-shot grads)
  dim3 dimBlock_combine(32, 32, 1);
  dim3 dimGrid_combine(
      (nx_h - 2 * kFdPad + dimBlock_combine.x - 1) / dimBlock_combine.x,
      (ny_h - 2 * kFdPad + dimBlock_combine.y - 1) / dimBlock_combine.y, 1);

  if (ca_requires_grad) {
    if (!ca_batched_h) {
      combine_grad<<<dimGrid_combine, dimBlock_combine, 0, stream_compute>>>(
          grad_ca, grad_ca_shot, device_config);
    } else {
      add_inplace<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
          grad_ca, grad_ca_shot, device_config);
    }
  }
  if (cb_requires_grad) {
    if (!cb_batched_h) {
      combine_grad<<<dimGrid_combine, dimBlock_combine, 0, stream_compute>>>(
          grad_cb, grad_cb_shot, device_config);
    } else {
      add_inplace<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
          grad_cb, grad_cb_shot, device_config);
    }
  }

  tide::cuda_check_or_abort(cudaPeekAtLastError(), __FILE__, __LINE__);
}

// Preserve the historical background backward ABI. Reusable linearizations
// use the dedicated background_vjp_reuse symbol above, while ordinary forward
// autograd callers continue to resolve this unchanged entry point.
extern "C" void FUNC(backward)(
    TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
    TIDE_DTYPE const *const cq, TIDE_DTYPE const *const grad_r,
    TIDE_DTYPE *const lambda_ey, TIDE_DTYPE *const lambda_hx,
    TIDE_DTYPE *const lambda_hz, TIDE_DTYPE *const m_lambda_ey_x,
    TIDE_DTYPE *const m_lambda_ey_z, TIDE_DTYPE *const m_lambda_hx_z,
    TIDE_DTYPE *const m_lambda_hz_x,
    TIDE_DTYPE *const adjoint_memory_scratch, void *const ey_store_1,
    void *const ey_store_3, char const *const *const ey_filenames,
    void *const curl_store_1, void *const curl_store_3,
    char const *const *const curl_filenames, TIDE_DTYPE *const grad_f,
    TIDE_DTYPE *const grad_ca, TIDE_DTYPE *const grad_cb,
    TIDE_DTYPE *const grad_ca_shot, TIDE_DTYPE *const grad_cb_shot,
    TIDE_DTYPE const *const ay, TIDE_DTYPE const *const by,
    TIDE_DTYPE const *const ayh, TIDE_DTYPE const *const byh,
    TIDE_DTYPE const *const ax, TIDE_DTYPE const *const bx,
    TIDE_DTYPE const *const axh, TIDE_DTYPE const *const bxh,
    TIDE_DTYPE const *const ky, TIDE_DTYPE const *const kyh,
    TIDE_DTYPE const *const kx, TIDE_DTYPE const *const kxh,
    int64_t const *const sources_i, int64_t const *const receivers_i,
    tide_scalar_t const rdy_h, tide_scalar_t const rdx_h,
    tide_scalar_t const dt_h, int64_t const nt, int64_t const n_shots_h,
    int64_t const ny_h, int64_t const nx_h, int64_t const n_sources_per_shot_h,
    int64_t const n_receivers_per_shot_h, int64_t const step_ratio_h,
    int64_t const storage_mode_h, int64_t const storage_format_h,
    int64_t const shot_bytes_uncomp_h, bool const ca_requires_grad,
    bool const cb_requires_grad, bool const physical_snapshots,
    bool const ca_batched_h, bool const cb_batched_h, bool const cq_batched_h,
    int64_t const start_t,
    int64_t const pml_y0_h, int64_t const pml_x0_h,
    int64_t const pml_y1_h, int64_t const pml_x1_h, int64_t const n_threads,
    int64_t const device, void *const compute_stream_handle,
    void *const storage_stream_handle) {
  FUNC(background_vjp_reuse)(
      ca, cb, cq, grad_r, lambda_ey, lambda_hx, lambda_hz, m_lambda_ey_x,
      m_lambda_ey_z, m_lambda_hx_z, m_lambda_hz_x, adjoint_memory_scratch,
      ey_store_1, ey_store_3, ey_filenames, curl_store_1, curl_store_3,
      curl_filenames, grad_f, grad_ca, grad_cb, grad_ca_shot, grad_cb_shot, ay,
      by, ayh, byh, ax, bx, axh, bxh,
      ky, kyh, kx, kxh, sources_i, receivers_i, rdy_h, rdx_h, dt_h, nt,
      n_shots_h, ny_h, nx_h, n_sources_per_shot_h, n_receivers_per_shot_h,
      step_ratio_h, storage_mode_h, storage_format_h, shot_bytes_uncomp_h,
      n_shots_h, ca_requires_grad, cb_requires_grad, physical_snapshots,
      ca_batched_h, cb_batched_h,
      cq_batched_h, start_t, pml_y0_h, pml_x0_h, pml_y1_h, pml_x1_h,
      n_threads, device, compute_stream_handle, storage_stream_handle);
}

extern "C" void FUNC(born_backward_bggrad)(
    TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
    TIDE_DTYPE const *const cq, TIDE_DTYPE const *const dca,
    TIDE_DTYPE const *const dcb, TIDE_DTYPE const *const f0,
    TIDE_DTYPE const *const df, TIDE_DTYPE const *const grad_r,
    TIDE_DTYPE const *const grad_background_r,
    TIDE_DTYPE *const ey_store_1, void *const ey_store_3,
    char const *const *const ey_filenames, TIDE_DTYPE *const curl_store_1,
    void *const curl_store_3, char const *const *const curl_filenames,
    void const *const dey_store, void const *const dcurl_store,
    void *const lambda_store, int64_t const background_n_shots_h,
    TIDE_DTYPE *const ey, TIDE_DTYPE *const hx, TIDE_DTYPE *const hz,
    TIDE_DTYPE *const dey, TIDE_DTYPE *const dhx, TIDE_DTYPE *const dhz,
    TIDE_DTYPE *const grad_f0, TIDE_DTYPE *const grad_df,
    TIDE_DTYPE *const grad_ca, TIDE_DTYPE *const grad_cb,
    TIDE_DTYPE *const grad_dca, TIDE_DTYPE *const grad_dcb,
    TIDE_DTYPE *const m_lambda_ey_x, TIDE_DTYPE *const m_lambda_ey_z,
    TIDE_DTYPE *const m_lambda_hx_z, TIDE_DTYPE *const m_lambda_hz_x,
    TIDE_DTYPE *const m_eta_ey_x, TIDE_DTYPE *const m_eta_ey_z,
    TIDE_DTYPE *const m_eta_hx_z, TIDE_DTYPE *const m_eta_hz_x,
    TIDE_DTYPE *const eta_source_old, TIDE_DTYPE *const work_eta_x,
    TIDE_DTYPE *const work_eta_z, TIDE_DTYPE *const grad_ca_shot,
    TIDE_DTYPE *const grad_cb_shot, TIDE_DTYPE *const grad_dca_shot,
    TIDE_DTYPE *const grad_dcb_shot,
    TIDE_DTYPE *const adjoint_memory_scratch,
    TIDE_DTYPE const *const ay, TIDE_DTYPE const *const by,
    TIDE_DTYPE const *const ayh, TIDE_DTYPE const *const byh,
    TIDE_DTYPE const *const ax, TIDE_DTYPE const *const bx,
    TIDE_DTYPE const *const axh, TIDE_DTYPE const *const bxh,
    TIDE_DTYPE const *const ky, TIDE_DTYPE const *const kyh,
    TIDE_DTYPE const *const kx, TIDE_DTYPE const *const kxh,
    int64_t const *const sources_i, int64_t const *const receivers_i,
    tide_scalar_t const rdy_h, tide_scalar_t const rdx_h,
    tide_scalar_t const dt_h, int64_t const nt, int64_t const n_shots_h,
    int64_t const ny_h, int64_t const nx_h, int64_t const n_sources_per_shot_h,
    int64_t const n_receivers_per_shot_h, int64_t const step_ratio_h,
    int64_t const storage_mode_h, int64_t const storage_format_h,
    int64_t const shot_bytes_uncomp_h, bool const ca_requires_grad,
    bool const cb_requires_grad, bool const capture_background_adjoint,
    bool const reuse_background_adjoint, bool const ca_batched_h,
    bool const cb_batched_h, bool const cq_batched_h, int64_t const start_t,
    int64_t const pml_y0_h, int64_t const pml_x0_h, int64_t const pml_y1_h,
    int64_t const pml_x1_h, int64_t const n_threads, int64_t const device,
    void *const compute_stream_handle, void *const storage_stream_handle) {

  cudaSetDevice(device);
  (void)dt_h;
  (void)n_threads;
  (void)f0;
  (void)df;
  (void)ey_store_3;
  (void)curl_store_3;
  (void)ey_filenames;
  (void)curl_filenames;
  (void)storage_stream_handle;
  cudaStream_t const stream_compute =
      resolve_cuda_stream(compute_stream_handle);

  if (storage_mode_h != STORAGE_DEVICE) {
    std::fprintf(stderr,
                 "born_backward_bggrad currently supports storage_mode='device' "
                 "only in the TM2D CUDA prototype.\n");
    std::abort();
  }
  if (!ca_requires_grad || !cb_requires_grad) {
    std::fprintf(stderr,
                 "born_backward_bggrad requires both Ey and curl snapshots in "
                 "the current TM2D CUDA prototype.\n");
    std::abort();
  }
  if (dey_store == nullptr || dcurl_store == nullptr) {
    std::fprintf(stderr,
                 "born_backward_bggrad requires explicit scattered snapshots.\n");
    std::abort();
  }
  if ((capture_background_adjoint || reuse_background_adjoint) &&
      lambda_store == nullptr) {
    std::fprintf(
        stderr,
        "born_backward_bggrad requires lambda storage when capturing or reusing "
        "the background adjoint.\n");
    std::abort();
  }
  if (capture_background_adjoint && reuse_background_adjoint) {
    std::fprintf(stderr,
                 "born_backward_bggrad cannot capture and reuse the background "
                 "adjoint in the same pass.\n");
    std::abort();
  }

  int64_t const shot_numel_h = ny_h * nx_h;
  int64_t const store_size = n_shots_h * shot_numel_h;
  int64_t const background_store_size =
      background_n_shots_h * shot_numel_h;
  bool const storage_bf16_h =
      (!kFieldIsHalf) && (storage_format_h == STORAGE_FORMAT_BF16);

  TMDeviceConfig const device_config = make_tm_device_config(
      rdy_h, rdx_h, n_shots_h, ny_h, nx_h, shot_numel_h,
      n_sources_per_shot_h, n_receivers_per_shot_h, pml_y0_h, pml_x0_h,
      pml_y1_h, pml_x1_h, ca_batched_h, cb_batched_h, cq_batched_h);

  TMForwardLaunchConfig const launch_cfg = make_tm_forward_launch_config(
      n_shots_h, ny_h, nx_h, n_sources_per_shot_h, n_receivers_per_shot_h);
  size_t const adjoint_state_numel = (size_t)store_size;
  size_t const adjoint_state_bytes =
      adjoint_state_numel * sizeof(TIDE_DTYPE);
  TIDE_DTYPE *current_m_ey_x = m_lambda_ey_x;
  TIDE_DTYPE *current_m_ey_z = m_lambda_ey_z;
  TIDE_DTYPE *current_m_hx_z = m_lambda_hx_z;
  TIDE_DTYPE *current_m_hz_x = m_lambda_hz_x;
  TIDE_DTYPE *next_m_ey_x = adjoint_memory_scratch;
  TIDE_DTYPE *next_m_ey_z = adjoint_memory_scratch + adjoint_state_numel;
  TIDE_DTYPE *next_m_hx_z = adjoint_memory_scratch + 2 * adjoint_state_numel;
  TIDE_DTYPE *next_m_hz_x = adjoint_memory_scratch + 3 * adjoint_state_numel;
  TIDE_DTYPE *current_eta_m_ey_x = m_eta_ey_x;
  TIDE_DTYPE *current_eta_m_ey_z = m_eta_ey_z;
  TIDE_DTYPE *current_eta_m_hx_z = m_eta_hx_z;
  TIDE_DTYPE *current_eta_m_hz_x = m_eta_hz_x;
  TIDE_DTYPE *next_eta_m_ey_x =
      adjoint_memory_scratch + 4 * adjoint_state_numel;
  TIDE_DTYPE *next_eta_m_ey_z =
      adjoint_memory_scratch + 5 * adjoint_state_numel;
  TIDE_DTYPE *next_eta_m_hx_z =
      adjoint_memory_scratch + 6 * adjoint_state_numel;
  TIDE_DTYPE *next_eta_m_hz_x =
      adjoint_memory_scratch + 7 * adjoint_state_numel;
  tide::cuda_check_or_abort(
      cudaMemsetAsync(adjoint_memory_scratch, 0, 8 * adjoint_state_bytes,
                      stream_compute),
      __FILE__, __LINE__);
  dim3 const dimBlock = launch_cfg.dimBlock;
  int64_t interior_x_begin = pml_x0_h + kFdPad;
  int64_t interior_x_end = pml_x1_h - kFdPad;
  int64_t interior_y_begin = pml_y0_h + kFdPad;
  int64_t interior_y_end = pml_y1_h - kFdPad;
  if (interior_x_begin < kFdPad)
    interior_x_begin = kFdPad;
  if (interior_y_begin < kFdPad)
    interior_y_begin = kFdPad;
  int64_t const domain_x_end = nx_h - kFdPad + 1;
  int64_t const domain_y_end = ny_h - kFdPad + 1;
  if (interior_x_end > domain_x_end)
    interior_x_end = domain_x_end;
  if (interior_y_end > domain_y_end)
    interior_y_end = domain_y_end;
  int64_t const domain_x_begin = kFdPad;
  int64_t const domain_y_begin = kFdPad;
  bool const has_interior =
      interior_x_begin < interior_x_end && interior_y_begin < interior_y_end;
  dim3 dimGridInterior(1, 1, to_dim_u32(n_shots_h));
  if (has_interior) {
    int64_t const interior_gridx =
        (interior_x_end - interior_x_begin + dimBlock.x - 1) / dimBlock.x;
    int64_t const interior_gridy =
        (interior_y_end - interior_y_begin + dimBlock.y - 1) / dimBlock.y;
    dimGridInterior =
        dim3(to_dim_u32(interior_gridx), to_dim_u32(interior_gridy),
             to_dim_u32(n_shots_h));
  }
  BoundaryLaunchLayout const boundary_layout = make_boundary_launch_layout(
      domain_y_begin, domain_y_end, domain_x_begin, domain_x_end,
      interior_y_begin, interior_y_end, interior_x_begin, interior_x_end,
      has_interior);
  dim3 dimBlockBoundary(256, 1, 1);
  dim3 dimGridBoundary(1, to_dim_u32(n_shots_h), 1);
  if (boundary_layout.total_count > 0) {
    dimGridBoundary.x =
        (boundary_layout.total_count + dimBlockBoundary.x - 1) /
        dimBlockBoundary.x;
  }
  dim3 dimBlock_combine(32, 32, 1);
  dim3 dimGrid_combine(
      (nx_h - 2 * kFdPad + dimBlock_combine.x - 1) / dimBlock_combine.x,
      (ny_h - 2 * kFdPad + dimBlock_combine.y - 1) / dimBlock_combine.y, 1);

  auto zero_tensor = [&](TIDE_DTYPE *ptr, size_t count) {
    tide::cuda_check_or_abort(
        cudaMemsetAsync(ptr, 0, count * sizeof(TIDE_DTYPE), stream_compute),
        __FILE__, __LINE__);
  };

  TIDE_DTYPE *lambda_ey = ey;
  TIDE_DTYPE *lambda_hx = hx;
  TIDE_DTYPE *lambda_hz = hz;
  TIDE_DTYPE *eta_ey = dey;
  TIDE_DTYPE *eta_hx = dhx;
  TIDE_DTYPE *eta_hz = dhz;
  zero_tensor(lambda_ey, (size_t)store_size);
  zero_tensor(lambda_hx, (size_t)store_size);
  zero_tensor(lambda_hz, (size_t)store_size);
  zero_tensor(eta_ey, (size_t)store_size);
  zero_tensor(eta_hx, (size_t)store_size);
  zero_tensor(eta_hz, (size_t)store_size);
  zero_tensor(m_lambda_ey_x, (size_t)store_size);
  zero_tensor(m_lambda_ey_z, (size_t)store_size);
  zero_tensor(m_lambda_hx_z, (size_t)store_size);
  zero_tensor(m_lambda_hz_x, (size_t)store_size);
  zero_tensor(m_eta_ey_x, (size_t)store_size);
  zero_tensor(m_eta_ey_z, (size_t)store_size);
  zero_tensor(m_eta_hx_z, (size_t)store_size);
  zero_tensor(m_eta_hz_x, (size_t)store_size);
  zero_tensor(eta_source_old, (size_t)store_size);

  for (int64_t t = start_t - 1; t >= start_t - nt; --t) {
    int64_t const store_idx = t / step_ratio_h;
    bool const do_grad = (t % step_ratio_h) == 0;

    if (reuse_background_adjoint) {
      if (storage_bf16_h) {
        __nv_bfloat16 const *const lambda_store_t =
            (__nv_bfloat16 const *)lambda_store +
            store_idx * background_store_size;
        load_adjoint_snapshot_kernel<__nv_bfloat16>
            <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
                lambda_store_t, lambda_ey, background_n_shots_h,
                device_config);
      } else {
        TIDE_DTYPE const *const lambda_store_t =
            (TIDE_DTYPE const *)lambda_store +
            store_idx * background_store_size;
        load_adjoint_snapshot_kernel<TIDE_DTYPE>
            <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
                lambda_store_t, lambda_ey, background_n_shots_h,
                device_config);
      }
    }

    if (n_receivers_per_shot_h > 0) {
      if (!reuse_background_adjoint) {
        add_adjoint_sources_ey<<<launch_cfg.dimGridReceivers,
                                 launch_cfg.dimBlockReceivers, 0,
                                 stream_compute>>>(
            lambda_ey, grad_r + t * n_shots_h * n_receivers_per_shot_h,
            receivers_i, device_config);
      }
      add_adjoint_sources_ey<<<launch_cfg.dimGridReceivers,
                               launch_cfg.dimBlockReceivers, 0,
                               stream_compute>>>(
          eta_ey,
          grad_background_r +
              t * n_shots_h * n_receivers_per_shot_h,
          receivers_i, device_config);
    }
    if (capture_background_adjoint && do_grad) {
      if (storage_bf16_h) {
        __nv_bfloat16 *const lambda_store_t =
            (__nv_bfloat16 *)lambda_store +
            store_idx * background_store_size;
        store_adjoint_snapshot_kernel<__nv_bfloat16>
            <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
                lambda_ey, lambda_store_t, device_config);
      } else {
        TIDE_DTYPE *const lambda_store_t =
            (TIDE_DTYPE *)lambda_store +
            store_idx * background_store_size;
        store_adjoint_snapshot_kernel<TIDE_DTYPE>
            <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
                lambda_ey, lambda_store_t, device_config);
      }
    }
    // Receiver adjoints and snapshots refer to E(t+1). Reverse E(t) first,
    // inject the Born coupling into H(t+1/2) and its CPML memories, then
    // reverse H(t). Neither E transpose changes the E adjoint itself.
    if (reuse_background_adjoint) {
      backward_kernel_e_adj_fused<<<launch_cfg.dimGrid, launch_cfg.dimBlock,
                                    0, stream_compute>>>(
          cb, eta_ey, eta_hx, eta_hz, current_eta_m_hx_z,
          current_eta_m_hz_x, next_eta_m_hx_z, next_eta_m_hz_x,
          ay, by, ax, bx, ky, kx, device_config);
      swap_adjoint_memory(current_eta_m_hx_z, next_eta_m_hx_z);
      swap_adjoint_memory(current_eta_m_hz_x, next_eta_m_hz_x);
    } else {
      backward_kernel_e_adj_fused_dual<<<launch_cfg.dimGrid,
                                          launch_cfg.dimBlock, 0,
                                          stream_compute>>>(
          cb, lambda_ey, lambda_hx, lambda_hz, current_m_hx_z,
          current_m_hz_x, next_m_hx_z, next_m_hz_x, eta_ey, eta_hx, eta_hz,
          current_eta_m_hx_z, current_eta_m_hz_x, next_eta_m_hx_z,
          next_eta_m_hz_x, ay, by, ax, bx, ky, kx, device_config);
      swap_adjoint_memory(current_m_hx_z, next_m_hx_z);
      swap_adjoint_memory(current_m_hz_x, next_m_hz_x);
      swap_adjoint_memory(current_eta_m_hx_z, next_eta_m_hx_z);
      swap_adjoint_memory(current_eta_m_hz_x, next_eta_m_hz_x);
    }
    if (do_grad) {
      size_t const direct_store_offset =
          (size_t)store_idx * (size_t)shot_bytes_uncomp_h * (size_t)n_shots_h;
      void const *const dey_store_t =
          (uint8_t const *)dey_store + direct_store_offset;
      void const *const dcurl_store_t =
          (uint8_t const *)dcurl_store + direct_store_offset;

      if (storage_bf16_h) {
        born_background_prepare_direct_kernel<__nv_bfloat16>
            <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
                dca, dcb, lambda_ey,
                (__nv_bfloat16 const *)dey_store_t,
                (__nv_bfloat16 const *)dcurl_store_t, grad_ca_shot,
                grad_cb_shot, eta_source_old, work_eta_x, work_eta_z,
                current_eta_m_hz_x, current_eta_m_hx_z, ay, ayh,
                ax, axh, by, byh, bx, bxh, ky, kyh, kx, kxh, step_ratio_h,
                device_config);
      } else {
        born_background_prepare_direct_kernel<TIDE_DTYPE>
            <<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
                dca, dcb, lambda_ey,
                (TIDE_DTYPE const *)dey_store_t,
                (TIDE_DTYPE const *)dcurl_store_t, grad_ca_shot, grad_cb_shot,
                eta_source_old, work_eta_x, work_eta_z,
                current_eta_m_hz_x, current_eta_m_hx_z, ay, ayh, ax, axh, by,
                byh, bx, bxh, ky, kyh, kx, kxh, step_ratio_h, device_config);
      }
      born_backward_apply_e_to_h_kernel<<<launch_cfg.dimGrid,
                                          launch_cfg.dimBlock, 0,
                                          stream_compute>>>(
          work_eta_x, work_eta_z, eta_hx, eta_hz, ay, ayh, ax, axh, by, byh,
          bx, bxh, ky, kyh, kx, kxh, device_config);
      if (storage_bf16_h) {
        __nv_bfloat16 const *const ey_store_t =
            (__nv_bfloat16 const *)ey_store_1 +
            store_idx * background_store_size;
        __nv_bfloat16 const *const curl_store_t =
            (__nv_bfloat16 const *)curl_store_1 +
            store_idx * background_store_size;
        launch_coeff_grad_kernel<__nv_bfloat16>(
            launch_cfg, stream_compute, device_config, lambda_ey, ey_store_t,
            curl_store_t,
            grad_dca_shot, grad_dcb_shot, true, true, step_ratio_h,
            background_n_shots_h, background_n_shots_h != n_shots_h);
      } else {
        TIDE_DTYPE const *const ey_store_t =
            (TIDE_DTYPE const *)ey_store_1 +
            store_idx * background_store_size;
        TIDE_DTYPE const *const curl_store_t =
            (TIDE_DTYPE const *)curl_store_1 +
            store_idx * background_store_size;
        launch_coeff_grad_kernel<TIDE_DTYPE>(
            launch_cfg, stream_compute, device_config, lambda_ey, ey_store_t,
            curl_store_t,
            grad_dca_shot, grad_dcb_shot, true, true, step_ratio_h,
            background_n_shots_h, background_n_shots_h != n_shots_h);
      }
      if (storage_bf16_h) {
        __nv_bfloat16 const *const ey_store_t =
            (__nv_bfloat16 const *)ey_store_1 +
            store_idx * background_store_size;
        __nv_bfloat16 const *const curl_store_t =
            (__nv_bfloat16 const *)curl_store_1 +
            store_idx * background_store_size;
        launch_coeff_grad_kernel<__nv_bfloat16>(
            launch_cfg, stream_compute, device_config, eta_ey, ey_store_t,
            curl_store_t,
            grad_ca_shot, grad_cb_shot, ca_requires_grad, cb_requires_grad,
            step_ratio_h, background_n_shots_h,
            background_n_shots_h != n_shots_h);
      } else {
        TIDE_DTYPE const *const ey_store_t =
            (TIDE_DTYPE const *)ey_store_1 +
            store_idx * background_store_size;
        TIDE_DTYPE const *const curl_store_t =
            (TIDE_DTYPE const *)curl_store_1 +
            store_idx * background_store_size;
        launch_coeff_grad_kernel<TIDE_DTYPE>(
            launch_cfg, stream_compute, device_config, eta_ey, ey_store_t,
            curl_store_t,
            grad_ca_shot, grad_cb_shot, ca_requires_grad, cb_requires_grad,
            step_ratio_h, background_n_shots_h,
            background_n_shots_h != n_shots_h);
      }
    }

    if (n_sources_per_shot_h > 0) {
      record_adjoint_at_sources<<<launch_cfg.dimGridSources,
                                  launch_cfg.dimBlockSources, 0,
                                  stream_compute>>>(
          grad_df + t * n_shots_h * n_sources_per_shot_h, lambda_ey, sources_i,
          device_config);
      record_adjoint_at_sources<<<launch_cfg.dimGridSources,
                                  launch_cfg.dimBlockSources, 0,
                                  stream_compute>>>(
          grad_f0 + t * n_shots_h * n_sources_per_shot_h, eta_ey, sources_i,
          device_config);
    }
    if (reuse_background_adjoint) {
      backward_kernel_h_adj_fused<<<launch_cfg.dimGrid, launch_cfg.dimBlock,
                                    0, stream_compute>>>(
          ca, cq, eta_hx, eta_hz, eta_ey, current_eta_m_ey_x,
          current_eta_m_ey_z, next_eta_m_ey_x, next_eta_m_ey_z,
          ayh, byh, axh, bxh, kyh, kxh, device_config);
      swap_adjoint_memory(current_eta_m_ey_x, next_eta_m_ey_x);
      swap_adjoint_memory(current_eta_m_ey_z, next_eta_m_ey_z);
    } else {
      backward_kernel_h_adj_fused_dual<<<launch_cfg.dimGrid,
                                          launch_cfg.dimBlock, 0,
                                          stream_compute>>>(
          ca, cq, lambda_hx, lambda_hz, lambda_ey, current_m_ey_x,
          current_m_ey_z, next_m_ey_x, next_m_ey_z, eta_hx, eta_hz, eta_ey,
          current_eta_m_ey_x, current_eta_m_ey_z, next_eta_m_ey_x,
          next_eta_m_ey_z, ayh, byh, axh, bxh, kyh, kxh, device_config);
      swap_adjoint_memory(current_m_ey_x, next_m_ey_x);
      swap_adjoint_memory(current_m_ey_z, next_m_ey_z);
      swap_adjoint_memory(current_eta_m_ey_x, next_eta_m_ey_x);
      swap_adjoint_memory(current_eta_m_ey_z, next_eta_m_ey_z);
    }
    add_inplace_and_zero<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0,
                           stream_compute>>>(eta_ey, eta_source_old,
                                             device_config);
  }

  if (!reuse_background_adjoint) {
    copy_adjoint_memory_if_needed(
        stream_compute, adjoint_state_bytes, m_lambda_ey_x, m_lambda_ey_z,
        m_lambda_hx_z, m_lambda_hz_x, current_m_ey_x, current_m_ey_z,
        current_m_hx_z, current_m_hz_x);
  }
  copy_adjoint_memory_if_needed(
      stream_compute, adjoint_state_bytes, m_eta_ey_x, m_eta_ey_z,
      m_eta_hx_z, m_eta_hz_x, current_eta_m_ey_x, current_eta_m_ey_z,
      current_eta_m_hx_z, current_eta_m_hz_x);
  if (!ca_batched_h) {
    combine_grad<<<dimGrid_combine, dimBlock_combine, 0, stream_compute>>>(
        grad_ca, grad_ca_shot, device_config);
    combine_grad<<<dimGrid_combine, dimBlock_combine, 0, stream_compute>>>(
        grad_dca, grad_dca_shot, device_config);
  } else {
    add_inplace<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
        grad_ca, grad_ca_shot, device_config);
    add_inplace<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
        grad_dca, grad_dca_shot, device_config);
  }
  if (!cb_batched_h) {
    combine_grad<<<dimGrid_combine, dimBlock_combine, 0, stream_compute>>>(
        grad_cb, grad_cb_shot, device_config);
    combine_grad<<<dimGrid_combine, dimBlock_combine, 0, stream_compute>>>(
        grad_dcb, grad_dcb_shot, device_config);
  } else {
    add_inplace<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
        grad_cb, grad_cb_shot, device_config);
    add_inplace<<<launch_cfg.dimGrid, launch_cfg.dimBlock, 0, stream_compute>>>(
        grad_dcb, grad_dcb_shot, device_config);
  }

  tide::cuda_check_or_abort(cudaPeekAtLastError(), __FILE__, __LINE__);
  tide::cuda_check_or_abort(cudaStreamSynchronize(stream_compute), __FILE__,
                            __LINE__);
}

#undef TM_BIND_DEVICE_GRID
#undef TM_BIND_DEVICE_SHAPE

#include "maxwell_tm_native_wrapper.inc"

} // namespace FUNC(Inst)
