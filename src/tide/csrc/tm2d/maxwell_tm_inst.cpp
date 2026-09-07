namespace FUNC(Inst) {
constexpr int kFdPad = ::tide::StencilTraits<TIDE_STENCIL>::FD_PAD;
constexpr TIDE_DTYPE kEp0 = (TIDE_DTYPE)8.8541878128e-12;
constexpr TIDE_DTYPE kMu0 = (TIDE_DTYPE)1.2566370614359173e-6;
static inline void clear_work_halo(TIDE_DTYPE *__restrict const work,
                                   int64_t const shot_offset, int64_t const ny,
                                   int64_t const nx) {
  size_t const row_bytes = (size_t)nx * sizeof(TIDE_DTYPE);

  for (int64_t y = 0; y < kFdPad; ++y) {
    memset(work + shot_offset + y * nx, 0, row_bytes);
  }
  for (int64_t y = ny - kFdPad + 1; y < ny; ++y) {
    memset(work + shot_offset + y * nx, 0, row_bytes);
  }

  for (int64_t y = kFdPad; y <= ny - kFdPad; ++y) {
    TIDE_DTYPE *row_ptr = work + shot_offset + y * nx;
    TIDE_OMP_SIMD
    for (int64_t x = 0; x < kFdPad; ++x) {
      row_ptr[x] = (TIDE_DTYPE)0;
    }
    TIDE_OMP_SIMD
    for (int64_t x = nx - kFdPad + 1; x < nx; ++x) {
      row_ptr[x] = (TIDE_DTYPE)0;
    }
  }
}





static void forward_kernel_h(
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const cq_batched) {

  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,   ax,    axh,        by,     byh,    bx,
      bxh,     ky,    kyh,   kx,         kxh,    rdy,    rdx,
      n_shots, ny,    nx,    shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  false, false, cq_batched};

  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_INDEX y;
  TIDE_OMP_INDEX x;

  

  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    for (y = 0; y < ny - kFdPad + 1; ++y) {
      for (x = 0; x < nx - kFdPad + 1; ++x) {
        forward_kernel_h_core<TIDE_DTYPE, TIDE_STENCIL>(
            params, cq, ey, hx, hz, m_ey_x, m_ey_z, y, x, shot_idx);
      }
    }
  }
}

/*
 * Forward E kernel with optional storage for gradient computation
 *
 * When ca_requires_grad or cb_requires_grad is true, stores:
 *   - ey_store: E_y field before update (needed for grad_ca)
 *   - curl_h_store: (dHz/dx - dHx/dz) (needed for grad_cb)
 */
static void forward_kernel_e_with_storage(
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const ca_batched, bool const cb_batched, bool const ca_requires_grad,
    bool const cb_requires_grad, TIDE_DTYPE *__restrict const ey_store,
    TIDE_DTYPE *__restrict const curl_h_store) {

  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,    rdy,    rdx,
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  ca_batched, cb_batched, false};

  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_INDEX y;
  TIDE_OMP_INDEX x;

  

  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    for (y = 0; y < ny - kFdPad + 1; ++y) {
      for (x = 0; x < nx - kFdPad + 1; ++x) {
        forward_kernel_e_with_storage_core<TIDE_DTYPE, TIDE_DTYPE,
                                           TIDE_STENCIL>(
            params, ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ey_store, curl_h_store,
            ca_requires_grad, cb_requires_grad, true, y, x, shot_idx);
      }
    }
  }
}

static void forward_kernel_e_with_storage_bf16(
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const ca_batched, bool const cb_batched, bool const ca_requires_grad,
    bool const cb_requires_grad, tide_bfloat16 *__restrict const ey_store,
    tide_bfloat16 *__restrict const curl_h_store) {

  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,    rdy,    rdx,
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  ca_batched, cb_batched, false};

  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_INDEX y;
  TIDE_OMP_INDEX x;

  

  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    for (y = 0; y < ny - kFdPad + 1; ++y) {
      for (x = 0; x < nx - kFdPad + 1; ++x) {
        forward_kernel_e_with_storage_core<TIDE_DTYPE, tide_bfloat16,
                                           TIDE_STENCIL>(
            params, ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ey_store, curl_h_store,
            ca_requires_grad, cb_requires_grad, true, y, x, shot_idx);
      }
    }
  }
}

static inline void forward_kernel_e_with_storage_dispatch(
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const ca_batched, bool const cb_batched, bool const ca_requires_grad,
    bool const cb_requires_grad, TIDE_DTYPE *__restrict const ey_store,
    TIDE_DTYPE *__restrict const curl_store) {
  forward_kernel_e_with_storage(
      ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ay, ayh, ax, axh, by, byh, bx, bxh,
      ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx, shot_numel, pml_y0, pml_y1,
      pml_x0, pml_x1, ca_batched, cb_batched, ca_requires_grad, cb_requires_grad,
      ey_store, curl_store);
}

static void forward_kernel_e_debye(
    TIDE_DTYPE const *__restrict const ca,
    TIDE_DTYPE const *__restrict const cb,
    TIDE_DTYPE const *__restrict const hx,
    TIDE_DTYPE const *__restrict const hz, TIDE_DTYPE *__restrict const ey,
    TIDE_DTYPE *__restrict const m_hx_z, TIDE_DTYPE *__restrict const m_hz_x,
    TIDE_DTYPE *__restrict const ey_prev,
    TIDE_DTYPE const *__restrict const debye_cp,
    TIDE_DTYPE *__restrict const polarization,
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const ca_batched, bool const cb_batched, int64_t const n_poles) {

  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,    rdy,    rdx,
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  ca_batched, cb_batched, false};

  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_INDEX y;
  TIDE_OMP_INDEX x;
  int const FD_PAD = ::tide::StencilTraits<TIDE_STENCIL>::FD_PAD;

  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    for (y = 0; y < ny - FD_PAD + 1; ++y) {
      for (x = 0; x < nx - FD_PAD + 1; ++x) {
        if (y >= FD_PAD && x >= FD_PAD) {
          int64_t const j = (int64_t)y * nx + (int64_t)x;
          int64_t const i = (int64_t)shot_idx * shot_numel + j;
          ey_prev[i] = ey[i];
          ::tide::forward_kernel_e_core<TIDE_DTYPE, TIDE_STENCIL>(
              params, ca, cb, hx, hz, ey, m_hx_z, m_hz_x, y, x, shot_idx);
          TIDE_DTYPE pol_term = (TIDE_DTYPE)0;
          for (int64_t pole = 0; pole < n_poles; ++pole) {
            int64_t const coeff_idx = pole * shot_numel + j;
            int64_t const pol_idx =
                ((int64_t)shot_idx * n_poles + pole) * shot_numel + j;
            pol_term += debye_cp[coeff_idx] * polarization[pol_idx];
          }
          ey[i] += pol_term;
        }
      }
    }
  }
}

static void update_polarization_debye(
    TIDE_DTYPE const *__restrict const ey_prev,
    TIDE_DTYPE const *__restrict const ey,
    TIDE_DTYPE const *__restrict const debye_a,
    TIDE_DTYPE const *__restrict const debye_b,
    TIDE_DTYPE *__restrict const polarization, int64_t const n_shots,
    int64_t const ny, int64_t const nx, int64_t const shot_numel,
    int64_t const n_poles) {
  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_INDEX pole;
  TIDE_OMP_INDEX j;
  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    for (pole = 0; pole < n_poles; ++pole) {
      for (j = 0; j < shot_numel; ++j) {
        int64_t const field_idx = (int64_t)shot_idx * shot_numel + (int64_t)j;
        int64_t const coeff_idx = (int64_t)pole * shot_numel + (int64_t)j;
        int64_t const pol_idx =
            ((int64_t)shot_idx * n_poles + (int64_t)pole) * shot_numel +
            (int64_t)j;
        polarization[pol_idx] =
            debye_a[coeff_idx] * polarization[pol_idx] +
            debye_b[coeff_idx] * (ey[field_idx] + ey_prev[field_idx]);
      }
    }
  }
}

static inline void forward_kernel_e_with_storage_dispatch(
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const ca_batched, bool const cb_batched, bool const ca_requires_grad,
    bool const cb_requires_grad, tide_bfloat16 *__restrict const ey_store,
    tide_bfloat16 *__restrict const curl_store) {
  forward_kernel_e_with_storage_bf16(
      ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ay, ayh, ax, axh, by, byh, bx, bxh,
      ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx, shot_numel, pml_y0, pml_y1,
      pml_x0, pml_x1, ca_batched, cb_batched, ca_requires_grad, cb_requires_grad,
      ey_store, curl_store);
}

static void born_kernel_e_with_storage(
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const ca_batched, bool const cb_batched, bool const ca_requires_grad,
    bool const cb_requires_grad, TIDE_DTYPE *__restrict const ey_store,
    TIDE_DTYPE *__restrict const curl_h_store,
    TIDE_DTYPE *__restrict const dey_store,
    TIDE_DTYPE *__restrict const dcurl_h_store) {

  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,    rdy,    rdx,
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  ca_batched, cb_batched, false};

  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_INDEX y;
  TIDE_OMP_INDEX x;

  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    for (y = 0; y < ny - kFdPad + 1; ++y) {
      for (x = 0; x < nx - kFdPad + 1; ++x) {
        ::tide::forward_kernel_e_born_with_storage_core<TIDE_DTYPE, TIDE_DTYPE,
                                                        TIDE_STENCIL>(
            params, ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz,
            dey, dm_hx_z, dm_hz_x, ey_store, curl_h_store, dey_store,
            dcurl_h_store, ca_requires_grad, cb_requires_grad, y, x, shot_idx);
      }
    }
  }
}

static void born_kernel_e_with_storage_bf16(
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const ca_batched, bool const cb_batched, bool const ca_requires_grad,
    bool const cb_requires_grad, tide_bfloat16 *__restrict const ey_store,
    tide_bfloat16 *__restrict const curl_h_store,
    tide_bfloat16 *__restrict const dey_store,
    tide_bfloat16 *__restrict const dcurl_h_store) {

  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,    rdy,    rdx,
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  ca_batched, cb_batched, false};

  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_INDEX y;
  TIDE_OMP_INDEX x;

  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    for (y = 0; y < ny - kFdPad + 1; ++y) {
      for (x = 0; x < nx - kFdPad + 1; ++x) {
        ::tide::forward_kernel_e_born_with_storage_core<TIDE_DTYPE, tide_bfloat16,
                                                        TIDE_STENCIL>(
            params, ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz,
            dey, dm_hx_z, dm_hz_x, ey_store, curl_h_store, dey_store,
            dcurl_h_store, ca_requires_grad, cb_requires_grad, y, x, shot_idx);
      }
    }
  }
}

static inline void born_kernel_e_with_storage_dispatch(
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const ca_batched, bool const cb_batched, bool const ca_requires_grad,
    bool const cb_requires_grad, TIDE_DTYPE *__restrict const ey_store,
    TIDE_DTYPE *__restrict const curl_store,
    TIDE_DTYPE *__restrict const dey_store,
    TIDE_DTYPE *__restrict const dcurl_store) {
  born_kernel_e_with_storage(
      ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz, dey, dm_hx_z,
      dm_hz_x, ay, ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx, kxh, rdy, rdx,
      n_shots, ny, nx, shot_numel, pml_y0, pml_y1, pml_x0, pml_x1, ca_batched,
      cb_batched, ca_requires_grad, cb_requires_grad, ey_store, curl_store,
      dey_store, dcurl_store);
}

static inline void born_kernel_e_with_storage_dispatch(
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const ca_batched, bool const cb_batched, bool const ca_requires_grad,
    bool const cb_requires_grad, tide_bfloat16 *__restrict const ey_store,
    tide_bfloat16 *__restrict const curl_store,
    tide_bfloat16 *__restrict const dey_store,
    tide_bfloat16 *__restrict const dcurl_store) {
  born_kernel_e_with_storage_bf16(
      ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz, dey, dm_hx_z,
      dm_hz_x, ay, ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx, kxh, rdy, rdx,
      n_shots, ny, nx, shot_numel, pml_y0, pml_y1, pml_x0, pml_x1, ca_batched,
      cb_batched, ca_requires_grad, cb_requires_grad, ey_store, curl_store,
      dey_store, dcurl_store);
}

template <typename StoreT>
static inline void forward_step_with_storage(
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const ca_batched, bool const cb_batched,
    StoreT *__restrict const ey_store_1, StoreT *__restrict const curl_store_1,
    bool const store_ey, bool const store_curl, int64_t const store_offset) {
  StoreT *const ey_store_1_t = store_ey ? (ey_store_1 + store_offset) : NULL;
  StoreT *const curl_store_1_t =
      store_curl ? (curl_store_1 + store_offset) : NULL;

  forward_kernel_e_with_storage_dispatch(
      ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ay, ayh, ax, axh, by, byh, bx, bxh,
      ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx, shot_numel, pml_y0, pml_y1,
      pml_x0, pml_x1, ca_batched, cb_batched, store_ey, store_curl,
      ey_store_1_t, curl_store_1_t);

}

template <typename StoreT>
static inline void born_step_with_storage(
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const ca_batched, bool const cb_batched,
    StoreT *__restrict const ey_store_1, StoreT *__restrict const curl_store_1,
    StoreT *__restrict const dey_store_1,
    StoreT *__restrict const dcurl_store_1,
    bool const store_ey, bool const store_curl, int64_t const store_offset,
    int64_t const step_idx) {
  StoreT *const ey_store_1_t = store_ey ? (ey_store_1 + store_offset) : NULL;
  StoreT *const curl_store_1_t =
      store_curl ? (curl_store_1 + store_offset) : NULL;
  bool const store_direct = store_ey || store_curl;
  StoreT *const dey_store_1_t =
      (store_direct && dey_store_1 != NULL)
          ? (dey_store_1 + step_idx * n_shots * shot_numel)
          : NULL;
  StoreT *const dcurl_store_1_t =
      (store_direct && dcurl_store_1 != NULL)
          ? (dcurl_store_1 + step_idx * n_shots * shot_numel)
          : NULL;

  born_kernel_e_with_storage_dispatch(
      ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz, dey, dm_hx_z,
      dm_hz_x, ay, ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx, kxh, rdy, rdx,
      n_shots, ny, nx, shot_numel, pml_y0, pml_y1, pml_x0, pml_x1, ca_batched,
      cb_batched, store_ey, store_curl, ey_store_1_t, curl_store_1_t,
      dey_store_1_t, dcurl_store_1_t);

}

template <typename StoreT>
static inline void coeff_grad(
    TIDE_DTYPE const *__restrict const lambda_ey,
    StoreT const *__restrict const ey_store,
    StoreT const *__restrict const curl_store,
    TIDE_DTYPE *__restrict const grad_ca,
    TIDE_DTYPE *__restrict const grad_cb, int64_t const n_shots,
    int64_t const ny, int64_t const nx, int64_t const shot_numel,
    bool const ca_requires_grad, bool const cb_requires_grad,
    int64_t const step_ratio) {
  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_INDEX y;
  TIDE_OMP_INDEX x;
  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    for (y = kFdPad; y < ny - kFdPad + 1; ++y) {
      for (x = kFdPad; x < nx - kFdPad + 1; ++x) {
        int64_t const j = y * nx + x;
        int64_t const i = shot_idx * shot_numel + j;
        TIDE_DTYPE const lambda_val = lambda_ey[i];
        if (ca_requires_grad && ey_store != NULL) {
          TIDE_DTYPE const ey_n =
              ::tide::decode_snapshot<StoreT, TIDE_DTYPE>(ey_store[i]);
          grad_ca[i] += lambda_val * ey_n * (TIDE_DTYPE)step_ratio;
        }
        if (cb_requires_grad && curl_store != NULL) {
          TIDE_DTYPE const curl_h_n =
              ::tide::decode_snapshot<StoreT, TIDE_DTYPE>(curl_store[i]);
          grad_cb[i] += lambda_val * curl_h_n * (TIDE_DTYPE)step_ratio;
        }
      }
    }
  }
}

template <typename StoreT>
static inline void physical_grad(
    TIDE_DTYPE const *__restrict const lambda_ey,
    StoreT const *__restrict const delta_ey_store,
    StoreT const *__restrict const mean_ey_store,
    TIDE_DTYPE const *__restrict const cb,
    TIDE_DTYPE *__restrict const grad_epsilon,
    TIDE_DTYPE *__restrict const grad_sigma, int64_t const n_shots,
    int64_t const ny, int64_t const nx, int64_t const shot_numel,
    bool const epsilon_requires_grad, bool const sigma_requires_grad,
    bool const cb_batched, TIDE_DTYPE const dt, int64_t const step_ratio) {
  (void)cb;
  (void)cb_batched;
  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_INDEX y;
  TIDE_OMP_INDEX x;
  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    for (y = kFdPad; y < ny - kFdPad + 1; ++y) {
      for (x = kFdPad; x < nx - kFdPad + 1; ++x) {
        int64_t const j = y * nx + x;
        int64_t const i = shot_idx * shot_numel + j;
        TIDE_DTYPE const lambda_value = lambda_ey[i];
        if (epsilon_requires_grad && delta_ey_store != NULL) {
          TIDE_DTYPE const weighted_delta_ey =
              ::tide::decode_snapshot<StoreT, TIDE_DTYPE>(
                  delta_ey_store[i]);
          grad_epsilon[i] -= lambda_value * kEp0 / dt * weighted_delta_ey *
                             (TIDE_DTYPE)step_ratio;
        }
        if (sigma_requires_grad && mean_ey_store != NULL) {
          TIDE_DTYPE const weighted_mean_ey =
              ::tide::decode_snapshot<StoreT, TIDE_DTYPE>(
                  mean_ey_store[i]);
          grad_sigma[i] -= lambda_value * weighted_mean_ey *
                           (TIDE_DTYPE)step_ratio;
        }
      }
    }
  }
}

static inline void born_backward_apply_e_to_h(
    TIDE_DTYPE const *__restrict const work_x,
    TIDE_DTYPE const *__restrict const work_z, TIDE_DTYPE *__restrict const lambda_hx,
    TIDE_DTYPE *__restrict const lambda_hz, TIDE_DTYPE const *__restrict const ay,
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1) {

  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,    rdy,    rdx,
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  false,      false,      false};

  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_INDEX y;
  TIDE_OMP_INDEX x;
  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    for (y = 0; y < ny; ++y) {
      for (x = 0; x < nx; ++x) {
        ::tide::born_backward_apply_e_to_h_core<TIDE_DTYPE, TIDE_STENCIL>(
            params, work_x, work_z, lambda_hx, lambda_hz, y, x, shot_idx);
      }
    }
  }
}

extern "C" void FUNC(prepare_material)(
    TIDE_DTYPE const *const epsilon, TIDE_DTYPE const *const sigma,
    TIDE_DTYPE const *const mu, TIDE_DTYPE *const ca, TIDE_DTYPE *const cb,
    TIDE_DTYPE *const cq, TIDE_DTYPE const dt, int64_t const numel,
    int64_t const device, void *const compute_stream) {
  (void)device;
  (void)compute_stream;
  TIDE_OMP_INDEX i;
TIDE_OMP_PARALLEL_FOR
  for (i = 0; i < numel; ++i) {
    TIDE_DTYPE const epsilon_abs = kEp0 * epsilon[i];
    TIDE_DTYPE const denominator =
        epsilon_abs + (TIDE_DTYPE)0.5 * sigma[i] * dt;
    ca[i] = (epsilon_abs - (TIDE_DTYPE)0.5 * sigma[i] * dt) / denominator;
    cb[i] = dt / denominator;
    cq[i] = dt / (kMu0 * mu[i]);
  }
}

extern "C" void FUNC(prepare_born_material)(
    TIDE_DTYPE const *const epsilon, TIDE_DTYPE const *const sigma,
    TIDE_DTYPE const *const mu, TIDE_DTYPE const *const depsilon,
    TIDE_DTYPE const *const dsigma, TIDE_DTYPE *const ca,
    TIDE_DTYPE *const cb, TIDE_DTYPE *const cq, TIDE_DTYPE *const dca,
    TIDE_DTYPE *const dcb, TIDE_DTYPE const dt, int64_t const numel,
    int64_t const device, void *const compute_stream) {
  (void)device;
  (void)compute_stream;
  TIDE_OMP_INDEX i;
TIDE_OMP_PARALLEL_FOR
  for (i = 0; i < numel; ++i) {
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
}


extern "C" void FUNC(prepare_source)(
    TIDE_DTYPE const *const source, TIDE_DTYPE const *const cb,
    int64_t const *const sources_i, TIDE_DTYPE *const f,
    TIDE_DTYPE const source_coeff, int64_t const nt,
    int64_t const n_shots, int64_t const n_sources,
    int64_t const model_numel, bool const cb_batched, int64_t const device,
    void *const compute_stream) {
  (void)device;
  (void)compute_stream;
  int64_t const sample_count = nt * n_shots * n_sources;
  TIDE_OMP_INDEX i;
TIDE_OMP_PARALLEL_FOR
  for (i = 0; i < sample_count; ++i) {
    int64_t const shot = (i / n_sources) % n_shots;
    int64_t const source_idx = i % n_sources;
    int64_t const model_idx = sources_i[shot * n_sources + source_idx];
    if (model_idx < 0 || model_idx >= model_numel) {
      f[i] = (TIDE_DTYPE)0;
      continue;
    }
    int64_t const cb_idx = (cb_batched ? shot * model_numel : 0) + model_idx;
    f[i] = source[i] * cb[cb_idx] * source_coeff;
  }
}

extern "C" void FUNC(source_vjp)(
    TIDE_DTYPE const *const source, TIDE_DTYPE const *const cb,
    int64_t const *const sources_i, TIDE_DTYPE const *const grad_f,
    TIDE_DTYPE *const grad_source, TIDE_DTYPE *const grad_epsilon,
    TIDE_DTYPE *const grad_sigma, TIDE_DTYPE const source_coeff,
    TIDE_DTYPE const dt, int64_t const nt, int64_t const n_shots,
    int64_t const n_sources, int64_t const model_numel,
    bool const cb_batched, bool const epsilon_requires_grad,
    bool const sigma_requires_grad, int64_t const device,
    void *const compute_stream) {
  (void)device;
  (void)compute_stream;
  for (int64_t t = 0; t < nt; ++t) {
    for (int64_t shot = 0; shot < n_shots; ++shot) {
      for (int64_t source_idx = 0; source_idx < n_sources; ++source_idx) {
        int64_t const sample_idx =
            (t * n_shots + shot) * n_sources + source_idx;
        int64_t const model_idx = sources_i[shot * n_sources + source_idx];
        if (model_idx < 0 || model_idx >= model_numel) {
          if (grad_source != NULL) {
            grad_source[sample_idx] = (TIDE_DTYPE)0;
          }
          continue;
        }
        int64_t const output_idx =
            (cb_batched ? shot * model_numel : 0) + model_idx;
        TIDE_DTYPE const cb_value = cb[output_idx];
        TIDE_DTYPE const adjoint = grad_f[sample_idx];
        if (grad_source != NULL) {
          grad_source[sample_idx] = adjoint * cb_value * source_coeff;
        }
        TIDE_DTYPE const common =
            adjoint * source[sample_idx] * source_coeff * cb_value * cb_value;
        if (epsilon_requires_grad && grad_epsilon != NULL) {
          grad_epsilon[output_idx] -= common * kEp0 / dt;
        }
        if (sigma_requires_grad && grad_sigma != NULL) {
          grad_sigma[output_idx] -= (TIDE_DTYPE)0.5 * common;
        }
      }
    }
  }
}

static void FUNC(forward_no_storage)(
        TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
        TIDE_DTYPE const *const cq, TIDE_DTYPE const *const f,
        TIDE_DTYPE *const ey, TIDE_DTYPE *const hx, TIDE_DTYPE *const hz,
        TIDE_DTYPE *const m_ey_x, TIDE_DTYPE *const m_ey_z,
        TIDE_DTYPE *const m_hx_z, TIDE_DTYPE *const m_hz_x,
        TIDE_DTYPE const *const debye_a, TIDE_DTYPE const *const debye_b,
        TIDE_DTYPE const *const debye_cp, TIDE_DTYPE *const polarization,
        TIDE_DTYPE *const ey_prev, TIDE_DTYPE *const r,
        int64_t const n_poles,
        TIDE_DTYPE const *const ay, TIDE_DTYPE const *const by,
        TIDE_DTYPE const *const ayh, TIDE_DTYPE const *const byh,
        TIDE_DTYPE const *const ax, TIDE_DTYPE const *const bx,
        TIDE_DTYPE const *const axh, TIDE_DTYPE const *const bxh,
        TIDE_DTYPE const *const ky, TIDE_DTYPE const *const kyh,
        TIDE_DTYPE const *const kx, TIDE_DTYPE const *const kxh,
        int64_t const *const sources_i, int64_t const *const receivers_i,
        TIDE_DTYPE const rdy, TIDE_DTYPE const rdx, TIDE_DTYPE const dt,
        int64_t const nt, int64_t const n_shots, int64_t const ny,
        int64_t const nx, int64_t const n_sources_per_shot,
        int64_t const n_receivers_per_shot, int64_t const step_ratio,
        bool const has_dispersion,
        bool const ca_batched, bool const cb_batched, bool const cq_batched,
        int64_t const start_t, int64_t const pml_y0, int64_t const pml_x0,
        int64_t const pml_y1, int64_t const pml_x1, int64_t const n_threads,
        int64_t const device /* unused for CPU */,
        void *const compute_stream_handle) {

  (void)device;
  (void)compute_stream_handle;
  (void)dt;
  (void)step_ratio;
#ifdef _OPENMP
  int const prev_threads = omp_get_max_threads();
  if (n_threads > 0) {
    omp_set_num_threads((int)n_threads);
  }
#else
  (void)n_threads;
#endif

  int64_t const shot_numel = ny * nx;

  for (int64_t t = start_t; t < start_t + nt; ++t) {
    forward_kernel_h(cq, ey, hx, hz, m_ey_x, m_ey_z, ay, ayh, ax, axh, by, byh,
                     bx, bxh, ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx,
                     shot_numel, pml_y0, pml_y1, pml_x0, pml_x1, cq_batched);

    if (has_dispersion) {
      forward_kernel_e_debye(
          ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ey_prev, debye_cp, polarization,
          ay, ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx, kxh, rdy, rdx,
          n_shots, ny, nx, shot_numel, pml_y0, pml_y1, pml_x0, pml_x1,
          ca_batched, cb_batched, n_poles);
    } else {
      forward_kernel_e_with_storage(
          ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ay, ayh, ax, axh, by, byh, bx,
          bxh, ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx, shot_numel, pml_y0,
          pml_y1, pml_x0, pml_x1, ca_batched, cb_batched, false,
          false, // No storage for standard forward
          NULL, NULL);
    }

    if (n_sources_per_shot > 0) {
      add_sources_ey(ey, f + t * n_shots * n_sources_per_shot, sources_i,
                     n_shots, shot_numel, n_sources_per_shot);
    }

    if (has_dispersion) {
      update_polarization_debye(ey_prev, ey, debye_a, debye_b, polarization,
                                n_shots, ny, nx, shot_numel, n_poles);
    }

    if (n_receivers_per_shot > 0) {
      record_receivers_ey(r + t * n_shots * n_receivers_per_shot, ey,
                          receivers_i, n_shots, shot_numel,
                          n_receivers_per_shot);
    }
  }
#ifdef _OPENMP
  if (n_threads > 0) {
    omp_set_num_threads(prev_threads);
  }
#endif
}

/*
 * Unified forward propagation. A null storage descriptor selects the
 * allocation-free inference path; a descriptor enables snapshot capture.
 */
#ifdef __cplusplus
extern "C"
#endif
#ifdef _WIN32
    __declspec(dllexport)
#endif
    void
    FUNC(forward)(
        TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
        TIDE_DTYPE const *const cq, TIDE_DTYPE const *const f,
        TIDE_DTYPE *const ey, TIDE_DTYPE *const hx, TIDE_DTYPE *const hz,
        TIDE_DTYPE *const m_ey_x, TIDE_DTYPE *const m_ey_z,
        TIDE_DTYPE *const m_hx_z, TIDE_DTYPE *const m_hz_x,
        TIDE_DTYPE const *const debye_a, TIDE_DTYPE const *const debye_b,
        TIDE_DTYPE const *const debye_cp, TIDE_DTYPE *const polarization,
        TIDE_DTYPE *const ey_prev, TIDE_DTYPE *const r,
        int64_t const n_poles,
        TIDE_DTYPE const *const ay, TIDE_DTYPE const *const by,
        TIDE_DTYPE const *const ayh, TIDE_DTYPE const *const byh,
        TIDE_DTYPE const *const ax, TIDE_DTYPE const *const bx,
        TIDE_DTYPE const *const axh, TIDE_DTYPE const *const bxh,
        TIDE_DTYPE const *const ky, TIDE_DTYPE const *const kyh,
        TIDE_DTYPE const *const kx, TIDE_DTYPE const *const kxh,
        int64_t const *const sources_i, int64_t const *const receivers_i,
        TIDE_DTYPE const rdy, TIDE_DTYPE const rdx, TIDE_DTYPE const dt,
        int64_t const nt, int64_t const n_shots, int64_t const ny,
        int64_t const nx, int64_t const n_sources_per_shot,
        int64_t const n_receivers_per_shot, int64_t const step_ratio,
        bool const has_dispersion,
        bool const ca_batched, bool const cb_batched, bool const cq_batched,
        int64_t const start_t, int64_t const pml_y0, int64_t const pml_x0,
        int64_t const pml_y1, int64_t const pml_x1, int64_t const n_threads,
        int64_t const device, void *const compute_stream,
        TideForwardStorage const *const storage) {
  if (storage == NULL) {
    FUNC(forward_no_storage)(
        ca, cb, cq, f, ey, hx, hz, m_ey_x, m_ey_z, m_hx_z, m_hz_x,
        debye_a, debye_b, debye_cp, polarization, ey_prev, r, n_poles,
        ay, by, ayh, byh, ax, bx, axh, bxh, ky, kyh, kx, kxh,
        sources_i, receivers_i, rdy, rdx, dt, nt, n_shots, ny, nx,
        n_sources_per_shot, n_receivers_per_shot, step_ratio, has_dispersion,
        ca_batched, cb_batched, cq_batched, start_t, pml_y0, pml_x0, pml_y1,
        pml_x1, n_threads, device, compute_stream);
    return;
  }
  if (has_dispersion) {
    fprintf(stderr, "TM2D dispersion with snapshot storage is unsupported\n");
    abort();
  }
  TIDE_DTYPE *const ey_store_1 =
      (TIDE_DTYPE *)storage->slots[0].store_1;
  void *const ey_store_3 = storage->slots[0].store_3;
  char const *const *const ey_filenames = storage->slots[0].filenames;
  TIDE_DTYPE *const curl_store_1 =
      (TIDE_DTYPE *)storage->slots[1].store_1;
  void *const curl_store_3 = storage->slots[1].store_3;
  char const *const *const curl_filenames = storage->slots[1].filenames;
  int64_t const storage_mode = storage->mode;
  int64_t const storage_format = storage->format;
  int64_t const shot_bytes_uncomp = storage->shot_bytes_uncomp;
  bool const ca_requires_grad = storage->ca_requires_grad;
  bool const cb_requires_grad = storage->cb_requires_grad;
  void *const storage_stream = storage->stream;

  (void)device;
  (void)compute_stream;
  (void)storage_stream;
  (void)dt;
#ifdef _OPENMP
  int const prev_threads = omp_get_max_threads();
  if (n_threads > 0) {
    omp_set_num_threads((int)n_threads);
  }
#else
  (void)n_threads;
#endif

  int64_t const shot_numel = ny * nx;
  int64_t const store_size = n_shots * shot_numel;
  bool const storage_bf16 = (storage_format == STORAGE_FORMAT_BF16);


  for (int64_t t = start_t; t < start_t + nt; ++t) {
    forward_kernel_h(cq, ey, hx, hz, m_ey_x, m_ey_z, ay, ayh, ax, axh, by, byh,
                     bx, bxh, ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx,
                     shot_numel, pml_y0, pml_y1, pml_x0, pml_x1, cq_batched);

    bool const store_step = ((t % step_ratio) == 0);
    bool const store_ey = store_step && ca_requires_grad;
    bool const store_curl = store_step && cb_requires_grad;
    int64_t const step_idx = t / step_ratio;

    int64_t const store_offset = step_idx * store_size;

    if (storage_bf16) {
      forward_step_with_storage<tide_bfloat16>(
          ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ay, ayh, ax, axh, by, byh, bx,
          bxh, ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx, shot_numel, pml_y0,
          pml_y1, pml_x0, pml_x1, ca_batched, cb_batched,
          (tide_bfloat16 *)ey_store_1, (tide_bfloat16 *)curl_store_1, store_ey,
          store_curl, store_offset);
    } else {
      forward_step_with_storage<TIDE_DTYPE>(
          ca, cb, hx, hz, ey, m_hx_z, m_hz_x, ay, ayh, ax, axh, by, byh, bx,
          bxh, ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx, shot_numel, pml_y0,
          pml_y1, pml_x0, pml_x1, ca_batched, cb_batched, ey_store_1,
          curl_store_1, store_ey, store_curl, store_offset);
    }

    if (n_sources_per_shot > 0) {
      add_sources_ey(ey, f + t * n_shots * n_sources_per_shot, sources_i,
                     n_shots, shot_numel, n_sources_per_shot);
    }

    if (n_receivers_per_shot > 0) {
      record_receivers_ey(r + t * n_shots * n_receivers_per_shot, ey,
                          receivers_i, n_shots, shot_numel,
                          n_receivers_per_shot);
    }
  }

#ifdef _OPENMP
  if (n_threads > 0) {
    omp_set_num_threads(prev_threads);
  }
#endif
}

#ifdef __cplusplus
extern "C"
#endif
#ifdef _WIN32
    __declspec(dllexport)
#endif
    void
    FUNC(born_forward)(
        TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
        TIDE_DTYPE const *const cq, TIDE_DTYPE const *const dca,
        TIDE_DTYPE const *const dcb, TIDE_DTYPE const *const f0,
        TIDE_DTYPE const *const df, TIDE_DTYPE *const ey,
        TIDE_DTYPE *const hx, TIDE_DTYPE *const hz,
        TIDE_DTYPE *const m_ey_x, TIDE_DTYPE *const m_ey_z,
        TIDE_DTYPE *const m_hx_z, TIDE_DTYPE *const m_hz_x,
        TIDE_DTYPE *const dey, TIDE_DTYPE *const dhx, TIDE_DTYPE *const dhz,
        TIDE_DTYPE *const dm_ey_x, TIDE_DTYPE *const dm_ey_z,
        TIDE_DTYPE *const dm_hx_z, TIDE_DTYPE *const dm_hz_x,
        TIDE_DTYPE *const r, TIDE_DTYPE *const background_r,
        TIDE_DTYPE const *const ay,
        TIDE_DTYPE const *const by, TIDE_DTYPE const *const ayh,
        TIDE_DTYPE const *const byh, TIDE_DTYPE const *const ax,
        TIDE_DTYPE const *const bx, TIDE_DTYPE const *const axh,
        TIDE_DTYPE const *const bxh, TIDE_DTYPE const *const ky,
        TIDE_DTYPE const *const kyh, TIDE_DTYPE const *const kx,
        TIDE_DTYPE const *const kxh, int64_t const *const sources_i,
        int64_t const *const receivers_i, TIDE_DTYPE const rdy,
        TIDE_DTYPE const rdx, TIDE_DTYPE const dt, int64_t const nt,
        int64_t const n_shots, int64_t const ny, int64_t const nx,
        int64_t const n_sources_per_shot, int64_t const n_receivers_per_shot,
        int64_t const step_ratio, bool const ca_batched, bool const cb_batched,
        bool const cq_batched, int64_t const start_t, int64_t const pml_y0,
        int64_t const pml_x0, int64_t const pml_y1, int64_t const pml_x1,
        int64_t const n_threads, int64_t const device, void *const compute_stream) {

  (void)device;
  (void)compute_stream;
  (void)dt;
  (void)step_ratio;
#ifdef _OPENMP
  int const prev_threads = omp_get_max_threads();
  if (n_threads > 0) {
    omp_set_num_threads((int)n_threads);
  }
#else
  (void)n_threads;
#endif

  int64_t const shot_numel = ny * nx;

  for (int64_t t = start_t; t < start_t + nt; ++t) {
    forward_kernel_h(cq, ey, hx, hz, m_ey_x, m_ey_z, ay, ayh, ax, axh, by, byh,
                     bx, bxh, ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx,
                     shot_numel, pml_y0, pml_y1, pml_x0, pml_x1, cq_batched);
    forward_kernel_h(cq, dey, dhx, dhz, dm_ey_x, dm_ey_z, ay, ayh, ax, axh, by,
                     byh, bx, bxh, ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx,
                     shot_numel, pml_y0, pml_y1, pml_x0, pml_x1, cq_batched);

    born_kernel_e_with_storage_dispatch(
        ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz, dey, dm_hx_z,
        dm_hz_x, ay, ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx, kxh, rdy,
        rdx, n_shots, ny, nx, shot_numel, pml_y0, pml_y1, pml_x0, pml_x1,
        ca_batched, cb_batched, false, false, (TIDE_DTYPE *)NULL,
        (TIDE_DTYPE *)NULL, (TIDE_DTYPE *)NULL, (TIDE_DTYPE *)NULL);

    if (n_sources_per_shot > 0) {
      add_sources_ey(ey, f0 + t * n_shots * n_sources_per_shot, sources_i,
                     n_shots, shot_numel, n_sources_per_shot);
      add_sources_ey(dey, df + t * n_shots * n_sources_per_shot, sources_i,
                     n_shots, shot_numel, n_sources_per_shot);
    }

    if (n_receivers_per_shot > 0) {
      record_receivers_ey(r + t * n_shots * n_receivers_per_shot, dey,
                          receivers_i, n_shots, shot_numel,
                          n_receivers_per_shot);
      if (background_r != NULL) {
        record_receivers_ey(
            background_r + t * n_shots * n_receivers_per_shot, ey,
            receivers_i, n_shots, shot_numel, n_receivers_per_shot);
      }
    }
  }
#ifdef _OPENMP
  if (n_threads > 0) {
    omp_set_num_threads(prev_threads);
  }
#endif
}

#ifdef __cplusplus
extern "C"
#endif
#ifdef _WIN32
    __declspec(dllexport)
#endif
    void
    FUNC(born_forward_with_storage)(
        TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
        TIDE_DTYPE const *const cq, TIDE_DTYPE const *const dca,
        TIDE_DTYPE const *const dcb, TIDE_DTYPE const *const f0,
        TIDE_DTYPE const *const df, TIDE_DTYPE *const ey,
        TIDE_DTYPE *const hx, TIDE_DTYPE *const hz,
        TIDE_DTYPE *const m_ey_x, TIDE_DTYPE *const m_ey_z,
        TIDE_DTYPE *const m_hx_z, TIDE_DTYPE *const m_hz_x,
        TIDE_DTYPE *const dey, TIDE_DTYPE *const dhx, TIDE_DTYPE *const dhz,
        TIDE_DTYPE *const dm_ey_x, TIDE_DTYPE *const dm_ey_z,
        TIDE_DTYPE *const dm_hx_z, TIDE_DTYPE *const dm_hz_x,
        TIDE_DTYPE *const r, TIDE_DTYPE *const background_r,
        TIDE_DTYPE *const ey_store_1,
        void *const ey_store_3, char const *const *const ey_filenames,
        TIDE_DTYPE *const curl_store_1, void *const curl_store_3,
        char const *const *const curl_filenames,
        void *const dey_store, void *const dcurl_store,
        TIDE_DTYPE const *const ay, TIDE_DTYPE const *const by,
        TIDE_DTYPE const *const ayh,
        TIDE_DTYPE const *const byh, TIDE_DTYPE const *const ax,
        TIDE_DTYPE const *const bx, TIDE_DTYPE const *const axh,
        TIDE_DTYPE const *const bxh, TIDE_DTYPE const *const ky,
        TIDE_DTYPE const *const kyh, TIDE_DTYPE const *const kx,
        TIDE_DTYPE const *const kxh, int64_t const *const sources_i,
        int64_t const *const receivers_i, TIDE_DTYPE const rdy,
        TIDE_DTYPE const rdx, TIDE_DTYPE const dt, int64_t const nt,
        int64_t const n_shots, int64_t const ny, int64_t const nx,
        int64_t const n_sources_per_shot, int64_t const n_receivers_per_shot,
        int64_t const step_ratio, int64_t const storage_mode,
        int64_t const storage_format, int64_t const shot_bytes_uncomp,
        bool const ca_requires_grad, bool const cb_requires_grad,
        bool const ca_batched, bool const cb_batched, bool const cq_batched,
        int64_t const start_t, int64_t const pml_y0, int64_t const pml_x0,
        int64_t const pml_y1, int64_t const pml_x1, int64_t const n_threads,
        int64_t const device, void *const compute_stream, void *const storage_stream) {

  (void)device;
  (void)compute_stream;
  (void)storage_stream;
  (void)dt;
#ifdef _OPENMP
  int const prev_threads = omp_get_max_threads();
  if (n_threads > 0) {
    omp_set_num_threads((int)n_threads);
  }
#else
  (void)n_threads;
#endif

  int64_t const shot_numel = ny * nx;
  int64_t const store_size = n_shots * shot_numel;
  bool const storage_bf16 = (storage_format == STORAGE_FORMAT_BF16);


  for (int64_t t = start_t; t < start_t + nt; ++t) {
    forward_kernel_h(cq, ey, hx, hz, m_ey_x, m_ey_z, ay, ayh, ax, axh, by, byh,
                     bx, bxh, ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx,
                     shot_numel, pml_y0, pml_y1, pml_x0, pml_x1, cq_batched);
    forward_kernel_h(cq, dey, dhx, dhz, dm_ey_x, dm_ey_z, ay, ayh, ax, axh, by,
                     byh, bx, bxh, ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx,
                     shot_numel, pml_y0, pml_y1, pml_x0, pml_x1, cq_batched);

    bool const store_step = ((t % step_ratio) == 0);
    bool const store_ey = store_step && ca_requires_grad;
    bool const store_curl = store_step && cb_requires_grad;
    int64_t const step_idx = t / step_ratio;
    int64_t const store_offset = step_idx * store_size;

    if (storage_bf16) {
      born_step_with_storage<tide_bfloat16>(
          ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz, dey,
          dm_hx_z, dm_hz_x, ay, ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx,
          kxh, rdy, rdx, n_shots, ny, nx, shot_numel, pml_y0, pml_y1, pml_x0,
          pml_x1, ca_batched, cb_batched, (tide_bfloat16 *)ey_store_1,
          (tide_bfloat16 *)curl_store_1, (tide_bfloat16 *)dey_store,
          (tide_bfloat16 *)dcurl_store, store_ey, store_curl, store_offset,
          step_idx);
    } else {
      born_step_with_storage<TIDE_DTYPE>(
          ca, cb, dca, dcb, hx, hz, ey, m_hx_z, m_hz_x, dhx, dhz, dey,
          dm_hx_z, dm_hz_x, ay, ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx,
          kxh, rdy, rdx, n_shots, ny, nx, shot_numel, pml_y0, pml_y1, pml_x0,
          pml_x1, ca_batched, cb_batched, ey_store_1, curl_store_1,
          (TIDE_DTYPE *)dey_store, (TIDE_DTYPE *)dcurl_store, store_ey,
          store_curl, store_offset, step_idx);
    }

    if (n_sources_per_shot > 0) {
      add_sources_ey(ey, f0 + t * n_shots * n_sources_per_shot, sources_i,
                     n_shots, shot_numel, n_sources_per_shot);
      add_sources_ey(dey, df + t * n_shots * n_sources_per_shot, sources_i,
                     n_shots, shot_numel, n_sources_per_shot);
    }

    if (n_receivers_per_shot > 0) {
      record_receivers_ey(r + t * n_shots * n_receivers_per_shot, dey,
                          receivers_i, n_shots, shot_numel,
                          n_receivers_per_shot);
      if (background_r != NULL) {
        record_receivers_ey(
            background_r + t * n_shots * n_receivers_per_shot, ey,
            receivers_i, n_shots, shot_numel, n_receivers_per_shot);
      }
    }
  }

#ifdef _OPENMP
  if (n_threads > 0) {
    omp_set_num_threads(prev_threads);
  }
#endif
}

static void inverse_kernel_e_and_curl(
    TIDE_DTYPE const *__restrict const ca,
    TIDE_DTYPE const *__restrict const cb,
    TIDE_DTYPE const *__restrict const hx,
    TIDE_DTYPE const *__restrict const hz, TIDE_DTYPE *__restrict const ey,
    TIDE_DTYPE *__restrict const curl_h_out, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const ca_batched, bool const cb_batched) {

  int64_t const y0 = tide_max<int64_t>(kFdPad, pml_y0);
  int64_t const y1 = tide_min<int64_t>(ny - kFdPad + 1, pml_y1);
  int64_t const x0 = tide_max<int64_t>(kFdPad, pml_x0);
  int64_t const x1 = tide_min<int64_t>(nx - kFdPad + 1, pml_x1);

  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_PARALLEL_FOR_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    int64_t const shot_offset = shot_idx * shot_numel;
    TIDE_DTYPE const *__restrict const ca_ptr =
        ca_batched ? (ca + shot_offset) : ca;
    TIDE_DTYPE const *__restrict const cb_ptr =
        cb_batched ? (cb + shot_offset) : cb;
    TIDE_OMP_SIMD_COLLAPSE2
    for (int64_t y = y0; y < y1; ++y) {
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const idx = tide_idx_2d(y, x, nx);
        int64_t const store_idx = shot_offset + idx;
        TIDE_DTYPE const ca_val = ca_ptr[idx];
        TIDE_DTYPE const cb_val = cb_ptr[idx];
        auto hz_acc = [&](int64_t base, int yy, int xx) {
          return hz[base + yy * nx + xx];
        };
        auto hx_acc = [&](int64_t base, int yy, int xx) {
          return hx[base + yy * nx + xx];
        };
        TIDE_DTYPE const dhz_dx = tide::DiffForward<TIDE_STENCIL>::diff_x1(
            hz_acc, shot_offset, (int)y, (int)x, (int)nx, rdx);
        TIDE_DTYPE const dhx_dz = tide::DiffForward<TIDE_STENCIL>::diff_y1(
            hx_acc, shot_offset, (int)y, (int)x, (int)nx, rdy);
        TIDE_DTYPE const curl_h = dhz_dx - dhx_dz;

        curl_h_out[store_idx] = curl_h;
        ey[store_idx] = (ey[store_idx] - cb_val * curl_h) / ca_val;
      }
    }
  }
}

static void inverse_kernel_h(
    TIDE_DTYPE const *__restrict const cq,
    TIDE_DTYPE const *__restrict const ey, TIDE_DTYPE *__restrict const hx,
    TIDE_DTYPE *__restrict const hz, TIDE_DTYPE const rdy, TIDE_DTYPE const rdx,
    int64_t const n_shots, int64_t const ny, int64_t const nx,
    int64_t const shot_numel, int64_t const pml_y0, int64_t const pml_y1,
    int64_t const pml_x0, int64_t const pml_x1, bool const cq_batched) {

  int64_t const y0 = tide_max<int64_t>(kFdPad, pml_y0);
  int64_t const y1 = tide_min<int64_t>(ny - kFdPad + 1, pml_y1);
  int64_t const x0 = tide_max<int64_t>(kFdPad, pml_x0);
  int64_t const x1 = tide_min<int64_t>(nx - kFdPad + 1, pml_x1);

  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_PARALLEL_FOR_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    int64_t const shot_offset = shot_idx * shot_numel;
    TIDE_DTYPE const *__restrict const cq_ptr =
        cq_batched ? (cq + shot_offset) : cq;
    TIDE_OMP_SIMD_COLLAPSE2
    for (int64_t y = y0; y < y1; ++y) {
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const idx = tide_idx_2d(y, x, nx);
        TIDE_DTYPE const cq_val = cq_ptr[idx];

        auto ey_acc = [&](int64_t base, int yy, int xx) {
          return ey[base + yy * nx + xx];
        };
        if (y < ny - kFdPad) {
          TIDE_DTYPE const dey_dz = tide::DiffForward<TIDE_STENCIL>::diff_yh1(
              ey_acc, shot_offset, (int)y, (int)x, (int)nx, rdy);
          hx[shot_offset + idx] += cq_val * dey_dz;
        }
        if (x < nx - kFdPad) {
          TIDE_DTYPE const dey_dx = tide::DiffForward<TIDE_STENCIL>::diff_xh1(
              ey_acc, shot_offset, (int)y, (int)x, (int)nx, rdx);
          hz[shot_offset + idx] -= cq_val * dey_dx;
        }
      }
    }
  }
}

static void subtract_sources_ey_inplace(
    TIDE_DTYPE *__restrict const ey, TIDE_DTYPE const *__restrict const f,
    int64_t const *const sources_i, int64_t const n_shots,
    int64_t const shot_numel, int64_t const n_sources_per_shot,
    int64_t const t) {
  if (n_sources_per_shot <= 0 || f == nullptr) {
    return;
  }
  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_PARALLEL_FOR_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    int64_t const shot_offset = shot_idx * shot_numel;
    int64_t const f_offset = t * n_shots * n_sources_per_shot +
                             shot_idx * n_sources_per_shot;
    int64_t const src_offset = shot_idx * n_sources_per_shot;
    for (int64_t src = 0; src < n_sources_per_shot; ++src) {
      int64_t const idx = sources_i[src_offset + src];
      ey[shot_offset + idx] -= f[f_offset + src];
    }
  }
}

static void inverse_kernel_born_e_and_curl_no_pml(
    TIDE_DTYPE const *__restrict const ca,
    TIDE_DTYPE const *__restrict const cb,
    TIDE_DTYPE const *__restrict const dca,
    TIDE_DTYPE const *__restrict const dcb,
    TIDE_DTYPE const *__restrict const ey_old,
    TIDE_DTYPE const *__restrict const curl_h_old,
    TIDE_DTYPE const *__restrict const dhx,
    TIDE_DTYPE const *__restrict const dhz, TIDE_DTYPE *__restrict const dey,
    TIDE_DTYPE *__restrict const dcurl_h_out, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, bool const ca_batched,
    bool const cb_batched) {

  int64_t const y0 = kFdPad;
  int64_t const y1 = ny - kFdPad + 1;
  int64_t const x0 = kFdPad;
  int64_t const x1 = nx - kFdPad + 1;

  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_PARALLEL_FOR_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    int64_t const shot_offset = shot_idx * shot_numel;
    TIDE_DTYPE const *__restrict const ca_ptr =
        ca_batched ? (ca + shot_offset) : ca;
    TIDE_DTYPE const *__restrict const cb_ptr =
        cb_batched ? (cb + shot_offset) : cb;
    TIDE_OMP_SIMD_COLLAPSE2
    for (int64_t y = y0; y < y1; ++y) {
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const idx = tide_idx_2d(y, x, nx);
        int64_t const store_idx = shot_offset + idx;
        TIDE_DTYPE const ca_val = ca_ptr[idx];
        TIDE_DTYPE const cb_val = cb_ptr[idx];
        TIDE_DTYPE const dca_val = dca[idx];
        TIDE_DTYPE const dcb_val = dcb[idx];
        auto dhz_acc = [&](int64_t base, int yy, int xx) {
          return dhz[base + yy * nx + xx];
        };
        auto dhx_acc = [&](int64_t base, int yy, int xx) {
          return dhx[base + yy * nx + xx];
        };
        TIDE_DTYPE const ddhz_dx = tide::DiffForward<TIDE_STENCIL>::diff_x1(
            dhz_acc, shot_offset, (int)y, (int)x, (int)nx, rdx);
        TIDE_DTYPE const ddhx_dz = tide::DiffForward<TIDE_STENCIL>::diff_y1(
            dhx_acc, shot_offset, (int)y, (int)x, (int)nx, rdy);
        TIDE_DTYPE const dcurl_h = ddhz_dx - ddhx_dz;
        dcurl_h_out[store_idx] = dcurl_h;
        dey[store_idx] =
            (dey[store_idx] - cb_val * dcurl_h - dca_val * ey_old[store_idx] -
             dcb_val * curl_h_old[store_idx]) /
            ca_val;
      }
    }
  }
}

// The adjoint uses physical field coordinates, not forward-wave propagation.
// Prepare each raw-derivative adjoint before gathering its
// transpose so the in-place CPML recurrence has no cross-cell read/write race.
static void backward_e_adj(
    tide::GridParams<TIDE_DTYPE> const &params, TIDE_DTYPE const *cb,
    TIDE_DTYPE const *lambda_ey, TIDE_DTYPE *lambda_hx,
    TIDE_DTYPE *lambda_hz, TIDE_DTYPE *m_hx_z, TIDE_DTYPE *m_hz_x,
    TIDE_DTYPE *work_x, TIDE_DTYPE *work_z) {
  int const pad = tide::StencilTraits<TIDE_STENCIL>::FD_PAD;
  TIDE_OMP_INDEX shot, y, x;
  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(params.n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot = 0; shot < params.n_shots; ++shot) {
    for (y = 0; y < params.ny; ++y) {
      for (x = 0; x < params.nx; ++x) {
        int64_t const j = y * params.nx + x;
        int64_t const i = shot * params.shot_numel + j;
        work_x[i] = work_z[i] = (TIDE_DTYPE)0;
        if (y < pad || x < pad || y >= params.ny - pad + 1 ||
            x >= params.nx - pad + 1) {
          continue;
        }
        TIDE_DTYPE const q = (params.cb_batched ? cb[i] : cb[j]) * lambda_ey[i];
        work_x[i] = q;
        work_z[i] = -q;
        if (x < params.pml_x0 || x >= params.pml_x1) {
          m_hz_x[i] = params.bx[x] * m_hz_x[i] + q;
          work_x[i] = q / params.kx[x] + params.ax[x] * m_hz_x[i];
        }
        if (y < params.pml_y0 || y >= params.pml_y1) {
          m_hx_z[i] = params.by[y] * m_hx_z[i] - q;
          work_z[i] = -q / params.ky[y] + params.ay[y] * m_hx_z[i];
        }
      }
    }
  }
  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(params.n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot = 0; shot < params.n_shots; ++shot) {
    for (y = pad; y < params.ny - pad + 1; ++y) {
      for (x = pad; x < params.nx - pad + 1; ++x) {
        tide::born_backward_apply_e_to_h_core<TIDE_DTYPE, TIDE_STENCIL>(
            params, work_x, work_z, lambda_hx, lambda_hz, y, x, shot);
      }
    }
  }
}

static void backward_h_adj(
    tide::GridParams<TIDE_DTYPE> const &params, TIDE_DTYPE const *ca,
    TIDE_DTYPE const *cq, TIDE_DTYPE const *lambda_hx,
    TIDE_DTYPE const *lambda_hz, TIDE_DTYPE *lambda_ey,
    TIDE_DTYPE *m_ey_x, TIDE_DTYPE *m_ey_z, TIDE_DTYPE *work_x,
    TIDE_DTYPE *work_z) {
  int const pad = tide::StencilTraits<TIDE_STENCIL>::FD_PAD;
  int64_t const pml_x1h =
      params.pml_x1 > params.pml_x0 ? params.pml_x1 - 1 : params.pml_x0;
  int64_t const pml_y1h =
      params.pml_y1 > params.pml_y0 ? params.pml_y1 - 1 : params.pml_y0;
  TIDE_OMP_INDEX shot, y, x;
  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(params.n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot = 0; shot < params.n_shots; ++shot) {
    for (y = 0; y < params.ny; ++y) {
      for (x = 0; x < params.nx; ++x) {
        int64_t const j = y * params.nx + x;
        int64_t const i = shot * params.shot_numel + j;
        work_x[i] = work_z[i] = (TIDE_DTYPE)0;
        if (y < pad || x < pad || y >= params.ny - pad + 1 ||
            x >= params.nx - pad + 1) {
          continue;
        }
        TIDE_DTYPE const cq_val = params.cq_batched ? cq[i] : cq[j];
        if (x < params.nx - pad) {
          TIDE_DTYPE const q = cq_val * lambda_hz[i];
          work_x[i] = q;
          if (x < params.pml_x0 || x >= pml_x1h) {
            m_ey_x[i] = params.bxh[x] * m_ey_x[i] + q;
            work_x[i] = q / params.kxh[x] + params.axh[x] * m_ey_x[i];
          }
        }
        if (y < params.ny - pad) {
          TIDE_DTYPE const q = -cq_val * lambda_hx[i];
          work_z[i] = q;
          if (y < params.pml_y0 || y >= pml_y1h) {
            m_ey_z[i] = params.byh[y] * m_ey_z[i] + q;
            work_z[i] = q / params.kyh[y] + params.ayh[y] * m_ey_z[i];
          }
        }
      }
    }
  }
  tide::GlobalFieldAccessor<TIDE_DTYPE> raw_x(work_x, params.nx);
  tide::GlobalFieldAccessor<TIDE_DTYPE> raw_z(work_z, params.nx);
  tide::ConstAccessor ones;
  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(params.n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot = 0; shot < params.n_shots; ++shot) {
    for (y = pad; y < params.ny - pad + 1; ++y) {
      for (x = pad; x < params.nx - pad + 1; ++x) {
        int64_t const j = y * params.nx + x;
        int64_t const base = shot * params.shot_numel;
        int64_t const i = base + j;
        lambda_ey[i] =
            (params.ca_batched ? ca[i] : ca[j]) * lambda_ey[i] +
            tide::DiffAdjoint<TIDE_STENCIL>::diff_xh1_adj(
                raw_x, ones, base, y, x, params.nx, params.rdx) +
            tide::DiffAdjoint<TIDE_STENCIL>::diff_yh1_adj(
                raw_z, ones, base, y, x, params.nx, params.rdy);
      }
    }
  }
}

template <typename StoreT>
static void born_background_prepare_direct(
    TIDE_DTYPE const *__restrict const dca,
    TIDE_DTYPE const *__restrict const dcb,
    TIDE_DTYPE const *__restrict const lambda_sc_ey,
    StoreT const *__restrict const dey_old,
    StoreT const *__restrict const dcurl_h_old,
    TIDE_DTYPE *__restrict const grad_ca_shot,
    TIDE_DTYPE *__restrict const grad_cb_shot,
    TIDE_DTYPE *__restrict const eta_source_old,
    TIDE_DTYPE *__restrict const work_x,
    TIDE_DTYPE *__restrict const work_z,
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
    TIDE_DTYPE const *__restrict const kxh, TIDE_DTYPE const rdy,
    TIDE_DTYPE const rdx, int64_t const n_shots, int64_t const ny,
    int64_t const nx, int64_t const shot_numel, int64_t const pml_y0,
    int64_t const pml_y1, int64_t const pml_x0, int64_t const pml_x1,
    bool const dca_batched, bool const dcb_batched,
    int64_t const step_ratio) {

  ::tide::GridParams<TIDE_DTYPE> params = {
      ay,      ayh,        ax,         axh,        by,     byh,    bx,
      bxh,     ky,         kyh,        kx,         kxh,    rdy,    rdx,
      n_shots, ny,         nx,         shot_numel, pml_y0, pml_y1, pml_x0,
      pml_x1,  dca_batched, dcb_batched, false};

  TIDE_OMP_INDEX shot_idx;
  TIDE_OMP_INDEX y;
  TIDE_OMP_INDEX x;
  TIDE_OMP_PARALLEL_FOR_COLLAPSE3_IF(n_shots >= TIDE_OMP_MIN_PARALLEL_SHOTS)
  for (shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    for (y = 0; y < ny; ++y) {
      for (x = 0; x < nx; ++x) {
        ::tide::born_background_prepare_direct_core<TIDE_DTYPE, StoreT,
                                                    TIDE_STENCIL>(
            params, dca, dcb, lambda_sc_ey, dey_old, dcurl_h_old,
            grad_ca_shot, grad_cb_shot, eta_source_old, work_x, work_z,
            m_eta_hz_x, m_eta_hx_z, step_ratio, y, x, shot_idx);
      }
    }
  }
}

#ifdef __cplusplus
extern "C"
#endif
#ifdef _WIN32
    __declspec(dllexport)
#endif
    void
    FUNC(born_backward_bggrad)(
        TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
        TIDE_DTYPE const *const cq, TIDE_DTYPE const *const dca,
        TIDE_DTYPE const *const dcb, TIDE_DTYPE const *const f0,
        TIDE_DTYPE const *const df, TIDE_DTYPE const *const grad_r,
        TIDE_DTYPE const *const grad_background_r,
        TIDE_DTYPE *const ey_store_1, void *const ey_store_3,
        char const *const *const ey_filenames, TIDE_DTYPE *const curl_store_1,
        void *const curl_store_3, char const *const *const curl_filenames,
        void const *const dey_store, void const *const dcurl_store,
        void *const lambda_store, int64_t const background_n_shots,
        TIDE_DTYPE *const ey, TIDE_DTYPE *const hx, TIDE_DTYPE *const hz,
        TIDE_DTYPE *const dey, TIDE_DTYPE *const dhx, TIDE_DTYPE *const dhz,
        TIDE_DTYPE *const grad_f0, TIDE_DTYPE *const grad_df,
        TIDE_DTYPE *const grad_ca, TIDE_DTYPE *const grad_cb,
        TIDE_DTYPE *const grad_dca, TIDE_DTYPE *const grad_dcb,
        TIDE_DTYPE *const m_lambda_ey_x,
        TIDE_DTYPE *const m_lambda_ey_z,
        TIDE_DTYPE *const m_lambda_hx_z,
        TIDE_DTYPE *const m_lambda_hz_x,
        TIDE_DTYPE *const m_eta_ey_x, TIDE_DTYPE *const m_eta_ey_z,
        TIDE_DTYPE *const m_eta_hx_z, TIDE_DTYPE *const m_eta_hz_x,
        TIDE_DTYPE *const eta_source_old, TIDE_DTYPE *const work_x,
        TIDE_DTYPE *const work_z, TIDE_DTYPE *const grad_ca_shot,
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
        TIDE_DTYPE const rdy, TIDE_DTYPE const rdx, TIDE_DTYPE const dt,
        int64_t const nt, int64_t const n_shots, int64_t const ny,
        int64_t const nx, int64_t const n_sources_per_shot,
        int64_t const n_receivers_per_shot, int64_t const step_ratio,
        int64_t const storage_mode, int64_t const storage_format,
        int64_t const shot_bytes_uncomp, bool const store_ey_needed,
        bool const store_curl_needed,
        bool const capture_background_adjoint,
        bool const reuse_background_adjoint,
        bool const ca_batched, bool const cb_batched, bool const cq_batched,
        int64_t const start_t, int64_t const pml_y0, int64_t const pml_x0,
        int64_t const pml_y1, int64_t const pml_x1, int64_t const n_threads,
        int64_t const device /* unused for CPU */,
        void *const compute_stream_handle, void *const storage_stream_handle) {

  (void)device;
  (void)compute_stream_handle;
  (void)storage_stream_handle;
  (void)adjoint_memory_scratch;
  (void)dt;
  (void)f0;
  (void)df;
  (void)ey_store_3;
  (void)curl_store_3;
  (void)lambda_store;
  (void)background_n_shots;
  (void)capture_background_adjoint;
  (void)reuse_background_adjoint;
#ifdef _OPENMP
  int const prev_threads = omp_get_max_threads();
  if (n_threads > 0) {
    omp_set_num_threads((int)n_threads);
  }
#else
  (void)n_threads;
#endif

  int64_t const shot_numel = ny * nx;
  int64_t const store_size = n_shots * shot_numel;
  bool const storage_bf16 = (storage_format == STORAGE_FORMAT_BF16);
  TIDE_DTYPE *const lambda_ey = ey;
  TIDE_DTYPE *const lambda_hx = hx;
  TIDE_DTYPE *const lambda_hz = hz;
  TIDE_DTYPE *const eta_ey = dey;
  TIDE_DTYPE *const eta_hx = dhx;
  TIDE_DTYPE *const eta_hz = dhz;
  tide::GridParams<TIDE_DTYPE> const adjoint_params = {
      ay, ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx, kxh, rdy, rdx,
      n_shots, ny, nx, shot_numel, pml_y0, pml_y1, pml_x0, pml_x1,
      ca_batched, cb_batched, cq_batched};

  if (!store_ey_needed || !store_curl_needed) {
    fprintf(stderr,
            "born_backward_bggrad requires both Ey and curl snapshots in the "
            "current CPU prototype.\n");
    abort();
  }
  if (step_ratio != 1) {
    fprintf(stderr,
            "born_backward_bggrad currently requires step_ratio=1 in the "
            "TM2D CPU prototype.\n");
    abort();
  }
  if (dey_store == NULL || dcurl_store == NULL) {
    fprintf(stderr,
            "born_backward_bggrad requires explicit scattered snapshots.\n");
    abort();
  }


  memset(lambda_ey, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(lambda_hx, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(lambda_hz, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(eta_ey, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(eta_hx, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(eta_hz, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(m_lambda_ey_x, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(m_lambda_ey_z, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(m_lambda_hx_z, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(m_lambda_hz_x, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(m_eta_ey_x, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(m_eta_ey_z, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(m_eta_hx_z, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(m_eta_hz_x, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  memset(eta_source_old, 0, (size_t)store_size * sizeof(TIDE_DTYPE));

  for (int64_t t = start_t - 1; t >= start_t - nt; --t) {
    int64_t const store_idx = t / step_ratio;
    bool const do_grad = (t % step_ratio) == 0;
    bool const load_ey = do_grad && store_ey_needed;
    bool const load_curl = do_grad && store_curl_needed;
    int64_t const store_offset = store_idx * store_size;
    size_t const direct_store_offset =
        (size_t)store_idx * (size_t)shot_bytes_uncomp * (size_t)n_shots;
    void const *const dey_store_t =
        (uint8_t const *)dey_store + direct_store_offset;
    void const *const dcurl_store_t =
        (uint8_t const *)dcurl_store + direct_store_offset;


    if (n_receivers_per_shot > 0) {
      add_sources_ey(lambda_ey, grad_r + t * n_shots * n_receivers_per_shot,
                     receivers_i, n_shots, shot_numel, n_receivers_per_shot);
      add_sources_ey(
          eta_ey,
          grad_background_r + t * n_shots * n_receivers_per_shot,
          receivers_i, n_shots, shot_numel, n_receivers_per_shot);
    }
    backward_e_adj(
        adjoint_params, cb, lambda_ey, lambda_hx, lambda_hz,
        m_lambda_hx_z, m_lambda_hz_x, work_x, work_z);
    backward_e_adj(
        adjoint_params, cb, eta_ey, eta_hx, eta_hz,
        m_eta_hx_z, m_eta_hz_x, work_x, work_z);

    if (do_grad && storage_bf16) {
      tide_bfloat16 *const ey_store_1_t =
          (tide_bfloat16 *)ey_store_1 + store_offset;
      tide_bfloat16 *const curl_store_1_t =
          (tide_bfloat16 *)curl_store_1 + store_offset;
      born_background_prepare_direct<tide_bfloat16>(
          dca, dcb, lambda_ey,
          (tide_bfloat16 const *)dey_store_t,
          (tide_bfloat16 const *)dcurl_store_t, grad_ca_shot, grad_cb_shot,
          eta_source_old, work_x, work_z, m_eta_hz_x, m_eta_hx_z,
          ay, ayh, ax, axh, by, byh, bx, bxh,
          ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx, shot_numel, pml_y0,
          pml_y1, pml_x0, pml_x1, ca_batched, cb_batched, step_ratio);
      born_backward_apply_e_to_h(work_x, work_z, eta_hx, eta_hz, ay, ayh, ax,
                                 axh, by, byh, bx, bxh, ky, kyh, kx, kxh, rdy,
                                 rdx, n_shots, ny, nx, shot_numel, pml_y0,
                                 pml_y1, pml_x0, pml_x1);
      coeff_grad<tide_bfloat16>(
          lambda_ey, ey_store_1_t, curl_store_1_t, grad_dca_shot,
          grad_dcb_shot, n_shots, ny, nx, shot_numel, true, true, step_ratio);
    } else if (do_grad) {
      TIDE_DTYPE *const ey_store_1_t = ey_store_1 + store_offset;
      TIDE_DTYPE *const curl_store_1_t = curl_store_1 + store_offset;
      born_background_prepare_direct<TIDE_DTYPE>(
          dca, dcb, lambda_ey,
          (TIDE_DTYPE const *)dey_store_t,
          (TIDE_DTYPE const *)dcurl_store_t, grad_ca_shot, grad_cb_shot,
          eta_source_old, work_x, work_z, m_eta_hz_x, m_eta_hx_z,
          ay, ayh, ax, axh, by, byh, bx, bxh,
          ky, kyh, kx, kxh, rdy, rdx, n_shots, ny, nx, shot_numel, pml_y0,
          pml_y1, pml_x0, pml_x1, ca_batched, cb_batched, step_ratio);
      born_backward_apply_e_to_h(work_x, work_z, eta_hx, eta_hz, ay, ayh, ax,
                                 axh, by, byh, bx, bxh, ky, kyh, kx, kxh, rdy,
                                 rdx, n_shots, ny, nx, shot_numel, pml_y0,
                                 pml_y1, pml_x0, pml_x1);
      coeff_grad<TIDE_DTYPE>(
          lambda_ey, ey_store_1_t, curl_store_1_t, grad_dca_shot,
          grad_dcb_shot, n_shots, ny, nx, shot_numel, true, true, step_ratio);
    }

    if (do_grad) {
      if (storage_bf16) {
        tide_bfloat16 *const ey_store_1_t =
            (tide_bfloat16 *)ey_store_1 + store_offset;
        tide_bfloat16 *const curl_store_1_t =
            (tide_bfloat16 *)curl_store_1 + store_offset;
        coeff_grad<tide_bfloat16>(
            eta_ey, ey_store_1_t, curl_store_1_t, grad_ca_shot,
            grad_cb_shot, n_shots, ny, nx, shot_numel, store_ey_needed,
            store_curl_needed, step_ratio);
      } else {
        TIDE_DTYPE *const ey_store_1_t = ey_store_1 + store_offset;
        TIDE_DTYPE *const curl_store_1_t = curl_store_1 + store_offset;
        coeff_grad<TIDE_DTYPE>(
            eta_ey, ey_store_1_t, curl_store_1_t, grad_ca_shot,
            grad_cb_shot, n_shots, ny, nx, shot_numel, store_ey_needed,
            store_curl_needed, step_ratio);
      }
    }

    if (n_sources_per_shot > 0) {
      record_receivers_ey(grad_df + t * n_shots * n_sources_per_shot, lambda_ey,
                          sources_i, n_shots, shot_numel, n_sources_per_shot);
      record_receivers_ey(grad_f0 + t * n_shots * n_sources_per_shot, eta_ey,
                          sources_i, n_shots, shot_numel, n_sources_per_shot);
    }
    backward_h_adj(
        adjoint_params, ca, cq, lambda_hx, lambda_hz, lambda_ey,
        m_lambda_ey_x, m_lambda_ey_z, work_x, work_z);
    backward_h_adj(
        adjoint_params, ca, cq, eta_hx, eta_hz, eta_ey,
        m_eta_ey_x, m_eta_ey_z, work_x, work_z);
    {
      TIDE_OMP_INDEX i;
      TIDE_OMP_PARALLEL_FOR_IF(store_size >= TIDE_OMP_MIN_PARALLEL_SHOTS)
      for (i = 0; i < store_size; ++i) {
        eta_ey[i] += eta_source_old[i];
        eta_source_old[i] = (TIDE_DTYPE)0;
      }
    }

  }

  if (ca_batched) {
    for (int64_t i = 0; i < store_size; ++i) {
      grad_ca[i] += grad_ca_shot[i];
      grad_dca[i] += grad_dca_shot[i];
    }
  } else {
    for (int64_t j = 0; j < shot_numel; ++j) {
      TIDE_DTYPE sum_ca = 0;
      TIDE_DTYPE sum_dca = 0;
      for (int64_t shot = 0; shot < n_shots; ++shot) {
        int64_t const idx = shot * shot_numel + j;
        sum_ca += grad_ca_shot[idx];
        sum_dca += grad_dca_shot[idx];
      }
      grad_ca[j] += sum_ca;
      grad_dca[j] += sum_dca;
    }
  }
  if (cb_batched) {
    for (int64_t i = 0; i < store_size; ++i) {
      grad_cb[i] += grad_cb_shot[i];
      grad_dcb[i] += grad_dcb_shot[i];
    }
  } else {
    for (int64_t j = 0; j < shot_numel; ++j) {
      TIDE_DTYPE sum_cb = 0;
      TIDE_DTYPE sum_dcb = 0;
      for (int64_t shot = 0; shot < n_shots; ++shot) {
        int64_t const idx = shot * shot_numel + j;
        sum_cb += grad_cb_shot[idx];
        sum_dcb += grad_dcb_shot[idx];
      }
      grad_cb[j] += sum_cb;
      grad_dcb[j] += sum_dcb;
    }
  }
#ifdef _OPENMP
  if (n_threads > 0) {
    omp_set_num_threads(prev_threads);
  }
#endif
}

#ifdef __cplusplus
extern "C"
#endif
#ifdef _WIN32
    __declspec(dllexport)
#endif
    void
    FUNC(born_backward)(
        TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
        TIDE_DTYPE const *const cq, TIDE_DTYPE const *const grad_r,
        TIDE_DTYPE *const lambda_ey, TIDE_DTYPE *const lambda_hx,
        TIDE_DTYPE *const lambda_hz, TIDE_DTYPE *const m_lambda_ey_x,
        TIDE_DTYPE *const m_lambda_ey_z, TIDE_DTYPE *const m_lambda_hx_z,
        TIDE_DTYPE *const m_lambda_hz_x, TIDE_DTYPE *const ey_store_1,
        void *const ey_store_3, char const *const *const ey_filenames,
        TIDE_DTYPE *const curl_store_1, void *const curl_store_3,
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
        TIDE_DTYPE const rdy, TIDE_DTYPE const rdx, TIDE_DTYPE const dt,
        int64_t const nt, int64_t const n_shots, int64_t const ny,
        int64_t const nx, int64_t const n_sources_per_shot,
        int64_t const n_receivers_per_shot, int64_t const step_ratio,
        int64_t const storage_mode, int64_t const storage_format,
        int64_t const shot_bytes_uncomp,
        bool const ca_requires_grad, bool const cb_requires_grad,
        bool const ca_batched, bool const cb_batched, bool const cq_batched,
        int64_t const start_t, int64_t const pml_y0, int64_t const pml_x0,
        int64_t const pml_y1, int64_t const pml_x1, int64_t const n_threads,
        int64_t const device /* unused for CPU */, void *const compute_stream,
        void *const storage_stream) {

  (void)device;
  (void)compute_stream;
  (void)storage_stream;
  (void)dt;
  (void)ey_store_3;
  (void)curl_store_3;
#ifdef _OPENMP
  int const prev_threads = omp_get_max_threads();
  if (n_threads > 0) {
    omp_set_num_threads((int)n_threads);
  }
#else
  (void)n_threads;
#endif

  int64_t const shot_numel = ny * nx;
  int64_t const store_size = n_shots * shot_numel;
  tide::GridParams<TIDE_DTYPE> const adjoint_params = {
      ay, ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx, kxh, rdy, rdx,
      n_shots, ny, nx, shot_numel, pml_y0, pml_y1, pml_x0, pml_x1,
      ca_batched, cb_batched, cq_batched};
  bool const storage_bf16 = (storage_format == STORAGE_FORMAT_BF16);
  bool const reduce_grad_ca = ca_requires_grad && !ca_batched;
  bool const reduce_grad_cb = cb_requires_grad && !cb_batched;
  TIDE_DTYPE *grad_ca_accum = grad_ca;
  TIDE_DTYPE *grad_cb_accum = grad_cb;
  if (reduce_grad_ca) {
    grad_ca_accum = grad_ca_shot;
    memset(grad_ca_accum, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  }
  if (reduce_grad_cb) {
    grad_cb_accum = grad_cb_shot;
    memset(grad_cb_accum, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  }


  for (int64_t t = start_t - 1; t >= start_t - nt; --t) {
    int64_t const store_idx = t / step_ratio;
    bool const do_grad = (t % step_ratio) == 0;
    bool const grad_ey = do_grad && ca_requires_grad;
    bool const grad_curl = do_grad && cb_requires_grad;
    int64_t const store_offset = store_idx * store_size;

    if (n_receivers_per_shot > 0) {
      add_sources_ey(lambda_ey, grad_r + t * n_shots * n_receivers_per_shot,
                     receivers_i, n_shots, shot_numel, n_receivers_per_shot);
    }
    if (n_sources_per_shot > 0) {
      record_receivers_ey(grad_f + t * n_shots * n_sources_per_shot, lambda_ey,
                          sources_i, n_shots, shot_numel, n_sources_per_shot);
    }

    if (storage_bf16 && (grad_ey || grad_curl)) {
      tide_bfloat16 *const ey_store_1_t =
          (tide_bfloat16 *)ey_store_1 + store_offset;
      tide_bfloat16 *const curl_store_1_t =
          (tide_bfloat16 *)curl_store_1 + store_offset;
      coeff_grad<tide_bfloat16>(
          lambda_ey, grad_ey ? ey_store_1_t : NULL,
          grad_curl ? curl_store_1_t : NULL, grad_ca_accum, grad_cb_accum,
          n_shots, ny, nx, shot_numel, grad_ey, grad_curl, step_ratio);
    } else if (grad_ey || grad_curl) {
      TIDE_DTYPE *const ey_store_1_t = ey_store_1 + store_offset;
      TIDE_DTYPE *const curl_store_1_t = curl_store_1 + store_offset;
      coeff_grad<TIDE_DTYPE>(
          lambda_ey, grad_ey ? ey_store_1_t : NULL,
          grad_curl ? curl_store_1_t : NULL, grad_ca_accum, grad_cb_accum,
          n_shots, ny, nx, shot_numel, grad_ey, grad_curl, step_ratio);
    }
    backward_e_adj(adjoint_params, cb, lambda_ey, lambda_hx, lambda_hz,
                   m_lambda_hx_z, m_lambda_hz_x, work_x, work_z);
    backward_h_adj(adjoint_params, ca, cq, lambda_hx, lambda_hz, lambda_ey,
                   m_lambda_ey_x, m_lambda_ey_z, work_x, work_z);
  }

  if (reduce_grad_ca) {
    for (int64_t j = 0; j < shot_numel; ++j) {
      TIDE_DTYPE sum = 0;
      for (int64_t shot = 0; shot < n_shots; ++shot) {
        sum += grad_ca_accum[shot * shot_numel + j];
      }
      grad_ca[j] += sum;
    }
  }
  if (reduce_grad_cb) {
    for (int64_t j = 0; j < shot_numel; ++j) {
      TIDE_DTYPE sum = 0;
      for (int64_t shot = 0; shot < n_shots; ++shot) {
        sum += grad_cb_accum[shot * shot_numel + j];
      }
      grad_cb[j] += sum;
    }
  }

#ifdef _OPENMP
  if (n_threads > 0) {
    omp_set_num_threads(prev_threads);
  }
#endif
}

/*
 * Full backward pass for Maxwell TM equations
 *
 * Implements the Adjoint State Method to compute:
 *   - grad_ca: gradient w.r.t. C_a coefficient
 *   - grad_cb: gradient w.r.t. C_b coefficient
 *   - grad_eps: gradient w.r.t. epsilon_r
 *   - grad_sigma: gradient w.r.t. conductivity
 *   - grad_f: gradient w.r.t. source amplitudes
 */
#ifdef __cplusplus
extern "C"
#endif
#ifdef _WIN32
    __declspec(dllexport)
#endif
    void
    FUNC(backward)(
        TIDE_DTYPE const *const ca, TIDE_DTYPE const *const cb,
        TIDE_DTYPE const *const cq, TIDE_DTYPE const *const grad_r,
        TIDE_DTYPE *const lambda_ey, TIDE_DTYPE *const lambda_hx,
        TIDE_DTYPE *const lambda_hz, TIDE_DTYPE *const m_lambda_ey_x,
        TIDE_DTYPE *const m_lambda_ey_z, TIDE_DTYPE *const m_lambda_hx_z,
        TIDE_DTYPE *const m_lambda_hz_x,
        TIDE_DTYPE *const adjoint_memory_scratch,
        TIDE_DTYPE *const ey_store_1,
        void *const ey_store_3, char const *const *const ey_filenames,
        TIDE_DTYPE *const curl_store_1, void *const curl_store_3,
        char const *const *const curl_filenames, TIDE_DTYPE *const grad_f,
        TIDE_DTYPE *const grad_ca, TIDE_DTYPE *const grad_cb,
        TIDE_DTYPE *const grad_ca_shot,
        TIDE_DTYPE *const grad_cb_shot,
        TIDE_DTYPE const *const ay, TIDE_DTYPE const *const by,
        TIDE_DTYPE const *const ayh, TIDE_DTYPE const *const byh,
        TIDE_DTYPE const *const ax, TIDE_DTYPE const *const bx,
        TIDE_DTYPE const *const axh, TIDE_DTYPE const *const bxh,
        TIDE_DTYPE const *const ky, TIDE_DTYPE const *const kyh,
        TIDE_DTYPE const *const kx, TIDE_DTYPE const *const kxh,
        int64_t const *const sources_i, int64_t const *const receivers_i,
        TIDE_DTYPE const rdy, TIDE_DTYPE const rdx, TIDE_DTYPE const dt,
        int64_t const nt, int64_t const n_shots, int64_t const ny,
        int64_t const nx, int64_t const n_sources_per_shot,
        int64_t const n_receivers_per_shot, int64_t const step_ratio,
        int64_t const storage_mode, int64_t const storage_format,
        int64_t const shot_bytes_uncomp,
        bool const ca_requires_grad, bool const cb_requires_grad,
        bool const physical_snapshots, bool const ca_batched,
        bool const cb_batched, bool const cq_batched,
        int64_t const start_t, int64_t const pml_y0, int64_t const pml_x0,
        int64_t const pml_y1, int64_t const pml_x1, int64_t const n_threads,
        int64_t const device /* unused for CPU */, void *const compute_stream,
        void *const storage_stream) {

  (void)device;
  (void)compute_stream;
  (void)storage_stream;
  (void)ey_store_3;
  (void)curl_store_3;
#ifdef _OPENMP
  int const prev_threads = omp_get_max_threads();
  if (n_threads > 0) {
    omp_set_num_threads((int)n_threads);
  }
#else
  (void)n_threads;
#endif

  int64_t const shot_numel = ny * nx;
  int64_t const store_size = n_shots * shot_numel;
  TIDE_DTYPE *const work_x = adjoint_memory_scratch;
  TIDE_DTYPE *const work_z = adjoint_memory_scratch + store_size;
  tide::GridParams<TIDE_DTYPE> const adjoint_params = {
      ay, ayh, ax, axh, by, byh, bx, bxh, ky, kyh, kx, kxh, rdy, rdx,
      n_shots, ny, nx, shot_numel, pml_y0, pml_y1, pml_x0, pml_x1,
      ca_batched, cb_batched, cq_batched};
  bool const storage_bf16 = (storage_format == STORAGE_FORMAT_BF16);
  bool const reduce_grad_ca = ca_requires_grad && !ca_batched;
  bool const reduce_grad_cb = cb_requires_grad && !cb_batched;
  TIDE_DTYPE *grad_ca_accum = grad_ca;
  TIDE_DTYPE *grad_cb_accum = grad_cb;
  if (reduce_grad_ca) {
    grad_ca_accum = grad_ca_shot;
    memset(grad_ca_accum, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  }
  if (reduce_grad_cb) {
    grad_cb_accum = grad_cb_shot;
    memset(grad_cb_accum, 0, (size_t)store_size * sizeof(TIDE_DTYPE));
  }

  for (int64_t t = start_t - 1; t >= start_t - nt; --t) {
    int64_t const store_idx = t / step_ratio;
    bool const do_grad = (t % step_ratio) == 0;
    bool const grad_ey = do_grad && ca_requires_grad;
    bool const grad_curl = do_grad && cb_requires_grad;
    int64_t const store_offset = store_idx * store_size;

    if (n_receivers_per_shot > 0) {
      add_sources_ey(lambda_ey, grad_r + t * n_shots * n_receivers_per_shot,
                     receivers_i, n_shots, shot_numel, n_receivers_per_shot);
    }

    if (n_sources_per_shot > 0) {
      record_receivers_ey(grad_f + t * n_shots * n_sources_per_shot, lambda_ey,
                          sources_i, n_shots, shot_numel, n_sources_per_shot);
    }

    if (storage_bf16 && (grad_ey || grad_curl)) {
      tide_bfloat16 *const ey_store_1_t =
          (tide_bfloat16 *)ey_store_1 + store_offset;
      tide_bfloat16 *const curl_store_1_t =
          (tide_bfloat16 *)curl_store_1 + store_offset;
      if (physical_snapshots) {
        physical_grad<tide_bfloat16>(
            lambda_ey, grad_ey ? ey_store_1_t : NULL,
            grad_curl ? curl_store_1_t : NULL, cb, grad_ca_accum, grad_cb_accum,
            n_shots, ny, nx, shot_numel, grad_ey, grad_curl, cb_batched, dt,
            step_ratio);
      } else {
        coeff_grad<tide_bfloat16>(
            lambda_ey, grad_ey ? ey_store_1_t : NULL,
            grad_curl ? curl_store_1_t : NULL, grad_ca_accum, grad_cb_accum,
            n_shots, ny, nx, shot_numel, grad_ey, grad_curl, step_ratio);
      }
    } else if (grad_ey || grad_curl) {
      TIDE_DTYPE *const ey_store_1_t =
          ey_store_1 + store_offset;
      TIDE_DTYPE *const curl_store_1_t =
          curl_store_1 + store_offset;
      if (physical_snapshots) {
        physical_grad<TIDE_DTYPE>(
            lambda_ey, grad_ey ? ey_store_1_t : NULL,
            grad_curl ? curl_store_1_t : NULL, cb, grad_ca_accum, grad_cb_accum,
            n_shots, ny, nx, shot_numel, grad_ey, grad_curl, cb_batched, dt,
            step_ratio);
      } else {
        coeff_grad<TIDE_DTYPE>(
            lambda_ey, grad_ey ? ey_store_1_t : NULL,
            grad_curl ? curl_store_1_t : NULL, grad_ca_accum, grad_cb_accum,
            n_shots, ny, nx, shot_numel, grad_ey, grad_curl, step_ratio);
      }
    }
    backward_e_adj(adjoint_params, cb, lambda_ey, lambda_hx, lambda_hz,
                   m_lambda_hx_z, m_lambda_hz_x, work_x, work_z);
    backward_h_adj(adjoint_params, ca, cq, lambda_hx, lambda_hz, lambda_ey,
                   m_lambda_ey_x, m_lambda_ey_z, work_x, work_z);
  }

  if (reduce_grad_ca) {
    TIDE_OMP_INDEX j;
    TIDE_OMP_PARALLEL_FOR_IF(shot_numel >= 4096)
    for (j = 0; j < shot_numel; ++j) {
      TIDE_DTYPE sum = (TIDE_DTYPE)0;
      for (int64_t shot = 0; shot < n_shots; ++shot) {
        sum += grad_ca_accum[shot * shot_numel + j];
      }
      grad_ca[j] += sum;
    }
  }

  if (reduce_grad_cb) {
    TIDE_OMP_INDEX j;
    TIDE_OMP_PARALLEL_FOR_IF(shot_numel >= 4096)
    for (j = 0; j < shot_numel; ++j) {
      TIDE_DTYPE sum = (TIDE_DTYPE)0;
      for (int64_t shot = 0; shot < n_shots; ++shot) {
        sum += grad_cb_accum[shot * shot_numel + j];
      }
      grad_cb[j] += sum;
    }
  }

#ifdef _OPENMP
  if (n_threads > 0) {
    omp_set_num_threads(prev_threads);
  }
#endif
}

#include "maxwell_tm_native_wrapper.inc"

#undef EY
#undef HX
#undef HZ


} // namespace FUNC(Inst)
