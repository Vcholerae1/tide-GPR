static inline bool tide_plan_flag(const TideNativePlanConfig *const plan,
                                  uint32_t const flag) {
  return (plan->flags & flag) != 0;
}

extern "C" TideNativeStatus FUNC(execute_forward_grouped)(
    TideNativePlanConfig const *const plan,
    TideNativeBufferSet *const buffers,
    TideNativeStorage const *const storage,
    TideNativeWorkspace *const workspace) {
  if (plan == nullptr || buffers == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }

  TideForwardStorage legacy_storage{};
  TideForwardStorage const *legacy_storage_ptr = nullptr;
  if (storage != nullptr && storage->role_count > 0) {
    legacy_storage.slots[0].store_1 = storage->roles[TIDE_TM2D_STORAGE_EY];
    legacy_storage.slots[1].store_1 = storage->roles[TIDE_TM2D_STORAGE_CURL_H];
    legacy_storage.mode = STORAGE_DEVICE;
    legacy_storage.format = storage->format;
    legacy_storage.shot_bytes_uncomp = storage->shot_bytes;
    legacy_storage.ca_requires_grad =
        tide_plan_flag(plan, TIDE_PLAN_CA_REQUIRES_GRAD);
    legacy_storage.cb_requires_grad =
        tide_plan_flag(plan, TIDE_PLAN_CB_REQUIRES_GRAD);
    legacy_storage_ptr = &legacy_storage;
  }

  FUNC(forward)(
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CA]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CB]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CQ]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_SOURCE]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_EY]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_HX]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_HZ]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_MEMORY_EY_X]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_MEMORY_EY_Z]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_MEMORY_HX_Z]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_MEMORY_HZ_X]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_DEBYE_A]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_DEBYE_B]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_DEBYE_CP]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_POLARIZATION]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_EY_PREVIOUS]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_RECEIVER]),
      plan->n_poles,
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_AY]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_BY]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_AYH]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_BYH]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_AX]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_BX]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_AXH]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_BXH]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_KY]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_KYH]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_KX]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_KXH]),
      reinterpret_cast<int64_t const *>(buffers->slots[TIDE_TM2D_SOURCE_INDEX]),
      reinterpret_cast<int64_t const *>(buffers->slots[TIDE_TM2D_RECEIVER_INDEX]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[0]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[1]),
      static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots, plan->ny,
      plan->nx, plan->n_sources_per_shot, plan->n_receivers_per_shot,
      plan->step_ratio, tide_plan_flag(plan, TIDE_PLAN_HAS_DISPERSION),
      tide_plan_flag(plan, TIDE_PLAN_CA_BATCHED),
      tide_plan_flag(plan, TIDE_PLAN_CB_BATCHED),
      tide_plan_flag(plan, TIDE_PLAN_CQ_BATCHED), plan->start_t, plan->pml[0],
      plan->pml[1], plan->pml[2], plan->pml[3], plan->n_threads,
      plan->device_index, workspace != nullptr ? workspace->stream : nullptr,
      legacy_storage_ptr);
  return TIDE_NATIVE_OK;
}

extern "C" TideNativeStatus FUNC(execute_vjp_grouped)(
    TideNativePlanConfig const *const plan,
    TideNativeBufferSet *const buffers,
    TideNativeStorage const *const storage,
    TideNativeWorkspace *const workspace) {
  if (plan == nullptr || buffers == nullptr || storage == nullptr ||
      workspace == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }

  FUNC(backward)(
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CA]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CB]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CQ]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_GRAD_RECEIVER]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_LAMBDA_EY]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_LAMBDA_HX]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_LAMBDA_HZ]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_MEMORY_LAMBDA_EY_X]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_MEMORY_LAMBDA_EY_Z]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_MEMORY_LAMBDA_HX_Z]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_MEMORY_LAMBDA_HZ_X]),
      reinterpret_cast<TIDE_DTYPE *>(
          workspace->slots[TIDE_TM2D_WORKSPACE_ADJOINT_MEMORY]),
      reinterpret_cast<TIDE_DTYPE *>(storage->roles[TIDE_TM2D_STORAGE_EY]),
      nullptr, nullptr,
      reinterpret_cast<TIDE_DTYPE *>(storage->roles[TIDE_TM2D_STORAGE_CURL_H]),
      nullptr, nullptr,
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_GRAD_SOURCE]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_GRAD_CA]),
      reinterpret_cast<TIDE_DTYPE *>(buffers->slots[TIDE_TM2D_GRAD_CB]),
      reinterpret_cast<TIDE_DTYPE *>(
          workspace->slots[TIDE_TM2D_WORKSPACE_GRAD_CA_PER_SHOT]),
      reinterpret_cast<TIDE_DTYPE *>(
          workspace->slots[TIDE_TM2D_WORKSPACE_GRAD_CB_PER_SHOT]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_AY]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_BY]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_AYH]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_BYH]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_AX]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_BX]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_AXH]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_BXH]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_KY]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_KYH]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_KX]),
      reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[TIDE_TM2D_CPML_KXH]),
      reinterpret_cast<int64_t const *>(buffers->slots[TIDE_TM2D_SOURCE_INDEX]),
      reinterpret_cast<int64_t const *>(buffers->slots[TIDE_TM2D_RECEIVER_INDEX]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[0]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[1]),
      static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots, plan->ny,
      plan->nx, plan->n_sources_per_shot, plan->n_receivers_per_shot,
      plan->step_ratio, STORAGE_DEVICE, storage->format, storage->shot_bytes,
      tide_plan_flag(plan, TIDE_PLAN_CA_REQUIRES_GRAD),
      tide_plan_flag(plan, TIDE_PLAN_CB_REQUIRES_GRAD),
      tide_plan_flag(plan, TIDE_PLAN_PHYSICAL_SNAPSHOTS),
      tide_plan_flag(plan, TIDE_PLAN_CA_BATCHED),
      tide_plan_flag(plan, TIDE_PLAN_CB_BATCHED),
      tide_plan_flag(plan, TIDE_PLAN_CQ_BATCHED), plan->start_t, plan->pml[0],
      plan->pml[1], plan->pml[2], plan->pml[3], plan->n_threads,
      plan->device_index, workspace->stream, nullptr);
  return TIDE_NATIVE_OK;
}

#define TIDE_TM_CONST(role)                                                    \
  reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[(role)])
#define TIDE_TM_MUT(role) reinterpret_cast<TIDE_DTYPE *>(buffers->slots[(role)])
#define TIDE_TM_INDEX(role) reinterpret_cast<int64_t const *>(buffers->slots[(role)])
#define TIDE_TM_STORE(role) storage->roles[(role)]
#define TIDE_TM_WORK(role)                                                     \
  reinterpret_cast<TIDE_DTYPE *>(workspace->slots[(role)])

extern "C" TideNativeStatus FUNC(execute_jvp_grouped)(
    TideNativePlanConfig const *const plan,
    TideNativeBufferSet *const buffers,
    TideNativeStorage const *const storage,
    TideNativeWorkspace *const workspace) {
  if (plan == nullptr || buffers == nullptr || workspace == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }

  if (tide_plan_flag(plan, TIDE_PLAN_REUSE_BACKGROUND)) {
#ifdef __CUDACC__
    if (storage == nullptr) {
      return TIDE_NATIVE_INVALID_ARGUMENT;
    }
    FUNC(born_tangent_forward_with_storage)(
        TIDE_TM_CONST(TIDE_TM2D_CA), TIDE_TM_CONST(TIDE_TM2D_CB),
        TIDE_TM_CONST(TIDE_TM2D_CQ), TIDE_TM_CONST(TIDE_TM2D_DCA),
        TIDE_TM_CONST(TIDE_TM2D_DCB), TIDE_TM_CONST(TIDE_TM2D_D_SOURCE),
        TIDE_TM_MUT(TIDE_TM2D_D_EY), TIDE_TM_MUT(TIDE_TM2D_D_HX),
        TIDE_TM_MUT(TIDE_TM2D_D_HZ), TIDE_TM_MUT(TIDE_TM2D_D_MEMORY_EY_X),
        TIDE_TM_MUT(TIDE_TM2D_D_MEMORY_EY_Z),
        TIDE_TM_MUT(TIDE_TM2D_D_MEMORY_HX_Z),
        TIDE_TM_MUT(TIDE_TM2D_D_MEMORY_HZ_X),
        TIDE_TM_MUT(TIDE_TM2D_D_RECEIVER),
        TIDE_TM_STORE(TIDE_TM2D_STORAGE_EY),
        TIDE_TM_STORE(TIDE_TM2D_STORAGE_CURL_H),
        TIDE_TM_STORE(TIDE_TM2D_STORAGE_DIRECT_EY),
        TIDE_TM_STORE(TIDE_TM2D_STORAGE_DIRECT_CURL_H),
        TIDE_TM_CONST(TIDE_TM2D_CPML_AY), TIDE_TM_CONST(TIDE_TM2D_CPML_BY),
        TIDE_TM_CONST(TIDE_TM2D_CPML_AYH), TIDE_TM_CONST(TIDE_TM2D_CPML_BYH),
        TIDE_TM_CONST(TIDE_TM2D_CPML_AX), TIDE_TM_CONST(TIDE_TM2D_CPML_BX),
        TIDE_TM_CONST(TIDE_TM2D_CPML_AXH), TIDE_TM_CONST(TIDE_TM2D_CPML_BXH),
        TIDE_TM_CONST(TIDE_TM2D_CPML_KY), TIDE_TM_CONST(TIDE_TM2D_CPML_KYH),
        TIDE_TM_CONST(TIDE_TM2D_CPML_KX), TIDE_TM_CONST(TIDE_TM2D_CPML_KXH),
        TIDE_TM_INDEX(TIDE_TM2D_SOURCE_INDEX),
        TIDE_TM_INDEX(TIDE_TM2D_RECEIVER_INDEX),
        static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[0]),
        static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[1]),
        static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots, plan->ny,
        plan->nx, plan->n_sources_per_shot, plan->n_receivers_per_shot,
        plan->step_ratio, storage->format, plan->background_n_shots,
        tide_plan_flag(plan, TIDE_PLAN_CA_BATCHED),
        tide_plan_flag(plan, TIDE_PLAN_CB_BATCHED),
        tide_plan_flag(plan, TIDE_PLAN_CQ_BATCHED), plan->start_t, plan->pml[0],
        plan->pml[1], plan->pml[2], plan->pml[3], plan->n_threads,
        plan->device_index, workspace->stream);
    return TIDE_NATIVE_OK;
#else
    return TIDE_NATIVE_UNSUPPORTED;
#endif
  }

  if (storage != nullptr && storage->role_count > 0) {
    FUNC(born_forward_with_storage)(
        TIDE_TM_CONST(TIDE_TM2D_CA), TIDE_TM_CONST(TIDE_TM2D_CB),
        TIDE_TM_CONST(TIDE_TM2D_CQ), TIDE_TM_CONST(TIDE_TM2D_DCA),
        TIDE_TM_CONST(TIDE_TM2D_DCB), TIDE_TM_CONST(TIDE_TM2D_SOURCE),
        TIDE_TM_CONST(TIDE_TM2D_D_SOURCE), TIDE_TM_MUT(TIDE_TM2D_EY),
        TIDE_TM_MUT(TIDE_TM2D_HX), TIDE_TM_MUT(TIDE_TM2D_HZ),
        TIDE_TM_MUT(TIDE_TM2D_MEMORY_EY_X),
        TIDE_TM_MUT(TIDE_TM2D_MEMORY_EY_Z),
        TIDE_TM_MUT(TIDE_TM2D_MEMORY_HX_Z),
        TIDE_TM_MUT(TIDE_TM2D_MEMORY_HZ_X), TIDE_TM_MUT(TIDE_TM2D_D_EY),
        TIDE_TM_MUT(TIDE_TM2D_D_HX), TIDE_TM_MUT(TIDE_TM2D_D_HZ),
        TIDE_TM_MUT(TIDE_TM2D_D_MEMORY_EY_X),
        TIDE_TM_MUT(TIDE_TM2D_D_MEMORY_EY_Z),
        TIDE_TM_MUT(TIDE_TM2D_D_MEMORY_HX_Z),
        TIDE_TM_MUT(TIDE_TM2D_D_MEMORY_HZ_X),
        TIDE_TM_MUT(TIDE_TM2D_D_RECEIVER),
        TIDE_TM_MUT(TIDE_TM2D_BACKGROUND_RECEIVER),
        reinterpret_cast<TIDE_DTYPE *>(TIDE_TM_STORE(TIDE_TM2D_STORAGE_EY)),
        nullptr, nullptr,
        reinterpret_cast<TIDE_DTYPE *>(
            TIDE_TM_STORE(TIDE_TM2D_STORAGE_CURL_H)),
        nullptr, nullptr, TIDE_TM_STORE(TIDE_TM2D_STORAGE_DIRECT_EY),
        TIDE_TM_STORE(TIDE_TM2D_STORAGE_DIRECT_CURL_H),
        TIDE_TM_CONST(TIDE_TM2D_CPML_AY), TIDE_TM_CONST(TIDE_TM2D_CPML_BY),
        TIDE_TM_CONST(TIDE_TM2D_CPML_AYH), TIDE_TM_CONST(TIDE_TM2D_CPML_BYH),
        TIDE_TM_CONST(TIDE_TM2D_CPML_AX), TIDE_TM_CONST(TIDE_TM2D_CPML_BX),
        TIDE_TM_CONST(TIDE_TM2D_CPML_AXH), TIDE_TM_CONST(TIDE_TM2D_CPML_BXH),
        TIDE_TM_CONST(TIDE_TM2D_CPML_KY), TIDE_TM_CONST(TIDE_TM2D_CPML_KYH),
        TIDE_TM_CONST(TIDE_TM2D_CPML_KX), TIDE_TM_CONST(TIDE_TM2D_CPML_KXH),
        TIDE_TM_INDEX(TIDE_TM2D_SOURCE_INDEX),
        TIDE_TM_INDEX(TIDE_TM2D_RECEIVER_INDEX),
        static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[0]),
        static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[1]),
        static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots, plan->ny,
        plan->nx, plan->n_sources_per_shot, plan->n_receivers_per_shot,
        plan->step_ratio, STORAGE_DEVICE, storage->format, storage->shot_bytes,
        tide_plan_flag(plan, TIDE_PLAN_STORE_EY),
        tide_plan_flag(plan, TIDE_PLAN_STORE_CURL_H),
        tide_plan_flag(plan, TIDE_PLAN_CA_BATCHED),
        tide_plan_flag(plan, TIDE_PLAN_CB_BATCHED),
        tide_plan_flag(plan, TIDE_PLAN_CQ_BATCHED), plan->start_t, plan->pml[0],
        plan->pml[1], plan->pml[2], plan->pml[3], plan->n_threads,
        plan->device_index, workspace->stream, nullptr);
    return TIDE_NATIVE_OK;
  }

  FUNC(born_forward)(
      TIDE_TM_CONST(TIDE_TM2D_CA), TIDE_TM_CONST(TIDE_TM2D_CB),
      TIDE_TM_CONST(TIDE_TM2D_CQ), TIDE_TM_CONST(TIDE_TM2D_DCA),
      TIDE_TM_CONST(TIDE_TM2D_DCB), TIDE_TM_CONST(TIDE_TM2D_SOURCE),
      TIDE_TM_CONST(TIDE_TM2D_D_SOURCE), TIDE_TM_MUT(TIDE_TM2D_EY),
      TIDE_TM_MUT(TIDE_TM2D_HX), TIDE_TM_MUT(TIDE_TM2D_HZ),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_EY_X),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_EY_Z),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_HX_Z),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_HZ_X), TIDE_TM_MUT(TIDE_TM2D_D_EY),
      TIDE_TM_MUT(TIDE_TM2D_D_HX), TIDE_TM_MUT(TIDE_TM2D_D_HZ),
      TIDE_TM_MUT(TIDE_TM2D_D_MEMORY_EY_X),
      TIDE_TM_MUT(TIDE_TM2D_D_MEMORY_EY_Z),
      TIDE_TM_MUT(TIDE_TM2D_D_MEMORY_HX_Z),
      TIDE_TM_MUT(TIDE_TM2D_D_MEMORY_HZ_X),
      TIDE_TM_MUT(TIDE_TM2D_D_RECEIVER),
      TIDE_TM_MUT(TIDE_TM2D_BACKGROUND_RECEIVER),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AY), TIDE_TM_CONST(TIDE_TM2D_CPML_BY),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AYH), TIDE_TM_CONST(TIDE_TM2D_CPML_BYH),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AX), TIDE_TM_CONST(TIDE_TM2D_CPML_BX),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AXH), TIDE_TM_CONST(TIDE_TM2D_CPML_BXH),
      TIDE_TM_CONST(TIDE_TM2D_CPML_KY), TIDE_TM_CONST(TIDE_TM2D_CPML_KYH),
      TIDE_TM_CONST(TIDE_TM2D_CPML_KX), TIDE_TM_CONST(TIDE_TM2D_CPML_KXH),
      TIDE_TM_INDEX(TIDE_TM2D_SOURCE_INDEX),
      TIDE_TM_INDEX(TIDE_TM2D_RECEIVER_INDEX),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[0]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[1]),
      static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots, plan->ny,
      plan->nx, plan->n_sources_per_shot, plan->n_receivers_per_shot,
      plan->step_ratio, tide_plan_flag(plan, TIDE_PLAN_CA_BATCHED),
      tide_plan_flag(plan, TIDE_PLAN_CB_BATCHED),
      tide_plan_flag(plan, TIDE_PLAN_CQ_BATCHED), plan->start_t, plan->pml[0],
      plan->pml[1], plan->pml[2], plan->pml[3], plan->n_threads,
      plan->device_index, workspace->stream);
  return TIDE_NATIVE_OK;
}

extern "C" TideNativeStatus FUNC(execute_jvp_vjp_grouped)(
    TideNativePlanConfig const *const plan,
    TideNativeBufferSet *const buffers,
    TideNativeStorage const *const storage,
    TideNativeWorkspace *const workspace) {
  if (plan == nullptr || buffers == nullptr || storage == nullptr ||
      workspace == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  FUNC(born_backward)(
      TIDE_TM_CONST(TIDE_TM2D_CA), TIDE_TM_CONST(TIDE_TM2D_CB),
      TIDE_TM_CONST(TIDE_TM2D_CQ),
      TIDE_TM_CONST(TIDE_TM2D_GRAD_RECEIVER),
      TIDE_TM_MUT(TIDE_TM2D_LAMBDA_EY), TIDE_TM_MUT(TIDE_TM2D_LAMBDA_HX),
      TIDE_TM_MUT(TIDE_TM2D_LAMBDA_HZ),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_LAMBDA_EY_X),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_LAMBDA_EY_Z),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_LAMBDA_HX_Z),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_LAMBDA_HZ_X),
      reinterpret_cast<TIDE_DTYPE *>(TIDE_TM_STORE(TIDE_TM2D_STORAGE_EY)),
      nullptr, nullptr,
      reinterpret_cast<TIDE_DTYPE *>(
          TIDE_TM_STORE(TIDE_TM2D_STORAGE_CURL_H)),
      nullptr, nullptr, TIDE_TM_MUT(TIDE_TM2D_GRAD_SOURCE),
      TIDE_TM_MUT(TIDE_TM2D_GRAD_DCA), TIDE_TM_MUT(TIDE_TM2D_GRAD_DCB),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_GRAD_DCA_PER_SHOT),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_GRAD_DCB_PER_SHOT),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_WORK_X),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_WORK_Z),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AY), TIDE_TM_CONST(TIDE_TM2D_CPML_BY),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AYH), TIDE_TM_CONST(TIDE_TM2D_CPML_BYH),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AX), TIDE_TM_CONST(TIDE_TM2D_CPML_BX),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AXH), TIDE_TM_CONST(TIDE_TM2D_CPML_BXH),
      TIDE_TM_CONST(TIDE_TM2D_CPML_KY), TIDE_TM_CONST(TIDE_TM2D_CPML_KYH),
      TIDE_TM_CONST(TIDE_TM2D_CPML_KX), TIDE_TM_CONST(TIDE_TM2D_CPML_KXH),
      TIDE_TM_INDEX(TIDE_TM2D_SOURCE_INDEX),
      TIDE_TM_INDEX(TIDE_TM2D_RECEIVER_INDEX),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[0]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[1]),
      static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots, plan->ny,
      plan->nx, plan->n_sources_per_shot, plan->n_receivers_per_shot,
      plan->step_ratio, STORAGE_DEVICE, storage->format, storage->shot_bytes,
      tide_plan_flag(plan, TIDE_PLAN_DCA_REQUIRES_GRAD),
      tide_plan_flag(plan, TIDE_PLAN_DCB_REQUIRES_GRAD),
      tide_plan_flag(plan, TIDE_PLAN_CA_BATCHED),
      tide_plan_flag(plan, TIDE_PLAN_CB_BATCHED),
      tide_plan_flag(plan, TIDE_PLAN_CQ_BATCHED), plan->start_t, plan->pml[0],
      plan->pml[1], plan->pml[2], plan->pml[3], plan->n_threads,
      plan->device_index, workspace->stream, nullptr);
  return TIDE_NATIVE_OK;
}

extern "C" TideNativeStatus FUNC(execute_second_vjp_grouped)(
    TideNativePlanConfig const *const plan,
    TideNativeBufferSet *const buffers,
    TideNativeStorage const *const storage,
    TideNativeWorkspace *const workspace) {
  if (plan == nullptr || buffers == nullptr || storage == nullptr ||
      workspace == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  FUNC(born_backward_bggrad)(
      TIDE_TM_CONST(TIDE_TM2D_CA), TIDE_TM_CONST(TIDE_TM2D_CB),
      TIDE_TM_CONST(TIDE_TM2D_CQ), TIDE_TM_CONST(TIDE_TM2D_DCA),
      TIDE_TM_CONST(TIDE_TM2D_DCB), TIDE_TM_CONST(TIDE_TM2D_SOURCE),
      TIDE_TM_CONST(TIDE_TM2D_D_SOURCE),
      TIDE_TM_CONST(TIDE_TM2D_GRAD_RECEIVER),
      TIDE_TM_CONST(TIDE_TM2D_GRAD_BACKGROUND_RECEIVER),
      reinterpret_cast<TIDE_DTYPE *>(TIDE_TM_STORE(TIDE_TM2D_STORAGE_EY)),
      nullptr, nullptr,
      reinterpret_cast<TIDE_DTYPE *>(
          TIDE_TM_STORE(TIDE_TM2D_STORAGE_CURL_H)),
      nullptr, nullptr, TIDE_TM_STORE(TIDE_TM2D_STORAGE_DIRECT_EY),
      TIDE_TM_STORE(TIDE_TM2D_STORAGE_DIRECT_CURL_H),
      TIDE_TM_STORE(TIDE_TM2D_STORAGE_LAMBDA_EY),
      plan->background_n_shots, TIDE_TM_MUT(TIDE_TM2D_LAMBDA_EY),
      TIDE_TM_MUT(TIDE_TM2D_LAMBDA_HX), TIDE_TM_MUT(TIDE_TM2D_LAMBDA_HZ),
      TIDE_TM_MUT(TIDE_TM2D_ETA_EY), TIDE_TM_MUT(TIDE_TM2D_ETA_HX),
      TIDE_TM_MUT(TIDE_TM2D_ETA_HZ),
      TIDE_TM_MUT(TIDE_TM2D_GRAD_BACKGROUND_SOURCE),
      TIDE_TM_MUT(TIDE_TM2D_GRAD_SOURCE), TIDE_TM_MUT(TIDE_TM2D_GRAD_CA),
      TIDE_TM_MUT(TIDE_TM2D_GRAD_CB), TIDE_TM_MUT(TIDE_TM2D_GRAD_DCA),
      TIDE_TM_MUT(TIDE_TM2D_GRAD_DCB),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_LAMBDA_EY_X),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_LAMBDA_EY_Z),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_LAMBDA_HX_Z),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_LAMBDA_HZ_X),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_ETA_EY_X),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_ETA_EY_Z),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_ETA_HX_Z),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_ETA_HZ_X),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_ETA_SOURCE_OLD),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_WORK_ETA_X),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_WORK_ETA_Z),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_GRAD_CA_PER_SHOT),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_GRAD_CB_PER_SHOT),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_GRAD_DCA_PER_SHOT),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_GRAD_DCB_PER_SHOT),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_ADJOINT_MEMORY),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AY), TIDE_TM_CONST(TIDE_TM2D_CPML_BY),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AYH), TIDE_TM_CONST(TIDE_TM2D_CPML_BYH),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AX), TIDE_TM_CONST(TIDE_TM2D_CPML_BX),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AXH), TIDE_TM_CONST(TIDE_TM2D_CPML_BXH),
      TIDE_TM_CONST(TIDE_TM2D_CPML_KY), TIDE_TM_CONST(TIDE_TM2D_CPML_KYH),
      TIDE_TM_CONST(TIDE_TM2D_CPML_KX), TIDE_TM_CONST(TIDE_TM2D_CPML_KXH),
      TIDE_TM_INDEX(TIDE_TM2D_SOURCE_INDEX),
      TIDE_TM_INDEX(TIDE_TM2D_RECEIVER_INDEX),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[0]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[1]),
      static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots, plan->ny,
      plan->nx, plan->n_sources_per_shot, plan->n_receivers_per_shot,
      plan->step_ratio, STORAGE_DEVICE, storage->format, storage->shot_bytes,
      tide_plan_flag(plan, TIDE_PLAN_STORE_EY),
      tide_plan_flag(plan, TIDE_PLAN_STORE_CURL_H),
      tide_plan_flag(plan, TIDE_PLAN_CAPTURE_BACKGROUND_ADJOINT),
      tide_plan_flag(plan, TIDE_PLAN_REUSE_BACKGROUND_ADJOINT),
      tide_plan_flag(plan, TIDE_PLAN_CA_BATCHED),
      tide_plan_flag(plan, TIDE_PLAN_CB_BATCHED),
      tide_plan_flag(plan, TIDE_PLAN_CQ_BATCHED), plan->start_t, plan->pml[0],
      plan->pml[1], plan->pml[2], plan->pml[3], plan->n_threads,
      plan->device_index, workspace->stream, nullptr);
  return TIDE_NATIVE_OK;
}

extern "C" TideNativeStatus FUNC(execute_background_vjp_grouped)(
    TideNativePlanConfig const *const plan,
    TideNativeBufferSet *const buffers,
    TideNativeStorage const *const storage,
    TideNativeWorkspace *const workspace) {
#ifdef __CUDACC__
  if (plan == nullptr || buffers == nullptr || storage == nullptr ||
      workspace == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  FUNC(background_vjp_reuse)(
      TIDE_TM_CONST(TIDE_TM2D_CA), TIDE_TM_CONST(TIDE_TM2D_CB),
      TIDE_TM_CONST(TIDE_TM2D_CQ),
      TIDE_TM_CONST(TIDE_TM2D_GRAD_BACKGROUND_RECEIVER),
      TIDE_TM_MUT(TIDE_TM2D_LAMBDA_EY), TIDE_TM_MUT(TIDE_TM2D_LAMBDA_HX),
      TIDE_TM_MUT(TIDE_TM2D_LAMBDA_HZ),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_LAMBDA_EY_X),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_LAMBDA_EY_Z),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_LAMBDA_HX_Z),
      TIDE_TM_MUT(TIDE_TM2D_MEMORY_LAMBDA_HZ_X),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_ADJOINT_MEMORY),
      TIDE_TM_STORE(TIDE_TM2D_STORAGE_EY), nullptr, nullptr,
      TIDE_TM_STORE(TIDE_TM2D_STORAGE_CURL_H), nullptr, nullptr,
      TIDE_TM_MUT(TIDE_TM2D_GRAD_BACKGROUND_SOURCE),
      TIDE_TM_MUT(TIDE_TM2D_GRAD_CA), TIDE_TM_MUT(TIDE_TM2D_GRAD_CB),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_GRAD_CA_PER_SHOT),
      TIDE_TM_WORK(TIDE_TM2D_WORKSPACE_GRAD_CB_PER_SHOT),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AY), TIDE_TM_CONST(TIDE_TM2D_CPML_BY),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AYH), TIDE_TM_CONST(TIDE_TM2D_CPML_BYH),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AX), TIDE_TM_CONST(TIDE_TM2D_CPML_BX),
      TIDE_TM_CONST(TIDE_TM2D_CPML_AXH), TIDE_TM_CONST(TIDE_TM2D_CPML_BXH),
      TIDE_TM_CONST(TIDE_TM2D_CPML_KY), TIDE_TM_CONST(TIDE_TM2D_CPML_KYH),
      TIDE_TM_CONST(TIDE_TM2D_CPML_KX), TIDE_TM_CONST(TIDE_TM2D_CPML_KXH),
      TIDE_TM_INDEX(TIDE_TM2D_SOURCE_INDEX),
      TIDE_TM_INDEX(TIDE_TM2D_RECEIVER_INDEX),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[0]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[1]),
      static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots, plan->ny,
      plan->nx, plan->n_sources_per_shot, plan->n_receivers_per_shot,
      plan->step_ratio, STORAGE_DEVICE, storage->format, storage->shot_bytes,
      plan->background_n_shots,
      tide_plan_flag(plan, TIDE_PLAN_CA_REQUIRES_GRAD),
      tide_plan_flag(plan, TIDE_PLAN_CB_REQUIRES_GRAD),
      tide_plan_flag(plan, TIDE_PLAN_PHYSICAL_SNAPSHOTS),
      tide_plan_flag(plan, TIDE_PLAN_CA_BATCHED),
      tide_plan_flag(plan, TIDE_PLAN_CB_BATCHED),
      tide_plan_flag(plan, TIDE_PLAN_CQ_BATCHED), plan->start_t, plan->pml[0],
      plan->pml[1], plan->pml[2], plan->pml[3], plan->n_threads,
      plan->device_index, workspace->stream, nullptr);
  return TIDE_NATIVE_OK;
#else
  (void)plan;
  (void)buffers;
  (void)storage;
  (void)workspace;
  return TIDE_NATIVE_UNSUPPORTED;
#endif
}

#include "native/native_preprocess_wrapper.inc"

#undef TIDE_TM_WORK
#undef TIDE_TM_STORE
#undef TIDE_TM_INDEX
#undef TIDE_TM_MUT
#undef TIDE_TM_CONST
