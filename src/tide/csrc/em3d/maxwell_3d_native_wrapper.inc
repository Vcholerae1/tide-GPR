static inline bool tide_em3d_plan_flag(
    TideNativePlanConfig const *const plan, uint32_t const flag) {
  return (plan->flags & flag) != 0;
}

#define TIDE_EM3D_CONST(role)                                                   \
  reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[(role)])
#define TIDE_EM3D_MUT(role)                                                     \
  reinterpret_cast<TIDE_DTYPE *>(buffers->slots[(role)])
#define TIDE_EM3D_INDEX(role)                                                   \
  reinterpret_cast<int64_t const *>(buffers->slots[(role)])
#define TIDE_EM3D_STORE(role)                                                   \
  reinterpret_cast<TIDE_DTYPE *>(storage->roles[(role)])
#define TIDE_EM3D_WORK(role)                                                    \
  reinterpret_cast<TIDE_DTYPE *>(workspace->slots[(role)])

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
    legacy_storage.slots[0].store_1 =
        storage->roles[TIDE_EM3D_STORAGE_EX];
    legacy_storage.slots[1].store_1 =
        storage->roles[TIDE_EM3D_STORAGE_EY];
    legacy_storage.slots[2].store_1 =
        storage->roles[TIDE_EM3D_STORAGE_EZ];
    legacy_storage.slots[3].store_1 =
        storage->roles[TIDE_EM3D_STORAGE_CURL_X];
    legacy_storage.slots[4].store_1 =
        storage->roles[TIDE_EM3D_STORAGE_CURL_Y];
    legacy_storage.slots[5].store_1 =
        storage->roles[TIDE_EM3D_STORAGE_CURL_Z];
    legacy_storage.mode = STORAGE_DEVICE;
    legacy_storage.format = storage->format;
    legacy_storage.shot_bytes_uncomp = storage->shot_bytes;
    legacy_storage.ca_requires_grad =
        tide_em3d_plan_flag(plan, TIDE_PLAN_CA_REQUIRES_GRAD);
    legacy_storage.cb_requires_grad =
        tide_em3d_plan_flag(plan, TIDE_PLAN_CB_REQUIRES_GRAD);
    legacy_storage_ptr = &legacy_storage;
  }

  FUNC(forward)(
      TIDE_EM3D_CONST(TIDE_EM3D_CA), TIDE_EM3D_CONST(TIDE_EM3D_CB),
      TIDE_EM3D_CONST(TIDE_EM3D_CQ), TIDE_EM3D_CONST(TIDE_EM3D_SOURCE),
      TIDE_EM3D_MUT(TIDE_EM3D_EX), TIDE_EM3D_MUT(TIDE_EM3D_EY),
      TIDE_EM3D_MUT(TIDE_EM3D_EZ), TIDE_EM3D_MUT(TIDE_EM3D_HX),
      TIDE_EM3D_MUT(TIDE_EM3D_HY), TIDE_EM3D_MUT(TIDE_EM3D_HZ),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_HZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_HY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_HX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_HZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_HY_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_HX_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_EY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_EZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_EZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_EX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_EX_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_EY_X),
      TIDE_EM3D_CONST(TIDE_EM3D_DEBYE_A),
      TIDE_EM3D_CONST(TIDE_EM3D_DEBYE_B),
      TIDE_EM3D_CONST(TIDE_EM3D_DEBYE_CP),
      TIDE_EM3D_MUT(TIDE_EM3D_POLARIZATION_EX),
      TIDE_EM3D_MUT(TIDE_EM3D_POLARIZATION_EY),
      TIDE_EM3D_MUT(TIDE_EM3D_POLARIZATION_EZ),
      TIDE_EM3D_MUT(TIDE_EM3D_EX_PREVIOUS),
      TIDE_EM3D_MUT(TIDE_EM3D_EY_PREVIOUS),
      TIDE_EM3D_MUT(TIDE_EM3D_EZ_PREVIOUS),
      TIDE_EM3D_MUT(TIDE_EM3D_RECEIVER), plan->n_poles,
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AXH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BXH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KXH),
      TIDE_EM3D_INDEX(TIDE_EM3D_SOURCE_INDEX),
      TIDE_EM3D_INDEX(TIDE_EM3D_RECEIVER_INDEX),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[0]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[1]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[2]),
      static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots, plan->nz,
      plan->ny, plan->nx, plan->n_sources_per_shot,
      plan->n_receivers_per_shot, plan->step_ratio,
      tide_em3d_plan_flag(plan, TIDE_PLAN_HAS_DISPERSION),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CA_BATCHED),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CB_BATCHED),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CQ_BATCHED), plan->start_t,
      plan->pml[0], plan->pml[1], plan->pml[2], plan->pml[3], plan->pml[4],
      plan->pml[5], plan->source_component, plan->receiver_component,
      plan->n_threads, plan->device_index,
      workspace != nullptr ? workspace->stream : nullptr, legacy_storage_ptr);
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
      TIDE_EM3D_CONST(TIDE_EM3D_CA), TIDE_EM3D_CONST(TIDE_EM3D_CB),
      TIDE_EM3D_CONST(TIDE_EM3D_CQ),
      TIDE_EM3D_CONST(TIDE_EM3D_GRAD_RECEIVER),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_EX),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_EY),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_EZ),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_HX),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_HY),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_HZ),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EX_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EY_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HY_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HX_Y),
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_ADJOINT_MEMORY),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_EX), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_EY), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_EZ), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_CURL_X), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_CURL_Y), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_CURL_Z), nullptr, nullptr,
      TIDE_EM3D_MUT(TIDE_EM3D_GRAD_SOURCE),
      TIDE_EM3D_MUT(TIDE_EM3D_GRAD_CA),
      TIDE_EM3D_MUT(TIDE_EM3D_GRAD_CB), nullptr, nullptr,
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_GRAD_CA_PER_SHOT),
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_GRAD_CB_PER_SHOT),
      tide_em3d_plan_flag(plan, TIDE_PLAN_ZERO_GRAD_ON_ENTRY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AXH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BXH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KXH),
      TIDE_EM3D_INDEX(TIDE_EM3D_SOURCE_INDEX),
      TIDE_EM3D_INDEX(TIDE_EM3D_RECEIVER_INDEX),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[0]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[1]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[2]),
      static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots, plan->nz,
      plan->ny, plan->nx, plan->n_sources_per_shot,
      plan->n_receivers_per_shot, plan->step_ratio, STORAGE_DEVICE,
      storage->format, storage->shot_bytes,
      tide_em3d_plan_flag(plan, TIDE_PLAN_CA_REQUIRES_GRAD),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CB_REQUIRES_GRAD),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CA_BATCHED),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CB_BATCHED),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CQ_BATCHED), plan->start_t,
      plan->pml[0], plan->pml[1], plan->pml[2], plan->pml[3], plan->pml[4],
      plan->pml[5], plan->source_component, plan->receiver_component,
      plan->n_threads, plan->device_index, workspace->stream, nullptr);
  return TIDE_NATIVE_OK;
}

extern "C" TideNativeStatus FUNC(execute_jvp_grouped)(
    TideNativePlanConfig const *const plan,
    TideNativeBufferSet *const buffers,
    TideNativeStorage const *const storage,
    TideNativeWorkspace *const workspace) {
  if (plan == nullptr || buffers == nullptr || storage == nullptr ||
      workspace == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }

  FUNC(born_forward_with_storage)(
      TIDE_EM3D_CONST(TIDE_EM3D_CA), TIDE_EM3D_CONST(TIDE_EM3D_CB),
      TIDE_EM3D_CONST(TIDE_EM3D_CQ), TIDE_EM3D_CONST(TIDE_EM3D_DCA),
      TIDE_EM3D_CONST(TIDE_EM3D_DCB), TIDE_EM3D_CONST(TIDE_EM3D_SOURCE),
      TIDE_EM3D_CONST(TIDE_EM3D_D_SOURCE), TIDE_EM3D_MUT(TIDE_EM3D_EX),
      TIDE_EM3D_MUT(TIDE_EM3D_EY), TIDE_EM3D_MUT(TIDE_EM3D_EZ),
      TIDE_EM3D_MUT(TIDE_EM3D_HX), TIDE_EM3D_MUT(TIDE_EM3D_HY),
      TIDE_EM3D_MUT(TIDE_EM3D_HZ),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_HZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_HY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_HX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_HZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_HY_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_HX_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_EY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_EZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_EZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_EX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_EX_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_EY_X),
      TIDE_EM3D_MUT(TIDE_EM3D_D_EX), TIDE_EM3D_MUT(TIDE_EM3D_D_EY),
      TIDE_EM3D_MUT(TIDE_EM3D_D_EZ), TIDE_EM3D_MUT(TIDE_EM3D_D_HX),
      TIDE_EM3D_MUT(TIDE_EM3D_D_HY), TIDE_EM3D_MUT(TIDE_EM3D_D_HZ),
      TIDE_EM3D_MUT(TIDE_EM3D_D_MEMORY_HZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_D_MEMORY_HY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_D_MEMORY_HX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_D_MEMORY_HZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_D_MEMORY_HY_X),
      TIDE_EM3D_MUT(TIDE_EM3D_D_MEMORY_HX_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_D_MEMORY_EY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_D_MEMORY_EZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_D_MEMORY_EZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_D_MEMORY_EX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_D_MEMORY_EX_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_D_MEMORY_EY_X),
      TIDE_EM3D_MUT(TIDE_EM3D_D_RECEIVER),
      TIDE_EM3D_MUT(TIDE_EM3D_BACKGROUND_RECEIVER),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_EX), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_EY), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_EZ), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_CURL_X), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_CURL_Y), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_CURL_Z), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_D_EX),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_D_EY),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_D_EZ),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_D_CURL_X),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_D_CURL_Y),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_D_CURL_Z),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AXH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BXH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KXH),
      TIDE_EM3D_INDEX(TIDE_EM3D_SOURCE_INDEX),
      TIDE_EM3D_INDEX(TIDE_EM3D_RECEIVER_INDEX),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[0]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[1]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[2]),
      static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots, plan->nz,
      plan->ny, plan->nx, plan->n_sources_per_shot,
      plan->n_receivers_per_shot, plan->step_ratio, STORAGE_DEVICE,
      storage->format, storage->shot_bytes,
      tide_em3d_plan_flag(plan, TIDE_PLAN_STORE_ELECTRIC),
      tide_em3d_plan_flag(plan, TIDE_PLAN_STORE_CURL),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CA_BATCHED),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CB_BATCHED),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CQ_BATCHED), plan->start_t,
      plan->pml[0], plan->pml[1], plan->pml[2], plan->pml[3], plan->pml[4],
      plan->pml[5], plan->source_component, plan->receiver_component,
      plan->n_threads, plan->device_index, workspace->stream, nullptr);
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
      TIDE_EM3D_CONST(TIDE_EM3D_CA), TIDE_EM3D_CONST(TIDE_EM3D_CB),
      TIDE_EM3D_CONST(TIDE_EM3D_CQ),
      TIDE_EM3D_CONST(TIDE_EM3D_GRAD_RECEIVER),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_EX),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_EY),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_EZ),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_HX),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_HY),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_HZ),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EX_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EY_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HY_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HX_Y),
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_ADJOINT_MEMORY),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_EX), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_EY), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_EZ), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_CURL_X), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_CURL_Y), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_CURL_Z), nullptr, nullptr,
      TIDE_EM3D_MUT(TIDE_EM3D_GRAD_D_SOURCE),
      TIDE_EM3D_MUT(TIDE_EM3D_GRAD_DCA),
      TIDE_EM3D_MUT(TIDE_EM3D_GRAD_DCB),
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_GRAD_DCA_PER_SHOT),
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_GRAD_DCB_PER_SHOT),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AXH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BXH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KXH),
      TIDE_EM3D_INDEX(TIDE_EM3D_SOURCE_INDEX),
      TIDE_EM3D_INDEX(TIDE_EM3D_RECEIVER_INDEX),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[0]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[1]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[2]),
      static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots, plan->nz,
      plan->ny, plan->nx, plan->n_sources_per_shot,
      plan->n_receivers_per_shot, plan->step_ratio, STORAGE_DEVICE,
      storage->format, storage->shot_bytes,
      tide_em3d_plan_flag(plan, TIDE_PLAN_DCA_REQUIRES_GRAD),
      tide_em3d_plan_flag(plan, TIDE_PLAN_DCB_REQUIRES_GRAD),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CA_BATCHED),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CB_BATCHED),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CQ_BATCHED), plan->start_t,
      plan->pml[0], plan->pml[1], plan->pml[2], plan->pml[3], plan->pml[4],
      plan->pml[5], plan->source_component, plan->receiver_component,
      plan->n_threads, plan->device_index, workspace->stream, nullptr);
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
      TIDE_EM3D_CONST(TIDE_EM3D_CA), TIDE_EM3D_CONST(TIDE_EM3D_CB),
      TIDE_EM3D_CONST(TIDE_EM3D_CQ), TIDE_EM3D_CONST(TIDE_EM3D_DCA),
      TIDE_EM3D_CONST(TIDE_EM3D_DCB), TIDE_EM3D_CONST(TIDE_EM3D_SOURCE),
      TIDE_EM3D_CONST(TIDE_EM3D_D_SOURCE),
      TIDE_EM3D_CONST(TIDE_EM3D_GRAD_RECEIVER),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_EX),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_EY),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_EZ),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_HX),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_HY),
      TIDE_EM3D_MUT(TIDE_EM3D_LAMBDA_HZ),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EX_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_EY_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HY_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_LAMBDA_HX_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_ETA_EX), TIDE_EM3D_MUT(TIDE_EM3D_ETA_EY),
      TIDE_EM3D_MUT(TIDE_EM3D_ETA_EZ), TIDE_EM3D_MUT(TIDE_EM3D_ETA_HX),
      TIDE_EM3D_MUT(TIDE_EM3D_ETA_HY), TIDE_EM3D_MUT(TIDE_EM3D_ETA_HZ),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_ETA_EY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_ETA_EZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_ETA_EZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_ETA_EX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_ETA_EX_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_ETA_EY_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_ETA_HZ_Y),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_ETA_HY_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_ETA_HX_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_ETA_HZ_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_ETA_HY_X),
      TIDE_EM3D_MUT(TIDE_EM3D_MEMORY_ETA_HX_Y),
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_ADJOINT_MEMORY),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_EX), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_EY), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_EZ), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_CURL_X), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_CURL_Y), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_CURL_Z), nullptr, nullptr,
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_D_EX),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_D_EY),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_D_EZ),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_D_CURL_X),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_D_CURL_Y),
      TIDE_EM3D_STORE(TIDE_EM3D_STORAGE_D_CURL_Z),
      TIDE_EM3D_MUT(TIDE_EM3D_GRAD_BACKGROUND_SOURCE),
      TIDE_EM3D_MUT(TIDE_EM3D_GRAD_D_SOURCE),
      TIDE_EM3D_MUT(TIDE_EM3D_GRAD_CA),
      TIDE_EM3D_MUT(TIDE_EM3D_GRAD_CB),
      TIDE_EM3D_MUT(TIDE_EM3D_GRAD_DCA),
      TIDE_EM3D_MUT(TIDE_EM3D_GRAD_DCB),
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_GRAD_CA_PER_SHOT),
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_GRAD_CB_PER_SHOT),
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_GRAD_DCA_PER_SHOT),
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_GRAD_DCB_PER_SHOT),
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_ETA_SOURCE_EX),
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_ETA_SOURCE_EY),
      TIDE_EM3D_WORK(TIDE_EM3D_WORKSPACE_ETA_SOURCE_EZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_AXH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_BXH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KZ),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KZH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KY),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KYH),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KX),
      TIDE_EM3D_CONST(TIDE_EM3D_CPML_KXH),
      TIDE_EM3D_INDEX(TIDE_EM3D_SOURCE_INDEX),
      TIDE_EM3D_INDEX(TIDE_EM3D_RECEIVER_INDEX),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[0]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[1]),
      static_cast<TIDE_DTYPE>(plan->reciprocal_spacing[2]),
      static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots, plan->nz,
      plan->ny, plan->nx, plan->n_sources_per_shot,
      plan->n_receivers_per_shot, plan->step_ratio, STORAGE_DEVICE,
      storage->format, storage->shot_bytes,
      tide_em3d_plan_flag(plan, TIDE_PLAN_CA_REQUIRES_GRAD),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CB_REQUIRES_GRAD),
      tide_em3d_plan_flag(plan, TIDE_PLAN_DCA_REQUIRES_GRAD),
      tide_em3d_plan_flag(plan, TIDE_PLAN_DCB_REQUIRES_GRAD),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CA_BATCHED),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CB_BATCHED),
      tide_em3d_plan_flag(plan, TIDE_PLAN_CQ_BATCHED), plan->start_t,
      plan->pml[0], plan->pml[1], plan->pml[2], plan->pml[3], plan->pml[4],
      plan->pml[5], plan->source_component, plan->receiver_component,
      plan->n_threads, plan->device_index, workspace->stream, nullptr);
  return TIDE_NATIVE_OK;
}

#include "native/native_preprocess_wrapper.inc"

#undef TIDE_EM3D_WORK
#undef TIDE_EM3D_STORE
#undef TIDE_EM3D_INDEX
#undef TIDE_EM3D_MUT
#undef TIDE_EM3D_CONST
