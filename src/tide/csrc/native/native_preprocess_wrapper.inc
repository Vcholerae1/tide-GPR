#define TIDE_PREPROCESS_CONST(role)                                             \
  reinterpret_cast<TIDE_DTYPE const *>(buffers->slots[(role)])
#define TIDE_PREPROCESS_MUT(role)                                               \
  reinterpret_cast<TIDE_DTYPE *>(buffers->slots[(role)])
#define TIDE_PREPROCESS_INDEX(role)                                             \
  reinterpret_cast<int64_t const *>(buffers->slots[(role)])

static inline void *tide_preprocess_stream(
    TideNativeWorkspace const *const workspace) {
  return workspace != nullptr ? workspace->stream : nullptr;
}

extern "C" TideNativeStatus FUNC(execute_prepare_material_grouped)(
    TideNativePlanConfig const *const plan,
    TideNativeBufferSet *const buffers,
    TideNativeStorage const *const storage,
    TideNativeWorkspace *const workspace) {
  (void)storage;
  if (plan == nullptr || buffers == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  FUNC(prepare_material)(
      TIDE_PREPROCESS_CONST(TIDE_PREPROCESS_EPSILON),
      TIDE_PREPROCESS_CONST(TIDE_PREPROCESS_SIGMA),
      TIDE_PREPROCESS_CONST(TIDE_PREPROCESS_MU),
      TIDE_PREPROCESS_MUT(TIDE_PREPROCESS_CA),
      TIDE_PREPROCESS_MUT(TIDE_PREPROCESS_CB),
      TIDE_PREPROCESS_MUT(TIDE_PREPROCESS_CQ),
      static_cast<TIDE_DTYPE>(plan->dt), plan->model_numel,
      plan->device_index, tide_preprocess_stream(workspace));
  return TIDE_NATIVE_OK;
}

extern "C" TideNativeStatus FUNC(execute_prepare_born_material_grouped)(
    TideNativePlanConfig const *const plan,
    TideNativeBufferSet *const buffers,
    TideNativeStorage const *const storage,
    TideNativeWorkspace *const workspace) {
  (void)storage;
  if (plan == nullptr || buffers == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  FUNC(prepare_born_material)(
      TIDE_PREPROCESS_CONST(TIDE_PREPROCESS_EPSILON),
      TIDE_PREPROCESS_CONST(TIDE_PREPROCESS_SIGMA),
      TIDE_PREPROCESS_CONST(TIDE_PREPROCESS_MU),
      TIDE_PREPROCESS_CONST(TIDE_PREPROCESS_D_EPSILON),
      TIDE_PREPROCESS_CONST(TIDE_PREPROCESS_D_SIGMA),
      TIDE_PREPROCESS_MUT(TIDE_PREPROCESS_CA),
      TIDE_PREPROCESS_MUT(TIDE_PREPROCESS_CB),
      TIDE_PREPROCESS_MUT(TIDE_PREPROCESS_CQ),
      TIDE_PREPROCESS_MUT(TIDE_PREPROCESS_DCA),
      TIDE_PREPROCESS_MUT(TIDE_PREPROCESS_DCB),
      static_cast<TIDE_DTYPE>(plan->dt), plan->model_numel,
      plan->device_index, tide_preprocess_stream(workspace));
  return TIDE_NATIVE_OK;
}

extern "C" TideNativeStatus FUNC(execute_prepare_source_grouped)(
    TideNativePlanConfig const *const plan,
    TideNativeBufferSet *const buffers,
    TideNativeStorage const *const storage,
    TideNativeWorkspace *const workspace) {
  (void)storage;
  if (plan == nullptr || buffers == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  FUNC(prepare_source)(
      TIDE_PREPROCESS_CONST(TIDE_PREPROCESS_SOURCE),
      TIDE_PREPROCESS_CONST(TIDE_PREPROCESS_CB),
      TIDE_PREPROCESS_INDEX(TIDE_PREPROCESS_SOURCE_INDEX),
      TIDE_PREPROCESS_MUT(TIDE_PREPROCESS_SOURCE_TERM),
      static_cast<TIDE_DTYPE>(plan->source_scale), plan->nt, plan->n_shots,
      plan->n_sources_per_shot, plan->model_numel,
      (plan->flags & TIDE_PLAN_CB_BATCHED) != 0, plan->device_index,
      tide_preprocess_stream(workspace));
  return TIDE_NATIVE_OK;
}

extern "C" TideNativeStatus FUNC(execute_source_vjp_grouped)(
    TideNativePlanConfig const *const plan,
    TideNativeBufferSet *const buffers,
    TideNativeStorage const *const storage,
    TideNativeWorkspace *const workspace) {
  (void)storage;
  if (plan == nullptr || buffers == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  FUNC(source_vjp)(
      TIDE_PREPROCESS_CONST(TIDE_PREPROCESS_SOURCE),
      TIDE_PREPROCESS_CONST(TIDE_PREPROCESS_CB),
      TIDE_PREPROCESS_INDEX(TIDE_PREPROCESS_SOURCE_INDEX),
      TIDE_PREPROCESS_CONST(TIDE_PREPROCESS_GRAD_SOURCE_TERM),
      TIDE_PREPROCESS_MUT(TIDE_PREPROCESS_GRAD_SOURCE),
      TIDE_PREPROCESS_MUT(TIDE_PREPROCESS_GRAD_EPSILON),
      TIDE_PREPROCESS_MUT(TIDE_PREPROCESS_GRAD_SIGMA),
      static_cast<TIDE_DTYPE>(plan->source_scale),
      static_cast<TIDE_DTYPE>(plan->dt), plan->nt, plan->n_shots,
      plan->n_sources_per_shot, plan->model_numel,
      (plan->flags & TIDE_PLAN_CB_BATCHED) != 0,
      (plan->flags & TIDE_PLAN_CA_REQUIRES_GRAD) != 0,
      (plan->flags & TIDE_PLAN_CB_REQUIRES_GRAD) != 0, plan->device_index,
      tide_preprocess_stream(workspace));
  return TIDE_NATIVE_OK;
}

#undef TIDE_PREPROCESS_INDEX
#undef TIDE_PREPROCESS_MUT
#undef TIDE_PREPROCESS_CONST
