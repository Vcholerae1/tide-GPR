#include "native_abi.h"

#include <cstring>


#define DECLARE_TM_PASS(stencil, scalar, device, pass)                         \
  extern "C" TideNativeStatus                                                 \
      maxwell_tm_##stencil##_##scalar##_execute_##pass##_grouped_##device(     \
          const TideNativePlanConfig*, TideNativeBufferSet*,                   \
          const TideNativeStorage*, TideNativeWorkspace*)

#define DECLARE_TM_VARIANT(stencil, scalar, device)                            \
  DECLARE_TM_PASS(stencil, scalar, device, forward);                           \
  DECLARE_TM_PASS(stencil, scalar, device, vjp);                               \
  DECLARE_TM_PASS(stencil, scalar, device, jvp);                               \
  DECLARE_TM_PASS(stencil, scalar, device, jvp_vjp);                           \
  DECLARE_TM_PASS(stencil, scalar, device, second_vjp);                        \
  DECLARE_TM_PASS(stencil, scalar, device, background_vjp);                    \
  DECLARE_TM_PASS(stencil, scalar, device, prepare_material);                  \
  DECLARE_TM_PASS(stencil, scalar, device, prepare_born_material);             \
  DECLARE_TM_PASS(stencil, scalar, device, prepare_source);                    \
  DECLARE_TM_PASS(stencil, scalar, device, source_vjp)

#define DECLARE_TM_SCALAR(scalar, device)                                      \
  DECLARE_TM_VARIANT(2, scalar, device);                                       \
  DECLARE_TM_VARIANT(4, scalar, device);                                       \
  DECLARE_TM_VARIANT(6, scalar, device);                                       \
  DECLARE_TM_VARIANT(8, scalar, device)

DECLARE_TM_SCALAR(float, cpu);
DECLARE_TM_SCALAR(double, cpu);
#ifdef TIDE_WITH_CUDA
DECLARE_TM_SCALAR(float, cuda);
DECLARE_TM_SCALAR(double, cuda);
#endif

#undef DECLARE_TM_SCALAR
#undef DECLARE_TM_VARIANT
#undef DECLARE_TM_PASS

#define DECLARE_EM3D_PASS(stencil, scalar, device, pass)                       \
  extern "C" TideNativeStatus                                                 \
      maxwell_3d_##stencil##_##scalar##_execute_##pass##_grouped_##device(     \
          const TideNativePlanConfig*, TideNativeBufferSet*,                   \
          const TideNativeStorage*, TideNativeWorkspace*)

#define DECLARE_EM3D_VARIANT(stencil, scalar, device)                          \
  DECLARE_EM3D_PASS(stencil, scalar, device, forward);                         \
  DECLARE_EM3D_PASS(stencil, scalar, device, vjp);                             \
  DECLARE_EM3D_PASS(stencil, scalar, device, jvp);                             \
  DECLARE_EM3D_PASS(stencil, scalar, device, jvp_vjp);                         \
  DECLARE_EM3D_PASS(stencil, scalar, device, second_vjp);                      \
  DECLARE_EM3D_PASS(stencil, scalar, device, prepare_material);                \
  DECLARE_EM3D_PASS(stencil, scalar, device, prepare_born_material);           \
  DECLARE_EM3D_PASS(stencil, scalar, device, prepare_source);                  \
  DECLARE_EM3D_PASS(stencil, scalar, device, source_vjp)

#define DECLARE_EM3D_SCALAR(scalar, device)                                    \
  DECLARE_EM3D_VARIANT(2, scalar, device);                                     \
  DECLARE_EM3D_VARIANT(4, scalar, device);                                     \
  DECLARE_EM3D_VARIANT(6, scalar, device);                                     \
  DECLARE_EM3D_VARIANT(8, scalar, device)

DECLARE_EM3D_SCALAR(float, cpu);
DECLARE_EM3D_SCALAR(double, cpu);
#ifdef TIDE_WITH_CUDA
DECLARE_EM3D_SCALAR(float, cuda);
DECLARE_EM3D_SCALAR(double, cuda);
#endif

#undef DECLARE_EM3D_SCALAR
#undef DECLARE_EM3D_VARIANT
#undef DECLARE_EM3D_PASS

static TideNativeStatus load_config(const TideNativePlan* plan,
                                    TideNativePlanConfig* config) {
  if (plan == nullptr || config == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  std::memset(config, 0, sizeof(*config));
  config->abi_version = TIDE_NATIVE_ABI_VERSION;
  config->struct_size = sizeof(*config);
  return tide_native_plan_get_config(plan, config);
}

static TideNativeStatus validate_descriptors(
    const TideNativePlan* plan, const TideNativeBufferSet* buffers,
    const TideNativeStorage* storage, const TideNativeWorkspace* workspace,
    bool require_storage, bool require_workspace) {
  if (buffers == nullptr || buffers->abi_version != TIDE_NATIVE_ABI_VERSION ||
      buffers->struct_size != sizeof(TideNativeBufferSet)) {
    return TIDE_NATIVE_ABI_MISMATCH;
  }
  if (require_storage && storage == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  if (storage != nullptr &&
      (storage->abi_version != TIDE_NATIVE_ABI_VERSION ||
       storage->struct_size != sizeof(TideNativeStorage) ||
       storage->role_count > TIDE_NATIVE_STORAGE_ROLE_COUNT)) {
    return TIDE_NATIVE_ABI_MISMATCH;
  }
  if (require_workspace && workspace == nullptr) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  if (workspace != nullptr &&
      (workspace->abi_version != TIDE_NATIVE_ABI_VERSION ||
       workspace->struct_size != sizeof(TideNativeWorkspace) ||
       workspace->slot_count > TIDE_NATIVE_WORKSPACE_SLOT_COUNT)) {
    return TIDE_NATIVE_ABI_MISMATCH;
  }
  if (require_workspace) {
    TideNativeWorkspaceRequirements requirements{};
    requirements.abi_version = TIDE_NATIVE_ABI_VERSION;
    requirements.struct_size = sizeof(requirements);
    TideNativeStatus const status =
        tide_native_workspace_requirements(plan, &requirements);
    if (status != TIDE_NATIVE_OK) {
      return status;
    }
    if (workspace->slot_count < requirements.slot_count) {
      return TIDE_NATIVE_INSUFFICIENT_WORKSPACE;
    }
    for (uint32_t slot = 0; slot < requirements.slot_count; ++slot) {
      uint64_t const required = requirements.slot_bytes[slot];
      if (required != 0 &&
          (workspace->slots[slot] == nullptr ||
           workspace->slot_bytes[slot] < required)) {
        return TIDE_NATIVE_INSUFFICIENT_WORKSPACE;
      }
    }
  }
  return TIDE_NATIVE_OK;
}

#define SELECT_TM(stencil, scalar, device, pass)                               \
  maxwell_tm_##stencil##_##scalar##_execute_##pass##_grouped_##device

#define DISPATCH_STENCIL(config, scalar, device, pass, buffers, storage,       \
                         workspace)                                             \
  do {                                                                          \
    switch ((config).stencil) {                                                  \
      case 2:                                                                    \
        return SELECT_TM(2, scalar, device, pass)(                               \
            &(config), (buffers), (storage), (workspace));                       \
      case 4:                                                                    \
        return SELECT_TM(4, scalar, device, pass)(                               \
            &(config), (buffers), (storage), (workspace));                       \
      case 6:                                                                    \
        return SELECT_TM(6, scalar, device, pass)(                               \
            &(config), (buffers), (storage), (workspace));                       \
      case 8:                                                                    \
        return SELECT_TM(8, scalar, device, pass)(                               \
            &(config), (buffers), (storage), (workspace));                       \
      default:                                                                   \
        return TIDE_NATIVE_UNSUPPORTED;                                          \
    }                                                                            \
  } while (false)

#define DISPATCH_DEVICE(config, pass, buffers, storage, workspace)              \
  do {                                                                          \
    if ((config).device_type == TIDE_NATIVE_CPU) {                               \
      if ((config).scalar_type == TIDE_NATIVE_FLOAT32) {                         \
        DISPATCH_STENCIL(config, float, cpu, pass, buffers, storage, workspace); \
      }                                                                          \
      if ((config).scalar_type == TIDE_NATIVE_FLOAT64) {                         \
        DISPATCH_STENCIL(config, double, cpu, pass, buffers, storage,            \
                         workspace);                                              \
      }                                                                          \
      return TIDE_NATIVE_UNSUPPORTED;                                            \
    }                                                                            \
    if ((config).device_type == TIDE_NATIVE_CUDA) {                              \
      if ((config).scalar_type == TIDE_NATIVE_FLOAT32) {                         \
        DISPATCH_STENCIL(config, float, cuda, pass, buffers, storage,            \
                         workspace);                                              \
      }                                                                          \
      if ((config).scalar_type == TIDE_NATIVE_FLOAT64) {                         \
        DISPATCH_STENCIL(config, double, cuda, pass, buffers, storage,           \
                         workspace);                                              \
      }                                                                          \
      return TIDE_NATIVE_UNSUPPORTED;                                            \
    }                                                                            \
    return TIDE_NATIVE_UNSUPPORTED;                                              \
  } while (false)

#define DISPATCH_CPU(config, pass, buffers, storage, workspace)                 \
  do {                                                                          \
    if ((config).device_type == TIDE_NATIVE_CUDA) {                              \
      return TIDE_NATIVE_UNSUPPORTED;                                            \
    }                                                                            \
    if ((config).scalar_type == TIDE_NATIVE_FLOAT32) {                           \
      DISPATCH_STENCIL(config, float, cpu, pass, buffers, storage, workspace);   \
    }                                                                            \
    if ((config).scalar_type == TIDE_NATIVE_FLOAT64) {                           \
      DISPATCH_STENCIL(config, double, cpu, pass, buffers, storage, workspace);  \
    }                                                                            \
    return TIDE_NATIVE_UNSUPPORTED;                                              \
  } while (false)

#define SELECT_EM3D(stencil, scalar, device, pass)                             \
  maxwell_3d_##stencil##_##scalar##_execute_##pass##_grouped_##device

#define DISPATCH_EM3D_STENCIL(config, scalar, device, pass, buffers, storage,  \
                              workspace)                                       \
  do {                                                                         \
    switch ((config).stencil) {                                                 \
      case 2:                                                                   \
        return SELECT_EM3D(2, scalar, device, pass)(                            \
            &(config), (buffers), (storage), (workspace));                      \
      case 4:                                                                   \
        return SELECT_EM3D(4, scalar, device, pass)(                            \
            &(config), (buffers), (storage), (workspace));                      \
      case 6:                                                                   \
        return SELECT_EM3D(6, scalar, device, pass)(                            \
            &(config), (buffers), (storage), (workspace));                      \
      case 8:                                                                   \
        return SELECT_EM3D(8, scalar, device, pass)(                            \
            &(config), (buffers), (storage), (workspace));                      \
      default:                                                                  \
        return TIDE_NATIVE_UNSUPPORTED;                                         \
    }                                                                           \
  } while (false)

#define DISPATCH_EM3D_DEVICE(config, pass, buffers, storage, workspace)         \
  do {                                                                         \
    if ((config).device_type == TIDE_NATIVE_CPU) {                              \
      if ((config).scalar_type == TIDE_NATIVE_FLOAT32) {                        \
        DISPATCH_EM3D_STENCIL(config, float, cpu, pass, buffers, storage,       \
                              workspace);                                       \
      }                                                                         \
      if ((config).scalar_type == TIDE_NATIVE_FLOAT64) {                        \
        DISPATCH_EM3D_STENCIL(config, double, cpu, pass, buffers, storage,      \
                              workspace);                                       \
      }                                                                         \
      return TIDE_NATIVE_UNSUPPORTED;                                           \
    }                                                                           \
    if ((config).device_type == TIDE_NATIVE_CUDA) {                             \
      if ((config).scalar_type == TIDE_NATIVE_FLOAT32) {                        \
        DISPATCH_EM3D_STENCIL(config, float, cuda, pass, buffers, storage,      \
                              workspace);                                       \
      }                                                                         \
      if ((config).scalar_type == TIDE_NATIVE_FLOAT64) {                        \
        DISPATCH_EM3D_STENCIL(config, double, cuda, pass, buffers, storage,     \
                              workspace);                                       \
      }                                                                         \
      return TIDE_NATIVE_UNSUPPORTED;                                           \
    }                                                                           \
    return TIDE_NATIVE_UNSUPPORTED;                                             \
  } while (false)

#define DISPATCH_EM3D_CPU(config, pass, buffers, storage, workspace)            \
  do {                                                                         \
    if ((config).device_type == TIDE_NATIVE_CUDA) {                             \
      return TIDE_NATIVE_UNSUPPORTED;                                           \
    }                                                                           \
    if ((config).scalar_type == TIDE_NATIVE_FLOAT32) {                          \
      DISPATCH_EM3D_STENCIL(config, float, cpu, pass, buffers, storage,         \
                            workspace);                                         \
    }                                                                           \
    if ((config).scalar_type == TIDE_NATIVE_FLOAT64) {                          \
      DISPATCH_EM3D_STENCIL(config, double, cpu, pass, buffers, storage,        \
                            workspace);                                         \
    }                                                                           \
    return TIDE_NATIVE_UNSUPPORTED;                                             \
  } while (false)

#ifdef TIDE_WITH_CUDA
#define DISPATCH_PREPROCESS(config, pass, buffers, workspace)                  \
  do {                                                                         \
    if ((config).dimension == TIDE_NATIVE_TM2D) {                              \
      DISPATCH_DEVICE(config, pass, buffers, nullptr, workspace);              \
    }                                                                          \
    if ((config).dimension == TIDE_NATIVE_EM3D) {                              \
      DISPATCH_EM3D_DEVICE(config, pass, buffers, nullptr, workspace);         \
    }                                                                          \
    return TIDE_NATIVE_UNSUPPORTED;                                            \
  } while (false)
#else
#define DISPATCH_PREPROCESS(config, pass, buffers, workspace)                  \
  do {                                                                         \
    if ((config).dimension == TIDE_NATIVE_TM2D) {                              \
      DISPATCH_CPU(config, pass, buffers, nullptr, workspace);                 \
    }                                                                          \
    if ((config).dimension == TIDE_NATIVE_EM3D) {                              \
      DISPATCH_EM3D_CPU(config, pass, buffers, nullptr, workspace);            \
    }                                                                          \
    return TIDE_NATIVE_UNSUPPORTED;                                            \
  } while (false)
#endif

extern "C" TideNativeStatus tide_native_execute_forward(
    const TideNativePlan* plan, TideNativeBufferSet* buffers,
    const TideNativeStorage* storage, TideNativeWorkspace* workspace) {
  TideNativePlanConfig config{};
  TideNativeStatus status = load_config(plan, &config);
  if (status != TIDE_NATIVE_OK) {
    return status;
  }
  if (config.operation >= TIDE_NATIVE_PREPARE_MATERIAL) {
    status =
        validate_descriptors(plan, buffers, nullptr, workspace, false, false);
    if (status != TIDE_NATIVE_OK) {
      return status;
    }
    if (config.operation == TIDE_NATIVE_PREPARE_MATERIAL) {
      DISPATCH_PREPROCESS(config, prepare_material, buffers, workspace);
    }
    if (config.operation == TIDE_NATIVE_PREPARE_BORN_MATERIAL) {
      DISPATCH_PREPROCESS(config, prepare_born_material, buffers, workspace);
    }
    if (config.operation == TIDE_NATIVE_PREPARE_SOURCE) {
      DISPATCH_PREPROCESS(config, prepare_source, buffers, workspace);
    }
    if (config.operation == TIDE_NATIVE_SOURCE_VJP) {
      DISPATCH_PREPROCESS(config, source_vjp, buffers, workspace);
    }
    return TIDE_NATIVE_UNSUPPORTED;
  }
  if (config.dimension == TIDE_NATIVE_TM2D) {
    bool const require_storage =
        config.operation == TIDE_NATIVE_SECOND_VJP ||
        (config.flags & TIDE_PLAN_REUSE_BACKGROUND) != 0;
    status = validate_descriptors(plan, buffers, storage, workspace,
                                  require_storage, false);
    if (status != TIDE_NATIVE_OK) {
      return status;
    }
    if (config.operation == TIDE_NATIVE_FORWARD ||
        config.operation == TIDE_NATIVE_VJP) {
#ifdef TIDE_WITH_CUDA
      DISPATCH_DEVICE(config, forward, buffers, storage, workspace);
#else
      DISPATCH_CPU(config, forward, buffers, storage, workspace);
#endif
    }
    if (config.operation == TIDE_NATIVE_JVP ||
        config.operation == TIDE_NATIVE_SECOND_VJP) {
#ifdef TIDE_WITH_CUDA
      DISPATCH_DEVICE(config, jvp, buffers, storage, workspace);
#else
      DISPATCH_CPU(config, jvp, buffers, storage, workspace);
#endif
    }
    return TIDE_NATIVE_UNSUPPORTED;
  }
  if (config.dimension == TIDE_NATIVE_EM3D) {
    bool const require_storage =
        config.operation == TIDE_NATIVE_VJP ||
        config.operation == TIDE_NATIVE_JVP ||
        config.operation == TIDE_NATIVE_SECOND_VJP;
    status = validate_descriptors(plan, buffers, storage, workspace,
                                  require_storage, false);
    if (status != TIDE_NATIVE_OK) {
      return status;
    }
    if (config.operation == TIDE_NATIVE_FORWARD ||
        config.operation == TIDE_NATIVE_VJP) {
#ifdef TIDE_WITH_CUDA
      DISPATCH_EM3D_DEVICE(config, forward, buffers, storage, workspace);
#else
      DISPATCH_EM3D_CPU(config, forward, buffers, storage, workspace);
#endif
    }
    if (config.operation == TIDE_NATIVE_JVP ||
        config.operation == TIDE_NATIVE_SECOND_VJP) {
#ifdef TIDE_WITH_CUDA
      DISPATCH_EM3D_DEVICE(config, jvp, buffers, storage, workspace);
#else
      DISPATCH_EM3D_CPU(config, jvp, buffers, storage, workspace);
#endif
    }
    return TIDE_NATIVE_UNSUPPORTED;
  }
  return TIDE_NATIVE_UNSUPPORTED;
}

extern "C" TideNativeStatus tide_native_execute_vjp(
    const TideNativePlan* plan, TideNativeBufferSet* buffers,
    const TideNativeStorage* storage, TideNativeWorkspace* workspace) {
  TideNativePlanConfig config{};
  TideNativeStatus status = load_config(plan, &config);
  if (status != TIDE_NATIVE_OK) {
    return status;
  }
  status = validate_descriptors(plan, buffers, storage, workspace, true, true);
  if (status != TIDE_NATIVE_OK) {
    return status;
  }
  if (config.dimension == TIDE_NATIVE_TM2D) {
    if (config.operation == TIDE_NATIVE_VJP) {
      if ((config.flags & TIDE_PLAN_REUSE_BACKGROUND) != 0) {
#ifdef TIDE_WITH_CUDA
        DISPATCH_DEVICE(config, background_vjp, buffers, storage, workspace);
#else
        DISPATCH_CPU(config, background_vjp, buffers, storage, workspace);
#endif
      }
#ifdef TIDE_WITH_CUDA
      DISPATCH_DEVICE(config, vjp, buffers, storage, workspace);
#else
      DISPATCH_CPU(config, vjp, buffers, storage, workspace);
#endif
    }
    if (config.operation == TIDE_NATIVE_JVP) {
#ifdef TIDE_WITH_CUDA
      DISPATCH_DEVICE(config, jvp_vjp, buffers, storage, workspace);
#else
      DISPATCH_CPU(config, jvp_vjp, buffers, storage, workspace);
#endif
    }
    if (config.operation == TIDE_NATIVE_SECOND_VJP) {
#ifdef TIDE_WITH_CUDA
      DISPATCH_DEVICE(config, second_vjp, buffers, storage, workspace);
#else
      DISPATCH_CPU(config, second_vjp, buffers, storage, workspace);
#endif
    }
    return TIDE_NATIVE_UNSUPPORTED;
  }
  if (config.dimension == TIDE_NATIVE_EM3D) {
    if (config.operation == TIDE_NATIVE_VJP) {
#ifdef TIDE_WITH_CUDA
      DISPATCH_EM3D_DEVICE(config, vjp, buffers, storage, workspace);
#else
      DISPATCH_EM3D_CPU(config, vjp, buffers, storage, workspace);
#endif
    }
    if (config.operation == TIDE_NATIVE_JVP) {
#ifdef TIDE_WITH_CUDA
      DISPATCH_EM3D_DEVICE(config, jvp_vjp, buffers, storage, workspace);
#else
      DISPATCH_EM3D_CPU(config, jvp_vjp, buffers, storage, workspace);
#endif
    }
    if (config.operation == TIDE_NATIVE_SECOND_VJP) {
#ifdef TIDE_WITH_CUDA
      DISPATCH_EM3D_DEVICE(config, second_vjp, buffers, storage, workspace);
#else
      DISPATCH_EM3D_CPU(config, second_vjp, buffers, storage, workspace);
#endif
    }
    return TIDE_NATIVE_UNSUPPORTED;
  }
  return TIDE_NATIVE_UNSUPPORTED;
}

#undef DISPATCH_EM3D_CPU
#undef DISPATCH_EM3D_DEVICE
#undef DISPATCH_EM3D_STENCIL
#undef DISPATCH_PREPROCESS
#undef SELECT_EM3D
#undef DISPATCH_CPU
#undef DISPATCH_DEVICE
#undef DISPATCH_STENCIL
#undef SELECT_TM
