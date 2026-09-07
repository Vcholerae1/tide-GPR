#include "native_abi.h"

#include <stdlib.h>
#include <string.h>

struct TideNativePlan {
  TideNativePlanConfig config;
};

static int valid_config(const TideNativePlanConfig* config) {
  if (config == NULL || config->abi_version != TIDE_NATIVE_ABI_VERSION ||
      config->struct_size != sizeof(TideNativePlanConfig)) {
    return 0;
  }
  if (config->dimension != TIDE_NATIVE_TM2D &&
      config->dimension != TIDE_NATIVE_EM3D) {
    return 0;
  }
  if (config->operation < TIDE_NATIVE_FORWARD ||
      config->operation > TIDE_NATIVE_SOURCE_VJP) {
    return 0;
  }
  if (config->device_type != TIDE_NATIVE_CPU &&
      config->device_type != TIDE_NATIVE_CUDA) {
    return 0;
  }
  if (config->scalar_type != TIDE_NATIVE_FLOAT32 &&
      config->scalar_type != TIDE_NATIVE_FLOAT64) {
    return 0;
  }
  if (config->stencil != 2 && config->stencil != 4 && config->stencil != 6 &&
      config->stencil != 8) {
    return 0;
  }
  if (config->nt < 0 || config->n_shots < 0 || config->ny <= 0 ||
      config->nx <= 0 || config->step_ratio <= 0) {
    return 0;
  }
  if (config->dimension == TIDE_NATIVE_EM3D && config->nz <= 0) {
    return 0;
  }
  if (config->operation >= TIDE_NATIVE_PREPARE_MATERIAL &&
      config->model_numel <= 0) {
    return 0;
  }
  return 1;
}

uint32_t tide_native_abi_version(void) { return TIDE_NATIVE_ABI_VERSION; }

size_t tide_native_plan_config_size(void) {
  return sizeof(TideNativePlanConfig);
}

size_t tide_native_buffer_set_size(void) {
  return sizeof(TideNativeBufferSet);
}

size_t tide_native_storage_size(void) { return sizeof(TideNativeStorage); }

size_t tide_native_workspace_size(void) { return sizeof(TideNativeWorkspace); }

size_t tide_native_workspace_requirements_size(void) {
  return sizeof(TideNativeWorkspaceRequirements);
}

TideNativeStatus tide_native_plan_create(const TideNativePlanConfig* config,
                                         TideNativePlan** out_plan) {
  if (out_plan == NULL) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  *out_plan = NULL;
  if (config == NULL || config->abi_version != TIDE_NATIVE_ABI_VERSION ||
      config->struct_size != sizeof(TideNativePlanConfig)) {
    return TIDE_NATIVE_ABI_MISMATCH;
  }
  if (!valid_config(config)) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  TideNativePlan* plan = (TideNativePlan*)malloc(sizeof(TideNativePlan));
  if (plan == NULL) {
    return TIDE_NATIVE_ALLOCATION_FAILED;
  }
  memcpy(&plan->config, config, sizeof(*config));
  *out_plan = plan;
  return TIDE_NATIVE_OK;
}

void tide_native_plan_destroy(TideNativePlan* plan) { free(plan); }

TideNativeStatus tide_native_plan_get_config(const TideNativePlan* plan,
                                             TideNativePlanConfig* out_config) {
  if (plan == NULL || out_config == NULL) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  if (out_config->abi_version != TIDE_NATIVE_ABI_VERSION ||
      out_config->struct_size != sizeof(TideNativePlanConfig)) {
    return TIDE_NATIVE_ABI_MISMATCH;
  }
  memcpy(out_config, &plan->config, sizeof(*out_config));
  return TIDE_NATIVE_OK;
}

TideNativeStatus tide_native_workspace_requirements(
    const TideNativePlan* plan, TideNativeWorkspaceRequirements* out) {
  if (plan == NULL || out == NULL) {
    return TIDE_NATIVE_INVALID_ARGUMENT;
  }
  if (out->abi_version != TIDE_NATIVE_ABI_VERSION ||
      out->struct_size != sizeof(TideNativeWorkspaceRequirements)) {
    return TIDE_NATIVE_ABI_MISMATCH;
  }
  memset(out->slot_bytes, 0, sizeof(out->slot_bytes));
  out->alignment = 64;
  out->slot_count = 0;

  if (plan->config.dimension == TIDE_NATIVE_TM2D) {
    uint64_t const scalar_bytes =
        plan->config.scalar_type == TIDE_NATIVE_FLOAT64 ? 8u : 4u;
    uint64_t const field_bytes = (uint64_t)plan->config.n_shots *
                                 (uint64_t)plan->config.ny *
                                 (uint64_t)plan->config.nx * scalar_bytes;
    if (plan->config.operation == TIDE_NATIVE_VJP) {
      out->slot_count = 1;
      out->slot_bytes[TIDE_TM2D_WORKSPACE_ADJOINT_MEMORY] = 4u * field_bytes;
      if ((plan->config.flags & TIDE_PLAN_CA_REQUIRES_GRAD) != 0) {
        out->slot_count = TIDE_TM2D_WORKSPACE_GRAD_CA_PER_SHOT + 1;
        out->slot_bytes[TIDE_TM2D_WORKSPACE_GRAD_CA_PER_SHOT] = field_bytes;
      }
      if ((plan->config.flags & TIDE_PLAN_CB_REQUIRES_GRAD) != 0) {
        out->slot_count = TIDE_TM2D_WORKSPACE_GRAD_CB_PER_SHOT + 1;
        out->slot_bytes[TIDE_TM2D_WORKSPACE_GRAD_CB_PER_SHOT] = field_bytes;
      }
    } else if (plan->config.operation == TIDE_NATIVE_JVP) {
      out->slot_count = TIDE_TM2D_WORKSPACE_WORK_Z + 1;
      out->slot_bytes[TIDE_TM2D_WORKSPACE_WORK_X] = field_bytes;
      out->slot_bytes[TIDE_TM2D_WORKSPACE_WORK_Z] = field_bytes;
      if ((plan->config.flags & TIDE_PLAN_DCA_REQUIRES_GRAD) != 0) {
        out->slot_bytes[TIDE_TM2D_WORKSPACE_GRAD_DCA_PER_SHOT] = field_bytes;
      }
      if ((plan->config.flags & TIDE_PLAN_DCB_REQUIRES_GRAD) != 0) {
        out->slot_bytes[TIDE_TM2D_WORKSPACE_GRAD_DCB_PER_SHOT] = field_bytes;
      }
    } else if (plan->config.operation == TIDE_NATIVE_SECOND_VJP) {
      out->slot_count = TIDE_TM2D_WORKSPACE_WORK_ETA_Z + 1;
      out->slot_bytes[TIDE_TM2D_WORKSPACE_ADJOINT_MEMORY] = 8u * field_bytes;
      if ((plan->config.flags & TIDE_PLAN_CA_REQUIRES_GRAD) != 0) {
        out->slot_bytes[TIDE_TM2D_WORKSPACE_GRAD_CA_PER_SHOT] = field_bytes;
      }
      if ((plan->config.flags & TIDE_PLAN_CB_REQUIRES_GRAD) != 0) {
        out->slot_bytes[TIDE_TM2D_WORKSPACE_GRAD_CB_PER_SHOT] = field_bytes;
      }
      out->slot_bytes[TIDE_TM2D_WORKSPACE_GRAD_DCA_PER_SHOT] = field_bytes;
      out->slot_bytes[TIDE_TM2D_WORKSPACE_GRAD_DCB_PER_SHOT] = field_bytes;
      out->slot_bytes[TIDE_TM2D_WORKSPACE_ETA_SOURCE_OLD] = field_bytes;
      out->slot_bytes[TIDE_TM2D_WORKSPACE_WORK_ETA_X] = field_bytes;
      out->slot_bytes[TIDE_TM2D_WORKSPACE_WORK_ETA_Z] = field_bytes;
    }
  }
  if (plan->config.dimension == TIDE_NATIVE_EM3D) {
    uint64_t const scalar_bytes =
        plan->config.scalar_type == TIDE_NATIVE_FLOAT64 ? 8u : 4u;
    uint64_t const field_bytes =
        (uint64_t)plan->config.n_shots * (uint64_t)plan->config.nz *
        (uint64_t)plan->config.ny * (uint64_t)plan->config.nx * scalar_bytes;
    if (plan->config.operation == TIDE_NATIVE_VJP) {
      out->slot_count = TIDE_EM3D_WORKSPACE_GRAD_CB_PER_SHOT + 1;
      if (plan->config.device_type == TIDE_NATIVE_CUDA) {
        int64_t const compact_z1 =
            plan->config.pml[3] > plan->config.pml[0]
                ? plan->config.pml[3] - 1
                : plan->config.pml[0];
        int64_t const compact_y1 =
            plan->config.pml[4] > plan->config.pml[1]
                ? plan->config.pml[4] - 1
                : plan->config.pml[1];
        int64_t const compact_x1 =
            plan->config.pml[5] > plan->config.pml[2]
                ? plan->config.pml[5] - 1
                : plan->config.pml[2];
        uint64_t const compact_z =
            (uint64_t)plan->config.n_shots *
            (uint64_t)(plan->config.pml[0] + plan->config.nz - compact_z1) *
            (uint64_t)plan->config.ny * (uint64_t)plan->config.nx;
        uint64_t const compact_y =
            (uint64_t)plan->config.n_shots * (uint64_t)plan->config.nz *
            (uint64_t)(plan->config.pml[1] + plan->config.ny - compact_y1) *
            (uint64_t)plan->config.nx;
        uint64_t const compact_x =
            (uint64_t)plan->config.n_shots * (uint64_t)plan->config.nz *
            (uint64_t)plan->config.ny *
            (uint64_t)(plan->config.pml[2] + plan->config.nx - compact_x1);
        out->slot_bytes[TIDE_EM3D_WORKSPACE_ADJOINT_MEMORY] =
            4u * (compact_z + compact_y + compact_x) * scalar_bytes;
      } else {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_ADJOINT_MEMORY] = 6u * field_bytes;
      }
      if (plan->config.device_type == TIDE_NATIVE_CPU &&
          plan->config.n_shots > 1 &&
          (plan->config.flags & TIDE_PLAN_CA_REQUIRES_GRAD) != 0 &&
          (plan->config.flags & TIDE_PLAN_CA_BATCHED) == 0) {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_GRAD_CA_PER_SHOT] = field_bytes;
      }
      if (plan->config.device_type == TIDE_NATIVE_CPU &&
          plan->config.n_shots > 1 &&
          (plan->config.flags & TIDE_PLAN_CB_REQUIRES_GRAD) != 0 &&
          (plan->config.flags & TIDE_PLAN_CB_BATCHED) == 0) {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_GRAD_CB_PER_SHOT] = field_bytes;
      }
    } else if (plan->config.operation == TIDE_NATIVE_JVP) {
      out->slot_count = TIDE_EM3D_WORKSPACE_GRAD_DCB_PER_SHOT + 1;
      if (plan->config.device_type == TIDE_NATIVE_CUDA) {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_ADJOINT_MEMORY] =
            12u * field_bytes;
      } else {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_ADJOINT_MEMORY] = 6u * field_bytes;
      }
      if (plan->config.device_type == TIDE_NATIVE_CPU &&
          plan->config.n_shots > 1 &&
          (plan->config.flags & TIDE_PLAN_DCA_REQUIRES_GRAD) != 0 &&
          (plan->config.flags & TIDE_PLAN_CA_BATCHED) == 0) {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_GRAD_DCA_PER_SHOT] = field_bytes;
      }
      if (plan->config.device_type == TIDE_NATIVE_CPU &&
          plan->config.n_shots > 1 &&
          (plan->config.flags & TIDE_PLAN_DCB_REQUIRES_GRAD) != 0 &&
          (plan->config.flags & TIDE_PLAN_CB_BATCHED) == 0) {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_GRAD_DCB_PER_SHOT] = field_bytes;
      }
    } else if (plan->config.operation == TIDE_NATIVE_SECOND_VJP) {
      out->slot_count = TIDE_EM3D_WORKSPACE_ETA_SOURCE_EZ + 1;
      if (plan->config.device_type == TIDE_NATIVE_CUDA) {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_ADJOINT_MEMORY] =
            24u * field_bytes;
      } else {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_ADJOINT_MEMORY] = 6u * field_bytes;
      }
      if (plan->config.n_shots > 1 &&
          (plan->config.flags & TIDE_PLAN_CA_REQUIRES_GRAD) != 0 &&
          (plan->config.flags & TIDE_PLAN_CA_BATCHED) == 0) {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_GRAD_CA_PER_SHOT] = field_bytes;
      }
      if (plan->config.n_shots > 1 &&
          (plan->config.flags & TIDE_PLAN_CB_REQUIRES_GRAD) != 0 &&
          (plan->config.flags & TIDE_PLAN_CB_BATCHED) == 0) {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_GRAD_CB_PER_SHOT] = field_bytes;
      }
      if (plan->config.n_shots > 1 &&
          (plan->config.flags & TIDE_PLAN_DCA_REQUIRES_GRAD) != 0 &&
          (plan->config.flags & TIDE_PLAN_CA_BATCHED) == 0) {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_GRAD_DCA_PER_SHOT] = field_bytes;
      }
      if (plan->config.n_shots > 1 &&
          (plan->config.flags & TIDE_PLAN_DCB_REQUIRES_GRAD) != 0 &&
          (plan->config.flags & TIDE_PLAN_CB_BATCHED) == 0) {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_GRAD_DCB_PER_SHOT] = field_bytes;
      }
      if (plan->config.device_type == TIDE_NATIVE_CUDA) {
        out->slot_bytes[TIDE_EM3D_WORKSPACE_ETA_SOURCE_EX] = field_bytes;
        out->slot_bytes[TIDE_EM3D_WORKSPACE_ETA_SOURCE_EY] = field_bytes;
        out->slot_bytes[TIDE_EM3D_WORKSPACE_ETA_SOURCE_EZ] = field_bytes;
      }
    }
  }
  return TIDE_NATIVE_OK;
}

const char* tide_native_status_string(TideNativeStatus status) {
  switch (status) {
    case TIDE_NATIVE_OK:
      return "ok";
    case TIDE_NATIVE_INVALID_ARGUMENT:
      return "invalid argument";
    case TIDE_NATIVE_ABI_MISMATCH:
      return "ABI mismatch";
    case TIDE_NATIVE_UNSUPPORTED:
      return "unsupported operation";
    case TIDE_NATIVE_INSUFFICIENT_WORKSPACE:
      return "insufficient workspace";
    case TIDE_NATIVE_ALLOCATION_FAILED:
      return "allocation failed";
    default:
      return "unknown native status";
  }
}
