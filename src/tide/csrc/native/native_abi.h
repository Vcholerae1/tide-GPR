#ifndef TIDE_NATIVE_ABI_H
#define TIDE_NATIVE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TIDE_NATIVE_ABI_VERSION 5u
#define TIDE_NATIVE_BUFFER_SLOT_COUNT 128u
#define TIDE_NATIVE_STORAGE_ROLE_COUNT 16u
#define TIDE_NATIVE_WORKSPACE_SLOT_COUNT 32u

typedef enum TideNativeStatus {
  TIDE_NATIVE_OK = 0,
  TIDE_NATIVE_INVALID_ARGUMENT = 1,
  TIDE_NATIVE_ABI_MISMATCH = 2,
  TIDE_NATIVE_UNSUPPORTED = 3,
  TIDE_NATIVE_INSUFFICIENT_WORKSPACE = 4,
  TIDE_NATIVE_ALLOCATION_FAILED = 5
} TideNativeStatus;

typedef enum TideNativeDimension {
  TIDE_NATIVE_TM2D = 2,
  TIDE_NATIVE_EM3D = 3
} TideNativeDimension;

typedef enum TideNativeOperation {
  TIDE_NATIVE_FORWARD = 0,
  TIDE_NATIVE_VJP = 1,
  TIDE_NATIVE_JVP = 2,
  TIDE_NATIVE_SECOND_VJP = 3,
  TIDE_NATIVE_PREPARE_MATERIAL = 4,
  TIDE_NATIVE_PREPARE_BORN_MATERIAL = 5,
  TIDE_NATIVE_PREPARE_SOURCE = 6,
  TIDE_NATIVE_SOURCE_VJP = 7
} TideNativeOperation;

typedef enum TideNativeDevice {
  TIDE_NATIVE_CPU = 0,
  TIDE_NATIVE_CUDA = 1
} TideNativeDevice;

typedef enum TideNativeScalar {
  TIDE_NATIVE_FLOAT32 = 0,
  TIDE_NATIVE_FLOAT64 = 1
} TideNativeScalar;

typedef enum TideNativePlanFlag {
  TIDE_PLAN_CA_BATCHED = 1u << 0,
  TIDE_PLAN_CB_BATCHED = 1u << 1,
  TIDE_PLAN_CQ_BATCHED = 1u << 2,
  TIDE_PLAN_HAS_DISPERSION = 1u << 3,
  TIDE_PLAN_CA_REQUIRES_GRAD = 1u << 4,
  TIDE_PLAN_CB_REQUIRES_GRAD = 1u << 5,
  TIDE_PLAN_PHYSICAL_SNAPSHOTS = 1u << 6,
  TIDE_PLAN_ZERO_GRAD_ON_ENTRY = 1u << 7,
  TIDE_PLAN_DCA_REQUIRES_GRAD = 1u << 8,
  TIDE_PLAN_DCB_REQUIRES_GRAD = 1u << 9,
  TIDE_PLAN_STORE_EY = 1u << 10,
  TIDE_PLAN_STORE_CURL_H = 1u << 11,
  TIDE_PLAN_REUSE_BACKGROUND = 1u << 12,
  TIDE_PLAN_CAPTURE_BACKGROUND_ADJOINT = 1u << 13,
  TIDE_PLAN_REUSE_BACKGROUND_ADJOINT = 1u << 14,
  TIDE_PLAN_STORE_ELECTRIC = 1u << 15,
  TIDE_PLAN_STORE_CURL = 1u << 16
} TideNativePlanFlag;

typedef enum TideTM2DBufferRole {
  TIDE_TM2D_CA = 0,
  TIDE_TM2D_CB = 1,
  TIDE_TM2D_CQ = 2,
  TIDE_TM2D_SOURCE = 3,
  TIDE_TM2D_GRAD_RECEIVER = 4,
  TIDE_TM2D_EY = 5,
  TIDE_TM2D_HX = 6,
  TIDE_TM2D_HZ = 7,
  TIDE_TM2D_MEMORY_EY_X = 8,
  TIDE_TM2D_MEMORY_EY_Z = 9,
  TIDE_TM2D_MEMORY_HX_Z = 10,
  TIDE_TM2D_MEMORY_HZ_X = 11,
  TIDE_TM2D_DEBYE_A = 12,
  TIDE_TM2D_DEBYE_B = 13,
  TIDE_TM2D_DEBYE_CP = 14,
  TIDE_TM2D_POLARIZATION = 15,
  TIDE_TM2D_EY_PREVIOUS = 16,
  TIDE_TM2D_RECEIVER = 17,
  TIDE_TM2D_CPML_AY = 18,
  TIDE_TM2D_CPML_BY = 19,
  TIDE_TM2D_CPML_AYH = 20,
  TIDE_TM2D_CPML_BYH = 21,
  TIDE_TM2D_CPML_AX = 22,
  TIDE_TM2D_CPML_BX = 23,
  TIDE_TM2D_CPML_AXH = 24,
  TIDE_TM2D_CPML_BXH = 25,
  TIDE_TM2D_CPML_KY = 26,
  TIDE_TM2D_CPML_KYH = 27,
  TIDE_TM2D_CPML_KX = 28,
  TIDE_TM2D_CPML_KXH = 29,
  TIDE_TM2D_SOURCE_INDEX = 30,
  TIDE_TM2D_RECEIVER_INDEX = 31,
  TIDE_TM2D_LAMBDA_EY = 32,
  TIDE_TM2D_LAMBDA_HX = 33,
  TIDE_TM2D_LAMBDA_HZ = 34,
  TIDE_TM2D_MEMORY_LAMBDA_EY_X = 35,
  TIDE_TM2D_MEMORY_LAMBDA_EY_Z = 36,
  TIDE_TM2D_MEMORY_LAMBDA_HX_Z = 37,
  TIDE_TM2D_MEMORY_LAMBDA_HZ_X = 38,
  TIDE_TM2D_GRAD_SOURCE = 39,
  TIDE_TM2D_GRAD_CA = 40,
  TIDE_TM2D_GRAD_CB = 41,
  TIDE_TM2D_DCA = 42,
  TIDE_TM2D_DCB = 43,
  TIDE_TM2D_D_SOURCE = 44,
  TIDE_TM2D_D_EY = 45,
  TIDE_TM2D_D_HX = 46,
  TIDE_TM2D_D_HZ = 47,
  TIDE_TM2D_D_MEMORY_EY_X = 48,
  TIDE_TM2D_D_MEMORY_EY_Z = 49,
  TIDE_TM2D_D_MEMORY_HX_Z = 50,
  TIDE_TM2D_D_MEMORY_HZ_X = 51,
  TIDE_TM2D_D_RECEIVER = 52,
  TIDE_TM2D_BACKGROUND_RECEIVER = 53,
  TIDE_TM2D_GRAD_BACKGROUND_RECEIVER = 54,
  TIDE_TM2D_GRAD_BACKGROUND_SOURCE = 55,
  TIDE_TM2D_GRAD_DCA = 56,
  TIDE_TM2D_GRAD_DCB = 57,
  TIDE_TM2D_ETA_EY = 58,
  TIDE_TM2D_ETA_HX = 59,
  TIDE_TM2D_ETA_HZ = 60,
  TIDE_TM2D_MEMORY_ETA_EY_X = 61,
  TIDE_TM2D_MEMORY_ETA_EY_Z = 62,
  TIDE_TM2D_MEMORY_ETA_HX_Z = 63,
  TIDE_TM2D_MEMORY_ETA_HZ_X = 64
} TideTM2DBufferRole;

typedef enum TideTM2DStorageRole {
  TIDE_TM2D_STORAGE_EY = 0,
  TIDE_TM2D_STORAGE_CURL_H = 1,
  TIDE_TM2D_STORAGE_DIRECT_EY = 2,
  TIDE_TM2D_STORAGE_DIRECT_CURL_H = 3,
  TIDE_TM2D_STORAGE_LAMBDA_EY = 4
} TideTM2DStorageRole;

typedef enum TideTM2DWorkspaceRole {
  TIDE_TM2D_WORKSPACE_ADJOINT_MEMORY = 0,
  TIDE_TM2D_WORKSPACE_GRAD_CA_PER_SHOT = 1,
  TIDE_TM2D_WORKSPACE_GRAD_CB_PER_SHOT = 2,
  TIDE_TM2D_WORKSPACE_GRAD_DCA_PER_SHOT = 3,
  TIDE_TM2D_WORKSPACE_GRAD_DCB_PER_SHOT = 4,
  TIDE_TM2D_WORKSPACE_WORK_X = 5,
  TIDE_TM2D_WORKSPACE_WORK_Z = 6,
  TIDE_TM2D_WORKSPACE_ETA_SOURCE_OLD = 7,
  TIDE_TM2D_WORKSPACE_WORK_ETA_X = 8,
  TIDE_TM2D_WORKSPACE_WORK_ETA_Z = 9
} TideTM2DWorkspaceRole;

typedef enum TideEM3DBufferRole {
  TIDE_EM3D_CA = 0,
  TIDE_EM3D_CB = 1,
  TIDE_EM3D_CQ = 2,
  TIDE_EM3D_SOURCE = 3,
  TIDE_EM3D_GRAD_RECEIVER = 4,
  TIDE_EM3D_EX = 5,
  TIDE_EM3D_EY = 6,
  TIDE_EM3D_EZ = 7,
  TIDE_EM3D_HX = 8,
  TIDE_EM3D_HY = 9,
  TIDE_EM3D_HZ = 10,
  TIDE_EM3D_MEMORY_HZ_Y = 11,
  TIDE_EM3D_MEMORY_HY_Z = 12,
  TIDE_EM3D_MEMORY_HX_Z = 13,
  TIDE_EM3D_MEMORY_HZ_X = 14,
  TIDE_EM3D_MEMORY_HY_X = 15,
  TIDE_EM3D_MEMORY_HX_Y = 16,
  TIDE_EM3D_MEMORY_EY_Z = 17,
  TIDE_EM3D_MEMORY_EZ_Y = 18,
  TIDE_EM3D_MEMORY_EZ_X = 19,
  TIDE_EM3D_MEMORY_EX_Z = 20,
  TIDE_EM3D_MEMORY_EX_Y = 21,
  TIDE_EM3D_MEMORY_EY_X = 22,
  TIDE_EM3D_DEBYE_A = 23,
  TIDE_EM3D_DEBYE_B = 24,
  TIDE_EM3D_DEBYE_CP = 25,
  TIDE_EM3D_POLARIZATION_EX = 26,
  TIDE_EM3D_POLARIZATION_EY = 27,
  TIDE_EM3D_POLARIZATION_EZ = 28,
  TIDE_EM3D_EX_PREVIOUS = 29,
  TIDE_EM3D_EY_PREVIOUS = 30,
  TIDE_EM3D_EZ_PREVIOUS = 31,
  TIDE_EM3D_RECEIVER = 32,
  TIDE_EM3D_CPML_AZ = 33,
  TIDE_EM3D_CPML_BZ = 34,
  TIDE_EM3D_CPML_AZH = 35,
  TIDE_EM3D_CPML_BZH = 36,
  TIDE_EM3D_CPML_AY = 37,
  TIDE_EM3D_CPML_BY = 38,
  TIDE_EM3D_CPML_AYH = 39,
  TIDE_EM3D_CPML_BYH = 40,
  TIDE_EM3D_CPML_AX = 41,
  TIDE_EM3D_CPML_BX = 42,
  TIDE_EM3D_CPML_AXH = 43,
  TIDE_EM3D_CPML_BXH = 44,
  TIDE_EM3D_CPML_KZ = 45,
  TIDE_EM3D_CPML_KZH = 46,
  TIDE_EM3D_CPML_KY = 47,
  TIDE_EM3D_CPML_KYH = 48,
  TIDE_EM3D_CPML_KX = 49,
  TIDE_EM3D_CPML_KXH = 50,
  TIDE_EM3D_SOURCE_INDEX = 51,
  TIDE_EM3D_RECEIVER_INDEX = 52,
  TIDE_EM3D_LAMBDA_EX = 53,
  TIDE_EM3D_LAMBDA_EY = 54,
  TIDE_EM3D_LAMBDA_EZ = 55,
  TIDE_EM3D_LAMBDA_HX = 56,
  TIDE_EM3D_LAMBDA_HY = 57,
  TIDE_EM3D_LAMBDA_HZ = 58,
  TIDE_EM3D_MEMORY_LAMBDA_EY_Z = 59,
  TIDE_EM3D_MEMORY_LAMBDA_EZ_Y = 60,
  TIDE_EM3D_MEMORY_LAMBDA_EZ_X = 61,
  TIDE_EM3D_MEMORY_LAMBDA_EX_Z = 62,
  TIDE_EM3D_MEMORY_LAMBDA_EX_Y = 63,
  TIDE_EM3D_MEMORY_LAMBDA_EY_X = 64,
  TIDE_EM3D_MEMORY_LAMBDA_HZ_Y = 65,
  TIDE_EM3D_MEMORY_LAMBDA_HY_Z = 66,
  TIDE_EM3D_MEMORY_LAMBDA_HX_Z = 67,
  TIDE_EM3D_MEMORY_LAMBDA_HZ_X = 68,
  TIDE_EM3D_MEMORY_LAMBDA_HY_X = 69,
  TIDE_EM3D_MEMORY_LAMBDA_HX_Y = 70,
  TIDE_EM3D_GRAD_SOURCE = 71,
  TIDE_EM3D_GRAD_CA = 72,
  TIDE_EM3D_GRAD_CB = 73,
  TIDE_EM3D_DCA = 74,
  TIDE_EM3D_DCB = 75,
  TIDE_EM3D_D_SOURCE = 76,
  TIDE_EM3D_D_EX = 77,
  TIDE_EM3D_D_EY = 78,
  TIDE_EM3D_D_EZ = 79,
  TIDE_EM3D_D_HX = 80,
  TIDE_EM3D_D_HY = 81,
  TIDE_EM3D_D_HZ = 82,
  TIDE_EM3D_D_MEMORY_HZ_Y = 83,
  TIDE_EM3D_D_MEMORY_HY_Z = 84,
  TIDE_EM3D_D_MEMORY_HX_Z = 85,
  TIDE_EM3D_D_MEMORY_HZ_X = 86,
  TIDE_EM3D_D_MEMORY_HY_X = 87,
  TIDE_EM3D_D_MEMORY_HX_Y = 88,
  TIDE_EM3D_D_MEMORY_EY_Z = 89,
  TIDE_EM3D_D_MEMORY_EZ_Y = 90,
  TIDE_EM3D_D_MEMORY_EZ_X = 91,
  TIDE_EM3D_D_MEMORY_EX_Z = 92,
  TIDE_EM3D_D_MEMORY_EX_Y = 93,
  TIDE_EM3D_D_MEMORY_EY_X = 94,
  TIDE_EM3D_D_RECEIVER = 95,
  TIDE_EM3D_BACKGROUND_RECEIVER = 96,
  TIDE_EM3D_GRAD_BACKGROUND_SOURCE = 97,
  TIDE_EM3D_GRAD_D_SOURCE = 98,
  TIDE_EM3D_GRAD_DCA = 99,
  TIDE_EM3D_GRAD_DCB = 100,
  TIDE_EM3D_ETA_EX = 101,
  TIDE_EM3D_ETA_EY = 102,
  TIDE_EM3D_ETA_EZ = 103,
  TIDE_EM3D_ETA_HX = 104,
  TIDE_EM3D_ETA_HY = 105,
  TIDE_EM3D_ETA_HZ = 106,
  TIDE_EM3D_MEMORY_ETA_EY_Z = 107,
  TIDE_EM3D_MEMORY_ETA_EZ_Y = 108,
  TIDE_EM3D_MEMORY_ETA_EZ_X = 109,
  TIDE_EM3D_MEMORY_ETA_EX_Z = 110,
  TIDE_EM3D_MEMORY_ETA_EX_Y = 111,
  TIDE_EM3D_MEMORY_ETA_EY_X = 112,
  TIDE_EM3D_MEMORY_ETA_HZ_Y = 113,
  TIDE_EM3D_MEMORY_ETA_HY_Z = 114,
  TIDE_EM3D_MEMORY_ETA_HX_Z = 115,
  TIDE_EM3D_MEMORY_ETA_HZ_X = 116,
  TIDE_EM3D_MEMORY_ETA_HY_X = 117,
  TIDE_EM3D_MEMORY_ETA_HX_Y = 118
} TideEM3DBufferRole;

typedef enum TideEM3DStorageRole {
  TIDE_EM3D_STORAGE_EX = 0,
  TIDE_EM3D_STORAGE_EY = 1,
  TIDE_EM3D_STORAGE_EZ = 2,
  TIDE_EM3D_STORAGE_CURL_X = 3,
  TIDE_EM3D_STORAGE_CURL_Y = 4,
  TIDE_EM3D_STORAGE_CURL_Z = 5,
  TIDE_EM3D_STORAGE_D_EX = 6,
  TIDE_EM3D_STORAGE_D_EY = 7,
  TIDE_EM3D_STORAGE_D_EZ = 8,
  TIDE_EM3D_STORAGE_D_CURL_X = 9,
  TIDE_EM3D_STORAGE_D_CURL_Y = 10,
  TIDE_EM3D_STORAGE_D_CURL_Z = 11
} TideEM3DStorageRole;

typedef enum TideEM3DWorkspaceRole {
  TIDE_EM3D_WORKSPACE_ADJOINT_MEMORY = 0,
  TIDE_EM3D_WORKSPACE_GRAD_CA_PER_SHOT = 1,
  TIDE_EM3D_WORKSPACE_GRAD_CB_PER_SHOT = 2,
  TIDE_EM3D_WORKSPACE_GRAD_DCA_PER_SHOT = 3,
  TIDE_EM3D_WORKSPACE_GRAD_DCB_PER_SHOT = 4,
  TIDE_EM3D_WORKSPACE_ETA_SOURCE_EX = 5,
  TIDE_EM3D_WORKSPACE_ETA_SOURCE_EY = 6,
  TIDE_EM3D_WORKSPACE_ETA_SOURCE_EZ = 7
} TideEM3DWorkspaceRole;

typedef enum TideNativePreprocessBufferRole {
  TIDE_PREPROCESS_EPSILON = 0,
  TIDE_PREPROCESS_SIGMA = 1,
  TIDE_PREPROCESS_MU = 2,
  TIDE_PREPROCESS_CA = 3,
  TIDE_PREPROCESS_CB = 4,
  TIDE_PREPROCESS_CQ = 5,
  TIDE_PREPROCESS_D_EPSILON = 6,
  TIDE_PREPROCESS_D_SIGMA = 7,
  TIDE_PREPROCESS_DCA = 8,
  TIDE_PREPROCESS_DCB = 9,
  TIDE_PREPROCESS_SOURCE = 10,
  TIDE_PREPROCESS_SOURCE_INDEX = 11,
  TIDE_PREPROCESS_SOURCE_TERM = 12,
  TIDE_PREPROCESS_GRAD_SOURCE_TERM = 13,
  TIDE_PREPROCESS_GRAD_SOURCE = 14,
  TIDE_PREPROCESS_GRAD_EPSILON = 15,
  TIDE_PREPROCESS_GRAD_SIGMA = 16
} TideNativePreprocessBufferRole;

typedef struct TideNativePlanConfig {
  uint32_t abi_version;
  uint32_t struct_size;
  int32_t dimension;
  int32_t operation;
  int32_t device_type;
  int32_t scalar_type;
  int32_t stencil;
  uint32_t flags;
  int64_t nt;
  int64_t n_shots;
  int64_t nz;
  int64_t ny;
  int64_t nx;
  int64_t n_sources_per_shot;
  int64_t n_receivers_per_shot;
  int64_t step_ratio;
  int64_t start_t;
  int64_t n_poles;
  int64_t background_n_shots;
  int64_t n_threads;
  int64_t device_index;
  int64_t source_component;
  int64_t receiver_component;
  int64_t pml[6];
  double reciprocal_spacing[3];
  double dt;
  int64_t model_numel;
  double source_scale;
} TideNativePlanConfig;

typedef struct TideNativeBufferSet {
  uint32_t abi_version;
  uint32_t struct_size;
  void* slots[TIDE_NATIVE_BUFFER_SLOT_COUNT];
} TideNativeBufferSet;

typedef struct TideNativeStorage {
  uint32_t abi_version;
  uint32_t struct_size;
  int32_t format;
  uint32_t role_count;
  int64_t shot_bytes;
  void* roles[TIDE_NATIVE_STORAGE_ROLE_COUNT];
} TideNativeStorage;

typedef struct TideNativeWorkspace {
  uint32_t abi_version;
  uint32_t struct_size;
  uint32_t slot_count;
  uint32_t reserved;
  void* stream;
  void* slots[TIDE_NATIVE_WORKSPACE_SLOT_COUNT];
  uint64_t slot_bytes[TIDE_NATIVE_WORKSPACE_SLOT_COUNT];
} TideNativeWorkspace;

typedef struct TideNativeWorkspaceRequirements {
  uint32_t abi_version;
  uint32_t struct_size;
  uint32_t slot_count;
  uint32_t alignment;
  uint64_t slot_bytes[TIDE_NATIVE_WORKSPACE_SLOT_COUNT];
} TideNativeWorkspaceRequirements;

typedef struct TideNativePlan TideNativePlan;

uint32_t tide_native_abi_version(void);
size_t tide_native_plan_config_size(void);
size_t tide_native_buffer_set_size(void);
size_t tide_native_storage_size(void);
size_t tide_native_workspace_size(void);
size_t tide_native_workspace_requirements_size(void);

TideNativeStatus tide_native_plan_create(const TideNativePlanConfig* config,
                                         TideNativePlan** out_plan);
void tide_native_plan_destroy(TideNativePlan* plan);
TideNativeStatus tide_native_plan_get_config(const TideNativePlan* plan,
                                             TideNativePlanConfig* out_config);
TideNativeStatus tide_native_workspace_requirements(
    const TideNativePlan* plan, TideNativeWorkspaceRequirements* out_requirements);
TideNativeStatus tide_native_execute_forward(
    const TideNativePlan* plan, TideNativeBufferSet* buffers,
    const TideNativeStorage* storage, TideNativeWorkspace* workspace);
TideNativeStatus tide_native_execute_vjp(
    const TideNativePlan* plan, TideNativeBufferSet* buffers,
    const TideNativeStorage* storage, TideNativeWorkspace* workspace);
const char* tide_native_status_string(TideNativeStatus status);

#ifdef __cplusplus
}
#endif

#endif
