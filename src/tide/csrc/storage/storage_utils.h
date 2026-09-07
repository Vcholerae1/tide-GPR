#ifndef STORAGE_UTILS_H
#define STORAGE_UTILS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define STORAGE_DEVICE 0
#define STORAGE_NONE 1

#define STORAGE_FORMAT_FULL 0
#define STORAGE_FORMAT_BF16 1

typedef struct TideForwardStorageSlot {
  void* store_1;
  void* store_3;
  const char* const* filenames;
} TideForwardStorageSlot;

typedef struct TideForwardStorage {
  TideForwardStorageSlot slots[6];
  void* stream;
  int64_t mode;
  int64_t format;
  int64_t shot_bytes_uncomp;
  bool ca_requires_grad;
  bool cb_requires_grad;
} TideForwardStorage;

enum TideForwardStorageField {
  TIDE_FORWARD_STORAGE_SLOTS = 0,
  TIDE_FORWARD_STORAGE_STREAM = 1,
  TIDE_FORWARD_STORAGE_MODE = 2,
  TIDE_FORWARD_STORAGE_FORMAT = 3,
  TIDE_FORWARD_STORAGE_SHOT_BYTES = 4,
  TIDE_FORWARD_STORAGE_CA_REQUIRES_GRAD = 5,
  TIDE_FORWARD_STORAGE_CB_REQUIRES_GRAD = 6
};

enum TideForwardStorageSlotField {
  TIDE_FORWARD_STORAGE_SLOT_STORE_1 = 0,
  TIDE_FORWARD_STORAGE_SLOT_STORE_3 = 1,
  TIDE_FORWARD_STORAGE_SLOT_FILENAMES = 2
};

#ifdef __cplusplus
extern "C" {
int64_t tide_forward_storage_abi_version(void);
size_t tide_forward_storage_size(void);
size_t tide_forward_storage_slot_size(void);
size_t tide_forward_storage_offset(int64_t field);
size_t tide_forward_storage_slot_offset(int64_t field);

#endif


const char* tide_cuda_arches(void);

#ifdef __cplusplus
}
#endif

#endif
