#include "storage_utils.h"


int64_t tide_forward_storage_abi_version(void) { return 1; }

size_t tide_forward_storage_size(void) { return sizeof(TideForwardStorage); }

size_t tide_forward_storage_slot_size(void) {
  return sizeof(TideForwardStorageSlot);
}

size_t tide_forward_storage_offset(int64_t field) {
  switch (field) {
    case TIDE_FORWARD_STORAGE_SLOTS:
      return offsetof(TideForwardStorage, slots);
    case TIDE_FORWARD_STORAGE_STREAM:
      return offsetof(TideForwardStorage, stream);
    case TIDE_FORWARD_STORAGE_MODE:
      return offsetof(TideForwardStorage, mode);
    case TIDE_FORWARD_STORAGE_FORMAT:
      return offsetof(TideForwardStorage, format);
    case TIDE_FORWARD_STORAGE_SHOT_BYTES:
      return offsetof(TideForwardStorage, shot_bytes_uncomp);
    case TIDE_FORWARD_STORAGE_CA_REQUIRES_GRAD:
      return offsetof(TideForwardStorage, ca_requires_grad);
    case TIDE_FORWARD_STORAGE_CB_REQUIRES_GRAD:
      return offsetof(TideForwardStorage, cb_requires_grad);
    default:
      return SIZE_MAX;
  }
}

size_t tide_forward_storage_slot_offset(int64_t field) {
  switch (field) {
    case TIDE_FORWARD_STORAGE_SLOT_STORE_1:
      return offsetof(TideForwardStorageSlot, store_1);
    case TIDE_FORWARD_STORAGE_SLOT_STORE_3:
      return offsetof(TideForwardStorageSlot, store_3);
    case TIDE_FORWARD_STORAGE_SLOT_FILENAMES:
      return offsetof(TideForwardStorageSlot, filenames);
    default:
      return SIZE_MAX;
  }
}


