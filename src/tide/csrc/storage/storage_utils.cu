#include "storage_utils.h"

#ifndef TIDE_CUDA_ARCHES_STR
#define TIDE_CUDA_ARCHES_STR "unknown"
#endif

extern "C" const char* tide_cuda_arches(void) {
  return TIDE_CUDA_ARCHES_STR;
}
