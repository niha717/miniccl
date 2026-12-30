#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum mc_mode { MC_NATIVE = 0, MC_SERIAL = 1, MC_PIPELINE = 2 };

// Allocate mc_id_bytes() bytes on each host. Call mc_unique_id once on
// rank 0 and broadcast the opaque bytes before calling mc_create on all ranks.
int mc_id_bytes(void);
int mc_unique_id(void* bytes);

// One process per GPU. Set 'device' current before creating, submitting to
// or destroying the context. Collective setup, identical tile size on all ranks.
// tile_elems counts FP32 elements. The context owns two tiles of scratch.
void* mc_create(int rank, int ranks, int device, const void* id, size_t tile_elems);

// In-place FP32 SUM on n contiguous device elements. All ranks must submit
// matching n and mode in identical order. Serialize host calls per context.
// 'stream' is a cudaStream_t (NULL for default). The caller stream orders
// both the input and output; keep data alive until that stream completes.
// Success indicates submission, not completion or absence of async errors.
int mc_allreduce(void* ctx, float* data, size_t n, void* stream, int mode);

// Blocking teardown. On collective failure terminate the whole worker group;
// there is no rank failure recovery. Handle becomes invalid after destruction.
int mc_destroy(void* ctx);

// On error, creation returns NULL and status functions return -1. Read this
// thread-local message before the next status call on the same host thread.
const char* mc_error(void);

#ifdef __cplusplus
}
#endif
