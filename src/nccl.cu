#include <miniccl/nccl.h>
#include <miniccl/plan.hpp>

#include <cuda_runtime.h>
#include <nccl.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

thread_local char last_error[1024]{};

template <class Fn>
int status(Fn fn) noexcept {
    last_error[0] = 0;
    try {
        fn();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(last_error, sizeof last_error, "%s", e.what());
    } catch (...) {
        std::snprintf(last_error, sizeof last_error, "unknown MiniCCL error");
    }
    return -1;
}

void check(cudaError_t rc, const char* what) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(rc));
}

void check(ncclResult_t rc, const char* what) {
    if (rc != ncclSuccess)
        throw std::runtime_error(std::string(what) + ": " + ncclGetErrorString(rc));
}

#define CHECK(expr) check((expr), #expr)

void require_device(int expected) {
    int current = -1;
    CHECK(cudaGetDevice(&current));
    if (expected != current) throw std::invalid_argument("incorrect current CUDA device");
}

__global__ void add_tile(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += size_t(gridDim.x) * blockDim.x)
        dst[i] += src[i];
}

struct Slot {
    cudaEvent_t received{}, consumed{};
};

struct Context {
    int rank, ranks, device;
    size_t tile;
    ncclComm_t comm{};
    cudaStream_t wire{}, compute{};
    cudaEvent_t input{}, output{}, round_done{};
    Slot slots[2]{};
    float* scratch{};
    bool failed = false;

    Context(int r, int p, int d, size_t t) : rank(r), ranks(p), device(d), tile(t) {}
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    void init(const void* bytes) {
        ncclUniqueId id{};
        std::memcpy(&id, bytes, sizeof id);
        CHECK(cudaMalloc(&scratch, 2 * tile * sizeof(float)));
        CHECK(cudaStreamCreateWithFlags(&wire, cudaStreamNonBlocking));
        CHECK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        for (auto ev : {&input, &output, &round_done, &slots[0].received,
                        &slots[0].consumed, &slots[1].received, &slots[1].consumed})
            CHECK(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));
        CHECK(ncclCommInitRank(&comm, ranks, id, rank));
    }

    void health() const {
        ncclResult_t async_error;
        CHECK(ncclCommGetAsyncError(comm, &async_error));
        check(async_error, "asynchronous NCCL error");
    }

    void finish() {
        if (failed) throw std::runtime_error("aborting failed MiniCCL context");
        // All work, including the last reduction, joins the wire stream.
        for (;;) {
            health();
            const auto rc = cudaStreamQuery(wire);
            if (rc != cudaErrorNotReady) {
                check(rc, "waiting for MiniCCL stream");
                break;
            }
            std::this_thread::yield();
        }
        const auto rc = ncclCommDestroy(comm);
        comm = nullptr;
        check(rc, "ncclCommDestroy");
    }

    ~Context() {
        // Also handles partial initialization or a failed finish().
        if (comm) ncclCommAbort(comm);
        for (auto ev : {input, output, round_done, slots[0].received,
                        slots[0].consumed, slots[1].received, slots[1].consumed})
            if (ev) cudaEventDestroy(ev);
        if (compute) cudaStreamDestroy(compute);
        if (wire) cudaStreamDestroy(wire);
        if (scratch) cudaFree(scratch);
    }

    void exchange(const float* src, size_t ns, float* dst, size_t nr) const {
        if (!ns && !nr) return;
        const int next = (rank + 1) % ranks;
        const int prev = (rank + ranks - 1) % ranks;
        // Both endpoints skip empty slices. No exception may escape the group
        // before GroupEnd, even when a peer call reports an immediate error.
        CHECK(ncclGroupStart());
        const auto tx = ns ? ncclSend(src, ns, ncclFloat, next, comm, wire) : ncclSuccess;
        const auto rx = nr ? ncclRecv(dst, nr, ncclFloat, prev, comm, wire) : ncclSuccess;
        const auto end = ncclGroupEnd();
        check(tx, "ncclSend");
        check(rx, "ncclRecv");
        check(end, "ncclGroupEnd");
    }

    void ring(float* data, size_t n, bool pipeline) {
        const miniccl::Plan plan(n, ranks);
        const size_t width = n / ranks + (n % ranks != 0);
        const cudaStream_t work = pipeline ? compute : wire;
        for (int round = 0; round < 2 * (ranks - 1); ++round) {
            const bool reduce = round < ranks - 1;
            const auto step = plan.step(rank, round);
            for (size_t off = 0, i = 0; off < width; off += tile, ++i) {
                const auto length = [&](size_t count) {
                    return off < count ? std::min(tile, count - off) : size_t{0};
                };
                const size_t ns = length(step.send.count);
                const size_t nr = length(step.recv.count);
                const float* src = ns ? data + step.send.offset + off : nullptr;
                float* dst = nr ? data + step.recv.offset + off : nullptr;
                if (!reduce) {
                    // AllGather receives directly into its final destination.
                    exchange(src, ns, dst, nr);
                    continue;
                }

                const int index = pipeline ? int(i % 2) : 0;
                const Slot& slot = slots[index];
                float* tmp = scratch + index * tile;
                // The previous round has joined already. Within this round,
                // wait only on the tile that last occupied this slot (i-2).
                if (pipeline && nr && i >= 2)
                    CHECK(cudaStreamWaitEvent(wire, slot.consumed, 0));
                exchange(src, ns, tmp, nr);
                if (!nr) continue;
                if (pipeline) {
                    CHECK(cudaEventRecord(slot.received, wire));
                    CHECK(cudaStreamWaitEvent(compute, slot.received, 0));
                }
                const unsigned blocks = static_cast<unsigned>(
                    std::min<size_t>((nr + 255) / 256, 65535));
                add_tile<<<blocks, 256, 0, work>>>(dst, tmp, nr);
                CHECK(cudaGetLastError());
                if (pipeline) CHECK(cudaEventRecord(slot.consumed, compute));
            }
            // The next round forwards the chunk just reduced. No rank-wide
            // barrier: this is a local dependency between two CUDA streams.
            if (reduce && pipeline && step.recv.count) {
                CHECK(cudaEventRecord(round_done, compute));
                CHECK(cudaStreamWaitEvent(wire, round_done, 0));
            }
        }
    }

    void submit(float* data, size_t n, cudaStream_t caller, int mode) {
        if (failed) throw std::runtime_error("cannot reuse failed MiniCCL context");
        health();
        if (!n || ranks == 1) return;
        CHECK(cudaEventRecord(input, caller));
        CHECK(cudaStreamWaitEvent(wire, input, 0));
        if (mode == MC_NATIVE)
            CHECK(ncclAllReduce(data, data, n, ncclFloat, ncclSum, comm, wire));
        else
            ring(data, n, mode == MC_PIPELINE);
        CHECK(cudaEventRecord(output, wire));
        CHECK(cudaStreamWaitEvent(caller, output, 0));
    }
};

}  // namespace

extern "C" const char* mc_error() { return last_error; }
extern "C" int mc_id_bytes() { return static_cast<int>(sizeof(ncclUniqueId)); }

extern "C" int mc_unique_id(void* bytes) {
    return status([&] {
        if (!bytes) throw std::invalid_argument("null id destination");
        ncclUniqueId id{};
        CHECK(ncclGetUniqueId(&id));
        std::memcpy(bytes, &id, sizeof id);
    });
}

extern "C" void* mc_create(int rank, int ranks, int device, const void* id, size_t tile) {
    std::unique_ptr<Context> ctx;
    const int rc = status([&] {
        if (!id || ranks < 1 || ranks > INT_MAX / 2 || rank < 0 || rank >= ranks ||
            !tile || tile > std::numeric_limits<size_t>::max() / (2 * sizeof(float)))
            throw std::invalid_argument("invalid rank, group size, id or tile size");
        require_device(device);
        ctx = std::make_unique<Context>(rank, ranks, device, tile);
        ctx->init(id);
    });
    return rc == 0 ? ctx.release() : nullptr;
}

extern "C" int mc_allreduce(void* ptr, float* data, size_t n, void* stream, int mode) {
    return status([&] {
        if (!ptr || (n && !data) || n > std::numeric_limits<size_t>::max() / sizeof(float) ||
            mode < MC_NATIVE || mode > MC_PIPELINE)
            throw std::invalid_argument("invalid context, data, length or mode");
        auto& ctx = *static_cast<Context*>(ptr);
        require_device(ctx.device);
        try {
            ctx.submit(data, n, static_cast<cudaStream_t>(stream), mode);
        } catch (...) {
            ctx.failed = true;
            throw;
        }
    });
}

extern "C" int mc_destroy(void* ptr) {
    return status([&] {
        if (!ptr) return;
        auto* ctx = static_cast<Context*>(ptr);
        require_device(ctx->device);
        std::unique_ptr<Context> owner(ctx);
        owner->finish();
    });
}
