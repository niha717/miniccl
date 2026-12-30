#include "miniccl/nccl.h"

#include <cuda_runtime.h>
#include <mpi.h>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

namespace {

int rank = -1;

[[noreturn]] void fail(const char* reason) {
    std::fprintf(stderr, "[rank %d] %s\n", rank, reason);
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

void gpu(cudaError_t rc) {
    if (rc != cudaSuccess) fail(cudaGetErrorString(rc));
}

void mc(int rc) {
    if (rc) fail(mc_error());
}

void run() {
    // Keep MPI's default fatal error handler. All processes must see the
    // same ordered list of GPUs on one host, with one rank per device.
    int ranks, local_size, device, visible;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &device);
    MPI_Comm_size(local, &local_size);
    MPI_Comm_free(&local);
    gpu(cudaGetDeviceCount(&visible));
    if (ranks < 2 || local_size != ranks || visible < ranks)
        fail("require 2 or more ranks on one node and one visible GPU per rank");
    gpu(cudaSetDevice(device));

    std::vector<unsigned char> id(mc_id_bytes());
    if (!rank) mc(mc_unique_id(id.data()));
    MPI_Bcast(id.data(), mc_id_bytes(), MPI_BYTE, 0, MPI_COMM_WORLD);

    constexpr int tile = 257;
    const int limit = 4 * tile * ranks + 1;
    void* ctx = mc_create(rank, ranks, device, id.data(), tile);
    if (!ctx) fail(mc_error());
    cudaStream_t stream;
    gpu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    float *input, *output, *buffer;
    const auto capacity = (limit + 2) * sizeof(float);
    gpu(cudaMallocHost(&input, capacity));
    gpu(cudaMallocHost(&output, capacity));
    gpu(cudaMalloc(&buffer, capacity));
    std::vector<float> reference(limit);

    for (int n : {0, ranks - 1, ranks, ranks + 1, tile * ranks, tile * ranks + 1, limit}) {
        // Small integer values make the FP32 sum exact in any reduction order.
        for (int i = 0; i < n; ++i) input[i + 1] = (i * 13 + rank * 7) % 31 - 15;
        input[0] = -777;
        input[n + 1] = 777;
        MPI_Allreduce(input + 1, reference.data(), n, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        for (int mode : {MC_NATIVE, MC_SERIAL, MC_PIPELINE}) {
            const auto bytes = (n + 2) * sizeof(float);
            // No fence between H2D, reduction and D2H. Only the caller's
            // nonblocking stream is synchronized, testing both dependencies.
            gpu(cudaMemcpyAsync(buffer, input, bytes, cudaMemcpyHostToDevice, stream));
            mc(mc_allreduce(ctx, buffer + 1, n, stream, mode));
            gpu(cudaMemcpyAsync(output, buffer, bytes, cudaMemcpyDeviceToHost, stream));
            gpu(cudaStreamSynchronize(stream));
            if (output[0] != input[0] || output[n + 1] != input[n + 1])
                fail("out-of-range write detected");
            for (int i = 0; i < n; ++i) {
                if (output[i + 1] != reference[i]) {
                    std::fprintf(stderr, "mode=%d n=%d i=%d got=%g expected=%g\n",
                                 mode, n, i, output[i + 1], reference[i]);
                    fail("MPI_Allreduce mismatch");
                }
            }
        }
    }
    mc(mc_destroy(ctx));
    gpu(cudaStreamDestroy(stream));
    gpu(cudaFree(buffer));
    gpu(cudaFreeHost(output));
    gpu(cudaFreeHost(input));
    MPI_Barrier(MPI_COMM_WORLD);
    if (!rank) std::printf("PASS: %d ranks, 7 lengths, native/serial/pipeline vs MPI\n", ranks);
}

}  // namespace

int main(int argc, char** argv) {
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    try {
        run();
    } catch (const std::exception& error) {
        fail(error.what());
    }
    return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
}
