// One GPU emulates a ring with disjoint row buffers. A kernel boundary
// separates rounds. Within a round, each participant reads the previous
// row's outgoing slice, which is disjoint from that row's incoming slice.
using index_t = unsigned long long;

extern "C" __global__ void ring_step(float* rows, const index_t* plan,
                                     index_t n, int p, int first, int round_id) {
    const int rank = first + blockIdx.y;
    const int prev = rank ? rank - 1 : p - 1;
    const index_t* entry = plan + (round_id * p + rank) * 4;
    const index_t start = entry[2], count = entry[3];
    float* dst = rows + rank * n + start;
    const float* src = rows + prev * n + start;
    for (index_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += index_t(gridDim.x) * blockDim.x) {
        dst[i] = round_id < p - 1 ? dst[i] + src[i] : src[i];
    }
}
