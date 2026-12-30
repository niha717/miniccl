#include "miniccl/plan.hpp"

#if defined(_WIN32)
#define MC_EXPORT __declspec(dllexport)
#else
#define MC_EXPORT __attribute__((visibility("default")))
#endif

// The caller provides a contiguous size_t[2*(ranks-1)][ranks][4] table.
// Only the Python adapter materializes this table. Native users call step().
extern "C" MC_EXPORT int mc_plan(std::size_t elements, int ranks, std::size_t* out) noexcept {
    try {
        const miniccl::Plan plan(elements, ranks);
        const int rounds = 2 * (ranks - 1);
        if (!rounds) return 0;

        constexpr auto max_rows = (std::numeric_limits<std::size_t>::max)()
                                  / sizeof(std::size_t) / 4;
        if (!out || static_cast<std::size_t>(rounds) > max_rows / static_cast<std::size_t>(ranks)) {
            return -1;
        }
        for (int round = 0; round < rounds; ++round) {
            for (int rank = 0; rank < ranks; ++rank) {
                const auto s = plan.step(rank, round);
                *out++ = s.send.offset;
                *out++ = s.send.count;
                *out++ = s.recv.offset;
                *out++ = s.recv.count;
            }
        }
        return 0;
    } catch (...) {
        // Never unwind C++ exceptions through ctypes.
        return -1;
    }
}
