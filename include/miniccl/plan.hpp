#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace miniccl {

// All quantities are in elements, not bytes. Empty chunks may point one past
// the final element. Their count is zero, so they must never be dereferenced.
struct Chunk {
    std::size_t offset;
    std::size_t count;
};

struct Step {
    Chunk send;
    Chunk recv;
};

// One immutable O(1)-space schedule shared by all ranks. Round indices continue
// through the phase boundary. Send to (rank+1)%p, receive from (rank-1+p)%p.
class Plan {
public:
    Plan(std::size_t elements, int ranks) : ranks_(ranks) {
        // Require the *number* of rounds to fit in int, including for loops
        // whose final increment reaches 2*(ranks-1).
        if (ranks < 1 || ranks > (std::numeric_limits<int>::max)() / 2 + 1) {
            throw std::invalid_argument("invalid ring size");
        }
        const auto p = static_cast<std::size_t>(ranks);
        base_ = elements / p;
        extra_ = elements % p;
    }

    Chunk chunk(int i) const {
        if (i < 0 || i >= ranks_) {
            throw std::out_of_range("invalid chunk index");
        }
        // Give an extra element to each of the first 'extra_' chunks. Avoid
        // ceil division and padded offsets, both unsafe near SIZE_MAX.
        const auto k = static_cast<std::size_t>(i);
        return {k * base_ + (k < extra_ ? k : extra_), base_ + (k < extra_)};
    }

    Step step(int rank, int round) const {
        const int width = ranks_ - 1;
        if (rank < 0 || rank >= ranks_ || round < 0 || round >= 2 * width) {
            throw std::out_of_range("invalid rank or round");
        }
        // Reduce-scatter starts by sending chunk 'rank'. At the phase
        // boundary this rank owns the reduced chunk (rank+1)%p. Both phases
        // then forward the chunk just received in the previous round.
        int send = round < width ? rank - round : rank + 1 - (round - width);
        if (send < 0) send += ranks_;
        if (send == ranks_) send = 0;
        return {chunk(send), chunk(send == 0 ? ranks_ - 1 : send - 1)};
    }

private:
    int ranks_;
    std::size_t base_;
    std::size_t extra_;
};

}  // namespace miniccl
