#include "miniccl/plan.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using miniccl::Plan;
using Row = std::vector<std::int64_t>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <typename Exception, typename F>
void must_throw(F action) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected exception missing");
}

void check_partition(std::size_t n, int p) {
    const Plan plan(n, p);
    std::size_t cursor = 0;
    const auto ranks = static_cast<std::size_t>(p);
    for (int i = 0; i < p; ++i) {
        const auto c = plan.chunk(i);
        check(c.offset == cursor && c.count <= n - cursor, "gap, overlap or overflow");
        check(c.count == n / ranks + (static_cast<std::size_t>(i) < n % ranks),
              "unbalanced partition");
        cursor += c.count;
    }
    check(cursor == n, "missing tail");
}

// Simulate one synchronous round by reading immutable inputs and writing to
// a separate state. A sequential in-place simulation could hide ordering bugs.
void simulate(std::size_t n, int p) {
    check_partition(n, p);
    const Plan plan(n, p);
    std::vector<Row> state(p, Row(n));
    Row reference(n);
    for (int rank = 0; rank < p; ++rank) {
        for (std::size_t j = 0; j < n; ++j) {
            const auto value = static_cast<std::int64_t>(j % 97) - 48;
            state[rank][j] = value * (std::int64_t{1} << rank);
            reference[j] += state[rank][j];
        }
    }

    for (int round = 0; round < 2 * (p - 1); ++round) {
        const bool reduce = round < p - 1;
        auto next = state;
        std::size_t sent = 0;
        for (int rank = 0; rank < p; ++rank) {
            const int peer = (rank + 1) % p;
            const auto send = plan.step(rank, round).send;
            const auto recv = plan.step(peer, round).recv;
            check(send.offset == recv.offset && send.count == recv.count,
                  "sender and receiver disagree");
            check(send.offset <= n && send.count <= n - send.offset, "out-of-bounds send");
            sent += send.count;
            for (std::size_t j = send.offset; j < send.offset + send.count; ++j) {
                if (reduce) next[peer][j] += state[rank][j];
                else next[peer][j] = state[rank][j];
            }
        }
        check(sent == n, "unexpected aggregate volume in one round");
        state.swap(next);
        if (round == p - 2) {
            for (int rank = 0; rank < p; ++rank) {
                const auto c = plan.chunk((rank + 1) % p);
                for (std::size_t j = c.offset; j < c.offset + c.count; ++j) {
                    check(state[rank][j] == reference[j], "wrong reduce-scatter shard");
                }
            }
        }
    }
    for (const auto& row : state) check(row == reference, "all-reduce mismatch");
}

void check_limits() {
    constexpr int max_int = (std::numeric_limits<int>::max)();
    constexpr auto max_size = (std::numeric_limits<std::size_t>::max)();
    must_throw<std::invalid_argument>([] { Plan(1, 0); });
    must_throw<std::invalid_argument>([] { Plan(1, -1); });
    must_throw<std::invalid_argument>([] { Plan(1, max_int); });
    must_throw<std::out_of_range>([] { Plan(0, 1).step(0, 0); });
    const Plan plan(5, 3);
    must_throw<std::out_of_range>([&] { plan.chunk(-1); });
    must_throw<std::out_of_range>([&] { plan.chunk(3); });
    must_throw<std::out_of_range>([&] { plan.step(-1, 0); });
    must_throw<std::out_of_range>([&] { plan.step(3, 0); });
    must_throw<std::out_of_range>([&] { plan.step(0, -1); });
    must_throw<std::out_of_range>([&] { plan.step(0, 4); });
    for (int p : {1, 2, 3, 7, 16}) check_partition(max_size, p);

    // These sizes must remain testable with constant memory.
    constexpr int p = max_int / 2 + 1;
    const Plan large(max_size, p);
    check(large.step(p - 1, p - 1).send.offset == 0, "first gather wrap");
    check(large.step(0, 2 * (p - 1) - 1).recv.offset == large.chunk(2).offset,
          "last gather wrap");
}

}  // namespace

int main() {
    try {
        check_limits();
        int cases = 0;
        for (int p = 1; p <= 16; ++p) {
            for (std::size_t n = 0; n <= 64; ++n) {
                simulate(n, p);
                ++cases;
            }
            for (std::size_t n : {257, 1025, 4093}) {
                simulate(n, p);
                ++cases;
            }
        }
        std::cout << "PASS: " << cases << " ring simulations plus boundary checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
