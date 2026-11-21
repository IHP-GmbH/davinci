/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

// First-occurrence keep-mask over exact rows (open addressing, O(n) expected).
// The threaded form partitions the rows by hash and walks every partition in
// ascending row order, so the mask is the serial one for any thread count.

#pragma once

#include "checks/parallel.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace davinci::checks::detail {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

inline std::uint64_t mix64(std::uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

// rows per thread of the threaded de-duplication
constexpr std::int64_t kDedupGrain = static_cast<std::int64_t>(1) << 17;

// `hash(i)` -> uint64 of row i, `same(i, j)` -> rows equal. Returns the number of
// removed rows; keep[i] = 0 for every later copy of an earlier row.
template <class HashFn, class SameFn>
std::int64_t dedup_keep_mask(std::int64_t n, HashFn hash, SameFn same, int threads,
                             std::vector<std::uint8_t>& keep) {
    using u32 = std::uint32_t;
    keep.assign(static_cast<std::size_t>(n), 1);
    if (n < 2) {
        return 0;
    }
    if (n >= static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("distance checks: too many edges to de-duplicate");
    }

    threads = threads_for(n, kDedupGrain, threads);
    if (threads <= 1) {
        std::size_t cap = 1;
        while (cap < static_cast<std::size_t>(2 * n)) cap <<= 1;
        const std::size_t mask = cap - 1;
        std::vector<std::int32_t> table(cap, -1);
        std::int64_t n_dup = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            std::size_t slot = static_cast<std::size_t>(mix64(hash(i))) & mask;
            while (true) {
                std::int32_t j = table[slot];
                if (j < 0) {
                    table[slot] = static_cast<std::int32_t>(i);
                    break;
                }
                if (same(j, i)) {
                    keep[static_cast<std::size_t>(i)] = 0;
                    ++n_dup;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        return n_dup;
    }

    // Partition by the top bits of the mixed hash; rows of one partition are visited
    // in ascending index order, so the first occurrence wins exactly as serially.
    constexpr int kPartBits = 7;
    constexpr int kParts = 1 << kPartBits;
    const int T = threads;
    std::vector<std::int64_t> bounds(static_cast<std::size_t>(T) + 1);
    for (int t = 0; t <= T; ++t) bounds[t] = n * t / T;
    std::vector<std::int64_t> cnt(static_cast<std::size_t>(T) * kParts, 0);

    // One iteration per chunk, whatever number of threads the runtime grants.
    ErrorSink sink;
#pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int t = 0; t < T; ++t) {
        sink.run([&] {
            std::int64_t* c = &cnt[static_cast<std::size_t>(t) * kParts];
            for (std::int64_t i = bounds[t]; i < bounds[t + 1]; ++i) {
                ++c[mix64(hash(i)) >> (64 - kPartBits)];
            }
        });
    }
    sink.rethrow();

    std::vector<std::int64_t> pbegin(kParts + 1, 0);
    std::vector<std::int64_t> pos(static_cast<std::size_t>(T) * kParts);
    {
        std::int64_t run = 0;
        for (int p = 0; p < kParts; ++p) {
            pbegin[p] = run;
            for (int t = 0; t < T; ++t) {
                pos[static_cast<std::size_t>(t) * kParts + p] = run;
                run += cnt[static_cast<std::size_t>(t) * kParts + p];
            }
        }
        pbegin[kParts] = run;
    }
    std::vector<u32> order(static_cast<std::size_t>(n));
#pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int t = 0; t < T; ++t) {
        sink.run([&] {
            std::int64_t* ps = &pos[static_cast<std::size_t>(t) * kParts];
            for (std::int64_t i = bounds[t]; i < bounds[t + 1]; ++i) {
                order[static_cast<std::size_t>(ps[mix64(hash(i)) >> (64 - kPartBits)]++)] =
                    static_cast<u32>(i);
            }
        });
    }
    sink.rethrow();

    std::int64_t n_dup = 0;
    std::uint8_t* keep_p = keep.data();
#pragma omp parallel for num_threads(T) schedule(dynamic, 1) reduction(+ : n_dup)
    for (int p = 0; p < kParts; ++p) {
        sink.run([&] {
            const std::int64_t lo = pbegin[p], hi = pbegin[p + 1];
            const std::int64_t m = hi - lo;
            if (m < 2) {
                return;
            }
            std::size_t cap = 16;
            while (cap < static_cast<std::size_t>(2 * m)) cap <<= 1;
            const std::size_t mask = cap - 1;
            std::vector<u32> table(cap, std::numeric_limits<u32>::max());
            for (std::int64_t k = lo; k < hi; ++k) {
                const u32 i = order[static_cast<std::size_t>(k)];
                std::size_t slot = static_cast<std::size_t>(mix64(hash(i))) & mask;
                while (true) {
                    u32 j = table[slot];
                    if (j == std::numeric_limits<u32>::max()) {
                        table[slot] = i;
                        break;
                    }
                    if (same(j, i)) {
                        keep_p[i] = 0;
                        ++n_dup;
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        });
    }
    sink.rethrow();
    return n_dup;
}

}  // namespace davinci::checks::detail
