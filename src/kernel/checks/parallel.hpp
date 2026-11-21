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

// OpenMP helpers of the distance checks: thread count resolution and the
// capture of exceptions raised inside a parallel region (an exception that
// leaves an OpenMP region terminates the process; here it is stored and
// rethrown by the thread that opened the region).

#pragma once

#include <omp.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <new>
#include <vector>

namespace davinci::checks::detail {

// A vector whose elements are left uninitialised by resize(): the big buffers of the checks
// (grouped edges, the merged result) are written in full right after, so zero-filling them
// first would be a serial pass over tens of megabytes.
template <class T>
struct NoInitAllocator {
    using value_type = T;
    NoInitAllocator() = default;
    template <class U>
    NoInitAllocator(const NoInitAllocator<U>&) {}
    T* allocate(std::size_t n) { return static_cast<T*>(::operator new(n * sizeof(T))); }
    void deallocate(T* p, std::size_t) { ::operator delete(p); }
    template <class U>
    void construct(U* p) {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... Args>
    void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(static_cast<Args&&>(args)...);
    }
    bool operator==(const NoInitAllocator&) const { return true; }
    bool operator!=(const NoInitAllocator&) const { return false; }
};

template <class T>
using RawVector = std::vector<T, NoInitAllocator<T>>;

inline int resolve_threads(int requested) {
    int t = requested > 0 ? requested : omp_get_max_threads();
    return t < 1 ? 1 : t;
}

// Threads worth using for `n` items of a pass that costs about `grain` items per thread to
// start: waking a team costs more than a small pass is worth (measured: a 196,000-row
// de-duplication took 3 ms on 4 threads and 10 ms on 12).
//
// kTeamGrain is the grain of a light per-item pass (a copy, a box, a key): one
// thread per 65,536 items, so no team below 131,072. Measured on the column
// copy (p8 convert, 12 threads, the compute server loaded): below 65,536
// items the calling thread won every repeat, a full team won reliably only
// near 1e6 (see that commit's table). Passes with heavier items pass their own.
constexpr std::int64_t kTeamGrain = std::int64_t{1} << 16;
inline int threads_for(std::int64_t n, std::int64_t grain, int threads) {
    std::int64_t t = n / grain;
    if (t > threads) t = threads;
    return t < 1 ? 1 : static_cast<int>(t);
}

class ErrorSink {
public:
    bool failed() const { return failed_.load(std::memory_order_relaxed); }

    // Runs `fn`; an exception is kept (the first one wins) and later work is skipped.
    template <class Fn>
    void run(Fn&& fn) {
        if (failed()) {
            return;
        }
        try {
            fn();
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error_) {
                error_ = std::current_exception();
            }
            failed_.store(true, std::memory_order_relaxed);
        }
    }

    void rethrow() {
        if (error_) {
            std::rethrow_exception(error_);
        }
    }

private:
    std::atomic<bool> failed_{false};
    std::mutex mutex_;
    std::exception_ptr error_;
};

}  // namespace davinci::checks::detail
