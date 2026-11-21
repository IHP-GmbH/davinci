/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#pragma once

#include <atomic>
#include <exception>
#include <utility>

namespace davinci::common {

// THE ONE WAY OUT OF AN OPENMP REGION FOR AN EXCEPTION.
//
// An exception that unwinds past the end of a parallel loop body is caught
// by nothing: the runtime calls std::terminate, the process dies with
// SIGABRT, and the caller -- a Python caller included -- gets no message at
// all. That is how `label_layers` on an OASIS file killed the interpreter:
// a garbage record length, one runtime_error, one parallel for.
//
// So every loop body inside a region runs under `guard`, which catches
// whatever the body throws and keeps the FIRST one; once the region has
// joined, `rethrow` raises it on the calling thread, where it is an
// ordinary exception again and reaches the binding's `except +`.
//
// After one body has failed the rest are skipped: their results go with
// the rethrow, and forty more threads decoding a broken file have nothing
// to add to the first message.
class RegionFailure {
public:
    template <class Body>
    void guard(Body&& body) noexcept {
        if (failed()) return;
        try {
            body();
        } catch (...) {
            record(std::current_exception());
        }
    }

    [[nodiscard]] bool failed() const noexcept {
        return m_failed.load(std::memory_order_acquire);
    }

    // Called after the join, on the calling thread. The acquire load pairs
    // with the release store in `record`, so the exception the first
    // failing thread stored is visible here on the language's own terms,
    // not only on the region's barrier.
    void rethrow() const {
        if (failed()) std::rethrow_exception(m_first);
    }

private:
    void record(std::exception_ptr error) noexcept {
        // The first thread to take the flag owns the slot; the others drop
        // theirs. No critical section, and no OpenMP in a header.
        if (!m_claimed.test_and_set(std::memory_order_acq_rel)) {
            m_first = std::move(error);
            m_failed.store(true, std::memory_order_release);
        }
    }

    std::atomic_flag m_claimed {};
    std::atomic<bool> m_failed {false};
    std::exception_ptr m_first;
};

} // namespace davinci::common
