// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <stdexcept>

namespace davinci::bridge {
// A borrowed token and exception factory; neither owns application state.
struct Cancellation {
    const std::atomic<bool>* flag = nullptr;
    void (*raise)() = nullptr;
    // Safe inside worker loops; never throws across a parallel boundary.
    bool stopped() const noexcept { return flag && flag->load(std::memory_order_relaxed); }
    // Call only on sequential paths or inside a worker's exception boundary.
    void checkpoint() const {
        if (!stopped()) return;
        if (raise) raise();
        throw std::runtime_error("geometry operation cancelled");
    }
};
} // namespace davinci::bridge
