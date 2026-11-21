// Davinci
// Copyright (C) 2026  Davinci Authors
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.
//
// Runtime memory probe.
//
// Unlike common/debug.hpp (a *compile-time* switch), this is gated at runtime
// by the DAVINCI_MEM_PROBE environment variable, so a stock Release build can
// be asked for a memory trace without a rebuild. The probe reads
// /proc/self/status, which is cheap enough for stage boundaries but must not
// be called inside a hot loop.
//
// Output format, one line per probe, on stderr:
//   MEMPROBE|rss=1234.5|hwm=2345.6|<message>
// with both figures in MiB. Structure-size accounting is reported by the
// caller inside <message> so a stage's RSS growth can be attributed to the
// containers that actually hold it.
#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace davinci::common {

inline bool mem_probe_enabled() {
    static const bool enabled = [] {
        const char* raw = std::getenv("DAVINCI_MEM_PROBE");
        if (raw == nullptr) {
            return false;
        }
        return !(std::strcmp(raw, "") == 0 || std::strcmp(raw, "0") == 0 ||
                 std::strcmp(raw, "false") == 0 || std::strcmp(raw, "off") == 0 ||
                 std::strcmp(raw, "no") == 0);
    }();
    return enabled;
}

// Current RSS and peak RSS in MiB. Returns zeros where /proc is unavailable.
inline void mem_probe_read(double& rss_mib, double& hwm_mib) {
    rss_mib = 0.0;
    hwm_mib = 0.0;
    std::FILE* fh = std::fopen("/proc/self/status", "r");
    if (fh == nullptr) {
        return;
    }
    char line[256];
    while (std::fgets(line, sizeof(line), fh) != nullptr) {
        long value_kb = 0;
        if (std::sscanf(line, "VmRSS: %ld kB", &value_kb) == 1) {
            rss_mib = static_cast<double>(value_kb) / 1024.0;
        } else if (std::sscanf(line, "VmHWM: %ld kB", &value_kb) == 1) {
            hwm_mib = static_cast<double>(value_kb) / 1024.0;
        }
    }
    std::fclose(fh);
}

inline void mem_probe(const char* fmt, ...) {
    if (!mem_probe_enabled()) {
        return;
    }
    double rss = 0.0;
    double hwm = 0.0;
    mem_probe_read(rss, hwm);
    char message[1024];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(message, sizeof(message), fmt, args);
    va_end(args);
    std::fprintf(stderr, "MEMPROBE|rss=%.1f|hwm=%.1f|%s\n", rss, hwm, message);
    std::fflush(stderr);
}

// Heap bytes a vector-like container holds, counting only its element storage.
template <typename Vector>
inline size_t mem_probe_vector_bytes(const Vector& v) {
    return v.capacity() * sizeof(typename Vector::value_type);
}

} // namespace davinci::common
