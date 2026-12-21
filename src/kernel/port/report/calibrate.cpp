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

#include "port/report/calibration.hpp"
#include "port/p8/preparation.hpp"
#include "../core/io/lyrdb_format_probe.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <fcntl.h>
#include <limits>
#include <sys/statvfs.h>
#include <unistd.h>

namespace davinci::port::report {
namespace {
std::string hex(unsigned __int128 value) {
    char buffer[32];
    auto* end = buffer + sizeof(buffer);
    auto* p = end;
    do { *--p = "0123456789abcdef"[value & 15]; } while (value >>= 4);
    return std::string(p, end);
}

uint64_t from_hex(const std::string& text) {
    uint64_t value;
    auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
    if (ec != std::errc() || end != text.data() + text.size()) throw std::overflow_error("integer out of range");
    return value;
}

int native_probe(void*, int64_t width, int64_t items, int64_t* ns, uint64_t* bytes) {
    if (width < INT_MIN || width > INT_MAX) throw std::overflow_error("value too large to convert to int");
    if (items < 0) throw std::overflow_error("can't convert negative value to size_t");
    const auto [elapsed, count] = io::detail::measure_lyrdb_format(static_cast<int>(width), static_cast<size_t>(items));
    *ns = elapsed;
    *bytes = count;
    return 0;
}

// These dictionaries have fixed ASCII field names. Emit the ABI 1 sorted-key
// order, including numeric ordering of the formatter's integer width keys.
std::string storage_json(const StorageProbe& s) {
    const auto device = std::to_string(s.device);
    if (!s.reason.empty()) {
        return "{\"device\": " + device + ", \"ok\": false, \"reason\": \"" + s.reason + "\"}";
    }
    return "{\"bytes\": " + std::to_string(s.bytes) + ", \"device\": " + device +
        ", \"durable_bytes_s\": " + std::to_string(from_hex(s.rate)) + ", \"ok\": true, \"sync_ns\": " +
        std::to_string(s.sync_ns) + ", \"write_ns\": " + std::to_string(s.write_ns) + "}";
}

std::string formatter_json(const CalibrationRecord& r) {
    const auto& f = r.formatted;
    std::string medians, samples;
    for (size_t i = 0; i < f.widths.size(); ++i) {
        const auto field = (i ? ", \"" : "\"") + std::to_string(f.widths[i]) + "\": ";
        medians += field + std::to_string(f.medians[i]);
        samples += field + "[";
        for (const auto ns : f.samples[i]) {
            if (samples.back() != '[') samples += ", ";
            samples += std::to_string(ns);
        }
        samples += "]";
    }
    return "{\"bytes\": " + std::to_string(f.bytes) + ", \"items\": " + std::to_string(r.items) +
        ", \"median_ns\": {" + medians + "}, \"samples_ns\": {" + samples + "}}";
}

std::string encode(const CalibrationRequest& q, const CalibrationRecord& r) {
    return "{\"_key\": \"" + q.key.digest + "\", \"available\": " + std::to_string(r.available) +
        ", \"cache_hit\": false, \"cache_scope\": \"persistent\", \"cap\": " + std::to_string(r.cap) +
        ", \"formatter\": " + formatter_json(r) + ", \"runtime_cap\": " + q.runtime_decimal +
        ", \"storage\": " + storage_json(r.storage) + ", \"threads\": " + std::to_string(r.width) +
        ", \"tolerance_percent\": 5, \"user_cap\": " + q.user_json + "}";
}
}

int process_cpu_availability(int host, int process, int cpus) {
    return static_cast<int>(from_hex(p8::calibration_availability(
        {hex(std::max(1, host)), hex(std::max(1, process)), hex(std::max(1, cpus))})));
}

std::string free_bytes(const std::string& path, int fd, bool descriptor, int& error) {
    struct statvfs info{};
    if ((descriptor ? ::fstatvfs(fd, &info) : ::statvfs(path.c_str(), &info)) < 0) {
        error = errno;
        return {};
    }
    return hex(static_cast<unsigned __int128>(info.f_bavail) * info.f_frsize);
}

StorageProbe write_probe(int fd, int64_t bytes, int64_t block, SyncFile sync, void* context) {
    StorageProbe s;
    s.bytes = bytes;
    const auto w = p8::write_probe(fd, bytes, block);
    s.error = w.error;
    s.write_ns = w.nanoseconds;
    if (s.error) { s.reason = "io_error:" + std::to_string(s.error); return s; }
    const auto start = std::chrono::steady_clock::now();
    if (sync) {
        s.callback_failed = sync(context, fd, s.reason) != 0;
    } else {
        while (::fdatasync(fd) < 0) {
            if (errno != EINTR) { s.error = errno; break; }
        }
    }
    if (s.error) s.reason = "io_error:" + std::to_string(s.error);
    s.sync_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    return s;
}

StorageProbe measure_destination(const std::string& parent, uint64_t device, const std::string& bytes,
                                 const std::string& reserve, bool bytes_parent, SyncFile sync, void* context, int& parent_error) {
    StorageProbe s;
    s.device = device;
    const auto needed = p8::calibration_required(bytes, reserve);
    if (bytes == "0" || bytes.starts_with('-')) { s.reason = "low_space"; return s; }
    const auto free = free_bytes(parent, -1, false, parent_error);
    if (parent_error) return s;
    if (free.size() < needed.size() || (free.size() == needed.size() && free < needed)) {
        s.reason = "low_space";
        return s;
    }
    // A bytes directory cannot be joined with the text prefix in the public API.
    if (bytes_parent) { parent_error = -1; return s; }
    auto name = parent + (parent.ends_with('/') ? "" : "/") + ".davinci-lyrdb-probe-XXXXXX";
    const int fd = ::mkostemp(name.data(), O_CLOEXEC);
    if (fd < 0) { s.reason = "io_error:" + std::to_string(errno); return s; }
    struct Cleanup {
        int fd;
        const std::string& name;
        ~Cleanup() {
            if (fd >= 0) { ::close(fd); ::unlink(name.c_str()); }
        }
        void finish(StorageProbe& s) {
            if (::close(fd)) s.cleanup_error = errno;
            fd = -1;
            if (::unlink(name.c_str()) && errno != ENOENT && !s.cleanup_error) {
                s.cleanup_error = errno;
                s.cleanup_path = name;
            }
        }
    } cleanup{fd, name};
    s = write_probe(fd, from_hex(bytes), 1 << 20, sync, context);
    s.device = device;
    if (s.reason.empty() && !s.callback_failed)
        s.rate = p8::calibration_rate(bytes, hex(s.write_ns), hex(s.sync_ns));
    cleanup.finish(s);
    return s;
}

p8::FormatMeasurements measure_formatter(const std::vector<int64_t>& widths, int64_t items,
                                         p8::FormatProbe probe, void* context) {
    return p8::calibration_measure(widths, items, probe ? probe : native_probe, context);
}

Decision calibrate(CalibrationCache& cache, const CalibrationRequest& q, DecodeRecord decode, void* errors, AdmitItems admit,
                   void* items, p8::FormatProbe probe, void* context) {
    const auto cap = p8::calibration_cap(hex(q.available), q.user_hex, q.runtime_hex);
    Decision decision;
    bool refused = false;
    decision.record = cache.cached(q.key, false, decode, errors, refused);
    if (refused) return decision;
    if (decision.record) { decision.hit = true; return decision; }
    auto r = std::make_shared<CalibrationRecord>();
    r->available = q.available;
    r->cap = from_hex(cap);
    r->user_hex = q.user_hex;
    r->user_setting = q.user_setting;
    r->runtime_hex = q.runtime_hex;
    const auto encoded = p8::calibration_widths(cap);
    std::vector<int64_t> widths(encoded.size());
    std::transform(encoded.begin(), encoded.end(), widths.begin(), from_hex);
    const auto parent = file_identity(q.parent, -1, false);
    if (parent.error) { decision.parent_error = parent.error; return decision; }
    r->storage = measure_destination(q.parent, parent.device, "800000", "4000000", q.bytes_parent,
                                     q.sync, q.sync_context, decision.parent_error);
    if (r->storage.cleanup_error) { decision.record = std::move(r); return decision; }
    if (decision.parent_error || r->storage.callback_failed || admit(items, r->items)) return decision;
    r->formatted = measure_formatter(widths, r->items, probe, context);
    if (!r->formatted.ok) return decision;
    const bool durable = r->storage.reason.empty();
    r->width_hex = p8::select_measurements(r->formatted, durable, durable ? r->storage.rate : "1", "5");
    if (r->width_hex.empty()) throw std::invalid_argument("min() arg is an empty sequence");
    r->width = from_hex(r->width_hex);
    cache.publish(q.key, r);
    if (!q.user_json.empty()) cache.write_cache(q.key, encode(q, *r));
    decision.record = std::move(r);
    return decision;
}

hierarchy::TypedSpan width_span(const Record& record, int64_t width) {
    // An imported JSON decision can store its width as text. Admit the converted scalar once.
    if (record->disk_json.empty())
        return hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(
            record, std::span<const int64_t>(&record->width, 1));
    auto scalar = std::make_shared<const int64_t>(width);
    return hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(
        scalar, std::span<const int64_t>(scalar.get(), 1));
}
}
