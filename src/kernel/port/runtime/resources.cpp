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

#include "port/runtime/resources.hpp"

#include "machine/probe_detail.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <malloc.h>
#include <ranges>
#include <stdexcept>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace davinci::port::runtime {

namespace {

constexpr std::string_view whitespace = " \t\n\r\v\f";

std::string_view stripped(std::string_view value) {
    const auto first = value.find_first_not_of(whitespace);
    if (first == value.npos) return {};
    return value.substr(first, value.find_last_not_of(whitespace) - first + 1);
}

std::int64_t bounded_allowance(__int128 difference, std::int64_t available) {
    return static_cast<std::int64_t>(std::min<__int128>(available, std::max<__int128>(0, difference)));
}

}  // namespace

std::optional<std::string> resource_file(const std::string& path) {
    return machine::detail::read_file("", path, std::numeric_limits<std::size_t>::max());
}

std::optional<std::string> resource_cgroup_base(const std::string& root, CgroupDecoder decode, bool strict) {
    const auto membership = resource_file(root + "/proc/self/cgroup");
    if (!membership) return std::nullopt;
    const bool plain = std::all_of(membership->begin(), membership->end(), [](unsigned char ch) {
        return ch > 0 && ch < 128 && ch != '\r' && (ch < 0x1c || ch > 0x1f);
    });
    if (!plain) {
        std::string suffix;
        if (decode(*membership, suffix, strict) != 0) return std::nullopt;
        return root + "/sys/fs/cgroup" + suffix;
    }
    auto suffix = std::string_view(*membership);
    suffix.remove_prefix(suffix.rfind(':') + 1);
    return root + "/sys/fs/cgroup" + std::string(stripped(suffix));
}

std::optional<std::int64_t> resource_integer(std::string_view text) {
    text = stripped(text);
    // Longer fields need the interpreter's configurable decimal-digit limit.
    if (text.size() > 640) return std::nullopt;
    const bool negative = text.starts_with('-');
    if (negative || text.starts_with('+')) text.remove_prefix(1);
    const auto limit = std::uint64_t(std::numeric_limits<std::int64_t>::max()) + negative;
    std::uint64_t value = 0;
    bool digit = false;
    for (const char ch : text) {
        if (ch == '_' && digit) {
            digit = false;
            continue;
        }
        if (ch < '0' || ch > '9' || value > (limit - (ch - '0')) / 10) return std::nullopt;
        value = value * 10 + (ch - '0');
        digit = true;
    }
    if (!digit) return std::nullopt;
    if (negative && value == limit) return std::numeric_limits<std::int64_t>::min();
    const auto answer = static_cast<std::int64_t>(value);
    return negative ? -answer : answer;
}

std::optional<std::int64_t> resource_resident_field(std::string_view statm, std::int64_t page_size) {
    auto fields = stripped(statm);
    const auto second = fields.find_first_of(whitespace);
    if (second == fields.npos) return std::nullopt;
    fields = stripped(fields.substr(second));
    const auto pages = resource_integer(fields.substr(0, fields.find_first_of(whitespace)));
    if (!pages) return std::nullopt;
    const __int128 bytes = static_cast<__int128>(*pages) * page_size;
    if (bytes < INT64_MIN || bytes > INT64_MAX) return std::nullopt;
    return static_cast<std::int64_t>(bytes);
}

std::optional<std::int64_t> resource_resident_bytes(const std::string& root) {
    static const auto page = ::sysconf(_SC_PAGESIZE);
    const auto statm = resource_file(root + "/proc/self/statm");
    return statm ? resource_resident_field(*statm, page) : std::nullopt;
}

HostFreeReading resource_host_free(const std::string& root, CgroupDecoder decode) {
    HostFreeReading reading;
    reading.bytes = ::sysconf(_SC_AVPHYS_PAGES) * ::sysconf(_SC_PAGESIZE);
    const auto base = resource_cgroup_base(root, decode, true);
    if (!base) return reading;
    auto ceiling = resource_file(*base + "/memory.max");
    if (!ceiling || stripped(*ceiling) == "max") return reading;
    auto current = resource_file(*base + "/memory.current");
    if (!current) {
        // Text decoding of the limit precedes opening memory.current.
        if (std::any_of(ceiling->begin(), ceiling->end(), [](unsigned char c) { return c >= 128; })) {
            reading.extended = true;
            reading.ceiling = std::move(*ceiling);
        }
        return reading;
    }
    const auto used = resource_integer(*current);
    const auto limit = resource_integer(*ceiling);
    if (used && limit) {
        reading.bytes = bounded_allowance(static_cast<__int128>(*limit) - *used, reading.bytes);
    } else {
        reading.extended = true;
        reading.has_current = true;
        reading.current = std::move(*current);
        reading.ceiling = std::move(*ceiling);
    }
    return reading;
}

// Extended cgroup limits use the same signed little-endian format as settings.
std::int64_t resource_wide_allowance(const std::string& ceiling, const std::string& current,
                                     std::int64_t available) {
    if (available <= 0) return available;
    const auto difference = wide_remaining(ceiling, current);
    const auto cap = static_cast<std::uint64_t>(available);
    std::uint64_t allowance = 0;
    for (auto i = difference.size(); i-- > 0;) {
        if (allowance > (cap >> 8)) return available;
        allowance = (allowance << 8) | static_cast<unsigned char>(difference[i]);
    }
    return static_cast<std::int64_t>(std::min(cap, allowance));
}

HeapResources::HeapResources() : process_(::getpid()) {}

void HeapResources::use_samples(std::vector<std::int64_t> sizes, std::int64_t baseline) {
    samples_ = std::move(sizes);
    baseline_ = baseline;
}

void HeapResources::sync_process() {
    const auto process = ::getpid();
    if (process != process_) {
        process_ = process;
        baseline_ = 0;
        cursor_ = 0;
        trim_calls_ = 0;
        stats_ = {};
    }
}

HeapStatistics HeapResources::stats() {
    sync_process();
    return stats_;
}

std::size_t HeapResources::reads() {
    sync_process();
    return cursor_;
}

std::size_t HeapResources::trim_calls() {
    sync_process();
    return trim_calls_;
}

std::int64_t HeapResources::baseline() {
    sync_process();
    return baseline_;
}

std::int64_t HeapResources::resident_bytes(const std::string& root) {
    sync_process();
    if (!samples_) return resource_resident_bytes(root).value_or(0);
    if (cursor_ == samples_->size()) throw std::out_of_range("no resident measurement");
    return (*samples_)[cursor_++];
}

std::uint64_t HeapResources::growth(std::int64_t resident) {
    baseline_ = std::min(baseline_, resident);
    return std::uint64_t(resident) - std::uint64_t(baseline_);
}

HeapTrim HeapResources::trim(const std::string& root, std::int64_t resident) {
    const double started = machine::detail::now_seconds();
    if (samples_) ++trim_calls_;
    else ::malloc_trim(0);
    const double elapsed = machine::detail::now_seconds() - started;
    baseline_ = resident_bytes(root);
    const std::uint64_t released = resident > baseline_ ? std::uint64_t(resident) - std::uint64_t(baseline_) : 0;
    ++stats_.trims;
    stats_.released += released;
    stats_.seconds += elapsed;
    return {true, resident, released, elapsed};
}

HeapTrim HeapResources::release(const std::string& root, long double floor) {
    const auto resident = resident_bytes(root);
    if (growth(resident) < floor) return {};
    return trim(root, resident);
}

HeapTrim HeapResources::after_command(const std::string& root, double started) {
    if (machine::detail::now_seconds() - started < heap_min_command_s) return {};
    return release(root, heap_trim_floor);
}

ProfileCache::ProfileCache() : process_(::getpid()) {}

ProfileCache::~ProfileCache() {
    // The parent may have held its mutex when the child inherited this storage.
    if (process_ == ::getpid()) pthread_mutex_destroy(&mutex_);
}

void ProfileCache::lock() {
    if (auto code = pthread_mutex_lock(&mutex_)) throw std::system_error(code, std::generic_category());
}

void ProfileCache::unlock() {
    if (process_ == ::getpid()) pthread_mutex_unlock(&mutex_);
}

std::ptrdiff_t ProfileCache::lookup_key(const std::string& key) const {
    const auto found = keys_.find(key);
    return found == keys_.end() ? -1 : static_cast<std::ptrdiff_t>(found->second);
}

std::size_t ProfileCache::intern_key(const std::string& key) {
    return keys_.try_emplace(key, keys_.size()).first->second;
}

std::vector<std::string> ProfileCache::keys_in_order() const {
    std::vector<std::string> ordered(keys_.size());
    for (const auto& [key, slot] : keys_) ordered[slot] = key;
    return ordered;
}

ProfilePtr ProfileCache::find(std::size_t key) const {
    const auto found = profiles_.find(key);
    return found == profiles_.end() ? nullptr : found->second;
}

void ProfileCache::publish(std::size_t key, ProfilePtr record) {
    profiles_[key] = std::move(record);
}

unsigned resource_codepoint(const std::string& text, std::size_t& offset, bool& valid) {
    const auto lead = static_cast<unsigned char>(text[offset++]);
    valid = true;
    if (lead < 0x80) return lead;
    if (lead >= 0xc2 && lead <= 0xf4) {
        const int count = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        unsigned value = lead & (0x7f >> (count + 1));
        for (int i = 0; i < count; ++i) {
            if (offset == text.size()) break;
            const auto byte = static_cast<unsigned char>(text[offset]);
            if ((byte & 0xc0) != 0x80) break;
            if (i == 0 && ((lead == 0xe0 && byte < 0xa0) || (lead == 0xed && byte >= 0xa0) ||
                           (lead == 0xf0 && byte < 0x90) || (lead == 0xf4 && byte >= 0x90))) break;
            ++offset;
            value = (value << 6) | (byte & 0x3f);
            if (i + 1 == count) return value;
        }
    }
    valid = false;
    return 0xfffd;
}

static void replace_invalid_utf8(std::string& text) {
    std::string repaired;
    std::size_t copied = 0;
    for (std::size_t i = 0; i < text.size();) {
        if (static_cast<unsigned char>(text[i]) < 0x80) {
            ++i;
            continue;
        }
        const auto start = i;
        bool valid;
        resource_codepoint(text, i, valid);
        if (!valid) {
            repaired.append(text, copied, start - copied);
            repaired.append("\xef\xbf\xbd");
            copied = i;
        }
    }
    if (copied != 0) {
        repaired.append(text, copied);
        text.swap(repaired);
    }
}

ProfilePtr run_probe(const ProfilePtr& held, const machine::ProbeOptions& options,
                     std::string& text, std::string& line) {
    ProfilePtr next;
    if (held) {
        next = std::make_shared<machine::MachineProfile>(*held);
        machine::refresh_live(*next, options);
    } else {
        next = std::make_shared<machine::MachineProfile>(machine::probe_machine(options));
    }
    // Downstream decisions previously consumed the precision of the serialized record.
    line = machine::log_line(*next);
    text = machine::to_json(*next);
    replace_invalid_utf8(text);
    std::string error;
    if (!machine::from_json(text, *next, error)) {
        throw std::invalid_argument("not a machine profile: " + error);
    }
    return next;
}

int profile_threads(const machine::MachineProfile& profile) { return profile.cpu.usable_threads; }
std::int64_t profile_bytes(const machine::MachineProfile& profile) { return profile.memory.usable_bytes; }
const std::string& profile_cache_path(const machine::MachineProfile& profile) { return profile.cache_path; }
int budget_threads(const machine::ResourceBudget& budget) { return budget.threads; }
std::int64_t budget_bytes(const machine::ResourceBudget& budget) { return budget.plan_bytes; }
bool budget_gpu(const machine::ResourceBudget& budget) { return budget.gpu_on; }

std::vector<std::size_t> usable_positions(const machine::ResourceBudget& budget) {
    auto indices = std::views::iota(std::size_t{0}, budget.devices.size());
    std::vector<std::size_t> usable;
    std::ranges::copy_if(indices, std::back_inserter(usable),
                         [&](std::size_t i) { return budget.devices[i].usable; });
    return usable;
}

MemoryReading memory_box(const std::string& root, CgroupDecoder decode) {
    MemoryReading result;
    result.bytes = ::sysconf(_SC_PHYS_PAGES) * ::sysconf(_SC_PAGESIZE);
    const auto base = resource_cgroup_base(root, decode, false);
    if (!base) return result;
    auto limit = resource_file(*base + "/memory.max");
    if (!limit || stripped(*limit) == "max") return result;
    if (auto value = resource_integer(*limit)) {
        result.bytes = std::min(result.bytes, *value);
    } else {
        result.text = std::move(*limit);
    }
    return result;
}

double ceiling_bytes(double gib) { return std::ldexp(gib, 30); }

std::int64_t cap_memory(std::int64_t box, double bytes) {
    return bytes >= 0x1p63 ? box : std::min(box, static_cast<std::int64_t>(bytes));
}

std::uint64_t remaining_bytes(double bytes, std::int64_t resident) {
    const auto limit = static_cast<std::int64_t>(bytes);
    return limit > resident ? static_cast<std::uint64_t>(limit) - resident : 0;
}

MemoryReading resident_reading(const std::string& root, bool binary) {
    MemoryReading result;
    auto statm = resource_file(root + "/proc/self/statm");
    if (!statm || statm->empty()) {
        result.missing = true;
        return result;
    }
    result.page_size = ::sysconf(_SC_PAGESIZE);
    // Text-mode statm validates the entire record before selecting the second field.
    const bool plain = binary || std::ranges::all_of(*statm, [](unsigned char ch) {
        return ch < 128 && (ch < 0x1c || ch > 0x1f);
    });
    if (const auto count = plain ? resource_resident_field(*statm, result.page_size) : std::nullopt) {
        result.bytes = *count;
    } else {
        result.text = std::move(*statm);
    }
    return result;
}

namespace {
unsigned sign_byte(const std::string& value) {
    return static_cast<unsigned char>(value.back()) & 0x80 ? 0xff : 0;
}
}

// Signed little-endian scalars preserve the full range of Python integer settings.
std::string wide_remaining(const std::string& ceiling, const std::string& resident) {
    std::string result(std::max(ceiling.size(), resident.size()) + 1, '\0');
    int borrow = 0;
    for (std::size_t i = 0; i < result.size(); ++i) {
        const int a = i < ceiling.size() ? static_cast<unsigned char>(ceiling[i]) : sign_byte(ceiling);
        const int b = i < resident.size() ? static_cast<unsigned char>(resident[i]) : sign_byte(resident);
        const int digit = a - b - borrow;
        result[i] = static_cast<char>(digit);
        borrow = digit < 0;
    }
    if (sign_byte(result)) result.clear();
    return result;
}

std::string wide_page_bytes(std::string pages, std::uint64_t page_size) {
    pages.append(sizeof(page_size), static_cast<char>(sign_byte(pages)));
    std::uint64_t carry = 0;
    for (char& byte : pages) {
        carry += static_cast<unsigned char>(byte) * page_size;
        byte = static_cast<char>(carry);
        carry >>= 8;
    }
    return pages;
}

namespace {
void append_hex_escape(std::string& text, unsigned value) {
    constexpr char hex[] = "0123456789abcdef";
    text += "\\u";
    for (const int shift : {12, 8, 4, 0}) text += hex[(value >> shift) & 15];
}

// Match the ASCII JSON spelling used in the on-disk forms filename.
void append_device_key(std::string& text, const std::string& key) {
    text += '"';
    std::size_t i = 0;
    while (i < key.size()) {
        const auto ch = static_cast<unsigned char>(key[i++]);
        switch (ch) {
            case '"': text += "\\\""; continue;
            case '\\': text += "\\\\"; continue;
            case '\b': text += "\\b"; continue;
            case '\f': text += "\\f"; continue;
            case '\n': text += "\\n"; continue;
            case '\r': text += "\\r"; continue;
            case '\t': text += "\\t"; continue;
        }
        if (ch >= 32 && ch < 127) {
            text += static_cast<char>(ch);
            continue;
        }
        unsigned value = ch;
        if (ch >= 0x80) {
            --i;
            bool valid;
            value = resource_codepoint(key, i, valid);
        }
        if (value > 0xffff) {
            value -= 0x10000;
            append_hex_escape(text, 0xd800 | (value >> 10));
            value = 0xdc00 | (value & 1023);
        }
        append_hex_escape(text, value);
    }
    text += '"';
}
}

std::string forms_cache_key(const machine::ResourceBudget& budget, const std::string& gpu_json,
                            const std::string& scale_json) {
    std::string text = "[" + std::to_string(budget.threads) + ", " + gpu_json + ", [";
    const auto start = text.size();
    std::ranges::for_each(budget.devices, [&](const auto& device) {
        if (device.usable) {
            if (text.size() != start) text += ", ";
            append_device_key(text, device.key);
        }
    });
    return text + "], " + scale_json + "]";
}

int remove_forms_cache(const std::string& path) {
    struct stat info;
    if (::stat(path.c_str(), &info) != 0) return 0;
    return ::unlink(path.c_str()) == 0 ? 0 : errno;
}

}  // namespace davinci::port::runtime
