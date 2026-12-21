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

#pragma once

#include "machine/resources.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <pthread.h>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <vector>

namespace davinci::port::runtime {

std::optional<std::string> resource_file(const std::string& path);
using CgroupDecoder = int (*)(const std::string& membership, std::string& suffix, bool strict);
std::optional<std::string> resource_cgroup_base(const std::string& root, CgroupDecoder decode, bool strict);
std::optional<std::int64_t> resource_integer(std::string_view text);
std::optional<std::int64_t> resource_resident_field(std::string_view statm, std::int64_t page_size);
std::optional<std::int64_t> resource_resident_bytes(const std::string& root);

struct HostFreeReading {
    std::int64_t bytes = 0;
    bool extended = false;
    bool has_current = false;
    std::string current;
    std::string ceiling;
};

HostFreeReading resource_host_free(const std::string& root, CgroupDecoder decode);
std::int64_t resource_wide_allowance(const std::string& ceiling, const std::string& current,
                                     std::int64_t available);

inline constexpr std::int64_t heap_trim_floor = 256LL << 20;
inline constexpr double heap_min_command_s = 0.02;

struct HeapStatistics {
    std::uint64_t trims = 0;
    std::uint64_t released = 0;
    double seconds = 0.0;
};

struct HeapTrim {
    bool ran = false;
    std::int64_t resident = 0;
    std::uint64_t released = 0;
    double seconds = 0.0;
};

// One interpreter's heap accounting. Transitions run with its interpreter lock held.
class HeapResources {
public:
    HeapResources();
    void use_samples(std::vector<std::int64_t> sizes, std::int64_t baseline);
    std::int64_t resident_bytes(const std::string& root);
    std::uint64_t growth(std::int64_t resident);
    HeapTrim trim(const std::string& root, std::int64_t resident);
    HeapTrim release(const std::string& root, long double floor);
    HeapTrim after_command(const std::string& root, double started);
    HeapStatistics stats();
    std::int64_t baseline();
    std::size_t reads();
    std::size_t trim_calls();
    bool sampled() const { return samples_.has_value(); }
private:
    void sync_process();
    long process_;
    std::int64_t baseline_ = 0;
    HeapStatistics stats_;
    std::optional<std::vector<std::int64_t>> samples_;
    std::size_t cursor_ = 0;
    std::size_t trim_calls_ = 0;
};

// A profile is immutable after publication. A refresh produces a new record.
using ProfilePtr = std::shared_ptr<machine::MachineProfile>;

class ProfileCache {
public:
    ProfileCache();
    ~ProfileCache();
    ProfileCache(const ProfileCache&) = delete;
    ProfileCache& operator=(const ProfileCache&) = delete;
    void lock();
    void unlock();
    std::ptrdiff_t lookup_key(const std::string& key) const;
    std::size_t intern_key(const std::string& key);
    std::vector<std::string> keys_in_order() const;
    ProfilePtr find(std::size_t key) const;
    void publish(std::size_t key, ProfilePtr record);

private:
    pid_t process_;
    pthread_mutex_t mutex_ = PTHREAD_MUTEX_INITIALIZER;
    std::map<std::string, std::size_t> keys_;
    std::map<std::size_t, ProfilePtr> profiles_;
};

// Decode one UTF-8 code point, consuming a malformed prefix as one replacement character.
unsigned resource_codepoint(const std::string& text, std::size_t& offset, bool& valid);

ProfilePtr run_probe(const ProfilePtr& held, const machine::ProbeOptions& options,
                     std::string& text, std::string& line);
int profile_threads(const machine::MachineProfile& profile);
std::int64_t profile_bytes(const machine::MachineProfile& profile);
const std::string& profile_cache_path(const machine::MachineProfile& profile);
int budget_threads(const machine::ResourceBudget& budget);
std::int64_t budget_bytes(const machine::ResourceBudget& budget);
bool budget_gpu(const machine::ResourceBudget& budget);
std::vector<std::size_t> usable_positions(const machine::ResourceBudget& budget);

// The native count, or the original text if the OS field needs extended integer admission.
struct MemoryReading {
    std::int64_t bytes = 0;
    std::int64_t page_size = 0;
    bool missing = false;
    std::string text;
};

MemoryReading memory_box(const std::string& root, CgroupDecoder decode);
MemoryReading resident_reading(const std::string& root, bool binary);
std::int64_t cap_memory(std::int64_t box, double ceiling_bytes);
double ceiling_bytes(double gib);
std::uint64_t remaining_bytes(double ceiling_bytes, std::int64_t resident);
std::string wide_remaining(const std::string& ceiling, const std::string& resident);
std::string wide_page_bytes(std::string pages, std::uint64_t page_size);
std::string forms_cache_key(const machine::ResourceBudget& budget, const std::string& gpu_json,
                            const std::string& scale_json);
int remove_forms_cache(const std::string& path);

}  // namespace davinci::port::runtime
