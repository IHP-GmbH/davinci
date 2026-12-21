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

#include "port/p8/calibration.hpp"
#include "../core/hierarchy/owner_view.hpp"
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace davinci::port::report {

struct FileIdentity {
    uint64_t device, inode;
    int64_t size, seconds, nanos;
    int error;
};
FileIdentity file_identity(const std::string& path, int fd, bool descriptor);
std::vector<int> affinity(int& error);

struct KeyIdentity {
    uint64_t device;
    FileIdentity core, module;
    std::vector<int> cpus;
    std::string repr(const std::string& machine, const std::string& node, int available,
                     const std::string& version, const std::string& runtime, const std::string& user) const;
};

struct CacheKey {
    std::string directory, digest;
    std::string path() const;
};

struct StorageProbe {
    uint64_t device = 0;
    int64_t bytes = 0, write_ns = 0, sync_ns = 0;
    std::string rate, reason;
    int error = 0;
    bool callback_failed = false;
    int cleanup_error = 0;
    std::string cleanup_path;
};

struct CalibrationRecord {
    // Disk records keep the exact JSON, including extension fields and string keys.
    std::string disk_json, width_hex;
    int64_t width = 0, cap = 0, available = 0, items = 0;
    std::string user_hex, runtime_hex;
    std::shared_ptr<void> user_setting;
    StorageProbe storage;
    p8::FormatMeasurements formatted;
};

using Record = std::shared_ptr<CalibrationRecord>;
using DecodeRecord = int (*)(void*, const std::string&, const std::string&, std::string&);
bool private_cache_file(unsigned mode, unsigned owner, unsigned uid);
bool valid_width(const std::string& width_hex, const std::string& cap_hex);
class CalibrationCache {
public:
    Record cached(const CacheKey&, bool disk_only, DecodeRecord, void*, bool& refused);
    void write_cache(const CacheKey&, const std::string&);
    void publish(const CacheKey&, Record);
    void clear_memory();
    void clear_cache(const std::string& directory);
private:
    std::mutex mutex;
    std::unordered_map<std::string, Record> records;
    std::unordered_set<std::string> paths;
};

std::string free_bytes(const std::string&, int fd, bool descriptor, int& error);
int process_cpu_availability(int host, int process, int cpus);
using SyncFile = int (*)(void*, int, std::string&);
StorageProbe write_probe(int fd, int64_t bytes, int64_t block, SyncFile, void*);
StorageProbe measure_destination(const std::string& parent, uint64_t device, const std::string& bytes,
                                 const std::string& reserve, bool bytes_parent, SyncFile, void*, int& parent_error);
p8::FormatMeasurements measure_formatter(const std::vector<int64_t>&, int64_t, p8::FormatProbe, void*);
using AdmitItems = int (*)(void*, int64_t&);
struct CalibrationRequest {
    CacheKey key;
    std::string parent, user_hex, user_json, runtime_hex, runtime_decimal;
    std::shared_ptr<void> user_setting;
    bool bytes_parent = false;
    int available;
    SyncFile sync = nullptr;
    void* sync_context = nullptr;
};
struct Decision {
    Record record;
    bool hit = false;
    int parent_error = 0;
};
Decision calibrate(CalibrationCache&, const CalibrationRequest&, DecodeRecord, void* errors, AdmitItems,
                   void* items, p8::FormatProbe, void* probe);
hierarchy::TypedSpan width_span(const Record&, int64_t width);
} // namespace davinci::port::report
