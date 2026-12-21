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
#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <bit>
#include <charconv>
#include <glob.h>
#include <utility>
#include <mutex>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace davinci::port::report {
namespace {
std::string prefix() {
    return "davinci-lyrdb-calibration-" + std::to_string(getuid()) + "-";
}

std::string sibling(const std::string& directory, const std::string& file) {
    return directory + (directory.empty() || directory.ends_with('/') ? "" : "/") + file;
}

bool private_file(const struct stat& info) {
    return private_cache_file(info.st_mode, info.st_uid, getuid());
}

struct Descriptor {
    int fd;
    ~Descriptor() { if (fd >= 0) ::close(fd); }
};

bool read_private(const std::string& path, std::string& data) {
    struct stat info{};
    if (::lstat(path.c_str(), &info) || !private_file(info)) return false;
    Descriptor file{::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)};
    if (file.fd < 0 || ::fstat(file.fd, &info) || !private_file(info)) return false;
    char buffer[8192];
    for (;;) {
        const auto count = ::read(file.fd, buffer, sizeof(buffer));
        if (count > 0) data.append(buffer, count);
        else if (count == 0) return true;
        else if (errno != EINTR) return false;
    }
}

// The formatter writes ASCII field names, integers and booleans. Validate and
// skip their entire JSON tree in place on a disk hit. The compatibility decoder
// handles escaped text, floats, arbitrary Python integers and earlier extensions.
class RecordReader {
    std::string_view input, digest, width, cap;

    void whitespace() {
        input.remove_prefix(std::min(input.size(), input.find_first_not_of(" \n\r\t")));
    }
    bool take(std::string_view literal) {
        if (!input.starts_with(literal)) return false;
        input.remove_prefix(literal.size());
        return true;
    }
    bool quoted(std::string_view& text) {
        if (!take("\"")) return false;
        const size_t end = input.find('"');
        if (end == input.npos) return false;
        text = input.substr(0, end);
        for (unsigned char c : text)
            if (c < 32 || c > 126 || c == '\\') return false;
        input.remove_prefix(end + 1);
        return true;
    }
    bool object(int depth) {
        whitespace();
        if (take("}")) return true;
        do {
            whitespace();
            std::string_view key;
            if (!quoted(key)) return false;
            whitespace();
            if (!take(":")) return false;
            whitespace();
            const auto remaining = input;
            if (!value(depth + 1)) return false;
            if (depth == 0) {
                const auto field = remaining.substr(0, remaining.size() - input.size());
                if (key == "_key") digest = field;
                else if (key == "threads") width = field;
                else if (key == "cap") cap = field;
            }
            whitespace();
        } while (take(","));
        return take("}");
    }
    bool value(int depth) {
        if (input.empty() || depth > 32) return false;
        if (take("{")) return object(depth);
        if (take("[")) {
            whitespace();
            if (take("]")) return true;
            do {
                whitespace();
                if (!value(depth + 1)) return false;
                whitespace();
            } while (take(","));
            return take("]");
        }
        std::string_view ignored;
        if (input.front() == '"') return quoted(ignored);
        if (take("true") || take("false") || take("null")) return true;
        take("-");
        const size_t n = std::min(input.size(), input.find_first_not_of("0123456789"));
        if (n == 0 || n > 18 || (n > 1 && input.front() == '0')) return false;
        input.remove_prefix(n);
        return true;
    }
public:
    explicit RecordReader(const std::string& bytes) : input(bytes) {}
    // -1 delegates the full legacy grammar and its precise refusal semantics.
    int read(const std::string& expected, std::string& result) {
        whitespace();
        if (!take("{") || !object(0)) return -1;
        whitespace();
        if (!input.empty()) return -1;
        if (digest.size() != expected.size() + 2 || digest.front() != '"' ||
            digest.substr(1, expected.size()) != expected) return 0;
        uint64_t w = 0, limit = 0;
        const auto integer = [](std::string_view field, uint64_t& number) {
            if (field.empty()) return false;
            const char* end = field.data() + field.size();
            const auto parsed = std::from_chars(field.data(), end, number);
            return parsed.ec == std::errc() && parsed.ptr == end;
        };
        if (!integer(width, w) || !integer(cap, limit)) return -1;
        if (w < 1 || w > limit) return 0;
        char buffer[16];
        result.assign(buffer, std::to_chars(buffer, buffer + sizeof(buffer), w, 16).ptr);
        return 1;
    }
};

} // namespace

FileIdentity file_identity(const std::string& path, int fd, bool descriptor) {
    struct stat info{};
    if ((descriptor ? ::fstat(fd, &info) : ::stat(path.c_str(), &info)) < 0)
        return {0, 0, 0, 0, 0, errno};
    return {info.st_dev, info.st_ino, info.st_size, info.st_mtim.tv_sec, info.st_mtim.tv_nsec, 0};
}

std::vector<int> affinity(int& error) {
    // CPU indices can exceed CPU_SETSIZE on large or sparsely numbered machines.
    std::vector<unsigned long> mask(128 / sizeof(unsigned long));
    while (::sched_getaffinity(0, mask.size() * sizeof(unsigned long),
                               reinterpret_cast<cpu_set_t*>(mask.data())) < 0) {
        if (errno != EINVAL) { error = errno; return {}; }
        mask.resize(2 * mask.size());
    }
    std::vector<int> cpus;
    for (size_t word = 0; word < mask.size(); ++word) {
        auto bits = mask[word];
        while (bits) {
            cpus.push_back(word * sizeof(unsigned long) * 8 + std::countr_zero(bits));
            bits &= bits - 1;
        }
    }
    return cpus;
}

std::string KeyIdentity::repr(const std::string& machine, const std::string& node, int available,
                              const std::string& version, const std::string& runtime,
                              const std::string& user) const {
    const auto file = [](const FileIdentity& f) {
        // Linux stat permits nanosecond timestamps beyond the signed 64-bit epoch.
        auto seconds = f.seconds;
        auto fraction = f.nanos;
        if (seconds < 0 && fraction) { ++seconds; fraction = 1000000000 - fraction; }
        std::string ns = seconds == 0 ? std::to_string(fraction) :
            std::to_string(seconds) + std::to_string(1000000000 + fraction).substr(1);
        if (f.seconds < 0 && seconds == 0) ns.insert(0, "-");
        return "(" + std::to_string(f.device) + ", " + std::to_string(f.inode) + ", " +
            std::to_string(f.size) + ", " + ns + ")";
    };
    std::string mask;
    for (const int cpu : cpus) {
        if (!mask.empty()) mask += ", ";
        mask += std::to_string(cpu);
    }
    if (cpus.size() == 1) mask += ",";
    return "(1, (" + machine + ", " + node + ", (" + mask + "), " + std::to_string(available) +
        "), (" + file(core) + ", " + file(module) + "), (" + version + ", " + runtime + "), " +
        std::to_string(device) + ", " + user + ")";
}

std::string CacheKey::path() const {
    return sibling(directory, prefix() + digest + ".json");
}

bool private_cache_file(unsigned mode, unsigned owner, unsigned uid) {
    return S_ISREG(mode) && owner == uid && !(mode & 0077);
}

bool valid_width(const std::string& width, const std::string& cap) {
    return width != "0" && !width.starts_with('-') && !cap.starts_with('-') &&
        (width.size() < cap.size() || (width.size() == cap.size() && width <= cap));
}

Record CalibrationCache::cached(const CacheKey& key, bool disk_only, DecodeRecord decode, void* context, bool& refused) {
    if (!disk_only) {
        std::lock_guard lock(mutex);
        auto it = records.find(key.digest);
        if (it != records.end()) return it->second;
    }
    if (key.directory.find('\0') != std::string::npos) return {};
    const auto path = key.path();
    auto entry = std::make_shared<CalibrationRecord>();
    if (!read_private(path, entry->disk_json)) return {};
    int status = RecordReader(entry->disk_json).read(key.digest, entry->width_hex);
    if (status < 0) status = decode(context, entry->disk_json, key.digest, entry->width_hex);
    if (status != 1) { refused = status < 0; return {}; }
    std::lock_guard lock(mutex);
    paths.insert(path);
    if (disk_only) return entry;
    return records.emplace(key.digest, entry).first->second;
}

void CalibrationCache::write_cache(const CacheKey& key, const std::string& text) {
    if (key.directory.find('\0') != std::string::npos) return;
    const auto path = key.path();
    auto name = sibling(key.directory, ".davinci-lyrdb-cache-XXXXXX");
    Descriptor file{::mkostemp(name.data(), O_CLOEXEC)};
    if (file.fd < 0) return;
    struct Cleanup {
        const std::string& name;
        ~Cleanup() { if (!name.empty()) ::unlink(name.c_str()); }
    } cleanup{name};
    if (::fchmod(file.fd, 0600)) return;
    for (size_t at = 0; at < text.size();) {
        auto n = ::write(file.fd, text.data() + at, text.size() - at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return;
        at += n;
    }
    if (::fsync(file.fd)) return;
    if (::close(std::exchange(file.fd, -1))) return;
    if (::rename(name.c_str(), path.c_str())) return;
    name.clear();
    std::lock_guard lock(mutex);
    paths.insert(path);
}

void CalibrationCache::publish(const CacheKey& key, Record record) {
    // A retired foreign cap setting can have a destructor. Release it after unlocking.
    std::lock_guard lock(mutex);
    records[key.digest].swap(record);
}

void CalibrationCache::clear_memory() {
    decltype(records) retired;
    std::lock_guard lock(mutex);
    records.swap(retired);
}

void CalibrationCache::clear_cache(const std::string& directory) {
    decltype(records) retired;
    decltype(paths) files;
    {
        std::lock_guard lock(mutex);
        records.swap(retired);
        if (directory.find('\0') != std::string::npos)
            throw std::invalid_argument("scandir: embedded null character in path");
        paths.swap(files);
    }
    const auto pattern = sibling(directory, prefix() + "*.json");
    glob_t matches{};
    if (::glob(pattern.c_str(), GLOB_NOSORT | GLOB_NOESCAPE, nullptr, &matches) == 0)
        files.insert(matches.gl_pathv, matches.gl_pathv + matches.gl_pathc);
    ::globfree(&matches);
    for (const auto& path : files) ::unlink(path.c_str());
}
}
