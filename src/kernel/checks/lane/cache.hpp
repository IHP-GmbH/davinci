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

// Private on-disk caches shared by program builds and measured choices.
#pragma once
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <string>
#include <utility>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace davinci::checks::lane {
// Own the validated directory for the complete read/lock/build/publication transaction.
// Ancestors are trusted as the user's own cache folder; Unix ownership/modes must be enforced.
struct CacheDirectory {
    int fd = -1;
    // Adopt an already opened directory, or represent disabled caching; O(1).
    explicit CacheDirectory(int descriptor = -1) : fd(descriptor) {}
    CacheDirectory(const CacheDirectory&) = delete;
    CacheDirectory& operator=(const CacheDirectory&) = delete;
    // Transfer the pinned inode without resolving its pathname again; O(1).
    CacheDirectory(CacheDirectory&& other) noexcept : fd(std::exchange(other.fd, -1)) {}
    // Release the pin after all descriptor-relative operations; O(1).
    ~CacheDirectory() { if (fd >= 0) ::close(fd); }
    // Disabled caches perform no I/O; O(1).
    explicit operator bool() const { return fd >= 0; }
};

// Check a final file component relative to the pinned directory; missing is writable.
// Refuse symlinks, foreign owners and writable-by-others files; O(one stat).
inline bool cache_trusted(const CacheDirectory& directory, const std::string& name, std::string& reason) {
    struct stat st{};
    if (::fstatat(directory.fd, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) return errno == ENOENT;
    if (st.st_uid == ::geteuid() && !(st.st_mode & 0022) && S_ISREG(st.st_mode)) return true;
    reason = "untrusted cache: ownership or writable permissions";
    return false;
}

// Pin each parent before creating/opening its child and retain the validated final inode.
// Existing ancestors are trusted; no component follows a symlink. O(path components).
inline CacheDirectory prepare_cache(const std::string& path, std::string& reason) {
    if (path.empty()) return CacheDirectory();
    int parent = ::open(path.front() == '/' ? "/" : ".", O_PATH | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    for (std::size_t start = 0; parent >= 0 && start < path.size();) {
        const auto end = path.find('/', start);
        const auto part = path.substr(start, end == std::string::npos ? end : end - start);
        start = end == std::string::npos ? path.size() : end + 1;
        if (part.empty() || part == ".") continue;
        const bool created = ::mkdirat(parent, part.c_str(), 0700) == 0;
        if (!created && errno != EEXIST) { ::close(parent); parent = -1; break; }
        const int child = ::openat(parent, part.c_str(), O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        ::close(parent);
        parent = child;
        // O_PATH opens even when umask removed owner access. /proc/self/fd addresses
        // that pinned inode, so restoring owner permissions cannot follow a swapped name.
        if (created && child >= 0 && ::chmod(("/proc/self/fd/" + std::to_string(child)).c_str(), 0700)) {
            ::close(child); parent = -1; break;
        }
    }
    CacheDirectory directory(parent);
    struct stat st{};
    if (parent >= 0 && !::fstat(parent, &st) && S_ISDIR(st.st_mode) &&
        st.st_uid == ::geteuid() && !(st.st_mode & 0022)) return directory;
    reason = "untrusted cache: directory unavailable, ownership or writable permissions";
    return CacheDirectory();
}

// Read a bounded regular file from the pinned directory and validate its opened inode.
// Empty on missing/invalid files; O(bytes).
inline std::string read_private_cache(const CacheDirectory& directory, const std::string& name,
                                      std::size_t maximum, std::string& reason) {
    const int fd = ::openat(directory.fd, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) { if (errno != ENOENT) reason = "untrusted cache: cannot open file"; return {}; }
    struct stat st{};
    std::string data;
    if (::fstat(fd, &st) || st.st_uid != ::geteuid() || (st.st_mode & 0022) || !S_ISREG(st.st_mode))
        reason = "untrusted cache: ownership or writable permissions";
    else if (st.st_size > 0 && static_cast<unsigned long long>(st.st_size) <= maximum) {
        data.resize(static_cast<std::size_t>(st.st_size));
        std::size_t have = 0;
        while (have < data.size()) {
            const auto n = ::read(fd, data.data() + have, data.size() - have);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { data.clear(); break; }
            have += static_cast<std::size_t>(n);
        }
    }
    ::close(fd);
    return data;
}

// Publish a private, exclusive temporary within the same pinned directory. O(bytes).
inline bool write_private_cache(const CacheDirectory& directory, const std::string& name, const std::string& data) {
    std::string reason;
    if (!directory || !cache_trusted(directory, name, reason)) return false;
    static std::atomic<unsigned long long> serial{0};
    std::string temporary;
    int fd = -1;
    for (int attempt = 0; attempt < 128 && fd < 0; ++attempt) {
        temporary = name + ".part-" + std::to_string(::getpid()) + "-" + std::to_string(serial.fetch_add(1));
        fd = ::openat(directory.fd, temporary.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0 && errno != EEXIST) return false;
    }
    if (fd < 0) return false;
    bool good = ::fchmod(fd, 0600) == 0;
    std::size_t have = 0;
    while (good && have < data.size()) {
        const auto n = ::write(fd, data.data() + have, data.size() - have);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) good = false;
        else have += static_cast<std::size_t>(n);
    }
    good = (::fsync(fd) == 0) && good;
    good = (::close(fd) == 0) && good;
    if (good) good = ::renameat(directory.fd, temporary.c_str(), directory.fd, name.c_str()) == 0;
    if (!good) ::unlinkat(directory.fd, temporary.c_str(), 0);
    return good;
}
}  // namespace davinci::checks::lane
