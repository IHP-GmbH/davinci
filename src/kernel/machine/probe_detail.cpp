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

// The machine probe's small helpers (machine/probe_detail.hpp).

#include "machine/probe_detail.hpp"

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace davinci::machine::detail {

std::optional<std::string> read_file(const std::string& root, const std::string& path, std::size_t limit) {
    const std::string full = root + path;
    const int fd = ::open(full.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return std::nullopt;
    }
    std::string text;
    char buffer[8192];
    while (text.size() < limit) {
        const ssize_t got = ::read(fd, buffer, sizeof(buffer));
        if (got < 0) {
            ::close(fd);
            return std::nullopt;
        }
        if (got == 0) {
            break;
        }
        text.append(buffer, static_cast<std::size_t>(got));
    }
    ::close(fd);
    if (text.size() > limit) {
        text.resize(limit);
    }
    return text;
}

std::string trim(const std::string& text) {
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin]))) {
        ++begin;
    }
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    return text.substr(begin, end - begin);
}

std::string read_line(const std::string& root, const std::string& path) {
    const auto text = read_file(root, path, 4096);
    if (!text) {
        return "";
    }
    const std::size_t newline = text->find('\n');
    return trim(newline == std::string::npos ? *text : text->substr(0, newline));
}

std::optional<std::int64_t> parse_integer(const std::string& text) {
    const std::string body = trim(text);
    if (body.empty()) {
        return std::nullopt;
    }
    const bool hex = body.size() > 2 && body[0] == '0' && (body[1] == 'x' || body[1] == 'X');
    const char* start = body.c_str();
    char* stop = nullptr;
    errno = 0;
    const long long value = std::strtoll(start, &stop, hex ? 16 : 10);
    if (errno != 0 || stop == start || *stop != '\0') {
        return std::nullopt;
    }
    return static_cast<std::int64_t>(value);
}

std::int64_t parse_size(const std::string& text) {
    std::string body = trim(text);
    if (body.empty()) {
        return 0;
    }
    std::int64_t scale = 1;
    const char unit = static_cast<char>(std::toupper(static_cast<unsigned char>(body.back())));
    if (unit == 'K' || unit == 'M' || unit == 'G') {
        scale = unit == 'K' ? (1ll << 10) : unit == 'M' ? (1ll << 20) : (1ll << 30);
        body.pop_back();
    }
    const auto value = parse_integer(body);
    return value ? *value * scale : 0;
}

std::vector<int> parse_cpu_list(const std::string& text) {
    std::vector<int> cpus;
    const std::string body = trim(text);
    std::size_t at = 0;
    while (at < body.size()) {
        std::size_t comma = body.find(',', at);
        if (comma == std::string::npos) {
            comma = body.size();
        }
        const std::string part = body.substr(at, comma - at);
        const std::size_t dash = part.find('-');
        const auto first = parse_integer(dash == std::string::npos ? part : part.substr(0, dash));
        const auto last = dash == std::string::npos ? first : parse_integer(part.substr(dash + 1));
        if (!first || !last || *first < 0 || *last < *first || *last > (1 << 20)) {
            return {};
        }
        for (std::int64_t cpu = *first; cpu <= *last; ++cpu) {
            cpus.push_back(static_cast<int>(cpu));
        }
        at = comma + 1;
    }
    std::sort(cpus.begin(), cpus.end());
    cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
    return cpus;
}

std::vector<std::string> list_directory(const std::string& root, const std::string& path) {
    std::vector<std::string> names;
    const std::string full = root + path;
    DIR* dir = ::opendir(full.c_str());
    if (dir == nullptr) {
        return names;
    }
    while (const dirent* entry = ::readdir(dir)) {
        const std::string name = entry->d_name;
        if (name != "." && name != "..") {
            names.push_back(name);
        }
    }
    ::closedir(dir);
    std::sort(names.begin(), names.end());
    return names;
}

std::string read_link(const std::string& root, const std::string& path) {
    const std::string full = root + path;
    char target[4096];
    const ssize_t length = ::readlink(full.c_str(), target, sizeof(target) - 1);
    if (length <= 0) {
        return "";
    }
    return std::string(target, static_cast<std::size_t>(length));
}

std::uint64_t fnv1a(const std::string& text, std::uint64_t hash) {
    for (const unsigned char byte : text) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string hex16(std::uint64_t value) {
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(value));
    return text;
}

double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

bool api_disabled(const std::string& api, const ProbeOptions& options) {
    return std::find(options.disabled_apis.begin(), options.disabled_apis.end(), api) != options.disabled_apis.end();
}

bool open_library(const std::string& api, const std::vector<std::string>& names, const ProbeOptions& options,
                  Library& library, ApiStatus& status) {
    status.api = api;
    if (api_disabled(api, options)) {
        status.state = ApiState::Skipped;
        status.reason = "disabled";
        return false;
    }
    std::vector<std::string> candidates = names;
    const std::string prefix = api + "=";
    for (const std::string& entry : options.library_overrides) {
        if (entry.compare(0, prefix.size(), prefix) == 0) {
            const std::string path = entry.substr(prefix.size());
            if (path.empty()) {
                status.state = ApiState::Skipped;
                status.reason = "disabled by an empty library override";
                return false;
            }
            candidates = {path};
        }
    }
    std::string errors;
    for (const std::string& name : candidates) {
        library.path = name;
        status.library = name;
        library.handle = ::dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (library.handle != nullptr) {
            return true;
        }
        const char* error = ::dlerror();
        errors += (errors.empty() ? "" : "; ") + std::string(error != nullptr ? error : name + ": dlopen failed");
    }
    status.library = candidates.empty() ? "" : candidates.front();
    status.state = ApiState::Absent;
    status.reason = errors;
    return false;
}

bool take_symbol(void* handle, const char* name, void*& slot) {
    slot = ::dlsym(handle, name);
    return slot != nullptr;
}

}  // namespace davinci::machine::detail
