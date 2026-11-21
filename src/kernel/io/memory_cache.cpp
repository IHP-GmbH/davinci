/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "io/memory_cache.hpp"

#include <atomic>
#include <cerrno>
#include <cstring>
#include <ios>
#include <stdexcept>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace davinci::io {

namespace {

// The caches open now, across every kind (polygon, edge, healer buffer).
std::atomic<size_t> g_open_caches{0};

} // namespace

bool memory_cache_room(size_t needed) {
#if defined(__linux__)
    struct rlimit lim;
    if (getrlimit(RLIMIT_NOFILE, &lim) != 0 || lim.rlim_cur == RLIM_INFINITY) {
        return true;
    }
    return g_open_caches.load(std::memory_order_relaxed) + needed <=
           static_cast<size_t>(lim.rlim_cur / 2);
#else
    (void)needed;
    return false;
#endif
}

size_t memory_caches_open() {
    return g_open_caches.load(std::memory_order_relaxed);
}

int open_memory_cache(const char* name) {
#if defined(__linux__)
    if (!memory_cache_room(1)) {
        throw std::ios_base::failure(
            std::string("no room for another in-memory cache (") +
            std::to_string(g_open_caches.load()) +
            " open; they may take half of RLIMIT_NOFILE)");
    }
    const int fd = memfd_create(name, MFD_CLOEXEC);
    if (fd < 0) {
        throw std::ios_base::failure(std::string("cannot create an in-memory cache: ") +
                                     std::strerror(errno));
    }
    g_open_caches.fetch_add(1, std::memory_order_relaxed);
    return fd;
#else
    (void)name;
    throw std::ios_base::failure("in-memory caches need memfd (Linux); this platform has none");
#endif
}

std::string memory_cache_path(int fd) {
    return "/proc/self/fd/" + std::to_string(fd);
}

void close_memory_cache(int& fd) {
#if defined(__linux__)
    if (fd >= 0) {
        ::close(fd);
        g_open_caches.fetch_sub(1, std::memory_order_relaxed);
    }
#endif
    fd = -1;
}

std::FILE* open_memory_cache_stream(const char* name, std::string& path) {
    int fd = open_memory_cache(name);
#if defined(__linux__)
    std::FILE* stream = ::fdopen(fd, "w+b");
#else
    std::FILE* stream = nullptr;
#endif
    if (stream == nullptr) {
        close_memory_cache(fd);
        throw std::ios_base::failure("cannot open a stream over an in-memory cache");
    }
    path = memory_cache_path(fd);
    return stream;
}

void close_memory_cache_stream(std::FILE*& stream) {
    if (stream == nullptr) {
        return;
    }
    std::fclose(stream);  // closes the descriptor too
    g_open_caches.fetch_sub(1, std::memory_order_relaxed);
    stream = nullptr;
}

void copy_cache_contents(const std::string& from, const std::string& to, const char* what) {
    std::FILE* in = std::fopen(from.c_str(), "rb");
    std::FILE* out = in ? std::fopen(to.c_str(), "wb") : nullptr;
    bool ok = in != nullptr && out != nullptr;
    std::vector<char> buffer(1u << 20);
    while (ok) {
        const size_t got = std::fread(buffer.data(), 1, buffer.size(), in);
        if (got > 0 && std::fwrite(buffer.data(), 1, got, out) != got) ok = false;
        if (got < buffer.size()) {
            ok = ok && !std::ferror(in);
            break;
        }
    }
    if (in) std::fclose(in);
    if (out && std::fclose(out) != 0) ok = false;
    if (!ok) {
        throw std::runtime_error(std::string(what) + " failed while copying a cache");
    }
}

} // namespace davinci::io
