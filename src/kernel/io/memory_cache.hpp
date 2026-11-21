/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#pragma once

// THE GEOMETRY CORE'S CACHES LIVE IN MEMORY, never in a file anyone can see
// (intermediates stay in RAM). A cache -- a polygon set's
// encoded rings, an edge set's edge / id columns, the boolean healer's
// per-thread tile buffers -- is an anonymous memfd: it has no name in any
// directory, so no other user can read it or plant a file or link in its
// place, and it goes with the process however the process ends, where a temp
// file under /tmp outlived a killed run. The engine reads and writes its
// caches by PATH (fopen, mmap, ifstream at a hundred sites), so a cache keeps
// one: /proc/self/fd/<fd>, which opens the same memory and which only this
// process (or one allowed to trace it) may open.
//
// THE CACHES TAKE AT MOST HALF OF THE SOFT RLIMIT_NOFILE, one descriptor each,
// and the limit is never changed: raising it changed the process for every
// library in it, and caches that filled the table left no descriptor for a
// reader's open, a report's file or Python's own. Past the
// budget, or where memfd_create fails or does not exist, opening a cache
// throws std::ios_base::failure -- an OSError in Python -- and the route hands
// the call to the command's interface, which refuses it.

#include <cstddef>
#include <cstdio>
#include <string>

namespace davinci::io {

// Whether `needed` more caches fit the budget (half the soft RLIMIT_NOFILE;
// always true when the limit is unlimited or cannot be read).
bool memory_cache_room(size_t needed);

// The caches open now, one descriptor each.
size_t memory_caches_open();

// Opens a new, empty in-memory cache and returns its descriptor (close-on-
// exec). `name` only labels it in /proc/<pid>/fd listings. Throws
// std::ios_base::failure past the budget or when the system refuses one.
int open_memory_cache(const char* name);

// The path that opens cache `fd`'s memory: /proc/self/fd/<fd>.
std::string memory_cache_path(int fd);

// Closes cache `fd` (its memory is freed with the last open handle) and
// returns its budget slot; sets fd to -1. Does nothing for fd == -1.
void close_memory_cache(int& fd);

// A read-write stdio stream over a new in-memory cache, for code that keeps a
// FILE*; `path` receives memory_cache_path of its descriptor. Same failures as
// open_memory_cache. Close with close_memory_cache_stream, never fclose alone
// (the budget slot would leak).
std::FILE* open_memory_cache_stream(const char* name, std::string& path);

// Closes a stream from open_memory_cache_stream and returns its budget slot;
// sets stream to nullptr. Does nothing for nullptr.
void close_memory_cache_stream(std::FILE*& stream);

// Copies every byte of the cache (or any file) at `from` into the one at `to`,
// replacing what `to` held. Throws std::runtime_error naming `what` on a
// failed open, read or write. O(bytes), 1 MiB buffer.
void copy_cache_contents(const std::string& from, const std::string& to, const char* what);

} // namespace davinci::io
