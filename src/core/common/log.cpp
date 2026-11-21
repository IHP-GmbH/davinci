/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "common/log.hpp"

#include <cstdio>
#include <mutex>
#include <string>

namespace davinci::log {

namespace {
// Reads happen on many threads; a line must not interleave with another.
std::mutex g_log_mutex;

// One writer for all three levels: the tag is the only difference, and a
// second copy of the locking would be a second chance to get it wrong.
void emit(const char* tag, const std::string& message) {
    const std::lock_guard<std::mutex> guard(g_log_mutex);
    std::fputs(tag, stderr);
    std::fputs(message.c_str(), stderr);
    std::fputc('\n', stderr);
    std::fflush(stderr);
}
} // namespace

void info(const std::string& message) { emit("[davinci] ", message); }

void warn(const std::string& message) { emit("[davinci] WARNING: ", message); }

void error(const std::string& message) { emit("[davinci] ERROR: ", message); }

std::string count(uint64_t value) {
    std::string digits = std::to_string(value);
    std::string out;
    out.reserve(digits.size() + digits.size() / 3u);
    const size_t lead = digits.size() % 3u;
    for (size_t i = 0; i < digits.size(); ++i) {
        if (i > 0 && (i % 3u) == lead) out.push_back(',');
        out.push_back(digits[i]);
    }
    return out;
}

} // namespace davinci::log
