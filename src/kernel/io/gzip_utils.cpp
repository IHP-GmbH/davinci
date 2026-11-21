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

#include "io/gzip_utils.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

#include <zlib.h>

namespace davinci::io {

namespace {

constexpr size_t kInflateChunkBytes = 1024U * 1024U;

[[nodiscard]] std::runtime_error open_error(const std::string& path) {
    return std::runtime_error(
        "gzip: failed to open '" + path + "': " + std::strerror(errno));
}

[[nodiscard]] std::runtime_error read_error(gzFile stream, const std::string& path) {
    int zlib_error = Z_OK;
    const char* message = gzerror(stream, &zlib_error);
    if (zlib_error == Z_ERRNO) {
        return std::runtime_error(
            "gzip: failed to read '" + path + "': " + std::strerror(errno));
    }
    return std::runtime_error(
        "gzip: failed to decompress '" + path + "': " +
        (message == nullptr ? std::string("unknown zlib error") : std::string(message)));
}

[[nodiscard]] std::vector<uint8_t> read_gzip(
    const std::string& path,
    size_t max_bytes,
    bool read_to_end) {
    gzFile stream = gzopen(path.c_str(), "rb");
    if (stream == nullptr) {
        throw open_error(path);
    }

    std::vector<uint8_t> output;
    try {
        while (read_to_end || output.size() < max_bytes) {
            const size_t remaining = read_to_end ? kInflateChunkBytes : max_bytes - output.size();
            const size_t request = std::min(kInflateChunkBytes, remaining);
            if (request == 0) {
                break;
            }
            if (output.size() > std::numeric_limits<size_t>::max() - request) {
                throw std::runtime_error(
                    "gzip: decompressed size exceeds the host address space for '" + path + "'");
            }

            const size_t old_size = output.size();
            output.resize(old_size + request);
            const int count = gzread(
                stream,
                output.data() + old_size,
                static_cast<unsigned int>(request));
            if (count < 0) {
                output.resize(old_size);
                throw read_error(stream, path);
            }
            if (count == 0) {
                output.resize(old_size);
                break;
            }
            output.resize(old_size + static_cast<size_t>(count));
        }
    } catch (...) {
        gzclose(stream);
        throw;
    }

    const int close_result = gzclose(stream);
    if (close_result != Z_OK) {
        throw std::runtime_error(
            "gzip: failed to finish decompressing '" + path +
            "' (zlib status " + std::to_string(close_result) + ")");
    }
    return output;
}

} // namespace

bool has_gzip_magic(const std::string& file_path) {
    std::ifstream input(file_path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("gzip: failed to open '" + file_path + "'");
    }

    std::array<unsigned char, 2> magic {0, 0};
    input.read(reinterpret_cast<char*>(magic.data()), static_cast<std::streamsize>(magic.size()));
    return input.gcount() == static_cast<std::streamsize>(magic.size()) &&
           magic[0] == 0x1fU && magic[1] == 0x8bU;
}

FilePrefix read_file_prefix(const std::string& file_path, size_t max_bytes) {
    FilePrefix prefix;
    prefix.gzip_compressed = has_gzip_magic(file_path);
    if (max_bytes == 0) {
        return prefix;
    }

    if (prefix.gzip_compressed) {
        prefix.bytes = read_gzip(file_path, max_bytes, false);
        return prefix;
    }

    std::ifstream input(file_path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Failed to open file: " + file_path);
    }
    prefix.bytes.resize(max_bytes);
    input.read(
        reinterpret_cast<char*>(prefix.bytes.data()),
        static_cast<std::streamsize>(prefix.bytes.size()));
    prefix.bytes.resize(static_cast<size_t>(input.gcount()));
    return prefix;
}

std::vector<uint8_t> inflate_gzip_file(const std::string& file_path) {
    return read_gzip(file_path, 0, true);
}

} // namespace davinci::io
