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

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace davinci::io {

struct FilePrefix {
    std::vector<uint8_t> bytes;
    bool gzip_compressed = false;
};

// Compression is detected from the gzip magic bytes, independently of the
// filename suffix.
[[nodiscard]] bool has_gzip_magic(const std::string& file_path);

// Returns at most max_bytes from the logical (decompressed) file.
[[nodiscard]] FilePrefix read_file_prefix(const std::string& file_path, size_t max_bytes);

// Inflates the complete gzip stream and validates it through zlib.
[[nodiscard]] std::vector<uint8_t> inflate_gzip_file(const std::string& file_path);

} // namespace davinci::io
