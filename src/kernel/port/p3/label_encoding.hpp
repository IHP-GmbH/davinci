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

#include "port/p8/payload_columns.hpp"

#include <algorithm>
#include <iterator>
#include <string_view>

namespace davinci::port::p3 {

// Consume one scalar, or its longest potentially valid prefix. The byte
// which made a prefix invalid starts the next scalar (Unicode maximal subpart).
inline std::string replace_invalid_label(std::string_view word) {
    std::string result;
    result.reserve(word.size());
    size_t start = 0;
    size_t intact = 0;
    while (start < word.size()) {
        const auto lead = static_cast<uint8_t>(word[start]);
        const size_t width = lead < 0x80 ? 1 : lead < 0xc2 || lead > 0xf4 ? 0 :
                             lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
        size_t n = 1;
        while (n < width && start + n < word.size()) {
            const auto byte = static_cast<uint8_t>(word[start + n]);
            if ((byte & 0xc0) != 0x80) break;
            if (n == 1 && ((lead == 0xe0 && byte < 0xa0) || (lead == 0xed && byte >= 0xa0) ||
                           (lead == 0xf0 && byte < 0x90) || (lead == 0xf4 && byte >= 0x90))) break;
            ++n;
        }
        if (n != width) {
            result.append(word.substr(intact, start - intact));
            result.append("\xef\xbf\xbd", 3);
            intact = start + n;
        }
        start += n;
    }
    result.append(word.substr(intact));
    return result;
}

// The usual all-valid table is borrowed as-is. For a malformed table the
// consumer needs one contiguous vector for matching and gathering.
inline void normalize_read_labels(const std::vector<std::string>& words,
                                  std::vector<std::string>& normalized) {
    const size_t bad = p8::next_invalid_text(words, 0);
    if (bad == words.size()) return;
    const auto first = words.begin() + static_cast<std::ptrdiff_t>(bad);
    std::vector<std::string> result;
    result.reserve(words.size());
    result.insert(result.end(), words.begin(), first);
    std::transform(first, words.end(), std::back_inserter(result), replace_invalid_label);
    normalized.swap(result);
}

} // namespace davinci::port::p3
