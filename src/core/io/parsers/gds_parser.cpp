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

#include "io/parsers/gds_parser.hpp"
#include <cmath>
#include <stdexcept>
#include <string>

namespace davinci::io::parsers {

    bool GdsParser::read_record_header(const uint8_t*& ptr, const uint8_t* end,
                                       uint32_t& out_len, GdsRecord& out_type) {
        if (ptr + 4 > end) return false;
        const uint32_t len = ((uint32_t)ptr[0] << 8) | (uint32_t)ptr[1];

        // A GDS record's length COUNTS ITS OWN FOUR-BYTE HEADER, so no
        // record can be shorter than four. This matters far more than it
        // looks: every caller computes `len - 4` into an UNSIGNED, so a
        // length of 2 does not yield a short record -- it yields
        // 4,294,967,294, which is then ADDED TO THE CURSOR. That is a wild
        // pointer built out of two bytes of a file we did not write.
        //
        // Trailing zeros are the one benign source. GDS writers pad to a
        // block boundary, and a span that ends in padding is finished
        // rather than corrupt, so an all-zero header stops the walk
        // quietly and anything else says what was wrong.
        if (len < 4u) {
            if (len == 0u && ptr[2] == 0u && ptr[3] == 0u) return false;
            throw std::runtime_error(
                "gds: record length " + std::to_string(len) +
                " is below the four-byte header every record includes -- "
                "the file is corrupt");
        }

        // A length reaching past the end has the same shape of
        // consequence one step later: the callers size the payload from
        // it, and `data_len / 8` then indexes points out of a buffer that
        // stopped earlier. Refusing here is the only place that sees both
        // the claim and the space available to satisfy it.
        if (static_cast<size_t>(end - ptr) < static_cast<size_t>(len)) {
            throw std::runtime_error(
                "gds: record length " + std::to_string(len) +
                " runs past the end of the cell -- the file is truncated "
                "or the record is corrupt");
        }

        out_len = len;
        out_type = static_cast<GdsRecord>(ptr[2]);
        ptr += 4;
        return true;
    }

    double GdsParser::gds_real_to_double(uint64_t real) {
        if (real == 0) return 0.0;
        const int64_t exponent = ((real & 0x7F00000000000000) >> 54) - 256;
        const double mantissa = ((double)(real & 0x00FFFFFFFFFFFFFF)) / 72057594037927936.0;
        const double result = mantissa * exp2((double)exponent);
        return (real & 0x8000000000000000) ? -result : result;
    }

}