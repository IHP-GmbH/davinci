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

#include <cstdint>
#include <memory>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace davinci::io {

class StreamReader;

}

namespace davinci::io::parsers::oasis {

inline constexpr std::string_view kOasisMagic = "%SEMI-OASIS\r\n\x01";

enum class OasisRecord : uint8_t {
    PAD = 0,
    END = 2,
    CELLNAME_IMPLICIT = 3,
    CELLNAME = 4,
    TEXTSTRING_IMPLICIT = 5,
    TEXTSTRING = 6,
    PROPNAME_IMPLICIT = 7,
    PROPNAME = 8,
    PROPSTRING_IMPLICIT = 9,
    PROPSTRING = 10,
    LAYERNAME_DATA = 11,
    LAYERNAME_TEXT = 12,
    CELL_REF_NUM = 13,
    CELL = 14,
    XYABSOLUTE = 15,
    XYRELATIVE = 16,
    PLACEMENT = 17,
    PLACEMENT_TRANSFORM = 18,
    TEXT = 19,
    RECTANGLE = 20,
    POLYGON = 21,
    PATH = 22,
    TRAPEZOID_AB = 23,
    TRAPEZOID_A = 24,
    TRAPEZOID_B = 25,
    CTRAPEZOID = 26,
    CIRCLE = 27,
    PROPERTY = 28,
    LAST_PROPERTY = 29,
    XNAME_IMPLICIT = 30,
    XNAME = 31,
    XELEMENT = 32,
    XGEOMETRY = 33,
    CBLOCK = 34,
};

struct RawSpan {
    uint32_t segment_id = 0;
    uint64_t offset = 0;
    uint64_t length = 0;

    [[nodiscard]] bool empty() const noexcept { return length == 0; }
};

class OasisByteStore {
public:
    OasisByteStore() = default;
    ~OasisByteStore();
    OasisByteStore(OasisByteStore&& other) noexcept;
    OasisByteStore& operator=(OasisByteStore&& other) noexcept;

    OasisByteStore(const OasisByteStore& other) = delete;
    OasisByteStore& operator=(const OasisByteStore& other) = delete;

    static OasisByteStore from_file(const std::filesystem::path& path);

    uint32_t append_segment(std::vector<uint8_t> bytes);

    [[nodiscard]] RawSpan root_span() const;
    [[nodiscard]] RawSpan segment_span(uint32_t segment_id) const;
    [[nodiscard]] uint64_t segment_size(uint32_t segment_id) const;
    [[nodiscard]] size_t segment_count() const noexcept { return m_segments.size(); }

    [[nodiscard]] std::span<const uint8_t> view(RawSpan span) const;
    [[nodiscard]] const uint8_t* data(RawSpan span) const;

private:
    struct Segment {
        const uint8_t* data = nullptr;
        uint64_t size = 0;
    };

    std::unique_ptr<davinci::io::StreamReader> m_root_reader;
    std::vector<std::vector<uint8_t>> m_owned_segments;
    std::vector<Segment> m_segments;

    [[nodiscard]] const Segment& require_segment(uint32_t segment_id) const;
};

class OasisByteReader {
public:
    explicit OasisByteReader(const OasisByteStore& store, RawSpan root_span);

    [[nodiscard]] uint8_t read_byte();
    [[nodiscard]] uint8_t peek_byte();
    [[nodiscard]] std::vector<uint8_t> read_bytes(uint64_t count);
    [[nodiscard]] RawSpan read_span(uint64_t count);
    [[nodiscard]] RawSpan current_position();

    void push_frame(RawSpan span);

private:
    struct Frame {
        RawSpan span {};
        uint64_t cursor = 0;
    };

    const OasisByteStore& m_store;
    std::vector<Frame> m_frames;

    void normalize();
    [[nodiscard]] Frame& require_frame();
};

[[nodiscard]] uint64_t read_unsigned(OasisByteReader& reader);
[[nodiscard]] std::vector<uint8_t> read_string_bytes(OasisByteReader& reader);
[[nodiscard]] std::string read_ascii_string(OasisByteReader& reader);
[[nodiscard]] std::pair<uint8_t, int64_t> read_int_internal(OasisByteReader& reader,
                                                            uint8_t skip_bits);
[[nodiscard]] int64_t read_integer(OasisByteReader& reader);

void skip_2delta(OasisByteReader& reader);
void skip_3delta(OasisByteReader& reader);
void skip_gdelta(OasisByteReader& reader);

[[nodiscard]] double read_real_by_type(OasisByteReader& reader, uint8_t type);
[[nodiscard]] double read_real(OasisByteReader& reader);

void skip_point_list(OasisByteReader& reader);
void skip_property_value(OasisByteReader& reader);

[[nodiscard]] std::pair<uint64_t, uint64_t> read_repetition_count(OasisByteReader& reader,
                                                                  uint64_t modal_count);

[[nodiscard]] RawSpan inflate_raw_deflate(OasisByteStore& store,
                                          std::span<const uint8_t> compressed,
                                          uint64_t expected_size);

} // namespace davinci::io::parsers::oasis
