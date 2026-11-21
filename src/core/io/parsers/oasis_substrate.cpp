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

#include "io/parsers/oasis_substrate.hpp"
#include "io/stream_reader.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include <zlib.h>

namespace davinci::io::parsers::oasis {

namespace {

[[nodiscard]] uint32_t read_le32(std::span<const uint8_t> bytes) {
    if (bytes.size() != 4) {
        throw std::runtime_error("oasis substrate: invalid 32-bit payload width");
    }
    return static_cast<uint32_t>(bytes[0]) |
           (static_cast<uint32_t>(bytes[1]) << 8) |
           (static_cast<uint32_t>(bytes[2]) << 16) |
           (static_cast<uint32_t>(bytes[3]) << 24);
}

[[nodiscard]] uint64_t read_le64(std::span<const uint8_t> bytes) {
    if (bytes.size() != 8) {
        throw std::runtime_error("oasis substrate: invalid 64-bit payload width");
    }
    uint64_t value = 0;
    for (size_t i = 0; i < bytes.size(); ++i) {
        value |= static_cast<uint64_t>(bytes[i]) << (8 * i);
    }
    return value;
}

[[nodiscard]] std::string sanitize_ascii(std::span<const uint8_t> bytes) {
    std::string out;
    out.reserve(bytes.size());
    for (uint8_t byte : bytes) {
        if (byte >= 0x20 && byte <= 0x7E) {
            out.push_back(static_cast<char>(byte));
        } else {
            out.push_back('?');
        }
    }
    return out;
}

} // namespace

// Borrow image's bytes as segment zero and retain shared ownership. Reject
// null input; construction adds O(1) time and storage without an image copy.
OasisByteStore::OasisByteStore(std::shared_ptr<const io::StreamReader> image)
    : m_root_reader(std::move(image)) {
    if (!m_root_reader) {
        throw std::invalid_argument("oasis substrate: null root reader");
    }
    m_segments.push_back(Segment {
        m_root_reader->data(),
        static_cast<uint64_t>(m_root_reader->size()),
    });
}

OasisByteStore::~OasisByteStore() = default;

OasisByteStore::OasisByteStore(OasisByteStore&& other) noexcept = default;

OasisByteStore& OasisByteStore::operator=(OasisByteStore&& other) noexcept = default;

// Load path with the original default reader policy, returning an owning
// store. Cost follows file loading/inflation; root registration is O(1).
OasisByteStore OasisByteStore::from_file(const std::filesystem::path& path) {
    return OasisByteStore(std::make_shared<io::StreamReader>(path.string()));
}

uint32_t OasisByteStore::append_segment(std::vector<uint8_t> bytes) {
    if (m_segments.size() >= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("oasis substrate: segment id exceeds 32-bit range");
    }

    m_owned_segments.push_back(std::move(bytes));
    const std::vector<uint8_t>& owned = m_owned_segments.back();
    m_segments.push_back(Segment {
        owned.data(),
        static_cast<uint64_t>(owned.size()),
    });
    return static_cast<uint32_t>(m_segments.size() - 1);
}

RawSpan OasisByteStore::root_span() const {
    return segment_span(0);
}

RawSpan OasisByteStore::segment_span(uint32_t segment_id) const {
    return RawSpan { segment_id, 0, segment_size(segment_id) };
}

uint64_t OasisByteStore::segment_size(uint32_t segment_id) const {
    return require_segment(segment_id).size;
}

std::span<const uint8_t> OasisByteStore::view(RawSpan span) const {
    const Segment& segment = require_segment(span.segment_id);
    if (span.offset > segment.size || span.length > segment.size - span.offset) {
        throw std::runtime_error("oasis substrate: raw span is out of bounds");
    }
    return std::span<const uint8_t>(segment.data + span.offset, static_cast<size_t>(span.length));
}

const uint8_t* OasisByteStore::data(RawSpan span) const {
    return view(span).data();
}

const OasisByteStore::Segment& OasisByteStore::require_segment(uint32_t segment_id) const {
    if (segment_id >= m_segments.size()) {
        throw std::runtime_error("oasis substrate: invalid segment id");
    }
    return m_segments[segment_id];
}

OasisByteReader::OasisByteReader(const OasisByteStore& store, RawSpan root_span)
    : m_store(store) {
    push_frame(root_span);
}

uint8_t OasisByteReader::read_byte() {
    Frame& frame = require_frame();
    const auto bytes = m_store.view(RawSpan {
        frame.span.segment_id,
        frame.span.offset + frame.cursor,
        1,
    });
    ++frame.cursor;
    return bytes[0];
}

uint8_t OasisByteReader::peek_byte() {
    Frame& frame = require_frame();
    const auto bytes = m_store.view(RawSpan {
        frame.span.segment_id,
        frame.span.offset + frame.cursor,
        1,
    });
    return bytes[0];
}

std::vector<uint8_t> OasisByteReader::read_bytes(uint64_t count) {
    if (count > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::runtime_error("oasis substrate: read length exceeds host size_t");
    }
    // A length the file declares is checked against what is left BEFORE the
    // buffer is reserved: a string claiming 2^40 bytes is an error, not a
    // terabyte reservation.
    if (count > bytes_remaining()) {
        throw std::runtime_error(
            "oasis substrate: a declared length of " + std::to_string(count) +
            " bytes runs past the end of the stream");
    }

    std::vector<uint8_t> out;
    out.reserve(static_cast<size_t>(count));
    while (out.size() < count) {
        Frame& frame = require_frame();
        const uint64_t remaining = frame.span.length - frame.cursor;
        const uint64_t take = std::min<uint64_t>(count - out.size(), remaining);
        const auto bytes = m_store.view(RawSpan {
            frame.span.segment_id,
            frame.span.offset + frame.cursor,
            take,
        });
        out.insert(out.end(), bytes.begin(), bytes.end());
        frame.cursor += take;
    }
    return out;
}

RawSpan OasisByteReader::read_span(uint64_t count) {
    Frame& frame = require_frame();
    if (count > frame.span.length - frame.cursor) {
        throw std::runtime_error("oasis substrate: unexpected end of stream");
    }
    RawSpan span {
        frame.span.segment_id,
        frame.span.offset + frame.cursor,
        count,
    };
    frame.cursor += count;
    return span;
}

RawSpan OasisByteReader::current_position() {
    if (m_frames.empty()) {
        throw std::runtime_error("oasis substrate: unexpected end of stream");
    }
    const Frame& frame = m_frames.back();
    return RawSpan {
        frame.span.segment_id,
        frame.span.offset + frame.cursor,
        0,
    };
}

void OasisByteReader::push_frame(RawSpan span) {
    if (span.empty()) {
        return;
    }
    static_cast<void>(m_store.view(span));
    m_frames.push_back(Frame { span, 0 });
}

uint64_t OasisByteReader::bytes_remaining() const noexcept {
    uint64_t total = 0;
    for (const Frame& frame : m_frames) {
        total += frame.span.length - std::min(frame.cursor, frame.span.length);
    }
    return total;
}

void OasisByteReader::normalize() {
    while (!m_frames.empty() && m_frames.back().cursor >= m_frames.back().span.length) {
        m_frames.pop_back();
    }
}

OasisByteReader::Frame& OasisByteReader::require_frame() {
    normalize();
    if (m_frames.empty()) {
        throw std::runtime_error("oasis substrate: unexpected end of stream");
    }
    return m_frames.back();
}

uint64_t read_unsigned(OasisByteReader& reader) {
    uint64_t result = 0;
    unsigned shift = 0;
    for (;;) {
        const uint8_t byte = reader.read_byte();
        // The tenth byte lands at bit 63 and may carry only that one bit;
        // anything above it used to be dropped without a word.
        if (shift == 63 && (byte & 0x7Eu) != 0u) {
            throw std::runtime_error("oasis substrate: unsigned integer exceeds 64-bit range");
        }
        result |= static_cast<uint64_t>(byte & 0x7F) << shift;
        if ((byte & 0x80u) == 0u) {
            return result;
        }
        shift += 7;
        if (shift > 63) {
            throw std::runtime_error("oasis substrate: unsigned integer exceeds 64-bit range");
        }
    }
}

std::vector<uint8_t> read_string_bytes(OasisByteReader& reader) {
    const uint64_t count = read_unsigned(reader);
    if (count > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::runtime_error("oasis substrate: string length exceeds host size_t");
    }
    return reader.read_bytes(count);
}

std::string read_ascii_string(OasisByteReader& reader) {
    const std::vector<uint8_t> bytes = read_string_bytes(reader);
    return sanitize_ascii(bytes);
}

// Reads a varint whose low `skip_bits` bits of the first byte are flags
// (returned first) and whose remaining bits are a magnitude (returned
// second). The magnitude must fit in 63 bits: a longer run of continuation
// bytes, or a byte whose bits would land at bit 63 or above, is refused
// rather than shifted out of range (undefined) or silently dropped.
std::pair<uint8_t, int64_t> read_int_internal(OasisByteReader& reader, uint8_t skip_bits) {
    uint8_t byte = reader.read_byte();
    uint64_t magnitude = static_cast<uint64_t>((byte & 0x7F) >> skip_bits);
    const uint8_t bits = byte & ((1u << skip_bits) - 1u);
    unsigned shift = 7u - skip_bits;
    while ((byte & 0x80u) != 0u) {
        byte = reader.read_byte();
        const uint64_t payload = static_cast<uint64_t>(byte & 0x7F);
        if (shift >= 63u || (payload >> (63u - shift)) != 0u) {
            throw std::runtime_error("oasis substrate: signed integer exceeds 64-bit range");
        }
        magnitude |= payload << shift;
        shift += 7u;
    }
    return { bits, static_cast<int64_t>(magnitude) };
}

int64_t read_integer(OasisByteReader& reader) {
    const auto [sign_bits, value] = read_int_internal(reader, 1);
    return sign_bits == 0 ? value : -value;
}

// skip_2delta/skip_3delta/skip_gdelta removed -- see the note in
// oasis_substrate.hpp. Callers read deltas through the *_pair readers
// in the geometry processor.

double read_real_by_type(OasisByteReader& reader, uint8_t type) {
    switch (type) {
        case 0:
            return static_cast<double>(read_unsigned(reader));
        case 1:
            return -static_cast<double>(read_unsigned(reader));
        case 2:
            return 1.0 / static_cast<double>(read_unsigned(reader));
        case 3:
            return -1.0 / static_cast<double>(read_unsigned(reader));
        case 4: {
            const double numerator = static_cast<double>(read_unsigned(reader));
            const double denominator = static_cast<double>(read_unsigned(reader));
            return numerator / denominator;
        }
        case 5: {
            const double numerator = static_cast<double>(read_unsigned(reader));
            const double denominator = static_cast<double>(read_unsigned(reader));
            return -(numerator / denominator);
        }
        case 6: {
            // OASIS real types 6 and 7 carry their IEEE-754 payloads with
            // the least-significant byte first. Decode the integer bit
            // pattern explicitly so the result is independent of host byte
            // order before copying those bits into the floating-point value.
            const uint32_t raw = read_le32(reader.read_bytes(4));
            float value = 0.0f;
            std::memcpy(&value, &raw, sizeof(value));
            return static_cast<double>(value);
        }
        case 7: {
            const uint64_t raw = read_le64(reader.read_bytes(8));
            double value = 0.0;
            std::memcpy(&value, &raw, sizeof(value));
            return value;
        }
        default:
            throw std::runtime_error("oasis substrate: unsupported real value encoding");
    }
}

double read_real(OasisByteReader& reader) {
    return read_real_by_type(reader, reader.read_byte());
}

void skip_property_value(OasisByteReader& reader) {
    const uint8_t type = reader.read_byte();
    switch (type) {
        case 0:
        case 1:
        case 2:
        case 3:
        case 8:
        case 13:
        case 14:
        case 15:
            static_cast<void>(read_unsigned(reader));
            return;
        case 4:
        case 5:
            static_cast<void>(read_unsigned(reader));
            static_cast<void>(read_unsigned(reader));
            return;
        case 6:
            static_cast<void>(reader.read_bytes(4));
            return;
        case 7:
            static_cast<void>(reader.read_bytes(8));
            return;
        case 9:
            static_cast<void>(read_integer(reader));
            return;
        case 10:
        case 11:
        case 12:
            static_cast<void>(read_string_bytes(reader));
            return;
        default:
            throw std::runtime_error("oasis substrate: unsupported property value encoding");
    }
}

void require_plausible_cblock(uint64_t compressed_bytes,
                              uint64_t uncompressed_bytes,
                              const char* who) {
    // Deflate's best case is one 2-bit code per 258-byte match, 1032:1;
    // the slack covers the block headers of a tiny stream.
    constexpr uint64_t kMaxInflateRatio = 1032;
    constexpr uint64_t kHeaderSlackBytes = 4096;
    constexpr uint64_t kZlibCallLimit = std::numeric_limits<uInt>::max();
    if (compressed_bytes > kZlibCallLimit || uncompressed_bytes > kZlibCallLimit) {
        throw std::runtime_error(
            std::string(who) + ": CBLOCK of " + std::to_string(uncompressed_bytes) +
            " bytes (" + std::to_string(compressed_bytes) +
            " compressed) exceeds the 4 GiB a block can be inflated in");
    }
    if (uncompressed_bytes > compressed_bytes * kMaxInflateRatio + kHeaderSlackBytes) {
        throw std::runtime_error(
            std::string(who) + ": CBLOCK declares " + std::to_string(uncompressed_bytes) +
            " bytes from " + std::to_string(compressed_bytes) +
            " compressed, more than deflate can expand to");
    }
}

RawSpan inflate_raw_deflate(OasisByteStore& store,
                            std::span<const uint8_t> compressed,
                            uint64_t expected_size) {
    if (expected_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::runtime_error("oasis substrate: expected inflate size exceeds host size_t");
    }
    if (compressed.size() > static_cast<size_t>(std::numeric_limits<uInt>::max())) {
        throw std::runtime_error("oasis substrate: compressed payload exceeds zlib input width");
    }
    require_plausible_cblock(compressed.size(), expected_size, "oasis substrate");

    std::vector<uint8_t> out(static_cast<size_t>(expected_size));
    z_stream stream {};
    stream.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(compressed.data()));
    stream.avail_in = static_cast<uInt>(compressed.size());
    stream.next_out = reinterpret_cast<Bytef*>(out.data());
    stream.avail_out = static_cast<uInt>(out.size());

    if (inflateInit2(&stream, -15) != Z_OK) {
        throw std::runtime_error("oasis substrate: failed to initialize zlib inflate state");
    }

    const int rc = inflate(&stream, Z_FINISH);
    inflateEnd(&stream);
    if (rc != Z_STREAM_END) {
        throw std::runtime_error("oasis substrate: failed to decompress CBLOCK payload");
    }
    if (stream.total_out != expected_size) {
        throw std::runtime_error("oasis substrate: decompressed CBLOCK size mismatch");
    }

    const uint32_t segment_id = store.append_segment(std::move(out));
    return store.segment_span(segment_id);
}

} // namespace davinci::io::parsers::oasis
