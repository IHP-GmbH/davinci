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

#include "io/oasis_probe.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "common/coord_width.hpp"
#include "common/log.hpp"
#include "io/layout_probe.hpp"
#include "io/parsers/oasis_substrate.hpp"
#include "io/stream_hopper.hpp"

#include <zlib.h>

namespace davinci::io {
namespace {

constexpr char kMagic[] = "%SEMI-OASIS\r\n";
constexpr size_t kMagicBytes = 13u;

// The END record is defined to be exactly 256 bytes, so it sits at
// size - 256 and the offset table is one seek away rather than a whole walk.
constexpr uint64_t kEndRecordBytes = 256u;

enum Record : uint8_t {
    PAD = 0, START = 1, END = 2,
    CELLNAME_I = 3, CELLNAME_E = 4,
    TEXTSTRING_I = 5, TEXTSTRING_E = 6,
    PROPNAME_I = 7, PROPNAME_E = 8,
    PROPSTRING_I = 9, PROPSTRING_E = 10,
    LAYERNAME_DATA = 11, LAYERNAME_TEXT = 12,
    CELL_REF = 13, CELL_STR = 14,
    XYABSOLUTE = 15, XYRELATIVE = 16,
    PLACEMENT = 17, PLACEMENT_T = 18,
    TEXT = 19, RECTANGLE = 20, POLYGON = 21, PATH = 22,
    TRAPEZOID_AB = 23, TRAPEZOID_A = 24, TRAPEZOID_B = 25,
    CTRAPEZOID = 26, CIRCLE = 27,
    PROPERTY = 28, PROPERTY_REPEAT = 29,
    XNAME_I = 30, XNAME_E = 31,
    XELEMENT = 32, XGEOMETRY = 33,
    CBLOCK = 34,
};

[[noreturn]] void desync(const std::string& what, uint64_t at) {
    throw std::runtime_error("oasis probe: " + what + " at offset " +
                             std::to_string(at));
}

// The hopper contract over either a file or borrowed, already expanded bytes.
// Only the file branch opens a stream. The image branch needs constant storage
// and bounds every seek, skip and read against its span before moving.
class OasisSource {
public:
    // Select borrowed bytes when present, including an empty span; otherwise
    // open the original buffered file source. No image bytes are copied.
    OasisSource(const std::string& path,
                std::optional<std::span<const uint8_t>> bytes,
                size_t buffer_bytes = StreamHopper::kHoppingBufferBytes)
        : m_bytes(bytes.value_or(std::span<const uint8_t> {})) {
        if (!bytes) {
            m_stream.emplace(path, "oasis probe", buffer_bytes);
        }
    }

    // Return the offset in expanded bytes, independent of the backing source.
    [[nodiscard]] uint64_t position() const noexcept {
        return m_stream ? m_stream->position() : m_position;
    }

    // Borrowed bytes support cheap backward seeks, as a plain file does.
    [[nodiscard]] bool seekable() const noexcept {
        return !m_stream || m_stream->seekable();
    }

    // Seek absolutely; refuse an image offset beyond its end without moving.
    bool seek_to(uint64_t offset) {
        if (m_stream) return m_stream->seek_to(offset);
        if (offset > m_bytes.size()) return false;
        m_position = offset;
        return true;
    }

    // Count pulled file bytes or copied image bytes, excluding skipped bytes.
    [[nodiscard]] uint64_t bytes_pulled() const noexcept {
        return m_stream ? m_stream->bytes_pulled() : m_bytes_read;
    }

    // Return the hard remaining bound, or the hopper's compressed-stream bound.
    [[nodiscard]] uint64_t bytes_remaining() const noexcept {
        return m_stream ? m_stream->bytes_remaining() : m_bytes.size() - m_position;
    }

    // Copy up to n bytes, consuming a short tail and returning false at EOF,
    // exactly as the hopper does. dst must have room for n bytes. O(n).
    bool read_exact(void* dst, size_t n) {
        if (m_stream) return m_stream->read_exact(dst, n);
        const size_t take = static_cast<size_t>(
            std::min<uint64_t>(n, bytes_remaining()));
        if (take != 0) {
            std::memcpy(dst, m_bytes.data() + m_position, take);
        }
        m_position += take;
        m_bytes_read += take;
        return take == n;
    }

    // Read one byte, leaving out unchanged at EOF. O(1) for borrowed bytes.
    bool read_byte(uint8_t& out) { return read_exact(&out, 1); }

    // Skip without reading image payloads; an out-of-range skip does not move.
    bool skip(uint64_t n) {
        if (m_stream) return m_stream->skip(n);
        if (n > bytes_remaining()) return false;
        m_position += n;
        return true;
    }

private:
    std::optional<StreamHopper> m_stream;
    std::span<const uint8_t> m_bytes;
    uint64_t m_position = 0;
    uint64_t m_bytes_read = 0;
};

// A cursor over OASIS primitives. Wraps the shared source and adds the
// format's variable-length integers.
class OasisCursor {
public:
    // Borrow the optional image, or retain the original buffered file source.
    OasisCursor(const std::string& path,
                std::optional<std::span<const uint8_t>> bytes)
        : m_hopper(path, bytes) {}

    [[nodiscard]] uint64_t position() const noexcept {
        return m_hopper.position();
    }
    [[nodiscard]] bool seekable() const noexcept {
        return m_hopper.seekable();
    }
    bool seek_to(uint64_t off) { return m_hopper.seek_to(off); }
    [[nodiscard]] uint64_t bytes_pulled() const noexcept {
        return m_hopper.bytes_pulled();
    }

    uint8_t u8() {
        uint8_t b = 0;
        if (!m_hopper.read_byte(b)) desync("end of file", position());
        return b;
    }

    bool try_u8(uint8_t& out) { return m_hopper.read_byte(out); }

    void skip(uint64_t n) {
        if (!m_hopper.skip(n)) desync("end of file while skipping", position());
    }

    uint64_t uint_v() {
        uint64_t value = 0;
        unsigned shift = 0;
        while (true) {
            const uint8_t b = u8();
            // The tenth byte may carry only bit 63; more would be dropped.
            if (shift > 63u || (shift == 63u && (b & 0x7Eu) != 0u)) {
                desync("unsigned integer too wide", position());
            }
            value |= static_cast<uint64_t>(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0u) return value;
            shift += 7u;
        }
    }

    int64_t sint_v() {
        const uint64_t v = uint_v();
        const int64_t mag = static_cast<int64_t>(v >> 1);
        return (v & 1u) ? -mag : mag;
    }

    std::string string_v() {
        const uint64_t n = uint_v();
        std::string out;
        read_declared(n, out, "a string");
        return out;
    }

    // Read `n` bytes whose count the FILE declared into `out`. The count is
    // checked against what is left of a plain file before anything is
    // allocated, and a compressed file is read in bounded chunks, so a
    // record claiming a terabyte costs an error, not the allocation.
    template <typename Bytes>
    void read_declared(uint64_t n, Bytes& out, const char* what) {
        if (n > m_hopper.bytes_remaining()) {
            desync(std::string(what) + " of " + std::to_string(n) +
                       " bytes runs past the end of the file",
                   position());
        }
        constexpr uint64_t kChunk = 1u << 16;
        out.clear();
        while (out.size() < n) {
            const size_t old = out.size();
            const size_t take =
                static_cast<size_t>(std::min<uint64_t>(kChunk, n - old));
            out.resize(old + take);
            if (!m_hopper.read_exact(out.data() + old, take)) {
                desync(std::string("end of file inside ") + what, position());
            }
        }
    }

    void skip_string() { skip(uint_v()); }

    // A real is a type byte plus a payload whose shape the type selects.
    // Returned as a double: under R5 this is a MAGNITUDE from the file
    // header, and the one place it reaches a coordinate -- the unit -- is
    // validated and rounded to an integer by the caller.
    double real_v() {
        const uint8_t t = u8();
        return real_body(t);
    }

    double real_body(uint8_t t) {
        switch (t) {
            case 0: return static_cast<double>(uint_v());
            case 1: return -static_cast<double>(uint_v());
            case 2: return 1.0 / static_cast<double>(uint_v());
            case 3: return -1.0 / static_cast<double>(uint_v());
            case 4: { const double n = static_cast<double>(uint_v());
                      return n / static_cast<double>(uint_v()); }
            case 5: { const double n = static_cast<double>(uint_v());
                      return -n / static_cast<double>(uint_v()); }
            case 6: { float f = 0.0f;
                      if (!m_hopper.read_exact(&f, 4)) desync("float32", position());
                      return static_cast<double>(f); }
            case 7: { double d = 0.0;
                      if (!m_hopper.read_exact(&d, 8)) desync("float64", position());
                      return d; }
            default: desync("bad real type " + std::to_string(t), position());
        }
    }

    // Steps over one g-delta. Only bit 0 of its first value matters here (it
    // says whether a second value follows), and that value is not an
    // ordinary unsigned: it carries two to four flag bits beside a 63-bit
    // magnitude, so its encoding legitimately runs past 64 bits. It is
    // therefore stepped over byte by byte (at most ten bytes), not read.
    void gdelta() {
        if (skip_flagged_varint() & 1u) { sint_v(); }   // form 1: y follows
    }

    // Steps over a varint that packs flag bits beside a magnitude (a g-delta,
    // a 2- or 3-delta) and returns its first byte; at most ten bytes.
    uint8_t skip_flagged_varint() {
        const uint8_t first = u8();
        uint8_t b = first;
        for (int bytes = 1; (b & 0x80u) != 0u; ++bytes) {
            if (bytes == 10) desync("delta longer than ten bytes", position());
            b = u8();
        }
        return first;
    }

private:
    OasisSource m_hopper;
};

// ---------------------------------------------------------------- grammar

void skip_repetition(OasisCursor& c) {
    const uint64_t t = c.uint_v();
    switch (t) {
        case 0: return;
        case 1: c.uint_v(); c.uint_v(); c.uint_v(); c.uint_v(); return;
        case 2: case 3: c.uint_v(); c.uint_v(); return;
        case 4: case 6: {
            const uint64_t n = c.uint_v();
            for (uint64_t i = 0; i <= n; ++i) c.uint_v();
            return;
        }
        case 5: case 7: {
            const uint64_t n = c.uint_v();
            c.uint_v();                                   // grid
            for (uint64_t i = 0; i <= n; ++i) c.uint_v();
            return;
        }
        case 8: c.uint_v(); c.uint_v(); c.gdelta(); c.gdelta(); return;
        case 9: c.uint_v(); c.gdelta(); return;
        case 10: {
            const uint64_t n = c.uint_v();
            for (uint64_t i = 0; i <= n; ++i) c.gdelta();
            return;
        }
        case 11: {
            const uint64_t n = c.uint_v();
            c.uint_v();                                   // grid
            for (uint64_t i = 0; i <= n; ++i) c.gdelta();
            return;
        }
        default:
            desync("bad repetition type " + std::to_string(t), c.position());
    }
}

void skip_point_list(OasisCursor& c) {
    const uint64_t t = c.uint_v();
    const uint64_t n = c.uint_v();
    if (t <= 3u) {
        for (uint64_t i = 0; i < n; ++i) c.skip_flagged_varint();
    } else if (t <= 5u) {
        for (uint64_t i = 0; i < n; ++i) c.gdelta();
    } else {
        desync("bad point-list type " + std::to_string(t), c.position());
    }
}

// A layer interval. LAYERNAME carries TWO of these -- one for the layer, one
// for the datatype. Reading the second as a bare integer desynchronises every
// record that follows, which made an entire 4,290-file corpus unreadable
// before it was found.
void skip_interval(OasisCursor& c) {
    const uint64_t t = c.uint_v();
    if (t == 0u) return;
    if (t <= 3u) { c.uint_v(); return; }
    if (t == 4u) { c.uint_v(); c.uint_v(); return; }
    desync("bad interval type " + std::to_string(t), c.position());
}

struct PropertyValue {
    bool is_unsigned = false;
    uint64_t number = 0;
    bool is_propstring_ref = false;
    uint64_t ref = 0;
};

std::vector<PropertyValue> read_property_values(OasisCursor& c, uint8_t info) {
    std::vector<PropertyValue> out;
    if (info & 0x08u) return out;             // V: reuse the previous values
    uint64_t n = static_cast<uint64_t>(info >> 4);
    if (n == 15u) n = c.uint_v();
    out.reserve(static_cast<size_t>(std::min<uint64_t>(n, 16u)));
    for (uint64_t i = 0; i < n; ++i) {
        const uint8_t t = c.u8();
        PropertyValue value;
        if (t <= 7u) {
            c.real_body(t);
        } else if (t == 8u) {
            value.is_unsigned = true;
            value.number = c.uint_v();
        } else if (t == 9u) {
            c.sint_v();
        } else if (t >= 10u && t <= 12u) {
            c.skip_string();
        } else if (t >= 13u && t <= 15u) {
            value.is_propstring_ref = true;
            value.ref = c.uint_v();
        } else {
            desync("bad property value type " + std::to_string(t), c.position());
        }
        out.push_back(value);
    }
    return out;
}

// Reading the name table when it lives inside a CBLOCK.
//
// Pass 1 hops every block by its byte count. The cellname table is the ONE
// thing worth inflating, because a CELL record cites a reference number and
// nothing else in the file says what that number is called. A name table is
// small next to the geometry -- ~1 MB against 15 MB in the subjects measured
// -- so this is inflated whole rather than streamed.
class MemCursor {
public:
    MemCursor(const uint8_t* data, size_t size) : m_data(data), m_size(size) {}

    [[nodiscard]] bool done() const noexcept { return m_at >= m_size; }
    [[nodiscard]] size_t position() const noexcept { return m_at; }

    uint8_t u8() {
        if (m_at >= m_size) desync("end of inflated block", m_at);
        return m_data[m_at++];
    }

    uint64_t uint_v() {
        uint64_t value = 0;
        unsigned shift = 0;
        while (true) {
            const uint8_t b = u8();
            if (shift > 63u || (shift == 63u && (b & 0x7Eu) != 0u)) {
                desync("unsigned integer too wide", m_at);
            }
            value |= static_cast<uint64_t>(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0u) return value;
            shift += 7u;
        }
    }

    int64_t sint_v() {
        const uint64_t v = uint_v();
        const int64_t mag = static_cast<int64_t>(v >> 1);
        return (v & 1u) ? -mag : mag;
    }

    std::string string_v() {
        const uint64_t n = uint_v();
        if (n > m_size - m_at) desync("string runs past the block", m_at);
        std::string out(reinterpret_cast<const char*>(m_data + m_at),
                        static_cast<size_t>(n));
        m_at += static_cast<size_t>(n);
        return out;
    }

    void skip(uint64_t n) {
        if (n > m_size - m_at) desync("skip runs past the block", m_at);
        m_at += static_cast<size_t>(n);
    }

    // A real. Under R5 the only ones that reach this are a placement's
    // magnification and angle, which decide whether a child's box can be
    // translated or has to be bounded -- a classification, never a coordinate.
    double real_v() {
        const uint8_t t = u8();
        switch (t) {
            case 0: return static_cast<double>(uint_v());
            case 1: return -static_cast<double>(uint_v());
            case 2: return 1.0 / static_cast<double>(uint_v());
            case 3: return -1.0 / static_cast<double>(uint_v());
            case 4: { const double n = static_cast<double>(uint_v());
                      return n / static_cast<double>(uint_v()); }
            case 5: { const double n = static_cast<double>(uint_v());
                      return -n / static_cast<double>(uint_v()); }
            case 6: { float f = 0.0f;
                      if (m_size - m_at < 4u) desync("float32", m_at);
                      std::memcpy(&f, m_data + m_at, 4); m_at += 4u;
                      return static_cast<double>(f); }
            case 7: { double d = 0.0;
                      if (m_size - m_at < 8u) desync("float64", m_at);
                      std::memcpy(&d, m_data + m_at, 8); m_at += 8u;
                      return d; }
            default: desync("bad real type " + std::to_string(t), m_at);
        }
    }

private:
    const uint8_t* m_data;
    size_t m_size;
    size_t m_at = 0;
};

// Raw-deflate inflate of one CBLOCK payload. The declared size is checked
// before it is allocated (deflate cannot expand beyond its ratio limit, and
// one zlib call cannot fill more than 4 GiB), and only a stream that ends
// exactly at the declared size is accepted -- the rule the geometry index
// applies to the same blocks.
std::vector<uint8_t> inflate_block(const std::vector<uint8_t>& compressed,
                                   uint64_t expected) {
    parsers::oasis::require_plausible_cblock(compressed.size(), expected,
                                             "oasis probe");
    std::vector<uint8_t> out(static_cast<size_t>(expected));
    z_stream zs {};
    if (inflateInit2(&zs, -15) != Z_OK) {
        throw std::runtime_error("oasis probe: inflateInit2 failed");
    }
    zs.next_in = const_cast<Bytef*>(compressed.data());
    zs.avail_in = static_cast<uInt>(compressed.size());
    zs.next_out = out.data();
    zs.avail_out = static_cast<uInt>(out.size());
    const int rc = inflate(&zs, Z_FINISH);
    const uint64_t produced = zs.total_out;
    inflateEnd(&zs);
    if (rc != Z_STREAM_END || produced != expected) {
        throw std::runtime_error(
            "oasis probe: CBLOCK does not inflate to its declared " +
            std::to_string(expected) + " bytes");
    }
    return out;
}

// Read CELLNAME records (and the S_CELL_OFFSET properties riding on them)
// out of an inflated block.
void read_cellname_table(MemCursor& c,
                         uint64_t& implicit_ref,
                         std::unordered_map<uint64_t, std::string>& name_of_ref,
                         std::unordered_map<uint64_t, uint64_t>& offset_of_ref) {
    uint64_t last_ref = UINT64_MAX;
    while (!c.done()) {
        const uint8_t rid = c.u8();
        if (rid == CELLNAME_I || rid == CELLNAME_E) {
            std::string name = c.string_v();
            const uint64_t ref =
                (rid == CELLNAME_E) ? c.uint_v() : implicit_ref++;
            last_ref = ref;
            name_of_ref.emplace(ref, std::move(name));
        } else if (rid == PROPERTY) {
            // S_CELL_OFFSET rides on the CELLNAME it follows. Accepted on
            // SHAPE -- one unsigned value attached to a cellname -- because
            // its NAME is a reference into the propname table, which the probe
            // does not read. It is a cross-check only: the record walk already
            // supplies the offsets.
            const uint8_t info = c.u8();
            if (info & 0x04u) {
                if (info & 0x02u) c.uint_v(); else c.skip(c.uint_v());
            }
            if (!(info & 0x08u)) {
                uint64_t n = static_cast<uint64_t>(info >> 4);
                if (n == 15u) n = c.uint_v();
                for (uint64_t i = 0; i < n; ++i) {
                    const uint8_t t = c.u8();
                    if (t == 8u) {
                        const uint64_t value = c.uint_v();
                        if (last_ref != UINT64_MAX && n == 1u) {
                            offset_of_ref.emplace(last_ref, value);
                        }
                    } else if (t == 9u) {
                        c.sint_v();
                    } else if (t >= 10u && t <= 12u) {
                        c.skip(c.uint_v());
                    } else if (t >= 13u && t <= 15u) {
                        c.uint_v();
                    } else if (t <= 7u) {
                        if (t <= 3u) { c.uint_v(); }
                        else if (t <= 5u) { c.uint_v(); c.uint_v(); }
                        else if (t == 6u) { c.skip(4); }
                        else { c.skip(8); }
                    } else {
                        return;   // not a shape we understand: stop cleanly
                    }
                }
            }
        } else if (rid == PAD || rid == PROPERTY_REPEAT) {
            continue;
        } else {
            return;               // the table has ended
        }
    }
}

// What the walk is accumulating.
struct WalkState {
    std::vector<uint64_t> cell_offsets;     // CELL record positions, in order
    std::vector<uint64_t> cell_refs;        // the reference number each cites
    std::vector<std::string> cell_names_inline;   // for CELL-by-name files
    uint64_t end_offset = 0;
    uint64_t table_offsets[6] = {0, 0, 0, 0, 0, 0};   // cellname..xname
    bool have_tables = false;
    // CELLNAME records met IN THE RECORD STREAM, as opposed to in a table at
    // a declared offset. A file may carry no table at all -- offset zero for
    // every one of the six -- and write its names inline instead. Pass 2 is
    // gated on that offset, so without this a perfectly ordinary file yields
    // no names, every cell falls back to "cell_<reference>", and the index,
    // which resolves the names properly, then disagrees with the probe about
    // what the cells are called. That mismatch failed 72 subjects.
    std::unordered_map<uint64_t, std::string> inline_cellnames;
    uint64_t inline_implicit_ref = 0;
    uint64_t cblocks = 0;
    uint64_t cblock_bytes = 0;
    // Where every CBLOCK is. The walk reads the header anyway to know how far
    // to jump, so recording the span costs one push. It is what a parallel
    // second pass needs, and what lets a later read reach one cell's geometry
    // without touching the rest of the file.
    std::vector<ProbedCblock> blocks;
    int64_t unit = 0;
    // File-level properties, i.e. those before the first CELL record. This is
    // where S_TOP_CELL lives. Its NAME is a reference into the propname table
    // and its VALUE a reference into the propstring table, neither of which is
    // in hand yet -- so the references are kept and resolved in pass 2.
    std::vector<std::pair<uint64_t, uint64_t>> file_props;  // (name_ref, str_ref)
};

void read_table_offsets(OasisCursor& c, WalkState& state) {
    for (int i = 0; i < 6; ++i) {
        c.uint_v();                          // strict flag
        state.table_offsets[i] = c.uint_v();
    }
    state.have_tables = true;
}

// Decode one record far enough to know where it ends. `collect` says whether
// CELL records should be recorded -- the table pass does not want them.
// Returns false when END was reached.
bool step(OasisCursor& c, uint8_t rid, WalkState& state, bool collect,
          uint64_t record_start) {
    switch (rid) {
        case PAD:
            return true;

        case START: {
            c.skip_string();                       // version
            const double unit = c.real_v();
            const int64_t rounded = std::llround(unit);
            if (!(unit > 0.0) || !std::isfinite(unit) || rounded <= 0 ||
                std::fabs(unit - static_cast<double>(rounded)) >
                    1e-6 * unit) {
                throw std::runtime_error(
                    "oasis probe: non-integral database unit (" +
                    std::to_string(unit) + " units per micron)");
            }
            state.unit = rounded;
            if (c.uint_v() == 0u) read_table_offsets(c, state);
            return true;
        }

        case END:
            if (!state.have_tables) read_table_offsets(c, state);
            state.end_offset = record_start;
            return false;

        case CELLNAME_I: case CELLNAME_E: {
            // Read rather than skipped: this is the only place an inline name
            // is ever seen, and the walk was already paying to parse it.
            std::string name = c.string_v();
            const uint64_t ref = (rid == CELLNAME_E)
                ? c.uint_v() : state.inline_implicit_ref++;
            if (collect) {
                state.inline_cellnames.emplace(ref, std::move(name));
            }
            return true;
        }

        case TEXTSTRING_I: case TEXTSTRING_E:
        case PROPNAME_I: case PROPNAME_E:
        case PROPSTRING_I: case PROPSTRING_E:
            c.skip_string();
            if (rid == TEXTSTRING_E ||
                rid == PROPNAME_E || rid == PROPSTRING_E) {
                c.uint_v();                        // explicit reference number
            }
            return true;

        case XNAME_I: case XNAME_E:
            c.uint_v();
            c.skip_string();
            if (rid == XNAME_E) c.uint_v();
            return true;

        case LAYERNAME_DATA: case LAYERNAME_TEXT:
            c.skip_string();
            skip_interval(c);                      // layer interval
            skip_interval(c);                      // datatype interval -- BOTH
            return true;

        case CELL_REF: {
            const uint64_t ref = c.uint_v();
            if (collect) {
                state.cell_offsets.push_back(record_start);
                state.cell_refs.push_back(ref);
                state.cell_names_inline.emplace_back();
            }
            return true;
        }
        case CELL_STR: {
            std::string name = c.string_v();
            if (collect) {
                state.cell_offsets.push_back(record_start);
                state.cell_refs.push_back(UINT64_MAX);
                state.cell_names_inline.push_back(std::move(name));
            }
            return true;
        }

        case XYABSOLUTE: case XYRELATIVE:
            return true;

        case PLACEMENT: {
            const uint8_t info = c.u8();
            if (info & 0x80u) {
                if (info & 0x40u) c.uint_v(); else c.skip_string();
            }
            if (info & 0x20u) c.sint_v();
            if (info & 0x10u) c.sint_v();
            if (info & 0x08u) skip_repetition(c);
            return true;
        }
        case PLACEMENT_T: {
            const uint8_t info = c.u8();
            if (info & 0x80u) {
                if (info & 0x40u) c.uint_v(); else c.skip_string();
            }
            if (info & 0x04u) c.real_v();          // magnification
            if (info & 0x02u) c.real_v();          // angle
            if (info & 0x20u) c.sint_v();
            if (info & 0x10u) c.sint_v();
            if (info & 0x08u) skip_repetition(c);
            return true;
        }

        case TEXT: {
            const uint8_t info = c.u8();
            if (info & 0x40u) {
                if (info & 0x20u) c.uint_v(); else c.skip_string();
            }
            if (info & 0x02u) c.uint_v();          // textlayer
            if (info & 0x01u) c.uint_v();          // texttype
            if (info & 0x10u) c.sint_v();
            if (info & 0x08u) c.sint_v();
            if (info & 0x04u) skip_repetition(c);
            return true;
        }

        case RECTANGLE: {
            const uint8_t info = c.u8();
            if (info & 0x01u) c.uint_v();
            if (info & 0x02u) c.uint_v();
            if (info & 0x40u) c.uint_v();          // width
            if ((info & 0x20u) && !(info & 0x80u)) c.uint_v();   // height
            if (info & 0x10u) c.sint_v();
            if (info & 0x08u) c.sint_v();
            if (info & 0x04u) skip_repetition(c);
            return true;
        }

        case POLYGON: {
            const uint8_t info = c.u8();
            if (info & 0x01u) c.uint_v();
            if (info & 0x02u) c.uint_v();
            if (info & 0x20u) skip_point_list(c);
            if (info & 0x10u) c.sint_v();
            if (info & 0x08u) c.sint_v();
            if (info & 0x04u) skip_repetition(c);
            return true;
        }

        case PATH: {
            const uint8_t info = c.u8();
            if (info & 0x01u) c.uint_v();
            if (info & 0x02u) c.uint_v();
            if (info & 0x40u) c.uint_v();          // half-width
            if (info & 0x80u) {
                const uint64_t scheme = c.uint_v();
                if (((scheme >> 2) & 3u) == 3u) c.sint_v();
                if ((scheme & 3u) == 3u) c.sint_v();
            }
            if (info & 0x20u) skip_point_list(c);
            if (info & 0x10u) c.sint_v();
            if (info & 0x08u) c.sint_v();
            if (info & 0x04u) skip_repetition(c);
            return true;
        }

        case TRAPEZOID_AB: case TRAPEZOID_A: case TRAPEZOID_B: {
            const uint8_t info = c.u8();
            if (info & 0x01u) c.uint_v();
            if (info & 0x02u) c.uint_v();
            if (info & 0x40u) c.uint_v();          // width
            if (info & 0x20u) c.uint_v();          // height
            if (rid != TRAPEZOID_B) c.sint_v();    // delta-a
            if (rid != TRAPEZOID_A) c.sint_v();    // delta-b
            if (info & 0x10u) c.sint_v();
            if (info & 0x08u) c.sint_v();
            if (info & 0x04u) skip_repetition(c);
            return true;
        }

        case CTRAPEZOID: {
            const uint8_t info = c.u8();
            if (info & 0x01u) c.uint_v();
            if (info & 0x02u) c.uint_v();
            if (info & 0x80u) c.uint_v();          // ctrapezoid type
            if (info & 0x40u) c.uint_v();          // width
            if (info & 0x20u) c.uint_v();          // height
            if (info & 0x10u) c.sint_v();
            if (info & 0x08u) c.sint_v();
            if (info & 0x04u) skip_repetition(c);
            return true;
        }

        case CIRCLE: {
            const uint8_t info = c.u8();
            if (info & 0x01u) c.uint_v();
            if (info & 0x02u) c.uint_v();
            if (info & 0x20u) c.uint_v();          // radius
            if (info & 0x10u) c.sint_v();
            if (info & 0x08u) c.sint_v();
            if (info & 0x04u) skip_repetition(c);
            return true;
        }

        case PROPERTY: {
            const uint8_t info = c.u8();
            uint64_t name_ref = UINT64_MAX;
            if (info & 0x04u) {
                if (info & 0x02u) name_ref = c.uint_v(); else c.skip_string();
            }
            const std::vector<PropertyValue> values =
                read_property_values(c, info);
            if (collect && state.cell_offsets.empty() &&
                name_ref != UINT64_MAX && values.size() == 1u &&
                values[0].is_propstring_ref) {
                state.file_props.emplace_back(name_ref, values[0].ref);
            }
            return true;
        }
        case PROPERTY_REPEAT:
            return true;

        case XELEMENT:
            c.uint_v();
            c.skip_string();
            return true;

        case XGEOMETRY: {
            const uint8_t info = c.u8();
            c.uint_v();                            // attribute
            if (info & 0x01u) c.uint_v();
            if (info & 0x02u) c.uint_v();
            c.skip_string();
            if (info & 0x10u) c.sint_v();
            if (info & 0x08u) c.sint_v();
            if (info & 0x04u) skip_repetition(c);
            return true;
        }

        case CBLOCK: {
            // THE SEEK. A CBLOCK states its own compressed byte count, so a
            // walk that does not need what is inside hops the whole block --
            // which is what makes probing an OASIS file affordable at all.
            const uint64_t comp_type = c.uint_v();
            const uint64_t uncomp_bytes = c.uint_v();
            const uint64_t comp_bytes = c.uint_v();
            if (comp_type != 0u) {
                throw std::runtime_error(
                    "oasis probe: unsupported CBLOCK compression " +
                    std::to_string(comp_type));
            }
            ++state.cblocks;
            state.cblock_bytes += comp_bytes;
            if (collect) {
                ProbedCblock block;
                block.cell =
                    static_cast<int64_t>(state.cell_offsets.size()) - 1;
                block.record = record_start;
                block.payload = c.position();
                block.comp = comp_bytes;
                block.uncomp = uncomp_bytes;
                // Its cell already owned a block, so the modal state it starts
                // from is whatever the previous block ended with.
                block.continuation = !state.blocks.empty() &&
                                     state.blocks.back().cell == block.cell;
                state.blocks.push_back(block);
            }
            c.skip(comp_bytes);
            return true;
        }

        default:
            desync("unsupported record " + std::to_string(rid), record_start);
    }
}

// Run the unchanged record and table walks over one selected source. An image
// is borrowed for this call; path supplies file input only when bytes is absent.
OasisProbe probe_oasis_source(
    const std::string& path, std::optional<std::span<const uint8_t>> bytes) {
    OasisProbe probe;
    WalkState state;
    // Where pass 1 stopped, as an absolute offset in the file: the end of the
    // last cell when the file has no END record. NOT `bytes_read`, which
    // counts what a source pulled (a stream counts whole refills, the image
    // only copied bytes) and so differs between sources for one file.
    uint64_t first_pass_end = 0;

    // ---- pass 1: the record walk, seeking over every CBLOCK --------------
    {
        OasisCursor cursor(path, bytes);
        char magic[kMagicBytes];
        if (!cursor.seek_to(0)) desync("cannot rewind", 0);
        {
            OasisSource probe_head(path, bytes, StreamHopper::kDenseBufferBytes);
            if (!probe_head.read_exact(magic, kMagicBytes) ||
                std::memcmp(magic, kMagic, kMagicBytes) != 0) {
                throw std::runtime_error(
                    "oasis probe: not an OASIS file (bad magic): " + path);
            }
        }
        cursor.skip(kMagicBytes);
        while (true) {
            const uint64_t start = cursor.position();
            uint8_t rid = 0;
            if (!cursor.try_u8(rid)) break;
            if (!step(cursor, rid, state, true, start)) break;
        }
        probe.bytes_read = cursor.bytes_pulled();
        first_pass_end = cursor.position();
    }

    if (state.unit <= 0) {
        throw std::runtime_error("oasis probe: file has no START record: " +
                                 path);
    }
    probe.dbu = state.unit;
    probe.end_offset = state.end_offset;
    probe.cblocks_skipped = state.cblocks;
    probe.cblock_bytes_skipped = state.cblock_bytes;
    probe.blocks = std::move(state.blocks);

    // ---- pass 2: the name tables ----------------------------------------
    //
    // A CELL record cites a reference number, not a name, so the CELLNAME
    // table is not optional. It usually sits at the end of the file, inside a
    // CBLOCK that pass 1 hopped straight over.
    std::unordered_map<uint64_t, std::string> name_of_ref =
        state.inline_cellnames;
    std::unordered_map<uint64_t, uint64_t> offset_of_ref;   // S_CELL_OFFSET
    {
        OasisCursor cursor(path, bytes);
        const uint64_t cellname_table = state.table_offsets[0];
        uint64_t implicit_ref = 0;
        uint64_t last_ref = UINT64_MAX;
        if (cellname_table != 0u && cursor.seek_to(cellname_table)) {
            bool running = true;
            while (running) {
                const uint64_t start = cursor.position();
                if (state.end_offset != 0u && start >= state.end_offset) break;
                uint8_t rid = 0;
                if (!cursor.try_u8(rid)) break;
                switch (rid) {
                    case CELLNAME_I: case CELLNAME_E: {
                        std::string name = cursor.string_v();
                        const uint64_t ref = (rid == CELLNAME_E)
                            ? cursor.uint_v() : implicit_ref++;
                        last_ref = ref;
                        name_of_ref.emplace(ref, std::move(name));
                        break;
                    }
                    case PROPERTY: {
                        const uint8_t info = cursor.u8();
                        if (info & 0x04u) {
                            if (info & 0x02u) cursor.uint_v();
                            else cursor.skip_string();
                        }
                        const std::vector<PropertyValue> values =
                            read_property_values(cursor, info);
                        if (last_ref != UINT64_MAX && values.size() == 1u &&
                            values[0].is_unsigned) {
                            offset_of_ref.emplace(last_ref, values[0].number);
                        }
                        break;
                    }
                    case PROPERTY_REPEAT:
                    case PAD:
                        break;
                    case CBLOCK: {
                        // The table is inside a block. This is the one block
                        // worth inflating: nothing else in the file says what
                        // a cell reference number is called.
                        const uint64_t comp_type = cursor.uint_v();
                        const uint64_t uncomp = cursor.uint_v();
                        const uint64_t comp = cursor.uint_v();
                        if (comp_type != 0u) { running = false; break; }
                        parsers::oasis::require_plausible_cblock(comp, uncomp, "oasis probe");
                        std::vector<uint8_t> raw;
                        cursor.read_declared(comp, raw, "a CBLOCK payload");
                        const std::vector<uint8_t> flat =
                            inflate_block(raw, uncomp);
                        MemCursor mem(flat.data(), flat.size());
                        read_cellname_table(mem, implicit_ref, name_of_ref,
                                            offset_of_ref);
                        break;
                    }
                    default:
                        running = false;
                        break;
                }
            }
        }
    }

    // ---- S_TOP_CELL ------------------------------------------------------
    //
    // Resolved through two small tables: propname says which reference number
    // is called "S_TOP_CELL", propstring says what the value spells. Both are
    // read only as far as the references actually cited -- one subject has
    // 823,508 propstrings and the probe needs exactly one of them.
    if (!state.file_props.empty()) {
        uint64_t top_name_ref = UINT64_MAX;
        {
            OasisCursor cursor(path, bytes);
            const uint64_t table = state.table_offsets[2];   // propname
            if (table != 0u && cursor.seek_to(table)) {
                uint64_t implicit = 0;
                bool running = true;
                while (running) {
                    if (state.end_offset != 0u &&
                        cursor.position() >= state.end_offset) break;
                    uint8_t rid = 0;
                    if (!cursor.try_u8(rid)) break;
                    if (rid == PROPNAME_I || rid == PROPNAME_E) {
                        const std::string name = cursor.string_v();
                        const uint64_t ref = (rid == PROPNAME_E)
                            ? cursor.uint_v() : implicit++;
                        if (name == "S_TOP_CELL") { top_name_ref = ref; }
                    } else if (rid == PAD) {
                        continue;
                    } else if (rid == CBLOCK) {
                        const uint64_t ct = cursor.uint_v();
                        const uint64_t un = cursor.uint_v();
                        const uint64_t cm = cursor.uint_v();
                        if (ct != 0u) { running = false; break; }
                        parsers::oasis::require_plausible_cblock(cm, un, "oasis probe");
                        std::vector<uint8_t> raw;
                        cursor.read_declared(cm, raw, "a CBLOCK payload");
                        const std::vector<uint8_t> flat = inflate_block(raw, un);
                        MemCursor mem(flat.data(), flat.size());
                        while (!mem.done()) {
                            const uint8_t r = mem.u8();
                            if (r == PROPNAME_I || r == PROPNAME_E) {
                                const std::string name = mem.string_v();
                                const uint64_t ref = (r == PROPNAME_E)
                                    ? mem.uint_v() : implicit++;
                                if (name == "S_TOP_CELL") top_name_ref = ref;
                            } else if (r == PAD) {
                                continue;
                            } else {
                                break;
                            }
                        }
                    } else {
                        running = false;
                    }
                }
            }
        }

        uint64_t wanted_string = UINT64_MAX;
        for (const auto& [name_ref, str_ref] : state.file_props) {
            if (name_ref == top_name_ref) { wanted_string = str_ref; break; }
        }

        if (wanted_string != UINT64_MAX) {
            OasisCursor cursor(path, bytes);
            const uint64_t table = state.table_offsets[3];   // propstring
            if (table != 0u && cursor.seek_to(table)) {
                uint64_t implicit = 0;
                bool running = true;
                while (running && probe.top_cell.empty()) {
                    if (state.end_offset != 0u &&
                        cursor.position() >= state.end_offset) break;
                    uint8_t rid = 0;
                    if (!cursor.try_u8(rid)) break;
                    if (rid == PROPSTRING_I || rid == PROPSTRING_E) {
                        std::string value = cursor.string_v();
                        const uint64_t ref = (rid == PROPSTRING_E)
                            ? cursor.uint_v() : implicit++;
                        if (ref == wanted_string) probe.top_cell = std::move(value);
                    } else if (rid == PAD) {
                        continue;
                    } else if (rid == CBLOCK) {
                        const uint64_t ct = cursor.uint_v();
                        const uint64_t un = cursor.uint_v();
                        const uint64_t cm = cursor.uint_v();
                        if (ct != 0u) break;
                        parsers::oasis::require_plausible_cblock(cm, un, "oasis probe");
                        std::vector<uint8_t> raw;
                        cursor.read_declared(cm, raw, "a CBLOCK payload");
                        const std::vector<uint8_t> flat = inflate_block(raw, un);
                        MemCursor mem(flat.data(), flat.size());
                        while (!mem.done()) {
                            const uint8_t r = mem.u8();
                            if (r == PROPSTRING_I || r == PROPSTRING_E) {
                                std::string value = mem.string_v();
                                const uint64_t ref = (r == PROPSTRING_E)
                                    ? mem.uint_v() : implicit++;
                                if (ref == wanted_string) {
                                    probe.top_cell = std::move(value);
                                    break;
                                }
                            } else if (r == PAD) {
                                continue;
                            } else {
                                break;
                            }
                        }
                        running = false;
                    } else {
                        running = false;
                    }
                }
            }
        }
    }

    // ---- join ------------------------------------------------------------
    // ONE CELL RECORD PER NAME. A placement names its cell, so with two CELL
    // records of one name (inline, or citing one reference number twice) it
    // could mean either; the file is refused, naming both records, as it is
    // for a GDS library. One map entry per cell (its name plus 8 bytes).
    std::unordered_map<std::string, uint64_t> cell_offset_by_name;
    probe.cells.reserve(state.cell_offsets.size());
    for (size_t i = 0; i < state.cell_offsets.size(); ++i) {
        ProbedOasisCell cell;
        cell.offset = state.cell_offsets[i];
        cell.reference = state.cell_refs[i];
        if (!state.cell_names_inline[i].empty()) {
            cell.name = state.cell_names_inline[i];
        } else {
            const auto it = name_of_ref.find(state.cell_refs[i]);
            if (it != name_of_ref.end()) {
                cell.name = it->second;
            } else {
                cell.name = "cell_" + std::to_string(state.cell_refs[i]);
                cell.name_is_fallback = true;
            }
        }
        const auto first = cell_offset_by_name.emplace(cell.name, cell.offset);
        if (!first.second) {
            throw std::runtime_error(
                "OASIS probe: " + path + " defines cell '" + cell.name +
                "' twice (CELL records at byte offsets " +
                std::to_string(first.first->second) + " and " +
                std::to_string(cell.offset) +
                "): a layout names each cell once");
        }
        probe.cells.push_back(std::move(cell));
    }

    // Spans: a cell runs to the next cell's offset, the last one to END.
    std::vector<size_t> order(probe.cells.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return probe.cells[a].offset < probe.cells[b].offset;
    });
    for (size_t k = 0; k < order.size(); ++k) {
        const uint64_t stop = (k + 1 < order.size())
            ? probe.cells[order[k + 1]].offset
            : (state.end_offset != 0u ? state.end_offset : first_pass_end);
        ProbedOasisCell& cell = probe.cells[order[k]];
        cell.size = stop > cell.offset ? stop - cell.offset : 0u;
    }

    // Did the writer's own offsets agree with where the walk found the cells?
    if (!offset_of_ref.empty()) {
        size_t agree = 0;
        for (size_t i = 0; i < probe.cells.size(); ++i) {
            const auto it = offset_of_ref.find(state.cell_refs[i]);
            if (it != offset_of_ref.end() && it->second == probe.cells[i].offset) {
                ++agree;
            }
        }
        probe.cell_offsets_from_property = (agree == probe.cells.size());
    }

    return probe;
}



} // namespace

// Probe a path with the original buffered stream sources and grammar.
OasisProbe probe_oasis(const std::string& path) {
    return probe_oasis_source(path, std::nullopt);
}

// Probe a borrowed image without opening its diagnostic source name as a file.
OasisProbe probe_oasis_bytes(std::span<const uint8_t> bytes,
                            const std::string& source_name) {
    return probe_oasis_source(source_name, bytes);
}

} // namespace davinci::io
