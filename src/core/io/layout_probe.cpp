/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "common/coord_width.hpp"
#include "io/layout_probe.hpp"
#include "geometry/klayout_box.hpp"
#include "io/layout_probe_classify.hpp"

#include "common/log.hpp"
#include "geometry/path_stroke.hpp"
#include "io/parsers/gds_parser.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <zlib.h>
#include <cstring>
#include <exception>
#include <memory>
#include <numeric>
#include <span>
#include <type_traits>
#include <thread>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

#include <sys/stat.h>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace davinci::io {

// The first bytes of each format. A GDS file opens with a HEADER record:
// a 2-byte length of 6 and a 2-byte record id of 0x0002. An OASIS file opens
// with a literal magic string.
namespace {

constexpr unsigned char kGdsHeader[4] = {0x00, 0x06, 0x00, 0x02};
constexpr char kOasisMagic[] = "%SEMI-OASIS\r\n";

// Classify a bounded prefix without reading beyond it. O(prefix length).
[[nodiscard]] LayoutFormat classify_bytes(const unsigned char* data,
                                          size_t size) noexcept {
    if (size >= sizeof(kOasisMagic) - 1 &&
        std::memcmp(data, kOasisMagic, sizeof(kOasisMagic) - 1) == 0) {
        return LayoutFormat::Oasis;
    }
    if (size >= sizeof(kGdsHeader) &&
        std::memcmp(data, kGdsHeader, sizeof(kGdsHeader)) == 0) {
        return LayoutFormat::Gds;
    }
    return LayoutFormat::Unknown;
}

} // namespace

// Sniff a file or gzip prefix; open/decompression failures are reported locally.
LayoutFormat detect_layout_format(const std::string& path) {
    unsigned char head[32] = {};
    std::FILE* raw = std::fopen(path.c_str(), "rb");
    // A file that cannot be opened is not an unrecognised FORMAT, and saying
    // so sends the reader looking for the wrong problem -- as it did to me:
    // a mistyped directory reported "not a layout this reader recognises".
    if (raw == nullptr) {
        throw std::runtime_error("cannot open layout: " + path);
    }
    const size_t got = std::fread(head, 1, sizeof(head), raw);
    std::fclose(raw);
    // A DIRECTORY IS NOT AN UNRECOGNISED FORMAT. fopen SUCCEEDS on one
    // and fread then returns nothing, so it arrived here looking exactly
    // like an empty file and was reported as "not a layout this reader
    // recognises" -- which is the mistyped-path story this function
    // already claims to have fixed, still happening one branch further
    // down.
    if (got == 0) {
        struct stat info {};
        if (stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode)) {
            throw std::runtime_error(
                "cannot open layout: " + path + " is a directory");
        }
        return LayoutFormat::Unknown;
    }

    // gzip: sniff what is INSIDE, because both formats are shipped gzipped
    // and the container says nothing about the content.
    if (got >= 2 && head[0] == 0x1F && head[1] == 0x8B) {
        gzFile gz = gzopen(path.c_str(), "rb");
        if (gz == nullptr) return LayoutFormat::Unknown;
        unsigned char inner[32] = {};
        const int n = gzread(gz, inner, static_cast<unsigned>(sizeof(inner)));
        gzclose(gz);
        if (n <= 0) return LayoutFormat::Unknown;
        return classify_bytes(inner, static_cast<size_t>(n));
    }
    return classify_bytes(head, got);
}

// Return a stable display name for a known or unknown format.
const char* layout_format_name(LayoutFormat format) {
    switch (format) {
        case LayoutFormat::Gds:   return "GDS";
        case LayoutFormat::Oasis: return "OASIS";
        case LayoutFormat::Unknown: return "unrecognised";
    }
    return "unrecognised";
}

// Infer a format from a case-insensitive suffix, optionally beneath .gz.
LayoutFormat layout_format_from_name(const std::string& path) {
    std::string lowered = path;
    for (char& c : lowered) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    const auto ends = [&lowered](const char* suffix) {
        const size_t n = std::strlen(suffix);
        return lowered.size() >= n &&
               lowered.compare(lowered.size() - n, n, suffix) == 0;
    };
    if (ends(".gz")) lowered.erase(lowered.size() - 3);
    if (ends(".oas") || ends(".oasis")) return LayoutFormat::Oasis;
    if (ends(".gds") || ends(".gds2") || ends(".sf")) return LayoutFormat::Gds;
    return LayoutFormat::Unknown;
}


namespace {

struct GzCloser {
    // Release a non-null compressed stream without throwing.
    void operator()(gzFile fp) const noexcept { if (fp) gzclose(fp); }
};

// One buffer, reused for the whole scan. Sized so a record header never
// straddles a refill in practice, and large enough that the read syscall
// count stays low.
constexpr size_t kBufferBytes = 1u << 20;   // 1 MiB

// Normalize every record's short read to its header offset, regardless of
// whether the source knows its decompressed size before reading the payload.
class RecordContext {
public:
    // Begin or refine the current record; length zero denotes its header.
    void begin_record(uint64_t start, uint32_t length) noexcept {
        m_start = start; m_length = length; m_active = true;
    }
    // Leave record context before structural end-of-library checks.
    void end_record() noexcept { m_active = false; }
protected:
    // Throw one stable diagnostic for streamed and resident representations.
    [[noreturn]] void fail(const std::string& what, uint64_t at,
                           const std::string& path) const {
        const std::string subject = !m_active ? what : m_length == 0
            ? "a record header" : "a record of " + std::to_string(m_length) + " bytes";
        throw std::runtime_error("layout probe: truncated GDS: " + subject +
            " at offset " + std::to_string(m_active ? m_start : at) +
            " runs past the end of " + path);
    }
private:
    uint64_t m_start = 0;
    uint32_t m_length = 0;
    bool m_active = false;
};

// Reads a GDS stream, compressed or not.
//
// zlib's gzFile reads a PLAIN file transparently as well as a gzipped one, so
// .gds and .gds.gz share this single path -- no branch, no second
// implementation to keep in step. Memory is the 32 KiB inflate window plus
// one buffer, whatever the file's size: nothing is ever held.
//
// The cost of compression shows up in skip(): a plain file seeks past a
// payload, a gzipped one must inflate and discard it, because a deflate
// stream cannot be seeked. That is inherent, not an implementation choice.
//
// END OF FILE IS STICKY AND EVERY SHORT READ IS AN ERROR. A record header
// cut short, a payload past the end, a skip past the end: each throws
// "truncated GDS" with the offset (`require` / `require_skip`), because a
// walk that carries on from a short read reads a different file. Only a
// clean end -- nothing left at a record boundary -- is not an error here;
// whether the library was complete there is the caller's question.
class RecordHopper : public RecordContext {
public:
    // Open one stream and allocate its bounded input buffer; failures throw.
    explicit RecordHopper(const std::string& path)
        : m_fp(gzopen(path.c_str(), "rb")), m_path(path) {
        if (!m_fp) {
            throw std::runtime_error("layout probe: cannot open " + path);
        }
        gzbuffer(m_fp.get(), 256u * 1024u);
        m_buffer.resize(kBufferBytes);
        // A plain file's size bounds every record; a compressed one's is not
        // known without inflating it, and there the reads stop at its end.
        if (gzdirect(m_fp.get())) {
            struct stat info {};
            if (stat(path.c_str(), &info) == 0 && info.st_size >= 0) {
                m_size = static_cast<uint64_t>(info.st_size);
            }
        }
    }

    // Read exactly `n` bytes into `dst`. Returns false at end of file (the
    // bytes before it are consumed). A stream that fails to inflate throws.
    bool read_exact(void* dst, size_t n) {
        auto* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (m_head == m_tail && !refill()) return false;
            const size_t take = std::min(n, m_tail - m_head);
            std::memcpy(out, m_buffer.data() + m_head, take);
            m_head += take;
            out += take;
            n -= take;
            m_position += take;
        }
        return true;
    }

    // Read exactly `n` bytes of `what` or throw "truncated GDS". Returns
    // true, so it can stand in a condition where read_exact did.
    bool require(void* dst, size_t n, const char* what) {
        const uint64_t at = m_position;
        if (!read_exact(dst, n)) truncated(what, at);
        return true;
    }

    // A stream view owns its bytes in scratch until the next read. O(n).
    [[nodiscard]] std::span<const uint8_t> view(
        size_t n, std::vector<uint8_t>& scratch, const char* what) {
        if (scratch.size() < n) scratch.resize(n);
        require(scratch.data(), n, what);
        return {scratch.data(), n};
    }

    // True when nothing is left: the clean end of the stream.
    [[nodiscard]] bool at_end() {
        return m_head == m_tail && !refill();
    }

    // Skip `n` bytes of a record or throw "truncated GDS".
    void skip(size_t n) { require_skip(n, "a record payload"); }

    // Skip `n` bytes. Consumes from the buffer first, then seeks -- so a
    // plain payload costs a seek. Compressed skips read and discard to verify
    // EOF. A rejected plain-file skip leaves the cursor unmoved.
    bool try_skip(size_t n) {
        const size_t buffered = m_tail - m_head;
        if (n <= buffered) {
            m_head += n;
            m_position += n;
            return true;
        }
        if (n > bytes_remaining()) return false;
        if (m_size == UINT64_MAX) {
            // gzseek can accept a position past decompressed EOF. Read and
            // discard instead so even skipped records detect truncation.
            uint8_t discard[4096];
            while (n > 0) {
                const size_t take = std::min(n, sizeof(discard));
                if (!read_exact(discard, take)) return false;
                n -= take;
            }
            return true;
        }
        n -= buffered;
        m_position += buffered;
        m_head = m_tail = 0;
        // gzseek forward inflates and discards; on a plain file zlib turns
        // this into a real seek.
        if (gzseek(m_fp.get(), static_cast<z_off_t>(n), SEEK_CUR) < 0) {
            return false;
        }
        m_position += n;
        return true;
    }

    // Skip the `n` bytes of `what` or throw "truncated GDS".
    void require_skip(size_t n, const char* what) {
        const uint64_t at = m_position;
        if (!try_skip(n)) truncated(what, at);
    }

    // Bytes left in a plain file, or UINT64_MAX for a compressed one.
    [[nodiscard]] uint64_t bytes_remaining() const noexcept {
        if (m_size == UINT64_MAX) return UINT64_MAX;
        return m_position >= m_size ? 0 : m_size - m_position;
    }

    // Return the consumed decompressed byte offset.
    [[nodiscard]] uint64_t position() const noexcept { return m_position; }

    // Report the active record start, or the caller offset outside a record.
    [[noreturn]] void truncated(const std::string& what, uint64_t at) const {
        fail(what, at, m_path);
    }

private:
    // Refill the buffer. False at end of file, which is remembered: zlib is
    // not asked again once it has said the stream ended.
    //
    // BOTH ends are reset first. The head alone used to be, so a failed
    // refill left the previous buffer's end behind a head of zero and the
    // next read replayed that buffer from its start -- a GDS cut inside a
    // record header was re-read from byte 0 forever.
    bool refill() {
        m_head = m_tail = 0;
        if (m_eof) return false;
        const int got = gzread(m_fp.get(), m_buffer.data(),
                               static_cast<unsigned>(kBufferBytes));
        if (got <= 0) {
            // zlib reports a gzip stream cut short as a zero-byte read with
            // its error set, not as -1: both are a stream that did not end.
            int code = Z_OK;
            const char* message = gzerror(m_fp.get(), &code);
            if (got < 0 || code != Z_OK) {
                throw std::runtime_error(
                    "layout probe: cannot decompress " + m_path + ": " +
                    (message != nullptr ? message : "read error"));
            }
            m_eof = true;
            return false;
        }
        m_tail = static_cast<size_t>(got);
        return true;
    }

    std::unique_ptr<std::remove_pointer_t<gzFile>, GzCloser> m_fp;
    std::string m_path;
    std::vector<uint8_t> m_buffer;
    size_t m_head = 0;
    size_t m_tail = 0;
    uint64_t m_position = 0;
    uint64_t m_size = UINT64_MAX;
    bool m_eof = false;
};

// One cell's per-key counters while the walk is inside it.
//
// Keys arrive element by element, mostly in runs of one key, so the last key
// is checked first and the hash map is consulted only when the key changes.
// Memory: one LayerTally (72 B) plus one map entry per distinct key in the
// cell -- not per element, which is what the sorted key vector this replaces
// cost (4 B for every element of a million-element cell).
template <typename Tally>
class CellTallies {
public:
    // The counters of `key`, created at zero on first sight. O(1) expected.
    Tally& at(uint32_t key) {
        if (m_last < m_rows.size() && m_rows[m_last].key == key) {
            return m_rows[m_last];
        }
        const auto found = m_slot_of_key.emplace(key, m_rows.size());
        if (found.second) {
            Tally fresh;
            fresh.key = key;
            m_rows.push_back(fresh);
        }
        m_last = found.first->second;
        return m_rows[m_last];
    }

    // Hand the counters over sorted by key and start empty for the next
    // cell. O(k log k) for k keys.
    [[nodiscard]] std::vector<Tally> take_sorted() {
        std::sort(m_rows.begin(), m_rows.end(),
                  [](const Tally& a, const Tally& b) { return a.key < b.key; });
        std::vector<Tally> out = std::move(m_rows);
        m_rows.clear();
        m_slot_of_key.clear();
        m_last = 0;
        return out;
    }

private:
    std::vector<Tally> m_rows;
    std::unordered_map<uint32_t, size_t> m_slot_of_key;
    size_t m_last = 0;
};

// The keys of sorted tallies, in order -- the cell's layer index.
template <typename Tally>
[[nodiscard]] std::vector<uint32_t> keys_of(const std::vector<Tally>& rows) {
    std::vector<uint32_t> keys;
    keys.reserve(rows.size());
    for (const Tally& row : rows) keys.push_back(row.key);
    return keys;
}

// The same hopper over bytes already in memory: the layout image (a mapped
// file or an inflated .gz). Every method has RecordHopper's contract, so the
// walk is one piece of code over either source; here a skip is a pointer
// move and nothing is buffered or inflated again.
class MemoryRecordHopper : public RecordContext {
public:
    // Borrow a byte image that outlives this hopper; no bytes are copied.
    MemoryRecordHopper(const uint8_t* data, size_t size, const std::string& path,
                       size_t start = 0)
        : m_data(data), m_size(size), m_position(start), m_path(path) {}

    // Consume exactly n bytes or finish at the image end and return false.
    bool read_exact(void* dst, size_t n) {
        if (n > m_size - m_position) {
            m_position = m_size;
            return false;
        }
        std::memcpy(dst, m_data + m_position, n);
        m_position += n;
        return true;
    }
    // Read n bytes or throw the current record truncation diagnostic.
    bool require(void* dst, size_t n, const char* what) {
        const uint64_t at = m_position;
        if (!read_exact(dst, n)) truncated(what, at);
        return true;
    }
    // Borrow a bounded payload directly from the image. O(1), no allocation.
    [[nodiscard]] std::span<const uint8_t> view(
        size_t n, std::vector<uint8_t>&, const char* what) {
        const size_t start = m_position;
        require_skip(n, what);
        return {m_data + start, n};
    }
    // Whether the borrowed image has been exhausted.
    [[nodiscard]] bool at_end() const noexcept { return m_position >= m_size; }
    // Skip a complete payload or throw on truncation.
    void skip(size_t n) { require_skip(n, "a record payload"); }
    // Advance only when all n bytes remain; otherwise return false.
    bool try_skip(size_t n) noexcept {
        if (n > m_size - m_position) return false;
        m_position += n;
        return true;
    }
    // Require a full skip, reporting its record start on failure.
    [[gnu::always_inline]] void require_skip(size_t n, const char* what) {
        const uint64_t at = m_position;
        if (!try_skip(n)) truncated(what, at);
    }
    // Remaining bytes in the resident decompressed image.
    [[nodiscard]] uint64_t bytes_remaining() const noexcept { return m_size - m_position; }
    // Return the consumed decompressed byte offset.
    [[nodiscard]] uint64_t position() const noexcept { return m_position; }
    // Report the active record start, or the caller offset outside a record.
    [[noreturn]] void truncated(const std::string& what, uint64_t at) const {
        fail(what, at, m_path);
    }

    // The index needs only a bounded payload and no diagnostic context: any
    // rejection replays the original walk. Advance the entire record once,
    // avoiding a second bounds check and cursor update for every skipped field.
    bool index_record(size_t& start, io::parsers::GdsRecord& type,
                      std::span<const uint8_t>& payload) noexcept {
        if (m_size - m_position < 4u) return false;
        const uint8_t* header = m_data + m_position;
        const size_t length = (size_t{header[0]} << 8) | header[1];
        if (length < 4u || length > m_size - m_position) return false;
        start = m_position;
        type = static_cast<io::parsers::GdsRecord>(header[2]);
        payload = {header + 4, length - 4};
        m_position += length;
        return true;
    }

private:
    const uint8_t* m_data;
    size_t m_size;
    size_t m_position = 0;
    std::string m_path;
};

// Read one bounded name payload and trim its first NUL byte.
// The view lasts until the next hopper read; intern only a previously unseen name.
template <typename Hopper>
[[nodiscard]] std::string_view read_name_view(Hopper& hopper, uint32_t payload,
                                             std::vector<uint8_t>& scratch) {
    const auto bytes = hopper.view(payload, scratch, "a structure name");
    if (bytes.empty()) return {};
    const auto* begin = reinterpret_cast<const char*>(bytes.data());
    const auto* end = static_cast<const char*>(std::memchr(begin, 0, bytes.size()));
    return {begin, end == nullptr ? bytes.size() : static_cast<size_t>(end - begin)};
}

// Own structure names after the hopper advances.
template <typename Hopper>
[[nodiscard]] std::string read_name(Hopper& hopper, uint32_t payload,
                                    std::vector<uint8_t>& scratch) {
    return std::string(read_name_view(hopper, payload, scratch));
}

} // namespace

// Estimate outline vertices from a representable centreline count and cap style.
uint64_t estimated_path_outline_points(uint64_t distinct_points,
                                       bool round_ends) noexcept {
    // A one-point centre line is stroked as a two-point one.
    const uint64_t n = distinct_points < 2u ? 2u : distinct_points;
    const uint64_t straight = 2u * n;
    if (!round_ends) return straight;
    // Each end's two corners become the stroker's half circle.
    const uint64_t per_end = static_cast<uint64_t>(geometry::detail::kCirclePoints) / 2u;
    return straight - 4u + 2u * per_end;
}

// Share the decoder's stroke bounds with the probe and occupancy reader.
// Retain the old envelope unless the actual stroke extends beyond it.
LayerTally gds_path_tally(const common::Ring& centerline, uint16_t path_type,
                          int64_t width, int64_t begin_extension,
                          int64_t end_extension) {
    LayerTally tally;
    if (centerline.empty() || width <= 0) return tally;
    // A two-point orthogonal square-ended stroke is a rectangle, including
    // reversed or collapsed explicit extensions. Compute its four corners
    // without allocating the stroker's line, sides and output ring. Keep the
    // same conservative centreline envelope, odd-width rounding and refusal
    // of fewer than three distinct corners as the general construction.
    if (centerline.size() == 2 && path_type != 1u &&
        centerline[0] != centerline[1] &&
        (centerline[0].x == centerline[1].x || centerline[0].y == centerline[1].y)) {
        const auto& a = centerline[0];
        const auto& b = centerline[1];
        const int64_t begin = path_type == 4u ? begin_extension :
                              path_type == 2u ? width / 2 : 0;
        const int64_t end = path_type == 4u ? end_extension :
                            path_type == 2u ? width / 2 : 0;
        const int64_t margin = width / 2 + std::max(std::llabs(begin), std::llabs(end));
        tally.cover(std::min(a.x, b.x) - margin, std::min(a.y, b.y) - margin,
                    std::max(a.x, b.x) + margin, std::max(a.y, b.y) + margin);
        const int64_t side = width / 2 + width % 2;
        if (a.y == b.y) {
            const int64_t direction = b.x > a.x ? 1 : -1;
            const int64_t first = a.x - direction * begin;
            const int64_t last = b.x + direction * end;
            if (first == last) return tally;
            tally.cover(std::min(first, last), a.y - side,
                        std::max(first, last), a.y + side);
        } else {
            const int64_t direction = b.y > a.y ? 1 : -1;
            const int64_t first = a.y - direction * begin;
            const int64_t last = b.y + direction * end;
            if (first == last) return tally;
            tally.cover(a.x - side, std::min(first, last),
                        a.x + side, std::max(first, last));
        }
        tally.polygons = 1;
        tally.points = tally.estimated_points = 4;
        return tally;
    }
    const common::Rings strokes = geometry::stroke_path(centerline,
        static_cast<geometry::PathType>(path_type), width, begin_extension, end_extension);
    RingCounter counter;
    for (const auto& point : centerline) counter.add(point.x, point.y);
    int64_t extension = 0;
    if (path_type == 4u) {
        extension = std::max(std::llabs(begin_extension), std::llabs(end_extension));
    } else if (path_type == 1u || path_type == 2u) {
        extension = width / 2;
    }
    const int64_t margin = width / 2 + extension;
    tally.cover(counter.x0() - margin, counter.y0() - margin,
                counter.x1() + margin, counter.y1() + margin);
    for (const auto& ring : strokes) {
        if (ring.size() < 3) continue;
        ++tally.polygons;
        for (const auto& point : ring) tally.cover(point.x, point.y, point.x, point.y);
    }
    tally.points = tally.polygons * estimated_path_outline_points(
        counter.distinct_points(), path_type == 1u);
    tally.estimated_points = tally.points;
    return tally;
}

// Classify count estimates with the supplied thresholds; preserve input order.
std::vector<LayerFormDecision> classify_layers(
    const std::vector<LayerCountsRow>& layers,
    const ClassifierThresholds& thresholds,
    bool hierarchy_usable) {
    std::vector<LayerFormDecision> out(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        const LayerCountsRow& row = layers[i];
        LayerFormDecision& d = out[i];
        const double stored = static_cast<double>(
            thresholds.reuse_on_polygons ? row.stored_polygons : row.stored_points);
        const double flat = static_cast<double>(
            thresholds.reuse_on_polygons ? row.flat_polygons : row.flat_points);
        d.reuse = stored > 0.0 ? flat / stored : 0.0;
        d.top_share = row.flat_polygons > 0
            ? static_cast<double>(row.single_flat_polygons) /
                  static_cast<double>(row.flat_polygons)
            : 0.0;
        d.flat_bytes = thresholds.bytes_per_point * static_cast<double>(row.flat_points) +
                       thresholds.bytes_per_polygon * static_cast<double>(row.flat_polygons);

        const auto decide = [&d](LayerForm form, LayerFormReason reason) {
            d.form = form;
            d.reason = reason;
        };
        if (!hierarchy_usable) {
            decide(LayerForm::Flat, LayerFormReason::Preconditions);
        } else if (row.flat_polygons == 0) {
            decide(LayerForm::Flat, LayerFormReason::Empty);
        } else if ((thresholds.f_small_points > 0 &&
                    row.flat_points <= thresholds.f_small_points) ||
                   (thresholds.f_small_polygons > 0 &&
                    row.flat_polygons < thresholds.f_small_polygons)) {
            decide(LayerForm::Flat, LayerFormReason::SmallFlat);
        } else if (d.reuse < thresholds.r_min) {
            decide(LayerForm::Flat, LayerFormReason::LowReuse);
        } else if (thresholds.top_share_eps > 0.0 &&
                   d.top_share >= 1.0 - thresholds.top_share_eps) {
            decide(LayerForm::Flat, LayerFormReason::TopCell);
        } else if (d.reuse >= thresholds.r_strong) {
            decide(LayerForm::Hier, LayerFormReason::StrongReuse);
        } else if (d.reuse >= thresholds.r_hier &&
                   d.flat_bytes > static_cast<double>(thresholds.m_flat_bytes)) {
            decide(LayerForm::Hier, LayerFormReason::ReuseAndSize);
        } else {
            decide(LayerForm::Undetermined, LayerFormReason::Between);
        }
    }
    return out;
}

// Return the stable public name of a storage-form decision.
const char* layer_form_name(LayerForm form) noexcept {
    switch (form) {
        case LayerForm::Flat: return "flat";
        case LayerForm::Hier: return "hier";
        case LayerForm::Undetermined: return "undetermined";
    }
    return "undetermined";
}

// Return the stable public name of the decision reason.
const char* layer_form_reason_name(LayerFormReason reason) noexcept {
    switch (reason) {
        case LayerFormReason::Preconditions: return "preconditions";
        case LayerFormReason::Empty: return "empty";
        case LayerFormReason::SmallFlat: return "small flat";
        case LayerFormReason::LowReuse: return "low reuse";
        case LayerFormReason::TopCell: return "top cell";
        case LayerFormReason::StrongReuse: return "strong reuse";
        case LayerFormReason::ReuseAndSize: return "reuse and size";
        case LayerFormReason::Between: return "between";
    }
    return "between";
}

namespace {

// Decode the library scale from its physical UNITS field. O(1).
template <typename Hopper>
[[nodiscard]] int64_t read_units(Hopper& hopper, uint32_t payload,
                                 std::vector<uint8_t>& scratch) {
    if (payload < 16u) {
        throw std::runtime_error("layout probe: truncated UNITS");
    }
    const auto bytes = hopper.view(16, scratch, "UNITS");
    // UNITS carries TWO reals, and only the SECOND is physical:
    //   [0..7]  user units per database unit -- a NOMINAL scale
    //   [8..15] METRES per database unit     -- the real size
    //
    // This used to take 1/user_per_db, which is the right answer
    // only while the user unit happens to be a micron. That is
    // the near-universal convention -- 0.001 user units and 1e-9
    // metres per database unit -- so the mistake stays invisible
    // until a file chooses otherwise. A photonics subject here
    // declares 1e-6 user units against the same 1e-9 metres,
    // making its user unit a MILLIMETRE, and every coordinate
    // came out a thousand times too small.
    uint64_t raw_user = 0;
    uint64_t raw_metres = 0;
    for (int i = 0; i < 8; ++i) {
        raw_user = (raw_user << 8) | bytes[i];
        raw_metres = (raw_metres << 8) | bytes[i + 8];
    }
    const double user_per_db =
        io::parsers::GdsParser::gds_real_to_double(raw_user);
    const double metres_per_db =
        io::parsers::GdsParser::gds_real_to_double(raw_metres);
    if (!(metres_per_db > 0.0) || !std::isfinite(metres_per_db)) {
        throw std::runtime_error("layout probe: invalid UNITS");
    }
    // 1e6 microns to the metre, so this is database units per
    // micron -- the number Layout.dbu() is contracted to return.
    const double per_micron = 1.0 / (metres_per_db * 1e6);
    // Worth saying out loud when a file does not follow the
    // convention: the two fields then disagree, and a reader that
    // trusted the first one silently produced different geometry.
    if (user_per_db > 0.0 && std::isfinite(user_per_db) &&
        std::fabs(1.0 / user_per_db - per_micron) >
            1e-6 * per_micron) {
        // std::to_string would print 1e-9 as "0.000000", which
        // makes the message say the opposite of what it means.
        char detail[128];
        std::snprintf(detail, sizeof(detail),
                      "%g user units and %g m per database unit",
                      user_per_db, metres_per_db);
        log::info(
            "gds units: this library's user unit is not a micron "
            "(" + std::string(detail) + "); the database unit is "
            "taken from the METRES field, as the format defines "
            "it");
    }
    const int64_t rounded = std::llround(per_micron);
    if (rounded <= 0 ||
        std::fabs(per_micron - static_cast<double>(rounded)) >
            1e-6 * per_micron) {
        throw std::runtime_error(
            "layout probe: non-integral database unit");
    }
    if (payload > 16u) hopper.skip(payload - 16u);
    return rounded;
}

// A validated record header, with offsets relative to the entire image.
struct RecordHeader {
    uint64_t start;
    uint32_t payload;
    io::parsers::GdsRecord type;
};

// Validate a record before reading its payload, preserving stream diagnostics.
template <typename Hopper>
[[nodiscard, gnu::always_inline]] inline RecordHeader read_header(Hopper& hopper) {
    const uint64_t start = hopper.position();
    hopper.begin_record(start, 0);
    uint8_t header[4];
    hopper.require(header, 4, "a record header");
    const uint32_t length = (static_cast<uint32_t>(header[0]) << 8) | header[1];
    if (length < 4u) {
        throw std::runtime_error("layout probe: invalid record length");
    }
    hopper.begin_record(start, length);
    if (length - 4u > hopper.bytes_remaining()) {
        hopper.truncated("a record of " + std::to_string(length) + " bytes", start);
    }
    return {start, length - 4u, static_cast<io::parsers::GdsRecord>(header[2])};
}

// A name's earliest SNAME offset and whether a retained cell references it.
struct RefUse {
    uint64_t first_offset;
    bool referenced;
};

// Heterogeneous lookup hashes borrowed payloads without constructing strings.
struct NameHash {
    using is_transparent = void;
    size_t operator()(std::string_view name) const noexcept {
        return std::hash<std::string_view>{}(name);
    }
};

// A sum can be regrouped only while every addend and every partial sum fit
// exactly on their common binary grid. Once that proof fails, the cell's
// areas are replayed in file order with no placement or name table retained.
struct AreaBound {
    int unit_exponent = 1024;
    bool exact = true;

    void check(double sum) noexcept {
        if (sum == 0.0) return;
        const int exponent = static_cast<int>(std::bit_cast<uint64_t>(sum) >> 52) - 1023;
        exact = exact && exponent < unit_exponent + 53;
    }
    void add(double value, double sum) noexcept {
        if (value == 0.0) return;
        const uint64_t bits = std::bit_cast<uint64_t>(value);
        const uint64_t significand = (bits & ((uint64_t{1} << 52) - 1)) | (uint64_t{1} << 52);
        const int unit = static_cast<int>(bits >> 52) - 1075 + std::countr_zero(significand);
        unit_exponent = std::min(unit_exponent, unit);
        check(sum);
    }
    void merge(const AreaBound& other, double sum) noexcept {
        unit_exponent = std::min(unit_exponent, other.unit_exponent);
        exact = exact && other.exact;
        check(sum);
    }
};

struct WalkTally : LayerTally {
    AreaBound area;
};

// Cuts are immediately before an element header, with no unfinished element.
// Layer/type fields survive ENDEL and therefore travel with the cut.
struct ChunkSpan {
    size_t begin = 0, end = 0, structure_begin = 0;
    std::string_view name;
    int32_t layer = 0, type = 0;
    uint16_t geometry_type = 0;
    size_t placements = 0;
    int worker = 0;
};

struct ChunkResult {
    ProbedCell cell;
    std::vector<AreaBound> areas;
};

// Private to one walker: counters and interned names survive successive cells.
struct WalkState {
    LayoutProbe probe;
    std::unordered_map<std::string, uint32_t, NameHash, std::equal_to<>> ref_name_ordinal;
    std::vector<RefUse> ref_uses;
};

// Walk a library or one validated cell span with the same element logic.
// Cell spans accumulate into thread-private state and omit library checks.
// Specialize at the call site so serial walks retain no chunk bookkeeping,
// and the tiny cursor/bounds operations stay in the record loop.
template <typename Hopper, bool AreasOnly = false, bool Chunked = false>
[[gnu::always_inline]] inline void walk_gds(
              Hopper& hopper, const std::string& path, WalkState& state,
              ProbedCell* cell_output = nullptr, const ChunkSpan* chunk = nullptr,
              std::vector<AreaBound>* area_output = nullptr) {
    LayoutProbe& probe = state.probe;
    auto& ref_name_ordinal = state.ref_name_ordinal;

    std::vector<uint8_t> scratch;
    common::Ring centerline;
    bool saw_units = false;
    bool saw_endlib = false;
    bool in_structure = Chunked && chunk->begin != chunk->structure_begin;
    uint64_t structure_start = Chunked ? chunk->structure_begin : 0;
    std::string structure_name = Chunked ? std::string(chunk->name) : std::string{};

    // Per-element state. GDS writes an element as a run of records -- the
    // element header, then WIDTH/SNAME/COLROW/STRANS as they apply, then XY --
    // so the XY handler needs to know what it is looking at.
    enum class Element { None, Boundary, Path, Sref, Aref, Box, Text, Node };
    Element element = Element::None;
    // The element currently being walked: its LAYER and its DATATYPE or
    // TEXTTYPE arrive in separate records, so both are held until ENDEL pairs
    // them into one key.
    int32_t elem_layer = Chunked ? chunk->layer : 0;
    int32_t elem_type = Chunked ? chunk->type : 0;
    uint16_t geometry_type = Chunked ? chunk->geometry_type : 0;
    // What the element's XY will become in a layer read (see LayerTally),
    // held until ENDEL pairs the key. A path's WIDTH and PATHTYPE are read
    // for this: a zero-width path is dropped by the read, and round ends
    // change its outline.
    uint64_t elem_polygons = 0;
    uint64_t elem_points = 0;
    uint64_t elem_estimated_points = 0;
    bool elem_has_xy = false;
    int64_t path_width = 0;
    uint16_t path_type = 0;
    int64_t path_begin_extension = 0;
    int64_t path_end_extension = 0;
    // The kept shape's box, folded into its layer's tally at ENDEL.
    LayerTally elem_box;
    // THE REFERENCE'S BOX of the element (LayerTally::kx0..), by its reader's
    // own rules: the WIDTH as written (its sign sets a default extension the
    // reference halves), whether BGNEXTN / ENDEXTN were written at all (it
    // takes them for any path type), a TEXT's point.
    geometry::klayout::KBox elem_kbox;
    int64_t path_width_raw = 0;
    bool path_begin_given = false;
    bool path_end_given = false;
    int64_t text_x = 0, text_y = 0;
    using GeometryTally = std::conditional_t<Chunked, WalkTally, LayerTally>;
    CellTallies<GeometryTally> cell_layer_tallies;
    CellTallies<LabelTally> cell_label_tallies;
    bool geometry_emitted = false;
    // Geometry is emitted at each XY, using the key state at that record,
    // exactly as in the decoder. Later fields cannot relabel earlier rings.
    const auto note_geometry = [&]() {
        const uint32_t key = (static_cast<uint32_t>(elem_layer) << 16) | geometry_type;
        auto& tally = cell_layer_tallies.at(key);
        tally.polygons += elem_polygons;
        tally.points += elem_points;
        tally.estimated_points += elem_estimated_points;
        tally.cover(elem_box.x0, elem_box.y0, elem_box.x1, elem_box.y1);
        tally.cover_k(elem_kbox.x0, elem_kbox.y0, elem_kbox.x1, elem_kbox.y1);
        if (elem_box.x0 <= elem_box.x1) {
            const double width = static_cast<double>(elem_box.x1 - elem_box.x0);
            const double height = static_cast<double>(elem_box.y1 - elem_box.y0);
            // Keep the original multiply-add expression, including builds
            // that contract it. Regroup only products that are exact integers.
            tally.shape_box_area += width * height;
            if constexpr (Chunked) {
                const double area = width * height;
                tally.area.add(area, tally.shape_box_area);
                if (area >= 0x1p53) tally.area.exact = false;
            }
        }
        geometry_emitted = true;
    };
    // Each kept structure's name and the byte offset of its BGNSTR: a second
    // definition of a name is refused, naming both places. One entry per
    // structure (its name plus 8 bytes), so the cost is the cell table's.
    std::unordered_map<std::string, uint64_t> structure_offset_by_name;
    uint32_t ref_child = kInvalidRefName;
    // The reference record's own fields, held until its XY closes it --
    // exactly the per-element pattern LAYER/DATATYPE already use.
    uint16_t ref_strans = 0;
    double ref_mag = 1.0;
    double ref_angle = 0.0;
    uint16_t ref_columns = 1;
    uint16_t ref_rows = 1;
    std::vector<ProbedPlacement> places;
    if constexpr (Chunked && !AreasOnly) places.reserve(chunk->placements);
    uint64_t local_elements = 0;
    uint64_t local_vertices = 0;

    const auto finish_cell = [&](bool ended) {
        ProbedCell cell;
        cell.local_elements = local_elements;
        cell.local_vertices = local_vertices;
        cell.name = std::move(structure_name);
        cell.offset = structure_start;
        cell.size = hopper.position() - structure_start;
        cell.places = std::move(places);
        places.clear();
        // Sorted and unique so a layer read can binary-search:
        // the keys are the tallies' own, one per distinct key.
        if constexpr (Chunked) {
            auto rows = cell_layer_tallies.take_sorted();
            cell.layer_tallies.reserve(rows.size());
            area_output->reserve(rows.size());
            for (const auto& row : rows) {
                cell.layer_tallies.push_back(static_cast<const LayerTally&>(row));
                area_output->push_back(row.area);
            }
        } else {
            cell.layer_tallies = cell_layer_tallies.take_sorted();
        }
        cell.label_tallies = cell_label_tallies.take_sorted();
        cell.layer_keys = keys_of(cell.layer_tallies);
        cell.label_keys = keys_of(cell.label_tallies);
        // Dropped here rather than downstream, so that the top
        // cell analysis below never sees it. See
        // is_pcell_context_cell.
        if (!is_pcell_context_cell(cell.name)) {
            // ONE DEFINITION PER NAME. A placement names its child
            // by string, so with two structures of one name every
            // SREF/AREF of it could mean either; keeping one
            // silently would answer for a design the file may not
            // describe.
            if (cell_output == nullptr) {
                const auto first = structure_offset_by_name.emplace(
                    cell.name, cell.offset);
                if (!first.second) {
                    throw std::runtime_error(
                        "layout probe: " + path + " defines structure '" +
                        cell.name + "' twice (BGNSTR at byte offsets " +
                        std::to_string(first.first->second) + " and " +
                        std::to_string(cell.offset) +
                        "): a GDS library names each structure once");
                }
            }
            if (cell_output != nullptr) *cell_output = std::move(cell);
            else probe.cells.push_back(std::move(cell));
        } else {
            if (ended) ++probe.context_cells_dropped;
        }
    };

    while (!saw_endlib && !hopper.at_end()) {
        const auto [record_start, payload, type] = read_header(hopper);
        ++probe.records_seen;

        switch (type) {
            case io::parsers::GdsRecord::UNITS:
                probe.dbu = read_units(hopper, payload, scratch);
                saw_units = true;
                break;
            case io::parsers::GdsRecord::BGNSTR:
                in_structure = true;
                structure_start = record_start;
                structure_name.clear();
                elem_layer = elem_type = geometry_type = 0;
                places.clear();
                local_elements = 0;
                local_vertices = 0;
                hopper.skip(payload);
                break;
            case io::parsers::GdsRecord::BOUNDARY:
                element = Element::Boundary; hopper.skip(payload); break;
            case io::parsers::GdsRecord::PATH:
            case io::parsers::GdsRecord::PATH_ALT:
                element = Element::Path;
                hopper.skip(payload); break;
            case io::parsers::GdsRecord::SREF:
                element = Element::Sref; ref_child = kInvalidRefName;
                ref_strans = 0; ref_mag = 1.0; ref_angle = 0.0;
                ref_columns = 1; ref_rows = 1;
                if (in_structure &&
                    !is_pcell_context_cell(structure_name)) {
                    ++probe.sref_records;
                }
                hopper.skip(payload); break;
            case io::parsers::GdsRecord::AREF:
                element = Element::Aref; ref_child = kInvalidRefName;
                ref_strans = 0; ref_mag = 1.0; ref_angle = 0.0;
                ref_columns = 1; ref_rows = 1;
                if (in_structure &&
                    !is_pcell_context_cell(structure_name)) {
                    ++probe.aref_records;
                }
                hopper.skip(payload); break;
            case io::parsers::GdsRecord::BOX:
                element = Element::Box; hopper.skip(payload); break;
            case io::parsers::GdsRecord::TEXT:
                element = Element::Text; hopper.skip(payload); break;
            // A path's width and end style determine counts and stroke bounds: a
            // zero-width path is not a polygon to the reader, and a round
            // end is a half circle of points. The sign of WIDTH only marks it
            // absolute, as the decoder reads it.
            case io::parsers::GdsRecord::WIDTH: {
                if (payload >= 4u) {
                    const auto bytes = hopper.view(4, scratch, "WIDTH");
                    path_width_raw = io::parsers::GdsParser::read_be32(bytes.data());
                    path_width = std::llabs(static_cast<long long>(path_width_raw));
                    if (payload > 4u) hopper.skip(payload - 4u);
                } else {
                    hopper.skip(payload);
                }
                break;
            }
            case io::parsers::GdsRecord::BGNEXTN:
            case io::parsers::GdsRecord::ENDEXTN: {
                if (payload >= 4u) {
                    const auto bytes = hopper.view(4, scratch, "a path extension");
                    const int64_t value = io::parsers::GdsParser::read_be32(bytes.data());
                    if (type == io::parsers::GdsRecord::BGNEXTN) {
                        path_begin_extension = value;
                        path_begin_given = true;
                    } else {
                        path_end_extension = value;
                        path_end_given = true;
                    }
                    if (payload > 4u) hopper.skip(payload - 4u);
                } else {
                    hopper.skip(payload);
                }
                break;
            }
            case io::parsers::GdsRecord::PATHTYPE: {
                if (payload >= 2u) {
                    const auto bytes = hopper.view(2, scratch, "PATHTYPE");
                    path_type = static_cast<uint16_t>(
                        (static_cast<uint16_t>(bytes[0]) << 8) | bytes[1]);
                    if (payload > 2u) hopper.skip(payload - 2u);
                } else {
                    hopper.skip(payload);
                }
                break;
            }
            case io::parsers::GdsRecord::STRANS: {
                // The record's own flags -- bit 15 is mirror-about-x. Read
                // for the instance tables, computed with nowhere.
                if (payload >= 2u) {
                    const auto flags = hopper.view(2, scratch, "STRANS");
                    ref_strans = static_cast<uint16_t>(
                        (static_cast<uint16_t>(flags[0]) << 8) | flags[1]);
                    if (payload > 2u) hopper.skip(payload - 2u);
                } else {
                    hopper.skip(payload);
                }
                break;
            }
            case io::parsers::GdsRecord::ANGLE: {
                if (payload >= 8u) {
                    const auto bytes = hopper.view(8, scratch, "a real");
                    uint64_t raw = 0;
                    for (int i = 0; i < 8; ++i) raw = (raw << 8) | bytes[i];
                    ref_angle =
                        io::parsers::GdsParser::gds_real_to_double(raw);
                    if (payload > 8u) hopper.skip(payload - 8u);
                } else {
                    hopper.skip(payload);
                }
                break;
            }
            case io::parsers::GdsRecord::MAG: {
                // The record's magnification, kept for the instance tables.
                if (payload >= 8u) {
                    const auto bytes = hopper.view(8, scratch, "a real");
                    uint64_t raw = 0;
                    for (int i = 0; i < 8; ++i) raw = (raw << 8) | bytes[i];
                    ref_mag = io::parsers::GdsParser::gds_real_to_double(raw);
                    if (payload > 8u) hopper.skip(payload - 8u);
                } else {
                    hopper.skip(payload);
                }
                break;
            }
            case io::parsers::GdsRecord::COLROW: {
                if (payload >= 4u) {
                    const auto cr = hopper.view(4, scratch, "COLROW");
                    ref_columns = static_cast<uint16_t>(
                        (static_cast<uint16_t>(cr[0]) << 8) | cr[1]);
                    ref_rows = static_cast<uint16_t>(
                        (static_cast<uint16_t>(cr[2]) << 8) | cr[3]);
                    if (payload > 4u) hopper.skip(payload - 4u);
                } else {
                    hopper.skip(payload);
                }
                break;
            }
            // TWO BYTES EACH, and the whole reason a layer read can prune.
            // The probe was already stepping over these records by length;
            // reading them costs the same walk.
            case io::parsers::GdsRecord::LAYER: {
                if (payload >= 2u) {
                    const auto v = hopper.view(2, scratch, "a two-byte field");
                    if (element != Element::Sref && element != Element::Aref) {
                        elem_layer = (static_cast<int32_t>(v[0]) << 8) | v[1];
                    }
                    if (payload > 2u) hopper.skip(payload - 2u);
                } else {
                    hopper.skip(payload);
                }
                break;
            }
            case io::parsers::GdsRecord::DATATYPE:
            case io::parsers::GdsRecord::TEXTTYPE:
            // BOXTYPE IS A DATATYPE. A BOX carries its second number in
            // its own record, and the probe used to ignore it -- so
            // elem_type stayed unset, ENDEL never paired a key, and the
            // cell's layer index did not list the box's layer. The
            // DECODER has always handled BOXTYPE correctly; it was
            // simply never reached, because candidate_cells prunes on
            // that index. A whole class of geometry read as absent.
            case io::parsers::GdsRecord::BOXTYPE: {
                if (payload >= 2u) {
                    const auto v = hopper.view(2, scratch, "a two-byte field");
                    elem_type = (static_cast<int32_t>(v[0]) << 8) | v[1];
                    if (type != io::parsers::GdsRecord::TEXTTYPE &&
                        element != Element::Sref && element != Element::Aref) geometry_type = elem_type;
                    if (payload > 2u) hopper.skip(payload - 2u);
                } else {
                    hopper.skip(payload);
                }
                break;
            }
            case io::parsers::GdsRecord::ENDEL: {
                // Pair them here, where both are known and the element's kind
                // says which table the key belongs in. A TEXT contributes a
                // LABEL key; everything else contributes a geometry key.
                if (elem_layer >= 0 && elem_type >= 0) {
                    const uint32_t key =
                        (static_cast<uint32_t>(elem_layer) << 16) |
                        static_cast<uint32_t>(element == Element::Text ? elem_type : geometry_type);
                    // The key is listed whatever the element turns out to
                    // be, exactly as the layer index always listed it; the
                    // counts are what the read will keep of it.
                    if (element == Element::Text) {
                        auto& label = cell_label_tallies.at(key);
                        label.texts += elem_has_xy ? 1u : 0u;
                        if (elem_has_xy) label.cover_k(text_x, text_y, text_x, text_y);
                    } else if (element != Element::Sref &&
                               element != Element::Aref) {
                        if (!geometry_emitted) (void)cell_layer_tallies.at(key);
                    }
                }
                elem_box = LayerTally {};
                elem_kbox = geometry::klayout::KBox {};
                path_width_raw = 0;
                path_begin_given = false;
                path_end_given = false;
                geometry_emitted = false;
                path_begin_extension = 0;
                path_end_extension = 0;
                elem_polygons = 0;
                elem_points = 0;
                elem_estimated_points = 0;
                elem_has_xy = false;
                path_width = 0;
                path_type = 0;
                element = Element::None;
                hopper.skip(payload);
                break;
            }
            case io::parsers::GdsRecord::STRNAME:
                structure_name = read_name(hopper, payload, scratch);
                break;
            case io::parsers::GdsRecord::SNAME: {
                if constexpr (AreasOnly) { hopper.skip(payload); break; }
                // Intern once per walker, including names in dropped cells.
                // The earliest offset restores file order after scheduling.
                const std::string_view child = read_name_view(hopper, payload, scratch);
                const bool referenced = !is_pcell_context_cell(structure_name);
                auto interned = ref_name_ordinal.find(child);
                if (interned == ref_name_ordinal.end()) {
                    const auto ordinal = static_cast<uint32_t>(probe.ref_names.size());
                    interned = ref_name_ordinal.emplace(child, ordinal).first;
                    probe.ref_names.emplace_back(child);
                    state.ref_uses.push_back({record_start, referenced});
                } else {
                    RefUse& use = state.ref_uses[interned->second];
                    use.first_offset = std::min(use.first_offset, record_start);
                    use.referenced = use.referenced || referenced;
                }
                ref_child = interned->second;
                break;
            }
            case io::parsers::GdsRecord::ENDLIB:
                saw_endlib = true;
                hopper.skip(payload);
                break;
            case io::parsers::GdsRecord::ENDSTR:
                if (in_structure) {
                    finish_cell(true);
                    in_structure = false;
                }
                element = Element::None;
                hopper.skip(payload);
                break;
            case io::parsers::GdsRecord::XY: {
                // Read complete XY pairs for the maximum coordinate, counts
                // and local boxes. Boundaries stream through RingCounter;
                // paths retain one centreline for the shared stroke bounds.
                if (payload < 8u) {
                    hopper.skip(payload);
                    break;
                }
                const auto xy = hopper.view(payload, scratch, "an XY record");
                if constexpr (AreasOnly) {
                    if (element != Element::Boundary && element != Element::Box &&
                        element != Element::Path) break;
                }
                // ONE pass over the points: the widest coordinate, and for a
                // shape what the read will keep of it (RingCounter) with its
                // box -- the counts cost no second walk and no copy.
                const bool shape = element == Element::Boundary ||
                                   element == Element::Box ||
                                   element == Element::Path;
                RingCounter ring;
                centerline.clear();
                if (element == Element::Path) centerline.reserve(payload / 8u);
                int64_t widest = probe.max_abs_coord;
                int64_t first_x = 0, first_y = 0, last_x = 0, last_y = 0;
                for (uint32_t i = 0; i + 8u <= payload; i += 8u) {
                    const int64_t x =
                        io::parsers::GdsParser::read_be32(xy.data() + i);
                    const int64_t y =
                        io::parsers::GdsParser::read_be32(xy.data() + i + 4u);
                    if (i == 0) { first_x = x; first_y = y; }
                    last_x = x; last_y = y;
                    const int64_t mx = x < 0 ? -x : x;
                    const int64_t my = y < 0 ? -y : y;
                    if (mx > widest) widest = mx;
                    if (my > widest) widest = my;
                    if (shape) ring.add(x, y);
                    if (element == Element::Path) centerline.push_back({x, y});
                }
                probe.max_abs_coord = widest;
                // Geometry contributes its retained yield and enclosure;
                // placements retain their origin and lattice vectors.
                if (element != Element::Sref && element != Element::Aref) {
                    // GEOMETRY ONLY. A TEXT carries an XY and is not a
                    // shape; a NODE carries one and describes a net. The
                    // decoder draws the same line, and a count that
                    // included them would not match what a layer read
                    // returns.
                    //
                    // Vertices are counted AS WRITTEN, which includes a
                    // BOUNDARY's repeated first point. The reader strips
                    // that; the probe cannot know to without decoding,
                    // and the number is a structural size rather than a
                    // promise about the tables.
                    if (in_structure &&
                        (element == Element::Boundary ||
                         element == Element::Box ||
                         element == Element::Path)) {
                        local_elements += 1;
                        local_vertices += payload / 8u;
                    }
                    if (element == Element::Text) {
                        elem_has_xy = true;
                        text_x = first_x;
                        text_y = first_y;
                    }
                    if (element != Element::Boundary &&
                        element != Element::Box &&
                        element != Element::Path) {
                        break;
                    }
                    // WHAT THE READ WILL KEEP of this shape, by the reader's
                    // own rules and functions (cell_layer_decoder.cpp):
                    //   * a closed shape drops its repeated points and the
                    //     closing point, and is refused below three points or
                    //     at zero area -- exact;
                    //   * paths use the stroker's acceptance, including
                    //     collapsed outlines; kept outline points are estimated.
                    // The points were counted in the pass above.
                    elem_polygons = 0;
                    elem_points = 0;
                    elem_estimated_points = 0;
                    elem_box = LayerTally {};
                    elem_kbox = geometry::klayout::KBox {};
                    {
                        const uint64_t written = payload / 8u;
                        if (element == Element::Path) {
                            // the reference: an unsupported PATHTYPE is 0;
                            // types 1 and 2 default each unwritten extension
                            // to half the written width
                            const uint16_t kind = (path_type == 0u || path_type == 1u ||
                                                   path_type == 2u || path_type == 4u) ? path_type : 0u;
                            const int64_t half = (kind == 1u || kind == 2u) ? path_width_raw / 2 : 0;
                            elem_kbox = geometry::klayout::path_box(
                                centerline, path_width_raw,
                                path_begin_given ? path_begin_extension : half,
                                path_end_given ? path_end_extension : half);
                        } else {
                            // a boundary or box: three or more points once a
                            // closing point equal to the first is dropped
                            const uint64_t kept = written -
                                ((written > 1u && first_x == last_x && first_y == last_y) ? 1u : 0u);
                            if (kept >= 3u) elem_kbox = {ring.x0(), ring.y0(), ring.x1(), ring.y1()};
                        }
                    }
                    if (element == Element::Path) {
                        if (path_width > 0 && !ring.empty()) {
                            const uint64_t outline = estimated_path_outline_points(
                                ring.distinct_points(),
                                path_type == static_cast<uint16_t>(
                                                 geometry::PathType::Round));
                            elem_polygons = 1;
                            elem_points = outline;
                            elem_estimated_points = outline;
                            elem_box = gds_path_tally(centerline, path_type, path_width,
                                                      path_begin_extension, path_end_extension);
                            elem_polygons = elem_box.polygons;
                            elem_points = elem_box.points;
                            elem_estimated_points = elem_box.estimated_points;
                            if (elem_polygons == 0) elem_box = LayerTally {};
                        }
                        note_geometry();
                        break;
                    }
                    if (ring.closed_ring_kept()) {
                        elem_polygons = 1;
                        elem_points = ring.closed_ring_points();
                        elem_box.cover(ring.x0(), ring.y0(), ring.x1(), ring.y1());
                    }
                    note_geometry();
                    break;
                }
                ProbedPlacement place;
                place.child = ref_child;
                place.is_aref = element == Element::Aref;
                place.strans = ref_strans;
                place.magnification = ref_mag;
                place.angle_degrees = ref_angle;
                place.origin = common::Point {
                    io::parsers::GdsParser::read_be32(xy.data()),
                    io::parsers::GdsParser::read_be32(xy.data() + 4u)};
                if (place.is_aref && payload >= 24u) {
                    // AREF XY is origin, column-end, row-end -- int32 in the
                    // file (R9). The SPAN of two int32 values needs one more
                    // bit in the worst case, so the subtraction runs in the
                    // R2-sanctioned wider INTERMEDIATE; math never raises.
                    // The step lands back at the run's width when the row is
                    // laid down -- CoordColumn's declared promote path owns
                    // any width consequence, not this reader.
                    const int64_t ox = place.origin.x;
                    const int64_t oy = place.origin.y;
                    const int64_t cx = io::parsers::GdsParser::read_be32(
                        xy.data() + 8u);
                    const int64_t cy = io::parsers::GdsParser::read_be32(
                        xy.data() + 12u);
                    const int64_t rx = io::parsers::GdsParser::read_be32(
                        xy.data() + 16u);
                    const int64_t ry = io::parsers::GdsParser::read_be32(
                        xy.data() + 20u);
                    place.columns = ref_columns;
                    place.rows = ref_rows;
                    // Integer division with the REMAINDER deciding the
                    // rounding -- never a double. GDS guarantees the span is
                    // a whole multiple of the count, so a nonzero remainder
                    // is a file breaking its own format; counted and
                    // reported, never silent.
                    const int64_t cols = ref_columns;
                    const int64_t rows = ref_rows;
                    if (cols > 0) {
                        if ((cx - ox) % cols != 0 || (cy - oy) % cols != 0) {
                            ++probe.aref_step_remainders;
                        }
                        place.col_step = common::Point {
                            common::div_round_nearest(cx - ox, cols),
                            common::div_round_nearest(cy - oy, cols)};
                    }
                    if (rows > 0) {
                        if ((rx - ox) % rows != 0 || (ry - oy) % rows != 0) {
                            ++probe.aref_step_remainders;
                        }
                        place.row_step = common::Point {
                            common::div_round_nearest(rx - ox, rows),
                            common::div_round_nearest(ry - oy, rows)};
                    }
                }
                places.push_back(std::move(place));
                break;
            }
            default:
                // Unhandled records contribute only their skipped byte count.
                probe.payload_bytes_skipped += payload;
                hopper.skip(payload);
                break;
        }
        hopper.end_record();
    }

    if (cell_output != nullptr) {
        if constexpr (Chunked) { if (in_structure) finish_cell(false); }
        return;
    }
    if (!saw_units) {
        throw std::runtime_error("layout probe: library is missing UNITS");
    }
    // A file that stops before ENDLIB was cut, whether mid-structure or
    // between two: what is missing cannot be known, and a check over the
    // part that arrived would pass a design it never saw (KLayout refuses
    // such a file as an unexpected end of file).
    if (in_structure) {
        hopper.truncated("structure '" + structure_name + "'", structure_start);
    }
    if (!saw_endlib) {
        throw std::runtime_error(
            "layout probe: truncated GDS: " + path + " ends at offset " +
            std::to_string(hopper.position()) + " without ENDLIB");
    }
}

// Header index: structures retain file order and refer to consecutive chunks.
struct StructureSpan {
    size_t begin = 0, end = 0, first_chunk = 0, chunk_count = 0;
    std::string_view name;
    bool context = false;
};

// Element starts at which an otherwise clean record stream may be split.
[[nodiscard]] bool starts_element(io::parsers::GdsRecord type) noexcept {
    using Record = io::parsers::GdsRecord;
    switch (type) {
        case Record::BOUNDARY: case Record::PATH: case Record::PATH_ALT:
        case Record::SREF: case Record::AREF: case Record::BOX: case Record::TEXT:
            return true;
        default:
            return false;
    }
}

// These records can carry state across a structure boundary.
[[nodiscard]] bool changes_element(io::parsers::GdsRecord type) noexcept {
    using Record = io::parsers::GdsRecord;
    switch (type) {
        case Record::BOUNDARY: case Record::PATH: case Record::PATH_ALT:
        case Record::SREF: case Record::AREF: case Record::BOX: case Record::TEXT:
        case Record::WIDTH: case Record::BGNEXTN: case Record::ENDEXTN:
        case Record::PATHTYPE: case Record::STRANS: case Record::ANGLE:
        case Record::MAG: case Record::COLROW: case Record::LAYER:
        case Record::DATATYPE: case Record::TEXTTYPE: case Record::BOXTYPE:
        case Record::SNAME: case Record::XY:
            return true;
        default:
            return false;
    }
}

// Index headers, names, units and the layer/type state surviving ENDEL. Cuts
// never cross unfinished elements. Unusual orderings replay serially, keeping
// their original state and first-error precedence. Names borrow image bytes.
[[nodiscard]] bool index_structures(MemoryRecordHopper& hopper, LayoutProbe& probe,
                                    std::vector<StructureSpan>& spans,
                                    std::vector<ChunkSpan>& chunks, size_t chunk_bytes) {
    using Record = io::parsers::GdsRecord;
    std::vector<uint8_t> scratch;
    std::unordered_map<std::string_view, size_t> definitions;
    std::string_view name;
    size_t begin = 0, first_chunk = 0;
    bool in_structure = false, dirty_element = false, saw_element = false;
    bool reference = false, saw_units = false, saw_endlib = false;
    int32_t layer = 0, datatype = 0;
    uint16_t geometry_type = 0;
    ChunkSpan chunk;
    const auto end_chunk = [&](size_t end) {
        chunk.end = end;
        chunk.name = name;
        chunks.push_back(chunk);
    };
    while (!saw_endlib && !hopper.at_end()) {
        size_t start;
        Record type;
        std::span<const uint8_t> bytes;
        if (!hopper.index_record(start, type, bytes)) return false;
        const size_t payload = bytes.size();
        if (!in_structure && type != Record::BGNSTR) ++probe.records_seen;
        if (in_structure && starts_element(type) && !dirty_element &&
            start - chunk.begin >= chunk_bytes) {
            end_chunk(start);
            chunk = {static_cast<size_t>(start), 0, begin, name,
                     layer, datatype, geometry_type};
        }
        switch (type) {
            case Record::UNITS:
                if (in_structure) return false;
                {
                    MemoryRecordHopper units(bytes.data(), bytes.size(), "");
                    probe.dbu = read_units(units, payload, scratch);
                }
                saw_units = true;
                break;
            case Record::BGNSTR:
                if (in_structure) return false;
                in_structure = true;
                begin = start;
                first_chunk = chunks.size();
                name = {};
                layer = datatype = geometry_type = 0;
                reference = saw_element = false;
                chunk = {begin, 0, begin, name};
                break;
            case Record::STRNAME:
                // A late name can change context-cell semantics mid-element.
                if (!in_structure || saw_element) return false;
                {
                    const auto* first = reinterpret_cast<const char*>(bytes.data());
                    const auto* zero = static_cast<const char*>(std::memchr(first, 0, payload));
                    name = {first, zero == nullptr ? payload : static_cast<size_t>(zero - first)};
                }
                break;
            case Record::ENDSTR: {
                if (!in_structure || dirty_element) return false;
                const bool context = name == "$$$CONTEXT_INFO$$$";
                if (!context && !definitions.emplace(name, begin).second) return false;
                end_chunk(hopper.position());
                spans.push_back({begin, static_cast<size_t>(hopper.position()),
                                 first_chunk, chunks.size() - first_chunk, name, context});
                in_structure = false;
                break;
            }
            case Record::ENDLIB:
                if (in_structure) return false;
                saw_endlib = true;
                break;
            case Record::ENDEL:
                if (!in_structure) return false;
                dirty_element = reference = false;
                break;
            default: {
                if (changes_element(type)) {
                    if (!in_structure) return false;
                    dirty_element = saw_element = true;
                } else if (!in_structure) {
                    probe.payload_bytes_skipped += payload;
                }
                if (starts_element(type)) reference = type == Record::SREF || type == Record::AREF;
                if (type == Record::XY && reference && payload >= 8u) ++chunk.placements;
                if (payload >= 2u && (type == Record::LAYER || type == Record::DATATYPE ||
                    type == Record::TEXTTYPE || type == Record::BOXTYPE)) {
                    const uint16_t value = (uint16_t{bytes[0]} << 8) | bytes[1];
                    if (type == Record::LAYER) {
                        if (!reference) layer = value;
                    } else {
                        datatype = value;
                        if (type != Record::TEXTTYPE && !reference) geometry_type = value;
                    }
                }
                break;
            }
        }
    }
    return saw_units && saw_endlib && !in_structure;
}

// Each worker owns its name table, counters and exception. Only its assigned
// chunks are written; joining the threads publishes every result to the merge.
struct CellWorker {
    WalkState state;
    std::exception_ptr error;
    size_t failed_cell = SIZE_MAX;
    std::vector<uint32_t> global_names;
};

// Join even if creating a later thread fails; workers borrow stack-owned state.
struct ThreadJoiner {
    std::vector<std::thread> threads;
    ~ThreadJoiner() {
        for (auto& thread : threads) if (thread.joinable()) thread.join();
    }
};

// Run largest chunks first, then merge each cell's chunks in file order.
void walk_cells(const uint8_t* data, const std::string& path, int threads,
                const std::vector<StructureSpan>& spans, std::vector<ChunkSpan>& chunks,
                WalkState& state) {
    threads = static_cast<int>(std::min(static_cast<size_t>(threads), chunks.size()));
    std::vector<size_t> order(chunks.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const size_t a_size = chunks[a].end - chunks[a].begin;
        const size_t b_size = chunks[b].end - chunks[b].begin;
        return a_size != b_size ? a_size > b_size : a < b;
    });
    std::vector<CellWorker> workers(threads);
    std::vector<ChunkResult> parts(chunks.size());
    std::atomic<size_t> next{0};
    const auto run = [&](int worker_id) {
        CellWorker& worker = workers[worker_id];
        for (;;) {
            const size_t job = next.fetch_add(1, std::memory_order_relaxed);
            if (job >= order.size()) break;
            const size_t index = order[job];
            ChunkSpan& chunk = chunks[index];
            chunk.worker = worker_id;
            try {
                MemoryRecordHopper hopper(data, chunk.end, path, chunk.begin);
                walk_gds<MemoryRecordHopper, false, true>(hopper, path, worker.state, &parts[index].cell,
                         &chunk, &parts[index].areas);
            } catch (...) {
                worker.failed_cell = index;
                worker.error = std::current_exception();
                break; // Never reuse a partially updated intern table.
            }
        }
    };
    {
        ThreadJoiner pool;
        pool.threads.reserve(threads - 1);
        for (int i = 1; i < threads; ++i) pool.threads.emplace_back(run, i);
        run(0);
    }
    const CellWorker* failed = nullptr;
    for (const auto& worker : workers) {
        if (worker.error && (failed == nullptr || worker.failed_cell < failed->failed_cell)) {
            failed = &worker;
        }
    }
    if (failed != nullptr) std::rethrow_exception(failed->error);

    // One entry per distinct name per thread, including names occurring only
    // in context cells or incomplete references. Offsets restore intern order.
    struct NameUse {
        uint64_t offset;
        size_t worker;
        uint32_t local;
    };
    std::vector<NameUse> names;
    LayoutProbe& probe = state.probe;
    for (size_t w = 0; w < workers.size(); ++w) {
        CellWorker& worker = workers[w];
        const LayoutProbe& part = worker.state.probe;
        probe.records_seen += part.records_seen;
        probe.payload_bytes_skipped += part.payload_bytes_skipped;
        probe.sref_records += part.sref_records;
        probe.aref_records += part.aref_records;
        probe.aref_step_remainders += part.aref_step_remainders;
        probe.context_cells_dropped += part.context_cells_dropped;
        probe.max_abs_coord = std::max(probe.max_abs_coord, part.max_abs_coord);
        worker.global_names.resize(part.ref_names.size());
        for (size_t n = 0; n < part.ref_names.size(); ++n) {
            names.push_back({worker.state.ref_uses[n].first_offset, w,
                             static_cast<uint32_t>(n)});
        }
    }
    std::sort(names.begin(), names.end(), [](const NameUse& a, const NameUse& b) {
        return a.offset < b.offset;
    });
    for (const NameUse& entry : names) {
        CellWorker& worker = workers[entry.worker];
        std::string& name = worker.state.probe.ref_names[entry.local];
        const RefUse use = worker.state.ref_uses[entry.local];
        const auto interned = state.ref_name_ordinal.emplace(
            name, static_cast<uint32_t>(probe.ref_names.size()));
        if (interned.second) {
            probe.ref_names.push_back(std::move(name));
            state.ref_uses.push_back(use);
        } else {
            auto& referenced = state.ref_uses[interned.first->second].referenced;
            referenced = referenced || use.referenced;
        }
        worker.global_names[entry.local] = interned.first->second;
    }
    probe.cells.reserve(spans.size());
    for (const auto& span : spans) {
        if (span.context) continue;
        const size_t after = span.first_chunk + span.chunk_count;
        ProbedCell cell;
        cell.name = span.name;
        cell.offset = span.begin;
        // The original walk ends the public span at the ENDSTR header, even
        // when that record has a nonempty payload. Keep the last chunk's size.
        cell.size = parts[after - 1].cell.size;
        size_t places = 0;
        for (size_t i = span.first_chunk; i < after; ++i) places += parts[i].cell.places.size();
        if (span.chunk_count > 1) cell.places.reserve(places);
        CellTallies<WalkTally> layers;
        CellTallies<LabelTally> labels;
        for (size_t i = span.first_chunk; i < after; ++i) {
            auto& part = parts[i];
            const auto& ordinals = workers[chunks[i].worker].global_names;
            for (auto& place : part.cell.places) {
                if (place.child != kInvalidRefName) place.child = ordinals[place.child];
            }
            if (span.chunk_count == 1) cell.places = std::move(part.cell.places);
            else cell.places.insert(cell.places.end(), part.cell.places.begin(), part.cell.places.end());
            cell.local_elements += part.cell.local_elements;
            cell.local_vertices += part.cell.local_vertices;
            for (size_t k = 0; k < part.cell.layer_tallies.size(); ++k) {
                const LayerTally& row = part.cell.layer_tallies[k];
                WalkTally& total = layers.at(row.key);
                total.polygons += row.polygons;
                total.points += row.points;
                total.estimated_points += row.estimated_points;
                total.cover(row.x0, row.y0, row.x1, row.y1);
                total.cover_k(row.kx0, row.ky0, row.kx1, row.ky1);
                total.shape_box_area += row.shape_box_area;
                total.area.merge(part.areas[k], total.shape_box_area);
            }
            for (const auto& row : part.cell.label_tallies) {
                auto& label = labels.at(row.key);
                label.texts += row.texts;
                label.cover_k(row.kx0, row.ky0, row.kx1, row.ky1);
            }
            part = {}; // Release consumed placements before the next cell is merged.
        }
        auto rows = layers.take_sorted();
        bool exact_areas = true;
        cell.layer_tallies.reserve(rows.size());
        for (const auto& row : rows) {
            cell.layer_tallies.push_back(static_cast<const LayerTally&>(row));
            exact_areas = exact_areas && row.area.exact;
        }
        if (!exact_areas && span.chunk_count > 1) {
            // Floating addition is not associative. A partial-sum merge alone
            // cannot promise equality. Replay just this cell's geometry in
            // original order, with O(keys + one path) scratch and no placements.
            WalkState replay;
            ProbedCell areas;
            MemoryRecordHopper hopper(data, span.end, path, span.begin);
            walk_gds<MemoryRecordHopper, true>(hopper, path, replay, &areas);
            for (size_t k = 0; k < cell.layer_tallies.size(); ++k) {
                cell.layer_tallies[k].shape_box_area = areas.layer_tallies[k].shape_box_area;
            }
        }
        cell.label_tallies = labels.take_sorted();
        cell.layer_keys = keys_of(cell.layer_tallies);
        cell.label_keys = keys_of(cell.label_tallies);
        probe.cells.push_back(std::move(cell));
    }
}

// Mark top cells after all SNAME records, including incomplete references.
// O(cells) expected time and no additional name storage.
void finish_probe(WalkState& state, const std::string& path) {
    LayoutProbe& probe = state.probe;
    for (auto& cell : probe.cells) {
        const auto found = state.ref_name_ordinal.find(cell.name);
        cell.referenced = found != state.ref_name_ordinal.end() &&
                          state.ref_uses[found->second].referenced;
    }

    // Top cells are the unreferenced ones -- set membership over what the
    // pass already collected. The probe POPULATES; it does not compose.
    probe.top_cells.clear();
    for (size_t i = 0; i < probe.cells.size(); ++i) {
        if (!probe.cells[i].referenced) probe.top_cells.push_back(i);
    }

    log::info("probed " + path + ": " + log::count(probe.cells.size()) +
              " cells, " + log::count(probe.records_seen) + " records, " +
              log::count(probe.payload_bytes_skipped) +
              " payload bytes skipped, dbu " + std::to_string(probe.dbu) +
              ", widest |coord| " + log::count(
                  static_cast<uint64_t>(probe.max_abs_coord)));
}

} // namespace

// Probe a plain or compressed stream; truncations identify the record start.
LayoutProbe probe_gds(const std::string& path) {
    RecordHopper hopper(path);
    WalkState state;
    walk_gds(hopper, path, state);
    finish_probe(state, path);
    return std::move(state.probe);
}

// Probe borrowed bytes with the same record-start diagnostics as streaming.
LayoutProbe probe_gds_bytes(const uint8_t* data, size_t size, const std::string& path,
                            int threads) {
    if (threads <= 0) {
#ifdef _OPENMP
        threads = omp_get_max_threads();
#else
        threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
#endif
    }
    // Approximately four chunks per requested worker, but never below 1 MiB.
    // Do not pay for indexing when there is less than one minimum chunk per
    // worker. Division avoids overflow for arbitrarily large thread requests.
    constexpr size_t minimum_chunk = size_t{1} << 20;
    const size_t chunk_bytes = std::max(minimum_chunk, size / static_cast<size_t>(threads) / 4);
    if (threads > 1 && size / chunk_bytes >= static_cast<size_t>(threads)) {
        WalkState state;
        std::vector<StructureSpan> spans;
        std::vector<ChunkSpan> chunks;
        MemoryRecordHopper index(data, size, path);
        bool independent = false;
        try {
            independent = index_structures(index, state.probe, spans, chunks, chunk_bytes);
        } catch (const std::runtime_error&) {
            // Replay malformed inputs serially to preserve the earliest error,
            // including a duplicate definition preceding a later truncation.
        }
        if (independent && chunks.size() > 1) {
            walk_cells(data, path, threads, spans, chunks, state);
            finish_probe(state, path);
            return std::move(state.probe);
        }
    }
    MemoryRecordHopper hopper(data, size, path);
    WalkState state;
    walk_gds(hopper, path, state);
    finish_probe(state, path);
    return std::move(state.probe);
}



} // namespace davinci::io
