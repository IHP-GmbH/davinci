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

#include "io/lyrdb_probe.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace davinci::io {

namespace {

constexpr size_t kWindow = 1u << 20;        // 1 MiB streaming window
constexpr size_t kMaxItem = 64u << 20;      // a single item this big is a bug

[[nodiscard]] int open_report(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("lyrdb probe: cannot open " + path + ": " +
                                 std::strerror(errno));
    }
    return fd;
}

[[nodiscard]] uint64_t file_size(int fd, const std::string& path) {
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        throw std::runtime_error("lyrdb probe: cannot stat " + path + ": " +
                                 std::strerror(errno));
    }
    return static_cast<uint64_t>(st.st_size);
}

size_t read_at(int fd, uint64_t offset, char* into, size_t want) {
    size_t got = 0;
    while (got < want) {
        const ssize_t n = ::pread(fd, into + got, want - got,
                                  static_cast<off_t>(offset + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("lyrdb probe: read failed: ") +
                                     std::strerror(errno));
        }
        if (n == 0) break;
        got += static_cast<size_t>(n);
    }
    return got;
}

// STREAMS ITEMS THROUGH A FIXED WINDOW.
//
// The window slides: consumed bytes are dropped, an item that straddles the
// far edge pulls more in, and the buffer only grows if a single item does not
// fit -- which for a report of polygons means a marker with tens of thousands
// of vertices, not the common case.
class ItemStream {
public:
    ItemStream(int fd, uint64_t begin, uint64_t limit, uint64_t file_end)
        : m_fd(fd), m_window_offset(begin), m_next(begin), m_limit(limit),
          m_file_end(file_end) {
        // m_window_offset IS THE FILE OFFSET OF buffer[0] and therefore
        // starts at this worker's range, not at zero. Leaving it zero made
        // every span a worker recorded short by its own range base, which
        // read back as the wrong bytes -- and only for workers after the
        // first, so it looked like a parse bug rather than an addressing one.
        m_buffer.resize(kWindow);
    }

    // Hands back the body of the next <item>...</item> and where it started.
    [[nodiscard]] bool next(std::string_view& item, uint64_t& item_offset) {
        while (true) {
            std::string_view window(m_buffer.data() + m_begin,
                                    m_end - m_begin);
            const size_t open = window.find("<item>");
            if (open != std::string_view::npos) {
                const uint64_t at = m_window_offset + m_begin + open;
                if (at >= m_limit) return false;
                const size_t close = window.find("</item>", open);
                if (close != std::string_view::npos) {
                    m_begin += close + 7u;
                    item = std::string_view(window.data() + open,
                                            close + 7u - open);
                    item_offset = at;
                    m_bytes += item.size();
                    return true;
                }
                // The item runs past the window: keep it and pull more in.
                m_begin += open;
            } else if (m_end > m_begin + 8u) {
                // No item here; keep the last few bytes in case a tag
                // straddles the edge.
                m_begin = m_end - 8u;
            }
            if (!refill()) return false;
        }
    }

    [[nodiscard]] uint64_t bytes() const noexcept { return m_bytes; }

private:
    [[nodiscard]] bool refill() {
        // Slide what is unconsumed to the front.
        const size_t keep = m_end - m_begin;
        if (keep > 0 && m_begin > 0) {
            std::memmove(m_buffer.data(), m_buffer.data() + m_begin, keep);
        }
        m_window_offset += m_begin;
        m_begin = 0;
        m_end = keep;

        if (m_end == m_buffer.size()) {
            if (m_buffer.size() >= kMaxItem) {
                throw std::runtime_error(
                    "lyrdb probe: a single <item> exceeds " +
                    std::to_string(kMaxItem) + " bytes -- the report is not "
                    "what this reader expects");
            }
            m_buffer.resize(m_buffer.size() * 2u);
        }
        if (m_next >= m_file_end) return false;
        const size_t want = std::min<uint64_t>(m_buffer.size() - m_end,
                                               m_file_end - m_next);
        const size_t got = read_at(m_fd, m_next, m_buffer.data() + m_end, want);
        if (got == 0) return false;
        m_next += got;
        m_end += got;
        return true;
    }

    int m_fd;
    std::vector<char> m_buffer;
    size_t m_begin = 0;          // cursor within the buffer
    size_t m_end = 0;            // valid bytes in the buffer
    uint64_t m_window_offset = 0;  // file offset of buffer[0]; see the ctor
    uint64_t m_next = 0;         // next file offset to read
    uint64_t m_limit = 0;        // stop at the first item at or after this
    uint64_t m_file_end = 0;
    uint64_t m_bytes = 0;
};

// THE INVERSE OF THE WRITER'S ESCAPE, and it is not optional.
//
// lyrdb_dump escapes exactly five metacharacters -- & < > " ' -- so a cell
// genuinely named `ebeam_competition_splitter_<your_edX_username>` is stored
// as `...&lt;your_edX_username&gt;`. Reading that back without unescaping
// looks the name up in the layout as the escaped text, does not find it, and
// reports the report and the layout as different designs. Three subjects of
// the corpus are named that way and all three failed exactly so.
//
// The common case is a name with nothing to unescape, so the scan returns
// the input untouched unless it actually sees an '&'.
[[nodiscard]] std::string xml_unescape(std::string_view text) {
    if (text.find('&') == std::string_view::npos) return std::string(text);
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        if (text[i] != '&') { out.push_back(text[i++]); continue; }
        const size_t semi = text.find(';', i);
        if (semi == std::string_view::npos || semi - i > 10u) {
            out.push_back(text[i++]);
            continue;
        }
        const std::string_view entity = text.substr(i, semi - i + 1);
        if (entity == "&amp;")       out.push_back('&');
        else if (entity == "&lt;")   out.push_back('<');
        else if (entity == "&gt;")   out.push_back('>');
        else if (entity == "&quot;") out.push_back('"');
        else if (entity == "&apos;") out.push_back('\'');
        else {
            // Not one this writer produces. Left EXACTLY as written rather
            // than guessed at: a name that round-trips wrong is worse than a
            // name that does not round-trip.
            out.append(entity);
        }
        i = semi + 1;
    }
    return out;
}

[[nodiscard]] std::string_view tag_value(std::string_view text, size_t& cursor,
                                         std::string_view open,
                                         std::string_view close) {
    const size_t begin = text.find(open, cursor);
    if (begin == std::string_view::npos) return {};
    const size_t value_begin = begin + open.size();
    const size_t end = text.find(close, value_begin);
    if (end == std::string_view::npos) return {};
    cursor = end + close.size();
    return text.substr(value_begin, end - value_begin);
}

struct WorkerResult {
    std::vector<std::string> cells;
    std::unordered_map<std::string, uint32_t> cell_index;
    std::vector<LyrdbSpan> spans;      // cell/category are WORKER-LOCAL ids
    std::vector<std::string> categories;
    std::unordered_map<std::string, uint32_t> category_index;
    uint64_t items = 0;
    uint64_t skipped = 0;
    uint64_t bytes = 0;
};

// ONLY GEOMETRY BECOMES A SPAN. The format's value kinds that describe a
// shape -- polygon, edge, edge pair, box, path -- are what the second pass
// parses; a `text:` or `float:` value is what a marker SAYS about itself
// (a density window's ratio, an antenna ratio) and is not a marker. Those
// are counted and passed over, never an error: the reference writes them
// and so, since 2026-09-16, does this engine.
[[nodiscard]] bool is_geometry_value(std::string_view value) noexcept {
    constexpr std::string_view kinds[] = {
        "polygon:", "edge:", "edge-pair:", "box:", "path:"};
    for (const std::string_view kind : kinds) {
        if (value.size() >= kind.size() &&
            value.compare(0, kind.size(), kind) == 0) {
            return true;
        }
    }
    return false;
}

} // namespace

LyrdbProbe probe_lyrdb(const std::string& path, unsigned jobs) {
    const int fd = open_report(path);
    struct Closer { int fd; ~Closer() { if (fd >= 0) ::close(fd); } } closer {fd};

    const uint64_t size = file_size(fd, path);
    if (jobs == 0) jobs = 1;

    // Find where the items begin, so the header is not sliced across workers.
    //
    // SCANNED, NOT SAMPLED. This used to read a fixed 8 MiB prefix, which
    // silently made a report look empty whenever its header was bigger than
    // that -- and the header is the <cells> block, whose size follows the CELL
    // COUNT, not the marker count. A 111,135-cell photonics subject puts its
    // first <item> at 22.9 MiB, so all 675,634 markers were dropped and the
    // subject converted to nothing. The failure mode is silent by
    // construction: an empty result reads as "this layer had no violations".
    //
    // So the header is streamed through a bounded window instead. Cost is one
    // pass over the header alone, memory is the window, and there is no size
    // above which it stops being correct.
    uint64_t items_begin = size;
    {
        constexpr std::string_view kOpen = "<item>";
        std::vector<char> head(kWindow);
        // Chunks overlap by five bytes so a tag split across the boundary is
        // still found whole.
        const size_t overlap = kOpen.size() - 1u;
        uint64_t at = 0;
        while (at < size) {
            const size_t got = read_at(fd, at, head.data(), head.size());
            if (got == 0) break;
            const size_t found = std::string_view(head.data(), got).find(kOpen);
            if (found != std::string_view::npos) {
                items_begin = at + found;
                break;
            }
            if (got < head.size()) break;              // reached the end
            at += got - overlap;
        }
    }
    if (items_begin >= size) {
        LyrdbProbe empty;
        empty.bytes_read = 0;
        return empty;
    }

    std::vector<WorkerResult> results(jobs);
    const uint64_t span = size - items_begin;
    std::vector<std::thread> workers;
    workers.reserve(jobs);
    for (unsigned w = 0; w < jobs; ++w) {
        const uint64_t begin = items_begin + (span * w) / jobs;
        const uint64_t limit = (w + 1u == jobs)
                                   ? size
                                   : items_begin + (span * (w + 1u)) / jobs;
        workers.emplace_back([&, w, begin, limit] {
            WorkerResult& out = results[w];
            ItemStream stream(fd, begin, limit, size);
            std::string_view item;
            uint64_t item_offset = 0;
            while (stream.next(item, item_offset)) {
                size_t cursor = 0;
                const std::string_view category =
                    tag_value(item, cursor, "<category>", "</category>");
                const std::string_view cell =
                    tag_value(item, cursor, "<cell>", "</cell>");
                if (category.empty() || cell.empty()) continue;

                uint32_t category_id;
                {
                    const std::string key = xml_unescape(category);
                    auto it = out.category_index.find(key);
                    if (it == out.category_index.end()) {
                        category_id = static_cast<uint32_t>(out.categories.size());
                        out.categories.push_back(key);
                        out.category_index.emplace(key, category_id);
                    } else {
                        category_id = it->second;
                    }
                }
                uint32_t cell_id;
                {
                    const std::string key = xml_unescape(cell);
                    auto it = out.cell_index.find(key);
                    if (it == out.cell_index.end()) {
                        cell_id = static_cast<uint32_t>(out.cells.size());
                        out.cells.push_back(key);
                        out.cell_index.emplace(key, cell_id);
                    } else {
                        cell_id = it->second;
                    }
                }

                while (true) {
                    const std::string_view value =
                        tag_value(item, cursor, "<value>", "</value>");
                    if (value.empty()) break;
                    if (!is_geometry_value(value)) {
                        ++out.skipped;
                        continue;
                    }
                    LyrdbSpan record {};
                    record.cell = cell_id;
                    record.category = category_id;
                    record.offset = item_offset +
                        static_cast<uint64_t>(value.data() - item.data());
                    record.length = static_cast<uint32_t>(value.size());
                    out.spans.push_back(record);
                }
                ++out.items;
            }
            out.bytes = stream.bytes();
        });
    }
    for (auto& worker : workers) worker.join();

    // MERGE IN WORKER ORDER, which is file order, so the result does not
    // depend on how many workers ran.
    LyrdbProbe probe;
    std::unordered_map<std::string, uint32_t> cell_index, category_index;
    size_t total = 0;
    for (const WorkerResult& result : results) total += result.spans.size();
    probe.spans.reserve(total);

    for (WorkerResult& result : results) {
        std::vector<uint32_t> cell_map(result.cells.size());
        for (size_t i = 0; i < result.cells.size(); ++i) {
            auto [it, inserted] = cell_index.emplace(
                result.cells[i], static_cast<uint32_t>(probe.cells.size()));
            if (inserted) probe.cells.push_back(result.cells[i]);
            cell_map[i] = it->second;
        }
        std::vector<uint32_t> category_map(result.categories.size());
        for (size_t i = 0; i < result.categories.size(); ++i) {
            auto [it, inserted] = category_index.emplace(
                result.categories[i],
                static_cast<uint32_t>(probe.categories.size()));
            if (inserted) probe.categories.push_back(result.categories[i]);
            category_map[i] = it->second;
        }
        for (LyrdbSpan record : result.spans) {
            record.cell = cell_map[record.cell];
            record.category = category_map[record.category];
            probe.spans.push_back(record);
        }
        probe.items += result.items;
        probe.skipped_values += result.skipped;
        probe.bytes_read += result.bytes;
        // RELEASE THE WORKER'S COPY NOW. Holding all of them until the loop
        // ends means the spans exist twice at once, which on the largest
        // subject in the corpus was the difference between 1.3 GB of heap
        // and 0.8 -- and the peak is what decides how many of these can run
        // side by side.
        std::vector<LyrdbSpan>().swap(result.spans);
    }
    return probe;
}

LyrdbReader::LyrdbReader(const std::string& path)
    : m_fd(open_report(path)), m_path(path) {}

LyrdbReader::~LyrdbReader() {
    if (m_fd >= 0) ::close(m_fd);
}

std::string_view LyrdbReader::read(uint64_t offset, size_t length) {
    if (m_window.size() < length) m_window.resize(length);
    const size_t got = read_at(m_fd, offset, m_window.data(), length);
    return std::string_view(m_window.data(), got);
}

} // namespace davinci::io
