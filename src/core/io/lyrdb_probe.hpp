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
#include <string>
#include <string_view>
#include <vector>

// A .lyrdb PROBE, on the same principle as the GDS and OASIS probes: find out
// WHERE everything is without bringing any of it into memory.
//
// The report is not mapped. It is streamed through a fixed window, and what
// survives the pass is a span per marker -- offset, length, cell, category --
// so a 4.1 GB report leaves about 20 bytes per marker behind and nothing
// else. Mapping it instead put 4.56 GB of file pages in the process's
// resident set, which is memory the machine cannot use for anything else
// while the run holds it.
//
// The second pass then SEEKS. Markers are grouped by cell and read back in
// runs, which is cheap because davinci's writer emits items grouped by
// category and then by cell, so a cell's markers on one layer are already
// contiguous in the file.
namespace davinci::io {

// One marker, as a place in the file rather than as geometry.
struct LyrdbSpan {
    uint32_t cell = 0;        // index into the probe's cell name table
    uint32_t category = 0;    // index into the probe's category table
    uint64_t offset = 0;      // start of the <value> body
    uint32_t length = 0;
};

struct LyrdbProbe {
    std::vector<std::string> categories;   // in declaration order
    std::vector<std::string> cells;        // in first-seen order
    std::vector<LyrdbSpan> spans;
    uint64_t items = 0;
    uint64_t unparsed_values = 0;
    // Values that are NOT geometry -- `text: '...'`, `float: ...` -- the
    // measurements a density marker carries beside its window. Not
    // markers, so not spans: counted here and otherwise skipped.
    uint64_t skipped_values = 0;
    uint64_t bytes_read = 0;
};

// Stream a report and record where its markers are.
//
// `jobs` workers each take a byte range and stream it through their own
// window; a range boundary is advisory, since a worker starts at the first
// item at or after its offset and stops at the first one at or after the
// next, so every item is seen exactly once however the bytes fall.
//
// Cell and category names are interned per worker and merged afterwards, so
// the hot loop takes no lock. The merge preserves FILE ORDER, so the same
// report probed with any number of workers yields the same spans in the same
// sequence (R6).
[[nodiscard]] LyrdbProbe probe_lyrdb(const std::string& path, unsigned jobs);

// Read a run of the file back. Used by the second pass to fetch the spans of
// one cell without mapping anything.
class LyrdbReader {
public:
    explicit LyrdbReader(const std::string& path);
    ~LyrdbReader();

    LyrdbReader(const LyrdbReader&) = delete;
    LyrdbReader& operator=(const LyrdbReader&) = delete;

    // Fill the internal window with [offset, offset+length) and return it.
    // The view is valid until the next call.
    [[nodiscard]] std::string_view read(uint64_t offset, size_t length);

private:
    int m_fd = -1;
    std::string m_path;
    std::vector<char> m_window;
};

} // namespace davinci::io
