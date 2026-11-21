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
#include <span>
#include <string>
#include <vector>

// PROBING an OASIS file: what an open must answer -- the unit, the cell names,
// where each cell lives -- read without decoding geometry.
//
// WHY THIS IS NOT THE GDS PROBE
//
// A GDS record is length-prefixed, so that probe hops header to header and
// skips payloads without decoding them. An OASIS record is NOT: where a record
// ends is a function of its own grammar, so the position of record N+1 is only
// known once record N has been decoded. The walk is therefore DYNAMIC, and
// inherently single-threaded -- no thread but the first knows where a record
// boundary is.
//
// That is affordable because the step is cheap and two things are skipped
// WITHOUT being decoded at all:
//
//   * strings -- length-prefixed, so seek past the bytes
//   * CBLOCK  -- carries its own compressed byte count, so a walk that does
//                not need what is inside seeks the whole block
//
// The second is the one that matters. In a 15 MB flat caravel, 35 CBLOCKs
// cover 15,205,559 of 15,206,174 bytes: essentially the entire file is 35
// seeks. Measured against the eager index this replaces -- 419 MB resident
// and 0.89 s to open -- the walk reads ~2 MB and the name tables cost a few
// hundred KB more.
//
// WHERE THE CELLS COME FROM
//
// Both routes are taken and they check each other:
//   * the record walk finds every CELL record's byte offset directly;
//   * the CELLNAME table gives the names, and carries each cell's offset again
//     as an S_CELL_OFFSET property when the writer emitted one.
// The names are needed regardless -- a CELL record cites a reference number,
// not a name -- so the table is not optional. S_CELL_OFFSET is a cross-check,
// NOT a dependency: the walk supplies offsets on its own, so a file without
// that property probes exactly the same way.
//
// Verified against 1,867 real files (1,700 photonics + 167 gf180mcu) by the
// prototype this mirrors.

namespace davinci::io {

struct ProbedOasisCell {
    std::string name;
    uint64_t offset = 0;   // byte offset of the CELL record
    uint64_t size = 0;     // bytes to the next cell (or to END)
    // The CELLNAME reference number this cell cites, or UINT64_MAX when the
    // CELL record spelled its name inline. A PLACEMENT names its child by this
    // number, so resolving one to a name needs it kept.
    uint64_t reference = UINT64_MAX;
    // True when `name` is a synthetic "cell_<reference>" rather than a name
    // the file actually states -- the CELLNAME table was absent, or sat
    // somewhere this pass does not read. The geometry index inflates
    // everything and usually does resolve it, so the database can adopt that
    // name instead of carrying a placeholder into every report.
    bool name_is_fallback = false;
};

// A CBLOCK, located by the same walk that finds the cells -- the walk has to
// read the header to know how far to jump, so recording it is free.
//
// The payload is a raw DEFLATE stream: seek to `payload`, read `comp` bytes,
// inflate to `uncomp`. That is the whole recipe, and it is what makes a
// PARALLEL second pass possible: every block is independent of every other.
//
// `cell` is the index into `cells` that owns the block, or -1 for the blocks
// that precede the first CELL record -- those hold the name tables.
//
// `continuation` marks a block whose cell already owned one. OASIS modal
// variables carry across a block boundary, so such a block cannot be decoded
// entirely on its own; it needs the modal state its predecessor ended with.
// Flagging it here means the second pass never has to work it out.
struct ProbedCblock {
    int64_t cell = -1;
    uint64_t record = 0;    // byte offset of the CBLOCK record itself
    uint64_t payload = 0;   // byte offset of the deflate stream
    uint64_t comp = 0;      // compressed bytes
    uint64_t uncomp = 0;    // bytes it inflates to
    bool continuation = false;
};

struct OasisProbe {
    int64_t dbu = 1;
    std::string top_cell;              // from S_TOP_CELL, empty when absent
    std::vector<ProbedOasisCell> cells;
    std::vector<ProbedCblock> blocks;
    uint64_t end_offset = 0;
    uint64_t bytes_read = 0;           // what the probe actually pulled
    uint64_t cblocks_skipped = 0;
    uint64_t cblock_bytes_skipped = 0;
    bool cell_offsets_from_property = false;   // did S_CELL_OFFSET agree?
};

// Probe a file through buffered streams, preserving the streaming read/seek
// contract. Returns cell spans, names and the unit without decoding geometry.
[[nodiscard]] OasisProbe probe_oasis(const std::string& path);

// Probe already expanded OASIS bytes; source_name is used only in diagnostics.
// The caller keeps bytes alive for this call. Uses the same grammar and CBLOCK
// handling as the file probe, with O(1) byte-source storage and no image copy.
[[nodiscard]] OasisProbe probe_oasis_bytes(
    std::span<const uint8_t> bytes, const std::string& source_name = "<memory>");

} // namespace davinci::io
