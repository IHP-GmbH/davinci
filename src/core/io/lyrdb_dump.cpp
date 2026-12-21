/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "io/report_dispatch.hpp"
#include "io/lyrdb_format_probe.hpp"

#include "common/log.hpp"
#include "common/region_failure.hpp"
#include "common/settings.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <limits>
#include <memory>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace davinci::io {

namespace {

using detail::append_micron;

struct FileCloser {
    void operator()(std::FILE* fp) const noexcept { if (fp) std::fclose(fp); }
};

// What each byte escapes to, or nullptr for the 251 that do not escape.
//
// A table rather than a switch because the switch was asked once per
// CHARACTER and answered "nothing to do" almost every time: cell names,
// category names and layer names are plain identifiers. The table turns that
// question into one indexed load, and lets the copy happen in runs.
struct XmlEscapes {
    std::array<const char*, 256> of {};
    constexpr XmlEscapes() {
        of[static_cast<unsigned char>('&')]  = "&amp;";
        of[static_cast<unsigned char>('<')]  = "&lt;";
        of[static_cast<unsigned char>('>')]  = "&gt;";
        of[static_cast<unsigned char>('"')]  = "&quot;";
        of[static_cast<unsigned char>('\'')] = "&apos;";
    }
};
constexpr XmlEscapes kXmlEscapes {};

// Append `text` with the five XML metacharacters replaced.
//
// COPIES IN RUNS. This used to push_back every character one at a time, which
// is a capacity check and a length update per byte for a string that usually
// contains nothing to escape at all. Now the only thing done per byte is a
// table lookup, and the bytes between two escapes -- normally the whole
// string -- move in a single append.
void xml_escape_into(std::string& out, std::string_view text) {
    size_t run = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        const char* const escaped =
            kXmlEscapes.of[static_cast<unsigned char>(text[i])];
        if (escaped == nullptr) continue;
        out.append(text.data() + run, i - run);
        out += escaped;
        run = i + 1;
    }
    out.append(text.data() + run, text.size() - run);
}

// A TEXT VALUE'S BODY AS KLAYOUT'S WRITER SPELLS IT, byte for byte --
// measured on the 0.30.9 wheel (2026-09-16), every byte from 1 to 0xff.
// Backslash and quote take a backslash; tab, newline and return take
// their letter; every other byte below 0x20, 0x7f and every byte from
// 0x80 up is written as three octal digits -- so a non-ASCII character is
// one escape per UTF-8 byte, not per character; and `&`, `<`, `>` become
// their XML entities, which is the XML writer's own layer on top. `"` is
// left alone. The value is then wrapped as `text: '...'` by the caller.
void escape_rdb_text_into(std::string& out, std::string_view text) {
    for (const char raw : text) {
        const unsigned char c = static_cast<unsigned char>(raw);
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '\'': out += "\\'"; break;
            case '\t': out += "\\t"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            default:
                if (c < 0x20u || c >= 0x7fu) {
                    const char octal[5] = {
                        '\\', static_cast<char>('0' + (c >> 6u)),
                        static_cast<char>('0' + ((c >> 3u) & 7u)),
                        static_cast<char>('0' + (c & 7u)), '\0'};
                    out += octal;
                } else {
                    out += raw;
                }
        }
    }
}

// The notes of item `k`, one `<value>...</value>` each, written after the
// geometry value: a text note escaped and wrapped as `text: '...'`, a
// verbatim note (kind 1) as its bytes stand -- see ItemNotes. `pretty` is
// the form of the layout-database and polygon-array items -- one value
// per line, four spaces in, as the reference prints them; the compact
// form is the entity-based edge and edge-pair items, which put no
// whitespace between their tags.
void append_item_notes(std::string& out, const ItemNotes& notes, size_t k,
                       bool pretty) {
    if (!notes.any()) return;
    const uint64_t n0 = notes.item_off[k];
    const uint64_t n1 = notes.item_off[k + 1];
    for (uint64_t n = n0; n < n1; ++n) {
        const std::string_view body(
            notes.text + notes.note_off[n],
            static_cast<size_t>(notes.note_off[n + 1] - notes.note_off[n]));
        const bool verbatim = notes.kind != nullptr && notes.kind[n] != 0;
        if (verbatim) {
            out += pretty ? "    <value>" : "<value>";
            out += body;
            out += pretty ? "</value>\n" : "</value>";
        } else {
            out += pretty ? "    <value>text: '" : "<value>text: '";
            escape_rdb_text_into(out, body);
            out += pretty ? "'</value>\n" : "'</value>";
        }
    }
}

// How many digits after the decimal point a coordinate in microns gets, for
// `dbu` database units per micron (dbu >= 1).
//
// One unit is 1/dbu um. When dbu = 2^a * 5^b, every multiple of 1/dbu has a
// finite decimal expansion of max(a, b) digits, and that many print it
// EXACTLY: 1000 -> 3, 200 -> 3, 4000 -> 5, 8000 -> 6. Counting the digits OF
// dbu instead (what this did before) gave 4000 and 8000 only 4, so a marker
// one unit wide printed 0.0002 for 0.00025 and landed a unit off when read
// back.
//
// Any other dbu (3000, 7000 ...) has no finite expansion, and an exact one
// longer than the 18 digits append_micron holds (2^20 would need 20) is
// treated the same. Then the digits are the fewest with 10^digits >=
// 10 * dbu: the long division truncates, so the printed value is within
// 1/10 of a unit of the true one, and any reader that rounds to the nearest
// unit recovers the coordinate exactly (3000 -> 5 digits, 1 unit = 0.00033).
// O(log dbu).
[[nodiscard]] int fraction_digits(int64_t dbu) noexcept {
    int twos = 0;
    int fives = 0;
    int64_t rest = dbu;
    while (rest > 1 && rest % 2 == 0) { rest /= 2; ++twos; }
    while (rest > 1 && rest % 5 == 0) { rest /= 5; ++fives; }
    if (rest <= 1 && std::max(twos, fives) <= 18) return std::max(twos, fives);
    // 10 * dbu can pass int64 only for a dbu past 9.2e17; 18 digits (the most
    // append_micron's buffer holds) covers every dbu below that.
    int digits = 0;
    for (int64_t reach = 1; digits < 18 && reach / 10 < dbu; reach *= 10) ++digits;
    return digits;
}

// Print a magnification or angle without trailing zeros: 1, 0.9, 315.
void append_number(std::string& out, double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%g", value);
    out += buffer;
}

// A variant's linear part in KLayout's transform notation.
//
// "r<angle> *<mag>" for a plain rotation. When the placement is MIRRORED,
// KLayout writes "m<a>", which reflects about the line through the origin at
// angle a -- and a mirror about x followed by a rotation of theta is exactly
// m<theta/2>. Writing "r0 *1" for everything, as this did until 2026-08-12,
// silently placed every rotated, mirrored and scaled cell as if it were
// none of those.
[[nodiscard]] std::string transform_prefix(const hierarchy::CellTransform& t) {
    std::string out;
    if (t.x_reflection) {
        out += 'm';
        append_number(out, t.angle_degrees / 2.0);
    } else {
        out += 'r';
        append_number(out, t.angle_degrees);
    }
    out += " *";
    append_number(out, t.magnification);
    out += ' ';
    return out;
}

// One placement: which variant it sits in, where, and WHICH ORIENTATION was
// placed. The orientation has to ride on the site rather than on the cell,
// because one cell is placed in several orientations and each needs its own
// <trans>.
struct PlacementSite {
    uint32_t parent_variant = 0;
    uint32_t ref_variant = 0;
    int64_t x = 0;
    int64_t y = 0;
};

// Where the items side file goes. Under the configured temp dir, which is
// davinci.settings.temp_dir on the Python side -- worth pointing at real
// storage, because the platform default is a RAM-backed tmpfs on many Linux
// installs and spilling there consumes the memory the spill exists to
// release.
//
// The name carries a process-wide counter so two reports open at once do not
// share a file. Two PROCESSES writing the same output path would still
// collide, but that is already a broken thing to do.
[[nodiscard]] std::string items_path_for(const std::string& output_path) {
    static std::atomic<uint64_t> serial {0};
    std::string dir = common::temp_dir();
    std::string base = output_path;
    const size_t slash = base.find_last_of('/');
    if (dir.empty()) {
        // default BESIDE the output: same filesystem (save() promotes
        // the items file by RENAME instead of a byte copy) and real
        // storage rather than a RAM-backed /tmp
        dir = (slash != std::string::npos) ? output_path.substr(0, slash)
                                           : std::string(".");
    }
    if (slash != std::string::npos) base = base.substr(slash + 1);
    return dir + "/" + base + ".items." +
           std::to_string(serial.fetch_add(1u)) + ".tmp";
}

// Reserved whitespace at the head of the items file. The header (XML
// declaration, cells, categories) is only known at save(); reserving
// space lets save() write it IN PLACE and promote the items file by
// rename -- a 13.6 GB report otherwise pays a full byte copy for the
// splice. Spaces between XML elements are legal, so an underfull
// header simply leaves blanks before the first <item>.
//
// The pad is a HOLE until save(): the items are written from kHeadPad on,
// and only a report whose items reach kPromoteBytes fills it and is
// promoted. A smaller one is copied into a fresh file -- reading and
// writing fewer than kHeadPad / 2 bytes costs less than writing the pad.
constexpr size_t kHeadPad = size_t(1) << 20;
constexpr uint64_t kPromoteBytes = kHeadPad / 2;

// WHICH CELLS PLACE A GIVEN CELL, deduplicated -- the parent edges of the
// cell DAG, not the placements.
//
// One entry per distinct (child, parent) pair rather than one per placement.
// That is the whole point: a 200x200 array is ONE edge here and 40,000 sites
// there, so the closure and the topological order can both be computed from
// this without a single site being built. The report declares only the cells
// reachable upward from a cell that carries an item, and until this existed
// the only way to find them was to expand everything first and look.
void collect_parent_edges(
    const hierarchy::DesignRegistry* design,
    std::unordered_map<hierarchy::CellId,
                       std::vector<hierarchy::CellId>>& out) {
    if (design == nullptr) return;
    // The open already deduplicated the DAG: one (parent, ref) VARIANT
    // pair per distinct relation, a by-product of the emission loop. Map
    // variants to cells and dedup once more at cell grain -- two variants
    // of one cell collapse to one edge. (child << 32) | parent as the key.
    std::unordered_set<uint64_t> seen;
    seen.reserve(design->edge_ref_ct.size());
    for (size_t i = 0; i < design->edge_ref_ct.size(); ++i) {
        const hierarchy::CellId child =
            design->variants.get(design->edge_ref_ct[i]).cell;
        const hierarchy::CellId parent =
            design->variants.get(design->edge_parent_ct[i]).cell;
        const uint64_t edge =
            (static_cast<uint64_t>(child) << 32) | static_cast<uint64_t>(parent);
        if (seen.insert(edge).second) out[child].push_back(parent);
    }
}

// ONE PLACEMENT PER DECLARED CELL -- the representative context transform,
// which is all the format ever wanted.
//
// The geometry read interns only the IDENTITY variant of each cell -- a
// cell's local geometry has no orientation -- while the design registry interns one
// variant per orientation. So a rotated placement's variant name never
// appears among the cells a report lists, and matching on the name silently
// dropped every rotated, mirrored and scaled placement. The cell is what the
// two registries agree on.
//
// WHY ONE, AND NOT EVERY PLACEMENT. This wrote a <ref> per placement, which
// on an IHP design meant 495,326 references carrying 7,388 markers -- 51.6 MB
// of hierarchy for 2.5 MB of findings. KLayout, whose format this is, writes
// exactly one and says so in its own writer (rdbUtils.cc):
//
//     if (rdb_cell->references ().begin () == rdb_cell->references ().end ())
//       rdb_cell->references ().insert (rdb::Reference (t, top->id ()));
//
// -- it inserts a reference ONLY IF the cell has none. A reference is a
// CONTEXT: enough to locate the cell relative to a parent that is itself
// located. Where the markers actually appear is settled by the LAYOUT the
// report names, whose hierarchy the reader already has; a report does not
// re-state the design's instance list, and a viewer never asked it to.
//
// The consequence, stated rather than buried: a consumer reading the .lyrdb
// ALONE now sees each cell once, not once per placement. That is exactly
// what KLayout's own reports do -- and what makes them unusable as a
// standalone geometry oracle, which is a property this writer now shares.
//
// The chosen placement is parent-relative, not flattened to the top cell as
// KLayout's is. Every ancestor is declared and carries its own reference, so
// the chain composes to the same answer while staying hierarchical -- and a
// parent-relative transform survives being read next to a layout whose top
// cell is not the one the report was written from.
//
// NOTHING IS EXPANDED. An array's representative is its lattice ORIGIN, so
// the columns x rows loop that used to build up to 3,496,163 sites for one
// design is gone rather than merely bounded.
void collect_placements(
    const hierarchy::DesignRegistry* design,
    const std::unordered_set<hierarchy::CellId>& wanted,
    std::unordered_map<hierarchy::CellId, PlacementSite>& out) {
    if (design == nullptr) return;
    out.reserve(wanted.size());

    // Instances first, so a cell placed both singly and by an array is
    // represented by the single placement. The order is the tables', which
    // is the read order, which does not vary between runs (R6). The as-is
    // origins are RAW in the parent cell's own frame -- exactly the
    // parent-relative translation a cell-based reference block states.
    for (size_t i = 0; i < design->instances.size(); ++i) {
        const uint32_t ref = design->instances.ref_cell_trans_id[i];
        const hierarchy::CellId cell = design->variants.get(ref).cell;
        if (wanted.count(cell) == 0) continue;
        out.emplace(cell, PlacementSite {
            design->instances.parent_cell_trans_id[i], ref,
            design->instances.x.at(i), design->instances.y.at(i)});
    }
    // ARRAYS TOO -- as the lattice ORIGIN. Reading only `instances`, as this
    // did until 2026-08-12, meant a cell placed solely by an array contributed
    // no placement at all, so a consumer could not tell the geometry was
    // there. One representative is enough to say where it is; it is not
    // enough, and was never meant to be, to enumerate where it repeats.
    for (size_t i = 0; i < design->arrays.size(); ++i) {
        const uint32_t ref = design->arrays.ref_cell_trans_id[i];
        const hierarchy::CellId cell = design->variants.get(ref).cell;
        if (wanted.count(cell) == 0) continue;
        out.emplace(cell, PlacementSite {
            design->arrays.parent_cell_trans_id[i], ref,
            design->arrays.x.at(i), design->arrays.y.at(i)});
    }
}

struct RawEdgeColumns {
    const uint32_t* cell = nullptr;
    std::array<const void*, 4> coord {};
    bool wide = false;

    [[nodiscard]] int64_t at(size_t column, size_t row) const noexcept {
        if (wide) return static_cast<const int64_t*>(coord[column])[row];
        return static_cast<int64_t>(
            static_cast<const int32_t*>(coord[column])[row]);
    }
};

struct EdgeWriteStats {
    size_t chunks = 0;
    int64_t format_ns = 0;
    int64_t write_ns = 0;
};

[[nodiscard]] std::vector<hierarchy::CellId> unique_edge_cells(
        const hierarchy::LayoutDatabase& database,
        const uint32_t* cells, size_t count) {
    if (count != 0 && cells == nullptr) {
        throw std::invalid_argument("lyrdb: edge cell column is null");
    }
    std::vector<bool> seen(database.cells().size(), false);
    std::vector<hierarchy::CellId> mine;
    mine.reserve(std::min(count, seen.size()));
    for (size_t row = 0; row < count; ++row) {
        const hierarchy::CellId cell = cells[row];
        if (cell >= seen.size()) {
            throw std::out_of_range("lyrdb: generated edge has invalid cell id " +
                                    std::to_string(cell));
        }
        if (!seen[cell]) mine.push_back(cell);
        seen[cell] = true;
    }
    std::sort(mine.begin(), mine.end());
    return mine;
}

void merge_edge_cells(std::vector<hierarchy::CellId>& all,
                      const std::vector<hierarchy::CellId>& mine) {
    std::vector<hierarchy::CellId> merged;
    merged.reserve(all.size() + mine.size());
    std::set_union(all.begin(), all.end(), mine.begin(), mine.end(),
                   std::back_inserter(merged));
    all.swap(merged);
}

// Raw command outputs can hold tens of millions of edges. Keep each XML item
// semantically complete but lexical-minimal: KLayout constructs every Item
// with the five omitted fields at exactly these defaults. The remaining
// AN ITEM'S <category> IS A PATH, NOT A NAME. KLayout separates nesting
// levels with a dot, so a rule id written bare -- `M1.4` -- reads back as
// the nested path M1 -> 4 rather than as the rule, and every dotted id in
// every PDK deck is affected. KLayout's own writer quotes anything that is
// not a bare identifier and backslash-escapes an embedded quote; measured
// against klayout-0.30.9, which writes:
//
//     plain, under_score  ->  bare
//     M1.4, dash-name     ->  'M1.4', 'dash-name'
//     with space          ->  'with space'
//     has'quote           ->  'has\'quote'
//
// The DECLARATION in <categories> stays bare -- it names one level, not a
// path -- which is also what KLayout writes.
void append_rdb_category_path(std::string& out, std::string_view name) {
    bool bare = !name.empty();
    for (const char c : name) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) {
            bare = false;
            break;
        }
    }
    if (bare) {
        xml_escape_into(out, name);
        return;
    }
    // THE QUOTES GO IN LITERALLY. They are path syntax, not content, and
    // KLayout writes them as bare apostrophes -- escaping them to &apos;
    // would still parse, but would not match the reference byte for byte,
    // which is what the report comparisons diff against.
    out += '\'';
    for (const char c : name) {
        if (c == '\'' || c == '\\') {
            out += '\\';
        }
        xml_escape_into(out, std::string_view(&c, 1u));
    }
    out += '\'';
}

// invariant category/cell elements become one standard internal entity per
// pair; an XML reader expands them before constructing the Item.
[[nodiscard]] std::vector<std::string> edge_item_prologues(
        const hierarchy::LayoutDatabase& database,
        const std::string& category,
        const std::vector<hierarchy::CellId>& cells,
        std::vector<std::pair<std::string, std::string>>& entities) {
    std::string escaped_category;
    append_rdb_category_path(escaped_category, category);
    std::vector<std::string> out(database.cells().size());
    bool have_g = false;
    for (const auto& entity : entities) {
        if (entity.first == "g") have_g = true;
    }
    if (!have_g) entities.emplace_back("g", "edge: (");
    for (const hierarchy::CellId cell : cells) {
        std::string replacement = "<category>" + escaped_category;
        replacement += "</category><cell>";
        xml_escape_into(replacement, database.cell(cell).name);
        // Its Item construction supplies the omitted defaults: no tags,
        // unvisited, multiplicity one, empty comment and empty image.
        replacement += "</cell>";
        const std::string name = "e" + std::to_string(entities.size());
        entities.emplace_back(name, std::move(replacement));
        out[cell] = "&" + name + ";";
    }
    return out;
}

void format_edge_items(const RawEdgeColumns& edges,
                       const std::vector<std::string>& prologues,
                       size_t begin, size_t stop, int64_t dbu, int digits,
                       const ItemNotes& notes, std::string& out) {
    out.clear();
    const size_t rows = stop - begin;
    if (rows > out.max_size() / 128u) {
        throw std::overflow_error("lyrdb: generated edge chunk is too large");
    }
    out.reserve(rows * 128u);
    for (size_t row = begin; row < stop; ++row) {
        out += "<item>";
        out += prologues[edges.cell[row]];
        out += "<values><value>&g;";
        append_micron(out, edges.at(0, row), dbu, digits, true);
        out += ',';
        append_micron(out, edges.at(1, row), dbu, digits, true);
        out += ';';
        append_micron(out, edges.at(2, row), dbu, digits, true);
        out += ',';
        append_micron(out, edges.at(3, row), dbu, digits, true);
        out += ")</value>";
        append_item_notes(out, notes, row, false);
        out += "</values></item>";
    }
}

void write_edge_parts(std::FILE* file, const std::string& path,
                      const std::vector<std::string>& parts, size_t count) {
    for (size_t part = 0; part < count; ++part) {
        const std::string& text = parts[part];
        if (!text.empty() &&
            std::fwrite(text.data(), 1, text.size(), file) != text.size()) {
            throw std::runtime_error("lyrdb: write failed on the items file " +
                                     path);
        }
    }
}

// One edge pair's columns as the caller owns them: a cell per pair, the
// eight endpoints of its two edges, and whether the pair is symmetric.
struct RawEdgePairColumns {
    const uint32_t* cell = nullptr;
    std::array<const void*, 8> coord {};
    const uint8_t* symmetric = nullptr;
    bool wide = false;

    [[nodiscard]] int64_t at(size_t column, size_t row) const noexcept {
        if (wide) return static_cast<const int64_t*>(coord[column])[row];
        return static_cast<int64_t>(
            static_cast<const int32_t*>(coord[column])[row]);
    }
};

// The reference's ordering of two edges, used to put a SYMMETRIC pair in
// its canonical `lesser|greater` form: an edge orders by its first point
// then its second, and a point orders by y then x (dbPoint.h, dbEdge.h).
[[nodiscard]] bool edge_before(int64_t ax1, int64_t ay1, int64_t ax2,
                               int64_t ay2, int64_t bx1, int64_t by1,
                               int64_t bx2, int64_t by2) noexcept {
    if (ay1 != by1) return ay1 < by1;
    if (ax1 != bx1) return ax1 < bx1;
    if (ay2 != by2) return ay2 < by2;
    return ax2 < bx2;
}

void format_edge_pair_items(const RawEdgePairColumns& pairs,
                            const std::vector<std::string>& prologues,
                            size_t begin, size_t stop, int64_t dbu,
                            int digits, const ItemNotes& notes,
                            std::string& out) {
    out.clear();
    const size_t rows = stop - begin;
    if (rows > out.max_size() / 192u) {
        throw std::overflow_error("lyrdb: generated edge-pair chunk is too large");
    }
    out.reserve(rows * 192u);
    for (size_t row = begin; row < stop; ++row) {
        int64_t c[8];
        for (size_t k = 0; k < 8; ++k) c[k] = pairs.at(k, row);
        const bool symmetric = pairs.symmetric != nullptr &&
                               pairs.symmetric[row] != 0;
        // A symmetric pair is written lesser first, whichever edge the
        // check produced first; an asymmetric one keeps the check's order,
        // because which edge is first says which layer it came from.
        size_t first = 0;
        if (symmetric && edge_before(c[4], c[5], c[6], c[7],
                                     c[0], c[1], c[2], c[3])) {
            first = 4;
        }
        const size_t second = 4 - first;
        out += "<item>";
        out += prologues[pairs.cell[row]];
        out += "<values><value>&p;";
        append_micron(out, c[first + 0], dbu, digits, true);
        out += ',';
        append_micron(out, c[first + 1], dbu, digits, true);
        out += ';';
        append_micron(out, c[first + 2], dbu, digits, true);
        out += ',';
        append_micron(out, c[first + 3], dbu, digits, true);
        out += symmetric ? ")|(" : ")/(";
        append_micron(out, c[second + 0], dbu, digits, true);
        out += ',';
        append_micron(out, c[second + 1], dbu, digits, true);
        out += ';';
        append_micron(out, c[second + 2], dbu, digits, true);
        out += ',';
        append_micron(out, c[second + 3], dbu, digits, true);
        out += ")</value>";
        append_item_notes(out, notes, row, false);
        out += "</values></item>";
    }
}

[[nodiscard]] EdgeWriteStats emit_edge_pair_arrays(
        std::FILE* file, const std::string& path,
        const RawEdgePairColumns& pairs,
        const std::vector<std::string>& prologues, size_t count, int threads,
        int64_t dbu, int digits, const ItemNotes& notes) {
    if (dbu <= 0) {
        throw std::invalid_argument("lyrdb: edge-pair dbu divisor must be positive");
    }
    const size_t nth = static_cast<size_t>(threads);
    const size_t target = nth * 8u;
    const size_t chunk = std::max<size_t>(kLyrdbMinChunk,
        (count + target - 1u) / std::max<size_t>(1u, target));
    EdgeWriteStats stats {
        (count + chunk - 1u) / std::max<size_t>(1u, chunk), 0, 0};
    const size_t wave = nth * 2u;
    std::vector<std::string> formatted(wave);
    for (size_t base = 0; base < stats.chunks; base += wave) {
        const size_t here = std::min(wave, stats.chunks - base);
        const int64_t work = static_cast<int64_t>(here);
        const auto started = std::chrono::steady_clock::now();
        common::RegionFailure failure;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) if(work > 1)
        for (int64_t part = 0; part < work; ++part) {
            failure.guard([&] {
                const size_t item = base + static_cast<size_t>(part);
                const size_t begin = item * chunk;
                format_edge_pair_items(
                    pairs, prologues, begin, std::min(begin + chunk, count),
                    dbu, digits, notes, formatted[static_cast<size_t>(part)]);
            });
        }
        failure.rethrow();
        const auto writing = std::chrono::steady_clock::now();
        write_edge_parts(file, path, formatted, here);
        const auto done = std::chrono::steady_clock::now();
        stats.format_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            writing - started).count();
        stats.write_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            done - writing).count();
    }
    return stats;
}

[[nodiscard]] EdgeWriteStats emit_edge_arrays(
        std::FILE* file, const std::string& path, const RawEdgeColumns& edges,
        const std::vector<std::string>& prologues, size_t count, int threads,
        int64_t dbu, int digits, const ItemNotes& notes) {
    if (dbu <= 0) {
        throw std::invalid_argument("lyrdb: edge dbu divisor must be positive");
    }
    const uint64_t max_remainder = static_cast<uint64_t>(dbu) - 1u;
    if (max_remainder > std::numeric_limits<uint64_t>::max() / 10u) {
        throw std::overflow_error("lyrdb: edge dbu decimal does not fit uint64");
    }
    const size_t nth = static_cast<size_t>(threads);
    const size_t target = nth * 8u;
    const size_t chunk = std::max<size_t>(kLyrdbMinChunk,
        (count + target - 1u) / std::max<size_t>(1u, target));
    EdgeWriteStats stats {
        (count + chunk - 1u) / std::max<size_t>(1u, chunk), 0, 0};
    const size_t wave = nth * 2u;
    std::vector<std::string> formatted(wave);
    for (size_t base = 0; base < stats.chunks; base += wave) {
        const size_t here = std::min(wave, stats.chunks - base);
        const int64_t work = static_cast<int64_t>(here);
        const auto started = std::chrono::steady_clock::now();
        common::RegionFailure failure;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) if(work > 1)
        for (int64_t part = 0; part < work; ++part) {
            failure.guard([&] {
                const size_t item = base + static_cast<size_t>(part);
                const size_t begin = item * chunk;
                format_edge_items(edges, prologues, begin,
                                  std::min(begin + chunk, count), dbu,
                                  digits, notes,
                                  formatted[static_cast<size_t>(part)]);
            });
        }
        failure.rethrow();
        const auto writing = std::chrono::steady_clock::now();
        // The retained sequential stream was faster than both fixed-offset
        // strategies. Entity factoring removes the repeated bytes instead of
        // asking the filesystem to allocate one extent from many writers.
        write_edge_parts(file, path, formatted, here);
        const auto done = std::chrono::steady_clock::now();
        stats.format_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            writing - started).count();
        stats.write_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            done - writing).count();
    }
    return stats;
}

void append_dtd_escaped(std::string& out, std::string_view text) {
    // `text` is markup whose user-controlled content has already passed
    // xml_escape_into. Preserve those references so entity expansion yields
    // the original text once, rather than literal "&lt;"/"&amp;" strings.
    for (const char c : text) {
        if (c == '"') out += "&quot;";
        else if (c == '%') out += "&#37;";
        else out.push_back(c);
    }
}

void append_doctype(
        std::string& out,
        const std::vector<std::pair<std::string, std::string>>& entities) {
    if (entities.empty()) return;
    // Keep the root inside KLayout's 100-line format-detection window even
    // when a flat report names many cells: declarations share one DTD line.
    out += "<!DOCTYPE report-database [";
    for (const auto& entity : entities) {
        out += "<!ENTITY " + entity.first + " \"";
        append_dtd_escaped(out, entity.second);
        out += "\">";
    }
    out += "]>\n";
}

} // namespace

LyrdbFormatProbeResult lyrdb_format_probe(int threads, size_t items) {
    const auto [elapsed, bytes] = detail::measure_lyrdb_format(threads, items);
    return {elapsed, bytes};
}

int lyrdb_runtime_thread_cap() noexcept {
    return std::max(1, omp_get_max_threads());
}

// ---------------------------------------------------------------- lifetime

LyrdbReport::LyrdbReport(std::string output_path, std::string title,
                         int threads)
    : m_path(std::move(output_path)),
      m_title(std::move(title)),
      m_items_path(items_path_for(m_path)),
      m_threads(threads) {
    if (m_threads < 1) {
        throw std::invalid_argument("lyrdb: writer threads must be positive");
    }
    m_items = std::fopen(m_items_path.c_str(), "wb");
    if (m_items == nullptr) {
        throw std::runtime_error("lyrdb: cannot open items file " +
                                 m_items_path);
    }
    // header pad (see kHeadPad): RESERVED, not written. The items begin
    // kHeadPad bytes in; save() fills the pad only for a report large
    // enough to be promoted by rename, and copies a small one out instead.
    // Writing a megabyte of blanks here cost every report, however small,
    // more than the rest of its declaration.
    if (std::fseek(m_items, long(kHeadPad), SEEK_SET) != 0) {
        close_items();
        std::remove(m_items_path.c_str());
        throw std::runtime_error("lyrdb: cannot reserve the header pad in " +
                                 m_items_path);
    }
}

void LyrdbReport::set_threads(int threads) {
    if (threads < 1) {
        throw std::invalid_argument("lyrdb: writer threads must be positive");
    }
    m_threads = threads;
}

LyrdbReport::~LyrdbReport() {
    // A report that was never saved leaves nothing behind: the items file is
    // an intermediate, and an abandoned one is just litter that grows with
    // every failed run.
    close_items();
    if (!m_saved && !m_items_path.empty()) {
        std::remove(m_items_path.c_str());
    }
}

void LyrdbReport::close_items() noexcept {
    if (m_items != nullptr) {
        std::fclose(m_items);
        m_items = nullptr;
    }
}

// --------------------------------------------------------------- add_output

const char* output_kind_name(OutputKind kind) noexcept {
    switch (kind) {
        case OutputKind::Polygon:   return "polygon";
        case OutputKind::Edge:      return "edge";
        case OutputKind::EdgePair:  return "edge_pair";
        case OutputKind::Text:      return "text";
    }
    return "?";
}

size_t LyrdbReport::add_output(uint32_t layer_key,
                               const hierarchy::LayoutDatabase& database,
                               const std::string& category_name,
                               OutputKind kind,
                               const std::string& category_description,
                               const uint64_t* rows,
                               size_t row_count,
                               bool use_rows,
                               const ItemNotes& notes) {
    if (m_saved) {
        throw std::runtime_error(
            "lyrdb: cannot add a layer after save() -- the report is closed");
    }
    // A REPEATED CATEGORY MERGES, it does not refuse. Items name their
    // category by string, so a second layer under a name already declared
    // simply adds its items to it -- which is what KLayout does, and what
    // upstream decks rely on: the GF180 deck declares `ind_mk_angle` twice,
    // verbatim, and refusing it made a faithful port impossible. Only the
    // DECLARATION is deduplicated here; the first description wins, since
    // the category is already spelled out by the time the second arrives.
    bool category_known = false;
    for (const auto& existing : m_categories) {
        if (existing.first == category_name) {
            category_known = true;
            break;
        }
    }

    const int64_t dbu = database.dbu();
    const int digits = fraction_digits(dbu);

    // THIS LAYER'S tables. The layer owns them outright, so the writer covers
    // the whole polygon array rather than a range inside a design-wide one.
    //
    // Interning is idempotent and does NOT read: a layer already read gets
    // its existing id back, and one never read gets a fresh id whose tables
    // are absent -- which is exactly the case the throw below is for.
    // THE FORMAT HAS NO TEXT ITEM. A .lyrdb value is a polygon, an edge or an
    // edge pair; there is nothing to write a label as. Emitting a box at the
    // label's origin, or a degenerate polygon, would put a shape in the report
    // that the design does not contain -- so this refuses instead. The layer
    // is still readable through davinci.Layer; it just cannot be reported.
    if (kind == OutputKind::Text) {
        throw std::runtime_error(
            "lyrdb: a text layer cannot be written to a report -- the format "
            "has no text item, and a label is not a shape. Read it as a "
            "layer instead.");
    }

    hierarchy::GeometryStore& store = database.geometry();
    const hierarchy::LayerType want =
        kind == OutputKind::Polygon  ? hierarchy::LayerType::Polygon
      : kind == OutputKind::Edge     ? hierarchy::LayerType::Edge
                                     : hierarchy::LayerType::EdgePair;
    // find(), not intern(): writing a layer that was never read is a mistake
    // in the caller's order of operations, not a layer to bring into being.
    const uint32_t lay_id = store.layers.find(
        static_cast<uint16_t>(layer_key >> 16),
        static_cast<uint16_t>(layer_key & 0xFFFFu), want);
    const hierarchy::LayerTables* tables =
        lay_id == hierarchy::kInvalidHierarchyId ? nullptr
                                                 : store.find_layer(lay_id);
    if (tables == nullptr) {
        throw std::runtime_error(
            "lyrdb: layer " +
            std::to_string(static_cast<unsigned>(layer_key >> 16)) + "/" +
            std::to_string(static_cast<unsigned>(layer_key & 0xFFFFu)) + " " +
            hierarchy::layer_type_name(want) +
            " has not been read, or was forgotten before it was added -- "
            "read it, add it, then forget it");
    }
    // The rows this output is made of, and the ONE column that says which
    // variant owns each of them. Every primary array carries cell_trans_id
    // now, so the cell lookup below is the same expression for every kind.
    //
    // This is what removed a restriction that used to live here. An edge had
    // no cell of its own, so the writer borrowed one by walking poly_id into
    // the polygon array -- and a DERIVED edge layer, having no polygons,
    // could not be written at all. It throws no longer because there is
    // nothing left to borrow.
    const std::vector<uint32_t>* owner = nullptr;
    const hierarchy::PolygonArray* polys = nullptr;
    const hierarchy::RingVertexArray* ring_verts = nullptr;
    const hierarchy::EdgeArray* edges = nullptr;
    const hierarchy::EdgePairArray* pairs = nullptr;
    size_t count = 0;

    switch (kind) {
        case OutputKind::Polygon: {
            const hierarchy::PolygonContent& c = tables->polygon();
            polys = &c.polygons;
            ring_verts = &c.verts;          // where a polygon keeps its vertices
            owner = &c.polygons.cell_trans_id;
            count = c.polygons.size();
        } break;
        case OutputKind::Edge: {
            const hierarchy::EdgeContent& c = tables->edge();
            edges = &c.edges;
            owner = &c.edges.cell_trans_id;
            count = c.edges.size();
        } break;
        case OutputKind::EdgePair: {
            const hierarchy::EdgePairContent& c = tables->edge_pair();
            pairs = &c.pairs;
            owner = &c.pairs.cell_trans_id;
            count = c.pairs.size();
        } break;
        case OutputKind::Text:
            break;                          // refused above
    }

    // A ROW SELECTION writes a SUBSET of the layer. Strictly ascending
    // keeps the file deterministic and the ranges cache-friendly; an index
    // outside the layer is the caller's bug and throws rather than writing
    // someone else's geometry.
    if (use_rows) {
        for (size_t i = 0; i < row_count; ++i) {
            if (rows[i] >= count || (i > 0 && rows[i] <= rows[i - 1])) {
                throw std::runtime_error(
                    "lyrdb: row selection must be strictly ascending "
                    "indices inside the layer (offending position " +
                    std::to_string(i) + ")");
            }
        }
    }
    const size_t emit_count = use_rows ? row_count : count;

    // Which cells contributed. Merged into the running union, because the
    // <cells> block at save() must declare every cell any output named.
    //
    // WHERE THE CELLS COME FROM depends on the kind. Polygon and Edge read
    // them off the polygons -- every edge belongs to a ring, so the two sets
    // are identical and walking rings is cheaper by the edges-per-ring ratio.
    // An edge PAIR carries its own variant, because its two edges may come
    // from different polygons and it can outlive both.
    uint32_t max_variant = 0;
    {
        std::vector<hierarchy::CellId> mine;
        mine.reserve(emit_count);
        for (size_t i = 0; i < emit_count; ++i) {
            const size_t p = use_rows ? static_cast<size_t>(rows[i]) : i;
            const uint32_t v = (*owner)[p];
            if (v > max_variant) max_variant = v;
            mine.push_back(store.design.variants.get(v).cell);
        }
        std::sort(mine.begin(), mine.end());
        mine.erase(std::unique(mine.begin(), mine.end()), mine.end());

        std::vector<hierarchy::CellId> merged;
        merged.reserve(m_cells.size() + mine.size());
        std::set_union(m_cells.begin(), m_cells.end(),
                       mine.begin(), mine.end(), std::back_inserter(merged));
        m_cells.swap(merged);
    }

    // ONE PROLOGUE PER VARIANT, not one per item. Everything an item prints
    // ahead of its geometry -- the category and the owning cell's name, both
    // XML-escaped -- depends on nothing but the variant, and the category not
    // even on that. Escaping them inside the item loop asked the same question
    // once per item and paid a cell lookup for every answer. Built once here,
    // appended once there. The bytes are identical by construction: the same
    // escaper over the same input, in the same order.
    std::vector<std::string> prologue(static_cast<size_t>(max_variant) + 1u);
    {
        std::string escaped_category;
        append_rdb_category_path(escaped_category, category_name);
        std::vector<bool> built(prologue.size(), false);
        for (size_t i = 0; i < emit_count; ++i) {
            const size_t p = use_rows ? static_cast<size_t>(rows[i]) : i;
            const size_t v = static_cast<size_t>((*owner)[p]);
            if (built[v]) continue;
            std::string& s = prologue[v];
            s = "  <item>\n   <tags/>\n   <category>";
            s += escaped_category;
            s += "</category>\n   <cell>";
            xml_escape_into(s, database.cell(store.design.variants.get(
                static_cast<uint32_t>(v)).cell).name);
            s += "</cell>\n   <visited>false</visited>\n"
                 "   <multiplicity>1</multiplicity>\n   <comment/>\n"
                 "   <image/>\n   <values>\n    <value>";
            built[v] = true;
        }
    }

    // Cut the array into ranges, format each independently, write them back
    // in index order. Formatting is the expensive part -- string building per
    // vertex -- and it parallelises exactly because a row is random-access.
    // Index order keeps the file identical whatever the thread count (R6).
    //
    // ONE path for every kind. The kind is a loop-invariant branch inside the
    // chunk, not a separate writer, so all three get the same waves, the same
    // parallelism and the same bounded peak.
    const int thread_count = m_threads;
    const size_t threads = static_cast<size_t>(thread_count);
    const size_t target_chunks = threads * 8u;
    const size_t chunk = std::max<size_t>(kLyrdbMinChunk,
        (emit_count + target_chunks - 1u) /
            std::max<size_t>(1u, target_chunks));
    const size_t chunks =
        (emit_count + chunk - 1u) / std::max<size_t>(1u, chunk);

    // Format in WAVES, not all at once. Formatting the whole layer first and
    // writing afterwards costs a peak the size of the output -- 317 MB for a
    // 268 MB file, measured. A wave is formatted in parallel, written in
    // index order, and its buffers reused, so peak is bounded by the wave.
    const size_t wave = threads * 2u;
    std::vector<std::string> formatted(wave);

    // Formatting and writing are SERIAL to one another here: a wave is built
    // by every thread, then written by one, and neither overlaps the other.
    // Timing them apart is the only way to say which of the two the report
    // path actually spends its seconds on -- a wall-clock split measured
    // outside the engine cannot separate them. Integer nanoseconds, no double.
    int64_t format_ns = 0;
    int64_t write_ns = 0;

    for (size_t base = 0; base < chunks; base += wave) {
        const size_t here = std::min(wave, chunks - base);
        const int64_t here_count = static_cast<int64_t>(here);
        const auto t_format = std::chrono::steady_clock::now();
        common::RegionFailure failure;
#pragma omp parallel for schedule(dynamic, 1) num_threads(thread_count) if(here_count > 1)
        for (int64_t w = 0; w < here_count; ++w) {
            failure.guard([&] {
                const size_t c = base + static_cast<size_t>(w);
                const size_t begin = c * chunk;
                const size_t stop = std::min(begin + chunk, emit_count);
                std::string& out = formatted[static_cast<size_t>(w)];
                out.clear();
                out.reserve((stop - begin) * 96u);
                for (size_t k = begin; k < stop; ++k) {
                    const size_t p =
                        use_rows ? static_cast<size_t>(rows[k]) : k;
                    // WHICH VARIANT OWNS THIS ITEM -- one column, whatever the
                    // kind. Every primary array carries it, so there is no
                    // borrowing and no per-kind special case left here.
                    const uint32_t variant = (*owner)[p];
                    out += prologue[variant];
                    if (kind == OutputKind::EdgePair) {
                        // "edge-pair: (A)/(B)", each half a segment. The format
                        // is KLayout's and is what the previous engine emitted --
                        // but the numbers get there through append_micron, not
                        // through a double and "%.4f" as that writer did. A
                        // coordinate must not pass through a float on its way
                        // into a report (R1).
                        out += "edge-pair: (";
                        append_micron(out, pairs->ax1.at(p), dbu, digits);
                        out += ',';
                        append_micron(out, pairs->ay1.at(p), dbu, digits);
                        out += ';';
                        append_micron(out, pairs->ax2.at(p), dbu, digits);
                        out += ',';
                        append_micron(out, pairs->ay2.at(p), dbu, digits);
                        out += ")/(";
                        append_micron(out, pairs->bx1.at(p), dbu, digits);
                        out += ',';
                        append_micron(out, pairs->by1.at(p), dbu, digits);
                        out += ';';
                        append_micron(out, pairs->bx2.at(p), dbu, digits);
                        out += ',';
                        append_micron(out, pairs->by2.at(p), dbu, digits);
                    } else if (kind == OutputKind::Polygon) {
                        out += "polygon: (";
                        const uint64_t start = polys->vertex_start[p];
                        const uint32_t n = polys->vertex_count[p];
                        for (uint32_t e = 0; e < n; ++e) {
                            if (e) out += ';';
                            const size_t idx = static_cast<size_t>(start) + e;
                            append_micron(out, ring_verts->x.at(idx), dbu, digits);
                            out += ',';
                            append_micron(out, ring_verts->y.at(idx), dbu, digits);
                        }
                    } else {
                        // Both endpoints: an edge item is a segment, and writing
                        // only its start would draw a degenerate point.
                        out += "edge: (";
                        append_micron(out, edges->x1.at(p), dbu, digits);
                        out += ',';
                        append_micron(out, edges->y1.at(p), dbu, digits);
                        out += ';';
                        append_micron(out, edges->x2.at(p), dbu, digits);
                        out += ',';
                        append_micron(out, edges->y2.at(p), dbu, digits);
                    }
                    out += ")</value>\n";
                    append_item_notes(out, notes, k, true);
                    out += "   </values>\n  </item>\n";
                }
            });
        }
        // Nothing of a failed wave reaches the file: the rethrow comes
        // before the write, so the report never carries half a wave.
        failure.rethrow();
        const auto t_write = std::chrono::steady_clock::now();
        for (size_t w = 0; w < here; ++w) {
            const std::string& part = formatted[w];
            if (!part.empty() &&
                std::fwrite(part.data(), 1, part.size(), m_items) !=
                    part.size()) {
                throw std::runtime_error("lyrdb: write failed on the items "
                                         "file " + m_items_path);
            }
        }
        const auto t_done = std::chrono::steady_clock::now();
        format_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                         t_write - t_format).count();
        write_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                        t_done - t_write).count();
    }

    if (!category_known) {
        m_categories.emplace_back(category_name, category_description);
    }
    m_total += emit_count;

    log::info(std::string("report: added ") + log::count(emit_count) + " " +
              output_kind_name(kind) + " items as '" + category_name +
              "' (" + log::count(chunks) + " chunks, " +
              log::count(threads) + " threads, format " +
              std::to_string(format_ns / 1000000) + " ms, write " +
              std::to_string(write_ns / 1000000) + " ms)");
    return emit_count;
}

size_t LyrdbReport::add_output_arrays(
        const hierarchy::LayoutDatabase& database,
        const std::string& category_name,
        const std::string& category_description,
        const uint32_t* poly_cell,
        const uint64_t* ring_off,
        const uint64_t* vert_off,
        const void* xs, const void* ys,
        bool wide,
        size_t n_poly,
        const ItemNotes& notes) {
    if (m_saved) {
        throw std::runtime_error(
            "lyrdb: cannot add a layer after save() -- the report is closed");
    }
    // A REPEATED CATEGORY MERGES, it does not refuse. Items name their
    // category by string, so a second layer under a name already declared
    // simply adds its items to it -- which is what KLayout does, and what
    // upstream decks rely on: the GF180 deck declares `ind_mk_angle` twice,
    // verbatim, and refusing it made a faithful port impossible. Only the
    // DECLARATION is deduplicated here; the first description wins, since
    // the category is already spelled out by the time the second arrives.
    bool category_known = false;
    for (const auto& existing : m_categories) {
        if (existing.first == category_name) {
            category_known = true;
            break;
        }
    }
    const int64_t dbu = database.dbu();
    const int digits = fraction_digits(dbu);
    const int32_t* x32 = wide ? nullptr : static_cast<const int32_t*>(xs);
    const int32_t* y32 = wide ? nullptr : static_cast<const int32_t*>(ys);
    const int64_t* x64 = wide ? static_cast<const int64_t*>(xs) : nullptr;
    const int64_t* y64 = wide ? static_cast<const int64_t*>(ys) : nullptr;

    {
        std::vector<hierarchy::CellId> mine(poly_cell,
                                            poly_cell + n_poly);
        std::sort(mine.begin(), mine.end());
        mine.erase(std::unique(mine.begin(), mine.end()), mine.end());
        std::vector<hierarchy::CellId> merged;
        merged.reserve(m_cells.size() + mine.size());
        std::set_union(m_cells.begin(), m_cells.end(),
                       mine.begin(), mine.end(),
                       std::back_inserter(merged));
        m_cells.swap(merged);
    }

    const int thread_count = m_threads;
    const size_t threads = static_cast<size_t>(thread_count);
    const size_t target_chunks = threads * 8u;
    const size_t chunk = std::max<size_t>(kLyrdbMinChunk,
        (n_poly + target_chunks - 1u) /
            std::max<size_t>(1u, target_chunks));
    const size_t chunks =
        (n_poly + chunk - 1u) / std::max<size_t>(1u, chunk);
    const size_t wave = threads * 2u;
    std::vector<std::string> formatted(wave);

    for (size_t base = 0; base < chunks; base += wave) {
        const size_t here = std::min(wave, chunks - base);
        const int64_t here_count = static_cast<int64_t>(here);
        common::RegionFailure failure;
#pragma omp parallel for schedule(dynamic, 1) num_threads(thread_count) if(here_count > 1)
        for (int64_t w = 0; w < here_count; ++w) {
            failure.guard([&] {
                const size_t c = base + static_cast<size_t>(w);
                const size_t begin = c * chunk;
                const size_t stop = std::min(begin + chunk, n_poly);
                std::string& out = formatted[static_cast<size_t>(w)];
                out.clear();
                out.reserve((stop - begin) * 128u);
                for (size_t p = begin; p < stop; ++p) {
                    out += "  <item>\n   <tags/>\n   <category>";
                    append_rdb_category_path(out, category_name);
                    out += "</category>\n   <cell>";
                    xml_escape_into(out, database.cell(poly_cell[p]).name);
                    out += "</cell>\n   <visited>false</visited>\n"
                           "   <multiplicity>1</multiplicity>\n"
                           "   <comment/>\n"
                           "   <image/>\n   <values>\n    <value>";
                    out += "polygon: (";
                    const uint64_t r0 = ring_off[p];
                    const uint64_t r1 = ring_off[p + 1];
                    for (uint64_t r = r0; r < r1; ++r) {
                        if (r != r0) out += '/';
                        const uint64_t v0 = vert_off[r];
                        const uint64_t v1 = vert_off[r + 1];
                        for (uint64_t v = v0; v < v1; ++v) {
                            if (v != v0) out += ';';
                            const int64_t px = wide ? x64[v]
                                : static_cast<int64_t>(x32[v]);
                            const int64_t py = wide ? y64[v]
                                : static_cast<int64_t>(y32[v]);
                            append_micron(out, px, dbu, digits);
                            out += ',';
                            append_micron(out, py, dbu, digits);
                        }
                    }
                    out += ")</value>\n";
                    append_item_notes(out, notes, p, true);
                    out += "   </values>\n  </item>\n";
                }
            });
        }
        failure.rethrow();
        for (size_t w = 0; w < here; ++w) {
            const std::string& part = formatted[w];
            if (!part.empty() &&
                std::fwrite(part.data(), 1, part.size(), m_items) !=
                    part.size()) {
                throw std::runtime_error(
                    "lyrdb: write failed on the items file " +
                    m_items_path);
            }
        }
    }

    if (!category_known) {
        m_categories.emplace_back(category_name, category_description);
    }
    m_total += n_poly;
    log::info(std::string("report: added ") + log::count(n_poly) +
              " polygon items (arrays) as '" + category_name + "'");
    return n_poly;
}

size_t LyrdbReport::add_output_edges(
        const hierarchy::LayoutDatabase& database,
        const std::string& category_name,
        const std::string& category_description,
        const uint32_t* edge_cell,
        const void* x1, const void* y1,
        const void* x2, const void* y2,
        bool wide,
        size_t n_edge,
        const ItemNotes& notes) {
    if (m_saved) {
        throw std::runtime_error(
            "lyrdb: cannot add a layer after save() -- the report is closed");
    }
    // A REPEATED CATEGORY MERGES, it does not refuse. Items name their
    // category by string, so a second layer under a name already declared
    // simply adds its items to it -- which is what KLayout does, and what
    // upstream decks rely on: the GF180 deck declares `ind_mk_angle` twice,
    // verbatim, and refusing it made a faithful port impossible. Only the
    // DECLARATION is deduplicated here; the first description wins, since
    // the category is already spelled out by the time the second arrives.
    bool category_known = false;
    for (const auto& existing : m_categories) {
        if (existing.first == category_name) {
            category_known = true;
            break;
        }
    }
    if (n_edge != 0 &&
        (x1 == nullptr || y1 == nullptr || x2 == nullptr || y2 == nullptr)) {
        throw std::invalid_argument("lyrdb: generated edge coordinate is null");
    }
    const RawEdgeColumns edges {edge_cell, {x1, y1, x2, y2}, wide};
    const auto mine = unique_edge_cells(database, edge_cell, n_edge);
    merge_edge_cells(m_cells, mine);
    const auto prologues = edge_item_prologues(
        database, category_name, mine, m_entities);
    const int64_t dbu = database.dbu();
    const EdgeWriteStats stats = emit_edge_arrays(
        m_items, m_items_path, edges, prologues, n_edge, m_threads,
        dbu, fraction_digits(dbu), notes);
    if (!category_known) {
        m_categories.emplace_back(category_name, category_description);
    }
    m_total += n_edge;
    log::info(std::string("report: added ") + log::count(n_edge) +
              " generated edge items as '" + category_name + "' (" +
              log::count(stats.chunks) + " chunks, " + log::count(m_threads) +
              " threads, format " + std::to_string(stats.format_ns / 1000000) +
              " ms, write " + std::to_string(stats.write_ns / 1000000) + " ms)");
    return n_edge;
}

size_t LyrdbReport::add_output_edge_pairs(
        const hierarchy::LayoutDatabase& database,
        const std::string& category_name,
        const std::string& category_description,
        const uint32_t* pair_cell,
        const void* ax1, const void* ay1, const void* ax2, const void* ay2,
        const void* bx1, const void* by1, const void* bx2, const void* by2,
        const uint8_t* symmetric,
        bool wide,
        size_t n_pair,
        const ItemNotes& notes) {
    if (m_saved) {
        throw std::runtime_error(
            "lyrdb: cannot add a layer after save() -- the report is closed");
    }
    bool category_known = false;
    for (const auto& existing : m_categories) {
        if (existing.first == category_name) {
            category_known = true;
            break;
        }
    }
    if (n_pair != 0 &&
        (ax1 == nullptr || ay1 == nullptr || ax2 == nullptr || ay2 == nullptr ||
         bx1 == nullptr || by1 == nullptr || bx2 == nullptr || by2 == nullptr)) {
        throw std::invalid_argument(
            "lyrdb: generated edge-pair coordinate is null");
    }
    const RawEdgePairColumns pairs {
        pair_cell, {ax1, ay1, ax2, ay2, bx1, by1, bx2, by2}, symmetric, wide};
    const auto mine = unique_edge_cells(database, pair_cell, n_pair);
    merge_edge_cells(m_cells, mine);
    // The pair prefix entity, declared once; the cell prologues are the
    // edge path's and are shared with it.
    bool have_p = false;
    for (const auto& entity : m_entities) {
        if (entity.first == "p") have_p = true;
    }
    if (!have_p) m_entities.emplace_back("p", "edge-pair: (");
    const auto prologues = edge_item_prologues(
        database, category_name, mine, m_entities);
    const int64_t dbu = database.dbu();
    const EdgeWriteStats stats = emit_edge_pair_arrays(
        m_items, m_items_path, pairs, prologues, n_pair, m_threads,
        dbu, fraction_digits(dbu), notes);
    if (!category_known) {
        m_categories.emplace_back(category_name, category_description);
    }
    m_total += n_pair;
    log::info(std::string("report: added ") + log::count(n_pair) +
              " generated edge-pair items as '" + category_name + "' (" +
              log::count(stats.chunks) + " chunks, " + log::count(m_threads) +
              " threads, format " + std::to_string(stats.format_ns / 1000000) +
              " ms, write " + std::to_string(stats.write_ns / 1000000) + " ms)");
    return n_pair;
}

// -------------------------------------------------------------------- save

size_t LyrdbReport::save(const hierarchy::LayoutDatabase& database,
                         bool hierarchical,
                         hierarchy::CellId top_cell) {
    if (m_saved) {
        throw std::runtime_error("lyrdb: save() called twice on " + m_path);
    }
    // The design tables ARE the hierarchy: no walk, no scene, no
    // expansion -- the open's registries carry everything the
    // <references> block states.
    const hierarchy::DesignRegistry* design =
        hierarchical ? &database.geometry().design : nullptr;

    const int64_t dbu = database.dbu();
    const int digits = fraction_digits(dbu);
    // THE CHOSEN TOP WINS. The file's first top cell is only the answer
    // when nothing chose: a run on cell 37 of a forty-top testbench file
    // is about cell 37, and a report naming cell 0 sends KLayout looking
    // for the markers in the wrong cell.
    if (top_cell == hierarchy::kInvalidCellId &&
        !database.top_cells().empty()) {
        top_cell = database.top_cells().front();
    }
    const std::string top =
        top_cell == hierarchy::kInvalidCellId
            ? std::string()
            : database.cells().at(top_cell).name;

    // THE CELL DAG FIRST, THE PLACEMENTS AFTER. Which cells are declared is
    // decided from the parent EDGES, one entry per distinct relation;
    // only then are the placements of those cells built. Doing it the other
    // way round -- expanding every array in the design and reading the
    // parents back off the expansion -- is how this used to find the closure,
    // and it meant the work was already done before anything knew how little
    // of it was wanted.
    std::unordered_map<hierarchy::CellId, std::vector<hierarchy::CellId>>
        parents_of;
    collect_parent_edges(design, parents_of);

    // EVERY CELL A REFERENCE NAMES MUST BE DECLARED. A <ref> whose <parent>
    // is not among the declared cells makes the whole report unloadable --
    // KLayout stops at the first one. Only cells carrying geometry were
    // collected, so any parent that holds none would break the file. Take the
    // transitive closure of parents.
    std::vector<hierarchy::CellId> declared = m_cells;
    std::unordered_set<hierarchy::CellId> is_declared(declared.begin(),
                                                      declared.end());
    for (size_t i = 0; i < declared.size(); ++i) {
        const auto edges = parents_of.find(declared[i]);
        if (edges == parents_of.end()) continue;
        for (const hierarchy::CellId parent : edges->second) {
            if (is_declared.insert(parent).second) declared.push_back(parent);
        }
    }

    std::unordered_map<hierarchy::CellId, PlacementSite> placements_of;
    collect_placements(design, is_declared, placements_of);

    // PARENTS BEFORE CHILDREN. The XML parser resolves each <parent> as it
    // reads it, so a cell must already be declared by the time something
    // references it -- alphabetical order does not guarantee that and the
    // load fails at the first violation. Emit in topological order, breaking
    // ties BY NAME so the report still does not depend on interning order
    // (R6). A cycle cannot occur in a cell DAG; if one somehow did, the
    // remainder is emitted by name rather than dropped.
    {
        std::vector<hierarchy::CellId> ordered;
        ordered.reserve(declared.size());
        std::unordered_map<hierarchy::CellId, bool> placed;
        std::vector<hierarchy::CellId> pending = declared;
        std::sort(pending.begin(), pending.end(),
                  [&](hierarchy::CellId l, hierarchy::CellId r) {
                      return database.cell(l).name < database.cell(r).name;
                  });
        bool progress = true;
        while (progress && ordered.size() < declared.size()) {
            progress = false;
            for (const hierarchy::CellId c : pending) {
                if (placed[c]) continue;
                bool parents_ready = true;
                // The EDGES, not the sites: the readiness question is "is
                // every cell that places c already emitted", which is a
                // property of the distinct parents. Asking it once per
                // placement re-walked all 495,326 sites of an IHP design on
                // every pass of this loop to learn the same 18,205 answers.
                const auto edges = parents_of.find(c);
                if (edges != parents_of.end()) {
                    for (const hierarchy::CellId parent : edges->second) {
                        if (parent != c && !placed[parent]) {
                            parents_ready = false;
                            break;
                        }
                    }
                }
                if (parents_ready) {
                    placed[c] = true;
                    ordered.push_back(c);
                    progress = true;
                }
            }
        }
        for (const hierarchy::CellId c : pending) {
            if (!placed[c]) ordered.push_back(c);
        }
        declared.swap(ordered);
    }

    std::string head = "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n";
    append_doctype(head, m_entities);
    head += "<report-database>\n <description>";
    xml_escape_into(head, m_title);
    head += "</description>\n <original-file>";
    xml_escape_into(head, database.source_path());
    head += "</original-file>\n <generator>davinci</generator>\n <top-cell>";
    xml_escape_into(head, top);
    head += "</top-cell>\n <tags>\n </tags>\n <categories>\n";
    // ONE CATEGORY PER LAYER, in the order the layers were added. This is
    // what makes a single report describe a whole run rather than one layer.
    for (const auto& category : m_categories) {
        head += "  <category>\n   <name>";
        xml_escape_into(head, category.first);
        head += "</name>\n   <description>";
        xml_escape_into(head, category.second);
        head += "</description>\n   <categories>\n"
                "   </categories>\n  </category>\n";
    }
    head += " </categories>\n <cells>\n";

    // WHAT A REFERENCE NEEDS FROM ITS VARIANT, FORMATTED ONCE PER VARIANT.
    //
    // Everything in a <ref> except its two coordinates is a pure function of
    // a variant id: the parent's XML-escaped cell name, and the placed
    // variant's linear part. A design has orders of magnitude fewer variants
    // than placements -- 2,199 behind 495,326 references on IHP OpenTestChip
    // -- so formatting them per reference produced a few thousand distinct
    // answers a million times over. The magnification and angle went through
    // snprintf("%g") twice per reference, which measured 11% of the run's
    // cycles across six libc printf symbols.
    //
    // FILLED LAZILY, because a report declares only the cells reachable from
    // one that carries an item, and formatting the variants of the rest would
    // trade one kind of waste for another. `ready` rather than an empty
    // string as the sentinel: a cell name has no guaranteed shape, and a
    // report should not depend on one being non-empty to stay correct.
    struct VariantText {
        std::string escaped_name;      // the variant's CELL name, escaped
        std::string transform_prefix;  // "r90 *1 ", "m0 *1 ", ...
        bool ready = false;
    };
    std::vector<VariantText> variant_text(
        design != nullptr ? design->variants.size() : 0u);
    const auto text_of = [&](uint32_t variant) -> const VariantText& {
        VariantText& text = variant_text.at(variant);
        if (!text.ready) {
            const hierarchy::CellTransRecord& record =
                design->variants.get(variant);
            xml_escape_into(text.escaped_name, database.cell(record.cell).name);
            text.transform_prefix =
                transform_prefix(design->variants.transform_of(variant));
            text.ready = true;
        }
        return text;
    };

    for (const hierarchy::CellId declared_cell : declared) {
        head += "  <cell>\n   <name>";
        // THE LAYOUT'S CELL NAME, not the registry's variant name. A variant
        // name is "<cell>_<transform summary>" -- an internal interning key.
        // Writing it named cells that do not exist, and where a layout had
        // already uniquified a cell to "Foo$1" the result was "Foo$1_I",
        // which KLayout rejects outright: '$' is its own name/variant
        // separator, so the report could not be loaded by the tool whose
        // format it targets. The orientation does not belong in the name in
        // any case -- each reference's <trans> carries it.
        xml_escape_into(head, database.cell(declared_cell).name);
        head += "</name>\n   <variant/>\n   <layout-name/>\n   <references>\n";
        const auto it = placements_of.find(declared_cell);
        if (it != placements_of.end() && design != nullptr) {
            // ONE reference: where this cell sits in its parent, once. The
            // parent carries its own, so the chain locates the cell; the
            // LAYOUT carries the repetitions, and always did.
            const PlacementSite& site = it->second;
            head += "    <ref>\n     <parent>";
            head += text_of(site.parent_variant).escaped_name;
            head += "</parent>\n     <trans>";
            head += text_of(site.ref_variant).transform_prefix;
            append_micron(head, site.x, dbu, digits);
            head += ",";
            append_micron(head, site.y, dbu, digits);
            head += "</trans>\n    </ref>\n";
        }
        head += "   </references>\n  </cell>\n";
    }
    head += " </cells>\n <items>\n";

    // The items are already on disk behind the header pad. When the
    // header fits the pad and the items reach kPromoteBytes, write the
    // header in place, blank the rest of the pad, append the tail, and
    // PROMOTE the items file by rename -- no byte copy. The copy path takes
    // a small report, an overfull header and a cross-device rename.
    const long items_end = m_items != nullptr ? std::ftell(m_items) : -1L;
    close_items();
    const uint64_t items_bytes =
        items_end > long(kHeadPad) ? uint64_t(items_end) - kHeadPad : 0u;

    bool promoted = false;
    if (head.size() <= kHeadPad && items_bytes >= kPromoteBytes) {
        std::unique_ptr<std::FILE, FileCloser> upd(
            std::fopen(m_items_path.c_str(), "r+b"));
        if (!upd) {
            throw std::runtime_error("lyrdb: cannot reopen items file " +
                                     m_items_path);
        }
        if (std::fwrite(head.data(), 1, head.size(), upd.get())
                != head.size()) {
            throw std::runtime_error("lyrdb: write failed on the header "
                                     "of " + m_items_path);
        }
        // the rest of the pad: blanks, the last one a newline
        const std::string blanks(size_t(64) << 10, ' ');
        size_t fill = kHeadPad - head.size();
        while (fill > 1) {
            const size_t n = std::min(fill - 1, blanks.size());
            if (std::fwrite(blanks.data(), 1, n, upd.get()) != n) {
                throw std::runtime_error("lyrdb: write failed on the header "
                                         "pad of " + m_items_path);
            }
            fill -= n;
        }
        if (fill == 1 && std::fputc('\n', upd.get()) == EOF) {
            throw std::runtime_error("lyrdb: write failed on the header "
                                     "pad of " + m_items_path);
        }
        if (std::fseek(upd.get(), 0, SEEK_END) != 0) {
            throw std::runtime_error("lyrdb: seek failed on " +
                                     m_items_path);
        }
        const std::string tail = " </items>\n</report-database>\n";
        if (std::fwrite(tail.data(), 1, tail.size(), upd.get())
                != tail.size()) {
            throw std::runtime_error("lyrdb: write failed on the tail "
                                     "of " + m_items_path);
        }
        upd.reset();
        if (std::rename(m_items_path.c_str(), m_path.c_str()) == 0) {
            promoted = true;
        }
    }

    if (!promoted) {
        std::unique_ptr<std::FILE, FileCloser> out(
            std::fopen(m_path.c_str(), "wb"));
        if (!out) {
            throw std::runtime_error("lyrdb: cannot open " + m_path);
        }
        if (std::fwrite(head.data(), 1, head.size(), out.get())
                != head.size()) {
            throw std::runtime_error("lyrdb: write failed on " + m_path);
        }
        {
            std::unique_ptr<std::FILE, FileCloser> src(
                std::fopen(m_items_path.c_str(), "rb"));
            if (!src) {
                throw std::runtime_error("lyrdb: cannot reopen items "
                                         "file " + m_items_path);
            }
            // skip the pad: the copy path re-emits the header itself
            if (std::fseek(src.get(), long(kHeadPad), SEEK_SET) != 0) {
                throw std::runtime_error("lyrdb: seek failed on " +
                                         m_items_path);
            }
            std::vector<char> buffer(size_t(std::clamp<uint64_t>(
                items_bytes, 1u, uint64_t(1) << 20)));
            for (;;) {
                const size_t got = std::fread(buffer.data(), 1,
                                              buffer.size(), src.get());
                if (got == 0) break;
                if (std::fwrite(buffer.data(), 1, got, out.get())
                        != got) {
                    throw std::runtime_error(
                        "lyrdb: write failed splicing items into " +
                        m_path);
                }
            }
        }
        std::remove(m_items_path.c_str());

        const std::string tail = " </items>\n</report-database>\n";
        if (std::fwrite(tail.data(), 1, tail.size(), out.get())
                != tail.size()) {
            throw std::runtime_error("lyrdb: write failed on " + m_path);
        }
    }

    m_saved = true;
    log::info("report: saved " + m_path + " (" + log::count(m_total) +
              " items, " + log::count(m_categories.size()) + " layers, " +
              log::count(declared.size()) + " cells" +
              (design != nullptr ? ", hierarchical" : ", no placements") + ")");
    return m_total;
}

namespace report_input {

using hierarchy::ColumnKind;
using hierarchy::projection::ProjectedColumns;
using hierarchy::projection::Options;

hierarchy::CellId first_top(const hierarchy::LayoutDatabase& db) {
    const auto& tops = db.top_cells();
    if (tops.empty())
        throw std::runtime_error("generated edge pairs need a settled top cell to be attributed to");
    const auto& cells = db.cells();
    const auto& name = cells.at(tops.front()).name;
    const auto first = std::find_if(cells.begin(), cells.begin() + tops.front(),
                                    [&](const auto& cell) { return cell.name == name; });
    return static_cast<hierarchy::CellId>(first - cells.begin());
}

static CheckedView contiguous(const TypedSpan& column) {
    auto view = column.view(column.kind(), column.width(), 0, column.length());
    if (view.length > 1 && view.stride != 1)
        throw std::invalid_argument("column is not contiguous");
    return view;
}

ProjectedColumns project(const hierarchy::PlacementTree& tree, const std::vector<TypedSpan>& columns,
                         int threads, const Options& options) {
    const auto x = contiguous(columns.at(0)), y = contiguous(columns.at(1));
    const auto start = contiguous(columns.at(2)), size = contiguous(columns.at(3));
    const auto owner = contiguous(columns.at(4));
    if (start.length != size.length || size.length != owner.length)
        throw std::invalid_argument("expand: start, size and owner need one entry per ring");
    if (x.length != y.length)
        throw std::invalid_argument("expand: x and y hold " + std::to_string(x.length) +
                                    " and " + std::to_string(y.length) + " vertices");
    if ((x.kind != ColumnKind::Int32 && x.kind != ColumnKind::Int64) || x.kind != y.kind ||
        start.kind != ColumnKind::Int64 || size.kind != ColumnKind::Int64 || owner.kind != ColumnKind::UInt32)
        throw std::invalid_argument("invalid placement column type");
    const hierarchy::FrameInput input{x.data, y.data, static_cast<const int64_t*>(start.data),
        static_cast<const int64_t*>(size.data), static_cast<const uint32_t*>(owner.data), x.length, size.length};
    return hierarchy::projection::project_rows(tree, input, x.kind == ColumnKind::Int32,
                                               nullptr, nullptr, threads, options, false);
}

Batch::Batch(OutputKind kind, const std::vector<TypedSpan>& columns) : kind_(kind) {
    const bool pair = kind == OutputKind::EdgePair;
    if (columns.size() != (pair ? 10 : 5))
        throw std::invalid_argument("invalid report column count");
    fields_.reserve(columns.size());
    std::transform(columns.begin(), columns.end(), std::back_inserter(fields_), contiguous);
    if (fields_[0].kind != ColumnKind::UInt32)
        throw std::invalid_argument("invalid report cell column");
}

bool Batch::lengths_valid() const noexcept {
    if (kind_ == OutputKind::Polygon)
        return fields_[1].length == size() + 1 && fields_[1].kind == ColumnKind::UInt64 &&
               fields_[2].kind == ColumnKind::UInt64;
    const auto end = kind_ == OutputKind::EdgePair ? fields_.end() - 1 : fields_.end();
    return std::all_of(fields_.begin() + 1, end, [&](const auto& v) { return v.length == size(); });
}

bool Batch::flags_valid() const noexcept {
    return kind_ != OutputKind::EdgePair || (fields_[9].length == size() && fields_[9].kind == ColumnKind::UInt8);
}

bool Batch::coordinate_type_valid() const noexcept {
    const bool polygon = kind_ == OutputKind::Polygon;
    const auto begin = fields_.begin() + (polygon ? 3 : 1);
    const auto end = fields_.end() - (kind_ == OutputKind::EdgePair ? 1 : 0);
    return (begin->kind == ColumnKind::Int32 || begin->kind == ColumnKind::Int64) &&
           std::all_of(begin, end, [&](const auto& v) { return v.kind == begin->kind; });
}

// The offsets a polygon batch reads must stay inside what they index. The maximum of each
// offset column settles the common case; only when it fails is the exact test run: the ring
// range of every non-empty polygon must end inside the ring table, and the vertex range of
// every ring such a polygon references must end inside both coordinate columns.
void Batch::check_polygon_offsets() const {
    const auto& ring_off = fields_[1];
    const auto& vert_off = fields_[2];
    if (vert_off.length == 0) throw std::out_of_range("Out of bounds on buffer access (axis 0)");
    const auto* rings = static_cast<const uint64_t*>(ring_off.data);
    const auto* verts = static_cast<const uint64_t*>(vert_off.data);
    const uint64_t ring_count = vert_off.length - 1;
    const uint64_t vertex_count = std::min(fields_[3].length, fields_[4].length);
    if (*std::max_element(rings, rings + ring_off.length) <= ring_count &&
        *std::max_element(verts, verts + vert_off.length) <= vertex_count)
        return;
    const size_t polygons = size();
    const auto non_empty = [&](size_t p) { return rings[p] < rings[p + 1]; };
    for (size_t p = 0; p < polygons; ++p)
        if (non_empty(p) && rings[p + 1] > ring_count)
            throw std::invalid_argument("ring_off points past the rings described by vert_off");
    std::vector<int64_t> referenced(ring_count + 1, 0);
    for (size_t p = 0; p < polygons; ++p) {
        if (!non_empty(p)) continue;
        ++referenced[rings[p]];
        --referenced[rings[p + 1]];
    }
    std::partial_sum(referenced.begin(), referenced.end(), referenced.begin());
    for (uint64_t r = 0; r < ring_count; ++r)
        if (referenced[r] > 0 && verts[r] < verts[r + 1] && verts[r + 1] > vertex_count)
            throw std::invalid_argument("vert_off points past the xs/ys vertices");
}

size_t Batch::write(LyrdbReport& report, const hierarchy::LayoutDatabase& db,
                    const std::string& category, const std::string& description, const ItemNotes& notes) const {
    const auto* cells = static_cast<const uint32_t*>(fields_[0].data);
    const auto p = [&](size_t i) { return fields_[i].data; };
    if (kind_ == OutputKind::Polygon) {
        // A closed report answers with its own refusal before any offset is read.
        if (fields_[2].length == 0 || !report.saved()) check_polygon_offsets();
        return report.add_output_arrays(db, category, description, cells,
            static_cast<const uint64_t*>(p(1)), static_cast<const uint64_t*>(p(2)),
            p(3), p(4), fields_[3].kind == ColumnKind::Int64, size(), notes);
    }
    const bool wide = fields_[1].kind == ColumnKind::Int64;
    if (kind_ == OutputKind::Edge)
        return report.add_output_edges(db, category, description, cells, p(1), p(2), p(3), p(4), wide, size(), notes);
    return report.add_output_edge_pairs(db, category, description, cells, p(1), p(2), p(3), p(4),
        p(5), p(6), p(7), p(8), static_cast<const uint8_t*>(p(9)), wide, size(), notes);
}

Route route(OutputKind kind, bool generated) noexcept {
    switch (kind) {
        case OutputKind::Polygon: return generated ? Route::Polygons : Route::Stored;
        case OutputKind::Edge: return generated ? Route::Edges : Route::Stored;
        case OutputKind::EdgePair: return Route::Pairs;
    }
    return Route::Stored;
}

} // namespace report_input

} // namespace davinci::io
