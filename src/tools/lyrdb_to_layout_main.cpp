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

// davinci-lyrdb2layout -- turn a .lyrdb report back into a layout,
// GDSII or OASIS.
//
// WHY THIS IS A PROGRAM AND NOT A LIBRARY CALL
//
// The same conversion done through a general-purpose layout library needs
// 10.3 GB of heap and 143 s for a 4.1 GB report, because loading a report
// builds one object per item before any of them is written, and building the
// output builds another. Neither structure is needed: the report is read
// once and the layout is written once.
//
// So this holds NO report, NO layout, and NOT EVEN THE COORDINATES.
//
// THE REPORT IS NEVER MAPPED, on the same principle as the GDS and OASIS
// readers: io::probe_lyrdb streams it through a 1 MiB window and keeps only
// a span per marker -- 20 bytes -- then the write SEEKS back for the markers
// of one cell at a time. Mapping it instead put 4.56 GB of file pages in the
// resident set, which is memory the machine cannot use for anything else
// while the run holds it; streaming leaves that at the window size.
//
// The seeks are cheap because the writer emits items grouped by category and
// then by cell, so a cell's markers on one layer are already contiguous in
// the file: spans are sorted and COALESCED into runs, and one read serves a
// run rather than one read serving a polygon.
//
// THE PLACEMENTS COME FROM THE ORIGINAL LAYOUT, NOT FROM THE REPORT.
//
// A .lyrdb <ref> is a CONTEXT, not a census: KLayout's writer inserts one
// only if a cell has none, and davinci's writer does the same. Rebuilding a
// tree from the report's references would place every cell exactly once and
// lose every repetition. The original layout is probed for its cell tree and
// that tree is reproduced -- same cells, same instances, arrays still
// unexpanded -- with the report's markers as the geometry. Nothing is
// flattened.
//
// EITHER FORMAT, AND THE CHOICE MATTERS. GDS caps a boundary at 8,190
// points, so a marker past it is fractured into pieces that tile it: the
// area survives but the polygon count does not. OASIS has no such cap and
// writes every ring whole, which is what a comparison against the original
// wants -- and the file is smaller. --format picks one; without it the
// suffix of --out does (.oas/.oasis -> OASIS, anything else -> GDS).
//
// PARALLEL, WITHOUT MAKING THE OUTPUT DEPEND ON THE THREAD COUNT. The
// markers of one cell split into fixed span chunks; each worker seeks to
// its own chunk, parses it and ENCODES IT INTO A PRIVATE BUFFER, and an
// ordered section splices those buffers into the file in chunk order.
// Records for a polygon are self-contained in both formats, so the bytes a
// worker produces do not depend on which worker produced them (R6).
//
// THE ONE THING THAT CAN STILL DIFFER BETWEEN TWO RUNS IS THE CLOCK. A GDS
// library header carries a timestamp to the second, so two conversions of
// the same report a second apart differ in those twelve bytes and no others
// -- which was once read as a threading race. SOURCE_DATE_EPOCH in the
// environment, a decimal count of seconds since the epoch, pins the stamp
// and makes the file byte-reproducible; unset, the clock is used as it
// always was. OASIS output has no timestamp. See io/gds_writer.cpp.
//
//   davinci-lyrdb2layout --report x.lyrdb --layout orig.gds --out res.oas
//                        [--format gds|oasis] [--layer-offset 10000]
//                        [--cell-prefix DVRES_] [--jobs N] [--quiet]

#include <omp.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "hierarchy/cell_layer_decoder.hpp"
#include "hierarchy/layer_reader.hpp"
#include "hierarchy/layout_database.hpp"
#include "io/gds_writer.hpp"
#include "io/layout_probe.hpp"
#include "io/lyrdb_probe.hpp"
#include "io/oasis_writer.hpp"

namespace {

using davinci::hierarchy::CellId;
using davinci::hierarchy::InstanceRef;
using davinci::hierarchy::LayoutDatabase;

enum class OutputFormat { Gds, Oasis };

struct Options {
    std::string report;
    std::string layout;
    std::string out;
    std::string format;         // empty: decide from the --out suffix
    int64_t layer_offset = 10000;
    std::string cell_prefix = "DVRES_";
    unsigned jobs = 0;          // 0 means "hardware concurrency"
    bool quiet = false;
    // A report with no markers is REFUSED by default, because that is what a
    // failed read looks like from here and an empty layout reads downstream as
    // "this design is clean". A caller that can tell the difference -- a sweep
    // whose next step XORs the result against the original, so an unjustified
    // emptiness turns into a difference rather than a pass -- asks for it.
    bool allow_empty = false;
};

void print_usage(std::FILE* stream, const char* argv0) {
    std::fprintf(stream, "usage: %s --report <x.lyrdb> --layout "
                 "<original> --out <res.gds|res.oas>\n"
                 "            [--format gds|oasis] [--layer-offset N] "
                 "[--cell-prefix S]\n"
                 "            [--jobs N] [--quiet] [--allow-empty]\n"
                 "\n"
                 "SOURCE_DATE_EPOCH=<seconds since the epoch> in the "
                 "environment pins the GDS\nlibrary timestamp, for "
                 "byte-reproducible output; OASIS carries none.\n",
                 argv0);
}

[[noreturn]] void usage_error(const char* argv0, const std::string& problem) {
    std::fprintf(stderr, "%s\n\n", problem.c_str());
    print_usage(stderr, argv0);
    std::exit(2);
}

// --format wins; without it the suffix decides, and GDS is the default for
// a name that says nothing.
[[nodiscard]] OutputFormat resolve_format(const Options& options) {
    if (!options.format.empty()) {
        if (options.format == "gds" || options.format == "gdsii") {
            return OutputFormat::Gds;
        }
        if (options.format == "oasis" || options.format == "oas") {
            return OutputFormat::Oasis;
        }
        throw std::runtime_error("--format must be gds or oasis, not '" +
                                 options.format + "'");
    }
    const size_t dot = options.out.find_last_of('.');
    if (dot != std::string::npos) {
        std::string suffix = options.out.substr(dot + 1);
        for (char& c : suffix) c = static_cast<char>(std::tolower(c));
        if (suffix == "oas" || suffix == "oasis") return OutputFormat::Oasis;
    }
    return OutputFormat::Gds;
}

struct LayerKey {
    int32_t layer = 0;
    int32_t datatype = 0;
};

// "layer_8_0" -> {8, 0}. A category that does not parse is an ERROR rather
// than something to skip: dropping one silently loses a whole layer while
// every remaining number stays self-consistent.
[[nodiscard]] bool parse_category(std::string_view name, LayerKey& out) {
    constexpr std::string_view kPrefix = "layer_";
    if (name.size() <= kPrefix.size() ||
        name.compare(0, kPrefix.size(), kPrefix) != 0) {
        return false;
    }
    const size_t split = name.rfind('_');
    if (split == std::string_view::npos || split < kPrefix.size()) return false;
    const std::string_view layer_text =
        name.substr(kPrefix.size(), split - kPrefix.size());
    const std::string_view type_text = name.substr(split + 1);
    int32_t layer = 0, datatype = 0;
    const auto a = std::from_chars(layer_text.data(),
                                   layer_text.data() + layer_text.size(), layer);
    const auto b = std::from_chars(type_text.data(),
                                   type_text.data() + type_text.size(), datatype);
    if (a.ec != std::errc {} || b.ec != std::errc {}) return false;
    out = LayerKey {layer, datatype};
    return true;
}

// MICRONS BACK TO DATABASE UNITS, EXACTLY AND WITHOUT A FLOAT.
//
// Reads "[+-]whole[.fraction]" (microns) and returns in `out` the NEAREST
// whole number of database units, ties away from zero; false when the text is
// not such a number or the value does not fit. Integer arithmetic only --
// never strtod, which would put a float upstream of every coordinate this
// program emits:
//
//   -25.930 at 200 units/um  ->  -(25 * 200 + round(930 * 200 / 1000)) = -5186
//
// Rounding (not truncating) is what makes any digit count land exactly: the
// writer prints a dbu of the form 2^a * 5^b exactly, and every other dbu to
// within 1/10 of a unit -- 0.00033 at 3000 units/um is 0.99 units, read as 1.
// Truncating read that as 0, and read 0.0002 (a unit at 4000/um printed with
// too few digits) as 0 too.
//
// Bounded: at most 18 digits of whole part and 18 of fraction are accepted
// (past them the text is refused, never accumulated -- an unbounded
// accumulator wrapped and, at 64+ fraction digits, made the digit-scaling
// loop spin forever), and every product is checked.
// O(length of the text).
[[nodiscard]] bool micron_to_dbu(std::string_view text, int64_t units_per_micron,
                                 int64_t& out) {
    constexpr int kMaxDigits = 18;
    if (text.empty() || units_per_micron <= 0) return false;
    size_t i = 0;
    bool negative = false;
    if (text[0] == '-') { negative = true; i = 1; }
    else if (text[0] == '+') { i = 1; }

    int64_t whole = 0;
    int whole_digits = 0;
    for (; i < text.size() && text[i] != '.'; ++i) {
        if (text[i] < '0' || text[i] > '9') return false;
        if (++whole_digits > kMaxDigits) return false;
        whole = whole * 10 + (text[i] - '0');
    }
    int64_t fraction = 0;
    int64_t fraction_scale = 1;   // 10^(fraction digits)
    int fraction_digits = 0;
    if (i < text.size() && text[i] == '.') {
        for (++i; i < text.size(); ++i) {
            if (text[i] < '0' || text[i] > '9') return false;
            if (++fraction_digits > kMaxDigits) return false;
            fraction = fraction * 10 + (text[i] - '0');
            fraction_scale *= 10;
        }
    }
    if (whole_digits == 0 && fraction_digits == 0) return false;

    // whole * units_per_micron, checked; then the fraction's share, rounded:
    // fraction < 10^18 and units_per_micron < 2^63, so the 128-bit product
    // and its doubling cannot overflow.
    int64_t value = 0;
    if (__builtin_mul_overflow(whole, units_per_micron, &value)) return false;
    using u128 = unsigned __int128;
    const u128 share = static_cast<u128>(fraction) * static_cast<u128>(units_per_micron);
    const u128 rounded = (2 * share + static_cast<u128>(fraction_scale)) /
                         (2 * static_cast<u128>(fraction_scale));
    if (rounded > static_cast<u128>(std::numeric_limits<int64_t>::max())) return false;
    if (__builtin_add_overflow(value, static_cast<int64_t>(rounded), &value)) return false;
    out = negative ? -value : value;
    return true;
}

// One ring "x,y;x,y;..." -> vertices, appended to the caller's buffers. False
// when a point does not parse or a coordinate does not fit the int32 the
// output formats store (the caller counts the value as unread).
[[nodiscard]] bool parse_ring(std::string_view body,
                              int64_t units_per_micron,
                              std::vector<int32_t>& xs,
                              std::vector<int32_t>& ys) {
    size_t cursor = 0;
    const size_t before = xs.size();
    while (cursor < body.size()) {
        size_t semi = body.find(';', cursor);
        if (semi == std::string_view::npos) semi = body.size();
        const std::string_view point = body.substr(cursor, semi - cursor);
        const size_t comma = point.find(',');
        if (comma == std::string_view::npos) return false;
        int64_t x = 0, y = 0;
        if (!micron_to_dbu(point.substr(0, comma), units_per_micron, x) ||
            !micron_to_dbu(point.substr(comma + 1), units_per_micron, y)) {
            return false;
        }
        constexpr int64_t kLow = std::numeric_limits<int32_t>::min();
        constexpr int64_t kHigh = std::numeric_limits<int32_t>::max();
        if (x < kLow || x > kHigh || y < kLow || y > kHigh) return false;
        xs.push_back(static_cast<int32_t>(x));
        ys.push_back(static_cast<int32_t>(y));
        cursor = semi + 1;
    }
    return xs.size() - before >= 3u;
}

// "polygon: (hull)" or "polygon: (hull/hole1/hole2...)" -> vertices.
// GDS boundaries carry no holes, so a holed marker is KEYHOLED: the
// hull ring, then for each hole a zero-width slit from the hull's
// first vertex to the hole, around the hole, and back. Coincident
// slit edges cancel under even-odd/winding rules, so the covered area
// is exactly hull minus holes.
[[nodiscard]] bool parse_polygon_value(std::string_view value,
                                       int64_t units_per_micron,
                                       std::vector<int32_t>& xs,
                                       std::vector<int32_t>& ys) {
    const size_t open = value.find('(');
    const size_t close = value.rfind(')');
    if (open == std::string_view::npos || close == std::string_view::npos ||
        close <= open) {
        return false;
    }
    const std::string_view all = value.substr(open + 1, close - open - 1);
    xs.clear();
    ys.clear();
    size_t ring_start = 0;
    bool first = true;
    int32_t hx = 0, hy = 0;
    while (ring_start <= all.size()) {
        size_t slash = all.find('/', ring_start);
        if (slash == std::string_view::npos) slash = all.size();
        const std::string_view body =
            all.substr(ring_start, slash - ring_start);
        if (first) {
            if (!parse_ring(body, units_per_micron, xs, ys)) {
                return false;
            }
            hx = xs.front();
            hy = ys.front();
            first = false;
        } else {
            // slit out, the hole ring, slit back, close on the hull
            xs.push_back(hx);
            ys.push_back(hy);
            const size_t hole_at = xs.size();
            if (!parse_ring(body, units_per_micron, xs, ys)) {
                return false;
            }
            xs.push_back(xs[hole_at]);
            ys.push_back(ys[hole_at]);
            xs.push_back(hx);
            ys.push_back(hy);
        }
        if (slash == all.size()) break;
        ring_start = slash + 1;
    }
    return xs.size() >= 3u;
}

// THE TWO OUTPUTS, BEHIND ONE SHAPE. Each names the block encoder its
// format uses, so the conversion below is written once and instantiated
// twice -- no virtual call in a loop that runs tens of millions of times.
struct GdsSink {
    using Block = davinci::io::GdsPolygonBlock;

    GdsSink(const std::string& path, int64_t units_per_micron)
        : writer(path, units_per_micron, "DVRESULTS") {}

    void begin_cell(const std::string& name) { writer.begin_cell(name); }
    void end_cell() { writer.end_cell(); }

    void splice(const std::vector<uint8_t>& bytes, const Block& block) {
        writer.write_block(bytes, block.polygons(), block.records(),
                           block.fractured());
    }

    void placement(const std::string& child, const InstanceRef& instance) {
        davinci::io::GdsInstance out {};
        out.x = instance.origin.x;
        out.y = instance.origin.y;
        out.mirror_x = instance.x_reflection_flag();
        out.angle_degrees = instance.angle_degrees;
        out.magnification = instance.magnification;
        out.columns = instance.repetition.columns;
        out.rows = instance.repetition.rows;
        out.column_step_x = instance.repetition.column_step_x;
        out.column_step_y = instance.repetition.column_step_y;
        out.row_step_x = instance.repetition.row_step_x;
        out.row_step_y = instance.repetition.row_step_y;
        writer.write_instance(child, out);
    }

    void finish() { writer.finish(); polygons = writer.polygons_written();
                    fractured = writer.fractured(); }

    davinci::io::GdsWriter writer;
    uint64_t polygons = 0;
    uint64_t fractured = 0;
};

struct OasisSink {
    using Block = davinci::io::OasisPolygonBlock;

    OasisSink(const std::string& path, int64_t units_per_micron)
        : writer(path, units_per_micron, 1) {}

    void begin_cell(const std::string& name) { writer.begin_cell(name); }
    // OASIS has no cell terminator: a cell runs to the next CELL or to END.
    void end_cell() {}

    void splice(const std::vector<uint8_t>& bytes, const Block& block) {
        writer.write_block(bytes, block.polygons());
    }

    void placement(const std::string& child, const InstanceRef& instance) {
        davinci::io::OasisPlacement out {};
        out.x = instance.origin.x;
        out.y = instance.origin.y;
        out.mirror_x = instance.x_reflection_flag();
        out.angle_degrees = instance.angle_degrees;
        out.magnification = instance.magnification;
        out.columns = instance.repetition.columns;
        out.rows = instance.repetition.rows;
        out.column_step_x = instance.repetition.column_step_x;
        out.column_step_y = instance.repetition.column_step_y;
        out.row_step_x = instance.repetition.row_step_x;
        out.row_step_y = instance.repetition.row_step_y;
        writer.write_placement(child, out);
    }

    void finish() { polygons = writer.close(); }

    davinci::io::OasisWriter writer;
    uint64_t polygons = 0;
    uint64_t fractured = 0;      // OASIS has no vertex cap to fracture at
};

// A gap this small is cheaper to read through than to seek over.
constexpr uint64_t kCoalesceGap = 1u << 16;
constexpr uint64_t kMaxRun = 8u << 20;
// Markers per work item: long enough that a worker's reads are runs and
// not seeks, short enough that the blocks in flight -- one per thread --
// stay a few megabytes each.
constexpr size_t kChunkSpans = 1u << 16;

template <typename Sink>
void convert(Sink& sink, const Options& options, unsigned jobs,
             const LayoutDatabase& database, davinci::io::LyrdbProbe& report,
             const std::vector<LayerKey>& layer_of_category,
             int64_t units_per_micron,
             uint64_t& runs, uint64_t& written_instances) {
    using Block = typename Sink::Block;

    // One report handle per worker: a handle is an fd and a window, and two
    // workers seeking the same one would read each other's bytes.
    std::vector<std::unique_ptr<davinci::io::LyrdbReader>> readers(jobs);
    std::vector<InstanceRef> instances;

    // Spans [k0,k1) -> encoded records, on whichever thread calls it.
    const auto encode = [&](size_t k0, size_t k1, unsigned slot,
                            Block& block, uint64_t& local_runs,
                            uint64_t& local_unparsed) {
        if (!readers[slot]) {
            readers[slot] =
                std::make_unique<davinci::io::LyrdbReader>(options.report);
        }
        davinci::io::LyrdbReader& reader = *readers[slot];
        std::vector<int32_t> vertex_x, vertex_y;
        size_t at = k0;
        while (at < k1) {
            // Grow a run of spans that can be fetched in one read.
            const size_t run_begin = at;
            const uint64_t lo = report.spans[at].offset;
            uint64_t hi = lo + report.spans[at].length;
            ++at;
            while (at < k1 && report.spans[at].offset >= hi &&
                   report.spans[at].offset - hi < kCoalesceGap &&
                   (report.spans[at].offset + report.spans[at].length - lo)
                       < kMaxRun) {
                hi = report.spans[at].offset + report.spans[at].length;
                ++at;
            }
            const std::string_view block_bytes =
                reader.read(lo, static_cast<size_t>(hi - lo));
            if (block_bytes.size() != hi - lo) {
                throw std::runtime_error(
                    "report is shorter than the probe said -- it changed "
                    "while this ran");
            }
            ++local_runs;

            for (size_t k = run_begin; k < at; ++k) {
                const davinci::io::LyrdbSpan& span = report.spans[k];
                const std::string_view value =
                    block_bytes.substr(span.offset - lo, span.length);
                if (!parse_polygon_value(value, units_per_micron,
                                         vertex_x, vertex_y)) {
                    ++local_unparsed;
                    continue;
                }
                const LayerKey& key = layer_of_category[span.category];
                block.polygon(
                    static_cast<int32_t>(key.layer + options.layer_offset),
                    key.datatype, vertex_x.data(), vertex_y.data(),
                    vertex_x.size());
            }
        }
    };

    size_t at = 0;
    for (size_t id = 0; id < database.cells().size(); ++id) {
        sink.begin_cell(options.cell_prefix +
                        database.cell(static_cast<CellId>(id)).name);

        const size_t first = at;
        while (at < report.spans.size() && report.spans[at].cell == id) ++at;
        const size_t count = at - first;

        if (count > 0 && (jobs <= 1 || count <= kChunkSpans)) {
            std::vector<uint8_t> bytes;
            Block block(bytes);
            uint64_t local_runs = 0, local_unparsed = 0;
            encode(first, at, 0, block, local_runs, local_unparsed);
            sink.splice(bytes, block);
            runs += local_runs;
            report.unparsed_values += local_unparsed;
        } else if (count > 0) {
            const size_t chunks = (count + kChunkSpans - 1) / kChunkSpans;
            uint64_t total_runs = 0, total_unparsed = 0;
            std::string failure;
            // schedule(static,1) with an ordered splice is a pipeline: a
            // worker runs at most jobs chunks ahead of the file, which is
            // what bounds the memory the blocks in flight can take.
#pragma omp parallel for ordered schedule(static, 1) \
    num_threads(static_cast<int>(jobs)) \
    reduction(+ : total_runs, total_unparsed)
            for (size_t c = 0; c < chunks; ++c) {
                std::vector<uint8_t> bytes;
                Block block(bytes);
                uint64_t local_runs = 0, local_unparsed = 0;
                bool encoded = false;
                try {
                    encode(first + c * kChunkSpans,
                           std::min(at, first + (c + 1) * kChunkSpans),
                           static_cast<unsigned>(omp_get_thread_num()),
                           block, local_runs, local_unparsed);
                    encoded = true;
                } catch (const std::exception& error) {
#pragma omp critical
                    if (failure.empty()) failure = error.what();
                }
#pragma omp ordered
                {
                    // An exception cannot cross the region, so a failed
                    // chunk drops out here and the throw comes after.
                    if (encoded && failure.empty()) {
                        try {
                            sink.splice(bytes, block);
                        } catch (const std::exception& error) {
#pragma omp critical
                            if (failure.empty()) failure = error.what();
                        }
                    }
                }
                total_runs += local_runs;
                total_unparsed += local_unparsed;
            }
            if (!failure.empty()) throw std::runtime_error(failure);
            runs += total_runs;
            report.unparsed_values += total_unparsed;
        }

        // The open routed every record into the design tables and freed
        // the per-cell copies, so record-shaped rows come back FROM the
        // tables -- never from a second file decode (whose OASIS half
        // was stripped at open).
        instances.clear();
        davinci::hierarchy::reconstruct_cell_instances(
            database, static_cast<CellId>(id), instances);
        for (const InstanceRef& instance : instances) {
            if (instance.child >= database.cells().size()) continue;
            sink.placement(
                options.cell_prefix + database.cell(instance.child).name,
                instance);
            ++written_instances;
        }
        sink.end_cell();
    }
    sink.finish();
}

} // namespace

int main(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) usage_error(argv[0], std::string(name) + " needs a value");
            return argv[++i];
        };
        if (arg == "--report") options.report = next("--report");
        else if (arg == "--layout") options.layout = next("--layout");
        else if (arg == "--out") options.out = next("--out");
        else if (arg == "--format") options.format = next("--format");
        else if (arg == "--layer-offset")
            options.layer_offset = std::stoll(next("--layer-offset"));
        else if (arg == "--cell-prefix") options.cell_prefix = next("--cell-prefix");
        else if (arg == "--jobs")
            options.jobs = static_cast<unsigned>(std::stoul(next("--jobs")));
        else if (arg == "--quiet") options.quiet = true;
        else if (arg == "--allow-empty") options.allow_empty = true;
        else if (arg == "-h" || arg == "--help") {
            print_usage(stdout, argv[0]);
            return 0;
        } else usage_error(argv[0], "unknown option: " + arg);
    }
    if (options.report.empty() || options.layout.empty() || options.out.empty()) {
        usage_error(argv[0], "--report, --layout and --out are all required");
    }

    try {
        unsigned jobs = options.jobs;
        if (jobs == 0) jobs = std::max(1u, std::thread::hardware_concurrency());
        const OutputFormat format_out = resolve_format(options);

        // 1. THE ORIGINAL'S TREE. Probing reads the cell table and each
        //    cell's byte span; it decodes no geometry, which is why a 1.7 GB
        //    layout costs a fraction of a second here.
        const davinci::io::LayoutFormat format =
            davinci::io::detect_layout_format(options.layout);
        LayoutDatabase database =
            (format == davinci::io::LayoutFormat::Oasis)
                ? LayoutDatabase::probe_oasis(options.layout)
                : LayoutDatabase::probe_file(options.layout);

        const int64_t units_per_micron = database.dbu();

        // 2. THE REPORT, STREAMED. Nothing is mapped and no geometry is kept.
        davinci::io::LyrdbProbe report =
            davinci::io::probe_lyrdb(options.report, jobs);
        if (report.spans.empty() && !options.allow_empty) {
            throw std::runtime_error(
                "report holds no markers: " + options.report +
                " -- pass --allow-empty if an empty report is a legitimate "
                "result here and the caller can prove it");
        }
        if (report.spans.empty() && !options.quiet) {
            std::fprintf(stderr, "[davinci] report holds no markers; writing an "
                         "empty result layout as asked\n");
        }

        // Categories to layers, and the report's cells to the layout's.
        std::vector<LayerKey> layer_of_category(report.categories.size());
        for (size_t i = 0; i < report.categories.size(); ++i) {
            if (!parse_category(report.categories[i], layer_of_category[i])) {
                throw std::runtime_error(
                    "report category does not name a layer: '" +
                    report.categories[i] +
                    "' -- expected layer_<layer>_<datatype>");
            }
        }
        std::vector<uint32_t> cell_of_report(report.cells.size());
        for (size_t i = 0; i < report.cells.size(); ++i) {
            const CellId id = database.find_cell(report.cells[i]);
            if (id == davinci::hierarchy::kInvalidCellId) {
                throw std::runtime_error(
                    "report names a cell the ORIGINAL LAYOUT does not have: " +
                    report.cells[i] +
                    " -- the report and the layout are not the same design");
            }
            cell_of_report[i] = static_cast<uint32_t>(id);
        }

        // 3. SORT BY (layout cell, file offset). Sorting the spans replaces a
        //    vector-of-vectors index and leaves each cell's markers in the
        //    order the file had them, so the output does not depend on how
        //    many workers probed (R6). Ascending offsets within a cell are
        //    also what makes the runs below long.
        for (auto& span : report.spans) span.cell = cell_of_report[span.cell];
        std::sort(report.spans.begin(), report.spans.end(),
                  [](const davinci::io::LyrdbSpan& a,
                     const davinci::io::LyrdbSpan& b) {
                      if (a.cell != b.cell) return a.cell < b.cell;
                      return a.offset < b.offset;
                  });

        // 4. WRITE, one cell at a time, seeking back for its markers --
        //    every cell's markers in parallel, spliced in chunk order.
        uint64_t written_instances = 0, runs = 0, polygons = 0, fractured = 0;
        if (format_out == OutputFormat::Oasis) {
            OasisSink sink(options.out, units_per_micron);
            convert(sink, options, jobs, database, report, layer_of_category,
                    units_per_micron, runs, written_instances);
            polygons = sink.polygons;
            fractured = sink.fractured;
        } else {
            GdsSink sink(options.out, units_per_micron);
            convert(sink, options, jobs, database, report, layer_of_category,
                    units_per_micron, runs, written_instances);
            polygons = sink.polygons;
            fractured = sink.fractured;
        }

        // A value that could not be read is a hole in the output, so it is
        // reported as a failure AFTER the file is closed -- the partial file
        // is more use to whoever debugs it than no file at all.
        if (report.unparsed_values > 0) {
            throw std::runtime_error(
                std::to_string(report.unparsed_values) +
                " report value(s) could not be read as a polygon -- " +
                options.out + " is missing that geometry");
        }

        if (!options.quiet) {
            // `skipped` counts the text and float values beside the
            // geometry -- what a density marker says about its window.
            // They are not markers and never were geometry to lose.
            std::printf("IN  %s  items=%llu markers=%zu categories=%zu "
                        "skipped=%llu streamed=%.1f MB\n",
                        options.report.c_str(),
                        static_cast<unsigned long long>(report.items),
                        report.spans.size(), report.categories.size(),
                        static_cast<unsigned long long>(
                            report.skipped_values),
                        static_cast<double>(report.bytes_read) / 1e6);
            std::printf("OUT %s  format=%s polygons=%llu instances=%llu "
                        "cells=%zu fractured=%llu runs=%llu jobs=%u "
                        "dbu=%lld\n",
                        options.out.c_str(),
                        format_out == OutputFormat::Oasis ? "oasis" : "gds",
                        static_cast<unsigned long long>(polygons),
                        static_cast<unsigned long long>(written_instances),
                        database.cells().size(),
                        static_cast<unsigned long long>(fractured),
                        static_cast<unsigned long long>(runs), jobs,
                        static_cast<long long>(units_per_micron));
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ERROR %s\n", error.what());
        return 1;
    }
}
