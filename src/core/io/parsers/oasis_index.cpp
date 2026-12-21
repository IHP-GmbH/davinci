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

#include "common/checked_math.hpp"
#include "io/layout_probe.hpp"
#include "io/stream_reader.hpp"
#include "io/parsers/oasis_index.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace davinci::io::parsers::oasis {

namespace {

constexpr double kTransformEps = 1e-12;
constexpr double kPi = 3.14159265358979323846;

enum class Direction : uint8_t {
    E = 0,
    N = 1,
    W = 2,
    S = 3,
    NE = 4,
    NW = 5,
    SW = 6,
    SE = 7,
};

struct ModalState {
    bool absolute_pos = true;
    uint32_t layer = 0;
    uint32_t datatype = 0;
    uint32_t textlayer = 0;
    uint32_t texttype = 0;
    // The last text string used, so a TEXT record that omits its string
    // repeats the previous one -- OASIS modal state, same as layer and
    // position. kInvalidIndex until a record supplies one.
    uint32_t text_string_index = kInvalidIndex;
    common::Point placement_pos {0, 0};
    common::Point text_pos {0, 0};
    common::Point geom_pos {0, 0};
    common::Point geom_dim {0, 0};
    uint32_t repetition_index = 0;
    uint32_t polygon_point_list_index = 0;
    uint32_t path_point_list_index = 0;
    int64_t path_halfwidth = 0;
    int64_t path_extension_start = 0;
    int64_t path_extension_end = 0;
    uint8_t ctrapezoid_type = 0;
    int64_t circle_radius = 0;
    PlacementTarget placement_target {};
};

[[nodiscard]] std::string record_name(uint8_t raw) {
    switch (static_cast<OasisRecord>(raw)) {
        case OasisRecord::PAD: return "PAD";
        case OasisRecord::END: return "END";
        case OasisRecord::CELLNAME_IMPLICIT: return "CELLNAME_IMPLICIT";
        case OasisRecord::CELLNAME: return "CELLNAME";
        case OasisRecord::TEXTSTRING_IMPLICIT: return "TEXTSTRING_IMPLICIT";
        case OasisRecord::TEXTSTRING: return "TEXTSTRING";
        case OasisRecord::PROPNAME_IMPLICIT: return "PROPNAME_IMPLICIT";
        case OasisRecord::PROPNAME: return "PROPNAME";
        case OasisRecord::PROPSTRING_IMPLICIT: return "PROPSTRING_IMPLICIT";
        case OasisRecord::PROPSTRING: return "PROPSTRING";
        case OasisRecord::LAYERNAME_DATA: return "LAYERNAME_DATA";
        case OasisRecord::LAYERNAME_TEXT: return "LAYERNAME_TEXT";
        case OasisRecord::CELL_REF_NUM: return "CELL_REF_NUM";
        case OasisRecord::CELL: return "CELL";
        case OasisRecord::XYABSOLUTE: return "XYABSOLUTE";
        case OasisRecord::XYRELATIVE: return "XYRELATIVE";
        case OasisRecord::PLACEMENT: return "PLACEMENT";
        case OasisRecord::PLACEMENT_TRANSFORM: return "PLACEMENT_TRANSFORM";
        case OasisRecord::TEXT: return "TEXT";
        case OasisRecord::RECTANGLE: return "RECTANGLE";
        case OasisRecord::POLYGON: return "POLYGON";
        case OasisRecord::PATH: return "PATH";
        case OasisRecord::TRAPEZOID_AB: return "TRAPEZOID_AB";
        case OasisRecord::TRAPEZOID_A: return "TRAPEZOID_A";
        case OasisRecord::TRAPEZOID_B: return "TRAPEZOID_B";
        case OasisRecord::CTRAPEZOID: return "CTRAPEZOID";
        case OasisRecord::CIRCLE: return "CIRCLE";
        case OasisRecord::PROPERTY: return "PROPERTY";
        case OasisRecord::LAST_PROPERTY: return "LAST_PROPERTY";
        case OasisRecord::XNAME_IMPLICIT: return "XNAME_IMPLICIT";
        case OasisRecord::XNAME: return "XNAME";
        case OasisRecord::XELEMENT: return "XELEMENT";
        case OasisRecord::XGEOMETRY: return "XGEOMETRY";
        case OasisRecord::CBLOCK: return "CBLOCK";
    }
    return "UNKNOWN";
}

// An OASIS a-string is bytes on the wire; a label is text. Converted in one
// place so the three TEXT-shaped records cannot disagree about how.
[[nodiscard]] std::string to_text(const std::vector<unsigned char>& bytes) {
    return std::string(bytes.begin(), bytes.end());
}

[[nodiscard]] uint64_t make_layer_key(uint32_t layer, uint32_t datatype) {
    return (static_cast<uint64_t>(layer) << 32) | static_cast<uint64_t>(datatype);
}

[[nodiscard]] int64_t to_int64(uint64_t value, const char* what) {
    if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error(std::string("oasis index: value exceeds int64 for ") + what);
    }
    return static_cast<int64_t>(value);
}

// A DIMENSION THAT DOES NOT FIT int32 IS A WRAPPED NEGATIVE, and is read back
// as one.
//
// OASIS writes widths, heights, radii and repetition spacings as UNSIGNED
// integers, so a writer with a negative value to emit and no field to put it
// in emits its two's complement instead. kfactory does exactly that: a
// 2 x 2 dbu marker is written as a square of width 4,294,967,294 at (1,1),
// which is -2 wrapped in 32 bits.
//
// KLayout recovers such a file WITHOUT MEANING TO. Its coordinates are int32,
// so `origin + width` wraps: 1 + 4294967294 = 4294967295 = -1, and the box
// normalises to (-1,-1)..(1,1) -- the square the writer intended. Reading the
// value literally into int64, as this did, gives a 4.3 MILLIMETRE square
// instead of a 2 nanometre one, on eight repetitions, and the difference
// showed up as 160 comparison failures across the photonics corpus.
//
// No legitimate value is touched. 2^31 database units is 2.1 metres at a dbu
// of a nanometre, so a real dimension never reaches this branch; anything
// that does is a wrap and is treated as one.
[[nodiscard]] int64_t to_dimension(uint64_t value, const char* what) {
    if (value > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
        value <= 0xFFFFFFFFull) {
        return static_cast<int64_t>(
            static_cast<int32_t>(static_cast<uint32_t>(value)));
    }
    return to_int64(value, what);
}

[[nodiscard]] RawSpan make_span(RawSpan start, RawSpan end) {
    if (start.segment_id != end.segment_id || end.offset < start.offset) {
        throw std::runtime_error("oasis index: invalid span boundaries");
    }
    return RawSpan {
        start.segment_id,
        start.offset,
        end.offset - start.offset,
    };
}

[[nodiscard]] std::pair<int64_t, int64_t> read_2delta_pair(OasisByteReader& reader) {
    const auto [bits, value] = read_int_internal(reader, 2);
    switch (static_cast<Direction>(bits)) {
        case Direction::E: return {value, 0};
        case Direction::N: return {0, value};
        case Direction::W: return {-value, 0};
        case Direction::S: return {0, -value};
        default: return {0, 0};
    }
}

[[nodiscard]] std::pair<int64_t, int64_t> read_3delta_pair(OasisByteReader& reader) {
    const auto [bits, value] = read_int_internal(reader, 3);
    switch (static_cast<Direction>(bits)) {
        case Direction::E: return {value, 0};
        case Direction::N: return {0, value};
        case Direction::W: return {-value, 0};
        case Direction::S: return {0, -value};
        case Direction::NE: return {value, value};
        case Direction::NW: return {-value, value};
        case Direction::SW: return {-value, -value};
        case Direction::SE: return {value, -value};
    }
    return {0, 0};
}

[[nodiscard]] std::pair<int64_t, int64_t> read_gdelta_pair(OasisByteReader& reader) {
    const uint8_t first = reader.peek_byte();
    if ((first & 0x01u) == 0u) {
        const auto [bits, value] = read_int_internal(reader, 4);
        switch (static_cast<Direction>(bits >> 1)) {
            case Direction::E: return {value, 0};
            case Direction::N: return {0, value};
            case Direction::W: return {-value, 0};
            case Direction::S: return {0, -value};
            case Direction::NE: return {value, value};
            case Direction::NW: return {-value, value};
            case Direction::SW: return {-value, -value};
            case Direction::SE: return {value, -value};
        }
    }

    auto [x_bits, x] = read_int_internal(reader, 2);
    auto [y_bits, y] = read_int_internal(reader, 1);
    if ((x_bits & 0x02u) != 0u) x = -x;
    if ((y_bits & 0x01u) != 0u) y = -y;
    return {x, y};
}

// `bbox` moved by (dx, dy). Throws std::overflow_error when a corner leaves
// int64 (a placement or repetition pushing a shape past the 64-bit plane).
[[nodiscard]] common::BBox shifted_bbox(const common::BBox& bbox, int64_t dx, int64_t dy) {
    if (bbox.is_empty()) {
        return bbox;
    }
    constexpr const char* kWhat = "oasis index: a shifted box corner";
    return common::BBox {
        common::checked_add(bbox.min_x, dx, kWhat),
        common::checked_add(bbox.min_y, dy, kWhat),
        common::checked_add(bbox.max_x, dx, kWhat),
        common::checked_add(bbox.max_y, dy, kWhat),
    };
}

// `bbox` grown by `margin` on every side. Throws std::overflow_error when a
// corner leaves int64.
[[nodiscard]] common::BBox expanded_bbox(const common::BBox& bbox, int64_t margin) {
    if (bbox.is_empty()) {
        return bbox;
    }
    constexpr const char* kWhat = "oasis index: an expanded box corner";
    return common::BBox {
        common::checked_sub(bbox.min_x, margin, kWhat),
        common::checked_sub(bbox.min_y, margin, kWhat),
        common::checked_add(bbox.max_x, margin, kWhat),
        common::checked_add(bbox.max_y, margin, kWhat),
    };
}

[[nodiscard]] common::BBox transform_bbox(const common::BBox& box, const common::Transform& t) {
    if (box.is_empty()) return box;

    const std::array<double, 4> pts_x = {
        static_cast<double>(box.min_x),
        static_cast<double>(box.max_x),
        static_cast<double>(box.max_x),
        static_cast<double>(box.min_x),
    };
    const std::array<double, 4> pts_y = {
        static_cast<double>(box.min_y),
        static_cast<double>(box.min_y),
        static_cast<double>(box.max_y),
        static_cast<double>(box.max_y),
    };

    double min_x = 1e300;
    double min_y = 1e300;
    double max_x = -1e300;
    double max_y = -1e300;

    for (size_t i = 0; i < pts_x.size(); ++i) {
        double dx = pts_x[i] * t.magnification;
        double dy = pts_y[i] * t.magnification;
        if (t.x_reflection) dy = -dy;

        const double x_new = dx * t.m_cos - dy * t.m_sin + t.offset_x;
        const double y_new = dx * t.m_sin + dy * t.m_cos + t.offset_y;

        min_x = std::min(min_x, x_new);
        min_y = std::min(min_y, y_new);
        max_x = std::max(max_x, x_new);
        max_y = std::max(max_y, y_new);
    }

    // A magnified or far-offset placement can land past int64, where the
    // double -> int64 conversion is undefined: refuse it instead.
    constexpr const char* kWhat = "oasis index: a placed box corner";
    return common::BBox {
        common::checked_from_double(std::floor(min_x), kWhat),
        common::checked_from_double(std::floor(min_y), kWhat),
        common::checked_from_double(std::ceil(max_x), kWhat),
        common::checked_from_double(std::ceil(max_y), kWhat),
    };
}

constexpr const char* kPointListSum = "oasis index: a point list's running position";
constexpr const char* kOffsetSum = "oasis index: an explicit repetition's running offset";

// p += (dx, dy), checked: a point list or offset list whose running sum
// leaves int64 is refused (std::overflow_error) instead of wrapping.
void advance(common::Point& p, int64_t dx, int64_t dy, const char* what) {
    p.x = common::checked_add(p.x, dx, what);
    p.y = common::checked_add(p.y, dy, what);
}

// One explicit-repetition step, `value * grid`, as int64; the uint64 product
// used to wrap silently before the int64 range check saw it.
[[nodiscard]] int64_t grid_step(uint64_t value, uint64_t grid) {
    uint64_t product = 0;
    if (__builtin_mul_overflow(value, grid, &product)) {
        common::throw_coordinate_overflow(kOffsetSum);
    }
    return to_int64(product, "explicit repetition step");
}

// A repetition's count less one as int64, or std::overflow_error when the
// file states more than 2^63 copies.
[[nodiscard]] int64_t repeat_steps(uint64_t count) {
    if (count == 0 || count - 1 > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        common::throw_coordinate_overflow("oasis index: a repetition count");
    }
    return static_cast<int64_t>(count - 1);
}

[[nodiscard]] common::BBox repetition_bbox(const OasisLayoutIndex& index,
                                           const common::BBox& base,
                                           const RepetitionDescriptor& repetition) {
    if (base.is_empty() || repetition.kind == RepetitionKind::None) {
        return base;
    }

    // The far copies' offsets are checked products: an array whose last copy
    // lies past int64 is refused rather than wrapped onto the far side.
    constexpr const char* kWhat = "oasis index: a repetition's far offset";
    common::BBox bbox = base;
    switch (repetition.kind) {
        case RepetitionKind::Rectangular: {
            const int64_t far_x =
                common::checked_mul(repeat_steps(repetition.columns), repetition.spacing_x, kWhat);
            const int64_t far_y =
                common::checked_mul(repeat_steps(repetition.rows), repetition.spacing_y, kWhat);
            const std::array<common::Point, 4> corners = {{
                {0, 0},
                {far_x, 0},
                {0, far_y},
                {far_x, far_y},
            }};
            for (const common::Point& offset : corners) {
                bbox.merge(shifted_bbox(base, offset.x, offset.y));
            }
        } break;
        case RepetitionKind::Regular: {
            const int64_t c = repeat_steps(repetition.columns);
            const int64_t r = repeat_steps(repetition.rows);
            const int64_t c1x = common::checked_mul(c, repetition.v1_x, kWhat);
            const int64_t c1y = common::checked_mul(c, repetition.v1_y, kWhat);
            const int64_t r2x = common::checked_mul(r, repetition.v2_x, kWhat);
            const int64_t r2y = common::checked_mul(r, repetition.v2_y, kWhat);
            const std::array<common::Point, 4> corners = {{
                {0, 0},
                {c1x, c1y},
                {r2x, r2y},
                {common::checked_add(c1x, r2x, kWhat), common::checked_add(c1y, r2y, kWhat)},
            }};
            for (const common::Point& offset : corners) {
                bbox.merge(shifted_bbox(base, offset.x, offset.y));
            }
        } break;
        case RepetitionKind::ExplicitX:
        case RepetitionKind::ExplicitY:
        case RepetitionKind::Explicit:
            for (const common::Point& offset :
                 repetition_offset_span(index, repetition)) {
                bbox.merge(shifted_bbox(base, offset.x, offset.y));
            }
            break;
        case RepetitionKind::None:
            break;
    }
    return bbox;
}

void dedupe_sort(std::vector<uint64_t>& values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
}

// Fills one name table (CELLNAME or TEXTSTRING) by reference number while
// the file is scanned, so that its size follows the records the file holds,
// never a number a record states.
//
// The index keeps each table as a dense vector indexed by reference number,
// plus an overflow map for numbers beyond it. A number that arrives in order
// (the next slot) extends the vector at once; any other number waits in a
// side map, and `finish` decides once, at the end of the scan: when the
// vector sized to the largest number would be mostly filled (at most twice
// the names it holds, plus 1024 slots) the waiting names move into it;
// otherwise they stay in the index's overflow map for good, and readers look
// a number up through OasisLayoutIndex::find_cell_name / find_text_string.
// So every numbering a file can state is read -- explicit numbers in any
// order, and sparse ones (a flattened file keeps its one cell's original
// number, 1651 in a flat caravel) -- and no number sizes an allocation:
// 2^30, which once value-initialised 43 GB from a 70-byte file, is one map
// node. A number the slot type cannot hold (`max_number`) is refused: 2^64-1
// used to wrap `refnum + 1` to zero and write before the buffer.
//
// The numbering is the vector's own, unchanged: an implicit name takes the
// slot after the highest one used so far; an explicit one replaces whatever
// its slot held.
//
// Memory: the dense vector (as before); for out-of-order numbers only, one
// map node per name (until `finish`, or for good when sparse).
template <typename Entry>
class NameTableBuilder {
public:
    NameTableBuilder(std::vector<Entry>& dense,
                     std::unordered_map<uint64_t, Entry>& overflow,
                     const char* table, uint64_t max_number)
        : m_dense(dense), m_overflow(overflow), m_table(table),
          m_max_number(max_number), m_size(dense.size()) {}

    // Stores `entry` at the next implicit number and returns that number.
    uint64_t append(Entry entry) {
        refuse_beyond_range(m_size);
        return place(m_size, std::move(entry));
    }

    // Stores `entry` at the explicit number `refnum`.
    void assign(uint64_t refnum, Entry entry) {
        refuse_beyond_range(refnum);
        place(refnum, std::move(entry));
    }

    // Moves the waiting names into the dense table when it stays mostly
    // filled; otherwise hands them to the index's overflow map.
    void finish() {
        if (m_sparse.empty()) return;
        const uint64_t names = m_dense.size() + m_sparse.size();
        if (m_size > 2u * names + kHoleSlack) {
            m_overflow = std::move(m_sparse);
            m_sparse.clear();
            return;
        }
        m_dense.resize(static_cast<size_t>(m_size));
        for (auto& [number, entry] : m_sparse) {
            m_dense[static_cast<size_t>(number)] = std::move(entry);
        }
        m_sparse.clear();
    }

private:
    static constexpr uint64_t kHoleSlack = 1024;

    void refuse_beyond_range(uint64_t number) const {
        if (number > m_max_number) {
            throw std::runtime_error(
                std::string("oasis index: ") + m_table + " reference number " +
                std::to_string(number) + " is out of range");
        }
    }

    // Puts `entry` in slot `number`: in place, at the end of the dense
    // vector, or in the side map. Once any name waits in the map the dense
    // vector stops growing, so a waiting slot is never also a dense one.
    uint64_t place(uint64_t number, Entry entry) {
        if (number < m_dense.size()) {
            m_dense[static_cast<size_t>(number)] = std::move(entry);
        } else if (number == m_dense.size() && m_sparse.empty()) {
            m_dense.push_back(std::move(entry));
        } else {
            m_sparse[number] = std::move(entry);
        }
        m_size = std::max(m_size, number + 1u);
        return number;
    }

    std::vector<Entry>& m_dense;
    std::unordered_map<uint64_t, Entry>& m_overflow;
    const char* m_table;
    uint64_t m_max_number;
    std::unordered_map<uint64_t, Entry> m_sparse;
    uint64_t m_size;
};

// Keeps the first occurrence of every key, in order, in one pass with a hash
// set: O(n) for a list that grew by a push per record, where a search before
// every push was O(n * keys) -- quadratic in a file with many text layers.
void dedupe_keep_order(std::vector<uint64_t>& values) {
    if (values.size() < 2) return;
    std::unordered_set<uint64_t> seen;
    seen.reserve(values.size());
    size_t kept = 0;
    for (const uint64_t value : values) {
        if (seen.insert(value).second) values[kept++] = value;
    }
    values.resize(kept);
}

[[nodiscard]] PointListDescriptor default_point_list(bool closed) {
    PointListDescriptor desc;
    desc.closed = closed;
    desc.local_bbox.update(0, 0);
    desc.final_point = {0, 0};
    return desc;
}

// The probe counters of one point list, fed point by point as the list is
// walked (see PointListDescriptor::distinct_points): the shared counter of
// both probes (io::RingCounter), started at the list's first point, (0, 0)
// in its own frame.
class PointListCounter {
public:
    PointListCounter() noexcept { m_ring.add(0, 0); }

    // Note the next point of the list. O(1).
    void add(const common::Point& p) noexcept { m_ring.add(p.x, p.y); }

    // Write the counters into `desc`. O(1).
    void finish(PointListDescriptor& desc) const noexcept {
        desc.distinct_points = m_ring.distinct_points();
        desc.closed_ring_points = m_ring.closed_ring_points();
        desc.closed_ring_zero_area = !m_ring.closed_ring_kept();
    }

private:
    RingCounter m_ring;
};

} // namespace

// Count sites without wrap; UINT64_MAX marks an unrepresentable product.
common::BBox repetition_extent(const OasisLayoutIndex& index, uint32_t repetition_index) {
    const common::BBox origin {0, 0, 0, 0};
    if (repetition_index == kInvalidIndex) return origin;
    if (repetition_index >= index.repetitions.size()) {
        throw std::runtime_error("oasis index: invalid repetition index");
    }
    return repetition_bbox(index, origin, index.repetitions[repetition_index]);
}

uint64_t repetition_site_count(const RepetitionDescriptor* repetition) noexcept {
    if (repetition == nullptr) return 1u;
    switch (repetition->kind) {
        case RepetitionKind::None:
            return 1u;
        case RepetitionKind::Rectangular:
        case RepetitionKind::Regular:
            return repetition->rows != 0 && repetition->columns > UINT64_MAX / repetition->rows
                ? UINT64_MAX : repetition->columns * repetition->rows;
        case RepetitionKind::ExplicitX:
        case RepetitionKind::ExplicitY:
        case RepetitionKind::Explicit:
            return uint64_t{1} + repetition->offset_count;
    }
    return 1u;
}

namespace {

[[nodiscard]] PointListDescriptor read_point_list_descriptor(OasisByteReader& reader, bool closed) {
    const RawSpan start = reader.current_position();

    PointListDescriptor desc;
    desc.closed = closed;
    desc.list_type = reader.read_byte();
    const uint64_t num = read_unsigned(reader);
    desc.point_count = 1;
    desc.local_bbox.update(0, 0);

    common::Point current {0, 0};
    common::Point running_delta {0, 0};
    PointListCounter counter;

    switch (desc.list_type) {
        case 0:
        case 1: {
            bool horizontal = (desc.list_type == 0);
            for (uint64_t i = 0; i < num; ++i) {
                const int64_t delta = read_integer(reader);
                if (horizontal) {
                    advance(current, delta, 0, kPointListSum);
                } else {
                    advance(current, 0, delta, kPointListSum);
                }
                desc.local_bbox.update(current.x, current.y);
                ++desc.point_count;
                counter.add(current);
                horizontal = !horizontal;
            }
            if (closed) {
                if (horizontal) {
                    current.x = 0;
                } else {
                    current.y = 0;
                }
                desc.local_bbox.update(current.x, current.y);
                ++desc.point_count;
                counter.add(current);
            }
        } break;
        case 2:
            for (uint64_t i = 0; i < num; ++i) {
                const auto [dx, dy] = read_2delta_pair(reader);
                advance(current, dx, dy, kPointListSum);
                desc.local_bbox.update(current.x, current.y);
                ++desc.point_count;
                counter.add(current);
            }
            break;
        case 3:
            for (uint64_t i = 0; i < num; ++i) {
                const auto [dx, dy] = read_3delta_pair(reader);
                advance(current, dx, dy, kPointListSum);
                desc.local_bbox.update(current.x, current.y);
                ++desc.point_count;
                counter.add(current);
            }
            break;
        case 4:
            for (uint64_t i = 0; i < num; ++i) {
                const auto [dx, dy] = read_gdelta_pair(reader);
                advance(current, dx, dy, kPointListSum);
                desc.local_bbox.update(current.x, current.y);
                ++desc.point_count;
                counter.add(current);
            }
            break;
        case 5:
            for (uint64_t i = 0; i < num; ++i) {
                const auto [dx, dy] = read_gdelta_pair(reader);
                advance(running_delta, dx, dy, kPointListSum);
                advance(current, running_delta.x, running_delta.y, kPointListSum);
                desc.local_bbox.update(current.x, current.y);
                ++desc.point_count;
                counter.add(current);
            }
            break;
        default:
            throw std::runtime_error("oasis index: unsupported point-list encoding");
    }

    desc.final_point = current;
    desc.span = make_span(start, reader.current_position());
    counter.finish(desc);
    return desc;
}

[[nodiscard]] uint32_t read_repetition_descriptor(OasisLayoutIndex& index,
                                                  OasisByteReader& reader,
                                                  uint32_t modal_index) {
    const uint8_t type = reader.read_byte();
    if (type == 0) {
        return modal_index;
    }

    RepetitionDescriptor repetition;
    if (index.repetition_offsets.size() >
        static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("oasis index: repetition offset index exceeds 32-bit range");
    }
    repetition.offset_begin = static_cast<uint32_t>(index.repetition_offsets.size());
    auto append_offset = [&](common::Point offset) {
        if (repetition.offset_count == std::numeric_limits<uint32_t>::max() ||
            index.repetition_offsets.size() >=
                static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::runtime_error("oasis index: repetition offset count exceeds 32-bit range");
        }
        index.repetition_offsets.push_back(offset);
        ++repetition.offset_count;
    };

    switch (type) {
        case 1:
            repetition.kind = RepetitionKind::Rectangular;
            repetition.columns = 2 + read_unsigned(reader);
            repetition.rows = 2 + read_unsigned(reader);
            repetition.spacing_x = to_dimension(read_unsigned(reader), "rectangular repetition dx");
            repetition.spacing_y = to_dimension(read_unsigned(reader), "rectangular repetition dy");
            break;
        case 2:
            repetition.kind = RepetitionKind::Rectangular;
            repetition.columns = 2 + read_unsigned(reader);
            repetition.rows = 1;
            repetition.spacing_x = to_dimension(read_unsigned(reader), "x repetition dx");
            break;
        case 3:
            repetition.kind = RepetitionKind::Rectangular;
            repetition.columns = 1;
            repetition.rows = 2 + read_unsigned(reader);
            repetition.spacing_y = to_dimension(read_unsigned(reader), "y repetition dy");
            break;
        case 4:
        case 5: {
            repetition.kind = RepetitionKind::ExplicitX;
            const uint64_t count = 1 + read_unsigned(reader);
            uint64_t grid_factor = 1;
            if (type == 5) {
                grid_factor = read_unsigned(reader);
            }
            int64_t x = 0;
            for (uint64_t i = 0; i < count; ++i) {
                x = common::checked_add(x, grid_step(read_unsigned(reader), grid_factor), kOffsetSum);
                append_offset(common::Point {x, 0});
            }
        } break;
        case 6:
        case 7: {
            repetition.kind = RepetitionKind::ExplicitY;
            const uint64_t count = 1 + read_unsigned(reader);
            uint64_t grid_factor = 1;
            if (type == 7) {
                grid_factor = read_unsigned(reader);
            }
            int64_t y = 0;
            for (uint64_t i = 0; i < count; ++i) {
                y = common::checked_add(y, grid_step(read_unsigned(reader), grid_factor), kOffsetSum);
                append_offset(common::Point {0, y});
            }
        } break;
        case 8: {
            repetition.kind = RepetitionKind::Regular;
            repetition.columns = 2 + read_unsigned(reader);
            repetition.rows = 2 + read_unsigned(reader);
            const auto [v1x, v1y] = read_gdelta_pair(reader);
            const auto [v2x, v2y] = read_gdelta_pair(reader);
            repetition.v1_x = v1x;
            repetition.v1_y = v1y;
            repetition.v2_x = v2x;
            repetition.v2_y = v2y;
        } break;
        case 9: {
            repetition.kind = RepetitionKind::Regular;
            repetition.columns = 2 + read_unsigned(reader);
            repetition.rows = 1;
            const auto [v1x, v1y] = read_gdelta_pair(reader);
            repetition.v1_x = v1x;
            repetition.v1_y = v1y;
            repetition.v2_x = -v1y;
            repetition.v2_y = v1x;
        } break;
        case 10:
        case 11: {
            repetition.kind = RepetitionKind::Explicit;
            const uint64_t count = 1 + read_unsigned(reader);
            uint64_t grid_factor = 1;
            if (type == 11) {
                grid_factor = read_unsigned(reader);
            }
            common::Point offset {0, 0};
            for (uint64_t i = 0; i < count; ++i) {
                const auto [dx, dy] = read_gdelta_pair(reader);
                const int64_t grid = to_int64(grid_factor, "explicit repetition grid");
                advance(offset, common::checked_mul(dx, grid, kOffsetSum),
                        common::checked_mul(dy, grid, kOffsetSum), kOffsetSum);
                append_offset(offset);
            }
        } break;
        default:
            throw std::runtime_error("oasis index: unsupported repetition encoding");
    }

    index.repetitions.push_back(std::move(repetition));
    return static_cast<uint32_t>(index.repetitions.size() - 1);
}

// The box of a rectangle at (x, y) of the given size; std::overflow_error when
// its far corner leaves int64.
[[nodiscard]] common::BBox bbox_from_rectangle(int64_t x, int64_t y, int64_t width, int64_t height) {
    common::BBox bbox;
    bbox.update(x, y);
    bbox.update(common::checked_add(x, width, "oasis index: a rectangle's far corner"),
                common::checked_add(y, height, "oasis index: a rectangle's far corner"));
    return bbox;
}

// TRAPEZOIDS, CTRAPEZOIDS AND CIRCLES add at most three of their operands
// (y + height + delta_b, x + 2 * dim_y, origin - radius): with every operand
// within +-2^61 no such sum reaches 2^63, so one check up front covers all of
// them. A shape that far out (2.3 km at a 1 nm dbu) is refused.
constexpr uint64_t kShapeOperandLimit = uint64_t{1} << 61;
constexpr const char* kShapeOperand = "oasis index: a trapezoid / circle operand beyond +-2^61";

[[nodiscard]] common::BBox bbox_from_trapezoid(bool vertical,
                                               int64_t x,
                                               int64_t y,
                                               int64_t width,
                                               int64_t height,
                                               int64_t delta_a,
                                               int64_t delta_b) {
    for (const int64_t operand : {x, y, width, height, delta_a, delta_b}) {
        common::require_magnitude_at_most(operand, kShapeOperandLimit, kShapeOperand);
    }
    std::array<common::Point, 4> pts {};
    if (vertical) {
        pts[3] = {x, y};
        pts[2] = {x, y + height};
        pts[1] = {x + width, y + height};
        pts[0] = {x + width, y};
        if (delta_a < 0) {
            pts[3].y = y;
            pts[0].y = y - delta_a;
        } else {
            pts[0].y = y;
            pts[3].y = y + delta_a;
        }
        if (delta_b < 0) {
            pts[1].y = y + height;
            pts[2].y = y + height + delta_b;
        } else {
            pts[2].y = y + height;
            pts[1].y = y + height - delta_b;
        }
    } else {
        pts[3] = {x, y + height};
        pts[2] = {x + width, y + height};
        pts[1] = {x + width, y};
        pts[0] = {x, y};
        if (delta_a < 0) {
            pts[3].x = x;
            pts[0].x = x - delta_a;
        } else {
            pts[0].x = x;
            pts[3].x = x + delta_a;
        }
        if (delta_b < 0) {
            pts[1].x = x + width;
            pts[2].x = x + width + delta_b;
        } else {
            pts[2].x = x + width;
            pts[1].x = x + width - delta_b;
        }
    }

    common::BBox bbox;
    for (const common::Point& pt : pts) {
        bbox.update(pt.x, pt.y);
    }
    return bbox;
}

[[nodiscard]] common::BBox bbox_from_ctrapezoid(uint8_t type,
                                                int64_t x,
                                                int64_t y,
                                                int64_t dim_x,
                                                int64_t dim_y) {
    for (const int64_t operand : {x, y, dim_x, dim_y}) {
        common::require_magnitude_at_most(operand, kShapeOperandLimit, kShapeOperand);
    }
    std::array<common::Point, 4> pts = {{
        {x, y},
        {x + dim_x, y},
        {x + dim_x, y + dim_y},
        {x, y + dim_y},
    }};
    size_t point_count = 4;

    if (type > 15 && type < 24) {
        pts[0] = {x, y};
        pts[1] = {x, y};
        pts[2] = {x, y};
        point_count = 3;
    }

    switch (type) {
        case 0: pts[2].x -= dim_y; break;
        case 1: pts[1].x -= dim_y; break;
        case 2: pts[3].x += dim_y; break;
        case 3: pts[0].x += dim_y; break;
        case 4: pts[2].x -= dim_y; pts[3].x += dim_y; break;
        case 5: pts[0].x += dim_y; pts[1].x -= dim_y; break;
        case 6: pts[1].x -= dim_y; pts[3].x += dim_y; break;
        case 7: pts[0].x += dim_y; pts[2].x -= dim_y; break;
        case 8: pts[2].y -= dim_x; break;
        case 9: pts[3].y -= dim_x; break;
        case 10: pts[1].y += dim_x; break;
        case 11: pts[0].y += dim_x; break;
        case 12: pts[1].y += dim_x; pts[2].y -= dim_x; break;
        case 13: pts[0].y += dim_x; pts[3].y -= dim_x; break;
        case 14: pts[1].y += dim_x; pts[3].y -= dim_x; break;
        case 15: pts[0].y += dim_x; pts[2].y -= dim_x; break;
        case 16: pts[1].x += dim_x; pts[2].y += dim_x; break;
        case 17: pts[1].x += dim_x; pts[1].y += dim_x; pts[2].y += dim_x; break;
        case 18: pts[1].x += dim_x; pts[2].x += dim_x; pts[2].y += dim_x; break;
        case 19: pts[0].x += dim_x; pts[1].x += dim_x; pts[1].y += dim_x; pts[2].y += dim_x; break;
        case 20: pts[1].x += 2 * dim_y; pts[2].x += dim_y; pts[2].y += dim_y; break;
        case 21:
            pts[0].x += dim_y;
            pts[1].x += 2 * dim_y;
            pts[1].y += dim_y;
            pts[2].y += dim_y;
            break;
        case 22:
            pts[1].x += dim_x;
            pts[1].y += dim_x;
            pts[2].y += 2 * dim_x;
            break;
        case 23:
            pts[0].x += dim_x;
            pts[1].x += dim_x;
            pts[1].y += 2 * dim_x;
            pts[2].y += dim_x;
            break;
        case 25:
            pts[2].y = y + dim_x;
            pts[3].y = y + dim_x;
            break;
        default:
            break;
    }

    common::BBox bbox;
    for (size_t i = 0; i < point_count; ++i) {
        bbox.update(pts[i].x, pts[i].y);
    }
    return bbox;
}

[[nodiscard]] uint32_t append_point_list(OasisLayoutIndex& index, PointListDescriptor descriptor) {
    index.point_lists.push_back(std::move(descriptor));
    return static_cast<uint32_t>(index.point_lists.size() - 1);
}

void resolve_cell_names(OasisLayoutIndex& index) {
    for (uint32_t i = 0; i < index.cells.size(); ++i) {
        CellDescriptor& cell = index.cells[i];
        if (cell.name.empty() && cell.has_name_ref) {
            if (const std::string* name = index.find_cell_name(cell.name_ref)) {
                cell.name = *name;
            }
        }
        if (cell.name.empty()) {
            cell.name = "__CELL_" + std::to_string(i);
            index.warnings.push_back(
                "cell " + std::to_string(i) + " is missing a resolvable name; using " + cell.name);
        }
        if (!index.cell_map.contains(cell.name)) {
            index.cell_map.emplace(cell.name, i);
        } else {
            index.warnings.push_back(
                "duplicate cell name '" + cell.name + "'; hierarchy resolution uses the first definition");
        }
        dedupe_sort(cell.local_layer_keys);
        dedupe_keep_order(cell.local_label_keys);
    }
}

// Folds one placed child into its parent: the child's box, moved by the
// placement (and spread over its repetition), widens the parent's total box,
// and the child's subtree layer keys join the parent's. The child must
// already be complete (bbox_calculated).
void fold_child_into_parent(CellDescriptor& parent,
                            PlacementRecord& placement,
                            const CellDescriptor& child,
                            const OasisLayoutIndex& index) {
    if (!child.total_bbox.is_empty()) {
        common::BBox child_bbox = transform_bbox(child.total_bbox, placement.transform);
        if (placement.repetition_index != kInvalidIndex) {
            child_bbox = repetition_bbox(
                index, child_bbox, index.repetitions[placement.repetition_index]);
        }
        placement.bbox = child_bbox;
        parent.total_bbox.merge(child_bbox);
    }
    parent.subtree_layer_keys.insert(
        parent.subtree_layer_keys.end(),
        child.subtree_layer_keys.begin(),
        child.subtree_layer_keys.end());
}

// Completes the total box and subtree layer keys of `root` and of every cell
// it reaches, children before parents.
//
// A depth-first walk on an explicit stack, not recursion: the depth of a
// hierarchy is the file's to choose, and a recursive walk let a deep (or
// self-placing) file overflow the thread's stack and kill the process. Each
// cell is OPEN while its subtree is being walked; meeting an open cell again
// is a cycle -- a cell that places itself through its own subtree, which has
// no finite flattening -- and the file is refused. `open` is one flag per
// cell, shared by every call so the cost is paid once per open.
//
// Complexity: O(cells + placements) over the whole index.
void calculate_global_bbox(uint32_t root,
                           OasisLayoutIndex& index,
                           std::vector<uint8_t>& open) {
    if (index.cells[root].bbox_calculated) {
        return;
    }
    struct Frame {
        uint32_t cell;
        size_t next_placement;
    };
    std::vector<Frame> stack;
    const auto enter = [&](uint32_t cell_index) {
        CellDescriptor& cell = index.cells[cell_index];
        cell.total_bbox = cell.local_bbox;
        cell.subtree_layer_keys = cell.local_layer_keys;
        open[cell_index] = 1;
        stack.push_back(Frame {cell_index, 0});
    };
    enter(root);
    while (!stack.empty()) {
        const uint32_t cell_index = stack.back().cell;
        CellDescriptor& cell = index.cells[cell_index];
        const size_t at = stack.back().next_placement;
        if (at == cell.placement_record_indices.size()) {
            dedupe_sort(cell.subtree_layer_keys);
            cell.bbox_calculated = true;
            open[cell_index] = 0;
            stack.pop_back();
            continue;
        }
        PlacementRecord& placement =
            index.placement_records[cell.placement_record_indices[at]];
        const uint32_t child_index = placement.target.target_cell_index;
        if (child_index == kInvalidIndex) {
            ++stack.back().next_placement;
            continue;
        }
        if (!index.cells[child_index].bbox_calculated) {
            if (open[child_index] != 0) {
                throw std::runtime_error(
                    "oasis index: cyclic cell hierarchy -- cell '" +
                    index.cells[child_index].name +
                    "' is placed inside its own subtree");
            }
            // The placement is folded when the walk returns to this frame.
            enter(child_index);
            continue;
        }
        fold_child_into_parent(cell, placement, index.cells[child_index], index);
        ++stack.back().next_placement;
    }
}

void resolve_placements(OasisLayoutIndex& index) {
    std::vector<uint32_t> incoming(index.cells.size(), 0);
    for (PlacementRecord& placement : index.placement_records) {
        if (placement.target.by_refnum) {
            if (const std::string* name = index.find_cell_name(placement.target.refnum)) {
                placement.target.name = *name;
            }
        }

        if (placement.target.name.empty()) {
            index.warnings.push_back("encountered an unresolved OASIS placement target");
            continue;
        }

        const auto it = index.cell_map.find(placement.target.name);
        if (it == index.cell_map.end()) {
            index.warnings.push_back(
                "missing cell definition for placement target '" + placement.target.name + "'");
            continue;
        }

        placement.target.target_cell_index = it->second;
        ++incoming[it->second];
    }

    for (size_t i = 0; i < index.cells.size(); ++i) {
        if (incoming[i] == 0) {
            index.top_cells.push_back(index.cells[i].name);
        }
    }

    if (index.top_cells.empty() && !index.cells.empty()) {
        index.top_cells.push_back(index.cells.front().name);
        index.warnings.push_back("no top cell inferred from references; using the first parsed cell");
    }
}

void skip_layer_interval(OasisByteReader& reader) {
    const uint64_t interval_type = read_unsigned(reader);
    if (interval_type == 1 || interval_type == 2 || interval_type == 3) {
        static_cast<void>(read_unsigned(reader));
    } else if (interval_type == 4) {
        static_cast<void>(read_unsigned(reader));
        static_cast<void>(read_unsigned(reader));
    }
}

} // namespace

// Retain the file loader for callers that have not supplied an existing image.
OasisLayoutIndex OasisHierarchyBuilder::build_index(const std::filesystem::path& path) {
    return build_index(OasisByteStore::from_file(path));
}

// Index the supplied root store with the original parser and block inflation.
// Ownership moves into the result; the root image is never copied by this step.
OasisLayoutIndex OasisHierarchyBuilder::build_index(OasisByteStore byte_store) {
    OasisLayoutIndex index;
    index.byte_store = std::move(byte_store);
    OasisByteReader reader(index.byte_store, index.byte_store.root_span());

    const std::vector<uint8_t> header = reader.read_bytes(kOasisMagic.size());
    if (std::string(header.begin(), header.end()) != kOasisMagic) {
        throw std::runtime_error("oasis index: invalid OASIS header");
    }

    const std::string version = read_ascii_string(reader);
    if (version != "1.0") {
        throw std::runtime_error("oasis index: unsupported OASIS version");
    }

    const double grid = read_real(reader);
    if (std::abs(grid) <= kTransformEps) {
        throw std::runtime_error("oasis index: invalid OASIS grid value");
    }
    // Keep the public Layout.dbu() contract aligned with the GDS path:
    // return database units per micron, so Python can convert with 1.0 / dbu.
    index.dbu = grid;

    const uint64_t offset_table_flag = read_unsigned(reader);
    if (offset_table_flag == 0) {
        for (int i = 0; i < 12; ++i) {
            static_cast<void>(read_unsigned(reader));
        }
    }

    index.repetitions.push_back(RepetitionDescriptor {});

    ModalState modal;
    modal.repetition_index = 0;
    modal.polygon_point_list_index = append_point_list(index, default_point_list(true));
    modal.path_point_list_index = append_point_list(index, default_point_list(false));

    CellDescriptor* current_cell = nullptr;
    uint32_t current_cell_index = kInvalidIndex;
    // A cell number is kept 64-bit; a label string is cited by a 32-bit
    // TextRecord index, so the table's numbers stop below kInvalidIndex. A
    // TEXT may CITE only numbers below kInlineTextString (bit 31 marks an
    // inline string); the TEXT case refuses a higher citation.
    NameTableBuilder<std::optional<std::string>> cell_names(
        index.cell_name_table, index.cell_name_overflow, "CELLNAME",
        std::numeric_limits<uint64_t>::max() - 1u);
    NameTableBuilder<std::string> text_strings(
        index.text_strings, index.text_string_overflow, "TEXTSTRING",
        static_cast<uint64_t>(kInvalidIndex) - 1u);

    for (;;) {
        const RawSpan record_start = reader.current_position();
        const uint8_t raw_record = reader.read_byte();
        const OasisRecord record = static_cast<OasisRecord>(raw_record);

        if (record == OasisRecord::PAD) {
            continue;
        }
        if (record == OasisRecord::END) {
            break;
        }

        switch (record) {
            case OasisRecord::CELLNAME_IMPLICIT:
                static_cast<void>(cell_names.append(read_ascii_string(reader)));
                break;
            case OasisRecord::CELLNAME: {
                std::string name = read_ascii_string(reader);
                const uint64_t refnum = read_unsigned(reader);
                cell_names.assign(refnum, std::move(name));
            } break;
            // TEXTSTRING builds the label string table. PROPNAME/PROPSTRING
            // share the record shape but are properties, which this reader
            // does not keep -- so only the TEXTSTRING forms are captured.
            case OasisRecord::TEXTSTRING_IMPLICIT: {
                // Implicit numbering: reference numbers run 0, 1, 2 ... in
                // the order the records appear.
                static_cast<void>(text_strings.append(to_text(read_string_bytes(reader))));
            } break;
            case OasisRecord::TEXTSTRING: {
                std::string body = to_text(read_string_bytes(reader));
                const uint64_t refnum = read_unsigned(reader);
                text_strings.assign(refnum, std::move(body));
            } break;
            case OasisRecord::PROPNAME_IMPLICIT:
            case OasisRecord::PROPSTRING_IMPLICIT:
                static_cast<void>(read_string_bytes(reader));
                break;
            case OasisRecord::PROPNAME:
            case OasisRecord::PROPSTRING:
                static_cast<void>(read_string_bytes(reader));
                static_cast<void>(read_unsigned(reader));
                break;
            case OasisRecord::LAYERNAME_DATA:
            case OasisRecord::LAYERNAME_TEXT:
                // layername-string, layer-interval, datatype-interval.
                // BOTH tails are INTERVALS, not integers: an interval is a
                // type byte plus zero, one or two operands. Reading the
                // second as a bare unsigned consumed only its type byte and
                // left the operands in the stream, so every record after a
                // LAYERNAME was decoded at the wrong offset.
                static_cast<void>(read_string_bytes(reader));
                skip_layer_interval(reader);
                skip_layer_interval(reader);
                break;
            case OasisRecord::CELL_REF_NUM:
            case OasisRecord::CELL: {
                index.cells.emplace_back();
                current_cell_index = static_cast<uint32_t>(index.cells.size() - 1);
                current_cell = &index.cells.back();
                modal.absolute_pos = true;
                modal.placement_pos = {0, 0};
                modal.geom_pos = {0, 0};
                modal.text_pos = {0, 0};
                if (record == OasisRecord::CELL_REF_NUM) {
                    current_cell->has_name_ref = true;
                    current_cell->name_ref = read_unsigned(reader);
                } else {
                    current_cell->name = read_ascii_string(reader);
                }
            } break;
            case OasisRecord::XYABSOLUTE:
                modal.absolute_pos = true;
                break;
            case OasisRecord::XYRELATIVE:
                modal.absolute_pos = false;
                break;
            case OasisRecord::PLACEMENT:
            case OasisRecord::PLACEMENT_TRANSFORM: {
                if (current_cell == nullptr) {
                    throw std::runtime_error("oasis index: placement record outside any cell");
                }

                PlacementRecord placement;
                placement.cell_index = current_cell_index;
                placement.span.offset = record_start.offset;
                placement.span.segment_id = record_start.segment_id;

                const uint8_t info = reader.read_byte();
                if ((info & 0x80u) != 0u) {
                    placement.target.valid = true;
                    if ((info & 0x40u) != 0u) {
                        placement.target.by_refnum = true;
                        placement.target.refnum = read_unsigned(reader);
                    } else {
                        placement.target.name = read_ascii_string(reader);
                    }
                    modal.placement_target = placement.target;
                } else {
                    if (!modal.placement_target.valid) {
                        throw std::runtime_error("oasis index: placement record missing modal target");
                    }
                    placement.target = modal.placement_target;
                }

                double magnification = 1.0;
                double rotation = 0.0;
                if (record == OasisRecord::PLACEMENT) {
                    switch (info & 0x06u) {
                        case 0x02u: rotation = kPi * 0.5; break;
                        case 0x04u: rotation = kPi; break;
                        case 0x06u: rotation = kPi * 1.5; break;
                        default: break;
                    }
                } else {
                    if ((info & 0x04u) != 0u) {
                        magnification = read_real(reader);
                    }
                    if ((info & 0x02u) != 0u) {
                        rotation = read_real(reader) * (kPi / 180.0);
                    }
                }

                if ((info & 0x20u) != 0u) {
                    const int64_t x = read_integer(reader);
                    if (modal.absolute_pos) {
                        modal.placement_pos.x = x;
                    } else {
                        modal.placement_pos.x = common::checked_add(
                            modal.placement_pos.x, x, "oasis index: a relative placement x");
                    }
                }
                if ((info & 0x10u) != 0u) {
                    const int64_t y = read_integer(reader);
                    if (modal.absolute_pos) {
                        modal.placement_pos.y = y;
                    } else {
                        modal.placement_pos.y = common::checked_add(
                            modal.placement_pos.y, y, "oasis index: a relative placement y");
                    }
                }

                placement.transform.offset_x = static_cast<double>(modal.placement_pos.x);
                placement.transform.offset_y = static_cast<double>(modal.placement_pos.y);
                placement.transform.magnification = magnification;
                placement.transform.m_cos = std::cos(rotation);
                placement.transform.m_sin = std::sin(rotation);
                placement.transform.x_reflection = (info & 0x01u) != 0u;

                if ((info & 0x08u) != 0u) {
                    placement.repetition_index =
                        read_repetition_descriptor(index, reader, modal.repetition_index);
                    modal.repetition_index = placement.repetition_index;
                }

                placement.span.length = reader.current_position().offset - placement.span.offset;
                current_cell->placement_record_indices.push_back(
                    static_cast<uint32_t>(index.placement_records.size()));
                index.placement_records.push_back(std::move(placement));
            } break;
            case OasisRecord::TEXT: {
                // Every field below was already being parsed, purely to step
                // over the record; the values were dropped. They are kept now,
                // which is what makes an OASIS label readable at all.
                const uint8_t info = reader.read_byte();
                uint32_t string_index = modal.text_string_index;
                if ((info & 0x40u) != 0u) {
                    if ((info & 0x20u) != 0u) {
                        // A reference into the TEXTSTRING table, kept as the
                        // number: the table may come later in the file. A
                        // number that would collide with the inline marker
                        // (or wrap the 32-bit slot) is refused rather than
                        // silently read as some other label.
                        const uint64_t refnum = read_unsigned(reader);
                        if (refnum >= kInlineTextString) {
                            throw std::runtime_error(
                                "oasis index: a TEXT cites text string reference number " +
                                std::to_string(refnum) + ", beyond the " +
                                std::to_string(kInlineTextString - 1u) +
                                " this reader can number");
                        }
                        string_index = static_cast<uint32_t>(refnum);
                    } else {
                        // Carried inline: its own table, never the numbered
                        // TEXTSTRING one (the `text_strings` builder, dense
                        // part or overflow map) -- see TextRecord.
                        if (index.inline_text_strings.size() >= kInlineTextString - 1u) {
                            throw std::runtime_error(
                                "oasis index: more inline text strings than this reader can number");
                        }
                        string_index = kInlineTextString |
                                       static_cast<uint32_t>(index.inline_text_strings.size());
                        index.inline_text_strings.push_back(
                            to_text(read_string_bytes(reader)));
                    }
                    modal.text_string_index = string_index;
                }
                if ((info & 0x01u) != 0u) {
                    modal.textlayer = static_cast<uint32_t>(read_unsigned(reader));
                }
                if ((info & 0x02u) != 0u) {
                    modal.texttype = static_cast<uint32_t>(read_unsigned(reader));
                }
                if ((info & 0x10u) != 0u) {
                    const int64_t x = read_integer(reader);
                    if (modal.absolute_pos) {
                        modal.text_pos.x = x;
                    } else {
                        modal.text_pos.x = common::checked_add(modal.text_pos.x, x, "oasis index: a relative text x");
                    }
                }
                if ((info & 0x08u) != 0u) {
                    const int64_t y = read_integer(reader);
                    if (modal.absolute_pos) {
                        modal.text_pos.y = y;
                    } else {
                        modal.text_pos.y = common::checked_add(modal.text_pos.y, y, "oasis index: a relative text y");
                    }
                }
                if ((info & 0x04u) != 0u) {
                    modal.repetition_index =
                        read_repetition_descriptor(index, reader, modal.repetition_index);
                }

                if (current_cell == nullptr) {
                    throw std::runtime_error(
                        "oasis index: text record outside any cell");
                }
                TextRecord text;
                text.textlayer = modal.textlayer;
                text.texttype = modal.texttype;
                text.position = modal.text_pos;
                text.string_index = string_index;
                text.repetition_index =
                    (info & 0x04u) != 0u ? modal.repetition_index : kInvalidIndex;
                current_cell->text_record_indices.push_back(
                    static_cast<uint32_t>(index.text_records.size()));
                index.text_records.push_back(text);

                // Collected with repeats (only a run of one key collapses
                // here) and deduplicated once, in order, when the cell names
                // are resolved -- see dedupe_keep_order.
                const uint64_t key =
                    make_layer_key(modal.textlayer, modal.texttype);
                if (current_cell->local_label_keys.empty() ||
                    current_cell->local_label_keys.back() != key) {
                    current_cell->local_label_keys.push_back(key);
                }
            } break;
            case OasisRecord::RECTANGLE: {
                if (current_cell == nullptr) {
                    throw std::runtime_error("oasis index: rectangle record outside any cell");
                }

                GeometryRecord geometry;
                geometry.kind = IndexedRecordKind::Rectangle;

                const uint8_t info = reader.read_byte();
                if ((info & 0x01u) != 0u) modal.layer = static_cast<uint32_t>(read_unsigned(reader));
                if ((info & 0x02u) != 0u) modal.datatype = static_cast<uint32_t>(read_unsigned(reader));
                if ((info & 0x40u) != 0u) modal.geom_dim.x = to_dimension(read_unsigned(reader), "rectangle width");
                if ((info & 0x20u) != 0u) {
                    modal.geom_dim.y = to_dimension(read_unsigned(reader), "rectangle height");
                } else if ((info & 0x80u) != 0u) {
                    modal.geom_dim.y = modal.geom_dim.x;
                }
                if ((info & 0x10u) != 0u) {
                    const int64_t x = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.x = x;
                    else modal.geom_pos.x = common::checked_add(modal.geom_pos.x, x, "oasis index: a relative x position");
                }
                if ((info & 0x08u) != 0u) {
                    const int64_t y = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.y = y;
                    else modal.geom_pos.y = common::checked_add(modal.geom_pos.y, y, "oasis index: a relative y position");
                }

                geometry.set_layer(modal.layer, modal.datatype);
                geometry.origin_x = modal.geom_pos.x;
                geometry.origin_y = modal.geom_pos.y;
                geometry.dim_x = modal.geom_dim.x;
                geometry.dim_y = modal.geom_dim.y;
                geometry.bbox =
                    bbox_from_rectangle(geometry.origin_x, geometry.origin_y, geometry.dim_x, geometry.dim_y);

                if ((info & 0x04u) != 0u) {
                    geometry.repetition_index =
                        read_repetition_descriptor(index, reader, modal.repetition_index);
                    modal.repetition_index = geometry.repetition_index;
                    geometry.bbox = repetition_bbox(index, geometry.bbox, index.repetitions[geometry.repetition_index]);
                }

                current_cell->geometry_record_indices.push_back(
                    static_cast<uint32_t>(index.geometry_records.size()));
                current_cell->local_layer_keys.push_back(
                    make_layer_key(modal.layer, modal.datatype));
                current_cell->local_bbox.merge(geometry.bbox);
                index.geometry_records.push_back(std::move(geometry));
            } break;
            case OasisRecord::POLYGON: {
                if (current_cell == nullptr) {
                    throw std::runtime_error("oasis index: polygon record outside any cell");
                }

                GeometryRecord geometry;
                geometry.kind = IndexedRecordKind::Polygon;

                const uint8_t info = reader.read_byte();
                if ((info & 0x01u) != 0u) modal.layer = static_cast<uint32_t>(read_unsigned(reader));
                if ((info & 0x02u) != 0u) modal.datatype = static_cast<uint32_t>(read_unsigned(reader));
                if ((info & 0x20u) != 0u) {
                    modal.polygon_point_list_index =
                        append_point_list(index, read_point_list_descriptor(reader, true));
                }
                if ((info & 0x10u) != 0u) {
                    const int64_t x = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.x = x;
                    else modal.geom_pos.x = common::checked_add(modal.geom_pos.x, x, "oasis index: a relative x position");
                }
                if ((info & 0x08u) != 0u) {
                    const int64_t y = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.y = y;
                    else modal.geom_pos.y = common::checked_add(modal.geom_pos.y, y, "oasis index: a relative y position");
                }

                geometry.set_layer(modal.layer, modal.datatype);
                geometry.origin_x = modal.geom_pos.x;
                geometry.origin_y = modal.geom_pos.y;
                geometry.point_list_index = modal.polygon_point_list_index;
                geometry.bbox = shifted_bbox(
                    index.point_lists[geometry.point_list_index].local_bbox,
                    geometry.origin_x,
                    geometry.origin_y);

                if ((info & 0x04u) != 0u) {
                    geometry.repetition_index =
                        read_repetition_descriptor(index, reader, modal.repetition_index);
                    modal.repetition_index = geometry.repetition_index;
                    geometry.bbox = repetition_bbox(index, geometry.bbox, index.repetitions[geometry.repetition_index]);
                }

                current_cell->geometry_record_indices.push_back(
                    static_cast<uint32_t>(index.geometry_records.size()));
                current_cell->local_layer_keys.push_back(
                    make_layer_key(modal.layer, modal.datatype));
                current_cell->local_bbox.merge(geometry.bbox);
                index.geometry_records.push_back(std::move(geometry));
            } break;
            case OasisRecord::PATH: {
                if (current_cell == nullptr) {
                    throw std::runtime_error("oasis index: path record outside any cell");
                }

                GeometryRecord geometry;
                geometry.kind = IndexedRecordKind::Path;

                const uint8_t info = reader.read_byte();
                if ((info & 0x01u) != 0u) modal.layer = static_cast<uint32_t>(read_unsigned(reader));
                if ((info & 0x02u) != 0u) modal.datatype = static_cast<uint32_t>(read_unsigned(reader));
                if ((info & 0x40u) != 0u) {
                    modal.path_halfwidth = to_dimension(read_unsigned(reader), "path halfwidth");
                }
                if ((info & 0x80u) != 0u) {
                    const uint8_t extension_scheme = reader.read_byte();
                    switch (extension_scheme & 0x0Cu) {
                        case 0x04u: modal.path_extension_start = 0; break;
                        case 0x08u: modal.path_extension_start = modal.path_halfwidth; break;
                        case 0x0Cu: modal.path_extension_start = read_integer(reader); break;
                        default: break;
                    }
                    switch (extension_scheme & 0x03u) {
                        case 0x01u: modal.path_extension_end = 0; break;
                        case 0x02u: modal.path_extension_end = modal.path_halfwidth; break;
                        case 0x03u: modal.path_extension_end = read_integer(reader); break;
                        default: break;
                    }
                }
                if ((info & 0x20u) != 0u) {
                    modal.path_point_list_index =
                        append_point_list(index, read_point_list_descriptor(reader, false));
                }
                if ((info & 0x10u) != 0u) {
                    const int64_t x = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.x = x;
                    else modal.geom_pos.x = common::checked_add(modal.geom_pos.x, x, "oasis index: a relative x position");
                }
                if ((info & 0x08u) != 0u) {
                    const int64_t y = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.y = y;
                    else modal.geom_pos.y = common::checked_add(modal.geom_pos.y, y, "oasis index: a relative y position");
                }

                geometry.set_layer(modal.layer, modal.datatype);
                geometry.origin_x = modal.geom_pos.x;
                geometry.origin_y = modal.geom_pos.y;
                geometry.path_halfwidth() = modal.path_halfwidth;
                geometry.path_extension_start() = modal.path_extension_start;
                geometry.path_extension_end() = modal.path_extension_end;
                geometry.point_list_index = modal.path_point_list_index;
                geometry.bbox = shifted_bbox(
                    index.point_lists[geometry.point_list_index].local_bbox,
                    geometry.origin_x,
                    geometry.origin_y);
                const int64_t path_margin =
                    geometry.path_halfwidth() +
                    std::max(
                        std::abs(geometry.path_extension_start()),
                        std::abs(geometry.path_extension_end()));
                geometry.bbox = expanded_bbox(geometry.bbox, path_margin);

                if ((info & 0x04u) != 0u) {
                    geometry.repetition_index =
                        read_repetition_descriptor(index, reader, modal.repetition_index);
                    modal.repetition_index = geometry.repetition_index;
                    geometry.bbox = repetition_bbox(index, geometry.bbox, index.repetitions[geometry.repetition_index]);
                }

                current_cell->geometry_record_indices.push_back(
                    static_cast<uint32_t>(index.geometry_records.size()));
                current_cell->local_layer_keys.push_back(
                    make_layer_key(modal.layer, modal.datatype));
                current_cell->local_bbox.merge(geometry.bbox);
                index.geometry_records.push_back(std::move(geometry));
            } break;
            case OasisRecord::TRAPEZOID_AB:
            case OasisRecord::TRAPEZOID_A:
            case OasisRecord::TRAPEZOID_B: {
                if (current_cell == nullptr) {
                    throw std::runtime_error("oasis index: trapezoid record outside any cell");
                }

                GeometryRecord geometry;
                geometry.kind = IndexedRecordKind::Trapezoid;

                const uint8_t info = reader.read_byte();
                if ((info & 0x01u) != 0u) modal.layer = static_cast<uint32_t>(read_unsigned(reader));
                if ((info & 0x02u) != 0u) modal.datatype = static_cast<uint32_t>(read_unsigned(reader));
                if ((info & 0x40u) != 0u) modal.geom_dim.x = to_dimension(read_unsigned(reader), "trapezoid width");
                if ((info & 0x20u) != 0u) modal.geom_dim.y = to_dimension(read_unsigned(reader), "trapezoid height");

                geometry.trapezoid_vertical = (info & 0x80u) != 0u;
                if (record == OasisRecord::TRAPEZOID_AB) {
                    geometry.trapezoid_delta_a() = read_integer(reader);
                    geometry.trapezoid_delta_b() = read_integer(reader);
                } else if (record == OasisRecord::TRAPEZOID_A) {
                    geometry.trapezoid_delta_a() = read_integer(reader);
                } else {
                    geometry.trapezoid_delta_b() = read_integer(reader);
                }

                if ((info & 0x10u) != 0u) {
                    const int64_t x = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.x = x;
                    else modal.geom_pos.x = common::checked_add(modal.geom_pos.x, x, "oasis index: a relative x position");
                }
                if ((info & 0x08u) != 0u) {
                    const int64_t y = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.y = y;
                    else modal.geom_pos.y = common::checked_add(modal.geom_pos.y, y, "oasis index: a relative y position");
                }

                geometry.set_layer(modal.layer, modal.datatype);
                geometry.origin_x = modal.geom_pos.x;
                geometry.origin_y = modal.geom_pos.y;
                geometry.dim_x = modal.geom_dim.x;
                geometry.dim_y = modal.geom_dim.y;
                geometry.bbox = bbox_from_trapezoid(
                    geometry.trapezoid_vertical,
                    geometry.origin_x,
                    geometry.origin_y,
                    geometry.dim_x,
                    geometry.dim_y,
                    geometry.trapezoid_delta_a(),
                    geometry.trapezoid_delta_b());

                if ((info & 0x04u) != 0u) {
                    geometry.repetition_index =
                        read_repetition_descriptor(index, reader, modal.repetition_index);
                    modal.repetition_index = geometry.repetition_index;
                    geometry.bbox = repetition_bbox(index, geometry.bbox, index.repetitions[geometry.repetition_index]);
                }

                current_cell->geometry_record_indices.push_back(
                    static_cast<uint32_t>(index.geometry_records.size()));
                current_cell->local_layer_keys.push_back(
                    make_layer_key(modal.layer, modal.datatype));
                current_cell->local_bbox.merge(geometry.bbox);
                index.geometry_records.push_back(std::move(geometry));
            } break;
            case OasisRecord::CTRAPEZOID: {
                if (current_cell == nullptr) {
                    throw std::runtime_error("oasis index: ctrapezoid record outside any cell");
                }

                GeometryRecord geometry;
                geometry.kind = IndexedRecordKind::CTrapezoid;

                const uint8_t info = reader.read_byte();
                if ((info & 0x01u) != 0u) modal.layer = static_cast<uint32_t>(read_unsigned(reader));
                if ((info & 0x02u) != 0u) modal.datatype = static_cast<uint32_t>(read_unsigned(reader));
                if ((info & 0x80u) != 0u) modal.ctrapezoid_type = reader.read_byte();
                if ((info & 0x40u) != 0u) modal.geom_dim.x = to_dimension(read_unsigned(reader), "ctrapezoid width");
                if ((info & 0x20u) != 0u) modal.geom_dim.y = to_dimension(read_unsigned(reader), "ctrapezoid height");
                if ((info & 0x10u) != 0u) {
                    const int64_t x = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.x = x;
                    else modal.geom_pos.x = common::checked_add(modal.geom_pos.x, x, "oasis index: a relative x position");
                }
                if ((info & 0x08u) != 0u) {
                    const int64_t y = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.y = y;
                    else modal.geom_pos.y = common::checked_add(modal.geom_pos.y, y, "oasis index: a relative y position");
                }

                geometry.set_layer(modal.layer, modal.datatype);
                geometry.origin_x = modal.geom_pos.x;
                geometry.origin_y = modal.geom_pos.y;
                geometry.dim_x = modal.geom_dim.x;
                geometry.dim_y = modal.geom_dim.y;
                geometry.ctrapezoid_type = modal.ctrapezoid_type;
                geometry.bbox = bbox_from_ctrapezoid(
                    geometry.ctrapezoid_type,
                    geometry.origin_x,
                    geometry.origin_y,
                    geometry.dim_x,
                    geometry.dim_y);

                if ((info & 0x04u) != 0u) {
                    geometry.repetition_index =
                        read_repetition_descriptor(index, reader, modal.repetition_index);
                    modal.repetition_index = geometry.repetition_index;
                    geometry.bbox = repetition_bbox(index, geometry.bbox, index.repetitions[geometry.repetition_index]);
                }

                current_cell->geometry_record_indices.push_back(
                    static_cast<uint32_t>(index.geometry_records.size()));
                current_cell->local_layer_keys.push_back(
                    make_layer_key(modal.layer, modal.datatype));
                current_cell->local_bbox.merge(geometry.bbox);
                index.geometry_records.push_back(std::move(geometry));
            } break;
            case OasisRecord::CIRCLE: {
                if (current_cell == nullptr) {
                    throw std::runtime_error("oasis index: circle record outside any cell");
                }

                GeometryRecord geometry;
                geometry.kind = IndexedRecordKind::Circle;

                const uint8_t info = reader.read_byte();
                if ((info & 0x01u) != 0u) modal.layer = static_cast<uint32_t>(read_unsigned(reader));
                if ((info & 0x02u) != 0u) modal.datatype = static_cast<uint32_t>(read_unsigned(reader));
                if ((info & 0x20u) != 0u) {
                    modal.circle_radius = to_dimension(read_unsigned(reader), "circle radius");
                }
                if ((info & 0x10u) != 0u) {
                    const int64_t x = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.x = x;
                    else modal.geom_pos.x = common::checked_add(modal.geom_pos.x, x, "oasis index: a relative x position");
                }
                if ((info & 0x08u) != 0u) {
                    const int64_t y = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.y = y;
                    else modal.geom_pos.y = common::checked_add(modal.geom_pos.y, y, "oasis index: a relative y position");
                }

                geometry.set_layer(modal.layer, modal.datatype);
                geometry.origin_x = modal.geom_pos.x;
                geometry.origin_y = modal.geom_pos.y;
                geometry.circle_radius() = modal.circle_radius;
                for (const int64_t operand :
                     {geometry.origin_x, geometry.origin_y, geometry.circle_radius()}) {
                    common::require_magnitude_at_most(operand, kShapeOperandLimit, kShapeOperand);
                }
                geometry.bbox = common::BBox {
                    geometry.origin_x - geometry.circle_radius(),
                    geometry.origin_y - geometry.circle_radius(),
                    geometry.origin_x + geometry.circle_radius(),
                    geometry.origin_y + geometry.circle_radius(),
                };

                if ((info & 0x04u) != 0u) {
                    geometry.repetition_index =
                        read_repetition_descriptor(index, reader, modal.repetition_index);
                    modal.repetition_index = geometry.repetition_index;
                    geometry.bbox = repetition_bbox(index, geometry.bbox, index.repetitions[geometry.repetition_index]);
                }

                current_cell->geometry_record_indices.push_back(
                    static_cast<uint32_t>(index.geometry_records.size()));
                current_cell->local_layer_keys.push_back(
                    make_layer_key(modal.layer, modal.datatype));
                current_cell->local_bbox.merge(geometry.bbox);
                index.geometry_records.push_back(std::move(geometry));
            } break;
            case OasisRecord::PROPERTY:
            case OasisRecord::LAST_PROPERTY: {
                const uint8_t info =
                    record == OasisRecord::LAST_PROPERTY ? static_cast<uint8_t>(0x08u) : reader.read_byte();
                if ((info & 0x04u) != 0u) {
                    if ((info & 0x02u) != 0u) {
                        static_cast<void>(read_unsigned(reader));
                    } else {
                        static_cast<void>(read_string_bytes(reader));
                    }
                }
                if ((info & 0x08u) == 0u) {
                    uint64_t count = info >> 4;
                    if (count == 15) {
                        count = read_unsigned(reader);
                    }
                    for (uint64_t i = 0; i < count; ++i) {
                        skip_property_value(reader);
                    }
                }
            } break;
            case OasisRecord::XNAME_IMPLICIT:
                static_cast<void>(read_unsigned(reader));
                static_cast<void>(read_string_bytes(reader));
                break;
            case OasisRecord::XNAME:
                static_cast<void>(read_unsigned(reader));
                static_cast<void>(read_string_bytes(reader));
                static_cast<void>(read_unsigned(reader));
                break;
            case OasisRecord::XELEMENT:
                static_cast<void>(read_unsigned(reader));
                static_cast<void>(read_string_bytes(reader));
                break;
            case OasisRecord::XGEOMETRY: {
                const uint8_t info = reader.read_byte();
                static_cast<void>(read_unsigned(reader));
                if ((info & 0x01u) != 0u) modal.layer = static_cast<uint32_t>(read_unsigned(reader));
                if ((info & 0x02u) != 0u) modal.datatype = static_cast<uint32_t>(read_unsigned(reader));
                static_cast<void>(read_string_bytes(reader));
                if ((info & 0x10u) != 0u) {
                    const int64_t x = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.x = x;
                    else modal.geom_pos.x = common::checked_add(modal.geom_pos.x, x, "oasis index: a relative x position");
                }
                if ((info & 0x08u) != 0u) {
                    const int64_t y = read_integer(reader);
                    if (modal.absolute_pos) modal.geom_pos.y = y;
                    else modal.geom_pos.y = common::checked_add(modal.geom_pos.y, y, "oasis index: a relative y position");
                }
                if ((info & 0x04u) != 0u) {
                    modal.repetition_index =
                        read_repetition_descriptor(index, reader, modal.repetition_index);
                }
            } break;
            case OasisRecord::CBLOCK: {
                const uint64_t compression_type = read_unsigned(reader);
                const uint64_t uncompressed_size = read_unsigned(reader);
                const uint64_t compressed_size = read_unsigned(reader);
                const RawSpan compressed = reader.read_span(compressed_size);
                if (compression_type != 0) {
                    throw std::runtime_error("oasis index: unsupported CBLOCK compression method");
                }
                reader.push_frame(
                    inflate_raw_deflate(index.byte_store, index.byte_store.view(compressed), uncompressed_size));
            } break;
            default:
                throw std::runtime_error(
                    "oasis index: unsupported record " +
                    record_name(raw_record) + " (id " +
                    std::to_string(static_cast<unsigned>(raw_record)) +
                    ") at offset " + std::to_string(record_start.offset)
                );
        }
    }

    cell_names.finish();
    text_strings.finish();
    resolve_cell_names(index);
    resolve_placements(index);

    std::vector<uint8_t> open(index.cells.size(), 0);
    for (const std::string& top_name : index.top_cells) {
        const auto it = index.cell_map.find(top_name);
        if (it != index.cell_map.end()) {
            calculate_global_bbox(it->second, index, open);
        }
    }

    return index;
}

} // namespace davinci::io::parsers::oasis
