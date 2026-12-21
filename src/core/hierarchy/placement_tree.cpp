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

#include "hierarchy/placement_tree.hpp"
#include "../../kernel/port/p5/transforms.hpp"
#include "hierarchy/deep_scalar.hpp"
#include "hierarchy/projection_columns.hpp"
#include "hierarchy/tree_columns.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

namespace davinci::hierarchy {

namespace {

// The deepest hierarchy the flatten accepts. Release 1.2.0's level fixpoint
// gave up after 300 rounds and called the graph cyclic; the same bound is kept,
// and it keeps the walk's recursion (one frame per level) small.
constexpr uint32_t kMaxLevels = 300;

// Rings per unit of parallel work when a cell's rings are split across
// threads. Large enough that the per-unit walk restart is noise beside the
// vertices written, small enough that one monster cell spreads over threads.
constexpr uint64_t kRingsPerWorkUnit = 4096;

// One coordinate of a store column, whichever width the run holds it at.
int64_t coordinate_at(const common::CoordColumn& column, std::size_t row) {
    return column.width == common::CoordWidth::Int32
               ? static_cast<int64_t>(column.v32[row])
               : column.v64[row];
}

// A floored floating `%` (remainder): the C library's fmod,
// moved into the divisor's sign. Exact -- fmod never rounds -- and it keeps a
// negative zero.
double remainder_360(double angle) {
    return port::p5::transform::remainder_360(angle);
}

// Round half away from zero: the engine's one sanctioned rounding of a
// transformed coordinate (compute/transform.py: _round_half_away), spelled
// the same way so the two agree on every tie.
double round_half_away(double value) {
    return port::p5::transform::round_half_away(value);
}

// Integer arithmetic at the run's width WRAPS (two's complement): the sums are
// formed modulo 2^64 and narrowed, which is the same answer modulo 2^32 for
// an int32 run and never trips signed-overflow undefined behaviour.
template <typename T>
T wrap(uint64_t value) {
    return static_cast<T>(static_cast<std::make_signed_t<uint64_t>>(value));
}

// A coordinate of either width as the unsigned 64-bit pattern of its signed
// value: the operand form of the wrapping sums above.
template <typename T>
uint64_t widen(T value) {
    return static_cast<uint64_t>(static_cast<int64_t>(value));
}

// Compose a child's linear part (the placement's) under its parent's
// (the occurrence's): release 1.2.0's compose_transform, minus the offset.
LinearPart compose_linear(const LinearPart& child, const LinearPart& parent) {
    return port::p5::transform::compose(child, parent);
}

// Whether a linear part is applied by sign and swap: a whole number of
// quarter turns at magnification exactly 1 (build_variant_matrix's test).
bool is_orthogonal(const LinearPart& part) {
    return port::p5::transform::orthogonal(part);
}

// The cell_frames() bit one composed linear part contributes: identity,
// turned (an orthogonal rotation or mirror) or skewed (anything else).
uint8_t frame_bit_of(const LinearPart& part) {
    if (!is_orthogonal(part)) return PlacementTree::kFrameSkewed;
    const bool identity = std::fmod(part.angle_degrees, 360.0) == 0.0 && !part.mirror;
    return identity ? PlacementTree::kFrameIdentity : PlacementTree::kFrameTurned;
}

// Whether the closed ring of `count` vertices has an edge that is neither
// horizontal nor vertical (the closing edge included). O(count).
template <typename T>
bool ring_has_sloped_edge(const T* x, const T* y, int64_t count) {
    for (int64_t k = 0; k < count; ++k) {
        const int64_t next = k + 1 == count ? 0 : k + 1;
        if (x[k] != x[next] && y[k] != y[next]) return true;
    }
    return false;
}

// Apply a placed transform to one point: the linear part, then the offset.
// Orthogonal: the exact integer matrix plus the integer offset. Otherwise the
// point is placed with ONE rounding, round(linear(p) + exact displacement):
// the products taken one at a time (no fused multiply-add, as the reader's
// build compiles), summed, the displacement added, then rounded half away
// from zero. With an integer displacement this equals rounding linear(p) and
// adding the offset, so single-level placements are unchanged.
template <typename T>
inline void apply_transform(const PlacedTransform<T>& t, T px, T py, T& qx, T& qy) {
    if (t.orthogonal) {
        port::p5::transform::apply(t, px, py, qx, qy);
        return;
    }
    const double fx = static_cast<double>(px), fy = static_cast<double>(py);
    const double ax = t.entries.a * fx, by = t.entries.b * fy;
    const double cx = t.entries.c * fx, dy = t.entries.d * fy;
    qx = static_cast<T>(round_half_away((ax + by) + t.fx));
    qy = static_cast<T>(round_half_away((cx + dy) + t.fy));
}

// A top-frame move vector taken back into one occurrence's cell frame.
// Orthogonal: (ix, iy), exact. Otherwise (fx, fy), integral doubles.
struct CellFrameShift {
    int64_t ix = 0, iy = 0;
    double fx = 0.0, fy = 0.0;
};

// d' = L^-1 v for the occurrence's linear part L. For an orthogonal one L is
// a signed permutation, so L^-1 is its transpose, d' is exact and L d' = v.
// Otherwise d' is the inverse 2 x 2 matrix applied in doubles and rounded
// half away from zero -- the cell-frame vector a deep move applies. O(1).
template <typename T>
CellFrameShift cell_frame_shift(const PlacedTransform<T>& t, int64_t vx, int64_t vy) {
    CellFrameShift s;
    if (t.orthogonal) {
        s.ix = int64_t(t.m00) * vx + int64_t(t.m10) * vy;
        s.iy = int64_t(t.m01) * vx + int64_t(t.m11) * vy;
        return s;
    }
    const double a = t.entries.a, b = t.entries.b, c = t.entries.c, d = t.entries.d;
    const double det = a * d - b * c;
    s.fx = round_half_away((d * static_cast<double>(vx) - b * static_cast<double>(vy)) / det);
    s.fy = round_half_away((a * static_cast<double>(vy) - c * static_cast<double>(vx)) / det);
    return s;
}

// Place a cell-frame point moved by d' first: round(L (p + d') + displacement).
// Orthogonal: L p + v + offset in 64 bits (L d' = v exactly). Otherwise the
// moved point is formed in doubles (no run-width intermediate), the products
// taken one at a time and the exact displacement added before the one
// rounding, as apply_transform does. The caller has bounded the result
// (move_each_image grows the extent bound by the vector).
template <typename T>
inline void apply_moved(const PlacedTransform<T>& t, const CellFrameShift& s, T px, T py, T& qx, T& qy) {
    if (t.orthogonal) {
        const int64_t mx = int64_t(t.m00) * (int64_t(px) + s.ix) + int64_t(t.m01) * (int64_t(py) + s.iy);
        const int64_t my = int64_t(t.m10) * (int64_t(px) + s.ix) + int64_t(t.m11) * (int64_t(py) + s.iy);
        qx = static_cast<T>(mx + int64_t(t.dx));
        qy = static_cast<T>(my + int64_t(t.dy));
        return;
    }
    const double x = static_cast<double>(px) + s.fx, y = static_cast<double>(py) + s.fy;
    const double ax = t.entries.a * x, by = t.entries.b * y;
    const double cx = t.entries.c * x, dy = t.entries.d * y;
    qx = static_cast<T>(round_half_away((ax + by) + t.fx));
    qy = static_cast<T>(round_half_away((cx + dy) + t.fy));
}

// The sign of a ring's doubled signed area, exactly: products of coordinate
// differences in 128 bits, so no frame and no width can overflow it.
template <typename T>
int8_t winding_sign(const T* x, const T* y, int64_t count) {
    if (count < 3) return 0;
    const __int128 x0 = x[0];
    const __int128 y0 = y[0];
    __int128 doubled = 0;
    for (int64_t k = 1; k + 1 < count; ++k) {
        const __int128 ax = x[k] - x0, ay = y[k] - y0;
        const __int128 bx = x[k + 1] - x0, by = y[k + 1] - y0;
        doubled += ax * by - bx * ay;
    }
    return doubled > 0 ? 1 : (doubled < 0 ? -1 : 0);
}

// Box arithmetic in the work type. int64 WRAPS (two's complement): the empty
// box's sentinels are the coordinate type's extremes, and on an int64 run a
// mirrored sentinel overflows -- harmlessly, since `has` masks it, but it
// must not be undefined behaviour. float64 is plain IEEE.
inline int64_t box_mul(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}
inline double box_mul(double a, double b) { return a * b; }
inline int64_t box_add(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
}
inline double box_add(double a, double b) { return a + b; }

// The cells in order of ascending level (stable on cell id), for passes that
// must see every parent before its children. A counting sort: levels are few.
std::vector<uint32_t> cells_by_level(const std::vector<uint16_t>& level, uint16_t max_level) {
    std::vector<uint64_t> start(static_cast<std::size_t>(max_level) + 2u, 0);
    for (uint16_t lv : level) ++start[lv + 1u];
    for (std::size_t i = 1; i < start.size(); ++i) start[i] += start[i - 1];
    std::vector<uint32_t> order(level.size());
    for (uint32_t cell = 0; cell < level.size(); ++cell) order[start[level[cell]]++] = cell;
    return order;
}

}  // namespace

// The matrix of a linear part, from the C library's cos and sin (see the
// header: this is the only place the entries are computed).
LinearEntries linear_entries(const LinearPart& part) noexcept {
    const auto e = port::p5::transform::entries(part);
    return {e[0], e[1], e[2], e[3]};
}

// Column form of linear_entries, one row at a time.
void linear_entries_columns(const double* angle_degrees, const double* magnification,
                            const uint8_t* mirror, std::size_t count, double* a, double* b,
                            double* c, double* d) noexcept {
    linear_entries_columns(angle_degrees, magnification, mirror, count, a, b, c, d, nullptr, count);
}

void linear_entries_columns(const double* angle_degrees, const double* magnification,
                            const uint8_t* mirror, std::size_t count, double* a, double* b,
                            double* c, double* d, const int64_t* rows, std::size_t source_count) {
    for (std::size_t i = 0; i < count; ++i) {
        const size_t src = rows ? static_cast<size_t>(rows[i]) : i;
        if (src >= source_count) throw std::out_of_range("variant row outside registry");
        const LinearEntries entries =
            linear_entries(LinearPart {angle_degrees[src], magnification[src], mirror[src] != 0});
        a[i] = entries.a;
        b[i] = entries.b;
        c[i] = entries.c;
        d[i] = entries.d;
    }
}

// ============================================================ PlacementTree

// Mix the key's two bit patterns and the mirror into one hash; the closure
// holds a handful of parts, so any reasonable spread will do.
std::size_t PlacementTree::LinearKeyHash::operator()(const LinearKey& key) const noexcept {
    uint64_t h = key.angle_bits * 0x9E3779B97F4A7C15ull;
    h ^= key.mag_bits + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    return static_cast<std::size_t>(h ^ (key.mirror ? 0x5bd1e995ull : 0ull));
}

// The bits of the part as the key. Adding 0.0 folds a negative zero onto
// the positive one: the two are the same angle and must be one entry.
PlacementTree::LinearKey PlacementTree::key_of(const LinearPart& part) noexcept {
    LinearKey key {};
    const double angle = part.angle_degrees + 0.0;
    const double mag = part.magnification + 0.0;
    std::memcpy(&key.angle_bits, &angle, sizeof(double));
    std::memcpy(&key.mag_bits, &mag, sizeof(double));
    key.mirror = part.mirror;
    return key;
}

// Build in the order every later step depends on: the graph, its levels and
// top, what the top reaches (which may re-level the graph), the row indices,
// the counts, and the closure of linear parts.
PlacementTree::PlacementTree(const LayoutDatabase& db, int64_t chosen_top)
    : m_db(&db), m_width(db.coord_width()) {
    const DesignRegistry& design = db.geometry().design;
    if (design.instances.size() + design.arrays.size() >=
        static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("placement tree: more than 2^32 placement rows");
    }
    m_single_count = static_cast<uint32_t>(design.instances.size());
    m_lattice_count = static_cast<uint32_t>(design.arrays.size());
    read_cells(design);
    compute_levels(nullptr);
    settle_top(chosen_top);
    compute_reach();
    index_placements(design);
    compute_multiplicity();
    compute_extent_bounds();
    close_linear_parts(design);
}

// The run's width is what the coordinate columns the tree views are held at;
// a promotion moves them, so it is the one change the tree must notice.
bool PlacementTree::matches_store() const noexcept {
    return m_db->coord_width() == m_width;
}

// From the column taken at build (4 B per variant; every placement row names
// a variant the open made, so the walk's lookups stay in one small array).
// A variant added since -- a layer read interns its cells' identity variants
// -- is read through the LIVE registry, which grows and reallocates, so no
// pointer into it is kept across calls.
uint32_t PlacementTree::cell_of_variant(uint32_t variant) const {
    if (variant < m_variant_cell.size()) return m_variant_cell[variant];
    return m_db->geometry().design.variants.records()[variant].cell;
}

// How many variants the registry holds now (it grows with layer reads).
std::size_t PlacementTree::variant_count() const {
    return m_db->geometry().design.variants.size();
}

// The dedup variant edge list, as cells. It is a few hundred entries even on
// a design with millions of placements, so every graph question runs on it.
void PlacementTree::read_cells(const DesignRegistry& design) {
    m_cell_count = static_cast<uint32_t>(m_db->cells().size());
    const std::vector<CellTransRecord>& records = design.variants.records();
    m_variant_cell.resize(records.size());
    for (std::size_t v = 0; v < records.size(); ++v) m_variant_cell[v] = records[v].cell;
    const std::size_t edges = design.edge_parent_ct.size();
    m_edge_parent.resize(edges);
    m_edge_child.resize(edges);
    for (std::size_t e = 0; e < edges; ++e) {
        m_edge_parent[e] = cell_of_variant(design.edge_parent_ct[e]);
        m_edge_child[e] = cell_of_variant(design.edge_ref_ct[e]);
    }
}

// Longest-path level per cell over the edges (all of them, or the ones
// `edge_alive` marks): every parent strictly above every child, which is what
// makes a top-down level schedule valid. A topological pass rather than a
// fixpoint; a cycle (or a depth past kMaxLevels) raises the error release
// 1.2.0's fixpoint raised.
void PlacementTree::compute_levels(const std::vector<uint8_t>* edge_alive) {
    const std::size_t edges = m_edge_parent.size();
    std::vector<uint64_t> first(static_cast<std::size_t>(m_cell_count) + 1u, 0);
    std::vector<uint32_t> waiting(m_cell_count, 0);
    for (std::size_t e = 0; e < edges; ++e) {
        if (edge_alive != nullptr && !(*edge_alive)[e]) continue;
        ++first[m_edge_parent[e] + 1u];
        ++waiting[m_edge_child[e]];
    }
    for (std::size_t c = 1; c < first.size(); ++c) first[c] += first[c - 1];
    std::vector<uint32_t> out_child(first.back());
    std::vector<uint64_t> cursor(first.begin(), first.end() - 1);
    for (std::size_t e = 0; e < edges; ++e) {
        if (edge_alive != nullptr && !(*edge_alive)[e]) continue;
        out_child[cursor[m_edge_parent[e]]++] = m_edge_child[e];
    }
    std::vector<uint32_t> level(m_cell_count, 0);
    std::vector<uint32_t> ready;
    ready.reserve(m_cell_count);
    for (uint32_t c = 0; c < m_cell_count; ++c) {
        if (waiting[c] == 0) ready.push_back(c);
    }
    std::size_t done = 0;
    uint32_t deepest = 0;
    while (done < ready.size()) {
        const uint32_t cell = ready[done++];
        deepest = std::max(deepest, level[cell]);
        for (uint64_t k = first[cell]; k < first[cell + 1]; ++k) {
            const uint32_t child = out_child[k];
            level[child] = std::max(level[child], level[cell] + 1u);
            if (--waiting[child] == 0) ready.push_back(child);
        }
    }
    if (done != m_cell_count || deepest >= kMaxLevels) {
        throw std::runtime_error("flatten: hierarchy deeper than 300 or cyclic");
    }
    m_level.assign(level.begin(), level.end());
    m_max_level = static_cast<uint16_t>(deepest);
}

// The top: the open's choice when it made one, else the one cell nothing
// places. Several roots with no choice is refused.
void PlacementTree::settle_top(int64_t chosen_top) {
    if (chosen_top >= 0) {
        if (chosen_top >= static_cast<int64_t>(m_cell_count)) {
            throw std::runtime_error("placement tree: chosen top is not a cell");
        }
        m_top = static_cast<uint32_t>(chosen_top);
        return;
    }
    std::vector<uint8_t> is_child(m_cell_count, 0);
    for (uint32_t child : m_edge_child) is_child[child] = 1;
    std::size_t roots = 0;
    for (uint32_t c = 0; c < m_cell_count; ++c) {
        if (!is_child[c]) {
            if (roots == 0) m_top = c;
            ++roots;
        }
    }
    if (roots != 1) {
        throw std::runtime_error("flatten needs exactly one top cell, found " +
                                 std::to_string(roots));
    }
}

// Which cells the top reaches. When some are not -- a multi-top file opened
// with an explicit top -- the graph is cut down to the top's subtree and
// re-levelled: a longest path through a dead parent is no constraint on this
// flatten (flatplan._levelize explains the failure it caused).
void PlacementTree::compute_reach() {
    m_reached.assign(m_cell_count, 0);
    m_reached[m_top] = 1;
    // Edges sorted by the parent's level: one ascending sweep settles reach,
    // since every edge into a cell comes from a strictly lower level.
    std::vector<std::size_t> order(m_edge_parent.size());
    for (std::size_t e = 0; e < order.size(); ++e) order[e] = e;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return m_level[m_edge_parent[a]] < m_level[m_edge_parent[b]];
    });
    for (std::size_t e : order) {
        if (m_reached[m_edge_parent[e]]) m_reached[m_edge_child[e]] = 1;
    }
    m_all_reached = std::all_of(m_reached.begin(), m_reached.end(),
                                [](uint8_t r) { return r != 0; });
    if (m_all_reached) {
        m_live_edge_parent = m_edge_parent;
        m_live_edge_child = m_edge_child;
        return;
    }
    std::vector<uint8_t> alive(m_edge_parent.size(), 0);
    for (std::size_t e = 0; e < alive.size(); ++e) {
        alive[e] = m_reached[m_edge_parent[e]];
        if (alive[e]) {
            m_live_edge_parent.push_back(m_edge_parent[e]);
            m_live_edge_child.push_back(m_edge_child[e]);
        }
    }
    compute_levels(&alive);
}

// The cell a placement sits in, from the row's parent variant.
uint32_t PlacementTree::parent_cell(uint32_t ref) const {
    const DesignRegistry& design = m_db->geometry().design;
    return is_lattice(ref)
               ? cell_of_variant(design.arrays.parent_cell_trans_id[ref - m_single_count])
               : cell_of_variant(design.instances.parent_cell_trans_id[ref]);
}

// The cell a placement places, from the row's referenced variant.
uint32_t PlacementTree::child_cell(uint32_t ref) const {
    const DesignRegistry& design = m_db->geometry().design;
    return is_lattice(ref)
               ? cell_of_variant(design.arrays.ref_cell_trans_id[ref - m_single_count])
               : cell_of_variant(design.instances.ref_cell_trans_id[ref]);
}

// Sites a placement stands for: one, or a lattice's columns x rows (64-bit:
// two 32-bit counts multiply past 32 bits).
uint64_t PlacementTree::site_count(uint32_t ref) const {
    if (!is_lattice(ref)) return 1;
    const ArrayInstanceArray& arrays = m_db->geometry().design.arrays;
    const uint32_t row = ref - m_single_count;
    return static_cast<uint64_t>(arrays.columns[row]) * arrays.rows[row];
}

// The two CSR indices over the live rows. BY PARENT: singles then lattices,
// by row -- the top-down passes. BY CHILD: by the parent's level, singles
// before lattices, then by row -- exactly the order in which a
// level-by-level composition (release 1.2.0's) delivers a cell's
// occurrences, which is what lets the walk reproduce that output order
// without materialising it.
void PlacementTree::index_placements(const DesignRegistry& design) {
    const uint32_t refs = m_single_count + m_lattice_count;
    std::vector<uint32_t> parent(refs), child(refs);
    std::vector<uint8_t> live(refs, 0);
    for (uint32_t s = 0; s < m_single_count; ++s) {
        parent[s] = cell_of_variant(design.instances.parent_cell_trans_id[s]);
        child[s] = cell_of_variant(design.instances.ref_cell_trans_id[s]);
        live[s] = m_reached[parent[s]];
        if (!m_all_reached && live[s]) m_live_single_rows.push_back(s);
    }
    for (uint32_t a = 0; a < m_lattice_count; ++a) {
        const uint32_t ref = m_single_count + a;
        parent[ref] = cell_of_variant(design.arrays.parent_cell_trans_id[a]);
        child[ref] = cell_of_variant(design.arrays.ref_cell_trans_id[a]);
        live[ref] = m_reached[parent[ref]];
        if (!m_all_reached && live[ref]) m_live_lattice_rows.push_back(a);
    }
    // The levels came from the dedup edge list; every live row must agree
    // with them (parent strictly above child), or the walk's frame stack --
    // sized by depth -- and its order would both be wrong. Cheap to prove.
    for (uint32_t r = 0; r < refs; ++r) {
        if (live[r] && m_level[parent[r]] >= m_level[child[r]]) {
            throw std::runtime_error(
                "placement tree: a placement row is missing from the variant edge list");
        }
    }
    // By parent: one stable counting sort on the parent cell.
    m_by_parent_offset.assign(static_cast<std::size_t>(m_cell_count) + 1u, 0);
    for (uint32_t r = 0; r < refs; ++r) {
        if (live[r]) ++m_by_parent_offset[parent[r] + 1u];
    }
    for (std::size_t c = 1; c < m_by_parent_offset.size(); ++c) {
        m_by_parent_offset[c] += m_by_parent_offset[c - 1];
    }
    m_by_parent.resize(m_by_parent_offset.back());
    {
        std::vector<uint64_t> cursor(m_by_parent_offset.begin(), m_by_parent_offset.end() - 1);
        for (uint32_t r = 0; r < refs; ++r) {
            if (live[r]) m_by_parent[cursor[parent[r]]++] = r;
        }
    }
    // By child: first a stable sort on (parent level, kind), then a stable
    // sort on the child -- two counting sorts, so the composite order falls out.
    const std::size_t keys = (static_cast<std::size_t>(m_max_level) + 1u) * 2u;
    std::vector<uint64_t> key_start(keys + 1u, 0);
    auto key_of_ref = [&](uint32_t r) {
        return static_cast<std::size_t>(m_level[parent[r]]) * 2u + (is_lattice(r) ? 1u : 0u);
    };
    for (uint32_t r = 0; r < refs; ++r) {
        if (live[r]) ++key_start[key_of_ref(r) + 1u];
    }
    for (std::size_t k = 1; k < key_start.size(); ++k) key_start[k] += key_start[k - 1];
    std::vector<uint32_t> by_key(key_start.back());
    for (uint32_t r = 0; r < refs; ++r) {
        if (live[r]) by_key[key_start[key_of_ref(r)]++] = r;
    }
    m_by_child_offset.assign(static_cast<std::size_t>(m_cell_count) + 1u, 0);
    for (uint32_t r : by_key) ++m_by_child_offset[child[r] + 1u];
    for (std::size_t c = 1; c < m_by_child_offset.size(); ++c) {
        m_by_child_offset[c] += m_by_child_offset[c - 1];
    }
    m_by_child.resize(m_by_child_offset.back());
    std::vector<uint64_t> cursor(m_by_child_offset.begin(), m_by_child_offset.end() - 1);
    for (uint32_t r : by_key) m_by_child[cursor[child[r]]++] = r;
}

// How many times each cell appears flat: one top-down sweep in level order,
// each placement adding its parent's count times its sites. A cell's count is
// final when its level is reached, because all its parents sit above it.
void PlacementTree::compute_multiplicity() {
    m_multiplicity.assign(m_cell_count, 0);
    m_multiplicity[m_top] = 1;
    for (uint32_t cell : cells_by_level(m_level, m_max_level)) {
        const uint64_t count = m_multiplicity[cell];
        if (count == 0) continue;
        for (const uint32_t* r = outgoing_begin(cell); r != outgoing_end(cell); ++r) {
            // The count WRAPS as a two's-complement int64 does (the plan reports the
            // same number either way), but a wrapped count is no size to
            // allocate by: the flag makes every expansion refuse instead.
            uint64_t& slot = m_multiplicity[child_cell(*r)];
            uint64_t added = 0, total = 0;
            const bool wrapped = __builtin_mul_overflow(count, site_count(*r), &added) |
                                 __builtin_add_overflow(slot, added, &total);
            slot = total;  // the modular sum either way
            if (wrapped || total > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                m_multiplicity_overflowed = true;
            }
        }
    }
}

namespace {

// A bound times a bound, where 0 times anything is 0: an infinite gain on a
// zero offset must not become NaN and hide the infinity elsewhere.
double scaled_bound(double gain, double extent) {
    return extent == 0.0 ? 0.0 : gain * extent;
}

// Infinity for anything that is not a finite non-negative number, so a NaN
// read from a crafted file can only make a bound larger, never pass a check.
double finite_or_infinite(double value) {
    return value >= 0.0 && value <= std::numeric_limits<double>::max()
               ? value
               : std::numeric_limits<double>::infinity();
}

}  // namespace

// |dx| and |dy| of a placement's offset at any of its sites, before its
// parent's transform: the row's own offset, plus a lattice's farthest site
// along each axis. In float64, so a product past 2^63 cannot wrap.
double PlacementTree::placement_offset_bound(uint32_t ref) const {
    const DesignRegistry& design = m_db->geometry().design;
    auto magnitude = [](int64_t value) { return std::fabs(static_cast<double>(value)); };
    if (!is_lattice(ref)) {
        return std::max(magnitude(coordinate_at(design.instances.x, ref)),
                        magnitude(coordinate_at(design.instances.y, ref)));
    }
    const ArrayInstanceArray& arrays = design.arrays;
    const uint32_t row = ref - m_single_count;
    const double columns = static_cast<double>(arrays.columns[row]);
    const double rows = static_cast<double>(arrays.rows[row]);
    const double last_column = columns > 0.0 ? columns - 1.0 : 0.0;
    const double last_row = rows > 0.0 ? rows - 1.0 : 0.0;
    const double reach_x = magnitude(coordinate_at(arrays.x, row)) +
                           last_column * magnitude(coordinate_at(arrays.col_step_x, row)) +
                           last_row * magnitude(coordinate_at(arrays.row_step_x, row));
    const double reach_y = magnitude(coordinate_at(arrays.y, row)) +
                           last_column * magnitude(coordinate_at(arrays.col_step_y, row)) +
                           last_row * magnitude(coordinate_at(arrays.row_step_y, row));
    return std::max(reach_x, reach_y);
}

// The Euclidean length of a placement's offset at any of its sites, before
// its parent's transform: the row's own offset plus the farthest site's
// column and row steps, by the triangle inequality. In float64.
double PlacementTree::placement_offset_length(uint32_t ref) const {
    const DesignRegistry& design = m_db->geometry().design;
    auto length = [](int64_t x, int64_t y) {
        return std::hypot(static_cast<double>(x), static_cast<double>(y));
    };
    if (!is_lattice(ref)) {
        return length(coordinate_at(design.instances.x, ref), coordinate_at(design.instances.y, ref));
    }
    const ArrayInstanceArray& arrays = design.arrays;
    const uint32_t row = ref - m_single_count;
    const double columns = static_cast<double>(arrays.columns[row]);
    const double rows = static_cast<double>(arrays.rows[row]);
    const double last_column = columns > 0.0 ? columns - 1.0 : 0.0;
    const double last_row = rows > 0.0 ? rows - 1.0 : 0.0;
    return length(coordinate_at(arrays.x, row), coordinate_at(arrays.y, row)) +
           last_column * length(coordinate_at(arrays.col_step_x, row),
                                coordinate_at(arrays.col_step_y, row)) +
           last_row * length(coordinate_at(arrays.row_step_x, row), coordinate_at(arrays.row_step_y, row));
}

// The per-cell extent bounds, top-down in level order so a cell's parents
// are final before it is read: an occurrence of a child is its placement's
// offset carried through an occurrence of the parent (at most the parent's
// gain times the offset, plus one dbu for the rounding a non-orthogonal
// parent applies) added to that parent occurrence's offset; its gain is the
// parent's times the placement's. TWO such bounds, each valid by itself
// (LayerExpansion takes the smaller):
//  - in the MAX NORM (reach_bound / gain_bound): an orthogonal level costs
//    nothing, but a rotated one can grow max(|x|, |y|) by |mag| * sqrt(2)
//    (a 45-degree turn of the corner (1, 1)), and that compounds per level;
//  - in LENGTH (reach_length_bound / gain_length_bound): a rotation and a
//    mirror keep a vector's length, so a level costs |mag| exactly.
// Both gains carry a factor 1 + 2^-30 per rotated level, which covers the
// matrix entries' float error (linear_entries' are mag times a rotation, a
// few last bits of |mag| at most) and every product's rounding over the
// 300 levels the tree allows.
// The first is the tight one for an orthogonal chain, the second for a
// rotated one (64 rotated levels at mag 1.01 grow by 1.9, not by 2^32).
// One pass over the live placement rows, 40 B per cell kept.
void PlacementTree::compute_extent_bounds() {
    const DesignRegistry& design = m_db->geometry().design;
    m_reach_bound.assign(m_cell_count, 0.0);
    m_gain_bound.assign(m_cell_count, 0.0);
    m_entry_bound.assign(m_cell_count, 0.0);
    m_reach_length.assign(m_cell_count, 0.0);
    m_gain_length.assign(m_cell_count, 0.0);
    m_gain_bound[m_top] = 1.0;
    m_gain_length[m_top] = 1.0;
    const double root_two = std::sqrt(2.0);
    const double entry_slack = 1.0 + std::ldexp(1.0, -30);
    for (uint32_t cell : cells_by_level(m_level, m_max_level)) {
        if (!m_reached[cell]) continue;
        const double parent_reach = m_reach_bound[cell];
        const double parent_gain = m_gain_bound[cell];
        const double parent_reach_length = m_reach_length[cell];
        const double parent_gain_length = m_gain_length[cell];
        for (const uint32_t* r = outgoing_begin(cell); r != outgoing_end(cell); ++r) {
            const uint32_t variant = is_lattice(*r)
                                         ? design.arrays.ref_cell_trans_id[*r - m_single_count]
                                         : design.instances.ref_cell_trans_id[*r];
            const LinearPart part = variant_linear(variant);
            const bool orthogonal = is_orthogonal(part);
            const double magnitude = std::fabs(part.magnification);
            const double gain = orthogonal ? 1.0 : finite_or_infinite(magnitude * root_two * entry_slack);
            const double gain_length = orthogonal ? 1.0 : finite_or_infinite(magnitude * entry_slack);
            const double offset = finite_or_infinite(placement_offset_bound(*r));
            const double offset_length = finite_or_infinite(placement_offset_length(*r));
            const uint32_t child = child_cell(*r);
            m_reach_bound[child] = std::max(
                m_reach_bound[child], parent_reach + scaled_bound(parent_gain, offset) + 1.0);
            m_gain_bound[child] = std::max(m_gain_bound[child], scaled_bound(parent_gain, gain));
            m_reach_length[child] =
                std::max(m_reach_length[child],
                         parent_reach_length + scaled_bound(parent_gain_length, offset_length) + 1.0);
            m_gain_length[child] =
                std::max(m_gain_length[child], scaled_bound(parent_gain_length, gain_length));
            m_entry_bound[child] = std::max(m_entry_bound[child], offset);
        }
    }
}

// A cell carries a layer when it owns content of it or places a cell that
// carries it: one pass over the live edges, deepest children first, replaces
// release 1.2.0's 300-round fixpoint with the same answer.
std::vector<uint8_t> PlacementTree::carries(const uint8_t* content) const {
    std::vector<uint8_t> carry(content, content + m_cell_count);
    // Deepest children first: a child's flag is final before it is read.
    std::vector<std::size_t> order(m_live_edge_child.size());
    for (std::size_t e = 0; e < order.size(); ++e) order[e] = e;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return m_level[m_live_edge_child[a]] > m_level[m_live_edge_child[b]];
    });
    for (std::size_t e : order) {
        if (carry[m_live_edge_child[e]]) carry[m_live_edge_parent[e]] = 1;
    }
    return carry;
}

template <typename W>
void PlacementTree::variant_boxes(W* const box[4], uint8_t* has, const W* const matrix[4],
                                  const int64_t* identity_of_cell, const int64_t* cell_of,
                                  std::size_t variant_count) const {
    const DesignRegistry& design = m_db->geometry().design;
    // EVERY INDEX THE SWEEP DEREFERENCES, checked first: a cell per variant
    // inside the tree's cells, an identity variant per cell inside the
    // columns (or -1), and both ends of a placement row inside the columns
    // -- a row whose child or parent variant is past them is left out,
    // since the columns say nothing about it.
    for (std::size_t v = 0; v < variant_count; ++v) {
        if (cell_of[v] < 0 || cell_of[v] >= static_cast<int64_t>(m_cell_count)) {
            throw std::invalid_argument("variant_boxes: variant " + std::to_string(v) +
                                        " names cell " + std::to_string(cell_of[v]) +
                                        ", outside the layout's " + std::to_string(m_cell_count));
        }
    }
    for (uint32_t c = 0; c < m_cell_count; ++c) {
        if (identity_of_cell[c] < -1 || identity_of_cell[c] >= static_cast<int64_t>(variant_count)) {
            throw std::invalid_argument("variant_boxes: cell " + std::to_string(c) +
                                        " names identity variant " +
                                        std::to_string(identity_of_cell[c]) + ", outside the " +
                                        std::to_string(variant_count) + " columns");
        }
    }
    // Variants, and live placements by their child variant's level.
    std::vector<uint16_t> variant_level(variant_count);
    for (std::size_t v = 0; v < variant_count; ++v) {
        variant_level[v] = m_level[static_cast<std::size_t>(cell_of[v])];
    }
    const std::size_t levels = static_cast<std::size_t>(m_max_level) + 1u;
    std::vector<std::vector<uint32_t>> variants_at(levels), refs_at(levels);
    for (std::size_t v = 0; v < variant_count; ++v) {
        variants_at[variant_level[v]].push_back(static_cast<uint32_t>(v));
    }
    auto ref_variant = [&](uint32_t ref) {
        return is_lattice(ref) ? design.arrays.ref_cell_trans_id[ref - m_single_count]
                               : design.instances.ref_cell_trans_id[ref];
    };
    auto parent_variant = [&](uint32_t ref) {
        return is_lattice(ref) ? design.arrays.parent_cell_trans_id[ref - m_single_count]
                               : design.instances.parent_cell_trans_id[ref];
    };
    for (uint32_t cell = 0; cell < m_cell_count; ++cell) {
        for (const uint32_t* r = outgoing_begin(cell); r != outgoing_end(cell); ++r) {
            const uint32_t child_variant = ref_variant(*r);
            if (child_variant < variant_count && parent_variant(*r) < variant_count) {
                refs_at[variant_level[child_variant]].push_back(*r);
            }
        }
    }
    // Public in-place boxes can be byte-offset NumPy buffers. These fixed-size
    // loads and stores also preserve overlapping columns in their original order.
    auto load = [](const W* col, size_t row) {
        W value;
        std::memcpy(&value, reinterpret_cast<const std::byte*>(col) + row * sizeof(W), sizeof(W));
        return value;
    };
    auto store = [](W* col, size_t row, W value) {
        std::memcpy(reinterpret_cast<std::byte*>(col) + row * sizeof(W), &value, sizeof(W));
    };
    struct Mapped {
        uint32_t variant;
        W box[4];
        uint8_t has;
    };
    std::vector<Mapped> mapped;
    for (std::size_t lv = levels; lv-- > 0;) {
        // PROJECT: every variant of a finished cell gets its own map of the
        // cell's identity variant. All of a level is read before any of it is
        // written -- the identity variant is itself one of the variants mapped.
        mapped.clear();
        for (uint32_t v : variants_at[lv]) {
            const int64_t src = identity_of_cell[cell_of[v]];
            if (src < 0) continue;
            const W a = load(matrix[0], v), b = load(matrix[1], v), c = load(matrix[2], v), d = load(matrix[3], v);
            const W x0 = load(box[0], src), y0 = load(box[1], src), x1 = load(box[2], src), y1 = load(box[3], src);
            const W ax0 = box_mul(a, x0), ax1 = box_mul(a, x1);
            const W by0 = box_mul(b, y0), by1 = box_mul(b, y1);
            const W cx0 = box_mul(c, x0), cx1 = box_mul(c, x1);
            const W dy0 = box_mul(d, y0), dy1 = box_mul(d, y1);
            mapped.push_back(Mapped {v,
                                     {box_add(std::min(ax0, ax1), std::min(by0, by1)),
                                      box_add(std::min(cx0, cx1), std::min(dy0, dy1)),
                                      box_add(std::max(ax0, ax1), std::max(by0, by1)),
                                      box_add(std::max(cx0, cx1), std::max(dy0, dy1))},
                                     has[src]});
        }
        for (const Mapped& m : mapped) {
            for (int k = 0; k < 4; ++k) store(box[k], m.variant, m.box[k]);
            has[m.variant] = m.has;
        }
        // PUSH: each live placement of a variant at this level grows its
        // parent variant's box by the child's, translated -- the projection
        // already applied the child's linear part -- and by a lattice's span.
        for (uint32_t ref : refs_at[lv]) {
            const uint32_t child = ref_variant(ref);
            if (!has[child]) continue;
            const uint32_t parent = parent_variant(ref);
            int64_t lo_x = 0, lo_y = 0, hi_x = 0, hi_y = 0, ox = 0, oy = 0;
            if (!is_lattice(ref)) {
                ox = coordinate_at(design.instances.x, ref);
                oy = coordinate_at(design.instances.y, ref);
            } else {
                const ArrayInstanceArray& arrays = design.arrays;
                const uint32_t row = ref - m_single_count;
                ox = coordinate_at(arrays.x, row);
                oy = coordinate_at(arrays.y, row);
                // In the wrapping int64 arithmetic of box_mul / box_add
                // (two's complement): a crafted pitch near 2^63 wraps, never
                // reaches signed-overflow undefined behaviour.
                const int64_t cols = static_cast<int64_t>(arrays.columns[row]) - 1;
                const int64_t rows = static_cast<int64_t>(arrays.rows[row]) - 1;
                const int64_t cx = box_mul(cols, coordinate_at(arrays.col_step_x, row));
                const int64_t cy = box_mul(cols, coordinate_at(arrays.col_step_y, row));
                const int64_t rx = box_mul(rows, coordinate_at(arrays.row_step_x, row));
                const int64_t ry = box_mul(rows, coordinate_at(arrays.row_step_y, row));
                lo_x = box_add(std::min<int64_t>(0, cx), std::min<int64_t>(0, rx));
                lo_y = box_add(std::min<int64_t>(0, cy), std::min<int64_t>(0, ry));
                hi_x = box_add(std::max<int64_t>(0, cx), std::max<int64_t>(0, rx));
                hi_y = box_add(std::max<int64_t>(0, cy), std::max<int64_t>(0, ry));
            }
            const W grown[4] = {box_add(load(box[0], child), static_cast<W>(box_add(ox, lo_x))),
                                box_add(load(box[1], child), static_cast<W>(box_add(oy, lo_y))),
                                box_add(load(box[2], child), static_cast<W>(box_add(ox, hi_x))),
                                box_add(load(box[3], child), static_cast<W>(box_add(oy, hi_y)))};
            store(box[0], parent, std::min(load(box[0], parent), grown[0]));
            store(box[1], parent, std::min(load(box[1], parent), grown[1]));
            store(box[2], parent, std::max(load(box[2], parent), grown[2]));
            store(box[3], parent, std::max(load(box[3], parent), grown[3]));
            has[parent] = 1;
        }
    }
}

template void PlacementTree::variant_boxes<int64_t>(int64_t* const[4], uint8_t*,
                                                    const int64_t* const[4], const int64_t*,
                                                    const int64_t*, std::size_t) const;
template void PlacementTree::variant_boxes<double>(double* const[4], uint8_t*,
                                                   const double* const[4], const int64_t*,
                                                   const int64_t*, std::size_t) const;

// A variant's linear part, straight from the registry's float64 columns.
LinearPart PlacementTree::variant_linear(uint32_t variant) const {
    const CellTransRegistry& variants = m_db->geometry().design.variants;
    LinearPart part;
    part.angle_degrees = variants.angle_column()[variant];
    part.magnification = variants.mag_column()[variant];
    part.mirror = variants.mirror_column()[variant] != 0;
    return part;
}

// Every linear part an occurrence can carry, collected top-down over the
// dedup edges (a placement's linear part is its variant's, so the edge list
// says everything the rows would). Only the non-orthogonal ones are kept:
// they are the ones whose matrix must come from somewhere.
void PlacementTree::close_linear_parts(const DesignRegistry& design) {
    std::vector<LinearPart> parts;  // every distinct part, orthogonal included
    std::unordered_map<LinearKey, uint32_t, LinearKeyHash> part_index;
    auto intern = [&](const LinearPart& part) {
        const auto [it, fresh] = part_index.emplace(key_of(part), static_cast<uint32_t>(parts.size()));
        if (fresh) parts.push_back(part);
        return it->second;
    };
    std::vector<std::vector<uint32_t>> cell_parts(m_cell_count);
    cell_parts[m_top].push_back(intern(LinearPart {}));
    std::vector<std::size_t> order;
    for (std::size_t e = 0; e < m_edge_parent.size(); ++e) {
        if (m_reached[m_edge_parent[e]]) order.push_back(e);
    }
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return m_level[m_edge_parent[a]] < m_level[m_edge_parent[b]];
    });
    for (std::size_t e : order) {
        const LinearPart placed = variant_linear(design.edge_ref_ct[e]);
        const std::vector<uint32_t>& above = cell_parts[m_edge_parent[e]];
        std::vector<uint32_t>& below = cell_parts[m_edge_child[e]];
        for (std::size_t k = 0; k < above.size(); ++k) {
            const uint32_t id = intern(compose_linear(placed, parts[above[k]]));
            if (std::find(below.begin(), below.end(), id) == below.end()) below.push_back(id);
        }
    }
    // Which kinds of frame each cell occurs in, kept (1 B per cell) before
    // the per-cell lists are dropped.
    m_cell_frames.assign(m_cell_count, 0);
    for (uint32_t c = 0; c < m_cell_count; ++c) {
        for (const uint32_t id : cell_parts[c]) m_cell_frames[c] |= frame_bit_of(parts[id]);
    }
    m_frame_ptr.push_back(0);
    for (const auto& ids : cell_parts) {
        m_frame_ids.insert(m_frame_ids.end(), ids.begin(), ids.end());
        m_frame_ptr.push_back(m_frame_ids.size());
    }
    m_frame_parts = parts;
    for (const LinearPart& part : parts) {
        if (is_orthogonal(part)) continue;
        m_nonortho_index.emplace(key_of(part), static_cast<uint32_t>(m_nonortho_parts.size()));
        m_nonortho_parts.push_back(part);
        m_nonortho_entries.push_back(linear_entries(part));
    }
}

// The closure's non-orthogonal parts, in the order their entries are kept.
std::vector<LinearPart> PlacementTree::nonorthogonal_parts() const {
    return m_nonortho_parts;
}

// OR of the frames the variants' rows occur in (see the header). The
// registry is read live: it grows as layers are read, and a variant added
// after the tree was built still names a cell the tree knows.
uint8_t PlacementTree::frames_of_variants(const uint32_t* variants, std::size_t count) const {
    const CellTransRegistry& registry = m_db->geometry().design.variants;
    uint8_t frames = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const uint32_t variant = variants[i];
        if (variant >= registry.size()) {
            throw std::out_of_range("placement tree: variant " + std::to_string(variant) +
                                    " is not in the registry");
        }
        const CellId cell = registry.get(variant).cell;
        const uint8_t occurs = cell < m_cell_frames.size() ? m_cell_frames[cell] : uint8_t {0};
        if (occurs == 0) continue;  // a cell the top does not reach places no image
        frames |= static_cast<uint8_t>(occurs | frame_bit_of(variant_linear(variant)));
    }
    return frames;
}

// Check the row-coordinate precondition of the class kernels, against the
// live registry. O(count), no allocation; invalid ids throw before any read.
bool PlacementTree::row_variants_are_identity(const uint32_t* variants, std::size_t count) const {
    bool identity = true;
    for (std::size_t r = 0; r < count; ++r) {
        if (variants[r] >= variant_count()) throw std::out_of_range("placement tree: invalid row variant");
        const auto part = variant_linear(variants[r]);
        identity = identity && std::fmod(part.angle_degrees, 360.0) == 0.0 &&
                   part.magnification == 1.0 && !part.mirror;
    }
    return identity;
}

// The matrix of a composed non-orthogonal part, from the closure.
LinearEntries PlacementTree::entries_of(const LinearPart& part) const {
    const auto found = m_nonortho_index.find(key_of(part));
    if (found != m_nonortho_index.end()) return m_nonortho_entries[found->second];
    // Outside the closure: still answer, from the C library, and count it.
    m_closure_misses.fetch_add(1, std::memory_order_relaxed);
    return linear_entries(part);
}

// Fill in how a transform with this linear part is applied: the integer
// matrix of a quarter turn after an optional mirror, or the float entries.
template <typename T>
void PlacementTree::settle_linear(PlacedTransform<T>& t) const {
    t.orthogonal = is_orthogonal(t.linear);
    if (!t.orthogonal) {
        t.entries = entries_of(t.linear);
        return;
    }
    port::p5::transform::settle_orthogonal(t);
}

// The top's transform: angle 0, magnification 1, no mirror, no offset --
// exactly the identity row the composition starts from.
template <typename T>
PlacedTransform<T> PlacementTree::identity() const {
    PlacedTransform<T> t;
    settle_linear(t);
    return t;
}

// Apply an occurrence class exactly as the walk does, without translation.
// Preconditions and cost are those of frame_point in the public header.
template <typename T>
void PlacementTree::frame_point(const LinearPart& part, T x, T y, T& ox, T& oy) const {
    PlacedTransform<T> transform;
    transform.linear = part;
    settle_linear(transform);
    apply_transform(transform, x, y, ox, oy);
}

template void PlacementTree::frame_point<int32_t>(const LinearPart&, int32_t, int32_t,
                                                  int32_t&, int32_t&) const;
template void PlacementTree::frame_point<int64_t>(const LinearPart&, int64_t, int64_t,
                                                  int64_t&, int64_t&) const;

// One placement (at one lattice site) composed under an occurrence of its
// parent: release 1.2.0's compose_transform(base=placement, then=parent),
// operation for operation, so the occurrence's transform is bit-identical
// to that release's.
template <typename T>
PlacedTransform<T> PlacementTree::compose(uint32_t ref, uint64_t site,
                                          const PlacedTransform<T>& parent) const {
    const DesignRegistry& design = m_db->geometry().design;
    uint32_t variant = 0;
    int64_t ox = 0, oy = 0;
    if (!is_lattice(ref)) {
        variant = design.instances.ref_cell_trans_id[ref];
        ox = coordinate_at(design.instances.x, ref);
        oy = coordinate_at(design.instances.y, ref);
    } else {
        // A lattice site's offset is formed at 64 bits -- a step times a
        // count is a product of two coordinates -- and narrowed once.
        const ArrayInstanceArray& arrays = design.arrays;
        const uint32_t row = ref - m_single_count;
        variant = arrays.ref_cell_trans_id[row];
        const uint64_t column = site % arrays.columns[row];
        const uint64_t line = site / arrays.columns[row];
        ox = static_cast<int64_t>(
            static_cast<uint64_t>(coordinate_at(arrays.x, row)) +
            column * static_cast<uint64_t>(coordinate_at(arrays.col_step_x, row)) +
            line * static_cast<uint64_t>(coordinate_at(arrays.row_step_x, row)));
        oy = static_cast<int64_t>(
            static_cast<uint64_t>(coordinate_at(arrays.y, row)) +
            column * static_cast<uint64_t>(coordinate_at(arrays.col_step_y, row)) +
            line * static_cast<uint64_t>(coordinate_at(arrays.row_step_y, row)));
    }
    PlacedTransform<T> out;
    out.linear = compose_linear(variant_linear(variant), parent.linear);
    settle_linear(out);
    // The child's offset goes through the PARENT's linear part, then gets the
    // parent's offset added: the composed transform applies the child's first.
    // Under an orthogonal parent this is exact in integers. Under any other the
    // displacement is kept exact (fx, fy: no rounding of the offset at this
    // level) and dx, dy hold it rounded once.
    const double offset_x = static_cast<double>(ox), offset_y = static_cast<double>(oy);
    if (parent.orthogonal) {
        port::p5::transform::apply(parent, wrap<T>(static_cast<uint64_t>(ox)),
                                   wrap<T>(static_cast<uint64_t>(oy)), out.dx, out.dy);
        out.fx = (parent.m00 * offset_x + parent.m01 * offset_y) + parent.fx;
        out.fy = (parent.m10 * offset_x + parent.m11 * offset_y) + parent.fy;
    } else {
        const double ax = parent.entries.a * offset_x, by = parent.entries.b * offset_y;
        const double cx = parent.entries.c * offset_x, dy = parent.entries.d * offset_y;
        out.fx = (ax + by) + parent.fx;
        out.fy = (cx + dy) + parent.fy;
        out.dx = static_cast<T>(round_half_away(out.fx));
        out.dy = static_cast<T>(round_half_away(out.fy));
    }
    return out;
}

// ================================================================== boxes

namespace {

// THE WINDOWED WALK'S BOXES ARE PRUNING BOXES, so they may only grow. A box
// side at or past +-2^62 means "unbounded": a box carried UP the tree passes
// through partial transforms the extent bound (top-down, whole chains) never
// sees -- a magnification of 1e11 low in the tree undone by 1e-11 above it
// carries a 1e8 box to 1e19 in between -- and such a box must not be cast to
// int64 or wrap; it becomes the whole plane, which prunes nothing there. The
// answer is unchanged: every kept occurrence's rings are still tested
// exactly (ring_in_window). Stored coordinates and the window stay below
// 2^62 by the extent bound, so a real box never reaches the limit.
constexpr int64_t kBoxLimit = int64_t{1} << 62;

// The box that prunes nothing.
CoordBox whole_plane() noexcept { return CoordBox {-kBoxLimit, -kBoxLimit, kBoxLimit, kBoxLimit}; }

// Whether a box has a side at the limit, i.e. stands for an unbounded one.
bool is_unbounded(const CoordBox& box) noexcept {
    return box.x0 <= -kBoxLimit || box.y0 <= -kBoxLimit || box.x1 >= kBoxLimit || box.y1 >= kBoxLimit;
}

// `a + b` into `out`; false when the exact sum leaves (-2^62, 2^62).
bool sum_within_limit(int64_t a, int64_t b, int64_t& out) noexcept {
    return !__builtin_add_overflow(a, b, &out) && out > -kBoxLimit && out < kBoxLimit;
}

// A float box side, rounded OUTWARD to an integer and checked: `lower` picks
// floor and a step down, else ceil and a step up, by `step` (placed_box sizes
// it). False for a value past the limit, or when the side or the step is not
// a number.
bool outward_side(double value, double step, bool lower, int64_t& out) noexcept {
    const double side = lower ? std::floor(value - step) : std::ceil(value + step);
    if (!(side > -static_cast<double>(kBoxLimit) && side < static_cast<double>(kBoxLimit))) return false;
    out = static_cast<int64_t>(side);
    return true;
}

// The outward step of a non-orthogonal box side: one dbu (the vertex's own
// rounding to the grid) plus 2^-40 of `reach`, the largest term magnitude any
// point of the box can produce. Callers pass
//     reach = (|a| + |b| + |c| + |d|) * (max |x| + max |y|),
// which is at least 2 |mag| (|x| + |y|) for every point (x, y) of the box,
// because |a| + |c| and |b| + |d| are each |mag| (|cos| + |sin|) >= |mag|.
//
// WHY THE TERMS AND NOT THE RESULT. A vertex is placed with the closure's
// matrix of the WHOLE chain's composed angle, while the pruning box is carried
// up one level at a time with the matrix of each level. The product of the
// level matrices differs from the composed one in the last bits -- and an
// entry's error is absolute, about ulp(|mag|), whatever the entry's own size
// (cos 89.9 degrees is tiny, its error is not). So the images differ by a few
// ulps times |mag| (|x| + |y|): the size of the TERMS a*x and b*y. The sum
// can cancel (a*x + b*y near 0 with each term near 1e17 in an int64 run) and
// leave a result whose own ulp is no measure of that difference.
//
// WHY 2^-40. Per level the composed angle is rounded twice in [0, 360)
// degrees (the sum and the wrap; <= 2^-44 degrees, about 4.5 ulps of a
// radian) and the composed magnification once (half an ulp, relative). Once
// per chain the angle becomes radians, a sine and a cosine (a few ulps), and
// each level's C library matrix has its own few (covered by that level's own
// step, sized on that level's box). Over the 300 levels the tree allows that
// is under about 2,200 ulps of |mag| (|x| + |y|), sqrt(2) for the vector
// included; the step gives at least 2^-40 * 2 = 2^13 ulps of it. A level's
// margin is carried up by every level above it scaled by that level's |mag|,
// exactly as the vertex's own difference scales.
//
// THE COST: a box only ever grows, and every kept ring is still tested
// exactly (ring_in_window); the step is about 0.02 dbu at int32 coordinates
// and about 1e5 dbu at 1e17, so pruning is unchanged in practice.
double outward_step(double reach) noexcept { return 1.0 + reach * 0x1p-40; }

// A box under a placed transform, as a box that covers every point the
// transform can place from inside it: exact for an orthogonal transform (it
// maps the box's corners onto the image's corners); for any other, the float
// image of the corners rounded outward by outward_step. Every sum is checked:
// a side that would pass +-2^62 makes the answer the whole plane, as does an
// unbounded input. O(1).
template <typename T>
CoordBox placed_box(const PlacedTransform<T>& t, const CoordBox& box) {
    if (box.empty()) return box;
    if (is_unbounded(box)) return whole_plane();
    const int64_t shift_x = static_cast<int64_t>(t.dx);
    const int64_t shift_y = static_cast<int64_t>(t.dy);
    int64_t lo_x = 0, hi_x = 0, lo_y = 0, hi_y = 0;
    if (t.orthogonal) {
        // The entries are -1, 0 or 1 and each row has one non-zero, so every
        // product is exact and one of each pair below is zero.
        const int64_t ax = t.m00 * box.x0, bx = t.m00 * box.x1;
        const int64_t ay = t.m01 * box.y0, by = t.m01 * box.y1;
        const int64_t cx = t.m10 * box.x0, dx = t.m10 * box.x1;
        const int64_t cy = t.m11 * box.y0, dy = t.m11 * box.y1;
        lo_x = std::min(ax, bx) + std::min(ay, by);
        hi_x = std::max(ax, bx) + std::max(ay, by);
        lo_y = std::min(cx, dx) + std::min(cy, dy);
        hi_y = std::max(cx, dx) + std::max(cy, dy);
    } else {
        const double xs[2] = {static_cast<double>(box.x0), static_cast<double>(box.x1)};
        const double ys[2] = {static_cast<double>(box.y0), static_cast<double>(box.y1)};
        double low_x = std::numeric_limits<double>::infinity(), high_x = -low_x;
        double low_y = low_x, high_y = -low_x;
        for (double x : xs) {
            for (double y : ys) {
                const double px = t.entries.a * x + t.entries.b * y;
                const double py = t.entries.c * x + t.entries.d * y;
                // std::min / max would drop a NaN; outward_side refuses it.
                low_x = px < low_x || px != px ? px : low_x;
                high_x = px > high_x || px != px ? px : high_x;
                low_y = py < low_y || py != py ? py : low_y;
                high_y = py > high_y || py != py ? py : high_y;
            }
        }
        const double entry_sum = std::fabs(t.entries.a) + std::fabs(t.entries.b) +
                                 std::fabs(t.entries.c) + std::fabs(t.entries.d);
        const double coordinate_reach = std::max(std::fabs(xs[0]), std::fabs(xs[1])) +
                                        std::max(std::fabs(ys[0]), std::fabs(ys[1]));
        // A NaN entry makes the step NaN, and outward_side refuses it.
        const double step = outward_step(entry_sum * coordinate_reach);
        if (!outward_side(low_x, step, true, lo_x) || !outward_side(high_x, step, false, hi_x) ||
            !outward_side(low_y, step, true, lo_y) || !outward_side(high_y, step, false, hi_y)) {
            return whole_plane();
        }
    }
    CoordBox out;
    if (!sum_within_limit(lo_x, shift_x, out.x0) || !sum_within_limit(hi_x, shift_x, out.x1) ||
        !sum_within_limit(lo_y, shift_y, out.y0) || !sum_within_limit(hi_y, shift_y, out.y1)) {
        return whole_plane();
    }
    return out;
}

// `count` steps of `step`, the low and high end of the shift they make
// (0 and count*step, ordered); false on overflow or past the limit.
bool lattice_shift(int64_t count, int64_t step, int64_t& low, int64_t& high) noexcept {
    int64_t reach = 0;
    if (__builtin_mul_overflow(count, step, &reach) || reach <= -kBoxLimit || reach >= kBoxLimit) {
        return false;
    }
    low = std::min<int64_t>(0, reach);
    high = std::max<int64_t>(0, reach);
    return true;
}

}  // namespace

// The placement's own transform at its first site, applied to the box with
// placed_box, then grown by the lattice's extreme site shifts. Every product
// and sum is checked against +-2^62 (see kBoxLimit): past it the answer is
// the whole plane, never a wrapped or out-of-range cast. O(1).
CoordBox PlacementTree::box_through_placement(uint32_t ref, const CoordBox& box) const {
    if (box.empty()) return box;
    // Only the transform's box matters here, so the C library's matrix for a
    // non-orthogonal part is good enough (placed_box grows each side past the
    // last-bit difference against the closure's, sized by the terms: see
    // outward_step) and the closure is not consulted.
    PlacedTransform<int64_t> own;
    const DesignRegistry& design = m_db->geometry().design;
    uint32_t variant = 0;
    int64_t span_x0 = 0, span_y0 = 0, span_x1 = 0, span_y1 = 0;
    if (!is_lattice(ref)) {
        variant = design.instances.ref_cell_trans_id[ref];
        own.dx = coordinate_at(design.instances.x, ref);
        own.dy = coordinate_at(design.instances.y, ref);
    } else {
        const ArrayInstanceArray& arrays = design.arrays;
        const uint32_t row = ref - m_single_count;
        variant = arrays.ref_cell_trans_id[row];
        own.dx = coordinate_at(arrays.x, row);
        own.dy = coordinate_at(arrays.y, row);
        // Every site is the first one shifted by i*column + j*row step, so the
        // union over sites is the first site's box grown by the extreme shifts.
        const int64_t cols = static_cast<int64_t>(arrays.columns[row]) - 1;
        const int64_t rows = static_cast<int64_t>(arrays.rows[row]) - 1;
        int64_t col_lo_x = 0, col_hi_x = 0, col_lo_y = 0, col_hi_y = 0;
        int64_t row_lo_x = 0, row_hi_x = 0, row_lo_y = 0, row_hi_y = 0;
        if (!lattice_shift(cols, coordinate_at(arrays.col_step_x, row), col_lo_x, col_hi_x) ||
            !lattice_shift(cols, coordinate_at(arrays.col_step_y, row), col_lo_y, col_hi_y) ||
            !lattice_shift(rows, coordinate_at(arrays.row_step_x, row), row_lo_x, row_hi_x) ||
            !lattice_shift(rows, coordinate_at(arrays.row_step_y, row), row_lo_y, row_hi_y) ||
            !sum_within_limit(col_lo_x, row_lo_x, span_x0) ||
            !sum_within_limit(col_lo_y, row_lo_y, span_y0) ||
            !sum_within_limit(col_hi_x, row_hi_x, span_x1) ||
            !sum_within_limit(col_hi_y, row_hi_y, span_y1)) {
            return whole_plane();
        }
    }
    own.linear = variant_linear(variant);
    own.orthogonal = is_orthogonal(own.linear);
    if (own.orthogonal) {
        settle_linear(own);
    } else {
        own.entries = linear_entries(own.linear);
    }
    const CoordBox placed = placed_box(own, box);
    if (is_unbounded(placed)) return placed;
    CoordBox out;
    if (!sum_within_limit(placed.x0, span_x0, out.x0) || !sum_within_limit(placed.y0, span_y0, out.y0) ||
        !sum_within_limit(placed.x1, span_x1, out.x1) || !sum_within_limit(placed.y1, span_y1, out.y1)) {
        return whole_plane();
    }
    return out;
}

// ========================================================== OccurrenceWalk

// THE LAZY OCCURRENCE ITERATOR: every occurrence of one cell, with its
// absolute transform, one at a time, in the flatten's order. It walks
// UP the tree: an occurrence of a cell is an incoming placement composed
// with an occurrence of that placement's parent, so the frame for a cell asks
// the frame above it (the parent's) for that parent's occurrences, in turn.
// The frames are the explicit stack -- one per level, so memory is O(depth)
// whatever the multiplicity -- and advance() recurses over them by index;
// the depth is bounded by the 300-level limit the tree enforces.
//
// WITH A WINDOW, each frame also carries a TARGET: the box, in its cell's
// frame, that an occurrence must place inside the window for anything below
// to matter (the content cell's own box, carried up placement by placement).
// An occurrence whose target misses the window is dropped as it is formed,
// so nothing is ever composed from it.
template <typename T>
class OccurrenceWalk {
public:
    // The frames are allocated once, for the deepest possible chain; start()
    // then aims the walk at any cell without allocating again, so one walk
    // per thread serves every unit of work that thread runs.
    explicit OccurrenceWalk(const PlacementTree& tree)
        : m_tree(tree), m_frames(static_cast<std::size_t>(tree.max_level()) + 2u) {}

    // Aim the walk at the occurrences of `cell`, from the first; with
    // windows, only those placing `target` (in the cell's frame) on one.
    void start(uint32_t cell, const WindowSet* windows = nullptr, const CoordBox& target = {}) {
        m_windows = windows;
        reset_frame(0, cell, target);
    }

    // Start over from the first occurrence (a lattice row walks its parent's
    // occurrences once per site).
    void restart() { reset_frame(0, m_frames[0].cell, m_frames[0].target); }

    // The next occurrence's transform; false once there are no more.
    bool next(PlacedTransform<T>& out) {
        if (!advance(0)) return false;
        out = m_frames[0].current;
        return true;
    }

private:
    struct Frame {
        uint32_t cell = 0;
        const uint32_t* row = nullptr;      // the incoming placement being walked
        const uint32_t* row_end = nullptr;
        uint64_t site = 0;                  // the lattice site of that placement
        uint64_t site_count = 0;
        bool parent_ready = false;          // the frame above walks row's parent
        bool top_done = false;
        CoordBox target;                    // windowed walks only
        PlacedTransform<T> current;
    };

    // Aim frame `depth` at the first occurrence of `cell`: its first incoming
    // placement, site 0, the frame above not yet started; with a window,
    // `target` is the box an occurrence must place inside it.
    void reset_frame(std::size_t depth, uint32_t cell, const CoordBox& target) {
        Frame& f = m_frames[depth];
        f.cell = cell;
        f.row = m_tree.incoming_begin(cell);
        f.row_end = m_tree.incoming_end(cell);
        f.site = 0;
        f.site_count = 0;
        f.parent_ready = false;
        f.top_done = false;
        f.target = target;
    }

    // Whether an occurrence of frame `f`'s cell can still matter.
    bool wanted(const Frame& f) const {
        return m_windows == nullptr || m_windows->touches(placed_box(f.current, f.target));
    }

    // Move frame `depth` to its cell's next occurrence. The top has exactly
    // one, the identity; any other cell's come from its incoming placements in
    // the tree's by-child order, each placement contributing, site by site,
    // one occurrence per occurrence of its parent.
    bool advance(std::size_t depth) {
        Frame& f = m_frames[depth];
        if (f.cell == m_tree.top_cell()) {
            if (f.top_done) return false;
            f.top_done = true;
            f.current = m_tree.identity<T>();
            return wanted(f);
        }
        while (f.row != f.row_end) {
            if (!f.parent_ready) {
                f.site = 0;
                f.site_count = m_tree.site_count(*f.row);
                if (f.site_count == 0) {
                    ++f.row;
                    continue;
                }
                reset_frame(depth + 1, m_tree.parent_cell(*f.row),
                            m_windows ? m_tree.box_through_placement(*f.row, f.target)
                                     : CoordBox {});
                f.parent_ready = true;
            }
            if (advance(depth + 1)) {
                f.current = m_tree.compose(*f.row, f.site, m_frames[depth + 1].current);
                if (wanted(f)) return true;
                continue;
            }
            // The parent's occurrences are exhausted for this site.
            if (++f.site < f.site_count) {
                reset_frame(depth + 1, m_frames[depth + 1].cell, m_frames[depth + 1].target);
                continue;
            }
            f.parent_ready = false;
            ++f.row;
        }
        return false;
    }

    const PlacementTree& m_tree;
    std::vector<Frame> m_frames;
    const WindowSet* m_windows = nullptr;
};

// =============================================================== WindowSet

WindowSet::WindowSet(const CoordBox* boxes, std::size_t count) {
    m_boxes.reserve(count);
    for (std::size_t k = 0; k < count; ++k) {
        const CoordBox& b = boxes[k];
        if (b.empty()) continue;
        if (m_boxes.empty()) {
            m_extent = b;
        } else {
            m_extent.x0 = std::min(m_extent.x0, b.x0); m_extent.x1 = std::max(m_extent.x1, b.x1);
            m_extent.y0 = std::min(m_extent.y0, b.y0); m_extent.y1 = std::max(m_extent.y1, b.y1);
        }
        m_boxes.push_back(b);
    }
    if (m_boxes.size() <= kScannedWindows) return;
    if (m_boxes.size() >= static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::overflow_error("windows: more than 2^32 query boxes");
    }
    // About one bin per window, square: a window then shares its bins with
    // a few others, and a box of a window's size reads a few bins.
    const auto side = static_cast<uint64_t>(std::ceil(std::sqrt(static_cast<double>(m_boxes.size()))));
    m_columns = m_rows = std::min<uint64_t>(std::max<uint64_t>(side, 1), kMostBinsPerSide);
    // the spans as unsigned differences: no int64 overflow for any extent,
    // and (span / bins + 1) * bins > span, so every coordinate has a bin
    const uint64_t span_x = static_cast<uint64_t>(m_extent.x1) - static_cast<uint64_t>(m_extent.x0);
    const uint64_t span_y = static_cast<uint64_t>(m_extent.y1) - static_cast<uint64_t>(m_extent.y0);
    m_bin_width = span_x / m_columns + 1;
    m_bin_height = span_y / m_rows + 1;
    const uint64_t bins = m_columns * m_rows;
    m_bin_start.assign(bins + 1, 0);
    // two passes over the windows: count each bin's entries, then place them
    auto each_bin = [&](const CoordBox& b, auto&& visit) {
        const uint64_t c0 = column_of(b.x0), c1 = column_of(b.x1);
        const uint64_t r0 = row_of(b.y0), r1 = row_of(b.y1);
        for (uint64_t r = r0; r <= r1; ++r) {
            for (uint64_t c = c0; c <= c1; ++c) visit(r * m_columns + c);
        }
    };
    auto wide = [&](const CoordBox& b) {
        return (column_of(b.x1) - column_of(b.x0) + 1) * (row_of(b.y1) - row_of(b.y0) + 1) > kMostBinsPerWindow;
    };
    for (const CoordBox& b : m_boxes) {
        if (!wide(b)) each_bin(b, [&](uint64_t bin) { ++m_bin_start[bin + 1]; });
    }
    for (uint64_t k = 0; k < bins; ++k) m_bin_start[k + 1] += m_bin_start[k];
    m_bin_items.resize(m_bin_start[bins]);
    std::vector<uint64_t> cursor(m_bin_start.begin(), m_bin_start.end() - 1);
    for (std::size_t w = 0; w < m_boxes.size(); ++w) {
        if (wide(m_boxes[w])) {
            m_wide.push_back(static_cast<uint32_t>(w));
            continue;
        }
        each_bin(m_boxes[w], [&](uint64_t bin) { m_bin_items[cursor[bin]++] = static_cast<uint32_t>(w); });
    }
}

uint64_t WindowSet::column_of(int64_t x) const noexcept {
    const int64_t at = std::min(std::max(x, m_extent.x0), m_extent.x1);
    return (static_cast<uint64_t>(at) - static_cast<uint64_t>(m_extent.x0)) / m_bin_width;
}

uint64_t WindowSet::row_of(int64_t y) const noexcept {
    const int64_t at = std::min(std::max(y, m_extent.y0), m_extent.y1);
    return (static_cast<uint64_t>(at) - static_cast<uint64_t>(m_extent.y0)) / m_bin_height;
}

bool WindowSet::any_touches(const CoordBox& box) const noexcept {
    for (const CoordBox& w : m_boxes) {
        if (w.touches(box)) return true;
    }
    return false;
}

bool WindowSet::touches(const CoordBox& box) const noexcept {
    if (!box.touches(m_extent)) return false;  // empty either way, or apart from every window
    if (m_columns == 0) return any_touches(box);
    const uint64_t c0 = column_of(box.x0), c1 = column_of(box.x1);
    const uint64_t r0 = row_of(box.y0), r1 = row_of(box.y1);
    // a box over more bins than there are windows: every window, in turn
    if ((c1 - c0 + 1) * (r1 - r0 + 1) > m_boxes.size()) return any_touches(box);
    for (uint32_t w : m_wide) {
        if (m_boxes[w].touches(box)) return true;
    }
    for (uint64_t r = r0; r <= r1; ++r) {
        for (uint64_t c = c0; c <= c1; ++c) {
            const uint64_t bin = r * m_columns + c;
            for (uint64_t k = m_bin_start[bin]; k < m_bin_start[bin + 1]; ++k) {
                if (m_boxes[m_bin_items[k]].touches(box)) return true;
            }
        }
    }
    return false;
}

// ========================================================== LayerExpansion

template <typename T>
LayerExpansion<T>::LayerExpansion(const PlacementTree& tree, const LayerRings<T>& rings,
                                  const WindowSet* windows, int threads, bool plan_work, uint64_t index_budget)
    : m_tree(tree), m_rings(rings), m_windowed(windows != nullptr), m_windows(windows),
      m_index_budget(index_budget) {
    // The placement columns the walk reads move when the run's width is
    // promoted; a tree built before that would read freed memory.
    if (!tree.matches_store()) {
        throw std::runtime_error(
            "flatten: the run's coordinate width changed since the placement tree was built");
    }
    if (rings.ring_count >= static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("flatten: more than 2^32 rings in one layer");
    }
    index_rings();
    plan_driver();
    // Before anything is walked: a projection that could form a coordinate
    // past the run's width would wrap (and, in the box arithmetic, overflow
    // signed int64), so it is refused here, not answered.
    m_extent_bound = compute_extent_bound();
    if (!(m_extent_bound * (1.0 + std::ldexp(1.0, -40)) + 2.0 <= coordinate_limit())) {
        throw std::overflow_error(
            "flatten: the flat projection may reach |coordinate| " + std::to_string(m_extent_bound) +
            ", past the run width's " + std::to_string(coordinate_limit()));
    }
    if (plan_work || m_windowed) plan_units();
    m_unwindowed_ring_total = m_ring_total;
    if (m_windowed) count_window(threads);
}

template <typename T>
double LayerExpansion<T>::coordinate_limit() noexcept {
    return std::is_same_v<T, int32_t> ? static_cast<double>(std::numeric_limits<int32_t>::max())
                                      : std::ldexp(1.0, 61);
}

// Group the rings by owning cell (rows ascending within a cell), note each
// ring's vertex offset inside its cell's block, and the sign of its stored
// area -- under an orthogonal transform the sign of the placed ring follows
// from it and the mirror alone, so the placed ring needs no area pass.
template <typename T>
void LayerExpansion<T>::index_rings() {
    const uint32_t cells = m_tree.cell_count();
    const std::size_t n = m_rings.ring_count;
    std::vector<uint32_t> owner(n);
    m_cell_ring_offset.assign(static_cast<std::size_t>(cells) + 1u, 0);
    const std::size_t variants = m_tree.variant_count();
    // EVERY RING'S WINDOW INSIDE THE COLUMNS, tested without forming
    // start + size (which wraps for a crafted pair near 2^62): both
    // non-negative, and size <= vertex_count - start.
    const auto columns = static_cast<uint64_t>(m_rings.vertex_count);
    for (std::size_t r = 0; r < n; ++r) {
        const int64_t start = m_rings.start[r];
        const int64_t size = m_rings.size[r];
        if (m_rings.edge_rows && size != 2)
            throw std::invalid_argument("edge expansion needs two endpoints per row");
        if (start < 0 || size < 0 || static_cast<uint64_t>(start) > columns ||
            static_cast<uint64_t>(size) > columns - static_cast<uint64_t>(start)) {
            throw std::invalid_argument("flatten: ring " + std::to_string(r) +
                                        "'s vertices lie outside x / y");
        }
    }
    for (std::size_t r = 0; r < n; ++r) {
        if (m_rings.owner_variant[r] >= variants) {
            throw std::runtime_error("flatten: a ring names variant " +
                                     std::to_string(m_rings.owner_variant[r]) +
                                     ", past the layout's " + std::to_string(variants));
        }
        owner[r] = m_tree.cell_of_variant(m_rings.owner_variant[r]);
        ++m_cell_ring_offset[owner[r] + 1u];
    }
    for (std::size_t c = 1; c < m_cell_ring_offset.size(); ++c) {
        m_cell_ring_offset[c] += m_cell_ring_offset[c - 1];
    }
    m_cell_rings.resize(n);
    {
        std::vector<uint64_t> cursor(m_cell_ring_offset.begin(), m_cell_ring_offset.end() - 1);
        for (std::size_t r = 0; r < n; ++r) m_cell_rings[cursor[owner[r]]++] = static_cast<uint32_t>(r);
    }
    m_ring_vertex_offset.resize(n);
    m_cell_vertex_count.assign(cells, 0);
    for (uint32_t c = 0; c < cells; ++c) {
        uint64_t running = 0;
        for (uint64_t k = m_cell_ring_offset[c]; k < m_cell_ring_offset[c + 1]; ++k) {
            m_ring_vertex_offset[k] = running;
            running += static_cast<uint64_t>(m_rings.size[m_cell_rings[k]]);
        }
        m_cell_vertex_count[c] = running;
    }
    m_ring_winding.resize(n);
    const int64_t count = static_cast<int64_t>(n);
#pragma omp parallel for schedule(static) if (count > 20000)
    for (int64_t r = 0; r < count; ++r) {
        m_ring_winding[r] = m_rings.edge_rows ? -1 :
            winding_sign(m_rings.x + m_rings.start[r], m_rings.y + m_rings.start[r],
                         m_rings.size[r]);
        // A hole is settled the other way round: its sign is stored negated,
        // so the write's rule (reverse when the placed winding would be
        // positive) leaves it counter-clockwise.
        if (m_rings.hole != nullptr && m_rings.hole[r]) m_ring_winding[r] = static_cast<int8_t>(-m_ring_winding[r]);
    }
    // The (cell, layer) boxes: each ring's own box and each cell's union of
    // them, in the cell's frame. Only a windowed expansion reads them.
    if (!m_windowed) return;
    m_ring_box.resize(n);
#pragma omp parallel for schedule(static) if (count > 20000)
    for (int64_t r = 0; r < count; ++r) {
        CoordBox box;
        const T* x = m_rings.x + m_rings.start[r];
        const T* y = m_rings.y + m_rings.start[r];
        for (int64_t k = 0; k < m_rings.size[r]; ++k) {
            if (k == 0) {
                box = CoordBox {x[0], y[0], x[0], y[0]};
                continue;
            }
            box.x0 = std::min<int64_t>(box.x0, x[k]); box.x1 = std::max<int64_t>(box.x1, x[k]);
            box.y0 = std::min<int64_t>(box.y0, y[k]); box.y1 = std::max<int64_t>(box.y1, y[k]);
        }
        m_ring_box[r] = box;
    }
    // A HOLE IS DECIDED BY ITS HULL: the holes of a merged polygon follow its
    // hull in the rings, in the same variant, and lie inside it.
    if (m_rings.hole != nullptr) {
        m_hole_hull.resize(n);
        bool have_hull = false;
        uint32_t hull = 0;
        for (std::size_t r = 0; r < n; ++r) {
            const auto ring = static_cast<uint32_t>(r);
            if (!m_rings.hole[r]) {
                hull = ring;
                have_hull = true;
            }
            const bool follows = m_rings.hole[r] && have_hull &&
                                 m_rings.owner_variant[hull] == m_rings.owner_variant[r];
            m_hole_hull[r] = follows ? hull : ring;
        }
    }
    m_cell_box.assign(cells, CoordBox {});
    for (uint32_t c = 0; c < cells; ++c) {
        CoordBox& box = m_cell_box[c];
        for (uint64_t k = m_cell_ring_offset[c]; k < m_cell_ring_offset[c + 1]; ++k) {
            const CoordBox& ring = m_ring_box[m_cell_rings[k]];
            if (ring.empty()) continue;
            if (box.empty()) {
                box = ring;
                continue;
            }
            box.x0 = std::min(box.x0, ring.x0); box.x1 = std::max(box.x1, ring.x1);
            box.y0 = std::min(box.y0, ring.y0); box.y1 = std::max(box.y1, ring.y1);
        }
    }
}

// The output, planned before any of it is written: the top's own rings
// first, then every live placement into a cell with content, ordered by
// (child level, parent level, single-before-lattice, row) -- the order in
// which release 1.2.0's level pools collected them -- each with the exact
// output positions its occurrences start at.
template <typename T>
void LayerExpansion<T>::plan_driver() {
    const uint32_t cells = m_tree.cell_count();
    const std::vector<uint64_t>& multiplicity = m_tree.multiplicity();
    bool any_reached = false;
    for (uint32_t c = 0; c < cells && !any_reached; ++c) {
        any_reached = m_cell_ring_offset[c + 1] > m_cell_ring_offset[c] && multiplicity[c] > 0;
    }
    if (!any_reached) return;  // nothing the top places: an empty flatten
    // A cell with content the chosen top never places (a label row is read
    // for every cell; a polygon read is scoped to the top) has no image: each
    // placement into it has a parent of multiplicity 0, so add() skips it.
    // An overflow is a REFUSAL, not a defect, so it has its own type (the
    // binding raises OverflowError): the command then refuses the call.
    if (m_tree.multiplicity_overflowed()) {
        throw std::overflow_error(
            "flatten: the flat projection has more than 2^63 occurrences of a cell");
    }
    auto has_content = [&](uint32_t c) { return m_cell_ring_offset[c + 1] > m_cell_ring_offset[c]; };
    const std::vector<uint16_t>& level = m_tree.levels();
    const uint32_t top = m_tree.top_cell();
    // Every live placement into a cell with content, keyed for the order.
    const std::size_t width = static_cast<std::size_t>(m_tree.max_level()) + 1u;
    const std::size_t keys = width * width * 2u;
    std::vector<uint64_t> key_start(keys + 1u, 0);
    std::vector<uint32_t> refs;
    std::vector<uint32_t> ref_key;
    for (uint32_t c = 0; c < cells; ++c) {
        if (!has_content(c)) continue;
        for (const uint32_t* r = m_tree.incoming_begin(c); r != m_tree.incoming_end(c); ++r) {
            const std::size_t key =
                (static_cast<std::size_t>(level[c]) * width + level[m_tree.parent_cell(*r)]) * 2u +
                (m_tree.is_lattice(*r) ? 1u : 0u);
            refs.push_back(*r);
            ref_key.push_back(static_cast<uint32_t>(key));
            ++key_start[key + 1u];
        }
    }
    for (std::size_t k = 1; k < key_start.size(); ++k) key_start[k] += key_start[k - 1];
    // Within one key, by row: the by-child lists are by row within a key,
    // but the keys interleave cells, so sort each key's slice by reference
    // (single rows and lattice rows never share a key).
    std::vector<uint32_t> ordered(refs.size());
    {
        std::vector<uint64_t> cursor(key_start.begin(), key_start.end() - 1);
        for (std::size_t i = 0; i < refs.size(); ++i) ordered[cursor[ref_key[i]]++] = refs[i];
    }
    for (std::size_t k = 0; k < keys; ++k) {
        std::sort(ordered.begin() + static_cast<std::ptrdiff_t>(key_start[k]),
                  ordered.begin() + static_cast<std::ptrdiff_t>(key_start[k + 1]));
    }
    m_driver.reserve(ordered.size() + 1u);
    // Every product and sum below sizes an allocation the caller makes and
    // fill() writes into, so each is checked: a layout whose flat projection
    // does not fit 63 bits is refused here, never wrapped into a short buffer.
    const uint64_t limit = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    auto checked = [&](bool overflowed, uint64_t value) {
        if (overflowed || value > limit) {
            throw std::overflow_error("flatten: the flat projection does not fit 63 bits");
        }
        return value;
    };
    auto add = [&](uint32_t ref, uint32_t child, uint64_t occurrences) {
        if (occurrences == 0) return;
        const uint64_t rings = m_cell_ring_offset[child + 1] - m_cell_ring_offset[child];
        m_driver.push_back(DriverEntry {ref, child, occurrences, m_ring_total, m_vertex_total});
        uint64_t ring_part = 0, vertex_part = 0;
        checked(__builtin_mul_overflow(occurrences, rings, &ring_part), ring_part);
        checked(__builtin_mul_overflow(occurrences, m_cell_vertex_count[child], &vertex_part),
                vertex_part);
        checked(__builtin_add_overflow(m_ring_total, ring_part, &m_ring_total), m_ring_total);
        checked(__builtin_add_overflow(m_vertex_total, vertex_part, &m_vertex_total),
                m_vertex_total);
    };
    if (has_content(top)) add(kTopEntry, top, 1);
    for (uint32_t ref : ordered) {
        uint64_t occurrences = 0;
        checked(__builtin_mul_overflow(multiplicity[m_tree.parent_cell(ref)],
                                       m_tree.site_count(ref), &occurrences),
                occurrences);
        add(ref, m_tree.child_cell(ref), occurrences);
    }
}

// Write rings [first, last) of the entry's cell for one occurrence. The
// ring's winding is settled here: an orthogonal transform flips the stored
// sign exactly when it mirrors, so a ring that would come out counter-
// clockwise is written back to front; a non-orthogonal one is written, its
// area taken from what was written (rounding can move it), and reversed in
// place if needed.
template <typename T>
void LayerExpansion<T>::move_each_image(int64_t vx, int64_t vy) {
    if (m_windowed) throw std::invalid_argument("move_each_image: a moved projection takes no window");
    const double reach = std::max(std::fabs(static_cast<double>(vx)), std::fabs(static_cast<double>(vy)));
    const double grown = m_extent_bound + reach + 1.0;
    if (!(grown <= coordinate_limit())) {
        throw std::overflow_error("move_each_image: the moved projection may reach |coordinate| " +
                                  std::to_string(grown) + ", past the run width's " +
                                  std::to_string(coordinate_limit()));
    }
    m_extent_bound = grown;
    m_moving = true;
    m_move_x = vx;
    m_move_y = vy;
}

template <typename T>
void LayerExpansion<T>::write_occurrence(const PlacedTransform<T>& where,
                                         const DriverEntry& entry, uint64_t occurrence,
                                         uint64_t first, uint64_t last, T* out_x, T* out_y,
                                         int64_t* out_size, int64_t* out_source) const {
    const uint64_t block = m_cell_ring_offset[entry.child];
    const uint64_t rings = m_cell_ring_offset[entry.child + 1] - block;
    const uint64_t ring_base = entry.ring_base + occurrence * rings;
    const uint64_t vertex_base = entry.vertex_base + occurrence * m_cell_vertex_count[entry.child];
    const int determinant = where.m00 * where.m11 - where.m01 * where.m10;
    // A moved projection: this occurrence's cell-frame vector, once per copy.
    const CellFrameShift shift = m_moving ? cell_frame_shift(where, m_move_x, m_move_y) : CellFrameShift{};
    const auto place = [&](T px, T py, T& qx, T& qy) {
        if (!m_moving) apply_transform(where, px, py, qx, qy);
        else apply_moved(where, shift, px, py, qx, qy);
    };
    for (uint64_t i = first; i < last; ++i) {
        const uint32_t ring = m_cell_rings[block + i];
        const int64_t count = m_rings.size[ring];
        const T* sx = m_rings.x + m_rings.start[ring];
        const T* sy = m_rings.y + m_rings.start[ring];
        T* dx = out_x + vertex_base + m_ring_vertex_offset[block + i];
        T* dy = out_y + vertex_base + m_ring_vertex_offset[block + i];
        out_size[ring_base + i] = count;
        if (out_source != nullptr) out_source[ring_base + i] = ring;
        if (where.orthogonal) {
            // A two-vertex row is a directed edge: its zero area cannot
            // decide traversal. A mirrored image reverses its endpoints.
            const bool reverse = count == 2 ? where.linear.mirror
                                            : m_ring_winding[ring] * determinant > 0;
            for (int64_t k = 0; k < count; ++k) {
                const int64_t at = reverse ? count - 1 - k : k;
                place(sx[k], sy[k], dx[at], dy[at]);
            }
            continue;
        }
        for (int64_t k = 0; k < count; ++k) place(sx[k], sy[k], dx[k], dy[k]);
        // two-vertex rows are directed edges (an edge layer's, or projected edge rows):
        // only a mirrored image reverses them
        if ((m_rings.edge_rows || count == 2) ? where.linear.mirror :
            winding_sign(dx, dy, count) * written_sign(ring) > 0) {
            std::reverse(dx, dx + count);
            std::reverse(dy, dy + count);
        }
    }
}

// The bound is taken over the cells that CARRY the layer (own content of it
// or place a cell that does): those are the only frames the walk composes
// through. Per cell, the smaller of the tree's two bounds (max norm and
// length, compute_extent_bounds), each over the cell's occurrence offsets
// and, for a cell with content, its placed vertices; a length bounds both
// |x| and |y|. A non-finite gain on any of them makes the bound infinite,
// since a magnification that is not a number poisons every product it
// enters. One pass over the layer's vertices, one over the cells.
template <typename T>
double LayerExpansion<T>::compute_extent_bound() const {
    const uint32_t cells = m_tree.cell_count();
    std::vector<uint8_t> content(cells, 0);
    for (uint32_t c = 0; c < cells; ++c) {
        content[c] = m_cell_ring_offset[c + 1] > m_cell_ring_offset[c] ? 1 : 0;
    }
    const std::vector<uint8_t> carrying = m_tree.carries(content.data());
    // The largest |coordinate| and the longest vector (x, y) any stored ring
    // of the layer holds, over all cells at once (a cell-by-cell bound would
    // be tighter and is not needed: the run width already bounds every
    // stored coordinate).
    double local = 0.0;
    double local_length = 0.0;
    const int64_t ring_count = static_cast<int64_t>(m_rings.ring_count);
#pragma omp parallel for schedule(static) reduction(max : local, local_length) if (ring_count > 20000)
    for (int64_t r = 0; r < ring_count; ++r) {
        const T* x = m_rings.x + m_rings.start[r];
        const T* y = m_rings.y + m_rings.start[r];
        for (int64_t k = 0; k < m_rings.size[r]; ++k) {
            const double px = static_cast<double>(x[k]);
            const double py = static_cast<double>(y[k]);
            local = std::max({local, std::fabs(px), std::fabs(py)});
            local_length = std::max(local_length, std::hypot(px, py));
        }
    }
    double bound = local;
    for (uint32_t c = 0; c < cells; ++c) {
        if (!carrying[c] || !m_tree.reached()[c]) continue;
        const double gain = m_tree.gain_bound(c);
        const double gain_length = m_tree.gain_length_bound(c);
        if (!(std::min(gain, gain_length) <= std::numeric_limits<double>::max())) {
            return std::numeric_limits<double>::infinity();
        }
        const double reach = std::min(m_tree.reach_bound(c), m_tree.reach_length_bound(c));
        bound = std::max({bound, reach, m_tree.entry_bound(c)});
        if (content[c]) {
            // The transformed local coordinate, rounded once, plus the offset.
            const double by_max_norm = m_tree.reach_bound(c) + scaled_bound(gain, local) + 1.0;
            const double by_length =
                m_tree.reach_length_bound(c) + scaled_bound(gain_length, local_length) + 1.0;
            bound = std::max(bound, std::min(by_max_norm, by_length));
        }
    }
    return bound;
}

namespace {

// Vertices written per unit of work, roughly: small entries are batched up
// to it, big ones split down to it.
constexpr uint64_t kVerticesPerWorkUnit = uint64_t{1} << 16;

}  // namespace

// Plan the units of parallel work. Every unit knows the occurrence numbers it
// covers (site s of a lattice holds occurrences s*P .. s*P+P-1, P the parent's
// multiplicity), so units are independent, every write position is known in
// advance, and the output is the same for any thread count or schedule.
template <typename T>
void LayerExpansion<T>::plan_units() {
    std::vector<WorkUnit>& units = m_units;
    // Grow explicitly so the allocation itself cannot pass the run box;
    // 16 B/unit also reserves count_window's two transient count columns.
    auto append = [&](WorkUnit unit) {
        if (units.size() == units.capacity()) {
            const uint64_t capacity = units.capacity() ? units.capacity() * 2 : 1;
            if (capacity > m_index_budget / (sizeof(WorkUnit) + 16)) throw std::bad_alloc();
            units.reserve(capacity);
        }
        units.push_back(unit);
    };
    std::size_t batch_begin = 0;
    uint64_t batch_work = 0;
    auto flush = [&](std::size_t end) {
        if (end > batch_begin) {
            append(WorkUnit {batch_begin, end, false, 0, 0, 0, 0, 0, 0});
        }
        batch_begin = end;
        batch_work = 0;
    };
    for (std::size_t e = 0; e < m_driver.size(); ++e) {
        const DriverEntry& entry = m_driver[e];
        const uint64_t work = entry.occurrence_count * m_cell_vertex_count[entry.child];
        if (work <= kVerticesPerWorkUnit) {
            batch_work += work;
            if (batch_work >= kVerticesPerWorkUnit) flush(e + 1);
            continue;
        }
        flush(e);
        const uint64_t block = m_cell_ring_offset[entry.child];
        const uint64_t rings = m_cell_ring_offset[entry.child + 1] - block;
        const uint64_t sites = entry.ref == kTopEntry ? 1 : m_tree.site_count(entry.ref);
        const uint64_t per_site = entry.occurrence_count / sites;
        // Ring slices sit OUTSIDE the occurrences, so they preserve the output
        // order only where positions are planned (the full form) or where there
        // is a single occurrence; the windowed form writes each unit's kept
        // rings one after another, so it slices a many-occurrence entry by site
        // range alone (sites are outermost in the order, so that is safe).
        const uint64_t slice = (m_windowed && entry.occurrence_count > 1) ? rings : kRingsPerWorkUnit;
        for (uint64_t first = 0; first < rings; first += slice) {
            const uint64_t last = std::min(rings, first + slice);
            const uint64_t slice_end =
                last == rings ? m_cell_vertex_count[entry.child] : m_ring_vertex_offset[block + last];
            const uint64_t slice_vertices = slice_end - m_ring_vertex_offset[block + first];
            const uint64_t site_work = std::max<uint64_t>(1, per_site * slice_vertices);
            const uint64_t sites_per_unit = std::max<uint64_t>(1, kVerticesPerWorkUnit / site_work);
            for (uint64_t s = 0; s < sites; s += sites_per_unit) {
                append(WorkUnit {e, e + 1, true, s, std::min(sites, s + sites_per_unit),
                                          first, last, 0, 0});
            }
        }
        batch_begin = e + 1;
    }
    flush(m_driver.size());
}

// Walk one unit: every occurrence of every entry it covers, in output order,
// handed to `visit(transform, entry, occurrence number, first ring, last
// ring)`. Windowed, an occurrence whose cell box misses the window is skipped
// here, and the walk itself drops parent occurrences that cannot reach it.
template <typename T>
template <typename Visit>
void LayerExpansion<T>::walk_unit(const WorkUnit& unit, OccurrenceWalk<T>& walk,
                                  Visit&& visit) const {
    const std::vector<uint64_t>& multiplicity = m_tree.multiplicity();
    const WindowSet* window = m_windowed ? m_windows : nullptr;
    PlacedTransform<T> parent;
    for (std::size_t e = unit.entry_begin; e < unit.entry_end; ++e) {
        const DriverEntry& entry = m_driver[e];
        const uint64_t rings = m_cell_ring_offset[entry.child + 1] - m_cell_ring_offset[entry.child];
        const uint64_t first = unit.sliced ? unit.ring_first : 0;
        const uint64_t last = unit.sliced ? unit.ring_last : rings;
        const CoordBox own = m_windowed ? m_cell_box[entry.child] : CoordBox {};
        if (entry.ref == kTopEntry) {
            const PlacedTransform<T> top = m_tree.identity<T>();
            if (!window || window->touches(placed_box(top, own))) visit(top, entry, 0, first, last);
            continue;
        }
        const uint32_t parent_cell = m_tree.parent_cell(entry.ref);
        const uint64_t sites = m_tree.site_count(entry.ref);
        const uint64_t site_begin = unit.sliced ? unit.site_begin : 0;
        const uint64_t site_end = unit.sliced ? unit.site_end : sites;
        uint64_t occurrence = site_begin * multiplicity[parent_cell];
        walk.start(parent_cell, window,
                   window ? m_tree.box_through_placement(entry.ref, own) : CoordBox {});
        // Sites outermost, the parent's occurrences fastest: the flatten's
        // lattice expansion order (release 1.2.0's).
        for (uint64_t site = site_begin; site < site_end; ++site) {
            walk.restart();
            while (walk.next(parent)) {
                const PlacedTransform<T> placed = m_tree.compose(entry.ref, site, parent);
                if (!window || window->touches(placed_box(placed, own))) {
                    visit(placed, entry, occurrence, first, last);
                }
                ++occurrence;
            }
        }
    }
}

// Whether a ring placed under `where` is kept by the windows: a hole as its
// hull is (the hull's placed box decides), any other ring by its own. The
// scratch buffers hold the ring itself afterwards under a non-orthogonal
// transform, for the writer to copy.
template <typename T>
bool LayerExpansion<T>::ring_in_window(const PlacedTransform<T>& where, uint32_t ring,
                                       std::vector<T>& scratch_x, std::vector<T>& scratch_y) const {
    if (m_hole_hull.empty() || m_hole_hull[ring] == ring) {
        return placed_ring_touches(where, ring, scratch_x, scratch_y);
    }
    if (!placed_ring_touches(where, m_hole_hull[ring], scratch_x, scratch_y)) return false;
    // the scratch now holds the hull: place the hole itself there
    if (!where.orthogonal) (void)placed_ring_touches(where, ring, scratch_x, scratch_y);
    return true;
}

// Whether a ring placed under `where` touches a window -- decided on the box
// of the ring as it will be WRITTEN: exactly from the ring's own box under an
// orthogonal transform; under any other the ring is transformed into the
// scratch buffers (which the writer then copies from).
template <typename T>
bool LayerExpansion<T>::placed_ring_touches(const PlacedTransform<T>& where, uint32_t ring,
                                            std::vector<T>& scratch_x, std::vector<T>& scratch_y) const {
    if (where.orthogonal) return m_windows->touches(placed_box(where, m_ring_box[ring]));
    const int64_t count = m_rings.size[ring];
    if (count <= 0) return false;
    scratch_x.resize(static_cast<std::size_t>(count));
    scratch_y.resize(static_cast<std::size_t>(count));
    const T* sx = m_rings.x + m_rings.start[ring];
    const T* sy = m_rings.y + m_rings.start[ring];
    CoordBox box;
    for (int64_t k = 0; k < count; ++k) {
        apply_transform(where, sx[k], sy[k], scratch_x[k], scratch_y[k]);
        if (k == 0) {
            box = CoordBox {scratch_x[0], scratch_y[0], scratch_x[0], scratch_y[0]};
            continue;
        }
        box.x0 = std::min<int64_t>(box.x0, scratch_x[k]);
        box.x1 = std::max<int64_t>(box.x1, scratch_x[k]);
        box.y0 = std::min<int64_t>(box.y0, scratch_y[k]);
        box.y1 = std::max<int64_t>(box.y1, scratch_y[k]);
    }
    return m_windows->touches(box);
}

// The windowed form's first pass: the same walk, counting the rings and
// vertices each unit will keep, so every unit's output start is a prefix sum.
template <typename T>
void LayerExpansion<T>::count_window(int threads) {
    const int64_t unit_count = static_cast<int64_t>(m_units.size());
    std::vector<uint64_t> unit_rings(m_units.size(), 0), unit_vertices(m_units.size(), 0);
    const int team = threads > 0 ? threads : 1;
#pragma omp parallel num_threads(team) if (unit_count > 1)
    {
        OccurrenceWalk<T> walk(m_tree);
        std::vector<T> scratch_x, scratch_y;
#pragma omp for schedule(dynamic, 1)
        for (int64_t u = 0; u < unit_count; ++u) {
            uint64_t rings = 0, vertices = 0;
            walk_unit(m_units[u], walk,
                      [&](const PlacedTransform<T>& where, const DriverEntry& entry, uint64_t,
                          uint64_t first, uint64_t last) {
                          const uint64_t block = m_cell_ring_offset[entry.child];
                          for (uint64_t i = first; i < last; ++i) {
                              const uint32_t ring = m_cell_rings[block + i];
                              if (!ring_in_window(where, ring, scratch_x, scratch_y)) continue;
                              ++rings;
                              vertices += static_cast<uint64_t>(m_rings.size[ring]);
                          }
                      });
            unit_rings[u] = rings;
            unit_vertices[u] = vertices;
        }
    }
    m_ring_total = m_vertex_total = 0;
    for (std::size_t u = 0; u < m_units.size(); ++u) {
        m_units[u].window_ring_base = m_ring_total;
        m_units[u].window_vertex_base = m_vertex_total;
        m_ring_total += unit_rings[u];
        m_vertex_total += unit_vertices[u];
    }
}

// The writing pass: every unit in parallel, each with its own walk. The full
// form writes at the planned positions; the windowed form writes the kept
// rings one after another from the unit's counted start.
template <typename T>
void LayerExpansion<T>::fill(T* out_x, T* out_y, int64_t* out_size, int64_t* out_source,
                             int threads) const {
    const int64_t unit_count = static_cast<int64_t>(m_units.size());
    const int team = threads > 0 ? threads : 1;
#pragma omp parallel num_threads(team) if (unit_count > 1)
    {
        OccurrenceWalk<T> walk(m_tree);
        std::vector<T> scratch_x, scratch_y;
#pragma omp for schedule(dynamic, 1)
        for (int64_t u = 0; u < unit_count; ++u) {
            const WorkUnit& unit = m_units[u];
            if (!m_windowed) {
                walk_unit(unit, walk,
                          [&](const PlacedTransform<T>& where, const DriverEntry& entry,
                              uint64_t occurrence, uint64_t first, uint64_t last) {
                              write_occurrence(where, entry, occurrence, first, last, out_x,
                                               out_y, out_size, out_source);
                          });
                continue;
            }
            // Windowed: the kept rings, written one after another from the
            // unit's counted start, each settled clockwise as in the full form.
            uint64_t ring_at = unit.window_ring_base, vertex_at = unit.window_vertex_base;
            walk_unit(unit, walk,
                      [&](const PlacedTransform<T>& where, const DriverEntry& entry, uint64_t,
                          uint64_t first, uint64_t last) {
                          const uint64_t block = m_cell_ring_offset[entry.child];
                          const int determinant =
                              where.m00 * where.m11 - where.m01 * where.m10;
                          for (uint64_t i = first; i < last; ++i) {
                              const uint32_t ring = m_cell_rings[block + i];
                              if (!ring_in_window(where, ring, scratch_x, scratch_y)) continue;
                              const int64_t count = m_rings.size[ring];
                              T* dx = out_x + vertex_at;
                              T* dy = out_y + vertex_at;
                              out_size[ring_at] = count;
                              if (out_source != nullptr) out_source[ring_at] = ring;
                              if (where.orthogonal) {
                                  const T* sx = m_rings.x + m_rings.start[ring];
                                  const T* sy = m_rings.y + m_rings.start[ring];
                                  const bool reverse = count == 2 ? where.linear.mirror
                                                                  : m_ring_winding[ring] * determinant > 0;
                                  for (int64_t k = 0; k < count; ++k) {
                                      const int64_t at = reverse ? count - 1 - k : k;
                                      apply_transform(where, sx[k], sy[k], dx[at], dy[at]);
                                  }
                              } else {
                                  std::copy(scratch_x.begin(), scratch_x.begin() + count, dx);
                                  std::copy(scratch_y.begin(), scratch_y.begin() + count, dy);
                                  // two-vertex rows are directed edges (an edge layer's, or projected edge rows):
                                  // only a mirrored image reverses them
                                  if ((m_rings.edge_rows || count == 2) ? where.linear.mirror :
                                      winding_sign(dx, dy, count) * written_sign(ring) > 0) {
                                      std::reverse(dx, dx + count);
                                      std::reverse(dy, dy + count);
                                  }
                              }
                              ++ring_at;
                              vertex_at += static_cast<uint64_t>(count);
                          }
                      });
        }
    }
}

// ================================================ cells_resolved_in_own_frame

template <typename T>
std::vector<uint8_t> cells_resolved_in_own_frame(const PlacementTree& tree, const LayerRings<T>& rings) {
    const std::vector<uint8_t>& frames = tree.cell_frames();
    std::vector<uint8_t> chosen(tree.cell_count(), 0);
    const std::size_t variants = tree.variant_count();
    const auto columns = static_cast<uint64_t>(rings.vertex_count);
    for (std::size_t r = 0; r < rings.ring_count; ++r) {
        // The window test of LayerExpansion::index_rings, without forming
        // start + size.
        const int64_t start = rings.start[r];
        const int64_t size = rings.size[r];
        if (start < 0 || size < 0 || static_cast<uint64_t>(start) > columns ||
            static_cast<uint64_t>(size) > columns - static_cast<uint64_t>(start)) {
            throw std::invalid_argument("own frame: ring " + std::to_string(r) +
                                        "'s vertices lie outside x / y");
        }
        if (rings.owner_variant[r] >= variants) {
            throw std::runtime_error("own frame: a ring names variant " +
                                     std::to_string(rings.owner_variant[r]) + ", past the layout's " +
                                     std::to_string(variants));
        }
        const uint32_t cell = tree.cell_of_variant(rings.owner_variant[r]);
        if (cell >= frames.size() || cell == tree.top_cell() || chosen[cell]) continue;
        const uint8_t frame = frames[cell];
        if (frame == 0 || (frame & PlacementTree::kFrameSkewed) != 0) continue;
        if (ring_has_sloped_edge(rings.x + start, rings.y + start, size)) chosen[cell] = 1;
    }
    return chosen;
}

template std::vector<uint8_t> cells_resolved_in_own_frame<int32_t>(const PlacementTree&,
                                                                  const LayerRings<int32_t>&);
template std::vector<uint8_t> cells_resolved_in_own_frame<int64_t>(const PlacementTree&,
                                                                  const LayerRings<int64_t>&);

template PlacedTransform<int32_t> PlacementTree::identity<int32_t>() const;
template PlacedTransform<int64_t> PlacementTree::identity<int64_t>() const;
template PlacedTransform<int32_t> PlacementTree::compose<int32_t>(
    uint32_t, uint64_t, const PlacedTransform<int32_t>&) const;
template PlacedTransform<int64_t> PlacementTree::compose<int64_t>(
    uint32_t, uint64_t, const PlacedTransform<int64_t>&) const;
template class LayerExpansion<int32_t>;
template class LayerExpansion<int64_t>;

// Native seed for the existing deep-box sweep. Identity boxes gather only
// stored vertices; empty sentinels use the input width before work conversion,
// exactly as the tensor local table does. Cost/preconditions are in the header.
template <typename T, typename W>
CoordBox PlacementTree::scalar_box(const LayerRings<T>& rings) const {
    const auto count = variant_count();
    std::vector<W> boxes[4], matrices[4];
    std::vector<uint8_t> has(count, 0);
    std::vector<int64_t> identity(m_cell_count, -1), cell(count);
    W* box[4]; const W* matrix[4];
    for (int axis = 0; axis < 4; ++axis) {
        boxes[axis].assign(count, static_cast<W>(axis < 2 ? std::numeric_limits<T>::max()
                                                                       : std::numeric_limits<T>::min()));
        matrices[axis].resize(count);
        box[axis] = boxes[axis].data(); matrix[axis] = matrices[axis].data();
    }
    for (std::size_t variant = 0; variant < count; ++variant) {
        cell[variant] = cell_of_variant(variant);
        PlacedTransform<T> transform;
        transform.linear = variant_linear(variant);
        settle_linear(transform);
        if (transform.linear.angle_degrees == 0 && transform.linear.magnification == 1 &&
            !transform.linear.mirror) identity[cell[variant]] = variant;
        matrices[0][variant] = static_cast<W>(transform.orthogonal ? transform.m00 : transform.entries.a);
        matrices[1][variant] = static_cast<W>(transform.orthogonal ? transform.m01 : transform.entries.b);
        matrices[2][variant] = static_cast<W>(transform.orthogonal ? transform.m10 : transform.entries.c);
        matrices[3][variant] = static_cast<W>(transform.orthogonal ? transform.m11 : transform.entries.d);
    }
    for (std::size_t row = 0; row < rings.ring_count; ++row) {
        const auto variant = rings.owner_variant[row];
        for (int64_t k = rings.start[row]; k < rings.start[row] + rings.size[row]; ++k) {
            boxes[0][variant] = std::min(boxes[0][variant], static_cast<W>(rings.x[k]));
            boxes[1][variant] = std::min(boxes[1][variant], static_cast<W>(rings.y[k]));
            boxes[2][variant] = std::max(boxes[2][variant], static_cast<W>(rings.x[k]));
            boxes[3][variant] = std::max(boxes[3][variant], static_cast<W>(rings.y[k]));
            has[variant] = 1;
        }
    }
    variant_boxes(box, has.data(), matrix, identity.data(), cell.data(), count);
    const int64_t top = identity[m_top];
    if (top < 0 || !has[top]) return {};
    // Outward rounding is intentional: the public deep table boxes real
    // corners, whereas the projected vertex route rounds half away from zero.
    if constexpr (std::is_floating_point_v<W>) {
        for (int axis = 0; axis < 4; ++axis) {
            const double value = axis < 2 ? std::floor(boxes[axis][top]) : std::ceil(boxes[axis][top]);
            if (!std::isfinite(value) || value < static_cast<double>(std::numeric_limits<T>::min()) ||
                value >= -static_cast<double>(std::numeric_limits<T>::min()))
                throw std::overflow_error("deep scalar box exceeds coordinate width");
            boxes[axis][top] = value;
        }
    }
    return {static_cast<int64_t>(boxes[0][top]), static_cast<int64_t>(boxes[1][top]),
            static_cast<int64_t>(boxes[2][top]), static_cast<int64_t>(boxes[3][top])};
}

// The tree owns both the registry and the lazy occurrence walk, so neither
// placement columns nor projected rows cross the binding. Quarter-turn sums
// preserve the stored-space arithmetic, including its fractional weighting.
// Skewed layers visit one projected row at a time. Public cost is in the header.
template <typename T>
DeepScalarResult PlacementTree::scalar_reduce(const LayerRings<T>& rings,
                                              ScalarOperation operation) const {
    if (!matches_store() || (sizeof(T) == 4) != (m_width == common::CoordWidth::Int32))
        throw std::runtime_error("deep scalar: coordinate width no longer matches the tree");
    if (operation != ScalarOperation::Bbox && operation != ScalarOperation::IsEmpty &&
        operation != ScalarOperation::Area && operation != ScalarOperation::Perimeter)
        throw std::invalid_argument("deep scalar: unknown operation");
    if ((rings.vertex_count && (!rings.x || !rings.y)) ||
        (rings.ring_count && (!rings.start || !rings.size || !rings.owner_variant)))
        throw std::invalid_argument("deep scalar: missing ring column");
    std::vector<uint32_t> cells(rings.ring_count);
    DeepScalarResult result;
    for (std::size_t row = 0; row < rings.ring_count; ++row) {
        const int64_t start = rings.start[row], size = rings.size[row];
        if (start < 0 || size < 0 || static_cast<uint64_t>(start) > rings.vertex_count ||
            static_cast<uint64_t>(size) > rings.vertex_count - static_cast<uint64_t>(start))
            throw std::invalid_argument("deep scalar: ring window outside vertex columns");
        const auto variant = rings.owner_variant[row];
        if (variant >= variant_count()) throw std::out_of_range("placement tree: invalid row variant");
        cells[row] = cell_of_variant(variant);
        const auto part = variant_linear(variant);
        if (part.angle_degrees != 0 || part.magnification != 1 || part.mirror)
            throw std::invalid_argument("deep scalar: rows must have identity owner variants");
        if (m_multiplicity[cells[row]] != 0) result.empty = false;
    }
    if (operation == ScalarOperation::IsEmpty) return result;
    bool quarter_turns = true, integer_boxes = true;
    for (std::size_t variant = 0; variant < variant_count(); ++variant) {
        const auto part = variant_linear(variant);
        quarter_turns = quarter_turns && std::fmod(part.angle_degrees, 90.0) == 0;
        integer_boxes = integer_boxes && is_orthogonal(part);
    }
    if (quarter_turns && operation == ScalarOperation::Bbox) {
        result.box = integer_boxes ? scalar_box<T, int64_t>(rings) : scalar_box<T, double>(rings);
        return result;
    }
    std::vector<int64_t> measures(rings.ring_count);
    if (!quarter_turns) {
        // Match the projection's existing extent refusal before any float-to-
        // coordinate cast. Unplaced rows are ignored by the scalar contract.
        std::vector<int64_t> starts, sizes;
        std::vector<uint32_t> owners;
        for (std::size_t row = 0; row < rings.ring_count; ++row) {
            if (!m_reached[cells[row]]) continue;
            starts.push_back(rings.start[row]); sizes.push_back(rings.size[row]);
            owners.push_back(rings.owner_variant[row]);
        }
        LayerRings<T> reached = rings;
        reached.start = starts.data(); reached.size = sizes.data();
        reached.owner_variant = owners.data(); reached.ring_count = sizes.size();
        LayerExpansion<T> validated(*this, reached, nullptr, 1, false);
        OccurrenceWalk<T> walk(*this);
        std::vector<T> x, y;
        __int128 total = 0;
        for (std::size_t row = 0; row < rings.ring_count; ++row) {
            walk.start(cells[row]);
            PlacedTransform<T> where;
            x.resize(rings.size[row]); y.resize(rings.size[row]);
            while (walk.next(where)) {
                for (std::size_t k = 0; k < x.size(); ++k) {
                    apply_transform(where, rings.x[rings.start[row] + k], rings.y[rings.start[row] + k], x[k], y[k]);
                    if (operation == ScalarOperation::Bbox) {
                        if (result.box.empty()) result.box = {x[k], y[k], x[k], y[k]};
                        else {
                            result.box.x0 = std::min<int64_t>(result.box.x0, x[k]);
                            result.box.y0 = std::min<int64_t>(result.box.y0, y[k]);
                            result.box.x1 = std::max<int64_t>(result.box.x1, x[k]);
                            result.box.y1 = std::max<int64_t>(result.box.y1, y[k]);
                        }
                    }
                }
                if (operation != ScalarOperation::Bbox) {
                    const int64_t value = scalar_row_measure(x.data(), y.data(), x.size(), operation);
                    total += operation == ScalarOperation::Area ? value >> 1 : value;
                    if (total > std::numeric_limits<int64_t>::max())
                        throw std::overflow_error("deep projected scalar exceeds int64");
                }
            }
        }
        result.value = static_cast<int64_t>(total);
        return result;
    }
    std::vector<double> weights(m_cell_count, 0);
    std::vector<uint64_t> odd(m_cell_count, 0);
    weights[m_top] = 1; odd[m_top] = 1;
    std::vector<uint32_t> refs;
    for (uint32_t cell = 0; cell < m_cell_count; ++cell)
        for (auto ref = outgoing_begin(cell); ref != outgoing_end(cell); ++ref) refs.push_back(*ref);
    // Match scatter order: level, singles before arrays, original row order.
    std::sort(refs.begin(), refs.end(), [&](uint32_t a, uint32_t b) {
        return std::make_pair(m_level[parent_cell(a)], a) < std::make_pair(m_level[parent_cell(b)], b);
    });
    const auto& design = m_db->geometry().design;
    for (uint32_t ref : refs) {
        const uint32_t variant = is_lattice(ref) ? design.arrays.ref_cell_trans_id[ref - m_single_count]
                                                : design.instances.ref_cell_trans_id[ref];
        const double mag = variant_linear(variant).magnification;
        const uint32_t parent = parent_cell(ref), child = child_cell(ref);
        double contribution = weights[parent] * (operation == ScalarOperation::Area ? mag * mag : mag);
        contribution *= static_cast<double>(site_count(ref));
        weights[child] += contribution;
        if (std::isfinite(mag) && std::fmod(mag, 2.0) == 1.0)
            odd[child] += odd[parent] * site_count(ref);
    }
    for (std::size_t row = 0; row < rings.ring_count; ++row) {
        const int64_t start = rings.start[row];
        measures[row] = scalar_row_measure(rings.size[row] ? rings.x + start : nullptr,
                                           rings.size[row] ? rings.y + start : nullptr,
                                           rings.size[row], operation);
    }
    auto total = scalar_weighted_sum(measures, cells, weights, odd, operation == ScalarOperation::Area);
    result.value = total.value;
    result.integer_text = std::move(total.integer_text);
    return result;
}

template DeepScalarResult PlacementTree::scalar_reduce<int32_t>(const LayerRings<int32_t>&, ScalarOperation) const;
template DeepScalarResult PlacementTree::scalar_reduce<int64_t>(const LayerRings<int64_t>&, ScalarOperation) const;

}  // namespace davinci::hierarchy

namespace davinci::hierarchy::projection {
namespace {
TypedSpan index_column(const std::vector<uint32_t>& ids) {
    int64_t* data;
    auto span = output_column(ids.size(), data);
    widen_cell_ids(ids, data);
    return span;
}
} // namespace

IndexColumns live_edges(const PlacementTree& tree) {
    return {false, index_column(tree.live_edge_parent()), index_column(tree.live_edge_child())};
}

IndexColumns live_rows(const PlacementTree& tree) {
    if (tree.all_reached()) return {true, {}, {}};
    return {false, index_column(tree.live_single_rows()), index_column(tree.live_lattice_rows())};
}

TypedSpan carries(const PlacementTree& tree, const uint8_t* flags) {
    auto values = tree.carries(flags);
    std::ranges::transform(values, values.begin(), [](uint8_t flag) { return flag != 0; });
    return take_tree_column(values);
}

namespace {

template<class T>
ProjectedColumns project_width(const PlacementTree& tree, const FrameInput& inputs, const WindowSet* windows,
                               const uint8_t* holes, int threads, const Options& options, bool validate_only) {
    auto rings = inputs.rings<T>();
    rings.hole = holes;
    rings.edge_rows = options.edges;
    LayerExpansion<T> expansion(tree, rings, windows, threads);
    ProjectedColumns result;
    if (validate_only) return result;
    if (options.moving) expansion.move_each_image(options.dx, options.dy);

    if (options.project) {
        result.limit = sizeof(T) == 4 ? double(INT32_MAX) : 0x1p60;
        result.extent = expansion.extent_bound();
        result.past_extent = !(projection_extent(result.extent) <= result.limit);
        if (result.past_extent) return result;
    }
    const auto rows = expansion.ring_total(), vertices = expansion.vertex_total();
    if (options.budget.high >= 0) {
        result.needed = projection_bytes(rows, vertices, sizeof(T), options.source ? 2 : 1);
        result.past_budget = std::tie(result.needed.high, result.needed.low) >
                             std::tie(options.budget.high, options.budget.low);
        if (result.past_budget) return result;
    }

    T *x, *y;
    int64_t *sizes, *source = nullptr;
    result.x = output_column(vertices, x);
    result.y = output_column(vertices, y);
    result.sizes = output_column(rows, sizes);
    if (options.source) result.source = output_column(rows, source);
    expansion.fill(x, y, sizes, source, threads);
    result.unwindowed = expansion.unwindowed_ring_total();
    return result;
}

} // namespace

ProjectedColumns project_rows(const PlacementTree& tree, const FrameInput& inputs, bool narrow,
                              const WindowSet* windows, const uint8_t* holes, int threads,
                              const Options& options, bool validate_only) {
    if (narrow) return project_width<int32_t>(tree, inputs, windows, holes, threads, options, validate_only);
    return project_width<int64_t>(tree, inputs, windows, holes, threads, options, validate_only);
}

} // namespace davinci::hierarchy::projection
