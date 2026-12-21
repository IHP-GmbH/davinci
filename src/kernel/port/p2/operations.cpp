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

#include "port/p2/operations.hpp"
#include "port/p2/frame_sizing.hpp"
#include "port/p2/clip_columns.hpp"
#include "port/geom/geometry_columns.hpp"
#include "port/p8/builders.hpp"
#include "port/p2/row_projection.hpp"
#include "bridge/rings.hpp"
#include "bridge/edge_boolean.hpp"
#include "bridge/edge_lines.hpp"
#include "operations/edge_boolean_operation.hpp"
#include "filtering/polygon_relation.hpp"
#include "bridge/sizer.hpp"
#include "bridge/exact.hpp"
#include <clipper2/clipper.rectclip.h>
#include "bridge/edge_clip.hpp"
#include "connectivity/net_components.hpp"
#include <algorithm>
#include <atomic>
#include <set>
#include <limits>
#include <array>
#include <numeric>
#include "filtering/detail/edge_relation_primitives.hpp"
#include "filtering/detail/edge_relation_dispatch.hpp"
#include "filtering/detail/edge_spatial_index.hpp"
#include <stdexcept>
#include <exception>
#include <cmath>
namespace davinci::operations::detail {
std::unique_ptr<api::EdgeSet> compute_intersections(api::EdgeSet&,api::EdgeSet&,bool);
}
namespace davinci::port::p2 {
FrameSizing sized_per_frame(uint32_t key, stream::StreamColumn x, stream::StreamColumn y,
                            stream::StreamColumn sizes, stream::StreamColumn frames, bool narrow,
                            int64_t dx, int64_t dy, int32_t mode) {
    stream::StreamBuffer xs, ys, ss, fs;
    const size_t width = narrow ? sizeof(int32_t) : sizeof(int64_t);
    xs.assign(x, width);
    ys.assign(y, width);
    ss.assign(sizes, sizeof(int64_t));
    fs.assign(frames, sizeof(int64_t));
    FrameSizing result;
    result.fallbacks_before = bridge::strip_merge_fallbacks_count();
    result.fallen_rings_before = bridge::strip_merge_fallback_rings_count();
    auto size = [&](auto coordinate) {
        using Coord = decltype(coordinate);
        return bridge::sized_rings_per_frame(key, static_cast<const Coord*>(xs.data()),
            static_cast<const Coord*>(ys.data()), static_cast<const int64_t*>(ss.data()), sizes.count,
            x.count, static_cast<const int64_t*>(fs.data()), dx, dy, mode, result.answers, result.frames);
    };
    result.refusal = narrow ? size(int32_t{}) : size(int64_t{});
    return result;
}

FrameStream gather_sized_frames(std::vector<bridge::RingStream>& answers,
                               const std::vector<int64_t>& frames, bool narrow) {
    const auto total = geom::frame_lengths(answers);
    FrameStream out;
    int64_t *sizes, *owners;
    out.sizes = allocate_column(total.rings, sizes);
    out.frames = allocate_column(total.rings, owners);
    auto gather = [&](auto coordinate) {
        using Coord = decltype(coordinate);
        Coord *x, *y;
        out.x = allocate_column(total.vertices, x);
        out.y = allocate_column(total.vertices, y);
        geom::gather_frames(answers, frames, x, y, sizes, owners);
    };
    if (narrow) gather(int32_t{});
    else gather(int64_t{});
    return out;
}

PlacementColumns pack_placement_edges(const int64_t* table, RowSpan variants, int64_t count) {
    const size_t n = variants.size();
    int64_t *x, *y, *starts, *sizes;
    uint32_t* owners;
    PlacementColumns columns{allocate_column(2*n, x), allocate_column(2*n, y),
                             allocate_column(n, starts), allocate_column(n, sizes), allocate_column(n, owners)};
    // Use the size buffer for the submitted IDs until pack_edges validates
    // them and replaces them with the fixed two-vertex counts.
    if (n) {
        std::copy(variants.begin(), variants.end(), sizes);
        std::copy_n(sizes, n, owners);
        pack_edges(table, RowSpan(sizes, n), count, x, y, starts, sizes);
    }
    return columns;
}

WindowColumns packed_windows(RowSpan x, RowSpan y, RowSpan starts, RowSpan sizes) {
    if (x.size() != y.size() || starts.size() != sizes.size())
        throw std::invalid_argument("ring column length mismatch");
    std::vector<RingWindow> windows;
    std::vector<int64_t> counts(sizes.begin(), sizes.end());
    const auto count = window_offsets(starts, counts, x.size(), windows);
    int64_t *px, *py;
    WindowColumns out{allocate_column(count, px), allocate_column(count, py),
                      own_column(std::move(counts))};
    gather_windows(x, y, windows, px, py);
    return out;
}

WindowColumns packed_narrow_windows(const int32_t* x, const int32_t* y, size_t vertices,
                                    RowSpan starts, RowSpan sizes) {
    if (starts.size() != sizes.size())
        throw std::invalid_argument("ring column length mismatch");
    std::vector<RingWindow> windows;
    std::vector<int64_t> counts(sizes.begin(), sizes.end());
    const auto count = window_offsets(starts, counts, vertices, windows);
    int32_t *px, *py;
    WindowColumns out{allocate_column(count, px), allocate_column(count, py),
                      own_column(std::move(counts))};
    #pragma omp parallel for if(sizes.size() >= 2 && count >= 65536) schedule(static)
    for (size_t row = 0; row < sizes.size(); ++row) {
        const auto [source, destination] = windows[row];
        const auto length = windows[row+1].destination - destination;
        if (length) {
            std::copy_n(x + source, length, px + destination);
            std::copy_n(y + source, length, py + destination);
        }
    }
    return out;
}

std::vector<std::string> split_contract(const std::string& command, const std::string& kind) {
    struct Split { const char* name; const char* positive; const char* negative; };
    static constexpr Split splits[] = {
        {"split_interacting", "interacting", "not_interacting"},
        {"split_outside", "outside", "not_outside"},
        {"split_overlapping", "overlapping", "not_overlapping"},
        {"split_covering", "covering", "not_covering"},
        {"split_inside", "inside", "not_inside"},
        {"in_and_out", "in_", "not_in"},
    };
    for (const auto& split : splits)
        if (command == split.name) return {split.positive, split.negative, kind + "_ref"};
    throw std::invalid_argument("unknown native split command");
}

void projection_columns(api::PolygonSet& region, int64_t variant, bridge::RingStream& rings,
                        std::vector<int64_t>& starts, std::vector<uint32_t>& owners) {
    bridge::rings_from_polygon_set(region, rings);
    if (variant < 0 || variant > UINT32_MAX)
        throw std::invalid_argument("region projection variant is outside its registry");
    starts.resize(rings.sizes.size());
    owners.resize(rings.sizes.size());
    region_columns(rings.sizes, static_cast<uint32_t>(variant), starts.data(), owners.data());
}

bool rows_sloped(const connectivity::RingSpan& rings, size_t available) {
    if (rings.wide)
        return bridge::rings_have_sloped_edge(static_cast<const int64_t*>(rings.x),
                                              static_cast<const int64_t*>(rings.y), rings.sizes, rings.rings, available);
    return bridge::rings_have_sloped_edge(static_cast<const int32_t*>(rings.x),
                                          static_cast<const int32_t*>(rings.y), rings.sizes, rings.rings, available);
}

LabelledMerge labelled_merge(uint32_t key, const connectivity::RingSpan& rings,
                             RowSpan frames, RowSpan rows, RowSpan labels, int threads, bool immutable_metadata) {
    // Caller-owned sizes, sort keys and gather indices can change between
    // passes. The resolver's read-only columns own their sole allocation.
    RowSpan sizes(rings.sizes, rings.rings);
    std::vector<int64_t> counts, frame_keys, row_ids;
    if (!immutable_metadata) {
        counts.assign(sizes.begin(), sizes.end());
        frame_keys.assign(frames.begin(), frames.end());
        row_ids.assign(rows.begin(), rows.end());
        sizes = counts;
        frames = frame_keys;
        rows = row_ids;
    }
    if (rings.wide)
        return labelled_merge_per_frame(key, static_cast<const int64_t*>(rings.x),
                                        static_cast<const int64_t*>(rings.y), sizes.data(), rings.rings,
                                        rings.vertices, frames.data(), rows.data(), labels.data(), labels.size(), threads);
    return labelled_merge_per_frame(key, static_cast<const int32_t*>(rings.x),
                                    static_cast<const int32_t*>(rings.y), sizes.data(), rings.rings,
                                    rings.vertices, frames.data(), rows.data(), labels.data(), labels.size(), threads);
}

bool take_resolved_coordinate(std::vector<int64_t>& values, bool narrow, hierarchy::TypedSpan& out) {
    if (!narrow) {
        out = take_column(values);
        return true;
    }
    if (!geom::fits_i32(values.data(), values.size())) return false;
    int32_t* data;
    out = allocate_column(values.size(), data);
    if (!values.empty()) geom::copy_i32(values.data(), values.size(), data);
    std::vector<int64_t>().swap(values);
    return true;
}

namespace {

p8::Column words(const hierarchy::CheckedView& span) {
    return {span.data, static_cast<int64_t>(span.length), span.stride * static_cast<int64_t>(span.width), p8::I64};
}

template<typename T>
hierarchy::TypedSpan pin_generated(std::shared_ptr<p8::Buffer> buffer) {
    struct Storage {
        hierarchy::OwnerGeneration generation{hierarchy::OwnerType::KernelColumn, 1};
        std::shared_ptr<p8::Buffer> buffer;
    };
    auto storage = std::make_shared<Storage>();
    storage->buffer = std::move(buffer);
    return hierarchy::TypedSpan::from_buffer(hierarchy::OwnerToken(
        std::shared_ptr<const hierarchy::OwnerGeneration>(storage, &storage->generation)),
        std::span(static_cast<T*>(storage->buffer->data()), static_cast<size_t>(storage->buffer->size)));
}

}  // namespace

GeneratedColumns finish_labelled_rows(const hierarchy::TypedSpan& x, const hierarchy::TypedSpan& y,
                                      const hierarchy::TypedSpan& sizes, RowSpan ident,
                                      const hierarchy::TypedSpan& frames, bool narrow, int threads) {
    const auto view = [](const hierarchy::TypedSpan& column) {
        return column.view(hierarchy::ColumnKind::Int64, sizeof(int64_t), 0, column.length());
    };
    const auto xs = view(x), ys = view(y), ss = view(sizes), fs = view(frames);
    auto xx = words(xs), yy = words(ys);
    std::shared_ptr<p8::Buffer> narrow_x, narrow_y;
    if (narrow) {
        try {
            narrow_x = p8::convert(xx, p8::I32, {}, false);
            narrow_y = p8::convert(yy, p8::I32, {}, false);
        } catch (const std::overflow_error&) {
            throw std::overflow_error("frame sizing: coordinate exceeds run width");
        }
        xx = {narrow_x->data(), narrow_x->size, sizeof(int32_t), p8::I32};
        yy = {narrow_y->data(), narrow_y->size, sizeof(int32_t), p8::I32};
    }
    const p8::Column identities{ident.data(), static_cast<int64_t>(ident.size()), sizeof(int64_t), p8::I64};
    auto rows = p8::generated_rows(xx, yy, words(ss), identities, words(fs), threads);
    auto offsets = p8::offsets({rows[2]->data(), rows[2]->size, sizeof(int64_t), p8::I64});
    return {narrow ? pin_generated<int32_t>(std::move(rows[0])) : pin_generated<int64_t>(std::move(rows[0])),
            narrow ? pin_generated<int32_t>(std::move(rows[1])) : pin_generated<int64_t>(std::move(rows[1])),
            pin_generated<int64_t>(std::move(rows[2])), pin_generated<uint32_t>(std::move(rows[3])),
            pin_generated<uint32_t>(std::move(rows[4])), pin_generated<int64_t>(std::move(offsets))};
}

int64_t single_cell(const int64_t* first, size_t n_first, const int64_t* second, size_t n_second,
                    const int64_t* cells, size_t variants, const int64_t* identities,
                    const int64_t* multiplicity, size_t n_cells, int64_t top) {
    if (!n_first || !n_second || first[0] < 0 || static_cast<size_t>(first[0]) >= variants) return -1;
    const int64_t cell = cells[first[0]];
    if (cell < 0 || static_cast<size_t>(cell) >= n_cells || cell == top || multiplicity[cell] != 1) return -1;
    const int64_t identity = identities[cell];
    bool admitted = true;
#pragma omp parallel for schedule(static) reduction(&&:admitted)
    for (size_t row = 0; row < n_first; ++row) admitted = admitted && first[row] == identity;
#pragma omp parallel for schedule(static) reduction(&&:admitted)
    for (size_t row = 0; row < n_second; ++row) admitted = admitted && second[row] == identity;
    return admitted ? cell : -1;
}

bool regular_sizing(const double* angles, const double* magnifications, size_t variants, bool anisotropic) {
    bool regular = true;
    const double period = anisotropic ? 180.0 : 90.0;
#pragma omp parallel for schedule(static) reduction(&&:regular)
    for (size_t row = 0; row < variants; ++row)
        regular = regular && magnifications[row] == 1.0 && std::fmod(angles[row], period) == 0.0;
    return regular;
}

std::unique_ptr<api::EdgeSet> clip(api::EdgeSet& edges, api::PolygonSet& region, const std::string& op) {
    return clip(edges, region, op, nullptr);
}

std::unique_ptr<api::EdgeSet> clip(api::EdgeSet& edges, api::PolygonSet& region, const std::string& op,
                                   api::PolygonSet* material) {
    bridge::EdgeClipKeep keep;
    if (op == "inside_part") keep = bridge::EdgeClipKeep::StrictlyInside;
    else if (op == "outside_part") keep = bridge::EdgeClipKeep::NotStrictlyInside;
    else if (op == "and") keep = bridge::EdgeClipKeep::InsideOrOn;
    else if (op == "not") keep = bridge::EdgeClipKeep::Outside;
    else throw std::invalid_argument("unknown native edge clipping operation");
    if (op == "inside_part" || op == "outside_part") {
        if (material != nullptr) return bridge::clip_edges_to_region(edges, *material, keep, true, &region.get_data());
        auto merged = bridge::merged_exact(region);
        return bridge::clip_edges_to_region(edges, *merged, keep, true, &region.get_data());
    }
    return bridge::clip_edges_to_region(edges, region, keep, true);
}

std::unique_ptr<bridge::PreparedEdgeClip> prepare_clip_ring_cutters(api::EdgeSet& edges,
                                                                    const connectivity::RingSpan& raw,
                                                                    const std::string& op,
                                                                    api::PolygonSet& material, bool outline,
                                                                    bool whole) {
    if (op == "inside_part")
        return bridge::prepare_edge_clip(edges, material, bridge::EdgeClipKeep::StrictlyInside, true, raw, outline,
                                         whole);
    if (op == "outside_part")
        return bridge::prepare_edge_clip(edges, material, bridge::EdgeClipKeep::NotStrictlyInside, true, raw,
                                         outline, whole);
    return nullptr;
}

std::unique_ptr<bridge::PreparedEdgeClip> prepare_clip_held_cutters(api::EdgeSet& edges,
                                                                    const bridge::ClipCutters& cutters,
                                                                    const std::string& op, bool outline) {
    if (op == "inside_part")
        return bridge::prepare_edge_clip_held(edges, cutters, bridge::EdgeClipKeep::StrictlyInside, true, outline);
    if (op == "outside_part")
        return bridge::prepare_edge_clip_held(edges, cutters, bridge::EdgeClipKeep::NotStrictlyInside, true, outline);
    return nullptr;
}

std::unique_ptr<api::EdgeSet> clip_ring_cutters(api::EdgeSet& edges, const connectivity::RingSpan& raw,
                                                const std::string& op, api::PolygonSet& material) {
    if (op == "inside_part")
        return bridge::clip_edges_with_ring_cutters(edges, material, bridge::EdgeClipKeep::StrictlyInside, true, raw);
    if (op == "outside_part")
        return bridge::clip_edges_with_ring_cutters(edges, material, bridge::EdgeClipKeep::NotStrictlyInside, true, raw);
    return nullptr;
}

namespace {
template<class Operation>
std::vector<std::unique_ptr<api::PolygonSet>> map_sources(api::PolygonSet& source,Operation operation) {
    const bridge::PolygonRows rows(source);
    const int64_t n=static_cast<int64_t>(rows.size());
    std::vector<std::unique_ptr<api::PolygonSet>> parts(n);
    std::exception_ptr failure;
#pragma omp parallel for schedule(static)
    for (int64_t row=0; row<n; ++row) {
        try {
            auto polygon=rows.select(&row,1);
            parts[row]=operation(std::move(polygon));
        } catch (...) {
#pragma omp critical(p2_source_error)
            { if (!failure) failure=std::current_exception(); }
        }
    }
    if (failure) std::rethrow_exception(failure);
    return parts;
}
std::unique_ptr<api::PolygonSet> join_parts(std::vector<std::unique_ptr<api::PolygonSet>>& parts,uint32_t key) {
    auto empty=std::make_unique<api::PolygonSet>(key);
    std::vector<api::PolygonSet*> inputs;
    inputs.reserve(parts.size());
    for (const auto& part : parts) if (part) inputs.push_back(part.get());
    return empty->join_many(inputs,true);
}
}
std::unique_ptr<api::PolygonSet> polygons(api::PolygonSet& a, api::PolygonSet& b,
                                        const std::string& op, int64_t lo, int64_t hi) {
    if (hi<lo) {
        if (op=="not_interacting" || op=="not_covering" || op=="not_overlapping") return a.raw();
        return std::make_unique<api::PolygonSet>(a.layer()<<16 | a.datatype());
    }
    // Inputs already carry the language's merged or raw semantics. Keep
    // the API from re-merging an explicitly raw receiver behind its facade.
    auto first=a.raw(), second=b.raw();
    if (op == "in_") return first->in_(*second);
    if (op == "not_in") return first->not_in(*second);
    if (op == "inside") return first->inside(*second);
    if (op == "not_inside") return first->not_inside(*second);
    if (op == "outside") return first->outside(*second);
    if (op == "not_outside") return first->not_outside(*second);
    if (op == "covering") return first->covering(*second, lo, hi);
    if (op == "not_covering") return first->not_covering(*second, lo, hi);
    if (op == "interacting") return first->interacting(*second, lo, hi);
    if (op == "not_interacting") return first->not_interacting(*second, lo, hi);
    if (op == "overlapping") return first->overlapping(*second, lo, hi);
    if (op == "not_overlapping") return first->not_overlapping(*second, lo, hi);
    throw std::invalid_argument("unknown polygon relation");
}
namespace {
std::unique_ptr<api::EdgeSet> edge_identity(api::EdgeSet& a,api::EdgeSet& b,bool negate) {
    std::set<std::array<int32_t,4>> values;
    filtering::detail::stream_each_edge(b,[&](int32_t x,int32_t y,int32_t ex,int32_t ey,size_t) {
        values.insert({x,y,ex,ey});
    });
    std::vector<uint8_t> keep(a.size(),0);
    filtering::detail::stream_each_edge(a,[&](int32_t x,int32_t y,int32_t ex,int32_t ey,size_t row) {
        keep[row]=(values.find({x,y,ex,ey})!=values.end())!=negate;
    });
    return a.select_by_mask(keep);
}
}
std::unique_ptr<api::EdgeSet> edges(api::EdgeSet& a, api::EdgeSet& b,
                                   const std::string& op) {
    if (op == "join") return a.join(b);
    if (op == "in_") return edge_identity(a,b,false);
    if (op == "not_in") return edge_identity(a,b,true);
    if (op == "intersections") return operations::detail::compute_intersections(a,b,true);
    if (op == "and") return bridge::edge_sets_boolean(a, b, bridge::EdgeBooleanKeep::Both);
    if (op == "not") return bridge::edge_sets_boolean(a, b, bridge::EdgeBooleanKeep::FirstOnly);
    if (op == "or") return operations::boolean_edges(a,b,operations::EdgeBooleanOp::Or);
    if (op == "xor") {
        // a - b, then b - a, then their union: the same three operations, in the same order, as the
        // layer boolean composed them one call each
        const auto left = bridge::edge_sets_boolean(a, b, bridge::EdgeBooleanKeep::FirstOnly);
        const auto right = bridge::edge_sets_boolean(b, a, bridge::EdgeBooleanKeep::FirstOnly);
        return operations::boolean_edges(*left, *right, operations::EdgeBooleanOp::Or);
    }
    throw std::invalid_argument("unknown edge operation");
}
namespace {
std::atomic<int64_t> coverage_swept_vertices{0};   // every vertex handed to a counted sweep
std::atomic<int64_t> coverage_largest_sweep{0};    // the most vertices one sweep was handed

// Note one sweep's input for the work counters (W324-style scaling tests).
void note_sweep(const Clipper2Lib::Paths64& paths) {
    int64_t vertices = 0;
    for (const auto& path : paths) vertices += static_cast<int64_t>(path.size());
    coverage_swept_vertices.fetch_add(vertices, std::memory_order_relaxed);
    int64_t seen = coverage_largest_sweep.load(std::memory_order_relaxed);
    while (vertices > seen && !coverage_largest_sweep.compare_exchange_weak(seen, vertices)) {}
}

// The region of coverage >= count of positively wound sources, each winding 0
// or 1, in two Clipper2 sweeps: the sources' union, then the sources plus
// count - 1 REVERSED copies of that union with the positive fill rule (the
// baseline lowered by count - 1 exactly where some source has material, so
// the positive region is coverage >= count). Answer paths: outers positive,
// holes negative.
Clipper2Lib::Paths64 counted_sweep(Clipper2Lib::Paths64 paths, int64_t count) {
    note_sweep(paths);
    Clipper2Lib::Clipper64 cover;
    cover.PreserveCollinear(false);
    cover.AddSubject(paths);
    Clipper2Lib::Paths64 union_paths;
    if (!cover.Execute(Clipper2Lib::ClipType::Union, Clipper2Lib::FillRule::Positive, union_paths))
        throw std::runtime_error("coverage: the union sweep failed");
    for (auto& path : union_paths) std::reverse(path.begin(), path.end());
    paths.reserve(paths.size() + union_paths.size() * static_cast<size_t>(count - 1));
    for (int64_t k = 1; k < count; ++k) paths.insert(paths.end(), union_paths.begin(), union_paths.end());
    Clipper2Lib::Clipper64 sweep;
    sweep.PreserveCollinear(false);
    sweep.AddSubject(paths);
    Clipper2Lib::Paths64 result;
    if (!sweep.Execute(Clipper2Lib::ClipType::Union, Clipper2Lib::FillRule::Positive, result))
        throw std::runtime_error("coverage: the counted sweep failed");
    return result;
}

bool axis_parallel(const Clipper2Lib::Paths64& paths) {
    for (const auto& path : paths)
        for (size_t k = 0; k < path.size(); ++k) {
            const auto& a = path[k];
            const auto& b = path[k + 1 == path.size() ? 0 : k + 1];
            if (a.x != b.x && a.y != b.y) return false;
        }
    return true;
}
}

std::pair<int64_t, int64_t> coverage_work() {
    return {coverage_swept_vertices.load(), coverage_largest_sweep.load()};
}

std::unique_ptr<api::PolygonSet> coverage_at_least(uint32_t layer_key, const int64_t* x, const int64_t* y,
                                                   const int64_t* sizes, size_t rings, int64_t count,
                                                   bool& resolved_self_crossing) {
    // The release before's counted union (python/davinci/compute/union.py at
    // 7e98fa4d: flat_union overlap=N in slabs; per edge piece the windings on
    // each side, coverage `sum over sources of [w != 0] >= N`). Work: one pass
    // over the vertices (each ring copied once and oriented), then the counted
    // sweep -- ONE for a sloped or small layer, else one per vertical band.
    //
    // BANDS BOUND EVERY SWEEP. A sweep is quadratic in the horizontal edges
    // it holds on one scanline: a row of 4,000 abutting pairs on one baseline
    // took 4.2 s against 0.04 s with the same pairs staggered in y. A
    // rectilinear layer is therefore cut into vertical bands of about
    // kBandVertices vertices (each source clipped to the bands its box
    // spans: exact, a rectilinear edge meets a vertical cut at an integer
    // point; a band's counts are the layer's, coverage being local); the
    // bands are swept in parallel and their answers united once by the exact
    // merge, which fuses the seams. A sloped layer keeps one sweep (a cut
    // would round its crossings with the cut lines).
    if (count < 2) throw std::invalid_argument("coverage: a count of at least two is needed");
    std::vector<int64_t> rx, ry, rs, source;
    resolved_self_crossing = bridge::exact_source_coverage(x, y, sizes, rings, rx, ry, rs, source);
    const int64_t* px = resolved_self_crossing ? rx.data() : x;
    const int64_t* py = resolved_self_crossing ? ry.data() : y;
    const int64_t* ps = resolved_self_crossing ? rs.data() : sizes;
    const size_t n = resolved_self_crossing ? rs.size() : rings;
    Clipper2Lib::Paths64 paths;
    paths.reserve(n);
    size_t at = 0, vertices = 0;
    for (size_t r = 0; r < n; ++r) {
        Clipper2Lib::Path64 path;
        path.reserve(static_cast<size_t>(ps[r]));
        for (int64_t k = 0; k < ps[r]; ++k) path.emplace_back(px[at + k], py[at + k]);
        at += static_cast<size_t>(ps[r]);
        if (path.size() < 3) continue;
        if (Clipper2Lib::Area(path) < 0) std::reverse(path.begin(), path.end());   // every source winds +1
        vertices += path.size();
        paths.push_back(std::move(path));
    }
    if (paths.empty()) return std::make_unique<api::PolygonSet>(layer_key);
    constexpr size_t kBandVertices = 2048;
    if (vertices <= kBandVertices || !axis_parallel(paths))
        return bridge::polygon_set_from_merged_paths(layer_key, counted_sweep(std::move(paths), count));
    // the cuts: the box centres at every kBandVertices vertices along x
    const size_t m = paths.size();
    std::vector<Clipper2Lib::Rect64> box(m);
    std::vector<size_t> order(m);
    for (size_t r = 0; r < m; ++r) box[r] = Clipper2Lib::GetBounds(paths[r]);
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return box[a].left + box[a].right < box[b].left + box[b].right; });
    int64_t ylo = INT64_MAX, yhi = INT64_MIN, xlo = INT64_MAX, xhi = INT64_MIN;
    for (const auto& b : box) {
        ylo = std::min(ylo, b.top); yhi = std::max(yhi, b.bottom);
        xlo = std::min(xlo, b.left); xhi = std::max(xhi, b.right);
    }
    std::vector<int64_t> cuts{xlo};
    size_t filled = 0;
    for (size_t k : order) {
        filled += paths[k].size();
        if (filled < kBandVertices) continue;
        const int64_t centre = (box[k].left + box[k].right) / 2;
        if (centre > cuts.back() && centre < xhi) cuts.push_back(centre);
        filled = 0;
    }
    cuts.push_back(xhi);
    const size_t bands = cuts.size() - 1;
    // each source into the bands its box spans (CSR: one count pass, one fill)
    auto band_range = [&](size_t r) {
        const size_t first = static_cast<size_t>(std::upper_bound(cuts.begin(), cuts.end(), box[r].left) - cuts.begin()) - 1;
        const size_t last = static_cast<size_t>(std::lower_bound(cuts.begin(), cuts.end(), box[r].right) - cuts.begin()) - 1;
        return std::make_pair(std::min(first, bands - 1), std::min(std::max(last, first), bands - 1));
    };
    std::vector<size_t> band_start(bands + 1, 0);
    for (size_t r = 0; r < m; ++r) {
        const auto [first, last] = band_range(r);
        for (size_t b = first; b <= last; ++b) ++band_start[b + 1];
    }
    std::partial_sum(band_start.begin(), band_start.end(), band_start.begin());
    std::vector<size_t> member(band_start.back()), fill(band_start.begin(), band_start.end() - 1);
    for (size_t r = 0; r < m; ++r) {
        const auto [first, last] = band_range(r);
        for (size_t b = first; b <= last; ++b) member[fill[b]++] = r;
    }
    std::vector<std::unique_ptr<api::PolygonSet>> parts(bands);
    std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic)
    for (int64_t b = 0; b < static_cast<int64_t>(bands); ++b) {
        try {
            Clipper2Lib::Paths64 local;
            for (size_t k = band_start[b]; k < band_start[b + 1]; ++k) local.push_back(paths[member[k]]);
            const Clipper2Lib::Rect64 window(cuts[b], ylo - 1, cuts[b + 1], yhi + 1);
            Clipper2Lib::Paths64 clipped = Clipper2Lib::RectClip(window, local);
            for (auto& path : clipped)
                if (Clipper2Lib::Area(path) < 0) std::reverse(path.begin(), path.end());
            parts[b] = bridge::polygon_set_from_merged_paths(layer_key, counted_sweep(std::move(clipped), count));
        } catch (...) {
#pragma omp critical(p2_coverage_band_error)
            { if (!failure) failure = std::current_exception(); }
        }
    }
    if (failure) std::rethrow_exception(failure);
    auto joined = join_parts(parts, layer_key);
    return bridge::merged_exact(*joined);
}

std::unique_ptr<api::PolygonSet> merge(api::PolygonSet& a, int64_t count) {
    if (count <= 1) return bridge::merged_exact(a);
    // ONE coverage sweep over the whole layer (coverage_at_least), where the
    // components' strata of per-source booleans were built row by row.
    if (static_cast<uint64_t>(count) > bridge::polygon_count(a))
        return std::make_unique<api::PolygonSet>(a.layer() << 16 | a.datatype());
    bridge::RingStream stream;
    bridge::rings_from_polygon_set(a, stream);
    bool resolved = false;
    auto answer = coverage_at_least(a.layer() << 16 | a.datatype(), stream.x.data(), stream.y.data(),
                                    stream.sizes.data(), stream.sizes.size(), count, resolved);
    auto& data = const_cast<geometry::LayerPolygons&>(answer->get_data());
    data.merge_normalized = data.has_valid_topology();
    return answer;
}

namespace {
// A layer's rings as ONE exported stream with, per ring, its offset and the
// rotation that starts it at its lexicographically smallest cyclic sequence:
// two rings are the same value when their sizes match and their rotated
// sequences agree point for point. Whole-column: one export, one prefix
// scan, one parallel pass for the rotations; no per-ring copy. Memory: the
// stream (16 B a vertex) and 16 B a ring.
struct RingIndex {
    bridge::RingStream s;
    std::vector<size_t> start, rot;
    explicit RingIndex(api::PolygonSet& region) {
        bridge::rings_from_polygon_set(region, s);
        const size_t n = s.sizes.size();
        start.assign(n + 1, 0);
        std::inclusive_scan(s.sizes.begin(), s.sizes.end(), start.begin() + 1, std::plus<>(), size_t{0});
        rot.assign(n, 0);
#pragma omp parallel for schedule(static)
        for (int64_t row = 0; row < int64_t(n); ++row) rot[size_t(row)] = smallest_rotation(size_t(row));
    }
    size_t size(size_t r) const { return start[r + 1] - start[r]; }
    std::pair<int64_t, int64_t> at(size_t r, size_t k) const {
        const size_t i = start[r] + (rot[r] + k) % size(r);
        return {s.x[i], s.y[i]};
    }
    // the rotation of ring r whose sequence is smallest (first of equal ones)
    size_t smallest_rotation(size_t r) const {
        const size_t n = size(r), b = start[r];
        size_t best = 0;
        for (size_t i = 1; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                const auto p = std::make_pair(s.x[b + (i + j) % n], s.y[b + (i + j) % n]);
                const auto q = std::make_pair(s.x[b + (best + j) % n], s.y[b + (best + j) % n]);
                if (p == q) continue;
                if (p < q) best = i;
                break;
            }
        }
        return best;
    }
};
// -1 / 0 / 1: ring a of A against ring b of B, by size, then rotated points.
int compare_rings(const RingIndex& A, size_t a, const RingIndex& B, size_t b) {
    if (A.size(a) != B.size(b)) return A.size(a) < B.size(b) ? -1 : 1;
    for (size_t k = 0; k < A.size(a); ++k) {
        const auto p = A.at(a, k), q = B.at(b, k);
        if (p != q) return p < q ? -1 : 1;
    }
    return 0;
}
}
std::vector<int64_t> identity(api::PolygonSet& a, api::PolygonSet& b, bool negate) {
    // The release before's value match (python/davinci/compute/relate.py at
    // 7e98fa4d, identity_rows ~1915 and its value table above it): the
    // argument's rings sorted once by value, each subject ring looked up by
    // binary search and decided by the exact comparison -- whole columns,
    // no per-ring copy.
    const RingIndex mine(a), theirs(b);
    std::vector<size_t> order(theirs.s.sizes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t p, size_t q) { return compare_rings(theirs, p, theirs, q) < 0; });
    const int64_t n = int64_t(mine.s.sizes.size());
    std::vector<uint8_t> keep(size_t(n), 0);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        const auto it = std::lower_bound(order.begin(), order.end(), size_t(i), [&](size_t q, size_t r) {
            return compare_rings(theirs, q, mine, r) < 0; });
        const bool found = it != order.end() && compare_rings(theirs, *it, mine, size_t(i)) == 0;
        keep[size_t(i)] = found != negate;
    }
    std::vector<int64_t> rows;
    for (int64_t i = 0; i < n; ++i) if (keep[size_t(i)]) rows.push_back(i);
    return rows;
}

std::vector<int64_t> selected_rows(api::PolygonSet& source, api::PolygonSet& subset) {
    // An ordered subset's positions: one forward walk over both ring
    // indexes (Region.rows_of's question, at 7e98fa4d answered by a hull
    // hash; here the full ring is compared, as a raw receiver's duplicate
    // hulls with different holes need), no per-ring copy.
    const RingIndex all(source), selected(subset);
    std::vector<int64_t> rows;
    rows.reserve(selected.s.sizes.size());
    size_t at = 0;
    for (size_t k = 0; k < selected.s.sizes.size(); ++k) {
        while (at < all.s.sizes.size() && compare_rings(all, at, selected, k) != 0) ++at;
        if (at == all.s.sizes.size()) throw std::invalid_argument("selection is not an ordered subset");
        rows.push_back(static_cast<int64_t>(at++));
    }
    return rows;
}

ContributorGroups contributors(api::PolygonSet& source, api::PolygonSet& result) {
    // A merge already supplies both complete polygon columns. Preparing a
    // relation per output polygon rescanned every source and rebuilt its index
    // for every row, making a property-preserving merge quadratic even for
    // disjoint boxes. Keep the same interaction (including touch) semantics
    // through the shared whole-column relation instead.
    // One column out (start + int32 rows), built straight from the
    // relation's lists: no second copy of the groups.
    auto groups = filtering::interacting_polygon_groups(result.get_data(), source.get_data());
    ContributorGroups out;
    out.start.assign(groups.size() + 1, 0);
    for (size_t g = 0; g < groups.size(); ++g)
        out.start[g + 1] = out.start[g] + static_cast<int64_t>(groups[g].size());
    out.rows.resize(static_cast<size_t>(out.start.back()));
#pragma omp parallel for schedule(static)
    for (int64_t g = 0; g < static_cast<int64_t>(groups.size()); ++g) {
        std::copy(groups[g].begin(), groups[g].end(), out.rows.begin() + out.start[g]);
        std::vector<int32_t>().swap(groups[g]);
    }
    return out;
}

std::unique_ptr<api::PolygonSet> merge_with_groups(api::PolygonSet& source, ContributorGroups& groups,
                                                   MergeGroupWork& work) {
    // The release before's merge carried its group table with its rings
    // (python/davinci/_command_bodies/layer.py:488-578 at 1b77c2bf; :604-617
    // at 7e98fa4d) and its callers read the net and the joined properties
    // from it. Here the table is the exact merge's own clusters
    // (bridge::exact_merge_with_clusters): the merge is the KLayout-exact
    // port, so its clusters, not a separate interaction labelling, say which
    // rows went into which polygons.
    bridge::MergeClusters clusters;
    auto merged = bridge::merged_exact_with_clusters(source, clusters);
    const size_t nc = clusters.outputs.size();
    std::vector<int64_t> first(nc + 1, 0);
    for (size_t c = 0; c < nc; ++c) first[c + 1] = first[c] + clusters.outputs[c];
    const auto outputs = static_cast<size_t>(first[nc]);
    work = MergeGroupWork{};
    work.clusters = static_cast<int64_t>(nc);
    // THE SHORTCUT: one polygon, every row bounding area. The rest are
    // walked together.
    // each polygon's row count goes to start[polygon + 1], summed below
    std::vector<int64_t> walk_rows, walk_outputs;
    groups.start.assign(outputs + 1, 0);
    for (size_t c = 0; c < nc; ++c) {
        if (clusters.outputs[c] == 0) continue;
        const int64_t rows = clusters.start[c + 1] - clusters.start[c];
        if (clusters.outputs[c] == 1 && !clusters.degenerate[c]) {
            groups.start[static_cast<size_t>(first[c]) + 1] = rows;
            ++work.shortcut;
            continue;
        }
        ++work.refined;
        work.refined_rows += rows;
        for (int64_t k = clusters.start[c]; k < clusters.start[c + 1]; ++k) walk_rows.push_back(clusters.rows[static_cast<size_t>(k)]);
        for (int64_t o = first[c]; o < first[c + 1]; ++o) walk_outputs.push_back(o);
    }
    std::vector<std::vector<int32_t>> walked;
    if (!walk_outputs.empty()) {
        // a selection keeps the set's own order, so the rows are listed in it
        std::sort(walk_rows.begin(), walk_rows.end());
        auto rows = bridge::select_polygons(source, walk_rows.data(), walk_rows.size());
        auto polygons = bridge::select_polygons(*merged, walk_outputs.data(), walk_outputs.size());
        // the relation names the selection's own rows, which walk_rows lists
        walked = filtering::interacting_polygon_groups(polygons->get_data(), rows->get_data());
        for (size_t j = 0; j < walked.size(); ++j) {
            groups.start[static_cast<size_t>(walk_outputs[j]) + 1] = static_cast<int64_t>(walked[j].size());
        }
    }
    std::partial_sum(groups.start.begin(), groups.start.end(), groups.start.begin());
    groups.rows.resize(static_cast<size_t>(groups.start[outputs]));
    const auto clusters_n = static_cast<int64_t>(nc);
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < clusters_n; ++c) {
        if (clusters.outputs[c] != 1 || clusters.degenerate[c]) continue;
        std::copy(clusters.rows.begin() + clusters.start[c], clusters.rows.begin() + clusters.start[c + 1],
                  groups.rows.begin() + groups.start[first[c]]);
    }
#pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < static_cast<int64_t>(walked.size()); ++j) {
        const auto at = groups.rows.begin() + groups.start[walk_outputs[j]];
        for (size_t k = 0; k < walked[j].size(); ++k) at[k] = static_cast<int32_t>(walk_rows[walked[j][k]]);
        std::sort(at, at + static_cast<int64_t>(walked[j].size()));
    }
    return merged;
}

ContributorGroups component_contributors(api::PolygonSet& source,api::PolygonSet& result) {
    auto hits=contributors(source,result);
    ContributorGroups out;
    const size_t outputs=hits.start.size()-1;
    out.start.assign(outputs+1,0);
    if (outputs==0) return out;
    bridge::RingStream stream;
    bridge::rings_from_polygon_set(source,stream);
    connectivity::RingSpan span;
    span.x=stream.x.data(); span.y=stream.y.data(); span.wide=true;
    span.sizes=stream.sizes.data(); span.rings=stream.sizes.size(); span.vertices=stream.x.size();
    std::vector<int64_t> group(span.rings);
    connectivity::NetComponentStats stats;
    connectivity::net_components({span},{{0,0}},0,group.data(),stats);
    std::vector<int64_t> last(stats.nets,-1);
    for (size_t i=0; i<outputs; ++i)
        for (int64_t k=hits.start[i]; k<hits.start[i+1]; ++k) last[group[hits.rows[k]]]=static_cast<int64_t>(i);
    // The existing count-qualified merge maps a source component to its
    // last output ring. Earlier pieces of that component carry no values.
    for (size_t row=0; row<group.size(); ++row)
        if (last[group[row]]>=0) ++out.start[last[group[row]]+1];
    std::partial_sum(out.start.begin(),out.start.end(),out.start.begin());
    out.rows.resize(static_cast<size_t>(out.start.back()));
    std::vector<int64_t> fill(out.start.begin(),out.start.end()-1);
    for (size_t row=0; row<group.size(); ++row)
        if (last[group[row]]>=0) out.rows[fill[last[group[row]]]++]=static_cast<int32_t>(row);
    return out;
}
std::unique_ptr<api::PolygonSet> sized(api::PolygonSet& source,
                                     int64_t dx, int64_t dy, int32_t mode) {
    int32_t refusal = 0;
    auto result = bridge::sized_exact(source, dx, dy, mode, &refusal);
    if (result || refusal != static_cast<int32_t>(bridge::SizeRefusal::CoordinateRange)) {
        if (!result) throw std::invalid_argument("native sizing requires polygon owners");
        return result;
    }
    result = bridge::sized_exact(source, dx, dy, mode, &refusal, {}, true);
    if (result) return result;
    // Beyond the arithmetic envelope, retain the local-frame admission for
    // compact polygons with large absolute coordinates.
    auto data = source.get_data();
    bool first = true;
    int64_t x0=0, x1=0, y0=0, y1=0;
    for (const auto& path : data.paths) for (const auto& p : path) {
        if (first) { x0=x1=p.x; y0=y1=p.y; first=false; }
        x0=std::min(x0,p.x); x1=std::max(x1,p.x);
        y0=std::min(y0,p.y); y1=std::max(y1,p.y);
    }
    const int64_t ox=x0+(x1-x0)/2, oy=y0+(y1-y0)/2;
    for (auto& path : data.paths) for (auto& p : path) { p.x-=ox; p.y-=oy; }
    api::PolygonSet local(std::move(data));
    result = bridge::sized_exact(local, dx, dy, mode, &refusal, {}, true);
    if (!result && bridge::polygon_count(source)>1) {
        auto parts=map_sources(source,[=](std::unique_ptr<api::PolygonSet> polygon) {
            return sized(*polygon,dx,dy,mode);
        });
        auto combined=join_parts(parts,source.layer()<<16 | source.datatype());
        return bridge::merged_exact(*combined);
    }
    if (!result) throw std::overflow_error("native sizing coordinate span refused");
    auto translated = result->get_data();
    for (auto& path : translated.paths) for (auto& p : path) { p.x+=ox; p.y+=oy; }
    return std::make_unique<api::PolygonSet>(std::move(translated));
}
namespace {
std::atomic<int64_t> raw_sized_frame_answers{0};
std::atomic<int64_t> source_boolean_engine_calls{0};
}
int64_t source_boolean_engine_call_count() { return source_boolean_engine_calls.load(); }
int64_t raw_sized_frame_answer_count() { return raw_sized_frame_answers.load(); }

std::unique_ptr<api::PolygonSet> raw_sized(api::PolygonSet& source,
                                         int64_t dx, int64_t dy, int32_t mode) {
    // The release before's raw sizing (python/davinci/_command_bodies/
    // builders.py at 7e98fa4d, 3440-3500: split_rings(raw=True) keeps every
    // row its own group, one offset over all rings, one union scoped per
    // group) as ONE compiled call: every row is a frame of its own, merged
    // alone, sized and exported, frames ascending -- the rows in order. A
    // sizer refusal (an answer past int32) keeps the per-row form below,
    // which recentres each row.
    const uint32_t key = source.layer() << 16 | source.datatype();
    if (dx == 0 && dy == 0) return source.dup();
    bridge::RingStream rings;
    bridge::rings_from_polygon_set(source, rings);
    std::vector<int64_t> frame(rings.sizes.size());
    std::iota(frame.begin(), frame.end(), 0);
    std::vector<bridge::RingStream> answers;
    std::vector<int64_t> answer_frames;
    if (bridge::sized_rings_per_frame(key, rings.x.data(), rings.y.data(), rings.sizes.data(),
                                      rings.sizes.size(), rings.x.size(), frame.data(), dx, dy, mode,
                                      answers, answer_frames) == 0) {
        raw_sized_frame_answers.fetch_add(1, std::memory_order_relaxed);
        bridge::RingStream out;
        for (auto& answer : answers) {
            out.x.insert(out.x.end(), answer.x.begin(), answer.x.end());
            out.y.insert(out.y.end(), answer.y.begin(), answer.y.end());
            out.sizes.insert(out.sizes.end(), answer.sizes.begin(), answer.sizes.end());
            answer = {};
        }
        return bridge::polygon_set_from_rings(key, out.x.data(), out.y.data(), out.sizes.data(),
                                              out.sizes.size(), false);
    }
    auto parts=map_sources(source,[=](std::unique_ptr<api::PolygonSet> raw) {
        if (dx==0 && dy==0) return raw;
        auto polygon=bridge::merged_exact(*raw);
        return sized(*polygon,dx,dy,mode);
    });
    return join_parts(parts,source.layer()<<16 | source.datatype());
}

std::unique_ptr<api::PolygonSet> raw_holes(api::PolygonSet& source) {
    auto parts=map_sources(source,[](std::unique_ptr<api::PolygonSet> raw) {
        auto polygon=bridge::merged_exact(*raw);
        return bridge::holes_exact(*polygon);
    });
    return join_parts(parts,source.layer()<<16 | source.datatype());
}

namespace {
std::unique_ptr<api::EdgeSet> edge_meet(api::EdgeSet& a,api::EdgeSet& b,
                                      int64_t lo,int64_t hi,bool negate) {
    using namespace filtering::detail;
    std::set<std::array<int32_t,4>> distinct;
    std::vector<uint8_t> unique(b.size(),0);
    stream_each_edge(b,[&](int32_t x,int32_t y,int32_t ex,int32_t ey,size_t row) {
        unique[row]=distinct.insert({x,y,ex,ey}).second;
    });
    auto argument=b.select_by_mask(unique);
    EdgeSpatialIndex index;
    index.build(*argument,true);
    std::vector<Segment64> subject;
    stream_each_edge(a,[&](int32_t x,int32_t y,int32_t ex,int32_t ey,size_t) {
        subject.push_back({x,y,ex,ey});
    });
    std::vector<uint8_t> keep(subject.size(),0);
    const int64_t n=subject.size();
#pragma omp parallel
    {
        SeenEpoch seen;
        seen.reset_size(index.segments.size());
        std::vector<int32_t> candidates;
#pragma omp for schedule(static)
        for (int64_t row=0; row<n; ++row) {
            const auto& p=subject[row];
            collect_edge_candidates(index,segment_bbox(p),seen,candidates);
            int64_t count=0;
            for (int32_t candidate : candidates) {
                const auto& q=index.segments[candidate];
                count+=edges_share_any_point_i64(p.ax,p.ay,p.bx,p.by,q.ax,q.ay,q.bx,q.by);
            }
            keep[row]=((count>=lo && count<=hi)!=negate);
        }
    }
    return a.select_by_mask(keep);
}
}
std::unique_ptr<api::PolygonSet> polygon_edge_relation(api::PolygonSet& a,api::EdgeSet& b,
                                                       const std::string& op,int64_t lo,int64_t hi) {
    if (hi<lo) {
        if (op=="not_interacting") return a.raw();
        return std::make_unique<api::PolygonSet>(a.layer()<<16 | a.datatype());
    }
    auto input=a.raw();
    if (op=="interacting") return input->interacting(b,lo,hi);
    if (op=="not_interacting") return input->not_interacting(b,lo,hi);
    throw std::invalid_argument("edge argument requires an interaction relation");
}
std::unique_ptr<api::EdgeSet> edge_relation(api::EdgeSet& a, api::EdgeSet& b,
                                          const std::string& op, int64_t lo, int64_t hi) {
    if (op == "inside") return a.inside(b);
    if (op == "not_inside") return a.not_inside(b);
    if (op == "outside") return a.outside(b);
    if (op == "not_outside") return a.not_outside(b);
    if (op == "interacting") return edge_meet(a,b,lo,hi,false);
    if (op == "not_interacting") return edge_meet(a,b,lo,hi,true);
    throw std::invalid_argument("relation is unavailable for edges");
}
std::unique_ptr<api::EdgeSet> edge_relation(api::EdgeSet& a, api::PolygonSet& b,
                                          const std::string& op, int64_t lo, int64_t hi) {
    if (hi<lo) return a.select_by_mask(std::vector<uint8_t>(a.size(),op=="not_interacting"));
    if (op == "inside") return a.inside(b);
    if (op == "not_inside") return a.not_inside(b);
    if (op == "outside") return a.outside(b);
    if (op == "not_outside") return a.not_outside(b);
    if (op == "interacting") return a.interacting(b, lo, hi);
    if (op == "not_interacting") return a.not_interacting(b, lo, hi);
    throw std::invalid_argument("relation is unavailable for edges");
}
std::vector<int64_t> edge_windows(api::EdgeSet& edges) {
    // The rows Edges.rows() reads (edges_from_edge_set, the product's
    // direction), each as its closed box x0 y0 x1 y1 -- p8::edge_windows'
    // min/max of the endpoints -- widened to int64, row for row.
    std::vector<int32_t> rows;
    bridge::edges_from_edge_set(edges, true, rows);
    std::vector<int64_t> out(rows.size());
    const int64_t n = static_cast<int64_t>(rows.size() / 4);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        const int32_t* e = rows.data() + 4 * i;
        int64_t* w = out.data() + 4 * i;
        w[0] = std::min(e[0], e[2]);
        w[1] = std::min(e[1], e[3]);
        w[2] = std::max(e[0], e[2]);
        w[3] = std::max(e[1], e[3]);
    }
    return out;
}
std::unique_ptr<api::PolygonSet> source_boolean(api::PolygonSet& a, api::PolygonSet& b,
                                               const std::string& op, bool swap_and) {
    // A boolean with a raw or reference side. Its ANSWER is KLayout deep's:
    // measured with klayout.db (deep and flat, raw and merged semantics,
    // overlapping raw subject rows), the boolean of the two operands' unions,
    // pieces merged -- raw semantics change no boolean output. Its ALGORITHM
    // is the release before's per-component form (python/davinci/hier/
    // clip.py at 7e98fa4d: _answer 1003-1044 -- box pairs, the rectangle
    // sweep and the winding union scoped per connected component of subjects
    // and intruders, `_fallback` 908-961): the operands merged once, then ONE
    // exact clustered boolean (bridge/exact.hpp: the box clusters are those
    // components, each swept once, a rectilinear cluster by spans), the
    // flat booleans' own kernels -- the merged boolean's pieces
    // (boolean_exact_split), or, where a sloped edge is drawn, the
    // original-contour sweep of the groups that hold one
    // (boolean_contour_split), so no crossing is rounded twice.
    // An empty operand: klayout.db hands the other operand back AS DRAWN (its
    // rows unmerged) -- `a - empty`, `a | empty`, `a ^ empty` are a's rows,
    // `a & empty` and `empty - a` nothing. An xor is the merged xor (the
    // overlap a hole of one polygon), not its two halves side by side.
    (void)swap_and;
    const int32_t code = op == "and" ? 1 : op == "not" ? 2 : op == "or" ? 3 : op == "xor" ? 4 : 0;
    if (code == 0) throw std::invalid_argument("unknown source boolean");
    const uint32_t key = a.layer() << 16 | a.datatype();
    if (bridge::polygon_count(a) == 0)
        return code <= 2 ? std::make_unique<api::PolygonSet>(key) : b.dup();
    if (bridge::polygon_count(b) == 0)
        return code == 1 ? std::make_unique<api::PolygonSet>(key) : a.dup();
    // three whole-layer engine calls whatever the row count (counted for scaling tests)
    source_boolean_engine_calls.fetch_add(3, std::memory_order_relaxed);
    auto mine = bridge::merged_exact(a), theirs = bridge::merged_exact(b);
    if (code == 4) {
        source_boolean_engine_calls.fetch_add(1, std::memory_order_relaxed);
        auto halves = bridge::boolean_exact(*mine, *theirs, code);
        return bridge::merged_exact(*halves);
    }
    if (bridge::has_sloped_edge(a) || bridge::has_sloped_edge(b))
        return std::move(bridge::boolean_contour_split(a, b, *mine, *theirs, code).first);
    return std::move(bridge::boolean_exact_split(*mine, *theirs, code).first);
}
std::pair<std::unique_ptr<api::PolygonSet>, std::unique_ptr<api::PolygonSet>>
source_andnot(api::PolygonSet& a, api::PolygonSet& b) {
    // source_boolean's "and" then its "not", answer for answer, from ONE merge of
    // each operand: the boolean kernels read the merged operands and leave them
    // as they were, so the second boolean needs no second merge of either side.
    const uint32_t key = a.layer() << 16 | a.datatype();
    if (bridge::polygon_count(a) == 0)
        return {std::make_unique<api::PolygonSet>(key), std::make_unique<api::PolygonSet>(key)};
    if (bridge::polygon_count(b) == 0)
        return {std::make_unique<api::PolygonSet>(key), a.dup()};
    // four whole-layer engine calls whatever the row count (counted for scaling tests)
    source_boolean_engine_calls.fetch_add(4, std::memory_order_relaxed);
    auto mine = bridge::merged_exact(a), theirs = bridge::merged_exact(b);
    if (bridge::has_sloped_edge(a) || bridge::has_sloped_edge(b)) {
        auto inside = std::move(bridge::boolean_contour_split(a, b, *mine, *theirs, 1).first);
        return {std::move(inside), std::move(bridge::boolean_contour_split(a, b, *mine, *theirs, 2).first)};
    }
    auto inside = std::move(bridge::boolean_exact_split(*mine, *theirs, 1).first);
    return {std::move(inside), std::move(bridge::boolean_exact_split(*mine, *theirs, 2).first)};
}
}
