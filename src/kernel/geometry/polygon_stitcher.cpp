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

#include "geometry/polygon_stitcher.hpp"
#include <vector>
#include <algorithm>
#include <unordered_map>

namespace davinci::geometry {
    static constexpr double kSeamDistTolSq = 4.0;
    static constexpr double kBridgeKeepDistTolSq = 0.20;
    static constexpr int64_t kBridgeMinEdgeLen = 20;

    static inline int64_t cheby_len(
        const Clipper2Lib::Point64& a,
        const Clipper2Lib::Point64& b) {
        return std::max(std::llabs(a.x - b.x), std::llabs(a.y - b.y));
    }

    static inline bool is_orthogonal_edge(
        const Clipper2Lib::Point64& a,
        const Clipper2Lib::Point64& b) {
        return a.x == b.x || a.y == b.y;
    }

    static inline bool is_redundant_turn(
        const Clipper2Lib::Point64& a,
        const Clipper2Lib::Point64& b,
        const Clipper2Lib::Point64& c,
        const std::unordered_map<int64_t, uint32_t>& y_freq) {
        if (a == b || b == c || a == c) return true;

        if (Clipper2Lib::IsCollinear(a, b, c)) {
            return true;
        }

        // Only apply the near-collinear seam cleanup heuristic to
        // orthogonal edges. Curved and slanted geometry often crosses tile
        // seams with many short segments, and collapsing those vertices
        // changes the intended polygonization.
        if (!is_orthogonal_edge(a, b) || !is_orthogonal_edge(b, c)) {
            return false;
        }
        // Preserve genuine 90-degree corners where orthogonal direction
        // changes (horizontal→vertical or vertical→horizontal).  Seam
        // artifacts lie on edges that continue in the same direction;
        // real geometry turns perpendicular.
        const bool ab_horizontal = (a.y == b.y);
        const bool bc_horizontal = (b.y == c.y);
        if (ab_horizontal != bc_horizontal) {
            return false;   // perpendicular turn → real corner, keep it
        }

        const double dist = Clipper2Lib::PerpendicDistFromLineSqrd(b, a, c);
        if (dist > kSeamDistTolSq) return false;

        // Preserve likely hole-bridge split points: non-micro adjacent edges
        // and a scanline shared by multiple vertices in this stitched component.
        const int64_t e1 = cheby_len(a, b);
        const int64_t e2 = cheby_len(b, c);
        auto it = y_freq.find(b.y);
        const bool shared_scanline = (it != y_freq.end() && it->second > 1u);
        if (e1 >= kBridgeMinEdgeLen &&
            e2 >= kBridgeMinEdgeLen &&
            shared_scanline &&
            dist <= kBridgeKeepDistTolSq) {
            return false;
        }
        return true;
    }


    struct OrthoSegment {
        int64_t coord;
        int64_t start, end;
        int8_t dir;
    };

    struct SweepEvent {
        int64_t pos;
        int delta;
        bool operator<(const SweepEvent& other) const { return pos < other.pos; }
    };

    struct GraphEdge {
        Clipper2Lib::Point64 u, v;
        bool operator<(const GraphEdge& other) const {
            if (u.x != other.u.x) return u.x < other.u.x;
            if (u.y != other.u.y) return u.y < other.u.y;
            if (v.x != other.v.x) return v.x < other.v.x;
            return v.y < other.v.y;
        }
    };

    class FastIntervalStitcher {
    public:
        static std::vector<Clipper2Lib::Path64> execute(const std::vector<Clipper2Lib::Path64>& inputs) {
            
            // Classify edges with a counting pass and a prefix sum, then write
            // straight into the final arrays. Collecting into per-thread
            // vectors first and concatenating afterwards keeps both the
            // per-thread and the aggregate copy of every edge alive at the
            // same time, which doubles the peak for this stage.
            //
            // Offsets are per input path rather than per thread, so the layout
            // does not depend on how work is scheduled. That is safe because
            // every comparator below is a total order over the value, making
            // the sorted result independent of the pre-sort arrangement.
            const int64_t path_count = static_cast<int64_t>(inputs.size());
            std::vector<size_t> v_off(inputs.size() + 1U, 0U);
            std::vector<size_t> h_off(inputs.size() + 1U, 0U);
            std::vector<size_t> s_off(inputs.size() + 1U, 0U);

            #pragma omp parallel for schedule(dynamic)
            for(int64_t i=0; i<path_count; ++i) {
                const auto& path = inputs[static_cast<size_t>(i)];
                const size_t len = path.size();
                if(len < 3) continue;
                size_t nv=0, nh=0, ns=0;
                for(size_t k=0; k<len; ++k) {
                    const auto& p1 = path[k];
                    const auto& p2 = path[(k+1)%len];
                    if (p1.x == p2.x) ++nv;
                    else if (p1.y == p2.y) ++nh;
                    else ++ns;
                }
                v_off[static_cast<size_t>(i)+1U] = nv;
                h_off[static_cast<size_t>(i)+1U] = nh;
                s_off[static_cast<size_t>(i)+1U] = ns;
            }

            for(size_t i=0; i<inputs.size(); ++i) {
                v_off[i+1U] += v_off[i];
                h_off[i+1U] += h_off[i];
                s_off[i+1U] += s_off[i];
            }

            std::vector<OrthoSegment> v_segs(v_off[inputs.size()]);
            std::vector<OrthoSegment> h_segs(h_off[inputs.size()]);
            std::vector<GraphEdge> slants(s_off[inputs.size()]);

            #pragma omp parallel for schedule(dynamic)
            for(int64_t i=0; i<path_count; ++i) {
                const auto& path = inputs[static_cast<size_t>(i)];
                const size_t len = path.size();
                if(len < 3) continue;
                size_t vi = v_off[static_cast<size_t>(i)];
                size_t hi = h_off[static_cast<size_t>(i)];
                size_t si = s_off[static_cast<size_t>(i)];
                for(size_t k=0; k<len; ++k) {
                    const auto& p1 = path[k];
                    const auto& p2 = path[(k+1)%len];

                    if (p1.x == p2.x) { // Vertical
                        int8_t dir = (p2.y > p1.y) ? 1 : -1;
                        v_segs[vi++] = {p1.x, std::min(p1.y, p2.y), std::max(p1.y, p2.y), dir};
                    }
                    else if (p1.y == p2.y) { // Horizontal
                        int8_t dir = (p2.x > p1.x) ? 1 : -1;
                        h_segs[hi++] = {p1.y, std::min(p1.x, p2.x), std::max(p1.x, p2.x), dir};
                    }
                    else { // Slanted
                        slants[si++] = {p1, p2};
                    }
                }
            }

            std::vector<size_t>().swap(v_off);
            std::vector<size_t>().swap(h_off);
            std::vector<size_t>().swap(s_off);

            std::vector<GraphEdge> valid_edges;
            std::unordered_map<int64_t, uint32_t> y_freq;
            y_freq.reserve(inputs.size() * 8);
            for (const auto& path : inputs) {
                for (const auto& pt : path) {
                    ++y_freq[pt.y];
                }
            }

            auto process_ortho = [&](std::vector<OrthoSegment>& segs, bool is_vertical) {
                if (segs.empty()) return;

                // The comparator must be a total order over the value: two
                // segments sharing (coord, start) but differing in end or dir
                // would otherwise be interchangeable, so any future parallel
                // or unstable sort could permute them and change tracing.
                std::sort(segs.begin(), segs.end(),
                    [](const OrthoSegment& a, const OrthoSegment& b){
                        if(a.coord != b.coord) return a.coord < b.coord;
                        if(a.start != b.start) return a.start < b.start;
                        if(a.end != b.end) return a.end < b.end;
                        return a.dir < b.dir;
                    });

                std::vector<size_t> group_starts; 
                group_starts.push_back(0);
                for(size_t i=1; i<segs.size(); ++i) {
                    if(segs[i].coord != segs[i-1].coord) group_starts.push_back(i);
                }
                group_starts.push_back(segs.size());

                const size_t group_count = group_starts.size() - 1;
                const size_t output_base = valid_edges.size();
                // A coordinate group contains N directed intervals. Its
                // non-zero winding union has at most N disjoint intervals, so
                // the input group is also an exact upper bound for its output.
                // Give every group a disjoint slice of one shared tail instead
                // of building local, per-thread, and final copies.
                valid_edges.resize(output_base + segs.size());
                std::vector<size_t> group_counts(group_count, 0);

                #pragma omp parallel for schedule(dynamic)
                for(size_t k=0; k<group_count; ++k) {
                    size_t start = group_starts[k];
                    size_t end = group_starts[k+1];
                    int64_t coord = segs[start].coord;
                    GraphEdge* group_edges =
                        valid_edges.data() + output_base + start;
                    size_t group_edge_count = 0;

                    auto emit_edge = [&](int64_t edge_start,
                                         int64_t edge_end,
                                         int dir) {
                        GraphEdge& edge = group_edges[group_edge_count++];
                        if (is_vertical) {
                            if (dir > 0) {
                                edge = {{coord, edge_start}, {coord, edge_end}};
                            } else {
                                edge = {{coord, edge_end}, {coord, edge_start}};
                            }
                        } else {
                            if (dir > 0) {
                                edge = {{edge_start, coord}, {edge_end, coord}};
                            } else {
                                edge = {{edge_end, coord}, {edge_start, coord}};
                            }
                        }
                    };

                    std::vector<SweepEvent> events;
                    events.reserve((end - start) * 2);
                    for(size_t i=start; i<end; ++i) {
                        events.push_back({segs[i].start, segs[i].dir});
                        events.push_back({segs[i].end, -segs[i].dir});
                    }
                    std::sort(events.begin(), events.end());

                    struct ActiveSeg { int64_t start, end; int dir; };
                    std::vector<ActiveSeg> active_layers;

                    int w = 0;
                    for(size_t i=0; i<events.size()-1; ++i) {
                        w += events[i].delta;
                        int64_t p1 = events[i].pos;
                        int64_t p2 = events[i+1].pos;
                        
                        if (p2 <= p1) continue;
                        int count = (w != 0) ? 1 : 0;
                        int dir = (w > 0) ? 1 : -1;

                        if (active_layers.size() < static_cast<size_t>(count)) {
                            active_layers.resize(count, {0,0,0});
                        }

                        for(int c=0; c<count; ++c) {
                            if(active_layers[c].dir == dir && active_layers[c].end == p1) {
                                active_layers[c].end = p2; 
                            } else {
                                if(active_layers[c].dir != 0) {
                                    emit_edge(active_layers[c].start,
                                              active_layers[c].end,
                                              active_layers[c].dir);
                                }
                                active_layers[c] = {p1, p2, dir};
                            }
                        }
                        
                        for(size_t c=count; c<active_layers.size(); ++c) {
                            if(active_layers[c].dir != 0) {
                                emit_edge(active_layers[c].start,
                                          active_layers[c].end,
                                          active_layers[c].dir);
                                active_layers[c] = {0,0,0};
                            }
                        }
                    }
                    
                    for(const auto& seg : active_layers) {
                        if(seg.dir != 0) {
                            emit_edge(seg.start, seg.end, seg.dir);
                        }
                    }

                    group_counts[k] = group_edge_count;
                }

                // Compact the per-group slices in coordinate order. For every
                // group, the destination is no later than its source because
                // each preceding output count is bounded by its input count.
                // A forward move is therefore safe even when the ranges
                // overlap.
                size_t compact_pos = output_base;
                for (size_t k = 0; k < group_count; ++k) {
                    const size_t source_pos = output_base + group_starts[k];
                    const size_t count = group_counts[k];
                    if (compact_pos != source_pos) {
                        for (size_t i = 0; i < count; ++i) {
                            valid_edges[compact_pos + i] =
                                std::move(valid_edges[source_pos + i]);
                        }
                    }
                    compact_pos += count;
                }
                valid_edges.resize(compact_pos);
            };

            process_ortho(v_segs, true);
            process_ortho(h_segs, false);

            struct CanonSlant { Clipper2Lib::Point64 u, v; int dir; 
                bool operator<(const CanonSlant& o) const {
                    if(u.x != o.u.x) return u.x < o.u.x; 
                    if(u.y != o.u.y) return u.y < o.u.y;
                    if(v.x != o.v.x) return v.x < o.v.x; 
                    if(v.y != o.v.y) return v.y < o.v.y;
                    return dir < o.dir;
                }
            };
            std::vector<CanonSlant> c_slants;
            c_slants.reserve(slants.size());
            for(const auto& e : slants) {
                if (e.u.x < e.v.x || (e.u.x == e.v.x && e.u.y < e.v.y)) c_slants.push_back({e.u, e.v, 1});
                else c_slants.push_back({e.v, e.u, -1});
            }
            std::sort(c_slants.begin(), c_slants.end());

            for(size_t i=0; i<c_slants.size(); ) {
                size_t j = i + 1;
                int balance = c_slants[i].dir;
                while(j < c_slants.size() && 
                      c_slants[j].u.x == c_slants[i].u.x && c_slants[j].u.y == c_slants[i].u.y &&
                      c_slants[j].v.x == c_slants[i].v.x && c_slants[j].v.y == c_slants[i].v.y) {
                    balance += c_slants[j].dir;
                    j++;
                }
                if(balance != 0) {
                    if(balance > 0) valid_edges.push_back({c_slants[i].u, c_slants[i].v});
                    else            valid_edges.push_back({c_slants[i].v, c_slants[i].u});
                }
                i = j;
            }

            std::sort(valid_edges.begin(), valid_edges.end());

            std::vector<Clipper2Lib::Path64> result;
            std::vector<bool> visited(valid_edges.size(), false);

            for (size_t i = 0; i < valid_edges.size(); ++i) {
                if (visited[i]) continue;

                Clipper2Lib::Path64 poly;
                size_t curr_idx = i;
                
                while (true) {
                    visited[curr_idx] = true;
                    if (!poly.empty()) {
                        const auto& last = poly.back();
                        const auto& curr = valid_edges[curr_idx].u;
                        const auto& next = valid_edges[curr_idx].v;
                        
                        if (is_redundant_turn(last, curr, next, y_freq)) {
                        } else {
                            poly.push_back(curr);
                        }
                    } else {
                        poly.push_back(valid_edges[curr_idx].u);
                    }
                    
                    Clipper2Lib::Point64 next_pt = valid_edges[curr_idx].v;
                    auto it = std::lower_bound(
                        valid_edges.begin(),
                        valid_edges.end(),
                        next_pt,
                        [](const GraphEdge& edge, const Clipper2Lib::Point64& p) {
                            if (edge.u.x != p.x) return edge.u.x < p.x;
                            return edge.u.y < p.y;
                        }
                    );
                    
                    size_t next_idx = (size_t)-1;
                    for (; it != valid_edges.end(); ++it) {
                        if (it->u.x != next_pt.x || it->u.y != next_pt.y) break;
                        size_t idx = std::distance(valid_edges.begin(), it);
                        if (!visited[idx]) { next_idx = idx; break; }
                    }

                    if (next_idx == (size_t)-1) break;
                    curr_idx = next_idx;
                }
                
                if (poly.size() > 2) {
                    const auto& last = poly.back();
                    const auto& first = poly[0];
                    const auto& second = poly[1];
                    if (is_redundant_turn(last, first, second, y_freq)) {
                        poly.erase(poly.begin());
                    }
                }

                if (poly.size() > 2) result.push_back(std::move(poly));
            }

            return result;
        }
    };

    std::vector<Clipper2Lib::Path64> PolygonStitcher::stitch(const std::vector<Clipper2Lib::Path64>& fragments) {
        return FastIntervalStitcher::execute(fragments);
    }
}
