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

#include "bridge/exact_detail.hpp"

namespace davinci::bridge {

using namespace exact_detail;

// Forward the borrowed cancellation token into exact task execution.
geometry::LayerPolygons exact_boolean(const geometry::LayerPolygons& a,
                                      const geometry::LayerPolygons* b,
                                      ExactOp op, uint32_t layer_key, Cancellation cancel) {
    return exact_boolean_split(a, b, op, layer_key, nullptr, nullptr, nullptr, cancel);
}

// Whether any path of `set` has a sloped edge (exact.hpp). O(vertices).
bool exact_has_sloped_edge(const geometry::LayerPolygons& set) {
    return any_sloped_edge(set.paths);
}

// The four operands' items in one list (rows of A, rows of B, merged A,
// merged B, in that order), grouped by touching boxes (cluster_of); a
// group is sloped when one of its ROW items has a sloped edge (the merged
// polygons only repeat the rows' boundary). Each item's position within
// its operand is its polygon position (add_items numbers a set's polygons
// in hull order, as select_polygons reads them). See exact.hpp.
ContourGroups exact_contour_groups(const geometry::LayerPolygons& a_rows, const geometry::LayerPolygons& b_rows,
                                   const geometry::LayerPolygons& a_merged, const geometry::LayerPolygons& b_merged,
                                   Cancellation cancel) {
    std::vector<Item> items;
    const geometry::LayerPolygons* sets[4] = {&a_rows, &b_rows, &a_merged, &b_merged};
    size_t first[5] = {0, 0, 0, 0, 0};
    for (int s = 0; s < 4; ++s) {
        add_items(*sets[s], s % 2 == 1, items, nullptr, cancel);
        first[s + 1] = items.size();
    }
    const std::vector<int32_t> root = cluster_of(items, cancel);
    // ONE PASS OVER THE ROWS' VERTICES: whether each row item is sloped.
    std::vector<uint8_t> sloped_row(first[2], 0);
#pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < static_cast<int64_t>(first[2]); ++k) {
        const geometry::LayerPolygons& set = *sets[static_cast<size_t>(k) < first[1] ? 0 : 1];
        for (int32_t p : items[k].paths) {
            if (has_sloped_edge(set.paths[p])) {
                sloped_row[k] = 1;
                break;
            }
        }
    }
    cancel.checkpoint();
    // A scatter of the row flags onto their groups' roots.
    std::vector<uint8_t> sloped_group(items.size(), 0);
    for (size_t k = 0; k < first[2]; ++k) {
        if (sloped_row[k]) sloped_group[root[k]] = 1;
    }
    ContourGroups out;
    std::vector<int64_t>* lists[4] = {&out.a_rows, &out.b_rows, &out.a_merged, &out.b_merged};
    for (int s = 0; s < 4; ++s) {
        const bool want_sloped = s < 2;
        for (size_t k = first[s]; k < first[s + 1]; ++k) {
            if ((sloped_group[root[k]] != 0) == want_sloped) {
                lists[s]->push_back(static_cast<int64_t>(k - first[s]));
            }
        }
    }
    return out;
}

// Five item lists (merged A, merged B, rows of A, rows of B, the answer),
// one box grouping; each group's rank is its first merged item's position;
// the answer's polygons stably sorted by their groups' ranks. See exact.hpp.
std::vector<int64_t> exact_contour_order(const geometry::LayerPolygons& a_rows, const geometry::LayerPolygons& b_rows,
                                         const geometry::LayerPolygons& a_merged,
                                         const geometry::LayerPolygons& b_merged,
                                         const geometry::LayerPolygons& answer, Cancellation cancel) {
    std::vector<Item> items;
    const geometry::LayerPolygons* sets[5] = {&a_merged, &b_merged, &a_rows, &b_rows, &answer};
    size_t first[6] = {0, 0, 0, 0, 0, 0};
    for (int s = 0; s < 5; ++s) {
        add_items(*sets[s], s % 2 == 1, items, nullptr, cancel);
        first[s + 1] = items.size();
    }
    const std::vector<int32_t> root = cluster_of(items, cancel);
    std::vector<int64_t> rank(items.size(), std::numeric_limits<int64_t>::max());
    for (size_t k = first[0]; k < first[2]; ++k) {
        rank[root[k]] = std::min(rank[root[k]], static_cast<int64_t>(k));
    }
    std::vector<int64_t> order(first[5] - first[4]);
    std::iota(order.begin(), order.end(), int64_t{0});
    std::stable_sort(order.begin(), order.end(), [&](int64_t p, int64_t q) {
        return rank[root[first[4] + p]] < rank[root[first[4] + q]];
    });
    return order;
}

// Original contours are swept once per connected group. This entry is
// separate from the merged-operand API: a merge-normalized flag alone does
// not describe the caller's source-row or ordering contract.
geometry::LayerPolygons exact_boolean_original_split(const geometry::LayerPolygons& a,
                                            const geometry::LayerPolygons* b,
                                            ExactOp op, uint32_t layer_key,
                                            geometry::LayerPolygons* merged_view,
                                            bool* view_differs, Cancellation cancel) {
    cancel.checkpoint();
    if (!b || is_merge(op)) throw std::invalid_argument("original boolean needs two operands");
    if (!any_sloped_edge(a.paths) && !any_sloped_edge(b->paths)) {
        // Axis-aligned crossings are integral: merging cannot lose their
        // history. Keep the established merged boundary representation,
        // including the removal of redundant point-touch vertices.
        auto first = exact_boolean(a, nullptr, ExactOp::Merge, layer_key, cancel);
        auto second = exact_boolean(*b, nullptr, ExactOp::Merge, layer_key, cancel);
        return exact_boolean_split(first, &second, op, layer_key, merged_view,
                                   view_differs, nullptr, cancel);
    }
    if (view_differs) *view_differs = false;
    const bool want_view = merged_view != nullptr;
    // Piece sorting, identical-row removal and per-receiver tasks require
    // disjoint polygons within each operand. Original contours may overlap:
    // sweep them together so their crossings are rounded only once.
    std::vector<Item> items;
    add_items(a, false, items, nullptr, cancel);
    add_items(*b, true, items, nullptr, cancel);
    const auto roots = cluster_of(items, cancel);
    std::map<int32_t, size_t> positions;
    std::vector<Task> tasks;
    for (size_t k = 0; k < items.size(); ++k) {
        auto [at, inserted] = positions.emplace(roots[k], tasks.size());
        if (inserted) tasks.emplace_back();
        auto& task = tasks[at->second];
        (items[k].from_b ? task.b : task.a).push_back(static_cast<int32_t>(k));
    }
    std::vector<geometry::LayerPolygons> parts(tasks.size());
    std::vector<std::unique_ptr<geometry::LayerPolygons>> views(want_view ? tasks.size() : 0);
    const Inputs input{a, b, items, op};
    MergeFailure failure;
    bool differs = false;
#pragma omp parallel for schedule(static) reduction(||:differs)
    for (int64_t k = 0; k < static_cast<int64_t>(tasks.size()); ++k) {
        try {
            parts[k].layer_key = layer_key;
            differs = run_task(input, tasks[k], parts[k], want_view ? &views[k] : nullptr, true) || differs;
            if (tasks[k].a.empty() || tasks[k].b.empty())
                parts[k] = exact_boolean(parts[k], nullptr, ExactOp::Merge, layer_key, cancel);
        } catch (...) { failure.capture(k); }
    }
    failure.rethrow();
    if (view_differs) *view_differs = differs;
    if (want_view && differs) *merged_view = assemble(parts, &views, layer_key, true, cancel);
    return assemble(parts, nullptr, layer_key, false, cancel);
}

namespace exact_detail {

namespace {

// Check setup and task boundaries; exceptions unwind only after workers join.
std::atomic<bool> merge_passthrough_enabled{true};
std::atomic<uint64_t> merge_passthrough_merges{0};
std::atomic<uint64_t> merge_passthrough_rows{0};

// THE LONE RECTANGLES OF A MERGE PASS THROUGH, as the release before's
// singletons did (python/davinci/compute/union.py:1884-1960 at 7e98fa4d,
// _split_groups / _carry_through; _command_bodies/layer.py:503-535 at
// 1b77c2bf): a polygon of one path that is a positive axis-aligned
// rectangle (is_rectangle, run_task's own test) and whose closed box meets
// no other path's closed box is a cluster of its own (cluster_of chains closed boxes
// that touch), which run_task answers by copying it (copy_item) -- after it
// has a task and a part, a few hundred bytes each. Taken out of `members`
// here, it gets neither: flagged Inside in `sorted`, interleave_sorted copies
// it back at its own path index, which is the place its cluster held
// (clusters come in path order of first appearance), so the answer is the
// same, path for path. A duplicate, a corner contact or an abutment shares
// a cluster and takes the full path; so does a polygon with a hole (an item
// of several paths) and anything that is not a positive rectangle (Clipper2
// writes those in its own form). The clusters are the merge's own, so the
// test adds no index: one look at each cluster. The rows `absorbed` dropped
// inside another row go along as Outside, answered by nothing; a row that
// holds one (`holder`, kept only when the clusters are handed back) stays in
// its cluster, which the dropped row's group joins. `sorted` is left alone
// when nothing passes. Memory: 1 B per cluster and per path.
void pass_lone_rectangles(const geometry::LayerPolygons& a, const geometry::LayerPolygons* b,
                          const std::vector<Item>& items, const std::vector<uint8_t>& absorbed,
                          const std::vector<int32_t>& holder, std::vector<std::vector<int32_t>>& members,
                          std::vector<uint8_t>& sorted, Cancellation cancel) {
    const Inputs in{a, b, items, ExactOp::Merge};
    std::vector<uint8_t> holds;
    for (size_t r = 0; r < holder.size(); ++r) {
        if (holder[r] < 0) continue;
        if (holds.empty()) holds.assign(a.paths.size(), 0);
        holds[static_cast<size_t>(holder[r])] = 1;
    }
    const auto clusters = static_cast<int64_t>(members.size());
    std::vector<uint8_t> lone(members.size(), 0);
    size_t passed = 0;
#pragma omp parallel for schedule(static) reduction(+ : passed) if (clusters > 16384)
    for (int64_t c = 0; c < clusters; ++c) {
        const auto& m = members[static_cast<size_t>(c)];
        if (m.size() != 1) continue;
        const Item& it = items[static_cast<size_t>(m[0])];
        if (!it.from_b && (holds.empty() || !holds[static_cast<size_t>(it.paths[0])]) && is_rectangle(in, it)) {
            lone[static_cast<size_t>(c)] = 1;
            ++passed;
        }
    }
    cancel.checkpoint();
    // ONLY WHERE IT PAYS: putting the lone rows back (interleave_sorted)
    // moves every other cluster's part once more, so a merge passes them only
    // when they are at least as many as the rest. Measured on R1 Metal1
    // (1,175,281 rows, 1,292 lone, 246 k other clusters), passing them cost
    // 4-7% wall and +68 MB peak; on R1's antenna source (3,487,282 lone of
    // 3,677,891 rows) it saves 1.5 s and 1.3 GB.
    if (passed == 0 || passed < members.size() - passed) return;
    sorted.assign(a.paths.size(), static_cast<uint8_t>(PieceVerdict::Open));
    for (size_t k = 0; k < absorbed.size(); ++k) {
        if (absorbed[k] != 0) sorted[k] = static_cast<uint8_t>(PieceVerdict::Outside);
    }
    size_t kept = 0;
    for (size_t c = 0; c < members.size(); ++c) {
        if (lone[c]) {
            sorted[static_cast<size_t>(items[static_cast<size_t>(members[c][0])].paths[0])] =
                static_cast<uint8_t>(PieceVerdict::Inside);
            continue;
        }
        if (kept != c) members[kept] = std::move(members[c]);
        ++kept;
    }
    members.resize(kept);
    merge_passthrough_merges.fetch_add(1, std::memory_order_relaxed);
    merge_passthrough_rows.fetch_add(passed, std::memory_order_relaxed);
}

// The clusters of a Merge (MergeClusters, exact.hpp). A Merge's cluster is
// one task (tasks_of splits only an And or a Not), so the polygons it wrote
// are its task's part. `holder` names, per raw row the merge took out before
// clustering, the row it lies inside (empty when none was taken out); the
// chain ends at a row that was clustered; it is rewritten in place to the
// cluster each held row joins. Work: one pass over the rows and the parts'
// owner columns, and a sort of each cluster's rows (threads). Memory: what
// MergeClusters keeps; transient 4 B per cluster, and 4 B per path when a
// row is held or a hull has holes.
void record_clusters(const geometry::LayerPolygons& a, const std::vector<Item>& items,
                     const std::vector<std::vector<int32_t>>& members, const std::vector<size_t>& cluster_tasks,
                     const std::vector<geometry::LayerPolygons>& parts, std::vector<int32_t>& holder,
                     const std::vector<uint8_t>& sorted, MergeClusters& out) {
    const size_t n = a.paths.size();
    const size_t nc = members.size();
    auto is_hull = [](const geometry::LayerPolygons& set, size_t k) {
        return static_cast<size_t>(geometry::topology::normalize_owner_index(set.owner_idx[k], set.paths.size(), k)) == k;
    };
    // THE ROW OF A HULL PATH: its rank among the hulls -- the path itself
    // when no path is a hole (no sidecar, or a sidecar of hulls only).
    std::vector<int32_t> row_of;
    if (a.has_valid_topology()) {
        bool holes = false;
        for (size_t k = 0; k < n && !holes; ++k) holes = !is_hull(a, k);
        if (holes) {
            row_of.assign(n, -1);
            int32_t next = 0;
            for (size_t k = 0; k < n; ++k) {
                if (is_hull(a, k)) row_of[k] = next++;
            }
        }
    }
    const auto row = [&](int32_t path) { return row_of.empty() ? path : row_of[static_cast<size_t>(path)]; };
    // THE HELD ROWS JOIN THE CLUSTER OF THE ROW AT THE END OF THEIR CHAIN
    // (raw rows only: a set with a sidecar has none). `holder` becomes, per
    // held row, that cluster.
    const bool held = std::any_of(holder.begin(), holder.end(), [](int32_t s) { return s >= 0; });
    if (held) {
        std::vector<int32_t> cluster_of_path(n, -1);
        for (size_t c = 0; c < nc; ++c) {
            for (int32_t k : members[c]) cluster_of_path[static_cast<size_t>(items[k].paths[0])] = static_cast<int32_t>(c);
        }
        std::vector<int32_t> top(holder);  // the chains read the holders as found
        for (size_t r = 0; r < n; ++r) {
            if (top[r] < 0) continue;
            int32_t s = top[r];
            while (top[static_cast<size_t>(s)] >= 0) s = top[static_cast<size_t>(s)];
            holder[r] = cluster_of_path[static_cast<size_t>(s)];
            if (holder[r] < 0) throw std::logic_error("exact merge: a held row's holder is in no cluster");
        }
    }
    out.start.assign(nc + 1, 0);
    out.outputs.assign(nc, 0);
    out.degenerate.assign(nc, 0);
    for (size_t c = 0; c < nc; ++c) out.start[c + 1] = static_cast<int32_t>(members[c].size());
    if (held) {
        for (int32_t c : holder) {
            if (c >= 0) ++out.start[static_cast<size_t>(c) + 1];
        }
    }
    std::partial_sum(out.start.begin(), out.start.end(), out.start.begin());
    out.rows.assign(static_cast<size_t>(out.start[nc]), 0);
    std::vector<int32_t> fill(out.start.begin(), out.start.end() - 1);
    for (size_t c = 0; c < nc; ++c) {
        if (cluster_tasks[c + 1] - cluster_tasks[c] != 1) {
            throw std::logic_error("exact merge: a cluster is not one task");
        }
        for (int32_t k : members[c]) {
            const int32_t path = items[k].paths[0];
            out.rows[static_cast<size_t>(fill[c]++)] = row(path);
            const auto& ring = a.paths[static_cast<size_t>(path)];
            if (ring.size() < 3 || Clipper2Lib::Area(ring) == 0) out.degenerate[c] = 1;
        }
        const auto& part = parts[cluster_tasks[c]];
        for (size_t k = 0; k < part.paths.size(); ++k) {
            if (is_hull(part, k)) ++out.outputs[c];
        }
    }
    for (size_t r = 0; held && r < n; ++r) {
        if (holder[r] >= 0) out.rows[static_cast<size_t>(fill[static_cast<size_t>(holder[r])]++)] = static_cast<int32_t>(r);
    }
    const auto clusters = static_cast<int64_t>(nc);
#pragma omp parallel for schedule(dynamic, 4096) if (clusters > 16384)
    for (int64_t c = 0; c < clusters; ++c) {
        std::sort(out.rows.begin() + out.start[static_cast<size_t>(c)], out.rows.begin() + out.start[static_cast<size_t>(c) + 1]);
    }
    // THE ROWS THAT PASSED THROUGH (Inside in `sorted`) are clusters of one
    // row and one polygon each, put where interleave_sorted puts them: before
    // a passed row k, every cluster whose first path is below k.
    const auto inside = static_cast<uint8_t>(PieceVerdict::Inside);
    const auto passed = static_cast<size_t>(std::count(sorted.begin(), sorted.end(), inside));
    if (passed == 0) return;
    MergeClusters all;
    all.start.reserve(nc + passed + 1);
    all.rows.reserve(out.rows.size() + passed);
    all.outputs.reserve(nc + passed);
    all.degenerate.reserve(nc + passed);
    size_t c = 0;
    const auto emit = [&](size_t from) {
        all.rows.insert(all.rows.end(), out.rows.begin() + out.start[from], out.rows.begin() + out.start[from + 1]);
        all.start.push_back(static_cast<int32_t>(all.rows.size()));
        all.outputs.push_back(out.outputs[from]);
        all.degenerate.push_back(out.degenerate[from]);
    };
    for (size_t k = 0; k < n; ++k) {
        if (sorted[k] != inside) continue;
        while (c < nc && static_cast<size_t>(items[static_cast<size_t>(members[c][0])].paths[0]) < k) emit(c++);
        all.rows.push_back(row(static_cast<int32_t>(k)));
        all.start.push_back(static_cast<int32_t>(all.rows.size()));
        all.outputs.push_back(1);
        all.degenerate.push_back(0);
    }
    while (c < nc) emit(c++);
    out = std::move(all);
}

// exact_boolean_split, and for a Merge with `clusters` its clusters too
// (exact_merge_with_clusters).
geometry::LayerPolygons split_boolean(const geometry::LayerPolygons& a,
                                      const geometry::LayerPolygons* b,
                                      ExactOp op, uint32_t layer_key,
                                      geometry::LayerPolygons* merged_view,
                                      bool* view_differs,
                                      const std::vector<uint8_t>* answered, Cancellation cancel,
                                      MergeClusters* clusters) {
    cancel.checkpoint();
    if (clusters != nullptr && op != ExactOp::Merge) {
        throw std::invalid_argument("exact boolean: clusters are handed back by a Merge only");
    }
    if (is_merge(op)) b = nullptr;
    if (view_differs != nullptr) *view_differs = false;
    const bool want_view = merged_view != nullptr && op != ExactOp::Merge;
    // RECTANGLES OF A SORTED FIRST (bridge/piece_sort.hpp): one wholly inside
    // B or wholly outside it is answered as it stands and never clustered, so
    // the clusters -- and their Clipper2 calls and memory -- hold only what a
    // boundary of B crosses.
    std::vector<uint8_t> sorted;
    if (b != nullptr && (op == ExactOp::And || op == ExactOp::Not)) {
        sorted = sort_rectangle_pieces(a, *b);
    }
    // AND PIECES OF A FAR FROM B, in a union: one whose box meets no polygon
    // of B is answered as it stands (bridge/piece_sort.hpp, pieces_apart), so
    // a union's work and memory are those of the part of A that B comes near.
    if (b != nullptr && op == ExactOp::Or) sorted = pieces_apart(a, *b);
    // AND PIECES OF B FAR FROM A, in an intersection or a difference: a
    // polygon of B whose box meets no polygon box of A takes no area from A
    // and gives none to `A & B`, so it never becomes an item. Without this,
    // every polygon of B was an item and then a cluster of its own: measured
    // on a GF180 caravel (caravel_180014fb, deep), SB.4's `sab_out_otp &
    // contact` -- 1,019 polygons against 8.4 million merged contacts --
    // rose 8.0 GB inside the boolean, and on caravel_180056c6 (13.76 million
    // contacts) it passed a 12 GiB cap; with this sort it rises 0.4 and
    // 0.7 GB. Now the items, clusters and tasks are those of B's pieces A
    // comes near. Only when B has more paths than
    // A: the sort indexes A's polygon boxes, which for a large A against a
    // small B (`contacts & comp`) would cost more than B's few items.
    std::vector<uint8_t> b_apart;
    if (b != nullptr && (op == ExactOp::And || op == ExactOp::Not) && b->paths.size() > a.paths.size()) {
        b_apart = pieces_apart(*b, a);
    }
    // ROWS THE CALLER ANSWERED, in a positive merge: they take the sorted
    // rectangles' way -- no item, no cluster, copied back at their own index
    // by interleave_sorted -- which keeps the answer's order the one the
    // union would have given them (each touches nothing, so each would have
    // been a cluster of its own, in path order).
    if (answered != nullptr && (op == ExactOp::MergePositive || op == ExactOp::MergePositiveEach)) {
        if (answered->size() != a.paths.size()) {
            throw std::invalid_argument("exact boolean: one answered flag per path is needed");
        }
        sorted.assign(a.paths.size(), static_cast<uint8_t>(PieceVerdict::Open));
        for (size_t k = 0; k < sorted.size(); ++k) {
            cancel.checkpoint();
            if ((*answered)[k] != 0) sorted[k] = static_cast<uint8_t>(PieceVerdict::Inside);
        }
    }
    // AND IN A MERGE OF RAW ROWS, a rectangle inside another row is dropped
    // before the union: it adds nothing to it when no row winds negatively,
    // i.e. no ring crosses itself (rectangles_inside_other_rows states the
    // precondition and what a self-crossing ring does).
    std::vector<uint8_t> absorbed;
    std::vector<int32_t> holder;
    if (op == ExactOp::Merge) absorbed = rectangles_inside_other_rows(a, clusters != nullptr ? &holder : nullptr);
    for (auto* flags : {&sorted, &absorbed, &b_apart}) {
        cancel.checkpoint();
        if (std::all_of(flags->begin(), flags->end(), [](uint8_t v) {
                return v == static_cast<uint8_t>(PieceVerdict::Open);
            })) {
            std::vector<uint8_t>().swap(*flags);
        }
    }
    cancel.checkpoint();
    std::vector<Item> all_items;
    add_items(a, false, all_items,
              !sorted.empty() ? &sorted : !absorbed.empty() ? &absorbed : nullptr, cancel);
    if (b != nullptr) add_items(*b, true, all_items, !b_apart.empty() ? &b_apart : nullptr, cancel);
    std::vector<uint8_t> gone(all_items.size(), 0);
    std::vector<int32_t> paired;
    if (b != nullptr) {
        const Inputs probe{a, b, all_items, op};
        paired = pair_identical(probe, gone);
    }
    // NOTHING PAIRED (always so in a merge): the items are all of them, taken
    // over rather than copied -- a copy held every item's path list twice
    // through the whole boolean.
    std::vector<Item> items;
    if (paired.empty()) {
        items = std::move(all_items);
        all_items = std::vector<Item>();
    } else {
        items.reserve(all_items.size());
        for (size_t k = 0; k < all_items.size(); ++k) {
            cancel.checkpoint();
            if (!gone[k]) items.push_back(all_items[k]);
        }
    }
    std::vector<int32_t> root;
    if (op == ExactOp::MergePositiveEach) {
        root.resize(items.size());
        std::iota(root.begin(), root.end(), 0);
    } else {
        root = cluster_of(items, cancel);
    }

    // CLUSTERS IN ORDER OF FIRST APPEARANCE, so the answer's order is the
    // same at every thread count.
    std::vector<int32_t> slot(root.size(), -1);
    std::vector<std::vector<int32_t>> members;
    for (size_t k = 0; k < root.size(); ++k) {
        cancel.checkpoint();
        int32_t& s = slot[root[k]];
        if (s < 0) {
            s = static_cast<int32_t>(members.size());
            members.emplace_back();
        }
        members[s].push_back(static_cast<int32_t>(k));
    }
    // THE LONE RECTANGLES OF A MERGE PASS THROUGH (pass_lone_rectangles):
    // no task, no part; interleave_sorted copies them back.
    if (op == ExactOp::Merge && merge_passthrough_enabled.load(std::memory_order_relaxed)) {
        pass_lone_rectangles(a, b, items, absorbed, holder, members, sorted, cancel);
    }
    std::vector<Task> tasks;
    tasks.reserve(members.size());
    const bool a_polygons = a.has_valid_topology();
    std::vector<size_t> cluster_tasks(1, 0);
    cluster_tasks.reserve(members.size() + 1);
    const Inputs split_inputs{a, b, items, op};
    for (const auto& m : members) {
        cancel.checkpoint();
        tasks_of(split_inputs, m, a_polygons, tasks);
        cluster_tasks.push_back(tasks.size());
    }
    const size_t nt = tasks.size();
    // THE TASKS' WORK IS THEIR VERTICES, not their items: each task copies
    // the paths it lists into its own Clipper2 call. On IHP's OpenTestChip,
    // `nact_fet & gatpoly` left 1,661 items after the rectangle sort, in
    // 1,224 tasks that each list one diffusion box against two poly combs of
    // 15,646 vertices -- 29 s, all of it on one thread, because the loop
    // below opened its threads only past 2,048 items. So the loop opens on
    // the listed vertices too, the largest tasks start first, and a chunk is
    // small enough that a few heavy tasks spread over every thread. The
    // answer cannot change: each task writes its own part, and the parts are
    // assembled in task order whatever ran where.
    // Work: one pass over the listings. Memory: 8 B per task.
    std::vector<int64_t> task_vertices(nt, 0);
    int64_t listed_vertices = 0;
    for (size_t k = 0; k < nt; ++k) {
        cancel.checkpoint();
        for (int32_t m : tasks[k].a) task_vertices[k] += vertices_of(split_inputs, items[m]);
        for (int32_t m : tasks[k].b) task_vertices[k] += vertices_of(split_inputs, items[m]);
        listed_vertices += task_vertices[k];
    }
    std::vector<size_t> order(nt);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t x, size_t y) { return task_vertices[x] > task_vertices[y]; });
    // 65,536 listed vertices: about a millisecond of Clipper2 work, past
    // which opening the threads costs nothing that shows.
    constexpr int64_t kParallelVertices = int64_t{1} << 16;
    const bool parallel_tasks = nt > 1 && (items.size() > 2048 || listed_vertices > kParallelVertices);
    const int task_chunk = static_cast<int>(std::clamp<size_t>(
        nt / (8 * static_cast<size_t>(std::max(1, omp_get_max_threads()))), 1, 64));
    std::vector<geometry::LayerPolygons> parts(nt);
    std::vector<std::unique_ptr<geometry::LayerPolygons>> views(want_view ? nt : 0);
    std::exception_ptr failure;
    // B POLYGONS WITH MANY HOLES, their holes indexed, so that a task reads
    // only the holes near its A items (b_paths_near).
    // Memory: 8 B per B item for the slots once one is indexed.
    HoleIndexes hole_indexes;
    if (b != nullptr && (op == ExactOp::And || op == ExactOp::Not) && nt > 1) {
        size_t first_b = 0;
        while (first_b < items.size() && !items[first_b].from_b) ++first_b;
        for (size_t k = first_b; k < items.size(); ++k) {
            cancel.checkpoint();
            std::unique_ptr<BoxGrid> grid = hole_index_of(*b, items[k]);
            if (grid == nullptr) continue;
            if (hole_indexes.slots.empty()) {
                hole_indexes.first_item = first_b;
                hole_indexes.slots.resize(items.size() - first_b);
            }
            hole_indexes.slots[k - first_b] = std::move(grid);
        }
    }
    const Inputs in{a, b, items, op, hole_indexes.slots.empty() ? nullptr : &hole_indexes};

    // Giant positive merges first, each in bands across the threads (see
    // merge_positive_in_bands); the loop below then skips them.
    constexpr size_t kBandItems = 1024;
    std::vector<uint8_t> banded(nt, 0);
    if (op == ExactOp::MergePositive && omp_get_max_threads() > 1) {
        for (size_t k = 0; k < nt; ++k) {
            cancel.checkpoint();
            if (tasks[k].a.size() < kBandItems) continue;
            merge_positive_in_bands(in, tasks[k], parts[k]);
            banded[k] = 1;
        }
    }

    // THE REST, HEAVY TASKS BOUNDED (heavy_task_vertex_budget). A task is
    // heavy when it lists more than budget / (2 x threads) vertices; the
    // heavy ones (the front of `order`) go one at a time to the first
    // heavy_task_threads threads only, under the vertex budget
    // (LargeUnionQueue). A thread that finds no room takes a chunk of light
    // tasks meanwhile and waits only when none is left; the other threads take
    // light tasks and stop when none is left. So the heavy tasks' transient
    // memory stays within the budget (or one larger task, alone), their freed
    // memory in a few threads' arenas, and the light tasks in flight list at
    // most half a budget. The answer cannot change: every task writes its own
    // part, whatever ran where and when. Memory: 8 B per heavy task.
    order.erase(std::remove_if(order.begin(), order.end(), [&](size_t k) { return banded[k] != 0; }),
                order.end());
    const uint64_t heavy_budget = heavy_task_vertex_budget.load(std::memory_order_relaxed);
    const auto heavy_above = static_cast<int64_t>(
        heavy_budget / (2 * static_cast<uint64_t>(std::max(1, omp_get_max_threads()))));
    const size_t first_light = static_cast<size_t>(
        std::partition_point(order.begin(), order.end(),
                             [&](size_t k) { return task_vertices[k] > heavy_above; }) -
        order.begin());
    std::vector<uint64_t> heavy_cost(first_light);
    for (size_t t = 0; t < first_light; ++t) heavy_cost[t] = static_cast<uint64_t>(task_vertices[order[t]]);
    LargeUnionQueue heavy(std::move(heavy_cost), heavy_budget);
    std::atomic<size_t> next_light{first_light};
    const uint32_t heavy_threads = std::max<uint32_t>(heavy_task_threads.load(std::memory_order_relaxed), 1);
    const auto run_at = [&](size_t t) {
        if (cancel.stopped()) return;
        try {
            cancel.checkpoint();
            const size_t k = order[t];
            run_task(in, tasks[k], parts[k], want_view ? &views[k] : nullptr);
            cancel.checkpoint();
        } catch (...) {
#pragma omp critical(davinci_bridge_exact_failure)
            if (!failure) failure = std::current_exception();
        }
    };
#pragma omp parallel if (parallel_tasks)
    {
        // thread 0 always exists, so some thread takes the heavy tasks
        const bool takes_heavy = static_cast<uint32_t>(omp_get_thread_num()) < heavy_threads;
        for (;;) {
            bool heavy_left = false;
            const int64_t item = takes_heavy ? heavy.take(heavy_left) : -1;
            if (item >= 0) {
                run_at(static_cast<size_t>(item));
                heavy.finish(item);
                continue;
            }
            const size_t first = next_light.fetch_add(static_cast<size_t>(task_chunk), std::memory_order_relaxed);
            if (first < order.size()) {
                for (size_t t = first; t < std::min(first + task_chunk, order.size()); ++t) run_at(t);
                continue;
            }
            if (!heavy_left) break;  // never set on a thread that takes no heavy task
            heavy.wait_for_room();
        }
    }
    if (static_cast<uint64_t>(listed_vertices) >= kTrimFreedPagesVertices && first_light > 0) malloc_trim(0);
    if (failure) std::rethrow_exception(failure);
    cancel.checkpoint();
    // the task lists are spent: released before the answer is put together
    std::vector<Task>().swap(tasks);
    if (clusters != nullptr) record_clusters(a, items, members, cluster_tasks, parts, holder, sorted, *clusters);
    if (!sorted.empty()) {
        // kept as they stand: outside B for `-` and `|`; inside it for `&`,
        // and the rows a positive merge's caller answered (marked Inside)
        const bool outside_kept = op == ExactOp::Not || op == ExactOp::Or;
        interleave_sorted(a, sorted, outside_kept ? PieceVerdict::Outside : PieceVerdict::Inside,
                          items, members, cluster_tasks, parts, views);
    }
    // Identical pairs touch nothing else: each is a polygon of both merged
    // operands, so no other polygon of either meets it, even at a point.
    if (!paired.empty() && (op == ExactOp::And || op == ExactOp::Or)) {
        const Inputs whole{a, b, all_items, op};
        parts.emplace_back();
        for (int32_t k : paired) copy_item(whole, all_items[k], parts.back());
    }
    const bool any = std::any_of(views.begin(), views.end(),
                                 [](const auto& v) { return v != nullptr; });
    if (any) {
        *merged_view = assemble(parts, &views, layer_key, true, cancel);
        if (view_differs != nullptr) *view_differs = true;
    }
    return assemble(parts, nullptr, layer_key, false, cancel);
}

}  // namespace

}  // namespace exact_detail

geometry::LayerPolygons exact_boolean_split(const geometry::LayerPolygons& a,
                                            const geometry::LayerPolygons* b,
                                            ExactOp op, uint32_t layer_key,
                                            geometry::LayerPolygons* merged_view,
                                            bool* view_differs,
                                            const std::vector<uint8_t>* answered, Cancellation cancel) {
    return split_boolean(a, b, op, layer_key, merged_view, view_differs, answered, cancel, nullptr);
}

// The merge's own clusters travel with its answer, as the release before's
// merge carried its group table with its rings (python/davinci/_command_bodies/
// layer.py:488-578 at 1b77c2bf; :604-617 at 7e98fa4d): a caller that carries a
// per-row column through the merge reads the clusters instead of walking the
// answer against the rows again.
geometry::LayerPolygons exact_merge_with_clusters(const geometry::LayerPolygons& a, uint32_t layer_key,
                                                  MergeClusters& clusters, Cancellation cancel) {
    if (a.paths.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::length_error("exact merge: more rows than an int32 numbers");
    }
    clusters = MergeClusters{};
    return split_boolean(a, nullptr, ExactOp::Merge, layer_key, nullptr, nullptr, nullptr, cancel, &clusters);
}

std::pair<uint64_t, uint64_t> merge_passthrough_counts() {
    return {merge_passthrough_merges.load(std::memory_order_relaxed),
            merge_passthrough_rows.load(std::memory_order_relaxed)};
}

bool set_merge_passthrough(bool enabled) {
    return merge_passthrough_enabled.exchange(enabled, std::memory_order_relaxed);
}

namespace exact_detail {

namespace {

// THE SEEDS AND THE ROWS THAT CAN CUT THEIR EDGES NEAR A PARTNER: what
// rows_within_reach answers without the clusters (bridge/exact.hpp).
//
// The seeds alone cover, in the reach zone, what the whole merge covers;
// but a merge also puts a vertex on an edge wherever another row's edge
// crosses or touches it, rounded to the grid -- and a vertex rounded even
// OUTSIDE the zone tilts the edge's part inside it (a sloped edge crossing a
// row the seeds left out ends at a different grid point). Every such row has
// a box meeting the box of the edge it cuts. So with the seeds come the rows
// whose box meets the box of a SLOPED seed edge that enters the zone (its box
// meets a grown partner edge box): then every edge in the zone lies, in the
// merge of the returned rows, where the whole merge puts it. An axis-parallel
// edge needs none -- a crossing on it rounds to a point of its own line -- and
// leaving them out keeps a long implant edge, whose box would meet millions
// of rows, out of the index.
// The rows added lie wholly outside the zone (else they were seeds), so
// their own edges and the vertices on them are never read near a partner.
//
// Inputs: the rows (`topology` says whether holes are owned by hulls), one
// box per row in hull order, the seed flag per row, and the grid of the
// grown partner edge boxes. Returned: the rows, ascending. Work: one pass
// over the paths, one box query per seed edge, one per other row (threads);
// memory 4 B per path (its row), 1 B per row (flag), 32 B per sloped seed
// edge in the zone plus the grid over those boxes, transient.
std::vector<int64_t> seeds_and_their_cutters(const geometry::LayerPolygons& rows, bool topology,
                                             const std::vector<Box>& boxes,
                                             const std::vector<uint8_t>& seed,
                                             const BoxGrid& near) {
    const size_t n = rows.paths.size();
    const size_t row_count = boxes.size();
    auto hull_of = [&](size_t k) {
        return topology
                   ? static_cast<size_t>(geometry::topology::normalize_owner_index(rows.owner_idx[k], n, k))
                   : k;
    };
    // the row of every hull path, in the order `boxes` holds them
    std::vector<int32_t> row_of(n, -1);
    int32_t next_row = 0;
    for (size_t k = 0; k < n; ++k) {
        if (hull_of(k) == k) row_of[k] = next_row++;
    }
    const auto meets = [](const BoxGrid& grid, const GridBox& b) {
        return !grid.for_each_meeting(b, [](uint32_t) { return false; });
    };
    // the boxes of the seeds' edges (hulls and holes) that enter the zone
    std::vector<GridBox> cut_boxes;
    for (size_t k = 0; k < n; ++k) {
        const int32_t r = row_of[hull_of(k)];
        if (r < 0 || !seed[static_cast<size_t>(r)]) continue;
        const Path64& path = rows.paths[k];
        for (size_t v = 0; v < path.size(); ++v) {
            const Point64& p = path[v];
            const Point64& q = path[(v + 1) % path.size()];
            // an axis-parallel edge keeps its line: a crossing rounds to a
            // point still on it, wherever it lies
            if (p.x == q.x || p.y == q.y) continue;
            const GridBox edge_box{std::min(p.x, q.x), std::min(p.y, q.y), std::max(p.x, q.x),
                                   std::max(p.y, q.y)};
            if (meets(near, edge_box)) cut_boxes.push_back(edge_box);
        }
    }
    std::vector<uint8_t> taken(seed);
    if (!cut_boxes.empty() && !box_grid_fits(cut_boxes.size())) {
        taken.assign(row_count, 1);  // more edges than one grid holds: every row
    } else if (!cut_boxes.empty()) {
        const BoxGrid cutters(std::move(cut_boxes));
        const auto count = static_cast<int64_t>(row_count);
#pragma omp parallel for schedule(dynamic, 4096) if (count > 16384)
        for (int64_t r = 0; r < count; ++r) {
            const auto at = static_cast<size_t>(r);
            if (taken[at]) continue;
            const Box& b = boxes[at];
            taken[at] = meets(cutters, GridBox{b.x0, b.y0, b.x1, b.y1}) ? 1 : 0;
        }
    }
    std::vector<int64_t> out;
    for (size_t r = 0; r < row_count; ++r) {
        if (taken[r]) out.push_back(static_cast<int64_t>(r));
    }
    return out;
}

}  // namespace

}  // namespace exact_detail

std::vector<int64_t> rows_within_reach(const geometry::LayerPolygons& rows,
                                       const geometry::LayerPolygons& partner, int64_t reach,
                                       int64_t most, bool whole_clusters, int64_t sloped_reach) {
    if (reach < 0) throw std::invalid_argument("bridge: a negative reach");
    if (sloped_reach < 0) sloped_reach = reach;
    // The rows: each hull with its holes, in path order (the Region's row
    // order); its box is the hull's, which is the box of its keyhole ring.
    const size_t n = rows.paths.size();
    const bool topology = rows.has_valid_topology();
    std::vector<Box> boxes;
    for (size_t k = 0; k < n; ++k) {
        if (topology && static_cast<size_t>(geometry::topology::normalize_owner_index(
                            rows.owner_idx[k], n, k)) != k) {
            continue;
        }
        boxes.push_back(box_of(rows.paths[k]));
    }
    const size_t row_count = boxes.size();
    if (row_count >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error("bridge: more than 2^31 rows in one reach");
    }
    // Every edge of the partner, its box grown by the reach (a sloped edge's
    // by its own: the square metric's region reaches farther along an axis).
    std::vector<GridBox> reach_boxes;
    for (const Path64& path : partner.paths) {
        for (size_t v = 0; v < path.size(); ++v) {
            const Point64& p = path[v];
            const Point64& q = path[(v + 1) % path.size()];
            if (p == q) continue;
            const int64_t grow = (p.x == q.x || p.y == q.y) ? reach : sloped_reach;
            reach_boxes.push_back(GridBox{std::min(p.x, q.x) - grow, std::min(p.y, q.y) - grow,
                                          std::max(p.x, q.x) + grow, std::max(p.y, q.y) + grow});
        }
    }
    std::vector<int64_t> out;
    if (reach_boxes.empty() || row_count == 0) return out;
    // Every row, which the caller reads as "merge the whole receiver".
    auto every_row = [&] {
        out.resize(row_count);
        std::iota(out.begin(), out.end(), int64_t{0});
    };
    if (!box_grid_fits(reach_boxes.size())) {  // too many partner edges for one grid
        every_row();
        return out;
    }
    const BoxGrid near(std::move(reach_boxes));
    // 1. The rows a partner edge can reach: their box meets a grown edge box.
    // Under a bound the threads count what they seed, in batches so the
    // shared counter is touched once per batch rather than once per row;
    // a row is still asked until the count read there passes the bound, so
    // the total is exact unless the bound was passed.
    constexpr int64_t kSeedBatch = 256;
    std::vector<uint8_t> seed(row_count, 0);
    std::atomic<int64_t> seeded{0};
    const bool bounded = most >= 0;
    const auto count = static_cast<int64_t>(row_count);
#pragma omp parallel if (count > 16384)
    {
        int64_t batch = 0;
#pragma omp for schedule(dynamic, 4096)
        for (int64_t r = 0; r < count; ++r) {
            if (bounded && seeded.load(std::memory_order_relaxed) > most) continue;
            const Box& b = boxes[static_cast<size_t>(r)];
            const bool met =
                !near.for_each_meeting(GridBox{b.x0, b.y0, b.x1, b.y1}, [](uint32_t) { return false; });
            seed[static_cast<size_t>(r)] = met ? 1 : 0;
            if (met && bounded && ++batch == kSeedBatch) {
                seeded.fetch_add(batch, std::memory_order_relaxed);
                batch = 0;
            }
        }
        if (batch != 0) seeded.fetch_add(batch, std::memory_order_relaxed);
    }
    if (bounded && seeded.load() > most) {
        every_row();
        return out;
    }
    if (std::none_of(seed.begin(), seed.end(), [](uint8_t s) { return s != 0; })) return out;
    if (!whole_clusters) return seeds_and_their_cutters(rows, topology, boxes, seed, near);
    // 2. Every row of a cluster holding a seed: the merge unions a cluster as
    // one, so these rows merge into exactly the polygons the whole merge
    // makes of them.
    const std::vector<int32_t> cluster =
        cluster_boxes(row_count, [&](size_t k) -> const Box& { return boxes[k]; });
    std::vector<uint8_t> hot(row_count, 0);
    for (size_t r = 0; r < row_count; ++r) {
        if (seed[r]) hot[static_cast<size_t>(cluster[r])] = 1;
    }
    for (size_t r = 0; r < row_count; ++r) {
        if (hot[static_cast<size_t>(cluster[r])]) out.push_back(static_cast<int64_t>(r));
    }
    return out;
}

}  // namespace davinci::bridge
