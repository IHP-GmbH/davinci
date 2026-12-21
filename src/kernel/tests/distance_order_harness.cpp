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

// Exercise the real positive-check merge with a lane substitute that delivers the
// actual CPU pipeline's raw rows in changing atomic-append orders. No device is
// needed: only delivery is substituted, including duplicate rows and hand-back.
#include <array>
#include <cassert>
#include <random>

#include "checks/pipeline.hpp"

namespace davinci::checks::detail {
i64 traversals = 0;
// Count pair traversals made by the check driver, excluding stand-in delivery generation.
// Inputs/output are the CPU pipeline's; O(the wrapped traversal).
void counted_subject_run_pairs(Scratch& sc, i64 si, const Polys& a, const Polys& b,
                               const Grid& grid, const PipelineParams& pp, int pool, std::vector<i64>& out) {
    ++traversals;
    subject_run_pairs(sc, si, a, b, grid, pp, pool, out);
}
}
#define subject_run_pairs counted_subject_run_pairs
#include "checks/distance_checks.cpp"
#include "checks/distance_checks_rows.cpp"
#include "checks/distance_checks_positive.cpp"
#include "checks/distance_checks_empty.cpp"
#undef subject_run_pairs

using namespace davinci::checks;
using namespace davinci::checks::detail;

namespace {
CheckOptions options;
std::vector<DeviceOrderRow> delivery;
bool inject_bad_row = false, single_bad_row = false, mixed_bad_rows = false;
lane::Counters lane_counts;
int hand_back = 0;
bool fail_read = false;
unsigned shuffle_seed = 0;
i64 offered = 0;

// Compare every returned byte-bearing vector, including source ids when requested.
void assert_same(const PositiveResult& actual, const PositiveResult& expected) {
    assert(actual.rows == expected.rows);
    assert(actual.first == expected.first);
    assert(actual.second == expected.second);
    assert(actual.subject_source_ids == expected.subject_source_ids);
    assert(actual.intruder_source_ids == expected.intruder_source_ids);
}
}

namespace davinci::checks::lane {
// Produce raw rows using the real per-subject pipeline; duplicate and shuffle the
// delivered rows to force first-occurrence removal and subject regrouping. O(pairs).
bool run_self_check(const SelfCheck& job, SelfAnswer& answer, std::string&) {
    ++offered;
    Grouped grouped;
    const Edge* edges = reinterpret_cast<const Edge*>(job.edges);
    const BBox* boxes = reinterpret_cast<const BBox*>(job.boxes);
    grouped.e.assign(edges, edges + job.edge_count);
    grouped.off.assign(job.offsets, job.offsets + job.polygons + 1);
    grouped.bb.assign(boxes, boxes + job.polygons);
    const Polys polygons = grouped.view();
    Grid grid;
    polygon_bbox_grid(grouped, job.distance, 1, grid);
    const PairRules rules(make_pair_query(options, job.distance, true));
    const PipelineParams params = make_params(options, rules);
    Scratch scratch;
    delivery.clear();
    answer.host_subjects.assign(static_cast<std::size_t>(job.polygons), 0);
    for (i64 subject = 0; subject < job.polygons; ++subject) {
        if (hand_back && subject % hand_back == 0) {
            answer.host_subjects[static_cast<std::size_t>(subject)] = 1;
            ++answer.host_subject_count;
            continue;
        }
        std::vector<i64> values;
        subject_run_pairs(scratch, subject, polygons, polygons, grid, params, POOL_SELF, values);
        std::size_t at = 0;
        for (std::size_t index = 0; index < scratch.pairs.size(); ++index) {
            if (scratch.discarded[index]) continue;
            const auto& pair = scratch.pairs[index];
            DeviceOrderRow row;
            std::copy_n(values.data() + at, 10, row.begin());
            at += 10;
            row[10] = polygons.off[subject] + pair.ei;
            const auto& edge = scratch.ledges[pair.lj];
            row[11] = polygons.off[row[9]];
            while (row[11] < polygons.off[row[9] + 1] &&
                   std::memcmp(&polygons.e[row[11]], &edge, sizeof(Edge))) ++row[11];
            assert(row[11] < polygons.off[row[9] + 1]);
            delivery.push_back(row);
            delivery.push_back(row);
        }
    }
    if (inject_bad_row && !delivery.empty()) {
        if (single_bad_row) delivery.resize(1);
        ++delivery[0][0];
        if (mixed_bad_rows) delivery[1][8] = -1;
    }
    std::mt19937 random(shuffle_seed++);
    std::shuffle(delivery.begin(), delivery.end(), random);
    answer.row_count = static_cast<i64>(delivery.size());
    return true;
}

// Ordering harness has no admission state; scalar feedback is outside its scope. O(1).
void finish_run_call(Op, const RunKey&, double, double, double, bool, CallPrediction) {}

// The self-pool harness offers no two-layer check: declined, the CPU answers. O(1).
bool run_two_layer_check(const SelfCheck&, SelfAnswer&, std::string& reason) {
    reason = "not in this harness";
    return false;
}
void finish_widened_call(const RunKey&, double, double, double, bool, CallPrediction) {}

// The substitute device answers every subject: no tandem (route 4) here. O(1).
double tandem_share(Op, double) { return 0; }

// Copy the substituted device delivery, or report a failed read. O(rows).
bool SelfAnswer::widen_rows_into(std::int64_t* destination, int) {
    if (fail_read) return false;
    source_edges.clear();
    for (const auto& row : delivery) {
        source_edges.push_back({row[10], row[11]});
        std::copy_n(row.begin(), 10, destination);
        destination += 10;
    }
    return true;
}

// No external buffers or locks belong to the lane substitute. O(1).
void SelfAnswer::release() {}

// Observe the actual rejection branch; no driver state belongs to this delivery substitute.
Counters counters() { return lane_counts; }
void reject_answer(Op, const std::string& operation, std::int64_t rows, std::int64_t unmatched) {
    ++lane_counts.rejected_answers;
    assert(unmatched == (mixed_bad_rows ? 2 : 1));
    std::fprintf(stderr, "[davinci] WARNING: device answer rejected: %s on stand-in: %lld device rows, "
                 "%lld not produced by the CPU traversal -- recomputed on the CPU; please report this\n",
                 operation.c_str(), (long long)rows, (long long)unmatched);
}
}

// Filtering must retain delivery/source-key alignment and run again after rejection.
// Compare mixed surviving/waived markers under every hand-back and read outcome.
void check_rectangle_delivery(const EdgeSpan& span) {
    const auto saved = options;
    for (bool sources : {false, true}) {
        options.return_source_ids = sources;
        options.lane_budget_bytes = 0;
        PositiveResult unfiltered, expected;
        positive_check_pairs(CompareOp::Lt, span, span, options, unfiltered);
        options.rect_modes = 63;
        positive_check_pairs(CompareOp::Lt, span, span, options, expected);
        assert(expected.rows > 0 && expected.rows < unfiltered.rows);
        options.lane_budget_bytes = 1 << 28;
        for (int handoff : {0, 2, 1}) for (bool failed : {false, true}) {
            hand_back = handoff;
            fail_read = failed;
            PositiveResult actual;
            positive_check_pairs(CompareOp::Lt, span, span, options, actual);
            assert_same(actual, expected);
        }
        // A bad delivery must be rejected before the filter can hide its bad key.
        hand_back = 0; fail_read = false; inject_bad_row = true;
        const auto before = lane_counts.rejected_answers;
        PositiveResult recovered;
        positive_check_pairs(CompareOp::Lt, span, span, options, recovered);
        assert_same(recovered, expected);
        assert(lane_counts.rejected_answers == before + 1);
        inject_bad_row = false;
        options.rect_modes = 0;
    }
    lane_counts = {};
    options = saved;
}

// Generate a dense grid with many markers per subject, then compare CPU-only,
// lane-only, partial/all hand-back and failed delivery, for five shuffled repeats.
// Both source-id modes and one/four worker paths must preserve the exact output.
int main(int argc, char** argv) {
    std::vector<i64> edges, ids;
    for (i64 subject = 0; subject < 256; ++subject) {
        const i64 x = (subject % 16) * 220;
        const i64 y = (subject / 16) * 220;
        const i64 row[] = {x, y, x + 100, y, x + 100, y, x + 100, y + 100,
                          x + 100, y + 100, x, y + 100, x, y + 100, x, y};
        edges.insert(edges.end(), row, row + 16);
        ids.insert(ids.end(), 4, subject);
        // Coincident polygons retained with source ids create equal geometry rows
        // whose final partner-id value must break the within-subject sort tie.
        if (subject % 32 == 0) {
            edges.insert(edges.end(), row, row + 16);
            ids.insert(ids.end(), 4, 256 + subject);
        }
    }
    EdgeSpan span;
    span.edges = edges.data();
    span.poly_ids = ids.data();
    span.n = static_cast<i64>(ids.size());
    span.coords64 = span.ids64 = true;
    options.pool = POOL_SELF;
    options.rule_dbu = 700;
    options.with_shielding = false;
    for (bool shielding : {false, true}) for (bool source_ids : {false, true}) {
        options.with_shielding = shielding;
        options.return_source_ids = source_ids;
        options.threads = 1;
        options.lane_budget_bytes = 0;
        PositiveResult expected;
        positive_check_pairs(CompareOp::Lt, span, span, options, expected);
        assert(expected.rows > 0);
        if (!shielding) assert(expected.rows >= 4 * span.n);
        for (int workers : {1, 4}) {
            options.threads = workers;
            PositiveResult cpu;
            positive_check_pairs(CompareOp::Lt, span, span, options, cpu);
            assert_same(cpu, expected);
            options.lane_budget_bytes = 1 << 28;
            for (int handoff : {0, 2, 1}) {
                hand_back = handoff;
                for (bool failed : {false, true}) {
                    fail_read = failed;
                    for (int repeat = 0; repeat < 5; ++repeat) {
                        PositiveResult actual;
                        const i64 before = offered;
                        const auto cpu_traversals = traversals;
                        positive_check_pairs(CompareOp::Lt, span, span, options, actual);
                        if (!handoff && !failed) assert(traversals == cpu_traversals);
                        assert(offered == before + 1);
                        assert_same(actual, expected);
                    }
                }
            }
            options.lane_budget_bytes = 0;
        }
    }
    assert(lane::counters().rejected_answers == 0);
    // A long edge facing many small partners exercises many markers per edge and the
    // local-grid cell ordering. Both directions and shuffled deliveries keep CPU bytes.
    edges.clear(); ids.clear();
    for (i64 polygon = 0; polygon < 129; ++polygon) {
        const i64 x = polygon == 0 ? 0 : (polygon - 1) * 30;
        const i64 y = polygon == 0 ? 0 : 150;
        const i64 width = polygon == 0 ? 4000 : 10;
        const i64 box[] = {x, y, x, y + 100, x, y + 100, x + width, y + 100,
                          x + width, y + 100, x + width, y, x + width, y, x, y};
        edges.insert(edges.end(), box, box + 16);
        ids.insert(ids.end(), 4, polygon);
    }
    span.edges = edges.data(); span.poly_ids = ids.data(); span.n = ids.size();
    options.rule_dbu = 200;
    options.with_shielding = false;
    options.lane_budget_bytes = 0;
    PositiveResult expected;
    positive_check_pairs(CompareOp::Lt, span, span, options, expected);
    assert(expected.rows > 128);
    options.lane_budget_bytes = 1 << 28;
    hand_back = 0; fail_read = false;
    for (int repeat = 0; repeat < 20; ++repeat) {
        PositiveResult actual;
        positive_check_pairs(CompareOp::Lt, span, span, options, actual);
        assert_same(actual, expected);
    }
    if (argc > 1 && std::string(argv[1]) == "rect") {
        check_rectangle_delivery(span);
        return 0;
    }
    // A hollow subject excludes distant interior edges from its local pool. Its
    // small exterior partners still follow polygon discovery order, not global ids.
    edges.clear(); ids.clear();
    for (i64 polygon = 0; polygon < 130; ++polygon) {
        const i64 x = polygon == 0 ? -5000 : -4900 + (polygon - 1) * 60;
        const i64 y = polygon == 0 ? -5000 : (polygon == 129 ? 0 : 5050);
        const i64 width = polygon == 0 ? 10000 : 10;
        const i64 height = polygon == 0 ? 10000 : 30;
        const i64 box[] = {x, y, x, y + height, x, y + height, x + width, y + height,
                          x + width, y + height, x + width, y, x + width, y, x, y};
        edges.insert(edges.end(), box, box + 16);
        ids.insert(ids.end(), 4, polygon);
    }
    span.edges = edges.data(); span.poly_ids = ids.data(); span.n = ids.size();
    for (bool sources : {false, true}) for (bool near : {false, true}) {
        options.return_source_ids = sources;
        options.near_edge_pools = near;
        options.lane_budget_bytes = 0;
        positive_check_pairs(CompareOp::Lt, span, span, options, expected);
        assert(expected.rows > 0);
        options.lane_budget_bytes = 1 << 28;
        for (int repeat = 0; repeat < 5; ++repeat) {
            PositiveResult actual;
            positive_check_pairs(CompareOp::Lt, span, span, options, actual);
            assert_same(actual, expected);
        }
    }
    assert(lane::counters().rejected_answers == 0);
    if (argc > 1) {
        inject_bad_row = true;
        single_bad_row = argc > 2 && std::string(argv[2]) == "single";
        mixed_bad_rows = argc > 2 && std::string(argv[2]) == "mixed";
        PositiveResult actual;
        positive_check_pairs(CompareOp::Lt, span, span, options, actual);
        assert_same(actual, expected);
        assert(lane::counters().rejected_answers == 1);
    }
    std::puts("240 shuffled deliveries plus 20 many-marker and 20 hollow-pool deliveries equal CPU bytes; no CPU pair rescan");
    return 0;
}
