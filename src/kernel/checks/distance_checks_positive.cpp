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

#include "checks/distance_checks_detail.hpp"

#include <omp.h>

#include <algorithm>
#include <exception>
#include <thread>

namespace davinci::checks {

// ====================================================================== positive

// Poll at subject boundaries, using the existing worker exception sink.
void positive_check_pairs(CompareOp op, const EdgeSpan& subject, const EdgeSpan& intruder,
                          const CheckOptions& o, PositiveResult& result) {
    o.cancel.checkpoint();
    double d;
    if (op == CompareOp::Lt) {
        d = o.rule_dbu;
    } else if (op == CompareOp::Le) {
        d = o.rule_dbu + o.one_dbu;
    } else {
        throw std::invalid_argument("positive_check_pairs op must be '<' or '<='");
    }
    require_distance(d);
    check_property_arguments(o, subject, intruder);
    result = PositiveResult();

    const int T = resolve_threads(o.threads);
    const PairRules rules(make_pair_query(o, d, true));
    PipelineParams pp = make_params(o, rules);
    const DebugLog dbg(o.debug);
    Clock total;
    const lane::RunKey run_key{run_kind(o), o.lane_layers[0], o.lane_layers[1]};
    dbg.line("start", total,
             kvs("op", op == CompareOp::Lt ? "<" : "<=") + kvs("faces", facing_word(o).c_str()) +
                 kv("pool", o.pool) + kvf("distance_dbu", d, "%.6g") +
                 kv("subject_edges", subject.n) + kv("intruder_edges", intruder.n) +
                 kv("threads", T));

    const bool by_net = o.net_match != NetMatch::Any;
    const bool preserve_ids = o.return_source_ids || o.different_properties || by_net || o.rect_modes || o.negative;
    Grouped sg;
    i64 s_before = 0, s_after = 0;
    prepare_side(subject, preserve_ids, true, T, sg, s_before, s_after, dbg, "subject_dedup",
                 "subject_group");
    if (s_after == 0) {
        dbg.line("complete", total, kv("result_rows", 0) + kvs("reason", "empty_subject"));
        return;
    }
    std::vector<std::int32_t> subject_props, intruder_props;
    if (o.different_properties) {
        properties_for_group_ids(subject, sg.group_ids, subject_props);
    }

    Grouped ig_store;
    const Grouped* ig = &sg;
    if (o.pool == POOL_TWO_LAYER) {
        i64 i_before = 0, i_after = 0;
        prepare_side(intruder, preserve_ids, true, T, ig_store, i_before, i_after, dbg,
                     "intruder_dedup", "intruder_group");
        if (i_after == 0 && !(o.negative && !o.drop_lonely)) {
            dbg.line("complete", total, kv("result_rows", 0) + kvs("reason", "empty_intruder"));
            return;
        }
        ig = &ig_store;
        if (o.different_properties) {
            properties_for_group_ids(intruder, ig_store.group_ids, intruder_props);
        }
    }
    const Polys subj = sg.view();
    const Polys intr = ig->view();

    // a two-layer check ACROSS A GAP (separation: both sides face their empty side): an intruder
    // edge that runs along a subject's own boundary is left out of that subject's pool
    // (PipelineParams::twin_edge_owner). A check across material (enclosed, enclosing, overlap)
    // keeps such edges: a shape enclosed by its own twin is enclosed by nothing, and KLayout
    // reports those pairs (the stored "enclosed" scenes of a box against its identical twin in
    // test_pair_rules_klayout).
    std::vector<std::int32_t> twins;
    if (o.pool == POOL_TWO_LAYER && intr.n > 0 && o.polygon_shapes && o.subject_faces == FacingSide::Empty &&
        o.partner_faces == FacingSide::Empty) {
        Clock twin_t;
        twins = twin_edge_owners(sg, *ig);
        const i64 found = std::count_if(twins.begin(), twins.end(), [](std::int32_t t) { return t >= 0; });
        pp.twin_edge_owner = twins.data();
        dbg.line("twin_edges", twin_t, kv("intruder_edges", static_cast<long long>(twins.size())) + kv("twins", found));
    }

    // the net of every group, read from its polygon id: 8 B per polygon of each side
    std::vector<i64> subject_nets, intruder_nets;
    if (by_net) {
        nets_for_groups(subject, sg.group_ids, subject_nets);
        pp.subject_nets = subject_nets.data();
        pp.intruder_nets = pp.subject_nets;
        if (o.pool == POOL_TWO_LAYER) {
            nets_for_groups(intruder, ig_store.group_ids, intruder_nets);
            pp.intruder_nets = intruder_nets.data();
        }
    }

    o.cancel.checkpoint();
    std::vector<std::vector<i64>> blocks;
    std::vector<Scratch> scratches(static_cast<std::size_t>(T));
    // the device lane's answer (a self-pool check only): its rows stay in the lane's pinned
    // buffer until they are widened into `merged` below
    lane::SelfAnswer lane_answer;
    bool lane_answered = false;
    Clock kernel;

    // THE CPU PIPELINE of a two-layer check, over the subjects `only` marks (every subject when
    // null), into `blocks`: a global intruder-edge grid + subject blocks, no per-candidate
    // polygon rescans
    auto run_cpu_two_layer = [&](const std::uint8_t* only) {
        if (scratches.empty()) {
            scratches.resize(static_cast<std::size_t>(T));
        }
        RawVector<std::int32_t> owners(ig->e.size());
        {
            const i64 g_n = ig->groups();
            const int Tg = threads_for(static_cast<i64>(ig->e.size()), static_cast<i64>(1) << 17, T);
            ErrorSink sink;
#pragma omp parallel for num_threads(Tg) schedule(static) if (Tg > 1)
            for (i64 g = 0; g < g_n; ++g) {
                sink.run([&] {
                    for (i64 j = ig->off[static_cast<std::size_t>(g)]; j < ig->off[static_cast<std::size_t>(g) + 1]; ++j)
                        owners[static_cast<std::size_t>(j)] = static_cast<std::int32_t>(g);
                });
            }
            sink.rethrow();
        }
        Grid egrid;
        {
            const i64 ne = static_cast<i64>(ig->e.size());
            const i64* ier = reinterpret_cast<const i64*>(ig->e.data());
            GridParams gp = edge_grid_params<i64>(ier, ne, d, T);
            edge_grid_build<i64>(ier, ne, gp, egrid, T);
        }
        dbg.line("intruder_grid", kernel,
                 kv("cells", static_cast<long long>(egrid.counts.size()) - 1) +
                     kv("items", static_cast<long long>(egrid.items.size())) + kv("cell_size", egrid.g.cs) +
                     kv("nx", egrid.g.nx) + kv("ny", egrid.g.ny));
        kernel.restart();

        const int Tk = threads_for(block_work(sg, *ig), kBlockGrain, T);
        const i64 block = pick_block(subj.n, Tk);
        run_segments(
            plan_segments(subj, block, o.split_big_subjects ? Tk : 1), Tk, scratches, blocks,
            [&](i64 lo, i64 hi, Scratch& sc, std::vector<i64>& out) {
                for (i64 si = lo; si < hi; ++si) {
                    o.cancel.checkpoint();
                    if (only == nullptr || only[si] != 0) {
                        subject_run_pairs_edge_grid(sc, si, subj, ig->e.data(), owners.data(), subject_props.data(),
                                                    intruder_props.data(), o.different_properties, egrid, pp, out);
                    }
                }
            },
            [&](i64 si, int team, std::vector<i64>& out) {
                o.cancel.checkpoint();
                if (only == nullptr || only[si] != 0) {
                    subject_run_pairs_edge_grid_team(scratches, team, si, subj, ig->e.data(), owners.data(),
                                                     subject_props.data(), intruder_props.data(),
                                                     o.different_properties, egrid, pp, out);
                }
            });
    };
    if (o.pool == POOL_TWO_LAYER && intr.n > 0) {
        // A two-layer check may go to the device lane first (CheckOptions::lane_budget_bytes),
        // its hollow subjects left to the CPU from the start; the CPU pipeline then answers
        // only the subjects the lane handed back. No order frame enters a two-layer verdict (the
        // subject layer's part leads), so a hierarchical problem's frames do not matter here.
        // A net constraint goes with it (each side's group nets).
        const bool lane_eligible = !o.negative && !o.return_edge_ids && o.lane_budget_bytes > 0 &&
                                   !o.different_properties &&
                                   static_cast<i64>(sg.e.size() + ig->e.size()) >= o.lane_min_edges;
        if (lane_eligible) {
            const std::vector<std::uint8_t> hollow = hollow_subjects(sg, pp, T);
            lane_answered = run_device_lane_two_layer(sg, *ig, rules.query(), o, hollow.data(), lane_answer, dbg,
                                                      pp.subject_nets, pp.intruder_nets, pp.twin_edge_owner);
        }
        if (!lane_answered || lane_answer.host_subject_count > 0) {
            run_cpu_two_layer(lane_answered ? lane_answer.host_subjects.data() : nullptr);
        }
    }
    // THE CPU PIPELINE of a self or own-polygon check, over the subjects `only` marks (every
    // subject when null), into `blocks`
    auto run_cpu_pipeline = [&](const std::uint8_t* only) {
        if (scratches.empty()) {
            scratches.resize(static_cast<std::size_t>(T));
        }
        Grid bgrid;
        if (o.pool == POOL_SELF) {
            polygon_bbox_grid(*ig, d, T, bgrid);
        } else {
            // POOL_INTRA only compares edges within each subject polygon: no inter-polygon grid
            bgrid.reset_empty();
        }
        const int Tk = threads_for(block_work(sg, *ig), kBlockGrain, T);
        const i64 block = pick_block(subj.n, Tk);
        run_segments(
            plan_segments(subj, block, o.split_big_subjects ? Tk : 1), Tk, scratches, blocks,
            [&](i64 lo, i64 hi, Scratch& sc, std::vector<i64>& out) {
                for (i64 si = lo; si < hi; ++si) {
                    o.cancel.checkpoint();
                    if (only == nullptr || only[si] != 0) {
                        subject_run_pairs(sc, si, subj, intr, bgrid, pp, o.pool, out);
                    }
                }
            },
            [&](i64 si, int team, std::vector<i64>& out) {
                o.cancel.checkpoint();
                if (only == nullptr || only[si] != 0) {
                    subject_run_pairs_team(scratches, team, si, subj, intr, bgrid, pp, o.pool, out);
                }
            });
    };
    if (o.pool != POOL_TWO_LAYER) {
        // A self-pool check may go to the device lane first (CheckOptions::lane_budget_bytes);
        // the CPU pipeline then answers only the subjects the lane handed back. The device
        // settles the one-polygon order rule in the layout's own frame, so a problem whose
        // order frame is turned or mirrored (a cell placed once in one orientation, on the
        // hierarchical pass) stays on the CPU, which orders in that frame.
        // An own-polygon check (width, notch) goes there the same way, its partners, shields and
        // scan set the subject's own edges.
        // A net constraint (a self pool; the group nets) goes with it, without the tandem.
        const int* frame = o.order_frames[0];
        const bool identity_frame = frame[0] == 1 && frame[1] == 0 && frame[2] == 0 && frame[3] == 1;
        const bool lane_eligible = !o.negative && !o.return_edge_ids && (o.pool == POOL_SELF || o.pool == POOL_INTRA) &&
                                   o.lane_budget_bytes > 0 && (!by_net || o.pool == POOL_SELF) &&
                                   o.order_frame_count == 1 && identity_frame &&
                                   static_cast<i64>(sg.e.size()) >= o.lane_min_edges;
        // THE TANDEM (route 4, lane.hpp tandem_share; self-pool checks): the CPU pipeline answers
        // the first subjects -- the share of the edges the measured costs size so both halves
        // end together -- on a thread of its own, while this thread has the device answer the
        // rest (the lane is held, and let go, by the thread that runs it)
        const i64 host_first = lane_eligible && o.pool == POOL_SELF && !by_net
                                   ? tandem_subjects(sg, lane::tandem_share(lane::Op::Space,
                                                                            static_cast<double>(sg.e.size())))
                                   : 0;
        if (host_first > 0) {
            std::vector<std::uint8_t> first(static_cast<std::size_t>(subj.n), 0);
            std::fill_n(first.begin(), host_first, static_cast<std::uint8_t>(1));
            std::exception_ptr cpu_error;
            std::thread cpu_half([&] {
                try {
                    run_cpu_pipeline(first.data());
                } catch (...) {
                    cpu_error = std::current_exception();
                }
            });
            // the device's own host work (its uploads' narrowing) on few cores: the CPU half
            // has the team
            const int team = omp_get_max_threads();
            omp_set_num_threads(2);
            try {
                lane_answered = run_device_lane(sg, rules.query(), o, lane_answer, dbg, host_first);
            } catch (...) {
                omp_set_num_threads(team);
                cpu_half.join();
                throw;
            }
            omp_set_num_threads(team);
            cpu_half.join();
            if (cpu_error) std::rethrow_exception(cpu_error);
            // then the subjects past the CPU's half that the device handed back -- or all of
            // them when it declined the check
            std::vector<std::uint8_t> rest(static_cast<std::size_t>(subj.n), 0);
            bool any = false;
            for (i64 s = host_first; s < subj.n; ++s) {
                rest[static_cast<std::size_t>(s)] = lane_answered ? lane_answer.host_subjects[static_cast<std::size_t>(s)] : 1;
                any |= rest[static_cast<std::size_t>(s)] != 0;
            }
            if (any) run_cpu_pipeline(rest.data());
        } else {
            lane_answered = lane_eligible && run_device_lane(sg, rules.query(), o, lane_answer, dbg, 0, pp.subject_nets);
            if (!lane_answered || lane_answer.host_subject_count > 0) {
                run_cpu_pipeline(lane_answered ? lane_answer.host_subjects.data() : nullptr);
            }
        }
    }
    o.cancel.checkpoint();
    scratches.clear();
    scratches.shrink_to_fit();

    // every subject on the CPU (a device answer lost or rejected after the device answered)
    auto rerun_on_cpu = [&] {
        if (o.pool == POOL_TWO_LAYER) {
            run_cpu_two_layer(nullptr);
        } else {
            run_cpu_pipeline(nullptr);
        }
    };

    // THE ROWS: the lane's first (widened in parallel straight from its pinned buffer), then
    // the CPU pipeline's blocks
    RawVector<i64> merged;
    const i64 lane_values = lane_answered ? lane_answer.row_count * 10 : 0;
    concat_blocks(blocks, merged, T, lane_values);
    if (lane_values > 0) {
        const bool widened = lane_answer.widen_rows_into(merged.data(), T);
        dbg.line("device_lane_rows", kernel, kv("rows", lane_answer.row_count) + kv("widened", widened ? 1 : 0) +
                                                 kvf("widen_s", lane_answer.widen_s, "%.4f"));
        if (!widened) {
            // THE DEVICE FAILED AFTER IT ANSWERED (lost or reset while its rows were read
            // back): its rows are dropped and the CPU pipeline answers every subject, the ones
            // it already answered included, so the call's answer is the CPU's alone
            lane_answer.release();
            lane_answered = false;
            blocks.clear();
            merged = RawVector<i64>();
            rerun_on_cpu();
            scratches.clear();
            scratches.shrink_to_fit();
            concat_blocks(blocks, merged, T, 0);
        }
    }
    lane_answer.release();
    blocks.clear();
    blocks.shrink_to_fit();
    // Validate and order the complete delivery while its source keys still align.
    // Rectangle filtering compacts rows, including a rejected answer's CPU replacement.
    Clock merge_t;
    if (lane_answered && lane_values > 0) {
        const i64 rejected = o.pool == POOL_TWO_LAYER ? canonical_two_layer_rows(merged, sg, *ig, pp, lane_answer, T)
                                                      : canonical_subject_rows(merged, sg, pp, lane_answer, T, o.pool);
        if (rejected) {
            lane_answered = false;
            merged = RawVector<i64>();
            rerun_on_cpu();
            scratches.clear();
            scratches.shrink_to_fit();
            concat_blocks(blocks, merged, T, 0);
            blocks.clear();
            blocks.shrink_to_fit();
            lane::reject_answer(lane::Op::Space,
                                o.pool == POOL_TWO_LAYER ? "two-layer"
                                : o.pool == POOL_INTRA   ? "width"
                                                         : (o.different_polygons ? "isolated" : "space"),
                                lane_answer.row_count, rejected);
            dbg.line("device_rows_rejected", kernel, kv("result_rows", static_cast<long long>(merged.size() / 10)));
        }
    }
    if (o.negative) negative_rows(merged, sg, *ig, rules, o);
    if (o.rect_modes) filter_rect_rows(merged, sg, o.rect_modes, o.whole_edges && !o.negative,
                                      o.return_edge_ids && !o.negative);
    const i64 total_rows = static_cast<i64>(merged.size() / 10);
    dbg.line("pair_kernel", kernel, kv("subjects", subj.n) + kv("intruders", intr.n) +
                                        kv("result_rows", total_rows));
    // the run's measured costs, per operation: a two-layer (own-polygon, net-constrained) call's
    // under its own feedback
    auto finish_call = [&](i64 rows) {
        if (o.pool == POOL_SELF && !by_net) {
            lane::finish_run_call(lane::Op::Space, run_key, static_cast<double>(sg.e.size()), static_cast<double>(rows),
                                  total.seconds(), lane_answered, lane_answer.prediction);
        } else {
            const double edges = static_cast<double>(sg.e.size() + (o.pool == POOL_TWO_LAYER ? ig->e.size() : 0));
            lane::finish_widened_call(run_key, edges, static_cast<double>(rows), total.seconds(), lane_answered,
                                      lane_answer.prediction);
        }
    };
    if (total_rows == 0) {
        finish_call(0);
        dbg.line("complete", total, kv("result_rows", 0));
        return;
    }

    // Self-polygon checks write a raw marker container: distinct edge pairs
    // at a pinch may have identical point markers and must remain distinct.
    // Other checks deliver a set, deduplicated after rectangle filtering.
    const int ncols = o.return_source_ids ? 10 : 8;
    std::vector<std::uint8_t> keep;
    i64 n_dup = 0;
    if (o.pool != POOL_INTRA) {
        const i64* m = merged.data();
        auto hash = [&](i64 i) {
            std::uint64_t h = kFnvOffset;
            for (int c = 0; c < ncols; ++c) h = (h ^ static_cast<std::uint64_t>(m[10 * i + c])) * kFnvPrime;
            return h;
        };
        auto same = [&](i64 j, i64 i) {
            for (int c = 0; c < ncols; ++c)
                if (m[10 * j + c] != m[10 * i + c]) return false;
            return true;
        };
        n_dup = dedup_keep_mask(total_rows, hash, same, T, keep);
    }
    const i64 rows = total_rows - n_dup;
    result.rows = rows;
    result.first.resize(static_cast<std::size_t>(rows) * 4);
    result.second.resize(static_cast<std::size_t>(rows) * 4);
    if (o.return_source_ids) {
        result.subject_source_ids.resize(static_cast<std::size_t>(rows));
        result.intruder_source_ids.resize(static_cast<std::size_t>(rows));
    }
    {
        // Gather the surviving rows in order: chunks of rows, the first output row of each chunk
        // from the survivor counts of the chunks before it.
        const int Tg = threads_for(total_rows, static_cast<i64>(1) << 17, T);
        std::vector<i64> base(static_cast<std::size_t>(Tg) + 1, 0);
        auto lo_of = [&](int t) { return total_rows * t / Tg; };
        if (n_dup != 0) {
#pragma omp parallel for num_threads(Tg) schedule(static, 1) if (Tg > 1)
            for (int t = 0; t < Tg; ++t) {
                i64 c = 0;
                for (i64 i = lo_of(t); i < lo_of(t + 1); ++i) c += keep[static_cast<std::size_t>(i)];
                base[static_cast<std::size_t>(t) + 1] = c;
            }
            for (int t = 0; t < Tg; ++t) base[static_cast<std::size_t>(t) + 1] += base[static_cast<std::size_t>(t)];
        } else {
            for (int t = 0; t <= Tg; ++t) base[static_cast<std::size_t>(t)] = lo_of(t);
        }
        i64* first = result.first.data();
        i64* second = result.second.data();
        const i64* gs = sg.group_ids.data();
        const i64* gi = ig->group_ids.data();
        std::int32_t* subject_ids = o.return_source_ids ? result.subject_source_ids.data() : nullptr;
        std::int32_t* intruder_ids = o.return_source_ids ? result.intruder_source_ids.data() : nullptr;
#pragma omp parallel for num_threads(Tg) schedule(static, 1) if (Tg > 1)
        for (int t = 0; t < Tg; ++t) {
            i64 w = base[static_cast<std::size_t>(t)];
            for (i64 i = lo_of(t); i < lo_of(t + 1); ++i) {
                if (n_dup != 0 && !keep[static_cast<std::size_t>(i)]) continue;
                const i64* r = merged.data() + 10 * i;
                std::memcpy(first + 4 * w, r, 4 * sizeof(i64));
                std::memcpy(second + 4 * w, r + 4, 4 * sizeof(i64));
                if (subject_ids != nullptr) {
                    subject_ids[w] = static_cast<std::int32_t>(o.return_edge_ids && !o.negative ? r[8] : gs[r[8]]);
                    intruder_ids[w] = o.negative ? subject_ids[w] :
                        static_cast<std::int32_t>(o.return_edge_ids ? r[9] : gi[r[9]]);
                }
                ++w;
            }
        }
    }
    finish_call(result.rows);
    dbg.line("result_merge_dedup", merge_t, kv("before", total_rows) + kv("after", rows) + kv("removed", n_dup));
    dbg.line("complete", total, kv("result_rows", rows));
}

}  // namespace davinci::checks
