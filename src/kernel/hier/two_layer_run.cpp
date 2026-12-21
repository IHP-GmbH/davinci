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

#include "hier/two_layer_detail.hpp"

namespace davinci::hier {

// The orientation codes (0..7) the occurrences of cell `cd` are placed in, as a bit set
// (bit k: code k). Members of an array share their placement's orientation, so the first
// member stands for all. O(occurrences x depth).
static unsigned placement_orientations(const Index& ix, const CellData& cd) {
    i64 nocc = 0;
    const i32* occ = ix.occurrences(cd.cell, nocc);
    std::vector<Step> steps;
    unsigned codes = 0;
    for (i64 o = 0; o < nocc; ++o) {
        Trans t;
        ix.path(occ[o], steps, t, 0);
        codes |= 1u << t.code;
    }
    return codes;
}

// The check options of one cell's space problem: an order frame per orientation in
// `codes` (the linear part of each placement), so the kernel decides an order-dependent
// shield verdict in the top frame -- or refuses it when the orientations disagree.
static checks::CheckOptions framed_options(const checks::CheckOptions& o, unsigned codes) {
    checks::CheckOptions framed = o;
    framed.order_frame_count = 0;
    for (int code = 0; code < 8; ++code) {
        if ((codes >> code & 1u) == 0) continue;
        Trans t;
        t.code = code;
        i64 a = 0, b = 0, c = 0, d = 0;
        t.apply(1, 0, a, c);  // the image of the x axis: the map's first column
        t.apply(0, 1, b, d);
        int* m = framed.order_frames[framed.order_frame_count++];
        m[0] = static_cast<int>(a);
        m[1] = static_cast<int>(b);
        m[2] = static_cast<int>(c);
        m[3] = static_cast<int>(d);
    }
    if (framed.order_frame_count == 0) framed.order_frame_count = 1;  // no occurrence: the identity
    return framed;
}

// Every (cell, context) problem, heaviest first, in parallel: `enclosed`
// and / or `not` from one gathering, or (`want_space`) the space form's
// pairs, held in the enclosed slot (`res[0]`) for the emission.
static void run_ops(TwoLayer::Impl& m, bool want_enclosed, bool want_not, checks::CompareOp op,
                    const checks::CheckOptions& o, bool want_space = false) {
    struct Prob {
        std::size_t cell;
        std::size_t k;
        std::size_t weight;
    };
    std::vector<Prob> probs;
    for (std::size_t c = 0; c < m.cells.size(); ++c) {
        CellData& cd = m.cells[c];
        if (want_enclosed || want_space) cd.res[0].assign(cd.ctx.size(), {});
        if (want_not) cd.res[1].assign(cd.ctx.size(), {});
        for (std::size_t k = 0; k < cd.ctx.size(); ++k) {
            const std::size_t w = k == 0 ? cd.own.size() : cd.ctx[k].comps.size() + cd.ctx[k].items.size();
            probs.push_back(Prob{c, k, w});
        }
    }
    std::stable_sort(probs.begin(), probs.end(), [](const Prob& a, const Prob& b) { return a.weight > b.weight; });
    // the space form decides an order-dependent shield verdict in the top frame: per cell
    // the orientations its occurrences are placed in (frames for the kernel)
    std::vector<unsigned> orientation;
    if (want_space) {
        orientation.resize(m.cells.size());
        for (std::size_t c = 0; c < m.cells.size(); ++c) {
            orientation[c] = placement_orientations(*m.index, m.cells[c]);
        }
    }
    ErrorSink sink;
    const i64 np = static_cast<i64>(probs.size());
    const bool timed = debug_on();
    std::vector<ProblemCost> costs(timed ? probs.size() : 0);
    std::vector<double> seconds(timed ? probs.size() : 0, 0.0);
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 1)
    for (i64 p = 0; p < np; ++p) {
        sink.run([&] {
            const Prob& pr = probs[static_cast<std::size_t>(p)];
            CellData& cd = m.cells[pr.cell];
            Results enc, nots;
            const double t_start = timed ? now() : 0.0;
            if (want_space) {
                solve_space(cd, pr.k, op, framed_options(o, orientation[pr.cell]), enc);
                cd.res[0][pr.k] = std::move(enc);
            } else {
                solve(cd, pr.k, want_enclosed, want_not, op, o, enc, nots,
                      timed ? &costs[static_cast<std::size_t>(p)] : nullptr);
                if (want_enclosed) cd.res[0][pr.k] = std::move(enc);
                if (want_not) cd.res[1][pr.k] = std::move(nots);
            }
            if (timed) seconds[static_cast<std::size_t>(p)] = now() - t_start;
        });
    }
    sink.rethrow();
    if (timed) {
        // the slowest problems, with what drives their cost
        std::vector<std::size_t> order(probs.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        const std::size_t shown = std::min<std::size_t>(order.size(), 8);
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(shown), order.end(),
                          [&](std::size_t a, std::size_t b) { return seconds[a] > seconds[b]; });
        double total = 0.0;
        for (double s : seconds) total += s;
        std::fprintf(stderr, "[hier] problems %zu, summed %.3f s\n", probs.size(), total);
        for (std::size_t r = 0; r < shown; ++r) {
            const std::size_t p = order[r];
            const ProblemCost& c = costs[p];
            std::fprintf(stderr,
                         "[hier]   problem cell %zu ctx %zu weight %zu: %.3f s (merge %.3f enclosed %.3f not %.3f)"
                         " comps %zu foreign subjects %zu pieces %zu (rectangles read %zu) metal %zu\n",
                         probs[p].cell, probs[p].k, probs[p].weight, seconds[p], c.merge, c.enclosed, c.not_part,
                         c.comps, c.foreign_subjects, c.pieces, c.rect_pieces, c.metal);
        }
    }
    for (CellData& cd : m.cells) {
        if (want_enclosed || want_space) cd.have[0] = true;
        if (want_not) cd.have[1] = true;
    }
    malloc_trim(0);  // the problems' transients, freed across every thread's arena
}

static void emit_all(TwoLayer::Impl& m, int which, std::vector<i64>& a, std::vector<i64>& b,
                     std::vector<i64>& s) {
    std::vector<Emitted> per(m.cells.size());
    ErrorSink sink;
    const i64 nc = static_cast<i64>(m.cells.size());
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 1)
    for (i64 c = 0; c < nc; ++c) {
        sink.run([&] { emit_cell(*m.index, m.cells[static_cast<std::size_t>(c)], which, per[static_cast<std::size_t>(c)]); });
    }
    sink.rethrow();
    // concatenated in cell order, each part freed once appended (the
    // reserved answer's pages are touched only as written), so the answer is
    // held once plus one cell's part; a part that is the whole answer is
    // moved, not copied
    std::size_t na = 0, nb = 0, ns = 0;
    for (const auto& e : per) {
        na += e.a.size();
        nb += e.b.size();
        ns += e.s.size();
    }
    a.clear();
    b.clear();
    s.clear();
    auto join = [](std::vector<i64>& out, std::vector<i64>& part, std::size_t total) {
        if (part.size() == total) {
            out.swap(part);
        } else {
            if (out.capacity() < total) out.reserve(total);
            out.insert(out.end(), part.begin(), part.end());
        }
        std::vector<i64>().swap(part);
    };
    for (auto& e : per) {
        join(a, e.a, na);
        join(b, e.b, nb);
        join(s, e.s, ns);
    }
}

void TwoLayer::count_held() {
    stats_.held_enclosed = 0;
    stats_.held_not = 0;
    for (const CellData& cd : impl_->cells) {
        for (const Results& r : cd.res[0]) stats_.held_enclosed += static_cast<i64>(r.size());
        for (const Results& r : cd.res[1]) stats_.held_not += static_cast<i64>(r.size());
    }
}

void TwoLayer::release(int which) {
    for (CellData& cd : impl_->cells) {
        std::vector<Results>().swap(cd.res[which]);
        cd.have[which] = false;
    }
    count_held();
}

void TwoLayer::enclosed(checks::CompareOp op, checks::CheckOptions o, std::vector<i64>& first,
                        std::vector<i64>& second) {
    const double d = op == checks::CompareOp::Le ? o.rule_dbu + o.one_dbu : o.rule_dbu;
    if (d > static_cast<double>(opt_.reach)) {
        throw std::invalid_argument("hier: an enclosed distance beyond the context reach");
    }
    if (!exact()) throw std::logic_error(kCrossing);
    if (opt_.partners) throw std::logic_error("hier: enclosed asked of a pass built for space");
    // enclosed: the subject's edge faces empty space, the intruder's edge
    // faces material, and the two belong to different polygons
    o.subject_faces = checks::FacingSide::Empty;
    o.partner_faces = checks::FacingSide::Material;
    o.different_polygons = true;
    o.pool = checks::POOL_TWO_LAYER;
    // one thread per problem: the problems themselves run in parallel, so
    // no check spreads its own work (no thread team for a big subject)
    o.threads = 1;
    o.split_big_subjects = false;
    o.return_source_ids = true;
    o.debug = false;
    Impl& m = *impl_;
    double t0 = now();
    // the not of the same subject shapes comes from the same gathering
    const bool with_not = m.cells.empty() || !m.cells.front().have[1];
    run_ops(m, true, with_not, op, o);
    debug_line("compute (enclosed + not)", now() - t0);
    std::vector<i64> pairs, unused_b, unused_s;
    emit_all(m, 0, pairs, unused_b, unused_s);
    release(0);
    const std::size_t n = pairs.size() / 8;
    first.resize(4 * n);
    second.resize(4 * n);
    for (std::size_t r = 0; r < n; ++r) {
        std::copy(pairs.begin() + static_cast<std::ptrdiff_t>(8 * r), pairs.begin() + static_cast<std::ptrdiff_t>(8 * r + 4),
                  first.begin() + static_cast<std::ptrdiff_t>(4 * r));
        std::copy(pairs.begin() + static_cast<std::ptrdiff_t>(8 * r + 4), pairs.begin() + static_cast<std::ptrdiff_t>(8 * r + 8),
                  second.begin() + static_cast<std::ptrdiff_t>(4 * r));
    }
    stats_.t_enclosed = now() - t0;
    if (debug_on()) std::fprintf(stderr, "[hier] enclosed %zu pairs %.3f s rss %.0f MB\n", n, stats_.t_enclosed, rss_mb());
}

void TwoLayer::space(checks::CompareOp op, checks::CheckOptions o, std::vector<i64>& first,
                     std::vector<i64>& second) {
    if (!opt_.partners) throw std::logic_error("hier: space asked of a pass built without partners");
    const double d = op == checks::CompareOp::Le ? o.rule_dbu + o.one_dbu : o.rule_dbu;
    if (d > static_cast<double>(opt_.reach)) {
        throw std::invalid_argument("hier: a space distance beyond the context reach");
    }
    if (!exact()) throw std::logic_error(kCrossing);
    if (opt_.cut_partners && (o.whole_edges || o.min_proj_dbu > 0 || o.max_proj_dbu >= 0)) {
        throw std::invalid_argument("hier: a whole-edge space check on a pass whose partners are cut");
    }
    // space: two edges facing each other across empty space, of one
    // polygon or of two; the self pool of each problem's polygons
    o.subject_faces = checks::FacingSide::Empty;
    o.partner_faces = checks::FacingSide::Empty;
    o.different_polygons = false;
    o.pool = checks::POOL_SELF;
    o.threads = 1;
    o.split_big_subjects = false;
    o.return_source_ids = true;
    o.debug = false;
    Impl& m = *impl_;
    const double t0 = now();
    o.lane_layers = {m.lane_identity, m.lane_identity};
    run_ops(m, false, false, op, o, true);
    debug_line("compute (space)", now() - t0);
    std::vector<i64> pairs, unused_b, unused_s;
    emit_all(m, 0, pairs, unused_b, unused_s);
    release(0);
    // EACH PAIR ONCE: its two edges ordered in place, then an ORDER of the
    // rows sorted and the repeats skipped (a pair of two occurrences' shapes
    // is found from both, a twin's from each copy). Held at the peak: the
    // found rows (64 B each), their order (4 B each, 8 past 2^32 rows) and
    // the answer (64 B per distinct pair) -- no second copy of the rows.
    const std::size_t found = pairs.size() / 8;
    for (std::size_t r = 0; r < found; ++r) {
        i64* p = pairs.data() + 8 * r;
        if (!o.negative && std::lexicographical_compare(p + 4, p + 8, p, p + 4)) std::swap_ranges(p, p + 4, p + 4);
    }
    auto less = [&](std::size_t a, std::size_t b) {
        const i64* pa = pairs.data() + 8 * a;
        const i64* pb = pairs.data() + 8 * b;
        return std::lexicographical_compare(pa, pa + 8, pb, pb + 8);
    };
    auto same = [&](std::size_t a, std::size_t b) {
        return std::equal(pairs.data() + 8 * a, pairs.data() + 8 * a + 8, pairs.data() + 8 * b);
    };
    auto answer = [&](auto& order) {
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), less);
        std::size_t distinct = 0;
        for (std::size_t k = 0; k < order.size(); ++k) distinct += (k == 0 || !same(order[k], order[k - 1])) ? 1 : 0;
        first.resize(4 * distinct);
        second.resize(4 * distinct);
        std::size_t w = 0;
        for (std::size_t k = 0; k < order.size(); ++k) {
            if (k > 0 && same(order[k], order[k - 1])) continue;
            const i64* p = pairs.data() + 8 * static_cast<std::size_t>(order[k]);
            std::copy(p, p + 4, first.begin() + static_cast<std::ptrdiff_t>(4 * w));
            std::copy(p + 4, p + 8, second.begin() + static_cast<std::ptrdiff_t>(4 * w));
            ++w;
        }
        return distinct;
    };
    std::size_t distinct = 0;
    if (found <= std::numeric_limits<std::uint32_t>::max()) {
        std::vector<std::uint32_t> order(found);
        distinct = answer(order);
    } else {
        std::vector<std::uint64_t> order(found);
        distinct = answer(order);
    }
    std::vector<i64>().swap(pairs);
    stats_.space_duplicates = static_cast<i64>(found - distinct);
    stats_.t_space = now() - t0;
    if (debug_on()) {
        std::fprintf(stderr, "[hier] space %zu pairs (%lld repeats) %.3f s rss %.0f MB\n", distinct,
                     static_cast<long long>(stats_.space_duplicates), stats_.t_space, rss_mb());
    }
}

// The rows `not_` would answer, flat, without emitting them: the not is
// computed per cell and context if it is not held yet, and kept for the
// `not_` that may follow (freed there, or with the pass). Lets a caller
// refuse an answer that would be far larger flat than the subject's stored
// rows before a vertex of it is written. O(occurrences + components).
i64 TwoLayer::not_rows() {
    if (!exact()) throw std::logic_error(kCrossing);
    Impl& m = *impl_;
    const bool have = !m.cells.empty() && m.cells.front().have[1];
    if (!have) run_ops(m, false, true, checks::CompareOp::Lt, checks::CheckOptions{});
    count_held();
    std::vector<i64> per(m.cells.size(), 0);
    ErrorSink sink;
    const i64 nc = static_cast<i64>(m.cells.size());
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 1)
    for (i64 c = 0; c < nc; ++c) {
        sink.run([&] { per[static_cast<std::size_t>(c)] = count_cell(*m.index, m.cells[static_cast<std::size_t>(c)]); });
    }
    sink.rethrow();
    i64 total = 0;
    for (i64 n : per) total += n;
    return total;
}

void TwoLayer::not_(std::vector<i64>& x, std::vector<i64>& y, std::vector<i64>& sizes) {
    if (!exact()) throw std::logic_error(kCrossing);
    Impl& m = *impl_;
    double t0 = now();
    const bool have = !m.cells.empty() && m.cells.front().have[1];
    if (!have) run_ops(m, false, true, checks::CompareOp::Lt, checks::CheckOptions{});
    emit_all(m, 1, x, y, sizes);
    release(1);
    stats_.t_not = now() - t0;
    if (debug_on()) std::fprintf(stderr, "[hier] not %zu rings %.3f s rss %.0f MB\n", sizes.size(), stats_.t_not, rss_mb());
}

}  // namespace davinci::hier

namespace davinci::hier::operand {

TwoLayerPass::TwoLayerPass(const HierarchyView& hierarchy, const RowsView& subject, const RowsView& intruder,
                           i64 reach, bool use_band, int threads, bool partners, bool cut_partners, bool share_lattices)
    : pass_(hierarchy, subject, intruder, {.reach = reach, .use_band = use_band, .partners = partners,
                                          .cut_partners = cut_partners, .share_lattices = share_lattices,
                                          .threads = threads}) {}

void TwoLayerPass::distance(bool space, bool le, double rule, checks::Metric metric, double angle,
                            checks::ZeroDistance zero_distance, bool shielded, bool whole_edges,
                            i64 min_projection, i64 max_projection, i64 lane_budget, i64 lane_min_edges,
                            unsigned rect_modes, bool negative, PairRows& out) {
    checks::CheckOptions options;
    options.rule_dbu = rule;
    options.metric = metric;
    options.angle_limit_deg = angle;
    options.zero_distance = zero_distance;
    options.with_shielding = shielded;
    options.whole_edges = whole_edges;
    options.min_proj_dbu = min_projection;
    options.max_proj_dbu = max_projection;
    options.lane_budget_bytes = lane_budget;
    options.lane_min_edges = lane_min_edges;
    options.rect_modes = rect_modes;
    options.negative = negative;
    std::lock_guard lock(mutex_);
    if (space) {
        pass_.space_cmp(le, options, out.first, out.second);
    } else {
        pass_.enclosed_cmp(le, options, out.first, out.second);
    }
}

void TwoLayerPass::subtract(bridge::RingStream& out) {
    std::lock_guard lock(mutex_);
    pass_.not_(out.x, out.y, out.sizes);
}

i64 TwoLayerPass::not_rows() {
    std::lock_guard lock(mutex_);
    return pass_.not_rows();
}

TwoLayerStats TwoLayerPass::stats() const {
    std::lock_guard lock(mutex_);
    return pass_.stats();
}

}  // namespace davinci::hier::operand

namespace davinci::hier::command {

RowsView ring_view(const Column& x, const Column& y, bool wide, const Column& sizes,
                   int64_t rings, int64_t vertices) {
    return {.x = vertices ? x.data : nullptr, .y = vertices ? y.data : nullptr,
            .coords64 = wide, .sizes = rings ? sizes.words() : nullptr, .n = rings};
}

HierarchyView hierarchy_view(int64_t cells, const Column& tops, int64_t top_count,
                             const int64_t* const* fields, int64_t singles, int64_t arrays) {
    HierarchyView h{
        .cell_count = cells,
        .s_parent = fields[0], .s_child = fields[1], .s_code = fields[2],
        .s_x = fields[3], .s_y = fields[4], .n_sref = singles,
        .a_parent = fields[5], .a_child = fields[6], .a_code = fields[7],
        .a_x = fields[8], .a_y = fields[9], .a_cols = fields[10], .a_rows = fields[11],
        .a_cx = fields[12], .a_cy = fields[13], .a_rx = fields[14], .a_ry = fields[15],
        .n_aref = arrays
    };
    h.tops.assign(tops.words(), tops.words() + top_count);
    return h;
}

}  // namespace davinci::hier::command
