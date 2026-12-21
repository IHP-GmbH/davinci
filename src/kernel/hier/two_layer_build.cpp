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

// ---------------------------------------------------------------- construction

TwoLayer::TwoLayer(const HierarchyView& h, const RowsView& subject, const RowsView& intruder,
                   const TwoLayerOptions& options)
    : opt_(options), impl_(std::make_unique<Impl>()) {
    if (opt_.reach < 0) throw std::invalid_argument("hier: a negative reach");
    Impl& m = *impl_;
    static std::atomic<std::uint64_t> next_lane_identity{std::uint64_t{1} << 63};
    m.lane_identity = next_lane_identity.fetch_add(1, std::memory_order_relaxed);
    m.threads = resolve_threads(opt_.threads);
    const i64 reach = opt_.reach;
    const i64 clip = 2 * reach + 2;
    double t0 = now();
    m.index = std::make_unique<Index>(h, std::vector<RowsView>{subject, intruder}, kS);
    const Index& ix = *m.index;
    stats_.t_index = now() - t0;
    debug_line("index", stats_.t_index);

    // the cells that own subject rows and are placed
    const LayerIndex& sl = ix.layer(kS);
    const LayerIndex& il = ix.layer(kI);
    t0 = now();
    m.big.build(il, m.threads);
    stats_.big_rows = static_cast<i64>(m.big.polys.size());
    stats_.big_tiles = m.big.runs();
    debug_line("big non-rectangles indexed", now() - t0);
    m.cell_slot.assign(static_cast<std::size_t>(ix.cell_count()), -1);
    for (i64 c = 0; c < ix.cell_count(); ++c) {
        i64 nn = 0;
        const i32* occ = ix.occurrences(static_cast<i32>(c), nn);
        i64 nocc = 0;
        for (i64 o = 0; o < nn; ++o) nocc += ix.node_members(occ[o]);
        const i64 own = sl.cell_off[static_cast<std::size_t>(c) + 1] - sl.cell_off[static_cast<std::size_t>(c)];
        if (own == 0 || nocc == 0) continue;
        m.cell_slot[static_cast<std::size_t>(c)] = static_cast<i32>(m.cells.size());
        CellData cd;
        cd.cell = static_cast<i32>(c);
        m.cells.push_back(std::move(cd));
        stats_.cells += 1;
        stats_.occurrences += nocc;
        stats_.own_shapes += own;
        stats_.flat_shapes += own * nocc;
    }

    // ---- local data per cell: own shapes, components, local intruders
    t0 = now();
    {
        ErrorSink sink;
        const i64 nc = static_cast<i64>(m.cells.size());
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 1)
        for (i64 k = 0; k < nc; ++k) {
            sink.run([&] {
                CellData& cd = m.cells[static_cast<std::size_t>(k)];
                const std::size_t c = static_cast<std::size_t>(cd.cell);
                for (i64 t = sl.cell_off[c]; t < sl.cell_off[c + 1]; ++t) cd.own.push_back(sl.cell_rows[static_cast<std::size_t>(t)]);
                const std::size_t n = cd.own.size();
                cd.obox.resize(n);
                cd.wbox.resize(n);
                cd.cbox.resize(n);
                cd.opath.resize(n);
                for (std::size_t i = 0; i < n; ++i) {
                    cd.obox[i] = sl.bbox[static_cast<std::size_t>(cd.own[i])];
                    cd.wbox[i] = cd.obox[i].grown(reach);
                    cd.cbox[i] = cd.obox[i].grown(clip);
                    cd.opath[i] = row_path(sl, cd.own[i], Trans{});
                    canonical(cd.opath[i]);  // so a twin compares equal
                }
                cd.ogrid.build(cd.obox.data(), nullptr, static_cast<i64>(n));
                cd.wgrid.build(cd.wbox.data(), nullptr, static_cast<i64>(n));
                // components: own shapes that touch, directly or through a subtree subject shape
                std::vector<i32> parent(n);
                std::iota(parent.begin(), parent.end(), 0);
                auto find = [&](i32 x) {
                    while (parent[static_cast<std::size_t>(x)] != x) {
                        x = parent[static_cast<std::size_t>(x)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(x)])];
                    }
                    return x;
                };
                auto unite = [&](i32 a, i32 b) {
                    a = find(a);
                    b = find(b);
                    if (a != b) parent[static_cast<std::size_t>(a)] = b;
                };
                for (std::size_t i = 0; i < n; ++i) {
                    cd.ogrid.query(cd.obox[i], [&](i32 j) {
                        if (static_cast<std::size_t>(j) != i) unite(static_cast<i32>(i), j);
                    });
                }
                cd.lrect.assign(n, {});
                cd.lpoly.assign(n, {});
                if (opt_.partners) cd.lnear.assign(n, {});
                std::vector<std::pair<i32, Path64>> subj_touch;  // (an own index it touches, polygon)
                std::vector<std::pair<i32, i64>> twin_of;        // (own index, the twin's cell)
                const Box q = sl.own_bb[c].grown(reach);
                ix.query(cd.cell, q, (1u << kS) | (1u << kI), nullptr, 0,
                         [&](int layer, i32 row, const Trans& t) {
                             const LayerIndex& li = ix.layer(layer);
                             const Box bb = t.apply(li.bbox[static_cast<std::size_t>(row)]);
                             if (layer == kS) {
                                 if (li.rows.cell[row] == cd.cell) return;  // an own shape
                                 i32 first = -1, twin = -1;
                                 Path64 path;
                                 cd.ogrid.query(bb, [&](i32 j) {
                                     if (first < 0) {
                                         first = j;
                                         path = row_path(li, row, t);
                                         canonical(path);
                                     } else {
                                         unite(first, j);
                                     }
                                     if (twin < 0 && cd.obox[static_cast<std::size_t>(j)] == bb && cd.opath[static_cast<std::size_t>(j)] == path) twin = j;
                                 });
                                 if (first < 0) {
                                     // THE SPACE FORM: within reach of own shapes, touching none
                                     if (!opt_.partners) return;
                                     const i32 slot = static_cast<i32>(cd.near.size());
                                     bool any = false;
                                     cd.wgrid.query(bb, [&](i32 j) {
                                         any = true;
                                         cd.lnear[static_cast<std::size_t>(j)].push_back(slot);
                                     });
                                     if (!any) return;
                                     path = row_path(li, row, t);
                                     canonical(path);
                                     cd.near.push_back(std::move(path));
                                     return;
                                 }
                                 if (twin >= 0) twin_of.emplace_back(twin, li.rows.cell[row]);
                                 subj_touch.emplace_back(first, std::move(path));
                                 return;
                             }
                             Path64 full;
                             cd.wgrid.query(bb, [&](i32 j) {
                                 const Box& clip = cd.cbox[static_cast<std::size_t>(j)];
                                 if (li.rect[static_cast<std::size_t>(row)]) {
                                     cd.lrect[static_cast<std::size_t>(j)].push_back(bb.clipped(clip));
                                     return;
                                 }
                                 for (Path64& piece : m.big.pieces(li, row, t, clip, full)) {
                                     cd.lpoly[static_cast<std::size_t>(j)].push_back(std::move(piece));
                                 }
                             });
                         });
                // number the components
                std::vector<i32> slot(n, -1);
                cd.comp.assign(n, 0);
                for (std::size_t i = 0; i < n; ++i) {
                    const i32 r = find(static_cast<i32>(i));
                    if (slot[static_cast<std::size_t>(r)] < 0) {
                        slot[static_cast<std::size_t>(r)] = static_cast<i32>(cd.members.size());
                        cd.members.emplace_back();
                    }
                    cd.comp[i] = slot[static_cast<std::size_t>(r)];
                    cd.members[static_cast<std::size_t>(cd.comp[i])].push_back(static_cast<i32>(i));
                }
                cd.csubj.assign(cd.members.size(), {});
                // A TWIN in the subtree (the same polygon on the same spot) leaves
                // the merge as it is; of the two, the cell first in the order of
                // occurrences answers -- this one everywhere, or the child, whose
                // context sees this cell's shape as a preceding twin
                cd.twins = static_cast<i64>(twin_of.size());
                cd.crossing = static_cast<i64>(subj_touch.size()) - cd.twins;
                for (const auto& [j, owner] : twin_of) {
                    if (owner < cd.cell) cd.core_skip.push_back(cd.comp[static_cast<std::size_t>(j)]);
                }
                std::sort(cd.core_skip.begin(), cd.core_skip.end());
                cd.core_skip.erase(std::unique(cd.core_skip.begin(), cd.core_skip.end()), cd.core_skip.end());
                for (auto& [j, path] : subj_touch) cd.csubj[static_cast<std::size_t>(cd.comp[static_cast<std::size_t>(j)])].push_back(std::move(path));
                cd.ctx.assign(1, Ctx{});
            });
        }
        sink.rethrow();
    }
    stats_.t_local = now() - t0;
    debug_line("local", stats_.t_local);

    // ---- contexts: the foreign geometry of every occurrence, keyed
    t0 = now();
    for (CellData& cd : m.cells) {
        i64 nn = 0;
        ix.occurrences(cd.cell, nn);
        cd.occ_ctx.assign(static_cast<std::size_t>(nn), 0);
    }
    if (opt_.use_band) {
        // a work item: a range of a cell's occurrence nodes, or one lattice node
        struct Work {
            i32 slot;
            i64 lo, hi;
            bool lattice;
            i64 weight;
        };
        std::vector<Work> work;
        for (std::size_t k = 0; k < m.cells.size(); ++k) {
            i64 nn = 0;
            const i32* occ = ix.occurrences(m.cells[k].cell, nn);
            const i64 own = static_cast<i64>(m.cells[k].own.size());
            for (i64 lo = 0; lo < nn; lo += kChunk) {
                work.push_back(Work{static_cast<i32>(k), lo, std::min(nn, lo + kChunk), false, own * (std::min(nn, lo + kChunk) - lo)});
            }
            for (i64 o = 0; o < nn; ++o) {
                if (ix.lattice(occ[o])) work.push_back(Work{static_cast<i32>(k), o, o + 1, true, own * ix.node_members(occ[o])});
            }
        }
        // the heaviest first
        std::stable_sort(work.begin(), work.end(), [](const Work& a, const Work& b) { return a.weight > b.weight; });
        const i64 nw = static_cast<i64>(work.size());
        ErrorSink sink;
        // THE INSTANCE PASS: a lattice node whose parent occurrence nothing
        // outside reaches (parent_keeps_lattice) takes the keying of the
        // first such node -- by node position -- of its placement and parent
        // orientation; only that one is keyed. share[w] = the work item whose
        // keying w takes, or -1. The first by position keeps every context id
        // as a keying of each node would number it.
        std::vector<i64> share(work.size(), -1);
        if (opt_.share_lattices) {
            std::vector<char> clear(work.size(), 0);
            std::vector<int> orient(work.size(), 0);
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 64)
            for (i64 w = 0; w < nw; ++w) {
                sink.run([&] {
                    const Work& wk = work[static_cast<std::size_t>(w)];
                    if (!wk.lattice) return;
                    const CellData& cd = m.cells[static_cast<std::size_t>(wk.slot)];
                    i64 nn = 0;
                    const i32* occ = ix.occurrences(cd.cell, nn);
                    clear[static_cast<std::size_t>(w)] =
                        parent_keeps_lattice(ix, cd, reach, occ[wk.lo], orient[static_cast<std::size_t>(w)]) ? 1 : 0;
                });
            }
            sink.rethrow();
            auto group_of = [&](std::size_t w) {
                const CellData& cd = m.cells[static_cast<std::size_t>(work[w].slot)];
                i64 nn = 0;
                const i32* occ = ix.occurrences(cd.cell, nn);
                const i32 place = ix.nodes()[static_cast<std::size_t>(occ[work[w].lo])].place;
                return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(place)) << 3) |
                       static_cast<std::uint64_t>(orient[w]);
            };
            std::unordered_map<std::uint64_t, std::size_t> first;
            for (std::size_t w = 0; w < work.size(); ++w) {
                if (!clear[w]) continue;
                auto got = first.emplace(group_of(w), w);
                if (!got.second && work[w].lo < work[got.first->second].lo) got.first->second = w;
            }
            for (std::size_t w = 0; w < work.size(); ++w) {
                if (!clear[w]) continue;
                const std::size_t rep = first[group_of(w)];
                if (rep != w) share[w] = static_cast<i64>(rep);
            }
        }
        debug_line("instance pass: parents tested", now() - t0);
        // the big / keyhole near partners' tables, built once each when met
        PartnerRows partner_rows;
        if (opt_.partners) partner_rows.prepare(ix.layer(kS));
        // per work item: the distinct contexts it met, and its local ids (0 = nothing foreign)
        std::vector<std::vector<Ctx>> wctx(work.size());
        std::vector<std::vector<i32>> wocc(work.size());
        // a keying slot only for the lattice items keyed here (not those that
        // share another's, nor node ranges): 4 B a work item for the slot
        // number, 64 B a keyed lattice item for the slot
        std::vector<i32> lat_slot(work.size(), -1);
        i32 keyed_lattices = 0;
        for (std::size_t w = 0; w < work.size(); ++w) {
            if (work[w].lattice && share[w] < 0) lat_slot[w] = keyed_lattices++;
        }
        std::vector<CellData::LatticeKeying> wlat(static_cast<std::size_t>(keyed_lattices));
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 1)
        for (i64 w = 0; w < nw; ++w) {
            sink.run([&] {
                const Work& wk = work[static_cast<std::size_t>(w)];
                if (share[static_cast<std::size_t>(w)] >= 0) return;  // another node's keying serves it
                const CellData& cd = m.cells[static_cast<std::size_t>(wk.slot)];
                i64 nn = 0;
                const i32* occ = ix.occurrences(cd.cell, nn);
                Keyer key(ix, cd, m.big, partner_rows, reach, opt_.partners, opt_.cut_partners,
                          wctx[static_cast<std::size_t>(w)]);
                if (wk.lattice) {
                    lattice_pass(ix, cd, reach, occ[wk.lo], key,
                                 wlat[static_cast<std::size_t>(lat_slot[static_cast<std::size_t>(w)])]);
                    return;
                }
                auto& out_occ = wocc[static_cast<std::size_t>(w)];
                out_occ.assign(static_cast<std::size_t>(wk.hi - wk.lo), 0);
                for (i64 o = wk.lo; o < wk.hi; ++o) {
                    if (!ix.lattice(occ[o])) out_occ[static_cast<std::size_t>(o - wk.lo)] = key(occ[o], 0);
                }
            });
        }
        sink.rethrow();
        partner_rows.release();
        debug_line("contexts keyed", now() - t0);
        // merge per cell -- the node ranges by position, then the lattices by
        // position -- so the ids do not depend on the schedule
        std::vector<std::vector<std::size_t>> by_cell(m.cells.size());
        for (std::size_t w = 0; w < work.size(); ++w) by_cell[static_cast<std::size_t>(work[w].slot)].push_back(w);
        const i64 nc = static_cast<i64>(m.cells.size());
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 1)
        for (i64 k = 0; k < nc; ++k) {
            sink.run([&] {
                CellData& cd = m.cells[static_cast<std::size_t>(k)];
                auto& ws = by_cell[static_cast<std::size_t>(k)];
                std::sort(ws.begin(), ws.end(), [&](std::size_t a, std::size_t b) {
                    return std::make_pair(work[a].lattice, work[a].lo) < std::make_pair(work[b].lattice, work[b].lo);
                });
                std::unordered_map<std::uint64_t, std::vector<i32>> seen;
                std::unordered_map<std::size_t, std::size_t> lat_of;  // work item -> its cd.lat entry
                for (std::size_t w : ws) {
                    if (share[w] >= 0) {
                        // the instance pass: the keying node precedes (it is
                        // the first of its group by position) and is mapped;
                        // this node reads its keying, no copy
                        const i32 keying = cd.lat[lat_of.at(static_cast<std::size_t>(share[w]))].keying;
                        cd.occ_ctx[static_cast<std::size_t>(work[w].lo)] = -1;
                        cd.lat.push_back(CellData::Lattice{work[w].lo, keying, true});
                        continue;
                    }
                    auto& lc = wctx[w];
                    std::vector<i32> map(lc.size() + 1, 0);  // local id + 1 -> global id
                    for (std::size_t j = 0; j < lc.size(); ++j) {
                        auto& bucket = seen[lc[j].hash];
                        i32 id = -1;
                        for (i32 cand : bucket) {
                            if (cd.ctx[static_cast<std::size_t>(cand)].items == lc[j].items) {
                                id = cand;
                                break;
                            }
                        }
                        if (id < 0) {
                            id = static_cast<i32>(cd.ctx.size());
                            bucket.push_back(id);
                            cd.ctx.push_back(std::move(lc[j]));
                        }
                        map[j + 1] = id;
                    }
                    const Work& wk = work[w];
                    if (wk.lattice) {
                        CellData::LatticeKeying K = std::move(wlat[static_cast<std::size_t>(lat_slot[w])]);
                        for (auto& c : K.classes) c.second = map[static_cast<std::size_t>(c.second)];
                        for (auto& t : K.touched) t.second = map[static_cast<std::size_t>(t.second)];
                        cd.occ_ctx[static_cast<std::size_t>(wk.lo)] = -1;
                        lat_of[w] = cd.lat.size();
                        cd.lat.push_back(CellData::Lattice{wk.lo, static_cast<i32>(cd.keyings.size()), false});
                        cd.keyings.push_back(std::move(K));
                    } else {
                        i64 nn = 0;
                        const i32* occ = ix.occurrences(cd.cell, nn);
                        for (i64 o = wk.lo; o < wk.hi; ++o) {
                            if (ix.lattice(occ[o])) continue;
                            cd.occ_ctx[static_cast<std::size_t>(o)] = map[static_cast<std::size_t>(wocc[w][static_cast<std::size_t>(o - wk.lo)])];
                        }
                    }
                    std::vector<Ctx>().swap(lc);
                    std::vector<i32>().swap(wocc[w]);
                }
            });
        }
        sink.rethrow();
    }
    // every member of every node counted against its context
    for (CellData& cd : m.cells) {
        for (auto& cx : cd.ctx) cx.occurrences = 0;
        i64 nn = 0;
        const i32* occ = ix.occurrences(cd.cell, nn);
        std::size_t li = 0;
        for (i64 o = 0; o < nn; ++o) {
            const i32 id = cd.occ_ctx[static_cast<std::size_t>(o)];
            if (id >= 0) {
                cd.ctx[static_cast<std::size_t>(id)].occurrences += ix.node_members(occ[o]);
                continue;
            }
            const CellData::LatticeKeying& L = cd.keyings[static_cast<std::size_t>(cd.lat[li++].keying)];
            const Placement& pl = ix.placement(ix.nodes()[static_cast<std::size_t>(occ[o])].place);
            for (i64 mm = 0; mm < pl.members(); ++mm) cd.ctx[static_cast<std::size_t>(member_ctx(L, pl, mm))].occurrences += 1;
        }
    }
    stats_.nodes = ix.occurrence_count();
    for (CellData& cd : m.cells) {
        i64 nn = 0;
        const i32* occ = ix.occurrences(cd.cell, nn);
        for (const CellData::Lattice& L : cd.lat) {
            stats_.lattices += 1;
            stats_.lattice_members += ix.node_members(occ[L.pos]);
            if (L.shared) {
                stats_.lattice_shared += 1;
            } else {
                const CellData::LatticeKeying& K = cd.keyings[static_cast<std::size_t>(L.keying)];
                stats_.lattice_keyed += static_cast<i64>(K.classes.size() + K.touched.size());
            }
        }
        stats_.contexts += static_cast<i64>(cd.ctx.size()) - 1;
        stats_.empty_occurrences += cd.ctx[0].occurrences;
        stats_.crossing_local += cd.crossing;
        stats_.twins_local += cd.twins;
        stats_.near_local += static_cast<i64>(cd.near.size());
        for (std::size_t k = 1; k < cd.ctx.size(); ++k) {
            for (i32 c : cd.ctx[k].comps) stats_.band_shapes += static_cast<i64>(cd.members[static_cast<std::size_t>(c)].size());
            // items sort by layer: the foreign subject shapes come first
            bool crossing = false, twin = false;
            for (const Item& it : cd.ctx[k].items) {
                if (it.layer != kS) break;
                if (it.rank == kNear) continue;  // a partner, not part of the merge
                (it.rank == 0 ? crossing : twin) = true;
                if (it.rank == 3) cd.ctx[k].tie = true;
            }
            if (cd.ctx[k].tie) stats_.tie_contexts += 1;
            if (crossing) {
                stats_.crossing_contexts += 1;
                stats_.crossing_occurrences += cd.ctx[k].occurrences;
            }
            if (twin) {
                stats_.twin_contexts += 1;
                stats_.twin_occurrences += cd.ctx[k].occurrences;
            }
        }
        stats_.silent_occurrences += find_silent(ix, cd);
    }
    stats_.t_contexts = now() - t0;
    (void)il;
    if (debug_on()) {
        std::fprintf(stderr,
                     "[hier] cells %lld occurrences %lld contexts %lld empty %lld own %lld band %lld flat %lld | "
                     "nodes %lld lattices %lld members %lld keyed %lld shared %lld | crossing local %lld contexts %lld "
                     "occurrences %lld | twins local %lld contexts %lld occurrences %lld | "
                     "index %.3f local %.3f contexts %.3f s\n",
                     static_cast<long long>(stats_.cells), static_cast<long long>(stats_.occurrences),
                     static_cast<long long>(stats_.contexts), static_cast<long long>(stats_.empty_occurrences),
                     static_cast<long long>(stats_.own_shapes), static_cast<long long>(stats_.band_shapes),
                     static_cast<long long>(stats_.flat_shapes), static_cast<long long>(stats_.nodes),
                     static_cast<long long>(stats_.lattices), static_cast<long long>(stats_.lattice_members),
                     static_cast<long long>(stats_.lattice_keyed), static_cast<long long>(stats_.lattice_shared),
                     static_cast<long long>(stats_.crossing_local),
                     static_cast<long long>(stats_.crossing_contexts),
                     static_cast<long long>(stats_.crossing_occurrences), static_cast<long long>(stats_.twins_local),
                     static_cast<long long>(stats_.twin_contexts), static_cast<long long>(stats_.twin_occurrences),
                     stats_.t_index, stats_.t_local,
                     stats_.t_contexts);
        if (!exact()) debug_crossings(m.cells);
    }
    // EVERY QUERY HAS RUN: the cells' own data and their contexts are all the
    // compute reads, and the occurrence tree all the emission does. The rest
    // goes now, and the heap is handed back, before the compute's own peak.
    m.index->release_queries();
    m.big.release();
    malloc_trim(0);
    debug_line("released the query structures", 0.0);
}

TwoLayer::~TwoLayer() = default;

}  // namespace davinci::hier
