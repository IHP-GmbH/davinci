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

#include "hier/hier_merge_detail.hpp"

namespace davinci::hier {

// The clusters: every recorded touch joins the two items holding its
// sides in the cell where it was found, every item on a side's path below
// that cell leaving its own; then, children before parents, each cell's
// images of one child cluster through one member are joined, its clusters
// formed, their leaving decided and their geometry made (a reference, or
// a union). O(records x path depth) hash steps plus the unions.
void HierMerge::resolve(Found& f) {
    resolved_ = std::make_unique<Resolved>();
    Resolved& r = *resolved_;
    const Index& index = *index_;
    const LayerIndex& li = index.layer(0);
    const std::size_t np = hsizes_.size();
    const std::size_t nc = static_cast<std::size_t>(index.cell_count());
    r.item_cell.resize(np);
    for (std::size_t p = 0; p < np; ++p) r.item_cell[p] = static_cast<i32>(hcell_[p]);
    r.item_child.assign(np, -1);
    r.item_place.assign(np, -1);
    r.item_member.assign(np, 0);
    r.leaves.assign(np, 0);
    r.parent.resize(np);
    for (std::size_t p = 0; p < np; ++p) r.parent[p] = static_cast<i32>(p);
    r.content_item.assign(nc, -1);
    r.whole.assign(nc, 0);
    auto new_item = [&](i32 cell, i32 child, i32 place, i64 member) {
        if (r.item_cell.size() >= static_cast<std::size_t>(std::numeric_limits<i32>::max())) {
            throw std::length_error("hier merge: too many items");
        }
        const i32 id = static_cast<i32>(r.item_cell.size());
        r.item_cell.push_back(cell);
        r.item_child.push_back(child);
        r.item_place.push_back(place);
        r.item_member.push_back(member);
        r.leaves.push_back(0);
        r.parent.push_back(id);
        return id;
    };
    // the cells whose whole content is one item
    auto note_whole = [&](const Endpoint& e) {
        if (e.what < 0) r.whole[static_cast<std::size_t>(-1 - e.what)] = 1;
    };
    for (const PairRecord& p : f.pairs) {
        note_whole(p.a);
        note_whole(p.b);
    }
    for (const DirectRecord& d : f.directs) note_whole(d.other);
    for (std::size_t c = 0; c < nc; ++c) {
        if (!r.whole[c]) continue;
        r.content_item[c] = new_item(static_cast<i32>(c), -2, -1, 0);
        ++stats_.content_cells;
    }
    // the image of child item `child` in `cell` through (place, member): it leaves its cell
    auto image = [&](i32 cell, i32 place, i64 member, i32 child) {
        r.leaves[static_cast<std::size_t>(child)] = 1;
        const ImageKey key{place, child, member};
        auto it = r.images.find(key);
        if (it != r.images.end()) return it->second;
        const i32 id = new_item(cell, child, place, member);
        r.images.emplace(key, id);
        return id;
    };
    // the item of `root` holding the endpoint at the end of `path` (from
    // root): every item below root on the path imaged into its parent; a
    // cell of whole content on the way stands for everything under it
    std::vector<PathNode> steps;
    std::vector<i32> chain;
    auto lift = [&](i32 root, i32 path, i32 what, bool root_may_be_whole) {
        if (root_may_be_whole && r.whole[static_cast<std::size_t>(root)]) {
            return r.content_item[static_cast<std::size_t>(root)];
        }
        f.paths.steps(path, steps);
        chain.assign(1, root);
        for (const PathNode& s : steps) chain.push_back(index.placement(s.place).child);
        std::size_t k = steps.size();
        i32 item = what >= 0 ? what : r.content_item[static_cast<std::size_t>(-1 - what)];
        for (std::size_t j = 1; j <= steps.size(); ++j) {
            if (r.whole[static_cast<std::size_t>(chain[j])]) {
                k = j;
                item = r.content_item[static_cast<std::size_t>(chain[j])];
                break;
            }
        }
        for (std::size_t j = k; j-- > 0;) item = image(chain[j], steps[j].place, steps[j].member, item);
        return item;
    };
    // the pairs of each constellation together; each side lifted into its
    // child once, at the first hit
    const std::size_t ncon = static_cast<std::size_t>(f.constellations);
    std::vector<i64> con_off(ncon + 1, 0);
    for (const PairRecord& p : f.pairs) ++con_off[static_cast<std::size_t>(p.constellation) + 1];
    for (std::size_t c = 0; c < ncon; ++c) con_off[c + 1] += con_off[c];
    std::vector<PairRecord> by_con(f.pairs.size());
    {
        std::vector<i64> fill(con_off.begin(), con_off.end() - 1);
        for (const PairRecord& p : f.pairs) {
            by_con[static_cast<std::size_t>(fill[static_cast<std::size_t>(p.constellation)]++)] = p;
        }
    }
    std::vector<PairRecord>().swap(f.pairs);
    std::vector<i32> lifted_a(by_con.size(), -1), lifted_b(by_con.size(), -1);
    auto replay = [&](i32 con, i32 cell, i32 place_first, i64 member_first, i32 place_second, i64 member_second) {
        const std::size_t c = static_cast<std::size_t>(con);
        if (con_off[c] == con_off[c + 1]) return;
        const i32 child_first = index.placement(place_first).child;
        const i32 child_second = index.placement(place_second).child;
        for (i64 k = con_off[c]; k < con_off[c + 1]; ++k) {
            const std::size_t kk = static_cast<std::size_t>(k);
            if (lifted_a[kk] < 0) lifted_a[kk] = lift(child_first, by_con[kk].a.path, by_con[kk].a.what, true);
            if (lifted_b[kk] < 0) lifted_b[kk] = lift(child_second, by_con[kk].b.path, by_con[kk].b.what, true);
            const i32 ia = image(cell, place_first, member_first, lifted_a[kk]);
            const i32 ib = image(cell, place_second, member_second, lifted_b[kk]);
            unite(r.parent, ia, ib);
        }
    };
    for (const HitRecord& h : f.hits) {
        replay(h.constellation, h.cell, h.place_first, h.member_first, h.place_second, h.member_second);
    }
    for (const LatticeRecord& lr : f.lattices) {
        const Placement& pl = index.placement(lr.place);
        const i64 r0 = lr.db < 0 ? -lr.db : 0;
        const i64 r1 = lr.db > 0 ? pl.rows - lr.db : pl.rows;
        for (i64 c = 0; c + lr.da < pl.cols; ++c) {
            for (i64 row = r0; row < r1; ++row) {
                const i64 m1 = c * pl.rows + row;
                const i64 m2 = (c + lr.da) * pl.rows + (row + lr.db);
                if (lr.swapped) {
                    replay(lr.constellation, lr.cell, lr.place, m2, lr.place, m1);
                } else {
                    replay(lr.constellation, lr.cell, lr.place, m1, lr.place, m2);
                }
            }
        }
    }
    for (const DirectRecord& d : f.directs) {
        const i32 other = lift(d.cell, d.other.path, d.other.what, false);
        unite(r.parent, d.poly, other);
    }
    // the records, the paths and the image map are spent: freed before the unions
    std::vector<PairRecord>().swap(by_con);
    std::vector<i32>().swap(lifted_a);
    std::vector<i32>().swap(lifted_b);
    std::vector<HitRecord>().swap(f.hits);
    std::vector<LatticeRecord>().swap(f.lattices);
    std::vector<DirectRecord>().swap(f.directs);
    f.paths.clear();
    stats_.image_items = static_cast<i64>(r.images.size());
    decltype(r.images)().swap(r.images);
    // the items of each cell
    const std::size_t ni = r.item_cell.size();
    std::vector<i64> item_off(nc + 1, 0);
    for (std::size_t i = 0; i < ni; ++i) ++item_off[static_cast<std::size_t>(r.item_cell[i]) + 1];
    for (std::size_t c = 0; c < nc; ++c) item_off[c + 1] += item_off[c];
    std::vector<i32> by_cell(ni);
    {
        std::vector<i64> fill(item_off.begin(), item_off.end() - 1);
        for (std::size_t i = 0; i < ni; ++i) {
            by_cell[static_cast<std::size_t>(fill[static_cast<std::size_t>(r.item_cell[i])]++)] = static_cast<i32>(i);
        }
    }
    r.geo_part.assign(ni, -1);
    r.geo_t.assign(ni, Trans{});
    r.pieces.assign(ni, 0);
    r.unioned.assign(ni, 0);
    r.has_images.assign(nc, 0);
    r.root_off.assign(nc + 1, 0);
    r.leave_off.assign(nc + 1, 0);
    std::vector<std::uint8_t> reached(nc, 0);
    for (i32 c : reached_) reached[static_cast<std::size_t>(c)] = 1;
    // children before parents
    std::vector<std::vector<i32>> roots_of(nc), leaving_of(nc);
    struct Member {
        i32 part;
        Trans t;
        i64 pieces;
        i32 place;      // -1: not an image
        i64 member;
        i32 child;      // the child cluster imaged
    };
    struct Job {
        i32 rep;
        std::vector<Member> members;
        i64 vertices;
    };
    double t_union = 0;
    for (i32 cell : index.bottom_up_order()) {
        const std::size_t c = static_cast<std::size_t>(cell);
        if (!reached[c] || li.sub_bb[c].empty()) continue;
        const i64 b0 = item_off[c], b1 = item_off[c + 1];
        // images of one child cluster through one member are one item
        std::vector<std::pair<ImageKey, i32>> imgs;
        for (i64 k = b0; k < b1; ++k) {
            const i32 it = by_cell[static_cast<std::size_t>(k)];
            const i32 child = r.item_child[static_cast<std::size_t>(it)];
            if (child < 0) continue;
            imgs.emplace_back(ImageKey{r.item_place[static_cast<std::size_t>(it)], find_root(r.parent, child),
                                       r.item_member[static_cast<std::size_t>(it)]},
                              it);
        }
        std::sort(imgs.begin(), imgs.end(), [](const auto& a, const auto& b) {
            if (a.first.place != b.first.place) return a.first.place < b.first.place;
            if (a.first.member != b.first.member) return a.first.member < b.first.member;
            return a.first.child < b.first.child;
        });
        for (std::size_t k = 1; k < imgs.size(); ++k) {
            if (imgs[k].first == imgs[k - 1].first) unite(r.parent, imgs[k].second, imgs[k - 1].second);
        }
        if (!imgs.empty()) r.has_images[c] = 1;
        for (const auto& im : imgs) r.made.insert(im.first);
        if (r.whole[c]) {
            const auto t0 = Clock::now();
            content_of(cell);
            t_union += seconds_since(t0);
            continue;
        }
        // the clusters of this cell
        std::vector<std::pair<i32, i32>> by_root;   // (representative, item)
        by_root.reserve(static_cast<std::size_t>(b1 - b0));
        for (i64 k = b0; k < b1; ++k) {
            const i32 it = by_cell[static_cast<std::size_t>(k)];
            by_root.emplace_back(find_root(r.parent, it), it);
        }
        std::sort(by_root.begin(), by_root.end());
        std::vector<Job> jobs;
        for (std::size_t s = 0; s < by_root.size();) {
            std::size_t e = s;
            const i32 rep = by_root[s].first;
            bool leaves = false;
            std::vector<Member> members;
            for (; e < by_root.size() && by_root[e].first == rep; ++e) {
                const std::size_t it = static_cast<std::size_t>(by_root[e].second);
                leaves = leaves || r.leaves[it];
                const i32 child = r.item_child[it];
                if (child == -1) {
                    members.push_back(Member{static_cast<i32>(it), Trans{}, 1, -1, 0, -1});
                } else if (child >= 0) {
                    const i32 cr = find_root(r.parent, child);
                    const Placement& pl = index.placement(r.item_place[it]);
                    const std::size_t cc = static_cast<std::size_t>(cr);
                    members.push_back(Member{r.geo_part[cc], compose(pl.member(r.item_member[it]), r.geo_t[cc]),
                                             r.pieces[cc], r.item_place[it], r.item_member[it], cr});
                }
            }
            // an image of one child cluster through one member is one member
            std::sort(members.begin(), members.end(), [](const Member& a, const Member& b) {
                if (a.place != b.place) return a.place < b.place;
                if (a.member != b.member) return a.member < b.member;
                if (a.child != b.child) return a.child < b.child;
                return a.part < b.part;
            });
            members.erase(std::unique(members.begin(), members.end(),
                                      [](const Member& a, const Member& b) {
                                          return a.place >= 0 && a.place == b.place && a.member == b.member &&
                                                 a.child == b.child;
                                      }),
                          members.end());
            const std::size_t rr = static_cast<std::size_t>(rep);
            if (members.size() == 1) {
                r.geo_part[rr] = members[0].part;
                r.geo_t[rr] = members[0].t;
                r.pieces[rr] = members[0].pieces;
            } else {
                Job job{rep, std::move(members), 0};
                for (const Member& m : job.members) {
                    const std::size_t part = static_cast<std::size_t>(m.part);
                    job.vertices += part < np ? hvoff_[part + 1] - hvoff_[part]
                                              : static_cast<i64>(r.unions[part - np].x.size());
                    r.pieces[rr] = saturating_add(r.pieces[rr], m.pieces);
                }
                r.unioned[rr] = 1;
                jobs.push_back(std::move(job));
            }
            (leaves ? leaving_of : roots_of)[c].push_back(rep);
            s = e;
        }
        if (jobs.empty()) continue;
        // the unions, biggest first: the big ones alone with the span
        // merge's threads, the rest side by side
        const auto t0 = Clock::now();
        std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.vertices > b.vertices; });
        const std::size_t base = r.unions.size();
        r.unions.resize(base + jobs.size());
        r.union_hulls.resize(base + jobs.size());
        auto run = [&](std::size_t k) {
            std::vector<i64> x, y, sizes;
            for (const Member& m : jobs[k].members) {
                const std::size_t part = static_cast<std::size_t>(m.part);
                if (part < np) {
                    put_ring(hx_, hy_, hvoff_[part], hvoff_[part + 1], m.t, x, y, sizes);
                    for (i64 hh = hole_off_[part]; hh < hole_off_[part + 1]; ++hh) {
                        const std::size_t q = static_cast<std::size_t>(hh);
                        put_ring(ox_, oy_, ovoff_[q], ovoff_[q + 1], m.t, x, y, sizes);
                    }
                } else {
                    const bridge::RingStream& u = r.unions[part - np];
                    i64 v = 0;
                    for (i64 len : u.sizes) {
                        put_ring(u.x, u.y, v, v + len, m.t, x, y, sizes);
                        v += len;
                    }
                }
            }
            union_rings(x, y, sizes, layer_key_, r.unions[base + k]);
            r.union_hulls[base + k] = hulls_in(r.unions[base + k]);
        };
        std::size_t first_shared = 0;
        while (first_shared < jobs.size() && jobs[first_shared].vertices > kAloneVertices) run(first_shared++);
        std::exception_ptr failure;
        std::mutex failure_lock;
        const std::ptrdiff_t nj = static_cast<std::ptrdiff_t>(jobs.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads_)
        for (std::ptrdiff_t k = static_cast<std::ptrdiff_t>(first_shared); k < nj; ++k) {
            try {
                run(static_cast<std::size_t>(k));
            } catch (...) {
                std::lock_guard<std::mutex> hold(failure_lock);
                if (!failure) failure = std::current_exception();
            }
        }
        if (failure) std::rethrow_exception(failure);
        for (std::size_t k = 0; k < jobs.size(); ++k) {
            const std::size_t rr = static_cast<std::size_t>(jobs[k].rep);
            r.geo_part[rr] = static_cast<i32>(np + base + k);
            r.geo_t[rr] = Trans{};
            stats_.union_rings += static_cast<i64>(jobs[k].members.size());
        }
        stats_.clusters_unioned += static_cast<i64>(jobs.size());
        t_union += seconds_since(t0);
    }
    for (std::size_t c = 0; c < nc; ++c) {
        r.root_off[c + 1] = r.root_off[c] + static_cast<i64>(roots_of[c].size());
        r.leave_off[c + 1] = r.leave_off[c] + static_cast<i64>(leaving_of[c].size());
    }
    r.roots.reserve(static_cast<std::size_t>(r.root_off[nc]));
    r.leaving.reserve(static_cast<std::size_t>(r.leave_off[nc]));
    for (std::size_t c = 0; c < nc; ++c) {
        r.roots.insert(r.roots.end(), roots_of[c].begin(), roots_of[c].end());
        r.leaving.insert(r.leaving.end(), leaving_of[c].begin(), leaving_of[c].end());
    }
    stats_.t_union = t_union;
    count_shapes();
    // what only the clusters' formation read
    std::vector<i32>().swap(r.item_cell);
    std::vector<i32>().swap(r.item_child);
    std::vector<i32>().swap(r.item_place);
    std::vector<i64>().swap(r.item_member);
    std::vector<i32>().swap(r.parent);
    std::vector<std::uint8_t>().swap(r.leaves);
    std::vector<i64>().swap(r.pieces);
    std::vector<std::uint8_t>().swap(r.unioned);
}

}  // namespace davinci::hier
