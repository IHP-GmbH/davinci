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

#include "port/p7/rows.hpp"
#include "checks/parallel.hpp"
#include <atomic>
#include <algorithm>
#include <cmath>
#include <string>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <unordered_set>

namespace davinci::port::p7 {
namespace {
i64 wrapped(__int128 x) { return static_cast<i64>(static_cast<std::uint64_t>(x)); }
bool passes(i64 v, bool hl, i64 lo, bool hh, i64 hi, bool exact, bool negate) {
    return (( !hl || v >= lo) && (!hh || (exact ? v <= hi : v < hi))) != negate;
}
}
Rows::Rows(std::shared_ptr<const hier::MergeAudit> audit, const i64* cells, i64 n)
    : audit_(std::move(audit)) {
    if (n < 0 || static_cast<std::size_t>(n) != audit_->row_kinds().size())
        throw std::invalid_argument("hier rows: cell count differs from audit");
    if (n) cells_.assign(cells, cells + n);
    for (auto c : cells_)
        if (c < 0 || static_cast<std::size_t>(c) >= audit_->multiplicity().size())
            throw std::invalid_argument("hier rows: cell outside audit");
}
void Rows::check(const i64* rows, i64 n) const {
    if (n < 0) throw std::invalid_argument("hier rows: negative count");
    for (i64 i = 0; i < n; ++i)
        if (rows[i] < 0 || static_cast<std::size_t>(rows[i]) >= cells_.size())
            throw std::out_of_range("hier rows: row outside audit");
}
std::vector<i64> Rows::clean(bool dirty) const {
    std::vector<i64> out;
    const auto& flags = audit_->row_dirty();
    for (std::size_t i = 0; i < flags.size(); ++i)
        if (bool(flags[i]) == dirty) out.push_back(i);
    return out;
}
std::vector<i64> Rows::present(const i64* rows, i64 n) const {
    check(rows, n);
    std::vector<i64> out;
    const auto& kinds = audit_->row_kinds();
    for (i64 i = 0; i < n; ++i)
        if (kinds[rows[i]] == 1 || kinds[rows[i]] == 2) out.push_back(rows[i]);
    return out;
}
std::vector<u8> Rows::mask(const i64* rows, i64 n) const {
    check(rows, n);
    std::vector<u8> out(cells_.size(), 0);
    for (i64 i = 0; i < n; ++i) out[rows[i]] = 1;
    return out;
}
std::vector<i64> Rows::measures(const i64* rows, i64 n) const {
    check(rows, n);
    const auto boxes = audit_->box_span();
    std::vector<i64> out(2 * n);
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < n; ++i) {
        const auto& b = boxes[rows[i]];
        out[i] = wrapped(static_cast<__int128>(b.x1) - b.x0);
        out[n + i] = wrapped(static_cast<__int128>(b.y1) - b.y0);
    }
    return out;
}
i64 Rows::images(const i64* rows, i64 n) const {
    check(rows, n);
    __int128 sum = 0;
    for (i64 i = 0; i < n; ++i) sum += audit_->multiplicity()[cells_[rows[i]]];
    return wrapped(sum);
}
bool Rows::has_images(const i64* rows,i64 n) const {
    check(rows,n);
    for(i64 i=0;i<n;++i) if(audit_->multiplicity()[cells_[rows[i]]]>0) return true;
    return false;
}
bool Rows::rectangles(const i64* rows, i64 n) const {
    check(rows, n);
    for (i64 i = 0; i < n; ++i) if (audit_->row_kinds()[rows[i]] != 1) return false;
    return true;
}
bool Rows::lengths_kept(const i64* rows, i64 n, bool hl, i64 lo,
                         bool hh, i64 hi, bool exact, bool negate) const {
    check(rows, n);
    const auto boxes = audit_->box_span();
    int kept = 0;
    #pragma omp parallel for schedule(static) reduction(|:kept)
    for (i64 i = 0; i < n; ++i) {
        const auto& b = boxes[rows[i]];
        const i64 w = wrapped(static_cast<__int128>(b.x1) - b.x0);
        const i64 h = wrapped(static_cast<__int128>(b.y1) - b.y0);
        kept |= passes(w, hl, lo, hh, hi, exact, negate) ||
                passes(h, hl, lo, hh, hi, exact, negate);
    }
    return kept;
}
std::vector<i64> Rows::shrink_survivors(const i64* rows, i64 n, i64 dx, i64 dy) const {
    check(rows, n);
    const auto boxes = audit_->box_span();
    const __int128 limit = 2 * std::min(-static_cast<__int128>(dx), -static_cast<__int128>(dy));
    std::vector<u8> survives(n, 1);
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < n; ++i) {
        const auto& b = boxes[rows[i]];
        const i64 w = wrapped(static_cast<__int128>(b.x1) - b.x0);
        const i64 h = wrapped(static_cast<__int128>(b.y1) - b.y0);
        survives[i] = !(dx < 0 && dy < 0 && audit_->row_kinds()[rows[i]] == 1 &&
                         std::min(w, h) <= limit);
    }
    return choose(rows, n, survives.data(), false);
}
i64 Rows::max_span(const i64* rows, i64 n) const {
    check(rows, n);
    const auto boxes = audit_->box_span();
    i64 span = 0;
    #pragma omp parallel for schedule(static) reduction(max:span)
    for (i64 i = 0; i < n; ++i) {
        const auto& b = boxes[rows[i]];
        span = std::max({span, wrapped(static_cast<__int128>(b.x1) - b.x0),
                        wrapped(static_cast<__int128>(b.y1) - b.y0)});
    }
    return span;
}
std::vector<u8> Rows::squares(const i64* rows, i64 n, bool negate) const {
    auto dims = measures(rows, n);
    std::vector<u8> out(n);
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < n; ++i)
        out[i] = ((audit_->row_kinds()[rows[i]] == 1) && (dims[i] == dims[n+i])) != negate;
    return out;
}
std::vector<u8> Rows::window(const i64* rows, i64 n, int which,
                             bool hl, i64 lo, bool hh, i64 hi, bool exact,
                             bool negate, bool& ambiguous) const {
    auto dims = measures(rows, n);
    std::vector<u8> out(n), clash(n);
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < n; ++i) {
        i64 w = dims[i], h = dims[n+i];
        if (which == 0) out[i] = passes(std::min(w,h), hl,lo,hh,hi,exact,negate);
        else if (which == 1) out[i] = passes(std::max(w,h), hl,lo,hh,hi,exact,negate);
        else if (which == 4) out[i] = passes(audit_->row_area2()[rows[i]] >> 1, hl,lo,hh,hi,exact,negate);
        else {
            bool up = passes(which == 2 ? w : h, hl,lo,hh,hi,exact,negate);
            bool turn = passes(which == 2 ? h : w, hl,lo,hh,hi,exact,negate);
            auto axes = audit_->axis_classes()[cells_[rows[i]]];
            clash[i] = axes == 3 && up != turn;
            out[i] = axes == 2 ? turn : up;
        }
    }
    ambiguous = std::find(clash.begin(), clash.end(), 1) != clash.end();
    return out;
}
void Rows::close(const i64* rows, i64 n, std::vector<u8>& flags) const {
    std::unordered_set<std::int32_t> groups;
    const auto& g = audit_->twin_groups();
    for (i64 i = 0; i < n; ++i) if (flags[i]) groups.insert(g[rows[i]]);
    for (i64 i = 0; i < n; ++i) if (groups.count(g[rows[i]])) flags[i] = 1;
}
Split Rows::decide(const i64* rows, i64 n, const u8* bits, i64 nb,
                    int mode, bool negate, double share) const {
    check(rows, n);
    if (nb != n) throw std::invalid_argument("hier decision: bit count differs from rows");
    std::vector<u8> flat(n), keep(n);
    for (i64 i = 0; i < n; ++i) {
        u8 b = bits[i];
        if (mode == 0) {  // partial boolean
            flat[i] = b != 1 && b != 2 && b != 0;
            keep[i] = b != (negate ? 1 : 2);
        } else {  // point/area meeting
            bool cut = b & 4, meets = (b & 1) || cut, apart = b & 2;
            flat[i] = (meets && apart) || (cut && audit_->row_kinds()[rows[i]] != 1);
            keep[i] = b != 0 && (negate ? apart : meets);
        }
    }
    close(rows, n, flat);
    Split out;
    __int128 all = 0, projected = 0;
    for (i64 i = 0; i < n; ++i) {
        i64 m = audit_->multiplicity()[cells_[rows[i]]];
        all += m;
        if (flat[i]) { projected += m; out.flat.push_back(rows[i]); }
        else if (keep[i]) out.stored.push_back(rows[i]);
    }
    // NumPy's int64 sums wrap; retain the route's comparison semantics.
    out.refused = !out.flat.empty() && wrapped(projected) > share * wrapped(all);
    return out;
}
std::vector<u8> Rows::join_flags(const i64* rows, i64 n, const u8* bits, i64 pieces) const {
    if (!n) return {};
    std::vector<const u8*> columns(pieces);
    for (i64 p = 0; p < pieces; ++p) columns[p] = bits + p * n;
    return join_flags(rows, n, columns);
}

std::vector<u8> Rows::join_flags(const i64* rows, i64 n, const std::vector<const u8*>& columns) const {
    check(rows, n);
    std::vector<u8> out(2 * n);
    const int threads = checks::detail::threads_for(n, checks::detail::kTeamGrain, omp_get_max_threads());
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
    for (i64 i = 0; i < n; ++i) {
        bool stored = true, inside = false, placed = false;
        for (const auto* column : columns) {
            stored &= column[i] == 2;
            inside |= column[i] == 1;
            placed |= column[i] != 0;
        }
        out[i] = stored;
        out[n + i] = placed && !inside && !stored;
    }
    std::vector<u8> closure(out.begin() + n, out.end());
    close(rows, n, closure);
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
    for (i64 i = 0; i < n; ++i) {
        if (closure[i] && out[i]) {
            out[i] = 0;
            out[n + i] = 1;
        }
    }
    return out;
}
namespace {
std::atomic<int64_t> narrow_team_count{0};
}  // namespace
int64_t narrow_teams() { return narrow_team_count.load(std::memory_order_relaxed); }
// A light per-item pass: threads by the shared grain (checks::detail::kTeamGrain),
// so a short column narrows on the calling thread. 42 such narrowings opened a
// whole team each on GF180 caravel's comp table. Counted by the grain alone.
std::vector<std::int32_t> narrow(const std::vector<i64>& values) {
    return narrow(values.data(), static_cast<i64>(values.size()));
}

std::vector<std::int32_t> narrow(const i64* values, i64 n) {
    std::vector<std::int32_t> out(n);
    const int threads=checks::detail::threads_for(n,checks::detail::kTeamGrain,omp_get_max_threads());
    if(n>=2*checks::detail::kTeamGrain) narrow_team_count.fetch_add(1,std::memory_order_relaxed);
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
    for(i64 i=0;i<n;++i) out[i]=static_cast<std::int32_t>(values[i]);
    return out;
}
std::vector<i64> starts(const i64* sizes, i64 n) {
    std::vector<i64> out(n); i64 at=0;
    for (i64 i=0;i<n;++i) {
        if (sizes[i]<0 || sizes[i]>std::numeric_limits<i64>::max()-at)
            throw std::invalid_argument("ring sizes: negative or overflow");
        out[i]=at; at+=sizes[i];
    }
    return out;
}
std::vector<i64> take(const i64* column, i64 nc, const i64* rows, i64 n) {
    std::vector<i64> out(n);
    for(i64 i=0;i<n;++i) {
        i64 r=rows?rows[i]:i;
        if(r<0 || r>=nc) throw std::out_of_range("row outside column");
        out[i]=column[r];
    }
    return out;
}
std::vector<i64> choose(const i64* rows, i64 n, const u8* mask, bool negate) {
    std::vector<i64> out;
    for(i64 i=0;i<n;++i) if(bool(mask[i]) != negate) out.push_back(rows[i]);
    return out;
}
i64 row_count(const i64* mult, i64 nm, const i64* cells, i64 n) {
    __int128 out=0;
    for(i64 i=0;i<n;++i) {
        if(cells[i]<0 || cells[i]>=nm) throw std::out_of_range("cell outside multiplicity");
        out+=mult[cells[i]];
    }
    return wrapped(out);
}
namespace {
template<class Element, class Word>
SpanPair take_halves(std::vector<Word>& packed) {
    static_assert(sizeof(Element) == sizeof(Word));
    auto owner = std::make_shared<std::vector<Word>>(std::move(packed));
    std::span<Element> values(reinterpret_cast<Element*>(owner->data()), owner->size());
    const auto half = values.size() / 2;
    using hierarchy::TypedSpan;
    constexpr auto kind = hierarchy::OwnerType::KernelColumn;
    return {TypedSpan::from_result<kind>(owner, values.first(half)),
            TypedSpan::from_result<kind>(owner, values.subspan(half))};
}
}  // namespace

SpanPair halves(std::vector<i64>& packed) { return take_halves<i64>(packed); }
SpanPair halves(std::vector<u8>& packed) { return take_halves<bool>(packed); }

Rings gather(const i64* x, const i64* y, i64 nv, const i64* first, const i64* sizes,
             const i64* cells, const i64* owners, i64 nr, const i64* rows, i64 n,
             std::vector<i64>* offsets) {
    Rings out;
    out.sizes.resize(n);
    out.cell.resize(n);
    out.owner.resize(n);
    if (offsets) offsets->resize(n);
    i64 vertices = 0;
    const auto selected = std::views::iota(i64{0}, n);
    std::ranges::for_each(selected, [&](i64 i) {
        const i64 row = rows[i];
        if (row < 0 || row >= nr) throw std::out_of_range("ring outside table");
        const i64 start = first[row], size = sizes[row];
        if (start < 0 || size < 0 || start > nv || size > nv - start)
            throw std::out_of_range("ring outside vertices");
        if (size > std::numeric_limits<i64>::max() - vertices)
            throw std::invalid_argument("ring sizes: negative or overflow");
        if (offsets) (*offsets)[i] = vertices;
        vertices += size;
        out.sizes[i] = size;
        out.cell[i] = cells[row];
        out.owner[i] = owners[row];
    });
    out.x.resize(vertices);
    out.y.resize(vertices);
    const auto copy = [&](i64 i, i64 dest) {
        if (!out.sizes[i]) return;
        const i64 source = first[rows[i]];
        std::copy_n(x + source, out.sizes[i], out.x.data() + dest);
        std::copy_n(y + source, out.sizes[i], out.y.data() + dest);
    };
    if (offsets) {
        const int threads = checks::detail::threads_for(n, checks::detail::kTeamGrain, omp_get_max_threads());
        #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
        for (i64 i = 0; i < n; ++i) copy(i, (*offsets)[i]);
    } else {
        i64 dest = 0;
        std::ranges::for_each(selected, [&](i64 i) {
            copy(i, dest);
            dest += out.sizes[i];
        });
    }
    return out;
}
std::vector<u8> window_mask(const i64* values,i64 n,bool hl,i64 lo,bool hh,i64 hi,bool exact,bool negate) {
    std::vector<u8> out(n);
    #pragma omp parallel for schedule(static)
    for(i64 i=0;i<n;++i) out[i]=passes(values[i],hl,lo,hh,hi,exact,negate);
    return out;
}
bool all_equal(const i64* values,i64 n,i64 value) {
    for(i64 i=0;i<n;++i) if(values[i]!=value) return false;
    return true;
}
std::vector<i64> edge_variants(const i64* variants,i64 nv,const i64* offsets,
                                i64 no,const i64* rows,i64 n,bool implicit) {
    if(no!=nv+1 || no<1 || !std::is_sorted(offsets,offsets+no))
        throw std::invalid_argument("edge variant offsets differ from polygons");
    std::vector<i64> out(n);
    for(i64 i=0;i<n;++i) {
        i64 row=implicit?i:rows[i];
        if(row<0 || row>=offsets[no-1]) throw std::out_of_range("edge outside polygon stream");
        i64 p=std::upper_bound(offsets+1,offsets+no,row)-(offsets+1);
        out[i]=variants[p];
    }
    return out;
}
i64 median_box_area(const i64* x,const i64* y,i64 nv,const i64* first,const i64* sizes,i64 n) {
    if(n==0) return 0;
    std::vector<i64> areas(n,0);
    for(i64 r=0;r<n;++r) {
        i64 s=first[r],k=sizes[r];
        if(s<0 || k<0 || s>nv || k>nv-s) throw std::out_of_range("ring outside vertices");
        if(!k) continue;
        i64 x0=x[s],x1=x[s],y0=y[s],y1=y[s];
        for(i64 i=s+1;i<s+k;++i) {
            x0=std::min(x0,x[i]);x1=std::max(x1,x[i]);
            y0=std::min(y0,y[i]);y1=std::max(y1,y[i]);
        }
        auto width=static_cast<std::uint64_t>(x1)-static_cast<std::uint64_t>(x0);
        auto height=static_cast<std::uint64_t>(y1)-static_cast<std::uint64_t>(y0);
        areas[r]=static_cast<i64>(width*height);
    }
    std::nth_element(areas.begin(),areas.begin()+(n-1)/2,areas.end());
    return areas[(n-1)/2];
}
Variants variants(const i64* cells,const double* angles,const double* mags,
                   const u8* mirrors,i64 n,i64 nc) {
    Variants out;
    out.ident.assign(nc,-1);
    for(i64 i=0;i<n;++i) {
        if(cells[i]<0 || cells[i]>=nc) throw std::out_of_range("variant cell outside layout");
        double a=angles[i],m=mags[i],q=a/90.0;
        if(!std::isfinite(a) || !std::isfinite(m)) throw std::invalid_argument("nonfinite variant");
        i64 rounded=static_cast<i64>(std::nearbyint(q));
        i64 code=(rounded%4+4)%4+4*bool(mirrors[i]);
        bool ortho=std::abs(q-std::nearbyint(q))<1e-9 && m==1.0;
        bool exact=std::fmod(a,90.0)==0 && m==1.0;
        out.cell.push_back(cells[i]);out.code.push_back(code);
        out.ortho.push_back(ortho);out.identity.push_back(ortho && code==0);
        out.exact.push_back(exact);
        i64 fq=static_cast<i64>(std::floor(q));
        out.quarter.push_back((fq%4+4)%4);out.mirror.push_back(bool(mirrors[i]));
        if(a==0.0 && m==1.0 && !mirrors[i]) out.ident[cells[i]]=i;
        if(!exact) {
            out.nvid.push_back(i);out.angle.push_back(a);out.mag.push_back(m);
            out.nonmirror.push_back(bool(mirrors[i]));
        }
    }
    return out;
}
void level_check(const i64* cells,i64 nv,i64 nc,const i64* parents,
                  const i64* children,i64 ne,i64 chosen) {
    std::vector<i64> p(ne),c(ne),level(nc,0);
    for(i64 i=0;i<ne;++i) {
        if(parents[i]<0 || parents[i]>=nv || children[i]<0 || children[i]>=nv)
            throw std::out_of_range("placement variant outside table");
        p[i]=cells[parents[i]];c[i]=cells[children[i]];
        if(p[i]<0 || p[i]>=nc || c[i]<0 || c[i]>=nc)
            throw std::out_of_range("placement cell outside layout");
    }
    bool settled=false;
    for(int round=0;round<300;++round) {
        auto next=level;
        for(i64 i=0;i<ne;++i) next[c[i]]=std::max(next[c[i]],level[p[i]]+1);
        if(next==level) {settled=true;break;}
        level.swap(next);
    }
    if(!settled) throw std::runtime_error("flatten: hierarchy deeper than 300 or cyclic");
    if(chosen>0) {
        if(chosen!=1) throw std::runtime_error("flatten: the chosen top names "+std::to_string(chosen)+
                                              " cells, and duplicate names cannot root one flatten");
        return;
    }
    std::vector<u8> child(nc,0);
    for(auto v:c) child[v]=1;
    i64 tops=std::count(child.begin(),child.end(),0);
    if(tops!=1) throw std::runtime_error("flatten needs exactly one top cell, found "+std::to_string(tops));
}
}  // namespace davinci::port::p7
